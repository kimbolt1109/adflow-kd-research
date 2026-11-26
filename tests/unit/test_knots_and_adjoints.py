"""Unit tests for Theorem 2 DP knot solver and Lemma 1 margin adjoint extraction."""

from __future__ import annotations

import itertools
import math

import numpy as np
import torch
from torch import nn

from src.methods.adjoints import decision_margin_functional, extract_stage_adjoints
from src.methods.knots import (
    compute_compression_efficiency_eta,
    compute_interval_action_cost,
    inverse_action_knots,
    solve_optimal_knots,
    uniform_knots,
)


def test_dp_knots_strictly_better_than_uniform_on_nonuniform_action() -> None:
    actions = [0.2, 0.2, 4.5, 5.0, 4.8, 0.3, 0.2, 0.2, 4.0, 4.2]
    k_intervals = 3
    adapt = solve_optimal_knots(actions, k_intervals)
    unif = uniform_knots(len(actions), k_intervals)
    inv = inverse_action_knots(actions, k_intervals)

    assert adapt[0] == 0 and adapt[-1] == len(actions)
    assert len(adapt) == k_intervals + 1
    assert all(adapt[i] < adapt[i + 1] for i in range(k_intervals))

    eta = compute_compression_efficiency_eta(actions, adapt, unif)
    assert eta < 1.0

    # Verify DP matches exact brute-force global optimum over all valid strictly increasing knots
    dp_cost = compute_interval_action_cost(actions, adapt)
    best_bruteforce = float("inf")
    for interior in itertools.combinations(range(1, len(actions)), k_intervals - 1):
        cand = [0, *interior, len(actions)]
        best_bruteforce = min(best_bruteforce, compute_interval_action_cost(actions, cand))
    assert math.isclose(dp_cost, best_bruteforce, rel_tol=1e-12, abs_tol=1e-12)

    # Inverse-action control must have strictly worse cost than DP adaptive knots
    assert compute_interval_action_cost(actions, inv) > dp_cost


def test_dp_knots_equal_uniform_on_constant_action() -> None:
    actions = np.ones(12, dtype=np.float64) * 2.5
    adapt = solve_optimal_knots(actions, 4)
    unif = uniform_knots(12, 4)
    eta = compute_compression_efficiency_eta(actions, adapt, unif)
    assert adapt == unif
    assert math.isclose(eta, 1.0, rel_tol=1e-12)


def test_margin_adjoint_non_vanishing_at_high_confidence() -> None:
    torch.manual_seed(0)
    num_classes = 100
    cases = [
        torch.cat([torch.full((1, 1), 100.0), torch.zeros((1, num_classes - 1))], dim=-1),
        torch.randn(8, num_classes) * 5.0,
        torch.zeros(4, num_classes),
        torch.full((2, num_classes), -50.0),
    ]
    lo_bound = math.sqrt(1.0 + 1.0 / (num_classes - 1)) - 1e-5
    hi_bound = math.sqrt(2.0) + 1e-5

    for z_raw in cases:
        z = z_raw.clone().detach().requires_grad_(True)
        psi = decision_margin_functional(z, tau_m=1.0)
        (grad_z,) = torch.autograd.grad(psi.sum(), z)
        assert torch.isfinite(psi).all()
        assert torch.isfinite(grad_z).all()
        norms = grad_z.norm(dim=-1)
        assert (norms >= lo_bound).all(), f"Lower bound violated: {norms}"
        assert (norms <= hi_bound).all(), f"Upper bound violated: {norms}"


def test_autograd_grad_matches_finite_diff_adjoint() -> None:
    torch.manual_seed(7)
    dim = 6
    num_blocks = 5
    blocks = nn.ModuleList(
        [
            nn.Sequential(
                nn.Linear(dim, dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
            )
            for _ in range(num_blocks)
        ]
    )
    head = nn.Linear(dim, 4)
    for p in list(blocks.parameters()) + list(head.parameters()):
        p.requires_grad_(False)

    x = torch.randn(2, dim, requires_grad=True)

    def run_from(layer_idx: int, h_in: torch.Tensor) -> torch.Tensor:
        h = h_in
        for blk in blocks[layer_idx:]:
            h = h + 0.25 * blk(h)
        return decision_margin_functional(head(h))

    states = [x]
    h = x
    for blk in blocks:
        h = h + 0.25 * blk(h)
        states.append(h)
    psi = decision_margin_functional(head(h))

    (adjoints,) = extract_stage_adjoints(psi, [states])
    assert len(adjoints) == num_blocks + 1
    assert all(not g.requires_grad for g in adjoints)

    eps = 1e-4
    for layer_idx, (state, adj) in enumerate(zip(states, adjoints, strict=True)):
        base = state.detach().clone()
        num_grad = torch.zeros_like(base)
        for b in range(base.shape[0]):
            for j in range(base.shape[1]):
                p_plus = base.clone()
                p_plus[b, j] += eps
                p_minus = base.clone()
                p_minus[b, j] -= eps
                with torch.no_grad():
                    val_plus = run_from(layer_idx, p_plus).sum().item()
                    val_minus = run_from(layer_idx, p_minus).sum().item()
                num_grad[b, j] = (val_plus - val_minus) / (2.0 * eps)
        rel_err = (adj - num_grad).norm() / (num_grad.norm() + 1e-8)
        assert rel_err.item() < 1e-2, f"Layer {layer_idx} finite-diff rel_err={rel_err.item()}"
