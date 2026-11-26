"""Frozen Teacher single-pass adjoint extraction and offline depth-knot calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.methods.adjoints import decision_margin_functional, extract_stage_adjoints
from src.methods.knots import (
    compute_compression_efficiency_eta,
    inverse_action_knots,
    solve_optimal_knots,
    uniform_knots,
)
from src.models.preact_resnet import PreActResNet


@dataclass
class TeacherTargets:
    logits: torch.Tensor
    stage_knot_states: list[list[torch.Tensor]] | None
    stage_block_deltas: list[list[torch.Tensor]] | None
    stage_knot_adjoints: list[list[torch.Tensor]] | None
    knots_per_stage: list[list[int]] | None


class TeacherAdjointExtractor:
    """Extracts detached teacher trajectories and single-pass layer adjoints.

    Guarantees:
    - Teacher stays permanently in eval() mode (BN running stats never mutated).
    - All teacher parameters have requires_grad=False (skips dW backward kernels).
    - Returned targets and adjoints are strictly detached (zero double backprop).
    """

    def __init__(
        self,
        teacher: PreActResNet,
        knots_per_stage: list[list[int]] | None = None,
    ) -> None:
        self.teacher = teacher
        self.knots_per_stage = knots_per_stage
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    def _assert_frozen_eval(self) -> None:
        if self.teacher.training:
            raise RuntimeError("Teacher MUST remain in eval() mode during extraction")

    def calibrate_knots(
        self,
        train_loader: DataLoader[Any],
        student_ks: list[int],
        max_samples: int = 2048,
        device: torch.device | str = "cuda",
        tau_m: float = 1.0,
    ) -> dict[str, Any]:
        """Compute training-set adjoint action density and DP optimal knots (Theorem 2)."""
        self._assert_frozen_eval()
        dev = torch.device(device)
        num_stages = len(self.teacher.identity_blocks_per_stage)
        if len(student_ks) != num_stages:
            raise ValueError(f"Expected {num_stages} stage K values, got {student_ks}")

        action_sums = [
            np.zeros(n_id, dtype=np.float64) for n_id in self.teacher.identity_blocks_per_stage
        ]
        seen = 0

        for batch in train_loader:
            x = batch[0].to(dev, non_blocking=True)
            if seen >= max_samples:
                break
            rem = max_samples - seen
            if x.shape[0] > rem:
                x = x[:rem]

            x_in = x.detach().requires_grad_(True)
            logits, stage_states, stage_deltas = self.teacher.forward_with_trajectory(x_in)
            psi = decision_margin_functional(logits, tau_m=tau_m)

            # Differentiate wrt states h_{s, 1..N_s} (the output of each pure identity block)
            post_block_states = [states[1:] for states in stage_states]
            stage_adjs = extract_stage_adjoints(psi, post_block_states)

            bsz = int(x.shape[0])
            for s in range(num_stages):
                for l_idx in range(len(stage_adjs[s])):
                    # Exact first-order Adjoint Work |<lambda_{s,l}, Delta h_{s,l}>| (unit-invariant!)
                    lam_flat = stage_adjs[s][l_idx].flatten(1)
                    d_flat = stage_deltas[s][l_idx].detach().flatten(1)
                    work = (lam_flat * d_flat).sum(dim=-1).abs()
                    action_sums[s][l_idx] += float(work.sum().item())
            seen += bsz

        actions_per_stage = [(a_sum / max(seen, 1)).tolist() for a_sum in action_sums]
        adaptive_knots = [
            solve_optimal_knots(actions_per_stage[s], student_ks[s]) for s in range(num_stages)
        ]
        unif_knots = [
            uniform_knots(self.teacher.identity_blocks_per_stage[s], student_ks[s])
            for s in range(num_stages)
        ]
        inv_knots = [
            inverse_action_knots(actions_per_stage[s], student_ks[s]) for s in range(num_stages)
        ]
        eta_per_stage = [
            compute_compression_efficiency_eta(
                actions_per_stage[s], adaptive_knots[s], unif_knots[s]
            )
            for s in range(num_stages)
        ]

        return {
            "calibration_samples": seen,
            "actions_per_stage": actions_per_stage,
            "adaptive_knots": adaptive_knots,
            "uniform_knots": unif_knots,
            "inverse_knots": inv_knots,
            "eta_per_stage": eta_per_stage,
            "eta_mean": float(np.mean(eta_per_stage)),
        }

    def extract_batch_targets(
        self,
        x: torch.Tensor,
        knots_per_stage: list[list[int]] | None = None,
        need_trajectory: bool = True,
        need_adjoints: bool = True,
        adjoint_mode: str = "margin",
        student_logits: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        tau: float = 4.0,
        tau_m: float = 1.0,
    ) -> TeacherTargets:
        """Extract detached logits, knot states/integrals, and (optionally) single-pass adjoints."""
        self._assert_frozen_eval()
        active_knots = knots_per_stage if knots_per_stage is not None else self.knots_per_stage

        if not need_adjoints:
            with torch.no_grad():
                if not need_trajectory:
                    logits = self.teacher(x).detach()
                    return TeacherTargets(
                        logits=logits,
                        stage_knot_states=None,
                        stage_block_deltas=None,
                        stage_knot_adjoints=None,
                        knots_per_stage=None,
                    )
                if active_knots is None:
                    raise ValueError("knots_per_stage is required when need_trajectory=True")
                logits, stage_states, _ = self.teacher.forward_with_trajectory(x)
                knot_states = [
                    [stage_states[s][idx].detach() for idx in active_knots[s]]
                    for s in range(len(active_knots))
                ]
                block_deltas = [
                    [
                        (knot_states[s][k] - knot_states[s][k - 1]).detach()
                        for k in range(1, len(knot_states[s]))
                    ]
                    for s in range(len(active_knots))
                ]
                return TeacherTargets(
                    logits=logits.detach(),
                    stage_knot_states=knot_states,
                    stage_block_deltas=block_deltas,
                    stage_knot_adjoints=None,
                    knots_per_stage=active_knots,
                )

        if active_knots is None:
            raise ValueError("knots_per_stage is required when need_adjoints=True")

        x_in = x.detach().requires_grad_(True)
        logits, stage_states, _ = self.teacher.forward_with_trajectory(x_in)

        if adjoint_mode == "margin":
            psi = decision_margin_functional(logits, tau_m=tau_m)
        elif adjoint_mode == "online_kl":
            if student_logits is None:
                raise ValueError("student_logits required for adjoint_mode='online_kl'")
            p_s = F.softmax(student_logits.detach() / tau, dim=-1)
            p_t = F.softmax(logits.detach() / tau, dim=-1)
            residual = tau * (p_s - p_t)
            psi = (residual * logits).sum(dim=-1)
        elif adjoint_mode == "ce_vanishing":
            if labels is None:
                raise ValueError("labels required for adjoint_mode='ce_vanishing'")
            psi = F.cross_entropy(logits, labels, reduction="none")
        else:
            raise ValueError(f"Unsupported adjoint_mode: {adjoint_mode}")

        selected_states = [
            [stage_states[s][idx] for idx in active_knots[s]]
            for s in range(len(active_knots))
        ]
        # Single backward pass; retain_graph=False frees the entire teacher graph immediately
        stage_adjs = extract_stage_adjoints(psi, selected_states)

        knot_states_det = [[st.detach() for st in stage] for stage in selected_states]
        block_deltas_det = [
            [
                (knot_states_det[s][k] - knot_states_det[s][k - 1]).detach()
                for k in range(1, len(knot_states_det[s]))
            ]
            for s in range(len(active_knots))
        ]

        return TeacherTargets(
            logits=logits.detach(),
            stage_knot_states=knot_states_det,
            stage_block_deltas=block_deltas_det,
            stage_knot_adjoints=stage_adjs,
            knots_per_stage=active_knots,
        )
