"""Non-vanishing Decision-Margin functional (Lemma 1) and single-pass adjoint extraction."""

from __future__ import annotations

import torch


def decision_margin_functional(logits: torch.Tensor, tau_m: float = 1.0) -> torch.Tensor:
    """Compute Lemma 1's label-free Teacher Decision-Margin Functional Psi_margin(z).

    Psi_margin(z) = z_{y_hat} - tau_m * log(sum_{c != y_hat} exp(z_c / tau_m))
    where y_hat = argmax_c z_c. Guarantees ||grad_z Psi||_2 in [sqrt(1 + 1/(C-1)), sqrt(2)].
    """
    if logits.ndim != 2 or logits.shape[-1] < 2:
        raise ValueError(f"logits must have shape (B, C) with C >= 2, got {tuple(logits.shape)}")
    if tau_m <= 0.0:
        raise ValueError(f"tau_m must be positive, got {tau_m}")

    top_idx = logits.argmax(dim=-1, keepdim=True)
    z_top = logits.gather(dim=-1, index=top_idx).squeeze(-1)

    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask.scatter_(-1, top_idx, True)
    masked_logits = logits.masked_fill(mask, float("-inf"))
    other_lse = tau_m * torch.logsumexp(masked_logits / tau_m, dim=-1)
    return z_top - other_lse


def extract_stage_adjoints(
    psi: torch.Tensor,
    stage_trajectories: list[list[torch.Tensor]],
) -> list[list[torch.Tensor]]:
    """Compute exact detached discrete adjoints d(psi.sum())/dh for all selected states in 1 pass.

    Zero double backpropagation: retain_graph=False, create_graph=False, all outputs detached.
    """
    flat_tensors: list[torch.Tensor] = []
    stage_lengths: list[int] = []
    for stage in stage_trajectories:
        stage_lengths.append(len(stage))
        flat_tensors.extend(stage)

    if not flat_tensors:
        return [[] for _ in stage_trajectories]

    grads = torch.autograd.grad(
        outputs=psi.sum(),
        inputs=flat_tensors,
        retain_graph=False,
        create_graph=False,
        allow_unused=False,
    )

    adjoints: list[list[torch.Tensor]] = []
    offset = 0
    for length in stage_lengths:
        stage_grads = [g.detach() for g in grads[offset : offset + length]]
        adjoints.append(stage_grads)
        offset += length
    return adjoints
