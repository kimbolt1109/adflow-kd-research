"""Knowledge Distillation loss functions: Forward-KL KD, DKD, FitNets, and ADFlow-KD."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from src.models.teacher_extractor import TeacherTargets


def forward_kl_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.9,
    tau: float = 4.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Standard Hinton et al. (2015) Forward-KL KD with exact batchmean * T^2 scaling."""
    loss_ce = F.cross_entropy(student_logits, labels)
    log_p_s = F.log_softmax(student_logits / tau, dim=-1)
    p_t = F.softmax(teacher_logits.detach() / tau, dim=-1)
    loss_kl = F.kl_div(log_p_s, p_t, reduction="batchmean") * (tau * tau)
    total = (1.0 - alpha) * loss_ce + alpha * loss_kl
    return total, {"ce": float(loss_ce.item()), "kd": float(loss_kl.item())}


def _get_gt_mask(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask.scatter_(1, labels.view(-1, 1), True)
    return mask


def dkd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    alpha_dkd: float = 1.0,
    beta_dkd: float = 8.0,
    tau: float = 4.0,
    warmup_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Decoupled Knowledge Distillation (Zhao et al., CVPR 2022) with numerical guards."""
    loss_ce = F.cross_entropy(student_logits, labels)
    gt_mask = _get_gt_mask(student_logits, labels)
    other_mask = ~gt_mask

    pred_s = F.softmax(student_logits / tau, dim=-1)
    pred_t = F.softmax(teacher_logits.detach() / tau, dim=-1)

    s_t = (pred_s * gt_mask).sum(dim=1, keepdim=True)
    s_nt = (pred_s * other_mask).sum(dim=1, keepdim=True)
    t_t = (pred_t * gt_mask).sum(dim=1, keepdim=True)
    t_nt = (pred_t * other_mask).sum(dim=1, keepdim=True)

    p_s_bin = torch.cat([s_t, s_nt], dim=1).clamp(min=1e-7)
    p_t_bin = torch.cat([t_t, t_nt], dim=1).clamp(min=1e-7)
    tckd = (
        F.kl_div(torch.log(p_s_bin), p_t_bin, reduction="batchmean") * (tau * tau)
    )

    # Non-target class distribution (mask target logit to large negative value)
    large_neg = 1e4
    s_non_target = student_logits / tau - large_neg * gt_mask.float()
    t_non_target = teacher_logits.detach() / tau - large_neg * gt_mask.float()
    log_p_s_nt = F.log_softmax(s_non_target, dim=-1)
    p_t_nt = F.softmax(t_non_target, dim=-1)
    nckd = F.kl_div(log_p_s_nt, p_t_nt, reduction="batchmean") * (tau * tau)

    loss_dkd = warmup_weight * (alpha_dkd * tckd + beta_dkd * nckd)
    total = loss_ce + loss_dkd
    return total, {
        "ce": float(loss_ce.item()),
        "tckd": float(tckd.item()),
        "nckd": float(nckd.item()),
    }


def adflow_kd_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    student_states: list[list[torch.Tensor]],
    student_deltas: list[list[torch.Tensor]],
    targets: TeacherTargets,
    alpha: float = 0.9,
    tau: float = 4.0,
    lambda_flow: float = 1.0,
    beta: float = 1.0,
    gamma_dir: float = 1.0,
    use_weights: bool = True,
    use_flow: bool = True,
    use_dir: bool = True,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact ADFlow-KD objective Eq. (12)-(14).

    Limiting cases (Proposition 1):
    - lambda_flow == 0 -> exact Forward-KL KD.
    - use_weights=False, use_flow=False, use_dir=False, uniform knots -> normalized FitNets/PKD.
    """
    base_loss, metrics = forward_kl_kd_loss(
        student_logits, targets.logits, labels, alpha=alpha, tau=tau
    )

    if lambda_flow == 0.0:
        metrics.update({"state": 0.0, "flow": 0.0})
        return base_loss, metrics

    if targets.stage_knot_states is None:
        raise ValueError("targets.stage_knot_states required when lambda_flow > 0")

    num_stages = len(student_states)
    stage_state_losses: list[torch.Tensor] = []
    stage_flow_losses: list[torch.Tensor] = []

    for s in range(num_stages):
        s_states = student_states[s]
        t_states = targets.stage_knot_states[s]
        k_plus_1 = len(s_states)

        if use_weights and targets.stage_knot_adjoints is not None and targets.stage_block_deltas is not None:
            # Exact unit-invariant interval adjoint work weights |<lambda_{s,k}, Delta H_{s,k}>|
            adjs = targets.stage_knot_adjoints[s]
            t_deltas = targets.stage_block_deltas[s]
            work_vals = [
                (adjs[k].flatten(1) * t_deltas[k - 1].flatten(1)).sum(dim=-1).abs()
                for k in range(1, k_plus_1)
            ]
            # Knot 0 (stage entry) uses mean stage work weight 1.0
            mean_work = torch.stack(work_vals, dim=0).mean(dim=0) + eps
            weights = [torch.ones_like(mean_work)] + [
                torch.clamp(w / mean_work, min=0.25, max=3.0) for w in work_vals
            ]
        else:
            bsz = s_states[0].shape[0]
            ones = torch.ones(bsz, device=s_states[0].device, dtype=s_states[0].dtype)
            weights = [ones] * k_plus_1

        # Eq. (13): stage-normalized isotropic Grönwall remainder control
        stage_state_energy = (
            torch.stack([t_st.flatten(1).pow(2).sum(dim=-1) for t_st in t_states], dim=0).mean(dim=0)
            + eps
        )
        s_terms: list[torch.Tensor] = []
        for k in range(k_plus_1):
            diff = (s_states[k] - t_states[k]).flatten(1)
            s_terms.append((weights[k] * diff.pow(2).sum(dim=-1) / stage_state_energy).mean())
        stage_state_losses.append(torch.stack(s_terms).mean())

        # Eq. (12): temperature-aligned first-order margin-preserving adjoint projection
        if use_dir and gamma_dir > 0.0 and targets.stage_knot_adjoints is not None:
            f_terms: list[torch.Tensor] = []
            for k in range(k_plus_1):
                diff = (s_states[k] - t_states[k]).flatten(1)
                lam = targets.stage_knot_adjoints[s][k].flatten(1)
                margin_err = (lam * diff).sum(dim=-1) / tau
                proj_loss = F.huber_loss(margin_err, torch.zeros_like(margin_err), delta=5.0)
                f_terms.append(gamma_dir * proj_loss)
            stage_flow_losses.append(torch.stack(f_terms).mean())
        elif use_flow and beta > 0.0 and targets.stage_block_deltas is not None:
            # Optional ablation path: isotropic block-integral matching when use_dir=False, use_flow=True
            t_deltas = targets.stage_block_deltas[s]
            s_deltas = student_deltas[s]
            stage_delta_energy = (
                torch.stack([td.flatten(1).pow(2).sum(dim=-1) for td in t_deltas], dim=0).mean(dim=0)
                + eps
            )
            f_terms = []
            for k in range(1, k_plus_1):
                err = (s_deltas[k - 1] - t_deltas[k - 1]).flatten(1)
                f_terms.append((weights[k] * err.pow(2).sum(dim=-1) / stage_delta_energy).mean())
            stage_flow_losses.append(torch.stack(f_terms).mean())

    loss_state = torch.stack(stage_state_losses).mean()
    loss_flow = (
        torch.stack(stage_flow_losses).mean()
        if stage_flow_losses
        else torch.zeros((), device=student_logits.device, dtype=student_logits.dtype)
    )
    total = base_loss + lambda_flow * (loss_state + beta * loss_flow)
    metrics.update({"state": float(loss_state.item()), "flow": float(loss_flow.item())})
    return total, metrics
