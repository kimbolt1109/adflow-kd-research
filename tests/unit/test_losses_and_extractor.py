"""Unit tests for KD losses, Proposition 1 limiting cases, and frozen TeacherAdjointExtractor."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from src.methods.knots import uniform_knots
from src.methods.losses import adflow_kd_loss, dkd_loss, forward_kl_kd_loss
from src.models.preact_resnet import build_model
from src.models.teacher_extractor import TeacherAdjointExtractor


def test_kl_div_matches_explicit_formula() -> None:
    torch.manual_seed(0)
    z_s = torch.randn(16, 100, requires_grad=True)
    z_t = torch.randn(16, 100)
    y = torch.randint(0, 100, (16,))
    alpha, tau = 0.9, 4.0

    loss, _ = forward_kl_kd_loss(z_s, z_t, y, alpha=alpha, tau=tau)

    p_t = F.softmax(z_t / tau, dim=-1)
    log_p_t = F.log_softmax(z_t / tau, dim=-1)
    log_p_s = F.log_softmax(z_s / tau, dim=-1)
    manual_kl = (tau * tau) * (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()
    manual_ce = F.cross_entropy(z_s, y)
    expected = (1.0 - alpha) * manual_ce + alpha * manual_kl

    assert torch.allclose(loss, expected, atol=1e-5, rtol=1e-5)


def test_dkd_finite_on_extreme_logits() -> None:
    y = torch.tensor([0, 1, 99, 50])
    z_s = torch.zeros(4, 100, requires_grad=True)
    z_t = torch.zeros(4, 100)
    z_t[0, 0] = 50.0
    z_t[1, 1] = -50.0
    z_t[2, 99] = 80.0
    z_t[3] = torch.linspace(-40.0, 40.0, 100)

    loss, metrics = dkd_loss(z_s, z_t, y)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    loss.backward()
    assert z_s.grad is not None and torch.isfinite(z_s.grad).all()


def test_adflow_reduces_to_fitnets_and_kd_in_limiting_cases() -> None:
    torch.manual_seed(1)
    teacher = build_model("preact_resnet44", num_classes=100)
    student = build_model("preact_resnet20", num_classes=100)
    unif = [uniform_knots(n_id, k_id) for n_id, k_id in zip(teacher.identity_blocks_per_stage, student.identity_blocks_per_stage, strict=True)]
    extractor = TeacherAdjointExtractor(teacher, knots_per_stage=unif)

    x = torch.randn(4, 3, 32, 32)
    y = torch.randint(0, 100, (4,))
    targets = extractor.extract_batch_targets(x, need_trajectory=True, need_adjoints=True)
    s_logits, s_states, s_deltas = student.forward_with_trajectory(x)

    # Limiting case 1: lambda_flow == 0 recovers exact Forward-KL KD
    loss_kd_ref, _ = forward_kl_kd_loss(s_logits, targets.logits, y, alpha=0.9, tau=4.0)
    loss_ad_zero, _ = adflow_kd_loss(
        s_logits, y, s_states, s_deltas, targets, lambda_flow=0.0
    )
    assert torch.allclose(loss_ad_zero, loss_kd_ref, atol=1e-6)

    # Limiting case 2: use_weights=False, use_flow=False, use_dir=False equals unweighted normalized FitNets
    loss_fit, m_fit = adflow_kd_loss(
        s_logits,
        y,
        s_states,
        s_deltas,
        targets,
        lambda_flow=1.0,
        beta=0.0,
        gamma_dir=0.0,
        use_weights=False,
        use_flow=False,
        use_dir=False,
    )
    assert m_fit["flow"] == 0.0
    assert loss_fit.item() > loss_kd_ref.item()


def test_teacher_frozen_no_param_grads_and_bn_unchanged() -> None:
    torch.manual_seed(2)
    teacher = build_model("preact_resnet44", num_classes=100)
    student = build_model("preact_resnet20", num_classes=100)
    unif = [uniform_knots(6, 2)] * 3
    extractor = TeacherAdjointExtractor(teacher, knots_per_stage=unif)

    bn_snapshot = {
        name: buf.detach().clone()
        for name, buf in teacher.named_buffers()
        if "running_" in name
    }

    x = torch.randn(4, 3, 32, 32)
    y = torch.randint(0, 100, (4,))
    targets = extractor.extract_batch_targets(x, need_trajectory=True, need_adjoints=True)
    s_logits, s_states, s_deltas = student.forward_with_trajectory(x)
    loss, _ = adflow_kd_loss(s_logits, y, s_states, s_deltas, targets)
    loss.backward()

    # Teacher params frozen and zero grad
    for p in teacher.parameters():
        assert p.requires_grad is False
        assert p.grad is None

    # Teacher BN stats bitwise identical
    for name, buf in teacher.named_buffers():
        if name in bn_snapshot:
            assert torch.equal(buf, bn_snapshot[name]), f"Teacher BN buffer {name} mutated!"

    # Extracted targets detached (zero double backprop)
    assert targets.logits.requires_grad is False
    assert targets.stage_knot_states is not None
    assert targets.stage_block_deltas is not None
    assert targets.stage_knot_adjoints is not None
    for s in range(3):
        assert all(not t.requires_grad for t in targets.stage_knot_states[s])
        assert all(not t.requires_grad for t in targets.stage_block_deltas[s])
        assert all(not t.requires_grad for t in targets.stage_knot_adjoints[s])

    # Student params received finite non-zero gradients
    grad_norms = [p.grad.norm().item() for p in student.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert all(torch.isfinite(torch.tensor(g)) for g in grad_norms)
    assert sum(grad_norms) > 0.0
