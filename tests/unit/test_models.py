"""Unit tests for CIFAR-native Pre-Activation ResNet/WRN architectures."""

from __future__ import annotations

import torch
from torch import nn

from src.models.preact_resnet import (
    MODEL_SPECS,
    build_model,
    count_params_m,
    estimate_flops_g,
)


def test_all_model_variants_shapes_and_param_counts() -> None:
    x = torch.randn(4, 3, 32, 32)
    expected_params = {
        "preact_resnet110": (1.5, 2.0),
        "preact_resnet44": (0.55, 0.8),
        "preact_resnet32": (0.4, 0.55),
        "preact_resnet20": (0.2, 0.35),
        "preact_wrn52_2": (2.6, 3.4),
        "preact_wrn22_2": (0.9, 1.3),
    }
    for name, spec in MODEL_SPECS.items():
        model = build_model(name, num_classes=100)
        model.eval()
        with torch.no_grad():
            logits, stage_states, stage_deltas = model.forward_with_trajectory(x)
        assert logits.shape == (4, 100)
        assert len(stage_states) == 3 and len(stage_deltas) == 3
        for s in range(3):
            n_id = spec.blocks_per_stage - 1
            assert len(stage_states[s]) == n_id + 1
            assert len(stage_deltas[s]) == n_id
            base_shape = stage_states[s][0].shape
            assert base_shape[1] == spec.channels[s]
            assert all(st.shape == base_shape for st in stage_states[s])
            assert all(dl.shape == base_shape for dl in stage_deltas[s])

        p_m = count_params_m(model)
        lo, hi = expected_params[name]
        assert lo <= p_m <= hi, f"{name} params={p_m:.3f}M outside [{lo}, {hi}]"
        flops = estimate_flops_g(model)
        assert flops > 0.01


def test_exact_additive_telescope_identity() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 3, 32, 32)
    for name in MODEL_SPECS:
        model = build_model(name, num_classes=100)
        model.eval()
        with torch.no_grad():
            _, stage_states, stage_deltas = model.forward_with_trajectory(x)
        for s in range(3):
            reconstructed = stage_states[s][0] + sum(stage_deltas[s])
            assert torch.allclose(stage_states[s][-1], reconstructed, atol=1e-5, rtol=1e-5), (
                f"Telescope violation in {name} stage {s}"
            )


def test_no_inplace_relu() -> None:
    for name in MODEL_SPECS:
        model = build_model(name, num_classes=100)
        for mod in model.modules():
            if isinstance(mod, nn.ReLU):
                assert mod.inplace is False, f"Found in-place ReLU in {name}"
