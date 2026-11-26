"""CIFAR-native Pre-Activation Residual Networks with exact additive within-stage streams."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelSpec:
    blocks_per_stage: int
    channels: tuple[int, int, int]


MODEL_SPECS: dict[str, ModelSpec] = {
    "preact_resnet110": ModelSpec(blocks_per_stage=18, channels=(16, 32, 64)),
    "preact_resnet44": ModelSpec(blocks_per_stage=7, channels=(16, 32, 64)),
    "preact_resnet32": ModelSpec(blocks_per_stage=5, channels=(16, 32, 64)),
    "preact_resnet20": ModelSpec(blocks_per_stage=3, channels=(16, 32, 64)),
    "preact_wrn52_2": ModelSpec(blocks_per_stage=8, channels=(32, 64, 128)),
    "preact_wrn22_2": ModelSpec(blocks_per_stage=3, channels=(32, 64, 128)),
}


class PreActBasicBlock(nn.Module):
    """Pre-Activation BasicBlock (He et al., 2016b).

    When stride == 1 and in_channels == out_channels, uses a pure identity shortcut
    so h_{l} = h_{l-1} + F_l(h_{l-1}) holds identically with zero post-add nonlinearity.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=False)
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.has_projection = (stride != 1) or (in_channels != out_channels)
        self.shortcut: nn.Module | None = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
            if self.has_projection
            else None
        )

    def forward_with_delta(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        preact = self.relu1(self.bn1(x))
        shortcut = self.shortcut(preact) if self.shortcut is not None else x
        delta = self.conv2(self.relu2(self.bn2(self.conv1(preact))))
        return shortcut + delta, delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_delta(x)
        return out


class PreActStage(nn.Module):
    """Single resolution stage: 1 transition block (index 0) + N_s pure identity blocks."""

    def __init__(self, in_channels: int, out_channels: int, num_blocks: int, stride: int) -> None:
        super().__init__()
        if num_blocks < 2:
            raise ValueError(f"Each stage requires >=2 blocks (1 transition + >=1 identity), got {num_blocks}")
        self.transition = PreActBasicBlock(in_channels, out_channels, stride=stride)
        self.identity_blocks = nn.ModuleList(
            [PreActBasicBlock(out_channels, out_channels, stride=1) for _ in range(num_blocks - 1)]
        )
        self.num_identity_blocks = num_blocks - 1
        self.out_channels = out_channels

    def forward_with_trajectory(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        h = self.transition(x)
        states: list[torch.Tensor] = [h]
        deltas: list[torch.Tensor] = []
        for blk in self.identity_blocks:
            h, delta = blk.forward_with_delta(h)
            states.append(h)
            deltas.append(delta)
        return h, states, deltas


class PreActResNet(nn.Module):
    """Multi-stage CIFAR-native Pre-Activation ResNet / WideResNet."""

    def __init__(
        self,
        blocks_per_stage: int,
        channels: tuple[int, int, int] = (16, 32, 64),
        num_classes: int = 100,
    ) -> None:
        super().__init__()
        self.blocks_per_stage = blocks_per_stage
        self.channels = channels
        self.num_classes = num_classes
        self.identity_blocks_per_stage = [blocks_per_stage - 1] * 3

        self.stem = nn.Conv2d(3, channels[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.stages = nn.ModuleList(
            [
                PreActStage(channels[0], channels[0], blocks_per_stage, stride=1),
                PreActStage(channels[0], channels[1], blocks_per_stage, stride=2),
                PreActStage(channels[1], channels[2], blocks_per_stage, stride=2),
            ]
        )
        self.final_bn = nn.BatchNorm2d(channels[2])
        self.final_relu = nn.ReLU(inplace=False)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(channels[2], num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        res_scale = 1.0 / (self.blocks_per_stage**0.5)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.01)
                nn.init.zeros_(m.bias)
        # Depth-aware residual branch scaling prevents variance explosion in 110-layer PreAct ResNets
        for m in self.modules():
            if isinstance(m, PreActBasicBlock):
                with torch.no_grad():
                    m.conv2.weight.mul_(res_scale)

    def forward_with_trajectory(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[list[torch.Tensor]], list[list[torch.Tensor]]]:
        h = self.stem(x)
        stage_states: list[list[torch.Tensor]] = []
        stage_deltas: list[list[torch.Tensor]] = []
        for stage in self.stages:
            h, states, deltas = stage.forward_with_trajectory(h)
            stage_states.append(states)
            stage_deltas.append(deltas)
        out = self.final_relu(self.final_bn(h))
        pooled = self.avgpool(out).flatten(1)
        logits = self.fc(pooled)
        return logits, stage_states, stage_deltas

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_with_trajectory(x)
        return logits


def build_model(name: str, num_classes: int = 100) -> PreActResNet:
    if name not in MODEL_SPECS:
        raise ValueError(f"Unknown model name '{name}'. Valid options: {sorted(MODEL_SPECS)}")
    spec = MODEL_SPECS[name]
    return PreActResNet(
        blocks_per_stage=spec.blocks_per_stage,
        channels=spec.channels,
        num_classes=num_classes,
    )


def count_params_m(model: nn.Module) -> float:
    return float(sum(p.numel() for p in model.parameters()) / 1e6)


def estimate_flops_g(model: nn.Module, input_shape: tuple[int, int, int, int] = (1, 3, 32, 32)) -> float:
    """Count exact Conv2d + Linear FLOPs (2 * MACs) in GFLOPs for a single forward pass."""
    total_flops = 0
    handles = []

    def conv_hook(module: nn.Conv2d, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_flops
        batch, out_c, out_h, out_w = out.shape
        k_h, k_w = module.kernel_size
        in_c = module.in_channels // module.groups
        macs = batch * out_c * out_h * out_w * in_c * k_h * k_w
        total_flops += 2 * macs

    def linear_hook(module: nn.Linear, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_flops
        batch = out.shape[0]
        total_flops += 2 * batch * module.in_features * module.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    device = next(model.parameters()).device
    model.eval()
    try:
        with torch.no_grad():
            dummy = torch.zeros(input_shape, device=device, dtype=torch.float32)
            model(dummy)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return float(total_flops / 1e9)
