"""Standardized clean, OOD CIFAR-100-C, calibration (ECE), and GPU latency evaluation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.config import CIFAR100_MEAN, CIFAR100_STD, DATA_DIR, atomic_write_json
from src.data.cifar100 import CIFAR100BatchPreprocessor, load_cifar100_loaders
from src.data.cifar100c import CORRUPTIONS, ensure_cifar100c
from src.models.preact_resnet import build_model, count_params_m, estimate_flops_g


def compute_ece(probs: torch.Tensor, labels: torch.Tensor, num_bins: int = 15) -> float:
    confidences, preds = probs.max(dim=-1)
    accuracies = preds.eq(labels).float()
    bin_bounds = torch.linspace(0.0, 1.0, num_bins + 1, device=probs.device)
    ece = torch.zeros((), device=probs.device)
    for i in range(num_bins):
        lo, hi = bin_bounds[i], bin_bounds[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        prop = in_bin.float().mean()
        if prop.item() > 0.0:
            acc_bin = accuracies[in_bin].mean()
            conf_bin = confidences[in_bin].mean()
            ece = ece + torch.abs(conf_bin - acc_bin) * prop
    return float(ece.item())


@torch.no_grad()
def evaluate_clean(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
    teacher: nn.Module | None = None,
) -> dict[str, float]:
    model.eval()
    if teacher is not None:
        teacher.eval()
    pre = CIFAR100BatchPreprocessor(device)

    total = 0
    top1_correct = 0
    top5_correct = 0
    agree_count = 0
    loss_sum = 0.0
    all_probs: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for x_u8, y in loader:
        x = pre(x_u8, train=False)
        y_dev = y.to(device, non_blocking=True)
        logits = model(x)
        loss_sum += float(F.cross_entropy(logits, y_dev, reduction="sum").item())

        probs = F.softmax(logits, dim=-1)
        all_probs.append(probs.cpu())
        all_labels.append(y_dev.cpu())

        pred1 = logits.argmax(dim=-1)
        top1_correct += int(pred1.eq(y_dev).sum().item())
        top5 = logits.topk(5, dim=-1).indices
        top5_correct += int(top5.eq(y_dev.unsqueeze(-1)).any(dim=-1).sum().item())

        if teacher is not None:
            t_pred = teacher(x).argmax(dim=-1)
            agree_count += int(pred1.eq(t_pred).sum().item())

        total += int(y_dev.shape[0])

    probs_cat = torch.cat(all_probs, dim=0)
    labels_cat = torch.cat(all_labels, dim=0)
    res = {
        "top1_acc": 100.0 * top1_correct / max(total, 1),
        "top5_acc": 100.0 * top5_correct / max(total, 1),
        "loss": loss_sum / max(total, 1),
        "ece": compute_ece(probs_cat, labels_cat),
    }
    if teacher is not None:
        res["teacher_agreement_rate"] = 100.0 * agree_count / max(total, 1)
    return res


@torch.no_grad()
def evaluate_cifar100c(
    model: nn.Module,
    device: torch.device,
    data_dir: Path | str = DATA_DIR,
    batch_size: int = 256,
) -> dict[str, Any]:
    c_dir, source = ensure_cifar100c(data_dir=data_dir)
    labels_np = np.load(c_dir / "labels.npy").astype(np.int64)
    mean = torch.tensor(CIFAR100_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR100_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    model.eval()
    per_corruption: dict[str, float] = {}
    sev_totals = {sev: [] for sev in range(1, 6)}

    for cname in CORRUPTIONS:
        imgs_np = np.load(c_dir / f"{cname}.npy")  # (50000, 32, 32, 3) uint8
        corr_accs: list[float] = []
        for sev in range(1, 6):
            start = (sev - 1) * 10000
            end = sev * 10000
            sub_imgs = imgs_np[start:end]
            sub_labels = labels_np[start:end]
            correct = 0
            for i in range(0, 10000, batch_size):
                x_u8 = torch.from_numpy(sub_imgs[i : i + batch_size]).permute(0, 3, 1, 2)
                x = (x_u8.to(device=device, dtype=torch.float32, non_blocking=True) / 255.0 - mean) / std
                y = torch.from_numpy(sub_labels[i : i + batch_size]).to(device, non_blocking=True)
                preds = model(x).argmax(dim=-1)
                correct += int(preds.eq(y).sum().item())
            acc = 100.0 * correct / 10000.0
            corr_accs.append(acc)
            sev_totals[sev].append(acc)
        per_corruption[cname] = float(np.mean(corr_accs))

    return {
        "source": source,
        "mean_corrupted_acc": float(np.mean(list(per_corruption.values()))),
        "mean_corruption_error": float(100.0 - np.mean(list(per_corruption.values()))),
        "per_corruption_acc": per_corruption,
        "severity_mean_acc": {str(sev): float(np.mean(vals)) for sev, vals in sev_totals.items()},
    }


@torch.no_grad()
def measure_inference_latency(
    model: nn.Module,
    device: torch.device,
    warmup: int = 30,
    iters: int = 120,
) -> dict[str, float]:
    model.eval()
    params_m = count_params_m(model)
    flops_g = estimate_flops_g(model)

    def time_bs(bs: int) -> float:
        x = torch.randn(bs, 3, 32, 32, device=device, dtype=torch.float32)
        for _ in range(warmup):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        return float((time.perf_counter() - t0) * 1000.0 / iters)

    lat_bs1 = time_bs(1)
    lat_bs128 = time_bs(128)
    throughput = float(128.0 / (lat_bs128 / 1000.0))
    return {
        "params_m": params_m,
        "flops_g": flops_g,
        "latency_bs1_ms": lat_bs1,
        "latency_bs128_ms": lat_bs128,
        "throughput_img_per_sec": throughput,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on CIFAR-100 & CIFAR-100-C")
    parser.add_argument("--arch", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--json-to-update", default=None)
    parser.add_argument("--skip-ood", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_model(args.arch).to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state.get("model_state", state))

    _, _, test_loader = load_cifar100_loaders(batch_size=128)
    clean = evaluate_clean(model, test_loader, device)
    inf = measure_inference_latency(model, device)
    out: dict[str, Any] = {"clean": clean, "inference": inf}
    if not args.skip_ood:
        out["ood_cifar100c"] = evaluate_cifar100c(model, device)

    if args.json_to_update:
        p = Path(args.json_to_update)
        existing = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        existing["inference"] = inf
        if "ood_cifar100c" in out:
            existing["ood_cifar100c"] = out["ood_cifar100c"]
        atomic_write_json(p, existing)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
