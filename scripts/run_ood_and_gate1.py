"""M15: Evaluate saved checkpoints on CIFAR-100-C OOD and compute GATE 1 statistical summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

from src.config import (
    CORE_METHODS,
    MAIN_METHODS,
    PARITY_METHODS,
    RESULTS_DIR,
    SEEDS,
    WRN_METHODS,
    atomic_write_json,
)
from src.eval import evaluate_cifar100c
from src.models.preact_resnet import build_model


def eval_json_ood(json_path: Path, device: torch.device) -> dict[str, Any]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if "ood_cifar100c" in data and "mean_corrupted_acc" in data["ood_cifar100c"]:
        print(f"[SKIP_OOD] {json_path.name}: mCA={data['ood_cifar100c']['mean_corrupted_acc']:.2f}%")
        return data
    ckpt_str = data.get("ckpt_path")
    if not ckpt_str or not Path(ckpt_str).exists():
        raise FileNotFoundError(f"Checkpoint missing for OOD eval: {ckpt_str} (from {json_path})")
    model = build_model(data["arch"]).to(device)
    state = torch.load(ckpt_str, map_location=device, weights_only=True)
    model.load_state_dict(state.get("model_state", state))
    ood = evaluate_cifar100c(model, device)
    data["ood_cifar100c"] = ood
    atomic_write_json(json_path, data)
    print(f"[OOD DONE] {json_path.name}: mCA={ood['mean_corrupted_acc']:.2f}% ({ood['source']})")
    del model
    torch.cuda.empty_cache()
    return data


def agg_metric(paths: list[Path], getter: Any) -> dict[str, Any]:
    vals = [float(getter(json.loads(p.read_text(encoding="utf-8")))) for p in paths]
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return {"mean": mean, "std": std, "values": vals}


def paired_ttest(vals_a: list[float], vals_b: list[float]) -> dict[str, float]:
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    mean_diff = float(np.mean(diff))
    if len(vals_a) < 2 or np.allclose(diff, diff[0]):
        t_stat = float("inf") if mean_diff > 0 else (float("-inf") if mean_diff < 0 else 0.0)
        p_val = 0.0 if abs(mean_diff) > 1e-12 else 1.0
    else:
        res = stats.ttest_rel(vals_a, vals_b)
        t_stat = float(res.statistic)
        p_val = float(res.pvalue)
    return {"mean_diff": mean_diff, "t_stat": t_stat, "p_value": p_val}


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Run OOD CIFAR-100-C on all checkpointed groups
    targets: list[Path] = [
        RESULTS_DIR / "teachers/preact_resnet110.json",
        RESULTS_DIR / "teachers/preact_wrn52_2.json",
    ]
    for m in MAIN_METHODS:
        for s in SEEDS:
            targets.append(RESULTS_DIR / f"main_eq_steps/{m}_s{s}.json")
    for m in PARITY_METHODS:
        for s in SEEDS:
            targets.append(RESULTS_DIR / f"main_wall_parity/{m}_s{s}.json")
    for stu in ("preact_resnet20", "preact_resnet44"):
        for m in CORE_METHODS:
            for s in SEEDS:
                targets.append(RESULTS_DIR / f"compression_sweep/{stu}_{m}_s{s}.json")
    for m in WRN_METHODS:
        for s in SEEDS:
            targets.append(RESULTS_DIR / f"secondary_wrn/{m}_s{s}.json")

    ood_summary: dict[str, Any] = {"runs": {}}
    for p in targets:
        d = eval_json_ood(p, device)
        ood_summary["runs"][str(p.relative_to(RESULTS_DIR))] = {
            "clean_acc": d["eval"]["best_val_test_acc"],
            "ood_mca": d["ood_cifar100c"]["mean_corrupted_acc"],
            "ood_source": d["ood_cifar100c"]["source"],
        }
    atomic_write_json(RESULTS_DIR / "ood_cifar100c/summary.json", ood_summary)

    # 2. Aggregate GATE 1 statistical comparison
    eq_clean: dict[str, Any] = {}
    eq_ood: dict[str, Any] = {}
    eq_time: dict[str, Any] = {}
    for m in MAIN_METHODS:
        ps = [RESULTS_DIR / f"main_eq_steps/{m}_s{s}.json" for s in SEEDS]
        eq_clean[m] = agg_metric(ps, lambda d: d["eval"]["best_val_test_acc"])
        eq_ood[m] = agg_metric(ps, lambda d: d["ood_cifar100c"]["mean_corrupted_acc"])
        eq_time[m] = agg_metric(ps, lambda d: d["train_stats"]["cum_train_gpu_sec"])

    wall_clean: dict[str, Any] = {}
    wall_ood: dict[str, Any] = {}
    for m in MAIN_METHODS:
        folder = "main_eq_steps" if m == "adflow_kd" else "main_wall_parity"
        ps = [RESULTS_DIR / f"{folder}/{m}_s{s}.json" for s in SEEDS]
        wall_clean[m] = agg_metric(ps, lambda d: d["eval"]["best_val_test_acc"])
        wall_ood[m] = agg_metric(ps, lambda d: d["ood_cifar100c"]["mean_corrupted_acc"])

    ttests: dict[str, Any] = {}
    for m in ("kd_fwd", "fitnets_unif", "kd_noise", "dkd"):
        ttests[f"eq_clean_adflow_vs_{m}"] = paired_ttest(
            eq_clean["adflow_kd"]["values"], eq_clean[m]["values"]
        )
        ttests[f"wall_clean_adflow_vs_{m}"] = paired_ttest(
            wall_clean["adflow_kd"]["values"], wall_clean[m]["values"]
        )
        ttests[f"eq_ood_adflow_vs_{m}"] = paired_ttest(
            eq_ood["adflow_kd"]["values"], eq_ood[m]["values"]
        )

    beats_kd_eq = eq_clean["adflow_kd"]["mean"] > eq_clean["kd_fwd"]["mean"]
    beats_fit_eq = eq_clean["adflow_kd"]["mean"] > eq_clean["fitnets_unif"]["mean"]
    beats_kd_ood = eq_ood["adflow_kd"]["mean"] > eq_ood["kd_fwd"]["mean"]
    gate1_status = "PASS_POSITIVE" if (beats_kd_eq and beats_fit_eq) or beats_kd_ood else "PASS_HONEST_TRADEOFF"

    gate1 = {
        "gate1_status": gate1_status,
        "pair1_eq_steps_clean": eq_clean,
        "pair1_eq_steps_ood": eq_ood,
        "pair1_eq_steps_time": eq_time,
        "pair1_wall_parity_clean": wall_clean,
        "pair1_wall_parity_ood": wall_ood,
        "paired_ttests": ttests,
    }
    atomic_write_json(RESULTS_DIR / "gate1_summary.json", gate1)
    print(f"[M15 GATE 1] Status={gate1_status}")
    for m in MAIN_METHODS:
        print(
            f"  {m:13s} | EqSteps: {eq_clean[m]['mean']:.2f}+-{eq_clean[m]['std']:.2f} "
            f"| WallPar: {wall_clean[m]['mean']:.2f}+-{wall_clean[m]['std']:.2f} "
            f"| OOD mCA: {eq_ood[m]['mean']:.2f}+-{eq_ood[m]['std']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
