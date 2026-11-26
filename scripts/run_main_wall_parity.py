"""M10: Main Benchmark — Pair 1 Equal Wall-Clock GPU Parity (5 baselines x 3 seeds)."""

from __future__ import annotations

import json
import math

from src.config import PARITY_METHODS, RESULTS_DIR, SEEDS
from src.train import parse_args, run_training


def main() -> int:
    profile = json.loads((RESULTS_DIR / "profile_overhead.json").read_text(encoding="utf-8"))
    ad_times = []
    for seed in SEEDS:
        p = RESULTS_DIR / f"main_eq_steps/adflow_kd_s{seed}.json"
        if not p.exists():
            raise FileNotFoundError(f"M09 output required before M10: {p}")
        ad_times.append(float(json.loads(p.read_text(encoding="utf-8"))["train_stats"]["cum_train_gpu_sec"]))
    target_wall_sec = sum(ad_times) / len(ad_times)
    print(f"[M10] Target ADFlow-KD GPU wall-clock budget: {target_wall_sec:.2f}s (mean over 3 seeds)")

    # Refine per-method parity epochs using actual observed ms/step from M09 (more accurate than micro-profile!)
    total = len(PARITY_METHODS) * len(SEEDS)
    idx = 0
    for method in PARITY_METHODS:
        m_times = []
        m_epochs_base = 120
        for seed in SEEDS:
            p = RESULTS_DIR / f"main_eq_steps/{method}_s{seed}.json"
            d = json.loads(p.read_text(encoding="utf-8"))
            m_times.append(float(d["train_stats"]["cum_train_gpu_sec"]))
            m_epochs_base = int(d["train_stats"]["total_epochs"])
        mean_m_sec = sum(m_times) / len(m_times)
        if mean_m_sec > 0:
            est_epochs = max(m_epochs_base, int(math.ceil(m_epochs_base * (target_wall_sec / mean_m_sec))))
        else:
            est_epochs = int(profile["parity_epochs"][method])
        print(f"[M10] Method {method}: base={mean_m_sec:.1f}s -> parity_epochs={est_epochs} (wall stop={target_wall_sec:.1f}s)")

        for seed in SEEDS:
            idx += 1
            exp_id = f"main_wall_{method}_s{seed}"
            print(f"=== [M10 {idx}/{total}] {exp_id} ===")
            args = parse_args(
                [
                    "--exp-id",
                    exp_id,
                    "--group",
                    "main_wall_parity",
                    "--mode",
                    "wall_parity",
                    "--pair",
                    "pair1",
                    "--method",
                    method,
                    "--seed",
                    str(seed),
                    "--epochs",
                    str(est_epochs),
                    "--wall-budget-sec",
                    f"{target_wall_sec:.4f}",
                    "--out-json",
                    f"results/main_wall_parity/{method}_s{seed}.json",
                    "--ckpt-path",
                    f"checkpoints/main_wall_parity/{method}_s{seed}.pt",
                    "--eval-every",
                    "4",
                    "--skip-latency",
                ]
            )
            run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
