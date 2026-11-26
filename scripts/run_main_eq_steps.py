"""M09: Main Benchmark — Pair 1 (PreAct-RN110 -> PreAct-RN32) Equal Steps (6 methods x 3 seeds)."""

from __future__ import annotations

from src.config import MAIN_METHODS, SEEDS, STUDENT_BASE_EPOCHS
from src.train import parse_args, run_training


def main() -> int:
    total = len(MAIN_METHODS) * len(SEEDS)
    idx = 0
    for method in MAIN_METHODS:
        for seed in SEEDS:
            idx += 1
            exp_id = f"main_eq_{method}_s{seed}"
            print(f"=== [M09 {idx}/{total}] {exp_id} ===")
            args = parse_args(
                [
                    "--exp-id",
                    exp_id,
                    "--group",
                    "main_eq_steps",
                    "--mode",
                    "eq_steps",
                    "--pair",
                    "pair1",
                    "--method",
                    method,
                    "--seed",
                    str(seed),
                    "--epochs",
                    str(STUDENT_BASE_EPOCHS),
                    "--out-json",
                    f"results/main_eq_steps/{method}_s{seed}.json",
                    "--ckpt-path",
                    f"checkpoints/main_eq_steps/{method}_s{seed}.pt",
                    "--eval-every",
                    "3",
                    "--skip-latency",
                ]
            )
            run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
