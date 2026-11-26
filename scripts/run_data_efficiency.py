"""M11: Data Efficiency Curves — Pair 1 across 5%, 10%, 25%, 50% of train split (48 runs)."""

from __future__ import annotations

from src.config import CORE_METHODS, SEEDS, STUDENT_BASE_EPOCHS
from src.train import parse_args, run_training

DATA_FRACTIONS = [5, 10, 25, 50]


def main() -> int:
    total = len(DATA_FRACTIONS) * len(CORE_METHODS) * len(SEEDS)
    idx = 0
    for pct in DATA_FRACTIONS:
        frac = pct / 100.0
        for method in CORE_METHODS:
            for seed in SEEDS:
                idx += 1
                exp_id = f"dataeff_{method}_f{pct}_s{seed}"
                print(f"=== [M11 {idx}/{total}] {exp_id} ===")
                args = parse_args(
                    [
                        "--exp-id",
                        exp_id,
                        "--group",
                        "data_efficiency",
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
                        "--data-fraction",
                        str(frac),
                        "--out-json",
                        f"results/data_efficiency/{method}_f{pct}_s{seed}.json",
                        "--eval-every",
                        "5",
                        "--skip-latency",
                    ]
                )
                run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
