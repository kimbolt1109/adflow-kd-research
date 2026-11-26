"""M12: Depth Compression Sweep — Pair 1b (RN110->RN20, 6x) & Pair 1c (RN110->RN44, 2.6x)."""

from __future__ import annotations

from src.config import CORE_METHODS, PAIRS, SEEDS, STUDENT_BASE_EPOCHS
from src.train import parse_args, run_training


def main() -> int:
    sweep_pairs = ("pair1b", "pair1c")
    total = len(sweep_pairs) * len(CORE_METHODS) * len(SEEDS)
    idx = 0
    for pair_key in sweep_pairs:
        stu = PAIRS[pair_key].student
        for method in CORE_METHODS:
            for seed in SEEDS:
                idx += 1
                exp_id = f"sweep_{stu}_{method}_s{seed}"
                print(f"=== [M12 {idx}/{total}] {exp_id} ===")
                args = parse_args(
                    [
                        "--exp-id",
                        exp_id,
                        "--group",
                        "compression_sweep",
                        "--mode",
                        "eq_steps",
                        "--pair",
                        pair_key,
                        "--method",
                        method,
                        "--seed",
                        str(seed),
                        "--epochs",
                        str(STUDENT_BASE_EPOCHS),
                        "--out-json",
                        f"results/compression_sweep/{stu}_{method}_s{seed}.json",
                        "--ckpt-path",
                        f"checkpoints/compression_sweep/{stu}_{method}_s{seed}.pt",
                        "--eval-every",
                        "4",
                        "--skip-latency",
                    ]
                )
                run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
