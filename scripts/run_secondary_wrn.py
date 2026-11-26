"""M13: Secondary Width Architecture Pair — PreAct-WRN-52-2 -> PreAct-WRN-22-2 (15 runs)."""

from __future__ import annotations

from src.config import SEEDS, STUDENT_BASE_EPOCHS, WRN_METHODS
from src.train import parse_args, run_training


def main() -> int:
    total = len(WRN_METHODS) * len(SEEDS)
    idx = 0
    for method in WRN_METHODS:
        for seed in SEEDS:
            idx += 1
            exp_id = f"wrn_{method}_s{seed}"
            print(f"=== [M13 {idx}/{total}] {exp_id} ===")
            args = parse_args(
                [
                    "--exp-id",
                    exp_id,
                    "--group",
                    "secondary_wrn",
                    "--mode",
                    "eq_steps",
                    "--pair",
                    "pair2",
                    "--method",
                    method,
                    "--seed",
                    str(seed),
                    "--epochs",
                    str(STUDENT_BASE_EPOCHS),
                    "--out-json",
                    f"results/secondary_wrn/{method}_s{seed}.json",
                    "--ckpt-path",
                    f"checkpoints/secondary_wrn/{method}_s{seed}.pt",
                    "--eval-every",
                    "4",
                    "--skip-latency",
                ]
            )
            run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
