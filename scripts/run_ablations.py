"""M14: Comprehensive Ablation Suite on Pair 1 (Components, Inverse Knots, Lambda, Gamma, Adjoint)."""

from __future__ import annotations

from src.config import SEEDS, STUDENT_BASE_EPOCHS
from src.train import parse_args, run_training


def _run_ablation(name: str, seed: int, extra_flags: list[str]) -> None:
    exp_id = f"{name}_s{seed}"
    args = parse_args(
        [
            "--exp-id",
            exp_id,
            "--group",
            "ablations",
            "--mode",
            "ablation",
            "--pair",
            "pair1",
            "--method",
            "adflow_kd",
            "--seed",
            str(seed),
            "--epochs",
            str(STUDENT_BASE_EPOCHS),
            "--out-json",
            f"results/ablations/{name}_s{seed}.json",
            "--eval-every",
            "4",
            "--skip-latency",
            *extra_flags,
        ]
    )
    run_training(args)


def main() -> int:
    jobs: list[tuple[str, int, list[str]]] = []

    # 1. Component Removal & Adversarial Inverse-Knots Control (3 seeds)
    for seed in SEEDS:
        # + Adaptive knots only (unweighted state MSE, no flow/dir)
        jobs.append(("ab_adapt_knots", seed, ["--knot-mode", "adaptive", "--no-weights", "--no-flow", "--no-dir"]))
        # + Adaptive knots + adjoint weights (state only, no flow/dir)
        jobs.append(("ab_adapt_weights", seed, ["--knot-mode", "adaptive", "--no-flow", "--no-dir"]))
        # + Adaptive knots + adjoint weights + block integral flow (no SPD directional term)
        jobs.append(("ab_adapt_flow", seed, ["--knot-mode", "adaptive", "--no-dir"]))
        # Adversarial control: inverse-action knots with full loss
        jobs.append(("ab_inverse_knots", seed, ["--knot-mode", "inverse"]))

    # 2. Lambda_flow sweep (2 seeds: 42, 123; lambda=1.0 reused from M09)
    for lam in ("0.1", "0.5", "2.0", "5.0"):
        for seed in (42, 123):
            jobs.append((f"ab_lambda_{lam}", seed, ["--lambda-flow", lam]))

    # 3. Gamma_dir sweep (2 seeds: 42, 123; gamma=1.0 reused from M09)
    for gam in ("0.0", "0.25", "4.0"):
        for seed in (42, 123):
            jobs.append((f"ab_gamma_{gam}", seed, ["--gamma-dir", gam]))

    # 4. Adjoint target ablation (2 seeds: 42, 123; margin reused from M09)
    for adj in ("online_kl", "ce_vanishing"):
        for seed in (42, 123):
            jobs.append((f"ab_adj_{adj}", seed, ["--adjoint-mode", adj]))

    total = len(jobs)
    for idx, (name, seed, flags) in enumerate(jobs, start=1):
        print(f"=== [M14 {idx}/{total}] {name}_s{seed} ===")
        _run_ablation(name, seed, flags)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
