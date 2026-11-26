"""Unified training loop for Teacher pretraining and all Student distillation methods.

Enforces:
- Strict GPU-synchronized wall-clock training timer (excludes validation & I/O).
- Idempotent skip if out_json already exists with status == 'complete' (unless --force).
- Strict validation-split checkpoint selection (zero test-set leakage).
- Strict FP32 precision for Turing GTX 1650.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from src.config import (
    ALPHA_KD,
    BASE_LR,
    BATCH_SIZE,
    BETA_FLOW,
    DATA_DIR,
    DKD_ALPHA,
    DKD_BETA,
    DKD_WARMUP_EPOCHS,
    GAMMA_DIR,
    LAMBDA_FLOW,
    MOMENTUM,
    NOISE_EPS,
    PAIRS,
    TAU_KD,
    WARMUP_EPOCHS,
    WEIGHT_DECAY,
    atomic_write_json,
    get_git_commit,
    get_hardware_info,
    set_deterministic_seed,
    utc_now,
)
from src.data.cifar100 import CIFAR100BatchPreprocessor, load_cifar100_loaders
from src.eval import evaluate_clean, measure_inference_latency
from src.methods.knots import uniform_knots
from src.methods.losses import adflow_kd_loss, dkd_loss, forward_kl_kd_loss
from src.models.preact_resnet import PreActResNet, build_model
from src.models.teacher_extractor import TeacherAdjointExtractor


def build_lr_lambda(total_epochs: int, warmup_epochs: int) -> Any:
    def lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return lr_lambda


def resolve_knots(
    teacher: PreActResNet,
    student: PreActResNet,
    knot_mode: str,
    knots_file: Path | None,
    train_loader: Any,
    device: torch.device,
) -> tuple[list[list[int]], list[float] | None]:
    student_ks = student.identity_blocks_per_stage
    if knot_mode == "uniform":
        return [
            uniform_knots(n_id, k_id)
            for n_id, k_id in zip(teacher.identity_blocks_per_stage, student_ks, strict=True)
        ], None

    cal_data: dict[str, Any] | None = None
    if knots_file is not None and knots_file.exists():
        cal_data = json.loads(knots_file.read_text(encoding="utf-8"))
    else:
        extractor = TeacherAdjointExtractor(teacher)
        pre = CIFAR100BatchPreprocessor(device)

        class _PreprocessedLoader:
            def __iter__(self) -> Any:
                for x_u8, y in train_loader:
                    yield pre(x_u8, train=False), y

        cal_data = extractor.calibrate_knots(
            _PreprocessedLoader(), student_ks=student_ks, max_samples=2048, device=device  # type: ignore[arg-type]
        )
        if knots_file is not None:
            atomic_write_json(knots_file, cal_data)

    if knot_mode == "adaptive":
        return cal_data["adaptive_knots"], cal_data.get("eta_per_stage")
    if knot_mode == "inverse":
        return cal_data["inverse_knots"], cal_data.get("eta_per_stage")
    raise ValueError(f"Unsupported knot_mode: {knot_mode}")


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    out_path = Path(args.out_json)
    if out_path.exists() and not args.force:
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if existing.get("status") == "complete":
                print(f"[SKIP_COMPLETE] {out_path}")
                return existing
        except Exception:
            pass

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA unavailable! Use .venv CUDA PyTorch or pass --allow-cpu for tests.")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.allow_cpu else "cpu")

    set_deterministic_seed(args.seed)
    train_loader, val_loader, test_loader = load_cifar100_loaders(
        data_dir=DATA_DIR,
        batch_size=args.batch_size,
        data_fraction=args.data_fraction,
        seed=args.seed,
    )
    pre = CIFAR100BatchPreprocessor(device)

    is_teacher_mode = args.mode == "teacher"
    if is_teacher_mode:
        model = build_model(args.arch).to(device)
        teacher: PreActResNet | None = None
        extractor: TeacherAdjointExtractor | None = None
        knots_per_stage: list[list[int]] | None = None
        eta_per_stage: list[float] | None = None
        pair_name = "teacher"
        method_name = "teacher_ce"
    else:
        pair = PAIRS[args.pair]
        pair_name = args.pair
        method_name = args.method
        model = build_model(pair.student).to(device)
        if method_name == "student_ce":
            teacher = None
            extractor = None
            knots_per_stage = None
            eta_per_stage = None
        else:
            teacher = build_model(pair.teacher).to(device)
            ckpt_file = Path(args.teacher_ckpt) if args.teacher_ckpt else Path(pair.teacher_ckpt)
            if ckpt_file.exists():
                state = torch.load(ckpt_file, map_location=device, weights_only=True)
                teacher.load_state_dict(state.get("model_state", state))
            elif not args.allow_random_teacher:
                raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_file}")

            need_knots = method_name in ("fitnets_unif", "adflow_kd")
            if need_knots:
                effective_knot_mode = "uniform" if method_name == "fitnets_unif" else args.knot_mode
                k_file = Path(args.knots_file) if args.knots_file else Path(pair.knots_file)
                knots_per_stage, eta_per_stage = resolve_knots(
                    teacher=teacher,
                    student=model,
                    knot_mode=effective_knot_mode,
                    knots_file=k_file if not args.allow_random_teacher else None,
                    train_loader=train_loader,
                    device=device,
                )
            else:
                knots_per_stage, eta_per_stage = None, None
            extractor = TeacherAdjointExtractor(teacher, knots_per_stage=knots_per_stage)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
        nesterov=True,
    )
    warmup = min(WARMUP_EPOCHS, max(0, args.epochs - 1))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=build_lr_lambda(args.epochs, warmup))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    cum_train_gpu_sec = 0.0
    total_steps = 0
    best_val_acc = -1.0
    best_val_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stopped_by_wall_budget = False

    for epoch in range(1, args.epochs + 1):
        model.train()
        for x_u8, y in train_loader:
            x = pre(x_u8, train=True)
            y_dev = y.to(device, non_blocking=True)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            optimizer.zero_grad(set_to_none=True)

            if is_teacher_mode or method_name == "student_ce":
                logits = model(x)
                loss = F.cross_entropy(logits, y_dev)
            elif method_name == "kd_fwd":
                assert extractor is not None
                targets = extractor.extract_batch_targets(x, need_trajectory=False, need_adjoints=False)
                logits = model(x)
                loss, _ = forward_kl_kd_loss(logits, targets.logits, y_dev, alpha=args.alpha_kd, tau=args.tau_kd)
            elif method_name == "kd_noise":
                assert extractor is not None
                x_noisy = x + args.noise_eps * torch.randn_like(x)
                targets = extractor.extract_batch_targets(x_noisy, need_trajectory=False, need_adjoints=False)
                logits = model(x_noisy)
                loss, _ = forward_kl_kd_loss(logits, targets.logits, y_dev, alpha=args.alpha_kd, tau=args.tau_kd)
            elif method_name == "dkd":
                assert extractor is not None
                targets = extractor.extract_batch_targets(x, need_trajectory=False, need_adjoints=False)
                logits = model(x)
                w_dkd = min(1.0, float(epoch) / float(max(1, DKD_WARMUP_EPOCHS)))
                loss, _ = dkd_loss(
                    logits,
                    targets.logits,
                    y_dev,
                    alpha_dkd=DKD_ALPHA,
                    beta_dkd=DKD_BETA,
                    tau=args.tau_kd,
                    warmup_weight=w_dkd,
                )
            elif method_name == "fitnets_unif":
                assert extractor is not None
                targets = extractor.extract_batch_targets(x, need_trajectory=True, need_adjoints=False)
                s_logits, s_states, s_deltas = model.forward_with_trajectory(x)
                loss, _ = adflow_kd_loss(
                    s_logits,
                    y_dev,
                    s_states,
                    s_deltas,
                    targets,
                    alpha=args.alpha_kd,
                    tau=args.tau_kd,
                    lambda_flow=args.lambda_flow,
                    beta=0.0,
                    gamma_dir=0.0,
                    use_weights=False,
                    use_flow=False,
                    use_dir=False,
                )
            elif method_name == "adflow_kd":
                assert extractor is not None
                need_adj = args.use_weights or args.use_dir
                if need_adj and args.adjoint_mode == "online_kl":
                    # Online KL adjoint needs current student logits first (detached)
                    s_logits, s_states, s_deltas = model.forward_with_trajectory(x)
                    targets = extractor.extract_batch_targets(
                        x,
                        need_trajectory=True,
                        need_adjoints=True,
                        adjoint_mode="online_kl",
                        student_logits=s_logits.detach(),
                        tau=args.tau_kd,
                    )
                else:
                    # Standard fast order: extract & free teacher graph BEFORE student forward/bwd!
                    targets = extractor.extract_batch_targets(
                        x,
                        need_trajectory=True,
                        need_adjoints=need_adj,
                        adjoint_mode=args.adjoint_mode,
                        labels=y_dev if args.adjoint_mode == "ce_vanishing" else None,
                        tau=args.tau_kd,
                    )
                    s_logits, s_states, s_deltas = model.forward_with_trajectory(x)
                loss, _ = adflow_kd_loss(
                    s_logits,
                    y_dev,
                    s_states,
                    s_deltas,
                    targets,
                    alpha=args.alpha_kd,
                    tau=args.tau_kd,
                    lambda_flow=args.lambda_flow,
                    beta=args.beta_flow,
                    gamma_dir=args.gamma_dir,
                    use_weights=args.use_weights,
                    use_flow=args.use_flow,
                    use_dir=args.use_dir,
                )
            else:
                raise ValueError(f"Unknown method: {method_name}")

            loss.backward()
            optimizer.step()

            if device.type == "cuda":
                torch.cuda.synchronize()
            cum_train_gpu_sec += time.perf_counter() - t0
            total_steps += 1

            if args.wall_budget_sec > 0.0 and cum_train_gpu_sec >= args.wall_budget_sec:
                stopped_by_wall_budget = True
                break

        scheduler.step()

        # Validation evaluation strictly on 5k val split (excluded from GPU train timer)
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs or stopped_by_wall_budget:
            val_metrics = evaluate_clean(model, val_loader, device)
            val_acc = val_metrics["top1_acc"]
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_val_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch % max(1, args.epochs // 4) == 0 or epoch == args.epochs or stopped_by_wall_budget:
            print(
                f"[{args.exp_id}] ep {epoch}/{args.epochs} steps={total_steps} "
                f"gpu_s={cum_train_gpu_sec:.1f} best_val={best_val_acc:.2f}%"
            )

        if stopped_by_wall_budget:
            break

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0**2))
        if device.type == "cuda"
        else 1.0
    )

    # Evaluate last-epoch checkpoint on test set
    last_test = evaluate_clean(model, test_loader, device, teacher=teacher)

    # Restore best-val checkpoint, save it, and evaluate on test set
    if best_state is not None:
        model.load_state_dict(best_state)
    best_test = evaluate_clean(model, test_loader, device, teacher=teacher)

    if args.ckpt_path:
        ckpt_out = Path(args.ckpt_path)
        ckpt_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arch": args.arch if is_teacher_mode else PAIRS[args.pair].student,
                "model_state": copy.deepcopy(model.state_dict()),
                "best_val_acc": best_val_acc,
                "best_val_epoch": best_val_epoch,
                "seed": args.seed,
            },
            ckpt_out,
        )

    inf_stats = (
        measure_inference_latency(model, device, warmup=10, iters=30)
        if not args.skip_latency
        else {}
    )

    result: dict[str, Any] = {
        "status": "complete",
        "exp_id": args.exp_id,
        "group": args.group,
        "pair": pair_name,
        "arch": args.arch if is_teacher_mode else PAIRS[args.pair].student,
        "method": method_name,
        "seed": args.seed,
        "data_fraction": args.data_fraction,
        "mode": args.mode,
        "git_commit": get_git_commit(),
        "timestamp_utc": utc_now(),
        "hardware": get_hardware_info(),
        "ckpt_path": args.ckpt_path,
        "hyperparams": {
            "epochs_configured": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "alpha_kd": args.alpha_kd,
            "tau_kd": args.tau_kd,
            "lambda_flow": args.lambda_flow,
            "beta_flow": args.beta_flow,
            "gamma_dir": args.gamma_dir,
            "noise_eps": args.noise_eps,
            "knot_mode": args.knot_mode,
            "adjoint_mode": args.adjoint_mode,
            "use_weights": args.use_weights,
            "use_flow": args.use_flow,
            "use_dir": args.use_dir,
            "wall_budget_sec": args.wall_budget_sec,
            "knots_per_stage": knots_per_stage,
            "eta_theoretical_per_stage": eta_per_stage,
        },
        "train_stats": {
            "total_epochs": epoch,
            "total_steps": total_steps,
            "cum_train_gpu_sec": float(cum_train_gpu_sec),
            "ms_per_step": float(cum_train_gpu_sec * 1000.0 / max(total_steps, 1)),
            "peak_vram_mb": peak_vram_mb,
            "stopped_by_wall_budget": stopped_by_wall_budget,
        },
        "eval": {
            "best_val_acc": float(best_val_acc),
            "best_val_epoch": int(best_val_epoch),
            "best_val_test_acc": float(best_test["top1_acc"]),
            "last_epoch_test_acc": float(last_test["top1_acc"]),
            "test_top5_acc": float(best_test["top5_acc"]),
            "test_ece": float(best_test["ece"]),
            "test_loss": float(best_test["loss"]),
            "teacher_agreement_rate": float(best_test.get("teacher_agreement_rate", 100.0)),
        },
        "inference": inf_stats,
    }
    atomic_write_json(out_path, result)
    print(
        f"[DONE] {args.exp_id}: best_val_test={best_test['top1_acc']:.2f}% "
        f"last_test={last_test['top1_acc']:.2f}% gpu_s={cum_train_gpu_sec:.1f}s "
        f"peak_vram={peak_vram_mb:.1f}MB"
    )
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ADFlow-KD Unified Training Script")
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--group", default="misc")
    parser.add_argument("--mode", default="eq_steps", choices=["teacher", "eq_steps", "wall_parity", "ablation"])
    parser.add_argument("--pair", default="pair1", choices=list(PAIRS))
    parser.add_argument("--arch", default="preact_resnet110")
    parser.add_argument("--method", default="adflow_kd")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=BASE_LR)
    parser.add_argument("--data-fraction", type=float, default=1.0)
    parser.add_argument("--wall-budget-sec", type=float, default=0.0)
    parser.add_argument("--teacher-ckpt", default=None)
    parser.add_argument("--knots-file", default=None)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--ckpt-path", default=None)
    parser.add_argument("--alpha-kd", type=float, default=ALPHA_KD)
    parser.add_argument("--tau-kd", type=float, default=TAU_KD)
    parser.add_argument("--lambda-flow", type=float, default=LAMBDA_FLOW)
    parser.add_argument("--beta-flow", type=float, default=BETA_FLOW)
    parser.add_argument("--gamma-dir", type=float, default=GAMMA_DIR)
    parser.add_argument("--noise-eps", type=float, default=NOISE_EPS)
    parser.add_argument("--knot-mode", default="adaptive", choices=["adaptive", "uniform", "inverse"])
    parser.add_argument("--adjoint-mode", default="margin", choices=["margin", "online_kl", "ce_vanishing"])
    parser.add_argument("--no-weights", dest="use_weights", action="store_false")
    parser.add_argument("--no-flow", dest="use_flow", action="store_false")
    parser.add_argument("--no-dir", dest="use_dir", action="store_false")
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--skip-latency", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--allow-random-teacher", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.set_defaults(use_weights=True, use_flow=True, use_dir=True)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
