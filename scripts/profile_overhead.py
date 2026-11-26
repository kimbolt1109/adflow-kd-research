"""M07: Systems micro-benchmark, 50-step VRAM leak check, latency, and wall-clock parity table."""

from __future__ import annotations

import math
import time
from typing import Any

import torch
from torch.nn import functional as F

from src.config import (
    ALPHA_KD,
    BATCH_SIZE,
    BETA_FLOW,
    DKD_ALPHA,
    DKD_BETA,
    GAMMA_DIR,
    LAMBDA_FLOW,
    MAIN_METHODS,
    NOISE_EPS,
    PAIRS,
    PARITY_METHODS,
    RESULTS_DIR,
    STUDENT_BASE_EPOCHS,
    TAU_KD,
    atomic_write_json,
    get_hardware_info,
)
from src.eval import measure_inference_latency
from src.methods.knots import uniform_knots
from src.methods.losses import adflow_kd_loss, dkd_loss, forward_kl_kd_loss
from src.models.preact_resnet import MODEL_SPECS, build_model, estimate_flops_g
from src.models.teacher_extractor import TeacherAdjointExtractor


def profile_method(
    teacher_name: str,
    student_name: str,
    method: str,
    device: torch.device,
    batch_size: int = BATCH_SIZE,
    warmup: int = 20,
    timed_iters: int = 80,
) -> dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    student = build_model(student_name).to(device)
    student.train()
    opt = torch.optim.SGD(student.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)

    teacher = build_model(teacher_name).to(device) if method != "student_ce" else None
    extractor: TeacherAdjointExtractor | None = None
    if teacher is not None:
        unif = [
            uniform_knots(n_id, k_id)
            for n_id, k_id in zip(teacher.identity_blocks_per_stage, student.identity_blocks_per_stage, strict=True)
        ]
        extractor = TeacherAdjointExtractor(teacher, knots_per_stage=unif)

    x = torch.randn(batch_size, 3, 32, 32, device=device, dtype=torch.float32)
    y = torch.randint(0, 100, (batch_size,), device=device)

    def one_step(
        stu: torch.nn.Module = student,
        ext: TeacherAdjointExtractor | None = extractor,
        optimizer: torch.optim.Optimizer = opt,
    ) -> None:
        optimizer.zero_grad(set_to_none=True)
        if method == "student_ce":
            loss = F.cross_entropy(stu(x), y)
        elif method == "kd_fwd":
            assert ext is not None
            t = ext.extract_batch_targets(x, need_trajectory=False, need_adjoints=False)
            loss, _ = forward_kl_kd_loss(stu(x), t.logits, y, alpha=ALPHA_KD, tau=TAU_KD)
        elif method == "kd_noise":
            assert ext is not None
            xn = x + NOISE_EPS * torch.randn_like(x)
            t = ext.extract_batch_targets(xn, need_trajectory=False, need_adjoints=False)
            loss, _ = forward_kl_kd_loss(stu(xn), t.logits, y, alpha=ALPHA_KD, tau=TAU_KD)
        elif method == "dkd":
            assert ext is not None
            t = ext.extract_batch_targets(x, need_trajectory=False, need_adjoints=False)
            loss, _ = dkd_loss(stu(x), t.logits, y, alpha_dkd=DKD_ALPHA, beta_dkd=DKD_BETA, tau=TAU_KD)
        elif method == "fitnets_unif":
            assert ext is not None
            t = ext.extract_batch_targets(x, need_trajectory=True, need_adjoints=False)
            s_log, s_st, s_dl = stu.forward_with_trajectory(x)  # type: ignore[operator]
            loss, _ = adflow_kd_loss(
                s_log, y, s_st, s_dl, t,
                alpha=ALPHA_KD, tau=TAU_KD, lambda_flow=LAMBDA_FLOW,
                beta=0.0, gamma_dir=0.0, use_weights=False, use_flow=False, use_dir=False,
            )
        elif method == "adflow_kd":
            assert ext is not None
            t = ext.extract_batch_targets(x, need_trajectory=True, need_adjoints=True)
            s_log, s_st, s_dl = stu.forward_with_trajectory(x)  # type: ignore[operator]
            loss, _ = adflow_kd_loss(
                s_log, y, s_st, s_dl, t,
                alpha=ALPHA_KD, tau=TAU_KD, lambda_flow=LAMBDA_FLOW,
                beta=BETA_FLOW, gamma_dir=GAMMA_DIR, use_weights=True, use_flow=True, use_dir=True,
            )
        else:
            raise ValueError(method)
        loss.backward()
        optimizer.step()

    # Warmup
    for _ in range(warmup):
        one_step()
    torch.cuda.synchronize()

    # 50-step VRAM leak check
    vram_step_10 = 0.0
    vram_step_50 = 0.0
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(1, 51):
        one_step()
        torch.cuda.synchronize()
        if step == 10:
            vram_step_10 = float(torch.cuda.memory_allocated(device) / (1024.0**2))
        elif step == 50:
            vram_step_50 = float(torch.cuda.memory_allocated(device) / (1024.0**2))
    leak_delta_mb = vram_step_50 - vram_step_10
    leak_passed = leak_delta_mb < 5.0

    # Timed benchmark
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(timed_iters):
        one_step()
    torch.cuda.synchronize()
    ms_per_step = float((time.perf_counter() - t0) * 1000.0 / timed_iters)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0**2))

    # FLOPs estimate per step (forward+backward)
    f_s = estimate_flops_g(student) * batch_size
    f_t = estimate_flops_g(teacher) * batch_size if teacher is not None else 0.0
    if method == "student_ce":
        step_gflops = 3.0 * f_s
    elif method == "adflow_kd":
        step_gflops = 2.0 * f_t + 3.0 * f_s
    else:
        step_gflops = f_t + 3.0 * f_s

    del student, teacher, extractor, opt
    torch.cuda.empty_cache()

    return {
        "ms_per_step": ms_per_step,
        "img_per_sec": float(batch_size / (ms_per_step / 1000.0)),
        "peak_vram_mb": peak_vram_mb,
        "vram_step_10_mb": vram_step_10,
        "vram_step_50_mb": vram_step_50,
        "leak_delta_mb": leak_delta_mb,
        "leak_passed": leak_passed,
        "est_step_gflops": step_gflops,
        "est_tflops_per_sec": float((step_gflops / 1000.0) / (ms_per_step / 1000.0)),
    }


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for M07 profiler")
    device = torch.device("cuda")
    print(f"[M07 Profiler] Hardware: {get_hardware_info()}")

    pair1_methods: dict[str, Any] = {}
    for m in MAIN_METHODS:
        res = profile_method(PAIRS["pair1"].teacher, PAIRS["pair1"].student, m, device)
        pair1_methods[m] = res
        print(
            f"[Pair1] {m:13s}: {res['ms_per_step']:6.2f} ms/step | "
            f"peak={res['peak_vram_mb']:6.1f} MB | leak={res['leak_delta_mb']:+.2f} MB"
        )

    pair2_methods: dict[str, Any] = {}
    for m in ("student_ce", "kd_fwd", "adflow_kd"):
        res = profile_method(PAIRS["pair2"].teacher, PAIRS["pair2"].student, m, device)
        pair2_methods[m] = res
        print(
            f"[Pair2] {m:13s}: {res['ms_per_step']:6.2f} ms/step | "
            f"peak={res['peak_vram_mb']:6.1f} MB | leak={res['leak_delta_mb']:+.2f} MB"
        )

    # Inference latency across all 6 model variants
    inference_models: dict[str, Any] = {}
    for arch in MODEL_SPECS:
        model = build_model(arch).to(device)
        inf = measure_inference_latency(model, device, warmup=40, iters=160)
        inference_models[arch] = inf
        del model
        torch.cuda.empty_cache()

    t1_bs1 = inference_models["preact_resnet110"]["latency_bs1_ms"]
    t1_bs128 = inference_models["preact_resnet110"]["latency_bs128_ms"]
    for arch in ("preact_resnet110", "preact_resnet44", "preact_resnet32", "preact_resnet20"):
        inference_models[arch]["speedup_bs1_vs_teacher"] = t1_bs1 / inference_models[arch]["latency_bs1_ms"]
        inference_models[arch]["speedup_bs128_vs_teacher"] = t1_bs128 / inference_models[arch]["latency_bs128_ms"]

    t2_bs1 = inference_models["preact_wrn52_2"]["latency_bs1_ms"]
    t2_bs128 = inference_models["preact_wrn52_2"]["latency_bs128_ms"]
    for arch in ("preact_wrn52_2", "preact_wrn22_2"):
        inference_models[arch]["speedup_bs1_vs_teacher"] = t2_bs1 / inference_models[arch]["latency_bs1_ms"]
        inference_models[arch]["speedup_bs128_vs_teacher"] = t2_bs128 / inference_models[arch]["latency_bs128_ms"]

    # Parity epoch counts for E4 (equal wall-clock GPU time as adflow_kd @ 120 epochs)
    ad_ms = pair1_methods["adflow_kd"]["ms_per_step"]
    parity_epochs: dict[str, int] = {}
    for m in PARITY_METHODS:
        m_ms = pair1_methods[m]["ms_per_step"]
        parity_epochs[m] = max(STUDENT_BASE_EPOCHS, int(math.floor(STUDENT_BASE_EPOCHS * (ad_ms / m_ms))))

    all_entries = list(pair1_methods.values()) + list(pair2_methods.values())
    all_leak_ok = all(bool(e["leak_passed"]) for e in all_entries)
    max_vram = max(float(e["peak_vram_mb"]) for e in all_entries)

    out = {
        "status": "complete",
        "hardware": get_hardware_info(),
        "batch_size": BATCH_SIZE,
        "base_epochs": STUDENT_BASE_EPOCHS,
        "all_leak_tests_passed": all_leak_ok,
        "max_peak_vram_mb": max_vram,
        "adflow_to_kd_fwd_step_ratio": float(ad_ms / pair1_methods["kd_fwd"]["ms_per_step"]),
        "parity_epochs": parity_epochs,
        "pair1_methods": pair1_methods,
        "pair2_methods": pair2_methods,
        "inference_models": inference_models,
    }
    out_path = RESULTS_DIR / "profile_overhead.json"
    atomic_write_json(out_path, out)
    print(f"[M07 Profiler] Saved {out_path} | parity_epochs={parity_epochs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
