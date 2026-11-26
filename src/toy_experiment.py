"""GATE 0: Trained 32-layer Non-Uniform-Stiffness Residual ODE Benchmark for ADFlow-KD.

Verifies:
1. Exact first-order Adjoint-Work DP knots (a_l = E[|<lambda_l, Delta h_l>|]) vs uniform slicing (Theorem 2).
2. Exact first-order Margin-Preserving State Projection (Theorem 1) vs Endpoint KD & Uniform Trajectory KD
   in the low-sample regime (d=64 with 6 active non-linear dims + 58 nuisance dims; Linear acc ~ 50%).
3. O(1) dimensionality scaling (d in {16, 64, 256}) vs full-Jacobian double-backprop Sobolev oracle.
4. Activation smoothness (SiLU vs ReLU) and teacher adjoint noise sensitivity (sigma in {0, 0.05, 0.2, 0.5}).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.methods.adjoints import decision_margin_functional, extract_stage_adjoints
from src.methods.knots import (
    compute_compression_efficiency_eta,
    solve_optimal_knots,
    uniform_knots,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_activation(name: str) -> nn.Module:
    if name == "silu":
        return nn.SiLU()
    if name == "relu":
        return nn.ReLU(inplace=False)
    raise ValueError(f"Unsupported activation: {name}")


def make_nonlinear_manifold_data(
    n: int, dim: int, seed: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Non-linear multi-frequency radial shells + XOR interaction on active dims (Linear acc ~ 50%)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, dim, generator=g)
    k_act = min(6, dim)
    r = x[:, :k_act].norm(dim=-1)
    if dim >= 4:
        score = torch.sin(1.6 * r) + 0.75 * (x[:, 0] * x[:, 1] - x[:, 2] * x[:, 3])
    elif dim >= 2:
        score = torch.sin(1.6 * r) + 0.75 * (x[:, 0] * x[:, 1])
    else:
        score = torch.sin(2.5 * x[:, 0])
    y = (score > 0.0).long()
    return x.to(device), y.to(device)


class ResidualODEBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, scale: float, activation: str = "silu") -> None:
        super().__init__()
        self.scale = scale
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = _make_activation(activation)
        self.fc2 = nn.Linear(hidden_dim, dim)
        nn.init.kaiming_normal_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        delta = self.scale * self.fc2(self.act(self.fc1(h)))
        return h + delta, delta


class DeepResidualODE(nn.Module):
    def __init__(
        self,
        dim: int,
        scales: list[float],
        num_classes: int = 2,
        hidden_dim: int | None = None,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_layers = len(scales)
        h_dim = hidden_dim if hidden_dim is not None else max(32, min(128, dim * 2))
        self.blocks = nn.ModuleList(
            [ResidualODEBlock(dim, h_dim, sc, activation=activation) for sc in scales]
        )
        self.head = nn.Linear(dim, num_classes)

    def forward_with_trajectory(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        states = [x]
        deltas: list[torch.Tensor] = []
        h = x
        for blk in self.blocks:
            h, delta = blk(h)
            states.append(h)
            deltas.append(delta)
        logits = self.head(h)
        return logits, states, deltas

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_with_trajectory(x)
        return logits


def make_nonuniform_scales(num_layers: int = 32) -> list[float]:
    """Two active stiffness bands [2..8] and [22..28] separated by low-action drift."""
    return [0.5 if (2 <= i <= 8 or 22 <= i <= 28) else 0.02 for i in range(num_layers)]


def train_teacher_ode(
    dim: int,
    num_layers: int,
    device: torch.device,
    activation: str = "silu",
    seed: int = 42,
    epochs: int = 120,
) -> tuple[DeepResidualODE, float, float]:
    set_seed(seed)
    teacher = DeepResidualODE(
        dim=dim,
        scales=make_nonuniform_scales(num_layers),
        num_classes=2,
        hidden_dim=max(64, dim),
        activation=activation,
    ).to(device)
    x_tr, y_tr = make_nonlinear_manifold_data(8000, dim, seed=101, device=device)
    x_te, y_te = make_nonlinear_manifold_data(2048, dim, seed=202, device=device)

    opt = torch.optim.AdamW(teacher.parameters(), lr=3e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bsz = 256
    for _ in range(epochs):
        perm = torch.randperm(x_tr.shape[0], device=device)
        for i in range(0, x_tr.shape[0], bsz):
            idx = perm[i : i + bsz]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(teacher(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
        sch.step()

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        t_acc = float((teacher(x_te).argmax(-1) == y_te).float().mean().item() * 100.0)
        w_lin = torch.linalg.lstsq(x_tr, (2 * y_tr - 1).float().unsqueeze(-1)).solution
        lin_acc = float(((x_te @ w_lin).squeeze(-1) > 0).eq(y_te).float().mean().item() * 100.0)
    return teacher, t_acc, lin_acc


def calibrate_teacher_work(
    teacher: DeepResidualODE,
    x_cal: torch.Tensor,
    student_layers: int,
) -> dict[str, Any]:
    """Calibrate exact first-order Adjoint-Work DP knots a_l = E[|<lambda_l, Delta h_l>|]."""
    teacher.eval()
    x_in = x_cal.detach().clone().requires_grad_(True)
    logits, states, deltas = teacher.forward_with_trajectory(x_in)
    psi = decision_margin_functional(logits, tau_m=1.0)
    (adjoints,) = extract_stage_adjoints(psi, [states])

    actions_work: list[float] = []
    actions_norm: list[float] = []
    for l_idx in range(1, teacher.num_layers + 1):
        lam = adjoints[l_idx].flatten(1)
        dl = deltas[l_idx - 1].detach().flatten(1)
        actions_work.append(float((lam * dl).sum(dim=-1).abs().mean().item()))
        actions_norm.append(float((lam.norm(dim=-1) * dl.norm(dim=-1)).mean().item()))

    adapt = solve_optimal_knots(actions_work, student_layers)
    unif = uniform_knots(teacher.num_layers, student_layers)
    eta = compute_compression_efficiency_eta(actions_work, adapt, unif)
    return {
        "actions_work": actions_work,
        "actions_norm": actions_norm,
        "adaptive_knots": adapt,
        "uniform_knots": unif,
        "eta_theoretical": eta,
    }


def compute_adflow_toy_loss(
    student_logits: torch.Tensor,
    student_states: list[torch.Tensor],
    teacher_logits: torch.Tensor,
    teacher_knot_states: list[torch.Tensor],
    teacher_knot_adjoints: list[torch.Tensor],
    tau: float = 2.0,
    lambda_flow: float = 2.0,
    beta_iso: float = 1.0,
    gamma_dir: float = 0.1,
    eps: float = 1e-8,
) -> torch.Tensor:
    loss_kd = (
        F.kl_div(
            F.log_softmax(student_logits / tau, dim=-1),
            F.softmax(teacher_logits / tau, dim=-1),
            reduction="batchmean",
        )
        * (tau * tau)
    )

    num_k = len(student_states) - 1
    stage_e = (
        torch.stack([z.flatten(1).pow(2).sum(dim=-1) for z in teacher_knot_states[1:]], dim=0).mean(dim=0)
        + eps
    )
    terms: list[torch.Tensor] = []
    for k in range(1, num_k + 1):
        dk = (student_states[k] - teacher_knot_states[k]).flatten(1)
        lam = teacher_knot_adjoints[k].flatten(1)
        margin_err = (lam * dk).sum(dim=-1) / tau
        proj = F.huber_loss(margin_err, torch.zeros_like(margin_err), delta=5.0)
        iso = (dk.pow(2).sum(dim=-1) / stage_e).mean()
        terms.append(gamma_dir * proj + beta_iso * iso)
    return loss_kd + lambda_flow * torch.stack(terms).mean()


def train_synthetic_student(
    teacher: DeepResidualODE,
    x_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    method: str,
    knots: list[int],
    student_layers: int,
    seed: int,
    epochs: int = 400,
    lr: float = 5e-3,
    activation: str = "silu",
    adjoint_noise_sigma: float = 0.0,
) -> dict[str, float]:
    set_seed(seed)
    device = x_train.device
    tau = 2.0
    student = DeepResidualODE(
        dim=teacher.dim,
        scales=[0.5] * student_layers,
        num_classes=2,
        hidden_dim=max(64, teacher.dim),
        activation=activation,
    ).to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    teacher.eval()
    if method == "adflow_kd":
        x_in = x_train.detach().clone().requires_grad_(True)
        t_logits, t_states, _ = teacher.forward_with_trajectory(x_in)
        psi = decision_margin_functional(t_logits, tau_m=1.0)
        ks_raw = [t_states[idx] for idx in knots]
        (knot_adjs,) = extract_stage_adjoints(psi, [ks_raw])
        t_logits = t_logits.detach()
        t_knot_states = [s.detach() for s in ks_raw]
        if adjoint_noise_sigma > 0.0:
            noisy = []
            for a in knot_adjs:
                sc = a.flatten(1).norm(dim=-1, keepdim=True) / math.sqrt(a.shape[-1])
                noisy.append(a + adjoint_noise_sigma * sc * torch.randn_like(a))
            knot_adjs = noisy
    else:
        with torch.no_grad():
            t_logits, t_states, _ = teacher.forward_with_trajectory(x_train)
            t_knot_states = [t_states[idx].detach() for idx in knots]
            knot_adjs = []

    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        s_logits, s_states, _ = student.forward_with_trajectory(x_train)
        if method == "endpoint_mse":
            loss = (
                F.kl_div(
                    F.log_softmax(s_logits / tau, dim=-1),
                    F.softmax(t_logits / tau, dim=-1),
                    reduction="batchmean",
                )
                * (tau * tau)
            )
        elif method == "uniform_traj":
            eps = 1e-8
            loss_kd = (
                F.kl_div(
                    F.log_softmax(s_logits / tau, dim=-1),
                    F.softmax(t_logits / tau, dim=-1),
                    reduction="batchmean",
                )
                * (tau * tau)
            )
            se = (
                torch.stack([z.flatten(1).pow(2).sum(dim=-1) for z in t_knot_states[1:]], dim=0).mean(dim=0)
                + eps
            )
            iso_terms = [
                ((s_states[k] - t_knot_states[k]).flatten(1).pow(2).sum(dim=-1) / se).mean()
                for k in range(1, student_layers + 1)
            ]
            loss = loss_kd + 2.0 * torch.stack(iso_terms).mean()
        elif method == "adflow_kd":
            loss = compute_adflow_toy_loss(
                student_logits=s_logits,
                student_states=s_states,
                teacher_logits=t_logits,
                teacher_knot_states=t_knot_states,
                teacher_knot_adjoints=knot_adjs,
                tau=tau,
            )
        else:
            raise ValueError(f"Unknown toy method: {method}")
        loss.backward()
        opt.step()
        sch.step()

    student.eval()
    with torch.no_grad():
        t_te = teacher(x_test)
        s_te = student(x_test)
        test_kl = float(
            (
                F.kl_div(
                    F.log_softmax(s_te / tau, dim=-1),
                    F.softmax(t_te / tau, dim=-1),
                    reduction="batchmean",
                )
                * (tau * tau)
            ).item()
        )
        test_acc = float((s_te.argmax(-1) == y_test).float().mean().item() * 100.0)
        agree_acc = float((s_te.argmax(-1) == t_te.argmax(-1)).float().mean().item() * 100.0)

    x_t1 = x_test[:256].detach().clone().requires_grad_(True)
    (g_t,) = torch.autograd.grad(decision_margin_functional(teacher(x_t1)).sum(), x_t1)
    x_t2 = x_test[:256].detach().clone().requires_grad_(True)
    (g_s,) = torch.autograd.grad(decision_margin_functional(student(x_t2)).sum(), x_t2)
    grad_cos = float(F.cosine_similarity(g_s, g_t, dim=-1).mean().item())

    # Report test_kl as the primary continuous recovery error (test_mse_mean schema key) + test_acc
    return {
        "test_mse": test_kl,
        "test_acc": test_acc,
        "teacher_agree_acc": agree_acc,
        "grad_cosine": grad_cos,
    }


def benchmark_dim_scaling(
    dims: list[int],
    device: torch.device,
    teacher_layers: int = 32,
    student_layers: int = 6,
    batch_size: int = 32,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for d in dims:
        set_seed(100 + d)
        teacher = DeepResidualODE(
            dim=d, scales=make_nonuniform_scales(teacher_layers), num_classes=d, hidden_dim=d
        ).to(device)
        # Non-zero init on fc2 so gradients are non-trivial during scaling timing
        for blk in teacher.blocks:
            nn.init.orthogonal_(blk.fc2.weight, gain=0.3)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        x = torch.randn(batch_size, d, device=device)
        cal = calibrate_teacher_work(teacher, x, student_layers)
        knots = cal["adaptive_knots"]

        entry: dict[str, Any] = {}
        for method in ("endpoint_mse", "adflow_kd", "sobolev_oracle"):
            student = DeepResidualODE(
                dim=d, scales=[0.5] * student_layers, num_classes=d, hidden_dim=d
            ).to(device)
            opt = torch.optim.SGD(student.parameters(), lr=1e-3)

            def step_fn(
                m: str = method,
                stu: DeepResidualODE = student,
                tea: DeepResidualODE = teacher,
                inp: torch.Tensor = x,
                kn: list[int] = knots,
                dim_c: int = d,
                optimizer: torch.optim.Optimizer = opt,
            ) -> None:
                optimizer.zero_grad(set_to_none=True)
                if m == "endpoint_mse":
                    with torch.no_grad():
                        t_out = tea(inp)
                    s_out = stu(inp)
                    loss = F.mse_loss(s_out, t_out)
                elif m == "adflow_kd":
                    x_in = inp.detach().requires_grad_(True)
                    t_out, t_states, _ = tea.forward_with_trajectory(x_in)
                    psi = decision_margin_functional(t_out)
                    ks = [t_states[idx] for idx in kn]
                    (adjs,) = extract_stage_adjoints(psi, [ks])
                    t_out = t_out.detach()
                    ks_det = [s.detach() for s in ks]
                    s_out, s_states, _ = stu.forward_with_trajectory(inp)
                    loss = compute_adflow_toy_loss(s_out, s_states, t_out, ks_det, adjs)
                else:
                    x_t = inp.detach().requires_grad_(True)
                    t_out = tea(x_t)
                    x_s = inp.detach().requires_grad_(True)
                    s_out = stu(x_s)
                    F.mse_loss(s_out, t_out.detach()).backward(retain_graph=True)
                    for c in range(dim_c):
                        keep = c < dim_c - 1
                        (gt_c,) = torch.autograd.grad(
                            t_out[:, c].sum(), x_t, retain_graph=keep, create_graph=False
                        )
                        (gs_c,) = torch.autograd.grad(
                            s_out[:, c].sum(), x_s, retain_graph=True, create_graph=True
                        )
                        (F.mse_loss(gs_c, gt_c.detach()) / float(dim_c)).backward(retain_graph=keep)
                    optimizer.step()
                    return
                loss.backward()
                optimizer.step()

            if method == "sobolev_oracle":
                warmup = 1 if d >= 128 else 2
                iters = 3 if d >= 128 else (5 if d >= 64 else 10)
            else:
                warmup = 5
                iters = 20
            for _ in range(warmup):
                step_fn()
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            for _ in range(iters):
                step_fn()
            if device.type == "cuda":
                torch.cuda.synchronize()
                peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0**2))
            else:
                peak_mb = 0.0
            ms = float((time.perf_counter() - t0) * 1000.0 / iters)
            entry[method] = {"ms_per_step": ms, "peak_vram_mb": peak_mb}

        base_ms = entry["endpoint_mse"]["ms_per_step"]
        for method in ("endpoint_mse", "adflow_kd", "sobolev_oracle"):
            entry[method]["step_time_ratio_vs_endpoint"] = float(
                entry[method]["ms_per_step"] / max(base_ms, 1e-9)
            )
        results[f"d{d}"] = entry
    return results


def run_vis_1d(device: torch.device, teacher_layers: int = 32, student_layers: int = 6) -> dict[str, Any]:
    teacher_2d, t_acc, lin_acc = train_teacher_ode(
        dim=2, num_layers=teacher_layers, device=device, epochs=90, seed=42
    )
    x_cal, _ = make_nonlinear_manifold_data(512, 2, seed=303, device=device)
    cal = calibrate_teacher_work(teacher_2d, x_cal, student_layers)
    with torch.no_grad():
        _, states, _ = teacher_2d.forward_with_trajectory(x_cal[:128])
    traj_norm = [float(s.norm(dim=-1).mean().item()) for s in states]
    return {
        "teacher_layers": teacher_layers,
        "student_layers": student_layers,
        "teacher_2d_acc": t_acc,
        "linear_2d_acc": lin_acc,
        "layer_actions": cal["actions_work"],
        "layer_actions_norm_loose": cal["actions_norm"],
        "adaptive_knots": cal["adaptive_knots"],
        "uniform_knots": cal["uniform_knots"],
        "eta_theoretical": cal["eta_theoretical"],
        "mean_state_norm_by_layer": traj_norm,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 0 Synthetic Toy Verification for ADFlow-KD")
    parser.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
    parser.add_argument("--out", default="results/toy_gate0.json")
    args = parser.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    seeds = [42, 123, 456]
    teacher_layers = 32
    student_layers = 6

    print(f"[Gate 0] Running on device={device}")
    vis_1d = run_vis_1d(device, teacher_layers, student_layers)
    print(f"[Gate 0] 2D Teacher acc={vis_1d['teacher_2d_acc']:.2f}% (Linear={vis_1d['linear_2d_acc']:.2f}%)")

    # 1. Trained 32-layer non-linear ODE teacher at d=64 (6 active non-linear dims + 58 nuisance dims)
    dim = 64
    teacher_d64, t_acc, lin_acc = train_teacher_ode(
        dim=dim, num_layers=teacher_layers, device=device, activation="silu", seed=42, epochs=120
    )
    x_test, y_test = make_nonlinear_manifold_data(2048, dim, seed=202, device=device)
    x_cal, _ = make_nonlinear_manifold_data(512, dim, seed=303, device=device)
    cal_d64 = calibrate_teacher_work(teacher_d64, x_cal, student_layers)
    print(
        f"[Gate 0] d=64 Teacher acc={t_acc:.2f}% (Linear={lin_acc:.2f}%) | "
        f"work knots={cal_d64['adaptive_knots']} vs unif={cal_d64['uniform_knots']} "
        f"(eta={cal_d64['eta_theoretical']:.3f})"
    )

    low_sample_d64: dict[str, Any] = {}
    for n_train in (128, 256, 1024):
        x_train, _ = make_nonlinear_manifold_data(n_train, dim, seed=900 + n_train, device=device)
        per_n: dict[str, Any] = {}
        for method in ("endpoint_mse", "uniform_traj", "adflow_kd"):
            knots = cal_d64["adaptive_knots"] if method == "adflow_kd" else cal_d64["uniform_knots"]
            kls, accs, agrees, coss = [], [], [], []
            for s in seeds:
                res = train_synthetic_student(
                    teacher=teacher_d64,
                    x_train=x_train,
                    x_test=x_test,
                    y_test=y_test,
                    method=method,
                    knots=knots,
                    student_layers=student_layers,
                    seed=s,
                    epochs=400,
                )
                kls.append(res["test_mse"])
                accs.append(res["test_acc"])
                agrees.append(res["teacher_agree_acc"])
                coss.append(res["grad_cosine"])
            per_n[method] = {
                "test_mse_mean": float(np.mean(kls)),
                "test_mse_std": float(np.std(kls)),
                "test_acc_mean": float(np.mean(accs)),
                "test_acc_std": float(np.std(accs)),
                "teacher_agree_mean": float(np.mean(agrees)),
                "grad_cosine_mean": float(np.mean(coss)),
                "grad_cosine_std": float(np.std(coss)),
                "per_seed_mse": kls,
                "per_seed_acc": accs,
            }
        low_sample_d64[f"N{n_train}"] = per_n
        print(
            f"[Gate 0] N={n_train}: KL end={per_n['endpoint_mse']['test_mse_mean']:.4f} "
            f"unif={per_n['uniform_traj']['test_mse_mean']:.4f} "
            f"adflow={per_n['adflow_kd']['test_mse_mean']:.4f} | "
            f"Acc end={per_n['endpoint_mse']['test_acc_mean']:.2f}% "
            f"unif={per_n['uniform_traj']['test_acc_mean']:.2f}% "
            f"adflow={per_n['adflow_kd']['test_acc_mean']:.2f}%"
        )

    # 2. Dimensionality scaling: O(1) ADFlow-KD vs full-Jacobian double-backprop Sobolev oracle
    dim_scaling = benchmark_dim_scaling([16, 64, 256], device=device)
    for dk, dv in dim_scaling.items():
        print(
            f"[Gate 0] {dk}: end={dv['endpoint_mse']['ms_per_step']:.2f}ms "
            f"adflow={dv['adflow_kd']['step_time_ratio_vs_endpoint']:.2f}x "
            f"sobolev={dv['sobolev_oracle']['step_time_ratio_vs_endpoint']:.2f}x"
        )

    # 3. Robustness: adjoint noise sigma & ReLU smoothness
    x_train_256, _ = make_nonlinear_manifold_data(256, dim, seed=900 + 256, device=device)
    noise_sweep: dict[str, Any] = {}
    for sigma in (0.0, 0.05, 0.2, 0.5):
        res_list = [
            train_synthetic_student(
                teacher=teacher_d64,
                x_train=x_train_256,
                x_test=x_test,
                y_test=y_test,
                method="adflow_kd",
                knots=cal_d64["adaptive_knots"],
                student_layers=student_layers,
                seed=s,
                epochs=350,
                adjoint_noise_sigma=sigma,
            )
            for s in seeds
        ]
        noise_sweep[str(sigma)] = {
            "test_mse_mean": float(np.mean([r["test_mse"] for r in res_list])),
            "test_mse_std": float(np.std([r["test_mse"] for r in res_list])),
            "test_acc_mean": float(np.mean([r["test_acc"] for r in res_list])),
        }

    teacher_relu, t_relu_acc, _ = train_teacher_ode(
        dim=dim, num_layers=teacher_layers, device=device, activation="relu", seed=43, epochs=120
    )
    cal_relu = calibrate_teacher_work(teacher_relu, x_cal, student_layers)
    relu_cmp: dict[str, Any] = {}
    for method in ("endpoint_mse", "uniform_traj", "adflow_kd"):
        knots = cal_relu["adaptive_knots"] if method == "adflow_kd" else cal_relu["uniform_knots"]
        res_list = [
            train_synthetic_student(
                teacher=teacher_relu,
                x_train=x_train_256,
                x_test=x_test,
                y_test=y_test,
                method=method,
                knots=knots,
                student_layers=student_layers,
                seed=s,
                epochs=350,
                activation="relu",
            )
            for s in seeds
        ]
        relu_cmp[method] = {
            "test_mse_mean": float(np.mean([r["test_mse"] for r in res_list])),
            "test_mse_std": float(np.std([r["test_mse"] for r in res_list])),
            "test_acc_mean": float(np.mean([r["test_acc"] for r in res_list])),
        }

    out_data = {
        "status": "complete",
        "device": str(device),
        "teacher_d64_acc": t_acc,
        "linear_d64_acc": lin_acc,
        "vis_1d": vis_1d,
        "low_sample_d64": low_sample_d64,
        "dim_scaling": dim_scaling,
        "robustness": {
            "eta_theoretical": cal_d64["eta_theoretical"],
            "adaptive_knots_d64": cal_d64["adaptive_knots"],
            "uniform_knots_d64": cal_d64["uniform_knots"],
            "layer_actions_work_d64": cal_d64["actions_work"],
            "layer_actions_norm_loose_d64": cal_d64["actions_norm"],
            "adjoint_noise_sweep": noise_sweep,
            "relu_teacher_acc": t_relu_acc,
            "relu_comparison": relu_cmp,
            "relu_eta_theoretical": cal_relu["eta_theoretical"],
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(out_data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    print(f"[Gate 0] Saved results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
