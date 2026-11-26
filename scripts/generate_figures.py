"""M17: Generate 4 publication-grade colorblind-safe vector PDF + 300-DPI PNG figures from results/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from src.config import CORE_METHODS, FIGURES_DIR, MAIN_METHODS, RESULTS_DIR, SEEDS

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "adflow_kd": "#0072B2",     # Strong blue
    "dkd": "#D55E00",           # Vermilion
    "fitnets_unif": "#009E73",  # Bluish green
    "kd_fwd": "#E69F00",        # Orange
    "kd_noise": "#CC79A7",      # Reddish purple
    "student_ce": "#7F7F7F",    # Neutral gray
    "sobolev": "#D55E00",
    "teacher": "#000000",
}

LABELS = {
    "adflow_kd": "ADFlow-KD (Ours)",
    "dkd": "DKD",
    "fitnets_unif": "Uniform FitNets",
    "kd_fwd": "Forward-KL KD",
    "kd_noise": "Input-Noise KD",
    "student_ce": "Student CE",
}


def setup_mpl() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[M17] Saved figures/{stem}.pdf and .png")


def make_fig1_architecture() -> None:
    """Figure 1: Clean vector conceptual schematic of ADFlow-KD."""
    fig, ax = plt.subplots(figsize=(7.2, 2.85))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    # Top lane: Frozen Deep Teacher (L blocks)
    ax.text(0.15, 3.85, "Frozen Pre-Activation Teacher ($L$ Residual Blocks, $p.\\mathrm{requires\\_grad}=\\mathrm{False}$)",
            fontsize=8.5, fontweight="bold", color="#222222")
    t_xs = np.linspace(0.5, 7.6, 12)
    for i, x in enumerate(t_xs):
        active = i in (1, 2, 3, 8, 9, 10)
        fc = "#DBEAFE" if active else "#F3F4F6"
        ec = "#0072B2" if active else "#9CA3AF"
        rect = patches.FancyBboxPatch((x, 3.05), 0.42, 0.48, boxstyle="round,pad=0.04",
                                      facecolor=fc, edgecolor=ec, linewidth=1.1)
        ax.add_patch(rect)
        if i < len(t_xs) - 1:
            ax.annotate("", xy=(t_xs[i + 1] - 0.03, 3.29), xytext=(x + 0.45, 3.29),
                        arrowprops={"arrowstyle": "->", "color": "#6B7280", "lw": 0.9})
    ax.text(8.35, 3.29, "$\\Psi_{\\mathrm{margin}}(z_T)$", ha="center", va="center",
            fontsize=8.5, bbox={"boxstyle": "round,pad=0.25", "fc": "#FEF3C7", "ec": "#D97706", "lw": 1.1})
    ax.annotate("", xy=(7.95, 3.29), xytext=(t_xs[-1] + 0.45, 3.29),
                arrowprops={"arrowstyle": "->", "color": "#374151", "lw": 1.1})

    # Reverse-time adjoint arrow
    ax.annotate("", xy=(0.55, 2.58), xytext=(8.35, 2.58),
                arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 1.6, "ls": "--"})
    ax.text(4.45, 2.71, "Single Activation-Only Backward Pass $\\rightarrow$ Detached Adjoints $\\lambda_l^T = \\nabla_{h_l} \\Psi_{\\mathrm{margin}}$ (Zero Double-Backprop)",
            ha="center", va="bottom", fontsize=7.6, color="#B91C1C", fontweight="bold")

    # Adaptive DP Knots highlighting
    knot_x = [t_xs[2] + 0.21, t_xs[4] + 0.21, t_xs[8] + 0.21, t_xs[11] + 0.21]
    s_xs = [1.5, 3.4, 5.3, 7.2]
    ax.text(0.15, 1.88, "1D DP Adjoint-Work Knots: $a_l = \\mathbb{E}[|\\langle\\lambda_l^T, \\Delta h_l^T\\rangle|]$ (Equidistribution, Theorem 2)",
            fontsize=7.6, color="#0072B2", style="italic")

    # Bottom lane: Shallow Student (M << L blocks)
    ax.text(0.15, 0.22, "Shallow Student ($M \\ll L$ Blocks): Standard Single-Pass Inference ($2.6\\times$–$6.0\\times$ Depth Compression, Zero Overhead)",
            fontsize=8.2, fontweight="bold", color="#065F46")
    for k, (sx, kx) in enumerate(zip(s_xs, knot_x, strict=True)):
        rect = patches.FancyBboxPatch((sx, 0.72), 0.78, 0.52, boxstyle="round,pad=0.05",
                                      facecolor="#D1FAE5", edgecolor="#009E73", linewidth=1.2)
        ax.add_patch(rect)
        ax.text(sx + 0.39, 0.98, f"Block {k+1}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#065F46")
        if k < len(s_xs) - 1:
            ax.annotate("", xy=(s_xs[k + 1] - 0.04, 0.98), xytext=(sx + 0.82, 0.98),
                        arrowprops={"arrowstyle": "->", "color": "#009E73", "lw": 1.1})
        # Matching dashed line from teacher adaptive knot to student knot
        ax.annotate("", xy=(sx + 0.39, 1.30), xytext=(kx, 2.52),
                    arrowprops={"arrowstyle": "<->", "color": "#0072B2", "lw": 1.2, "ls": ":"})

    ax.text(8.85, 1.48, "$\\mathcal{L}_{\\mathrm{ADFlow}}$:\n$\\mathrm{KL}(p_T^\\tau \\| p_S^\\tau)$\n$+ \\gamma \\,\\mathrm{Huber}(\\frac{1}{\\tau}\\langle\\lambda_{l_k^*}^T, d_k\\rangle)$\n$+ \\beta \\bar{w}_k \\|d_k\\|^2 / \\bar{S}_s$",
            ha="center", va="center", fontsize=7.3,
            bbox={"boxstyle": "round,pad=0.28", "fc": "#EFF6FF", "ec": "#0072B2", "lw": 1.1})

    save_fig(fig, "fig1_architecture")


def make_fig2_toy_verification() -> None:
    """Figure 2: Gate 0 theoretical verification (action/knots, low-sample recovery, O(1) vs Sobolev)."""
    toy = load_json(RESULTS_DIR / "toy_gate0.json")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1))

    # Panel (a): Adjoint work vs loose norm & DP knots
    ax = axes[0]
    layers = np.arange(1, 33)
    work = np.asarray(toy["robustness"]["layer_actions_work_d64"])
    loose = np.asarray(toy["robustness"]["layer_actions_norm_loose_d64"])
    ax.plot(layers, work / work.max(), color=PALETTE["adflow_kd"], lw=1.8, label="Adjoint Work $|\\langle\\lambda_l, \\Delta h_l\\rangle|$")
    ax.plot(layers, loose / loose.max(), color=PALETTE["kd_noise"], lw=1.3, ls="--", alpha=0.85, label="Loose $\\|\\lambda_l\\|\\|\\Delta h_l\\|$ (drift)")
    for k in toy["robustness"]["adaptive_knots_d64"][1:-1]:
        ax.axvline(k, color=PALETTE["adflow_kd"], ls=":", lw=1.0, alpha=0.8)
    for k in toy["robustness"]["uniform_knots_d64"][1:-1]:
        ax.axvline(k, color="#999999", ls="-.", lw=0.7, alpha=0.5)
    ax.set_xlabel("Teacher Residual Layer $l$")
    ax.set_ylabel("Normalized Layer Action")
    ax.set_title(f"(a) Depth Action & DP Knots ($\\eta={toy['robustness']['eta_theoretical']:.2f}$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.85)

    # Panel (b): Low-sample accuracy across N in {128, 256, 1024}
    ax = axes[1]
    ns = [128, 256, 1024]
    for m, lbl, col, mk in [
        ("endpoint_mse", "Endpoint KL", PALETTE["kd_fwd"], "o"),
        ("uniform_traj", "Uniform Traj.", PALETTE["fitnets_unif"], "s"),
        ("adflow_kd", "ADFlow-KD (Ours)", PALETTE["adflow_kd"], "^"),
    ]:
        means = [toy["low_sample_d64"][f"N{n}"][m]["test_acc_mean"] for n in ns]
        stds = [toy["low_sample_d64"][f"N{n}"][m]["test_acc_std"] for n in ns]
        ax.errorbar(ns, means, yerr=stds, color=col, marker=mk, lw=1.8, capsize=3, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("Training Samples $N$ ($d=64$)")
    ax.set_ylabel("Held-Out Accuracy (%)")
    ax.set_title("(b) Low-Sample Compression ($L=32 \\to M=6$)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.85)

    # Panel (c): Dimensionality scaling (O(1) ADFlow vs double-backprop Sobolev)
    ax = axes[2]
    dims = [16, 64, 256]
    ad_r = [toy["dim_scaling"][f"d{d}"]["adflow_kd"]["step_time_ratio_vs_endpoint"] for d in dims]
    sob_r = [toy["dim_scaling"][f"d{d}"]["sobolev_oracle"]["step_time_ratio_vs_endpoint"] for d in dims]
    ax.plot(dims, sob_r, color=PALETTE["sobolev"], marker="D", lw=1.8, label="Full Sobolev (2nd-Order)")
    ax.plot(dims, ad_r, color=PALETTE["adflow_kd"], marker="^", lw=1.8, label="ADFlow-KD ($O(1)$ 1st-Order)")
    ax.axhline(1.0, color="#666666", ls=":", lw=1.0, label="Endpoint KD (1.0$\\times$)")
    ax.set_yscale("log")
    ax.set_xscale("log", base=2)
    ax.set_xticks(dims)
    ax.set_xticklabels([str(d) for d in dims])
    ax.set_xlabel("State Dimension $d$")
    ax.set_ylabel("Step Time Overhead ($\\times$ Endpoint KD)")
    ax.set_title("(c) Dimensionality Scaling (Log Scale)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.85)

    fig.tight_layout()
    save_fig(fig, "fig2_toy_verification")


def make_fig3_pareto_frontier() -> None:
    """Figure 3: Pareto Frontiers — Acc vs Wall-Clock Time & Acc vs Inference Latency."""
    g1 = load_json(RESULTS_DIR / "gate1_summary.json")
    prof_root = load_json(RESULTS_DIR / "profile_overhead.json")
    prof = prof_root["inference_models"]
    gpu_short = str(prof_root.get("hardware", {}).get("gpu_name", "GPU")).replace("NVIDIA GeForce ", "")
    rn_t = load_json(RESULTS_DIR / "teachers/preact_resnet110.json")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))

    # Panel (a): Clean Acc vs GPU Wall-Clock Training Time (Equal Steps + Wall Parity)
    ax = axes[0]
    for m in MAIN_METHODS:
        t_eq = g1["pair1_eq_steps_time"][m]["mean"] / 60.0
        a_eq = g1["pair1_eq_steps_clean"][m]["mean"]
        s_eq = g1["pair1_eq_steps_clean"][m]["std"]
        ax.errorbar(t_eq, a_eq, yerr=s_eq, fmt="o", color=PALETTE[m], markersize=6.5, capsize=3, label=LABELS[m])
        if m != "adflow_kd":
            t_wp = g1["pair1_eq_steps_time"]["adflow_kd"]["mean"] / 60.0
            a_wp = g1["pair1_wall_parity_clean"][m]["mean"]
            s_wp = g1["pair1_wall_parity_clean"][m]["std"]
            ax.errorbar(t_wp, a_wp, yerr=s_wp, fmt="s", color=PALETTE[m], markersize=5.5, alpha=0.65, capsize=2)
            ax.plot([t_eq, t_wp], [a_eq, a_wp], color=PALETTE[m], ls=":", lw=1.0, alpha=0.6)
    ax.set_xlabel(f"Cumulative GPU Training Time (minutes, {gpu_short})")
    ax.set_ylabel("CIFAR-100 Clean Test Acc (%)")
    ax.set_title("(a) Accuracy vs. Training Wall-Clock (○ Eq-Steps, □ Wall-Parity)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.88)

    # Panel (b): Accuracy vs Real GPU Inference Latency across RN20 / RN32 / RN44 / RN110
    ax = axes[1]
    archs = [
        ("preact_resnet20", "compression_sweep", "preact_resnet20_"),
        ("preact_resnet32", "main_eq_steps", ""),
        ("preact_resnet44", "compression_sweep", "preact_resnet44_"),
    ]
    for m in CORE_METHODS:
        xs, ys, errs = [], [], []
        for arch, folder, pref in archs:
            xs.append(prof[arch]["latency_bs128_ms"])
            vals = [load_json(RESULTS_DIR / f"{folder}/{pref}{m}_s{s}.json")["eval"]["best_val_test_acc"] for s in SEEDS]
            ys.append(float(np.mean(vals)))
            errs.append(float(np.std(vals, ddof=1)))
        ax.errorbar(xs, ys, yerr=errs, marker="^" if m == "adflow_kd" else "o",
                    color=PALETTE[m], lw=1.9 if m == "adflow_kd" else 1.3, capsize=3, label=LABELS[m])

    # Teacher star marker
    ax.scatter(
        [prof["preact_resnet110"]["latency_bs128_ms"]],
        [rn_t["eval"]["best_val_test_acc"]],
        marker="*",
        s=120,
        color=PALETTE["teacher"],
        zorder=5,
        label="Teacher (RN110)",
    )
    ax.set_xlabel(f"GPU Inference Latency (ms / 128-img batch, {gpu_short})")
    ax.set_ylabel("CIFAR-100 Clean Test Acc (%)")
    ax.set_title("(b) Accuracy–Latency Pareto Frontier (RN20 / RN32 / RN44)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.88)

    fig.tight_layout()
    save_fig(fig, "fig3_pareto_frontier")


def make_fig4_efficiency_and_ablations() -> None:
    """Figure 4: Data efficiency (5-100%), real RN110 stage adjoint profile, & hyperparam ablations."""
    k1 = load_json(RESULTS_DIR / "teachers/knots_pair1.json")
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.2))

    # Panel (a): Data Efficiency Curve
    ax = axes[0]
    fracs = [5, 10, 25, 50, 100]
    for m in CORE_METHODS:
        means, stds = [], []
        for f in fracs:
            if f == 100:
                ps = [RESULTS_DIR / f"main_eq_steps/{m}_s{s}.json" for s in SEEDS]
            else:
                ps = [RESULTS_DIR / f"data_efficiency/{m}_f{f}_s{s}.json" for s in SEEDS]
            vals = [load_json(p)["eval"]["best_val_test_acc"] for p in ps]
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals, ddof=1)))
        m_arr, s_arr = np.asarray(means), np.asarray(stds)
        ax.plot(fracs, m_arr, marker="^" if m == "adflow_kd" else "o", color=PALETTE[m],
                lw=2.0 if m == "adflow_kd" else 1.3, label=LABELS[m])
        ax.fill_between(fracs, m_arr - s_arr, m_arr + s_arr, color=PALETTE[m], alpha=0.14)
    ax.set_xscale("log")
    ax.set_xticks(fracs)
    ax.set_xticklabels([f"{f}%" for f in fracs])
    ax.set_xlabel("CIFAR-100 Distillation Data Fraction")
    ax.set_ylabel("Clean Test Accuracy (%)")
    ax.set_title("(a) Sample Efficiency (RN110 $\\to$ RN32)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.85)

    # Panel (b): Real PreAct-ResNet-110 Stage-3 Adjoint Work Profile & DP Knots
    ax = axes[1]
    stage_idx = 2  # Stage 3 (semantic resolution 8x8, 17 identity blocks)
    acts = np.asarray(k1["actions_per_stage"][stage_idx])
    layers = np.arange(1, len(acts) + 1)
    ax.bar(layers, acts, color="#93C5FD", edgecolor="#0072B2", linewidth=0.8, label="Adjoint Work $a_{3,l}$")
    for k in k1["adaptive_knots"][stage_idx][1:-1]:
        ax.axvline(k + 0.5, color="#D55E00", ls="--", lw=1.4, label="DP Knot" if k == k1["adaptive_knots"][stage_idx][1] else None)
    for k in k1["uniform_knots"][stage_idx][1:-1]:
        ax.axvline(k + 0.5, color="#666666", ls=":", lw=1.0, label="Uniform" if k == k1["uniform_knots"][stage_idx][1] else None)
    ax.set_xlabel("Identity Block Index $l$ (Stage 3)")
    ax.set_ylabel("Mean Adjoint Work $|\\langle\\lambda, \\Delta h\\rangle|$")
    ax.set_title(f"(b) Real RN110 Stage-3 Profile ($\\eta_3={k1['eta_per_stage'][stage_idx]:.2f}$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.85)

    # Panel (c): Hyperparameter Sensitivity (lambda_flow & gamma_dir)
    ax = axes[2]
    lams = [0.1, 0.5, 1.0, 2.0, 5.0]
    lam_means, lam_stds = [], []
    for lv in lams:
        if lv == 1.0:
            ps = [RESULTS_DIR / f"main_eq_steps/adflow_kd_s{s}.json" for s in SEEDS]
        else:
            ps = [RESULTS_DIR / f"ablations/ab_lambda_{lv}_s{s}.json" for s in (42, 123)]
        vals = [load_json(p)["eval"]["best_val_test_acc"] for p in ps]
        lam_means.append(float(np.mean(vals)))
        lam_stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
    ax.errorbar(range(len(lams)), lam_means, yerr=lam_stds, marker="o", color=PALETTE["adflow_kd"], lw=1.8, capsize=3, label="$\\lambda_{\\mathrm{flow}}$ sweep")

    kd_ref = float(np.mean([load_json(RESULTS_DIR / f"main_eq_steps/kd_fwd_s{s}.json")["eval"]["best_val_test_acc"] for s in SEEDS]))
    ax.axhline(kd_ref, color=PALETTE["kd_fwd"], ls="--", lw=1.2, label="Forward-KL KD")
    ax.set_xticks(range(len(lams)))
    ax.set_xticklabels([str(x) for x in lams])
    ax.set_xlabel("Trajectory Weight $\\lambda_{\\mathrm{flow}}$")
    ax.set_ylabel("Clean Test Accuracy (%)")
    ax.set_title("(c) Hyperparameter Sensitivity")
    ax.legend(loc="lower right", frameon=True, framealpha=0.85)

    fig.tight_layout()
    save_fig(fig, "fig4_efficiency_and_ablations")


def main() -> int:
    setup_mpl()
    make_fig1_architecture()
    make_fig2_toy_verification()
    make_fig3_pareto_frontier()
    make_fig4_efficiency_and_ablations()
    print("[M17] All 4 figures generated successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
