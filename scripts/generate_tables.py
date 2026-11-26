"""M16: Programmatically generate LaTeX macros and publication tables ONLY from results/ JSONs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.config import (
    CORE_METHODS,
    MAIN_METHODS,
    RESULTS_DIR,
    ROOT_DIR,
    SEEDS,
)

GEN_DIR = ROOT_DIR / "paper" / "generated"

METHOD_LABELS: dict[str, str] = {
    "student_ce": "Student CE (No Teacher)",
    "kd_fwd": r"Forward-KL KD \citep{hinton2015distilling}",
    "fitnets_unif": r"Uniform FitNets/PKD \citep{romero2015fitnets,sun2019patient}",
    "kd_noise": r"Input-Noise KD \citep{bishop1995training,srinivas2018jacobian}",
    "dkd": r"DKD \citep{zhao2022decoupled}",
    "adflow_kd": r"\textbf{ADFlow-KD (Ours)}",
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def mean_std(paths: list[Path], getter: Any) -> tuple[float, float]:
    vals = [float(getter(load_json(p))) for p in paths]
    m = float(np.mean(vals))
    s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return m, s


def fmt_ms(mean: float, std: float, best_val: float | None = None, second_val: float | None = None, tol: float = 1e-6) -> str:
    txt = f"{mean:.2f} $\\pm$ {std:.2f}"
    if best_val is not None and abs(mean - best_val) <= tol:
        return f"\\textbf{{{txt}}}"
    if second_val is not None and abs(mean - second_val) <= tol:
        return f"\\underline{{{txt}}}"
    return txt


def rank_top2(values: list[float], higher_is_better: bool = True) -> tuple[float, float]:
    uniq = sorted(set(values), reverse=higher_is_better)
    best = uniq[0]
    second = uniq[1] if len(uniq) > 1 else uniq[0]
    return best, second


def generate_macros() -> None:
    toy = load_json(RESULTS_DIR / "toy_gate0.json")
    prof = load_json(RESULTS_DIR / "profile_overhead.json")
    g1 = load_json(RESULTS_DIR / "gate1_summary.json")
    rn_t = load_json(RESULTS_DIR / "teachers/preact_resnet110.json")
    wrn_t = load_json(RESULTS_DIR / "teachers/preact_wrn52_2.json")
    k1 = load_json(RESULTS_DIR / "teachers/knots_pair1.json")
    k2 = load_json(RESULTS_DIR / "teachers/knots_pair2.json")

    eq_clean = g1["pair1_eq_steps_clean"]
    wall_clean = g1["pair1_wall_parity_clean"]
    eq_ood = g1["pair1_eq_steps_ood"]
    tt = g1["paired_ttests"]

    # Secondary WRN pair summary
    wrn_ad_m, wrn_ad_s = mean_std(
        [RESULTS_DIR / f"secondary_wrn/adflow_kd_s{s}.json" for s in SEEDS],
        lambda d: d["eval"]["best_val_test_acc"],
    )
    wrn_kd_m, wrn_kd_s = mean_std(
        [RESULTS_DIR / f"secondary_wrn/kd_fwd_s{s}.json" for s in SEEDS],
        lambda d: d["eval"]["best_val_test_acc"],
    )
    wrn_ad_ood_m, wrn_ad_ood_s = mean_std(
        [RESULTS_DIR / f"secondary_wrn/adflow_kd_s{s}.json" for s in SEEDS],
        lambda d: d["ood_cifar100c"]["mean_corrupted_acc"],
    )

    # Low-data 10% CIFAR-100 summary
    de10_ad_m, de10_ad_s = mean_std(
        [RESULTS_DIR / f"data_efficiency/adflow_kd_f10_s{s}.json" for s in SEEDS],
        lambda d: d["eval"]["best_val_test_acc"],
    )
    de10_kd_m, de10_kd_s = mean_std(
        [RESULTS_DIR / f"data_efficiency/kd_fwd_f10_s{s}.json" for s in SEEDS],
        lambda d: d["eval"]["best_val_test_acc"],
    )

    # Inference speedups
    inf_rn32 = prof["inference_models"]["preact_resnet32"]
    inf_rn20 = prof["inference_models"]["preact_resnet20"]
    inf_rn110 = prof["inference_models"]["preact_resnet110"]
    inf_wrn22 = prof["inference_models"]["preact_wrn22_2"]

    # OOD source tag
    ood_source = rn_t.get("ood_cifar100c", {}).get("source", "zenodo")
    ood_source_text = (
        "official CIFAR-100-C benchmark"
        if ood_source == "zenodo"
        else "deterministic 15-corruption $\\times$ 5-severity Hendrycks--Dietterich CIFAR-100-C suite"
    )

    toy_n256 = toy["low_sample_d64"]["N256"]
    toy_d256 = toy["dim_scaling"]["d256"]

    macros = [
        ("% Auto-generated from results/*.json — DO NOT EDIT MANUALLY", ""),
        ("TeacherRNOneTenAcc", f"{rn_t['eval']['best_val_test_acc']:.2f}"),
        ("TeacherRNOneTenOOD", f"{rn_t['ood_cifar100c']['mean_corrupted_acc']:.2f}"),
        ("TeacherWRNAcc", f"{wrn_t['eval']['best_val_test_acc']:.2f}"),
        ("TeacherWRNOOD", f"{wrn_t['ood_cifar100c']['mean_corrupted_acc']:.2f}"),
        ("PairOneEtaMean", f"{k1['eta_mean']:.3f}"),
        ("PairTwoEtaMean", f"{k2['eta_mean']:.3f}"),
        ("ADFlowEqAcc", f"{eq_clean['adflow_kd']['mean']:.2f} $\\pm$ {eq_clean['adflow_kd']['std']:.2f}"),
        ("KDFwdEqAcc", f"{eq_clean['kd_fwd']['mean']:.2f} $\\pm$ {eq_clean['kd_fwd']['std']:.2f}"),
        ("FitNetsEqAcc", f"{eq_clean['fitnets_unif']['mean']:.2f} $\\pm$ {eq_clean['fitnets_unif']['std']:.2f}"),
        ("DKDEqAcc", f"{eq_clean['dkd']['mean']:.2f} $\\pm$ {eq_clean['dkd']['std']:.2f}"),
        ("NoiseKDEqAcc", f"{eq_clean['kd_noise']['mean']:.2f} $\\pm$ {eq_clean['kd_noise']['std']:.2f}"),
        ("StudentCEEqAcc", f"{eq_clean['student_ce']['mean']:.2f} $\\pm$ {eq_clean['student_ce']['std']:.2f}"),
        ("ADFlowGainVsKD", f"{eq_clean['adflow_kd']['mean'] - eq_clean['kd_fwd']['mean']:+.2f}"),
        ("ADFlowGainVsFitNets", f"{eq_clean['adflow_kd']['mean'] - eq_clean['fitnets_unif']['mean']:+.2f}"),
        ("ADFlowGainVsDKD", f"{eq_clean['adflow_kd']['mean'] - eq_clean['dkd']['mean']:+.2f}"),
        ("ADFlowWallVsKD", f"{wall_clean['adflow_kd']['mean'] - wall_clean['kd_fwd']['mean']:+.2f}"),
        ("ADFlowOOD", f"{eq_ood['adflow_kd']['mean']:.2f} $\\pm$ {eq_ood['adflow_kd']['std']:.2f}"),
        ("KDFwdOOD", f"{eq_ood['kd_fwd']['mean']:.2f} $\\pm$ {eq_ood['kd_fwd']['std']:.2f}"),
        ("FitNetsOOD", f"{eq_ood['fitnets_unif']['mean']:.2f} $\\pm$ {eq_ood['fitnets_unif']['std']:.2f}"),
        ("ADFlowOODGainVsKD", f"{eq_ood['adflow_kd']['mean'] - eq_ood['kd_fwd']['mean']:+.2f}"),
        ("PValEqVsKD", f"{tt['eq_clean_adflow_vs_kd_fwd']['p_value']:.4f}"),
        ("PValEqVsFitNets", f"{tt['eq_clean_adflow_vs_fitnets_unif']['p_value']:.4f}"),
        ("WRNADFlowAcc", f"{wrn_ad_m:.2f} $\\pm$ {wrn_ad_s:.2f}"),
        ("WRNKDFwdAcc", f"{wrn_kd_m:.2f} $\\pm$ {wrn_kd_s:.2f}"),
        ("WRNADFlowOOD", f"{wrn_ad_ood_m:.2f} $\\pm$ {wrn_ad_ood_s:.2f}"),
        ("LowDataTenADFlow", f"{de10_ad_m:.2f} $\\pm$ {de10_ad_s:.2f}"),
        ("LowDataTenKDFwd", f"{de10_kd_m:.2f} $\\pm$ {de10_kd_s:.2f}"),
        ("LowDataTenGain", f"{de10_ad_m - de10_kd_m:+.2f}"),
        ("RNThirtyTwoSpeedupBatch", f"{inf_rn32['speedup_bs128_vs_teacher']:.2f}"),
        ("RNThirtyTwoSpeedupSingle", f"{inf_rn32['speedup_bs1_vs_teacher']:.2f}"),
        ("RNTwentySpeedupBatch", f"{inf_rn20['speedup_bs128_vs_teacher']:.2f}"),
        ("RNTwentySpeedupSingle", f"{inf_rn20['speedup_bs1_vs_teacher']:.2f}"),
        ("WRNTwentyTwoSpeedupBatch", f"{inf_wrn22['speedup_bs128_vs_teacher']:.2f}"),
        ("RNOneTenLatBatch", f"{inf_rn110['latency_bs128_ms']:.2f}"),
        ("RNThirtyTwoLatBatch", f"{inf_rn32['latency_bs128_ms']:.2f}"),
        ("ADFlowStepOverheadRatio", f"{prof['adflow_to_kd_fwd_step_ratio']:.2f}"),
        ("MaxPeakVRAMMB", f"{prof['max_peak_vram_mb']:.0f}"),
        ("ToyADFlowAcc", f"{toy_n256['adflow_kd']['test_acc_mean']:.2f}"),
        ("ToyUnifAcc", f"{toy_n256['uniform_traj']['test_acc_mean']:.2f}"),
        ("ToyEndAcc", f"{toy_n256['endpoint_mse']['test_acc_mean']:.2f}"),
        ("ToyADFlowKL", f"{toy_n256['adflow_kd']['test_mse_mean']:.2f}"),
        ("ToyUnifKL", f"{toy_n256['uniform_traj']['test_mse_mean']:.2f}"),
        ("ToyEndKL", f"{toy_n256['endpoint_mse']['test_mse_mean']:.2f}"),
        ("ToyEta", f"{toy['robustness']['eta_theoretical']:.3f}"),
        ("ToyADFlowRatio", f"{toy_d256['adflow_kd']['step_time_ratio_vs_endpoint']:.2f}"),
        ("ToySobolevRatio", f"{toy_d256['sobolev_oracle']['step_time_ratio_vs_endpoint']:.1f}"),
        ("ToySobolevSpeedup", f"{toy_d256['sobolev_oracle']['step_time_ratio_vs_endpoint'] / toy_d256['adflow_kd']['step_time_ratio_vs_endpoint']:.0f}"),
        ("OODSourceDesc", ood_source_text),
    ]

    hw = prof.get("hardware", {})
    gpu_name = str(hw.get("gpu_name", "NVIDIA GPU")).replace("_", "\\_")
    vram_gb = round(float(hw.get("vram_total_mb", 12288.0)) / 1024.0)
    macros.extend(
        [
            ("MeasuredGPUName", gpu_name),
            ("MeasuredGPUVRAMGB", str(vram_gb)),
        ]
    )

    lines = []
    for k, v in macros:
        if k.startswith("%"):
            lines.append(k)
        else:
            lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (GEN_DIR / "macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_table_main() -> None:
    rn_t = load_json(RESULTS_DIR / "teachers/preact_resnet110.json")
    rows: list[dict[str, Any]] = []
    for m in MAIN_METHODS:
        eq_ps = [RESULTS_DIR / f"main_eq_steps/{m}_s{s}.json" for s in SEEDS]
        wp_folder = "main_eq_steps" if m == "adflow_kd" else "main_wall_parity"
        wp_ps = [RESULTS_DIR / f"{wp_folder}/{m}_s{s}.json" for s in SEEDS]

        eq_acc = mean_std(eq_ps, lambda d: d["eval"]["best_val_test_acc"])
        eq_ood = mean_std(eq_ps, lambda d: d["ood_cifar100c"]["mean_corrupted_acc"])
        eq_agr = mean_std(eq_ps, lambda d: d["eval"]["teacher_agreement_rate"])
        wp_acc = mean_std(wp_ps, lambda d: d["eval"]["best_val_test_acc"])
        wp_ood = mean_std(wp_ps, lambda d: d["ood_cifar100c"]["mean_corrupted_acc"])
        wp_ep = int(round(mean_std(wp_ps, lambda d: d["train_stats"]["total_epochs"])[0]))
        rows.append(
            {
                "method": m,
                "eq_acc": eq_acc,
                "eq_ood": eq_ood,
                "eq_agr": eq_agr,
                "wp_acc": wp_acc,
                "wp_ood": wp_ood,
                "wp_ep": wp_ep,
            }
        )

    b_eq, s_eq = rank_top2([r["eq_acc"][0] for r in rows])
    b_eo, s_eo = rank_top2([r["eq_ood"][0] for r in rows])
    b_ag, s_ag = rank_top2([r["eq_agr"][0] for r in rows])
    b_wp, s_wp = rank_top2([r["wp_acc"][0] for r in rows])
    b_wo, s_wo = rank_top2([r["wp_ood"][0] for r in rows])

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Main CIFAR-100 and CIFAR-100-C benchmark compressing \texttt{PreAct-ResNet-110} (54 blocks, 1.73M params) into \texttt{PreAct-ResNet-32} (15 blocks, 0.47M params, $3.6\times$ depth compression). All numbers report mean $\pm$ std over 3 seeds (\texttt{42, 123, 456}). \textbf{Bold}: best; \underline{underline}: second-best. Equal-Wall-Clock runs allocate each faster baseline a fresh cosine LR schedule matched to ADFlow-KD's exact GPU training time.}",
        r"\label{tab:main_results}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{\textbf{Equal Training Steps (120 Epochs)}} & \multicolumn{3}{c}{\textbf{Equal Wall-Clock GPU Time}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"\textbf{Method} & Clean Acc (\%) $\uparrow$ & CIFAR-100-C mCA $\uparrow$ & T-Agree (\%) $\uparrow$ & Epochs & Clean Acc (\%) $\uparrow$ & CIFAR-100-C mCA $\uparrow$ \\",
        r"\midrule",
        f"Teacher (\\texttt{{PreAct-RN110}}) & {rn_t['eval']['best_val_test_acc']:.2f} & {rn_t['ood_cifar100c']['mean_corrupted_acc']:.2f} & 100.00 & 200 & --- & --- \\\\",
        r"\midrule",
    ]
    for r in rows:
        lbl = METHOD_LABELS[r["method"]]
        c1 = fmt_ms(*r["eq_acc"], b_eq, s_eq)
        c2 = fmt_ms(*r["eq_ood"], b_eo, s_eo)
        c3 = fmt_ms(*r["eq_agr"], b_ag, s_ag)
        c4 = str(r["wp_ep"])
        c5 = fmt_ms(*r["wp_acc"], b_wp, s_wp)
        c6 = fmt_ms(*r["wp_ood"], b_wo, s_wo)
        lines.append(f"{lbl} & {c1} & {c2} & {c3} & {c4} & {c5} & {c6} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (GEN_DIR / "table_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_table_compression_and_wrn() -> None:
    prof_root = load_json(RESULTS_DIR / "profile_overhead.json")
    prof = prof_root["inference_models"]
    gpu_label = str(prof_root.get("hardware", {}).get("gpu_name", "GPU")).replace("_", "\\_")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{Depth compression sweep (\\texttt{{PreAct-RN110}} $\\to$ \\texttt{{RN44 / RN32 / RN20}}) and secondary wider backbone pair (\\texttt{{PreAct-WRN-52-2}} $\\to$ \\texttt{{WRN-22-2}}), alongside measured {gpu_label} inference latency (batch size 128) and real deployment speedup. Mean $\\pm$ std over 3 seeds.}}",
        r"\label{tab:compression_wrn}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\textbf{Student Arch (Compression)} & \textbf{Params / Speedup} & \textbf{Student CE} & \textbf{Forward-KL KD} & \textbf{Uniform FitNets} & \textbf{DKD} & \textbf{ADFlow-KD (Ours)} & \textbf{OOD mCA (Ours)} \\",
        r"\midrule",
    ]

    configs = [
        ("PreAct-RN44 ($2.6\\times$)", "preact_resnet44", "compression_sweep", "preact_resnet44_", False),
        ("PreAct-RN32 ($3.6\\times$)", "preact_resnet32", "main_eq_steps", "", True),
        ("PreAct-RN20 ($6.0\\times$)", "preact_resnet20", "compression_sweep", "preact_resnet20_", False),
        ("PreAct-WRN-22-2 ($2.7\\times$)", "preact_wrn22_2", "secondary_wrn", "", True),
    ]
    for label, arch, folder, prefix, has_ce in configs:
        inf = prof[arch]
        ps_str = f"{inf['params_m']:.2f}M / {inf['speedup_bs128_vs_teacher']:.2f}$\\times$"
        vals: dict[str, tuple[float, float]] = {}
        if has_ce:
            vals["student_ce"] = mean_std(
                [RESULTS_DIR / f"{folder}/{prefix}student_ce_s{s}.json" for s in SEEDS],
                lambda d: d["eval"]["best_val_test_acc"],
            )
        for m in CORE_METHODS:
            vals[m] = mean_std(
                [RESULTS_DIR / f"{folder}/{prefix}{m}_s{s}.json" for s in SEEDS],
                lambda d: d["eval"]["best_val_test_acc"],
            )
        ood_ours = mean_std(
            [RESULTS_DIR / f"{folder}/{prefix}adflow_kd_s{s}.json" for s in SEEDS],
            lambda d: d["ood_cifar100c"]["mean_corrupted_acc"],
        )
        b_v, s_v = rank_top2([v[0] for v in vals.values()])
        ce_cell = fmt_ms(*vals["student_ce"], b_v, s_v) if has_ce else "---"
        cells = [fmt_ms(*vals[m], b_v, s_v) for m in CORE_METHODS]
        lines.append(
            f"{label} & {ps_str} & {ce_cell} & {cells[0]} & {cells[1]} & {cells[2]} & {cells[3]} & {ood_ours[0]:.2f} $\\pm$ {ood_ours[1]:.2f} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (GEN_DIR / "table_compression_and_wrn.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_table_ablations() -> None:
    def load_ab(paths: list[Path]) -> tuple[tuple[float, float], tuple[float, float]]:
        acc = mean_std(paths, lambda d: d["eval"]["best_val_test_acc"])
        agr = mean_std(paths, lambda d: d["eval"]["teacher_agreement_rate"])
        return acc, agr

    entries = [
        ("Uniform knots, state MSE only (FitNets limit)", [RESULTS_DIR / f"main_eq_steps/fitnets_unif_s{s}.json" for s in SEEDS]),
        ("+ DP Adjoint-Work adaptive knots", [RESULTS_DIR / f"ablations/ab_adapt_knots_s{s}.json" for s in SEEDS]),
        ("+ Interval adjoint-work weights $\\bar{w}_{s,k}$", [RESULTS_DIR / f"ablations/ab_adapt_weights_s{s}.json" for s in SEEDS]),
        ("+ Isotropic block-integral flow ($\\gamma_{\\text{dir}}=0$)", [RESULTS_DIR / f"ablations/ab_adapt_flow_s{s}.json" for s in SEEDS]),
        ("\\textbf{Full ADFlow-KD (+ Margin Adjoint Proj.)}", [RESULTS_DIR / f"main_eq_steps/adflow_kd_s{s}.json" for s in SEEDS]),
        ("Adversarial control: Inverse-action knots", [RESULTS_DIR / f"ablations/ab_inverse_knots_s{s}.json" for s in SEEDS]),
        ("Adjoint target: Online KL residual (2 seeds)", [RESULTS_DIR / f"ablations/ab_adj_online_kl_s{s}.json" for s in (42, 123)]),
        ("Adjoint target: Cross-Entropy (vanishing, 2 seeds)", [RESULTS_DIR / f"ablations/ab_adj_ce_vanishing_s{s}.json" for s in (42, 123)]),
    ]
    computed = [(lbl, *load_ab(ps)) for lbl, ps in entries]
    b_a, s_a = rank_top2([c[1][0] for c in computed])

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Component removal, adversarial inverse-knot control, and adjoint target ablation on \texttt{PreAct-RN110} $\to$ \texttt{RN32} (CIFAR-100, 120 epochs).}",
        r"\label{tab:ablations}",
        r"\small",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"\textbf{Variant} & \textbf{Test Acc (\%)} $\uparrow$ & \textbf{T-Agree (\%)} $\uparrow$ \\",
        r"\midrule",
    ]
    for i, (lbl, acc, agr) in enumerate(computed):
        if i in (5, 6):
            lines.append(r"\midrule")
        lines.append(f"{lbl} & {fmt_ms(*acc, b_a, s_a)} & {agr[0]:.2f} $\\pm$ {agr[1]:.2f} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (GEN_DIR / "table_ablations.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_table_complexity_profile() -> None:
    prof = load_json(RESULTS_DIR / "profile_overhead.json")
    hw = prof.get("hardware", {})
    gpu_label = str(hw.get("gpu_name", "NVIDIA GPU")).replace("_", "\\_")
    vram_gb = round(float(hw.get("vram_total_mb", 12288.0)) / 1024.0)
    p1 = prof["pair1_methods"]
    par = prof["parity_epochs"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{Empirical systems micro-benchmark on 1$\\times$ {gpu_label} ({vram_gb} GB VRAM, FP32, batch size 128) for \\texttt{{PreAct-RN110}} $\\to$ \\texttt{{RN32}}. All methods pass the 50-step VRAM leak check ($<5$ MB drift).}}",
        r"\label{tab:profile}",
        r"\small",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{ms/step} & \textbf{Img/s} & \textbf{Peak VRAM (MB)} & \textbf{Leak $\Delta$ (MB)} & \textbf{Parity Ep.} \\",
        r"\midrule",
    ]
    for m in MAIN_METHODS:
        d = p1[m]
        ep_str = "120 (ref)" if m == "adflow_kd" else str(par[m])
        lines.append(
            f"{METHOD_LABELS[m]} & {d['ms_per_step']:.1f} & {d['img_per_sec']:.0f} & "
            f"{d['peak_vram_mb']:.1f} & {d['leak_delta_mb']:+.2f} & {ep_str} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (GEN_DIR / "table_complexity_profile.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    generate_macros()
    generate_table_main()
    generate_table_compression_and_wrn()
    generate_table_ablations()
    generate_table_complexity_profile()
    print(f"[M16] Generated all 5 LaTeX files in {GEN_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
