"""Anti-stall 24-milestone gate verifier for ADFlow-KD.

Stdlib-only so it executes reliably under BOTH system Python (before M01)
and .venv/Scripts/python.exe (M01-M23). Always inspects live disk artifacts
and never blindly trusts cached status flags in PROGRESS.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PROGRESS_PATH = ROOT / "PROGRESS.json"
_WIN_PY = ROOT / ".venv" / "Scripts" / "python.exe"
_POSIX_PY = ROOT / ".venv" / "bin" / "python"
VENV_PYTHON = _WIN_PY if _WIN_PY.exists() or os.name == "nt" else _POSIX_PY

SEEDS = [42, 123, 456]
MAIN_METHODS = ["student_ce", "kd_fwd", "fitnets_unif", "kd_noise", "dkd", "adflow_kd"]
PARITY_METHODS = ["student_ce", "kd_fwd", "fitnets_unif", "kd_noise", "dkd"]
CORE_METHODS = ["kd_fwd", "fitnets_unif", "dkd", "adflow_kd"]
WRN_METHODS = ["student_ce", "kd_fwd", "fitnets_unif", "dkd", "adflow_kd"]
DATA_FRACS = [5, 10, 25, 50]

MILESTONE_ORDER = [f"M{i:02d}" for i in range(24)]

NEXT_HINTS: dict[str, str] = {
    "M00": "Verify blueprint files exist (CLAUDE.md, RUNBOOK.md, docs/01..03, paper/references.bib).",
    "M01": "Create Python 3.12 .venv via `uv venv .venv --python 3.12`, install CUDA PyTorch (cu124) and `-e .[dev]`.",
    "M02": "Implement `src/methods/knots.py`, `src/methods/adjoints.py`, and `tests/unit/test_knots_and_adjoints.py`, then run pytest.",
    "M03": "Implement and run GATE 0 (`src/toy_experiment.py --device cuda --out results/toy_gate0.json`) until all exit criteria pass.",
    "M04": "Implement `src/models/preact_resnet.py` and `tests/unit/test_models.py` (exact telescope identity, no inplace ReLU).",
    "M05": "Implement `src/models/teacher_extractor.py`, `src/methods/losses.py`, and `tests/unit/test_losses_and_extractor.py`.",
    "M06": "Implement `src/config.py`, `src/data/cifar100.py`, `src/data/cifar100c.py`, `src/train.py`, `src/eval.py`, and smoke test.",
    "M07": "Implement and run `scripts/profile_overhead.py` -> `results/profile_overhead.json` (50-step VRAM leak check + parity epochs).",
    "M08": "Implement and run `scripts/run_teachers.py` to train PreAct-RN110 & PreAct-WRN52-2 and calibrate adaptive knots.",
    "M09": "Implement and run `scripts/run_main_eq_steps.py` (Pair 1: 6 methods x 3 seeds = 18 runs).",
    "M10": "Implement and run `scripts/run_main_wall_parity.py` (Pair 1 wall-clock parity: 5 baselines x 3 seeds = 15 runs).",
    "M11": "Implement and run `scripts/run_data_efficiency.py` (5/10/25/50% x 4 methods x 3 seeds = 48 runs).",
    "M12": "Implement and run `scripts/run_compression_sweep.py` (RN20 & RN44 x 4 methods x 3 seeds = 24 runs).",
    "M13": "Implement and run `scripts/run_secondary_wrn.py` (WRN52-2->WRN22-2 x 5 methods x 3 seeds = 15 runs).",
    "M14": "Implement and run `scripts/run_ablations.py` (component removal, inverse knots, lambda/gamma sweeps, adjoint target).",
    "M15": "Implement and run `scripts/run_ood_and_gate1.py` (CIFAR-100-C OOD evaluation + GATE 1 statistical summary).",
    "M16": "Implement and run `scripts/generate_tables.py` -> `paper/generated/macros.tex` and 4 table `.tex` files.",
    "M17": "Implement and run `scripts/generate_figures.py` -> `figures/fig1..fig4.pdf` and `.png`.",
    "M18": "Write complete main LaTeX paper (`paper/main.tex`) using ONLY generated tables/macros and verified references.",
    "M19": "Write complete LaTeX appendix (`paper/appendix.tex`) with full proofs, hyperparams, hardware specs, per-corruption breakdown.",
    "M20": "Implement and run `scripts/audit_paper_numbers.py` and `scripts/compile_paper.py` -> `results/paper_audit.json`.",
    "M21": "Write rigorous 8-point adversarial Reviewer-2 critique in `paper/review_report.md`.",
    "M22": "Execute all concrete Reviewer-2 fixes, append Rebuttal & Revision Log to `paper/review_report.md`, and re-run tables/figs/audit.",
    "M23": "Run final `pytest tests/`, `ruff check src scripts tests`, and `verify_milestone.py --all` for final freeze.",
}


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_progress(data: dict[str, Any]) -> None:
    tmp = PROGRESS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, PROGRESS_PATH)


def run_cmd(cmd: list[str], timeout: int = 300) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode, out
    except Exception as exc:
        return 1, f"Command error: {exc}"


def check_no_forbidden_patterns(paths: list[Path]) -> list[str]:
    issues: list[str] = []
    for p in paths:
        if not p.exists() or p.suffix != ".py":
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        if re.search(r"\bbfloat16\b", text):
            issues.append(f"{p.relative_to(ROOT)} uses forbidden bfloat16 (unsupported on GTX 1650 CC 7.5)")
        if re.search(r"inplace\s*=\s*True", text):
            issues.append(f"{p.relative_to(ROOT)} uses forbidden inplace=True (breaks autograd inspection)")
    return issues


def validate_run_json(path: Path, expected_method: str | None = None, expected_seed: int | None = None) -> tuple[bool, str]:
    if not path.exists():
        return False, f"Missing {path.relative_to(ROOT)}"
    try:
        data = read_json(path)
    except Exception as exc:
        return False, f"Invalid JSON in {path.relative_to(ROOT)}: {exc}"
    if data.get("status") != "complete":
        return False, f"{path.relative_to(ROOT)} status != 'complete' ({data.get('status')})"
    if expected_method is not None and data.get("method") != expected_method:
        return False, f"{path.relative_to(ROOT)} method mismatch: {data.get('method')} != {expected_method}"
    if expected_seed is not None and data.get("seed") != expected_seed:
        return False, f"{path.relative_to(ROOT)} seed mismatch: {data.get('seed')} != {expected_seed}"
    ev = data.get("eval", {})
    for key in ("best_val_acc", "best_val_test_acc", "last_epoch_test_acc"):
        val = ev.get(key)
        if not isinstance(val, (int, float)) or not math.isfinite(val):
            return False, f"{path.relative_to(ROOT)} missing/non-finite eval.{key}"
    ts = data.get("train_stats", {})
    for key in ("cum_train_gpu_sec", "peak_vram_mb"):
        val = ts.get(key)
        if not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
            return False, f"{path.relative_to(ROOT)} invalid train_stats.{key}: {val}"
    return True, "ok"


def check_m00() -> tuple[bool, str]:
    required = [
        "CLAUDE.md",
        "README.md",
        "pyproject.toml",
        ".gitignore",
        ".env.example",
        "RUNBOOK.md",
        "FAILURE_MODES.md",
        "PROMPT_FOR_EXECUTOR.md",
        "PROGRESS.json",
        "docs/01_literature_and_gap.md",
        "docs/02_theory_and_formulation.md",
        "docs/03_experiment_plan.md",
        "docs/adr/001-track-b-adflow-kd-architecture.md",
        "paper/references.bib",
        "scripts/verify_milestone.py",
    ]
    missing = [rel for rel in required if not (ROOT / rel).exists()]
    if missing:
        return False, f"Missing blueprint files: {missing}"
    bib = (ROOT / "paper/references.bib").read_text(encoding="utf-8")
    entry_count = len(re.findall(r"@\w+\{", bib))
    if entry_count < 15:
        return False, f"Expected >=15 verified BibTeX entries, found {entry_count}"
    return True, f"All {len(required)} blueprint files and {entry_count} verified BibTeX entries present."


def check_m01() -> tuple[bool, str]:
    if not VENV_PYTHON.exists():
        return False, f"Missing {VENV_PYTHON.relative_to(ROOT)}. Run `uv venv .venv --python 3.12` and install CUDA PyTorch."
    code, out = run_cmd(
        [
            str(VENV_PYTHON),
            "-c",
            (
                "import sys, torch, torchvision, scipy, matplotlib, pandas, pytest, ruff; "
                "assert sys.version_info[:2] in ((3, 11), (3, 12)), f'Bad Python {sys.version}'; "
                "assert torch.cuda.is_available(), 'torch.cuda.is_available() is False'; "
                "print(f'py={sys.version_info.major}.{sys.version_info.minor} torch={torch.__version__} gpu={torch.cuda.get_device_name(0)}')"
            ),
        ],
        timeout=60,
    )
    if code != 0:
        return False, f"CUDA venv verification failed: {out}"
    return True, f"CUDA venv verified: {out.splitlines()[-1]}"


def check_m02() -> tuple[bool, str]:
    req = [
        ROOT / "src/methods/knots.py",
        ROOT / "src/methods/adjoints.py",
        ROOT / "tests/unit/test_knots_and_adjoints.py",
    ]
    missing = [str(p.relative_to(ROOT)) for p in req if not p.exists()]
    if missing:
        return False, f"Missing files: {missing}"
    issues = check_no_forbidden_patterns(req)
    if issues:
        return False, "; ".join(issues)
    if not VENV_PYTHON.exists():
        return False, "M01 (.venv) must pass first."
    code, out = run_cmd([str(VENV_PYTHON), "-m", "pytest", "tests/unit/test_knots_and_adjoints.py"])
    if code != 0:
        return False, f"Unit tests failed:\n{out[-800:]}"
    return True, f"Unit tests passed: {out.splitlines()[-1]}"


def check_m03() -> tuple[bool, str]:
    toy_script = ROOT / "src/toy_experiment.py"
    toy_json = ROOT / "results/toy_gate0.json"
    if not toy_script.exists() or not toy_json.exists():
        return False, "Missing src/toy_experiment.py or results/toy_gate0.json."
    issues = check_no_forbidden_patterns([toy_script])
    if issues:
        return False, "; ".join(issues)
    data = read_json(toy_json)
    if data.get("status") != "complete":
        return False, f"toy_gate0.json status={data.get('status')}"
    try:
        ls = data["low_sample_d64"]["N256"]
        kl_end = float(ls["endpoint_mse"]["test_mse_mean"])
        kl_unif = float(ls["uniform_traj"]["test_mse_mean"])
        kl_ad = float(ls["adflow_kd"]["test_mse_mean"])
        err_end = 100.0 - float(ls["endpoint_mse"]["test_acc_mean"])
        err_unif = 100.0 - float(ls["uniform_traj"]["test_acc_mean"])
        err_ad = 100.0 - float(ls["adflow_kd"]["test_acc_mean"])
        ds = data["dim_scaling"]["d256"]
        r_ad = float(ds["adflow_kd"]["step_time_ratio_vs_endpoint"])
        r_sob = float(ds["sobolev_oracle"]["step_time_ratio_vs_endpoint"])
        eta = float(data["robustness"]["eta_theoretical"])
    except KeyError as exc:
        return False, f"Missing expected Gate 0 JSON key: {exc}"
    fails: list[str] = []
    if not (err_ad < 0.85 * err_end):
        fails.append(f"adflow_kd error ({err_ad:.2f}%) not < 0.85 * endpoint ({0.85*err_end:.2f}%)")
    if not (err_ad < err_unif):
        fails.append(f"adflow_kd error ({err_ad:.2f}%) not < uniform_traj ({err_unif:.2f}%)")
    if not (kl_ad < 0.92 * kl_end):
        fails.append(f"adflow_kd KL ({kl_ad:.4f}) not < 0.92 * endpoint ({0.92*kl_end:.4f})")
    if not (kl_ad < 0.92 * kl_unif):
        fails.append(f"adflow_kd KL ({kl_ad:.4f}) not < 0.92 * uniform_traj ({0.92*kl_unif:.4f})")
    if not (r_ad <= 2.5):
        fails.append(f"adflow_kd step ratio ({r_ad:.2f}x) exceeds 2.5x")
    if not (r_sob > 2.5 * r_ad):
        fails.append(f"sobolev_oracle ratio ({r_sob:.2f}x) not > 2.5x adflow ratio ({r_ad:.2f}x)")
    if not (eta < 0.85):
        fails.append(f"eta_theoretical ({eta:.3f}) not < 0.85")
    if fails:
        return False, "GATE 0 FAILED: " + " | ".join(fails)
    return True, (
        f"GATE 0 PASSED: acc adflow={100-err_ad:.2f}% vs unif={100-err_unif:.2f}% vs end={100-err_end:.2f}%; "
        f"KL adflow={kl_ad:.3f} vs unif={kl_unif:.3f} vs end={kl_end:.3f}; "
        f"d256 speed adflow={r_ad:.2f}x vs sobolev={r_sob:.2f}x; eta={eta:.3f}"
    )


def check_m04() -> tuple[bool, str]:
    req = [ROOT / "src/models/preact_resnet.py", ROOT / "tests/unit/test_models.py"]
    missing = [str(p.relative_to(ROOT)) for p in req if not p.exists()]
    if missing:
        return False, f"Missing files: {missing}"
    issues = check_no_forbidden_patterns(req)
    if issues:
        return False, "; ".join(issues)
    code, out = run_cmd([str(VENV_PYTHON), "-m", "pytest", "tests/unit/test_models.py"])
    if code != 0:
        return False, f"Model unit tests failed:\n{out[-800:]}"
    return True, f"Model unit tests passed: {out.splitlines()[-1]}"


def check_m05() -> tuple[bool, str]:
    req = [
        ROOT / "src/models/teacher_extractor.py",
        ROOT / "src/methods/losses.py",
        ROOT / "tests/unit/test_losses_and_extractor.py",
    ]
    missing = [str(p.relative_to(ROOT)) for p in req if not p.exists()]
    if missing:
        return False, f"Missing files: {missing}"
    issues = check_no_forbidden_patterns(req)
    if issues:
        return False, "; ".join(issues)
    code, out = run_cmd([str(VENV_PYTHON), "-m", "pytest", "tests/unit/test_losses_and_extractor.py"])
    if code != 0:
        return False, f"Loss/extractor unit tests failed:\n{out[-800:]}"
    return True, f"Loss & extractor unit tests passed: {out.splitlines()[-1]}"


def check_m06() -> tuple[bool, str]:
    req = [
        ROOT / "src/config.py",
        ROOT / "src/data/cifar100.py",
        ROOT / "src/data/cifar100c.py",
        ROOT / "src/train.py",
        ROOT / "src/eval.py",
        ROOT / "tests/integration/test_smoke_pipeline.py",
    ]
    missing = [str(p.relative_to(ROOT)) for p in req if not p.exists()]
    if missing:
        return False, f"Missing files: {missing}"
    issues = check_no_forbidden_patterns(req)
    if issues:
        return False, "; ".join(issues)
    code, out = run_cmd([str(VENV_PYTHON), "-m", "pytest", "tests/"], timeout=600)
    if code != 0:
        return False, f"Test suite failed:\n{out[-1000:]}"
    return True, f"All unit + integration smoke tests passed: {out.splitlines()[-1]}"


def check_m07() -> tuple[bool, str]:
    prof = ROOT / "results/profile_overhead.json"
    if not (ROOT / "scripts/profile_overhead.py").exists() or not prof.exists():
        return False, "Missing scripts/profile_overhead.py or results/profile_overhead.json."
    data = read_json(prof)
    if not data.get("all_leak_tests_passed", False):
        return False, "VRAM leak test failed in results/profile_overhead.json!"
    max_vram = float(data.get("max_peak_vram_mb", 99999.0))
    if max_vram >= 3200.0:
        return False, f"Peak VRAM {max_vram:.1f} MB >= 3200 MB GTX 1650 safety ceiling!"
    pair1 = data.get("pair1_methods", {})
    if "adflow_kd" not in pair1 or "kd_fwd" not in pair1:
        return False, "Missing pair1_methods.adflow_kd or kd_fwd in profile_overhead.json."
    ratio = float(pair1["adflow_kd"]["ms_per_step"]) / float(pair1["kd_fwd"]["ms_per_step"])
    if ratio > 2.2:
        return False, f"adflow_kd overhead ratio {ratio:.2f}x > 2.2x vs kd_fwd; optimize teacher backward!"
    parity = data.get("parity_epochs", {})
    missing_p = [m for m in PARITY_METHODS if m not in parity]
    if missing_p:
        return False, f"Missing parity_epochs entries for: {missing_p}"
    return True, f"Profiler passed: max_vram={max_vram:.1f}MB, adflow/kd_fwd={ratio:.2f}x, parity_epochs={parity}"


def check_m08() -> tuple[bool, str]:
    req_files = [
        ROOT / "checkpoints/teacher_preact_resnet110.pt",
        ROOT / "checkpoints/teacher_preact_wrn52_2.pt",
        ROOT / "results/teachers/preact_resnet110.json",
        ROOT / "results/teachers/preact_wrn52_2.json",
        ROOT / "results/teachers/knots_pair1.json",
        ROOT / "results/teachers/knots_pair2.json",
    ]
    missing = [str(p.relative_to(ROOT)) for p in req_files if not p.exists()]
    if missing:
        return False, f"Missing teacher artifacts: {missing}"
    rn = read_json(ROOT / "results/teachers/preact_resnet110.json")
    wrn = read_json(ROOT / "results/teachers/preact_wrn52_2.json")
    rn_acc = float(rn.get("eval", {}).get("best_val_test_acc", 0.0))
    wrn_acc = float(wrn.get("eval", {}).get("best_val_test_acc", 0.0))
    if rn_acc < 71.0:
        return False, f"PreAct-ResNet-110 teacher acc {rn_acc:.2f}% < 71.0% threshold"
    if wrn_acc < 74.0:
        return False, f"PreAct-WRN-52-2 teacher acc {wrn_acc:.2f}% < 74.0% threshold"
    return True, f"Teachers ready: RN110={rn_acc:.2f}%, WRN52-2={wrn_acc:.2f}%, knots calibrated."


def check_m09() -> tuple[bool, str]:
    bad: list[str] = []
    for m in MAIN_METHODS:
        for s in SEEDS:
            ok, msg = validate_run_json(ROOT / f"results/main_eq_steps/{m}_s{s}.json", m, s)
            if not ok:
                bad.append(msg)
    if bad:
        return False, f"{len(bad)}/18 runs incomplete. First 3: {bad[:3]}"
    return True, "All 18 Pair-1 Equal-Step runs (6 methods x 3 seeds) verified complete."


def check_m10() -> tuple[bool, str]:
    ad_times = []
    for s in SEEDS:
        p = ROOT / f"results/main_eq_steps/adflow_kd_s{s}.json"
        if not p.exists():
            return False, "M09 must complete before M10."
        ad_times.append(float(read_json(p)["train_stats"]["cum_train_gpu_sec"]))
    target_sec = sum(ad_times) / len(ad_times)
    bad: list[str] = []
    for m in PARITY_METHODS:
        for s in SEEDS:
            p = ROOT / f"results/main_wall_parity/{m}_s{s}.json"
            ok, msg = validate_run_json(p, m, s)
            if not ok:
                bad.append(msg)
                continue
            d = read_json(p)
            t = float(d["train_stats"]["cum_train_gpu_sec"])
            if abs(t - target_sec) / target_sec > 0.08:
                bad.append(f"{p.name} wall time {t:.1f}s deviates >8% from target {target_sec:.1f}s")
    if bad:
        return False, f"{len(bad)}/15 wall-parity issues. First 3: {bad[:3]}"
    return True, f"All 15 Wall-Clock Parity runs verified within +-8% of {target_sec:.1f}s."


def check_m11() -> tuple[bool, str]:
    bad: list[str] = []
    for f in DATA_FRACS:
        for m in CORE_METHODS:
            for s in SEEDS:
                ok, msg = validate_run_json(ROOT / f"results/data_efficiency/{m}_f{f}_s{s}.json", m, s)
                if not ok:
                    bad.append(msg)
    if bad:
        return False, f"{len(bad)}/48 data-efficiency runs incomplete. First 3: {bad[:3]}"
    return True, "All 48 Data-Efficiency runs (4 fracs x 4 methods x 3 seeds) verified complete."


def check_m12() -> tuple[bool, str]:
    bad: list[str] = []
    for stu in ("preact_resnet20", "preact_resnet44"):
        for m in CORE_METHODS:
            for s in SEEDS:
                ok, msg = validate_run_json(ROOT / f"results/compression_sweep/{stu}_{m}_s{s}.json", m, s)
                if not ok:
                    bad.append(msg)
    if bad:
        return False, f"{len(bad)}/24 compression-sweep runs incomplete. First 3: {bad[:3]}"
    return True, "All 24 Compression-Sweep runs (RN20 & RN44 x 4 methods x 3 seeds) verified complete."


def check_m13() -> tuple[bool, str]:
    bad: list[str] = []
    for m in WRN_METHODS:
        for s in SEEDS:
            ok, msg = validate_run_json(ROOT / f"results/secondary_wrn/{m}_s{s}.json", m, s)
            if not ok:
                bad.append(msg)
    if bad:
        return False, f"{len(bad)}/15 secondary WRN runs incomplete. First 3: {bad[:3]}"
    return True, "All 15 Secondary WRN runs (WRN52-2->WRN22-2 x 5 methods x 3 seeds) verified complete."


def check_m14() -> tuple[bool, str]:
    expected: list[str] = []
    for name in ("ab_adapt_knots", "ab_adapt_weights", "ab_adapt_flow", "ab_inverse_knots"):
        for s in SEEDS:
            expected.append(f"{name}_s{s}.json")
    for lam in ("0.1", "0.5", "2.0", "5.0"):
        for s in (42, 123):
            expected.append(f"ab_lambda_{lam}_s{s}.json")
    for gam in ("0.0", "0.25", "4.0"):
        for s in (42, 123):
            expected.append(f"ab_gamma_{gam}_s{s}.json")
    for adj in ("online_kl", "ce_vanishing"):
        for s in (42, 123):
            expected.append(f"ab_adj_{adj}_s{s}.json")
    bad: list[str] = []
    for fname in expected:
        ok, msg = validate_run_json(ROOT / "results/ablations" / fname)
        if not ok:
            bad.append(msg)
    if bad:
        return False, f"{len(bad)}/{len(expected)} ablation runs incomplete. First 3: {bad[:3]}"
    return True, f"All {len(expected)} Ablation runs verified complete."


def check_m15() -> tuple[bool, str]:
    ood = ROOT / "results/ood_cifar100c/summary.json"
    g1 = ROOT / "results/gate1_summary.json"
    if not ood.exists() or not g1.exists():
        return False, "Missing results/ood_cifar100c/summary.json or results/gate1_summary.json."
    d1 = read_json(g1)
    status = d1.get("gate1_status")
    if status not in ("PASS_POSITIVE", "PASS_HONEST_TRADEOFF"):
        return False, f"Invalid gate1_status={status}. Expected PASS_POSITIVE or PASS_HONEST_TRADEOFF."
    if "paired_ttests" not in d1:
        return False, "Missing paired_ttests in results/gate1_summary.json."
    return True, f"OOD CIFAR-100-C + GATE 1 verified: status={status}."


def check_m16() -> tuple[bool, str]:
    req = [
        ROOT / "paper/generated/macros.tex",
        ROOT / "paper/generated/table_main.tex",
        ROOT / "paper/generated/table_compression_and_wrn.tex",
        ROOT / "paper/generated/table_ablations.tex",
        ROOT / "paper/generated/table_complexity_profile.tex",
    ]
    missing = [str(p.relative_to(ROOT)) for p in req if not p.exists()]
    if missing:
        return False, f"Missing generated LaTeX files: {missing}"
    for p in req:
        txt = p.read_text(encoding="utf-8")
        if any(tok in txt for tok in ("NaN", "nan", "TODO", "TBD", "FIXME")):
            return False, f"{p.relative_to(ROOT)} contains invalid placeholder/NaN token."
    return True, "All 5 programmatic LaTeX table/macro files verified clean."


def check_m17() -> tuple[bool, str]:
    stems = [
        "fig1_architecture",
        "fig2_toy_verification",
        "fig3_pareto_frontier",
        "fig4_efficiency_and_ablations",
    ]
    bad: list[str] = []
    for st in stems:
        for ext in (".pdf", ".png"):
            p = ROOT / "figures" / f"{st}{ext}"
            if not p.exists() or p.stat().st_size < 10_000:
                bad.append(f"{p.relative_to(ROOT)} missing or <10KB")
    if bad:
        return False, "; ".join(bad)
    return True, "All 4 publication figures (PDF + PNG) verified (>10KB each)."


def check_m18() -> tuple[bool, str]:
    p = ROOT / "paper/main.tex"
    if not p.exists():
        return False, "Missing paper/main.tex"
    txt = p.read_text(encoding="utf-8")
    required_snippets = [
        "\\documentclass",
        "\\begin{abstract}",
        "generated/macros",
        "generated/table_main",
        "\\begin{algorithm}",
        "\\bibliography{references}",
        "appendix",
    ]
    missing = [s for s in required_snippets if s not in txt]
    if missing:
        return False, f"paper/main.tex missing required elements: {missing}"
    if len(txt) < 15_000:
        return False, f"paper/main.tex too short ({len(txt)} chars); write a complete 8-9 page conference paper."
    return True, f"paper/main.tex structure verified ({len(txt)} chars)."


def check_m19() -> tuple[bool, str]:
    p = ROOT / "paper/appendix.tex"
    if not p.exists():
        return False, "Missing paper/appendix.tex"
    txt = p.read_text(encoding="utf-8")
    for kw in ("Proof", "Theorem", "Lemma", "Hyperparameter", "Reproducibility"):
        if kw.lower() not in txt.lower():
            return False, f"paper/appendix.tex missing required section/content: {kw}"
    if len(txt) < 8_000:
        return False, f"paper/appendix.tex too short ({len(txt)} chars); include full proofs and tables."
    return True, f"paper/appendix.tex verified ({len(txt)} chars)."


def check_m20() -> tuple[bool, str]:
    audit_script = ROOT / "scripts/audit_paper_numbers.py"
    compile_script = ROOT / "scripts/compile_paper.py"
    audit_json = ROOT / "results/paper_audit.json"
    if not audit_script.exists() or not compile_script.exists() or not audit_json.exists():
        return False, "Missing audit_paper_numbers.py, compile_paper.py, or results/paper_audit.json."
    d = read_json(audit_json)
    if not d.get("numbers_and_citations_passed", False):
        return False, f"Paper audit failed: {d.get('errors', [])}"
    c_status = d.get("compile_status")
    if c_status == "compiled_ok":
        pdf = ROOT / "paper/main.pdf"
        if not pdf.exists() or pdf.stat().st_size < 50_000:
            return False, "compile_status=compiled_ok but paper/main.pdf missing or <50KB."
        return True, f"Paper audit & PDF compilation PASSED ({pdf.stat().st_size // 1024} KB)."
    if c_status == "unverified_no_tex_engine":
        hwl = ROOT / "HUMAN_WORK_LIST.md"
        if not hwl.exists() or "UNVERIFIED_LATEX_COMPILE" not in hwl.read_text(encoding="utf-8"):
            return False, "compile_status=unverified_no_tex_engine requires UNVERIFIED_LATEX_COMPILE in HUMAN_WORK_LIST.md."
        return True, "Paper number/citation audit PASSED; LaTeX compile honestly logged as unverified_no_tex_engine."
    return False, f"Invalid compile_status={c_status}"


def check_m21() -> tuple[bool, str]:
    p = ROOT / "paper/review_report.md"
    if not p.exists():
        return False, "Missing paper/review_report.md"
    txt = p.read_text(encoding="utf-8")
    required_topics = ["wall-clock", "proof", "baseline", "significance", "action"]
    missing = [t for t in required_topics if t not in txt.lower()]
    if missing or len(txt) < 2500:
        return False, f"paper/review_report.md incomplete (len={len(txt)}, missing topics={missing})."
    return True, f"Adversarial Reviewer-2 report verified ({len(txt)} chars)."


def check_m22() -> tuple[bool, str]:
    p = ROOT / "paper/review_report.md"
    if not p.exists():
        return False, "Missing paper/review_report.md"
    txt = p.read_text(encoding="utf-8")
    if "rebuttal" not in txt.lower() or "revision" not in txt.lower():
        return False, "paper/review_report.md missing 'Rebuttal & Revision Log' section."
    ok20, msg20 = check_m20()
    if not ok20:
        return False, f"Post-revision paper audit failed: {msg20}"
    return True, f"Rebuttal fixes applied & paper re-verified ({msg20})."


def check_m23() -> tuple[bool, str]:
    if not VENV_PYTHON.exists():
        return False, "Missing .venv"
    py_files = list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py"))
    issues = check_no_forbidden_patterns(py_files)
    if issues:
        return False, "Forbidden code patterns detected: " + "; ".join(issues[:5])
    c_test, o_test = run_cmd([str(VENV_PYTHON), "-m", "pytest", "tests/"], timeout=600)
    if c_test != 0:
        return False, f"Final pytest failed:\n{o_test[-800:]}"
    c_lint, o_lint = run_cmd([str(VENV_PYTHON), "-m", "ruff", "check", "src", "scripts", "tests"])
    if c_lint != 0:
        return False, f"Final ruff check failed:\n{o_lint[-800:]}"
    return True, "Final pytest + ruff + anti-pattern hygiene checks all PASSED."


CHECKERS = {
    "M00": check_m00,
    "M01": check_m01,
    "M02": check_m02,
    "M03": check_m03,
    "M04": check_m04,
    "M05": check_m05,
    "M06": check_m06,
    "M07": check_m07,
    "M08": check_m08,
    "M09": check_m09,
    "M10": check_m10,
    "M11": check_m11,
    "M12": check_m12,
    "M13": check_m13,
    "M14": check_m14,
    "M15": check_m15,
    "M16": check_m16,
    "M17": check_m17,
    "M18": check_m18,
    "M19": check_m19,
    "M20": check_m20,
    "M21": check_m21,
    "M22": check_m22,
    "M23": check_m23,
}


def update_one(progress: dict[str, Any], mid: str) -> tuple[bool, str]:
    ok, msg = CHECKERS[mid]()
    entry = progress["milestones"][mid]
    entry["status"] = "passed" if ok else "failed"
    entry["last_checked_utc"] = utc_now()
    entry["details"] = msg
    save_progress(progress)
    return ok, msg


def main() -> int:
    parser = argparse.ArgumentParser(description="ADFlow-KD 24-Milestone Anti-Stall Gate Verifier")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--status", action="store_true", help="Print current PROGRESS.json table")
    group.add_argument("--check", metavar="MID", help="Live-verify one milestone (e.g., M03)")
    group.add_argument("--next", action="store_true", help="Find and print next incomplete milestone")
    group.add_argument("--all", action="store_true", help="Live-verify all 24 milestones end-to-end")
    args = parser.parse_args()

    progress = read_json(PROGRESS_PATH)

    if args.status:
        passed = 0
        for mid in MILESTONE_ORDER:
            e = progress["milestones"][mid]
            st = e["status"]
            if st == "passed":
                passed += 1
            print(f"{mid} [{st.upper():7s}] {e['title']}")
        print(f"\nProgress: {passed}/{len(MILESTONE_ORDER)} milestones passed.")
        return 0

    if args.check:
        mid = args.check.upper()
        if mid not in CHECKERS:
            print(f"Unknown milestone: {mid}")
            return 2
        ok, msg = update_one(progress, mid)
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {mid}: {msg}")
        return 0 if ok else 1

    if args.next:
        for mid in MILESTONE_ORDER:
            ok, msg = update_one(progress, mid)
            if not ok:
                e = progress["milestones"][mid]
                print("=" * 72)
                print(f"NEXT_REQUIRED_MILESTONE: {mid} — {e['title']}")
                print(f"CURRENT_GAP: {msg}")
                print(f"ACTION_REQUIRED: {NEXT_HINTS[mid]}")
                print(f"RUNBOOK_REF: See section `### {mid}` in RUNBOOK.md")
                print("RULE: DO NOT STOP OR ASK USER. Execute this milestone immediately,")
                print(f"      then run `verify_milestone.py --check {mid}` and `--next`.")
                print("=" * 72)
                return 1
        print("ALL_24_MILESTONES_VERIFIED_COMPLETE")
        return 0

    if args.all:
        failed_mids: list[str] = []
        for mid in MILESTONE_ORDER:
            ok, msg = update_one(progress, mid)
            tag = "PASS" if ok else "FAIL"
            print(f"[{tag}] {mid}: {msg}")
            if not ok:
                failed_mids.append(mid)
        if failed_mids:
            print(f"\nINCOMPLETE: {len(failed_mids)} milestones failed -> {failed_mids}")
            print("DO NOT STOP. Run `verify_milestone.py --next` and resolve the first failure.")
            return 1
        print("\nALL_24_MILESTONES_VERIFIED_COMPLETE")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
