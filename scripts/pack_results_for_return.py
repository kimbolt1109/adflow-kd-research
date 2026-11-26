"""Run on the RTX 3060 machine after M06-M17 finish to verify & pack ONE return bundle zip.

Outputs:
  adflow_kd_rtx3060_results_bundle.zip  (in the workspace root)
containing:
  - All results/**/*.json and results/engineering_log.jsonl
  - All figures/*.pdf and figures/*.png
  - All paper/generated/*.tex
  - Updated PROGRESS.json
  - data/cifar100c/meta.json (provenance of CIFAR-100-C)
  - Teacher checkpoints checkpoints/teacher_preact_resnet110.pt and teacher_preact_wrn52_2.pt
  - RETURN_SUMMARY.md (human-readable verified results report)
  - RETURN_MANIFEST.json (SHA-256 checksums for every bundled file)
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_ZIP = ROOT / "adflow_kd_rtx3060_results_bundle.zip"

REQUIRED_MILESTONES_FULL = [f"M{i:02d}" for i in range(18)]  # M00..M17
REQUIRED_MILESTONES_GPU_ONLY = [f"M{i:02d}" for i in range(16)]  # M00..M15


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_milestones(mids: list[str]) -> list[str]:
    failures: list[str] = []
    for mid in mids:
        proc = subprocess.run(
            [sys.executable, "scripts/verify_milestone.py", "--check", mid],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        line = (proc.stdout + proc.stderr).strip().splitlines()[-1] if (proc.stdout + proc.stderr).strip() else ""
        print(line)
        if proc.returncode != 0:
            failures.append(f"{mid}: {line}")
    return failures


def build_return_summary() -> str:
    lines = [
        "# ADFlow-KD RTX 3060 Return Summary",
        f"- **Packed UTC:** {dt.datetime.now(dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}",
    ]
    prof_path = ROOT / "results/profile_overhead.json"
    if prof_path.exists():
        prof = json.loads(prof_path.read_text(encoding="utf-8"))
        hw = prof.get("hardware", {})
        lines.extend(
            [
                f"- **Hardware:** {hw.get('gpu_name')} ({hw.get('vram_total_mb')} MB), PyTorch {hw.get('torch_version')}, CUDA {hw.get('cuda_version')}",
                f"- **Peak VRAM (Max across all methods):** {prof.get('max_peak_vram_mb', 0.0):.1f} MB",
                f"- **ADFlow-KD / Forward-KL step ratio:** {prof.get('adflow_to_kd_fwd_step_ratio', 0.0):.2f}x",
                f"- **Parity epochs:** `{prof.get('parity_epochs')}`",
            ]
        )

    g1_path = ROOT / "results/gate1_summary.json"
    if g1_path.exists():
        g1 = json.loads(g1_path.read_text(encoding="utf-8"))
        lines.append(f"- **GATE 1 Status:** `{g1.get('gate1_status')}`")
        lines.append("\n## Main Benchmark (Pair 1: PreAct-RN110 -> PreAct-RN32, 3 seeds)")
        lines.append("| Method | Eq-Steps Clean (%) | Wall-Parity Clean (%) | CIFAR-100-C mCA (%) |")
        lines.append("| :--- | :---: | :---: | :---: |")
        eq = g1.get("pair1_eq_steps_clean", {})
        wp = g1.get("pair1_wall_parity_clean", {})
        ood = g1.get("pair1_eq_steps_ood", {})
        for m in eq:
            lines.append(
                f"| `{m}` | {eq[m]['mean']:.2f} ± {eq[m]['std']:.2f} | "
                f"{wp[m]['mean']:.2f} ± {wp[m]['std']:.2f} | "
                f"{ood[m]['mean']:.2f} ± {ood[m]['std']:.2f} |"
            )
    return "\n".join(lines) + "\n"


def collect_return_files(include_all_checkpoints: bool = False) -> list[Path]:
    files: list[Path] = []
    for single in ("PROGRESS.json", "data/cifar100c/meta.json"):
        p = ROOT / single
        if p.exists() and p.is_file():
            files.append(p)

    for folder in ("results", "figures", "paper/generated"):
        base = ROOT / folder
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and not p.name.endswith(".tmp"):
                files.append(p)

    # Always include the two teacher checkpoints (~19 MB total) for fast local reproducibility
    ckpt_dir = ROOT / "checkpoints"
    if ckpt_dir.exists():
        if include_all_checkpoints:
            for p in sorted(ckpt_dir.rglob("*.pt")):
                files.append(p)
        else:
            for name in ("teacher_preact_resnet110.pt", "teacher_preact_wrn52_2.pt"):
                p = ckpt_dir / name
                if p.exists():
                    files.append(p)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify M00-M17 and pack single return bundle zip")
    parser.add_argument("--allow-partial", action="store_true", help="Pack even if some milestones failed (diagnostic only)")
    parser.add_argument("--gpu-only", action="store_true", help="Require only M00-M15 (skip M16/M17 requirement)")
    parser.add_argument("--include-all-checkpoints", action="store_true", help="Also include all student .pt checkpoints (~200 MB)")
    args = parser.parse_args()

    req_mids = REQUIRED_MILESTONES_GPU_ONLY if args.gpu_only else REQUIRED_MILESTONES_FULL
    failures = verify_milestones(req_mids)
    if failures and not args.allow_partial:
        print("\n[PACK BLOCKED] Cannot create final return bundle while milestones are incomplete:")
        for f in failures:
            print("  -", f)
        print("Fix the failed milestones above and re-run `scripts/pack_results_for_return.py`.")
        return 1

    summary_md = build_return_summary()
    files = collect_return_files(include_all_checkpoints=args.include_all_checkpoints)
    manifest_entries: list[dict[str, Any]] = []

    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            rel = p.relative_to(ROOT).as_posix()
            zf.write(p, arcname=rel)
            manifest_entries.append(
                {"path": rel, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
            )
        zf.writestr("RETURN_SUMMARY.md", summary_md)
        manifest = {
            "bundle": "adflow_kd_rtx3060_results_bundle",
            "created_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "all_required_milestones_passed": len(failures) == 0,
            "required_milestones": req_mids,
            "failures": failures,
            "file_count": len(manifest_entries),
            "files": manifest_entries,
        }
        zf.writestr("RETURN_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")

    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Return zip corrupted at {bad}")

    size_mb = OUT_ZIP.stat().st_size / (1024.0 * 1024.0)
    bundle_sha = sha256_file(OUT_ZIP)
    print("\n" + "=" * 72)
    print(f"RETURN_BUNDLE_FILE: {OUT_ZIP}")
    print(f"RETURN_BUNDLE_SIZE: {size_mb:.2f} MB ({len(files)} files)")
    print(f"RETURN_BUNDLE_SHA256: {bundle_sha}")
    if len(failures) == 0:
        print("RETURN_BUNDLE_VERIFIED_READY")
    else:
        print(f"RETURN_BUNDLE_PARTIAL ({len(failures)} failures)")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
