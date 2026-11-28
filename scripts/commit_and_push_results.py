"""Run on the RTX 3060 machine after M06-M17 finish to verify, commit, and push results to GitHub."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
REQUIRED_MILESTONES_FULL = [f"M{i:02d}" for i in range(18)]  # M00..M17
MAX_FILE_MB = 45.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_git(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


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
        out = (proc.stdout + proc.stderr).strip()
        last = out.splitlines()[-1] if out else ""
        print(last)
        if proc.returncode != 0:
            failures.append(f"{mid}: {last}")
    return failures


def write_summary_and_manifest(failures: list[str]) -> tuple[Path, Path, str]:
    lines = [
        "# ADFlow-KD RTX 3060 Experiment Results Summary",
        f"- **Completed UTC:** {dt.datetime.now(dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}",
    ]
    headline = "M06-M17 complete"
    prof_path = ROOT / "results/profile_overhead.json"
    if prof_path.exists():
        prof = json.loads(prof_path.read_text(encoding="utf-8"))
        hw = prof.get("hardware", {})
        lines.extend(
            [
                f"- **Hardware:** {hw.get('gpu_name')} ({hw.get('vram_total_mb')} MB), PyTorch {hw.get('torch_version')}, CUDA {hw.get('cuda_version')}",
                f"- **Max Peak VRAM:** {prof.get('max_peak_vram_mb', 0.0):.1f} MB",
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
        if "adflow_kd" in eq and "kd_fwd" in eq:
            headline = (
                f"ADFlow-KD {eq['adflow_kd']['mean']:.2f}% vs KD {eq['kd_fwd']['mean']:.2f}% "
                f"(OOD {ood['adflow_kd']['mean']:.2f}%)"
            )

    summary_path = ROOT / "results/RTX3060_RETURN_SUMMARY.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest_entries: list[dict[str, Any]] = []
    for folder in ("results", "figures", "paper/generated"):
        base = ROOT / folder
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and not p.name.endswith(".tmp") and p.name != "RETURN_MANIFEST.json":
                manifest_entries.append(
                    {
                        "path": p.relative_to(ROOT).as_posix(),
                        "size_bytes": p.stat().st_size,
                        "sha256": sha256_file(p),
                    }
                )
    manifest_path = ROOT / "results/RETURN_MANIFEST.json"
    manifest = {
        "created_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "all_m00_to_m17_passed": len(failures) == 0,
        "failures": failures,
        "file_count": len(manifest_entries),
        "files": manifest_entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return summary_path, manifest_path, headline


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify M00-M17 and commit+push results to GitHub")
    parser.add_argument("--branch", default="main", help="Target git branch (default: main)")
    parser.add_argument("--no-push", action="store_true", help="Commit locally without pushing")
    args = parser.parse_args()

    failures = verify_milestones(REQUIRED_MILESTONES_FULL)
    if failures:
        print("\n[PUSH BLOCKED] Cannot commit/push final results while milestones are incomplete:")
        for f in failures:
            print("  -", f)
        return 1

    _, _, headline = write_summary_and_manifest(failures)

    # Stage verified outputs (gitignore excludes data/, checkpoints/, .venv/, *.pt)
    stage_targets = ["results", "figures", "paper/generated", "PROGRESS.json"]
    run_git(["add", *stage_targets])

    # Guard against accidentally staging any large binary >45 MB
    staged = run_git(["diff", "--cached", "--name-only"]).stdout.splitlines()
    oversized = []
    for rel in staged:
        p = ROOT / rel
        if p.exists() and p.stat().st_size > MAX_FILE_MB * 1024 * 1024:
            oversized.append(f"{rel} ({p.stat().st_size / (1024*1024):.1f} MB)")
    if oversized:
        print(f"[PUSH BLOCKED] Refusing to commit oversized files > {MAX_FILE_MB} MB: {oversized}")
        return 1

    if not staged:
        print("[GIT] No new staged changes to commit.")
    else:
        msg = f"Add verified RTX 3060 ADFlow-KD results (M06-M17): {headline}"
        commit_res = run_git(["commit", "-m", msg], check=False)
        print(commit_res.stdout.strip())
        if commit_res.returncode != 0:
            print(commit_res.stderr.strip())
            return commit_res.returncode

    if args.no_push:
        print("GITHUB_COMMIT_LOCAL_OK (push skipped by --no-push)")
        return 0

    pull = run_git(["pull", "--rebase", "origin", args.branch], check=False)
    if pull.returncode != 0:
        print("[GIT PULL WARNING]", pull.stderr.strip())

    push = run_git(["push", "origin", args.branch], check=False)
    if push.returncode != 0:
        print("[GIT PUSH FAILED]", push.stderr.strip())
        print("Fallback: run `scripts/pack_results_for_return.py` to export a single zip bundle.")
        return push.returncode

    sha = run_git(["rev-parse", "--short", "HEAD"]).stdout.strip()
    print("\n" + "=" * 72)
    print(f"COMMIT_SHA: {sha}")
    print(f"HEADLINE: {headline}")
    print("GITHUB_PUSH_VERIFIED_COMPLETE")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
