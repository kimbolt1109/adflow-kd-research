"""Sequential idempotent GPU pipeline orchestrator for M06 through M17."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

GPU_STAGES: list[tuple[str, list[str]]] = [
    ("M06", [PY, "scripts/verify_milestone.py", "--check", "M06"]),
    ("M07", [PY, "-u", "scripts/profile_overhead.py"]),
    ("M08", [PY, "-u", "scripts/run_teachers.py"]),
    ("M09", [PY, "-u", "scripts/run_main_eq_steps.py"]),
    ("M10", [PY, "-u", "scripts/run_main_wall_parity.py"]),
    ("M11", [PY, "-u", "scripts/run_data_efficiency.py"]),
    ("M12", [PY, "-u", "scripts/run_compression_sweep.py"]),
    ("M13", [PY, "-u", "scripts/run_secondary_wrn.py"]),
    ("M14", [PY, "-u", "scripts/run_ablations.py"]),
    ("M15", [PY, "-u", "scripts/run_ood_and_gate1.py"]),
]

ARTIFACT_STAGES: list[tuple[str, list[str]]] = [
    ("M16", [PY, "-u", "scripts/generate_tables.py"]),
    ("M17", [PY, "-u", "scripts/generate_figures.py"]),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ADFlow-KD GPU experiment pipeline M06-M17")
    parser.add_argument("--stop-after-m15", action="store_true", help="Stop after M15 (skip M16/M17)")
    args = parser.parse_args()

    stages = GPU_STAGES if args.stop_after_m15 else (GPU_STAGES + ARTIFACT_STAGES)
    for mid, cmd in stages:
        chk = subprocess.run([PY, "scripts/verify_milestone.py", "--check", mid], cwd=str(ROOT))
        if chk.returncode == 0:
            print(f"[PIPELINE SKIP] {mid} already PASSED.", flush=True)
            continue
        print(f"\n==================== [PIPELINE START {mid}] ====================", flush=True)
        res = subprocess.run(cmd, cwd=str(ROOT))
        if res.returncode != 0:
            print(f"[PIPELINE FAIL] {mid} command exited {res.returncode}", flush=True)
            return res.returncode
        chk2 = subprocess.run([PY, "scripts/verify_milestone.py", "--check", mid], cwd=str(ROOT))
        if chk2.returncode != 0:
            print(f"[PIPELINE GATE FAIL] {mid} verification failed!", flush=True)
            return chk2.returncode
        print(f"==================== [PIPELINE PASS {mid}] ====================\n", flush=True)

    done_tag = "ALL_GPU_MILESTONES_M06_TO_M15_COMPLETE" if args.stop_after_m15 else "ALL_RTX3060_MILESTONES_M06_TO_M17_COMPLETE"
    print(done_tag, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
