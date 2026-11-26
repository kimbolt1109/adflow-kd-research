"""Pack the verified ADFlow-KD workspace into a single portable zip for the RTX 3060 machine."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"
OUT_ZIP = DIST_DIR / "adflow_kd_to_rtx3060.zip"

INCLUDE_ROOT_FILES = [
    "RTX3060_AGENT_HANDOFF.md",
    "RUNBOOK.md",
    "FAILURE_MODES.md",
    "PROMPT_FOR_EXECUTOR.md",
    "CLAUDE.md",
    "README.md",
    "PROGRESS.json",
    "pyproject.toml",
    ".gitignore",
    ".env.example",
]

INCLUDE_DIRS = [
    "docs",
    "src",
    "scripts",
    "tests",
    "paper",
    "results",
]

SKIP_DIR_NAMES = {"__pycache__", ".pytest_cache", ".ruff_cache", ".venv", ".git", "dist"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".tmp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files() -> list[Path]:
    files: list[Path] = []
    for rel in INCLUDE_ROOT_FILES:
        p = ROOT / rel
        if p.exists() and p.is_file():
            files.append(p)
    for dname in INCLUDE_DIRS:
        base = ROOT / dname
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if any(part in SKIP_DIR_NAMES for part in p.parts):
                continue
            if p.suffix in SKIP_SUFFIXES:
                continue
            files.append(p)
    return files


def main() -> int:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    files = collect_files()
    manifest_entries = []

    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            rel = p.relative_to(ROOT).as_posix()
            zf.write(p, arcname=f"adflow_kd_rtx3060/{rel}")
            manifest_entries.append(
                {"path": rel, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
            )
        manifest = {
            "package": "adflow_kd_to_rtx3060",
            "created_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "file_count": len(manifest_entries),
            "files": manifest_entries,
        }
        zf.writestr(
            "adflow_kd_rtx3060/PACKAGE_MANIFEST.json",
            json.dumps(manifest, indent=2) + "\n",
        )

    # Verify archive integrity
    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Zip integrity check failed on {bad}")

    # Copy standalone handoff markdown right next to the zip for convenience
    shutil.copy2(ROOT / "RTX3060_AGENT_HANDOFF.md", DIST_DIR / "RTX3060_AGENT_HANDOFF.md")

    size_kb = OUT_ZIP.stat().st_size / 1024.0
    print(f"PACK_RTX3060_OK: {OUT_ZIP} ({size_kb:.1f} KB, {len(files)} files, sha256={sha256_file(OUT_ZIP)[:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
