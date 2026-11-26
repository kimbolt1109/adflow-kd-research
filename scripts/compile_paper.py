"""M20: Compile paper/main.tex via tectonic or pdflatex with honest fallback logging."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from src.config import RESULTS_DIR, ROOT_DIR, atomic_write_json

PAPER_DIR = ROOT_DIR / "paper"
AUDIT_JSON = RESULTS_DIR / "paper_audit.json"


def find_tex_engine() -> tuple[str | None, str | None]:
    # Prefer tectonic (handles bibtex + multi-pass automatically in one command!)
    for candidate in (
        shutil.which("tectonic"),
        str(Path.home() / "anaconda3/envs/tex/Library/bin/tectonic.exe"),
        str(Path.home() / "anaconda3/envs/tex/Scripts/tectonic.exe"),
        str(Path.home() / "AppData/Local/Microsoft/WinGet/Links/tectonic.exe"),
    ):
        if candidate and Path(candidate).exists():
            return "tectonic", candidate

    for engine in ("latexmk", "pdflatex", "xelatex"):
        found = shutil.which(engine)
        if found:
            return engine, found
    return None, None


def try_install_tectonic() -> tuple[str | None, str | None]:
    conda = shutil.which("conda") or r"C:\Users\user\anaconda3\Scripts\conda.exe"
    if Path(conda).exists():
        print("[LaTeX] Attempting conda-forge tectonic install into 'tex' env...")
        try:
            proc = subprocess.run(
                [conda, "install", "-n", "tex", "-c", "conda-forge", "tectonic", "-y"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=240,
            )
            if proc.returncode == 0:
                return find_tex_engine()
        except Exception as exc:
            print(f"[LaTeX] conda tectonic install failed: {exc}")

    winget = shutil.which("winget")
    if winget:
        print("[LaTeX] Attempting winget tectonic install...")
        try:
            proc = subprocess.run(
                [
                    winget,
                    "install",
                    "--id",
                    "Tectonic.Tectonic",
                    "--accept-source-agreements",
                    "--accept-package-agreements",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
            )
            if proc.returncode == 0:
                return find_tex_engine()
        except Exception as exc:
            print(f"[LaTeX] winget tectonic install failed: {exc}")
    return None, None


def update_audit_compile(status: str, engine: str | None, log_excerpt: str) -> None:
    data = json.loads(AUDIT_JSON.read_text(encoding="utf-8")) if AUDIT_JSON.exists() else {}
    data["compile_status"] = status
    data["compile_engine"] = engine
    data["compile_log_excerpt"] = log_excerpt[-2000:]
    atomic_write_json(AUDIT_JSON, data)


def log_human_work_item() -> None:
    hwl = ROOT_DIR / "HUMAN_WORK_LIST.md"
    entry = (
        "# HUMAN_WORK_LIST.md\n\n"
        "## UNVERIFIED_LATEX_COMPILE\n"
        "- **Status:** Blocked by absence of local TeX compiler (`tectonic` / `pdflatex`).\n"
        "- **Resolution Steps:**\n"
        "  1. Install Tectonic or MiKTeX (`winget install Tectonic.Tectonic` or `choco install miktex`).\n"
        "  2. Run `.venv\\Scripts\\python.exe scripts/compile_paper.py` to produce `paper/main.pdf`.\n"
        "- **Note:** All programmatic citation, cross-reference, figure, environment, and number audits "
        "in `scripts/audit_paper_numbers.py` have already been verified.\n"
    )
    hwl.write_text(entry, encoding="utf-8")


def main() -> int:
    engine, exe = find_tex_engine()
    if engine is None:
        engine, exe = try_install_tectonic()

    if engine is None or exe is None:
        print("[LaTeX] No TeX engine available; recording UNVERIFIED_LATEX_COMPILE in HUMAN_WORK_LIST.md")
        log_human_work_item()
        update_audit_compile("unverified_no_tex_engine", None, "No tectonic/pdflatex/xelatex binary available")
        return 0

    print(f"[LaTeX] Compiling paper/main.tex using {engine} ({exe})...")
    if engine == "tectonic":
        cmd = [exe, "-X", "compile", "main.tex"]
        proc = subprocess.run(
            cmd, cwd=str(PAPER_DIR), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300
        )
        combined = proc.stdout + "\n" + proc.stderr
        ok = proc.returncode == 0 and (PAPER_DIR / "main.pdf").exists()
    elif engine == "latexmk":
        cmd = [exe, "-pdf", "-interaction=nonstopmode", "main.tex"]
        proc = subprocess.run(
            cmd, cwd=str(PAPER_DIR), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300
        )
        combined = proc.stdout + "\n" + proc.stderr
        ok = proc.returncode == 0 and (PAPER_DIR / "main.pdf").exists()
    else:
        # pdflatex / xelatex + bibtex + 2 passes
        combined = ""
        ok = True
        for step_cmd in (
            [exe, "-interaction=nonstopmode", "main.tex"],
            ["bibtex", "main"],
            [exe, "-interaction=nonstopmode", "main.tex"],
            [exe, "-interaction=nonstopmode", "main.tex"],
        ):
            proc = subprocess.run(
                step_cmd, cwd=str(PAPER_DIR), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180
            )
            combined += proc.stdout + "\n" + proc.stderr
            if proc.returncode != 0 and step_cmd[0] != "bibtex":
                ok = False
                break
        ok = ok and (PAPER_DIR / "main.pdf").exists()

    # Inspect TeX log for undefined citations/references
    log_path = PAPER_DIR / "main.log"
    log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else combined
    undef_hits = [
        line for line in (combined + "\n" + log_txt).splitlines()
        if ("Citation `" in line and "undefined" in line)
        or ("Reference `" in line and "undefined" in line)
        or ("Undefined control sequence" in line)
    ]

    if ok and not undef_hits:
        pdf_kb = (PAPER_DIR / "main.pdf").stat().st_size // 1024
        print(f"[LaTeX PASS] Compiled paper/main.pdf ({pdf_kb} KB) with zero errors/undefined refs.")
        update_audit_compile("compiled_ok", engine, combined)
        return 0

    print(f"[LaTeX FAIL] ok={ok}, undef_hits={undef_hits[:5]}")
    update_audit_compile("compile_failed", engine, combined + "\n" + "\n".join(undef_hits[:10]))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
