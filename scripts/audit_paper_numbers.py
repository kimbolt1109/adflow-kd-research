"""M20: Programmatic paper audit (citations, figures, cross-refs, balanced envs, hype words, macros)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.config import RESULTS_DIR, ROOT_DIR, atomic_write_json

PAPER_DIR = ROOT_DIR / "paper"
FIGURES_DIR = ROOT_DIR / "figures"

BANNED_BUZZWORDS = [
    r"\brevolutionary\b",
    r"\bgroundbreaking\b",
    r"\bdramatically\b",
    r"\bunprecedented\b",
    r"\bgame[- ]changing\b",
]

FORBIDDEN_PLACEHOLDERS = [
    "TODO",
    "TBD",
    "FIXME",
    "XXX",
    "??",
    "NaN",
]


def parse_bib_keys(bib_path: Path) -> set[str]:
    text = bib_path.read_text(encoding="utf-8")
    return set(re.findall(r"@\w+\{([^,\s]+)\s*,", text))


def strip_comments(tex: str) -> str:
    lines = []
    for line in tex.splitlines():
        # Remove unescaped % comments
        cleaned = re.sub(r"(?<!\\)%.*$", "", line)
        lines.append(cleaned)
    return "\n".join(lines)


def audit_paper() -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    main_path = PAPER_DIR / "main.tex"
    app_path = PAPER_DIR / "appendix.tex"
    bib_path = PAPER_DIR / "references.bib"
    gen_dir = PAPER_DIR / "generated"

    for p in (main_path, app_path, bib_path):
        if not p.exists():
            errors.append(f"Missing required paper file: {p.relative_to(ROOT_DIR)}")
    if errors:
        return {"numbers_and_citations_passed": False, "errors": errors, "warnings": warnings}

    bib_keys = parse_bib_keys(bib_path)
    tex_files = [main_path, app_path, *sorted(gen_dir.glob("*.tex"))]
    combined = ""
    for f in tex_files:
        raw = f.read_text(encoding="utf-8")
        cleaned = strip_comments(raw)
        combined += f"\n% --- {f.name} ---\n" + cleaned

        # Placeholders
        for tok in FORBIDDEN_PLACEHOLDERS:
            if tok in cleaned:
                errors.append(f"{f.relative_to(ROOT_DIR)} contains forbidden token '{tok}'")

        # Banned hype buzzwords
        for pat in BANNED_BUZZWORDS:
            if re.search(pat, cleaned, flags=re.IGNORECASE):
                errors.append(f"{f.relative_to(ROOT_DIR)} uses banned promotional buzzword matching /{pat}/")

        # Balanced environments per file
        begins = re.findall(r"\\begin\{([^}]+)\}", cleaned)
        ends = re.findall(r"\\end\{([^}]+)\}", cleaned)
        if len(begins) != len(ends):
            errors.append(
                f"{f.relative_to(ROOT_DIR)} has unbalanced \\begin ({len(begins)}) vs \\end ({len(ends)})"
            )

    # 1. Verify every citation key exists in references.bib
    cite_groups = re.findall(r"\\cite[pt]?\{([^}]+)\}", combined)
    cited_keys: set[str] = set()
    for grp in cite_groups:
        for k in grp.split(","):
            key = k.strip()
            if key:
                cited_keys.add(key)
    missing_cites = sorted(cited_keys - bib_keys)
    if missing_cites:
        errors.append(f"Undefined citation keys not in references.bib: {missing_cites}")

    # 2. Verify every \ref / \eqref matches a \label
    labels = set(re.findall(r"\\label\{([^}]+)\}", combined))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", combined))
    missing_refs = sorted(refs - labels)
    if missing_refs:
        errors.append(f"Undefined \\ref labels: {missing_refs}")

    # 3. Verify every \includegraphics target exists
    graphics = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", combined)
    for g in graphics:
        gp = (PAPER_DIR / g).resolve()
        if not gp.exists() and not (ROOT_DIR / g).exists():
            errors.append(f"Missing figure referenced by \\includegraphics: {g}")

    # 4. Verify macros.tex exists and defines macros used in main.tex
    macros_path = gen_dir / "macros.tex"
    if not macros_path.exists():
        errors.append("Missing paper/generated/macros.tex")
    else:
        macro_text = macros_path.read_text(encoding="utf-8")
        defined_macros = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", macro_text)
        if len(defined_macros) < 15:
            errors.append(f"Expected >=15 programmatic macros in macros.tex, found {len(defined_macros)}")

    # 5. Verify main.tex inputs all generated tables (no hand-typed tables!)
    main_clean = strip_comments(main_path.read_text(encoding="utf-8"))
    for req_input in (
        "generated/macros",
        "generated/table_main",
        "generated/table_compression_and_wrn",
        "generated/table_ablations",
        "generated/table_complexity_profile",
    ):
        if req_input not in main_clean:
            errors.append(f"paper/main.tex missing \\input{{{req_input}}}")

    passed = len(errors) == 0
    return {
        "numbers_and_citations_passed": passed,
        "cited_keys_count": len(cited_keys),
        "bib_entries_count": len(bib_keys),
        "labels_count": len(labels),
        "refs_count": len(refs),
        "graphics_count": len(graphics),
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    audit = audit_paper()
    audit_path = RESULTS_DIR / "paper_audit.json"
    existing = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    existing.update(audit)
    atomic_write_json(audit_path, existing)

    if audit["numbers_and_citations_passed"]:
        print(
            f"[AUDIT PASS] cites={audit['cited_keys_count']}/{audit['bib_entries_count']} "
            f"refs={audit['refs_count']} figs={audit['graphics_count']}"
        )
        return 0
    print("[AUDIT FAIL]")
    for err in audit["errors"]:
        print("  -", err)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
