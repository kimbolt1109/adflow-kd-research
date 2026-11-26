# ADFlow-KD: Adjoint-Weighted Depth-Flow Integral Knowledge Distillation

**Track B — Derivative-to-Integral Knowledge Distillation (Depth-Flow Adjoint Layer Compression)**

This repository contains the complete, publication-grade research blueprint, anti-stall autonomous execution runbook, failure-mode guardrails, and milestone verifier for **ADFlow-KD** targeting top-tier ML venues (ICLR / ICML / NeurIPS), engineered specifically for local execution on a **Windows PC with NVIDIA GeForce GTX 1650 (4 GB VRAM)**.

## Quickstart for Autonomous Executor Model
1. Read [`PROMPT_FOR_EXECUTOR.md`](PROMPT_FOR_EXECUTOR.md) and [`RUNBOOK.md`](RUNBOOK.md).
2. Check current milestone status:
   ```powershell
   python scripts/verify_milestone.py --next
   ```
3. Execute milestones `M01` through `M23` sequentially until `verify_milestone.py --all` exits `0` with `ALL_24_MILESTONES_VERIFIED_COMPLETE`.

## Key Files
- [`PROMPT_FOR_EXECUTOR.md`](PROMPT_FOR_EXECUTOR.md) — Copy-paste launch prompt for an autonomous coding agent.
- [`RUNBOOK.md`](RUNBOOK.md) — Exact 24-milestone execution specification (every file, signature, CLI command, and pass gate).
- [`FAILURE_MODES.md`](FAILURE_MODES.md) — 22 calculated failure modes for weaker models with mechanical guardrails and fallback ladders.
- [`PROGRESS.json`](PROGRESS.json) — Machine-checked milestone state machine.
- [`scripts/verify_milestone.py`](scripts/verify_milestone.py) — Automated milestone and gate verifier.
- [`docs/01_literature_and_gap.md`](docs/01_literature_and_gap.md) — Literature positioning and novelty carving.
- [`docs/02_theory_and_formulation.md`](docs/02_theory_and_formulation.md) — Complete mathematical derivation, proofs, and complexity analysis.
- [`docs/03_experiment_plan.md`](docs/03_experiment_plan.md) — Exact experiment matrix, compute-parity protocol, ablations, and hardware budget.
- [`paper/references.bib`](paper/references.bib) — Pre-verified BibTeX database (zero fabricated citations).
