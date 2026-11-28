# ADFlow-KD: Adjoint-Weighted Depth-Flow Integral Knowledge Distillation

**Track B — Derivative-to-Integral Knowledge Distillation (Depth-Flow Adjoint Layer Compression)**

This repository contains the complete, publication-grade research blueprint, mathematical proofs, PyTorch implementation, anti-stall 24-milestone execution framework, and automated verification pipeline for **ADFlow-KD** targeting top-tier ML venues (ICLR / ICML / NeurIPS).

## Quickstart for RTX 3060 GPU Execution Agent
Clone this repository on the RTX 3060 machine and follow [`RTX3060_AGENT_HANDOFF.md`](RTX3060_AGENT_HANDOFF.md) Steps 0–6:
```bash
git clone https://github.com/kimbolt1109/adflow-kd-research.git
cd adflow-kd-research
```
Copy-paste prompt for the RTX 3060 agent:
> `Read RTX3060_AGENT_HANDOFF.md and execute EVERY step from Step 0 through Step 6 without stopping until GITHUB_PUSH_VERIFIED_COMPLETE is printed and all verified results (M06-M17) are committed and pushed to GitHub.`

## Current Verified Status
- `M00`–`M05` **PASSED** (Blueprint, 20 web-verified BibTeX citations, DP Adjoint-Work knots, Lemma 1 margin adjoints, Gate 0 trained 32-layer ODE verification, Pre-Activation ResNet/WRN architectures, all KD losses, 11/11 unit tests, 0 `ruff` errors).
- `M06`–`M17` Ready for RTX 3060 execution via `scripts/run_all_gpu_pipeline.py` + `scripts/commit_and_push_results.py`.
- `M18`–`M23` Complete LaTeX manuscript, Appendix, Tectonic PDF build, and Adversarial Reviewer-2 audit & rebuttal (run after pulling RTX 3060 results).

## Key Files
- [`RTX3060_AGENT_HANDOFF.md`](RTX3060_AGENT_HANDOFF.md) — Complete end-to-end GPU execution + GitHub push playbook for the RTX 3060 agent.
- [`RUNBOOK.md`](RUNBOOK.md) — Exact 24-milestone (`M00`–`M23`) specification.
- [`FAILURE_MODES.md`](FAILURE_MODES.md) — 22 calculated failure modes with mechanical guardrails and recovery ladders.
- [`PROGRESS.json`](PROGRESS.json) & [`scripts/verify_milestone.py`](scripts/verify_milestone.py) — Machine-checked anti-stall milestone state machine.
- [`docs/01_literature_and_gap.md`](docs/01_literature_and_gap.md), [`docs/02_theory_and_formulation.md`](docs/02_theory_and_formulation.md), [`docs/03_experiment_plan.md`](docs/03_experiment_plan.md) — Literature gap, full proofs, and experiment matrix.
- [`paper/references.bib`](paper/references.bib) — 20 primary-source verified BibTeX entries.
