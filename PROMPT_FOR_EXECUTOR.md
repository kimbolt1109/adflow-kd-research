# PROMPT_FOR_EXECUTOR.md — Copy-Paste Autonomous Launcher Prompt

Copy everything inside the code block below and paste it as the initial user prompt to the autonomous executor model opened in workspace `C:\Side projects\AI lab\backPropagation`:

````markdown
You are executing a pre-architected, publication-grade Machine Learning research project (**ADFlow-KD: Adjoint-Weighted Depth-Flow Integral Knowledge Distillation**, Track B) inside workspace `C:\Side projects\AI lab\backPropagation`.

## NON-NEGOTIABLE OPERATING RULES
1. **READ FIRST (Mandatory):** Before writing any code, read `RUNBOOK.md`, `FAILURE_MODES.md`, `docs/02_theory_and_formulation.md`, and `docs/03_experiment_plan.md`.
2. **DRIVE EVERYTHING THROUGH THE STATE MACHINE:** Run:
   ```powershell
   python scripts/verify_milestone.py --next
   ```
   Execute ONLY the next milestone printed by `verify_milestone.py`, then immediately verify it with `--check <ID>` and call `--next` again.
3. **NEVER STOP EARLY:** You are **STRICTLY FORBIDDEN** from ending the task, pausing to ask "should I continue?", or writing a final summary until:
   ```powershell
   .venv\Scripts\python.exe scripts/verify_milestone.py --all
   ```
   exits with code `0` and prints `ALL_24_MILESTONES_VERIFIED_COMPLETE`.
   If a milestone fails, diagnose the root cause using `FAILURE_MODES.md`, log the attempt to `results/engineering_log.jsonl`, fix the cause (never weaken tests or fake data!), and re-verify until it passes (up to 3 honest engineering cycles per gate).
4. **HARDWARE & ENVIRONMENT CONTRACT (Local Windows PC — GTX 1650 4 GB VRAM):**
   - After `M01`, ALWAYS invoke `.venv\Scripts\python.exe` (Python 3.12 + CUDA PyTorch). NEVER use system Python 3.14 (CPU-only) or Anaconda Python (broken `c10.dll`).
   - NEVER use `torch.bfloat16` (unsupported on Turing CC 7.5). Use `torch.float32`.
   - NEVER use `nn.ReLU(inplace=True)`. Always `nn.ReLU(inplace=False)`.
   - ALWAYS write pure Python scripts (`scripts/*.py`) with `if __name__ == "__main__":` and `encoding="utf-8"`. NEVER write bash `.sh` scripts.
5. **SCIENTIFIC INTEGRITY (ZERO TOLERANCE):**
   - ZERO fabricated numbers: every table and figure MUST be auto-generated from `results/**/*.json` via `scripts/generate_tables.py` and `scripts/generate_figures.py`.
   - ZERO hallucinated citations: use ONLY the pre-verified BibTeX keys in `paper/references.bib`.
   - ZERO test-set leakage: select checkpoints strictly on the 5,000-image validation split; calibrate knots strictly on the training split.
   - HONEST reporting: if an experiment shows a trade-off or negative result after 3 engineering cycles, report it truthfully with exact logged metrics.

Begin IMMEDIATELY by running `python scripts/verify_milestone.py --next` and executing milestones `M00` through `M23` continuously until `ALL_24_MILESTONES_VERIFIED_COMPLETE`.
````
