# RTX 3060 Autonomous Execution & GitHub Sync Instructions (`ADFlow-KD`)

> **HOW TO LAUNCH ON THE RTX 3060 COMPUTER (COPY-PASTE PROMPT):**
> Open your coding agent on the RTX 3060 computer and paste:
> ```text
> Clone https://github.com/kimbolt1109/adflow-kd-research.git, read RTX3060_AGENT_HANDOFF.md, and execute EVERY step from Step 0 through Step 6 without stopping until GITHUB_PUSH_VERIFIED_COMPLETE is printed and all verified results (M06-M17) are committed and pushed to GitHub.
> ```
> When the agent finishes (~3.5–4.5 hours on an RTX 3060), just come back to the primary laptop and tell the lead agent: *"RTX 3060 finished and pushed to GitHub — pull and finish M18–M23."*

---

## AGENT EXECUTION CONTRACT (NON-NEGOTIABLE)

You are executing the **GPU Experimental Suite (`M06`–`M17`)** for the publication-grade research project **ADFlow-KD (Track B: Depth-Flow Adjoint Layer Compression)** on an **NVIDIA RTX 3060 GPU**, then committing and pushing all verified logs, tables, and figures back to GitHub.

**HARD RULES:**
1. **DO NOT STOP EARLY.** You are strictly forbidden from pausing, asking "should I continue?", or ending your turn until Step 5 prints **`GITHUB_PUSH_VERIFIED_COMPLETE`** (or, if GitHub auth is missing on this machine, `RETURN_BUNDLE_VERIFIED_READY` after running the zip fallback).
2. **ZERO FABRICATED DATA.** Every single number MUST come from real GPU runs logged to `results/**/*.json`. Never edit, invent, or smooth numbers.
3. **NEVER WEAKEN TESTS OR THRESHOLDS.** Do not edit `scripts/verify_milestone.py` assertions or skip seeds.
4. **STRICT HARDWARE & PRECISION RULES:**
   - Use ONLY the project's isolated `.venv` Python 3.12 with CUDA PyTorch (`torch.float32`, **NEVER** `bfloat16`, **NEVER** `nn.ReLU(inplace=True)`).
   - Every training script is **idempotent** — if a run crashes or restarts, simply re-run the script and completed JSONs (`"status": "complete"`) are skipped automatically.
   - If you hit any bug or Gate 1 trade-off, log each engineering cycle honestly in `results/engineering_log.jsonl` (max 3 cycles).
5. **WHAT IS ALREADY DONE IN THIS REPO (DO NOT RE-RUN UNLESS FAILED):**
   - `M00` (Blueprint + 20 verified BibTeX citations), `M02` (DP Adjoint-Work knots & Lemma 1 margin adjoints), `M03` (Gate 0 synthetic toy — `results/toy_gate0.json`), `M04` (Pre-Act ResNet/WRN), and `M05` (All KD losses & frozen `TeacherAdjointExtractor`) are ALREADY implemented, lint-clean, and verified.
6. **OS COMMAND SYNTAX:**
   - **On Windows PowerShell 5.1:** NEVER use `&&` (use `;` or separate lines). Use `.venv\Scripts\python.exe`.
   - **On Linux / WSL2 bash:** Use `.venv/bin/python`.

---

## STEP 0 — Clone Repository & Check Hardware

If not already cloned:
```bash
git clone https://github.com/kimbolt1109/adflow-kd-research.git
cd adflow-kd-research
```
*(If already inside the repo directory, run `git pull origin main` first.)*

Verify the RTX 3060 is visible and idle:
```bash
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,power.draw --format=csv
```

Verify git push access early (so you don't discover missing auth 4 hours later):
```bash
git remote -v
```

---

## STEP 1 — Create Isolated Python 3.12 CUDA Environment (`M01`)

Check if `uv` is installed (`uv --version`). If missing:
- **Windows PowerShell:** `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
- **Linux bash:** `curl -LsSf https://astral.sh/uv/install.sh | sh`

Create `.venv` with Python 3.12 and install CUDA PyTorch + project package:

**On Windows (PowerShell — separate lines, NO `&&`):**
```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
.venv\Scripts\python.exe scripts/verify_milestone.py --check M01
```

**On Linux (bash):**
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python scripts/verify_milestone.py --check M01
```

- **Fallback if `cu124` wheel fails:** retry with `--index-url https://download.pytorch.org/whl/cu121`, then `cu118`.
- **Fallback if `uv` cannot fetch Python 3.12:** use any local Python 3.11 or 3.12 (`python3.12 -m venv .venv`).
- **Pass Gate:** `verify_milestone.py --check M01` MUST print `[PASS] M01:` showing CUDA PyTorch on the RTX 3060.

---

## STEP 2 — Verify Pre-Bundled Milestones (`M00`, `M02`, `M03`, `M04`, `M05`)

Let `<PY>` be `.venv\Scripts\python.exe` (Windows) or `.venv/bin/python` (Linux):

```text
<PY> scripts/verify_milestone.py --check M00
<PY> scripts/verify_milestone.py --check M02
<PY> scripts/verify_milestone.py --check M03
<PY> scripts/verify_milestone.py --check M04
<PY> scripts/verify_milestone.py --check M05
```

All 5 MUST print `[PASS]` (<15 seconds total).

---

## STEP 3 — Execute Full GPU Experiment Pipeline (`M06` → `M17`)

Run the idempotent master pipeline orchestrator (with `-u` for unbuffered live progress):

```text
<PY> -u scripts/run_all_gpu_pipeline.py
```

### Exact Stages Executed Automatically (Expected Total RTX 3060 Time: ~3.5–4.5 Hours)
| Stage | Script | Scope | Est. RTX 3060 Time | Pass Gate |
| :--- | :--- | :--- | :---: | :--- |
| **M06** | `verify_milestone.py --check M06` | Downloads CIFAR-100 (fast GCS mirror, ~6s) + 1-epoch CUDA smoke test for all 6 methods + idempotent skip | ~1.5 min | `pytest tests/` exits 0 |
| **M07** | `scripts/profile_overhead.py` | Benchmarks `ms/step`, peak VRAM, 50-step leak test (`<5 MB`), GPU inference latency (`RN110/44/32/20`, `WRN52-2/22-2`), computes `parity_epochs` | ~2 min | `leak_passed=True`, `peak_vram<3200 MB`, `adflow/kd_fwd <= 2.2x` |
| **M08** | `scripts/run_teachers.py` | Pretrains `PreAct-ResNet-110` (200 ep) & `PreAct-WRN-52-2` (200 ep) + calibrates DP Adjoint-Work knots for `pair1, pair1b, pair1c, pair2` | ~20 min | `RN110 >= 71.0%`, `WRN52-2 >= 74.0%`, knots JSONs saved |
| **M09** | `scripts/run_main_eq_steps.py` | Pair 1 (`RN110 -> RN32`), 6 methods × 3 seeds = **18 runs** (120 ep) | ~40 min | 18/18 JSONs `complete` |
| **M10** | `scripts/run_main_wall_parity.py` | Pair 1 Wall-Clock Parity: 5 baselines × 3 seeds = **15 runs** (fresh cosine LR matched to exact `ADFlow-KD` GPU time) | ~35 min | 15/15 JSONs within `±8%` of target GPU time |
| **M11** | `scripts/run_data_efficiency.py` | Pair 1 fractions `{5%, 10%, 25%, 50%}` × 4 core methods × 3 seeds = **48 fast runs** | ~30 min | 48/48 JSONs `complete` |
| **M12** | `scripts/run_compression_sweep.py` | `RN110 -> RN20` (6×) & `RN110 -> RN44` (2.6×) × 4 core methods × 3 seeds = **24 runs** | ~35 min | 24/24 JSONs `complete` |
| **M13** | `scripts/run_secondary_wrn.py` | Pair 2 (`WRN52-2 -> WRN22-2`) × 5 methods × 3 seeds = **15 runs** | ~35 min | 15/15 JSONs `complete` |
| **M14** | `scripts/run_ablations.py` | Component removal (`+knots`, `+weights`, `+flow`, `inverse_knots`, 3 seeds) + `lambda_flow`, `gamma_dir`, `adjoint_mode` (`online_kl`, `ce_vanishing`, 2 seeds) = **30 runs** | ~45 min | 30/30 JSONs `complete` |
| **M15** | `scripts/run_ood_and_gate1.py` | Stages CIFAR-100-C (Zenodo if `>=2.5 MB/s`, else deterministic local Hendrycks seed `2026`), evaluates all checkpoints (15 corruptions × 5 severities), paired t-tests & Gate 1 summary | ~8 min | `results/gate1_summary.json` & `results/ood_cifar100c/summary.json` |
| **M16** | `scripts/generate_tables.py` | Auto-generates `paper/generated/macros.tex` and 4 LaTeX tables from `results/` | ~2 sec | 5 `.tex` files clean, zero `NaN` |
| **M17** | `scripts/generate_figures.py` | Auto-generates `figures/fig1..fig4.pdf` and `.png` from `results/` | ~5 sec | 4 PDFs + 4 PNGs (`>10 KB` each) |

### Recovery Protocol If Any Stage Fails
1. **Crash / Restart:** Simply re-run `<PY> -u scripts/run_all_gpu_pipeline.py` — every finished JSON is skipped automatically!
2. **`M07` overhead >2.2×:** Ensure GPU is idle (`nvidia-smi`), verify teacher params have `requires_grad=False`, log diagnosis to `results/engineering_log.jsonl`.
3. **`M10` wall-clock deviation >8%:** If a baseline finished early (under `-8%`), re-run that single run with `--force` and `epochs = int(epochs * 1.15)` keeping the exact same `--wall-budget-sec`.
4. **Honest Gate 1 Handling:** If `M15` shows a trade-off (`PASS_HONEST_TRADEOFF`), DO NOT fabricate or cherry-pick seeds! Log any validation-only diagnostic cycle to `results/engineering_log.jsonl` and report results truthfully.

---

## STEP 4 — Sanity Check Tests & Lint

After `run_all_gpu_pipeline.py` prints `ALL_RTX3060_MILESTONES_M06_TO_M17_COMPLETE`, run:

```text
<PY> -m pytest tests/unit/
<PY> -m ruff check src scripts tests
<PY> scripts/verify_milestone.py --status
```

Verify `M00` through `M17` are ALL `[PASSED ]`.

---

## STEP 5 — Verify, Commit & Push All Results to GitHub

Run the automated verifier + GitHub pusher:

```text
<PY> scripts/commit_and_push_results.py
```

This script automatically:
1. Live-verifies EVERY milestone `M00`–`M17` (blocks commit/push if anything failed or is missing).
2. Writes `results/RTX3060_RETURN_SUMMARY.md` (headline metrics table) and `results/RETURN_MANIFEST.json` (SHA-256 checksums for every file).
3. Stages ONLY verified lightweight artifacts (`results/`, `figures/`, `paper/generated/`, `PROGRESS.json` — `.gitignore` automatically excludes `data/`, `checkpoints/`, `.venv/`, and `*.pt` so nothing exceeds GitHub's file-size limit!).
4. Commits with the real headline metrics, rebases cleanly, pushes to `origin main`, and prints **`GITHUB_PUSH_VERIFIED_COMPLETE`**.

*(Backup fallback ONLY if GitHub push fails due to missing git auth on the RTX 3060 machine: run `<PY> scripts/pack_results_for_return.py` to produce `adflow_kd_rtx3060_results_bundle.zip` and report the exact git auth error + zip path to the user.)*

---

## STEP 6 — Final Report to User

ONLY after `GITHUB_PUSH_VERIFIED_COMPLETE` is printed, give the user a concise report containing:
1. Measured GPU name, VRAM, and total GPU runtime.
2. Exact summary table from `results/RTX3060_RETURN_SUMMARY.md`.
3. The pushed GitHub commit SHA and branch (`main`).
4. Note that the lead agent on the main laptop can now `git pull origin main` and finish `M18`–`M23` (complete LaTeX manuscript, Appendix, Tectonic PDF compilation, and Adversarial Reviewer-2 audit & rebuttal).
