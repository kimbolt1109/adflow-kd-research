# RTX 3060 Autonomous Execution & Return-Packaging Instructions (`ADFlow-KD`)

> **HOW TO USE THIS FILE (FOR THE USER):**
> 1. Copy **`adflow_kd_to_rtx3060.zip`** (and this file **`RTX3060_AGENT_HANDOFF.md`**) to your **RTX 3060** computer.
> 2. Unzip `adflow_kd_to_rtx3060.zip` into a clean working folder (e.g., `C:\adflow_kd_rtx3060` on Windows or `~/adflow_kd_rtx3060` on Linux).
> 3. Open your coding agent inside the extracted `adflow_kd_rtx3060` directory and give it this exact prompt:
>    > *"Read `RTX3060_AGENT_HANDOFF.md` and execute EVERY step from Step 0 through Step 6 without stopping until `RETURN_BUNDLE_VERIFIED_READY` is printed and `adflow_kd_rtx3060_results_bundle.zip` is created."*
> 4. When the agent finishes (~3.5–4.5 hours on an RTX 3060), copy the **ONE single output file** **`adflow_kd_rtx3060_results_bundle.zip`** back to `C:\Side projects\AI lab\backPropagation\` on your main laptop and tell me it's back!

---

## AGENT EXECUTION CONTRACT (NON-NEGOTIABLE)

You are executing the **GPU Experimental Suite (`M06`–`M17`)** for the publication-grade research project **ADFlow-KD (Track B: Depth-Flow Adjoint Layer Compression)** on an **NVIDIA RTX 3060 GPU**.

**HARD RULES:**
1. **DO NOT STOP EARLY.** You are strictly forbidden from pausing, asking "should I continue?", or ending your turn until Step 6 prints **`RETURN_BUNDLE_VERIFIED_READY`** and **`adflow_kd_rtx3060_results_bundle.zip`** exists on disk.
2. **ZERO FABRICATED DATA.** Every single number MUST come from real GPU runs logged to `results/**/*.json`. Never edit, invent, or smooth numbers.
3. **NEVER WEAKEN TESTS OR THRESHOLDS.** Do not edit `scripts/verify_milestone.py` assertions or skip seeds.
4. **STRICT HARDWARE & PRECISION RULES:**
   - Use ONLY the project's isolated `.venv` Python 3.12 with CUDA PyTorch (`torch.float32`, **NEVER** `bfloat16`, **NEVER** `nn.ReLU(inplace=True)`).
   - Every training script is **idempotent** — if a run crashes or restarts, simply re-run the script and completed JSONs (`"status": "complete"`) are skipped automatically.
   - If you hit any bug or Gate 1 trade-off, log each engineering cycle honestly in `results/engineering_log.jsonl` (max 3 cycles).
5. **WHAT IS ALREADY DONE (DO NOT RE-RUN UNLESS FAILED):**
   - `M00` (Blueprint + verified bibliography), `M02` (DP knots & margin adjoints), `M03` (Gate 0 synthetic toy — `results/toy_gate0.json`), `M04` (Pre-Act ResNet/WRN), and `M05` (All losses & frozen `TeacherAdjointExtractor`) are ALREADY implemented, lint-clean, and verified.
6. **OS COMMAND SYNTAX:**
   - **On Windows PowerShell 5.1:** NEVER use `&&` (use `;` or separate lines). Use `.venv\Scripts\python.exe`.
   - **On Linux / WSL2 bash:** Use `.venv/bin/python`.

---

## STEP 0 — Hardware & Pre-Flight Check

Verify the RTX 3060 is visible, idle, and has full free VRAM:

```powershell
# Windows PowerShell or Linux bash:
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,power.draw --format=csv
```

Verify you are inside the extracted `adflow_kd_rtx3060` directory containing `pyproject.toml`, `PROGRESS.json`, `src/`, and `scripts/`.

---

## STEP 1 — Create Isolated Python 3.12 CUDA Environment (`M01`)

Check if `uv` is installed (`uv --version`). If `uv` is missing:
- **Windows:** `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
- **Linux:** `curl -LsSf https://astral.sh/uv/install.sh | sh`

Create `.venv` with Python 3.12 and install CUDA PyTorch + project package:

**On Windows (PowerShell — run line by line, NO `&&`):**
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
- **Fallback if `uv` cannot fetch Python 3.12:** use any installed Python 3.11 or 3.12 (`python3.12 -m venv .venv`).
- **Pass Gate:** `verify_milestone.py --check M01` MUST print `[PASS] M01:` showing `torch=...cu... gpu=NVIDIA GeForce RTX 3060`.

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

All 5 MUST print `[PASS]`. (This takes <15 seconds and runs all 11 unit tests + checks `results/toy_gate0.json`.)

---

## STEP 3 — Execute Full GPU Experiment Pipeline (`M06` → `M15`) + Tables & Figures (`M16` → `M17`)

Run the idempotent master pipeline orchestrator (with `-u` for unbuffered live logs):

```text
<PY> -u scripts/run_all_gpu_pipeline.py
```

### Exact Stages Executed Automatically (Expected Total RTX 3060 Time: ~3.5–4.5 Hours)
| Stage | Script | Scope | Est. RTX 3060 Time | Pass Gate |
| :--- | :--- | :--- | :---: | :--- |
| **M06** | `verify_milestone.py --check M06` | Downloads CIFAR-100 (fast GCS mirror, 6s) + runs 1-epoch CUDA smoke test for all 6 methods + idempotent skip check | ~1.5 min | `pytest tests/` exits 0 |
| **M07** | `scripts/profile_overhead.py` | Benchmarks `ms/step`, peak VRAM, 50-step leak test (`<5 MB`), GPU inference latency (`RN110/44/32/20`, `WRN52-2/22-2`), computes exact `parity_epochs` | ~2 min | `leak_passed=True`, `peak_vram<3200 MB`, `adflow/kd_fwd <= 2.2x` |
| **M08** | `scripts/run_teachers.py` | Pretrains `PreAct-ResNet-110` (200 ep) & `PreAct-WRN-52-2` (200 ep) + calibrates DP Adjoint-Work knots for `pair1, pair1b, pair1c, pair2` | ~20 min | `RN110 >= 71.0%`, `WRN52-2 >= 74.0%`, knots JSONs saved |
| **M09** | `scripts/run_main_eq_steps.py` | Pair 1 (`RN110 -> RN32`), 6 methods × 3 seeds = **18 runs** (120 ep) | ~40 min | 18/18 JSONs `complete` |
| **M10** | `scripts/run_main_wall_parity.py` | Pair 1 Wall-Clock Parity: 5 baselines × 3 seeds = **15 runs** (fresh cosine LR matched to exact `ADFlow-KD` GPU time) | ~35 min | 15/15 JSONs within `±8%` of target GPU time |
| **M11** | `scripts/run_data_efficiency.py` | Pair 1 fractions `{5%, 10%, 25%, 50%}` × 4 core methods × 3 seeds = **48 fast runs** | ~30 min | 48/48 JSONs `complete` |
| **M12** | `scripts/run_compression_sweep.py` | `RN110 -> RN20` (6×) & `RN110 -> RN44` (2.6×) × 4 core methods × 3 seeds = **24 runs** | ~35 min | 24/24 JSONs `complete` |
| **M13** | `scripts/run_secondary_wrn.py` | Pair 2 (`WRN52-2 -> WRN22-2`) × 5 methods × 3 seeds = **15 runs** | ~35 min | 15/15 JSONs `complete` |
| **M14** | `scripts/run_ablations.py` | Component removal (`+knots`, `+weights`, `+flow`, `inverse_knots`, 3 seeds) + `lambda_flow`, `gamma_dir`, `adjoint_mode` (`online_kl`, `ce_vanishing`, 2 seeds) = **30 runs** | ~45 min | 30/30 JSONs `complete` |
| **M15** | `scripts/run_ood_and_gate1.py` | Stages CIFAR-100-C (Zenodo if `>=2.5 MB/s`, else deterministic local Hendrycks seed `2026`), evaluates all checkpoints (15 corruptions × 5 severities), runs paired t-tests & Gate 1 summary | ~8 min | `results/gate1_summary.json` & `results/ood_cifar100c/summary.json` |
| **M16** | `scripts/generate_tables.py` | Auto-generates `paper/generated/macros.tex` and 4 LaTeX tables from `results/` | ~2 sec | 5 `.tex` files clean, zero `NaN` |
| **M17** | `scripts/generate_figures.py` | Auto-generates `figures/fig1..fig4.pdf` and `.png` from `results/` | ~5 sec | 4 PDFs + 4 PNGs (`>10 KB` each) |

### Recovery Protocol If Any Stage Fails
1. **If a stage crashes mid-way (e.g., transient error or timeout):** Simply re-run `<PY> -u scripts/run_all_gpu_pipeline.py` — every completed run JSON is skipped automatically!
2. **If `M07` reports `adflow/kd_fwd > 2.2x`:** Verify no other process is contending for the GPU (`nvidia-smi`), and confirm all teacher params have `requires_grad=False`. Log diagnosis to `results/engineering_log.jsonl`.
3. **If `M10` reports wall-clock deviation `> 8%` on a baseline:** Check `results/main_wall_parity/<method>_s<seed>.json`. If `est_epochs` finished slightly too early (under `-8%`), re-run that specific run with `--force` and `epochs = int(epochs * 1.15)` while keeping the exact same `--wall-budget-sec` (the hard GPU timer stops it right at `target_wall_sec`!).
4. **If `M15` reports `PASS_HONEST_TRADEOFF` (e.g., `ADFlow-KD` beats baselines at equal steps or OOD/low-data, or shows a nuanced trade-off at equal wall-clock):** DO NOT fabricate, cherry-pick seeds, or hide results! Keep all honest results intact; optionally run up to 1–2 validation-only diagnostic ablations logged to `results/engineering_log.jsonl`, then proceed to `M16`, `M17`, and Step 5!

---

## STEP 4 — Sanity Audit of All Logs, Tests & Code Hygiene

After `run_all_gpu_pipeline.py` prints `ALL_RTX3060_MILESTONES_M06_TO_M17_COMPLETE`, run:

```text
<PY> -m pytest tests/unit/
<PY> -m ruff check src scripts tests
<PY> scripts/verify_milestone.py --status
```

Confirm `M00` through `M17` are ALL `[PASSED ]` (18/24 passed; `M18`–`M23` LaTeX manuscript, PDF compile, and Reviewer-2 audit will be executed back on the primary laptop).

---

## STEP 5 — Pack Everything Into ONE Single Verified Return File

Run the return packager:

```text
<PY> scripts/pack_results_for_return.py
```

This script automatically:
1. Live-verifies EVERY milestone `M00`–`M17` (blocks packing if anything is missing or invalid).
2. Computes SHA-256 checksums for every file into `RETURN_MANIFEST.json`.
3. Writes `RETURN_SUMMARY.md` with the exact headline accuracy, wall-clock parity, OOD mCA, VRAM, and latency results.
4. Packages ALL `results/**/*.json`, `results/engineering_log.jsonl`, `figures/*.pdf`, `figures/*.png`, `paper/generated/*.tex`, `PROGRESS.json`, `data/cifar100c/meta.json`, and the 2 teacher checkpoints (`teacher_preact_resnet110.pt`, `teacher_preact_wrn52_2.pt`) into ONE single zip file:

```text
adflow_kd_rtx3060_results_bundle.zip
```

5. Runs `zipfile.testzip()` integrity verification and prints:
   - Exact file path, size (MB), and SHA-256 hash
   - **`RETURN_BUNDLE_VERIFIED_READY`**

*(Note: Do NOT use `--allow-partial` unless a genuine unresolvable hardware error occurred after 3 logged engineering cycles.)*

---

## STEP 6 — Final Handoff Message to User

ONLY after `RETURN_BUNDLE_VERIFIED_READY` has been printed, output a concise final report to the user showing:
1. Measured GPU hardware (`nvidia-smi` name & VRAM) and total wall-clock runtime.
2. Summary table from `RETURN_SUMMARY.md` (exact numbers from `results/gate1_summary.json`).
3. Exact path, file size, and SHA-256 of **`adflow_kd_rtx3060_results_bundle.zip`**.
4. Reminder for the user: *"Copy `adflow_kd_rtx3060_results_bundle.zip` into `C:\Side projects\AI lab\backPropagation\` on your primary laptop so the lead agent can run `unpack_return_bundle.py` and complete `M18`–`M23` (LaTeX paper, Tectonic PDF compilation, and Adversarial Reviewer-2 review)."*
