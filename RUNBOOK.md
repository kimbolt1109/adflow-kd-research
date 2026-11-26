# RUNBOOK.md — 24-Milestone Autonomous Execution Playbook (ADFlow-KD)

**Strict Rule:** Execute milestones **`M00` → `M23`** strictly in order. Do **NOT** skip milestones, do **NOT** weaken any pass criterion, and do **NOT** stop until `.venv\Scripts\python.exe scripts/verify_milestone.py --all` exits `0` and prints `ALL_24_MILESTONES_VERIFIED_COMPLETE`.

After finishing every single milestone, immediately run:
```powershell
.venv\Scripts\python.exe scripts/verify_milestone.py --check <MILESTONE_ID>
.venv\Scripts\python.exe scripts/verify_milestone.py --next
```
*(Use system `python` ONLY during `M01` before `.venv` exists.)*

---

## Global Engineering Contracts (Apply to ALL Code Files)
- **Python Interpreter:** `.venv\Scripts\python.exe` (Python 3.12 + CUDA PyTorch). NEVER system Python 3.14 or Anaconda base Python.
- **Precision:** `torch.float32` everywhere. NEVER use `torch.bfloat16` (unsupported on GTX 1650 CC 7.5).
- **ReLU Rule:** ALWAYS `nn.ReLU(inplace=False)`. NEVER `inplace=True`.
- **Windows Safety:** ALWAYS wrap script entrypoints in `if __name__ == "__main__":`. ALWAYS pass `encoding="utf-8"` to file I/O. NEVER write `.sh` bash scripts; write pure Python `scripts/*.py`.
- **Idempotency:** Every experiment runner MUST skip if `results/<group>/<exp_id>.json` already exists with `"status": "complete"` (unless `--force` is passed).
- **Failure Logging:** If any gate fails or a bug requires iteration, append a JSON line to `results/engineering_log.jsonl` (`{"milestone": ..., "cycle": 1..3, "diagnosis": ..., "fix": ..., "outcome": ...}`). Max 3 honest engineering cycles per gate.

---

## PHASE 0 — Pre-Flight & Environment Setup

### `M00`: Blueprint & Git Initialization *(Pre-Seeded)*
- **Files already present:** `CLAUDE.md`, `README.md`, `pyproject.toml`, `.gitignore`, `.env.example`, `docs/01_literature_and_gap.md`, `docs/02_theory_and_formulation.md`, `docs/03_experiment_plan.md`, `paper/references.bib`, `FAILURE_MODES.md`, `RUNBOOK.md`, `PROMPT_FOR_EXECUTOR.md`, `PROGRESS.json`, `scripts/verify_milestone.py`.
- **Action:** Verify `M00` passes (`python scripts/verify_milestone.py --check M00`). If not a git repo yet, run `git init -b main` and commit initial blueprint (never `git push`).

### `M01`: Isolated Python 3.12 + CUDA PyTorch Environment Setup
- **Goal:** Create `.venv` avoiding CPU-only Python 3.14 and broken Anaconda `c10.dll`.
- **Commands:**
  ```powershell
  uv venv .venv --python 3.12
  uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
  uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
  ```
  - **Fallback Ladder if `cu124` wheel fails:** Try `--index-url https://download.pytorch.org/whl/cu121`, then `cu118`.
- **Smoke Check Command:**
  ```powershell
  .venv\Scripts\python.exe -c "import torch, torchvision, scipy, matplotlib, pandas, pytest; assert torch.cuda.is_available(), 'CUDA unavailable'; print('OK:', torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory // (1024**2), 'MB')"
  ```
- **Pass Criterion (`verify_milestone.py --check M01`):** `.venv\Scripts\python.exe` exists, `torch.cuda.is_available() == True`, `pytest`/`ruff`/`matplotlib`/`scipy` import cleanly.

---

## PHASE 1 & 2 — GATE 0: Synthetic Toy Verification (Fast Sanity Check)

### `M02`: Core Mathematical Primitives (`src/methods/knots.py`, `src/methods/adjoints.py`) + Unit Tests
- **Create `src/__init__.py`, `src/methods/__init__.py`, `src/models/__init__.py`, `src/data/__init__.py` (all empty per `CLAUDE.md`).**
- **Create `src/methods/knots.py`:**
  - `solve_optimal_knots(actions: list[float] | np.ndarray, num_intervals: int) -> list[int]`
    - Exact 1D DP minimizing $\sum_{k=1}^{K} \left(\sum_{j=l_{k-1}+1}^{l_k} a_j\right)^2$ over strictly increasing integer breakpoints $0 = l_0 < l_1 < \dots < l_K = N$.
    - Validate: `len(actions) == N >= K >= 1`, all `a_j > 0` (clamp tiny values with `max(a, 1e-12)`), assert `knots[0] == 0`, `knots[-1] == N`, `len(knots) == K + 1`, strictly increasing.
  - `uniform_knots(num_blocks: int, num_intervals: int) -> list[int]`
    - Strictly increasing rounded uniform knots `[0, ..., N]` (guaranteed distinct via `round(k * N / K)` with monotonicity guard).
  - `inverse_action_knots(actions: list[float] | np.ndarray, num_intervals: int) -> list[int]`
    - Adversarial control for Ablations: places FEWER knots where action is high (by solving DP on `1.0 / (actions + 1e-8)`).
  - `compute_compression_efficiency_eta(actions: list[float] | np.ndarray, adaptive_knots: list[int], unif_knots: list[int]) -> float`
    - Exact discrete Theorem 2 ratio $\eta = J(\text{adaptive}) / J(\text{uniform}) \le 1.0$.
- **Create `src/methods/adjoints.py`:**
  - `decision_margin_functional(logits: torch.Tensor, tau_m: float = 1.0) -> torch.Tensor`
    - Implements Lemma 1 Eq. (4): for each sample $b$, $\hat{y}_b = \arg\max_c z_{b,c}$, mask $z_{b, \hat{y}_b}$ to $-\infty$ via `scatter` on a clone (never in-place on `logits`!), compute `z_top - tau_m * torch.logsumexp(z_masked / tau_m, dim=-1)`. Returns shape `(B,)`.
  - `extract_stage_adjoints(psi: torch.Tensor, stage_trajectories: list[list[torch.Tensor]]) -> list[list[torch.Tensor]]`
    - Flattens `stage_trajectories` (`h_{s,0} .. h_{s,N_s}`), calls ONE single `torch.autograd.grad(psi.sum(), flat_tensors, retain_graph=False, create_graph=False)`, un-flattens and `.detach()`-es every adjoint tensor.
- **Create `tests/unit/test_knots_and_adjoints.py`:**
  - `test_dp_knots_strictly_better_than_uniform_on_nonuniform_action` (verifies Theorem 2 $\eta < 1.0$, strictly increasing, exact DP optimality against brute force for $N=10, K=3$).
  - `test_dp_knots_equal_uniform_on_constant_action` ($\eta == 1.0$).
  - `test_margin_adjoint_non_vanishing_at_high_confidence` (feeds `logits = [100.0, 0.0, ..., 0.0]`, verifies Lemma 1 bounds $\sqrt{1 + 1/(C-1)} \le \|\nabla_z \Psi\|_2 \le \sqrt{2}$).
  - `test_autograd_grad_matches_finite_diff_adjoint` (builds a 5-block residual chain, perturbs $h_l$ by $\pm 10^{-4}$, verifies `extract_stage_adjoints` matches central finite differences within `1e-2` relative error!).
- **Command:** `.venv\Scripts\python.exe -m pytest tests/unit/test_knots_and_adjoints.py`
- **Pass Criterion:** All 4 tests pass (`exit 0`).

### `M03`: GATE 0 — Synthetic Toy Benchmark (`src/toy_experiment.py`)
- **Create `src/toy_experiment.py`:**
  - Builds a synthetic **Non-Uniform Stiffness Deep Residual Teacher** ($L = 32$ layers, $h_l = h_{l-1} + \frac{1}{L} F_l(h_{l-1})$) for dimensions $d \in \{1, 16, 64, 256\}$ where layers $l \in [3, 9]$ and $[22, 27]$ have $8\times$ stronger non-linear multi-frequency residual dynamics ($\sin/\cos$/MLP coupling) while middle layers $[10, 21]$ are gentle drift ($0.3\times$).
  - Compresses $L=32 \to M=6$ student layers across **3 seeds (`42, 123, 456`)** comparing:
    1. `endpoint_mse` (matches only $h(1)$)
    2. `uniform_traj` (matches uniform knots $l_k$, unweighted)
    3. `sobolev_oracle` (matches $h(1)$ + full input-output Jacobian $\nabla_x h(1)$ via `create_graph=True` double-backprop — timed at $d \in \{16, 64, 256\}$)
    4. `adflow_kd` (DP adjoint-equidistributed knots + adjoint weights + SPD directional block-integral loss, ZERO double-backprop!)
  - Runs 4 sub-experiments saved to `results/toy_gate0.json`:
    1. `vis_1d`: 1D trajectory curves, action density $\rho(l)$, uniform vs adaptive knots (for Figure 2a).
    2. `low_sample_d64`: $d=64$, train sizes $N \in \{64, 256, 1024\}$, test $N_{\text{test}}=2048$, 3 seeds — test MSE & gradient cosine similarity.
    3. `dim_scaling`: $d \in \{16, 64, 256\}$ — per-step ms & peak VRAM ratio vs `endpoint_mse` for `adflow_kd` vs `sobolev_oracle` (for Figure 2b).
    4. `robustness`: activation (`relu` vs `silu`) and injected teacher adjoint noise $\sigma \in \{0.0, 0.05, 0.2, 0.5\}$ at $d=64$, plus empirical Theorem 2 $\eta$ verification.
- **Command:** `.venv\Scripts\python.exe src/toy_experiment.py --device cuda --out results/toy_gate0.json`
- **GATE 0 EXIT CRITERIA (Checked automatically by `verify_milestone.py --check M03`):**
  - On `low_sample_d64` ($N=256$, mean over 3 seeds):
    - `adflow_kd` test MSE `< 0.85 * endpoint_mse` AND `< 0.92 * uniform_traj`
  - On `dim_scaling` ($d=256$):
    - `adflow_kd` step-time ratio vs `endpoint_mse` `<= 2.5`
    - `sobolev_oracle` step-time ratio `> 2.5 * adflow_kd` ratio (proving $O(1)$ vs double-backprop blowup!)
  - Theorem 2 check: `eta_theoretical < 0.85` on the non-uniform stiffness teacher.
- **If Gate 0 fails:** STOP and diagnose (check learning rate, knot DP indexing, $\gamma_{\text{dir}}$ scale, log to `results/engineering_log.jsonl`, refine up to 3 cycles). Do NOT proceed to `M04` until Gate 0 exits `0`!

---

## PHASE 3 — Scalable Vision Implementation, Unit Tests & Systems Profiling

### `M04`: Pre-Activation Residual Architectures (`src/models/preact_resnet.py`) + Unit Tests
- **Create `src/models/preact_resnet.py`:**
  - Implements CIFAR-native `PreActBasicBlock` (`BN -> ReLU(inplace=False) -> Conv3x3 -> BN -> ReLU(inplace=False) -> Conv3x3`, identity shortcut when `stride == 1 and in_c == out_c`, else `1×1` projection shortcut on the pre-activated input or raw input — **IMPORTANT: keep block 0 as the stage transition and blocks `1..n-1` as PURE identity-skip `out = x + residual` with ZERO shortcut conv!**).
  - Implements `PreActResNet(depth, widen_factor=1, num_classes=100)` supporting:
    - `preact_resnet110` (`n=18`, channels `[16, 32, 64]`, 54 blocks, $N_s=17$ pure identity/stage)
    - `preact_resnet44` (`n=7`, `[16, 32, 64]`, 21 blocks, $K_s=6$)
    - `preact_resnet32` (`n=5`, `[16, 32, 64]`, 15 blocks, $K_s=4$)
    - `preact_resnet20` (`n=3`, `[16, 32, 64]`, 9 blocks, $K_s=2$)
    - `preact_wrn52_2` (`n=8`, `[32, 64, 128]`, 24 blocks, $N_s=7$)
    - `preact_wrn22_2` (`n=3`, `[32, 64, 128]`, 9 blocks, $K_s=2$)
  - Required method: `forward_with_trajectory(x) -> tuple[torch.Tensor, list[list[torch.Tensor]], list[list[torch.Tensor]]]` returning:
    - `logits`: `(B, 100)`
    - `stage_states`: list of 3 stages, each `[h_{s,0}, h_{s,1}, ..., h_{s,N_s}]` (all identical shape `(B, C_s, H_s, W_s)`!)
    - `stage_deltas`: list of 3 stages, each `[F_{s,1}(h_{s,0}), ..., F_{s,N_s}(h_{s,N_s-1})]` (length $N_s$, exact block increments!)
  - Factory function `build_model(name: str, num_classes: int = 100) -> PreActResNet`.
  - Utility `count_params_m(model)` and `estimate_flops_g(model, input_shape=(1, 3, 32, 32))` (hook-based exact Conv2d/Linear MAC counter).
- **Create `tests/unit/test_models.py`:**
  - `test_all_model_variants_shapes_and_param_counts` (checks all 6 models run forward on `(4, 3, 32, 32)` and match expected `N_s` lengths and param ranges).
  - `test_exact_additive_telescope_identity` (asserts `torch.allclose(states[s][-1], states[s][0] + sum(deltas[s]), atol=1e-5)` for every stage of every model!).
  - `test_no_inplace_relu` (iterates `model.modules()`, asserts every `nn.ReLU` has `m.inplace is False`).
- **Command:** `.venv\Scripts\python.exe -m pytest tests/unit/test_models.py`

### `M05`: All Distillation Losses & Teacher Adjoint Extractor (`src/methods/losses.py`, `src/models/teacher_extractor.py`) + Unit Tests
- **Create `src/models/teacher_extractor.py`:**
  - `TeacherAdjointExtractor(teacher: PreActResNet, knots_per_stage: list[list[int]] | None = None)`
  - Enforces `teacher.eval()` and `for p in teacher.parameters(): p.requires_grad_(False)` in `__init__` and asserts `not teacher.training` before every call.
  - Method `calibrate_knots(train_loader, student_ks: list[int], max_samples: int = 2048, device="cuda") -> dict`:
    - Computes $a_{s,l} = \mathbb{E}[\|\lambda_{s,l}^T\|_2 \|\Delta h_{s,l}^T\|_2]$ over first `max_samples` training samples, runs `solve_optimal_knots`, and returns `{"actions_per_stage": ..., "adaptive_knots": ..., "uniform_knots": ..., "inverse_knots": ..., "eta_per_stage": ...}`.
  - Method `extract_batch_targets(x: torch.Tensor, need_adjoints: bool = True, adjoint_mode: str = "margin", student_logits: torch.Tensor | None = None, labels: torch.Tensor | None = None) -> TeacherTargets`:
    - When `need_adjoints=False` (for baselines `kd_fwd`, `dkd`, `fitnets_unif`, `kd_noise`): runs inside `torch.no_grad()` so baselines pay ZERO extra teacher backward cost!
    - When `need_adjoints=True` (`adflow_kd` and adjoint ablations): enables `x_in = x.detach().requires_grad_(True)`, runs `logits_T, states_T, deltas_T = teacher.forward_with_trajectory(x_in)`, selects ONLY knot states `h_{s, l_k}` to differentiate against `psi`, calls `torch.autograd.grad(psi.sum(), knot_states, retain_graph=False, create_graph=False)`, immediately detaches `logits_T`, knot states, teacher block integrals `Delta H_T = h_{s, l_k} - h_{s, l_{k-1}}`, and adjoints `lambda_T`, so the ENTIRE teacher graph is freed before returning!
    - Supports `adjoint_mode` in `{"margin", "online_kl", "ce_vanishing"}` for Ablation E8(d)!
- **Create `src/methods/losses.py`:**
  - `forward_kl_kd_loss(z_s, z_t, y, alpha=0.9, tau=4.0)` — `F.kl_div(..., reduction="batchmean") * (tau ** 2)`.
  - `dkd_loss(z_s, z_t, y, alpha_dkd=1.0, beta_dkd=8.0, tau=4.0, warmup_weight=1.0)` — exact Zhao et al. (CVPR 2022) TCKD + NCKD with numerical clamp `min=1e-7`.
  - `fitnets_uniform_loss(student_states, teacher_states_at_unif_knots)` — normalized state MSE matching Proposition 1 limiting case ($\bar{w}\equiv 1, \gamma_{\text{dir}}=0, \beta=0$).
  - `adflow_kd_loss(z_s, y, student_states, student_deltas, targets: TeacherTargets, alpha=0.9, tau=4.0, lambda_flow=1.0, beta=1.0, gamma_dir=1.0, use_weights=True, use_flow=True, use_dir=True)` — exact Eq. (12)–(14).
- **Create `tests/unit/test_losses_and_extractor.py`:**
  - `test_kl_div_matches_explicit_formula`
  - `test_dkd_finite_on_extreme_logits`
  - `test_adflow_reduces_to_fitnets_in_limiting_case` (verifies Proposition 1!)
  - `test_teacher_frozen_no_param_grads_and_bn_unchanged`
  - `test_extracted_targets_detached_zero_double_backprop`
  - `test_all_losses_finite_and_differentiable`
- **Command:** `.venv\Scripts\python.exe -m pytest tests/unit/test_losses_and_extractor.py`

### `M06`: Data Pipeline (`src/data/cifar100.py`, `src/data/cifar100c.py`) + Unified Config (`src/config.py`) + Trainer/Eval (`src/train.py`, `src/eval.py`)
- **Create `src/config.py`:** Single canonical source of truth for all hyperparameters, pairs, seeds `[42, 123, 456]`, paths, and default settings (no scattered magic numbers!).
- **Create `src/data/cifar100.py`:**
  - Downloads CIFAR-100 into `data/cifar100` via `torchvision.datasets.CIFAR100`.
  - Creates a deterministic stratified **45,000 train / 5,000 val** split (`seed=0`), plus stratified data-efficiency subsets (`5%, 10%, 25%, 50%, 100%` of the 45,000 train set — maintaining exact class balance across all 100 classes!).
  - Keeps images in RAM (153 MB) with standard CIFAR-100 augmentation (`RandomCrop(32, 4)`, `RandomHorizontalFlip()`, normalize).
- **Create `src/data/cifar100c.py`:**
  - Loads official CIFAR-100-C (`data/cifar100c/*.npy` + `labels.npy`, 15 core corruptions × 5 severities × 10,000 test images).
  - **Deterministic Fallback (F03):** If `data/cifar100c/` is absent, first attempt download from Zenodo (`https://zenodo.org/records/3555552/files/CIFAR-100-C.tar`). If download fails/times out (>60s), deterministically generate all 15 Hendrycks & Dietterich corruptions × 5 severities (`gaussian_noise, shot_noise, impulse_noise, defocus_blur, glass_blur, motion_blur, zoom_blur, snow, frost, fog, brightness, contrast, elastic_transform, pixelate, jpeg_compression`) directly from the CIFAR-100 test set using pure NumPy/SciPy/Pillow with fixed seed `2026`, save to `data/cifar100c/` with `"source": "local_deterministic_hendrycks"`, and transparently report the exact source in the paper!
- **Create `src/train.py`:**
  - CLI entrypoint supporting `--pair`, `--method`, `--seed`, `--epochs`, `--mode` (`eq_steps | wall_parity | ablation | teacher`), `--data-fraction`, `--wall-budget-sec`, `--teacher-ckpt`, `--out-json`, `--ckpt-path`, `--lambda-flow`, `--beta`, `--gamma-dir`, `--knot-mode` (`adaptive | uniform | inverse`), `--adjoint-mode` (`margin | online_kl | ce_vanishing`), `--use-weights`, `--use-flow`, `--use-dir`, `--force`.
  - **Idempotency:** If `--out-json` exists with `"status": "complete"` and not `--force`, print `SKIP_COMPLETE` and exit `0`.
  - **Strict Wall-Clock Timer:** Brackets ONLY each GPU training step with `torch.cuda.synchronize()` + `time.perf_counter()`, accumulating `cum_train_gpu_sec` (excluding validation, logging, and checkpointing!). In `wall_parity` mode, stops cleanly once `cum_train_gpu_sec >= wall_budget_sec` (or `T_max` finishes).
  - **Strict Checkpoint Selection:** Saves best model strictly by `val_acc`. After training ends, loads best-val checkpoint -> evaluates `test_loader` (`best_val_test_acc`, `test_top5_acc`, `test_ece`, `teacher_agreement_rate`) AND evaluates last-epoch checkpoint (`last_epoch_test_acc`).
  - Logs git commit, exact hardware specs, knots, theoretical $\eta$, peak VRAM (`torch.cuda.max_memory_allocated() / 1024**2`), and saves unified JSON schema atomically (write `.tmp` then `os.replace`).
- **Create `src/eval.py`:**
  - Evaluates any saved checkpoint on CIFAR-100 clean test + CIFAR-100-C OOD (15 corruptions × 5 severities) + exact GPU inference latency (`bs=1` and `bs=128`, 50 warmup + 200 timed runs with `torch.cuda.synchronize()`) and updates the run JSON atomically.
- **Smoke Integration Test (`tests/integration/test_smoke_pipeline.py`):** Runs a 1-epoch, 2% data smoke test for `kd_fwd`, `dkd`, `fitnets_unif`, `kd_noise`, `adflow_kd` on CUDA and verifies JSON schema, finite metrics, and non-zero accuracy improvement.
- **Command:** `.venv\Scripts\python.exe -m pytest tests/`

### `M07`: Systems Micro-Benchmark & Memory-Leak Profiler (`scripts/profile_overhead.py`)
- **Create `scripts/profile_overhead.py`:**
  - Benchmarks all 6 methods on Pair 1 (`PreAct-ResNet-110 -> PreAct-ResNet-32`, batch 128, FP32) and Pair 2 (`PreAct-WRN-52-2 -> PreAct-WRN-22-2`):
    - 20 warmup steps + 100 timed GPU steps (`torch.cuda.synchronize()`) -> `ms_per_step`, `img_per_sec`, `peak_vram_mb`, estimated `tflops_per_step`.
    - **50-step Memory Leak Test:** records `vram_step_10` and `vram_step_50` and asserts `vram_step_50 - vram_step_10 < 5.0 MB` and `peak_vram_mb < 3200.0 MB`!
    - **Inference Latency Benchmark:** measures `PreAct-ResNet-110`, `44`, `32`, `20` and `PreAct-WRN-52-2`, `22-2` at `bs=1` and `bs=128` (`ms/batch`, `img/sec`, `speedup_vs_teacher`, `params_m`, `flops_g`).
    - Computes and saves exact **Wall-Clock Parity Epoch Table** `E_parity[method]` for E4!
  - Writes `results/profile_overhead.json`.
- **Command:** `.venv\Scripts\python.exe scripts/profile_overhead.py`
- **Pass Criterion (`verify_milestone.py --check M07`):** `results/profile_overhead.json` exists, `all_leak_tests_passed == True`, `max_peak_vram_mb < 3200.0`, and `adflow_kd` per-step overhead ratio vs `kd_fwd` `<= 2.2` (if `> 2.2`, optimize before training!).

---

## PHASE 4 — Full Experimental Suite & Ablations (All Logged to `results/`)

> **Important Rule for `M08`–`M15`:** Every runner script under `scripts/run_*.py` loops over its experiment matrix, invokes `src/train.py` (or `src/eval.py`), skips already-completed runs automatically, prints live progress + ETA, and writes a manifest summary JSON when finished.

### `M08`: Teacher Pretraining (`scripts/run_teachers.py`)
- Train `PreAct-ResNet-110` (`200` epochs, `seed=42`, `checkpoints/teacher_preact_resnet110.pt`, `results/teachers/preact_resnet110.json`) AND `PreAct-WRN-52-2` (`200` epochs, `seed=42`, `checkpoints/teacher_preact_wrn52_2.pt`, `results/teachers/preact_wrn52_2.json`).
- **Pass Criterion:** Both checkpoints & JSONs exist; `PreAct-ResNet-110` test acc `>= 71.0%` and `PreAct-WRN-52-2` test acc `>= 74.0%`. (Also runs knot calibration and saves `results/teachers/knots_pair1.json` and `knots_pair2.json`, verifying Theorem 2 $\eta < 1.0$ on real trained ResNets!)

### `M09`: Main Benchmark — Equal Steps (`scripts/run_main_eq_steps.py`)
- Pair 1 (`PreAct-ResNet-110 -> PreAct-ResNet-32`), `120` epochs, `100%` train split (45k), **6 methods** (`student_ce, kd_fwd, fitnets_unif, kd_noise, dkd, adflow_kd`) × **3 seeds** (`42, 123, 456`) = **18 runs** -> `results/main_eq_steps/<method>_s<seed>.json`.
- **Pass Criterion:** All 18 JSONs present with `"status": "complete"` and finite accuracies.

### `M10`: Main Benchmark — Equal Wall-Clock GPU Parity (`scripts/run_main_wall_parity.py`)
- Reads `adflow_kd` mean `cum_train_gpu_sec` ($T_{\text{wall}}^*$) from `M09` and `E_parity[m]` from `results/profile_overhead.json`.
- Runs the 5 faster baselines (`student_ce, kd_fwd, fitnets_unif, kd_noise, dkd`) × **3 seeds** (`42, 123, 456`) = **15 runs** with `CosineAnnealingLR(T_max = E_parity[m])` and `--wall-budget-sec T_wall*` -> `results/main_wall_parity/<method>_s<seed>.json`.
- **Pass Criterion:** All 15 JSONs complete; wall-clock time within $\pm 8\%$ of $T_{\text{wall}}^*$.

### `M11`: Data Efficiency Curves (`scripts/run_data_efficiency.py`)
- Pair 1 (`RN110 -> RN32`), fractions `{0.05, 0.10, 0.25, 0.50}` (100% reused from `M09`) × 4 methods (`kd_fwd, fitnets_unif, dkd, adflow_kd`) × 3 seeds (`42, 123, 456`) = **48 fast runs** -> `results/data_efficiency/<method>_f<pct>_s<seed>.json`.
- **Pass Criterion:** All 48 JSONs complete.

### `M12`: Depth Compression Sweep (`scripts/run_compression_sweep.py`)
- Pair 1b (`RN110 -> RN20`, 6.0×) and Pair 1c (`RN110 -> RN44`, 2.6×) × 4 methods (`kd_fwd, fitnets_unif, dkd, adflow_kd`) × 3 seeds = **24 runs** -> `results/compression_sweep/<student>_<method>_s<seed>.json`.
- **Pass Criterion:** All 24 JSONs complete.

### `M13`: Secondary Width Architecture Pair (`scripts/run_secondary_wrn.py`)
- Pair 2 (`PreAct-WRN-52-2 -> PreAct-WRN-22-2`, channels `[32, 64, 128]`) × 5 methods (`student_ce, kd_fwd, fitnets_unif, dkd, adflow_kd`) × 3 seeds = **15 runs** -> `results/secondary_wrn/<method>_s<seed>.json`.
- **Pass Criterion:** All 15 JSONs complete.

### `M14`: Comprehensive Ablation Suite (`scripts/run_ablations.py`)
- Pair 1 (`RN110 -> RN32`, `120` epochs) covering 4 orthogonal ablation axes -> `results/ablations/`:
  1. **Component Removal (3 seeds each):**
     - `ab_unif_state` (uniform knots, unweighted state only — matches `fitnets_unif`)
     - `ab_adapt_knots` (+ DP adaptive knots)
     - `ab_adapt_weights` (+ adjoint weights $\bar{w}_{s,k}$)
     - `ab_adapt_flow` (+ block-integral matching $\beta=1$, $\gamma_{\text{dir}}=0$)
     - `ab_full` (= full `adflow_kd` with SPD directional term $\gamma_{\text{dir}}=1$, reused from `M09`)
     - `ab_inverse_knots` (adversarial control: inverted action knots — verifies knot direction matters!)
  2. **$\lambda_{\text{flow}}$ Sweep (2 seeds: `42, 123`):** `lambda_flow in {0.1, 0.5, 2.0, 5.0}` (`1.0` reused from `M09`).
  3. **$\gamma_{\text{dir}}$ Sweep (2 seeds: `42, 123`):** `gamma_dir in {0.0, 0.25, 4.0}` (`1.0` reused from `M09`).
  4. **Adjoint Target Ablation (2 seeds: `42, 123`):** `online_kl` and `ce_vanishing` (empirically demonstrating Lemma 1's vanishing-CE failure vs non-vanishing `margin`!).
- **Pass Criterion:** All required ablation JSONs complete.

### `M15`: OOD CIFAR-100-C Evaluation & GATE 1 Statistical Analysis (`scripts/run_ood_and_gate1.py`)
- Evaluates all saved checkpoints from `M08`, `M09`, `M10`, `M12`, `M13` on CIFAR-100-C (15 corruptions × 5 severities) and writes `results/ood_cifar100c/summary.json`.
- Runs statistical aggregation (`mean ± std`, paired two-sided t-test $p$-values, 95% confidence intervals, Pareto frontier dominance check across Accuracy vs Wall-Clock Time and Accuracy vs Inference Latency) and writes `results/gate1_summary.json`.
- **GATE 1 EXIT CRITERIA (Strict Scientific Integrity!):**
  - If `adflow_kd` improves over `kd_fwd` AND `fitnets_unif` on Pair 1 (equal steps OR low-data/OOD/Pareto frontier): record `"gate1_status": "PASS_POSITIVE"` and proceed to `M16`.
  - If `adflow_kd` underperforms on equal wall-clock time: DO NOT fabricate or cherry-pick! Execute up to **2 diagnostic engineering iterations** (e.g., check teacher adjoint amortization every $k=2$ steps to cut training overhead by 35%, or tune $\lambda_{\text{flow}}, \gamma_{\text{dir}}$ on the **validation** split only, logging every cycle in `results/engineering_log.jsonl`). If a trade-off remains after 2 honest cycles, document the honest Pareto finding transparently (`"gate1_status": "PASS_HONEST_TRADEOFF"`) and proceed to `M16`!

---

## PHASE 5 — Programmatic Tables, Publication Figures & Complete LaTeX Paper

### `M16`: Programmatic LaTeX Tables & Number Macros (`scripts/generate_tables.py`)
- Reads **ONLY** `results/**/*.json`. Generates:
  - `paper/generated/macros.tex` — `\newcommand` macros for EVERY headline number, gain, latency speedup, VRAM figure, $p$-value, and $\eta$ value cited in prose!
  - `paper/generated/table_main.tex` — Main benchmark (Table 1: Equal Steps + Equal Wall-Clock + Clean Acc + CIFAR-100-C mCA + Teacher Agreement, bold best, underline second-best, `mean ± std`).
  - `paper/generated/table_compression_and_wrn.tex` — Depth sweep (`RN20/32/44`, real inference latency ms & speedup) + Pair 2 (`WRN-52-2 -> WRN-22-2`).
  - `paper/generated/table_ablations.tex` — Component removal + inverse-knots control + adjoint target (`margin` vs `online_kl` vs `ce_vanishing`).
  - `paper/generated/table_complexity_profile.tex` — Empirical ms/step, peak VRAM (MB), and parity epochs on GTX 1650.
- **Pass Criterion:** All 5 `.tex` files generated with zero `NaN`, zero `TODO`, zero empty cells.

### `M17`: Publication-Quality Vector Figures (`scripts/generate_figures.py`)
- Reads **ONLY** `results/**/*.json`. Uses consistent colorblind-safe Okabe-Ito palette, serif/sans publication fonts (9–10pt scaled for 2-column/ICLR width), clean spines, gridlines, error bars/bands, `pdf.fonttype = 42`. Generates both `.pdf` and 300-DPI `.png` previews into `figures/`:
  - `figures/fig1_architecture.pdf` — Clean vector conceptual schematic of ADFlow-KD (Residual ODE depth stream, single frozen-teacher margin backward -> adjoint action density -> DP non-uniform knots -> SPD block-integral matching, zero double-backprop).
  - `figures/fig2_toy_verification.pdf` — 3-panel Gate 0 figure: (a) 1D non-uniform stiffness trajectory + uniform vs adaptive knots, (b) $d=64$ low-sample recovery error, (c) dimensionality scaling ($d \in \{16, 64, 256\}$) showing $O(1)$ ADFlow-KD vs superlinear Sobolev double-backprop blowup.
  - `figures/fig3_pareto_frontier.pdf` — 2-panel Pareto frontier: (a) Test Acc vs Wall-Clock Training Time (Equal Steps + Wall-Clock Parity), (b) Clean & CIFAR-100-C Acc vs Measured Inference Latency (ms/sample) across `RN110 / RN44 / RN32 / RN20`.
  - `figures/fig4_efficiency_and_ablations.pdf` — 3-panel figure: (a) Data efficiency curves (5%–100% CIFAR-100 with shaded std bands), (b) Real `PreAct-ResNet-110` stage-wise adjoint action profile & DP knot placement vs uniform, (c) Hyperparameter sensitivity ($\lambda_{\text{flow}}$, $\gamma_{\text{dir}}$) & component ablation bar chart.
- **Pass Criterion:** All 4 PDFs + 4 PNGs exist (`> 10 KB` each) and generate cleanly (`exit 0`).

### `M18`: Complete Main Manuscript (`paper/main.tex`)
- Write publication-grade 8–9 page ICLR/NeurIPS-style LaTeX manuscript (`\documentclass[11pt]{article}` with clean conference geometry, `amsmath`, `amsthm`, `algorithm`, `algpseudocode`, `booktabs`, `graphicx`, `hyperref`, `natbib` — **self-contained, zero missing custom `.sty` files!**).
- **Mandatory Sections:**
  1. Title & Abstract (uses `\input{generated/macros.tex}` for all numbers!).
  2. Section 1: Introduction (bottleneck, gap, 4 bulleted contributions).
  3. Section 2: Preliminaries & Related Work (clean positioning against Hinton, FitNets, Sobolev, Jacobian Matching, Noise-KD, DKD, Neural ODEs, Sander et al., Straight Flows — all citing verified keys from `references.bib`).
  4. Section 3: Method & Theoretical Analysis (Eq. 1–14, **Algorithm 1** pseudocode block for ADFlow-KD, Lemma 1, Theorem 1, Corollary 1, Theorem 2, Proposition 1, complexity table referencing proofs in Appendix).
  5. Section 4: Experiments (Gate 0 summary, CIFAR-100 Main Table equal-step + equal-wall-clock, Compression & Real Latency Speedup, Secondary WRN pair, Data Efficiency, CIFAR-100-C OOD Robustness, Ablations & Vanishing-CE Diagnostic).
  6. Section 5: Limitations, Broader Scope & Conclusion (honest compute overhead, Pre-Act assumption, negative/nuanced findings).
- Uses ONLY `\input{generated/table_*.tex}` and macros from `generated/macros.tex` — ZERO hand-typed table values!

### `M19`: Complete Appendix (`paper/appendix.tex`)
- Included via `\appendix` / `\input{appendix.tex}` in `paper/main.tex`:
  - Appendix A: Complete Proofs (Lemma 1, Theorem 1, Corollary 1, Theorem 2, Proposition 1).
  - Appendix B: Full Hyperparameter Tables, Exact DP Knots & Measured $\eta_s$, Hardware & Reproducibility Specs (exact git commit, GPU, driver, CUDA, PyTorch version).
  - Appendix C: Additional Results (Per-corruption breakdown across all 15 CIFAR-100-C corruptions, last-epoch vs best-val test accuracies, engineering iteration log summary).
  - Appendix D: Reproducibility Checklist.

### `M20`: Paper Compilation & Number/Citation Audit (`scripts/audit_paper_numbers.py`, `scripts/compile_paper.py`)
- **Create `scripts/audit_paper_numbers.py`:**
  - Parses `paper/main.tex`, `paper/appendix.tex`, `paper/generated/*.tex`, and `paper/references.bib`.
  - Verifies: (1) Every `\cite{k}` / `\citep{k}` / `\citet{k}` key exists in `references.bib`; (2) Every `\includegraphics{...}` file exists in `figures/`; (3) Every `\ref{...}` matches an existing `\label{...}`; (4) Balanced `\begin{...}` / `\end{...}` environments; (5) Zero banned promotional buzzwords; (6) Zero `TODO` / `TBD` / `FIXME` / `XXX` / `??`; (7) Every macro in `generated/macros.tex` matches `results/` JSON values to exact precision.
- **Create `scripts/compile_paper.py`:**
  - Checks for `tectonic`, `pdflatex`, `latexmk`, `xelatex`. If none installed, attempts portable install (`conda install -n tex -c conda-forge tectonic -y` or `winget install --id Tectonic.Tectonic --accept-source-agreements --accept-package-agreements`).
  - Compiles `paper/main.tex` -> `paper/main.pdf`, checks zero TeX errors and zero undefined refs/citations (`??`).
  - If installation is blocked by offline/permissions, writes exact resolution steps to `HUMAN_WORK_LIST.md`, marks compile status `"unverified_no_tex_engine"` in `results/paper_audit.json`, and continues cleanly!
- **Command:**
  ```powershell
  .venv\Scripts\python.exe scripts/audit_paper_numbers.py
  .venv\Scripts\python.exe scripts/compile_paper.py
  ```

---

## PHASE 6 — Adversarial Peer Review & Final Revision

### `M21`: Adversarial Reviewer-2 Audit (`paper/review_report.md`)
- Switch persona to a strict, skeptical NeurIPS/ICLR Area Chair & Reviewer 2.
- Systematically audit **8 mandatory attack vectors** and write concrete findings with line numbers and logged numbers in `paper/review_report.md`:
  1. Number-to-log exact consistency (`results/` vs `paper/main.tex`).
  2. Fairness of equal-wall-clock parity (cosine LR schedule, timer hygiene, baseline hyperparams).
  3. Mathematical soundness of Lemma 1, Theorem 1, Theorem 2, Proposition 1 (check all assumptions, signs, edge cases).
  4. Fundamental Theorem Trap clarity (does Section 3 clearly explain why ADFlow-KD isn't vacuous?).
  5. Baseline strength & missing controls (e.g., is `inverse-knots` tested? Is `ce_vanishing` tested? Is `kd_noise` tuned fairly?).
  6. Statistical significance (paired t-test $p$-values across 3 seeds, overlapping error bars handled honestly without overclaiming).
  7. Visual & LaTeX quality (figure readability, caption self-containment, zero overflow/hype language).
  8. Concrete Action List of fixes to execute in `M22` (including any small follow-up ablation run if a genuine weakness is uncovered!).

### `M22`: Execute Rebuttal Fixes & Re-Verify Paper
- Execute every concrete fix listed in `paper/review_report.md` (run any needed diagnostic/ablation, regenerate tables & figures, revise `paper/main.tex` and `paper/appendix.tex`, append `## Rebuttal & Revision Log` to `paper/review_report.md`).
- Re-run:
  ```powershell
  .venv\Scripts\python.exe scripts/generate_tables.py
  .venv\Scripts\python.exe scripts/generate_figures.py
  .venv\Scripts\python.exe scripts/audit_paper_numbers.py
  .venv\Scripts\python.exe scripts/compile_paper.py
  ```

### `M23`: Final End-to-End Verification & Reproducibility Freeze
- Run full test suite, linter, and master milestone verifier:
  ```powershell
  .venv\Scripts\python.exe -m pytest tests/
  .venv\Scripts\python.exe -m ruff check src scripts tests
  .venv\Scripts\python.exe scripts/verify_milestone.py --all
  ```
- **TERMINATION CONDITION:** ONLY after `verify_milestone.py --all` exits `0` and prints `ALL_24_MILESTONES_VERIFIED_COMPLETE` may you emit your final executive report summarizing verified results, file links, and any honest `unverified` items (if LaTeX engine was unavailable).
