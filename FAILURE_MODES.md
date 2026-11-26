# FAILURE_MODES.md — Calculated Failure Taxonomy & Mechanical Guardrails for Inferior Executor Models

This document enumerates **22 concrete failure modes** that weaker / smaller LLM coding agents systematically trigger during autonomous multi-phase ML research projects on this exact machine (**Windows, NVIDIA GTX 1650 4 GB VRAM, Python 3.14 system / broken Anaconda torch**). Every failure mode is paired with a **mechanical guardrail** enforced by code (`tests/` or `scripts/verify_milestone.py`) and a **deterministic recovery ladder** so the executor never stalls or silently corrupts results.

---

## Category A — Persistence, Stopping & Context-Window Failures

### F01. Premature Stopping / "Should I Proceed?" Halt
- **What an inferior model does:** Finishes Phase 1, Gate 0, or 1 seed, writes a polite summary ("Phase 2 is complete! Let me know if you'd like me to proceed to Phase 3"), and terminates its turn early.
- **Trigger probability:** Very High (>85% on weaker models over >15 turns).
- **Mechanical Guardrail:** `PROMPT_FOR_EXECUTOR.md` forbids ending a session until `verify_milestone.py --all` exits `0` with `ALL_24_MILESTONES_VERIFIED_COMPLETE`. `verify_milestone.py --next` always outputs a direct imperative `ACTION_REQUIRED` block for the next incomplete milestone.
- **Recovery Ladder:** Immediately run `.venv\Scripts\python.exe scripts/verify_milestone.py --next` and execute the printed milestone without asking for confirmation.

### F02. Context-Window Amnesia & Duplicate Re-Runs
- **What an inferior model does:** After compaction or 30+ tool calls, forgets which seeds finished, re-trains the 30-minute teacher from scratch, or changes hyperparameters mid-table.
- **Mechanical Guardrail:**
  1. `PROGRESS.json` persists exact milestone state on disk.
  2. Every training runner (`src/train.py`, `scripts/run_*.py`) MUST be **idempotent**: if `results/<group>/<exp_id>.json` already exists with `"status": "complete"`, skip unless `--force` is passed.
  3. Hyperparameters live in one single canonical source of truth (`src/config.py`), never duplicated ad-hoc across CLI calls.
- **Recovery Ladder:** Run `verify_milestone.py --status` to inspect exact completed/missing JSONs; resume only missing runs.

### F03. Error Paralysis ("Give Up & Report")
- **What an inferior model does:** Hits a single download error (e.g., CIFAR-100-C Zenodo timeout), missing LaTeX binary, or PyTorch shape error, and immediately quits to ask the user.
- **Mechanical Guardrail:** Every error-prone milestone (`M01` CUDA install, `M03` Gate 0, `M07` VRAM profiling, `M15` CIFAR-100-C OOD, `M20` LaTeX compile) has an explicit **3-step Fallback Ladder** in `RUNBOOK.md`.
- **Recovery Ladder:** Log each failed attempt in `results/engineering_log.jsonl`, execute the next fallback rung (max 3 engineering cycles), and ONLY log to `HUMAN_WORK_LIST.md` for genuine external blockers (while continuing all unblocked milestones).

### F04. Scope Drift / Unrequested Re-Architecture
- **What an inferior model does:** Decides halfway through to switch from `PreAct-ResNet-110` to `ResNet-50` or from Track B to Track A, invalidating all earlier docs and experiments.
- **Mechanical Guardrail:** `verify_milestone.py` validates exact `pair`, `method`, `seed`, and `mode` keys inside every `results/**/*.json` against `docs/03_experiment_plan.md`. Unexpected keys fail verification.

---

## Category B — Local Windows + GTX 1650 (4 GB VRAM) Hardware & Environment Failures

### F05. System Python 3.14 CPU-Only PyTorch Trap *(VERIFIED PRESENT ON THIS MACHINE)*
- **What an inferior model does:** Runs bare `python src/train.py`, silently using `C:\Users\user\AppData\Local\Programs\Python\Python314\python.exe` which has `torch 2.12.1+cpu` (`cuda: False`). Training runs 40× slower on CPU (100+ hours!) and `torch.cuda.synchronize()` crashes.
- **Mechanical Guardrail:** `M01` creates `.venv` via `uv venv .venv --python 3.12` and installs CUDA PyTorch (`cu124`). `verify_milestone.py` checks `sys.executable` contains `.venv` AND runs `assert torch.cuda.is_available()`. `src/train.py` refuses to run on CPU unless `--allow-cpu` (allowed ONLY for unit tests / toy smoke check).
- **Recovery Ladder:** If `cu124` wheel fails on `uv pip install`, fall back to `cu121`, then `cu118` index URLs (driver `555.97` supports CUDA `<= 12.5`).

### F06. Broken Anaconda Base PyTorch (`WinError 1114: c10.dll`) *(VERIFIED PRESENT ON THIS MACHINE)*
- **What an inferior model does:** Calls `conda run` or `C:\Users\user\anaconda3\python.exe`, immediately crashing with `OSError: [WinError 1114]` on `c10.dll`.
- **Mechanical Guardrail:** Strictly ban Anaconda Python across all scripts; `uv` manages `.venv` standalone.

### F07. Turing GTX 1650 `bfloat16` Crash / Software Emulation
- **What an inferior model does:** Copies modern LLM/A100 boilerplate `torch.amp.autocast("cuda", dtype=torch.bfloat16)`. GTX 1650 is Turing TU117 (Compute Capability 7.5), which does **not** natively support `bf16` (requires Ampere CC 8.0+) and has no Tensor Cores.
- **Mechanical Guardrail:** Forbid `bfloat16` everywhere (`grep` check in `verify_milestone.py`). Standardize on **FP32** (`torch.float32`): peak VRAM for `PreAct-ResNet-110 -> 32` at `batch_size=128` is `< 1.0 GB` (and `< 1.5 GB` for `WRN-52-2`), giving full numerical precision for adjoints with zero `GradScaler` NaN risk!

### F08. Windows `DataLoader` Multiprocessing Spawn Bomb
- **What an inferior model does:** Sets `num_workers=4` in a script lacking `if __name__ == "__main__":`, causing Windows `spawn` to recursively fork infinite Python processes and lock up 16 GB RAM.
- **Mechanical Guardrail:** Every entrypoint MUST wrap execution in `if __name__ == "__main__":`. Default `num_workers=2, persistent_workers=True, pin_memory=True` with automatic fallback to `num_workers=0` if a `RuntimeError` occurs during worker spawn. Furthermore, pre-load CIFAR-100 images into RAM (only 153 MB!) via an in-memory dataset wrapper to eliminate disk I/O bottlenecks.

### F09. 4 GB VRAM OOM from Autograd Graph Retention / Memory Leak
- **What an inferior model does:** Appends live tensor `loss` (instead of `loss.item()`) to a list, caches teacher hidden states without `.detach()`, or keeps teacher computation graph alive during student backward — causing monotonic VRAM growth and OOM mid-epoch.
- **Mechanical Guardrail:** `scripts/profile_overhead.py` (`M07`) runs 50 consecutive training steps per method, calls `torch.cuda.synchronize()`, and asserts:
  1. `peak_vram_mb < 3200.0` (hard safety ceiling below 4096 MiB), AND
  2. `allocated_mb_step50 - allocated_mb_step10 < 5.0` (zero autograd leak!).

### F10. Linux Bash-isms & Windows PowerShell 5.1 Path/Operator/Encoding Bugs *(VERIFIED PRESENT ON THIS MACHINE)*
- **What an inferior model does:** Writes `scripts/run_all.sh` using `export CUDA_VISIBLE_DEVICES=0`, `grep`, `awk`, `rm -rf`, chains commands with `&&` (which throws `ParserError: The token '&&' is not a valid statement separator` in Windows PowerShell 5.1!), or opens files without `encoding="utf-8"` (hitting Windows `cp949` `UnicodeDecodeError` on Korean locale Windows!).
- **Mechanical Guardrail:** ALL scripts MUST be pure Python (`scripts/*.py`) using `pathlib.Path` and explicit `encoding="utf-8"` on every `open()` / `read_text()` / `write_text()`. In PowerShell commands, ALWAYS put commands on separate lines or check `$LASTEXITCODE` — NEVER use `&&`. Notice this Windows OS uses Korean locale (`오후`, `디렉터리`), so omitting `encoding="utf-8"` WILL crash on Greek/math symbols (`±`, `λ`, `Δ`)!

---

## Category C — Mathematical, Autograd & Deep Learning Implementation Bugs

### F11. The Vanishing-Adjoint Bug (`CE(z_T, y) ≈ 0` on Converged Teacher)
- **What an inferior model does:** Computes teacher adjoints via `loss = F.cross_entropy(z_T, y)` on the training set. Because a converged `PreAct-ResNet-110` gets `>99.5%` train accuracy on CIFAR-100, `p_T - e_y ≈ 0`, so all adjoints `lambda_l` collapse to `< 1e-4` numerical noise!
- **Mechanical Guardrail:** Strictly implement Lemma 1's **Decision-Margin Functional** $\Psi_{\text{margin}}(z_T) = z_{T,\hat{y}} - \tau_m \log\sum_{c \neq \hat{y}} \exp(z_{T,c}/\tau_m)$ (masking `z_T[b, y_hat]` to `-inf` inside `logsumexp` — NOT subtracting `exp` which causes `NaN`/`-inf` overflow!). Unit test `test_margin_adjoint_non_vanishing_at_high_confidence` asserts `grad_norm >= 1.0` even for `z_T = [100.0, 0.0, ...]`.

### F12. Post-Activation ResNet Telescope Violation & ImageNet Stem Bug
- **What an inferior model does:** Imports `torchvision.models.resnet50` (Post-Act with `ReLU(h + F(h))` + `7×7 stride-2 conv + MaxPool`), which destroys 32×32 CIFAR images down to 8×8 on layer 1 AND mathematically breaks $h_N - h_0 = \sum F_l(h_{l-1})$!
- **Mechanical Guardrail:** Implement custom `src/models/preact_resnet.py` with `3×3 stride-1` stem, NO maxpool, Pre-Activation blocks (`BN -> ReLU -> Conv -> BN -> ReLU -> Conv`), and `nn.ReLU(inplace=False)`. Unit test `test_exact_additive_telescope_identity` asserts `torch.allclose(h_N, h_0 + sum(deltas), atol=1e-5)` across all 3 stages!

### F13. Accidental Double Backprop or Teacher Parameter Gradient Leak
- **What an inferior model does:** Forgets `for p in teacher.parameters(): p.requires_grad_(False)`, forgets `teacher.eval()` (corrupting teacher BatchNorm running stats!), calls `create_graph=True`, or forgets `.detach()` on `h_T`, `delta_H_T`, `lambda_T` — paying $2\times$ extra teacher `dW` FLOPs or silently triggering double backprop!
- **Mechanical Guardrail:** Unit tests `test_teacher_frozen_no_param_grads`, `test_teacher_bn_stats_unchanged`, and `test_extracted_targets_detached` assert every teacher param has `requires_grad == False`, `.grad is None`, BN buffers are bitwise identical before/after, and all extracted tensors have `requires_grad == False`.

### F14. `register_full_backward_hook` In-Place ReLU Crash or Wrong `autograd.grad` Assumptions
- **What an inferior model does:** Registers PyTorch backward hooks on modules containing `ReLU(inplace=True)` (crashing with `RuntimeError: view modified inplace`) OR worries/guesses about `torch.autograd.grad` intermediate gradients without verifying.
- **Mechanical Guardrail:** Do NOT use backward hooks at all! Instead, `forward_with_trajectory(x)` returns the exact ordered list of residual-stream states `h_stages[s] = [h_{s,0}, h_{s,1}, ..., h_{s,N_s}]`, and `TeacherAdjointExtractor` calls ONE single `torch.autograd.grad(psi.sum(), flat_h_list, retain_graph=False, create_graph=False)`. Unit test `test_autograd_grad_matches_finite_diff_adjoint` numerically perturbs `h_{s,l}` by `±1e-4` and verifies `< 1e-2` relative error against `autograd.grad`!

### F15. Stage-Transition Shape Mismatch & Duplicate-Knot Collapse
- **What an inferior model does:** Includes block 0 (stride-2 downsampling / channel widening) inside the identity-block integral sum -> `RuntimeError: tensor size mismatch`; OR naively rounds `round(A_inv(k/K))` so two knots collide (`l_1 == l_2`), yielding empty interval `I_k = []`.
- **Mechanical Guardrail:** Strictly separate `h_entry = block_0(x)` from the $N_s$ pure identity blocks `block_1..block_{N_s}`. Compute knots ONLY via exact 1D Dynamic Programming `solve_optimal_knots(actions, K)` with assertions `knots[0] == 0`, `knots[-1] == N`, `len(knots) == K + 1`, and strictly increasing `all(knots[i] < knots[i+1])`.

### F16. PyTorch `F.kl_div` 100× Dilution & Logit-Scale Bug
- **What an inferior model does:** Calls `F.kl_div(F.log_softmax(z_s/T, -1), F.softmax(z_t/T, -1), reduction="mean")` (dividing by `C=100`, weakening KD by 100×!) or forgets `* (T ** 2)`.
- **Mechanical Guardrail:** Use `reduction="batchmean"` and multiply by `T ** 2` in `src/methods/losses.py`. Unit test `test_kl_div_matches_explicit_formula` verifies exact equality (`atol=1e-6`) against manual `(T**2) * (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()`.

### F17. Loss Scale Explosion / NaN in Directional Projection or DKD
- **What an inferior model does:** Leaves raw unnormalized `<lambda, e>^2` without unit normalization of `lambda` or relative normalization by `||Delta H^T||^2 + eps`, causing loss `1e5` and `NaN` weights on step 3; OR implements DKD with `log(0)` when target probability approaches `1.0`.
- **Mechanical Guardrail:**
  1. Strictly follow Eq. (12)–(13) with unit-normalized $\hat{\lambda}$, mean-1 normalized $\bar{w}$, `eps = 1e-8`, and `torch.clamp(..., min=1e-7)` in DKD's binary target/non-target masks.
  2. Unit test `test_all_losses_finite_and_differentiable` tests every loss on both normal and extreme logits (`±50.0`) and asserts `torch.isfinite(loss)` and finite non-zero student gradients!

---

## Category D — Scientific Integrity, Methodology & Paper-Writing Failures

### F18. Fake Wall-Clock Parity (Decayed Cosine LR Trap)
- **What an inferior model does:** Trains Forward-KL KD for 120 epochs (Cosine LR decays to `0.0`), then keeps training for 50 extra epochs at `LR = 0.0` to claim "equal wall-clock parity" — or includes validation time inside the GPU clock!
- **Mechanical Guardrail:** Wall-clock parity runs (`E4`) MUST be fresh runs with `CosineAnnealingLR(T_max = E_parity)` derived from `results/profile_overhead.json`, and the wall clock MUST accumulate strictly `torch.cuda.synchronize()`-bracketed training step times (excluding validation/checkpointing). `verify_milestone.py` checks `abs(baseline.cum_train_gpu_sec - adflow_target_sec) / adflow_target_sec <= 0.08` and `baseline.total_epochs == E_parity`.

### F19. Test-Set Leakage in Knot Calibration or Checkpoint Selection
- **What an inferior model does:** Computes adaptive knots `{l*_{s,k}}` on the CIFAR-100 test loader or saves `best_model.pt` whenever `test_acc` improves!
- **Mechanical Guardrail:** `src/data/cifar100.py` creates a deterministic 45,000 train / 5,000 val split (`seed=0`). Knot calibration uses ONLY `train_loader` (first 2,048 train samples). Checkpoints are selected strictly on `val_acc`. `test_loader` is evaluated ONLY after training completes!

### F20. Fabricated / Hand-Typed / Stale Numbers in LaTeX
- **What an inferior model does:** Hand-types numbers into `paper/main.tex`, rounds inconsistently, copies numbers from an earlier run, or invents missing seeds when a run wasn't finished.
- **Mechanical Guardrail:** **ZERO hand-typed numbers in tables or headline results!** `scripts/generate_tables.py` programmatically parses `results/**/*.json` and writes `paper/generated/table_*.tex` and `paper/generated/macros.tex`. `scripts/audit_paper_numbers.py` verifies every table includes `\input{generated/...}`, verifies zero hardcoded fake values, verifies all 3 seeds exist for every cell, and flags any mismatch!

### F21. Hallucinated Citations & Promotional Buzzwords
- **What an inferior model does:** Invents fake 2025/2026 arXiv papers in `references.bib`, cites keys that don't exist (`??`), or writes "our revolutionary method dramatically achieves state-of-the-art".
- **Mechanical Guardrail:** `paper/references.bib` is ALREADY pre-populated with 20 web-verified canonical entries. `scripts/audit_paper_numbers.py` verifies every `\cite{...}` key exists in `references.bib`, checks that no banned hype words (`revolutionary`, `groundbreaking`, `dramatically`, `unprecedented`) appear, and verifies `paper/review_report.md` passes all Reviewer-2 checks.

### F22. Silent LaTeX Build Failure (No `pdflatex` on PATH) *(VERIFIED ON THIS MACHINE)*
- **What an inferior model does:** Runs `pdflatex paper/main.tex`, gets `CommandNotFoundException`, and either quits or falsely claims "Paper compiled cleanly".
- **Mechanical Guardrail:** `scripts/compile_paper.py` follows a 3-rung deterministic ladder:
  1. Check `tectonic`, `pdflatex`, `latexmk`, `xelatex` on PATH and inside `%LOCALAPPDATA%` / `conda envs`.
  2. If missing, attempt clean portable installation of `tectonic` via `winget install --id Tectonic.Tectonic` or `conda install -n tex -c conda-forge tectonic -y` (zero admin rights needed!).
  3. If compilation succeeds: parse logs for zero errors, zero undefined citations/references (`??`), and verify `paper/main.pdf` exists (`> 100 KB`). If offline/blocked from installing any TeX engine: log explicit `UNVERIFIED_LATEX_COMPILE` entry to `HUMAN_WORK_LIST.md` (exact resolution command included), run Python structural/balanced-braces/citation/figure/macro auditor (`audit_paper_numbers.py`), and mark PDF compile honestly as `unverified` in the final report (NEVER falsely claim compiled!).
