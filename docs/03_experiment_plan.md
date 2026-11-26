# 03. Experiment Plan, Compute-Parity Protocol & GTX 1650 Resource Budget

**Hardware Target (Measured):** Local Windows PC — 1× NVIDIA GeForce GTX 1650 (4096 MiB VRAM, Turing CC 7.5, FP32, NO `bfloat16`), Intel Core i5-9300H, 16 GB RAM.  
**Data & Split Hygiene:** CIFAR-100 (50,000 train / 10,000 test, 100 classes, 32×32). For hyperparameter tuning and ablations, use a fixed stratified **45,000 train / 5,000 val** split (`seed=0`). For final main benchmark reporting, train on full 50,000 train (or fixed 45k/5k with val-checkpoint selection + final-epoch test evaluation — **we standardize on: train on 45,000 train + 5,000 val for ALL runs, select checkpoint by best val accuracy, AND log BOTH `best_val_test_acc` and `last_epoch_test_acc`** so there is ZERO test-set leakage anywhere!).

---

## 1. Model Pairs & Compression Ratios

All models use **CIFAR-native Pre-Activation Residual Networks** (`3×3` stem conv stride 1, NO ImageNet maxpool, `nn.ReLU(inplace=False)` everywhere, exact additive residual streams inside all 3 stages):

| Pair ID | Role | Teacher ($L$ blocks, $N_s$/stage) | Student ($M$ blocks, $K_s$/stage) | Channels | Depth Compression | Params (T → S) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **Pair 1 (Primary)** | Main Table + Parity + Efficiency + Ablations + OOD | `PreAct-ResNet-110` (54 blocks, $N_s=17$ id/stage) | `PreAct-ResNet-32` (15 blocks, $K_s=4$ id/stage) | `[16, 32, 64]` | **3.6×** | 1.73M → 0.47M |
| **Pair 1b (Extreme)** | Compression Sweep (Table 3 / Fig 3) | `PreAct-ResNet-110` (54 blocks) | `PreAct-ResNet-20` (9 blocks, $K_s=2$ id/stage) | `[16, 32, 64]` | **6.0×** | 1.73M → 0.27M |
| **Pair 1c (Moderate)** | Compression Sweep (Table 3 / Fig 3) | `PreAct-ResNet-110` (54 blocks) | `PreAct-ResNet-44` (21 blocks, $K_s=6$ id/stage) | `[16, 32, 64]` | **2.6×** | 1.73M → 0.66M |
| **Pair 2 (Secondary Width)** | Architecture Generalization Check | `PreAct-WRN-52-2` (24 blocks, $N_s=7$ id/stage) | `PreAct-WRN-22-2` (9 blocks, $K_s=2$ id/stage) | `[32, 64, 128]` | **2.7×** | 3.00M → 1.07M |

---

## 2. Methods Compared (All Initialized Identically Per Seed)

| Method Key | Paper Reference | Loss Specification |
| :--- | :--- | :--- |
| `student_ce` | Reference Lower Bound | $\mathcal{L}_{\text{CE}}(z_S, y)$ |
| `kd_fwd` | Hinton et al. (2015) | $(1-\alpha)\mathcal{L}_{\text{CE}} + \alpha \tau^2 \text{KL}(\sigma(z_T/\tau) \| \sigma(z_S/\tau))$, $\alpha=0.9, \tau=4.0$ |
| `fitnets_unif` | Romero et al. (2015); Sun et al. (2019) | `kd_fwd` + normalized uniform-knot intermediate state MSE ($\gamma_{\text{dir}}=0, \beta=0, \bar{w}\equiv 1$, $\lambda_{\text{flow}}=1.0$) |
| `kd_noise` | Bishop (1995); Srinivas & Fleuret (2018) | `kd_fwd` with Gaussian input perturbation $\tilde{x} = x + \epsilon \eta$ ($\epsilon=0.05$ on normalized inputs, tuned on val) |
| `dkd` | Zhao et al. (CVPR 2022) | $\mathcal{L}_{\text{CE}} + \alpha_{\text{dkd}}\mathcal{L}_{\text{TCKD}} + \beta_{\text{dkd}}\mathcal{L}_{\text{NCKD}}$, $\alpha_{\text{dkd}}=1.0, \beta_{\text{dkd}}=8.0, \tau=4.0$, warmup 20 epochs |
| `adflow_kd` | **Ours (ADFlow-KD)** | `kd_fwd` + DP adjoint-equidistributed knots + adjoint weights $\bar{w}_{s,k}$ + state + SPD directional block-integral loss ($\lambda_{\text{flow}}=1.0, \beta=1.0, \gamma_{\text{dir}}=1.0$) |

*(Optional Warm-Start Control in Pair 1: `pruned_init_kd` vs `pruned_init_adflow` — initializing student blocks directly from the teacher blocks at the chosen knots and comparing `kd_fwd` vs `adflow_kd`, kept in a dedicated table so random-init and warm-init are NEVER mixed!)*

---

## 3. Shared Training Hyperparameters (Fixed Across All Methods)

- **Optimizer:** SGD, momentum `0.9`, weight decay `5e-4`, Nesterov `True`.
- **Initial LR:** `0.1`, CosineAnnealingLR down to `0.0` over `T_max` epochs (with linear warmup for first 5 epochs).
- **Batch Size:** `128` (FP32, peak VRAM `< 1.4 GB` on GTX 1650).
- **Augmentation (Standard CIFAR-100):** `RandomCrop(32, padding=4)`, `RandomHorizontalFlip()`, per-channel CIFAR-100 mean/std normalization (`mean=(0.5071, 0.4867, 0.4408)`, `std=(0.2675, 0.2565, 0.2761)`).
- **Teacher Training:** `PreAct-ResNet-110` trained ONCE for `200` epochs (`seed=42`, checkpoint `checkpoints/teacher_preact_resnet110.pt`, expected test acc `~73–75%`). `PreAct-WRN-52-2` trained ONCE for `200` epochs (`seed=42`, checkpoint `checkpoints/teacher_preact_wrn52_2.pt`, expected test acc `~76–78%`).
- **Student Equal-Step Budget:** `E_base = 120` epochs (`120 × 352 = 42,240` steps on 45k train split).
- **Seeds:** `seeds = [42, 123, 456]` (3 seeds for ALL main tables, parity runs, and data-efficiency curves; report `mean ± std` + paired two-sided t-test $p$-value vs strongest baseline).

---

## 4. Mandatory Wall-Clock Compute Parity Protocol (Zero Cheating!)

1. Run `scripts/profile_overhead.py` (Milestone `M07`) to measure exact `ms_per_step` (averaged over 100 timed GPU batches after 20 warmup batches with `torch.cuda.synchronize()`) and `peak_vram_mb` for every method.
2. Execute `adflow_kd` for `E_base = 120` epochs across 3 seeds and record its exact cumulative GPU training time $T_{\text{wall}}^*$ (summed strictly over train steps, excluding validation & I/O).
3. For every faster baseline $m \in \{\text{student\_ce}, \text{kd\_fwd}, \text{fitnets\_unif}, \text{kd\_noise}, \text{dkd}\}$, compute its parity epoch count:
   $$E_{\text{parity}}(m) = \left\lfloor E_{\text{base}} \cdot \frac{\text{ms/step}(\text{adflow\_kd})}{\text{ms/step}(m)} \right\rfloor.$$
4. Run dedicated **Wall-Clock Parity** experiments (`mode=wall_parity`) for each faster baseline with `CosineAnnealingLR(T_max = E_parity(m))` and hard stop at `cum_train_gpu_sec >= T_wall*`. This ensures every baseline gets a properly decayed cosine LR schedule across its full extra training steps!

---

## 5. Complete Experiment Matrix & GTX 1650 Time Estimate

| Experiment Group | Scope | Runs | Est. GTX 1650 Time | Output JSON Prefix |
| :--- | :--- | :---: | :---: | :--- |
| **E0: Gate 0 Synthetic Toy** | $L=32 \to M=6$, $d \in \{1, 16, 64, 256\}$, noise $\sigma$, ReLU vs SiLU, 3 seeds | 1 script | ~3 min | `results/toy_gate0.json` |
| **E1: Teacher Pretraining** | `PreAct-ResNet-110` (200 ep) + `PreAct-WRN-52-2` (200 ep) | 2 | ~1.3 hr | `results/teachers/*.json` |
| **E2: Overhead & Latency Profiler** | Per-step ms, peak VRAM, 50-step leak test, inference latency (bs=1 & bs=128) | 1 script | ~4 min | `results/profile_overhead.json` |
| **E3: Main Table (Equal Steps)** | Pair 1 (`RN110→RN32`), 6 methods × 3 seeds (120 ep) | 18 | ~3.2 hr | `results/main_eq_steps/` |
| **E4: Main Table (Equal Wall-Clock)** | Pair 1 (`RN110→RN32`), 5 baselines × 3 seeds ($E_{\text{parity}}$ ep; reuses `adflow_kd` from E3) | 15 | ~2.8 hr | `results/main_wall_parity/` |
| **E5: Data Efficiency Curve** | Pair 1, fractions `{5%, 10%, 25%, 50%}` (100% from E3) × `{kd_fwd, fitnets_unif, dkd, adflow_kd}` × 3 seeds | 48 (fast) | ~2.4 hr | `results/data_efficiency/` |
| **E6: Compression Sweep & Latency** | Pair 1b (`RN110→RN20`, 6×) & Pair 1c (`RN110→RN44`, 2.6×) × `{kd_fwd, fitnets_unif, dkd, adflow_kd}` × 3 seeds | 24 | ~3.0 hr | `results/compression_sweep/` |
| **E7: Secondary Width Pair** | Pair 2 (`WRN52-2→WRN22-2`) × `{student_ce, kd_fwd, fitnets_unif, dkd, adflow_kd}` × 3 seeds | 15 | ~2.8 hr | `results/secondary_wrn/` |
| **E8: Component & Hyperparam Ablations** | Pair 1 (100% data, 3 seeds for component removal; 2 seeds for $\lambda_{\text{flow}}, \gamma_{\text{dir}}$ sweep): (a) Component removal (`+knots`, `+weights`, `+flow`, `+dir`, `inverse-knots` control), (b) $\lambda_{\text{flow}} \in \{0.1, 0.5, 1.0, 2.0, 5.0\}$, (c) $\gamma_{\text{dir}} \in \{0.0, 0.25, 1.0, 4.0\}$, (d) Adjoint target (`margin` vs `online_kl` vs `ce_vanishing_demo`) | 24 | ~3.5 hr | `results/ablations/` |
| **E9: OOD CIFAR-100-C Evaluation** | Zero-training inference evaluation of all E3, E4, E6, E7 checkpoints on 15 corruptions × 5 severities (mCA, mCE, ECE) | 1 script | ~15 min | `results/ood_cifar100c/` |
| **TOTAL COMPUTE** | **Full publication-grade experimental suite** | **~146 runs** | **~19.3 GPU-hr** | Fits comfortably within 24 GPU-hr budget! |

---

## 6. Metrics Logged Programmatically in Every Run JSON

Every `results/<group>/<exp_id>.json` MUST conform to the unified schema verified by `scripts/verify_milestone.py`:
- `status`: `"complete"`
- `exp_id`, `group`, `pair`, `method`, `seed`, `data_fraction`, `mode` (`"eq_steps"` | `"wall_parity"` | `"ablation"`)
- `git_commit`, `timestamp_utc`, `hardware` (`gpu_name`, `vram_total_mb`, `torch_version`, `cuda_version`)
- `hyperparams` (exact dict including `knots_per_stage`, `eta_theoretical_per_stage`)
- `train_stats`: `total_epochs`, `total_steps`, `cum_train_gpu_sec`, `ms_per_step`, `peak_vram_mb`
- `eval`: `best_val_acc`, `best_val_epoch`, `best_val_test_acc`, `last_epoch_test_acc`, `test_top5_acc`, `test_ece`, `teacher_agreement_rate`, `test_loss`
- `inference`: `params_m`, `flops_g`, `latency_bs1_ms`, `latency_bs128_ms`, `throughput_img_per_sec`
- `ood_cifar100c` (added by `eval.py`): `mean_corrupted_acc`, `per_corruption_acc` (15 keys), `severity_mean_acc` (1..5), `source` (`"zenodo"` or `"local_deterministic_hendrycks"`)
