# ADR 001: Lock Track B (ADFlow-KD) Architecture, Adjoint Functional & Local GTX 1650 Runtime

- **Status:** Accepted (Binding for Autonomous Execution)
- **Date:** 2026-11-26

## Context
This project targets a top-tier ML venue (ICLR / ICML / NeurIPS) under the theme *Derivative-to-Integral Knowledge Distillation*, executed autonomously on a local Windows PC equipped with an NVIDIA GeForce GTX 1650 (4 GB VRAM, Turing Compute Capability 7.5, Driver 555.97), Intel Core i5-9300H, and 16 GB RAM. System Python 3.14 ships CPU-only PyTorch (`cuda: False`), and Anaconda base PyTorch fails with `WinError 1114` on `c10.dll`.

## Decisions
1. **Research Track:** Lock **Track B — Depth-Flow Adjoint Layer Compression (`ADFlow-KD`)** on Vision (CIFAR-100 + CIFAR-100-C OOD). Avoids discrete-token embedding gradient issues, delivers real inference latency speedups, and eliminates double backpropagation.
2. **Backbone Family:** Use custom CIFAR-native **Pre-Activation Residual Networks** (`PreAct-ResNet-110 -> 44/32/20` and `PreAct-WRN-52-2 -> 22-2`) with `3×3 stride-1` stem, `nn.ReLU(inplace=False)`, and pure identity-skip blocks inside every stage. Rejects `torchvision` Post-Act ImageNet ResNets, which destroy 32×32 resolution and violate exact additive telescoping $h_N = h_0 + \sum F_l(h_{l-1})$.
3. **Adjoint Extraction Mechanism:** Compute layer adjoints via ONE activation-only `torch.autograd.grad` pass of the **Decision-Margin Functional** $\Psi_{\text{margin}}(z_T)$ with all teacher parameters frozen (`requires_grad=False`) and `teacher.eval()`. Rejects Cross-Entropy adjoints (which vanish on 99.5%-accurate teachers) and `register_full_backward_hook` (fragile with views/in-place ops).
4. **Runtime Environment & Precision:** Isolate execution inside `.venv` (`uv venv .venv --python 3.12`) with CUDA PyTorch (`cu124`) and run strictly in **FP32** (`torch.float32`). Forbids `torch.bfloat16` (unsupported on Turing CC 7.5) and forbids Linux `.sh` scripts in favor of cross-platform pure Python runners (`scripts/*.py`).
5. **Compute Parity & Data Hygiene:** Use a deterministic 45,000 train / 5,000 val split (`seed=0`) for knot calibration and checkpoint selection; evaluate CIFAR-100 test set only post-training. Run dedicated cosine-LR-matched `wall_parity` baselines alongside `eq_steps` runs.

## Consequences
- Peak VRAM stays safely below 1.5 GB (under 40% of 4 GB GTX 1650 budget).
- Total compute across all ~146 runs fits within ~19–20 GPU-hours.
- Downstream executor agents must NOT reverse any decision in this ADR.
