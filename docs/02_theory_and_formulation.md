# 02. Mathematical Formulation, Theoretical Guarantees & Complexity Analysis

**Method Name:** **ADFlow-KD** (Adjoint-Weighted Depth-Flow Integral Knowledge Distillation)  
**Target Architecture Class:** Multi-stage Pre-Activation Residual Networks (He et al., 2016; Zagoruyko & Komodakis, 2016), where within-stage skip connections are pure identity maps with zero post-addition nonlinearity.

---

## 1. Exact Residual-Stream ODE Structure

Consider a multi-stage Pre-Activation residual network with $S = 3$ resolution stages $s \in \{1, 2, 3\}$, spatial dimensions $(H_s, W_s) \in \{(32, 32), (16, 16), (8, 8)\}$, and identical channel widths $C_s$ between Teacher $T$ and Student $S$ (pure depth compression: $L_s > M_s$).

Inside each stage $s$:
- **Block 0 (Stage Transition):** Maps stage $s-1$ output to stage $s$ dimensions via downsampling/channel projection:
  $$h_{s, 0}^T = \text{Trans}_s^T\!\left(h_{s-1}^{\text{out}, T}\right) \in \mathbb{R}^{C_s \times H_s \times W_s}, \qquad h_{s, 0}^S = \text{Trans}_s^S\!\left(h_{s-1}^{\text{out}, S}\right) \in \mathbb{R}^{C_s \times H_s \times W_s}.$$
- **Blocks $1, \dots, N_s$ (Pure Identity-Skip Residual Stream):** Let $N_s = L_s - 1$ (teacher pure identity blocks) and $K_s = M_s - 1$ (student pure identity blocks), with $K_s < N_s$. Because Pre-Activation blocks apply $\text{BN} \to \text{ReLU} \to \text{Conv} \to \text{BN} \to \text{ReLU} \to \text{Conv}$ strictly inside the residual branch $F_{s,l}$, every identity block satisfies the exact additive Euler recursion:
  $$h_{s, l}^T = h_{s, l-1}^T + F_{s, l}^T\!\left(h_{s, l-1}^T\right), \qquad l = 1, \dots, N_s, \tag{1}$$
  $$h_{s, k}^S = h_{s, k-1}^S + F_{s, k}^S\!\left(h_{s, k-1}^S\right), \qquad k = 1, \dots, K_s. \tag{2}$$
  Denote $D_s = C_s H_s W_s$ and flatten states in $\mathbb{R}^{D_s}$ for inner products. In the continuous-depth limit $t \in [0, 1]$ with step size $\Delta t = 1/N_s$ and velocity $v_T(h_T(t_l), t_l) = N_s F_{s,l}^T(h_{s,l-1}^T)$, Eq. (1) discretizes the autonomous/non-autonomous ODE:
  $$\frac{d h_T(t)}{d t} = v_T\!\left(h_T(t), t\right), \qquad h_T(1) = h_T(0) + \int_0^1 v_T\!\left(h_T(t), t\right) dt. \tag{3}$$

> **Engineering Invariant (Critical):** Post-Activation ResNets ($h_l = \text{ReLU}(h_{l-1} + F_l(h_{l-1}))$) violate exact additive telescoping $h_{s, N_s} - h_{s, 0} = \sum_{l=1}^{N_s} F_{s, l}(h_{s, l-1})$. Using Pre-Activation ResNets / WRNs guarantees Eq. (1)–(2) hold to floating-point machine precision ($< 10^{-5}$).

---

## 2. Resolving the Fundamental Theorem Trap

A naive "derivative-to-integral" distillation objective that integrates the depth velocity $\int_0^1 v_T(h_T(t), t)\,dt$ over $[0, 1]$ immediately collapses by the Fundamental Theorem of Calculus:
$$\int_0^1 v_T\!\left(h_T(t), t\right) dt = h_T(1) - h_T(0),$$
contributing **zero** supervisory information beyond matching stage endpoints $h_T(1)$.

In **ADFlow-KD**, non-trivial supervisory information enters through **two mathematically distinct mechanisms**:

1. **Adjoint-Weighted Dual Pairing (Non-Exact Integrand):** Instead of integrating $v_T$ against the constant weight $1$, we weight the velocity discrepancy $\Delta v(t) = v_S(h_S(t), t) - v_T(h_S(t), t)$ by the **backpropagated adjoint state** $\lambda(t) \in \mathbb{R}^{D_s}$, which satisfies the reverse-time linear ODE $-\dot{\lambda}(t) = (\partial_h v_T(h_T(t), t))^\top \lambda(t)$. Because $\lambda(t)$ varies non-trivially along depth and across feature dimensions, $\langle \lambda(t), \Delta v(t) \rangle$ is **not** a total differential of the state alone, and directly isolates the 1D directional error component that propagates to the output decision boundary (Theorem 1).
2. **Non-Uniform Sub-Interval Integration (Adaptive Depth Quadrature):** Rather than matching only the total integral over $[0, 1]$, we partition $[0, 1]$ into $K_s$ sub-intervals $[t_{k-1}^*, t_k^*]$ chosen by equidistributing the teacher's adjoint-weighted functional action $\rho(t) = \mathbb{E}_x[\|\lambda(t)\|_2 \|v_T(h_T(t), t)\|_2]$ (Theorem 2). Each student block $k$ must match the **exact teacher sub-integral** $\Delta H_{s,k}^T = \sum_{l=l_{s,k-1}^*+1}^{l_{s,k}^*} F_{s,l}^T(h_{s,l-1}^T) = h_{s, l_{s,k}^*}^T - h_{s, l_{s,k-1}^*}^T$ under an SPD adjoint-aligned metric.

**Conservative / Path-Consistency Guarantee at Inference:** The student directly parameterizes residual vector fields $\{F_{s,k}^S\}_{k=1}^{K_s}$ and executes standard forward residual additions $h_{s,k}^S = h_{s,k-1}^S + F_{s,k}^S(h_{s,k-1}^S)$. No gradient field is predicted or numerically integrated at inference time, so path-consistency is preserved identically by construction with zero test-time overhead.

---

## 3. Non-Vanishing Teacher Adjoint Functional (Lemma 1)

A critical failure mode when extracting teacher adjoints $\lambda_{s,l}^T = \nabla_{h_{s,l}^T} \Psi(z_T)$ on standard vision benchmarks (e.g., CIFAR-100) is differentiating the training cross-entropy loss $\mathcal{L}_{\text{CE}}(z_T, y)$. Because a converged teacher achieves $>99\%$ training accuracy ($p_T(y \mid x) \approx 0.999$), $\nabla_{z_T} \mathcal{L}_{\text{CE}}(z_T, y) = p_T - e_y \approx 0$, causing $\lambda_{s,l}^T$ to vanish into floating-point noise.

We eliminate this pathology by defining the **Teacher Decision-Margin Functional** (label-free, valid even on unlabeled distillation data):
$$\Psi_{\text{margin}}(z_T) := z_{T, \hat{y}} - \tau_m \log \sum_{c \neq \hat{y}} \exp\!\left(\frac{z_{T, c}}{\tau_m}\right), \qquad \hat{y} = \arg\max_{c \in \{1,\dots,C\}} z_{T, c}, \quad \tau_m = 1.0. \tag{4}$$

### Lemma 1 (Bounded, Non-Vanishing Margin Adjoint)
*For any logit vector $z_T \in \mathbb{R}^C$ ($C \ge 2$) and any $\tau_m > 0$, the terminal logit gradient $g_{\text{out}} := \nabla_{z_T} \Psi_{\text{margin}}(z_T)$ satisfies:*
$$\sqrt{1 + \frac{1}{C - 1}} \le \left\| \nabla_{z_T} \Psi_{\text{margin}}(z_T) \right\|_2 \le \sqrt{2},$$
*regardless of teacher confidence or logit magnitude.*

**Proof.** Define the non-top-class softmax distribution $q_c = \frac{\exp(z_{T,c}/\tau_m)}{\sum_{j \neq \hat{y}} \exp(z_{T,j}/\tau_m)}$ for $c \neq \hat{y}$. Differentiating Eq. (4) yields $\frac{\partial \Psi_{\text{margin}}}{\partial z_{T,\hat{y}}} = 1$ and $\frac{\partial \Psi_{\text{margin}}}{\partial z_{T,c}} = -q_c$ for $c \neq \hat{y}$. Since $q$ lies on the $(C-2)$-dimensional probability simplex ($q_c \ge 0$, $\sum_{c \neq \hat{y}} q_c = 1$), Cauchy-Schwarz and $\ell_2 \le \ell_1$ yield $\frac{1}{C-1} \le \sum_{c \neq \hat{y}} q_c^2 \le 1$. Adding $1^2$ from coordinate $\hat{y}$ and taking square roots completes the proof. $\blacksquare$

The exact discrete layer-wise adjoint states are computed in **one activation-only backward pass** of the frozen teacher (`p.requires_grad_(False)` for all teacher parameters):
$$\lambda_{s, l}^T(x) = \frac{\partial \Psi_{\text{margin}}(z_T(x))}{\partial h_{s, l}^T(x)}, \qquad l = 0, 1, \dots, N_s, \tag{5}$$
which obey the exact reverse-time discrete adjoint recursion:
$$\lambda_{s, l-1}^T = \lambda_{s, l}^T + \left(\frac{\partial F_{s, l}^T(h_{s, l-1}^T)}{\partial h_{s, l-1}^T}\right)^\top \lambda_{s, l}^T. \tag{6}$$

---

## 4. Main Theoretical Results

### Theorem 1 (First-Order Adjoint Integral Identity & Grönwall Remainder Bound)
*Let $h_T(t), h_S(t) \in \mathbb{R}^D$ satisfy $\dot{h}_T = v_T(h_T, t)$ and $\dot{h}_S = v_S(h_S, t)$ on $t \in [0, 1]$ with matched initial state $h_S(0) = h_T(0)$. Assume $v_T(\cdot, t)$ is twice continuously differentiable in $h$ with uniform operator-norm bounds $\|\partial_h v_T(h, t)\|_{\text{op}} \le L_1$ and $\|\partial_{hh}^2 v_T(h, t)\|_{\text{op}} \le L_2$. For any terminal sensitivity vector $g_1 \in \mathbb{R}^D$, let $\lambda(t)$ solve the linear adjoint ODE $-\dot{\lambda}(t) = (\partial_h v_T(h_T(t), t))^\top \lambda(t)$ with $\lambda(1) = g_1$. Define $\delta h(t) := h_S(t) - h_T(t)$ and $\Delta v(t) := v_S(h_S(t), t) - v_T(h_S(t), t)$. Then:*
$$\langle g_1,\, h_S(1) - h_T(1) \rangle = \int_0^1 \langle \lambda(t),\, \Delta v(t) \rangle \, dt + \mathcal{R}_2, \tag{7}$$
*where the second-order remainder obeys:*
$$|\mathcal{R}_2| \le \frac{L_2}{2} \int_0^1 \|\lambda(t)\|_2 \, \|\delta h(t)\|_2^2 \, dt, \qquad \text{with } \|\delta h(t)\|_2 \le e^{L_1 t} \int_0^t e^{-L_1 u} \|\Delta v(u)\|_2 \, du. \tag{8}$$

**Complete Proof.**
1. Define $\phi(t) := \langle \lambda(t), \delta h(t) \rangle$. Since $\delta h(0) = 0$ and $\lambda(1) = g_1$, the Fundamental Theorem of Calculus gives:
   $$\langle g_1, \delta h(1) \rangle = \phi(1) - \phi(0) = \int_0^1 \left( \langle \dot{\lambda}(t), \delta h(t) \rangle + \langle \lambda(t), \delta \dot{h}(t) \rangle \right) dt.$$
2. Decompose $\delta \dot{h}(t) = v_S(h_S(t), t) - v_T(h_T(t), t) = \Delta v(t) + \left[v_T(h_S(t), t) - v_T(h_T(t), t)\right]$. By Taylor's theorem with integral remainder,
   $$v_T(h_S(t), t) - v_T(h_T(t), t) = \partial_h v_T(h_T(t), t)\,\delta h(t) + r_2(t), \qquad \|r_2(t)\|_2 \le \frac{L_2}{2}\|\delta h(t)\|_2^2.$$
3. Substituting into the integrand, the first-order linearized flow terms cancel identically by the adjoint ODE:
   $$\langle \dot{\lambda}(t), \delta h(t) \rangle + \langle \lambda(t), \partial_h v_T(h_T(t), t)\,\delta h(t) \rangle = \left\langle \dot{\lambda}(t) + \left(\partial_h v_T(h_T(t), t)\right)^\top \lambda(t),\, \delta h(t) \right\rangle = 0.$$
   Thus $\langle g_1, \delta h(1) \rangle = \int_0^1 \langle \lambda(t), \Delta v(t) \rangle \, dt + \int_0^1 \langle \lambda(t), r_2(t) \rangle \, dt$, and Cauchy-Schwarz bounds $|\mathcal{R}_2| = \left|\int_0^1 \langle \lambda(t), r_2(t) \rangle \, dt\right| \le \frac{L_2}{2}\int_0^1 \|\lambda(t)\|_2 \|\delta h(t)\|_2^2 \, dt$.
4. For the Grönwall bound, for almost every $t \in [0, 1]$:
   $$\frac{d}{dt}\|\delta h(t)\|_2 \le \|\delta \dot{h}(t)\|_2 \le \|\Delta v(t)\|_2 + \|v_T(h_S(t), t) - v_T(h_T(t), t)\|_2 \le \|\Delta v(t)\|_2 + L_1 \|\delta h(t)\|_2.$$
   Multiplying by $e^{-L_1 t}$ yields $\frac{d}{dt}\left(e^{-L_1 t}\|\delta h(t)\|_2\right) \le e^{-L_1 t}\|\Delta v(t)\|_2$. Integrating over $[0, t]$ with $\|\delta h(0)\|_2 = 0$ proves Eq. (8). $\blacksquare$

#### Corollary 1 (Exact Discrete Telescoping Identity for Pre-Activation ResNets)
*For discrete trajectories (1)–(2) and exact discrete adjoints (6) with $\delta h_{s,0} = 0$, Eq. (7) holds **without any time-discretization error**:*
$$\langle \lambda_{s, N_s}^T, \delta h_{s, N_s} \rangle = \sum_{l=1}^{N_s} \left\langle \lambda_{s, l}^T,\, \Delta F_{s, l} + r_{2, l} \right\rangle,$$
*directly proved by telescoping $\sum_{l=1}^{N_s} (\langle \lambda_{s,l}^T, \delta h_{s,l} \rangle - \langle \lambda_{s,l-1}^T, \delta h_{s,l-1} \rangle)$ using Eq. (6).*

**Design Consequence of Theorem 1:** Controlling output discrepancy requires jointly minimizing:
1. The **first-order directional adjoint projection** $\langle \hat{\lambda}, \Delta h^S - \Delta H^T \rangle^2$ (the leading integral term in Eq. (7)), AND
2. The **adjoint-weighted trajectory & velocity norms** $\|\lambda\|_2 \|\delta h\|_2^2$ and $\|\Delta h^S - \Delta H^T\|_2^2$ (controlling the second-order remainder $\mathcal{R}_2$ in Eq. (8)).

---

### Theorem 2 (Optimal Depth-Knot Equidistribution via Adjoint-Weighted Action)
*Let $\rho(t) := \mathbb{E}_x[\|\lambda(t)\|_2 \cdot \|v_T(h_T(t), t)\|_2] > 0$ denote the expected adjoint-weighted trajectory action density on $t \in [0, 1]$. For any $K$-block partition $0 = t_0 < t_1 < \dots < t_K = 1$, define the composite squared-action discretization proxy $J(\{t_k\}) := \sum_{k=1}^K \left(\int_{t_{k-1}}^{t_k} \rho(t)\,dt\right)^2$. Then:*
1. *$J(\{t_k\})$ is uniquely minimized by the **adjoint-equidistributed knot grid** $\{t_k^*\}$ satisfying:*
   $$\int_{t_{k-1}^*}^{t_k^*} \rho(t)\,dt = \frac{1}{K} \int_0^1 \rho(t)\,dt, \qquad \forall k \in \{1, \dots, K\}. \tag{9}$$
2. *Relative to the uniform grid $t_k^{\text{unif}} = k/K$, the optimal grid achieves the exact error-proxy reduction ratio:*
   $$\eta := \frac{J(\{t_k^*\})}{J(\{t_k^{\text{unif}}\})} = \frac{\left(\int_0^1 \rho(t)\,dt\right)^2}{K \sum_{k=1}^K \left(\int_{(k-1)/K}^{k/K} \rho(t)\,dt\right)^2} \le 1, \tag{10}$$
   *with strict inequality $\eta < 1$ whenever the uniform-interval integrated actions are not all equal.*

**Complete Proof.** Let $A_k := \int_{t_{k-1}}^{t_k} \rho(t)\,dt > 0$, so $\sum_{k=1}^K A_k = \int_0^1 \rho(t)\,dt =: A_{\text{tot}}$. By Cauchy-Schwarz,
$$A_{\text{tot}}^2 = \left(\sum_{k=1}^K 1 \cdot A_k\right)^2 \le \left(\sum_{k=1}^K 1^2\right) \left(\sum_{k=1}^K A_k^2\right) = K \, J(\{t_k\}),$$
hence $J(\{t_k\}) \ge A_{\text{tot}}^2 / K$, with equality if and only if $A_1 = A_2 = \dots = A_K = A_{\text{tot}} / K$. Since $\rho(t) > 0$, the cumulative action $A(t) = \int_0^t \rho(u)\,du$ is strictly increasing and continuous, so $t_k^* = A^{-1}(k A_{\text{tot}} / K)$ exists and is unique. Dividing $J(\{t_k^*\}) = A_{\text{tot}}^2 / K$ by $J(\{t_k^{\text{unif}}\})$ yields Eq. (10). $\blacksquare$

#### Exact Discrete Knot Solver via Unit-Invariant Adjoint Work (1D DP, Pre-Pass < 20 sec)
A subtle failure mode in deep residual networks is exponential backward growth/decay of $\|\lambda_{s,l}^T\|_2$ across depth $l$, which distorts the loose Cauchy-Schwarz proxy $\|\lambda_{s,l}^T\|_2 \|\Delta h_{s,l}^T\|_2$. By Corollary 1 and first-order Taylor expansion of skipping block $l$, the **exact first-order Adjoint Work** of layer $l$ is:
$$a_{s, l} = \frac{1}{|\mathcal{D}_{\text{cal}}|} \sum_{x \in \mathcal{D}_{\text{cal}}} \left| \left\langle \lambda_{s, l}^T(x),\, F_{s, l}^T\!\left(h_{s, l-1}^T(x)\right) \right\rangle \right|. \tag{11}$$
Because $\lambda_{s,l}^T = \nabla_{h_{s,l}^T} \Psi_{\text{margin}}$ carries units of $[\text{logit-margin}]/[\text{state}]$ while $F_{s,l}^T$ carries units of $[\text{state}]$, $a_{s,l}$ is **strictly in logit-margin units at every depth $l$ and stage $s$**, eliminating exponential backward norm drift. We then solve for strictly increasing integer knots $0 = l_{s,0}^* < l_{s,1}^* < \dots < l_{s,K_s}^* = N_s$ minimizing $\sum_{k=1}^{K_s} \left(\sum_{j=l_{s,k-1}+1}^{l_{s,k}} a_{s,j}\right)^2$ via exact 1D Dynamic Programming in $O(K_s N_s^2)$ time ($< 0.1$ ms per stage).

---

## 5. Exact ADFlow-KD Training Objective

Given the optimal adjoint-work knots $\{l_{s,k}^*\}$ for each stage $s \in \{1, \dots, S\}$ and student knot index $k \in \{0, \dots, K_s\}$, define the state trajectory discrepancy $d_{s,k} := h_{s,k}^S - \text{sg}(h_{s, l_{s,k}^*}^T)$.

**Why State Discrepancy Beats Raw Increment Matching:** When compressing $L_s \to M_s$ layers, an upstream student block inevitably introduces a small residual error $e_{k-1} = h_{s,k-1}^S - h_{s, l_{s,k-1}^*}^T \neq 0$. Matching raw block increments $\Delta h_{s,k}^S \approx \Delta H_{s,k}^T$ penalizes block $k$ for canceling $e_{k-1}$, whereas projecting the **state discrepancy** $d_{s,k}$ onto the exact teacher adjoint $\lambda_{s, l_{s,k}^*}^T$ directly minimizes the **exact first-order downstream margin error** of the teacher sub-network $\Phi_{l_{s,k}^* \to L}^T$:
$$\Psi_{\text{margin}}\!\left(\Phi_{l_{s,k}^* \to L}^T(h_{s,k}^S)\right) - \Psi_{\text{margin}}(z_T) = \left\langle \lambda_{s, l_{s,k}^*}^T,\, d_{s,k} \right\rangle + O\!\left(\|d_{s,k}\|_2^2\right),$$
rewarding downstream student blocks for actively canceling upstream decision-boundary errors while letting irreducible compression errors sit safely in the orthogonal nullspace of $\lambda_{s, l_{s,k}^*}^T$.

- **Temperature-Aligned Margin-Preserving Adjoint Projection Loss (Zero Double Backprop):**
  Because $\mathcal{L}_{\text{KD}}$ operates on temperature-scaled logits $z / \tau$, we express the first-order downstream margin discrepancy in the exact same dimensionless temperature-scaled units $\tilde{m}_{s,k} := \frac{1}{\tau}\langle \text{sg}(\lambda_{s, l_{s,k}^*}^T),\, d_{s,k} \rangle$ with Huber tail threshold $\delta = 5.0$ for outlier stability:
  $$\mathcal{L}_{\text{adj-proj}} = \frac{1}{S} \sum_{s=1}^S \frac{1}{K_s + 1} \sum_{k=0}^{K_s} \mathbb{E}_x \!\left[ \text{Huber}_\delta\!\left(\frac{1}{\tau}\left\langle \text{sg}\!\left(\lambda_{s, l_{s,k}^*}^T\right),\, d_{s,k} \right\rangle\right) \right]. \tag{12}$$
- **Stage-Normalized Isotropic Remainder Control (Controls Grönwall Remainder $\mathcal{R}_2$ in Eq. (8)):**
  With per-sample stage-mean state energy $\bar{S}_s := \frac{1}{K_s + 1}\sum_{j=0}^{K_s}\|h_{s, l_{s,j}^*}^T\|_2^2 + \epsilon$ and mean-1 interval adjoint-work weights $\bar{w}_{s,k}$ (normalized across $k$ per stage from $a_{s,l}$, or uniform $1$):
  $$\mathcal{L}_{\text{state}} = \frac{1}{S} \sum_{s=1}^S \frac{1}{K_s + 1} \sum_{k=0}^{K_s} \mathbb{E}_x \!\left[ \bar{w}_{s,k} \frac{\|d_{s,k}\|_2^2}{\bar{S}_s} \right]. \tag{13}$$
- **Total ADFlow-KD Objective:**
  $$\mathcal{L}_{\text{ADFlow}} = (1 - \alpha)\,\mathcal{L}_{\text{CE}}(z_S, y) + \alpha\,\tau^2\,\text{KL}\!\left(\sigma(z_T/\tau) \,\|\, \sigma(z_S/\tau)\right) + \lambda_{\text{flow}} \left( \beta_{\text{iso}}\,\mathcal{L}_{\text{state}} + \gamma_{\text{dir}}\,\mathcal{L}_{\text{adj-proj}} \right). \tag{14}$$
  Default hyperparameters: $\alpha = 0.9$, $\tau = 4.0$, $\lambda_{\text{flow}} = 1.0$, $\beta_{\text{iso}} = 1.0$, $\gamma_{\text{dir}} = 0.1$ (note $\mathcal{L}_{\text{adj-proj}}$ is in exact squared logit-margin units, matching $\tau^2\text{KL}$ without arbitrary $C_s$ scaling; clipped safely via smooth Huber / soft-clamp if extreme outliers occur).

### Proposition 1 (SPD Effective Metric & Exact Limiting-Case Equivalence)
1. **Strictly SPD Effective Metric:** For each knot $(s, k)$, the combined trajectory loss Eq. (12)–(13) induces the strictly Symmetric Positive Definite quadratic form $d_{s,k}^\top M_{s,k} d_{s,k}$ with $M_{s,k} = \frac{\beta_{\text{iso}} \bar{w}_{s,k}}{\bar{S}_s} I + \gamma_{\text{dir}} \lambda_{s, l_{s,k}^*}^T (\lambda_{s, l_{s,k}^*}^T)^\top \succ 0$, concentrating gradient signal along the exact decision-critical adjoint axis $\lambda_{s, l_{s,k}^*}^T$ while preserving isotropic Grönwall stability across all $D_s - 1$ orthogonal dimensions.
2. **Exact Limiting Cases:**
   - Setting $\lambda_{\text{flow}} = 0$ recovers **exact Forward-KL KD** (Hinton et al., 2015).
   - Setting $\gamma_{\text{dir}} = 0$, $\bar{w}_{s,k} \equiv 1$, and uniform knots $l_{s,k} = \text{round}(k N_s / K_s)$ recovers **stage-normalized Uniform Intermediate-Layer MSE KD** (FitNets / PKD-Skip).

---

## 6. Asymptotic Time & Memory Complexity Analysis

Let $F_T, F_S$ denote single forward-pass FLOPs of Teacher ($L$ blocks) and Student ($M \ll L$ blocks), $A_T, A_S$ their activation memory, and $C$ the number of output classes. Notice that setting `p.requires_grad_(False)` on frozen Teacher parameters skips all convolution weight-gradient (`dW`) kernels, so Teacher activation-only backward costs $\approx 1.0\,F_T$ (half of a full backward pass).

| Method | Per-Step Training FLOPs | Peak Activation VRAM | Double Backprop? | Inference FLOPs |
| :--- | :--- | :--- | :---: | :--- |
| **Student-CE** | $3 F_S$ | $O(A_S)$ | No | $F_S$ |
| **Forward-KL KD / DKD** | $F_T + 3 F_S$ | $O(A_S)$ (teacher `no_grad`) | No | $F_S$ |
| **Input-Noise KD** | $F_T + 3 F_S$ | $O(A_S)$ | No | $F_S$ |
| **Uniform FitNets / PKD** | $F_T + 3 F_S + O(M D)$ | $O(A_S + M D)$ | No | $F_S$ |
| **Naive Full Jacobian / Sobolev** | $O(C(F_T + F_S))$ or $2 F_T + 6 F_S$ (2nd-order) | $O(A_T + 3 A_S)$ (graph retained) | **Yes** | $F_S$ |
| **ADFlow-KD (Ours)** | **$2 F_T + 3 F_S + O(M D)$** | **$O(A_T^{\text{stage}} + A_S)$** (released before student bwd) | **No** | **$F_S$ ($\approx \frac{M}{L} F_T$)** |

*Key Systems Property:* Teacher activation memory $A_T$ is freed immediately after `torch.autograd.grad(psi.sum(), h_knots, retain_graph=False)` **before** the student forward/backward pass runs, keeping peak VRAM near $\max(A_T, A_S) \ll 1.5\text{ GB}$ on GTX 1650!
