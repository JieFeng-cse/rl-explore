# Mathematical & 8-GPU Experimental Blueprint: Learning from Interaction Beyond Markov, Bellman, and Policy Gradients

> [!IMPORTANT]
> **Objective:** Discover which foundational assumptions are truly necessary to learn optimal continuous control from pure online interaction (zero demonstrations, 1 model per task), and build a new interaction-learning paradigm that outperforms tuned **SOTA PPO (+ GAE)** on **both sample efficiency and final asymptotic return** across an 8-task diagnostic benchmark (with **SAC** included as a modern off-policy Bellman reference).

---

## 1. Scientific Setup & Anti-Confounding Protocol

1. **Pure Online Per-Task Regime:** Zero expert demonstrations, zero reward shaping tweaks, identical raw observation/action spaces and environment step budgets across all algorithms.
2. **Equal Environment-Interaction Budget:**
   - Standard tasks (`T3–T8`): **`500,000` environment steps** per run.
   - High-DoF 3D locomotion (`T1–T2`): **`1,000,000` environment steps** per run.
   -Note: Because PPO is on-policy and benefits from parallelized environment steps, we compare **both** at equal total environment transitions (`500k` / `1M`) **and** additionally run PPO out to `5M` steps as an "asymptotic PPO ceiling" reference to verify whether our `500k–1M` agents surpass even `5M`-step PPO.
3. **Single Fixed Hyperparameter Config per Algorithm:** No per-task hyperparameter tuning on test seeds (mirrors `TD-MPC2` / `DreamerV3` strictness).
4. **Statistical Rigor:** **5 independent seeds** (`0, 1, 2, 3, 4`) per `(algorithm, task)` pair; deterministic evaluation every `25k` env steps over `20` episodes; reporting **IQM (Interquartile Mean)**, **Mean ± 95% Bootstrap CI**, **Normalized Score**, **Area Under Learning Curve (AULC)**, and **Sample-Efficiency Speedup Ratio** (env steps needed to match PPO's final return).

---

## 2. The 8-Task Diagnostic Suite (1 Task Domain Family per Pair of GPUs)

All 8 tasks run natively on Python 3.12 + MuJoCo 4.1 (`gymnasium`, `dm_control`, `metaworld`) and isolate specific theoretical failure modes of the **Markov + Bellman + Policy Gradient** triad:

| ID | Task | Suite | $(d_o, d_a)$ | Orthodox Pillar Stress-Tested | Why PPO / Bellman Struggles |
| :- | :--- | :--- | :---: | :--- | :--- |
| **T1** | `Humanoid-v5` | MuJoCo | `(348, 17)` | **Pillar 3 (PG $O(d_a)$ Variance)** & Bimodal Crash | 17-D scalar REINFORCE directional blindness; MSE critic blurs fall cliff. |
| **T2** | `dog-walk` (or `humanoid-run`) | DMControl | `(223, 38)` / `(67, 21)` | **Pillar 3 (High-DoF Action Dimension)** | Very high $d_a$ articulated control; scalar PG noise scales as $O(d_a)$. |
| **T3** | `pick-place-v2` | Meta-World | `(39, 4)` | **Pillar 1 (White-Noise Jitter)** & Contact Phases | Step-wise Gaussian noise drops grasped object; multi-stage contact shift. |
| **T4** | `peg-insert-side-v2` | Meta-World | `(39, 4)` | **Pillars 2 & 3 (Stiff Contact Discontinuities)** | Sharp bimodal contact geometry; unsmoothed physics breaks naive gradients. |
| **T5** | `acrobot-swingup_sparse` (or `cartpole-swingup_sparse`) | DMControl | `(6, 1)` | **Pillar 2 (Bellman Horizon Decay)** | Zero reward outside upright goal; 1-step TD takes ages to bridge pumping phase. |
| **T6** | `Hopper-Delayed50` | Controlled Probe | `(11, 3)` | **Pillar 2 (Pure Credit Assignment Probe)** | Exact `Hopper-v5` physics, but rewards bundled & emitted only every $50$ steps ($r=0$ otherwise). Isolates multi-step credit without changing dynamics. |
| **T7** | `Walker2d-PosOnly` | Controlled Probe | `(8, 6)` | **Pillar 1 (Strict Non-Markovian Partial Obs)** | Velocities `qvel` masked out + small sensor noise; pointwise Markov policies $\pi(o_t)$ are theoretically suboptimal without causal history. |
| **T8** | `HalfCheetah-LatentPhys` | Controlled Probe | `(17, 6)` | **Pillar 1 (Hidden Physics + 2-Step Action Delay)** | Randomized body mass, friction, actuator gain, and 2-step action queue latency per episode; tests online causal predictive state identification. |

---

## 3. Baselines & The 3 Radical Non-Bellman / Non-PG Candidate Paradigms

### Baselines
- **`B1: PPO+GAE` (Orthodox Reference):** Pointwise state $o_t$ (plus a frame-stacked `PPO-Stack4` control on `T7–T8` for fairness), running obs/value normalization, GAE($\gamma=0.99, \lambda=0.95$), scalar MSE critic, clipped score-function PG.
- **`B2: SAC` (Modern Off-Policy Bellman Reference):** Twin 1-step Bellman MSE $Q$-critics, target networks, automatic entropy tuning, SimBa-normalized MLPs. (Tests what happens when score-function PG is replaced by critic $\nabla_a Q$, *while keeping* Markov states and 1-step Bellman TD bootstrapping).

---

### Shared Foundation Across All 3 New Paradigms: *Causal Predictive State* (Replacing Pillar 1)
Instead of assuming $o_t$ is Markovian, all 3 new paradigms ingest a causal interaction window $h_t = (o_{t-W+1:t}, a_{t-W+1:t-1})$ ($W=8$) via a lightweight **SimBa-normalized Causal Encoder** $z_t = E_\psi(h_t) \in \mathbb{S}^{d_z - 1}$ (hyperspherically normalized latent state to prevent rank collapse).
- Trained continuously on *all* replay buffer interactions via **stationary self-supervised multi-step physics prediction** ($K=8$ steps):
  $$\mathcal{L}_{\text{world}}(\psi) = \sum_{k=0}^{K-1} \lambda^k \Big( \underbrace{-\log p_\psi(\text{sg}(E_{\bar\psi}(h_{t+k+1})) \mid \hat{z}_{t+k}, a_{t+k})}_{\text{Cosine / SimSiam Latent Dynamics}} + \underbrace{\text{CE}_{\text{HL-Gauss}}(\hat{r}_\psi(\hat{z}_{t+k}, a_{t+k}), r_{t+k})}_{\text{Categorical Reward Prediction}} + \underbrace{\|\hat{\Delta o}_\psi(\hat{z}_{t+k}, a_{t+k}) - \Delta o_{t+k}\|_2^2}_{\text{Kinematic Auxiliary Anchor}} \Big)$$
- **Zero Bellman bootstrapping** appears anywhere in $\mathcal{L}_{\text{world}}(\psi)$: every target $(h_{t+k+1}, r_{t+k}, \Delta o_{t+k})$ is a **stationary, ground-truth physical observation**.

```mermaid
flowchart TD
    H["Causal Interaction Window h_t = (o_{t-W+1:t}, a_{t-W+1:t-1})"] --> E["SimBa Hyperspherical Causal Encoder z_t ∈ S^{d-1}"]
    E --> P1["Paradigm 1 (LHP): Smooth Ensemble Dynamics + Optimistic Multi-Horizon Return + First-Order Vector ∇_a J"]
    E --> P2["Paradigm 2 (CMF): Realized Return Episodic Memory (0 TD) + Action-Chunk Search → 1-Step Flow Distillation"]
    E --> P3["Paradigm 3 (HCA-Flow): Hindsight Inverse-Causal Coordinate Attribution ρ_d + Outcome-Weighted Transport"]
```

---

### Paradigm 1 (`LHP`): *Log-Horizon / Upper-Envelope Pathwise World Control*
**Core Idea:** Replace scalar $O(d_a)$-variance Policy Gradient with **first-order vector pathwise gradients through a smooth regularized dynamics ensemble**, and replace 1-step Bellman TD with **truncated multi-step physical rollout + optimistic upper-expectile empirical return**.

1. **Bellman-Free / Reduced-Recursion Tail Value $\hat{U}_\phi(z)$:**
   - Instead of 1-step semi-gradient TD ($V(s_t) \leftarrow r_t + \gamma V(s_{t+1})$), compute actual realized $N$-step empirical segments $G_{t:t+N} = \sum_{j=0}^{N-1} \gamma^j r_{t+j}$ ($N=32$) and full realized returns $G_t^{\text{real}}$ from a recency-stratified buffer, and train a **Categorical Distributional Expectile / Soft-Upper-Envelope Predictor** $\hat{U}_\phi(z_t)$ using **asymmetric expectile / advantage-weighted HL-Gauss cross-entropy** ($\tau \in [0.7, 0.85]$) so $\hat{U}_\phi(z_t)$ tracks the **upper envelope of physically realized returns** from $z_t$ without 1-step Bellman target drift! *(In Stage 2 ablations, we also compare `0-recursion` empirical envelope vs. `dyadic log2(H)` 2-level composition vs. `1-step TD`).*
2. **Vector Pathwise Policy Update (Zero Score-Function PG):**
   - Unroll $\pi_\theta(a \mid z)$ differentiably for $K=8$ steps through an ensemble of $M=3$ smooth SimBa dynamics heads $\{F_{\psi_m}\}_{m=1}^M$:
     $$\mathcal{J}_{\text{LHP}}(\theta) = \mathbb{E}_{h_t \sim \mathcal{D}} \left[ \frac{1}{M}\sum_{m=1}^M \left( \sum_{k=0}^{K-1} \gamma^k \hat{r}_{\psi_m}(\hat{z}_{t+k}^{(m)}, \hat{a}_{t+k}) + \gamma^K \hat{U}_\phi(\hat{z}_{t+K}^{(m)}) \right) - \beta_{\text{ep}} \sum_{k=1}^K \text{Var}_m(\hat{z}_{t+k}^{(m)}) + \alpha \mathcal{H}(\pi_\theta(\cdot \mid \hat{z}_{t})) \right]$$
   - **Why it beats PPO:** $\nabla_{a_t} \mathcal{J}_{\text{LHP}} \in \mathbb{R}^{d_a}$ gives **exact coordinate-wise directional derivatives** on *all* off-policy states, while the epistemic variance penalty $-\beta_{\text{ep}} \text{Var}_m(\hat{z})$ prevents exploiting out-of-distribution model hallucinations, and temporally correlated Ornstein-Uhlenbeck / Pink-noise exploration replaces white noise during environment rollout.

---

### Paradigm 2 (`CMF`): *Causal Episodic Memory & Action-Chunk Flow Control* (100% Bellman-Free, 100% PG-Free, 0 BPTT)
**Core Idea:** Eliminate *both* neural value bootstrapping *and* gradient backpropagation through dynamics/critics. Evaluate states via **non-parametric optimistic cross-attention over physically realized episodic returns**, search over **temporally coherent action chunks**, and update the policy purely via **supervised Flow Matching**.

1. **Action Chunks ($C=4$ steps):** Policy generates coherent macro-actions $A_t = (a_t, \dots, a_{t+C-1}) \in \mathbb{R}^{C \times d_a}$ executed via receding-horizon exponential blending.
2. **100% Bellman-Free Non-Parametric Episodic Return Memory $\mathcal{M}$:**
   - Store up to $M = 65{,}536$ completed transition anchors $(z_i, G_i^{\text{real}}) \in \mathbb{S}^{d_z-1} \times \mathbb{R}$ where $G_i^{\text{real}} = \sum_{l \ge 0} \gamma^l r_{t_i + l}$ is the **exact realized discounted return** (zero bootstrapping!).
   - Query value via fast GPU matrix-multiply cosine top-$k$ retrieval ($k=64$) with **soft-optimistic Boltzmann tilting** ($\beta > 0$):
     $$\hat{V}_{\mathcal{M}}(z) = \sum_{i \in \mathcal{N}_k(z)} w_i(z)\, G_i^{\text{real}}, \qquad w_i(z) = \frac{\exp\!\big(\kappa \langle z, z_i \rangle + \beta \tilde{G}_i^{\text{real}}\big)}{\sum_{j \in \mathcal{N}_k(z)} \exp\!\big(\kappa \langle z, z_j \rangle + \beta \tilde{G}_j^{\text{real}}\big)}$$
   - **Key Mathematical Property:** Bounded strictly by physically realized returns ($\min_i G_i^{\text{real}} \le \hat{V}_{\mathcal{M}}(z) \le \max_i G_i^{\text{real}}$ $\implies$ **overestimation divergence is mathematically impossible**), updates in **$O(1)$ zero gradient steps** the instant a new trajectory succeeds, and has **zero semi-gradient plasticity loss**!
3. **Counterfactual Chunk Improvement + One-Step Flow Distillation (Zero PG):**
   - Using a direct chunk-jump predictor $(\hat{z}_{t+C}, \hat{R}_{t:t+C}) = F_\psi^{\text{chunk}}(z_t, A_t)$, sample $N=32$ candidate chunks around the policy prior for batch states $z_t \sim \mathcal{D}$, score each by $\mathcal{S}(z_t, A^{(n)}) = \hat{R}_{t:t+C} + \gamma^C \hat{V}_{\mathcal{M}}(\hat{z}_{t+C})$, form the improved target chunk $A_t^+ = \sum_n \text{softmax}(\eta \mathcal{S}_n) A^{(n)}$, and train:
     - Teacher velocity field $v_\theta(A_\tau, \tau \mid z_t)$ via **Conditional Flow Matching** toward $A_t^+$, plus a **1-step distilled execution policy** $\pi_\xi(z_t, \epsilon)$ (FQL-style) for instant single-forward-pass rollout!

---

### Paradigm 3 (`HCA-Transport`): *Hindsight Causal Attribution & Direct Outcome Transport*
**Core Idea:** Flip forward foresight into **backward hindsight causal attribution**. Instead of propagating value backward step-by-step via Bellman, measure *which past action dimensions actually caused high-return future states* and regress the policy selectively onto those causally responsible coordinates.

1. **Multi-Horizon Hindsight Inverse Dynamics:**
   - On replay pairs $(z_t, a_t, z_{t+\Delta})$ across horizons $\Delta \in \{1, 2, 4, 8, 16\}$, train factorized Gaussian hindsight posterior $q_\omega(a_t \mid z_t, z_{t+\Delta}, \Delta) = \prod_{d=1}^{d_a} \mathcal{N}(\mu_{\omega,d}, \sigma_{\omega,d}^2)$ and marginal behavior prior $p_\omega(a_t \mid z_t) = \prod_{d=1}^{d_a} \mathcal{N}(\bar\mu_{\omega,d}, \bar\sigma_{\omega,d}^2)$.
   - Define **per-coordinate causal responsibility weight** $c_{t,d}(\Delta) = \text{KL}\!\big(q_{\omega,d}(\cdot \mid z_t, z_{t+\Delta}, \Delta) \,\|\, p_{\omega,d}(\cdot \mid z_t)\big)$: if coordinate $d$ had no causal influence on reaching $z_{t+\Delta}$, $c_{t,d} = 0$!
2. **Bellman-Free Empirical Multi-Horizon Advantage + Coordinate-Selective Policy Transport:**
   - Compute empirical non-bootstrapped baseline return $\bar{V}(z_t)$ from realized trajectories, form positive empirical outcome advantage $A_t^{\text{emp}} = G_t^{\text{real}} - \bar{V}(z_t)$, and update policy $\pi_\theta(a \mid z_t)$ via **causally gated hindsight likelihood / regression**:
     $$\mathcal{L}_{\text{HCA}}(\theta) = -\mathbb{E}_{(z_t, a_t, z_{t+\Delta}, G_t^{\text{real}}) \sim \mathcal{D}} \left[ \exp\!\left(\frac{A_t^{\text{emp}}}{\tau}\right)_{\text{clip}} \sum_{d=1}^{d_a} \tilde{c}_{t,d}(\Delta) \log \pi_{\theta, d}\!\big(\hat{a}_{t,d}^{\text{hindsight}} \mid z_t\big) \right]$$
   - Where $\hat{a}_{t,d}^{\text{hindsight}} = \mu_{\omega,d}(z_t, z_{t+\Delta}, \Delta)$ denoises single-sample exploration noise $a_t$ into the **expected causal action** that achieved $z_{t+\Delta}$, while coordinates with low causal responsibility ($\tilde{c}_{t,d} \approx 0$) retain high exploration entropy instead of overfitting random coincidences!

---

## 4. Orthogonal Ablation Matrix: Isolating Necessary Assumptions

Once the 3-paradigm tournament identifies the strongest mechanisms on a fast 4-task screening subset (`T1 Humanoid`, `T3 Meta-World Pick-Place`, `T6 Hopper-Delayed50`, `T7 Walker2d-PosOnly`), we run the **Necessity Ablation Grid** (swapping *exactly one* pillar at a time while holding architecture size & replay ratio constant):

| Experiment ID | Pillar 1: State & Action Structure | Pillar 2: Long-Horizon Credit / Value | Pillar 3: Policy Update Operator | Exact Hypothesis Tested |
| :--- | :--- | :--- | :--- | :--- |
| **`A0` (`PPO+GAE`)** | Markov $o_t$ + Step White Noise | GAE ($\lambda=0.95$) + Scalar MSE $V$ | Clipped Score-Fn PG (On-policy) | Orthodox baseline |
| **`A1` (History Only)** | **Causal Predictive $z_t$ + Pink/Chunk** | GAE + Scalar MSE $V$ | Clipped Score-Fn PG | Does breaking Markovianity alone rescue PPO? |
| **`A2` (Distributional TD)** | Causal Predictive $z_t$ | **1-Step Bellman HL-Gauss $Q$** | Critic Pathwise $\nabla_a Q$ (SAC-like) | How much comes from off-policy + HL-Gauss *with* 1-step Bellman? |
| **`A3` (Dyadic $\log_2 H$)** | Causal Predictive $z_t$ | **$\log_2 H$ Multi-Horizon Composition** | World Pathwise $\nabla_a \mathcal{J}$ | Does reducing Bellman depth $H \to \log_2 H$ cure horizon decay? |
| **`A4` (Zero-TD Memory)** | Causal Predictive $z_t$ | **0-TD Realized Episodic Memory $\hat{V}_{\mathcal{M}}$** | World Pathwise / Chunk Flow | Is **any** Bellman bootstrapping necessary at all? |
| **`A5` (Update Swap)** | Causal Predictive $z_t$ | Best Credit Estimator from `A2–A4` | **Score-Fn PG vs. Pathwise $\nabla_a$ vs. Flow vs. HCA** | Under *identical* state & credit, which policy update dominates? |

---

## 5. 8-GPU Execution Plan (`8× RTX PRO 6000 Blackwell, 96 GB VRAM Each`)

All code, configs, logs, checkpoints, plots, and final paper-grade report will live cleanly inside `/data/jiefeng/agent-exploration/rl/`:

```text
/data/jiefeng/agent-exploration/rl/
├── deep_research_rl_paradigms.md      # Phase 0: Theoretical audit & literature synthesis
├── experimental_blueprint.md          # Phase 0: Mathematical & experimental plan (this file)
├── .venv/                             # Isolated Python 3.12 + Torch 2.11 cu128 + MuJoCo/DMC/Meta-World
├── src/
│   ├── envs/                          # Unified T1–T8 benchmark wrappers + T6/T7/T8 controlled probes
│   ├── common/                        # SimBa blocks, HL-Gauss categorical loss, causal buffer, pink/chunk noise
│   ├── baselines/                     # Tuned PPO+GAE (+ frame-stack variant) & SimBa-SAC
│   ├── paradigms/
│   │   ├── lhp.py                     # Paradigm 1: Log-Horizon / Upper-Envelope Pathwise World Control
│   │   ├── cmf.py                     # Paradigm 2: Causal Episodic Memory & Action-Chunk Flow Control
│   │   ├── hca_transport.py           # Paradigm 3: Hindsight Causal Attribution & Outcome Transport
│   │   └── unified_agent.py           # Phase 4: Synthesized winner combining validated necessary principles
│   └── eval/                          # Parallel 8-GPU scheduler, bootstrap IQM/CI stats, publication plots
├── results/                           # Raw JSONL learning curves & ablation matrices
└── REPORT.md                          # Final scientific findings, proofs/ablations & learning curves
```

### Staged Execution Schedule (Once Approved)
1. **Phase 1 — Environment & Baseline Calibration:** Build `T1–T8` suite + smoke-test all 8 environments; run **`PPO+GAE`** (`500k/1M` + `5M` ceiling) and **`SAC`** (`500k/1M`) across **all 8 GPUs in parallel (1 task per GPU, 5 seeds)**.
2. **Phase 2 — Parallel 3-Paradigm Tournament & Falsification:** Run **`LHP`**, **`CMF`**, and **`HCA-Transport`** in parallel across the 8 GPUs on the 4-task diagnostic core (`T1, T3, T6, T7`, 3 seeds each); diagnose failure modes, inspect value bias / gradient SNR / causal representation rank, and refine.
3. **Phase 3 — Orthogonal Assumption Ablation (`A0–A5`):** Run the controlled single-factor swaps across the 8 GPUs to produce clean empirical proof of which assumptions are necessary vs. dispensable.
4. **Phase 4 — Unified Paradigm Full 8-Task × 5-Seed Benchmark & Report:** Run the synthesized best non-Bellman/non-PG paradigm (plus top tournament runners-up) across **all 8 tasks × 5 seeds**, generate publication-quality learning curves, sample-efficiency tables, and mechanistic diagnostics in `REPORT.md`.
