# Beyond Markov, Bellman, and Policy Gradients: Rethinking Learning from Interaction

> [!IMPORTANT]
> **Core Thesis:** The three orthodox pillars of Deep RL—**pointwise Markov states**, **1-step Bellman MSE bootstrapping**, and **score-function Policy Gradients (PPO/REINFORCE)**—are mathematical conveniences inherited from 1950s tabular dynamic programming and black-box stochastic approximation. None of the three is strictly necessary to learn optimal behavior from interaction, and each discards massive causal signal per environment step.

---

## 1. First-Principles Audit: What Is Necessary vs. Historical Crutch?

When an agent interacts with an environment, each step produces a rich transition tuple $(o_t, a_t, r_t, o_{t+1})$ inside a causal trajectory $\tau = (o_0, a_0, r_0, \dots, o_T)$. Below is what standard RL assumes, why each assumption bottlenecks learning, and what **minimal assumption** is actually required.

| Orthodox Pillar | What Standard RL Assumes | Fundamental Pathology in Deep RL | Is It Necessary? | Minimal Necessary Principle |
| :--- | :--- | :--- | :---: | :--- |
| **1. Pointwise Markov State** $P(s_{t+1}\mid s_t, a_t)$ | A single observation $s_t$ suffices for dynamics, value, and step-wise independent Gaussian exploration $\epsilon_t \sim \mathcal{N}(0,\sigma^2 I)$. | **1)** Unobserved friction, contacts, latency, and partial views violate Markovianity.<br>**2)** White-noise actions cancel out under physical integration ($\sum \epsilon_t \Delta t \approx 0$).<br>**3)** *Optimal learning/exploration* depends on epistemic history (what has already been tried), which is inherently non-Markovian in $s_t$. | **No** | **Causal Predictive Sufficiency:** Future outcomes cannot depend on future actions, and a finite causal window/latent $z_t = f(o_{\le t}, a_{<t})$ suffices to predict controllable future statistics + temporally coherent action chunks $a_{t:t+K}$. |
| **2. 1-Step Bellman MSE Bootstrapping** $V(s_t) \leftarrow r_t + \gamma V(s_{t+1})$ | Credit across horizon $H=(1-\gamma)^{-1}$ should propagate 1 step at a time via semi-gradient MSE regression onto a moving self-target. | **1) $d_s \to 1$ Info Bottleneck:** Discards $d_s$ floats of ground-truth physics ($\Delta s_t$) to regress on 1 non-stationary scalar.<br>**2) Curse of Horizon:** Bootstrapping bias & target drift amplify by $O(H^2)$, causing representation rank collapse & plasticity loss.<br>**3) Mean Collapse:** MSE blurs sharp bimodal stability/crash boundaries. | **No** | **Multi-Step Causal Evaluation:** Any consistent estimator of future trajectory utility—which can be carried by *stationary dynamics prediction*, *dyadic $\log_2 H$ horizon composition*, *distributional classification*, or *non-parametric trajectory memory*. |
| **3. Score-Function Policy Gradient** $\nabla_\theta \log \pi_\theta(a_t\mid s_t)\hat{A}_t$ | Treat dynamics as a black box; scale the log-likelihood of all $d_a$ action dimensions by a single scalar $\hat{A}_t$ on fresh on-policy data only. | **1) $O(d_a)$ Directional Blindness:** A scalar $\hat{A}_t$ cannot tell *which* of $d_a$ joints caused an error 20 steps later.<br>**2) On-Policy Amnesia:** PPO discards $>99\%$ of past interactions outside a narrow KL clip, even though physical laws $P(s'\mid s,a)$ never changed.<br>**3) Future-Action Variance:** Noise from $a_{t+1:T}$ pollutes the gradient at step $t$. | **No** | **Directional Policy Improvement Operator:** Any update moving action distributions toward higher causal utility—via *first-order pathwise gradients* ($\partial \hat{R}/\partial a_t \in \mathbb{R}^{d_a}$), *trajectory optimization + supervised/flow projection*, or *hindsight causal attribution*. |

```mermaid
flowchart LR
    subgraph Orthodox["Orthodox Paradigm (e.g., PPO)"]
        O1["Point State s_t"] --> O2["White-Noise Action a_t"]
        O2 --> O3["Discard Δs_t Physics & Past Data"]
        O3 --> O4["1-Step TD/GAE Scalar MSE V(s)"]
        O4 --> O5["Scalar Score-Fn PG: ∇log π · Â"]
    end

    subgraph Interaction["Interaction-First Paradigm Space"]
        I1["Causal Window / Predictive State z_t"] --> I2["Structured Action Chunk a_{t:t+K}"]
        I2 --> I3["Retain All Off-Policy Transitions (Δs, r)"]
        I3 --> I4["Stationary Dynamics / Log-Horizon / Context Value"]
        I4 --> I5["Vector Pathwise ∇_a J OR Planner-to-Flow Distillation"]
    end
```

---

## 2. Frontier Evidence (2024–2026) & Context of `NewtWM`

### A. What `NewtWM` / `MMBench` Actually Shows (Hansen, Su, Wang)
- **`NewtWM` (`nicklashansen/newt`)** introduces **MMBench**: **200 continuous-control tasks across 10 domains** (*DMControl, DMControl Extended, Meta-World, ManiSkill3, MuJoCo, MiniArcade, Box2D, RoboDesk, OGBench, Continuous Atari*).
- Standard **PPO** fails to scale sample-efficiently across these tasks because of on-policy data waste and black-box scalar policy gradients.
- **Crucial nuance:** `NewtWM` (built on **TD-MPC2**) beats PPO by combining demo pretraining + latent dynamics rollouts + MPPI planning, **yet it still relies on a 1-step Bellman TD critic $Q_\phi(z, a)$ at the rollout boundary and costly zero-order CEM/MPPI sampling at test time** (which degrades in high action dimensions $d_a \gg 30$).

### B. Five Converging Breakthroughs Challenging the Orthodox Triad
1. **Smooth Learned World Models Unlock First-Order Action Gradients (`PWM`, Georgiev & Hansen, ICLR 2025; `SHAC`/`Dreamer`):** Differentiating through *true* rigid-body physics explodes at stiff contacts, **but regularized neural world models naturally smooth contact discontinuities**, yielding low-variance **$d_a$-dimensional pathwise gradients** ($\nabla_\theta J$ via $\partial z_{t+k}/\partial a_t$) that beat both PPO and zero-order MPPI/TD-MPC2 in high-$d_a$ tasks.
2. **Horizon Reduction & Divide-and-Conquer Value Learning (`Park, Eysenbach, Levine 2025–2026`, `StableCRL`):** Proves empirically across $1000\times$ scales that 1-step Bellman recursion is the primary scaling barrier ("Curse of Horizon"). Shortening effective recursion depth via **multi-step / hierarchical / dyadic subgoal composition** unlocks long-horizon scaling.
3. **Stop Regressing Values with MSE (`Farebrother et al., ICML 2024` & `SimBa/SimbaV2 2025`):** Replacing scalar MSE value regression with **categorical cross-entropy (HL-Gauss / Two-Hot)** + hyperspherical/residual normalization (`SimBa`) eliminates value rank collapse and tracks multimodal return distributions.
4. **Generative / Flow Action-Chunk Policies (`Flow Q-Learning / FQL, ICML 2025`):** Replaces unimodal Gaussian step-wise policies + policy gradients with **one-step distilled flow-matching over multimodal actions/chunks**, enabling supervised-style transport updates without iterative test-time diffusion backprop.
5. **Hindsight Credit & Non-Parametric In-Context Value (`HCA`, `UDRL`, In-Context Trajectory Memory):** Conditioning backward on realized outcomes ($p(a_t \mid h_t, \text{outcome})$) or querying an **episodic/context memory of realized multi-step trajectory segments** bypasses semi-gradient target drift entirely.

---

## 3. Four Testable Paradigm Hypotheses to Outperform PPO

Rather than guessing one monolithic replacement, we can test **which orthodox assumption is hurting most** and combine the winners into a new paradigm:

### Hypothesis H1 — *Bellman-Free / Reduced-Bootstrapping Value* (Fixing Pillar 2)
> **Conjecture:** 1-step semi-gradient MSE bootstrapping is unnecessary and actively harmful. Replacing the Bellman critic with **(a) stationary $K$-step self-supervised dynamics rollout + categorical distributional return**, **(b) dyadic $\log_2(H)$ multi-horizon value composition**, or **(c) non-parametric attention/retrieval over recent realized return trajectories** (with importance/dynamics correction) yields faster, drift-free credit assignment.

### Hypothesis H2 — *Vector Pathwise Credit vs. Scalar Policy Gradient* (Fixing Pillar 3 via Smooth Dynamics)
> **Conjecture:** Scalar REINFORCE/PPO gradients ($\nabla \log \pi \cdot \hat{A}_t$) bottleneck continuous control by $O(d_a)$. Learning an online **SimBa-regularized smooth causal world model** on *all* off-policy interactions and updating the policy via **short-horizon first-order pathwise vector gradients** ($\partial \hat{G}_{t:t+K}/\partial a_t$) + epistemic uncertainty regularization will beat PPO by $5\text{–}20\times$ in sample efficiency and higher asymptotic return.

### Hypothesis H3 — *Counterfactual Trajectory Search + Supervised/Flow Distillation* (Zero Policy Gradient, Zero Bellman)
> **Conjecture:** Policy updates do not need gradients of $\log \pi$ or 1-step TD backups at all. Instead: act with **temporally coherent action chunks** $a_{t:t+K}$, generate counterfactual trajectory improvements online using a predictive world/return model, and train the policy purely via **advantage/outcome-weighted flow-matching or KL projection** onto improved chunks.

### Hypothesis H4 — *Hindsight Causal Attribution & Predictive State History* (Fixing Pillars 1 & 3 Together)
> **Conjecture:** Replace pointwise Markov state $s_t$ with a **causal predictive state $z_t = f(h_{t-W:t})$** (trained to predict multi-step controllable future kinematics) and weight policy updates per action dimension using **hindsight inverse-dynamics responsibility** (crediting only action coordinates that causally shifted future trajectory outcomes, filtering out nuisance action noise).

---

## 4. What Is the Best Experimental Strategy? (Single-Task vs. Multi-Task on 8 GPUs)

> [!TIP]
> **Recommendation on "One Model for All Tasks vs. Per-Task Training":**
> Start with **Per-Task Pure Online Training (zero demonstrations, one agent per task) across a curated 6–8 Task Diagnostic Suite**, rather than multi-task training across all 200 MMBench tasks at once.

**Why per-task pure online RL is scientifically superior for Phase 1:**
1. **Zero Confounding from Imitation Priors:** `NewtWM`'s 200-task single model relies on offline expert demonstrations + language conditioning. Training from scratch per task isolates **pure learning from interaction** directly against **PPO**.
2. **Diagnostic Orthogonality:** A curated **8-task benchmark** (1 task per GPU on your **8× RTX PRO 6000 Blackwell 96 GB** cards, running multiple seeds simultaneously) can cover every failure mode of orthodox RL:
   - *High-$d_a$ Dense Locomotion* (e.g., `Humanoid` / DMControl `dog-run` — tests $O(d_a)$ PG blindness)
   - *Precision Manipulation* (e.g., `Meta-World` pick-place / assembly — tests contact discontinuities & bimodal crash/success)
   - *Long-Horizon / Delayed Sparse Credit* (e.g., `OGBench` / `DMControl` sparse acrobot-swingup or maze — tests Bellman horizon decay)
   - *Partial Observability / Non-Markovian Dynamics* (e.g., `MiniArcade` / velocity-masked or friction-varying control — tests Markov assumption)
3. **Factorial Ablation Power:** Because 8× Blackwell 96 GB GPUs can run fast vectorized environments (MuJoCo / MJX / Gymnasium / MMBench subsets) in minutes per run, we can run a **clean $2 \times 3 \times 3$ factorial ablation** (Markov vs. History $\times$ Bellman-TD vs. Bellman-Free/Distributional $\times$ PG vs. Pathwise/Flow/Hindsight) so we **prove mathematically and empirically** *which* assumptions are necessary—and *then* optionally test multi-task shared dynamics in Phase 2.
