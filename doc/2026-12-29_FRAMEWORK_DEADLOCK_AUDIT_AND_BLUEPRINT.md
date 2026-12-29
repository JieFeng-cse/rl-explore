# Independent Root-Cause Audit & Architectural Blueprint: Breaking the Unified RL Deadlock

**Repository:** `/data/jiefeng/agent-exploration/rl`  
**Date:** `2026-12-29`  
**Scope:** Ground-truth code, mathematical, and empirical log audit across `c1..c18` and `v1..v22` (`3,975` lines in `src/paradigms/pmcc_clean.py`, baselines in `src/baselines/`, environments in `src/envs/` and `src/eval/`, and all saved `results/` & `logs/`).

---

## 1. Executive Summary (Plain Language)

Your 3-module backbone (`8`-step causal history encoder + `3`-step latent dynamics + distributional actor-critic) **already works out-of-the-box on 12 / 14 canonical and `2M`-step robotics benchmarks** with zero per-task tuning—outperforming `PPO+GAE` and `SimBaV2-SAC` across partial observability (`Walker2d-PosOnly`), non-stationary delayed physics (`HalfCheetah-LatentPhys`), `50`-step bundled reward delay (`Hopper-Delayed50`), high-DoF locomotion (`Humanoid`, `Dog-Run`, `Humanoid-Run`), and contact-rich manipulation (`MS3-StackCube` `83.3%`, `MS3-UnitreeG1-TransportBox` `85.4%`, `MS3-PullCubeTool` `93.8%`, `AdroitHandPen` `85.4%`).

However, from `c11` through `v22`, development has been trapped in a **three-way whack-a-mole loop** between:
1. **Sparse / long-delay discovery** (`DMC-CartPole-Sparse`, `DMC-Humanoid-Walk`, `Hopper-Delayed50`),
2. **Millimeter multi-stage contact release** (`MS3-StackCube`, `MS3-PegInsertSide`), and
3. **Two multi-stage / non-concave bottlenecks**:
   - `AdroitHandDoor` (`28`-DoF latch + door): solved at **`94–100%`** by `c1..c4`, `c7..c11`, `v6`, `PPO` (`97%`), and `SimBaV2-SAC` (`94–100%` peak), yet **`0%` across `v8..v22`**.
   - `MS3-UnitreeG1-PlaceApple` (`25`-DoF humanoid pick-and-place): frozen on the `~20.0` Stage-1 reaching plateau across `PPO` (`7.9`), `SimBaV2-SAC` (`16.8`), and `PMCC` (`v7..v22`, `19.4–20.5`), except a single late breakout seed (`v8` Seed 1: `87.5%`).

### Why You Are Stuck (In Five Sentences)
1. **Fake "Retrace" in the critic (`v18–v22`):** The critic blends 4 *uncorrected* empirical $n$-step returns $\{Y_1, Y_{n_{\text{low}}}, Y_{n_{\text{high}}}, Y_{L_{\text{rem}}}\}$ without subtracting the intermediate action-value control variate $Q(s_{t+k}, a_{t+k})$, making long-horizon sparse credit and off-policy fumble cancellation mathematically incompatible.
2. **Off-policy Bellman bug in `v_ctrl(z)` (`~45%` of actor gradient):** The latent state-value head `v_ctrl(z)` used by the 3-step world-model rollout is trained on `p_ctrl_mix(s_0, a_0)` (*stale replay buffer actions*) rather than $V^\pi(z) = Q(s_0, \pi(s_0))$, systematically penalizing narrow precision bottleneck states.
3. **`55×` actor gradient collapse & `AR(1)` history confounding on `AdroitHandDoor`:** Contrary to earlier docs, pure 1-step Gaussian SAC (`SimBaV2-SAC`) *does* cross the `AdroitHandDoor` saddle (`81.2%` by `500k`); `PMCC` `v7..v22` froze (`actor_grad_norm = 0.0008` vs `0.05` in `SimBaV2-SAC`, `log_std` stuck at `-0.44` init) due to unconstrained decaying actor weights, `AR(1)` collinearity with raw `a_{t-1}, a_{t-2}` inputs in $s_{\text{ctrl}}$, and self-cancelling/trajectory-level patches.
4. **Discontinuous boolean grasp cliff + coarse `101`-bin quantization on `PlaceApple`:** `UnitreeG1PlaceAppleInBowl-v1` gives zero finger-closing shaping until boolean `is_grasped` flips to `1` (while touching the apple bumps it away), and `101`-bin `SymExp[-10, 10]` has **`4.45`-unit bin spacing around `Q = 20`** while blind exploration timers/curiosity gradients fail to target novel grasp states.
5. **12-deep flag inheritance + premature `250k` kills:** `_is_v22_family` silently inherits conflicting mechanisms through 12 prior versions (`v21 → ... → c14`) while changing 3–4 modules per wave and killing `2M` runs at `250k`—even though winning `AdroitHandDoor` and `StackCube` runs routinely sit at `0%` at `250k` and break out at `500k–1.5M`.

---

## 2. Empirical Evidence Ledger (From Raw JSONs & Logs)

### 2.1 Why the Previous `AdroitHandDoor` Diagnosis Was Incomplete
Previous notes attributed `AdroitHandDoor`'s `0%` failure in `v7..v22` solely to *"Gaussian reparameterization cannot cross a bimodal saddle without a behavioral-cloning `jump_loss`."* Raw checkpoint curves and internal metrics tell a much sharper story:

| Method / Arm | `jump_loss`? | Checkpoint Curve (`0 → 2M`, IQM / Succ) | Final `actor_grad_norm` | Final `critic_grad_norm` | Final `log_std` (init `-0.40`) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`SimBaV2-SAC` (`s1`)** | **No (`0`)** | `250k`: `348 (31%)` → `500k`: **`2347 (81%)`** → `1.25M`: **`3094 (100%)`** | **`0.0440`** | `0.3700` | **`-0.890`** |
| **`SimBaV2-SAC` (`s0`)** | **No (`0`)** | `250k`: `-56 (0%)` → `500k`: **`2515 (81%)`** → `1.25M`: **`2808 (94%)`** *(dipped @ 2M)* | **`0.0580`** | `0.3900` | **`-0.740`** |
| **`c1_stripped` (`B=8192`, `s0/s1`)** | **No (`0`)** | `250k`: `1293/-53` → `500k`: **`3175/1982`** → `750k`: **`100% / 100%`** | `0.0011` *(converged)* | **`0.0241`** | `-0.637` |
| **`c2_no_pess` (`B=8192`, `s0/s1`)** | **No (`0`)** | `250k`: `-52/-60 (0%)` → `500k`: **`2779/104`** → `750k`: **`100% / 94%`** | `0.0012` *(converged)* | **`0.0240`** | `-0.573` |
| **`c11_scalefree_quartet` (`s0/s1`)** | Yes (`α_jump`) | `250k`: `-53/3129` → `500k`: **`2509/3200 (94–100%)`** → `2M`: **`100% / 100%`** | **`0.0143 / 0.0068`** | **`0.0295 / 0.0212`** | `-0.489 / -0.601` |
| **`v6_bellman_breakthrough` (`s0`)** | **No (`0`)** | `250k`: `293 (31%)` → `1.0M`: **`3019 (81%)`** → `1.75M`: **`3273 (100%)`** | **`0.0086`** | **`0.0266`** | `-0.545` |
| **`v7_pmcc_final` (`s0/s1/s2`)** | No (`0`) | `-55` (`0%`, `18.8%`, `0%`) across `0 → 2M` (`Q = 68..445`) | **`0.0010 – 0.0026`** | **`0.584 – 0.614`** | `-0.426 .. -0.458` |
| **`v8_pmcc_paramfree` (`s0/s1/s2`)** | No (`0`) | `-54..-60` (`0%` on `3/3`) across `0 → 2M` (`Q = 83..341`) | **`0.0010 – 0.0017`** | **`0.477`** | `-0.433 .. -0.442` |
| **`m1_opt_averaging` (`s0/s1/s2`)** | No (`0`) | `-54..-63` (`0%` on `3/3`) across `0 → 2M` (`Q = 187..215`) | **`0.0007 – 0.0008`** | **`0.234`** | **`-0.415 .. -0.462`** |
| **`v15_clean_enc` (`s0/s1/s2`)** | Yes (`traj`) | `-54..-63` (`0%` on `3/3`) across `0 → 2M` (`Q = 226..383`) | **`0.0009 – 0.0017`** | **`0.363`** | **`-0.399 .. -0.415`** |

### 2.2 The Critic Horizon Tug-of-War Across Tasks
| Benchmark | Pure `1`-Step (`x5`/`z6`) | Heavy Multi-Step (`c11` / `v8`) | Outcome-Gated (`v18` / `v19`) | Geometric Decay (`v22`, live) |
| :--- | :---: | :---: | :---: | :---: |
| **`ms3_stack_cube`** (`2M`) | **`90.6%` succ (`43.0` IQM)** | `0.0%` (`c11`) / `8.3%` (`v8`) | **`83.3%` succ (`42.0` IQM)** | Climbing (`30.1` @ `500k`) |
| **`dmc_cartpole_sparse`** (`300k`) | **`54.0` IQM (`2/3` at `0.0`)** | **`751.6` / `771.8` (`3/3` solved)** | `761.7` (`v18`), `1/3` stall (`v19`) | **`2/3` stuck at `0.0`** (`w₃=0.01`) |
| **`dmc_humanoid_walk`** (`500k`) | `320.4` (`1/3` stuck at `2.4`) | `332.8` (`c11`) / **`811.4` (`v8`)** | **`655.5` (`3/3` walking)** | **`3/3` stuck at `2.2`** (`w₃=0.01`) |
| **`hopper_delayed50`** (`300k`) | `401.7` (`x5`) / `754.8` (`z6`) | `1,569.5` (`c11`) / `1,483.9` (`v8`) | `1,115.9` (`v18`) / **`1,967.4` (`v19`)** | `1,200.7` @ `250k` |
| **`walker2d_posonly`** (`300k`) | **`551.1` (`z6` collapse)** | `3,532.6` (`c11`) / `3,449.2` (`v8`) | `2,106.3` (`v18`) / `3,173.2` (`v19`) | Strong (`v21` hit `4,088.8`) |

---

## 3. Deep Technical Diagnosis of the 5 Root Problems

### Problem 1: The Critic Computes Uncorrected 4-Anchor Mixtures, Not Retrace($\lambda$)
**Where in code:** `src/paradigms/pmcc_clean.py` (`L1714–1790` in `scalefree_principled_weights` and `L2545–2552` in `run_learner_cycle`).

In `pmcc_clean.py`, the 4 horizon targets are constructed as uncorrected $n$-step sums over historical behavior actions $a_{t:t+n-1}$:
$$Y_n = \sum_{k=0}^{n-1} \gamma^k r_{t+k} + \gamma^n V_{\text{targ}}(s_{t+n}), \qquad n \in \{1,\; n_{\text{low}},\; n_{\text{high}},\; L_{\text{rem}}\},$$
and blended into a single categorical target $p_{\text{ctrl\_mix}} = \sum_{h=1}^4 w_h \, \text{encode}(Y_{n_h})$.

Write $Y_n$ as a telescoping sum of 1-step innovations:
$$Y_n = Y_1 + \sum_{k=1}^{n-1} \gamma^k \Big(r_{t+k} + \gamma V_{\text{targ}}(s_{t+k+1}) - \mathbf{V_{\text{targ}}(s_{t+k})}\Big).$$
Compare this with **true Retrace($\lambda$)** (Munos et al., 2016):
$$Y^{\text{Retrace}}(s_t, a_t) = Q_{\text{targ}}(s_t, a_t) + \sum_{k=0}^{H-1} \gamma^k \left(\prod_{j=1}^k c_{t+j}\right) \Big(r_{t+k} + \gamma V_{\text{targ}}(s_{t+k+1}) - \mathbf{Q_{\text{targ}}(s_{t+k}, a_{t+k})}\Big),$$
where $c_{t+j} = \lambda \min\!\big(1, \frac{\pi(a_{t+j}|s_{t+j})}{\mu(a_{t+j}|s_{t+j})}\big)$ (`c_0 = 1`).

**Why the missing $Q_{\text{targ}}(s_{t+k}, a_{t+k})$ baseline causes your exact tug-of-war:**
- Suppose at step $t$ on `StackCube`, $a_t$ places Cube A onto Cube B, and at step $t+3$ an exploratory perturbation $a_{t+3}$ knocks Cube A off:
  - In **uncorrected $Y_n$**, $r_{t+3} + \gamma V(s_{t+4}) - V(s_{t+3}) \ll 0$ because $V(s_{t+3})$ expected optimal continuation while $a_{t+3}$ fumbled. Every anchor $n > 3$ pulls $Q(s_t, a_t)$ sharply downward unless you crush $w_{n>1} \to 0$.
  - In **true Retrace($\lambda$)**, $Q_{\text{targ}}(s_{t+3}, a_{t+3})$ is evaluated *at the exploratory action $a_{t+3}$ itself*, so $r_{t+3} + \gamma V(s_{t+4}) - Q_{\text{targ}}(s_{t+3}, a_{t+3}) \approx 0$! The exploratory fumble is **subtracted out as a zero-mean control variate**, while on flat sparse tasks (`CartPole-Sparse`, `DMC-Humanoid-Walk`) where $Q_{\text{targ}} \approx V_{\text{targ}} \approx 0$, a newly discovered $+1$ reward at step $t+40$ propagates cleanly back through $\prod_{j=1}^{40} c_{t+j}$ without outcome-dependent max-gating!
- Furthermore, because `n_low` and `n_high` are **randomly resampled integers on every update** (`sample_scalefree_batch`, `L2020–2029`) and `v7–v21` weighted them nonlinearly by realized `F.relu(y_all - y_1 - ...)`, $p_{\text{ctrl\_mix}}$ became a non-stationary, positively biased random target whose gradient norm (`0.48–0.70`) never settled.

---

### Problem 2: `v_ctrl(z)` Fits Historical Buffer Actions Instead of $V^\pi(z)$
**Where in code:** `src/paradigms/pmcc_clean.py` (`L2399–2435` and `L3060–3068`).

Module 1 trains a twin state-value head `v_ctrl(z)` used as the bootstrap value $V(z_1), V(z_2), V(z_3)$ inside the actor's 3-step latent physics rollout `eval_mve_rollout`:
```python
# Line 3067 of src/paradigms/pmcc_clean.py:
vcl1, vcl2 = encoder.predict_v_ctrl_logits(z_for_v)
ce_v_ctrl = val_dist.ce_from_probs(vcl1, p_ctrl_mix) + val_dist.ce_from_probs(vcl2, p_ctrl_mix)
```
Here `p_ctrl_mix` is the target distribution for **`(s_0, a_0)` where `a_0` is the replay buffer action** (`40%` uniform lifetime buffer from `t=0` warmup + `60%` recent `AR(1)` exploratory rollouts).

Therefore, `v_ctrl(z)` converges to the **behavior-marginalized value**:
$$V_{\text{ctrl}}(z) = \mathbb{E}_{a_{\text{buf}} \sim \mathcal{D}(\cdot \mid z)}\big[Q(s, a_{\text{buf}})\big] \;\neq\; V^\pi(z) = \mathbb{E}_{a \sim \pi(\cdot \mid s)}\big[Q(s, a)\big].$$
Because `j_2b = (1 - lam_2b) * q_dir_2b + lam_2b * q_phys_2b` gives **`lamP ≈ 0.45`** weight to `q_phys_2b` across all tasks:
- In forgiving locomotion states, $\mathbb{E}_{\mathcal{D}}[Q]$ and $V^\pi$ point in roughly the same direction.
- Near narrow precision bottlenecks (`StackCube` alignment, `AdroitHandDoor` handle-to-latch transition, `PlaceApple` pre-grasp), historical/exploratory actions in $\mathcal{D}$ fail most of the time even after $\pi$ improves. `v_ctrl(z_1)` marks those bottleneck states as low-value, creating a persistent repulsive gradient in `45%` of the actor loss.
- **Fix:** `v_ctrl(z)` must fit `val_dist.encode(ev_boot_0)` or `critic_targ` evaluated at `actor_ema(s_0_ctrl)`—i.e., $V^{\pi_{\text{ema}}}(z)$.

---

### Problem 3: Three Compounding Causes of Actor Paralysis on `AdroitHandDoor`
**Where in code:** `src/paradigms/amhc_control.py` (`L696–735`) and `src/paradigms/pmcc_clean.py` (`L988–995`, `L3240–3545`, `L3657–3663`).

1. **Unprojected Decaying Actor Weights vs. `SimBaV2` Hyperspherical Conditioning:**
   - `SimBaV2-SAC` (`src/baselines/simbav2_sac.py`, `L780–798`) enforces unit-norm hyperspherical weight rows (`project_simbav2_weights` after every Adam step, `weight_decay = 0.0`), maintaining bounded, scale-invariant feature Jacobians (`actor_grad_norm = 0.044–0.058` on `AdroitHandDoor`) so reparameterized gradients move $\mu$ and $\log\sigma$ cleanly across the latch transition by `500k` steps.
   - `LocallyLinearSimBaActor` uses unconstrained Euclidean weights initialized at `gain = 0.01` (`fc_res_mean`, `fc_log_std`) and `gain = 0.02` (`fc_pd`) with `AdamW(weight_decay = 1e-5)`, plus `denom = ret_scale_ema` blown up to `500–2,000` as soon as `<5%` exploratory states hit `+3,000`. As a result, `actor_grad_norm` drops to **`0.0008`** and `log_std` remains frozen at `-0.44` for `2,000,000` steps.
2. **Causal Collinearity Between `a_t` and `a_{t-1}, a_{t-2}` Under Persistent `AR(1)` Rollouts:**
   - Collection uses per-env `AR(1)` noise with time constants $\tau_i \in [1, 16]$ (`rho_max = 0.9375`, `L3659`). Thus $\operatorname{Corr}(a_t, a_{t-1}) \approx 0.85\text{–}0.94$ in replay.
   - Yet `s_ctrl = [o_t, delta_o_t, a_{t-1}, a_{t-2}, c_align * z_t]` feeds raw `a_{t-1}, a_{t-2}` directly into $Q(s_{\text{ctrl}}, a_t)$ (and into the linear shortcut `fc_pd(s_ctrl[:pd_dim])` in the actor). During an `AR(1)` unlatching sweep, $Q(s_{\text{ctrl}}, a_t)$ can predict high return directly from $a_{t-1}$ in $s_{\text{ctrl}}$, starving the partial derivative $\partial Q / \partial a_t$ needed by reparameterized actor updates.
3. **Why Previous Actor Patches Backfired:**
   - **Multi-step trajectory `jump_loss` (`v12–v17`, `L3437–3500`):** Weighted `log π(a_0 | s_0)` by `ReLU(Y_traj_best - Q_thresh)`. Because `ReLU` is one-sided, whenever noise at step `t = 80` opened a door or jumped further, step `t = 0`'s unrelated action $a_0$ received positive behavioral-cloning weight—degrading `Hopper-Delayed50` (`1,768 → 1,109`) without reliably unlatching `AdroitHandDoor`.
   - **Per-sample self-normalization (`v20–v21`, `L3283–3296`):** Divided sample $i$'s advantage $(J_i - J_{\text{det}, i})$ by `denom_vec_i = sqrt((2.5 * act_diff_i)^2 + ...)`, turning high-leverage latch gradients (`+1,500`) and flat handle jitter (`+0.5`) into identical $\approx \pm 0.4 \operatorname{sign}(\Delta J_i)$ steps.

---

### Problem 4: `MS3-UnitreeG1-PlaceApple` Reward Cliff, Bin Quantization, and Blind Exploration
**Where in code:** ManiSkill3 `HumanoidPlaceAppleInBowl.compute_dense_reward` & `src/paradigms/pmcc_clean.py` (`L519–523`, `L3754–3800`).

1. **Exact Environment Physics & Reward Structure:**
   ```python
   reaching_reward = 1 - torch.tanh(5 * tcp_to_obj_dist)   # Smooth Stage 1: ~20 return/episode
   reward = reaching_reward + info["is_grasped"]           # Discontinuous boolean jump!
   reward += place_reward * info["is_grasped"]             # Strictly 0 until force-closure grasp!
   ```
   There is **zero** finger-closing reward before multi-finger force closure (`is_grasped == True`, `max_angle=110°`) triggers, whereas touching the round apple mesh on a flat table knocks it away (`20 → 12`). Thus *every* standard policy-gradient/SAC baseline (`PPO 7.9`, `SimBaV2-SAC 16.8`) converges to hovering an open palm next to the apple with minimal variance (`S_mad → 0.14`, `α → 0.0024`).
2. **Coarse `101`-Bin `SymExp[-10, 10]` Quantization + Asymmetric Smoothing:**
   - With `101` bins across `symlog ∈ [-10, 10]` ($\Delta_{\text{symlog}} = 0.20$, `atom_scale = 1.0`), adjacent atoms around Stage-1 return $Q \approx 20$ (`symlog ≈ 3.04`) sit at **`19.09` and `23.53` (`4.45` units apart)**—coarser than `15–40` steps of subtle contact reward differences.
   - Worse, `ExactSymExpCategorical.encode` (`src/paradigms/amhc_control.py`, `L163–168`) applies symmetric probability smoothing (`0.02` left, `0.02` right) across **exponentially asymmetric atoms**, creating systematic positive mean drift $\mathbb{E}[\text{decode}(\text{encode}(y))] - y \approx +0.0008 |y|$ per backup and artificial categorical variance `raw_var_z`.
3. **Why Previous Exploration Mechanisms Missed Stage 2:**
   - Differentiating 3-step world-model disagreement $\nabla_a \text{disagree}$ in `actor_loss` (`v20`) maximizes kinematic unpredictability (flailing joints) rather than visiting novel object-interaction states, hurting `Walker2d` (`4,089 → 3,173`).
   - `v22`'s `Go-Then-Explore` (`ep_switch_step ~ Uniform(0, 0.75 * T)`, `L3879`) switches by **step index** (on fixed 100-step `ignore_terminations=True` episodes) rather than **state mastery/novelty**, and selects among 4 random Gaussian samples using `Q_mean + β |Q_1 - Q_2|` from an extrinsic critic that only knows touching the apple *loses* reward.

---

### Problem 5: Methodology & Codebase Entanglement Trap
**Where in code:** `src/paradigms/pmcc_clean.py` (`L553–615`).

1. **12-Layer Hidden Flag Inheritance:**
   In `PMCCCleanConfig`, `_is_v22_family` implies `_is_v21_family → _is_v20_family → _is_v19_family → _is_v18_family → _is_v15_family → _is_v14_family → _is_v13_family → _is_v12_family → _is_v9_family → _is_v7_family → _is_v_family → _is_c15_family → _is_c14_family`.
   - For example, `v18–v21` ("clean zero-patch policy") silently inherited `use_decoupled_sigma_oac = True` from `_is_v14_family` (`L645`, `L3513`), which runs an extra critic pass on `tanh(mu.detach() + std * eps)` to *increase* `log_std` toward `|Q_1 - Q_2|`—directly fighting SAC's `alpha_loss` trying to control entropy!
2. **Premature `250k`-Step Terminations on `2M`-Step Benchmarks:**
   In your own solved `AdroitHandDoor` runs (`PPO s0/s1`, `SimBaV2-SAC s0`, `c1 s1`, `c2 s0/s1`, `c3 s0/s1`, `c7 s1`, `c8 s0/s1`, `c11 s0`), **`250k` IQM is still `-52` to `-56` (`0%`–`6%`)**, with breakout occurring at **`500k–1.25M`**. Likewise, `StackCube` breaks out at `1.0M–1.75M` and `PlaceApple` Seed 1 broke out at `1.75M–2.0M`. Terminating waves `v9–v14` and `v19–v22` at `250k` while changing 3–4 mechanisms per wave prevented clean causal attribution.

---

## 4. Clean Architectural Blueprint to Solve All Tasks Systematically

Do **not** add `v23` onto `pmcc_clean.py`. Create a clean, self-contained `~600`-line framework (`0` legacy flags, `0` per-task hyperparameters) built on four orthogonal principles:

### Pillar 1 — True Dense Retrace($\lambda$) Critic + High-Resolution Unbiased Distributional Grid
- Sample contiguous sub-trajectories of length $H = 32$ (or $64$) from the trajectory buffer (CUDAGraph-static `[B, H]` backwards scan) and compute **exact per-step Retrace($\lambda$)** targets:
  $$G_t^{\text{ret}} = Q_{\text{targ}}(s_t, a_t) + \sum_{k=0}^{H-1} \gamma^k \left(\prod_{j=1}^k c_{t+j}\right) \Big(r_{t+k} + \gamma V_{\text{targ}}(s_{t+k+1}) - Q_{\text{targ}}(s_{t+k}, a_{t+k})\Big),$$
  with $V_{\text{targ}}(s) = Q_{\text{min,targ}}(s, \pi_{\text{ema}}(s))$ and truncated action-agreement trace $c_{t+j} = \lambda \min\!\big(1, \exp(\log \pi_{\text{ema}}(a_{t+j}|s_{t+j}) - \log \mu_{\text{beh}}(a_{t+j}|s_{t+j}))\big)$ (storing scalar `beh_logp` at collection time, $\lambda = 0.95$).
  - **Why it unifies all regimes:** Propagates sparse `CartPole-Sparse` / `DMC-Humanoid-Walk` / `Hopper-Delayed50` rewards across $H$ steps in one backup, while $Q_{\text{targ}}(s_{t+k}, a_{t+k})$ cancels intermediate exploratory fumbles on `StackCube` and $c_{t+j} \to 0$ cleanly truncates stale off-policy replay—with **zero** max-operator overestimation bias and **zero** random anchor resampling noise.
- Upgrade the value distribution from `101`-bin `SymExp[-10, 10]` (`smooth_eps=0.04`) to **`255`-bin `ExactSymExp` with `atom_scale = 0.03`, `vmin/vmax = ±13.0`, `smooth_eps = 0.0`** (or exact mean-preserving two-hot), giving `15×` finer resolution around $Q \in [0, 50]$ (`PlaceApple`, `StackCube`) while still spanning $[-13272, +13272]$ (`Humanoid`, `AdroitHandPen`) with zero smoothing bias.

### Pillar 2 — On-Policy Grounded Latent Value `v_ctrl` & De-Confounded Control State
- Train `v_ctrl(z_0)` strictly on the **target policy value distribution** $p_{\text{targ}}\big(Q_{\text{targ}}(s_0, \pi_{\text{ema}}(s_0))\big)$ rather than historical replay buffer outcomes `p_ctrl_mix(s_0, a_0)`.
- Keep the 8-step causal history conv encoder $z_t = [c_{\text{sys}}, z_{\text{mh}}]$ for partial observability (`Walker2d-PosOnly`) and hidden physics/delay (`HalfCheetah-LatentPhys`), **remove the raw linear skip `fc_pd([..., a_{t-1}, a_{t-2}])`** from the actor, and apply mild action-history dropout (or feed $[o_t, \Delta o_t, z_t]$ to $Q$ while $z_t$ carries compressed history) so `AR(1)` persistence cannot short-circuit $\partial Q / \partial a_t$.

### Pillar 3 — SimBaV2-Conditioned Actor + Same-State Candidate Mode Snapping
- Use **SimBaV2 unit-hypersphere weight projection** (`weight_decay = 0.0` + post-step row normalization) in both critic and actor trunks so actor gradients never decay to `0.0008` over `2M` steps, with a **single** entropy owner (standard SAC `alpha_loss`, zero `ep_sigma_term` conflict) and batch-level outlier-safe normalization $\text{denom} = \sqrt{\min(P_{95} - P_{05},\; 3\,\sigma_{\text{MAD}})^2 + 1}$ (never dividing $\Delta J_i$ by $|\Delta J_i|$).
- To guarantee deterministic $\tanh(\mu(s))$ snaps across non-concave multi-DoF saddles (`AdroitHandDoor`) without trajectory-return memorization: evaluate $K = 4$ action candidates at the **same state $s_0$** (current $\pi_{\text{det}}(s_0)$, stochastic samples $a^{(1..2)} \sim \pi(s_0)$, and buffer action $a_0$) under **`critic_targ` + 1-step model $Q$**, and add a small trust-region MPO / advantage-weighted mean update toward candidates strictly beating $Q_{\text{targ}}(s_0, \pi_{\text{det}}(s_0)) + \sigma_{\text{ep}}(s_0)$ on $\mu$ only. Because credit is evaluated strictly by $Q_{\text{targ}}(s_0, a)$ at state $s_0$, uncorrelated early actions in lucky trajectories get **zero** pull.

### Pillar 4 — State-Novelty Intrinsic Value Head for Multi-Stage Rollout Exploration (Zero Actor Pollution)
- Keep the deployment actor (`actor_ema`) and main `actor_loss` **100% pure extrinsic value + SAC entropy**.
- For multi-stage plateaus (`UnitreeG1-PlaceApple`, `TransportBox`): attach a lightweight **Random Network Distillation (RND) or latent dynamics prediction-error head** $r_{\text{int}}(s_{t+1})$ paired with a separate discounted intrinsic critic head $Q_{\text{int}}(s, a)$.
- Use $Q_{\text{ext}}(s, a) + \beta_i \, g_{\text{mastery}}(s) \, Q_{\text{int}}(s, a)$ **only when selecting actions in the upper half of parallel collector environments** (`env_idx >= N_envs // 2`), where $g_{\text{mastery}}(s) = \exp(-\sigma_{\text{ep,ext}}(s) / s_{\text{scale}})$ is **state-conditioned**:
  - In unmastered early states (high extrinsic epistemic uncertainty $\sigma_{\text{ep,ext}}(s)$), $g_{\text{mastery}}(s) \approx 0$, so the robot executes clean Stage-1 reaching without shaking from $t = 0$.
  - Once the palm reaches the familiar Stage-1 plateau state (where $\sigma_{\text{ep,ext}}(s) \to 0$ and Stage-1 states have been visited thousands of times so $r_{\text{int}} \to 0$ on open-hand hovering), $Q_{\text{int}}(s, a)$ specifically rewards actions that push *object-contact state dimensions* (apple velocity/pose + finger contact) into unvisited configurations—systematically probing Stage-2 grasping without disturbing Stage-1 approach or polluting locomotion policies.

---

## 5. Recommended Validation Protocol (Fast Falsification Before Full `2M` Sweeps)

1. **Unit-Test Each Pillar on a 3-Task Fast Gate (`CartPole-Sparse 300k`, `Walker2d-PosOnly 300k`, `AdroitHandDoor 750k`, `StackCube 1M`)** changing **one factor at a time** against a frozen baseline.
2. **Never terminate `AdroitHandDoor` or `StackCube` gates at `250k`**: require at least `750k–1M` steps on `2M` manipulation tasks where even `SimBaV2-SAC` and `PPO` cross between `500k` and `1.25M`.
3. **Log Diagnostic Invariants:** Track `actor_grad_norm` (must stay `> 0.008`, never `0.0008`), `|V_ctrl(z) - Q(s, π_det(s))|` bias, true Retrace effective trace depth $\sum_{k=1}^H \prod_{j=1}^k c_j$, and `is_grasped` discovery rate in collector environments on `PlaceApple`.
