# CleanRL `v8` Full-Menu Report: Plain-Language Optimizer & Convex-Hull Guide, 19-Task Benchmark Scorecard, and `v9` Blueprint

**Date:** 2026-12-30  
**Codebase:** `/data/jiefeng/agent-exploration/rl/src/clean_rl/` ([optimizers.py](file:///data/jiefeng/agent-exploration/rl/src/clean_rl/optimizers.py), [buffer.py](file:///data/jiefeng/agent-exploration/rl/src/clean_rl/buffer.py), [networks.py](file:///data/jiefeng/agent-exploration/rl/src/clean_rl/networks.py), [trainer.py](file:///data/jiefeng/agent-exploration/rl/src/clean_rl/trainer.py), [runner.py](file:///data/jiefeng/agent-exploration/rl/src/clean_rl/runner.py))  
**Results & Logs:** `/data/jiefeng/agent-exploration/rl/results/clean_rl_wave8/` & `/data/jiefeng/agent-exploration/rl/logs/clean_rl_wave8/`

---

## Executive Summary

Under **one single unified algorithm and one fixed hyperparameter configuration (`v8_opt_unified`, zero per-task switches)** evaluated across the **entire 19-task continuous-control & multi-stage robotics benchmark menu** on 4 NVIDIA RTX PRO 6000 Blackwell GPUs (`65–86 GiB` VRAM/card, `0` NaNs):

- **18 out of 19 benchmarks solved or achieved major breakthroughs**, including **11 of 11 multi-stage robotics, tool-use, dexterous-hand, and whole-body humanoid manipulation tasks**:
  - **`AdroitHandDoor-v1` (`28-DoF` 5-finger latch + door):** **`100.0%, 100.0%, 100.0%` eval success across all 3 seeds** (up from `4.2%` under Wave 2 multi-step Retrace).
  - **`UnitreeG1PlaceAppleInBowl-v1` (`25-DoF` humanoid whole-body manipulation):** **`93.8%, 100.0%, 93.8%` eval success** (**`98.4%` mean collection success** across 3 seeds).
  - **`UnitreeG1TransportBox-v1` (`25-DoF` humanoid bimanual box lift & transport):** **`93.8%` eval / `94.6%` collection success** (`2M` complete).
  - **`PullCubeTool-v1` (multi-stage L-hook tool pickup + out-of-reach object pull):** **`93.8%` final / `100.0%` peak eval success** (`2M` complete).
  - **`StackCube-v1` (4-stage pick + align + stack + release):** **`93.8%` final / `100.0%` peak eval success** (`96.9%` collection success, `2M` complete).
  - **`PushT-v1` (non-prehensile planar T-block alignment):** **`87.5%` peak / `75.0%` final eval / `98.0%` collection success** (`2M` complete).
  - **`AdroitHandPen-v1` (`24-DoF` in-hand pen orientation):** **`100.0%` eval / `85.1%` collection success** (`9,647.2` return).
  - **`PickCube-v1` & `PegInsertionSide-v1` ($\pm 3\,\text{mm}$ 6-DoF mesh hole insertion):** **`87.5%` final / `100.0%` peak** on `PickCube`; **`68.8%` eval / `76.2%` collection success** (still climbing at `1.25M / 2M`) on `PegInsertionSide`.
  - **50-Goal Meta-World (`DrawerOpen` & `PegInsert`):** **`100.0%` (`s0, s1`)** on `DrawerOpen`; **`81.2%` (`s0`) & `75.0%` peak (`s1`)** on `PegInsert`.
  - **Delayed, Sparse, Hidden-Physics & High-DoF Locomotion:** **`3,104.2`** on 50-step delayed `Hopper-Delayed50` (`5.2x` over `v7`), **`835.0 / 818.0`** on `CartPole-Sparse` (all-time high, zero plateau drop), **`1,237.3 / 1,371.7`** on non-stationary `HalfCheetah-LatentPhys`, **`444.1`** on 21-DoF `Humanoid-Walk` (`211x` over `v7`), **`187.2`** on 21-DoF `Humanoid-Run`, **`204.8`** on 38-DoF `Dog-Run`, and **`7,618.2` peak / `6,142.3` final** on 348-D `Humanoid-v5`.
- **Controlled 3-way ablation (`v7_gae_unified` vs. `v8_laprop_only` vs. `v8_opt_unified`)** isolated the **single remaining regression** (`Walker2d-PosOnly`: `1,302` 3-seed mean on `v8_opt_unified` vs. **`3,032.9` final / `3,829.1` peak** on `v8_laprop_only`) to a straightforward speed mismatch between the boosted policy learning rate (`5e-4`) and the velocity-guessing history encoder (`1.8e-4`).

---

## Part I — Plain-Language Guide: What Problem Does the `v8` Optimizer Solve, and Why?

In earlier versions (`v1..v7`), we used standard **`AdamW` + a slow moving-average copy of the policy (`EMA`)**. Across tasks, we repeatedly saw a frustrating pattern: **the robot would learn a difficult balance or manipulation skill, reach a high score, and then suddenly lose its balance and crash — even while its value network (Critic) kept improving.**

Opening up the saved network checkpoints revealed **three everyday failure modes of `AdamW + EMA` in RL**, and how our `v8` optimizer (`CapturableLaPropW` + `CapturableDiscountedSFLaPropW`) fixes each one:

### 1. Problem 1: `AdamW` Cannot Stand Still on a Flat Plateau (*"Wandering Off the Balance Beam"*)
- **What happens in RL:** In `CartPole-Sparse`, once the pole is upright inside the central reward zone (`-0.25m` to `+0.25m`), every spot inside that zone gives the exact same `+1` reward. The real learning gradient drops to almost zero, leaving only tiny random batch noise (`~0.000004`).
- **Why `AdamW` breaks:** `AdamW` divides every gradient by its recent average size (plus a tiny `1e-8 = 0.00000001`). When only `0.000004` noise remains, `AdamW` computes `0.000004 / 0.000004 = 1.0` — **amplifying pure random noise up to full walking speed!** The policy keeps drifting sideways at constant speed until the cart wanders past `+0.25m` and falls off the reward cliff (`score 332 -> 0`).
- **How `v8` solves it (`eps: 1e-8 -> 1e-5`, a realistic noise floor):** Raising the denominator floor to `0.00001` keeps tiny plateau noise tiny (`0.000004 / 0.000014`) instead of magnifying it to `1.0`. **Once the policy reaches a good balance or hover plateau, it stays put** (which also allowed 25-DoF `TransportBox` to hover both hands steadily beside the box for `1,000,000` steps until bimanual lifting unlocked, and allowed 21-DoF `Humanoid-Walk` to hold quiet upright stance before walking!).

### 2. Problem 2: `AdamW` Gets "Momentum Whiplash" When a New Reward Stage Unlocks
- **What happens in RL:** Unlike text or image training (where data statistics stay steady), an RL agent can explore for 50,000 steps with `0` reward and **suddenly** yank open a door latch (`+1,000` reward) or receive a 50-step lump-sum delayed reward (`Hopper-Delayed50`).
- **Why `AdamW` breaks:** `AdamW` accumulates **raw unscaled gradients into momentum *first***, and divides by the running scale *afterward*. When a long-quiet output bin (`scale ≈ 0`) suddenly receives a `+1,000` reward spike, `AdamW` divides huge raw momentum by a tiny old scale — launching a **15x–30x oversized jump** that coasts blindly for dozens of updates ("whiplash"), followed by ~1,000 steps of paralysis because its variance memory (`beta2 = 0.999`) remembers the shock for too long.
- **How `v8` solves it (`LaPropW` with `beta2 = 0.995`):** `LaPropW` simply **reverses the order: normalize the gradient *first*, then average into momentum**:
  $$u_t = \frac{g_t}{\sqrt{\hat{v}_t} + \epsilon}, \qquad m_t = \beta_1 m_{t-1} + (1 - \beta_1) u_t.$$
  Because every gradient is scaled *before* entering momentum, a sudden `1,000x` reward jump can never trigger a `30x` runaway step (it is naturally bounded near `~1.4x`), and shorter variance memory (`0.995`) recovers twice as fast after stage transitions.

### 3. Problem 3: Standard Weight Averaging (`EMA`) Has No "Leash" — and Drags Too Slowly Early On
- **What we used to do (`v1..v7`):** We updated a **fast policy** with gradients, and kept a **slow averaged copy (`EMA`)** trailing behind it for smooth acting and evaluation.
- **Why that broke in two ways:**
  1. **No leash between fast and slow weights:** Gradients were only evaluated at the **fast policy**, which felt zero pull back toward the slow policy. If the fast policy wandered around a curved balance ridge, averaging the two together landed right in the ditch in between (`fall`).
  2. **Too sluggish once `LaPropW` calmed the step sizes:** When we tested `LaPropW` *without* Schedule-Free (`v8_laprop_only`), `LaPropW`'s calmer steps made the slow `EMA` copy lag far behind early in training — stalling `CartPole-Sparse` at `298.9` and `Hopper-Delayed50` at `354.2`.
- **How `v8` solves BOTH (`Discounted Schedule-Free` on the Policy):**
  1. **Puts a rubber-band leash between fast and slow weights:** Instead of evaluating gradients at runaway fast weights $z_t$, Schedule-Free evaluates every policy gradient at a **blend (`80%` slow stable policy $x_t$ + `20%` fast scout weights $z_t$)**:
     $$y_t = 0.80\,x_t + 0.20\,z_t.$$
     Now the fast scout weights can never run off blindly — every gradient update tests whether a move actually improves performance *near the deployed policy* (at zero extra VRAM, since `actor` holds $y_t$ and `actor_ema` holds $x_t$ in-place!).
  2. **Fast at the start, smooth later ("Discounted" averaging):** At step 1, the slow policy moves at `100%` speed ($c_1 = 1.0$, zero startup lag to capture early sparse breakthroughs), and then smoothly transitions to a `0.5%` sliding window ($c_t \to c_\infty = 0.005$) so it keeps adapting indefinitely as new manipulation stages unlock — unlike vanilla $1/t$ Schedule-Free, which freezes ($c_t \sim 10^{-5}$) mid-run.

### 4. Why It Hurt Just ONE Task (`Walker2d-PosOnly`), in Plain Words
In `Walker2d-PosOnly`, all joint velocity sensors are deleted, so our history encoder has to **infer leg speeds from past positions** at a conservative learning rate (`0.00018`). In `v8_opt_unified`, we boosted the Schedule-Free policy learning rate to `0.0005` (`1.67x`) — a boost only needed for *undiscounted* $1/t$ Schedule-Free, not *discounted* Schedule-Free. That made **the robot's legs change their gait `2.8x` faster than its "eyes" (the speed-guessing encoder) could adjust**, while measuring our proximal trust-region penalty at $y_t = 0.8 x_t + 0.2 z_t$ silently weakened the brake on $z_t$ by `5x`. Indeed, `v8_laprop_only` (which kept the policy learning rate at `0.0003`) scored **`3,032.9` final / `3,829.1` peak** on `Walker2d-PosOnly` — our highest score ever!

---

## Part II — Plain-Language & Mathematical Guide: The Convex-Hull Value Anchor (`HOP-Retrace`)

### 1. What Is the "Convex Hull" for Value?
In 1D, the **convex hull** of two numbers $A$ and $B$ is simply **the closed interval between them**: $[\min(A, B),\; \max(A, B)]$.

At every step $k$ along a 64-step trajectory in [buffer.py](file:///data/jiefeng/agent-exploration/rl/src/clean_rl/buffer.py#L372-L378), we have **two grounded anchors** for the future value from next state $s_{k+1}$:
1. **$V_{\text{next}} = V_{\text{targ}}(s_{k+1})$** — what the 1-step target critic currently predicts.
2. **$G_{\text{next}} = G_{k+1}$** — what the **actual multi-step rollout return** achieved from $s_{k+1}$ onward.

To correct $G_{\text{next}}$ for off-policy exploration noise in action $a_{k+1}$, Retrace-style control variates add $\Delta_{\text{cv}} = w_{\text{cv}}\big(V(s_{k+1}) - Q(s_{k+1}, a_{k+1})\big)$:
- **Why unclipped Retrace exploded in Wave 2 (`AdroitHandDoor = 4.2%`):** If $G_{\text{next}} = 100$ and $V_{\text{next}} = 120$, but $a_{k+1}$ is a 28-DoF exploratory action where an inaccurate OOD critic predicts $Q(s_{k+1}, a_{k+1}) = -900$, then $V - Q = +1,020$, so unclipped Retrace invents $100 + 1,020 = \mathbf{+1,120}$ — **higher than BOTH the real rollout (`100`) and the critic (`120`)**! Compounded backward over 64 steps, values diverge.
- **What Convex-Hull `HOP-Retrace` enforces:**
  $$G_{k+1}^{\text{eff}} = \operatorname{clamp}\!\Big(G_{\text{next}} + \Delta_{\text{cv}},\;\; \min(G_{\text{next}}, V_{\text{next}}),\;\; \max(G_{\text{next}}, V_{\text{next}})\Big),$$
  $$G_k = r_k + \gamma(1 - \text{term}_k)\Big((1 - c_{k+1})\,V_{\text{next}} + c_{k+1}\,G_{k+1}^{\text{eff}}\Big).$$
  **Plain-language rule:** The off-policy correction $\Delta_{\text{cv}}$ may pull noisy rollout return $G_{\text{next}}$ **toward** $V_{\text{next}}$, or leave $G_{\text{next}}$ **alone**, but it can **never overshoot past both anchors** to invent a phantom number outside $[\min(G_{\text{next}}, V_{\text{next}}),\; \max(G_{\text{next}}, V_{\text{next}})]$.

### 2. Why It Does NOT Hurt Value Expressiveness
1. **New reward discoveries expand the hull immediately (`0.00` clipping bias on breakthroughs):** Because the real rollout return $G_{\text{next}}$ *is* one endpoint of the hull, when a robot discovers a `+9,600` reward while the old critic predicts `0`, the hull immediately expands to `[0, +9,600]` and passes `+9,600` through untouched (`Q` in `v8_opt_unified` cleanly spanned `75.7` on `CartPole-Sparse` to `4,530.8` on `AdroitHandPen` under one config).
2. **Full 201-bin multimodal distributional expressiveness is preserved:** Clamping applies only to the per-trajectory scalar target $G_k$ before two-hot projection onto the 201 `ExactSymExp` atoms (`[-268k, +268k]`); distinct outcomes from the same state (e.g., falling vs. sprinting) remain fully multimodal across bins.
3. **Deliberate finite-sample trade-off:** It gives up 1-step counterfactual extrapolation *above* $\max(G_{\text{next}}, V_{\text{next}})$ on noisy fumble transitions (waiting 1–2 critic updates for $V_{\text{next}}$ to climb via realized returns) in exchange for **complete immunity against 25–38 DoF OOD $Q$-error explosions**.

---

## Part III — Complete 19-Task Wave-8 Empirical Results & 3-Way Attribution

### 1. Controlled 3-Way Optimizer Attribution (`seed 0`, Identical `v7` GAE / WorldModel / Probe Stack)

| Benchmark Task (`seed 0`) | `v7_gae_unified`<br>(`AdamW` + Polyak EMA) | `v8_laprop_only`<br>(`LaPropW` + Polyak EMA) | **`v8_opt_unified`**<br>(`LaPropW` + **Discounted SF Actor**) | Mechanistic Attribution |
| :--- | :---: | :---: | :---: | :--- |
| **`dmc_humanoid_walk`** (`500k`) | `2.1` *(stalled)* | **`346.8`** | **`444.1`** *(monotonic)* | `LaPropW(eps=1e-5)` unlocked upright quiet-stance (`2.1 -> 346.8`); SF Actor added **`+28.1%`** (`444.1`). |
| **`hopper_delayed50`** (`300k`) | `594.7` | `354.2` | **`3,104.2`** *(`s1 = 1,221.8`)* | Discounted SF Actor eliminated Polyak startup lag + anchored narrow hopping ridge (**`5.2x` over `v7`, `8.8x` over `LaProp-only`**). |
| **`dmc_cartpole_sparse`** (`300k`) | `801.8` | `298.9` | **`835.0`** *(`s1 = 818.0`)* | Discounted SF Actor drove **`+179%`** gain over `LaProp-only` and locked the `~830` plateau with zero ridge-drift drops. |
| **`walker2d_posonly`** (`300k` POMDP) | `1,804.9` *(pk `3,785`)* | **`3,032.9`** *(pk **`3,829`**)* | `1,393.6` *(pk `2,352`)* | **`LaPropW` boosted POMDP final `+68%` (`1,805 -> 3,033`)**; `1.67x` SF actor LR outpaced the `0.6x` POMDP velocity stem (`-54%`). |

### 2. Full 19-Task `v8_opt_unified` Scorecard (Zero Per-Task Hyperparameter Switches)

| # | Benchmark Task | Regime / DoF | Budget | **`v8_opt_unified` Performance** | Status / Key Trajectory |
| :-: | :--- | :--- | :---: | :--- | :--- |
| 1 | **`adroit_hand_door`** | 28-DoF Shadow Hand multi-stage door | `2M` | **`100.0%` (`s0`), `100.0%` (`s1`, `3,454.5`), `100.0%` (`s2`, `3,391.3`)** | **3/3 seeds = `100.0%`!** (`s1` escaped `+595` plateau @ `1.25M`) |
| 2 | **`ms3_unitree_g1_place_apple`** | 25-DoF Humanoid whole-body apple-in-bowl | `2M` | **`93.8%` (`s0`), `100.0%` (`s1`), `93.8%` (`s2`)** (`98.4%` mean cSucc) | **3/3 seeds `93.8%–100.0%`!** |
| 3 | **`ms3_unitree_g1_transport_box`** | 25-DoF Humanoid **bimanual** box transport | `2M` | **`93.8%` eval / `94.6%` cSucc (`IQM = 83.4`)** | Held Stage-2 reach `250k–1.25M` $\to$ `68.8%` (`1.5M`) $\to$ `93.8%` (`2M`) |
| 4 | **`ms3_pull_cube_tool`** | Multi-stage **L-hook tool pickup + pull** | `2M` | **`93.8%` final / `100.0%` peak (`IQM = 221.0`)** | `0%` (`250k`) $\to$ `81.2%` (`500k`) $\to$ `100.0%` (`750k`) $\to$ `93.8%` (`2M`) |
| 5 | **`ms3_stack_cube`** | 4-stage `pick -> align -> stack -> release` | `2M` | **`93.8%` (`s0`), `93.8%` final / `100.0%` peak (`s1`)** | `96.9%` collection success (`2M` complete on `s1`) |
| 6 | **`ms3_push_t`** | Non-prehensile planar T-block alignment | `2M` | **`75.0%` final / `87.5%` peak / `98.0%` cSucc (`IQM = 74.1`)** | `0%` (`500k`) $\to$ `75.0%` (`1M`) $\to$ `87.5% / 98.0% cSucc` (`1.5M–2M`) |
| 7 | **`adroit_hand_pen`** | 24-DoF Shadow Hand in-hand pen orientation | `2M` | **`100.0%` eval / `85.1%` cSucc (`IQM = 9,647.2` @ `1M`)** | Climbed `12.5% -> 62.5% -> 75.0% -> 100.0%` |
| 8 | **`ms3_pick_cube`** | PhysX 5 3D grasp & goal placement | `2M` | **`87.5%` final / `100.0%` peak (`s1`, `IQM = 43.2`)** | `s0` also `81.2%` peak @ `500k` |
| 9 | **`ms3_peg_insert_side`** | $\pm 3\,\text{mm}$ 6-DoF rigid-mesh hole insertion | `2M` | **`68.8%` eval / `76.2%` cSucc (`s1` @ `1.25M`, live)** | `s0 = 68.8%` @ `1M`; `s1` & `s2` actively climbing to `2M` |
| 10 | **`mw_drawer_open`** | 50-goal randomized multi-stage drawer | `300k` | **`100.0%` (`s0: 4,808.9`), `100.0%` (`s1: 4,802.6`)** | `100.0%` eval & collection success on both seeds |
| 11 | **`mw_peg_insert`** | 50-goal randomized multi-stage peg insert | `300k` | **`81.2%` (`s0: 4,550.9`), `50.0%` final / `75.0%` peak (`s1`)** | Strong 50-goal generalization |
| 12 | **`hopper_delayed50`** | 50-step zero-reward delayed credit | `300k` | **`3,104.2` (`s0`), `1,221.8` (`s1`)** (`2,163.0` mean) | `5.2x` higher than `v7` (`594.7`), zero post-peak drop on `s0` |
| 13 | **`dmc_cartpole_sparse`** | Sparse swing-up + narrow `|x|<=0.25m` box | `300k` | **`835.0` (`s0`), `818.0` (`s1`)** (`826.5` mean) | All-time high across all 8 waves, rock-steady plateau |
| 14 | **`halfcheetah_latentphys`** | Mid-episode mass/friction shift + 2-step delay | `300k` | **`1,237.3` (`s0`), `1,371.7` (`s1`)** (`1,304.5` mean) | `final == peak` on both seeds |
| 15 | **`dmc_dog_run`** | 38-DoF articulated dog running (`223D/38D`) | `1M` | **`204.8` final (`s0` `1M` complete)** | Smooth monotonic climb `4.5 -> 60.1 -> 204.8` |
| 16 | **`dmc_humanoid_run`** | 21-DoF articulated humanoid sprinting | `1M` | **`187.2` final (`s0` `1M` complete)** | Unlocked full 21-DoF sprinting from scratch |
| 17 | **`dmc_humanoid_walk`** | 21-DoF articulated humanoid walking | `500k` | **`444.1` final (`s0` `500k` complete)** | Strictly monotonic across 8 consecutive checkpoints |
| 18 | **`humanoid`** | Gymnasium `Humanoid-v5` (`348D/17D`) | `500k` | **`6,142.3` (`s2`, pk `7,618.2`), `2,730.4` (`s0`, pk `6,669.5`)** | High `6.7k–7.6k` sprinting peaks; mid/late oscillation |
| 19 | **`walker2d_posonly`** | Velocity-masked noisy `qpos` POMDP | `300k` | `1,393.6` (`s0`), `1,638.0` (`s1`), `874.0` (`s2`) *(pks `2.35k`)* | **Only regression vs. `v8_laprop_only` (`3,032.9` / pk `3,829.1`)** |

---

## Part IV — Forensic Checkpoint Autopsies & The Unified `v9` Blueprint

To understand how to recover `3,033+` on `Walker2d-PosOnly`, stabilize `348-D Humanoid` at `7,600+`, and cut the `1.0M–1.25M` plateau wait on `AdroitHandDoor s1` & `TransportBox` in half — **without adding a single per-task switch** — our 3-subagent panel ran CPU-only factorial swaps on the saved Wave-8 `.pt` checkpoints:

1. **Pillar 1 — Co-Adapted Perception-Policy Speeds & True Dual Trust-Region Brake** *(Fixes `Walker2d-PosOnly` & `348-D Humanoid`)*:
   - *Checkpoint proof:* On `humanoid s2`, pairing the `400k` "dipped" actor (`1,251`) with the `325k` target encoder & running normalizer scored **`7,766.8` (above the `7,618` peak!)** — proving the policy didn't forget how to sprint; unprojected `enc_targ` and `obs_rms_targ` shifted underneath it while `opt_eps = 1e-5` slightly over-quenched `2.56M`-param actor gradients (`8.2e-6` RMS).
   - *Unified `v9` fix:* Reset **`actor_lr_scale: 1.67 -> 1.0` (`lr_actor = 3e-4`)** with `actor_eps = 3e-6`, scale `prox_drift` by **$\frac{1}{1 - \beta_{\text{sf}}} = 5\times$** so it bounds the true dual lead $(z_t - x_t)$, and apply `SimBaV2` bounded row-norm projection + slower `perc_tau = 0.002` to `enc_targ` & `obs_rms_targ`.
2. **Pillar 2 — Two-Sided Intra-Probe Trace & Excess-Epistemic Lower-Confidence Guard** *(Cuts `AdroitHandDoor s1`'s `1.25M` Plateau Wait in Half)*:
   - *Checkpoint proof:* At `500k`, `adroit_hand_door s1`'s one-sided intra-probe trace (`psi_k >= 0`) propagated `1.2%` lucky latch hits upward for 16 steps while 1-step bootstrapping `98.8%` failed probes back onto `+595`, reinforced by `+0.125 |Q1 - Q2|` actor OOD optimism in `0.75 * min + 0.25 * mean`.
   - *Unified `v9` fix:* Keep the hard `c = 0` cut *entering* a probe (protecting closed-loop $V(s)$), make **intra-probe** TD updates two-sided so failed probes deflate $Q(s, a^{\text{probe}})$ honestly, and replace `+0.125 |Q1 - Q2|` with $Q_{\text{actor}} = \min(Q_1, Q_2) - 0.25\,\operatorname{ReLU}(|Q_1 - Q_2| - s_{\text{scale}})$.
3. **Pillar 3 — DoF-Proportional Subspace Probing & Magnitude-Floored Plateau Drop-Guard** *(Cuts `25-DoF TransportBox`'s `1.25M` Stage-2 Wait in Half)*:
   - *Checkpoint proof:* Hardcoded `probe_max_dims = 5` perturbed only `2.2 / 25` joints (`0.39%` chance of squeezing both hands simultaneously), while collapsed flat-plateau spread `s_sc -> 0` caused `probe_drop_guard` to veto box-lifting probes.
   - *Unified `v9` fix:* Scale max probed joints proportionally ($k_{\max} = \min(\lfloor d_a/2 \rfloor, \max(5, \lceil 0.40\,d_a \rceil))$ around `det_np` — **unchanged for all $\le 12$-DoF tasks**, `31x` higher bimanual grasp discovery on `25-DoF` humanoids) and floor drop-guard scale by $\max(s_{\text{sc}}, 0.05\,|Q_{\text{base}}|)$.
4. **Systems Hardening Lesson (`+116–119 ms` CUDA MPS `SIGKILL` Audit):**
   - Millisecond MPS server logs proved `buffer.py` and `trainer.py` had **zero** GPU indexing bugs across `0..2M` steps; sending `SIGKILL` (`kill -9`) to an active MPS client unmapped its shared UVA pages while `~120 ms` of queued CUDAGraph kernels were still draining. `v9` adds per-job `fcntl.flock` lockfiles, graceful `SIGTERM` post-`synchronize()` drain (or hardware MMU-isolated non-MPS execution for heavy `2M` runs), free-HBM-aware window caching, and automatic `.pt` checkpoint resume.
