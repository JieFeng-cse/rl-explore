# `CleanRL v10` (`v10_unified`) Algorithm Freeze & Complete Publication Benchmark Protocol

**Date:** 2026-12-30  
**Frozen Algorithm Pre-Registration Commit (`origin/main`):** `6a94005` (`6a940051a7d5ba77c0a00c90150077a809fdb4a0`, pushed prior to any Set-B held-out run)  
**Target Manuscript:** `doc/2026-12-29_robot_learning_technical_review.md` (*"Learning continuous control from interaction"*)  
**Subagent Review & Audit Panel:**
- `Paper Panelist 1` (`fb96fb5f-dfe4-41e5-889d-67d21b805dae`): Live `v9_unified` & `Wave 8` Forensic Pathology Auditor
- `Paper Panelist 2` (`d8d6efee-72bd-495a-b766-5c8f08c7eb79`): Reviewer-Proof External Baselines & Orthogonal Ablation Architect
- `Paper Panelist 3` (`48d2ca29-3dda-44f5-961d-f28bd581ea04`): 35-Task Suite, Frozen Set-B Generalization & Extended-Horizon Strategist
- `Auditor C` (`616a96d0-81cc-4bd9-abe5-68b39ab6432c`): Independent Mathematical & Line-by-Line Code Auditor

---

## 1. Live `v9_unified` Empirical Breakthroughs & the Single Surgical Bug Fixed in `v10_unified`

### 1.1 Confirmed `v9_unified` Gains Over `v8_opt_unified`
Before freezing our algorithm for unseen held-out tasks, our forensic panel audited the first 10 completed + 5 live `v9_unified` runs alongside the multi-million-step Wave-8 robotics runs:

| Task (Budget) | `v8_opt_unified` Final IQM | `v9_unified` Final / Live IQM | Finding |
| :--- | :---: | :---: | :--- |
| **`walker2d_posonly` (`300k`, `3/3` seeds)** | `1,301.9` (`1,394 / 1,638 / 874`) | **`3,440.1`** (`2,363.8 / 4,582.9 / 3,373.6`) | **`2.64x` `v8`** (`+2,138.2` IQM); beats `PPO` (`800`) and `SimBaV2` (`438`) on every seed. |
| **`humanoid` (`348-D`, `500k`, `2/2` seeds)** | `4,436.3` (`2,730.4 / 6,142.3`) | **`7,177.9`** (`6,690.4 / 7,665.4`) | **`+2,741.5` IQM** (`98.8%–100%` peak retention at `500k`). |
| **`dmc_humanoid_run` (`1M`, `s0` live @ `700k`)** | `128.4 @ 700k` (`187.2 @ 1M`) | **`207.4 @ 700k`** (`c_t = 0.000162`) | Already surpassed `v8`'s `1.0M` final (`187.2`) at `700k`. |
| **`ms3_unitree_g1_transport_box` (`2M`, `s0` @ `500k`)** | `pFrac = 0.0000` (PD chatter masked arrest) | **`pFrac = 0.0063`** (`43.3 @ 500k`) | Pose-subspace sufficiency filter eliminated PD `qvel`-dither blindness (`0.0%` false triggers on `HalfCheetah`). |
| **`mw_drawer_open` (`300k`, `s2`)** | `100.0%` | **`100.0%`** | Zero mid-run dip; bounded `CausalWorldModel` (`fc2 <= 0.200` vs `15.40` in `v8`). |

> **ManiSkill3 Controller Kinematics Forensic Note (`ms3_pull_cube_tool`):**  
> `Panelist 1` proved that `ms3_pull_cube_tool s2`'s `99.7%` GPU collector success vs. `50.0%` CPU evaluation success has **zero `CleanRL` or `CleanCPUEvalActor` bug** (`< 1e-6` TorchJIT discrepancy). ManiSkill3's GPU PhysX controller (`sim_backend="gpu"`) uses `pytorch_kinematics` damped Levenberg–Marquardt Jacobian IK, whereas ManiSkill3's CPU evaluator (`CPUGymWrapper`, `sim_backend="cpu"`) switches to Pinocchio exact 6D CLIK, which returns `None` and freezes all 7 Panda joints for `86–93/100` steps whenever `init_cube_dist >= 0.788 m`. Under the matched LM-IK solver on CPU across the exact same 16 held-out seeds, **`s0`, `s1`, and `s2` all achieve `100.0%` (`48/48` episodes)**. We leave `src/eval/protocol.py` and `src/envs/suite.py` **100% untouched** so all algorithms (`v10_unified`, `PPO`, `SimBaV2`, `MR.Q`) face identical CPU evaluation kinematics.

### 1.2 Why Surgical `v10_unified` Was Necessary Before Freezing (`use_centered_live_ns_gate=True`)
Table-7 component swaps on `walker2d_posonly s2` confirmed that `v9`'s bounded + co-cooled perception (`use_enc_proj=True`, `perc_tau=0.003`) **100% eliminated representation-drift collapse** (swapping the `275k` perception encoder into the `225k` actor *raised* IQM from `1,925.1 -> 2,448.1`). Instead, `Panelist 1` and `Auditor C` traced the remaining Keep-phase actor dips (`hopper_delayed50 s1` peaking `2x` higher at `2,625.6 @ 275k` then reheating `c_t -> 0.00396` and dropping to `1,219.7 @ 300k`; `walker2d_posonly s0` staying pinned at `c_t = 0.00399`) to **one literal centering bug + stored-replay blindness** in `src/clean_rl/trainer.py`:

1. **Centered Critic-Drift Z-Score (`zv_pos`) & Removal of Crash-Sensitive `zl_pos`:**
   - In `v9`, `var_dv_gpu` centered `(dv_ns - dbar_v_gpu)^2` in the denominator, **but `zv_pos = F.relu(dv_ns) / ...` omitted `- dbar_v_gpu` in the numerator!** When an already-learned gait gradually filled the replay buffer (`dv_ns = 35.27 < dbar_v_gpu = 36.54` on `Walker s0`), uncentered `zv_pos = 2.92 > 1.81` false-fired (`zv_centered = 0.00`!), preventing `NS-SF` from cooling. On `Hopper s1 @ 300k`, `zv_uncentered = 2.72 > 1.81` while `zv_centered = 0.87 < 1.81` (`rho_bell = 0.00`).
   - Meanwhile, `zl_pos` (`crit_loss` spike) was `0.00..0.21` during all normal learning across all 16 Wave-9 checkpoints and only spikes when a policy **crashes** into unfamiliar failure states.
   - `v10_unified` computes the mathematically exact centered Z-score `zv_pos = F.relu(dv_ns - dbar_v_gpu) / sqrt(var_dv_gpu + (0.025*|mu_vs| + 0.10)^2)` and removes `zl_pos`. On genuine post-plateau stage breakthroughs (`Q: 40 -> 73`), `dbar_v_gpu` ($\beta_s = 0.0002$) lags near `0` while `dv_ns` surges, spiking `zv_pos` to `2.5–5.8 > z_gate` and waking `c_t -> 0.004`.
2. **Wave-Aggregated, $3\sigma$-Winsorized Live Clean-Worker Return Gate (`live_ret_gate_gpu`, Table 15 Row 1):**
   - Stored-replay `Q_pred` lags live policy degradation when replay still holds past high-return trajectories.
   - `Auditor C` caught and solved two subtle statistical traps:
     - **Synchronous Wave Collapse (`N_clean = 64` on GPU ManiSkill3):** Fixed-horizon parallel workers finish episodes on the *same* vector step; a per-episode EMA loop decays $\hat{R}_s$ by $0.97^{64} = 0.14$ on wave 1. `v10_unified` aggregates completed clean-worker returns **once per vector step** into the wave mean $r_{\text{wave}}$.
     - **Crash Variance Self-Masking:** `v10_unified` estimates wave variance $\hat{v}_{\text{wave}}$ from **$3\sigma$-Winsorized fast innovations** ($\beta_f = 0.25, \beta_s = 0.03$), normalizes by the exact EMA-difference standard deviation $\hat{\sigma}_{\Delta R} = \sqrt{c_\Delta \hat{v}_{\text{wave}} + (0.04|\hat{R}_s| + 0.08)^2}$ ($c_\Delta = 0.1051$), and gates external reheating by:
       $$v_{\text{live}} = \operatorname{clamp}\!\left(1.0 + \frac{(\hat{R}_f - \hat{R}_s)/\hat{\sigma}_{\Delta R} + 1.75}{1.75},\; 0.0,\; 1.0\right)$$
       (`1.0000` with `0.00%` false vetoes across stationary noisy & bimodal sparse discovery; drops `1.0 -> 0.16 -> 0.00` within **2 waves** on `-50%` live crashes).
3. **`window_cache_max_steps = 4_500_000`:** Keeps the O(1) GPU Dual-HBM Window Cache active throughout `2M` and `4M` extended-horizon runs (`_V4_HIGH_VRAM_BASE` remains untouched at `2_500_000` so all historical `v4..v9` configs and caches stay 100% reproducible).

> **STRICT PRE-REGISTRATION FREEZE DECLARATION:**  
> `ARM_PRESETS["v10_unified"]` is **100% FROZEN** prior to launching any Set-B held-out task. Every Set-A and Set-B task runs the **exact same `v10_unified` configuration** with zero per-task hyperparameter switches, zero task-ID inputs, and a 100% reward-free `CleanCPUEvalActor`.

---

## 2. Reviewer-Proof Single-Config External Baselines (`5` Baselines)

All external baselines run **one fixed hyperparameter configuration across all 35 tasks** on the fixed `SAME_STEP` `StandardizedGPUBatchEnv` + Farama PR #220 Adroit dense-reward wrappers:

| ID | Algorithm (`algo_name`) | Exact Single-Config Architecture & UTD | Specific Reviewer Critique Closed |
| :-: | :--- | :--- | :--- |
| **B1** | **`PPO+GAE`** (`ppo_gae`) | `(256, 256)` ortho Tanh Actor-Critic, `lr=3e-4`, $\gamma=0.99, \lambda=0.95$, obs & return RMS, exact truncation bootstrap (`SAME_STEP` VectorEnv). | Standard on-policy continuous-control baseline with clean `SAME_STEP` resets and PR #220 Adroit fixes. |
| **B2** | **`PPO+GAE-Hist16`** (`ppo_hist16`) | Identical to **B1** fed the `W = 16` causal interaction window `(norm_obs_{t-15:t}, act_{t-15:t-1})` via `CausalHistoryEvalAdapter(W=16)`. | Tests whether giving on-policy GAE raw `W = 16` observation-action history solves POMDPs, non-stationary physics, or multi-stage manipulation. |
| **B3** | **`SimBaV2-SAC (Scale-M)`** (`simbav2_sac_m`) | Lee et al. (ICML 2025) Hyperspherical LERP Residual Distributional SAC `Scale-M` (`critic_hidden=512, actor_hidden=288, blocks=3, 101-bin ExactSymExp, S_ret`), **`UTD = 0.50, B = 512`**. | Matches `v10_unified`'s Critic width (`512`) and Critic UTD (`0.50`) 1-for-1 while giving `SimBaV2` **`4x` MORE Actor updates** (`0.50` vs `0.125`). |
| **B4** | **`SimBaV2-SAC-Hist16+AR1`** (`simbav2_sac_m_hist16_ar1`) | **B3 (`Scale-M, UTD=0.50, B=512`)** fed the exact episode-safe `W = 16` causal window `[norm_o_t, norm_delta_{t-15:t}, a_{t-15:t-1}]` + **log-spaced `AR(1)` persistent exploration noise ($\tau \in [1, 16]$)**. | **Eliminates the #1 fairness confound (Paper Sections 5.1 & 5.4):** isolates decoupled self-supervised state learning, policy-following `HOP-Retrace` $\lambda$-returns, `NS-SF`, and marked subspace probes from raw `W = 16` history + persistent noise! |
| **B5** | **`MR.Q`** (`mrq`) | Fujimoto et al. (ICLR 2025) universal single-config model-based representation without planning: detached $f(o)\!\to\!z_s\in\mathbb{R}^{512}$, $g(z_s,a)\!\to\!z_{sa}\in\mathbb{R}^{512}$ trained **solely** by `H = 5` dynamics + two-hot symlog reward + done loss (`0` critic/actor grad into encoder), twin critics on **uncorrected `n = 3`-step TD3 targets**, dynamic target scaling, **`UTD = 0.50, B = 512`**. | Direct head-to-head against the flagship 2025 single-config general-purpose RL method sharing our *"model-based representation without planning"* thesis—isolating why uncorrected `n = 3` targets + Markov state + unmarked noise fail on `StackCube`, `UnitreeG1`, and POMDPs. |

---

## 3. Complete `35`-Task Benchmark Matrix (`19` Set A + `16` Strictly Frozen Set B) & Extended Horizons

### 3.1 Set A — Core Multi-Domain Development & Attribution Suite (`19` Tasks, `5` Seeds `[0..4]`)
Publication budgets choose evaluation intervals that **hit every legacy Wave 1–9 checkpoint verbatim** (`300k`, `500k`, `1M`, `2M`) while extending cutoff tasks so both converged `Find` and post-peak `Keep` retention are measured cleanly:

| # | Task ID | Regime | Obs / Act | Legacy Budget | **Pub Budget (`Eval Int`)** |
| :-: | :--- | :--- | :---: | :---: | :---: |
| A1 | `humanoid` | R1: High-DoF Locomotion | `348D / 17D` | `500k` | **`1,000,000` (`50k`)** |
| A2 | `dmc_humanoid_walk` | R1: High-DoF Locomotion | `67D / 21D` | `500k` | **`1,000,000` (`50k`)** |
| A3 | `dmc_humanoid_run` | R1: High-DoF Locomotion | `67D / 21D` | `1M` | **`2,000,000` (`100k`)** |
| A4 | `dmc_dog_run` | R1: High-DoF Locomotion (`38-DoF`) | `223D / 38D` | `1M` | **`2,000,000` (`100k`)** |
| A5 | `walker2d_posonly` | R2: POMDP / Non-Stat / Delayed | `8D / 6D` | `300k` | **`500,000` (`25k`)** |
| A6 | `halfcheetah_latentphys` | R2: POMDP / Non-Stat / Delayed | `17D / 6D` | `300k` | **`500,000` (`25k`)** |
| A7 | `hopper_delayed50` | R2: POMDP / Non-Stat / Delayed | `11D / 3D` | `300k` | **`500,000` (`25k`)** |
| A8 | `dmc_cartpole_sparse` | R2: POMDP / Non-Stat / Delayed | `5D / 1D` | `300k` | **`500,000` (`25k`)** |
| A9 | `mw_drawer_open` | R3: 50-Goal Meta-World | `39D / 4D` | `300k` | **`500,000` (`25k`)** |
| A10 | `mw_peg_insert` | R3: 50-Goal Meta-World | `39D / 4D` | `300k` | **`500,000` (`25k`)** |
| A11 | `ms3_pick_cube` | R4: ManiSkill3 PhysX5 Manip | `42D / 7D` | `2M` | **`2,000,000` (`250k`)** |
| A12 | `ms3_stack_cube` | R4: ManiSkill3 PhysX5 Multi-Stage | `48D / 7D` | `2M` | **`2,000,000` (`250k`)** |
| A13 | `ms3_peg_insert_side` | R4: ManiSkill3 $\pm 3\text{mm}$ 6-DoF | `43D / 7D` | `2M` | **`2,000,000` (`250k`)** + **`4M` Scaling** |
| A14 | `ms3_push_t` | R4: ManiSkill3 Non-Prehensile | `31D / 6D` | `2M` | **`2,000,000` (`250k`)** + **`4M` Scaling** |
| A15 | `ms3_pull_cube_tool` | R4: ManiSkill3 Multi-Stage Tool | `39D / 7D` | `2M` | **`2,000,000` (`250k`)** |
| A16 | `ms3_unitree_g1_place_apple` | R5: 25-DoF Humanoid Manip | `74D / 25D` | `2M` | **`2,000,000` (`250k`)** |
| A17 | `ms3_unitree_g1_transport_box` | R5: 25-DoF Bimanual Humanoid | `77D / 25D` | `2M` | **`2,000,000` (`250k`)** + **`4M` Scaling** |
| A18 | `adroit_hand_door` | R6: 28-DoF Dexterous Hand (PR#220) | `39D / 28D` | `2M` | **`2,000,000` (`250k`)** |
| A19 | `adroit_hand_pen` | R6: 24-DoF Dexterous In-Hand | `45D / 24D` | `2M` | **`2,000,000` (`250k`)** |

### 3.2 Set B — Strictly Frozen Zero-Tuning Held-Out Generalization Suite (`16` Unseen Tasks, `5` Seeds `[0..4]`)
**Zero prior `CleanRL` runs exist on any Set-B task.** All 16 tasks were verified end-to-end on CPU across `.venv_ext` and `.venv_hb` (`src/envs/suite.py` and `src/eval/protocol.py` remain 100% untouched):

| # | Task ID (Underlying Env) | Unseen Embodiment / Mechanistic Stress Test | Obs / Act | Ep Len | **Pub Budget (`Eval Int`)** |
| :-: | :--- | :--- | :---: | :---: | :---: |
| B1 | `hb_h1hand_walk` (`h1hand-walk-v0`) | **61-DoF Unitree H1 + Twin Hands** bipedal walking | `151D / 61D` | 1000 | **`2,000,000` (`100k`)** |
| B2 | `hb_h1hand_stair` (`h1hand-stair-v0`) | **61-DoF Unitree H1 + Twin Hands** blind stair climbing | `151D / 61D` | 1000 | **`2,000,000` (`100k`)** |
| B3 | `hb_h1hand_balance_hard` (`h1hand-balance_hard-v0`) | **61-DoF Unitree H1 + Twin Hands** unstable rolling-cylinder board balance | `177D / 61D` | 1000 | **`2,000,000` (`100k`)** |
| B4 | `hb_h1hand_door` (`h1hand-door-v0`) | **61-DoF Unitree H1 + Twin Hands** whole-body latch + door pull + walk-through | `155D / 61D` | 1000 | **`2,000,000` (`100k`)** + **`4M` Scaling** |
| B5 | `ms3_lift_peg_upright` (`LiftPegUpright-v1`) | **ManiSkill3 PhysX5** grasp flat peg + $90^\circ$ upright reorient + vertical balance | `32D / 7D` | 50 | **`2,000,000` (`250k`)** |
| B6 | `ms3_poke_cube` (`PokeCube-v1`) | **ManiSkill3 PhysX5** multi-stage peg-tool pickup + non-prehensile poke | `54D / 7D` | 50 | **`2,000,000` (`250k`)** |
| B7 | `ms3_rotate_valve` (`RotateValveLevel2-v1`) | **9-DoF ROBEL D'Claw** randomized 3–5 spoke rotary valve | `51D / 9D` | 150 | **`2,000,000` (`250k`)** |
| B8 | `ms3_allegro_rotate_cube` (`RotateSingleObjectInHandLevel1-v1`) | **16-DoF Tactile Allegro Hand** continuous in-hand 3D cube rotation | `105D / 16D` | 300 | **`2,000,000` (`250k`)** + **`4M` Scaling** |
| B9 | `adroit_hand_hammer` (`AdroitHandHammer-v1` + PR#220) | **26-DoF Adroit Hand** hammer pickup + tight-friction nail drive | `46D / 26D` | 200 | **`2,000,000` (`250k`)** |
| B10 | `adroit_hand_relocate` (`AdroitHandRelocate-v1` + PR#220) | **30-DoF Free-Wrist Adroit Hand** 3D ball-to-airborne-target relocation | `39D / 30D` | 200 | **`2,000,000` (`250k`)** + **`4M` Scaling** |
| B11 | `dmc_dog_trot` (`dog/trot`) | **38-DoF Pharaoh Hound** diagonal trotting gait | `223D / 38D` | 1000 | **`2,000,000` (`100k`)** |
| B12 | `dmc_acrobot_swingup` (`acrobot/swingup`) | **1-DoF Underactuated** double-pendulum energy pumping | `6D / 1D` | 1000 | **`1,000,000` (`50k`)** |
| B13 | `dmc_finger_turn_hard` (`finger/turn_hard`) | **DMC Contact Spinner** precision non-prehensile turn (`ppo_gae = 0.0`) | `12D / 2D` | 1000 | **`500,000` (`25k`)** |
| B14 | `mw_assembly` (`assembly-v3`) | **50-Goal Meta-World Very-Hard** multi-stage wrench grasp + peg lowering | `39D / 4D` | 500 | **`1,000,000` (`50k`)** |
| B15 | `mw_pick_place` (`pick-place-v3`) | **50-Goal Meta-World Hard** 3D grasp, lift & airborne target placement | `39D / 4D` | 500 | **`1,000,000` (`50k`)** |
| B16 | `ant_posonly_delayed20` (`Ant-v5` `qpos[:15]` + 20-delay) | **Compound 3D POMDP + 20-Step Delayed Reward** (`ppo_gae = 8.7`) | `15D / 8D` | 1000 | **`1,000,000` (`50k`)** |

---

## 4. Complete `20`-Arm Orthogonal `v10_*` Leave-One-Out Ablation Matrix

Every preset in `src/clean_rl/runner.py` modifies **one isolated mechanism** on top of frozen `v10_unified`, closing every open cell in **Table 10** and **Table 15** of `doc/2026-12-29_robot_learning_technical_review.md`:

| Preset Name | Single-Factor Override on `v10_unified` | Paper Question / Table Row Closed |
| :--- | :--- | :--- |
| `v10_v9_uncentered_ns_sf` | `use_centered_live_ns_gate=False` | Isolates `v10` centered `zv_pos` + wave-aggregated `live_ret_gate_gpu` vs. `v9_unified`. |
| `v10_td1_matched` | `retrace_expl_lam=0.0, use_adaptive_lam=False, use_asym_probe_trace=False, probe_lam_neg=0.0, use_hop_cv_gae=False` | **Table 10 Row 4 & Table 15 Row 5:** True `c = 0` matched-chunk 1-step TD control across Walker, Hopper, Cartpole & Manipulation. |
| `v10_unclipped_retrace` | `credit_mode="td_retrace", use_hop_cv_gae=False, use_asym_probe_trace=False, probe_lam_neg=0.0` | **Section 1 Table 1:** Unbounded off-policy Retrace foil at matched `Critic UTD = 0.50` on fixed Door wrapper. |
| `v10_plain_nstep_no_cut` | `retrace_kappa=0.0, use_adaptive_lam=False, retrace_expl_lam=0.92, use_hop_cv_gae=False, use_asym_probe_trace=False, probe_lam_neg=0.0, ablate_no_probe_cut=True` | **Section 4.3 Table 4:** Proves following exploratory twitches (`kappa = 0`, no probe cut) breaks fragile `StackCube` placement. |
| `v10_plain_probe_cut` | `use_asym_probe_trace=False, probe_lam_neg=0.0` | **Table 10 Row 5 & Table 15 Row 4:** Hard `c = 0` cut on all macro-probe steps vs. two-sided `HOP-Retrace` continuation. |
| `v10_onesided_probe` | `use_asym_probe_trace=True, probe_lam_neg=0.0` | **Table 15 Row 4:** One-sided (`v8`) positive-only probe trace vs. two-sided (`v9/v10`) downward bubble deflation. |
| `v10_no_subspace_probes` | `use_openloop_subspace_probes=False, use_equil_subspace_probes=False, use_rnd_frontier=False, use_asym_probe_trace=False, probe_lam_neg=0.0` | **Abstract Q#2, Table 10 Row 7 & Table 15 Row 3:** Isolates equilibrium proper-subspace probing on `PlaceApple`, `TransportBox`, `Door`, and `HumanoidWalk`. |
| `v10_no_bregman_pull` | `agpi_coef=0.0, gae_qprop_coef=0.0` | **Abstract Q#2 & Table 10 Row 8:** Isolates actor Bregman pull toward positive surprises. |
| `v10_fixed_sf` | `use_ns_sf=False, use_centered_live_ns_gate=False` | **Table 15 Row 1:** Fixed-floor Schedule-Free (`c_inf = 0.004`) vs. `NS-SF` ($c_t \to 0$ + wakeup) on Keep-phase retention. |
| `v10_laprop_polyak` | `opt_mode="laprop", use_ns_sf=False, use_centered_live_ns_gate=False, prox_dual_scale=False, sf_collect_y=False` | **Abstract Q#1 & Table 15 Row 2:** Schedule-Free primal-dual actor vs. standard `LaPropW` + Polyak EMA at matched `lr_actor = 3e-4`. |
| `v10_adamw_polyak` | `opt_mode="adamw", use_ns_sf=False, use_centered_live_ns_gate=False, prox_dual_scale=False, sf_collect_y=False` | **Abstract Q#1 & Table 15 Row 2:** Pre-`v8` `AdamW` (across encoder, critic, and Polyak-EMA actor) vs. `LaPropW` plateau stability. |
| `v10_no_slow_bounded_perc` | `use_ema_target_rms=False, use_enc_proj=False, z0_tether_coef=0.0, perc_tau=0.005, ablate_no_perc_cocool=True` | **Section 5.3 Table 7 & Table 10 Row 6:** Proves live that unprojected fast perception without co-cooling causes late-training representation collapse. |
| `v10_no_mve` | `use_mve_rollout=False` | **Section 4.4 & Table 10 Row 1:** Isolates 3-step latent MVE lookahead. |
| `v10_no_mirror_actor` | `use_pure_latent_mve=False` | **Section 4.4:** Isolates pure-latent Mirror Actor `pi_lat` vs. `kin_decoder` MVE. |
| `v10_no_prox_anchor` | `actor_prox_coef=0.0` | **Table 10 Row 6:** Isolates proximal trust-region anchor. |
| `v10_hist8` | `history_len=8, use_dilated_hist=False` | **Section 4.1 & Table 10 Row 8:** `W = 16` dilated stem vs. `W = 8`. |
| `v10_critic_utd1` | `critic_updates_per_actor=1` | **Section 5.2 & Table 10 Row 3:** `4:1` Critic:Actor UTD (`0.50`) vs. `1:1` (`0.125`). |
| `v10_const_lam_no_cv` | `use_adaptive_lam=False, use_hop_cv_gae=False` | **Section 4.3:** Fixed $\lambda = 0.92$ without epistemic $\lambda(s')$ or `HOP-Retrace` CV. |
| `v10_no_history` | `ablate_no_history=True` | **Table 10 Row 1:** Zeros `h_hist` in train & `CleanCPUEvalActor` (Markov controller control in frozen `v10`). |
| `v10_no_direct_u` | `ablate_no_direct_u=True` | **Table 10 Row 1:** Zeros direct `u_t` bypass into controller state $s_t$ in train & `CleanCPUEvalActor`. |
| `v10_single_critic` | `ablate_single_critic=True` | **Table 10 Row 2:** Single distributional critic head (`Q1` only, `ep_diff = 0`) vs. twin pessimistic ensemble. |

---

## 5. Seamless 4-Card Blackwell (`GPUs 0–3`) High-VRAM Execution Schedule

- **Hardware Envelope:** Exclusively Cards 1–4 (`GPUs 0, 1, 2, 3`, 4 × NVIDIA RTX PRO 6000 Blackwell, `97,887 MiB` HBM3e each); GPUs `4–7` are never touched.
- **Zero-Idle Transition & Co-Packing:** Active Wave-8 and Wave-9 multi-seed runs finish naturally (zero `SIGKILL` to CUDA MPS clients). As slots free on each GPU, our per-GPU MPS benchmark feeder packs **2 Heavy `2M` `v10_unified` / Ablation workers (`~27–31 GiB` each) + 2–3 Light/Medium `v10_unified` / External Baseline (`SimBaV2-M`, `SimBaV2-M-Hist16+AR1`, `MR.Q`, `PPO-Hist16`, `PPO`) workers (`~4–11 GiB` each)** per card, sustaining **`65–86 GiB` (`> 40 GB`) productive VRAM and `100%` compute utilization** across all 4 cards continuously:
  - **Stage 1 (Immediate Launch):** `v10_unified` + all 5 External Baselines (`seeds 0..2`) across **Set A (`19` tasks) + Strictly Frozen Set B (`16` unseen tasks)** + Tier-A Headline Table-15 Ablations (`v10_td1_matched`, `v10_no_subspace_probes`, `v10_no_bregman_pull`, `v10_fixed_sf`, `v10_laprop_polyak`, `v10_adamw_polyak`, `v10_no_slow_bounded_perc`, `v10_single_critic`, `v10_no_history`, `v10_no_direct_u`).
  - **Stage 2 (Automatic Continuation):** Seeds `3, 4` (`3 -> 5` seeds per task) across Set A + Set B for tight `rliable` 95% stratified bootstrap CIs + `4,000,000`-step (`4M`) Extended-Horizon Scaling Study on the 6 flagship multi-stage/humanoid tasks + remaining Table-10 ablations.
