# `CleanRL v11` (`v11_unified`): Honest Miss Report, De-Conservatized Principles & Audited Full-Benchmark Plan

**Date:** 2026-12-30  
**Inputs Synthesized:**
- User audits: `doc/2026-12-30_v10_slowdown_ablations_and_fix.md` & `doc/2026-12-30_v10_implementation_inventory.md`
- 5 Independent CPU-Only Forensic & Design Subagents:
  - `Failure Diagnostician 1` (`50f2445c-c394-4972-8840-6cb2e4e1d723`): NS-SF Find-Phase Freezing & Dual-Proximal Gradient Reversal
  - `Failure Diagnostician 2` (`e4afe636-003a-4f29-8463-edf0e61e3e4b`): CPU Rollout Physics & Multi-Stage Reward Landscapes
  - `Failure Diagnostician 3` (`9514e182-9591-4b36-ab7e-1e205c93ad46`): Dormant AGPI/Q-Prop & Probe Asymmetry Forensics
  - `Auditor C` (`616a96d0-81cc-4bd9-abe5-68b39ab6432c`): 60-Checkpoint Empirical & Line-by-Line Code Auditor
  - `v11 Simplicity & Anti-Conservatism Reviewer` (`01344c9e-e0bd-4d72-ba30-4150f2bc82b2`): Anti-Bloat & Edge-Case Critique

---

## 1. Report Misses First (What We Got Wrong in `v9` & `v10`)

1. **Miss 1 — Over-Protective Conservatism Piled Six Brakes Onto the Same Actor:**
   - To keep narrow locomotion gaits steady after plateauing (`walker2d_posonly = 3,534`, `humanoid = 7,916`, `hopper_delayed50 = 2,464`), all we actually needed was **averaging the evaluated policy `x_t` more smoothly once returns stopped rising**.
   - Instead, `v9` and `v10` simultaneously piled on **six conservative brakes** that choked learning speed itself:
     1. Cut `actor_lr_scale` by `-40%` (`1.67 -> 1.0`).
     2. Added an unscaled dual leash `eta_z = 0.001` while letting `c_t -> 1e-4`, destroying $\frac{0.001}{c_t + 0.001} = 76\%\text{--}93\%$ of every actor step before reaching `x_t` (`0.08x–0.14x` of `v8` speed!).
     3. Multiplied the proximal penalty `5x` (`prox_dual_scale = True`: `0.15` vs `0.03`), producing an opposing spring gradient **`4.2x–6.1x` larger than the critic policy gradient** at just a `2.1%` action offset (`cos(g_J, g_tot) = -0.654` on `mw_assembly s0`).
     4. Co-cooled the perception target encoder and observation normalizer down to `0.75 * c_t ~ 1e-4` (`4,400+` updates of representation lag, while mixing live and target normalizers across `z0_tether_loss`).
     5. Added `-0.50` downward probe value deflation (`probe_lam_neg = 0.50`) with zero dead-zone + forced `100%` of `>5`-joint probes to stay centered around the stuck policy `det_np` (`use_prop_probe_dims = True`), breaking `v8`'s `93.8%` bimanual lift on `ms3_unitree_g1_transport_box` (`-> 0.0%`).
     6. Over-gated both saddle-crossing pulls (`eta_gae = 0.07 * denom = 38.5 sigma` on `mw_assembly`; `w_agpi` `-0.5 * |Q1_targ - Q2_targ|` target-lag Catch-22), leaving `w_gae = 0.0` and `w_agpi = 0.0` across multi-stage bottlenecks while causing post-solve false reopenings when `denom` shrank on `ms3_lift_peg_upright` and `dmc_cartpole_sparse`.

2. **Miss 2 — Systemic Learning-Speed Slowdown Beyond `0%` Failures (`2026-12-30_v10_slowdown_ablations_and_fix.md` §2):**
   - Because `dv_ns - dbar_v` measured second-derivative value *acceleration* ($\ddot{V}$) rather than return rise, `c_t` cooled below `0.0005` at `100k–300k` steps while policies were still actively climbing — slowing `mw_peg_insert` (`0.06` vs `v8` `0.67` @ `300k`), `dmc_cartpole_sparse` (`653` vs `826` @ `300k`), `halfcheetah_latentphys` (`1,255` vs `1,784` @ `300k`), `hb_h1hand_door` (`+67 -> +11 / 100k`), and `dmc_dog_trot` (`+101 -> +21 / 100k`).

3. **Miss 3 — Violent `8`-Step Snap Reopening Crashed Solved Policies (§3.3 + `Reviewer 01344c9e`):**
   - Whenever `g_pre` or `zv_pos` snapped `ns_sf_gate -> 1.0` late (`dmc_cartpole_sparse s2 @ 475k`), `kappa_w = 0.08` (`20x` `c_max`) jumped `c_t: 0.0006 -> 0.0039` in ~10 updates. Because `actor_prox` constrained `tanh(mu)` without tethering `log_std`, dual `z_t`'s unconstrained `log_std` had drifted down behind `x_t`, collapsing `log_std: -1.08 -> -2.19` and crashing eval return `795 -> 279`.

4. **Miss 4 — Upstream Benchmark & Daemon Findings (§6 + `Diagnostician 2`):**
   - `ms3_rotate_valve` (`IQM = 104.4, succ = 0%`): `100 Hz` PhysX 5 substep hooks proved an upstream PhysX 5 TGS isometric 3-finger self-wedge where `dqpos/dt = 0.0066 rad/s` (locked) yet solver `valve.qvel = +1.06 rad/s`, earning `104.4 > 78.7` (true global MDP reward optimum; we keep all task rewards 100% untouched for baseline fairness).
   - `simbav2_sac_m_hist16_ar1` crashed on `ms3_allegro_rotate_cube` at `12:10` (9 min before commit `474efe2`'s upstream `0/0 = NaN` gimbal-lock guard) and was never retried by `run_v10_paper_daemon.py`.
   - `ns_alpha = 2/3` in `CapturableDiscountedSFLaPropW` landed stationary `c_t` at $c_{\max}^{1/3} c_{\min}^{2/3}$ instead of $c_{\min}$ whenever $c_{\min} > 0$, `encoder.rew_head` lacked Gaussian zero-centering bias, and `collector_ep_return_mean` logged `0.0` instead of `None` when no episode ended in an interval.

---

## 2. `CleanRL v11` (`v11_unified`): Three Simple, De-Conservatized Principles (`0` Per-Task Switches)

Every `v11` change sits behind 4 flat default-`False` flags in `src/clean_rl/config.py`, keeping `v8_opt_unified`, `v9_unified`, and `v10_unified` bit-for-bit reproducible while stripping away `v9/v10`'s over-conservatism:

### Principle 1: Cool *Only* When Actual Return Stops Rising, and Recover Smoothly (`use_v11_return_cooling=True`)
- **Delete critic Q-gate (`zv_pos`, `zl_pos`), dead gradient-drift sensor (`r_drift_max`, `0/57` active), and `g_breg` cross-reopening.**
- **Ground-Truth Return-Climb Signal (`rise` in `[0, 1]`) with High-Water-Mark Frontier Guard:** Track clean-worker episode returns with env-step-paced Two-Scale EWMAs (`8k / 24k / 96k` env steps, invariant between `50`-step ManiSkill and `1,000`-step DMC/Humanoid episodes). Hold `rise = 1.0` until `live_ret_waves >= 2` (so `1,000`-step tasks never pre-cool before two episodes finish), then weight by a running high-water-mark frontier factor `w_front` (`live_ret_peak_f`) so recovering from a noisy collector dip on an already-reached plateau never flushes plateau averaging:
  $$\text{rise} = \min\!\left(\operatorname{clamp}\!\left(\frac{z_{\text{ret}} - 1.35}{1.50},\, 0,\, 1\right),\; \operatorname{clamp}\!\left(\frac{z_{\text{fast}} - 0.85}{1.25},\, 0,\, 1\right)\right) \cdot \operatorname{clamp}\!\left(1 + \frac{\bar{R}_{\text{fast}} - R_{\text{peak}}}{0.75\,\sigma_{\text{med}}},\, 0,\, 1\right)$$
- **Pause Cooling & Smooth Recovery (`ns_sf_c_min = 0.0004`):**
  $$E_t \leftarrow \min\!\Big((1 - c_{\max}\,\text{rise})\,E_{t-1} + (1 - \text{rise})\,c_{\max}\,W_{\text{floor},t-1},\;\; r_{\max}\,W_{\text{floor},t}\Big), \quad r_{\max} = \left(\frac{c_{\max}}{c_{\min}}\right)^{1/\alpha_{\text{ns}}} - 1$$
  Cooling pauses while return is advancing to new highs, recovers smoothly (`~173`-update half-life, `max 25-update jump <= 1.07x` vs `6.5x` in `v10`), and lands cleanly at `c_min = 0.0004` (`10x` variance averaging on `walker2d`/`hopper`/`humanoid` plateaus, never `1e-4` coma).

### Principle 2: Cooling Smooths `x_t` Only — It Must Never Reduce Learning Speed
- **Scale-Invariant Coupled Leash (`ns_sf_coupled_leash = True`, `ns_sf_dual_leash = 0.15`):**
  $$\eta_z(t) = 0.15\,(1 - \text{rise})\,c_t\,w_{\text{lr}} \implies \frac{c_t}{c_t + \eta_z(t)} \ge \mathbf{87.0\%} \quad \forall\, c_t > 0$$
- **Restore Fast Actor LR:** `actor_lr_scale = 1.50` (`lr_actor = 4.5e-4`, vs `1.0` in `v10`).
- **Remove `5x` Proximal Multiplier:** `prox_dual_scale = False` (plain `v8` `1x` `actor_prox_coef = 0.03` on `(pi_det - a_det_ema)^2 + 0.10 * (lstd - lstd_ema)^2`, preventing shadow `log_std` drift in `z_t` without any free-ball kink or `5x` gradient reversal).
- **Unfreeze Perception:** `ablate_no_perc_cocool = True` (fixed `perc_tau = 0.003`; bounded SimBaV2 encoder row caps + `0.25` `z0_tether` already prevent drift without `4,400`-update representation lag).

### Principle 3: Unblock Saddle-Crossing & Remove Negative Probe Conservatism (`use_v11_saddle_and_probes=True`)
- **State-Calibrated Residual `w_gae` + 4-Critic Min-Witness `w_agpi`:**
  - `sigma_gae = max(gae_res_std_ema, 0.5 * v_ep_0, 0.008 * |v_pi_0|, scale_floor)` prevents zero-reward MAD collapse on `dmc_cartpole_sparse` while slashing `mw_peg_insert`/`mw_assembly` `eta_gae = 2.75 * sigma_gae` by `7x–15x` (including recent macro-probe transitions with a `0.35` cap).
  - `w_agpi` drops the OOD `-0.5 * |Q1_targ - Q2_targ|` Catch-22 on `exact_g` while keeping `min(q_on_pre, q_targ_min, G_tgt)` and `agpi_scale = min(denom, max(24 * sigma_gae, 8 * v_ep_0 + scale_floor))` (`< 0.01%` stationary noise FP).
- **De-Conservatized Subspace Probing (Standard `(16, 41)` Cooldown Untouched):**
  - `probe_lam_neg = 0.0` (removes `-0.50` downward probe deflation).
  - `use_prop_probe_dims = False` (`k_max = min(d_a // 2, 5)` with 50/50 local/global `U(-0.9, 0.9)` bimanual probes on `TransportBox`).
  - Residual-capped intra-probe `eta_p = v_ep_next + min(0.05 * s_base, 2 * sigma_gae)` + cliff-safe global novelty escape (`-2.5x` tolerance across all `K_c = 4` candidates) on `probe_veto_cnt >= 4` (`mw_assembly` canyon) + `init_rew_bias_gaussian = True`.

---

## 3. Registered Presets & Daemon Upgrades

- **Primary Unified Algorithm:** `v11_unified` (run across all 35 tasks — 19 Set A + 16 Set B — alongside reusable external baselines; paper explicitly notes `v11_unified` was developed after observing `v10_unified`'s frozen Set-B results).
- **Slowdown & Mechanism Attribution Presets (`src/clean_rl/runner.py`):**
  - On `v10_unified` (§4.2): `v10_no_dual_leash`, `v10_no_prox_dual_scale`, `v10_actor_lr_scale_1p67`, `v10_no_perception_cocool`, `v10_averaging_floor`, `v10_with_v8_actor`.
  - On `v11` (§5): `v11_cool_when_return_flat`, `v11_leash_scaled_to_weight`, `v11_cool_when_return_flat_and_leash_scaled`, `v11_fixed_sf`, `v11_no_saddle_unblock`.
- **Daemon & Aggregator Fixes (`scripts/run_v10_paper_daemon.py`, `src/eval/paper_benchmark.py`):**
  - Validates finished JSON existence & budget completion on worker exit, retries failed/crashed workers once automatically, logs daemon output to `daemon_<algo>.log`, summarizes all `v11_unified` + `v10_unified` + 5 baselines + all `v10_*/v11_*` ablations, and logs `collector_ep_return_mean = None` when no episode ends in an interval.

---

## 4. Phase-2 Roadmap: Minimal-Tricks, Shortest-Code Distillation (`CleanRL-Minimal`) *Before* Full Publication Matrix

Following our two-stage late-phase strategy (*first achieve strong scores across all 35 tasks with `v11_unified`, then distill to minimal tricks and shortest code at comparable performance before executing the complete multi-seed baseline matrix*), `scripts/run_v10_paper_daemon.py --phase v11_then_simplify` schedules:

1. **Tiers 0 & 1 (`v11_unified` across ALL 35 benchmark tasks, `seeds 0..2`):** Validates both subtle-slowdown / multi-stage tasks and locomotion plateau guards across the full 19 Set-A + 16 Set-B menu.
2. **Tier 2 (Empirical Minimalist Distillation Probes — Ahead of 500+ Baseline Jobs):**
   - `v11_min_no_mve` (`use_mve_rollout=False`): Tests deleting the entire 3-step MVE rollout + `pi_lat` + `v_ctrl` subsystem (~220 lines, ~35% of update FLOPs).
   - `v11_min_simple_td_lambda` (`use_adaptive_lam=False, use_hop_cv_gae=False`): Tests collapsing the 4,096-row `critic_targ` HOP-CV forward pass + epistemic $\lambda(s')$ into a single constant-$\lambda=0.92$ excess-deviation TD($\lambda$) trace (~70 lines).
   - `v11_min_one_bregman` (`agpi_coef=0.0`): Tests deleting `w_agpi` and its 4-critic gating (~30 lines) now that `w_gae` covers macro-probe surprises directly.
   - `v11_min_dropguard_no_rnd_filter` (`use_rnd_frontier=False, probe_stag_eff_thr=-1.0, kin_cur_weight=0.0`): Tests deleting the `StationaryRND` network, pose-efficiency filter, and kinematic curiosity weight (~140 lines), keeping only matched value drop-guard with uniform tie-break.
   - `v11_min_plain_perc` (`z0_tether_coef=0.0, use_enc_proj=False`): Tests deleting encoder row-norm projection and `z0_tether`.
   - **Immediate ~650-Line Zero-Risk Dead-Branch Purge:** Strip all inactive Wave 1–10 branches identified in `doc/2026-12-30_v10_implementation_inventory.md` (`block_mixed`, `pol_follow`, `td_retrace`, `exact_is`, `enc_snap`/`actor_snap`, `expl_optimism_beta`, unused buffer columns `beh_logp`/`is_on_policy`/`coll_noise_rms`, legacy `zv_pos`/`zl_pos`/`r_drift_max`, and perception co-cooling) to produce a compact, self-contained `CleanRL-Minimal` implementation before running the full 5-seed publication benchmark.
