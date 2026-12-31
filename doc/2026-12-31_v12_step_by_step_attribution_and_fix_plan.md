# Step-by-Step Plan to Attribute and Solve the Version 12 Drops (Revised After Plan Audit)

Date: 2026-12-31

Context: Revised execution plan incorporating all seven fixes from [2026-12-31_v12_attribution_plan_audit.md](./2026-12-31_v12_attribution_plan_audit.md) on top of [2026-12-31_v12_performance_drop_diagnosis.md](./2026-12-31_v12_performance_drop_diagnosis.md).

---

## 1. Pre-Launch Requirements and Working Rules

Version 12 changed at least **17 mechanisms at once** (per the diagnosis list). Among the runs where `v12_unified` found the task (`66%` find rate vs `88%` in `v11_unified`), post-peak retention was `96.4%`, with clear stability on `dmc_cartpole_sparse`, `dmc_dog_trot`, and matching `100%` on `ms3_peg_insert_side`. However, `dmc_humanoid_walk`, `dmc_humanoid_run`, `ms3_allegro_rotate_cube`, `dmc_acrobot_swingup`, `hopper_delayed50`, and `mw_peg_insert` dropped or slowed, and only one mechanism (the actor's value divisor on Allegro) is pinned down so far.

Before any GPU job is launched, four hard pre-conditions apply:

1. **Zero evaluation-protocol diffs and verified bit-identity against commit `81b8ba0`:**
   - `git diff -- src/envs/suite.py src/eval/protocol.py src/eval/paper_benchmark.py` must be **`0` lines**. Shortened attribution budgets (`500k` on `dmc_humanoid_walk`, `1M` on `ms3_allegro_rotate_cube`) use `paper_benchmark.py`'s existing `--budget-override` and `--eval-interval-override` flags and write to isolated subdirectories (`wave1_500k`, `wave1_1m`).
   - Both `v12_unified` (`v12_minimal.py`) and `v11_unified` (`trainer.py`) must pass an automated CPU trajectory check (`test_bit_identity_vs_81b8ba0` in `src/clean_rl/tests.py`) verifying **exact checkpoint, loss, scale, and gradient-norm equality** against `git show 81b8ba0` over `2,048` steps, and all working-tree edits must be **committed before launching**.
2. **True single-change attribution arms plus an "all restorations together" arm (`v12_attr_ALL`):**
   - Multi-part arms are split (`Run A` changes **only** the actor's divisor `denom`, leaving MVE `s_base_mve` and probe `s_sc` untouched; `Run C` is split into `C1` learning rate and `C2` anchor; `Run G` is split into `G1` `HOP-CV` control variate and `G2` trace cut; broken collector-freezing `Run E` is dropped in favor of `E2` live-actor collection).
   - `v12_attr_ALL` switches on all restorations together on `dmc_humanoid_walk` (`500k`), `dmc_acrobot_swingup` (`1M`), and `ms3_allegro_rotate_cube` (`1M`) so we immediately know whether the cause sits inside our matrix or outside it (even when two restorations are jointly required).
3. **Measure candidate estimators passively before choosing replacements:**
   - Wave 1 adds **zero new tuned replacement formulas**. Instead, every Wave-1 run passively logs all candidate value divisors (including the 0-constant, 0-extra-pass recent replay action-contrast $\operatorname{RMS}(Q(s, a_{\text{buf}}) - Q(s, a_{\text{det}}))$ on `B_rec`), both noise estimates (one-sided `-3*sigma`, two-sided `±3*sigma` reusing the existing `3.0`, and `1.4826 * MAD`), `alpha` floor/ceiling binding rates (`alpha_min = 1e-4`, `alpha_max = 0.25`), `eff_actor_step_ratio`, and **both averaged-policy (`iqm_return`) and live-actor (`live_iqm_return`) evaluation scores**.
4. **Statistical power and pre-registered decision rules (Section 3 below):**
   - Establish baseline separation with **8 seeds** on yes-or-no `dmc_humanoid_walk` (`500k` steps; `s0` `1M` in `results_dir` is evaluated on its `step <= 500k` prefix where `v11` took off at `200k` and `v12` stayed `<= 2.21`) and **5 seeds** on bimodal `hopper_delayed50` and `dmc_acrobot_swingup` (with `mw_peg_insert` completed to 5 seeds before any Wave-2 `mw_peg_insert` comparison) before judging single arms.

---

## 2. Corrected Factual Baseline and Measured Costs

All overstatements flagged in Section 2 of the plan audit are corrected here:

1. **Allegro normalizer inflation (`ms3_allegro_rotate_cube_seed0_final.pt`):**
   - In the final checkpoint, removing `rms_outlier_sigma = 8.0` left `25` observation dimensions inflated `>5x` vs `v11_unified` (`3,368x`, `18,268x`, and `943x` on tactile dims `68–70`; `8.8x–19.9x` on cube/fingertip channels; plus joint velocities). Because only final checkpoints exist, we do **not** know when during the 2M steps the tactile spike occurred, and cube-channel variance inflation could be an effect of `98.6%` failed cube drops rather than a cause. `Arm F` (`v12_attr_F_rms_winsor8`) and `Arm AF` (`A + F`) test causality directly at `1M` steps.
2. **Allegro `sigma_td` (`10.58` vs `0.2016`, `52x` larger):**
   - Verified in checkpoints; no per-transition residuals were saved, so no specific outlier magnitude/rate is assumed. Because the same `sigma_td` gates both the Bregman pull (`v12_minimal.py:1010`) and the probe drop-guard (`:1463`), **the two-sided `±3 * sigma_td` noise-estimate arm (`v12_attr_N_twosided_sigma`) belongs in Wave 1**, not after probe attribution.
3. **Probes, `alpha`, and Acrobot:**
   - Probe step share in `v12_unified` is `5.3%–5.9%` on most `act_dim >= 2` tasks and `4.2%–4.7%` on five ManiSkill tasks.
   - On `dmc_humanoid_walk`, `alpha` is `0.016` vs `0.006` at `150k` steps, narrowing to `0.0066` vs `0.0048` by `300k`.
   - On `1D` `dmc_acrobot_swingup`, neither `v11` nor `v12` has probe workers (`75%` full noise / `25%` low noise in both), and `v10_unified` scored `382–414` despite an effective anchor of `0.09–0.15` (`>= 0.08`), leaving the multi-step return (`D`, `G1`, `G2`) and non-actor uses of the scale as primary suspects alongside split `C1`/`C2` and `B2` (`50/50` noise).
4. **Measured wall-clock costs per run (from completed JSON logs):**
   - `dmc_humanoid_walk`: `194–239 min` at `1M` steps (`~100–120 min` at `500k` steps).
   - `ms3_allegro_rotate_cube`: `406–470 min` at `2M` steps (`~205–235 min` at `1M` steps, where `v11_unified` already reaches `95` vs `7` in `v12_unified`).
   - `dmc_acrobot_swingup`: `~185 min` at `1M` steps.
   - `mw_peg_insert`: `~90 min` at `500k` steps (`~135 min` at `750k`).
   - `hopper_delayed50`: `~75–90 min` at `500k` steps.

---

## 3. Pre-Registered Scoring Metrics and Decision Rules

Written down before Wave 1 starts and computed automatically in every saved JSON:

1. **Continuous horizon-tail metric (`last10pct_iqm_return` & `last10pct_live_iqm_return`):**
   - Mean of all evaluation checkpoints in the **final 10% of the step budget** (`step >= 0.90 * budget_steps`), replacing `late3_iqm_return` (which spanned 25% of training on 2M ManiSkill runs). Both the averaged policy (`iqm_return`) and the live actor (`live_iqm_return`) are logged at every checkpoint so changes to actor speed (`C1`, `C2`, `E2`) cannot be confounded with Polyak/EMA readout lag.
2. **Yes-or-no and bimodal threshold metrics:**
   - `dmc_humanoid_walk` (`500k` budget, `8` seeds): **take-off count out of 8** (`iqm_return > 100`) and **first step at which `iqm_return > 100`**.
   - `hopper_delayed50` (`500k` budget, `5` seeds): **solved count out of 5** (`last10pct_iqm_return > 2000`) and **first step `> 2000`**.
   - `mw_peg_insert` (`500k` budget, `5` seeds): **solved count out of 5** (`last10pct_iqm_return > 4000`) and **first step `> 4000`**.
3. **Simplification & fix acceptance gate (used in Wave 2+):**
   - A task **fails** if its solved count drops by **`>= 2` out of `5` seeds** (`>= 3` out of `8` on `dmc_humanoid_walk`), OR its across-seed mean `last10pct_iqm_return` falls by **more than `1.0` baseline across-seed standard deviation**.
   - A candidate change is **rejected** if **`>= 2` gate tasks fail**, OR if **`1` gate task fails and repeats on fresh seeds** (avoiding the ~47% false-rejection compound tax of requiring `0/6` fluctuations simultaneously).
   - **Held-out anti-overfitting check:** Every **5 accepted changes**, confirm on a fixed **5-task held-out set with fresh seeds**: `dmc_dog_trot`, `dmc_finger_turn_hard`, `mw_drawer_open`, `adroit_hand_relocate`, `ms3_unitree_g1_place_apple`.

---

## 4. Wave 1: Focused Attribution (59 New Runs, ~155–170 Process-Hours, ~10–14 Wall-Clock Hours on GPUs 0–3)

GPUs 0–3 run Wave 1 at Tier 0/1 **ahead of** the remaining external baseline sweep so Wave 1 finishes in ~10–14 wall-clock hours instead of competing with 1,200 baseline jobs.

| Group | Arm(s) & Exact Change | Task & Budget (`eval_interval`) | Seeds (New Runs) | Question Answered |
|---|---|---|---|---|
| **1. Humanoid Baseline Power** | `v11_unified` & `v12_unified` (unmodified) | `dmc_humanoid_walk`, **`500k`** (`25k`) | `s0..7` each (`14` new; `s0` `1M` cached & sliced to `<=500k`) | What is the true take-off rate (`/8`) and take-off step of `v11` vs `v12`? |
| **2. Matrix Sufficiency (`ALL`)** | `v12_attr_ALL` (all restorations on together: `A_all + B2_when_2D+ + C1 + C2 + E2 + F + rec384 + v11_td_lam + v11_ent + N`) | `dmc_humanoid_walk` (`500k`, `25k`)<br>`dmc_acrobot_swingup` (`1M`, `50k`)<br>`ms3_allegro_rotate_cube` (`1M`, `100k`) | `s0,1,2` × 3 tasks (`9` runs) | Does restoring all tracked diffs recover the score? If yes, cause is inside the matrix; if no, cause is outside (e.g., SF optimizer / WM tether / RND). |
| **3. Allegro @ 1M** | `v12_attr_A_actor_div_only` (**actor `denom` ONLY**)<br>`v12_attr_F_rms_winsor8` (`±8σ` Welford clip ONLY)<br>`v12_attr_AF_div_and_rms8` (`A + F` together)<br>`v12_attr_N_twosided_sigma` (two-sided `±3*sigma_td` ONLY)<br>`v11_rev_A_actor_div_only` (`v11` with `v12` **actor `denom` ONLY**) | `ms3_allegro_rotate_cube`, **`1M`** (`100k`) | `A`: `s0,1,2` (`3`)<br>`F`: `s0` (`1`)<br>`AF`: `s0` (`1`)<br>`N`: `s0` (`1`)<br>`Rev-A`: `s0` (`1`)<br>(`7` runs total) | Separates pure actor-divisor shrinkage from normalizer inflation, joint `A+F` necessity, `sigma_td` blowup, and reverse break of `v11` (at half the 2M cost, since `v11` is `95` vs `7` by `1M`). |
| **4. Acrobot Suspects** | `v12_attr_C1_actor_lr45` (`actor_lr_scale = 1.50` ONLY)<br>`v12_attr_C2_prox003` (`actor_prox_coef = 0.03` ONLY)<br>`v12_attr_B2_probes_off_5050` (`clean_worker_frac = 0.50`)<br>`v12_td1` (`1`-step TD ONLY)<br>`v12_attr_G1_hop_cv` (`HOP-CV` control variate ONLY)<br>`v12_attr_G2_trace_cut` (`v11` trace cut ONLY)<br>+ `v11_unified` `s2..4` & `v12_unified` `s3,4` | `dmc_acrobot_swingup`, **`1M`** (`50k`) | `s0,1,2` per arm (`18` runs) + `5` baseline completion runs | Cleanly separates actor LR (`C1`), anchor (`C2`), `50/50` worker noise (`B2`), `TD(1)` (`D`), off-policy control variate (`G1`), and trace cut (`G2`) against 5-seed baselines. |
| **5. Hopper 5-Seed Power & Probes** | `v11_unified` `s3,4` & `v12_unified` `s3,4`<br>`v12_no_subspace_probes` (`probe_worker_frac = 0.0` ONLY) | `hopper_delayed50`, **`500k`** (`25k`) | `s3,4` baselines (`4`) + `Run B` `s0,1` (`2`) (`6` runs total) | Establishes 5-seed solved rate (`>2000`) on Hopper and tests probes-off directly. |

**Explicitly deferred until Wave 1 reports:** `dmc_humanoid_run` (6h/run binary task — wait until `dmc_humanoid_walk` is settled), `Run E` (dropped permanently because it freezes `v12`'s collector), `F2`, `H`, `G` on `walker2d_posonly`, `ms3_push_t`, and individual single-factor arms on `dmc_humanoid_walk` (which only run in Wave 2 if 8-seed `v11` vs `v12` confirms a real take-off gap and `v12_attr_ALL` confirms the cause is inside the matrix, alongside reverse `v11_fixed_sf` / `v11_timer_probes` if needed).

### Candidate Signals Logged Passively on Every Wave-1 Run (`0` New Constants, `0` Extra Critic Passes)
1. **Candidate divisors:**
   - `perc_scale` (`v12` `B_old` `P95 - P05`),
   - `cand_div_v11_min_perc_3mad` (`v11` full-batch `min(P95_B, 3 * MAD_B)`),
   - **`cand_div_q_buf_minus_det_rec`** (Section 5's 0-constant candidate: running RMS of `q_on_actor_pre - q_dir_det_act` on the recent half `B_rec`, both using `0.75 * q_min + 0.25 * q_mean` on values already computed where the critic was trained),
   - `cand_div_clamped_3mad_01perc` (`clamp(3 * MAD_B, 0.10 * P95_B, P95_B)`).
2. **Candidate noise scales:**
   - `sigma_td` (current one-sided `-3*sigma`),
   - **`cand_sigma_td_twosided`** (two-sided `±3*sigma` reusing the existing `3.0`),
   - `mad_sigma_td` (`1.4826 * MAD(r_td_rec)`).
3. **Activity, saturation, and readout lag diagnostics:**
   - `live_iqm_return` alongside `iqm_return` (RNG-isolated),
   - `eff_actor_step_ratio` (share of unshrunk LaProp step size under `eps`),
   - `alpha_at_floor_frac` (`alpha <= 1.05 * alpha_min`) and **`alpha_at_ceil_frac`** (`alpha >= 0.95 * alpha_max`, checking whether `0.25` binds),
   - `w_gae_mean` and `w_gae_active_frac`,
   - `obs_std_max`, `obs_std_gt100_count`, and `obs_std_gt5x_init_count`.

---

## 5. Wave 2 Sequence (Data-Driven, Zero Unmeasured Tuning)

Executed strictly in this order **after** Wave 1 measurements are in:

1. **Outlier clip (`rms_outlier_sigma = 8.0`):** Restore if and only if `Arm F` / `Arm AF` confirms causal benefit on Allegro.
2. **Two-sided `3 * sigma` noise clip:** Make the existing `-3 * sigma` clip two-sided (`[-3*sigma, +3*sigma]`), separating return-target noise (for `w_gae`, if kept) from pure critic-prediction disagreement (for drop-guard, if probes are kept).
3. **Choose the actor value divisor from Wave 1's passive logs:** Prefer a zero-new-constant divisor built from already-computed quantities (`cand_div_q_buf_minus_det_rec`) if its logged trajectory across Allegro, Cartpole Sparse, Acrobot, Hopper, and Humanoid Walk stays well-scaled without plateau collapse or old-penalty inflation; simultaneously inspect `alpha_at_ceil_frac` (`alpha_max = 0.25`).
4. **Delete pull and probes unless an active version proves a clear gain:** Re-test `gae_breg_coef = 0.0` and `probe_worker_frac = 0.0` once `sigma_td` is two-sided; delete whichever does not clear Section 3's pre-registered threshold.
5. **Leave trace decay alone unless `D` / `G1` / `G2` force a change:** Keep constant `0.92` unless Wave 1 proves off-policy trace smearing is the decisive cause on Acrobot/Hopper.
6. **Actor-only `eps` last (`actor_opt_eps`):** Touch `eps` (`1e-5 -> 1e-8`) **only on `actor_opt`** (leaving `enc_opt` and `crit_opt` at `1e-5`), and only if `eff_actor_step_ratio` remains depressed after the divisor is fixed.
