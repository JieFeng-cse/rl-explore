# CleanRL v12 (`v12_unified`): Minimalist Dual-Time-Scale Interaction Learner & Constant Audit

**Date:** 2026-12-30
**Status:** Design specification under independent subagent audit prior to implementation (`1 seed` `v11_unified` completing on Cards 1–4 -> immediate zero-idle transition to `v12_unified` across 35 benchmark tasks + 5 unseen Held-Out Set-C tasks).

---

## 1. Motivation: Why `v12` Replaces `v11_unified`

Across the `1-seed` sweep of `v11_unified`, removing `v10`'s critic/drift snap gates unlocked major breakthroughs on previously stuck tasks (`adroit_hand_hammer` `100%`, `adroit_hand_door` `100%`, `ms3_poke_cube` `100%`, `ms3_lift_peg_upright` `100%`, `mw_peg_insert` `95.8%`, `mw_pick_place` `100%`, `hb_h1hand_walk` `200.1` [>3x `v10`], `hopper_delayed50` `3,011`, `halfcheetah_latentphys` `2,879`), **but** exposed two fundamental problems:

1. **Structural Failures of Primal-Dual Schedule-Free + Heuristic Cooling/Stagnation Gates:**
   - **Primal-dual `z_t -> y_t` collection poisoning (`adroit_hand_relocate`):** Under `c_t -> 0.0004`, the dual iterate `z_t` wandered off-manifold (`||y_t - x_t||_rms = 0.254`), poisoning `y_t` rollouts (`IQM = -5.7` while `x_t` already lifted the ball `63%` of episodes).
   - **Mid-stage dense-plateau freeze (`ms3_unitree_g1_transport_box`, `mw_assembly s1`):** Once Stage-1 reach/contact plateaued, the 21-constant live-return gate cooled `c_t -> 0.0004` (`12.5x` slower target/collector plasticity than `v8_opt_unified`'s `0.005`, which solved `3/3` `TransportBox` seeds!).
   - **False reheats & high-curvature zigzagging (`walker2d_posonly`, `dmc_dog_trot`, `ms3_unitree_g1_place_apple`):** Stochastic wave dips triggered false return-gate reheats (`walker2d s2 -> 1,463`), while weak proximal damping (`0.03`) allowed step-to-step oscillation.
   - **Two `MAD` collapses (`dmc_cartpole_sparse s2`, `dmc_finger_turn_hard`) & noisy AR(1) `w_gae` leak (`dmc_acrobot_swingup`):** Once `>50%` of replay states reached a sparse or solved plateau, both `gae_res_std_ema` and `mad_2std_ema` collapsed `40x–168x` (`denom = 2.25` on `cartpole_sparse s2`, exploding `actor_grad_norm` at `500k`), while `buffer.is_on_policy` was never set for `worker_role == 3`, leaking `50%` high-noise `1.0*std` AR(1) workers into `w_gae`.
   - **Crippled `25%` idle probe workers (`worker_role == 4`):** `use_pose_stag_filter` starved probes to `0.00%–0.70%` on `humanoid`, `dog_trot`, `TransportBox`, `AdroitRelocate`, and `H1Hand`, leaving `25%` of environments permanently stuck on `0.20 * std` micro-noise.

2. **Benchmark-Overfitting Risk from Accumulated Constants (`doc/2026-12-30_version_11_review_and_concerns.md`):**
   - `v10`/`v11` accumulated **~118 non-standard heuristic constants & switches** across `2,671` lines of `trainer.py` and `564` lines of `optimizers.py`.
   - `v12_unified` deletes **all 118 heuristic constants** and implements the entire algorithm in a dedicated, self-contained `~600`-line module (`src/clean_rl/v12_minimal.py`) retaining only **~30 universal RL, architecture, and optimizer hyperparameters**.

---

## 2. The Four Pillars of `v12_unified`

### Pillar 1: Unified `CapturableLaPropW` + Fast Target/Collector `x_targ` + Passive Cascaded Eval Readout `x_eval`
*(Deletes `CapturableDiscountedSFLaPropW`, dual `z_t`, `NS-SF`, perception co-cooling, and the 21-constant return gate — **59 constants deleted**.)*

1. **Single Precondition-First Optimizer (`CapturableLaPropW`) Across All Networks:**
   - Critic (`lr = 3e-4`, `betas = (0.90, 0.995)`), WorldModel (`stem lr = 1.8e-4`, `heads lr = 3e-4`, `betas = (0.90, 0.995)`), and Live Actor $\theta_t$ (`lr = 3e-4` [`actor_lr_scale = 1.0`, unified across networks!], `betas = (0.50, 0.995)`, `u_clip = 3.5`, `wd = 1e-5`) all use `CapturableLaPropW` + SimBaV2 bounded row-norm projection (`cap = 2.0 * init_rn`; non-binding `bounded_proj_min_cap` deleted):
     $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, \qquad u_t = \operatorname{clip}\!\left(\frac{g_t}{\sqrt{v_t / (1 - \beta_2^t)} + \epsilon},\; -u_{\text{clip}},\; u_{\text{clip}}\right)$$
     $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) u_t, \qquad \theta_{t+1} = \Pi_{\mathcal{B}_{2\times}}\!\left((1 - \eta\lambda)\theta_t - \frac{\eta}{1 - \beta_1^t} m_t\right).$$
   - Setting $\beta_{1,\text{actor}} = 0.50$ and $u_{\text{clip}} = 3.5$ gives critical damping ($\zeta \in [0.66, 1.00]$) and caps dormant sparse/delayed feature wakeup impulses ($1/\sqrt{1-\beta_2} = 14.14 \to 3.5$).

2. **Fast Training Target & Collector Policy $x_{\text{targ}}$ (`actor_ema`, $\tau_{\text{targ}} = 0.005$):**
   $$x_{\text{targ},t+1} = (1 - \tau_{\text{targ}})\,x_{\text{targ},t} + \tau_{\text{targ}}\,\theta_{t+1}, \qquad \tau_{\text{targ}} = 0.005.$$
   - Drives **environment collection, $V_{\text{targ}}$, 3-step MVE, and the proximal trust-region anchor** ($0^\circ$ phase lag, constant `200`-update horizon that never freezes on mid-stage plateaus, and `max ||theta_t - x_targ|| <= 0.35` vs `2.28` in `v11`).

3. **Strictly Passive Co-Averaged Cascaded Evaluation Readout $(enc_{\text{eval}}, rms_{\text{eval}}, x_{\text{eval}})$ ($\tau_{\text{eval}} = 0.001$):**
   $$\tau_{\text{eval}}(t) = \max\!\left(\tau_{\text{eval}},\; \frac{2}{t + 2}\right) \quad (t = 0, 1, 2, \dots), \qquad \psi_{\text{eval},t+1} = \big(1 - \tau_{\text{eval}}(t)\big)\,\psi_{\text{eval},t} + \tau_{\text{eval}}(t)\,\psi_{\text{targ},t+1}.$$
   - Co-averages **`(enc_eval, obs_mean_eval, obs_var_eval, delta_sq_eval, actor_eval)`** at the exact same `0`-indexed $\tau_{\text{eval}}(t)$ (`t = 0 => tau_eval(0) = 1.0`, overwriting random/pre-warmup init on Update `#1`), eliminating feature-head and normalizer temporal mismatch during evaluation.
   - Used **only** in `do_eval` (`CleanCPUEvalActor`) and saved checkpoints (`0` feedback into Bellman targets or exploration), yielding a `-40 dB/decade` 2nd-order low-pass filter (`3x–4x` lower stationary variance than `x_targ`, `9.6k`-step mean horizon, zero return gate).

---

### Pillar 2: Cliff-Proof RMS $\sigma_{\text{td}}$, Non-Collapsing $s_{\text{base}}$, and Single Clean `w_gae` Saddle Pull
*(Deletes `NORMAL_MAD_TO_STD`, `mad_2std_ema`, `gae_res_std_ema`, all 3 `sigma_gae` floors, and 4-critic `w_agpi` — **26 constants + 1,024-row `critic_targ` pass deleted**.)*

1. **One-Sided Cliff-Winsorized TD Residual RMS $\sigma_{\text{td}}$** (updated on `B_rec` recent multi-step residuals $r_{\text{td}} = G_{\text{tgt}}[B_{\text{old}}:] - Q_{\text{on,mean}}[B_{\text{old}}:]$):
   $$\sigma_{\text{td,prev}} = \sqrt{v_{\text{td}} + \epsilon^2}, \qquad \tilde{r}_{\text{td}} = \max\!\big(r_{\text{td}},\; -3.0\,\sigma_{\text{td,prev}}\big)$$
   $$v_{\text{td}} \leftarrow 0.99\,v_{\text{td}} + 0.01\,\operatorname{mean}(\tilde{r}_{\text{td}}^2), \qquad \sigma_{\text{td}} = \sqrt{v_{\text{td}} + \epsilon^2} \qquad (\epsilon = \texttt{scale\_floor} = 0.02).$$
   - Positive sparse discoveries ($r_{\text{td}} > 0$) are 100% unclipped (`0%` sparse breakdown), while rare `-800` locomotion fall cliffs are clamped at `-3 * sigma_td` (`<= 13%` RMS shift vs `20x` raw $L_2$ explosion).

2. **Non-Collapsing Lifetime-Replay Actor Return Scale $s_{\text{base}} \equiv \text{denom}$:**
   - Initialized on Update `#1` (`ema_decay = 0.0 -> 0.99`, skipping `-3 * sigma_prev` on Update `#1`) and computed over the **`B_old = 512` uniform lifetime replay** slice `J_old` (so `P95 - P05` never collapses when `B_rec` sits 100% on a solved plateau!):
   $$s_{\text{p95}} \leftarrow 0.99\,s_{\text{p95}} + 0.01\,\max(J_{\text{old},(0.95)} - J_{\text{old},(0.05)},\; 0), \qquad s_{\text{base}} = \text{denom} = \sqrt{\max\!\big(s_{\text{p95}}^2,\; 4\,v_{\text{td}}\big) + \epsilon^2}.$$
   - Never collapses `40x–168x` when `>50%` of replay transitions sit on a solved plateau (`cartpole_sparse`, `finger_turn_hard`, `lift_peg_upright`, `adroit_hand_door`).

3. **Single Clean `(is_clean_0 | is_probe_0)` Saddle-Escape Bregman Pull `w_gae`:**
   - Clean `0.20 * std` workers (`worker_role == 3`) explicitly record `is_on_policy = True` in the replay buffer.
   - Mask $m_0 = \mathbb{I}[\text{is\_rec} \land (\neg\text{is\_warmup}_0) \land (\text{is\_on\_policy}_0 \lor \text{is\_macro\_probe}_0)]$ strictly excludes `50%` high-noise `1.0 * std` AR(1) workers (`0%` noisy torque leak on `dmc_acrobot_swingup`).
   - Advantage over optimistic twin-critic baseline $A_0 = G_{\text{tgt}} - \max(V_\pi(s_0) + \tfrac{1}{2}\Delta V_{\text{ep}}(s_0),\, Q_{\text{actor}}(s_0, \pi_{\text{det}}(s_0)))$:
     $$w_{\text{gae}} = m_0 \cdot \tanh\!\left(\operatorname{ReLU}\!\left(\frac{A_0}{2.5\,\sigma_{\text{td}}} - 1.0\right)\right)$$
     $$\mathcal{L}_{\text{breg}} = c_{\text{gae}}\,w_{\text{gae}}\,\operatorname{BCEWithLogits}\!\Big(2\mu_\pi,\; \tfrac{1}{2}(\operatorname{clamp}(a_0, -0.95, 0.95) + 1)\Big), \qquad c_{\text{gae}} = 0.15$$
     $$\mathcal{L}_{\text{prox}} = c_{\text{prox}}\,(1 - w_{\text{gae}})\,\Big(\|\pi_{\text{det}} - a_{\text{det,targ}}\|_2^2 / d_a + 0.10\,\|\log\sigma - \log\sigma_{\text{targ}}\|_2^2 / d_a\Big), \qquad c_{\text{prox}} = 0.08.$$

---

### Pillar 3: Un-Crippled Periodic Subspace Probing with `[K_c + 1]` Matched Drop-Guard
*(Deletes `StationaryRND`, `use_pose_stag_filter`, `v_top / e_path`, and `veto_cnt >= 4` `-2.5x` canyon escape — **25 constants deleted**.)*

- **Parallel Worker Split (`N_envs` workers, log-spaced AR(1) $\tau_i \in [1, 16]$):**
  - `50%` (`role 0`): `1.0 * std` colored AR(1) exploration.
  - `25%` (`role 3`): `0.20 * std` low-noise exploit/refinement workers (`is_on_policy = True`).
  - `25%` (`role 4`, active whenever `act_dim // 2 >= 1`, i.e., `act_dim >= 2`; for 1D `act_dim == 1` tasks where no closed-loop stabilizing joints remain, `n_probe = 0`): **`1.0 * std` colored AR(1) whenever `held_rem == 0`** (un-crippled!), periodically attempting subspace holds when `probe_cd == 0` (desynchronized `probe_cd ~ U(12, 36)` on both init and episode reset):
    1. Sample $K_c = 4$ candidates on $k \in \{1, \dots, \max(1, \lfloor d_a / 2 \rfloor)\}$ with heavy-tailed $p(k) \propto 1/k$:
       - $k_c \in \{0, 1\}$: relative joint offset $\operatorname{clip}(a_{\text{det},j} + \mathcal{U}(-0.5, 0.5), -0.95, 0.95)$.
       - $k_c \in \{2, 3\}$: global joint target $\mathcal{U}(-0.9, 0.9)$.
       - Unselected $d_a - k$ joints remain **closed-loop** (`a_det(s_t)` during the hold).
    2. Evaluate `[K_c + 1]` matched baseline (`a_cands` + `a_det` through `critic_targ` and 3-step `enc_targ.step_physics` + `v_ctrl_batched`, canceling cross-network bias to 0):
       $$\Delta Q_{\text{matched}}^{(k_c)} = \tfrac{1}{2}\big(Q_{\min}(s, a^{(k_c)}) - Q_{\min}(s, a_{\text{det}})\big) + \tfrac{1}{2}\big(Q_{\text{hold3}}(z, a^{(k_c)}) - Q_{\text{hold3}}(z, a_{\text{det}})\big).$$
    3. **Drop-Guard ($\Delta Q_{\text{matched}}^{(k_c)} \ge -1.0\,\sigma_{\text{td}}$):**
       - If any candidate is safe: pick uniformly among safe candidates, hold for `held_rem ~ U(6, 12)` steps (coupled to `K_phys = 3`), then set `probe_cd ~ U(20, 40)` (`~6.25%` total probe duty cycle).
       - Else (veto): `held_rem = 0`, `probe_cd = 12` (clean fallback to `1.0 * std` AR(1)).

---

### Pillar 4: Simplified Constant-$\lambda$ Multi-Step TD($\lambda$) & Bug-Fixed Pure-Latent MVE
*(Deletes `use_hop_cv_gae` `4,096`-row `critic_targ` pass, `use_adaptive_lam`, `z0_tether_coef`, `kin_cur_weight`, and 3-param entropy curve — **10+ constants & ~20% critic FLOPs saved**.)*

1. **Constant-$\lambda$ Disjoint-Tile Multi-Step TD($\lambda$):**
   - `H_ret = 64`, `W_tile = 32`, `K_crit = 4` (`64 x 32 = 2,048` disjoint recent transitions per cycle + `512` uniform old replay transitions per critic step).
   - Trace weight: $c_t = 0.92\,\exp(-0.50\,\operatorname{ReLU}(d_{\text{rms},t} - 1.0))$ on normal steps, `c_t = 0` at `warm | probe` entry (strict downward value isolation), and one-sided positive intra-probe propagation $\max(0, \min(0.92\,\Delta_{k+1}^+,\, \Delta_{k+1} - (\Delta V_{\text{ep},k+1} + 0.5\,\sigma_{\text{td}})))$.
2. **WorldModel / MVE Consistency Fixes:**
   - **Pure-latent MVE disagreement & `inv_s` consistency:** Because `disagree = z_stack.var(dim=1, unbiased=False).mean(dim=(0, -1))` already divides $\|z_1 - z_2\|_2^2$ by $D = 128$ (`(1 - cos theta)/2 in [0, 1]`), keep `+ disagree` directly (no `/ 128` double-division), and unify `inv_s = 1 / clamp(s_base, min=scale_floor)` (`0.02`) across both critic and MVE.
   - **Target-normalized future-only `kin_decoder` (`k = 1..K_phys`, `w_k0 = 0`):** Decode only future predicted latents `z_pred_stack` against **target-normalized** `(o_fut_tg, d_fut_tg)` (fixing `v11`'s live-vs-target normalizer mismatch and deleting `kin_cur_weight` & `z0_tether_coef`).
3. **Single Universal Target Entropy Constant:**
   - $\mathcal{H}_{\text{targ}} = -0.60 \cdot d_a$ (`target_entropy_per_dim = -0.60`, replacing the 3-constant `(-0.56, -0.06, -0.70)` log-dim curve).

---

## 3. Complete `v12_unified` Parameter Ledger (Every Remaining Constant Explained)

| Group | Parameter | Value | Plain-Language Role |
|---|---|---:|---|
| **MDP & Credit** | `gamma` | `0.99` | Standard discount factor (~100-step effective horizon). |
| | `td_lambda` | `0.92` | Constant multi-step TD($\lambda$) trace decay. |
| | `retrace_horizon`, `seq_tile_width` | `64`, `32` | 64-step backward scan over 32-step disjoint recent tiles. |
| | `trace_excess_thr`, `trace_kappa` | `1.0`, `0.50` | $1\sigma$ free policy-noise band and exponential off-policy cut rate (using `min_expl_std = 0.06` floor). |
| **Distributional** | `num_bins`, `vmin_symlog`, `vmax_symlog`, `atom_scale` | `201, -12.5, 12.5, 0.15` | Scale-invariant `ExactSymExp` grid ($\pm 40,250$ range, $\sim 0.02$ spacing near 0, Gaussian 0-prior). |
| **Backbone** | `history_len`, `phys_horizon` | `16`, `3` | 15-step `[1,2,4]` dilated Conv1d history + 3-step latent MVE / drop-guard horizon. |
| | `sys_dim`, `mh_dim` | `48`, `80` | Fixed-radius hyperspherical latent state widths (`128` total). |
| | `hist/enc/dyn/ctrl_hidden_dim`, `num_blocks`, `ensemble_size` | `256/384/384/512`, `2`, `2` | Standard 2-block SimBa residual MLP trunks and twin-critic / twin-dynamics ensemble ($2\times$ row-norm ball). |
| **Optimization** | `lr`, `enc_lr_scale` | `3e-4`, `0.60` | Unified LaPropW learning rate (`3e-4` across Critic, WM heads, Actor, Alpha) and slower shared stem rate. |
| | `opt_beta1`, `actor_opt_beta1`, `opt_beta2`, `actor_u_clip`, `wd` | `0.90`, `0.50`, `0.995`, `3.5`, `1e-5` | Standard LaPropW moments, critically damped actor momentum, wakeup spike clip, and weight decay. |
| | `critic_tau`, `actor_targ_tau`, `perc_tau`, `actor_eval_tau` | `0.005, 0.005, 0.003, 0.001` | Fixed Polyak target rates + strictly passive co-averaged `2/(t+2) -> 0.001` evaluation tuple EMA. |
| | `max_grad_norm` | `10.0` | Global L2 gradient-norm safety clip. |
| **Replay & UTD** | `batch_size`, `recent_batch_frac`, `recent_window_steps` | `1024`, `0.50`, `36_000` | 50/50 split between recent multi-step tiles (`512`) and uniform lifetime replay (`512`). |
| | `warmup_steps`, `K_crit`, `actor_utd` | `4_000`, `4`, `0.125` | Initial random steps and fixed UTD (`0.50` critic, `0.125` actor/WM across all tasks). |
| **Policy & Exploration** | `obs_clip`, `delta_clip`, `scale_floor` | `10.0`, `5.0`, `0.02` | Z-score observation/delta clamps and numerical zero-division floor $\epsilon$. |
| | `mve_lam_max`, `det_centerline_weight` | `0.65`, `0.25` | Inverse-variance 3-step MVE blend cap and deterministic-action value weight. |
| | `actor_prox_coef`, `gae_breg_coef`, `gae_sigma_gate` | `0.08`, `0.15`, `2.5` | Trust-region anchor to $x_{\text{targ}}$, single `(clean|probe)` Bregman saddle pull, and $2.5\sigma_{\text{td}}$ noise gate. |
| | `target_entropy_per_dim`, `log_std_min/max`, `min_expl_std` | `-0.60`, `-5.0/1.5`, `0.06` | Single universal squashed-Gaussian SAC entropy target and log-std bounds. |
| | `clean_frac`, `probe_frac`, `probe_hold`, `probe_cd`, `drop_guard_sigma` | `0.25, 0.25, [6,12], [20,40], 1.0` | Worker roles (`50%` AR1, `25%` `0.2x` clean, `25%` AR1 + periodic `1*sigma_td`-guarded subspace holds). |

---

## 4. Five Genuinely Unseen Held-Out Set-C Tasks (`0` Prior Runs in `results/`)

| `task_id` | Suite & Underlying Env | `obs` / `act` | Budget | Zero-Tuning Challenge Tested |
|---|---|---|---:|---|
| `dmc_quadruped_escape` | DMControl `quadruped/escape` | `101D` / `12D` | `500k` | 12-DoF uneven heightfield terrain escape without exteroceptive grid switches. |
| `mw_bin_picking` | Meta-World `bin-picking-v3` (50-goal) | `39D` / `4D` | `500k` | Multi-stage grasp, vertical bin-wall clearance, and target placement (`is_success`). |
| `ms3_place_sphere` | ManiSkill3 `PlaceSphere-v1` (PhysX 5 GPU) | `39D` / `7D` | `2.0M` | 100% procedural $\pm 5\text{mm}$ shallow-bin sphere placement + ungrasp stabilization (`is_success`). |
| `gym_humanoid_standup` | Gymnasium `HumanoidStandup-v5` | `348D` / `17D` | `500k` | High-dimensional supine-to-upright standup with large unnormalized `33–95/step` rewards. |
| `hb_h1hand_package` | HumanoidBench `h1hand-package-v0` | `173D` / `61D` | `1.0M` | 61-DoF Unitree H1 + Twin Shadow Hands whole-body bimanual package transport (`is_success`). |
