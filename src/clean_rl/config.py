"""Flat typed configuration for CleanRL (zero nested version switches)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CleanRLConfig:
    algo_name: str = "clean_rl"

    # Credit assignment operator: "td1" | "pol_follow" | "td_retrace" | "td_lambda"
    credit_mode: str = "td_retrace"
    # Collection schedule: "ar1" | "block_mixed"
    #   "ar1":         smooth log-spaced AR(1) noise (+ optional v4 clean/frontier worker split)
    #   "block_mixed": 64-step frozen-snapshot blocks: 1/2 AR(1), 1/4 pure pi_b, 1/4 single-probe + pi_b
    collection_mode: str = "block_mixed"
    block_len: int = 64

    # Retrace / TD(lambda) parameters
    retrace_horizon: int = 64
    retrace_onpol_lam: float = 1.0      # exact trace weight on recorded pi_b steps
    retrace_expl_lam: float = 0.92      # trace weight on fresh exploratory steps (0.0 -> matched-sampling 1-step TD!)
    retrace_kappa: float = 0.50         # action-deviation decay exp(-kappa * dev) on exploratory steps
    retrace_c_mode: str = "hybrid"      # "hybrid" | "pol_only" | "exact_is"
    retrace_excess_mode: bool = False   # True: only penalize excess deviation ReLU(rms_dev - excess_thr)
    retrace_excess_thr: float = 1.0     # sigma threshold before trace decays
    retrace_std_floor: float = 0.06     # std floor inside rms_dev so sharp policies don't collapse H to 1
    seq_include_newest: bool = False    # True (v4): sequence chunks reach ptr-1 (never excludes newest 48 steps!)
    seq_batch_chunks: int = 0           # >0 (v4): decouples [B_seq, H_ret] chunk count for high-VRAM sequence coverage

    # Optional collection-only exploration extensions (0.0 / False in base; zero actor-loss pollution!)
    expl_optimism_beta: float = 0.0     # >0: sample 4 candidates in upper-half exploratory workers, pick max Q_mean + beta*|Q1-Q2|
    use_held_subset_motions: bool = False      # additive subset-of-joints held offset motions
    use_openloop_subspace_probes: bool = False # True (v4): Go-Then-Explore sparse 1/k open-loop subspace macro-probes!
    clean_worker_frac: float = 0.0      # >0 (v4): fraction of workers running low-noise (0.2x) clean policy rollouts
    probe_worker_frac: float = 0.25     # fraction of workers running Go-Then-Explore open-loop subspace macro-probes
    probe_hold_min: int = 12
    probe_hold_max: int = 24
    use_rnd_frontier: bool = False      # True (v4): stationary RND state-novelty + Q_ext drop-guard for macro-probes!

    # Architecture (proven c11 backbone, clean & stationary, scalable to high-VRAM v4)
    history_len: int = 8                # W=8 (2-layer conv) or W=16 (3-layer dilated [1,2,4] conv when use_dilated_hist=True)
    use_dilated_hist: bool = False      # True (v4): W=16 exact 15-transition dilated [1, 2, 4] CausalConv1d stem
    sys_dim: int = 32
    mh_dim: int = 64
    hist_hidden_dim: int = 160
    enc_hidden_dim: int = 256
    dyn_hidden_dim: int = 256
    ctrl_hidden_dim: int = 384
    num_blocks: int = 2
    ensemble_size: int = 2
    phys_horizon: int = 3
    use_action_bypass: bool = True
    use_mve_rollout: bool = True
    use_pure_latent_mve: bool = False   # True (v4): distills detached pi_lat(sg(z)), zero kin_decoder OOD in MVE!
    use_simbav2_proj: bool = False      # Row-norm projection on critic & actor trunks
    proj_mode: str = "unit"             # "unit" (||row||=1) | "bounded" (||row|| <= max(2*init_norm, min_cap))
    bounded_proj_min_cap: float = 1.0   # 0.20 in v4 so SimBaBlock.fc2 (init 0.1) stays <= 0.20 instead of 1.0!
    use_v_targ_stoch: bool = False      # True: target-policy smoothing in V_targ
    v_targ_samples: int = 1             # 4 in v4: antithetic quartet {+e1,-e1,+e2,-e2} zero-bias target smoothing!
    v_targ_smooth_scale: float = 0.75   # std multiplier for antithetic V_targ smoothing

    # Retention & normalizer stability (v4)
    use_ema_target_rms: bool = False    # True (v4): Polyak-synchronized target normalizers + outlier spike Winsorization
    rms_outlier_sigma: float = 8.0      # Post-warmup Winsorization bound (in running stds) before Welford var update
    actor_prox_coef: float = 0.0        # >0 (v4, e.g. 0.03): proximal anchor ||tanh(mu) - tanh(mu_ema)||^2 against cliff jumps

    # v5 Evolution: Monotone Option-Bellman Probe Trace + 4-Critic Bregman AGPI + Subspace/Kalman refinements
    use_asym_probe_trace: bool = False  # True (v5): monotone zero-tax min(lam*x+, (x-eta)+) intra-probe trace
    probe_trace_lam: float = 0.88       # intra-probe continuation ceiling (strict 0.0 at closed-loop -> probe entry!)
    probe_trace_margin: float = 0.05    # scale-normalized margin m_probe * s_base above twin epistemic |Q1-Q2|
    agpi_coef: float = 0.0              # 0.30 (v5): 4-critic + G_tgt verified Bregman saddle-crossing pull on mu_pi
    agpi_delta_gate: float = 0.12       # advantage threshold (in denom units) before AGPI activates
    agpi_ramp: float = 0.25             # smooth linear ramp width (in denom units) to full AGPI weight
    probe_max_dims: int = 0             # 6 (v5): caps macro-probe subset cardinality + 50/50 policy-relative/global mix
    kin_cur_weight: float = 1.0         # 0.20 (v5): prioritizes multi-step Kalman denoising over noisy d_0 copy
    mps_yield_every_replays: int = 8    # Fair MPS stream sync chunking so 64-replay heavy bursts don't starve light envs

    # v6 Evolution: Equilibrium-Arrested Proper-Subspace Probing + 4.6x-7.0x Fused Blackwell Turbo Engine
    use_equil_subspace_probes: bool = False  # True (v6): trigger probes ONLY on kinematic arrest + |S| <= floor(d_a/2)
    probe_stag_vel_thr: float = 0.22         # Top-12 sigma_obs 8-step net excursion threshold V_top
    probe_stag_eff_thr: float = 0.28         # Ballistic efficiency ratio E_path for oscillatory contact dither
    probe_stag_steps: int = 4                # Consecutive arrested steps before firing subspace probe
    probe_drop_guard: float = 0.15           # 3-step Q_ext drop-guard tolerance (in s_sc units) with true veto!
    mve_on_centerline: bool = True           # False (v6): 3-step MVE on pi_stoch [B] + direct Twin-Q centerline on pi_det (-50% MVE!)
    use_sparse_symexp_ce: bool = False       # True (v6): Exact 2-col gather + logsumexp CE (0 [B,201] scatter/log_softmax!)
    use_torch_compile: bool = False          # True (v6): Inductor Triton fusion of 32-step TD(lambda) scan (830->1 kernel)!

    # v7 Evolution: Symmetric Convex-Hull Orthogonal-CV GAE + Epistemic Lambda(s') + 64-Step Disjoint-32 Scan + Zero-Lag Bregman Q-Prop
    seq_tile_width: int = 16                 # 32 in v7 (B_seq=64, H_ret=64, K_crit=4 -> 2,048 disjoint transitions/cycle, mean H_rem=48.5!)
    recent_min_per_env: int = 0              # 384 in v7 (with recent_window_total_steps=36_000 -> 12% of 300k canonical, 4.9% of 2M MS3!)
    use_hop_cv_gae: bool = False             # True (v7): symmetric convex-hull orthogonal-CV GAE clamp(G + w_cv*(V_mean-Q_mean), min(G,V), max(G,V))
    gae_cv_kappa: float = 4.0                # Gauss-Markov orthogonal control-variate epistemic precision gate weight
    use_adaptive_lam: bool = False           # True (v7): White & White (2016) epistemic bootstrap-uncertainty adaptive lambda(s'_k)
    adaptive_lam_base: float = 0.90          # low-variance baseline lambda when bootstrap V_targ certainty is high (u_ep -> 0)
    adaptive_lam_max: float = 0.965          # extended frontier lambda when bootstrap V_targ uncertainty is high (u_ep >> u_0)
    adaptive_lam_ep_scale: float = 0.15      # half-saturation epistemic spread u_0 = |V1_targ - V2_targ| / s_base
    gae_qprop_coef: float = 0.0              # 0.18 in v7: Update-#1 zero-lag clean-B_rec uncaptured GAE Bregman actor pull
    gae_res_sigma_gate: float = 2.0          # 2.0 * sigma_res MAD floor (97.72% Gaussian noise rejection, <0.003 noise weight)
    gae_denom_gate: float = 0.07             # dual floor (in denom units; unmasks +1.5 Stage-2 PlaceApple lifts while 6x above bin jitter)
    gae_scale_denom_frac: float = 0.20       # soft-saturation scale floor as fraction of denom
    gae_act_excess_thr: float = 1.25         # root V-Trace excess action-deviation envelope (in policy stds)
    gae_act_kappa: float = 0.60              # root V-Trace exponential decay beyond gae_act_excess_thr

    # v8 Evolution: Scale-Jump-Proof LaPropW + Resonance-Damped Non-Stationary Schedule-Free Actor
    opt_mode: str = "adamw"                  # "adamw" (v1..v7) | "laprop" (ablation) | "laprop_sf" (v8/v9!)
    opt_beta1: float = 0.90                  # Critic/Encoder LaPropW first-moment beta1
    opt_beta2: float = 0.995                 # Fast 138-step half-life second moment (2.3x lower skew bias than 0.99!)
    opt_eps: float = 1e-5                    # Quenches 4e-6 flat-plateau noise random-walks on narrow balance ridges!
    actor_lr_scale: float = 1.0              # 1.67 in v8_opt_unified; 1.0 (lr=3e-4) in v9_unified!
    sf_actor_beta: float = 0.80              # Primal-dual interpolation y=(1-b)*z+b*x (zeta_min = sqrt(0.20) = 0.447!)
    sf_actor_inner_mom: float = 0.50         # Fast 1-step Nyquist filter on u_t (-41% y_t jitter, 99% zeta_min preserved)
    sf_actor_u_clip: float = 3.5             # Piecewise dormant-wakeup clamp on u_t (|dy|<=0.35*lr, 0% breakout slowdown)
    sf_actor_warmup_steps: int = 200         # Quadratic warmup horizon for smooth 1/t -> c_inf=actor_ema_tau transition

    # v9 Evolution: Non-Stationarity-Gated Schedule-Free (NS-SF) + Co-Cooled Bounded Perception + Matched Multi-Stage Probing
    use_enc_proj: bool = False               # True (v9): SimBaV2 bounded row-norm caps on ALL CausalWorldModel trunks & Conv1d!
    perc_tau: float = 0.0                    # 0.003 (v9): faster critic_targ (0.005) > actor (0.004) > perception (0.003 -> 0.75*c_t)
    z0_tether_coef: float = 0.0              # 0.25 (v9): zero-FLOP step-0 latent anchor F.mse_loss(z_0_on, z_0_targ)
    prox_dual_scale: bool = False            # True (v9): restores exact 1/(1-beta_sf) = 5x dual Jacobian proximal brake!
    sf_collect_y: bool = False               # True (v9): Defazio duality — collector uses live actor y_t, eval/V_targ uses actor_ema x_t
    use_ns_sf: bool = False                  # True (v9_unified): Besbes-Polyak-Ruppert alpha=2/3 Excess-Horizon NS-SF (c_t -> 0!)
    ns_sf_c_min: float = 0.0                 # 0.0 (v9_unified): true c_t -> 0 Robbins-Monro quenching without total horizon T!
    ns_sf_alpha: float = 0.6666667           # 2/3 sublinear Excess-Horizon exponent (1.0 recovers linear 1/t Excess-Horizon)
    ns_sf_kappa_w: float = 0.08              # Excess-Horizon flush rate (~8-update half-life on stage breakthroughs)
    ns_sf_dual_leash: float = 0.001          # Stationary dual nullspace centering rate eta_z0 * (1 - g_t) * w_lr
    ns_sf_drift_beta: float = 0.003          # 333-update per-actuator mean-head multi-lag drift-to-diffusion EWMA rate
    probe_lam_neg: float = 0.0               # 0.50 (v9): two-sided HOP-Retrace-consistent downward deflation inside intra_probe
    use_prop_probe_dims: bool = False        # True (v9): DoF-proportional k_max = min(d_a//2, max(5, ceil(0.4*d_a))) + det centering
    use_matched_drop_guard: bool = False     # True (v9): [K_c+1] matched-baseline drop-guard canceling V_lat - Q_targ bias to 0!
    use_pose_stag_filter: bool = False       # True (v9): PD qvel-dither suppression slow_w + HalfCheetah sufficiency gate!
    auto_resume_ckpt: bool = False           # True (v9): atomic _latest.pt checkpointing, graceful SIGTERM drain & auto-resume

    # v10 Evolution: Centered + Wave-Aggregated Live-Return-Verified NS-SF (Frozen Publication Algorithm & Orthogonal Ablations)
    use_centered_live_ns_gate: bool = False  # True (v10): centered zv_pos (no zl_pos) + wave-mean Winsorized live_ret_gate_gpu
    ablate_no_history: bool = False          # True (Table 10 Row 1): zeroes h_hist in encode_z_from_u_and_hist (train & eval!)
    ablate_no_direct_u: bool = False         # True (Table 10 Row 1): zeroes direct u_t bypass in build_ctrl_state (train & eval!)
    ablate_single_critic: bool = False       # True (Table 10 Row 2): collapses TwinDistributionalCritic to single Q1 head
    ablate_no_probe_cut: bool = False        # True (Table 10 Row 5): omits probe_g from hard_cut in TD(lambda) trace
    ablate_no_perc_cocool: bool = False      # True (Table 10 Row 6 / A8): disables NS-SF perception tau co-cooling

    # v11 Evolution: De-Conservatized Simple Return-Paced Cooling + Scale-Invariant Leash + Unblocked Saddle-Crossing
    use_v11_return_cooling: bool = False     # True (v11): cool ONLY when live return is flat + smooth 2*c_max recovery (0 critic/drift snap!)
    ns_sf_coupled_leash: bool = False        # True (v11): scale leash eta_z = ns_sf_dual_leash * (1-g) * c_t * w_lr (>=87% step transfer!)
    use_v11_saddle_and_probes: bool = False  # True (v11): intra-state residual w_gae + online-consensus exact_g w_agpi + canyon probe escape
    init_rew_bias_gaussian: bool = False     # True (v11): center initial world-model reward head logits around 0.0 (matching critic/v_ctrl!)

    # Distributional value & reward heads
    gamma: float = 0.99
    num_bins: int = 101
    vmin_symlog: float = -10.0
    vmax_symlog: float = 10.0
    atom_scale: float = 1.0
    val_smooth_eps: float = 0.0         # 0.0 = unbiased exact two-hot ExactSymExp
    init_val_bias_gaussian: bool = False  # True: center initial value logits around 0.0 (-0.5*symlog_bins^2)

    # Policy & entropy
    mve_lam_max: float = 0.65
    det_centerline_weight: float = 0.25
    scale_floor: float = 1.0            # denom = sqrt(s_raw^2 + scale_floor^2) (0.02 in v4 unblocks tiny-reward takeoff!)
    init_alpha: float = 0.015
    alpha_min: float = 1e-4
    alpha_max: float = 0.25
    entropy_base_per_dim: float = -0.56
    entropy_logdim_slope: float = -0.06
    entropy_min_per_dim: float = -0.70
    log_std_min: float = -5.0
    log_std_max: float = 1.5
    min_expl_std: float = 0.06

    # Optimization, replay & high-VRAM GPU window caching
    lr: float = 3e-4
    enc_lr_scale: float = 0.60
    tau: float = 0.005
    actor_ema_tau: float = 0.004
    max_grad_norm: float = 10.0
    batch_size: int = 512
    num_envs: int = 8
    update_every_env_steps: int = 16    # default UTD = iters_per_update / update_every_env_steps = 2/16 = 0.125
    iters_per_update: int = 2
    critic_updates_per_actor: int = 1   # >1: run extra critic-only updates per actor/WM update
    warmup_steps: int = 4_000
    recent_window_total_steps: int = 24_000  # env-count invariant recent window (total steps across all envs)
    recent_batch_frac: float = 0.50          # 50% recent/fresh + 50% uniform lifetime replay

    use_gpu_window_cache: bool = False  # True (v4): pre-materialized O(1) GPU HBM window cache [N, C_win, W, d]
    window_cache_max_steps: int = 2_200_000
    use_bf16_amp: bool = False          # True (v4): Blackwell BF16 TensorCore network forward passes (fp32 losses/targets!)

    obs_clip: float = 10.0
    delta_clip: float = 5.0
    eval_episodes: int = 16
    use_cuda_graph: bool = True
    save_checkpoints: bool = True
    save_every_eval_ckpt: bool = False
    use_v12_divisor: bool = False  # Step-1 reverse attribution: use v12 B_old max(P95_old, 2*sigma_td) in all scales
    use_v12_actor_denom_only: bool = False  # Pure single-change reverse attribution: swap ONLY actor loss denom
    eval_live_actor: bool = True
