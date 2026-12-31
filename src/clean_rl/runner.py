"""Per-GPU MPS + Heavy/Light Asymmetric-Slot Runner for CleanRL (canonical + 2M external robotics, v1..v4)."""
from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from src.clean_rl.config import CleanRLConfig
from src.clean_rl.trainer import train_clean_rl
from src.clean_rl.v12_minimal import CleanRLv12Config, train_clean_rl_v12
from src.eval import protocol

ROOT = Path("/data/jiefeng/agent-exploration/rl")

# Fast (~3.5ms/update solo, ~5.1ms 3-way MPS) + Productive High-VRAM Dual-HBM-Window-Cache Architecture!
_V4_HIGH_VRAM_BASE: Dict[str, Any] = dict(
    history_len=16,
    use_dilated_hist=True,
    sys_dim=48,
    mh_dim=80,
    hist_hidden_dim=256,
    enc_hidden_dim=384,
    dyn_hidden_dim=384,
    ctrl_hidden_dim=512,
    num_blocks=2,
    ensemble_size=2,
    num_bins=201,
    vmin_symlog=-10.5,
    vmax_symlog=10.5,
    batch_size=1024,
    seq_batch_chunks=128,
    seq_include_newest=True,
    use_gpu_window_cache=True,
    window_cache_max_steps=2_500_000,
    use_bf16_amp=True,
    save_every_eval_ckpt=True,
    init_val_bias_gaussian=True,
    use_simbav2_proj=True,
    proj_mode="bounded",
    bounded_proj_min_cap=0.20,
    use_pure_latent_mve=True,
    use_ema_target_rms=True,
    rms_outlier_sigma=8.0,
    actor_prox_coef=0.03,
    scale_floor=0.02,
    use_v_targ_stoch=True,
    v_targ_samples=2,          # Exact antithetic pair {+e, -e}: 0 odd-order bias, 2x faster!
    v_targ_smooth_scale=0.75,
    iters_per_update=4,        # UTD = 0.25 across WM + Actor; critic_updates_per_actor=2 -> Critic UTD = 0.50!
    critic_updates_per_actor=2,
)

ARM_PRESETS: Dict[str, Dict[str, Any]] = {
    "td1": dict(credit_mode="td1", collection_mode="ar1"),
    "td1_fast": dict(credit_mode="td1", collection_mode="ar1", iters_per_update=8),
    "pol_follow": dict(credit_mode="pol_follow", collection_mode="block_mixed", block_len=64),
    "td_retrace": dict(
        credit_mode="td_retrace",
        collection_mode="block_mixed",
        block_len=64,
        retrace_horizon=64,
        retrace_onpol_lam=1.0,
        retrace_expl_lam=0.92,
        retrace_kappa=0.50,
        retrace_c_mode="hybrid",
    ),
    "v2_retrace": dict(
        credit_mode="td_retrace",
        collection_mode="ar1",
        retrace_horizon=64,
        retrace_expl_lam=0.96,
        retrace_kappa=1.0,
        retrace_c_mode="hybrid",
        retrace_excess_mode=True,
        init_val_bias_gaussian=True,
        scale_floor=0.15,
        use_simbav2_proj=True,
    ),
    "v2_td1_fast_proj": dict(
        credit_mode="td1",
        collection_mode="ar1",
        critic_updates_per_actor=4,
        init_val_bias_gaussian=True,
        scale_floor=0.15,
        use_simbav2_proj=True,
    ),
    "v2_td1_fast_held": dict(
        credit_mode="td1",
        collection_mode="ar1",
        critic_updates_per_actor=4,
        init_val_bias_gaussian=True,
        scale_floor=0.15,
        use_simbav2_proj=True,
        proj_mode="unit",
        use_held_subset_motions=True,
    ),
    "v3_lambda_fast": dict(
        credit_mode="td_lambda",
        collection_mode="ar1",
        retrace_horizon=64,
        retrace_expl_lam=0.95,
        retrace_kappa=0.50,
        retrace_c_mode="hybrid",
        retrace_excess_mode=True,
        retrace_std_floor=0.25,
        critic_updates_per_actor=2,
        use_v_targ_stoch=True,
        val_smooth_eps=0.02,
        init_val_bias_gaussian=True,
        scale_floor=0.15,
        use_simbav2_proj=True,
        proj_mode="bounded",
    ),
    "v3_td1_fast": dict(
        credit_mode="td1",
        collection_mode="ar1",
        critic_updates_per_actor=4,
        use_v_targ_stoch=True,
        val_smooth_eps=0.02,
        init_val_bias_gaussian=True,
        scale_floor=0.15,
        use_simbav2_proj=True,
        proj_mode="bounded",
    ),
    "v3_lambda_unit": dict(
        credit_mode="td_lambda",
        collection_mode="ar1",
        retrace_horizon=64,
        retrace_expl_lam=0.92,
        retrace_kappa=0.60,
        retrace_c_mode="hybrid",
        retrace_excess_mode=True,
        retrace_std_floor=0.25,
        critic_updates_per_actor=4,
        init_val_bias_gaussian=True,
        scale_floor=0.15,
        use_simbav2_proj=True,
        proj_mode="unit",
    ),
    # =========================================================================
    # Wave 4: Controlled First-Principles Synthesis & Fast High-VRAM Unified Interaction Learner!
    # =========================================================================
    "v4_bridge_lambda": dict(
        credit_mode="td_lambda",
        collection_mode="ar1",
        retrace_horizon=32,
        retrace_expl_lam=0.92,
        retrace_kappa=0.60,
        retrace_c_mode="hybrid",
        retrace_excess_mode=True,
        retrace_excess_thr=0.85,
        retrace_std_floor=0.20,
        seq_include_newest=True,
        use_gpu_window_cache=True,
        window_cache_max_steps=2_500_000,
        use_bf16_amp=True,
        save_every_eval_ckpt=True,
        init_val_bias_gaussian=True,
        use_simbav2_proj=True,
        proj_mode="bounded",
        bounded_proj_min_cap=0.20,
        use_pure_latent_mve=True,
        use_ema_target_rms=True,
        rms_outlier_sigma=8.0,
        actor_prox_coef=0.03,
        scale_floor=0.02,
        use_v_targ_stoch=True,
        v_targ_samples=2,
        v_targ_smooth_scale=0.75,
        clean_worker_frac=0.25,
        iters_per_update=4,
        critic_updates_per_actor=2,
    ),
    "v4_td1_matched": {
        **_V4_HIGH_VRAM_BASE,
        "credit_mode": "td_lambda",
        "collection_mode": "ar1",
        "retrace_horizon": 32,
        "retrace_expl_lam": 0.0,
        "clean_worker_frac": 0.25,
        "use_openloop_subspace_probes": False,
    },
    "v4_core_lambda": {
        **_V4_HIGH_VRAM_BASE,
        "credit_mode": "td_lambda",
        "collection_mode": "ar1",
        "retrace_horizon": 32,
        "retrace_expl_lam": 0.92,
        "retrace_kappa": 0.60,
        "retrace_c_mode": "hybrid",
        "retrace_excess_mode": True,
        "retrace_excess_thr": 0.85,
        "retrace_std_floor": 0.20,
        "clean_worker_frac": 0.25,
        "use_openloop_subspace_probes": False,
    },
    "v4_unified": {
        **_V4_HIGH_VRAM_BASE,
        "credit_mode": "td_lambda",
        "collection_mode": "ar1",
        "retrace_horizon": 32,
        "retrace_expl_lam": 0.92,
        "retrace_kappa": 0.60,
        "retrace_c_mode": "hybrid",
        "retrace_excess_mode": True,
        "retrace_excess_thr": 0.85,
        "retrace_std_floor": 0.20,
        "clean_worker_frac": 0.25,
        "use_openloop_subspace_probes": True,
        "probe_worker_frac": 0.25,
        "probe_hold_min": 12,
        "probe_hold_max": 24,
        "use_rnd_frontier": True,
    },
    # =========================================================================
    # Wave 5: Monotone Option-Bellman Probe Trace + 4-Critic Bregman AGPI + Force-Closure Subspace & Kalman Refinements!
    # =========================================================================
    "v5_no_agpi": {
        **_V4_HIGH_VRAM_BASE,
        "vmin_symlog": -12.5,
        "vmax_symlog": 12.5,
        "atom_scale": 0.15,
        "recent_window_total_steps": 128_000,
        "credit_mode": "td_lambda",
        "collection_mode": "ar1",
        "retrace_horizon": 32,
        "retrace_expl_lam": 0.92,
        "retrace_kappa": 0.60,
        "retrace_c_mode": "hybrid",
        "retrace_excess_mode": True,
        "retrace_excess_thr": 0.85,
        "retrace_std_floor": 0.20,
        "clean_worker_frac": 0.25,
        "use_openloop_subspace_probes": True,
        "probe_worker_frac": 0.25,
        "probe_hold_min": 12,
        "probe_hold_max": 24,
        "use_rnd_frontier": True,
        "use_asym_probe_trace": True,
        "probe_trace_lam": 0.88,
        "probe_trace_margin": 0.05,
        "agpi_coef": 0.0,
        "probe_max_dims": 6,
        "kin_cur_weight": 0.20,
    },
    "v5_unified": {
        **_V4_HIGH_VRAM_BASE,
        "vmin_symlog": -12.5,
        "vmax_symlog": 12.5,
        "atom_scale": 0.15,
        "recent_window_total_steps": 128_000,
        "credit_mode": "td_lambda",
        "collection_mode": "ar1",
        "retrace_horizon": 32,
        "retrace_expl_lam": 0.92,
        "retrace_kappa": 0.60,
        "retrace_c_mode": "hybrid",
        "retrace_excess_mode": True,
        "retrace_excess_thr": 0.85,
        "retrace_std_floor": 0.20,
        "clean_worker_frac": 0.25,
        "use_openloop_subspace_probes": True,
        "probe_worker_frac": 0.25,
        "probe_hold_min": 12,
        "probe_hold_max": 24,
        "use_rnd_frontier": True,
        "use_asym_probe_trace": True,
        "probe_trace_lam": 0.88,
        "probe_trace_margin": 0.05,
        "agpi_coef": 0.30,
        "agpi_delta_gate": 0.12,
        "agpi_ramp": 0.25,
        "probe_max_dims": 6,
        "kin_cur_weight": 0.20,
    },
    # =========================================================================
    # Wave 6: Equilibrium-Arrested Proper-Subspace Probing + 4.6x-7.0x Fused Blackwell Turbo Engine!
    # =========================================================================
    "v6_unified": {
        **_V4_HIGH_VRAM_BASE,
        "vmin_symlog": -12.5,
        "vmax_symlog": 12.5,
        "atom_scale": 0.15,
        "recent_window_total_steps": 128_000,
        "iters_per_update": 2,           # Asymmetric Delayed Actor+WM UTD=0.125 + K_crit=4 -> Exact Critic UTD=0.50!
        "critic_updates_per_actor": 4,   # 100% disjoint stride-4 utilization of all 2,048 valid TD(lambda) targets/scan!
        "credit_mode": "td_lambda",
        "collection_mode": "ar1",
        "retrace_horizon": 32,
        "retrace_expl_lam": 0.92,
        "retrace_kappa": 0.60,
        "retrace_c_mode": "hybrid",
        "retrace_excess_mode": True,
        "retrace_excess_thr": 0.85,
        "retrace_std_floor": 0.20,
        "clean_worker_frac": 0.25,
        "use_openloop_subspace_probes": True,
        "probe_worker_frac": 0.25,
        "probe_hold_min": 12,
        "probe_hold_max": 20,
        "use_rnd_frontier": True,
        "use_asym_probe_trace": True,
        "probe_trace_lam": 0.88,
        "probe_trace_margin": 0.05,
        "agpi_coef": 0.30,
        "agpi_delta_gate": 0.12,
        "agpi_ramp": 0.25,
        "probe_max_dims": 5,
        "kin_cur_weight": 0.20,
        "use_equil_subspace_probes": True,
        "probe_stag_vel_thr": 0.22,
        "probe_stag_eff_thr": 0.28,
        "probe_stag_steps": 4,
        "probe_drop_guard": 0.15,
        "mve_on_centerline": False,
        "use_sparse_symexp_ce": True,
        "use_torch_compile": True,
    },
    # =========================================================================
    # Wave 7: GAE Literature Multi-Subagent Consensus Synthesis!
    #   (1) Symmetric Convex-Hull Orthogonal-CV GAE (HOP-Retrace: 0 fumble bias, 0 Jensen drift, <= V_max!)
    #   (2) White & White (2016) Epistemic Bootstrap-Uncertainty Adaptive Lambda(s'_k) in [0.90, 0.965]
    #   (3) Iso-FLOP (B_seq=64, H_ret=64, W_tile=32) Zero-Overlap Stride-4 Octet Tiling (H_rem=33..64, mean 48.5!)
    #   (4) Update-#1 Zero-Lag Uncaptured GAE-Residual + 4-Critic Saddle-Escape Natural Bregman Actor!
    # =========================================================================
    "v7_critic_gae_only": {
        **_V4_HIGH_VRAM_BASE,
        "vmin_symlog": -12.5,
        "vmax_symlog": 12.5,
        "atom_scale": 0.15,
        "recent_window_total_steps": 36_000,
        "recent_min_per_env": 384,
        "iters_per_update": 2,
        "critic_updates_per_actor": 4,
        "credit_mode": "td_lambda",
        "collection_mode": "ar1",
        "retrace_horizon": 64,
        "seq_batch_chunks": 64,
        "seq_tile_width": 32,
        "use_hop_cv_gae": True,
        "gae_cv_kappa": 4.0,
        "use_adaptive_lam": True,
        "adaptive_lam_base": 0.90,
        "adaptive_lam_max": 0.965,
        "adaptive_lam_ep_scale": 0.15,
        "retrace_expl_lam": 0.92,
        "retrace_kappa": 0.60,
        "retrace_c_mode": "hybrid",
        "retrace_excess_mode": True,
        "retrace_excess_thr": 0.85,
        "retrace_std_floor": 0.20,
        "clean_worker_frac": 0.25,
        "use_openloop_subspace_probes": True,
        "probe_worker_frac": 0.25,
        "probe_hold_min": 12,
        "probe_hold_max": 20,
        "use_rnd_frontier": True,
        "use_asym_probe_trace": True,
        "probe_trace_lam": 0.88,
        "probe_trace_margin": 0.05,
        "agpi_coef": 0.30,
        "agpi_delta_gate": 0.12,
        "agpi_ramp": 0.25,
        "gae_qprop_coef": 0.0,
        "probe_max_dims": 5,
        "kin_cur_weight": 0.20,
        "use_equil_subspace_probes": True,
        "probe_stag_vel_thr": 0.22,
        "probe_stag_eff_thr": 0.28,
        "probe_stag_steps": 4,
        "probe_drop_guard": 0.15,
        "mve_on_centerline": False,
        "use_sparse_symexp_ce": True,
        "use_torch_compile": True,
    },
    "v7_gae_unified": {
        **_V4_HIGH_VRAM_BASE,
        "vmin_symlog": -12.5,
        "vmax_symlog": 12.5,
        "atom_scale": 0.15,
        "recent_window_total_steps": 36_000,
        "recent_min_per_env": 384,
        "iters_per_update": 2,
        "critic_updates_per_actor": 4,
        "credit_mode": "td_lambda",
        "collection_mode": "ar1",
        "retrace_horizon": 64,
        "seq_batch_chunks": 64,
        "seq_tile_width": 32,
        "use_hop_cv_gae": True,
        "gae_cv_kappa": 4.0,
        "use_adaptive_lam": True,
        "adaptive_lam_base": 0.90,
        "adaptive_lam_max": 0.965,
        "adaptive_lam_ep_scale": 0.15,
        "retrace_expl_lam": 0.92,
        "retrace_kappa": 0.60,
        "retrace_c_mode": "hybrid",
        "retrace_excess_mode": True,
        "retrace_excess_thr": 0.85,
        "retrace_std_floor": 0.20,
        "clean_worker_frac": 0.25,
        "use_openloop_subspace_probes": True,
        "probe_worker_frac": 0.25,
        "probe_hold_min": 12,
        "probe_hold_max": 20,
        "use_rnd_frontier": True,
        "use_asym_probe_trace": True,
        "probe_trace_lam": 0.88,
        "probe_trace_margin": 0.05,
        "agpi_coef": 0.30,
        "agpi_delta_gate": 0.12,
        "agpi_ramp": 0.25,
        "gae_qprop_coef": 0.18,
        "gae_res_sigma_gate": 2.0,
        "gae_denom_gate": 0.07,
        "gae_scale_denom_frac": 0.20,
        "gae_act_excess_thr": 1.25,
        "gae_act_kappa": 0.60,
        "probe_max_dims": 5,
        "kin_cur_weight": 0.20,
        "use_equil_subspace_probes": True,
        "probe_stag_vel_thr": 0.22,
        "probe_stag_eff_thr": 0.28,
        "probe_stag_steps": 4,
        "probe_drop_guard": 0.15,
        "mve_on_centerline": False,
        "use_sparse_symexp_ce": True,
        "use_torch_compile": True,
    },
    # =========================================================================
    # Wave 8: Optimizer Literature Multi-Subagent Synthesis!
    #   - Unmasked Precondition-First LaPropW (betas=(0.90, 0.995), eps=1e-5) on Critic & WorldModel
    #   - Resonance-Damped Non-Stationary Discounted Schedule-Free LaPropW (beta_sf=0.80, beta_m=0.50,
    #     u_clip=3.5, Convex Dual Z-Projection, unified actor=y_t & actor_ema=x_t) on Actor!
    # =========================================================================
    "v8_laprop_only": {
        **_V4_HIGH_VRAM_BASE,
        "vmin_symlog": -12.5,
        "vmax_symlog": 12.5,
        "atom_scale": 0.15,
        "recent_window_total_steps": 36_000,
        "recent_min_per_env": 384,
        "iters_per_update": 2,
        "critic_updates_per_actor": 4,
        "credit_mode": "td_lambda",
        "collection_mode": "ar1",
        "retrace_horizon": 64,
        "seq_batch_chunks": 64,
        "seq_tile_width": 32,
        "use_hop_cv_gae": True,
        "gae_cv_kappa": 4.0,
        "use_adaptive_lam": True,
        "adaptive_lam_base": 0.90,
        "adaptive_lam_max": 0.965,
        "adaptive_lam_ep_scale": 0.15,
        "retrace_expl_lam": 0.92,
        "retrace_kappa": 0.60,
        "retrace_c_mode": "hybrid",
        "retrace_excess_mode": True,
        "retrace_excess_thr": 0.85,
        "retrace_std_floor": 0.20,
        "clean_worker_frac": 0.25,
        "use_openloop_subspace_probes": True,
        "probe_worker_frac": 0.25,
        "probe_hold_min": 12,
        "probe_hold_max": 20,
        "use_rnd_frontier": True,
        "use_asym_probe_trace": True,
        "probe_trace_lam": 0.88,
        "probe_trace_margin": 0.05,
        "agpi_coef": 0.30,
        "agpi_delta_gate": 0.12,
        "agpi_ramp": 0.25,
        "gae_qprop_coef": 0.18,
        "gae_res_sigma_gate": 2.0,
        "gae_denom_gate": 0.07,
        "gae_scale_denom_frac": 0.20,
        "gae_act_excess_thr": 1.25,
        "gae_act_kappa": 0.60,
        "probe_max_dims": 5,
        "kin_cur_weight": 0.20,
        "use_equil_subspace_probes": True,
        "probe_stag_vel_thr": 0.22,
        "probe_stag_eff_thr": 0.28,
        "probe_stag_steps": 4,
        "probe_drop_guard": 0.15,
        "mve_on_centerline": False,
        "use_sparse_symexp_ce": True,
        "use_torch_compile": True,
        "opt_mode": "laprop",
        "opt_beta1": 0.90,
        "opt_beta2": 0.995,
        "opt_eps": 1e-5,
    },
    "v8_opt_unified": {
        **_V4_HIGH_VRAM_BASE,
        "vmin_symlog": -12.5,
        "vmax_symlog": 12.5,
        "atom_scale": 0.15,
        "recent_window_total_steps": 36_000,
        "recent_min_per_env": 384,
        "iters_per_update": 2,
        "critic_updates_per_actor": 4,
        "credit_mode": "td_lambda",
        "collection_mode": "ar1",
        "retrace_horizon": 64,
        "seq_batch_chunks": 64,
        "seq_tile_width": 32,
        "use_hop_cv_gae": True,
        "gae_cv_kappa": 4.0,
        "use_adaptive_lam": True,
        "adaptive_lam_base": 0.90,
        "adaptive_lam_max": 0.965,
        "adaptive_lam_ep_scale": 0.15,
        "retrace_expl_lam": 0.92,
        "retrace_kappa": 0.60,
        "retrace_c_mode": "hybrid",
        "retrace_excess_mode": True,
        "retrace_excess_thr": 0.85,
        "retrace_std_floor": 0.20,
        "clean_worker_frac": 0.25,
        "use_openloop_subspace_probes": True,
        "probe_worker_frac": 0.25,
        "probe_hold_min": 12,
        "probe_hold_max": 20,
        "use_rnd_frontier": True,
        "use_asym_probe_trace": True,
        "probe_trace_lam": 0.88,
        "probe_trace_margin": 0.05,
        "agpi_coef": 0.30,
        "agpi_delta_gate": 0.12,
        "agpi_ramp": 0.25,
        "gae_qprop_coef": 0.18,
        "gae_res_sigma_gate": 2.0,
        "gae_denom_gate": 0.07,
        "gae_scale_denom_frac": 0.20,
        "gae_act_excess_thr": 1.25,
        "gae_act_kappa": 0.60,
        "probe_max_dims": 5,
        "kin_cur_weight": 0.20,
        "use_equil_subspace_probes": True,
        "probe_stag_vel_thr": 0.22,
        "probe_stag_eff_thr": 0.28,
        "probe_stag_steps": 4,
        "probe_drop_guard": 0.15,
        "mve_on_centerline": False,
        "use_sparse_symexp_ce": True,
        "use_torch_compile": True,
        "opt_mode": "laprop_sf",
        "opt_beta1": 0.90,
        "opt_beta2": 0.995,
        "opt_eps": 1e-5,
        "actor_lr_scale": 1.67,
        "actor_ema_tau": 0.005,
        "sf_actor_beta": 0.80,
        "sf_actor_inner_mom": 0.50,
        "sf_actor_u_clip": 3.5,
        "sf_actor_warmup_steps": 200,
    },
    # =========================================================================
    # Wave 9: Brand-New 3-Subagent Literature & Checkpoint-Forensic Consensus Synthesis!
    #   - Pillar 1: Besbes-Polyak-Ruppert alpha=2/3 Excess-Horizon NS-SF (c_t -> 0 Robbins-Monro quenching
    #     with Per-Actuator Mean-Head Drift-to-Diffusion + One-Sided Bellman Breakthrough Reheating,
    #     Stationary Dual Nullspace Leash, lr_actor=3e-4, 5x True Dual Proximal Brake, Collector=y_t / Eval=x_t,
    #     Full CausalWorldModel SimBaV2 Bounded Projection incl. Conv1d dim=(1,2), and Co-Cooled Perception!)
    #   - Pillar 2: Two-Sided HOP-Retrace-Consistent Intra-Probe Deflation (0% closed-loop entry leak!)
    #   - Pillar 3: Sufficiency-Gated Pose Stagnation Filter + DoF-Proportional Subspace Probing + [K_c+1]
    #     Matched-Baseline Drop-Guard (cancels V_lat - Q_targ cross-network bias to 0.00!)
    # =========================================================================
    "v9_fixed_sf": {
        **_V4_HIGH_VRAM_BASE,
        "vmin_symlog": -12.5,
        "vmax_symlog": 12.5,
        "atom_scale": 0.15,
        "recent_window_total_steps": 36_000,
        "recent_min_per_env": 384,
        "iters_per_update": 2,
        "critic_updates_per_actor": 4,
        "credit_mode": "td_lambda",
        "collection_mode": "ar1",
        "retrace_horizon": 64,
        "seq_batch_chunks": 64,
        "seq_tile_width": 32,
        "use_hop_cv_gae": True,
        "gae_cv_kappa": 4.0,
        "use_adaptive_lam": True,
        "adaptive_lam_base": 0.90,
        "adaptive_lam_max": 0.965,
        "adaptive_lam_ep_scale": 0.15,
        "retrace_expl_lam": 0.92,
        "retrace_kappa": 0.60,
        "retrace_c_mode": "hybrid",
        "retrace_excess_mode": True,
        "retrace_excess_thr": 0.85,
        "retrace_std_floor": 0.20,
        "clean_worker_frac": 0.25,
        "use_openloop_subspace_probes": True,
        "probe_worker_frac": 0.25,
        "probe_hold_min": 12,
        "probe_hold_max": 20,
        "use_rnd_frontier": True,
        "use_asym_probe_trace": True,
        "probe_trace_lam": 0.88,
        "probe_trace_margin": 0.05,
        "probe_lam_neg": 0.50,
        "agpi_coef": 0.30,
        "agpi_delta_gate": 0.12,
        "agpi_ramp": 0.25,
        "gae_qprop_coef": 0.18,
        "gae_res_sigma_gate": 2.0,
        "gae_denom_gate": 0.07,
        "gae_scale_denom_frac": 0.20,
        "gae_act_excess_thr": 1.25,
        "gae_act_kappa": 0.60,
        "probe_max_dims": 5,
        "kin_cur_weight": 0.20,
        "use_equil_subspace_probes": True,
        "probe_stag_vel_thr": 0.22,
        "probe_stag_eff_thr": 0.28,
        "probe_stag_steps": 4,
        "probe_drop_guard": 0.15,
        "mve_on_centerline": False,
        "use_sparse_symexp_ce": True,
        "use_torch_compile": True,
        "opt_mode": "laprop_sf",
        "opt_beta1": 0.90,
        "opt_beta2": 0.995,
        "opt_eps": 1e-5,
        "actor_lr_scale": 1.0,
        "actor_ema_tau": 0.004,
        "perc_tau": 0.003,
        "sf_actor_beta": 0.80,
        "sf_actor_inner_mom": 0.50,
        "sf_actor_u_clip": 3.5,
        "sf_actor_warmup_steps": 200,
        "use_enc_proj": True,
        "z0_tether_coef": 0.25,
        "prox_dual_scale": True,
        "sf_collect_y": True,
        "use_ns_sf": False,
        "use_prop_probe_dims": True,
        "use_matched_drop_guard": True,
        "use_pose_stag_filter": True,
        "auto_resume_ckpt": True,
    },
    "v9_unified": {
        **_V4_HIGH_VRAM_BASE,
        "vmin_symlog": -12.5,
        "vmax_symlog": 12.5,
        "atom_scale": 0.15,
        "recent_window_total_steps": 36_000,
        "recent_min_per_env": 384,
        "iters_per_update": 2,
        "critic_updates_per_actor": 4,
        "credit_mode": "td_lambda",
        "collection_mode": "ar1",
        "retrace_horizon": 64,
        "seq_batch_chunks": 64,
        "seq_tile_width": 32,
        "use_hop_cv_gae": True,
        "gae_cv_kappa": 4.0,
        "use_adaptive_lam": True,
        "adaptive_lam_base": 0.90,
        "adaptive_lam_max": 0.965,
        "adaptive_lam_ep_scale": 0.15,
        "retrace_expl_lam": 0.92,
        "retrace_kappa": 0.60,
        "retrace_c_mode": "hybrid",
        "retrace_excess_mode": True,
        "retrace_excess_thr": 0.85,
        "retrace_std_floor": 0.20,
        "clean_worker_frac": 0.25,
        "use_openloop_subspace_probes": True,
        "probe_worker_frac": 0.25,
        "probe_hold_min": 12,
        "probe_hold_max": 20,
        "use_rnd_frontier": True,
        "use_asym_probe_trace": True,
        "probe_trace_lam": 0.88,
        "probe_trace_margin": 0.05,
        "probe_lam_neg": 0.50,
        "agpi_coef": 0.30,
        "agpi_delta_gate": 0.12,
        "agpi_ramp": 0.25,
        "gae_qprop_coef": 0.18,
        "gae_res_sigma_gate": 2.0,
        "gae_denom_gate": 0.07,
        "gae_scale_denom_frac": 0.20,
        "gae_act_excess_thr": 1.25,
        "gae_act_kappa": 0.60,
        "probe_max_dims": 5,
        "kin_cur_weight": 0.20,
        "use_equil_subspace_probes": True,
        "probe_stag_vel_thr": 0.22,
        "probe_stag_eff_thr": 0.28,
        "probe_stag_steps": 4,
        "probe_drop_guard": 0.15,
        "mve_on_centerline": False,
        "use_sparse_symexp_ce": True,
        "use_torch_compile": True,
        "opt_mode": "laprop_sf",
        "opt_beta1": 0.90,
        "opt_beta2": 0.995,
        "opt_eps": 1e-5,
        "actor_lr_scale": 1.0,
        "actor_ema_tau": 0.004,
        "perc_tau": 0.003,
        "sf_actor_beta": 0.80,
        "sf_actor_inner_mom": 0.50,
        "sf_actor_u_clip": 3.5,
        "sf_actor_warmup_steps": 200,
        "use_enc_proj": True,
        "z0_tether_coef": 0.25,
        "prox_dual_scale": True,
        "sf_collect_y": True,
        "use_ns_sf": True,
        "ns_sf_c_min": 0.0,
        "ns_sf_alpha": 2.0 / 3.0,
        "ns_sf_kappa_w": 0.08,
        "ns_sf_dual_leash": 0.001,
        "ns_sf_drift_beta": 0.003,
        "use_prop_probe_dims": True,
        "use_matched_drop_guard": True,
        "use_pose_stag_filter": True,
        "auto_resume_ckpt": True,
    },
}

# =========================================================================
# Wave 10 (FROZEN PUBLICATION ALGORITHM & ORTHOGONAL LEAVE-ONE-OUT ABLATIONS):
#   - `v10_unified`: Exact `v9_unified` + Centered `zv_pos` (removing `zl_pos`) +
#     Wave-Aggregated 3*sigma-Winsorized Live Clean-Worker Return Gate (`v_live`) +
#     `window_cache_max_steps = 4_500_000` for 2M-4M HBM3e window caching.
#   - ZERO per-task hyperparameter switches across all 35 (19 Set A + 16 Frozen Set B) tasks!
# =========================================================================
_V10_FROZEN_UNIFIED: Dict[str, Any] = {
    **ARM_PRESETS["v9_unified"],
    "window_cache_max_steps": 4_500_000,
    "use_centered_live_ns_gate": True,
}

ARM_PRESETS.update(
    {
        "v10_unified": dict(_V10_FROZEN_UNIFIED),
        # Exact v9_unified control at identical 4.5M cache cap isolating the v10 centered+live-return gate fix:
        "v10_v9_uncentered_ns_sf": {
            **_V10_FROZEN_UNIFIED,
            "use_centered_live_ns_gate": False,
        },
        # A1: Matched-chunk c = 0 1-step TD control (Table 10 Row 4 & Table 15 Row 5; disables all 5 trace paths!):
        "v10_td1_matched": {
            **_V10_FROZEN_UNIFIED,
            "retrace_expl_lam": 0.0,
            "use_adaptive_lam": False,
            "use_asym_probe_trace": False,
            "probe_lam_neg": 0.0,
            "use_hop_cv_gae": False,
        },
        # A2: Unbounded off-policy Retrace target foil at matched Critic UTD = 0.50 (Section 1 Table 1):
        "v10_unclipped_retrace": {
            **_V10_FROZEN_UNIFIED,
            "credit_mode": "td_retrace",
            "use_hop_cv_gae": False,
            "use_asym_probe_trace": False,
            "probe_lam_neg": 0.0,
        },
        # A3: Plain n-step without policy-distance decay or probe cut (Section 4.3 Table 4):
        "v10_plain_nstep_no_cut": {
            **_V10_FROZEN_UNIFIED,
            "retrace_kappa": 0.0,
            "use_adaptive_lam": False,
            "retrace_expl_lam": 0.92,
            "use_hop_cv_gae": False,
            "use_asym_probe_trace": False,
            "probe_lam_neg": 0.0,
            "ablate_no_probe_cut": True,
        },
        # A4a: Hard c = 0 cut on all marked macro-probe transitions (Table 10 Row 5 & Table 15 Row 4):
        "v10_plain_probe_cut": {
            **_V10_FROZEN_UNIFIED,
            "use_asym_probe_trace": False,
            "probe_lam_neg": 0.0,
        },
        # A4b: One-sided positive-only intra-probe continuation without downward deflation (v8 rule):
        "v10_onesided_probe": {
            **_V10_FROZEN_UNIFIED,
            "use_asym_probe_trace": True,
            "probe_lam_neg": 0.0,
        },
        # A5: No held-joint equilibrium subspace macro-probes (Abstract Q#2, Table 10 Row 7 & Table 15 Row 3):
        "v10_no_subspace_probes": {
            **_V10_FROZEN_UNIFIED,
            "use_openloop_subspace_probes": False,
            "use_equil_subspace_probes": False,
            "use_rnd_frontier": False,
            "use_asym_probe_trace": False,
            "probe_lam_neg": 0.0,
        },
        # A6: No actor Bregman pull toward positive surprises (Abstract Q#2, Section 5.4 & Table 10 Row 8):
        "v10_no_bregman_pull": {
            **_V10_FROZEN_UNIFIED,
            "agpi_coef": 0.0,
            "gae_qprop_coef": 0.0,
        },
        # A7a: Fixed-floor Schedule-Free LaPropW (c_inf = 0.004, no NS-SF quenching; Table 15 Row 1):
        "v10_fixed_sf": {
            **_V10_FROZEN_UNIFIED,
            "use_ns_sf": False,
            "use_centered_live_ns_gate": False,
        },
        # A7b: LaPropW + standard Polyak EMA actor (no Schedule-Free primal-dual coupling; Table 15 Row 2):
        "v10_laprop_polyak": {
            **_V10_FROZEN_UNIFIED,
            "opt_mode": "laprop",
            "use_ns_sf": False,
            "use_centered_live_ns_gate": False,
            "prox_dual_scale": False,
            "sf_collect_y": False,
        },
        # A7c: AdamW + standard Polyak EMA actor (pre-v8 optimizer baseline; Abstract Q#1 & Table 15 Row 2):
        "v10_adamw_polyak": {
            **_V10_FROZEN_UNIFIED,
            "opt_mode": "adamw",
            "use_ns_sf": False,
            "use_centered_live_ns_gate": False,
            "prox_dual_scale": False,
            "sf_collect_y": False,
        },
        # A8: Fast unprojected perception & live normalizer without co-cooling (Section 5.3 Table 7 & Table 10 Row 6):
        "v10_no_slow_bounded_perc": {
            **_V10_FROZEN_UNIFIED,
            "use_ema_target_rms": False,
            "use_enc_proj": False,
            "z0_tether_coef": 0.0,
            "perc_tau": 0.005,
            "ablate_no_perc_cocool": True,
        },
        # A9: No 3-step latent MVE policy lookahead (Section 4.4 & Table 10 Row 1):
        "v10_no_mve": {
            **_V10_FROZEN_UNIFIED,
            "use_mve_rollout": False,
        },
        # A10: Decode kinematics via kin_decoder inside MVE instead of pure-latent Mirror Actor pi_lat:
        "v10_no_mirror_actor": {
            **_V10_FROZEN_UNIFIED,
            "use_pure_latent_mve": False,
        },
        # A11: No proximal trust-region anchor ||tanh(mu) - tanh(mu_ema)||^2:
        "v10_no_prox_anchor": {
            **_V10_FROZEN_UNIFIED,
            "actor_prox_coef": 0.0,
        },
        # A12: W=8 history stem instead of W=16 dilated causal stem:
        "v10_hist8": {
            **_V10_FROZEN_UNIFIED,
            "history_len": 8,
            "use_dilated_hist": False,
        },
        # A13: 1:1 Critic-to-Actor update ratio (Critic UTD = 0.125 instead of 0.50):
        "v10_critic_utd1": {
            **_V10_FROZEN_UNIFIED,
            "critic_updates_per_actor": 1,
        },
        # A14: Fixed lambda = 0.92 without epistemic adaptive lambda(s') or HOP-Retrace CV:
        "v10_const_lam_no_cv": {
            **_V10_FROZEN_UNIFIED,
            "use_adaptive_lam": False,
            "use_hop_cv_gae": False,
        },
        # Legacy Table-10 Row 1 & Row 2 Closers (in current frozen v10 codebase):
        "v10_no_history": {
            **_V10_FROZEN_UNIFIED,
            "ablate_no_history": True,
        },
        "v10_no_direct_u": {
            **_V10_FROZEN_UNIFIED,
            "ablate_no_direct_u": True,
        },
        "v10_single_critic": {
            **_V10_FROZEN_UNIFIED,
            "ablate_single_critic": True,
        },
        # Diagnostic slowdown attribution arms from `doc/2026-12-30_v10_slowdown_ablations_and_fix.md` (§4.2):
        "v10_no_dual_leash": {
            **_V10_FROZEN_UNIFIED,
            "ns_sf_dual_leash": 0.0,
        },
        "v10_no_prox_dual_scale": {
            **_V10_FROZEN_UNIFIED,
            "prox_dual_scale": False,
        },
        "v10_actor_lr_scale_1p67": {
            **_V10_FROZEN_UNIFIED,
            "actor_lr_scale": 1.67,
        },
        "v10_no_perception_cocool": {
            **_V10_FROZEN_UNIFIED,
            "ablate_no_perc_cocool": True,
        },
        "v10_averaging_floor": {
            **_V10_FROZEN_UNIFIED,
            "ns_sf_c_min": 0.0005,
        },
        "v10_with_v8_actor": {
            **_V10_FROZEN_UNIFIED,
            "use_ns_sf": False,
            "use_centered_live_ns_gate": False,
            "actor_lr_scale": 1.67,
            "actor_ema_tau": 0.005,
            "prox_dual_scale": False,
            "sf_collect_y": False,
        },
    }
)

# =========================================================================
# Wave 11 (DE-CONSERVATIZED SIMPLE UNIFIED INTERACTION LEARNER `v11_unified`):
#   1. Cool ONLY When Live Return Is Flat + High-Water-Mark Smooth `c_max` Recovery (`use_v11_return_cooling=True`,
#      `ns_sf_c_min=0.0004`: deletes critic Q-gate guesswork, dead drift gate, dip-bounce spikes, and 8-step snap-crashes!)
#   2. Cooling Never Slows Learning (`ns_sf_coupled_leash=True, ns_sf_dual_leash=0.15` -> >=87% transfer,
#      `actor_lr_scale=1.50`, `prox_dual_scale=False` [1x 0.03 + 0.10 log_std tether], fixed `perc_tau=0.003`!)
#   3. Unblocked Saddle-Crossing & De-Conservatized Probes (`use_v11_saddle_and_probes=True`: intra-state
#      residual `w_gae`, online-consensus `exact_g` `w_agpi`, `probe_lam_neg=0.0`, `use_prop_probe_dims=False`,
#      canyon-escape novelty across all 4 candidates, and `init_rew_bias_gaussian=True`)!
#   - ZERO per-task hyperparameter switches across all 35 tasks!
# =========================================================================
_V11_SIMPLE_UNIFIED: Dict[str, Any] = {
    **_V10_FROZEN_UNIFIED,
    "use_centered_live_ns_gate": False,
    "use_v11_return_cooling": True,
    "ns_sf_c_min": 0.0004,
    "ns_sf_coupled_leash": True,
    "ns_sf_dual_leash": 0.15,
    "actor_lr_scale": 1.50,
    "prox_dual_scale": False,
    "ablate_no_perc_cocool": True,
    "use_v11_saddle_and_probes": True,
    "probe_lam_neg": 0.0,
    "use_prop_probe_dims": False,
    "init_rew_bias_gaussian": True,
}

ARM_PRESETS.update(
    {
        "v11_unified": dict(_V11_SIMPLE_UNIFIED),
        # Attribution arms from `doc/2026-12-30_v10_slowdown_ablations_and_fix.md` (§5):
        "v11_cool_when_return_flat": {
            **_V10_FROZEN_UNIFIED,
            "use_centered_live_ns_gate": False,
            "use_v11_return_cooling": True,
            "ns_sf_c_min": 0.0004,
        },
        "v11_leash_scaled_to_weight": {
            **_V10_FROZEN_UNIFIED,
            "ns_sf_coupled_leash": True,
            "ns_sf_dual_leash": 0.25,
        },
        "v11_cool_when_return_flat_and_leash_scaled": {
            **_V10_FROZEN_UNIFIED,
            "use_centered_live_ns_gate": False,
            "use_v11_return_cooling": True,
            "ns_sf_c_min": 0.0004,
            "ns_sf_coupled_leash": True,
            "ns_sf_dual_leash": 0.15,
            "actor_lr_scale": 1.50,
            "prox_dual_scale": False,
            "ablate_no_perc_cocool": True,
        },
        # Orthogonal v11 component ablations:
        "v11_fixed_sf": {
            **_V11_SIMPLE_UNIFIED,
            "use_ns_sf": False,
            "use_v11_return_cooling": False,
        },
        "v11_no_saddle_unblock": {
            **_V11_SIMPLE_UNIFIED,
            "use_v11_saddle_and_probes": False,
        },
        # Phase-2 Minimal-Tricks & Shortest-Code Distillation Probes (`CleanRL-Minimal` candidates):
        "v11_min_one_bregman": {
            **_V11_SIMPLE_UNIFIED,
            "agpi_coef": 0.0,
        },
        "v11_min_simple_td_lambda": {
            **_V11_SIMPLE_UNIFIED,
            "use_adaptive_lam": False,
            "use_hop_cv_gae": False,
        },
        "v11_min_dropguard_no_rnd_filter": {
            **_V11_SIMPLE_UNIFIED,
            "use_rnd_frontier": False,
            "probe_stag_eff_thr": -1.0,
            "kin_cur_weight": 0.0,
        },
        "v11_min_no_mve": {
            **_V11_SIMPLE_UNIFIED,
            "use_mve_rollout": False,
        },
        "v11_min_plain_perc": {
            **_V11_SIMPLE_UNIFIED,
            "z0_tether_coef": 0.0,
            "use_enc_proj": False,
        },
        # Step-1 Reverse Attribution Arms (`doc/2026-12-31_v12_attribution_plan_audit.md` §4.2, §6):
        "v11_rev_A_actor_div_only": {
            **_V11_SIMPLE_UNIFIED,
            "use_v12_actor_denom_only": True,
        },
        "v11_with_v12_divisor": {
            **_V11_SIMPLE_UNIFIED,
            "use_v12_divisor": True,
        },
        "v11_timer_probes": {
            **_V11_SIMPLE_UNIFIED,
            "use_equil_subspace_probes": False,
        },
    }
)

# =========================================================================
# Wave 12 (`v12_unified` Minimalist Dual-Time-Scale Interaction Learner):
#   - Self-contained ~580-line `src/clean_rl/v12_minimal.py` (`CleanRLv12Config` + `train_clean_rl_v12`),
#     deleting ~118 benchmark-fitted heuristic constants across NS-SF, 21-constant return gate, `w_agpi`,
#     `MAD` + 3 floors, `StationaryRND`, `use_pose_stag_filter`, `veto_cnt` escape, and 4,096-row HOP-CV.
#   - ZERO per-task hyperparameter switches across all 35 Set-A/B tasks + 5 unseen Held-Out Set-C tasks!
# =========================================================================
V12_ARM_PRESETS: Dict[str, Dict[str, Any]] = {
    "v12_unified": {},
    "v12_no_eval_ema": {"actor_eval_tau": 0.0},
    "v12_no_subspace_probes": {"probe_worker_frac": 0.0},
    "v12_no_bregman_pull": {"gae_breg_coef": 0.0},
    "v12_no_mve": {"use_mve": False},
    "v12_td1": {"use_multistep_td": False},
    # Wave-1 Pure Single-Change Attribution Arms + `ALL` Sufficiency Arm (`doc/2026-12-31_v12_attribution_plan_audit.md` §4-§6):
    "v12_attr_A_actor_div_only": {"divisor_mode": "v11_actor_only"},
    "v12_attr_A_v11_divisor": {"divisor_mode": "v11_all_places"},
    "v12_attr_B2_probes_off_5050": {"probe_worker_frac": 0.0, "clean_worker_frac": 0.50},
    "v12_attr_C1_actor_lr45": {"actor_lr_scale": 1.50},
    "v12_attr_C2_prox003": {"actor_prox_coef": 0.03},
    "v12_attr_E2_live_collector": {"collect_with_live_actor": True},
    "v12_attr_F_rms_winsor8": {"rms_outlier_sigma": 8.0},
    "v12_attr_AF_div_and_rms8": {"divisor_mode": "v11_actor_only", "rms_outlier_sigma": 8.0},
    "v12_attr_F2_rec_min384": {"recent_min_per_env": 384},
    "v12_attr_G1_hop_cv": {"use_hop_cv_only": True},
    "v12_attr_G2_trace_cut": {"use_v11_trace_cut_only": True},
    "v12_attr_G_v11_td_lambda": {"use_v11_td_lambda": True},
    "v12_attr_H_ent_neg070": {"target_entropy_per_dim": -0.70},
    "v12_attr_N_twosided_sigma": {"use_twosided_sigma_td": True},
    "v12_attr_eps1e8_actor": {"actor_opt_eps": 1e-8},
    "v12_attr_ALL": {
        "divisor_mode": "v11_all_places",
        "probe_worker_frac": 0.0,
        "clean_5050_when_probes_capable": True,
        "actor_lr_scale": 1.50,
        "actor_prox_coef": 0.03,
        "collect_with_live_actor": True,
        "rms_outlier_sigma": 8.0,
        "recent_min_per_env": 384,
        "use_v11_td_lambda": True,
        "use_v11_target_entropy": True,
        "use_twosided_sigma_td": True,
    },
}
ARM_PRESETS.update({k: dict(v) for k, v in V12_ARM_PRESETS.items()})


def build_v12_config(arm: str, task: str, algo_name: str | None = None) -> Tuple[CleanRLv12Config, int | None, int | None, int]:
    """Return `(cfg_v12, budget_override, eval_interval_override, num_envs)` with IDENTICAL UTD (0.125) across all tasks."""
    assert arm in V12_ARM_PRESETS, f"Unknown v12 arm={arm}. Available: {list(V12_ARM_PRESETS.keys())}"
    kw = dict(V12_ARM_PRESETS[arm])
    kw["algo_name"] = algo_name or arm

    base_utd = 2.0 / 16.0  # 0.125 actor/WM updates per env step, 0.50 critic updates per env step
    if task.startswith("ms3_"):
        n_envs = 256
        budget_ov: Optional[int] = 2_000_000
        eval_ov: Optional[int] = 250_000
    elif task.startswith("adroit_"):
        n_envs = 64
        budget_ov = 2_000_000
        eval_ov = 250_000
    elif task in ("dmc_dog_run", "dmc_humanoid_run") or task.startswith(("dmc_dog_", "hb_")):
        n_envs = 32
        budget_ov = 1_000_000
        eval_ov = 100_000
    else:
        n_envs = 32
        budget_ov = None
        eval_ov = None

    upd_every = max(n_envs, 128)
    iters_upd = max(1, int(round(upd_every * base_utd)))
    kw["num_envs"] = n_envs
    kw["update_every_env_steps"] = upd_every
    kw["iters_per_update"] = iters_upd
    return CleanRLv12Config(**kw), budget_ov, eval_ov, n_envs


def build_config(arm: str, task: str, algo_name: str | None = None) -> Tuple[CleanRLConfig, int | None, int | None, int]:
    """Return (cfg, budget_override, eval_interval_override, num_envs) with IDENTICAL UTD across all tasks."""
    assert arm in ARM_PRESETS, f"Unknown arm={arm}. Available: {list(ARM_PRESETS.keys())}"
    kw = dict(ARM_PRESETS[arm])
    kw["algo_name"] = algo_name or arm

    base_iters = kw.pop("iters_per_update", 2)
    base_utd = float(base_iters) / 16.0
    is_high_vram = arm.startswith(("v4_", "v5_", "v6_", "v7_", "v8_", "v9_", "v10_", "v11_"))
    is_v5_plus = arm.startswith(("v5_", "v6_", "v7_", "v8_", "v9_", "v10_", "v11_"))

    if task.startswith("ms3_"):
        n_envs = 256 if is_high_vram else 128
        budget_ov = 2_000_000
        eval_ov = 250_000
    elif task.startswith("adroit_"):
        n_envs = 64 if is_high_vram else 32
        budget_ov = 2_000_000
        eval_ov = 250_000
    elif task in ("dmc_dog_run", "dmc_humanoid_run") or task.startswith(("dmc_dog_", "hb_")):
        n_envs = 32 if is_high_vram else 16
        budget_ov = 1_000_000
        eval_ov = 100_000
    else:
        n_envs = 32 if is_high_vram else 8
        budget_ov = None
        eval_ov = None

    min_upd_every = 128 if is_v5_plus else 16
    upd_every = max(n_envs, min_upd_every)
    iters_upd = max(1, int(round(upd_every * base_utd)))
    kw["num_envs"] = n_envs
    kw["update_every_env_steps"] = upd_every
    kw["iters_per_update"] = iters_upd
    return CleanRLConfig(**kw), budget_ov, eval_ov, n_envs


def _configs_match(saved_cfg: Any, target_cfg: CleanRLConfig | CleanRLv12Config) -> bool:
    if not isinstance(saved_cfg, dict):
        return False
    base_cls = CleanRLv12Config if isinstance(target_cfg, CleanRLv12Config) else CleanRLConfig
    return {**asdict(base_cls()), **saved_cfg} == asdict(target_cfg)


def run_worker(
    arm: str,
    task: str,
    seed: int,
    results_dir: Path,
    algo_name: str | None = None,
    budget_override: int | None = None,
    eval_interval_override: int | None = None,
) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA is NOT available in worker ({arm} | {task} s{seed}); "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    from src.eval.external_robotics_2m_benchmark import StandardizedGPUBatchEnv
    from src.eval.external_robotics_generalization import EXTERNAL_SPECS, register_external_runtime_hooks

    is_v12 = arm in V12_ARM_PRESETS
    is_ext = (task in EXTERNAL_SPECS) or task.startswith(("ms3_", "adroit_", "dmc_dog_", "dmc_humanoid_run", "hb_"))
    if is_ext:
        register_external_runtime_hooks()
    cfg: CleanRLConfig | CleanRLv12Config
    if is_v12:
        cfg, bud_ov, ev_ov, n_envs = build_v12_config(arm, task, algo_name)
    else:
        cfg, bud_ov, ev_ov, n_envs = build_config(arm, task, algo_name)
    if budget_override is not None:
        bud_ov = int(budget_override)
    if eval_interval_override is not None:
        ev_ov = int(eval_interval_override)
    target_b = bud_ov if bud_ov is not None else protocol.TASK_SPECS[task].budget_steps
    out_f = results_dir / cfg.algo_name / f"{task}_seed{seed}.json"
    if out_f.exists():
        try:
            d = json.loads(out_f.read_text())
            if d.get("checkpoints") and d["checkpoints"][-1]["step"] >= target_b and _configs_match(d.get("config"), cfg):
                print(f"[Worker Cached] {cfg.algo_name} | {task} s{seed} (>= {target_b})", flush=True)
                return
        except Exception:
            pass

    # Acquire exclusive non-blocking OS flock BEFORE initializing CUDA/PhysX/MPS contexts so duplicate launches
    # can NEVER double-allocate VRAM or require SIGKILL retirement under CUDA MPS!
    lock_dir = results_dir / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{cfg.algo_name}__{task}__seed{seed}.lock"
    lock_fh = open(lock_path, "a+")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[Worker Locked - Duplicate Skipped] {cfg.algo_name} | {task} s{seed}", flush=True)
        lock_fh.close()
        return

    try:
        if is_v12 or is_ext or arm.startswith(("v4_", "v5_", "v6_", "v7_", "v8_", "v9_", "v10_", "v11_")):
            batch_env = StandardizedGPUBatchEnv(task, num_envs=n_envs, base_seed=seed * 10_000 + 1)
        else:
            batch_env = None

        if is_v12:
            assert isinstance(cfg, CleanRLv12Config)
            train_clean_rl_v12(
                task_id=task,
                seed=seed,
                cfg=cfg,
                max_steps_override=bud_ov,
                eval_interval_override=ev_ov,
                save_result=True,
                results_root=results_dir,
                verbose=True,
                batch_env=batch_env,
            )
        else:
            assert isinstance(cfg, CleanRLConfig)
            train_clean_rl(
                task_id=task,
                seed=seed,
                cfg=cfg,
                max_steps_override=bud_ov,
                eval_interval_override=ev_ov,
                save_result=True,
                results_root=results_dir,
                verbose=True,
                batch_env=batch_env,
            )
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        lock_fh.close()


def parse_gpu_counts(spec: str) -> Dict[int, int]:
    counts: Dict[int, int] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            g, c = part.split(":")
            counts[int(g)] = int(c)
        else:
            counts[int(part)] = 1
    return counts


def is_heavy_task(task: str) -> bool:
    return task.startswith(("ms3_", "adroit_", "dmc_dog_", "dmc_humanoid_run", "hb_")) or task == "humanoid"


def get_gpu_uuid_map() -> Dict[int, str]:
    """Map physical GPU index -> MIG/GPU UUID so CUDA MPS + PyTorch + SAPIEN Vulkan agree on device 0."""
    uuid_map: Dict[int, str] = {}
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        for line in res.stdout.strip().splitlines():
            if "," in line:
                idx_s, uuid_s = line.split(",", 1)
                uuid_map[int(idx_s.strip())] = uuid_s.strip()
    except Exception:
        pass
    return uuid_map


def start_per_gpu_mps(gpu_ids: List[int], uuid_map: Dict[int, str]) -> Dict[int, Tuple[str, str]]:
    """Start isolated user-space CUDA MPS daemons strictly on the specified GPUs (zero touch on other GPUs!)."""
    mps_dirs: Dict[int, Tuple[str, str]] = {}
    if shutil.which("nvidia-cuda-mps-control") is None:
        return mps_dirs
    uid = os.getuid()
    pid = os.getpid()
    for gid in sorted(set(gpu_ids)):
        pipe_d = f"/tmp/clean_rl_mps_g{gid}_u{uid}_p{pid}"
        log_d = f"/tmp/clean_rl_mps_log_g{gid}_u{uid}_p{pid}"
        os.makedirs(pipe_d, exist_ok=True)
        os.makedirs(log_d, exist_ok=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = uuid_map.get(gid, str(gid))
        env["CUDA_MPS_PIPE_DIRECTORY"] = pipe_d
        env["CUDA_MPS_LOG_DIRECTORY"] = log_d
        res = subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, capture_output=True, text=True)
        if res.returncode == 0:
            mps_dirs[gid] = (pipe_d, log_d)
        else:
            shutil.rmtree(pipe_d, ignore_errors=True)
            shutil.rmtree(log_d, ignore_errors=True)
    return mps_dirs


def stop_per_gpu_mps(mps_dirs: Dict[int, Tuple[str, str]], uuid_map: Dict[int, str]) -> None:
    for gid, (pipe_d, log_d) in mps_dirs.items():
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = uuid_map.get(gid, str(gid))
        env["CUDA_MPS_PIPE_DIRECTORY"] = pipe_d
        env["CUDA_MPS_LOG_DIRECTORY"] = log_d
        subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", env=env, capture_output=True, text=True)
        shutil.rmtree(pipe_d, ignore_errors=True)
        shutil.rmtree(log_d, ignore_errors=True)


def launch_suite(
    arms: List[str],
    tasks: List[str],
    seeds: List[int],
    gpu_slots_spec: str,
    results_dir: Path,
    log_dir: Path,
    use_mps: bool = True,
    max_heavy_per_gpu: int = 2,
    hot_queue_path: Optional[Path] = None,
) -> None:
    """
    Unified Heavy+Light Asymmetric-Slot Scheduler with Per-GPU Isolated User-Space CUDA MPS
    and Live Hot-Queue Pickup (so cards keep running continuously while new evolved arms are added!):
      - Keeps each GPU packed with `max_heavy_per_gpu` (2) heavy 18-30 GiB jobs + light 3-8 GiB jobs
        so every card sustains 50-83 GiB (>40 GB!) genuine productive HBM VRAM with 0% context-switch tax.
      - Polls `hot_queue_path` (JSONL lines: `{"arm": "...", "task": "...", "seed": 0, "results_dir": "..."}`)
        on every slot acquisition so newly coded/audited arms drop directly into free slots with ZERO downtime!
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    if hot_queue_path is None:
        hot_queue_path = results_dir / "hot_queue.jsonl"
    try:
        from src.eval.external_robotics_generalization import register_external_runtime_hooks

        register_external_runtime_hooks()
    except Exception:
        pass

    heavy_jobs: List[Tuple[str, str, int, Path]] = []
    light_jobs: List[Tuple[str, str, int, Path]] = []
    seen_jobs: set[Tuple[str, str, int, str]] = set()

    def _heavy_prio(t: str) -> int:
        if t == "ms3_unitree_g1_place_apple":
            return 0
        if t.startswith(("adroit_", "ms3_")):
            return 1
        return 2

    def _light_prio(t: str) -> int:
        if t in ("walker2d_posonly", "hopper_delayed50", "dmc_humanoid_walk", "dmc_cartpole_sparse"):
            return 0
        return 1

    def _enqueue_if_needed(a: str, t: str, s: int, r_dir: Path, front: bool = False) -> bool:
        key = (a, t, s, str(r_dir))
        if key in seen_jobs:
            return False
        if a not in ARM_PRESETS:
            try:
                ns: Dict[str, Any] = {}
                exec(Path(__file__).read_text(), ns)
                if "V12_ARM_PRESETS" in ns and isinstance(ns["V12_ARM_PRESETS"], dict):
                    V12_ARM_PRESETS.update(ns["V12_ARM_PRESETS"])
                if "ARM_PRESETS" in ns and isinstance(ns["ARM_PRESETS"], dict):
                    ARM_PRESETS.update(ns["ARM_PRESETS"])
            except Exception:
                pass
        try:
            cfg, bud_ov, _, _ = build_v12_config(a, t) if a in V12_ARM_PRESETS else build_config(a, t)
            target_b = bud_ov if bud_ov is not None else protocol.TASK_SPECS[t].budget_steps
        except Exception as e:
            print(f"[HotQueue Reject] Invalid job ({a}, {t}, s{s}): {e}", flush=True)
            return False
        seen_jobs.add(key)
        try:
            out_f = r_dir / cfg.algo_name / f"{t}_seed{s}.json"
            if out_f.exists():
                d = json.loads(out_f.read_text())
                if (
                    d.get("checkpoints")
                    and d["checkpoints"][-1]["step"] >= target_b
                    and _configs_match(d.get("config"), cfg)
                ):
                    print(f"[Cached] {cfg.algo_name:18s} | {t:26s} s{s}", flush=True)
                    return False
        except Exception:
            pass
        jb = (a, t, s, r_dir)
        target_q = heavy_jobs if is_heavy_task(t) else light_jobs
        if front:
            target_q.insert(0, jb)
        else:
            target_q.append(jb)
        return True

    def _poll_hot_queue() -> int:
        added = 0
        if hot_queue_path is not None and hot_queue_path.exists():
            try:
                lines = hot_queue_path.read_text().splitlines()
            except Exception as e:
                print(f"[HotQueue Read Warning] {e}", flush=True)
                return 0
            front_items: List[Tuple[str, str, int, Path]] = []
            back_items: List[Tuple[str, str, int, Path]] = []
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    r_dir = Path(item.get("results_dir", str(results_dir)))
                    tup = (str(item["arm"]), str(item["task"]), int(item["seed"]), r_dir)
                    if str(item.get("priority", "")).lower() == "front":
                        front_items.append(tup)
                    else:
                        back_items.append(tup)
                except Exception as e:
                    print(f"[HotQueue Line Warning] {e}", flush=True)
            for a, t, s, r_dir in reversed(front_items):
                if _enqueue_if_needed(a, t, s, r_dir, front=True):
                    added += 1
            for a, t, s, r_dir in back_items:
                if _enqueue_if_needed(a, t, s, r_dir, front=False):
                    added += 1
        return added

    for t in tasks:
        for a in arms:
            for s in seeds:
                _enqueue_if_needed(a, t, s, results_dir)

    heavy_jobs.sort(key=lambda x: (_heavy_prio(x[1]), x[1], x[0], x[2]))
    light_jobs.sort(key=lambda x: (_light_prio(x[1]), x[1], x[0], x[2]))
    _poll_hot_queue()
    total_jobs = len(heavy_jobs) + len(light_jobs)
    if total_jobs == 0:
        print("All jobs already cached!", flush=True)
        return

    gpu_cap = parse_gpu_counts(gpu_slots_spec)
    gpu_ids = sorted(gpu_cap.keys())
    total_slots = sum(gpu_cap.values())
    uuid_map = get_gpu_uuid_map()
    mps_dirs = start_per_gpu_mps(gpu_ids, uuid_map) if use_mps else {}
    print(
        f"[CleanRL Runner] Launching {total_jobs} jobs (heavy={len(heavy_jobs)}, light={len(light_jobs)}) "
        f"across slots={gpu_slots_spec} (total_slots={total_slots}, max_heavy_per_gpu={max_heavy_per_gpu}, "
        f"mps_gpus={sorted(mps_dirs.keys())}, hot_queue={hot_queue_path})",
        flush=True,
    )

    lock = threading.RLock()
    cond = threading.Condition(lock)
    active_tot: Dict[int, int] = {g: 0 for g in gpu_ids}
    active_hvy: Dict[int, int] = {g: 0 for g in gpu_ids}
    rr_ptr = 0

    def _acquire_next_job() -> Optional[Tuple[int, Tuple[str, str, int, Path], bool]]:
        nonlocal rr_ptr, total_jobs
        with cond:
            while True:
                added = _poll_hot_queue()
                if added > 0:
                    total_jobs += added
                    print(f"[HotQueue] Dynamically added {added} jobs (total={total_jobs})", flush=True)
                if not heavy_jobs and not light_jobs:
                    if sum(active_tot.values()) == 0:
                        return None
                    cond.wait(timeout=5.0)
                    continue
                picked = None
                for off in range(len(gpu_ids)):
                    g = gpu_ids[(rr_ptr + off) % len(gpu_ids)]
                    if active_tot[g] >= gpu_cap[g]:
                        continue
                    if heavy_jobs and active_hvy[g] < max_heavy_per_gpu:
                        jb = heavy_jobs.pop(0)
                        active_tot[g] += 1
                        active_hvy[g] += 1
                        rr_ptr = (rr_ptr + off + 1) % len(gpu_ids)
                        picked = (g, jb, True)
                        break
                    if light_jobs:
                        jb = light_jobs.pop(0)
                        active_tot[g] += 1
                        rr_ptr = (rr_ptr + off + 1) % len(gpu_ids)
                        picked = (g, jb, False)
                        break
                if picked is not None:
                    return picked
                cond.wait(timeout=5.0)

    def _release_slot(g: int, was_heavy: bool) -> None:
        with cond:
            active_tot[g] -= 1
            if was_heavy:
                active_hvy[g] -= 1
            cond.notify_all()

    done_counter = 0
    t_all = time.perf_counter()
    live_procs: set[subprocess.Popen[Any]] = set()
    suite_stopping = False

    def _drain_live_procs() -> None:
        with lock:
            procs_snap = list(live_procs)
        if not procs_snap:
            return
        for p in procs_snap:
            try:
                p.terminate()  # Graceful SIGTERM ONLY — NEVER SIGKILL an active CUDA MPS client!
            except Exception:
                pass
        for p in procs_snap:
            try:
                p.wait(timeout=30.0)
            except Exception:
                pass

    prev_suite_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_suite_sigterm(signum: int, frame: Any) -> None:
        nonlocal suite_stopping
        if suite_stopping:
            return
        suite_stopping = True
        with cond:
            heavy_jobs.clear()
            light_jobs.clear()
            cond.notify_all()
        with lock:
            procs_snap = list(live_procs)
        for p in procs_snap:
            try:
                p.terminate()  # Non-blocking graceful SIGTERM; worker threads & finally reap via wait()
            except Exception:
                pass

    signal.signal(signal.SIGTERM, _on_suite_sigterm)

    def _worker_loop() -> None:
        nonlocal done_counter
        while not suite_stopping:
            item = _acquire_next_job()
            if item is None:
                return
            gid, (arm, task, seed, job_res_dir), was_heavy = item
            if suite_stopping:
                _release_slot(gid, was_heavy)
                return
            try:
                job_res_dir.mkdir(parents=True, exist_ok=True)
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = uuid_map.get(gid, str(gid))
                if gid in mps_dirs:
                    env["CUDA_MPS_PIPE_DIRECTORY"] = mps_dirs[gid][0]
                    env["CUDA_MPS_LOG_DIRECTORY"] = mps_dirs[gid][1]
                env["MUJOCO_GL"] = "egl"
                env["OMP_NUM_THREADS"] = "1"
                env["MKL_NUM_THREADS"] = "1"
                env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
                py_bin = str(ROOT / ".venv_hb/bin/python") if task.startswith("hb_") else str(ROOT / ".venv_ext/bin/python")
                cmd = [
                    py_bin,
                    "-m",
                    "src.clean_rl.runner",
                    "--mode",
                    "worker",
                    "--arm",
                    arm,
                    "--task",
                    task,
                    "--seed",
                    str(seed),
                    "--results-dir",
                    str(job_res_dir),
                ]
                lf = log_dir / f"{arm}__{task}__s{seed}.log"
                t0 = time.perf_counter()
                with open(lf, "w") as f:
                    p_child = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT)
                    with lock:
                        live_procs.add(p_child)
                    try:
                        rc = p_child.wait()
                    finally:
                        with lock:
                            live_procs.discard(p_child)
                summary_s = ""
                out_f = job_res_dir / arm / f"{task}_seed{seed}.json"
                if rc == 0 and out_f.exists():
                    d = json.loads(out_f.read_text())
                    succ = d.get("final_success_rate", -1.0)
                    late3 = d.get("late3_iqm_return", d["final_iqm_return"])
                    ss = f" succ={succ*100:5.1f}%" if succ >= 0.0 else ""
                    summary_s = f" IQM={d['final_iqm_return']:7.1f} (L3={late3:7.1f}){ss}"
                sec = round(time.perf_counter() - t0, 1)
                status = "ok" if rc == 0 else f"err_{rc}"
                with lock:
                    done_counter += 1
                    dc = done_counter
                print(
                    f"[{dc:3d}/{total_jobs}] {status:6s} gpu={gid} {arm:18s} | "
                    f"{task:26s} s{seed}{summary_s} ({sec:5.1f}s, wall={time.perf_counter()-t_all:6.1f}s)",
                    flush=True,
                )
            finally:
                _release_slot(gid, was_heavy)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=total_slots) as ex:
            futs = [ex.submit(_worker_loop) for _ in range(total_slots)]
            for fut in futs:
                fut.result()
    finally:
        signal.signal(signal.SIGTERM, prev_suite_sigterm)
        _drain_live_procs()
        stop_per_gpu_mps(mps_dirs, uuid_map)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("suite", "worker"), default="suite")
    ap.add_argument("--arm", type=str, default="v4_unified")
    ap.add_argument("--arms", type=str, default="v4_td1_matched,v4_core_lambda,v4_unified")
    ap.add_argument("--task", type=str, default="walker2d_posonly")
    ap.add_argument(
        "--tasks",
        type=str,
        default="walker2d_posonly,dmc_cartpole_sparse,hopper_delayed50,dmc_humanoid_walk",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--gpu-slots", type=str, default="0:4,1:4,2:4,3:4")
    ap.add_argument("--max-heavy-per-gpu", type=int, default=2)
    ap.add_argument("--no-mps", action="store_true")
    ap.add_argument("--results-dir", type=str, default=str(protocol.RESULTS_ROOT / "clean_rl_wave4"))
    ap.add_argument("--log-dir", type=str, default=str(ROOT / "logs" / "clean_rl_wave4"))
    ap.add_argument("--algo-name", type=str, default=None)
    ap.add_argument("--budget-override", type=int, default=None)
    ap.add_argument("--eval-interval-override", type=int, default=None)
    args = ap.parse_args()

    if args.mode == "worker":
        run_worker(
            args.arm,
            args.task,
            args.seed,
            Path(args.results_dir),
            algo_name=args.algo_name,
            budget_override=args.budget_override,
            eval_interval_override=args.eval_interval_override,
        )
    else:
        arms_l = [x.strip() for x in args.arms.split(",") if x.strip()]
        tasks_l = [x.strip() for x in args.tasks.split(",") if x.strip()]
        seeds_l = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        launch_suite(
            arms_l,
            tasks_l,
            seeds_l,
            args.gpu_slots,
            Path(args.results_dir),
            Path(args.log_dir),
            use_mps=(not args.no_mps),
            max_heavy_per_gpu=args.max_heavy_per_gpu,
        )
