"""
CleanRL v12 (`v12_minimal.py`): Minimalist Dual-Time-Scale Interaction Learner.

Distills `v1..v11` into a single, self-contained ~580-line module with ZERO task-specific switches
and ~30 universal RL/architecture/optimizer hyperparameters:
  1. Unified `CapturableLaPropW` (`lr=3e-4`, `actor_opt_beta1=0.50`, `actor_u_clip=3.5`) + pure `2x` SimBaV2
     bounded row-norm projection across Critic, WorldModel, and Live Actor (`0` Schedule-Free dual `z_t`,
     `0` NS-SF, `0` 21-constant live-return cooling gate).
  2. Dual-Time-Scale Polyak Separation:
     - Fast `actor_targ` (`tau=0.005`) drives collection, `V_targ`, 3-step MVE, and proximal trust-region anchor
       (`0` phase lag, `0` mid-stage plateau freeze, `0` off-manifold `z_t -> y_t` collection poisoning).
     - Strictly passive co-averaged `(enc_eval, rms_eval, actor_eval)` (`tau_eval(t) = max(0.001, 2/(t+2))`,
       `0`-indexed) used ONLY at evaluation (`0` feedback into Bellman targets or exploration).
  3. Cliff-Proof One-Sided TD Residual RMS `sigma_td` + Lifetime-Replay (`B_old`) `P95 - P05` Return Scale
     + Single `(is_clean_0 | is_probe_0)` Saddle-Escape Bregman Pull `w_gae` (`0` `MAD` collapse, `0` `w_agpi`).
  4. Un-Crippled Periodic Subspace Probing (`act_dim >= 2`) with `[K_c + 1]` Matched Drop-Guard
     (`Delta Q_matched >= -1.0 * sigma_td`, `0` `StationaryRND`, `0` pose-stagnation filter, `0` forced escape).
  5. Constant-`lambda` (`0.92`) 64-Step Disjoint-32 TD(`lambda`) (`K_crit=4`, `0` 4,096-row HOP-CV pass)
     + Target-Normalized Future-Only `kin_decoder` + Consistent `scale_floor` Pure-Latent MVE.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import signal
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.clean_rl.buffer import CleanTrajectoryBuffer, compute_td_lambda_targets
from src.clean_rl.eval_actor import CleanCPUEvalActor
from src.clean_rl.networks import (
    CausalWorldModel,
    CleanGaussianActor,
    TwinDistributionalCritic,
    apply_bounded_row_norm,
    build_bounded_row_caps,
    build_encoder_bounded_caps,
    sparse_symexp_ce,
    sparse_symexp_targets,
)
from src.clean_rl.optimizers import CapturableLaPropW
from src.clean_rl.trainer import _extract_step_diagnostics
from src.common.building_blocks import RunningMeanStd, set_global_seed
from src.envs import suite
from src.envs.suite import TASK_SPECS
from src.eval.protocol import RESULTS_ROOT, evaluate_policy, save_run_result
from src.paradigms.amhc_control import ExactSymExpCategorical, ZeroCenteredRMS, scale_grad


@dataclass
class CleanRLv12Config:
    """Flat, minimal configuration for CleanRL v12 (~30 universal hyperparameters, 0 heuristic gates)."""

    algo_name: str = "v12_unified"

    # 1. MDP & Multi-Step Credit
    use_multistep_td: bool = True
    gamma: float = 0.99
    td_lambda: float = 0.92
    retrace_horizon: int = 64
    seq_batch_chunks: int = 64
    seq_tile_width: int = 32
    trace_excess_thr: float = 1.0
    trace_kappa: float = 0.50

    # 2. Scale-Invariant Distributional Grid
    num_bins: int = 201
    vmin_symlog: float = -12.5
    vmax_symlog: float = 12.5
    atom_scale: float = 0.15

    # 3. Causal World-Model & SimBaV2 Backbone
    history_len: int = 16
    phys_horizon: int = 3
    use_mve: bool = True
    sys_dim: int = 48
    mh_dim: int = 80
    hist_hidden_dim: int = 256
    enc_hidden_dim: int = 384
    dyn_hidden_dim: int = 384
    ctrl_hidden_dim: int = 512
    num_blocks: int = 2
    ensemble_size: int = 2
    row_norm_mult: float = 2.0

    # 4. Optimization & Dual-Time-Scale Targets
    lr: float = 3e-4
    enc_lr_scale: float = 0.60
    opt_beta1: float = 0.90
    actor_opt_beta1: float = 0.50
    opt_beta2: float = 0.995
    opt_eps: float = 1e-5
    weight_decay: float = 1e-5
    actor_u_clip: float = 3.5
    critic_tau: float = 0.005
    actor_targ_tau: float = 0.005
    perc_tau: float = 0.003
    actor_eval_tau: float = 0.001  # <=0.0 disables passive eval EMA (tracks target directly)
    max_grad_norm: float = 10.0

    # 5. Replay & Fixed Update-to-Data Ratio
    batch_size: int = 1024
    recent_batch_frac: float = 0.50
    recent_window_total_steps: int = 36_000
    num_envs: int = 32
    update_every_env_steps: int = 128
    iters_per_update: int = 16
    critic_updates_per_actor: int = 4
    warmup_steps: int = 4_000

    # 6. Policy, Saddle-Escape & Exploration
    obs_clip: float = 10.0
    delta_clip: float = 5.0
    scale_floor: float = 0.02
    v_targ_smooth_scale: float = 0.75
    mve_lam_max: float = 0.65
    det_centerline_weight: float = 0.25
    actor_prox_coef: float = 0.08
    gae_breg_coef: float = 0.15
    gae_sigma_gate: float = 2.5
    init_alpha: float = 0.015
    alpha_min: float = 1e-4
    alpha_max: float = 0.25
    target_entropy_per_dim: float = -0.60
    log_std_min: float = -5.0
    log_std_max: float = 1.5
    min_expl_std: float = 0.06
    clean_worker_frac: float = 0.25
    probe_worker_frac: float = 0.25
    probe_hold_min: int = 6
    probe_hold_max: int = 12
    probe_cd_min: int = 20
    probe_cd_max: int = 40
    drop_guard_sigma: float = 1.0

    # 7. Systems / Runtime Execution
    use_gpu_window_cache: bool = True
    window_cache_max_steps: int = 4_500_000
    use_bf16_amp: bool = True
    use_torch_compile: bool = True
    use_cuda_graph: bool = True
    mps_yield_every_replays: int = 2
    eval_episodes: int = 16
    save_checkpoints: bool = True
    save_every_eval_ckpt: bool = False
    auto_resume_ckpt: bool = True

    # 8. Step-1 Controlled Single-Change Attribution Toggles (all default to exact v12_unified)
    divisor_mode: str = "v12_perc_old"  # "v12_perc_old" | "v11_actor_only" | "v11_all_places"
    actor_lr_scale: float = 1.0
    actor_opt_eps: float = 0.0  # <=0 uses opt_eps; >0 overrides actor_opt eps ONLY
    collect_with_live_actor: bool = False
    rms_outlier_sigma: float = 0.0
    recent_min_per_env: int = 0
    use_hop_cv_only: bool = False
    use_v11_trace_cut_only: bool = False
    use_v11_td_lambda: bool = False
    use_twosided_sigma_td: bool = False
    use_v11_target_entropy: bool = False
    clean_5050_when_probes_capable: bool = False
    eval_live_actor: bool = True


def eval_critic_v12(
    critic: TwinDistributionalCritic,
    s: torch.Tensor,
    a: torch.Tensor,
    val_dist: ExactSymExpCategorical,
    s_scale: torch.Tensor,
    scale_floor: float,
) -> Dict[str, torch.Tensor]:
    """Evaluate twin distributional critic with consistent `scale_floor` uncertainty normalization."""
    l1_r, l2_r = critic.forward_logits(s, a)
    l1, l2 = l1_r.float(), l2_r.float()
    atoms = val_dist.atom_values
    q1 = torch.sum(F.softmax(l1, dim=-1) * atoms, dim=-1)
    q2 = torch.sum(F.softmax(l2, dim=-1) * atoms, dim=-1)
    inv_s = 1.0 / torch.clamp(s_scale.float(), min=scale_floor)
    q_min = torch.minimum(q1, q2)
    q_mean = 0.5 * (q1 + q2)
    return {
        "q_min": q_min,
        "q_mean": q_mean,
        "q_actor": 0.75 * q_min + 0.25 * q_mean,
        "ens_var": ((q1 - q2) * inv_s).pow(2),
    }


def eval_pure_latent_mve_v12(
    encoder: CausalWorldModel,
    val_dist: ExactSymExpCategorical,
    rew_dist: ExactSymExpCategorical,
    z0_det: torch.Tensor,
    a0_in: torch.Tensor,
    norm_scale: torch.Tensor,
    gamma: float,
    scale_floor: float,
    phys_horizon: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused 3-step pure-latent MVE rollout with exact `(1 - cos theta)/2` sphere disagreement & `scale_floor`."""
    M = encoder.ensemble_size
    z0_ens = z0_det.unsqueeze(0).expand(M, -1, -1)
    a0_ens = a0_in.unsqueeze(0).expand(M, -1, -1)

    z1, r0_log, c0_log = encoder.step_physics(z0_ens, a0_ens)
    c0 = torch.sigmoid(c0_log.float())

    if phys_horizon <= 1:
        r0 = rew_dist.decode(r0_log.float())
        v1, vd1 = encoder.predict_v_ctrl_mean_and_diff(z1, val_dist)
        g_ens = r0 + gamma * c0 * v1
        vd_mean = (gamma * c0 * vd1).mean(dim=0)
        disagree = z1.float().var(dim=0, unbiased=False).mean(dim=-1)
    else:
        z1_in = scale_grad(z1, 0.85)
        a1_ens = encoder.predict_pi_lat_action(z1_in)
        z2, r1_log, c1_log = encoder.step_physics(z1_in, a1_ens)
        z2_in = scale_grad(z2, 0.85)
        a2_ens = encoder.predict_pi_lat_action(z2_in)
        z3, r2_log, c2_log = encoder.step_physics(z2_in, a2_ens)

        z_stack = torch.stack([z1, z2, z3], dim=0)
        v_all, vd_all = encoder.predict_v_ctrl_mean_and_diff(z_stack, val_dist)
        v1, v2, v3 = v_all[0], v_all[1], v_all[2]
        vd1, vd2, vd3 = vd_all[0], vd_all[1], vd_all[2]

        r_all = rew_dist.decode(torch.stack([r0_log, r1_log, r2_log], dim=0).float())
        r0, r1_dec, r2_dec = r_all[0], r_all[1], r_all[2]

        disc1 = gamma * c0
        disc2 = disc1 * (gamma * torch.sigmoid(c1_log.float()))
        disc3 = disc2 * (gamma * torch.sigmoid(c2_log.float()))

        g1 = r0 + disc1 * v1
        g2 = r0 + disc1 * r1_dec + disc2 * v2
        g3 = r0 + disc1 * r1_dec + disc2 * r2_dec + disc3 * v3

        g_ens = 0.35 * g1 + 0.35 * g2 + 0.30 * g3
        vd_mean = (0.35 * disc1 * vd1 + 0.35 * disc2 * vd2 + 0.30 * disc3 * vd3).mean(dim=0)
        # z in sqrt(D)*S^{D-1} => .var(dim=1).mean(dim=-1) already divides by D, yielding (1 - cos theta)/2 in [0, 1].
        disagree = z_stack.float().var(dim=1, unbiased=False).mean(dim=(0, -1))

    inv_s = 1.0 / torch.clamp(norm_scale.float(), min=scale_floor)
    if M == 2:
        q_phys_mean = 0.75 * torch.minimum(g_ens[0], g_ens[1]) + 0.25 * g_ens.mean(dim=0)
        dyn_var = ((g_ens[0] - g_ens[1]) * inv_s).pow(2)
    elif M > 2:
        q_phys_mean = 0.75 * g_ens.min(dim=0).values + 0.25 * g_ens.mean(dim=0)
        dyn_var = 4.0 * g_ens.var(dim=0, unbiased=False) * (inv_s.pow(2))
    else:
        q_phys_mean = g_ens.mean(dim=0)
        dyn_var = torch.zeros_like(q_phys_mean)
    return q_phys_mean, dyn_var + (vd_mean * inv_s).pow(2) + disagree


def train_clean_rl_v12(
    task_id: str,
    seed: int = 0,
    cfg: CleanRLv12Config = CleanRLv12Config(),
    max_steps_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_result: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
    batch_env: Optional[Any] = None,
) -> Dict[str, Any]:
    assert cfg.history_len == 16, f"v12 dilated [1,2,4] stem requires history_len=16, got {cfg.history_len}"
    assert cfg.retrace_horizon >= 4, f"retrace_horizon must be >= 4, got {cfg.retrace_horizon}"
    assert cfg.divisor_mode in ("v12_perc_old", "v11_actor_only", "v11_all_places", "v11_min_perc_3mad"), (
        f"Unknown divisor_mode={cfg.divisor_mode!r}"
    )

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    set_global_seed(seed)

    if task_id in TASK_SPECS:
        spec = TASK_SPECS[task_id]
        budget_steps = int(max_steps_override) if max_steps_override is not None else int(spec.budget_steps)
        eval_interval = int(eval_interval_override) if eval_interval_override is not None else int(spec.eval_interval)
    else:
        assert max_steps_override is not None and eval_interval_override is not None
        budget_steps, eval_interval = int(max_steps_override), int(eval_interval_override)

    eff_warmup = min(int(cfg.warmup_steps), max(320, budget_steps // 3))
    N_envs, W, B = int(cfg.num_envs), int(cfg.history_len), int(cfg.batch_size)
    K_phys, H_ret = int(cfg.phys_horizon), int(cfg.retrace_horizon)
    K_crit = max(1, int(cfg.critic_updates_per_actor))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph = bool(cfg.use_cuda_graph and device.type == "cuda")
    use_fe = device.type == "cuda"
    use_amp = bool(cfg.use_bf16_amp and device.type == "cuda")

    def _amp_ctx():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp)

    if batch_env is not None:
        envs: List[Any] = []
        obs_dim, act_dim = int(batch_env.obs_dim), int(batch_env.act_dim)
    else:
        envs = [suite.make_env(task_id, seed=seed * 10_000 + 1 + i * 997) for i in range(N_envs)]
        obs_dim = int(envs[0].observation_space.shape[0])
        act_dim = int(envs[0].action_space.shape[0])

    # Live, Target (`perc_tau`), and Passive Co-Averaged Evaluation (`tau_eval(t)`) normalizers
    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    delta_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.delta_clip)
    obs_mean_gpu = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
    obs_var_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    delta_sq_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    obs_inv_std_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    delta_inv_rms_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)

    obs_mean_targ = obs_mean_gpu.clone()
    obs_var_targ = obs_var_gpu.clone()
    delta_sq_targ = delta_sq_gpu.clone()
    obs_inv_std_targ = obs_inv_std_gpu.clone()
    delta_inv_rms_targ = delta_inv_rms_gpu.clone()

    obs_mean_eval = obs_mean_gpu.clone()
    obs_var_eval = obs_var_gpu.clone()
    delta_sq_eval = delta_sq_gpu.clone()

    def sync_rms_to_gpu(copy_to_targ_and_eval: bool = False) -> None:
        obs_mean_gpu.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=device))
        obs_var_gpu.copy_(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=device))
        delta_sq_gpu.copy_(torch.as_tensor(delta_rms.sq_mean, dtype=torch.float32, device=device))
        obs_inv_std_gpu.copy_(torch.rsqrt(obs_var_gpu + 1e-8))
        delta_inv_rms_gpu.copy_(torch.rsqrt(delta_sq_gpu + 1e-6))
        if copy_to_targ_and_eval:
            obs_mean_targ.copy_(obs_mean_gpu)
            obs_var_targ.copy_(obs_var_gpu)
            delta_sq_targ.copy_(delta_sq_gpu)
            obs_inv_std_targ.copy_(obs_inv_std_gpu)
            delta_inv_rms_targ.copy_(delta_inv_rms_gpu)
            obs_mean_eval.copy_(obs_mean_gpu)
            obs_var_eval.copy_(obs_var_gpu)
            delta_sq_eval.copy_(delta_sq_gpu)

    def norm_obs(raw_o: torch.Tensor, mean_t: torch.Tensor, inv_t: torch.Tensor) -> torch.Tensor:
        return torch.clamp((raw_o - mean_t) * inv_t, -cfg.obs_clip, cfg.obs_clip)

    def norm_delta(raw_d: torch.Tensor, inv_t: torch.Tensor) -> torch.Tensor:
        return torch.clamp(raw_d * inv_t, -cfg.delta_clip, cfg.delta_clip)

    rew_dist = ExactSymExpCategorical(cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, 0.0, atom_scale=cfg.atom_scale).to(device)
    val_dist = ExactSymExpCategorical(cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, 0.0, atom_scale=cfg.atom_scale).to(device)

    encoder = CausalWorldModel(
        obs_dim=obs_dim,
        act_dim=act_dim,
        use_action_bypass=True,
        phys_horizon=K_phys,
        sys_dim=cfg.sys_dim,
        mh_dim=cfg.mh_dim,
        hist_hidden=cfg.hist_hidden_dim,
        enc_hidden=cfg.enc_hidden_dim,
        dyn_hidden=cfg.dyn_hidden_dim,
        ensemble_size=cfg.ensemble_size,
        num_blocks=cfg.num_blocks,
        num_bins=cfg.num_bins,
        use_dilated_hist=True,
        use_pure_latent_mve=True,
    ).to(device)
    s_dim = encoder.ctrl_dim
    critic = TwinDistributionalCritic(s_dim, act_dim, cfg.ctrl_hidden_dim, cfg.num_blocks, cfg.num_bins).to(device)
    with torch.no_grad():
        g_val_bias = -0.5 * val_dist.symlog_bins.pow(2)
        critic.set_head_bias(g_val_bias)
        encoder.set_v_ctrl_bias(g_val_bias)
        encoder.set_rew_head_bias(-0.5 * rew_dist.symlog_bins.pow(2))

    enc_targ = copy.deepcopy(encoder).to(device).requires_grad_(False)
    enc_eval = copy.deepcopy(encoder).to(device).requires_grad_(False)
    critic_targ = copy.deepcopy(critic).to(device).requires_grad_(False)

    actor = CleanGaussianActor(
        s_dim, encoder.pd_dim, act_dim, cfg.ctrl_hidden_dim, cfg.num_blocks, cfg.log_std_min, cfg.log_std_max
    ).to(device)
    actor_targ = copy.deepcopy(actor).to(device).requires_grad_(False)
    actor_eval = copy.deepcopy(actor).to(device).requires_grad_(False)

    # Pure `cap = 2.0 * init_rn` (`min_cap = 0.0`) SimBaV2 bounded row-norm balls
    crit_bound_caps = build_bounded_row_caps(critic, mult=cfg.row_norm_mult, min_cap=0.0)
    actor_bound_caps = build_bounded_row_caps(actor, mult=cfg.row_norm_mult, min_cap=0.0)
    enc_bound_caps = build_encoder_bounded_caps(encoder, mult=cfg.row_norm_mult, min_cap=0.0)

    log_alpha = nn.Parameter(torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=device))
    targ_ent_per_dim = (
        max(-0.56 - 0.06 * math.log(float(act_dim)), -0.70)
        if cfg.use_v11_target_entropy
        else float(cfg.target_entropy_per_dim)
    )

    stem_params = encoder.stem_parameters()
    stem_ids = {id(p) for p in stem_params}
    head_enc_params = [p for p in encoder.parameters() if id(p) not in stem_ids]
    all_enc_params = stem_params + head_enc_params
    crit_params = list(critic.parameters())
    actor_params = list(actor.parameters())
    frozen_for_actor = list(encoder.parameters()) + crit_params

    # Single unified `CapturableLaPropW` optimizer across WorldModel, Critic, and Actor!
    enc_opt = CapturableLaPropW(
        [
            {"params": stem_params, "lr": cfg.lr * cfg.enc_lr_scale, "weight_decay": cfg.weight_decay},
            {"params": head_enc_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
        ],
        lr=cfg.lr,
        betas=(cfg.opt_beta1, cfg.opt_beta2),
        eps=cfg.opt_eps,
        weight_decay=cfg.weight_decay,
        foreach=use_fe,
    )
    crit_opt = CapturableLaPropW(
        crit_params,
        lr=cfg.lr,
        betas=(cfg.opt_beta1, cfg.opt_beta2),
        eps=cfg.opt_eps,
        weight_decay=cfg.weight_decay,
        foreach=use_fe,
    )
    eff_actor_eps = float(cfg.actor_opt_eps) if float(cfg.actor_opt_eps) > 0.0 else float(cfg.opt_eps)
    actor_opt = CapturableLaPropW(
        actor_params,
        lr=cfg.lr * cfg.actor_lr_scale,
        betas=(cfg.actor_opt_beta1, cfg.opt_beta2),
        eps=eff_actor_eps,
        weight_decay=cfg.weight_decay,
        u_clip=cfg.actor_u_clip,
        foreach=use_fe,
    )
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.lr, capturable=use_graph, foreach=use_fe)

    enc_p_t, enc_tp_t, enc_eval_p_t = tuple(encoder.parameters()), tuple(enc_targ.parameters()), tuple(enc_eval.parameters())
    crit_p_t, crit_tp_t = tuple(critic.parameters()), tuple(critic_targ.parameters())
    actor_p_t, actor_targ_p_t, actor_eval_p_t = (
        tuple(actor.parameters()),
        tuple(actor_targ.parameters()),
        tuple(actor_eval.parameters()),
    )
    eval_all_t = enc_eval_p_t + actor_eval_p_t + (obs_mean_eval, obs_var_eval, delta_sq_eval)
    targ_all_t = enc_tp_t + actor_targ_p_t + (obs_mean_targ, obs_var_targ, delta_sq_targ)

    recent_win_per_env = max(
        H_ret,
        64,
        int(cfg.recent_min_per_env),
        (cfg.recent_window_total_steps + N_envs - 1) // N_envs,
    )
    cap_per_env = (budget_steps // N_envs) + 1024
    buffer = CleanTrajectoryBuffer(
        N_envs,
        cap_per_env,
        obs_dim,
        act_dim,
        cfg.gamma,
        recent_win_per_env,
        device,
        history_len=W,
        use_gpu_window_cache=cfg.use_gpu_window_cache,
        window_cache_max_steps=cfg.window_cache_max_steps,
    )

    B_rec = int(round(B * cfg.recent_batch_frac))
    B_old = B - B_rec
    B_seq = max(1, int(cfg.seq_batch_chunks))
    starts_per_chunk = max(1, (B_rec + B_seq - 1) // B_seq)
    W_tile = min(max(1, int(cfg.seq_tile_width)), max(1, H_ret // 2))
    use_exact_tiling = (W_tile % starts_per_chunk == 0) and (starts_per_chunk <= W_tile)
    tile_stride = (W_tile // starts_per_chunk) if use_exact_tiling else 1
    k_fixed_base = torch.arange(0, W_tile, max(1, tile_stride), dtype=torch.long, device=device)[:starts_per_chunk]
    row_idx_seq = torch.arange(B_seq, device=device)[:, None].expand(B_seq, starts_per_chunk)
    offs_h_ret = torch.arange(0, H_ret, dtype=torch.long, device=device)
    last_col_idx = torch.full((B_seq, 1), H_ret - 1, dtype=torch.long, device=device)
    ones_b_old = torch.ones((B_old,), dtype=torch.float32, device=device)
    is_rec_batch_mask = torch.arange(B, device=device) >= B_old

    n_sort_old = B_old if B_old >= 20 else B
    idx05_old = max(0, int(0.05 * (n_sort_old - 1)))
    idx95_old = min(n_sort_old - 1, int(0.95 * (n_sort_old - 1)))
    idx05_all, idx95_all = max(0, int(0.05 * (B - 1))), min(B - 1, int(0.95 * (B - 1)))
    mid_all = B // 2
    mid_rec = max(0, B_rec // 2)
    NORMAL_MAD_TO_STD_V12 = 1.4826022
    scale_floor_sq = float(cfg.scale_floor) ** 2
    scale_floor_t = torch.tensor(float(cfg.scale_floor), dtype=torch.float32, device=device)
    perc_scale_ema = torch.zeros((), dtype=torch.float32, device=device)
    init_v11_sc = 1.0 if cfg.divisor_mode in ("v11_actor_only", "v11_all_places", "v11_min_perc_3mad") else 0.0
    perc_all_ema = torch.tensor(init_v11_sc, dtype=torch.float32, device=device)
    mad_2std_ema = torch.tensor(init_v11_sc, dtype=torch.float32, device=device)
    mad_res_std_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    q_buf_det_rec_ema = torch.zeros((), dtype=torch.float32, device=device)
    td_var_ema = torch.zeros((), dtype=torch.float32, device=device)
    sigma_td_ema = torch.tensor(float(cfg.scale_floor), dtype=torch.float32, device=device)
    td_var_2s_ema = torch.zeros((), dtype=torch.float32, device=device)
    sigma_td_2s_ema = torch.tensor(float(cfg.scale_floor), dtype=torch.float32, device=device)
    ema_decay_gpu = torch.zeros((), dtype=torch.float32, device=device)
    eval_step_gpu = torch.zeros((), dtype=torch.float32, device=device)
    tau_eval_gpu = torch.ones((), dtype=torch.float32, device=device)
    tau_eval_list: List[torch.Tensor] = [tau_eval_gpu] * len(eval_all_t)

    def _v11_scale_val() -> torch.Tensor:
        s_raw = torch.minimum(perc_all_ema, 3.0 * mad_2std_ema)
        return torch.sqrt(s_raw.pow(2) + scale_floor_sq)

    def _v12_scale_val() -> torch.Tensor:
        return torch.sqrt(torch.maximum(perc_scale_ema.pow(2), 4.0 * td_var_ema) + scale_floor_sq)

    def _cur_aux_scale() -> torch.Tensor:
        if cfg.divisor_mode in ("v11_all_places", "v11_min_perc_3mad"):
            return _v11_scale_val()
        return _v12_scale_val()

    def _cur_actor_denom() -> torch.Tensor:
        if cfg.divisor_mode in ("v11_actor_only", "v11_all_places", "v11_min_perc_3mad"):
            return _v11_scale_val()
        return _v12_scale_val()

    seq_tile_q_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
    seq_tile_q_max_gpu = torch.zeros((), dtype=torch.long, device=device)
    seq_ptr_ge_tile_gpu = torch.zeros((), dtype=torch.bool, device=device)

    sw_phys_vec = torch.tensor([0.9 ** k for k in range(K_phys)], dtype=torch.float32, device=device)
    step_norm_val = float(sum(0.9 ** k for k in range(K_phys)))

    diag_buf = torch.zeros((24,), dtype=torch.float32, device=device)
    eff_h_sum_gpu = torch.zeros((), dtype=torch.float32, device=device)
    eff_h_cnt_gpu = torch.zeros((), dtype=torch.float32, device=device)
    alpha_floor_sum_gpu = torch.zeros((), dtype=torch.float32, device=device)
    alpha_floor_cnt_gpu = torch.zeros((), dtype=torch.float32, device=device)
    alpha_ceil_sum_gpu = torch.zeros((), dtype=torch.float32, device=device)
    alpha_ceil_cnt_gpu = torch.zeros((), dtype=torch.float32, device=device)

    td_lambda_fn = compute_td_lambda_targets
    mve_fn = eval_pure_latent_mve_v12
    if cfg.use_torch_compile and device.type == "cuda":
        try:
            td_lambda_fn = torch.compile(compute_td_lambda_targets, mode="default", dynamic=False)
            mve_fn = torch.compile(eval_pure_latent_mve_v12, mode="default", dynamic=False)
        except Exception:
            td_lambda_fn = compute_td_lambda_targets
            mve_fn = eval_pure_latent_mve_v12

    total_updates = 0
    nan_count = 0

    def sync_tile_scalars() -> None:
        rec_lo = max(0, buffer.ptr - buffer.recent_window_per_env)
        n_tiles = max(1, (buffer.ptr - rec_lo) // W_tile)
        seq_tile_q_f64_gpu.fill_(float(n_tiles))
        seq_tile_q_max_gpu.fill_(n_tiles - 1)
        seq_ptr_ge_tile_gpu.fill_(bool(buffer.ptr >= W_tile and use_exact_tiling))

    def encode_targ_cur_and_hist(
        raw_o_cur: torch.Tensor, raw_d_wm1: torch.Tensor, act_wm1: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        no_cur = norm_obs(raw_o_cur, obs_mean_targ, obs_inv_std_targ)
        nd = norm_delta(raw_d_wm1, delta_inv_rms_targ)
        with _amp_ctx():
            s_t, z_t = enc_targ.encode_cur_and_hist(no_cur, nd, act_wm1)
        return s_t.float(), z_t.float()

    def _eval_v_targ(s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Antithetic `{+e, -e}` target value evaluation on `actor_targ` & `critic_targ`."""
        with _amp_ctx():
            mu_r, lstd_r = actor_targ(s)
        mu, lstd = mu_r.float(), lstd_r.float()
        std_s = float(cfg.v_targ_smooth_scale) * lstd.exp()
        e1 = torch.randn_like(mu)
        a_cat = torch.cat([torch.tanh(mu + std_s * e1), torch.tanh(mu - std_s * e1)], dim=0)
        with _amp_ctx():
            l1, l2 = critic_targ.forward_logits(s.repeat(2, 1), a_cat)
        atoms = val_dist.atom_values
        q1 = torch.sum(F.softmax(l1.float(), dim=-1) * atoms, dim=-1)
        q2 = torch.sum(F.softmax(l2.float(), dim=-1) * atoms, dim=-1)
        q_min = torch.minimum(q1, q2).view(2, -1).mean(dim=0)
        q_ep = (q1 - q2).abs().view(2, -1).mean(dim=0)
        return q_min, mu, lstd, q_ep

    def _critic_step_from_targets(s_0_c: torch.Tensor, a_0_c: torch.Tensor, G_c: torch.Tensor, record_gn: bool = False):
        idx_c, whi_c = sparse_symexp_targets(G_c, val_dist)
        with _amp_ctx():
            l_stk = critic.forward_logits_stacked(s_0_c, a_0_c)
        l_stk_f = l_stk.float()
        c_loss = sparse_symexp_ce(l_stk_f, idx_c, whi_c).mean(dim=-1).sum()
        crit_opt.zero_grad(set_to_none=False)
        c_loss.backward()
        tot_gn = nn.utils.clip_grad_norm_(crit_params, cfg.max_grad_norm, foreach=use_fe)
        c_gn = tot_gn.detach().float() if record_gn else torch.zeros((), dtype=torch.float32, device=device)
        crit_opt.step()
        apply_bounded_row_norm(crit_bound_caps)
        with torch.no_grad():
            torch._foreach_lerp_(crit_tp_t, crit_p_t, cfg.critic_tau)
        return c_loss, l_stk_f[0], l_stk_f[1], c_gn

    def _build_td1_batch():
        env_idx = torch.clamp(
            (torch.rand((B,), dtype=torch.float64, device=device) * float(N_envs)).long(), 0, N_envs - 1
        )
        t_uni = torch.minimum(
            (torch.rand((B_old,), dtype=torch.float64, device=device) * buffer.ptr_f64_gpu).long(),
            buffer.max_ptr_gpu,
        )
        t_rec = torch.minimum(
            (buffer.rec_lo_f64_gpu + torch.rand((B_rec,), dtype=torch.float64, device=device) * buffer.rec_span_f64_gpu).long(),
            buffer.max_ptr_gpu,
        )
        t_idx = torch.cat([t_uni, t_rec], dim=0)
        bo_cur, bd_wm1, ba_wm1 = buffer.extract_after_cur_and_hist(env_idx, t_idx, W)
        s_boot, _ = encode_targ_cur_and_hist(bo_cur, bd_wm1, ba_wm1)
        v_next, _, _, _ = _eval_v_targ(s_boot)
        G_c = buffer.rew[env_idx, t_idx] + cfg.gamma * (1.0 - buffer.term[env_idx, t_idx]) * v_next
        return env_idx, t_idx, G_c, torch.ones((), dtype=torch.float32, device=device)

    def run_single_update_body() -> None:
        hop_cv_abs_t = torch.zeros((), dtype=torch.float32, device=device)
        if not cfg.use_multistep_td:
            for _ in range(K_crit - 1):
                with torch.no_grad():
                    ec, tc, Gc, hc = _build_td1_batch()
                    eff_h_sum_gpu.add_(hc)
                    eff_h_cnt_gpu.add_(1.0)
                    oc_cur, dc_wm1, ac_wm1 = buffer.extract_cur_and_hist(ec, tc, W)
                    sc_0, _ = encode_targ_cur_and_hist(oc_cur, dc_wm1, ac_wm1)
                    ac_0 = buffer.act[ec, tc]
                _critic_step_from_targets(sc_0, ac_0, Gc, record_gn=False)
            with torch.no_grad():
                env_idx, t_idx, G_tgt, eff_h = _build_td1_batch()
                o0_cur_tg, d0_wm1_tg, a0_wm1_tg = buffer.extract_cur_and_hist(env_idx, t_idx, W)
                s_0_ctrl, z_0_targ = encode_targ_cur_and_hist(o0_cur_tg, d0_wm1_tg, a0_wm1_tg)
                v_pi_0, mu_targ_0, lstd_targ_0, v_ep_0 = _eval_v_targ(s_0_ctrl)
        else:
            # Disjoint 32-step recent tiling + 64-step constant-lambda TD(lambda) across all K_crit=4 steps
            with torch.no_grad():
                N_old_tot = K_crit * B_old
                env_old_all = torch.clamp(
                    (torch.rand((N_old_tot,), dtype=torch.float64, device=device) * float(N_envs)).long(), 0, N_envs - 1
                )
                t_old_all = torch.minimum(
                    (torch.rand((N_old_tot,), dtype=torch.float64, device=device) * buffer.ptr_f64_gpu).long(),
                    buffer.max_ptr_gpu,
                )
                env_seq = torch.clamp(
                    (torch.rand((B_seq,), dtype=torch.float64, device=device) * float(N_envs)).long(), 0, N_envs - 1
                )
                r_phase = torch.clamp(
                    (torch.rand((B_seq,), device=device) * float(max(1, tile_stride))).long(), 0, max(0, tile_stride - 1)
                )
                q_tile = torch.minimum(
                    (torch.rand((B_seq,), dtype=torch.float64, device=device) * seq_tile_q_f64_gpu).long(),
                    seq_tile_q_max_gpu,
                )
                ts_tiled = torch.clamp((buffer.max_ptr_gpu - (W_tile - 1)) - W_tile * q_tile, min=0)
                t_start = torch.where(seq_ptr_ge_tile_gpu, ts_tiled, torch.zeros_like(ts_tiled))

                t_raw = t_start[:, None] + offs_h_ret[None, :]
                t_grid = torch.minimum(t_raw, buffer.max_ptr_gpu)
                at_frontier = t_raw >= buffer.max_ptr_gpu
                e_grid = env_seq[:, None].expand(B_seq, H_ret)

                ef, tf = e_grid.reshape(-1), t_grid.reshape(-1)
                o_seq_cur, d_seq_wm1, a_seq_wm1 = buffer.extract_cur_and_hist(ef, tf, W)
                s_f, z_f = encode_targ_cur_and_hist(o_seq_cur, d_seq_wm1, a_seq_wm1)
                s_seq_g = s_f.view(B_seq, H_ret, s_dim)
                z_seq_g = z_f.view(B_seq, H_ret, encoder.latent_dim)

                rew_g = buffer.rew[e_grid, t_grid]
                term_g = buffer.term[e_grid, t_grid]
                done_g = buffer.done[e_grid, t_grid]
                warm_g = buffer.is_warmup[e_grid, t_grid]
                probe_g = buffer.is_macro_probe[e_grid, t_grid]

                need_mid = done_g[:, :-1] & (term_g[:, :-1] < 0.5) & (~at_frontier[:, :-1])
                mid_vals, mid_cols = torch.topk(need_mid.float(), k=2, dim=1)
                frontier_col = torch.clamp(buffer.max_ptr_gpu - t_start, 0, H_ret - 1)[:, None]
                has_mid_frontier = ((buffer.max_ptr_gpu - t_start) < (H_ret - 1)).float()[:, None]
                after_cols = torch.cat([last_col_idx, mid_cols, frontier_col], dim=1)
                after_t = t_grid.gather(1, after_cols).reshape(-1)
                after_e = env_seq[:, None].expand(B_seq, 4).reshape(-1)

                cat_after_e = torch.cat([env_old_all, after_e], dim=0)
                cat_after_t = torch.cat([t_old_all, after_t], dim=0)
                ao_cur, ad_wm1, aa_wm1 = buffer.extract_after_cur_and_hist(cat_after_e, cat_after_t, W)
                oo_cur_all, od_wm1_all, oa_wm1_all = buffer.extract_cur_and_hist(env_old_all, t_old_all, W)
                N_after_tot = cat_after_e.shape[0]
                s_comb_ao, z_comb_ao = encode_targ_cur_and_hist(
                    torch.cat([ao_cur, oo_cur_all], dim=0),
                    torch.cat([ad_wm1, od_wm1_all], dim=0),
                    torch.cat([aa_wm1, oa_wm1_all], dim=0),
                )
                s_after_all = s_comb_ao[:N_after_tot]
                s_old_all = s_comb_ao[N_after_tot:]
                z_old_all = z_comb_ao[N_after_tot:]
                s_old_last = s_old_all[(K_crit - 1) * B_old :]

                N_seq_flat = B_seq * H_ret
                v_all_f, mu_all_f, lstd_all_f, v_ep_all_f = _eval_v_targ(
                    torch.cat([s_f, s_after_all, s_old_last], dim=0)
                )
                v_targ_g = v_all_f[:N_seq_flat].view(B_seq, H_ret)
                v_next_old_all = v_all_f[N_seq_flat : N_seq_flat + N_old_tot]
                v_na = v_all_f[N_seq_flat + N_old_tot : N_seq_flat + N_after_tot].view(B_seq, 4)
                v_old_last = v_all_f[N_seq_flat + N_after_tot :]
                mu_old_last = mu_all_f[N_seq_flat + N_after_tot :]
                lstd_old_last = lstd_all_f[N_seq_flat + N_after_tot :]
                v_ep_old_last = v_ep_all_f[N_seq_flat + N_after_tot :]
                v_ep_targ_g = v_ep_all_f[:N_seq_flat].view(B_seq, H_ret)
                v_ep_na = v_ep_all_f[N_seq_flat + N_old_tot : N_seq_flat + N_after_tot].view(B_seq, 4)
                mu_f = mu_all_f[:N_seq_flat]
                lstd_f = lstd_all_f[:N_seq_flat]
                a_det_f = torch.tanh(mu_f)
                a_buf_f = buffer.act[ef, tf]
                mu_seq_g = mu_f.view(B_seq, H_ret, act_dim)
                lstd_seq_g = lstd_f.view(B_seq, H_ret, act_dim)

                G_old_all = (
                    buffer.rew[env_old_all, t_old_all]
                    + cfg.gamma * (1.0 - buffer.term[env_old_all, t_old_all]) * v_next_old_all
                )

                v_next_g = torch.zeros((B_seq, H_ret), dtype=torch.float32, device=device)
                v_next_g[:, :-1] = v_targ_g[:, 1:]
                v_next_g[:, H_ret - 1] = v_na[:, 0]
                v_ep_next_g = torch.zeros((B_seq, H_ret), dtype=torch.float32, device=device)
                v_ep_next_g[:, :-1] = v_ep_targ_g[:, 1:]
                v_ep_next_g[:, H_ret - 1] = v_ep_na[:, 0]
                for slot in range(2):
                    col_s = mid_cols[:, slot : slot + 1]
                    val_s = v_na[:, slot + 1 : slot + 2]
                    cur_s = v_next_g.gather(1, col_s)
                    v_next_g.scatter_(1, col_s, torch.where(mid_vals[:, slot : slot + 1] > 0.5, val_s, cur_s))
                    ep_val_s = v_ep_na[:, slot + 1 : slot + 2]
                    ep_cur_s = v_ep_next_g.gather(1, col_s)
                    v_ep_next_g.scatter_(1, col_s, torch.where(mid_vals[:, slot : slot + 1] > 0.5, ep_val_s, ep_cur_s))
                v_next_g = torch.where(at_frontier & (has_mid_frontier > 0.5), v_na[:, 3:4].expand_as(v_next_g), v_next_g)
                v_ep_next_g = torch.where(
                    at_frontier & (has_mid_frontier > 0.5), v_ep_na[:, 3:4].expand_as(v_ep_next_g), v_ep_next_g
                )
                done_scan = done_g | at_frontier

                use_cv = bool(cfg.use_v11_td_lambda or cfg.use_hop_cv_only)
                use_tc11 = bool(cfg.use_v11_td_lambda or cfg.use_v11_trace_cut_only)
                use_ada_lam = bool(cfg.use_v11_td_lambda)
                s_td_base = _cur_aux_scale()
                if use_cv:
                    with _amp_ctx():
                        ql_stk = critic_targ.forward_logits_stacked(s_f, a_buf_f)
                    qp_stk = F.softmax(ql_stk.float(), dim=-1)
                    q_stk = torch.sum(qp_stk * val_dist.atom_values, dim=-1)
                    q_mean_g = (0.5 * (q_stk[0] + q_stk[1])).view(B_seq, H_ret)
                    q_ep_g = (q_stk[0] - q_stk[1]).abs().view(B_seq, H_ret)
                    v_mean_g = v_targ_g + 0.5 * v_ep_targ_g
                    excess_q_ep = 0.5 * F.relu(q_ep_g - v_ep_targ_g)
                    w_cv_g = s_td_base.pow(2) / (s_td_base.pow(2) + 4.0 * excess_q_ep.pow(2))
                    delta_cv_g: Optional[torch.Tensor] = w_cv_g * (v_mean_g - q_mean_g)
                    hop_cv_abs_t = delta_cv_g.abs().mean()
                else:
                    delta_cv_g = None
                if use_tc11:
                    std_f = torch.clamp(lstd_f.exp(), min=max(cfg.min_expl_std, 0.20), max=0.85)
                    rms_dev = torch.sqrt(((a_buf_f - a_det_f) / std_f).pow(2).mean(dim=-1) + 1e-8).view(B_seq, H_ret)
                    dev_eff = F.relu(rms_dev - 0.85)
                    tc_kappa = 0.60
                else:
                    std_f = torch.clamp(lstd_f.exp(), min=cfg.min_expl_std)
                    rms_dev = torch.sqrt(((a_buf_f - a_det_f) / std_f).pow(2).mean(dim=-1) + 1e-8).view(B_seq, H_ret)
                    dev_eff = F.relu(rms_dev - float(cfg.trace_excess_thr))
                    tc_kappa = float(cfg.trace_kappa)
                if use_ada_lam:
                    u_ep = v_ep_targ_g / s_td_base
                    lam_ceil: Any = 0.90 + (0.965 - 0.90) * (u_ep / (u_ep + 0.15))
                else:
                    lam_ceil = float(cfg.td_lambda)
                c_trace = torch.where(warm_g | probe_g, 0.0, lam_ceil * torch.exp(-tc_kappa * dev_eff))
                intra_p = probe_g[:, :-1] & probe_g[:, 1:] & (~warm_g[:, :-1]) & (~warm_g[:, 1:])
                if cfg.use_v11_td_lambda:
                    p_margin = torch.minimum(0.05 * s_td_base, 2.0 * torch.maximum(mad_res_std_ema, scale_floor_t))
                    eta_p = v_ep_next_g + p_margin
                    p_lam = 0.88
                else:
                    eta_p = v_ep_next_g + 0.5 * sigma_td_ema
                    p_lam = float(cfg.td_lambda)
                if delta_cv_g is not None:
                    G_seq, eff_h_seq = td_lambda_fn(
                        rew_g, term_g, done_scan, v_next_g, c_trace, cfg.gamma, intra_p, eta_p, p_lam, delta_cv_g
                    )
                else:
                    G_seq, eff_h_seq = td_lambda_fn(
                        rew_g, term_g, done_scan, v_next_g, c_trace, cfg.gamma, intra_p, eta_p, p_lam
                    )

            def _slice_critic_step(c_idx: int):
                if tile_stride == 4:
                    shift_c = 2 * (c_idx % 2) + ((c_idx // 2) % 2)
                else:
                    shift_c = c_idx % max(1, tile_stride)
                phase_c = torch.remainder(r_phase + shift_c, max(1, tile_stride))[:, None]
                if starts_per_chunk == 1:
                    k_pick = torch.zeros((B_seq, 1), dtype=torch.long, device=device)
                elif use_exact_tiling:
                    k_tiled = phase_c + k_fixed_base[None, :]
                    avail_span = torch.clamp(buffer.max_ptr_gpu - t_start + 1, min=1, max=min(W_tile, H_ret)).float()[:, None]
                    k_fb = torch.clamp((torch.rand((B_seq, starts_per_chunk), device=device) * avail_span).long(), 0, min(W_tile - 1, H_ret - 1))
                    k_pick = torch.where(seq_ptr_ge_tile_gpu, k_tiled, k_fb)
                else:
                    avail_span = torch.clamp(buffer.max_ptr_gpu - t_start + 1, min=1, max=min(W_tile, H_ret)).float()[:, None]
                    k_pick = torch.clamp((torch.rand((B_seq, starts_per_chunk), device=device) * avail_span).long(), 0, min(W_tile - 1, H_ret - 1))

                lo_o, hi_o = c_idx * B_old, (c_idx + 1) * B_old
                e_o, t_o, G_o = env_old_all[lo_o:hi_o], t_old_all[lo_o:hi_o], G_old_all[lo_o:hi_o]
                s_o, z_o = s_old_all[lo_o:hi_o], z_old_all[lo_o:hi_o]

                e_r = env_seq[:, None].expand(B_seq, starts_per_chunk).reshape(-1)[:B_rec]
                t_r = t_grid[row_idx_seq, k_pick].reshape(-1)[:B_rec]
                G_r = G_seq[row_idx_seq, k_pick].reshape(-1)[:B_rec]
                h_r = eff_h_seq[row_idx_seq, k_pick].reshape(-1)[:B_rec]
                s_r = s_seq_g[row_idx_seq, k_pick].reshape(-1, s_dim)[:B_rec]
                z_r = z_seq_g[row_idx_seq, k_pick].reshape(-1, encoder.latent_dim)[:B_rec]
                return (
                    torch.cat([e_o, e_r], dim=0),
                    torch.cat([t_o, t_r], dim=0),
                    torch.cat([G_o, G_r], dim=0),
                    torch.cat([ones_b_old, h_r], dim=0).mean(),
                    torch.cat([s_o, s_r], dim=0),
                    torch.cat([z_o, z_r], dim=0),
                    k_pick,
                )

            for c_step in range(K_crit - 1):
                with torch.no_grad():
                    ec_i, tc_i, Gc_i, hc_i, sc_i, _, _ = _slice_critic_step(c_step)
                    eff_h_sum_gpu.add_(hc_i)
                    eff_h_cnt_gpu.add_(1.0)
                    ac_i = buffer.act[ec_i, tc_i]
                _critic_step_from_targets(sc_i, ac_i, Gc_i, record_gn=False)

            with torch.no_grad():
                env_idx, t_idx, G_tgt, eff_h, s_0_ctrl, z_0_targ, k_pick_last = _slice_critic_step(K_crit - 1)
                v_rec_last = v_targ_g[row_idx_seq, k_pick_last].reshape(-1)[:B_rec]
                v_ep_rec_last = v_ep_targ_g[row_idx_seq, k_pick_last].reshape(-1)[:B_rec]
                mu_rec_last = mu_seq_g[row_idx_seq, k_pick_last].reshape(-1, act_dim)[:B_rec]
                lstd_rec_last = lstd_seq_g[row_idx_seq, k_pick_last].reshape(-1, act_dim)[:B_rec]
                v_pi_0 = torch.cat([v_old_last, v_rec_last], dim=0)
                v_ep_0 = torch.cat([v_ep_old_last, v_ep_rec_last], dim=0)
                mu_targ_0 = torch.cat([mu_old_last, mu_rec_last], dim=0)
                lstd_targ_0 = torch.cat([lstd_old_last, lstd_rec_last], dim=0)

        with torch.no_grad():
            wm = buffer.extract_world_model_fast(env_idx, t_idx, W, K_phys)
            o_0_raw, o_fut_raw = wm["o_0"], wm["o_fut"]
            seq_raw_d, seq_act = wm["seq_raw_d"], wm["seq_act"]
            valid_phys, fut_rew, fut_term = wm["valid_phys"], wm["fut_rew"], wm["fut_term"]

            o_0_on = norm_obs(o_0_raw, obs_mean_gpu, obs_inv_std_gpu)
            norm_seq_d_on = norm_delta(seq_raw_d, delta_inv_rms_gpu)
            d_0_on = norm_seq_d_on[:, W - 2]
            a_prev1_0, a_prev2_0, a_0 = seq_act[:, W - 2], seq_act[:, W - 3], seq_act[:, W - 1]
            u_0_on = encoder.build_u(o_0_on, d_0_on, a_prev1_0, a_prev2_0)

            o_fut_tg = norm_obs(o_fut_raw, obs_mean_targ, obs_inv_std_targ)
            norm_seq_d_tg = norm_delta(seq_raw_d, delta_inv_rms_targ)
            d_fut_tg = norm_seq_d_tg[:, W - 1 : W - 1 + K_phys]
            kin_fut_tgt_src = torch.cat([o_fut_tg, d_fut_tg], dim=-1)
            u_fut_tg = encoder.build_u(
                o_fut_tg, d_fut_tg, seq_act[:, W - 1 : W - 1 + K_phys], seq_act[:, W - 2 : W - 2 + K_phys]
            )
            with _amp_ctx():
                h_hist_seq_targ = enc_targ.encode_history_seq(norm_seq_d_tg, seq_act)
                z_fut_targ_r, _, _ = enc_targ.encode_z_from_u_and_hist(u_fut_tg, h_hist_seq_targ[:, 1:])
            z_fut_targ = z_fut_targ_r.float()

            a_det_targ_0 = torch.tanh(mu_targ_0)
            v_idx_0, v_whi_0 = sparse_symexp_targets(v_pi_0, val_dist)
            r_idx_fut, r_whi_fut = sparse_symexp_targets(fut_rew, rew_dist)

        # 1. Final Critic update + cliff-proof one-sided TD residual RMS `sigma_td`
        crit_loss, l1_m, l2_m, c_gn_t = _critic_step_from_targets(s_0_ctrl, a_0, G_tgt, record_gn=True)
        with torch.no_grad():
            q1_on_pre = val_dist.decode(l1_m.detach())
            q2_on_pre = val_dist.decode(l2_m.detach())
            q_on_mean_pre = 0.5 * (q1_on_pre + q2_on_pre)
            q_on_actor_pre = 0.75 * torch.minimum(q1_on_pre, q2_on_pre) + 0.25 * q_on_mean_pre
            q_pred_mean = q_on_mean_pre.mean()

            r_td_rec = (G_tgt[B_old:] - q_on_mean_pre[B_old:]).detach() if B_rec > 0 else (G_tgt - q_on_mean_pre).detach()
            r_med_idx = mid_rec if B_rec > 0 else mid_all
            r_med = torch.sort(r_td_rec).values[r_med_idx]
            b_res_mad = torch.clamp(
                NORMAL_MAD_TO_STD_V12 * torch.sort((r_td_rec - r_med).abs()).values[r_med_idx],
                min=0.0,
            )
            mad_res_std_ema.mul_(ema_decay_gpu).add_((1.0 - ema_decay_gpu) * b_res_mad)
            r_2s_bound = 3.0 * sigma_td_2s_ema
            r_td_2s_sq = torch.where(
                ema_decay_gpu > 0.5,
                torch.clamp(r_td_rec - r_med, -r_2s_bound, r_2s_bound).pow(2).mean(),
                b_res_mad.pow(2),
            )
            td_var_2s_ema.mul_(ema_decay_gpu).add_((1.0 - ema_decay_gpu) * r_td_2s_sq)
            sigma_td_2s_ema.copy_(torch.sqrt(td_var_2s_ema + scale_floor_sq))

            if cfg.use_twosided_sigma_td:
                td_var_ema.copy_(td_var_2s_ema)
                sigma_td_ema.copy_(sigma_td_2s_ema)
            else:
                r_td_floor = torch.where(
                    ema_decay_gpu > 0.5,
                    -3.0 * sigma_td_ema,
                    torch.full_like(sigma_td_ema, -1e9),
                )
                r_td_clipped = torch.maximum(r_td_rec, r_td_floor)
                td_var_ema.mul_(ema_decay_gpu).add_((1.0 - ema_decay_gpu) * r_td_clipped.pow(2).mean())
                sigma_td_ema.copy_(torch.sqrt(td_var_ema + scale_floor_sq))

        # 2. World Model update (target-normalized future-only `kin_decoder` + pure-latent `v_ctrl` & `pi_lat`)
        with _amp_ctx():
            h_hist_seq_on = encoder.encode_history_seq(norm_seq_d_on[:, : W - 1], seq_act[:, : W - 1])
            z_0_on, _, _ = encoder.encode_z_from_u_and_hist(u_0_on, h_hist_seq_on[:, 0])

            M = encoder.ensemble_size
            z_curr = z_0_on.unsqueeze(0).expand(M, -1, -1)
            z_pred_list: List[torch.Tensor] = []
            r_log_list: List[torch.Tensor] = []
            c_log_list: List[torch.Tensor] = []
            for k in range(K_phys):
                ak_ens = seq_act[:, (W - 1) + k].unsqueeze(0).expand(M, -1, -1)
                z_next, r_logits, c_logits = encoder.step_physics(z_curr, ak_ens)
                z_pred_list.append(z_next)
                r_log_list.append(r_logits)
                c_log_list.append(c_logits)
                z_curr = z_next

            z_pred_stack = torch.stack(z_pred_list, dim=0)
            r_log_stack = torch.stack(r_log_list, dim=1)
            c_log_stack = torch.stack(c_log_list, dim=0)

            if K_phys > 1:
                alive_all = torch.cat(
                    [torch.ones((B, 1), dtype=torch.float32, device=device), torch.cumprod(1.0 - fut_term[:, :-1], dim=1)],
                    dim=1,
                )
            else:
                alive_all = torch.ones((B, 1), dtype=torch.float32, device=device)
            mask_all = (valid_phys * alive_all).transpose(0, 1)
            msum_all = mask_all.sum(dim=1) + 1e-6
            nt_all = mask_all * (1.0 - fut_term.transpose(0, 1))
            ntsum_all = nt_all.sum(dim=1) + 1e-6

            ce_r_all = sparse_symexp_ce(r_log_stack, r_idx_fut.transpose(0, 1), r_whi_fut.transpose(0, 1))
            rew_loss = (sw_phys_vec * ((ce_r_all * mask_all.unsqueeze(0)).sum(dim=(0, 2)) / (M * msum_all))).sum()

            bce_all = F.binary_cross_entropy_with_logits(
                c_log_stack.float(), (1.0 - fut_term.transpose(0, 1)).unsqueeze(1).expand(K_phys, M, B), reduction="none"
            )
            cont_loss = (sw_phys_vec * ((bce_all * mask_all.unsqueeze(1)).sum(dim=(1, 2)) / (M * msum_all))).sum()

            sq_lat_all = (z_pred_stack.float() - z_fut_targ.transpose(0, 1).unsqueeze(1)).pow(2).mean(dim=-1)
            lat_loss = (sw_phys_vec * ((sq_lat_all * nt_all.unsqueeze(1)).sum(dim=(1, 2)) / (M * ntsum_all))).sum()

            kin_pred_stack = encoder.kin_decoder(z_pred_stack).float()
            kin_fut_tgt_k = kin_fut_tgt_src.transpose(0, 1).unsqueeze(1).expand(K_phys, M, B, -1)
            kin_err_all = F.smooth_l1_loss(kin_pred_stack, kin_fut_tgt_k, reduction="none").mean(dim=-1)
            kin_loss = (sw_phys_vec * ((kin_err_all * nt_all.unsqueeze(1)).sum(dim=(1, 2)) / (M * ntsum_all))).sum()

            assert encoder.v_ctrl_batched is not None
            vcl_stk_f = encoder.v_ctrl_batched.forward_logits_stacked(z_0_targ).float()
            ce_v_ctrl = sparse_symexp_ce(vcl_stk_f, v_idx_0, v_whi_0).mean(dim=-1).sum()
            vcl1_det, vcl2_det = vcl_stk_f[0].detach(), vcl_stk_f[1].detach()
            pi_lat_loss = F.mse_loss(encoder.predict_pi_lat_action(z_0_targ).float(), a_det_targ_0)

        enc_total_loss = (
            1.8 * (kin_loss / step_norm_val)
            + 1.5 * (lat_loss / step_norm_val)
            + 1.0 * (rew_loss / step_norm_val)
            + 0.5 * (cont_loss / step_norm_val)
            + 0.5 * ce_v_ctrl
            + 1.0 * pi_lat_loss
        )
        enc_opt.zero_grad(set_to_none=False)
        enc_total_loss.backward()
        e_gn_t = nn.utils.clip_grad_norm_(all_enc_params, cfg.max_grad_norm, foreach=use_fe).detach().float()
        enc_opt.step()
        apply_bounded_row_norm(enc_bound_caps)
        with torch.no_grad():
            torch._foreach_lerp_(enc_tp_t, enc_p_t, cfg.perc_tau)
            obs_mean_targ.lerp_(obs_mean_gpu, cfg.perc_tau)
            obs_var_targ.lerp_(obs_var_gpu, cfg.perc_tau)
            delta_sq_targ.lerp_(delta_sq_gpu, cfg.perc_tau)
            obs_inv_std_targ.copy_(torch.rsqrt(obs_var_targ + 1e-8))
            delta_inv_rms_targ.copy_(torch.rsqrt(delta_sq_targ + 1e-6))

        # 3. Actor update + single `(is_clean_0 | is_probe_0)` saddle pull + fast `actor_targ` + passive `eval` cascade
        for p in frozen_for_actor:
            p.requires_grad_(False)

        s_base_mve = _cur_aux_scale()
        with _amp_ctx():
            pi_stoch, pi_det, mean_lp, lstd, mu_pi = actor.sample_with_centerline(s_0_ctrl)
            s_2b = torch.cat([s_0_ctrl, s_0_ctrl], dim=0)
            a_2b = torch.cat([pi_stoch, pi_det], dim=0)
            ev_act_q = eval_critic_v12(critic, s_2b, a_2b, val_dist, s_base_mve, cfg.scale_floor)
            q_dir_stoch, q_dir_det_act = ev_act_q["q_actor"].chunk(2, dim=0)

            if cfg.use_mve:
                q_phys_st, var_phys_st = mve_fn(
                    encoder, val_dist, rew_dist, z_0_targ, pi_stoch, s_base_mve, cfg.gamma, cfg.scale_floor, K_phys
                )
                with torch.no_grad():
                    sig_q_st = ev_act_q["ens_var"][:B].detach() + 2e-4
                    sig_p_st = var_phys_st.detach() + 2e-4
                    lam_st = torch.clamp(sig_q_st / (sig_q_st + sig_p_st), max=cfg.mve_lam_max)
                    lam_mean_t = lam_st.mean()
                j_stoch = (1.0 - lam_st) * q_dir_stoch + lam_st * q_phys_st
            else:
                j_stoch = q_dir_stoch
                lam_mean_t = torch.zeros((), dtype=torch.float32, device=device)

        j_combined = (1.0 - float(cfg.det_centerline_weight)) * j_stoch + float(cfg.det_centerline_weight) * q_dir_det_act

        with torch.no_grad():
            j_all_d = j_combined.detach()
            sj_all, _ = torch.sort(j_all_d)
            b_p95_all = torch.clamp(sj_all[idx95_all] - sj_all[idx05_all], min=0.0)
            j_med_all = sj_all[mid_all]
            b_mad_2std = torch.clamp(
                2.0 * NORMAL_MAD_TO_STD_V12 * torch.sort((j_all_d - j_med_all).abs()).values[mid_all],
                min=0.0,
            )
            perc_all_ema.mul_(ema_decay_gpu).add_((1.0 - ema_decay_gpu) * b_p95_all)
            mad_2std_ema.mul_(ema_decay_gpu).add_((1.0 - ema_decay_gpu) * b_mad_2std)

            j_old_d = j_all_d[:B_old] if B_old >= 20 else j_all_d
            sj_old, _ = torch.sort(j_old_d)
            b_p95 = torch.clamp(sj_old[idx95_old] - sj_old[idx05_old], min=0.0)
            perc_scale_ema.mul_(ema_decay_gpu).add_((1.0 - ema_decay_gpu) * b_p95)
            q_diff_rec = (
                (q_on_actor_pre[B_old:] - q_dir_det_act.detach()[B_old:])
                if B_rec > 0
                else (q_on_actor_pre - q_dir_det_act.detach())
            )
            b_q_diff_rms = torch.sqrt(q_diff_rec.pow(2).mean() + scale_floor_sq)
            q_buf_det_rec_ema.mul_(ema_decay_gpu).add_((1.0 - ema_decay_gpu) * b_q_diff_rms)
            ema_decay_gpu.fill_(0.99)
            denom = _cur_actor_denom()

        alpha = log_alpha.exp().detach()
        prox_act_drift = (pi_det - a_det_targ_0).pow(2).mean(dim=-1)
        prox_drift = prox_act_drift + 0.10 * (lstd.float() - lstd_targ_0).pow(2).mean(dim=-1)

        if cfg.gae_breg_coef > 0.0 and B_rec > 0:
            with torch.no_grad():
                m_0 = (
                    is_rec_batch_mask
                    & (~buffer.is_warmup[env_idx, t_idx])
                    & (buffer.is_on_policy[env_idx, t_idx] | buffer.is_macro_probe[env_idx, t_idx])
                ).float()
                q_pi_base = torch.maximum(v_pi_0 + 0.5 * v_ep_0, q_dir_det_act.detach())
                adv_0 = G_tgt - q_pi_base
                w_gae = m_0 * torch.tanh(F.relu(adv_0 / (float(cfg.gae_sigma_gate) * sigma_td_ema) - 1.0))
                p_b_tgt = 0.5 * (torch.clamp(a_0, -0.95, 0.95) + 1.0)
                w_gae_mean_t = w_gae[B_old:].mean()
                w_gae_act_t = (w_gae[B_old:] > 0.0).float().mean()
            breg_term = float(cfg.gae_breg_coef) * w_gae * (
                F.binary_cross_entropy_with_logits(2.0 * mu_pi.float(), p_b_tgt, reduction="none").mean(dim=-1)
            )
            prox_term = float(cfg.actor_prox_coef) * (1.0 - w_gae) * prox_drift
        else:
            breg_term = torch.zeros_like(prox_drift)
            prox_term = float(cfg.actor_prox_coef) * prox_drift
            w_gae_mean_t = torch.zeros((), dtype=torch.float32, device=device)
            w_gae_act_t = torch.zeros((), dtype=torch.float32, device=device)

        actor_loss = -(
            (j_combined - j_combined.detach().mean()) / denom
            - alpha * mean_lp
            - prox_term
            - breg_term
        ).mean()
        actor_opt.zero_grad(set_to_none=False)
        actor_loss.backward()
        a_gn_t = nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=use_fe).detach().float()
        actor_opt.step()
        apply_bounded_row_norm(actor_bound_caps)

        for p in frozen_for_actor:
            p.requires_grad_(True)

        with torch.no_grad():
            torch._foreach_lerp_(actor_targ_p_t, actor_p_t, cfg.actor_targ_tau)
            if cfg.actor_eval_tau > 0.0:
                tau_eval_gpu.copy_(torch.clamp(2.0 / (eval_step_gpu + 2.0), min=float(cfg.actor_eval_tau), max=1.0))
            else:
                tau_eval_gpu.fill_(1.0)
            eval_step_gpu.add_(1.0)
            if use_fe:
                torch._foreach_lerp_(eval_all_t, targ_all_t, tau_eval_list)
            else:
                for ep, tp in zip(eval_all_t, targ_all_t):
                    ep.lerp_(tp, tau_eval_gpu)

        # 4. SAC entropy temperature update
        alpha_loss = -(log_alpha * (mean_lp.detach() + targ_ent_per_dim)).mean()
        alpha_opt.zero_grad(set_to_none=False)
        alpha_loss.backward()
        alpha_opt.step()
        with torch.no_grad():
            log_alpha.clamp_(math.log(cfg.alpha_min), math.log(cfg.alpha_max))
            v1_lat = val_dist.decode(vcl1_det)
            v2_lat = val_dist.decode(vcl2_det)
            v_lat_0 = 0.75 * torch.minimum(v1_lat, v2_lat) + 0.25 * 0.5 * (v1_lat + v2_lat)
            eff_h_sum_gpu.add_(eff_h)
            eff_h_cnt_gpu.add_(1.0)
            diag_buf[0] = crit_loss.detach()
            diag_buf[1] = q_pred_mean
            diag_buf[2] = (v_lat_0 - v_pi_0).abs().mean()
            diag_buf[3] = eff_h
            diag_buf[4] = lam_mean_t
            diag_buf[5] = log_alpha.exp().detach().squeeze(0)
            diag_buf[6] = lstd.detach().mean()
            diag_buf[7] = sigma_td_ema
            diag_buf[8] = perc_scale_ema
            diag_buf[9] = c_gn_t
            diag_buf[10] = e_gn_t
            diag_buf[11] = a_gn_t
            diag_buf[12] = prox_act_drift.detach().sqrt().mean()
            diag_buf[13] = w_gae_mean_t
            diag_buf[14] = tau_eval_gpu
            diag_buf[15] = denom
            diag_buf[16] = mad_2std_ema
            diag_buf[17] = mad_res_std_ema
            diag_buf[18] = w_gae_act_t
            diag_buf[19] = hop_cv_abs_t
            diag_buf[20] = sigma_td_2s_ema
            diag_buf[21] = q_buf_det_rec_ema
            diag_buf[22] = _v11_scale_val()
            diag_buf[23] = torch.sqrt(
                torch.clamp(3.0 * mad_2std_ema, min=0.10 * perc_all_ema, max=perc_all_ema).pow(2) + scale_floor_sq
            )
            cur_a_val = log_alpha.exp().detach().squeeze(0)
            alpha_floor_sum_gpu.add_((cur_a_val <= (1.05 * float(cfg.alpha_min))).float())
            alpha_floor_cnt_gpu.add_(1.0)
            alpha_ceil_sum_gpu.add_((cur_a_val >= (0.95 * float(cfg.alpha_max))).float())
            alpha_ceil_cnt_gpu.add_(1.0)

    update_graph: Optional[torch.cuda.CUDAGraph] = None

    def run_n_updates(n_upd: int) -> None:
        nonlocal update_graph, total_updates, nan_count
        yield_k = int(cfg.mps_yield_every_replays)
        if not use_graph:
            for _ in range(n_upd):
                run_single_update_body()
            total_updates += n_upd
        else:
            if update_graph is None:
                for p in crit_params + all_enc_params + actor_params + [log_alpha]:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                n_warm_g = 3 if cfg.use_torch_compile else 2
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(n_warm_g):
                        run_single_update_body()
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    run_single_update_body()
                update_graph = g
                rem = max(0, n_upd - n_warm_g)
                for idx_r in range(rem):
                    update_graph.replay()
                    if yield_k > 0 and (idx_r + 1) % yield_k == 0 and (idx_r + 1) < rem:
                        torch.cuda.current_stream().synchronize()
                total_updates += max(n_warm_g, n_upd)
            else:
                for idx_r in range(n_upd):
                    update_graph.replay()
                    if yield_k > 0 and (idx_r + 1) % yield_k == 0 and (idx_r + 1) < n_upd:
                        torch.cuda.current_stream().synchronize()
                total_updates += n_upd
        if total_updates <= 16 or (total_updates % 64) < max(1, n_upd):
            if torch.isnan(diag_buf).any():
                nan_count += 1

    # =========================================================================
    # Environment & Collector State (Un-Crippled Roles + Periodic Matched Probes)
    # =========================================================================
    rng = np.random.default_rng(seed * 7919 + 31)
    if batch_env is not None:
        obs_np = batch_env.reset(seed=seed * 10_000 + 1).astype(np.float32)
    else:
        obs_np = np.stack([env.reset(seed=seed * 10_000 + 1 + i * 997)[0] for i, env in enumerate(envs)], axis=0).astype(np.float32)
    obs_rms.update(obs_np)
    sync_rms_to_gpu(copy_to_targ_and_eval=True)

    hist_obs_env = np.repeat(obs_np[:, None, :], W, axis=1)
    hist_act_env = np.zeros((N_envs, W - 1, act_dim), dtype=np.float32)

    if N_envs > 1:
        taus = np.geomspace(1.0, 16.0, N_envs).astype(np.float32)[:, None]
        ar_rhos = (1.0 - 1.0 / taus).astype(np.float32)
    else:
        ar_rhos = np.array([[0.5]], dtype=np.float32)
    ar_innov = np.sqrt(np.maximum(1.0 - ar_rhos * ar_rhos, 0.0)).astype(np.float32)
    ar1_eps = rng.standard_normal((N_envs, act_dim)).astype(np.float32)

    max_probe_k = act_dim // 2  # >= 1 iff act_dim >= 2 (leaves >= half joints closed-loop!)
    k_probs = (1.0 / np.arange(1, max_probe_k + 1, dtype=np.float64)) if max_probe_k >= 1 else np.array([1.0])
    k_probs = k_probs / k_probs.sum()

    held_rem = np.zeros((N_envs,), dtype=np.int32)
    probe_cd = rng.integers(12, 37, size=(N_envs,)).astype(np.int32)
    probe_mask = np.zeros((N_envs, act_dim), dtype=bool)
    probe_val = np.zeros((N_envs, act_dim), dtype=np.float32)

    worker_role = np.zeros((N_envs,), dtype=np.int32)
    eff_clean_frac = (
        max(float(cfg.clean_worker_frac), 0.50)
        if (cfg.clean_5050_when_probes_capable and max_probe_k >= 1)
        else float(cfg.clean_worker_frac)
    )
    n_clean = int(round(N_envs * eff_clean_frac)) if N_envs >= 4 else 0
    can_probe = (float(cfg.probe_worker_frac) > 0.0) and (N_envs >= 4) and (max_probe_k >= 1)
    n_probe = max(1, int(round(N_envs * float(cfg.probe_worker_frac)))) if can_probe else 0
    avail = list(range(N_envs))
    if n_probe > 0:
        for idx_w in avail[1 :: max(1, N_envs // n_probe)][:n_probe]:
            worker_role[idx_w] = 4
        avail = [x for x in avail if worker_role[x] == 0]
    if n_clean > 0 and avail:
        for idx_w in avail[0 :: max(1, len(avail) // n_clean)][:n_clean]:
            worker_role[idx_w] = 3
    clean_workers = np.where(worker_role == 3)[0]
    probe_workers = np.where(worker_role == 4)[0]

    ep_ret_run = np.zeros((N_envs,), dtype=np.float64)
    ep_succ_run = np.zeros((N_envs,), dtype=bool)
    ep_grasp_run = np.zeros((N_envs,), dtype=bool)
    coll_rets: List[float] = []
    coll_succs: List[float] = []
    coll_grasps: List[float] = []
    coll_grasp_steps = 0
    coll_total_steps = 0
    coll_probe_steps = 0
    saw_succ_info = False
    saw_grasp_info = False

    t0 = time.perf_counter()
    ckpt_dir = results_root / f"{cfg.algo_name}_ckpts"
    best_eval_iqm = -1e18
    init_obs_std_ref: Optional[np.ndarray] = None

    def save_ckpt(
        tag: str,
        step_num: int,
        full_resume_state: bool = False,
        cur_checkpoints: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        if not cfg.save_checkpoints or not save_result:
            return
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        payload_pt: Dict[str, Any] = {
            "step": int(step_num),
            "task_id": task_id,
            "seed": int(seed),
            "config": asdict(cfg),
            # Passive co-averaged eval tuple saved under canonical keys for CleanCPUEvalActor compatibility
            "enc_targ": enc_eval.state_dict(),
            "actor_ema": actor_eval.state_dict(),
            "critic_targ": critic_targ.state_dict(),
            "obs_mean": obs_mean_eval.detach().cpu().numpy().astype(np.float32),
            "obs_var": obs_var_eval.detach().cpu().numpy().astype(np.float32),
            "delta_sq_mean": delta_sq_eval.detach().cpu().numpy().astype(np.float32),
        }
        if full_resume_state:
            payload_pt.update(
                {
                    "full_resume_v12": True,
                    "encoder": encoder.state_dict(),
                    "enc_train_targ": enc_targ.state_dict(),
                    "critic": critic.state_dict(),
                    "actor": actor.state_dict(),
                    "actor_train_targ": actor_targ.state_dict(),
                    "log_alpha": float(log_alpha.detach().item()),
                    "enc_opt": enc_opt.state_dict(),
                    "crit_opt": crit_opt.state_dict(),
                    "actor_opt": actor_opt.state_dict(),
                    "alpha_opt": alpha_opt.state_dict(),
                    "obs_rms_mean": obs_rms.mean.copy(),
                    "obs_rms_var": obs_rms.var.copy(),
                    "obs_rms_count": float(obs_rms.count),
                    "delta_rms_sq_mean": delta_rms.sq_mean.copy(),
                    "delta_rms_count": float(delta_rms.count),
                    "obs_mean_train_targ": obs_mean_targ.detach().cpu().numpy().astype(np.float32),
                    "obs_var_train_targ": obs_var_targ.detach().cpu().numpy().astype(np.float32),
                    "delta_sq_train_targ": delta_sq_targ.detach().cpu().numpy().astype(np.float32),
                    "perc_scale_ema": float(perc_scale_ema.item()),
                    "perc_all_ema": float(perc_all_ema.item()),
                    "mad_2std_ema": float(mad_2std_ema.item()),
                    "mad_res_std_ema": float(mad_res_std_ema.item()),
                    "q_buf_det_rec_ema": float(q_buf_det_rec_ema.item()),
                    "td_var_ema": float(td_var_ema.item()),
                    "td_var_2s_ema": float(td_var_2s_ema.item()),
                    "sigma_td_2s_ema": float(sigma_td_2s_ema.item()),
                    "sigma_td_ema": float(sigma_td_ema.item()),
                    "init_obs_std_ref": init_obs_std_ref.copy() if init_obs_std_ref is not None else None,
                    "ema_decay_gpu": float(ema_decay_gpu.item()),
                    "eval_step_gpu": float(eval_step_gpu.item()),
                    "total_updates": int(total_updates),
                    "best_eval_iqm": float(best_eval_iqm),
                    "checkpoints": list(cur_checkpoints) if cur_checkpoints is not None else [],
                }
            )
        final_pt = ckpt_dir / f"{task_id}_seed{seed}_{tag}.pt"
        tmp_pt = ckpt_dir / f".{task_id}_seed{seed}_{tag}.pt.tmp.{os.getpid()}"
        torch.save(payload_pt, tmp_pt)
        os.replace(tmp_pt, final_pt)

    def do_eval(step_num: int) -> Dict[str, Any]:
        nonlocal best_eval_iqm, coll_rets, coll_succs, coll_grasps, coll_grasp_steps, coll_total_steps, coll_probe_steps
        d_np = diag_buf.detach().cpu().numpy()
        h_cnt = float(eff_h_cnt_gpu.item())
        mean_eff_h = float(eff_h_sum_gpu.item() / h_cnt) if h_cnt > 0.0 else float(d_np[3])
        eff_h_sum_gpu.zero_()
        eff_h_cnt_gpu.zero_()
        af_cnt = float(alpha_floor_cnt_gpu.item())
        alpha_floor_frac = float(alpha_floor_sum_gpu.item() / af_cnt) if af_cnt > 0.0 else 0.0
        alpha_floor_sum_gpu.zero_()
        alpha_floor_cnt_gpu.zero_()
        ac_cnt = float(alpha_ceil_cnt_gpu.item())
        alpha_ceil_frac = float(alpha_ceil_sum_gpu.item() / ac_cnt) if ac_cnt > 0.0 else 0.0
        alpha_ceil_sum_gpu.zero_()
        alpha_ceil_cnt_gpu.zero_()

        eff_step_num = 0.0
        eff_step_den = 0
        if total_updates > 0:
            with torch.no_grad():
                for grp in actor_opt.param_groups:
                    eps_g = float(grp["eps"])
                    b2_pow = grp.get("b2_pow_t", None)
                    b2_val = float(b2_pow.item()) if isinstance(b2_pow, torch.Tensor) else 1.0
                    if b2_val >= 1.0 - 1e-12:
                        continue
                    bc2_is = 1.0 / math.sqrt(max(1.0 - b2_val, 1e-12))
                    for p_a in grp["params"]:
                        st_a = actor_opt.state.get(p_a, None)
                        if st_a and "v" in st_a:
                            sig_g = st_a["v"].detach().float().sqrt() * bc2_is
                            ratio_p = sig_g / (sig_g + eps_g + 1e-30)
                            eff_step_num += float(ratio_p.sum().item())
                            eff_step_den += int(ratio_p.numel())
        eff_actor_step_ratio = (eff_step_num / float(eff_step_den)) if eff_step_den > 0 else 1.0
        obs_std_arr = np.sqrt(np.maximum(obs_rms.var, 0.0))
        obs_std_max = float(np.max(obs_std_arr)) if obs_std_arr.size > 0 else 1.0
        obs_std_gt100 = int(np.sum(obs_std_arr > 100.0))
        obs_std_gt5x_init = (
            int(np.sum(obs_std_arr > (5.0 * init_obs_std_ref))) if init_obs_std_ref is not None else 0
        )

        om_eval_np = obs_mean_eval.detach().cpu().numpy().astype(np.float32)
        ois_eval_np = torch.rsqrt(obs_var_eval + 1e-8).detach().cpu().numpy().astype(np.float32)
        dir_eval_np = torch.rsqrt(delta_sq_eval + 1e-6).detach().cpu().numpy().astype(np.float32)
        ev_act = CleanCPUEvalActor(
            enc_eval,
            actor_eval,
            obs_rms,
            delta_rms,
            obs_dim,
            act_dim,
            W,
            cfg.obs_clip,
            cfg.delta_clip,
            obs_mean_override=om_eval_np,
            obs_inv_std_override=ois_eval_np,
            delta_inv_rms_override=dir_eval_np,
        )
        ev = evaluate_policy(task_id, ev_act, num_episodes=cfg.eval_episodes)
        if cfg.eval_live_actor:
            py_rng_s = random.getstate()
            np_rng_s = np.random.get_state()
            cpu_rng_s = torch.get_rng_state()
            cuda_rng_s = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
            try:
                om_live_np = obs_mean_targ.detach().cpu().numpy().astype(np.float32)
                ois_live_np = obs_inv_std_targ.detach().cpu().numpy().astype(np.float32)
                dir_live_np = delta_inv_rms_targ.detach().cpu().numpy().astype(np.float32)
                live_ev_act = CleanCPUEvalActor(
                    enc_targ,
                    actor,
                    obs_rms,
                    delta_rms,
                    obs_dim,
                    act_dim,
                    W,
                    cfg.obs_clip,
                    cfg.delta_clip,
                    obs_mean_override=om_live_np,
                    obs_inv_std_override=ois_live_np,
                    delta_inv_rms_override=dir_live_np,
                )
                live_ev = evaluate_policy(task_id, live_ev_act, num_episodes=cfg.eval_episodes)
                ev["live_iqm_return"] = float(live_ev["iqm_return"])
                if "success_rate" in live_ev:
                    ev["live_success_rate"] = float(live_ev["success_rate"])
            finally:
                random.setstate(py_rng_s)
                np.random.set_state(np_rng_s)
                torch.set_rng_state(cpu_rng_s)
                if cuda_rng_s is not None:
                    torch.cuda.set_rng_state_all(cuda_rng_s)
        ev["step"] = int(step_num)
        ev["wall_time_sec"] = round(time.perf_counter() - t0, 3)
        ev["actual_env_steps"] = int(buffer.total_steps)
        ev["total_updates"] = int(total_updates)
        ev["q_pred"] = round(float(d_np[1]), 2)
        ev["v_ctrl_bias"] = round(float(d_np[2]), 4)
        ev["eff_horizon"] = round(mean_eff_h, 3)
        ev["lam_phys"] = round(float(d_np[4]), 4)
        ev["alpha"] = round(float(d_np[5]), 5)
        ev["log_std"] = round(float(d_np[6]), 4)
        ev["sigma_td"] = round(float(d_np[7]), 4)
        ev["perc_scale"] = round(float(d_np[8]), 3)
        ev["critic_grad_norm"] = round(float(d_np[9]), 4)
        ev["actor_grad_norm"] = round(float(d_np[11]), 5)
        ev["actor_targ_rms_drift"] = round(float(d_np[12]), 5)
        ev["w_gae_mean"] = round(float(d_np[13]), 5)
        ev["w_gae_active_frac"] = round(float(d_np[18]), 5)
        ev["tau_eval_t"] = round(float(d_np[14]), 6)
        ev["denom"] = round(float(d_np[15]), 4)
        ev["mad_2std"] = round(float(d_np[16]), 4)
        ev["mad_sigma_td"] = round(float(d_np[17]), 4)
        ev["cand_sigma_td_twosided"] = round(float(d_np[20]), 4)
        ev["cand_div_q_buf_minus_det_rec"] = round(float(d_np[21]), 4)
        ev["cand_div_v11_min_perc_3mad"] = round(float(d_np[22]), 4)
        ev["cand_div_clamped_3mad_01perc"] = round(float(d_np[23]), 4)
        ev["hop_cv_abs_mean"] = round(float(d_np[19]), 4)
        ev["alpha_at_floor_frac"] = round(alpha_floor_frac, 4)
        ev["alpha_at_ceil_frac"] = round(alpha_ceil_frac, 4)
        ev["eff_actor_step_ratio"] = round(eff_actor_step_ratio, 4)
        ev["obs_std_max"] = round(obs_std_max, 3)
        ev["obs_std_gt100_count"] = int(obs_std_gt100)
        ev["obs_std_gt5x_init_count"] = int(obs_std_gt5x_init)
        if device.type == "cuda":
            ev["vram_reserved_mib"] = round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 1)
        ev["collector_ep_count"] = len(coll_rets)
        ev["collector_ep_return_mean"] = round(float(np.mean(coll_rets)), 2) if coll_rets else None
        if saw_succ_info and coll_succs:
            ev["collector_success_rate"] = round(float(np.mean(coll_succs)), 4)
        if coll_total_steps > 0:
            ev["collector_probe_step_frac"] = round(float(coll_probe_steps) / float(coll_total_steps), 4)
        if saw_grasp_info and coll_total_steps > 0:
            ev["collector_grasp_step_frac"] = round(float(coll_grasp_steps) / float(coll_total_steps), 4)
            ev["collector_ep_grasp_rate"] = round(float(np.mean(coll_grasps)), 4) if coll_grasps else 0.0

        if ev["iqm_return"] > best_eval_iqm and step_num > 0:
            best_eval_iqm = ev["iqm_return"]
            save_ckpt("best", step_num)
        if cfg.save_every_eval_ckpt and step_num > 0:
            save_ckpt(f"step{step_num}", step_num)
        if cfg.auto_resume_ckpt and step_num > 0:
            save_ckpt("latest", step_num, full_resume_state=True, cur_checkpoints=checkpoints + [ev])

        if verbose:
            succ_s = f" succ={ev['success_rate']*100:5.1f}%" if "success_rate" in ev else ""
            csucc_s = f" cSucc={ev['collector_success_rate']*100:4.1f}%" if "collector_success_rate" in ev else ""
            pfrac_s = f" pF={ev.get('collector_probe_step_frac', 0.0)*100:3.1f}%" if coll_total_steps > 0 else ""
            vram_s = f" mem={ev.get('vram_reserved_mib', 0.0)/1024.0:4.1f}G" if device.type == "cuda" else ""
            print(
                f"[{cfg.algo_name} | {task_id:24s} | s{seed}] step={step_num:7d} "
                f"IQM={ev['iqm_return']:8.1f}{succ_s}{csucc_s}{pfrac_s} "
                f"Q={d_np[1]:6.1f} sigTD={d_np[7]:5.2f} H={mean_eff_h:4.1f} "
                f"a={d_np[5]:.4f} ls={d_np[6]:+.2f} wG={d_np[13]:.3f}{vram_s} t={ev['wall_time_sec']:5.1f}s",
                flush=True,
            )

        coll_rets, coll_succs, coll_grasps = [], [], []
        coll_grasp_steps, coll_total_steps, coll_probe_steps = 0, 0, 0
        return ev

    def collect_one_vector_step(is_warmup_step: bool) -> None:
        nonlocal obs_np, ar1_eps, coll_grasp_steps, coll_total_steps, saw_succ_info, saw_grasp_info, coll_probe_steps

        ar1_eps = ar_rhos * ar1_eps + ar_innov * rng.standard_normal((N_envs, act_dim)).astype(np.float32)
        is_on_policy_np = np.zeros((N_envs,), dtype=bool)
        is_macro_probe_np = np.full((N_envs,), bool(is_warmup_step), dtype=bool)
        coll_noise_rms_np = np.sqrt(np.mean(ar1_eps * ar1_eps, axis=-1)).astype(np.float32)
        beh_logp_np = np.zeros((N_envs,), dtype=np.float32)

        if is_warmup_step:
            act_np = np.tanh(1.15 * ar1_eps).astype(np.float32)
        else:
            with torch.no_grad():
                raw_d_t = torch.as_tensor(hist_obs_env[:, 1:] - hist_obs_env[:, :-1], dtype=torch.float32, device=device)
                no_cur_t = norm_obs(
                    torch.as_tensor(hist_obs_env[:, -1], dtype=torch.float32, device=device),
                    obs_mean_targ,
                    obs_inv_std_targ,
                )
                nd_t = norm_delta(raw_d_t, delta_inv_rms_targ)
                ha_t = torch.as_tensor(hist_act_env, dtype=torch.float32, device=device)
                s_c, z_c = enc_targ.encode_cur_and_hist(no_cur_t, nd_t, ha_t)
                coll_actor = actor if cfg.collect_with_live_actor else actor_targ
                mu_c, lstd_c = coll_actor(s_c)
                std_c = torch.clamp(lstd_c.exp(), min=cfg.min_expl_std)
                det_t = torch.tanh(mu_c)
                ar1_act_t = torch.tanh(mu_c + std_c * torch.as_tensor(ar1_eps, dtype=torch.float32, device=device))

                packed_np = torch.cat([mu_c, std_c, det_t, ar1_act_t], dim=-1).cpu().numpy()
                mu_np = packed_np[:, :act_dim]
                std_np = packed_np[:, act_dim : 2 * act_dim]
                det_np = packed_np[:, 2 * act_dim : 3 * act_dim]
                act_np = packed_np[:, 3 * act_dim : 4 * act_dim].copy()

                # Role 3 (25%): low-noise `0.20 * std` exploit workers (`is_on_policy = True` for `w_gae`)
                if len(clean_workers) > 0:
                    act_np[clean_workers] = np.tanh(
                        mu_np[clean_workers] + 0.20 * std_np[clean_workers] * ar1_eps[clean_workers]
                    ).astype(np.float32)
                    coll_noise_rms_np[clean_workers] *= 0.20
                    is_on_policy_np[clean_workers] = True

                # Role 4 (25%, `act_dim >= 2`): full `1.0 * std` AR(1) when idle + periodic `[K_c+1]` matched holds
                if len(probe_workers) > 0:
                    need_new: List[int] = []
                    for i in probe_workers:
                        if held_rem[i] > 0:
                            continue
                        if probe_cd[i] > 0:
                            probe_cd[i] -= 1
                            continue
                        need_new.append(int(i))

                    if need_new:
                        nw = len(need_new)
                        idx_t = torch.as_tensor(need_new, dtype=torch.long, device=device)
                        s_sub, z_sub, det_sub = s_c[idx_t], z_c[idx_t], det_t[idx_t]
                        s_sc = _cur_aux_scale()
                        q_base = eval_critic_v12(critic_targ, s_sub, det_sub, val_dist, s_sc, cfg.scale_floor)["q_min"]

                        K_c = 4
                        cand_masks = np.zeros((K_c, nw, act_dim), dtype=bool)
                        cand_vals = np.zeros((K_c, nw, act_dim), dtype=np.float32)
                        for kc in range(K_c):
                            for wi in range(nw):
                                kj = int(rng.choice(max_probe_k, p=k_probs)) + 1
                                jj = rng.choice(act_dim, size=kj, replace=False)
                                cand_masks[kc, wi, jj] = True
                                if kc < 2:
                                    env_i_c = need_new[wi]
                                    cand_vals[kc, wi, jj] = np.clip(
                                        det_np[env_i_c, jj] + rng.uniform(-0.50, 0.50, size=kj), -0.95, 0.95
                                    ).astype(np.float32)
                                else:
                                    cand_vals[kc, wi, jj] = rng.uniform(-0.90, 0.90, size=kj).astype(np.float32)
                        cm_t = torch.as_tensor(cand_masks, device=device)
                        cv_t = torch.as_tensor(cand_vals, dtype=torch.float32, device=device)
                        a_cands = torch.where(cm_t, cv_t, det_sub.unsqueeze(0).expand(K_c, -1, -1))
                        q_cand1 = eval_critic_v12(
                            critic_targ, s_sub.repeat(K_c, 1), a_cands.reshape(K_c * nw, act_dim), val_dist, s_sc, cfg.scale_floor
                        )["q_min"].view(K_c, nw)

                        M_e = enc_targ.ensemble_size
                        K_roll = K_c + 1
                        a_roll = torch.cat([a_cands, det_sub.unsqueeze(0)], dim=0).reshape(K_roll * nw, act_dim)
                        z_cur_p = z_sub.unsqueeze(0).repeat(K_roll, 1, 1).reshape(1, K_roll * nw, -1).expand(M_e, -1, -1)
                        a_ens_p = a_roll.unsqueeze(0).expand(M_e, -1, -1)
                        r_acc = torch.zeros((M_e, K_roll * nw), dtype=torch.float32, device=device)
                        disc_p = torch.ones((M_e, K_roll * nw), dtype=torch.float32, device=device)
                        for _ in range(K_phys):
                            z_cur_p, rl_p, cl_p = enc_targ.step_physics(z_cur_p, a_ens_p)
                            r_acc = r_acc + disc_p * rew_dist.decode(rl_p.float())
                            disc_p = disc_p * (cfg.gamma * torch.sigmoid(cl_p.float()))
                        v_end_p, _ = enc_targ.predict_v_ctrl_mean_and_diff(z_cur_p, val_dist)
                        q_hold3_all = (r_acc + disc_p * v_end_p.float()).min(dim=0).values.view(K_roll, nw)
                        dq_matched = 0.5 * (q_cand1 - q_base.unsqueeze(0)) + 0.5 * (
                            q_hold3_all[:K_c] - q_hold3_all[K_c : K_c + 1]
                        )
                        safe = (dq_matched >= (-float(cfg.drop_guard_sigma) * sigma_td_ema)).float()
                        rand_tie = torch.rand((K_c, nw), dtype=torch.float32, device=device) * 1e-3 + 1e-4
                        scores = safe * rand_tie + (1.0 - safe) * (dq_matched / sigma_td_ema)
                        best_kc = scores.argmax(dim=0).cpu().numpy()
                        safe_max_np = safe.max(dim=0).values.cpu().numpy()

                        for wi, env_i in enumerate(need_new):
                            if safe_max_np[wi] > 0.5:
                                b_k = int(best_kc[wi])
                                probe_mask[env_i] = cand_masks[b_k, wi]
                                probe_val[env_i] = cand_vals[b_k, wi]
                                held_rem[env_i] = int(rng.integers(cfg.probe_hold_min, cfg.probe_hold_max + 1))
                            else:
                                held_rem[env_i] = 0
                                probe_cd[env_i] = 12

                    for i in probe_workers:
                        if held_rem[i] > 0:
                            act_np[i] = np.where(probe_mask[i], probe_val[i], det_np[i]).astype(np.float32)
                            is_macro_probe_np[i] = True
                            held_rem[i] -= 1
                            if held_rem[i] <= 0:
                                probe_cd[i] = int(rng.integers(cfg.probe_cd_min, cfg.probe_cd_max + 1))

        if batch_env is not None:
            nobs_np, robs_np, rew_np, term_np, done_np = batch_env.step(act_np)
            step_succ, step_grasp, hs, hg = _extract_step_diagnostics(getattr(batch_env, "last_infos", {}), N_envs)
            if hs:
                saw_succ_info = True
            if hg:
                saw_grasp_info = True
            n_done = int(np.sum(done_np))
            if n_done > 0:
                ar1_eps[done_np] = rng.standard_normal((n_done, act_dim)).astype(np.float32)
        else:
            nobs_l, robs_l, rew_l, term_l, done_l = [], [], [], [], []
            step_succ = np.zeros((N_envs,), dtype=bool)
            step_grasp = np.zeros((N_envs,), dtype=bool)
            for i, env in enumerate(envs):
                no_i, r_i, term_i, trunc_i, info_i = env.step(act_np[i])
                di = bool(term_i or trunc_i)
                nobs_l.append(no_i)
                rew_l.append(float(r_i))
                term_l.append(1.0 if term_i else 0.0)
                done_l.append(di)
                if "is_success" in info_i:
                    saw_succ_info = True
                    step_succ[i] = float(info_i["is_success"]) > 0.5
                if di:
                    robs_l.append(env.reset()[0])
                    ar1_eps[i] = rng.standard_normal((act_dim,)).astype(np.float32)
                else:
                    robs_l.append(no_i)
            nobs_np = np.stack(nobs_l).astype(np.float32)
            robs_np = np.stack(robs_l).astype(np.float32)
            rew_np = np.asarray(rew_l, dtype=np.float32)
            term_np = np.asarray(term_l, dtype=np.float32)
            done_np = np.asarray(done_l, dtype=bool)

        ep_ret_run[:] += rew_np
        ep_succ_run[:] |= step_succ
        ep_grasp_run[:] |= step_grasp
        coll_grasp_steps += int(np.sum(step_grasp))
        if not is_warmup_step:
            coll_probe_steps += int(np.sum(is_macro_probe_np))
        coll_total_steps += N_envs

        d_valid = (nobs_np[~done_np] - obs_np[~done_np]) if np.any(~done_np) else None
        if (not is_warmup_step) and float(cfg.rms_outlier_sigma) > 0.0:
            sig_rms = float(cfg.rms_outlier_sigma)
            o_std = np.maximum(np.sqrt(obs_rms.var), 0.15)
            o_safe = np.clip(robs_np, obs_rms.mean - sig_rms * o_std, obs_rms.mean + sig_rms * o_std)
            obs_rms.update(o_safe)
            if d_valid is not None and len(d_valid) > 0:
                d_std = np.maximum(np.sqrt(delta_rms.sq_mean), 0.08)
                d_safe = np.clip(d_valid, -sig_rms * d_std, sig_rms * d_std)
                delta_rms.update(d_safe)
        else:
            obs_rms.update(robs_np)
            if d_valid is not None and len(d_valid) > 0:
                delta_rms.update(d_valid)
        sync_rms_to_gpu(copy_to_targ_and_eval=is_warmup_step)

        buffer.add_step_batch(
            obs_np,
            act_np,
            rew_np,
            nobs_np,
            term_np,
            done_np,
            is_on_policy_np,
            is_warmup_step,
            beh_logp_np,
            is_macro_probe_np=is_macro_probe_np,
            coll_noise_rms_np=coll_noise_rms_np,
        )

        hist_act_env[:, :-1] = hist_act_env[:, 1:]
        hist_act_env[:, -1] = act_np
        hist_obs_env[:, :-1] = hist_obs_env[:, 1:]
        hist_obs_env[:, -1] = robs_np
        for i in range(N_envs):
            if done_np[i]:
                coll_rets.append(float(ep_ret_run[i]))
                if saw_succ_info:
                    coll_succs.append(1.0 if ep_succ_run[i] else 0.0)
                if saw_grasp_info:
                    coll_grasps.append(1.0 if ep_grasp_run[i] else 0.0)
                ep_ret_run[i] = 0.0
                ep_succ_run[i] = False
                ep_grasp_run[i] = False
                held_rem[i] = 0
                probe_cd[i] = int(rng.integers(12, 37))
                hist_obs_env[i] = robs_np[i][None, :]
                hist_act_env[i].fill(0.0)
        obs_np = robs_np

    # =========================================================================
    # Atomic `latest.pt` Auto-Resume + Graceful SIGTERM Drain + Main Loop
    # =========================================================================
    checkpoints: List[Dict[str, Any]] = []
    env_steps = 0
    resumed_from_ckpt = False
    if cfg.auto_resume_ckpt and cfg.save_checkpoints and save_result:
        latest_pt = ckpt_dir / f"{task_id}_seed{seed}_latest.pt"
        if latest_pt.exists():
            try:
                ck = torch.load(latest_pt, map_location="cpu", weights_only=False)
                ck_step = int(ck.get("step", 0))
                if ck.get("task_id") == task_id and int(ck.get("seed", -1)) == int(seed) and 0 < ck_step < budget_steps:
                    enc_eval.load_state_dict(ck["enc_targ"])
                    actor_eval.load_state_dict(ck["actor_ema"])
                    critic_targ.load_state_dict(ck["critic_targ"])
                    enc_targ.load_state_dict(ck.get("enc_train_targ", ck["enc_targ"]))
                    actor_targ.load_state_dict(ck.get("actor_train_targ", ck["actor_ema"]))
                    encoder.load_state_dict(ck.get("encoder", ck["enc_targ"]))
                    critic.load_state_dict(ck.get("critic", ck["critic_targ"]))
                    actor.load_state_dict(ck.get("actor", ck["actor_ema"]))
                    if "log_alpha" in ck:
                        with torch.no_grad():
                            log_alpha.fill_(float(ck["log_alpha"]))
                    obs_rms.mean = np.asarray(ck.get("obs_rms_mean", ck["obs_mean"]), dtype=np.float64).copy()
                    obs_rms.var = np.asarray(ck.get("obs_rms_var", ck["obs_var"]), dtype=np.float64).copy()
                    obs_rms.count = float(ck.get("obs_rms_count", float(ck_step)))
                    delta_rms.sq_mean = np.asarray(ck.get("delta_rms_sq_mean", ck["delta_sq_mean"]), dtype=np.float64).copy()
                    delta_rms.count = float(ck.get("delta_rms_count", float(ck_step)))
                    sync_rms_to_gpu(copy_to_targ_and_eval=False)
                    obs_mean_eval.copy_(torch.as_tensor(ck["obs_mean"], dtype=torch.float32, device=device))
                    obs_var_eval.copy_(torch.as_tensor(ck["obs_var"], dtype=torch.float32, device=device))
                    delta_sq_eval.copy_(torch.as_tensor(ck["delta_sq_mean"], dtype=torch.float32, device=device))
                    obs_mean_targ.copy_(torch.as_tensor(ck.get("obs_mean_train_targ", ck["obs_mean"]), dtype=torch.float32, device=device))
                    obs_var_targ.copy_(torch.as_tensor(ck.get("obs_var_train_targ", ck["obs_var"]), dtype=torch.float32, device=device))
                    delta_sq_targ.copy_(torch.as_tensor(ck.get("delta_sq_train_targ", ck["delta_sq_mean"]), dtype=torch.float32, device=device))
                    obs_inv_std_targ.copy_(torch.rsqrt(obs_var_targ + 1e-8))
                    delta_inv_rms_targ.copy_(torch.rsqrt(delta_sq_targ + 1e-6))
                    if "enc_opt" in ck:
                        enc_opt.load_state_dict(ck["enc_opt"])
                    if "crit_opt" in ck:
                        crit_opt.load_state_dict(ck["crit_opt"])
                    if "actor_opt" in ck:
                        actor_opt.load_state_dict(ck["actor_opt"])
                    if "alpha_opt" in ck:
                        alpha_opt.load_state_dict(ck["alpha_opt"])
                    perc_scale_ema.fill_(float(ck.get("perc_scale_ema", 0.0)))
                    perc_all_ema.fill_(float(ck.get("perc_all_ema", init_v11_sc)))
                    mad_2std_ema.fill_(float(ck.get("mad_2std_ema", init_v11_sc)))
                    mad_res_std_ema.fill_(float(ck.get("mad_res_std_ema", 1.0)))
                    q_buf_det_rec_ema.fill_(float(ck.get("q_buf_det_rec_ema", 0.0)))
                    td_var_ema.fill_(float(ck.get("td_var_ema", 0.0)))
                    td_var_2s_ema.fill_(float(ck.get("td_var_2s_ema", 0.0)))
                    sigma_td_2s_ema.fill_(
                        float(ck.get("sigma_td_2s_ema", math.sqrt(float(td_var_2s_ema.item()) + scale_floor_sq)))
                    )
                    sigma_td_ema.fill_(float(ck.get("sigma_td_ema", math.sqrt(float(td_var_ema.item()) + scale_floor_sq))))
                    if ck.get("init_obs_std_ref") is not None:
                        init_obs_std_ref = np.asarray(ck["init_obs_std_ref"], dtype=np.float32).copy()
                    ema_decay_gpu.fill_(float(ck.get("ema_decay_gpu", 0.99)))
                    eval_step_gpu.fill_(float(ck.get("eval_step_gpu", float(ck.get("total_updates", 0)))))
                    total_updates = int(ck.get("total_updates", 0))
                    best_eval_iqm = float(ck.get("best_eval_iqm", -1e18))
                    checkpoints = list(ck.get("checkpoints", []))
                    env_steps = ck_step
                    buffer.total_steps = ck_step
                    resumed_from_ckpt = True
                    if verbose:
                        print(f"[Auto-Resume v12] {cfg.algo_name} | {task_id} s{seed} resumed from step={ck_step}", flush=True)
            except Exception as e:
                if verbose:
                    print(f"[Auto-Resume v12 Warning] Failed loading {latest_pt}: {e}; starting fresh.", flush=True)

    if not checkpoints:
        init_ev_step = (env_steps // eval_interval) * eval_interval if resumed_from_ckpt else 0
        checkpoints = [do_eval(init_ev_step)]
    last_logged_step = int(checkpoints[-1]["step"])
    next_eval = ((last_logged_step // eval_interval) + 1) * eval_interval
    utd = float(cfg.iters_per_update) / float(max(cfg.update_every_env_steps, 1))
    min_resume_ptr = max(W + K_phys + 2, eff_warmup // max(1, N_envs))

    stop_requested = False
    is_main_th = threading.current_thread() is threading.main_thread()
    prev_sigterm = signal.getsignal(signal.SIGTERM) if is_main_th else None

    def _handle_sigterm(signum: int, frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    if is_main_th:
        signal.signal(signal.SIGTERM, _handle_sigterm)

    def _close_all_envs() -> None:
        if batch_env is not None:
            batch_env.close()
        else:
            for env in envs:
                env.close()

    def _graceful_sigterm_exit() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if env_steps > 0:
            save_ckpt("latest", env_steps, full_resume_state=True, cur_checkpoints=checkpoints)
        _close_all_envs()
        if verbose:
            print(f"[Graceful SIGTERM Drain] {cfg.algo_name} | {task_id} s{seed} saved latest.pt at step={env_steps}", flush=True)
        raise SystemExit(143)

    try:
        if not resumed_from_ckpt:
            while env_steps < eff_warmup and env_steps < budget_steps:
                collect_one_vector_step(is_warmup_step=True)
                env_steps += N_envs
                if stop_requested:
                    _graceful_sigterm_exit()
        if init_obs_std_ref is None:
            init_obs_std_ref = np.maximum(np.sqrt(np.maximum(obs_rms.var, 0.0)), 1e-3).astype(np.float32)

        collect_rounds = max(1, cfg.update_every_env_steps // N_envs)
        while env_steps < budget_steps:
            for _ in range(collect_rounds):
                collect_one_vector_step(is_warmup_step=False)
                env_steps += N_envs
                if env_steps >= budget_steps:
                    break
            sync_tile_scalars()
            if not resumed_from_ckpt or buffer.ptr >= min_resume_ptr:
                run_n_updates(cfg.iters_per_update)

            if stop_requested:
                _graceful_sigterm_exit()

            while next_eval <= budget_steps and env_steps >= next_eval:
                checkpoints.append(do_eval(next_eval))
                next_eval += eval_interval

        if checkpoints[-1]["step"] != budget_steps:
            checkpoints.append(do_eval(budget_steps))
        save_ckpt("final", budget_steps)
    finally:
        if is_main_th and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)

    _close_all_envs()

    d_final = diag_buf.detach().cpu().numpy()
    last3_cks = checkpoints[-3:] if len(checkpoints) >= 3 else checkpoints
    late3_iqm = float(np.mean([c["iqm_return"] for c in last3_cks]))
    late3_succ = (
        round(float(np.mean([c["success_rate"] for c in last3_cks if "success_rate" in c])), 4)
        if any("success_rate" in c for c in last3_cks)
        else None
    )
    tail10_cks = [c for c in checkpoints if int(c["step"]) >= int(math.ceil(0.90 * float(budget_steps)))] or checkpoints[-1:]
    last10pct_iqm = float(np.mean([c["iqm_return"] for c in tail10_cks]))
    last10pct_live_iqm = (
        round(float(np.mean([c["live_iqm_return"] for c in tail10_cks if "live_iqm_return" in c])), 3)
        if any("live_iqm_return" in c for c in tail10_cks)
        else None
    )
    last10pct_succ = (
        round(float(np.mean([c["success_rate"] for c in tail10_cks if "success_rate" in c])), 4)
        if any("success_rate" in c for c in tail10_cks)
        else None
    )

    def _first_step_above(thr_val: float) -> Optional[int]:
        for ck_s in checkpoints:
            if float(ck_s["iqm_return"]) > thr_val:
                return int(ck_s["step"])
        return None
    extra = {
        "budget_steps_actual": int(budget_steps),
        "total_env_steps": int(env_steps),
        "total_actor_updates": int(total_updates),
        "total_critic_updates": int(total_updates * K_crit),
        "total_updates": int(total_updates),
        "utd": round(utd, 4),
        "critic_utd": round(utd * K_crit, 4),
        "late3_iqm_return": round(late3_iqm, 3),
        "late3_success_rate": late3_succ,
        "last10pct_iqm_return": round(last10pct_iqm, 3),
        "last10pct_live_iqm_return": last10pct_live_iqm,
        "last10pct_success_rate": last10pct_succ,
        "first_step_gt100": _first_step_above(100.0),
        "first_step_gt2000": _first_step_above(2000.0),
        "first_step_gt4000": _first_step_above(4000.0),
        "nan_count": int(nan_count),
        "final_eff_horizon": round(float(checkpoints[-1].get("eff_horizon", d_final[3])), 3),
        "mean_eff_horizon": round(float(np.mean([c.get("eff_horizon", 1.0) for c in checkpoints[1:]])), 3)
        if len(checkpoints) > 1
        else 1.0,
        "final_v_ctrl_bias": round(float(d_final[2]), 4),
        "final_lam_phys": round(float(d_final[4]), 4),
        "final_alpha": round(float(d_final[5]), 5),
        "final_log_std": round(float(d_final[6]), 4),
        "final_sigma_td": round(float(d_final[7]), 4),
        "final_perc_scale": round(float(d_final[8]), 3),
        "final_denom": round(float(d_final[15]), 4),
        "final_mad_2std": round(float(d_final[16]), 4),
        "final_mad_sigma_td": round(float(d_final[17]), 4),
        "final_critic_grad_norm": round(float(d_final[9]), 4),
        "final_actor_grad_norm": round(float(d_final[11]), 5),
        "final_actor_targ_rms_drift": round(float(d_final[12]), 5),
        "final_w_gae_mean": round(float(d_final[13]), 5),
        "final_w_gae_active_frac": round(float(d_final[18]), 5),
        "final_tau_eval_t": round(float(d_final[14]), 6),
        "final_eff_actor_step_ratio": round(float(checkpoints[-1].get("eff_actor_step_ratio", 1.0)), 4),
        "final_obs_std_max": round(float(checkpoints[-1].get("obs_std_max", 1.0)), 3),
        "final_obs_std_gt100_count": int(checkpoints[-1].get("obs_std_gt100_count", 0)),
        "final_obs_std_gt5x_init_count": int(checkpoints[-1].get("obs_std_gt5x_init_count", 0)),
        "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 1)
        if device.type == "cuda"
        else 0.0,
    }

    if save_result:
        out_path = save_run_result(
            algo_name=cfg.algo_name,
            task_id=task_id,
            seed=seed,
            checkpoints=checkpoints,
            config=asdict(cfg),
            extra_metrics=extra,
            results_root=results_root,
        )
        payload = json.loads(out_path.read_text())
        payload["budget_steps"] = int(budget_steps)
        payload["late3_iqm_return"] = round(late3_iqm, 3)
        payload["last10pct_iqm_return"] = round(last10pct_iqm, 3)
        if last10pct_live_iqm is not None:
            payload["last10pct_live_iqm_return"] = last10pct_live_iqm
        if late3_succ is not None:
            payload["late3_success_rate"] = late3_succ
        if last10pct_succ is not None:
            payload["last10pct_success_rate"] = last10pct_succ
        out_path.write_text(json.dumps(payload, indent=2))

    return {"checkpoints": checkpoints, "extra_metrics": extra}
