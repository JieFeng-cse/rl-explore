"""High-throughput (~3.5ms/update), high-VRAM CUDAGraph training loop for CleanRL (v1..v4 Unified Interaction Framework)."""
from __future__ import annotations

import copy
from dataclasses import asdict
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

from src.clean_rl.buffer import (
    CleanTrajectoryBuffer,
    build_policy_follow_block_cache,
    compute_td_lambda_targets,
    compute_td_retrace_targets,
)
from src.clean_rl.config import CleanRLConfig
from src.clean_rl.eval_actor import CleanCPUEvalActor
from src.clean_rl.optimizers import CapturableDiscountedSFLaPropW, CapturableLaPropW
from src.clean_rl.networks import (
    CausalWorldModel,
    CleanGaussianActor,
    StationaryRND,
    TwinDistributionalCritic,
    apply_bounded_row_norm,
    build_bounded_row_caps,
    build_encoder_bounded_caps,
    collect_trunk_weight_matrices,
    eval_mve_rollout,
    project_unit_row_norm,
    sparse_symexp_ce,
    sparse_symexp_targets,
    tanh_gaussian_logp,
)
from src.common.building_blocks import RunningMeanStd, set_global_seed
from src.envs import suite
from src.envs.suite import TASK_SPECS
from src.eval.protocol import RESULTS_ROOT, evaluate_policy, save_run_result
from src.paradigms.amhc_control import ExactSymExpCategorical, ZeroCenteredRMS, _grad_norm_tensor

NORMAL_MAD_TO_STD = 1.482602218505602


def _extract_step_diagnostics(infos: Any, n_envs: int) -> Tuple[np.ndarray, np.ndarray, bool, bool]:
    """Extract per-env (step_success, step_grasped, has_succ, has_grasp) from vectorized env info dicts (pre-reset safe)."""
    succ = np.zeros((n_envs,), dtype=bool)
    grasp = np.zeros((n_envs,), dtype=bool)
    has_succ = False
    has_grasp = False
    if not isinstance(infos, dict):
        return succ, grasp, has_succ, has_grasp

    def _to_bool_arr(val: Any) -> Optional[np.ndarray]:
        if val is None:
            return None
        if isinstance(val, torch.Tensor):
            return (val.detach().cpu().numpy().ravel() > 0.5).astype(bool)
        arr = np.asarray(val)
        if arr.dtype == object:
            return np.asarray([bool(v) if v is not None else False for v in arr.ravel()], dtype=bool)
        return (arr.ravel() > 0.5).astype(bool)

    for key in ("success", "is_success", "step_success"):
        if key in infos:
            arr = _to_bool_arr(infos[key])
            if arr is not None and len(arr) == n_envs:
                succ |= arr
                has_succ = True
    if "is_grasped" in infos:
        arr = _to_bool_arr(infos["is_grasped"])
        if arr is not None and len(arr) == n_envs:
            grasp |= arr
            has_grasp = True
    if "final_info" in infos and isinstance(infos["final_info"], dict):
        fi = infos["final_info"]
        fi_mask = _to_bool_arr(infos.get("_final_info", None))
        use_m = fi_mask is not None and len(fi_mask) == n_envs
        for key in ("success", "is_success", "step_success"):
            if key in fi:
                arr = _to_bool_arr(fi[key])
                if arr is not None and len(arr) == n_envs:
                    succ |= (arr & fi_mask) if use_m else arr
                    has_succ = True
        if "is_grasped" in fi:
            arr = _to_bool_arr(fi["is_grasped"])
            if arr is not None and len(arr) == n_envs:
                grasp |= (arr & fi_mask) if use_m else arr
                has_grasp = True
    return succ, grasp, has_succ, has_grasp


def train_clean_rl(
    task_id: str,
    seed: int = 0,
    cfg: CleanRLConfig = CleanRLConfig(),
    max_steps_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_result: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
    batch_env: Optional[Any] = None,
) -> Dict[str, Any]:
    assert cfg.credit_mode in ("td1", "pol_follow", "td_retrace", "td_lambda"), f"Invalid credit_mode={cfg.credit_mode}"
    assert cfg.collection_mode in ("ar1", "block_mixed"), f"Invalid collection_mode={cfg.collection_mode}"
    if cfg.credit_mode == "pol_follow":
        assert cfg.collection_mode == "block_mixed", "pol_follow requires collection_mode='block_mixed'"
    if cfg.use_dilated_hist:
        assert cfg.history_len == 16, f"use_dilated_hist=True requires history_len=16, got {cfg.history_len}"
    else:
        assert cfg.history_len == 8, f"use_dilated_hist=False requires history_len=8, got {cfg.history_len}"
    assert cfg.retrace_horizon >= 3, f"retrace_horizon must be >= 3, got {cfg.retrace_horizon}"
    assert cfg.v_targ_samples in (1, 2, 4), f"v_targ_samples must be in (1, 2, 4), got {cfg.v_targ_samples}"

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
    K_phys = int(cfg.phys_horizon)
    H_ret = int(cfg.retrace_horizon)
    L_blk_max = int(cfg.block_len)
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

    # Running normalization (CPU Welford + live GPU mirrors + variance-space Polyak-synchronized target GPU mirrors)
    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    delta_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.delta_clip)
    obs_mean_gpu = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
    obs_var_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    delta_sq_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    obs_inv_std_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    delta_inv_rms_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)

    obs_mean_targ = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
    obs_var_targ = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    delta_sq_targ = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    obs_inv_std_targ = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    delta_inv_rms_targ = torch.ones((obs_dim,), dtype=torch.float32, device=device)

    obs_mean_snap = obs_mean_gpu.clone()
    obs_inv_std_snap = obs_inv_std_gpu.clone()
    delta_inv_rms_snap = delta_inv_rms_gpu.clone()

    def sync_rms_to_gpu(copy_to_targ: bool = False) -> None:
        obs_mean_gpu.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=device))
        obs_var_gpu.copy_(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=device))
        delta_sq_gpu.copy_(torch.as_tensor(delta_rms.sq_mean, dtype=torch.float32, device=device))
        obs_inv_std_gpu.copy_(torch.rsqrt(obs_var_gpu + 1e-8))
        delta_inv_rms_gpu.copy_(torch.rsqrt(delta_sq_gpu + 1e-6))
        if copy_to_targ or not cfg.use_ema_target_rms:
            obs_mean_targ.copy_(obs_mean_gpu)
            obs_var_targ.copy_(obs_var_gpu)
            delta_sq_targ.copy_(delta_sq_gpu)
            obs_inv_std_targ.copy_(obs_inv_std_gpu)
            delta_inv_rms_targ.copy_(delta_inv_rms_gpu)

    def update_rms_safe(robs_batch: np.ndarray, delta_batch: Optional[np.ndarray], post_warmup: bool) -> None:
        if post_warmup and cfg.use_ema_target_rms and cfg.rms_outlier_sigma > 0.0:
            sig = float(cfg.rms_outlier_sigma)
            o_std = np.maximum(np.sqrt(obs_rms.var), 0.15)
            o_safe = np.clip(robs_batch, obs_rms.mean - sig * o_std, obs_rms.mean + sig * o_std)
            obs_rms.update(o_safe)
            if delta_batch is not None and len(delta_batch) > 0:
                d_std = np.maximum(np.sqrt(delta_rms.sq_mean), 0.08)
                d_safe = np.clip(delta_batch, -sig * d_std, sig * d_std)
                delta_rms.update(d_safe)
        else:
            obs_rms.update(robs_batch)
            if delta_batch is not None and len(delta_batch) > 0:
                delta_rms.update(delta_batch)

    def norm_obs(raw_o: torch.Tensor, mean_t: torch.Tensor = obs_mean_gpu, inv_t: torch.Tensor = obs_inv_std_gpu) -> torch.Tensor:
        return torch.clamp((raw_o - mean_t) * inv_t, -cfg.obs_clip, cfg.obs_clip)

    def norm_delta(raw_d: torch.Tensor, inv_t: torch.Tensor = delta_inv_rms_gpu) -> torch.Tensor:
        return torch.clamp(raw_d * inv_t, -cfg.delta_clip, cfg.delta_clip)

    rew_dist = ExactSymExpCategorical(cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, 0.0, atom_scale=cfg.atom_scale).to(device)
    val_dist = ExactSymExpCategorical(
        cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, cfg.val_smooth_eps, atom_scale=cfg.atom_scale
    ).to(device)

    encoder = CausalWorldModel(
        obs_dim=obs_dim,
        act_dim=act_dim,
        use_action_bypass=cfg.use_action_bypass,
        phys_horizon=K_phys,
        sys_dim=cfg.sys_dim,
        mh_dim=cfg.mh_dim,
        hist_hidden=cfg.hist_hidden_dim,
        enc_hidden=cfg.enc_hidden_dim,
        dyn_hidden=cfg.dyn_hidden_dim,
        ensemble_size=cfg.ensemble_size,
        num_blocks=cfg.num_blocks,
        num_bins=cfg.num_bins,
        use_dilated_hist=cfg.use_dilated_hist,
        use_pure_latent_mve=cfg.use_pure_latent_mve,
        ablate_no_history=cfg.ablate_no_history,
        ablate_no_direct_u=cfg.ablate_no_direct_u,
    ).to(device)
    enc_targ = copy.deepcopy(encoder).to(device).requires_grad_(False)
    enc_snap = copy.deepcopy(encoder).to(device).requires_grad_(False)
    s_dim = encoder.ctrl_dim

    critic = TwinDistributionalCritic(
        s_dim,
        act_dim,
        cfg.ctrl_hidden_dim,
        cfg.num_blocks,
        cfg.num_bins,
        ablate_single_critic=cfg.ablate_single_critic,
    ).to(device)
    if cfg.init_val_bias_gaussian:
        with torch.no_grad():
            g_bias = -0.5 * val_dist.symlog_bins.pow(2)
            critic.set_head_bias(g_bias)
            encoder.set_v_ctrl_bias(g_bias)
            if cfg.init_rew_bias_gaussian:
                encoder.set_rew_head_bias(-0.5 * rew_dist.symlog_bins.pow(2))
        enc_targ.load_state_dict(encoder.state_dict())
        enc_snap.load_state_dict(encoder.state_dict())
    elif cfg.init_rew_bias_gaussian:
        with torch.no_grad():
            encoder.set_rew_head_bias(-0.5 * rew_dist.symlog_bins.pow(2))
        enc_targ.load_state_dict(encoder.state_dict())
        enc_snap.load_state_dict(encoder.state_dict())
    critic_targ = copy.deepcopy(critic).to(device).requires_grad_(False)

    actor = CleanGaussianActor(
        s_dim, encoder.pd_dim, act_dim, cfg.ctrl_hidden_dim, cfg.num_blocks, cfg.log_std_min, cfg.log_std_max
    ).to(device)
    actor_ema = copy.deepcopy(actor).to(device).requires_grad_(False)
    actor_snap = copy.deepcopy(actor).to(device).requires_grad_(False)

    rnd_net: Optional[StationaryRND] = StationaryRND(2 * obs_dim, hidden_dim=256, out_dim=64).to(device) if cfg.use_rnd_frontier else None

    crit_proj_mats = collect_trunk_weight_matrices(critic) if (cfg.use_simbav2_proj and cfg.proj_mode == "unit") else []
    actor_proj_mats = collect_trunk_weight_matrices(actor) if (cfg.use_simbav2_proj and cfg.proj_mode == "unit") else []
    crit_bound_caps = (
        build_bounded_row_caps(critic, min_cap=cfg.bounded_proj_min_cap)
        if (cfg.use_simbav2_proj and cfg.proj_mode == "bounded")
        else []
    )
    actor_bound_caps = (
        build_bounded_row_caps(actor, min_cap=cfg.bounded_proj_min_cap)
        if (cfg.use_simbav2_proj and cfg.proj_mode == "bounded")
        else []
    )
    enc_bound_caps = (
        build_encoder_bounded_caps(encoder, min_cap=cfg.bounded_proj_min_cap)
        if (cfg.use_enc_proj and cfg.use_simbav2_proj and cfg.proj_mode == "bounded")
        else []
    )
    if cfg.use_simbav2_proj and cfg.proj_mode == "unit":
        project_unit_row_norm(crit_proj_mats)
        project_unit_row_norm(actor_proj_mats)
        critic_targ.load_state_dict(critic.state_dict())
        actor_ema.load_state_dict(actor.state_dict())
        actor_snap.load_state_dict(actor.state_dict())

    log_alpha = nn.Parameter(torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=device))
    targ_ent_per_dim = max(
        cfg.entropy_base_per_dim + cfg.entropy_logdim_slope * math.log(float(act_dim)),
        cfg.entropy_min_per_dim,
    )

    stem_params = encoder.stem_parameters()
    stem_ids = {id(p) for p in stem_params}
    head_enc_params = [p for p in encoder.parameters() if id(p) not in stem_ids]
    if rnd_net is not None:
        head_enc_params = head_enc_params + [p for p in rnd_net.predictor.parameters() if p.requires_grad]
    all_enc_params = stem_params + head_enc_params
    crit_params = list(critic.parameters())
    actor_params = list(actor.parameters())
    frozen_for_actor = list(encoder.parameters()) + crit_params

    if cfg.use_simbav2_proj and cfg.proj_mode == "unit":
        crit_wd, actor_wd = 0.0, 0.0
    elif cfg.use_simbav2_proj and cfg.proj_mode == "bounded":
        crit_wd, actor_wd = 1e-5, 1e-5
    else:
        crit_wd, actor_wd = 1e-4, 1e-5

    enc_wd = 1e-5 if len(enc_bound_caps) > 0 else 1e-4
    use_sf_actor = cfg.opt_mode == "laprop_sf"
    if cfg.opt_mode in ("laprop", "laprop_sf"):
        opt_betas = (float(cfg.opt_beta1), float(cfg.opt_beta2))
        enc_opt: torch.optim.Optimizer = CapturableLaPropW(
            [
                {"params": stem_params, "lr": cfg.lr * cfg.enc_lr_scale, "weight_decay": enc_wd},
                {"params": head_enc_params, "lr": cfg.lr, "weight_decay": enc_wd},
            ],
            lr=cfg.lr,
            betas=opt_betas,
            eps=cfg.opt_eps,
            weight_decay=enc_wd,
            foreach=use_fe,
        )
        crit_opt: torch.optim.Optimizer = CapturableLaPropW(
            crit_params,
            lr=cfg.lr,
            betas=opt_betas,
            eps=cfg.opt_eps,
            weight_decay=crit_wd,
            foreach=use_fe,
        )
        if use_sf_actor:
            ema_unit_mats = (
                collect_trunk_weight_matrices(actor_ema)
                if (cfg.use_simbav2_proj and cfg.proj_mode == "unit")
                else []
            )
            actor_opt: torch.optim.Optimizer = CapturableDiscountedSFLaPropW(
                actor_params,
                actor_ema.parameters(),
                lr=cfg.lr * float(cfg.actor_lr_scale),
                beta_sf=cfg.sf_actor_beta,
                beta2=cfg.opt_beta2,
                inner_mom=cfg.sf_actor_inner_mom,
                eps=cfg.opt_eps,
                weight_decay=actor_wd,
                c_inf=cfg.actor_ema_tau,
                warmup_steps=cfg.sf_actor_warmup_steps,
                u_clip=cfg.sf_actor_u_clip,
                bounded_caps=actor_bound_caps if (cfg.use_simbav2_proj and cfg.proj_mode == "bounded") else None,
                unit_proj_weights=actor_proj_mats if (cfg.use_simbav2_proj and cfg.proj_mode == "unit") else None,
                ema_unit_proj_weights=ema_unit_mats if (cfg.use_simbav2_proj and cfg.proj_mode == "unit") else None,
                foreach=use_fe,
                use_ns_sf=cfg.use_ns_sf,
                ns_c_min=cfg.ns_sf_c_min,
                ns_alpha=cfg.ns_sf_alpha,
                ns_kappa_w=cfg.ns_sf_kappa_w,
                ns_dual_leash=cfg.ns_sf_dual_leash,
                ns_drift_beta=cfg.ns_sf_drift_beta,
                ns_coupled_leash=cfg.ns_sf_coupled_leash,
                ns_return_cooling=cfg.use_v11_return_cooling,
                mean_head_weights=[actor.fc_pd.weight, actor.fc_res_mean.weight],
            )
        else:
            actor_opt = CapturableLaPropW(
                actor_params,
                lr=cfg.lr * float(cfg.actor_lr_scale),
                betas=opt_betas,
                eps=cfg.opt_eps,
                weight_decay=actor_wd,
                foreach=use_fe,
            )
    else:
        enc_opt = torch.optim.AdamW(
            [
                {"params": stem_params, "lr": cfg.lr * cfg.enc_lr_scale, "weight_decay": enc_wd},
                {"params": head_enc_params, "lr": cfg.lr, "weight_decay": enc_wd},
            ],
            capturable=use_graph,
            foreach=use_fe,
        )
        crit_opt = torch.optim.AdamW(crit_params, lr=cfg.lr, weight_decay=crit_wd, capturable=use_graph, foreach=use_fe)
        actor_opt = torch.optim.AdamW(actor_params, lr=cfg.lr, weight_decay=actor_wd, capturable=use_graph, foreach=use_fe)
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.lr, capturable=use_graph, foreach=use_fe)

    enc_p_t, enc_tp_t = tuple(encoder.parameters()), tuple(enc_targ.parameters())
    crit_p_t, crit_tp_t = tuple(critic.parameters()), tuple(critic_targ.parameters())
    actor_p_t, actor_ema_p_t = tuple(actor.parameters()), tuple(actor_ema.parameters())

    recent_win_per_env = max(
        L_blk_max, H_ret, int(cfg.recent_min_per_env), (cfg.recent_window_total_steps + N_envs - 1) // N_envs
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

    # Static GPU buffers for CUDAGraph-safe sampling, scales, block cache, and running diagnostics
    idx05, idx95 = max(0, int(0.05 * (B - 1))), min(B - 1, int(0.95 * (B - 1)))
    mid_idx = B // 2
    mid_rec_idx = max(0, (int(round(B * cfg.recent_batch_frac))) // 2)
    n_sort_old_v12 = max(1, int(B - round(B * cfg.recent_batch_frac)))
    if n_sort_old_v12 < 20:
        n_sort_old_v12 = B
    idx05_old_v12 = max(0, int(0.05 * (n_sort_old_v12 - 1)))
    idx95_old_v12 = min(n_sort_old_v12 - 1, int(0.95 * (n_sort_old_v12 - 1)))
    scale_floor_t = torch.tensor(float(cfg.scale_floor), dtype=torch.float32, device=device)
    perc_scale_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    mad_2std_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    gae_res_std_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    perc_old_v12_ema = torch.zeros((), dtype=torch.float32, device=device)
    td_var_v12_ema = torch.zeros((), dtype=torch.float32, device=device)
    sigma_td_v12_ema = torch.tensor(float(cfg.scale_floor), dtype=torch.float32, device=device)
    ema_decay_gpu = torch.tensor(0.0, dtype=torch.float32, device=device)
    diag_buf = torch.zeros((17,), dtype=torch.float32, device=device)
    eff_h_sum_gpu = torch.zeros((), dtype=torch.float32, device=device)
    eff_h_cnt_gpu = torch.zeros((), dtype=torch.float32, device=device)

    ns_step_gpu = torch.zeros((), dtype=torch.float32, device=device)
    mu_vf_gpu = torch.zeros((), dtype=torch.float32, device=device)
    mu_vs_gpu = torch.zeros((), dtype=torch.float32, device=device)
    dbar_v_gpu = torch.zeros((), dtype=torch.float32, device=device)
    var_dv_gpu = torch.zeros((), dtype=torch.float32, device=device)
    mu_lf_gpu = torch.zeros((), dtype=torch.float32, device=device)
    mu_ls_gpu = torch.zeros((), dtype=torch.float32, device=device)
    dbar_l_gpu = torch.zeros((), dtype=torch.float32, device=device)
    var_dl_gpu = torch.zeros((), dtype=torch.float32, device=device)
    ns_rho_gpu = torch.ones((), dtype=torch.float32, device=device)
    live_ret_gate_gpu = torch.ones((), dtype=torch.float32, device=device)
    live_ret_rise_gpu = torch.ones((), dtype=torch.float32, device=device)
    live_ret_waves = 0
    live_ret_last_step = 0
    live_ret_vf = 0.0
    live_ret_f = 0.0
    live_ret_s = 0.0
    live_ret_var = 0.0
    live_ret_peak_f = -1e18

    base_perc_tau = float(cfg.perc_tau) if float(cfg.perc_tau) > 0.0 else float(cfg.tau)
    perc_c_ratio = base_perc_tau / max(float(cfg.actor_ema_tau), 1e-5)
    tau_perc_gpu = torch.tensor(base_perc_tau, dtype=torch.float32, device=device)
    tau_perc_list: List[torch.Tensor] = [tau_perc_gpu] * len(enc_tp_t)
    use_perc_cocool = bool(use_sf_actor and cfg.use_ns_sf and (not cfg.ablate_no_perc_cocool))

    blk_t0_gpu = torch.zeros((), dtype=torch.long, device=device)
    blk_len_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
    blk_max_j_gpu = torch.zeros((), dtype=torch.long, device=device)
    old_hi_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
    old_max_t_gpu = torch.zeros((), dtype=torch.long, device=device)
    ret_blk_t0_gpu = torch.zeros((), dtype=torch.long, device=device)
    ret_rec_span_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
    ret_rec_max_t0_gpu = torch.zeros((), dtype=torch.long, device=device)
    seq_tile_q_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
    seq_tile_q_max_gpu = torch.zeros((), dtype=torch.long, device=device)
    seq_ptr_ge16_gpu = torch.zeros((), dtype=torch.bool, device=device)

    blk_r_cum = torch.zeros((N_envs, L_blk_max), dtype=torch.float32, device=device)
    blk_disc = torch.zeros((N_envs, L_blk_max), dtype=torch.float32, device=device)
    blk_boot_t = torch.zeros((N_envs, L_blk_max), dtype=torch.long, device=device)
    blk_horizon = torch.ones((N_envs, L_blk_max), dtype=torch.float32, device=device)

    offs_h_ret = torch.arange(0, H_ret, dtype=torch.long, device=device)
    B_rec = int(round(B * cfg.recent_batch_frac))
    B_old = B - B_rec
    if cfg.seq_batch_chunks > 0:
        B_seq = int(cfg.seq_batch_chunks)
        starts_per_chunk = max(1, (B_rec + B_seq - 1) // B_seq)
    else:
        starts_per_chunk = 4
        B_seq = B_rec // starts_per_chunk
        assert B_seq * starts_per_chunk == B_rec, "B_rec must be divisible by 4 when seq_batch_chunks == 0"
    W_tile = min(max(1, int(cfg.seq_tile_width)), max(1, H_ret // 2))
    use_exact_tiling = (W_tile % starts_per_chunk == 0) and (starts_per_chunk <= W_tile)
    tile_stride = (W_tile // starts_per_chunk) if use_exact_tiling else 1
    k_fixed_base = torch.arange(0, W_tile, max(1, tile_stride), dtype=torch.long, device=device)[:starts_per_chunk]
    row_idx_seq = torch.arange(B_seq, device=device)[:, None].expand(B_seq, starts_per_chunk)
    last_col_idx = torch.full((B_seq, 1), H_ret - 1, dtype=torch.long, device=device)
    ones_b_old = torch.ones((B_old,), dtype=torch.float32, device=device)
    is_rec_batch_mask = torch.arange(B, device=device) >= B_old
    sw_phys_vec = torch.tensor([0.9 ** k for k in range(K_phys)], dtype=torch.float32, device=device)
    step_norm_val = float(sum(0.9 ** k for k in range(K_phys)))

    use_sparse_ce = bool(cfg.use_sparse_symexp_ce and val_dist.smooth_eps == 0.0)
    td_lambda_fn = compute_td_lambda_targets
    td_retrace_fn = compute_td_retrace_targets
    mve_fn = eval_mve_rollout
    if cfg.use_torch_compile and device.type == "cuda":
        try:
            td_lambda_fn = torch.compile(compute_td_lambda_targets, mode="default", dynamic=False)
            td_retrace_fn = torch.compile(compute_td_retrace_targets, mode="default", dynamic=False)
            mve_fn = torch.compile(eval_mve_rollout, mode="default", dynamic=False)
        except Exception:
            td_lambda_fn = compute_td_lambda_targets
            td_retrace_fn = compute_td_retrace_targets
            mve_fn = eval_mve_rollout

    total_updates = 0
    nan_count = 0

    def refresh_snapshot() -> None:
        enc_snap.load_state_dict(enc_targ.state_dict())
        actor_snap.load_state_dict(actor_ema.state_dict())
        obs_mean_snap.copy_(obs_mean_targ)
        obs_inv_std_snap.copy_(obs_inv_std_targ)
        delta_inv_rms_snap.copy_(delta_inv_rms_targ)

    def sync_block_scalars(blk_t0_val: int, blk_t1_val: int) -> None:
        L_cur = max(1, blk_t1_val - blk_t0_val)
        blk_t0_gpu.fill_(blk_t0_val)
        blk_len_f64_gpu.fill_(float(L_cur))
        blk_max_j_gpu.fill_(L_cur - 1)
        old_hi = blk_t0_val if blk_t0_val > 0 else max(1, buffer.ptr)
        old_hi_f64_gpu.fill_(float(old_hi))
        old_max_t_gpu.fill_(old_hi - 1)
        ret_blk_t0_gpu.fill_(max(0, blk_t1_val - H_ret))
        rec_lo = max(0, buffer.ptr - buffer.recent_window_per_env)
        if cfg.seq_include_newest:
            max_ts = max(rec_lo, buffer.ptr - 1)
            n_tiles = max(1, (buffer.ptr - rec_lo) // W_tile)
            seq_tile_q_f64_gpu.fill_(float(n_tiles))
            seq_tile_q_max_gpu.fill_(n_tiles - 1)
            seq_ptr_ge16_gpu.fill_(bool(buffer.ptr >= W_tile and use_exact_tiling))
        else:
            max_ts = max(rec_lo, buffer.ptr - H_ret)
        ret_rec_span_f64_gpu.fill_(float(max(1, max_ts - rec_lo + 1)))
        ret_rec_max_t0_gpu.fill_(max_ts)

    def encode_targ_cur_and_hist(
        raw_o_cur: torch.Tensor, raw_d_wm1: torch.Tensor, act_wm1: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        no_cur = norm_obs(raw_o_cur, obs_mean_targ, obs_inv_std_targ)
        nd = norm_delta(raw_d_wm1, delta_inv_rms_targ)
        with _amp_ctx():
            s_t, z_t = enc_targ.encode_cur_and_hist(no_cur, nd, act_wm1)
        return s_t.float(), z_t.float()

    def _eval_v_targ(s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(v_targ, mu, log_std, v_ep_diff)` under deterministic, 1-sample, M=2 pair, or M=4 quartet."""
        with _amp_ctx():
            mu_r, lstd_r = actor_ema(s)
        mu, lstd = mu_r.float(), lstd_r.float()
        if not cfg.use_v_targ_stoch:
            a_det = torch.tanh(mu)
            with _amp_ctx():
                l1, l2 = critic_targ.forward_logits(s, a_det)
            p1, p2 = F.softmax(l1.float(), dim=-1), F.softmax(l2.float(), dim=-1)
            q1 = torch.sum(p1 * val_dist.atom_values, dim=-1)
            q2 = torch.sum(p2 * val_dist.atom_values, dim=-1)
            return torch.minimum(q1, q2), mu, lstd, (q1 - q2).abs()
        if cfg.v_targ_samples <= 1:
            a_st = torch.tanh(mu + lstd.exp() * torch.randn_like(mu))
            with _amp_ctx():
                l1, l2 = critic_targ.forward_logits(s, a_st)
            p1, p2 = F.softmax(l1.float(), dim=-1), F.softmax(l2.float(), dim=-1)
            q1 = torch.sum(p1 * val_dist.atom_values, dim=-1)
            q2 = torch.sum(p2 * val_dist.atom_values, dim=-1)
            return torch.minimum(q1, q2), mu, lstd, (q1 - q2).abs()
        std_s = float(cfg.v_targ_smooth_scale) * lstd.exp()
        e1 = torch.randn_like(mu)
        if cfg.v_targ_samples == 2:
            # Antithetic pair {+e1, -e1}: exact cancellation of 1st & 3rd-order noise at 50% target critic FLOPs!
            a_cat = torch.cat([torch.tanh(mu + std_s * e1), torch.tanh(mu - std_s * e1)], dim=0)
            with _amp_ctx():
                l1, l2 = critic_targ.forward_logits(s.repeat(2, 1), a_cat)
            p1, p2 = F.softmax(l1.float(), dim=-1), F.softmax(l2.float(), dim=-1)
            q1 = torch.sum(p1 * val_dist.atom_values, dim=-1)
            q2 = torch.sum(p2 * val_dist.atom_values, dim=-1)
            q_min = torch.minimum(q1, q2)
            q_ep = (q1 - q2).abs()
            return q_min.view(2, -1).mean(dim=0), mu, lstd, q_ep.view(2, -1).mean(dim=0)
        e2 = torch.randn_like(mu)
        a_cat = torch.cat(
            [
                torch.tanh(mu + std_s * e1),
                torch.tanh(mu - std_s * e1),
                torch.tanh(mu + std_s * e2),
                torch.tanh(mu - std_s * e2),
            ],
            dim=0,
        )
        with _amp_ctx():
            l1, l2 = critic_targ.forward_logits(s.repeat(4, 1), a_cat)
        p1, p2 = F.softmax(l1.float(), dim=-1), F.softmax(l2.float(), dim=-1)
        q1 = torch.sum(p1 * val_dist.atom_values, dim=-1)
        q2 = torch.sum(p2 * val_dist.atom_values, dim=-1)
        q_min = torch.minimum(q1, q2)
        q_ep = (q1 - q2).abs()
        return q_min.view(4, -1).mean(dim=0), mu, lstd, q_ep.view(4, -1).mean(dim=0)

    scale_floor_sq = float(cfg.scale_floor) ** 2

    def _critic_step_from_targets(s_0_c: torch.Tensor, a_0_c: torch.Tensor, G_c: torch.Tensor, record_gn: bool = False):
        if use_sparse_ce:
            idx_c, whi_c = sparse_symexp_targets(G_c, val_dist)
            with _amp_ctx():
                l_stk = critic.forward_logits_stacked(s_0_c, a_0_c)
            l_stk_f = l_stk.float()
            c_loss = sparse_symexp_ce(l_stk_f, idx_c, whi_c).mean(dim=-1).sum()
            l1_f, l2_f = l_stk_f[0], l_stk_f[1]
        else:
            p_tgt_c = val_dist.encode(G_c)
            with _amp_ctx():
                l1_c, l2_c = critic.forward_logits(s_0_c, a_0_c)
            l1_f, l2_f = l1_c.float(), l2_c.float()
            c_loss = val_dist.ce_from_probs(l1_f, p_tgt_c) + val_dist.ce_from_probs(l2_f, p_tgt_c)
        crit_opt.zero_grad(set_to_none=False)
        c_loss.backward()
        tot_gn = nn.utils.clip_grad_norm_(crit_params, cfg.max_grad_norm, foreach=use_fe)
        c_gn = tot_gn.detach().float() if record_gn else torch.zeros((), dtype=torch.float32, device=device)
        crit_opt.step()
        if cfg.use_simbav2_proj:
            if cfg.proj_mode == "bounded":
                apply_bounded_row_norm(crit_bound_caps)
            else:
                project_unit_row_norm(crit_proj_mats)
        with torch.no_grad():
            torch._foreach_lerp_(crit_tp_t, crit_p_t, cfg.tau)
        return c_loss, l1_f, l2_f, c_gn

    def build_single_td1_or_polfollow_batch() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if cfg.credit_mode == "td1":
            env_idx = torch.clamp(
                (torch.rand((B,), dtype=torch.float64, device=device) * float(N_envs)).long(), 0, N_envs - 1
            )
            t_uni = torch.minimum(
                (torch.rand((B_old,), dtype=torch.float64, device=device) * buffer.ptr_f64_gpu).long(),
                buffer.max_ptr_gpu,
            )
            t_rec = torch.minimum(
                (
                    buffer.rec_lo_f64_gpu
                    + torch.rand((B_rec,), dtype=torch.float64, device=device) * buffer.rec_span_f64_gpu
                ).long(),
                buffer.max_ptr_gpu,
            )
            t_idx = torch.cat([t_uni, t_rec], dim=0)
            bo_cur, bd_wm1, ba_wm1 = buffer.extract_after_cur_and_hist(env_idx, t_idx, W)
            s_boot, _ = encode_targ_cur_and_hist(bo_cur, bd_wm1, ba_wm1)
            v_next, _, _, _ = _eval_v_targ(s_boot)
            G_tgt = buffer.rew[env_idx, t_idx] + cfg.gamma * (1.0 - buffer.term[env_idx, t_idx]) * v_next
            return env_idx, t_idx, G_tgt, torch.ones((), dtype=torch.float32, device=device)

        env_blk = torch.clamp(
            (torch.rand((B_rec,), dtype=torch.float64, device=device) * float(N_envs)).long(), 0, N_envs - 1
        )
        j_blk = torch.minimum(
            (torch.rand((B_rec,), dtype=torch.float64, device=device) * blk_len_f64_gpu).long(), blk_max_j_gpu
        )
        t_blk = j_blk + blk_t0_gpu
        r_blk, d_blk, bt_blk, h_blk = (
            blk_r_cum[env_blk, j_blk],
            blk_disc[env_blk, j_blk],
            blk_boot_t[env_blk, j_blk],
            blk_horizon[env_blk, j_blk],
        )
        env_old = torch.clamp(
            (torch.rand((B_old,), dtype=torch.float64, device=device) * float(N_envs)).long(), 0, N_envs - 1
        )
        t_old = torch.minimum(
            (torch.rand((B_old,), dtype=torch.float64, device=device) * old_hi_f64_gpu).long(), old_max_t_gpu
        )
        r_old = buffer.rew[env_old, t_old]
        d_old = cfg.gamma * (1.0 - buffer.term[env_old, t_old])
        env_idx = torch.cat([env_old, env_blk], dim=0)
        t_idx = torch.cat([t_old, t_blk], dim=0)
        boot_t = torch.cat([t_old, bt_blk], dim=0)
        r_cum = torch.cat([r_old, r_blk], dim=0)
        disc = torch.cat([d_old, d_blk], dim=0)
        eff_h = torch.cat([ones_b_old, h_blk], dim=0).mean()
        bo_cur, bd_wm1, ba_wm1 = buffer.extract_after_cur_and_hist(env_idx, boot_t, W)
        s_boot, _ = encode_targ_cur_and_hist(bo_cur, bd_wm1, ba_wm1)
        v_boot, _, _, _ = _eval_v_targ(s_boot)
        return env_idx, t_idx, r_cum + disc * v_boot, eff_h

    def run_single_update_body() -> None:
        if cfg.use_v12_divisor:
            s_base = torch.sqrt(torch.maximum(perc_old_v12_ema.pow(2), 4.0 * td_var_v12_ema) + scale_floor_sq)
        else:
            s_raw = torch.minimum(perc_scale_ema, 3.0 * mad_2std_ema)
            s_base = torch.sqrt(s_raw.pow(2) + scale_floor_sq)

        if cfg.credit_mode in ("td1", "pol_follow"):
            for _ in range(K_crit - 1):
                with torch.no_grad():
                    ec, tc, Gc, hc = build_single_td1_or_polfollow_batch()
                    eff_h_sum_gpu.add_(hc)
                    eff_h_cnt_gpu.add_(1.0)
                    oc_cur, dc_wm1, ac_wm1 = buffer.extract_cur_and_hist(ec, tc, W)
                    sc_0, _ = encode_targ_cur_and_hist(oc_cur, dc_wm1, ac_wm1)
                    ac_0 = buffer.act[ec, tc]
                _critic_step_from_targets(sc_0, ac_0, Gc, record_gn=False)
            with torch.no_grad():
                env_idx, t_idx, G_tgt, eff_h = build_single_td1_or_polfollow_batch()
                o0_cur_tg, d0_wm1_tg, a0_wm1_tg = buffer.extract_cur_and_hist(env_idx, t_idx, W)
                s_0_ctrl, z_0_targ = encode_targ_cur_and_hist(o0_cur_tg, d0_wm1_tg, a0_wm1_tg)
                v_pi_0, mu_ema_0, lstd_ema_0, v_ep_0 = _eval_v_targ(s_0_ctrl)
        else:
            # SINGLE SHARED SEQUENCE SCAN + DISJOINT GROUP-BIJECTION TILING ACROSS ALL K_crit CRITIC STEPS!
            with torch.no_grad():
                N_old_tot = K_crit * B_old
                env_old_all = torch.clamp(
                    (torch.rand((N_old_tot,), dtype=torch.float64, device=device) * float(N_envs)).long(),
                    0,
                    N_envs - 1,
                )
                t_old_all = torch.minimum(
                    (torch.rand((N_old_tot,), dtype=torch.float64, device=device) * buffer.ptr_f64_gpu).long(),
                    buffer.max_ptr_gpu,
                )

                env_seq = torch.clamp(
                    (torch.rand((B_seq,), dtype=torch.float64, device=device) * float(N_envs)).long(), 0, N_envs - 1
                )
                r_phase = torch.clamp(
                    (torch.rand((B_seq,), device=device) * float(max(1, tile_stride))).long(),
                    0,
                    max(0, tile_stride - 1),
                )
                if cfg.collection_mode == "block_mixed":
                    B_seq_blk = B_seq // 2
                    B_seq_rec = B_seq - B_seq_blk
                    ts_blk = ret_blk_t0_gpu.expand(B_seq_blk)
                    ts_rec = torch.minimum(
                        (
                            buffer.rec_lo_f64_gpu
                            + torch.rand((B_seq_rec,), dtype=torch.float64, device=device) * ret_rec_span_f64_gpu
                        ).long(),
                        ret_rec_max_t0_gpu,
                    )
                    t_start = torch.cat([ts_blk, ts_rec], dim=0)
                elif cfg.seq_include_newest and use_exact_tiling:
                    q_tile = torch.minimum(
                        (torch.rand((B_seq,), dtype=torch.float64, device=device) * seq_tile_q_f64_gpu).long(),
                        seq_tile_q_max_gpu,
                    )
                    ts_tiled = torch.clamp((buffer.max_ptr_gpu - (W_tile - 1)) - W_tile * q_tile, min=0)
                    t_start = torch.where(seq_ptr_ge16_gpu, ts_tiled, torch.zeros_like(ts_tiled))
                else:
                    t_start = torch.minimum(
                        (
                            buffer.rec_lo_f64_gpu
                            + torch.rand((B_seq,), dtype=torch.float64, device=device) * ret_rec_span_f64_gpu
                        ).long(),
                        ret_rec_max_t0_gpu,
                    )

                t_raw = t_start[:, None] + offs_h_ret[None, :]
                t_grid = torch.minimum(t_raw, buffer.max_ptr_gpu)
                at_frontier = t_raw >= buffer.max_ptr_gpu
                e_grid = env_seq[:, None].expand(B_seq, H_ret)

                ef = e_grid.reshape(-1)
                tf = t_grid.reshape(-1)
                o_seq_cur, d_seq_wm1, a_seq_wm1 = buffer.extract_cur_and_hist(ef, tf, W)
                s_f, z_f = encode_targ_cur_and_hist(o_seq_cur, d_seq_wm1, a_seq_wm1)
                s_seq_g = s_f.view(B_seq, H_ret, s_dim)
                z_seq_g = z_f.view(B_seq, H_ret, encoder.latent_dim)

                rew_g = buffer.rew[e_grid, t_grid]
                term_g = buffer.term[e_grid, t_grid]
                done_g = buffer.done[e_grid, t_grid]
                onpol_g = buffer.is_on_policy[e_grid, t_grid]
                warm_g = buffer.is_warmup[e_grid, t_grid]
                probe_g = buffer.is_macro_probe[e_grid, t_grid]

                need_mid = done_g[:, :-1] & (term_g[:, :-1] < 0.5) & (~at_frontier[:, :-1])
                mid_vals, mid_cols = torch.topk(need_mid.float(), k=2, dim=1)
                frontier_col = torch.clamp(buffer.max_ptr_gpu - t_start, 0, H_ret - 1)[:, None]
                has_mid_frontier = ((buffer.max_ptr_gpu - t_start) < (H_ret - 1)).float()[:, None]
                after_cols = torch.cat([last_col_idx, mid_cols, frontier_col], dim=1)  # [B_seq, 4]
                after_t = t_grid.gather(1, after_cols).reshape(-1)
                after_e = env_seq[:, None].expand(B_seq, 4).reshape(-1)

                # Fuse ALL after-window + uniform-current encodings AND _eval_v_targ into ONE single GPU TensorCore batch!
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

                if cfg.credit_mode == "td_lambda":
                    q_targ_g = None
                    if cfg.use_hop_cv_gae:
                        with _amp_ctx():
                            ql_stk = critic_targ.forward_logits_stacked(s_f, a_buf_f)
                        qp_stk = F.softmax(ql_stk.float(), dim=-1)
                        q_stk = torch.sum(qp_stk * val_dist.atom_values, dim=-1)
                        q_mean_g = (0.5 * (q_stk[0] + q_stk[1])).view(B_seq, H_ret)
                        q_ep_g = (q_stk[0] - q_stk[1]).abs().view(B_seq, H_ret)
                        v_mean_g = v_targ_g + 0.5 * v_ep_targ_g
                        excess_q_ep = 0.5 * F.relu(q_ep_g - v_ep_targ_g)
                        w_cv_g = s_base.pow(2) / (s_base.pow(2) + float(cfg.gae_cv_kappa) * excess_q_ep.pow(2))
                        delta_cv_g: Optional[torch.Tensor] = w_cv_g * (v_mean_g - q_mean_g)
                    else:
                        delta_cv_g = None
                else:
                    delta_cv_g = None
                    with _amp_ctx():
                        ql1, ql2 = critic_targ.forward_logits(s_f, a_buf_f)
                    qp1, qp2 = F.softmax(ql1.float(), dim=-1), F.softmax(ql2.float(), dim=-1)
                    q_targ_g = torch.minimum(
                        torch.sum(qp1 * val_dist.atom_values, dim=-1),
                        torch.sum(qp2 * val_dist.atom_values, dim=-1),
                    ).view(B_seq, H_ret)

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
                if cfg.seq_include_newest:
                    v_next_g = torch.where(at_frontier & (has_mid_frontier > 0.5), v_na[:, 3:4].expand_as(v_next_g), v_next_g)
                    v_ep_next_g = torch.where(
                        at_frontier & (has_mid_frontier > 0.5), v_ep_na[:, 3:4].expand_as(v_ep_next_g), v_ep_next_g
                    )
                    done_scan = done_g | at_frontier
                else:
                    done_scan = done_g

                is_fresh_onpol = (
                    onpol_g & (t_grid >= blk_t0_gpu)
                    if cfg.collection_mode == "block_mixed"
                    else torch.zeros_like(onpol_g)
                )
                hard_cut = warm_g if cfg.ablate_no_probe_cut else (warm_g | probe_g)
                if cfg.retrace_c_mode == "pol_only":
                    c_trace = torch.where(is_fresh_onpol, cfg.retrace_onpol_lam, 0.0)
                elif cfg.retrace_c_mode == "exact_is":
                    lp_pi_sum, _ = tanh_gaussian_logp(a_buf_f, mu_f, lstd_f)
                    lp_beh_sum = buffer.beh_logp[ef, tf]
                    rho = torch.clamp(
                        torch.exp(torch.clamp(lp_pi_sum - lp_beh_sum, min=-20.0, max=0.0)), max=1.0
                    ).view(B_seq, H_ret)
                    c_expl = torch.where(hard_cut, 0.0, cfg.retrace_expl_lam * rho)
                    c_trace = torch.where(is_fresh_onpol, cfg.retrace_onpol_lam, c_expl)
                else:
                    if cfg.use_hop_cv_gae or cfg.use_adaptive_lam:
                        std_f = torch.clamp(
                            lstd_f.exp(), min=max(cfg.min_expl_std, cfg.retrace_std_floor), max=0.85
                        )
                    else:
                        std_f = torch.clamp(lstd_f.exp(), min=max(cfg.min_expl_std, cfg.retrace_std_floor))
                    rms_dev = torch.sqrt(((a_buf_f - a_det_f) / std_f).pow(2).mean(dim=-1) + 1e-8).view(B_seq, H_ret)
                    dev_eff = F.relu(rms_dev - float(cfg.retrace_excess_thr)) if cfg.retrace_excess_mode else rms_dev
                    if cfg.use_adaptive_lam:
                        u_ep = v_ep_targ_g / s_base
                        lam_ceil = float(cfg.adaptive_lam_base) + (
                            float(cfg.adaptive_lam_max) - float(cfg.adaptive_lam_base)
                        ) * (u_ep / (u_ep + float(cfg.adaptive_lam_ep_scale)))
                    else:
                        lam_ceil = cfg.retrace_expl_lam
                    c_expl = torch.where(hard_cut, 0.0, lam_ceil * torch.exp(-cfg.retrace_kappa * dev_eff))
                    c_trace = torch.where(is_fresh_onpol, cfg.retrace_onpol_lam, c_expl)

                if cfg.credit_mode == "td_lambda":
                    if cfg.use_asym_probe_trace:
                        intra_p = probe_g[:, :-1] & probe_g[:, 1:] & (~warm_g[:, :-1]) & (~warm_g[:, 1:])
                        if cfg.use_v11_saddle_and_probes:
                            p_margin = torch.minimum(
                                float(cfg.probe_trace_margin) * s_base,
                                2.0 * torch.maximum(gae_res_std_ema, scale_floor_t),
                            )
                            eta_p = v_ep_next_g + p_margin
                        else:
                            eta_p = v_ep_next_g + float(cfg.probe_trace_margin) * s_base
                        if cfg.probe_lam_neg > 0.0:
                            G_seq, eff_h_seq = td_lambda_fn(
                                rew_g,
                                term_g,
                                done_scan,
                                v_next_g,
                                c_trace,
                                cfg.gamma,
                                intra_p,
                                eta_p,
                                float(cfg.probe_trace_lam),
                                delta_cv_g,
                                float(cfg.probe_lam_neg),
                            )
                        elif delta_cv_g is not None:
                            G_seq, eff_h_seq = td_lambda_fn(
                                rew_g,
                                term_g,
                                done_scan,
                                v_next_g,
                                c_trace,
                                cfg.gamma,
                                intra_p,
                                eta_p,
                                float(cfg.probe_trace_lam),
                                delta_cv_g,
                            )
                        else:
                            G_seq, eff_h_seq = td_lambda_fn(
                                rew_g,
                                term_g,
                                done_scan,
                                v_next_g,
                                c_trace,
                                cfg.gamma,
                                intra_p,
                                eta_p,
                                float(cfg.probe_trace_lam),
                            )
                    elif delta_cv_g is not None:
                        G_seq, eff_h_seq = td_lambda_fn(
                            rew_g, term_g, done_scan, v_next_g, c_trace, cfg.gamma, None, None, 0.0, delta_cv_g
                        )
                    else:
                        G_seq, eff_h_seq = td_lambda_fn(rew_g, term_g, done_scan, v_next_g, c_trace, cfg.gamma)
                else:
                    assert q_targ_g is not None
                    G_seq, eff_h_seq = td_retrace_fn(
                        rew_g, term_g, done_scan, q_targ_g, v_next_g, c_trace, cfg.gamma
                    )

            def _slice_critic_step(c_idx: int):
                if tile_stride == 4:
                    shift_c = 2 * (c_idx % 2) + ((c_idx // 2) % 2)
                else:
                    shift_c = c_idx % max(1, tile_stride)
                phase_c = torch.remainder(r_phase + shift_c, max(1, tile_stride))[:, None]
                if cfg.collection_mode == "block_mixed":
                    B_seq_blk = B_seq // 2
                    B_seq_rec = B_seq - B_seq_blk
                    avail_all = torch.clamp(buffer.max_ptr_gpu - t_start + 1, min=1, max=H_ret).float()[:, None]
                    avail_blk = avail_all[:B_seq_blk]
                    avail_rec = torch.clamp(avail_all[B_seq_blk:], max=float(min(W_tile, H_ret)))
                    k_blk = torch.clamp(
                        (torch.rand((B_seq_blk, starts_per_chunk), device=device) * avail_blk).long(), 0, H_ret - 1
                    )
                    k_rec = torch.clamp(
                        (torch.rand((B_seq_rec, starts_per_chunk), device=device) * avail_rec).long(),
                        0,
                        min(W_tile - 1, H_ret - 1),
                    )
                    k_pick = torch.cat([k_blk, k_rec], dim=0)
                elif cfg.seq_include_newest:
                    if starts_per_chunk == 1:
                        k_pick = torch.zeros((B_seq, 1), dtype=torch.long, device=device)
                    elif use_exact_tiling:
                        k_tiled = phase_c + k_fixed_base[None, :]
                        avail_span = torch.clamp(
                            buffer.max_ptr_gpu - t_start + 1, min=1, max=min(W_tile, H_ret)
                        ).float()[:, None]
                        k_fb = torch.clamp(
                            (torch.rand((B_seq, starts_per_chunk), device=device) * avail_span).long(),
                            0,
                            min(W_tile - 1, H_ret - 1),
                        )
                        k_pick = torch.where(seq_ptr_ge16_gpu, k_tiled, k_fb)
                    else:
                        avail_span = torch.clamp(
                            buffer.max_ptr_gpu - t_start + 1, min=1, max=min(W_tile, H_ret)
                        ).float()[:, None]
                        k_pick = torch.clamp(
                            (torch.rand((B_seq, starts_per_chunk), device=device) * avail_span).long(),
                            0,
                            min(W_tile - 1, H_ret - 1),
                        )
                else:
                    k_pick = torch.clamp(
                        (torch.rand((B_seq, starts_per_chunk), device=device) * float(W_tile)).long(),
                        0,
                        min(W_tile - 1, H_ret - 1),
                    )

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
                mu_ema_0 = torch.cat([mu_old_last, mu_rec_last], dim=0)
                lstd_ema_0 = torch.cat([lstd_old_last, lstd_rec_last], dim=0)

        with torch.no_grad():
            wm = buffer.extract_world_model_fast(env_idx, t_idx, W, K_phys)
            o_0_raw, o_fut_raw = wm["o_0"], wm["o_fut"]
            seq_raw_d, seq_act = wm["seq_raw_d"], wm["seq_act"]
            valid_phys, fut_rew, fut_term = wm["valid_phys"], wm["fut_rew"], wm["fut_term"]

            o_0_on = norm_obs(o_0_raw, obs_mean_gpu, obs_inv_std_gpu)
            o_fut_on = norm_obs(o_fut_raw, obs_mean_gpu, obs_inv_std_gpu)
            norm_seq_d_on = norm_delta(seq_raw_d, delta_inv_rms_gpu)
            d_0_on = norm_seq_d_on[:, W - 2]
            d_fut_on = norm_seq_d_on[:, W - 1 : W - 1 + K_phys]
            a_prev1_0, a_prev2_0, a_0 = seq_act[:, W - 2], seq_act[:, W - 3], seq_act[:, W - 1]
            u_0_on = encoder.build_u(o_0_on, d_0_on, a_prev1_0, a_prev2_0)

            o_fut_tg = norm_obs(o_fut_raw, obs_mean_targ, obs_inv_std_targ)
            norm_seq_d_tg = norm_delta(seq_raw_d, delta_inv_rms_targ)
            d_fut_tg = norm_seq_d_tg[:, W - 1 : W - 1 + K_phys]
            u_fut_tg = encoder.build_u(
                o_fut_tg, d_fut_tg, seq_act[:, W - 1 : W - 1 + K_phys], seq_act[:, W - 2 : W - 2 + K_phys]
            )
            with _amp_ctx():
                h_hist_seq_targ = enc_targ.encode_history_seq(norm_seq_d_tg, seq_act)
                z_fut_targ_r, _, _ = enc_targ.encode_z_from_u_and_hist(u_fut_tg, h_hist_seq_targ[:, 1:])
            z_fut_targ = z_fut_targ_r.float()

            a_det_ema_0 = torch.tanh(mu_ema_0)
            is_clean_rec_0 = (
                is_rec_batch_mask
                & (~buffer.is_warmup[env_idx, t_idx])
                & (~buffer.is_macro_probe[env_idx, t_idx])
            )
            if use_sparse_ce:
                v_idx_0, v_whi_0 = sparse_symexp_targets(v_pi_0, val_dist)
                r_idx_fut, r_whi_fut = sparse_symexp_targets(fut_rew, rew_dist)
                p_v_pi_0 = None
            else:
                v_idx_0, v_whi_0, r_idx_fut, r_whi_fut = None, None, None, None
                p_v_pi_0 = val_dist.encode(v_pi_0)

        # 1. Final Critic update (stationary s_0_ctrl -> 0 grad into encoder!)
        crit_loss, l1_m, l2_m, c_gn_t = _critic_step_from_targets(s_0_ctrl, a_0, G_tgt, record_gn=True)
        with torch.no_grad():
            q1_on_pre = val_dist.decode(l1_m.detach())
            q2_on_pre = val_dist.decode(l2_m.detach())
            q_on_pre = torch.minimum(q1_on_pre, q2_on_pre)
            q_on_mean_pre = 0.5 * (q1_on_pre + q2_on_pre)
            q_pred_mean = q_on_mean_pre.mean()

        # 2. World Model + Detached On-Policy V_lat (& Pure-Latent pi_lat + Stationary RND) update
        with _amp_ctx():
            h_hist_seq_on = encoder.encode_history_seq(norm_seq_d_on[:, : W - 1], seq_act[:, : W - 1])
            z_0_on, _, _ = encoder.encode_z_from_u_and_hist(u_0_on, h_hist_seq_on[:, 0])

            M = encoder.ensemble_size
            if cfg.use_ema_target_rms and not encoder.use_pure_latent_mve:
                o_0_tg_k = norm_obs(o_0_raw, obs_mean_targ, obs_inv_std_targ)
                d_0_tg_k = norm_seq_d_tg[:, W - 2]
                kin_0_tgt = torch.cat([o_0_tg_k, d_0_tg_k], dim=-1)
                kin_fut_tgt_src = torch.cat([o_fut_tg, d_fut_tg], dim=-1)
            else:
                kin_0_tgt = torch.cat([o_0_on, d_0_on], dim=-1)
                kin_fut_tgt_src = torch.cat([o_fut_on, d_fut_on], dim=-1)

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

            # Vectorized 3-step WM losses (collapses 1,400+ unrolled Python loop ops into 4 stacked TensorCore/elementwise passes!)
            z_pred_stack = torch.stack(z_pred_list, dim=0)  # [K_phys, M, B, latent_dim]
            r_log_stack = torch.stack(r_log_list, dim=1)    # [M, K_phys, B, num_bins]
            c_log_stack = torch.stack(c_log_list, dim=0)    # [K_phys, M, B]

            if K_phys > 1:
                alive_all = torch.cat(
                    [torch.ones((B, 1), dtype=torch.float32, device=device), torch.cumprod(1.0 - fut_term[:, :-1], dim=1)],
                    dim=1,
                )
            else:
                alive_all = torch.ones((B, 1), dtype=torch.float32, device=device)
            mask_all = (valid_phys * alive_all).transpose(0, 1)  # [K_phys, B]
            msum_all = mask_all.sum(dim=1) + 1e-6                # [K_phys]
            nt_all = mask_all * (1.0 - fut_term.transpose(0, 1)) # [K_phys, B]
            ntsum_all = nt_all.sum(dim=1) + 1e-6                 # [K_phys]
            step_norm = step_norm_val

            if use_sparse_ce:
                assert r_idx_fut is not None and r_whi_fut is not None
                ce_r_all = sparse_symexp_ce(r_log_stack, r_idx_fut.transpose(0, 1), r_whi_fut.transpose(0, 1))  # [M, K, B]
                rew_loss = (sw_phys_vec * ((ce_r_all * mask_all.unsqueeze(0)).sum(dim=(0, 2)) / (M * msum_all))).sum()
            else:
                rew_loss = torch.zeros((), dtype=torch.float32, device=device)
                for k in range(K_phys):
                    ce_rk = -torch.sum(
                        rew_dist.encode(fut_rew[:, k]).unsqueeze(0) * F.log_softmax(r_log_list[k].float(), dim=-1), dim=-1
                    )
                    rew_loss = rew_loss + (0.9 ** k) * (ce_rk * mask_all[k].unsqueeze(0)).sum() / (M * msum_all[k])

            bce_all = F.binary_cross_entropy_with_logits(
                c_log_stack.float(), (1.0 - fut_term.transpose(0, 1)).unsqueeze(1).expand(K_phys, M, B), reduction="none"
            )
            cont_loss = (sw_phys_vec * ((bce_all * mask_all.unsqueeze(1)).sum(dim=(1, 2)) / (M * msum_all))).sum()

            sq_lat_all = (z_pred_stack.float() - z_fut_targ.transpose(0, 1).unsqueeze(1)).pow(2).mean(dim=-1)
            lat_loss = (sw_phys_vec * ((sq_lat_all * nt_all.unsqueeze(1)).sum(dim=(1, 2)) / (M * ntsum_all))).sum()

            # Single stacked kin_decoder call across z_0_on + all K_phys steps (prioritizes predictive Kalman denoising in v5/v6)!
            w_k0 = float(cfg.kin_cur_weight)
            kin_loss = w_k0 * F.smooth_l1_loss(encoder.kin_decoder(z_0_on).float(), kin_0_tgt)
            kin_pred_stack = encoder.kin_decoder(z_pred_stack).float()
            kin_fut_tgt_k = kin_fut_tgt_src.transpose(0, 1).unsqueeze(1).expand(K_phys, M, B, -1)
            kin_err_all = F.smooth_l1_loss(kin_pred_stack, kin_fut_tgt_k, reduction="none").mean(dim=-1)
            kin_loss = kin_loss + (sw_phys_vec * ((kin_err_all * nt_all.unsqueeze(1)).sum(dim=(1, 2)) / (M * ntsum_all))).sum()

            z_for_lat = z_0_targ if (encoder.use_pure_latent_mve or cfg.use_ema_target_rms) else z_0_on.detach()
            if use_sparse_ce and encoder.v_ctrl_batched is not None:
                assert v_idx_0 is not None and v_whi_0 is not None
                vcl_stk = encoder.v_ctrl_batched.forward_logits_stacked(z_for_lat)
                vcl_stk_f = vcl_stk.float()
                ce_v_ctrl = sparse_symexp_ce(vcl_stk_f, v_idx_0, v_whi_0).mean(dim=-1).sum()
                vcl1_det, vcl2_det = vcl_stk_f[0].detach(), vcl_stk_f[1].detach()
            else:
                assert p_v_pi_0 is not None
                vcl1, vcl2 = encoder.predict_v_ctrl_logits(z_for_lat)
                vcl1_f, vcl2_f = vcl1.float(), vcl2.float()
                ce_v_ctrl = val_dist.ce_from_probs(vcl1_f, p_v_pi_0) + val_dist.ce_from_probs(vcl2_f, p_v_pi_0)
                vcl1_det, vcl2_det = vcl1_f.detach(), vcl2_f.detach()
            pi_lat_loss = (
                F.mse_loss(encoder.predict_pi_lat_action(z_0_targ).float(), a_det_ema_0)
                if encoder.use_pure_latent_mve
                else torch.zeros((), dtype=torch.float32, device=device)
            )
            rnd_loss = (
                rnd_net.novelty_error(kin_0_tgt).float().mean()
                if rnd_net is not None
                else torch.zeros((), dtype=torch.float32, device=device)
            )
            z0_tether_loss = (
                float(cfg.z0_tether_coef) * F.mse_loss(z_0_on.float(), z_0_targ)
                if cfg.z0_tether_coef > 0.0
                else torch.zeros((), dtype=torch.float32, device=device)
            )

        enc_total_loss = (
            1.8 * (kin_loss / (w_k0 + step_norm))
            + 1.5 * (lat_loss / step_norm)
            + 1.0 * (rew_loss / step_norm)
            + 0.5 * (cont_loss / step_norm)
            + 0.5 * ce_v_ctrl
            + 1.0 * pi_lat_loss
            + 0.5 * rnd_loss
            + z0_tether_loss
        )
        enc_opt.zero_grad(set_to_none=False)
        enc_total_loss.backward()
        e_gn_t = nn.utils.clip_grad_norm_(all_enc_params, cfg.max_grad_norm, foreach=use_fe).detach().float()
        enc_opt.step()
        if enc_bound_caps:
            apply_bounded_row_norm(enc_bound_caps)
        if not use_perc_cocool:
            with torch.no_grad():
                torch._foreach_lerp_(enc_tp_t, enc_p_t, base_perc_tau)
                if cfg.use_ema_target_rms:
                    obs_mean_targ.lerp_(obs_mean_gpu, base_perc_tau)
                    obs_var_targ.lerp_(obs_var_gpu, base_perc_tau)
                    delta_sq_targ.lerp_(delta_sq_gpu, base_perc_tau)
                    obs_inv_std_targ.copy_(torch.rsqrt(obs_var_targ + 1e-8))
                    delta_inv_rms_targ.copy_(torch.rsqrt(delta_sq_targ + 1e-6))

        # 3. Actor update (pure extrinsic value + confidence-weighted MVE + SAC entropy + EMA proximal anchor!)
        for p in frozen_for_actor:
            p.requires_grad_(False)

        with _amp_ctx():
            pi_stoch, pi_det, mean_lp, lstd, mu_pi = actor.sample_with_centerline(s_0_ctrl)
            s_2b = torch.cat([s_0_ctrl, s_0_ctrl], dim=0)
            a_2b = torch.cat([pi_stoch, pi_det], dim=0)
            ev_act_q = critic.evaluate(s_2b, a_2b, val_dist, s_base)
            q_dir_2b = ev_act_q["q_actor"]

            if cfg.use_mve_rollout:
                if cfg.mve_on_centerline:
                    q_phys_2b, var_phys_2b = mve_fn(
                        encoder,
                        actor_ema,
                        val_dist,
                        rew_dist,
                        torch.cat([z_0_targ, z_0_targ], dim=0),
                        a_2b,
                        torch.cat([a_prev1_0, a_prev1_0], dim=0),
                        s_base,
                        cfg.gamma,
                        K_phys,
                    )
                    with torch.no_grad():
                        sig_q_sq = ev_act_q["ens_var"].detach() + 2e-4
                        sig_p_sq = var_phys_2b.detach() + 2e-4
                        lam_2b = torch.clamp(sig_q_sq / (sig_q_sq + sig_p_sq), max=cfg.mve_lam_max)
                        lam_mean_t = lam_2b.mean()
                    j_2b = (1.0 - lam_2b) * q_dir_2b + lam_2b * q_phys_2b
                    j_stoch, j_det = j_2b.chunk(2, dim=0)
                else:
                    q_dir_stoch, q_dir_det_act = q_dir_2b.chunk(2, dim=0)
                    q_phys_st, var_phys_st = mve_fn(
                        encoder,
                        actor_ema,
                        val_dist,
                        rew_dist,
                        z_0_targ,
                        pi_stoch,
                        a_prev1_0,
                        s_base,
                        cfg.gamma,
                        K_phys,
                    )
                    with torch.no_grad():
                        sig_q_st = ev_act_q["ens_var"][:B].detach() + 2e-4
                        sig_p_st = var_phys_st.detach() + 2e-4
                        lam_st = torch.clamp(sig_q_st / (sig_q_st + sig_p_st), max=cfg.mve_lam_max)
                        lam_mean_t = lam_st.mean()
                    j_stoch = (1.0 - lam_st) * q_dir_stoch + lam_st * q_phys_st
                    j_det = q_dir_det_act
            else:
                j_stoch, j_det = q_dir_2b.chunk(2, dim=0)
                lam_mean_t = torch.zeros((), dtype=torch.float32, device=device)

        w_det = float(cfg.det_centerline_weight)
        j_combined = (1.0 - w_det) * j_stoch + w_det * j_det

        with torch.no_grad():
            j_d = j_combined.detach()
            sj, _ = torch.sort(j_d)
            b_p95 = torch.clamp(sj[idx95] - sj[idx05], min=0.0)
            j_med = sj[mid_idx]
            b_mad = torch.clamp(2.0 * NORMAL_MAD_TO_STD * torch.sort((j_d - j_med).abs()).values[mid_idx], min=0.0)
            if B_rec > 0:
                r_fit_rec = (G_tgt[B_old:] - q_on_mean_pre[B_old:]).detach()
                r_med = torch.sort(r_fit_rec).values[mid_rec_idx]
                b_res_std = torch.clamp(
                    NORMAL_MAD_TO_STD * torch.sort((r_fit_rec - r_med).abs()).values[mid_rec_idx],
                    min=0.0,
                )
            else:
                b_res_std = b_mad
            perc_scale_ema.mul_(ema_decay_gpu).add_((1.0 - ema_decay_gpu) * b_p95)
            mad_2std_ema.mul_(ema_decay_gpu).add_((1.0 - ema_decay_gpu) * b_mad)
            gae_res_std_ema.mul_(ema_decay_gpu).add_((1.0 - ema_decay_gpu) * b_res_std)
            s_raw_a = torch.minimum(perc_scale_ema, 3.0 * mad_2std_ema)
            denom_v11 = torch.sqrt(s_raw_a.pow(2) + scale_floor_sq)
            if cfg.use_v12_divisor or cfg.use_v12_actor_denom_only:
                r_td_v12 = (G_tgt[B_old:] - q_on_mean_pre[B_old:]).detach() if B_rec > 0 else (G_tgt - q_on_mean_pre).detach()
                r_td_fl_v12 = torch.where(
                    ema_decay_gpu > 0.5,
                    -3.0 * sigma_td_v12_ema,
                    torch.full_like(sigma_td_v12_ema, -1e9),
                )
                td_var_v12_ema.mul_(ema_decay_gpu).add_(
                    (1.0 - ema_decay_gpu) * torch.maximum(r_td_v12, r_td_fl_v12).pow(2).mean()
                )
                sigma_td_v12_ema.copy_(torch.sqrt(td_var_v12_ema + scale_floor_sq))
                j_old_v12 = j_d[:B_old] if B_old >= 20 else j_d
                sj_old_v12, _ = torch.sort(j_old_v12)
                b_p95_old_v12 = torch.clamp(sj_old_v12[idx95_old_v12] - sj_old_v12[idx05_old_v12], min=0.0)
                perc_old_v12_ema.mul_(ema_decay_gpu).add_((1.0 - ema_decay_gpu) * b_p95_old_v12)
                ema_decay_gpu.fill_(0.99)
                denom_v12 = torch.sqrt(torch.maximum(perc_old_v12_ema.pow(2), 4.0 * td_var_v12_ema) + scale_floor_sq)
                denom_aux = denom_v12 if cfg.use_v12_divisor else denom_v11
                denom = denom_v12
            else:
                ema_decay_gpu.fill_(0.99)
                denom_aux = denom_v11
                denom = denom_v11

        alpha = log_alpha.exp().detach()
        prox_act_drift = (pi_det - a_det_ema_0).pow(2).mean(dim=-1)
        if cfg.use_v11_return_cooling:
            prox_drift = prox_act_drift + 0.10 * (lstd.float() - lstd_ema_0).pow(2).mean(dim=-1)
        else:
            prox_drift = prox_act_drift
        use_agpi = cfg.agpi_coef > 0.0
        use_gae_qprop = (cfg.gae_qprop_coef > 0.0) and (B_rec > 0)
        if use_agpi or use_gae_qprop:
            with torch.no_grad():
                q_dir_det = ev_act_q["q_min"].chunk(2, dim=0)[1].detach()
                q_dir_actor_det = ev_act_q["q_actor"].chunk(2, dim=0)[1].detach()
                sigma_gae = torch.maximum(
                    torch.maximum(gae_res_std_ema, 0.5 * v_ep_0),
                    torch.maximum(0.008 * v_pi_0.abs(), scale_floor_t),
                )
                if use_agpi:
                    with _amp_ctx():
                        bl1_t, bl2_t = critic_targ.forward_logits(s_0_ctrl, a_0)
                    bq1_t, bq2_t = val_dist.decode(bl1_t.float()), val_dist.decode(bl2_t.float())
                    q_targ_min = torch.minimum(bq1_t, bq2_t)
                    q_targ_pess = q_targ_min - 0.5 * (bq1_t - bq2_t).abs()
                    q_buf_cons = torch.minimum(q_on_pre, q_targ_pess)
                    exact_g = is_rec_batch_mask | (fut_term[:, 0] > 0.5)
                    q_pi_base = torch.maximum(v_pi_0, q_dir_det)
                    if cfg.use_v11_saddle_and_probes:
                        q_buf_4min = torch.minimum(q_on_pre, q_targ_min)
                        q_buf_ver = torch.where(exact_g, torch.minimum(q_buf_4min, G_tgt), torch.minimum(q_buf_cons, G_tgt))
                        agpi_scale = torch.minimum(
                            denom_aux,
                            torch.maximum(24.0 * sigma_gae, 8.0 * v_ep_0 + scale_floor_t),
                        )
                    else:
                        q_buf_ver = torch.where(exact_g, torch.minimum(q_buf_cons, G_tgt), q_buf_cons)
                        agpi_scale = denom_aux
                    w_agpi = torch.clamp(
                        ((q_buf_ver - q_pi_base) / agpi_scale - float(cfg.agpi_delta_gate))
                        / float(max(cfg.agpi_ramp, 1e-3)),
                        0.0,
                        1.0,
                    )
                else:
                    w_agpi = torch.zeros_like(v_pi_0)

                if use_gae_qprop:
                    std_ema_0 = torch.clamp(
                        lstd_ema_0.exp(), min=max(cfg.min_expl_std, cfg.retrace_std_floor), max=0.85
                    )
                    rms_dev_0 = torch.sqrt(((a_0 - a_det_ema_0) / std_ema_0).pow(2).mean(dim=-1) + 1e-8)
                    q_pi_base_gae = torch.maximum(v_pi_0 + 0.5 * v_ep_0, q_dir_actor_det)
                    adv_gae = G_tgt - q_pi_base_gae
                    if cfg.use_v11_saddle_and_probes:
                        is_rec_valid_0 = is_rec_batch_mask & (~buffer.is_warmup[env_idx, t_idx])
                        is_probe_0 = buffer.is_macro_probe[env_idx, t_idx]
                        dev_w_0 = torch.exp(
                            -float(cfg.gae_act_kappa) * F.relu(rms_dev_0 - float(cfg.gae_act_excess_thr))
                        )
                        rho_gae_0 = is_rec_valid_0.float() * torch.where(
                            is_probe_0,
                            torch.clamp(torch.maximum(dev_w_0, torch.full_like(dev_w_0, 0.25)), max=0.35),
                            dev_w_0,
                        )
                        eta_gae = 2.75 * sigma_gae
                        s_gae = 3.0 * sigma_gae
                    else:
                        rho_gae_0 = is_clean_rec_0.float() * torch.exp(
                            -float(cfg.gae_act_kappa) * F.relu(rms_dev_0 - float(cfg.gae_act_excess_thr))
                        )
                        eta_gae = torch.maximum(
                            float(cfg.gae_res_sigma_gate) * gae_res_std_ema,
                            float(cfg.gae_denom_gate) * denom_aux,
                        )
                        s_gae = torch.maximum(
                            torch.maximum(2.0 * gae_res_std_ema, float(cfg.gae_scale_denom_frac) * denom_aux),
                            scale_floor_t,
                        )
                    w_gae = rho_gae_0 * torch.tanh(F.relu(adv_gae - eta_gae) / s_gae)
                else:
                    w_gae = torch.zeros_like(v_pi_0)

                c_breg_max = max(float(cfg.agpi_coef), float(cfg.gae_qprop_coef))
                breg_coef_vec = torch.clamp(
                    float(cfg.gae_qprop_coef) * w_gae + float(cfg.agpi_coef) * w_agpi,
                    0.0,
                    c_breg_max,
                )
                w_relax = torch.clamp(w_gae + w_agpi, 0.0, 1.0)
                p_b_tgt = 0.5 * (torch.clamp(a_0, -0.98, 0.98) + 1.0)
                w_gae_mean_t = w_gae[B_old:].mean() if B_rec > 0 else w_gae.mean()
                w_agpi_mean_t = w_agpi.mean()

            agpi_breg = F.binary_cross_entropy_with_logits(2.0 * mu_pi.float(), p_b_tgt, reduction="none").mean(dim=-1)
            agpi_term = breg_coef_vec * agpi_breg
            prox_base_vec = float(cfg.actor_prox_coef) * (1.0 - w_relax) * prox_drift
        else:
            agpi_term = torch.zeros_like(prox_drift)
            prox_base_vec = float(cfg.actor_prox_coef) * prox_drift
            w_gae_mean_t = torch.zeros((), dtype=torch.float32, device=device)
            w_agpi_mean_t = torch.zeros((), dtype=torch.float32, device=device)

        if use_sf_actor and cfg.use_ns_sf and isinstance(actor_opt, CapturableDiscountedSFLaPropW):
            with torch.no_grad():
                ns_step_gpu.add_(1.0)
                v_obs = q_pred_mean.detach().float()
                l_obs = crit_loss.detach().float()
                is_first_ns = ns_step_gpu <= 1.5
                bf_ns, bs_ns = 0.005, 0.0002
                mu_vf_p = torch.where(is_first_ns, v_obs, mu_vf_gpu)
                mu_vs_p = torch.where(is_first_ns, v_obs, mu_vs_gpu)
                mu_lf_p = torch.where(is_first_ns, l_obs, mu_lf_gpu)
                mu_ls_p = torch.where(is_first_ns, l_obs, mu_ls_gpu)
                mu_vf_gpu.copy_((1.0 - bf_ns) * mu_vf_p + bf_ns * v_obs)
                mu_vs_gpu.copy_((1.0 - bs_ns) * mu_vs_p + bs_ns * v_obs)
                dv_ns = mu_vf_gpu - mu_vs_gpu
                dbar_v_p = torch.where(is_first_ns, torch.zeros_like(dv_ns), dbar_v_gpu)
                dbar_v_gpu.copy_((1.0 - bs_ns) * dbar_v_p + bs_ns * dv_ns)
                var_dv_gpu.copy_(
                    torch.where(
                        is_first_ns,
                        torch.zeros_like(dv_ns),
                        (1.0 - bs_ns) * var_dv_gpu + bs_ns * (dv_ns - dbar_v_gpu).pow(2),
                    )
                )
                mu_lf_gpu.copy_((1.0 - bf_ns) * mu_lf_p + bf_ns * l_obs)
                mu_ls_gpu.copy_((1.0 - bs_ns) * mu_ls_p + bs_ns * l_obs)
                dl_ns = mu_lf_gpu - mu_ls_gpu
                dbar_l_p = torch.where(is_first_ns, torch.zeros_like(dl_ns), dbar_l_gpu)
                dbar_l_gpu.copy_((1.0 - bs_ns) * dbar_l_p + bs_ns * dl_ns)
                var_dl_gpu.copy_(
                    torch.where(
                        is_first_ns,
                        torch.zeros_like(dl_ns),
                        (1.0 - bs_ns) * var_dl_gpu + bs_ns * (dl_ns - dbar_l_gpu).pow(2),
                    )
                )
                if cfg.use_v11_return_cooling:
                    g_ext = live_ret_rise_gpu
                elif cfg.use_centered_live_ns_gate:
                    zv_pos = F.relu(dv_ns - dbar_v_gpu) / torch.sqrt(
                        var_dv_gpu + (0.025 * mu_vs_gpu.abs() + 0.10).pow(2)
                    )
                    z_gate = 1.8 + 0.25 * torch.sqrt(
                        torch.log1p(torch.clamp(actor_opt.excess_horizon_f32, min=0.0) / 2000.0)
                    )
                    rho_bell = live_ret_gate_gpu * torch.clamp((zv_pos - z_gate) / 1.2, 0.0, 1.0)
                    g_pre = torch.clamp(live_ret_gate_gpu, min=0.25) * torch.clamp(
                        (w_gae_mean_t + w_agpi_mean_t) / 0.03, 0.0, 1.0
                    )
                    g_ext = torch.maximum(rho_bell, g_pre)
                else:
                    zv_pos = F.relu(dv_ns) / torch.sqrt(var_dv_gpu + (0.025 * mu_vs_gpu.abs() + 0.10).pow(2))
                    zl_pos = F.relu(dl_ns) / torch.sqrt(var_dl_gpu + (0.06 * mu_ls_gpu.abs() + 0.03).pow(2))
                    z_gate = 1.8 + 0.25 * torch.sqrt(
                        torch.log1p(torch.clamp(actor_opt.excess_horizon_f32, min=0.0) / 2000.0)
                    )
                    rho_bell = torch.clamp((torch.maximum(zv_pos, zl_pos) - z_gate) / 1.2, 0.0, 1.0)
                    g_pre = torch.clamp((w_gae_mean_t + w_agpi_mean_t) / 0.03, 0.0, 1.0)
                    g_ext = torch.maximum(rho_bell, g_pre)
                actor_opt.set_ns_gate(g_ext)
                ns_rho_gpu.copy_(torch.maximum(g_ext, actor_opt._drift_gate_t))

        if use_sf_actor and cfg.prox_dual_scale:
            full_dual_mult = 1.0 / max(1e-3, 1.0 - float(cfg.sf_actor_beta))
            if cfg.use_ns_sf:
                prox_mult_t = 1.0 + (full_dual_mult - 1.0) * (1.0 - 0.5 * ns_rho_gpu)
                prox_term = prox_mult_t * prox_base_vec
            else:
                prox_term = full_dual_mult * prox_base_vec
        else:
            prox_term = prox_base_vec

        actor_loss = -(
            (j_combined - j_combined.detach().mean()) / denom
            - alpha * mean_lp
            - prox_term
            - agpi_term
        ).mean()
        actor_opt.zero_grad(set_to_none=False)
        actor_loss.backward()
        a_gn_t = nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=use_fe).detach().float()
        actor_opt.step()
        if (not use_sf_actor) and cfg.use_simbav2_proj:
            if cfg.proj_mode == "bounded":
                apply_bounded_row_norm(actor_bound_caps)
            else:
                project_unit_row_norm(actor_proj_mats)

        for p in frozen_for_actor:
            p.requires_grad_(True)
        if not use_sf_actor:
            with torch.no_grad():
                torch._foreach_lerp_(actor_ema_p_t, actor_p_t, cfg.actor_ema_tau)
        elif use_perc_cocool and isinstance(actor_opt, CapturableDiscountedSFLaPropW):
            with torch.no_grad():
                tau_perc_gpu.copy_(torch.clamp(perc_c_ratio * actor_opt.c_t_tensor, max=base_perc_tau))
                if use_fe:
                    torch._foreach_lerp_(enc_tp_t, enc_p_t, tau_perc_list)
                else:
                    for tp, op in zip(enc_tp_t, enc_p_t):
                        tp.lerp_(op, tau_perc_gpu)
                if cfg.use_ema_target_rms:
                    obs_mean_targ.lerp_(obs_mean_gpu, tau_perc_gpu)
                    obs_var_targ.lerp_(obs_var_gpu, tau_perc_gpu)
                    delta_sq_targ.lerp_(delta_sq_gpu, tau_perc_gpu)
                    obs_inv_std_targ.copy_(torch.rsqrt(obs_var_targ + 1e-8))
                    delta_inv_rms_targ.copy_(torch.rsqrt(delta_sq_targ + 1e-6))

        # 4. Single standard SAC entropy update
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
            diag_buf[7] = mad_2std_ema
            diag_buf[8] = perc_scale_ema
            diag_buf[9] = c_gn_t
            diag_buf[10] = e_gn_t
            diag_buf[11] = a_gn_t
            diag_buf[12] = prox_act_drift.detach().sqrt().mean()
            diag_buf[13] = w_gae_mean_t
            diag_buf[14] = w_agpi_mean_t
            if use_sf_actor and isinstance(actor_opt, CapturableDiscountedSFLaPropW):
                diag_buf[15] = actor_opt.c_t_tensor
                diag_buf[16] = actor_opt._g_eff_t
            else:
                diag_buf[15].fill_(float(cfg.actor_ema_tau))
                diag_buf[16].fill_(1.0)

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
    # Environment & Collector State
    # =========================================================================
    rng = np.random.default_rng(seed * 7919 + 31)
    if batch_env is not None:
        obs_np = batch_env.reset(seed=seed * 10_000 + 1).astype(np.float32)
    else:
        obs_np = np.stack([env.reset(seed=seed * 10_000 + 1 + i * 997)[0] for i, env in enumerate(envs)], axis=0).astype(np.float32)
    obs_rms.update(obs_np)
    sync_rms_to_gpu(copy_to_targ=True)
    refresh_snapshot()

    hist_obs_env = np.repeat(obs_np[:, None, :], W, axis=1)
    hist_act_env = np.zeros((N_envs, W - 1, act_dim), dtype=np.float32)

    if N_envs > 1:
        taus = np.geomspace(1.0, 16.0, N_envs).astype(np.float32)[:, None]
        ar_rhos = (1.0 - 1.0 / taus).astype(np.float32)
    else:
        ar_rhos = np.array([[0.5]], dtype=np.float32)
    ar_innov = np.sqrt(np.maximum(1.0 - ar_rhos * ar_rhos, 0.0)).astype(np.float32)
    ar1_eps = rng.standard_normal((N_envs, act_dim)).astype(np.float32)

    ep_cur_step = np.zeros((N_envs,), dtype=np.int32)
    ep_last_len = np.full((N_envs,), 100, dtype=np.int32)
    held_switch_step = rng.integers(15, 70, size=(N_envs,)).astype(np.int32)
    held_rem = np.zeros((N_envs,), dtype=np.int32)
    held_offset = np.zeros((N_envs, act_dim), dtype=np.float32)
    probe_mask = np.zeros((N_envs, act_dim), dtype=bool)
    probe_val = np.zeros((N_envs, act_dim), dtype=np.float32)
    if cfg.use_equil_subspace_probes:
        subspace_cap = act_dim // 2
        if cfg.use_prop_probe_dims:
            prop_cap = max(int(cfg.probe_max_dims), int(math.ceil(0.40 * float(act_dim))))
            max_probe_k = min(subspace_cap, prop_cap)
        else:
            max_probe_k = min(subspace_cap, int(cfg.probe_max_dims)) if int(cfg.probe_max_dims) > 0 else subspace_cap
    else:
        max_probe_k = min(act_dim, int(cfg.probe_max_dims)) if int(cfg.probe_max_dims) > 0 else act_dim
    eff_k_max = max(1, max_probe_k)
    k_probs = 1.0 / np.arange(1, eff_k_max + 1, dtype=np.float64)
    k_probs = k_probs / k_probs.sum()
    stag_streak = np.zeros((N_envs,), dtype=np.int32)
    probe_cd = np.zeros((N_envs,), dtype=np.int32)
    probe_veto_cnt = np.zeros((N_envs,), dtype=np.int32)
    coll_probe_steps = 0

    apple_uw = getattr(getattr(batch_env, "_venv", None), "unwrapped", None) if task_id == "ms3_unitree_g1_place_apple" else None
    has_apple_diag = bool(apple_uw is not None and hasattr(apple_uw, "apple") and hasattr(apple_uw, "bowl"))
    apple_z0_env = (
        apple_uw.apple.pose.p[:, 2].detach().cpu().numpy().copy()
        if has_apple_diag
        else np.zeros((N_envs,), dtype=np.float32)
    )
    ep_peak_lift_cm = np.zeros((N_envs,), dtype=np.float32)
    ep_min_bowl_cm = np.full((N_envs,), 999.0, dtype=np.float32)
    coll_lifts_cm: List[float] = []
    coll_bowls_cm: List[float] = []

    ep_ret_run = np.zeros((N_envs,), dtype=np.float64)
    ep_succ_run = np.zeros((N_envs,), dtype=bool)
    ep_grasp_run = np.zeros((N_envs,), dtype=bool)
    coll_rets: List[float] = []
    coll_succs: List[float] = []
    coll_grasps: List[float] = []
    coll_grasp_steps = 0
    coll_total_steps = 0
    saw_succ_info = False
    saw_grasp_info = False

    worker_role = np.zeros((N_envs,), dtype=np.int32)
    probe_step_in_blk = np.full((N_envs,), -1, dtype=np.int32)

    if cfg.collection_mode == "ar1":
        n_clean = int(round(N_envs * float(cfg.clean_worker_frac))) if N_envs >= 4 else 0
        can_subspace_probe = (
            cfg.use_openloop_subspace_probes
            and N_envs >= 4
            and ((not cfg.use_equil_subspace_probes) or (max_probe_k >= 1))
        )
        n_probe = max(1, int(round(N_envs * float(cfg.probe_worker_frac)))) if can_subspace_probe else 0
        avail = list(range(N_envs))
        if n_probe > 0:
            p_idx = avail[1 :: max(1, N_envs // n_probe)][:n_probe]
            for idx_w in p_idx:
                worker_role[idx_w] = 4
            avail = [x for x in avail if worker_role[x] == 0]
        if n_clean > 0 and avail:
            c_idx = avail[0 :: max(1, len(avail) // n_clean)][:n_clean]
            for idx_w in c_idx:
                worker_role[idx_w] = 3

    def assign_block_roles(L_cur: int) -> None:
        if cfg.collection_mode != "block_mixed":
            return
        perm = rng.permutation(N_envs)
        n_ar1 = max(1, N_envs // 2)
        n_pure = max(1, N_envs // 4) if N_envs >= 4 else 0
        worker_role[perm[:n_ar1]] = 0
        if n_pure > 0:
            worker_role[perm[n_ar1 : n_ar1 + n_pure]] = 1
        worker_role[perm[n_ar1 + n_pure :]] = 2
        probe_step_in_blk.fill(-1)
        for i in perm[n_ar1 + n_pure :]:
            probe_step_in_blk[i] = int(rng.integers(0, max(1, L_cur)))

    t0 = time.perf_counter()
    ckpt_dir = results_root / f"{cfg.algo_name}_ckpts"
    best_eval_iqm = -1e18

    def _current_eval_stats_np() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if cfg.use_ema_target_rms:
            om_np = obs_mean_targ.detach().cpu().numpy().astype(np.float32)
            ois_np = obs_inv_std_targ.detach().cpu().numpy().astype(np.float32)
            dir_np = delta_inv_rms_targ.detach().cpu().numpy().astype(np.float32)
        else:
            om_np = obs_rms.mean.astype(np.float32)
            ois_np = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8))
            dir_np = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6))
        return om_np, ois_np, dir_np

    def save_ckpt(
        tag: str,
        step_num: int,
        full_resume_state: bool = False,
        cur_checkpoints: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        if not cfg.save_checkpoints or not save_result:
            return
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if cfg.use_ema_target_rms:
            om_np = obs_mean_targ.detach().cpu().numpy().astype(np.float32)
            ov_np = obs_var_targ.detach().cpu().numpy().astype(np.float32)
            dsq_np = delta_sq_targ.detach().cpu().numpy().astype(np.float32)
        else:
            om_np = obs_rms.mean.astype(np.float32)
            ov_np = obs_rms.var.astype(np.float32)
            dsq_np = delta_rms.sq_mean.astype(np.float32)
        payload_pt: Dict[str, Any] = {
            "step": int(step_num),
            "task_id": task_id,
            "seed": int(seed),
            "config": asdict(cfg),
            "enc_targ": enc_targ.state_dict(),
            "actor_ema": actor_ema.state_dict(),
            "critic_targ": critic_targ.state_dict(),
            "obs_mean": om_np,
            "obs_var": ov_np,
            "delta_sq_mean": dsq_np,
        }
        if full_resume_state:
            payload_pt.update(
                {
                    "full_resume_v9": True,
                    "encoder": encoder.state_dict(),
                    "critic": critic.state_dict(),
                    "actor": actor.state_dict(),
                    "rnd_net": rnd_net.state_dict() if rnd_net is not None else None,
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
                    "perc_scale_ema": float(perc_scale_ema.item()),
                    "mad_2std_ema": float(mad_2std_ema.item()),
                    "gae_res_std_ema": float(gae_res_std_ema.item()),
                    "perc_old_v12_ema": float(perc_old_v12_ema.item()),
                    "td_var_v12_ema": float(td_var_v12_ema.item()),
                    "sigma_td_v12_ema": float(sigma_td_v12_ema.item()),
                    "ema_decay_gpu": float(ema_decay_gpu.item()),
                    "ns_sf_stats": {
                        "ns_step": float(ns_step_gpu.item()),
                        "mu_vf": float(mu_vf_gpu.item()),
                        "mu_vs": float(mu_vs_gpu.item()),
                        "dbar_v": float(dbar_v_gpu.item()),
                        "var_dv": float(var_dv_gpu.item()),
                        "mu_lf": float(mu_lf_gpu.item()),
                        "mu_ls": float(mu_ls_gpu.item()),
                        "dbar_l": float(dbar_l_gpu.item()),
                        "var_dl": float(var_dl_gpu.item()),
                        "ns_rho": float(ns_rho_gpu.item()),
                        "live_ret_gate": float(live_ret_gate_gpu.item()),
                        "live_ret_rise": float(live_ret_rise_gpu.item()),
                        "live_ret_waves": int(live_ret_waves),
                        "live_ret_last_step": int(live_ret_last_step),
                        "live_ret_vf": float(live_ret_vf),
                        "live_ret_f": float(live_ret_f),
                        "live_ret_s": float(live_ret_s),
                        "live_ret_var": float(live_ret_var),
                        "live_ret_peak_f": float(live_ret_peak_f),
                    },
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
        nonlocal best_eval_iqm, coll_rets, coll_succs, coll_grasps, coll_grasp_steps, coll_total_steps
        nonlocal coll_lifts_cm, coll_bowls_cm, coll_probe_steps
        d_np = diag_buf.detach().cpu().numpy()
        h_cnt = float(eff_h_cnt_gpu.item())
        mean_eff_h = float(eff_h_sum_gpu.item() / h_cnt) if h_cnt > 0.0 else float(d_np[3])
        eff_h_sum_gpu.zero_()
        eff_h_cnt_gpu.zero_()

        om_np, ois_np, dir_np = _current_eval_stats_np()
        ev_act = CleanCPUEvalActor(
            enc_targ,
            actor_ema,
            obs_rms,
            delta_rms,
            obs_dim,
            act_dim,
            W,
            cfg.obs_clip,
            cfg.delta_clip,
            obs_mean_override=om_np,
            obs_inv_std_override=ois_np,
            delta_inv_rms_override=dir_np,
        )
        ev = evaluate_policy(task_id, ev_act, num_episodes=cfg.eval_episodes)
        if cfg.eval_live_actor:
            py_rng_s = random.getstate()
            np_rng_s = np.random.get_state()
            cpu_rng_s = torch.get_rng_state()
            cuda_rng_s = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
            try:
                live_ev_act = CleanCPUEvalActor(
                    enc_targ if cfg.use_ema_target_rms else encoder,
                    actor,
                    obs_rms,
                    delta_rms,
                    obs_dim,
                    act_dim,
                    W,
                    cfg.obs_clip,
                    cfg.delta_clip,
                    obs_mean_override=om_np,
                    obs_inv_std_override=ois_np,
                    delta_inv_rms_override=dir_np,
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
        ev["critic_grad_norm"] = round(float(d_np[9]), 4)
        ev["actor_grad_norm"] = round(float(d_np[11]), 5)
        ev["actor_ema_rms_drift"] = round(float(d_np[12]), 5)
        ev["w_gae_mean"] = round(float(d_np[13]), 5)
        ev["w_agpi_mean"] = round(float(d_np[14]), 5)
        ev["sf_c_t"] = round(float(d_np[15]), 6)
        ev["ns_sf_gate"] = round(float(d_np[16]), 4)
        ev["live_ret_gate"] = round(float(live_ret_gate_gpu.item()), 4)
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
        if has_apple_diag and coll_lifts_cm:
            ev["collector_peak_lift_cm_mean"] = round(float(np.mean(coll_lifts_cm)), 2)
            ev["collector_peak_lift_gt8cm_frac"] = round(float(np.mean(np.asarray(coll_lifts_cm) > 8.0)), 4)
            ev["collector_min_bowl_cm_mean"] = round(float(np.mean(coll_bowls_cm)), 2)

        if ev["iqm_return"] > best_eval_iqm and step_num > 0:
            best_eval_iqm = ev["iqm_return"]
            save_ckpt("best", step_num)
        if cfg.save_every_eval_ckpt and step_num > 0:
            save_ckpt(f"step{step_num}", step_num)
        if cfg.auto_resume_ckpt and step_num > 0:
            save_ckpt("latest", step_num, full_resume_state=True, cur_checkpoints=checkpoints + [ev])

        if verbose:
            succ_s = f" succ={ev['success_rate']*100:5.1f}%" if "success_rate" in ev else ""
            csucc_s = (
                f" cSucc={ev['collector_success_rate']*100:4.1f}%"
                if "collector_success_rate" in ev
                else ""
            )
            grasp_s = (
                f" grasp={ev['collector_grasp_step_frac']*100:4.1f}%"
                if "collector_grasp_step_frac" in ev
                else ""
            )
            lift_s = (
                f" lift={ev['collector_peak_lift_cm_mean']:4.1f}cm(>8:{ev['collector_peak_lift_gt8cm_frac']*100:3.0f}%)"
                if "collector_peak_lift_cm_mean" in ev
                else ""
            )
            vram_s = f" mem={ev.get('vram_reserved_mib', 0.0)/1024.0:4.1f}G" if device.type == "cuda" else ""
            print(
                f"[{cfg.algo_name} | {task_id:22s} | s{seed}] step={step_num:7d} "
                f"IQM={ev['iqm_return']:8.1f}{succ_s}{csucc_s}{grasp_s}{lift_s} "
                f"Q={d_np[1]:6.1f} vB={d_np[2]:5.2f} H={mean_eff_h:4.1f} "
                f"a={d_np[5]:.4f} ls={d_np[6]:+.2f} "
                f"gn={d_np[9]:.2f}/{d_np[11]:.4f}{vram_s} t={ev['wall_time_sec']:5.1f}s",
                flush=True,
            )

        coll_rets, coll_succs, coll_grasps, coll_lifts_cm, coll_bowls_cm = [], [], [], [], []
        coll_grasp_steps, coll_total_steps, coll_probe_steps = 0, 0, 0
        return ev

    def collect_one_vector_step(step_in_blk: int, is_warmup_step: bool) -> None:
        nonlocal obs_np, ar1_eps, coll_grasp_steps, coll_total_steps, saw_succ_info, saw_grasp_info, coll_probe_steps
        nonlocal live_ret_waves, live_ret_last_step, live_ret_vf, live_ret_f, live_ret_s, live_ret_var, live_ret_peak_f

        ar1_eps = ar_rhos * ar1_eps + ar_innov * rng.standard_normal((N_envs, act_dim)).astype(np.float32)
        is_on_policy_np = np.zeros((N_envs,), dtype=bool)
        is_macro_probe_np = np.full((N_envs,), bool(is_warmup_step), dtype=bool)
        coll_noise_rms_np = np.sqrt(np.mean(ar1_eps * ar1_eps, axis=-1)).astype(np.float32)
        beh_logp_np = np.zeros((N_envs,), dtype=np.float32)

        if is_warmup_step:
            act_np = np.tanh(1.15 * ar1_eps).astype(np.float32)
        else:
            use_snap = cfg.collection_mode == "block_mixed"
            enc_c = enc_snap if use_snap else enc_targ
            act_c = (
                actor_snap
                if use_snap
                else (actor if (use_sf_actor and cfg.sf_collect_y) else (actor_ema if cfg.use_ema_target_rms else actor))
            )
            om_c = obs_mean_snap if use_snap else obs_mean_targ
            oi_c = obs_inv_std_snap if use_snap else obs_inv_std_targ
            di_c = delta_inv_rms_snap if use_snap else delta_inv_rms_targ

            with torch.no_grad():
                raw_d_t = torch.as_tensor(hist_obs_env[:, 1:] - hist_obs_env[:, :-1], dtype=torch.float32, device=device)
                no_cur_t = norm_obs(torch.as_tensor(hist_obs_env[:, -1], dtype=torch.float32, device=device), om_c, oi_c)
                nd_t = norm_delta(raw_d_t, di_c)
                if cfg.use_equil_subspace_probes:
                    K_w = min(8, W - 1)
                    d8_std = torch.clamp(raw_d_t[:, -K_w:] * oi_c.view(1, 1, -1), -10.0, 10.0)
                    k_obs_top = min(obs_dim, 12)
                    if cfg.use_pose_stag_filter:
                        ratio_c = oi_c / torch.clamp(di_c, min=1e-6)
                        slow_w_raw = torch.clamp((0.85 - ratio_c) / 0.35, 0.0, 1.0)
                        half_k_top = max(1.0, 0.5 * float(k_obs_top))
                        alpha_sw = torch.clamp((slow_w_raw.sum() - half_k_top) / half_k_top, 0.0, 1.0)
                        slow_w = 1.0 - alpha_sw * (1.0 - slow_w_raw)
                        d8_eval = d8_std * slow_w.view(1, 1, -1)
                    else:
                        d8_eval = d8_std
                    net8_std = d8_eval.sum(dim=1)
                    v_top_t = (8.0 / float(max(1, K_w))) * (
                        torch.topk(net8_std.pow(2), k=k_obs_top, dim=-1).values.mean(dim=-1).sqrt()
                    )
                    e_path_t = torch.linalg.vector_norm(net8_std, dim=-1) / (
                        torch.linalg.vector_norm(d8_eval, dim=-1).sum(dim=-1) + 1e-5
                    )
                else:
                    v_top_t = None
                    e_path_t = None
                ha_t = torch.as_tensor(hist_act_env, dtype=torch.float32, device=device)
                s_c, z_c = enc_c.encode_cur_and_hist(no_cur_t, nd_t, ha_t)
                mu_c, lstd_c = act_c(s_c)
                std_c = torch.clamp(lstd_c.exp(), min=cfg.min_expl_std)
                det_t = torch.tanh(mu_c)

                ar1_t = torch.as_tensor(ar1_eps, dtype=torch.float32, device=device)
                ar1_act_t = torch.tanh(mu_c + std_c * ar1_t)

                if cfg.use_v12_divisor:
                    s_sc = torch.sqrt(torch.maximum(perc_old_v12_ema.pow(2), 4.0 * td_var_v12_ema) + scale_floor_sq)
                else:
                    s_raw = torch.minimum(perc_scale_ema, 3.0 * mad_2std_ema)
                    s_sc = torch.sqrt(s_raw.pow(2) + scale_floor_sq)

                if cfg.expl_optimism_beta > 0.0:
                    eps_new = torch.randn_like(mu_c)
                    c0 = ar1_act_t
                    c1 = torch.tanh(mu_c + torch.clamp(std_c, min=0.20) * ar1_t)
                    c2 = torch.tanh(mu_c + torch.clamp(std_c, min=0.35) * ar1_t)
                    c3 = torch.tanh(mu_c + torch.clamp(std_c, min=0.25) * eps_new)
                    cands = torch.stack([c0, c1, c2, c3], dim=0)
                    ev4 = critic_targ.evaluate(s_c.repeat(4, 1), cands.reshape(4 * N_envs, act_dim), val_dist, s_sc)
                    qm4 = ev4["q_mean"].view(4, N_envs)
                    ep4 = ev4["ep_diff"].view(4, N_envs)
                    betas = torch.linspace(0.5, 1.5, N_envs, device=device) * float(cfg.expl_optimism_beta)
                    best_k = (qm4 + betas.unsqueeze(0) * ep4).argmax(dim=0)
                    opt_act_t = cands.gather(0, best_k.view(1, N_envs, 1).expand(1, N_envs, act_dim)).squeeze(0)
                    n_half = N_envs // 2
                    if n_half > 0:
                        ar1_act_t = torch.cat([ar1_act_t[:n_half], opt_act_t[n_half:]], dim=0)
                    else:
                        ar1_act_t = opt_act_t

                # Single fused GPU->CPU transfer instead of separate stream syncs!
                if v_top_t is not None and e_path_t is not None:
                    packed_np = torch.cat([mu_c, std_c, det_t, ar1_act_t, v_top_t[:, None], e_path_t[:, None]], dim=-1).cpu().numpy()
                    v_top_np = packed_np[:, 4 * act_dim]
                    e_path_np = packed_np[:, 4 * act_dim + 1]
                else:
                    packed_np = torch.cat([mu_c, std_c, det_t, ar1_act_t], dim=-1).cpu().numpy()
                    v_top_np = None
                    e_path_np = None
                mu_np = packed_np[:, :act_dim]
                std_np = packed_np[:, act_dim : 2 * act_dim]
                det_np = packed_np[:, 2 * act_dim : 3 * act_dim]
                act_np = packed_np[:, 3 * act_dim : 4 * act_dim].copy()

                low_noise_workers = np.where((worker_role == 3) | (worker_role == 4))[0]
                if len(low_noise_workers) > 0:
                    act_np[low_noise_workers] = np.tanh(
                        mu_np[low_noise_workers] + 0.20 * std_np[low_noise_workers] * ar1_eps[low_noise_workers]
                    ).astype(np.float32)
                    coll_noise_rms_np[low_noise_workers] *= 0.20

                probe_workers = np.where(worker_role == 4)[0]
                if len(probe_workers) > 0 and eff_k_max >= 1:
                    need_new: List[int] = []
                    if cfg.use_equil_subspace_probes:
                        assert v_top_np is not None and e_path_np is not None
                        K_w_min = min(8, W - 1) + 2
                        v_thr = float(cfg.probe_stag_vel_thr)
                        e_thr = float(cfg.probe_stag_eff_thr)
                        for i in probe_workers:
                            if held_rem[i] > 0:
                                continue
                            if probe_cd[i] > 0:
                                probe_cd[i] -= 1
                                continue
                            if ep_cur_step[i] >= K_w_min and (
                                v_top_np[i] < v_thr or (v_top_np[i] < 2.0 * v_thr and e_path_np[i] < e_thr)
                            ):
                                stag_streak[i] += 1
                            else:
                                stag_streak[i] = 0
                            if stag_streak[i] >= int(cfg.probe_stag_steps):
                                need_new.append(int(i))
                    else:
                        for i in probe_workers:
                            if ep_cur_step[i] >= held_switch_step[i] and held_rem[i] <= 0:
                                need_new.append(int(i))
                    if need_new:
                        use_rnd_tie = bool(cfg.use_rnd_frontier and rnd_net is not None)
                        if use_rnd_tie or (cfg.use_equil_subspace_probes and cfg.use_matched_drop_guard):
                            nw = len(need_new)
                            idx_t = torch.as_tensor(need_new, dtype=torch.long, device=device)
                            s_sub = s_c[idx_t]
                            z_sub = z_c[idx_t]
                            det_sub = det_t[idx_t]
                            q_base = critic_targ.evaluate(s_sub, det_sub, val_dist, s_sc)["q_min"]

                            K_c = 4
                            cand_masks = np.zeros((K_c, nw, act_dim), dtype=bool)
                            cand_vals = np.zeros((K_c, nw, act_dim), dtype=np.float32)
                            use_rel_mix = int(cfg.probe_max_dims) > 0 or cfg.use_equil_subspace_probes
                            for kc in range(K_c):
                                for wi in range(nw):
                                    kj = int(rng.choice(eff_k_max, p=k_probs)) + 1
                                    jj = rng.choice(act_dim, size=kj, replace=False)
                                    cand_masks[kc, wi, jj] = True
                                    center_det = (use_rel_mix and kc < (K_c // 2)) or (cfg.use_prop_probe_dims and kj > 5)
                                    if center_det:
                                        env_i_c = need_new[wi]
                                        cand_vals[kc, wi, jj] = np.clip(
                                            det_np[env_i_c, jj] + rng.uniform(-0.50, 0.50, size=kj),
                                            -0.95,
                                            0.95,
                                        ).astype(np.float32)
                                    else:
                                        cand_vals[kc, wi, jj] = rng.uniform(-0.90, 0.90, size=kj).astype(np.float32)
                            cm_t = torch.as_tensor(cand_masks, device=device)
                            cv_t = torch.as_tensor(cand_vals, dtype=torch.float32, device=device)
                            a_cands = torch.where(cm_t, cv_t, det_sub.unsqueeze(0).expand(K_c, -1, -1))
                            af_flat = a_cands.reshape(K_c * nw, act_dim)
                            q_cand1 = critic_targ.evaluate(s_sub.repeat(K_c, 1), af_flat, val_dist, s_sc)["q_min"].view(K_c, nw)

                            M_e = enc_c.ensemble_size
                            dg_tol = float(cfg.probe_drop_guard) if cfg.use_equil_subspace_probes else 0.18
                            if cfg.use_matched_drop_guard:
                                K_roll = K_c + 1
                                a_roll = torch.cat([a_cands, det_sub.unsqueeze(0)], dim=0).reshape(K_roll * nw, act_dim)
                                z_cur_p = z_sub.unsqueeze(0).repeat(K_roll, 1, 1).reshape(1, K_roll * nw, -1).expand(M_e, -1, -1)
                                a_ens_p = a_roll.unsqueeze(0).expand(M_e, -1, -1)
                                nov_acc = torch.zeros((K_c * nw,), dtype=torch.float32, device=device)
                                r_acc = torch.zeros((M_e, K_roll * nw), dtype=torch.float32, device=device)
                                disc_p = torch.ones((M_e, K_roll * nw), dtype=torch.float32, device=device)
                                for _kp in range(K_phys):
                                    z_cur_p, rl_p, cl_p = enc_c.step_physics(z_cur_p, a_ens_p)
                                    r_acc = r_acc + disc_p * rew_dist.decode(rl_p.float())
                                    disc_p = disc_p * (cfg.gamma * torch.sigmoid(cl_p.float()))
                                    if use_rnd_tie:
                                        assert rnd_net is not None
                                        kin_c = enc_c.kin_decoder(z_cur_p[:, : K_c * nw]).float()
                                        nov_acc = nov_acc + rnd_net.novelty_error(kin_c.reshape(M_e * K_c * nw, -1)).view(M_e, K_c * nw).mean(dim=0)
                                v_end_p, _ = enc_c.predict_v_ctrl_mean_and_diff(z_cur_p, val_dist)
                                q_hold3_all = (r_acc + disc_p * v_end_p.float()).min(dim=0).values.view(K_roll, nw)
                                q_hold3 = q_hold3_all[:K_c]
                                q_hold3_base = q_hold3_all[K_c : K_c + 1]
                                nov = (
                                    (nov_acc / float(K_phys)).view(K_c, nw)
                                    if use_rnd_tie
                                    else (torch.rand((K_c, nw), dtype=torch.float32, device=device) * 1e-3)
                                )
                                delta_q_matched = 0.5 * (q_cand1 - q_base.unsqueeze(0)) + 0.5 * (q_hold3 - q_hold3_base)
                                dg_scale = torch.maximum(s_sc.expand_as(q_base), 0.05 * q_base.abs()).unsqueeze(0)
                                safe = (delta_q_matched >= (-dg_tol * dg_scale)).float()
                                scores = safe * (nov + 1e-4) + (1.0 - safe) * (delta_q_matched / torch.clamp(dg_scale, min=0.1))
                                safe_esc = (delta_q_matched >= (-2.5 * dg_tol * dg_scale)).float()
                                esc_scores = safe_esc * (nov + 1e-4) + (1.0 - safe_esc) * (
                                    delta_q_matched / torch.clamp(dg_scale, min=0.1)
                                )
                            else:
                                z_cur_p = z_sub.unsqueeze(0).repeat(K_c, 1, 1).reshape(1, K_c * nw, -1).expand(M_e, -1, -1)
                                a_ens_p = af_flat.unsqueeze(0).expand(M_e, -1, -1)
                                nov_acc = torch.zeros((K_c * nw,), dtype=torch.float32, device=device)
                                r_acc = torch.zeros((M_e, K_c * nw), dtype=torch.float32, device=device)
                                disc_p = torch.ones((M_e, K_c * nw), dtype=torch.float32, device=device)
                                for _kp in range(K_phys):
                                    z_cur_p, rl_p, cl_p = enc_c.step_physics(z_cur_p, a_ens_p)
                                    r_acc = r_acc + disc_p * rew_dist.decode(rl_p.float())
                                    disc_p = disc_p * (cfg.gamma * torch.sigmoid(cl_p.float()))
                                    kin_p = enc_c.kin_decoder(z_cur_p).float()
                                    nov_acc = nov_acc + rnd_net.novelty_error(kin_p.reshape(M_e * K_c * nw, -1)).view(M_e, K_c * nw).mean(dim=0)
                                v_end_p, _ = enc_c.predict_v_ctrl_mean_and_diff(z_cur_p, val_dist)
                                q_hold3 = (r_acc + disc_p * v_end_p.float()).min(dim=0).values.view(K_c, nw)
                                nov = (nov_acc / float(K_phys)).view(K_c, nw)
                                q_eff = 0.5 * (q_cand1 + q_hold3)
                                safe = (q_eff >= (q_base.unsqueeze(0) - dg_tol * s_sc)).float()
                                scores = safe * (nov + 1e-4) + (1.0 - safe) * ((q_eff - q_base.unsqueeze(0)) / torch.clamp(s_sc, min=0.1))
                                safe_esc = (q_eff >= (q_base.unsqueeze(0) - 2.5 * dg_tol * s_sc)).float()
                                esc_scores = safe_esc * (nov + 1e-4) + (1.0 - safe_esc) * (
                                    (q_eff - q_base.unsqueeze(0)) / torch.clamp(s_sc, min=0.1)
                                )
                            best_kc = scores.argmax(dim=0).cpu().numpy()
                            rel_best_kc = scores[: max(1, K_c // 2)].argmax(dim=0).cpu().numpy()
                            esc_best_kc = esc_scores.argmax(dim=0).cpu().numpy()
                            safe_max_np = safe.max(dim=0).values.cpu().numpy()
                            for wi, env_i in enumerate(need_new):
                                if cfg.use_equil_subspace_probes and safe_max_np[wi] < 0.5:
                                    probe_veto_cnt[env_i] += 1
                                    stag_streak[env_i] = 0
                                    if probe_veto_cnt[env_i] >= 4:
                                        b_k = int(esc_best_kc[wi]) if cfg.use_v11_saddle_and_probes else int(rel_best_kc[wi])
                                        probe_mask[env_i] = cand_masks[b_k, wi]
                                        probe_val[env_i] = cand_vals[b_k, wi]
                                        held_rem[env_i] = int(cfg.probe_hold_min)
                                        probe_veto_cnt[env_i] = 0
                                    else:
                                        held_rem[env_i] = 0
                                        probe_cd[env_i] = 8
                                else:
                                    b_k = int(best_kc[wi])
                                    probe_mask[env_i] = cand_masks[b_k, wi]
                                    probe_val[env_i] = cand_vals[b_k, wi]
                                    held_rem[env_i] = int(rng.integers(cfg.probe_hold_min, cfg.probe_hold_max + 1))
                                    stag_streak[env_i] = 0
                                    probe_veto_cnt[env_i] = 0
                        else:
                            use_rel_mix = int(cfg.probe_max_dims) > 0 or cfg.use_equil_subspace_probes
                            for idx_n, env_i in enumerate(need_new):
                                probe_mask[env_i].fill(False)
                                kj = int(rng.choice(eff_k_max, p=k_probs)) + 1
                                jj = rng.choice(act_dim, size=kj, replace=False)
                                probe_mask[env_i, jj] = True
                                if (use_rel_mix and (idx_n % 2 == 0)) or (cfg.use_prop_probe_dims and kj > 5):
                                    probe_val[env_i, jj] = np.clip(
                                        det_np[env_i, jj] + rng.uniform(-0.50, 0.50, size=kj),
                                        -0.95,
                                        0.95,
                                    ).astype(np.float32)
                                else:
                                    probe_val[env_i, jj] = rng.uniform(-0.90, 0.90, size=kj).astype(np.float32)
                                held_rem[env_i] = int(rng.integers(cfg.probe_hold_min, cfg.probe_hold_max + 1))
                                stag_streak[env_i] = 0

                    for i in probe_workers:
                        active_p = (held_rem[i] > 0) if cfg.use_equil_subspace_probes else (
                            ep_cur_step[i] >= held_switch_step[i] and held_rem[i] > 0
                        )
                        if active_p:
                            act_np[i] = np.where(probe_mask[i], probe_val[i], det_np[i]).astype(np.float32)
                            is_macro_probe_np[i] = True
                            held_rem[i] -= 1
                            if held_rem[i] <= 0:
                                if cfg.use_equil_subspace_probes:
                                    probe_cd[i] = int(rng.integers(16, 41))
                                    stag_streak[i] = 0
                                else:
                                    held_switch_step[i] = ep_cur_step[i] + int(rng.integers(24, 65))

                if cfg.use_held_subset_motions:
                    ar1_workers = np.where(worker_role == 0)[0]
                    held_workers = ar1_workers[len(ar1_workers) // 2 :]
                    for i in held_workers:
                        if ep_cur_step[i] >= held_switch_step[i]:
                            if held_rem[i] <= 0:
                                k_j = int(rng.choice(eff_k_max, p=k_probs)) + 1
                                idx_j = rng.choice(act_dim, size=k_j, replace=False)
                                held_offset[i].fill(0.0)
                                scale_j = np.maximum(std_np[i, idx_j], 0.30)
                                held_offset[i, idx_j] = rng.standard_normal(k_j).astype(np.float32) * scale_j
                                held_rem[i] = int(rng.integers(8, 33))
                            act_np[i] = np.tanh(mu_np[i] + held_offset[i] + std_np[i] * ar1_eps[i]).astype(np.float32)
                            is_macro_probe_np[i] = True
                            held_rem[i] -= 1
                            if held_rem[i] <= 0:
                                held_switch_step[i] = ep_cur_step[i] + int(rng.integers(24, 65))

                if cfg.collection_mode == "block_mixed":
                    for i in range(N_envs):
                        if worker_role[i] == 1:
                            act_np[i] = det_np[i]
                            is_on_policy_np[i] = True
                            coll_noise_rms_np[i] = 0.0
                        elif worker_role[i] == 2:
                            if step_in_blk == probe_step_in_blk[i]:
                                eps_p = rng.standard_normal((act_dim,)).astype(np.float32)
                                act_np[i] = np.tanh(mu_np[i] + std_np[i] * eps_p).astype(np.float32)
                                is_on_policy_np[i] = False
                                is_macro_probe_np[i] = True
                            else:
                                act_np[i] = det_np[i]
                                is_on_policy_np[i] = True
                                coll_noise_rms_np[i] = 0.0

                if cfg.retrace_c_mode == "exact_is":
                    act_t_final = torch.as_tensor(act_np, dtype=torch.float32, device=device)
                    lp_sum, _ = tanh_gaussian_logp(act_t_final, mu_c, torch.log(std_c))
                    beh_logp_np = lp_sum.cpu().numpy().astype(np.float32)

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

        if has_apple_diag and apple_uw is not None:
            ap_p = apple_uw.apple.pose.p.detach().cpu().numpy()
            bw_p = apple_uw.bowl.pose.p.detach().cpu().numpy()
            lift_now = (ap_p[:, 2] - apple_z0_env) * 100.0
            ep_peak_lift_cm[:] = np.where(step_grasp & (~done_np), np.maximum(ep_peak_lift_cm, lift_now), ep_peak_lift_cm)
            d_bowl_now = np.linalg.norm(ap_p - bw_p, axis=-1) * 100.0
            ep_min_bowl_cm[:] = np.where(~done_np, np.minimum(ep_min_bowl_cm, d_bowl_now), ep_min_bowl_cm)

        ep_ret_run[:] += rew_np
        ep_succ_run[:] |= step_succ
        ep_grasp_run[:] |= step_grasp
        coll_grasp_steps += int(np.sum(step_grasp))
        if not is_warmup_step:
            coll_probe_steps += int(np.sum(is_macro_probe_np))
        coll_total_steps += N_envs

        d_valid = (nobs_np[~done_np] - obs_np[~done_np]) if np.any(~done_np) else None
        update_rms_safe(robs_np, d_valid, post_warmup=(not is_warmup_step))
        sync_rms_to_gpu(copy_to_targ=is_warmup_step)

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
        has_role3 = bool(np.any(worker_role == 3))
        has_role1 = bool(cfg.collection_mode == "block_mixed" and np.any(worker_role == 1))
        wave_clean_rets: List[float] = []
        ep_cur_step[:] += 1
        for i in range(N_envs):
            if done_np[i]:
                ret_done_i = float(ep_ret_run[i])
                coll_rets.append(ret_done_i)
                if not is_warmup_step:
                    is_clean_ep = (
                        (worker_role[i] == 3)
                        if has_role3
                        else ((worker_role[i] == 1) if has_role1 else (worker_role[i] != 4))
                    )
                    if is_clean_ep:
                        wave_clean_rets.append(ret_done_i)
                if saw_succ_info:
                    coll_succs.append(1.0 if ep_succ_run[i] else 0.0)
                if saw_grasp_info:
                    coll_grasps.append(1.0 if ep_grasp_run[i] else 0.0)
                if has_apple_diag and apple_uw is not None:
                    coll_lifts_cm.append(float(ep_peak_lift_cm[i]))
                    coll_bowls_cm.append(float(ep_min_bowl_cm[i]))
                    apple_z0_env[i] = float(apple_uw.apple.pose.p[i, 2].item())
                    ep_peak_lift_cm[i] = 0.0
                    ep_min_bowl_cm[i] = 999.0
                ep_ret_run[i] = 0.0
                ep_succ_run[i] = False
                ep_grasp_run[i] = False
                ep_last_len[i] = max(16, int(ep_cur_step[i]))
                ep_cur_step[i] = 0
                held_rem[i] = 0
                stag_streak[i] = 0
                probe_cd[i] = 0
                probe_veto_cnt[i] = 0
                lo_sw = max(4, int(0.15 * ep_last_len[i]))
                hi_sw = max(lo_sw + 1, int(0.70 * ep_last_len[i]) + 1)
                held_switch_step[i] = int(rng.integers(lo_sw, hi_sw))
                hist_obs_env[i] = robs_np[i][None, :]
                hist_act_env[i].fill(0.0)
        if not is_warmup_step and wave_clean_rets:
            r_wave = float(np.mean(wave_clean_rets))
            cur_tot_steps = int(buffer.total_steps)
            if cfg.use_v11_return_cooling:
                d_steps = float(max(N_envs, cur_tot_steps - live_ret_last_step))
                live_ret_last_step = cur_tot_steps
                b_vf = max(0.05, 1.0 - math.exp(-d_steps / 8_000.0))
                bf_lr = min(0.55, max(0.02, 1.0 - math.exp(-d_steps / 24_000.0)))
                bs_lr = min(0.30, max(0.004, 1.0 - math.exp(-d_steps / 96_000.0)))
            else:
                b_vf = 0.50
                bf_lr, bs_lr = 0.25, 0.03
            c_delta_lr = (bf_lr / (2.0 - bf_lr)) + (bs_lr / (2.0 - bs_lr)) - (2.0 * bf_lr * bs_lr) / (
                bf_lr + bs_lr - bf_lr * bs_lr
            )
            c_delta_fast = (b_vf / (2.0 - b_vf)) + (bf_lr / (2.0 - bf_lr)) - (2.0 * b_vf * bf_lr) / (
                b_vf + bf_lr - b_vf * bf_lr
            )
            innov_to_var_lr = 0.5 * (2.0 - bf_lr)
            live_ret_waves += 1
            if live_ret_waves == 1:
                live_ret_vf = r_wave
                live_ret_f = r_wave
                live_ret_s = r_wave
                live_ret_peak_f = r_wave
                live_ret_var = (
                    float(np.var(wave_clean_rets)) / float(len(wave_clean_rets))
                    if len(wave_clean_rets) > 1
                    else 0.0
                )
                v_live_now = 1.0
                rise_now = 1.0
            else:
                innov_f = r_wave - live_ret_f
                if live_ret_waves > 5 and live_ret_var > 0.0:
                    cap_i = 3.0 * math.sqrt(live_ret_var / max(innov_to_var_lr, 1e-6)) + 0.05 * abs(live_ret_s) + 0.10
                    innov_eff = max(-cap_i, min(cap_i, innov_f))
                else:
                    innov_eff = innov_f
                live_ret_var = (1.0 - bs_lr) * live_ret_var + bs_lr * (innov_to_var_lr * (innov_eff * innov_eff))
                prev_peak_f = live_ret_peak_f if live_ret_peak_f > -1e17 else live_ret_f
                live_ret_vf = (1.0 - b_vf) * live_ret_vf + b_vf * r_wave
                live_ret_f = (1.0 - bf_lr) * live_ret_f + bf_lr * r_wave
                live_ret_s = (1.0 - bs_lr) * live_ret_s + bs_lr * r_wave
                if cfg.use_v11_return_cooling:
                    sig_med = math.sqrt(c_delta_lr * max(live_ret_var, 0.0) + (0.025 * abs(live_ret_s) + 0.08) ** 2)
                    sig_fast = math.sqrt(c_delta_fast * max(live_ret_var, 0.0) + (0.020 * abs(live_ret_f) + 0.08) ** 2)
                    z_dr = (live_ret_f - live_ret_s) / sig_med
                    z_fast = (live_ret_vf - live_ret_f) / sig_fast
                    v_live_now = max(0.0, min(1.0, 1.0 + (z_dr + 1.75) / 1.75))
                    rise_now = min(
                        max(0.0, min(1.0, (z_dr - 1.35) / 1.50)),
                        max(0.0, min(1.0, (z_fast - 0.85) / 1.25)),
                    )
                    z_peak = (live_ret_f - prev_peak_f) / sig_med
                    w_front = max(0.0, min(1.0, 1.0 + z_peak / 0.75))
                    rise_now *= w_front
                elif live_ret_waves < 5:
                    v_live_now = 1.0
                    rise_now = 0.5
                else:
                    sig_dr = math.sqrt(c_delta_lr * max(live_ret_var, 0.0) + (0.04 * abs(live_ret_s) + 0.08) ** 2)
                    z_dr = (live_ret_f - live_ret_s) / sig_dr
                    v_live_now = max(0.0, min(1.0, 1.0 + (z_dr + 1.75) / 1.75))
                    rise_now = max(0.0, min(1.0, (z_dr - 1.0) / 1.5))
                live_ret_peak_f = max(prev_peak_f, live_ret_f)
            if cfg.use_centered_live_ns_gate or cfg.use_v11_return_cooling:
                live_ret_gate_gpu.fill_(float(v_live_now))
            if cfg.use_v11_return_cooling:
                live_ret_rise_gpu.fill_(float(rise_now))
        obs_np = robs_np

    # =========================================================================
    # Optional Atomic Auto-Resume + Graceful SIGTERM Drain + Main Training Loop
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
                    enc_targ.load_state_dict(ck["enc_targ"])
                    actor_ema.load_state_dict(ck["actor_ema"])
                    critic_targ.load_state_dict(ck["critic_targ"])
                    encoder.load_state_dict(ck.get("encoder", ck["enc_targ"]))
                    critic.load_state_dict(ck.get("critic", ck["critic_targ"]))
                    actor.load_state_dict(ck.get("actor", ck["actor_ema"]))
                    if rnd_net is not None and ck.get("rnd_net") is not None:
                        rnd_net.load_state_dict(ck["rnd_net"])
                    if "log_alpha" in ck:
                        with torch.no_grad():
                            log_alpha.fill_(float(ck["log_alpha"]))
                    obs_rms.mean = np.asarray(ck.get("obs_rms_mean", ck["obs_mean"]), dtype=np.float64).copy()
                    obs_rms.var = np.asarray(ck.get("obs_rms_var", ck["obs_var"]), dtype=np.float64).copy()
                    obs_rms.count = float(ck.get("obs_rms_count", float(ck_step)))
                    delta_rms.sq_mean = np.asarray(ck.get("delta_rms_sq_mean", ck["delta_sq_mean"]), dtype=np.float64).copy()
                    delta_rms.count = float(ck.get("delta_rms_count", float(ck_step)))
                    sync_rms_to_gpu(copy_to_targ=False)
                    obs_mean_targ.copy_(torch.as_tensor(ck["obs_mean"], dtype=torch.float32, device=device))
                    obs_var_targ.copy_(torch.as_tensor(ck["obs_var"], dtype=torch.float32, device=device))
                    delta_sq_targ.copy_(torch.as_tensor(ck["delta_sq_mean"], dtype=torch.float32, device=device))
                    obs_inv_std_targ.copy_(torch.rsqrt(obs_var_targ + 1e-8))
                    delta_inv_rms_targ.copy_(torch.rsqrt(delta_sq_targ + 1e-6))
                    refresh_snapshot()
                    if "enc_opt" in ck:
                        enc_opt.load_state_dict(ck["enc_opt"])
                    if "crit_opt" in ck:
                        crit_opt.load_state_dict(ck["crit_opt"])
                    if "actor_opt" in ck:
                        actor_opt.load_state_dict(ck["actor_opt"])
                    elif isinstance(actor_opt, CapturableDiscountedSFLaPropW):
                        w_leg = 1.0 / max(float(cfg.actor_ema_tau), 1e-4)
                        actor_opt._W_t.fill_(w_leg)
                        actor_opt._W_floor_t.fill_(w_leg)
                        actor_opt._c_t.fill_(float(cfg.actor_ema_tau))
                        est_upds = int(
                            ck.get(
                                "total_updates",
                                int(
                                    round(
                                        ck_step
                                        * (float(cfg.iters_per_update) / float(max(cfg.update_every_env_steps, 1)))
                                    )
                                ),
                            )
                        )
                        actor_opt._step_t.fill_(float(max(int(cfg.sf_actor_warmup_steps), est_upds)))
                        for p_a in actor_params:
                            if p_a in actor_opt.state and "z" in actor_opt.state[p_a]:
                                actor_opt.state[p_a]["z"].copy_(p_a.detach())
                        if actor_opt._z_caps:
                            apply_bounded_row_norm(actor_opt._z_caps)
                    if "alpha_opt" in ck:
                        alpha_opt.load_state_dict(ck["alpha_opt"])
                    perc_scale_ema.fill_(float(ck.get("perc_scale_ema", 1.0)))
                    mad_2std_ema.fill_(float(ck.get("mad_2std_ema", 1.0)))
                    gae_res_std_ema.fill_(float(ck.get("gae_res_std_ema", 1.0)))
                    perc_old_v12_ema.fill_(float(ck.get("perc_old_v12_ema", 0.0)))
                    td_var_v12_ema.fill_(float(ck.get("td_var_v12_ema", 0.0)))
                    sigma_td_v12_ema.fill_(
                        float(ck.get("sigma_td_v12_ema", math.sqrt(float(td_var_v12_ema.item()) + scale_floor_sq)))
                    )
                    ema_decay_gpu.fill_(float(ck.get("ema_decay_gpu", 0.99)))
                    ns_st = ck.get("ns_sf_stats", None)
                    if isinstance(ns_st, dict):
                        ns_step_gpu.fill_(float(ns_st.get("ns_step", 0.0)))
                        mu_vf_gpu.fill_(float(ns_st.get("mu_vf", 0.0)))
                        mu_vs_gpu.fill_(float(ns_st.get("mu_vs", 0.0)))
                        dbar_v_gpu.fill_(float(ns_st.get("dbar_v", 0.0)))
                        var_dv_gpu.fill_(float(ns_st.get("var_dv", 0.0)))
                        mu_lf_gpu.fill_(float(ns_st.get("mu_lf", 0.0)))
                        mu_ls_gpu.fill_(float(ns_st.get("mu_ls", 0.0)))
                        dbar_l_gpu.fill_(float(ns_st.get("dbar_l", 0.0)))
                        var_dl_gpu.fill_(float(ns_st.get("var_dl", 0.0)))
                        ns_rho_gpu.fill_(float(ns_st.get("ns_rho", 1.0)))
                        live_ret_gate_gpu.fill_(float(ns_st.get("live_ret_gate", 1.0)))
                        live_ret_rise_gpu.fill_(float(ns_st.get("live_ret_rise", 1.0)))
                        live_ret_waves = int(ns_st.get("live_ret_waves", 0))
                        live_ret_last_step = int(ns_st.get("live_ret_last_step", ck_step))
                        live_ret_vf = float(ns_st.get("live_ret_vf", float(ns_st.get("live_ret_f", 0.0))))
                        live_ret_f = float(ns_st.get("live_ret_f", 0.0))
                        live_ret_s = float(ns_st.get("live_ret_s", 0.0))
                        live_ret_var = float(ns_st.get("live_ret_var", 0.0))
                        live_ret_peak_f = float(ns_st.get("live_ret_peak_f", live_ret_f if live_ret_waves > 0 else -1e18))
                    total_updates = int(ck.get("total_updates", 0))
                    best_eval_iqm = float(ck.get("best_eval_iqm", -1e18))
                    checkpoints = list(ck.get("checkpoints", []))
                    env_steps = ck_step
                    buffer.total_steps = ck_step
                    resumed_from_ckpt = True
                    if verbose:
                        print(f"[Auto-Resume] {cfg.algo_name} | {task_id} s{seed} resumed from step={ck_step}", flush=True)
            except Exception as e:
                if verbose:
                    print(f"[Auto-Resume Warning] Failed loading {latest_pt}: {e}; starting fresh.", flush=True)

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
        min_warm_steps = eff_warmup
        if (
            cfg.credit_mode in ("td_retrace", "td_lambda")
            and cfg.collection_mode != "block_mixed"
            and not cfg.seq_include_newest
        ):
            min_warm_steps = max(eff_warmup, H_ret * N_envs)
        if not resumed_from_ckpt:
            while env_steps < min_warm_steps and env_steps < budget_steps:
                collect_one_vector_step(0, is_warmup_step=True)
                env_steps += N_envs
                if stop_requested:
                    _graceful_sigterm_exit()

        if cfg.collection_mode == "block_mixed":
            while env_steps < budget_steps:
                rem_vec = max(1, (budget_steps - env_steps + N_envs - 1) // N_envs)
                L_cur = min(L_blk_max, rem_vec)
                refresh_snapshot()
                assign_block_roles(L_cur)
                blk_t0 = buffer.ptr
                for j in range(L_cur):
                    collect_one_vector_step(j, is_warmup_step=False)
                    env_steps += N_envs
                blk_t1 = buffer.ptr

                cache = build_policy_follow_block_cache(
                    buffer.rew[:, blk_t0:blk_t1],
                    buffer.term[:, blk_t0:blk_t1],
                    buffer.done[:, blk_t0:blk_t1],
                    buffer.is_on_policy[:, blk_t0:blk_t1],
                    blk_t0,
                    cfg.gamma,
                )
                blk_r_cum[:, :L_cur].copy_(cache["r_cum"])
                blk_disc[:, :L_cur].copy_(cache["disc"])
                blk_boot_t[:, :L_cur].copy_(cache["boot_t"])
                blk_horizon[:, :L_cur].copy_(cache["horizon"])
                sync_block_scalars(blk_t0, blk_t1)

                if (not resumed_from_ckpt or buffer.ptr >= min_resume_ptr) and (
                    buffer.ptr >= H_ret or cfg.seq_include_newest or cfg.credit_mode not in ("td_retrace", "td_lambda")
                ):
                    n_upd = max(1, int(round(float(L_cur * N_envs) * utd)))
                    run_n_updates(n_upd)

                if stop_requested:
                    _graceful_sigterm_exit()

                while next_eval <= budget_steps and env_steps >= next_eval:
                    checkpoints.append(do_eval(next_eval))
                    next_eval += eval_interval
        else:
            collect_rounds = max(1, cfg.update_every_env_steps // N_envs)
            while env_steps < budget_steps:
                for _ in range(collect_rounds):
                    collect_one_vector_step(0, is_warmup_step=False)
                    env_steps += N_envs
                    if env_steps >= budget_steps:
                        break
                sync_block_scalars(0, buffer.ptr)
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

    def _first_step_above_tr(thr_val: float) -> Optional[int]:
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
        "last10pct_iqm_return": round(last10pct_iqm, 3),
        "last10pct_live_iqm_return": last10pct_live_iqm,
        "last10pct_success_rate": last10pct_succ,
        "first_step_gt100": _first_step_above_tr(100.0),
        "first_step_gt2000": _first_step_above_tr(2000.0),
        "first_step_gt4000": _first_step_above_tr(4000.0),
        "nan_count": int(nan_count),
        "final_eff_horizon": round(float(checkpoints[-1].get("eff_horizon", d_final[3])), 3),
        "mean_eff_horizon": round(float(np.mean([c.get("eff_horizon", 1.0) for c in checkpoints[1:]])), 3)
        if len(checkpoints) > 1
        else 1.0,
        "final_v_ctrl_bias": round(float(d_final[2]), 4),
        "final_lam_phys": round(float(d_final[4]), 4),
        "final_alpha": round(float(d_final[5]), 5),
        "final_log_std": round(float(d_final[6]), 4),
        "final_critic_grad_norm": round(float(d_final[9]), 4),
        "final_actor_grad_norm": round(float(d_final[11]), 5),
        "final_actor_ema_rms_drift": round(float(d_final[12]), 5),
        "final_w_gae_mean": round(float(d_final[13]), 5),
        "final_w_agpi_mean": round(float(d_final[14]), 5),
        "final_sf_c_t": round(float(d_final[15]), 6),
        "final_ns_sf_gate": round(float(d_final[16]), 4),
        "final_live_ret_gate": round(float(live_ret_gate_gpu.item()), 4),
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
