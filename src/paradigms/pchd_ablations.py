"""
Controlled Single-Factor Necessity Ablations for PCHD (`pchd_ablations.py`).

Holds architecture size, hidden widths, parameter budget, UTD (2 updates of B=256 per 16 env steps),
normalization, and random seeds (0, 1, 2) 100% IDENTICAL to `pchd_control.py`, while toggling
EXACTLY ONE ORTHODOX ASSUMPTION AT A TIME:

1. `ablate_markov_only` (Knockout Pillar 1 — Restore Orthodox Markov Point-State o_t):
   - Zeros out `tilde_delta_o_t`, `a_{t-1}`, `a_{t-2}`, and `z_sys_t` across actor, distributional
     utility, and latent physics encoder so networks see ONLY standardized current observation `tilde_o_t`.
   - Keeps identical network dimensions, Multi-Horizon Distributional Credit N=(1,5,50),
     40% 3-Step Physics Rollout Jacobian, and AR(1) exploration.

2. `ablate_1step_mse` (Knockout Pillar 2 Completely — Restore Orthodox 1-Step Bellman Scalar MSE):
   - Replaces `ExactSymExpCategorical` + N=(1,5,50) Multi-Horizon Retrace + 40% 3-step physics rollout
     with orthodox 1-step Bellman Scalar MSE:
       L = 0.5 * (Q(x_t, a_t) - [r_t + gamma * Q_targ(x_{t+1}, a_{t+1})])^2
     and 100% direct `grad_a Q(x_t, a_t)` actor optimization.
   - Keeps Causal Input `x_t` (trained via identical self-supervised physics aux model) and AR(1) intact.

3. `ablate_1step_dist` (Separate Distributional Loss vs. Multi-Horizon Credit):
   - Keeps `ExactSymExpCategorical` cross-entropy loss + Causal Input `x_t` + AR(1) exploration intact,
     but restricts credit strictly to 1-step Bellman TD (N=1 target only: r_t + gamma * U_targ(x_{t+1}, a_{t+1}),
     0 weight on N=5, 50 and 0% 3-step physics rollout Jacobian).

4. `ablate_score_pg` (Knockout Pillar 3 — Restore Score-Function Policy Gradient):
   - Keeps Causal Input `x_t` (trained continuously on replay via identical `CausalSysIDEncoder` +
     self-supervised physics aux model) and Multi-Horizon `ExactSymExpCategorical` state-value baseline V(x_t),
     but updates the actor ONLY via Score-Function Policy Gradient (`grad_theta log pi_theta(a_t | x_t) * norm(A_t)`
     with clipped off-policy importance ratio on recent collected rollouts) instead of coordinate-wise
     first-order `grad_a U` / `grad_a J_phys`.

5. `ablate_iid_noise` (Knockout Temporal Exploration Coherence — Restore Orthodox Step-Wise i.i.d. White Noise):
   - Keeps `pchd` 100% intact except setting AR(1) correlation `rho_i == 0.0` for all workers and `min_expl_std = 0.0`.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, replace
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.building_blocks import (
    CausalHistoryEvalAdapter,
    RunningMeanStd,
    SimBaTrunk,
    set_global_seed,
)
from src.envs.suite import ALL_TASKS, CORE_TASKS, TASK_SPECS, make_env
from src.eval.protocol import RESULTS_ROOT, EvalActor, evaluate_policy, save_run_result
from src.paradigms.pchd_control import (
    CausalSysIDEncoder,
    ExactSymExpCategorical,
    GPUTrajectoryBuffer,
    LocallyLinearSimBaActor,
    PCHDConfig,
    SelfSupervisedPhysicsAuxModel,
    TwinDirectDistributionalUtility,
    ZeroCenteredRMS,
    _grad_norm_tensor,
    build_pchd_cpu_eval_actor,
    scale_grad,
    sphere_norm_fixed,
)

VALID_ABLATIONS: Tuple[str, ...] = (
    "ablate_markov_only",
    "ablate_1step_mse",
    "ablate_1step_dist",
    "ablate_score_pg",
    "ablate_iid_noise",
)


class TwinDirectScalarQ(nn.Module):
    """
    Direct Uncompressed Twin Scalar Q-Networks Q_1(x_t, a_t), Q_2(x_t, a_t) for `ablate_1step_mse`.
    Matches `TwinDirectDistributionalUtility` trunk architecture (SimBaTrunk hidden_dim=384, num_blocks=2)
    with 1D scalar linear heads trained via orthodox 1-step Bellman Scalar MSE.
    """

    def __init__(
        self,
        x_dim: int,
        act_dim: int,
        hidden_dim: int = 384,
        num_blocks: int = 2,
    ):
        super().__init__()
        in_dim = x_dim + act_dim
        self.trunk1 = SimBaTrunk(in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.head1 = nn.Linear(hidden_dim, 1)
        self.trunk2 = SimBaTrunk(in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.head2 = nn.Linear(hidden_dim, 1)

        nn.init.orthogonal_(self.head1.weight, gain=0.01)
        nn.init.zeros_(self.head1.bias)
        nn.init.orthogonal_(self.head2.weight, gain=0.01)
        nn.init.zeros_(self.head2.bias)

    def forward_q(self, x: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xa = torch.cat([x, a], dim=-1)
        q1 = self.head1(self.trunk1(xa)).squeeze(-1)
        q2 = self.head2(self.trunk2(xa)).squeeze(-1)
        return q1, q2

    def target_value(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward_q(x, a)
        return torch.minimum(q1, q2)

    def actor_value(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward_q(x, a)
        return 0.75 * torch.minimum(q1, q2) + 0.25 * 0.5 * (q1 + q2)


class AblationGPUTrajectoryBuffer(GPUTrajectoryBuffer):
    """
    Extends `GPUTrajectoryBuffer` with exact pre-squash `pre_tanh_u` and `beh_sum_lp` storage
    plus CUDAGraph-safe recent rollout sampling (`recent_pg_window_per_env = 128`, i.e. 1,024 steps
    across 8 envs) for `ablate_score_pg`, without altering replay sampling for all other knockouts.
    """

    def __init__(
        self,
        num_envs: int,
        cap_per_env: int,
        obs_dim: int,
        act_dim: int,
        gamma: float,
        max_horizon: int,
        recent_window_per_env: int,
        device: torch.device,
        recent_pg_window_per_env: int = 128,
    ):
        super().__init__(
            num_envs=num_envs,
            cap_per_env=cap_per_env,
            obs_dim=obs_dim,
            act_dim=act_dim,
            gamma=gamma,
            max_horizon=max_horizon,
            recent_window_per_env=recent_window_per_env,
            device=device,
        )
        self.recent_pg_window_per_env = int(recent_pg_window_per_env)
        self.pre_tanh_u = torch.zeros((self.num_envs, self.cap, act_dim), dtype=torch.float32, device=device)
        self.beh_sum_lp = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.pg_lo_f64_gpu = torch.zeros((), dtype=torch.float64, device=device)
        self.pg_span_f64_gpu = torch.ones((), dtype=torch.float64, device=device)

    def add_step_batch_with_pg(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        next_obs: np.ndarray,
        term: np.ndarray,
        done: np.ndarray,
        expl_dev: np.ndarray,
        pre_tanh_u: Optional[torch.Tensor] = None,
        beh_sum_lp: Optional[torch.Tensor] = None,
    ) -> None:
        p = self.ptr
        if pre_tanh_u is not None:
            self.pre_tanh_u[:, p].copy_(pre_tanh_u)
        if beh_sum_lp is not None:
            self.beh_sum_lp[:, p].copy_(beh_sum_lp)
        self.add_step_batch(obs, act, rew, next_obs, term, done, expl_dev)
        pg_lo = max(0, self.ptr - self.recent_pg_window_per_env)
        self.pg_lo_f64_gpu.fill_(float(pg_lo))
        self.pg_span_f64_gpu.fill_(float(max(self.ptr - pg_lo, 1)))

    def sample_pg_batch(
        self,
        batch_size: int,
        W: int,
        N_med: int,
        N_long: int,
    ) -> Dict[str, torch.Tensor]:
        B = int(batch_size)
        u_env = torch.rand((B,), dtype=torch.float64, device=self.device)
        env_idx = torch.clamp((u_env * float(self.num_envs)).long(), 0, self.num_envs - 1)

        u_pg = torch.rand((B,), dtype=torch.float64, device=self.device)
        t_idx = torch.minimum(
            (self.pg_lo_f64_gpu + u_pg * self.pg_span_f64_gpu).long(), self.max_ptr_gpu
        )
        age_env_steps = torch.clamp(self.ptr_f32_gpu - t_idx.float(), min=0.0) * float(self.num_envs)

        s = self.ep_start[env_idx, t_idx]
        e = torch.minimum(self.ep_end[env_idx, t_idx], self.max_ptr_gpu)

        offs_hist = self._get_arange(-(W - 1), 1)
        q_hist = torch.maximum(t_idx[:, None] + offs_hist[None, :], s[:, None])
        obs_hist_part = self.obs[env_idx[:, None], q_hist]
        obs_next_1 = self.next_obs[env_idx, t_idx].unsqueeze(1)
        seq_obs = torch.cat([obs_hist_part, obs_next_1], dim=1)  # [B, W + 1, d_o]

        offs_act = self._get_arange(-(W - 1), 1)
        q_act_raw = t_idx[:, None] + offs_act[None, :]
        act_valid = (q_act_raw >= s[:, None]) & (q_act_raw <= e[:, None])
        q_act = torch.clamp(q_act_raw, s[:, None], e[:, None])
        seq_act = torch.where(
            act_valid.unsqueeze(-1),
            self.act[env_idx[:, None], q_act],
            self.zero_act,
        )  # [B, W, d_a]

        r_1 = self.rew[env_idx, t_idx]
        disc_1 = self.gamma * (1.0 - self.term[env_idx, t_idx])

        r_5, disc_5, alive_5, dev_5, bobs_5, bact_5 = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, N_med, W
        )
        r_50, disc_50, alive_50, dev_50, bobs_50, bact_50 = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, N_long, W
        )

        return {
            "seq_obs": seq_obs,
            "seq_act": seq_act,
            "pre_tanh_u": self.pre_tanh_u[env_idx, t_idx],
            "beh_sum_lp": self.beh_sum_lp[env_idx, t_idx],
            "age_env_steps": age_env_steps,
            "r_1": r_1,
            "disc_1": disc_1,
            "r_5": r_5,
            "disc_5": disc_5,
            "alive_5": alive_5,
            "dev_5": dev_5,
            "bobs_5": bobs_5,
            "bact_5": bact_5,
            "r_50": r_50,
            "disc_50": disc_50,
            "alive_50": alive_50,
            "dev_50": dev_50,
            "bobs_50": bobs_50,
            "bact_50": bact_50,
        }


class _MarkovOnlyCPUEvalModule(nn.Module):
    """TorchScript-traceable CPU deterministic controller zeroing out all non-Markov features."""

    def __init__(self, actor: LocallyLinearSimBaActor, rest_dim: int):
        super().__init__()
        self.actor = actor
        self.rest_dim = int(rest_dim)

    def forward(
        self,
        norm_delta_7: torch.Tensor,
        hist_act_7: torch.Tensor,
        norm_o_cur: torch.Tensor,
    ) -> torch.Tensor:
        zeros_rest = torch.zeros(
            (norm_o_cur.shape[0], self.rest_dim),
            dtype=norm_o_cur.dtype,
            device=norm_o_cur.device,
        )
        x_t = torch.cat([norm_o_cur, zeros_rest], dim=-1)
        mean, _ = self.actor(x_t)
        return torch.tanh(mean)


def build_markov_only_cpu_eval_actor(
    eval_policy: LocallyLinearSimBaActor,
    obs_rms: RunningMeanStd,
    delta_rms: ZeroCenteredRMS,
    obs_dim: int,
    act_dim: int,
    x_dim: int,
    history_len: int,
    obs_clip: float,
    delta_clip: float,
) -> EvalActor:
    """Snapshot TorchScript-traced deterministic CPU EvalActor seeing ONLY standardized o_t."""
    cpu_dev = torch.device("cpu")
    combined = _MarkovOnlyCPUEvalModule(
        copy.deepcopy(eval_policy).to(cpu_dev).eval(),
        rest_dim=x_dim - obs_dim,
    ).eval()

    with torch.no_grad():
        ex_nd = torch.zeros((1, history_len - 1, obs_dim), dtype=torch.float32)
        ex_ha = torch.zeros((1, history_len - 1, act_dim), dtype=torch.float32)
        ex_no = torch.zeros((1, obs_dim), dtype=torch.float32)
        traced = torch.jit.trace(combined, (ex_nd, ex_ha, ex_no), check_trace=False)

    obs_mean = obs_rms.mean.astype(np.float32).copy()
    obs_inv_std = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
    delta_inv_rms = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).copy()
    o_clip = float(obs_clip)
    d_clip = float(delta_clip)

    @torch.no_grad()
    def _policy_fn(hist_obs: np.ndarray, hist_act: np.ndarray) -> np.ndarray:
        norm_o_cur = np.clip((hist_obs[-1:] - obs_mean) * obs_inv_std, -o_clip, o_clip)
        raw_delta = hist_obs[1:] - hist_obs[:-1]
        norm_delta = np.clip(raw_delta * delta_inv_rms, -d_clip, d_clip)
        act_t = traced(
            torch.from_numpy(norm_delta).unsqueeze(0),
            torch.from_numpy(hist_act).unsqueeze(0),
            torch.from_numpy(norm_o_cur),
        )
        return np.clip(act_t.squeeze(0).numpy().astype(np.float32), -1.0, 1.0)

    return CausalHistoryEvalAdapter(
        obs_dim=obs_dim,
        act_dim=act_dim,
        history_len=history_len,
        policy_fn=_policy_fn,
        chunk_exec_steps=1,
    )


def _sample_collection_with_pre_tanh(
    actor: LocallyLinearSimBaActor,
    x: torch.Tensor,
    custom_noise: torch.Tensor,
    min_std_floor: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample squashed-Gaussian action returning `(action, det_action, pre_tanh_u, sum_log_prob)`."""
    mean, log_std = actor(x)
    det_action = torch.tanh(mean)
    std = log_std.exp()
    if min_std_floor > 0.0:
        std = torch.clamp(std, min=min_std_floor)
    eff_log_std = torch.log(std)
    u = mean + custom_noise * std
    action = torch.tanh(u)
    lp_u = -0.5 * (((u - mean) / std).pow(2) + 2.0 * eff_log_std + math.log(2.0 * math.pi))
    log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
    sum_log_prob = (lp_u - log_det_jac).sum(dim=-1)
    return action, det_action, u, sum_log_prob


def _eval_pre_tanh_log_prob(
    actor: LocallyLinearSimBaActor,
    x: torch.Tensor,
    u: torch.Tensor,
    min_std_floor: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evaluate exact squashed-Gaussian `sum_log_prob` on stored pre-squash action `u`."""
    mean, log_std = actor(x)
    std = log_std.exp()
    if min_std_floor > 0.0:
        std = torch.clamp(std, min=min_std_floor)
    eff_log_std = torch.log(std)
    lp_u = -0.5 * (((u - mean) / std).pow(2) + 2.0 * eff_log_std + math.log(2.0 * math.pi))
    log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
    sum_log_prob = (lp_u - log_det_jac).sum(dim=-1)
    return sum_log_prob, log_std


def make_ablation_config(
    algo_name: str,
    warmup_steps: int = 4_000,
    use_cuda_graph: bool = True,
) -> PCHDConfig:
    """Construct `PCHDConfig` for a specific single-factor knockout."""
    if algo_name not in VALID_ABLATIONS:
        raise ValueError(f"Unknown ablation algo_name='{algo_name}'. Expected one of {VALID_ABLATIONS}")

    base = PCHDConfig(
        algo_name=algo_name,
        warmup_steps=int(warmup_steps),
        use_cuda_graph=bool(use_cuda_graph),
    )
    if algo_name == "ablate_markov_only":
        return base
    if algo_name == "ablate_1step_mse":
        return replace(
            base,
            phys_grad_blend=0.0,
            beta_unc=0.0,
            w_short=1.0,
            w_med=0.0,
            w_long=0.0,
        )
    if algo_name == "ablate_1step_dist":
        return replace(
            base,
            phys_grad_blend=0.0,
            beta_unc=0.0,
            w_short=1.0,
            w_med=0.0,
            w_long=0.0,
        )
    if algo_name == "ablate_score_pg":
        return replace(
            base,
            phys_grad_blend=0.0,
            beta_unc=0.0,
        )
    if algo_name == "ablate_iid_noise":
        return replace(
            base,
            ar1_rho_min=0.0,
            ar1_rho_max=0.0,
            min_expl_std=0.0,
        )
    raise AssertionError(algo_name)


def train_pchd_ablation(
    task_id: str,
    seed: int = 0,
    cfg: PCHDConfig = make_ablation_config("ablate_markov_only"),
    max_steps_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_result: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train a strictly controlled single-factor PCHD knockout on `(task_id, seed)`."""
    if task_id not in TASK_SPECS:
        raise ValueError(f"Unknown task_id='{task_id}'. Valid: {ALL_TASKS}")
    if cfg.algo_name not in VALID_ABLATIONS:
        raise ValueError(f"cfg.algo_name='{cfg.algo_name}' must be one of {VALID_ABLATIONS}")

    is_markov_only = cfg.algo_name == "ablate_markov_only"
    is_1step_mse = cfg.algo_name == "ablate_1step_mse"
    is_1step_dist = cfg.algo_name == "ablate_1step_dist"
    is_score_pg = cfg.algo_name == "ablate_score_pg"

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    set_global_seed(seed)

    spec = TASK_SPECS[task_id]
    budget_steps = int(max_steps_override) if max_steps_override is not None else int(spec.budget_steps)
    eval_interval = int(eval_interval_override) if eval_interval_override is not None else int(spec.eval_interval)
    N_envs = int(cfg.num_envs)
    W = int(cfg.history_len)
    assert W == 8, "CausalSysIDEncoder 2x(kernel=4) requires W=8 (7 transitions)"
    assert budget_steps % N_envs == 0, f"budget_steps ({budget_steps}) must be divisible by num_envs ({N_envs})"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph = bool(cfg.use_cuda_graph and device.type == "cuda")

    envs = [make_env(task_id, seed=seed * 10_000 + 1 + i * 997) for i in range(N_envs)]
    obs_dim = int(envs[0].observation_space.shape[0])
    act_dim = int(envs[0].action_space.shape[0])

    pd_dim = 2 * obs_dim + 2 * act_dim
    x_dim = pd_dim + int(cfg.sysid_dim)
    markov_rest_dim = x_dim - obs_dim

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    delta_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.delta_clip)

    obs_mean_gpu = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
    obs_inv_std_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    delta_inv_rms_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)

    def sync_rms_to_gpu() -> None:
        obs_mean_gpu.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32))
        obs_inv_std_gpu.copy_(
            torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=device) + 1e-8)
        )
        delta_inv_rms_gpu.copy_(
            torch.rsqrt(torch.as_tensor(delta_rms.sq_mean, dtype=torch.float32, device=device) + 1e-6)
        )

    def norm_obs_torch(raw_o: torch.Tensor) -> torch.Tensor:
        return torch.clamp((raw_o - obs_mean_gpu) * obs_inv_std_gpu, -cfg.obs_clip, cfg.obs_clip)

    def norm_delta_torch(raw_d: torch.Tensor) -> torch.Tensor:
        return torch.clamp(raw_d * delta_inv_rms_gpu, -cfg.delta_clip, cfg.delta_clip)

    rew_dist = ExactSymExpCategorical(
        num_bins=cfg.num_bins,
        vmin_symlog=cfg.vmin_symlog,
        vmax_symlog=cfg.vmax_symlog,
        smooth_eps=0.0,
    ).to(device)
    val_dist = ExactSymExpCategorical(
        num_bins=cfg.num_bins,
        vmin_symlog=cfg.vmin_symlog,
        vmax_symlog=cfg.vmax_symlog,
        smooth_eps=cfg.target_smooth_eps,
    ).to(device)

    sysid_enc = CausalSysIDEncoder(
        obs_dim=obs_dim, act_dim=act_dim, hidden_dim=cfg.sysid_hidden, out_dim=cfg.sysid_dim
    ).to(device)
    sysid_targ = copy.deepcopy(sysid_enc).to(device)
    for p in sysid_targ.parameters():
        p.requires_grad_(False)

    phys_model = SelfSupervisedPhysicsAuxModel(
        x_dim=x_dim,
        obs_dim=obs_dim,
        act_dim=act_dim,
        latent_dim=cfg.phys_latent_dim,
        hidden_dim=cfg.phys_hidden_dim,
        ensemble_size=cfg.phys_ensemble,
        num_blocks=cfg.num_blocks,
        num_bins=cfg.num_bins,
    ).to(device)
    phys_enc_targ_trunk = copy.deepcopy(phys_model.enc_trunk).to(device)
    phys_enc_targ_proj = copy.deepcopy(phys_model.enc_proj).to(device)
    for p in list(phys_enc_targ_trunk.parameters()) + list(phys_enc_targ_proj.parameters()):
        p.requires_grad_(False)

    if is_1step_mse:
        utility: Any = TwinDirectScalarQ(
            x_dim=x_dim,
            act_dim=act_dim,
            hidden_dim=cfg.control_hidden_dim,
            num_blocks=cfg.num_blocks,
        ).to(device)
    else:
        utility = TwinDirectDistributionalUtility(
            x_dim=x_dim,
            act_dim=act_dim,
            hidden_dim=cfg.control_hidden_dim,
            num_blocks=cfg.num_blocks,
            num_bins=cfg.num_bins,
        ).to(device)
    utility_targ = copy.deepcopy(utility).to(device)
    for p in utility_targ.parameters():
        p.requires_grad_(False)

    actor = LocallyLinearSimBaActor(
        x_dim=x_dim,
        pd_dim=pd_dim,
        act_dim=act_dim,
        hidden_dim=cfg.control_hidden_dim,
        num_blocks=cfg.num_blocks,
        log_std_min=cfg.log_std_min,
        log_std_max=cfg.log_std_max,
    ).to(device)
    actor_ema = copy.deepcopy(actor).to(device)
    for p in actor_ema.parameters():
        p.requires_grad_(False)

    log_alpha = nn.Parameter(
        torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=device)
    )

    sysid_params = list(sysid_enc.parameters())
    phys_params = list(phys_model.parameters())
    all_phys_sysid_params = sysid_params + phys_params
    u_params = list(utility.parameters())
    all_critic_phys_params = all_phys_sysid_params + u_params
    actor_params = list(actor.parameters())
    frozen_for_actor = phys_params + u_params

    u_opt = torch.optim.AdamW(
        u_params, lr=cfg.lr, weight_decay=1e-4, capturable=use_graph, foreach=True
    )
    phys_opt = torch.optim.AdamW(
        [
            {"params": sysid_params, "lr": cfg.lr * cfg.sysid_lr_scale, "weight_decay": 1e-4},
            {"params": phys_params, "lr": cfg.lr, "weight_decay": 1e-4},
        ],
        capturable=use_graph,
        foreach=True,
    )
    actor_opt = torch.optim.AdamW(
        actor_params, lr=cfg.lr, weight_decay=1e-5, capturable=use_graph, foreach=True
    )
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.lr, capturable=use_graph, foreach=True)

    sysid_p_t = tuple(sysid_enc.parameters())
    sysid_tp_t = tuple(sysid_targ.parameters())
    p_enc_p_t = tuple(list(phys_model.enc_trunk.parameters()) + list(phys_model.enc_proj.parameters()))
    p_enc_tp_t = tuple(list(phys_enc_targ_trunk.parameters()) + list(phys_enc_targ_proj.parameters()))
    u_p_t = tuple(utility.parameters())
    u_tp_t = tuple(utility_targ.parameters())
    actor_p_t = tuple(actor.parameters())
    actor_ema_p_t = tuple(actor_ema.parameters())

    with torch.no_grad():
        _td = torch.randn(4, 7 + cfg.phys_horizon, obs_dim, device=device)
        _ta = torch.randn(4, 7 + cfg.phys_horizon, act_dim, device=device)
        _so = sysid_enc.forward_sequence(_td, _ta)
        _w0 = sysid_enc.forward_single(_td[:, :7], _ta[:, :7])
        _wl = sysid_enc.forward_single(
            _td[:, cfg.phys_horizon : cfg.phys_horizon + 7],
            _ta[:, cfg.phys_horizon : cfg.phys_horizon + 7],
        )
        _err = max(float((_so[:, 0] - _w0).abs().max().item()), float((_so[:, -1] - _wl).abs().max().item()))
        if _err > 1e-3:
            raise RuntimeError(f"CausalSysIDEncoder sequence/single parity mismatch: {_err}")

    cap_per_env = (budget_steps // N_envs) + 1024
    max_h = max(cfg.phys_horizon, cfg.med_horizon, cfg.long_horizon)
    buffer = AblationGPUTrajectoryBuffer(
        num_envs=N_envs,
        cap_per_env=cap_per_env,
        obs_dim=obs_dim,
        act_dim=act_dim,
        gamma=cfg.gamma,
        max_horizon=max_h,
        recent_window_per_env=cfg.recent_window_per_env,
        device=device,
        recent_pg_window_per_env=128,
    )

    M = cfg.phys_ensemble
    B = cfg.batch_size
    K_phys = cfg.phys_horizon
    idx05 = max(0, int(0.05 * (B - 1)))
    idx95 = min(B - 1, int(0.95 * (B - 1)))

    # Pre-allocated static zero tensors for CUDAGraph-clean ablation masking
    zeros_rest_b = torch.zeros((B, markov_rest_dim), dtype=torch.float32, device=device)
    zeros_rest_2b = torch.zeros((2 * B, markov_rest_dim), dtype=torch.float32, device=device)
    zeros_rest_bk = torch.zeros((B, K_phys, markov_rest_dim), dtype=torch.float32, device=device)
    zeros_obs_b = torch.zeros((B, obs_dim), dtype=torch.float32, device=device)
    zeros_act_b = torch.zeros((B, act_dim), dtype=torch.float32, device=device)
    zeros_act_3b = torch.zeros((3 * B, act_dim), dtype=torch.float32, device=device)
    zeros_env_rest = torch.zeros((N_envs, markov_rest_dim), dtype=torch.float32, device=device)

    def build_x_target_from_window(b_obs: torch.Tensor, b_act: torch.Tensor) -> torch.Tensor:
        no = norm_obs_torch(b_obs[:, -1])
        if is_markov_only:
            return torch.cat([no, zeros_rest_2b], dim=-1)
        nd_7 = norm_delta_torch(b_obs[:, 1:] - b_obs[:, :-1])
        z_sys = sysid_targ.forward_single(nd_7, b_act)
        return torch.cat([no, nd_7[:, -1], b_act[:, -1], b_act[:, -2], z_sys], dim=-1)

    def encode_phys_target(x_targ: torch.Tensor) -> torch.Tensor:
        return sphere_norm_fixed(
            phys_enc_targ_proj(phys_enc_targ_trunk(x_targ)), phys_model.sphere_radius
        )

    def eval_3step_physics_rollout(
        h_init_ens: torch.Tensor,
        a0_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        a0_ens = a0_in.unsqueeze(0).expand(M, -1, -1)
        h_1, r0_log, c0_log = phys_model.step(h_init_ens, a0_ens)
        r_0 = rew_dist.decode(r0_log)
        c_0 = torch.sigmoid(c0_log)
        v_1 = phys_model.conservative_latent_value(h_1, val_dist)
        g_1 = r_0 + cfg.gamma * c_0 * v_1

        h_1_in = scale_grad(h_1, 0.85)
        a1_ens = phys_model.predict_mirror_action(h_1_in)
        h_2, r1_log, c1_log = phys_model.step(h_1_in, a1_ens)
        r_1_hat = rew_dist.decode(r1_log)
        c_1_hat = torch.sigmoid(c1_log)
        v_2 = phys_model.conservative_latent_value(h_2, val_dist)
        disc_1 = cfg.gamma * c_0
        disc_2 = disc_1 * (cfg.gamma * c_1_hat)
        g_2 = r_0 + disc_1 * r_1_hat + disc_2 * v_2

        h_2_in = scale_grad(h_2, 0.85)
        a2_ens = phys_model.predict_mirror_action(h_2_in)
        h_3, r2_log, c2_log = phys_model.step(h_2_in, a2_ens)
        r_2_hat = rew_dist.decode(r2_log)
        c_2_hat = torch.sigmoid(c2_log)
        v_3 = phys_model.conservative_latent_value(h_3, val_dist)
        disc_3 = disc_2 * (cfg.gamma * c_2_hat)
        g_3 = r_0 + disc_1 * r_1_hat + disc_2 * r_2_hat + disc_3 * v_3

        j_phys = (0.35 * g_1 + 0.35 * g_2 + 0.30 * g_3).mean(dim=0)
        disagree = (
            h_1.var(dim=0, unbiased=False).mean(dim=-1)
            + h_2.var(dim=0, unbiased=False).mean(dim=-1)
            + h_3.var(dim=0, unbiased=False).mean(dim=-1)
        ) / 3.0
        return j_phys, disagree

    def build_eval_actor() -> EvalActor:
        if is_markov_only:
            return build_markov_only_cpu_eval_actor(
                actor_ema,
                obs_rms,
                delta_rms,
                obs_dim,
                act_dim,
                x_dim,
                W,
                cfg.obs_clip,
                cfg.delta_clip,
            )
        return build_pchd_cpu_eval_actor(
            sysid_enc,
            actor_ema,
            obs_rms,
            delta_rms,
            obs_dim,
            act_dim,
            W,
            cfg.obs_clip,
            cfg.delta_clip,
        )

    ret_scale_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    ret_ema_decay = torch.tensor(0.0, dtype=torch.float32, device=device)
    diag_buf = torch.zeros((15,), dtype=torch.float32, device=device)

    def run_learner_cycle() -> None:
        for iter_i in range(cfg.iters_per_update):
            batch = buffer.sample_batch(
                batch_size=B,
                W=W,
                K_phys=K_phys,
                N_med=cfg.med_horizon,
                N_long=cfg.long_horizon,
                recent_frac=cfg.recent_batch_frac,
            )
            seq_obs = batch["seq_obs"]        # [B, W + K_phys, d_o]
            seq_act = batch["seq_act"]        # [B, W - 1 + K_phys, d_a]
            valid_phys = batch["valid_phys"]  # [B, K_phys]
            fut_rew = batch["fut_rew"]        # [B, K_phys]
            fut_term = batch["fut_term"]      # [B, K_phys]

            norm_seq_o = norm_obs_torch(seq_obs)
            norm_seq_d = norm_delta_torch(seq_obs[:, 1:] - seq_obs[:, :-1])

            o_0 = norm_seq_o[:, W - 1]
            d_0 = norm_seq_d[:, W - 2]
            a_prev1_0 = seq_act[:, W - 2]
            a_prev2_0 = seq_act[:, W - 3]
            a_0 = seq_act[:, W - 1]

            if is_markov_only:
                x_0_ctrl = torch.cat([o_0, zeros_rest_b], dim=-1)
                x_0_phys = x_0_ctrl
            else:
                z_sys_seq = sysid_enc.forward_sequence(norm_seq_d, seq_act)
                z_sys_0 = z_sys_seq[:, 0]
                x_0_ctrl = torch.cat([o_0, d_0, a_prev1_0, a_prev2_0, z_sys_0.detach()], dim=-1)
                x_0_phys = torch.cat([o_0, d_0, a_prev1_0, a_prev2_0, z_sys_0], dim=-1)

            h_0 = phys_model.encode(x_0_phys)

            with torch.no_grad():
                if is_markov_only:
                    x_boot_1 = torch.cat([norm_seq_o[:, W], zeros_rest_b], dim=-1)
                else:
                    z_sys_targ_seq = sysid_targ.forward_sequence(norm_seq_d, seq_act)
                    x_boot_1 = torch.cat(
                        [
                            norm_seq_o[:, W],
                            norm_seq_d[:, W - 1],
                            a_0,
                            a_prev1_0,
                            z_sys_targ_seq[:, 1],
                        ],
                        dim=-1,
                    )
                bobs_5_50 = torch.cat([batch["bobs_5"], batch["bobs_50"]], dim=0)
                bact_5_50 = torch.cat([batch["bact_5"], batch["bact_50"]], dim=0)
                x_boot_5_50 = build_x_target_from_window(bobs_5_50, bact_5_50)
                x_boot_all = torch.cat([x_boot_1, x_boot_5_50], dim=0)

                if is_score_pg:
                    # State-value baseline V(x): conditioned strictly on x (zero action slot)
                    v_boot_all = utility_targ.target_value(x_boot_all, zeros_act_3b, val_dist)
                elif is_1step_mse:
                    a_boot_all, _, _, _ = actor_ema.sample_with_centerline(x_boot_all)
                    v_boot_all = utility_targ.target_value(x_boot_all, a_boot_all)
                else:
                    a_boot_all, _, _, _ = actor_ema.sample_with_centerline(x_boot_all)
                    v_boot_all = utility_targ.target_value(x_boot_all, a_boot_all, val_dist)

                v_1, v_5, v_50 = torch.chunk(v_boot_all, 3, dim=0)
                y_1 = batch["r_1"] + batch["disc_1"] * v_1
                y_5 = batch["r_5"] + batch["disc_5"] * v_5
                y_50 = batch["r_50"] + batch["disc_50"] * v_50

                if is_1step_mse:
                    w50_eff_vec = torch.zeros_like(y_1)
                elif is_1step_dist:
                    p_tgt = val_dist.encode(y_1)
                    w50_eff_vec = torch.zeros_like(y_1)
                else:
                    age_term = batch["age_env_steps"] / cfg.recency_tau_steps
                    c_ret_5 = torch.exp(-cfg.retrace_kappa * batch["dev_5"] - age_term)
                    c_ret_50 = torch.exp(-cfg.retrace_kappa * batch["dev_50"] - age_term)

                    g_5 = torch.where(
                        y_5 >= y_1,
                        torch.clamp(c_ret_5, min=cfg.optimistic_gate_floor),
                        torch.maximum(c_ret_5, cfg.alive_anchor_floor * batch["alive_5"]),
                    )
                    g_50 = torch.where(
                        y_50 >= y_1,
                        torch.clamp(c_ret_50, min=cfg.optimistic_gate_floor),
                        torch.maximum(c_ret_50, cfg.alive_anchor_floor * batch["alive_50"]),
                    )

                    tw_1 = torch.full_like(age_term, cfg.w_short)
                    tw_5 = cfg.w_med * g_5
                    tw_50 = cfg.w_long * g_50
                    tw_sum = tw_1 + tw_5 + tw_50 + 1e-8
                    nw_1 = (tw_1 / tw_sum).unsqueeze(-1)
                    nw_5 = (tw_5 / tw_sum).unsqueeze(-1)
                    nw_50 = (tw_50 / tw_sum).unsqueeze(-1)
                    w50_eff_vec = tw_50 / tw_sum

                    p_tgt = (
                        nw_1 * val_dist.encode(y_1)
                        + nw_5 * val_dist.encode(y_5)
                        + nw_50 * val_dist.encode(y_50)
                    )

                o_fut = norm_seq_o[:, W : W + K_phys]
                d_fut = norm_seq_d[:, W - 1 : W - 1 + K_phys]
                if is_markov_only:
                    x_fut_targ = torch.cat([o_fut, zeros_rest_bk], dim=-1)
                else:
                    ap1_fut = seq_act[:, W - 1 : W - 1 + K_phys]
                    ap2_fut = seq_act[:, W - 2 : W - 2 + K_phys]
                    x_fut_targ = torch.cat([o_fut, d_fut, ap1_fut, ap2_fut, z_sys_targ_seq[:, 1:]], dim=-1)
                h_fut_targ = encode_phys_target(x_fut_targ)
                pi_det_tgt = actor.act_deterministic(x_0_ctrl)

            # 1. Critic Update (Scalar 1-Step MSE, 1-Step Distributional, State-Value V(x), or Full PCHD)
            if is_1step_mse:
                q1_pred, q2_pred = utility.forward_q(x_0_ctrl, a_0)
                u_loss = 0.5 * F.mse_loss(q1_pred, y_1) + 0.5 * F.mse_loss(q2_pred, y_1)
            elif is_score_pg:
                u1_logits, u2_logits = utility.forward_logits(x_0_ctrl, zeros_act_b)
                u_loss = val_dist.ce_from_probs(u1_logits, p_tgt) + val_dist.ce_from_probs(u2_logits, p_tgt)
            else:
                u1_logits, u2_logits = utility.forward_logits(x_0_ctrl, a_0)
                u_loss = val_dist.ce_from_probs(u1_logits, p_tgt) + val_dist.ce_from_probs(u2_logits, p_tgt)

            u_opt.zero_grad(set_to_none=False)
            u_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    u_gn_t = _grad_norm_tensor(u_params)
                    if is_1step_mse:
                        u_pred_mean = 0.5 * (q1_pred.detach() + q2_pred.detach())
                    else:
                        u_pred_mean = 0.5 * (
                            val_dist.decode(u1_logits.detach()) + val_dist.decode(u2_logits.detach())
                        )
                    w50_mean_t = w50_eff_vec.mean()
            nn.utils.clip_grad_norm_(u_params, cfg.max_grad_norm, foreach=True)
            u_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(u_tp_t, u_p_t, cfg.tau)

            # 2. Self-Supervised 3-Step Physics Update (trains z_sys_t in Pillar 1 & rollout model in Pillar 2/3)
            kin_0_tgt = torch.cat([o_0, zeros_obs_b if is_markov_only else d_0], dim=-1)
            kin_loss = F.smooth_l1_loss(phys_model.kin_decoder(h_0), kin_0_tgt)

            lat_loss = torch.zeros((), dtype=torch.float32, device=device)
            rew_loss = torch.zeros((), dtype=torch.float32, device=device)
            cont_loss = torch.zeros((), dtype=torch.float32, device=device)

            h_curr = h_0.unsqueeze(0).expand(M, -1, -1)
            alive_mask = torch.ones((B,), dtype=torch.float32, device=device)
            step_norm = 0.0

            for k in range(K_phys):
                sw = 0.9 ** k
                step_norm += sw
                mask_k = valid_phys[:, k] * alive_mask
                msum = mask_k.sum() + 1e-6

                ak_ens = seq_act[:, (W - 1) + k].unsqueeze(0).expand(M, -1, -1)
                h_next, r_logits, c_logits = phys_model.step(h_curr, ak_ens)

                r_tgt_p = rew_dist.encode(fut_rew[:, k]).unsqueeze(0)
                ce_r = -torch.sum(r_tgt_p * F.log_softmax(r_logits, dim=-1), dim=-1)
                rew_loss = rew_loss + sw * (ce_r * mask_k.unsqueeze(0)).sum() / (M * msum)

                c_tgt = (1.0 - fut_term[:, k]).unsqueeze(0).expand(M, -1)
                bce_c = F.binary_cross_entropy_with_logits(c_logits, c_tgt, reduction="none")
                cont_loss = cont_loss + sw * (bce_c * mask_k.unsqueeze(0)).sum() / (M * msum)

                nt_mask = mask_k * (1.0 - fut_term[:, k])
                nt_sum = nt_mask.sum() + 1e-6

                sq_lat = (h_next - h_fut_targ[:, k].unsqueeze(0)).pow(2).mean(dim=-1)
                lat_loss = lat_loss + sw * (sq_lat * nt_mask.unsqueeze(0)).sum() / (M * nt_sum)

                d_k_part = zeros_obs_b if is_markov_only else d_fut[:, k]
                kin_k_tgt = torch.cat([o_fut[:, k], d_k_part], dim=-1).unsqueeze(0).expand(M, -1, -1)
                kin_err = F.smooth_l1_loss(phys_model.kin_decoder(h_next), kin_k_tgt, reduction="none").mean(dim=-1)
                kin_loss = kin_loss + sw * (kin_err * nt_mask.unsqueeze(0)).sum() / (M * nt_sum)

                h_curr = h_next
                alive_mask = alive_mask * (1.0 - fut_term[:, k])

            lat_loss = lat_loss / step_norm
            rew_loss = rew_loss / step_norm
            cont_loss = cont_loss / step_norm
            kin_loss = kin_loss / (1.0 + step_norm)

            vl1, vl2 = phys_model.predict_value_logits(h_0.detach())
            if is_1step_mse:
                v_lat_loss = 0.0 * (vl1.sum() + vl2.sum())
            else:
                v_lat_loss = val_dist.ce_from_probs(vl1, p_tgt) + val_dist.ce_from_probs(vl2, p_tgt)
            pi_mirror_loss = F.mse_loss(phys_model.predict_mirror_action(h_0.detach()), pi_det_tgt)

            phys_total_loss = (
                2.0 * kin_loss
                + 1.5 * lat_loss
                + 1.0 * rew_loss
                + 0.5 * cont_loss
                + 0.5 * v_lat_loss
                + 0.5 * pi_mirror_loss
            )

            phys_opt.zero_grad(set_to_none=False)
            phys_total_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    p_gn_t = _grad_norm_tensor(all_phys_sysid_params)
            nn.utils.clip_grad_norm_(all_phys_sysid_params, cfg.max_grad_norm, foreach=True)
            phys_opt.step()

            with torch.no_grad():
                torch._foreach_lerp_(sysid_tp_t, sysid_p_t, cfg.tau)
                torch._foreach_lerp_(p_enc_tp_t, p_enc_p_t, cfg.tau)

            # 3. Actor Update (Score-Function PG for `ablate_score_pg`, First-Order Vector Gradient otherwise)
            if is_score_pg:
                pg_batch = buffer.sample_pg_batch(
                    batch_size=B,
                    W=W,
                    N_med=cfg.med_horizon,
                    N_long=cfg.long_horizon,
                )
                with torch.no_grad():
                    pg_norm_o = norm_obs_torch(pg_batch["seq_obs"])  # [B, W + 1, d_o]
                    pg_norm_d = norm_delta_torch(pg_batch["seq_obs"][:, 1:] - pg_batch["seq_obs"][:, :-1])  # [B, W, d_o]
                    pg_seq_act = pg_batch["seq_act"]  # [B, W, d_a]

                    z_pg_0 = sysid_enc.forward_single(pg_norm_d[:, :7], pg_seq_act[:, :7])
                    x_pg = torch.cat(
                        [
                            pg_norm_o[:, W - 1],
                            pg_norm_d[:, W - 2],
                            pg_seq_act[:, W - 2],
                            pg_seq_act[:, W - 3],
                            z_pg_0,
                        ],
                        dim=-1,
                    )

                    z_pg_targ_1 = sysid_targ.forward_single(pg_norm_d[:, 1:8], pg_seq_act[:, 1:8])
                    x_boot_1_pg = torch.cat(
                        [
                            pg_norm_o[:, W],
                            pg_norm_d[:, W - 1],
                            pg_seq_act[:, W - 1],
                            pg_seq_act[:, W - 2],
                            z_pg_targ_1,
                        ],
                        dim=-1,
                    )
                    bobs_5_50_pg = torch.cat([pg_batch["bobs_5"], pg_batch["bobs_50"]], dim=0)
                    bact_5_50_pg = torch.cat([pg_batch["bact_5"], pg_batch["bact_50"]], dim=0)
                    x_boot_5_50_pg = build_x_target_from_window(bobs_5_50_pg, bact_5_50_pg)
                    x_boot_all_pg = torch.cat([x_boot_1_pg, x_boot_5_50_pg], dim=0)

                    vp_1, vp_5, vp_50 = torch.chunk(
                        utility_targ.target_value(x_boot_all_pg, zeros_act_3b, val_dist), 3, dim=0
                    )
                    yp_1 = pg_batch["r_1"] + pg_batch["disc_1"] * vp_1
                    yp_5 = pg_batch["r_5"] + pg_batch["disc_5"] * vp_5
                    yp_50 = pg_batch["r_50"] + pg_batch["disc_50"] * vp_50

                    age_pg = pg_batch["age_env_steps"] / cfg.recency_tau_steps
                    cret_5_pg = torch.exp(-cfg.retrace_kappa * pg_batch["dev_5"] - age_pg)
                    cret_50_pg = torch.exp(-cfg.retrace_kappa * pg_batch["dev_50"] - age_pg)

                    g5_pg = torch.where(
                        yp_5 >= yp_1,
                        torch.clamp(cret_5_pg, min=cfg.optimistic_gate_floor),
                        torch.maximum(cret_5_pg, cfg.alive_anchor_floor * pg_batch["alive_5"]),
                    )
                    g50_pg = torch.where(
                        yp_50 >= yp_1,
                        torch.clamp(cret_50_pg, min=cfg.optimistic_gate_floor),
                        torch.maximum(cret_50_pg, cfg.alive_anchor_floor * pg_batch["alive_50"]),
                    )
                    tw1_pg = torch.full_like(age_pg, cfg.w_short)
                    tw5_pg = cfg.w_med * g5_pg
                    tw50_pg = cfg.w_long * g50_pg
                    tws_pg = tw1_pg + tw5_pg + tw50_pg + 1e-8

                    g_mh_pg = (tw1_pg * yp_1 + tw5_pg * yp_5 + tw50_pg * yp_50) / tws_pg
                    v_base_pg = utility.actor_value(x_pg, zeros_act_b, val_dist)
                    adv_pg = g_mh_pg - v_base_pg
                    adv_std = adv_pg.std()
                    norm_adv_pg = (adv_pg - adv_pg.mean()) / (adv_std + 1e-6)

                new_sum_lp, _ = _eval_pre_tanh_log_prob(
                    actor, x_pg, pg_batch["pre_tanh_u"], cfg.min_expl_std
                )
                log_ratio = torch.clamp(new_sum_lp - pg_batch["beh_sum_lp"], -10.0, 10.0)
                ratio = torch.exp(log_ratio)
                pg_surr1 = ratio * norm_adv_pg
                pg_surr2 = torch.clamp(ratio, 0.8, 1.2) * norm_adv_pg
                pg_surr = torch.minimum(pg_surr1, pg_surr2)

                _, _, mean_lp, lstd = actor.sample_with_centerline(x_pg)
                alpha_val = log_alpha.exp().detach()
                actor_obj = (pg_surr / float(act_dim)) - alpha_val * mean_lp
                actor_loss = -actor_obj.mean()

                actor_opt.zero_grad(set_to_none=False)
                actor_loss.backward()
                if iter_i == cfg.iters_per_update - 1:
                    with torch.no_grad():
                        a_gn_t = _grad_norm_tensor(actor_params)
                nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=True)
                actor_opt.step()

                with torch.no_grad():
                    torch._foreach_lerp_(actor_ema_p_t, actor_p_t, cfg.actor_ema_tau)
                    j_combined_diag = v_base_pg.mean()
                    s_eff_diag = adv_std
                    disagree_diag = (torch.abs(ratio.detach() - 1.0) > 0.2).float().mean()
            else:
                for p in frozen_for_actor:
                    p.requires_grad_(False)

                x_actor = x_0_ctrl.detach()
                pi_stoch, pi_det, mean_lp, lstd = actor.sample_with_centerline(x_actor)

                x_2b = torch.cat([x_actor, x_actor], dim=0)
                a_2b = torch.cat([pi_stoch, pi_det], dim=0)

                if is_1step_mse:
                    j_dir_2b = utility.actor_value(x_2b, a_2b)
                else:
                    j_dir_2b = utility.actor_value(x_2b, a_2b, val_dist)

                eta = float(cfg.phys_grad_blend)
                if eta > 0.0:
                    h_start = h_0.detach().unsqueeze(0).expand(M, -1, -1)
                    h_2b = torch.cat([h_start, h_start], dim=1)
                    j_phys_2b, disagree_2b = eval_3step_physics_rollout(h_2b, a_2b)
                    j_blend_2b = (1.0 - eta) * j_dir_2b + eta * j_phys_2b
                    dis_stoch, dis_det_c = torch.chunk(disagree_2b, 2, dim=0)
                else:
                    j_blend_2b = j_dir_2b
                    dis_stoch = torch.zeros_like(pi_stoch[:, 0])
                    dis_det_c = dis_stoch

                j_stoch, j_det_c = torch.chunk(j_blend_2b, 2, dim=0)
                w_det = float(cfg.det_centerline_weight)
                j_combined = (1.0 - w_det) * j_stoch + w_det * j_det_c
                disagree = (1.0 - w_det) * dis_stoch + w_det * dis_det_c

                with torch.no_grad():
                    j_d = j_combined.detach()
                    sorted_j, _ = torch.sort(j_d)
                    p_span = sorted_j[idx95] - sorted_j[idx05]
                    std_span = 2.0 * j_d.std()
                    batch_scale = torch.clamp(torch.maximum(p_span, std_span), min=0.05)
                    ret_scale_ema.mul_(ret_ema_decay).add_((1.0 - ret_ema_decay) * batch_scale)
                    s_eff = torch.clamp(ret_scale_ema, min=0.05)

                alpha_val = log_alpha.exp().detach()
                actor_obj = (j_combined / s_eff) - cfg.beta_unc * disagree - alpha_val * mean_lp
                actor_loss = -actor_obj.mean()

                actor_opt.zero_grad(set_to_none=False)
                actor_loss.backward()
                if iter_i == cfg.iters_per_update - 1:
                    with torch.no_grad():
                        a_gn_t = _grad_norm_tensor(actor_params)
                nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=True)
                actor_opt.step()

                with torch.no_grad():
                    torch._foreach_lerp_(actor_ema_p_t, actor_p_t, cfg.actor_ema_tau)
                    j_combined_diag = j_combined.detach().mean()
                    s_eff_diag = s_eff.detach()
                    disagree_diag = disagree.detach().mean()

                for p in frozen_for_actor:
                    p.requires_grad_(True)

            alpha_loss = -(log_alpha * (mean_lp.detach().mean() + cfg.target_entropy_per_dim))
            alpha_opt.zero_grad(set_to_none=False)
            alpha_loss.backward()
            alpha_opt.step()
            with torch.no_grad():
                log_alpha.clamp_(math.log(1e-4), math.log(0.25))

        with torch.no_grad():
            diag_buf[0] = u_loss.detach()
            diag_buf[1] = kin_loss.detach()
            diag_buf[2] = lat_loss.detach()
            diag_buf[3] = rew_loss.detach()
            diag_buf[4] = u_pred_mean.mean()
            diag_buf[5] = (u_pred_mean - y_50).abs().mean()
            diag_buf[6] = w50_mean_t
            diag_buf[7] = j_combined_diag
            diag_buf[8] = s_eff_diag
            diag_buf[9] = disagree_diag
            diag_buf[10] = log_alpha.exp().detach().squeeze(0)
            diag_buf[11] = lstd.detach().mean()
            diag_buf[12] = u_gn_t
            diag_buf[13] = p_gn_t
            diag_buf[14] = a_gn_t

    learner_graph: Optional[torch.cuda.CUDAGraph] = None

    def capture_learner_graph() -> torch.cuda.CUDAGraph:
        for p in all_critic_phys_params + actor_params + [log_alpha]:
            if p.grad is None:
                p.grad = torch.zeros_like(p)

        run_learner_cycle()
        with torch.no_grad():
            ret_ema_decay.fill_(0.99)

        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(2):
                run_learner_cycle()
        torch.cuda.current_stream().wait_stream(side_stream)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run_learner_cycle()
        return g

    # Initialize vectorized training environments
    obs = np.stack([e.reset(seed=seed * 10_000 + 1 + i * 997)[0] for i, e in enumerate(envs)], axis=0)
    obs_rms.update(obs)
    sync_rms_to_gpu()

    obs_win = np.repeat(obs[:, None, :], W, axis=1).astype(np.float32)
    act_win = np.zeros((N_envs, W - 1, act_dim), dtype=np.float32)
    rng = np.random.default_rng(seed * 7919 + 31)

    ar_rhos = np.linspace(cfg.ar1_rho_min, cfg.ar1_rho_max, N_envs, dtype=np.float32)[:, None]
    ar_innovs = np.sqrt(np.maximum(1.0 - ar_rhos * ar_rhos, 0.0)).astype(np.float32)
    ar_noise = rng.standard_normal((N_envs, act_dim)).astype(np.float32)

    t_start = time.perf_counter()
    checkpoints: List[Dict[str, Any]] = []

    eval_actor0 = build_eval_actor()
    ev0 = evaluate_policy(task_id, eval_actor0, num_episodes=cfg.eval_episodes)
    ckpt0 = {
        "step": 0,
        "wall_time_sec": round(float(time.perf_counter() - t_start), 3),
        **ev0,
    }
    checkpoints.append(ckpt0)
    if verbose:
        print(
            f"[{cfg.algo_name} | {task_id} | seed={seed}] step=0/{budget_steps} "
            f"IQM={ev0['iqm_return']:.2f} Mean={ev0['mean_return']:.2f} t={ckpt0['wall_time_sec']:.1f}s",
            flush=True,
        )

    env_steps = 0
    total_u_grad_steps = 0
    total_actor_grad_steps = 0
    nan_detected = False

    next_obs_buf = np.empty_like(obs)
    rew_buf = np.empty((N_envs,), dtype=np.float32)
    term_buf = np.empty((N_envs,), dtype=np.float32)
    done_buf = np.empty((N_envs,), dtype=bool)
    warm_expl_dev = np.ones((N_envs,), dtype=np.float32)

    obs_rms_staging: List[np.ndarray] = []
    delta_rms_staging: List[np.ndarray] = []

    while env_steps < budget_steps:
        ar_noise = (
            ar_rhos * ar_noise
            + ar_innovs * rng.standard_normal((N_envs, act_dim)).astype(np.float32)
        )
        u_step_gpu: Optional[torch.Tensor] = None
        beh_lp_step_gpu: Optional[torch.Tensor] = None

        if env_steps < cfg.warmup_steps:
            u_warm_np = (1.15 * ar_noise).astype(np.float32)
            actions = np.tanh(u_warm_np).astype(np.float32)
            expl_dev_step = warm_expl_dev
            if is_score_pg:
                with torch.no_grad():
                    u_step_gpu = torch.as_tensor(u_warm_np, dtype=torch.float32, device=device)
                    lp_u_w = -0.5 * (
                        (u_step_gpu / 1.15).pow(2)
                        + 2.0 * math.log(1.15)
                        + math.log(2.0 * math.pi)
                    )
                    ldj_w = 2.0 * (math.log(2.0) - u_step_gpu - F.softplus(-2.0 * u_step_gpu))
                    beh_lp_step_gpu = (lp_u_w - ldj_w).sum(dim=-1)
        else:
            with torch.no_grad():
                ow_t = torch.as_tensor(obs_win, dtype=torch.float32, device=device)
                no_cur = norm_obs_torch(ow_t[:, -1])
                if is_markov_only:
                    x_t = torch.cat([no_cur, zeros_env_rest], dim=-1)
                else:
                    aw_t = torch.as_tensor(act_win, dtype=torch.float32, device=device)
                    nd_7 = norm_delta_torch(ow_t[:, 1:] - ow_t[:, :-1])
                    z_sys_t = sysid_enc.forward_single(nd_7, aw_t)
                    x_t = torch.cat([no_cur, nd_7[:, -1], aw_t[:, -1], aw_t[:, -2], z_sys_t], dim=-1)

                noise_t = torch.as_tensor(ar_noise, dtype=torch.float32, device=device)
                if is_score_pg:
                    act_t, det_t, u_step_gpu, beh_lp_step_gpu = _sample_collection_with_pre_tanh(
                        actor, x_t, custom_noise=noise_t, min_std_floor=cfg.min_expl_std
                    )
                else:
                    act_t, det_t, _, _ = actor.sample_with_centerline(
                        x_t, custom_noise=noise_t, min_std_floor=cfg.min_expl_std
                    )
                dev_t = (act_t - det_t).pow(2).mean(dim=-1)
                actions = act_t.cpu().numpy().astype(np.float32)
                expl_dev_step = dev_t.cpu().numpy().astype(np.float32)

        next_loop_obs = obs.copy()
        for i, env in enumerate(envs):
            no, r, term, trunc, _ = env.step(actions[i])
            next_obs_buf[i] = no
            rew_buf[i] = float(r)
            term_buf[i] = 1.0 if term else 0.0
            done = bool(term or trunc)
            done_buf[i] = done

            obs_rms_staging.append(no)
            delta_rms_staging.append(no - obs[i])

            if done:
                reset_o, _ = env.reset()
                next_loop_obs[i] = reset_o
                obs_rms_staging.append(reset_o)
                obs_win[i] = reset_o[None, :]
                act_win[i] = 0.0
                ar_noise[i] = rng.standard_normal((act_dim,)).astype(np.float32)
            else:
                next_loop_obs[i] = no
                obs_win[i, :-1] = obs_win[i, 1:]
                obs_win[i, -1] = no
                act_win[i, :-1] = act_win[i, 1:]
                act_win[i, -1] = actions[i]

        buffer.add_step_batch_with_pg(
            obs,
            actions,
            rew_buf,
            next_obs_buf,
            term_buf,
            done_buf,
            expl_dev_step,
            pre_tanh_u=u_step_gpu,
            beh_sum_lp=beh_lp_step_gpu,
        )
        obs = next_loop_obs
        env_steps += N_envs

        if (env_steps % 64 == 0) or (env_steps == budget_steps):
            if obs_rms_staging:
                obs_rms.update(np.stack(obs_rms_staging, axis=0))
                obs_rms_staging.clear()
            if delta_rms_staging:
                delta_rms.update(np.stack(delta_rms_staging, axis=0))
                delta_rms_staging.clear()
            sync_rms_to_gpu()

        if (
            env_steps >= cfg.warmup_steps
            and (env_steps % cfg.update_every_env_steps == 0)
            and buffer.ptr >= 16
        ):
            if use_graph:
                if learner_graph is None:
                    learner_graph = capture_learner_graph()
                else:
                    learner_graph.replay()
            else:
                if total_u_grad_steps == 0:
                    with torch.no_grad():
                        ret_ema_decay.fill_(0.99)
                run_learner_cycle()

            total_u_grad_steps += cfg.iters_per_update
            total_actor_grad_steps += cfg.iters_per_update

        if (env_steps % eval_interval == 0) or (env_steps == budget_steps):
            diag_cpu = diag_buf.detach().cpu().numpy()
            if not np.all(np.isfinite(diag_cpu)):
                nan_detected = True
                raise FloatingPointError(
                    f"NaN/Inf detected in {cfg.algo_name} diagnostics at step {env_steps}: {diag_cpu}"
                )

            eval_actor = build_eval_actor()
            ev = evaluate_policy(task_id, eval_actor, num_episodes=cfg.eval_episodes)
            elapsed = float(time.perf_counter() - t_start)
            sps = float(env_steps / max(elapsed, 1e-6))

            ckpt: Dict[str, Any] = {
                "step": int(env_steps),
                "wall_time_sec": round(elapsed, 3),
                "sps": round(sps, 1),
                "u_grad_steps": int(total_u_grad_steps),
                "actor_grad_steps": int(total_actor_grad_steps),
                "u_loss": float(diag_cpu[0]),
                "phys_kin_loss": float(diag_cpu[1]),
                "phys_lat_loss": float(diag_cpu[2]),
                "phys_rew_loss": float(diag_cpu[3]),
                "u_mean": float(diag_cpu[4]),
                "u_err_50": float(diag_cpu[5]),
                "w50_eff": float(diag_cpu[6]),
                "j_actor_mean": float(diag_cpu[7]),
                "ret_scale": float(diag_cpu[8]),
                "phys_disagree": float(diag_cpu[9]),
                "alpha": float(diag_cpu[10]),
                "policy_log_std": float(diag_cpu[11]),
                "u_grad_norm": float(diag_cpu[12]),
                "phys_grad_norm": float(diag_cpu[13]),
                "actor_grad_norm": float(diag_cpu[14]),
                **ev,
            }
            checkpoints.append(ckpt)
            if verbose:
                succ_str = f" Succ={ev['success_rate']:.2%}" if "success_rate" in ev else ""
                print(
                    f"[{cfg.algo_name} | {task_id} | seed={seed}] step={env_steps}/{budget_steps} "
                    f"IQM={ev['iqm_return']:.2f} Mean={ev['mean_return']:.2f}±{ev['std_return']:.1f}{succ_str} | "
                    f"U={diag_cpu[4]:.1f} |e50|={diag_cpu[5]:.1f} w50={diag_cpu[6]:.2f} S={diag_cpu[8]:.2f} "
                    f"alpha={diag_cpu[10]:.4f} lstd={diag_cpu[11]:.2f} "
                    f"gn=({diag_cpu[12]:.2f},{diag_cpu[13]:.2f},{diag_cpu[14]:.2f}) "
                    f"SPS={sps:.0f} t={elapsed:.1f}s",
                    flush=True,
                )

            if save_result and max_steps_override is None:
                save_run_result(
                    algo_name=cfg.algo_name,
                    task_id=task_id,
                    seed=seed,
                    checkpoints=checkpoints,
                    config={
                        **asdict(cfg),
                        "obs_dim": obs_dim,
                        "act_dim": act_dim,
                        "x_dim": x_dim,
                        "effective_u_utd": float(cfg.iters_per_update) / float(cfg.update_every_env_steps),
                        "effective_actor_utd": float(cfg.iters_per_update) / float(cfg.update_every_env_steps),
                    },
                    extra_metrics={
                        "total_u_grad_steps": int(total_u_grad_steps),
                        "total_actor_grad_steps": int(total_actor_grad_steps),
                        "nan_detected": nan_detected,
                        "final_sps": sps,
                        "final_u_mean": float(diag_cpu[4]),
                        "final_u_err_50": float(diag_cpu[5]),
                        "final_ret_scale": float(diag_cpu[8]),
                        "final_alpha": float(diag_cpu[10]),
                    },
                    results_root=results_root,
                )

    for e in envs:
        e.close()

    total_wall = float(time.perf_counter() - t_start)
    out_path = None
    if save_result:
        out_path = save_run_result(
            algo_name=cfg.algo_name,
            task_id=task_id,
            seed=seed,
            checkpoints=checkpoints,
            config={
                **asdict(cfg),
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "x_dim": x_dim,
                "effective_u_utd": float(cfg.iters_per_update) / float(cfg.update_every_env_steps),
                "effective_actor_utd": float(cfg.iters_per_update) / float(cfg.update_every_env_steps),
            },
            extra_metrics={
                "total_u_grad_steps": int(total_u_grad_steps),
                "total_actor_grad_steps": int(total_actor_grad_steps),
                "nan_detected": nan_detected,
                "final_sps": float(budget_steps / max(total_wall, 1e-6)),
                "final_u_mean": float(checkpoints[-1].get("u_mean", 0.0)),
                "final_u_err_50": float(checkpoints[-1].get("u_err_50", 0.0)),
                "final_ret_scale": float(checkpoints[-1].get("ret_scale", 1.0)),
                "final_alpha": float(checkpoints[-1].get("alpha", 0.0)),
            },
            results_root=results_root,
        )

    return {
        "task_id": task_id,
        "seed": seed,
        "wall_time_sec": total_wall,
        "out_path": str(out_path) if out_path else None,
        "final_checkpoint": checkpoints[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Controlled Single-Factor PCHD Necessity Ablations.")
    parser.add_argument(
        "--algo_name",
        type=str,
        required=True,
        choices=list(VALID_ABLATIONS),
        help="Single-factor ablation identifier",
    )
    parser.add_argument("--task_id", type=str, required=True, help="Task ID in TASK_SPECS, comma-list, 'core', or 'all'")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="Seeds to run sequentially")
    parser.add_argument("--max_steps", type=int, default=None, help="Optional step override ONLY for smoke tests")
    parser.add_argument("--eval_interval", type=int, default=None, help="Optional eval interval override for smoke tests")
    parser.add_argument("--warmup_steps", type=int, default=4000, help="Warmup steps (override ONLY for 2k smoke test)")
    parser.add_argument("--no_save", action="store_true", help="Do not write JSON result file")
    parser.add_argument("--no_cuda_graph", action="store_true", help="Disable CUDAGraph capture")
    parser.add_argument("--results_root", type=str, default=str(RESULTS_ROOT))
    args = parser.parse_args()

    cfg = make_ablation_config(
        algo_name=str(args.algo_name),
        warmup_steps=int(args.warmup_steps),
        use_cuda_graph=not args.no_cuda_graph,
    )

    if args.task_id == "all":
        tasks = list(ALL_TASKS)
    elif args.task_id == "core":
        tasks = list(CORE_TASKS)
    else:
        tasks = [t.strip() for t in args.task_id.split(",") if t.strip()]

    save_flag = (not args.no_save) and (args.max_steps is None)

    for tid in tasks:
        for s in args.seeds:
            train_pchd_ablation(
                task_id=tid,
                seed=int(s),
                cfg=cfg,
                max_steps_override=args.max_steps,
                eval_interval_override=args.eval_interval,
                save_result=save_flag,
                results_root=Path(args.results_root),
                verbose=True,
            )


if __name__ == "__main__":
    main()
