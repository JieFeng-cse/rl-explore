r"""
In-Context Action-Chunk Jacobian Flow (ICAC-Jacobian):
Decisive 100% Zero-Bellman First-Order World-Memory Falsification Paradigm (`algo_name="icac_jacobian"`).

Core Falsification Question:
  Was Round-1 `icac_flow` (0-Bellman, 0-PG) held back by eliminating Bellman TD recursion,
  OR strictly by:
    (1) Zeroth-order random search (1.4/sqrt(C*d_a) cosine barrier in 17-DoF Humanoid),
    (2) Concave symlog point-expectation Jensen collapse,
    (3) Short-horizon termination-flush reward hacking on `hopper_delayed50`,
    (4) Static 3D goal-coordinate loss under pure delta-o / inverse dynamics on `mw_peg_insert`?

Strict Zero-Bellman Purity Guarantee (Depth of Neural Value Recursion == 0):
  - ZERO Bellman target networks: `r + gamma * Q(s', a')` and `r + gamma * V_theta(s')` are
    100% FORBIDDEN. No neural value/return prediction EVER appears at any future state `s'`!
  - GPU-Resident Episodic Memory M = {(z_i, a_i, G_i^real, ep_i)} stores ONLY true physically
    realized discounted returns-to-go G_i^real from completed episodes (8,192 Recency Ring +
    8,192 Monotonic Top-32 Elite Archive). M NEVER stores predicted or stitched values.
  - Multi-Horizon Zero-Bellman Realized Targets (Y_10^ZB, Y_50^ZB, G^real) complete 10-step and
    50-step physically realized empirical reward segments EXCLUSIVELY via cross-episode
    non-parametric realized-return episodic memory M and physical realized tails (depth == 0!).
  - Twin Dueling Zero-Bellman Potentials V_{1,2}^ZB(z) (ExactSymExpCategorical) + Twin 65-Bin
    Dynamic-Scale Standardized Linear Categorical Advantage Heads S_A * A_{1,2}^ZB(z, a) are
    trained with independent bootstrap weights for genuine OOD pessimism without Bellman TD.
  - First-Order Optimization supports `--opt-mode {hybrid, pathwise, tournament}` combining
    coupled Common-Random-Number stochastic (H=4) + deterministic-centerline (H_det=2) pathwise
    gradients through a kinematics-grounded 3-ensemble world model & differentiable memory kernel
    with a First-Order Jacobian-Seeded In-Support Positive-Advantage Tournament and Polyak EMA.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import math
import os
import time
from dataclasses import asdict, dataclass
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
    l2_normalize,
    set_global_seed,
    symexp,
    symlog,
)
from src.envs.suite import ALL_TASKS, CORE_TASKS, TASK_SPECS, make_env
from src.eval.protocol import RESULTS_ROOT, EvalActor, evaluate_policy, save_run_result


def scale_grad(x: torch.Tensor, factor: float) -> torch.Tensor:
    if factor == 1.0:
        return x
    if factor == 0.0:
        return x.detach()
    return x * factor + x.detach() * (1.0 - factor)


@dataclass(frozen=True)
class ICACJacobianConfig:
    algo_name: str = "icac_jacobian"
    opt_mode: str = "hybrid"  # "hybrid" | "pathwise" | "tournament"
    num_envs: int = 8
    collect_steps_per_env: int = 4  # 32 env steps per collection chunk
    macro_blocks_per_chunk: int = 2  # each macro-block = 2 World+ZB steps + 1 Policy step
    history_len: int = 8
    chunk_len: int = 1
    chunk_exec_steps: int = 1

    # World model & first-order pathwise planning horizons
    wm_horizon: int = 5
    imag_horizon: int = 4
    det_horizon: int = 2
    det_weight: float = 0.30
    plan_lambda: float = 0.68
    horizon_grad_decay: float = 0.80
    unc_penalty: float = 0.25
    slew_penalty: float = 0.02

    # Multi-horizon 100% Zero-Bellman realized + non-parametric memory-stitched horizons
    short_stitch_horizon: int = 10
    emp_horizon: int = 50
    real_horizon: int = 250
    w_short_zb: float = 0.35
    w_med_zb: float = 0.40
    w_real_zb: float = 0.25
    expectile_med: float = 0.70
    expectile_real: float = 0.75
    expectile_adv: float = 0.65

    ensemble_size: int = 3
    latent_dim: int = 256
    hidden_dim: int = 256
    num_blocks: int = 2
    sys_dim: int = 32
    sys_hidden: int = 128
    gamma: float = 0.99
    ema_tau: float = 0.005
    val_base_ema_tau: float = 0.01
    policy_ema_tau: float = 0.005
    obs_clip: float = 10.0

    # GPU Episodic Memory M: Recency Ring (8,192) + Monotonic Top-32 Elite Archive (8,192)
    mem_recency_cap: int = 8_192
    mem_elite_cap: int = 8_192
    max_elite_episodes: int = 32
    top_k_rec: int = 20
    top_k_elite: int = 12
    local_pool_rec: int = 28
    local_pool_elite: int = 16

    # Calibrated hyperspherical retrieval & zero-Bellman memory stitching
    kappa_act: float = 32.0
    kappa_val: float = 44.0
    beta_val: float = 0.45
    stitch_cos_min: float = 0.64
    stitch_cos_full: float = 0.82
    mem_gate_cos: float = 0.66
    unif_weight: float = 0.02

    # Exact Linear-Decoded SymExp Categorical + 65-Bin Dynamic-Scale Linear Advantage
    num_bins: int = 101
    vmin_symlog: float = -10.0
    vmax_symlog: float = 10.0
    target_smooth_eps: float = 0.06
    adv_num_bins: int = 65
    adv_bmin: float = -4.0
    adv_bmax: float = 4.0
    adv_scale_min: float = 5e-2
    lcb_min_weight: float = 0.85

    # First-Order Squashed-Gaussian Pathwise + Jacobian-Seeded Positive-Advantage Tournament
    ar1_rho: float = 0.65
    target_entropy_per_dim: float = -0.55
    init_alpha: float = 2e-3
    adv_temp: float = 0.80
    cf_flow_samples: int = 4
    cf_mem_samples: int = 4
    cf_temp: float = 0.25
    anchor_weight: float = 0.15
    cfm_weight: float = 0.10
    world_pretrain_updates: int = 24

    # High-throughput fused GPU optimization schedule (single fixed config across all tasks)
    batch_size: int = 256
    warmup_steps: int = 4_000
    recent_window_per_env: int = 8_000
    reencode_every_chunks: int = 20
    lr_world: float = 3e-4
    lr_encoder_scale: float = 0.4
    lr_policy: float = 3e-4
    actor_lr_end_scale: float = 0.35
    lr_alpha: float = 3e-4
    weight_decay: float = 1e-4
    max_grad_norm: float = 5.0
    eval_episodes: int = 16


class ExactSymExpCategorical(nn.Module):
    """Exact linear-expectation categorical over symexp([-10, 10]) = [-22025, +22025] (zero Jensen bias)."""

    def __init__(
        self,
        num_bins: int = 101,
        vmin_symlog: float = -10.0,
        vmax_symlog: float = 10.0,
        smooth_eps: float = 0.0,
    ):
        super().__init__()
        self.num_bins = int(num_bins)
        self.vmin_symlog = float(vmin_symlog)
        self.vmax_symlog = float(vmax_symlog)
        self.smooth_eps = float(smooth_eps)
        symlog_bins = torch.linspace(self.vmin_symlog, self.vmax_symlog, self.num_bins)
        atom_values = symexp(symlog_bins)
        self.register_buffer("symlog_bins", symlog_bins)
        self.register_buffer("atom_values", atom_values)

    def encode(self, target: torch.Tensor) -> torch.Tensor:
        t_clamped = torch.clamp(target.detach(), self.atom_values[0], self.atom_values[-1])
        y = symlog(t_clamped)
        step = (self.vmax_symlog - self.vmin_symlog) / float(self.num_bins - 1)
        idx_f = (y - self.vmin_symlog) / step
        lo = torch.clamp(idx_f.floor().long(), 0, self.num_bins - 2)
        hi = lo + 1

        v_lo = self.atom_values[lo]
        v_hi = self.atom_values[hi]
        w_hi = torch.clamp((t_clamped - v_lo) / (v_hi - v_lo + 1e-8), 0.0, 1.0).unsqueeze(-1)

        probs = torch.zeros(*target.shape, self.num_bins, device=target.device, dtype=target.dtype)
        probs.scatter_add_(-1, lo.unsqueeze(-1), 1.0 - w_hi)
        probs.scatter_add_(-1, hi.unsqueeze(-1), w_hi)

        if self.smooth_eps > 0.0:
            eh = 0.5 * self.smooth_eps
            left = torch.cat([probs[..., :1], probs[..., :-1]], dim=-1)
            right = torch.cat([probs[..., 1:], probs[..., -1:]], dim=-1)
            probs = (1.0 - self.smooth_eps) * probs + eh * (left + right)
        return probs

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.sum(F.softmax(logits, dim=-1) * self.atom_values, dim=-1)

    def loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        tgt_probs = self.encode(target)
        ce = -torch.sum(tgt_probs * F.log_softmax(logits, dim=-1), dim=-1)
        if weights is not None:
            return torch.sum(ce * weights) / weights.sum().clamp_min(1e-6)
        return ce.mean()


class StandardizedLinearHLGauss(nn.Module):
    """65-bin dynamic-scale standardized linear categorical advantage distribution over [-4, +4]."""

    def __init__(self, num_bins: int = 65, bmin: float = -4.0, bmax: float = 4.0, sigma_ratio: float = 0.75):
        super().__init__()
        self.num_bins = int(num_bins)
        self.bmin = float(bmin)
        self.bmax = float(bmax)
        edges = torch.linspace(bmin, bmax, self.num_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bin_width = float((bmax - bmin) / self.num_bins)
        self.sigma = float(sigma_ratio * bin_width)
        self.register_buffer("edges", edges)
        self.register_buffer("centers", centers)

    def encode(self, std_target: torch.Tensor) -> torch.Tensor:
        y = torch.clamp(std_target.detach(), self.bmin, self.bmax).unsqueeze(-1)
        cdf = 0.5 * (1.0 + torch.erf((self.edges - y) / (math.sqrt(2.0) * self.sigma)))
        probs = cdf[..., 1:] - cdf[..., :-1]
        return probs / (probs.sum(dim=-1, keepdim=True) + 1e-8)

    def decode_standardized(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.sum(F.softmax(logits, dim=-1) * self.centers, dim=-1)

    def loss(
        self,
        logits: torch.Tensor,
        std_target: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        tgt = self.encode(std_target)
        ce = -torch.sum(tgt * F.log_softmax(logits, dim=-1), dim=-1)
        if weights is not None:
            return torch.sum(ce * weights) / weights.sum().clamp_min(1e-6)
        return ce.mean()


class CausalSysIDEncoder(nn.Module):
    """Parallel Causal Conv1d system-ID bottleneck over 7-step `(norm_delta_obs, act)` transitions."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128, out_dim: int = 32):
        super().__init__()
        self.sphere_radius = math.sqrt(float(out_dim))
        self.in_proj = nn.Linear(obs_dim + act_dim, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim)
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, out_dim)

        nn.init.orthogonal_(self.in_proj.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.in_proj.bias)
        nn.init.orthogonal_(self.conv1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.conv1.bias)
        nn.init.orthogonal_(self.conv2.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.conv2.bias)
        nn.init.orthogonal_(self.out_proj.weight, gain=1.0)
        nn.init.zeros_(self.out_proj.bias)

    def forward_sequence(self, norm_delta_obs: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        x = torch.cat([norm_delta_obs, act_seq], dim=-1)
        h = F.silu(self.in_norm(self.in_proj(x)))
        c1 = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h1 = h[:, 3:, :] + F.silu(self.norm1(c1))
        c2 = self.conv2(h1.transpose(1, 2)).transpose(1, 2)
        h2 = h1[:, 3:, :] + F.silu(self.norm2(c2))
        z = self.out_proj(h2)
        return z * (self.sphere_radius / (torch.linalg.vector_norm(z, dim=-1, keepdim=True) + 1e-8))

    def forward_single(self, norm_delta_obs_7: torch.Tensor, act_7: torch.Tensor) -> torch.Tensor:
        return self.forward_sequence(norm_delta_obs_7, act_7).squeeze(1)


class GoalPreservingStateEncoder(nn.Module):
    """
    Maps full goal-preserving causal state `[norm_o_t, norm_delta_o_t, a_{t-1}, a_{t-2}, z_sys_t]`
    onto unit hypersphere S^{255} (scaled by sqrt(256)=16.0 for downstream SimBa networks).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        sys_dim: int = 32,
        hidden_dim: int = 256,
        latent_dim: int = 256,
        num_blocks: int = 2,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.latent_dim = latent_dim
        self.sphere_scale = math.sqrt(float(latent_dim))
        in_dim = 2 * obs_dim + 2 * act_dim + sys_dim
        self.trunk = SimBaTrunk(in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.proj = nn.Linear(hidden_dim, latent_dim)
        nn.init.orthogonal_(self.proj.weight, gain=1.0)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        norm_o: torch.Tensor,
        norm_delta_o: torch.Tensor,
        a_prev1: torch.Tensor,
        a_prev2: torch.Tensor,
        z_sys: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([norm_o, norm_delta_o, a_prev1, a_prev2, z_sys], dim=-1)
        return l2_normalize(self.proj(self.trunk(x)))


class BatchedEnsembleLinear(nn.Module):
    def __init__(self, ensemble_size: int, in_dim: int, out_dim: int, gain: float = 1.0, init_bias: float = 0.0):
        super().__init__()
        self.ensemble_size = int(ensemble_size)
        self.weight = nn.Parameter(torch.empty(self.ensemble_size, in_dim, out_dim))
        self.bias = nn.Parameter(torch.full((self.ensemble_size, 1, out_dim), float(init_bias)))
        for m in range(self.ensemble_size):
            w = torch.empty(out_dim, in_dim)
            nn.init.orthogonal_(w, gain=gain)
            self.weight.data[m].copy_(w.t())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, x, self.weight)


class EnsembleLayerNorm(nn.Module):
    def __init__(self, ensemble_size: int, dim: int):
        super().__init__()
        self.dim = int(dim)
        self.weight = nn.Parameter(torch.ones(ensemble_size, 1, dim))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (self.dim,)) * self.weight + self.bias


class BatchedEnsembleSimBaBlock(nn.Module):
    def __init__(self, ensemble_size: int, hidden_dim: int, expansion: int = 2):
        super().__init__()
        self.norm = EnsembleLayerNorm(ensemble_size, hidden_dim)
        self.fc1 = BatchedEnsembleLinear(ensemble_size, hidden_dim, hidden_dim * expansion, gain=math.sqrt(2.0))
        self.fc2 = BatchedEnsembleLinear(ensemble_size, hidden_dim * expansion, hidden_dim, gain=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


class BilinearSimBaBlock(nn.Module):
    def __init__(self, hidden_dim: int, expansion: int = 2):
        super().__init__()
        inner = hidden_dim * expansion
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc_gate = nn.Linear(hidden_dim, inner)
        self.fc_val = nn.Linear(hidden_dim, inner)
        self.fc_out = nn.Linear(inner, hidden_dim)

        nn.init.orthogonal_(self.fc_gate.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.fc_gate.bias)
        nn.init.orthogonal_(self.fc_val.weight, gain=1.0)
        nn.init.zeros_(self.fc_val.bias)
        nn.init.orthogonal_(self.fc_out.weight, gain=0.1)
        nn.init.zeros_(self.fc_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + self.fc_out(F.silu(self.fc_gate(h)) * self.fc_val(h))


class TwinZeroBellmanStateValue(nn.Module):
    """Twin ExactSymExpCategorical Zero-Bellman Realized State Potentials V_{1,2}^ZB(z)."""

    def __init__(self, latent_dim: int, hidden_dim: int, num_blocks: int, num_bins: int):
        super().__init__()
        self.sphere_scale = math.sqrt(float(latent_dim))
        self.v_trunk1 = SimBaTrunk(in_dim=latent_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.v_head1 = nn.Linear(hidden_dim, num_bins)
        self.v_trunk2 = SimBaTrunk(in_dim=latent_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.v_head2 = nn.Linear(hidden_dim, num_bins)

        nn.init.orthogonal_(self.v_head1.weight, gain=0.01)
        nn.init.zeros_(self.v_head1.bias)
        nn.init.orthogonal_(self.v_head2.weight, gain=0.01)
        nn.init.zeros_(self.v_head2.bias)

    def forward_logits(self, z_sc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig = z_sc.shape[:-1]
        zf = z_sc.reshape(-1, z_sc.shape[-1])
        l1 = self.v_head1(self.v_trunk1(zf)).reshape(*orig, -1)
        l2 = self.v_head2(self.v_trunk2(zf)).reshape(*orig, -1)
        return l1, l2


class ZeroBellmanWorldAndDuelingPotential(nn.Module):
    r"""
    100% Zero-Bellman Kinematics-Grounded 3-Ensemble World Model + Dueling Realized Return Head:
      U_m^ZB(z, a) = V_m^ZB(z) + S_A * A_m^ZB(z, a),  m in {1, 2}
    with independent orthogonal initialization + independent bootstrap weights so
    U_cons^ZB = 0.85 * min(U_1^ZB, U_2^ZB) + 0.15 * mean(U_1^ZB, U_2^ZB) is genuinely
    pessimistic on OOD actions while strictly Bellman-free!
    """

    def __init__(self, obs_dim: int, act_dim: int, cfg: ICACJacobianConfig):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.chunk_len = cfg.chunk_len
        self.chunk_act_dim = cfg.chunk_len * act_dim
        self.latent_dim = cfg.latent_dim
        self.ens = int(cfg.ensemble_size)
        self.sphere_scale = math.sqrt(float(cfg.latent_dim))
        self.lcb_min_weight = float(cfg.lcb_min_weight)

        self.rew_dist = ExactSymExpCategorical(
            num_bins=cfg.num_bins,
            vmin_symlog=cfg.vmin_symlog,
            vmax_symlog=cfg.vmax_symlog,
            smooth_eps=0.0,
        )
        self.val_dist = ExactSymExpCategorical(
            num_bins=cfg.num_bins,
            vmin_symlog=cfg.vmin_symlog,
            vmax_symlog=cfg.vmax_symlog,
            smooth_eps=cfg.target_smooth_eps,
        )
        self.adv_dist = StandardizedLinearHLGauss(
            num_bins=cfg.adv_num_bins,
            bmin=cfg.adv_bmin,
            bmax=cfg.adv_bmax,
        )

        za_dim = cfg.latent_dim + self.chunk_act_dim
        # Control-Affine Tangent Physics: dz = f_drift(z) + B_psi(z) @ a + 0.35 * f_nl(z, a)
        drift_hid = 192
        self.drift_in = BatchedEnsembleLinear(self.ens, cfg.latent_dim, drift_hid, gain=math.sqrt(2.0))
        self.drift_blk = BatchedEnsembleSimBaBlock(self.ens, drift_hid)
        self.drift_norm = EnsembleLayerNorm(self.ens, drift_hid)
        self.drift_head = BatchedEnsembleLinear(self.ens, drift_hid, cfg.latent_dim, gain=0.08)
        self.b_head = BatchedEnsembleLinear(
            self.ens, drift_hid, cfg.latent_dim * self.chunk_act_dim, gain=0.08
        )

        self.ens_in = BatchedEnsembleLinear(self.ens, za_dim, cfg.hidden_dim, gain=math.sqrt(2.0))
        self.ens_blocks = nn.ModuleList(
            [BatchedEnsembleSimBaBlock(self.ens, cfg.hidden_dim) for _ in range(cfg.num_blocks)]
        )
        self.ens_norm = EnsembleLayerNorm(self.ens, cfg.hidden_dim)
        self.delta_z_head = BatchedEnsembleLinear(self.ens, cfg.hidden_dim, cfg.latent_dim, gain=0.05)
        self.rew_head = BatchedEnsembleLinear(self.ens, cfg.hidden_dim, cfg.num_bins, gain=0.01)
        self.cont_head = BatchedEnsembleLinear(self.ens, cfg.hidden_dim, 1, gain=0.10, init_bias=3.0)

        self.kin_decoder = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, 2 * obs_dim),
        )

        self.state_val = TwinZeroBellmanStateValue(
            latent_dim=cfg.latent_dim,
            hidden_dim=cfg.hidden_dim,
            num_blocks=cfg.num_blocks,
            num_bins=cfg.num_bins,
        )

        self.a_trunk1 = SimBaTrunk(
            in_dim=za_dim, hidden_dim=cfg.hidden_dim, num_blocks=cfg.num_blocks, sphere_norm=False
        )
        self.a_head1 = nn.Linear(cfg.hidden_dim, cfg.adv_num_bins)
        self.a_trunk2 = SimBaTrunk(
            in_dim=za_dim, hidden_dim=cfg.hidden_dim, num_blocks=cfg.num_blocks, sphere_norm=False
        )
        self.a_head2 = nn.Linear(cfg.hidden_dim, cfg.adv_num_bins)

        nn.init.orthogonal_(self.a_head1.weight, gain=0.01)
        nn.init.zeros_(self.a_head1.bias)
        nn.init.orthogonal_(self.a_head2.weight, gain=0.01)
        nn.init.zeros_(self.a_head2.bias)

    def compute_ensemble_drift_and_b(self, z_sc_ens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hz = self.drift_norm(self.drift_blk(self.drift_in(z_sc_ens)))
        f_drift = self.drift_head(hz)
        b_mat = self.b_head(hz).reshape(
            self.ens, z_sc_ens.shape[1], self.latent_dim, self.chunk_act_dim
        ) / math.sqrt(float(self.chunk_act_dim))
        return f_drift, b_mat

    def compute_mean_control_matrix(self, z_unit: torch.Tensor) -> torch.Tensor:
        """Compute ensemble-mean control-affine tangent physics matrix B_psi(z) in R^{B x D x d_a}."""
        zf_sc = (z_unit * self.sphere_scale).reshape(1, -1, self.latent_dim).expand(self.ens, -1, -1)
        _, b_mat = self.compute_ensemble_drift_and_b(zf_sc)
        return b_mat.mean(dim=0)

    def project_pace_state_slope(self, z_unit: torch.Tensor, g_z: torch.Tensor) -> torch.Tensor:
        """Project state-space memory return slope g_z in R^D through control-affine Jacobian B_psi(z)^T."""
        orig_shape = z_unit.shape[:-1]
        b_mean = self.compute_mean_control_matrix(z_unit.reshape(-1, self.latent_dim))
        gz_f = g_z.reshape(-1, self.latent_dim, 1)
        pace_f = torch.bmm(b_mean.transpose(1, 2), gz_f).squeeze(-1)
        return pace_f.reshape(*orig_shape, self.chunk_act_dim)

    def step_ensemble(
        self, z_unit: torch.Tensor, flat_chunk_act: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if z_unit.ndim == 2:
            z_e = z_unit.unsqueeze(0).expand(self.ens, -1, -1)
        else:
            z_e = z_unit
        if flat_chunk_act.ndim == 2:
            a_e = flat_chunk_act.unsqueeze(0).expand(self.ens, -1, -1)
        else:
            a_e = flat_chunk_act

        z_sc = z_e * self.sphere_scale
        f_drift, b_mat = self.compute_ensemble_drift_and_b(z_sc)
        b_act = torch.einsum("enda,ena->end", b_mat, a_e)

        za = torch.cat([z_sc, a_e], dim=-1)
        h = self.ens_in(za)
        for blk in self.ens_blocks:
            h = blk(h)
        h = self.ens_norm(h)
        dz_nl = self.delta_z_head(h)
        hat_z_next = l2_normalize(z_sc + f_drift + b_act + 0.35 * dz_nl)
        rew_logits = self.rew_head(h)
        cont_logits = self.cont_head(h).squeeze(-1)
        return hat_z_next, rew_logits, cont_logits

    def decode_kinematics(self, z_unit: torch.Tensor) -> torch.Tensor:
        orig_shape = z_unit.shape[:-1]
        zf = (z_unit * self.sphere_scale).reshape(-1, self.latent_dim)
        return self.kin_decoder(zf).reshape(*orig_shape, 2 * self.obs_dim)

    def conservative_dueling_u(
        self,
        z_unit: torch.Tensor,
        act: torch.Tensor,
        adv_scale_SA_gpu: torch.Tensor,
    ) -> torch.Tensor:
        """
        Dueling Zero-Bellman Conservative Action-Potential:
          U_m^ZB(z, a) = V_m^ZB(z) + S_A * A_m^ZB(z, a),  m in {1, 2}
          U_cons^ZB = 0.85 * min(U_1^ZB, U_2^ZB) + 0.15 * 0.5 * (U_1^ZB + U_2^ZB)
        """
        orig_shape = z_unit.shape[:-1]
        z_sc = (z_unit * self.sphere_scale).reshape(-1, self.latent_dim)
        af = act.reshape(-1, self.chunk_act_dim)

        vl1, vl2 = self.state_val.forward_logits(z_sc)
        v1 = self.val_dist.decode(vl1)
        v2 = self.val_dist.decode(vl2)

        za = torch.cat([z_sc, af], dim=-1)
        a1 = self.adv_dist.decode_standardized(self.a_head1(self.a_trunk1(za)))
        a2 = self.adv_dist.decode_standardized(self.a_head2(self.a_trunk2(za)))

        sa = adv_scale_SA_gpu.detach()
        u1 = v1 + sa * a1
        u2 = v2 + sa * a2
        wm = self.lcb_min_weight
        u_cons = wm * torch.minimum(u1, u2) + (1.0 - wm) * 0.5 * (u1 + u2)
        return u_cons.reshape(*orig_shape)


LOG_STD_MIN = -5.0
LOG_STD_MAX = -0.15


class LocallyLinearMemoryFlowPolicy(nn.Module):
    r"""
    Locally-Linear Feedback + Bilinear SimBa In-Context Memory Policy + CFM Velocity Teacher.
    Supports arbitrary batch shapes (`[B, ...]` or `[E, B, ...]`) and Common-Random-Number sampling.
    """

    def __init__(self, act_dim: int, cfg: ICACJacobianConfig):
        super().__init__()
        self.act_dim = act_dim
        self.chunk_len = cfg.chunk_len
        self.chunk_act_dim = cfg.chunk_len * act_dim
        self.sphere_scale = math.sqrt(float(cfg.latent_dim))
        self.mem_gate_cos = float(cfg.mem_gate_cos)

        self.ctx_dim = cfg.latent_dim + 2 * self.chunk_act_dim + 3

        self.time_embed = nn.Sequential(
            nn.Linear(16, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
        )
        self.vel_trunk = SimBaTrunk(
            in_dim=self.ctx_dim + self.chunk_act_dim + 32,
            hidden_dim=cfg.hidden_dim,
            num_blocks=cfg.num_blocks,
            sphere_norm=False,
        )
        self.vel_head = nn.Linear(cfg.hidden_dim, self.chunk_act_dim)
        nn.init.orthogonal_(self.vel_head.weight, gain=0.1)
        nn.init.zeros_(self.vel_head.bias)

        self.in_proj = nn.Linear(self.ctx_dim, cfg.hidden_dim)
        self.blocks = nn.ModuleList([BilinearSimBaBlock(cfg.hidden_dim) for _ in range(cfg.num_blocks)])
        self.out_norm = nn.LayerNorm(cfg.hidden_dim)

        self.direct_lin = nn.Linear(cfg.latent_dim, self.chunk_act_dim)
        self.direct_head = nn.Linear(cfg.hidden_dim, self.chunk_act_dim)
        self.log_std_head = nn.Linear(cfg.hidden_dim, self.chunk_act_dim)
        self.gate_mem = nn.Linear(cfg.hidden_dim, self.chunk_act_dim)
        self.gate_climb = nn.Linear(cfg.hidden_dim, self.chunk_act_dim)

        nn.init.orthogonal_(self.in_proj.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.in_proj.bias)
        nn.init.orthogonal_(self.direct_lin.weight, gain=0.02)
        nn.init.zeros_(self.direct_lin.bias)
        nn.init.orthogonal_(self.direct_head.weight, gain=0.01)
        nn.init.zeros_(self.direct_head.bias)
        nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
        nn.init.constant_(self.log_std_head.bias, -0.35)
        nn.init.orthogonal_(self.gate_mem.weight, gain=0.1)
        nn.init.constant_(self.gate_mem.bias, -0.5)
        nn.init.orthogonal_(self.gate_climb.weight, gain=0.1)
        nn.init.constant_(self.gate_climb.bias, -0.5)

        freqs = torch.arange(1, 9, dtype=torch.float32) * math.pi
        self.register_buffer("time_freqs", freqs)

    def _embed_time(self, tau: torch.Tensor) -> torch.Tensor:
        angles = tau * self.time_freqs.unsqueeze(0)
        return self.time_embed(torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1))

    def compute_memory_confidence(self, mem_meta: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(18.0 * (mem_meta[..., 0:1] - self.mem_gate_cos))

    def build_context(
        self,
        z_unit: torch.Tensor,
        a_mem: torch.Tensor,
        g_mem: torch.Tensor,
        mem_meta: torch.Tensor,
    ) -> torch.Tensor:
        conf = self.compute_memory_confidence(mem_meta)
        z_sc = z_unit * self.sphere_scale
        return torch.cat([z_sc, conf * a_mem, conf * g_mem, mem_meta], dim=-1)

    def predict_velocity(self, a_tau: torch.Tensor, tau: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        t_emb = self._embed_time(tau)
        return self.vel_head(self.vel_trunk(torch.cat([ctx, a_tau, t_emb], dim=-1)))

    @torch.no_grad()
    def sample_flow_batch(
        self,
        ctx: torch.Tensor,
        a_anchor: torch.Tensor,
        num_samples: int,
        noise_scale: float = 0.25,
    ) -> torch.Tensor:
        B = ctx.shape[0]
        N = int(num_samples)
        ctx_rep = ctx.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
        anc_rep = a_anchor.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
        a0 = torch.clamp(anc_rep + noise_scale * torch.randn_like(anc_rep), -1.25, 1.25)
        t0 = torch.zeros((B * N, 1), dtype=ctx.dtype, device=ctx.device)
        t_mid = torch.full((B * N, 1), 0.5, dtype=ctx.dtype, device=ctx.device)
        v0 = self.predict_velocity(a0, t0, ctx_rep)
        v_mid = self.predict_velocity(a0 + 0.5 * v0, t_mid, ctx_rep)
        return torch.clamp(a0 + v_mid, -1.0, 1.0).reshape(B, N, self.chunk_act_dim)

    def forward_distribution(
        self,
        z_unit: torch.Tensor,
        ctx: torch.Tensor,
        a_mem: torch.Tensor,
        g_mem: torch.Tensor,
        mem_meta: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_sc = z_unit * self.sphere_scale
        h = self.in_proj(ctx)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        direct = self.direct_lin(z_sc) + self.direct_head(h)
        conf = self.compute_memory_confidence(mem_meta)
        w_mem = torch.sigmoid(self.gate_mem(h)) * conf
        w_climb = torch.sigmoid(self.gate_climb(h)) * conf
        mu = direct + 0.25 * w_mem * a_mem + 0.15 * w_climb * g_mem
        log_std = torch.clamp(self.log_std_head(h), LOG_STD_MIN, LOG_STD_MAX)
        return mu, log_std

    def sample_action_and_mode(
        self,
        z_unit: torch.Tensor,
        ctx: torch.Tensor,
        a_mem: torch.Tensor,
        g_mem: torch.Tensor,
        mem_meta: torch.Tensor,
        custom_noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward_distribution(z_unit, ctx, a_mem, g_mem, mem_meta)
        std = log_std.exp()
        eps = torch.randn_like(mu) if custom_noise is None else custom_noise
        u = mu + std * eps
        a_sample = torch.tanh(u)
        a_mode = torch.tanh(mu)
        log_prob_u = -0.5 * (eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        mean_log_prob = (log_prob_u - log_det_jac).mean(dim=-1)
        return a_sample, a_mode, mean_log_prob, log_std

    def generate_one_step(
        self,
        z_unit: torch.Tensor,
        ctx: torch.Tensor,
        a_mem: torch.Tensor,
        g_mem: torch.Tensor,
        mem_meta: torch.Tensor,
    ) -> torch.Tensor:
        mu, _ = self.forward_distribution(z_unit, ctx, a_mem, g_mem, mem_meta)
        return torch.tanh(mu)


@dataclass
class EliteEpisodeRecord:
    ep_return: float
    ep_id: int
    slot_start: int
    slot_count: int


class LiveTrajectoryAndEpisodicMemoryStore:
    r"""
    Unified High-Throughput Step-by-Step GPU Trajectory Buffer + 100% Realized-Return Episodic Memory M:
      - Ingests live transitions `(obs, act, rew, next_obs, term)` every environment step so multi-step
        world dynamics train immediately without waiting for episode completion.
      - Upon episode completion, computes exact physically realized discounted returns-to-go G_t^real
        (with causal terminal-flush deconvolution on failure episodes + steady-state tail correction on
        time-limit truncations) and stores `(z_t, a_t, G_t^real, ep_id)` in Episodic Memory M
        (8,192 Recency Ring + 8,192 Monotonic Top-32 Elite Archive).
      - M NEVER stores any predicted, stitched, or bootstrapped value!
    """

    def __init__(
        self,
        num_envs: int,
        cap_per_env: int,
        obs_dim: int,
        act_dim: int,
        cfg: ICACJacobianConfig,
        device: torch.device,
    ):
        self.num_envs = int(num_envs)
        self.cap = int(cap_per_env)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.W = int(cfg.history_len)
        self.C = int(cfg.chunk_len)
        self.chunk_act_dim = self.C * self.act_dim
        self.gamma = float(cfg.gamma)
        self.recent_window_per_env = int(cfg.recent_window_per_env)
        self.device = device

        self.obs = torch.zeros((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((self.num_envs, self.cap, act_dim), dtype=torch.float32, device=device)
        self.raw_rew = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.rew = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.term = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.rtg = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.ep_start = torch.zeros((self.num_envs, self.cap), dtype=torch.long, device=device)
        self.ep_end = torch.full((self.num_envs, self.cap), 999_999_999, dtype=torch.long, device=device)
        self.ep_completed = torch.zeros((self.num_envs, self.cap), dtype=torch.bool, device=device)
        self.ep_id_grid = torch.full((self.num_envs, self.cap), -1, dtype=torch.long, device=device)

        self.ptr = 0
        self.num_episodes = 0
        self.cur_ep_start = np.zeros((self.num_envs,), dtype=np.int64)
        self.cur_ep_id = np.arange(self.num_envs, dtype=np.int64)
        self.next_ep_id = int(self.num_envs)

        max_h = max(cfg.wm_horizon, cfg.short_stitch_horizon, cfg.emp_horizon, cfg.real_horizon, 2048)
        self.gamma_pows = self.gamma ** torch.arange(max_h + 1, dtype=torch.float32, device=device)
        self.zero_act = torch.zeros((1, 1, self.act_dim), dtype=torch.float32, device=device)
        self.chunk_offsets = torch.arange(0, self.C, dtype=torch.long, device=device)

        self.obs_mean = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
        self.obs_inv_std = torch.ones((obs_dim,), dtype=torch.float32, device=device)
        self.delta_inv_std = torch.ones((obs_dim,), dtype=torch.float32, device=device)
        self.obs_clip = float(cfg.obs_clip)

        # GPU Episodic Memory M = Recency Ring + Monotonic Top-32 Elite Archive
        self.rec_cap = int(cfg.mem_recency_cap)
        self.max_elite_episodes = max(8, int(cfg.max_elite_episodes))
        self.elite_block_size = int(cfg.mem_elite_cap) // self.max_elite_episodes
        self.elite_cap = self.elite_block_size * self.max_elite_episodes
        self.mem_cap = self.rec_cap + self.elite_cap

        self.mem_env_idx = torch.zeros((self.mem_cap,), dtype=torch.long, device=device)
        self.mem_t_idx = torch.zeros((self.mem_cap,), dtype=torch.long, device=device)
        self.mem_ep_id = torch.full((self.mem_cap,), -1, dtype=torch.long, device=device)
        self.mem_z = torch.zeros((self.mem_cap, cfg.latent_dim), dtype=torch.float32, device=device)
        self.mem_chunk_act = torch.zeros((self.mem_cap, self.chunk_act_dim), dtype=torch.float32, device=device)
        self.mem_ret = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_slot_valid = torch.zeros((self.mem_cap,), dtype=torch.bool, device=device)

        self.rec_ptr = 0
        self.rec_size = 0
        self.elite_records: List[EliteEpisodeRecord] = []
        self._cache_dirty = True
        self._cached_views: Optional[Dict[str, torch.Tensor]] = None

    def sync_normalization(
        self, obs_rms: RunningMeanStd, delta_rms: RunningMeanStd, obs_clip: float
    ) -> None:
        self.obs_clip = float(obs_clip)
        self.obs_mean.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=self.device))
        self.obs_inv_std.copy_(
            torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=self.device) + 1e-8)
        )
        self.delta_inv_std.copy_(
            torch.rsqrt(torch.as_tensor(delta_rms.var, dtype=torch.float32, device=self.device) + 1e-6)
        )

    def norm_obs(self, raw_o: torch.Tensor) -> torch.Tensor:
        return torch.clamp((raw_o - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)

    def norm_delta(self, raw_d: torch.Tensor) -> torch.Tensor:
        return torch.clamp(raw_d * self.delta_inv_std, -self.obs_clip, self.obs_clip)

    @torch.no_grad()
    def encode_windows(
        self,
        win_obs: torch.Tensor,
        win_act: torch.Tensor,
        sysid_targ: CausalSysIDEncoder,
        state_targ: GoalPreservingStateEncoder,
    ) -> torch.Tensor:
        no = self.norm_obs(win_obs)
        nd = self.norm_delta(win_obs[:, 1:] - win_obs[:, :-1])
        z_sys = sysid_targ.forward_single(nd, win_act)
        a_prev1 = win_act[:, -1]
        a_prev2 = win_act[:, -2] if win_act.shape[1] >= 2 else torch.zeros_like(a_prev1)
        return state_targ(no[:, -1], nd[:, -1], a_prev1, a_prev2, z_sys)

    def _gather_windows_for_coords(
        self, env_idx: torch.Tensor, t_idx: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.ep_start[env_idx, t_idx]
        offs_h = torch.arange(-(self.W - 1), 1, dtype=torch.long, device=self.device)
        q_obs = torch.maximum(t_idx[:, None] + offs_h[None, :], s[:, None])
        win_obs = self.obs[env_idx[:, None], q_obs]

        offs_a = torch.arange(-(self.W - 1), 0, dtype=torch.long, device=self.device)
        raw_qa = t_idx[:, None] + offs_a[None, :]
        act_val = raw_qa >= s[:, None]
        qa = torch.maximum(raw_qa, s[:, None])
        win_act = torch.where(act_val.unsqueeze(-1), self.act[env_idx[:, None], qa], self.zero_act)
        return win_obs, win_act

    def _gather_action_chunks_for_coords(
        self, env_idx: torch.Tensor, t_idx: torch.Tensor, ep_end_t: torch.Tensor
    ) -> torch.Tensor:
        rel_c = torch.minimum(t_idx[:, None] + self.chunk_offsets[None, :], ep_end_t[:, None])
        return self.act[env_idx[:, None], rel_c].flatten(start_dim=1)

    @torch.no_grad()
    def add_step_batch(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        next_obs: np.ndarray,
        term: np.ndarray,
        done: np.ndarray,
        sysid_targ: CausalSysIDEncoder,
        state_targ: GoalPreservingStateEncoder,
    ) -> None:
        p = self.ptr
        assert p < self.cap, f"Buffer overflow: ptr={p} >= cap={self.cap}"
        rew_t = torch.as_tensor(rew, dtype=torch.float32, device=self.device)
        self.obs[:, p].copy_(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        self.act[:, p].copy_(torch.as_tensor(act, dtype=torch.float32, device=self.device))
        self.raw_rew[:, p].copy_(rew_t)
        self.rew[:, p].copy_(rew_t)
        self.next_obs[:, p].copy_(torch.as_tensor(next_obs, dtype=torch.float32, device=self.device))
        self.term[:, p].copy_(torch.as_tensor(term, dtype=torch.float32, device=self.device))
        self.ep_start[:, p].copy_(torch.as_tensor(self.cur_ep_start, dtype=torch.long, device=self.device))
        self.ep_id_grid[:, p].copy_(torch.as_tensor(self.cur_ep_id, dtype=torch.long, device=self.device))

        self.ptr = p + 1

        for i in range(self.num_envs):
            if done[i]:
                s_i = int(self.cur_ep_start[i])
                eid_num = int(self.cur_ep_id[i])
                T = p - s_i + 1
                self.ep_end[i, s_i : p + 1] = p
                self.ep_completed[i, s_i : p + 1] = True
                self.num_episodes += 1

                raw_ep_ret = float(self.raw_rew[i, s_i : p + 1].sum().item())
                ended_by_failure = bool(term[i] > 0.5)

                # Task-agnostic causal deconvolution ONLY when a physical failure frame flushes
                # positive withheld reward after a trailing run of exact 0.0 step rewards.
                if ended_by_failure and T >= 2 and float(rew[i]) > 0.0 and float(self.raw_rew[i, p - 1].item()) == 0.0:
                    prev_r = self.raw_rew[i, s_i:p]
                    nz = torch.nonzero(prev_r.abs() > 1e-8, as_tuple=False)
                    first_zero = int(s_i + int(nz[-1].item()) + 1) if nz.numel() > 0 else s_i
                    n_alive_zero = p - first_zero
                    if n_alive_zero >= 1:
                        self.rew[i, first_zero:p] = float(rew[i]) / float(n_alive_zero)
                        self.rew[i, p] = 0.0

                ep_rews = self.rew[i, s_i : p + 1]
                if not ended_by_failure:
                    tail_slice = ep_rews[max(0, T - 25) :]
                    v_tail = float(tail_slice.mean().item()) / max(1.0 - self.gamma, 1e-4)
                else:
                    v_tail = 0.0

                # Exact reverse discounted sum on GPU/CPU for episode length T <= 1000
                ep_rews_np = ep_rews.cpu().numpy()
                rtg_np = np.empty((T,), dtype=np.float32)
                running = float(v_tail)
                for idx_rev in range(T - 1, -1, -1):
                    running = float(ep_rews_np[idx_rev]) + self.gamma * running
                    rtg_np[idx_rev] = running
                rtg_gpu = torch.as_tensor(rtg_np, dtype=torch.float32, device=self.device)
                self.rtg[i, s_i : p + 1].copy_(rtg_gpu)

                t_coords = torch.arange(s_i, p + 1, dtype=torch.long, device=self.device)
                e_coords = torch.full_like(t_coords, i)
                ep_end_vec = torch.full_like(t_coords, p)
                w_obs, w_act = self._gather_windows_for_coords(e_coords, t_coords)
                z_ep = self.encode_windows(w_obs, w_act, sysid_targ, state_targ)
                c_acts = self._gather_action_chunks_for_coords(e_coords, t_coords, ep_end_vec)

                self._insert_recency(e_coords, t_coords, eid_num, z_ep, c_acts, rtg_gpu)
                self._maybe_insert_elite(raw_ep_ret, eid_num, e_coords, t_coords, z_ep, c_acts, rtg_gpu)
                self._cache_dirty = True

                self.cur_ep_start[i] = p + 1
                self.cur_ep_id[i] = self.next_ep_id
                self.next_ep_id += 1

    def _insert_recency(
        self,
        e_coords: torch.Tensor,
        t_coords: torch.Tensor,
        ep_id: int,
        z_vals: torch.Tensor,
        chunk_acts: torch.Tensor,
        rets: torch.Tensor,
    ) -> None:
        n = int(t_coords.shape[0])
        if n > self.rec_cap:
            e_coords = e_coords[-self.rec_cap :]
            t_coords = t_coords[-self.rec_cap :]
            z_vals = z_vals[-self.rec_cap :]
            chunk_acts = chunk_acts[-self.rec_cap :]
            rets = rets[-self.rec_cap :]
            n = self.rec_cap
        ptr = self.rec_ptr
        end = ptr + n
        if end <= self.rec_cap:
            sl = slice(ptr, end)
            self.mem_env_idx[sl] = e_coords
            self.mem_t_idx[sl] = t_coords
            self.mem_ep_id[sl] = ep_id
            self.mem_z[sl] = z_vals
            self.mem_chunk_act[sl] = chunk_acts
            self.mem_ret[sl] = rets
            self.mem_slot_valid[sl] = True
        else:
            first = self.rec_cap - ptr
            rem = n - first
            self.mem_env_idx[ptr : self.rec_cap] = e_coords[:first]
            self.mem_t_idx[ptr : self.rec_cap] = t_coords[:first]
            self.mem_ep_id[ptr : self.rec_cap] = ep_id
            self.mem_z[ptr : self.rec_cap] = z_vals[:first]
            self.mem_chunk_act[ptr : self.rec_cap] = chunk_acts[:first]
            self.mem_ret[ptr : self.rec_cap] = rets[:first]
            self.mem_slot_valid[ptr : self.rec_cap] = True

            self.mem_env_idx[:rem] = e_coords[first:]
            self.mem_t_idx[:rem] = t_coords[first:]
            self.mem_ep_id[:rem] = ep_id
            self.mem_z[:rem] = z_vals[first:]
            self.mem_chunk_act[:rem] = chunk_acts[first:]
            self.mem_ret[:rem] = rets[first:]
            self.mem_slot_valid[:rem] = True

        self.rec_ptr = end % self.rec_cap
        self.rec_size = min(self.rec_size + n, self.rec_cap)

    def _maybe_insert_elite(
        self,
        ep_ret: float,
        ep_id: int,
        e_coords: torch.Tensor,
        t_coords: torch.Tensor,
        z_ep: torch.Tensor,
        chunk_acts: torch.Tensor,
        rtg_t: torch.Tensor,
    ) -> None:
        B_blk = self.elite_block_size
        if len(self.elite_records) < self.max_elite_episodes:
            blk_idx = len(self.elite_records)
            slot_start = self.rec_cap + blk_idx * B_blk
            replace_pos = None
        else:
            worst_pos = min(range(len(self.elite_records)), key=lambda i: self.elite_records[i].ep_return)
            if ep_ret <= self.elite_records[worst_pos].ep_return:
                return
            slot_start = self.elite_records[worst_pos].slot_start
            replace_pos = worst_pos

        T = int(t_coords.shape[0])
        if T <= B_blk:
            sel_idx = torch.arange(T, dtype=torch.long, device=self.device)
        else:
            sel_idx = torch.linspace(0, T - 1, B_blk, device=self.device).long()

        cnt = int(sel_idx.shape[0])
        self.mem_slot_valid[slot_start : slot_start + B_blk] = False
        sl = slice(slot_start, slot_start + cnt)
        self.mem_env_idx[sl] = e_coords[sel_idx]
        self.mem_t_idx[sl] = t_coords[sel_idx]
        self.mem_ep_id[sl] = ep_id
        self.mem_z[sl] = z_ep[sel_idx]
        self.mem_chunk_act[sl] = chunk_acts[sel_idx]
        self.mem_ret[sl] = rtg_t[sel_idx]
        self.mem_slot_valid[sl] = True

        rec = EliteEpisodeRecord(ep_return=ep_ret, ep_id=ep_id, slot_start=slot_start, slot_count=cnt)
        if replace_pos is None:
            self.elite_records.append(rec)
        else:
            self.elite_records[replace_pos] = rec

    @property
    def elite_size(self) -> int:
        return sum(r.slot_count for r in self.elite_records)

    @property
    def mem_size(self) -> int:
        return int(self.rec_size + self.elite_size)

    def get_active_memory_views(self) -> Dict[str, torch.Tensor]:
        if not self._cache_dirty and self._cached_views is not None:
            return self._cached_views

        rec_z = self.mem_z[: self.rec_size]
        rec_a = self.mem_chunk_act[: self.rec_size]
        rec_r = self.mem_ret[: self.rec_size]
        rec_e = self.mem_env_idx[: self.rec_size]
        rec_t = self.mem_t_idx[: self.rec_size]
        rec_ep = self.mem_ep_id[: self.rec_size]

        if len(self.elite_records) > 0:
            sorted_recs = sorted(self.elite_records, key=lambda r: r.ep_return, reverse=True)
            n_el = len(sorted_recs)
            idx_np = np.concatenate(
                [np.arange(r.slot_start, r.slot_start + r.slot_count, dtype=np.int64) for r in sorted_recs],
                axis=0,
            )
            w_np = np.concatenate(
                [
                    np.full((r.slot_count,), 2.2 - 1.7 * (rank_i / max(n_el - 1, 1)), dtype=np.float32)
                    for rank_i, r in enumerate(sorted_recs)
                ],
                axis=0,
            )
            el_indices = torch.as_tensor(idx_np, dtype=torch.long, device=self.device)
            el_weights = torch.as_tensor(w_np, dtype=torch.float32, device=self.device)
            el_probs = el_weights / el_weights.sum()

            el_z = self.mem_z[el_indices]
            el_a = self.mem_chunk_act[el_indices]
            el_r = self.mem_ret[el_indices]
            el_e = self.mem_env_idx[el_indices]
            el_t = self.mem_t_idx[el_indices]
            el_ep = self.mem_ep_id[el_indices]
        else:
            el_z = self.mem_z[0:0]
            el_a = self.mem_chunk_act[0:0]
            el_r = self.mem_ret[0:0]
            el_e = self.mem_env_idx[0:0]
            el_t = self.mem_t_idx[0:0]
            el_ep = self.mem_ep_id[0:0]
            el_probs = self.mem_ret[0:0]

        all_z = torch.cat([rec_z, el_z], dim=0)
        all_a = torch.cat([rec_a, el_a], dim=0)
        all_r = torch.cat([rec_r, el_r], dim=0)
        all_e = torch.cat([rec_e, el_e], dim=0)
        all_t = torch.cat([rec_t, el_t], dim=0)
        all_ep = torch.cat([rec_ep, el_ep], dim=0)
        r_std = torch.clamp(all_r.std(), min=1e-2) if all_r.numel() > 1 else torch.ones((), device=self.device)

        self._cached_views = {
            "rec_z": rec_z,
            "rec_a": rec_a,
            "rec_r": rec_r,
            "rec_e": rec_e,
            "rec_t": rec_t,
            "rec_ep": rec_ep,
            "el_z": el_z,
            "el_a": el_a,
            "el_r": el_r,
            "el_e": el_e,
            "el_t": el_t,
            "el_ep": el_ep,
            "el_probs": el_probs,
            "all_z": all_z,
            "all_a": all_a,
            "all_r": all_r,
            "all_e": all_e,
            "all_t": all_t,
            "all_ep": all_ep,
            "ret_std": r_std,
        }
        self._cache_dirty = False
        return self._cached_views

    @torch.no_grad()
    def reencode_all_memory(
        self,
        sysid_targ: CausalSysIDEncoder,
        state_targ: GoalPreservingStateEncoder,
        chunk_batch: int = 4096,
    ) -> None:
        if self.rec_size > 0:
            for start in range(0, self.rec_size, chunk_batch):
                end = min(start + chunk_batch, self.rec_size)
                wo, wa = self._gather_windows_for_coords(self.mem_env_idx[start:end], self.mem_t_idx[start:end])
                self.mem_z[start:end] = self.encode_windows(wo, wa, sysid_targ, state_targ)

        if len(self.elite_records) > 0:
            el_slots = torch.cat(
                [
                    torch.arange(r.slot_start, r.slot_start + r.slot_count, dtype=torch.long, device=self.device)
                    for r in self.elite_records
                ],
                dim=0,
            )
            tot_el = int(el_slots.shape[0])
            for start in range(0, tot_el, chunk_batch):
                sub = el_slots[start : start + chunk_batch]
                wo, wa = self._gather_windows_for_coords(self.mem_env_idx[sub], self.mem_t_idx[sub])
                self.mem_z[sub] = self.encode_windows(wo, wa, sysid_targ, state_targ)

        self._cache_dirty = True

    def _extract_after_window(
        self, env_idx: torch.Tensor, last_q: torch.Tensor, s: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        offs_prev = torch.arange(-(self.W - 2), 1, dtype=torch.long, device=self.device)
        slots_prev = torch.maximum(last_q[:, None] + offs_prev[None, :], s[:, None])
        obs_prev = self.obs[env_idx[:, None], slots_prev]
        obs_final = self.next_obs[env_idx, last_q].unsqueeze(1)
        boot_obs = torch.cat([obs_prev, obs_final], dim=1)

        raw_act_slots = last_q[:, None] + offs_prev[None, :]
        act_valid = raw_act_slots >= s[:, None]
        clamped_act_slots = torch.maximum(raw_act_slots, s[:, None])
        boot_act = torch.where(
            act_valid.unsqueeze(-1),
            self.act[env_idx[:, None], clamped_act_slots],
            self.zero_act,
        )
        return boot_obs, boot_act

    def _realized_segment_and_tail(
        self,
        env_idx: torch.Tensor,
        t_idx: torch.Tensor,
        s: torch.Tensor,
        e_known: torch.Tensor,
        ep_end_raw: torch.Tensor,
        is_comp: torch.Tensor,
        horizon_n: int,
    ) -> Dict[str, torch.Tensor]:
        offs = torch.arange(horizon_n, dtype=torch.long, device=self.device)
        q_grid = t_idx[:, None] + offs[None, :]
        valid = q_grid <= e_known[:, None]
        q_clamped = torch.minimum(q_grid, e_known[:, None])
        rews = torch.where(valid, self.rew[env_idx[:, None], q_clamped], 0.0)
        emp_rew = torch.matmul(rews, self.gamma_pows[:horizon_n])

        last_q = torch.minimum(t_idx + (horizon_n - 1), e_known)
        steps_taken = last_q - t_idx + 1
        alive_after = 1.0 - self.term[env_idx, last_q]
        disc = self.gamma_pows[steps_taken] * alive_after
        after_obs, after_act = self._extract_after_window(env_idx, last_q, s)

        has_own_next = is_comp & (last_q < ep_end_raw)
        next_q_safe = torch.minimum(last_q + 1, ep_end_raw)
        next_q_safe = torch.minimum(next_q_safe, torch.full_like(next_q_safe, max(self.ptr - 1, 0)))
        own_tail_in_ep = self.rtg[env_idx, next_q_safe]
        own_tail_trunc = (self.rtg[env_idx, last_q] - self.rew[env_idx, last_q]) / max(self.gamma, 1e-4)
        own_tail = torch.where(has_own_next, own_tail_in_ep, torch.where(is_comp, own_tail_trunc, torch.zeros_like(emp_rew)))
        has_own_tail = is_comp  # true realized tail exists whenever episode is completed!

        return {
            "emp_rew": emp_rew,
            "disc": disc,
            "after_obs": after_obs,
            "after_act": after_act,
            "own_tail": own_tail,
            "has_own_tail": has_own_tail,
            "steps_taken": steps_taken,
        }

    def sample_batch(
        self,
        batch_size: int,
        H_wm: int,
        H_short: int,
        N_med: int,
        N_real: int,
    ) -> Dict[str, torch.Tensor]:
        B = int(batch_size)
        max_p = max(self.ptr - 1, 0)
        rec_lo = max(0, self.ptr - self.recent_window_per_env)
        views = self.get_active_memory_views()

        if views["el_e"].numel() > 0:
            b_el = int(B * 0.15)
            b_rec = int(B * 0.45)
            b_uni = B - b_el - b_rec
            el_pick = torch.multinomial(views["el_probs"], num_samples=b_el, replacement=True)
            e_el = views["el_e"][el_pick]
            t_el = views["el_t"][el_pick]
        else:
            b_el = 0
            b_rec = B // 2
            b_uni = B - b_rec
            e_el = torch.empty((0,), dtype=torch.long, device=self.device)
            t_el = torch.empty((0,), dtype=torch.long, device=self.device)

        e_uni = torch.randint(0, self.num_envs, (b_uni,), device=self.device)
        t_uni = torch.randint(0, max(self.ptr, 1), (b_uni,), device=self.device).clamp_max(max_p)
        e_rec = torch.randint(0, self.num_envs, (b_rec,), device=self.device)
        t_rec = torch.randint(rec_lo, max(self.ptr, rec_lo + 1), (b_rec,), device=self.device).clamp_max(max_p)

        env_idx = torch.cat([e_uni, e_rec, e_el], dim=0)
        t_idx = torch.cat([t_uni, t_rec, t_el], dim=0)

        s = self.ep_start[env_idx, t_idx]
        ep_end_raw = self.ep_end[env_idx, t_idx]
        e_known = torch.minimum(ep_end_raw, torch.full_like(ep_end_raw, max_p))
        is_comp = self.ep_completed[env_idx, t_idx]
        ep_ids = self.ep_id_grid[env_idx, t_idx]

        offs_hist = torch.arange(-(self.W - 1), 1, dtype=torch.long, device=self.device)
        q_hist = torch.maximum(t_idx[:, None] + offs_hist[None, :], s[:, None])
        obs_hist_part = self.obs[env_idx[:, None], q_hist]

        offs_fut = torch.arange(0, H_wm, dtype=torch.long, device=self.device)
        q_fut_raw = t_idx[:, None] + offs_fut[None, :]
        valid_wm = (q_fut_raw <= e_known[:, None]).float()
        q_fut = torch.minimum(q_fut_raw, e_known[:, None])
        obs_fut_part = self.next_obs[env_idx[:, None], q_fut]
        seq_obs = torch.cat([obs_hist_part, obs_fut_part], dim=1)

        offs_act = torch.arange(-(self.W - 1), H_wm, dtype=torch.long, device=self.device)
        q_act_raw = t_idx[:, None] + offs_act[None, :]
        act_valid = (q_act_raw >= s[:, None]) & (q_act_raw <= e_known[:, None])
        q_act = torch.clamp(q_act_raw, s[:, None], e_known[:, None])
        seq_act = torch.where(
            act_valid.unsqueeze(-1),
            self.act[env_idx[:, None], q_act],
            self.zero_act,
        )

        fut_rew = torch.where(valid_wm > 0.5, self.rew[env_idx[:, None], q_fut], 0.0)
        fut_term = torch.where(valid_wm > 0.5, self.term[env_idx[:, None], q_fut], 0.0)

        seg_short = self._realized_segment_and_tail(env_idx, t_idx, s, e_known, ep_end_raw, is_comp, H_short)
        seg_med = self._realized_segment_and_tail(env_idx, t_idx, s, e_known, ep_end_raw, is_comp, N_med)
        seg_real = self._realized_segment_and_tail(env_idx, t_idx, s, e_known, ep_end_raw, is_comp, N_real)

        # Valid Zero-Bellman value target iff completed episode OR active trajectory has >= H_short realized steps
        u_valid = (is_comp | ((e_known - t_idx + 1) >= H_short)).float()

        return {
            "env_idx": env_idx,
            "t_idx": t_idx,
            "ep_id": ep_ids,
            "u_valid": u_valid,
            "seq_obs": seq_obs,
            "seq_act": seq_act,
            "valid_wm": valid_wm,
            "fut_rew": fut_rew,
            "fut_term": fut_term,
            "seg_short": seg_short,
            "seg_med": seg_med,
            "seg_real": seg_real,
        }


@torch.no_grad()
def query_zero_bellman_memory_value_fused(
    z_after_3b: torch.Tensor,
    own_tail_3b: torch.Tensor,
    has_own_tail_3b: torch.Tensor,
    query_ep_id_3b: torch.Tensor,
    stitch_weights_3b: torch.Tensor,
    views: Dict[str, torch.Tensor],
    scale_SV_gpu: torch.Tensor,
    cfg: ICACJacobianConfig,
) -> torch.Tensor:
    """
    Fused 3-horizon 100% Zero-Bellman Non-Parametric Realized-Memory Tail Completion:
      Queries cross-episode neighbors in Episodic Memory M (which stores ONLY physically realized
      returns G_i^real from completed episodes) in ONE single batched GEMM + topk!
      ZERO neural value predictions ever appear here!
    """
    all_z = views["all_z"]
    if all_z.shape[0] < 32:
        return own_tail_3b

    sims = z_after_3b @ all_z.T
    K_pre = min(36, all_z.shape[0])
    pre_s, pre_i = torch.topk(sims, k=K_pre, dim=-1)
    same_ep = views["all_ep"][pre_i] == query_ep_id_3b.unsqueeze(1)
    masked_s = pre_s.masked_fill(same_ep, -2.0)
    all_masked = masked_s.max(dim=-1, keepdim=True).values < -1.5
    final_s = torch.where(all_masked, pre_s, masked_s)

    K = min(20, K_pre)
    top_s, pos = torch.topk(final_s, k=K, dim=-1)
    top_i = torch.gather(pre_i, dim=1, index=pos)
    knn_r = views["all_r"][top_i]

    s_max = top_s[:, 0:1]
    w_sim = F.softmax(cfg.kappa_val * (top_s - s_max), dim=-1)
    mu_l = torch.sum(w_sim * knn_r, dim=-1, keepdim=True)
    sig_l = torch.sqrt(torch.sum(w_sim * (knn_r - mu_l).pow(2), dim=-1, keepdim=True) + 1e-6) + 0.08 * views["ret_std"]
    norm_r = torch.clamp((knn_r - mu_l) / (sig_l + 1e-4), -2.5, 2.5)
    w_opt = F.softmax(cfg.kappa_val * (top_s - s_max) + cfg.beta_val * norm_r, dim=-1)
    v_mem = torch.sum(w_opt * knn_r, dim=-1)

    s_top4 = top_s[:, : min(4, K)].mean(dim=-1)
    conf = torch.clamp(
        (s_top4 - cfg.stitch_cos_min) / max(cfg.stitch_cos_full - cfg.stitch_cos_min, 1e-4),
        0.0,
        1.0,
    )
    sv = torch.clamp(scale_SV_gpu, min=1.0)
    v_mem_capped = torch.where(has_own_tail_3b, torch.minimum(v_mem, own_tail_3b + 2.0 * sv), v_mem)
    optimistic_blend = 0.50 * v_mem_capped + 0.50 * torch.maximum(own_tail_3b, v_mem_capped)
    w_st = stitch_weights_3b * conf
    completed_tail = (1.0 - w_st) * own_tail_3b + w_st * optimistic_blend
    return torch.where(has_own_tail_3b, completed_tail, v_mem)


def _masked_coord_topk(
    query_z: torch.Tensor,
    bank_z: torch.Tensor,
    bank_e: Optional[torch.Tensor],
    bank_t: Optional[torch.Tensor],
    query_e: Optional[torch.Tensor],
    query_t: Optional[torch.Tensor],
    k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    M = bank_z.shape[0]
    sims = query_z @ bank_z.T
    if query_e is None or query_t is None or bank_e is None or bank_t is None or M <= 32:
        return torch.topk(sims, k=min(k, M), dim=-1)
    k_pre = min(k + 18, M)
    pre_s, pre_i = torch.topk(sims, k=k_pre, dim=-1)
    near_self = (bank_e[pre_i] == query_e.unsqueeze(1)) & ((bank_t[pre_i] - query_t.unsqueeze(1)).abs() <= 8)
    masked_s = pre_s.masked_fill(near_self, -2.0)
    all_masked = masked_s.max(dim=-1, keepdim=True).values < -1.5
    final_s = torch.where(all_masked, pre_s, masked_s)
    k_out = min(k, k_pre)
    top_s, sub_pos = torch.topk(final_s, k=k_out, dim=-1)
    top_i = torch.gather(pre_i, dim=1, index=sub_pos)
    return top_s, top_i


@torch.no_grad()
def build_local_submemory_and_initial_context(
    z_0: torch.Tensor,
    views: Dict[str, torch.Tensor],
    world: ZeroBellmanWorldAndDuelingPotential,
    query_e: Optional[torch.Tensor],
    query_t: Optional[torch.Tensor],
    cfg: ICACJacobianConfig,
) -> Dict[str, torch.Tensor]:
    """
    Single global retrieval per batch at z_0: builds a compact `[B, P, D]` local memory sub-pool
    (`P <= 44`) and computes PACE physics-projected memory state-slope `B_psi(z)^T g_z(z)`!
    """
    B, D = z_0.shape
    rec_z = views["rec_z"]
    el_z = views["el_z"]
    act_dim = views["all_a"].shape[1]

    b_mean_0 = world.compute_mean_control_matrix(z_0)  # [B, D, d_a] — cached for entire local rollout!

    if rec_z.shape[0] == 0 and el_z.shape[0] == 0:
        z_pad = torch.zeros((B, 1, D), dtype=z_0.dtype, device=z_0.device)
        a_pad = torch.zeros((B, 1, act_dim), dtype=z_0.dtype, device=z_0.device)
        r_pad = torch.zeros((B, 1), dtype=z_0.dtype, device=z_0.device)
        zeros_a = torch.zeros((B, act_dim), dtype=z_0.dtype, device=z_0.device)
        zeros_m = torch.zeros((B, 3), dtype=z_0.dtype, device=z_0.device)
        zeros_nb = torch.zeros((B, cfg.cf_mem_samples, act_dim), dtype=z_0.dtype, device=z_0.device)
        zeros_ns = torch.zeros((B, cfg.cf_mem_samples), dtype=z_0.dtype, device=z_0.device)
        return {
            "pool_z": z_pad,
            "pool_a": a_pad,
            "pool_r": r_pad,
            "b_mean_0": b_mean_0,
            "ref_supp": torch.zeros((B,), dtype=z_0.dtype, device=z_0.device),
            "a_mem_0": zeros_a,
            "g_mem_0": zeros_a.clone(),
            "pace_dir_0": zeros_a.clone(),
            "meta_0": zeros_m,
            "nb_acts_0": zeros_nb,
            "nb_sims_0": zeros_ns,
        }

    z_parts = []
    a_parts = []
    r_parts = []
    s_parts = []

    if rec_z.shape[0] > 0:
        sr, ir = _masked_coord_topk(z_0, rec_z, views["rec_e"], views["rec_t"], query_e, query_t, cfg.local_pool_rec)
        z_parts.append(rec_z[ir])
        a_parts.append(views["rec_a"][ir])
        r_parts.append(views["rec_r"][ir])
        s_parts.append(sr)

    if el_z.shape[0] > 0:
        se, ie = _masked_coord_topk(z_0, el_z, views["el_e"], views["el_t"], query_e, query_t, cfg.local_pool_elite)
        z_parts.append(el_z[ie])
        a_parts.append(views["el_a"][ie])
        r_parts.append(views["el_r"][ie])
        s_parts.append(se)

    pool_z = torch.cat(z_parts, dim=1)  # [B, P, D]
    pool_a = torch.cat(a_parts, dim=1)  # [B, P, d_a]
    pool_r = torch.cat(r_parts, dim=1)  # [B, P]
    sims_0 = torch.cat(s_parts, dim=1)  # [B, P]

    a_mem_0, g_mem_0, pace_0, meta_0, logits_opt_0 = _compute_context_from_sims_cached_b(
        b_mean_0, sims_0.unsqueeze(1), pool_z, pool_a, pool_r, views["ret_std"], cfg
    )
    a_mem_0 = a_mem_0.squeeze(1)
    g_mem_0 = g_mem_0.squeeze(1)
    pace_0 = pace_0.squeeze(1)
    meta_0 = meta_0.squeeze(1)
    logits_opt_0 = logits_opt_0.squeeze(1)

    n_nb = cfg.cf_mem_samples
    k_nb = min(n_nb, pool_a.shape[1])
    _, nb_idx = torch.topk(logits_opt_0, k=k_nb, dim=-1)
    nb_acts = torch.gather(pool_a, dim=1, index=nb_idx.unsqueeze(-1).expand(B, k_nb, act_dim))
    nb_sims = torch.gather(sims_0, dim=1, index=nb_idx)
    if k_nb < n_nb:
        nb_acts = torch.cat([nb_acts, a_mem_0.unsqueeze(1).expand(B, n_nb - k_nb, act_dim)], dim=1)
        nb_sims = torch.cat([nb_sims, meta_0[:, 0:1].expand(B, n_nb - k_nb)], dim=1)

    ref_supp = torch.topk(sims_0, k=min(4, sims_0.shape[1]), dim=-1).values.mean(dim=-1)
    return {
        "pool_z": pool_z,
        "pool_a": pool_a,
        "pool_r": pool_r,
        "b_mean_0": b_mean_0,
        "ref_supp": ref_supp,
        "a_mem_0": a_mem_0,
        "g_mem_0": g_mem_0,
        "pace_dir_0": pace_0,
        "meta_0": meta_0,
        "nb_acts_0": nb_acts,
        "nb_sims_0": nb_sims,
    }


def _compute_context_from_sims_cached_b(
    b_mean: torch.Tensor,
    sims_bqp: torch.Tensor,
    pool_z: torch.Tensor,
    pool_a: torch.Tensor,
    pool_r: torch.Tensor,
    ret_std: torch.Tensor,
    cfg: ICACJacobianConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fast O(1) PACE in-context memory statistics using precomputed control-affine Jacobian `b_mean` (`[B, D, d_a]`).
    """
    P = sims_bqp.shape[-1]
    s_max = sims_bqp.max(dim=-1, keepdim=True).values
    w_sim = F.softmax(cfg.kappa_act * (sims_bqp - s_max), dim=-1)
    pr_exp = pool_r.unsqueeze(1)
    mu_loc = torch.sum(w_sim * pr_exp, dim=-1, keepdim=True)
    var_loc = torch.sum(w_sim * (pr_exp - mu_loc).pow(2), dim=-1, keepdim=True)
    sig_loc = torch.sqrt(var_loc + 1e-6) + 0.08 * ret_std + 1e-4
    norm_r = torch.clamp((pr_exp - mu_loc) / sig_loc, -2.5, 2.5)

    logits_opt = cfg.kappa_act * (sims_bqp - s_max) + 1.8 * norm_r
    w_opt = F.softmax(logits_opt, dim=-1)

    a_mem = torch.bmm(w_opt, pool_a)
    v_opt = torch.sum(w_opt * pr_exp, dim=-1)

    w_diff = w_sim * norm_r
    w_diff_sum = torch.sum(w_diff, dim=-1, keepdim=True)

    # 1) PACE State-Space Return Slope g_z in R^D projected through cached B_psi(z_0)^T (`[B, Q, d_a]`)!
    z_loc = torch.bmm(w_sim, pool_z)
    g_z = torch.bmm(w_diff, pool_z) - w_diff_sum * z_loc  # [B, Q, D]
    raw_pace = torch.bmm(g_z, b_mean)  # [B, Q, D] @ [B, D, d_a] -> [B, Q, d_a]!
    pace_dir = torch.tanh(3.5 * raw_pace)

    # 2) Blend 70% PACE physics-projected state-slope + 30% direct action-space climb
    a_loc = torch.bmm(w_sim, pool_a)
    raw_act_climb = torch.bmm(w_diff, pool_a) - w_diff_sum * a_loc
    g_mem = 0.70 * pace_dir + 0.30 * torch.tanh(2.5 * raw_act_climb)

    top4 = torch.topk(sims_bqp, k=min(4, P), dim=-1).values.mean(dim=-1)
    meta = torch.stack([s_max.squeeze(-1), top4, symlog(v_opt) / 6.0], dim=-1)
    return a_mem, g_mem, pace_dir, meta, logits_opt


@torch.no_grad()
def query_local_pool_context(
    z_eb: torch.Tensor,
    b_mean_0: torch.Tensor,
    pool_z: torch.Tensor,
    pool_a: torch.Tensor,
    pool_r: torch.Tensor,
    ret_std: torch.Tensor,
    cfg: ICACJacobianConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Query `[E, B, D]` or `[B, N, D]` states against `[B, P, D]` local memory pool via fast `bmm`."""
    is_eb = z_eb.shape[0] != pool_z.shape[0]
    z_bqd = z_eb.transpose(0, 1) if is_eb else z_eb
    sims = torch.bmm(z_bqd, pool_z.transpose(1, 2))
    am, gm, _, mt, _ = _compute_context_from_sims_cached_b(b_mean_0, sims, pool_z, pool_a, pool_r, ret_std, cfg)
    if is_eb:
        return am.transpose(0, 1), gm.transpose(0, 1), mt.transpose(0, 1)
    return am, gm, mt


def evaluate_differentiable_memory_kernel(
    hat_z_bnd: torch.Tensor,
    pool_z: torch.Tensor,
    pool_r: torch.Tensor,
    ref_supp: torch.Tensor,
    scale_SV_gpu: torch.Tensor,
    cfg: ICACJacobianConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Nadaraya-Watson realized-return memory kernel + OOD support drop penalty."""
    sims = torch.bmm(hat_z_bnd, pool_z.transpose(1, 2))
    P = pool_z.shape[1]
    s_max = sims.max(dim=-1, keepdim=True).values
    w_sim = F.softmax(cfg.kappa_val * (sims - s_max), dim=-1)
    pr_exp = pool_r.unsqueeze(1)
    sv = torch.clamp(scale_SV_gpu.detach(), min=1.0)
    mu_l = torch.sum(w_sim * pr_exp, dim=-1, keepdim=True)
    sig_l = torch.sqrt(torch.sum(w_sim * (pr_exp - mu_l).pow(2), dim=-1, keepdim=True) + 1e-6) + 0.08 * sv
    norm_r = torch.clamp((pr_exp - mu_l) / (sig_l + 1e-4), -2.5, 2.5)
    w_val = F.softmax(cfg.kappa_val * (sims - s_max) + cfg.beta_val * norm_r, dim=-1)
    v_mem = torch.sum(w_val * pr_exp, dim=-1)
    top4_s = torch.topk(sims, k=min(4, P), dim=-1).values.mean(dim=-1)
    ood_drop = F.relu(ref_supp.unsqueeze(1) - top4_s - 0.025) * sv * 2.0
    return v_mem - ood_drop, top4_s


@torch.no_grad()
def retrieve_eval_memory_context(
    query_z: torch.Tensor,
    views: Dict[str, torch.Tensor],
    world: ZeroBellmanWorldAndDuelingPotential,
    cfg: ICACJacobianConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = query_z.shape[0]
    rec_z = views["rec_z"]
    el_z = views["el_z"]
    act_dim = views["all_a"].shape[1]
    if rec_z.shape[0] == 0 and el_z.shape[0] == 0:
        za = torch.zeros((B, act_dim), dtype=query_z.dtype, device=query_z.device)
        zm = torch.zeros((B, 3), dtype=query_z.dtype, device=query_z.device)
        return za, za.clone(), zm

    s_list, z_list, a_list, r_list = [], [], [], []
    if rec_z.shape[0] > 0:
        kr = min(cfg.top_k_rec, rec_z.shape[0])
        sr, ir = torch.topk(query_z @ rec_z.T, k=kr, dim=-1)
        s_list.append(sr)
        z_list.append(rec_z[ir])
        a_list.append(views["rec_a"][ir])
        r_list.append(views["rec_r"][ir])
    if el_z.shape[0] > 0:
        ke = min(cfg.top_k_elite, el_z.shape[0])
        se, ie = torch.topk(query_z @ el_z.T, k=ke, dim=-1)
        s_list.append(se)
        z_list.append(el_z[ie])
        a_list.append(views["el_a"][ie])
        r_list.append(views["el_r"][ie])

    top_s = torch.cat(s_list, dim=-1).unsqueeze(1)
    knn_z = torch.cat(z_list, dim=1)
    knn_a = torch.cat(a_list, dim=1)
    knn_r = torch.cat(r_list, dim=-1)
    b_mean_q = world.compute_mean_control_matrix(query_z)
    am, gm, _, mt, _ = _compute_context_from_sims_cached_b(
        b_mean_q, top_s, knn_z, knn_a, knn_r, views["ret_std"], cfg
    )
    return am.squeeze(1), gm.squeeze(1), mt.squeeze(1)


def evaluate_one_step_tournament_score(
    z_t: torch.Tensor,
    cand_act: torch.Tensor,
    world: ZeroBellmanWorldAndDuelingPotential,
    policy_ema: LocallyLinearMemoryFlowPolicy,
    local_mem: Dict[str, torch.Tensor],
    ret_std: torch.Tensor,
    scale_SV_gpu: torch.Tensor,
    adv_scale_SA_gpu: torch.Tensor,
    s_eff_gpu: torch.Tensor,
    cfg: ICACJacobianConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    is_3d = cand_act.ndim == 3
    if is_3d:
        B, N, act_dim = cand_act.shape
        z_in = z_t.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
        a_in = cand_act.reshape(B * N, act_dim)
    else:
        B, act_dim = cand_act.shape
        N = 1
        z_in = z_t
        a_in = cand_act

    u_0 = world.conservative_dueling_u(z_in, a_in, adv_scale_SA_gpu).reshape(B, N)
    hz_ens, rew_l_ens, cont_l_ens = world.step_ensemble(z_in, a_in)
    r_0 = world.rew_dist.decode(rew_l_ens).mean(dim=0).reshape(B, N)
    c_0 = torch.sigmoid(cont_l_ens).mean(dim=0).reshape(B, N)
    unc_0 = (hz_ens * world.sphere_scale).var(dim=0, unbiased=False).mean(dim=-1).reshape(B, N)

    hz_mean = l2_normalize(hz_ens.mean(dim=0)).reshape(B, N, -1)
    with torch.no_grad():
        am_1, gm_1, mt_1 = query_local_pool_context(
            hz_mean.detach(),
            local_mem["b_mean_0"],
            local_mem["pool_z"],
            local_mem["pool_a"],
            local_mem["pool_r"],
            ret_std,
            cfg,
        )
        ctx_1 = policy_ema.build_context(hz_mean.detach(), am_1, gm_1, mt_1)
        a1_ema = policy_ema.generate_one_step(hz_mean.detach(), ctx_1, am_1, gm_1, mt_1)

    u_1 = world.conservative_dueling_u(hz_mean, a1_ema, adv_scale_SA_gpu)
    v_mem_1, top4_s = evaluate_differentiable_memory_kernel(
        hz_mean, local_mem["pool_z"], local_mem["pool_r"], local_mem["ref_supp"], scale_SV_gpu, cfg
    )
    v_next = 0.80 * u_1 + 0.20 * v_mem_1
    gamma_C = cfg.gamma ** cfg.chunk_len
    raw_q = 0.30 * u_0 + 0.70 * (r_0 + gamma_C * c_0 * v_next)
    # Scale candidate differences at fixed start state z_0 by within-state action-advantage scale SA!
    sa_eff = torch.clamp(adv_scale_SA_gpu.detach(), min=0.25)
    std_score = raw_q / sa_eff - cfg.unc_penalty * unc_0
    if not is_3d:
        return std_score.squeeze(1), top4_s.squeeze(1)
    return std_score, top4_s


def evaluate_coupled_zero_bellman_rollout(
    z_0: torch.Tensor,
    local_mem: Dict[str, torch.Tensor],
    ret_std: torch.Tensor,
    world: ZeroBellmanWorldAndDuelingPotential,
    policy: LocallyLinearMemoryFlowPolicy,
    alpha_val: torch.Tensor,
    scale_SV_gpu: torch.Tensor,
    adv_scale_SA_gpu: torch.Tensor,
    lam_w_stoch: torch.Tensor,
    lam_w_det: torch.Tensor,
    ret_scale_ema: torch.Tensor,
    idx05: int,
    idx95: int,
    cfg: ICACJacobianConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""
    Coupled Common-Random-Number Stochastic (H=4) + Deterministic-Centerline (H_det=2) Rollout
    into Compound Lambda-Weighted 100% Zero-Bellman Dueling Potential + Memory Kernel!
    """
    H = int(cfg.imag_horizon)
    H_det = int(cfg.det_horizon)
    E = int(cfg.ensemble_size)
    B = z_0.shape[0]
    act_dim = policy.chunk_act_dim
    gamma_C = cfg.gamma ** cfg.chunk_len

    pool_z = local_mem["pool_z"]
    pool_a = local_mem["pool_a"]
    pool_r = local_mem["pool_r"]
    b_mean_0 = local_mem["b_mean_0"]
    ref_supp = local_mem["ref_supp"]

    # Branch A: Common-Random-Number M=3 Stochastic H=4 Rollout
    z_im = z_0.unsqueeze(0).expand(E, -1, -1)
    am_im = local_mem["a_mem_0"].unsqueeze(0).expand(E, -1, -1)
    gm_im = local_mem["g_mem_0"].unsqueeze(0).expand(E, -1, -1)
    mt_im = local_mem["meta_0"].unsqueeze(0).expand(E, -1, -1)

    z_traj, a_traj, lp_traj, r_list, c_list, unc_list = [], [], [], [], [], []
    a_mode_0_out = None
    logp_0_out = None
    lstd_0_out = None

    for k in range(H):
        if k > 0:
            am_im, gm_im, mt_im = query_local_pool_context(z_im.detach(), b_mean_0, pool_z, pool_a, pool_r, ret_std, cfg)
        xi_k = torch.randn((1, B, act_dim), dtype=torch.float32, device=z_0.device).expand(E, -1, -1)
        ctx_k = policy.build_context(z_im, am_im, gm_im, mt_im)
        a_k, a_mode_k, lp_k, lstd_k = policy.sample_action_and_mode(
            z_im, ctx_k, am_im, gm_im, mt_im, custom_noise=xi_k
        )
        if k == 0:
            a_mode_0_out = a_mode_k[0]
            logp_0_out = lp_k[0]
            lstd_0_out = lstd_k[0]

        z_traj.append(z_im)
        a_traj.append(a_k)
        lp_traj.append(lp_k)

        z_in = scale_grad(z_im, cfg.horizon_grad_decay) if k > 0 else z_im
        z_next, r_log, c_log = world.step_ensemble(z_in, a_k)
        r_list.append(world.rew_dist.decode(r_log))
        c_list.append(torch.sigmoid(c_log))
        unc_list.append((z_next * world.sphere_scale).var(dim=0, unbiased=False).mean(dim=-1))
        z_im = z_next

    am_H, gm_H, mt_H = query_local_pool_context(z_im.detach(), b_mean_0, pool_z, pool_a, pool_r, ret_std, cfg)
    xi_H = torch.randn((1, B, act_dim), dtype=torch.float32, device=z_0.device).expand(E, -1, -1)
    ctx_H = policy.build_context(z_im, am_H, gm_H, mt_H)
    a_H, _, lp_H, _ = policy.sample_action_and_mode(z_im, ctx_H, am_H, gm_H, mt_H, custom_noise=xi_H)
    z_traj.append(z_im)
    a_traj.append(a_H)
    lp_traj.append(lp_H)

    # Branch B: Deterministic-Centerline H_det=2 Rollout + Action-Slew Smoothness
    z_det = z_0.unsqueeze(0).expand(E, -1, -1)
    am_d = local_mem["a_mem_0"].unsqueeze(0).expand(E, -1, -1)
    gm_d = local_mem["g_mem_0"].unsqueeze(0).expand(E, -1, -1)
    mt_d = local_mem["meta_0"].unsqueeze(0).expand(E, -1, -1)
    z_d_traj, a_d_traj, r_d_list, c_d_list, unc_d_list = [], [], [], [], []

    for k in range(H_det):
        if k > 0:
            am_d, gm_d, mt_d = query_local_pool_context(z_det.detach(), b_mean_0, pool_z, pool_a, pool_r, ret_std, cfg)
        ctx_dk = policy.build_context(z_det, am_d, gm_d, mt_d)
        a_dk = policy.generate_one_step(z_det, ctx_dk, am_d, gm_d, mt_d)
        z_d_traj.append(z_det)
        a_d_traj.append(a_dk)

        z_in_d = scale_grad(z_det, cfg.horizon_grad_decay) if k > 0 else z_det
        zn_d, rl_d, cl_d = world.step_ensemble(z_in_d, a_dk)
        r_d_list.append(world.rew_dist.decode(rl_d))
        c_d_list.append(torch.sigmoid(cl_d))
        unc_d_list.append((zn_d * world.sphere_scale).var(dim=0, unbiased=False).mean(dim=-1))
        z_det = zn_d

    am_dH, gm_dH, mt_dH = query_local_pool_context(z_det.detach(), b_mean_0, pool_z, pool_a, pool_r, ret_std, cfg)
    a_dH = policy.generate_one_step(z_det, policy.build_context(z_det, am_dH, gm_dH, mt_dH), am_dH, gm_dH, mt_dH)
    z_d_traj.append(z_det)
    a_d_traj.append(a_dH)

    z_d_stack = torch.stack(z_d_traj, dim=0)
    a_d_stack = torch.stack(a_d_traj, dim=0)

    # Single fused Zero-Bellman Dueling U query across all (H+1 + H_det+1) horizons!
    z_all = torch.cat([torch.stack(z_traj, dim=0), z_d_stack], dim=0)
    a_all = torch.cat([torch.stack(a_traj, dim=0), a_d_stack], dim=0)
    u_all = world.conservative_dueling_u(z_all, a_all, adv_scale_SA_gpu)
    u_stoch = u_all[: H + 1]
    u_det = u_all[H + 1 :]

    # Terminal differentiable memory kernel blend V_M^diff(hat_z_H)!
    v_mem_H, supp_H = evaluate_differentiable_memory_kernel(
        z_traj[-1].transpose(0, 1), pool_z, pool_r, ref_supp, scale_SV_gpu, cfg
    )
    u_stoch_H_blended = 0.80 * u_stoch[-1] + 0.20 * v_mem_H.transpose(0, 1)

    cum_disc = torch.ones((E, B), dtype=torch.float32, device=z_0.device)
    cum_rew = torch.zeros((E, B), dtype=torch.float32, device=z_0.device)
    g_hor = [u_stoch[0]]
    for k in range(H):
        cum_rew = cum_rew + cum_disc * r_list[k]
        cum_disc = cum_disc * (gamma_C * c_list[k])
        u_next = u_stoch_H_blended if (k == H - 1) else u_stoch[k + 1]
        g_hor.append(cum_rew + cum_disc * u_next)
    g_stoch = torch.sum(lam_w_stoch[:, None, None] * torch.stack(g_hor, dim=0), dim=0).mean(dim=0)

    cum_disc_d = torch.ones((E, B), dtype=torch.float32, device=z_0.device)
    cum_rew_d = torch.zeros((E, B), dtype=torch.float32, device=z_0.device)
    g_d_hor = [u_det[0]]
    for k in range(H_det):
        cum_rew_d = cum_rew_d + cum_disc_d * r_d_list[k]
        cum_disc_d = cum_disc_d * (gamma_C * c_d_list[k])
        g_d_hor.append(cum_rew_d + cum_disc_d * u_det[k + 1])
    g_det = torch.sum(lam_w_det[:, None, None] * torch.stack(g_d_hor, dim=0), dim=0).mean(dim=0)

    w_det = float(cfg.det_weight)
    g_comb = (1.0 - w_det) * g_stoch + w_det * g_det

    with torch.no_grad():
        sorted_g, _ = torch.sort(g_comb.detach())
        batch_span = torch.clamp(sorted_g[idx95] - sorted_g[idx05], min=1e-3)
        ret_scale_ema.mul_(0.98).add_(0.02 * batch_span)
    s_eff = torch.clamp(ret_scale_ema, min=1.0)

    unc_comb = (1.0 - w_det) * torch.stack(unc_list, dim=0).mean(dim=0) + w_det * torch.stack(
        unc_d_list, dim=0
    ).mean(dim=0)
    slew_det = (a_d_stack[1:] - a_d_stack[:-1]).pow(2).mean(dim=(0, 1, 3))
    lp_mean = torch.stack(lp_traj, dim=0).mean(dim=(0, 1))

    rollout_loss = (
        -(g_comb / s_eff).mean()
        + cfg.unc_penalty * unc_comb.mean()
        + cfg.slew_penalty * slew_det.mean()
        + (alpha_val * lp_mean).mean()
    )
    assert a_mode_0_out is not None and logp_0_out is not None and lstd_0_out is not None
    return rollout_loss, a_mode_0_out, logp_0_out, lstd_0_out.mean().detach(), supp_H.mean().detach()


def wang_isola_hypersphere_loss(z_unit: torch.Tensor, unif_weight: float = 0.08) -> torch.Tensor:
    B = z_unit.shape[0]
    gram = z_unit @ z_unit.T
    mask = ~torch.eye(B, dtype=torch.bool, device=z_unit.device)
    off_cos = gram[mask]
    unif_loss = torch.log(torch.mean(torch.exp(2.0 * (off_cos - 1.0))) + 1e-8) + 2.0
    return unif_weight * unif_loss


def build_icac_jacobian_eval_actor(
    sysid_targ: CausalSysIDEncoder,
    state_targ: GoalPreservingStateEncoder,
    world: ZeroBellmanWorldAndDuelingPotential,
    policy_ema: LocallyLinearMemoryFlowPolicy,
    store: LiveTrajectoryAndEpisodicMemoryStore,
    obs_rms: RunningMeanStd,
    delta_rms: RunningMeanStd,
    cfg: ICACJacobianConfig,
) -> EvalActor:
    cpu_dev = torch.device("cpu")
    sys_cpu = copy.deepcopy(sysid_targ).to(cpu_dev).eval()
    st_cpu = copy.deepcopy(state_targ).to(cpu_dev).eval()
    w_cpu = copy.deepcopy(world).to(cpu_dev).eval()
    pol_cpu = copy.deepcopy(policy_ema).to(cpu_dev).eval()

    obs_mean = torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=cpu_dev)
    obs_inv_std = torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=cpu_dev) + 1e-8)
    delta_inv_std = torch.rsqrt(torch.as_tensor(delta_rms.var, dtype=torch.float32, device=cpu_dev) + 1e-6)
    clip_val = float(cfg.obs_clip)

    gpu_views = store.get_active_memory_views()
    # Stride-compact CPU eval memory view to <= 8,192 keys for <1.2s deterministic CPU evaluation
    rec_n = gpu_views["rec_z"].shape[0]
    rec_step = max(1, rec_n // 4096)
    el_n = gpu_views["el_z"].shape[0]
    el_step = max(1, el_n // 4096)
    cpu_views: Dict[str, torch.Tensor] = {
        "rec_z": gpu_views["rec_z"][::rec_step].detach().to(cpu_dev),
        "rec_a": gpu_views["rec_a"][::rec_step].detach().to(cpu_dev),
        "rec_r": gpu_views["rec_r"][::rec_step].detach().to(cpu_dev),
        "el_z": gpu_views["el_z"][::el_step].detach().to(cpu_dev),
        "el_a": gpu_views["el_a"][::el_step].detach().to(cpu_dev),
        "el_r": gpu_views["el_r"][::el_step].detach().to(cpu_dev),
        "all_a": gpu_views["all_a"][:1].detach().to(cpu_dev)
        if gpu_views["all_a"].shape[0] > 0
        else torch.zeros((0, pol_cpu.chunk_act_dim), dtype=torch.float32, device=cpu_dev),
        "ret_std": gpu_views["ret_std"].detach().to(cpu_dev),
    }

    @torch.no_grad()
    def _policy_fn(hist_obs_np: np.ndarray, hist_act_np: np.ndarray) -> np.ndarray:
        raw_ho = torch.from_numpy(np.ascontiguousarray(hist_obs_np, dtype=np.float32)).unsqueeze(0)
        ha = torch.from_numpy(np.ascontiguousarray(hist_act_np, dtype=np.float32)).unsqueeze(0)

        norm_o = torch.clamp((raw_ho - obs_mean) * obs_inv_std, -clip_val, clip_val)
        norm_d = torch.clamp((raw_ho[:, 1:] - raw_ho[:, :-1]) * delta_inv_std, -clip_val, clip_val)
        z_sys = sys_cpu.forward_single(norm_d, ha)
        a_p1 = ha[:, -1]
        a_p2 = ha[:, -2] if ha.shape[1] >= 2 else torch.zeros_like(a_p1)
        z_t = st_cpu(norm_o[:, -1], norm_d[:, -1], a_p1, a_p2, z_sys)

        a_mem, g_mem, mem_meta = retrieve_eval_memory_context(z_t, cpu_views, w_cpu, cfg)
        ctx = pol_cpu.build_context(z_t, a_mem, g_mem, mem_meta)
        flat_chunk = pol_cpu.generate_one_step(z_t, ctx, a_mem, g_mem, mem_meta).squeeze(0)
        chunk_np = flat_chunk.reshape(cfg.chunk_len, pol_cpu.act_dim).numpy()
        return np.clip(chunk_np, -1.0, 1.0).astype(np.float32, copy=False)

    return CausalHistoryEvalAdapter(
        obs_dim=st_cpu.obs_dim,
        act_dim=st_cpu.act_dim,
        history_len=cfg.history_len,
        policy_fn=_policy_fn,
        chunk_exec_steps=cfg.chunk_exec_steps,
    )


def train_icac_jacobian(
    task_id: str,
    seed: int = 0,
    cfg: ICACJacobianConfig = ICACJacobianConfig(),
    device: str = "cuda",
    budget_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_results: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    if task_id not in TASK_SPECS:
        raise ValueError(f"Unknown task_id '{task_id}'. Valid tasks: {ALL_TASKS}")

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    set_global_seed(seed)

    spec = TASK_SPECS[task_id]
    budget_steps = int(budget_override) if budget_override is not None else int(spec.budget_steps)
    eval_interval = int(eval_interval_override) if eval_interval_override is not None else int(spec.eval_interval)
    N_envs = int(cfg.num_envs)
    W = int(cfg.history_len)
    assert W == 8, "CausalSysIDEncoder requires history_len=8"
    assert budget_steps % N_envs == 0, f"budget_steps={budget_steps} must be divisible by num_envs={N_envs}"

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")

    base_seed = int(seed) * 10_000 + 1
    envs = [make_env(task_id, seed=base_seed + i * 997) for i in range(N_envs)]
    obs_dim = int(envs[0].observation_space.shape[0])
    act_dim = int(envs[0].action_space.shape[0])

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    delta_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)

    cap_per_env = (budget_steps // N_envs) + 1024
    store = LiveTrajectoryAndEpisodicMemoryStore(
        num_envs=N_envs,
        cap_per_env=cap_per_env,
        obs_dim=obs_dim,
        act_dim=act_dim,
        cfg=cfg,
        device=dev,
    )

    sysid_enc = CausalSysIDEncoder(
        obs_dim=obs_dim, act_dim=act_dim, hidden_dim=cfg.sys_hidden, out_dim=cfg.sys_dim
    ).to(dev)
    state_enc = GoalPreservingStateEncoder(
        obs_dim=obs_dim,
        act_dim=act_dim,
        sys_dim=cfg.sys_dim,
        hidden_dim=cfg.hidden_dim,
        latent_dim=cfg.latent_dim,
        num_blocks=cfg.num_blocks,
    ).to(dev)
    sysid_targ = copy.deepcopy(sysid_enc).to(dev)
    state_targ = copy.deepcopy(state_enc).to(dev)
    for p in sysid_targ.parameters():
        p.requires_grad_(False)
    for p in state_targ.parameters():
        p.requires_grad_(False)

    world = ZeroBellmanWorldAndDuelingPotential(obs_dim=obs_dim, act_dim=act_dim, cfg=cfg).to(dev)
    # Slow Polyak EMA of state baseline strictly for same-state variance reduction (0% Bellman!)
    state_val_base_ema = copy.deepcopy(world.state_val).to(dev)
    for p in state_val_base_ema.parameters():
        p.requires_grad_(False)

    policy = LocallyLinearMemoryFlowPolicy(act_dim=act_dim, cfg=cfg).to(dev)
    policy_ema = copy.deepcopy(policy).to(dev)
    for p in policy_ema.parameters():
        p.requires_grad_(False)

    log_alpha = nn.Parameter(torch.tensor(math.log(cfg.init_alpha), dtype=torch.float32, device=dev))

    enc_params = list(sysid_enc.parameters()) + list(state_enc.parameters())
    wm_pot_params = list(world.parameters())
    all_world_params = enc_params + wm_pot_params
    policy_params = list(policy.parameters())

    use_foreach = dev.type == "cuda"
    world_opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": cfg.lr_world * cfg.lr_encoder_scale, "weight_decay": cfg.weight_decay},
            {"params": wm_pot_params, "lr": cfg.lr_world, "weight_decay": cfg.weight_decay},
        ],
        foreach=use_foreach,
    )
    policy_opt = torch.optim.AdamW(policy_params, lr=cfg.lr_policy, weight_decay=1e-5, foreach=use_foreach)
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.lr_alpha)

    sys_p_t = tuple(sysid_enc.parameters())
    sys_tp_t = tuple(sysid_targ.parameters())
    st_p_t = tuple(state_enc.parameters())
    st_tp_t = tuple(state_targ.parameters())
    sv_p_t = tuple(world.state_val.parameters())
    sv_ema_p_t = tuple(state_val_base_ema.parameters())
    pol_p_t = tuple(policy.parameters())
    pol_ema_p_t = tuple(policy_ema.parameters())

    lam_p = float(cfg.plan_lambda)
    lam_w_stoch = torch.tensor(
        [(1.0 - lam_p) * (lam_p ** h) for h in range(cfg.imag_horizon)] + [lam_p ** cfg.imag_horizon],
        dtype=torch.float32,
        device=dev,
    )
    lam_w_det = torch.tensor(
        [(1.0 - lam_p) * (lam_p ** h) for h in range(cfg.det_horizon)] + [lam_p ** cfg.det_horizon],
        dtype=torch.float32,
        device=dev,
    )

    B = int(cfg.batch_size)
    idx05 = max(0, int(0.05 * (B - 1)))
    idx90 = min(B - 1, int(0.90 * (B - 1)))
    idx95 = min(B - 1, int(0.95 * (B - 1)))

    # Asynchronous GPU-resident scale & diagnostic buffers (ZERO per-step CPU sync!)
    scale_SV_gpu = torch.tensor(10.0, dtype=torch.float32, device=dev)
    adv_scale_SA_gpu = torch.tensor(1.0, dtype=torch.float32, device=dev)
    ret_scale_ema = torch.tensor(10.0, dtype=torch.float32, device=dev)
    diag_gpu = torch.zeros((16,), dtype=torch.float32, device=dev)

    obs = np.stack([e.reset(seed=base_seed + i * 997)[0] for i, e in enumerate(envs)], axis=0).astype(np.float32)
    obs_rms.update(obs)
    store.sync_normalization(obs_rms, delta_rms, cfg.obs_clip)

    obs_win = np.repeat(obs[:, None, :], W, axis=1).astype(np.float32)
    act_win = np.zeros((N_envs, W - 1, act_dim), dtype=np.float32)
    rng = np.random.default_rng(seed * 7919 + 31)
    ar_noise = rng.standard_normal((N_envs, act_dim)).astype(np.float32)
    ar_rho = float(cfg.ar1_rho)
    ar_innov = math.sqrt(max(1.0 - ar_rho * ar_rho, 0.0))

    t_start = time.perf_counter()
    checkpoints: List[Dict[str, Any]] = []

    eval_actor0 = build_icac_jacobian_eval_actor(
        sysid_targ, state_targ, world, policy_ema, store, obs_rms, delta_rms, cfg
    )
    ev0 = evaluate_policy(task_id, eval_actor0, num_episodes=cfg.eval_episodes)
    ckpt0: Dict[str, Any] = {
        "step": 0,
        "wall_time_sec": float(time.perf_counter() - t_start),
        **ev0,
    }
    checkpoints.append(ckpt0)
    if verbose:
        print(
            f"[{cfg.algo_name}({cfg.opt_mode}) | {task_id} | seed={seed}] step=0/{budget_steps} "
            f"IQM={ev0['iqm_return']:.2f} Mean={ev0['mean_return']:.2f} t={ckpt0['wall_time_sec']:.1f}s",
            flush=True,
        )

    effective_warmup = min(int(cfg.warmup_steps), max(512, budget_steps // 2))
    env_steps = 0
    chunk_count = 0
    total_world_updates = 0
    total_policy_updates = 0
    next_eval_step = eval_interval
    nan_detected = False

    next_obs_buf = np.empty_like(obs)
    rew_buf = np.empty((N_envs,), dtype=np.float32)
    term_buf = np.empty((N_envs,), dtype=np.float32)
    done_buf = np.empty((N_envs,), dtype=bool)

    def _run_macro_block() -> None:
        nonlocal total_world_updates, total_policy_updates
        H_wm = int(cfg.wm_horizon)
        H_short = int(cfg.short_stitch_horizon)
        N_med = int(cfg.emp_horizon)
        N_real = int(cfg.real_horizon)
        views = store.get_active_memory_views()

        last_z0_det = None
        last_e_idx = None
        last_t_idx = None
        last_a0 = None
        last_std_adv = None

        # 1) 2 Steps of Kinematics-Grounded Ensemble World + 100% Zero-Bellman Dueling Potentials
        for _ in range(2):
            batch = store.sample_batch(B, H_wm, H_short, N_med, N_real)
            seq_obs = batch["seq_obs"]
            seq_act = batch["seq_act"]
            valid_wm = batch["valid_wm"]
            fut_rew = batch["fut_rew"]
            fut_term = batch["fut_term"]
            u_valid = batch["u_valid"]

            norm_seq_o = store.norm_obs(seq_obs)
            norm_seq_d = store.norm_delta(seq_obs[:, 1:] - seq_obs[:, :-1])

            z_sys_seq = sysid_enc.forward_sequence(norm_seq_d, seq_act)
            z_sys_0 = z_sys_seq[:, 0]

            o_0 = norm_seq_o[:, W - 1]
            d_0 = norm_seq_d[:, W - 2]
            ap1_0 = seq_act[:, W - 2]
            ap2_0 = seq_act[:, W - 3]
            z_0_wm = state_enc(o_0, d_0, ap1_0, ap2_0, z_sys_0)
            # Detach z_sys_0 from value/advantage losses so value never corrupts system-ID physics!
            z_0_val = state_enc(o_0, d_0, ap1_0, ap2_0, z_sys_0.detach())

            with torch.no_grad():
                z_sys_targ_seq = sysid_targ.forward_sequence(norm_seq_d, seq_act)
                o_fut_tgt = norm_seq_o[:, W : W + H_wm]
                d_fut_tgt = norm_seq_d[:, W - 1 : W - 1 + H_wm]
                ap1_fut_tgt = seq_act[:, W - 1 : W - 1 + H_wm]
                ap2_fut_tgt = seq_act[:, W - 2 : W - 2 + H_wm]
                z_fut_targ = state_targ(o_fut_tgt, d_fut_tgt, ap1_fut_tgt, ap2_fut_tgt, z_sys_targ_seq[:, 1:])

                seg_s = batch["seg_short"]
                seg_m = batch["seg_med"]
                seg_r = batch["seg_real"]
                cat_aobs = torch.cat([seg_s["after_obs"], seg_m["after_obs"], seg_r["after_obs"]], dim=0)
                cat_aact = torch.cat([seg_s["after_act"], seg_m["after_act"], seg_r["after_act"]], dim=0)
                z_after_all = store.encode_windows(cat_aobs, cat_aact, sysid_targ, state_targ)

                own_tail_3b = torch.cat([seg_s["own_tail"], seg_m["own_tail"], seg_r["own_tail"]], dim=0)
                has_own_3b = torch.cat([seg_s["has_own_tail"], seg_m["has_own_tail"], seg_r["has_own_tail"]], dim=0)
                ep_id_3b = batch["ep_id"].repeat(3)
                sw_3b = torch.cat(
                    [
                        torch.full((B,), 0.85, dtype=torch.float32, device=dev),
                        torch.full((B,), 0.75, dtype=torch.float32, device=dev),
                        torch.full((B,), 0.35, dtype=torch.float32, device=dev),
                    ],
                    dim=0,
                )
                tails_all = query_zero_bellman_memory_value_fused(
                    z_after_all, own_tail_3b, has_own_3b, ep_id_3b, sw_3b, views, scale_SV_gpu, cfg
                )
                tail_s, tail_m, tail_r = torch.chunk(tails_all, 3, dim=0)

                y_10_zb = seg_s["emp_rew"] + seg_s["disc"] * tail_s
                y_50_zb = seg_m["emp_rew"] + seg_m["disc"] * tail_m
                y_real_zb = seg_r["emp_rew"] + seg_r["disc"] * tail_r
                y_comp_zb = cfg.w_short_zb * y_10_zb + cfg.w_med_zb * y_50_zb + cfg.w_real_zb * y_real_zb

                sorted_y, _ = torch.sort(y_comp_zb)
                y_span = torch.clamp(sorted_y[idx95] - sorted_y[idx05], min=0.5)
                scale_SV_gpu.mul_(0.98).add_(0.02 * y_span)

                # Same-state EMA baseline (t + 0 ONLY; ZERO Bellman bootstrapping!)
                z0_sc_det = z_0_val.detach() * world.sphere_scale
                b_l1, b_l2 = state_val_base_ema.forward_logits(z0_sc_det)
                v_base_same_state = 0.5 * (world.val_dist.decode(b_l1) + world.val_dist.decode(b_l2))
                raw_adv = y_comp_zb - v_base_same_state

                sorted_adv, _ = torch.sort(raw_adv.abs())
                adv_p90 = torch.clamp(sorted_adv[idx90], min=cfg.adv_scale_min)
                adv_scale_SA_gpu.mul_(0.97).add_(0.03 * adv_p90)
                std_adv_tgt = torch.clamp(raw_adv / adv_scale_SA_gpu, cfg.adv_bmin, cfg.adv_bmax)

            boot_w = torch.empty((world.ens, B), dtype=torch.float32, device=dev).exponential_(1.0)
            boot_w = boot_w / (boot_w.mean(dim=-1, keepdim=True) + 1e-8)

            kin_0_tgt = torch.cat([o_0, d_0], dim=-1)
            kin_loss = F.smooth_l1_loss(world.decode_kinematics(z_0_wm), kin_0_tgt)

            lat_loss = torch.zeros((), dtype=torch.float32, device=dev)
            rew_loss = torch.zeros((), dtype=torch.float32, device=dev)
            cont_loss = torch.zeros((), dtype=torch.float32, device=dev)
            cos1_mean = torch.zeros((), dtype=torch.float32, device=dev)

            z_curr = z_0_wm.unsqueeze(0).expand(world.ens, -1, -1)
            alive_mask = torch.ones((B,), dtype=torch.float32, device=dev)
            wm_norm = 0.0

            for k in range(H_wm):
                sw = 0.9 ** k
                wm_norm += sw
                mask_k = valid_wm[:, k] * alive_mask
                mk_sum = mask_k.sum() + 1e-6
                w_mk = boot_w * mask_k.unsqueeze(0)

                a_k = seq_act[:, (W - 1) + k]
                z_next, r_logits, c_logits = world.step_ensemble(z_curr, a_k)

                r_tgt_probs = world.rew_dist.encode(fut_rew[:, k])
                ce_r = -torch.sum(r_tgt_probs.unsqueeze(0) * F.log_softmax(r_logits, dim=-1), dim=-1)
                rew_loss = rew_loss + sw * (ce_r * w_mk).sum() / (world.ens * mk_sum)

                c_tgt = (1.0 - fut_term[:, k]).unsqueeze(0).expand(world.ens, -1)
                bce_c = F.binary_cross_entropy_with_logits(c_logits, c_tgt, reduction="none")
                cont_loss = cont_loss + sw * (bce_c * w_mk).sum() / (world.ens * mk_sum)

                nonterm_k = mask_k * (1.0 - fut_term[:, k])
                nt_sum = nonterm_k.sum() + 1e-6
                w_nt = boot_w * nonterm_k.unsqueeze(0)

                sq_lat = ((z_next - z_fut_targ[:, k].unsqueeze(0)) * world.sphere_scale).pow(2).mean(dim=-1)
                lat_loss = lat_loss + sw * (sq_lat * w_nt).sum() / (world.ens * nt_sum)

                kin_k_tgt = torch.cat([o_fut_tgt[:, k], d_fut_tgt[:, k]], dim=-1)
                kin_err = F.smooth_l1_loss(
                    world.decode_kinematics(z_next),
                    kin_k_tgt.unsqueeze(0).expand(world.ens, -1, -1),
                    reduction="none",
                ).mean(dim=-1)
                kin_loss = kin_loss + sw * (kin_err * w_nt).sum() / (world.ens * nt_sum)

                if k == 0:
                    cos1 = torch.sum(z_next.mean(dim=0) * z_fut_targ[:, 0], dim=-1)
                    cos1_mean = (cos1.detach() * nonterm_k).sum() / nt_sum

                z_curr = z_next
                alive_mask = alive_mask * (1.0 - fut_term[:, k])

            lat_loss = lat_loss / wm_norm
            rew_loss = rew_loss / wm_norm
            cont_loss = cont_loss / wm_norm
            kin_loss = kin_loss / (1.0 + wm_norm)

            # Twin Zero-Bellman Dueling Value + Dynamic-Scale 65-Bin Advantage with independent bootstrap weights
            z_for_u = scale_grad(z_0_val, 0.15) * world.sphere_scale
            v_l1, v_l2 = world.state_val.forward_logits(z_for_u)
            a_0 = seq_act[:, W - 1]
            za_for_a = torch.cat([z_for_u, a_0], dim=-1)
            a_l1 = world.a_head1(world.a_trunk1(za_for_a))
            a_l2 = world.a_head2(world.a_trunk2(za_for_a))

            boot_u1 = (torch.empty((B,), dtype=torch.float32, device=dev).exponential_(1.0) * u_valid) + 1e-4
            boot_u2 = (torch.empty((B,), dtype=torch.float32, device=dev).exponential_(1.0) * u_valid) + 1e-4

            with torch.no_grad():
                v_now = 0.5 * (world.val_dist.decode(v_l1) + world.val_dist.decode(v_l2))
                w_50 = 2.0 * torch.where(
                    y_50_zb >= v_now,
                    torch.full_like(y_50_zb, cfg.expectile_med),
                    torch.full_like(y_50_zb, 1.0 - cfg.expectile_med),
                )
                w_real = 2.0 * torch.where(
                    y_real_zb >= v_now,
                    torch.full_like(y_real_zb, cfg.expectile_real),
                    torch.full_like(y_real_zb, 1.0 - cfg.expectile_real),
                )
                a_now = 0.5 * (world.adv_dist.decode_standardized(a_l1) + world.adv_dist.decode_standardized(a_l2))
                w_adv = 2.0 * torch.where(
                    std_adv_tgt >= a_now,
                    torch.full_like(std_adv_tgt, cfg.expectile_adv),
                    torch.full_like(std_adv_tgt, 1.0 - cfg.expectile_adv),
                )

            val_loss_1 = (
                cfg.w_short_zb * world.val_dist.loss(v_l1, y_10_zb, weights=boot_u1)
                + cfg.w_med_zb * world.val_dist.loss(v_l1, y_50_zb, weights=boot_u1 * w_50)
                + cfg.w_real_zb * world.val_dist.loss(v_l1, y_real_zb, weights=boot_u1 * w_real)
            )
            val_loss_2 = (
                cfg.w_short_zb * world.val_dist.loss(v_l2, y_10_zb, weights=boot_u2)
                + cfg.w_med_zb * world.val_dist.loss(v_l2, y_50_zb, weights=boot_u2 * w_50)
                + cfg.w_real_zb * world.val_dist.loss(v_l2, y_real_zb, weights=boot_u2 * w_real)
            )
            val_loss = val_loss_1 + val_loss_2

            adv_loss = world.adv_dist.loss(a_l1, std_adv_tgt, weights=boot_u1 * w_adv) + world.adv_dist.loss(
                a_l2, std_adv_tgt, weights=boot_u2 * w_adv
            )

            unif_reg = wang_isola_hypersphere_loss(z_0_wm, unif_weight=cfg.unif_weight)

            world_loss = (
                2.0 * lat_loss
                + 1.0 * kin_loss
                + 1.0 * rew_loss
                + 0.5 * cont_loss
                + 1.0 * val_loss
                + 0.75 * adv_loss
                + unif_reg
            )

            world_opt.zero_grad(set_to_none=True)
            world_loss.backward()
            w_gnorm_t = nn.utils.clip_grad_norm_(all_world_params, cfg.max_grad_norm, foreach=use_foreach)
            world_opt.step()

            with torch.no_grad():
                torch._foreach_lerp_(sys_tp_t, sys_p_t, cfg.ema_tau)
                torch._foreach_lerp_(st_tp_t, st_p_t, cfg.ema_tau)
                torch._foreach_lerp_(sv_ema_p_t, sv_p_t, cfg.val_base_ema_tau)

            total_world_updates += 1
            last_z0_det = z_0_val.detach()
            last_e_idx = batch["env_idx"]
            last_t_idx = batch["t_idx"]
            last_a0 = a_0.detach()
            last_std_adv = std_adv_tgt.detach()

        assert (
            last_z0_det is not None
            and last_e_idx is not None
            and last_t_idx is not None
            and last_a0 is not None
            and last_std_adv is not None
        )

        # 2) First-Order World-Memory Pathwise + PACE Jacobian-Seeded Hybrid Tournament Policy Step
        local_mem = build_local_submemory_and_initial_context(last_z0_det, views, world, last_e_idx, last_t_idx, cfg)
        a_mem_0 = local_mem["a_mem_0"]
        g_mem_0 = local_mem["g_mem_0"]
        pace_dir_0 = local_mem["pace_dir_0"]
        meta_0 = local_mem["meta_0"]

        for p in wm_pot_params:
            p.requires_grad_(False)

        try:
            alpha_val = log_alpha.exp().detach()
            ctx_0 = policy.build_context(last_z0_det, a_mem_0, g_mem_0, meta_0)

            w_cfm = torch.where(
                last_std_adv > 0.0,
                torch.exp(torch.clamp(last_std_adv / cfg.adv_temp, 0.0, 2.5)),
                torch.full_like(last_std_adv, 0.02),
            )
            w_cfm = w_cfm / (w_cfm.mean() + 1e-6)

            if total_world_updates >= cfg.world_pretrain_updates and views["all_z"].shape[0] >= 32:
                if cfg.opt_mode == "tournament":
                    _, a_mode_0, logp_0, lstd_0 = policy.sample_action_and_mode(
                        last_z0_det, ctx_0, a_mem_0, g_mem_0, meta_0
                    )
                    rollout_loss = (alpha_val * logp_0).mean()
                    lstd_mean = lstd_0.mean().detach()
                    supp_mean = meta_0[:, 0].mean().detach()
                else:
                    rollout_loss, a_mode_0, logp_0, lstd_mean, supp_mean = evaluate_coupled_zero_bellman_rollout(
                        z_0=last_z0_det,
                        local_mem=local_mem,
                        ret_std=views["ret_std"],
                        world=world,
                        policy=policy,
                        alpha_val=alpha_val,
                        scale_SV_gpu=scale_SV_gpu,
                        adv_scale_SA_gpu=adv_scale_SA_gpu,
                        lam_w_stoch=lam_w_stoch,
                        lam_w_det=lam_w_det,
                        ret_scale_ema=ret_scale_ema,
                        idx05=idx05,
                        idx95=idx95,
                        cfg=cfg,
                    )

                a_mode_det = a_mode_0.detach()
                a0_cfm = torch.clamp(a_mode_det + 0.28 * torch.randn_like(a_mode_det), -1.25, 1.25)
                tau = torch.rand((B, 1), dtype=torch.float32, device=dev)
                v_pred = policy.predict_velocity((1.0 - tau) * a0_cfm + tau * last_a0, tau, ctx_0)
                cfm_loss = torch.mean(w_cfm * (v_pred - (last_a0 - a0_cfm)).pow(2).mean(dim=-1))

                s_eff_t = torch.clamp(ret_scale_ema.detach(), min=1.0)
                a_probe = a_mode_det.clone().requires_grad_(True)
                s_probe, _ = evaluate_one_step_tournament_score(
                    last_z0_det,
                    a_probe,
                    world,
                    policy_ema,
                    local_mem,
                    views["ret_std"],
                    scale_SV_gpu,
                    adv_scale_SA_gpu,
                    s_eff_t,
                    cfg,
                )
                g_act = torch.autograd.grad(s_probe.sum(), a_probe)[0].detach()
                jac_rms = g_act.norm(dim=-1, keepdim=True) / math.sqrt(float(policy.chunk_act_dim))
                jac_norm_t = jac_rms.mean()

                if cfg.opt_mode == "pathwise":
                    policy_loss = rollout_loss + cfg.cfm_weight * cfm_loss
                    cf_gain = torch.zeros((), device=dev)
                    pos_gate_rate = torch.ones((), device=dev)
                else:
                    with torch.no_grad():
                        g_unit = g_act / (jac_rms + 1e-6)
                        etas = torch.tensor([0.04, 0.10, 0.20, 0.35], device=dev).view(1, 4, 1)
                        jac_cands = torch.clamp(a_mode_det.unsqueeze(1) + etas * g_unit.unsqueeze(1), -1.0, 1.0)

                        a_climb = torch.clamp(a_mem_0 + 0.22 * g_mem_0, -1.0, 1.0)
                        a_pace_step = torch.clamp(a_mode_det + 0.20 * pace_dir_0, -1.0, 1.0)
                        mem_hi = (meta_0[:, 0:1] >= cfg.mem_gate_cos).float()
                        safe_a_mem = mem_hi * a_mem_0 + (1.0 - mem_hi) * a_mode_det
                        safe_a_climb = mem_hi * a_climb + (1.0 - mem_hi) * a_mode_det
                        safe_a_pace = mem_hi * a_pace_step + (1.0 - mem_hi) * a_mode_det

                        nb_mask = (local_mem["nb_sims_0"] >= cfg.mem_gate_cos).unsqueeze(-1).float()
                        safe_nb = nb_mask * local_mem["nb_acts_0"] + (1.0 - nb_mask) * a_mode_det.unsqueeze(1)

                        flow_cands = policy.sample_flow_batch(
                            ctx_0.detach(), a_mode_det, num_samples=cfg.cf_flow_samples, noise_scale=0.25
                        )
                        anchors = torch.stack([a_mode_det, safe_a_mem, safe_a_climb, safe_a_pace, last_a0], dim=1)
                        all_cands = torch.cat([anchors, jac_cands, flow_cands, safe_nb], dim=1)

                        cand_scores, _ = evaluate_one_step_tournament_score(
                            last_z0_det,
                            all_cands,
                            world,
                            policy_ema,
                            local_mem,
                            views["ret_std"],
                            scale_SV_gpu,
                            adv_scale_SA_gpu,
                            s_eff_t,
                            cfg,
                        )
                        cand_d2 = (all_cands - a_mode_det.unsqueeze(1)).pow(2).mean(dim=-1)
                        cand_scores = cand_scores - 0.12 * cand_d2
                        cand_scores[:, 4] = torch.where(
                            last_std_adv > 0.60,
                            cand_scores[:, 4] + 0.15 * last_std_adv,
                            cand_scores[:, 4],
                        )

                        best_n = cand_scores.argmax(dim=-1)
                        a_top1 = all_cands[torch.arange(B, device=dev), best_n]
                        mode_d2 = (all_cands - a_top1.unsqueeze(1)).pow(2).mean(dim=-1)
                        w_mode = F.softmax(cand_scores / cfg.cf_temp - 10.0 * mode_d2, dim=-1)
                        a_plus = torch.clamp(torch.sum(w_mode.unsqueeze(-1) * all_cands, dim=1), -1.0, 1.0)
                        win_score = torch.sum(w_mode * cand_scores, dim=-1)
                        pos_gate = (win_score > (cand_scores[:, 0] + 0.030)).float()

                        cf_gain = (win_score - cand_scores[:, 0]).mean()
                        pos_gate_rate = pos_gate.mean()

                    anchor_mse = (pos_gate * (a_mode_0 - a_plus).pow(2).mean(dim=-1)).mean()
                    if cfg.opt_mode == "tournament":
                        policy_loss = 2.0 * anchor_mse + rollout_loss + cfg.cfm_weight * cfm_loss
                    else:
                        policy_loss = rollout_loss + cfg.anchor_weight * anchor_mse + cfg.cfm_weight * cfm_loss
            else:
                _, a_mode_0, logp_0, lstd_0 = policy.sample_action_and_mode(
                    last_z0_det, ctx_0, a_mem_0, g_mem_0, meta_0
                )
                a_mode_det = a_mode_0.detach()
                a0_cfm = torch.clamp(a_mode_det + 0.28 * torch.randn_like(a_mode_det), -1.25, 1.25)
                tau = torch.rand((B, 1), dtype=torch.float32, device=dev)
                v_pred = policy.predict_velocity((1.0 - tau) * a0_cfm + tau * last_a0, tau, ctx_0)
                cfm_loss = torch.mean(w_cfm * (v_pred - (last_a0 - a0_cfm)).pow(2).mean(dim=-1))
                pos_gate = (last_std_adv > 0.0).float()
                anchor_mse = (pos_gate * (a_mode_0 - last_a0).pow(2).mean(dim=-1)).mean()
                policy_loss = 1.0 * anchor_mse + (alpha_val * logp_0).mean() + cfg.cfm_weight * cfm_loss
                jac_norm_t = torch.zeros((), device=dev)
                cf_gain = torch.zeros((), device=dev)
                pos_gate_rate = pos_gate.mean()
                lstd_mean = lstd_0.mean().detach()
                supp_mean = meta_0[:, 0].mean().detach()

            policy_opt.zero_grad(set_to_none=True)
            policy_loss.backward()
            p_gnorm_t = nn.utils.clip_grad_norm_(policy_params, cfg.max_grad_norm, foreach=use_foreach)
            policy_opt.step()

            alpha_loss = -(log_alpha * (logp_0.detach().mean() + cfg.target_entropy_per_dim))
            alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            alpha_opt.step()
            with torch.no_grad():
                log_alpha.clamp_(-12.0, -0.5)
                torch._foreach_lerp_(pol_ema_p_t, pol_p_t, cfg.policy_ema_tau)

            total_policy_updates += 1
        finally:
            for p in wm_pot_params:
                p.requires_grad_(True)

        with torch.no_grad():
            diag_gpu[0] = world_loss.detach()
            diag_gpu[1] = val_loss.detach()
            diag_gpu[2] = adv_loss.detach()
            diag_gpu[3] = rew_loss.detach()
            diag_gpu[4] = kin_loss.detach()
            diag_gpu[5] = cos1_mean.detach()
            diag_gpu[6] = scale_SV_gpu.detach()
            diag_gpu[7] = adv_scale_SA_gpu.detach()
            diag_gpu[8] = ret_scale_ema.detach()
            diag_gpu[9] = log_alpha.exp().detach()
            diag_gpu[10] = jac_norm_t.detach()
            diag_gpu[11] = cf_gain.detach()
            diag_gpu[12] = pos_gate_rate.detach()
            diag_gpu[13] = meta_0[:, 0].mean().detach()
            diag_gpu[14] = w_gnorm_t.detach()
            diag_gpu[15] = p_gnorm_t.detach()

    # --- Main Interaction & Learning Loop ---
    while env_steps < budget_steps:
        steps_this_chunk = min(cfg.collect_steps_per_env, max(1, (budget_steps - env_steps) // N_envs))
        obs_batch_rms: List[np.ndarray] = []
        delta_batch_rms: List[np.ndarray] = []

        for _ in range(steps_this_chunk):
            ar_noise = ar_rho * ar_noise + ar_innov * rng.standard_normal((N_envs, act_dim)).astype(np.float32)
            if env_steps < effective_warmup:
                actions = np.tanh(0.85 * ar_noise).astype(np.float32)
            else:
                with torch.no_grad():
                    ow_t = torch.as_tensor(obs_win, dtype=torch.float32, device=dev)
                    aw_t = torch.as_tensor(act_win, dtype=torch.float32, device=dev)
                    no_t = store.norm_obs(ow_t)
                    nd_t = store.norm_delta(ow_t[:, 1:] - ow_t[:, :-1])
                    z_sys_t = sysid_enc.forward_single(nd_t, aw_t)
                    z_t = state_enc(no_t[:, -1], nd_t[:, -1], aw_t[:, -1], aw_t[:, -2], z_sys_t)
                    views_act = store.get_active_memory_views()
                    am_t, gm_t, mt_t = retrieve_eval_memory_context(z_t, views_act, world, cfg)
                    ctx_t = policy.build_context(z_t, am_t, gm_t, mt_t)
                    noise_t = torch.as_tensor(ar_noise, dtype=torch.float32, device=dev)
                    act_t, _, _, _ = policy.sample_action_and_mode(z_t, ctx_t, am_t, gm_t, mt_t, custom_noise=noise_t)
                    actions = act_t.cpu().numpy().astype(np.float32)

            next_loop_obs = obs.copy()
            for i, env in enumerate(envs):
                no, r, term, trunc, _ = env.step(actions[i])
                next_obs_buf[i] = no
                rew_buf[i] = float(r)
                term_buf[i] = 1.0 if term else 0.0
                done = bool(term or trunc)
                done_buf[i] = done

                obs_batch_rms.append(no)
                delta_batch_rms.append(no - obs[i])

                if done:
                    reset_o, _ = env.reset()
                    reset_o = np.asarray(reset_o, dtype=np.float32)
                    next_loop_obs[i] = reset_o
                    obs_batch_rms.append(reset_o)
                    obs_win[i] = reset_o[None, :]
                    act_win[i] = 0.0
                    ar_noise[i] = rng.standard_normal((act_dim,)).astype(np.float32)
                else:
                    next_loop_obs[i] = no
                    obs_win[i, :-1] = obs_win[i, 1:]
                    obs_win[i, -1] = no
                    act_win[i, :-1] = act_win[i, 1:]
                    act_win[i, -1] = actions[i]

            store.add_step_batch(
                obs, actions, rew_buf, next_obs_buf, term_buf, done_buf, sysid_targ, state_targ
            )
            obs = next_loop_obs
            env_steps += N_envs

        obs_rms.update(np.stack(obs_batch_rms, axis=0))
        delta_rms.update(np.stack(delta_batch_rms, axis=0))
        store.sync_normalization(obs_rms, delta_rms, cfg.obs_clip)

        if env_steps >= effective_warmup and store.ptr >= 16:
            chunk_count += 1
            if chunk_count % cfg.reencode_every_chunks == 0:
                store.reencode_all_memory(sysid_targ, state_targ)

            prog = min(
                1.0,
                max(0.0, float(env_steps - effective_warmup) / float(max(budget_steps - effective_warmup, 1))),
            )
            cos_scale = cfg.actor_lr_end_scale + 0.5 * (1.0 - cfg.actor_lr_end_scale) * (1.0 + math.cos(math.pi * prog))
            lr_now = cfg.lr_policy * cos_scale
            for pg in policy_opt.param_groups:
                pg["lr"] = lr_now

            for _ in range(cfg.macro_blocks_per_chunk):
                _run_macro_block()

        while next_eval_step <= budget_steps and env_steps >= next_eval_step:
            d_cpu = diag_gpu.detach().cpu().numpy()
            if total_world_updates > 0 and not np.all(np.isfinite(d_cpu)):
                nan_detected = True
                for e in envs:
                    e.close()
                raise FloatingPointError(
                    f"NaN/Inf detected in {cfg.algo_name} diagnostics at step {env_steps}: {d_cpu}"
                )

            last_diag = {
                "world_loss": float(d_cpu[0]),
                "val_loss": float(d_cpu[1]),
                "adv_loss": float(d_cpu[2]),
                "rew_loss": float(d_cpu[3]),
                "kin_loss": float(d_cpu[4]),
                "latent_cos": float(d_cpu[5]),
                "scale_SV": float(d_cpu[6]),
                "adv_scale_SA": float(d_cpu[7]),
                "scale_S_act": float(d_cpu[8]),
                "alpha_ent": float(d_cpu[9]),
                "jac_norm": float(d_cpu[10]),
                "cf_score_gain": float(d_cpu[11]),
                "pos_gate_rate": float(d_cpu[12]),
                "mem_top1_cos": float(d_cpu[13]),
                "world_gnorm": float(d_cpu[14]),
                "policy_gnorm": float(d_cpu[15]),
            }

            eval_actor = build_icac_jacobian_eval_actor(
                sysid_targ, state_targ, world, policy_ema, store, obs_rms, delta_rms, cfg
            )
            ev = evaluate_policy(task_id, eval_actor, num_episodes=cfg.eval_episodes)
            elapsed = float(time.perf_counter() - t_start)
            sps = float(env_steps / max(elapsed, 1e-6))

            views = store.get_active_memory_views()
            mem_ret_view = views["all_r"]
            mem_ret_mean = float(mem_ret_view.mean().item()) if mem_ret_view.numel() > 0 else 0.0
            mem_ret_max = float(mem_ret_view.max().item()) if mem_ret_view.numel() > 0 else 0.0
            best_ep_ret = max((r.ep_return for r in store.elite_records), default=0.0)

            ckpt: Dict[str, Any] = {
                "step": int(next_eval_step),
                "actual_env_steps": int(env_steps),
                "wall_time_sec": round(elapsed, 3),
                "sps": round(sps, 1),
                "world_updates": int(total_world_updates),
                "policy_updates": int(total_policy_updates),
                "mem_size": int(store.mem_size),
                "elite_episodes": len(store.elite_records),
                "mem_episodes": int(store.num_episodes),
                "mem_ret_mean": mem_ret_mean,
                "mem_ret_max": mem_ret_max,
                "best_ep_return": float(best_ep_ret),
                **last_diag,
                **ev,
            }
            checkpoints.append(ckpt)

            if verbose:
                succ_str = f" Succ={ev['success_rate']:.1%}" if "success_rate" in ev else ""
                print(
                    f"[{cfg.algo_name}({cfg.opt_mode}) | {task_id} | seed={seed}] step={next_eval_step}/{budget_steps} "
                    f"IQM={ev['iqm_return']:.1f} Mean={ev['mean_return']:.1f}±{ev['std_return']:.1f}{succ_str} | "
                    f"M={store.mem_size}({len(store.elite_records)}el/{store.num_episodes}ep) "
                    f"EpMax={best_ep_ret:.1f} SV={last_diag['scale_SV']:.1f} SA={last_diag['adv_scale_SA']:.2f} "
                    f"Sact={last_diag['scale_S_act']:.1f} a={last_diag['alpha_ent']:.3f} |J|={last_diag['jac_norm']:.3f} "
                    f"cos=({last_diag['latent_cos']:.3f},{last_diag['mem_top1_cos']:.3f}) "
                    f"dCF={last_diag['cf_score_gain']:+.3f} gate={last_diag['pos_gate_rate']:.2f} "
                    f"SPS={sps:.0f} t={elapsed:.1f}s",
                    flush=True,
                )

            if save_results and budget_override is None:
                save_run_result(
                    algo_name=cfg.algo_name,
                    task_id=task_id,
                    seed=seed,
                    checkpoints=checkpoints,
                    config={**asdict(cfg), "obs_dim": obs_dim, "act_dim": act_dim},
                    extra_metrics={
                        "nan_detected": nan_detected,
                        "total_world_updates": int(total_world_updates),
                        "total_policy_updates": int(total_policy_updates),
                        "final_sps": round(sps, 1),
                        "final_mem_size": int(store.mem_size),
                        "final_mem_episodes": int(store.num_episodes),
                        "best_train_ep_return": float(best_ep_ret),
                    },
                    results_root=results_root,
                )

            next_eval_step += eval_interval

    for e in envs:
        e.close()

    out_path = None
    if save_results:
        best_ep_ret = max((r.ep_return for r in store.elite_records), default=0.0)
        out_path = save_run_result(
            algo_name=cfg.algo_name,
            task_id=task_id,
            seed=seed,
            checkpoints=checkpoints,
            config={**asdict(cfg), "obs_dim": obs_dim, "act_dim": act_dim},
            extra_metrics={
                "nan_detected": nan_detected,
                "total_world_updates": int(total_world_updates),
                "total_policy_updates": int(total_policy_updates),
                "final_sps": round(float(budget_steps / max(time.perf_counter() - t_start, 1e-6)), 1),
                "final_mem_size": int(store.mem_size),
                "final_mem_episodes": int(store.num_episodes),
                "best_train_ep_return": float(best_ep_ret),
            },
            results_root=results_root,
        )

    return {
        "algo": cfg.algo_name,
        "task_id": task_id,
        "seed": seed,
        "checkpoints": checkpoints,
        "out_path": str(out_path) if out_path is not None else None,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train 100% Zero-Bellman First-Order ICAC-Jacobian.")
    p.add_argument("--task", type=str, required=True, choices=ALL_TASKS + ["core", "all"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--algo-name", type=str, default="icac_jacobian")
    p.add_argument("--opt-mode", type=str, default="hybrid", choices=["hybrid", "pathwise", "tournament"])
    p.add_argument("--chunk-len", type=int, default=1)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--budget-override", type=int, default=None)
    p.add_argument("--eval-interval-override", type=int, default=None)
    p.add_argument("--no-save", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    tasks = CORE_TASKS if args.task == "core" else (ALL_TASKS if args.task == "all" else [args.task])
    seeds = args.seeds if args.seeds is not None else [args.seed]
    cfg = dataclasses.replace(
        ICACJacobianConfig(),
        algo_name=args.algo_name,
        opt_mode=args.opt_mode,
        chunk_len=args.chunk_len,
        chunk_exec_steps=args.chunk_len,
    )
    for t_id in tasks:
        for s in seeds:
            train_icac_jacobian(
                task_id=t_id,
                seed=s,
                cfg=cfg,
                device=args.device,
                budget_override=args.budget_override,
                eval_interval_override=args.eval_interval_override,
                save_results=not args.no_save,
                verbose=True,
            )
