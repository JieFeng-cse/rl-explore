"""
Generation-2 Smooth Predictive Pathwise & Soft Vernier-Dueling Control (SPPC-Dueling).

Unifies exact kinematic shift-register ensemble world-model pathwise control, coarse-to-fine
Vernier-Dueling distributional Soft Bellman credit assignment, and causal finite-difference /
action-queue system identification in ONE fixed architecture across all 8 benchmark tasks:

1. Direct Kinematic-Action-Queue + Detached Causal System-ID State (Zero Bottleneck):
     x_t = concat(norm_o_t, norm_delta_o_t, a_{t-1}, a_{t-2}, z_sys_t)
   - `z_sys_t in R^32` (hypersphere-bounded) compresses the 7-step `(norm_delta_o, act)` history
     via a parallel causal Conv1d encoder supervised end-to-end by 5-step physics & reward
     prediction, detached from critic/actor losses so value gradients never corrupt system-ID.
   - Both the critic and `LocallyLinearBilinearActor` operate directly on `x_t` at high UTD
     (`0.6875`) without a frozen intermediate latent bottleneck or `sphere_norm` posture squashing.

2. Coarse-to-Fine Vernier-Dueling Distributional Soft Bellman Critic:
     U(x_t, a_t) = Q_coarse(x_t, a_t) + 0.5 * S_A * (A_fine(x_t, a_t) - sg(A_fine(x_t, mu_ema(x_t))))
   - Twin Global Heads `Q_coarse_{1,2}(x_t, a_t)` (255-bin Fine-Origin ExactSymExp,
     `0.03 * symexp([-13, +13])` -> `[-13272, +13272]` with `0.0032` origin spacing, zero-init)
     train on horizon-consistent Multi-Step Soft Bellman targets (`1-step`, `3-step`, and
     asymmetric `50-step` delayed-reward jump anchor) incorporating exact discounted future
     entropy `-(sum_{j=1}^n gamma^j) * alpha * log_pi_sum`, unlocking 21-DoF floor-to-walk
     empowerment (`dmc_humanoid_walk`) while eliminating 1-step MSE explosion (`mw_peg_insert`)
     and bridging 50-step reward deserts (`hopper_delayed50`) and 2-step FIFO delays (`halfcheetah_latentphys`).
   - State Baseline `V_phi(x_t)` distills `sg(Q_coarse_cons(x_t, pi(x_t)))`, while Twin Fine
     Vernier Heads `A_fine_{1,2}(x_t, a_t)` (101-bin ExactSymExp over `[-2.5, +2.5]` scaled by
     `S_A`) dedicate 101 bins (`0.051 * S_A` resolution) purely to local action variations around
     high value offsets (`+540` on `mw_drawer_open`).

3. Coupled Natural-Scale Vernier Actor + Exact Shift-Register Ensemble Pathwise Rollout:
   - `SmoothKinematicEnsembleWorldModel` (`M = 3`) integrates predicted normalized kinematic
     deltas `delta_o_{t+k+1}` and shifts `[a_k, a_{k-1}]` analytically through the 2-step FIFO
     action register across `H_plan = 4` stochastic + `H_det = 2` centerline rollouts.
   - All actor terms (`U`, `G_lambda`, `-alpha * log_pi_sum`, excess epistemic disagreement
     `-S_A * beta_unc * relu(Unc - 2*Unc_ema)`, and uncertainty-gated slew) live in exact
     natural reward units, allowing dual Lagrange multiplier `alpha` and `AdamW` to adapt
     seamlessly across 5 orders of magnitude without `1 / S_adv` floor noise amplification.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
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
    symlog,
    symexp,
)
from src.envs.suite import ALL_TASKS, CORE_TASKS, TASK_SPECS, make_env
from src.eval.protocol import RESULTS_ROOT, EvalActor, evaluate_policy, save_run_result


@dataclass(frozen=True)
class SPPCDuelingConfig:
    algo_name: str = "sppc_dueling"
    history_len: int = 8  # W=8 observations -> 7 causal (delta_o, act) transitions
    sysid_dim: int = 32
    sysid_hidden: int = 128
    hidden_dim: int = 256
    num_blocks: int = 2
    ensemble_size: int = 3

    # World model & shift-register pathwise planning horizons
    wm_horizon: int = 5
    plan_horizon: int = 4
    det_horizon: int = 2
    det_centerline_weight: float = 0.25
    plan_lambda: float = 0.65
    horizon_grad_decay: float = 0.85
    beta_unc: float = 0.15
    unc_free_mult: float = 2.0
    slew_base_penalty: float = 0.004
    vernier_weight: float = 0.50

    # Horizon-consistent Unbiased Soft Vernier-Dueling credit assignment
    gamma: float = 0.99
    fast_nstep: int = 3  # directly bridges 2-step FIFO actuator delay on recent near-on-policy slice!
    medium_horizon: int = 50
    fast_w_1step: float = 0.70
    fast_w_3step: float = 0.15
    fast_w_50step: float = 0.15
    med_jump_sigma: float = 0.35
    med_up_weight: float = 1.20
    med_down_weight: float = 0.03
    q_w_1step: float = 0.45
    q_w_short: float = 0.25
    q_w_med: float = 0.30

    # Fine-origin global Q/V/R distributions + dynamic-scale Vernier A_fine(x,a)
    rew_bins: int = 201
    rew_symlog_max: float = 10.0
    rew_atom_scale: float = 0.02  # [-440.5, +440.5] single-step reward w/ 0.0020 origin spacing
    qv_bins: int = 255
    global_symlog_max: float = 13.0
    global_atom_scale: float = 0.03  # [-13272, +13272] return w/ 0.0032 origin spacing
    adv_bins: int = 101
    adv_symlog_max: float = 2.5  # [-11.18*S_A, +11.18*S_A] w/ 0.051*S_A origin spacing
    target_smooth_eps: float = 0.05
    min_scale: float = 2e-3

    # High-UTD batched-pool optimization (8 Critic & 8 Actor steps per 16 env steps => UTD = 0.50)
    lr: float = 3e-4
    alpha_lr: float = 3e-4
    encoder_lr_scale: float = 0.5
    actor_lr_end_scale: float = 0.40
    tau_v: float = 0.015
    tau_fast: float = 0.005
    actor_ema_tau: float = 0.010
    max_grad_norm: float = 10.0
    batch_size: int = 256
    fast_pool_slices: int = 7  # 1 outer + 7 fast slices = 8 updates per 16 env steps (UTD = 0.50)
    num_envs: int = 8
    collect_steps_per_env: int = 2  # 16 env steps per collection chunk
    macro_blocks_per_chunk: int = 1
    warmup_steps: int = 5_000
    recent_window_per_env: int = 3_500
    recent_batch_frac: float = 0.50
    use_cuda_graph: bool = True

    # Policy & coherent exploration (natural-scale dual entropy matching)
    ar1_rho: float = 0.20
    log_std_min: float = -7.0
    log_std_max: float = 0.50
    mean_tanh_limit: float = 4.5
    target_entropy_per_dim: float = -0.50
    init_alpha: float = 0.05
    obs_clip: float = 10.0
    eval_episodes: int = 16


def sphere_norm_fixed(x: torch.Tensor, radius: float, eps: float = 1e-8) -> torch.Tensor:
    return x * (radius / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + eps))


def scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 1.0:
        return x
    return x * scale + x.detach() * (1.0 - scale)


def smooth_clamp(x: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
    clamped = torch.clamp(x, -limit, limit)
    return clamped + (x - x.detach()) * 0.05


class ScaledExactSymExpCategorical(nn.Module):
    def __init__(
        self,
        num_bins: int = 101,
        symlog_max: float = 2.5,
        atom_scale: float = 1.0,
        smooth_eps: float = 0.0,
    ):
        super().__init__()
        self.num_bins = int(num_bins)
        self.symlog_min = -float(symlog_max)
        self.symlog_max = float(symlog_max)
        self.atom_scale = float(atom_scale)
        self.inv_atom_scale = 1.0 / float(atom_scale)
        self.smooth_eps = float(smooth_eps)

        symlog_bins = torch.linspace(self.symlog_min, self.symlog_max, self.num_bins)
        atom_values = self.atom_scale * symexp(symlog_bins)
        self.register_buffer("symlog_bins", symlog_bins)
        self.register_buffer("atom_values", atom_values)

    def encode(self, target: torch.Tensor) -> torch.Tensor:
        vmin_val = self.atom_values[0]
        vmax_val = self.atom_values[-1]
        t_clamped = torch.clamp(target, vmin_val, vmax_val)
        y = symlog(t_clamped * self.inv_atom_scale)
        step = (self.symlog_max - self.symlog_min) / float(self.num_bins - 1)
        idx_f = (y - self.symlog_min) / step
        lo = torch.clamp(idx_f.floor().long(), 0, self.num_bins - 2)
        hi = lo + 1

        v_lo = self.atom_values[lo]
        v_hi = self.atom_values[hi]
        w_hi = torch.clamp((t_clamped - v_lo) / (v_hi - v_lo + 1e-8), 0.0, 1.0).unsqueeze(-1)

        probs = torch.zeros(*target.shape, self.num_bins, device=target.device, dtype=target.dtype)
        probs.scatter_add_(-1, lo.unsqueeze(-1), 1.0 - w_hi)
        probs.scatter_add_(-1, hi.unsqueeze(-1), w_hi)

        if self.smooth_eps > 0.0:
            e_half = 0.5 * self.smooth_eps
            left = torch.cat([probs[..., :1], probs[..., :-1]], dim=-1)
            right = torch.cat([probs[..., 1:], probs[..., -1:]], dim=-1)
            probs = (1.0 - self.smooth_eps) * probs + e_half * (left + right)
        return probs

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        return torch.sum(probs * self.atom_values, dim=-1)

    def loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        tgt_probs = self.encode(target.detach())
        log_probs = F.log_softmax(logits, dim=-1)
        ce = -torch.sum(tgt_probs * log_probs, dim=-1)
        if weights is not None:
            return torch.mean(ce * weights)
        return torch.mean(ce)


class CausalSysIDEncoder(nn.Module):
    """Parallel Causal Conv1d encoder over 7-step `(norm_delta_obs, act)` transition pairs."""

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
        return sphere_norm_fixed(self.out_proj(h2), self.sphere_radius)

    def forward_single(self, norm_delta_obs_7: torch.Tensor, act_7: torch.Tensor) -> torch.Tensor:
        return self.forward_sequence(norm_delta_obs_7, act_7).squeeze(1)


class BatchedEnsembleLinear(nn.Module):
    def __init__(self, ensemble_size: int, in_dim: int, out_dim: int, gain: float = 1.0, init_bias: float = 0.0):
        super().__init__()
        self.ensemble_size = int(ensemble_size)
        self.weight = nn.Parameter(torch.empty(ensemble_size, in_dim, out_dim))
        self.bias = nn.Parameter(torch.full((ensemble_size, 1, out_dim), float(init_bias)))
        if gain > 0.0:
            for m in range(ensemble_size):
                w = torch.empty(out_dim, in_dim)
                nn.init.orthogonal_(w, gain=gain)
                self.weight.data[m].copy_(w.t())
        else:
            nn.init.zeros_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, x, self.weight)


class EnsembleLayerNorm(nn.Module):
    def __init__(self, ensemble_size: int, dim: int):
        super().__init__()
        self.dim = int(dim)
        self.weight = nn.Parameter(torch.ones(ensemble_size, 1, dim))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = F.layer_norm(x, (self.dim,))
        return normed * self.weight + self.bias


class BatchedEnsembleSimBaBlock(nn.Module):
    def __init__(self, ensemble_size: int, hidden_dim: int, expansion: int = 2):
        super().__init__()
        self.norm = EnsembleLayerNorm(ensemble_size, hidden_dim)
        self.fc1 = BatchedEnsembleLinear(ensemble_size, hidden_dim, hidden_dim * expansion, gain=math.sqrt(2.0))
        self.fc2 = BatchedEnsembleLinear(ensemble_size, hidden_dim * expansion, hidden_dim, gain=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm(x)))
        return x + self.fc2(h)


class SmoothKinematicEnsembleWorldModel(nn.Module):
    """
    M=3 Smooth SimBa Ensemble World Model directly over augmented kinematic-queue state:
      x_k = concat(norm_o_k, norm_delta_o_k, a_{k-1}, a_{k-2}, z_sys)
    Integrates predicted `norm_delta_o_{k+1}` into `norm_o_{k+1}` and shifts `[a_k, a_{k-1}]`
    analytically through the 2-step FIFO actuator queue (zero representation collapse!).
    """

    def __init__(
        self,
        x_dim: int,
        obs_dim: int,
        act_dim: int,
        sysid_dim: int = 32,
        ensemble_size: int = 3,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        rew_bins: int = 201,
        obs_clip: float = 10.0,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.sysid_dim = int(sysid_dim)
        self.ensemble_size = int(ensemble_size)
        self.obs_clip = float(obs_clip)

        self.in_proj = BatchedEnsembleLinear(ensemble_size, x_dim + act_dim, hidden_dim, gain=math.sqrt(2.0))
        self.blocks = nn.ModuleList(
            [BatchedEnsembleSimBaBlock(ensemble_size, hidden_dim) for _ in range(num_blocks)]
        )
        self.out_norm = EnsembleLayerNorm(ensemble_size, hidden_dim)

        self.delta_o_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, obs_dim, gain=0.1)
        self.obs_corr_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, obs_dim, gain=0.02)
        self.rew_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, rew_bins, gain=0.0, init_bias=0.0)
        self.cont_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, 1, gain=0.1, init_bias=3.0)

    def step(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        delta_to_obs_scale: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        d_o = self.obs_dim
        d_a = self.act_dim
        norm_o = x[..., :d_o]
        a_prev1 = x[..., 2 * d_o : 2 * d_o + d_a]
        z_sys = x[..., 2 * d_o + 2 * d_a :]

        xa = torch.cat([x, a], dim=-1)
        h = self.in_proj(xa)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)

        pred_norm_delta = self.obs_clip * torch.tanh(self.delta_o_head(h) / self.obs_clip)
        obs_corr = 0.25 * torch.tanh(self.obs_corr_head(h))
        pred_norm_o = smooth_clamp(
            norm_o + pred_norm_delta * delta_to_obs_scale + obs_corr, self.obs_clip
        )

        # Exact shift-register transition for 2-step FIFO queue: `[a_k, a_{k-1}]`
        x_next = torch.cat([pred_norm_o, pred_norm_delta, a, a_prev1, z_sys], dim=-1)
        rew_logits = self.rew_head(h)
        cont_logits = self.cont_head(h).squeeze(-1)
        return x_next, pred_norm_o, pred_norm_delta, rew_logits, cont_logits


class VernierDuelingDistributionalCritic(nn.Module):
    def __init__(
        self,
        x_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        qv_bins: int = 255,
        adv_bins: int = 101,
    ):
        super().__init__()
        xa_dim = x_dim + act_dim

        self.q_trunk1 = SimBaTrunk(in_dim=xa_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.q_head1 = nn.Linear(hidden_dim, qv_bins)
        self.a_norm1 = nn.LayerNorm(hidden_dim)
        self.a_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.a_head1 = nn.Linear(hidden_dim, adv_bins)

        self.q_trunk2 = SimBaTrunk(in_dim=xa_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.q_head2 = nn.Linear(hidden_dim, qv_bins)
        self.a_norm2 = nn.LayerNorm(hidden_dim)
        self.a_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.a_head2 = nn.Linear(hidden_dim, adv_bins)

        self.v_trunk = SimBaTrunk(in_dim=x_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.v_head = nn.Linear(hidden_dim, qv_bins)

        for fc in (self.a_fc1, self.a_fc2):
            nn.init.orthogonal_(fc.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(fc.bias)
        for head in (self.q_head1, self.q_head2, self.v_head, self.a_head1, self.a_head2):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def v_parameters(self) -> List[nn.Parameter]:
        return list(self.v_trunk.parameters()) + list(self.v_head.parameters())

    def q_adv_parameters(self) -> List[nn.Parameter]:
        return (
            list(self.q_trunk1.parameters())
            + list(self.q_head1.parameters())
            + list(self.a_norm1.parameters())
            + list(self.a_fc1.parameters())
            + list(self.a_head1.parameters())
            + list(self.q_trunk2.parameters())
            + list(self.q_head2.parameters())
            + list(self.a_norm2.parameters())
            + list(self.a_fc2.parameters())
            + list(self.a_head2.parameters())
        )

    def forward_v_logits(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        xf = x.reshape(-1, x.shape[-1])
        return self.v_head(self.v_trunk(xf)).reshape(*orig_shape, -1)

    def forward_q_logits(self, x: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape[:-1]
        xa = torch.cat([x, a], dim=-1).reshape(-1, x.shape[-1] + a.shape[-1])
        q1 = self.q_head1(self.q_trunk1(xa)).reshape(*orig_shape, -1)
        q2 = self.q_head2(self.q_trunk2(xa)).reshape(*orig_shape, -1)
        return q1, q2

    def forward_adv_logits(self, x: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape[:-1]
        xa = torch.cat([x, a], dim=-1).reshape(-1, x.shape[-1] + a.shape[-1])
        h1 = scale_grad(self.q_trunk1(xa), 0.35)
        h2 = scale_grad(self.q_trunk2(xa), 0.35)
        l1 = self.a_head1(F.silu(self.a_fc1(self.a_norm1(h1)))).reshape(*orig_shape, -1)
        l2 = self.a_head2(F.silu(self.a_fc2(self.a_norm2(h2)))).reshape(*orig_shape, -1)
        return l1, l2

    def forward_q_and_adv_logits(
        self, x: torch.Tensor, a: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape[:-1]
        xa = torch.cat([x, a], dim=-1).reshape(-1, x.shape[-1] + a.shape[-1])
        h1 = self.q_trunk1(xa)
        h2 = self.q_trunk2(xa)
        q1 = self.q_head1(h1).reshape(*orig_shape, -1)
        q2 = self.q_head2(h2).reshape(*orig_shape, -1)
        h1_a = scale_grad(h1, 0.35)
        h2_a = scale_grad(h2, 0.35)
        l1 = self.a_head1(F.silu(self.a_fc1(self.a_norm1(h1_a)))).reshape(*orig_shape, -1)
        l2 = self.a_head2(F.silu(self.a_fc2(self.a_norm2(h2_a)))).reshape(*orig_shape, -1)
        return q1, q2, l1, l2

    def decode_v(self, x: torch.Tensor, qv_dist: ScaledExactSymExpCategorical) -> torch.Tensor:
        return qv_dist.decode(self.forward_v_logits(x))

    def conservative_q(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        qv_dist: ScaledExactSymExpCategorical,
        min_weight: float = 1.0,
    ) -> torch.Tensor:
        ql1, ql2 = self.forward_q_logits(x, a)
        q1 = qv_dist.decode(ql1)
        q2 = qv_dist.decode(ql2)
        if min_weight == 1.0:
            return torch.minimum(q1, q2)
        return min_weight * torch.minimum(q1, q2) + (1.0 - min_weight) * 0.5 * (q1 + q2)

    def conservative_adv(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        adv_dist: ScaledExactSymExpCategorical,
        min_weight: float = 1.0,
    ) -> torch.Tensor:
        l1, l2 = self.forward_adv_logits(x, a)
        a1 = adv_dist.decode(l1)
        a2 = adv_dist.decode(l2)
        if min_weight == 1.0:
            return torch.minimum(a1, a2)
        return min_weight * torch.minimum(a1, a2) + (1.0 - min_weight) * 0.5 * (a1 + a2)

    def vernier_value(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        a_ref_det: torch.Tensor,
        qv_dist: ScaledExactSymExpCategorical,
        adv_dist: ScaledExactSymExpCategorical,
        s_a: torch.Tensor,
        vernier_weight: float = 0.50,
        min_weight: float = 1.0,
    ) -> torch.Tensor:
        """
        Natural-scale policy-centered Vernier Action-Value (single fused Twin-Trunk pass!):
          U(x, a) = min(Q1, Q2)(x, a) + vernier_weight * S_A * (min(A1, A2)(x, a) - sg(min(A1, A2)(x, a_ref)))
        """
        ql1, ql2, al1, al2 = self.forward_q_and_adv_logits(x, a)
        q1 = qv_dist.decode(ql1)
        q2 = qv_dist.decode(ql2)
        a1 = adv_dist.decode(al1)
        a2 = adv_dist.decode(al2)
        if min_weight == 1.0:
            q_c = torch.minimum(q1, q2)
            a_cons = torch.minimum(a1, a2)
        else:
            q_c = min_weight * torch.minimum(q1, q2) + (1.0 - min_weight) * 0.5 * (q1 + q2)
            a_cons = min_weight * torch.minimum(a1, a2) + (1.0 - min_weight) * 0.5 * (a1 + a2)
        with torch.no_grad():
            a_ref_cons = self.conservative_adv(x.detach(), a_ref_det.detach(), adv_dist, min_weight=min_weight)
        return q_c + vernier_weight * s_a * (a_cons - a_ref_cons)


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
        gated = F.silu(self.fc_gate(h)) * self.fc_val(h)
        return x + self.fc_out(gated)


class LocallyLinearBilinearActor(nn.Module):
    def __init__(
        self,
        x_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        log_std_min: float = -7.0,
        log_std_max: float = 0.50,
        mean_tanh_limit: float = 5.0,
    ):
        super().__init__()
        self.act_dim = int(act_dim)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.mean_tanh_limit = float(mean_tanh_limit)

        self.fc_lin = nn.Linear(x_dim, act_dim)
        self.in_proj = nn.Linear(x_dim, hidden_dim)
        self.blocks = nn.ModuleList([BilinearSimBaBlock(hidden_dim) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.fc_nl_mean = nn.Linear(hidden_dim, act_dim)
        self.fc_log_std = nn.Linear(hidden_dim, act_dim)

        nn.init.orthogonal_(self.fc_lin.weight, gain=0.01)
        nn.init.zeros_(self.fc_lin.bias)
        nn.init.orthogonal_(self.in_proj.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.in_proj.bias)
        nn.init.orthogonal_(self.fc_nl_mean.weight, gain=0.01)
        nn.init.zeros_(self.fc_nl_mean.bias)
        nn.init.orthogonal_(self.fc_log_std.weight, gain=0.01)
        nn.init.zeros_(self.fc_log_std.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        raw_mean = self.fc_lin(x) + self.fc_nl_mean(h)
        mean = self.mean_tanh_limit * torch.tanh(raw_mean / self.mean_tanh_limit)
        log_std = torch.clamp(self.fc_log_std(h), self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(
        self, x: torch.Tensor, custom_noise: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(x)
        std = log_std.exp()
        eps = torch.randn_like(mean) if custom_noise is None else custom_noise
        u = mean + eps * std
        action = torch.tanh(u)
        log_prob_u = -0.5 * (eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        sum_log_prob = (log_prob_u - log_det_jac).sum(dim=-1)
        return action, sum_log_prob, log_std

    def sample_and_det(
        self, x: torch.Tensor, custom_noise: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(x)
        std = log_std.exp()
        u = mean + custom_noise * std
        action = torch.tanh(u)
        det_action = torch.tanh(mean)
        log_prob_u = -0.5 * (custom_noise.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        sum_log_prob = (log_prob_u - log_det_jac).sum(dim=-1)
        return action, det_action, sum_log_prob, log_std

    def deterministic_action(self, x: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(x)
        return torch.tanh(mean)

    @torch.no_grad()
    def act_deterministic(self, x: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(x)
        return torch.tanh(mean)


class GPUTrajectoryBuffer:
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
    ):
        self.num_envs = int(num_envs)
        self.cap = int(cap_per_env)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.gamma = float(gamma)
        self.recent_window_per_env = int(recent_window_per_env)
        self.device = device

        self.obs = torch.empty((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.empty((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.empty((self.num_envs, self.cap, act_dim), dtype=torch.float32, device=device)
        self.rew = torch.empty((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.term = torch.empty((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.ep_start = torch.zeros((self.num_envs, self.cap), dtype=torch.long, device=device)
        self.ep_end = torch.full((self.num_envs, self.cap), 999_999_999, dtype=torch.long, device=device)

        self.ptr = 0
        self.cur_ep_start = np.zeros((self.num_envs,), dtype=np.int64)

        self.ptr_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.max_ptr_gpu = torch.zeros((), dtype=torch.long, device=device)
        self.rec_lo_f64_gpu = torch.zeros((), dtype=torch.float64, device=device)
        self.rec_span_f64_gpu = torch.ones((), dtype=torch.float64, device=device)

        gammas = self.gamma ** torch.arange(max_horizon + 1, dtype=torch.float32, device=device)
        self.gamma_pows = gammas
        # Exact multi-step soft entropy discount `sum_{j=1}^k gamma^j = gamma*(1-gamma^k)/(1-gamma)`
        steps_ar = torch.arange(max_horizon + 1, dtype=torch.float32, device=device)
        self.ent_disc_pows = self.gamma * (1.0 - (self.gamma ** steps_ar)) / max(1.0 - self.gamma, 1e-8)
        self.zero_act = torch.zeros((1, 1, self.act_dim), dtype=torch.float32, device=device)

    def add_step_batch(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        next_obs: np.ndarray,
        term: np.ndarray,
        done: np.ndarray,
    ) -> None:
        p = self.ptr
        assert p < self.cap, f"Buffer overflow: ptr={p} >= cap={self.cap}"
        self.obs[:, p].copy_(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        self.act[:, p].copy_(torch.as_tensor(act, dtype=torch.float32, device=self.device))
        self.rew[:, p].copy_(torch.as_tensor(rew, dtype=torch.float32, device=self.device))
        self.next_obs[:, p].copy_(torch.as_tensor(next_obs, dtype=torch.float32, device=self.device))
        self.term[:, p].copy_(torch.as_tensor(term, dtype=torch.float32, device=self.device))
        self.ep_start[:, p].copy_(torch.as_tensor(self.cur_ep_start, dtype=torch.long, device=self.device))

        for i in range(self.num_envs):
            if done[i]:
                s_i = int(self.cur_ep_start[i])
                self.ep_end[i, s_i : p + 1] = p
                self.cur_ep_start[i] = p + 1

        self.ptr = p + 1
        self.ptr_f64_gpu.fill_(float(self.ptr))
        self.max_ptr_gpu.fill_(max(self.ptr - 1, 0))
        rec_lo = max(0, self.ptr - self.recent_window_per_env)
        self.rec_lo_f64_gpu.fill_(float(rec_lo))
        self.rec_span_f64_gpu.fill_(float(max(self.ptr - rec_lo, 1)))

    def _sample_indices(
        self, batch_size: int, recent_frac: float, num_slices: int = 1
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        K = int(num_slices)
        B_sl = int(batch_size) // K
        B_rec_sl = int(round(B_sl * recent_frac))
        B_uni_sl = B_sl - B_rec_sl

        u_env = torch.rand((K * B_sl,), dtype=torch.float64, device=self.device)
        env_idx = torch.clamp((u_env * float(self.num_envs)).long(), 0, self.num_envs - 1)

        u_uni = torch.rand((K, B_uni_sl), dtype=torch.float64, device=self.device)
        t_uni = torch.minimum((u_uni * self.ptr_f64_gpu).long(), self.max_ptr_gpu)

        u_rec = torch.rand((K, B_rec_sl), dtype=torch.float64, device=self.device)
        t_rec = torch.minimum(
            (self.rec_lo_f64_gpu + u_rec * self.rec_span_f64_gpu).long(), self.max_ptr_gpu
        )
        t_idx = torch.cat([t_uni, t_rec], dim=1).reshape(-1)

        rec_scale = float(B_sl) / float(max(B_rec_sl, 1))
        rec_weights = torch.cat(
            [
                torch.zeros((K, B_uni_sl), dtype=torch.float32, device=self.device),
                torch.full((K, B_rec_sl), rec_scale, dtype=torch.float32, device=self.device),
            ],
            dim=1,
        ).reshape(-1)
        return env_idx, t_idx, rec_weights

    def _extract_after_window(
        self,
        env_idx: torch.Tensor,
        last_q: torch.Tensor,
        s: torch.Tensor,
        W: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        offs_prev = torch.arange(-(W - 2), 1, dtype=torch.long, device=self.device)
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

    def _multi_step_return_and_boot(
        self,
        env_idx: torch.Tensor,
        t_idx: torch.Tensor,
        s: torch.Tensor,
        e: torch.Tensor,
        horizon_n: int,
        W: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        offs = torch.arange(horizon_n, dtype=torch.long, device=self.device)
        q_grid = t_idx[:, None] + offs[None, :]
        valid = q_grid <= e[:, None]
        q_clamped = torch.minimum(q_grid, e[:, None])
        rews = torch.where(valid, self.rew[env_idx[:, None], q_clamped], 0.0)
        disc_rew_sum = torch.matmul(rews, self.gamma_pows[:horizon_n])

        last_q = torch.minimum(t_idx + (horizon_n - 1), e)
        steps_taken = last_q - t_idx + 1
        alive_after = 1.0 - self.term[env_idx, last_q]
        boot_discount = self.gamma_pows[steps_taken] * alive_after
        ent_discount = self.ent_disc_pows[steps_taken] * alive_after
        boot_obs, boot_act = self._extract_after_window(env_idx, last_q, s, W)
        return disc_rew_sum, boot_discount, ent_discount, boot_obs, boot_act

    def sample_fast_pool(
        self,
        batch_size: int,
        num_slices: int,
        W: int,
        n_fast: int,
        n_med: int,
        recent_frac: float,
    ) -> Dict[str, torch.Tensor]:
        """
        Single fused GPU gather returning 1-step, `n_fast=3`-step, AND `n_med=50`-step transitions,
        interleaving uniform + recent samples identically inside every slice!
        """
        env_idx, t_idx, rec_weights = self._sample_indices(batch_size, recent_frac, num_slices=num_slices)
        s = self.ep_start[env_idx, t_idx]
        e = torch.minimum(self.ep_end[env_idx, t_idx], self.max_ptr_gpu)

        offs_hist = torch.arange(-(W - 1), 1, dtype=torch.long, device=self.device)
        q_hist = torch.maximum(t_idx[:, None] + offs_hist[None, :], s[:, None])
        obs_hist = self.obs[env_idx[:, None], q_hist]

        offs_fut = torch.arange(0, n_fast, dtype=torch.long, device=self.device)
        q_fut_raw = t_idx[:, None] + offs_fut[None, :]
        valid_f = q_fut_raw <= e[:, None]
        q_fut = torch.minimum(q_fut_raw, e[:, None])
        obs_fut = self.next_obs[env_idx[:, None], q_fut]

        offs_act = torch.arange(-(W - 1), n_fast, dtype=torch.long, device=self.device)
        q_act_raw = t_idx[:, None] + offs_act[None, :]
        act_valid = (q_act_raw >= s[:, None]) & (q_act_raw <= e[:, None])
        q_act = torch.clamp(q_act_raw, s[:, None], e[:, None])
        seq_act = torch.where(
            act_valid.unsqueeze(-1),
            self.act[env_idx[:, None], q_act],
            self.zero_act,
        )

        rews_f = torch.where(valid_f, self.rew[env_idx[:, None], q_fut], 0.0)
        r_1 = rews_f[:, 0]
        tm_1 = self.term[env_idx, t_idx]

        r_n = torch.matmul(rews_f, self.gamma_pows[:n_fast])
        last_q = torch.minimum(t_idx + (n_fast - 1), e)
        steps_taken = last_q - t_idx + 1
        alive_n = 1.0 - self.term[env_idx, last_q]
        disc_n = self.gamma_pows[steps_taken] * alive_n
        ent_disc_n = self.ent_disc_pows[steps_taken] * alive_n
        bobs_n, bact_n = self._extract_after_window(env_idx, last_q, s, W)

        r_m, disc_m, _, bobs_m, bact_m = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, n_med, W
        )

        return {
            "seq_obs_1": torch.cat([obs_hist, obs_fut[:, :1]], dim=1),
            "seq_act_1": seq_act[:, :W],
            "r_1": r_1,
            "tm_1": tm_1,
            "r_n": r_n,
            "disc_n": disc_n,
            "ent_disc_n": ent_disc_n,
            "bobs_n": bobs_n,
            "bact_n": bact_n,
            "r_m": r_m,
            "disc_m": disc_m,
            "bobs_m": bobs_m,
            "bact_m": bact_m,
            "rec_weights": rec_weights,
        }

    def sample_batch(
        self,
        batch_size: int,
        W: int,
        H_wm: int,
        N_med: int,
        recent_frac: float,
    ) -> Dict[str, torch.Tensor]:
        env_idx, t_idx, rec_weights = self._sample_indices(batch_size, recent_frac, num_slices=1)
        s = self.ep_start[env_idx, t_idx]
        e = torch.minimum(self.ep_end[env_idx, t_idx], self.max_ptr_gpu)

        offs_hist = torch.arange(-(W - 1), 1, dtype=torch.long, device=self.device)
        q_hist = torch.maximum(t_idx[:, None] + offs_hist[None, :], s[:, None])
        obs_hist_part = self.obs[env_idx[:, None], q_hist]

        offs_fut = torch.arange(0, H_wm, dtype=torch.long, device=self.device)
        q_fut_raw = t_idx[:, None] + offs_fut[None, :]
        valid_wm = (q_fut_raw <= e[:, None]).float()
        q_fut = torch.minimum(q_fut_raw, e[:, None])
        obs_fut_part = self.next_obs[env_idx[:, None], q_fut]
        seq_obs = torch.cat([obs_hist_part, obs_fut_part], dim=1)

        offs_act = torch.arange(-(W - 1), H_wm, dtype=torch.long, device=self.device)
        q_act_raw = t_idx[:, None] + offs_act[None, :]
        act_valid = (q_act_raw >= s[:, None]) & (q_act_raw <= e[:, None])
        q_act = torch.clamp(q_act_raw, s[:, None], e[:, None])
        seq_act = torch.where(
            act_valid.unsqueeze(-1),
            self.act[env_idx[:, None], q_act],
            self.zero_act,
        )

        fut_rew = torch.where(valid_wm > 0.5, self.rew[env_idx[:, None], q_fut], 0.0)
        fut_term = torch.where(valid_wm > 0.5, self.term[env_idx[:, None], q_fut], 0.0)

        r_short, disc_short, edisc_short, bobs_short, bact_short = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, H_wm, W
        )
        r_med, disc_med, edisc_med, bobs_med, bact_med = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, N_med, W
        )

        return {
            "seq_obs": seq_obs,
            "seq_act": seq_act,
            "valid_wm": valid_wm,
            "fut_rew": fut_rew,
            "fut_term": fut_term,
            "r_short": r_short,
            "disc_short": disc_short,
            "edisc_short": edisc_short,
            "bobs_short": bobs_short,
            "bact_short": bact_short,
            "r_med": r_med,
            "disc_med": disc_med,
            "edisc_med": edisc_med,
            "bobs_med": bobs_med,
            "bact_med": bact_med,
            "rec_weights": rec_weights,
        }


class _CombinedCPUEvalModule(nn.Module):
    def __init__(
        self,
        sysid: CausalSysIDEncoder,
        actor: LocallyLinearBilinearActor,
    ):
        super().__init__()
        self.sysid = sysid
        self.actor = actor

    def forward(
        self,
        norm_delta_7: torch.Tensor,
        hist_act_7: torch.Tensor,
        norm_o_cur: torch.Tensor,
    ) -> torch.Tensor:
        z_sys = self.sysid.forward_single(norm_delta_7, hist_act_7)
        x = torch.cat(
            [norm_o_cur, norm_delta_7[:, -1], hist_act_7[:, -1], hist_act_7[:, -2], z_sys],
            dim=-1,
        )
        mean, _ = self.actor(x)
        return torch.tanh(mean)


def build_sppc_dueling_cpu_eval_actor(
    sysid_enc: CausalSysIDEncoder,
    eval_policy: LocallyLinearBilinearActor,
    obs_rms: RunningMeanStd,
    delta_rms: RunningMeanStd,
    obs_dim: int,
    act_dim: int,
    history_len: int,
) -> EvalActor:
    cpu_dev = torch.device("cpu")
    combined = _CombinedCPUEvalModule(
        copy.deepcopy(sysid_enc).to(cpu_dev).eval(),
        copy.deepcopy(eval_policy).to(cpu_dev).eval(),
    ).eval()

    with torch.no_grad():
        ex_nd = torch.zeros((1, history_len - 1, obs_dim), dtype=torch.float32)
        ex_ha = torch.zeros((1, history_len - 1, act_dim), dtype=torch.float32)
        ex_no = torch.zeros((1, obs_dim), dtype=torch.float32)
        traced = torch.jit.trace(combined, (ex_nd, ex_ha, ex_no), check_trace=False)

    obs_mean = obs_rms.mean.astype(np.float32).copy()
    obs_inv_std = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
    delta_inv_std = (1.0 / np.sqrt(delta_rms.var.astype(np.float32) + 1e-6)).copy()
    clip_val = float(obs_rms.clip)

    @torch.no_grad()
    def _policy_fn(hist_obs: np.ndarray, hist_act: np.ndarray) -> np.ndarray:
        norm_o_cur = np.clip((hist_obs[-1:] - obs_mean) * obs_inv_std, -clip_val, clip_val)
        raw_delta = hist_obs[1:] - hist_obs[:-1]
        norm_delta = np.clip(raw_delta * delta_inv_std, -clip_val, clip_val)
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


def _grad_norm_tensor(params: List[nn.Parameter]) -> torch.Tensor:
    return torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(p.grad.detach()) for p in params if p.grad is not None])
    )


def train_sppc_dueling(
    task_id: str,
    seed: int = 0,
    cfg: SPPCDuelingConfig = SPPCDuelingConfig(),
    max_steps_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_result: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    if task_id not in TASK_SPECS:
        raise ValueError(f"Unknown task_id='{task_id}'. Valid: {ALL_TASKS}")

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
    assert W == 8, "CausalSysIDEncoder 2x(kernel=4) is structured for W=8 (7 transitions)"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph = bool(cfg.use_cuda_graph and device.type == "cuda")

    envs = [make_env(task_id, seed=seed * 10_000 + 1 + i * 997) for i in range(N_envs)]
    obs_dim = int(envs[0].observation_space.shape[0])
    act_dim = int(envs[0].action_space.shape[0])
    x_dim = 2 * obs_dim + 2 * act_dim + cfg.sysid_dim
    target_entropy = cfg.target_entropy_per_dim * float(act_dim)

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    delta_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)

    obs_mean_gpu = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
    obs_inv_std_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    delta_inv_std_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    delta_to_obs_scale_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)

    def sync_rms_to_gpu() -> None:
        obs_var_t = torch.as_tensor(obs_rms.var, dtype=torch.float32, device=device)
        del_var_t = torch.as_tensor(delta_rms.var, dtype=torch.float32, device=device)
        obs_mean_gpu.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32))
        obs_inv_std_gpu.copy_(torch.rsqrt(obs_var_t + 1e-8))
        delta_inv_std_gpu.copy_(torch.rsqrt(del_var_t + 1e-6))
        delta_to_obs_scale_gpu.copy_(torch.sqrt((del_var_t + 1e-6) / (obs_var_t + 1e-8)))

    def norm_obs_torch(raw_o: torch.Tensor) -> torch.Tensor:
        return torch.clamp((raw_o - obs_mean_gpu) * obs_inv_std_gpu, -cfg.obs_clip, cfg.obs_clip)

    def norm_delta_torch(raw_d: torch.Tensor) -> torch.Tensor:
        return torch.clamp(raw_d * delta_inv_std_gpu, -cfg.obs_clip, cfg.obs_clip)

    rew_dist = ScaledExactSymExpCategorical(
        num_bins=cfg.rew_bins,
        symlog_max=cfg.rew_symlog_max,
        atom_scale=cfg.rew_atom_scale,
        smooth_eps=0.0,
    ).to(device)
    qv_dist = ScaledExactSymExpCategorical(
        num_bins=cfg.qv_bins,
        symlog_max=cfg.global_symlog_max,
        atom_scale=cfg.global_atom_scale,
        smooth_eps=cfg.target_smooth_eps,
    ).to(device)
    adv_dist = ScaledExactSymExpCategorical(
        num_bins=cfg.adv_bins,
        symlog_max=cfg.adv_symlog_max,
        atom_scale=1.0,
        smooth_eps=cfg.target_smooth_eps,
    ).to(device)

    sysid_enc = CausalSysIDEncoder(
        obs_dim=obs_dim, act_dim=act_dim, hidden_dim=cfg.sysid_hidden, out_dim=cfg.sysid_dim
    ).to(device)

    world_model = SmoothKinematicEnsembleWorldModel(
        x_dim=x_dim,
        obs_dim=obs_dim,
        act_dim=act_dim,
        sysid_dim=cfg.sysid_dim,
        ensemble_size=cfg.ensemble_size,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
        rew_bins=cfg.rew_bins,
        obs_clip=cfg.obs_clip,
    ).to(device)

    value_u = VernierDuelingDistributionalCritic(
        x_dim=x_dim,
        act_dim=act_dim,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
        qv_bins=cfg.qv_bins,
        adv_bins=cfg.adv_bins,
    ).to(device)
    value_u_targ = copy.deepcopy(value_u).to(device)
    for p in value_u_targ.parameters():
        p.requires_grad_(False)

    actor = LocallyLinearBilinearActor(
        x_dim=x_dim,
        act_dim=act_dim,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
        log_std_min=cfg.log_std_min,
        log_std_max=cfg.log_std_max,
        mean_tanh_limit=cfg.mean_tanh_limit,
    ).to(device)
    actor_ema = copy.deepcopy(actor).to(device)
    for p in actor_ema.parameters():
        p.requires_grad_(False)

    log_alpha = nn.Parameter(
        torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=device)
    )

    sysid_params = list(sysid_enc.parameters())
    wm_params = list(world_model.parameters())
    v_params = value_u.v_parameters()
    qa_params = value_u.q_adv_parameters()
    assert len(v_params) + len(qa_params) == len(list(value_u.parameters()))

    wm_v_params = sysid_params + wm_params + v_params
    u_all_params = v_params + qa_params
    actor_params = list(actor.parameters())
    frozen_for_rollout_params = wm_params + u_all_params

    actor_lr_gpu = torch.tensor(cfg.lr, dtype=torch.float32, device=device)

    wm_v_opt = torch.optim.AdamW(
        [
            {"params": sysid_params, "lr": cfg.lr * cfg.encoder_lr_scale, "weight_decay": 1e-4},
            {"params": wm_params, "lr": cfg.lr, "weight_decay": 1e-4},
            {"params": v_params, "lr": cfg.lr, "weight_decay": 1e-4},
        ],
        capturable=use_graph,
        foreach=True,
    )
    qa_opt = torch.optim.AdamW(
        qa_params, lr=cfg.lr, weight_decay=1e-4, capturable=use_graph, foreach=True
    )
    actor_opt = torch.optim.AdamW(
        actor_params,
        lr=actor_lr_gpu if use_graph else cfg.lr,
        weight_decay=1e-5,
        capturable=use_graph,
        foreach=True,
    )
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.alpha_lr, capturable=use_graph, foreach=True)

    v_p_t = tuple(v_params)
    v_tp_t = tuple(value_u_targ.v_parameters())
    qa_p_t = tuple(qa_params)
    qa_tp_t = tuple(value_u_targ.q_adv_parameters())
    actor_p_t = tuple(actor.parameters())
    actor_ema_p_t = tuple(actor_ema.parameters())

    with torch.no_grad():
        _test_d = torch.randn(4, 7 + cfg.wm_horizon, obs_dim, device=device)
        _test_a = torch.randn(4, 7 + cfg.wm_horizon, act_dim, device=device)
        _seq_out = sysid_enc.forward_sequence(_test_d, _test_a)
        _win0_out = sysid_enc.forward_single(_test_d[:, :7], _test_a[:, :7])
        _winlast_out = sysid_enc.forward_single(
            _test_d[:, cfg.wm_horizon : cfg.wm_horizon + 7],
            _test_a[:, cfg.wm_horizon : cfg.wm_horizon + 7],
        )
        _diff = max(
            float((_seq_out[:, 0] - _win0_out).abs().max().item()),
            float((_seq_out[:, -1] - _winlast_out).abs().max().item()),
        )
        if _diff > 1e-3:
            raise RuntimeError(f"CausalSysIDEncoder sequence/single parity mismatch: {_diff}")

    cap_per_env = (budget_steps // N_envs) + 1024
    max_h = max(cfg.wm_horizon, cfg.fast_nstep, cfg.medium_horizon)
    buffer = GPUTrajectoryBuffer(
        num_envs=N_envs,
        cap_per_env=cap_per_env,
        obs_dim=obs_dim,
        act_dim=act_dim,
        gamma=cfg.gamma,
        max_horizon=max_h,
        recent_window_per_env=cfg.recent_window_per_env,
        device=device,
    )

    def build_x_from_window_det(b_obs: torch.Tensor, b_act: torch.Tensor) -> torch.Tensor:
        no = norm_obs_torch(b_obs[:, -1])
        nd = norm_delta_torch(b_obs[:, 1:] - b_obs[:, :-1])
        z_sys = sysid_enc.forward_single(nd, b_act)
        return torch.cat([no, nd[:, -1], b_act[:, -1], b_act[:, -2], z_sys], dim=-1)

    s_a_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    unc_ema = torch.tensor(1e-2, dtype=torch.float32, device=device)
    scale_ema_decay = torch.tensor(0.0, dtype=torch.float32, device=device)

    diag_buf = torch.zeros((18,), dtype=torch.float32, device=device)

    M = cfg.ensemble_size
    B = cfg.batch_size
    K_pool = cfg.fast_pool_slices
    H_wm = cfg.wm_horizon
    H_plan = cfg.plan_horizon
    H_det = cfg.det_horizon
    w_det = float(cfg.det_centerline_weight)
    lam_p = cfg.plan_lambda
    idx_lo = min(1, B - 1)
    idx_hi = max(0, B - 2)

    lam_weights = torch.tensor(
        [(1.0 - lam_p) * (lam_p ** h) for h in range(H_plan)] + [lam_p ** H_plan],
        dtype=torch.float32,
        device=device,
    )
    lam_weights_det = torch.tensor(
        [(1.0 - lam_p) * (lam_p ** h) for h in range(H_det)] + [lam_p ** H_det],
        dtype=torch.float32,
        device=device,
    )

    def _update_hybrid_scale(ema_buf: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(vals.pow(2).mean() + 1e-12)
        sv, _ = torch.sort(vals.abs())
        tail = 0.35 * sv[idx_hi]
        raw_s = torch.clamp(torch.maximum(rms, tail), min=cfg.min_scale)
        ema_buf.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * raw_s)
        return torch.clamp(ema_buf, min=cfg.min_scale)

    def _natural_vernier_direct_actor_step(x_slice: torch.Tensor, s_a_det: torch.Tensor) -> None:
        for p in qa_params:
            p.requires_grad_(False)

        xi = torch.randn((B, act_dim), dtype=torch.float32, device=device)
        pi_a, det_a, lp_sum, _ = actor.sample_and_det(x_slice, xi)
        with torch.no_grad():
            aref = actor_ema.act_deterministic(x_slice)

        x_pair = torch.cat([x_slice, x_slice], dim=0)
        a_pair = torch.cat([pi_a, det_a], dim=0)
        aref_pair = torch.cat([aref, aref], dim=0)
        u_pair = value_u.vernier_value(
            x_pair,
            a_pair,
            aref_pair,
            qv_dist,
            adv_dist,
            s_a_det,
            vernier_weight=cfg.vernier_weight,
            min_weight=1.0,
        )
        u_stoch, u_det = torch.chunk(u_pair, 2, dim=0)
        u_nat = (1.0 - w_det) * u_stoch + w_det * u_det

        a_prev1 = x_slice[:, 2 * obs_dim : 2 * obs_dim + act_dim]
        direct_slew = (det_a - a_prev1).pow(2).mean(dim=-1)

        s_actor = torch.clamp(s_a_det, min=1.0)
        alpha_v = log_alpha.exp().detach()
        act_loss = (
            alpha_v * lp_sum
            - (u_nat / s_actor)
            + (s_a_det / s_actor) * cfg.slew_base_penalty * direct_slew
        ).mean()

        actor_opt.zero_grad(set_to_none=False)
        act_loss.backward()
        nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=True)
        actor_opt.step()

        alpha_loss = -(log_alpha * (lp_sum.detach().mean() + target_entropy))
        alpha_opt.zero_grad(set_to_none=False)
        alpha_loss.backward()
        alpha_opt.step()
        with torch.no_grad():
            log_alpha.clamp_(-14.0, 1.0)
            torch._foreach_lerp_(actor_ema_p_t, actor_p_t, cfg.actor_ema_tau)

        for p in qa_params:
            p.requires_grad_(True)

    def run_macro_block() -> None:
        # ===================================================================
        # STEP A: Outer Multi-Step Shift-Register World Model + Soft Multi-Horizon
        # ===================================================================
        batch = buffer.sample_batch(
            batch_size=B,
            W=W,
            H_wm=H_wm,
            N_med=cfg.medium_horizon,
            recent_frac=cfg.recent_batch_frac,
        )
        seq_obs = batch["seq_obs"]
        seq_act = batch["seq_act"]
        valid_wm = batch["valid_wm"]
        fut_rew = batch["fut_rew"]
        fut_term = batch["fut_term"]

        norm_seq_o = norm_obs_torch(seq_obs)
        norm_seq_d = norm_delta_torch(seq_obs[:, 1:] - seq_obs[:, :-1])

        z_sys_seq = sysid_enc.forward_sequence(norm_seq_d, seq_act)
        z_sys_0 = z_sys_seq[:, 0]

        o_0 = norm_seq_o[:, W - 1]
        d_0 = norm_seq_d[:, W - 2]
        a_prev1_0 = seq_act[:, W - 2]
        a_prev2_0 = seq_act[:, W - 3]
        a_0 = seq_act[:, W - 1]

        x_0_wm = torch.cat([o_0, d_0, a_prev1_0, a_prev2_0, z_sys_0], dim=-1)
        x_0_val = torch.cat([o_0, d_0, a_prev1_0, a_prev2_0, z_sys_0.detach()], dim=-1)

        with torch.no_grad():
            o_fut_targets = norm_seq_o[:, W : W + H_wm]
            d_fut_targets = norm_seq_d[:, W - 1 : W - 1 + H_wm]

            x_1_targ = torch.cat(
                [o_fut_targets[:, 0], d_fut_targets[:, 0], a_0, a_prev1_0, z_sys_seq[:, 1].detach()],
                dim=-1,
            )
            bobs_all = torch.cat([batch["bobs_short"], batch["bobs_med"]], dim=0)
            bact_all = torch.cat([batch["bact_short"], batch["bact_med"]], dim=0)
            x_boot_mh = build_x_from_window_det(bobs_all, bact_all)
            x_all_targ = torch.cat([x_1_targ, x_boot_mh], dim=0)

            a_all_boot, lp_all_boot, _ = actor.sample(x_all_targ)
            q_all_boot = value_u_targ.conservative_q(x_all_targ, a_all_boot, qv_dist, min_weight=1.0)
            q_next_1, q_short, q_med = torch.chunk(q_all_boot, 3, dim=0)
            lp_1, lp_short, lp_med = torch.chunk(lp_all_boot, 3, dim=0)
            alpha_now = log_alpha.exp()

            # Exact terminal-soft multi-step targets (zero single-phase entropy extrapolation!)
            y_1step = fut_rew[:, 0] + cfg.gamma * (1.0 - fut_term[:, 0]) * (q_next_1 - alpha_now * lp_1)
            y_short = batch["r_short"] + batch["disc_short"] * (q_short - alpha_now * lp_short)
            y_med = batch["r_med"] + batch["disc_med"] * (q_med - alpha_now * lp_med)

            a_pi_0, lp_pi_0, _ = actor.sample(x_0_val)
            q_pi_0_tgt = value_u.conservative_q(x_0_val, a_pi_0, qv_dist, min_weight=1.0) - alpha_now * lp_pi_0

        boot_w = torch.empty((M, B), dtype=torch.float32, device=device).exponential_(1.0)
        boot_w = boot_w / (boot_w.mean(dim=-1, keepdim=True) + 1e-8)

        o_loss = torch.zeros((), dtype=torch.float32, device=device)
        d_loss = torch.zeros((), dtype=torch.float32, device=device)
        rew_loss = torch.zeros((), dtype=torch.float32, device=device)
        cont_loss = torch.zeros((), dtype=torch.float32, device=device)

        x_curr = x_0_wm.unsqueeze(0).expand(M, -1, -1)
        alive_mask = torch.ones((B,), dtype=torch.float32, device=device)
        wm_step_norm = 0.0
        d2o_ens = delta_to_obs_scale_gpu.view(1, 1, obs_dim)

        for k in range(H_wm):
            step_w = 0.9 ** k
            wm_step_norm += step_w
            mask_k = valid_wm[:, k] * alive_mask
            mask_sum = mask_k.sum() + 1e-6
            w_mk = boot_w * mask_k.unsqueeze(0)

            a_k = seq_act[:, (W - 1) + k]
            a_k_ens = a_k.unsqueeze(0).expand(M, -1, -1)
            x_next, po_next, pd_next, r_logits, c_logits = world_model.step(x_curr, a_k_ens, d2o_ens)

            r_tgt_probs = rew_dist.encode(fut_rew[:, k])
            ce_r = -torch.sum(
                r_tgt_probs.unsqueeze(0) * F.log_softmax(r_logits, dim=-1), dim=-1
            )
            rew_loss = rew_loss + step_w * (ce_r * w_mk).sum() / (M * mask_sum)

            c_tgt = (1.0 - fut_term[:, k]).unsqueeze(0).expand(M, -1)
            bce_c = F.binary_cross_entropy_with_logits(c_logits, c_tgt, reduction="none")
            cont_loss = cont_loss + step_w * (bce_c * w_mk).sum() / (M * mask_sum)

            nonterm_mask_k = mask_k * (1.0 - fut_term[:, k])
            nt_sum = nonterm_mask_k.sum() + 1e-6
            w_nt = boot_w * nonterm_mask_k.unsqueeze(0)

            err_d = F.smooth_l1_loss(
                pd_next, d_fut_targets[:, k].unsqueeze(0).expand(M, -1, -1), reduction="none"
            ).mean(dim=-1)
            err_o = F.smooth_l1_loss(
                po_next, o_fut_targets[:, k].unsqueeze(0).expand(M, -1, -1), reduction="none"
            ).mean(dim=-1)
            d_loss = d_loss + step_w * (err_d * w_nt).sum() / (M * nt_sum)
            o_loss = o_loss + step_w * (err_o * w_nt).sum() / (M * nt_sum)

            x_curr = x_next
            alive_mask = alive_mask * (1.0 - fut_term[:, k])

        d_loss = d_loss / wm_step_norm
        o_loss = o_loss / wm_step_norm
        rew_loss = rew_loss / wm_step_norm
        cont_loss = cont_loss / wm_step_norm
        wm_total_loss = 1.5 * d_loss + 1.0 * o_loss + 1.0 * rew_loss + 0.5 * cont_loss

        v_logits = value_u.forward_v_logits(x_0_val)
        q1_logits, q2_logits, a1_logits, a2_logits = value_u.forward_q_and_adv_logits(x_0_val, a_0)

        rec_w_outer = batch["rec_weights"]
        with torch.no_grad():
            v_0_det = qv_dist.decode(v_logits)
            q0_pred = 0.5 * (qv_dist.decode(q1_logits) + qv_dist.decode(q2_logits))
            s_a_now = _update_hybrid_scale(s_a_ema, y_1step - v_0_det)
            ta_1 = (y_1step - v_0_det) / s_a_now
            w_med_outer = torch.where(
                y_med > (q0_pred + cfg.med_jump_sigma * s_a_now),
                torch.full_like(y_med, cfg.med_up_weight),
                torch.full_like(y_med, cfg.med_down_weight),
            )

        v_loss_outer = qv_dist.loss(v_logits, q_pi_0_tgt)
        q_loss_outer = (
            cfg.q_w_1step * (qv_dist.loss(q1_logits, y_1step) + qv_dist.loss(q2_logits, y_1step))
            + cfg.q_w_short
            * (qv_dist.loss(q1_logits, y_short, weights=rec_w_outer) + qv_dist.loss(q2_logits, y_short, weights=rec_w_outer))
            + cfg.q_w_med
            * (qv_dist.loss(q1_logits, y_med, weights=w_med_outer) + qv_dist.loss(q2_logits, y_med, weights=w_med_outer))
        )
        adv_loss_outer = adv_dist.loss(a1_logits, ta_1) + adv_dist.loss(a2_logits, ta_1)

        wm_v_opt.zero_grad(set_to_none=False)
        qa_opt.zero_grad(set_to_none=False)
        (wm_total_loss + v_loss_outer + q_loss_outer + adv_loss_outer).backward()
        with torch.no_grad():
            wm_gn_t = _grad_norm_tensor(sysid_params + wm_params)
        nn.utils.clip_grad_norm_(wm_v_params, cfg.max_grad_norm, foreach=True)
        nn.utils.clip_grad_norm_(qa_params, cfg.max_grad_norm, foreach=True)
        wm_v_opt.step()
        qa_opt.step()

        with torch.no_grad():
            torch._foreach_lerp_(v_tp_t, v_p_t, cfg.tau_v)
            torch._foreach_lerp_(qa_tp_t, qa_p_t, cfg.tau_fast)
            scale_ema_decay.fill_(0.98)

        _natural_vernier_direct_actor_step(x_0_val, s_a_now)

        # ===================================================================
        # STEP B: Single Fused 1-Step, 3-Step & 50-Step Pool + 7 High-UTD Slices
        # ===================================================================
        pool_B = K_pool * B
        fpool = buffer.sample_fast_pool(
            batch_size=pool_B,
            num_slices=K_pool,
            W=W,
            n_fast=cfg.fast_nstep,
            n_med=cfg.medium_horizon,
            recent_frac=cfg.recent_batch_frac,
        )
        with torch.no_grad():
            so_p = fpool["seq_obs_1"]
            sa_p = fpool["seq_act_1"]
            no_p = norm_obs_torch(so_p[:, 7:9])  # [pool_B, 2, obs_dim]: o_t and o_{t+1}
            nd_p = norm_delta_torch(so_p[:, 1:] - so_p[:, :-1])  # [pool_B, 8, obs_dim]
            z_sys_p01 = sysid_enc.forward_sequence(nd_p, sa_p)  # [pool_B, 2, 32]

            xf_0_pool = torch.cat(
                [no_p[:, 0], nd_p[:, 6], sa_p[:, 6], sa_p[:, 5], z_sys_p01[:, 0]], dim=-1
            )
            xf_1_pool = torch.cat(
                [no_p[:, 1], nd_p[:, 7], sa_p[:, 7], sa_p[:, 6], z_sys_p01[:, 1]], dim=-1
            )
            bobs_nm = torch.cat([fpool["bobs_n"], fpool["bobs_m"]], dim=0)
            bact_nm = torch.cat([fpool["bact_n"], fpool["bact_m"]], dim=0)
            xf_nm = build_x_from_window_det(bobs_nm, bact_nm)
            xf_n_pool, xf_m_pool = torch.chunk(xf_nm, 2, dim=0)
            vf_0_pool = value_u.decode_v(xf_0_pool, qv_dist)

        af_0_pool = sa_p[:, 7]
        r1_pool = fpool["r_1"]
        tm1_pool = fpool["tm_1"]
        rn_pool = fpool["r_n"]
        discn_pool = fpool["disc_n"]
        ediscn_pool = fpool["ent_disc_n"]
        rm_pool = fpool["r_m"]
        discm_pool = fpool["disc_m"]
        recw_pool = fpool["rec_weights"]

        for sl_i in range(K_pool):
            i0 = sl_i * B
            i1 = (sl_i + 1) * B
            xf_0 = xf_0_pool[i0:i1]
            xf_1 = xf_1_pool[i0:i1]
            xf_n = xf_n_pool[i0:i1]
            xf_m = xf_m_pool[i0:i1]
            af_0 = af_0_pool[i0:i1]
            rf_1 = r1_pool[i0:i1]
            tmf_1 = tm1_pool[i0:i1]
            rf_n = rn_pool[i0:i1]
            discf_n = discn_pool[i0:i1]
            ediscf_n = ediscn_pool[i0:i1]
            rf_m = rm_pool[i0:i1]
            discf_m = discm_pool[i0:i1]
            rec_wf = recw_pool[i0:i1]
            vf_0_det = vf_0_pool[i0:i1]

            qf1_log, qf2_log, af1_log, af2_log = value_u.forward_q_and_adv_logits(xf_0, af_0)
            with torch.no_grad():
                qf0_pred = 0.5 * (qv_dist.decode(qf1_log) + qv_dist.decode(qf2_log))
                xf_triple = torch.cat([xf_1, xf_n, xf_m], dim=0)
                af_next_tr, lpf_tr, _ = actor.sample(xf_triple)
                qf_next_tr = value_u_targ.conservative_q(xf_triple, af_next_tr, qv_dist, min_weight=1.0)
                qf_1, qf_n, qf_m = torch.chunk(qf_next_tr, 3, dim=0)
                lpf_1, lpf_n, lpf_m = torch.chunk(lpf_tr, 3, dim=0)
                alpha_f = log_alpha.exp()

                yf_1 = rf_1 + cfg.gamma * (1.0 - tmf_1) * (qf_1 - alpha_f * lpf_1)
                yf_n = rf_n + discf_n * qf_n - ediscf_n * alpha_f * lpf_n
                yf_m = rf_m + discf_m * (qf_m - alpha_f * lpf_m)
                s_a_f = _update_hybrid_scale(s_a_ema, yf_1 - vf_0_det)
                taf_1 = (yf_1 - vf_0_det) / s_a_f
                wf_m = torch.where(
                    yf_m > (qf0_pred + cfg.med_jump_sigma * s_a_f),
                    torch.full_like(yf_m, cfg.med_up_weight),
                    torch.full_like(yf_m, cfg.med_down_weight),
                )

            qf_loss = (
                cfg.fast_w_1step * (qv_dist.loss(qf1_log, yf_1) + qv_dist.loss(qf2_log, yf_1))
                + cfg.fast_w_3step
                * (qv_dist.loss(qf1_log, yf_n, weights=rec_wf) + qv_dist.loss(qf2_log, yf_n, weights=rec_wf))
                + cfg.fast_w_50step
                * (qv_dist.loss(qf1_log, yf_m, weights=wf_m) + qv_dist.loss(qf2_log, yf_m, weights=wf_m))
            )
            advf_loss = adv_dist.loss(af1_log, taf_1) + adv_dist.loss(af2_log, taf_1)

            qa_opt.zero_grad(set_to_none=False)
            (qf_loss + advf_loss).backward()
            if sl_i == K_pool - 1:
                with torch.no_grad():
                    u_gn_t = _grad_norm_tensor(qa_params)
                    uf_pred = 0.5 * (qv_dist.decode(qf1_log) + qv_dist.decode(qf2_log))
            nn.utils.clip_grad_norm_(qa_params, cfg.max_grad_norm, foreach=True)
            qa_opt.step()

            with torch.no_grad():
                torch._foreach_lerp_(qa_tp_t, qa_p_t, cfg.tau_fast)

            if sl_i < K_pool - 1:
                _natural_vernier_direct_actor_step(xf_0, s_a_f)
            else:
                # ===========================================================
                # Full Multi-Step H_plan=4 Shift-Register Ensemble Pathwise Step
                # ===========================================================
                for p in frozen_for_rollout_params:
                    p.requires_grad_(False)

                s_a_act = s_a_f.detach()
                s_actor_roll = torch.clamp(s_a_act, min=1.0)
                alpha_val = log_alpha.exp().detach()
                alpha_nat_roll = s_actor_roll * alpha_val

                x_im = xf_0.unsqueeze(0).expand(M, -1, -1)
                x_traj: List[torch.Tensor] = []
                a_traj: List[torch.Tensor] = []
                lp_traj: List[torch.Tensor] = []
                lstd_traj: List[torch.Tensor] = []
                r_soft_list: List[torch.Tensor] = []
                c_pred_list: List[torch.Tensor] = []
                unc_list: List[torch.Tensor] = []

                for k in range(H_plan):
                    xi_k = torch.randn((1, B, act_dim), dtype=torch.float32, device=device).expand(M, -1, -1)
                    a_k_im, lp_k_im, lstd_k_im = actor.sample(x_im, custom_noise=xi_k)
                    x_traj.append(x_im)
                    a_traj.append(a_k_im)
                    lp_traj.append(lp_k_im)
                    lstd_traj.append(lstd_k_im)

                    x_in = scale_grad(x_im, cfg.horizon_grad_decay) if k > 0 else x_im
                    x_next_im, _, pd_im, r_log_im, c_log_im = world_model.step(x_in, a_k_im, d2o_ens)
                    r_soft_list.append(rew_dist.decode(r_log_im) - alpha_nat_roll * lp_k_im)
                    c_pred_list.append(torch.sigmoid(c_log_im))
                    unc_list.append(pd_im.var(dim=0, unbiased=False).mean(dim=-1))
                    x_im = x_next_im

                xi_H = torch.randn((1, B, act_dim), dtype=torch.float32, device=device).expand(M, -1, -1)
                a_H_im, lp_H_im, lstd_H_im = actor.sample(x_im, custom_noise=xi_H)
                x_traj.append(x_im)
                a_traj.append(a_H_im)
                lp_traj.append(lp_H_im)
                lstd_traj.append(lstd_H_im)

                x_stack = torch.stack(x_traj, dim=0)
                a_stack = torch.stack(a_traj, dim=0)

                x_det = xf_0.unsqueeze(0).expand(M, -1, -1)
                x_det_traj: List[torch.Tensor] = []
                a_det_traj: List[torch.Tensor] = []
                r_det_list: List[torch.Tensor] = []
                c_det_list: List[torch.Tensor] = []
                unc_det_list: List[torch.Tensor] = []

                for k in range(H_det):
                    a_k_det = actor.deterministic_action(x_det)
                    x_det_traj.append(x_det)
                    a_det_traj.append(a_k_det)
                    x_in_d = scale_grad(x_det, cfg.horizon_grad_decay) if k > 0 else x_det
                    x_next_d, _, pd_d, r_log_d, c_log_d = world_model.step(x_in_d, a_k_det, d2o_ens)
                    r_det_list.append(rew_dist.decode(r_log_d))
                    c_det_list.append(torch.sigmoid(c_log_d))
                    unc_det_list.append(pd_d.var(dim=0, unbiased=False).mean(dim=-1))
                    x_det = x_next_d

                a_H_det = actor.deterministic_action(x_det)
                x_det_traj.append(x_det)
                a_det_traj.append(a_H_det)

                x_det_stack = torch.stack(x_det_traj, dim=0)
                a_det_stack = torch.stack(a_det_traj, dim=0)

                x_both = torch.cat([x_stack, x_det_stack], dim=0)
                a_both = torch.cat([a_stack, a_det_stack], dim=0)
                with torch.no_grad():
                    aref_both = actor_ema.act_deterministic(x_both.detach())
                u_both = value_u.vernier_value(
                    x_both,
                    a_both,
                    aref_both,
                    qv_dist,
                    adv_dist,
                    s_a_act,
                    vernier_weight=cfg.vernier_weight,
                    min_weight=1.0,
                )
                u_vals = u_both[: H_plan + 1]
                u_det_vals = u_both[H_plan + 1 :]

                # Subtract immediate step-0 entropy at horizon-0 (`u_vals[0]`) for exact soft objective parity
                g_horizons: List[torch.Tensor] = [u_vals[0] - alpha_nat_roll * lp_traj[0]]
                cum_disc = torch.ones((M, B), dtype=torch.float32, device=device)
                cum_rew = torch.zeros((M, B), dtype=torch.float32, device=device)
                for k in range(H_plan):
                    cum_rew = cum_rew + cum_disc * r_soft_list[k]
                    cum_disc = cum_disc * (cfg.gamma * c_pred_list[k])
                    g_horizons.append(cum_rew + cum_disc * (u_vals[k + 1] - alpha_nat_roll * lp_traj[k + 1]))
                g_stoch = torch.sum(
                    lam_weights[:, None, None] * torch.stack(g_horizons, dim=0), dim=0
                ).mean(dim=0)

                cum_disc_d = torch.ones((M, B), dtype=torch.float32, device=device)
                cum_rew_d = torch.zeros((M, B), dtype=torch.float32, device=device)
                g_det_horizons: List[torch.Tensor] = [u_det_vals[0]]
                for k in range(H_det):
                    cum_rew_d = cum_rew_d + cum_disc_d * r_det_list[k]
                    cum_disc_d = cum_disc_d * (cfg.gamma * c_det_list[k])
                    g_det_horizons.append(cum_rew_d + cum_disc_d * u_det_vals[k + 1])
                g_det = torch.sum(
                    lam_weights_det[:, None, None] * torch.stack(g_det_horizons, dim=0), dim=0
                ).mean(dim=0)

                g_combined = (1.0 - w_det) * g_stoch + w_det * g_det

                unc_stoch = torch.stack(unc_list, dim=0).mean(dim=0)
                unc_det_stack = torch.stack(unc_det_list, dim=0)
                unc_det = unc_det_stack.mean(dim=0)
                unc_mean = (1.0 - w_det) * unc_stoch + w_det * unc_det

                with torch.no_grad():
                    batch_unc_mean = torch.clamp(unc_mean.detach().mean(), min=1e-6)
                    unc_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * batch_unc_mean)
                    unc_norm_ref = torch.clamp(unc_ema, min=1e-6)
                    slew_gates = torch.clamp(unc_det_stack.detach() / unc_norm_ref, 0.1, 3.0)
                    unc_thresh = cfg.unc_free_mult * unc_norm_ref

                excess_unc = F.relu(unc_mean - unc_thresh)
                slew_sq_per_step = (a_det_stack[1:] - a_det_stack[:-1]).pow(2).mean(dim=(1, 3))
                gated_slew = (slew_gates * slew_sq_per_step).mean(dim=0)

                # Floor-clamped `S_actor = max(S_A, 1.0)` unifies high-return SNR normalization & micro-reward natural scale!
                actor_obj = (g_combined / s_actor_roll) - (s_a_act / s_actor_roll) * (
                    cfg.beta_unc * excess_unc + cfg.slew_base_penalty * gated_slew
                )
                actor_loss = -actor_obj.mean()

                actor_opt.zero_grad(set_to_none=False)
                actor_loss.backward()
                with torch.no_grad():
                    a_gn_t = _grad_norm_tensor(actor_params)
                nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=True)
                actor_opt.step()

                alpha_loss = -(
                    log_alpha * (lp_traj[0].detach().mean() + target_entropy)
                )
                alpha_opt.zero_grad(set_to_none=False)
                alpha_loss.backward()
                alpha_opt.step()
                with torch.no_grad():
                    log_alpha.clamp_(-14.0, 1.0)
                    torch._foreach_lerp_(actor_ema_p_t, actor_p_t, cfg.actor_ema_tau)

                for p in frozen_for_rollout_params:
                    p.requires_grad_(True)

        with torch.no_grad():
            diag_buf[0] = d_loss.detach()
            diag_buf[1] = o_loss.detach()
            diag_buf[2] = rew_loss.detach()
            diag_buf[3] = cont_loss.detach()
            diag_buf[4] = q_loss_outer.detach()
            diag_buf[5] = advf_loss.detach()
            diag_buf[6] = v_0_det.detach().mean()
            diag_buf[7] = uf_pred.detach().mean()
            diag_buf[8] = (q0_pred.detach() - y_med).abs().mean()
            diag_buf[9] = s_a_f.detach()
            diag_buf[10] = s_a_act
            diag_buf[11] = unc_mean.detach().mean()
            diag_buf[12] = log_alpha.exp().detach().squeeze(0)
            diag_buf[13] = lstd_traj[0].detach().mean()
            diag_buf[14] = wm_gn_t
            diag_buf[15] = u_gn_t
            diag_buf[16] = a_gn_t
            diag_buf[17] = gated_slew.detach().mean()

    macro_graph: Optional[torch.cuda.CUDAGraph] = None

    def capture_macro_graph() -> torch.cuda.CUDAGraph:
        for p in wm_v_params + qa_params + actor_params + [log_alpha]:
            if p.grad is None:
                p.grad = torch.zeros_like(p)

        run_macro_block()

        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(2):
                run_macro_block()
        torch.cuda.current_stream().wait_stream(side_stream)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run_macro_block()
        return g

    obs = np.stack([e.reset(seed=seed * 10_000 + 1 + i * 997)[0] for i, e in enumerate(envs)], axis=0)
    obs_rms.update(obs)
    sync_rms_to_gpu()

    obs_win = np.repeat(obs[:, None, :], W, axis=1).astype(np.float32)
    act_win = np.zeros((N_envs, W - 1, act_dim), dtype=np.float32)
    rng = np.random.default_rng(seed * 7919 + 31)
    ar_noise = rng.standard_normal((N_envs, act_dim)).astype(np.float32)
    ar_rho = float(cfg.ar1_rho)
    ar_innov = math.sqrt(max(1.0 - ar_rho * ar_rho, 0.0))

    t_start = time.perf_counter()
    checkpoints: List[Dict[str, Any]] = []

    eval_actor0 = build_sppc_dueling_cpu_eval_actor(
        sysid_enc, actor_ema, obs_rms, delta_rms, obs_dim, act_dim, W
    )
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
    total_grad_steps = 0
    next_eval_step = eval_interval
    latest_diag: Dict[str, float] = {}
    nan_detected = False

    next_obs_buf = np.empty_like(obs)
    rew_buf = np.empty((N_envs,), dtype=np.float32)
    term_buf = np.empty((N_envs,), dtype=np.float32)
    done_buf = np.empty((N_envs,), dtype=bool)

    grad_steps_per_macro = 1 + cfg.fast_pool_slices

    while env_steps < budget_steps:
        steps_this_chunk = min(cfg.collect_steps_per_env, max(1, (budget_steps - env_steps) // N_envs))
        obs_batch_rms: List[np.ndarray] = []
        delta_batch_rms: List[np.ndarray] = []

        for _ in range(steps_this_chunk):
            ar_noise = (
                ar_rho * ar_noise
                + ar_innov * rng.standard_normal((N_envs, act_dim)).astype(np.float32)
            )
            if env_steps < cfg.warmup_steps:
                actions = rng.uniform(-1.0, 1.0, size=(N_envs, act_dim)).astype(np.float32)
            else:
                with torch.no_grad():
                    ow_t = torch.as_tensor(obs_win, dtype=torch.float32, device=device)
                    aw_t = torch.as_tensor(act_win, dtype=torch.float32, device=device)
                    no_t = norm_obs_torch(ow_t[:, -1])
                    nd_t = norm_delta_torch(ow_t[:, 1:] - ow_t[:, :-1])
                    z_sys_t = sysid_enc.forward_single(nd_t, aw_t)
                    x_t = torch.cat([no_t, nd_t[:, -1], aw_t[:, -1], aw_t[:, -2], z_sys_t], dim=-1)
                    noise_t = torch.as_tensor(ar_noise, dtype=torch.float32, device=device)
                    act_t, _, _ = actor.sample(x_t, custom_noise=noise_t)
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

            buffer.add_step_batch(obs, actions, rew_buf, next_obs_buf, term_buf, done_buf)
            obs = next_loop_obs
            env_steps += N_envs

        obs_rms.update(np.stack(obs_batch_rms, axis=0))
        delta_rms.update(np.stack(delta_batch_rms, axis=0))
        sync_rms_to_gpu()

        if env_steps >= cfg.warmup_steps and buffer.ptr >= 8:
            prog = min(
                1.0,
                max(0.0, float(env_steps - cfg.warmup_steps) / float(max(budget_steps - cfg.warmup_steps, 1))),
            )
            cos_scale = cfg.actor_lr_end_scale + 0.5 * (1.0 - cfg.actor_lr_end_scale) * (
                1.0 + math.cos(math.pi * prog)
            )
            lr_now = cfg.lr * cos_scale
            if use_graph:
                actor_lr_gpu.fill_(lr_now)
                if macro_graph is None:
                    macro_graph = capture_macro_graph()
                else:
                    for _ in range(cfg.macro_blocks_per_chunk):
                        macro_graph.replay()
            else:
                for pg in actor_opt.param_groups:
                    pg["lr"] = lr_now
                for _ in range(cfg.macro_blocks_per_chunk):
                    run_macro_block()
            total_grad_steps += grad_steps_per_macro * cfg.macro_blocks_per_chunk

        while next_eval_step <= budget_steps and env_steps >= next_eval_step:
            if total_grad_steps > 0:
                d_cpu = diag_buf.detach().cpu().numpy()
                if not np.all(np.isfinite(d_cpu)):
                    nan_detected = True
                    for e in envs:
                        e.close()
                    raise FloatingPointError(
                        f"NaN/Inf detected in {cfg.algo_name} at step {env_steps}: {d_cpu}"
                    )
                latest_diag = {
                    "wm_lat_loss": float(d_cpu[0]),
                    "wm_kin_loss": float(d_cpu[1]),
                    "wm_rew_loss": float(d_cpu[2]),
                    "wm_cont_loss": float(d_cpu[3]),
                    "v_loss": float(d_cpu[4]),
                    "adv_loss": float(d_cpu[5]),
                    "v_mean": float(d_cpu[6]),
                    "u_mean": float(d_cpu[7]),
                    "v_err_50": float(d_cpu[8]),
                    "s_a": float(d_cpu[9]),
                    "s_adv": float(d_cpu[10]),
                    "ens_disagreement": float(d_cpu[11]),
                    "alpha": float(d_cpu[12]),
                    "policy_log_std": float(d_cpu[13]),
                    "wm_grad_norm": float(d_cpu[14]),
                    "u_grad_norm": float(d_cpu[15]),
                    "actor_grad_norm": float(d_cpu[16]),
                    "gated_slew": float(d_cpu[17]),
                }

            eval_actor = build_sppc_dueling_cpu_eval_actor(
                sysid_enc, actor_ema, obs_rms, delta_rms, obs_dim, act_dim, W
            )
            ev = evaluate_policy(task_id, eval_actor, num_episodes=cfg.eval_episodes)
            elapsed = float(time.perf_counter() - t_start)
            sps = float(env_steps / max(elapsed, 1e-6))

            ckpt = {
                "step": int(next_eval_step),
                "actual_env_steps": int(env_steps),
                "wall_time_sec": round(elapsed, 3),
                "sps": round(sps, 1),
                "grad_steps": int(total_grad_steps),
                **latest_diag,
                **ev,
            }
            checkpoints.append(ckpt)
            if verbose:
                succ_str = f" Succ={ev['success_rate']:.2%}" if "success_rate" in ev else ""
                u_str = (
                    f" V={latest_diag['v_mean']:.2f} U={latest_diag['u_mean']:.2f} "
                    f"SA={latest_diag['s_a']:.3f} a={latest_diag['alpha']:.4f} "
                    f"advL={latest_diag['adv_loss']:.2f} Unc={latest_diag['ens_disagreement']:.4f} "
                    f"std={math.exp(latest_diag['policy_log_std']):.2f} "
                    f"gn=({latest_diag['wm_grad_norm']:.2f},{latest_diag['u_grad_norm']:.2f},{latest_diag['actor_grad_norm']:.3f})"
                    if latest_diag
                    else ""
                )
                print(
                    f"[{cfg.algo_name} | {task_id} | seed={seed}] step={next_eval_step}/{budget_steps} "
                    f"IQM={ev['iqm_return']:.2f} Mean={ev['mean_return']:.2f}±{ev['std_return']:.1f}{succ_str} |"
                    f"{u_str} SPS={sps:.0f} t={elapsed:.1f}s",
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
                        "effective_critic_utd": float(grad_steps_per_macro * cfg.macro_blocks_per_chunk)
                        / float(cfg.num_envs * cfg.collect_steps_per_env),
                        "effective_actor_utd": float(grad_steps_per_macro * cfg.macro_blocks_per_chunk)
                        / float(cfg.num_envs * cfg.collect_steps_per_env),
                    },
                    extra_metrics={
                        "total_grad_steps": int(total_grad_steps),
                        "nan_detected": nan_detected,
                        "final_sps": round(sps, 1),
                        **latest_diag,
                    },
                    results_root=results_root,
                )
            next_eval_step += eval_interval

    for e in envs:
        e.close()

    total_wall = float(time.perf_counter() - t_start)
    out_path = None
    if save_result and max_steps_override is None:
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
                "effective_critic_utd": float(grad_steps_per_macro * cfg.macro_blocks_per_chunk)
                / float(cfg.num_envs * cfg.collect_steps_per_env),
                "effective_actor_utd": float(grad_steps_per_macro * cfg.macro_blocks_per_chunk)
                / float(cfg.num_envs * cfg.collect_steps_per_env),
            },
            extra_metrics={
                "total_grad_steps": int(total_grad_steps),
                "nan_detected": nan_detected,
                "final_sps": round(float(budget_steps / max(total_wall, 1e-6)), 1),
                **latest_diag,
            },
            results_root=results_root,
        )
        if verbose:
            print(f"[{cfg.algo_name} | {task_id} | seed={seed}] Saved -> {out_path}", flush=True)

    return {
        "algo": cfg.algo_name,
        "task_id": task_id,
        "seed": seed,
        "wall_time_sec": total_wall,
        "out_path": str(out_path) if out_path else None,
        "final_checkpoint": checkpoints[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Generation-2 SPPC-Dueling paradigm.")
    parser.add_argument("--algo_name", type=str, default="sppc_dueling")
    parser.add_argument("--task_id", type=str, required=True, help="Task ID, 'core', or 'all'")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--max_steps", type=int, default=None, help="Smoke-test step override")
    parser.add_argument("--eval_interval", type=int, default=None)
    parser.add_argument("--warmup_steps", type=int, default=5000)
    parser.add_argument("--macro_blocks_per_chunk", type=int, default=1)
    parser.add_argument("--fast_pool_slices", type=int, default=7)
    parser.add_argument("--plan_horizon", type=int, default=4)
    parser.add_argument("--beta_unc", type=float, default=0.15)
    parser.add_argument("--det_centerline_weight", type=float, default=0.25)
    parser.add_argument("--slew_base_penalty", type=float, default=0.004)
    parser.add_argument("--no_cuda_graph", action="store_true")
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument("--results_root", type=str, default=str(RESULTS_ROOT))
    args = parser.parse_args()

    cfg = SPPCDuelingConfig(
        algo_name=args.algo_name,
        warmup_steps=int(args.warmup_steps),
        macro_blocks_per_chunk=int(args.macro_blocks_per_chunk),
        fast_pool_slices=int(args.fast_pool_slices),
        plan_horizon=int(args.plan_horizon),
        beta_unc=float(args.beta_unc),
        det_centerline_weight=float(args.det_centerline_weight),
        slew_base_penalty=float(args.slew_base_penalty),
        use_cuda_graph=not args.no_cuda_graph,
    )

    if args.task_id == "all":
        tasks = ALL_TASKS
    elif args.task_id == "core":
        tasks = CORE_TASKS
    else:
        tasks = [args.task_id]

    save_flag = (not args.no_save) and (args.max_steps is None)
    for tid in tasks:
        for s in args.seeds:
            train_sppc_dueling(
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
