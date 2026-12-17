"""
Unified Generation-2 Predictive Causal-History & Nyquist-Gated Dual-Resolution Distributional
Vector Control (PCHD-Unified).

Synthesizes Round 1 PCHD's unsplit Multi-Horizon SymExp Action-Utility critic with Round 2's
255-bin Policy-Centered Dueling + 3-Step Physics Advantage critic under ONE locked, task-agnostic
architecture and hyperparameter configuration across all 8 continuous-control regimes:

1. Decomposed Causal-Kinematic + Actuator-Queue + Self-Supervised Predictive State:
   `x_t = [norm_o_t, norm_delta_o_t, a_{t-1}, a_{t-2}, sg(z_sys_t)]`

2. Nyquist-Gated Dual-Resolution Multi-Horizon Distributional Critic:
   - Base Unsplit Twin Action-Utility `U_1(x, a), U_2(x, a)` over 101-bin `ExactSymExp([-10, 10])`
     (`atom_1 = 0.2214` provides a single smooth linear two-hot interval `[0, 0.2214]` near zero,
     preventing Two-Hot Categorical Orthogonality Shattering on `dmc_humanoid_walk`).
   - Isolated Self-Bootstrapped 255-Bin Fine-Origin State-Value `V_duel(x)` (`0.05 * symexp([-10.5, 10.5])`,
     with step-0 exploratory-fall Retrace protection) + Raw-`[x, a]` 101-Bin Linear Categorical
     Advantage `A_duel(x, a)` (`[-4, +4] * S_A`) + 151-Bin Fine Reward & 255-Bin Latent Value
     3-Step Physics Advantage Rollout.
   - First-Principles Nyquist Quantization Handoff:
     Measures the 101-bin symlog quantization ratio `Q = 0.2214 * (|U_mean| + 1) / S_A` (ratio of
     coarse symlog bin width at the operating return plateau to true local action-advantage scale `S_A`)
     gated by `loc_gate = clamp((S_A - 0.15) / 0.35, 0, 1)`:
       * `loc_gate == 0` on near-zero floor noise (`dmc_humanoid_walk` floor) -> 100% pure PCHD base.
       * `Q < 4.5` on dynamic locomotion & discovery (`humanoid`, `mw_peg_insert`, `walker2d`, `hopper`,
         `halfcheetah`) -> dimension-damped convex blend `w_duel = 1.20 / (d_a + 1)`, preserving PCHD's
         high-DoF step-size stability while isolating 50-step delayed baseline variance.
       * `Q >= 9.0` on high-offset plateaus (`mw_drawer_open` reach plateau where `Delta_bin = 118 >> S_A = 2`)
         -> `w_duel -> 1.0`, eliminating symlog bin quantization deadzones completely.

3. Sublinear Dimension-Scaled Target Entropy with Anti-Rail-Lock Floor:
   - `H_targ(d_a) / d_a = max(-0.45 - 0.10 * ln(d_a), -0.70)` paired with `min_alpha = 5e-4`,
     preventing zero-reward pre-tanh torque-rail lock (`|mean| -> 4, expl_dev -> 0`) on 21D
     `dmc_humanoid_walk` and sparse `dmc_cartpole_sparse` without perturbing active locomotion.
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
class PCHDUnifiedConfig:
    algo_name: str = "pchd_unified"
    history_len: int = 8  # W=8 observations -> 7 causal (delta_o, act) transitions

    # Decomposed representation & network widths (100% identical to PCHDConfig)
    sysid_dim: int = 32
    sysid_hidden: int = 128
    control_hidden_dim: int = 384
    duel_hidden_dim: int = 256
    num_blocks: int = 2
    phys_latent_dim: int = 256
    phys_hidden_dim: int = 256
    phys_ensemble: int = 2
    phys_horizon: int = 3

    # Blended direct + 3-step smooth physics vector gradient + Nyquist Dual-Resolution handoff
    phys_grad_blend: float = 0.40
    det_centerline_weight: float = 0.25
    duel_dim_scale: float = 1.20
    quant_q_start: float = 4.5
    quant_q_span: float = 4.5
    beta_unc: float = 0.15

    # Retrace-consistent multi-horizon distributional credit assignment
    gamma: float = 0.99
    med_horizon: int = 5
    long_horizon: int = 50
    w_short: float = 0.25
    w_med: float = 0.25
    w_long: float = 0.50
    retrace_kappa: float = 1.50
    recency_tau_steps: float = 30_000.0
    optimistic_gate_floor: float = 0.75
    alive_anchor_floor: float = 0.25

    # Dual-Resolution Distributional Supports
    num_bins: int = 101
    symlog_max: float = 10.0
    atom_scale: float = 1.0
    rew_bins: int = 151
    rew_symlog_max: float = 10.0
    rew_atom_scale: float = 0.02
    v_duel_bins: int = 255
    v_duel_symlog_max: float = 10.5
    v_duel_atom_scale: float = 0.05
    adv_bins: int = 101
    adv_vmax: float = 4.0
    min_adv_scale: float = 0.05
    target_smooth_eps: float = 0.04

    # Optimization & high-throughput collection (100% identical UTD & batch size to PCHDConfig)
    lr: float = 3e-4
    sysid_lr_scale: float = 0.5
    tau: float = 0.005
    actor_ema_tau: float = 0.004
    max_grad_norm: float = 10.0
    batch_size: int = 256
    num_envs: int = 8
    update_every_env_steps: int = 16
    iters_per_update: int = 2
    warmup_steps: int = 4_000
    recent_window_per_env: int = 3_000
    recent_batch_frac: float = 0.50
    elite_batch_frac: float = 0.15
    elite_pool_size: int = 32
    use_cuda_graph: bool = True

    # Staggered AR(1) exploration & Anti-Rail-Lock Sublinear Dimension Target Entropy
    ar1_rho_min: float = 0.25
    ar1_rho_max: float = 0.90
    min_expl_std: float = 0.06
    wide_expl_euclid_7: float = 1.10
    log_std_min: float = -5.0
    log_std_max: float = 1.5
    entropy_base_per_dim: float = -0.45
    entropy_logdim_slope: float = -0.10
    entropy_min_per_dim: float = -0.70
    init_alpha: float = 0.01
    min_alpha: float = 1e-4
    max_alpha: float = 0.25
    obs_clip: float = 10.0
    delta_clip: float = 5.0
    eval_episodes: int = 16


class ZeroCenteredRMS:
    """Online second-moment tracker E[(delta_o)^2] preserving 0 -> 0 with unit RMS velocity."""

    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-4, clip: float = 5.0):
        self.sq_mean = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)
        self.clip = float(clip)

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == len(self.sq_mean.shape):
            arr = arr[None, ...]
        batch_sq = np.mean(np.square(arr), axis=0)
        batch_count = float(arr.shape[0])
        tot = self.count + batch_count
        self.sq_mean = np.maximum((self.sq_mean * self.count + batch_sq * batch_count) / tot, 1e-6)
        self.count = tot


def sphere_norm_fixed(x: torch.Tensor, radius: float, eps: float = 1e-8) -> torch.Tensor:
    return x * (radius / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + eps))


def scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 1.0:
        return x
    return x * scale + x.detach() * (1.0 - scale)


class MicroScaledExactSymExpCategorical(nn.Module):
    """Exact-expectation categorical distribution over `v_i = atom_scale * symexp(b_i)`."""

    def __init__(
        self,
        num_bins: int = 101,
        symlog_max: float = 10.0,
        atom_scale: float = 1.0,
        smooth_eps: float = 0.04,
    ):
        super().__init__()
        self.num_bins = int(num_bins)
        self.vmin_symlog = -float(symlog_max)
        self.vmax_symlog = float(symlog_max)
        self.atom_scale = float(atom_scale)
        self.inv_atom_scale = 1.0 / float(atom_scale)
        self.smooth_eps = float(smooth_eps)

        symlog_bins = torch.linspace(self.vmin_symlog, self.vmax_symlog, self.num_bins)
        atom_values = self.atom_scale * symexp(symlog_bins)
        self.register_buffer("symlog_bins", symlog_bins)
        self.register_buffer("atom_values", atom_values)

    def encode(self, target: torch.Tensor) -> torch.Tensor:
        vmin_val = self.atom_values[0]
        vmax_val = self.atom_values[-1]
        t_clamped = torch.clamp(target, vmin_val, vmax_val)
        y = symlog(t_clamped * self.inv_atom_scale)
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
            e_half = 0.5 * self.smooth_eps
            left = torch.cat([probs[..., :1], probs[..., :-1]], dim=-1)
            right = torch.cat([probs[..., 1:], probs[..., -1:]], dim=-1)
            probs = (1.0 - self.smooth_eps) * probs + e_half * (left + right)
        return probs

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        return torch.sum(probs * self.atom_values, dim=-1)

    def ce_from_probs(
        self,
        logits: torch.Tensor,
        tgt_probs: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        per_sample = -torch.sum(tgt_probs * log_probs, dim=-1)
        if weights is not None:
            return (per_sample * weights).mean()
        return per_sample.mean()


class LinearCategorical(nn.Module):
    """Uniform linear categorical over [-vmax, +vmax] for standardized action advantages."""

    def __init__(self, num_bins: int = 101, vmax: float = 4.0, smooth_eps: float = 0.02):
        super().__init__()
        self.num_bins = int(num_bins)
        self.vmin = -float(vmax)
        self.vmax = float(vmax)
        self.smooth_eps = float(smooth_eps)
        self.step = (self.vmax - self.vmin) / float(self.num_bins - 1)
        atoms = torch.linspace(self.vmin, self.vmax, self.num_bins)
        self.register_buffer("atom_values", atoms)

    def encode(self, target: torch.Tensor) -> torch.Tensor:
        t_clamped = torch.clamp(target, self.vmin, self.vmax)
        idx_f = (t_clamped - self.vmin) / self.step
        lo = torch.clamp(idx_f.floor().long(), 0, self.num_bins - 2)
        hi = lo + 1
        w_hi = torch.clamp(idx_f - lo.float(), 0.0, 1.0).unsqueeze(-1)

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

    def ce_from_probs(self, logits: torch.Tensor, tgt_probs: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        return -torch.sum(tgt_probs * log_probs, dim=-1).mean()


class CausalSysIDEncoder(nn.Module):
    """Parallel 2-layer Causal Conv1d encoder over 7-step `(norm_delta_o, act)` cause-effect windows."""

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

    def forward_sequence(self, norm_delta_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        x = torch.cat([norm_delta_seq, act_seq], dim=-1)
        h = F.silu(self.in_norm(self.in_proj(x)))
        c1 = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h1 = h[:, 3:, :] + F.silu(self.norm1(c1))
        c2 = self.conv2(h1.transpose(1, 2)).transpose(1, 2)
        h2 = h1[:, 3:, :] + F.silu(self.norm2(c2))
        return sphere_norm_fixed(self.out_proj(h2), self.sphere_radius)

    def forward_single(self, norm_delta_7: torch.Tensor, act_7: torch.Tensor) -> torch.Tensor:
        return self.forward_sequence(norm_delta_7, act_7).squeeze(1)


class BatchedEnsembleLinear(nn.Module):
    def __init__(self, ensemble_size: int, in_dim: int, out_dim: int, gain: float = 1.0, init_bias: float = 0.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(ensemble_size, in_dim, out_dim))
        self.bias = nn.Parameter(torch.full((ensemble_size, 1, out_dim), float(init_bias)))
        for m in range(ensemble_size):
            w = torch.empty(out_dim, in_dim)
            if gain > 0.0:
                nn.init.orthogonal_(w, gain=gain)
            else:
                nn.init.zeros_(w)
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


class SelfSupervisedPhysicsAuxModel(nn.Module):
    """Self-supervised 3-step full-kinematics & reward predictor + smooth 3-step rollout evaluator."""

    def __init__(
        self,
        x_dim: int,
        obs_dim: int,
        act_dim: int,
        latent_dim: int = 256,
        hidden_dim: int = 256,
        ensemble_size: int = 2,
        num_blocks: int = 2,
        num_bins: int = 101,
        rew_bins: int = 151,
    ):
        super().__init__()
        self.ensemble_size = int(ensemble_size)
        self.sphere_radius = math.sqrt(float(latent_dim))

        self.enc_trunk = SimBaTrunk(in_dim=x_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.enc_proj = nn.Linear(hidden_dim, latent_dim)
        nn.init.orthogonal_(self.enc_proj.weight, gain=1.0)
        nn.init.zeros_(self.enc_proj.bias)

        self.dyn_in = BatchedEnsembleLinear(ensemble_size, latent_dim + act_dim, hidden_dim, gain=math.sqrt(2.0))
        self.dyn_blocks = nn.ModuleList(
            [BatchedEnsembleSimBaBlock(ensemble_size, hidden_dim) for _ in range(num_blocks)]
        )
        self.dyn_norm = EnsembleLayerNorm(ensemble_size, hidden_dim)
        self.delta_h_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, latent_dim, gain=0.1)
        self.rew_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, rew_bins, gain=0.01)
        self.cont_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, 1, gain=0.1, init_bias=3.0)

        self.kin_decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * obs_dim),
        )

        self.v_trunk1 = SimBaTrunk(in_dim=latent_dim, hidden_dim=hidden_dim, num_blocks=2, sphere_norm=False)
        self.v_head1 = nn.Linear(hidden_dim, num_bins)
        self.v_trunk2 = SimBaTrunk(in_dim=latent_dim, hidden_dim=hidden_dim, num_blocks=2, sphere_norm=False)
        self.v_head2 = nn.Linear(hidden_dim, num_bins)
        nn.init.orthogonal_(self.v_head1.weight, gain=0.01)
        nn.init.zeros_(self.v_head1.bias)
        nn.init.orthogonal_(self.v_head2.weight, gain=0.01)
        nn.init.zeros_(self.v_head2.bias)

        self.pi_mirror = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, act_dim),
        )

    def encode(self, x_full: torch.Tensor) -> torch.Tensor:
        return sphere_norm_fixed(self.enc_proj(self.enc_trunk(x_full)), self.sphere_radius)

    def step(self, h: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ha = torch.cat([h, a], dim=-1)
        d = self.dyn_in(ha)
        for blk in self.dyn_blocks:
            d = blk(d)
        d = self.dyn_norm(d)
        h_next = sphere_norm_fixed(h + self.delta_h_head(d), self.sphere_radius)
        r_logits = self.rew_head(d)
        c_logits = self.cont_head(d).squeeze(-1)
        return h_next, r_logits, c_logits

    def step_with_feat(
        self, h: torch.Tensor, a: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ha = torch.cat([h, a], dim=-1)
        d = self.dyn_in(ha)
        for blk in self.dyn_blocks:
            d = blk(d)
        d = self.dyn_norm(d)
        h_next = sphere_norm_fixed(h + self.delta_h_head(d), self.sphere_radius)
        r_logits = self.rew_head(d)
        c_logits = self.cont_head(d).squeeze(-1)
        return h_next, r_logits, c_logits, d

    def predict_value_logits(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = h.shape[:-1]
        flat = h.reshape(-1, h.shape[-1])
        l1 = self.v_head1(self.v_trunk1(flat)).reshape(*orig_shape, -1)
        l2 = self.v_head2(self.v_trunk2(flat)).reshape(*orig_shape, -1)
        return l1, l2

    def conservative_latent_value(self, h: torch.Tensor, dist: MicroScaledExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.predict_value_logits(h)
        v1 = dist.decode(l1)
        v2 = dist.decode(l2)
        return 0.75 * torch.minimum(v1, v2) + 0.25 * 0.5 * (v1 + v2)

    def predict_mirror_action(self, h: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.pi_mirror(h))


class LatentDuelValueHead(nn.Module):
    """Detached 255-bin latent value head for fine-resolution 3-step physics rollout advantages."""

    def __init__(self, latent_dim: int = 256, hidden_dim: int = 256, v_duel_bins: int = 255):
        super().__init__()
        self.vd_trunk1 = SimBaTrunk(in_dim=latent_dim, hidden_dim=hidden_dim, num_blocks=1, sphere_norm=False)
        self.vd_head1 = nn.Linear(hidden_dim, v_duel_bins)
        self.vd_trunk2 = SimBaTrunk(in_dim=latent_dim, hidden_dim=hidden_dim, num_blocks=1, sphere_norm=False)
        self.vd_head2 = nn.Linear(hidden_dim, v_duel_bins)
        nn.init.zeros_(self.vd_head1.weight)
        nn.init.zeros_(self.vd_head1.bias)
        nn.init.zeros_(self.vd_head2.weight)
        nn.init.zeros_(self.vd_head2.bias)

    def predict_logits(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = h.shape[:-1]
        flat = h.reshape(-1, h.shape[-1])
        l1 = self.vd_head1(self.vd_trunk1(flat)).reshape(*orig_shape, -1)
        l2 = self.vd_head2(self.vd_trunk2(flat)).reshape(*orig_shape, -1)
        return l1, l2

    def conservative_value(self, h: torch.Tensor, dist: MicroScaledExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.predict_logits(h)
        v1 = dist.decode(l1)
        v2 = dist.decode(l2)
        return 0.75 * torch.minimum(v1, v2) + 0.25 * 0.5 * (v1 + v2)


class TwinDirectDistributionalUtility(nn.Module):
    """Direct Uncompressed Twin Multi-Horizon Action-Utility U_1(x, a), U_2(x, a) (100% PCHD base)."""

    def __init__(
        self,
        x_dim: int,
        act_dim: int,
        hidden_dim: int = 384,
        num_blocks: int = 2,
        num_bins: int = 101,
    ):
        super().__init__()
        in_dim = x_dim + act_dim
        self.trunk1 = SimBaTrunk(in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.head1 = nn.Linear(hidden_dim, num_bins)
        self.trunk2 = SimBaTrunk(in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.head2 = nn.Linear(hidden_dim, num_bins)

        nn.init.orthogonal_(self.head1.weight, gain=0.01)
        nn.init.zeros_(self.head1.bias)
        nn.init.orthogonal_(self.head2.weight, gain=0.01)
        nn.init.zeros_(self.head2.bias)

    def forward_logits(self, x: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xa = torch.cat([x, a], dim=-1)
        return self.head1(self.trunk1(xa)), self.head2(self.trunk2(xa))

    def target_value(self, x: torch.Tensor, a: torch.Tensor, dist: MicroScaledExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.forward_logits(x, a)
        return torch.minimum(dist.decode(l1), dist.decode(l2))

    def actor_value(self, x: torch.Tensor, a: torch.Tensor, dist: MicroScaledExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.forward_logits(x, a)
        u1 = dist.decode(l1)
        u2 = dist.decode(l2)
        return 0.75 * torch.minimum(u1, u2) + 0.25 * 0.5 * (u1 + u2)


class TwinDuelingAdvantageCritic(nn.Module):
    """Self-bootstrapped 255-bin State-Value V_duel(x) + Raw-[x, a] 101-bin Linear Advantage A_duel(x, a)."""

    def __init__(
        self,
        x_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        v_duel_bins: int = 255,
        adv_bins: int = 101,
    ):
        super().__init__()
        in_dim = x_dim + act_dim
        self.vd_trunk1 = SimBaTrunk(in_dim=x_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.vd_head1 = nn.Linear(hidden_dim, v_duel_bins)
        self.vd_trunk2 = SimBaTrunk(in_dim=x_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.vd_head2 = nn.Linear(hidden_dim, v_duel_bins)
        nn.init.zeros_(self.vd_head1.weight)
        nn.init.zeros_(self.vd_head1.bias)
        nn.init.zeros_(self.vd_head2.weight)
        nn.init.zeros_(self.vd_head2.bias)

        self.adv_trunk1 = SimBaTrunk(in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.adv_head1 = nn.Linear(hidden_dim, adv_bins)
        self.adv_trunk2 = SimBaTrunk(in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.adv_head2 = nn.Linear(hidden_dim, adv_bins)
        nn.init.zeros_(self.adv_head1.weight)
        nn.init.zeros_(self.adv_head1.bias)
        nn.init.zeros_(self.adv_head2.weight)
        nn.init.zeros_(self.adv_head2.bias)

    def forward_logits(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xa = torch.cat([x, a], dim=-1)
        vdl1 = self.vd_head1(self.vd_trunk1(x))
        vdl2 = self.vd_head2(self.vd_trunk2(x))
        al1 = self.adv_head1(self.adv_trunk1(xa))
        al2 = self.adv_head2(self.adv_trunk2(xa))
        return vdl1, vdl2, al1, al2

    def target_state_value(
        self,
        x: torch.Tensor,
        v_duel_dist: MicroScaledExactSymExpCategorical,
    ) -> torch.Tensor:
        vdl1 = self.vd_head1(self.vd_trunk1(x))
        vdl2 = self.vd_head2(self.vd_trunk2(x))
        return torch.minimum(v_duel_dist.decode(vdl1), v_duel_dist.decode(vdl2))

    def conservative_adv(self, x: torch.Tensor, a: torch.Tensor, adv_dist: LinearCategorical) -> torch.Tensor:
        xa = torch.cat([x, a], dim=-1)
        a1 = adv_dist.decode(self.adv_head1(self.adv_trunk1(xa)))
        a2 = adv_dist.decode(self.adv_head2(self.adv_trunk2(xa)))
        return 0.75 * torch.minimum(a1, a2) + 0.25 * 0.5 * (a1 + a2)

    def centered_advantage_unit(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        a_ref_det: torch.Tensor,
        adv_dist: LinearCategorical,
    ) -> torch.Tensor:
        adv_a = self.conservative_adv(x, a, adv_dist)
        with torch.no_grad():
            adv_ref = self.conservative_adv(x.detach(), a_ref_det.detach(), adv_dist)
        return adv_a - adv_ref


class LocallyLinearSimBaActor(nn.Module):
    """Physics-Structured Locally-Linear PD/Queue Feedback + SimBa Residual Policy."""

    def __init__(
        self,
        x_dim: int,
        pd_dim: int,
        act_dim: int,
        hidden_dim: int = 384,
        num_blocks: int = 2,
        log_std_min: float = -5.0,
        log_std_max: float = 1.5,
    ):
        super().__init__()
        self.pd_dim = int(pd_dim)
        self.act_dim = int(act_dim)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        self.fc_pd = nn.Linear(pd_dim, act_dim)
        self.trunk = SimBaTrunk(in_dim=x_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.fc_res_mean = nn.Linear(hidden_dim, act_dim)
        self.fc_log_std = nn.Linear(hidden_dim, act_dim)

        nn.init.orthogonal_(self.fc_pd.weight, gain=0.02)
        nn.init.zeros_(self.fc_pd.bias)
        nn.init.orthogonal_(self.fc_res_mean.weight, gain=0.01)
        nn.init.zeros_(self.fc_res_mean.bias)
        nn.init.orthogonal_(self.fc_log_std.weight, gain=0.01)
        nn.init.constant_(self.fc_log_std.bias, -0.4)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        mean = self.fc_pd(x[..., : self.pd_dim]) + self.fc_res_mean(h)
        log_std = torch.clamp(self.fc_log_std(h), self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample_with_centerline(
        self,
        x: torch.Tensor,
        custom_noise: Optional[torch.Tensor] = None,
        min_std_floor: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(x)
        det_action = torch.tanh(mean)
        std = log_std.exp()
        if min_std_floor > 0.0:
            std = torch.clamp(std, min=min_std_floor)
        eps = torch.randn_like(mean) if custom_noise is None else custom_noise
        u = mean + eps * std
        action = torch.tanh(u)
        log_prob_u = -0.5 * (eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        mean_log_prob = (log_prob_u - log_det_jac).mean(dim=-1)
        return action, det_action, mean_log_prob, log_std

    @torch.no_grad()
    def act_deterministic(self, x: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(x)
        return torch.tanh(mean)


class GPUTrajectoryBuffer:
    """CUDAGraph-safe GPU trajectory buffer with batched 16-step uploads & Retrace deviation tracking."""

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
        elite_pool_size: int = 32,
    ):
        self.num_envs = int(num_envs)
        self.cap = int(cap_per_env)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.gamma = float(gamma)
        self.recent_window_per_env = int(recent_window_per_env)
        self.elite_pool_size = int(elite_pool_size)
        self.device = device

        self.obs = torch.empty((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.empty((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.empty((self.num_envs, self.cap, act_dim), dtype=torch.float32, device=device)
        self.rew = torch.empty((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.term = torch.empty((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.expl_dev = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.ep_start = torch.zeros((self.num_envs, self.cap), dtype=torch.long, device=device)
        self.ep_end = torch.full((self.num_envs, self.cap), 999_999_999, dtype=torch.long, device=device)

        self.ptr = 0
        self.cur_ep_start = np.zeros((self.num_envs,), dtype=np.int64)
        self.cur_ep_ret = np.zeros((self.num_envs,), dtype=np.float64)
        self.elite_episodes: List[Tuple[float, int, int, int]] = []

        self.ptr_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.ptr_f32_gpu = torch.ones((), dtype=torch.float32, device=device)
        self.max_ptr_gpu = torch.zeros((), dtype=torch.long, device=device)
        self.rec_lo_f64_gpu = torch.zeros((), dtype=torch.float64, device=device)
        self.rec_span_f64_gpu = torch.ones((), dtype=torch.float64, device=device)

        self.elite_env_gpu = torch.zeros((self.elite_pool_size,), dtype=torch.long, device=device)
        self.elite_s_gpu = torch.zeros((self.elite_pool_size,), dtype=torch.long, device=device)
        self.elite_span_f64_gpu = torch.ones((self.elite_pool_size,), dtype=torch.float64, device=device)
        self.num_elite_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.max_elite_idx_gpu = torch.zeros((), dtype=torch.long, device=device)
        self.has_elite_gpu = torch.zeros((), dtype=torch.bool, device=device)

        self.gamma_pows = self.gamma ** torch.arange(max_horizon + 1, dtype=torch.float32, device=device)
        self.zero_act = torch.zeros((1, 1, self.act_dim), dtype=torch.float32, device=device)
        self._offs_cache: Dict[Tuple[int, int], torch.Tensor] = {}
        self._pending: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    @property
    def total_size_per_env(self) -> int:
        return self.ptr + len(self._pending)

    def _get_arange(self, start: int, end: int) -> torch.Tensor:
        key = (start, end)
        t = self._offs_cache.get(key)
        if t is None:
            t = torch.arange(start, end, dtype=torch.long, device=self.device)
            self._offs_cache[key] = t
        return t

    def add_step_batch(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        next_obs: np.ndarray,
        term: np.ndarray,
        done: np.ndarray,
        expl_dev: np.ndarray,
    ) -> None:
        self._pending.append(
            (
                obs.copy(),
                act.copy(),
                rew.copy(),
                next_obs.copy(),
                term.copy(),
                done.copy(),
                expl_dev.copy(),
            )
        )
        if len(self._pending) >= 64:
            self.flush_to_gpu()

    def flush_to_gpu(self) -> None:
        if not self._pending:
            return
        k_steps = len(self._pending)
        p0 = self.ptr
        p1 = p0 + k_steps
        assert p1 <= self.cap, f"Buffer overflow: ptr={p1} > cap={self.cap}"

        obs_b = np.stack([x[0] for x in self._pending], axis=1)
        act_b = np.stack([x[1] for x in self._pending], axis=1)
        rew_b = np.stack([x[2] for x in self._pending], axis=1)
        nobs_b = np.stack([x[3] for x in self._pending], axis=1)
        term_b = np.stack([x[4] for x in self._pending], axis=1)
        done_b = [x[5] for x in self._pending]
        dev_b = np.stack([x[6] for x in self._pending], axis=1)
        ep_s_b = np.empty((self.num_envs, k_steps), dtype=np.int64)

        self.obs[:, p0:p1].copy_(torch.from_numpy(obs_b))
        self.act[:, p0:p1].copy_(torch.from_numpy(act_b))
        self.rew[:, p0:p1].copy_(torch.from_numpy(rew_b))
        self.next_obs[:, p0:p1].copy_(torch.from_numpy(nobs_b))
        self.term[:, p0:p1].copy_(torch.from_numpy(term_b))
        self.expl_dev[:, p0:p1].copy_(torch.from_numpy(dev_b))

        elite_dirty = False
        for step_off in range(k_steps):
            p = p0 + step_off
            ep_s_b[:, step_off] = self.cur_ep_start
            self.cur_ep_ret += rew_b[:, step_off]
            d_step = done_b[step_off]
            for i in range(self.num_envs):
                if d_step[i]:
                    s_i = int(self.cur_ep_start[i])
                    ep_ret_i = float(self.cur_ep_ret[i])
                    self.ep_end[i, s_i : p + 1] = p
                    self.cur_ep_start[i] = p + 1
                    self.cur_ep_ret[i] = 0.0
                    if (p - s_i + 1) >= 8:
                        if len(self.elite_episodes) < self.elite_pool_size:
                            self.elite_episodes.append((ep_ret_i, int(i), s_i, int(p)))
                            self.elite_episodes.sort(key=lambda x: (x[0], x[3]))
                            elite_dirty = True
                        elif ep_ret_i >= self.elite_episodes[0][0]:
                            self.elite_episodes[0] = (ep_ret_i, int(i), s_i, int(p))
                            self.elite_episodes.sort(key=lambda x: (x[0], x[3]))
                            elite_dirty = True

        self.ep_start[:, p0:p1].copy_(torch.from_numpy(ep_s_b))
        self._pending.clear()

        if elite_dirty:
            m_el = len(self.elite_episodes)
            env_arr = np.zeros((self.elite_pool_size,), dtype=np.int64)
            s_arr = np.zeros((self.elite_pool_size,), dtype=np.int64)
            sp_arr = np.ones((self.elite_pool_size,), dtype=np.float64)
            for idx_e, (_, ei, si, pi) in enumerate(self.elite_episodes):
                env_arr[idx_e] = ei
                s_arr[idx_e] = si
                sp_arr[idx_e] = float(max(pi - si + 1, 1))
            self.elite_env_gpu.copy_(torch.from_numpy(env_arr))
            self.elite_s_gpu.copy_(torch.from_numpy(s_arr))
            self.elite_span_f64_gpu.copy_(torch.from_numpy(sp_arr))
            self.num_elite_f64_gpu.fill_(float(max(m_el, 1)))
            self.max_elite_idx_gpu.fill_(max(m_el - 1, 0))
            self.has_elite_gpu.fill_(m_el > 0)

        self.ptr = p1
        self.ptr_f64_gpu.fill_(float(self.ptr))
        self.ptr_f32_gpu.fill_(float(self.ptr))
        self.max_ptr_gpu.fill_(max(self.ptr - 1, 0))
        rec_lo = max(0, self.ptr - self.recent_window_per_env)
        self.rec_lo_f64_gpu.fill_(float(rec_lo))
        self.rec_span_f64_gpu.fill_(float(max(self.ptr - rec_lo, 1)))

    def _extract_after_window(
        self,
        env_idx: torch.Tensor,
        last_q: torch.Tensor,
        s: torch.Tensor,
        W: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        offs_prev = self._get_arange(-(W - 2), 1)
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        offs = self._get_arange(0, horizon_n)
        q_grid = t_idx[:, None] + offs[None, :]
        valid = q_grid <= e[:, None]
        q_clamped = torch.minimum(q_grid, e[:, None])

        rews = torch.where(valid, self.rew[env_idx[:, None], q_clamped], 0.0)
        disc_rew_sum = torch.matmul(rews, self.gamma_pows[:horizon_n])

        if horizon_n > 1:
            future_valid = valid[:, 1:]
            devs = torch.where(future_valid, self.expl_dev[env_idx[:, None], q_clamped[:, 1:]], 0.0)
            cum_expl_dev = devs.sum(dim=-1)
        else:
            cum_expl_dev = torch.zeros_like(disc_rew_sum)

        last_q = torch.minimum(t_idx + (horizon_n - 1), e)
        steps_taken = last_q - t_idx + 1
        alive_after = 1.0 - self.term[env_idx, last_q]
        boot_discount = self.gamma_pows[steps_taken] * alive_after
        boot_obs, boot_act = self._extract_after_window(env_idx, last_q, s, W)
        return disc_rew_sum, boot_discount, alive_after, cum_expl_dev, boot_obs, boot_act

    def sample_batch(
        self,
        batch_size: int,
        W: int,
        K_phys: int,
        N_med: int,
        N_long: int,
        recent_frac: float = 0.50,
        elite_frac: float = 0.15,
    ) -> Dict[str, torch.Tensor]:
        B = int(batch_size)
        B_rec = int(round(B * recent_frac))
        B_eli = int(round(B * elite_frac))
        B_uni = B - B_rec - B_eli

        u_env = torch.rand((B,), dtype=torch.float64, device=self.device)
        env_rand = torch.clamp((u_env * float(self.num_envs)).long(), 0, self.num_envs - 1)

        u_uni = torch.rand((B_uni,), dtype=torch.float64, device=self.device)
        t_uni = torch.minimum((u_uni * self.ptr_f64_gpu).long(), self.max_ptr_gpu)

        u_rec = torch.rand((B_rec,), dtype=torch.float64, device=self.device)
        t_rec = torch.minimum(
            (self.rec_lo_f64_gpu + u_rec * self.rec_span_f64_gpu).long(), self.max_ptr_gpu
        )

        u_ek = torch.rand((B_eli,), dtype=torch.float64, device=self.device)
        k_eli = torch.minimum((u_ek * self.num_elite_f64_gpu).long(), self.max_elite_idx_gpu)
        u_et = torch.rand((B_eli,), dtype=torch.float64, device=self.device)
        t_eli_raw = self.elite_s_gpu[k_eli] + (u_et * self.elite_span_f64_gpu[k_eli]).long()
        t_eli_fb = torch.minimum((u_et * self.ptr_f64_gpu).long(), self.max_ptr_gpu)
        t_eli = torch.where(self.has_elite_gpu, torch.minimum(t_eli_raw, self.max_ptr_gpu), t_eli_fb)
        env_eli = torch.where(self.has_elite_gpu, self.elite_env_gpu[k_eli], env_rand[B_uni + B_rec :])

        env_idx = torch.cat([env_rand[: B_uni + B_rec], env_eli], dim=0)
        t_idx = torch.cat([t_uni, t_rec, t_eli], dim=0)

        age_env_steps = torch.clamp(self.ptr_f32_gpu - t_idx.float(), min=0.0) * float(self.num_envs)
        dev_0 = self.expl_dev[env_idx, t_idx]

        s = self.ep_start[env_idx, t_idx]
        e = torch.minimum(self.ep_end[env_idx, t_idx], self.max_ptr_gpu)

        offs_hist = self._get_arange(-(W - 1), 1)
        q_hist = torch.maximum(t_idx[:, None] + offs_hist[None, :], s[:, None])
        obs_hist_part = self.obs[env_idx[:, None], q_hist]

        offs_fut = self._get_arange(0, K_phys)
        q_fut_raw = t_idx[:, None] + offs_fut[None, :]
        valid_phys = (q_fut_raw <= e[:, None]).float()
        q_fut = torch.minimum(q_fut_raw, e[:, None])
        obs_fut_part = self.next_obs[env_idx[:, None], q_fut]
        seq_obs = torch.cat([obs_hist_part, obs_fut_part], dim=1)

        offs_act = self._get_arange(-(W - 1), K_phys)
        q_act_raw = t_idx[:, None] + offs_act[None, :]
        act_valid = (q_act_raw >= s[:, None]) & (q_act_raw <= e[:, None])
        q_act = torch.clamp(q_act_raw, s[:, None], e[:, None])
        seq_act = torch.where(
            act_valid.unsqueeze(-1),
            self.act[env_idx[:, None], q_act],
            self.zero_act,
        )

        fut_rew = torch.where(valid_phys > 0.5, self.rew[env_idx[:, None], q_fut], 0.0)
        fut_term = torch.where(valid_phys > 0.5, self.term[env_idx[:, None], q_fut], 0.0)

        r_1 = fut_rew[:, 0]
        disc_1 = self.gamma * (1.0 - fut_term[:, 0])

        r_5, disc_5, alive_5, dev_5, bobs_5, bact_5 = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, N_med, W
        )
        r_50, disc_50, alive_50, dev_50, bobs_50, bact_50 = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, N_long, W
        )

        return {
            "seq_obs": seq_obs,
            "seq_act": seq_act,
            "age_env_steps": age_env_steps,
            "dev_0": dev_0,
            "valid_phys": valid_phys,
            "fut_rew": fut_rew,
            "fut_term": fut_term,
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


class _CombinedCPUEvalModule(nn.Module):
    def __init__(self, sysid: CausalSysIDEncoder, actor: LocallyLinearSimBaActor):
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
        x_t = torch.cat(
            [
                norm_o_cur,
                norm_delta_7[:, -1],
                hist_act_7[:, -1],
                hist_act_7[:, -2],
                z_sys,
            ],
            dim=-1,
        )
        mean, _ = self.actor(x_t)
        return torch.tanh(mean)


def build_pchd_unified_cpu_eval_actor(
    sysid_enc: CausalSysIDEncoder,
    eval_policy: LocallyLinearSimBaActor,
    obs_rms: RunningMeanStd,
    delta_rms: ZeroCenteredRMS,
    obs_dim: int,
    act_dim: int,
    history_len: int,
    obs_clip: float,
    delta_clip: float,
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


def _grad_norm_tensor(params: List[nn.Parameter]) -> torch.Tensor:
    return torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(p.grad.detach()) for p in params if p.grad is not None])
    )


def train_pchd_unified(
    task_id: str,
    seed: int = 0,
    cfg: PCHDUnifiedConfig = PCHDUnifiedConfig(),
    max_steps_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_result: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train PCHD-Unified on (task_id, seed) under one fixed task-agnostic configuration."""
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
    assert W == 8
    assert budget_steps % N_envs == 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph = bool(cfg.use_cuda_graph and device.type == "cuda")

    envs = [make_env(task_id, seed=seed * 10_000 + 1 + i * 997) for i in range(N_envs)]
    obs_dim = int(envs[0].observation_space.shape[0])
    act_dim = int(envs[0].action_space.shape[0])

    target_entropy_per_dim = float(
        max(
            cfg.entropy_base_per_dim + cfg.entropy_logdim_slope * math.log(float(max(act_dim, 1))),
            cfg.entropy_min_per_dim,
        )
    )
    base_duel_lam = float(min(0.60, cfg.duel_dim_scale / (float(act_dim) + 1.0)))
    symlog_step_factor = float(math.exp((2.0 * cfg.symlog_max) / float(cfg.num_bins - 1)) - 1.0)

    pd_dim = 2 * obs_dim + 2 * act_dim
    x_dim = pd_dim + int(cfg.sysid_dim)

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

    rew_dist = MicroScaledExactSymExpCategorical(
        num_bins=cfg.rew_bins,
        symlog_max=cfg.rew_symlog_max,
        atom_scale=cfg.rew_atom_scale,
        smooth_eps=0.0,
    ).to(device)
    rew_base_dist = MicroScaledExactSymExpCategorical(
        num_bins=cfg.num_bins,
        symlog_max=cfg.symlog_max,
        atom_scale=cfg.atom_scale,
        smooth_eps=0.0,
    ).to(device)
    val_dist = MicroScaledExactSymExpCategorical(
        num_bins=cfg.num_bins,
        symlog_max=cfg.symlog_max,
        atom_scale=cfg.atom_scale,
        smooth_eps=cfg.target_smooth_eps,
    ).to(device)
    v_duel_dist = MicroScaledExactSymExpCategorical(
        num_bins=cfg.v_duel_bins,
        symlog_max=cfg.v_duel_symlog_max,
        atom_scale=cfg.v_duel_atom_scale,
        smooth_eps=0.02,
    ).to(device)
    adv_dist = LinearCategorical(
        num_bins=cfg.adv_bins,
        vmax=cfg.adv_vmax,
        smooth_eps=0.02,
    ).to(device)

    # Preserve exact PCHD initialization order for sysid_enc, phys_model, utility, and actor!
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
        rew_bins=cfg.rew_bins,
    ).to(device)
    phys_enc_targ_trunk = copy.deepcopy(phys_model.enc_trunk).to(device)
    phys_enc_targ_proj = copy.deepcopy(phys_model.enc_proj).to(device)
    for p in list(phys_enc_targ_trunk.parameters()) + list(phys_enc_targ_proj.parameters()):
        p.requires_grad_(False)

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

    # Auxiliary 255-bin Dueling & detached latent value modules initialized AFTER actor
    duel_critic = TwinDuelingAdvantageCritic(
        x_dim=x_dim,
        act_dim=act_dim,
        hidden_dim=cfg.duel_hidden_dim,
        num_blocks=cfg.num_blocks,
        v_duel_bins=cfg.v_duel_bins,
        adv_bins=cfg.adv_bins,
    ).to(device)
    duel_targ = copy.deepcopy(duel_critic).to(device)
    for p in duel_targ.parameters():
        p.requires_grad_(False)

    phys_vd_head = LatentDuelValueHead(
        latent_dim=cfg.phys_latent_dim,
        hidden_dim=cfg.phys_hidden_dim,
        v_duel_bins=cfg.v_duel_bins,
    ).to(device)

    cpu_rng_saved = torch.get_rng_state()
    cuda_rng_saved = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(seed * 100_003 + 77)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed * 100_003 + 77)
    rew_base_head = BatchedEnsembleLinear(
        cfg.phys_ensemble, cfg.phys_hidden_dim, cfg.num_bins, gain=0.01
    ).to(device)
    torch.set_rng_state(cpu_rng_saved)
    if cuda_rng_saved is not None:
        torch.cuda.set_rng_state(cuda_rng_saved, device)

    log_alpha = nn.Parameter(
        torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=device)
    )

    sysid_params = list(sysid_enc.parameters())
    phys_params = list(phys_model.parameters())
    all_phys_sysid_params = sysid_params + phys_params
    u_base_params = list(utility.parameters())
    duel_params = list(duel_critic.parameters()) + list(phys_vd_head.parameters())
    rew_base_params = list(rew_base_head.parameters())
    actor_params = list(actor.parameters())
    frozen_for_actor = phys_params + u_base_params + duel_params + rew_base_params
    all_learner_params = (
        all_phys_sysid_params + u_base_params + duel_params + rew_base_params + actor_params + [log_alpha]
    )

    u_opt = torch.optim.AdamW(
        u_base_params, lr=cfg.lr, weight_decay=1e-4, capturable=use_graph, foreach=True
    )
    duel_opt = torch.optim.AdamW(
        duel_params, lr=cfg.lr, weight_decay=1e-4, capturable=use_graph, foreach=True
    )
    rew_base_opt = torch.optim.AdamW(
        rew_base_params, lr=cfg.lr, weight_decay=1e-4, capturable=use_graph, foreach=True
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
    duel_p_t = tuple(duel_critic.parameters())
    duel_tp_t = tuple(duel_targ.parameters())
    actor_p_t = tuple(actor.parameters())
    actor_ema_p_t = tuple(actor_ema.parameters())

    cap_per_env = (budget_steps // N_envs) + 1024
    max_h = max(cfg.phys_horizon, cfg.med_horizon, cfg.long_horizon)
    buffer = GPUTrajectoryBuffer(
        num_envs=N_envs,
        cap_per_env=cap_per_env,
        obs_dim=obs_dim,
        act_dim=act_dim,
        gamma=cfg.gamma,
        max_horizon=max_h,
        recent_window_per_env=cfg.recent_window_per_env,
        device=device,
        elite_pool_size=cfg.elite_pool_size,
    )

    def build_x_target_from_window(b_obs: torch.Tensor, b_act: torch.Tensor) -> torch.Tensor:
        no = norm_obs_torch(b_obs[:, -1])
        nd_7 = norm_delta_torch(b_obs[:, 1:] - b_obs[:, :-1])
        z_sys = sysid_targ.forward_single(nd_7, b_act)
        return torch.cat([no, nd_7[:, -1], b_act[:, -1], b_act[:, -2], z_sys], dim=-1)

    def encode_phys_target(x_targ: torch.Tensor) -> torch.Tensor:
        return sphere_norm_fixed(
            phys_enc_targ_proj(phys_enc_targ_trunk(x_targ)), phys_model.sphere_radius
        )

    M = cfg.phys_ensemble
    B = cfg.batch_size
    K_phys = cfg.phys_horizon
    idx05 = max(0, int(0.05 * (B - 1)))
    idx90 = min(B - 1, int(0.90 * (B - 1)))
    idx95 = min(B - 1, int(0.95 * (B - 1)))

    def eval_3step_dual_physics_rollout(
        h_init_ens: torch.Tensor,
        a0_in: torch.Tensor,
        lg_r: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single 3-step twin dynamics rollout returning (j_phys_base, j_phys_duel, disagree)."""
        a0_ens = a0_in.unsqueeze(0).expand(M, -1, -1)
        h_1, r0_log, c0_log, d_0_f = phys_model.step_with_feat(h_init_ens, a0_ens)
        r_0 = rew_dist.decode(r0_log)
        r_0_b = (1.0 - lg_r) * rew_base_dist.decode(rew_base_head(d_0_f)) + lg_r * r_0
        c_0 = torch.sigmoid(c0_log)
        v_1 = phys_model.conservative_latent_value(h_1, val_dist)
        vd_1 = phys_vd_head.conservative_value(h_1, v_duel_dist)
        g_1 = r_0_b + cfg.gamma * c_0 * v_1
        gd_1 = r_0 + cfg.gamma * c_0 * vd_1

        h_1_in = scale_grad(h_1, 0.85)
        a1_ens = phys_model.predict_mirror_action(h_1_in)
        h_2, r1_log, c1_log, d_1_f = phys_model.step_with_feat(h_1_in, a1_ens)
        r_1_hat = rew_dist.decode(r1_log)
        r_1_b = (1.0 - lg_r) * rew_base_dist.decode(rew_base_head(d_1_f)) + lg_r * r_1_hat
        c_1_hat = torch.sigmoid(c1_log)
        v_2 = phys_model.conservative_latent_value(h_2, val_dist)
        vd_2 = phys_vd_head.conservative_value(h_2, v_duel_dist)
        disc_1 = cfg.gamma * c_0
        disc_2 = disc_1 * (cfg.gamma * c_1_hat)
        g_2 = r_0_b + disc_1 * r_1_b + disc_2 * v_2
        gd_2 = r_0 + disc_1 * r_1_hat + disc_2 * vd_2

        h_2_in = scale_grad(h_2, 0.85)
        a2_ens = phys_model.predict_mirror_action(h_2_in)
        h_3, r2_log, c2_log, d_2_f = phys_model.step_with_feat(h_2_in, a2_ens)
        r_2_hat = rew_dist.decode(r2_log)
        r_2_b = (1.0 - lg_r) * rew_base_dist.decode(rew_base_head(d_2_f)) + lg_r * r_2_hat
        c_2_hat = torch.sigmoid(c2_log)
        v_3 = phys_model.conservative_latent_value(h_3, val_dist)
        vd_3 = phys_vd_head.conservative_value(h_3, v_duel_dist)
        disc_3 = disc_2 * (cfg.gamma * c_2_hat)
        g_3 = r_0_b + disc_1 * r_1_b + disc_2 * r_2_b + disc_3 * v_3
        gd_3 = r_0 + disc_1 * r_1_hat + disc_2 * r_2_hat + disc_3 * vd_3

        j_phys_base = (0.35 * g_1 + 0.35 * g_2 + 0.30 * g_3).mean(dim=0)
        j_phys_duel = (0.35 * gd_1 + 0.35 * gd_2 + 0.30 * gd_3).mean(dim=0)
        disagree = (
            h_1.var(dim=0, unbiased=False).mean(dim=-1)
            + h_2.var(dim=0, unbiased=False).mean(dim=-1)
            + h_3.var(dim=0, unbiased=False).mean(dim=-1)
        ) / 3.0
        return j_phys_base, j_phys_duel, disagree

    ret_scale_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    u_abs_ema = torch.tensor(0.0, dtype=torch.float32, device=device)
    s_a_ema = torch.tensor(0.05, dtype=torch.float32, device=device)
    s_duel_ema = torch.tensor(0.05, dtype=torch.float32, device=device)
    ret_ema_decay = torch.tensor(0.0, dtype=torch.float32, device=device)
    diag_buf = torch.zeros((16,), dtype=torch.float32, device=device)

    def run_learner_cycle() -> None:
        for iter_i in range(cfg.iters_per_update):
            batch = buffer.sample_batch(
                batch_size=B,
                W=W,
                K_phys=K_phys,
                N_med=cfg.med_horizon,
                N_long=cfg.long_horizon,
                recent_frac=cfg.recent_batch_frac,
                elite_frac=cfg.elite_batch_frac,
            )
            seq_obs = batch["seq_obs"]
            seq_act = batch["seq_act"]
            valid_phys = batch["valid_phys"]
            fut_rew = batch["fut_rew"]
            fut_term = batch["fut_term"]

            norm_seq_o = norm_obs_torch(seq_obs)
            norm_seq_d = norm_delta_torch(seq_obs[:, 1:] - seq_obs[:, :-1])

            o_0 = norm_seq_o[:, W - 1]
            d_0 = norm_seq_d[:, W - 2]
            a_prev1_0 = seq_act[:, W - 2]
            a_prev2_0 = seq_act[:, W - 3]
            a_0 = seq_act[:, W - 1]

            z_sys_seq = sysid_enc.forward_sequence(norm_seq_d, seq_act)
            z_sys_0 = z_sys_seq[:, 0]

            x_0_ctrl = torch.cat([o_0, d_0, a_prev1_0, a_prev2_0, z_sys_0.detach()], dim=-1)
            x_0_phys = torch.cat([o_0, d_0, a_prev1_0, a_prev2_0, z_sys_0], dim=-1)
            h_0 = phys_model.encode(x_0_phys)

            with torch.no_grad():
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

                # (A) 100% pure PCHD action-utility target bootstrap
                a_boot_all, _, _, _ = actor_ema.sample_with_centerline(x_boot_all)
                v_boot_all = utility_targ.target_value(x_boot_all, a_boot_all, val_dist)
                v_1, v_5, v_50 = torch.chunk(v_boot_all, 3, dim=0)

                y_1 = batch["r_1"] + batch["disc_1"] * v_1
                y_5 = batch["r_5"] + batch["disc_5"] * v_5
                y_50 = batch["r_50"] + batch["disc_50"] * v_50

                # (B) Self-bootstrapped 255-bin Dueling State-Value targets
                vd_boot_all = duel_targ.target_state_value(x_boot_all, v_duel_dist)
                vd_1, vd_5, vd_50 = torch.chunk(vd_boot_all, 3, dim=0)
                yd_1 = batch["r_1"] + batch["disc_1"] * vd_1
                yd_5 = batch["r_5"] + batch["disc_5"] * vd_5
                yd_50 = batch["r_50"] + batch["disc_50"] * vd_50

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
                nw_1_1d = tw_1 / tw_sum
                nw_5_1d = tw_5 / tw_sum
                nw_50_1d = tw_50 / tw_sum
                nw_1 = nw_1_1d.unsqueeze(-1)
                nw_5 = nw_5_1d.unsqueeze(-1)
                nw_50 = nw_50_1d.unsqueeze(-1)

                p_tgt = (
                    nw_1 * val_dist.encode(y_1)
                    + nw_5 * val_dist.encode(y_5)
                    + nw_50 * val_dist.encode(y_50)
                )

                gd_5 = torch.where(
                    yd_5 >= yd_1,
                    torch.clamp(c_ret_5, min=cfg.optimistic_gate_floor),
                    torch.maximum(c_ret_5, cfg.alive_anchor_floor * batch["alive_5"]),
                )
                gd_50 = torch.where(
                    yd_50 >= yd_1,
                    torch.clamp(c_ret_50, min=cfg.optimistic_gate_floor),
                    torch.maximum(c_ret_50, cfg.alive_anchor_floor * batch["alive_50"]),
                )
                twd_1 = tw_1
                twd_5 = cfg.w_med * gd_5
                twd_50 = cfg.w_long * gd_50
                twd_sum = twd_1 + twd_5 + twd_50 + 1e-8
                nwd_1_1d = twd_1 / twd_sum
                nwd_5_1d = twd_5 / twd_sum
                nwd_50_1d = twd_50 / twd_sum
                nwd_1 = nwd_1_1d.unsqueeze(-1)
                nwd_5 = nwd_5_1d.unsqueeze(-1)
                nwd_50 = nwd_50_1d.unsqueeze(-1)

                p_vd_tgt = (
                    nwd_1 * v_duel_dist.encode(yd_1)
                    + nwd_5 * v_duel_dist.encode(yd_5)
                    + nwd_50 * v_duel_dist.encode(yd_50)
                )
                yd_mix = nwd_1_1d * yd_1 + nwd_5_1d * yd_5 + nwd_50_1d * yd_50
                pi_det_tgt = actor.act_deterministic(x_0_ctrl)

                o_fut = norm_seq_o[:, W : W + K_phys]
                d_fut = norm_seq_d[:, W - 1 : W - 1 + K_phys]
                ap1_fut = seq_act[:, W - 1 : W - 1 + K_phys]
                ap2_fut = seq_act[:, W - 2 : W - 2 + K_phys]
                x_fut_targ = torch.cat([o_fut, d_fut, ap1_fut, ap2_fut, z_sys_targ_seq[:, 1:]], dim=-1)
                h_fut_targ = encode_phys_target(x_fut_targ)

            # 1a. Isolated Base Twin Action-Utility U(x, a) Update
            u1_logits, u2_logits = utility.forward_logits(x_0_ctrl, a_0)
            u_base_loss = val_dist.ce_from_probs(u1_logits, p_tgt) + val_dist.ce_from_probs(u2_logits, p_tgt)

            u_opt.zero_grad(set_to_none=False)
            u_base_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    u_gn_t = _grad_norm_tensor(u_base_params)
                    u_pred_mean = 0.5 * (val_dist.decode(u1_logits.detach()) + val_dist.decode(u2_logits.detach()))
                    w50_mean_t = nw_50_1d.mean()
            else:
                with torch.no_grad():
                    u_pred_mean = 0.5 * (val_dist.decode(u1_logits.detach()) + val_dist.decode(u2_logits.detach()))
            nn.utils.clip_grad_norm_(u_base_params, cfg.max_grad_norm, foreach=True)
            u_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(u_tp_t, u_p_t, cfg.tau)
                u_abs_ema.mul_(ret_ema_decay).add_((1.0 - ret_ema_decay) * u_pred_mean.abs().mean())

            # 1b. Isolated 255-bin Dueling Critic + Detached Latent Duel Value Head Update
            vdl1_logits, vdl2_logits, al1_logits, al2_logits = duel_critic.forward_logits(x_0_ctrl, a_0)
            vdl_lat1, vdl_lat2 = phys_vd_head.predict_logits(h_0.detach())
            with torch.no_grad():
                v_duel_det = 0.5 * (
                    v_duel_dist.decode(vdl1_logits.detach()) + v_duel_dist.decode(vdl2_logits.detach())
                )
                res_loc = yd_mix - v_duel_det
                s_res, _ = torch.sort(res_loc.abs())
                sa_batch = torch.clamp(
                    torch.maximum(s_res[idx90], 0.5 * res_loc.std()), min=cfg.min_adv_scale
                )
                s_a_ema.mul_(ret_ema_decay).add_((1.0 - ret_ema_decay) * sa_batch)
                s_a_cur = torch.clamp(s_a_ema, min=cfg.min_adv_scale)
                loc_gate_cur = torch.clamp((s_a_ema - 0.15) / 0.35, 0.0, 1.0)

                p_adv_tgt = (
                    nwd_1 * adv_dist.encode((yd_1 - v_duel_det) / s_a_cur)
                    + nwd_5 * adv_dist.encode((yd_5 - v_duel_det) / s_a_cur)
                    + nwd_50 * adv_dist.encode((yd_50 - v_duel_det) / s_a_cur)
                )
                # Exact Policy-Coupled Dueling Fixed-Point V_duel(x_0) = Q^pi(x_0, pi(x_0))
                # + Step-0 Exploratory-Fall Retrace Protection (zero 17D Jensen penalty):
                a_pi_stoch0, a_pi_det0, _, _ = actor_ema.sample_with_centerline(x_0_ctrl)
                adv_pi_pair = duel_critic.conservative_adv(
                    torch.cat([x_0_ctrl, x_0_ctrl], dim=0),
                    torch.cat([a_pi_det0, a_pi_stoch0], dim=0),
                    adv_dist,
                )
                adv_pi_d0, adv_pi_s0 = torch.chunk(adv_pi_pair, 2, dim=0)
                a_cons_pi0 = adv_pi_d0 + 0.5 * F.relu(adv_pi_s0 - adv_pi_d0)
                y_vd_pi = v_duel_det + s_a_cur * torch.clamp(a_cons_pi0, -3.0, 3.0)
                p_vd_pi_tgt = v_duel_dist.encode(y_vd_pi)

                c_ret_0 = torch.exp(-2.0 * batch["dev_0"] - age_term)
                w_vd = torch.where(
                    yd_mix >= v_duel_det,
                    torch.ones_like(c_ret_0),
                    torch.clamp(c_ret_0, min=0.15),
                )
                p_vd_lat_tgt = 0.55 * p_vd_pi_tgt + 0.45 * p_vd_tgt

            v_duel_pi_loss = v_duel_dist.ce_from_probs(vdl1_logits, p_vd_pi_tgt) + v_duel_dist.ce_from_probs(
                vdl2_logits, p_vd_pi_tgt
            )
            v_duel_mh_loss = v_duel_dist.ce_from_probs(vdl1_logits, p_vd_tgt, weights=w_vd) + v_duel_dist.ce_from_probs(
                vdl2_logits, p_vd_tgt, weights=w_vd
            )
            v_duel_loss = 0.55 * v_duel_pi_loss + 0.45 * v_duel_mh_loss
            adv_loss = adv_dist.ce_from_probs(al1_logits, p_adv_tgt) + adv_dist.ce_from_probs(al2_logits, p_adv_tgt)
            vd_lat_loss = v_duel_dist.ce_from_probs(vdl_lat1, p_vd_lat_tgt) + v_duel_dist.ce_from_probs(
                vdl_lat2, p_vd_lat_tgt
            )
            duel_total_loss = v_duel_loss + adv_loss + 0.5 * vd_lat_loss

            duel_opt.zero_grad(set_to_none=False)
            duel_total_loss.backward()
            nn.utils.clip_grad_norm_(duel_params, cfg.max_grad_norm, foreach=True)
            duel_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(duel_tp_t, duel_p_t, cfg.tau)

            # 2. Self-Supervised 3-Step Full-Kinematics, Latent, Fine-Reward & Continuation Physics Update
            kin_0_tgt = torch.cat([o_0, d_0], dim=-1)
            kin_loss = F.smooth_l1_loss(phys_model.kin_decoder(h_0), kin_0_tgt)

            lat_loss = torch.zeros((), dtype=torch.float32, device=device)
            rew_loss = torch.zeros((), dtype=torch.float32, device=device)
            rew_base_loss = torch.zeros((), dtype=torch.float32, device=device)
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
                h_next, _, c_logits, d_feat = phys_model.step_with_feat(h_curr, ak_ens)

                d_for_fine = d_feat * loc_gate_cur + d_feat.detach() * (1.0 - loc_gate_cur)
                r_logits = phys_model.rew_head(d_for_fine)
                r_tgt_p = rew_dist.encode(fut_rew[:, k]).unsqueeze(0)
                ce_r = -torch.sum(r_tgt_p * F.log_softmax(r_logits, dim=-1), dim=-1)
                rew_loss = rew_loss + sw * (ce_r * mask_k.unsqueeze(0)).sum() / (M * msum)

                d_for_base = d_feat * (1.0 - loc_gate_cur) + d_feat.detach() * loc_gate_cur
                rb_logits = rew_base_head(d_for_base)
                rb_tgt_p = rew_base_dist.encode(fut_rew[:, k]).unsqueeze(0)
                ce_rb = -torch.sum(rb_tgt_p * F.log_softmax(rb_logits, dim=-1), dim=-1)
                rew_base_loss = rew_base_loss + sw * (ce_rb * mask_k.unsqueeze(0)).sum() / (M * msum)

                c_tgt = (1.0 - fut_term[:, k]).unsqueeze(0).expand(M, -1)
                bce_c = F.binary_cross_entropy_with_logits(c_logits, c_tgt, reduction="none")
                cont_loss = cont_loss + sw * (bce_c * mask_k.unsqueeze(0)).sum() / (M * msum)

                nt_mask = mask_k * (1.0 - fut_term[:, k])
                nt_sum = nt_mask.sum() + 1e-6

                sq_lat = (h_next - h_fut_targ[:, k].unsqueeze(0)).pow(2).mean(dim=-1)
                lat_loss = lat_loss + sw * (sq_lat * nt_mask.unsqueeze(0)).sum() / (M * nt_sum)

                kin_k_tgt = torch.cat([o_fut[:, k], d_fut[:, k]], dim=-1).unsqueeze(0).expand(M, -1, -1)
                kin_err = F.smooth_l1_loss(phys_model.kin_decoder(h_next), kin_k_tgt, reduction="none").mean(dim=-1)
                kin_loss = kin_loss + sw * (kin_err * nt_mask.unsqueeze(0)).sum() / (M * nt_sum)

                h_curr = h_next
                alive_mask = alive_mask * (1.0 - fut_term[:, k])

            lat_loss = lat_loss / step_norm
            rew_loss = rew_loss / step_norm
            rew_base_loss = rew_base_loss / step_norm
            cont_loss = cont_loss / step_norm
            kin_loss = kin_loss / (1.0 + step_norm)

            vl1, vl2 = phys_model.predict_value_logits(h_0.detach())
            v_lat_loss = val_dist.ce_from_probs(vl1, p_tgt) + val_dist.ce_from_probs(vl2, p_tgt)
            pi_mirror_loss = F.mse_loss(phys_model.predict_mirror_action(h_0.detach()), pi_det_tgt)

            phys_total_loss = (
                2.0 * kin_loss
                + 1.5 * lat_loss
                + 1.0 * (rew_loss + rew_base_loss)
                + 0.5 * cont_loss
                + 0.5 * v_lat_loss
                + 0.5 * pi_mirror_loss
            )

            phys_opt.zero_grad(set_to_none=False)
            rew_base_opt.zero_grad(set_to_none=False)
            phys_total_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    p_gn_t = _grad_norm_tensor(all_phys_sysid_params)
            nn.utils.clip_grad_norm_(all_phys_sysid_params, cfg.max_grad_norm, foreach=True)
            nn.utils.clip_grad_norm_(rew_base_params, cfg.max_grad_norm, foreach=True)
            phys_opt.step()
            rew_base_opt.step()

            with torch.no_grad():
                torch._foreach_lerp_(sysid_tp_t, sysid_p_t, cfg.tau)
                torch._foreach_lerp_(p_enc_tp_t, p_enc_p_t, cfg.tau)

            # 3. Nyquist-Gated Dual-Resolution Physics-Coupled Vector Actor Update
            for p in frozen_for_actor:
                p.requires_grad_(False)

            x_actor = x_0_ctrl.detach()
            h_start = h_0.detach().unsqueeze(0).expand(M, -1, -1)

            pi_stoch, pi_det, mean_lp, lstd = actor.sample_with_centerline(x_actor)
            a_ref_frozen = pi_det.detach()

            x_2b = torch.cat([x_actor, x_actor], dim=0)
            a_2b = torch.cat([pi_stoch, pi_det], dim=0)
            aref_2b = torch.cat([a_ref_frozen, a_ref_frozen], dim=0)
            h_2b = torch.cat([h_start, h_start], dim=1)

            j_dir_2b = utility.actor_value(x_2b, a_2b, val_dist)
            s_a_now = torch.clamp(s_a_ema, min=cfg.min_adv_scale)
            adv_dir_2b = s_a_now * duel_critic.centered_advantage_unit(x_2b, a_2b, aref_2b, adv_dist)

            j_phys_base_2b, j_phys_duel_2b, disagree_2b = eval_3step_dual_physics_rollout(
                h_2b, a_2b, loc_gate_cur
            )

            eta = float(cfg.phys_grad_blend)
            w_det = float(cfg.det_centerline_weight)

            # Branch 1: Base unsplit PCHD objective (j_combined / s_eff)
            j_blend_base_2b = (1.0 - eta) * j_dir_2b + eta * j_phys_base_2b
            jb_stoch, jb_det = torch.chunk(j_blend_base_2b, 2, dim=0)
            j_combined = (1.0 - w_det) * jb_stoch + w_det * jb_det

            # Branch 2: Zero-centered 255-bin Dueling + 3-step fine-physics advantage (adv_duel_comb / s_duel)
            jpd_s, jpd_d = torch.chunk(j_phys_duel_2b, 2, dim=0)
            jpd_ref = jpd_d.detach()
            adv_phys_2b = torch.cat([jpd_s - jpd_ref, jpd_d - jpd_ref], dim=0)
            adv_blend_2b = (1.0 - eta) * adv_dir_2b + eta * adv_phys_2b
            ad_stoch, ad_det = torch.chunk(adv_blend_2b, 2, dim=0)
            adv_duel_comb = (1.0 - w_det) * ad_stoch + w_det * ad_det

            dis_stoch, dis_det_c = torch.chunk(disagree_2b, 2, dim=0)
            disagree = (1.0 - w_det) * dis_stoch + w_det * dis_det_c

            with torch.no_grad():
                j_d = j_combined.detach()
                sorted_j, _ = torch.sort(j_d)
                p_span = sorted_j[idx95] - sorted_j[idx05]
                std_span = 2.0 * j_d.std()
                batch_scale = torch.clamp(torch.maximum(p_span, std_span), min=0.05)
                ret_scale_ema.mul_(ret_ema_decay).add_((1.0 - ret_ema_decay) * batch_scale)
                s_eff = torch.clamp(ret_scale_ema, min=0.05)

                ad_abs = ad_stoch.detach().abs()
                s_ad, _ = torch.sort(ad_abs)
                p90_ad = s_ad[idx90]
                s_duel_batch = torch.clamp(torch.maximum(s_a_now, 2.0 * p90_ad), min=cfg.min_adv_scale)
                s_duel_ema.mul_(ret_ema_decay).add_((1.0 - ret_ema_decay) * s_duel_batch)
                s_duel = torch.clamp(s_duel_ema, min=cfg.min_adv_scale)

                # First-Principles Nyquist Quantization Handoff:
                # delta_bin = (exp(2*10/100) - 1) * (|U_mean| + 1) = 0.2214 * (|U_mean| + 1)
                loc_gate = torch.clamp((s_a_ema - 0.15) / 0.35, 0.0, 1.0)
                delta_bin_u = symlog_step_factor * (u_abs_ema + 1.0)
                nyquist_q = delta_bin_u / (s_a_ema + 1e-6)
                quant_gate = torch.clamp(
                    (nyquist_q - cfg.quant_q_start) / cfg.quant_q_span, 0.0, 1.0
                )
                w_duel = loc_gate * (base_duel_lam + quant_gate * (1.0 - base_duel_lam))
                w_base = 1.0 - w_duel

            alpha_val = log_alpha.exp().detach()
            actor_obj = (
                w_base * (j_combined / s_eff)
                + w_duel * (adv_duel_comb / s_duel)
                - cfg.beta_unc * disagree
                - alpha_val * mean_lp
            )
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

            for p in frozen_for_actor:
                p.requires_grad_(True)

            alpha_loss = -(log_alpha * (mean_lp.detach().mean() + target_entropy_per_dim))
            alpha_opt.zero_grad(set_to_none=False)
            alpha_loss.backward()
            alpha_opt.step()
            with torch.no_grad():
                log_alpha.clamp_(math.log(cfg.min_alpha), math.log(cfg.max_alpha))

        with torch.no_grad():
            diag_buf[0] = u_base_loss.detach()
            diag_buf[1] = kin_loss.detach()
            diag_buf[2] = lat_loss.detach()
            diag_buf[3] = rew_loss.detach()
            diag_buf[4] = u_pred_mean.mean()
            diag_buf[5] = w_duel.detach()
            diag_buf[6] = w50_mean_t
            diag_buf[7] = nyquist_q.detach()
            diag_buf[8] = s_eff.detach()
            diag_buf[9] = disagree.detach().mean()
            diag_buf[10] = log_alpha.exp().detach().squeeze(0)
            diag_buf[11] = lstd.detach().mean()
            diag_buf[12] = u_gn_t
            diag_buf[13] = p_gn_t
            diag_buf[14] = a_gn_t
            diag_buf[15] = s_a_ema.detach()

    learner_graph: Optional[torch.cuda.CUDAGraph] = None

    def capture_learner_graph() -> torch.cuda.CUDAGraph:
        for p in all_learner_params:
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

    # Zero-lag CPU collection mirror synced after every learner update (15 us per 16 env steps!)
    sysid_cpu = copy.deepcopy(sysid_enc).to("cpu").eval()
    actor_cpu = copy.deepcopy(actor).to("cpu").eval()
    for p in list(sysid_cpu.parameters()) + list(actor_cpu.parameters()):
        p.requires_grad_(False)
    gpu_collect_p = tuple(sysid_enc.parameters()) + tuple(actor.parameters())
    cpu_collect_p = tuple(sysid_cpu.parameters()) + tuple(actor_cpu.parameters())

    def sync_collect_weights_to_cpu() -> None:
        with torch.no_grad():
            flat_cpu = torch.cat([p.detach().reshape(-1) for p in gpu_collect_p]).cpu()
            off = 0
            for p_c in cpu_collect_p:
                n = p_c.numel()
                p_c.data.copy_(flat_cpu[off : off + n].view_as(p_c))
                off += n

    obs = np.stack([e.reset(seed=seed * 10_000 + 1 + i * 997)[0] for i, e in enumerate(envs)], axis=0)
    obs_rms.update(obs)
    sync_rms_to_gpu()
    obs_mean_np = obs_rms.mean.astype(np.float32).copy()
    obs_inv_std_np = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
    delta_inv_rms_np = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).copy()

    obs_win = np.repeat(obs[:, None, :], W, axis=1).astype(np.float32)
    act_win = np.zeros((N_envs, W - 1, act_dim), dtype=np.float32)
    rng = np.random.default_rng(seed * 7919 + 31)

    ar_rhos = np.linspace(cfg.ar1_rho_min, cfg.ar1_rho_max, N_envs, dtype=np.float32)[:, None]
    ar_innovs = np.sqrt(np.maximum(1.0 - ar_rhos * ar_rhos, 0.0)).astype(np.float32)
    ar_noise = rng.standard_normal((N_envs, act_dim)).astype(np.float32)
    env_min_stds = np.full((N_envs, 1), cfg.min_expl_std, dtype=np.float32)
    if N_envs >= 2:
        env_min_stds[-1, 0] = max(
            cfg.min_expl_std, cfg.wide_expl_euclid_7 / math.sqrt(float(max(act_dim, 1)))
        )
    env_min_stds_t = torch.from_numpy(env_min_stds)

    t_start = time.perf_counter()
    checkpoints: List[Dict[str, Any]] = []

    eval_actor0 = build_pchd_unified_cpu_eval_actor(
        sysid_enc, actor_ema, obs_rms, delta_rms, obs_dim, act_dim, W, cfg.obs_clip, cfg.delta_clip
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
            f"IQM={ev0['iqm_return']:.2f} Mean={ev0['mean_return']:.2f} "
            f"Htarg={target_entropy_per_dim:.3f} lam0={base_duel_lam:.3f} t={ckpt0['wall_time_sec']:.1f}s",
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
    rms_dirty_for_gpu = False

    while env_steps < budget_steps:
        ar_noise = (
            ar_rhos * ar_noise
            + ar_innovs * rng.standard_normal((N_envs, act_dim)).astype(np.float32)
        )
        if env_steps < cfg.warmup_steps:
            actions = np.tanh(1.15 * ar_noise).astype(np.float32)
            expl_dev_step = warm_expl_dev
        else:
            with torch.no_grad():
                no_np = np.clip((obs_win[:, -1] - obs_mean_np) * obs_inv_std_np, -cfg.obs_clip, cfg.obs_clip)
                nd_np = np.clip((obs_win[:, 1:] - obs_win[:, :-1]) * delta_inv_rms_np, -cfg.delta_clip, cfg.delta_clip)
                no_cur_c = torch.from_numpy(no_np)
                nd_7_c = torch.from_numpy(nd_np)
                aw_c = torch.from_numpy(act_win)
                z_sys_c = sysid_cpu.forward_single(nd_7_c, aw_c)
                x_c = torch.cat([no_cur_c, nd_7_c[:, -1], aw_c[:, -1], aw_c[:, -2], z_sys_c], dim=-1)
                mean_c, lstd_c = actor_cpu(x_c)
                det_c = torch.tanh(mean_c)
                std_c = torch.maximum(lstd_c.exp(), env_min_stds_t)
                act_c = torch.tanh(mean_c + torch.from_numpy(ar_noise) * std_c)
                dev_c = (act_c - det_c).pow(2).mean(dim=-1)
                actions = act_c.numpy().astype(np.float32)
                expl_dev_step = dev_c.numpy().astype(np.float32)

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

        buffer.add_step_batch(
            obs, actions, rew_buf, next_obs_buf, term_buf, done_buf, expl_dev_step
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
            obs_mean_np = obs_rms.mean.astype(np.float32).copy()
            obs_inv_std_np = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
            delta_inv_rms_np = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).copy()
            rms_dirty_for_gpu = True

        if (
            env_steps >= cfg.warmup_steps
            and (env_steps % cfg.update_every_env_steps == 0)
            and buffer.total_size_per_env >= 16
        ):
            if rms_dirty_for_gpu:
                sync_rms_to_gpu()
                rms_dirty_for_gpu = False
            buffer.flush_to_gpu()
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
            sync_collect_weights_to_cpu()

        if (env_steps % eval_interval == 0) or (env_steps == budget_steps):
            diag_cpu = diag_buf.detach().cpu().numpy()
            if not np.all(np.isfinite(diag_cpu)):
                nan_detected = True
                raise FloatingPointError(
                    f"NaN/Inf detected in {cfg.algo_name} diagnostics at step {env_steps}: {diag_cpu}"
                )

            eval_actor = build_pchd_unified_cpu_eval_actor(
                sysid_enc, actor_ema, obs_rms, delta_rms, obs_dim, act_dim, W, cfg.obs_clip, cfg.delta_clip
            )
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
                "w_duel": float(diag_cpu[5]),
                "w50_eff": float(diag_cpu[6]),
                "nyquist_q": float(diag_cpu[7]),
                "ret_scale": float(diag_cpu[8]),
                "s_a": float(diag_cpu[15]),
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
                    f"U={diag_cpu[4]:.2f} SA={diag_cpu[15]:.3f} S={diag_cpu[8]:.2f} Q={diag_cpu[7]:.1f} "
                    f"wd={diag_cpu[5]:.2f} w50={diag_cpu[6]:.2f} alpha={diag_cpu[10]:.4f} lstd={diag_cpu[11]:.2f} "
                    f"gn=({diag_cpu[12]:.2f},{diag_cpu[13]:.2f},{diag_cpu[14]:.3f}) "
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
                        "target_entropy_per_dim": target_entropy_per_dim,
                        "base_duel_lam": base_duel_lam,
                        "effective_u_utd": float(cfg.iters_per_update) / float(cfg.update_every_env_steps),
                        "effective_actor_utd": float(cfg.iters_per_update) / float(cfg.update_every_env_steps),
                    },
                    extra_metrics={
                        "total_u_grad_steps": int(total_u_grad_steps),
                        "total_actor_grad_steps": int(total_actor_grad_steps),
                        "nan_detected": nan_detected,
                        "final_sps": sps,
                        "final_u_mean": float(diag_cpu[4]),
                        "final_w_duel": float(diag_cpu[5]),
                        "final_nyquist_q": float(diag_cpu[7]),
                        "final_ret_scale": float(diag_cpu[8]),
                        "final_s_a": float(diag_cpu[15]),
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
                "target_entropy_per_dim": target_entropy_per_dim,
                "base_duel_lam": base_duel_lam,
                "effective_u_utd": float(cfg.iters_per_update) / float(cfg.update_every_env_steps),
                "effective_actor_utd": float(cfg.iters_per_update) / float(cfg.update_every_env_steps),
            },
            extra_metrics={
                "total_u_grad_steps": int(total_u_grad_steps),
                "total_actor_grad_steps": int(total_actor_grad_steps),
                "nan_detected": nan_detected,
                "final_sps": float(budget_steps / max(total_wall, 1e-6)),
                "final_u_mean": float(checkpoints[-1].get("u_mean", 0.0)),
                "final_w_duel": float(checkpoints[-1].get("w_duel", 0.0)),
                "final_nyquist_q": float(checkpoints[-1].get("nyquist_q", 0.0)),
                "final_ret_scale": float(checkpoints[-1].get("ret_scale", 1.0)),
                "final_s_a": float(checkpoints[-1].get("s_a", 0.05)),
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
    parser = argparse.ArgumentParser(description="Run PCHD-Unified continuous control paradigm.")
    parser.add_argument("--task_id", type=str, required=True, help="Task ID(s) comma-separated, 'core', or 'all'")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="Seeds to run sequentially")
    parser.add_argument("--algo_name", type=str, default="pchd_unified", help="Result directory name under results/")
    parser.add_argument("--max_steps", type=int, default=None, help="Optional step override ONLY for smoke tests")
    parser.add_argument("--eval_interval", type=int, default=None, help="Optional eval interval override")
    parser.add_argument("--warmup_steps", type=int, default=4000, help="Warmup steps")
    parser.add_argument("--no_save", action="store_true", help="Do not write JSON result file")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing JSON result file")
    parser.add_argument("--no_cuda_graph", action="store_true", help="Disable CUDAGraph capture")
    parser.add_argument("--results_root", type=str, default=str(RESULTS_ROOT))
    args = parser.parse_args()

    cfg = PCHDUnifiedConfig(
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
    res_root = Path(args.results_root)

    for tid in tasks:
        for s in args.seeds:
            out_json = res_root / cfg.algo_name / f"{tid}_seed{int(s)}.json"
            if save_flag and (not args.overwrite) and out_json.exists():
                print(f"[{cfg.algo_name} | {tid} | seed={s}] SKIP (already exists: {out_json})", flush=True)
                continue
            train_pchd_unified(
                task_id=tid,
                seed=int(s),
                cfg=cfg,
                max_steps_override=args.max_steps,
                eval_interval_override=args.eval_interval,
                save_result=save_flag,
                results_root=res_root,
                verbose=True,
            )


if __name__ == "__main__":
    main()
