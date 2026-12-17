"""
Generation-2 Predictive Causal-History & Dueling Multi-Horizon Distributional Vector Control (PCHD-v2)
+ Unified Controlled Single-Factor Necessity Ablation Harness.

Advances `PCHD` across all 8 benchmark regimes with ONE fixed task-agnostic architecture and
hyperparameter configuration (`algo_name="pchd_v2"`), while supporting 5 strictly controlled
single-factor knockouts (`ablation` in `{"none", "markov_only", "1step_mse", "1step_dist",
"score_pg", "iid_noise"}`) under 100% identical network capacity, UTD, batch size, and seeds:

1. Pillar 1 — Decomposed Causal-Kinematic + Actuator-Queue + Detached Predictive System-ID Input:
     x_t = [norm_o_t, norm_delta_o_t, a_{t-1}, a_{t-2}, sg(z_sys_t)]
   - Knockout `ablate_markov_only`: zeroes `[norm_delta_o_t, a_{t-1}, a_{t-2}, z_sys_t]` -> pure Markov `o_t`.

2. Pillar 2 — Policy-Centered Dueling Multi-Horizon Distributional Critic (N=1, 5, 50 + Optimistic Retrace):
     U(x_t, a_t) = V_cons(x_t) + S_A * (A_cons(x_t, a_t) - sg(A_cons(x_t, tanh(mu(x_t)))))
   - Twin State-Value Heads `V_1(x_t), V_2(x_t)` use 255-bin Fine-Origin `ScaledExactSymExpCategorical`
     (`0.05 * symexp([-10.5, +10.5])` covering `[-1816, +1816]` with `0.0043` origin resolution),
     trained on Optimistic-Retrace Multi-Horizon mixtures (`N=1, 5, 50`).
   - Twin Advantage Heads `A_1(x_t, a_t), A_2(x_t, a_t)` use 101-bin uniform `LinearCategorical`
     (`[-4.0, +4.0]` scaled dynamically by `S_A = EMA(max(P_85(|delta_V|), 0.5*Std(delta_V), 0.05))`),
     resolving `+0.2` handle-hooking actions atop `V = 535` plateaus (`mw_drawer_open`) and isolating
     50-step delayed baseline variance (`hopper_delayed50`) from local action attribution.
   - Knockout `ablate_1step_mse`: replaces Dueling Multi-Horizon Categorical + 3-step Physics Rollout
     with orthodox 1-step Bellman Scalar MSE (`r_t + gamma * Q_targ(x_{t+1}, a'_{t+1})`).
   - Knockout `ablate_1step_dist`: keeps Dueling Categorical Cross-Entropy (`V` + `S_A * A`),
     but restricts targets strictly to 1-step Bellman (`N=1` only) and `0%` physics rollout.

3. Pillar 3 — Physics-Coupled Locally-Linear + SimBa Vector Action Gradients:
   - Updates `LocallyLinearSimBaActor` via coordinate-wise First-Order Vector Action Gradients
     coupling `75%` stochastic (`60%` Direct Dueling `grad_a A` + `40%` 3-Step Physics Rollout
     `grad_a J_phys`) and `25%` deterministic centerline stabilization.
   - Knockout `ablate_score_pg`: keeps identical `x_t`, Dueling Multi-Horizon Critic, and 3-Step
     Physics evaluator, but updates the actor strictly via 0th-order Score-Function Policy Gradient
     (`grad_theta log pi(sg(a) | x) * norm(J(x, sg(a)) - J(x, sg(pi_det(x))))`).

4. Pillar 4 — Staggered Multi-Timescale Coherent AR(1) Exploration + Sublinear Dimension Entropy Law:
   - Sublinear dimension-scaled target entropy per dim: `H_targ(d_a) / d_a = -0.45 - 0.10 * ln(d_a)`
     (`-0.45` on 1D CartPole, `-0.59` on 4D Meta-World, `-0.73` on 17D Humanoid, `-0.75` on 21D DMC Humanoid).
   - Staggered AR(1) correlation `rho in [0.25, 0.90]` across workers + minimum collection std floor `0.06`.
   - Knockout `ablate_iid_noise`: sets `rho = 0.0` and `min_expl_std = 0.0` (orthodox i.i.d. white noise).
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

VALID_ABLATIONS = ("none", "markov_only", "1step_mse", "1step_dist", "score_pg", "iid_noise")


@dataclass(frozen=True)
class PCHDv2Config:
    algo_name: str = "pchd_v2"
    ablation: str = "none"  # one of VALID_ABLATIONS
    history_len: int = 8    # W=8 observations -> 7 causal (delta_o, act) transitions

    # Decomposed representation & network widths
    sysid_dim: int = 32
    sysid_hidden: int = 128
    control_hidden_dim: int = 384
    num_blocks: int = 2
    phys_latent_dim: int = 256
    phys_hidden_dim: int = 256
    phys_ensemble: int = 2
    phys_horizon: int = 3

    # Blended direct dueling + 3-step smooth physics vector gradient + centerline coupling
    phys_grad_blend: float = 0.40
    det_centerline_weight: float = 0.25
    beta_unc: float = 0.15

    # Retrace-consistent multi-horizon dueling credit assignment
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

    # Fine-origin 255-bin SymExp V(x) + 101-bin uniform Linear Categorical A(x, a)
    v_bins: int = 255
    v_symlog_max: float = 10.5
    v_atom_scale: float = 0.05  # covers [-1816, +1816] w/ 0.0043 origin spacing
    rew_bins: int = 151
    rew_symlog_max: float = 9.5
    rew_atom_scale: float = 0.02  # covers [-267, +267] w/ 0.0027 origin spacing
    adv_bins: int = 101
    adv_vmax: float = 4.0         # uniform linear atoms in [-4.0, +4.0] * S_A
    target_smooth_eps: float = 0.02
    min_adv_scale: float = 0.05
    min_actor_scale: float = 0.25
    actor_sa_mult: float = 4.0
    actor_span_floor_frac: float = 0.12

    # Optimization & high-throughput collection
    lr: float = 3e-4
    sysid_lr_scale: float = 0.5
    tau: float = 0.005
    actor_ema_tau: float = 0.004
    max_grad_norm: float = 10.0
    batch_size: int = 256
    num_envs: int = 8
    update_every_env_steps: int = 16
    iters_per_update: int = 2  # 2 unified Dueling+Physics+Actor updates per 16 env steps
    warmup_steps: int = 4_000
    recent_window_per_env: int = 3_000
    recent_batch_frac: float = 0.60
    use_cuda_graph: bool = True

    # Staggered multi-timescale AR(1) exploration & sublinear dimension-scaled target entropy
    ar1_rho_min: float = 0.25
    ar1_rho_max: float = 0.90
    min_expl_std: float = 0.06
    log_std_min: float = -5.0
    log_std_max: float = 1.5
    entropy_base_per_dim: float = -0.45
    entropy_logdim_slope: float = -0.10  # H_targ / d_a = -0.45 - 0.10 * ln(d_a)
    init_alpha: float = 0.01
    obs_clip: float = 10.0
    delta_clip: float = 5.0
    eval_episodes: int = 16


class ZeroCenteredRMS:
    """Uncentered second-moment tracker E[(delta_o)^2] preserving 0 -> 0 with unit RMS velocity."""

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


class ScaledExactSymExpCategorical(nn.Module):
    """
    Fine-origin exact-expectation categorical distribution over scaled symexp atoms:
      v_i = atom_scale * symexp(b_i),  b_i in [-symlog_max, +symlog_max].
    """

    def __init__(
        self,
        num_bins: int = 255,
        symlog_max: float = 10.5,
        atom_scale: float = 0.05,
        smooth_eps: float = 0.02,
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

    def ce_from_probs(
        self,
        logits: torch.Tensor,
        tgt_probs: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        ce = -torch.sum(tgt_probs * log_probs, dim=-1)
        if weights is None:
            return ce.mean()
        return (ce * weights).sum() / (weights.sum() + 1e-6)


class LinearCategorical(nn.Module):
    """
    Uniform linear categorical distribution over [-vmax, +vmax] for standardized action advantages
    `z_adv = (Y_adv - V(x)) / S_A`, preserving constant 0.08 * S_A resolution at arbitrary V(x) offsets!
    """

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

    def ce_from_probs(
        self,
        logits: torch.Tensor,
        tgt_probs: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        ce = -torch.sum(tgt_probs * log_probs, dim=-1)
        if weights is None:
            return ce.mean()
        return (ce * weights).sum() / (weights.sum() + 1e-6)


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
    """
    Self-supervised 3-step full-kinematics `[norm_o, norm_delta_o]` & reward predictor training
    `z_sys_t` AND providing a smooth 3-step latent dynamics lookahead Jacobian + disagreement penalty.
    """

    def __init__(
        self,
        x_dim: int,
        obs_dim: int,
        act_dim: int,
        latent_dim: int = 256,
        hidden_dim: int = 256,
        ensemble_size: int = 2,
        num_blocks: int = 2,
        rew_bins: int = 151,
        v_bins: int = 255,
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
        self.rew_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, rew_bins, gain=0.0, init_bias=0.0)
        self.cont_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, 1, gain=0.1, init_bias=3.0)

        self.kin_decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * obs_dim),
        )

        # Twin conservative 1-block detached latent value heads + policy mirror for 3-step rollout
        self.v_trunk1 = SimBaTrunk(in_dim=latent_dim, hidden_dim=hidden_dim, num_blocks=1, sphere_norm=False)
        self.v_head1 = nn.Linear(hidden_dim, v_bins)
        self.v_trunk2 = SimBaTrunk(in_dim=latent_dim, hidden_dim=hidden_dim, num_blocks=1, sphere_norm=False)
        self.v_head2 = nn.Linear(hidden_dim, v_bins)
        nn.init.zeros_(self.v_head1.weight)
        nn.init.zeros_(self.v_head1.bias)
        nn.init.zeros_(self.v_head2.weight)
        nn.init.zeros_(self.v_head2.bias)

        self.pi_mirror = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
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

    def predict_value_logits(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = h.shape[:-1]
        flat = h.reshape(-1, h.shape[-1])
        l1 = self.v_head1(self.v_trunk1(flat)).reshape(*orig_shape, -1)
        l2 = self.v_head2(self.v_trunk2(flat)).reshape(*orig_shape, -1)
        return l1, l2

    def latent_value(self, h: torch.Tensor, v_dist: ScaledExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.predict_value_logits(h)
        v1 = v_dist.decode(l1)
        v2 = v_dist.decode(l2)
        return 0.75 * torch.minimum(v1, v2) + 0.25 * 0.5 * (v1 + v2)

    def predict_mirror_action(self, h: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.pi_mirror(h))


class TwinDuelingDirectDistributionalCritic(nn.Module):
    """
    Direct Uncompressed Policy-Centered Dueling Multi-Horizon Distributional Critic:
      - Twin State-Value Heads `V_1(x), V_2(x)` -> 255-bin Fine-Origin `ScaledExactSymExpCategorical`
      - Twin Advantage Heads `A_1(x, a), A_2(x, a)` -> 101-bin uniform `LinearCategorical` * `S_A`
      - `U_actor(x, a) = sg(V_cons(x)) + S_A * (A_cons(x, a) - sg(A_cons(x, pi_det(x))))`
    """

    def __init__(
        self,
        x_dim: int,
        act_dim: int,
        hidden_dim: int = 384,
        num_blocks: int = 2,
        v_bins: int = 255,
        adv_bins: int = 101,
    ):
        super().__init__()
        self.v_trunk1 = SimBaTrunk(in_dim=x_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.v_head1 = nn.Linear(hidden_dim, v_bins)
        self.v_trunk2 = SimBaTrunk(in_dim=x_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.v_head2 = nn.Linear(hidden_dim, v_bins)

        xa_dim = x_dim + act_dim
        self.a_trunk1 = SimBaTrunk(in_dim=xa_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.a_head1 = nn.Linear(hidden_dim, adv_bins)
        self.a_trunk2 = SimBaTrunk(in_dim=xa_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.a_head2 = nn.Linear(hidden_dim, adv_bins)

        nn.init.zeros_(self.v_head1.weight)
        nn.init.zeros_(self.v_head1.bias)
        nn.init.zeros_(self.v_head2.weight)
        nn.init.zeros_(self.v_head2.bias)
        nn.init.zeros_(self.a_head1.weight)
        nn.init.zeros_(self.a_head1.bias)
        nn.init.zeros_(self.a_head2.weight)
        nn.init.zeros_(self.a_head2.bias)

    def v_parameters(self) -> List[nn.Parameter]:
        return (
            list(self.v_trunk1.parameters())
            + list(self.v_head1.parameters())
            + list(self.v_trunk2.parameters())
            + list(self.v_head2.parameters())
        )

    def forward_v_logits(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.v_head1(self.v_trunk1(x)), self.v_head2(self.v_trunk2(x))

    def forward_adv_logits(self, x: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xa = torch.cat([x, a], dim=-1)
        return self.a_head1(self.a_trunk1(xa)), self.a_head2(self.a_trunk2(xa))

    def target_state_value(self, x: torch.Tensor, v_dist: ScaledExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.forward_v_logits(x)
        return torch.minimum(v_dist.decode(l1), v_dist.decode(l2))

    def target_dueling_value(
        self,
        x: torch.Tensor,
        a_online: torch.Tensor,
        a_ema_det: torch.Tensor,
        v_dist: ScaledExactSymExpCategorical,
        adv_dist: LinearCategorical,
        s_a_targ: torch.Tensor,
        max_shift: float = 2.0,
    ) -> torch.Tensor:
        v_t = self.target_state_value(x, v_dist)
        x_pair = torch.cat([x, x], dim=0)
        a_pair = torch.cat([a_online, a_ema_det], dim=0)
        adv_pair = self.conservative_adv(x_pair, a_pair, adv_dist)
        adv_on, adv_ref = torch.chunk(adv_pair, 2, dim=0)
        return v_t + s_a_targ * torch.clamp(adv_on - adv_ref, -max_shift, max_shift)

    def conservative_adv(self, x: torch.Tensor, a: torch.Tensor, adv_dist: LinearCategorical) -> torch.Tensor:
        l1, l2 = self.forward_adv_logits(x, a)
        a1 = adv_dist.decode(l1)
        a2 = adv_dist.decode(l2)
        return 0.75 * torch.minimum(a1, a2) + 0.25 * 0.5 * (a1 + a2)

    def centered_advantage_unit(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        a_ref_det: torch.Tensor,
        adv_dist: LinearCategorical,
    ) -> torch.Tensor:
        a_val = self.conservative_adv(x, a, adv_dist)
        with torch.no_grad():
            a_ref = self.conservative_adv(x.detach(), a_ref_det.detach(), adv_dist)
        return a_val - a_ref

    def centered_advantage_raw(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        a_ref_det: torch.Tensor,
        adv_dist: LinearCategorical,
        s_a: torch.Tensor,
    ) -> torch.Tensor:
        return s_a * self.centered_advantage_unit(x, a, a_ref_det, adv_dist)


class TwinScalarMSECritic(nn.Module):
    """Strictly controlled scalar 1-step Bellman MSE twin critic for `ablate_1step_mse`."""

    def __init__(self, x_dim: int, act_dim: int, hidden_dim: int = 384, num_blocks: int = 2):
        super().__init__()
        in_dim = x_dim + act_dim
        self.trunk1 = SimBaTrunk(in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.head1 = nn.Linear(hidden_dim, 1)
        self.trunk2 = SimBaTrunk(in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.head2 = nn.Linear(hidden_dim, 1)
        nn.init.orthogonal_(self.head1.weight, gain=1.0)
        nn.init.zeros_(self.head1.bias)
        nn.init.orthogonal_(self.head2.weight, gain=1.0)
        nn.init.zeros_(self.head2.bias)

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xa = torch.cat([x, a], dim=-1)
        return self.head1(self.trunk1(xa)).squeeze(-1), self.head2(self.trunk2(xa)).squeeze(-1)

    def target_value(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(x, a)
        return torch.minimum(q1, q2)

    def actor_value(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(x, a)
        return 0.75 * torch.minimum(q1, q2) + 0.25 * 0.5 * (q1 + q2)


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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (stoch_action, det_centerline_action, mean_log_prob_reparam, mean_log_prob_score, log_std)."""
        mean, log_std = self.forward(x)
        det_action = torch.tanh(mean)
        std = log_std.exp()
        eff_std = torch.clamp(std, min=min_std_floor) if min_std_floor > 0.0 else std
        eps = torch.randn_like(mean) if custom_noise is None else custom_noise
        u = mean + eps * eff_std
        action = torch.tanh(u)

        # Pathwise reparameterized log-density (used for entropy regularization)
        log_prob_u = -0.5 * (eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        mean_lp_reparam = (log_prob_u - log_det_jac).mean(dim=-1)

        # Detached-sample score-function log-density grad_theta log pi_theta(sg(a) | x)
        u_det = u.detach()
        z_score = (u_det - mean) / (std + 1e-8)
        lp_u_score = -0.5 * (z_score.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        ldj_score = 2.0 * (math.log(2.0) - u_det - F.softplus(-2.0 * u_det))
        mean_lp_score = (lp_u_score - ldj_score).mean(dim=-1)

        return action, det_action, mean_lp_reparam, mean_lp_score, log_std

    @torch.no_grad()
    def act_deterministic(self, x: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(x)
        return torch.tanh(mean)


class GPUTrajectoryBuffer:
    """CUDAGraph-safe GPU trajectory buffer with per-step exploratory deviation for Retrace gating."""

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
        self.expl_dev = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.ep_start = torch.zeros((self.num_envs, self.cap), dtype=torch.long, device=device)
        self.ep_end = torch.full((self.num_envs, self.cap), 999_999_999, dtype=torch.long, device=device)

        self.ptr = 0
        self.cur_ep_start = np.zeros((self.num_envs,), dtype=np.int64)

        self.ptr_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.ptr_f32_gpu = torch.ones((), dtype=torch.float32, device=device)
        self.max_ptr_gpu = torch.zeros((), dtype=torch.long, device=device)
        self.rec_lo_f64_gpu = torch.zeros((), dtype=torch.float64, device=device)
        self.rec_span_f64_gpu = torch.ones((), dtype=torch.float64, device=device)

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

        for step_off in range(k_steps):
            p = p0 + step_off
            ep_s_b[:, step_off] = self.cur_ep_start
            d_step = done_b[step_off]
            for i in range(self.num_envs):
                if d_step[i]:
                    s_i = int(self.cur_ep_start[i])
                    self.ep_end[i, s_i : p + 1] = p
                    self.cur_ep_start[i] = p + 1

        self.ep_start[:, p0:p1].copy_(torch.from_numpy(ep_s_b))
        self._pending.clear()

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
        recent_frac: float = 0.6,
        need_multi_horizon: bool = True,
    ) -> Dict[str, torch.Tensor]:
        B = int(batch_size)
        B_rec = int(round(B * recent_frac))
        B_uni = B - B_rec

        u_env = torch.rand((B,), dtype=torch.float64, device=self.device)
        env_idx = torch.clamp((u_env * float(self.num_envs)).long(), 0, self.num_envs - 1)

        u_uni = torch.rand((B_uni,), dtype=torch.float64, device=self.device)
        t_uni = torch.minimum((u_uni * self.ptr_f64_gpu).long(), self.max_ptr_gpu)

        u_rec = torch.rand((B_rec,), dtype=torch.float64, device=self.device)
        t_rec = torch.minimum(
            (self.rec_lo_f64_gpu + u_rec * self.rec_span_f64_gpu).long(), self.max_ptr_gpu
        )
        t_idx = torch.cat([t_uni, t_rec], dim=0)

        age_env_steps = torch.clamp(self.ptr_f32_gpu - t_idx.float(), min=0.0) * float(self.num_envs)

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

        out = {
            "seq_obs": seq_obs,
            "seq_act": seq_act,
            "age_env_steps": age_env_steps,
            "valid_phys": valid_phys,
            "fut_rew": fut_rew,
            "fut_term": fut_term,
            "r_1": r_1,
            "disc_1": disc_1,
            "dev_0": self.expl_dev[env_idx, t_idx],
        }
        if need_multi_horizon:
            r_5, disc_5, alive_5, dev_5, bobs_5, bact_5 = self._multi_step_return_and_boot(
                env_idx, t_idx, s, e, N_med, W
            )
            r_50, disc_50, alive_50, dev_50, bobs_50, bact_50 = self._multi_step_return_and_boot(
                env_idx, t_idx, s, e, N_long, W
            )
            out.update(
                {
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
            )
        return out


class _CombinedCPUEvalModule(nn.Module):
    """Fused TorchScript-traceable CPU deterministic controller supporting `markov_only` knockout."""

    def __init__(self, sysid: CausalSysIDEncoder, actor: LocallyLinearSimBaActor, markov_only: bool = False):
        super().__init__()
        self.sysid = sysid
        self.actor = actor
        self.markov_only = bool(markov_only)

    def forward(
        self,
        norm_delta_7: torch.Tensor,
        hist_act_7: torch.Tensor,
        norm_o_cur: torch.Tensor,
    ) -> torch.Tensor:
        if self.markov_only:
            z_zero = torch.zeros((norm_o_cur.shape[0], 32), dtype=norm_o_cur.dtype)
            d_zero = torch.zeros_like(norm_o_cur)
            a_zero = torch.zeros_like(hist_act_7[:, -1])
            x_t = torch.cat([norm_o_cur, d_zero, a_zero, a_zero, z_zero], dim=-1)
        else:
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


def build_pchd_v2_cpu_eval_actor(
    sysid_enc: CausalSysIDEncoder,
    eval_policy: LocallyLinearSimBaActor,
    obs_rms: RunningMeanStd,
    delta_rms: ZeroCenteredRMS,
    obs_dim: int,
    act_dim: int,
    history_len: int,
    obs_clip: float,
    delta_clip: float,
    markov_only: bool = False,
) -> EvalActor:
    cpu_dev = torch.device("cpu")
    combined = _CombinedCPUEvalModule(
        copy.deepcopy(sysid_enc).to(cpu_dev).eval(),
        copy.deepcopy(eval_policy).to(cpu_dev).eval(),
        markov_only=markov_only,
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
    valid = [torch.linalg.vector_norm(p.grad.detach()) for p in params if p.grad is not None]
    if not valid:
        return torch.zeros(())
    return torch.linalg.vector_norm(torch.stack(valid))


def train_pchd_v2(
    task_id: str,
    seed: int = 0,
    cfg: PCHDv2Config = PCHDv2Config(),
    max_steps_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_result: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train PCHD-v2 (or single-factor knockout `cfg.ablation`) on (task_id, seed)."""
    if task_id not in TASK_SPECS:
        raise ValueError(f"Unknown task_id='{task_id}'. Valid: {ALL_TASKS}")
    if cfg.ablation not in VALID_ABLATIONS:
        raise ValueError(f"Unknown ablation='{cfg.ablation}'. Valid: {VALID_ABLATIONS}")

    is_markov_only = cfg.ablation == "markov_only"
    is_1step_mse = cfg.ablation == "1step_mse"
    is_1step_dist = cfg.ablation == "1step_dist"
    is_score_pg = cfg.ablation == "score_pg"
    is_iid_noise = cfg.ablation == "iid_noise"

    need_multi_h = not (is_1step_mse or is_1step_dist)
    eff_phys_blend = 0.0 if (is_1step_mse or is_1step_dist) else float(cfg.phys_grad_blend)
    eff_rho_min = 0.0 if is_iid_noise else float(cfg.ar1_rho_min)
    eff_rho_max = 0.0 if is_iid_noise else float(cfg.ar1_rho_max)
    eff_min_expl_std = 0.0 if is_iid_noise else float(cfg.min_expl_std)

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
    assert W == 8 and cfg.sysid_dim == 32
    assert budget_steps % N_envs == 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph = bool(cfg.use_cuda_graph and device.type == "cuda")

    envs = [make_env(task_id, seed=seed * 10_000 + 1 + i * 997) for i in range(N_envs)]
    obs_dim = int(envs[0].observation_space.shape[0])
    act_dim = int(envs[0].action_space.shape[0])

    # Sublinear dimension-scaled target entropy per dimension: -0.45 - 0.10 * ln(d_a)
    target_entropy_per_dim = float(
        cfg.entropy_base_per_dim + cfg.entropy_logdim_slope * math.log(float(max(act_dim, 1)))
    )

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

    def assemble_x(
        o_n: torch.Tensor,
        d_n: torch.Tensor,
        ap1: torch.Tensor,
        ap2: torch.Tensor,
        z_s: torch.Tensor,
    ) -> torch.Tensor:
        if is_markov_only:
            return torch.cat(
                [o_n, torch.zeros_like(d_n), torch.zeros_like(ap1), torch.zeros_like(ap2), torch.zeros_like(z_s)],
                dim=-1,
            )
        return torch.cat([o_n, d_n, ap1, ap2, z_s], dim=-1)

    rew_dist = ScaledExactSymExpCategorical(
        num_bins=cfg.rew_bins,
        symlog_max=cfg.rew_symlog_max,
        atom_scale=cfg.rew_atom_scale,
        smooth_eps=0.0,
    ).to(device)
    v_dist = ScaledExactSymExpCategorical(
        num_bins=cfg.v_bins,
        symlog_max=cfg.v_symlog_max,
        atom_scale=cfg.v_atom_scale,
        smooth_eps=cfg.target_smooth_eps,
    ).to(device)
    adv_dist = LinearCategorical(
        num_bins=cfg.adv_bins,
        vmax=cfg.adv_vmax,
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
        rew_bins=cfg.rew_bins,
        v_bins=cfg.v_bins,
    ).to(device)
    phys_enc_targ_trunk = copy.deepcopy(phys_model.enc_trunk).to(device)
    phys_enc_targ_proj = copy.deepcopy(phys_model.enc_proj).to(device)
    for p in list(phys_enc_targ_trunk.parameters()) + list(phys_enc_targ_proj.parameters()):
        p.requires_grad_(False)

    if is_1step_mse:
        mse_critic: Optional[TwinScalarMSECritic] = TwinScalarMSECritic(
            x_dim=x_dim, act_dim=act_dim, hidden_dim=cfg.control_hidden_dim, num_blocks=cfg.num_blocks
        ).to(device)
        mse_critic_targ: Optional[TwinScalarMSECritic] = copy.deepcopy(mse_critic).to(device)
        for p in mse_critic_targ.parameters():
            p.requires_grad_(False)
        dueling_critic: Optional[TwinDuelingDirectDistributionalCritic] = None
        dueling_targ: Optional[TwinDuelingDirectDistributionalCritic] = None
        u_params = list(mse_critic.parameters())
        u_p_t = tuple(mse_critic.parameters())
        u_tp_t = tuple(mse_critic_targ.parameters())
    else:
        mse_critic = None
        mse_critic_targ = None
        dueling_critic = TwinDuelingDirectDistributionalCritic(
            x_dim=x_dim,
            act_dim=act_dim,
            hidden_dim=cfg.control_hidden_dim,
            num_blocks=cfg.num_blocks,
            v_bins=cfg.v_bins,
            adv_bins=cfg.adv_bins,
        ).to(device)
        dueling_targ = copy.deepcopy(dueling_critic).to(device)
        for p in dueling_targ.parameters():
            p.requires_grad_(False)
        u_params = list(dueling_critic.parameters())
        u_p_t = tuple(dueling_critic.parameters())
        u_tp_t = tuple(dueling_targ.parameters())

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
    )

    def build_x_target_from_window(b_obs: torch.Tensor, b_act: torch.Tensor) -> torch.Tensor:
        no = norm_obs_torch(b_obs[:, -1])
        nd_7 = norm_delta_torch(b_obs[:, 1:] - b_obs[:, :-1])
        if is_markov_only:
            z_sys = torch.zeros((no.shape[0], cfg.sysid_dim), dtype=no.dtype, device=no.device)
        else:
            z_sys = sysid_targ.forward_single(nd_7, b_act)
        return assemble_x(no, nd_7[:, -1], b_act[:, -1], b_act[:, -2], z_sys)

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

    def eval_3step_physics_rollout(
        h_init_ens: torch.Tensor,
        a0_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast fused 3-step smooth physics rollout `[M=2, N, 256]`."""
        a0_ens = a0_in.unsqueeze(0).expand(M, -1, -1)
        h_1, r0_log, c0_log = phys_model.step(h_init_ens, a0_ens)
        r_0 = rew_dist.decode(r0_log)
        c_0 = torch.sigmoid(c0_log)
        v_1 = phys_model.latent_value(h_1, v_dist)
        g_1 = r_0 + cfg.gamma * c_0 * v_1

        h_1_in = scale_grad(h_1, 0.85)
        a1_ens = phys_model.predict_mirror_action(h_1_in)
        h_2, r1_log, c1_log = phys_model.step(h_1_in, a1_ens)
        r_1_hat = rew_dist.decode(r1_log)
        c_1_hat = torch.sigmoid(c1_log)
        v_2 = phys_model.latent_value(h_2, v_dist)
        disc_1 = cfg.gamma * c_0
        disc_2 = disc_1 * (cfg.gamma * c_1_hat)
        g_2 = r_0 + disc_1 * r_1_hat + disc_2 * v_2

        h_2_in = scale_grad(h_2, 0.85)
        a2_ens = phys_model.predict_mirror_action(h_2_in)
        h_3, r2_log, c2_log = phys_model.step(h_2_in, a2_ens)
        r_2_hat = rew_dist.decode(r2_log)
        c_2_hat = torch.sigmoid(c2_log)
        v_3 = phys_model.latent_value(h_3, val_v_dist)
        disc_3 = disc_2 * (cfg.gamma * c_2_hat)
        g_3 = r_0 + disc_1 * r_1_hat + disc_2 * r_2_hat + disc_3 * v_3

        j_phys = (0.35 * g_1 + 0.35 * g_2 + 0.30 * g_3).mean(dim=0)
        disagree = (
            h_1.var(dim=0, unbiased=False).mean(dim=-1)
            + h_2.var(dim=0, unbiased=False).mean(dim=-1)
            + h_3.var(dim=0, unbiased=False).mean(dim=-1)
        ) / 3.0
        return j_phys, disagree

    val_v_dist = v_dist
    s_a_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    act_scale_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    state_span_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    ema_decay = torch.tensor(0.0, dtype=torch.float32, device=device)
    diag_buf = torch.zeros((16,), dtype=torch.float32, device=device)
    # slots:
    # 0:u_loss, 1:phys_kin_loss, 2:phys_lat_loss, 3:phys_rew_loss, 4:v_mean,
    # 5:v_err_ref, 6:w50_eff, 7:s_a, 8:s_actor, 9:phys_disagree,
    # 10:alpha, 11:policy_log_std, 12:u_grad_norm, 13:phys_grad_norm, 14:actor_grad_norm, 15:adv_loss

    def run_learner_cycle() -> None:
        kin_loss_last = torch.zeros((), dtype=torch.float32, device=device)
        lat_loss_last = torch.zeros((), dtype=torch.float32, device=device)
        rew_loss_last = torch.zeros((), dtype=torch.float32, device=device)
        p_gn_t = torch.zeros((), dtype=torch.float32, device=device)

        for iter_i in range(cfg.iters_per_update):
            batch = buffer.sample_batch(
                batch_size=B,
                W=W,
                K_phys=K_phys,
                N_med=cfg.med_horizon,
                N_long=cfg.long_horizon,
                recent_frac=cfg.recent_batch_frac,
                need_multi_horizon=need_multi_h,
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
            ap1_0 = seq_act[:, W - 2]
            ap2_0 = seq_act[:, W - 3]
            a_0 = seq_act[:, W - 1]

            if is_markov_only:
                z_sys_0 = torch.zeros((B, cfg.sysid_dim), dtype=torch.float32, device=device)
                x_0_ctrl = assemble_x(o_0, d_0, ap1_0, ap2_0, z_sys_0)
                h_0 = phys_model.encode(x_0_ctrl)
            else:
                z_sys_seq = sysid_enc.forward_sequence(norm_seq_d, seq_act)
                z_sys_0 = z_sys_seq[:, 0]
                x_0_ctrl = assemble_x(o_0, d_0, ap1_0, ap2_0, z_sys_0.detach())
                x_0_phys = assemble_x(o_0, d_0, ap1_0, ap2_0, z_sys_0)
                h_0 = phys_model.encode(x_0_phys)

            # ------------------------------------------------------------------
            # 1. Critic Update (Dueling Multi-Horizon vs 1-Step Dist vs 1-Step MSE)
            # ------------------------------------------------------------------
            if is_1step_mse:
                assert mse_critic is not None and mse_critic_targ is not None
                with torch.no_grad():
                    if is_markov_only:
                        z_targ_seq = torch.zeros((B, K_phys + 1, cfg.sysid_dim), dtype=torch.float32, device=device)
                    else:
                        z_targ_seq = sysid_targ.forward_sequence(norm_seq_d, seq_act)
                    x_boot_1 = assemble_x(norm_seq_o[:, W], norm_seq_d[:, W - 1], a_0, ap1_0, z_targ_seq[:, 1])
                    a_boot_1, _, _, _, _ = actor_ema.sample_with_centerline(x_boot_1)
                    v_1 = mse_critic_targ.target_value(x_boot_1, a_boot_1)
                    y_1 = batch["r_1"] + batch["disc_1"] * v_1
                    y_ref = y_1
                    w50_mean_t = torch.zeros((), dtype=torch.float32, device=device)
                    p_v_lat_tgt = v_dist.encode(y_1)

                q1, q2 = mse_critic(x_0_ctrl, a_0)
                u_loss = F.mse_loss(q1, y_1) + F.mse_loss(q2, y_1)
                adv_loss_val = torch.zeros((), dtype=torch.float32, device=device)

                u_opt.zero_grad(set_to_none=False)
                u_loss.backward()
                if iter_i == cfg.iters_per_update - 1:
                    with torch.no_grad():
                        u_gn_t = _grad_norm_tensor(u_params)
                        v_pred_mean = 0.5 * (q1.detach() + q2.detach())
                nn.utils.clip_grad_norm_(u_params, cfg.max_grad_norm, foreach=True)
                u_opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(u_tp_t, u_p_t, cfg.tau)
            else:
                assert dueling_critic is not None and dueling_targ is not None
                vl1, vl2 = dueling_critic.forward_v_logits(x_0_ctrl)
                al1, al2 = dueling_critic.forward_adv_logits(x_0_ctrl, a_0)

                with torch.no_grad():
                    v_pred_mean = 0.5 * (v_dist.decode(vl1.detach()) + v_dist.decode(vl2.detach()))
                    if is_markov_only:
                        z_targ_seq = torch.zeros((B, K_phys + 1, cfg.sysid_dim), dtype=torch.float32, device=device)
                    else:
                        z_targ_seq = sysid_targ.forward_sequence(norm_seq_d, seq_act)
                    x_boot_1 = assemble_x(norm_seq_o[:, W], norm_seq_d[:, W - 1], a_0, ap1_0, z_targ_seq[:, 1])

                    if need_multi_h:
                        bobs_5_50 = torch.cat([batch["bobs_5"], batch["bobs_50"]], dim=0)
                        bact_5_50 = torch.cat([batch["bact_5"], batch["bact_50"]], dim=0)
                        x_boot_5_50 = build_x_target_from_window(bobs_5_50, bact_5_50)
                        x_boot_all = torch.cat([x_boot_1, x_boot_5_50], dim=0)
                        # Pure state-value bootstrap: zero 17D stochastic-vs-deterministic Jensen penalty!
                        v_boot_all = dueling_targ.target_state_value(x_boot_all, v_dist)
                        v_1, v_5, v_50 = torch.chunk(v_boot_all, 3, dim=0)

                        y_1 = batch["r_1"] + batch["disc_1"] * v_1
                        y_5 = batch["r_5"] + batch["disc_5"] * v_5
                        y_50 = batch["r_50"] + batch["disc_50"] * v_50
                        y_ref = y_50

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
                        w50_mean_t = nw_50_1d.mean()

                        y_mix = nw_1_1d * y_1 + nw_5_1d * y_5 + nw_50_1d * y_50
                        p_mh_tgt = (
                            nw_1 * v_dist.encode(y_1)
                            + nw_5 * v_dist.encode(y_5)
                            + nw_50 * v_dist.encode(y_50)
                        )
                    else:
                        v_1 = dueling_targ.target_state_value(x_boot_1, v_dist)
                        y_1 = batch["r_1"] + batch["disc_1"] * v_1
                        y_5 = y_1
                        y_50 = y_1
                        y_ref = y_1
                        y_mix = y_1
                        age_term = batch["age_env_steps"] / cfg.recency_tau_steps
                        w50_mean_t = torch.zeros((), dtype=torch.float32, device=device)
                        p_mh_tgt = v_dist.encode(y_1)

                    # Dynamic Advantage Scale S_A = max(EMA(P_90(|Y_mix - V(x)|)), 0.05)
                    res_mix = y_mix - v_pred_mean
                    sorted_dv, _ = torch.sort(res_mix.abs())
                    p90_dv = sorted_dv[idx90]
                    std_dv = 0.5 * res_mix.std()
                    sa_batch = torch.clamp(torch.maximum(p90_dv, std_dv), min=cfg.min_adv_scale)
                    s_a_ema.mul_(ema_decay).add_((1.0 - ema_decay) * sa_batch)
                    s_a_cur = torch.clamp(s_a_ema, min=cfg.min_adv_scale)

                    # Horizon-aligned standardized advantage targets (zero horizon-mismatch DC bias!)
                    z_a1 = (y_1 - v_pred_mean) / s_a_cur
                    if need_multi_h:
                        z_a5 = (y_5 - v_pred_mean) / s_a_cur
                        z_a50 = (y_50 - v_pred_mean) / s_a_cur
                        p_adv_tgt = (
                            nw_1 * adv_dist.encode(z_a1)
                            + nw_5 * adv_dist.encode(z_a5)
                            + nw_50 * adv_dist.encode(z_a50)
                        )
                    else:
                        p_adv_tgt = adv_dist.encode(z_a1)

                    # Track cross-state value span for gentle high-return step-size damping
                    sorted_v, _ = torch.sort(v_pred_mean)
                    v_span_batch = torch.clamp(
                        torch.maximum(sorted_v[idx95] - sorted_v[idx05], 2.0 * v_pred_mean.std()),
                        min=cfg.min_actor_scale,
                    )
                    state_span_ema.mul_(ema_decay).add_((1.0 - ema_decay) * v_span_batch)

                    # Direct Step-0 Exploratory-Fall Retrace-Protected Multi-Horizon State-Value Target:
                    # 100% full propagation speed on positive/sparse discoveries (mw_peg_insert,
                    # dmc_cartpole_sparse, hopper_delayed50) while gating step-0 exploratory falls!
                    c_ret_0 = torch.exp(-2.0 * batch["dev_0"] - age_term)
                    w_v_mh = torch.where(
                        y_mix >= v_pred_mean,
                        torch.ones_like(c_ret_0),
                        torch.clamp(c_ret_0, min=0.15),
                    )
                    p_v_lat_tgt = p_mh_tgt

                v_loss = v_dist.ce_from_probs(vl1, p_mh_tgt, weights=w_v_mh) + v_dist.ce_from_probs(
                    vl2, p_mh_tgt, weights=w_v_mh
                )
                adv_loss_val = adv_dist.ce_from_probs(al1, p_adv_tgt) + adv_dist.ce_from_probs(al2, p_adv_tgt)
                u_loss = v_loss + adv_loss_val

                u_opt.zero_grad(set_to_none=False)
                u_loss.backward()
                if iter_i == cfg.iters_per_update - 1:
                    with torch.no_grad():
                        u_gn_t = _grad_norm_tensor(u_params)
                nn.utils.clip_grad_norm_(u_params, cfg.max_grad_norm, foreach=True)
                u_opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(u_tp_t, u_p_t, cfg.tau)

            # ------------------------------------------------------------------
            # 2. Self-Supervised 3-Step Full-Kinematics & Reward Physics Update
            # ------------------------------------------------------------------
            with torch.no_grad():
                o_fut = norm_seq_o[:, W : W + K_phys]
                d_fut = norm_seq_d[:, W - 1 : W - 1 + K_phys]
                ap1_fut = seq_act[:, W - 1 : W - 1 + K_phys]
                ap2_fut = seq_act[:, W - 2 : W - 2 + K_phys]
                if is_markov_only:
                    x_fut_targ = torch.cat(
                        [
                            o_fut,
                            torch.zeros_like(d_fut),
                            torch.zeros_like(ap1_fut),
                            torch.zeros_like(ap2_fut),
                            z_targ_seq[:, 1:],
                        ],
                        dim=-1,
                    )
                else:
                    x_fut_targ = torch.cat([o_fut, d_fut, ap1_fut, ap2_fut, z_targ_seq[:, 1:]], dim=-1)
                h_fut_targ = encode_phys_target(x_fut_targ)
                pi_det_tgt = actor.act_deterministic(x_0_ctrl)

            kin_0_tgt = torch.cat([o_0, d_0], dim=-1)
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

                kin_k_tgt = torch.cat([o_fut[:, k], d_fut[:, k]], dim=-1).unsqueeze(0).expand(M, -1, -1)
                kin_err = F.smooth_l1_loss(phys_model.kin_decoder(h_next), kin_k_tgt, reduction="none").mean(dim=-1)
                kin_loss = kin_loss + sw * (kin_err * nt_mask.unsqueeze(0)).sum() / (M * nt_sum)

                h_curr = h_next
                alive_mask = alive_mask * (1.0 - fut_term[:, k])

            lat_loss = lat_loss / step_norm
            rew_loss = rew_loss / step_norm
            cont_loss = cont_loss / step_norm
            kin_loss = kin_loss / (1.0 + step_norm)

            vl_lat1, vl_lat2 = phys_model.predict_value_logits(h_0.detach())
            v_lat_loss = v_dist.ce_from_probs(vl_lat1, p_v_lat_tgt) + v_dist.ce_from_probs(vl_lat2, p_v_lat_tgt)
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
                    kin_loss_last = kin_loss.detach()
                    lat_loss_last = lat_loss.detach()
                    rew_loss_last = rew_loss.detach()
            nn.utils.clip_grad_norm_(all_phys_sysid_params, cfg.max_grad_norm, foreach=True)
            phys_opt.step()

            with torch.no_grad():
                if not is_markov_only:
                    torch._foreach_lerp_(sysid_tp_t, sysid_p_t, cfg.tau)
                torch._foreach_lerp_(p_enc_tp_t, p_enc_p_t, cfg.tau)

            # ------------------------------------------------------------------
            # 3. Actor Update (Vector Action Gradient vs Score-Function PG Knockout)
            # ------------------------------------------------------------------
            for p in frozen_for_actor:
                p.requires_grad_(False)

            x_actor = x_0_ctrl.detach()
            pi_stoch, pi_det, mean_lp_reparam, mean_lp_score, lstd = actor.sample_with_centerline(x_actor)
            alpha_val = log_alpha.exp().detach()

            if is_score_pg:
                assert dueling_critic is not None
                with torch.no_grad():
                    a_s_det = pi_stoch.detach()
                    a_d_det = pi_det.detach()
                    s_a_now = torch.clamp(s_a_ema, min=cfg.min_adv_scale)
                    adv_dir = dueling_critic.centered_advantage_raw(
                        x_actor, a_s_det, a_d_det, adv_dist, s_a_now
                    )
                    if eff_phys_blend > 0.0:
                        h_ens = h_0.detach().unsqueeze(0).expand(M, -1, -1)
                        h_2b = torch.cat([h_ens, h_ens], dim=1)
                        a_2b_det = torch.cat([a_s_det, a_d_det], dim=0)
                        jp_2b, dis_2b = eval_3step_physics_rollout(h_2b, a_2b_det)
                        jp_s, jp_d = torch.chunk(jp_2b, 2, dim=0)
                        dis_s, _ = torch.chunk(dis_2b, 2, dim=0)
                        adv_tot = (1.0 - eff_phys_blend) * adv_dir + eff_phys_blend * (jp_s - jp_d)
                        disagree = dis_s
                    else:
                        adv_tot = adv_dir
                        disagree = torch.zeros_like(adv_dir)
                    s_actor = torch.clamp(
                        torch.maximum(adv_tot.std(), 0.25 * s_a_now), min=cfg.min_adv_scale
                    )
                    adv_norm = torch.clamp((adv_tot - adv_tot.mean()) / (s_actor + 1e-5), -3.0, 3.0)

                # Pure 0th-order Score-Function Policy Gradient + identical entropy regularizer
                actor_loss = -(mean_lp_score * adv_norm - alpha_val * mean_lp_reparam).mean()
            elif is_1step_mse:
                assert mse_critic is not None
                x_2b = torch.cat([x_actor, x_actor], dim=0)
                a_2b = torch.cat([pi_stoch, pi_det], dim=0)
                q_2b = mse_critic.actor_value(x_2b, a_2b)
                q_s, q_d = torch.chunk(q_2b, 2, dim=0)
                w_det = float(cfg.det_centerline_weight)
                j_comb = (1.0 - w_det) * q_s + w_det * q_d
                disagree = torch.zeros_like(j_comb)
                with torch.no_grad():
                    jd = j_comb.detach()
                    sj, _ = torch.sort(jd)
                    b_sp = torch.clamp(torch.maximum(sj[idx95] - sj[idx05], 2.0 * jd.std()), min=0.05)
                    state_span_ema.mul_(ema_decay).add_((1.0 - ema_decay) * b_sp)
                    s_actor = torch.clamp(state_span_ema, min=0.05)
                actor_loss = -((j_comb / s_actor) - alpha_val * mean_lp_reparam).mean()
            else:
                assert dueling_critic is not None
                s_a_now = torch.clamp(s_a_ema, min=cfg.min_adv_scale)
                a_ref_frozen = pi_det.detach()
                w_det = float(cfg.det_centerline_weight)

                # Fused [2*B] Dueling Advantage + 3-Step Physics Advantage in raw return units,
                # zero-centered pointwise at pi_det(x) (ZERO cross-state value-span dilution!)
                x_2b = torch.cat([x_actor, x_actor], dim=0)
                a_2b = torch.cat([pi_stoch, pi_det], dim=0)
                aref_2b = torch.cat([a_ref_frozen, a_ref_frozen], dim=0)
                adv_dir_2b = s_a_now * dueling_critic.centered_advantage_unit(
                    x_2b, a_2b, aref_2b, adv_dist
                )

                if eff_phys_blend > 0.0:
                    h_ens = h_0.detach().unsqueeze(0).expand(M, -1, -1)
                    h_2b = torch.cat([h_ens, h_ens], dim=1)
                    j_phys_2b, disagree_2b = eval_3step_physics_rollout(h_2b, a_2b)
                    jp_s, jp_d = torch.chunk(j_phys_2b, 2, dim=0)
                    jp_ref = jp_d.detach()
                    adv_phys_2b = torch.cat([jp_s - jp_ref, jp_d - jp_ref], dim=0)
                    j_blend_2b = (1.0 - eff_phys_blend) * adv_dir_2b + eff_phys_blend * adv_phys_2b
                    dis_s, dis_d = torch.chunk(disagree_2b, 2, dim=0)
                    disagree = (1.0 - w_det) * dis_s + w_det * dis_d
                else:
                    j_blend_2b = adv_dir_2b
                    disagree = torch.zeros((B,), dtype=torch.float32, device=device)

                j_stoch, j_det_c = torch.chunk(j_blend_2b, 2, dim=0)
                j_comb_raw = (1.0 - w_det) * j_stoch + w_det * j_det_c

                with torch.no_grad():
                    js_abs = j_stoch.detach().abs()
                    s_js, _ = torch.sort(js_abs)
                    p90_js = s_js[idx90]
                    act_scale_batch = torch.clamp(
                        torch.maximum(
                            torch.maximum(cfg.actor_sa_mult * s_a_now, cfg.actor_sa_mult * p90_js),
                            cfg.actor_span_floor_frac * state_span_ema,
                        ),
                        min=cfg.min_actor_scale,
                    )
                    act_scale_ema.mul_(ema_decay).add_((1.0 - ema_decay) * act_scale_batch)
                    s_actor = torch.clamp(act_scale_ema, min=cfg.min_actor_scale)

                actor_obj = (j_comb_raw / s_actor) - cfg.beta_unc * disagree - alpha_val * mean_lp_reparam
                actor_loss = -actor_obj.mean()

            actor_opt.zero_grad(set_to_none=False)
            actor_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    a_gn_t = _grad_norm_tensor(actor_params)
            nn.utils.clip_grad_norm_(
                actor_params, 1.0 if is_score_pg else cfg.max_grad_norm, foreach=True
            )
            actor_opt.step()

            with torch.no_grad():
                torch._foreach_lerp_(actor_ema_p_t, actor_p_t, cfg.actor_ema_tau)

            for p in frozen_for_actor:
                p.requires_grad_(True)

            alpha_loss = -(log_alpha * (mean_lp_reparam.detach().mean() + target_entropy_per_dim))
            alpha_opt.zero_grad(set_to_none=False)
            alpha_loss.backward()
            alpha_opt.step()
            with torch.no_grad():
                log_alpha.clamp_(math.log(1e-4), math.log(0.25))

        with torch.no_grad():
            diag_buf[0] = u_loss.detach()
            diag_buf[1] = kin_loss_last
            diag_buf[2] = lat_loss_last
            diag_buf[3] = rew_loss_last
            diag_buf[4] = v_pred_mean.mean()
            diag_buf[5] = (v_pred_mean - y_ref).abs().mean()
            diag_buf[6] = w50_mean_t
            diag_buf[7] = s_a_ema.detach()
            diag_buf[8] = s_actor.detach()
            diag_buf[9] = disagree.detach().mean()
            diag_buf[10] = log_alpha.exp().detach().squeeze(0)
            diag_buf[11] = lstd.detach().mean()
            diag_buf[12] = u_gn_t
            diag_buf[13] = p_gn_t
            diag_buf[14] = a_gn_t
            diag_buf[15] = adv_loss_val.detach()

    learner_graph: Optional[torch.cuda.CUDAGraph] = None

    def capture_learner_graph() -> torch.cuda.CUDAGraph:
        for p in all_phys_sysid_params + u_params + actor_params + [log_alpha]:
            if p.grad is None:
                p.grad = torch.zeros_like(p)

        run_learner_cycle()
        with torch.no_grad():
            ema_decay.fill_(0.99)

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

    # CPU collection mirror synced once every `update_every_env_steps` (zero per-step CUDA context switches!)
    sysid_cpu = copy.deepcopy(sysid_enc).to("cpu").eval()
    actor_cpu = copy.deepcopy(actor).to("cpu").eval()
    for p in list(sysid_cpu.parameters()) + list(actor_cpu.parameters()):
        p.requires_grad_(False)
    gpu_collect_p = tuple(actor.parameters()) if is_markov_only else (tuple(sysid_enc.parameters()) + tuple(actor.parameters()))
    cpu_collect_p = tuple(actor_cpu.parameters()) if is_markov_only else (tuple(sysid_cpu.parameters()) + tuple(actor_cpu.parameters()))

    def sync_collect_weights_to_cpu() -> None:
        with torch.no_grad():
            flat_cpu = torch.cat([p.detach().reshape(-1) for p in gpu_collect_p]).cpu()
            off = 0
            for p_c in cpu_collect_p:
                n = p_c.numel()
                p_c.data.copy_(flat_cpu[off : off + n].view_as(p_c))
                off += n

    # Initialize vectorized training environments
    obs = np.stack([e.reset(seed=seed * 10_000 + 1 + i * 997)[0] for i, e in enumerate(envs)], axis=0)
    obs_rms.update(obs)
    sync_rms_to_gpu()
    obs_mean_np = obs_rms.mean.astype(np.float32).copy()
    obs_inv_std_np = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
    delta_inv_rms_np = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).copy()

    obs_win = np.repeat(obs[:, None, :], W, axis=1).astype(np.float32)
    act_win = np.zeros((N_envs, W - 1, act_dim), dtype=np.float32)
    rng = np.random.default_rng(seed * 7919 + 31)

    ar_rhos = np.linspace(eff_rho_min, eff_rho_max, N_envs, dtype=np.float32)[:, None]
    ar_innovs = np.sqrt(np.maximum(1.0 - ar_rhos * ar_rhos, 0.0)).astype(np.float32)
    ar_noise = rng.standard_normal((N_envs, act_dim)).astype(np.float32)

    t_start = time.perf_counter()
    checkpoints: List[Dict[str, Any]] = []

    eval_actor0 = build_pchd_v2_cpu_eval_actor(
        sysid_enc, actor_ema, obs_rms, delta_rms, obs_dim, act_dim, W,
        cfg.obs_clip, cfg.delta_clip, markov_only=is_markov_only,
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
            f"Htarg={target_entropy_per_dim:.3f} t={ckpt0['wall_time_sec']:.1f}s",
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
    z_zero_cpu = torch.zeros((N_envs, cfg.sysid_dim), dtype=torch.float32)

    obs_rms_staging: List[np.ndarray] = []
    delta_rms_staging: List[np.ndarray] = []
    rms_dirty_for_gpu = False

    while env_steps < budget_steps:
        ar_noise = (
            ar_rhos * ar_noise
            + ar_innovs * rng.standard_normal((N_envs, act_dim)).astype(np.float32)
        )
        if env_steps < cfg.warmup_steps:
            if is_iid_noise:
                actions = rng.uniform(-1.0, 1.0, size=(N_envs, act_dim)).astype(np.float32)
            else:
                actions = np.tanh(1.15 * ar_noise).astype(np.float32)
            expl_dev_step = warm_expl_dev
        else:
            with torch.no_grad():
                no_np = np.clip((obs_win[:, -1] - obs_mean_np) * obs_inv_std_np, -cfg.obs_clip, cfg.obs_clip)
                nd_np = np.clip((obs_win[:, 1:] - obs_win[:, :-1]) * delta_inv_rms_np, -cfg.delta_clip, cfg.delta_clip)
                no_cur_c = torch.from_numpy(no_np)
                nd_7_c = torch.from_numpy(nd_np)
                aw_c = torch.from_numpy(act_win)
                if is_markov_only:
                    x_c = torch.cat(
                        [
                            no_cur_c,
                            torch.zeros_like(no_cur_c),
                            torch.zeros_like(aw_c[:, -1]),
                            torch.zeros_like(aw_c[:, -2]),
                            z_zero_cpu,
                        ],
                        dim=-1,
                    )
                else:
                    z_sys_c = sysid_cpu.forward_single(nd_7_c, aw_c)
                    x_c = torch.cat([no_cur_c, nd_7_c[:, -1], aw_c[:, -1], aw_c[:, -2], z_sys_c], dim=-1)
                mean_c, lstd_c = actor_cpu(x_c)
                det_c = torch.tanh(mean_c)
                std_c = lstd_c.exp()
                if eff_min_expl_std > 0.0:
                    std_c = torch.clamp(std_c, min=eff_min_expl_std)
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
                        ema_decay.fill_(0.99)
                run_learner_cycle()

            total_u_grad_steps += cfg.iters_per_update
            total_actor_grad_steps += cfg.iters_per_update
            if (env_steps % 64 == 0) or (total_u_grad_steps <= cfg.iters_per_update):
                sync_collect_weights_to_cpu()

        if (env_steps % eval_interval == 0) or (env_steps == budget_steps):
            diag_cpu = diag_buf.detach().cpu().numpy()
            if not np.all(np.isfinite(diag_cpu)):
                nan_detected = True
                raise FloatingPointError(
                    f"NaN/Inf detected in {cfg.algo_name} diagnostics at step {env_steps}: {diag_cpu}"
                )

            eval_actor = build_pchd_v2_cpu_eval_actor(
                sysid_enc, actor_ema, obs_rms, delta_rms, obs_dim, act_dim, W,
                cfg.obs_clip, cfg.delta_clip, markov_only=is_markov_only,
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
                "adv_loss": float(diag_cpu[15]),
                "phys_kin_loss": float(diag_cpu[1]),
                "phys_lat_loss": float(diag_cpu[2]),
                "phys_rew_loss": float(diag_cpu[3]),
                "v_mean": float(diag_cpu[4]),
                "v_err_ref": float(diag_cpu[5]),
                "w50_eff": float(diag_cpu[6]),
                "s_a": float(diag_cpu[7]),
                "s_actor": float(diag_cpu[8]),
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
                    f"V={diag_cpu[4]:.1f} SA={diag_cpu[7]:.2f} Sact={diag_cpu[8]:.2f} w50={diag_cpu[6]:.2f} "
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
                        "target_entropy_per_dim": target_entropy_per_dim,
                        "effective_u_utd": float(cfg.iters_per_update) / float(cfg.update_every_env_steps),
                        "effective_actor_utd": float(cfg.iters_per_update) / float(cfg.update_every_env_steps),
                    },
                    extra_metrics={
                        "total_u_grad_steps": int(total_u_grad_steps),
                        "total_actor_grad_steps": int(total_actor_grad_steps),
                        "nan_detected": nan_detected,
                        "final_sps": sps,
                        "final_v_mean": float(diag_cpu[4]),
                        "final_s_a": float(diag_cpu[7]),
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
                "effective_u_utd": float(cfg.iters_per_update) / float(cfg.update_every_env_steps),
                "effective_actor_utd": float(cfg.iters_per_update) / float(cfg.update_every_env_steps),
            },
            extra_metrics={
                "total_u_grad_steps": int(total_u_grad_steps),
                "total_actor_grad_steps": int(total_actor_grad_steps),
                "nan_detected": nan_detected,
                "final_sps": float(budget_steps / max(total_wall, 1e-6)),
                "final_v_mean": float(checkpoints[-1].get("v_mean", 0.0)),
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
    parser = argparse.ArgumentParser(description="Run PCHD-v2 and Controlled Necessity Knockouts.")
    parser.add_argument("--task_id", type=str, required=True, help="Task ID(s) comma-separated, 'core', or 'all'")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="Seeds to run sequentially")
    parser.add_argument("--algo_name", type=str, default="pchd_v2", help="Result directory name under results/")
    parser.add_argument("--ablation", type=str, default="none", choices=list(VALID_ABLATIONS))
    parser.add_argument("--max_steps", type=int, default=None, help="Optional step override ONLY for smoke tests")
    parser.add_argument("--eval_interval", type=int, default=None, help="Optional eval interval override")
    parser.add_argument("--warmup_steps", type=int, default=4000, help="Warmup steps")
    parser.add_argument("--no_save", action="store_true", help="Do not write JSON result file")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing JSON result file")
    parser.add_argument("--no_cuda_graph", action="store_true", help="Disable CUDAGraph capture")
    parser.add_argument("--results_root", type=str, default=str(RESULTS_ROOT))
    args = parser.parse_args()

    cfg = PCHDv2Config(
        algo_name=str(args.algo_name),
        ablation=str(args.ablation),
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
            train_pchd_v2(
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
