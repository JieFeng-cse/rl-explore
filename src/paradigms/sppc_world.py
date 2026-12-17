"""
Smooth Predictive Pathwise & Multi-Horizon Distributional Control (SPPC-World).

Challenges four core orthodoxies of Deep Reinforcement Learning with ONE unified,
task-agnostic architecture and fixed hyperparameter set across all 8 benchmark tasks:

1. Challenge Markov Input & Raw History Concatenation:
   - Kinematic Finite-Difference + Detached Causal System-ID Bottleneck:
     `x_t = concat(norm_o_t, norm_delta_o_t, a_{t-1}, z_sys_t)`
     where `norm_delta_o_t` standardizes within-episode finite-difference velocity
     without mean shifting (0 motion -> 0.0), and `z_sys_t in R^32` (SphereNorm)
     compresses the 7-step causal `(norm_delta_o, act)` cause-effect window via
     parallel causal Conv1d trained STRICTLY on multi-step forward physics, reward,
     and continuation prediction (detached from policy and value losses).

2. Challenge Unstructured MLP Policy & White-Noise Jitter:
   - Locally-Linear Feedback + Bilinear SwiGLU-SimBa Residual Policy:
     `u(z) = W_lin * z + W_nl * BilinearSimBa(z)` combining first-order LQR/PD
     feedback around hyperspherical latent state `z` with multiplicative gated
     nonlinear control residuals, paired with temporally coherent AR(1) exploration
     noise during environment interaction and a Polyak EMA policy (`actor_ema`)
     for stationary target bootstrapping & deterministic control evaluation.

3. Challenge 1-Step Bellman MSE Bootstrapping:
   - Twin Multi-Horizon (H=5, N=50, N_real=250) Exact-Expectation SymExp Categorical
     Distributional Action-Value Estimator `U(z, a)`:
     * Eliminates Jensen's inequality collapse (`symexp(E[symlog(R)])` << `E[R]`) on
       sparse/delayed/bimodal rewards via exact expectation decoding over symexp-spaced
       atoms `sum_i p_i * symexp(b_i)`.
     * Bridges 50-step delayed rewards (`hopper_delayed50`) in ONE single jump
       (contraction factor gamma^50 = 0.605 -> max bootstrap amplification 2.5x vs
       100x in 1-step TD), anchored by upper-expectile long-horizon & 250-step
       realized-return targets so stale exploratory mistakes do not drag down value
       while hallucinated Q-explosion (`mw_peg_insert`) is impossible.

4. Challenge Score-Function Policy Gradient:
   - Pure First-Order Vector Pathwise Gradients through an M=3 Batched SimBa Ensemble
     World Model (`latent dynamics + distributional step reward + continuation prob`):
     * Common-random-number M=3 stochastic H_plan=5 compound lambda-return rollout
       isolating pure epistemic dynamics disagreement `-beta_unc * Var_m(z)` without
       action-noise conflation.
     * Coupled Deterministic-Centerline H_det=2 pathwise rollout (`0.30` weight) +
       temporal action-slew smoothness penalty `-beta_slew * ||a_{k+1} - a_k||^2`,
       directly stabilizing the deterministic evaluation trajectory `tanh(u_mean(z))`
       against high-DoF bipedal gait bifurcations.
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
class SPPCWorldConfig:
    algo_name: str = "sppc_world"
    history_len: int = 8  # W=8 observations -> 7 causal (delta_o, act) transitions
    sysid_dim: int = 32
    sysid_hidden: int = 128
    latent_dim: int = 256
    hidden_dim: int = 256
    num_blocks: int = 2
    ensemble_size: int = 3

    # World model & pathwise planning horizons
    wm_horizon: int = 5
    plan_horizon: int = 5
    det_horizon: int = 2
    det_centerline_weight: float = 0.30
    plan_lambda: float = 0.65
    horizon_grad_decay: float = 0.85
    beta_unc: float = 0.25
    slew_penalty: float = 0.02

    # Multi-horizon distributional credit assignment (eliminating 1-step MSE TD)
    gamma: float = 0.99
    medium_horizon: int = 50
    real_horizon: int = 250
    expectile_50: float = 0.70
    expectile_real: float = 0.75
    w_short: float = 0.40
    w_med: float = 0.40
    w_real: float = 0.20
    num_bins: int = 101
    vmin_symlog: float = -10.0
    vmax_symlog: float = 10.0
    target_smooth_eps: float = 0.08

    # Optimization & collection throughput
    lr: float = 3e-4
    encoder_lr_scale: float = 0.4
    actor_lr_end_scale: float = 0.33
    tau: float = 0.01
    actor_ema_tau: float = 0.005
    max_grad_norm: float = 5.0
    batch_size: int = 256
    num_envs: int = 8
    collect_steps_per_env: int = 4  # 32 env steps per collection chunk
    macro_blocks_per_chunk: int = 2  # each macro-block = 2 WM+U steps + 1 dual-rollout Actor step
    warmup_steps: int = 4_000
    recent_window_per_env: int = 8_000
    recent_batch_frac: float = 0.5
    use_cuda_graph: bool = True

    # Policy & coherent exploration
    ar1_rho: float = 0.65
    log_std_min: float = -5.0
    log_std_max: float = -0.15
    target_entropy_per_dim: float = -0.55
    init_alpha: float = 2e-3
    obs_clip: float = 10.0
    eval_episodes: int = 16


def sphere_norm_fixed(x: torch.Tensor, radius: float, eps: float = 1e-8) -> torch.Tensor:
    """Project onto hypersphere of fixed `radius = sqrt(D)` without dynamic TracerWarning."""
    return x * (radius / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + eps))


def scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Identity in forward pass; multiplies backward Jacobian by `scale`."""
    if scale == 1.0:
        return x
    return x * scale + x.detach() * (1.0 - scale)


class ExactSymExpCategorical(nn.Module):
    """
    Scale-invariant categorical distribution over symexp-spaced atoms v_i = symexp(b_i).

    Eliminates Jensen's inequality collapse (`symexp(E[symlog(R)])` << `E[R]`) on
    multi-modal sparse/delayed rewards by placing atoms exponentially across [-22025, +22025],
    interpolating linearly in raw value space between bracketing atoms, and decoding via
    exact linearity of expectation: `sum_i softmax(logits)_i * v_i == E[X]`.
    """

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
        vmin_val = self.atom_values[0]
        vmax_val = self.atom_values[-1]
        t_clamped = torch.clamp(target, vmin_val, vmax_val)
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
    """
    Parallel Causal Conv1d encoder over 7-step `(norm_delta_obs, act)` transition pairs.
    Receptive field is strictly 1 + 3 + 3 = 7 transitions, so any sequence length L >= 7
    produces exact window encodings for indices [6 .. L-1] in a single parallel call.
    """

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


class KinematicStateEncoder(nn.Module):
    """Maps `x_t = concat(norm_o_t, norm_delta_o_t, prev_act, z_sys_t)` onto hyperspherical latent `z_t`."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        sysid_dim: int = 32,
        hidden_dim: int = 256,
        latent_dim: int = 256,
        num_blocks: int = 2,
    ):
        super().__init__()
        self.sphere_radius = math.sqrt(float(latent_dim))
        in_dim = 2 * obs_dim + act_dim + sysid_dim
        self.trunk = SimBaTrunk(in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.proj = nn.Linear(hidden_dim, latent_dim)
        nn.init.orthogonal_(self.proj.weight, gain=1.0)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        norm_o: torch.Tensor,
        norm_delta_o: torch.Tensor,
        prev_act: torch.Tensor,
        z_sys: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([norm_o, norm_delta_o, prev_act, z_sys], dim=-1)
        return sphere_norm_fixed(self.proj(self.trunk(x)), self.sphere_radius)


class BatchedEnsembleLinear(nn.Module):
    """Vectorized M-member linear layer executing via single cuBLAS `torch.baddbmm`."""

    def __init__(self, ensemble_size: int, in_dim: int, out_dim: int, gain: float = 1.0, init_bias: float = 0.0):
        super().__init__()
        self.ensemble_size = int(ensemble_size)
        self.weight = nn.Parameter(torch.empty(ensemble_size, in_dim, out_dim))
        self.bias = nn.Parameter(torch.full((ensemble_size, 1, out_dim), float(init_bias)))
        for m in range(ensemble_size):
            w = torch.empty(out_dim, in_dim)
            nn.init.orthogonal_(w, gain=gain)
            self.weight.data[m].copy_(w.t())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, x, self.weight)


class EnsembleLayerNorm(nn.Module):
    """Per-head affine LayerNorm on `[M, B, D]`."""

    def __init__(self, ensemble_size: int, dim: int):
        super().__init__()
        self.dim = int(dim)
        self.weight = nn.Parameter(torch.ones(ensemble_size, 1, dim))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = F.layer_norm(x, (self.dim,))
        return normed * self.weight + self.bias


class BatchedEnsembleSimBaBlock(nn.Module):
    """Vectorized M-member SimBa residual block."""

    def __init__(self, ensemble_size: int, hidden_dim: int, expansion: int = 2):
        super().__init__()
        self.norm = EnsembleLayerNorm(ensemble_size, hidden_dim)
        self.fc1 = BatchedEnsembleLinear(ensemble_size, hidden_dim, hidden_dim * expansion, gain=math.sqrt(2.0))
        self.fc2 = BatchedEnsembleLinear(ensemble_size, hidden_dim * expansion, hidden_dim, gain=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm(x)))
        return x + self.fc2(h)


class SmoothEnsembleWorldModel(nn.Module):
    """
    M=3 Smooth SimBa Ensemble World Model predicting:
      - Next hyperspherical latent state: z_{t+1}^{(m)} = sphere_norm(z_t + delta_z^{(m)})
      - Step reward distribution logits (`ExactSymExpCategorical`)
      - Step continuation logit (`sigmoid -> 1 - P(terminated)`)
      - Shared kinematic decoder `[norm_o_{t+1}, norm_delta_o_{t+1}]` preventing latent collapse
    """

    def __init__(
        self,
        latent_dim: int,
        act_dim: int,
        obs_dim: int,
        ensemble_size: int = 3,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        num_bins: int = 101,
    ):
        super().__init__()
        self.ensemble_size = int(ensemble_size)
        self.sphere_radius = math.sqrt(float(latent_dim))
        self.in_proj = BatchedEnsembleLinear(ensemble_size, latent_dim + act_dim, hidden_dim, gain=math.sqrt(2.0))
        self.blocks = nn.ModuleList(
            [BatchedEnsembleSimBaBlock(ensemble_size, hidden_dim) for _ in range(num_blocks)]
        )
        self.out_norm = EnsembleLayerNorm(ensemble_size, hidden_dim)

        self.delta_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, latent_dim, gain=0.1)
        self.rew_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, num_bins, gain=0.01)
        self.cont_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, 1, gain=0.1, init_bias=3.0)

        self.kin_decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * obs_dim),
        )

    def step(self, z: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        za = torch.cat([z, a], dim=-1)
        h = self.in_proj(za)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        delta_z = self.delta_head(h)
        z_next = sphere_norm_fixed(z + delta_z, self.sphere_radius)
        rew_logits = self.rew_head(h)
        cont_logits = self.cont_head(h).squeeze(-1)
        return z_next, rew_logits, cont_logits

    def decode_kinematics(self, z: torch.Tensor) -> torch.Tensor:
        return self.kin_decoder(z)


class TwinDistributionalActionValue(nn.Module):
    """
    Twin Multi-Horizon Categorical Distributional Action-Value Estimator U_1(z, a), U_2(z, a).
    """

    def __init__(
        self,
        latent_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        num_bins: int = 101,
    ):
        super().__init__()
        in_dim = latent_dim + act_dim
        self.trunk1 = SimBaTrunk(in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.head1 = nn.Linear(hidden_dim, num_bins)
        self.trunk2 = SimBaTrunk(in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.head2 = nn.Linear(hidden_dim, num_bins)

        nn.init.orthogonal_(self.head1.weight, gain=0.01)
        nn.init.zeros_(self.head1.bias)
        nn.init.orthogonal_(self.head2.weight, gain=0.01)
        nn.init.zeros_(self.head2.bias)

    def forward_logits(self, z: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = z.shape[:-1]
        za = torch.cat([z, a], dim=-1).reshape(-1, z.shape[-1] + a.shape[-1])
        l1 = self.head1(self.trunk1(za)).reshape(*orig_shape, -1)
        l2 = self.head2(self.trunk2(za)).reshape(*orig_shape, -1)
        return l1, l2

    def conservative_value(
        self,
        z: torch.Tensor,
        a: torch.Tensor,
        dist: ExactSymExpCategorical,
        min_weight: float = 0.85,
    ) -> torch.Tensor:
        l1, l2 = self.forward_logits(z, a)
        u1 = dist.decode(l1)
        u2 = dist.decode(l2)
        return min_weight * torch.minimum(u1, u2) + (1.0 - min_weight) * 0.5 * (u1 + u2)


class BilinearSimBaBlock(nn.Module):
    """Multiplicative SwiGLU / Bilinear Gated Residual LayerNorm block."""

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
    """
    Physics-Structured Locally-Linear Feedback + Bilinear Residual Policy:
      u_mean(z) = W_lin * z + W_nl * BilinearSimBa(z)
    """

    def __init__(
        self,
        latent_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
    ):
        super().__init__()
        self.act_dim = int(act_dim)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        self.fc_lin = nn.Linear(latent_dim, act_dim)
        self.in_proj = nn.Linear(latent_dim, hidden_dim)
        self.blocks = nn.ModuleList([BilinearSimBaBlock(hidden_dim) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.fc_nl_mean = nn.Linear(hidden_dim, act_dim)
        self.fc_log_std = nn.Linear(hidden_dim, act_dim)

        nn.init.orthogonal_(self.fc_lin.weight, gain=0.02)
        nn.init.zeros_(self.fc_lin.bias)
        nn.init.orthogonal_(self.in_proj.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.in_proj.bias)
        nn.init.orthogonal_(self.fc_nl_mean.weight, gain=0.01)
        nn.init.zeros_(self.fc_nl_mean.bias)
        nn.init.orthogonal_(self.fc_log_std.weight, gain=0.01)
        nn.init.constant_(self.fc_log_std.bias, -0.3)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(z)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        mean = self.fc_lin(z) + self.fc_nl_mean(h)
        log_std = torch.clamp(self.fc_log_std(h), self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(
        self, z: torch.Tensor, custom_noise: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(z)
        std = log_std.exp()
        eps = torch.randn_like(mean) if custom_noise is None else custom_noise
        u = mean + eps * std
        action = torch.tanh(u)
        log_prob_u = -0.5 * (eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        mean_log_prob = (log_prob_u - log_det_jac).mean(dim=-1)
        return action, mean_log_prob, log_std

    def deterministic_action(self, z: torch.Tensor) -> torch.Tensor:
        """Differentiable deterministic centerline action `tanh(u_mean(z))`."""
        mean, _ = self.forward(z)
        return torch.tanh(mean)

    @torch.no_grad()
    def act_deterministic(self, z: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(z)
        return torch.tanh(mean)


class GPUTrajectoryBuffer:
    """
    Contiguous CUDAGraph-safe GPU-resident per-environment trajectory buffer supporting O(1)
    vectorized sampling of causal windows, H_wm rollouts, and exact multi-horizon returns.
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        boot_obs, boot_act = self._extract_after_window(env_idx, last_q, s, W)
        return disc_rew_sum, boot_discount, boot_obs, boot_act

    def sample_batch(
        self,
        batch_size: int,
        W: int,
        H_wm: int,
        N_med: int,
        N_real: int,
        recent_frac: float = 0.5,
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

        r_short, disc_short, bobs_short, bact_short = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, H_wm, W
        )
        r_med, disc_med, bobs_med, bact_med = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, N_med, W
        )
        r_real, disc_real, bobs_real, bact_real = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, N_real, W
        )

        return {
            "seq_obs": seq_obs,
            "seq_act": seq_act,
            "valid_wm": valid_wm,
            "fut_rew": fut_rew,
            "fut_term": fut_term,
            "r_short": r_short,
            "disc_short": disc_short,
            "bobs_short": bobs_short,
            "bact_short": bact_short,
            "r_med": r_med,
            "disc_med": disc_med,
            "bobs_med": bobs_med,
            "bact_med": bact_med,
            "r_real": r_real,
            "disc_real": disc_real,
            "bobs_real": bobs_real,
            "bact_real": bact_real,
        }


class _CombinedCPUEvalModule(nn.Module):
    """Fused deterministic forward module traced with TorchScript for ultra-fast CPU single-env eval."""

    def __init__(
        self,
        sysid: CausalSysIDEncoder,
        senc: KinematicStateEncoder,
        actor: LocallyLinearBilinearActor,
    ):
        super().__init__()
        self.sysid = sysid
        self.senc = senc
        self.actor = actor

    def forward(
        self,
        norm_delta_7: torch.Tensor,
        hist_act_7: torch.Tensor,
        norm_o_cur: torch.Tensor,
    ) -> torch.Tensor:
        z_sys = self.sysid.forward_single(norm_delta_7, hist_act_7)
        z = self.senc(norm_o_cur, norm_delta_7[:, -1], hist_act_7[:, -1], z_sys)
        mean, _ = self.actor(z)
        return torch.tanh(mean)


def build_sppc_cpu_eval_actor(
    sysid_enc: CausalSysIDEncoder,
    state_enc: KinematicStateEncoder,
    eval_policy: LocallyLinearBilinearActor,
    obs_rms: RunningMeanStd,
    delta_rms: RunningMeanStd,
    obs_dim: int,
    act_dim: int,
    history_len: int,
) -> EvalActor:
    """Create a TorchScript-traced CPU deterministic EvalActor snapshot without mutating learner state."""
    cpu_dev = torch.device("cpu")
    combined = _CombinedCPUEvalModule(
        copy.deepcopy(sysid_enc).to(cpu_dev).eval(),
        copy.deepcopy(state_enc).to(cpu_dev).eval(),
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


def train_sppc_world(
    task_id: str,
    seed: int = 0,
    cfg: SPPCWorldConfig = SPPCWorldConfig(),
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

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    delta_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)

    obs_mean_gpu = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
    obs_inv_std_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    delta_inv_std_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)

    def sync_rms_to_gpu() -> None:
        obs_mean_gpu.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32))
        obs_inv_std_gpu.copy_(
            torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=device) + 1e-8)
        )
        delta_inv_std_gpu.copy_(
            torch.rsqrt(torch.as_tensor(delta_rms.var, dtype=torch.float32, device=device) + 1e-6)
        )

    def norm_obs_torch(raw_o: torch.Tensor) -> torch.Tensor:
        return torch.clamp((raw_o - obs_mean_gpu) * obs_inv_std_gpu, -cfg.obs_clip, cfg.obs_clip)

    def norm_delta_torch(raw_d: torch.Tensor) -> torch.Tensor:
        return torch.clamp(raw_d * delta_inv_std_gpu, -cfg.obs_clip, cfg.obs_clip)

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
    state_enc = KinematicStateEncoder(
        obs_dim=obs_dim,
        act_dim=act_dim,
        sysid_dim=cfg.sysid_dim,
        hidden_dim=cfg.hidden_dim,
        latent_dim=cfg.latent_dim,
        num_blocks=cfg.num_blocks,
    ).to(device)

    sysid_targ = copy.deepcopy(sysid_enc).to(device)
    state_targ = copy.deepcopy(state_enc).to(device)
    for p in sysid_targ.parameters():
        p.requires_grad_(False)
    for p in state_targ.parameters():
        p.requires_grad_(False)

    world_model = SmoothEnsembleWorldModel(
        latent_dim=cfg.latent_dim,
        act_dim=act_dim,
        obs_dim=obs_dim,
        ensemble_size=cfg.ensemble_size,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
        num_bins=cfg.num_bins,
    ).to(device)

    value_u = TwinDistributionalActionValue(
        latent_dim=cfg.latent_dim,
        act_dim=act_dim,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
        num_bins=cfg.num_bins,
    ).to(device)
    value_u_targ = copy.deepcopy(value_u).to(device)
    for p in value_u_targ.parameters():
        p.requires_grad_(False)

    actor = LocallyLinearBilinearActor(
        latent_dim=cfg.latent_dim,
        act_dim=act_dim,
        hidden_dim=cfg.hidden_dim,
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

    enc_params = list(sysid_enc.parameters()) + list(state_enc.parameters())
    wm_params = list(world_model.parameters())
    u_params = list(value_u.parameters())
    all_wmu_params = enc_params + wm_params + u_params
    actor_params = list(actor.parameters())
    frozen_for_actor_params = wm_params + u_params

    # Dynamic CUDAGraph-safe 0-D device tensor for cosine actor LR schedule
    actor_lr_gpu = torch.tensor(cfg.lr, dtype=torch.float32, device=device)

    wm_u_opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": cfg.lr * cfg.encoder_lr_scale, "weight_decay": 1e-4},
            {"params": wm_params, "lr": cfg.lr, "weight_decay": 1e-4},
            {"params": u_params, "lr": cfg.lr, "weight_decay": 1e-4},
        ],
        capturable=use_graph,
        foreach=True,
    )
    actor_opt = torch.optim.AdamW(
        actor_params,
        lr=actor_lr_gpu if use_graph else cfg.lr,
        weight_decay=1e-5,
        capturable=use_graph,
        foreach=True,
    )
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.lr, capturable=use_graph, foreach=True)

    sysid_p_t = tuple(sysid_enc.parameters())
    sysid_tp_t = tuple(sysid_targ.parameters())
    senc_p_t = tuple(state_enc.parameters())
    senc_tp_t = tuple(state_targ.parameters())
    u_p_t = tuple(value_u.parameters())
    u_tp_t = tuple(value_u_targ.parameters())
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
    max_h = max(cfg.wm_horizon, cfg.medium_horizon, cfg.real_horizon)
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

    def encode_window_target(b_obs: torch.Tensor, b_act: torch.Tensor) -> torch.Tensor:
        no = norm_obs_torch(b_obs)
        nd = norm_delta_torch(b_obs[:, 1:] - b_obs[:, :-1])
        z_sys = sysid_targ.forward_single(nd, b_act)
        return state_targ(no[:, -1], nd[:, -1], b_act[:, -1], z_sys)

    ret_scale_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    ret_ema_decay = torch.tensor(0.0, dtype=torch.float32, device=device)
    diag_buf = torch.zeros((16,), dtype=torch.float32, device=device)
    # slots:
    # 0:wm_lat, 1:wm_kin, 2:wm_rew, 3:wm_cont, 4:u_loss, 5:u_mean, 6:u_err_50,
    # 7:g_lambda_mean, 8:ret_scale, 9:ens_disagreement, 10:alpha, 11:policy_log_std,
    # 12:wm_gn, 13:u_gn, 14:actor_gn, 15:slew_mean

    M = cfg.ensemble_size
    B = cfg.batch_size
    H_wm = cfg.wm_horizon
    H_plan = cfg.plan_horizon
    H_det = cfg.det_horizon
    w_det = float(cfg.det_centerline_weight)
    lam_p = cfg.plan_lambda
    idx05 = max(0, int(0.05 * (B - 1)))
    idx95 = min(B - 1, int(0.95 * (B - 1)))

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

    def run_macro_block() -> None:
        """
        Execute 2 WorldModel+DistributionalU gradient steps + 1 Coupled Stochastic/Centerline
        Multi-Step Pathwise Actor update + Polyak EMA policy update.
        """
        z_0_val_last = None
        for sub_i in range(2):
            batch = buffer.sample_batch(
                batch_size=B,
                W=W,
                H_wm=H_wm,
                N_med=cfg.medium_horizon,
                N_real=cfg.real_horizon,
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
            a_prev_0 = seq_act[:, W - 2]
            z_0_wm = state_enc(o_0, d_0, a_prev_0, z_sys_0)
            z_0_val = state_enc(o_0, d_0, a_prev_0, z_sys_0.detach())
            z_0_val_last = z_0_val

            with torch.no_grad():
                z_sys_targ_seq = sysid_targ.forward_sequence(norm_seq_d, seq_act)
                o_fut_targets = norm_seq_o[:, W : W + H_wm]
                d_fut_targets = norm_seq_d[:, W - 1 : W - 1 + H_wm]
                aprev_fut_targets = seq_act[:, W - 1 : W - 1 + H_wm]
                z_fut_targ = state_targ(
                    o_fut_targets, d_fut_targets, aprev_fut_targets, z_sys_targ_seq[:, 1:]
                )

                bobs_all = torch.cat(
                    [batch["bobs_short"], batch["bobs_med"], batch["bobs_real"]], dim=0
                )
                bact_all = torch.cat(
                    [batch["bact_short"], batch["bact_med"], batch["bact_real"]], dim=0
                )
                z_boot_all = encode_window_target(bobs_all, bact_all)
                # Stationary Polyak EMA policy for target multi-horizon bootstrapping
                a_boot_all, _, _ = actor_ema.sample(z_boot_all)
                v_boot_all = value_u_targ.conservative_value(
                    z_boot_all, a_boot_all, val_dist, min_weight=0.85
                )
                v_short, v_med, v_real = torch.chunk(v_boot_all, 3, dim=0)

                y_short = batch["r_short"] + batch["disc_short"] * v_short
                y_med = batch["r_med"] + batch["disc_med"] * v_med
                y_real = batch["r_real"] + batch["disc_real"] * v_real

            boot_w = torch.empty((M, B), dtype=torch.float32, device=device).exponential_(1.0)
            boot_w = boot_w / (boot_w.mean(dim=-1, keepdim=True) + 1e-8)

            kin_0_tgt = torch.cat([o_0, d_0], dim=-1)
            kin_loss = F.smooth_l1_loss(world_model.decode_kinematics(z_0_wm), kin_0_tgt)

            lat_loss = torch.zeros((), dtype=torch.float32, device=device)
            rew_loss = torch.zeros((), dtype=torch.float32, device=device)
            cont_loss = torch.zeros((), dtype=torch.float32, device=device)

            z_curr = z_0_wm.unsqueeze(0).expand(M, -1, -1)
            alive_mask = torch.ones((B,), dtype=torch.float32, device=device)
            wm_step_norm = 0.0

            for k in range(H_wm):
                step_w = 0.9 ** k
                wm_step_norm += step_w
                mask_k = valid_wm[:, k] * alive_mask
                mask_sum = mask_k.sum() + 1e-6
                w_mk = boot_w * mask_k.unsqueeze(0)

                a_k = seq_act[:, (W - 1) + k]
                a_k_ens = a_k.unsqueeze(0).expand(M, -1, -1)
                z_next, r_logits, c_logits = world_model.step(z_curr, a_k_ens)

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

                sq_lat = (z_next - z_fut_targ[:, k].unsqueeze(0)).pow(2).mean(dim=-1)
                lat_loss = lat_loss + step_w * (sq_lat * w_nt).sum() / (M * nt_sum)

                kin_k_tgt = torch.cat([o_fut_targets[:, k], d_fut_targets[:, k]], dim=-1)
                kin_pred = world_model.decode_kinematics(z_next)
                kin_err = F.smooth_l1_loss(
                    kin_pred, kin_k_tgt.unsqueeze(0).expand(M, -1, -1), reduction="none"
                ).mean(dim=-1)
                kin_loss = kin_loss + step_w * (kin_err * w_nt).sum() / (M * nt_sum)

                z_curr = z_next
                alive_mask = alive_mask * (1.0 - fut_term[:, k])

            lat_loss = lat_loss / wm_step_norm
            rew_loss = rew_loss / wm_step_norm
            cont_loss = cont_loss / wm_step_norm
            kin_loss = kin_loss / (1.0 + wm_step_norm)
            wm_total_loss = 2.0 * lat_loss + 1.0 * kin_loss + 1.0 * rew_loss + 0.5 * cont_loss

            a_0 = seq_act[:, W - 1]
            z_for_u = scale_grad(z_0_val, 0.15)
            u1_logits, u2_logits = value_u.forward_logits(z_for_u, a_0)

            with torch.no_grad():
                u_pred_now = 0.5 * (val_dist.decode(u1_logits) + val_dist.decode(u2_logits))
                w_50 = 2.0 * torch.where(
                    y_med >= u_pred_now,
                    torch.full_like(y_med, cfg.expectile_50),
                    torch.full_like(y_med, 1.0 - cfg.expectile_50),
                )
                w_250 = 2.0 * torch.where(
                    y_real >= u_pred_now,
                    torch.full_like(y_real, cfg.expectile_real),
                    torch.full_like(y_real, 1.0 - cfg.expectile_real),
                )

            u_loss_1 = (
                cfg.w_short * val_dist.loss(u1_logits, y_short)
                + cfg.w_med * val_dist.loss(u1_logits, y_med, weights=w_50)
                + cfg.w_real * val_dist.loss(u1_logits, y_real, weights=w_250)
            )
            u_loss_2 = (
                cfg.w_short * val_dist.loss(u2_logits, y_short)
                + cfg.w_med * val_dist.loss(u2_logits, y_med, weights=w_50)
                + cfg.w_real * val_dist.loss(u2_logits, y_real, weights=w_250)
            )
            u_total_loss = u_loss_1 + u_loss_2

            wm_u_opt.zero_grad(set_to_none=False)
            (wm_total_loss + u_total_loss).backward()
            if sub_i == 1:
                with torch.no_grad():
                    wm_gn_t = _grad_norm_tensor(enc_params + wm_params)
                    u_gn_t = _grad_norm_tensor(u_params)
            nn.utils.clip_grad_norm_(all_wmu_params, cfg.max_grad_norm, foreach=True)
            wm_u_opt.step()

            with torch.no_grad():
                torch._foreach_lerp_(sysid_tp_t, sysid_p_t, cfg.tau)
                torch._foreach_lerp_(senc_tp_t, senc_p_t, cfg.tau)
                torch._foreach_lerp_(u_tp_t, u_p_t, cfg.tau)

        # -------------------------------------------------------------------
        # Coupled Stochastic + Deterministic-Centerline Vector Pathwise Update
        # -------------------------------------------------------------------
        for p in frozen_for_actor_params:
            p.requires_grad_(False)

        assert z_0_val_last is not None
        z_start = z_0_val_last.detach()

        # Branch A: Common-Random-Number M=3 Stochastic H_plan Rollout
        # Sharing `xi_k` across the M=3 heads guarantees Var_m(z_next) measures 100% pure
        # epistemic dynamics disagreement without conflating action exploration spread!
        z_im = z_start.unsqueeze(0).expand(M, -1, -1)
        z_traj: List[torch.Tensor] = []
        a_traj: List[torch.Tensor] = []
        lp_traj: List[torch.Tensor] = []
        lstd_traj: List[torch.Tensor] = []
        r_pred_list: List[torch.Tensor] = []
        c_pred_list: List[torch.Tensor] = []
        unc_list: List[torch.Tensor] = []

        for k in range(H_plan):
            xi_k = torch.randn((1, B, act_dim), dtype=torch.float32, device=device).expand(M, -1, -1)
            a_k_im, lp_k_im, lstd_k_im = actor.sample(z_im, custom_noise=xi_k)
            z_traj.append(z_im)
            a_traj.append(a_k_im)
            lp_traj.append(lp_k_im)
            lstd_traj.append(lstd_k_im)

            z_in = scale_grad(z_im, cfg.horizon_grad_decay) if k > 0 else z_im
            z_next_im, r_log_im, c_log_im = world_model.step(z_in, a_k_im)
            r_hat = rew_dist.decode(r_log_im)
            c_hat = torch.sigmoid(c_log_im)

            r_pred_list.append(r_hat)
            c_pred_list.append(c_hat)
            unc_k = z_next_im.var(dim=0, unbiased=False).mean(dim=-1)
            unc_list.append(unc_k)
            z_im = z_next_im

        xi_H = torch.randn((1, B, act_dim), dtype=torch.float32, device=device).expand(M, -1, -1)
        a_H_im, lp_H_im, lstd_H_im = actor.sample(z_im, custom_noise=xi_H)
        z_traj.append(z_im)
        a_traj.append(a_H_im)
        lp_traj.append(lp_H_im)
        lstd_traj.append(lstd_H_im)

        z_stack = torch.stack(z_traj, dim=0)  # [H_plan + 1, M, B, d_z]
        a_stack = torch.stack(a_traj, dim=0)  # [H_plan + 1, M, B, d_a]

        # Branch B: Exact Deterministic-Centerline (`tanh(u_mean(z))`) H_det=2 Rollout
        # Directly stabilizes the test-time deterministic trajectory against gait bifurcations.
        z_det = z_start.unsqueeze(0).expand(M, -1, -1)
        z_det_traj: List[torch.Tensor] = []
        a_det_traj: List[torch.Tensor] = []
        r_det_list: List[torch.Tensor] = []
        c_det_list: List[torch.Tensor] = []
        unc_det_list: List[torch.Tensor] = []

        for k in range(H_det):
            a_k_det = actor.deterministic_action(z_det)
            z_det_traj.append(z_det)
            a_det_traj.append(a_k_det)
            z_in_d = scale_grad(z_det, cfg.horizon_grad_decay) if k > 0 else z_det
            z_next_d, r_log_d, c_log_d = world_model.step(z_in_d, a_k_det)
            r_det_list.append(rew_dist.decode(r_log_d))
            c_det_list.append(torch.sigmoid(c_log_d))
            unc_det_list.append(z_next_d.var(dim=0, unbiased=False).mean(dim=-1))
            z_det = z_next_d

        a_H_det = actor.deterministic_action(z_det)
        z_det_traj.append(z_det)
        a_det_traj.append(a_H_det)

        z_det_stack = torch.stack(z_det_traj, dim=0)  # [H_det + 1, M, B, d_z]
        a_det_stack = torch.stack(a_det_traj, dim=0)  # [H_det + 1, M, B, d_a]

        # Fused single batched value query across BOTH stochastic & deterministic trajectories
        z_both = torch.cat([z_stack, z_det_stack], dim=0)
        a_both = torch.cat([a_stack, a_det_stack], dim=0)
        u_both = value_u.conservative_value(z_both, a_both, val_dist, min_weight=0.85)
        u_vals = u_both[: H_plan + 1]
        u_det_vals = u_both[H_plan + 1 :]

        # Compound lambda-return for Stochastic branch
        cum_disc = torch.ones((M, B), dtype=torch.float32, device=device)
        cum_rew = torch.zeros((M, B), dtype=torch.float32, device=device)
        g_horizons: List[torch.Tensor] = [u_vals[0]]
        for k in range(H_plan):
            cum_rew = cum_rew + cum_disc * r_pred_list[k]
            cum_disc = cum_disc * (cfg.gamma * c_pred_list[k])
            g_horizons.append(cum_rew + cum_disc * u_vals[k + 1])
        g_stoch = torch.sum(lam_weights[:, None, None] * torch.stack(g_horizons, dim=0), dim=0).mean(dim=0)

        # Compound lambda-return for Deterministic-Centerline branch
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

        g_combined = (1.0 - w_det) * g_stoch + w_det * g_det  # [B]

        with torch.no_grad():
            sorted_g, _ = torch.sort(g_combined.detach())
            batch_span = torch.clamp(sorted_g[idx95] - sorted_g[idx05], min=1e-3)
            ret_scale_ema.mul_(ret_ema_decay).add_((1.0 - ret_ema_decay) * batch_span)
            s_eff = torch.clamp(ret_scale_ema, min=1.0)

        unc_stoch = torch.stack(unc_list, dim=0).mean(dim=0)
        unc_det = torch.stack(unc_det_list, dim=0).mean(dim=0)
        unc_mean = (1.0 - w_det) * unc_stoch + w_det * unc_det

        # Temporal action-slew smoothness penalty on deterministic centerline trajectory
        slew_det = (a_det_stack[1:] - a_det_stack[:-1]).pow(2).mean(dim=(0, 1, 3))  # [B]

        lp_all = torch.stack(lp_traj, dim=0)
        mean_lp = lp_all.mean(dim=(0, 1))

        alpha_val = log_alpha.exp().detach()
        actor_obj = (
            (g_combined / s_eff)
            - cfg.beta_unc * unc_mean
            - cfg.slew_penalty * slew_det
            - alpha_val * mean_lp
        )
        actor_loss = -actor_obj.mean()

        actor_opt.zero_grad(set_to_none=False)
        actor_loss.backward()
        with torch.no_grad():
            a_gn_t = _grad_norm_tensor(actor_params)
        nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=True)
        actor_opt.step()

        # Polyak EMA policy update for smooth evaluation & target bootstrapping
        with torch.no_grad():
            torch._foreach_lerp_(actor_ema_p_t, actor_p_t, cfg.actor_ema_tau)

        for p in frozen_for_actor_params:
            p.requires_grad_(True)

        alpha_loss = -(log_alpha * (lp_traj[0].detach().mean() + cfg.target_entropy_per_dim))
        alpha_opt.zero_grad(set_to_none=False)
        alpha_loss.backward()
        alpha_opt.step()
        with torch.no_grad():
            log_alpha.clamp_(-12.0, 0.0)

            diag_buf[0] = lat_loss.detach()
            diag_buf[1] = kin_loss.detach()
            diag_buf[2] = rew_loss.detach()
            diag_buf[3] = cont_loss.detach()
            diag_buf[4] = u_total_loss.detach()
            diag_buf[5] = u_pred_now.detach().mean()
            diag_buf[6] = (u_pred_now.detach() - y_med).abs().mean()
            diag_buf[7] = g_combined.detach().mean()
            diag_buf[8] = s_eff.detach()
            diag_buf[9] = unc_mean.detach().mean()
            diag_buf[10] = log_alpha.exp().detach().squeeze(0)
            diag_buf[11] = lstd_traj[0].detach().mean()
            diag_buf[12] = wm_gn_t
            diag_buf[13] = u_gn_t
            diag_buf[14] = a_gn_t
            diag_buf[15] = slew_det.detach().mean()

    macro_graph: Optional[torch.cuda.CUDAGraph] = None

    def capture_macro_graph() -> torch.cuda.CUDAGraph:
        for p in all_wmu_params + actor_params + [log_alpha]:
            if p.grad is None:
                p.grad = torch.zeros_like(p)

        run_macro_block()
        with torch.no_grad():
            ret_ema_decay.fill_(0.99)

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

    eval_actor0 = build_sppc_cpu_eval_actor(
        sysid_enc, state_enc, actor_ema, obs_rms, delta_rms, obs_dim, act_dim, W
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
                actions = np.tanh(0.85 * ar_noise).astype(np.float32)
            else:
                with torch.no_grad():
                    ow_t = torch.as_tensor(obs_win, dtype=torch.float32, device=device)
                    aw_t = torch.as_tensor(act_win, dtype=torch.float32, device=device)
                    no_t = norm_obs_torch(ow_t)
                    nd_t = norm_delta_torch(ow_t[:, 1:] - ow_t[:, :-1])
                    z_sys_t = sysid_enc.forward_single(nd_t, aw_t)
                    z_t = state_enc(no_t[:, -1], nd_t[:, -1], aw_t[:, -1], z_sys_t)
                    noise_t = torch.as_tensor(ar_noise, dtype=torch.float32, device=device)
                    act_t, _, _ = actor.sample(z_t, custom_noise=noise_t)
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
            # Smooth cosine actor LR annealing from lr -> lr * actor_lr_end_scale
            prog = min(1.0, max(0.0, float(env_steps - cfg.warmup_steps) / float(max(budget_steps - cfg.warmup_steps, 1))))
            cos_scale = cfg.actor_lr_end_scale + 0.5 * (1.0 - cfg.actor_lr_end_scale) * (1.0 + math.cos(math.pi * prog))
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
            total_grad_steps += 2 * cfg.macro_blocks_per_chunk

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
                    "u_loss": float(d_cpu[4]),
                    "u_mean": float(d_cpu[5]),
                    "u_err_50": float(d_cpu[6]),
                    "g_lambda_mean": float(d_cpu[7]),
                    "ret_scale": float(d_cpu[8]),
                    "ens_disagreement": float(d_cpu[9]),
                    "alpha": float(d_cpu[10]),
                    "policy_log_std": float(d_cpu[11]),
                    "wm_grad_norm": float(d_cpu[12]),
                    "u_grad_norm": float(d_cpu[13]),
                    "actor_grad_norm": float(d_cpu[14]),
                    "action_slew_sq": float(d_cpu[15]),
                }

            # Evaluate stationary Polyak EMA policy deterministically
            eval_actor = build_sppc_cpu_eval_actor(
                sysid_enc, state_enc, actor_ema, obs_rms, delta_rms, obs_dim, act_dim, W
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
                    f" U={latest_diag['u_mean']:.1f} |U-Y50|={latest_diag['u_err_50']:.1f} "
                    f"Unc={latest_diag['ens_disagreement']:.4f} S={latest_diag['ret_scale']:.1f} "
                    f"std={math.exp(latest_diag['policy_log_std']):.2f} "
                    f"slew={latest_diag['action_slew_sq']:.3f} "
                    f"gn=({latest_diag['wm_grad_norm']:.1f},{latest_diag['u_grad_norm']:.1f},{latest_diag['actor_grad_norm']:.2f})"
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
                        "effective_utd": float(2 * cfg.macro_blocks_per_chunk)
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
                "effective_utd": float(2 * cfg.macro_blocks_per_chunk)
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
    parser = argparse.ArgumentParser(description="Run SPPC-World paradigm.")
    parser.add_argument("--algo_name", type=str, default="sppc_world")
    parser.add_argument("--task_id", type=str, required=True, help="Task ID, 'core', or 'all'")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--max_steps", type=int, default=None, help="Smoke-test step override")
    parser.add_argument("--eval_interval", type=int, default=None)
    parser.add_argument("--warmup_steps", type=int, default=4000)
    parser.add_argument("--macro_blocks_per_chunk", type=int, default=2)
    parser.add_argument("--plan_horizon", type=int, default=5)
    parser.add_argument("--beta_unc", type=float, default=0.25)
    parser.add_argument("--det_centerline_weight", type=float, default=0.30)
    parser.add_argument("--slew_penalty", type=float, default=0.02)
    parser.add_argument("--no_cuda_graph", action="store_true")
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument("--results_root", type=str, default=str(RESULTS_ROOT))
    args = parser.parse_args()

    cfg = SPPCWorldConfig(
        algo_name=args.algo_name,
        warmup_steps=int(args.warmup_steps),
        macro_blocks_per_chunk=int(args.macro_blocks_per_chunk),
        plan_horizon=int(args.plan_horizon),
        beta_unc=float(args.beta_unc),
        det_centerline_weight=float(args.det_centerline_weight),
        slew_penalty=float(args.slew_penalty),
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
            train_sppc_world(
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
