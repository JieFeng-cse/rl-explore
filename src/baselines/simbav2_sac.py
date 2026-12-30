r"""
SimBaV2-SAC Baseline (`algo_name="simbav2_sac"` + Scaling Ladder `simbav2_scale_{S,M,L}`).

Implements Hyperspherical Normalization for Scalable Deep Reinforcement Learning
(SimBaV2, Lee et al., ICML 2025) integrated into Distributional Soft Actor-Critic:
  1. Magnitude-Preserving Hyperspherical Input Embedding (`c_shift` polar-angle shift onto S^{d_in}).
  2. Bias-Free Unit-Norm Linear Projections + Post-Update Hyperspherical Weight Projection
     (`W <- W / ||W||_2`, `weight_decay = 0.0`) after every optimizer & Polyak update step,
     maintaining uniform effective learning rates across all widths/depths and high UTD ratios.
  3. Hyperspherical LERP Residual Blocks:
       `h_{l+1} = Norm((1 - alpha_l) * h_l + alpha_l * Norm(W_2 * Norm(SiLU(s_1 * W_1 * h_l))))`
     with width-invariant `sqrt(2 * d_h)` pre-activation scalers and `1 / (L + 1)` initial step size.
  4. Categorical Distributional 1-Step Soft-Bellman TD (`101-bin ExactSymExp`) + Dynamic Return-Span
     Scaling (`S_ret`) + strictly Markovian standardized observation `o_t` + CUDAGraph multi-step updates.
  5. Standardized 3-Rung Parameter x Compute Scaling Presets:
       - Scale S (`~0.73M` params, `hidden=256, blocks=2, UTD=0.125`)
       - Scale M (`~3.05M` params, `hidden=512, blocks=3, UTD=0.50`) [canonical `simbav2_sac` default]
       - Scale L (`~12.30M` params, `hidden=1024, blocks=4, UTD=1.00`)
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass, replace
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.building_blocks import RunningMeanStd, set_global_seed, symexp, symlog
from src.envs.suite import ALL_TASKS, CORE_TASKS, TASK_SPECS, make_env
from src.eval.protocol import RESULTS_ROOT, EvalActor, evaluate_policy, save_run_result


def hypersphere_norm(x: torch.Tensor, eps_sq: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(torch.sum(x * x, dim=-1, keepdim=True) + eps_sq)


class SimBaV2UnitLinear(nn.Module):
    """Bias-free linear layer whose rows live strictly on the unit hypersphere `S^{in_dim - 1}`."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        w = torch.empty(self.out_dim, self.in_dim)
        nn.init.orthogonal_(w, gain=1.0)
        w = w / (torch.linalg.vector_norm(w, dim=-1, keepdim=True) + 1e-8)
        self.weight = nn.Parameter(w)
        self.proj_dim = -1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class BatchedSimBaV2UnitLinear(nn.Module):
    """Batched ensemble (`[ens, in_dim, out_dim]`) bias-free linear layer with unit-norm columns."""

    def __init__(self, ensemble_size: int, in_dim: int, out_dim: int):
        super().__init__()
        self.ensemble_size = int(ensemble_size)
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.weight = nn.Parameter(torch.empty(self.ensemble_size, self.in_dim, self.out_dim))
        for m in range(self.ensemble_size):
            w = torch.empty(self.out_dim, self.in_dim)
            nn.init.orthogonal_(w, gain=1.0)
            w = w / (torch.linalg.vector_norm(w, dim=-1, keepdim=True) + 1e-8)
            self.weight.data[m].copy_(w.t())
        self.proj_dim = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight)


def collect_projected_weights(module: nn.Module) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Return `(row_norm_weights [dim=-1], col_norm_weights [dim=1])` for fast CUDAGraph projection."""
    row_w: List[torch.Tensor] = []
    col_w: List[torch.Tensor] = []
    for sub in module.modules():
        if isinstance(sub, SimBaV2UnitLinear):
            row_w.append(sub.weight)
        elif isinstance(sub, BatchedSimBaV2UnitLinear):
            col_w.append(sub.weight)
    return row_w, col_w


@torch.no_grad()
def project_simbav2_weights(row_weights: List[torch.Tensor], col_weights: List[torch.Tensor]) -> None:
    """In-place CUDAGraph-safe post-update hyperspherical weight projection."""
    for w in row_weights:
        w.div_(torch.linalg.vector_norm(w, dim=-1, keepdim=True).clamp_min(1e-8))
    for w in col_weights:
        w.div_(torch.linalg.vector_norm(w, dim=1, keepdim=True).clamp_min(1e-8))


class SimBaV2InputEmbed(nn.Module):
    """Exact SimBaV2 hyperspherical input embedding `[x, c_shift=3.0] -> S^{hidden_dim - 1}`."""

    def __init__(self, in_dim: int, hidden_dim: int, c_shift: float = 3.0):
        super().__init__()
        self.in_dim = int(in_dim)
        self.c_shift = float(c_shift)
        self.p_scale = math.sqrt(float(hidden_dim))
        self.proj = SimBaV2UnitLinear(self.in_dim + 1, hidden_dim)
        self.in_sc = nn.Parameter(torch.full((hidden_dim,), 1.0 / self.p_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c_col = torch.full((*x.shape[:-1], 1), self.c_shift, dtype=x.dtype, device=x.device)
        x_sph = hypersphere_norm(torch.cat([x, c_col], dim=-1))
        return hypersphere_norm(self.proj(x_sph) * (self.in_sc * self.p_scale))


class BatchedSimBaV2InputEmbed(nn.Module):
    def __init__(self, ensemble_size: int, in_dim: int, hidden_dim: int, c_shift: float = 3.0):
        super().__init__()
        self.in_dim = int(in_dim)
        self.c_shift = float(c_shift)
        self.p_scale = math.sqrt(float(hidden_dim))
        self.proj = BatchedSimBaV2UnitLinear(ensemble_size, self.in_dim + 1, hidden_dim)
        self.in_sc = nn.Parameter(torch.full((ensemble_size, 1, hidden_dim), 1.0 / self.p_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c_col = torch.full((*x.shape[:-1], 1), self.c_shift, dtype=x.dtype, device=x.device)
        x_sph = hypersphere_norm(torch.cat([x, c_col], dim=-1))
        return hypersphere_norm(self.proj(x_sph) * (self.in_sc * self.p_scale))


class BatchedSimBaV2DualSphereEmbed(nn.Module):
    """
    Product-Manifold Dual-Sphere Critic Embedding `(1/sqrt(2)) * [Norm([s, 3.0]), Norm([a, 1.0])] in S^{d_s + d_a + 1}`:
    Allocates exact 50% / 50% Riemannian surface energy to state and action regardless of `d_s >> d_a`!
    """

    def __init__(self, ensemble_size: int, s_dim: int, a_dim: int, hidden_dim: int):
        super().__init__()
        self.s_dim = int(s_dim)
        self.a_dim = int(a_dim)
        self.p_scale = math.sqrt(float(hidden_dim))
        self.inv_sqrt2 = 1.0 / math.sqrt(2.0)
        self.proj = BatchedSimBaV2UnitLinear(ensemble_size, self.s_dim + 1 + self.a_dim + 1, hidden_dim)
        self.in_sc = nn.Parameter(torch.full((ensemble_size, 1, hidden_dim), 1.0 / self.p_scale))

    def forward(self, s_e: torch.Tensor, a_e: torch.Tensor) -> torch.Tensor:
        cs = torch.full((*s_e.shape[:-1], 1), 3.0, dtype=s_e.dtype, device=s_e.device)
        ca = torch.full((*a_e.shape[:-1], 1), 1.0, dtype=a_e.dtype, device=a_e.device)
        xs = hypersphere_norm(torch.cat([s_e, cs], dim=-1))
        xa = hypersphere_norm(torch.cat([a_e, ca], dim=-1))
        x_prod = self.inv_sqrt2 * torch.cat([xs, xa], dim=-1)
        return hypersphere_norm(self.proj(x_prod) * (self.in_sc * self.p_scale))


class SimBaV2LERPBlock(nn.Module):
    """Exact SimBaV2 Hyperspherical LERP Residual Block (`Lee et al., ICML 2025`)."""

    def __init__(self, hidden_dim: int, inner_dim: int, alpha_init: float = 0.25):
        super().__init__()
        p_init = 1.0 / math.sqrt(float(hidden_dim))
        p_scale = math.sqrt(float(hidden_dim))
        self.fc1 = SimBaV2UnitLinear(hidden_dim, inner_dim)
        self.s1_const = math.sqrt(2.0 * float(hidden_dim)) * p_scale
        self.s1 = nn.Parameter(torch.full((inner_dim,), p_init))
        self.fc2 = SimBaV2UnitLinear(inner_dim, hidden_dim)
        self.alpha_const = float(alpha_init) * p_scale
        self.alpha_param = nn.Parameter(torch.full((hidden_dim,), p_init))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        u = F.silu((self.s1 * self.s1_const) * self.fc1(h))
        g = hypersphere_norm(self.fc2(u))
        alpha = self.alpha_const * self.alpha_param
        return hypersphere_norm(h + alpha * (g - h))


class BatchedSimBaV2LERPBlock(nn.Module):
    def __init__(self, ensemble_size: int, hidden_dim: int, inner_dim: int, alpha_init: float = 0.25):
        super().__init__()
        p_init = 1.0 / math.sqrt(float(hidden_dim))
        p_scale = math.sqrt(float(hidden_dim))
        self.fc1 = BatchedSimBaV2UnitLinear(ensemble_size, hidden_dim, inner_dim)
        self.s1_const = math.sqrt(2.0 * float(hidden_dim)) * p_scale
        self.s1 = nn.Parameter(torch.full((ensemble_size, 1, inner_dim), p_init))
        self.fc2 = BatchedSimBaV2UnitLinear(ensemble_size, inner_dim, hidden_dim)
        self.alpha_const = float(alpha_init) * p_scale
        self.alpha_param = nn.Parameter(torch.full((ensemble_size, 1, hidden_dim), p_init))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        u = F.silu((self.s1 * self.s1_const) * self.fc1(h))
        g = hypersphere_norm(self.fc2(u))
        alpha = self.alpha_const * self.alpha_param
        return hypersphere_norm(h + alpha * (g - h))


class SimBaV2Trunk(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 512, num_blocks: int = 3, mlp_ratio: float = 0.75):
        super().__init__()
        inner_dim = max(64, int(round(hidden_dim * mlp_ratio / 16.0)) * 16)
        alpha_init = 1.0 / float(num_blocks + 1)
        self.embed = SimBaV2InputEmbed(in_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [SimBaV2LERPBlock(hidden_dim, inner_dim, alpha_init=alpha_init) for _ in range(num_blocks)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        for blk in self.blocks:
            h = blk(h)
        return h


class BatchedSimBaV2DualSphereTrunk(nn.Module):
    def __init__(
        self,
        ensemble_size: int,
        s_dim: int,
        a_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        mlp_ratio: float = 0.75,
    ):
        super().__init__()
        inner_dim = max(64, int(round(hidden_dim * mlp_ratio / 16.0)) * 16)
        alpha_init = 1.0 / float(num_blocks + 1)
        self.embed = BatchedSimBaV2DualSphereEmbed(ensemble_size, s_dim, a_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                BatchedSimBaV2LERPBlock(ensemble_size, hidden_dim, inner_dim, alpha_init=alpha_init)
                for _ in range(num_blocks)
            ]
        )

    def forward(self, s_e: torch.Tensor, a_e: torch.Tensor) -> torch.Tensor:
        h = self.embed(s_e, a_e)
        for blk in self.blocks:
            h = blk(h)
        return h


class BatchedSimBaV2Trunk(nn.Module):
    def __init__(
        self,
        ensemble_size: int,
        in_dim: int,
        hidden_dim: int = 512,
        num_blocks: int = 3,
        mlp_ratio: float = 0.75,
    ):
        super().__init__()
        inner_dim = max(64, int(round(hidden_dim * mlp_ratio / 16.0)) * 16)
        alpha_init = 1.0 / float(num_blocks + 1)
        self.embed = BatchedSimBaV2InputEmbed(ensemble_size, in_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                BatchedSimBaV2LERPBlock(ensemble_size, hidden_dim, inner_dim, alpha_init=alpha_init)
                for _ in range(num_blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        for blk in self.blocks:
            h = blk(h)
        return h


class SimBaV2ReadoutHead(nn.Module):
    """Unconstrained continuous actor readout layer directly on unit hyperspherical features `h_sphere`."""

    def __init__(self, hidden_dim: int, out_dim: int, init_scale: float = 0.01, init_bias: float = 0.0):
        super().__init__()
        self.in_scale = 1.0
        self.fc = nn.Linear(hidden_dim, out_dim)
        if init_scale > 0.0:
            nn.init.orthogonal_(self.fc.weight, gain=float(init_scale))
        else:
            nn.init.zeros_(self.fc.weight)
        nn.init.constant_(self.fc.bias, float(init_bias))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc(h * self.in_scale)


class BatchedSimBaV2ReadoutHead(nn.Module):
    """Batched ensemble (`[ens, hidden_dim, out_dim]`) unconstrained readout on `sqrt(d_h) * h_sphere`."""

    def __init__(
        self,
        ensemble_size: int,
        hidden_dim: int,
        out_dim: int,
        init_scale: float = 0.01,
        init_bias: float = 0.0,
        symlog_prior_max: Optional[float] = None,
    ):
        super().__init__()
        self.in_scale = 4.0
        self.weight = nn.Parameter(torch.empty(ensemble_size, hidden_dim, out_dim))
        self.bias = nn.Parameter(torch.full((ensemble_size, 1, out_dim), float(init_bias)))
        for m in range(ensemble_size):
            w = torch.empty(out_dim, hidden_dim)
            if init_scale > 0.0:
                nn.init.orthogonal_(w, gain=float(init_scale))
            else:
                nn.init.zeros_(w)
            self.weight.data[m].copy_(w.t())

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, h * self.in_scale, self.weight)


class ExactSymExpCategorical(nn.Module):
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
        self.symlog_min = -float(symlog_max)
        self.symlog_max = float(symlog_max)
        self.atom_scale = float(atom_scale)
        self.inv_atom_scale = 1.0 / float(atom_scale)
        self.smooth_eps = float(smooth_eps)
        symlog_bins = torch.linspace(self.symlog_min, self.symlog_max, self.num_bins)
        self.register_buffer("atom_values", self.atom_scale * symexp(symlog_bins))

    def encode(self, target: torch.Tensor) -> torch.Tensor:
        t_clamped = torch.clamp(target.detach(), self.atom_values[0], self.atom_values[-1])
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
            eh = 0.5 * self.smooth_eps
            probs = (1.0 - self.smooth_eps) * probs + eh * (
                torch.cat([probs[..., :1], probs[..., :-1]], dim=-1)
                + torch.cat([probs[..., 1:], probs[..., -1:]], dim=-1)
            )
        return probs

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.sum(F.softmax(logits, dim=-1) * self.atom_values, dim=-1)

    def ce_from_probs(self, logits: torch.Tensor, tgt_probs: torch.Tensor) -> torch.Tensor:
        return -torch.sum(tgt_probs * F.log_softmax(logits, dim=-1), dim=-1).mean()


@dataclass(frozen=True)
class SimBaV2SACConfig:
    algo_name: str = "simbav2_sac"
    scale_tag: str = "1M"

    # Clean ~1.25M matched scale, UTD = 1.0 (16 grad steps per 16 env steps)
    critic_hidden_dim: int = 320
    actor_hidden_dim: int = 256
    num_blocks: int = 2
    mlp_ratio: float = 1.00
    utd: float = 1.00

    num_envs: int = 8
    collect_steps_per_env: int = 2  # 16 env steps per update cycle
    batch_size: int = 256
    warmup_steps: int = 5_000
    buffer_capacity: int = 500_000

    gamma: float = 0.99
    tau: float = 0.005
    lr: float = 3e-4
    alpha_lr: float = 1.5e-4
    max_grad_norm: float = 10.0

    num_bins: int = 101
    symlog_max: float = 10.0
    atom_scale: float = 1.0
    target_smooth_eps: float = 0.04

    log_std_min: float = -5.0
    log_std_max: float = 1.5
    entropy_base_per_dim: float = -0.45
    entropy_logdim_slope: float = -0.10
    entropy_min_per_dim: float = -0.70
    init_alpha: float = 0.01
    min_alpha: float = 1e-4
    max_alpha: float = 0.25

    obs_clip: float = 10.0
    eval_episodes: int = 16
    use_cuda_graph: bool = True
    use_history: bool = False
    history_len: int = 16
    use_ar1_noise: bool = False
    delta_clip: float = 5.0


def make_simbav2_sac_scale_config(scale: str = "1M", algo_name: Optional[str] = None) -> SimBaV2SACConfig:
    s = scale.upper()
    if s in ("1M", "DEFAULT"):
        return SimBaV2SACConfig(
            algo_name=algo_name or "simbav2_sac",
            scale_tag="1M",
            critic_hidden_dim=320,
            actor_hidden_dim=256,
            num_blocks=2,
            mlp_ratio=1.00,
            utd=1.00,
        )
    if s == "S":
        return SimBaV2SACConfig(
            algo_name=algo_name or "simbav2_scale_S",
            scale_tag="S",
            critic_hidden_dim=256,
            actor_hidden_dim=160,
            num_blocks=2,
            mlp_ratio=0.80,
            utd=0.125,
        )
    if s == "M":
        return SimBaV2SACConfig(
            algo_name=algo_name or "simbav2_sac",
            scale_tag="M",
            critic_hidden_dim=512,
            actor_hidden_dim=288,
            num_blocks=3,
            mlp_ratio=0.75,
            utd=0.50,
        )
    if s == "L":
        return SimBaV2SACConfig(
            algo_name=algo_name or "simbav2_scale_L",
            scale_tag="L",
            critic_hidden_dim=1024,
            actor_hidden_dim=512,
            num_blocks=4,
            mlp_ratio=0.65,
            utd=1.00,
        )
    raise ValueError(f"Unknown scale '{scale}'; expected S, M, or L.")


class SimBaV2GaussianActor(nn.Module):
    """Markovian SimBaV2 Hyperspherical Tanh-Gaussian Policy over `norm_o_t`."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 288,
        num_blocks: int = 3,
        mlp_ratio: float = 0.75,
        log_std_min: float = -5.0,
        log_std_max: float = 1.5,
    ):
        super().__init__()
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.trunk = SimBaV2Trunk(obs_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, mlp_ratio=mlp_ratio)
        self.mean_head = SimBaV2ReadoutHead(hidden_dim, act_dim, init_scale=0.02, init_bias=0.0)
        self.log_std_head = SimBaV2ReadoutHead(hidden_dim, act_dim, init_scale=0.02, init_bias=-0.4)

    def forward(self, obs_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs_norm)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, obs_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(obs_norm)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        u = mean + eps * std
        action = torch.tanh(u)
        log_prob_u = -0.5 * (eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        mean_lp = (log_prob_u - log_det_jac).mean(dim=-1)
        return action, mean_lp, log_std

    @torch.no_grad()
    def act_deterministic(self, obs_norm: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(obs_norm)
        return torch.tanh(mean)


class FusedTwinSimBaV2CategoricalCritic(nn.Module):
    """Fused Batched-Twin (`ens = 2`) SimBaV2 101-Bin Distributional Q-Critic."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 512,
        num_blocks: int = 3,
        mlp_ratio: float = 0.75,
        num_bins: int = 101,
    ):
        super().__init__()
        self.in_dim = int(obs_dim + act_dim)
        self.trunk = BatchedSimBaV2Trunk(
            2, self.in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, mlp_ratio=mlp_ratio
        )
        self.q_head = BatchedSimBaV2ReadoutHead(2, hidden_dim, num_bins, init_scale=0.0)

    def forward_logits(self, obs_norm: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig = obs_norm.shape[:-1]
        xa = torch.cat([obs_norm, act], dim=-1).reshape(1, -1, self.in_dim).expand(2, -1, -1)
        q_both = self.q_head(self.trunk(xa))
        return q_both[0].reshape(*orig, -1), q_both[1].reshape(*orig, -1)

    def min_q(self, obs_norm: torch.Tensor, act: torch.Tensor, val_dist: ExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.forward_logits(obs_norm, act)
        return torch.minimum(val_dist.decode(l1), val_dist.decode(l2))


class GPUReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.obs = torch.empty((self.capacity, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.empty((self.capacity, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.empty((self.capacity, act_dim), dtype=torch.float32, device=device)
        self.rew = torch.empty((self.capacity,), dtype=torch.float32, device=device)
        self.term = torch.empty((self.capacity,), dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0
        self.size_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.max_idx_gpu = torch.zeros((), dtype=torch.long, device=device)

    def add_batch(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        next_obs: np.ndarray,
        term: np.ndarray,
    ) -> None:
        n = obs.shape[0]
        end = self.ptr + n
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act, dtype=torch.float32, device=self.device)
        rew_t = torch.as_tensor(rew, dtype=torch.float32, device=self.device)
        nobs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
        term_t = torch.as_tensor(term, dtype=torch.float32, device=self.device)

        if end <= self.capacity:
            self.obs[self.ptr : end].copy_(obs_t)
            self.act[self.ptr : end].copy_(act_t)
            self.rew[self.ptr : end].copy_(rew_t)
            self.next_obs[self.ptr : end].copy_(nobs_t)
            self.term[self.ptr : end].copy_(term_t)
        else:
            first = self.capacity - self.ptr
            rem = n - first
            self.obs[self.ptr :].copy_(obs_t[:first])
            self.act[self.ptr :].copy_(act_t[:first])
            self.rew[self.ptr :].copy_(rew_t[:first])
            self.next_obs[self.ptr :].copy_(nobs_t[:first])
            self.term[self.ptr :].copy_(term_t[:first])
            self.obs[:rem].copy_(obs_t[first:])
            self.act[:rem].copy_(act_t[first:])
            self.rew[:rem].copy_(rew_t[first:])
            self.next_obs[:rem].copy_(nobs_t[first:])
            self.term[:rem].copy_(term_t[first:])

        self.ptr = end % self.capacity
        self.size = min(self.size + n, self.capacity)
        self.size_f64_gpu.fill_(float(self.size))
        self.max_idx_gpu.fill_(max(self.size - 1, 0))

    def sample_indices(self, batch_size: int) -> torch.Tensor:
        u = torch.rand((batch_size,), dtype=torch.float64, device=self.device)
        return torch.minimum((u * self.size_f64_gpu).long(), self.max_idx_gpu)


class GPUHistoryReplayBuffer:
    """Episode-boundary-exact GPU per-env trajectory buffer for `SimBaV2-SAC-Hist16` (`[norm_o_t, norm_d_{t-W+1:t}, a_{t-W+1:t-1}]`)."""

    def __init__(self, num_envs: int, cap_per_env: int, obs_dim: int, act_dim: int, history_len: int, device: torch.device):
        self.N = int(num_envs)
        self.C = int(cap_per_env)
        self.W = int(history_len)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.device = device
        self.obs = torch.zeros((self.N, self.C, self.obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((self.N, self.C, self.obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((self.N, self.C, self.act_dim), dtype=torch.float32, device=device)
        self.rew = torch.zeros((self.N, self.C), dtype=torch.float32, device=device)
        self.term = torch.zeros((self.N, self.C), dtype=torch.float32, device=device)
        self.ep_start = torch.zeros((self.N, self.C), dtype=torch.long, device=device)
        self.cur_ep_start = np.zeros((self.N,), dtype=np.int64)
        self.ptr = 0
        self.ptr_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.max_ptr_gpu = torch.zeros((), dtype=torch.long, device=device)
        self.offs_w = torch.arange(-(self.W - 1), 1, dtype=torch.long, device=device)      # [W]: -(W-1) .. 0
        self.offs_wm1 = torch.arange(-(self.W - 1), 0, dtype=torch.long, device=device)    # [W-1]: -(W-1) .. -1

    @torch.no_grad()
    def add_step(
        self,
        obs_np: np.ndarray,
        act_np: np.ndarray,
        rew_np: np.ndarray,
        nobs_np: np.ndarray,
        term_np: np.ndarray,
        done_np: np.ndarray,
    ) -> None:
        t = self.ptr
        self.obs[:, t].copy_(torch.as_tensor(obs_np, dtype=torch.float32, device=self.device))
        self.act[:, t].copy_(torch.as_tensor(act_np, dtype=torch.float32, device=self.device))
        self.rew[:, t].copy_(torch.as_tensor(rew_np, dtype=torch.float32, device=self.device))
        self.next_obs[:, t].copy_(torch.as_tensor(nobs_np, dtype=torch.float32, device=self.device))
        self.term[:, t].copy_(torch.as_tensor(term_np, dtype=torch.float32, device=self.device))
        self.ep_start[:, t].copy_(torch.as_tensor(self.cur_ep_start, dtype=torch.long, device=self.device))
        for e in range(self.N):
            if done_np[e]:
                self.cur_ep_start[e] = t + 1
        self.ptr += 1
        self.ptr_f64_gpu.fill_(float(self.ptr))
        self.max_ptr_gpu.fill_(max(0, self.ptr - 1))

    def sample_features(
        self,
        batch_size: int,
        mean_gpu: torch.Tensor,
        inv_std_gpu: torch.Tensor,
        delta_inv_rms_gpu: torch.Tensor,
        obs_clip: float,
        delta_clip: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        e = torch.clamp((torch.rand((batch_size,), dtype=torch.float64, device=self.device) * float(self.N)).long(), 0, self.N - 1)
        t = torch.minimum((torch.rand((batch_size,), dtype=torch.float64, device=self.device) * self.ptr_f64_gpu).long(), self.max_ptr_gpu)
        es = self.ep_start[e, t][:, None]

        q_obs = torch.maximum(t[:, None] + self.offs_w[None, :], es)
        obs_w = self.obs[e[:, None], q_obs]  # [B, W, d_o]
        raw_d_cur = obs_w[:, 1:] - obs_w[:, :-1]  # [B, W-1, d_o]; strictly 0 prior to ep_start!

        q_act_raw = t[:, None] + self.offs_wm1[None, :]
        valid_act = (q_act_raw >= es).unsqueeze(-1)
        q_act = torch.clamp(q_act_raw, min=0)
        act_prev = torch.where(valid_act, self.act[e[:, None], q_act], 0.0)  # [B, W-1, d_a]

        o_cur = obs_w[:, -1]
        nobs_cur = self.next_obs[e, t]
        act_cur = self.act[e, t]
        raw_d_next = torch.cat([raw_d_cur[:, 1:], (nobs_cur - o_cur).unsqueeze(1)], dim=1)
        act_prev_next = torch.cat([act_prev[:, 1:], act_cur.unsqueeze(1)], dim=1)

        no_cur = torch.clamp((o_cur - mean_gpu) * inv_std_gpu, -obs_clip, obs_clip)
        no_next = torch.clamp((nobs_cur - mean_gpu) * inv_std_gpu, -obs_clip, obs_clip)
        nd_cur = torch.clamp(raw_d_cur * delta_inv_rms_gpu, -delta_clip, delta_clip)
        nd_next = torch.clamp(raw_d_next * delta_inv_rms_gpu, -delta_clip, delta_clip)

        feat_cur = torch.cat([no_cur, nd_cur.reshape(batch_size, -1), act_prev.reshape(batch_size, -1)], dim=-1)
        feat_next = torch.cat([no_next, nd_next.reshape(batch_size, -1), act_prev_next.reshape(batch_size, -1)], dim=-1)
        return feat_cur, feat_next, act_cur, self.rew[e, t], self.term[e, t]


class _CPUMarkovEvalWrapper(nn.Module):
    def __init__(self, actor: SimBaV2GaussianActor):
        super().__init__()
        self.actor = actor

    def forward(self, obs_norm: torch.Tensor) -> torch.Tensor:
        mean, _ = self.actor(obs_norm)
        return torch.tanh(mean)


class SimBaV2SACEvalActor(EvalActor):
    def __init__(self, actor: SimBaV2GaussianActor, obs_rms: RunningMeanStd, obs_dim: int):
        cpu_actor = copy.deepcopy(actor).to(torch.device("cpu")).eval()
        wrapper = _CPUMarkovEvalWrapper(cpu_actor).eval()
        with torch.no_grad():
            self.traced = torch.jit.trace(wrapper, (torch.zeros((1, obs_dim), dtype=torch.float32),), check_trace=False)
        self.obs_mean = obs_rms.mean.astype(np.float32).copy()
        self.obs_inv_std = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
        self.clip = float(obs_rms.clip)

    def reset_episode(self) -> None:
        pass

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        norm_o = np.clip((np.asarray(obs, dtype=np.float32) - self.obs_mean) * self.obs_inv_std, -self.clip, self.clip)
        a_t = self.traced(torch.from_numpy(norm_o).unsqueeze(0))
        return np.clip(a_t.squeeze(0).numpy().astype(np.float32), -1.0, 1.0)


class SimBaV2SACHistEvalActor(EvalActor):
    """Reward-free, task-ID-free `W`-step causal history `EvalActor` for `SimBaV2-SAC-Hist16`."""

    def __init__(
        self,
        actor: SimBaV2GaussianActor,
        obs_rms: RunningMeanStd,
        delta_sq_mean: np.ndarray,
        obs_dim: int,
        act_dim: int,
        history_len: int,
        delta_clip: float,
    ):
        self.W = int(history_len)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.feat_dim = self.W * self.obs_dim + (self.W - 1) * self.act_dim
        cpu_actor = copy.deepcopy(actor).to(torch.device("cpu")).eval()
        wrapper = _CPUMarkovEvalWrapper(cpu_actor).eval()
        with torch.no_grad():
            self.traced = torch.jit.trace(wrapper, (torch.zeros((1, self.feat_dim), dtype=torch.float32),), check_trace=False)
        self.obs_mean = obs_rms.mean.astype(np.float32).copy()
        self.obs_inv_std = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
        self.delta_inv_rms = (1.0 / np.sqrt(np.asarray(delta_sq_mean, dtype=np.float32) + 1e-6)).copy()
        self.obs_clip = float(obs_rms.clip)
        self.delta_clip = float(delta_clip)
        self._hist_obs: Optional[np.ndarray] = None
        self._hist_act = np.zeros((self.W - 1, self.act_dim), dtype=np.float32)

    def reset_episode(self) -> None:
        self._hist_obs = None
        self._hist_act.fill(0.0)

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        o = np.asarray(obs, dtype=np.float32)
        if self._hist_obs is None:
            self._hist_obs = np.repeat(o[None, :], self.W, axis=0)
        else:
            self._hist_obs[:-1] = self._hist_obs[1:]
            self._hist_obs[-1] = o
        raw_d = self._hist_obs[1:] - self._hist_obs[:-1]
        no_cur = np.clip((o - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)
        nd_wm1 = np.clip(raw_d * self.delta_inv_rms[None, :], -self.delta_clip, self.delta_clip)
        feat = np.concatenate([no_cur, nd_wm1.reshape(-1), self._hist_act.reshape(-1)], axis=0).astype(np.float32)
        a_t = self.traced(torch.from_numpy(feat).unsqueeze(0))
        act = np.clip(a_t.squeeze(0).numpy().astype(np.float32), -1.0, 1.0)
        self._hist_act[:-1] = self._hist_act[1:]
        self._hist_act[-1] = act
        return act


def train_simbav2_sac(
    task_id: str,
    seed: int = 0,
    cfg: SimBaV2SACConfig = make_simbav2_sac_scale_config("1M", algo_name="simbav2_sac"),
    budget_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_results: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
    batch_env: Optional[Any] = None,
) -> Dict[str, Any]:
    if task_id not in TASK_SPECS:
        raise ValueError(f"Unknown task_id={task_id}. Expected one of {ALL_TASKS}")

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    set_global_seed(seed)

    spec = TASK_SPECS[task_id]
    budget_steps = int(budget_override) if budget_override is not None else int(spec.budget_steps)
    eval_interval = int(eval_interval_override) if eval_interval_override is not None else int(spec.eval_interval)
    num_envs = int(cfg.num_envs)
    env_steps_per_cycle = num_envs * int(cfg.collect_steps_per_env)
    grad_steps_per_cycle = max(1, int(round(float(env_steps_per_cycle) * float(cfg.utd))))
    actual_utd = float(grad_steps_per_cycle) / float(env_steps_per_cycle)
    assert budget_steps % num_envs == 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph = bool(cfg.use_cuda_graph and device.type == "cuda")
    use_foreach = device.type == "cuda"

    if batch_env is not None:
        envs = []
        obs_dim = int(batch_env.obs_dim)
        act_dim = int(batch_env.act_dim)
    else:
        envs = [make_env(task_id, seed=seed * 10_000 + 1 + i * 997) for i in range(num_envs)]
        obs_dim = int(envs[0].observation_space.shape[0])
        act_dim = int(envs[0].action_space.shape[0])

    target_entropy_per_dim = float(
        max(
            cfg.entropy_base_per_dim + cfg.entropy_logdim_slope * math.log(float(max(act_dim, 1))),
            cfg.entropy_min_per_dim,
        )
    )

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    delta_sq_mean = np.ones((obs_dim,), dtype=np.float64)
    delta_count = 1e-4
    mean_gpu = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
    inv_std_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    delta_inv_rms_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)

    def update_delta_rms(d_batch: np.ndarray) -> None:
        nonlocal delta_sq_mean, delta_count
        if len(d_batch) == 0:
            return
        d_f = np.asarray(d_batch, dtype=np.float64)
        b_n = float(d_f.shape[0])
        b_sq = np.mean(d_f * d_f, axis=0)
        tot = delta_count + b_n
        delta_sq_mean = (delta_sq_mean * delta_count + b_sq * b_n) / tot
        delta_count = tot

    def sync_rms_to_gpu() -> None:
        mean_gpu.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=device))
        inv_std_gpu.copy_(torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=device) + 1e-8))
        delta_inv_rms_gpu.copy_(torch.rsqrt(torch.as_tensor(delta_sq_mean, dtype=torch.float32, device=device) + 1e-6))

    use_hist = bool(cfg.use_history)
    W_hist = int(cfg.history_len)
    feat_dim = (W_hist * obs_dim + (W_hist - 1) * act_dim) if use_hist else obs_dim

    def _make_eval_actor() -> EvalActor:
        if use_hist:
            return SimBaV2SACHistEvalActor(
                actor_ema, obs_rms, delta_sq_mean, obs_dim, act_dim, W_hist, cfg.delta_clip
            )
        return SimBaV2SACEvalActor(actor_ema, obs_rms, obs_dim)

    val_dist = ExactSymExpCategorical(
        num_bins=cfg.num_bins,
        symlog_max=cfg.symlog_max,
        atom_scale=cfg.atom_scale,
        smooth_eps=cfg.target_smooth_eps,
    ).to(device)

    actor = SimBaV2GaussianActor(
        obs_dim=feat_dim,
        act_dim=act_dim,
        hidden_dim=cfg.actor_hidden_dim,
        num_blocks=cfg.num_blocks,
        mlp_ratio=cfg.mlp_ratio,
        log_std_min=cfg.log_std_min,
        log_std_max=cfg.log_std_max,
    ).to(device)
    actor_ema = copy.deepcopy(actor).to(device)
    for p in actor_ema.parameters():
        p.requires_grad_(False)

    critic = FusedTwinSimBaV2CategoricalCritic(
        obs_dim=feat_dim,
        act_dim=act_dim,
        hidden_dim=cfg.critic_hidden_dim,
        num_blocks=cfg.num_blocks,
        mlp_ratio=cfg.mlp_ratio,
        num_bins=cfg.num_bins,
    ).to(device)
    critic_target = copy.deepcopy(critic).to(device)
    for p in critic_target.parameters():
        p.requires_grad_(False)

    log_alpha = nn.Parameter(torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=device))

    actor_params = list(actor.parameters())
    critic_params = list(critic.parameters())
    all_params = critic_params + actor_params + [log_alpha]
    total_trainable_params = int(sum(p.numel() for p in all_params))

    act_row_w, act_col_w = collect_projected_weights(actor)
    act_ema_row_w, act_ema_col_w = collect_projected_weights(actor_ema)
    crit_row_w, crit_col_w = collect_projected_weights(critic)
    crit_t_row_w, crit_t_col_w = collect_projected_weights(critic_target)

    # Exact SimBaV2: weight_decay = 0.0, paired with post-step hyperspherical weight projection!
    critic_opt = torch.optim.AdamW(
        critic_params, lr=cfg.lr, weight_decay=0.0, capturable=use_graph, foreach=use_foreach
    )
    actor_opt = torch.optim.AdamW(
        actor_params, lr=cfg.lr, weight_decay=0.0, capturable=use_graph, foreach=use_foreach
    )
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.alpha_lr, capturable=use_graph, foreach=use_foreach)

    act_p_t = tuple(actor.parameters())
    act_ema_p_t = tuple(actor_ema.parameters())
    crit_p_t = tuple(critic.parameters())
    crit_tp_t = tuple(critic_target.parameters())

    buf_cap = max(min(int(cfg.buffer_capacity), budget_steps + num_envs * 4), cfg.batch_size * 4)
    if use_hist:
        cap_per_env = (budget_steps // num_envs) + 512
        hist_buffer: Optional[GPUHistoryReplayBuffer] = GPUHistoryReplayBuffer(
            num_envs, cap_per_env, obs_dim, act_dim, W_hist, device
        )
        buffer: Optional[GPUReplayBuffer] = None
    else:
        hist_buffer = None
        buffer = GPUReplayBuffer(capacity=buf_cap, obs_dim=obs_dim, act_dim=act_dim, device=device)

    B = int(cfg.batch_size)
    idx05 = max(0, int(0.05 * (B - 1)))
    idx95 = min(B - 1, int(0.95 * (B - 1)))
    s_ret_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    ema_decay = torch.tensor(0.0, dtype=torch.float32, device=device)
    diag_buf = torch.zeros((9,), dtype=torch.float32, device=device)

    def run_learner_cycle() -> None:
        for step_i in range(grad_steps_per_cycle):
            if use_hist:
                assert hist_buffer is not None
                o, no, a, r, d = hist_buffer.sample_features(
                    B, mean_gpu, inv_std_gpu, delta_inv_rms_gpu, cfg.obs_clip, cfg.delta_clip
                )
            else:
                assert buffer is not None
                idx = buffer.sample_indices(B)
                o = torch.clamp((buffer.obs[idx] - mean_gpu) * inv_std_gpu, -cfg.obs_clip, cfg.obs_clip)
                no = torch.clamp((buffer.next_obs[idx] - mean_gpu) * inv_std_gpu, -cfg.obs_clip, cfg.obs_clip)
                a = buffer.act[idx]
                r = buffer.rew[idx]
                d = buffer.term[idx]

            with torch.no_grad():
                na, nlp, _ = actor.sample(no)
                alpha_val = log_alpha.exp()
                min_tq = critic_target.min_q(no, na, val_dist) - alpha_val * nlp
                target_q = r + cfg.gamma * (1.0 - d) * min_tq
                p_tgt = val_dist.encode(target_q)

            ql1, ql2 = critic.forward_logits(o, a)
            critic_loss = val_dist.ce_from_probs(ql1, p_tgt) + val_dist.ce_from_probs(ql2, p_tgt)

            critic_opt.zero_grad(set_to_none=False)
            critic_loss.backward()
            if step_i == grad_steps_per_cycle - 1:
                with torch.no_grad():
                    c_gn = torch.linalg.vector_norm(
                        torch.stack([torch.linalg.vector_norm(p.grad.detach()) for p in critic_params])
                    )
                    q_pred_m = 0.5 * (val_dist.decode(ql1.detach()) + val_dist.decode(ql2.detach()))
            nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm, foreach=use_foreach)
            critic_opt.step()

            with torch.no_grad():
                project_simbav2_weights(crit_row_w, crit_col_w)
                torch._foreach_lerp_(crit_tp_t, crit_p_t, cfg.tau)
                project_simbav2_weights(crit_t_row_w, crit_t_col_w)

            for p in critic_params:
                p.requires_grad_(False)

            pi_a, mean_lp, lstd = actor.sample(o)
            min_pq = critic.min_q(o, pi_a, val_dist)

            with torch.no_grad():
                qd = min_pq.detach()
                sq, _ = torch.sort(qd)
                span_b = torch.clamp(torch.maximum(sq[idx95] - sq[idx05], 2.0 * qd.std()), min=0.25)
                s_ret_ema.mul_(ema_decay).add_((1.0 - ema_decay) * span_b)
                s_eff = torch.clamp(s_ret_ema, min=0.25)
                ema_decay.fill_(0.99)

            alpha_det = log_alpha.exp().detach()
            actor_loss = (alpha_det * mean_lp - (min_pq / s_eff)).mean()

            actor_opt.zero_grad(set_to_none=False)
            actor_loss.backward()
            if step_i == grad_steps_per_cycle - 1:
                with torch.no_grad():
                    a_gn = torch.linalg.vector_norm(
                        torch.stack([torch.linalg.vector_norm(p.grad.detach()) for p in actor_params])
                    )
            nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=use_foreach)
            actor_opt.step()

            with torch.no_grad():
                project_simbav2_weights(act_row_w, act_col_w)
                torch._foreach_lerp_(act_ema_p_t, act_p_t, cfg.tau)
                project_simbav2_weights(act_ema_row_w, act_ema_col_w)

            for p in critic_params:
                p.requires_grad_(True)

            alpha_loss = -(log_alpha * (mean_lp.detach().mean() + target_entropy_per_dim))
            alpha_opt.zero_grad(set_to_none=False)
            alpha_loss.backward()
            alpha_opt.step()
            with torch.no_grad():
                log_alpha.clamp_(math.log(cfg.min_alpha), math.log(cfg.max_alpha))

        with torch.no_grad():
            diag_buf[0] = critic_loss.detach()
            diag_buf[1] = actor_loss.detach()
            diag_buf[2] = log_alpha.exp().detach().squeeze(0)
            diag_buf[3] = q_pred_m.mean().detach()
            diag_buf[4] = s_ret_ema.detach()
            diag_buf[5] = lstd.detach().mean()
            diag_buf[6] = c_gn.detach()
            diag_buf[7] = a_gn.detach()

    learner_graph: Optional[torch.cuda.CUDAGraph] = None

    def capture_graph() -> torch.cuda.CUDAGraph:
        for p in all_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        run_learner_cycle()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                run_learner_cycle()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run_learner_cycle()
        return g

    if batch_env is not None:
        obs = batch_env.reset(seed=seed * 10_000 + 1).astype(np.float32)
    else:
        obs = np.stack([e.reset(seed=seed * 10_000 + 1 + i * 997)[0] for i, e in enumerate(envs)], axis=0).astype(
            np.float32
        )
    obs_rms.update(obs)
    sync_rms_to_gpu()

    t_start = time.perf_counter()
    checkpoints: List[Dict[str, Any]] = []

    ev0 = evaluate_policy(task_id, _make_eval_actor(), num_episodes=cfg.eval_episodes)
    ckpt0 = {"step": 0, "wall_time_sec": round(float(time.perf_counter() - t_start), 2), **ev0}
    checkpoints.append(ckpt0)
    if verbose:
        print(
            f"[{cfg.algo_name} | {task_id} | seed={seed}] step=0/{budget_steps} "
            f"IQM={ev0['iqm_return']:.2f} params={total_trainable_params/1e6:.2f}M UTD={actual_utd:.3f}",
            flush=True,
        )

    effective_warmup = min(int(cfg.warmup_steps), max(512, budget_steps // 2))
    env_steps = 0
    next_eval_step = eval_interval
    total_grad_updates = 0
    nan_detected = False

    next_obs_buf = np.empty_like(obs)
    rew_buf = np.empty((num_envs,), dtype=np.float32)
    term_buf = np.empty((num_envs,), dtype=np.float32)
    done_buf = np.empty((num_envs,), dtype=bool)
    rms_staging: List[np.ndarray] = []

    hist_obs_env = np.repeat(obs[:, None, :], W_hist, axis=1) if use_hist else np.empty((0,), dtype=np.float32)
    hist_act_env = np.zeros((num_envs, max(0, W_hist - 1), act_dim), dtype=np.float32) if use_hist else np.empty((0,), dtype=np.float32)
    ar_rng = np.random.default_rng(seed * 7919 + 41)
    if num_envs > 1:
        ar_taus = np.geomspace(1.0, 16.0, num_envs).astype(np.float32)[:, None]
        ar_rhos = (1.0 - 1.0 / ar_taus).astype(np.float32)
    else:
        ar_rhos = np.array([[0.5]], dtype=np.float32)
    ar_innov = np.sqrt(np.maximum(1.0 - ar_rhos * ar_rhos, 0.0)).astype(np.float32)
    ar1_eps = ar_rng.standard_normal((num_envs, act_dim)).astype(np.float32)

    while env_steps < budget_steps:
        chunk_steps = min(int(cfg.collect_steps_per_env), (budget_steps - env_steps) // num_envs)
        for _ in range(chunk_steps):
            if cfg.use_ar1_noise:
                ar1_eps = ar_rhos * ar1_eps + ar_innov * ar_rng.standard_normal((num_envs, act_dim)).astype(np.float32)
            if env_steps < effective_warmup:
                if cfg.use_ar1_noise:
                    acts = np.tanh(1.15 * ar1_eps).astype(np.float32)
                elif batch_env is not None:
                    acts = np.random.uniform(-1.0, 1.0, size=(num_envs, act_dim)).astype(np.float32)
                else:
                    acts = np.stack([e.action_space.sample() for e in envs], axis=0).astype(np.float32)
            else:
                with torch.no_grad():
                    if use_hist:
                        raw_d_t = torch.as_tensor(
                            hist_obs_env[:, 1:] - hist_obs_env[:, :-1], dtype=torch.float32, device=device
                        )
                        no_cur_t = torch.clamp(
                            (torch.as_tensor(hist_obs_env[:, -1], dtype=torch.float32, device=device) - mean_gpu)
                            * inv_std_gpu,
                            -cfg.obs_clip,
                            cfg.obs_clip,
                        )
                        nd_t = torch.clamp(raw_d_t * delta_inv_rms_gpu, -cfg.delta_clip, cfg.delta_clip)
                        ha_t = torch.as_tensor(hist_act_env, dtype=torch.float32, device=device)
                        feat_t = torch.cat([no_cur_t, nd_t.reshape(num_envs, -1), ha_t.reshape(num_envs, -1)], dim=-1)
                    else:
                        feat_t = torch.clamp(
                            (torch.as_tensor(obs, dtype=torch.float32, device=device) - mean_gpu) * inv_std_gpu,
                            -cfg.obs_clip,
                            cfg.obs_clip,
                        )
                    if cfg.use_ar1_noise:
                        mu_t, lstd_t = actor(feat_t)
                        ar1_t = torch.as_tensor(ar1_eps, dtype=torch.float32, device=device)
                        acts_t = torch.tanh(mu_t + lstd_t.exp() * ar1_t)
                    else:
                        acts_t, _, _ = actor.sample(feat_t)
                    acts = acts_t.cpu().numpy().astype(np.float32)

            if batch_env is not None:
                nobs_np, robs_np, rew_np, term_np, done_np = batch_env.step(acts)
                if use_hist:
                    assert hist_buffer is not None
                    hist_buffer.add_step(obs, acts, rew_np, nobs_np, term_np, done_np)
                    d_valid = nobs_np[~done_np] - obs[~done_np]
                    update_delta_rms(d_valid)
                else:
                    assert buffer is not None
                    buffer.add_batch(obs, acts, rew_np, nobs_np, term_np)
                if cfg.use_ar1_noise and np.any(done_np):
                    ar1_eps[done_np] = ar_rng.standard_normal((int(np.sum(done_np)), act_dim)).astype(np.float32)
                if use_hist:
                    hist_act_env[:, :-1] = hist_act_env[:, 1:]
                    hist_act_env[:, -1] = acts
                    hist_obs_env[:, :-1] = hist_obs_env[:, 1:]
                    hist_obs_env[:, -1] = robs_np
                    for env_i in np.where(done_np)[0]:
                        hist_obs_env[env_i] = robs_np[env_i][None, :]
                        hist_act_env[env_i].fill(0.0)
                obs = robs_np
                obs_rms.update(robs_np)
                sync_rms_to_gpu()
            else:
                for i, e in enumerate(envs):
                    no, r, term, trunc, _ = e.step(acts[i])
                    next_obs_buf[i] = no
                    rew_buf[i] = float(r)
                    term_buf[i] = 1.0 if term else 0.0
                    done_buf[i] = bool(term or trunc)
                    rms_staging.append(no)

                robs_l = next_obs_buf.copy()
                for i, d_flag in enumerate(done_buf):
                    if d_flag:
                        ro, _ = envs[i].reset()
                        robs_l[i] = ro
                        rms_staging.append(ro)
                        if cfg.use_ar1_noise:
                            ar1_eps[i] = ar_rng.standard_normal((act_dim,)).astype(np.float32)

                if use_hist:
                    assert hist_buffer is not None
                    hist_buffer.add_step(obs, acts, rew_buf, next_obs_buf, term_buf, done_buf)
                    update_delta_rms(next_obs_buf[~done_buf] - obs[~done_buf])
                    hist_act_env[:, :-1] = hist_act_env[:, 1:]
                    hist_act_env[:, -1] = acts
                    hist_obs_env[:, :-1] = hist_obs_env[:, 1:]
                    hist_obs_env[:, -1] = robs_l
                    for env_i in np.where(done_buf)[0]:
                        hist_obs_env[env_i] = robs_l[env_i][None, :]
                        hist_act_env[env_i].fill(0.0)
                else:
                    assert buffer is not None
                    buffer.add_batch(obs, acts, rew_buf, next_obs_buf, term_buf)
                obs = robs_l

            env_steps += num_envs

        if len(rms_staging) >= 64:
            obs_rms.update(np.stack(rms_staging, axis=0))
            rms_staging.clear()
            sync_rms_to_gpu()

        if env_steps >= effective_warmup:
            if use_graph:
                if learner_graph is None:
                    learner_graph = capture_graph()
                    total_grad_updates += 3 * grad_steps_per_cycle
                else:
                    learner_graph.replay()
                    total_grad_updates += grad_steps_per_cycle
            else:
                run_learner_cycle()
                total_grad_updates += grad_steps_per_cycle

        while env_steps >= next_eval_step:
            if rms_staging:
                obs_rms.update(np.stack(rms_staging, axis=0))
                rms_staging.clear()
                sync_rms_to_gpu()

            d_cpu = diag_buf.detach().cpu().numpy()
            if not np.all(np.isfinite(d_cpu)):
                nan_detected = True
                raise FloatingPointError(f"NaN/Inf in SimBaV2-SAC at step {env_steps}: {d_cpu}")

            t_ev = time.perf_counter()
            ev = evaluate_policy(
                task_id, _make_eval_actor(), num_episodes=cfg.eval_episodes
            )
            ev_sec = float(time.perf_counter() - t_ev)
            elapsed = float(time.perf_counter() - t_start)
            sps = float(env_steps / max(elapsed, 1e-6))

            ckpt = {
                "step": int(next_eval_step),
                "wall_time_sec": round(elapsed, 2),
                "eval_sec": round(ev_sec, 2),
                "sps": round(sps, 1),
                "critic_loss": round(float(d_cpu[0]), 4),
                "actor_loss": round(float(d_cpu[1]), 4),
                "alpha": round(float(d_cpu[2]), 5),
                "q_mean": round(float(d_cpu[3]), 3),
                "s_ret": round(float(d_cpu[4]), 3),
                "policy_log_std": round(float(d_cpu[5]), 3),
                "critic_grad_norm": round(float(d_cpu[6]), 3),
                "actor_grad_norm": round(float(d_cpu[7]), 3),
                **ev,
            }
            checkpoints.append(ckpt)
            if verbose:
                succ_str = f" Succ={ev['success_rate']:.1%}" if "success_rate" in ev else ""
                print(
                    f"[{cfg.algo_name} | {task_id} | seed={seed}] step={next_eval_step}/{budget_steps} "
                    f"IQM={ev['iqm_return']:.2f} Mean={ev['mean_return']:.2f}±{ev['std_return']:.1f}{succ_str} | "
                    f"Q={d_cpu[3]:.2f} Sret={d_cpu[4]:.2f} alpha={d_cpu[2]:.4f} lstd={d_cpu[5]:.2f} "
                    f"gnorm=({d_cpu[6]:.2f},{d_cpu[7]:.3f}) SPS={sps:.0f} t={elapsed:.1f}s",
                    flush=True,
                )

            if save_results and budget_override is None:
                save_run_result(
                    algo_name=cfg.algo_name,
                    task_id=task_id,
                    seed=seed,
                    checkpoints=checkpoints,
                    config={
                        **asdict(cfg),
                        "obs_dim": obs_dim,
                        "act_dim": act_dim,
                        "total_trainable_params": total_trainable_params,
                        "actual_utd": actual_utd,
                    },
                    extra_metrics={
                        "total_trainable_params": total_trainable_params,
                        "actual_utd": actual_utd,
                        "total_grad_updates": total_grad_updates,
                        "nan_detected": nan_detected,
                        "sps": round(sps, 1),
                    },
                    results_root=results_root,
                )
            next_eval_step += eval_interval

    if batch_env is not None:
        batch_env.close()
    else:
        for e in envs:
            e.close()

    total_wall = float(time.perf_counter() - t_start)
    out_path = None
    if save_results:
        out_path = save_run_result(
            algo_name=cfg.algo_name,
            task_id=task_id,
            seed=seed,
            checkpoints=checkpoints,
            config={
                **asdict(cfg),
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "total_trainable_params": total_trainable_params,
                "actual_utd": actual_utd,
            },
            extra_metrics={
                "total_trainable_params": total_trainable_params,
                "actual_utd": actual_utd,
                "total_grad_updates": total_grad_updates,
                "nan_detected": nan_detected,
                "final_sps": round(float(budget_steps / max(total_wall, 1e-6)), 1),
            },
            results_root=results_root,
        )
        if budget_override is None:
            ckpt_dir = Path(results_root) / "simbav2_ckpts"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            pt_path = ckpt_dir / f"{task_id}_seed{seed}.pt"
            torch.save(
                {
                    "algo_name": cfg.algo_name,
                    "task_id": task_id,
                    "seed": seed,
                    "obs_dim": obs_dim,
                    "act_dim": act_dim,
                    "config": asdict(cfg),
                    "total_trainable_params": total_trainable_params,
                    "actor_state_dict": actor.state_dict(),
                    "actor_ema_state_dict": actor_ema.state_dict(),
                    "critic_state_dict": critic.state_dict(),
                    "obs_rms_mean": obs_rms.mean.copy(),
                    "obs_rms_var": obs_rms.var.copy(),
                    "obs_rms_count": float(obs_rms.count),
                    "obs_clip": float(cfg.obs_clip),
                },
                pt_path,
            )
        if verbose:
            print(f"[{cfg.algo_name} | {task_id} | seed={seed}] Saved -> {out_path}", flush=True)

    return {
        "algo": cfg.algo_name,
        "task_id": task_id,
        "seed": seed,
        "total_trainable_params": total_trainable_params,
        "actual_utd": actual_utd,
        "out_path": str(out_path) if out_path else None,
        "checkpoints": checkpoints,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SimBaV2-SAC (ICML 2025 Hyperspherical Normalization Baseline)")
    p.add_argument("--algo", type=str, default="simbav2_sac")
    p.add_argument("--scale", type=str, default="1M", choices=["1M", "S", "M", "L"])
    p.add_argument("--task", type=str, required=True, choices=ALL_TASKS)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--budget-steps", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--results-root", type=str, default=str(RESULTS_ROOT))
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = make_simbav2_sac_scale_config(args.scale, algo_name=args.algo)
    for s in args.seeds:
        train_simbav2_sac(
            task_id=args.task,
            seed=int(s),
            cfg=cfg,
            budget_override=args.budget_steps,
            eval_interval_override=args.eval_interval,
            save_results=not args.no_save,
            results_root=Path(args.results_root),
            verbose=True,
        )


if __name__ == "__main__":
    main()
