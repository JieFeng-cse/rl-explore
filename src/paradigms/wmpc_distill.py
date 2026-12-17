"""
Unified World-Model Predictive Trajectory Synthesis & Action-Chunk Distillation
(WMPC-Distill: `wmpc_delib` & `wmpc_prior`).

Challenges five orthodoxies of Deep Reinforcement Learning with ONE fixed,
task-agnostic architecture and hyperparameter set across all 8 benchmark tasks:

1. Challenge Markov Point-State Input & Collinear Raw History Stacking:
   - Anti-collinear kinematic finite-difference + 2-step in-flight action queue +
     compact 32D causal 7-transition system-ID bottleneck mapped onto a
     256D Hyperspherical SimBa Latent State `z_t in S^{255}` (`||z_t||_2 = 1`).

2. Challenge Unstructured Reflexive 1-Step MLP Policy Structure:
   - Locally-Linear + Residual SimBa Action-Chunk Prior `pi_theta(A_{t:t+H} | z_t)`
     generating coherent `H=3`-step multi-step action chunks, paired with an
     Active Online GPU-Batched Hybrid First-Order + Temporally-Correlated MPPI
     World-Trajectory Synthesizer (`WMPCPlanner`).
   - Enables direct paired evaluation of:
     * `wmpc_delib`: Active test-time calibrated trust-region deliberative world
       planning (`EvalActor` executes online ensemble world-model lookahead +
       monotonic pessimistic gating before acting).
     * `wmpc_prior`: Purely reflexive single-pass feed-forward action-chunk prior
       distilled from the online & hindsight trajectory planner.

3. Challenge 1-Step Bellman MSE Bootstrapping:
   - Multi-Horizon (`N = 5, 20, 50`-step, weights `0.30, 0.25, 0.45`) Distributional
     Return Predictor over Exact-Expectation SymExp-Support Categorical Atoms
     (`v_i = symexp(b_i)`).
   - Preserves exact linearity of expectation across multi-step planning sums,
     bridges 50-step delayed rewards (`hopper_delayed50`) in one jump, anchors
     step-0 & step-H compound `lambda`-value (`0.30 * U(z_0, a_0) + 0.70 * R_H`)
     against delayed-termination illusions, and cuts bootstrap error amplification
     from `100x` (`gamma=0.99` 1-step TD) down to `4.31x` (`bar_gamma = 0.768`).

4. Challenge Score-Function Policy Gradients & Passive Actor-Critic:
   - Zero score-function policy gradients (`0` REINFORCE / PPO ratio).
   - Trains `pi_theta` jointly via:
     (a) Online + Fresh Hindsight Counterfactual Trajectory Re-Synthesis &
         Distillation (`WMPCPlanner` synthesizes non-local `H=3` action chunks `A*`
         and distills strictly improving chunks via supervised loss), and
     (b) Dimensionless return-normalized `H=3`-step compound differentiable
         pathwise rollouts through an `M=3` Batched Ensemble Hyperspherical World
         Model with epistemic uncertainty regularization.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.building_blocks import (
    RunningMeanStd,
    SimBaTrunk,
    l2_normalize,
    set_global_seed,
    symexp,
    symlog,
)
from src.envs.suite import ALL_TASKS, CORE_TASKS, TASK_SPECS, make_env
from src.eval.protocol import RESULTS_ROOT, EvalActor, evaluate_policy, save_run_result


@dataclass(frozen=True)
class WMPCDistillConfig:
    algo_name_delib: str = "wmpc_delib"
    algo_name_prior: str = "wmpc_prior"

    # Causal kinematic + hyperspherical latent architecture
    history_len: int = 8  # W=8 observations -> 7 causal (delta_o, act) transitions
    trans_embed_dim: int = 64
    context_dim: int = 32
    latent_dim: int = 256
    hidden_dim: int = 256
    num_blocks: int = 2
    ensemble_size: int = 3

    # World model & active trajectory planning horizons
    wm_horizon: int = 4
    plan_horizon: int = 3
    wm_step_decay: float = 0.85
    u0_anchor_weight: float = 0.30  # Compound lambda-return: 0.30 * U(z_0, a_0) + 0.70 * R_H

    # Multi-horizon SymExp-Support distributional return (eliminating 1-step MSE TD)
    gamma: float = 0.99
    h_short: int = 5
    h_med: int = 20
    h_long: int = 50
    w_short: float = 0.30
    w_med: float = 0.25
    w_long: float = 0.45
    num_bins: int = 101
    vmin_symlog: float = -10.0
    vmax_symlog: float = 10.0
    val_encoder_grad_scale: float = 0.25

    # Hybrid 1st-Order Gradient + Antithetic Correlated MPPI Trajectory Synthesizer
    train_mppi_pop: int = 64   # 2 anchors + 8 bold grad + 15*2 trust-region + 12*2 wide saddle-escape
    eval_mppi_pop: int = 40    # 2 anchors + 8 fine grad + 15*2 calibrated local trust-region
    mppi_elites: int = 10
    mppi_temp: float = 2.5
    hindsight_batch: int = 32
    hindsight_pop: int = 32
    hindsight_elites: int = 8
    beta_pess_train: float = 0.35
    beta_pess_eval: float = 0.55
    beta_lat: float = 0.06
    beta_novel: float = 0.20
    slew_penalty: float = 0.012
    prox_train_penalty: float = 0.025
    prox_eval_penalty: float = 0.08
    eval_improve_margin: float = 0.012

    # Supervised planner distillation + pathwise world optimization
    distill_weight: float = 1.0
    pathwise_weight: float = 1.0
    det_path_weight: float = 0.35
    entropy_coef: float = 2e-3
    actor_update_freq: int = 2
    pathwise_subbatch: int = 128

    # Optimization & collection throughput (exact 1.0 transition UTD = 256 dyn steps / env step)
    lr: float = 3e-4
    prior_lr_end_scale: float = 0.40
    encoder_lr_scale: float = 0.5
    tau: float = 0.01
    prior_ema_tau: float = 0.005
    max_grad_norm: float = 5.0
    batch_size: int = 256
    recency_frac: float = 0.50
    recency_window_rows: int = 3072  # 3072 * 8 = 24,576 recent transitions
    num_envs: int = 8
    grad_steps_per_iter: int = 2  # 2 sequence-world updates (2*4*256=2048 transitions) per 8 env steps
    warmup_steps: int = 5_000
    buffer_capacity: int = 500_000
    obs_clip: float = 10.0
    exec_noise_std: float = 0.08
    exec_noise_rho: float = 0.50
    eval_episodes: int = 16
    use_cuda_graph: bool = True
    use_compile: bool = True


def safe_atanh(a: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    ac = torch.clamp(a, -1.0 + eps, 1.0 - eps)
    return 0.5 * (torch.log1p(ac) - torch.log1p(-ac))


def safe_ensemble_std(x: torch.Tensor, dim: int = 0, eps: float = 1e-6) -> torch.Tensor:
    diff = x - x.mean(dim=dim, keepdim=True)
    return torch.sqrt(torch.mean(diff * diff, dim=dim) + eps)


class ZeroCenteredRMS:
    """Online RMS scale tracker without mean subtraction so 0 finite-difference stays strictly 0."""

    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-4, clip: float = 10.0):
        self.mean_sq = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)
        self.clip = float(clip)

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == len(self.mean_sq.shape):
            arr = arr[None, ...]
        batch_msq = np.mean(np.square(arr), axis=0)
        batch_n = arr.shape[0]
        tot = self.count + batch_n
        self.mean_sq = np.maximum((self.mean_sq * self.count + batch_msq * batch_n) / tot, 1e-6)
        self.count = tot


class SymExpSupportTwoHot(nn.Module):
    """
    Exact-Expectation Categorical Distribution over SymExp-spaced support atoms:
      v_i = symexp(b_i),  b_i = linspace(vmin, vmax, num_bins).
    Combines O(1) symlog bin lookup & scale invariance with exact zero-bias linear
    expectation decoding `sum_i p_i * v_i == E[G]`, avoiding Jensen collapse on
    sparse, delayed, and bimodal return distributions.
    """

    def __init__(self, num_bins: int = 101, vmin: float = -10.0, vmax: float = 10.0):
        super().__init__()
        self.num_bins = int(num_bins)
        bins = torch.linspace(vmin, vmax, self.num_bins)
        atoms = symexp(bins)
        self.register_buffer("bins", bins)
        self.register_buffer("atoms", atoms)
        self.step = float((vmax - vmin) / (self.num_bins - 1))

    def init_zero_centered_head(self, linear: nn.Linear, sharpness: float = 0.15) -> None:
        nn.init.zeros_(linear.weight)
        with torch.no_grad():
            linear.bias.copy_(-sharpness * self.bins.to(linear.bias.device).pow(2))

    def encode(self, target: torch.Tensor) -> torch.Tensor:
        v_min = self.atoms[0]
        v_max = self.atoms[-1]
        tgt_clamped = torch.clamp(target, v_min, v_max)
        y = torch.clamp(symlog(tgt_clamped), self.bins[0], self.bins[-1])
        idx = (y - self.bins[0]) / self.step
        lo = torch.clamp(idx.floor().long(), 0, self.num_bins - 2)
        hi = lo + 1
        v_lo = self.atoms[lo]
        v_hi = self.atoms[hi]
        denom = torch.clamp(v_hi - v_lo, min=1e-7)
        w_hi = torch.clamp((tgt_clamped - v_lo) / denom, 0.0, 1.0).unsqueeze(-1)
        two_hot = torch.zeros(*target.shape, self.num_bins, device=target.device, dtype=target.dtype)
        two_hot.scatter_add_(-1, lo.unsqueeze(-1), 1.0 - w_hi)
        two_hot.scatter_add_(-1, hi.unsqueeze(-1), w_hi)
        return two_hot

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        return torch.sum(probs * self.atoms, dim=-1)

    def loss_from_probs(
        self,
        logits: torch.Tensor,
        target_probs: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        ce = -torch.sum(target_probs * log_probs, dim=-1)
        if weights is not None:
            return torch.sum(ce * weights) / torch.clamp(weights.sum(), min=1.0)
        return torch.mean(ce)

    def loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        two_hot = self.encode(target.detach())
        return self.loss_from_probs(logits, two_hot, weights=weights)


class CausalHypersphericalEncoder(nn.Module):
    """
    Maps anti-collinear kinematic state `[norm_o_t, norm_delta_o_t, a_{t-1}, a_{t-2}]`
    plus 7-step causal transition history `(norm_delta_o, act)_{t-6:t}` onto the
    unit hypersphere `S^{latent_dim - 1}`.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_trans: int = 7,
        trans_embed_dim: int = 64,
        context_dim: int = 32,
        latent_dim: int = 256,
        hidden_dim: int = 256,
        num_blocks: int = 2,
    ):
        super().__init__()
        self.num_trans = int(num_trans)
        self.step_proj = nn.Sequential(
            nn.Linear(obs_dim + act_dim, trans_embed_dim),
            nn.LayerNorm(trans_embed_dim),
            nn.SiLU(),
        )
        self.temporal_mixer = nn.Sequential(
            nn.Linear(self.num_trans * trans_embed_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, context_dim),
        )
        kin_dim = 2 * obs_dim + 2 * act_dim + context_dim
        self.trunk = SimBaTrunk(
            in_dim=kin_dim,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            sphere_norm=False,
        )
        self.out_proj = (
            nn.Identity() if hidden_dim == latent_dim else nn.Linear(hidden_dim, latent_dim)
        )

    def forward(self, kin_feat: torch.Tensor, hist_trans: torch.Tensor) -> torch.Tensor:
        tok = self.step_proj(hist_trans).flatten(start_dim=-2)
        c_t = l2_normalize(self.temporal_mixer(tok))
        x = torch.cat([kin_feat, c_t], dim=-1)
        return l2_normalize(self.out_proj(self.trunk(x)))


class BatchedLinear(nn.Module):
    """Fused strided-batched Linear across M ensemble members via `torch.baddbmm`."""

    def __init__(self, ensemble_size: int, in_features: int, out_features: int, gain: float = 1.0):
        super().__init__()
        self.M = int(ensemble_size)
        self.weight = nn.Parameter(torch.empty((self.M, in_features, out_features)))
        self.bias = nn.Parameter(torch.zeros((self.M, 1, out_features)))
        for m in range(self.M):
            w_tmp = torch.empty((out_features, in_features))
            nn.init.orthogonal_(w_tmp, gain=gain)
            with torch.no_grad():
                self.weight[m].copy_(w_tmp.t())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, x, self.weight)


class BatchedLayerNorm(nn.Module):
    """Fused ATen `F.layer_norm` + per-member affine over `[M, N, D]` tensors."""

    def __init__(self, ensemble_size: int, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim = (int(dim),)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones((ensemble_size, 1, dim)))
        self.bias = nn.Parameter(torch.zeros((ensemble_size, 1, dim)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.dim, eps=self.eps) * self.weight + self.bias


class BatchedSimBaBlock(nn.Module):
    """Batched residual LayerNorm SimBa block across M ensemble members."""

    def __init__(self, ensemble_size: int, hidden_dim: int, expansion: int = 2):
        super().__init__()
        self.norm = BatchedLayerNorm(ensemble_size, hidden_dim)
        self.fc1 = BatchedLinear(
            ensemble_size, hidden_dim, hidden_dim * expansion, gain=math.sqrt(2.0)
        )
        self.fc2 = BatchedLinear(
            ensemble_size, hidden_dim * expansion, hidden_dim, gain=0.1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


class BatchedEnsembleWorldModel(nn.Module):
    """
    Unified M-member Hyperspherical Latent World Model predicting:
      - Residual tangent transition on S^{D-1}: `z_{t+1} = l2_normalize(z_t + delta_z)`
      - Step reward categorical logits (`SymExpSupportTwoHot`)
      - Continuation logit (`sigmoid -> P(not terminated)`)
    """

    def __init__(
        self,
        ensemble_size: int,
        latent_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        num_bins: int = 101,
        symexp_dist: Optional[SymExpSupportTwoHot] = None,
    ):
        super().__init__()
        self.M = int(ensemble_size)
        self.latent_dim = int(latent_dim)
        self.in_proj = BatchedLinear(self.M, latent_dim + act_dim, hidden_dim, gain=1.0)
        self.blocks = nn.ModuleList(
            [BatchedSimBaBlock(self.M, hidden_dim) for _ in range(num_blocks)]
        )
        self.out_norm = BatchedLayerNorm(self.M, hidden_dim)

        self.fc_dyn = BatchedLinear(self.M, hidden_dim, latent_dim, gain=0.1)
        self.fc_rew = BatchedLinear(self.M, hidden_dim, num_bins, gain=0.01)
        self.fc_cont = BatchedLinear(self.M, hidden_dim, 1, gain=0.01)

        with torch.no_grad():
            self.fc_rew.weight.zero_()
            if symexp_dist is not None:
                b_init = -0.15 * symexp_dist.bins.pow(2)
                self.fc_rew.bias.copy_(b_init.view(1, 1, -1).expand(self.M, 1, -1))
            self.fc_cont.bias.fill_(3.0)

    def step(self, z: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        za = torch.cat([z, a], dim=-1)
        h = self.in_proj(za)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        z_next = l2_normalize(z + self.fc_dyn(h))
        rew_logits = self.fc_rew(h)
        cont_logits = self.fc_cont(h).squeeze(-1)
        return z_next, rew_logits, cont_logits


class TwinDistributionalReturnNet(nn.Module):
    """
    Twin Multi-Horizon SymExp-Support Categorical Return Predictors U_1(z, a), U_2(z, a).
    Trained strictly on multi-step (5, 20, 50-step) distributional targets without 1-step MSE.
    """

    def __init__(
        self,
        latent_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        num_bins: int = 101,
        symexp_dist: Optional[SymExpSupportTwoHot] = None,
    ):
        super().__init__()
        in_dim = latent_dim + act_dim
        self.trunk1 = SimBaTrunk(in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks)
        self.head1 = nn.Linear(hidden_dim, num_bins)
        self.trunk2 = SimBaTrunk(in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks)
        self.head2 = nn.Linear(hidden_dim, num_bins)
        if symexp_dist is not None:
            symexp_dist.init_zero_centered_head(self.head1)
            symexp_dist.init_zero_centered_head(self.head2)

    def forward_logits(self, z: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        za = torch.cat([z, a], dim=-1)
        return self.head1(self.trunk1(za)), self.head2(self.trunk2(za))

    def predict_values(
        self,
        z: torch.Tensor,
        a: torch.Tensor,
        dist: SymExpSupportTwoHot,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        l1, l2 = self.forward_logits(z, a)
        return dist.decode(l1), dist.decode(l2)


class StructuredActionChunkPrior(nn.Module):
    """
    Locally-Linear + Residual SimBa Action-Chunk Generator `pi_theta(A_{t:t+H} | z_t)`:
      u(z) = W_lin * z + W_res * SimBa(z) in R^{H x d_a}.
    """

    LOG_STD_MIN = -4.5
    LOG_STD_MAX = 0.2

    def __init__(
        self,
        latent_dim: int,
        act_dim: int,
        plan_horizon: int = 3,
        hidden_dim: int = 256,
        num_blocks: int = 2,
    ):
        super().__init__()
        self.act_dim = int(act_dim)
        self.H = int(plan_horizon)
        out_dim = self.H * self.act_dim

        self.lin_skip = nn.Linear(latent_dim, out_dim)
        self.trunk = SimBaTrunk(in_dim=latent_dim, hidden_dim=hidden_dim, num_blocks=num_blocks)
        self.fc_res = nn.Linear(hidden_dim, out_dim)
        self.fc_log_std = nn.Linear(hidden_dim, out_dim)

        nn.init.orthogonal_(self.lin_skip.weight, gain=0.02)
        nn.init.zeros_(self.lin_skip.bias)
        nn.init.orthogonal_(self.fc_res.weight, gain=0.02)
        nn.init.zeros_(self.fc_res.bias)
        nn.init.orthogonal_(self.fc_log_std.weight, gain=0.01)
        nn.init.constant_(self.fc_log_std.bias, -1.0)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B_shape = z.shape[:-1]
        h = self.trunk(z)
        u = (self.lin_skip(z) + self.fc_res(h)).view(*B_shape, self.H, self.act_dim)
        log_std = torch.clamp(
            self.fc_log_std(h).view(*B_shape, self.H, self.act_dim),
            self.LOG_STD_MIN,
            self.LOG_STD_MAX,
        )
        return u, log_std

    def deterministic_chunk(self, z: torch.Tensor) -> torch.Tensor:
        u, _ = self.forward(z)
        return torch.tanh(u)

    def first_action(self, z: torch.Tensor) -> torch.Tensor:
        return self.deterministic_chunk(z)[..., 0, :]

    def sample_chunk(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, log_std = self.forward(z)
        std = log_std.exp()
        a_stoch = torch.tanh(u + std * torch.randn_like(u))
        a_det = torch.tanh(u)
        return a_stoch, a_det, log_std


class GPUEpisodeRingBuffer:
    """
    2D Time-Major `[T_cap, num_envs, ...]` GPU Ring Buffer storing transitions AND
    online synthesized action chunks `plan_chunk [H, d_a]` + `plan_adv`, supporting O(1),
    loop-free, CUDAGraph-safe causal sequence & multi-horizon target extraction.
    """

    def __init__(
        self,
        capacity: int,
        num_envs: int,
        obs_dim: int,
        act_dim: int,
        plan_horizon: int,
        device: torch.device,
    ):
        self.num_envs = int(num_envs)
        self.T_cap = max(int(math.ceil(capacity / self.num_envs)), 256)
        self.capacity = self.T_cap * self.num_envs
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.H = int(plan_horizon)
        self.device = device

        self.obs = torch.zeros((self.T_cap, self.num_envs, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((self.T_cap, self.num_envs, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((self.T_cap, self.num_envs, act_dim), dtype=torch.float32, device=device)
        self.plan_chunk = torch.zeros((self.T_cap, self.num_envs, self.H, act_dim), dtype=torch.float32, device=device)
        self.plan_adv = torch.zeros((self.T_cap, self.num_envs), dtype=torch.float32, device=device)
        self.rew = torch.zeros((self.T_cap, self.num_envs), dtype=torch.float32, device=device)
        self.term = torch.zeros((self.T_cap, self.num_envs), dtype=torch.float32, device=device)
        self.ep_id = torch.full((self.T_cap, self.num_envs), -1, dtype=torch.int64, device=device)

        self.t_ptr = 0
        self.t_size = 0

        self.t_head_gpu = torch.zeros((), dtype=torch.int64, device=device)
        self.t_size_gpu = torch.ones((), dtype=torch.int64, device=device)
        self.offsets_8 = torch.arange(-7, 1, dtype=torch.int64, device=device)
        self.offsets_7 = torch.arange(-6, 1, dtype=torch.int64, device=device)

    def add_step(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        plan_chunk_gpu: torch.Tensor,
        plan_adv_gpu: torch.Tensor,
        rew: np.ndarray,
        next_obs: np.ndarray,
        term: np.ndarray,
        ep_id: np.ndarray,
    ) -> None:
        row = self.t_ptr
        self.obs[row].copy_(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        self.act[row].copy_(torch.as_tensor(act, dtype=torch.float32, device=self.device))
        self.plan_chunk[row].copy_(plan_chunk_gpu)
        self.plan_adv[row].copy_(plan_adv_gpu)
        self.rew[row].copy_(torch.as_tensor(rew, dtype=torch.float32, device=self.device))
        self.next_obs[row].copy_(torch.as_tensor(next_obs, dtype=torch.float32, device=self.device))
        self.term[row].copy_(torch.as_tensor(term, dtype=torch.float32, device=self.device))
        self.ep_id[row].copy_(torch.as_tensor(ep_id, dtype=torch.int64, device=self.device))

        self.t_head_gpu.fill_(row)
        self.t_ptr = (row + 1) % self.T_cap
        self.t_size = min(self.t_size + 1, self.T_cap)
        self.t_size_gpu.fill_(self.t_size)

    def sample_anchors(
        self,
        batch_size: int,
        min_back: int = 4,
        recency_frac: float = 0.50,
        recency_window_rows: int = 3072,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = int(batch_size)
        B_rec = int(round(B * recency_frac))
        B_uni = B - B_rec

        max_back = torch.clamp(self.t_size_gpu - 1, min=min_back + 1)
        span_uni = (max_back - min_back + 1).to(torch.float64)
        u_uni = torch.rand((B_uni,), dtype=torch.float64, device=self.device)
        back_uni = min_back + torch.minimum((u_uni * span_uni).long(), max_back - min_back)

        rec_cap = torch.clamp(max_back, max=max(recency_window_rows, min_back + 8))
        span_rec = (rec_cap - min_back + 1).to(torch.float64)
        u_rec = torch.rand((B_rec,), dtype=torch.float64, device=self.device)
        back_rec = min_back + torch.minimum((u_rec * span_rec).long(), rec_cap - min_back)

        back = torch.cat([back_rec, back_uni], dim=0)
        t_idx = torch.remainder(self.t_head_gpu - back, self.T_cap)
        env_idx = torch.randint(0, self.num_envs, (B,), dtype=torch.int64, device=self.device)
        return t_idx, env_idx, back

    def build_causal_inputs(
        self,
        row_idx: torch.Tensor,
        env_idx: torch.Tensor,
        obs_mean: torch.Tensor,
        obs_inv_std: torch.Tensor,
        delta_inv_std: torch.Tensor,
        obs_clip: float,
        use_next: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = row_idx.shape[0]
        anchor_ep = self.ep_id[row_idx, env_idx]

        if not use_next:
            h_rows = torch.remainder(row_idx[:, None] + self.offsets_8[None, :], self.T_cap)
            h_envs = env_idx[:, None].expand(B, 8)
            same_ep = self.ep_id[h_rows, h_envs] == anchor_ep[:, None]
            raw_o = self.obs[h_rows, h_envs]
            raw_a = self.act[h_rows[:, :-1], h_envs[:, :-1]]
            valid_trans = (same_ep[:, 1:] & same_ep[:, :-1]).to(torch.float32)
        else:
            p_rows = torch.remainder(row_idx[:, None] + self.offsets_7[None, :], self.T_cap)
            p_envs = env_idx[:, None].expand(B, 7)
            same_prev = self.ep_id[p_rows, p_envs] == anchor_ep[:, None]
            true_col = torch.ones((B, 1), dtype=torch.bool, device=self.device)
            same_ep = torch.cat([same_prev, true_col], dim=1)
            prev_o = self.obs[p_rows, p_envs]
            curr_no = self.next_obs[row_idx, env_idx].unsqueeze(1)
            raw_o = torch.cat([prev_o, curr_no], dim=1)
            raw_a = self.act[p_rows, p_envs]
            valid_trans = (same_ep[:, 1:] & same_ep[:, :-1]).to(torch.float32)

        raw_delta = (raw_o[:, 1:] - raw_o[:, :-1]) * valid_trans.unsqueeze(-1)
        norm_delta = torch.clamp(raw_delta * delta_inv_std, -obs_clip, obs_clip) * valid_trans.unsqueeze(-1)
        valid_act = raw_a * valid_trans.unsqueeze(-1)

        curr_norm_o = torch.clamp((raw_o[:, -1] - obs_mean) * obs_inv_std, -obs_clip, obs_clip)
        curr_norm_do = norm_delta[:, -1]
        a_prev1 = valid_act[:, -1]
        a_prev2 = valid_act[:, -2]

        kin_feat = torch.cat([curr_norm_o, curr_norm_do, a_prev1, a_prev2], dim=-1)
        hist_trans = torch.cat([norm_delta, valid_act], dim=-1)
        return kin_feat, hist_trans, curr_norm_o, curr_norm_do


class WMPCPlanner:
    """
    Calibrated Hybrid First-Order + Antithetic Correlated MPPI World Planner.
    - Scores trajectories via Compound Lambda-Return (`0.30 * U(z_0, a_0) + 0.70 * R_H`)
      immunizing against delayed-termination illusions (`hopper_delayed50`).
    - Distinguishes wide non-local saddle-escape search during training/hindsight
      from calibrated local trust-region deliberation (`beta_pess=0.55`) at evaluation.
    """

    def __init__(
        self,
        world_model: BatchedEnsembleWorldModel,
        return_net: TwinDistributionalReturnNet,
        prior_net: StructuredActionChunkPrior,
        symexp_dist: SymExpSupportTwoHot,
        cfg: WMPCDistillConfig,
        act_dim: int,
        device: torch.device,
    ):
        self.wm = world_model
        self.ret_net = return_net
        self.prior = prior_net
        self.dist = symexp_dist
        self.cfg = cfg
        self.act_dim = int(act_dim)
        self.H = int(cfg.plan_horizon)
        self.M = int(cfg.ensemble_size)
        self.device = device
        self.grad_alphas_train = torch.tensor([0.05, 0.14, 0.32, 0.65], dtype=torch.float32, device=device)
        self.grad_alphas_eval = torch.tensor([0.03, 0.08, 0.16, 0.28], dtype=torch.float32, device=device)
        self.eval_margin_vec = torch.tensor(
            [[cfg.eval_improve_margin, 0.0, 0.0]], dtype=torch.float32, device=device
        )

    def evaluate_trajectories(
        self,
        z0: torch.Tensor,
        actions: torch.Tensor,
        prev_act: torch.Tensor,
        ret_scale: torch.Tensor,
        deterministic_eval: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, H, d_a = actions.shape
        BN = B * N
        M = self.M

        z0_bn = z0.unsqueeze(1).expand(B, N, -1).reshape(BN, -1)
        act_flat = actions.reshape(BN, H, d_a)

        # Direct 50-step-grounded Step-0 Value Anchor `U(z_0, a_0)` (single non-replicated `[BN, D]` pass!)
        u0_1, u0_2 = self.ret_net.predict_values(z0_bn, act_flat[:, 0, :], self.dist)
        u0_val = (0.75 * torch.minimum(u0_1, u0_2) + 0.25 * 0.5 * (u0_1 + u0_2)).unsqueeze(0)  # [1, BN]

        z = z0_bn.unsqueeze(0).expand(M, BN, -1).contiguous()
        cum_rew = torch.zeros((M, BN), dtype=torch.float32, device=self.device)
        discount = torch.ones((M, BN), dtype=torch.float32, device=self.device)
        lat_unc_sum = torch.zeros((BN,), dtype=torch.float32, device=self.device)

        for h in range(H):
            a_h = act_flat[:, h, :].unsqueeze(0).expand(M, BN, d_a)
            z_next, rew_logits, cont_logits = self.wm.step(z, a_h)
            r_h = self.dist.decode(rew_logits)
            c_h = torch.sigmoid(cont_logits)
            cum_rew = cum_rew + discount * r_h
            discount = discount * (self.cfg.gamma * c_h)
            lat_unc_sum = lat_unc_sum + safe_ensemble_std(z_next, dim=0).mean(dim=-1)
            z = z_next

        z_bar_H = l2_normalize(z.mean(dim=0))
        a_H = self.prior.first_action(z_bar_H)
        z_H_flat = z.reshape(M * BN, -1)
        a_H_rep = a_H.unsqueeze(0).expand(M, BN, d_a).reshape(M * BN, d_a)
        u1, u2 = self.ret_net.predict_values(z_H_flat, a_H_rep, self.dist)
        u_term = (0.75 * torch.minimum(u1, u2) + 0.25 * 0.5 * (u1 + u2)).view(M, BN)

        w_u0 = self.cfg.u0_anchor_weight
        R_ens = w_u0 * u0_val + (1.0 - w_u0) * (cum_rew + discount * u_term)
        R_mean = R_ens.mean(dim=0).view(B, N)
        R_std = safe_ensemble_std(R_ens, dim=0).view(B, N)
        lat_unc = (lat_unc_sum / float(H)).view(B, N)

        prev_exp = prev_act.unsqueeze(1).unsqueeze(2).expand(B, N, 1, d_a)
        seq_full = torch.cat([prev_exp, actions], dim=2)
        slew = (seq_full[:, :, 1:, :] - seq_full[:, :, :-1, :]).pow(2).mean(dim=(-2, -1))

        beta_pess = self.cfg.beta_pess_eval if deterministic_eval else self.cfg.beta_pess_train
        norm_val = (R_mean - beta_pess * R_std) / ret_scale
        if deterministic_eval:
            score = norm_val - self.cfg.beta_lat * lat_unc - self.cfg.slew_penalty * slew
        else:
            pop_spread = safe_ensemble_std(R_mean, dim=1).unsqueeze(1)
            flat_global = torch.clamp(1.0 - (ret_scale - 0.10) / 0.15, 0.0, 1.0)
            novelty_gate = flat_global / (1.0 + (pop_spread / 0.015).pow(2))
            eff_lat_coef = novelty_gate * self.cfg.beta_novel - (1.0 - novelty_gate) * self.cfg.beta_lat
            score = norm_val + eff_lat_coef * lat_unc - self.cfg.slew_penalty * slew

        return score, R_mean, lat_unc

    def _antithetic_ar1_noise(
        self,
        B: int,
        n_pairs: int,
        rho_hi: float = 0.88,
        rho_lo: float = 0.20,
    ) -> torch.Tensor:
        n_hi = n_pairs // 2
        n_lo = n_pairs - n_hi
        rhos = torch.cat(
            [
                torch.full((1, n_hi, 1), rho_hi, device=self.device),
                torch.full((1, n_lo, 1), rho_lo, device=self.device),
            ],
            dim=1,
        )
        scale = torch.sqrt(torch.clamp(1.0 - rhos * rhos, min=1e-4))
        xi = torch.randn((B, n_pairs, self.H, self.act_dim), device=self.device)
        eps_list = [xi[:, :, 0, :]]
        for h in range(1, self.H):
            eps_list.append(rhos * eps_list[-1] + scale * xi[:, :, h, :])
        eps = torch.stack(eps_list, dim=2)
        return torch.cat([eps, -eps], dim=1)

    def plan(
        self,
        z0: torch.Tensor,
        prev_plan: torch.Tensor,
        has_prev: torch.Tensor,
        prev_act: torch.Tensor,
        ret_scale: torch.Tensor,
        deterministic_eval: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = z0.shape[0]
        with torch.no_grad():
            u_prior, log_std_prior = self.prior(z0)
            a_prior = torch.tanh(u_prior)
            a_shift_raw = torch.cat([prev_plan[:, 1:, :], a_prior[:, -1:, :]], dim=1)
            a_shift = torch.where(has_prev > 0.5, a_shift_raw, a_prior)
            u_shift = safe_atanh(a_shift)
            u_blend = 0.5 * (u_prior + u_shift)

        with torch.enable_grad():
            u_anc = torch.stack([u_prior, u_blend], dim=1).detach().requires_grad_(True)
            s_anc, _, _ = self.evaluate_trajectories(
                z0.detach(),
                torch.tanh(u_anc),
                prev_act.detach(),
                ret_scale.detach(),
                deterministic_eval=deterministic_eval,
            )
            grad_u = torch.autograd.grad(s_anc.sum(), u_anc, create_graph=False)[0]
            rms_g = torch.sqrt(grad_u.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-8)
            g_dir = (grad_u / rms_g).detach()

        with torch.no_grad():
            alphas = self.grad_alphas_eval if deterministic_eval else self.grad_alphas_train
            u_grad = u_anc.detach()[:, :, None] + alphas[None, None, :, None, None] * g_dir[:, :, None]
            a_grad = torch.tanh(u_grad).reshape(B, 8, self.H, self.act_dim)

            if deterministic_eval:
                # Calibrated test-time local trust-region (`eval_mppi_pop = 40`)
                u_tr_center = u_anc.detach()[:, 1] + 0.08 * g_dir[:, 1]
                n_pairs_ev = (self.cfg.eval_mppi_pop - 10) // 2  # 15 pairs = 30
                std_ev = torch.clamp(0.55 * log_std_prior.exp(), 0.05, 0.22).unsqueeze(1)
                noise_ev = self._antithetic_ar1_noise(B, n_pairs_ev, rho_hi=0.82, rho_lo=0.20)
                a_samp_ev = torch.tanh(u_tr_center.unsqueeze(1) + std_ev * noise_ev)
                cands = torch.cat([a_prior.unsqueeze(1), a_shift.unsqueeze(1), a_grad, a_samp_ev], dim=1)
                prox_w = self.cfg.prox_eval_penalty
            else:
                # Bold train-time local + wide saddle-escape search (`train_mppi_pop = 64`)
                u_tr_center = u_anc.detach()[:, 1] + 0.14 * g_dir[:, 1]
                n_pairs = (self.cfg.train_mppi_pop - 10) // 2  # 27 pairs = 54
                p_tr = 15
                p_wide = n_pairs - p_tr
                std_tr = torch.clamp(log_std_prior.exp(), 0.10, 0.40).unsqueeze(1)
                a_samp_tr = torch.tanh(
                    u_tr_center.unsqueeze(1) + std_tr * self._antithetic_ar1_noise(B, p_tr, 0.80, 0.18)
                )
                a_samp_wide = torch.tanh(
                    u_prior.unsqueeze(1) + 0.60 * self._antithetic_ar1_noise(B, p_wide, 0.92, 0.35)
                )
                cands = torch.cat(
                    [a_prior.unsqueeze(1), a_shift.unsqueeze(1), a_grad, a_samp_tr, a_samp_wide], dim=1
                )
                prox_w = self.cfg.prox_train_penalty

            scores_raw, _, _ = self.evaluate_trajectories(
                z0, cands, prev_act, ret_scale, deterministic_eval=deterministic_eval
            )
            prox_pen = (cands - a_prior.unsqueeze(1)).pow(2).mean(dim=(-2, -1))
            scores = scores_raw - prox_w * prox_pen

            b_arange = torch.arange(B, device=self.device)
            det_scores = scores[:, :10]
            best_det_idx = det_scores.argmax(dim=1)
            best_det_cand = cands[b_arange, best_det_idx]

            top_vals, top_idx = torch.topk(scores, k=self.cfg.mppi_elites, dim=1)
            elites = torch.gather(
                cands,
                1,
                top_idx[:, :, None, None].expand(B, self.cfg.mppi_elites, self.H, self.act_dim),
            )
            adv = (top_vals - top_vals[:, 0:1]) / safe_ensemble_std(top_vals, dim=1, eps=1e-8).unsqueeze(1)
            w = F.softmax(self.cfg.mppi_temp * adv, dim=1)[:, :, None, None]
            mu_mppi = torch.sum(w * elites, dim=1)

            final_pool = torch.stack([a_prior, best_det_cand, mu_mppi], dim=1)
            final_raw, _, _ = self.evaluate_trajectories(
                z0, final_pool, prev_act, ret_scale, deterministic_eval=deterministic_eval
            )
            final_prox = (final_pool - a_prior.unsqueeze(1)).pow(2).mean(dim=(-2, -1))
            final_scores = final_raw - prox_w * final_prox
            if deterministic_eval:
                select_scores = final_scores + self.eval_margin_vec
            else:
                select_scores = final_scores

            win_idx = select_scores.argmax(dim=1)
            best_chunk = final_pool[b_arange, win_idx]
            win_adv = torch.clamp(final_raw[b_arange, win_idx] - final_raw[:, 0], min=0.0)
            return torch.clamp(best_chunk, -1.0, 1.0), win_adv

    def plan_hindsight_fast(
        self,
        z0: torch.Tensor,
        prev_act: torch.Tensor,
        ret_scale: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = z0.shape[0]
        with torch.no_grad():
            u_prior, log_std_prior = self.prior(z0)
            a_prior = torch.tanh(u_prior)

        with torch.enable_grad():
            u_anc = u_prior.detach().unsqueeze(1).requires_grad_(True)
            s_anc, _, _ = self.evaluate_trajectories(
                z0.detach(), torch.tanh(u_anc), prev_act.detach(), ret_scale.detach(), deterministic_eval=False
            )
            g_u = torch.autograd.grad(s_anc.sum(), u_anc, create_graph=False)[0]
            g_dir = (g_u / torch.sqrt(g_u.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-8)).detach()

        with torch.no_grad():
            a_grad = torch.tanh(u_anc.detach() + self.grad_alphas_train[None, :, None, None] * g_dir)
            u_tr = u_prior + 0.14 * g_dir[:, 0]

            n_pairs = (self.cfg.hindsight_pop - 6) // 2  # 13 pairs = 26
            p_loc = 7
            p_wide = n_pairs - p_loc
            std_loc = torch.clamp(log_std_prior.exp(), 0.12, 0.45).unsqueeze(1)
            a_samp = torch.cat(
                [
                    torch.tanh(u_tr.unsqueeze(1) + std_loc * self._antithetic_ar1_noise(B, p_loc, 0.80, 0.20)),
                    torch.tanh(u_prior.unsqueeze(1) + 0.60 * self._antithetic_ar1_noise(B, p_wide, 0.92, 0.35)),
                ],
                dim=1,
            )
            a_zero = torch.zeros((B, 1, self.H, self.act_dim), device=self.device)
            cands = torch.cat([a_prior.unsqueeze(1), a_zero, a_grad, a_samp], dim=1)

            # Score hindsight targets under pessimistic evaluation objective (no novelty bonus in distillation!)
            scores, _, _ = self.evaluate_trajectories(z0, cands, prev_act, ret_scale, deterministic_eval=True)
            b_arange = torch.arange(B, device=self.device)
            best_det = cands[b_arange, scores[:, :6].argmax(dim=1)]

            top_vals, top_idx = torch.topk(scores, k=self.cfg.hindsight_elites, dim=1)
            elites = torch.gather(
                cands,
                1,
                top_idx[:, :, None, None].expand(B, self.cfg.hindsight_elites, self.H, self.act_dim),
            )
            adv = (top_vals - top_vals[:, 0:1]) / safe_ensemble_std(top_vals, dim=1, eps=1e-8).unsqueeze(1)
            w = F.softmax(self.cfg.mppi_temp * adv, dim=1)[:, :, None, None]
            mu_mppi = torch.sum(w * elites, dim=1)

            final_pool = torch.stack([a_prior, best_det, mu_mppi], dim=1)
            final_scores, _, _ = self.evaluate_trajectories(
                z0, final_pool, prev_act, ret_scale, deterministic_eval=True
            )
            win_idx = final_scores.argmax(dim=1)
            best_chunk = final_pool[b_arange, win_idx]
            imp = torch.clamp(final_scores[b_arange, win_idx] - final_scores[:, 0], min=0.0)
            return torch.clamp(best_chunk, -1.0, 1.0), imp


class WMPCEvalActor(EvalActor):
    """
    100% GPU-Resident Causal State & Deliberative/Prior Evaluation Actor.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        cfg: WMPCDistillConfig,
        device: torch.device,
        step_runner: Callable[[torch.Tensor], torch.Tensor],
        reset_fn: Callable[[], None],
    ):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.cfg = cfg
        self.device = device
        self._step_runner = step_runner
        self._reset_fn = reset_fn

    def reset_episode(self) -> None:
        self._reset_fn()

    def act(self, obs: np.ndarray) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        act_t = self._step_runner(obs_t)
        return np.clip(act_t.cpu().numpy().astype(np.float32), -1.0, 1.0)


def clip_grad_norm_capturable(params: Tuple[nn.Parameter, ...], max_norm: float) -> torch.Tensor:
    grads = [p.grad for p in params if p.grad is not None]
    norms = torch.stack([torch.linalg.vector_norm(g.detach()) for g in grads])
    total_norm = torch.linalg.vector_norm(norms)
    clip_coef = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    torch._foreach_mul_(grads, clip_coef)
    return total_norm


def evaluate_safely(task_id: str, actor: EvalActor, num_episodes: int) -> Dict[str, float]:
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    try:
        return evaluate_policy(task_id, actor, num_episodes=num_episodes)
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state)


def train_wmpc_distill(
    task_id: str,
    seed: int = 0,
    cfg: WMPCDistillConfig = WMPCDistillConfig(),
    max_steps_override: Optional[int] = None,
    eval_both: bool = True,
    save_result: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    if task_id not in TASK_SPECS:
        raise ValueError(f"Unknown task_id={task_id}. Valid tasks: {ALL_TASKS}")

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    set_global_seed(seed)

    spec = TASK_SPECS[task_id]
    budget_steps = int(max_steps_override) if max_steps_override is not None else int(spec.budget_steps)
    eval_interval = int(spec.eval_interval)
    num_envs = int(cfg.num_envs)
    assert budget_steps % num_envs == 0, f"budget_steps ({budget_steps}) must be divisible by num_envs ({num_envs})"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    envs = [make_env(task_id, seed=seed * 10_000 + i * 997) for i in range(num_envs)]
    obs_dim = int(envs[0].observation_space.shape[0])
    act_dim = int(envs[0].action_space.shape[0])

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    delta_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.obs_clip)

    obs_mean_gpu = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
    obs_inv_std_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    delta_inv_std_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    ret_scale_gpu = torch.tensor(0.10, dtype=torch.float32, device=device)
    ret_scale_init_gpu = torch.zeros((), dtype=torch.float32, device=device)

    def sync_rms_to_gpu() -> None:
        obs_mean_gpu.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=device))
        obs_inv_std_gpu.copy_(
            torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=device) + 1e-8)
        )
        delta_inv_std_gpu.copy_(
            torch.rsqrt(torch.as_tensor(delta_rms.mean_sq, dtype=torch.float32, device=device) + 1e-8)
        )

    symexp_dist = SymExpSupportTwoHot(
        num_bins=cfg.num_bins,
        vmin=cfg.vmin_symlog,
        vmax=cfg.vmax_symlog,
    ).to(device)

    encoder = CausalHypersphericalEncoder(
        obs_dim=obs_dim,
        act_dim=act_dim,
        num_trans=cfg.history_len - 1,
        trans_embed_dim=cfg.trans_embed_dim,
        context_dim=cfg.context_dim,
        latent_dim=cfg.latent_dim,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
    ).to(device)
    encoder_targ = copy.deepcopy(encoder).to(device)
    for p in encoder_targ.parameters():
        p.requires_grad_(False)

    world_model = BatchedEnsembleWorldModel(
        ensemble_size=cfg.ensemble_size,
        latent_dim=cfg.latent_dim,
        act_dim=act_dim,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
        num_bins=cfg.num_bins,
        symexp_dist=symexp_dist,
    ).to(device)

    kin_decoder = nn.Linear(cfg.latent_dim, 2 * obs_dim).to(device)
    nn.init.orthogonal_(kin_decoder.weight, gain=0.5)
    nn.init.zeros_(kin_decoder.bias)

    return_net = TwinDistributionalReturnNet(
        latent_dim=cfg.latent_dim,
        act_dim=act_dim,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
        num_bins=cfg.num_bins,
        symexp_dist=symexp_dist,
    ).to(device)
    return_targ = copy.deepcopy(return_net).to(device)
    for p in return_targ.parameters():
        p.requires_grad_(False)

    prior = StructuredActionChunkPrior(
        latent_dim=cfg.latent_dim,
        act_dim=act_dim,
        plan_horizon=cfg.plan_horizon,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
    ).to(device)
    prior_ema = copy.deepcopy(prior).to(device)
    for p in prior_ema.parameters():
        p.requires_grad_(False)

    planner_online = WMPCPlanner(
        world_model=world_model,
        return_net=return_targ,
        prior_net=prior_ema,
        symexp_dist=symexp_dist,
        cfg=cfg,
        act_dim=act_dim,
        device=device,
    )

    use_graph = bool(cfg.use_cuda_graph and device.type == "cuda")
    use_compile = bool(cfg.use_compile and device.type == "cuda")

    prior_lr_gpu = torch.tensor(cfg.lr, dtype=torch.float32, device=device)

    world_val_opt = torch.optim.AdamW(
        [
            {"params": list(encoder.parameters()), "lr": cfg.lr * cfg.encoder_lr_scale, "weight_decay": 1e-4},
            {"params": list(world_model.parameters()), "lr": cfg.lr, "weight_decay": 1e-4},
            {"params": list(kin_decoder.parameters()), "lr": cfg.lr, "weight_decay": 1e-4},
            {"params": list(return_net.parameters()), "lr": cfg.lr, "weight_decay": 1e-4},
        ],
        capturable=use_graph,
    )
    prior_opt = torch.optim.AdamW(
        prior.parameters(),
        lr=prior_lr_gpu if use_graph else cfg.lr,
        weight_decay=1e-4,
        capturable=use_graph,
    )

    wv_params = (
        *encoder.parameters(),
        *world_model.parameters(),
        *kin_decoder.parameters(),
        *return_net.parameters(),
    )
    prior_params = tuple(prior.parameters())
    enc_params = tuple(encoder.parameters())
    enc_targ_params = tuple(encoder_targ.parameters())
    ret_params = tuple(return_net.parameters())
    ret_targ_params = tuple(return_targ.parameters())
    pri_params = tuple(prior.parameters())
    pri_ema_params = tuple(prior_ema.parameters())

    buf_cap = max(min(int(cfg.buffer_capacity), budget_steps + num_envs * 64), cfg.batch_size * 16)
    buffer = GPUEpisodeRingBuffer(
        capacity=buf_cap,
        num_envs=num_envs,
        obs_dim=obs_dim,
        act_dim=act_dim,
        plan_horizon=cfg.plan_horizon,
        device=device,
    )

    N_max = int(cfg.h_long)
    fut_offsets = torch.arange(0, N_max, dtype=torch.int64, device=device)
    gammas = (cfg.gamma ** fut_offsets.to(torch.float32))
    gamma_pows = (cfg.gamma ** torch.arange(0, N_max + 1, dtype=torch.float32, device=device))
    wm_weights = torch.tensor(
        [cfg.wm_step_decay ** k for k in range(cfg.wm_horizon)], dtype=torch.float32, device=device
    )
    chunk_weights = torch.tensor(
        [0.90 ** h for h in range(cfg.plan_horizon)], dtype=torch.float32, device=device
    ).view(1, cfg.plan_horizon, 1)

    diag_buf = torch.zeros((13,), dtype=torch.float32, device=device)

    plan_fn = planner_online.plan
    hindsight_fn = planner_online.plan_hindsight_fast
    if use_compile:
        plan_fn = torch.compile(plan_fn)
        hindsight_fn = torch.compile(hindsight_fn)

    def run_grad_updates(n_updates: int) -> None:
        B = cfg.batch_size
        B_rec = int(round(B * cfg.recency_frac))
        B_sub = min(cfg.pathwise_subbatch, B)
        B_h = min(cfg.hindsight_batch, B - B_rec)
        M = cfg.ensemble_size
        K = cfg.wm_horizon
        H = cfg.plan_horizon

        distill_loss_last = diag_buf[7]
        path_obj_last = diag_buf[8]
        imp_adv_last = diag_buf[9]
        log_std_last = diag_buf[10]
        pi_gn_last = diag_buf[12]

        for step_i in range(n_updates):
            t_idx, env_idx, back = buffer.sample_anchors(
                batch_size=B,
                min_back=K,
                recency_frac=cfg.recency_frac,
                recency_window_rows=cfg.recency_window_rows,
            )
            anchor_ep = buffer.ep_id[t_idx, env_idx]

            f_rows = torch.remainder(t_idx[:, None] + fut_offsets[None, :], buffer.T_cap)
            f_envs = env_idx[:, None].expand(B, N_max)
            valid_50 = (fut_offsets[None, :] <= back[:, None]) & (
                buffer.ep_id[f_rows, f_envs] == anchor_ep[:, None]
            )
            valid_50_f = valid_50.to(torch.float32)
            rew_50 = buffer.rew[f_rows, f_envs] * valid_50_f

            with torch.no_grad():
                horizons = (cfg.h_short, cfg.h_med, cfg.h_long)
                h_weights = (cfg.w_short, cfg.w_med, cfg.w_long)

                boot_rows_list = []
                boot_disc_list = []
                r_sum_list = []
                for h_len in horizons:
                    L_h = valid_50_f[:, :h_len].sum(dim=1).long().clamp(min=1)
                    r_sum_list.append(torch.sum(rew_50[:, :h_len] * gammas[None, :h_len], dim=1))
                    last_row = torch.remainder(t_idx + L_h - 1, buffer.T_cap)
                    boot_rows_list.append(last_row)
                    boot_disc_list.append(gamma_pows[L_h] * (1.0 - buffer.term[last_row, env_idx]))

                all_next_rows = torch.cat(boot_rows_list + [f_rows[:, k] for k in range(K)], dim=0)
                all_next_envs = env_idx.repeat(3 + K)
                kin_all, hist_all, norm_no_all, norm_ndo_all = buffer.build_causal_inputs(
                    all_next_rows,
                    all_next_envs,
                    obs_mean_gpu,
                    obs_inv_std_gpu,
                    delta_inv_std_gpu,
                    cfg.obs_clip,
                    use_next=True,
                )
                z_targ_all = encoder_targ(kin_all, hist_all)

                z_boots = z_targ_all[: 3 * B]
                a_boots = prior_ema.first_action(z_boots)
                u1_b, u2_b = return_targ.predict_values(z_boots, a_boots, symexp_dist)
                u_boots = torch.minimum(u1_b, u2_b).view(3, B)

                p_target = torch.zeros((B, cfg.num_bins), dtype=torch.float32, device=device)
                g_expectation = torch.zeros((B,), dtype=torch.float32, device=device)
                for idx_h, h_w in enumerate(h_weights):
                    G_h = r_sum_list[idx_h] + boot_disc_list[idx_h] * u_boots[idx_h]
                    p_target = p_target + h_w * symexp_dist.encode(G_h)
                    g_expectation = g_expectation + h_w * G_h

                z_targ_roll = z_targ_all[3 * B :].view(K, B, -1)
                kin_tgt_roll = torch.cat([norm_no_all[3 * B :], norm_ndo_all[3 * B :]], dim=-1).view(
                    K, B, 2 * obs_dim
                )

                g_sorted, _ = torch.sort(g_expectation)
                span_batch = torch.clamp(
                    g_sorted[int(0.95 * (B - 1))] - g_sorted[int(0.05 * (B - 1))], min=0.10
                )
                new_scale = torch.where(
                    ret_scale_init_gpu < 0.5,
                    span_batch,
                    0.99 * ret_scale_gpu + 0.01 * span_batch,
                )
                ret_scale_gpu.copy_(torch.clamp(new_scale, min=0.10))
                ret_scale_init_gpu.fill_(1.0)

            # ---------------- 1. World Model + Multi-Horizon Return Update ----------------
            world_val_opt.zero_grad(set_to_none=False)

            kin_0, hist_0, _, _ = buffer.build_causal_inputs(
                t_idx,
                env_idx,
                obs_mean_gpu,
                obs_inv_std_gpu,
                delta_inv_std_gpu,
                cfg.obs_clip,
                use_next=False,
            )
            z_0 = encoder(kin_0, hist_0)

            sim_mat = torch.matmul(z_0, z_0.t())
            unif_loss = torch.log(torch.mean(torch.exp(4.0 * sim_mat - 4.0)) + 1e-8)

            boot_w = torch.empty((M, B), dtype=torch.float32, device=device).exponential_(1.0)
            boot_w = torch.clamp(boot_w, 0.2, 3.0)
            boot_w = boot_w / boot_w.mean(dim=-1, keepdim=True)

            z_roll = z_0.unsqueeze(0).expand(M, B, -1).contiguous()
            dyn_loss = torch.zeros((), dtype=torch.float32, device=device)
            rew_loss = torch.zeros((), dtype=torch.float32, device=device)
            cont_loss = torch.zeros((), dtype=torch.float32, device=device)
            kin_loss = torch.zeros((), dtype=torch.float32, device=device)
            cos_step1 = torch.zeros((), dtype=torch.float32, device=device)

            for k in range(K):
                row_k = f_rows[:, k]
                mask_k = valid_50_f[:, k]
                a_k = buffer.act[row_k, env_idx]
                r_k = buffer.rew[row_k, env_idx]
                cont_tgt_k = 1.0 - buffer.term[row_k, env_idx]

                z_next_pred, rew_logits_k, cont_logits_k = world_model.step(
                    z_roll, a_k.unsqueeze(0).expand(M, B, act_dim)
                )

                w_mk = boot_w * mask_k.unsqueeze(0)
                w_sum = torch.clamp(w_mk.sum(), min=1.0)

                cos_sim = torch.sum(z_next_pred * z_targ_roll[k].unsqueeze(0), dim=-1)
                if k == 0:
                    cos_step1 = cos_sim.detach().mean()

                step_w = wm_weights[k]
                dyn_loss = dyn_loss + step_w * (torch.sum((1.0 - cos_sim) * w_mk) / w_sum)
                rew_loss = rew_loss + step_w * symexp_dist.loss(
                    rew_logits_k, r_k.unsqueeze(0).expand(M, B), weights=w_mk
                )
                bce_k = F.binary_cross_entropy_with_logits(
                    cont_logits_k, cont_tgt_k.unsqueeze(0).expand(M, B), reduction="none"
                )
                cont_loss = cont_loss + step_w * (torch.sum(bce_k * w_mk) / w_sum)

                kin_pred_k = kin_decoder(z_next_pred)
                kin_err_k = F.smooth_l1_loss(
                    kin_pred_k, kin_tgt_roll[k].unsqueeze(0).expand(M, B, -1), reduction="none"
                ).mean(dim=-1)
                kin_loss = kin_loss + step_w * (torch.sum(kin_err_k * w_mk) / w_sum)

                z_roll = z_next_pred

            wm_norm = wm_weights.sum()
            dyn_loss = dyn_loss / wm_norm
            rew_loss = rew_loss / wm_norm
            cont_loss = cont_loss / wm_norm
            kin_loss = kin_loss / wm_norm

            a_0 = buffer.act[t_idx, env_idx]
            z_for_val = cfg.val_encoder_grad_scale * z_0 + (1.0 - cfg.val_encoder_grad_scale) * z_0.detach()
            u1_logits, u2_logits = return_net.forward_logits(z_for_val, a_0)
            ret_loss = 0.5 * (
                symexp_dist.loss_from_probs(u1_logits, p_target)
                + symexp_dist.loss_from_probs(u2_logits, p_target)
            )

            total_wv_loss = (
                2.5 * dyn_loss
                + 1.0 * rew_loss
                + 0.5 * cont_loss
                + 0.5 * kin_loss
                + 0.02 * unif_loss
                + 1.0 * ret_loss
            )
            total_wv_loss.backward()
            wv_gn = clip_grad_norm_capturable(wv_params, cfg.max_grad_norm)
            world_val_opt.step()

            with torch.no_grad():
                torch._foreach_lerp_(enc_targ_params, enc_params, cfg.tau)
                torch._foreach_lerp_(ret_targ_params, ret_params, cfg.tau)

            # ---------------- 2. Delayed Policy Update: Hindsight Distillation + Compound Pathwise ----------------
            if (step_i + 1) % cfg.actor_update_freq == 0 or step_i == n_updates - 1:
                z_det = z_0.detach()
                prev_act_0 = kin_0[:, 2 * obs_dim : 2 * obs_dim + act_dim].detach()

                online_chunks = buffer.plan_chunk[t_idx[:B_rec], env_idx[:B_rec]]
                online_adv = buffer.plan_adv[t_idx[:B_rec], env_idx[:B_rec]]

                if step_i == n_updates - 1 and B_h > 0:
                    z_hind = z_det[B_rec : B_rec + B_h]
                    pa_hind = prev_act_0[B_rec : B_rec + B_h]
                    hind_chunks, hind_adv = hindsight_fn(z_hind, pa_hind, ret_scale_gpu)
                    target_chunks = torch.cat([online_chunks, hind_chunks], dim=0)
                    target_adv = torch.cat([online_adv, hind_adv], dim=0)
                    imp_adv_last = hind_adv.detach().mean()
                else:
                    target_chunks = online_chunks
                    target_adv = online_adv

                B_dist = target_chunks.shape[0]

                for p in world_model.parameters():
                    p.requires_grad_(False)
                for p in return_net.parameters():
                    p.requires_grad_(False)

                prior_opt.zero_grad(set_to_none=False)
                a_stoch, a_det, log_std = prior.sample_chunk(z_det)

                # Term A: Advantage-Gated Supervised Action-Chunk Distillation
                improve_mask = (target_adv > 1e-4).to(torch.float32)
                soft_w = improve_mask * (0.35 + 0.65 * torch.tanh(target_adv * 2.5))
                sq_err = ((a_det[:B_dist] - target_chunks).pow(2) * chunk_weights).mean(dim=(-2, -1))
                distill_loss = torch.sum(soft_w * sq_err) / float(max(B_dist, 1))

                # Term B: Single-Pass Fused `[B_sub stoch + B_sub det]` Compound Differentiable World Rollout
                z_sub = torch.cat([z_det[:B_sub], z_det[:B_sub]], dim=0)
                pa_sub = torch.cat([prev_act_0[:B_sub], prev_act_0[:B_sub]], dim=0)
                act_sub = torch.cat([a_stoch[:B_sub], a_det[:B_sub]], dim=0)
                N2 = 2 * B_sub

                # Direct 50-step-grounded Step-0 Value Anchor `U(z_0, a_0)`
                u0_p1, u0_p2 = return_net.predict_values(z_sub, act_sub[:, 0, :], symexp_dist)
                u0_pval = (0.75 * torch.minimum(u0_p1, u0_p2) + 0.25 * 0.5 * (u0_p1 + u0_p2)).unsqueeze(0)

                z_p = z_sub.unsqueeze(0).expand(M, N2, -1).contiguous()
                c_rew = torch.zeros((M, N2), dtype=torch.float32, device=device)
                disc = torch.ones((M, N2), dtype=torch.float32, device=device)
                l_unc = torch.zeros((N2,), dtype=torch.float32, device=device)

                for h in range(H):
                    ah = act_sub[:, h, :].unsqueeze(0).expand(M, N2, act_dim)
                    zn, rl, cl = world_model.step(z_p, ah)
                    rh = symexp_dist.decode(rl)
                    ch = torch.sigmoid(cl)
                    c_rew = c_rew + disc * rh
                    disc = disc * (cfg.gamma * ch)
                    l_unc = l_unc + safe_ensemble_std(zn, dim=0).mean(dim=-1)
                    z_p = zn

                zbar = l2_normalize(z_p.mean(dim=0))
                a_tail = prior.first_action(zbar)
                zp_flat = z_p.reshape(M * N2, -1)
                at_rep = a_tail.unsqueeze(0).expand(M, N2, act_dim).reshape(M * N2, act_dim)
                v1, v2 = return_net.predict_values(zp_flat, at_rep, symexp_dist)
                v_term = (0.75 * torch.minimum(v1, v2) + 0.25 * 0.5 * (v1 + v2)).view(M, N2)

                w_u0 = cfg.u0_anchor_weight
                R_m = w_u0 * u0_pval + (1.0 - w_u0) * (c_rew + disc * v_term)
                Rm_mean = R_m.mean(dim=0)
                Rm_std = safe_ensemble_std(R_m, dim=0)

                seq_f = torch.cat([pa_sub.unsqueeze(1), act_sub], dim=1)
                slew_p = (seq_f[:, 1:, :] - seq_f[:, :-1, :]).pow(2).mean(dim=(-2, -1))
                obj_all = (
                    (Rm_mean - cfg.beta_pess_train * Rm_std) / ret_scale_gpu.detach()
                    - cfg.beta_lat * (l_unc / float(H))
                    - cfg.slew_penalty * slew_p
                )
                path_obj = (
                    (1.0 - cfg.det_path_weight) * obj_all[:B_sub].mean()
                    + cfg.det_path_weight * obj_all[B_sub:].mean()
                )

                ent_bonus = log_std.mean()
                prior_loss = (
                    -cfg.pathwise_weight * path_obj
                    + cfg.distill_weight * distill_loss
                    - cfg.entropy_coef * ent_bonus
                )
                prior_loss.backward()
                pi_gn = clip_grad_norm_capturable(prior_params, cfg.max_grad_norm)
                prior_opt.step()

                for p in world_model.parameters():
                    p.requires_grad_(True)
                for p in return_net.parameters():
                    p.requires_grad_(True)

                with torch.no_grad():
                    torch._foreach_lerp_(pri_ema_params, pri_params, cfg.prior_ema_tau)
                    distill_loss_last = distill_loss.detach()
                    path_obj_last = path_obj.detach()
                    log_std_last = log_std.detach().mean()
                    pi_gn_last = pi_gn.detach()

        with torch.no_grad():
            u1_dec = symexp_dist.decode(u1_logits.detach())
            diag_buf[0] = cos_step1
            diag_buf[1] = rew_loss.detach()
            diag_buf[2] = kin_loss.detach()
            diag_buf[3] = ret_loss.detach()
            diag_buf[4] = u1_dec.mean()
            diag_buf[5] = g_expectation.mean()
            diag_buf[6] = ret_scale_gpu
            diag_buf[7] = distill_loss_last
            diag_buf[8] = path_obj_last
            diag_buf[9] = imp_adv_last
            diag_buf[10] = log_std_last
            diag_buf[11] = wv_gn.detach()
            diag_buf[12] = pi_gn_last

    # ---------------- CUDAGraph Runners for Learner, Train-Planner & 100% GPU EvalActors ----------------
    update_graph: Optional[torch.cuda.CUDAGraph] = None

    def capture_learner_graph() -> torch.cuda.CUDAGraph:
        for p in wv_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        for p in prior_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        if use_compile:
            run_grad_updates(cfg.grad_steps_per_iter)
            torch.cuda.synchronize()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                run_grad_updates(cfg.grad_steps_per_iter)
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run_grad_updates(cfg.grad_steps_per_iter)
        return g

    def build_eval_actor_gpu(deliberative: bool) -> WMPCEvalActor:
        s_obs_in = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
        s_prev_obs = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
        s_has_prev = torch.zeros((1,), dtype=torch.float32, device=device)
        s_prev_act1 = torch.zeros((1, act_dim), dtype=torch.float32, device=device)
        s_prev_act2 = torch.zeros((1, act_dim), dtype=torch.float32, device=device)
        s_hist_trans = torch.zeros((1, 7, obs_dim + act_dim), dtype=torch.float32, device=device)
        s_prev_plan = torch.zeros((1, cfg.plan_horizon, act_dim), dtype=torch.float32, device=device)
        s_has_plan = torch.zeros((1, 1, 1), dtype=torch.float32, device=device)
        s_out_act = torch.zeros((act_dim,), dtype=torch.float32, device=device)

        def _reset() -> None:
            s_prev_obs.zero_()
            s_has_prev.zero_()
            s_prev_act1.zero_()
            s_prev_act2.zero_()
            s_hist_trans.zero_()
            s_prev_plan.zero_()
            s_has_plan.zero_()

        def _step_op() -> None:
            raw_do = (s_obs_in - s_prev_obs) * s_has_prev
            norm_o = torch.clamp((s_obs_in - obs_mean_gpu) * obs_inv_std_gpu, -cfg.obs_clip, cfg.obs_clip).unsqueeze(0)
            norm_do = (
                torch.clamp(raw_do * delta_inv_std_gpu, -cfg.obs_clip, cfg.obs_clip) * s_has_prev
            ).unsqueeze(0)

            new_tok = torch.cat([norm_do, s_prev_act1], dim=-1).unsqueeze(1)
            shifted = torch.cat([s_hist_trans[:, 1:, :], new_tok], dim=1)
            s_hist_trans.copy_(torch.where(s_has_prev.view(1, 1, 1) > 0.5, shifted, s_hist_trans))

            kin_feat = torch.cat([norm_o, norm_do, s_prev_act1, s_prev_act2], dim=-1)
            if not deliberative:
                with torch.no_grad():
                    zt = encoder(kin_feat, s_hist_trans)
                    act_1 = prior_ema.first_action(zt).squeeze(0)
            else:
                with torch.no_grad():
                    zt = encoder(kin_feat, s_hist_trans)
                chunk, _ = plan_fn(zt, s_prev_plan, s_has_plan, s_prev_act1, ret_scale_gpu, True)
                s_prev_plan.copy_(chunk)
                s_has_plan.fill_(1.0)
                act_1 = chunk[0, 0]

            act_clamped = torch.clamp(act_1, -1.0, 1.0)
            s_out_act.copy_(act_clamped)
            s_prev_obs.copy_(s_obs_in)
            s_prev_act2.copy_(s_prev_act1)
            s_prev_act1.copy_(act_clamped.unsqueeze(0))
            s_has_prev.fill_(1.0)

        if use_graph:
            if use_compile and deliberative:
                _step_op()
                _reset()
                torch.cuda.synchronize()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    _step_op()
            torch.cuda.current_stream().wait_stream(side)
            _reset()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _step_op()
            _reset()

            def _runner(obs_gpu: torch.Tensor) -> torch.Tensor:
                s_obs_in.copy_(obs_gpu)
                g.replay()
                return s_out_act
        else:
            def _runner(obs_gpu: torch.Tensor) -> torch.Tensor:
                s_obs_in.copy_(obs_gpu)
                _step_op()
                return s_out_act

        return WMPCEvalActor(
            obs_dim=obs_dim,
            act_dim=act_dim,
            cfg=cfg,
            device=device,
            step_runner=_runner,
            reset_fn=_reset,
        )

    def build_train_planner_graph():
        s_kin = torch.zeros((num_envs, 2 * obs_dim + 2 * act_dim), dtype=torch.float32, device=device)
        s_hist = torch.zeros((num_envs, 7, obs_dim + act_dim), dtype=torch.float32, device=device)
        s_prev_plan = torch.zeros((num_envs, cfg.plan_horizon, act_dim), dtype=torch.float32, device=device)
        s_has_prev = torch.zeros((num_envs, 1, 1), dtype=torch.float32, device=device)
        s_prev_act = torch.zeros((num_envs, act_dim), dtype=torch.float32, device=device)
        s_out_chunk = torch.zeros((num_envs, cfg.plan_horizon, act_dim), dtype=torch.float32, device=device)
        s_out_adv = torch.zeros((num_envs,), dtype=torch.float32, device=device)

        def _op() -> None:
            with torch.no_grad():
                zt = encoder(s_kin, s_hist)
            ch, adv = plan_fn(zt, s_prev_plan, s_has_prev, s_prev_act, ret_scale_gpu, False)
            s_out_chunk.copy_(ch)
            s_out_adv.copy_(adv)

        if use_compile:
            _op()
            torch.cuda.synchronize()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                _op()
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _op()

        def _run(
            kin_in: torch.Tensor,
            hist_in: torch.Tensor,
            prev_plan_in: torch.Tensor,
            has_prev_in: torch.Tensor,
            prev_act_in: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            s_kin.copy_(kin_in)
            s_hist.copy_(hist_in)
            s_prev_plan.copy_(prev_plan_in)
            s_has_prev.copy_(has_prev_in)
            s_prev_act.copy_(prev_act_in)
            g.replay()
            return s_out_chunk, s_out_adv

        return _run

    eval_actor_delib = build_eval_actor_gpu(deliberative=True)
    eval_actor_prior = build_eval_actor_gpu(deliberative=False)
    train_plan_runner = build_train_planner_graph() if use_graph else None

    obs = np.stack([e.reset(seed=seed * 10_000 + i * 997)[0] for i, e in enumerate(envs)], axis=0)
    obs_rms.update(obs)
    sync_rms_to_gpu()

    t_start = time.perf_counter()
    checkpoints_delib: List[Dict[str, Any]] = []
    checkpoints_prior: List[Dict[str, Any]] = []

    ev0_delib = evaluate_safely(task_id, eval_actor_delib, num_episodes=cfg.eval_episodes)
    el0 = float(time.perf_counter() - t_start)
    checkpoints_delib.append({"step": 0, "wall_time_sec": el0, **ev0_delib})
    if eval_both:
        ev0_prior = evaluate_safely(task_id, eval_actor_prior, num_episodes=cfg.eval_episodes)
        checkpoints_prior.append({"step": 0, "wall_time_sec": float(time.perf_counter() - t_start), **ev0_prior})
    if verbose:
        p_str = f" | Prior_IQM={checkpoints_prior[-1]['iqm_return']:.2f}" if eval_both else ""
        print(
            f"[wmpc | {task_id} | seed={seed}] step=0/{budget_steps} "
            f"Delib_IQM={ev0_delib['iqm_return']:.2f} Mean={ev0_delib['mean_return']:.2f}{p_str} "
            f"t={el0:.1f}s",
            flush=True,
        )

    env_ep_ids = np.arange(num_envs, dtype=np.int64)
    next_ep_id = int(num_envs)
    env_has_prev_obs = np.zeros((num_envs,), dtype=bool)
    env_prev_obs = obs.copy()
    env_prev_act1 = np.zeros((num_envs, act_dim), dtype=np.float32)
    env_prev_act2 = np.zeros((num_envs, act_dim), dtype=np.float32)
    env_hist_trans = np.zeros((num_envs, 7, obs_dim + act_dim), dtype=np.float32)

    train_prev_plan_gpu = torch.zeros((num_envs, cfg.plan_horizon, act_dim), dtype=torch.float32, device=device)
    train_has_prev_gpu = torch.zeros((num_envs, 1, 1), dtype=torch.float32, device=device)
    zero_plan_chunk_gpu = torch.zeros((num_envs, cfg.plan_horizon, act_dim), dtype=torch.float32, device=device)
    zero_plan_adv_gpu = torch.zeros((num_envs,), dtype=torch.float32, device=device)

    warmup_rhos = np.linspace(0.0, 0.90, num_envs, dtype=np.float32)[:, None]
    warmup_scales = np.sqrt(np.maximum(1.0 - warmup_rhos ** 2, 1e-4))
    warmup_state = np.zeros((num_envs, act_dim), dtype=np.float32)
    exec_noise_state = np.zeros((num_envs, act_dim), dtype=np.float32)
    rng = np.random.default_rng(seed * 7919 + 31)

    env_steps = 0
    total_grad_steps = 0
    nan_detected = False

    next_obs_buf = np.empty_like(obs)
    rew_buf = np.empty((num_envs,), dtype=np.float32)
    term_buf = np.empty((num_envs,), dtype=np.float32)

    while env_steps < budget_steps:
        raw_do = np.where(env_has_prev_obs[:, None], obs - env_prev_obs, 0.0).astype(np.float32)
        if np.any(env_has_prev_obs):
            delta_rms.update(raw_do[env_has_prev_obs])
            sync_rms_to_gpu()

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        do_t = torch.as_tensor(raw_do, dtype=torch.float32, device=device)
        norm_o_t = torch.clamp((obs_t - obs_mean_gpu) * obs_inv_std_gpu, -cfg.obs_clip, cfg.obs_clip)
        norm_do_t = torch.clamp(do_t * delta_inv_std_gpu, -cfg.obs_clip, cfg.obs_clip)
        has_prev_mask_t = torch.as_tensor(env_has_prev_obs, dtype=torch.float32, device=device).unsqueeze(1)
        norm_do_t = norm_do_t * has_prev_mask_t
        norm_do_np = norm_do_t.cpu().numpy()

        for i in range(num_envs):
            if env_has_prev_obs[i]:
                env_hist_trans[i, :-1] = env_hist_trans[i, 1:]
                env_hist_trans[i, -1, :obs_dim] = norm_do_np[i]
                env_hist_trans[i, -1, obs_dim:] = env_prev_act1[i]

        if env_steps < cfg.warmup_steps:
            xi = rng.standard_normal(size=(num_envs, act_dim)).astype(np.float32)
            warmup_state = warmup_rhos * warmup_state + warmup_scales * xi
            actions = np.clip(np.tanh(1.1 * warmup_state), -1.0, 1.0).astype(np.float32)
            step_chunk_gpu = zero_plan_chunk_gpu
            step_adv_gpu = zero_plan_adv_gpu
        else:
            a1_t = torch.as_tensor(env_prev_act1, dtype=torch.float32, device=device)
            a2_t = torch.as_tensor(env_prev_act2, dtype=torch.float32, device=device)
            kin_feat_t = torch.cat([norm_o_t, norm_do_t, a1_t, a2_t], dim=-1)
            hist_t = torch.as_tensor(env_hist_trans, dtype=torch.float32, device=device)

            if train_plan_runner is not None:
                chunk_t, adv_t = train_plan_runner(
                    kin_feat_t, hist_t, train_prev_plan_gpu, train_has_prev_gpu, a1_t
                )
            else:
                with torch.no_grad():
                    zt = encoder(kin_feat_t, hist_t)
                chunk_t, adv_t = plan_fn(
                    zt,
                    train_prev_plan_gpu,
                    train_has_prev_gpu,
                    a1_t,
                    ret_scale_gpu,
                    False,
                )
            train_prev_plan_gpu.copy_(chunk_t)
            train_has_prev_gpu.fill_(1.0)
            step_chunk_gpu = chunk_t
            step_adv_gpu = adv_t
            plan_act = chunk_t[:, 0].detach().cpu().numpy().astype(np.float32)

            xi = rng.standard_normal(size=(num_envs, act_dim)).astype(np.float32)
            exec_noise_state = (
                cfg.exec_noise_rho * exec_noise_state
                + math.sqrt(1.0 - cfg.exec_noise_rho ** 2) * xi
            )
            actions = np.clip(plan_act + cfg.exec_noise_std * exec_noise_state, -1.0, 1.0).astype(np.float32)

        step_ep_ids = env_ep_ids.copy()
        obs_for_rms: List[np.ndarray] = []
        next_loop_obs = obs.copy()

        env_prev_obs = obs.copy()
        env_prev_act2 = env_prev_act1.copy()
        env_prev_act1 = actions.copy()
        env_has_prev_obs[:] = True

        for i, env in enumerate(envs):
            no, r, term, trunc, _ = env.step(actions[i])
            next_obs_buf[i] = no
            rew_buf[i] = float(r)
            term_buf[i] = 1.0 if term else 0.0
            obs_for_rms.append(no)

            if term or trunc:
                reset_o, _ = env.reset()
                next_loop_obs[i] = reset_o
                obs_for_rms.append(reset_o)
                env_ep_ids[i] = next_ep_id
                next_ep_id += 1
                env_has_prev_obs[i] = False
                env_prev_act1[i].fill(0.0)
                env_prev_act2[i].fill(0.0)
                env_hist_trans[i].fill(0.0)
                warmup_state[i].fill(0.0)
                exec_noise_state[i].fill(0.0)
                train_prev_plan_gpu[i].zero_()
                train_has_prev_gpu[i].zero_()
            else:
                next_loop_obs[i] = no

        buffer.add_step(
            obs, actions, step_chunk_gpu, step_adv_gpu, rew_buf, next_obs_buf, term_buf, step_ep_ids
        )
        obs_rms.update(np.stack(obs_for_rms, axis=0))
        sync_rms_to_gpu()
        obs = next_loop_obs
        env_steps += num_envs

        if env_steps >= cfg.warmup_steps and buffer.t_size > (cfg.wm_horizon + 8):
            # Smooth cosine policy LR schedule updated in-place on GPU without graph recapture
            prog = min(max((env_steps - cfg.warmup_steps) / max(budget_steps - cfg.warmup_steps, 1), 0.0), 1.0)
            cos_mult = cfg.prior_lr_end_scale + 0.5 * (1.0 - cfg.prior_lr_end_scale) * (
                1.0 + math.cos(math.pi * prog)
            )
            cur_pi_lr = cfg.lr * cos_mult
            if use_graph:
                prior_lr_gpu.fill_(cur_pi_lr)
                if update_graph is None:
                    update_graph = capture_learner_graph()
                else:
                    update_graph.replay()
            else:
                prior_opt.param_groups[0]["lr"] = cur_pi_lr
                run_grad_updates(cfg.grad_steps_per_iter)
            total_grad_steps += cfg.grad_steps_per_iter

        if (env_steps % eval_interval == 0) or (env_steps == budget_steps):
            diag_cpu = diag_buf.detach().cpu().numpy()
            if not np.all(np.isfinite(diag_cpu)):
                nan_detected = True
                raise FloatingPointError(
                    f"NaN/Inf detected in WMPC-Distill diagnostics at step {env_steps}: {diag_cpu}"
                )

            ev_delib = evaluate_safely(task_id, eval_actor_delib, num_episodes=cfg.eval_episodes)
            elapsed = float(time.perf_counter() - t_start)
            sps = float(env_steps / max(elapsed, 1e-6))

            shared_diag = {
                "step": int(env_steps),
                "wall_time_sec": elapsed,
                "sps": sps,
                "grad_steps": int(total_grad_steps),
                "dyn_cos_sim": float(diag_cpu[0]),
                "rew_loss": float(diag_cpu[1]),
                "kin_loss": float(diag_cpu[2]),
                "ret_loss": float(diag_cpu[3]),
                "u_pred_mean": float(diag_cpu[4]),
                "target_ret_mean": float(diag_cpu[5]),
                "ret_scale": float(diag_cpu[6]),
                "distill_loss": float(diag_cpu[7]),
                "pathwise_obj": float(diag_cpu[8]),
                "hindsight_imp": float(diag_cpu[9]),
                "prior_log_std": float(diag_cpu[10]),
                "world_val_grad_norm": float(diag_cpu[11]),
                "prior_grad_norm": float(diag_cpu[12]),
            }
            ckpt_d = {**shared_diag, **ev_delib}
            checkpoints_delib.append(ckpt_d)

            ev_prior: Optional[Dict[str, float]] = None
            if eval_both:
                ev_prior = evaluate_safely(task_id, eval_actor_prior, num_episodes=cfg.eval_episodes)
                ckpt_p = {
                    **shared_diag,
                    "wall_time_sec": float(time.perf_counter() - t_start),
                    **ev_prior,
                }
                checkpoints_prior.append(ckpt_p)

            if verbose:
                succ_d = f" Succ={ev_delib['success_rate']:.1%}" if "success_rate" in ev_delib else ""
                prior_str = ""
                if ev_prior is not None:
                    succ_p = f" ({ev_prior['success_rate']:.1%})" if "success_rate" in ev_prior else ""
                    prior_str = f" | Prior_IQM={ev_prior['iqm_return']:.1f}{succ_p}"
                print(
                    f"[wmpc | {task_id} | seed={seed}] step={env_steps}/{budget_steps} "
                    f"Delib_IQM={ev_delib['iqm_return']:.1f} Mean={ev_delib['mean_return']:.1f}±{ev_delib['std_return']:.1f}{succ_d}"
                    f"{prior_str} | cos={diag_cpu[0]:.3f} U={diag_cpu[4]:.1f}/{diag_cpu[5]:.1f} "
                    f"d_loss={diag_cpu[7]:.4f} imp={diag_cpu[9]:.3f} gnorm=({diag_cpu[11]:.2f},{diag_cpu[12]:.2f}) "
                    f"SPS={sps:.0f} t={elapsed:.1f}s",
                    flush=True,
                )

            if save_result and max_steps_override is None:
                base_cfg_dict = {
                    **asdict(cfg),
                    "effective_seq_utd": float(cfg.grad_steps_per_iter) / float(cfg.num_envs),
                    "effective_trans_utd": float(cfg.grad_steps_per_iter * cfg.wm_horizon) / float(cfg.num_envs),
                    "obs_dim": obs_dim,
                    "act_dim": act_dim,
                }
                extra = {
                    "total_grad_steps": int(total_grad_steps),
                    "nan_detected": nan_detected,
                    "final_sps": sps,
                    "final_dyn_cos_sim": float(diag_cpu[0]),
                    "final_u_pred_mean": float(diag_cpu[4]),
                    "final_target_ret_mean": float(diag_cpu[5]),
                    "final_hindsight_imp": float(diag_cpu[9]),
                }
                save_run_result(
                    algo_name=cfg.algo_name_delib,
                    task_id=task_id,
                    seed=seed,
                    checkpoints=checkpoints_delib,
                    config={**base_cfg_dict, "eval_mode": "deliberative_online_planner"},
                    extra_metrics=extra,
                    results_root=results_root,
                )
                if eval_both:
                    save_run_result(
                        algo_name=cfg.algo_name_prior,
                        task_id=task_id,
                        seed=seed,
                        checkpoints=checkpoints_prior,
                        config={**base_cfg_dict, "eval_mode": "reflexive_distilled_prior"},
                        extra_metrics=extra,
                        results_root=results_root,
                    )

    for e in envs:
        e.close()

    total_wall = float(time.perf_counter() - t_start)
    out_delib = None
    out_prior = None
    if save_result:
        base_cfg_dict = {
            **asdict(cfg),
            "effective_seq_utd": float(cfg.grad_steps_per_iter) / float(cfg.num_envs),
            "effective_trans_utd": float(cfg.grad_steps_per_iter * cfg.wm_horizon) / float(cfg.num_envs),
            "obs_dim": obs_dim,
            "act_dim": act_dim,
        }
        extra = {
            "total_grad_steps": int(total_grad_steps),
            "nan_detected": nan_detected,
            "final_sps": float(budget_steps / max(total_wall, 1e-6)),
            "final_dyn_cos_sim": float(checkpoints_delib[-1].get("dyn_cos_sim", 0.0)),
            "final_u_pred_mean": float(checkpoints_delib[-1].get("u_pred_mean", 0.0)),
            "final_target_ret_mean": float(checkpoints_delib[-1].get("target_ret_mean", 0.0)),
            "final_hindsight_imp": float(checkpoints_delib[-1].get("hindsight_imp", 0.0)),
        }
        out_delib = save_run_result(
            algo_name=cfg.algo_name_delib,
            task_id=task_id,
            seed=seed,
            checkpoints=checkpoints_delib,
            config={**base_cfg_dict, "eval_mode": "deliberative_online_planner"},
            extra_metrics=extra,
            results_root=results_root,
        )
        if eval_both:
            out_prior = save_run_result(
                algo_name=cfg.algo_name_prior,
                task_id=task_id,
                seed=seed,
                checkpoints=checkpoints_prior,
                config={**base_cfg_dict, "eval_mode": "reflexive_distilled_prior"},
                extra_metrics=extra,
                results_root=results_root,
            )

    return {
        "task_id": task_id,
        "seed": seed,
        "wall_time_sec": total_wall,
        "out_path_delib": str(out_delib) if out_delib else None,
        "out_path_prior": str(out_prior) if out_prior else None,
        "final_delib": checkpoints_delib[-1],
        "final_prior": checkpoints_prior[-1] if eval_both and checkpoints_prior else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Unified World-Planning & Action-Chunk Distillation (WMPC-Distill)."
    )
    parser.add_argument("--task_id", type=str, required=True, help="Task ID in TASK_SPECS, 'core', or 'all'")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="Seeds to run sequentially")
    parser.add_argument("--grad_steps_per_iter", type=int, default=2, help="Grad updates per 8 env steps")
    parser.add_argument("--warmup_steps", type=int, default=5_000, help="Initial warmup steps")
    parser.add_argument("--max_steps", type=int, default=None, help="Step override for smoke testing")
    parser.add_argument("--delib_only", action="store_true", help="Evaluate only wmpc_delib")
    parser.add_argument("--no_save", action="store_true", help="Do not write JSON result file")
    parser.add_argument("--no_cuda_graph", action="store_true", help="Disable CUDAGraph capture")
    parser.add_argument("--no_compile", action="store_true", help="Disable torch.compile kernel fusion")
    parser.add_argument("--results_root", type=str, default=str(RESULTS_ROOT))
    args = parser.parse_args()

    cfg = WMPCDistillConfig(
        grad_steps_per_iter=int(args.grad_steps_per_iter),
        warmup_steps=int(args.warmup_steps),
        use_cuda_graph=not args.no_cuda_graph,
        use_compile=not args.no_compile,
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
            train_wmpc_distill(
                task_id=tid,
                seed=int(s),
                cfg=cfg,
                max_steps_override=args.max_steps,
                eval_both=not args.delib_only,
                save_result=save_flag,
                results_root=Path(args.results_root),
                verbose=True,
            )


if __name__ == "__main__":
    main()
