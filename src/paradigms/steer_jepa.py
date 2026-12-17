r"""
STEER-JEPA: Action-Steerable Shift-Register & Latent Innovation-JEPA with Active Multi-Step
Trajectory Deliberation and Dual Vernier-Memory Potential (`algo_name="steer_jepa"`).

Unifies three causal & architectural principles in ONE locked, task-agnostic architecture and
hyperparameter configuration across all 8 benchmark tasks:

1. Pillar 1 — Direct Unbottlenecked Causal State `x_t` + Action-Steerable Innovation-JEPA:
   - Decomposed causal state `x_t = [norm_o_t, norm_delta_o_t, a_{t-1}, a_{t-2}, z_sys_t]` feeds
     the Vernier Multi-Horizon Potential and Sequence Policy directly without a lossy intermediate
     sphere bottleneck, preserving 45D postural coordinates amidst 303D contact noise (`humanoid`),
     millimeter 3D peg-slot precision (`mw_peg_insert`, `mw_drawer_open`), and 21-DoF posture (`dmc_humanoid_walk`).
   - Simultaneously maps `x_t -> z_t in sqrt(192) S^{191}` (with automatic Bochner-Fourier `64D`
     static-goal subspace, decoder-free VICReg variance-covariance isotropy, and multi-horizon
     empirical outcome alignment) for Episodic Frontier Memory `M` and latent JEPA dynamics.
   - Explicitly orthogonalizes passive world drift from interventional action steering in BOTH
     kinematic shift-register dynamics (`\hat{x}_{t+1}`) and latent JEPA dynamics (`\hat{z}_{t+1}`):
     * Expected behavioral action `\bar{a}_\psi(x_t)` predicts `E[a_t | x_t]`.
     * Passive drift heads `f_{passive}^{\Delta o}(x_t)` and `f_{passive}^z(z_t)` learn unconditional
       transitions `E[\Delta o_t | x_t]`, `E[\Delta z_t | z_t]` (stopped-gradient into steering!).
     * Zero-centered steering branches `G_{steer}(x_t, \delta a_t)` (`\delta a_t = a_t - sg(\bar{a})`,
       satisfying `G_{steer}(\cdot, 0) == 0` identically) train strictly on action-induced innovations,
       analytically shifting `[a_t, a_{t-1}]` through the 2-step FIFO actuator queue.
     * Counterfactual Steering Cycle-Consistency: perturbs `a_t^{cf} = clip(a_t + \xi, -1, 1)`,
       predicts `(\hat{\Delta o}_{t+1}^{cf}, \hat{z}_{t+1}^{cf})`, and requires the real-data-grounded
       inverse dynamics head `I_{sg(\psi)}(x_t, \hat{\Delta o}_{t+1}^{cf}, z_t, \hat{z}_{t+1}^{cf}) -> a_t^{cf}`
       to recover `a_t^{cf}`, guaranteeing high `I(A; \hat{X}_{t+1}, \hat{Z}_{t+1} | X_t)`.

2. Pillar 2 — Active `H = 3, K = 2` Analytical Future-Trajectory Steering (Training & Test-Time):
   - Amortized sequence prior `\pi_\theta(U_{t:t+3} | x_t)` predicts a 3-step action sequence `U^{(0)}`.
   - At hindsight target distillation, live exploration, and TorchScript-compiled deterministic
     test-time evaluation, `steer_trajectory_k2` unrolls `H = 3` future steps and executes `K = 2`
     analytical first-order vector gradient ascent steps maximizing predicted Vernier return +
     Episodic Frontier Memory residual minus excess epistemic disagreement and proximity penalty,
     enforcing strict monotonic pessimistic improvement over `U^{(0)}`.

3. Pillar 3 — Horizon-Consistent Soft Vernier Potential + Episodic Frontier Memory Residual:
   - Twin 255-bin SymExp Multi-Horizon (`{1, 5, 50}`-step) Soft Retrace Potential incorporating
     exact discounted future entropy `-\sum_{j=1}^N \gamma^j \alpha \log \pi` + 101-bin Dynamic-Scale
     Vernier Advantage (`S_{actor} = max(S_A, 1.0)`), paired with causal terminal-flush deconvolution.
   - Stratified Episodic Frontier Memory `M` (Recency + Top-48 Elite Frontier Episodes) fits
     Jacobi-PCG local weighted ridge over residuals `\delta G_i = \tilde{G}_i - V(x_i)` in-context.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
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

from src.common.building_blocks import (
    CausalHistoryEvalAdapter,
    RunningMeanStd,
    SimBaTrunk,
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


def smooth_clamp(x: torch.Tensor, limit: float) -> torch.Tensor:
    clamped = torch.clamp(x, -limit, limit)
    return clamped + (x - x.detach()) * 0.05


def sphere_project(x: torch.Tensor, radius: float, eps: float = 1e-8) -> torch.Tensor:
    return x * (radius / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + eps))


def batched_spd_cg_solve(A: torch.Tensor, b: torch.Tensor, iters: int = 4) -> torch.Tensor:
    """100% CUDAGraph-native Diagonal-Jacobi Preconditioned Conjugate Gradient solver for SPD systems."""
    inv_diag = 1.0 / torch.clamp(A.diagonal(dim1=-2, dim2=-1), min=1e-5).unsqueeze(-1)
    x = torch.zeros_like(b)
    r = b
    z = inv_diag * r
    p = z
    rz = torch.sum(r * z, dim=1, keepdim=True)
    for _ in range(iters):
        Ap = torch.bmm(A, p)
        pAp = torch.clamp(torch.sum(p * Ap, dim=1, keepdim=True), min=1e-12)
        active = rz > 1e-11
        alpha = torch.where(active, rz / pAp, torch.zeros_like(rz))
        x = x + alpha * p
        r = r - alpha * Ap
        z = inv_diag * r
        rz_new = torch.sum(r * z, dim=1, keepdim=True)
        beta = torch.where(active, rz_new / torch.clamp(rz, min=1e-12), torch.zeros_like(rz))
        p = z + beta * p
        rz = rz_new
    return x


def vicreg_isotropy_loss(
    z: torch.Tensor, std_target: float = 0.85, var_weight: float = 0.25, cov_weight: float = 0.08
) -> torch.Tensor:
    """100% CUDAGraph-native decoder-free VICReg variance hinge + off-diagonal covariance penalty."""
    B, d = z.shape
    if B <= 2:
        return torch.zeros((), dtype=z.dtype, device=z.device)
    z_c = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_c.var(dim=0, unbiased=False) + 1e-4)
    v_loss = F.relu(std_target - std).mean()
    cov = (z_c.T @ z_c) / float(B - 1)
    diag_sq = cov.diagonal().pow(2).sum()
    c_loss = (cov.pow(2).sum() - diag_sq) / float(max(d * (d - 1), 1))
    return var_weight * v_loss + cov_weight * c_loss


def _grad_norm_tensor(params: List[nn.Parameter]) -> torch.Tensor:
    valid = [torch.linalg.vector_norm(p.grad.detach()) for p in params if p.grad is not None]
    if not valid:
        return torch.zeros(())
    return torch.linalg.vector_norm(torch.stack(valid))


@dataclass(frozen=True)
class STEERJEPAConfig:
    algo_name: str = "steer_jepa"

    # High-UTD CUDAGraph schedule: 16 env steps/chunk -> 1 outer + 6 fast Vernier slices = 7 updates/16 steps (UTD=0.4375)
    num_envs: int = 8
    collect_steps_per_env: int = 2
    fast_pool_slices: int = 6
    batch_size: int = 256
    warmup_steps: int = 4_000
    recent_window_per_env: int = 3_500
    recent_batch_frac: float = 0.50
    elite_batch_frac: float = 0.15
    qbank_refresh_chunks: int = 32  # refresh 2,048-key static memory query bank every 512 env steps
    reencode_every_chunks: int = 250  # re-encode Frontier Memory every 4,000 env steps
    use_cuda_graph: bool = True

    # Pillar 1: Direct Decomposed Causal State + Action-Steerable Shift-Register & Latent Innovation-JEPA
    history_len: int = 8
    latent_dim: int = 192
    ctx_subspace_dim: int = 64
    sys_dim: int = 32
    sys_hidden: int = 128
    hidden_dim: int = 256
    critic_hidden_dim: int = 320
    num_blocks: int = 2
    ensemble_size: int = 2
    wm_horizon: int = 4
    cf_perturb_max: float = 0.45
    cf_weight: float = 1.20
    inv_weight: float = 1.00
    innov_weight: float = 1.75
    jepa_weight: float = 1.25
    passive_weight: float = 1.00
    vicreg_var_weight: float = 0.25
    vicreg_cov_weight: float = 0.08
    outcome_weight: float = 0.35

    # Pillar 3a: Horizon-Consistent Multi-Step Soft Vernier-Dueling Distributional Potential
    gamma: float = 0.99
    med_horizon: int = 5
    long_horizon: int = 50
    w_short: float = 0.30
    w_med: float = 0.25
    w_long: float = 0.45
    retrace_kappa: float = 1.50
    recency_tau_steps: float = 35_000.0
    optimistic_gate_floor: float = 0.75
    alive_anchor_floor: float = 0.25
    vernier_weight: float = 0.50
    lcb_min_weight: float = 0.85

    rew_bins: int = 201
    rew_symlog_max: float = 10.0
    rew_atom_scale: float = 0.02
    qv_bins: int = 255
    global_symlog_max: float = 13.0
    global_atom_scale: float = 0.03
    adv_bins: int = 101
    adv_symlog_max: float = 2.5
    target_smooth_eps: float = 0.04
    min_adv_scale: float = 5e-3

    # Pillar 3b: Stratified Episodic Frontier Memory M & In-Context Local Ridge Residual
    mem_recency_cap: int = 16_384
    mem_frontier_cap: int = 16_384
    max_frontier_episodes: int = 48
    fast_query_bank_cap: int = 2_048
    top_k_rec: int = 24
    top_k_front: int = 24
    kappa_sim: float = 40.0
    beta_opt: float = 0.45
    ridge_lambda0: float = 0.25
    ridge_lambda_rel: float = 0.06
    act_ridge_nu: float = 0.50
    supp_cos_low: float = 0.48
    supp_cos_high: float = 0.70
    max_std_slope_norm: float = 3.5
    mem_val_blend: float = 0.25
    mem_act_blend: float = 0.18

    # Pillar 2: Amortized H=3 Sequence Prior + Active K=2 Analytical Future-Trajectory Steering
    plan_horizon: int = 3
    steer_iters: int = 2
    steer_batch_train: int = 64
    eta_steer_train: float = 0.15
    eta_steer_collect: float = 0.06
    eta_steer_eval: float = 0.05
    trust_rad_train: float = 0.40
    trust_rad_eval: float = 0.14
    prox_steer_train: float = 0.05
    prox_steer_eval: float = 0.18
    steer_improve_margin: float = 0.025

    plan_lambda: float = 0.65
    det_centerline_weight: float = 0.25
    horizon_grad_decay: float = 0.85
    beta_unc: float = 0.15
    unc_free_mult: float = 1.8
    slew_base_penalty: float = 0.005
    seq_consist_weight: float = 0.08
    distill_weight: float = 0.35

    # Staggered Multi-Timescale Coherent AR(1) Exploration & Natural-Scale Dual Entropy Matching
    ar1_rho_min: float = 0.20
    ar1_rho_max: float = 0.88
    min_expl_std: float = 0.05
    wide_expl_euclid_7: float = 1.05
    mean_tanh_limit: float = 4.5
    log_std_min: float = -6.5
    log_std_max: float = 0.50
    target_entropy_per_dim: float = -0.50
    init_alpha: float = 0.045
    min_alpha: float = 2e-4
    max_alpha: float = 0.25

    # Optimization & Normalization
    lr: float = 3e-4
    encoder_lr_scale: float = 0.50
    weight_decay: float = 1e-4
    ema_tau_enc: float = 0.010
    ema_tau_critic: float = 0.007
    ema_tau_actor: float = 0.008
    max_grad_norm: float = 10.0
    obs_clip: float = 10.0
    delta_clip: float = 5.0
    eval_episodes: int = 16


class ZeroCenteredRMS:
    """Online E[(delta_o)^2] tracker WITHOUT mean subtraction (preserves exact delta_o == 0)."""

    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-4, clip: float = 5.0):
        self.sq_mean = np.ones(shape, dtype=np.float64)
        self.raw_sq_mean = np.zeros(shape, dtype=np.float64)
        self.count = float(epsilon)
        self.clip = float(clip)

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == len(self.sq_mean.shape):
            arr = arr[None, ...]
        batch_sq = np.mean(np.square(arr), axis=0)
        batch_count = float(arr.shape[0])
        tot = self.count + batch_count
        self.raw_sq_mean = np.maximum((self.raw_sq_mean * self.count + batch_sq * batch_count) / tot, 1e-14)
        self.sq_mean = np.maximum(self.raw_sq_mean, 1e-6)
        self.count = tot


class ScaledExactSymExpCategorical(nn.Module):
    """Exact linear-expectation categorical distribution over `v_i = atom_scale * symexp(b_i)`."""

    def __init__(
        self,
        num_bins: int = 255,
        symlog_max: float = 13.0,
        atom_scale: float = 0.03,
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
        atom_values = self.atom_scale * symexp(symlog_bins)
        self.register_buffer("symlog_bins", symlog_bins)
        self.register_buffer("atom_values", atom_values)

    def encode(self, target: torch.Tensor) -> torch.Tensor:
        vmin_val = self.atom_values[0]
        vmax_val = self.atom_values[-1]
        t_clamped = torch.clamp(target.detach(), vmin_val, vmax_val)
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
        return torch.sum(F.softmax(logits, dim=-1) * self.atom_values, dim=-1)

    def ce_from_probs(
        self,
        logits: torch.Tensor,
        tgt_probs: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ce = -torch.sum(tgt_probs * F.log_softmax(logits, dim=-1), dim=-1)
        if weights is not None:
            return torch.sum(ce * weights) / weights.sum().clamp_min(1e-6)
        return ce.mean()

    def loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.ce_from_probs(logits, self.encode(target), weights=weights)


class CausalSysIDEncoder(nn.Module):
    """Parallel 2-layer Causal Conv1d over 7-step `(norm_delta_o, act)` window -> z_sys in sqrt(32) S^{31}."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128, out_dim: int = 32):
        super().__init__()
        self.out_dim = int(out_dim)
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
        return sphere_project(self.out_proj(h2), self.sphere_radius)

    def forward_single(self, norm_delta_7: torch.Tensor, act_7: torch.Tensor) -> torch.Tensor:
        return self.forward_sequence(norm_delta_7, act_7).squeeze(1)


class FrontierLatentJEPAEncoder(nn.Module):
    r"""
    Decoder-Free Hyperspherical JEPA Encoder `\Phi_\psi(x_t) -> z_t \in \sqrt{192} S^{191}`
    with automatic Bochner-Fourier static-context subspace (`64D`) for per-episode 3D goals.
    """

    def __init__(
        self,
        x_dim: int,
        obs_dim: int,
        hidden_dim: int = 256,
        latent_dim: int = 192,
        num_blocks: int = 2,
        ctx_subspace_dim: int = 64,
    ):
        super().__init__()
        self.x_dim = int(x_dim)
        self.obs_dim = int(obs_dim)
        self.latent_dim = int(latent_dim)
        raw_ctx = min(int(ctx_subspace_dim), self.latent_dim // 2)
        self.ctx_dim = (raw_ctx // 4) * 4
        self.sphere_radius = math.sqrt(float(self.latent_dim))

        self.trunk = SimBaTrunk(
            in_dim=self.x_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False
        )
        self.jl_skip = nn.Linear(self.x_dim, self.latent_dim, bias=False)
        self.proj = nn.Linear(hidden_dim, self.latent_dim)
        nn.init.orthogonal_(self.jl_skip.weight, gain=0.55)
        nn.init.orthogonal_(self.proj.weight, gain=0.45)
        nn.init.zeros_(self.proj.bias)

        if self.ctx_dim > 0:
            q_dim = self.ctx_dim // 4
            fourier_w = torch.empty(obs_dim, q_dim)
            nn.init.orthogonal_(fourier_w, gain=math.sqrt(float(max(obs_dim, q_dim)) / 2.5))
            self.register_buffer("ctx_fourier", fourier_w)
            self.ctx_mlp = nn.Sequential(
                nn.Linear(obs_dim, 64, bias=False),
                nn.Tanh(),
                nn.Linear(64, self.ctx_dim, bias=False),
            )
            nn.init.orthogonal_(self.ctx_mlp[0].weight, gain=1.0)
            nn.init.orthogonal_(self.ctx_mlp[2].weight, gain=0.15)
        else:
            self.ctx_fourier = None
            self.ctx_mlp = None

    def forward(
        self,
        x: torch.Tensor,
        rho_ctx: Optional[torch.Tensor] = None,
        has_static_ctx: bool = False,
    ) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        xf = x.reshape(-1, self.x_dim)
        z_raw = (self.jl_skip(xf) + self.proj(self.trunk(xf))).reshape(*orig_shape, self.latent_dim)

        if (
            has_static_ctx
            and (rho_ctx is not None)
            and self.ctx_dim > 0
            and self.ctx_fourier is not None
            and self.ctx_mlp is not None
        ):
            main_dim = self.latent_dim - self.ctx_dim
            r_main = math.sqrt(float(main_dim))
            r_ctx = math.sqrt(float(self.ctx_dim))
            z_main = sphere_project(z_raw[..., :main_dim], r_main)
            norm_o = x[..., : self.obs_dim]
            ctx_in = (norm_o * rho_ctx).reshape(-1, self.obs_dim)
            proj_f = ctx_in @ self.ctx_fourier
            f_feat = torch.cat(
                [
                    torch.sin(1.35 * proj_f),
                    torch.cos(1.35 * proj_f),
                    torch.sin(2.70 * proj_f),
                    torch.cos(2.70 * proj_f),
                ],
                dim=-1,
            )
            ctx_vec = (f_feat + self.ctx_mlp(ctx_in)).reshape(*orig_shape, self.ctx_dim)
            z_ctx_sub = sphere_project(ctx_vec, r_ctx)
            return sphere_project(torch.cat([z_main, z_ctx_sub], dim=-1), self.sphere_radius)

        return sphere_project(z_raw, self.sphere_radius)


class BatchedEnsembleLinear(nn.Module):
    def __init__(self, ensemble_size: int, in_dim: int, out_dim: int, gain: float = 1.0, init_bias: float = 0.0):
        super().__init__()
        self.ensemble_size = int(ensemble_size)
        self.weight = nn.Parameter(torch.empty(self.ensemble_size, in_dim, out_dim))
        self.bias = nn.Parameter(torch.full((self.ensemble_size, 1, out_dim), float(init_bias)))
        for m in range(self.ensemble_size):
            w = torch.empty(out_dim, in_dim)
            if gain > 0.0:
                nn.init.orthogonal_(w, gain=gain)
            else:
                nn.init.zeros_(w)
            self.weight.data[m].copy_(w.t())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, x, self.weight)


class BatchedEnsembleLinearNoBias(nn.Module):
    """Strict zero-bias batched linear layer ensuring exact `0 -> 0` preservation in action steering."""

    def __init__(self, ensemble_size: int, in_dim: int, out_dim: int, gain: float = 1.0):
        super().__init__()
        self.ensemble_size = int(ensemble_size)
        self.weight = nn.Parameter(torch.empty(self.ensemble_size, in_dim, out_dim))
        for m in range(self.ensemble_size):
            w = torch.empty(out_dim, in_dim)
            if gain > 0.0:
                nn.init.orthogonal_(w, gain=gain)
            else:
                nn.init.zeros_(w)
            self.weight.data[m].copy_(w.t())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight)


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


class InverseDynamicsHead(nn.Module):
    """
    Real-Data-Grounded Inverse Dynamics `I_psi(x_t, delta_o_{t+1}, z_t, z_{t+1}) -> hat_a_t`.
    With `detach_weights=True`, weights are frozen so Counterfactual Cycle-Consistency backpropagates
    100% into the forward action-steering model without steganographic collusion!
    """

    def __init__(self, x_dim: int, obs_dim: int, latent_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.in_dim = x_dim + obs_dim + latent_dim
        self.hidden_dim = int(hidden_dim)
        self.fc1 = nn.Linear(self.in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, act_dim)

        nn.init.orthogonal_(self.fc1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=0.5)
        nn.init.zeros_(self.fc2.bias)
        nn.init.orthogonal_(self.fc3.weight, gain=0.1)
        nn.init.zeros_(self.fc3.bias)

    def forward(
        self,
        x_curr: torch.Tensor,
        next_delta_o: torch.Tensor,
        z_curr: torch.Tensor,
        z_next: torch.Tensor,
        detach_weights: bool = False,
    ) -> torch.Tensor:
        inp = torch.cat([x_curr, next_delta_o, z_next - z_curr], dim=-1)
        if not detach_weights:
            h1 = F.silu(self.ln1(self.fc1(inp)))
            h2 = h1 + F.silu(self.ln2(self.fc2(h1)))
            return torch.tanh(self.fc3(h2))

        h1_pre = F.linear(inp, self.fc1.weight.detach(), self.fc1.bias.detach())
        h1 = F.silu(
            F.layer_norm(h1_pre, (self.hidden_dim,), self.ln1.weight.detach(), self.ln1.bias.detach())
        )
        h2_pre = F.linear(h1, self.fc2.weight.detach(), self.fc2.bias.detach())
        h2 = h1 + F.silu(
            F.layer_norm(h2_pre, (self.hidden_dim,), self.ln2.weight.detach(), self.ln2.bias.detach())
        )
        out = F.linear(h2, self.fc3.weight.detach(), self.fc3.bias.detach())
        return torch.tanh(out)


class ActionSteerableShiftRegisterJEPA(nn.Module):
    r"""
    Pillar 1 — Coupled Shift-Register Kinematic & Latent Action-Steerable Innovation-JEPA (`M = 2`):
      - Expected behavioral action: \bar{a}_\psi(x_t) = tanh(M_{\bar{a}}(x_t))
      - Passive inertia drift:      f_{passive}^{\Delta o}(x_t), f_{passive}^z(z_t) (stop-grad into steering!)
      - Zero-centered steering:     G_{steer}(x_t, z_t, \delta a_t) with G_{steer}(\cdot, 0) == 0 identically!
      - Analytical 2-step FIFO actuator queue shift `[a_t, a_{t-1}]` inside `\hat{x}_{t+1}`.
    """

    def __init__(self, x_dim: int, obs_dim: int, act_dim: int, latent_dim: int, cfg: STEERJEPAConfig):
        super().__init__()
        self.x_dim = int(x_dim)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.latent_dim = int(latent_dim)
        self.ens = int(cfg.ensemble_size)
        self.sphere_radius = math.sqrt(float(self.latent_dim))
        self.obs_clip = float(cfg.obs_clip)
        self.delta_clip = float(cfg.delta_clip)

        self.rew_dist = ScaledExactSymExpCategorical(
            num_bins=cfg.rew_bins,
            symlog_max=cfg.rew_symlog_max,
            atom_scale=cfg.rew_atom_scale,
            smooth_eps=0.0,
        )

        hid = int(cfg.hidden_dim)

        # 1. Expected behavioral action baseline \bar{a}_\psi(x_t)
        self.abar_net = nn.Sequential(
            nn.Linear(self.x_dim, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Linear(hid, self.act_dim),
        )
        nn.init.orthogonal_(self.abar_net[0].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.abar_net[0].bias)
        nn.init.orthogonal_(self.abar_net[3].weight, gain=0.05)
        nn.init.zeros_(self.abar_net[3].bias)

        # 2. Orthogonalized Passive Drift Heads (trained strictly on unconditional transitions!)
        self.passive_x_trunk = SimBaTrunk(in_dim=self.x_dim, hidden_dim=hid, num_blocks=1, sphere_norm=False)
        self.passive_do_head = nn.Linear(hid, self.obs_dim)
        nn.init.orthogonal_(self.passive_do_head.weight, gain=0.10)
        nn.init.zeros_(self.passive_do_head.bias)

        self.passive_z_trunk = SimBaTrunk(in_dim=self.latent_dim, hidden_dim=hid, num_blocks=1, sphere_norm=False)
        self.passive_dz_head = nn.Linear(hid, self.latent_dim)
        nn.init.orthogonal_(self.passive_dz_head.weight, gain=0.08)
        nn.init.zeros_(self.passive_dz_head.bias)

        # 3. Batched Ensemble Zero-Centered Action-Steering Branch G_{steer}^{(m)}(x_t, z_t, \delta a_t)
        xz_dim = self.x_dim + self.latent_dim
        self.steer_in = BatchedEnsembleLinear(self.ens, xz_dim, hid, gain=math.sqrt(2.0))
        self.steer_blk1 = BatchedEnsembleSimBaBlock(self.ens, hid)
        self.steer_blk2 = BatchedEnsembleSimBaBlock(self.ens, hid)
        self.steer_norm = EnsembleLayerNorm(self.ens, hid)

        act_hid = 192
        self.sa_wx = BatchedEnsembleLinear(self.ens, hid, act_hid, gain=1.0)
        self.sa_wa = BatchedEnsembleLinearNoBias(self.ens, self.act_dim, act_hid, gain=math.sqrt(2.0))

        # Full-Rank (r=64 >= max d_a=21) State-Modulated Bilinear Control-Affine + Nonlinear Zero-Centered Steering
        ctrl_rank = 64
        gain_u_do = 0.12 * math.sqrt(float(max(self.obs_dim, ctrl_rank)) / float(self.act_dim))
        self.b_do_v = BatchedEnsembleLinearNoBias(self.ens, self.act_dim, ctrl_rank, gain=1.0)
        self.b_do_s = BatchedEnsembleLinear(self.ens, hid, ctrl_rank, gain=0.50, init_bias=1.0)
        self.b_do_u = BatchedEnsembleLinearNoBias(self.ens, ctrl_rank, self.obs_dim, gain=gain_u_do)
        self.nl_do_head = BatchedEnsembleLinearNoBias(self.ens, act_hid, self.obs_dim, gain=0.05)
        self.obs_corr_head = BatchedEnsembleLinear(self.ens, hid, self.obs_dim, gain=0.02)
        self.obs_corr_act = BatchedEnsembleLinearNoBias(self.ens, act_hid, self.obs_dim, gain=0.02)

        gain_u_dz = 0.12 * math.sqrt(float(max(self.latent_dim, ctrl_rank)) / float(self.act_dim))
        self.b_dz_v = BatchedEnsembleLinearNoBias(self.ens, self.act_dim, ctrl_rank, gain=1.0)
        self.b_dz_s = BatchedEnsembleLinear(self.ens, hid, ctrl_rank, gain=0.50, init_bias=1.0)
        self.b_dz_u = BatchedEnsembleLinearNoBias(self.ens, ctrl_rank, self.latent_dim, gain=gain_u_dz)
        self.nl_dz_head = BatchedEnsembleLinearNoBias(self.ens, act_hid, self.latent_dim, gain=0.05)

        self.rew_base = BatchedEnsembleLinear(self.ens, hid, cfg.rew_bins, gain=0.0)
        self.rew_act = BatchedEnsembleLinearNoBias(self.ens, act_hid, cfg.rew_bins, gain=0.02)
        self.cont_base = BatchedEnsembleLinear(self.ens, hid, 1, gain=0.10, init_bias=3.0)
        self.cont_act = BatchedEnsembleLinearNoBias(self.ens, act_hid, 1, gain=0.10)

        # 4. Real-Transition Inverse Dynamics Head for Counterfactual Cycle-Consistency
        self.inv_head = InverseDynamicsHead(
            x_dim=self.x_dim, obs_dim=self.obs_dim, latent_dim=self.latent_dim, act_dim=self.act_dim, hidden_dim=hid
        )

        # 5. Decoder-free Masked Static-Context & Multi-Horizon Outcome Readouts on `z_t`
        self.ctx_readout = nn.Linear(self.latent_dim, self.obs_dim)
        nn.init.orthogonal_(self.ctx_readout.weight, gain=0.1)
        nn.init.zeros_(self.ctx_readout.bias)

        self.outcome_linear = nn.Linear(self.latent_dim, 3)
        nn.init.orthogonal_(self.outcome_linear.weight, gain=0.05)
        nn.init.zeros_(self.outcome_linear.bias)

    def predict_abar(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape[:-1]
        return torch.tanh(self.abar_net(x.reshape(-1, self.x_dim))).reshape(*orig, self.act_dim)

    def predict_passive_do(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape[:-1]
        raw = self.passive_do_head(self.passive_x_trunk(x.reshape(-1, self.x_dim))).reshape(*orig, self.obs_dim)
        return self.delta_clip * torch.tanh(raw / self.delta_clip)

    def predict_passive_dz(self, z: torch.Tensor) -> torch.Tensor:
        orig = z.shape[:-1]
        return self.passive_dz_head(self.passive_z_trunk(z.reshape(-1, self.latent_dim))).reshape(
            *orig, self.latent_dim
        )

    def forward_steering_branch(
        self,
        x_e: torch.Tensor,
        z_e: torch.Tensor,
        delta_a_e: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute exact zero-centered action-induced innovations `g_do`, `g_dz`, reward logits, and cont logits.
        At `delta_a_e == 0`, `g_do == 0` and `g_dz == 0` identically!
        """
        xz = torch.cat([x_e, z_e], dim=-1)
        h = self.steer_norm(self.steer_blk2(self.steer_blk1(self.steer_in(xz))))

        hx_nl = self.sa_wx(h)
        dh_sa = F.silu(hx_nl + self.sa_wa(delta_a_e)) - F.silu(hx_nl)

        g_do_lin = self.b_do_u(self.b_do_s(h) * self.b_do_v(delta_a_e))
        g_do = g_do_lin + 0.25 * self.nl_do_head(dh_sa)
        obs_corr = 0.25 * torch.tanh(self.obs_corr_head(h) + self.obs_corr_act(dh_sa))

        g_dz_lin = self.b_dz_u(self.b_dz_s(h) * self.b_dz_v(delta_a_e))
        g_dz = g_dz_lin + 0.25 * self.nl_dz_head(dh_sa)

        rew_logits = self.rew_base(h) + self.rew_act(dh_sa)
        cont_logits = (self.cont_base(h) + self.cont_act(dh_sa)).squeeze(-1)

        return {
            "g_do": g_do,
            "g_do_lin": g_do_lin,
            "obs_corr": obs_corr,
            "g_dz": g_dz,
            "g_dz_lin": g_dz_lin,
            "rew_logits": rew_logits,
            "cont_logits": cont_logits,
        }

    def step_steered(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        act: torch.Tensor,
        d2o_scale: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Advance `(x, z)` one step under action `act` across `M` ensemble models (`d2o_scale: [1, 1, obs_dim]`).
        Returns `(x_next, z_next, pred_do, rew_logits, cont_logits)`.
        """
        x_e = x.unsqueeze(0).expand(self.ens, -1, -1) if x.ndim == 2 else x
        z_e = z.unsqueeze(0).expand(self.ens, -1, -1) if z.ndim == 2 else z
        a_e = act.unsqueeze(0).expand(self.ens, -1, -1) if act.ndim == 2 else act

        d_o = self.obs_dim
        d_a = self.act_dim
        norm_o = x_e[..., :d_o]
        a_prev1 = x_e[..., 2 * d_o : 2 * d_o + d_a]
        z_sys = x_e[..., 2 * d_o + 2 * d_a :]

        a_bar = self.predict_abar(x_e.detach()).detach()
        delta_a_e = a_e - a_bar

        f_pass_do = self.predict_passive_do(x_e)
        f_pass_dz = self.predict_passive_dz(z_e)
        st = self.forward_steering_branch(x_e, z_e, delta_a_e)

        pred_do = smooth_clamp(f_pass_do + st["g_do"], self.delta_clip)
        pred_o = smooth_clamp(norm_o + pred_do * d2o_scale + st["obs_corr"], self.obs_clip)
        x_next = torch.cat([pred_o, pred_do, a_e, a_prev1, z_sys], dim=-1)
        z_next = sphere_project(z_e + f_pass_dz + st["g_dz"], self.sphere_radius)
        return x_next, z_next, pred_do, st["rew_logits"], st["cont_logits"]


class VernierMultiHorizonPotential(nn.Module):
    r"""
    Pillar 3a — Fused Batched-Twin (`ens = 2`) Unbottlenecked 255-Bin Multi-Horizon Action-Value
    `Q_{1,2}(x, a)` + 255-Bin State Baseline `V(x)` + Twin 101-Bin Dynamic-Scale Vernier Advantage `A_{1,2}(x, a)`.
    Fuses Twin 1 and Twin 2 into a single batched ensemble (`50%` fewer CUDA kernel launches!).
    """

    def __init__(
        self,
        x_dim: int,
        act_dim: int,
        hidden_dim: int = 320,
        num_blocks: int = 2,
        qv_bins: int = 255,
        adv_bins: int = 101,
    ):
        super().__init__()
        self.x_dim = int(x_dim)
        self.act_dim = int(act_dim)
        self.xa_dim = self.x_dim + self.act_dim

        self.q_in = BatchedEnsembleLinear(2, self.xa_dim, hidden_dim, gain=math.sqrt(2.0))
        self.q_blocks = nn.ModuleList([BatchedEnsembleSimBaBlock(2, hidden_dim) for _ in range(num_blocks)])
        self.q_out_norm = EnsembleLayerNorm(2, hidden_dim)
        self.q_head = BatchedEnsembleLinear(2, hidden_dim, qv_bins, gain=0.0)

        self.a_norm = EnsembleLayerNorm(2, hidden_dim)
        self.a_fc = BatchedEnsembleLinear(2, hidden_dim, hidden_dim, gain=math.sqrt(2.0))
        self.a_head = BatchedEnsembleLinear(2, hidden_dim, adv_bins, gain=0.0)

        self.v_trunk = SimBaTrunk(in_dim=self.x_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.v_head = nn.Linear(hidden_dim, qv_bins)
        nn.init.zeros_(self.v_head.weight)
        nn.init.zeros_(self.v_head.bias)

    def v_parameters(self) -> List[nn.Parameter]:
        return list(self.v_trunk.parameters()) + list(self.v_head.parameters())

    def q_adv_parameters(self) -> List[nn.Parameter]:
        return (
            list(self.q_in.parameters())
            + list(self.q_blocks.parameters())
            + list(self.q_out_norm.parameters())
            + list(self.q_head.parameters())
            + list(self.a_norm.parameters())
            + list(self.a_fc.parameters())
            + list(self.a_head.parameters())
        )

    def _forward_twin_trunk(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        xa = torch.cat([x, a], dim=-1).reshape(1, -1, self.xa_dim).expand(2, -1, -1)
        h = self.q_in(xa)
        for blk in self.q_blocks:
            h = blk(h)
        return self.q_out_norm(h)

    def forward_v_logits(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        xf = x.reshape(-1, self.x_dim)
        return self.v_head(self.v_trunk(xf)).reshape(*orig_shape, -1)

    def decode_v(self, x: torch.Tensor, qv_dist: ScaledExactSymExpCategorical) -> torch.Tensor:
        return qv_dist.decode(self.forward_v_logits(x))

    def forward_q_and_adv_logits(
        self, x: torch.Tensor, a: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape[:-1]
        h = self._forward_twin_trunk(x, a)
        q_both = self.q_head(h)
        h_a = scale_grad(h, 0.35)
        a_both = self.a_head(F.silu(self.a_fc(self.a_norm(h_a))))
        return (
            q_both[0].reshape(*orig_shape, -1),
            q_both[1].reshape(*orig_shape, -1),
            a_both[0].reshape(*orig_shape, -1),
            a_both[1].reshape(*orig_shape, -1),
        )

    def conservative_q(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        qv_dist: ScaledExactSymExpCategorical,
        min_weight: float = 1.0,
    ) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        h = self._forward_twin_trunk(x, a)
        q_both = qv_dist.decode(self.q_head(h))
        q1 = q_both[0].reshape(*orig_shape)
        q2 = q_both[1].reshape(*orig_shape)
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
        orig_shape = x.shape[:-1]
        h = self._forward_twin_trunk(x, a)
        a_both = adv_dist.decode(self.a_head(F.silu(self.a_fc(self.a_norm(h)))))
        a1 = a_both[0].reshape(*orig_shape)
        a2 = a_both[1].reshape(*orig_shape)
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
        ql1, ql2, al1, al2 = self.forward_q_and_adv_logits(x, a)
        q1 = qv_dist.decode(ql1)
        q2 = qv_dist.decode(ql2)
        a1 = adv_dist.decode(al1)
        a2 = adv_dist.decode(al2)
        if min_weight == 1.0:
            q_c = torch.minimum(q1, q2)
            a_c = torch.minimum(a1, a2)
        else:
            q_c = min_weight * torch.minimum(q1, q2) + (1.0 - min_weight) * 0.5 * (q1 + q2)
            a_c = min_weight * torch.minimum(a1, a2) + (1.0 - min_weight) * 0.5 * (a1 + a2)
        with torch.no_grad():
            a_ref_c = self.conservative_adv(x.detach(), a_ref_det.detach(), adv_dist, min_weight=min_weight)
        return q_c + vernier_weight * s_a * (a_c - a_ref_c)

    def vernier_uncentered_q_and_a(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        qv_dist: ScaledExactSymExpCategorical,
        adv_dist: ScaledExactSymExpCategorical,
        min_weight: float = 0.85,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ql1, ql2, al1, al2 = self.forward_q_and_adv_logits(x, a)
        q1 = qv_dist.decode(ql1)
        q2 = qv_dist.decode(ql2)
        a1 = adv_dist.decode(al1)
        a2 = adv_dist.decode(al2)
        q_c = min_weight * torch.minimum(q1, q2) + (1.0 - min_weight) * 0.5 * (q1 + q2)
        a_c = min_weight * torch.minimum(a1, a2) + (1.0 - min_weight) * 0.5 * (a1 + a2)
        return q_c, a_c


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


class LocallyLinearSequenceActor(nn.Module):
    r"""
    Pillar 2 Amortized Unbottlenecked Multi-Step Sequence Prior `\pi_\theta(U_{t:t+H} | x_t)` (`H = 3`):
    Locally-linear PD skip + Bilinear SimBa residual outputting bounded pre-tanh `U^{(0)} \in [-4.5, 4.5]`.
    """

    def __init__(
        self,
        x_dim: int,
        act_dim: int,
        plan_horizon: int = 3,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        log_std_min: float = -6.5,
        log_std_max: float = 0.50,
        mean_tanh_limit: float = 4.5,
    ):
        super().__init__()
        self.x_dim = int(x_dim)
        self.act_dim = int(act_dim)
        self.plan_horizon = int(plan_horizon)
        self.seq_act_dim = self.plan_horizon * self.act_dim
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.mean_tanh_limit = float(mean_tanh_limit)

        self.fc_lin = nn.Linear(self.x_dim, self.seq_act_dim)
        self.in_proj = nn.Linear(self.x_dim, hidden_dim)
        self.blocks = nn.ModuleList([BilinearSimBaBlock(hidden_dim) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.fc_nl_mean = nn.Linear(hidden_dim, self.seq_act_dim)
        self.fc_log_std = nn.Linear(hidden_dim, self.act_dim)

        nn.init.orthogonal_(self.fc_lin.weight, gain=0.01)
        nn.init.zeros_(self.fc_lin.bias)
        nn.init.orthogonal_(self.in_proj.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.in_proj.bias)
        nn.init.orthogonal_(self.fc_nl_mean.weight, gain=0.01)
        nn.init.zeros_(self.fc_nl_mean.bias)
        nn.init.orthogonal_(self.fc_log_std.weight, gain=0.01)
        nn.init.zeros_(self.fc_log_std.bias)

    def forward_sequence(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape[:-1]
        xf = x.reshape(-1, self.x_dim)
        h = self.in_proj(xf)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        raw_seq = self.fc_lin(xf) + self.fc_nl_mean(h)
        u_seq = self.mean_tanh_limit * torch.tanh(raw_seq / self.mean_tanh_limit)
        u_seq = u_seq.reshape(*orig_shape, self.plan_horizon, self.act_dim)
        log_std_0 = torch.clamp(self.fc_log_std(h), self.log_std_min, self.log_std_max).reshape(
            *orig_shape, self.act_dim
        )
        return u_seq, log_std_0

    def forward_step0(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u_seq, log_std_0 = self.forward_sequence(x)
        return u_seq[..., 0, :], log_std_0

    def sample_step0(
        self, x: torch.Tensor, custom_noise: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_0, log_std = self.forward_step0(x)
        std = log_std.exp()
        eps = torch.randn_like(u_0) if custom_noise is None else custom_noise
        u = u_0 + eps * std
        action = torch.tanh(u)
        log_prob_u = -0.5 * (eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        sum_log_prob = (log_prob_u - log_det_jac).sum(dim=-1)
        return action, sum_log_prob, log_std

    def sample_and_det_sequence(
        self, x: torch.Tensor, custom_noise: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u_seq, log_std = self.forward_sequence(x)
        u_0 = u_seq[..., 0, :]
        std = log_std.exp()
        u = u_0 + custom_noise * std
        pi_a0 = torch.tanh(u)
        det_a0 = torch.tanh(u_0)
        log_prob_u = -0.5 * (custom_noise.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        sum_log_prob = (log_prob_u - log_det_jac).sum(dim=-1)
        return pi_a0, det_a0, u_seq, sum_log_prob, log_std

    @torch.no_grad()
    def act_deterministic_step0(self, x: torch.Tensor) -> torch.Tensor:
        u_0, _ = self.forward_step0(x)
        return torch.tanh(u_0)


@dataclass
class FrontierEpisodeRecord:
    ep_return: float
    ep_id: int
    slot_start: int
    slot_count: int
    env_i: int
    s_i: int
    e_i: int


class TrajectoryAndFrontierMemoryStore:
    r"""
    High-Throughput GPU Trajectory Buffer + Stratified Episodic Frontier Memory `M`
    (Recency + Top-48 Elite Frontier Episodes) with Causal Terminal-Flush Deconvolution,
    exact Multi-Step Soft Entropy Discounts `ent_disc_pows`, and Static GPU Query Bank.
    """

    def __init__(
        self,
        num_envs: int,
        cap_per_env: int,
        obs_dim: int,
        act_dim: int,
        latent_dim: int,
        cfg: STEERJEPAConfig,
        device: torch.device,
    ):
        self.num_envs = int(num_envs)
        self.cap = int(cap_per_env)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.latent_dim = int(latent_dim)
        self.W = int(cfg.history_len)
        self.gamma = float(cfg.gamma)
        self.cfg = cfg
        self.device = device

        self.obs = torch.zeros((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((self.num_envs, self.cap, act_dim), dtype=torch.float32, device=device)
        self.raw_rew = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.rew = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.term = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.expl_dev = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.ep_start = torch.zeros((self.num_envs, self.cap), dtype=torch.long, device=device)
        self.ep_end = torch.full((self.num_envs, self.cap), 999_999_999, dtype=torch.long, device=device)
        self.ep_id_grid = torch.full((self.num_envs, self.cap), -1, dtype=torch.long, device=device)

        self.ptr = 0
        self.num_episodes = 0
        self.cur_ep_start = np.zeros((self.num_envs,), dtype=np.int64)
        self.cur_ep_id = np.arange(self.num_envs, dtype=np.int64)
        self.next_ep_id = int(self.num_envs)

        self.ptr_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.ptr_f32_gpu = torch.ones((), dtype=torch.float32, device=device)
        self.max_ptr_gpu = torch.zeros((), dtype=torch.long, device=device)
        self.rec_lo_f64_gpu = torch.zeros((), dtype=torch.float64, device=device)
        self.rec_span_f64_gpu = torch.ones((), dtype=torch.float64, device=device)

        self.max_frontier_episodes = max(4, int(cfg.max_frontier_episodes))
        self.elite_env_gpu = torch.zeros((self.max_frontier_episodes,), dtype=torch.long, device=device)
        self.elite_s_gpu = torch.zeros((self.max_frontier_episodes,), dtype=torch.long, device=device)
        self.elite_span_f64_gpu = torch.ones((self.max_frontier_episodes,), dtype=torch.float64, device=device)
        self.num_elite_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.max_elite_idx_gpu = torch.zeros((), dtype=torch.long, device=device)
        self.has_elite_gpu = torch.zeros((), dtype=torch.bool, device=device)

        max_h = max(cfg.wm_horizon, cfg.med_horizon, cfg.long_horizon, 128)
        steps_ar = torch.arange(max_h + 1, dtype=torch.float32, device=device)
        self.gamma_pows = self.gamma ** steps_ar
        # Exact multi-step discounted future entropy `sum_{j=1}^k gamma^j = gamma * (1 - gamma^k) / (1 - gamma)`
        self.ent_disc_pows = self.gamma * (1.0 - (self.gamma ** steps_ar)) / max(1.0 - self.gamma, 1e-8)
        self.zero_act = torch.zeros((1, 1, self.act_dim), dtype=torch.float32, device=device)

        self.obs_mean = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
        self.obs_inv_std = torch.ones((obs_dim,), dtype=torch.float32, device=device)
        self.delta_inv_std = torch.ones((obs_dim,), dtype=torch.float32, device=device)
        self.delta_to_obs_scale = torch.ones((obs_dim,), dtype=torch.float32, device=device)
        self.rho_ctx = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
        self.has_static_ctx: bool = False
        self.ctx_locked: bool = False
        self.detected_ctx_count: float = 0.0
        self.obs_clip = float(cfg.obs_clip)
        self.delta_clip = float(cfg.delta_clip)

        # Stratified Episodic Frontier Memory M
        self.rec_cap = int(cfg.mem_recency_cap)
        self.frontier_block_size = max(1, int(cfg.mem_frontier_cap) // self.max_frontier_episodes)
        self.frontier_cap = self.frontier_block_size * self.max_frontier_episodes
        self.mem_cap = self.rec_cap + self.frontier_cap

        self.mem_env_idx = torch.zeros((self.mem_cap,), dtype=torch.long, device=device)
        self.mem_t_idx = torch.zeros((self.mem_cap,), dtype=torch.long, device=device)
        self.mem_ep_end = torch.zeros((self.mem_cap,), dtype=torch.long, device=device)
        self.mem_ep_id = torch.full((self.mem_cap,), -1, dtype=torch.long, device=device)

        self.mem_z = torch.zeros((self.mem_cap, self.latent_dim), dtype=torch.float32, device=device)
        self.mem_act = torch.zeros((self.mem_cap, self.act_dim), dtype=torch.float32, device=device)
        self.mem_r50 = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_disc50 = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_g_real = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_g_tilde = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_dg_resid = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)

        self.qbank_half = max(256, int(cfg.fast_query_bank_cap) // 2)
        self.qbank_cap = 2 * self.qbank_half
        self.qbank_z = torch.zeros((self.qbank_cap, self.latent_dim), dtype=torch.float32, device=device)
        self.qbank_a = torch.zeros((self.qbank_cap, self.act_dim), dtype=torch.float32, device=device)
        self.qbank_g = torch.zeros((self.qbank_cap,), dtype=torch.float32, device=device)
        self.qbank_dg = torch.zeros((self.qbank_cap,), dtype=torch.float32, device=device)
        self.qbank_e = torch.zeros((self.qbank_cap,), dtype=torch.long, device=device)
        self.qbank_t = torch.zeros((self.qbank_cap,), dtype=torch.long, device=device)
        self.qbank_ret_std = torch.ones((), dtype=torch.float32, device=device)
        self.qbank_resid_std = torch.full((), 0.1, dtype=torch.float32, device=device)
        self.qbank_ready = False

        self.rec_ptr = 0
        self.rec_size = 0
        self.frontier_records: List[FrontierEpisodeRecord] = []

    def sync_gpu_ptrs(self) -> None:
        p = max(self.ptr, 1)
        rec_lo = max(0, p - int(self.cfg.recent_window_per_env))
        self.ptr_f64_gpu.fill_(float(p))
        self.ptr_f32_gpu.fill_(float(p))
        self.max_ptr_gpu.fill_(p - 1)
        self.rec_lo_f64_gpu.fill_(float(rec_lo))
        self.rec_span_f64_gpu.fill_(float(max(1, p - rec_lo)))

    def _sync_elite_gpu_table(self) -> None:
        n_el = len(self.frontier_records)
        if n_el == 0:
            self.has_elite_gpu.fill_(False)
            self.num_elite_f64_gpu.fill_(1.0)
            self.max_elite_idx_gpu.fill_(0)
            return
        envs_np = np.array([r.env_i for r in self.frontier_records], dtype=np.int64)
        s_np = np.array([r.s_i for r in self.frontier_records], dtype=np.int64)
        span_np = np.array([max(1, r.e_i - r.s_i + 1) for r in self.frontier_records], dtype=np.float64)
        self.elite_env_gpu[:n_el].copy_(torch.as_tensor(envs_np, dtype=torch.long, device=self.device))
        self.elite_s_gpu[:n_el].copy_(torch.as_tensor(s_np, dtype=torch.long, device=self.device))
        self.elite_span_f64_gpu[:n_el].copy_(torch.as_tensor(span_np, dtype=torch.float64, device=self.device))
        self.num_elite_f64_gpu.fill_(float(n_el))
        self.max_elite_idx_gpu.fill_(n_el - 1)
        self.has_elite_gpu.fill_(True)

    def sync_normalization(
        self, obs_rms: RunningMeanStd, delta_rms: ZeroCenteredRMS, obs_clip: float, delta_clip: float
    ) -> None:
        self.obs_clip = float(obs_clip)
        self.delta_clip = float(delta_clip)
        obs_var_t = torch.as_tensor(obs_rms.var, dtype=torch.float32, device=self.device)
        del_sq_t = torch.as_tensor(delta_rms.sq_mean, dtype=torch.float32, device=self.device)
        self.obs_mean.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=self.device))
        self.obs_inv_std.copy_(torch.rsqrt(obs_var_t + 1e-8))
        self.delta_inv_std.copy_(torch.rsqrt(del_sq_t + 1e-6))
        self.delta_to_obs_scale.copy_(torch.sqrt((del_sq_t + 1e-6) / (obs_var_t + 1e-8)))

        if obs_rms.count > 256.0 and hasattr(delta_rms, "raw_sq_mean"):
            var_np = np.maximum(obs_rms.var, 1e-12)
            raw_sq_np = np.maximum(delta_rms.raw_sq_mean, 1e-14)
            log_ratio = np.log(var_np / (raw_sq_np + 1e-13))
            active_var = ((obs_rms.var > 2e-5) & (delta_rms.raw_sq_mean < 1e-11)).astype(np.float32)
            rho_np = (active_var / (1.0 + np.exp(-np.clip(4.0 * (log_ratio - 12.0), -20.0, 20.0)))).astype(
                np.float32
            )
            self.detected_ctx_count = float(np.sum(rho_np))
            if not self.ctx_locked:
                self.has_static_ctx = bool(self.detected_ctx_count > 0.25)
            self.rho_ctx.copy_(torch.as_tensor(rho_np, dtype=torch.float32, device=self.device))

    def norm_obs(self, raw_o: torch.Tensor) -> torch.Tensor:
        return torch.clamp((raw_o - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)

    def norm_delta(self, raw_d: torch.Tensor) -> torch.Tensor:
        return torch.clamp(raw_d * self.delta_inv_std, -self.delta_clip, self.delta_clip)

    @torch.no_grad()
    def build_x_and_z_from_windows(
        self,
        win_obs: torch.Tensor,
        win_act: torch.Tensor,
        sysid_targ: CausalSysIDEncoder,
        jepa_targ: FrontierLatentJEPAEncoder,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        no = self.norm_obs(win_obs[:, -1])
        nd = self.norm_delta(win_obs[:, 1:] - win_obs[:, :-1])
        z_sys = sysid_targ.forward_single(nd, win_act)
        a_prev1 = win_act[:, -1]
        a_prev2 = win_act[:, -2] if win_act.shape[1] >= 2 else torch.zeros_like(a_prev1)
        x = torch.cat([no, nd[:, -1], a_prev1, a_prev2, z_sys], dim=-1)
        z = jepa_targ(x, rho_ctx=self.rho_ctx, has_static_ctx=self.has_static_ctx)
        return x, z

    @torch.no_grad()
    def build_x_from_windows(
        self,
        win_obs: torch.Tensor,
        win_act: torch.Tensor,
        sysid_targ: CausalSysIDEncoder,
    ) -> torch.Tensor:
        no = self.norm_obs(win_obs[:, -1])
        nd = self.norm_delta(win_obs[:, 1:] - win_obs[:, :-1])
        z_sys = sysid_targ.forward_single(nd, win_act)
        a_prev1 = win_act[:, -1]
        a_prev2 = win_act[:, -2] if win_act.shape[1] >= 2 else torch.zeros_like(a_prev1)
        return torch.cat([no, nd[:, -1], a_prev1, a_prev2, z_sys], dim=-1)

    def _gather_windows_at_step(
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

    def _gather_after_windows(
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

    @property
    def frontier_size(self) -> int:
        return sum(r.slot_count for r in self.frontier_records)

    @property
    def mem_size(self) -> int:
        return int(self.rec_size + self.frontier_size)

    def _active_slot_indices(self) -> torch.Tensor:
        parts = []
        if self.rec_size > 0:
            parts.append(torch.arange(0, self.rec_size, dtype=torch.long, device=self.device))
        for r in self.frontier_records:
            parts.append(
                torch.arange(r.slot_start, r.slot_start + r.slot_count, dtype=torch.long, device=self.device)
            )
        if not parts:
            return torch.empty((0,), dtype=torch.long, device=self.device)
        return torch.cat(parts, dim=0)

    @torch.no_grad()
    def add_step_batch(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        next_obs: np.ndarray,
        term: np.ndarray,
        done: np.ndarray,
        expl_dev: np.ndarray,
        sysid_targ: CausalSysIDEncoder,
        jepa_targ: FrontierLatentJEPAEncoder,
        critic_targ: Optional[VernierMultiHorizonPotential] = None,
        qv_dist: Optional[ScaledExactSymExpCategorical] = None,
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
        self.expl_dev[:, p].copy_(torch.as_tensor(expl_dev, dtype=torch.float32, device=self.device))
        self.ep_start[:, p].copy_(torch.as_tensor(self.cur_ep_start, dtype=torch.long, device=self.device))
        self.ep_id_grid[:, p].copy_(torch.as_tensor(self.cur_ep_id, dtype=torch.long, device=self.device))

        self.ptr = p + 1

        for i in range(self.num_envs):
            if done[i]:
                s_i = int(self.cur_ep_start[i])
                eid_num = int(self.cur_ep_id[i])
                T = p - s_i + 1
                self.ep_end[i, s_i : p + 1] = p
                self.num_episodes += 1

                raw_ep_ret = float(self.raw_rew[i, s_i : p + 1].sum().item())
                ended_by_failure = bool(term[i] > 0.5)

                # Task-agnostic causal terminal-flush deconvolution for delayed-reward failure bursts
                if (
                    ended_by_failure
                    and T >= 2
                    and float(rew[i]) > 0.0
                    and float(self.raw_rew[i, p - 1].item()) == 0.0
                ):
                    prev_r = self.raw_rew[i, s_i:p]
                    nz = torch.nonzero(prev_r.abs() > 1e-8, as_tuple=False)
                    first_zero = int(s_i + int(nz[-1].item()) + 1) if nz.numel() > 0 else s_i
                    n_alive_zero = p - first_zero
                    if n_alive_zero >= 1:
                        self.rew[i, first_zero:p] = float(rew[i]) / float(n_alive_zero)
                        self.rew[i, p] = 0.0

                self._ingest_completed_episode(
                    env_i=i,
                    s_i=s_i,
                    e_i=p,
                    ep_id=eid_num,
                    raw_ep_ret=raw_ep_ret,
                    ended_by_failure=ended_by_failure,
                    sysid_targ=sysid_targ,
                    jepa_targ=jepa_targ,
                    critic_targ=critic_targ,
                    qv_dist=qv_dist,
                )

                self.cur_ep_start[i] = p + 1
                self.cur_ep_id[i] = self.next_ep_id
                self.next_ep_id += 1

    @torch.no_grad()
    def _ingest_completed_episode(
        self,
        env_i: int,
        s_i: int,
        e_i: int,
        ep_id: int,
        raw_ep_ret: float,
        ended_by_failure: bool,
        sysid_targ: CausalSysIDEncoder,
        jepa_targ: FrontierLatentJEPAEncoder,
        critic_targ: Optional[VernierMultiHorizonPotential] = None,
        qv_dist: Optional[ScaledExactSymExpCategorical] = None,
        allow_frontier: bool = True,
    ) -> None:
        T = e_i - s_i + 1
        ep_rews = self.rew[env_i, s_i : e_i + 1]
        if not ended_by_failure and T >= 20:
            tail_slice = ep_rews[max(0, T - 50) :]
            v_tail = float(tail_slice.mean().item()) / max(1.0 - self.gamma, 1e-4)
        else:
            v_tail = 0.0

        ep_rews_np = ep_rews.cpu().numpy()
        rtg_np = np.empty((T,), dtype=np.float32)
        running = float(v_tail)
        for idx_rev in range(T - 1, -1, -1):
            running = float(ep_rews_np[idx_rev]) + self.gamma * running
            rtg_np[idx_rev] = running
        g_real = torch.as_tensor(rtg_np, dtype=torch.float32, device=self.device)

        t_coords = torch.arange(s_i, e_i + 1, dtype=torch.long, device=self.device)
        e_coords = torch.full_like(t_coords, env_i)
        ep_end_vec = torch.full_like(t_coords, e_i)
        s_vec = torch.full_like(t_coords, s_i)

        w_obs, w_act = self._gather_windows_at_step(e_coords, t_coords)
        term_obs, term_act = self._gather_after_windows(e_coords[-1:], t_coords[-1:], s_vec[-1:])
        all_x, all_z = self.build_x_and_z_from_windows(
            torch.cat([w_obs, term_obs], dim=0),
            torch.cat([w_act, term_act], dim=0),
            sysid_targ,
            jepa_targ,
        )
        x_ep = all_x[:T]
        z_ep = all_z[:T]
        idx_local = torch.arange(T, dtype=torch.long, device=self.device)
        x50_ep = all_x[torch.clamp(idx_local + self.cfg.long_horizon, max=T)]

        offs50 = torch.arange(self.cfg.long_horizon, dtype=torch.long, device=self.device)
        q_grid = t_coords[:, None] + offs50[None, :]
        valid = q_grid <= e_i
        q_clamped = torch.clamp(q_grid, max=e_i)
        rews50 = torch.where(valid, self.rew[env_i, q_clamped], 0.0)
        r50 = torch.matmul(rews50, self.gamma_pows[: self.cfg.long_horizon])
        last_q = torch.clamp(t_coords + (self.cfg.long_horizon - 1), max=e_i)
        steps_taken = last_q - t_coords + 1
        disc50 = self.gamma_pows[steps_taken] * (1.0 - self.term[env_i, last_q])
        acts_ep = self.act[env_i, s_i : e_i + 1]

        if critic_targ is not None and qv_dist is not None:
            v_both = critic_targ.decode_v(torch.cat([x_ep, x50_ep], dim=0), qv_dist)
            v0_ep, v50_ep = torch.chunk(v_both, 2, dim=0)
            g_tilde = torch.maximum(g_real, r50 + disc50 * v50_ep)
            dg_resid = g_tilde - v0_ep
        else:
            g_tilde = g_real.clone()
            dg_resid = torch.zeros_like(g_real)

        self._insert_recency(
            e_coords, t_coords, ep_end_vec, ep_id, z_ep, acts_ep, r50, disc50, g_real, g_tilde, dg_resid
        )
        if allow_frontier:
            self._maybe_insert_frontier(
                raw_ep_ret, ep_id, env_i, s_i, e_i, e_coords, t_coords, ep_end_vec,
                z_ep, acts_ep, r50, disc50, g_real, g_tilde, dg_resid,
            )

    def _write_slots(
        self,
        sl: slice,
        e_c: torch.Tensor,
        t_c: torch.Tensor,
        end_c: torch.Tensor,
        ep_id: int,
        z: torch.Tensor,
        act: torch.Tensor,
        r50: torch.Tensor,
        disc50: torch.Tensor,
        g_real: torch.Tensor,
        g_tilde: torch.Tensor,
        dg_resid: torch.Tensor,
    ) -> None:
        self.mem_env_idx[sl] = e_c
        self.mem_t_idx[sl] = t_c
        self.mem_ep_end[sl] = end_c
        self.mem_ep_id[sl] = ep_id
        self.mem_z[sl] = z
        self.mem_act[sl] = act
        self.mem_r50[sl] = r50
        self.mem_disc50[sl] = disc50
        self.mem_g_real[sl] = g_real
        self.mem_g_tilde[sl] = g_tilde
        self.mem_dg_resid[sl] = dg_resid

    def _insert_recency(
        self,
        e_c: torch.Tensor,
        t_c: torch.Tensor,
        end_c: torch.Tensor,
        ep_id: int,
        z: torch.Tensor,
        act: torch.Tensor,
        r50: torch.Tensor,
        disc50: torch.Tensor,
        g_real: torch.Tensor,
        g_tilde: torch.Tensor,
        dg_resid: torch.Tensor,
    ) -> None:
        n = int(t_c.shape[0])
        if n > self.rec_cap:
            e_c, t_c, end_c = e_c[-self.rec_cap :], t_c[-self.rec_cap :], end_c[-self.rec_cap :]
            z, act = z[-self.rec_cap :], act[-self.rec_cap :]
            r50, disc50 = r50[-self.rec_cap :], disc50[-self.rec_cap :]
            g_real, g_tilde, dg_resid = g_real[-self.rec_cap :], g_tilde[-self.rec_cap :], dg_resid[-self.rec_cap :]
            n = self.rec_cap

        ptr = self.rec_ptr
        end = ptr + n
        if end <= self.rec_cap:
            self._write_slots(slice(ptr, end), e_c, t_c, end_c, ep_id, z, act, r50, disc50, g_real, g_tilde, dg_resid)
        else:
            f = self.rec_cap - ptr
            self._write_slots(
                slice(ptr, self.rec_cap), e_c[:f], t_c[:f], end_c[:f], ep_id, z[:f], act[:f],
                r50[:f], disc50[:f], g_real[:f], g_tilde[:f], dg_resid[:f]
            )
            rem = n - f
            self._write_slots(
                slice(0, rem), e_c[f:], t_c[f:], end_c[f:], ep_id, z[f:], act[f:],
                r50[f:], disc50[f:], g_real[f:], g_tilde[f:], dg_resid[f:]
            )
        self.rec_ptr = end % self.rec_cap
        self.rec_size = min(self.rec_size + n, self.rec_cap)

    def _maybe_insert_frontier(
        self,
        ep_ret: float,
        ep_id: int,
        env_i: int,
        s_i: int,
        e_i: int,
        e_c: torch.Tensor,
        t_c: torch.Tensor,
        end_c: torch.Tensor,
        z: torch.Tensor,
        act: torch.Tensor,
        r50: torch.Tensor,
        disc50: torch.Tensor,
        g_real: torch.Tensor,
        g_tilde: torch.Tensor,
        dg_resid: torch.Tensor,
    ) -> None:
        B_blk = self.frontier_block_size
        if len(self.frontier_records) < self.max_frontier_episodes:
            blk_idx = len(self.frontier_records)
            slot_start = self.rec_cap + blk_idx * B_blk
            replace_pos = None
        else:
            worst_pos = min(
                range(len(self.frontier_records)), key=lambda idx: self.frontier_records[idx].ep_return
            )
            if ep_ret <= self.frontier_records[worst_pos].ep_return:
                return
            slot_start = self.frontier_records[worst_pos].slot_start
            replace_pos = worst_pos

        T = int(t_c.shape[0])
        sel = (
            torch.arange(T, dtype=torch.long, device=self.device)
            if T <= B_blk
            else torch.linspace(0, T - 1, B_blk, device=self.device).long()
        )
        cnt = int(sel.shape[0])
        self._write_slots(
            slice(slot_start, slot_start + cnt),
            e_c[sel], t_c[sel], end_c[sel], ep_id,
            z[sel], act[sel], r50[sel], disc50[sel], g_real[sel], g_tilde[sel], dg_resid[sel],
        )
        rec = FrontierEpisodeRecord(
            ep_return=ep_ret, ep_id=ep_id, slot_start=slot_start, slot_count=cnt,
            env_i=env_i, s_i=s_i, e_i=e_i,
        )
        if replace_pos is None:
            self.frontier_records.append(rec)
        else:
            self.frontier_records[replace_pos] = rec
        self._sync_elite_gpu_table()

    @torch.no_grad()
    def seed_initial_live_segments_if_empty(
        self,
        sysid_targ: CausalSysIDEncoder,
        jepa_targ: FrontierLatentJEPAEncoder,
        critic_targ: VernierMultiHorizonPotential,
        qv_dist: ScaledExactSymExpCategorical,
    ) -> None:
        if self.mem_size == 0 and self.ptr >= self.cfg.long_horizon + 16:
            e_end = self.ptr - 1
            for i in range(self.num_envs):
                s_i = int(self.cur_ep_start[i])
                if (e_end - s_i + 1) >= self.cfg.long_horizon + 8:
                    self._ingest_completed_episode(
                        env_i=i,
                        s_i=s_i,
                        e_i=e_end,
                        ep_id=int(self.cur_ep_id[i]),
                        raw_ep_ret=float(self.raw_rew[i, s_i : e_end + 1].sum().item()),
                        ended_by_failure=False,
                        sysid_targ=sysid_targ,
                        jepa_targ=jepa_targ,
                        critic_targ=critic_targ,
                        qv_dist=qv_dist,
                        allow_frontier=False,
                    )
        self.refresh_static_query_bank(sysid_targ=sysid_targ, jepa_targ=jepa_targ, critic_targ=critic_targ, qv_dist=qv_dist)

    @torch.no_grad()
    def refresh_static_query_bank(
        self,
        sysid_targ: CausalSysIDEncoder,
        jepa_targ: FrontierLatentJEPAEncoder,
        critic_targ: VernierMultiHorizonPotential,
        qv_dist: ScaledExactSymExpCategorical,
    ) -> None:
        """Fast periodic refresh of the 2,048-key static GPU query bank with fresh latents & residuals."""
        slots = self._active_slot_indices()
        N = int(slots.shape[0])
        if N == 0:
            return

        H = self.qbank_half
        if self.rec_size > 0:
            rec_pick = torch.linspace(0, self.rec_size - 1, H, device=self.device).long()
        else:
            rec_pick = slots[torch.arange(H, device=self.device) % N]

        if len(self.frontier_records) > 0:
            fr_all = torch.cat(
                [
                    torch.arange(r.slot_start, r.slot_start + r.slot_count, dtype=torch.long, device=self.device)
                    for r in self.frontier_records
                ],
                dim=0,
            )
            Nf = int(fr_all.shape[0])
            fr_pick = (
                fr_all[torch.linspace(0, Nf - 1, H, device=self.device).long()]
                if Nf >= H
                else fr_all[torch.arange(H, device=self.device) % Nf]
            )
        else:
            fr_pick = rec_pick

        bank_idx = torch.cat([rec_pick, fr_pick], dim=0)
        e_b = self.mem_env_idx[bank_idx]
        t_b = self.mem_t_idx[bank_idx]
        end_b = self.mem_ep_end[bank_idx]
        s_b = self.ep_start[e_b, t_b]

        wo_0, wa_0 = self._gather_windows_at_step(e_b, t_b)
        x0_b, z0_b = self.build_x_and_z_from_windows(wo_0, wa_0, sysid_targ, jepa_targ)

        last50 = torch.minimum(t_b + (self.cfg.long_horizon - 1), end_b)
        wo_50, wa_50 = self._gather_after_windows(e_b, last50, s_b)
        x50_b = self.build_x_from_windows(wo_50, wa_50, sysid_targ)

        v_both = critic_targ.decode_v(torch.cat([x0_b, x50_b], dim=0), qv_dist)
        v0_b, v50_b = torch.chunk(v_both, 2, dim=0)
        r50_b = self.mem_r50[bank_idx]
        d50_b = self.mem_disc50[bank_idx]
        g_real_b = self.mem_g_real[bank_idx]
        g_tilde_b = torch.maximum(g_real_b, r50_b + d50_b * v50_b)
        dg_b = g_tilde_b - v0_b

        self.mem_z[bank_idx] = z0_b
        self.mem_g_tilde[bank_idx] = g_tilde_b
        self.mem_dg_resid[bank_idx] = dg_b

        self.qbank_z.copy_(z0_b)
        self.qbank_a.copy_(self.mem_act[bank_idx])
        self.qbank_g.copy_(g_tilde_b)
        self.qbank_dg.copy_(dg_b)
        self.qbank_e.copy_(e_b)
        self.qbank_t.copy_(t_b)
        self.qbank_ret_std.copy_(torch.clamp(g_tilde_b.std(), min=1e-3))
        self.qbank_resid_std.copy_(torch.clamp(dg_b.std(), min=1e-3))
        self.qbank_ready = True

    def _sample_stratified_coords(self, total_b: int) -> Tuple[torch.Tensor, torch.Tensor]:
        b_rec = int(round(total_b * self.cfg.recent_batch_frac))
        b_eli = int(round(total_b * self.cfg.elite_batch_frac))
        b_uni = total_b - b_rec - b_eli

        u_env = torch.rand((total_b,), dtype=torch.float64, device=self.device)
        env_rand = torch.clamp((u_env * float(self.num_envs)).long(), 0, self.num_envs - 1)

        u_uni = torch.rand((b_uni,), dtype=torch.float64, device=self.device)
        t_uni = torch.minimum((u_uni * self.ptr_f64_gpu).long(), self.max_ptr_gpu)

        u_rec = torch.rand((b_rec,), dtype=torch.float64, device=self.device)
        t_rec = torch.minimum(
            (self.rec_lo_f64_gpu + u_rec * self.rec_span_f64_gpu).long(), self.max_ptr_gpu
        )

        u_ek = torch.rand((b_eli,), dtype=torch.float64, device=self.device)
        k_eli = torch.minimum((u_ek * self.num_elite_f64_gpu).long(), self.max_elite_idx_gpu)
        u_et = torch.rand((b_eli,), dtype=torch.float64, device=self.device)
        t_eli_raw = self.elite_s_gpu[k_eli] + (u_et * self.elite_span_f64_gpu[k_eli]).long()
        t_eli_fb = torch.minimum((u_et * self.ptr_f64_gpu).long(), self.max_ptr_gpu)
        t_eli = torch.where(self.has_elite_gpu, torch.minimum(t_eli_raw, self.max_ptr_gpu), t_eli_fb)
        env_eli = torch.where(self.has_elite_gpu, self.elite_env_gpu[k_eli], env_rand[b_uni + b_rec :])

        env_idx = torch.cat([env_rand[: b_uni + b_rec], env_eli], dim=0)
        t_idx = torch.cat([t_uni, t_rec, t_eli], dim=0)
        perm = torch.argsort(torch.rand((total_b,), dtype=torch.float32, device=self.device))
        return env_idx[perm], t_idx[perm]

    def _multi_step_return_and_boot(
        self,
        env_idx: torch.Tensor,
        t_idx: torch.Tensor,
        s: torch.Tensor,
        e: torch.Tensor,
        horizon_n: int,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        offs = torch.arange(horizon_n, dtype=torch.long, device=self.device)
        q_grid = t_idx[:, None] + offs[None, :]
        valid = q_grid <= e[:, None]
        q_clamped = torch.minimum(q_grid, e[:, None])

        rews = torch.where(valid, self.rew[env_idx[:, None], q_clamped], 0.0)
        disc_rew_sum = torch.matmul(rews, self.gamma_pows[:horizon_n])

        if horizon_n > 1:
            devs = torch.where(valid[:, 1:], self.expl_dev[env_idx[:, None], q_clamped[:, 1:]], 0.0)
            cum_expl_dev = devs.sum(dim=-1)
        else:
            cum_expl_dev = torch.zeros_like(disc_rew_sum)

        last_q = torch.minimum(t_idx + (horizon_n - 1), e)
        steps_taken = last_q - t_idx + 1
        alive_after = 1.0 - self.term[env_idx, last_q]
        boot_discount = self.gamma_pows[steps_taken] * alive_after
        # Exact discounted entropy sum over the `steps_taken - 1` alive intermediate steps j = 1..k-1
        interm_ent_discount = self.ent_disc_pows[torch.clamp(steps_taken - 1, min=0)]
        boot_obs, boot_act = self._gather_after_windows(env_idx, last_q, s)
        return disc_rew_sum, boot_discount, interm_ent_discount, alive_after, cum_expl_dev, boot_obs, boot_act

    def sample_outer_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        B = int(batch_size)
        H_wm = max(3, int(self.cfg.wm_horizon))
        env_idx, t_idx = self._sample_stratified_coords(B)
        age_env_steps = torch.clamp(self.ptr_f32_gpu - t_idx.float(), min=0.0) * float(self.num_envs)

        s = self.ep_start[env_idx, t_idx]
        e = torch.minimum(self.ep_end[env_idx, t_idx], self.max_ptr_gpu)

        offs_hist = torch.arange(-(self.W - 1), 1, dtype=torch.long, device=self.device)
        q_hist = torch.maximum(t_idx[:, None] + offs_hist[None, :], s[:, None])
        obs_hist = self.obs[env_idx[:, None], q_hist]

        offs_fut = torch.arange(0, H_wm, dtype=torch.long, device=self.device)
        q_fut_raw = t_idx[:, None] + offs_fut[None, :]
        valid_wm = (q_fut_raw <= e[:, None]).float()
        q_fut = torch.minimum(q_fut_raw, e[:, None])
        obs_fut = self.next_obs[env_idx[:, None], q_fut]
        seq_obs = torch.cat([obs_hist, obs_fut], dim=1)

        offs_act = torch.arange(-(self.W - 1), H_wm, dtype=torch.long, device=self.device)
        q_act_raw = t_idx[:, None] + offs_act[None, :]
        act_valid = (q_act_raw >= s[:, None]) & (q_act_raw <= e[:, None])
        q_act = torch.clamp(q_act_raw, s[:, None], e[:, None])
        seq_act = torch.where(act_valid.unsqueeze(-1), self.act[env_idx[:, None], q_act], self.zero_act)

        fut_rew = torch.where(valid_wm > 0.5, self.rew[env_idx[:, None], q_fut], 0.0)
        fut_term = torch.where(valid_wm > 0.5, self.term[env_idx[:, None], q_fut], 0.0)

        r_5, disc_5, edisc_5, alive_5, dev_5, bobs_5, bact_5 = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, self.cfg.med_horizon
        )
        r_50, disc_50, edisc_50, alive_50, dev_50, bobs_50, bact_50 = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, self.cfg.long_horizon
        )

        return {
            "env_idx": env_idx,
            "t_idx": t_idx,
            "age_env_steps": age_env_steps,
            "seq_obs": seq_obs,
            "seq_act": seq_act,
            "valid_wm": valid_wm,
            "fut_rew": fut_rew,
            "fut_term": fut_term,
            "r_1": fut_rew[:, 0],
            "disc_1": self.gamma * (1.0 - fut_term[:, 0]),
            "r_5": r_5,
            "disc_5": disc_5,
            "edisc_5": edisc_5,
            "alive_5": alive_5,
            "dev_5": dev_5,
            "bobs_5": bobs_5,
            "bact_5": bact_5,
            "r_50": r_50,
            "disc_50": disc_50,
            "edisc_50": edisc_50,
            "alive_50": alive_50,
            "dev_50": dev_50,
            "bobs_50": bobs_50,
            "bact_50": bact_50,
        }

    def sample_fast_pool(self, total_batch_size: int) -> Dict[str, torch.Tensor]:
        env_idx, t_idx = self._sample_stratified_coords(total_batch_size)
        age_env_steps = torch.clamp(self.ptr_f32_gpu - t_idx.float(), min=0.0) * float(self.num_envs)
        s = self.ep_start[env_idx, t_idx]
        e = torch.minimum(self.ep_end[env_idx, t_idx], self.max_ptr_gpu)

        offs_hist = torch.arange(-(self.W - 1), 1, dtype=torch.long, device=self.device)
        q_hist = torch.maximum(t_idx[:, None] + offs_hist[None, :], s[:, None])
        obs_hist = self.obs[env_idx[:, None], q_hist]
        obs_1 = self.next_obs[env_idx, t_idx].unsqueeze(1)
        seq_obs_1 = torch.cat([obs_hist, obs_1], dim=1)

        offs_act = torch.arange(-(self.W - 1), 1, dtype=torch.long, device=self.device)
        q_act_raw = t_idx[:, None] + offs_act[None, :]
        act_valid = (q_act_raw >= s[:, None]) & (q_act_raw <= e[:, None])
        q_act = torch.clamp(q_act_raw, s[:, None], e[:, None])
        seq_act_1 = torch.where(act_valid.unsqueeze(-1), self.act[env_idx[:, None], q_act], self.zero_act)

        r_1 = self.rew[env_idx, t_idx]
        disc_1 = self.gamma * (1.0 - self.term[env_idx, t_idx])

        r_5, disc_5, edisc_5, alive_5, dev_5, bobs_5, bact_5 = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, self.cfg.med_horizon
        )
        r_50, disc_50, edisc_50, alive_50, dev_50, bobs_50, bact_50 = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, self.cfg.long_horizon
        )

        return {
            "age_env_steps": age_env_steps,
            "seq_obs_1": seq_obs_1,
            "seq_act_1": seq_act_1,
            "r_1": r_1,
            "disc_1": disc_1,
            "r_5": r_5,
            "disc_5": disc_5,
            "edisc_5": edisc_5,
            "alive_5": alive_5,
            "dev_5": dev_5,
            "bobs_5": bobs_5,
            "bact_5": bact_5,
            "r_50": r_50,
            "disc_50": disc_50,
            "edisc_50": edisc_50,
            "alive_50": alive_50,
            "dev_50": dev_50,
            "bobs_50": bobs_50,
            "bact_50": bact_50,
        }


@torch.no_grad()
def fit_frontier_memory_residual(
    query_z: torch.Tensor,
    qbank_z: torch.Tensor,
    qbank_a: torch.Tensor,
    qbank_g: torch.Tensor,
    qbank_dg: torch.Tensor,
    resid_std: torch.Tensor,
    cfg: STEERJEPAConfig,
    qbank_e: Optional[torch.Tensor] = None,
    qbank_t: Optional[torch.Tensor] = None,
    query_e: Optional[torch.Tensor] = None,
    query_t: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    r"""
    CUDAGraph-native Stratified Retrieval + Jacobi-PCG Local Weighted Ridge over Episodic Frontier Memory
    residuals `\delta G_i = \tilde{G}_i - V(x_i)` in the 192D hyperspherical JEPA key space.
    """
    B, d = query_z.shape
    H = qbank_z.shape[0] // 2
    d_f = float(d)
    d_inv = 1.0 / d_f
    kr = min(int(cfg.top_k_rec), H)
    kf = min(int(cfg.top_k_front), H)

    def _half_retrieve(sl: slice, k_out: int) -> Tuple[torch.Tensor, torch.Tensor]:
        bz = qbank_z[sl]
        sims = (query_z @ bz.T) * d_inv
        if query_e is None or query_t is None or qbank_e is None or qbank_t is None:
            return torch.topk(sims, k=k_out, dim=-1)
        be = qbank_e[sl]
        bt = qbank_t[sl]
        k_pre = min(k_out + 16, H)
        ps, pi = torch.topk(sims, k=k_pre, dim=-1)
        near = (be[pi] == query_e.unsqueeze(1)) & ((bt[pi] - query_t.unsqueeze(1)).abs() <= 8)
        ms = ps.masked_fill(near, -2.0)
        all_m = ms.max(dim=-1, keepdim=True).values < -1.5
        fs = torch.where(all_m, ps, ms)
        ts, pos = torch.topk(fs, k=k_out, dim=-1)
        return ts, torch.gather(pi, dim=1, index=pos)

    sr, ir = _half_retrieve(slice(0, H), kr)
    sf, idx_f = _half_retrieve(slice(H, 2 * H), kf)
    idx_both = torch.cat([ir, idx_f + H], dim=1)
    sims = torch.cat([sr, sf], dim=1)
    K = idx_both.shape[1]

    nb_z = qbank_z[idx_both]
    nb_a = qbank_a[idx_both]
    nb_g = qbank_g[idx_both]
    nb_dg = qbank_dg[idx_both]

    delta_z = nb_z - sims.unsqueeze(-1) * query_z.unsqueeze(1)
    s_max = sims.max(dim=-1, keepdim=True).values
    w_sim = F.softmax(cfg.kappa_sim * (sims - s_max), dim=-1)

    mu_opt = torch.sum(w_sim * nb_g, dim=-1, keepdim=True)
    sig_opt = torch.sqrt(torch.sum(w_sim * (nb_g - mu_opt).pow(2), dim=-1, keepdim=True) + 1e-6) + 1e-4
    tilde_opt = torch.clamp((nb_g - mu_opt) / sig_opt, -3.0, 3.0)
    w = F.softmax(cfg.kappa_sim * (sims - s_max) + cfg.beta_opt * tilde_opt, dim=-1)

    mu_loc = torch.sum(w_sim * nb_dg, dim=-1, keepdim=True)
    var_loc = torch.sum(w_sim * (nb_dg - mu_loc).pow(2), dim=-1, keepdim=True)
    sig_loc = torch.sqrt(var_loc + 1e-6) + 0.05 * resid_std + 1e-4

    d_bar = torch.bmm(w.unsqueeze(1), delta_z).squeeze(1)
    tilde_z = delta_z - d_bar.unsqueeze(1)
    dg_bar = torch.sum(w * nb_dg, dim=-1, keepdim=True)
    delta_y_std = torch.clamp((nb_dg - dg_bar) / sig_loc, -4.0, 4.0)

    sqrt_w = torch.sqrt(w + 1e-8)
    hat_z = sqrt_w.unsqueeze(-1) * tilde_z
    hat_y = (sqrt_w * delta_y_std).unsqueeze(-1)

    act_dim = nb_a.shape[-1]
    gamma_a = float(cfg.act_ridge_nu) * math.sqrt(d_f / float(max(act_dim, 1)))
    a_bar = torch.bmm(w.unsqueeze(1), nb_a).squeeze(1)
    tilde_a = (nb_a - a_bar.unsqueeze(1)) * gamma_a
    hat_a = sqrt_w.unsqueeze(-1) * tilde_a

    gram = torch.bmm(hat_z, hat_z.transpose(1, 2)) + torch.bmm(hat_a, hat_a.transpose(1, 2))
    tr_gram = gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    lam = cfg.ridge_lambda0 + cfg.ridge_lambda_rel * tr_gram
    eye_k = torch.eye(K, dtype=gram.dtype, device=gram.device).unsqueeze(0)
    reg_gram = gram + lam * eye_k

    if reg_gram.is_cuda:
        alpha_ridge = batched_spd_cg_solve(reg_gram, hat_y, iters=4)
    else:
        alpha_ridge = torch.linalg.solve(reg_gram, hat_y)

    g_std_ridge = torch.bmm(hat_z.transpose(1, 2), alpha_ridge).squeeze(-1)
    rad_proj = (torch.sum(g_std_ridge * query_z, dim=-1, keepdim=True) * d_inv) * query_z
    g_std_tan = g_std_ridge - rad_proj
    g_norm = torch.linalg.vector_norm(g_std_tan, dim=-1, keepdim=True) + 1e-8
    max_n = float(cfg.max_std_slope_norm)
    g_std_tan = g_std_tan * (max_n * torch.tanh(g_norm / max_n) / g_norm)

    top4_cos = torch.topk(sims, k=min(4, K), dim=-1).values.mean(dim=-1, keepdim=True)
    alpha_supp = torch.clamp(
        (top4_cos - cfg.supp_cos_low) / max(cfg.supp_cos_high - cfg.supp_cos_low, 1e-4),
        0.0,
        1.0,
    )

    dg_z = alpha_supp * sig_loc * g_std_tan
    dv_0 = (alpha_supp * (dg_bar - torch.sum(dg_z * d_bar, dim=-1, keepdim=True))).squeeze(-1)
    g_a_std = torch.bmm(hat_a.transpose(1, 2), alpha_ridge).squeeze(-1)
    dg_a = alpha_supp * sig_loc * (gamma_a * g_a_std)

    return {
        "dv_0": dv_0,
        "dg_z": dg_z,
        "dg_a": dg_a,
        "alpha_supp": alpha_supp.squeeze(-1),
        "top4_cos": top4_cos.squeeze(-1),
    }


def eval_steerable_trajectory_objective(
    u_seq: torch.Tensor,
    x_0: torch.Tensor,
    z_0: torch.Tensor,
    a_ref_seq: torch.Tensor,
    a_ref_0_c: torch.Tensor,
    dv_0: torch.Tensor,
    dg_z: torch.Tensor,
    dg_a: torch.Tensor,
    d2o_ens: torch.Tensor,
    world: ActionSteerableShiftRegisterJEPA,
    critic: VernierMultiHorizonPotential,
    qv_dist: ScaledExactSymExpCategorical,
    adv_dist: ScaledExactSymExpCategorical,
    s_a_val: torch.Tensor,
    unc_thresh: torch.Tensor,
    lam_weights: torch.Tensor,
    cfg: STEERJEPAConfig,
) -> torch.Tensor:
    """
    Pure tensor-op `H = 3`-step Action-Steerable Shift-Register & Latent Innovation-JEPA objective
    (100% compatible with BOTH CUDAGraph capture on GPU and `torch.jit.trace` C++ compilation on CPU!).
    """
    B_s = int(u_seq.shape[0])
    H_p = int(cfg.plan_horizon)
    act_dim = int(world.act_dim)
    M = world.ens
    s_actor_val = torch.clamp(s_a_val, min=1.0)
    mem_cap = 1.5 * s_actor_val

    a_seq = torch.tanh(u_seq)
    x_curr = x_0.unsqueeze(0).expand(M, -1, -1)
    z_curr = z_0.unsqueeze(0).expand(M, -1, -1)

    x_states = [x_curr]
    z_states = [z_curr]
    r_steps = []
    c_steps = []
    unc_steps = []

    for h in range(H_p):
        a_h = a_seq[:, h].unsqueeze(0).expand(M, -1, -1)
        x_next, z_next, pred_do, r_log, c_log = world.step_steered(x_curr, z_curr, a_h, d2o_ens)
        r_steps.append(world.rew_dist.decode(r_log))
        c_steps.append(torch.sigmoid(c_log))
        unc_steps.append(pred_do.var(dim=0, unbiased=False).mean(dim=-1))
        x_states.append(x_next)
        z_states.append(z_next)
        x_curr = x_next
        z_curr = z_next

    # Single fused unbottlenecked Vernier Potential query across all H_p=3 steps!
    x_012 = torch.stack(x_states[:H_p], dim=0)
    a_012 = a_seq.permute(1, 0, 2).unsqueeze(1).expand(H_p, M, B_s, act_dim)
    q_012, adv_012 = critic.vernier_uncentered_q_and_a(
        x_012, a_012, qv_dist, adv_dist, min_weight=cfg.lcb_min_weight
    )
    a_ref_12 = a_ref_seq[:, 1:H_p].permute(1, 0, 2).unsqueeze(1).expand(H_p - 1, M, B_s, act_dim)
    adv_ref_12 = critic.conservative_adv(
        x_012[1:].detach(), a_ref_12, adv_dist, min_weight=cfg.lcb_min_weight
    ).detach()
    adv_ref_all = torch.cat([a_ref_0_c.view(1, 1, B_s).expand(1, M, B_s), adv_ref_12], dim=0)

    u_012 = q_012 + cfg.vernier_weight * s_a_val * (adv_012 - adv_ref_all)
    v_3 = critic.decode_v(x_states[H_p], qv_dist)

    dv_0_v = dv_0.view(1, B_s)
    dg_z_v = dg_z.unsqueeze(0)
    z0_ref = z_0.unsqueeze(0)

    a0_mem = cfg.mem_act_blend * torch.sum(dg_a * (a_seq[:, 0] - a_ref_seq[:, 0]), dim=-1)
    u_0 = u_012[0] + torch.clamp(a0_mem, -mem_cap, mem_cap).unsqueeze(0)

    mem_1 = dv_0_v + torch.sum(dg_z_v * (z_states[1] - z0_ref), dim=-1)
    u_1 = u_012[1] + cfg.mem_val_blend * mem_cap * torch.tanh(mem_1 / (mem_cap + 1e-6))

    mem_2 = dv_0_v + torch.sum(dg_z_v * (z_states[2] - z0_ref), dim=-1)
    u_2 = u_012[2] + cfg.mem_val_blend * mem_cap * torch.tanh(mem_2 / (mem_cap + 1e-6))

    mem_3 = dv_0_v + torch.sum(dg_z_v * (z_states[3] - z0_ref), dim=-1)
    v_3_tot = v_3 + cfg.mem_val_blend * mem_cap * torch.tanh(mem_3 / (mem_cap + 1e-6))
    u_steps = [u_0, u_1, u_2]

    g_horizons = [u_steps[0]]
    cum_d = torch.ones((M, B_s), dtype=x_0.dtype, device=x_0.device)
    cum_r = torch.zeros((M, B_s), dtype=x_0.dtype, device=x_0.device)
    for h in range(H_p):
        boot_v = u_steps[h + 1] if (h + 1) < H_p else v_3_tot
        c_eff = torch.where(boot_v.detach() >= 0.0, c_steps[h], c_steps[h].detach())
        cum_r = cum_r + cum_d * r_steps[h]
        cum_d = cum_d * (cfg.gamma * c_eff)
        g_horizons.append(cum_r + cum_d * boot_v)

    g_lam = torch.sum(lam_weights[:, None, None] * torch.stack(g_horizons, dim=0), dim=0).mean(dim=0)
    excess_unc = (F.relu(unc_steps[0] - unc_thresh) + F.relu(unc_steps[1] - unc_thresh) + F.relu(unc_steps[2] - unc_thresh)) / 3.0
    slew_pen = (a_seq[:, 1:] - a_seq[:, :-1]).pow(2).mean(dim=(1, 2))
    return g_lam - s_a_val * (cfg.beta_unc * excess_unc + cfg.slew_base_penalty * slew_pen)


def steer_trajectory_k2(
    x_0: torch.Tensor,
    z_0: torch.Tensor,
    d2o_ens: torch.Tensor,
    world: ActionSteerableShiftRegisterJEPA,
    critic: VernierMultiHorizonPotential,
    qv_dist: ScaledExactSymExpCategorical,
    adv_dist: ScaledExactSymExpCategorical,
    u_init: torch.Tensor,
    mem_fit: Dict[str, torch.Tensor],
    s_a: torch.Tensor,
    unc_ema: torch.Tensor,
    lam_weights: torch.Tensor,
    cfg: STEERJEPAConfig,
    eta_step: float,
    trust_rad: float,
    prox_coef: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Active `H = 3, K = 2` Analytical Vector Gradient Ascent with Monotonic Trust-Region Gate."""
    B_s = u_init.shape[0]
    u_anchor = u_init.detach()
    a_ref_seq = torch.tanh(u_anchor)
    s_a_val = s_a.detach()
    s_actor_val = torch.clamp(s_a_val, min=1.0)
    unc_thresh = cfg.unc_free_mult * torch.clamp(unc_ema.detach(), min=1e-6)
    rms_floor = 0.08 * s_actor_val + 1e-6

    with torch.no_grad():
        a_ref_0_c = critic.conservative_adv(
            x_0.detach(), a_ref_seq[:, 0], adv_dist, min_weight=cfg.lcb_min_weight
        )

    dv_0 = mem_fit["dv_0"].detach()
    dg_z = mem_fit["dg_z"].detach()
    dg_a = mem_fit["dg_a"].detach()

    # Pass 1: Baseline `j_0` + first analytical vector gradient `grad_0`
    with torch.enable_grad():
        u_0_req = u_anchor.clone().requires_grad_(True)
        j_0 = eval_steerable_trajectory_objective(
            u_0_req, x_0.detach(), z_0.detach(), a_ref_seq, a_ref_0_c, dv_0, dg_z, dg_a, d2o_ens,
            world, critic, qv_dist, adv_dist, s_a_val, unc_thresh, lam_weights, cfg,
        )
        grad_0 = torch.autograd.grad(j_0.sum(), u_0_req, create_graph=False)[0].detach()

    with torch.no_grad():
        j_0_det = j_0.detach()
        g0_rms = torch.sqrt(grad_0.pow(2).mean(dim=(1, 2), keepdim=True) + rms_floor.pow(2))
        du_1 = torch.clamp(eta_step * (grad_0 / g0_rms), -trust_rad, trust_rad)
        u_1 = torch.clamp(u_anchor + du_1, -cfg.mean_tanh_limit, cfg.mean_tanh_limit)

    # Pass 2: Step-1 objective `j_1` + second analytical vector gradient `grad_1`
    with torch.enable_grad():
        u_1_req = u_1.detach().requires_grad_(True)
        j_1_raw = eval_steerable_trajectory_objective(
            u_1_req, x_0.detach(), z_0.detach(), a_ref_seq, a_ref_0_c, dv_0, dg_z, dg_a, d2o_ens,
            world, critic, qv_dist, adv_dist, s_a_val, unc_thresh, lam_weights, cfg,
        )
        prox_1 = (0.5 * prox_coef * s_actor_val) * (u_1_req - u_anchor).pow(2).mean(dim=(1, 2))
        j_1_tot = j_1_raw - prox_1
        grad_1 = torch.autograd.grad(j_1_tot.sum(), u_1_req, create_graph=False)[0].detach()

    with torch.no_grad():
        j_1_det = j_1_tot.detach()
        g1_rms = torch.sqrt(grad_1.pow(2).mean(dim=(1, 2), keepdim=True) + rms_floor.pow(2))
        du_2 = torch.clamp(
            (u_1.detach() - u_anchor) + 0.75 * eta_step * (grad_1 / g1_rms), -trust_rad, trust_rad
        )
        u_2 = torch.clamp(u_anchor + du_2, -cfg.mean_tanh_limit, cfg.mean_tanh_limit)
        j_2_raw = eval_steerable_trajectory_objective(
            u_2, x_0.detach(), z_0.detach(), a_ref_seq, a_ref_0_c, dv_0, dg_z, dg_a, d2o_ens,
            world, critic, qv_dist, adv_dist, s_a_val, unc_thresh, lam_weights, cfg,
        )
        j_2_det = j_2_raw - (0.5 * prox_coef * s_actor_val) * (u_2 - u_anchor).pow(2).mean(dim=(1, 2))

        margin = cfg.steer_improve_margin * s_a_val
        best_u = u_anchor
        best_j = j_0_det + margin
        take_1 = j_1_det > best_j
        best_u = torch.where(take_1.view(B_s, 1, 1), u_1.detach(), best_u)
        best_j = torch.where(take_1, j_1_det, best_j)
        take_2 = j_2_det > best_j
        best_u = torch.where(take_2.view(B_s, 1, 1), u_2.detach(), best_u)
        final_j = torch.where(take_2, j_2_det, torch.where(take_1, j_1_det, j_0_det))
        gain = F.relu(final_j - j_0_det)

    return best_u, gain


class _CPUTracedStateAndPrior(nn.Module):
    def __init__(
        self,
        sysid: CausalSysIDEncoder,
        jepa: FrontierLatentJEPAEncoder,
        actor: LocallyLinearSequenceActor,
        critic: VernierMultiHorizonPotential,
        adv_dist: ScaledExactSymExpCategorical,
        rho_ctx: torch.Tensor,
        has_static_ctx: bool,
        lcb_min_weight: float,
    ):
        super().__init__()
        self.sysid = sysid
        self.jepa = jepa
        self.actor = actor
        self.critic = critic
        self.adv_dist = adv_dist
        self.register_buffer("rho_ctx", rho_ctx)
        self.has_static_ctx = bool(has_static_ctx)
        self.lcb_min_weight = float(lcb_min_weight)

    def forward(
        self, norm_o_cur: torch.Tensor, norm_delta_7: torch.Tensor, hist_act_7: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_sys = self.sysid.forward_single(norm_delta_7, hist_act_7)
        x_0 = torch.cat(
            [norm_o_cur, norm_delta_7[:, -1], hist_act_7[:, -1], hist_act_7[:, -2], z_sys], dim=-1
        )
        z_0 = self.jepa(x_0, rho_ctx=self.rho_ctx, has_static_ctx=self.has_static_ctx)
        u_prior, _ = self.actor.forward_sequence(x_0)
        a_ref_0_c = self.critic.conservative_adv(
            x_0, torch.tanh(u_prior[:, 0, :]), self.adv_dist, min_weight=self.lcb_min_weight
        )
        return x_0, z_0, u_prior, a_ref_0_c


class _CPUTracedTrajectoryObj(nn.Module):
    def __init__(
        self,
        world: ActionSteerableShiftRegisterJEPA,
        critic: VernierMultiHorizonPotential,
        qv_dist: ScaledExactSymExpCategorical,
        adv_dist: ScaledExactSymExpCategorical,
        d2o_ens: torch.Tensor,
        s_a_val: torch.Tensor,
        unc_thresh: torch.Tensor,
        lam_weights: torch.Tensor,
        cfg: STEERJEPAConfig,
    ):
        super().__init__()
        self.world = world
        self.critic = critic
        self.qv_dist = qv_dist
        self.adv_dist = adv_dist
        self.register_buffer("d2o_ens", d2o_ens)
        self.register_buffer("s_a_val", s_a_val)
        self.register_buffer("unc_thresh", unc_thresh)
        self.register_buffer("lam_weights", lam_weights)
        self.cfg = cfg

    def forward(
        self,
        u_seq: torch.Tensor,
        x_0: torch.Tensor,
        z_0: torch.Tensor,
        a_ref_seq: torch.Tensor,
        a_ref_0_c: torch.Tensor,
        dv_0: torch.Tensor,
        dg_z: torch.Tensor,
        dg_a: torch.Tensor,
    ) -> torch.Tensor:
        return eval_steerable_trajectory_objective(
            u_seq, x_0, z_0, a_ref_seq, a_ref_0_c, dv_0, dg_z, dg_a, self.d2o_ens,
            self.world, self.critic, self.qv_dist, self.adv_dist,
            self.s_a_val, self.unc_thresh, self.lam_weights, self.cfg,
        )


def build_steer_jepa_cpu_eval_actor(
    sysid_targ: CausalSysIDEncoder,
    jepa_targ: FrontierLatentJEPAEncoder,
    world: ActionSteerableShiftRegisterJEPA,
    critic_targ: VernierMultiHorizonPotential,
    actor_ema: LocallyLinearSequenceActor,
    qv_dist: ScaledExactSymExpCategorical,
    adv_dist: ScaledExactSymExpCategorical,
    store: TrajectoryAndFrontierMemoryStore,
    obs_rms: RunningMeanStd,
    delta_rms: ZeroCenteredRMS,
    s_a_ema: torch.Tensor,
    unc_ema: torch.Tensor,
    cfg: STEERJEPAConfig,
    enable_deliberation: bool = True,
) -> EvalActor:
    """
    Zero-GPU-Contention TorchScript-Compiled (`libtorch` C++) CPU EvalActor executing Every-Step
    `H = 3, K = 2` Analytical Future-Trajectory Steering + Episodic Frontier Memory Local Ridge!
    Runs 16,000 steps in ~5s on CPU without touching GPU streams so parallel GPU workers run at 100% speed!
    """
    cpu_dev = torch.device("cpu")
    sys_cpu = copy.deepcopy(sysid_targ).to(cpu_dev).eval()
    jepa_cpu = copy.deepcopy(jepa_targ).to(cpu_dev).eval()
    w_cpu = copy.deepcopy(world).to(cpu_dev).eval()
    cr_cpu = copy.deepcopy(critic_targ).to(cpu_dev).eval()
    act_cpu = copy.deepcopy(actor_ema).to(cpu_dev).eval()
    qv_cpu = copy.deepcopy(qv_dist).to(cpu_dev).eval()
    adv_cpu = copy.deepcopy(adv_dist).to(cpu_dev).eval()

    for mod in (sys_cpu, jepa_cpu, w_cpu, cr_cpu, act_cpu, qv_cpu, adv_cpu):
        for p in mod.parameters():
            p.requires_grad_(False)

    obs_dim = store.obs_dim
    act_dim = store.act_dim
    W = cfg.history_len
    H_p = cfg.plan_horizon

    obs_mean_np = obs_rms.mean.astype(np.float32).copy()
    obs_inv_std_np = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
    delta_inv_std_np = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).copy()
    d2o_cpu = store.delta_to_obs_scale.detach().to(cpu_dev).view(1, 1, obs_dim)
    rho_ctx_cpu = store.rho_ctx.detach().to(cpu_dev)
    has_ctx_flag = bool(store.has_static_ctx)

    s_a_cpu = s_a_ema.detach().to(cpu_dev)
    s_actor_cpu = torch.clamp(s_a_cpu, min=1.0)
    unc_thresh_cpu = cfg.unc_free_mult * torch.clamp(unc_ema.detach().to(cpu_dev), min=1e-6)
    rms_floor_sq = float((0.08 * s_actor_cpu.item() + 1e-6) ** 2)

    lam_p = float(cfg.plan_lambda)
    lam_w_cpu = torch.tensor(
        [(1.0 - lam_p) * (lam_p ** h) for h in range(H_p)] + [lam_p ** H_p],
        dtype=torch.float32,
        device=cpu_dev,
    )
    lam_w_cpu = lam_w_cpu / lam_w_cpu.sum()

    prior_mod = _CPUTracedStateAndPrior(
        sys_cpu, jepa_cpu, act_cpu, cr_cpu, adv_cpu, rho_ctx_cpu, has_ctx_flag, cfg.lcb_min_weight
    ).eval()
    with torch.no_grad():
        ex_no = torch.zeros((1, obs_dim), dtype=torch.float32)
        ex_nd = torch.zeros((1, W - 1, obs_dim), dtype=torch.float32)
        ex_ha = torch.zeros((1, W - 1, act_dim), dtype=torch.float32)
        traced_prior = torch.jit.trace(prior_mod, (ex_no, ex_nd, ex_ha), check_trace=False)

    has_mem = bool(enable_deliberation and store.qbank_ready and store.mem_size >= 64)
    if has_mem:
        H_qb = store.qbank_half
        step_qb = max(1, H_qb // 512)
        rec_idx = torch.arange(0, H_qb, step_qb, device=store.device)
        fr_idx = torch.arange(H_qb, 2 * H_qb, step_qb, device=store.device)
        sel_qb = torch.cat([rec_idx, fr_idx], dim=0)
        qb_z_cpu = store.qbank_z[sel_qb].detach().to(cpu_dev)
        qb_a_cpu = store.qbank_a[sel_qb].detach().to(cpu_dev)
        qb_g_cpu = store.qbank_g[sel_qb].detach().to(cpu_dev)
        qb_dg_cpu = store.qbank_dg[sel_qb].detach().to(cpu_dev)
        qb_rstd_cpu = store.qbank_resid_std.detach().to(cpu_dev)
    else:
        qb_z_cpu = qb_a_cpu = qb_g_cpu = qb_dg_cpu = qb_rstd_cpu = torch.empty((0,), device=cpu_dev)

    traced_obj = None
    if enable_deliberation and cfg.eta_steer_eval > 0.0:
        obj_mod = _CPUTracedTrajectoryObj(
            w_cpu, cr_cpu, qv_cpu, adv_cpu, d2o_cpu, s_a_cpu, unc_thresh_cpu, lam_w_cpu, cfg
        ).eval()
        with torch.no_grad():
            ex_x0, ex_z0, ex_up, ex_ar0 = traced_prior(ex_no, ex_nd, ex_ha)
            ex_aref = torch.tanh(ex_up)
            ex_dv0 = torch.zeros((1,), dtype=torch.float32)
            ex_dgz = torch.zeros((1, cfg.latent_dim), dtype=torch.float32)
            ex_dga = torch.zeros((1, act_dim), dtype=torch.float32)
        with torch.enable_grad():
            ex_up_req = ex_up.detach().clone().requires_grad_(True)
            traced_obj = torch.jit.trace(
                obj_mod,
                (ex_up_req, ex_x0, ex_z0, ex_aref, ex_ar0, ex_dv0, ex_dgz, ex_dga),
                check_trace=False,
            )

    o_clip = float(cfg.obs_clip)
    d_clip = float(cfg.delta_clip)
    eta_ev = float(cfg.eta_steer_eval)
    rad_ev = float(cfg.trust_rad_eval)
    prox_factor = float(0.5 * cfg.prox_steer_eval * s_actor_cpu.item())
    margin_ev = float(cfg.steer_improve_margin * s_a_cpu.item())
    u_lim = float(cfg.mean_tanh_limit)
    zero_dv0 = torch.zeros((1,), dtype=torch.float32)
    zero_dgz = torch.zeros((1, cfg.latent_dim), dtype=torch.float32)
    zero_dga = torch.zeros((1, act_dim), dtype=torch.float32)

    def _policy_fn(hist_obs_np: np.ndarray, hist_act_np: np.ndarray) -> np.ndarray:
        norm_o_cur = np.clip((hist_obs_np[-1:] - obs_mean_np) * obs_inv_std_np, -o_clip, o_clip)
        norm_delta = np.clip((hist_obs_np[1:] - hist_obs_np[:-1]) * delta_inv_std_np, -d_clip, d_clip)
        with torch.no_grad():
            x_0, z_0, u_prior, a_ref_0_c = traced_prior(
                torch.from_numpy(norm_o_cur),
                torch.from_numpy(norm_delta).unsqueeze(0),
                torch.from_numpy(np.ascontiguousarray(hist_act_np, dtype=np.float32)).unsqueeze(0),
            )
            if traced_obj is None:
                a_out = torch.tanh(u_prior[0, 0]).numpy()
                return np.clip(a_out, -1.0, 1.0).astype(np.float32, copy=False)

            if has_mem:
                mfit = fit_frontier_memory_residual(
                    z_0, qb_z_cpu, qb_a_cpu, qb_g_cpu, qb_dg_cpu, qb_rstd_cpu, cfg
                )
                dv_0, dg_z, dg_a = mfit["dv_0"], mfit["dg_z"], mfit["dg_a"]
            else:
                dv_0, dg_z, dg_a = zero_dv0, zero_dgz, zero_dga
            a_ref_seq = torch.tanh(u_prior)

        # K=2 compiled C++ TorchScript analytical vector gradient trajectory steering
        with torch.enable_grad():
            u0_req = u_prior.detach().requires_grad_(True)
            j0 = traced_obj(u0_req, x_0, z_0, a_ref_seq, a_ref_0_c, dv_0, dg_z, dg_a)
            g0 = torch.autograd.grad(j0.sum(), u0_req, create_graph=False)[0]

        with torch.no_grad():
            j0_val = float(j0.item())
            g0_rms = math.sqrt(float(g0.pow(2).mean().item()) + rms_floor_sq)
            du1 = torch.clamp((eta_ev / g0_rms) * g0, -rad_ev, rad_ev)
            u1 = torch.clamp(u_prior + du1, -u_lim, u_lim)

        with torch.enable_grad():
            u1_req = u1.detach().requires_grad_(True)
            j1_raw = traced_obj(u1_req, x_0, z_0, a_ref_seq, a_ref_0_c, dv_0, dg_z, dg_a)
            j1 = j1_raw - prox_factor * (u1_req - u_prior).pow(2).mean()
            g1 = torch.autograd.grad(j1.sum(), u1_req, create_graph=False)[0]

        with torch.no_grad():
            j1_val = float(j1.item())
            g1_rms = math.sqrt(float(g1.pow(2).mean().item()) + rms_floor_sq)
            du2 = torch.clamp((u1 - u_prior) + (0.75 * eta_ev / g1_rms) * g1, -rad_ev, rad_ev)
            u2 = torch.clamp(u_prior + du2, -u_lim, u_lim)
            j2_val = float(
                traced_obj(u2, x_0, z_0, a_ref_seq, a_ref_0_c, dv_0, dg_z, dg_a).item()
            ) - prox_factor * float((u2 - u_prior).pow(2).mean().item())

            best_u = u_prior
            best_j = j0_val + margin_ev
            if j1_val > best_j:
                best_u = u1
                best_j = j1_val
            if j2_val > best_j:
                best_u = u2
            a_out = torch.tanh(best_u[0, 0]).numpy()

        return np.clip(a_out, -1.0, 1.0).astype(np.float32, copy=False)

    return CausalHistoryEvalAdapter(
        obs_dim=obs_dim,
        act_dim=act_dim,
        history_len=W,
        policy_fn=_policy_fn,
        chunk_exec_steps=1,
    )


class _PersistentCUDAGraphEvalActor(EvalActor):
    """
    Persistent Ring-Buffer CUDAGraph GPU EvalActor:
    Zero deepcopy, zero graph re-capture, single obs vector H2D transfer per step!
    Executes full `H = 3, K = 2` analytical trajectory steering + Frontier Memory ridge on even steps
    and closed-loop `actor_ema(x_{t+1})` + monotonically verified step-1 planned lookahead on odd steps!
    """

    def __init__(
        self,
        ev_obs_in: torch.Tensor,
        ev_reset_flag: torch.Tensor,
        ev_a_out: torch.Tensor,
        steer_graph: Optional[torch.cuda.CUDAGraph],
        fast_graph: Optional[torch.cuda.CUDAGraph],
        steer_fn: Any,
        fast_fn: Any,
        enable_deliberation: bool,
    ):
        self.ev_obs_in = ev_obs_in
        self.ev_reset_flag = ev_reset_flag
        self.ev_a_out = ev_a_out
        self.steer_graph = steer_graph
        self.fast_graph = fast_graph
        self.steer_fn = steer_fn
        self.fast_fn = fast_fn
        self.enable_deliberation = bool(enable_deliberation)
        self.step_idx = 0

    def reset_episode(self) -> None:
        self.step_idx = 0
        self.ev_reset_flag.fill_(1.0)

    def act(self, obs: np.ndarray) -> np.ndarray:
        self.ev_obs_in.copy_(torch.as_tensor(obs, dtype=torch.float32))
        use_full_steer = self.enable_deliberation and (self.step_idx % 2 == 0)
        if use_full_steer:
            if self.steer_graph is not None:
                self.steer_graph.replay()
            else:
                self.steer_fn()
        else:
            if self.fast_graph is not None:
                self.fast_graph.replay()
            else:
                self.fast_fn()
        self.step_idx += 1
        a = self.ev_a_out.cpu().numpy()
        return np.clip(a, -1.0, 1.0).astype(np.float32, copy=False)


def train_steer_jepa(
    task_id: str,
    seed: int = 0,
    cfg: STEERJEPAConfig = STEERJEPAConfig(),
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
    assert budget_steps % N_envs == 0

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    use_graph = bool(cfg.use_cuda_graph and dev.type == "cuda")
    use_foreach = dev.type == "cuda"

    base_seed = int(seed) * 10_000 + 1
    envs = [make_env(task_id, seed=base_seed + i * 997) for i in range(N_envs)]
    obs_dim = int(envs[0].observation_space.shape[0])
    act_dim = int(envs[0].action_space.shape[0])
    x_dim = 2 * obs_dim + 2 * act_dim + int(cfg.sys_dim)
    target_entropy = float(cfg.target_entropy_per_dim) * float(act_dim)

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    delta_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.delta_clip)

    qv_dist = ScaledExactSymExpCategorical(
        num_bins=cfg.qv_bins,
        symlog_max=cfg.global_symlog_max,
        atom_scale=cfg.global_atom_scale,
        smooth_eps=cfg.target_smooth_eps,
    ).to(dev)
    adv_dist = ScaledExactSymExpCategorical(
        num_bins=cfg.adv_bins,
        symlog_max=cfg.adv_symlog_max,
        atom_scale=1.0,
        smooth_eps=cfg.target_smooth_eps,
    ).to(dev)

    sysid_enc = CausalSysIDEncoder(
        obs_dim=obs_dim, act_dim=act_dim, hidden_dim=cfg.sys_hidden, out_dim=cfg.sys_dim
    ).to(dev)
    jepa_enc = FrontierLatentJEPAEncoder(
        x_dim=x_dim,
        obs_dim=obs_dim,
        hidden_dim=cfg.hidden_dim,
        latent_dim=cfg.latent_dim,
        num_blocks=cfg.num_blocks,
        ctx_subspace_dim=cfg.ctx_subspace_dim,
    ).to(dev)

    sysid_targ = copy.deepcopy(sysid_enc).to(dev)
    jepa_targ = copy.deepcopy(jepa_enc).to(dev)
    for p in list(sysid_targ.parameters()) + list(jepa_targ.parameters()):
        p.requires_grad_(False)

    world = ActionSteerableShiftRegisterJEPA(
        x_dim=x_dim, obs_dim=obs_dim, act_dim=act_dim, latent_dim=cfg.latent_dim, cfg=cfg
    ).to(dev)

    critic = VernierMultiHorizonPotential(
        x_dim=x_dim,
        act_dim=act_dim,
        hidden_dim=cfg.critic_hidden_dim,
        num_blocks=cfg.num_blocks,
        qv_bins=cfg.qv_bins,
        adv_bins=cfg.adv_bins,
    ).to(dev)
    critic_targ = copy.deepcopy(critic).to(dev)
    for p in critic_targ.parameters():
        p.requires_grad_(False)

    actor = LocallyLinearSequenceActor(
        x_dim=x_dim,
        act_dim=act_dim,
        plan_horizon=cfg.plan_horizon,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
        log_std_min=cfg.log_std_min,
        log_std_max=cfg.log_std_max,
        mean_tanh_limit=cfg.mean_tanh_limit,
    ).to(dev)
    actor_ema = copy.deepcopy(actor).to(dev)
    for p in actor_ema.parameters():
        p.requires_grad_(False)

    log_alpha = nn.Parameter(torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=dev))

    cap_per_env = (budget_steps // N_envs) + 1024
    store = TrajectoryAndFrontierMemoryStore(
        num_envs=N_envs,
        cap_per_env=cap_per_env,
        obs_dim=obs_dim,
        act_dim=act_dim,
        latent_dim=cfg.latent_dim,
        cfg=cfg,
        device=dev,
    )

    enc_params = [p for p in (list(sysid_enc.parameters()) + list(jepa_enc.parameters())) if p.requires_grad]
    wm_params = list(world.parameters())
    critic_params = critic.v_parameters() + critic.q_adv_parameters()
    actor_params = list(actor.parameters())
    all_world_enc_params = enc_params + wm_params
    frozen_for_rollout = wm_params + critic_params

    world_opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": cfg.lr * cfg.encoder_lr_scale, "weight_decay": cfg.weight_decay},
            {"params": wm_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
        ],
        capturable=use_graph,
        foreach=use_foreach,
    )
    critic_opt = torch.optim.AdamW(
        critic_params, lr=cfg.lr, weight_decay=cfg.weight_decay, capturable=use_graph, foreach=use_foreach
    )
    actor_opt = torch.optim.AdamW(
        actor_params, lr=cfg.lr, weight_decay=1e-5, capturable=use_graph, foreach=use_foreach
    )
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.lr, capturable=use_graph, foreach=use_foreach)

    sys_p_t = tuple(sysid_enc.parameters())
    sys_tp_t = tuple(sysid_targ.parameters())
    jepa_p_t = tuple(jepa_enc.parameters())
    jepa_tp_t = tuple(jepa_targ.parameters())
    cr_p_t = tuple(critic.parameters())
    cr_tp_t = tuple(critic_targ.parameters())
    act_p_t = tuple(actor.parameters())
    act_ema_p_t = tuple(actor_ema.parameters())

    B = int(cfg.batch_size)
    K_fast = int(cfg.fast_pool_slices)
    H_wm = max(3, int(cfg.wm_horizon))
    H_p = int(cfg.plan_horizon)
    M = int(cfg.ensemble_size)
    w_det = float(cfg.det_centerline_weight)
    lam_p = float(cfg.plan_lambda)
    lam_weights = torch.tensor(
        [(1.0 - lam_p) * (lam_p ** h) for h in range(H_p)] + [lam_p ** H_p],
        dtype=torch.float32,
        device=dev,
    )
    lam_weights = lam_weights / lam_weights.sum()
    idx85 = min(B - 1, int(0.85 * (B - 1)))

    s_a_ema = torch.tensor(0.50, dtype=torch.float32, device=dev)
    unc_ema = torch.tensor(0.02, dtype=torch.float32, device=dev)
    scale_ema_decay = torch.tensor(0.0, dtype=torch.float32, device=dev)
    out5_mean = torch.tensor(0.0, dtype=torch.float32, device=dev)
    out5_std = torch.tensor(1.0, dtype=torch.float32, device=dev)
    out50_mean = torch.tensor(0.0, dtype=torch.float32, device=dev)
    out50_std = torch.tensor(1.0, dtype=torch.float32, device=dev)
    diag_gpu = torch.zeros((18,), dtype=torch.float32, device=dev)

    def _compute_multih_soft_retrace_targets(
        x_0_det: torch.Tensor,
        x_1_det: torch.Tensor,
        x_5_det: torch.Tensor,
        x_50_det: torch.Tensor,
        r_1: torch.Tensor,
        disc_1: torch.Tensor,
        r_5: torch.Tensor,
        disc_5: torch.Tensor,
        edisc_5: torch.Tensor,
        alive_5: torch.Tensor,
        dev_5: torch.Tensor,
        r_50: torch.Tensor,
        disc_50: torch.Tensor,
        edisc_50: torch.Tensor,
        alive_50: torch.Tensor,
        dev_50: torch.Tensor,
        age_steps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Horizon-Consistent `{1, 5, 50}`-Step Soft-Bellman Retrace Coarse Potential + Clean 1-Step Vernier Fine Advantage:
        Uses zero-MC-variance batch-mean intermediate entropy `edisc_n * alpha * h_bar` + exact terminal soft backup!
        """
        a_pi_0, lp_pi_0, _ = actor.sample_step0(x_0_det)
        h_bar = -lp_pi_0.detach().mean()

        x_boot_all = torch.cat([x_1_det, x_5_det, x_50_det], dim=0)
        a_boot_all, lp_boot_all, _ = actor.sample_step0(x_boot_all)
        q_boot_all = critic_targ.conservative_q(x_boot_all, a_boot_all, qv_dist, min_weight=1.0)
        q_next_1, q_next_5, q_next_50 = torch.chunk(q_boot_all, 3, dim=0)
        lp_1, lp_5, lp_50 = torch.chunk(lp_boot_all, 3, dim=0)
        alpha_now = log_alpha.exp()

        y_1 = r_1 + disc_1 * (q_next_1 - alpha_now * lp_1)
        y_5 = r_5 + edisc_5 * (alpha_now * h_bar) + disc_5 * (q_next_5 - alpha_now * lp_5)
        y_50 = r_50 + edisc_50 * (alpha_now * h_bar) + disc_50 * (q_next_50 - alpha_now * lp_50)

        age_term = age_steps / cfg.recency_tau_steps
        c_ret_5 = torch.exp(-cfg.retrace_kappa * dev_5 - age_term)
        c_ret_50 = torch.exp(-cfg.retrace_kappa * dev_50 - age_term)

        g_5 = torch.where(
            y_5 >= y_1,
            torch.clamp(c_ret_5, min=cfg.optimistic_gate_floor),
            torch.maximum(c_ret_5, cfg.alive_anchor_floor * alive_5),
        )
        g_50 = torch.where(
            y_50 >= y_1,
            torch.clamp(c_ret_50, min=cfg.optimistic_gate_floor),
            torch.maximum(c_ret_50, cfg.alive_anchor_floor * alive_50),
        )

        tw_1 = torch.full_like(age_term, cfg.w_short)
        tw_5 = cfg.w_med * g_5
        tw_50 = cfg.w_long * g_50
        tw_sum = tw_1 + tw_5 + tw_50 + 1e-8
        nw_1 = (tw_1 / tw_sum).unsqueeze(-1)
        nw_5 = (tw_5 / tw_sum).unsqueeze(-1)
        nw_50 = (tw_50 / tw_sum).unsqueeze(-1)

        p_q_tgt = nw_1 * qv_dist.encode(y_1) + nw_5 * qv_dist.encode(y_5) + nw_50 * qv_dist.encode(y_50)
        y_mix = nw_1.squeeze(-1) * y_1 + nw_5.squeeze(-1) * y_5 + nw_50.squeeze(-1) * y_50

        v_0_det = critic.decode_v(x_0_det, qv_dist)
        # Clean 1-step local causal residual `(y_1 - v_0_det)` for Vernier Fine Advantage & `S_A`!
        res_1 = y_1 - v_0_det
        rms_res = torch.sqrt(res_1.pow(2).mean() + 1e-12)
        s_res, _ = torch.sort(res_1.abs())
        sa_batch = torch.clamp(torch.maximum(rms_res, 0.50 * s_res[idx85]), min=cfg.min_adv_scale)
        s_a_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * sa_batch)
        s_a_cur = torch.clamp(s_a_ema, min=cfg.min_adv_scale)

        p_adv_tgt = adv_dist.encode(res_1 / s_a_cur)
        q_pi_0_tgt = critic.conservative_q(x_0_det, a_pi_0, qv_dist, min_weight=1.0) - alpha_now * lp_pi_0
        return p_q_tgt, p_adv_tgt, q_pi_0_tgt, s_a_cur, y_mix, v_0_det

    def _direct_vernier_actor_step(
        x_slice: torch.Tensor,
        x_next_slice: torch.Tensor,
        s_a_det: torch.Tensor,
    ) -> None:
        for p in critic_params:
            p.requires_grad_(False)

        xi = torch.randn((B, act_dim), dtype=torch.float32, device=dev)
        pi_a0, det_a0, u_seq_0, lp_sum, _ = actor.sample_and_det_sequence(x_slice, xi)
        with torch.no_grad():
            u_ema_cur, _ = actor_ema.forward_sequence(x_slice)
            aref = torch.tanh(u_ema_cur[:, 0, :])

        x_pair = torch.cat([x_slice, x_slice], dim=0)
        a_pair = torch.cat([pi_a0, det_a0], dim=0)
        aref_pair = torch.cat([aref, aref], dim=0)
        u_pair = critic.vernier_value(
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
        direct_slew = (det_a0 - a_prev1).pow(2).mean(dim=-1)
        seq_anchor = (u_seq_0[:, 1:, :] - u_ema_cur[:, 1:, :].detach()).pow(2).mean()

        s_actor = torch.clamp(s_a_det, min=1.0)
        alpha_v = log_alpha.exp().detach()
        act_loss = (
            alpha_v * lp_sum
            - (u_nat / s_actor)
            + (s_a_det / s_actor) * cfg.slew_base_penalty * direct_slew
        ).mean() + 0.04 * seq_anchor

        actor_opt.zero_grad(set_to_none=False)
        act_loss.backward()
        nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=use_foreach)
        actor_opt.step()

        alpha_loss = -(log_alpha * (lp_sum.detach().mean() + target_entropy))
        alpha_opt.zero_grad(set_to_none=False)
        alpha_loss.backward()
        alpha_opt.step()
        with torch.no_grad():
            log_alpha.clamp_(math.log(cfg.min_alpha), math.log(cfg.max_alpha))
            torch._foreach_lerp_(act_ema_p_t, act_p_t, cfg.ema_tau_actor)

        for p in critic_params:
            p.requires_grad_(True)

    def run_learner_macro_block() -> None:
        # ======================================================================
        # STEP A: Outer Shift-Register & Latent Action-Steerable Innovation-JEPA
        #         + Multi-Horizon Soft Vernier + H=3 Pathwise Rollout + K=2 Distillation
        # ======================================================================
        batch = store.sample_outer_batch(B)
        seq_obs = batch["seq_obs"]
        seq_act = batch["seq_act"]
        valid_wm = batch["valid_wm"]
        fut_rew = batch["fut_rew"]
        fut_term = batch["fut_term"]

        norm_seq_o = store.norm_obs(seq_obs)
        norm_seq_d = store.norm_delta(seq_obs[:, 1:] - seq_obs[:, :-1])
        d2o_ens = store.delta_to_obs_scale.view(1, 1, obs_dim)

        z_sys_seq = sysid_enc.forward_sequence(norm_seq_d, seq_act)
        o_0 = norm_seq_o[:, W - 1]
        d_0 = norm_seq_d[:, W - 2]
        ap1_0 = seq_act[:, W - 2]
        ap2_0 = seq_act[:, W - 3]
        a_0 = seq_act[:, W - 1]

        x_0_wm = torch.cat([o_0, d_0, ap1_0, ap2_0, z_sys_seq[:, 0]], dim=-1)
        x_0_val = torch.cat([o_0, d_0, ap1_0, ap2_0, z_sys_seq[:, 0].detach()], dim=-1)
        z_0_wm = jepa_enc(x_0_wm, rho_ctx=store.rho_ctx, has_static_ctx=store.has_static_ctx)

        with torch.no_grad():
            z_sys_t_seq = sysid_targ.forward_sequence(norm_seq_d, seq_act)
            o_fut_tgt = norm_seq_o[:, W : W + H_wm]
            d_fut_tgt = norm_seq_d[:, W - 1 : W - 1 + H_wm]
            x_fut_targ = torch.cat(
                [
                    o_fut_tgt,
                    d_fut_tgt,
                    seq_act[:, W - 1 : W - 1 + H_wm],
                    seq_act[:, W - 2 : W - 2 + H_wm],
                    z_sys_t_seq[:, 1:],
                ],
                dim=-1,
            )
            z_fut_targ = jepa_targ(x_fut_targ, rho_ctx=store.rho_ctx, has_static_ctx=store.has_static_ctx)
            x_0_targ = torch.cat([o_0, d_0, ap1_0, ap2_0, z_sys_t_seq[:, 0]], dim=-1)
            z_0_targ = jepa_targ(x_0_targ, rho_ctx=store.rho_ctx, has_static_ctx=store.has_static_ctx)

            bobs_5_50 = torch.cat([batch["bobs_5"], batch["bobs_50"]], dim=0)
            bact_5_50 = torch.cat([batch["bact_5"], batch["bact_50"]], dim=0)
            x_5_50 = store.build_x_from_windows(bobs_5_50, bact_5_50, sysid_targ)
            x_5_targ, x_50_targ = torch.chunk(x_5_50, 2, dim=0)

        boot_w = torch.empty((M, B), dtype=torch.float32, device=dev).exponential_(1.0)
        boot_w = boot_w / (boot_w.mean(dim=-1, keepdim=True) + 1e-8)

        # 1a. Behavioral Action Baseline + Real-Data Inverse Dynamics Grounding
        abar_0 = world.predict_abar(x_0_wm.detach())
        abar_loss = (a_0 - abar_0).pow(2).mean()

        nt_0 = valid_wm[:, 0] * (1.0 - fut_term[:, 0])
        nt_0_sum = nt_0.sum() + 1e-6
        inv_real_pred = world.inv_head(
            x_0_wm.detach(), d_fut_tgt[:, 0], z_0_wm, z_fut_targ[:, 0], detach_weights=False
        )
        inv_loss = ((inv_real_pred - a_0).pow(2).mean(dim=-1) * nt_0).sum() / nt_0_sum

        # 1b. Multi-Step Orthogonalized Passive Drift + Action-Steering Shift-Register & Latent Innovation-JEPA
        passive_loss = torch.zeros((), dtype=torch.float32, device=dev)
        innov_loss = torch.zeros((), dtype=torch.float32, device=dev)
        jepa_loss = torch.zeros((), dtype=torch.float32, device=dev)
        kin_step_loss = torch.zeros((), dtype=torch.float32, device=dev)
        rew_loss = torch.zeros((), dtype=torch.float32, device=dev)
        cont_loss = torch.zeros((), dtype=torch.float32, device=dev)
        cos1_mean = torch.zeros((), dtype=torch.float32, device=dev)

        x_curr = x_0_wm.unsqueeze(0).expand(M, -1, -1)
        z_curr = z_0_wm.unsqueeze(0).expand(M, -1, -1)
        alive_mask = torch.ones((B,), dtype=torch.float32, device=dev)
        wm_norm = 0.0

        for k in range(H_wm):
            sw = 0.88 ** k
            wm_norm += sw
            mask_k = valid_wm[:, k] * alive_mask
            mk_sum = mask_k.sum() + 1e-6
            w_mk = boot_w * mask_k.unsqueeze(0)
            a_k = seq_act[:, (W - 1) + k]
            a_k_e = a_k.unsqueeze(0).expand(M, -1, -1)

            # Passive inertia heads trained strictly on unsteered transitions (`stop_grad` into steering!)
            f_pass_do = world.predict_passive_do(x_curr.detach())
            f_pass_dz = world.predict_passive_dz(z_curr.detach())
            z_pass_next = sphere_project(z_curr.detach() + f_pass_dz, world.sphere_radius)

            with torch.no_grad():
                abar_k = world.predict_abar(x_curr.detach())
            delta_a_k = a_k_e - abar_k

            st_k = world.forward_steering_branch(x_curr, z_curr, delta_a_k)
            pred_do_k = smooth_clamp(f_pass_do.detach() + st_k["g_do"], cfg.delta_clip)
            norm_o_curr = x_curr[..., :obs_dim]
            ap1_curr = x_curr[..., 2 * obs_dim : 2 * obs_dim + act_dim]
            zsys_curr = x_curr[..., 2 * obs_dim + 2 * act_dim :]
            pred_o_k = smooth_clamp(norm_o_curr + pred_do_k * d2o_ens + st_k["obs_corr"], cfg.obs_clip)
            hat_x_next = torch.cat([pred_o_k, pred_do_k, a_k_e, ap1_curr, zsys_curr], dim=-1)
            hat_z_next = sphere_project(z_curr + f_pass_dz.detach() + st_k["g_dz"], world.sphere_radius)

            r_tgt_p = world.rew_dist.encode(fut_rew[:, k])
            ce_r = -torch.sum(r_tgt_p.unsqueeze(0) * F.log_softmax(st_k["rew_logits"], dim=-1), dim=-1)
            rew_loss = rew_loss + sw * (ce_r * w_mk).sum() / (M * mk_sum)

            c_tgt = (1.0 - fut_term[:, k]).unsqueeze(0).expand(M, -1)
            bce_c = F.binary_cross_entropy_with_logits(st_k["cont_logits"], c_tgt, reduction="none")
            cont_loss = cont_loss + sw * (bce_c * w_mk).sum() / (M * mk_sum)

            nt_k = mask_k * (1.0 - fut_term[:, k])
            nt_sum = nt_k.sum() + 1e-6
            w_nt = boot_w * nt_k.unsqueeze(0)

            do_tgt_k = d_fut_tgt[:, k].unsqueeze(0).expand(M, -1, -1)
            o_tgt_k = o_fut_tgt[:, k].unsqueeze(0).expand(M, -1, -1)
            z_tgt_k = z_fut_targ[:, k].unsqueeze(0)

            pass_err = F.smooth_l1_loss(f_pass_do, do_tgt_k, reduction="none").mean(dim=-1) + (
                z_pass_next - z_tgt_k
            ).pow(2).mean(dim=-1)
            passive_loss = passive_loss + sw * (pass_err * w_nt).sum() / (M * nt_sum)

            # Action-induced innovation residuals (`\Delta - sg(f_{passive})`)
            do_innov_tgt = do_tgt_k - f_pass_do.detach()
            dz_innov_tgt = (z_tgt_k - z_curr.detach()) - f_pass_dz.detach()
            innov_err = (
                0.5 * F.smooth_l1_loss(st_k["g_do"], do_innov_tgt, reduction="none").mean(dim=-1)
                + 0.5 * F.smooth_l1_loss(st_k["g_do_lin"], do_innov_tgt, reduction="none").mean(dim=-1)
                + 0.5 * (st_k["g_dz"] - dz_innov_tgt).pow(2).mean(dim=-1)
                + 0.5 * (st_k["g_dz_lin"] - dz_innov_tgt).pow(2).mean(dim=-1)
            )
            innov_loss = innov_loss + sw * (innov_err * w_nt).sum() / (M * nt_sum)

            kin_err = 1.5 * F.smooth_l1_loss(pred_do_k, do_tgt_k, reduction="none").mean(dim=-1) + 1.0 * F.smooth_l1_loss(
                pred_o_k, o_tgt_k, reduction="none"
            ).mean(dim=-1)
            kin_step_loss = kin_step_loss + sw * (kin_err * w_nt).sum() / (M * nt_sum)

            jepa_sq = (hat_z_next - z_tgt_k).pow(2).mean(dim=-1)
            jepa_loss = jepa_loss + sw * (jepa_sq * w_nt).sum() / (M * nt_sum)

            if k == 0:
                cos1 = torch.sum(hat_z_next.mean(dim=0) * z_fut_targ[:, 0], dim=-1) / float(cfg.latent_dim)
                cos1_mean = (cos1.detach() * nt_k).sum() / nt_sum

            x_curr = hat_x_next
            z_curr = hat_z_next
            alive_mask = alive_mask * (1.0 - fut_term[:, k])

        passive_loss = passive_loss / wm_norm
        innov_loss = innov_loss / wm_norm
        kin_step_loss = kin_step_loss / wm_norm
        jepa_loss = jepa_loss / wm_norm
        rew_loss = rew_loss / wm_norm
        cont_loss = cont_loss / wm_norm

        # 1c. Counterfactual Steering Cycle-Consistency `L_{cf}` (frozen `inv_head` weights -> zero collusion!)
        xi_cf = (2.0 * torch.rand((M, B, act_dim), dtype=torch.float32, device=dev) - 1.0) * cfg.cf_perturb_max
        a_0_e = a_0.unsqueeze(0).expand(M, -1, -1)
        a_cf = torch.clamp(a_0_e + xi_cf, -1.0, 1.0)
        x_0_det_e = x_0_wm.detach().unsqueeze(0).expand(M, -1, -1)
        z_0_det_e = z_0_wm.detach().unsqueeze(0).expand(M, -1, -1)
        f_pdo_0 = world.predict_passive_do(x_0_det_e).detach()
        f_pdz_0 = world.predict_passive_dz(z_0_det_e).detach()
        delta_a_cf = a_cf - abar_0.detach().unsqueeze(0)
        st_cf = world.forward_steering_branch(x_0_det_e, z_0_det_e, delta_a_cf)
        hat_do_cf = smooth_clamp(f_pdo_0 + st_cf["g_do"], cfg.delta_clip)
        hat_z1_cf = sphere_project(z_0_det_e + f_pdz_0 + st_cf["g_dz"], world.sphere_radius)
        hat_a_cf = world.inv_head(x_0_det_e, hat_do_cf, z_0_det_e, hat_z1_cf, detach_weights=True)
        cf_loss = (hat_a_cf - a_cf).pow(2).mean()

        with torch.no_grad():
            da_true = (a_cf - a_0_e).reshape(-1, act_dim)
            da_rec = (hat_a_cf.detach() - a_0_e).reshape(-1, act_dim)
            cf_cos = F.cosine_similarity(da_rec, da_true, dim=-1, eps=1e-6).mean()

        # 1d. Decoder-Free VICReg Variance-Covariance Isotropy + Static-Goal & Multi-Horizon Outcome Grounding
        vic_loss = vicreg_isotropy_loss(
            z_0_wm, std_target=0.85, var_weight=cfg.vicreg_var_weight, cov_weight=cfg.vicreg_cov_weight
        )
        ctx_loss = ((store.rho_ctx * (world.ctx_readout(z_0_wm) - o_0)).pow(2)).mean()

        with torch.no_grad():
            r5_b = batch["r_5"]
            r50_b = batch["r_50"]
            out5_mean.mul_(0.98).add_(0.02 * r5_b.mean())
            out5_std.mul_(0.98).add_(0.02 * torch.clamp(r5_b.std(), min=1e-3))
            out50_mean.mul_(0.98).add_(0.02 * r50_b.mean())
            out50_std.mul_(0.98).add_(0.02 * torch.clamp(r50_b.std(), min=1e-3))
            std_r5 = torch.clamp((r5_b - out5_mean) / out5_std, -4.0, 4.0)
            std_r50 = torch.clamp((r50_b - out50_mean) / out50_std, -4.0, 4.0)
            out_tgt = torch.stack([std_r5, std_r50, batch["alive_50"] * 2.0 - 1.0], dim=-1)

        out_loss = cfg.outcome_weight * F.smooth_l1_loss(
            world.outcome_linear(scale_grad(z_0_wm, 0.35)), out_tgt, beta=0.5
        )

        # 1e. Outer Multi-Horizon Soft Vernier-Dueling Critic Update on Unbottlenecked `x_0_val`
        with torch.no_grad():
            p_q_outer, p_adv_outer, q_pi_0_outer, s_a_outer, y_mix_outer, v_0_outer = (
                _compute_multih_soft_retrace_targets(
                    x_0_val,
                    x_fut_targ[:, 0],
                    x_5_targ,
                    x_50_targ,
                    batch["r_1"],
                    batch["disc_1"],
                    batch["r_5"],
                    batch["disc_5"],
                    batch["edisc_5"],
                    batch["alive_5"],
                    batch["dev_5"],
                    batch["r_50"],
                    batch["disc_50"],
                    batch["edisc_50"],
                    batch["alive_50"],
                    batch["dev_50"],
                    batch["age_env_steps"],
                )
            )

        v_log_outer = critic.forward_v_logits(x_0_val)
        q1_log_o, q2_log_o, a1_log_o, a2_log_o = critic.forward_q_and_adv_logits(x_0_val, a_0)
        critic_loss_outer = (
            qv_dist.loss(v_log_outer, q_pi_0_outer)
            + qv_dist.ce_from_probs(q1_log_o, p_q_outer)
            + qv_dist.ce_from_probs(q2_log_o, p_q_outer)
            + adv_dist.ce_from_probs(a1_log_o, p_adv_outer)
            + adv_dist.ce_from_probs(a2_log_o, p_adv_outer)
        )

        total_wm_loss = (
            abar_loss
            + cfg.inv_weight * inv_loss
            + cfg.passive_weight * passive_loss
            + cfg.innov_weight * innov_loss
            + kin_step_loss
            + cfg.jepa_weight * jepa_loss
            + cfg.cf_weight * cf_loss
            + 1.0 * rew_loss
            + 0.5 * cont_loss
            + vic_loss
            + 2.0 * ctx_loss
            + out_loss
        )

        world_opt.zero_grad(set_to_none=False)
        critic_opt.zero_grad(set_to_none=False)
        (total_wm_loss + critic_loss_outer).backward()
        with torch.no_grad():
            w_gnorm = _grad_norm_tensor(all_world_enc_params)
        nn.utils.clip_grad_norm_(all_world_enc_params, cfg.max_grad_norm, foreach=use_foreach)
        nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm, foreach=use_foreach)
        world_opt.step()
        critic_opt.step()

        with torch.no_grad():
            torch._foreach_lerp_(sys_tp_t, sys_p_t, cfg.ema_tau_enc)
            torch._foreach_lerp_(jepa_tp_t, jepa_p_t, cfg.ema_tau_enc)
            torch._foreach_lerp_(cr_tp_t, cr_p_t, cfg.ema_tau_critic)
            scale_ema_decay.fill_(0.98)

        # 1f. Outer Policy Step: Full H=3 Shift-Register Steerable-JEPA Pathwise Rollout
        #     + K=2 Active Hindsight Trajectory Steering & Positive-Advantage Elite Distillation
        for p in frozen_for_rollout:
            p.requires_grad_(False)

        s_a_act = s_a_outer.detach()
        s_actor_roll = torch.clamp(s_a_act, min=1.0)
        alpha_val = log_alpha.exp().detach()
        alpha_nat_roll = s_actor_roll * alpha_val
        mem_cap_roll = 1.5 * s_actor_roll

        with torch.no_grad():
            mem_fit_outer = fit_frontier_memory_residual(
                z_0_targ,
                store.qbank_z,
                store.qbank_a,
                store.qbank_g,
                store.qbank_dg,
                store.qbank_resid_std,
                cfg,
                qbank_e=store.qbank_e,
                qbank_t=store.qbank_t,
                query_e=batch["env_idx"],
                query_t=batch["t_idx"],
            )
            top4_mem_cos = mem_fit_outer["top4_cos"].mean()

            B_st = min(B, int(cfg.steer_batch_train))
            x_st_sub = x_0_val[:B_st]
            z_st_sub = z_0_targ[:B_st]
            u_ema_sub, _ = actor_ema.forward_sequence(x_st_sub)
            mem_fit_sub = {k: v[:B_st] for k, v in mem_fit_outer.items()}
            u_star_sub, gain_sub = steer_trajectory_k2(
                x_0=x_st_sub,
                z_0=z_st_sub,
                d2o_ens=d2o_ens,
                world=world,
                critic=critic,
                qv_dist=qv_dist,
                adv_dist=adv_dist,
                u_init=u_ema_sub,
                mem_fit=mem_fit_sub,
                s_a=s_a_act,
                unc_ema=unc_ema,
                lam_weights=lam_weights,
                cfg=cfg,
                eta_step=cfg.eta_steer_train,
                trust_rad=cfg.trust_rad_train,
                prox_coef=cfg.prox_steer_train,
            )
            a_star_seq = torch.tanh(u_star_sub)
            a_prior_0_sub = torch.tanh(u_ema_sub[:, 0, :])
            a_buf_sub = a_0[:B_st]

            # Check if realized/elite buffer action strictly beats both prior and steered step-0 action
            u_pair_chk = critic.vernier_value(
                torch.cat([x_st_sub, x_st_sub], dim=0),
                torch.cat([a_prior_0_sub, a_buf_sub], dim=0),
                torch.cat([a_prior_0_sub, a_prior_0_sub], dim=0),
                qv_dist,
                adv_dist,
                s_a_act,
                vernier_weight=cfg.vernier_weight,
                min_weight=1.0,
            )
            u_pr_chk, u_bf_chk = torch.chunk(u_pair_chk, 2, dim=0)
            buf_gain = F.relu(u_bf_chk - u_pr_chk)
            buf_real_ok = (y_mix_outer[:B_st] > (v_0_outer[:B_st] + 0.35 * s_a_act)) & (
                buf_gain > (gain_sub + 0.05 * s_a_act)
            )
            a_tgt_0 = torch.where(buf_real_ok.unsqueeze(-1), a_buf_sub, a_star_seq[:, 0, :])
            a_star_final = torch.cat([a_tgt_0.unsqueeze(1), a_star_seq[:, 1:, :]], dim=1)
            eff_gain = torch.where(buf_real_ok, buf_gain, gain_sub)
            w_distill = torch.clamp(eff_gain / s_actor_roll, 0.0, 2.0)
            steer_imp_frac = (eff_gain > 0.0).float().mean()

        x_im = x_0_val.unsqueeze(0).expand(M, -1, -1)
        z_im = z_0_targ.unsqueeze(0).expand(M, -1, -1)
        x_st_traj, z_st_traj, a_st_traj, lp_st_traj, lstd_st_traj = [], [], [], [], []
        r_st_list, c_st_list, unc_st_list = [], [], []

        for h in range(H_p):
            xi_h = torch.randn((1, B, act_dim), dtype=torch.float32, device=dev).expand(M, -1, -1)
            a_h_im, lp_h_im, lstd_h_im = actor.sample_step0(x_im, custom_noise=xi_h)
            x_st_traj.append(x_im)
            z_st_traj.append(z_im)
            a_st_traj.append(a_h_im)
            lp_st_traj.append(lp_h_im)
            lstd_st_traj.append(lstd_h_im)

            x_in = scale_grad(x_im, cfg.horizon_grad_decay) if h > 0 else x_im
            z_in = scale_grad(z_im, cfg.horizon_grad_decay) if h > 0 else z_im
            x_next_im, z_next_im, pdo_im, r_log_im, c_log_im = world.step_steered(x_in, z_in, a_h_im, d2o_ens)
            r_st_list.append(world.rew_dist.decode(r_log_im) - alpha_nat_roll * lp_h_im)
            c_st_list.append(torch.sigmoid(c_log_im))
            unc_st_list.append(pdo_im.var(dim=0, unbiased=False).mean(dim=-1))
            x_im, z_im = x_next_im, z_next_im

        xi_H = torch.randn((1, B, act_dim), dtype=torch.float32, device=dev).expand(M, -1, -1)
        a_H_im, lp_H_im, _ = actor.sample_step0(x_im, custom_noise=xi_H)
        x_st_traj.append(x_im)
        z_st_traj.append(z_im)
        a_st_traj.append(a_H_im)
        lp_st_traj.append(lp_H_im)

        x_dt = x_0_val.unsqueeze(0).expand(M, -1, -1)
        z_dt = z_0_targ.unsqueeze(0).expand(M, -1, -1)
        x_dt_traj, z_dt_traj, a_dt_traj, r_dt_list, c_dt_list, unc_dt_list = [], [], [], [], [], []
        u_online_seq_0, _ = actor.forward_sequence(x_0_val)

        for h in range(H_p):
            u_h_dt = (
                u_online_seq_0[:, 0, :].unsqueeze(0).expand(M, -1, -1)
                if h == 0
                else actor.forward_step0(x_dt)[0]
            )
            a_h_dt = torch.tanh(u_h_dt)
            x_dt_traj.append(x_dt)
            z_dt_traj.append(z_dt)
            a_dt_traj.append(a_h_dt)
            x_in_d = scale_grad(x_dt, cfg.horizon_grad_decay) if h > 0 else x_dt
            z_in_d = scale_grad(z_dt, cfg.horizon_grad_decay) if h > 0 else z_dt
            x_next_d, z_next_d, pdo_d, r_log_d, c_log_d = world.step_steered(x_in_d, z_in_d, a_h_dt, d2o_ens)
            r_dt_list.append(world.rew_dist.decode(r_log_d))
            c_dt_list.append(torch.sigmoid(c_log_d))
            unc_dt_list.append(pdo_d.var(dim=0, unbiased=False).mean(dim=-1))
            x_dt, z_dt = x_next_d, z_next_d

        u_H_dt, _ = actor.forward_step0(x_dt)
        a_H_dt = torch.tanh(u_H_dt)
        x_dt_traj.append(x_dt)
        z_dt_traj.append(z_dt)
        a_dt_traj.append(a_H_dt)

        x_both = torch.cat([torch.stack(x_st_traj, dim=0), torch.stack(x_dt_traj, dim=0)], dim=0)
        a_both = torch.cat([torch.stack(a_st_traj, dim=0), torch.stack(a_dt_traj, dim=0)], dim=0)
        with torch.no_grad():
            aref_both = actor_ema.act_deterministic_step0(x_both.detach())
        u_both = critic.vernier_value(
            x_both,
            a_both,
            aref_both,
            qv_dist,
            adv_dist,
            s_a_act,
            vernier_weight=cfg.vernier_weight,
            min_weight=1.0,
        )
        u_st_vals = u_both[: H_p + 1]
        u_dt_vals = u_both[H_p + 1 :]

        dv0_m = mem_fit_outer["dv_0"].unsqueeze(0)
        dgz_m = mem_fit_outer["dg_z"].unsqueeze(0)
        dga_m = mem_fit_outer["dg_a"]
        z0_m = z_0_targ.unsqueeze(0)
        mem_st_1 = cfg.mem_val_blend * mem_cap_roll * torch.tanh(
            (dv0_m + torch.sum(dgz_m * (z_st_traj[1] - z0_m), dim=-1)) / (mem_cap_roll + 1e-6)
        )
        mem_dt_1 = cfg.mem_val_blend * mem_cap_roll * torch.tanh(
            (dv0_m + torch.sum(dgz_m * (z_dt_traj[1] - z0_m), dim=-1)) / (mem_cap_roll + 1e-6)
        )

        g_st_h = [u_st_vals[0] - alpha_nat_roll * lp_st_traj[0]]
        cum_d_s = torch.ones((M, B), dtype=torch.float32, device=dev)
        cum_r_s = torch.zeros((M, B), dtype=torch.float32, device=dev)
        for h in range(H_p):
            un_s = (u_st_vals[h + 1] + (mem_st_1 if h == 0 else 0.0)) - alpha_nat_roll * lp_st_traj[h + 1]
            cum_r_s = cum_r_s + cum_d_s * r_st_list[h]
            cum_d_s = cum_d_s * (cfg.gamma * c_st_list[h])
            g_st_h.append(cum_r_s + cum_d_s * un_s)
        g_stoch = torch.sum(lam_weights[:, None, None] * torch.stack(g_st_h, dim=0), dim=0).mean(dim=0)

        g_dt_h = [u_dt_vals[0]]
        cum_d_d = torch.ones((M, B), dtype=torch.float32, device=dev)
        cum_r_d = torch.zeros((M, B), dtype=torch.float32, device=dev)
        for h in range(H_p):
            un_d = u_dt_vals[h + 1] + (mem_dt_1 if h == 0 else 0.0)
            cum_r_d = cum_r_d + cum_d_d * r_dt_list[h]
            cum_d_d = cum_d_d * (cfg.gamma * c_dt_list[h])
            g_dt_h.append(cum_r_d + cum_d_d * un_d)
        g_det = torch.sum(lam_weights[:, None, None] * torch.stack(g_dt_h, dim=0), dim=0).mean(dim=0)

        mem_act_bonus = cfg.mem_act_blend * (
            (1.0 - w_det) * torch.sum(dga_m * a_st_traj[0].mean(dim=0), dim=-1)
            + w_det * torch.sum(dga_m * a_dt_traj[0].mean(dim=0), dim=-1)
        )
        g_combined = (1.0 - w_det) * g_stoch + w_det * g_det + mem_act_bonus

        unc_dt_stack = torch.stack(unc_dt_list, dim=0)
        unc_mean = (1.0 - w_det) * torch.stack(unc_st_list, dim=0).mean(dim=0) + w_det * unc_dt_stack.mean(dim=0)
        with torch.no_grad():
            unc_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * torch.clamp(unc_mean.detach().mean(), min=1e-6))
            unc_ref = torch.clamp(unc_ema, min=1e-6)
            slew_gates = torch.clamp(unc_dt_stack.detach() / unc_ref, 0.1, 3.0)
            unc_thresh = cfg.unc_free_mult * unc_ref

        excess_unc = F.relu(unc_mean - unc_thresh)
        a_dt_stack = torch.stack(a_dt_traj, dim=0)
        slew_sq_steps = (a_dt_stack[1:] - a_dt_stack[:-1]).pow(2).mean(dim=(1, 3))
        gated_slew = (slew_gates * slew_sq_steps).mean(dim=0)

        rollout_obj = (g_combined / s_actor_roll) - (s_a_act / s_actor_roll) * (
            cfg.beta_unc * excess_unc + cfg.slew_base_penalty * gated_slew
        )

        a_online_seq_sub = torch.tanh(u_online_seq_0[:B_st])
        distill_loss = cfg.distill_weight * torch.mean(
            w_distill * (a_online_seq_sub - a_star_final).pow(2).mean(dim=(1, 2))
        )
        with torch.no_grad():
            x_im_12 = torch.stack([x_dt_traj[1].mean(dim=0), x_dt_traj[2].mean(dim=0)], dim=1)
            u_closed_12, _ = actor_ema.forward_step0(x_im_12)
        seq_consist_o = cfg.seq_consist_weight * (
            u_online_seq_0[:, 1:, :] - u_closed_12.detach()
        ).pow(2).mean()

        actor_loss_outer = -rollout_obj.mean() + distill_loss + seq_consist_o

        actor_opt.zero_grad(set_to_none=False)
        actor_loss_outer.backward()
        with torch.no_grad():
            a_gnorm = _grad_norm_tensor(actor_params)
        nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=use_foreach)
        actor_opt.step()

        alpha_loss_o = -(log_alpha * (lp_st_traj[0].detach().mean() + target_entropy))
        alpha_opt.zero_grad(set_to_none=False)
        alpha_loss_o.backward()
        alpha_opt.step()
        with torch.no_grad():
            log_alpha.clamp_(math.log(cfg.min_alpha), math.log(cfg.max_alpha))
            torch._foreach_lerp_(act_ema_p_t, act_p_t, cfg.ema_tau_actor)

        for p in frozen_for_rollout:
            p.requires_grad_(True)

        # ======================================================================
        # STEP B: Single Fused Multi-Horizon Pool + `K_fast = 6` High-UTD Vernier Slices
        # ======================================================================
        pool_B = K_fast * B
        fpool = store.sample_fast_pool(pool_B)
        with torch.no_grad():
            so_p = fpool["seq_obs_1"]
            sa_p = fpool["seq_act_1"]
            no_p = store.norm_obs(so_p[:, W - 1 : W + 1])
            nd_p = store.norm_delta(so_p[:, 1:] - so_p[:, :-1])
            z_sys_p01 = sysid_targ.forward_sequence(nd_p, sa_p)

            xf_0_pool = torch.cat(
                [no_p[:, 0], nd_p[:, W - 2], sa_p[:, W - 2], sa_p[:, W - 3], z_sys_p01[:, 0]], dim=-1
            )
            xf_1_pool = torch.cat(
                [no_p[:, 1], nd_p[:, W - 1], sa_p[:, W - 1], sa_p[:, W - 2], z_sys_p01[:, 1]], dim=-1
            )
            bobs_5_50_p = torch.cat([fpool["bobs_5"], fpool["bobs_50"]], dim=0)
            bact_5_50_p = torch.cat([fpool["bact_5"], fpool["bact_50"]], dim=0)
            xf_5_50_pool = store.build_x_from_windows(bobs_5_50_p, bact_5_50_p, sysid_targ)
            xf_5_pool, xf_50_pool = torch.chunk(xf_5_50_pool, 2, dim=0)

        af_0_pool = sa_p[:, W - 1]

        for sl_i in range(K_fast):
            i0 = sl_i * B
            i1 = (sl_i + 1) * B
            xf_0 = xf_0_pool[i0:i1]
            xf_1 = xf_1_pool[i0:i1]
            xf_5 = xf_5_pool[i0:i1]
            xf_50 = xf_50_pool[i0:i1]
            af_0 = af_0_pool[i0:i1]

            with torch.no_grad():
                p_qf, p_advf, q_pi_0f, s_a_f, _, _ = _compute_multih_soft_retrace_targets(
                    xf_0,
                    xf_1,
                    xf_5,
                    xf_50,
                    fpool["r_1"][i0:i1],
                    fpool["disc_1"][i0:i1],
                    fpool["r_5"][i0:i1],
                    fpool["disc_5"][i0:i1],
                    fpool["edisc_5"][i0:i1],
                    fpool["alive_5"][i0:i1],
                    fpool["dev_5"][i0:i1],
                    fpool["r_50"][i0:i1],
                    fpool["disc_50"][i0:i1],
                    fpool["edisc_50"][i0:i1],
                    fpool["alive_50"][i0:i1],
                    fpool["dev_50"][i0:i1],
                    fpool["age_env_steps"][i0:i1],
                )

            vf_log = critic.forward_v_logits(xf_0)
            qf1_log, qf2_log, af1_log, af2_log = critic.forward_q_and_adv_logits(xf_0, af_0)
            c_loss_f = (
                qv_dist.loss(vf_log, q_pi_0f)
                + qv_dist.ce_from_probs(qf1_log, p_qf)
                + qv_dist.ce_from_probs(qf2_log, p_qf)
                + adv_dist.ce_from_probs(af1_log, p_advf)
                + adv_dist.ce_from_probs(af2_log, p_advf)
            )

            critic_opt.zero_grad(set_to_none=False)
            c_loss_f.backward()
            if sl_i == K_fast - 1:
                with torch.no_grad():
                    c_gnorm = _grad_norm_tensor(critic_params)
                    v_pred_m = qv_dist.decode(vf_log.detach()).mean()
            nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm, foreach=use_foreach)
            critic_opt.step()

            with torch.no_grad():
                torch._foreach_lerp_(cr_tp_t, cr_p_t, cfg.ema_tau_critic)

            _direct_vernier_actor_step(xf_0, xf_1, s_a_f)

        with torch.no_grad():
            diag_gpu[0] = total_wm_loss.detach()
            diag_gpu[1] = cos1_mean.detach()
            diag_gpu[2] = cf_cos.detach()
            diag_gpu[3] = innov_loss.detach()
            diag_gpu[4] = cf_loss.detach()
            diag_gpu[5] = vic_loss.detach()
            diag_gpu[6] = w_gnorm.detach()
            diag_gpu[7] = c_gnorm.detach()
            diag_gpu[8] = a_gnorm.detach()
            diag_gpu[9] = v_pred_m.detach()
            diag_gpu[10] = s_a_ema.detach()
            diag_gpu[11] = kin_step_loss.detach()
            diag_gpu[12] = log_alpha.exp().detach().squeeze(0)
            diag_gpu[13] = lstd_st_traj[0].detach().mean()
            diag_gpu[14] = top4_mem_cos.detach()
            diag_gpu[15] = steer_imp_frac.detach()
            diag_gpu[16] = unc_ema.detach()

    learner_graph: Optional[torch.cuda.CUDAGraph] = None
    act_steer_graph: Optional[torch.cuda.CUDAGraph] = None
    act_fast_graph: Optional[torch.cuda.CUDAGraph] = None
    eval_steer_graph: Optional[torch.cuda.CUDAGraph] = None
    eval_fast_graph: Optional[torch.cuda.CUDAGraph] = None

    env_min_stds_np = np.full((N_envs, 1), cfg.min_expl_std, dtype=np.float32)
    if N_envs >= 2:
        env_min_stds_np[-1, 0] = max(
            cfg.min_expl_std, cfg.wide_expl_euclid_7 / math.sqrt(float(max(act_dim, 1)))
        )
    env_min_stds_gpu = torch.as_tensor(env_min_stds_np, dtype=torch.float32, device=dev)

    live_ho_buf = torch.zeros((N_envs, W, obs_dim), dtype=torch.float32, device=dev)
    live_ha_buf = torch.zeros((N_envs, W - 1, act_dim), dtype=torch.float32, device=dev)
    live_eps_buf = torch.zeros((N_envs, act_dim), dtype=torch.float32, device=dev)
    live_du1_plan = torch.zeros((N_envs, act_dim), dtype=torch.float32, device=dev)
    live_a_out = torch.zeros((N_envs, act_dim), dtype=torch.float32, device=dev)
    live_expl_out = torch.zeros((N_envs,), dtype=torch.float32, device=dev)

    ev_obs_in = torch.zeros((obs_dim,), dtype=torch.float32, device=dev)
    ev_reset_flag = torch.ones((), dtype=torch.float32, device=dev)
    ev_ho_buf = torch.zeros((1, W, obs_dim), dtype=torch.float32, device=dev)
    ev_ha_buf = torch.zeros((1, W - 1, act_dim), dtype=torch.float32, device=dev)
    ev_du1_plan = torch.zeros((1, act_dim), dtype=torch.float32, device=dev)
    ev_a_out = torch.zeros((act_dim,), dtype=torch.float32, device=dev)

    def run_live_steered_act_step() -> None:
        """CUDAGraph-captured `H = 3, K = 2` analytical trajectory steering during live exploration!"""
        for p in wm_params:
            p.requires_grad_(False)
        with torch.no_grad():
            x_lv, z_lv = store.build_x_and_z_from_windows(live_ho_buf, live_ha_buf, sysid_targ, jepa_targ)
            u_seq_lv, lstd_lv = actor_ema.forward_sequence(x_lv)
            mem_lv = fit_frontier_memory_residual(
                z_lv,
                store.qbank_z,
                store.qbank_a,
                store.qbank_g,
                store.qbank_dg,
                store.qbank_resid_std,
                cfg,
            )
            d2o_lv = store.delta_to_obs_scale.view(1, 1, obs_dim)
        u_star_lv, _ = steer_trajectory_k2(
            x_0=x_lv,
            z_0=z_lv,
            d2o_ens=d2o_lv,
            world=world,
            critic=critic_targ,
            qv_dist=qv_dist,
            adv_dist=adv_dist,
            u_init=u_seq_lv,
            mem_fit=mem_lv,
            s_a=s_a_ema,
            unc_ema=unc_ema,
            lam_weights=lam_weights,
            cfg=cfg,
            eta_step=cfg.eta_steer_collect,
            trust_rad=cfg.trust_rad_eval,
            prox_coef=cfg.prox_steer_eval,
        )
        with torch.no_grad():
            u_ctr = u_star_lv[:, 0, :]
            live_du1_plan.copy_(
                torch.clamp(
                    0.5 * (u_star_lv[:, 1, :] - u_seq_lv[:, 1, :]),
                    -0.5 * cfg.trust_rad_eval,
                    0.5 * cfg.trust_rad_eval,
                )
            )
            a_ctr = torch.tanh(u_ctr)
            std_lv = torch.maximum(lstd_lv.exp(), env_min_stds_gpu)
            a_ex = torch.tanh(u_ctr + std_lv * live_eps_buf)
            live_a_out.copy_(a_ex)
            live_expl_out.copy_((a_ex - a_ctr).pow(2).mean(dim=-1))
        for p in wm_params:
            p.requires_grad_(True)

    @torch.no_grad()
    def run_live_fast_act_step() -> None:
        """Closed-loop `actor_ema(x_{t+1})` + monotonically verified planned step-1 lookahead on odd live step."""
        x_lv = store.build_x_from_windows(live_ho_buf, live_ha_buf, sysid_targ)
        u_seq_lv, lstd_lv = actor_ema.forward_sequence(x_lv)
        u_0 = u_seq_lv[:, 0, :]
        a_pr = torch.tanh(u_0)
        u_cand = torch.clamp(u_0 + live_du1_plan, -cfg.mean_tanh_limit, cfg.mean_tanh_limit)
        a_cand = torch.tanh(u_cand)
        u_vals = critic_targ.vernier_value(
            torch.cat([x_lv, x_lv], dim=0),
            torch.cat([a_pr, a_cand], dim=0),
            torch.cat([a_pr, a_pr], dim=0),
            qv_dist,
            adv_dist,
            s_a_ema,
            vernier_weight=cfg.vernier_weight,
            min_weight=cfg.lcb_min_weight,
        )
        u_v_pr, u_v_cd = torch.chunk(u_vals, 2, dim=0)
        accept = u_v_cd > (u_v_pr + 0.5 * cfg.steer_improve_margin * s_a_ema)
        u_ctr = torch.where(accept.unsqueeze(-1), u_cand, u_0)
        a_ctr = torch.tanh(u_ctr)
        std_lv = torch.maximum(lstd_lv.exp(), env_min_stds_gpu)
        a_ex = torch.tanh(u_ctr + std_lv * live_eps_buf)
        live_a_out.copy_(a_ex)
        live_expl_out.copy_((a_ex - a_ctr).pow(2).mean(dim=-1))

    def run_eval_steered_act_step() -> None:
        """Persistent CUDAGraph `H = 3, K = 2` trajectory steering + Frontier Memory ridge for evaluation!"""
        for p in wm_params:
            p.requires_grad_(False)
        with torch.no_grad():
            keep = 1.0 - ev_reset_flag
            ev_ha_buf.mul_(keep)
            shifted_o = torch.cat([ev_ho_buf[:, 1:, :], ev_obs_in.view(1, 1, obs_dim)], dim=1)
            rep_o = ev_obs_in.view(1, 1, obs_dim).expand(1, W, obs_dim)
            ev_ho_buf.copy_(torch.where(ev_reset_flag > 0.5, rep_o, shifted_o))
            x_ev, z_ev = store.build_x_and_z_from_windows(ev_ho_buf, ev_ha_buf, sysid_targ, jepa_targ)
            u_pr, _ = actor_ema.forward_sequence(x_ev)
            mem_ev = fit_frontier_memory_residual(
                z_ev,
                store.qbank_z,
                store.qbank_a,
                store.qbank_g,
                store.qbank_dg,
                store.qbank_resid_std,
                cfg,
            )
            d2o_ev = store.delta_to_obs_scale.view(1, 1, obs_dim)
        u_st, _ = steer_trajectory_k2(
            x_0=x_ev,
            z_0=z_ev,
            d2o_ens=d2o_ev,
            world=world,
            critic=critic_targ,
            qv_dist=qv_dist,
            adv_dist=adv_dist,
            u_init=u_pr,
            mem_fit=mem_ev,
            s_a=s_a_ema,
            unc_ema=unc_ema,
            lam_weights=lam_weights,
            cfg=cfg,
            eta_step=cfg.eta_steer_eval,
            trust_rad=cfg.trust_rad_eval,
            prox_coef=cfg.prox_steer_eval,
        )
        with torch.no_grad():
            a_chosen = torch.tanh(u_st[0, 0])
            ev_du1_plan.copy_(
                torch.clamp(
                    0.5 * (u_st[:, 1, :] - u_pr[:, 1, :]),
                    -0.5 * cfg.trust_rad_eval,
                    0.5 * cfg.trust_rad_eval,
                )
            )
            ev_a_out.copy_(a_chosen)
            ev_ha_buf.copy_(torch.cat([ev_ha_buf[:, 1:, :], a_chosen.view(1, 1, act_dim)], dim=1))
            ev_reset_flag.zero_()
        for p in wm_params:
            p.requires_grad_(True)

    @torch.no_grad()
    def run_eval_fast_act_step() -> None:
        """Persistent CUDAGraph closed-loop `actor_ema(x_{t+1})` + monotonically verified lookahead step."""
        keep = 1.0 - ev_reset_flag
        ev_ha_buf.mul_(keep)
        shifted_o = torch.cat([ev_ho_buf[:, 1:, :], ev_obs_in.view(1, 1, obs_dim)], dim=1)
        rep_o = ev_obs_in.view(1, 1, obs_dim).expand(1, W, obs_dim)
        ev_ho_buf.copy_(torch.where(ev_reset_flag > 0.5, rep_o, shifted_o))
        x_ev = store.build_x_from_windows(ev_ho_buf, ev_ha_buf, sysid_targ)
        u_pr, _ = actor_ema.forward_sequence(x_ev)
        u_0 = u_pr[:, 0, :]
        a_pr = torch.tanh(u_0)
        u_cand = torch.clamp(u_0 + keep * ev_du1_plan, -cfg.mean_tanh_limit, cfg.mean_tanh_limit)
        a_cand = torch.tanh(u_cand)
        u_vals = critic_targ.vernier_value(
            torch.cat([x_ev, x_ev], dim=0),
            torch.cat([a_pr, a_cand], dim=0),
            torch.cat([a_pr, a_pr], dim=0),
            qv_dist,
            adv_dist,
            s_a_ema,
            vernier_weight=cfg.vernier_weight,
            min_weight=cfg.lcb_min_weight,
        )
        accept = u_vals[1] > (u_vals[0] + 0.5 * cfg.steer_improve_margin * s_a_ema)
        a_chosen = torch.where(accept, a_cand[0], a_pr[0])
        ev_a_out.copy_(a_chosen)
        ev_ha_buf.copy_(torch.cat([ev_ha_buf[:, 1:, :], a_chosen.view(1, 1, act_dim)], dim=1))
        ev_reset_flag.zero_()

    def capture_cuda_graphs() -> Tuple[
        torch.cuda.CUDAGraph,
        torch.cuda.CUDAGraph,
        torch.cuda.CUDAGraph,
        torch.cuda.CUDAGraph,
        torch.cuda.CUDAGraph,
    ]:
        store.ctx_locked = True
        for p in all_world_enc_params + critic_params + actor_params + [log_alpha]:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        run_learner_macro_block()
        run_live_steered_act_step()
        run_live_fast_act_step()
        run_eval_steered_act_step()
        run_eval_fast_act_step()

        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(2):
                run_learner_macro_block()
                run_live_steered_act_step()
                run_live_fast_act_step()
                run_eval_steered_act_step()
                run_eval_fast_act_step()
        torch.cuda.current_stream().wait_stream(side_stream)

        gl = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gl):
            run_learner_macro_block()
        gs = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gs):
            run_live_steered_act_step()
        gf = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gf):
            run_live_fast_act_step()
        ges = torch.cuda.CUDAGraph()
        with torch.cuda.graph(ges):
            run_eval_steered_act_step()
        gef = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gef):
            run_eval_fast_act_step()
        return gl, gs, gf, ges, gef

    obs = np.stack([e.reset(seed=base_seed + i * 997)[0] for i, e in enumerate(envs)], axis=0).astype(np.float32)
    obs_rms.update(obs)
    store.sync_normalization(obs_rms, delta_rms, cfg.obs_clip, cfg.delta_clip)

    obs_win = np.repeat(obs[:, None, :], W, axis=1).astype(np.float32)
    act_win = np.zeros((N_envs, W - 1, act_dim), dtype=np.float32)

    rng = np.random.default_rng(seed * 7919 + 37)
    ar_rhos = np.linspace(cfg.ar1_rho_min, cfg.ar1_rho_max, N_envs, dtype=np.float32)[:, None]
    ar_innovs = np.sqrt(np.maximum(1.0 - np.square(ar_rhos), 0.0)).astype(np.float32)
    ar_noise = rng.standard_normal((N_envs, act_dim)).astype(np.float32)

    t_start = time.perf_counter()
    checkpoints: List[Dict[str, Any]] = []

    eval_actor0 = build_steer_jepa_cpu_eval_actor(
        sysid_targ, jepa_targ, world, critic_targ, actor_ema,
        qv_dist, adv_dist, store, obs_rms, delta_rms, s_a_ema, unc_ema, cfg,
        enable_deliberation=False,
    )
    ev0 = evaluate_policy(task_id, eval_actor0, num_episodes=cfg.eval_episodes)
    ckpt0: Dict[str, Any] = {
        "step": 0,
        "wall_time_sec": round(float(time.perf_counter() - t_start), 2),
        **ev0,
    }
    checkpoints.append(ckpt0)
    if verbose:
        print(
            f"[{cfg.algo_name} | {task_id} | seed={seed}] step=0/{budget_steps} "
            f"IQM={ev0['iqm_return']:.2f} Mean={ev0['mean_return']:.2f} "
            f"Htarg={cfg.target_entropy_per_dim:.2f} t={ckpt0['wall_time_sec']:.1f}s",
            flush=True,
        )

    effective_warmup = min(int(cfg.warmup_steps), max(512, budget_steps // 2))
    env_steps = 0
    chunk_count = 0
    total_critic_updates = 0
    total_actor_updates = 0
    next_eval_step = eval_interval
    nan_detected = False
    seeded_live = False

    next_obs_buf = np.empty_like(obs)
    rew_buf = np.empty((N_envs,), dtype=np.float32)
    term_buf = np.empty((N_envs,), dtype=np.float32)
    done_buf = np.empty((N_envs,), dtype=bool)
    expl_buf = np.empty((N_envs,), dtype=np.float32)

    obs_rms_staging: List[np.ndarray] = []
    delta_rms_staging: List[np.ndarray] = []

    while env_steps < budget_steps:
        chunk_steps = min(int(cfg.collect_steps_per_env), (budget_steps - env_steps) // N_envs)
        for step_c in range(chunk_steps):
            ar_noise = ar_rhos * ar_noise + ar_innovs * rng.standard_normal((N_envs, act_dim)).astype(np.float32)
            if env_steps < effective_warmup:
                acts = np.tanh(1.15 * ar_noise).astype(np.float32)
                expl_buf.fill(0.25)
            else:
                live_ho_buf.copy_(torch.as_tensor(obs_win, dtype=torch.float32))
                live_ha_buf.copy_(torch.as_tensor(act_win, dtype=torch.float32))
                live_eps_buf.copy_(torch.as_tensor(ar_noise, dtype=torch.float32))
                if step_c % 2 == 0:
                    if use_graph and act_steer_graph is not None:
                        act_steer_graph.replay()
                    else:
                        run_live_steered_act_step()
                else:
                    if use_graph and act_fast_graph is not None:
                        act_fast_graph.replay()
                    else:
                        run_live_fast_act_step()
                acts = live_a_out.cpu().numpy().astype(np.float32, copy=False)
                expl_buf[:] = live_expl_out.cpu().numpy()

            for i, e in enumerate(envs):
                no, r, term, trunc, _ = e.step(acts[i])
                next_obs_buf[i] = no
                rew_buf[i] = float(r)
                term_buf[i] = 1.0 if term else 0.0
                done_buf[i] = bool(term or trunc)
                obs_rms_staging.append(no)
                delta_rms_staging.append(no - obs[i])

            store.add_step_batch(
                obs=obs,
                act=acts,
                rew=rew_buf,
                next_obs=next_obs_buf,
                term=term_buf,
                done=done_buf,
                expl_dev=expl_buf,
                sysid_targ=sysid_targ,
                jepa_targ=jepa_targ,
                critic_targ=critic_targ,
                qv_dist=qv_dist,
            )

            obs_win[:, :-1] = obs_win[:, 1:]
            obs_win[:, -1] = next_obs_buf
            if W > 2:
                act_win[:, :-1] = act_win[:, 1:]
            act_win[:, -1] = acts
            obs = next_obs_buf.copy()

            for i, d_flag in enumerate(done_buf):
                if d_flag:
                    ro, _ = envs[i].reset()
                    obs[i] = ro
                    obs_rms_staging.append(ro)
                    obs_win[i] = ro[None, :]
                    act_win[i].fill(0.0)
                    ar_noise[i] = rng.standard_normal((act_dim,)).astype(np.float32)
                    live_du1_plan[i].zero_()

            env_steps += N_envs

        chunk_count += 1
        store.sync_gpu_ptrs()

        if (chunk_count % 4 == 0) or (env_steps >= effective_warmup and not seeded_live):
            if obs_rms_staging:
                obs_rms.update(np.stack(obs_rms_staging, axis=0))
                obs_rms_staging.clear()
            if delta_rms_staging:
                delta_rms.update(np.stack(delta_rms_staging, axis=0))
                delta_rms_staging.clear()
            store.sync_normalization(obs_rms, delta_rms, cfg.obs_clip, cfg.delta_clip)

        if env_steps >= effective_warmup:
            if not seeded_live:
                store.seed_initial_live_segments_if_empty(sysid_targ, jepa_targ, critic_targ, qv_dist)
                seeded_live = True
            elif chunk_count % int(cfg.qbank_refresh_chunks) == 0:
                store.refresh_static_query_bank(sysid_targ, jepa_targ, critic_targ, qv_dist)

            updates_per_block = 1 + K_fast
            if use_graph:
                if learner_graph is None:
                    (
                        learner_graph,
                        act_steer_graph,
                        act_fast_graph,
                        eval_steer_graph,
                        eval_fast_graph,
                    ) = capture_cuda_graphs()
                    total_critic_updates += 3 * updates_per_block
                    total_actor_updates += 3 * updates_per_block
                else:
                    learner_graph.replay()
                    total_critic_updates += updates_per_block
                    total_actor_updates += updates_per_block
            else:
                run_learner_macro_block()
                total_critic_updates += updates_per_block
                total_actor_updates += updates_per_block

        while env_steps >= next_eval_step:
            if obs_rms_staging:
                obs_rms.update(np.stack(obs_rms_staging, axis=0))
                obs_rms_staging.clear()
            if delta_rms_staging:
                delta_rms.update(np.stack(delta_rms_staging, axis=0))
                delta_rms_staging.clear()
            store.sync_normalization(obs_rms, delta_rms, cfg.obs_clip, cfg.delta_clip)
            store.refresh_static_query_bank(sysid_targ, jepa_targ, critic_targ, qv_dist)

            diag_cpu = diag_gpu.detach().cpu().numpy()
            if not np.all(np.isfinite(diag_cpu)):
                nan_detected = True
                raise FloatingPointError(f"NaN/Inf detected in STEER-JEPA diagnostics at step {env_steps}: {diag_cpu}")

            t_ev0 = time.perf_counter()
            if dev.type == "cuda":
                eval_actor: EvalActor = _PersistentCUDAGraphEvalActor(
                    ev_obs_in=ev_obs_in,
                    ev_reset_flag=ev_reset_flag,
                    ev_a_out=ev_a_out,
                    steer_graph=eval_steer_graph,
                    fast_graph=eval_fast_graph,
                    steer_fn=run_eval_steered_act_step,
                    fast_fn=run_eval_fast_act_step,
                    enable_deliberation=seeded_live,
                )
            else:
                eval_actor = build_steer_jepa_cpu_eval_actor(
                    sysid_targ, jepa_targ, world, critic_targ, actor_ema,
                    qv_dist, adv_dist, store, obs_rms, delta_rms, s_a_ema, unc_ema, cfg,
                    enable_deliberation=seeded_live,
                )
            ev = evaluate_policy(task_id, eval_actor, num_episodes=cfg.eval_episodes)
            ev_sec = float(time.perf_counter() - t_ev0)
            elapsed = float(time.perf_counter() - t_start)
            sps = float(env_steps / max(elapsed, 1e-6))

            ckpt = {
                "step": int(next_eval_step),
                "wall_time_sec": round(elapsed, 2),
                "eval_sec": round(ev_sec, 2),
                "sps": round(sps, 1),
                "mem_size": int(store.mem_size),
                "frontier_eps": int(len(store.frontier_records)),
                "world_loss": round(float(diag_cpu[0]), 4),
                "wm_cos1": round(float(diag_cpu[1]), 4),
                "cf_steer_cos": round(float(diag_cpu[2]), 4),
                "innov_loss": round(float(diag_cpu[3]), 4),
                "cf_loss": round(float(diag_cpu[4]), 4),
                "vicreg_loss": round(float(diag_cpu[5]), 4),
                "kin_step_loss": round(float(diag_cpu[11]), 4),
                "world_grad_norm": round(float(diag_cpu[6]), 3),
                "critic_grad_norm": round(float(diag_cpu[7]), 3),
                "actor_grad_norm": round(float(diag_cpu[8]), 3),
                "v_mean": round(float(diag_cpu[9]), 3),
                "s_a": round(float(diag_cpu[10]), 4),
                "alpha": round(float(diag_cpu[12]), 5),
                "policy_log_std": round(float(diag_cpu[13]), 3),
                "mem_top4_cos": round(float(diag_cpu[14]), 4),
                "steer_imp_frac": round(float(diag_cpu[15]), 3),
                "unc_ema": round(float(diag_cpu[16]), 5),
                "detected_ctx_coords": round(float(store.detected_ctx_count), 2),
                **ev,
            }
            checkpoints.append(ckpt)
            if verbose:
                succ_str = f" Succ={ev['success_rate']:.1%}" if "success_rate" in ev else ""
                print(
                    f"[{cfg.algo_name} | {task_id} | seed={seed}] step={next_eval_step}/{budget_steps} "
                    f"IQM={ev['iqm_return']:.2f} Mean={ev['mean_return']:.2f}±{ev['std_return']:.1f}{succ_str} | "
                    f"V={diag_cpu[9]:.2f} SA={diag_cpu[10]:.3f} lstd={diag_cpu[13]:.2f} "
                    f"cfCos={diag_cpu[2]:.3f} steer%={diag_cpu[15]:.2f} mCos={diag_cpu[14]:.3f} "
                    f"alpha={diag_cpu[12]:.4f} gnorm=({diag_cpu[6]:.2f},{diag_cpu[7]:.2f},{diag_cpu[8]:.2f}) "
                    f"SPS={sps:.0f} ev={ev_sec:.1f}s t={elapsed:.1f}s",
                    flush=True,
                )

            if save_results and budget_override is None:
                save_run_result(
                    algo_name=cfg.algo_name,
                    task_id=task_id,
                    seed=seed,
                    checkpoints=checkpoints,
                    config={**asdict(cfg), "obs_dim": obs_dim, "act_dim": act_dim, "x_dim": x_dim},
                    extra_metrics={
                        "total_critic_updates": total_critic_updates,
                        "total_actor_updates": total_actor_updates,
                        "mem_size": store.mem_size,
                        "detected_ctx_coords": round(float(store.detected_ctx_count), 2),
                        "nan_detected": nan_detected,
                        "sps": round(sps, 1),
                    },
                    results_root=results_root,
                )
            next_eval_step += eval_interval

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
            config={**asdict(cfg), "obs_dim": obs_dim, "act_dim": act_dim, "x_dim": x_dim},
            extra_metrics={
                "total_critic_updates": total_critic_updates,
                "total_actor_updates": total_actor_updates,
                "mem_size": store.mem_size,
                "detected_ctx_coords": round(float(store.detected_ctx_count), 2),
                "nan_detected": nan_detected,
                "final_sps": round(float(budget_steps / max(total_wall, 1e-6)), 1),
            },
            results_root=results_root,
        )
        if verbose:
            print(f"[{cfg.algo_name} | {task_id} | seed={seed}] Saved -> {out_path}", flush=True)

    return {
        "algo": cfg.algo_name,
        "task_id": task_id,
        "seed": seed,
        "out_path": str(out_path) if out_path else None,
        "checkpoints": checkpoints,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="STEER-JEPA: Action-Steerable Shift-Register & Latent Innovation-JEPA")
    p.add_argument("--algo", type=str, default="steer_jepa", choices=["steer_jepa"])
    p.add_argument("--task", type=str, required=True, choices=ALL_TASKS)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--budget-steps", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--results-root", type=str, default=str(RESULTS_ROOT))
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = STEERJEPAConfig(algo_name=args.algo)
    save_flag = not args.no_save
    for s in args.seeds:
        train_steer_jepa(
            task_id=args.task,
            seed=int(s),
            cfg=cfg,
            device=args.device,
            budget_override=args.budget_steps,
            eval_interval_override=args.eval_interval,
            save_results=save_flag,
            results_root=Path(args.results_root),
            verbose=True,
        )


if __name__ == "__main__":
    main()
