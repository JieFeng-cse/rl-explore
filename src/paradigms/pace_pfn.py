r"""
PACE: Predictive Action-Tangent & Context-Extrapolation (`algo_name="pace_pfn"`).

Tests the DeepMind Principal-Scientist Separation Hypothesis in a minimal, 100% Zero-Bellman
(depth of neural value recursion == 0, zero Bellman TD target loops) architecture using
ONE fixed hyperparameter configuration across all 8 benchmark tasks:

1. Module 1 — Task-Adaptive Controllability Representation \Phi_\psi(h_t) -> z_t \in \sqrt{d} S^{d-1}
   (d = 192) & Control-Affine Tangent Physics (M = 2 ensemble heads):
     \hat{z}_{t+1} = \Pi_{\sqrt{d}S}(z_t + f_\psi(z_t) + B_\psi(z_t) a_t + 0.25 r_{nl}(z_t, a_t))
   - Causal input: `[norm_o_t, norm_delta_o_t (ZeroCenteredRMS), a_{t-1}, a_{t-2}, z_sys_t (32D 7-step conv1d)]`
     with task-agnostic Bochner-Fourier + learned static-context/goal subspace preservation (64D).
   - Stationary supervision: multi-step control-affine + full latent displacement, full kinematics
     `[\tilde{o}, \tilde{\Delta o}]` reconstruction, 151-bin Micro-Safe Scaled SymExp reward &
     continuation heads (`v_i = sign(b_i) * 0.03 * (exp(|b_i|) - 1)` up to +-25,000), and linear
     Outcome-Metric Alignment `<W_{out}, z_t>`.
   - Zero-Bellman Smooth Realized-Memory Denoiser `\bar{V}_\psi^{mem}(z)` (151-bin Micro-Safe SymExp,
     supervised strictly on realized non-parametric stitched returns in M — zero neural recursion!)
     + Zero-Bellman 65-Bin Dynamic-Scale Action-Outcome Advantage `S_A * A_\psi^{ZB}(z, a)` trained
     via 1-hop DAG from realized rewards + `\bar{V}_{\bar\psi}^{mem}`.

2. Module 2 — Stratified Episodic Frontier Memory M (M = 49,152: 50% Recency + 50% Frontier)
   + 2-Hop Non-Parametric Realized Memory Stitching (\tilde{G}_i \in [G_i^{real}, max_j G_j^{real}])
   + Query-Specific In-Context CUDAGraph-Native Jacobi-PCG Woodbury Local Ridge & O(d)-Equivariant
     Cross-Row Attention Residual Refiner over memory residuals `\delta G_i = \tilde{G}_i - \bar{V}_\psi^{mem}(z_i)`,
     outputting live state slope `\vec{g}_z(z) = \nabla_z \bar{V}_\psi^{mem}(z) + \delta \vec{g}_z^{ctx}(z; M)`
     and residual action slope `\delta \vec{g}_{a,mem}(z; M)`.

3. Module 3 — Closed-Form PACE Tangent Action Step + CUDAGraph H=3 Smooth Tangent-Physics Rollout:
     \vec{g}_a^{ctx}(z_t) = SoftRMSNorm( \nabla_a \hat{r}_\psi(z_t, a_0) + \gamma V^+ \nabla_a \hat{c}_\psi
                                        + \gamma \hat{c}_\psi B_{eff}(z_t)^T \vec{g}_z(\hat{z}_1)
                                        + S_A \nabla_a A_\psi^{ZB}(z_t, a_0) + \kappa_a \delta \vec{g}_{a,mem} )
     a_t^+ = tanh(u_{\bar\theta}(z_t) + \eta_{eval} \vec{g}_a^{ctx}(z_t))
   Even when `(\psi, \theta)` are 100% FROZEN (`requires_grad=False`), appending new episodes to M
   updates `\delta \vec{g}_z^{ctx}`, `\delta \vec{g}_{a,mem}`, `\Delta f_{ctx}`, and `\Delta B_{ctx}`
   and adapts `a_t^+` immediately in the forward pass!

Controlled Variants:
  - `pace_pfn`:      Full Controllability + Goal Kinematics + Outcome-Metric Representation \Phi_\psi.
  - `pace_raw_obs`:  Representation Knockout #1 — Memory keys & local fitting operate directly in
                     standardized raw observation space \tilde{o}_t (zero learned \Phi_\psi).
  - `pace_kin_only`: Representation Knockout #2 — \Phi_\psi trained ONLY on \Delta o kinematics
                     (zero full-state goal anchor and zero outcome-metric alignment).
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
)
from src.envs.suite import ALL_TASKS, CORE_TASKS, TASK_SPECS, make_env
from src.eval.protocol import RESULTS_ROOT, EvalActor, evaluate_policy, save_run_result


def scale_grad(x: torch.Tensor, factor: float) -> torch.Tensor:
    if factor == 1.0:
        return x
    if factor == 0.0:
        return x.detach()
    return x * factor + x.detach() * (1.0 - factor)


def sphere_project(x: torch.Tensor, radius: float, eps: float = 1e-8) -> torch.Tensor:
    """Project onto hypersphere of radius = sqrt(d) (unit per-coordinate variance)."""
    return x * (radius / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + eps))


def batched_spd_cg_solve(A: torch.Tensor, b: torch.Tensor, iters: int = 8) -> torch.Tensor:
    """
    100% CUDAGraph-native Diagonal-Jacobi Preconditioned Conjugate Gradient solver for batched SPD
    linear systems `A x = b` (`A: [B, N, N]`, `b: [B, N, M]`), running in ~0.18 ms on Tensor Cores
    without MAGMA host memory allocations or CPU-GPU stream syncs.
    """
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


def _grad_norm_tensor(params: List[nn.Parameter]) -> torch.Tensor:
    valid = [torch.linalg.vector_norm(p.grad.detach()) for p in params if p.grad is not None]
    if not valid:
        return torch.zeros(())
    return torch.linalg.vector_norm(torch.stack(valid))


@dataclass(frozen=True)
class PACEConfig:
    algo_name: str = "pace_pfn"  # "pace_pfn" | "pace_raw_obs" | "pace_kin_only"

    # High-throughput CUDAGraph learner schedule (3 unified PACE updates per 32 env steps => ~450-700+ SPS!)
    num_envs: int = 8
    collect_steps_per_env: int = 4  # 32 env steps per chunk
    iters_per_chunk: int = 3
    batch_size: int = 256
    warmup_steps: int = 4_000
    recent_window_per_env: int = 3_500
    reencode_every_chunks: int = 125  # every 4,000 env steps
    fast_query_bank_cap: int = 4_096  # static 2048 Recency + 2048 Frontier GPU query bank
    use_cuda_graph: bool = True

    # Module 1: Task-Adaptive Controllability Representation & Control-Affine Tangent Physics
    history_len: int = 8
    latent_dim: int = 192
    ctx_subspace_dim: int = 88
    sys_dim: int = 32
    sys_hidden: int = 128
    hidden_dim: int = 256
    num_blocks: int = 2
    ensemble_size: int = 2
    wm_horizon: int = 4
    nl_residual_scale: float = 0.25
    unif_weight: float = 0.03
    outcome_weight: float = 0.45
    val_rep_grad_scale: float = 0.35

    # Micro-Safe Scaled SymExp Atoms: v_i = sign(b_i) * 0.03 * (exp(|b_i|) - 1) over 151 bins up to +-25,000
    num_bins: int = 151
    symexp_scale: float = 0.03
    symexp_vmax: float = 25_000.0
    adv_num_bins: int = 65
    adv_bmin: float = -4.0
    adv_bmax: float = 4.0
    adv_scale_min: float = 2e-3
    expectile_val: float = 0.72
    expectile_adv: float = 0.65
    dag_w_1step: float = 0.25
    dag_w_3step: float = 0.45
    dag_w_stitched: float = 0.30

    # Module 2: Stratified Episodic Frontier Memory M (49,152 = 50% Recency + 50% Frontier)
    gamma: float = 0.99
    mem_recency_cap: int = 24_576
    mem_frontier_cap: int = 24_576
    max_frontier_episodes: int = 48  # 48 * 512 = 24,576
    short_hop: int = 8
    coarse_hop: int = 50
    stitch_hops: int = 12
    stitch_k: int = 16
    stitch_cos_min: float = 0.54
    stitch_cos_full: float = 0.74

    # In-Context Joint Local Weighted Ridge + Cross-Row PFN Residual Refiner
    top_k: int = 64
    top_k_rec: int = 36
    top_k_front: int = 28
    kappa_sim: float = 45.0
    beta_opt: float = 0.50
    ridge_lambda0: float = 0.20
    ridge_lambda_rel: float = 0.06
    act_ridge_nu: float = 0.55
    mem_act_grad_blend: float = 0.35
    pfn_residual_scale: float = 0.25
    supp_cos_low: float = 0.45
    supp_cos_high: float = 0.68
    max_std_slope_norm: float = 4.0
    ctx_b_ridge_lambda: float = 1.50
    ctx_b_scale: float = 0.35

    # Module 3: Closed-Form Tangent Action Step + H=3 Smooth Rollout Polish
    eta_eval: float = 0.10
    eta_collect: float = 0.12
    eta_distill: float = 0.25
    rollout_horizon: int = 3
    plan_lambda: float = 0.68
    det_centerline_weight: float = 0.28
    horizon_grad_decay: float = 0.82
    beta_unc: float = 0.18
    slew_penalty: float = 0.010
    distill_weight: float = 0.28
    lcb_min_weight: float = 0.75

    # Staggered Multi-Timescale AR(1) Coherent Exploration & Sublinear Entropy
    ar1_rho_min: float = 0.25
    ar1_rho_max: float = 0.90
    min_expl_std: float = 0.06
    init_alpha: float = 0.012

    # Optimization & Normalization
    lr_world: float = 3e-4
    lr_encoder_scale: float = 0.45
    lr_policy: float = 3e-4
    lr_alpha: float = 3e-4
    weight_decay: float = 1e-4
    ema_tau: float = 0.005
    val_base_ema_tau: float = 0.012
    policy_ema_tau: float = 0.005
    max_grad_norm: float = 6.0
    obs_clip: float = 10.0
    delta_clip: float = 5.0
    eval_episodes: int = 16
    eval_mem_max_keys: int = 3_072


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


class MicroSafeSymExpCategorical(nn.Module):
    r"""
    Micro-Safe Scaled SymExp Categorical Distribution:
      v_i = sign(b_i) * 0.03 * (exp(|b_i|) - 1) over 151 bins up to +-25,000 (v_1 ~= 0.00598).
    """

    def __init__(
        self, num_bins: int = 151, scale: float = 0.03, vmax: float = 25_000.0, smooth_eps: float = 0.0
    ):
        super().__init__()
        assert num_bins % 2 == 1 and num_bins >= 21
        self.num_bins = int(num_bins)
        self.scale = float(scale)
        self.vmax = float(vmax)
        self.smooth_eps = float(smooth_eps)
        self.bmax = math.log1p(self.vmax / self.scale)
        b_grid = torch.linspace(-self.bmax, self.bmax, self.num_bins)
        atoms = torch.sign(b_grid) * self.scale * torch.expm1(torch.abs(b_grid))
        self.register_buffer("b_grid", b_grid)
        self.register_buffer("atom_values", atoms)

    def encode(self, target: torch.Tensor) -> torch.Tensor:
        t_clamped = torch.clamp(target.detach(), self.atom_values[0], self.atom_values[-1])
        b_val = torch.sign(t_clamped) * torch.log1p(torch.abs(t_clamped) / self.scale)
        step = (2.0 * self.bmax) / float(self.num_bins - 1)
        idx_f = (b_val + self.bmax) / step
        lo = torch.clamp(idx_f.floor().long(), 0, self.num_bins - 2)
        hi = lo + 1
        v_lo = self.atom_values[lo]
        v_hi = self.atom_values[hi]
        w_hi = torch.clamp((t_clamped - v_lo) / (v_hi - v_lo + 1e-12), 0.0, 1.0).unsqueeze(-1)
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


class ControllabilityEncoder(nn.Module):
    r"""
    Module 1 Encoder \Phi_\psi(h_t) -> z_t \in \sqrt{d} S^{d-1}.
    Allocates a Bochner Multi-Frequency Fourier + Residual Static-Context Subspace when `has_static_ctx`
    is True (automatically isolating per-episode static goals via isotropic RBF cosine geometry!).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        sys_dim: int,
        hidden_dim: int,
        latent_dim: int,
        num_blocks: int,
        ctx_subspace_dim: int = 64,
        raw_obs_mode: bool = False,
        kin_only_mode: bool = False,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.raw_obs_mode = bool(raw_obs_mode)
        self.kin_only_mode = bool(kin_only_mode)

        if self.raw_obs_mode:
            self.latent_dim = int(obs_dim + 1)
            self.ctx_dim = 0
            self.sphere_radius = math.sqrt(float(self.latent_dim))
            self.obs_scale = 1.0 / math.sqrt(float(max(obs_dim, 1)))
            self.trunk = None
            self.jl_skip = None
            self.proj = None
            self.ctx_fourier = None
            self.ctx_mlp = None
        else:
            self.latent_dim = int(latent_dim)
            raw_ctx = min(int(ctx_subspace_dim), self.latent_dim // 2)
            self.ctx_dim = (raw_ctx // 4) * 4
            self.sphere_radius = math.sqrt(float(self.latent_dim))
            in_dim = 2 * obs_dim + 2 * act_dim + sys_dim
            self.trunk = SimBaTrunk(
                in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False
            )
            self.jl_skip = nn.Linear(in_dim, self.latent_dim, bias=False)
            self.proj = nn.Linear(hidden_dim, self.latent_dim)
            nn.init.orthogonal_(self.jl_skip.weight, gain=0.65)
            nn.init.orthogonal_(self.proj.weight, gain=0.40)
            nn.init.zeros_(self.proj.bias)

            if self.ctx_dim > 0:
                q_dim = self.ctx_dim // 4
                # Fixed orthogonal Bochner-RBF frequencies so different static goals start nearly orthogonal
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
        norm_o: torch.Tensor,
        norm_delta_o: torch.Tensor,
        a_prev1: torch.Tensor,
        a_prev2: torch.Tensor,
        z_sys: torch.Tensor,
        rho_ctx: Optional[torch.Tensor] = None,
        has_static_ctx: bool = False,
    ) -> torch.Tensor:
        if self.raw_obs_mode:
            ones = torch.ones((*norm_o.shape[:-1], 1), dtype=norm_o.dtype, device=norm_o.device)
            raw_hom = torch.cat([norm_o * self.obs_scale, ones], dim=-1)
            return sphere_project(raw_hom, self.sphere_radius)

        assert self.trunk is not None and self.proj is not None and self.jl_skip is not None
        x = torch.cat([norm_o, norm_delta_o, a_prev1, a_prev2, z_sys], dim=-1)
        orig_shape = x.shape[:-1]
        xf = x.reshape(-1, x.shape[-1])
        z_raw = (self.jl_skip(xf) + self.proj(self.trunk(xf))).reshape(*orig_shape, self.latent_dim)

        if (
            has_static_ctx
            and (not self.kin_only_mode)
            and (rho_ctx is not None)
            and self.ctx_dim > 0
            and self.ctx_fourier is not None
            and self.ctx_mlp is not None
        ):
            main_dim = self.latent_dim - self.ctx_dim
            r_main = math.sqrt(float(main_dim))
            r_ctx = math.sqrt(float(self.ctx_dim))
            z_main = sphere_project(z_raw[..., :main_dim], r_main)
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


class TwinZeroBellmanMemoryPotential(nn.Module):
    r"""Zero-Bellman Smooth Realized-Memory Denoiser \bar{V}_{\psi,1,2}^{mem}(z)."""

    def __init__(self, latent_dim: int, hidden_dim: int, num_blocks: int, num_bins: int):
        super().__init__()
        self.v_trunk1 = SimBaTrunk(
            in_dim=latent_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False
        )
        self.v_head1 = nn.Linear(hidden_dim, num_bins)
        self.v_trunk2 = SimBaTrunk(
            in_dim=latent_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False
        )
        self.v_head2 = nn.Linear(hidden_dim, num_bins)

        nn.init.orthogonal_(self.v_head1.weight, gain=0.01)
        nn.init.zeros_(self.v_head1.bias)
        nn.init.orthogonal_(self.v_head2.weight, gain=0.01)
        nn.init.zeros_(self.v_head2.bias)

    def forward_logits(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig = z.shape[:-1]
        zf = z.reshape(-1, z.shape[-1])
        l1 = self.v_head1(self.v_trunk1(zf)).reshape(*orig, -1)
        l2 = self.v_head2(self.v_trunk2(zf)).reshape(*orig, -1)
        return l1, l2


class ControlAffineTangentWorld(nn.Module):
    r"""
    Module 1 Control-Affine Tangent Physics & Zero-Bellman Realized-Memory Potentials:
      \hat{z}_{t+1} = \Pi_{\sqrt{d}S}(z_t + f_\psi(z_t) + B_\psi(z_t) a_t + 0.25 r_{nl}(z_t, a_t))
    """

    def __init__(self, obs_dim: int, act_dim: int, latent_dim: int, cfg: PACEConfig):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.latent_dim = int(latent_dim)
        self.ens = int(cfg.ensemble_size)
        self.sphere_radius = math.sqrt(float(self.latent_dim))
        self.nl_scale = float(cfg.nl_residual_scale)
        self.lcb_min_weight = float(cfg.lcb_min_weight)

        self.rew_dist = MicroSafeSymExpCategorical(
            num_bins=cfg.num_bins,
            scale=cfg.symexp_scale,
            vmax=cfg.symexp_vmax,
            smooth_eps=0.0,
        )
        self.val_dist = MicroSafeSymExpCategorical(
            num_bins=cfg.num_bins,
            scale=cfg.symexp_scale,
            vmax=cfg.symexp_vmax,
            smooth_eps=0.03,
        )
        self.adv_dist = StandardizedLinearHLGauss(
            num_bins=cfg.adv_num_bins,
            bmin=cfg.adv_bmin,
            bmax=cfg.adv_bmax,
        )

        drift_hid = int(cfg.hidden_dim)
        self.drift_in = BatchedEnsembleLinear(self.ens, self.latent_dim, drift_hid, gain=math.sqrt(2.0))
        self.drift_blk1 = BatchedEnsembleSimBaBlock(self.ens, drift_hid)
        self.drift_blk2 = BatchedEnsembleSimBaBlock(self.ens, drift_hid)
        self.drift_norm = EnsembleLayerNorm(self.ens, drift_hid)
        self.drift_head = BatchedEnsembleLinear(self.ens, drift_hid, self.latent_dim, gain=0.08)
        self.b_head = BatchedEnsembleLinear(
            self.ens, drift_hid, self.latent_dim * self.act_dim, gain=0.10
        )

        act_hid = 192
        self.sa_wz = BatchedEnsembleLinear(self.ens, drift_hid, act_hid, gain=1.0)
        self.sa_wa = BatchedEnsembleLinear(self.ens, self.act_dim, act_hid, gain=math.sqrt(2.0), init_bias=0.0)
        self.nl_head = BatchedEnsembleLinear(self.ens, act_hid, self.latent_dim, gain=0.04)
        self.rew_base = BatchedEnsembleLinear(self.ens, drift_hid, cfg.num_bins, gain=0.01)
        self.rew_head = BatchedEnsembleLinear(self.ens, act_hid, cfg.num_bins, gain=0.01)
        self.cont_base = BatchedEnsembleLinear(self.ens, drift_hid, 1, gain=0.10, init_bias=3.0)
        self.cont_head = BatchedEnsembleLinear(self.ens, act_hid, 1, gain=0.10, init_bias=0.0)

        self.kin_decoder = nn.Sequential(
            nn.Linear(self.latent_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, 2 * self.obs_dim),
        )

        self.outcome_linear = nn.Linear(self.latent_dim, 3)
        nn.init.orthogonal_(self.outcome_linear.weight, gain=0.05)
        nn.init.zeros_(self.outcome_linear.bias)

        # Twin Zero-Bellman Smooth Memory Denoisers \bar{V}_{1,2}^{mem}(z)
        self.mem_val = TwinZeroBellmanMemoryPotential(
            latent_dim=self.latent_dim,
            hidden_dim=cfg.hidden_dim,
            num_blocks=cfg.num_blocks,
            num_bins=cfg.num_bins,
        )
        # Twin Zero-Bellman 65-Bin Dynamic-Scale Action-Outcome Advantage Heads A_{1,2}^{ZB}(z, a)
        za_dim = self.latent_dim + self.act_dim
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

    def conservative_mem_value(self, z: torch.Tensor) -> torch.Tensor:
        l1, l2 = self.mem_val.forward_logits(z)
        v1 = self.val_dist.decode(l1)
        v2 = self.val_dist.decode(l2)
        wm = self.lcb_min_weight
        return wm * torch.minimum(v1, v2) + (1.0 - wm) * 0.5 * (v1 + v2)

    def mean_mem_value(self, z: torch.Tensor) -> torch.Tensor:
        l1, l2 = self.mem_val.forward_logits(z)
        return 0.5 * (self.val_dist.decode(l1) + self.val_dist.decode(l2))

    def conservative_dueling_zb(
        self, z: torch.Tensor, act: torch.Tensor, adv_scale_sa: torch.Tensor
    ) -> torch.Tensor:
        orig = z.shape[:-1]
        zf = z.reshape(-1, self.latent_dim)
        af = act.reshape(-1, self.act_dim)
        vl1, vl2 = self.mem_val.forward_logits(zf)
        v1 = self.val_dist.decode(vl1)
        v2 = self.val_dist.decode(vl2)
        za = torch.cat([zf, af], dim=-1)
        a1 = self.adv_dist.decode_standardized(self.a_head1(self.a_trunk1(za)))
        a2 = self.adv_dist.decode_standardized(self.a_head2(self.a_trunk2(za)))
        sa = adv_scale_sa.detach()
        u1 = v1 + sa * a1
        u2 = v2 + sa * a2
        wm = self.lcb_min_weight
        return (wm * torch.minimum(u1, u2) + (1.0 - wm) * 0.5 * (u1 + u2)).reshape(*orig)

    def mem_value_and_state_grad(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            z_probe = z.detach().requires_grad_(True)
            v_cons = self.conservative_mem_value(z_probe)
            g_v = torch.autograd.grad(v_cons.sum(), z_probe, create_graph=False)[0].detach()
        d_inv = 1.0 / float(self.latent_dim)
        rad = (torch.sum(g_v * z.detach(), dim=-1, keepdim=True) * d_inv) * z.detach()
        return v_cons.detach(), (g_v - rad)

    def zb_adv_action_grad(self, z: torch.Tensor, act: torch.Tensor, adv_scale_sa: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            a_probe = act.detach().requires_grad_(True)
            za = torch.cat([z.detach(), a_probe], dim=-1)
            a1 = self.adv_dist.decode_standardized(self.a_head1(self.a_trunk1(za)))
            a2 = self.adv_dist.decode_standardized(self.a_head2(self.a_trunk2(za)))
            wm = self.lcb_min_weight
            a_cons = wm * torch.minimum(a1, a2) + (1.0 - wm) * 0.5 * (a1 + a2)
            g_a = torch.autograd.grad((adv_scale_sa.detach() * a_cons).sum(), a_probe, create_graph=False)[0].detach()
        return g_a

    def _encode_state_trunk(self, z_ens: torch.Tensor) -> torch.Tensor:
        return self.drift_norm(self.drift_blk2(self.drift_blk1(self.drift_in(z_ens))))

    def compute_ensemble_drift_and_b(self, z_ens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hz = self._encode_state_trunk(z_ens)
        f_drift = self.drift_head(hz)
        b_mat = self.b_head(hz).reshape(
            self.ens, z_ens.shape[1], self.latent_dim, self.act_dim
        ) / math.sqrt(float(self.act_dim))
        return f_drift, b_mat

    def compute_mean_control_matrix(self, z: torch.Tensor) -> torch.Tensor:
        z_ens = z.reshape(1, -1, self.latent_dim).expand(self.ens, -1, -1)
        _, b_mat = self.compute_ensemble_drift_and_b(z_ens)
        return b_mat.mean(dim=0)

    def step_ensemble(
        self, z: torch.Tensor, act: torch.Tensor, return_affine: bool = False
    ):
        z_e = z.unsqueeze(0).expand(self.ens, -1, -1) if z.ndim == 2 else z
        a_e = act.unsqueeze(0).expand(self.ens, -1, -1) if act.ndim == 2 else act

        hz = self._encode_state_trunk(z_e)
        f_drift = self.drift_head(hz)
        b_mat = self.b_head(hz).reshape(
            self.ens, z_e.shape[1], self.latent_dim, self.act_dim
        ) / math.sqrt(float(self.act_dim))
        b_act = torch.einsum("enda,ena->end", b_mat, a_e)
        z_aff_raw = z_e + f_drift + b_act

        m_pre = self.sa_wz(hz) + self.sa_wa(a_e)
        h_sa = F.silu(m_pre)
        r_nl = self.nl_head(h_sa)
        hat_z_next = sphere_project(z_aff_raw + self.nl_scale * r_nl, self.sphere_radius)
        rew_logits = self.rew_base(hz) + self.rew_head(h_sa)
        cont_logits = (self.cont_base(hz) + self.cont_head(h_sa)).squeeze(-1)

        if return_affine:
            hat_z_aff = sphere_project(z_aff_raw, self.sphere_radius)
            return hat_z_next, hat_z_aff, r_nl, rew_logits, cont_logits, b_mat.mean(dim=0)
        return hat_z_next, rew_logits, cont_logits

    @torch.no_grad()
    def forward_step_with_cache(self, z: torch.Tensor, act: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_e = z.unsqueeze(0).expand(self.ens, -1, -1)
        a_e = act.unsqueeze(0).expand(self.ens, -1, -1)
        hz = self._encode_state_trunk(z_e)
        f_drift = self.drift_head(hz)
        b_mat = self.b_head(hz).reshape(
            self.ens, z_e.shape[1], self.latent_dim, self.act_dim
        ) / math.sqrt(float(self.act_dim))
        b_act = torch.einsum("enda,ena->end", b_mat, a_e)

        m_pre = self.sa_wz(hz) + self.sa_wa(a_e)
        sig_m = torch.sigmoid(m_pre)
        h_sa = m_pre * sig_m
        silu_prime = sig_m * (1.0 + m_pre * (1.0 - sig_m))

        r_nl = self.nl_head(h_sa)
        hat_z1_ens = sphere_project(z_e + f_drift + b_act + self.nl_scale * r_nl, self.sphere_radius)
        rew_logits = self.rew_base(hz) + self.rew_head(h_sa)
        cont_logits = (self.cont_base(hz) + self.cont_head(h_sa)).squeeze(-1)

        rew_probs = F.softmax(rew_logits, dim=-1)
        r_ens = torch.sum(rew_probs * self.rew_dist.atom_values, dim=-1)
        c_ens = torch.sigmoid(cont_logits)

        return {
            "f_drift_mean": f_drift.mean(dim=0),
            "b_psi": b_mat.mean(dim=0),
            "hat_z1_ens": hat_z1_ens,
            "hat_z1": sphere_project(hat_z1_ens.mean(dim=0), self.sphere_radius),
            "unc_1": hat_z1_ens.var(dim=0, unbiased=False).mean(dim=-1),
            "rew_probs": rew_probs,
            "r_ens": r_ens,
            "r_0": r_ens.mean(dim=0),
            "c_ens": c_ens,
            "c_0": c_ens.mean(dim=0),
            "silu_prime": silu_prime,
        }

    @torch.no_grad()
    def analytical_rc_action_grad(
        self, cache: Dict[str, torch.Tensor], gamma_v_pos: torch.Tensor
    ) -> torch.Tensor:
        dl_r = cache["rew_probs"] * (
            self.rew_dist.atom_values.view(1, 1, -1) - cache["r_ens"].unsqueeze(-1)
        )
        dh_r = torch.bmm(dl_r, self.rew_head.weight.transpose(1, 2))
        c_e = cache["c_ens"]
        dl_c = (gamma_v_pos.unsqueeze(0) * c_e * (1.0 - c_e)).unsqueeze(-1)
        dh_c = torch.bmm(dl_c, self.cont_head.weight.transpose(1, 2))
        dm = (dh_r + dh_c) * cache["silu_prime"]
        da_ens = torch.bmm(dm, self.sa_wa.weight.transpose(1, 2))
        return da_ens.mean(dim=0)

    def decode_kinematics(self, z: torch.Tensor) -> torch.Tensor:
        orig_shape = z.shape[:-1]
        zf = z.reshape(-1, self.latent_dim)
        return self.kin_decoder(zf).reshape(*orig_shape, 2 * self.obs_dim)


class PFNSlopeRefiner(nn.Module):
    r"""O(d)-Equivariant In-Context Cross-Row Geometric Kernel-Attention Residual Refiner."""

    def __init__(self, hidden_dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_dim // self.num_heads

        self.row_in = nn.Sequential(
            nn.Linear(6, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.qkv = nn.Linear(self.hidden_dim, 3 * self.hidden_dim)
        self.gram_scales = nn.Parameter(torch.full((1, self.num_heads, 1, 1), 0.5))
        self.attn_out = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.norm2 = nn.LayerNorm(self.hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
        )
        self.dual_head = nn.Linear(self.hidden_dim, 1)
        nn.init.zeros_(self.dual_head.weight)
        nn.init.zeros_(self.dual_head.bias)

    def forward(
        self,
        row_feats: torch.Tensor,
        gram_norm: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        B, K, _ = row_feats.shape
        h = self.row_in(row_feats)
        qkv = self.qkv(h).reshape(B, K, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn_bias = self.gram_scales * gram_norm.unsqueeze(1)
        attn_h = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        h = h + self.attn_out(attn_h.transpose(1, 2).reshape(B, K, self.hidden_dim))
        h = h + self.ffn(self.norm2(h))
        raw_alpha = torch.tanh(self.dual_head(h).squeeze(-1)) * weights
        return raw_alpha - raw_alpha.mean(dim=-1, keepdim=True)


class AmortizedPriorPolicy(nn.Module):
    r"""Module 3 Amortized Base Prior u_\theta(z_t) = W_{lin} z_t + W_{res} SimBaTrunk(z_t)."""

    LOG_STD_MIN = -5.5
    LOG_STD_MAX = 0.50

    def __init__(self, latent_dim: int, act_dim: int, hidden_dim: int = 256, num_blocks: int = 2):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.act_dim = int(act_dim)
        self.fc_lin = nn.Linear(self.latent_dim, self.act_dim)
        self.trunk = SimBaTrunk(
            in_dim=self.latent_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False
        )
        self.fc_res = nn.Linear(hidden_dim, self.act_dim)
        self.fc_log_std = nn.Linear(hidden_dim, self.act_dim)

        nn.init.orthogonal_(self.fc_lin.weight, gain=0.02)
        nn.init.zeros_(self.fc_lin.bias)
        nn.init.orthogonal_(self.fc_res.weight, gain=0.01)
        nn.init.zeros_(self.fc_res.bias)
        nn.init.orthogonal_(self.fc_log_std.weight, gain=0.01)
        nn.init.constant_(self.fc_log_std.bias, -0.35)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = z.shape[:-1]
        zf = z.reshape(-1, self.latent_dim)
        h = self.trunk(zf)
        u = (self.fc_lin(zf) + self.fc_res(h)).reshape(*orig_shape, self.act_dim)
        log_std = torch.clamp(self.fc_log_std(h), self.LOG_STD_MIN, self.LOG_STD_MAX).reshape(
            *orig_shape, self.act_dim
        )
        return u, log_std

    def sample_action_and_mode(
        self, z: torch.Tensor, custom_noise: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u_mean, log_std = self.forward(z)
        std = log_std.exp()
        eps = torch.randn_like(u_mean) if custom_noise is None else custom_noise
        u_samp = u_mean + std * eps
        a_samp = torch.tanh(u_samp)
        a_mode = torch.tanh(u_mean)
        log_prob_u = -0.5 * (eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det_jac = 2.0 * (math.log(2.0) - u_samp - F.softplus(-2.0 * u_samp))
        mean_log_prob = (log_prob_u - log_det_jac).mean(dim=-1)
        return a_samp, a_mode, u_mean, mean_log_prob, log_std


@dataclass
class FrontierEpisodeRecord:
    ep_return: float
    ep_id: int
    slot_start: int
    slot_count: int


class StratifiedFrontierMemoryStore:
    r"""
    Module 2 Live GPU Trajectory Buffer + Stratified Episodic Frontier Memory M (M = 49,152)
    with Grid-Resident 2-Hop Stitched Realized Returns & Static GPU Query Bank for CUDAGraph Replay.
    """

    def __init__(
        self,
        num_envs: int,
        cap_per_env: int,
        obs_dim: int,
        act_dim: int,
        latent_dim: int,
        cfg: PACEConfig,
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
        self.stitched_ret = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.term = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.expl_dev = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.ep_start = torch.zeros((self.num_envs, self.cap), dtype=torch.long, device=device)
        self.ep_end = torch.full((self.num_envs, self.cap), 999_999_999, dtype=torch.long, device=device)
        self.ep_completed = torch.zeros((self.num_envs, self.cap), dtype=torch.bool, device=device)
        self.ep_id_grid = torch.full((self.num_envs, self.cap), -1, dtype=torch.long, device=device)

        self.ptr = 0
        self.num_episodes = 0
        self.cur_ep_start = np.zeros((self.num_envs,), dtype=np.int64)
        self.cur_ep_id = np.arange(self.num_envs, dtype=np.int64)
        self.next_ep_id = int(self.num_envs)

        # Static 0-D GPU pointer scalars for CUDAGraph-safe sampling
        self.ptr_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.max_ptr_gpu = torch.zeros((), dtype=torch.long, device=device)
        self.rec_lo_f64_gpu = torch.zeros((), dtype=torch.float64, device=device)
        self.rec_span_f64_gpu = torch.ones((), dtype=torch.float64, device=device)

        max_h = max(cfg.wm_horizon, cfg.short_hop, cfg.coarse_hop, 2048)
        self.gamma_pows = self.gamma ** torch.arange(max_h + 1, dtype=torch.float32, device=device)
        self.zero_act = torch.zeros((1, 1, self.act_dim), dtype=torch.float32, device=device)

        self.obs_mean = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
        self.obs_inv_std = torch.ones((obs_dim,), dtype=torch.float32, device=device)
        self.delta_inv_std = torch.ones((obs_dim,), dtype=torch.float32, device=device)
        self.rho_ctx = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
        self.has_static_ctx: bool = False
        self.ctx_locked: bool = False
        self.detected_ctx_count: float = 0.0
        self.obs_clip = float(cfg.obs_clip)
        self.delta_clip = float(cfg.delta_clip)

        self.rec_cap = int(cfg.mem_recency_cap)
        self.max_frontier_episodes = max(4, int(cfg.max_frontier_episodes))
        self.frontier_block_size = max(1, int(cfg.mem_frontier_cap) // self.max_frontier_episodes)
        self.frontier_cap = self.frontier_block_size * self.max_frontier_episodes
        self.mem_cap = self.rec_cap + self.frontier_cap

        self.mem_env_idx = torch.zeros((self.mem_cap,), dtype=torch.long, device=device)
        self.mem_t_idx = torch.zeros((self.mem_cap,), dtype=torch.long, device=device)
        self.mem_ep_end = torch.zeros((self.mem_cap,), dtype=torch.long, device=device)
        self.mem_ep_id = torch.full((self.mem_cap,), -1, dtype=torch.long, device=device)

        self.mem_z = torch.zeros((self.mem_cap, self.latent_dim), dtype=torch.float32, device=device)
        self.mem_dz = torch.zeros((self.mem_cap, self.latent_dim), dtype=torch.float32, device=device)
        self.mem_z20 = torch.zeros((self.mem_cap, self.latent_dim), dtype=torch.float32, device=device)
        self.mem_z50 = torch.zeros((self.mem_cap, self.latent_dim), dtype=torch.float32, device=device)
        self.mem_act = torch.zeros((self.mem_cap, self.act_dim), dtype=torch.float32, device=device)

        self.mem_r20 = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_disc20 = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_r50 = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_disc50 = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_expl50 = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)

        self.mem_g_real = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_g_tilde = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_dg_resid = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_slot_valid = torch.zeros((self.mem_cap,), dtype=torch.bool, device=device)

        # Fixed-shape GPU Query Bank & Rank-Balanced Anchor Pool for zero-branch CUDAGraph execution!
        self.qbank_half = max(512, int(cfg.fast_query_bank_cap) // 2)
        self.qbank_cap = 2 * self.qbank_half
        self.qbank_z = torch.zeros((self.qbank_cap, self.latent_dim), dtype=torch.float32, device=device)
        self.qbank_dz = torch.zeros((self.qbank_cap, self.latent_dim), dtype=torch.float32, device=device)
        self.qbank_a = torch.zeros((self.qbank_cap, self.act_dim), dtype=torch.float32, device=device)
        self.qbank_g = torch.zeros((self.qbank_cap,), dtype=torch.float32, device=device)
        self.qbank_dg = torch.zeros((self.qbank_cap,), dtype=torch.float32, device=device)
        self.qbank_e = torch.zeros((self.qbank_cap,), dtype=torch.long, device=device)
        self.qbank_t = torch.zeros((self.qbank_cap,), dtype=torch.long, device=device)
        self.qbank_ep = torch.full((self.qbank_cap,), -1, dtype=torch.long, device=device)
        self.qbank_ret_std = torch.ones((), dtype=torch.float32, device=device)
        self.qbank_resid_std = torch.full((), 0.1, dtype=torch.float32, device=device)

        self.anchor_cap = 4096
        self.anchor_e = torch.zeros((self.anchor_cap,), dtype=torch.long, device=device)
        self.anchor_t = torch.zeros((self.anchor_cap,), dtype=torch.long, device=device)

        self.rec_ptr = 0
        self.rec_size = 0
        self.frontier_records: List[FrontierEpisodeRecord] = []
        self._cache_dirty = True
        self._cached_views: Optional[Dict[str, torch.Tensor]] = None

    def _sync_gpu_ptrs(self) -> None:
        p = max(self.ptr, 1)
        rec_lo = max(0, p - int(self.cfg.recent_window_per_env))
        self.ptr_f64_gpu.fill_(float(p))
        self.max_ptr_gpu.fill_(p - 1)
        self.rec_lo_f64_gpu.fill_(float(rec_lo))
        self.rec_span_f64_gpu.fill_(float(max(1, p - rec_lo)))

    def clear_memory_only(self) -> None:
        self.mem_slot_valid.zero_()
        self.rec_ptr = 0
        self.rec_size = 0
        self.frontier_records.clear()
        self._cache_dirty = True
        self._cached_views = None

    def sync_normalization(
        self, obs_rms: RunningMeanStd, delta_rms: ZeroCenteredRMS, obs_clip: float, delta_clip: float
    ) -> None:
        self.obs_clip = float(obs_clip)
        self.delta_clip = float(delta_clip)
        self.obs_mean.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=self.device))
        self.obs_inv_std.copy_(
            torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=self.device) + 1e-8)
        )
        self.delta_inv_std.copy_(
            torch.rsqrt(torch.as_tensor(delta_rms.sq_mean, dtype=torch.float32, device=self.device) + 1e-6)
        )
        if obs_rms.count > 256.0 and hasattr(delta_rms, "raw_sq_mean"):
            var_np = np.maximum(obs_rms.var, 1e-12)
            raw_sq_np = np.maximum(delta_rms.raw_sq_mean, 1e-14)
            log_ratio = np.log(var_np / (raw_sq_np + 1e-13))
            # Strictly true within-episode constants (delta_o == 0 to float32 precision, across-episode var > 2e-5)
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
    def encode_windows(
        self,
        win_obs: torch.Tensor,
        win_act: torch.Tensor,
        sysid_targ: CausalSysIDEncoder,
        state_targ: ControllabilityEncoder,
    ) -> torch.Tensor:
        no = self.norm_obs(win_obs)
        if state_targ.raw_obs_mode:
            dummy = torch.empty((no.shape[0], 0), dtype=no.dtype, device=no.device)
            return state_targ(no[:, -1], dummy, dummy, dummy, dummy)
        nd = self.norm_delta(win_obs[:, 1:] - win_obs[:, :-1])
        z_sys = sysid_targ.forward_single(nd, win_act)
        a_prev1 = win_act[:, -1]
        a_prev2 = win_act[:, -2] if win_act.shape[1] >= 2 else torch.zeros_like(a_prev1)
        return state_targ(
            no[:, -1],
            nd[:, -1],
            a_prev1,
            a_prev2,
            z_sys,
            rho_ctx=self.rho_ctx,
            has_static_ctx=self.has_static_ctx,
        )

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

    @torch.no_grad()
    def refresh_memory_residuals(
        self, world: ControlAffineTangentWorld, slots: Optional[torch.Tensor] = None, chunk_batch: int = 4096
    ) -> None:
        if slots is None:
            slots = self._active_slot_indices()
        N = int(slots.shape[0])
        if N == 0:
            return
        for st in range(0, N, chunk_batch):
            sub = slots[st : min(st + chunk_batch, N)]
            v_prior = world.mean_mem_value(self.mem_z[sub])
            self.mem_dg_resid[sub] = self.mem_g_tilde[sub] - v_prior
        self._cache_dirty = True
        self.get_active_memory_views()

    @torch.no_grad()
    def seed_initial_live_segments_if_empty(
        self,
        sysid_targ: CausalSysIDEncoder,
        state_targ: ControllabilityEncoder,
        world: Optional[ControlAffineTangentWorld] = None,
    ) -> None:
        if self.mem_size > 0 or self.ptr < self.cfg.coarse_hop + 16:
            return
        e_end = self.ptr - 1
        for i in range(self.num_envs):
            s_i = int(self.cur_ep_start[i])
            if (e_end - s_i + 1) >= self.cfg.coarse_hop + 8:
                self._ingest_completed_episode(
                    env_i=i,
                    s_i=s_i,
                    e_i=e_end,
                    ep_id=int(self.cur_ep_id[i]),
                    raw_ep_ret=float(self.raw_rew[i, s_i : e_end + 1].sum().item()),
                    ended_by_failure=False,
                    sysid_targ=sysid_targ,
                    state_targ=state_targ,
                    world=world,
                    allow_frontier=False,
                    mark_grid_completed=False,
                )
        self.recompute_stitched_targets(world=world)
        self.get_active_memory_views()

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
        state_targ: ControllabilityEncoder,
        world: Optional[ControlAffineTangentWorld] = None,
        insert_to_memory: bool = True,
    ) -> List[float]:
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
        completed_returns: List[float] = []
        any_ingested = False

        for i in range(self.num_envs):
            if done[i]:
                s_i = int(self.cur_ep_start[i])
                eid_num = int(self.cur_ep_id[i])
                T = p - s_i + 1
                self.ep_end[i, s_i : p + 1] = p
                self.ep_completed[i, s_i : p + 1] = True
                self.num_episodes += 1

                raw_ep_ret = float(self.raw_rew[i, s_i : p + 1].sum().item())
                completed_returns.append(raw_ep_ret)
                ended_by_failure = bool(term[i] > 0.5)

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

                if insert_to_memory:
                    self._ingest_completed_episode(
                        env_i=i,
                        s_i=s_i,
                        e_i=p,
                        ep_id=eid_num,
                        raw_ep_ret=raw_ep_ret,
                        ended_by_failure=ended_by_failure,
                        sysid_targ=sysid_targ,
                        state_targ=state_targ,
                        world=world,
                        allow_frontier=True,
                        mark_grid_completed=True,
                    )
                    any_ingested = True

                self.cur_ep_start[i] = p + 1
                self.cur_ep_id[i] = self.next_ep_id
                self.next_ep_id += 1

        if any_ingested:
            self.get_active_memory_views()

        return completed_returns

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
        state_targ: ControllabilityEncoder,
        world: Optional[ControlAffineTangentWorld] = None,
        allow_frontier: bool = True,
        mark_grid_completed: bool = True,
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
        all_z_ep = self.encode_windows(
            torch.cat([w_obs, term_obs], dim=0),
            torch.cat([w_act, term_act], dim=0),
            sysid_targ,
            state_targ,
        )
        z_ep = all_z_ep[:T]
        dz_ep = all_z_ep[1:] - all_z_ep[:T]

        idx_local = torch.arange(T, dtype=torch.long, device=self.device)
        z20_ep = all_z_ep[torch.clamp(idx_local + self.cfg.short_hop, max=T)]
        z50_ep = all_z_ep[torch.clamp(idx_local + self.cfg.coarse_hop, max=T)]

        r20, disc20, _ = self._compute_episode_segments(env_i, t_coords, e_i, self.cfg.short_hop)
        r50, disc50, expl50 = self._compute_episode_segments(env_i, t_coords, e_i, self.cfg.coarse_hop)
        acts_ep = self.act[env_i, s_i : e_i + 1]

        g_tilde_ep = self._stitch_query_episode(
            ep_id, g_real, z20_ep, z50_ep, r20, disc20, r50, disc50, expl50
        )
        if mark_grid_completed:
            self.stitched_ret[env_i, s_i : e_i + 1] = g_tilde_ep

        if world is not None:
            dg_resid_ep = g_tilde_ep - world.mean_mem_value(z_ep)
        else:
            dg_resid_ep = g_tilde_ep.clone()

        self._insert_recency(
            e_coords, t_coords, ep_end_vec, ep_id, z_ep, dz_ep, z20_ep, z50_ep,
            acts_ep, r20, disc20, r50, disc50, expl50, g_real, g_tilde_ep, dg_resid_ep,
        )
        if allow_frontier:
            self._maybe_insert_frontier(
                raw_ep_ret, ep_id, e_coords, t_coords, ep_end_vec, z_ep, dz_ep, z20_ep, z50_ep,
                acts_ep, r20, disc20, r50, disc50, expl50, g_real, g_tilde_ep, dg_resid_ep,
            )
        self._cache_dirty = True
        if self.num_envs == 1 and self.mem_size <= 22_000:
            self.recompute_stitched_targets(world=world)

    def _compute_episode_segments(
        self, env_i: int, t_coords: torch.Tensor, e_i: int, horizon_n: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        offs = torch.arange(horizon_n, dtype=torch.long, device=self.device)
        q_grid = t_coords[:, None] + offs[None, :]
        valid = q_grid <= e_i
        q_clamped = torch.clamp(q_grid, max=e_i)
        rews = torch.where(valid, self.rew[env_i, q_clamped], 0.0)
        r_seg = torch.matmul(rews, self.gamma_pows[:horizon_n])

        last_q = torch.clamp(t_coords + (horizon_n - 1), max=e_i)
        steps_taken = last_q - t_coords + 1
        alive_after = 1.0 - self.term[env_i, last_q]
        disc_seg = self.gamma_pows[steps_taken] * alive_after

        if horizon_n > 1:
            devs = torch.where(valid[:, 1:], self.expl_dev[env_i, q_clamped[:, 1:]], 0.0)
            cum_expl = devs.sum(dim=-1)
        else:
            cum_expl = torch.zeros_like(r_seg)
        return r_seg, disc_seg, cum_expl

    @torch.no_grad()
    def _stitch_query_episode(
        self,
        ep_id: int,
        g_real: torch.Tensor,
        z20: torch.Tensor,
        z50: torch.Tensor,
        r20: torch.Tensor,
        d20: torch.Tensor,
        r50: torch.Tensor,
        d50: torch.Tensor,
        expl50: torch.Tensor,
    ) -> torch.Tensor:
        if self.mem_size < 64:
            return g_real.clone()
        views = self.get_active_memory_views()
        ref_z = views["fast_all_z"]
        ref_g = views["fast_all_g"]
        ref_ep = views["fast_all_ep"]
        ref_expl = views["fast_all_expl"]
        N_ref = int(ref_z.shape[0])
        if N_ref < 32:
            return g_real.clone()

        denom50 = max(1.0 - (self.gamma ** self.cfg.coarse_hop), 1e-4)
        g_phys_bound = 1.25 * torch.maximum(r50.max(), views["max_r50_real"]) / denom50
        g_max = torch.maximum(torch.maximum(g_real.max(), views["max_g_real"]), g_phys_bound)
        g_std = views["ret_std"]
        d_inv = 1.0 / float(self.latent_dim)
        K_s = min(int(self.cfg.stitch_k), N_ref)
        K_pre = min(K_s + 16, N_ref)

        def _eval_hop(qz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            sims = (qz @ ref_z.T) * d_inv
            ps, pi = torch.topk(sims, k=K_pre, dim=-1)
            ms = ps.masked_fill(ref_ep[pi] == ep_id, -2.0)
            has_c = ms.max(dim=-1).values > -1.5
            ts, pos = torch.topk(ms, k=K_s, dim=-1)
            ti = torch.gather(pi, dim=1, index=pos)
            nb_g = ref_g[ti]
            nb_ex = ref_expl[ti]
            sm = ts[:, 0:1]
            ws = F.softmax(self.cfg.kappa_sim * (ts - sm), dim=-1)
            mu = torch.sum(ws * nb_g, dim=-1, keepdim=True)
            sig = torch.sqrt(torch.sum(ws * (nb_g - mu).pow(2), dim=-1, keepdim=True) + 1e-6) + 0.05 * g_std
            sg = torch.clamp((nb_g - mu) / (sig + 1e-5), -2.5, 2.5)
            w = F.softmax(self.cfg.kappa_sim * (ts - sm) + 0.30 * sg - 0.80 * nb_ex, dim=-1)
            vm = torch.sum(w * nb_g, dim=-1)
            vs = torch.sqrt(torch.sum(w * (nb_g - vm.unsqueeze(1)).pow(2), dim=-1) + 1e-6)
            v_safe = vm - 0.15 * vs
            s4 = ts[:, : min(4, K_s)].mean(dim=-1)
            cf = torch.clamp(
                (s4 - self.cfg.stitch_cos_min) / max(self.cfg.stitch_cos_full - self.cfg.stitch_cos_min, 1e-4),
                0.0,
                1.0,
            ).pow(2)
            return v_safe, torch.where(has_c, cf, torch.zeros_like(cf))

        v50, c50 = _eval_hop(z50)
        g50 = g_real + c50 * F.relu(r50 + d50 * v50 - g_real)
        v20, c20 = _eval_hop(z20)
        g20 = g_real + (0.90 * c20) * F.relu(r20 + d20 * v20 - g_real)
        return torch.clamp(torch.maximum(g50, g20), max=g_max)

    def _write_slots(
        self,
        sl: slice,
        e_c: torch.Tensor,
        t_c: torch.Tensor,
        end_c: torch.Tensor,
        ep_id: int,
        z: torch.Tensor,
        dz: torch.Tensor,
        z20: torch.Tensor,
        z50: torch.Tensor,
        act: torch.Tensor,
        r20: torch.Tensor,
        disc20: torch.Tensor,
        r50: torch.Tensor,
        disc50: torch.Tensor,
        expl50: torch.Tensor,
        g_real: torch.Tensor,
        g_tilde: torch.Tensor,
        dg_resid: torch.Tensor,
    ) -> None:
        self.mem_env_idx[sl] = e_c
        self.mem_t_idx[sl] = t_c
        self.mem_ep_end[sl] = end_c
        self.mem_ep_id[sl] = ep_id
        self.mem_z[sl] = z
        self.mem_dz[sl] = dz
        self.mem_z20[sl] = z20
        self.mem_z50[sl] = z50
        self.mem_act[sl] = act
        self.mem_r20[sl] = r20
        self.mem_disc20[sl] = disc20
        self.mem_r50[sl] = r50
        self.mem_disc50[sl] = disc50
        self.mem_expl50[sl] = expl50
        self.mem_g_real[sl] = g_real
        self.mem_g_tilde[sl] = g_tilde
        self.mem_dg_resid[sl] = dg_resid
        self.mem_slot_valid[sl] = True

    def _insert_recency(
        self,
        e_c: torch.Tensor,
        t_c: torch.Tensor,
        end_c: torch.Tensor,
        ep_id: int,
        z: torch.Tensor,
        dz: torch.Tensor,
        z20: torch.Tensor,
        z50: torch.Tensor,
        act: torch.Tensor,
        r20: torch.Tensor,
        disc20: torch.Tensor,
        r50: torch.Tensor,
        disc50: torch.Tensor,
        expl50: torch.Tensor,
        g_real: torch.Tensor,
        g_tilde: torch.Tensor,
        dg_resid: torch.Tensor,
    ) -> None:
        n = int(t_c.shape[0])
        if n > self.rec_cap:
            e_c, t_c, end_c = e_c[-self.rec_cap :], t_c[-self.rec_cap :], end_c[-self.rec_cap :]
            z, dz, z20, z50 = (
                z[-self.rec_cap :],
                dz[-self.rec_cap :],
                z20[-self.rec_cap :],
                z50[-self.rec_cap :],
            )
            act = act[-self.rec_cap :]
            r20, disc20 = r20[-self.rec_cap :], disc20[-self.rec_cap :]
            r50, disc50, expl50 = r50[-self.rec_cap :], disc50[-self.rec_cap :], expl50[-self.rec_cap :]
            g_real, g_tilde, dg_resid = (
                g_real[-self.rec_cap :],
                g_tilde[-self.rec_cap :],
                dg_resid[-self.rec_cap :],
            )
            n = self.rec_cap

        ptr = self.rec_ptr
        end = ptr + n
        if end <= self.rec_cap:
            self._write_slots(
                slice(ptr, end), e_c, t_c, end_c, ep_id, z, dz, z20, z50,
                act, r20, disc20, r50, disc50, expl50, g_real, g_tilde, dg_resid,
            )
        else:
            f = self.rec_cap - ptr
            self._write_slots(
                slice(ptr, self.rec_cap), e_c[:f], t_c[:f], end_c[:f], ep_id, z[:f], dz[:f],
                z20[:f], z50[:f], act[:f], r20[:f], disc20[:f], r50[:f], disc50[:f], expl50[:f],
                g_real[:f], g_tilde[:f], dg_resid[:f],
            )
            rem = n - f
            self._write_slots(
                slice(0, rem), e_c[f:], t_c[f:], end_c[f:], ep_id, z[f:], dz[f:],
                z20[f:], z50[f:], act[f:], r20[f:], disc20[f:], r50[f:], disc50[f:], expl50[f:],
                g_real[f:], g_tilde[f:], dg_resid[f:],
            )
        self.rec_ptr = end % self.rec_cap
        self.rec_size = min(self.rec_size + n, self.rec_cap)

    def _maybe_insert_frontier(
        self,
        ep_ret: float,
        ep_id: int,
        e_c: torch.Tensor,
        t_c: torch.Tensor,
        end_c: torch.Tensor,
        z: torch.Tensor,
        dz: torch.Tensor,
        z20: torch.Tensor,
        z50: torch.Tensor,
        act: torch.Tensor,
        r20: torch.Tensor,
        disc20: torch.Tensor,
        r50: torch.Tensor,
        disc50: torch.Tensor,
        expl50: torch.Tensor,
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
                range(len(self.frontier_records)), key=lambda i: self.frontier_records[i].ep_return
            )
            if ep_ret <= self.frontier_records[worst_pos].ep_return:
                return
            slot_start = self.frontier_records[worst_pos].slot_start
            replace_pos = worst_pos

        T = int(t_c.shape[0])
        if T <= B_blk:
            sel = torch.arange(T, dtype=torch.long, device=self.device)
        else:
            sel = torch.linspace(0, T - 1, B_blk, device=self.device).long()
        cnt = int(sel.shape[0])
        self.mem_slot_valid[slot_start : slot_start + B_blk] = False
        self._write_slots(
            slice(slot_start, slot_start + cnt),
            e_c[sel], t_c[sel], end_c[sel], ep_id,
            z[sel], dz[sel], z20[sel], z50[sel], act[sel],
            r20[sel], disc20[sel], r50[sel], disc50[sel], expl50[sel],
            g_real[sel], g_tilde[sel], dg_resid[sel],
        )
        rec = FrontierEpisodeRecord(ep_return=ep_ret, ep_id=ep_id, slot_start=slot_start, slot_count=cnt)
        if replace_pos is None:
            self.frontier_records.append(rec)
        else:
            self.frontier_records[replace_pos] = rec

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
        if len(self.frontier_records) > 0:
            for r in self.frontier_records:
                parts.append(
                    torch.arange(r.slot_start, r.slot_start + r.slot_count, dtype=torch.long, device=self.device)
                )
        if not parts:
            return torch.empty((0,), dtype=torch.long, device=self.device)
        return torch.cat(parts, dim=0)

    @torch.no_grad()
    def recompute_stitched_targets(
        self, world: Optional[ControlAffineTangentWorld] = None, chunk_batch: int = 4096
    ) -> None:
        slots = self._active_slot_indices()
        N = int(slots.shape[0])
        if N < 64:
            if N > 0:
                self.mem_g_tilde[slots] = self.mem_g_real[slots]
                if world is not None:
                    self.refresh_memory_residuals(world, slots=slots, chunk_batch=chunk_batch)
                else:
                    self.mem_dg_resid[slots] = self.mem_g_tilde[slots]
            self._cache_dirty = True
            return

        half_ref = max(1024, self.qbank_half)
        ref_parts = []
        if self.rec_size > 0:
            r_step = max(1, self.rec_size // half_ref)
            ref_parts.append(torch.arange(0, self.rec_size, r_step, dtype=torch.long, device=self.device))
        if len(self.frontier_records) > 0:
            fr_all = torch.cat(
                [
                    torch.arange(r.slot_start, r.slot_start + r.slot_count, dtype=torch.long, device=self.device)
                    for r in self.frontier_records
                ],
                dim=0,
            )
            f_step = max(1, int(fr_all.shape[0]) // half_ref)
            ref_parts.append(fr_all[::f_step])
        ref_slots = torch.cat(ref_parts, dim=0)
        N_ref = int(ref_slots.shape[0])

        d_inv = 1.0 / float(self.latent_dim)
        bank_z = self.mem_z[ref_slots]
        bank_ep = self.mem_ep_id[ref_slots]
        bank_expl = self.mem_expl50[ref_slots]

        g0_all = self.mem_g_real[slots]
        denom50 = max(1.0 - (self.gamma ** self.cfg.coarse_hop), 1e-4)
        g_phys_bound = 1.25 * self.mem_r50[slots].max() / denom50
        g_max_phys = torch.maximum(g0_all.max(), g_phys_bound)

        K_s = min(int(self.cfg.stitch_k), N_ref)
        K_pre = min(K_s + 20, N_ref)

        def _precompute_knn_edges(q_z: torch.Tensor, q_ep: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            sims = (q_z @ bank_z.T) * d_inv
            pre_s, pre_i = torch.topk(sims, k=K_pre, dim=-1)
            same_ep = bank_ep[pre_i] == q_ep.unsqueeze(1)
            masked_s = pre_s.masked_fill(same_ep, -2.0)
            has_cross = masked_s.max(dim=-1).values > -1.5
            top_s, pos = torch.topk(masked_s, k=K_s, dim=-1)
            top_i = torch.gather(pre_i, dim=1, index=pos)
            s_top4 = top_s[:, : min(4, K_s)].mean(dim=-1)
            if self.has_static_ctx:
                c_min = float(self.cfg.stitch_cos_min)
                c_full = float(self.cfg.stitch_cos_full)
            else:
                # Intrinsic manifold-adaptive kNN ball radius for high-DoF locomotion (prevents 42D cosine starvation!)
                valid_s4 = s_top4[has_cross]
                if valid_s4.numel() >= 16:
                    q90 = float(torch.quantile(valid_s4, 0.90).item())
                    c_full = min(float(self.cfg.stitch_cos_full), max(0.48, q90))
                    c_min = max(0.32, c_full - 0.18)
                else:
                    c_min = float(self.cfg.stitch_cos_min)
                    c_full = float(self.cfg.stitch_cos_full)
            conf = torch.clamp((s_top4 - c_min) / max(c_full - c_min, 1e-4), 0.0, 1.0).pow(2)
            return top_s, top_i, torch.where(has_cross, conf, torch.zeros_like(conf))

        def _eval_precomputed_edges(
            top_s: torch.Tensor, top_i: torch.Tensor, ref_g: torch.Tensor, g_std: torch.Tensor
        ) -> torch.Tensor:
            nb_g = ref_g[top_i]
            nb_expl = bank_expl[top_i]
            s_max = top_s[:, 0:1]
            w_sim = F.softmax(self.cfg.kappa_sim * (top_s - s_max), dim=-1)
            mu_l = torch.sum(w_sim * nb_g, dim=-1, keepdim=True)
            sig_l = torch.sqrt(torch.sum(w_sim * (nb_g - mu_l).pow(2), dim=-1, keepdim=True) + 1e-6) + 0.05 * g_std
            std_g = torch.clamp((nb_g - mu_l) / (sig_l + 1e-5), -2.5, 2.5)
            logits = self.cfg.kappa_sim * (top_s - s_max) + 0.30 * std_g - 0.80 * nb_expl
            w = F.softmax(logits, dim=-1)
            v_mean = torch.sum(w * nb_g, dim=-1)
            v_std = torch.sqrt(torch.sum(w * (nb_g - v_mean.unsqueeze(1)).pow(2), dim=-1) + 1e-6)
            return v_mean - 0.15 * v_std

        # Phase 1: Multi-hop non-parametric value propagation on the [N_ref, K_s] memory graph (< 0.5 ms, 0% neural!)
        ref_g0 = self.mem_g_real[ref_slots]
        ref_r20 = self.mem_r20[ref_slots]
        ref_d20 = self.mem_disc20[ref_slots]
        ref_r50 = self.mem_r50[ref_slots]
        ref_d50 = self.mem_disc50[ref_slots]
        ts20_r, ti20_r, c20_r = _precompute_knn_edges(self.mem_z20[ref_slots], bank_ep)
        ts50_r, ti50_r, c50_r = _precompute_knn_edges(self.mem_z50[ref_slots], bank_ep)

        ref_g_cur = ref_g0.clone()
        n_hops = max(2, int(self.cfg.stitch_hops))
        for _hop in range(n_hops):
            g_std_r = torch.clamp(ref_g_cur.std(), min=1e-3)
            v50_r = _eval_precomputed_edges(ts50_r, ti50_r, ref_g_cur, g_std_r)
            g50_r = ref_g0 + c50_r * F.relu(ref_r50 + ref_d50 * v50_r - ref_g0)
            v20_r = _eval_precomputed_edges(ts20_r, ti20_r, ref_g_cur, g_std_r)
            g20_r = ref_g0 + (0.90 * c20_r) * F.relu(ref_r20 + ref_d20 * v20_r - ref_g0)
            ref_g_cur = torch.clamp(torch.maximum(g50_r, g20_r), max=g_max_phys)

        # Phase 2: Single pass projecting converged reference graph values onto all N memory slots
        z20_all = self.mem_z20[slots]
        z50_all = self.mem_z50[slots]
        r20_all = self.mem_r20[slots]
        d20_all = self.mem_disc20[slots]
        r50_all = self.mem_r50[slots]
        d50_all = self.mem_disc50[slots]
        ep_all = self.mem_ep_id[slots]

        g_std_fin = torch.clamp(ref_g_cur.std(), min=1e-3)
        g_next = torch.empty_like(g0_all)
        for st in range(0, N, chunk_batch):
            en = min(st + chunk_batch, N)
            q_ep = ep_all[st:en]
            g_base = g0_all[st:en]

            ts50, ti50, c50 = _precompute_knn_edges(z50_all[st:en], q_ep)
            v50 = _eval_precomputed_edges(ts50, ti50, ref_g_cur, g_std_fin)
            g_stitched = g_base + c50 * F.relu(r50_all[st:en] + d50_all[st:en] * v50 - g_base)

            ts20, ti20, c20 = _precompute_knn_edges(z20_all[st:en], q_ep)
            v20 = _eval_precomputed_edges(ts20, ti20, ref_g_cur, g_std_fin)
            g_short = g_base + (0.90 * c20) * F.relu(r20_all[st:en] + d20_all[st:en] * v20 - g_base)
            g_next[st:en] = torch.clamp(torch.maximum(g_stitched, g_short), max=g_max_phys)
        self.mem_g_tilde[slots] = g_next

        # Write refreshed 2-hop stitched realized returns back onto the trajectory grid!
        e_sl = self.mem_env_idx[slots]
        t_sl = self.mem_t_idx[slots]
        comp_mask = self.ep_completed[e_sl, t_sl]
        if comp_mask.any():
            self.stitched_ret[e_sl[comp_mask], t_sl[comp_mask]] = self.mem_g_tilde[slots[comp_mask]]

        if world is not None:
            self.refresh_memory_residuals(world, slots=slots, chunk_batch=chunk_batch)
        else:
            self.mem_dg_resid[slots] = self.mem_g_tilde[slots]
            self._cache_dirty = True
            self.get_active_memory_views()

    @torch.no_grad()
    def reencode_and_stitch(
        self,
        sysid_targ: CausalSysIDEncoder,
        state_targ: ControllabilityEncoder,
        world: Optional[ControlAffineTangentWorld] = None,
        chunk_batch: int = 4096,
    ) -> None:
        slots = self._active_slot_indices()
        N = int(slots.shape[0])
        if N == 0:
            return

        for st in range(0, N, chunk_batch):
            sub = slots[st : min(st + chunk_batch, N)]
            e_c = self.mem_env_idx[sub]
            t_c = self.mem_t_idx[sub]
            end_c = self.mem_ep_end[sub]
            s_c = self.ep_start[e_c, t_c]

            wo, wa = self._gather_windows_at_step(e_c, t_c)
            z_now = self.encode_windows(wo, wa, sysid_targ, state_targ)

            wo_n, wa_n = self._gather_after_windows(e_c, t_c, s_c)
            z_nxt = self.encode_windows(wo_n, wa_n, sysid_targ, state_targ)

            last20 = torch.minimum(t_c + (self.cfg.short_hop - 1), end_c)
            wo20, wa20 = self._gather_after_windows(e_c, last20, s_c)
            z20 = self.encode_windows(wo20, wa20, sysid_targ, state_targ)

            last50 = torch.minimum(t_c + (self.cfg.coarse_hop - 1), end_c)
            wo50, wa50 = self._gather_after_windows(e_c, last50, s_c)
            z50 = self.encode_windows(wo50, wa50, sysid_targ, state_targ)

            self.mem_z[sub] = z_now
            self.mem_dz[sub] = z_nxt - z_now
            self.mem_z20[sub] = z20
            self.mem_z50[sub] = z50

        self.recompute_stitched_targets(world=world, chunk_batch=chunk_batch)

    @torch.no_grad()
    def _populate_static_qbank_and_anchors(self) -> None:
        """Refresh static `[qbank_cap, ...]` GPU query bank & rank-balanced `[anchor_cap]` pool."""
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
            fr_pick = fr_all[torch.linspace(0, Nf - 1, H, device=self.device).long()] if Nf >= H else fr_all[
                torch.arange(H, device=self.device) % Nf
            ]
        else:
            fr_pick = rec_pick

        # Scale-invariant Excess-Above-Median Signal Pool (eliminates 98%-zero tie dilution on sparse/floor tasks!):
        g_all = self.mem_g_tilde[slots]
        dg_all = self.mem_dg_resid[slots]
        r20_all = self.mem_r20[slots]
        g_med = g_all.median()
        r_med = r20_all.median()
        g_std_s = torch.clamp(g_all.std(), min=1e-6)
        r_std_s = torch.clamp(r20_all.std(), min=1e-6)
        z_g = torch.clamp((g_all - g_med) / g_std_s, 0.0, 5.0)
        z_r = torch.clamp((r20_all - r_med) / r_std_s, 0.0, 5.0)
        score = 1.4 * z_g + 1.4 * z_r
        probs = F.softmax(score - score.max(), dim=0)

        # Enrich second half of qbank with 50% Frontier + 50% High-Signal states so kNN has dense upright/grasp support!
        h_fr = H // 2
        h_hi = H - h_fr
        q_hi_pick = slots[torch.multinomial(probs, num_samples=h_hi, replacement=True)]
        fr_comb = torch.cat([fr_pick[:h_fr], q_hi_pick], dim=0)

        bank_idx = torch.cat([rec_pick, fr_comb], dim=0)
        self.qbank_z.copy_(self.mem_z[bank_idx])
        self.qbank_dz.copy_(self.mem_dz[bank_idx])
        self.qbank_a.copy_(self.mem_act[bank_idx])
        self.qbank_g.copy_(self.mem_g_tilde[bank_idx])
        self.qbank_dg.copy_(self.mem_dg_resid[bank_idx])
        self.qbank_e.copy_(self.mem_env_idx[bank_idx])
        self.qbank_t.copy_(self.mem_t_idx[bank_idx])
        self.qbank_ep.copy_(self.mem_ep_id[bank_idx])

        if N > 1:
            self.qbank_ret_std.copy_(torch.clamp(g_all.std(), min=1e-3))
            self.qbank_resid_std.copy_(torch.clamp(dg_all.std(), min=1e-3))

        n_hi_anch = int(self.anchor_cap * 0.65)
        hi_pick = slots[torch.multinomial(probs, num_samples=n_hi_anch, replacement=True)]
        fr_anch = fr_pick[torch.arange(self.anchor_cap - n_hi_anch, device=self.device) % H]
        anch_slots = torch.cat([hi_pick, fr_anch], dim=0)
        self.anchor_e.copy_(self.mem_env_idx[anch_slots])
        self.anchor_t.copy_(self.mem_t_idx[anch_slots])

    def get_active_memory_views(self) -> Dict[str, torch.Tensor]:
        if not self._cache_dirty and self._cached_views is not None:
            return self._cached_views

        self._populate_static_qbank_and_anchors()

        half_fast = self.qbank_half
        rec_sl = slice(0, self.rec_size)
        r_step = max(1, self.rec_size // half_fast)
        fast_rec_sl = slice(0, self.rec_size, r_step)

        rec_z = self.mem_z[fast_rec_sl]
        rec_dz = self.mem_dz[fast_rec_sl]
        rec_a = self.mem_act[fast_rec_sl]
        rec_g = self.mem_g_tilde[fast_rec_sl]
        rec_dg = self.mem_dg_resid[fast_rec_sl]
        rec_e = self.mem_env_idx[fast_rec_sl]
        rec_t = self.mem_t_idx[fast_rec_sl]
        rec_ep = self.mem_ep_id[fast_rec_sl]
        rec_expl = self.mem_expl50[fast_rec_sl]

        max_g_real = (
            self.mem_g_real[rec_sl].max()
            if self.rec_size > 0
            else torch.tensor(0.0, dtype=torch.float32, device=self.device)
        )
        max_r50_real = (
            self.mem_r50[rec_sl].max()
            if self.rec_size > 0
            else torch.tensor(0.0, dtype=torch.float32, device=self.device)
        )

        if len(self.frontier_records) > 0:
            sorted_recs = sorted(self.frontier_records, key=lambda r: r.ep_return, reverse=True)
            idx_np = np.concatenate(
                [np.arange(r.slot_start, r.slot_start + r.slot_count, dtype=np.int64) for r in sorted_recs],
                axis=0,
            )
            fr_idx_full = torch.as_tensor(idx_np, dtype=torch.long, device=self.device)
            max_g_real = torch.maximum(max_g_real, self.mem_g_real[fr_idx_full].max())
            max_r50_real = torch.maximum(max_r50_real, self.mem_r50[fr_idx_full].max())

            f_step = max(1, int(fr_idx_full.shape[0]) // half_fast)
            fr_idx = fr_idx_full[::f_step]
            fr_z = self.mem_z[fr_idx]
            fr_dz = self.mem_dz[fr_idx]
            fr_a = self.mem_act[fr_idx]
            fr_g = self.mem_g_tilde[fr_idx]
            fr_dg = self.mem_dg_resid[fr_idx]
            fr_e = self.mem_env_idx[fr_idx]
            fr_t = self.mem_t_idx[fr_idx]
            fr_ep = self.mem_ep_id[fr_idx]
            fr_expl = self.mem_expl50[fr_idx]
        else:
            fr_z = self.mem_z[0:0]
            fr_dz = self.mem_dz[0:0]
            fr_a = self.mem_act[0:0]
            fr_g = self.mem_g_tilde[0:0]
            fr_dg = self.mem_dg_resid[0:0]
            fr_e = self.mem_env_idx[0:0]
            fr_t = self.mem_t_idx[0:0]
            fr_ep = self.mem_ep_id[0:0]
            fr_expl = self.mem_expl50[0:0]

        fast_all_z = torch.cat([rec_z, fr_z], dim=0)
        fast_all_g = torch.cat([rec_g, fr_g], dim=0)
        fast_all_dg = torch.cat([rec_dg, fr_dg], dim=0)
        fast_all_ep = torch.cat([rec_ep, fr_ep], dim=0)
        fast_all_expl = torch.cat([rec_expl, fr_expl], dim=0)
        g_std = (
            torch.clamp(fast_all_g.std(), min=1e-3)
            if fast_all_g.numel() > 1
            else torch.tensor(1.0, dtype=torch.float32, device=self.device)
        )
        dg_std = (
            torch.clamp(fast_all_dg.std(), min=1e-3)
            if fast_all_dg.numel() > 1
            else torch.tensor(0.1, dtype=torch.float32, device=self.device)
        )

        self._cached_views = {
            "rec_z": rec_z,
            "rec_dz": rec_dz,
            "rec_a": rec_a,
            "rec_g": rec_g,
            "rec_dg": rec_dg,
            "rec_e": rec_e,
            "rec_t": rec_t,
            "fr_z": fr_z,
            "fr_dz": fr_dz,
            "fr_a": fr_a,
            "fr_g": fr_g,
            "fr_dg": fr_dg,
            "fr_e": fr_e,
            "fr_t": fr_t,
            "all_z": fast_all_z,
            "fast_all_z": fast_all_z,
            "fast_all_g": fast_all_g,
            "fast_all_dg": fast_all_dg,
            "fast_all_ep": fast_all_ep,
            "fast_all_expl": fast_all_expl,
            "max_g_real": max_g_real,
            "max_r50_real": max_r50_real,
            "ret_std": g_std,
            "resid_std": dg_std,
        }
        self._cache_dirty = False
        return self._cached_views

    def sample_batch_static(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """100% CUDAGraph-capturable static-shape stratified batch sampler."""
        B = int(batch_size)
        H_wm = max(3, int(self.cfg.wm_horizon))
        b_anch = int(B * 0.30)
        b_rec = int(B * 0.42)
        b_uni = B - b_anch - b_rec

        u_eu = torch.rand((b_uni + b_rec,), dtype=torch.float64, device=self.device)
        e_ur = torch.clamp((u_eu * float(self.num_envs)).long(), 0, self.num_envs - 1)

        u_tu = torch.rand((b_uni,), dtype=torch.float64, device=self.device)
        t_uni = torch.minimum((u_tu * self.ptr_f64_gpu).long(), self.max_ptr_gpu)

        u_tr = torch.rand((b_rec,), dtype=torch.float64, device=self.device)
        t_rec = torch.minimum(
            (self.rec_lo_f64_gpu + u_tr * self.rec_span_f64_gpu).long(), self.max_ptr_gpu
        )

        u_an = torch.rand((b_anch,), dtype=torch.float64, device=self.device)
        anch_pick = torch.clamp((u_an * float(self.anchor_cap)).long(), 0, self.anchor_cap - 1)
        e_anch = self.anchor_e[anch_pick]
        t_anch = torch.minimum(self.anchor_t[anch_pick], self.max_ptr_gpu)

        env_idx = torch.cat([e_ur, e_anch], dim=0)
        t_idx = torch.cat([t_uni, t_rec, t_anch], dim=0)
        ep_ids = self.ep_id_grid[env_idx, t_idx]
        is_comp = self.ep_completed[env_idx, t_idx]
        stitched_g = self.stitched_ret[env_idx, t_idx]

        s = self.ep_start[env_idx, t_idx]
        e_known = torch.minimum(self.ep_end[env_idx, t_idx], self.max_ptr_gpu)

        offs_hist = torch.arange(-(self.W - 1), 1, dtype=torch.long, device=self.device)
        q_hist = torch.maximum(t_idx[:, None] + offs_hist[None, :], s[:, None])
        obs_hist = self.obs[env_idx[:, None], q_hist]

        offs_fut = torch.arange(0, H_wm, dtype=torch.long, device=self.device)
        q_fut_raw = t_idx[:, None] + offs_fut[None, :]
        valid_wm = (q_fut_raw <= e_known[:, None]).float()
        q_fut = torch.minimum(q_fut_raw, e_known[:, None])
        obs_fut = self.next_obs[env_idx[:, None], q_fut]
        seq_obs = torch.cat([obs_hist, obs_fut], dim=1)

        offs_act = torch.arange(-(self.W - 1), H_wm, dtype=torch.long, device=self.device)
        q_act_raw = t_idx[:, None] + offs_act[None, :]
        act_valid = (q_act_raw >= s[:, None]) & (q_act_raw <= e_known[:, None])
        q_act = torch.clamp(q_act_raw, s[:, None], e_known[:, None])
        seq_act = torch.where(act_valid.unsqueeze(-1), self.act[env_idx[:, None], q_act], self.zero_act)

        fut_rew = torch.where(valid_wm > 0.5, self.rew[env_idx[:, None], q_fut], 0.0)
        fut_term = torch.where(valid_wm > 0.5, self.term[env_idx[:, None], q_fut], 0.0)

        offs50 = torch.arange(self.cfg.coarse_hop, dtype=torch.long, device=self.device)
        q50_raw = t_idx[:, None] + offs50[None, :]
        val50 = q50_raw <= e_known[:, None]
        q50 = torch.minimum(q50_raw, e_known[:, None])
        rews50 = torch.where(val50, self.rew[env_idx[:, None], q50], 0.0)
        devs50 = torch.where(val50[:, 1:], self.expl_dev[env_idx[:, None], q50[:, 1:]], 0.0)
        expl_50 = devs50.sum(dim=-1)

        r_out_20 = torch.matmul(rews50[:, : self.cfg.short_hop], self.gamma_pows[: self.cfg.short_hop])
        r_out_50 = torch.matmul(rews50, self.gamma_pows[: self.cfg.coarse_hop])
        last50 = torch.minimum(t_idx + (self.cfg.coarse_hop - 1), e_known)
        steps50 = last50 - t_idx + 1
        alive_50 = 1.0 - self.term[env_idx, last50]
        disc_50 = self.gamma_pows[steps50] * alive_50
        after50_obs, after50_act = self._gather_after_windows(env_idx, last50, s)
        out_valid = (is_comp | (steps50 >= 8)).float()

        return {
            "env_idx": env_idx,
            "t_idx": t_idx,
            "ep_id": ep_ids,
            "is_comp": is_comp,
            "stitched_g": stitched_g,
            "seq_obs": seq_obs,
            "seq_act": seq_act,
            "valid_wm": valid_wm,
            "fut_rew": fut_rew,
            "fut_term": fut_term,
            "r_out_20": r_out_20,
            "r_out_50": r_out_50,
            "expl_50": expl_50,
            "alive_50": alive_50,
            "disc_50": disc_50,
            "after50_obs": after50_obs,
            "after50_act": after50_act,
            "out_valid": out_valid,
        }


@torch.no_grad()
def query_static_qbank_tail(
    query_z: torch.Tensor, query_ep: torch.Tensor, store: StratifiedFrontierMemoryStore, cfg: PACEConfig
) -> Tuple[torch.Tensor, torch.Tensor]:
    """100% Zero-Bellman, cosine-gated cross-episode Nadaraya-Watson lookup over static `qbank_z`."""
    d_inv = 1.0 / float(query_z.shape[-1])
    sims = (query_z @ store.qbank_z.T) * d_inv
    ps, pi = torch.topk(sims, k=28, dim=-1)
    same = store.qbank_ep[pi] == query_ep.unsqueeze(1)
    ms = ps.masked_fill(same, -2.0)
    has_c = ms.max(dim=-1).values > -1.5
    ts, pos = torch.topk(ms, k=12, dim=-1)
    ti = torch.gather(pi, dim=1, index=pos)
    nb_g = store.qbank_g[ti]
    sm = ts[:, 0:1]
    ws = F.softmax(cfg.kappa_sim * (ts - sm), dim=-1)
    mu = torch.sum(ws * nb_g, dim=-1, keepdim=True)
    sig = torch.sqrt(torch.sum(ws * (nb_g - mu).pow(2), dim=-1, keepdim=True) + 1e-6) + 0.05 * store.qbank_ret_std
    sg = torch.clamp((nb_g - mu) / (sig + 1e-5), -2.5, 2.5)
    w = F.softmax(cfg.kappa_sim * (ts - sm) + 0.25 * sg, dim=-1)
    vm = torch.sum(w * nb_g, dim=-1)
    vs = torch.sqrt(torch.sum(w * (nb_g - vm.unsqueeze(1)).pow(2), dim=-1) + 1e-6)
    v_safe = vm - 0.15 * vs
    s4 = ts[:, :4].mean(dim=-1)
    conf = torch.clamp(
        (s4 - cfg.stitch_cos_min) / max(cfg.stitch_cos_full - cfg.stitch_cos_min, 1e-4),
        0.0,
        1.0,
    ).pow(2)
    return v_safe, torch.where(has_c, conf, torch.zeros_like(conf))


@torch.no_grad()
def retrieve_static_qbank_pool(
    query_z: torch.Tensor,
    store: StratifiedFrontierMemoryStore,
    cfg: PACEConfig,
    query_e: Optional[torch.Tensor] = None,
    query_t: Optional[torch.Tensor] = None,
    k_rec: Optional[int] = None,
    k_front: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """100% Static-Shape CUDAGraph-native stratified memory retrieval from `store.qbank_*`."""
    H = store.qbank_half
    d_inv = 1.0 / float(query_z.shape[-1])
    kr = int(cfg.top_k_rec if k_rec is None else k_rec)
    kf = int(cfg.top_k_front if k_front is None else k_front)

    def _half_topk(sl: slice, k_out: int) -> Tuple[torch.Tensor, torch.Tensor]:
        bz = store.qbank_z[sl]
        be = store.qbank_e[sl]
        bt = store.qbank_t[sl]
        sims = (query_z @ bz.T) * d_inv
        if query_e is None or query_t is None:
            ts, ti = torch.topk(sims, k=k_out, dim=-1)
            return ts, ti
        k_pre = min(k_out + 18, H)
        ps, pi = torch.topk(sims, k=k_pre, dim=-1)
        near = (be[pi] == query_e.unsqueeze(1)) & ((bt[pi] - query_t.unsqueeze(1)).abs() <= 8)
        ms = ps.masked_fill(near, -2.0)
        all_m = ms.max(dim=-1, keepdim=True).values < -1.5
        fs = torch.where(all_m, ps, ms)
        ts, pos = torch.topk(fs, k=k_out, dim=-1)
        return ts, torch.gather(pi, dim=1, index=pos)

    sr, ir = _half_topk(slice(0, H), kr)
    sf, idx_f = _half_topk(slice(H, 2 * H), kf)
    idx_f_glob = idx_f + H
    idx_both = torch.cat([ir, idx_f_glob], dim=1)
    sims_both = torch.cat([sr, sf], dim=1)

    return {
        "nb_z": store.qbank_z[idx_both],
        "nb_dz": store.qbank_dz[idx_both],
        "nb_a": store.qbank_a[idx_both],
        "nb_g": store.qbank_g[idx_both],
        "nb_dg": store.qbank_dg[idx_both],
        "nb_s": sims_both,
        "ret_std": store.qbank_ret_std,
        "resid_std": store.qbank_resid_std,
    }


def _masked_stratified_topk(
    query_z: torch.Tensor,
    bank_z: torch.Tensor,
    bank_e: Optional[torch.Tensor],
    bank_t: Optional[torch.Tensor],
    query_e: Optional[torch.Tensor],
    query_t: Optional[torch.Tensor],
    k: int,
    d_inv: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    M = bank_z.shape[0]
    sims = (query_z @ bank_z.T) * d_inv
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
def retrieve_local_memory_pool(
    query_z: torch.Tensor,
    views: Dict[str, torch.Tensor],
    cfg: PACEConfig,
    query_e: Optional[torch.Tensor] = None,
    query_t: Optional[torch.Tensor] = None,
    pool_rec: Optional[int] = None,
    pool_front: Optional[int] = None,
) -> Optional[Dict[str, torch.Tensor]]:
    rec_z = views["rec_z"]
    fr_z = views["fr_z"]
    if rec_z.shape[0] == 0 and fr_z.shape[0] == 0:
        return None

    d_inv = 1.0 / float(query_z.shape[-1])
    k_rec = int(pool_rec if pool_rec is not None else cfg.top_k_rec)
    k_fr = int(pool_front if pool_front is not None else cfg.top_k_front)
    if fr_z.shape[0] == 0:
        k_rec = k_rec + k_fr
    elif rec_z.shape[0] == 0:
        k_fr = k_rec + k_fr

    rec_dg = views.get("rec_dg", views["rec_g"])
    fr_dg = views.get("fr_dg", views["fr_g"])

    z_l, dz_l, a_l, g_l, dg_l, s_l = [], [], [], [], [], []
    if rec_z.shape[0] > 0 and k_rec > 0:
        sr, ir = _masked_stratified_topk(
            query_z, rec_z, views.get("rec_e"), views.get("rec_t"), query_e, query_t, k_rec, d_inv
        )
        z_l.append(rec_z[ir])
        dz_l.append(views["rec_dz"][ir])
        a_l.append(views["rec_a"][ir])
        g_l.append(views["rec_g"][ir])
        dg_l.append(rec_dg[ir])
        s_l.append(sr)

    if fr_z.shape[0] > 0 and k_fr > 0:
        sf, idx_f = _masked_stratified_topk(
            query_z, fr_z, views.get("fr_e"), views.get("fr_t"), query_e, query_t, k_fr, d_inv
        )
        z_l.append(fr_z[idx_f])
        dz_l.append(views["fr_dz"][idx_f])
        a_l.append(views["fr_a"][idx_f])
        g_l.append(views["fr_g"][idx_f])
        dg_l.append(fr_dg[idx_f])
        s_l.append(sf)

    return {
        "nb_z": torch.cat(z_l, dim=1),
        "nb_dz": torch.cat(dz_l, dim=1),
        "nb_a": torch.cat(a_l, dim=1),
        "nb_g": torch.cat(g_l, dim=1),
        "nb_dg": torch.cat(dg_l, dim=1),
        "nb_s": torch.cat(s_l, dim=1),
        "ret_std": views["ret_std"],
        "resid_std": views.get("resid_std", views["ret_std"]),
    }


def fit_in_context_local_slope(
    query_z: torch.Tensor,
    nb_z: torch.Tensor,
    nb_target: torch.Tensor,
    target_std: torch.Tensor,
    pfn_refiner: Optional[PFNSlopeRefiner],
    cfg: PACEConfig,
    precomputed_sims: Optional[torch.Tensor] = None,
    nb_a: Optional[torch.Tensor] = None,
    nb_opt_ref: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    B, K, d = nb_z.shape
    d_f = float(d)
    d_inv = 1.0 / d_f
    sqrt_d_inv = 1.0 / math.sqrt(d_f)

    if precomputed_sims is None:
        sims = torch.bmm(nb_z, query_z.unsqueeze(-1)).squeeze(-1) * d_inv
    else:
        sims = precomputed_sims

    opt_vals = nb_target if nb_opt_ref is None else nb_opt_ref

    if K > cfg.top_k:
        sims, top_pos = torch.topk(sims, k=cfg.top_k, dim=-1)
        idx_exp = top_pos.unsqueeze(-1).expand(B, cfg.top_k, d)
        nb_z = torch.gather(nb_z, dim=1, index=idx_exp)
        nb_target = torch.gather(nb_target, dim=1, index=top_pos)
        opt_vals = torch.gather(opt_vals, dim=1, index=top_pos)
        if nb_a is not None:
            nb_a = torch.gather(nb_a, dim=1, index=top_pos.unsqueeze(-1).expand(B, cfg.top_k, nb_a.shape[-1]))
        K = cfg.top_k

    delta_z = nb_z - sims.unsqueeze(-1) * query_z.unsqueeze(1)

    s_max = sims.max(dim=-1, keepdim=True).values
    w_sim = F.softmax(cfg.kappa_sim * (sims - s_max), dim=-1)

    mu_opt = torch.sum(w_sim * opt_vals, dim=-1, keepdim=True)
    sig_opt = torch.sqrt(torch.sum(w_sim * (opt_vals - mu_opt).pow(2), dim=-1, keepdim=True) + 1e-6) + 1e-4
    tilde_opt = torch.clamp((opt_vals - mu_opt) / sig_opt, -3.0, 3.0)
    w = F.softmax(cfg.kappa_sim * (sims - s_max) + cfg.beta_opt * tilde_opt, dim=-1)

    mu_loc = torch.sum(w_sim * nb_target, dim=-1, keepdim=True)
    var_loc = torch.sum(w_sim * (nb_target - mu_loc).pow(2), dim=-1, keepdim=True)
    sig_loc = torch.sqrt(var_loc + 1e-6) + 0.05 * target_std + 1e-4

    d_bar = torch.bmm(w.unsqueeze(1), delta_z).squeeze(1)
    tilde_z = delta_z - d_bar.unsqueeze(1)
    g_bar = torch.sum(w * nb_target, dim=-1, keepdim=True)
    delta_g_std = torch.clamp((nb_target - g_bar) / sig_loc, -4.0, 4.0)

    sqrt_w = torch.sqrt(w + 1e-8)
    hat_z = sqrt_w.unsqueeze(-1) * tilde_z
    hat_y = (sqrt_w * delta_g_std).unsqueeze(-1)

    gram = torch.bmm(hat_z, hat_z.transpose(1, 2))
    hat_a = None
    gamma_a = 1.0
    if nb_a is not None:
        act_dim = nb_a.shape[-1]
        gamma_a = float(cfg.act_ridge_nu) * math.sqrt(d_f / float(max(act_dim, 1)))
        a_bar = torch.bmm(w.unsqueeze(1), nb_a).squeeze(1)
        tilde_a = (nb_a - a_bar.unsqueeze(1)) * gamma_a
        hat_a = sqrt_w.unsqueeze(-1) * tilde_a
        gram = gram + torch.bmm(hat_a, hat_a.transpose(1, 2))

    tr_gram = gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    lam = cfg.ridge_lambda0 + cfg.ridge_lambda_rel * tr_gram
    eye_k = torch.eye(K, dtype=gram.dtype, device=gram.device).unsqueeze(0)
    reg_gram = gram + lam * eye_k

    if reg_gram.is_cuda:
        alpha_ridge = batched_spd_cg_solve(reg_gram, hat_y, iters=8)
    else:
        alpha_ridge = torch.linalg.solve(reg_gram, hat_y)
    g_std_ridge = torch.bmm(hat_z.transpose(1, 2), alpha_ridge).squeeze(-1)

    if pfn_refiner is not None and cfg.pfn_residual_scale > 0.0:
        pred_i = torch.bmm(tilde_z, g_std_ridge.unsqueeze(-1)).squeeze(-1)
        resid_i = delta_g_std - pred_i
        norm_dz_i = torch.linalg.vector_norm(tilde_z, dim=-1) * sqrt_d_inv
        row_feats = torch.stack(
            [sims, delta_g_std, pred_i, resid_i, float(K) * w, norm_dz_i], dim=-1
        )
        gram_unweighted = torch.bmm(tilde_z, tilde_z.transpose(1, 2)) * d_inv
        d_alpha = pfn_refiner(row_feats, gram_unweighted, w)
        g_std_pfn = torch.bmm(d_alpha.unsqueeze(1), tilde_z).squeeze(1)
        g_std_comb = g_std_ridge + cfg.pfn_residual_scale * g_std_pfn
    else:
        g_std_comb = g_std_ridge

    rad_proj = (torch.sum(g_std_comb * query_z, dim=-1, keepdim=True) * d_inv) * query_z
    g_std_tan = g_std_comb - rad_proj
    g_norm = torch.linalg.vector_norm(g_std_tan, dim=-1, keepdim=True) + 1e-8
    max_n = float(cfg.max_std_slope_norm)
    g_std_tan = g_std_tan * (max_n * torch.tanh(g_norm / max_n) / g_norm)

    top4_cos = torch.topk(sims, k=min(4, K), dim=-1).values.mean(dim=-1, keepdim=True)
    alpha_supp = torch.clamp(
        (top4_cos - cfg.supp_cos_low) / max(cfg.supp_cos_high - cfg.supp_cos_low, 1e-4),
        0.0,
        1.0,
    )

    g_z = alpha_supp * sig_loc * g_std_tan
    v_ctx = (g_bar - torch.sum(g_z * d_bar, dim=-1, keepdim=True)).squeeze(-1)
    z_centroid = sphere_project(query_z + d_bar, math.sqrt(d_f))

    out: Dict[str, torch.Tensor] = {
        "v_ctx": v_ctx,
        "g_z": g_z,
        "sig_loc": sig_loc.squeeze(-1),
        "alpha_supp": alpha_supp.squeeze(-1),
        "top4_cos": top4_cos.squeeze(-1),
        "z_centroid": z_centroid,
        "w": w,
        "delta_z": delta_z,
    }
    if hat_a is not None:
        g_a_std = torch.bmm(hat_a.transpose(1, 2), alpha_ridge).squeeze(-1)
        out["g_a_mem"] = alpha_supp * sig_loc * (gamma_a * g_a_std)
    return out


@torch.no_grad()
def fit_in_context_residual_b(
    query_z: torch.Tensor,
    b_psi: torch.Tensor,
    f_drift_mean: torch.Tensor,
    nb_a: torch.Tensor,
    nb_dz: torch.Tensor,
    w: torch.Tensor,
    alpha_supp: torch.Tensor,
    cfg: PACEConfig,
) -> torch.Tensor:
    if cfg.ctx_b_scale <= 0.0:
        return b_psi
    B, K, act_dim = nb_a.shape
    if nb_dz.shape[1] > K:
        nb_dz = nb_dz[:, :K]
        nb_a = nb_a[:, :K]

    pred_dz = f_drift_mean.unsqueeze(1) + torch.bmm(nb_a, b_psi.transpose(1, 2))
    err_dz = nb_dz - pred_dz

    a_bar = torch.bmm(w.unsqueeze(1), nb_a).squeeze(1)
    tilde_a = nb_a - a_bar.unsqueeze(1)
    err_bar = torch.bmm(w.unsqueeze(1), err_dz).squeeze(1)
    tilde_err = err_dz - err_bar.unsqueeze(1)

    sqrt_w = torch.sqrt(w + 1e-8).unsqueeze(-1)
    wa = sqrt_w * tilde_a
    we = sqrt_w * tilde_err

    cov_a = torch.bmm(wa.transpose(1, 2), wa)
    eye_a = torch.eye(act_dim, dtype=cov_a.dtype, device=cov_a.device).unsqueeze(0)
    reg_cov = cov_a + cfg.ctx_b_ridge_lambda * eye_a
    rhs = torch.bmm(wa.transpose(1, 2), we)
    if reg_cov.is_cuda:
        delta_b_t = batched_spd_cg_solve(reg_cov, rhs, iters=7)
    else:
        delta_b_t = torch.linalg.solve(reg_cov, rhs)
    gate = (cfg.ctx_b_scale * alpha_supp).view(B, 1, 1)
    return b_psi + gate * delta_b_t.transpose(1, 2)


def compute_pace_tangent_direction(
    z_t: torch.Tensor,
    u_0: torch.Tensor,
    world: ControlAffineTangentWorld,
    pfn_refiner: Optional[PFNSlopeRefiner],
    local_pool: Optional[Dict[str, torch.Tensor]],
    cfg: PACEConfig,
    adv_scale_sa: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    B, act_dim = u_0.shape
    a_0 = torch.tanh(u_0.detach())
    cache = world.forward_step_with_cache(z_t.detach(), a_0)
    hat_z1 = cache["hat_z1"]
    unc_1 = cache["unc_1"]
    r_0 = cache["r_0"]
    c_0 = cache["c_0"]
    b_psi = cache["b_psi"]

    sa_val = (
        adv_scale_sa.detach()
        if adv_scale_sa is not None
        else torch.tensor(0.1, dtype=z_t.dtype, device=z_t.device)
    )
    v_smooth_1, g_z_smooth_1 = world.mem_value_and_state_grad(hat_z1)
    g_adv_zb = world.zb_adv_action_grad(z_t.detach(), a_0, sa_val)

    with torch.no_grad():
        if local_pool is not None and local_pool["nb_z"].shape[1] >= 8:
            nb_dg = local_pool.get("nb_dg", local_pool["nb_g"])
            resid_std = local_pool.get("resid_std", local_pool["ret_std"])
            fit_res = fit_in_context_local_slope(
                query_z=hat_z1,
                nb_z=local_pool["nb_z"],
                nb_target=nb_dg,
                target_std=resid_std,
                pfn_refiner=pfn_refiner,
                cfg=cfg,
                nb_a=local_pool["nb_a"],
                nb_opt_ref=local_pool["nb_g"],
            )
            dv_ctx_1 = fit_res["v_ctx"]
            dg_z_1 = fit_res["g_z"]
            dg_a_mem = fit_res["g_a_mem"]
            z_cent_1 = fit_res["z_centroid"]
            sig_loc = torch.maximum(fit_res["sig_loc"], sa_val)
            alpha_supp = fit_res["alpha_supp"]
            top4_cos = fit_res["top4_cos"]

            k_use = min(cfg.top_k, local_pool["nb_a"].shape[1])
            b_eff = fit_in_context_residual_b(
                query_z=z_t.detach(),
                b_psi=b_psi,
                f_drift_mean=cache["f_drift_mean"],
                nb_a=local_pool["nb_a"][:, :k_use],
                nb_dz=local_pool["nb_dz"][:, :k_use],
                w=fit_res["w"][:, :k_use],
                alpha_supp=alpha_supp,
                cfg=cfg,
            )
        else:
            dv_ctx_1 = torch.zeros((B,), dtype=z_t.dtype, device=z_t.device)
            dg_z_1 = torch.zeros_like(z_t)
            dg_a_mem = torch.zeros((B, act_dim), dtype=z_t.dtype, device=z_t.device)
            z_cent_1 = hat_z1
            sig_loc = torch.clamp(sa_val, min=1e-3).expand(B)
            alpha_supp = torch.zeros((B,), dtype=z_t.dtype, device=z_t.device)
            top4_cos = torch.zeros((B,), dtype=z_t.dtype, device=z_t.device)
            b_eff = b_psi

        v_ctx_1 = v_smooth_1 + alpha_supp * dv_ctx_1
        g_z_total = g_z_smooth_1 + dg_z_1

        g_rc = world.analytical_rc_action_grad(cache, cfg.gamma * F.relu(v_ctx_1))
        g_phys = (
            cfg.gamma
            * c_0.unsqueeze(-1)
            * torch.bmm(b_eff.transpose(1, 2), g_z_total.unsqueeze(-1)).squeeze(-1)
        )
        g_raw = 0.55 * (g_rc + g_phys) + 0.45 * g_adv_zb + cfg.mem_act_grad_blend * dg_a_mem

        s_loc = torch.maximum(torch.maximum(sig_loc, r_0.abs()), torch.full_like(sig_loc, 1e-3))
        tau_g = (0.05 * s_loc + 1e-6).unsqueeze(-1)
        rms_g = torch.sqrt(g_raw.pow(2).mean(dim=-1, keepdim=True) + tau_g.pow(2))
        unc_damp = (1.0 / (1.0 + 0.5 * unc_1)).unsqueeze(-1)
        g_a_ctx = unc_damp * (g_raw / rms_g)

    info = {
        "r_0": r_0,
        "c_0": c_0,
        "hat_z1": hat_z1,
        "v_ctx_1": v_ctx_1,
        "dv_ctx_1": dv_ctx_1,
        "g_z_1": g_z_total,
        "dg_z_1": dg_z_1,
        "g_a_mem": dg_a_mem,
        "z_cent_1": z_cent_1,
        "sig_loc": sig_loc,
        "alpha_supp": alpha_supp,
        "top4_cos": top4_cos,
        "unc_1": unc_1,
    }
    return g_a_ctx, info


def wang_isola_uniformity_loss(z_sphere: torch.Tensor, radius: float, weight: float) -> torch.Tensor:
    if weight <= 0.0:
        return torch.zeros((), dtype=z_sphere.dtype, device=z_sphere.device)
    n = z_sphere.shape[0]
    z_unit = z_sphere / radius
    gram = z_unit @ z_unit.T
    # Exact off-diagonal average without boolean mask indexing (100% CUDAGraph-native!)
    exp_sum = torch.exp(2.0 * (gram - 1.0)).sum() - float(n)
    off_mean = torch.clamp(exp_sum / float(max(n * (n - 1), 1)), min=1e-8)
    return weight * (torch.log(off_mean) + 2.0)


def build_pace_eval_actor(
    sysid_targ: CausalSysIDEncoder,
    state_targ: ControllabilityEncoder,
    world: ControlAffineTangentWorld,
    pfn_refiner: PFNSlopeRefiner,
    policy_ema: AmortizedPriorPolicy,
    store: StratifiedFrontierMemoryStore,
    obs_rms: RunningMeanStd,
    delta_rms: ZeroCenteredRMS,
    adv_scale_sa: torch.Tensor,
    cfg: PACEConfig,
    eta_eval_override: Optional[float] = None,
) -> EvalActor:
    r"""
    Zero-GPU-Contention Fast Deterministic CPU PACE EvalActor executing live in-context tangent step:
      a_t^+ = tanh(u_{\bar\theta}(z_t) + \eta_{eval} \vec{g}_a^{ctx}(z_t; M))
    Uses native LAPACK `linalg.solve` on CPU (~0.015 ms) so multi-worker GPU training runs at 100% speed!
    """
    cpu_dev = torch.device("cpu")
    sys_cpu = copy.deepcopy(sysid_targ).to(cpu_dev).eval()
    st_cpu = copy.deepcopy(state_targ).to(cpu_dev).eval()
    w_cpu = copy.deepcopy(world).to(cpu_dev).eval()
    pfn_cpu = copy.deepcopy(pfn_refiner).to(cpu_dev).eval()
    pol_cpu = copy.deepcopy(policy_ema).to(cpu_dev).eval()

    for mod in (sys_cpu, st_cpu, w_cpu, pfn_cpu, pol_cpu):
        for p in mod.parameters():
            p.requires_grad_(False)

    obs_mean = torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=cpu_dev)
    obs_inv_std = torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=cpu_dev) + 1e-8)
    delta_inv_std = torch.rsqrt(torch.as_tensor(delta_rms.sq_mean, dtype=torch.float32, device=cpu_dev) + 1e-6)
    rho_ctx_cpu = store.rho_ctx.detach().to(cpu_dev)
    has_ctx_flag = bool(store.has_static_ctx)
    sa_cpu = adv_scale_sa.detach().to(cpu_dev)
    obs_clip = float(cfg.obs_clip)
    delta_clip = float(cfg.delta_clip)
    eta_val = float(cfg.eta_eval if eta_eval_override is None else eta_eval_override)

    has_mem = store.mem_size >= 32
    if has_mem:
        H = store.qbank_half
        step_b = max(1, (2 * H) // 2048)
        rec_sl = slice(0, H, step_b)
        fr_sl = slice(H, 2 * H, step_b)
        cpu_views: Dict[str, torch.Tensor] = {
            "rec_z": store.qbank_z[rec_sl].detach().to(cpu_dev),
            "rec_dz": store.qbank_dz[rec_sl].detach().to(cpu_dev),
            "rec_a": store.qbank_a[rec_sl].detach().to(cpu_dev),
            "rec_g": store.qbank_g[rec_sl].detach().to(cpu_dev),
            "rec_dg": store.qbank_dg[rec_sl].detach().to(cpu_dev),
            "fr_z": store.qbank_z[fr_sl].detach().to(cpu_dev),
            "fr_dz": store.qbank_dz[fr_sl].detach().to(cpu_dev),
            "fr_a": store.qbank_a[fr_sl].detach().to(cpu_dev),
            "fr_g": store.qbank_g[fr_sl].detach().to(cpu_dev),
            "fr_dg": store.qbank_dg[fr_sl].detach().to(cpu_dev),
            "ret_std": store.qbank_ret_std.detach().to(cpu_dev),
            "resid_std": store.qbank_resid_std.detach().to(cpu_dev),
        }
    else:
        cpu_views = {}

    state_box: Dict[str, Any] = {"step": 0, "g_a": None}

    def _policy_fn(hist_obs_np: np.ndarray, hist_act_np: np.ndarray) -> np.ndarray:
        if np.all(hist_act_np == 0.0):
            state_box["step"] = 0
            state_box["g_a"] = None

        with torch.no_grad():
            raw_ho = torch.from_numpy(np.ascontiguousarray(hist_obs_np, dtype=np.float32)).unsqueeze(0)
            ha = torch.from_numpy(np.ascontiguousarray(hist_act_np, dtype=np.float32)).unsqueeze(0)
            norm_o = torch.clamp((raw_ho - obs_mean) * obs_inv_std, -obs_clip, obs_clip)
            if st_cpu.raw_obs_mode:
                dummy = torch.empty((1, 0), dtype=torch.float32, device=cpu_dev)
                z_t = st_cpu(norm_o[:, -1], dummy, dummy, dummy, dummy)
            else:
                norm_d = torch.clamp((raw_ho[:, 1:] - raw_ho[:, :-1]) * delta_inv_std, -delta_clip, delta_clip)
                z_sys = sys_cpu.forward_single(norm_d, ha)
                a_p1 = ha[:, -1]
                a_p2 = ha[:, -2] if ha.shape[1] >= 2 else torch.zeros_like(a_p1)
                z_t = st_cpu(
                    norm_o[:, -1],
                    norm_d[:, -1],
                    a_p1,
                    a_p2,
                    z_sys,
                    rho_ctx=rho_ctx_cpu,
                    has_static_ctx=has_ctx_flag,
                )
            u_0, _ = pol_cpu(z_t)

        if eta_val > 0.0 and has_mem:
            if state_box["g_a"] is None or (state_box["step"] % 5 == 0):
                pool = retrieve_local_memory_pool(z_t, cpu_views, cfg)
                g_a, _ = compute_pace_tangent_direction(
                    z_t, u_0, w_cpu, pfn_cpu, pool, cfg, adv_scale_sa=sa_cpu
                )
                state_box["g_a"] = g_a
            state_box["step"] += 1
            with torch.no_grad():
                a_out = torch.tanh(u_0 + eta_val * state_box["g_a"]).squeeze(0).numpy()
        else:
            with torch.no_grad():
                a_out = torch.tanh(u_0).squeeze(0).numpy()
        return np.clip(a_out, -1.0, 1.0).astype(np.float32, copy=False)

    return CausalHistoryEvalAdapter(
        obs_dim=st_cpu.obs_dim,
        act_dim=st_cpu.act_dim,
        history_len=cfg.history_len,
        policy_fn=_policy_fn,
        chunk_exec_steps=1,
    )


def save_pace_checkpoint(
    ckpt_path: Path,
    task_id: str,
    seed: int,
    cfg: PACEConfig,
    obs_dim: int,
    act_dim: int,
    obs_rms: RunningMeanStd,
    delta_rms: ZeroCenteredRMS,
    adv_scale_sa: torch.Tensor,
    sysid_targ: CausalSysIDEncoder,
    state_targ: ControllabilityEncoder,
    world: ControlAffineTangentWorld,
    pfn_refiner: PFNSlopeRefiner,
    policy_ema: AmortizedPriorPolicy,
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "task_id": task_id,
            "seed": int(seed),
            "cfg": asdict(cfg),
            "obs_dim": int(obs_dim),
            "act_dim": int(act_dim),
            "adv_scale_sa": float(adv_scale_sa.detach().cpu().item()),
            "obs_rms": {"mean": obs_rms.mean, "var": obs_rms.var, "count": obs_rms.count, "clip": obs_rms.clip},
            "delta_rms": {
                "sq_mean": delta_rms.sq_mean,
                "raw_sq_mean": delta_rms.raw_sq_mean,
                "count": delta_rms.count,
                "clip": delta_rms.clip,
            },
            "sysid_targ": sysid_targ.state_dict(),
            "state_targ": state_targ.state_dict(),
            "world": world.state_dict(),
            "pfn_refiner": pfn_refiner.state_dict(),
            "policy_ema": policy_ema.state_dict(),
        },
        ckpt_path,
    )


def train_pace(
    task_id: str,
    seed: int = 0,
    cfg: PACEConfig = PACEConfig(),
    device: str = "cuda",
    budget_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_results: bool = True,
    save_ckpt: bool = False,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    if task_id not in TASK_SPECS:
        raise ValueError(f"Unknown task_id '{task_id}'. Valid tasks: {ALL_TASKS}")
    if cfg.algo_name not in ("pace_pfn", "pace_raw_obs", "pace_kin_only"):
        raise ValueError(f"Unsupported algo_name '{cfg.algo_name}'")

    raw_obs_mode = cfg.algo_name == "pace_raw_obs"
    kin_only_mode = cfg.algo_name == "pace_kin_only"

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
    use_graph = bool(cfg.use_cuda_graph and dev.type == "cuda")

    base_seed = int(seed) * 10_000 + 1
    envs = [make_env(task_id, seed=base_seed + i * 997) for i in range(N_envs)]
    obs_dim = int(envs[0].observation_space.shape[0])
    act_dim = int(envs[0].action_space.shape[0])

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    delta_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.delta_clip)

    sysid_enc = CausalSysIDEncoder(
        obs_dim=obs_dim, act_dim=act_dim, hidden_dim=cfg.sys_hidden, out_dim=cfg.sys_dim
    ).to(dev)
    state_enc = ControllabilityEncoder(
        obs_dim=obs_dim,
        act_dim=act_dim,
        sys_dim=cfg.sys_dim,
        hidden_dim=cfg.hidden_dim,
        latent_dim=cfg.latent_dim,
        num_blocks=cfg.num_blocks,
        ctx_subspace_dim=cfg.ctx_subspace_dim,
        raw_obs_mode=raw_obs_mode,
        kin_only_mode=kin_only_mode,
    ).to(dev)
    eff_latent_dim = state_enc.latent_dim

    sysid_targ = copy.deepcopy(sysid_enc).to(dev)
    state_targ = copy.deepcopy(state_enc).to(dev)
    for p in sysid_targ.parameters():
        p.requires_grad_(False)
    for p in state_targ.parameters():
        p.requires_grad_(False)

    cap_per_env = (budget_steps // N_envs) + 1024
    store = StratifiedFrontierMemoryStore(
        num_envs=N_envs,
        cap_per_env=cap_per_env,
        obs_dim=obs_dim,
        act_dim=act_dim,
        latent_dim=eff_latent_dim,
        cfg=cfg,
        device=dev,
    )

    world = ControlAffineTangentWorld(
        obs_dim=obs_dim, act_dim=act_dim, latent_dim=eff_latent_dim, cfg=cfg
    ).to(dev)
    mem_val_base_ema = copy.deepcopy(world.mem_val).to(dev)
    for p in mem_val_base_ema.parameters():
        p.requires_grad_(False)

    pfn_refiner = PFNSlopeRefiner(hidden_dim=64, num_heads=4).to(dev)

    policy = AmortizedPriorPolicy(
        latent_dim=eff_latent_dim, act_dim=act_dim, hidden_dim=cfg.hidden_dim, num_blocks=cfg.num_blocks
    ).to(dev)
    policy_ema = copy.deepcopy(policy).to(dev)
    for p in policy_ema.parameters():
        p.requires_grad_(False)

    target_ent_per_dim = -0.55 - 0.08 * math.log(float(max(act_dim, 1)))
    log_alpha = nn.Parameter(torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=dev))

    enc_params = [p for p in (list(sysid_enc.parameters()) + list(state_enc.parameters())) if p.requires_grad]
    zb_pot_params = (
        list(world.mem_val.parameters())
        + list(world.a_trunk1.parameters())
        + list(world.a_head1.parameters())
        + list(world.a_trunk2.parameters())
        + list(world.a_head2.parameters())
    )
    zb_pot_id_set = {id(p) for p in zb_pot_params}
    wm_dyn_params = [p for p in world.parameters() if id(p) not in zb_pot_id_set] + list(pfn_refiner.parameters())
    all_world_params = enc_params + wm_dyn_params
    policy_params = list(policy.parameters())

    use_foreach = dev.type == "cuda"
    wm_groups = [{"params": wm_dyn_params, "lr": cfg.lr_world, "weight_decay": cfg.weight_decay}]
    if enc_params:
        wm_groups.insert(
            0,
            {"params": enc_params, "lr": cfg.lr_world * cfg.lr_encoder_scale, "weight_decay": cfg.weight_decay},
        )
    world_opt = torch.optim.AdamW(wm_groups, capturable=use_graph, foreach=use_foreach)
    zb_pot_opt = torch.optim.AdamW(
        zb_pot_params, lr=cfg.lr_world, weight_decay=cfg.weight_decay, capturable=use_graph, foreach=use_foreach
    )
    policy_opt = torch.optim.AdamW(
        policy_params, lr=cfg.lr_policy, weight_decay=1e-5, capturable=use_graph, foreach=use_foreach
    )
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.lr_alpha, capturable=use_graph, foreach=use_foreach)

    sys_p_t = tuple(sysid_enc.parameters())
    sys_tp_t = tuple(sysid_targ.parameters())
    st_p_t = tuple(state_enc.parameters())
    st_tp_t = tuple(state_targ.parameters())
    mv_p_t = tuple(world.mem_val.parameters())
    mv_ema_p_t = tuple(mem_val_base_ema.parameters())
    pol_p_t = tuple(policy.parameters())
    pol_ema_p_t = tuple(policy_ema.parameters())

    H_wm = max(3, int(cfg.wm_horizon))
    H_roll = int(cfg.rollout_horizon)
    lam_p = float(cfg.plan_lambda)
    lam_weights = torch.tensor(
        [(1.0 - lam_p) * (lam_p ** h) for h in range(H_roll)] + [lam_p ** H_roll],
        dtype=torch.float32,
        device=dev,
    )
    lam_weights = lam_weights / lam_weights.sum()

    B = int(cfg.batch_size)
    idx90 = min(B - 1, int(0.90 * (B - 1)))

    # GPU-resident dynamic scale trackers (100% CUDAGraph-safe, zero `.item()` CPU syncs!)
    adv_scale_sa = torch.tensor(0.10, dtype=torch.float32, device=dev)
    roll_scale_ema = torch.tensor(0.05, dtype=torch.float32, device=dev)
    scale_ema_decay = torch.tensor(0.0, dtype=torch.float32, device=dev)  # 0.0 on first init step -> 0.97 after!
    out20_mean = torch.tensor(0.0, dtype=torch.float32, device=dev)
    out20_std = torch.tensor(1.0, dtype=torch.float32, device=dev)
    out50_mean = torch.tensor(0.0, dtype=torch.float32, device=dev)
    out50_std = torch.tensor(1.0, dtype=torch.float32, device=dev)
    diag_gpu = torch.zeros((14,), dtype=torch.float32, device=dev)

    def run_learner_cycle() -> None:
        """
        Unified CUDAGraph-captured PACE Learner Cycle (`iters_per_chunk` iterations):
          1) Module 1 Controllability Representation + Control-Affine Tangent Physics + SymExp R/C +
             Full Kinematics + Outcome-Metric Alignment + Held-Out Cross-Row PFN Refiner update.
          2) Zero-Bellman Realized-Memory Potential `\bar{V}^{mem}(z)` (0% neural recursion!) +
             1-hop DAG Denoised Action-Outcome Advantage `A^{ZB}(z, a)` update.
          3) Module 2 & 3 In-Context Woodbury Local Ridge + `H=3` Smooth Tangent-Physics Rollout +
             Positive-Advantage PACE Tangent Distillation policy update.
        """
        E = world.ens
        for iter_i in range(cfg.iters_per_chunk):
            batch = store.sample_batch_static(B)
            seq_obs = batch["seq_obs"]
            seq_act = batch["seq_act"]
            valid_wm = batch["valid_wm"]
            fut_rew = batch["fut_rew"]
            fut_term = batch["fut_term"]
            out_val = batch["out_valid"]

            norm_seq_o = store.norm_obs(seq_obs)
            norm_seq_d = store.norm_delta(seq_obs[:, 1:] - seq_obs[:, :-1])

            if raw_obs_mode:
                dummy = torch.empty((B, 0), dtype=torch.float32, device=dev)
                z_0_wm = state_enc(norm_seq_o[:, W - 1], dummy, dummy, dummy, dummy)
                z_0_out = z_0_wm
            else:
                z_sys_seq = sysid_enc.forward_sequence(norm_seq_d, seq_act)
                z_0_wm = state_enc(
                    norm_seq_o[:, W - 1],
                    norm_seq_d[:, W - 2],
                    seq_act[:, W - 2],
                    seq_act[:, W - 3],
                    z_sys_seq[:, 0],
                    rho_ctx=store.rho_ctx,
                    has_static_ctx=store.has_static_ctx,
                )
                z_0_out = state_enc(
                    norm_seq_o[:, W - 1],
                    norm_seq_d[:, W - 2],
                    seq_act[:, W - 2],
                    seq_act[:, W - 3],
                    z_sys_seq[:, 0].detach(),
                    rho_ctx=store.rho_ctx,
                    has_static_ctx=store.has_static_ctx,
                )

            with torch.no_grad():
                if raw_obs_mode:
                    dummy_f = torch.empty((B, H_wm, 0), dtype=torch.float32, device=dev)
                    z_fut_targ = state_targ(
                        norm_seq_o[:, W : W + H_wm], dummy_f, dummy_f, dummy_f, dummy_f
                    )
                    z_0_targ = state_targ(norm_seq_o[:, W - 1], dummy, dummy, dummy, dummy)
                else:
                    z_sys_t_seq = sysid_targ.forward_sequence(norm_seq_d, seq_act)
                    z_fut_targ = state_targ(
                        norm_seq_o[:, W : W + H_wm],
                        norm_seq_d[:, W - 1 : W - 1 + H_wm],
                        seq_act[:, W - 1 : W - 1 + H_wm],
                        seq_act[:, W - 2 : W - 2 + H_wm],
                        z_sys_t_seq[:, 1:],
                        rho_ctx=store.rho_ctx,
                        has_static_ctx=store.has_static_ctx,
                    )
                    z_0_targ = state_targ(
                        norm_seq_o[:, W - 1],
                        norm_seq_d[:, W - 2],
                        seq_act[:, W - 2],
                        seq_act[:, W - 3],
                        z_sys_t_seq[:, 0],
                        rho_ctx=store.rho_ctx,
                        has_static_ctx=store.has_static_ctx,
                    )

            boot_w = torch.empty((E, B), dtype=torch.float32, device=dev).exponential_(1.0)
            boot_w = boot_w / (boot_w.mean(dim=-1, keepdim=True) + 1e-8)

            o_weights = 1.0 + 12.0 * store.rho_ctx
            kin_weights = torch.cat([o_weights, torch.ones_like(o_weights)], dim=-1)

            kin_pred_0 = world.decode_kinematics(z_0_wm)
            if kin_only_mode:
                err0 = kin_pred_0[:, obs_dim:] - norm_seq_d[:, W - 2]
                kin_loss = (0.25 * torch.log1p(4.0 * err0.pow(2))).mean()
            elif raw_obs_mode:
                kin_loss = torch.zeros((), dtype=torch.float32, device=dev)
            else:
                kin_0_tgt = torch.cat([norm_seq_o[:, W - 1], norm_seq_d[:, W - 2]], dim=-1)
                err0 = kin_pred_0 - kin_0_tgt
                kin_loss = (0.25 * torch.log1p(4.0 * err0.pow(2)) * kin_weights).mean()

            lat_loss = torch.zeros((), dtype=torch.float32, device=dev)
            rew_loss = torch.zeros((), dtype=torch.float32, device=dev)
            cont_loss = torch.zeros((), dtype=torch.float32, device=dev)
            nl_reg = torch.zeros((), dtype=torch.float32, device=dev)
            cos1_mean = torch.zeros((), dtype=torch.float32, device=dev)

            z_curr = z_0_wm.unsqueeze(0).expand(E, -1, -1)
            alive_mask = torch.ones((B,), dtype=torch.float32, device=dev)
            wm_norm = 0.0

            for k in range(H_wm):
                sw = 0.88 ** k
                wm_norm += sw
                mask_k = valid_wm[:, k] * alive_mask
                mk_sum = mask_k.sum() + 1e-6
                w_mk = boot_w * mask_k.unsqueeze(0)
                a_k = seq_act[:, (W - 1) + k]

                if kin_only_mode:
                    z_next, z_aff, r_nl, _, _, _ = world.step_ensemble(z_curr, a_k, return_affine=True)
                    _, r_logits, c_logits = world.step_ensemble(z_curr.detach(), a_k, return_affine=False)
                else:
                    z_next, z_aff, r_nl, r_logits, c_logits, _ = world.step_ensemble(
                        z_curr, a_k, return_affine=True
                    )

                r_tgt_probs = world.rew_dist.encode(fut_rew[:, k])
                ce_r = -torch.sum(r_tgt_probs.unsqueeze(0) * F.log_softmax(r_logits, dim=-1), dim=-1)
                rew_loss = rew_loss + sw * (ce_r * w_mk).sum() / (E * mk_sum)

                c_tgt = (1.0 - fut_term[:, k]).unsqueeze(0).expand(E, -1)
                bce_c = F.binary_cross_entropy_with_logits(c_logits, c_tgt, reduction="none")
                cont_loss = cont_loss + sw * (bce_c * w_mk).sum() / (E * mk_sum)

                nonterm_k = mask_k * (1.0 - fut_term[:, k])
                nt_sum = nonterm_k.sum() + 1e-6
                w_nt = boot_w * nonterm_k.unsqueeze(0)

                z_tgt_k = z_fut_targ[:, k].unsqueeze(0)
                sq_full = (z_next - z_tgt_k).pow(2).mean(dim=-1)
                sq_aff = (z_aff - z_tgt_k).pow(2).mean(dim=-1)
                lat_loss = lat_loss + sw * ((0.5 * sq_full + 0.5 * sq_aff) * w_nt).sum() / (E * nt_sum)
                nl_reg = nl_reg + sw * (r_nl.pow(2).mean(dim=-1) * w_nt).sum() / (E * nt_sum)

                if not raw_obs_mode:
                    kin_pred_k = world.decode_kinematics(z_next)
                    if kin_only_mode:
                        d_tgt_k = norm_seq_d[:, (W - 1) + k].unsqueeze(0).expand(E, -1, -1)
                        err_k = kin_pred_k[..., obs_dim:] - d_tgt_k
                        kin_err = (0.25 * torch.log1p(4.0 * err_k.pow(2))).mean(dim=-1)
                    else:
                        kin_tgt_k = torch.cat(
                            [norm_seq_o[:, W + k], norm_seq_d[:, (W - 1) + k]], dim=-1
                        ).unsqueeze(0).expand(E, -1, -1)
                        err_k = kin_pred_k - kin_tgt_k
                        kin_err = (0.25 * torch.log1p(4.0 * err_k.pow(2)) * kin_weights.view(1, 1, -1)).mean(dim=-1)
                    kin_loss = kin_loss + sw * (kin_err * w_nt).sum() / (E * nt_sum)

                if k == 0:
                    cos1 = torch.sum(z_next.mean(dim=0) * z_fut_targ[:, 0], dim=-1) / float(eff_latent_dim)
                    cos1_mean = (cos1.detach() * nonterm_k).sum() / nt_sum

                z_curr = z_next
                alive_mask = alive_mask * (1.0 - fut_term[:, k])

            lat_loss = lat_loss / wm_norm
            rew_loss = rew_loss / wm_norm
            cont_loss = cont_loss / wm_norm
            nl_reg = nl_reg / wm_norm
            if not raw_obs_mode:
                kin_loss = kin_loss / (1.0 + wm_norm)

            if (not raw_obs_mode) and (not kin_only_mode) and cfg.outcome_weight > 0.0:
                ov_sum = out_val.sum().clamp_min(1.0)
                with torch.no_grad():
                    r20_b = batch["r_out_20"]
                    r50_b = batch["r_out_50"]
                    out20_mean.mul_(0.98).add_(0.02 * ((r20_b * out_val).sum() / ov_sum))
                    out20_std.mul_(0.98).add_(0.02 * torch.clamp(r20_b.std(), min=1e-3))
                    out50_mean.mul_(0.98).add_(0.02 * ((r50_b * out_val).sum() / ov_sum))
                    out50_std.mul_(0.98).add_(0.02 * torch.clamp(r50_b.std(), min=1e-3))
                    std_r20 = torch.clamp((r20_b - out20_mean) / out20_std, -4.0, 4.0)
                    std_r50 = torch.clamp((r50_b - out50_mean) / out50_std, -4.0, 4.0)
                    out_tgt = torch.stack([std_r20, std_r50, batch["alive_50"] * 2.0 - 1.0], dim=-1)

                out_pred = world.outcome_linear(scale_grad(z_0_out, 0.35))
                out_err = F.smooth_l1_loss(out_pred, out_tgt, reduction="none", beta=0.5).mean(dim=-1)
                outcome_loss = cfg.outcome_weight * (out_err * out_val).sum() / ov_sum
            else:
                outcome_loss = torch.zeros((), dtype=torch.float32, device=dev)

            unif_loss = (
                torch.zeros((), dtype=torch.float32, device=dev)
                if raw_obs_mode
                else wang_isola_uniformity_loss(z_0_wm, world.sphere_radius, cfg.unif_weight)
            )

            # Held-Out Best-Neighbor Supervision for Cross-Row PFN Slope Refiner (100% CUDAGraph-safe!)
            sub_b = 64
            z_q = z_0_targ[:sub_b]
            pool_ho = retrieve_static_qbank_pool(
                z_q, store, cfg, batch["env_idx"][:sub_b], batch["t_idx"][:sub_b], k_rec=44, k_front=36
            )
            P_tot = 80
            n_ho = 16
            perm = torch.argsort(torch.rand((P_tot,), dtype=torch.float32, device=dev))
            ctx_idx = perm[n_ho:]
            ho_idx = perm[:n_ho]

            fit_ctx = fit_in_context_local_slope(
                query_z=z_q,
                nb_z=pool_ho["nb_z"][:, ctx_idx],
                nb_target=pool_ho["nb_dg"][:, ctx_idx],
                target_std=pool_ho["resid_std"],
                pfn_refiner=pfn_refiner,
                cfg=cfg,
                precomputed_sims=pool_ho["nb_s"][:, ctx_idx],
                nb_opt_ref=pool_ho["nb_g"][:, ctx_idx],
            )
            ho_z = pool_ho["nb_z"][:, ho_idx]
            ho_dg = pool_ho["nb_dg"][:, ho_idx]
            ho_g = pool_ho["nb_g"][:, ho_idx]
            ho_s = pool_ho["nb_s"][:, ho_idx]
            ho_dz = ho_z - ho_s.unsqueeze(-1) * z_q.unsqueeze(1)
            ho_pred = fit_ctx["v_ctx"].unsqueeze(1) + torch.bmm(
                ho_dz, fit_ctx["g_z"].unsqueeze(-1)
            ).squeeze(-1)
            sig_ho = fit_ctx["sig_loc"].unsqueeze(1).detach() + 1e-4
            std_err = (ho_pred - ho_dg) / sig_ho
            w_best = F.softmax(
                torch.clamp((ho_g - ho_g.mean(dim=-1, keepdim=True)) / (pool_ho["ret_std"] + 1e-4), -2.0, 2.0),
                dim=-1,
            )
            pfn_loss = 0.25 * torch.sum(
                w_best * F.smooth_l1_loss(std_err, torch.zeros_like(std_err), reduction="none", beta=0.5),
                dim=-1,
            ).mean()

            total_w_loss = (
                2.0 * lat_loss
                + 1.0 * kin_loss
                + 1.0 * rew_loss
                + 0.5 * cont_loss
                + 0.02 * nl_reg
                + outcome_loss
                + unif_loss
                + pfn_loss
            )

            world_opt.zero_grad(set_to_none=False)
            total_w_loss.backward()
            if iter_i == cfg.iters_per_chunk - 1:
                w_gnorm = _grad_norm_tensor(all_world_params)
            nn.utils.clip_grad_norm_(all_world_params, cfg.max_grad_norm, foreach=use_foreach)
            world_opt.step()

            with torch.no_grad():
                if sys_p_t:
                    torch._foreach_lerp_(sys_tp_t, sys_p_t, cfg.ema_tau)
                if st_p_t:
                    torch._foreach_lerp_(st_tp_t, st_p_t, cfg.ema_tau)

            # ------------------------------------------------------------------
            # Step 2: 100% Zero-Bellman Realized-Memory Potential & 1-Hop DAG Advantage
            # (Strictly separated from stationary \Phi_\psi to preserve physics manifold!)
            # ------------------------------------------------------------------
            z_0 = z_0_targ
            a_buf = seq_act[:, W - 1]
            with torch.no_grad():
                z_after50 = store.encode_windows(
                    batch["after50_obs"], batch["after50_act"], sysid_targ, state_targ
                )
                v_tail_np, conf_np = query_static_qbank_tail(z_after50, batch["ep_id"], store, cfg)
                v_rate_self = batch["r_out_50"] / torch.clamp(1.0 - batch["disc_50"], min=0.02)
                y_live_np = batch["r_out_50"] + batch["disc_50"] * (
                    conf_np * v_tail_np + (1.0 - conf_np) * v_rate_self
                )
                y_zb_val = torch.where(batch["is_comp"], batch["stitched_g"], y_live_np)

                z_13_cat = torch.cat([z_0, z_fut_targ[:, 0], z_fut_targ[:, 2]], dim=0)
                bl1_all, bl2_all = mem_val_base_ema.forward_logits(z_13_cat)
                v_ema_all = 0.5 * (world.val_dist.decode(bl1_all) + world.val_dist.decode(bl2_all))
                v_base_same, v_ema_1, v_ema_3 = torch.chunk(v_ema_all, 3, dim=0)

                c_0_real = 1.0 - fut_term[:, 0]
                q1_dag = fut_rew[:, 0] + (cfg.gamma * c_0_real) * v_ema_1

                v1_m = valid_wm[:, 1]
                v2_m = valid_wm[:, 2]
                c_1_real = 1.0 - v1_m * fut_term[:, 1]
                c_2_real = 1.0 - v2_m * fut_term[:, 2]
                r_3_real = (
                    fut_rew[:, 0]
                    + cfg.gamma * c_0_real * v1_m * fut_rew[:, 1]
                    + (cfg.gamma ** 2) * c_0_real * c_1_real * v2_m * fut_rew[:, 2]
                )
                steps_3 = (1.0 + v1_m + v2_m).long()
                disc_3_real = store.gamma_pows[steps_3] * (c_0_real * c_1_real * c_2_real)
                v_boot_3 = torch.where(v2_m > 0.5, v_ema_3, v_ema_1)
                q3_dag = r_3_real + disc_3_real * v_boot_3

                c_ret_long = torch.where(
                    y_zb_val >= q3_dag,
                    torch.full_like(y_zb_val, 0.85),
                    torch.clamp(torch.exp(-1.5 * batch["expl_50"]), min=0.15),
                )
                w1 = cfg.dag_w_1step
                w3 = cfg.dag_w_3step
                wL = cfg.dag_w_stitched * c_ret_long
                y_act_dag = (w1 * q1_dag + w3 * q3_dag + wL * y_zb_val) / (w1 + w3 + wL)

                raw_adv = y_act_dag - v_base_same
                centered_adv = (raw_adv - raw_adv.mean()).abs()
                sorted_adv, _ = torch.sort(centered_adv)
                p90_adv = torch.clamp(sorted_adv[idx90], min=cfg.adv_scale_min)
                d_sa = scale_ema_decay
                adv_scale_sa.copy_(d_sa * adv_scale_sa + (1.0 - d_sa) * p90_adv)
                std_adv_tgt = torch.clamp(raw_adv / adv_scale_sa, cfg.adv_bmin, cfg.adv_bmax)

            vl1, vl2 = world.mem_val.forward_logits(z_0)
            za_0 = torch.cat([z_0, a_buf], dim=-1)
            al1 = world.a_head1(world.a_trunk1(za_0))
            al2 = world.a_head2(world.a_trunk2(za_0))

            bv1 = (torch.empty((B,), dtype=torch.float32, device=dev).exponential_(1.0) * out_val) + 1e-4
            bv2 = (torch.empty((B,), dtype=torch.float32, device=dev).exponential_(1.0) * out_val) + 1e-4

            with torch.no_grad():
                v_now = 0.5 * (world.val_dist.decode(vl1) + world.val_dist.decode(vl2))
                w_val_exp = 2.0 * torch.where(
                    y_zb_val >= v_now,
                    torch.full_like(y_zb_val, cfg.expectile_val),
                    torch.full_like(y_zb_val, 1.0 - cfg.expectile_val),
                )
                a_now = 0.5 * (world.adv_dist.decode_standardized(al1) + world.adv_dist.decode_standardized(al2))
                w_adv_exp = 2.0 * torch.where(
                    std_adv_tgt >= a_now,
                    torch.full_like(std_adv_tgt, cfg.expectile_adv),
                    torch.full_like(std_adv_tgt, 1.0 - cfg.expectile_adv),
                )

            v_loss = world.val_dist.loss(vl1, y_zb_val, weights=bv1 * w_val_exp) + world.val_dist.loss(
                vl2, y_zb_val, weights=bv2 * w_val_exp
            )
            a_loss = world.adv_dist.loss(al1, std_adv_tgt, weights=bv1 * w_adv_exp) + world.adv_dist.loss(
                al2, std_adv_tgt, weights=bv2 * w_adv_exp
            )

            zb_pot_opt.zero_grad(set_to_none=False)
            (v_loss + 0.75 * a_loss).backward()
            nn.utils.clip_grad_norm_(zb_pot_params, cfg.max_grad_norm, foreach=use_foreach)
            zb_pot_opt.step()

            with torch.no_grad():
                torch._foreach_lerp_(mv_ema_p_t, mv_p_t, cfg.val_base_ema_tau)

            # ------------------------------------------------------------------
            # Step 3: Module 2 & 3 In-Context Woodbury Tangent + H=3 Smooth Rollout
            # ------------------------------------------------------------------
            alpha_val = log_alpha.exp().detach()
            sa_cur = torch.clamp(adv_scale_sa.detach(), min=cfg.adv_scale_min)

            with torch.no_grad():
                local_pool = retrieve_static_qbank_pool(
                    z_0, store, cfg, batch["env_idx"], batch["t_idx"]
                )
                u_ema_0, _ = policy_ema(z_0)

            g_a_0, tan_info = compute_pace_tangent_direction(
                z_0, u_ema_0, world, pfn_refiner, local_pool, cfg, adv_scale_sa=sa_cur
            )
            dg_z_1 = tan_info["dg_z_1"]
            dg_a_mem = tan_info["g_a_mem"]
            hz1_ref = tan_info["hat_z1"]
            top4_0 = tan_info["top4_cos"]

            xi_0 = torch.randn((B, act_dim), dtype=torch.float32, device=dev)
            a_samp_0, a_online_0, _, logp_0, lstd_0 = policy.sample_action_and_mode(z_0, custom_noise=xi_0)

            zn_dt_1, rl_dt_0, cl_dt_0 = world.step_ensemble(z_0, a_online_0)
            r_dt_0 = world.rew_dist.decode(rl_dt_0)
            c_dt_0 = torch.sigmoid(cl_dt_0)
            unc_dt_0 = zn_dt_1.var(dim=0, unbiased=False).mean(dim=-1)
            u_dt_1_act, _ = policy(zn_dt_1)
            a_dt_1 = torch.tanh(u_dt_1_act)

            r_st_l, c_st_l, z_st_l, a_st_l, a_mode_l, unc_st_l, lp_l = [], [], [], [], [], [], []
            a_mode_l.append(a_online_0.unsqueeze(0).expand(E, -1, -1))
            lp_l.append(logp_0.unsqueeze(0).expand(E, -1))

            zn_st_1, rl_st_0, cl_st_0 = world.step_ensemble(z_0, a_samp_0)
            r_st_l.append(world.rew_dist.decode(rl_st_0))
            c_st_l.append(torch.sigmoid(cl_st_0))
            unc_st_l.append(zn_st_1.var(dim=0, unbiased=False).mean(dim=-1))
            z_st = zn_st_1

            for _k in range(1, H_roll):
                xi_k = torch.randn((1, B, act_dim), dtype=torch.float32, device=dev).expand(E, -1, -1)
                a_sk, a_mk, _, lp_k, _ = policy.sample_action_and_mode(z_st, custom_noise=xi_k)
                z_st_l.append(z_st)
                a_st_l.append(a_sk)
                a_mode_l.append(a_mk)
                lp_l.append(lp_k)

                z_st_in = scale_grad(z_st, cfg.horizon_grad_decay)
                zn_st, rl_st, cl_st = world.step_ensemble(z_st_in, a_sk)
                r_st_l.append(world.rew_dist.decode(rl_st))
                c_st_l.append(torch.sigmoid(cl_st))
                unc_st_l.append(zn_st.var(dim=0, unbiased=False).mean(dim=-1))
                z_st = zn_st

            xi_H = torch.randn((1, B, act_dim), dtype=torch.float32, device=dev).expand(E, -1, -1)
            a_sH, a_mH, _, lp_H, _ = policy.sample_action_and_mode(z_st, custom_noise=xi_H)
            z_st_l.append(z_st)
            a_st_l.append(a_sH)
            a_mode_l.append(a_mH)
            lp_l.append(lp_H)

            # Single fused Zero-Bellman Dueling U^{ZB} query including same-state buffer reference `a_buf`!
            z_flat_q = torch.cat(
                [
                    z_0,
                    z_0,
                    z_0,
                    torch.cat(z_st_l, dim=0).reshape(-1, eff_latent_dim),
                    zn_dt_1.reshape(-1, eff_latent_dim),
                ],
                dim=0,
            )
            a_flat_q = torch.cat(
                [
                    a_samp_0,
                    a_online_0,
                    a_buf,
                    torch.cat(a_st_l, dim=0).reshape(-1, act_dim),
                    a_dt_1.reshape(-1, act_dim),
                ],
                dim=0,
            )
            u_flat_q = world.conservative_dueling_zb(z_flat_q, a_flat_q, sa_cur)
            u_st_0 = u_flat_q[:B].unsqueeze(0).expand(E, -1)
            u_dt_0 = u_flat_q[B : 2 * B].unsqueeze(0).expand(E, -1)
            u_ref_0 = u_flat_q[2 * B : 3 * B].detach()
            rem_u = u_flat_q[3 * B :]
            u_st_fut = rem_u[: H_roll * E * B].reshape(H_roll, E, B)
            u_dt_1 = rem_u[H_roll * E * B :].reshape(E, B)

            u_st_1_ctx = u_st_fut[0] + torch.sum(dg_z_1.unsqueeze(0) * (z_st_l[0] - hz1_ref.unsqueeze(0)), dim=-1)
            u_dt_1_ctx = u_dt_1 + torch.sum(dg_z_1.unsqueeze(0) * (zn_dt_1 - hz1_ref.unsqueeze(0)), dim=-1)

            cum_d_st = torch.ones((E, B), dtype=torch.float32, device=dev)
            cum_r_st = torch.zeros((E, B), dtype=torch.float32, device=dev)
            g_st_h = [u_st_0]
            for k in range(H_roll):
                un = u_st_1_ctx if k == 0 else u_st_fut[k]
                c_eff = torch.where(un.detach() >= 0.0, c_st_l[k], c_st_l[k].detach())
                cum_r_st = cum_r_st + cum_d_st * r_st_l[k]
                cum_d_st = cum_d_st * (cfg.gamma * c_eff)
                g_st_h.append(cum_r_st + cum_d_st * un)
            g_stoch = torch.sum(lam_weights[:, None, None] * torch.stack(g_st_h, dim=0), dim=0).mean(dim=0)

            c_eff_dt = torch.where(u_dt_1_ctx.detach() >= 0.0, c_dt_0, c_dt_0.detach())
            g_det = ((1.0 - lam_p) * u_dt_0 + lam_p * (r_dt_0 + cfg.gamma * c_eff_dt * u_dt_1_ctx)).mean(dim=0)

            w_det = float(cfg.det_centerline_weight)
            mem_act_term = cfg.mem_act_grad_blend * (
                (1.0 - w_det) * torch.sum(dg_a_mem * a_samp_0, dim=-1)
                + w_det * torch.sum(dg_a_mem * a_online_0, dim=-1)
            )
            g_comb = (1.0 - w_det) * g_stoch + w_det * g_det + mem_act_term

            unc_comb = (1.0 - w_det) * torch.stack(unc_st_l, dim=0).mean(dim=0) + w_det * unc_dt_0
            a_mode_stack = torch.stack(a_mode_l, dim=0)
            slew_loss = (a_mode_stack[1:] - a_mode_stack[:-1]).pow(2).mean()
            lp_mean = torch.stack(lp_l, dim=0).mean(dim=(0, 1))

            # Exact directional action-Jacobian norm self-normalization (95th-pct + 0.30*SA prevents sparse-batch blowup!)
            with torch.no_grad():
                j1_st_d = ((1.0 - lam_p) * u_st_0 + lam_p * g_st_h[1]).mean(dim=0).detach()
                j1_dt_d = g_det.detach()
                da_rms = torch.sqrt((a_samp_0 - a_online_0).detach().pow(2).mean(dim=-1) + 1e-6) + 0.03
                dir_jac = (j1_st_d - j1_dt_d).abs() / da_rms
                s_jac, _ = torch.sort(dir_jac)
                idx95 = min(B - 1, int(0.95 * (B - 1)))
                p95_jac = torch.clamp(torch.maximum(s_jac[idx95], 0.30 * sa_cur), min=cfg.adv_scale_min)
                d_rs = scale_ema_decay
                roll_scale_ema.copy_(d_rs * roll_scale_ema + (1.0 - d_rs) * p95_jac)
                scale_ema_decay.fill_(0.97)
                r_scale = torch.clamp(roll_scale_ema.detach(), min=cfg.adv_scale_min)

            rollout_loss = (
                -((g_comb - u_ref_0) / r_scale).mean()
                + cfg.beta_unc * unc_comb.mean()
                + cfg.slew_penalty * slew_loss
                + (alpha_val * lp_mean).mean()
            )

            with torch.no_grad():
                a_base = torch.tanh(u_ema_0)
                a_half = torch.tanh(u_ema_0 + 0.5 * cfg.eta_distill * g_a_0)
                a_full = torch.tanh(u_ema_0 + cfg.eta_distill * g_a_0)
                cands = torch.stack([a_base, a_half, a_full, a_buf], dim=1)  # [B, 4, d_a]

                z_rep = z_0.unsqueeze(1).expand(B, 4, -1)
                u0_c = world.conservative_dueling_zb(z_rep, cands, sa_cur)
                zn_c, rl_c, cl_c = world.step_ensemble(
                    z_rep.reshape(B * 4, -1), cands.reshape(B * 4, act_dim)
                )
                r_c = world.rew_dist.decode(rl_c).mean(dim=0).reshape(B, 4)
                c_c = torch.sigmoid(cl_c).mean(dim=0).reshape(B, 4)
                unc_c = zn_c.var(dim=0, unbiased=False).mean(dim=-1).reshape(B, 4)
                zm_c = sphere_project(zn_c.mean(dim=0), world.sphere_radius).reshape(B, 4, eff_latent_dim)

                v_sm_c = world.conservative_mem_value(zm_c)
                dv_c = tan_info["alpha_supp"].unsqueeze(1) * tan_info["dv_ctx_1"].unsqueeze(1) + torch.sum(
                    dg_z_1.unsqueeze(1) * (zm_c - hz1_ref.unsqueeze(1)), dim=-1
                )
                mem_a_bonus = cfg.mem_act_grad_blend * torch.sum(
                    dg_a_mem.unsqueeze(1) * (cands - a_base.unsqueeze(1)), dim=-1
                )
                q_c = (
                    0.40 * u0_c
                    + 0.60 * (r_c + cfg.gamma * c_c * (v_sm_c + dv_c))
                    + mem_a_bonus
                    - cfg.beta_unc * sa_cur * unc_c
                )
                buf_ok = y_act_dag > (v_base_same + 0.15 * sa_cur)
                q_c[:, 3] = torch.where(buf_ok, q_c[:, 3], q_c[:, 0] - 1e6)

                best_q, best_idx = q_c.max(dim=-1)
                adv_q = F.relu(best_q - q_c[:, 0])
                w_pos = torch.clamp(adv_q / sa_cur, 0.0, 2.0)
                a_plus = torch.gather(
                    cands, dim=1, index=best_idx.view(B, 1, 1).expand(B, 1, act_dim)
                ).squeeze(1)
                pos_frac = (w_pos > 0.02).float().mean()

            distill_loss = cfg.distill_weight * torch.mean(
                w_pos * (a_online_0 - a_plus).pow(2).mean(dim=-1)
            )

            total_pol_loss = rollout_loss + distill_loss
            policy_opt.zero_grad(set_to_none=False)
            total_pol_loss.backward(inputs=policy_params)
            if iter_i == cfg.iters_per_chunk - 1:
                p_gnorm = _grad_norm_tensor(policy_params)
            nn.utils.clip_grad_norm_(policy_params, cfg.max_grad_norm, foreach=use_foreach)
            policy_opt.step()

            alpha_loss = -(log_alpha * (logp_0.detach() + target_ent_per_dim)).mean()
            alpha_opt.zero_grad(set_to_none=False)
            alpha_loss.backward()
            alpha_opt.step()

            with torch.no_grad():
                log_alpha.clamp_(math.log(1e-4), math.log(0.20))
                torch._foreach_lerp_(pol_ema_p_t, pol_p_t, cfg.policy_ema_tau)
                if iter_i == cfg.iters_per_chunk - 1:
                    diag_gpu[0] = total_w_loss.detach()
                    diag_gpu[1] = cos1_mean.detach()
                    diag_gpu[2] = w_gnorm.detach()
                    diag_gpu[3] = pfn_loss.detach()
                    diag_gpu[4] = total_pol_loss.detach()
                    diag_gpu[5] = p_gnorm.detach()
                    diag_gpu[6] = lstd_0.mean().detach()
                    diag_gpu[7] = log_alpha.exp().detach().squeeze(0)
                    diag_gpu[8] = v_base_same.mean().detach()
                    diag_gpu[9] = top4_0.mean().detach()
                    diag_gpu[10] = pos_frac.detach()
                    diag_gpu[11] = sa_cur

    learner_graph: Optional[torch.cuda.CUDAGraph] = None
    act_graph: Optional[torch.cuda.CUDAGraph] = None
    fast_prior_graph: Optional[torch.cuda.CUDAGraph] = None

    # Static GPU buffers for CUDAGraph-captured live collection (~0.03 ms prior / ~0.18 ms tangent!)
    live_ho_buf = torch.zeros((N_envs, W, obs_dim), dtype=torch.float32, device=dev)
    live_ha_buf = torch.zeros((N_envs, W - 1, act_dim), dtype=torch.float32, device=dev)
    live_eps_buf = torch.zeros((N_envs, act_dim), dtype=torch.float32, device=dev)
    live_ga_cache = torch.zeros((N_envs, act_dim), dtype=torch.float32, device=dev)
    live_a_out = torch.zeros((N_envs, act_dim), dtype=torch.float32, device=dev)
    live_expl_out = torch.zeros((N_envs,), dtype=torch.float32, device=dev)

    def run_live_tangent_act_step() -> None:
        with torch.no_grad():
            z_lv = store.encode_windows(live_ho_buf, live_ha_buf, sysid_targ, state_targ)
            u_lv, lstd_lv = policy_ema(z_lv)
        if cfg.eta_collect > 0.0:
            pool_lv = retrieve_static_qbank_pool(z_lv, store, cfg)
            ga_lv, _ = compute_pace_tangent_direction(
                z_lv, u_lv, world, pfn_refiner, pool_lv, cfg, adv_scale_sa=adv_scale_sa
            )
            with torch.no_grad():
                live_ga_cache.copy_(ga_lv)
                u_ctr = u_lv + cfg.eta_collect * live_ga_cache
        else:
            u_ctr = u_lv
        with torch.no_grad():
            a_ctr = torch.tanh(u_ctr)
            std_lv = torch.clamp(lstd_lv.exp(), min=cfg.min_expl_std)
            a_ex = torch.tanh(u_ctr + std_lv * live_eps_buf)
            live_a_out.copy_(a_ex)
            live_expl_out.copy_((a_ex - a_ctr).pow(2).mean(dim=-1))

    def run_live_cached_act_step() -> None:
        with torch.no_grad():
            z_lv = store.encode_windows(live_ho_buf, live_ha_buf, sysid_targ, state_targ)
            u_lv, lstd_lv = policy_ema(z_lv)
            u_ctr = u_lv + cfg.eta_collect * live_ga_cache
            a_ctr = torch.tanh(u_ctr)
            std_lv = torch.clamp(lstd_lv.exp(), min=cfg.min_expl_std)
            a_ex = torch.tanh(u_ctr + std_lv * live_eps_buf)
            live_a_out.copy_(a_ex)
            live_expl_out.copy_((a_ex - a_ctr).pow(2).mean(dim=-1))

    def capture_learner_and_act_graphs() -> Tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph, torch.cuda.CUDAGraph]:
        store.ctx_locked = True
        for p in all_world_params + zb_pot_params + policy_params + [log_alpha]:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        run_learner_cycle()
        run_live_tangent_act_step()
        run_live_cached_act_step()
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(2):
                run_learner_cycle()
                run_live_tangent_act_step()
                run_live_cached_act_step()
        torch.cuda.current_stream().wait_stream(side_stream)
        gl = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gl):
            run_learner_cycle()
        ga = torch.cuda.CUDAGraph()
        with torch.cuda.graph(ga):
            run_live_tangent_act_step()
        gp = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gp):
            run_live_cached_act_step()
        return gl, ga, gp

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

    eval_actor0 = build_pace_eval_actor(
        sysid_targ, state_targ, world, pfn_refiner, policy_ema, store, obs_rms, delta_rms, adv_scale_sa, cfg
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
            f"[{cfg.algo_name} | {task_id} | seed={seed}] step=0/{budget_steps} "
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
    seeded_live = False

    next_obs_buf = np.empty_like(obs)
    rew_buf = np.empty((N_envs,), dtype=np.float32)
    term_buf = np.empty((N_envs,), dtype=np.float32)
    done_buf = np.empty((N_envs,), dtype=bool)
    expl_buf = np.empty((N_envs,), dtype=np.float32)

    while env_steps < budget_steps:
        chunk_steps = min(int(cfg.collect_steps_per_env), (budget_steps - env_steps) // N_envs)
        for c_step_i in range(chunk_steps):
            ar_noise = ar_rhos * ar_noise + ar_innovs * rng.standard_normal((N_envs, act_dim)).astype(np.float32)
            if env_steps < effective_warmup:
                acts = np.tanh(1.15 * ar_noise).astype(np.float32)
                expl_buf.fill(0.25)
            else:
                live_ho_buf.copy_(torch.as_tensor(obs_win, dtype=torch.float32))
                live_ha_buf.copy_(torch.as_tensor(act_win, dtype=torch.float32))
                live_eps_buf.copy_(torch.as_tensor(ar_noise, dtype=torch.float32))
                refresh_tan = (chunk_count % 2 == 0) and (c_step_i == 0)
                if use_graph and act_graph is not None and fast_prior_graph is not None:
                    if refresh_tan:
                        act_graph.replay()
                    else:
                        fast_prior_graph.replay()
                else:
                    if refresh_tan:
                        run_live_tangent_act_step()
                    else:
                        run_live_cached_act_step()
                acts = live_a_out.cpu().numpy().astype(np.float32, copy=False)
                expl_buf[:] = live_expl_out.cpu().numpy()

            for i, e in enumerate(envs):
                no, r, term, trunc, _ = e.step(acts[i])
                next_obs_buf[i] = no
                rew_buf[i] = float(r)
                term_buf[i] = 1.0 if term else 0.0
                done_buf[i] = bool(term or trunc)

            deltas = next_obs_buf - obs
            obs_rms.update(next_obs_buf)
            delta_rms.update(deltas)

            store.add_step_batch(
                obs=obs,
                act=acts,
                rew=rew_buf,
                next_obs=next_obs_buf,
                term=term_buf,
                done=done_buf,
                expl_dev=expl_buf,
                sysid_targ=sysid_targ,
                state_targ=state_targ,
                world=world,
                insert_to_memory=True,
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
                    obs_rms.update(ro[None, :])
                    obs_win[i] = ro[None, :]
                    act_win[i].fill(0.0)
                    ar_noise[i] = rng.standard_normal((act_dim,)).astype(np.float32)
                    live_ga_cache[i].zero_()

            env_steps += N_envs

        store._sync_gpu_ptrs()
        store.sync_normalization(obs_rms, delta_rms, cfg.obs_clip, cfg.delta_clip)
        chunk_count += 1

        if env_steps >= effective_warmup:
            if not seeded_live:
                store.seed_initial_live_segments_if_empty(sysid_targ, state_targ, world=world)
                seeded_live = True

            if chunk_count % int(cfg.reencode_every_chunks) == 0:
                store.reencode_and_stitch(sysid_targ, state_targ, world=world)
            elif chunk_count % 50 == 0:
                store.refresh_memory_residuals(world)

            if use_graph:
                if learner_graph is None:
                    learner_graph, act_graph, fast_prior_graph = capture_learner_and_act_graphs()
                    total_world_updates += 3 * cfg.iters_per_chunk
                    total_policy_updates += 3 * cfg.iters_per_chunk
                else:
                    learner_graph.replay()
                    total_world_updates += cfg.iters_per_chunk
                    total_policy_updates += cfg.iters_per_chunk
            else:
                run_learner_cycle()
                total_world_updates += cfg.iters_per_chunk
                total_policy_updates += cfg.iters_per_chunk

        while env_steps >= next_eval_step:
            store.reencode_and_stitch(sysid_targ, state_targ, world=world)
            diag_cpu = diag_gpu.detach().cpu().numpy()
            if not np.all(np.isfinite(diag_cpu)):
                nan_detected = True
                raise FloatingPointError(f"NaN/Inf detected in PACE diagnostics at step {env_steps}: {diag_cpu}")

            eval_actor = build_pace_eval_actor(
                sysid_targ, state_targ, world, pfn_refiner, policy_ema, store,
                obs_rms, delta_rms, adv_scale_sa, cfg,
            )
            ev = evaluate_policy(task_id, eval_actor, num_episodes=cfg.eval_episodes)
            elapsed = float(time.perf_counter() - t_start)
            sps = float(env_steps / max(elapsed, 1e-6))

            ckpt = {
                "step": int(next_eval_step),
                "wall_time_sec": round(elapsed, 2),
                "sps": round(sps, 1),
                "mem_size": int(store.mem_size),
                "frontier_eps": int(len(store.frontier_records)),
                "world_loss": round(float(diag_cpu[0]), 4),
                "wm_cos1": round(float(diag_cpu[1]), 4),
                "world_grad_norm": round(float(diag_cpu[2]), 3),
                "pfn_loss": round(float(diag_cpu[3]), 4),
                "policy_grad_norm": round(float(diag_cpu[5]), 3),
                "policy_log_std": round(float(diag_cpu[6]), 3),
                "alpha": round(float(diag_cpu[7]), 5),
                "v_ctx_mean": round(float(diag_cpu[8]), 3),
                "mem_top4_cos": round(float(diag_cpu[9]), 4),
                "pos_adv_frac": round(float(diag_cpu[10]), 3),
                "adv_scale": round(float(diag_cpu[11]), 4),
                "detected_ctx_coords": round(float(store.detected_ctx_count), 2),
                **ev,
            }
            checkpoints.append(ckpt)
            if verbose:
                succ_str = f" Succ={ev['success_rate']:.1%}" if "success_rate" in ev else ""
                print(
                    f"[{cfg.algo_name} | {task_id} | seed={seed}] step={next_eval_step}/{budget_steps} "
                    f"IQM={ev['iqm_return']:.2f} Mean={ev['mean_return']:.2f}±{ev['std_return']:.1f}{succ_str} | "
                    f"Vmem={diag_cpu[8]:.2f} SA={diag_cpu[11]:.3f} cos1={diag_cpu[1]:.3f} "
                    f"mcos={diag_cpu[9]:.3f} ctxD={store.detected_ctx_count:.1f} M={store.mem_size} "
                    f"gnorm=({diag_cpu[2]:.2f},{diag_cpu[5]:.2f}) SPS={sps:.0f} t={elapsed:.1f}s",
                    flush=True,
                )

            if save_results and budget_override is None:
                save_run_result(
                    algo_name=cfg.algo_name,
                    task_id=task_id,
                    seed=seed,
                    checkpoints=checkpoints,
                    config={**asdict(cfg), "obs_dim": obs_dim, "act_dim": act_dim, "eff_latent_dim": eff_latent_dim},
                    extra_metrics={
                        "total_world_updates": total_world_updates,
                        "total_policy_updates": total_policy_updates,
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
            config={**asdict(cfg), "obs_dim": obs_dim, "act_dim": act_dim, "eff_latent_dim": eff_latent_dim},
            extra_metrics={
                "total_world_updates": total_world_updates,
                "total_policy_updates": total_policy_updates,
                "mem_size": store.mem_size,
                "detected_ctx_coords": round(float(store.detected_ctx_count), 2),
                "nan_detected": nan_detected,
                "final_sps": round(float(budget_steps / max(total_wall, 1e-6)), 1),
            },
            results_root=results_root,
        )
        if verbose:
            print(f"[{cfg.algo_name} | {task_id} | seed={seed}] Saved -> {out_path}", flush=True)

    ckpt_file = None
    if save_ckpt:
        ckpt_file = results_root / cfg.algo_name / "checkpoints" / f"{task_id}_seed{seed}.pt"
        save_pace_checkpoint(
            ckpt_file,
            task_id,
            seed,
            cfg,
            obs_dim,
            act_dim,
            obs_rms,
            delta_rms,
            adv_scale_sa,
            sysid_targ,
            state_targ,
            world,
            pfn_refiner,
            policy_ema,
        )
        if verbose:
            print(f"[{cfg.algo_name} | {task_id} | seed={seed}] Saved ckpt -> {ckpt_file}", flush=True)

    return {
        "algo": cfg.algo_name,
        "task_id": task_id,
        "seed": seed,
        "out_path": str(out_path) if out_path else None,
        "ckpt_path": str(ckpt_file) if ckpt_file else None,
        "checkpoints": checkpoints,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PACE: Predictive Action-Tangent & Context-Extrapolation")
    p.add_argument(
        "--algo",
        type=str,
        default="pace_pfn",
        choices=["pace_pfn", "pace_raw_obs", "pace_kin_only"],
    )
    p.add_argument("--task", type=str, required=True, choices=ALL_TASKS)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--budget-steps", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--save-ckpt", action="store_true")
    p.add_argument("--results-root", type=str, default=str(RESULTS_ROOT))
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = PACEConfig(algo_name=args.algo)
    save_flag = not args.no_save
    for s in args.seeds:
        train_pace(
            task_id=args.task,
            seed=int(s),
            cfg=cfg,
            device=args.device,
            budget_override=args.budget_steps,
            eval_interval_override=args.eval_interval,
            save_results=save_flag,
            save_ckpt=bool(args.save_ckpt),
            results_root=Path(args.results_root),
            verbose=True,
        )


if __name__ == "__main__":
    main()
