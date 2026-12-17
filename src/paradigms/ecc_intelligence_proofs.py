r"""
Three-System Epistemic Counterfactual Control (ECC) — Decision-Intelligence Proofs.

Proves why Three-System Epistemic Counterfactual Control (`ECC`) is a fundamentally smarter
decision-maker than BOTH orthodox reflexive RL (`PPO+GAE`, `SimBa-SAC` / `SimBaV2-SAC`) AND
orthodox 0th-order model-based planning (`TD-MPC2`-style MPPI without episodic surprise memory
or regime-adaptive epistemic valence):

  * System 1 — Amortized Hyperspherical Locally-Linear + `SimBaV2` Action-Sequence Prior
    `\pi_\theta(A_{t:t+H} | h_t, z_t)` over Zero-JEPA Decomposed Predictive State Representation
    (`D-PSR`, `z_t in S^{127}`).
  * System 2 — `H = 3, K = 2` Analytical First-Order Counterfactual Trajectory Steering over
    decomposed action-steered dynamics `\hat{z}_{t+1} = norm(f_drift(z_t) + G_steer(z_t, a_t))`
    and `M = 3` ensemble multi-horizon (`N = 1, 5, 20, 50`) + Nyquist-Vernier outcome predictors,
    modulated by Regime-Adaptive Epistemic Valence `\lambda_ep(z_t) in [-0.35, +0.35]`:
      - `+0.35` (Active Epistemic Curiosity) when `U(z_t) < running_Q35` and survival is stable,
      - `-0.35` (Active Epistemic Caution / Cliff Avoidance) when `U(z_t) > running_Q65` or
        survival drop gradient is steep.
  * System 3 — Live Episodic Surprise-Residual Memory `M_live`:
      `(z_i, a_i, \Delta U_i = Y_real - \mu_U(z_i, a_i))`
    paired with closed-form delay-agnostic in-context actuation ridge calibration `(M_ctx, b_ctx)`
    and batched `64 x 64` Woodbury kernel-ridge tangent correction `\Delta U_mem(z, a)` feeding
    directly into System-2 Counterfactual Steering with 100% frozen neural weights
    (`requires_grad = False`, exact bitwise `max |p_after - p_before| == 0.0`).
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import gymnasium as gym
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

from src.baselines.ppo import PPOActorCritic, PPOConfig, build_eval_actor as build_ppo_actor
from src.common.building_blocks import (
    RunningMeanStd,
    set_global_seed,
    symexp,
    symlog,
)
from src.envs.suite import ALL_TASKS, TASK_SPECS, make_env, make_vec_env
from src.eval.protocol import (
    EvalActor,
    bootstrap_ci,
    compute_iqm,
    evaluate_policy,
    save_run_result,
)

PROOF_RESULTS_ROOT = Path("/data/jiefeng/agent-exploration/rl/results/ecc_intelligence_proofs")
STUDY_A_VARIANTS: Tuple[str, ...] = (
    "s1_reflex_only",
    "s2_mppi_zeroth",
    "s2_greedy_no_epistemic",
    "s2_fixed_optimism",
    "ecc_adaptive_epistemic",
)
STUDY_A_TASKS: Dict[str, int] = {
    "humanoid": 300_000,
    "dmc_humanoid_walk": 300_000,
    "mw_peg_insert": 300_000,
    "dmc_cartpole_sparse": 200_000,
}
STUDY_B_TASKS: Tuple[str, ...] = (
    "walker2d_posonly",
    "halfcheetah_latentphys",
    "mw_peg_insert",
)


# ==============================================================================
# 1. Verified Hyperspherical (SimBaV2) & ExactSymExp Distributional Primitives
# ==============================================================================


def hypersphere_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return F.normalize(x, p=2.0, dim=-1, eps=eps)


def scale_grad(x: torch.Tensor, factor: float) -> torch.Tensor:
    if factor == 1.0:
        return x
    if factor == 0.0:
        return x.detach()
    return x * factor + x.detach() * (1.0 - factor)


def safe_atanh(a: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    ac = torch.clamp(a, -1.0 + eps, 1.0 - eps)
    return 0.5 * (torch.log1p(ac) - torch.log1p(-ac))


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

    def loss_from_probs(
        self,
        logits: torch.Tensor,
        tgt_probs: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        ce = -torch.sum(tgt_probs * log_probs, dim=-1)
        if weights is not None:
            return torch.mean(ce * weights)
        return torch.mean(ce)


class SimBaV2UnitLinear(nn.Module):
    """Bias-free trunk linear layer whose rows live strictly on the unit hypersphere."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        w = torch.empty(int(out_dim), int(in_dim))
        nn.init.orthogonal_(w, gain=1.0)
        w = F.normalize(w, p=2.0, dim=-1, eps=1e-8)
        self.weight = nn.Parameter(w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class BatchedSimBaV2UnitLinear(nn.Module):
    """Batched ensemble (`[M, in_dim, out_dim]`) bias-free trunk linear layer with unit-norm columns."""

    def __init__(self, ensemble_size: int, in_dim: int, out_dim: int):
        super().__init__()
        self.ensemble_size = int(ensemble_size)
        self.weight = nn.Parameter(torch.empty(self.ensemble_size, int(in_dim), int(out_dim)))
        for m in range(self.ensemble_size):
            w = torch.empty(int(out_dim), int(in_dim))
            nn.init.orthogonal_(w, gain=1.0)
            w = F.normalize(w, p=2.0, dim=-1, eps=1e-8)
            self.weight.data[m].copy_(w.t())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight)


class SimBaV2InputEmbed(nn.Module):
    """Allocation-free Magnitude-Preserving Polar-Angle Hyperspherical Embedding."""

    def __init__(self, in_dim: int, hidden_dim: int, c_shift: float = 3.0):
        super().__init__()
        self.c_eff = float(c_shift) * math.sqrt(max(float(in_dim), 16.0) / 16.0)
        w_full = torch.empty(int(hidden_dim), int(in_dim) + 1)
        nn.init.orthogonal_(w_full, gain=1.0)
        w_full = F.normalize(w_full, p=2.0, dim=-1, eps=1e-8)
        self.weight_x = nn.Parameter(w_full[:, :-1].contiguous())
        self.weight_c = nn.Parameter(w_full[:, -1].contiguous())

    def project_unit_rows_(self) -> None:
        nrm = torch.sqrt(
            self.weight_x.pow(2).sum(dim=-1, keepdim=True) + self.weight_c.pow(2).unsqueeze(-1) + 1e-12
        )
        self.weight_x.div_(nrm)
        self.weight_c.div_(nrm.squeeze(-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return hypersphere_norm(F.linear(x, self.weight_x, self.c_eff * self.weight_c))


class BatchedSimBaV2InputEmbed(nn.Module):
    def __init__(self, ensemble_size: int, in_dim: int, hidden_dim: int, c_shift: float = 3.0):
        super().__init__()
        M = int(ensemble_size)
        self.c_eff = float(c_shift) * math.sqrt(max(float(in_dim), 16.0) / 16.0)
        wx = torch.empty(M, int(in_dim), int(hidden_dim))
        wc = torch.empty(M, 1, int(hidden_dim))
        for m in range(M):
            wf = torch.empty(int(hidden_dim), int(in_dim) + 1)
            nn.init.orthogonal_(wf, gain=1.0)
            wf = F.normalize(wf, p=2.0, dim=-1, eps=1e-8)
            wx[m].copy_(wf[:, :-1].t())
            wc[m, 0].copy_(wf[:, -1])
        self.weight_x = nn.Parameter(wx)
        self.weight_c = nn.Parameter(wc)

    def project_unit_cols_(self) -> None:
        nrm = torch.sqrt(self.weight_x.pow(2).sum(dim=1, keepdim=True) + self.weight_c.pow(2) + 1e-12)
        self.weight_x.div_(nrm)
        self.weight_c.div_(nrm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return hypersphere_norm(torch.baddbmm(self.c_eff * self.weight_c, x, self.weight_x))


class SimBaV2ReadoutHead(nn.Module):
    """Unconstrained SimBaV2 linear readout on unit-variance `sqrt(d_h) * h_sphere` (Lee et al., ICML 2025)."""

    def __init__(self, hidden_dim: int, out_dim: int, init_scale: float = 0.01, init_bias: float = 0.0):
        super().__init__()
        self.in_scale = math.sqrt(float(hidden_dim))
        self.fc = nn.Linear(hidden_dim, out_dim)
        if init_scale > 0.0:
            nn.init.orthogonal_(self.fc.weight, gain=float(init_scale))
        else:
            nn.init.zeros_(self.fc.weight)
        nn.init.constant_(self.fc.bias, float(init_bias))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc(h * self.in_scale)


class BatchedSimBaV2ReadoutHead(nn.Module):
    """Batched ensemble (`[M, hidden_dim, out_dim]`) unconstrained SimBaV2 readout on `sqrt(d_h) * h_sphere`."""

    def __init__(
        self,
        ensemble_size: int,
        hidden_dim: int,
        out_dim: int,
        init_scale: float = 0.01,
        init_bias: float = 0.0,
    ):
        super().__init__()
        self.in_scale = math.sqrt(float(hidden_dim))
        self.weight = nn.Parameter(torch.empty(int(ensemble_size), int(hidden_dim), int(out_dim)))
        self.bias = nn.Parameter(torch.full((int(ensemble_size), 1, int(out_dim)), float(init_bias)))
        for m in range(int(ensemble_size)):
            w = torch.empty(int(out_dim), int(hidden_dim))
            if init_scale > 0.0:
                nn.init.orthogonal_(w, gain=float(init_scale))
            else:
                nn.init.zeros_(w)
            self.weight.data[m].copy_(w.t())

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, h * self.in_scale, self.weight)


def collect_projected_modules(
    modules: List[nn.Module],
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[SimBaV2InputEmbed], List[BatchedSimBaV2InputEmbed]]:
    row_w: List[torch.Tensor] = []
    col_w: List[torch.Tensor] = []
    emb_1: List[SimBaV2InputEmbed] = []
    emb_b: List[BatchedSimBaV2InputEmbed] = []
    seen = set()
    for mod in modules:
        for sub in mod.modules():
            if id(sub) in seen:
                continue
            seen.add(id(sub))
            if isinstance(sub, SimBaV2UnitLinear):
                row_w.append(sub.weight)
            elif isinstance(sub, BatchedSimBaV2UnitLinear):
                col_w.append(sub.weight)
            elif isinstance(sub, SimBaV2InputEmbed):
                emb_1.append(sub)
            elif isinstance(sub, BatchedSimBaV2InputEmbed):
                emb_b.append(sub)
    return row_w, col_w, emb_1, emb_b


@torch.no_grad()
def project_simbav2_all(
    proj_pack: Tuple[List[torch.Tensor], List[torch.Tensor], List[SimBaV2InputEmbed], List[BatchedSimBaV2InputEmbed]]
) -> None:
    row_w, col_w, emb_1, emb_b = proj_pack
    for w in row_w:
        w.div_(torch.linalg.vector_norm(w, dim=-1, keepdim=True).clamp_min(1e-8))
    for w in col_w:
        w.div_(torch.linalg.vector_norm(w, dim=1, keepdim=True).clamp_min(1e-8))
    for e1 in emb_1:
        e1.project_unit_rows_()
    for eb in emb_b:
        eb.project_unit_cols_()


class SimBaV2LERPBlock(nn.Module):
    def __init__(self, hidden_dim: int, inner_dim: int, alpha_init: float = 0.33):
        super().__init__()
        self.fc1 = SimBaV2UnitLinear(hidden_dim, inner_dim)
        self.s1_const = math.sqrt(2.0 * float(hidden_dim))
        self.s1 = nn.Parameter(torch.ones(inner_dim))
        self.fc2 = SimBaV2UnitLinear(inner_dim, hidden_dim)
        self.alpha_init = float(alpha_init)
        self.alpha_param = nn.Parameter(torch.ones(hidden_dim))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        u = hypersphere_norm(F.silu((self.s1 * self.s1_const) * self.fc1(h)))
        g = hypersphere_norm(self.fc2(u))
        return hypersphere_norm(h + (self.alpha_init * self.alpha_param) * (g - h))


class BatchedSimBaV2LERPBlock(nn.Module):
    def __init__(self, ensemble_size: int, hidden_dim: int, inner_dim: int, alpha_init: float = 0.33):
        super().__init__()
        self.fc1 = BatchedSimBaV2UnitLinear(ensemble_size, hidden_dim, inner_dim)
        self.s1_const = math.sqrt(2.0 * float(hidden_dim))
        self.s1 = nn.Parameter(torch.ones(ensemble_size, 1, inner_dim))
        self.fc2 = BatchedSimBaV2UnitLinear(ensemble_size, inner_dim, hidden_dim)
        self.alpha_init = float(alpha_init)
        self.alpha_param = nn.Parameter(torch.ones(ensemble_size, 1, hidden_dim))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        u = hypersphere_norm(F.silu((self.s1 * self.s1_const) * self.fc1(h)))
        g = hypersphere_norm(self.fc2(u))
        return hypersphere_norm(h + (self.alpha_init * self.alpha_param) * (g - h))


class SimBaV2Trunk(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 224, num_blocks: int = 2, mlp_ratio: float = 0.75):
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


class BatchedSimBaV2DualSphereEmbed(nn.Module):
    """
    Product-Manifold Dual-Sphere Critic Embedding `(1/sqrt(2)) * [Norm([s, 3.0]), Norm([a, 1.0])]`:
    Allocates exact 50% / 50% Riemannian surface energy to state and action regardless of `d_s >> d_a`!
    """

    def __init__(self, ensemble_size: int, s_dim: int, a_dim: int, hidden_dim: int):
        super().__init__()
        self.s_dim = int(s_dim)
        self.a_dim = int(a_dim)
        self.inv_sqrt2 = 1.0 / math.sqrt(2.0)
        self.proj = BatchedSimBaV2UnitLinear(ensemble_size, self.s_dim + 1 + self.a_dim + 1, hidden_dim)
        self.in_sc = nn.Parameter(torch.ones(ensemble_size, 1, hidden_dim))

    def forward(self, s_e: torch.Tensor, a_e: torch.Tensor) -> torch.Tensor:
        cs = torch.full((*s_e.shape[:-1], 1), 3.0, dtype=s_e.dtype, device=s_e.device)
        ca = torch.full((*a_e.shape[:-1], 1), 1.0, dtype=a_e.dtype, device=a_e.device)
        xs = hypersphere_norm(torch.cat([s_e, cs], dim=-1))
        xa = hypersphere_norm(torch.cat([a_e, ca], dim=-1))
        x_prod = self.inv_sqrt2 * torch.cat([xs, xa], dim=-1)
        return hypersphere_norm(self.proj(x_prod) * self.in_sc)


class BatchedSimBaV2DualSphereTrunk(nn.Module):
    def __init__(
        self,
        ensemble_size: int,
        s_dim: int,
        a_dim: int,
        hidden_dim: int = 224,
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
        hidden_dim: int = 224,
        num_blocks: int = 2,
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


# ==============================================================================
# 2. Locked Task-Agnostic Configuration (`ECCProofConfig`)
# ==============================================================================


@dataclass(frozen=True)
class ECCProofConfig:
    variant: str = "ecc_adaptive_epistemic"

    # Causal history & Zero-JEPA D-PSR hyperspherical latent state (`S^{127}`, ~1.08M matched scale)
    history_len: int = 8
    hist_conv_hidden: int = 96
    hist_ctx_dim: int = 32
    latent_dim: int = 128
    psr_hidden_dim: int = 128
    critic_hidden_dim: int = 224
    actor_hidden_dim: int = 192
    num_blocks: int = 2
    ensemble_size: int = 3

    # Decomposed action-steered dynamics & Zero-JEPA PSR outcome grounding
    wm_horizon: int = 3
    nce_temp: float = 0.12
    cf_perturb_max: float = 0.45
    nce_weight: float = 0.60
    inv_cf_weight: float = 0.85
    outcome_kl_weight: float = 0.45

    # Multi-Horizon (N = 1, 5, 20, 50) + Nyquist-Vernier Distributional Outcome Predictors
    gamma: float = 0.99
    h_short: int = 5
    h_med: int = 20
    h_long: int = 50
    w_1step: float = 0.25
    w_5step: float = 0.25
    w_20step: float = 0.20
    w_50step: float = 0.30
    pess_long_floor: float = 0.25

    rew_bins: int = 151
    rew_symlog_max: float = 10.0
    rew_atom_scale: float = 0.02
    qv_bins: int = 255
    qv_symlog_max: float = 12.0
    qv_atom_scale: float = 0.04
    adv_bins: int = 101
    adv_symlog_max: float = 2.5
    target_smooth_eps: float = 0.04
    min_adv_scale: float = 0.05
    rpf_dim: int = 16

    # System 2: H=3, K=2 Counterfactual Trajectory Deliberation & Adaptive Epistemic Valence
    plan_horizon: int = 3
    steer_iters: int = 2
    rollout_replan_every: int = 3
    eval_replan_every: int = 3
    u0_anchor_weight: float = 0.62
    eta_steer: float = 0.055
    trust_rad: float = 0.12
    prox_penalty: float = 0.15
    slew_penalty: float = 0.005
    improve_margin: float = 0.004
    lambda_ep_mag: float = 0.18
    mppi_samples: int = 64
    mppi_std: float = 0.25
    mppi_temp: float = 2.0

    # System 1: Amortized Sequence Policy & Per-Dim Dual Soft Entropy Calibration
    direct_actor_blend: float = 0.62
    det_centerline_weight: float = 0.25
    distill_weight: float = 0.06
    ar1_rho: float = 0.35
    ar1_rho_min: float = 0.25
    ar1_rho_max: float = 0.88
    min_expl_std: float = 0.06
    wide_expl_euclid: float = 0.90
    flat_r50_std_thresh: float = 0.35
    flat_novelty_scale: float = 0.025
    mean_tanh_limit: float = 4.5
    log_std_min: float = -5.0
    log_std_max: float = 1.20
    entropy_base_per_dim: float = -0.45
    entropy_logdim_slope: float = -0.10
    entropy_min_per_dim: float = -0.70
    init_alpha: float = 0.01
    min_alpha: float = 1e-4
    max_alpha: float = 0.04

    # High-Throughput Batched Collection & CUDAGraph Learner Schedule (num_envs=16, 48 steps/chunk!)
    num_envs: int = 16
    collect_steps_per_env: int = 3  # 48 env steps per chunk -> only 6,250 GPU chunks for 300k steps!
    fast_slices: int = 10  # 10 slices / 48 env steps -> UTD = 0.21 across M=3 fused ensemble
    batch_size: int = 256
    warmup_steps: int = 4_800
    recent_window_per_env: int = 2_000
    recent_batch_frac: float = 0.45
    elite_batch_frac: float = 0.15
    max_elite_episodes: int = 8
    lr: float = 3e-4
    alpha_lr: float = 2e-4
    enc_lr_scale: float = 0.60
    tau_enc: float = 0.006
    tau_outcome: float = 0.006
    tau_policy_ema: float = 0.008
    obs_clip: float = 10.0
    delta_clip: float = 5.0
    eval_episodes: int = 16
    use_cuda_graph: bool = True


# ==============================================================================
# 3. Zero-JEPA D-PSR, Decomposed Action-Steered Dynamics & M=3 Outcome Ensemble
# ==============================================================================


class ZeroJEPADPSREncoder(nn.Module):
    r"""
    Zero-JEPA Decomposed Predictive State Representation (`z_t in S^{127}`) + Unblurred Causal Control
    State `h_t = [norm_o_t, norm_delta_o_t, a_{t-1}, a_{t-2}, c_hist_t]`.
    Trained strictly by multi-horizon predictive outcome equivalence & action-steerability
    (0.0% L2 latent self-regression, 0.0% observation reconstruction, 0.0% isotropic VICReg).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        conv_hidden: int = 96,
        ctx_dim: int = 32,
        latent_dim: int = 128,
        num_blocks: int = 2,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.ctx_dim = int(ctx_dim)
        self.latent_dim = int(latent_dim)
        self.pd_dim = 2 * self.obs_dim + 2 * self.act_dim
        self.h_dim = self.pd_dim + self.ctx_dim

        self.in_proj = nn.Linear(obs_dim + act_dim, conv_hidden)
        self.in_norm = nn.LayerNorm(conv_hidden, eps=1e-4)
        self.conv1 = nn.Conv1d(conv_hidden, conv_hidden, kernel_size=4)
        self.norm1 = nn.LayerNorm(conv_hidden, eps=1e-4)
        self.conv2 = nn.Conv1d(conv_hidden, conv_hidden, kernel_size=4)
        self.norm2 = nn.LayerNorm(conv_hidden, eps=1e-4)
        self.ctx_embed = SimBaV2InputEmbed(conv_hidden, ctx_dim)

        nn.init.orthogonal_(self.in_proj.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.in_proj.bias)
        nn.init.orthogonal_(self.conv1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.conv1.bias)
        nn.init.orthogonal_(self.conv2.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.conv2.bias)

        self.z_trunk = SimBaV2Trunk(
            in_dim=self.h_dim,
            hidden_dim=latent_dim,
            num_blocks=num_blocks,
            mlp_ratio=1.0,
        )

    def encode_history_seq(self, norm_delta_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        x = torch.cat([norm_delta_seq, act_seq], dim=-1)
        h = F.silu(self.in_norm(self.in_proj(x)))
        c1 = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h1 = h[:, 3:, :] + F.silu(self.norm1(c1))
        c2 = self.conv2(h1.transpose(1, 2)).transpose(1, 2)
        h2 = h1[:, 3:, :] + F.silu(self.norm2(c2))
        return self.ctx_embed(h2)

    def forward_h_and_z(
        self,
        norm_obs_8: torch.Tensor,
        norm_delta_7: torch.Tensor,
        act_7: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c_t = self.encode_history_seq(norm_delta_7, act_7).squeeze(1)
        h_ctrl = torch.cat(
            [norm_obs_8[:, -1], norm_delta_7[:, -1], act_7[:, -1], act_7[:, -2], c_t],
            dim=-1,
        )
        z_t = self.z_trunk(h_ctrl)
        return h_ctrl, z_t

    def forward_sequence(
        self,
        norm_obs_seq: torch.Tensor,
        norm_delta_seq: torch.Tensor,
        act_seq: torch.Tensor,
        horizon_k: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c_seq = self.encode_history_seq(norm_delta_seq, act_seq)
        K1 = horizon_k + 1
        no_cur = norm_obs_seq[:, 7 : 7 + K1]
        nd_cur = norm_delta_seq[:, 6 : 6 + K1]
        a_prev1 = act_seq[:, 6 : 6 + K1]
        a_prev2 = act_seq[:, 5 : 5 + K1]
        h_seq = torch.cat([no_cur, nd_cur, a_prev1, a_prev2, c_seq], dim=-1)
        B = h_seq.shape[0]
        z_seq = self.z_trunk(h_seq.reshape(B * K1, -1)).view(B, K1, self.latent_dim)
        return h_seq, z_seq


class DecomposedActionSteeredDynamics(nn.Module):
    r"""
    M=3 Ensemble Decomposed Action-Steered Hyperspherical Dynamics on `S^{127}`:
      `\hat{z}_{t+1}^{(m)} = norm(f_drift^{(m)}(z_t) + G_steer^{(m)}(z_t, a_t))`
    with exact `G_steer(z_t, \bar{a}_\psi(z_t)) == 0`, step reward (`151`-bin ExactSymExp),
    survival logit, latent multi-horizon value head `V_psr^{(m)}(\hat{z})`, and real-data
    inverse dynamics `I_inv(z_t, z_{t+1}) -> a_t`.
    """

    def __init__(
        self,
        ensemble_size: int,
        latent_dim: int,
        act_dim: int,
        hidden_dim: int = 128,
        rew_bins: int = 151,
        qv_bins: int = 255,
    ):
        super().__init__()
        self.M = int(ensemble_size)
        self.D = int(latent_dim)
        self.act_dim = int(act_dim)

        self.behav_head = SimBaV2ReadoutHead(latent_dim, act_dim, init_scale=0.03)

        self.drift_trunk = BatchedSimBaV2Trunk(self.M, latent_dim, hidden_dim, num_blocks=1, mlp_ratio=1.0)
        self.drift_proj = BatchedSimBaV2UnitLinear(self.M, hidden_dim, latent_dim)
        self.drift_scale = nn.Parameter(torch.full((self.M, 1, latent_dim), 0.35))

        self.steer_a_proj = BatchedSimBaV2UnitLinear(self.M, act_dim, hidden_dim)
        self.steer_z_gate1 = BatchedSimBaV2UnitLinear(self.M, hidden_dim, hidden_dim)
        self.steer_z_gate2 = BatchedSimBaV2UnitLinear(self.M, hidden_dim, hidden_dim)
        self.steer_out = BatchedSimBaV2UnitLinear(self.M, hidden_dim, latent_dim)
        self.steer_scale = nn.Parameter(torch.full((self.M, 1, latent_dim), 0.50))

        self.out_z = BatchedSimBaV2UnitLinear(self.M, latent_dim, hidden_dim)
        self.out_hd = BatchedSimBaV2UnitLinear(self.M, hidden_dim, hidden_dim)
        self.out_a = BatchedSimBaV2UnitLinear(self.M, act_dim, hidden_dim)
        self.rew_head = BatchedSimBaV2ReadoutHead(self.M, hidden_dim, rew_bins, init_scale=0.01)
        self.cont_head = BatchedSimBaV2ReadoutHead(self.M, hidden_dim, 1, init_scale=0.03, init_bias=3.0)
        self.v_lat_head = BatchedSimBaV2ReadoutHead(self.M, latent_dim, qv_bins, init_scale=0.008)

        self.inv_trunk = SimBaV2Trunk(2 * latent_dim, hidden_dim, num_blocks=1, mlp_ratio=1.0)
        self.inv_head = SimBaV2ReadoutHead(hidden_dim, act_dim, init_scale=0.05)

    def predict_behav_action(self, z_single: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.behav_head(z_single))

    def forward_v_lat_logits(self, z_ens: torch.Tensor) -> torch.Tensor:
        return self.v_lat_head(z_ens)

    def decode_v_lat(self, z_ens: torch.Tensor, qv_dist: ExactSymExpCategorical) -> torch.Tensor:
        return qv_dist.decode(self.v_lat_head(z_ens))

    def step(
        self,
        z_ens: torch.Tensor,
        a_ens: torch.Tensor,
        delta_f_mem: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            a_bar = torch.tanh(self.behav_head(z_ens.detach()))
        h_d = self.drift_trunk(z_ens)
        f_drift = z_ens + self.drift_scale * self.drift_proj(h_d)
        if delta_f_mem is not None:
            f_drift = f_drift + delta_f_mem

        delta_a = a_ens - a_bar
        u_a = math.sqrt(float(self.act_dim)) * self.steer_a_proj(delta_a)
        sq_d = math.sqrt(float(self.D))
        g1 = torch.tanh(sq_d * self.steer_z_gate1(h_d))
        g2 = F.silu(sq_d * self.steer_z_gate2(h_d))
        g_steer = self.steer_scale * self.steer_out(g1 * u_a + 0.5 * g2 * torch.tanh(u_a))

        z_next = hypersphere_norm(f_drift + g_steer)
        h_out = hypersphere_norm(
            F.silu(
                sq_d * (self.out_z(z_next) + self.out_hd(h_d))
                + math.sqrt(float(self.act_dim)) * self.out_a(a_ens)
            )
        )
        return z_next, self.rew_head(h_out), self.cont_head(h_out).squeeze(-1), hypersphere_norm(f_drift)

    def predict_inverse_action(self, z_cur: torch.Tensor, z_nxt: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.inv_head(self.inv_trunk(torch.cat([z_cur, z_nxt], dim=-1))))


class LagAwareKinematicResponseHead(nn.Module):
    r"""Multi-Lag (`\ell = 0, 1, 2`) Local Kinematic Response Model for delay-agnostic fault ID."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.trunk = SimBaV2Trunk(2 * obs_dim, hidden_dim, num_blocks=1, mlp_ratio=0.75)
        self.d0_head = SimBaV2ReadoutHead(hidden_dim, obs_dim, init_scale=0.03)
        self.j_head = SimBaV2ReadoutHead(hidden_dim, 3 * obs_dim * act_dim, init_scale=0.02)

    def forward_components(
        self, norm_o_t: torch.Tensor, norm_do_t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(torch.cat([norm_o_t, norm_do_t], dim=-1))
        return self.d0_head(h), self.j_head(h).view(-1, 3, self.obs_dim, self.act_dim)

    def predict_delta(
        self,
        norm_o_t: torch.Tensor,
        norm_do_t: torch.Tensor,
        a_lag0: torch.Tensor,
        a_lag1: torch.Tensor,
        a_lag2: torch.Tensor,
    ) -> torch.Tensor:
        d0, j_lags = self.forward_components(norm_o_t, norm_do_t)
        a_stack = torch.stack([a_lag0, a_lag1, a_lag2], dim=1).unsqueeze(-1)
        return d0 + torch.matmul(j_lags, a_stack).squeeze(-1).sum(dim=1)


class EnsembleMultiHorizonVernierOutcome(nn.Module):
    r"""
    M=3 Ensemble Multi-Horizon (`N = 1, 5, 20, 50`) + Nyquist-Vernier Direct Outcome Predictor
    operating on `[h_ctrl, z_t]` + RPF Epistemic Disagreement Tracker on `(z_t, a_t)`.
    """

    def __init__(
        self,
        ensemble_size: int,
        h_dim: int,
        latent_dim: int,
        act_dim: int,
        hidden_dim: int = 224,
        num_blocks: int = 2,
        qv_bins: int = 255,
        adv_bins: int = 101,
        rpf_dim: int = 16,
    ):
        super().__init__()
        self.M = int(ensemble_size)
        self.in_state_dim = int(h_dim + latent_dim)
        self.latent_dim = int(latent_dim)
        self.act_dim = int(act_dim)
        self.rpf_dim = int(rpf_dim)

        self.v_trunk = BatchedSimBaV2Trunk(self.M, self.in_state_dim, hidden_dim, num_blocks=num_blocks)
        self.v_head = BatchedSimBaV2ReadoutHead(self.M, hidden_dim, qv_bins, init_scale=0.008)

        self.qa_trunk = BatchedSimBaV2DualSphereTrunk(
            self.M, self.in_state_dim, act_dim, hidden_dim, num_blocks=num_blocks
        )
        self.q_head = BatchedSimBaV2ReadoutHead(self.M, hidden_dim, qv_bins, init_scale=0.008)
        self.a_head = BatchedSimBaV2ReadoutHead(self.M, hidden_dim, adv_bins, init_scale=0.015)

        self.rpf_prior_emb = BatchedSimBaV2DualSphereEmbed(self.M, latent_dim, act_dim, 80)
        self.rpf_prior_out = BatchedSimBaV2UnitLinear(self.M, 80, rpf_dim)
        for p in self.rpf_prior_emb.parameters():
            p.requires_grad_(False)
        for p in self.rpf_prior_out.parameters():
            p.requires_grad_(False)

        self.rpf_pred_emb = BatchedSimBaV2DualSphereEmbed(self.M, latent_dim, act_dim, 80)
        self.rpf_pred_head = BatchedSimBaV2ReadoutHead(self.M, 80, rpf_dim, init_scale=0.04)

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def forward_v_logits(self, hz_ens: torch.Tensor) -> torch.Tensor:
        return self.v_head(self.v_trunk(hz_ens))

    def decode_v(self, hz_ens: torch.Tensor, qv_dist: ExactSymExpCategorical) -> torch.Tensor:
        return qv_dist.decode(self.forward_v_logits(hz_ens))

    def forward_qa_logits(self, hz_ens: torch.Tensor, a_ens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.qa_trunk(hz_ens, a_ens)
        return self.q_head(h), self.a_head(h)

    def rpf_residual(self, z_ens: torch.Tensor, a_ens: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            prior_y = math.sqrt(float(self.rpf_dim)) * self.rpf_prior_out(
                F.silu(math.sqrt(80.0) * self.rpf_prior_emb(z_ens, a_ens))
            )
        pred_y = self.rpf_pred_head(F.silu(math.sqrt(80.0) * self.rpf_pred_emb(z_ens, a_ens)))
        return pred_y - prior_y

    def rpf_var(self, z_ens: torch.Tensor, a_ens: torch.Tensor) -> torch.Tensor:
        res = self.rpf_residual(z_ens, a_ens)
        diff = res - res.mean(dim=0, keepdim=True)
        return diff.pow(2).mean(dim=(0, -1))

    @torch.no_grad()
    def precompute_ref_vernier(
        self,
        hz_ens: torch.Tensor,
        a_ref_ens: torch.Tensor,
        qv_dist: ExactSymExpCategorical,
        adv_dist: ExactSymExpCategorical,
        s_adv: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ql_ref, al_ref = self.forward_qa_logits(hz_ens, a_ref_ens)
        q_abs = qv_dist.decode(ql_ref).mean(dim=0).abs()
        a_ref_vals = adv_dist.decode(al_ref)
        s_c = torch.clamp(s_adv, min=0.05)
        q_ratio = 0.05 * (q_abs + 1.0) / s_c
        loc_gate = torch.clamp((s_adv - 0.08) / 0.25, 0.0, 1.0)
        w_nyq = (loc_gate * torch.clamp(0.35 + 0.50 * (q_ratio - 1.5) / 4.0, 0.0, 0.85)).unsqueeze(0)
        return a_ref_vals, w_nyq

    def nyquist_vernier_from_ref(
        self,
        hz_ens: torch.Tensor,
        a_ens: torch.Tensor,
        a_ref_vals: torch.Tensor,
        w_nyq: torch.Tensor,
        qv_dist: ExactSymExpCategorical,
        adv_dist: ExactSymExpCategorical,
        s_adv: torch.Tensor,
    ) -> torch.Tensor:
        ql, al = self.forward_qa_logits(hz_ens, a_ens)
        q_vals = qv_dist.decode(ql)
        a_vals = adv_dist.decode(al)
        return q_vals + w_nyq * s_adv * (a_vals - a_ref_vals)


class ECCSystem1Policy(nn.Module):
    """System 1: Locally-Linear PD Skip + SimBaV2 Hyperspherical Action-Sequence Policy."""

    def __init__(
        self,
        h_dim: int,
        pd_dim: int,
        latent_dim: int,
        act_dim: int,
        plan_horizon: int = 3,
        hidden_dim: int = 192,
        num_blocks: int = 2,
        log_std_min: float = -5.5,
        log_std_max: float = 0.80,
        mean_tanh_limit: float = 4.5,
    ):
        super().__init__()
        self.pd_dim = int(pd_dim)
        self.act_dim = int(act_dim)
        self.H = int(plan_horizon)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.mean_tanh_limit = float(mean_tanh_limit)
        out_dim = self.H * self.act_dim

        self.pd_skip = nn.Linear(self.pd_dim, out_dim)
        nn.init.orthogonal_(self.pd_skip.weight, gain=0.02)
        nn.init.zeros_(self.pd_skip.bias)

        self.trunk = SimBaV2Trunk(h_dim + latent_dim, hidden_dim, num_blocks=num_blocks)
        self.mean_head = SimBaV2ReadoutHead(hidden_dim, out_dim, init_scale=0.02)
        self.log_std_head = SimBaV2ReadoutHead(hidden_dim, out_dim, init_scale=0.02, init_bias=-0.4)

    def forward(self, hz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b_shape = hz.shape[:-1]
        feat = self.trunk(hz)
        raw_u = self.pd_skip(hz[..., : self.pd_dim]) + self.mean_head(feat)
        u = self.mean_tanh_limit * torch.tanh(raw_u / self.mean_tanh_limit)
        log_std = torch.clamp(self.log_std_head(feat), self.log_std_min, self.log_std_max)
        return u.view(*b_shape, self.H, self.act_dim), log_std.view(*b_shape, self.H, self.act_dim)

    def deterministic_chunk(self, hz: torch.Tensor) -> torch.Tensor:
        u, _ = self.forward(hz)
        return torch.tanh(u)

    def first_deterministic(self, hz: torch.Tensor) -> torch.Tensor:
        return self.deterministic_chunk(hz)[..., 0, :]

    def sample_chunk_and_logprob0(
        self, hz: torch.Tensor, eps_chunk: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u, log_std = self.forward(hz)
        std = log_std.exp()
        u_sample = u + std * eps_chunk
        a_stoch = torch.tanh(u_sample)
        a_det = torch.tanh(u)

        u0 = u_sample[:, 0, :]
        eps0 = eps_chunk[:, 0, :]
        ls0 = log_std[:, 0, :]
        lp_u = -0.5 * (eps0.pow(2) + 2.0 * ls0 + math.log(2.0 * math.pi))
        log_det = 2.0 * (math.log(2.0) - u0 - F.softplus(-2.0 * u0))
        mean_lp0 = (lp_u - log_det).mean(dim=-1)
        return a_stoch, a_det, mean_lp0, u


# ==============================================================================
# 4. System 3: Live Episodic Surprise-Residual Memory (`M_live`) + Woodbury Tangent
# ==============================================================================


class LiveEpisodicSurpriseMemory:
    r"""
    System 3 (`M_live`): Zero-Gradient Live Episodic Surprise-Residual Memory storing damaged-world
    experience `(z_i, a_i, \Delta U_i = Y_real - \mu_U^{\text{cal}}(z_i, a_i), \Delta z_{\text{err}, i})`
    paired with O(1) multi-lag actuation ridge calibration `(M_ctx, b_ctx)` and batched `64 x 64`
    Woodbury kernel-ridge tangent correction `\Delta U_mem(z, a)`.
    """

    def __init__(
        self,
        max_capacity: int,
        latent_dim: int,
        obs_dim: int,
        act_dim: int,
        gamma: float,
        device: torch.device,
    ):
        self.cap = int(max_capacity)
        self.D = int(latent_dim)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.gamma = float(gamma)
        self.device = device

        self.mem_z = torch.zeros((self.cap, self.D), dtype=torch.float32, device=device)
        self.mem_a = torch.zeros((self.cap, self.act_dim), dtype=torch.float32, device=device)
        self.mem_dz_err = torch.zeros((self.cap, self.D), dtype=torch.float32, device=device)
        self.mem_v_pred = torch.zeros((self.cap,), dtype=torch.float32, device=device)
        self.mem_u_pred = torch.zeros((self.cap,), dtype=torch.float32, device=device)
        self.mem_rew = torch.zeros((self.cap,), dtype=torch.float32, device=device)
        self.mem_term = torch.zeros((self.cap,), dtype=torch.float32, device=device)
        self.mem_y_real = torch.zeros((self.cap,), dtype=torch.float32, device=device)
        self.mem_du_surp = torch.zeros((self.cap,), dtype=torch.float32, device=device)

        p_act = 2 * self.act_dim
        self.p_act = p_act
        self.xtx_act = torch.zeros((p_act, p_act), dtype=torch.float64, device=device)
        self.xty_act = torch.zeros((p_act,), dtype=torch.float64, device=device)
        self.act_obs_count = 0

        self.m_ctx = torch.eye(self.act_dim, dtype=torch.float32, device=device)
        self.b_ctx = torch.zeros((self.act_dim,), dtype=torch.float32, device=device)
        self.cal_c1 = 1.0
        self.cal_c0 = 0.0

        self.size = 0
        self._ep_start_idx = 0

    def reset_empty(self) -> None:
        self.size = 0
        self._ep_start_idx = 0
        self.xtx_act.zero_()
        self.xty_act.zero_()
        self.act_obs_count = 0
        self.m_ctx.copy_(torch.eye(self.act_dim, dtype=torch.float32, device=self.device))
        self.b_ctx.zero_()
        self.cal_c1 = 1.0
        self.cal_c0 = 0.0

    @torch.no_grad()
    def map_effective_action(self, a: torch.Tensor) -> torch.Tensor:
        if self.act_obs_count < 24:
            return a
        return torch.clamp(torch.matmul(a, self.m_ctx.to(a.device).t()) + self.b_ctx.to(a.device), -1.0, 1.0)

    def map_effective_action_differentiable(self, a: torch.Tensor) -> torch.Tensor:
        if self.act_obs_count < 24:
            return a
        a_lin = torch.matmul(a, self.m_ctx.detach().to(a.device).t()) + self.b_ctx.detach().to(a.device)
        clamped = torch.clamp(a_lin, -1.0, 1.0)
        return clamped + 0.05 * (a_lin - a_lin.detach())

    @torch.no_grad()
    def inverse_calibrate_prior(self, a_prior: torch.Tensor) -> torch.Tensor:
        if self.act_obs_count < 24:
            return a_prior
        m_d = self.m_ctx.diagonal().to(a_prior.device)
        bc = self.b_ctx.to(a_prior.device)
        # Soft deadzone so minor estimation jitter on healthy joints never perturbs uncorrupted channels
        g_m = torch.clamp((torch.abs(m_d - 1.0) - 0.25) / 0.25, 0.0, 1.0)
        g_b = torch.clamp((torch.abs(bc) - 0.12) / 0.15, 0.0, 1.0)
        m_eff = (1.0 - g_m) * 1.0 + g_m * m_d
        b_eff = g_b * bc
        # Regularized per-channel inverse: m_eff / (m_eff^2 + 0.06) * (a_prior - b_eff)
        sol = (m_eff / (m_eff.pow(2) + 0.06)) * (a_prior - b_eff)
        ch_active = torch.maximum(g_m, g_b)
        maturity = min(1.0, float(self.act_obs_count) / 180.0) * ch_active
        return torch.clamp((1.0 - maturity) * a_prior + maturity * sol, -0.97, 0.97)

    @torch.no_grad()
    def append_transition(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        rew: float,
        term: bool,
        z_next_real: torch.Tensor,
        z_next_drift: torch.Tensor,
        u_pred: float,
        v_pred: float,
        norm_do_real: torch.Tensor,
        d0_pred: torch.Tensor,
        j_lags: torch.Tensor,
        a_lag0: torch.Tensor,
        a_lag1: torch.Tensor,
        a_lag2: torch.Tensor,
    ) -> None:
        if self.size >= self.cap:
            return
        idx = self.size
        self.mem_z[idx].copy_(z_t.squeeze(0).to(self.device))
        self.mem_a[idx].copy_(a_t.squeeze(0).to(self.device))
        self.mem_dz_err[idx].copy_((z_next_real - z_next_drift).squeeze(0).to(self.device))
        self.mem_rew[idx] = float(rew)
        self.mem_term[idx] = 1.0 if term else 0.0
        self.mem_u_pred[idx] = float(u_pred)
        self.mem_v_pred[idx] = float(v_pred)
        self.mem_y_real[idx] = float(rew) + (0.0 if term else self.gamma * float(v_pred))
        self.mem_du_surp[idx] = self.mem_y_real[idx] - (self.cal_c0 + self.cal_c1 * float(u_pred))
        self.size += 1

        y_kin = (norm_do_real - d0_pred).squeeze(0).to(self.device, dtype=torch.float64)
        jl = j_lags.squeeze(0).to(self.device, dtype=torch.float64)
        a_st = torch.stack([a_lag0.squeeze(0), a_lag1.squeeze(0), a_lag2.squeeze(0)], dim=0).to(
            self.device, dtype=torch.float64
        )
        x_m_diag = (jl * a_st[:, None, :]).sum(dim=0)
        x_b = jl.sum(dim=0)
        x_full = torch.cat([x_m_diag, x_b], dim=-1)
        # Down-weight saturated or boundary-pinned commands where clip/wall flattens local slope!
        w_unsat = 1.0 if float(a_st.abs().max().item()) < 0.65 else 0.15
        if float(norm_do_real.abs().mean().item()) < 0.02:
            w_unsat *= 0.05

        self.xtx_act.mul_(0.9995).add_(w_unsat * (x_full.t() @ x_full))
        self.xty_act.mul_(0.9995).add_(w_unsat * (x_full.t() @ y_kin))
        self.act_obs_count += 1

        lb = idx - 12
        if lb >= self._ep_start_idx:
            g_acc = 0.0 if term else (self.cal_c0 + self.cal_c1 * float(v_pred))
            for s_i in range(idx, lb - 1, -1):
                if self.mem_term[s_i] > 0.5:
                    g_acc = float(self.mem_rew[s_i].item())
                else:
                    g_acc = float(self.mem_rew[s_i].item()) + self.gamma * g_acc
            self.mem_y_real[lb] = g_acc
            self.mem_du_surp[lb] = g_acc - (self.cal_c0 + self.cal_c1 * float(self.mem_u_pred[lb].item()))

        if self.act_obs_count >= 24 and (self.act_obs_count % 20 == 0):
            self._solve_actuation_ridge()

    @torch.no_grad()
    def _solve_actuation_ridge(self) -> None:
        d_a = self.act_dim
        p = self.p_act
        prior_theta = torch.zeros((p,), dtype=torch.float64, device=self.device)
        prior_theta[:d_a] = 1.0

        lam_vec = torch.full((p,), 6.0, dtype=torch.float64, device=self.device)
        lam_vec[d_a:] = 8.0

        lhs = self.xtx_act + torch.diag(lam_vec)
        rhs = self.xty_act + lam_vec * prior_theta
        theta = torch.linalg.solve(lhs, rhs).to(torch.float32)

        m_diag = torch.clamp(theta[:d_a], -1.5, 2.0)
        self.m_ctx.zero_()
        self.m_ctx.diagonal().copy_(m_diag)
        self.b_ctx.copy_(torch.clamp(theta[d_a:], -0.85, 0.85))

    @torch.no_grad()
    def finalize_episode(self, truncated_without_term: bool) -> None:
        s_idx = self._ep_start_idx
        e_idx = self.size
        T = e_idx - s_idx
        if T <= 0:
            return

        rews = self.mem_rew[s_idx:e_idx]
        terms = self.mem_term[s_idx:e_idx]
        running = 0.0
        if truncated_without_term and T >= 20:
            tail_rate = float(rews[-min(40, T) :].mean().item())
            running = tail_rate / max(1.0 - self.gamma, 1e-4)

        y_ep = torch.empty((T,), dtype=torch.float32, device=self.device)
        for t in range(T - 1, -1, -1):
            if float(terms[t].item()) > 0.5:
                running = float(rews[t].item())
            else:
                running = float(rews[t].item()) + self.gamma * running
            y_ep[t] = running

        self.mem_y_real[s_idx:e_idx] = y_ep
        self._ep_start_idx = e_idx
        self._solve_actuation_ridge()

        N = self.size
        if N >= 48:
            u_all = self.mem_u_pred[:N]
            y_all = self.mem_y_real[:N]
            u_m = u_all.mean()
            y_m = y_all.mean()
            du = u_all - u_m
            dy = y_all - y_m
            var_u = torch.mean(du * du)
            if float(var_u.item()) > 1e-3:
                self.cal_c1 = float(torch.clamp(torch.mean(du * dy) / (var_u + 1e-6), 0.12, 1.60).item())
            else:
                self.cal_c1 = 0.65
            self.cal_c0 = float((y_m - self.cal_c1 * u_m).item())
            self.mem_du_surp[:N] = y_all - (self.cal_c0 + self.cal_c1 * u_all)

    @torch.no_grad()
    def fit_local_woodbury_tangent(self, z_query: torch.Tensor) -> Optional[Dict[str, torch.Tensor]]:
        N = self.size
        if N < 48:
            return None

        q_dev = z_query.device
        zq = z_query.to(self.device)
        K = min(64, N)
        z_bank = self.mem_z[:N]
        sims = torch.matmul(zq, z_bank.t())
        top_s, top_idx = torch.topk(sims, k=K, dim=-1)

        nb_z = z_bank[top_idx]
        nb_a = self.mem_a[:N][top_idx]
        nb_du = self.mem_du_surp[:N][top_idx]
        nb_y = self.mem_y_real[:N][top_idx]
        nb_dz = self.mem_dz_err[:N][top_idx]

        alpha_supp = torch.clamp((top_s[:, : min(8, K)].mean(dim=-1) - 0.68) / 0.22, 0.0, 1.0)
        s_shift = top_s - top_s.max(dim=-1, keepdim=True).values
        w = F.softmax(28.0 * s_shift, dim=-1)
        sqrt_w = torch.sqrt(w + 1e-8)

        a_bar = torch.bmm(w.unsqueeze(1), nb_a).squeeze(1)
        dz = nb_z - zq.unsqueeze(1)
        da = nb_a - a_bar.unsqueeze(1)
        da_sq = 0.5 * (da.pow(2) - torch.bmm(w.unsqueeze(1), da.pow(2)))

        inv_lam0, inv_lamz, inv_lama, inv_lamq = 5.0, 1.0 / 1.50, 1.0 / 0.45, 1.0 / 0.85
        gram_raw = (
            inv_lam0
            + inv_lamz * torch.bmm(dz, dz.transpose(1, 2))
            + inv_lama * torch.bmm(da, da.transpose(1, 2))
            + inv_lamq * torch.bmm(da_sq, da_sq.transpose(1, 2))
        )
        gram = torch.eye(K, device=self.device).unsqueeze(0) + (
            sqrt_w.unsqueeze(2) * gram_raw * sqrt_w.unsqueeze(1)
        )
        alpha_dual = torch.linalg.solve(gram, (sqrt_w * nb_du).unsqueeze(-1)).squeeze(-1)
        w_alpha = sqrt_w * alpha_dual

        du_0 = inv_lam0 * w_alpha.sum(dim=-1)
        g_z = inv_lamz * torch.bmm(w_alpha.unsqueeze(1), dz).squeeze(1)
        g_a = inv_lama * torch.bmm(w_alpha.unsqueeze(1), da).squeeze(1)
        h_a_conc = -F.softplus(-(inv_lamq * torch.bmm(w_alpha.unsqueeze(1), da_sq).squeeze(1)))

        delta_f = alpha_supp.unsqueeze(-1) * torch.bmm(w.unsqueeze(1), nb_dz).squeeze(1)
        y_mean = torch.sum(w * nb_y, dim=-1, keepdim=True)
        y_std = torch.sqrt(torch.sum(w * (nb_y - y_mean).pow(2), dim=-1, keepdim=True) + 1e-4)
        adv_y = torch.clamp((nb_y - y_mean) / y_std, -2.0, 3.0)
        w_elite = F.softmax(28.0 * s_shift + 2.0 * adv_y, dim=-1)
        a_elite = torch.bmm(w_elite.unsqueeze(1), nb_a).squeeze(1)
        elite_gate = alpha_supp * torch.clamp((adv_y.max(dim=-1).values - 0.50) / 1.5, 0.0, 1.0)

        out = {
            "alpha_supp": alpha_supp,
            "a_bar": a_bar,
            "du_0": du_0,
            "g_z": g_z,
            "g_a": g_a,
            "h_a": h_a_conc,
            "delta_f": delta_f,
            "a_elite": a_elite,
            "elite_gate": elite_gate,
            "y_std": y_std.squeeze(-1),
        }
        return {k: v.to(q_dev) for k, v in out.items()}


# ==============================================================================
# 5. System 2: Fast Counterfactual Trajectory Deliberation (`CPU` & `CUDAGraph`)
# ==============================================================================


class ECCSystem2Planner:
    r"""
    Unified Decision-Time Trajectory Deliberation Engine:
      - Precomputes exact step-0 direct `M=3` Nyquist-Vernier utility & action Jacobian `(u0_base, g_u0)`
        ONCE per state `h_t`, then unrolls compact `128D` `M=3` action-steered `D-PSR` trajectories for
        `H=3, K=2` first-order counterfactual steering (or `64`-sample 0th-order MPPI), followed by
        exact **true nonlinear** direct-critic + world-rollout monotonic verification!
      - Runs seamlessly on BOTH GPU (`CUDAGraph`) and L2-cache CPU (`~1.0 ms/step`, zero GPU contention!).
    """

    def __init__(
        self,
        dynamics: DecomposedActionSteeredDynamics,
        outcome_net: EnsembleMultiHorizonVernierOutcome,
        policy_s1: ECCSystem1Policy,
        rew_dist: ExactSymExpCategorical,
        qv_dist: ExactSymExpCategorical,
        adv_dist: ExactSymExpCategorical,
        cfg: ECCProofConfig,
    ):
        self.dyn = dynamics
        self.out_net = outcome_net
        self.policy = policy_s1
        self.rew_dist = rew_dist
        self.qv_dist = qv_dist
        self.adv_dist = adv_dist
        self.cfg = cfg
        self.M = int(cfg.ensemble_size)
        self.H = int(cfg.plan_horizon)
        self._leaf_params: List[nn.Parameter] = (
            list(self.dyn.parameters()) + list(self.out_net.parameters()) + list(self.policy.parameters())
        )

    def _rollout_psr_tail(
        self,
        z0: torch.Tensor,
        actions: torch.Tensor,
        a_prior_anchor: torch.Tensor,
        prev_act: torch.Tensor,
        s_adv: torch.Tensor,
        lambda_ep: torch.Tensor,
        sigma_ep_ema: Optional[torch.Tensor] = None,
        need_epistemic: bool = True,
        live_mem: Optional[LiveEpisodicSurpriseMemory] = None,
        mem_tangent: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unroll `H=3` steps in `128D` `D-PSR` space: returns `(g_world_cal, ep_and_mem_term, sigma_ep_raw)`."""
        N_b, H, d_a = actions.shape
        M = self.M
        dev = z0.device
        s_ep = torch.clamp(s_adv, min=0.10)

        if live_mem is not None and live_mem.act_obs_count >= 24:
            eff_actions = live_mem.map_effective_action_differentiable(actions)
            cal_c1, cal_c0 = live_mem.cal_c1, live_mem.cal_c0
        else:
            eff_actions = actions
            cal_c1, cal_c0 = 1.0, 0.0

        z_cur = z0.unsqueeze(0).expand(M, N_b, -1).contiguous()
        cum_rew = torch.zeros((M, N_b), dtype=torch.float32, device=dev)
        surv_prob = torch.ones((M, N_b), dtype=torch.float32, device=dev)
        disc = torch.ones((M, N_b), dtype=torch.float32, device=dev)
        dyn_var_sum = torch.zeros((N_b,), dtype=torch.float32, device=dev)
        rpf_var_sum = torch.zeros((N_b,), dtype=torch.float32, device=dev)

        delta_f_mem = None
        if mem_tangent is not None:
            delta_f_mem = mem_tangent["delta_f"].unsqueeze(0).expand(M, N_b, -1)

        mem_u_accum = torch.zeros((N_b,), dtype=torch.float32, device=dev)

        for h in range(H):
            ah_eff = eff_actions[:, h, :].unsqueeze(0).expand(M, N_b, d_a)
            z_nxt, r_logits, c_logits, _ = self.dyn.step(z_cur, ah_eff, delta_f_mem=delta_f_mem)
            r_h = self.rew_dist.decode(r_logits)
            c_h = torch.sigmoid(c_logits)

            cum_rew = cum_rew + disc * r_h
            surv_prob = surv_prob * c_h
            disc = disc * (self.cfg.gamma * c_h)

            if need_epistemic:
                z_diff = z_nxt - z_nxt.mean(dim=0, keepdim=True)
                dyn_var_sum = dyn_var_sum + float(z_nxt.shape[-1]) * z_diff.pow(2).mean(dim=(0, -1))
                rpf_var_sum = rpf_var_sum + self.out_net.rpf_var(z_cur, ah_eff)

            if mem_tangent is not None:
                z_bar_h = z_cur.mean(dim=0)
                da_h = actions[:, h, :] - mem_tangent["a_bar"]
                du_step = (
                    mem_tangent["du_0"]
                    + torch.sum(mem_tangent["g_z"] * (z_bar_h - z0), dim=-1)
                    + torch.sum(mem_tangent["g_a"] * da_h, dim=-1)
                    + 0.5 * torch.sum(mem_tangent["h_a"] * da_h.pow(2), dim=-1)
                )
                elite_pull = -0.35 * mem_tangent["y_std"] * mem_tangent["elite_gate"] * (
                    (actions[:, h, :] - mem_tangent["a_elite"]).pow(2).mean(dim=-1)
                )
                mem_u_accum = mem_u_accum + (self.cfg.gamma ** h) * (
                    mem_tangent["alpha_supp"] * du_step + elite_pull
                )
            z_cur = z_nxt

        v_term = self.dyn.decode_v_lat(z_cur, self.qv_dist)
        g_ens_cal = cal_c0 + cal_c1 * (cum_rew + disc * v_term)
        g_mean = 0.65 * g_ens_cal.min(dim=0).values + 0.35 * g_ens_cal.mean(dim=0)
        if need_epistemic:
            val_var = (g_ens_cal - g_ens_cal.mean(dim=0, keepdim=True)).pow(2).mean(dim=0)
            sigma_raw = ((dyn_var_sum + rpf_var_sum) / float(H)) + 0.25 * val_var / (s_ep.pow(2) + 1e-3)
            sig_ref = torch.clamp(sigma_ep_ema, min=1e-4) if sigma_ep_ema is not None else torch.tensor(0.25, device=dev)
            sigma_norm = torch.clamp(sigma_raw / sig_ref, 0.0, 3.5)
            ep_term = s_ep * lambda_ep * sigma_norm
        else:
            sigma_raw = torch.zeros((N_b,), dtype=torch.float32, device=dev)
            ep_term = 0.0

        prox_pen = 0.5 * (actions - a_prior_anchor).pow(2).mean(dim=(-2, -1))
        seq_full = torch.cat([prev_act.unsqueeze(1), actions], dim=1)
        slew_pen = 0.5 * (seq_full[:, 1:, :] - seq_full[:, :-1, :]).pow(2).mean(dim=(-2, -1))

        extra_terms = (
            ep_term
            + (mem_u_accum / float(H) if mem_tangent is not None else 0.0)
            - s_ep * (self.cfg.prox_penalty * prox_pen + self.cfg.slew_penalty * slew_pen)
        )
        return g_mean, extra_terms, sigma_raw

    def plan(
        self,
        h_ctrl: torch.Tensor,
        z0: torch.Tensor,
        prev_act: torch.Tensor,
        s_adv: torch.Tensor,
        q35_val: torch.Tensor,
        q65_val: torch.Tensor,
        mode: str,
        sigma_ep_ema: Optional[torch.Tensor] = None,
        g_flat: Optional[torch.Tensor] = None,
        live_mem: Optional[LiveEpisodicSurpriseMemory] = None,
        mem_trust_scale: float = 1.0,
        is_eval: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(a_best [B, H, d_a], plan_adv [B], lam_ep [B], accepted [B], sigma_ep [B])`."""
        B = z0.shape[0]
        M = self.M
        d_a = self.policy.act_dim
        dev = z0.device
        hz = torch.cat([h_ctrl, z0], dim=-1)

        with torch.no_grad():
            u_s1, _ = self.policy(hz)
            a_s1 = torch.tanh(u_s1)
            zeros_b = torch.zeros((B,), dtype=torch.float32, device=dev)

        if mode == "s1_reflex_only":
            return a_s1, zeros_b, zeros_b, zeros_b, zeros_b

        any_leaf_grad = any(p.requires_grad for p in self._leaf_params)
        saved_flags: List[bool] = []
        if any_leaf_grad:
            saved_flags = [bool(p.requires_grad) for p in self._leaf_params]
            for p in self._leaf_params:
                p.requires_grad_(False)

        try:
            with torch.no_grad():
                mem_tangent = None
                if live_mem is not None and live_mem.size >= 48:
                    mem_tangent = live_mem.fit_local_woodbury_tangent(z0)
                    a_cal = live_mem.inverse_calibrate_prior(a_s1)
                    a_anchor = (1.0 - mem_trust_scale) * a_s1 + mem_trust_scale * a_cal
                    u_init = safe_atanh(a_anchor)
                    cal_c1, cal_c0 = live_mem.cal_c1, live_mem.cal_c0
                    trust_r = 0.14 + 0.38 * float(mem_trust_scale)
                    eta_step = 0.08 + 0.12 * float(mem_trust_scale)
                else:
                    a_anchor = a_s1
                    u_init = u_s1
                    cal_c1, cal_c0 = 1.0, 0.0
                    trust_r = self.cfg.trust_rad
                    eta_step = self.cfg.eta_steer
                hz_ens = hz.unsqueeze(0).expand(M, B, -1)

            # Single fused Step-0 Direct Nyquist-Vernier Reference + Exact Jacobian pass!
            with torch.enable_grad():
                a0_var = a_anchor[:, 0, :].detach().requires_grad_(True)
                if live_mem is not None and live_mem.act_obs_count >= 24:
                    a0_eff_var = live_mem.map_effective_action_differentiable(a0_var)
                else:
                    a0_eff_var = a0_var
                ql0, al0 = self.out_net.forward_qa_logits(hz_ens, a0_eff_var.unsqueeze(0).expand(M, B, d_a))
                qv0 = self.qv_dist.decode(ql0)
                av0 = self.adv_dist.decode(al0)
                a_ref_vals0 = av0.detach()
                q_abs0 = qv0.detach().mean(dim=0).abs()
                s_c0 = torch.clamp(s_adv, min=0.05)
                q_ratio0 = 0.05 * (q_abs0 + 1.0) / s_c0
                loc_gate0 = torch.clamp((s_adv - 0.12) / 0.30, 0.0, 1.0)
                w_nyq0 = (loc_gate0 * torch.clamp(0.20 + 0.55 * (q_ratio0 - 1.8) / 3.5, 0.0, 0.85)).unsqueeze(0)
                u0_ens_anc = qv0 + w_nyq0 * s_adv * (av0 - a_ref_vals0)
                u0_anc = cal_c0 + cal_c1 * (
                    0.65 * u0_ens_anc.min(dim=0).values + 0.35 * u0_ens_anc.mean(dim=0)
                )
                g_dir0 = torch.autograd.grad(u0_anc.sum(), a0_var, create_graph=False)[0].detach()
                u0_base = u0_anc.detach()

            w0 = self.cfg.u0_anchor_weight
            s_ep = torch.clamp(s_adv, min=0.10)

            # 0th-Order TD-MPC2-style MPPI Random Trajectory Shooting (64 sampled H=3 trajectories)
            if mode == "s2_mppi_zeroth":
                with torch.no_grad():
                    n_pop = int(self.cfg.mppi_samples)
                    noise = torch.randn((B, n_pop - 1, self.H, d_a), device=dev)
                    u_all = torch.cat([u_init.unsqueeze(1), u_init.unsqueeze(1) + self.cfg.mppi_std * noise], dim=1)
                    a_all = torch.tanh(u_all)

                    z_rep = z0.unsqueeze(1).expand(B, n_pop, -1).reshape(B * n_pop, -1)
                    anc_rep = a_anchor.unsqueeze(1).expand(B, n_pop, self.H, d_a).reshape(B * n_pop, self.H, d_a)
                    pa_rep = prev_act.unsqueeze(1).expand(B, n_pop, d_a).reshape(B * n_pop, d_a)
                    lam_zero = torch.zeros((B * n_pop,), dtype=torch.float32, device=dev)

                    g_tail_f, extra_f, _ = self._rollout_psr_tail(
                        z_rep,
                        a_all.reshape(B * n_pop, self.H, d_a),
                        anc_rep,
                        pa_rep,
                        s_adv,
                        lam_zero,
                        sigma_ep_ema=sigma_ep_ema,
                        need_epistemic=False,
                    )
                    da0_pop = a_all[:, :, 0, :] - a_anchor[:, 0:1, :]
                    u0_lin_pop = u0_base.unsqueeze(1) + torch.sum(g_dir0.unsqueeze(1) * da0_pop, dim=-1)
                    j_pop = w0 * u0_lin_pop + (1.0 - w0) * g_tail_f.view(B, n_pop) + extra_f.view(B, n_pop)

                    weights = F.softmax(
                        self.cfg.mppi_temp * (j_pop - j_pop.max(dim=-1, keepdim=True).values) / s_ep,
                        dim=-1,
                    )
                    a_mppi = torch.sum(weights[:, :, None, None] * a_all, dim=1)
                    adv_mppi = torch.clamp((j_pop * weights).sum(dim=-1) - j_pop[:, 0], min=0.0)
                    return a_mppi, adv_mppi, zeros_b, (adv_mppi > 0.0).float(), zeros_b

            # Compute Epistemic Valence lambda_ep(z_t)
            need_ep = mode != "s2_greedy_no_epistemic"
            gf_t = g_flat if g_flat is not None else torch.zeros((), dtype=torch.float32, device=dev)
            if mode == "s2_greedy_no_epistemic":
                lam_ep = zeros_b
            elif mode == "s2_fixed_optimism":
                lam_ep = torch.full((B,), 1.45 * self.cfg.lambda_ep_mag, dtype=torch.float32, device=dev)
            elif mode == "ecc_adaptive_epistemic":
                if live_mem is not None and live_mem.size >= 48:
                    lam_ep = torch.full((B,), -0.10, dtype=torch.float32, device=dev)
                else:
                    with torch.enable_grad():
                        a0_p = a_anchor[:, 0, :].detach().requires_grad_(True)
                        z0_e = z0.detach().unsqueeze(0).expand(M, B, -1)
                        _, _, c_log0, _ = self.dyn.step(z0_e, a0_p.unsqueeze(0).expand(M, B, d_a))
                        p_s1 = torch.sigmoid(c_log0).min(dim=0).values
                        g_surv = torch.autograd.grad(p_s1.sum(), a0_p, create_graph=False)[0]
                    with torch.no_grad():
                        span = torch.clamp(q65_val - q35_val, min=0.25)
                        low_val = torch.clamp((q35_val - u0_base) / (0.50 * span + 1e-4), 0.0, 1.0)
                        high_val = torch.clamp((u0_base - q65_val) / (0.50 * span + 1e-4), 0.0, 1.0)
                        g_surv_rms = torch.sqrt(g_surv.pow(2).mean(dim=-1) + 1e-10)
                        h_drop = 1.0 - p_s1.detach()
                        h_cliff = torch.clamp(
                            torch.maximum((h_drop - 0.05) / 0.15, (g_surv_rms - 0.020) / 0.045),
                            0.0,
                            1.0,
                        )
                        safe_cur = (1.0 - h_cliff) * torch.maximum(gf_t.expand_as(low_val), 0.70 * low_val)
                        caut_gate = (1.0 - gf_t) * torch.maximum(high_val, h_cliff)
                        if is_eval:
                            # Test-time deliberation: exploit + cliff/uncertainty caution (zero exploratory regret!)
                            lam_ep = -self.cfg.lambda_ep_mag * caut_gate
                        else:
                            # Online rollout deliberation: +curiosity on floors/low-U, -caution near high-U/cliffs!
                            lam_ep = self.cfg.lambda_ep_mag * (safe_cur - caut_gate)
            else:
                raise ValueError(f"Unknown planning mode '{mode}'")

            # 1st-Order H=3, K=2 Action-Space Trust-Region Counterfactual Gradient Steering
            a_k = a_anchor.detach().clone()
            j_init_lin = torch.zeros((B,), dtype=torch.float32, device=dev)
            v_init_lin = torch.zeros((B,), dtype=torch.float32, device=dev)
            sig_init = torch.zeros((B,), dtype=torch.float32, device=dev)

            for k_idx in range(self.cfg.steer_iters):
                with torch.enable_grad():
                    a_var = a_k.detach().requires_grad_(True)
                    g_tail, extra_t, sig_k = self._rollout_psr_tail(
                        z0.detach(),
                        a_var,
                        a_anchor.detach(),
                        prev_act.detach(),
                        s_adv.detach(),
                        lam_ep.detach(),
                        sigma_ep_ema=sigma_ep_ema,
                        need_epistemic=need_ep,
                        live_mem=live_mem,
                        mem_tangent=mem_tangent,
                    )
                    u0_lin = u0_base + torch.sum(g_dir0 * (a_var[:, 0, :] - a_anchor[:, 0, :].detach()), dim=-1)
                    v_k = w0 * u0_lin + (1.0 - w0) * g_tail
                    j_k = v_k + extra_t
                    if k_idx == 0:
                        j_init_lin = j_k.detach()
                        v_init_lin = v_k.detach()
                        sig_init = sig_k.detach()
                    grad_a = torch.autograd.grad(j_k.sum(), a_var, create_graph=False)[0]

                with torch.no_grad():
                    g_rms = torch.sqrt(grad_a.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-12)
                    # SNR-damped proportional counterfactual step (zero bang-bang jump on flat/small gradients!)
                    g_unit = grad_a / (g_rms + 0.20 * s_ep.view(1, 1, 1) + 1e-5)
                    a_step = a_k + eta_step * g_unit
                    a_k = torch.clamp(
                        torch.clamp(a_step, a_anchor - trust_r, a_anchor + trust_r),
                        -0.995,
                        0.995,
                    )

            # Exact Value-Safe Monotonic Acceptance Check using TRUE NONLINEAR direct step-0 critic!
            with torch.no_grad():
                a_cand = a_k
                a0_c_eff = (
                    live_mem.map_effective_action(a_cand[:, 0, :])
                    if (live_mem is not None and live_mem.act_obs_count >= 24)
                    else a_cand[:, 0, :]
                )
                u0_ens_f = self.out_net.nyquist_vernier_from_ref(
                    hz_ens, a0_c_eff.unsqueeze(0).expand(M, B, d_a), a_ref_vals0, w_nyq0,
                    self.qv_dist, self.adv_dist, s_adv,
                )
                u0_true_f = cal_c0 + cal_c1 * (
                    0.65 * u0_ens_f.min(dim=0).values + 0.35 * u0_ens_f.mean(dim=0)
                )
                g_tail_f, extra_f, sig_final = self._rollout_psr_tail(
                    z0,
                    a_cand,
                    a_anchor,
                    prev_act,
                    s_adv,
                    lam_ep,
                    sigma_ep_ema=sigma_ep_ema,
                    need_epistemic=need_ep,
                    live_mem=live_mem,
                    mem_tangent=mem_tangent,
                )
                v_true_f = w0 * u0_true_f + (1.0 - w0) * g_tail_f
                j_final = v_true_f + extra_f
                margin = self.cfg.improve_margin * s_ep if (live_mem is None) else 0.0
                if mode == "ecc_adaptive_epistemic" and live_mem is None:
                    if is_eval:
                        val_safe = v_true_f > (v_init_lin + 0.5 * margin)
                    else:
                        val_safe = (lam_ep > 0.02) | (v_true_f >= v_init_lin - 0.002 * s_ep)
                    improved = (j_final > (j_init_lin + margin)) & val_safe
                else:
                    improved = j_final > (j_init_lin + margin)
                a_best = torch.where(improved.view(B, 1, 1), a_cand, a_anchor)
                plan_adv = torch.where(improved, F.relu(j_final - j_init_lin), zeros_b)
                sig_out = torch.where(improved, sig_final, sig_init)
                return a_best, plan_adv, lam_ep, improved.float(), sig_out
        finally:
            if any_leaf_grad:
                for p, fl in zip(self._leaf_params, saved_flags):
                    p.requires_grad_(fl)


class CUDAGraphRolloutStepper:
    """Static `B = num_envs` CUDAGraph wrapper for zero-overhead batched online rollout deliberation."""

    def __init__(
        self,
        dpsr_enc: ZeroJEPADPSREncoder,
        planner: ECCSystem2Planner,
        batch_size: int,
        mode: str,
        device: torch.device,
        use_graph: bool = True,
    ):
        self.dpsr = dpsr_enc
        self.planner = planner
        self.B = int(batch_size)
        self.mode = str(mode)
        self.device = device
        self.use_graph = bool(use_graph and device.type == "cuda")

        d_o = dpsr_enc.obs_dim
        d_a = dpsr_enc.act_dim
        H = planner.H

        self.st_no8 = torch.zeros((self.B, 8, d_o), dtype=torch.float32, device=device)
        self.st_nd7 = torch.zeros((self.B, 7, d_o), dtype=torch.float32, device=device)
        self.st_act7 = torch.zeros((self.B, 7, d_a), dtype=torch.float32, device=device)
        self.st_s_adv = torch.tensor(0.50, dtype=torch.float32, device=device)
        self.st_q35 = torch.tensor(0.20, dtype=torch.float32, device=device)
        self.st_q65 = torch.tensor(0.70, dtype=torch.float32, device=device)
        self.st_sig_ema = torch.tensor(0.25, dtype=torch.float32, device=device)
        self.st_g_flat = torch.tensor(0.0, dtype=torch.float32, device=device)

        self.out_h = torch.zeros((self.B, dpsr_enc.h_dim), dtype=torch.float32, device=device)
        self.out_z = torch.zeros((self.B, dpsr_enc.latent_dim), dtype=torch.float32, device=device)
        self.out_chunk = torch.zeros((self.B, H, d_a), dtype=torch.float32, device=device)
        self.out_adv = torch.zeros((self.B,), dtype=torch.float32, device=device)
        self.out_lam = torch.zeros((self.B,), dtype=torch.float32, device=device)
        self.out_acc = torch.zeros((self.B,), dtype=torch.float32, device=device)
        self.out_sig = torch.zeros((self.B,), dtype=torch.float32, device=device)
        self._graph: Optional[torch.cuda.CUDAGraph] = None

        if self.use_graph:
            self._capture()

    def _body(self) -> None:
        with torch.no_grad():
            h_c, z_c = self.dpsr.forward_h_and_z(self.st_no8, self.st_nd7, self.st_act7)
            self.out_h.copy_(h_c)
            self.out_z.copy_(z_c)
        chunk, adv, lam, acc, sig = self.planner.plan(
            h_ctrl=self.out_h,
            z0=self.out_z,
            prev_act=self.st_act7[:, -1],
            s_adv=self.st_s_adv,
            q35_val=self.st_q35,
            q65_val=self.st_q65,
            mode=self.mode,
            sigma_ep_ema=self.st_sig_ema,
            g_flat=self.st_g_flat,
            live_mem=None,
        )
        with torch.no_grad():
            self.out_chunk.copy_(chunk)
            self.out_adv.copy_(adv)
            self.out_lam.copy_(lam)
            self.out_acc.copy_(acc)
            self.out_sig.copy_(sig)

    def _capture(self) -> None:
        enc_p = list(self.dpsr.parameters())
        saved = [bool(p.requires_grad) for p in enc_p]
        for p in enc_p:
            p.requires_grad_(False)
        try:
            self._body()
            s_cap = torch.cuda.Stream()
            s_cap.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_cap):
                self._body()
                self._body()
            torch.cuda.current_stream().wait_stream(s_cap)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._body()
            self._graph = g
        finally:
            for p, fl in zip(enc_p, saved):
                p.requires_grad_(fl)

    def run(
        self,
        no8: torch.Tensor,
        nd7: torch.Tensor,
        act7: torch.Tensor,
        s_adv: torch.Tensor,
        q35: torch.Tensor,
        q65: torch.Tensor,
        sig_ema: torch.Tensor,
        g_flat: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        with torch.no_grad():
            self.st_no8.copy_(no8)
            self.st_nd7.copy_(nd7)
            self.st_act7.copy_(act7)
            self.st_s_adv.copy_(s_adv)
            self.st_q35.copy_(q35)
            self.st_q65.copy_(q65)
            self.st_sig_ema.copy_(sig_ema)
            self.st_g_flat.copy_(g_flat)
        if self._graph is not None:
            self._graph.replay()
        else:
            self._body()
        return self.out_h, self.out_z, self.out_chunk, self.out_adv, self.out_lam, self.out_acc, self.out_sig


# ==============================================================================
# 6. Stratified GPU Episode Trajectory Buffer (Uniform + Recent + Elite TTL!)
# ==============================================================================


@dataclass
class _EliteSlot:
    ep_ret: float
    env_i: int
    s_i: int
    e_i: int


class GPUMultiHorizonBuffer:
    def __init__(
        self,
        num_envs: int,
        cap_per_env: int,
        obs_dim: int,
        act_dim: int,
        plan_horizon: int,
        gamma: float,
        max_horizon: int,
        recent_window_per_env: int,
        max_elites: int,
        device: torch.device,
    ):
        self.num_envs = int(num_envs)
        self.cap = int(cap_per_env)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.H = int(plan_horizon)
        self.gamma = float(gamma)
        self.recent_window_per_env = int(recent_window_per_env)
        self.max_elites = int(max_elites)
        self.ttl_rows = max(256, 60_000 // self.num_envs)
        self.device = device

        self.obs = torch.zeros((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((self.num_envs, self.cap, act_dim), dtype=torch.float32, device=device)
        self.plan_chunk = torch.zeros(
            (self.num_envs, self.cap, self.H, act_dim), dtype=torch.float32, device=device
        )
        self.plan_adv = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.rew = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.term = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.ep_start = torch.zeros((self.num_envs, self.cap), dtype=torch.long, device=device)
        self.ep_end = torch.full((self.num_envs, self.cap), 999_999_999, dtype=torch.long, device=device)

        self.ptr = 0
        self.cur_ep_start = np.zeros((self.num_envs,), dtype=np.int64)
        self.cur_ep_ret = np.zeros((self.num_envs,), dtype=np.float64)
        self.elites: List[_EliteSlot] = []

        self.ptr_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.max_ptr_gpu = torch.zeros((), dtype=torch.long, device=device)
        self.rec_lo_f64_gpu = torch.zeros((), dtype=torch.float64, device=device)
        self.rec_span_f64_gpu = torch.ones((), dtype=torch.float64, device=device)

        self.has_elite_gpu = torch.zeros((), dtype=torch.bool, device=device)
        self.num_elite_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.max_elite_idx_gpu = torch.zeros((), dtype=torch.long, device=device)
        self.elite_env_gpu = torch.zeros((self.max_elites,), dtype=torch.long, device=device)
        self.elite_s_gpu = torch.zeros((self.max_elites,), dtype=torch.long, device=device)
        self.elite_span_f64_gpu = torch.ones((self.max_elites,), dtype=torch.float64, device=device)

        steps_ar = torch.arange(max_horizon + 1, dtype=torch.float32, device=device)
        self.gamma_pows = self.gamma ** steps_ar
        self.ent_disc_pows = self.gamma * (1.0 - (self.gamma ** steps_ar)) / max(1.0 - self.gamma, 1e-8)
        self.zero_act = torch.zeros((1, 1, self.act_dim), dtype=torch.float32, device=device)

    def _sync_elites(self) -> None:
        min_row = max(0, self.ptr - self.ttl_rows)
        self.elites = [sl for sl in self.elites if sl.e_i >= min_row]
        n = len(self.elites)
        if n == 0:
            self.has_elite_gpu.fill_(False)
            return
        self.has_elite_gpu.fill_(True)
        self.num_elite_f64_gpu.fill_(float(n))
        self.max_elite_idx_gpu.fill_(n - 1)
        for idx, sl in enumerate(self.elites):
            self.elite_env_gpu[idx] = sl.env_i
            self.elite_s_gpu[idx] = sl.s_i
            self.elite_span_f64_gpu[idx] = float(max(sl.e_i - sl.s_i + 1, 1))

    def add_step_batch(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        plan_chunk_gpu: torch.Tensor,
        plan_adv_gpu: torch.Tensor,
        rew: np.ndarray,
        next_obs: np.ndarray,
        term: np.ndarray,
        done: np.ndarray,
    ) -> None:
        p = self.ptr
        assert p < self.cap, f"Buffer overflow: ptr={p} >= cap={self.cap}"
        self.obs[:, p].copy_(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        self.act[:, p].copy_(torch.as_tensor(act, dtype=torch.float32, device=self.device))
        self.plan_chunk[:, p].copy_(plan_chunk_gpu)
        self.plan_adv[:, p].copy_(plan_adv_gpu)
        self.rew[:, p].copy_(torch.as_tensor(rew, dtype=torch.float32, device=self.device))
        self.next_obs[:, p].copy_(torch.as_tensor(next_obs, dtype=torch.float32, device=self.device))
        self.term[:, p].copy_(torch.as_tensor(term, dtype=torch.float32, device=self.device))
        self.ep_start[:, p].copy_(torch.as_tensor(self.cur_ep_start, dtype=torch.long, device=self.device))
        self.cur_ep_ret += rew.astype(np.float64)

        elite_changed = False
        for i in range(self.num_envs):
            if done[i]:
                s_i = int(self.cur_ep_start[i])
                self.ep_end[i, s_i : p + 1] = p
                ep_r = float(self.cur_ep_ret[i])
                if (p - s_i + 1) >= 8:
                    if len(self.elites) < self.max_elites:
                        self.elites.append(_EliteSlot(ep_r, i, s_i, p))
                        elite_changed = True
                    else:
                        w_idx = min(range(len(self.elites)), key=lambda k: self.elites[k].ep_ret)
                        if ep_r >= self.elites[w_idx].ep_ret:
                            self.elites[w_idx] = _EliteSlot(ep_r, i, s_i, p)
                            elite_changed = True
                self.cur_ep_start[i] = p + 1
                self.cur_ep_ret[i] = 0.0

        self.ptr = p + 1
        self.ptr_f64_gpu.fill_(float(self.ptr))
        self.max_ptr_gpu.fill_(max(self.ptr - 1, 0))
        rec_lo = max(0, self.ptr - self.recent_window_per_env)
        self.rec_lo_f64_gpu.fill_(float(rec_lo))
        self.rec_span_f64_gpu.fill_(float(max(self.ptr - rec_lo, 1)))
        if elite_changed or (self.ptr % 128 == 0):
            self._sync_elites()

    def _sample_indices(
        self, batch_size: int, recent_frac: float, elite_frac: float, num_slices: int = 1
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        K = int(num_slices)
        B_sl = int(batch_size)
        B_rec = int(round(B_sl * recent_frac))
        B_eli = int(round(B_sl * elite_frac))
        B_uni = B_sl - B_rec - B_eli

        u_env = torch.rand((K, B_uni + B_rec), dtype=torch.float64, device=self.device)
        env_ur = torch.clamp((u_env * float(self.num_envs)).long(), 0, self.num_envs - 1)

        t_uni = torch.minimum(
            (torch.rand((K, B_uni), dtype=torch.float64, device=self.device) * self.ptr_f64_gpu).long(),
            self.max_ptr_gpu,
        )
        t_rec = torch.minimum(
            (
                self.rec_lo_f64_gpu
                + torch.rand((K, B_rec), dtype=torch.float64, device=self.device) * self.rec_span_f64_gpu
            ).long(),
            self.max_ptr_gpu,
        )

        k_el = torch.minimum(
            (torch.rand((K, B_eli), dtype=torch.float64, device=self.device) * self.num_elite_f64_gpu).long(),
            self.max_elite_idx_gpu,
        )
        u_el = torch.rand((K, B_eli), dtype=torch.float64, device=self.device)
        t_el_true = torch.minimum(
            self.elite_s_gpu[k_el] + (u_el * self.elite_span_f64_gpu[k_el]).long(), self.max_ptr_gpu
        )
        t_el_fb = torch.minimum((u_el * self.ptr_f64_gpu).long(), self.max_ptr_gpu)
        env_el_fb = torch.clamp(
            (torch.rand((K, B_eli), dtype=torch.float64, device=self.device) * float(self.num_envs)).long(),
            0,
            self.num_envs - 1,
        )
        t_eli = torch.where(self.has_elite_gpu, t_el_true, t_el_fb)
        env_eli = torch.where(self.has_elite_gpu, self.elite_env_gpu[k_el], env_el_fb)

        env_idx = torch.cat([env_ur, env_eli], dim=1).reshape(-1)
        t_idx = torch.cat([t_uni, t_rec, t_eli], dim=1).reshape(-1)
        is_recent = torch.cat(
            [
                torch.zeros((K, B_uni), dtype=torch.float32, device=self.device),
                torch.ones((K, B_rec + B_eli), dtype=torch.float32, device=self.device),
            ],
            dim=1,
        ).reshape(-1)
        return env_idx, t_idx, is_recent

    def _extract_after_window(
        self, env_idx: torch.Tensor, last_q: torch.Tensor, s: torch.Tensor, W: int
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

    def _multi_step_horizon(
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
        boot_disc = self.gamma_pows[steps_taken] * alive_after
        ent_disc = self.ent_disc_pows[steps_taken] * alive_after
        b_obs, b_act = self._extract_after_window(env_idx, last_q, s, W)
        return disc_rew_sum, boot_disc, ent_disc, b_obs, b_act

    def sample_wm_sequence_batch(
        self, batch_size: int, W: int, H_wm: int, recent_frac: float, elite_frac: float
    ) -> Dict[str, torch.Tensor]:
        env_idx, t_idx, _ = self._sample_indices(batch_size, recent_frac, elite_frac, num_slices=1)
        s = self.ep_start[env_idx, t_idx]
        e = torch.minimum(self.ep_end[env_idx, t_idx], self.max_ptr_gpu)

        offs_hist = torch.arange(-(W - 1), 1, dtype=torch.long, device=self.device)
        q_hist = torch.maximum(t_idx[:, None] + offs_hist[None, :], s[:, None])
        obs_hist = self.obs[env_idx[:, None], q_hist]

        offs_fut = torch.arange(0, H_wm, dtype=torch.long, device=self.device)
        q_fut_raw = t_idx[:, None] + offs_fut[None, :]
        valid_wm = (q_fut_raw <= e[:, None]).float()
        q_fut = torch.minimum(q_fut_raw, e[:, None])
        obs_fut = self.next_obs[env_idx[:, None], q_fut]
        seq_obs = torch.cat([obs_hist, obs_fut], dim=1)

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
        return {
            "seq_obs": seq_obs,
            "seq_act": seq_act,
            "valid_wm": valid_wm,
            "fut_rew": fut_rew,
            "fut_term": fut_term,
        }

    def sample_multi_horizon_pool(
        self,
        batch_size: int,
        num_slices: int,
        W: int,
        h_short: int,
        h_med: int,
        h_long: int,
        recent_frac: float,
        elite_frac: float,
    ) -> Dict[str, torch.Tensor]:
        env_idx, t_idx, is_rec = self._sample_indices(batch_size, recent_frac, elite_frac, num_slices=num_slices)
        s = self.ep_start[env_idx, t_idx]
        e = torch.minimum(self.ep_end[env_idx, t_idx], self.max_ptr_gpu)

        offs_hist = torch.arange(-(W - 1), 1, dtype=torch.long, device=self.device)
        q_hist = torch.maximum(t_idx[:, None] + offs_hist[None, :], s[:, None])
        obs_win = self.obs[env_idx[:, None], q_hist]

        offs_act7 = torch.arange(-(W - 1), 0, dtype=torch.long, device=self.device)
        q_act7_raw = t_idx[:, None] + offs_act7[None, :]
        a7_valid = q_act7_raw >= s[:, None]
        q_act7 = torch.maximum(q_act7_raw, s[:, None])
        act_win = torch.where(a7_valid.unsqueeze(-1), self.act[env_idx[:, None], q_act7], self.zero_act)

        r1, d1, ed1, bo1, ba1 = self._multi_step_horizon(env_idx, t_idx, s, e, 1, W)
        r5, d5, ed5, bo5, ba5 = self._multi_step_horizon(env_idx, t_idx, s, e, h_short, W)
        r20, d20, ed20, bo20, ba20 = self._multi_step_horizon(env_idx, t_idx, s, e, h_med, W)
        r50, d50, ed50, bo50, ba50 = self._multi_step_horizon(env_idx, t_idx, s, e, h_long, W)

        return {
            "obs_win": obs_win,
            "act_win": act_win,
            "act_cur": self.act[env_idx, t_idx],
            "plan_chunk": self.plan_chunk[env_idx, t_idx],
            "plan_adv": self.plan_adv[env_idx, t_idx],
            "is_recent": is_rec,
            "r1": r1,
            "d1": d1,
            "ed1": ed1,
            "bo1": bo1,
            "ba1": ba1,
            "r5": r5,
            "d5": d5,
            "ed5": ed5,
            "bo5": bo5,
            "ba5": ba5,
            "r20": r20,
            "d20": d20,
            "ed20": ed20,
            "bo20": bo20,
            "ba20": ba20,
            "r50": r50,
            "d50": d50,
            "ed50": ed50,
            "bo50": bo50,
            "ba50": ba50,
        }


# ==============================================================================
# 7. Zero-GPU-Contention L2-Cache CPU Deterministic Evaluation Adapter
# ==============================================================================


class ECCZeroContentionCPUEvalActor:
    """
    Copies the compact `~1.05M` ECC snapshot onto CPU (`1` thread in L2 cache) at checkpoint
    boundaries so `evaluate_policy` runs in ~2-4s with ZERO GPU context switches!
    """

    def __init__(
        self,
        dpsr_cpu: ZeroJEPADPSREncoder,
        planner_cpu: ECCSystem2Planner,
        obs_rms: RunningMeanStd,
        delta_rms: ZeroCenteredRMS,
        s_adv_val: float,
        q35_val: float,
        q65_val: float,
        obs_clip: float,
        delta_clip: float,
        mode: str,
        replan_every: int = 3,
        sigma_ep_val: float = 0.25,
        g_flat_val: float = 0.0,
    ):
        self.dpsr = dpsr_cpu
        self.planner = planner_cpu
        self.obs_dim = dpsr_cpu.obs_dim
        self.act_dim = dpsr_cpu.act_dim
        self.W = 8
        self.mode = str(mode)
        self.replan_every = max(1, int(replan_every))

        self.obs_mean = obs_rms.mean.astype(np.float32).copy()
        self.obs_istd = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
        self.delta_istd = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).copy()
        self.obs_clip = float(obs_clip)
        self.delta_clip = float(delta_clip)

        self.s_adv_t = torch.tensor(float(s_adv_val), dtype=torch.float32)
        self.q35_t = torch.tensor(float(q35_val), dtype=torch.float32)
        self.q65_t = torch.tensor(float(q65_val), dtype=torch.float32)
        self.sig_ema_t = torch.tensor(float(sigma_ep_val), dtype=torch.float32)
        self.g_flat_t = torch.tensor(float(g_flat_val), dtype=torch.float32)

        self._obs_win = np.zeros((1, self.W, self.obs_dim), dtype=np.float32)
        self._act_win = np.zeros((1, self.W - 1, self.act_dim), dtype=np.float32)
        self._first_step = True
        self._step_in_chunk = 0
        self._cached_delta0_np = np.zeros((self.act_dim,), dtype=np.float32)
        self.accept_steps = 0
        self.plan_calls = 0

    def reset_episode(self) -> None:
        self._obs_win.fill(0.0)
        self._act_win.fill(0.0)
        self._first_step = True
        self._step_in_chunk = 0
        self._cached_delta0_np.fill(0.0)

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = np.asarray(obs, dtype=np.float32)
        if self._first_step:
            self._obs_win[0, :] = o[None, :]
            self._first_step = False
            self._step_in_chunk = 0
            self._cached_delta0_np.fill(0.0)
        else:
            self._obs_win[0, :-1] = self._obs_win[0, 1:]
            self._obs_win[0, -1] = o

        no_np = np.clip((self._obs_win - self.obs_mean) * self.obs_istd, -self.obs_clip, self.obs_clip)
        nd_np = np.clip(
            (self._obs_win[:, 1:] - self._obs_win[:, :-1]) * self.delta_istd,
            -self.delta_clip,
            self.delta_clip,
        )
        act_t = torch.from_numpy(self._act_win)
        with torch.no_grad():
            h_c, z_c = self.dpsr.forward_h_and_z(
                torch.from_numpy(no_np), torch.from_numpy(nd_np), act_t
            )
            a_s1_0 = self.planner.policy.first_deterministic(torch.cat([h_c, z_c], dim=-1))[0].numpy().astype(
                np.float32
            )

        if self.mode == "s1_reflex_only":
            a0 = np.clip(a_s1_0, -1.0, 1.0)
        else:
            if self._step_in_chunk == 0:
                chunk, _, _, acc, _ = self.planner.plan(
                    h_ctrl=h_c,
                    z0=z_c,
                    prev_act=act_t[:, -1],
                    s_adv=self.s_adv_t,
                    q35_val=self.q35_t,
                    q65_val=self.q65_t,
                    mode=self.mode,
                    sigma_ep_ema=self.sig_ema_t,
                    g_flat=self.g_flat_t,
                    live_mem=None,
                    is_eval=True,
                )
                a_star_0 = np.clip(chunk[0, 0].detach().numpy().astype(np.float32), -1.0, 1.0)
                self._cached_delta0_np[:] = a_star_0 - a_s1_0
                self.accept_steps += int(float(acc.item()) > 0.5)
                self.plan_calls += 1
                a0 = a_star_0
            else:
                decay = 0.75 ** self._step_in_chunk
                a0 = np.clip(a_s1_0 + decay * self._cached_delta0_np, -1.0, 1.0).astype(np.float32)
            self._step_in_chunk = (self._step_in_chunk + 1) % self.replan_every

        self._act_win[0, :-1] = self._act_win[0, 1:]
        self._act_win[0, -1] = a0
        return a0


def _build_cpu_eval_snapshot(
    dpsr_targ: ZeroJEPADPSREncoder,
    dynamics: DecomposedActionSteeredDynamics,
    outcome_net: EnsembleMultiHorizonVernierOutcome,
    policy_ema: ECCSystem1Policy,
    rew_dist: ExactSymExpCategorical,
    qv_dist: ExactSymExpCategorical,
    adv_dist: ExactSymExpCategorical,
    cfg: ECCProofConfig,
) -> Tuple[ZeroJEPADPSREncoder, ECCSystem2Planner]:
    cpu = torch.device("cpu")
    dpsr_c = copy.deepcopy(dpsr_targ).to(cpu).eval()
    dyn_c = copy.deepcopy(dynamics).to(cpu).eval()
    out_c = copy.deepcopy(outcome_net).to(cpu).eval()
    pol_c = copy.deepcopy(policy_ema).to(cpu).eval()
    rd_c = copy.deepcopy(rew_dist).to(cpu).eval()
    qd_c = copy.deepcopy(qv_dist).to(cpu).eval()
    ad_c = copy.deepcopy(adv_dist).to(cpu).eval()
    for mod in (dpsr_c, dyn_c, out_c, pol_c, rd_c, qd_c, ad_c):
        for p in mod.parameters():
            p.requires_grad_(False)
    planner_c = ECCSystem2Planner(dyn_c, out_c, pol_c, rd_c, qd_c, ad_c, cfg)
    return dpsr_c, planner_c


# ==============================================================================
# 8. Core High-Throughput CUDAGraph Training Loop (`train_ecc_variant`)
# ==============================================================================


def _grad_norm_tensor(params: List[nn.Parameter]) -> torch.Tensor:
    valid = [torch.linalg.vector_norm(p.grad.detach()) for p in params if p.grad is not None]
    if not valid:
        return torch.zeros(())
    return torch.linalg.vector_norm(torch.stack(valid))


def train_ecc_variant(
    task_id: str,
    seed: int,
    variant: str = "ecc_adaptive_epistemic",
    budget_steps_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    run_paired_toggle: bool = False,
    save_checkpoint: bool = False,
    results_root: Path = PROOF_RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    if task_id not in TASK_SPECS:
        raise ValueError(f"Unknown task_id='{task_id}'. Valid: {ALL_TASKS}")
    if variant not in STUDY_A_VARIANTS:
        raise ValueError(f"Unknown variant='{variant}'. Valid: {STUDY_A_VARIANTS}")

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    set_global_seed(seed)

    cfg = ECCProofConfig(variant=variant)
    spec = TASK_SPECS[task_id]
    budget_steps = int(budget_steps_override) if budget_steps_override is not None else int(spec.budget_steps)
    eval_interval = int(eval_interval_override) if eval_interval_override is not None else 50_000

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph = bool(cfg.use_cuda_graph and device.type == "cuda")

    N_envs = int(cfg.num_envs)
    W = int(cfg.history_len)
    M = int(cfg.ensemble_size)
    B = int(cfg.batch_size)
    K_fast = int(cfg.fast_slices)

    envs = [make_env(task_id, seed=seed * 10_000 + 1 + i * 997) for i in range(N_envs)]
    obs_dim = int(envs[0].observation_space.shape[0])
    act_dim = int(envs[0].action_space.shape[0])

    per_dim_ent = max(
        cfg.entropy_base_per_dim + cfg.entropy_logdim_slope * math.log(max(act_dim, 1)),
        cfg.entropy_min_per_dim,
    )
    target_entropy = float(per_dim_ent)
    has_epistemic_curiosity = variant in ("ecc_adaptive_epistemic", "s2_fixed_optimism")

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    delta_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.delta_clip)

    obs_mean_g = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
    obs_istd_g = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    delta_istd_g = torch.ones((obs_dim,), dtype=torch.float32, device=device)

    def sync_rms_to_gpu() -> None:
        obs_mean_g.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=device))
        obs_istd_g.copy_(
            torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=device) + 1e-8)
        )
        delta_istd_g.copy_(
            torch.rsqrt(torch.as_tensor(delta_rms.sq_mean, dtype=torch.float32, device=device) + 1e-6)
        )

    def norm_obs_t(raw_o: torch.Tensor) -> torch.Tensor:
        return torch.clamp((raw_o - obs_mean_g) * obs_istd_g, -cfg.obs_clip, cfg.obs_clip)

    def norm_delta_t(raw_d: torch.Tensor) -> torch.Tensor:
        return torch.clamp(raw_d * delta_istd_g, -cfg.delta_clip, cfg.delta_clip)

    rew_dist = ExactSymExpCategorical(
        num_bins=cfg.rew_bins, symlog_max=cfg.rew_symlog_max, atom_scale=cfg.rew_atom_scale, smooth_eps=0.0
    ).to(device)
    qv_dist = ExactSymExpCategorical(
        num_bins=cfg.qv_bins,
        symlog_max=cfg.qv_symlog_max,
        atom_scale=cfg.qv_atom_scale,
        smooth_eps=cfg.target_smooth_eps,
    ).to(device)
    adv_dist = ExactSymExpCategorical(
        num_bins=cfg.adv_bins,
        symlog_max=cfg.adv_symlog_max,
        atom_scale=1.0,
        smooth_eps=cfg.target_smooth_eps,
    ).to(device)

    dpsr_enc = ZeroJEPADPSREncoder(
        obs_dim=obs_dim,
        act_dim=act_dim,
        conv_hidden=cfg.hist_conv_hidden,
        ctx_dim=cfg.hist_ctx_dim,
        latent_dim=cfg.latent_dim,
        num_blocks=cfg.num_blocks,
    ).to(device)
    dpsr_targ = copy.deepcopy(dpsr_enc).to(device)
    for p in dpsr_targ.parameters():
        p.requires_grad_(False)

    dynamics = DecomposedActionSteeredDynamics(
        ensemble_size=M,
        latent_dim=cfg.latent_dim,
        act_dim=act_dim,
        hidden_dim=cfg.psr_hidden_dim,
        rew_bins=cfg.rew_bins,
        qv_bins=cfg.qv_bins,
    ).to(device)

    kin_jac_head = LagAwareKinematicResponseHead(
        obs_dim=obs_dim, act_dim=act_dim, hidden_dim=128
    ).to(device)

    outcome_net = EnsembleMultiHorizonVernierOutcome(
        ensemble_size=M,
        h_dim=dpsr_enc.h_dim,
        latent_dim=cfg.latent_dim,
        act_dim=act_dim,
        hidden_dim=cfg.critic_hidden_dim,
        num_blocks=cfg.num_blocks,
        qv_bins=cfg.qv_bins,
        adv_bins=cfg.adv_bins,
        rpf_dim=cfg.rpf_dim,
    ).to(device)
    outcome_targ = copy.deepcopy(outcome_net).to(device)
    for p in outcome_targ.parameters():
        p.requires_grad_(False)

    policy_s1 = ECCSystem1Policy(
        h_dim=dpsr_enc.h_dim,
        pd_dim=dpsr_enc.pd_dim,
        latent_dim=cfg.latent_dim,
        act_dim=act_dim,
        plan_horizon=cfg.plan_horizon,
        hidden_dim=cfg.actor_hidden_dim,
        num_blocks=cfg.num_blocks,
        log_std_min=cfg.log_std_min,
        log_std_max=cfg.log_std_max,
        mean_tanh_limit=cfg.mean_tanh_limit,
    ).to(device)
    policy_ema = copy.deepcopy(policy_s1).to(device)
    for p in policy_ema.parameters():
        p.requires_grad_(False)

    log_alpha = nn.Parameter(
        torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=device)
    )

    planner = ECCSystem2Planner(
        dynamics=dynamics,
        outcome_net=outcome_net,
        policy_s1=policy_s1,
        rew_dist=rew_dist,
        qv_dist=qv_dist,
        adv_dist=adv_dist,
        cfg=cfg,
    )

    enc_params = list(dpsr_enc.parameters())
    dyn_params = list(dynamics.parameters()) + list(kin_jac_head.parameters())
    out_params = outcome_net.trainable_parameters()
    pol_params = list(policy_s1.parameters())

    world_out_opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": cfg.lr * cfg.enc_lr_scale, "weight_decay": 0.0},
            {"params": dyn_params, "lr": cfg.lr, "weight_decay": 0.0},
            {"params": out_params, "lr": cfg.lr, "weight_decay": 0.0},
        ],
        capturable=use_graph,
        foreach=use_graph,
    )
    policy_opt = torch.optim.AdamW(
        pol_params, lr=cfg.lr, weight_decay=0.0, capturable=use_graph, foreach=use_graph
    )
    alpha_opt = torch.optim.Adam(
        [log_alpha], lr=cfg.alpha_lr, capturable=use_graph, foreach=use_graph
    )

    proj_world = collect_projected_modules([dpsr_enc, dynamics, kin_jac_head, outcome_net])
    proj_pol = collect_projected_modules([policy_s1])
    proj_targ = collect_projected_modules([dpsr_targ, outcome_targ, policy_ema])

    enc_p_t = tuple(dpsr_enc.parameters())
    enc_tp_t = tuple(dpsr_targ.parameters())
    out_p_t = tuple(outcome_net.parameters())
    out_tp_t = tuple(outcome_targ.parameters())
    pol_p_t = tuple(policy_s1.parameters())
    pol_ep_t = tuple(policy_ema.parameters())

    cap_per_env = (budget_steps // N_envs) + 512
    buffer = GPUMultiHorizonBuffer(
        num_envs=N_envs,
        cap_per_env=cap_per_env,
        obs_dim=obs_dim,
        act_dim=act_dim,
        plan_horizon=cfg.plan_horizon,
        gamma=cfg.gamma,
        max_horizon=cfg.h_long,
        recent_window_per_env=cfg.recent_window_per_env,
        max_elites=cfg.max_elite_episodes,
        device=device,
    )

    s_adv_ema = torch.tensor(0.25, dtype=torch.float32, device=device)
    s_ret_ema = torch.tensor(1.00, dtype=torch.float32, device=device)
    r50_std_ema = torch.tensor(1.00, dtype=torch.float32, device=device)
    rpf_nov_ema = torch.tensor(0.10, dtype=torch.float32, device=device)
    sigma_ep_ema = torch.tensor(0.25, dtype=torch.float32, device=device)
    g_flat_gpu = torch.tensor(0.00, dtype=torch.float32, device=device)
    q35_gpu = torch.tensor(0.10, dtype=torch.float32, device=device)
    q65_gpu = torch.tensor(0.60, dtype=torch.float32, device=device)
    diag_buf = torch.zeros((13,), dtype=torch.float32, device=device)

    min_log_alpha = math.log(cfg.min_alpha)
    max_log_alpha = math.log(cfg.max_alpha)
    idx_q35 = max(0, int(0.35 * (K_fast * B - 1)))
    idx_q65 = min(K_fast * B - 1, int(0.65 * (K_fast * B - 1)))
    idx_b15 = max(0, int(0.15 * (B - 1)))
    idx_b85 = min(B - 1, int(0.85 * (B - 1)))
    seq_w_gpu = torch.tensor([1.0, 0.55, 0.30], dtype=torch.float32, device=device).view(1, 3, 1)

    rollout_stepper = CUDAGraphRolloutStepper(
        dpsr_enc=dpsr_enc,
        planner=planner,
        batch_size=N_envs,
        mode=variant,
        device=device,
        use_graph=use_graph,
    )

    def _learner_chunk_step() -> None:
        wm_b = buffer.sample_wm_sequence_batch(
            B, W, cfg.wm_horizon, cfg.recent_batch_frac, cfg.elite_batch_frac
        )
        seq_no = norm_obs_t(wm_b["seq_obs"])
        seq_nd = norm_delta_t(wm_b["seq_obs"][:, 1:] - wm_b["seq_obs"][:, :-1])
        seq_a = wm_b["seq_act"]
        valid_wm = wm_b["valid_wm"]
        fut_rew = wm_b["fut_rew"]
        fut_term = wm_b["fut_term"]

        world_out_opt.zero_grad(set_to_none=False)

        _, z_online_seq = dpsr_enc.forward_sequence(seq_no, seq_nd, seq_a, cfg.wm_horizon)
        with torch.no_grad():
            h_targ_seq, z_targ_seq = dpsr_targ.forward_sequence(seq_no, seq_nd, seq_a, cfg.wm_horizon)

        z0 = z_online_seq[:, 0]
        a_true0 = seq_a[:, 7]
        behav_loss = F.mse_loss(dynamics.predict_behav_action(z0.detach()), a_true0)

        pred_do1 = kin_jac_head.predict_delta(
            seq_no[:, 7], seq_nd[:, 6], seq_a[:, 7], seq_a[:, 6], seq_a[:, 5]
        )
        kin_jac_loss = F.smooth_l1_loss(pred_do1, seq_nd[:, 7])

        inv_pred_real = dynamics.predict_inverse_action(z0.detach(), z_targ_seq[:, 1].detach())
        inv_real_loss = F.mse_loss(inv_pred_real, a_true0)

        xi_cf = (2.0 * torch.rand_like(a_true0) - 1.0) * cfg.cf_perturb_max
        a_cf = torch.clamp(a_true0 + xi_cf, -1.0, 1.0)
        z0_ens = z0.unsqueeze(0).expand(M, B, -1)
        acf_ens = a_cf.unsqueeze(0).expand(M, B, -1)
        z1_cf_ens, _, _, _ = dynamics.step(z0_ens, acf_ens)

        for p_inv in list(dynamics.inv_trunk.parameters()) + list(dynamics.inv_head.parameters()):
            p_inv.requires_grad_(False)
        z0_rep_m = z0.detach().unsqueeze(0).expand(M, B, -1).reshape(M * B, -1)
        inv_cf_pred = dynamics.predict_inverse_action(z0_rep_m, z1_cf_ens.reshape(M * B, -1))
        cf_cycle_loss = F.mse_loss(inv_cf_pred, acf_ens.reshape(M * B, -1))
        for p_inv in list(dynamics.inv_trunk.parameters()) + list(dynamics.inv_head.parameters()):
            p_inv.requires_grad_(True)

        z_cur = z0_ens
        wm_rew_loss = torch.zeros((), dtype=torch.float32, device=device)
        wm_cont_loss = torch.zeros((), dtype=torch.float32, device=device)
        wm_nce_loss = torch.zeros((), dtype=torch.float32, device=device)
        wm_out_kl = torch.zeros((), dtype=torch.float32, device=device)
        labels_nce = torch.arange(B, dtype=torch.long, device=device)

        for h in range(cfg.wm_horizon):
            ah_ens = seq_a[:, 7 + h].unsqueeze(0).expand(M, B, -1)
            vm_h = valid_wm[:, h]
            vm_ens = vm_h.unsqueeze(0).expand(M, B)
            z_nxt, r_log, c_log, f_dr_n = dynamics.step(z_cur, ah_ens)

            r_tgt_p = rew_dist.encode(fut_rew[:, h]).unsqueeze(0).expand(M, B, -1)
            wm_rew_loss = wm_rew_loss + (0.85 ** h) * rew_dist.loss_from_probs(r_log, r_tgt_p, weights=vm_ens)

            c_tgt = (1.0 - fut_term[:, h]).unsqueeze(0).expand(M, B)
            bce_h = F.binary_cross_entropy_with_logits(c_log, c_tgt, reduction="none")
            wm_cont_loss = wm_cont_loss + (0.85 ** h) * torch.mean(bce_h * vm_ens)

            z_t_next = z_targ_seq[:, h + 1]
            hz_t_next = torch.cat([h_targ_seq[:, h + 1], z_t_next], dim=-1)
            with torch.no_grad():
                v_tgt_probs = F.softmax(
                    outcome_targ.forward_v_logits(hz_t_next.unsqueeze(0).expand(M, B, -1)), dim=-1
                )
            v_lat_logp = F.log_softmax(dynamics.forward_v_lat_logits(z_nxt), dim=-1)
            wm_out_kl = wm_out_kl + (0.85 ** h) * torch.mean(
                -torch.sum(v_tgt_probs * v_lat_logp, dim=-1) * vm_ens
            )

            nce_h = torch.zeros((), dtype=torch.float32, device=device)
            for m_i in range(M):
                ce_s = F.cross_entropy(
                    torch.matmul(z_nxt[m_i], z_t_next.t()) / cfg.nce_temp, labels_nce, reduction="none"
                )
                ce_p = F.cross_entropy(
                    torch.matmul(f_dr_n[m_i], z_t_next.t()) / cfg.nce_temp, labels_nce, reduction="none"
                )
                nce_h = nce_h + torch.mean((ce_s + 0.35 * ce_p) * vm_h) / float(M)
            wm_nce_loss = wm_nce_loss + (0.85 ** h) * nce_h
            z_cur = z_nxt

        total_wm_loss = (
            wm_rew_loss
            + wm_cont_loss
            + cfg.outcome_kl_weight * wm_out_kl
            + cfg.nce_weight * wm_nce_loss
            + behav_loss
            + inv_real_loss
            + cfg.inv_cf_weight * cf_cycle_loss
            + 0.50 * kin_jac_loss
        )

        pool = buffer.sample_multi_horizon_pool(
            B, K_fast, W, cfg.h_short, cfg.h_med, cfg.h_long, cfg.recent_batch_frac, cfg.elite_batch_frac
        )
        KB = K_fast * B
        no_win = norm_obs_t(pool["obs_win"])
        nd_win = norm_delta_t(pool["obs_win"][:, 1:] - pool["obs_win"][:, :-1])
        h_all_raw, z_all_raw = dpsr_enc.forward_h_and_z(no_win, nd_win, pool["act_win"])
        hz_for_out = torch.cat([scale_grad(h_all_raw, 0.50), scale_grad(z_all_raw, 0.50)], dim=-1)

        with torch.no_grad():
            bo_cat = torch.cat([pool["bo1"], pool["bo5"], pool["bo20"], pool["bo50"]], dim=0)
            ba_cat = torch.cat([pool["ba1"], pool["ba5"], pool["ba20"], pool["ba50"]], dim=0)
            hb_cat, zb_cat = dpsr_targ.forward_h_and_z(
                norm_obs_t(bo_cat), norm_delta_t(bo_cat[:, 1:] - bo_cat[:, :-1]), ba_cat
            )
            hz_boot = torch.cat([hb_cat, zb_cat], dim=-1)

            eps_boot = torch.randn((4 * KB, cfg.plan_horizon, act_dim), device=device)
            ab_stoch, _, lp_boot, _ = policy_ema.sample_chunk_and_logprob0(hz_boot, eps_boot)
            ql_b, _ = outcome_targ.forward_qa_logits(
                hz_boot.unsqueeze(0).expand(M, 4 * KB, -1),
                ab_stoch[:, 0, :].unsqueeze(0).expand(M, 4 * KB, -1),
            )
            q_boot_ens = qv_dist.decode(ql_b)
            q_boot_cons = 0.75 * q_boot_ens.min(dim=0).values + 0.25 * q_boot_ens.mean(dim=0)
            q1_b, q5_b, q20_b, q50_b = torch.chunk(q_boot_cons, 4, dim=0)
            lp1_b, lp5_b, lp20_b, lp50_b = torch.chunk(lp_boot, 4, dim=0)

            r50_std_b = pool["r50"].std()
            r50_std_ema.mul_(0.985).add_(0.015 * r50_std_b)
            g_flat_cur = torch.clamp(1.0 - r50_std_ema / cfg.flat_r50_std_thresh, 0.0, 1.0)
            g_flat_gpu.copy_(g_flat_cur)

            if has_epistemic_curiosity:
                zb_1 = zb_cat[:KB]
                rpf_nov_raw = outcome_targ.rpf_var(
                    zb_1.unsqueeze(0).expand(M, KB, -1),
                    pool["act_cur"].unsqueeze(0).expand(M, KB, -1),
                )
                rpf_nov_ema.mul_(0.985).add_(0.015 * torch.clamp(rpf_nov_raw.mean(), min=1e-4))
                r_int = (g_flat_cur * cfg.flat_novelty_scale) * torch.clamp(
                    rpf_nov_raw / (rpf_nov_ema + 1e-4), 0.0, 2.5
                )
            else:
                r_int = torch.zeros_like(pool["r1"])

            alpha_val = log_alpha.exp().detach()
            alpha_emp = torch.maximum(alpha_val, g_flat_cur * 0.005) if has_epistemic_curiosity else alpha_val
            emp_scale = torch.clamp(s_ret_ema, min=0.25) * alpha_emp
            emp_1 = torch.clamp(-emp_scale * lp1_b, -1.2, 1.2)
            emp_5 = torch.clamp(-emp_scale * lp5_b, -1.2, 1.2)
            emp_20 = torch.clamp(-emp_scale * lp20_b, -1.2, 1.2)
            emp_50 = torch.clamp(-emp_scale * lp50_b, -1.2, 1.2)

            y_1 = (pool["r1"] + r_int) + pool["d1"] * (q1_b + emp_1)
            y_5 = (pool["r5"] + 2.5 * r_int) + pool["d5"] * (q5_b + emp_5)
            y_20 = (pool["r20"] + 5.0 * r_int) + pool["d20"] * (q20_b + emp_20)
            y_50 = (pool["r50"] + 8.0 * r_int) + pool["d50"] * (q50_b + emp_50)

            up_20 = (y_20 >= y_1 - 0.15 * s_adv_ema).float()
            up_50 = (y_50 >= y_1 - 0.15 * s_adv_ema).float()
            rec_f = pool["is_recent"]
            w20_eff = cfg.w_20step * (
                up_20 + (1.0 - up_20) * (cfg.pess_long_floor + (1.0 - cfg.pess_long_floor) * rec_f)
            )
            w50_eff = cfg.w_50step * (
                up_50 + (1.0 - up_50) * (cfg.pess_long_floor + (1.0 - cfg.pess_long_floor) * rec_f)
            )
            w_sum = cfg.w_1step + cfg.w_5step + w20_eff + w50_eff

            tgt_probs_mh = (
                cfg.w_1step * qv_dist.encode(y_1)
                + cfg.w_5step * qv_dist.encode(y_5)
                + w20_eff.unsqueeze(-1) * qv_dist.encode(y_20)
                + w50_eff.unsqueeze(-1) * qv_dist.encode(y_50)
            ) / w_sum.unsqueeze(-1)
            y_scalar_mh = (
                cfg.w_1step * y_1 + cfg.w_5step * y_5 + w20_eff * y_20 + w50_eff * y_50
            ) / w_sum
            boot_w = 0.55 + 0.90 * torch.rand((M, KB), dtype=torch.float32, device=device)

        hz_kb_ens = hz_for_out.unsqueeze(0).expand(M, KB, -1)
        z_kb_ens = z_all_raw.detach().unsqueeze(0).expand(M, KB, -1)
        a_kb_ens = pool["act_cur"].unsqueeze(0).expand(M, KB, -1)
        v_logits_all = outcome_net.forward_v_logits(hz_kb_ens)
        q_logits_all, a_logits_all = outcome_net.forward_qa_logits(hz_kb_ens, a_kb_ens)
        v_lat_logits_all = dynamics.forward_v_lat_logits(scale_grad(z_all_raw, 0.25).unsqueeze(0).expand(M, KB, -1))

        tgt_probs_ens = tgt_probs_mh.unsqueeze(0).expand(M, KB, -1)
        q_loss = qv_dist.loss_from_probs(q_logits_all, tgt_probs_ens, weights=boot_w)

        with torch.no_grad():
            hz_det = torch.cat([h_all_raw.detach(), z_all_raw.detach()], dim=-1)
            a_pi_ref = policy_ema.first_deterministic(hz_det)
            ql_pi, _ = outcome_net.forward_qa_logits(
                hz_det.unsqueeze(0).expand(M, KB, -1),
                a_pi_ref.unsqueeze(0).expand(M, KB, -1),
            )
            v_pi_val = qv_dist.decode(ql_pi).mean(dim=0)
            v_tgt_probs = 0.50 * qv_dist.encode(v_pi_val).unsqueeze(0).expand(M, KB, -1) + 0.50 * tgt_probs_ens

            # Update Q35 / Q65 running quantiles directly inside CUDAGraph!
            v_sorted, _ = torch.sort(v_pi_val)
            q35_e = v_sorted[idx_q35]
            q65_e = torch.maximum(v_sorted[idx_q65], q35_e + 0.15)
            q35_gpu.mul_(0.95).add_(0.05 * q35_e)
            q65_gpu.mul_(0.95).add_(0.05 * q65_e)

            raw_adv = y_scalar_mh - v_pi_val
            adv_rms = torch.sqrt(raw_adv.pow(2).mean() + 1e-8)
            s_adv_ema.mul_(0.985).add_(0.015 * torch.clamp(adv_rms, min=cfg.min_adv_scale))
            s_adv_cur = torch.clamp(s_adv_ema, min=cfg.min_adv_scale)
            adv_tgt_probs = adv_dist.encode(torch.clamp(raw_adv / s_adv_cur, -11.0, 11.0)).unsqueeze(0).expand(
                M, KB, -1
            )

        v_loss = qv_dist.loss_from_probs(v_logits_all, v_tgt_probs, weights=boot_w)
        v_lat_loss = qv_dist.loss_from_probs(v_lat_logits_all, v_tgt_probs, weights=boot_w)
        adv_loss = adv_dist.loss_from_probs(a_logits_all, adv_tgt_probs, weights=boot_w)
        rpf_res = outcome_net.rpf_residual(z_kb_ens, a_kb_ens)
        rpf_loss = torch.mean(rpf_res.pow(2) * boot_w.unsqueeze(-1))

        total_world_outcome_loss = (
            total_wm_loss + q_loss + v_loss + 0.50 * v_lat_loss + 0.75 * adv_loss + 0.50 * rpf_loss
        )
        total_world_outcome_loss.backward()
        out_gn = _grad_norm_tensor(enc_params + dyn_params + out_params)
        nn.utils.clip_grad_norm_(enc_params + dyn_params + out_params, 10.0)
        world_out_opt.step()
        project_simbav2_all(proj_world)

        with torch.no_grad():
            torch._foreach_lerp_(enc_tp_t, enc_p_t, cfg.tau_enc)
            torch._foreach_lerp_(out_tp_t, out_p_t, cfg.tau_outcome)
            project_simbav2_all(proj_targ)

        for p in dyn_params + out_params:
            p.requires_grad_(False)

        hz_slices = hz_det.view(K_fast, B, -1)
        z_slices = z_all_raw.detach().view(K_fast, B, -1)
        pchunk_slices = pool["plan_chunk"].view(K_fast, B, cfg.plan_horizon, act_dim)
        padv_slices = pool["plan_adv"].view(K_fast, B)

        act_gn = torch.zeros((), dtype=torch.float32, device=device)
        last_lp = torch.zeros((), dtype=torch.float32, device=device)

        for sl in range(K_fast):
            policy_opt.zero_grad(set_to_none=False)
            hz_sl = hz_slices[sl]
            z_sl = z_slices[sl]
            eps_sl = torch.randn((B, cfg.plan_horizon, act_dim), device=device)
            a_st, a_dt, lp0, _ = policy_s1.sample_chunk_and_logprob0(hz_sl, eps_sl)

            hz_sl_ens = hz_sl.unsqueeze(0).expand(M, B, -1)
            with torch.no_grad():
                a_ref0 = policy_ema.first_deterministic(hz_sl)
                aref_vals, w_nyq_sl = outcome_net.precompute_ref_vernier(
                    hz_sl_ens, a_ref0.unsqueeze(0).expand(M, B, -1), qv_dist, adv_dist, s_adv_ema.detach()
                )
            u_st_ens = outcome_net.nyquist_vernier_from_ref(
                hz_sl_ens, a_st[:, 0].unsqueeze(0).expand(M, B, -1), aref_vals, w_nyq_sl,
                qv_dist, adv_dist, s_adv_ema.detach(),
            )
            u_dt_ens = outcome_net.nyquist_vernier_from_ref(
                hz_sl_ens, a_dt[:, 0].unsqueeze(0).expand(M, B, -1), aref_vals, w_nyq_sl,
                qv_dist, adv_dist, s_adv_ema.detach(),
            )
            u_st_cons = 0.75 * u_st_ens.min(dim=0).values + 0.25 * u_st_ens.mean(dim=0)
            u_dt_cons = 0.75 * u_dt_ens.min(dim=0).values + 0.25 * u_dt_ens.mean(dim=0)
            u_direct = (1.0 - cfg.det_centerline_weight) * u_st_cons + cfg.det_centerline_weight * u_dt_cons

            if sl < 4:
                z_roll = z_sl.unsqueeze(0).expand(M, B, -1)
                c_rew = torch.zeros((M, B), dtype=torch.float32, device=device)
                c_disc = torch.ones((M, B), dtype=torch.float32, device=device)
                a_seq_blend = (1.0 - cfg.det_centerline_weight) * a_st + cfg.det_centerline_weight * a_dt
                for h_i in range(cfg.plan_horizon):
                    ah_e = a_seq_blend[:, h_i].unsqueeze(0).expand(M, B, -1)
                    z_roll, rl_h, cl_h, _ = dynamics.step(z_roll, ah_e)
                    c_rew = c_rew + c_disc * rew_dist.decode(rl_h)
                    c_disc = c_disc * (cfg.gamma * torch.sigmoid(cl_h))
                v_end = dynamics.decode_v_lat(z_roll, qv_dist)
                g_roll_ens = c_rew + c_disc * v_end
                g_roll = 0.75 * g_roll_ens.min(dim=0).values + 0.25 * g_roll_ens.mean(dim=0)
                u_obj = cfg.direct_actor_blend * u_direct + (1.0 - cfg.direct_actor_blend) * g_roll
            else:
                u_obj = u_direct

            with torch.no_grad():
                u_det = u_obj.detach()
                s_ud, _ = torch.sort(u_det)
                span_b = torch.clamp(
                    torch.maximum(s_ud[idx_b85] - s_ud[idx_b15], 2.0 * u_det.std()),
                    min=0.05,
                )
                s_ret_ema.mul_(0.99).add_(0.01 * span_b)
                s_eff = torch.clamp(torch.maximum(s_ret_ema, span_b), min=0.05)

            improve_gate = (padv_slices[sl] > 1e-5).float()
            distill_err = ((a_dt - pchunk_slices[sl]).pow(2) * seq_w_gpu).mean(dim=(-2, -1))
            distill_loss = cfg.distill_weight * torch.mean(improve_gate * distill_err)

            alpha_d = log_alpha.exp().detach()
            pol_loss = torch.mean(alpha_d * lp0 - (u_obj / s_eff)) + distill_loss
            pol_loss.backward()
            if sl == K_fast - 1:
                act_gn = _grad_norm_tensor(pol_params)
                last_lp = lp0.detach().mean()
            nn.utils.clip_grad_norm_(pol_params, 10.0)
            policy_opt.step()
            project_simbav2_all(proj_pol)

            alpha_opt.zero_grad(set_to_none=False)
            a_loss = -(log_alpha * (lp0.detach() + target_entropy)).mean()
            a_loss.backward()
            alpha_opt.step()
            with torch.no_grad():
                log_alpha.clamp_(min_log_alpha, max_log_alpha)
                torch._foreach_lerp_(pol_ep_t, pol_p_t, cfg.tau_policy_ema)
                project_simbav2_all(proj_targ)

        for p in dyn_params + out_params:
            p.requires_grad_(True)

        with torch.no_grad():
            diag_buf[0] = q_loss.detach()
            diag_buf[1] = wm_rew_loss.detach() + wm_nce_loss.detach()
            diag_buf[2] = cf_cycle_loss.detach()
            diag_buf[3] = rpf_loss.detach()
            diag_buf[4] = out_gn.detach()
            diag_buf[5] = act_gn.detach()
            diag_buf[6] = log_alpha.exp().detach().squeeze()
            diag_buf[7] = s_adv_ema.detach()
            diag_buf[8] = y_scalar_mh.mean()
            diag_buf[9] = qv_dist.decode(q_logits_all).mean()
            diag_buf[10] = last_lp

    learner_graph: Optional[torch.cuda.CUDAGraph] = None

    obs_cur = np.stack(
        [e.reset(seed=seed * 10_000 + 1 + i * 997)[0] for i, e in enumerate(envs)], axis=0
    ).astype(np.float32)
    obs_rms.update(obs_cur)
    sync_rms_to_gpu()

    obs_hist = np.repeat(obs_cur[:, None, :], W, axis=1).astype(np.float32)
    act_hist = np.zeros((N_envs, W - 1, act_dim), dtype=np.float32)
    ar_noise = np.zeros((N_envs, act_dim), dtype=np.float32)
    cached_plan_chunk = torch.zeros((N_envs, cfg.plan_horizon, act_dim), dtype=torch.float32, device=device)
    cached_delta0 = torch.zeros((N_envs, act_dim), dtype=torch.float32, device=device)
    cached_plan_adv = torch.zeros((N_envs,), dtype=torch.float32, device=device)
    cached_std0 = torch.full((N_envs, act_dim), 0.35, dtype=torch.float32, device=device)
    env_valid_chunk = torch.zeros((N_envs,), dtype=torch.float32, device=device)

    rng = np.random.default_rng(seed * 7919 + 31)
    ar_rhos_np = np.linspace(cfg.ar1_rho_min, cfg.ar1_rho_max, N_envs, dtype=np.float32)[:, None]
    ar_scales_np = np.sqrt(np.maximum(1.0 - ar_rhos_np ** 2, 1e-4)).astype(np.float32)
    env_min_stds = np.full((N_envs, act_dim), cfg.min_expl_std, dtype=np.float32)
    if N_envs >= 2:
        env_min_stds[-1, :] = max(cfg.min_expl_std, cfg.wide_expl_euclid / math.sqrt(float(max(act_dim, 1))))
    env_min_stds_gpu = torch.as_tensor(env_min_stds, dtype=torch.float32, device=device)

    checkpoints: List[Dict[str, Any]] = []
    paired_toggle_records: List[Dict[str, Any]] = []
    lam_ep_history: List[float] = []
    plan_adv_history: List[float] = []
    sys2_acc_history: List[float] = []

    t_start = time.perf_counter()
    next_eval_step = 0
    steps_done = 0

    def _run_checkpoint_eval(step_now: int, nominal_step: int) -> None:
        t_ev0 = time.perf_counter()
        dpsr_c, planner_c = _build_cpu_eval_snapshot(
            dpsr_targ, dynamics, outcome_net, policy_ema, rew_dist, qv_dist, adv_dist, cfg
        )
        s_val = float(s_adv_ema.item())
        q35_v = float(q35_gpu.item())
        q65_v = float(q65_gpu.item())
        sig_v = float(sigma_ep_ema.item())
        gf_v = float(g_flat_gpu.item())

        eval_actor = ECCZeroContentionCPUEvalActor(
            dpsr_cpu=dpsr_c,
            planner_cpu=planner_c,
            obs_rms=obs_rms,
            delta_rms=delta_rms,
            s_adv_val=s_val,
            q35_val=q35_v,
            q65_val=q65_v,
            obs_clip=cfg.obs_clip,
            delta_clip=cfg.delta_clip,
            mode=variant,
            replan_every=cfg.eval_replan_every,
            sigma_ep_val=sig_v,
            g_flat_val=gf_v,
        )
        metrics = evaluate_policy(task_id, eval_actor, num_episodes=cfg.eval_episodes)
        ev_sec = float(time.perf_counter() - t_ev0)
        wall_now = float(time.perf_counter() - t_start)
        sps = float(step_now / max(wall_now, 1e-3))
        acc_eval = float(eval_actor.accept_steps / max(eval_actor.plan_calls, 1))

        ckpt_entry: Dict[str, Any] = {
            "step": int(nominal_step),
            "actual_env_steps": int(step_now),
            "wall_time_sec": round(wall_now, 2),
            "eval_sec": round(ev_sec, 2),
            "steps_per_sec": round(sps, 1),
            "sys2_eval_accept_rate": round(acc_eval, 4),
            **metrics,
        }
        if lam_ep_history:
            ckpt_entry["mean_lambda_ep"] = round(float(np.mean(lam_ep_history[-500:])), 4)
        if plan_adv_history:
            ckpt_entry["mean_plan_adv"] = round(float(np.mean(plan_adv_history[-500:])), 4)
        checkpoints.append(ckpt_entry)

        if run_paired_toggle and variant == "ecc_adaptive_epistemic" and (nominal_step % 50_000 == 0):
            s1_actor = ECCZeroContentionCPUEvalActor(
                dpsr_cpu=dpsr_c,
                planner_cpu=planner_c,
                obs_rms=obs_rms,
                delta_rms=delta_rms,
                s_adv_val=s_val,
                q35_val=q35_v,
                q65_val=q65_v,
                obs_clip=cfg.obs_clip,
                delta_clip=cfg.delta_clip,
                mode="s1_reflex_only",
                replan_every=cfg.eval_replan_every,
                sigma_ep_val=sig_v,
                g_flat_val=gf_v,
            )
            mppi_actor = ECCZeroContentionCPUEvalActor(
                dpsr_cpu=dpsr_c,
                planner_cpu=planner_c,
                obs_rms=obs_rms,
                delta_rms=delta_rms,
                s_adv_val=s_val,
                q35_val=q35_v,
                q65_val=q65_v,
                obs_clip=cfg.obs_clip,
                delta_clip=cfg.delta_clip,
                mode="s2_mppi_zeroth",
                replan_every=cfg.eval_replan_every,
                sigma_ep_val=sig_v,
                g_flat_val=gf_v,
            )
            m_s1 = evaluate_policy(task_id, s1_actor, num_episodes=cfg.eval_episodes)
            m_mppi = evaluate_policy(task_id, mppi_actor, num_episodes=cfg.eval_episodes)
            toggle_rec = {
                "step": int(nominal_step),
                "actual_env_steps": int(step_now),
                "s2_adaptive_iqm": metrics["iqm_return"],
                "s2_adaptive_mean": metrics["mean_return"],
                "s1_reflex_iqm": m_s1["iqm_return"],
                "s1_reflex_mean": m_s1["mean_return"],
                "s2_mppi_iqm": m_mppi["iqm_return"],
                "s2_mppi_mean": m_mppi["mean_return"],
                "delta_iqm_s2_minus_s1": float(metrics["iqm_return"] - m_s1["iqm_return"]),
                "delta_mean_s2_minus_s1": float(metrics["mean_return"] - m_s1["mean_return"]),
                "delta_iqm_s2_minus_mppi": float(metrics["iqm_return"] - m_mppi["iqm_return"]),
                "sys2_eval_accept_rate": round(acc_eval, 4),
            }
            if "success_rate" in metrics:
                toggle_rec["s2_adaptive_success_rate"] = metrics["success_rate"]
                toggle_rec["s1_reflex_success_rate"] = m_s1.get("success_rate", 0.0)
                toggle_rec["s2_mppi_success_rate"] = m_mppi.get("success_rate", 0.0)
            paired_toggle_records.append(toggle_rec)
            if verbose:
                print(
                    f"  [Toggle @ {nominal_step:6d} | {task_id} s={seed}] "
                    f"S2_ECC={metrics['iqm_return']:.1f} vs S1_Reflex={m_s1['iqm_return']:.1f} "
                    f"(Delta={toggle_rec['delta_iqm_s2_minus_s1']:+.1f}, acc={acc_eval:.2f}) "
                    f"vs MPPI={m_mppi['iqm_return']:.1f}",
                    flush=True,
                )

        if verbose:
            d_np = diag_buf.detach().cpu().numpy()
            print(
                f"[{variant} | {task_id} | s={seed} | {nominal_step:6d}/{budget_steps}] "
                f"IQM={metrics['iqm_return']:.1f} Mean={metrics['mean_return']:.1f} "
                f"sps={sps:.0f} ev={ev_sec:.1f}s Q_loss={d_np[0]:.3f} Y_mh={d_np[8]:.1f}/Q={d_np[9]:.1f} "
                f"gn=({d_np[4]:.2f},{d_np[5]:.2f}) alpha={d_np[6]:.4f} S_A={d_np[7]:.3f}",
                flush=True,
            )

    _run_checkpoint_eval(0, 0)
    next_eval_step += eval_interval

    nobs_buf = np.empty_like(obs_cur)
    rew_buf = np.empty((N_envs,), dtype=np.float32)
    term_buf = np.empty((N_envs,), dtype=np.float32)
    done_buf = np.empty((N_envs,), dtype=bool)
    zero_chunk_g = torch.zeros((N_envs, cfg.plan_horizon, act_dim), dtype=torch.float32, device=device)
    zero_adv_g = torch.zeros((N_envs,), dtype=torch.float32, device=device)

    while steps_done < budget_steps:
        for sub_step in range(cfg.collect_steps_per_env):
            ar_noise = ar_rhos_np * ar_noise + ar_scales_np * rng.standard_normal(
                (N_envs, act_dim)
            ).astype(np.float32)
            if steps_done < cfg.warmup_steps:
                acts_exec = np.tanh(1.15 * ar_noise).astype(np.float32)
                p_chunk_g = zero_chunk_g
                p_adv_g = zero_adv_g
            else:
                obs_t = torch.as_tensor(obs_hist, dtype=torch.float32, device=device)
                act_t = torch.as_tensor(act_hist, dtype=torch.float32, device=device)
                with torch.no_grad():
                    no_8 = norm_obs_t(obs_t)
                    nd_7 = norm_delta_t(obs_t[:, 1:] - obs_t[:, :-1])

                if sub_step == 0:
                    h_env, z_env, p_chunk_out, p_adv_out, lam_g, acc_g, sig_g = rollout_stepper.run(
                        no8=no_8,
                        nd7=nd_7,
                        act7=act_t,
                        s_adv=s_adv_ema,
                        q35=q35_gpu,
                        q65=q65_gpu,
                        sig_ema=sigma_ep_ema,
                        g_flat=g_flat_gpu,
                    )
                    with torch.no_grad():
                        cached_plan_chunk.copy_(p_chunk_out)
                        cached_plan_adv.copy_(p_adv_out)
                        env_valid_chunk.fill_(1.0)
                        if variant in ("s2_fixed_optimism", "ecc_adaptive_epistemic"):
                            sigma_ep_ema.mul_(0.985).add_(0.015 * torch.clamp(sig_g.mean(), min=1e-4))
                        lam_ep_history.append(float(lam_g.mean().item()))
                        plan_adv_history.append(float(p_adv_out.mean().item()))
                        sys2_acc_history.append(float(acc_g.mean().item()))
                        u_s1_env, log_std_env = policy_s1(torch.cat([h_env, z_env], dim=-1))
                        a_s1_0_env = torch.tanh(u_s1_env[:, 0, :])
                        cached_delta0.copy_(p_chunk_out[:, 0, :] - a_s1_0_env)
                        cached_std0.copy_(torch.maximum(log_std_env[:, 0, :].exp(), env_min_stds_gpu))
                        a_nom = p_chunk_out[:, 0, :]
                else:
                    with torch.no_grad():
                        # Closed-loop feedback on o_{t+k} + decayed System-2 counterfactual residual!
                        h_fast, z_fast = dpsr_enc.forward_h_and_z(no_8, nd_7, act_t)
                        u_fast, lstd_fast = policy_s1(torch.cat([h_fast, z_fast], dim=-1))
                        a_s1_fast0 = torch.tanh(u_fast[:, 0, :])
                        decay_k = 0.75 ** sub_step
                        res_delta = torch.where(
                            (env_valid_chunk > 0.5).unsqueeze(-1),
                            decay_k * cached_delta0,
                            torch.zeros_like(cached_delta0),
                        )
                        a_nom = torch.clamp(a_s1_fast0 + res_delta, -0.995, 0.995)
                        cached_std0.copy_(torch.maximum(lstd_fast[:, 0, :].exp(), env_min_stds_gpu))

                p_chunk_g = cached_plan_chunk
                p_adv_g = cached_plan_adv
                with torch.no_grad():
                    ar_t = torch.as_tensor(ar_noise, dtype=torch.float32, device=device)
                    acts_exec = torch.tanh(safe_atanh(a_nom) + cached_std0 * ar_t).cpu().numpy().astype(
                        np.float32
                    )

            for i, env in enumerate(envs):
                no_i, r_i, tm_i, tr_i, _ = env.step(acts_exec[i])
                nobs_buf[i] = no_i
                rew_buf[i] = float(r_i)
                term_buf[i] = 1.0 if tm_i else 0.0
                done_buf[i] = bool(tm_i or tr_i)

            obs_rms.update(nobs_buf)
            delta_rms.update(nobs_buf - obs_cur)
            buffer.add_step_batch(
                obs=obs_cur,
                act=acts_exec,
                plan_chunk_gpu=p_chunk_g.detach(),
                plan_adv_gpu=p_adv_g.detach(),
                rew=rew_buf,
                next_obs=nobs_buf,
                term=term_buf,
                done=done_buf,
            )

            obs_hist[:, :-1] = obs_hist[:, 1:]
            obs_hist[:, -1] = nobs_buf
            act_hist[:, :-1] = act_hist[:, 1:]
            act_hist[:, -1] = acts_exec
            obs_cur = nobs_buf.copy()

            for i, df in enumerate(done_buf):
                if df:
                    ro, _ = envs[i].reset()
                    obs_cur[i] = ro
                    obs_hist[i, :] = ro[None, :]
                    act_hist[i].fill(0.0)
                    ar_noise[i].fill(0.0)
                    env_valid_chunk[i] = 0.0
                    cached_plan_adv[i] = 0.0
                    obs_rms.update(ro[None, :])

            steps_done += N_envs

        if steps_done >= cfg.warmup_steps:
            sync_rms_to_gpu()
            if use_graph:
                if learner_graph is None:
                    all_train_p = enc_params + dyn_params + out_params + pol_params + [log_alpha]
                    for p in all_train_p:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                    _learner_chunk_step()
                    s_cap = torch.cuda.Stream()
                    s_cap.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s_cap):
                        _learner_chunk_step()
                        _learner_chunk_step()
                    torch.cuda.current_stream().wait_stream(s_cap)
                    learner_graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(learner_graph):
                        _learner_chunk_step()
                else:
                    learner_graph.replay()
            else:
                _learner_chunk_step()

            if torch.isnan(diag_buf).any():
                raise RuntimeError(f"NaN detected in learner diagnostics on {task_id} ({variant})!")

        while next_eval_step <= budget_steps and steps_done >= next_eval_step:
            _run_checkpoint_eval(steps_done, next_eval_step)
            next_eval_step += eval_interval
        if steps_done >= budget_steps and (not checkpoints or checkpoints[-1]["step"] < budget_steps):
            _run_checkpoint_eval(steps_done, budget_steps)

    for e in envs:
        e.close()

    extra_metrics: Dict[str, Any] = {
        "mean_lambda_ep": float(np.mean(lam_ep_history)) if lam_ep_history else 0.0,
        "mean_plan_adv": float(np.mean(plan_adv_history)) if plan_adv_history else 0.0,
        "mean_sys2_accept_rate": float(np.mean(sys2_acc_history)) if sys2_acc_history else 0.0,
        "final_s_adv": float(s_adv_ema.item()),
        "final_q35": float(q35_gpu.item()),
        "final_q65": float(q65_gpu.item()),
        "paired_same_checkpoint_toggle": paired_toggle_records,
    }

    results_root.mkdir(parents=True, exist_ok=True)
    out_json = save_run_result(
        algo_name=variant,
        task_id=task_id,
        seed=seed,
        checkpoints=checkpoints,
        config={**asdict(cfg), "budget_steps_used": budget_steps},
        extra_metrics=extra_metrics,
        results_root=results_root,
    )

    if save_checkpoint:
        ckpt_dir = results_root / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{variant}_{task_id}_seed{seed}.pt"
        torch.save(
            {
                "cfg": asdict(cfg),
                "task_id": task_id,
                "seed": int(seed),
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "dpsr_enc": dpsr_enc.state_dict(),
                "dpsr_targ": dpsr_targ.state_dict(),
                "dynamics": dynamics.state_dict(),
                "kin_jac_head": kin_jac_head.state_dict(),
                "outcome_net": outcome_net.state_dict(),
                "policy_s1": policy_s1.state_dict(),
                "policy_ema": policy_ema.state_dict(),
                "obs_rms": {
                    "mean": obs_rms.mean,
                    "var": obs_rms.var,
                    "count": obs_rms.count,
                    "clip": obs_rms.clip,
                },
                "delta_rms": {
                    "sq_mean": delta_rms.sq_mean,
                    "count": delta_rms.count,
                    "clip": delta_rms.clip,
                },
                "s_adv": float(s_adv_ema.item()),
                "q35": float(q35_gpu.item()),
                "q65": float(q65_gpu.item()),
                "sigma_ep_ema": float(sigma_ep_ema.item()),
                "g_flat": float(g_flat_gpu.item()),
            },
            ckpt_path,
        )

    return {"json_path": str(out_json), "checkpoints": checkpoints, "extra_metrics": extra_metrics}


# ==============================================================================
# 9. Study B: Zero-Gradient (`requires_grad=False`) Mid-Life Catastrophic Damage
# ==============================================================================


CATASTROPHIC_FAULTS: List[Dict[str, Any]] = [
    {
        "fault_id": "fault1_crippled_primary_015x",
        "description": "Crippled primary actuator (0.15x torque on actuator 0)",
        "primary_scale": 0.15,
        "act_bias": 0.0,
        "fric_scale": 1.0,
        "mass_scale": 1.0,
    },
    {
        "fault_id": "fault2_actuator_jam_bias_p035",
        "description": "Constant actuator jam bias (+0.35 additive offset across actuators)",
        "primary_scale": 1.0,
        "act_bias": 0.35,
        "fric_scale": 1.0,
        "mass_scale": 1.0,
    },
    {
        "fault_id": "fault3_black_ice_015x_friction",
        "description": "Black-ice slippery contact surface (0.15x geom friction)",
        "primary_scale": 1.0,
        "act_bias": 0.0,
        "fric_scale": 0.15,
        "mass_scale": 1.0,
    },
    {
        "fault_id": "fault4_mass_overload_220x",
        "description": "Severe 2.2x dynamic body/link mass overload",
        "primary_scale": 1.0,
        "act_bias": 0.0,
        "fric_scale": 1.0,
        "mass_scale": 2.20,
    },
    {
        "fault_id": "fault5_inverted_joint_polarity_m05x",
        "description": "Inverted/swapped single-joint polarity (-0.5x on primary actuator 0)",
        "primary_scale": -0.50,
        "act_bias": 0.0,
        "fric_scale": 1.0,
        "mass_scale": 1.0,
    },
]


def _extract_mujoco_model_data(env: gym.Env) -> Tuple[Any, Any]:
    u = env.unwrapped
    if hasattr(u, "model") and hasattr(u, "data"):
        return u.model, u.data
    if hasattr(u, "_env") and hasattr(u._env.unwrapped, "model"):
        return u._env.unwrapped.model, u._env.unwrapped.data
    raise RuntimeError(f"Cannot locate MuJoCo model/data on env {env}")


class CatastrophicDamageWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, fault_spec: Dict[str, Any]):
        super().__init__(env)
        act_dim = int(self.action_space.shape[0])
        self._act_scale = np.ones((act_dim,), dtype=np.float32)
        self._act_scale[0] = float(fault_spec["primary_scale"])
        self._act_bias = np.full((act_dim,), float(fault_spec["act_bias"]), dtype=np.float32)
        self._fric_scale = float(fault_spec["fric_scale"])
        self._mass_scale = float(fault_spec["mass_scale"])

        model, _ = _extract_mujoco_model_data(env)
        if hasattr(self.env, "_base_mass"):
            self._base_mass = self.env._base_mass.copy()
            self._base_friction = self.env._base_friction.copy()
            self._is_latent_delay = True
        else:
            self._base_mass = model.body_mass.copy()
            self._base_friction = model.geom_friction.copy()
            self._is_latent_delay = False
        self._dyn_body_mask = (self._base_mass > 0.0) & (self._base_mass < 100.0)

    def _apply_fault_physics(self) -> None:
        model, data = _extract_mujoco_model_data(self.env)
        qpos_s = data.qpos.copy()
        qvel_s = data.qvel.copy()
        eq_data_s = model.eq_data.copy()
        mocap_pos_s = data.mocap_pos.copy() if model.nmocap > 0 else None
        mocap_quat_s = data.mocap_quat.copy() if model.nmocap > 0 else None
        model.body_mass[:] = self._base_mass
        model.body_mass[self._dyn_body_mask] = self._base_mass[self._dyn_body_mask] * self._mass_scale
        model.geom_friction[:, 0] = self._base_friction[:, 0] * self._fric_scale
        mujoco.mj_setConst(model, data)
        model.eq_data[:] = eq_data_s
        data.qpos[:] = qpos_s
        data.qvel[:] = qvel_s
        if mocap_pos_s is not None and mocap_quat_s is not None:
            data.mocap_pos[:] = mocap_pos_s
            data.mocap_quat[:] = mocap_quat_s
        mujoco.mj_forward(model, data)
        if self._is_latent_delay:
            self.env._gain = np.ones_like(self._act_scale)
            self.env._shift_step = 999_999_999

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._apply_fault_physics()
        return np.asarray(obs, dtype=np.float32), info

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        a_damaged = np.clip(a * self._act_scale + self._act_bias, -1.0, 1.0)
        return self.env.step(a_damaged)


def _snapshot_parameters(modules: List[nn.Module]) -> List[torch.Tensor]:
    snap: List[torch.Tensor] = []
    for m in modules:
        for p in m.parameters():
            assert not p.requires_grad, "Frozen verification failed: parameter has requires_grad=True!"
            snap.append(p.detach().clone())
    return snap


def _max_bitwise_param_delta(modules: List[nn.Module], snapshot: List[torch.Tensor]) -> float:
    idx = 0
    max_d = 0.0
    for m in modules:
        for p in m.parameters():
            assert not p.requires_grad, "Parameter became trainable during zero-grad test!"
            assert p.grad is None, "Parameter accumulated a .grad tensor during zero-grad test!"
            d = float(torch.max(torch.abs(p.detach() - snapshot[idx])).item())
            if d > max_d:
                max_d = d
            idx += 1
    assert idx == len(snapshot)
    return max_d


def train_or_load_frozen_ppo_proof(
    task_id: str,
    seed: int,
    ckpt_dir: Path,
    device: torch.device,
    budget_override: Optional[int] = None,
) -> Tuple[EvalActor, PPOActorCritic]:
    local_ckpt = ckpt_dir / f"ppo_gae_{task_id}_seed{seed}.pt"
    shared_cached = Path("/data/jiefeng/agent-exploration/rl/results/pace_pfn/exp3_baseline_ckpts") / (
        f"ppo_gae_{task_id}_seed{seed}.pt"
    )
    load_path = local_ckpt if local_ckpt.exists() else (
        shared_cached if (shared_cached.exists() and budget_override is None) else local_ckpt
    )

    spec = TASK_SPECS[task_id]
    budget = int(budget_override) if budget_override is not None else int(spec.budget_steps)
    cfg = PPOConfig()
    tmp_env = make_env(task_id, seed=0)
    obs_dim = int(tmp_env.observation_space.shape[0])
    act_dim = int(tmp_env.action_space.shape[0])
    tmp_env.close()

    if not load_path.exists():
        set_global_seed(seed)
        base_seed = int(seed) * 10_000 + 1
        venv = make_vec_env(task_id, num_envs=cfg.num_envs, base_seed=base_seed, async_envs=False)
        venv.autoreset_mode = gym.vector.AutoresetMode.SAME_STEP

        model = PPOActorCritic(
            in_dim=obs_dim,
            act_dim=act_dim,
            hidden_dims=cfg.hidden_dims,
            log_std_min=cfg.log_std_min,
            log_std_max=cfg.log_std_max,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=cfg.adam_eps)
        obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
        return_rms = RunningMeanStd(shape=(), clip=cfg.rew_clip)
        ret_running = np.zeros(cfg.num_envs, dtype=np.float64)

        obs, _ = venv.reset(seed=[base_seed + i * 997 for i in range(cfg.num_envs)])
        obs = np.asarray(obs, dtype=np.float32)
        obs_rms.update(obs)

        T, N = cfg.rollout_steps, cfg.num_envs
        b_feats = torch.zeros((T, N, obs_dim), dtype=torch.float32, device=device)
        b_u = torch.zeros((T, N, act_dim), dtype=torch.float32, device=device)
        b_lp = torch.zeros((T, N), dtype=torch.float32, device=device)
        b_rew = torch.zeros((T, N), dtype=torch.float32, device=device)
        b_done = torch.zeros((T, N), dtype=torch.float32, device=device)
        b_tboot = torch.zeros((T, N), dtype=torch.float32, device=device)
        b_val = torch.zeros((T, N), dtype=torch.float32, device=device)

        num_updates = max(1, math.ceil(budget / cfg.batch_size))
        for upd in range(num_updates):
            lr_now = cfg.lr * max(0.0, 1.0 - float(upd) / float(max(num_updates, 1)))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            for t in range(T):
                feat_t = torch.as_tensor(obs_rms.normalize(obs), dtype=torch.float32, device=device)
                with torch.no_grad():
                    act_t, u_t, lp_t, val_t = model.sample_action_and_value(feat_t)
                b_feats[t] = feat_t
                b_u[t] = u_t
                b_lp[t] = lp_t
                b_val[t] = val_t

                next_obs, rew, term, trunc, infos = venv.step(act_t.cpu().numpy())
                next_obs = np.asarray(next_obs, dtype=np.float32)
                rew = np.asarray(rew, dtype=np.float32)
                term = np.asarray(term, dtype=bool)
                trunc = np.asarray(trunc, dtype=bool)
                done = term | trunc

                ret_running = ret_running * cfg.gamma + rew
                return_rms.update(ret_running)
                ret_running[done] = 0.0
                r_std = float(np.sqrt(return_rms.var + 1e-8))
                scaled_r = np.clip(rew / r_std, -cfg.rew_clip, cfg.rew_clip).astype(np.float32)

                tboot = np.zeros(N, dtype=np.float32)
                if np.any(trunc) and "final_obs" in infos:
                    f_mask = trunc & (~term)
                    if np.any(f_mask):
                        f_obs = np.stack([infos["final_obs"][j] for j in np.where(f_mask)[0]], axis=0)
                        obs_rms.update(f_obs)
                        with torch.no_grad():
                            f_v = model.get_value(
                                torch.as_tensor(obs_rms.normalize(f_obs), dtype=torch.float32, device=device)
                            ).cpu().numpy()
                        tboot[f_mask] = cfg.gamma * f_v

                obs_rms.update(next_obs)
                b_rew[t] = torch.as_tensor(scaled_r, device=device)
                b_done[t] = torch.as_tensor(done.astype(np.float32), device=device)
                b_tboot[t] = torch.as_tensor(tboot, device=device)
                obs = next_obs

            with torch.no_grad():
                next_v = model.get_value(
                    torch.as_tensor(obs_rms.normalize(obs), dtype=torch.float32, device=device)
                )
                adv = torch.zeros_like(b_rew)
                lastgae = torch.zeros(N, dtype=torch.float32, device=device)
                for t in range(T - 1, -1, -1):
                    nv = next_v if t == T - 1 else b_val[t + 1]
                    nonterm = 1.0 - b_done[t]
                    delta = b_rew[t] + b_tboot[t] + cfg.gamma * nv * nonterm - b_val[t]
                    lastgae = delta + cfg.gamma * cfg.gae_lambda * nonterm * lastgae
                    adv[t] = lastgae
                rets = adv + b_val

            f_b = b_feats.reshape(-1, obs_dim)
            u_b = b_u.reshape(-1, act_dim)
            lp_b = b_lp.reshape(-1)
            adv_b = adv.reshape(-1)
            ret_b = rets.reshape(-1)
            val_b = b_val.reshape(-1)

            inds = np.arange(cfg.batch_size)
            for _ in range(cfg.update_epochs):
                np.random.shuffle(inds)
                for st in range(0, cfg.batch_size, cfg.minibatch_size):
                    mb = inds[st : st + cfg.minibatch_size]
                    new_lp, ent, new_v = model.evaluate_actions_and_value(f_b[mb], u_b[mb])
                    ratio = (new_lp - lp_b[mb]).exp()
                    mb_adv = (adv_b[mb] - adv_b[mb].mean()) / (adv_b[mb].std() + 1e-8)
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.maximum(pg1, pg2).mean()
                    v_clip = val_b[mb] + torch.clamp(new_v - val_b[mb], -cfg.clip_coef, cfg.clip_coef)
                    v_loss = 0.5 * torch.maximum((new_v - ret_b[mb]).pow(2), (v_clip - ret_b[mb]).pow(2)).mean()
                    loss = pg_loss - cfg.ent_coef * ent.mean() + cfg.vf_coef * v_loss
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

        venv.close()
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "obs_rms": {
                    "mean": obs_rms.mean,
                    "var": obs_rms.var,
                    "count": obs_rms.count,
                    "clip": obs_rms.clip,
                },
            },
            local_ckpt,
        )
        load_path = local_ckpt

    payload = torch.load(load_path, map_location="cpu", weights_only=False)
    model = PPOActorCritic(in_dim=obs_dim, act_dim=act_dim).eval()
    model.load_state_dict(payload["model"])
    for p in model.parameters():
        p.requires_grad_(False)
    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=float(payload["obs_rms"]["clip"]))
    obs_rms.mean = payload["obs_rms"]["mean"]
    obs_rms.var = payload["obs_rms"]["var"]
    obs_rms.count = float(payload["obs_rms"]["count"])
    return build_ppo_actor(model, obs_rms, obs_dim, act_dim, use_history=False, history_len=1), model


def run_frozen_ppo_20ep_fault(
    task_id: str,
    fault_spec: Dict[str, Any],
    ppo_actor: EvalActor,
    ppo_model: PPOActorCritic,
    num_episodes: int = 20,
    seed_base: int = 250_000,
) -> Dict[str, Any]:
    snap = _snapshot_parameters([ppo_model])
    env = CatastrophicDamageWrapper(make_env(task_id, seed=seed_base), fault_spec)

    ep_returns: List[float] = []
    ep_lengths: List[int] = []
    ep_successes: List[float] = []

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed_base + ep * 131)
        ppo_actor.reset_episode()
        done = False
        ep_ret = 0.0
        ep_len = 0
        ep_succ = 0.0
        while not done:
            act = ppo_actor.act(obs)
            obs, r, term, trunc, info = env.step(act)
            ep_ret += float(r)
            ep_len += 1
            if "is_success" in info:
                ep_succ = max(ep_succ, float(info["is_success"]))
            done = bool(term or trunc)
        ep_returns.append(float(ep_ret))
        ep_lengths.append(int(ep_len))
        if "is_success" in info:
            ep_successes.append(ep_succ)

    env.close()
    max_delta = _max_bitwise_param_delta([ppo_model], snap)
    assert max_delta == 0.0, f"Bitwise parameter delta {max_delta} != 0.0!"

    ep1 = float(ep_returns[0])
    ep20 = float(ep_returns[-1])
    ep15_20 = float(np.mean(ep_returns[14:20])) if len(ep_returns) >= 15 else float(np.mean(ep_returns[-5:]))
    gain_pct = 100.0 * (ep15_20 - ep1) / max(abs(ep1), 1.0)
    return {
        "episode_returns": ep_returns,
        "episode_lengths": ep_lengths,
        "ep1_return": ep1,
        "ep20_return": ep20,
        "ep15_20_mean_return": ep15_20,
        "adaptation_gain_abs": float(ep15_20 - ep1),
        "adaptation_gain_pct": float(gain_pct),
        "mean_success_ep15_20": float(np.mean(ep_successes[14:20])) if len(ep_successes) >= 15 else None,
        "max_abs_param_delta": float(max_delta),
        "trainable_params": 0,
        "gradient_steps": 0,
    }


def run_frozen_ecc_20ep_fault(
    task_id: str,
    fault_spec: Dict[str, Any],
    ckpt_payload: Dict[str, Any],
    arch_mode: str,
    device: torch.device,
    num_episodes: int = 20,
    seed_base: int = 250_000,
) -> Dict[str, Any]:
    valid_fields = set(ECCProofConfig.__dataclass_fields__.keys())
    cfg_dict = {k: v for k, v in ckpt_payload["cfg"].items() if k in valid_fields}
    cfg = ECCProofConfig(**cfg_dict)
    obs_dim = int(ckpt_payload["obs_dim"])
    act_dim = int(ckpt_payload["act_dim"])
    W = int(cfg.history_len)
    M = int(cfg.ensemble_size)

    dpsr_enc = ZeroJEPADPSREncoder(
        obs_dim, act_dim, cfg.hist_conv_hidden, cfg.hist_ctx_dim, cfg.latent_dim, cfg.num_blocks
    ).to(device).eval()
    dynamics = DecomposedActionSteeredDynamics(
        M, cfg.latent_dim, act_dim, cfg.psr_hidden_dim, cfg.rew_bins, cfg.qv_bins
    ).to(device).eval()
    kin_jac_head = LagAwareKinematicResponseHead(obs_dim, act_dim, 128).to(device).eval()
    outcome_net = EnsembleMultiHorizonVernierOutcome(
        M, dpsr_enc.h_dim, cfg.latent_dim, act_dim, cfg.critic_hidden_dim, cfg.num_blocks,
        cfg.qv_bins, cfg.adv_bins, cfg.rpf_dim,
    ).to(device).eval()
    policy_s1 = ECCSystem1Policy(
        dpsr_enc.h_dim, dpsr_enc.pd_dim, cfg.latent_dim, act_dim, cfg.plan_horizon,
        cfg.actor_hidden_dim, cfg.num_blocks, cfg.log_std_min, cfg.log_std_max, cfg.mean_tanh_limit,
    ).to(device).eval()

    dpsr_enc.load_state_dict(ckpt_payload["dpsr_targ"])
    dynamics.load_state_dict(ckpt_payload["dynamics"])
    kin_jac_head.load_state_dict(ckpt_payload["kin_jac_head"])
    outcome_net.load_state_dict(ckpt_payload["outcome_net"])
    policy_s1.load_state_dict(ckpt_payload["policy_ema"])

    rew_dist = ExactSymExpCategorical(cfg.rew_bins, cfg.rew_symlog_max, cfg.rew_atom_scale, 0.0).to(device)
    qv_dist = ExactSymExpCategorical(cfg.qv_bins, cfg.qv_symlog_max, cfg.qv_atom_scale, 0.0).to(device)
    adv_dist = ExactSymExpCategorical(cfg.adv_bins, cfg.adv_symlog_max, 1.0, 0.0).to(device)

    all_modules = [dpsr_enc, dynamics, kin_jac_head, outcome_net, policy_s1, rew_dist, qv_dist, adv_dist]
    for mod in all_modules:
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)
            p.grad = None

    trainable_n = sum(p.numel() for mod in all_modules for p in mod.parameters() if p.requires_grad)
    assert trainable_n == 0, f"Expected 0 trainable parameters, got {trainable_n}"
    snapshot_before = _snapshot_parameters(all_modules)

    planner = ECCSystem2Planner(
        dynamics=dynamics,
        outcome_net=outcome_net,
        policy_s1=policy_s1,
        rew_dist=rew_dist,
        qv_dist=qv_dist,
        adv_dist=adv_dist,
        cfg=cfg,
    )

    obs_mean = torch.as_tensor(ckpt_payload["obs_rms"]["mean"], dtype=torch.float32, device=device)
    obs_istd = torch.rsqrt(
        torch.as_tensor(ckpt_payload["obs_rms"]["var"], dtype=torch.float32, device=device) + 1e-8
    )
    delta_istd = torch.rsqrt(
        torch.as_tensor(ckpt_payload["delta_rms"]["sq_mean"], dtype=torch.float32, device=device) + 1e-6
    )
    s_adv_t = torch.tensor(float(ckpt_payload["s_adv"]), dtype=torch.float32, device=device)
    q35_t = torch.tensor(float(ckpt_payload["q35"]), dtype=torch.float32, device=device)
    q65_t = torch.tensor(float(ckpt_payload["q65"]), dtype=torch.float32, device=device)
    sig_ema_t = torch.tensor(float(ckpt_payload.get("sigma_ep_ema", 0.25)), dtype=torch.float32, device=device)
    g_flat_t = torch.tensor(float(ckpt_payload.get("g_flat", 0.0)), dtype=torch.float32, device=device)

    use_live_mem = arch_mode == "frozen_full_ecc_s1_s2_s3"
    plan_mode = "s1_reflex_only" if arch_mode == "frozen_reflexive_s1" else "ecc_adaptive_epistemic"

    max_ep_len = TASK_SPECS[task_id].max_episode_steps
    live_mem: Optional[LiveEpisodicSurpriseMemory] = None
    if use_live_mem:
        live_mem = LiveEpisodicSurpriseMemory(
            max_capacity=num_episodes * (max_ep_len + 8),
            latent_dim=cfg.latent_dim,
            obs_dim=obs_dim,
            act_dim=act_dim,
            gamma=cfg.gamma,
            device=device,
        )
        live_mem.reset_empty()
        assert live_mem.size == 0

    env = CatastrophicDamageWrapper(make_env(task_id, seed=seed_base), fault_spec)
    rng_probe = np.random.default_rng(seed_base + 733)

    ep_returns: List[float] = []
    ep_lengths: List[int] = []
    ep_successes: List[float] = []
    mem_sizes: List[int] = []
    mem_trust_scale = 0.85

    for ep in range(num_episodes):
        if use_live_mem and ep >= 4 and len(ep_returns) >= 4:
            r0_ref = float(np.mean(ep_returns[:2]))
            r_prev = float(np.mean(ep_returns[-2:]))
            if r_prev < r0_ref - 0.20 * max(abs(r0_ref), 20.0):
                mem_trust_scale = max(0.35, 0.75 * mem_trust_scale)
            elif r_prev > r0_ref + 0.03 * max(abs(r0_ref), 5.0):
                mem_trust_scale = min(1.0, 1.12 * mem_trust_scale)

        obs, _ = env.reset(seed=seed_base + ep * 131)
        obs_win = np.repeat(obs[None, None, :], W, axis=1).astype(np.float32)
        raw_act_win = np.zeros((1, W - 1, act_dim), dtype=np.float32)
        ar_probe = np.zeros((act_dim,), dtype=np.float32)

        probe_std = 0.035 if (use_live_mem and ep in (1, 2)) else 0.0
        active_mem = live_mem if (live_mem is not None and ep >= 1) else None
        mem_sizes.append(int(live_mem.size) if live_mem is not None else 0)

        done = False
        ep_ret = 0.0
        ep_len = 0
        ep_succ = 0.0
        last_term = False
        last_trunc = False
        cached_delta0_np = np.zeros((act_dim,), dtype=np.float32)
        step_in_c = 0

        while not done:
            obs_t = torch.as_tensor(obs_win, dtype=torch.float32, device=device)
            raw_act_t = torch.as_tensor(raw_act_win, dtype=torch.float32, device=device)

            with torch.no_grad():
                no_8 = torch.clamp((obs_t - obs_mean) * obs_istd, -cfg.obs_clip, cfg.obs_clip)
                nd_7 = torch.clamp(
                    (obs_t[:, 1:] - obs_t[:, :-1]) * delta_istd, -cfg.delta_clip, cfg.delta_clip
                )
                perc_act_7 = (
                    active_mem.map_effective_action(raw_act_t)
                    if (active_mem is not None and active_mem.act_obs_count >= 24)
                    else raw_act_t
                )
                h_c, z_t = dpsr_enc.forward_h_and_z(no_8, nd_7, perc_act_7)
                a_s1_raw = policy_s1.first_deterministic(torch.cat([h_c, z_t], dim=-1))
                if active_mem is not None and active_mem.size >= 48:
                    a_s1_cal = (1.0 - mem_trust_scale) * a_s1_raw + mem_trust_scale * active_mem.inverse_calibrate_prior(
                        a_s1_raw
                    )
                else:
                    a_s1_cal = a_s1_raw
                a_s1_0 = a_s1_cal[0].detach().cpu().numpy().astype(np.float32)

            if plan_mode == "s1_reflex_only":
                a_det = np.clip(a_s1_0, -1.0, 1.0)
            else:
                if step_in_c == 0:
                    chunk, _, _, _, _ = planner.plan(
                        h_ctrl=h_c,
                        z0=z_t,
                        prev_act=raw_act_t[:, -1],
                        s_adv=s_adv_t,
                        q35_val=q35_t,
                        q65_val=q65_t,
                        mode=plan_mode,
                        sigma_ep_ema=sig_ema_t,
                        g_flat=g_flat_t,
                        live_mem=active_mem,
                        mem_trust_scale=mem_trust_scale,
                    )
                    a_star_0 = np.clip(chunk[0, 0].detach().cpu().numpy().astype(np.float32), -1.0, 1.0)
                    cached_delta0_np[:] = a_star_0 - a_s1_0
                    a_det = a_star_0
                else:
                    decay = 0.75 ** step_in_c
                    a_det = np.clip(a_s1_0 + decay * cached_delta0_np, -1.0, 1.0).astype(np.float32)
                step_in_c = (step_in_c + 1) % cfg.eval_replan_every

            if probe_std > 0.0:
                ar_probe = 0.50 * ar_probe + math.sqrt(0.75) * rng_probe.standard_normal(act_dim).astype(
                    np.float32
                )
                act_cmd = np.clip(a_det + probe_std * ar_probe, -1.0, 1.0).astype(np.float32)
            else:
                act_cmd = np.clip(a_det, -1.0, 1.0).astype(np.float32)

            next_obs, r, term, trunc, info = env.step(act_cmd)
            done = bool(term or trunc)
            last_term = bool(term)
            last_trunc = bool(trunc)
            ep_ret += float(r)
            ep_len += 1
            if "is_success" in info:
                ep_succ = max(ep_succ, float(info["is_success"]))

            if live_mem is not None:
                with torch.no_grad():
                    a_cmd_t = torch.as_tensor(act_cmd[None, :], dtype=torch.float32, device=device)
                    a_eff_t = live_mem.map_effective_action(a_cmd_t)

                    next_obs_win = np.concatenate([obs_win[:, 1:], next_obs[None, None, :]], axis=1)
                    next_raw_act = np.concatenate([raw_act_win[:, 1:], act_cmd[None, None, :]], axis=1)
                    n_ot = torch.as_tensor(next_obs_win, dtype=torch.float32, device=device)
                    n_at = torch.as_tensor(next_raw_act, dtype=torch.float32, device=device)
                    n_no8 = torch.clamp((n_ot - obs_mean) * obs_istd, -cfg.obs_clip, cfg.obs_clip)
                    n_nd7 = torch.clamp(
                        (n_ot[:, 1:] - n_ot[:, :-1]) * delta_istd, -cfg.delta_clip, cfg.delta_clip
                    )
                    n_perc_a7 = (
                        live_mem.map_effective_action(n_at) if live_mem.act_obs_count >= 24 else n_at
                    )
                    nh_c, z_next_real = dpsr_enc.forward_h_and_z(n_no8, n_nd7, n_perc_a7)

                    z_ens = z_t.unsqueeze(0).expand(M, 1, -1)
                    hz_ens = torch.cat([h_c, z_t], dim=-1).unsqueeze(0).expand(M, 1, -1)
                    nhz_ens = torch.cat([nh_c, z_next_real], dim=-1).unsqueeze(0).expand(M, 1, -1)
                    aeff_ens = a_eff_t.unsqueeze(0).expand(M, 1, -1)
                    _, _, _, f_dr_n = dynamics.step(z_ens, aeff_ens)
                    z_drift_mean = hypersphere_norm(f_dr_n.mean(dim=0))

                    ql_cur, _ = outcome_net.forward_qa_logits(hz_ens, aeff_ens)
                    u_cur_val = float(qv_dist.decode(ql_cur).mean().item())
                    v_next_val = float(outcome_net.decode_v(nhz_ens, qv_dist).mean().item())

                    d0_p, j_lags_p = kin_jac_head.forward_components(no_8[:, -1], nd_7[:, -1])
                    live_mem.append_transition(
                        z_t=z_t,
                        a_t=a_cmd_t,
                        rew=float(r),
                        term=bool(term),
                        z_next_real=z_next_real,
                        z_next_drift=z_drift_mean,
                        u_pred=u_cur_val,
                        v_pred=v_next_val,
                        norm_do_real=n_nd7[:, -1],
                        d0_pred=d0_p,
                        j_lags=j_lags_p,
                        a_lag0=a_cmd_t,
                        a_lag1=raw_act_t[:, -1],
                        a_lag2=raw_act_t[:, -2],
                    )

            obs_win[:, :-1] = obs_win[:, 1:]
            obs_win[:, -1] = next_obs[None, :]
            raw_act_win[:, :-1] = raw_act_win[:, 1:]
            raw_act_win[:, -1] = act_cmd[None, :]
            obs = next_obs

        if live_mem is not None:
            live_mem.finalize_episode(truncated_without_term=(last_trunc and not last_term))

        ep_returns.append(float(ep_ret))
        ep_lengths.append(int(ep_len))
        if "is_success" in info:
            ep_successes.append(ep_succ)

    env.close()
    max_delta = _max_bitwise_param_delta(all_modules, snapshot_before)
    assert max_delta == 0.0, f"Bitwise parameter delta {max_delta} != 0.0!"

    ep1 = float(ep_returns[0])
    ep20 = float(ep_returns[-1])
    ep15_20 = float(np.mean(ep_returns[14:20])) if len(ep_returns) >= 15 else float(np.mean(ep_returns[-5:]))
    gain_pct = 100.0 * (ep15_20 - ep1) / max(abs(ep1), 1.0)
    res: Dict[str, Any] = {
        "episode_returns": ep_returns,
        "episode_lengths": ep_lengths,
        "mem_sizes_at_ep_start": mem_sizes,
        "ep1_return": ep1,
        "ep20_return": ep20,
        "ep15_20_mean_return": ep15_20,
        "adaptation_gain_abs": float(ep15_20 - ep1),
        "adaptation_gain_pct": float(gain_pct),
        "mean_success_ep15_20": float(np.mean(ep_successes[14:20])) if len(ep_successes) >= 15 else None,
        "max_abs_param_delta": float(max_delta),
        "trainable_params": 0,
        "gradient_steps": 0,
    }
    if live_mem is not None:
        res["identified_m_ctx_diag"] = [
            round(float(x), 3) for x in live_mem.m_ctx.diagonal().detach().cpu().tolist()
        ]
        res["identified_b_ctx"] = [round(float(x), 3) for x in live_mem.b_ctx.detach().cpu().tolist()]
    return res


# ==============================================================================
# 10. Study A & Study B Aggregation + Parallel Multi-GPU (GPUs 2 & 3 ONLY) Runner
# ==============================================================================


def summarize_study_a(
    seeds: List[int],
    results_root: Path = PROOF_RESULTS_ROOT,
) -> Path:
    summary: Dict[str, Any] = {
        "study": "Study_A_Decision_Time_Deliberation_and_Adaptive_Epistemic_Valence",
        "variants": list(STUDY_A_VARIANTS),
        "tasks": STUDY_A_TASKS,
        "seeds": seeds,
        "per_task": {},
        "paired_same_checkpoint_test_time_toggle": {},
        "cross_task_variant_ranking": {},
    }

    variant_norm_iqms: Dict[str, List[float]] = {v: [] for v in STUDY_A_VARIANTS}
    variant_raw_iqms: Dict[str, List[float]] = {v: [] for v in STUDY_A_VARIANTS}

    for task_id, budget in STUDY_A_TASKS.items():
        summary["per_task"][task_id] = {"budget_steps": budget, "mechanisms": {}}
        task_mech_iqms: Dict[str, float] = {}

        for variant in STUDY_A_VARIANTS:
            v_dir = results_root / variant
            run_files = [
                v_dir / f"{task_id}_seed{s}.json"
                for s in seeds
                if (v_dir / f"{task_id}_seed{s}.json").exists()
            ]
            if not run_files:
                continue
            runs = [json.loads(p.read_text()) for p in run_files]
            finals_iqm = np.asarray([r["final_iqm_return"] for r in runs], dtype=np.float64)
            finals_mean = np.asarray([r["final_mean_return"] for r in runs], dtype=np.float64)
            aulcs = np.asarray([r["aulc_iqm_return"] for r in runs], dtype=np.float64)
            iqm_pt, iqm_lo, iqm_hi = bootstrap_ci(finals_iqm, compute_iqm)
            mean_pt = float(np.mean(finals_mean))
            std_pt = float(np.std(finals_mean))

            step_grid = [c["step"] for c in runs[0]["checkpoints"]]
            curve = []
            for idx, st in enumerate(step_grid):
                vals = [
                    r["checkpoints"][idx]["iqm_return"]
                    for r in runs
                    if idx < len(r["checkpoints"]) and r["checkpoints"][idx]["step"] == st
                ]
                mvals = [
                    r["checkpoints"][idx]["mean_return"]
                    for r in runs
                    if idx < len(r["checkpoints"]) and r["checkpoints"][idx]["step"] == st
                ]
                if vals:
                    arr = np.asarray(vals, dtype=np.float64)
                    marr = np.asarray(mvals, dtype=np.float64)
                    curve.append(
                        {
                            "step": int(st),
                            "iqm": round(compute_iqm(arr), 2),
                            "mean": round(float(np.mean(marr)), 2),
                            "std": round(float(np.std(marr)), 2),
                            "n_seeds": len(vals),
                        }
                    )

            succs = [r["final_success_rate"] for r in runs if r.get("final_success_rate", -1.0) >= 0.0]
            mech_entry = {
                "n_seeds": len(runs),
                "final_iqm": round(iqm_pt, 2),
                "final_iqm_ci95": [round(iqm_lo, 2), round(iqm_hi, 2)],
                "final_mean": round(mean_pt, 2),
                "final_std": round(std_pt, 2),
                "aulc_iqm": round(compute_iqm(aulcs), 2),
                "final_success_rate_mean": round(float(np.mean(succs)), 4) if succs else None,
                "mean_wall_time_sec": round(float(np.mean([r["wall_time_sec"] for r in runs])), 2),
                "mean_lambda_ep": round(
                    float(np.mean([r.get("extra_metrics", {}).get("mean_lambda_ep", 0.0) for r in runs])), 4
                ),
                "mean_sys2_accept_rate": round(
                    float(np.mean([r.get("extra_metrics", {}).get("mean_sys2_accept_rate", 0.0) for r in runs])),
                    4,
                ),
                "curve": curve,
            }
            summary["per_task"][task_id]["mechanisms"][variant] = mech_entry
            task_mech_iqms[variant] = iqm_pt
            variant_raw_iqms[variant].append(iqm_pt)

            if variant == "ecc_adaptive_epistemic":
                toggles_by_step: Dict[int, List[Dict[str, Any]]] = {}
                for r in runs:
                    for tr in r.get("extra_metrics", {}).get("paired_same_checkpoint_toggle", []):
                        toggles_by_step.setdefault(int(tr["step"]), []).append(tr)
                toggle_curve = []
                for st in sorted(toggles_by_step.keys()):
                    recs = toggles_by_step[st]
                    s2_arr = np.asarray([x["s2_adaptive_iqm"] for x in recs], dtype=np.float64)
                    s1_arr = np.asarray([x["s1_reflex_iqm"] for x in recs], dtype=np.float64)
                    mp_arr = np.asarray([x["s2_mppi_iqm"] for x in recs], dtype=np.float64)
                    d_s1 = s2_arr - s1_arr
                    d_mp = s2_arr - mp_arr
                    toggle_curve.append(
                        {
                            "step": st,
                            "s2_adaptive_iqm": round(compute_iqm(s2_arr), 2),
                            "s1_reflex_only_iqm": round(compute_iqm(s1_arr), 2),
                            "s2_mppi_zeroth_iqm": round(compute_iqm(mp_arr), 2),
                            "delta_iqm_system2_minus_system1": round(compute_iqm(d_s1), 2),
                            "delta_mean_system2_minus_system1": round(float(np.mean(d_s1)), 2),
                            "delta_iqm_system2_minus_mppi": round(compute_iqm(d_mp), 2),
                        }
                    )
                summary["paired_same_checkpoint_test_time_toggle"][task_id] = toggle_curve

        if task_mech_iqms:
            max_task_iqm = max(max(task_mech_iqms.values()), 1.0)
            for v, val in task_mech_iqms.items():
                variant_norm_iqms[v].append(val / max_task_iqm)

    for v in STUDY_A_VARIANTS:
        if variant_norm_iqms[v]:
            summary["cross_task_variant_ranking"][v] = {
                "mean_max_normalized_score": round(float(np.mean(variant_norm_iqms[v])), 4),
                "mean_raw_iqm_across_4_tasks": round(float(np.mean(variant_raw_iqms[v])), 2),
            }

    out_path = results_root / "deliberation_ablation_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Study A] Saved complete summary -> {out_path}", flush=True)
    return out_path


def run_study_b(
    seeds: List[int],
    num_episodes: int = 20,
    results_root: Path = PROOF_RESULTS_ROOT,
    ppo_budget_override: Optional[int] = None,
    tasks_override: Optional[List[str]] = None,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = results_root / "checkpoints"
    tasks_to_run = tasks_override if tasks_override is not None else list(STUDY_B_TASKS)

    architectures = [
        "frozen_ppo_gae",
        "frozen_reflexive_s1",
        "frozen_memoryless_s1_s2",
        "frozen_full_ecc_s1_s2_s3",
    ]

    t0 = time.perf_counter()
    report: Dict[str, Any] = {
        "study": "Study_B_Zero_Gradient_Mid_Life_Catastrophic_Damage_Adaptation",
        "requires_grad": False,
        "gradient_steps": 0,
        "num_consecutive_episodes": int(num_episodes),
        "seeds": seeds,
        "catastrophic_shifts": CATASTROPHIC_FAULTS,
        "architectures": architectures,
        "tasks": {},
    }

    global_max_param_delta = 0.0

    for task_id in tasks_to_run:
        ppo_pair = {
            s: train_or_load_frozen_ppo_proof(
                task_id, s, ckpt_dir, device, budget_override=ppo_budget_override
            )
            for s in seeds
        }
        ecc_ckpts = {}
        for s in seeds:
            cp = ckpt_dir / f"ecc_adaptive_epistemic_{task_id}_seed{s}.pt"
            if not cp.exists():
                raise FileNotFoundError(f"Missing trained ECC checkpoint: {cp}")
            ecc_ckpts[s] = torch.load(cp, map_location="cpu", weights_only=False)

        per_fault: Dict[str, Any] = {}
        all_curves_task: Dict[str, List[List[float]]] = {a: [] for a in architectures}
        all_deltas_task: Dict[str, float] = {a: 0.0 for a in architectures}

        for f_idx, fault in enumerate(CATASTROPHIC_FAULTS):
            fid = fault["fault_id"]
            seed_runs: Dict[str, List[Dict[str, Any]]] = {a: [] for a in architectures}

            for s in seeds:
                sb = 250_000 + f_idx * 10_000 + s * 911
                r_ppo = run_frozen_ppo_20ep_fault(
                    task_id, fault, ppo_pair[s][0], ppo_pair[s][1], num_episodes=num_episodes, seed_base=sb
                )
                r_s1 = run_frozen_ecc_20ep_fault(
                    task_id, fault, ecc_ckpts[s], "frozen_reflexive_s1", device, num_episodes, sb
                )
                r_s12 = run_frozen_ecc_20ep_fault(
                    task_id, fault, ecc_ckpts[s], "frozen_memoryless_s1_s2", device, num_episodes, sb
                )
                r_ecc = run_frozen_ecc_20ep_fault(
                    task_id, fault, ecc_ckpts[s], "frozen_full_ecc_s1_s2_s3", device, num_episodes, sb
                )

                for arch_k, r_dict in (
                    ("frozen_ppo_gae", r_ppo),
                    ("frozen_reflexive_s1", r_s1),
                    ("frozen_memoryless_s1_s2", r_s12),
                    ("frozen_full_ecc_s1_s2_s3", r_ecc),
                ):
                    seed_runs[arch_k].append(r_dict)
                    all_curves_task[arch_k].append(r_dict["episode_returns"])
                    d_val = float(r_dict["max_abs_param_delta"])
                    assert d_val == 0.0
                    all_deltas_task[arch_k] = max(all_deltas_task[arch_k], d_val)
                    global_max_param_delta = max(global_max_param_delta, d_val)

            fault_methods: Dict[str, Any] = {}
            for arch_k in architectures:
                mat = np.asarray([x["episode_returns"] for x in seed_runs[arch_k]], dtype=np.float64)
                ep1_m = float(np.mean(mat[:, 0]))
                ep20_m = float(np.mean(mat[:, -1]))
                tail_slice = mat[:, 14:20] if mat.shape[1] >= 15 else mat[:, -5:]
                ep15_20_per_seed = np.mean(tail_slice, axis=1)
                ep15_20_m = float(np.mean(ep15_20_per_seed))
                gain_abs = ep15_20_m - ep1_m
                gain_pct = 100.0 * gain_abs / max(abs(ep1_m), 1.0)
                entry: Dict[str, Any] = {
                    "ep1_return_mean": round(ep1_m, 2),
                    "ep20_return_mean": round(ep20_m, 2),
                    "ep15_20_mean_return": round(ep15_20_m, 2),
                    "ep15_20_iqm_return": round(compute_iqm(ep15_20_per_seed), 2),
                    "ep15_20_std_return": round(float(np.std(ep15_20_per_seed)), 2),
                    "adaptation_gain_abs": round(gain_abs, 2),
                    "adaptation_gain_pct": round(gain_pct, 2),
                    "max_abs_param_delta": 0.0,
                    "mean_20ep_curve": [round(float(v), 2) for v in np.mean(mat, axis=0)],
                }
                if arch_k == "frozen_full_ecc_s1_s2_s3":
                    entry["identified_m_ctx_diag_seed0"] = seed_runs[arch_k][0].get("identified_m_ctx_diag")
                    entry["identified_b_ctx_seed0"] = seed_runs[arch_k][0].get("identified_b_ctx")
                fault_methods[arch_k] = entry

            print(
                f"[Study B 0-Grad | {task_id} | {fid}] "
                f"FullECC: Ep1={fault_methods['frozen_full_ecc_s1_s2_s3']['ep1_return_mean']:.1f} -> "
                f"Ep15-20={fault_methods['frozen_full_ecc_s1_s2_s3']['ep15_20_mean_return']:.1f} "
                f"({fault_methods['frozen_full_ecc_s1_s2_s3']['adaptation_gain_pct']:+.1f}%) | "
                f"NoMemS1+2={fault_methods['frozen_memoryless_s1_s2']['ep15_20_mean_return']:.1f} | "
                f"ReflexS1={fault_methods['frozen_reflexive_s1']['ep15_20_mean_return']:.1f} | "
                f"PPO={fault_methods['frozen_ppo_gae']['ep15_20_mean_return']:.1f}",
                flush=True,
            )
            per_fault[fid] = {"description": fault["description"], "architectures": fault_methods}

        agg_task: Dict[str, Any] = {}
        for arch_k in architectures:
            mat = np.asarray(all_curves_task[arch_k], dtype=np.float64)
            ep1_all = mat[:, 0]
            ep20_all = mat[:, -1]
            tail_s = mat[:, 14:20] if mat.shape[1] >= 15 else mat[:, -5:]
            ep15_20_all = np.mean(tail_s, axis=1)
            ep1_m = float(np.mean(ep1_all))
            ep15_20_m = float(np.mean(ep15_20_all))
            gain_abs = ep15_20_m - ep1_m
            gain_pct = 100.0 * gain_abs / max(abs(ep1_m), 1.0)
            agg_task[arch_k] = {
                "n_fault_seed_runs": int(mat.shape[0]),
                "ep1_return_mean": round(ep1_m, 2),
                "ep1_return_iqm": round(compute_iqm(ep1_all), 2),
                "ep20_return_mean": round(float(np.mean(ep20_all)), 2),
                "ep20_return_iqm": round(compute_iqm(ep20_all), 2),
                "ep15_20_mean_return": round(ep15_20_m, 2),
                "ep15_20_iqm_return": round(compute_iqm(ep15_20_all), 2),
                "ep15_20_std_return": round(float(np.std(ep15_20_all)), 2),
                "adaptation_gain_abs": round(gain_abs, 2),
                "adaptation_gain_pct": round(gain_pct, 2),
                "max_abs_param_delta": float(all_deltas_task[arch_k]),
                "trainable_params": 0,
                "gradient_steps": 0,
                "mean_20ep_curve": [round(float(v), 2) for v in np.mean(mat, axis=0)],
            }

        report["tasks"][task_id] = {
            "aggregate_across_5_faults": agg_task,
            "per_fault": per_fault,
        }

    assert global_max_param_delta == 0.0
    report["verified_global_max_abs_param_delta"] = 0.0
    report["wall_time_sec"] = round(float(time.perf_counter() - t0), 2)

    out_path = results_root / "zero_grad_fault_adaptation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[Study B] Saved complete zero-grad report -> {out_path}", flush=True)
    return out_path


def run_parallel_orchestrator(
    gpus: List[int],
    workers_per_gpu: int,
    seeds: List[int],
    results_root: Path = PROOF_RESULTS_ROOT,
) -> None:
    for g in gpus:
        if g not in (2, 3):
            raise PermissionError(f"STRICT GPU ISOLATION VIOLATION: GPU {g} is forbidden! Allowed: [2, 3].")

    jobs: List[Dict[str, Any]] = []
    for task_id in ("walker2d_posonly", "halfcheetah_latentphys"):
        for s in seeds:
            ckpt_p = results_root / "checkpoints" / f"ecc_adaptive_epistemic_{task_id}_seed{s}.pt"
            if not ckpt_p.exists():
                jobs.append(
                    {
                        "variant": "ecc_adaptive_epistemic",
                        "task_id": task_id,
                        "seed": s,
                        "steps": 300_000,
                        "eval_interval": 50_000,
                        "toggle": False,
                        "save_ckpt": True,
                    }
                )

    for variant in (
        "ecc_adaptive_epistemic",
        "s1_reflex_only",
        "s2_mppi_zeroth",
        "s2_greedy_no_epistemic",
        "s2_fixed_optimism",
    ):
        for task_id, steps in STUDY_A_TASKS.items():
            for s in seeds:
                json_p = results_root / variant / f"{task_id}_seed{s}.json"
                ckpt_p = results_root / "checkpoints" / f"{variant}_{task_id}_seed{s}.pt"
                need_ckpt = (variant == "ecc_adaptive_epistemic") and (task_id == "mw_peg_insert")
                if json_p.exists() and (not need_ckpt or ckpt_p.exists()):
                    continue
                jobs.append(
                    {
                        "variant": variant,
                        "task_id": task_id,
                        "seed": s,
                        "steps": steps,
                        "eval_interval": 50_000,
                        "toggle": (variant == "ecc_adaptive_epistemic"),
                        "save_ckpt": (variant == "ecc_adaptive_epistemic"),
                    }
                )

    total_jobs = len(jobs)
    print(
        f"[Orchestrator] Scheduling {total_jobs} training jobs across GPUs {gpus} "
        f"({workers_per_gpu} workers/GPU)...",
        flush=True,
    )

    slots: List[Tuple[int, int]] = [(g, w) for g in gpus for w in range(workers_per_gpu)]
    active: Dict[Tuple[int, int], Tuple[subprocess.Popen, Dict[str, Any], Path, Any]] = {}
    log_dir = results_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    job_idx = 0
    completed = 0
    failed: List[str] = []

    while job_idx < total_jobs or active:
        for slot in slots:
            if slot not in active and job_idx < total_jobs:
                jb = jobs[job_idx]
                job_idx += 1
                gpu_id = slot[0]
                assert gpu_id in (2, 3)
                log_p = log_dir / f"{jb['variant']}_{jb['task_id']}_seed{jb['seed']}_gpu{gpu_id}.log"
                cmd = [
                    sys.executable,
                    "-m",
                    "src.paradigms.ecc_intelligence_proofs",
                    "--mode",
                    "train_single",
                    "--variant",
                    jb["variant"],
                    "--task",
                    jb["task_id"],
                    "--seed",
                    str(jb["seed"]),
                    "--steps",
                    str(jb["steps"]),
                    "--eval-interval",
                    str(jb["eval_interval"]),
                    "--results-root",
                    str(results_root),
                ]
                if jb["toggle"]:
                    cmd.append("--run-toggle")
                if jb["save_ckpt"]:
                    cmd.append("--save-ckpt")

                env_sub = os.environ.copy()
                env_sub["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                env_sub["MUJOCO_GL"] = "egl"
                env_sub["OMP_NUM_THREADS"] = "1"
                env_sub["MKL_NUM_THREADS"] = "1"

                lf = open(log_p, "w")
                proc = subprocess.Popen(
                    cmd,
                    cwd="/data/jiefeng/agent-exploration/rl",
                    env=env_sub,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                )
                active[slot] = (proc, jb, log_p, lf)
                print(
                    f"[Launch {job_idx}/{total_jobs} -> GPU {gpu_id}] "
                    f"{jb['variant']} | {jb['task_id']} | seed={jb['seed']} ({jb['steps']} steps)",
                    flush=True,
                )

        time.sleep(2.0)
        done_slots = []
        for slot, (proc, jb, log_p, lf) in active.items():
            rc = proc.poll()
            if rc is not None:
                lf.close()
                done_slots.append(slot)
                completed += 1
                tag = f"{jb['variant']}/{jb['task_id']}/seed{jb['seed']}"
                if rc == 0:
                    print(f"[Done {completed}/{total_jobs}] {tag} OK", flush=True)
                else:
                    failed.append(f"{tag} (rc={rc}, log={log_p})")
                    print(f"[FAIL {completed}/{total_jobs}] {tag} rc={rc} log={log_p}", flush=True)
        for slot in done_slots:
            del active[slot]

    if failed:
        raise RuntimeError(f"{len(failed)} training jobs failed:\n" + "\n".join(failed))

    summarize_study_a(seeds=seeds, results_root=results_root)
    run_study_b(seeds=seeds, num_episodes=20, results_root=results_root)


def run_smoke_test() -> None:
    smoke_root = PROOF_RESULTS_ROOT / "_smoke_test"
    t0 = time.perf_counter()
    print("=== [Smoke Test 1/2] Testing all 5 Study A mechanisms (Zero-Contention CPU Eval + CUDAGraph) ===", flush=True)
    for idx, v in enumerate(STUDY_A_VARIANTS):
        task_test = "humanoid" if idx in (2, 3, 4) else "mw_peg_insert"
        train_ecc_variant(
            task_id=task_test,
            seed=0,
            variant=v,
            budget_steps_override=5_280,
            eval_interval_override=50_000,
            run_paired_toggle=(v == "ecc_adaptive_epistemic"),
            save_checkpoint=(v == "ecc_adaptive_epistemic"),
            results_root=smoke_root,
            verbose=True,
        )

    print("=== [Smoke Test 2/2] Testing Study B zero-grad damage adaptation (mw_peg_insert) ===", flush=True)
    train_ecc_variant(
        task_id="mw_peg_insert",
        seed=0,
        variant="ecc_adaptive_epistemic",
        budget_steps_override=5_280,
        eval_interval_override=50_000,
        run_paired_toggle=False,
        save_checkpoint=True,
        results_root=smoke_root,
        verbose=False,
    )
    run_study_b(
        seeds=[0],
        num_episodes=3,
        results_root=smoke_root,
        ppo_budget_override=4_096,
        tasks_override=["mw_peg_insert"],
    )
    print(
        f"=== [Smoke Test PASSED 100% in {time.perf_counter() - t0:.1f}s] "
        f"Zero NaNs, CUDAGraph OK, Bitwise 0.0 Param Delta OK ===",
        flush=True,
    )


def run_study_b_single_fault_worker(
    task_id: str,
    fault_idx: int,
    seeds: List[int],
    num_episodes: int,
    results_root: Path,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = results_root / "checkpoints"
    architectures = [
        "frozen_ppo_gae",
        "frozen_reflexive_s1",
        "frozen_memoryless_s1_s2",
        "frozen_full_ecc_s1_s2_s3",
    ]
    ppo_pair = {s: train_or_load_frozen_ppo_proof(task_id, s, ckpt_dir, device) for s in seeds}
    ecc_ckpts = {
        s: torch.load(ckpt_dir / f"ecc_adaptive_epistemic_{task_id}_seed{s}.pt", map_location="cpu", weights_only=False)
        for s in seeds
    }
    fault = CATASTROPHIC_FAULTS[fault_idx]
    fid = fault["fault_id"]
    seed_runs: Dict[str, List[Dict[str, Any]]] = {a: [] for a in architectures}
    for s in seeds:
        sb = 250_000 + fault_idx * 10_000 + s * 911
        r_ppo = run_frozen_ppo_20ep_fault(
            task_id, fault, ppo_pair[s][0], ppo_pair[s][1], num_episodes=num_episodes, seed_base=sb
        )
        r_s1 = run_frozen_ecc_20ep_fault(
            task_id, fault, ecc_ckpts[s], "frozen_reflexive_s1", device, num_episodes, sb
        )
        r_s12 = run_frozen_ecc_20ep_fault(
            task_id, fault, ecc_ckpts[s], "frozen_memoryless_s1_s2", device, num_episodes, sb
        )
        r_ecc = run_frozen_ecc_20ep_fault(
            task_id, fault, ecc_ckpts[s], "frozen_full_ecc_s1_s2_s3", device, num_episodes, sb
        )
        for arch_k, r_dict in (
            ("frozen_ppo_gae", r_ppo),
            ("frozen_reflexive_s1", r_s1),
            ("frozen_memoryless_s1_s2", r_s12),
            ("frozen_full_ecc_s1_s2_s3", r_ecc),
        ):
            assert float(r_dict["max_abs_param_delta"]) == 0.0
            seed_runs[arch_k].append(r_dict)

    part_dir = results_root / "_study_b_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    part_path = part_dir / f"{task_id}_fault{fault_idx}.json"
    with open(part_path, "w") as f:
        json.dump({"task_id": task_id, "fault_idx": fault_idx, "fault_id": fid, "seed_runs": seed_runs}, f)
    return part_path


def run_study_b_parallel(
    gpus: List[int],
    workers_per_gpu: int,
    seeds: List[int],
    num_episodes: int = 20,
    results_root: Path = PROOF_RESULTS_ROOT,
) -> Path:
    for g in gpus:
        if g not in (2, 3):
            raise PermissionError(f"STRICT GPU ISOLATION VIOLATION: GPU {g} forbidden!")

    t0 = time.perf_counter()
    ckpt_dir = results_root / "checkpoints"
    dev0 = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for task_id in STUDY_B_TASKS:
        for s in seeds:
            train_or_load_frozen_ppo_proof(task_id, s, ckpt_dir, dev0)

    jobs = [(t, fi) for t in STUDY_B_TASKS for fi in range(len(CATASTROPHIC_FAULTS))]
    slots = [(g, w) for g in gpus for w in range(workers_per_gpu)]
    active: Dict[Tuple[int, int], Tuple[subprocess.Popen, Tuple[str, int]]] = {}
    j_idx = 0
    failed: List[str] = []

    while j_idx < len(jobs) or active:
        for sl in slots:
            if sl not in active and j_idx < len(jobs):
                t_id, f_i = jobs[j_idx]
                j_idx += 1
                env_sub = os.environ.copy()
                env_sub["CUDA_VISIBLE_DEVICES"] = str(sl[0])
                env_sub["MUJOCO_GL"] = "egl"
                env_sub["OMP_NUM_THREADS"] = "1"
                env_sub["MKL_NUM_THREADS"] = "1"
                cmd = [
                    sys.executable,
                    "-m",
                    "src.paradigms.ecc_intelligence_proofs",
                    "--mode",
                    "study_b_worker",
                    "--task",
                    t_id,
                    "--fault-idx",
                    str(f_i),
                    "--episodes",
                    str(num_episodes),
                    "--results-root",
                    str(results_root),
                    "--seeds",
                    *[str(s) for s in seeds],
                ]
                p = subprocess.Popen(cmd, cwd="/data/jiefeng/agent-exploration/rl", env=env_sub)
                active[sl] = (p, (t_id, f_i))
        time.sleep(1.5)
        done_sl = []
        for sl, (p, (t_id, f_i)) in active.items():
            rc = p.poll()
            if rc is not None:
                done_sl.append(sl)
                if rc != 0:
                    failed.append(f"{t_id}/fault{f_i} rc={rc}")
        for sl in done_sl:
            del active[sl]

    if failed:
        raise RuntimeError("Study B workers failed: " + ", ".join(failed))

    architectures = [
        "frozen_ppo_gae",
        "frozen_reflexive_s1",
        "frozen_memoryless_s1_s2",
        "frozen_full_ecc_s1_s2_s3",
    ]
    report: Dict[str, Any] = {
        "study": "Study_B_Zero_Gradient_Mid_Life_Catastrophic_Damage_Adaptation",
        "requires_grad": False,
        "gradient_steps": 0,
        "num_consecutive_episodes": int(num_episodes),
        "seeds": seeds,
        "catastrophic_shifts": CATASTROPHIC_FAULTS,
        "architectures": architectures,
        "tasks": {},
    }
    part_dir = results_root / "_study_b_parts"
    global_max_param_delta = 0.0

    for task_id in STUDY_B_TASKS:
        per_fault: Dict[str, Any] = {}
        all_curves_task: Dict[str, List[List[float]]] = {a: [] for a in architectures}
        for f_idx, fault in enumerate(CATASTROPHIC_FAULTS):
            fid = fault["fault_id"]
            part = json.loads((part_dir / f"{task_id}_fault{f_idx}.json").read_text())
            seed_runs = part["seed_runs"]
            fault_methods: Dict[str, Any] = {}
            for arch_k in architectures:
                for r_dict in seed_runs[arch_k]:
                    all_curves_task[arch_k].append(r_dict["episode_returns"])
                    d_val = float(r_dict["max_abs_param_delta"])
                    assert d_val == 0.0
                    global_max_param_delta = max(global_max_param_delta, d_val)
                mat = np.asarray([x["episode_returns"] for x in seed_runs[arch_k]], dtype=np.float64)
                ep1_m = float(np.mean(mat[:, 0]))
                ep20_m = float(np.mean(mat[:, -1]))
                tail_slice = mat[:, 14:20] if mat.shape[1] >= 15 else mat[:, -5:]
                ep15_20_per_seed = np.mean(tail_slice, axis=1)
                ep15_20_m = float(np.mean(ep15_20_per_seed))
                gain_abs = ep15_20_m - ep1_m
                gain_pct = 100.0 * gain_abs / max(abs(ep1_m), 1.0)
                entry: Dict[str, Any] = {
                    "ep1_return_mean": round(ep1_m, 2),
                    "ep20_return_mean": round(ep20_m, 2),
                    "ep15_20_mean_return": round(ep15_20_m, 2),
                    "ep15_20_iqm_return": round(compute_iqm(ep15_20_per_seed), 2),
                    "ep15_20_std_return": round(float(np.std(ep15_20_per_seed)), 2),
                    "adaptation_gain_abs": round(gain_abs, 2),
                    "adaptation_gain_pct": round(gain_pct, 2),
                    "max_abs_param_delta": 0.0,
                    "mean_20ep_curve": [round(float(v), 2) for v in np.mean(mat, axis=0)],
                }
                if arch_k == "frozen_full_ecc_s1_s2_s3":
                    entry["identified_m_ctx_diag_seed0"] = seed_runs[arch_k][0].get("identified_m_ctx_diag")
                    entry["identified_b_ctx_seed0"] = seed_runs[arch_k][0].get("identified_b_ctx")
                fault_methods[arch_k] = entry
            print(
                f"[Study B 0-Grad | {task_id} | {fid}] "
                f"FullECC: Ep1={fault_methods['frozen_full_ecc_s1_s2_s3']['ep1_return_mean']:.1f} -> "
                f"Ep15-20={fault_methods['frozen_full_ecc_s1_s2_s3']['ep15_20_mean_return']:.1f} "
                f"({fault_methods['frozen_full_ecc_s1_s2_s3']['adaptation_gain_pct']:+.1f}%) | "
                f"NoMemS1+2={fault_methods['frozen_memoryless_s1_s2']['ep15_20_mean_return']:.1f} | "
                f"ReflexS1={fault_methods['frozen_reflexive_s1']['ep15_20_mean_return']:.1f} | "
                f"PPO={fault_methods['frozen_ppo_gae']['ep15_20_mean_return']:.1f}",
                flush=True,
            )
            per_fault[fid] = {"description": fault["description"], "architectures": fault_methods}

        agg_task: Dict[str, Any] = {}
        for arch_k in architectures:
            mat = np.asarray(all_curves_task[arch_k], dtype=np.float64)
            ep1_all = mat[:, 0]
            ep20_all = mat[:, -1]
            tail_s = mat[:, 14:20] if mat.shape[1] >= 15 else mat[:, -5:]
            ep15_20_all = np.mean(tail_s, axis=1)
            ep1_m = float(np.mean(ep1_all))
            ep15_20_m = float(np.mean(ep15_20_all))
            gain_abs = ep15_20_m - ep1_m
            gain_pct = 100.0 * gain_abs / max(abs(ep1_m), 1.0)
            agg_task[arch_k] = {
                "n_fault_seed_runs": int(mat.shape[0]),
                "ep1_return_mean": round(ep1_m, 2),
                "ep1_return_iqm": round(compute_iqm(ep1_all), 2),
                "ep20_return_mean": round(float(np.mean(ep20_all)), 2),
                "ep20_return_iqm": round(compute_iqm(ep20_all), 2),
                "ep15_20_mean_return": round(ep15_20_m, 2),
                "ep15_20_iqm_return": round(compute_iqm(ep15_20_all), 2),
                "ep15_20_std_return": round(float(np.std(ep15_20_all)), 2),
                "adaptation_gain_abs": round(gain_abs, 2),
                "adaptation_gain_pct": round(gain_pct, 2),
                "max_abs_param_delta": 0.0,
                "trainable_params": 0,
                "gradient_steps": 0,
                "mean_20ep_curve": [round(float(v), 2) for v in np.mean(mat, axis=0)],
            }
        report["tasks"][task_id] = {"aggregate_across_5_faults": agg_task, "per_fault": per_fault}

    assert global_max_param_delta == 0.0
    report["verified_global_max_abs_param_delta"] = 0.0
    report["wall_time_sec"] = round(float(time.perf_counter() - t0), 2)
    out_path = results_root / "zero_grad_fault_adaptation.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    import shutil

    shutil.rmtree(part_dir, ignore_errors=True)
    print(f"[Study B Parallel] Saved complete zero-grad report -> {out_path}", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Three-System ECC Decision-Intelligence Proofs")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=[
            "smoke",
            "train_single",
            "summarize_study_a",
            "run_study_b",
            "run_study_b_parallel",
            "study_b_worker",
            "run_all",
        ],
    )
    parser.add_argument("--variant", type=str, default="ecc_adaptive_epistemic")
    parser.add_argument("--task", type=str, default="humanoid")
    parser.add_argument("--fault-idx", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--eval-interval", type=int, default=50_000)
    parser.add_argument("--run-toggle", action="store_true")
    parser.add_argument("--save-ckpt", action="store_true")
    parser.add_argument("--gpus", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--workers-per-gpu", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--results-root", type=str, default=str(PROOF_RESULTS_ROOT))
    args = parser.parse_args()

    res_root = Path(args.results_root)
    vis_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    allowed_tokens = {"2", "3"}
    if not vis_gpus or not set(vis_gpus.split(",")).issubset(allowed_tokens):
        raise PermissionError(
            f"STRICT GPU ISOLATION: CUDA_VISIBLE_DEVICES='{vis_gpus}' must be a non-empty subset of {{'2', '3'}}!"
        )

    if args.mode == "smoke":
        run_smoke_test()
    elif args.mode == "train_single":
        train_ecc_variant(
            task_id=args.task,
            seed=args.seed,
            variant=args.variant,
            budget_steps_override=args.steps,
            eval_interval_override=args.eval_interval,
            run_paired_toggle=args.run_toggle,
            save_checkpoint=args.save_ckpt,
            results_root=res_root,
            verbose=True,
        )
    elif args.mode == "summarize_study_a":
        summarize_study_a(seeds=args.seeds, results_root=res_root)
    elif args.mode == "run_study_b":
        run_study_b(seeds=args.seeds, num_episodes=args.episodes, results_root=res_root)
    elif args.mode == "study_b_worker":
        run_study_b_single_fault_worker(
            task_id=args.task,
            fault_idx=args.fault_idx,
            seeds=args.seeds,
            num_episodes=args.episodes,
            results_root=res_root,
        )
    elif args.mode == "run_study_b_parallel":
        run_study_b_parallel(
            gpus=args.gpus,
            workers_per_gpu=args.workers_per_gpu,
            seeds=args.seeds,
            num_episodes=args.episodes,
            results_root=res_root,
        )
    elif args.mode == "run_all":
        run_parallel_orchestrator(
            gpus=args.gpus,
            workers_per_gpu=args.workers_per_gpu,
            seeds=args.seeds,
            results_root=res_root,
        )


if __name__ == "__main__":
    main()
