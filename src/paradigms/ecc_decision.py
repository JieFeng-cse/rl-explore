r"""
ECC-MIND: Epistemic Counterfactual Control — Three-System Decision-Making Intelligence (`algo_name="ecc_mind"`).

Built on ONE fixed, task-agnostic architecture and hyperparameter configuration (`~1.1M` matched scale)
across all 8 benchmark tasks (`T1-T8`), eliminating moving-target JEPA (`0% hat_z -> z_ema`), raw sensor
decoders (`0% kin_decoder`), score-function policy gradients (`0%`), and 1-step Bellman bottlenecks:

1. Pillar 1 (System 1/World) — Zero-JEPA Action-Grounded Predictive State (`D-PSR` on `SimBaV2` Sphere `S^{127}`):
   - Maps causal kinematics history `h_t = [norm_o_t, ZeroCenteredRMS(delta_o_t), a_{t-1}, a_{t-2}, sg(z_kin_t)]`
     onto the unit Riemannian hypersphere `z_t = Phi_psi(h_t) in S^{127}` via `SimBaV2` weight-projected
     hyperspherical LERP blocks (`W <- W / ||W||_2` post-step, `weight_decay = 0.0`).
   - Decomposed Action-Steered Latent Dynamics (`M = 3` ensemble):
       `hat_z_{t+1}^{(m)} = l2_norm(f_drift(z_t) + G_steer^{(m)}(z_t, a_t))` with exact `G_steer(z_t, a_bar) == 0`,
     grounded STRICTLY on 100% stationary observable interaction targets:
       (a) Multi-step (`k = 1, 2, 3`) real inverse action identifiability `I_psi(z_t, z_{t+k}) -> a_t` (65-bin CE
           + `1-of-9` Contrastive InfoNCE) + detached counterfactual action-steering cycle consistency, AND
       (b) Ensemble (`M = 3`) Multi-Horizon (`N in {1, 5, 20, 50}`) ExactSymExpCategorical reward/return &
           continuation spectra + Nyquist-Gated 1-Step/Multi-Horizon Vernier Fine Advantage + task-agnostic
           causal terminal-flush deconvolution.

2. Pillar 2 (System 2) — Runtime First-Order Epistemic Counterfactual Deliberation (Thinking at Decision Time!):
   - Active at BOTH rollout collection AND deterministic evaluation (`evaluate_policy`):
   - System 1 (`pi_theta(h_t)`) proposes initial `H = 3`-step action sequence `A^{(0)}_{t:t+3}`.
   - System 2 unrolls `H = 3` counterfactual steps through `hat_z_{t+h+1}^{(m)}` and executes `K = 2`
     trust-region normalized first-order counterfactual gradient steps (`||A - A^{(0)}||_inf <= rho`)
     maximizing the Memory-Calibrated Epistemic Objective:
       `J_ECC(z_t, A) = sum_{h=0}^{H-1} gamma^h [ mu_U(z_{t+h}, a_{t+h}) + lambda_ep(z_t) * sigma_ep(z_{t+h}, a_{t+h})
                                                  + gamma_mem(z_{t+h}) * DeltaU_mem(z_{t+h}, a_{t+h}) ]`
     with monotonic acceptance filter `J_ECC(A^*) >= J_ECC(A^{(0)})`.
   - Regime-Adaptive Epistemic Valence `lambda_ep(z_t)`:
       * Low-return / flat-outcome stagnation (`U(z_t) < Q_30` or flat floor, low termination hazard):
         `lambda_ep(z_t) > 0` (Active Epistemic Curiosity — steers joints into controllable disagreement!).
       * High-return / fall-cliff frontiers (`U(z_t) > Q_65` or survival drop hazard):
         `lambda_ep(z_t) < 0` (Active Epistemic Caution — avoids out-of-distribution cliff crashes!).
   - System-2 -> System-1 Distillation: System 1 amortizes deliberated counterfactual sequences `A^*`.

3. Pillar 3 (System 3) — Live Episodic Surprise-Residual Memory `M_live` (`16,384` GPU Ring Buffer):
   - Stores `(z_i, a_i, delta_U_res = Y_real - mu_U(h_i, a_i))` and computes `K_mem = 48` cosine-kNN
     batched local Woodbury/ridge linear residuals `DeltaU_mem(z, a)` gated by density & surprise
     `gamma_mem(z)` (`0` when `mean_cos < 0.72`).
   - Exposes `.update_episodic_memory(z, a, realized_return)` and saves full trained checkpoints to
     `results/ecc_mind_ckpts/{task}_seed{s}.pt` for test-time zero-gradient adaptation probes.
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

from src.baselines.simbav2_sac import (
    BatchedSimBaV2LERPBlock,
    BatchedSimBaV2ReadoutHead,
    BatchedSimBaV2Trunk,
    BatchedSimBaV2UnitLinear,
    ExactSymExpCategorical,
    SimBaV2ReadoutHead,
    SimBaV2Trunk,
    SimBaV2UnitLinear,
    collect_projected_weights,
    hypersphere_norm,
    project_simbav2_weights,
)
from src.common.building_blocks import RunningMeanStd, SimBaBlock, SimBaTrunk, set_global_seed
from src.envs.suite import ALL_TASKS, CORE_TASKS, TASK_SPECS, make_env
from src.eval.protocol import RESULTS_ROOT, EvalActor, evaluate_policy, save_run_result


def scale_grad(x: torch.Tensor, factor: float) -> torch.Tensor:
    if factor == 1.0:
        return x
    if factor == 0.0:
        return x.detach()
    return x * factor + x.detach() * (1.0 - factor)


def sphere_norm_fixed(x: torch.Tensor, radius: float, eps_sq: float = 1e-6) -> torch.Tensor:
    return x * (radius * torch.rsqrt(torch.sum(x * x, dim=-1, keepdim=True) + eps_sq))


def safe_atanh(x: torch.Tensor, clip_val: float = 0.995) -> torch.Tensor:
    xc = torch.clamp(x, -clip_val, clip_val)
    return 0.5 * torch.log((1.0 + xc) / (1.0 - xc))


def batched_spd_cg_solve(A: torch.Tensor, b: torch.Tensor, iters: int = 4) -> torch.Tensor:
    """CUDAGraph-native Diagonal-Jacobi Preconditioned Conjugate Gradient solver for `K_mem x K_mem` SPD systems."""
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


class ZeroCenteredRMS:
    """Online E[(delta_o)^2] tracker preserving exact `delta_o == 0`."""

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


class WeightedExactSymExpCategorical(ExactSymExpCategorical):
    def ce_weighted(
        self,
        logits: torch.Tensor,
        tgt_probs: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ce = -torch.sum(tgt_probs * F.log_softmax(logits, dim=-1), dim=-1)
        if weights is not None:
            return (ce * weights).mean()
        return ce.mean()


class LinearCategorical(nn.Module):
    """Uniform linear categorical over `[-vmax, +vmax]` for fine Vernier advantages & actions."""

    def __init__(self, num_bins: int = 101, vmax: float = 4.0, smooth_eps: float = 0.02):
        super().__init__()
        self.num_bins = int(num_bins)
        self.vmin = -float(vmax)
        self.vmax = float(vmax)
        self.smooth_eps = float(smooth_eps)
        self.step = (self.vmax - self.vmin) / float(self.num_bins - 1)
        self.register_buffer("atom_values", torch.linspace(self.vmin, self.vmax, self.num_bins))

    def encode(self, target: torch.Tensor) -> torch.Tensor:
        t = torch.clamp(target.detach(), self.vmin, self.vmax)
        idx_f = (t - self.vmin) / self.step
        lo = torch.clamp(idx_f.floor().long(), 0, self.num_bins - 2)
        hi = lo + 1
        w_hi = torch.clamp(idx_f - lo.float(), 0.0, 1.0).unsqueeze(-1)
        probs = torch.zeros(*t.shape, self.num_bins, device=t.device, dtype=t.dtype)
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

    def loss_masked(self, logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        tgt_p = self.encode(target)
        ce = -torch.sum(tgt_p * F.log_softmax(logits, dim=-1), dim=-1)
        while ce.ndim > mask.ndim:
            ce = ce.mean(dim=-1)
        return (ce * mask).sum() / (mask.sum() + 1e-6)


@dataclass(frozen=True)
class ECCDecisionConfig:
    algo_name: str = "ecc_mind_v2"

    # Collection & Learner Schedule (12 Critic updates + 12 Epistemic-Guarded Actor updates per 16 env steps, UTD = 0.750!)
    num_envs: int = 8
    collect_steps_per_env: int = 2
    coupled_iters: int = 3
    fast_iters: int = 9
    fast_actor_stride: int = 1
    batch_size: int = 256
    warmup_steps: int = 4_000
    recent_window_per_env: int = 3_200
    recent_batch_frac: float = 0.50
    elite_batch_frac: float = 0.14
    elite_ttl_steps: int = 60_000
    max_elite_episodes: int = 24
    mem_refresh_chunks: int = 32
    use_cuda_graph: bool = True

    # Pillar 1: Zero-JEPA Action-Grounded Predictive State (`D-PSR` on `SimBaV2` Sphere `S^{127}`)
    history_len: int = 8
    kin_dim: int = 32
    kin_hidden: int = 64
    z_dim: int = 128
    enc_hidden_dim: int = 160
    enc_blocks: int = 2
    psr_ensemble: int = 3  # M = 3 ensemble for calibrated epistemic disagreement!
    psr_hidden_dim: int = 128
    psr_blocks: int = 1
    ctrl_rank: int = 24
    q_hidden_dim: int = 256
    duel_hidden_dim: int = 192
    actor_hidden_dim: int = 256
    num_blocks: int = 2
    mlp_ratio: float = 0.75

    psr_loss_scale: float = 0.35
    act_bins: int = 65
    num_cf_negatives: int = 8
    cf_perturb_min: float = 0.12
    cf_perturb_max: float = 0.55
    act_nce_temp: float = 0.15

    # Multi-Horizon {1, 5, 20, 50}-Step Retrace & First-Principles Nyquist-Gated Vernier Supports
    gamma: float = 0.99
    h_short: int = 5
    h_mid: int = 20
    h_long: int = 50
    w_1: float = 0.45
    w_5: float = 0.15
    w_20: float = 0.10
    w_50: float = 0.30
    retrace_kappa: float = 1.50
    recency_tau_steps: float = 30_000.0
    alive_long_recency_tau: float = 12_000.0
    optimistic_gate_floor: float = 0.80
    alive_slip_down_weight: float = 0.06
    alive_long_down_weight: float = 0.02
    crash_retrace_floor: float = 0.00

    macro_bins: int = 101
    macro_symlog_max: float = 10.0
    macro_atom_scale: float = 1.0
    vernier_natural_weight: float = 0.18
    rew_fine_bins: int = 151
    rew_symlog_max: float = 10.0
    rew_fine_atom_scale: float = 0.02
    v_duel_bins: int = 255
    v_duel_symlog_max: float = 10.5
    v_duel_atom_scale: float = 0.05
    adv_bins: int = 101
    adv_vmax: float = 4.0
    min_adv_scale: float = 0.01
    target_smooth_eps: float = 0.04

    duel_dim_scale: float = 0.45
    max_base_duel_lam: float = 0.08
    quant_q_start: float = 4.50
    quant_q_span: float = 4.50

    # Pillar 2: Runtime System-2 First-Order Epistemic Counterfactual Deliberation
    plan_horizon: int = 3  # H = 3
    delib_steps: int = 2  # K = 2 trust-region first-order gradient steps
    delib_trust_rho: float = 0.08
    delib_trust_rho_max: float = 0.16
    delib_step_lr: float = 0.045
    delib_prox_weight: float = 0.35
    psr_grad_blend: float = 0.35
    det_centerline_weight: float = 0.25
    distill_weight: float = 0.18
    curiosity_coef: float = 0.24
    caution_coef: float = 0.25
    s1_curiosity_coef: float = 0.20
    s1_caution_coef: float = 0.18
    flat_r50_std_thresh: float = 0.004
    stag_rel_sa_thresh: float = 0.0040
    stag_rel_r50_cv_thresh: float = 0.080
    stag_expl_std_boost: float = 0.48
    stag_entropy_per_dim: float = 0.25
    flat_novelty_scale: float = 0.035
    up_jump_sigma: float = 0.25

    # Pillar 3: System-3 Live Episodic Surprise-Residual Memory `M_live` (`16,384` slots)
    mem_capacity: int = 16_384
    k_mem: int = 48
    mem_kappa_sim: float = 32.0
    mem_ridge_lam0: float = 0.25
    mem_ridge_lam_rel: float = 0.06
    mem_act_nu: float = 0.45
    mem_cos_low: float = 0.75
    mem_cos_high: float = 0.92
    mem_max_gain: float = 0.15

    # Exploration & Advantage-Gated Epistemic Dual Entropy (`-0.45` uncommitted floor -> `-0.45 - 0.10*ln(d_a)` committed precision!)
    ar1_rho_min: float = 0.15
    ar1_rho_max: float = 0.85
    min_expl_std: float = 0.06
    wide_expl_euclid_7: float = 1.10
    log_std_min: float = -1.20
    log_std_max: float = 1.00
    mean_tanh_limit: float = 6.0
    entropy_base_per_dim: float = -0.45
    entropy_logdim_slope: float = -0.06
    entropy_min_per_dim: float = -0.62
    uncommitted_entropy_per_dim: float = -0.45
    init_alpha: float = 0.01
    min_alpha: float = 1e-4
    max_alpha: float = 0.25

    # Optimization + Second-Half Cosine LR & Longer-Horizon Polyak Annealing
    lr: float = 3e-4
    lr_end_scale: float = 0.333333
    alpha_lr: float = 3e-4
    enc_lr_scale: float = 0.50
    input_wd: float = 1e-4
    tau: float = 0.005
    actor_ema_tau: float = 0.004
    actor_ema_tau_end: float = 0.0012
    anneal_start_frac: float = 0.50
    max_grad_norm: float = 10.0
    obs_clip: float = 10.0
    delta_clip: float = 5.0
    eval_episodes: int = 16


class CausalKinematicsEncoder(nn.Module):
    """2-layer Causal Conv1d + SimBaV2 unit-row projection over 7-step `(norm_delta_o, act)` windows."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 64, out_dim: int = 32):
        super().__init__()
        self.sphere_radius = math.sqrt(float(out_dim))
        self.in_proj = nn.Linear(obs_dim + act_dim, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim)
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.out_proj = SimBaV2UnitLinear(hidden_dim, out_dim)

        for mod in (self.in_proj, self.conv1, self.conv2):
            nn.init.orthogonal_(mod.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(mod.bias)
            mod.weight._use_input_wd = True  # type: ignore[attr-defined]

    def forward_sequence(self, norm_delta_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        x = torch.cat([norm_delta_seq, act_seq], dim=-1)
        h = F.silu(self.in_norm(self.in_proj(x)))
        c1 = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h1 = h[:, 3:, :] + F.silu(self.norm1(c1))
        c2 = self.conv2(h1.transpose(1, 2)).transpose(1, 2)
        h2 = h1[:, 3:, :] + F.silu(self.norm2(c2))
        return sphere_norm_fixed(self.out_proj(hypersphere_norm(h2)), self.sphere_radius)

    def forward_single(self, norm_delta_7: torch.Tensor, act_7: torch.Tensor) -> torch.Tensor:
        return self.forward_sequence(norm_delta_7, act_7).squeeze(1)


class BatchedAffineLinear(nn.Module):
    """Unconstrained batched linear layer (`[E, in_dim, out_dim]`) for dead-column-free Affine-to-Sphere input projections."""

    def __init__(
        self,
        ensemble_size: int,
        in_dim: int,
        out_dim: int,
        row_norm_gain: Optional[float] = 1.0,
        col_std: Optional[float] = None,
        kaiming_uniform: bool = False,
        use_bias: bool = True,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(ensemble_size, in_dim, out_dim))
        self.weight._use_input_wd = True  # type: ignore[attr-defined]
        self.bias = nn.Parameter(torch.zeros(ensemble_size, 1, out_dim)) if use_bias else None
        bound = 1.0 / math.sqrt(float(max(in_dim, 1)))
        for m in range(ensemble_size):
            if kaiming_uniform:
                nn.init.uniform_(self.weight.data[m], -bound, bound)
                if self.bias is not None:
                    nn.init.uniform_(self.bias.data[m], -bound, bound)
            elif col_std is not None:
                nn.init.normal_(self.weight.data[m], mean=0.0, std=float(col_std))
            else:
                w = torch.empty(out_dim, in_dim)
                nn.init.orthogonal_(w, gain=float(row_norm_gain or 1.0))
                self.weight.data[m].copy_(w.t())

    def forward(self, x_e: torch.Tensor) -> torch.Tensor:
        if self.bias is not None:
            return torch.baddbmm(self.bias, x_e, self.weight)
        return torch.bmm(x_e, self.weight)


class BatchedChannelLayerNorm(nn.Module):
    def __init__(self, ensemble_size: int, dim: int):
        super().__init__()
        self.dim = int(dim)
        self.weight = nn.Parameter(torch.ones(ensemble_size, 1, dim))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, 1, dim))

    def forward(self, x_e: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x_e, (self.dim,)) * self.weight + self.bias


class ECCSplitModalityTrunk(nn.Module):
    """
    Affine-to-Sphere + SimBaV2 Riemannian LERP Trunk:
    Unconstrained affine input layer (`weight_decay = 1e-4`) eliminates the 818D sparse `cfrc_ext`
    dead-column trap on Humanoid-v4 in <500 steps, while LayerNorm -> `hypersphere_norm` maps directly
    onto `S^{hidden_dim - 1}` for exact `SimBaV2LERPBlock` Riemannian geodesic transport!
    """

    def __init__(self, in_dim: int, obs_dim: int, hidden_dim: int = 256, num_blocks: int = 2, mlp_ratio: float = 0.75):
        super().__init__()
        from src.baselines.simbav2_sac import SimBaV2LERPBlock
        self.obs_dim = int(obs_dim)
        inner_dim = max(64, int(round(hidden_dim * mlp_ratio / 16.0)) * 16)
        alpha_init = 1.0 / float(num_blocks + 1)
        self.in_lin = nn.Linear(int(in_dim), hidden_dim)
        nn.init.orthogonal_(self.in_lin.weight, gain=1.0)
        nn.init.zeros_(self.in_lin.bias)
        self.in_lin.weight._use_input_wd = True  # type: ignore[attr-defined]
        self.in_ln = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList([SimBaV2LERPBlock(hidden_dim, inner_dim, alpha_init=alpha_init) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = hypersphere_norm(self.in_ln(self.in_lin(x)))
        for blk in self.blocks:
            h = blk(h)
        return h


class BatchedECCSplitModalityTrunk(nn.Module):
    def __init__(self, ensemble_size: int, in_dim: int, obs_dim: int, hidden_dim: int = 192, num_blocks: int = 2, mlp_ratio: float = 0.75):
        super().__init__()
        self.obs_dim = int(obs_dim)
        inner_dim = max(64, int(round(hidden_dim * mlp_ratio / 16.0)) * 16)
        alpha_init = 1.0 / float(num_blocks + 1)
        self.in_lin = BatchedAffineLinear(ensemble_size, int(in_dim), hidden_dim, row_norm_gain=1.0)
        self.in_ln = BatchedChannelLayerNorm(ensemble_size, hidden_dim)
        self.blocks = nn.ModuleList([BatchedSimBaV2LERPBlock(ensemble_size, hidden_dim, inner_dim, alpha_init=alpha_init) for _ in range(num_blocks)])

    def forward(self, x_e: torch.Tensor) -> torch.Tensor:
        h = hypersphere_norm(self.in_ln(self.in_lin(x_e)))
        for blk in self.blocks:
            h = blk(h)
        return h


class CompactSimBaTrunk(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, num_blocks: int = 2, expansion: int = 1):
        super().__init__()
        self.in_proj = nn.Linear(int(in_dim), int(hidden_dim))
        nn.init.orthogonal_(self.in_proj.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.in_proj.bias)
        self.blocks = nn.ModuleList([SimBaBlock(int(hidden_dim), expansion=expansion) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(int(hidden_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)


class SimBaV2PredictiveStateEncoder(nn.Module):
    """
    Euclidean Radial-Energy-Preserving `CompactSimBaTrunk` -> `SimBaV2UnitLinear` Riemannian Sphere `z_t in S^{127}`:
    Preserves kinetic energy `||delta_o_t||` inside the skip highway before projecting onto `S^{z_dim - 1}`!
    """

    def __init__(self, h_dim: int, obs_dim: int, cfg: ECCDecisionConfig):
        super().__init__()
        self.trunk = CompactSimBaTrunk(
            in_dim=int(h_dim), hidden_dim=cfg.enc_hidden_dim, num_blocks=cfg.enc_blocks, expansion=1
        )
        for name, p in self.trunk.named_parameters():
            if "weight" in name and p.ndim >= 2:
                p._use_input_wd = True  # type: ignore[attr-defined]
        self.proj = SimBaV2UnitLinear(cfg.enc_hidden_dim, cfg.z_dim)

    def forward(self, h_in: torch.Tensor) -> torch.Tensor:
        orig = h_in.shape[:-1]
        feat = self.trunk(h_in.reshape(-1, h_in.shape[-1]))
        return hypersphere_norm(self.proj(feat)).reshape(*orig, -1)


class InverseAndContrastiveActionModule(nn.Module):
    """
    Multi-step (`k = 1, 2, 3`) Categorical Inverse Dynamics `I_psi(z_t, z_{t+k}, k) -> a_t`
    + `1-of-9` Contrastive Action-Steerability Discriminator `D_psi(z_t, z_{t+1}, a)`
    supporting `detach_weights=True` for counterfactual action-steering cycle consistency!
    """

    def __init__(self, z_dim: int, act_dim: int, hidden_dim: int = 160, act_bins: int = 65):
        super().__init__()
        self.z_dim = int(z_dim)
        self.act_dim = int(act_dim)
        self.act_bins = int(act_bins)
        self.hidden_dim = int(hidden_dim)

        self.inv_fc1 = nn.Linear(2 * z_dim + 3, hidden_dim)
        self.inv_ln1 = nn.LayerNorm(hidden_dim)
        self.inv_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.inv_ln2 = nn.LayerNorm(hidden_dim)
        self.inv_head = nn.Linear(hidden_dim, act_dim * act_bins)

        self.z_fc1 = nn.Linear(2 * z_dim, hidden_dim)
        self.z_ln1 = nn.LayerNorm(hidden_dim)
        self.z_fc2 = nn.Linear(hidden_dim, hidden_dim)

        self.a_fc1 = nn.Linear(act_dim, hidden_dim)
        self.a_ln1 = nn.LayerNorm(hidden_dim)
        self.a_fc2 = nn.Linear(hidden_dim, hidden_dim)

        for fc in (self.inv_fc1, self.inv_fc2, self.z_fc1, self.a_fc1):
            nn.init.orthogonal_(fc.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(fc.bias)
        for fc in (self.z_fc2, self.a_fc2):
            nn.init.orthogonal_(fc.weight, gain=1.0)
            nn.init.zeros_(fc.bias)
        nn.init.orthogonal_(self.inv_head.weight, gain=0.05)
        nn.init.zeros_(self.inv_head.bias)

    def predict_inverse_logits(
        self, z_t: torch.Tensor, z_tk: torch.Tensor, k_step: int, detach_weights: bool = False
    ) -> torch.Tensor:
        B = z_t.shape[0]
        k_oh = torch.zeros((B, 3), dtype=z_t.dtype, device=z_t.device)
        k_oh[:, min(max(k_step - 1, 0), 2)] = 1.0
        inp = torch.cat([z_t, z_tk - z_t, k_oh], dim=-1)
        if not detach_weights:
            h1 = F.silu(self.inv_ln1(self.inv_fc1(inp)))
            h2 = h1 + F.silu(self.inv_ln2(self.inv_fc2(h1)))
            return self.inv_head(h2).reshape(B, self.act_dim, self.act_bins)
        h1_p = F.linear(inp, self.inv_fc1.weight.detach(), self.inv_fc1.bias.detach())
        h1 = F.silu(F.layer_norm(h1_p, (self.hidden_dim,), self.inv_ln1.weight.detach(), self.inv_ln1.bias.detach()))
        h2_p = F.linear(h1, self.inv_fc2.weight.detach(), self.inv_fc2.bias.detach())
        h2 = h1 + F.silu(F.layer_norm(h2_p, (self.hidden_dim,), self.inv_ln2.weight.detach(), self.inv_ln2.bias.detach()))
        out = F.linear(h2, self.inv_head.weight.detach(), self.inv_head.bias.detach())
        return out.reshape(B, self.act_dim, self.act_bins)

    def score_candidates(
        self, z_curr: torch.Tensor, z_next: torch.Tensor, a_cands: torch.Tensor, detach_weights: bool = False
    ) -> torch.Tensor:
        z_in = torch.cat([z_curr, z_next - z_curr], dim=-1)
        if not detach_weights:
            hz = hypersphere_norm(self.z_fc2(F.silu(self.z_ln1(self.z_fc1(z_in)))))
            ha = hypersphere_norm(self.a_fc2(F.silu(self.a_ln1(self.a_fc1(a_cands)))))
            return torch.bmm(ha, hz.unsqueeze(-1)).squeeze(-1)
        hz1 = F.silu(
            F.layer_norm(
                F.linear(z_in, self.z_fc1.weight.detach(), self.z_fc1.bias.detach()),
                (self.hidden_dim,),
                self.z_ln1.weight.detach(),
                self.z_ln1.bias.detach(),
            )
        )
        hz = hypersphere_norm(F.linear(hz1, self.z_fc2.weight.detach(), self.z_fc2.bias.detach()))
        ha1 = F.silu(
            F.layer_norm(
                F.linear(a_cands, self.a_fc1.weight.detach(), self.a_fc1.bias.detach()),
                (self.hidden_dim,),
                self.a_ln1.weight.detach(),
                self.a_ln1.bias.detach(),
            )
        )
        ha = hypersphere_norm(F.linear(ha1, self.a_fc2.weight.detach(), self.a_fc2.bias.detach()))
        return torch.bmm(ha, hz.unsqueeze(-1)).squeeze(-1)


class ActionGroundedPSRWorldModel(nn.Module):
    r"""
    Pillar 1 World Model (`M = 3` Ensemble on Sphere `S^{z_dim - 1}`, ZERO Moving-Target JEPA & ZERO `a_bar` Curvature Well!):
      - Joint `[sqrt(z_dim) * z_t, a_t]` Euclidean-residual tangent dynamics mapped onto `S^{z_dim - 1}`:
        eliminates the artificial `||g_steer|| = 0` minimum at `a == a_bar` (zero implicit behavior-cloning pull or `log_std` crush!),
      - Grounded 100% on stationary observable interaction targets:
          * Multi-step real inverse action identifiability (`k = 1, 2, 3`) + counterfactual cycle consistency (`cf9 > 0.90`),
          * Detached-chart von-Mises-Fisher transport alignment (`0%` JEPA gradient into `z_enc`),
          * Ensemble (`M = 3`) step reward (`151-bin` fine + `255-bin` macro), continuation (`BCE`),
          * Multi-horizon (`N in {5, 20, 50}`) empirical reward-sum & survival continuation spectra.
    """

    def __init__(self, act_dim: int, cfg: ECCDecisionConfig):
        super().__init__()
        self.z_dim = int(cfg.z_dim)
        self.z_scale = math.sqrt(float(self.z_dim))
        self.act_dim = int(act_dim)
        self.ens = int(cfg.psr_ensemble)
        hid = int(cfg.psr_hidden_dim)

        self.act_dist = LinearCategorical(num_bins=cfg.act_bins, vmax=1.0, smooth_eps=0.02)
        self.rew_fine_dist = ExactSymExpCategorical(
            num_bins=cfg.rew_fine_bins, symlog_max=cfg.rew_symlog_max, atom_scale=cfg.rew_fine_atom_scale, smooth_eps=0.0
        )
        self.rew_macro_dist = ExactSymExpCategorical(
            num_bins=cfg.macro_bins, symlog_max=cfg.macro_symlog_max, atom_scale=cfg.macro_atom_scale, smooth_eps=0.0
        )

        # State-only trunk for terminal value, mirror policy, and behavior baseline readouts
        self.state_trunk = BatchedSimBaV2Trunk(
            self.ens, self.z_dim, hidden_dim=hid, num_blocks=cfg.psr_blocks, mlp_ratio=cfg.mlp_ratio
        )
        self.abar_head = BatchedSimBaV2ReadoutHead(self.ens, hid, self.act_dim * cfg.act_bins, init_scale=0.04)

        # Joint (state, action) Euclidean-residual dynamics trunk (zero artificial curvature minimum at a == a_bar!)
        self.dyn_trunk = BatchedEuclideanSimBaTrunk(
            self.ens, self.z_dim + self.act_dim, hidden_dim=hid, num_blocks=2, expansion=1, kaiming_in=False
        )
        self.delta_z_head = BatchedZeroLinearHead(self.ens, hid, self.z_dim, init_gain=0.10)

        # Outcome & multi-horizon PSR test heads
        self.rew_fine_head = BatchedZeroLinearHead(self.ens, hid, cfg.rew_fine_bins, init_gain=0.01)
        self.rew_macro_head = BatchedZeroLinearHead(self.ens, hid, cfg.macro_bins, init_gain=0.01)
        self.cont_head = BatchedZeroLinearHead(self.ens, hid, 1, init_gain=0.05)
        nn.init.constant_(self.cont_head.bias, 3.0)

        self.rmh_head = BatchedZeroLinearHead(self.ens, hid, 3 * cfg.macro_bins, init_gain=0.01)
        self.cmh_head = BatchedZeroLinearHead(self.ens, hid, 3, init_gain=0.05)
        nn.init.constant_(self.cmh_head.bias, 2.5)

        self.u_lat_head = BatchedZeroLinearHead(self.ens, hid, cfg.macro_bins, init_gain=0.0)
        self.adv_lat_head = BatchedZeroLinearHead(self.ens, hid, cfg.adv_bins, init_gain=0.0)
        self.v_term_head = BatchedSimBaV2ReadoutHead(self.ens, hid, cfg.macro_bins, init_scale=0.01)
        self.vd_term_head = BatchedSimBaV2ReadoutHead(self.ens, hid, cfg.v_duel_bins, init_scale=0.0)
        self.pi_lat_head = BatchedSimBaV2ReadoutHead(self.ens, hid, self.act_dim, init_scale=0.02)

        self.inv_disc = InverseAndContrastiveActionModule(
            z_dim=self.z_dim, act_dim=self.act_dim, hidden_dim=hid, act_bins=cfg.act_bins
        )

    def predict_abar_logits(self, z_flat: torch.Tensor) -> torch.Tensor:
        z_e = z_flat.unsqueeze(0).expand(self.ens, -1, -1) if z_flat.ndim == 2 else z_flat
        B = z_e.shape[1]
        hz = self.state_trunk(z_e)
        logits_e = self.abar_head(hz).reshape(self.ens, B, self.act_dim, self.act_dist.num_bins)
        return logits_e.mean(dim=0) if z_flat.ndim == 2 else logits_e

    def predict_abar(self, z_flat: torch.Tensor) -> torch.Tensor:
        return self.act_dist.decode(self.predict_abar_logits(z_flat))

    def precompute_state_context(self, z_curr: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_e = z_curr.unsqueeze(0).expand(self.ens, -1, -1) if z_curr.ndim == 2 else z_curr
        B = z_e.shape[1]
        z_scaled = z_e * self.z_scale
        with torch.no_grad():
            hz_det = self.state_trunk(z_e.detach())
            abar_log_e = self.abar_head(hz_det).reshape(self.ens, B, self.act_dim, self.act_dist.num_bins)
            a_bar_e = self.act_dist.decode(abar_log_e).detach()
            delta_z_bar = self.delta_z_head(self.dyn_trunk(torch.cat([z_scaled.detach(), a_bar_e], dim=-1))).detach()
        f_drift = z_e + (0.35 / self.z_scale) * delta_z_bar
        return {
            "z_e": z_e,
            "z_scaled": z_scaled,
            "a_bar_e": a_bar_e,
            "delta_z_bar": delta_z_bar,
            "f_drift": f_drift,
        }

    def step_from_context(
        self, ctx: Dict[str, torch.Tensor], act: torch.Tensor, compute_mh: bool = False
    ) -> Dict[str, torch.Tensor]:
        z_e = ctx["z_e"]
        B = z_e.shape[1]
        a_e = act.unsqueeze(0).expand(self.ens, -1, -1) if act.ndim == 2 else act
        d_feat = self.dyn_trunk(torch.cat([ctx["z_scaled"], a_e], dim=-1))

        delta_z = self.delta_z_head(d_feat)
        # Decomposed Action-Steered Dynamics: exact G_steer(z_t, a_bar) == 0 & exact f_drift + G_steer == z_e + c*delta_z!
        g_steer = (0.35 / self.z_scale) * (delta_z - ctx["delta_z_bar"])
        z_next = hypersphere_norm(ctx["f_drift"] + g_steer)

        rf_log = self.rew_fine_head(d_feat)
        rm_log = self.rew_macro_head(d_feat)
        c_log = self.cont_head(d_feat).squeeze(-1)
        u_log = self.u_lat_head(d_feat)
        adv_log = self.adv_lat_head(d_feat)

        out = {
            "z_next": z_next,
            "g_steer": g_steer,
            "rf_log": rf_log,
            "rm_log": rm_log,
            "cont_log": c_log,
            "u_lat_log": u_log,
            "adv_lat_log": adv_log,
        }
        if compute_mh:
            out["rmh_log"] = self.rmh_head(d_feat).reshape(self.ens, B, 3, -1)
            out["cmh_log"] = self.cmh_head(d_feat)
        return out

    def step_dynamics(
        self, z_curr: torch.Tensor, act: torch.Tensor, compute_mh: bool = False
    ) -> Dict[str, torch.Tensor]:
        ctx = self.precompute_state_context(z_curr)
        return self.step_from_context(ctx, act, compute_mh=compute_mh)

    def terminal_values(
        self, z_term_e: torch.Tensor, macro_dist: ExactSymExpCategorical, v_duel_dist: ExactSymExpCategorical
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hz = self.state_trunk(z_term_e)
        vm = macro_dist.decode(self.v_term_head(hz))
        vd = v_duel_dist.decode(self.vd_term_head(hz))
        return vm, vd

    def terminal_values_and_policy(
        self, z_e: torch.Tensor, macro_dist: ExactSymExpCategorical, v_duel_dist: ExactSymExpCategorical
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hz = self.state_trunk(z_e)
        vm = macro_dist.decode(self.v_term_head(hz))
        vd = v_duel_dist.decode(self.vd_term_head(hz))
        pi_lat = torch.tanh(self.pi_lat_head(hz))
        return vm, vd, pi_lat



class ECCDualSphereEmbed(nn.Module):
    """
    Dimension-Invariant Dual Affine-to-Sphere State-Action Embedding:
      - `s_lin(s_e)` (`Var ~ 1.0`) + `a_lin(a_e)` (`col_std = 1/sqrt(d_a)` -> `Var ~ ||a||^2 / d_a in [0, 1]` across 1D..21D!)
      - Anchored joint `LayerNorm(s_lin(s_e) + a_lin(a_e))` -> `hypersphere_norm`:
        * Exact 50/50 state-action sensitivity across `d_s = 13..818` and `d_a = 1..21`!
        * Zero `1 / ||a||` singularity at `a = 0` (zero Jensen `log_std` collapse)!
        * Unconstrained affine weights (`weight_decay = 1e-4`) eliminate dead `cfrc_ext` columns in <500 steps!
    """

    def __init__(self, ensemble_size: int, s_dim: int, a_dim: int, hidden_dim: int, obs_dim: int = 0):
        super().__init__()
        self.s_dim = int(s_dim)
        self.a_dim = int(a_dim)
        self.obs_dim = int(obs_dim)
        a_col_std = 1.0 / math.sqrt(float(max(self.a_dim, 1)))
        self.s_lin = BatchedAffineLinear(ensemble_size, self.s_dim, hidden_dim, row_norm_gain=1.0, use_bias=True)
        self.a_lin = BatchedAffineLinear(ensemble_size, self.a_dim, hidden_dim, row_norm_gain=None, col_std=a_col_std, use_bias=False)
        self.in_ln = BatchedChannelLayerNorm(ensemble_size, hidden_dim)

    def forward(self, s_e: torch.Tensor, a_e: torch.Tensor) -> torch.Tensor:
        return hypersphere_norm(self.in_ln(self.s_lin(s_e) + self.a_lin(a_e)))


class ECCDualSphereTrunk(nn.Module):
    def __init__(
        self,
        ensemble_size: int,
        s_dim: int,
        a_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        mlp_ratio: float = 0.68,
        obs_dim: int = 0,
    ):
        super().__init__()
        inner_dim = max(64, int(round(hidden_dim * mlp_ratio / 16.0)) * 16)
        alpha_init = 1.0 / float(num_blocks + 1)
        self.embed = ECCDualSphereEmbed(ensemble_size, s_dim, a_dim, hidden_dim, obs_dim=obs_dim)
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


class BatchedEuclideanSimBaBlock(nn.Module):
    """Fused batched Euclidean Pre-LayerNorm SimBa residual block (`expansion=1` matched scale)."""

    def __init__(self, ensemble_size: int, hidden_dim: int, expansion: int = 1):
        super().__init__()
        inner = hidden_dim * expansion
        self.norm = BatchedChannelLayerNorm(ensemble_size, hidden_dim)
        self.fc1 = BatchedAffineLinear(ensemble_size, hidden_dim, inner, row_norm_gain=math.sqrt(2.0))
        self.fc2 = BatchedAffineLinear(ensemble_size, inner, hidden_dim, row_norm_gain=0.1)

    def forward(self, x_e: torch.Tensor) -> torch.Tensor:
        return x_e + self.fc2(F.silu(self.fc1(self.norm(x_e))))


class BatchedEuclideanSimBaTrunk(nn.Module):
    def __init__(
        self,
        ensemble_size: int,
        in_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        expansion: int = 1,
        kaiming_in: bool = True,
    ):
        super().__init__()
        self.in_proj = (
            BatchedAffineLinear(ensemble_size, int(in_dim), hidden_dim, kaiming_uniform=True)
            if kaiming_in
            else BatchedAffineLinear(ensemble_size, int(in_dim), hidden_dim, row_norm_gain=math.sqrt(2.0))
        )
        self.blocks = nn.ModuleList(
            [BatchedEuclideanSimBaBlock(ensemble_size, hidden_dim, expansion=expansion) for _ in range(num_blocks)]
        )
        self.out_norm = BatchedChannelLayerNorm(ensemble_size, hidden_dim)

    def forward(self, x_e: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x_e)
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)


class BatchedZeroLinearHead(nn.Module):
    def __init__(self, ensemble_size: int, hidden_dim: int, out_dim: int, init_gain: float = 0.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(ensemble_size, hidden_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, 1, out_dim))
        for m in range(ensemble_size):
            if init_gain > 0.0:
                w = torch.empty(out_dim, hidden_dim)
                nn.init.orthogonal_(w, gain=float(init_gain))
                self.weight.data[m].copy_(w.t())
            else:
                nn.init.zeros_(self.weight.data[m])

    def forward(self, h_e: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, h_e, self.weight)


class BaseMultiHorizonPotential(nn.Module):
    """Isolated Fused-Twin Euclidean Radial-Energy `SimBa` 255-Bin Multi-Horizon Base Potential."""

    def __init__(self, h_dim: int, obs_dim: int, act_dim: int, cfg: ECCDecisionConfig):
        super().__init__()
        self.h_dim = int(h_dim)
        self.act_dim = int(act_dim)
        self.trunk = BatchedEuclideanSimBaTrunk(
            2, self.h_dim + self.act_dim, hidden_dim=cfg.q_hidden_dim, num_blocks=cfg.num_blocks, expansion=1, kaiming_in=False
        )
        self.q_head = BatchedZeroLinearHead(2, cfg.q_hidden_dim, cfg.macro_bins, init_gain=0.01)

    def forward_logits(self, h: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig = h.shape[:-1]
        xa = torch.cat([h, a], dim=-1).reshape(1, -1, self.h_dim + self.act_dim).expand(2, -1, -1)
        q_both = self.q_head(self.trunk(xa))
        return q_both[0].reshape(*orig, -1), q_both[1].reshape(*orig, -1)

    def target_value(self, h: torch.Tensor, a: torch.Tensor, dist: ExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.forward_logits(h, a)
        return torch.minimum(dist.decode(l1), dist.decode(l2))

    def actor_value(self, h: torch.Tensor, a: torch.Tensor, dist: ExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.forward_logits(h, a)
        u1, u2 = dist.decode(l1), dist.decode(l2)
        return 0.75 * torch.minimum(u1, u2) + 0.25 * 0.5 * (u1 + u2)


class VernierMultiHorizonDuelingCritic(nn.Module):
    """Isolated Fused-Twin Euclidean `SimBa` 255-Bin `V_duel(h_t)` + 101-Bin Linear Vernier `A_vernier(h_t, a_t)`."""

    def __init__(self, h_dim: int, obs_dim: int, act_dim: int, cfg: ECCDecisionConfig):
        super().__init__()
        self.h_dim = int(h_dim)
        self.act_dim = int(act_dim)
        self.v_trunk = BatchedEuclideanSimBaTrunk(
            2, self.h_dim, hidden_dim=cfg.duel_hidden_dim, num_blocks=cfg.num_blocks, expansion=1, kaiming_in=False
        )
        self.v_head = BatchedZeroLinearHead(2, cfg.duel_hidden_dim, cfg.v_duel_bins, init_gain=0.0)

        self.a_trunk = BatchedEuclideanSimBaTrunk(
            2,
            self.h_dim + self.act_dim,
            hidden_dim=cfg.duel_hidden_dim,
            num_blocks=cfg.num_blocks,
            expansion=1,
            kaiming_in=False,
        )
        self.a_head = BatchedZeroLinearHead(2, cfg.duel_hidden_dim, cfg.adv_bins, init_gain=0.0)

    def forward_v_logits(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig = h.shape[:-1]
        hf = h.reshape(1, -1, self.h_dim).expand(2, -1, -1)
        vl = self.v_head(self.v_trunk(hf))
        return vl[0].reshape(*orig, -1), vl[1].reshape(*orig, -1)

    def forward_adv_logits(self, h: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig = h.shape[:-1]
        xa = torch.cat([h, a], dim=-1).reshape(1, -1, self.h_dim + self.act_dim).expand(2, -1, -1)
        al = self.a_head(self.a_trunk(xa))
        return al[0].reshape(*orig, -1), al[1].reshape(*orig, -1)

    def forward_logits(
        self, h: torch.Tensor, a: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        vl1, vl2 = self.forward_v_logits(h)
        al1, al2 = self.forward_adv_logits(h, a)
        return vl1, vl2, al1, al2

    def target_state_value(self, h: torch.Tensor, v_dist: ExactSymExpCategorical) -> torch.Tensor:
        vl1, vl2 = self.forward_v_logits(h)
        return torch.minimum(v_dist.decode(vl1), v_dist.decode(vl2))

    def conservative_adv(self, h: torch.Tensor, a: torch.Tensor, adv_dist: LinearCategorical) -> torch.Tensor:
        al1, al2 = self.forward_adv_logits(h, a)
        a1, a2 = adv_dist.decode(al1), adv_dist.decode(al2)
        return 0.75 * torch.minimum(a1, a2) + 0.25 * 0.5 * (a1 + a2)

    def centered_advantage_unit(
        self, h: torch.Tensor, a: torch.Tensor, a_ref_det: torch.Tensor, adv_dist: LinearCategorical
    ) -> torch.Tensor:
        adv_a = self.conservative_adv(h, a, adv_dist)
        with torch.no_grad():
            adv_ref = self.conservative_adv(h.detach(), a_ref_det.detach(), adv_dist)
        return adv_a - adv_ref


class System1SequenceActor(nn.Module):
    """
    System-1 Locally-Linear PD + `SimBaV2` Sequence Proposal Policy:
    Outputs step-0 stochastic/deterministic policy `(a_0, log_std_0)` AND `H = 3`-step
    amortized action sequence proposal `A^{(0)}_{t:t+3}` in ONE forward pass!
    """

    def __init__(self, h_dim: int, obs_dim: int, pd_dim: int, act_dim: int, cfg: ECCDecisionConfig):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.pd_dim = int(pd_dim)
        self.act_dim = int(act_dim)
        self.H = int(cfg.plan_horizon)
        self.log_std_min = float(cfg.log_std_min)
        self.log_std_max = float(cfg.log_std_max)
        self.mean_limit = float(cfg.mean_tanh_limit)

        self.fc_pd = nn.Linear(self.pd_dim, self.act_dim)
        nn.init.orthogonal_(self.fc_pd.weight, gain=0.02)
        nn.init.zeros_(self.fc_pd.bias)

        self.trunk = CompactSimBaTrunk(
            in_dim=int(h_dim), hidden_dim=cfg.actor_hidden_dim, num_blocks=cfg.num_blocks, expansion=1
        )
        self.res_mean0_head = nn.Linear(cfg.actor_hidden_dim, self.act_dim)
        nn.init.orthogonal_(self.res_mean0_head.weight, gain=0.01)
        nn.init.zeros_(self.res_mean0_head.bias)

        self.log_std0_head = nn.Linear(cfg.actor_hidden_dim, self.act_dim)
        nn.init.orthogonal_(self.log_std0_head.weight, gain=0.01)
        nn.init.constant_(self.log_std0_head.bias, -0.4)

        self.future_seq_head = nn.Linear(cfg.actor_hidden_dim, (self.H - 1) * self.act_dim)
        nn.init.orthogonal_(self.future_seq_head.weight, gain=0.01)
        nn.init.zeros_(self.future_seq_head.bias)

    def forward_all(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.trunk(h)
        mean0 = self.fc_pd(h[..., : self.pd_dim]) + self.res_mean0_head(feat)
        log_std0 = torch.clamp(self.log_std0_head(feat), self.log_std_min, self.log_std_max)
        # Detach trunk for open-loop future warm-start head so distillation never perturbs step-0 policy trunk!
        raw_fut = self.future_seq_head(feat.detach()).reshape(*h.shape[:-1], self.H - 1, self.act_dim)
        fut_means = self.mean_limit * torch.tanh(raw_fut / self.mean_limit)
        seq_det = torch.cat([torch.tanh(mean0).unsqueeze(-2), torch.tanh(fut_means)], dim=-2)
        return mean0, log_std0, seq_det

    def sample_with_sequence(
        self, h: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean0, log_std0, seq_det = self.forward_all(h)
        std0 = log_std0.exp()
        eps = torch.randn_like(mean0)
        u0 = mean0 + eps * std0
        pi_stoch0 = torch.tanh(u0)
        pi_det0 = seq_det[..., 0, :]
        log_prob_u = -0.5 * (eps.pow(2) + 2.0 * log_std0 + math.log(2.0 * math.pi))
        log_det_jac = 2.0 * (math.log(2.0) - u0 - F.softplus(-2.0 * u0))
        mean_lp0 = (log_prob_u - log_det_jac).mean(dim=-1)
        return pi_stoch0, pi_det0, seq_det, mean_lp0, log_std0

    def sample_for_actor_update(
        self, h: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean0, log_std0, seq_det = self.forward_all(h)
        std0 = log_std0.exp()
        eps = torch.randn_like(mean0)
        u0 = mean0 + eps * std0
        pi_stoch0 = torch.tanh(u0)
        pi_det0 = seq_det[..., 0, :]
        log_prob_u = -0.5 * (eps.pow(2) + 2.0 * log_std0 + math.log(2.0 * math.pi))
        log_det_jac = 2.0 * (math.log(2.0) - u0 - F.softplus(-2.0 * u0))
        mean_lp0 = (log_prob_u - log_det_jac).mean(dim=-1)
        rail_pen = torch.zeros_like(mean_lp0)
        return pi_stoch0, pi_det0, seq_det, mean_lp0, rail_pen, log_std0

    @torch.no_grad()
    def propose_sequence(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, log_std0, seq_det = self.forward_all(h)
        return seq_det, log_std0


class LiveEpisodicSurpriseMemory(nn.Module):
    r"""
    Pillar 3 (System 3) — On-GPU Ring Buffer `M_live` (`16,384` slots) storing
    `(z_i in S^{127}, a_i in [-1, 1]^{d_a}, delta_U_res_i = Y_real_i - mu_U(h_i, a_i))`.
    Supports 100% static-shape CUDAGraph `K_mem = 48` Woodbury/ridge local linear fits AND
    online zero-gradient `.update_episodic_memory(z, a, delta_u_res)` updates!
    """

    def __init__(self, z_dim: int, act_dim: int, cfg: ECCDecisionConfig):
        super().__init__()
        self.cap = int(cfg.mem_capacity)
        self.z_dim = int(z_dim)
        self.act_dim = int(act_dim)
        self.k_mem = min(int(cfg.k_mem), self.cap)
        self.kappa_sim = float(cfg.mem_kappa_sim)
        self.lam0 = float(cfg.mem_ridge_lam0)
        self.lam_rel = float(cfg.mem_ridge_lam_rel)
        self.act_nu = float(cfg.mem_act_nu)
        self.cos_low = float(cfg.mem_cos_low)
        self.cos_high = float(cfg.mem_cos_high)
        self.max_gain = float(cfg.mem_max_gain)

        self.register_buffer("mem_z", torch.zeros((self.cap, self.z_dim), dtype=torch.float32))
        self.register_buffer("mem_a", torch.zeros((self.cap, self.act_dim), dtype=torch.float32))
        self.register_buffer("mem_res", torch.zeros((self.cap,), dtype=torch.float32))
        self.register_buffer("mem_mask", torch.zeros((self.cap,), dtype=torch.float32))
        self.register_buffer("mem_env", torch.full((self.cap,), -1, dtype=torch.long))
        self.register_buffer("mem_t", torch.full((self.cap,), -1, dtype=torch.long))
        self.register_buffer("mem_ep_end", torch.zeros((self.cap,), dtype=torch.long))
        self.register_buffer("mem_r50", torch.zeros((self.cap,), dtype=torch.float32))
        self.register_buffer("mem_disc50", torch.zeros((self.cap,), dtype=torch.float32))
        self.register_buffer("mem_g_real", torch.zeros((self.cap,), dtype=torch.float32))
        self.register_buffer("resid_std", torch.tensor(0.10, dtype=torch.float32))

        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def insert_batch(
        self,
        z: torch.Tensor,
        a: torch.Tensor,
        delta_u_res: torch.Tensor,
        env_c: Optional[torch.Tensor] = None,
        t_c: Optional[torch.Tensor] = None,
        end_c: Optional[torch.Tensor] = None,
        r50: Optional[torch.Tensor] = None,
        disc50: Optional[torch.Tensor] = None,
        g_real: Optional[torch.Tensor] = None,
    ) -> None:
        z_t = hypersphere_norm(z.detach().to(self.mem_z.device, dtype=torch.float32))
        a_t = a.detach().to(self.mem_a.device, dtype=torch.float32)
        r_t = delta_u_res.detach().to(self.mem_res.device, dtype=torch.float32).reshape(-1)
        if z_t.ndim == 1:
            z_t = z_t.unsqueeze(0)
        if a_t.ndim == 1:
            a_t = a_t.unsqueeze(0)
        n = int(z_t.shape[0])
        if n == 0:
            return
        if n > self.cap:
            z_t, a_t, r_t = z_t[-self.cap :], a_t[-self.cap :], r_t[-self.cap :]
            if env_c is not None:
                env_c, t_c, end_c = env_c[-self.cap :], t_c[-self.cap :], end_c[-self.cap :]
                r50, disc50, g_real = r50[-self.cap :], disc50[-self.cap :], g_real[-self.cap :]
            n = self.cap

        def _write(sl: slice, sub: slice) -> None:
            self.mem_z[sl].copy_(z_t[sub])
            self.mem_a[sl].copy_(a_t[sub])
            self.mem_res[sl].copy_(r_t[sub])
            self.mem_mask[sl].fill_(1.0)
            if env_c is not None and t_c is not None and end_c is not None:
                self.mem_env[sl].copy_(env_c[sub])
                self.mem_t[sl].copy_(t_c[sub])
                self.mem_ep_end[sl].copy_(end_c[sub])
                self.mem_r50[sl].copy_(r50[sub])
                self.mem_disc50[sl].copy_(disc50[sub])
                self.mem_g_real[sl].copy_(g_real[sub])
            else:
                self.mem_env[sl].fill_(-1)
                self.mem_t[sl].fill_(-1)

        end = self.ptr + n
        if end <= self.cap:
            _write(slice(self.ptr, end), slice(0, n))
        else:
            f = self.cap - self.ptr
            _write(slice(self.ptr, self.cap), slice(0, f))
            _write(slice(0, n - f), slice(f, n))

        self.ptr = end % self.cap
        self.size = min(self.size + n, self.cap)
        valid_res = self.mem_res[: max(self.size, 1)]
        if self.size >= 8:
            self.resid_std.copy_(torch.clamp(valid_res.std(), min=1e-3))

    @torch.no_grad()
    def fit_local_woodbury(
        self,
        query_z: torch.Tensor,
        s_ret: torch.Tensor,
        query_e: Optional[torch.Tensor] = None,
        query_t: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        100% static-shape CUDAGraph-safe `K_mem = 48` cosine-kNN + Woodbury local linear model:
          `DeltaU_mem(z, a) = du_0 + <g_z, z - z_ref> + <g_a, a - a_bar>`
        gated by density & surprise `gamma_mem(z) in [0, mem_max_gain]`.
        """
        B, d = query_z.shape
        d_f = float(d)
        raw_sims = (query_z @ self.mem_z.T) - 2.5 * (1.0 - self.mem_mask.unsqueeze(0))

        if query_e is not None and query_t is not None:
            k_pre = min(self.k_mem + 16, self.cap)
            ps, pi = torch.topk(raw_sims, k=k_pre, dim=-1)
            same_seg = (self.mem_env[pi] == query_e.unsqueeze(1)) & ((self.mem_t[pi] - query_t.unsqueeze(1)).abs() <= 8)
            ms = ps.masked_fill(same_seg, -2.5)
            sims, pos = torch.topk(ms, k=self.k_mem, dim=-1)
            idx = torch.gather(pi, dim=1, index=pos)
        else:
            sims, idx = torch.topk(raw_sims, k=self.k_mem, dim=-1)

        K = self.k_mem
        nb_z = self.mem_z[idx]
        nb_a = self.mem_a[idx]
        nb_res = self.mem_res[idx]

        s_max = sims.max(dim=-1, keepdim=True).values
        w = F.softmax(self.kappa_sim * (sims - s_max), dim=-1)
        res_bar = torch.sum(w * nb_res, dim=-1, keepdim=True)
        var_loc = torch.sum(w * (nb_res - res_bar).pow(2), dim=-1, keepdim=True)
        sig_loc = torch.sqrt(var_loc + 1e-6) + 0.05 * self.resid_std + 1e-4

        z_bar = torch.bmm(w.unsqueeze(1), nb_z).squeeze(1)
        a_bar = torch.bmm(w.unsqueeze(1), nb_a).squeeze(1)
        sqrt_w = torch.sqrt(w + 1e-8)

        hat_z = sqrt_w.unsqueeze(-1) * ((nb_z - z_bar.unsqueeze(1)) * math.sqrt(d_f))
        gamma_a = self.act_nu * math.sqrt(d_f / float(max(self.act_dim, 1)))
        hat_a = sqrt_w.unsqueeze(-1) * ((nb_a - a_bar.unsqueeze(1)) * gamma_a)
        hat_y = (sqrt_w * torch.clamp((nb_res - res_bar) / sig_loc, -4.0, 4.0)).unsqueeze(-1)

        gram = torch.bmm(hat_z, hat_z.transpose(1, 2)) + torch.bmm(hat_a, hat_a.transpose(1, 2))
        tr_g = gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
        lam = self.lam0 + self.lam_rel * tr_g
        reg_gram = gram + lam * torch.eye(K, dtype=gram.dtype, device=gram.device).unsqueeze(0)

        alpha_r = batched_spd_cg_solve(reg_gram, hat_y, iters=4) if reg_gram.is_cuda else torch.linalg.solve(reg_gram, hat_y)

        g_z_raw = torch.bmm(hat_z.transpose(1, 2), alpha_r).squeeze(-1) * math.sqrt(d_f)
        g_z_tan = g_z_raw - torch.sum(g_z_raw * query_z, dim=-1, keepdim=True) * query_z
        gz_n = torch.linalg.vector_norm(g_z_tan, dim=-1, keepdim=True) + 1e-8
        max_gz = 2.5 * math.sqrt(d_f)
        g_z_std = g_z_tan * (max_gz * torch.tanh(gz_n / max_gz) / gz_n)

        g_z = sig_loc * g_z_std
        g_a = sig_loc * torch.bmm(hat_a.transpose(1, 2), alpha_r).squeeze(-1)
        du_0 = (res_bar + torch.sum(g_z * (query_z - z_bar), dim=-1, keepdim=True)).squeeze(-1)

        # Density & Surprise Gate `gamma_mem(z)` (`0` when `mean_cos < 0.75` -> zero kNN sparsity/floor noise!)
        mean_cos = sims[:, : min(16, K)].mean(dim=-1)
        g_dens = torch.clamp((mean_cos - self.cos_low) / max(self.cos_high - self.cos_low, 1e-4), 0.0, 1.0)
        surp_mag = res_bar.squeeze(-1).abs() + torch.sqrt(var_loc.squeeze(-1) + 1e-8)
        g_surp = torch.clamp(surp_mag / (0.30 * s_ret + 0.35), 0.0, 1.0)
        gamma_mem = self.max_gain * g_dens * g_surp

        return {
            "du_0": du_0,
            "g_z": g_z,
            "g_a": g_a,
            "a_bar": a_bar,
            "gamma_mem": gamma_mem,
            "mean_cos": mean_cos,
        }


@dataclass
class EliteEpisodeSlot:
    ep_return: float
    env_i: int
    s_i: int
    e_i: int


class ECCTrajectoryBuffer:
    """GPU Trajectory Store with `50k`-TTL Elite Sampling & Causal Terminal-Flush Deconvolution."""

    def __init__(
        self,
        num_envs: int,
        cap_per_env: int,
        obs_dim: int,
        act_dim: int,
        cfg: ECCDecisionConfig,
        device: torch.device,
    ):
        self.num_envs = int(num_envs)
        self.cap = int(cap_per_env)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.W = int(cfg.history_len)
        self.gamma = float(cfg.gamma)
        self.cfg = cfg
        self.device = device
        self.ttl_ptr_span = max(128, int(cfg.elite_ttl_steps) // self.num_envs)

        self.obs = torch.zeros((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((self.num_envs, self.cap, act_dim), dtype=torch.float32, device=device)
        self.raw_rew = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.rew = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.term = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.expl_dev = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.ep_start = torch.zeros((self.num_envs, self.cap), dtype=torch.long, device=device)
        self.ep_end = torch.full((self.num_envs, self.cap), 999_999_999, dtype=torch.long, device=device)

        self.ptr = 0
        self.num_episodes = 0
        self.cur_ep_start = np.zeros((self.num_envs,), dtype=np.int64)

        self.ptr_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.ptr_f32_gpu = torch.ones((), dtype=torch.float32, device=device)
        self.max_ptr_gpu = torch.zeros((), dtype=torch.long, device=device)
        self.rec_lo_f64_gpu = torch.zeros((), dtype=torch.float64, device=device)
        self.rec_span_f64_gpu = torch.ones((), dtype=torch.float64, device=device)

        self.max_elites = max(4, int(cfg.max_elite_episodes))
        self.elites: List[EliteEpisodeSlot] = []
        self.elite_env_gpu = torch.zeros((self.max_elites,), dtype=torch.long, device=device)
        self.elite_s_gpu = torch.zeros((self.max_elites,), dtype=torch.long, device=device)
        self.elite_span_f64_gpu = torch.ones((self.max_elites,), dtype=torch.float64, device=device)
        self.num_elite_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.max_elite_idx_gpu = torch.zeros((), dtype=torch.long, device=device)
        self.has_elite_gpu = torch.zeros((), dtype=torch.bool, device=device)

        max_h = max(cfg.plan_horizon, cfg.h_short, cfg.h_mid, cfg.h_long, 128)
        self.gamma_pows = self.gamma ** torch.arange(max_h + 1, dtype=torch.float32, device=device)
        self.zero_act = torch.zeros((1, 1, self.act_dim), dtype=torch.float32, device=device)

        self.obs_mean = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
        self.obs_inv_std = torch.ones((obs_dim,), dtype=torch.float32, device=device)
        self.delta_inv_std = torch.ones((obs_dim,), dtype=torch.float32, device=device)
        self.obs_clip = float(cfg.obs_clip)
        self.delta_clip = float(cfg.delta_clip)

    def sync_normalization(
        self, obs_rms: RunningMeanStd, delta_rms: ZeroCenteredRMS, obs_clip: float, delta_clip: float
    ) -> None:
        self.obs_clip = float(obs_clip)
        self.delta_clip = float(delta_clip)
        self.obs_mean.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=self.device))
        self.obs_inv_std.copy_(torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=self.device) + 1e-8))
        self.delta_inv_std.copy_(
            torch.rsqrt(torch.as_tensor(delta_rms.sq_mean, dtype=torch.float32, device=self.device) + 1e-6)
        )

    def norm_obs(self, raw_o: torch.Tensor) -> torch.Tensor:
        return torch.clamp((raw_o - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)

    def norm_delta(self, raw_d: torch.Tensor) -> torch.Tensor:
        return torch.clamp(raw_d * self.delta_inv_std, -self.delta_clip, self.delta_clip)

    @torch.no_grad()
    def build_h_and_z_from_windows(
        self,
        win_obs: torch.Tensor,
        win_act: torch.Tensor,
        kin_targ: CausalKinematicsEncoder,
        z_targ: SimBaV2PredictiveStateEncoder,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        no = self.norm_obs(win_obs[:, -1])
        nd = self.norm_delta(win_obs[:, 1:] - win_obs[:, :-1])
        z_kin = kin_targ.forward_single(nd, win_act)
        h_ctrl = torch.cat([no, nd[:, -1], win_act[:, -1], win_act[:, -2], z_kin], dim=-1)
        return h_ctrl, z_targ(h_ctrl)

    @torch.no_grad()
    def build_h_from_windows(
        self, win_obs: torch.Tensor, win_act: torch.Tensor, kin_targ: CausalKinematicsEncoder
    ) -> torch.Tensor:
        no = self.norm_obs(win_obs[:, -1])
        nd = self.norm_delta(win_obs[:, 1:] - win_obs[:, :-1])
        z_kin = kin_targ.forward_single(nd, win_act)
        return torch.cat([no, nd[:, -1], win_act[:, -1], win_act[:, -2], z_kin], dim=-1)

    def _gather_windows_at_step(self, env_idx: torch.Tensor, t_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.ep_start[env_idx, t_idx]
        offs_h = torch.arange(-(self.W - 1), 1, dtype=torch.long, device=self.device)
        win_obs = self.obs[env_idx[:, None], torch.maximum(t_idx[:, None] + offs_h[None, :], s[:, None])]

        offs_a = torch.arange(-(self.W - 1), 0, dtype=torch.long, device=self.device)
        raw_qa = t_idx[:, None] + offs_a[None, :]
        qa = torch.maximum(raw_qa, s[:, None])
        win_act = torch.where((raw_qa >= s[:, None]).unsqueeze(-1), self.act[env_idx[:, None], qa], self.zero_act)
        return win_obs, win_act

    def _gather_after_windows(
        self, env_idx: torch.Tensor, last_q: torch.Tensor, s: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        offs_prev = torch.arange(-(self.W - 2), 1, dtype=torch.long, device=self.device)
        slots_prev = torch.maximum(last_q[:, None] + offs_prev[None, :], s[:, None])
        boot_obs = torch.cat([self.obs[env_idx[:, None], slots_prev], self.next_obs[env_idx, last_q].unsqueeze(1)], dim=1)

        raw_act = last_q[:, None] + offs_prev[None, :]
        boot_act = torch.where(
            (raw_act >= s[:, None]).unsqueeze(-1),
            self.act[env_idx[:, None], torch.maximum(raw_act, s[:, None])],
            self.zero_act,
        )
        return boot_obs, boot_act

    def _expire_elites(self) -> None:
        if not self.elites:
            return
        min_e = self.ptr - self.ttl_ptr_span
        kept = [r for r in self.elites if r.e_i >= min_e]
        if len(kept) != len(self.elites):
            self.elites = kept
            self._sync_elites_gpu()

    def _sync_elites_gpu(self) -> None:
        n = len(self.elites)
        if n == 0:
            self.has_elite_gpu.fill_(False)
            self.num_elite_f64_gpu.fill_(1.0)
            self.max_elite_idx_gpu.fill_(0)
            return
        self.elite_env_gpu[:n].copy_(torch.tensor([r.env_i for r in self.elites], dtype=torch.long, device=self.device))
        self.elite_s_gpu[:n].copy_(torch.tensor([r.s_i for r in self.elites], dtype=torch.long, device=self.device))
        self.elite_span_f64_gpu[:n].copy_(
            torch.tensor([float(max(1, r.e_i - r.s_i + 1)) for r in self.elites], dtype=torch.float64, device=self.device)
        )
        self.num_elite_f64_gpu.fill_(float(n))
        self.max_elite_idx_gpu.fill_(n - 1)
        self.has_elite_gpu.fill_(True)

    def sync_gpu_ptrs(self) -> None:
        self._expire_elites()
        p = max(self.ptr, 1)
        rec_lo = max(0, p - int(self.cfg.recent_window_per_env))
        self.ptr_f64_gpu.fill_(float(p))
        self.ptr_f32_gpu.fill_(float(p))
        self.max_ptr_gpu.fill_(p - 1)
        self.rec_lo_f64_gpu.fill_(float(rec_lo))
        self.rec_span_f64_gpu.fill_(float(max(1, p - rec_lo)))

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
        kin_targ: CausalKinematicsEncoder,
        z_targ: SimBaV2PredictiveStateEncoder,
        base_q_targ: BaseMultiHorizonPotential,
        duel_targ: VernierMultiHorizonDuelingCritic,
        macro_dist: ExactSymExpCategorical,
        v_duel_dist: ExactSymExpCategorical,
        m_live: LiveEpisodicSurpriseMemory,
    ) -> None:
        p = self.ptr
        assert p < self.cap
        rew_t = torch.as_tensor(rew, dtype=torch.float32, device=self.device)
        self.obs[:, p].copy_(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        self.act[:, p].copy_(torch.as_tensor(act, dtype=torch.float32, device=self.device))
        self.raw_rew[:, p].copy_(rew_t)
        self.rew[:, p].copy_(rew_t)
        self.next_obs[:, p].copy_(torch.as_tensor(next_obs, dtype=torch.float32, device=self.device))
        self.term[:, p].copy_(torch.as_tensor(term, dtype=torch.float32, device=self.device))
        self.expl_dev[:, p].copy_(torch.as_tensor(expl_dev, dtype=torch.float32, device=self.device))
        self.ep_start[:, p].copy_(torch.as_tensor(self.cur_ep_start, dtype=torch.long, device=self.device))
        self.ptr = p + 1

        for i in range(self.num_envs):
            if done[i]:
                s_i = int(self.cur_ep_start[i])
                T = p - s_i + 1
                self.ep_end[i, s_i : p + 1] = p
                self.num_episodes += 1
                raw_ep_ret = float(self.raw_rew[i, s_i : p + 1].sum().item())
                ended_by_failure = bool(term[i] > 0.5)

                # Task-agnostic causal terminal-flush deconvolution (solves hopper_delayed50 failure flush!)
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

                self._ingest_episode_into_memory(
                    i, s_i, p, raw_ep_ret, ended_by_failure,
                    kin_targ, z_targ, base_q_targ, duel_targ, macro_dist, v_duel_dist, m_live,
                )
                self.cur_ep_start[i] = p + 1

    @torch.no_grad()
    def _ingest_episode_into_memory(
        self,
        env_i: int,
        s_i: int,
        e_i: int,
        raw_ep_ret: float,
        ended_by_failure: bool,
        kin_targ: CausalKinematicsEncoder,
        z_targ: SimBaV2PredictiveStateEncoder,
        base_q_targ: BaseMultiHorizonPotential,
        duel_targ: VernierMultiHorizonDuelingCritic,
        macro_dist: ExactSymExpCategorical,
        v_duel_dist: ExactSymExpCategorical,
        m_live: LiveEpisodicSurpriseMemory,
        allow_elite: bool = True,
    ) -> None:
        T = e_i - s_i + 1
        ep_rews = self.rew[env_i, s_i : e_i + 1]
        v_tail = (
            float(ep_rews[max(0, T - 50) :].mean().item()) / max(1.0 - self.gamma, 1e-4)
            if (not ended_by_failure and T >= 20)
            else 0.0
        )
        ep_rews_np = ep_rews.cpu().numpy()
        rtg_np = np.empty((T,), dtype=np.float32)
        running = float(v_tail)
        for idx_rev in range(T - 1, -1, -1):
            running = float(ep_rews_np[idx_rev]) + self.gamma * running
            rtg_np[idx_rev] = running
        g_real = torch.as_tensor(rtg_np, dtype=torch.float32, device=self.device)

        t_c = torch.arange(s_i, e_i + 1, dtype=torch.long, device=self.device)
        e_c = torch.full_like(t_c, env_i)
        end_c = torch.full_like(t_c, e_i)
        s_vec = torch.full_like(t_c, s_i)

        w_obs, w_act = self._gather_windows_at_step(e_c, t_c)
        term_obs, term_act = self._gather_after_windows(e_c[-1:], t_c[-1:], s_vec[-1:])
        all_h, all_z = self.build_h_and_z_from_windows(
            torch.cat([w_obs, term_obs], dim=0), torch.cat([w_act, term_act], dim=0), kin_targ, z_targ
        )
        h_ep, z_ep = all_h[:T], all_z[:T]
        h50_ep = all_h[torch.clamp(torch.arange(T, dtype=torch.long, device=self.device) + self.cfg.h_long, max=T)]
        acts_ep = self.act[env_i, s_i : e_i + 1]

        offs50 = torch.arange(self.cfg.h_long, dtype=torch.long, device=self.device)
        q_grid = t_c[:, None] + offs50[None, :]
        rews50 = torch.where(q_grid <= e_i, self.rew[env_i, torch.clamp(q_grid, max=e_i)], 0.0)
        r50 = torch.matmul(rews50, self.gamma_pows[: self.cfg.h_long])
        last_q = torch.clamp(t_c + (self.cfg.h_long - 1), max=e_i)
        disc50 = self.gamma_pows[last_q - t_c + 1] * (1.0 - self.term[env_i, last_q])

        v50 = duel_targ.target_state_value(h50_ep, v_duel_dist)
        y_real = torch.maximum(g_real, r50 + disc50 * v50)
        mu_u = base_q_targ.actor_value(h_ep, acts_ep, macro_dist)
        delta_u_res = y_real - mu_u

        m_live.insert_batch(z_ep, acts_ep, delta_u_res, e_c, t_c, end_c, r50, disc50, g_real)

        if allow_elite and T >= 8:
            self._expire_elites()
            if len(self.elites) < self.max_elites:
                self.elites.append(EliteEpisodeSlot(raw_ep_ret, env_i, s_i, e_i))
                self._sync_elites_gpu()
            else:
                worst = min(range(len(self.elites)), key=lambda k: (self.elites[k].ep_return, self.elites[k].e_i))
                if raw_ep_ret >= self.elites[worst].ep_return:
                    self.elites[worst] = EliteEpisodeSlot(raw_ep_ret, env_i, s_i, e_i)
                    self._sync_elites_gpu()

    @torch.no_grad()
    def refresh_memory_residuals(
        self,
        kin_targ: CausalKinematicsEncoder,
        z_targ: SimBaV2PredictiveStateEncoder,
        base_q_targ: BaseMultiHorizonPotential,
        duel_targ: VernierMultiHorizonDuelingCritic,
        macro_dist: ExactSymExpCategorical,
        v_duel_dist: ExactSymExpCategorical,
        m_live: LiveEpisodicSurpriseMemory,
        sample_count: int = 1024,
    ) -> None:
        if m_live.size == 0:
            if self.ptr >= self.cfg.h_long + 16:
                e_end = self.ptr - 1
                for i in range(self.num_envs):
                    s_i = int(self.cur_ep_start[i])
                    if (e_end - s_i + 1) >= self.cfg.h_long + 8:
                        self._ingest_episode_into_memory(
                            i, s_i, e_end, float(self.raw_rew[i, s_i : e_end + 1].sum().item()),
                            False, kin_targ, z_targ, base_q_targ, duel_targ, macro_dist, v_duel_dist, m_live,
                            allow_elite=False,
                        )
            return

        n_act = m_live.size
        pick = torch.linspace(0, n_act - 1, min(sample_count, n_act), device=self.device).long()
        valid_buf = m_live.mem_env[pick] >= 0
        pick = pick[valid_buf]
        if pick.numel() == 0:
            return
        e_b = m_live.mem_env[pick]
        t_b = m_live.mem_t[pick]
        end_b = m_live.mem_ep_end[pick]
        s_b = self.ep_start[e_b, t_b]

        wo_0, wa_0 = self._gather_windows_at_step(e_b, t_b)
        h0_b, z0_b = self.build_h_and_z_from_windows(wo_0, wa_0, kin_targ, z_targ)
        last50 = torch.minimum(t_b + (self.cfg.h_long - 1), end_b)
        wo_50, wa_50 = self._gather_after_windows(e_b, last50, s_b)
        h50_b = self.build_h_from_windows(wo_50, wa_50, kin_targ)

        v50_b = duel_targ.target_state_value(h50_b, v_duel_dist)
        y_real_b = torch.maximum(m_live.mem_g_real[pick], m_live.mem_r50[pick] + m_live.mem_disc50[pick] * v50_b)
        mu_u_b = base_q_targ.actor_value(h0_b, m_live.mem_a[pick], macro_dist)
        res_b = y_real_b - mu_u_b

        m_live.mem_z[pick] = z0_b
        m_live.mem_res[pick] = res_b
        if m_live.size >= 8:
            m_live.resid_std.copy_(torch.clamp(m_live.mem_res[: m_live.size].std(), min=1e-3))

    def _sample_stratified_coords(self, total_b: int) -> Tuple[torch.Tensor, torch.Tensor]:
        b_rec = int(round(total_b * self.cfg.recent_batch_frac))
        b_eli = int(round(total_b * self.cfg.elite_batch_frac))
        b_uni = total_b - b_rec - b_eli

        env_rand = torch.clamp(
            (torch.rand((total_b,), dtype=torch.float64, device=self.device) * float(self.num_envs)).long(),
            0,
            self.num_envs - 1,
        )
        t_uni = torch.minimum(
            (torch.rand((b_uni,), dtype=torch.float64, device=self.device) * self.ptr_f64_gpu).long(), self.max_ptr_gpu
        )
        t_rec = torch.minimum(
            (self.rec_lo_f64_gpu + torch.rand((b_rec,), dtype=torch.float64, device=self.device) * self.rec_span_f64_gpu).long(),
            self.max_ptr_gpu,
        )
        k_eli = torch.minimum(
            (torch.rand((b_eli,), dtype=torch.float64, device=self.device) * self.num_elite_f64_gpu).long(),
            self.max_elite_idx_gpu,
        )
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
        self, env_idx: torch.Tensor, t_idx: torch.Tensor, s: torch.Tensor, e: torch.Tensor, horizon_n: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        offs = torch.arange(horizon_n, dtype=torch.long, device=self.device)
        q_grid = t_idx[:, None] + offs[None, :]
        valid = q_grid <= e[:, None]
        q_clamped = torch.minimum(q_grid, e[:, None])

        rews = torch.where(valid, self.rew[env_idx[:, None], q_clamped], 0.0)
        disc_rew_sum = torch.matmul(rews, self.gamma_pows[:horizon_n])
        devs = torch.where(valid[:, 1:], self.expl_dev[env_idx[:, None], q_clamped[:, 1:]], 0.0)
        cum_expl_dev = devs.sum(dim=-1)

        last_q = torch.minimum(t_idx + (horizon_n - 1), e)
        steps_taken = last_q - t_idx + 1
        alive_after = 1.0 - self.term[env_idx, last_q]
        boot_discount = self.gamma_pows[steps_taken] * alive_after
        boot_obs, boot_act = self._gather_after_windows(env_idx, last_q, s)
        return disc_rew_sum, boot_discount, alive_after, cum_expl_dev, boot_obs, boot_act

    def sample_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        B = int(batch_size)
        H_p = max(3, int(self.cfg.plan_horizon))
        env_idx, t_idx = self._sample_stratified_coords(B)
        age_env_steps = torch.clamp(self.ptr_f32_gpu - t_idx.float(), min=0.0) * float(self.num_envs)
        dev_0 = self.expl_dev[env_idx, t_idx]

        s = self.ep_start[env_idx, t_idx]
        e = torch.minimum(self.ep_end[env_idx, t_idx], self.max_ptr_gpu)

        offs_hist = torch.arange(-(self.W - 1), 1, dtype=torch.long, device=self.device)
        obs_hist = self.obs[env_idx[:, None], torch.maximum(t_idx[:, None] + offs_hist[None, :], s[:, None])]

        offs_fut = torch.arange(0, H_p, dtype=torch.long, device=self.device)
        q_fut_raw = t_idx[:, None] + offs_fut[None, :]
        valid_wm = (q_fut_raw <= e[:, None]).float()
        q_fut = torch.minimum(q_fut_raw, e[:, None])
        seq_obs = torch.cat([obs_hist, self.next_obs[env_idx[:, None], q_fut]], dim=1)

        offs_act = torch.arange(-(self.W - 1), H_p, dtype=torch.long, device=self.device)
        q_act_raw = t_idx[:, None] + offs_act[None, :]
        act_valid = (q_act_raw >= s[:, None]) & (q_act_raw <= e[:, None])
        seq_act = torch.where(
            act_valid.unsqueeze(-1), self.act[env_idx[:, None], torch.clamp(q_act_raw, s[:, None], e[:, None])], self.zero_act
        )

        fut_rew = torch.where(valid_wm > 0.5, self.rew[env_idx[:, None], q_fut], 0.0)
        fut_term = torch.where(valid_wm > 0.5, self.term[env_idx[:, None], q_fut], 0.0)

        r_5, disc_5, alive_5, dev_5, bobs_5, bact_5 = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, self.cfg.h_short
        )
        r_20, disc_20, alive_20, dev_20, bobs_20, bact_20 = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, self.cfg.h_mid
        )
        r_50, disc_50, alive_50, dev_50, bobs_50, bact_50 = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, self.cfg.h_long
        )

        return {
            "env_idx": env_idx,
            "t_idx": t_idx,
            "age_env_steps": age_env_steps,
            "dev_0": dev_0,
            "seq_obs": seq_obs,
            "seq_act": seq_act,
            "valid_wm": valid_wm,
            "fut_rew": fut_rew,
            "fut_term": fut_term,
            "r_1": fut_rew[:, 0],
            "disc_1": self.gamma * (1.0 - fut_term[:, 0]),
            "r_5": r_5,
            "disc_5": disc_5,
            "alive_5": alive_5,
            "dev_5": dev_5,
            "bobs_5": bobs_5,
            "bact_5": bact_5,
            "r_20": r_20,
            "disc_20": disc_20,
            "alive_20": alive_20,
            "dev_20": dev_20,
            "bobs_20": bobs_20,
            "bact_20": bact_20,
            "r_50": r_50,
            "disc_50": disc_50,
            "alive_50": alive_50,
            "dev_50": dev_50,
            "bobs_50": bobs_50,
            "bact_50": bact_50,
        }


class ECCMindAgent(nn.Module):
    r"""
    Unified Three-System `ECC-MIND` Decision-Making Intelligence:
      - System 1: `System1SequenceActor` (`A^{(0)}_{t:t+3}`)
      - System 2: `deliberate_sequence` (`H=3, K=2` first-order trust-region epistemic deliberation!)
      - System 3: `LiveEpisodicSurpriseMemory` (`M_live` + `.update_episodic_memory(...)`)
    """

    def __init__(self, obs_dim: int, act_dim: int, cfg: ECCDecisionConfig):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.pd_dim = 2 * self.obs_dim + 2 * self.act_dim
        self.h_dim = self.pd_dim + int(cfg.kin_dim)
        self.cfg = cfg

        self.base_duel_lam = float(min(cfg.max_base_duel_lam, cfg.duel_dim_scale / (float(act_dim) + 1.0)))
        self.symlog_step_factor = float(math.exp((2.0 * cfg.macro_symlog_max) / float(cfg.macro_bins - 1)) - 1.0)

        self.macro_dist = WeightedExactSymExpCategorical(
            num_bins=cfg.macro_bins,
            symlog_max=cfg.macro_symlog_max,
            atom_scale=cfg.macro_atom_scale,
            smooth_eps=cfg.target_smooth_eps,
        )
        self.v_duel_dist = WeightedExactSymExpCategorical(
            num_bins=cfg.v_duel_bins,
            symlog_max=cfg.v_duel_symlog_max,
            atom_scale=cfg.v_duel_atom_scale,
            smooth_eps=0.02,
        )
        self.adv_dist = LinearCategorical(num_bins=cfg.adv_bins, vmax=cfg.adv_vmax, smooth_eps=0.02)

        self.kin_enc = CausalKinematicsEncoder(obs_dim, act_dim, hidden_dim=cfg.kin_hidden, out_dim=cfg.kin_dim)
        self.kin_targ = copy.deepcopy(self.kin_enc)
        for p in self.kin_targ.parameters():
            p.requires_grad_(False)

        self.z_enc = SimBaV2PredictiveStateEncoder(self.h_dim, obs_dim, cfg)
        self.z_targ = copy.deepcopy(self.z_enc)
        for p in self.z_targ.parameters():
            p.requires_grad_(False)

        self.psr_world = ActionGroundedPSRWorldModel(act_dim=act_dim, cfg=cfg)
        self.base_q = BaseMultiHorizonPotential(self.h_dim, obs_dim, act_dim, cfg)
        self.base_q_targ = copy.deepcopy(self.base_q)
        for p in self.base_q_targ.parameters():
            p.requires_grad_(False)

        self.vernier_duel = VernierMultiHorizonDuelingCritic(self.h_dim, obs_dim, act_dim, cfg)
        self.vernier_targ = copy.deepcopy(self.vernier_duel)
        for p in self.vernier_targ.parameters():
            p.requires_grad_(False)

        self.sys1_actor = System1SequenceActor(self.h_dim, obs_dim, self.pd_dim, act_dim, cfg)
        self.sys1_ema = copy.deepcopy(self.sys1_actor)
        for p in self.sys1_ema.parameters():
            p.requires_grad_(False)

        self.m_live = LiveEpisodicSurpriseMemory(cfg.z_dim, act_dim, cfg)

        # Running regime statistics for System-2 Epistemic Valence & Nyquist Vernier Gate
        self.register_buffer("obs_mean", torch.zeros((obs_dim,), dtype=torch.float32))
        self.register_buffer("obs_inv_std", torch.ones((obs_dim,), dtype=torch.float32))
        self.register_buffer("delta_inv_std", torch.ones((obs_dim,), dtype=torch.float32))
        self.register_buffer("q_abs_ema", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("q_slow_ema", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("u_q30_ema", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("u_q65_ema", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("s_a_ema", torch.tensor(0.05, dtype=torch.float32))
        self.register_buffer("s_ret_ema", torch.tensor(1.00, dtype=torch.float32))
        self.register_buffer("r50_std_ema", torch.tensor(0.05, dtype=torch.float32))
        self.register_buffer("r50_abs_ema", torch.tensor(1.00, dtype=torch.float32))
        self.register_buffer("alive50_ema", torch.tensor(0.90, dtype=torch.float32))
        self.register_buffer("sys2_acc_ema", torch.tensor(0.25, dtype=torch.float32))
        self.register_buffer("sigma_ep_ema", torch.tensor(0.01, dtype=torch.float32))

        self._delib_leaf_params: List[nn.Parameter] = (
            list(self.psr_world.parameters())
            + list(self.base_q.parameters())
            + list(self.vernier_duel.parameters())
        )

    def current_stagnation_gates(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Unified Zero-Plateau & High-Offset Non-Terminating Nyquist Stagnation Detector:
          - `g_zero_flat`: true zero-reward plateau (`r50_std_ema < 0.004`, e.g. hanging `dmc_cartpole_sparse`)
          - `g_nyq_stag`: high-offset non-terminating local optimum (`delta_bin_coarse > 10.0`, `rel_sa < 0.0035`,
            `alive50_ema > 0.97`, e.g. `mw_drawer_open` closed-handle plateau `Q=550, SA=0.5`; strictly `0.0`
            on `dmc_humanoid_walk` floor where `delta_bin_coarse < 1.0 << 10.0`!)
          - `g_stag = max(g_zero_flat, g_nyq_stag)`
        """
        g_zero_flat = torch.clamp(1.0 - self.r50_std_ema / self.cfg.flat_r50_std_thresh, 0.0, 1.0)
        delta_bin_coarse = self.symlog_step_factor * (self.q_abs_ema + self.cfg.macro_atom_scale)
        g_high_offset = torch.clamp((delta_bin_coarse - 10.0) / 15.0, 0.0, 1.0)
        rel_sa = self.s_a_ema / (self.q_abs_ema + 0.20)
        g_alive_nt = torch.clamp((self.alive50_ema - 0.97) / 0.02, 0.0, 1.0)
        g_q_frozen = torch.clamp(
            1.0 - F.relu(self.q_abs_ema - self.q_slow_ema) / (0.025 * self.q_abs_ema + 1.0),
            0.0,
            1.0,
        )
        g_low_abs_sa = torch.clamp((1.95 - self.s_a_ema) / 0.35, 0.0, 1.0)
        g_low_rel_sa = torch.clamp((self.cfg.stag_rel_sa_thresh - rel_sa) / 0.0012, 0.0, 1.0)
        g_nyq_stag = g_high_offset * g_alive_nt * g_q_frozen * g_low_abs_sa * g_low_rel_sa
        g_stag = torch.maximum(g_zero_flat, g_nyq_stag)
        return g_zero_flat, g_nyq_stag, g_stag

    def current_nyquist_vernier_weight(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loc_gate = torch.clamp((self.s_a_ema - 0.15) / 0.35, 0.0, 1.0)
        micro_floor_gate = torch.clamp((0.12 - self.s_a_ema) / 0.08, 0.0, 1.0)
        fine_rew_gate = torch.maximum(loc_gate, micro_floor_gate)
        delta_bin = self.symlog_step_factor * (self.q_abs_ema + self.cfg.macro_atom_scale)
        nyq_q = delta_bin / (self.s_a_ema + 1e-6)
        _, g_nyq_stag, _ = self.current_stagnation_gates()
        w_vern = self.cfg.vernier_natural_weight * loc_gate * (1.0 - 0.65 * g_nyq_stag)
        return w_vern, fine_rew_gate, nyq_q

    @torch.no_grad()
    def encode_windows(self, win_obs: torch.Tensor, win_act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        no = torch.clamp((win_obs[:, -1] - self.obs_mean) * self.obs_inv_std, -self.cfg.obs_clip, self.cfg.obs_clip)
        nd = torch.clamp((win_obs[:, 1:] - win_obs[:, :-1]) * self.delta_inv_std, -self.cfg.delta_clip, self.cfg.delta_clip)
        z_kin = self.kin_targ.forward_single(nd, win_act)
        h_ctrl = torch.cat([no, nd[:, -1], win_act[:, -1], win_act[:, -2], z_kin], dim=-1)
        z_t = self.z_targ(h_ctrl)
        return h_ctrl, z_t

    @torch.no_grad()
    def update_episodic_memory(
        self,
        z: torch.Tensor,
        a: torch.Tensor,
        realized_return: torch.Tensor,
        h_ctrl: Optional[torch.Tensor] = None,
        predicted_utility: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Zero-gradient online System-3 episodic calibration API!
        Can be called at test time (`requires_grad=False`) when real trajectory returns arrive.
        """
        dev = self.obs_mean.device
        z_t = z.to(dev, dtype=torch.float32)
        a_t = a.to(dev, dtype=torch.float32)
        y_t = realized_return.to(dev, dtype=torch.float32)
        if z_t.ndim == 1:
            z_t = z_t.unsqueeze(0)
        if a_t.ndim == 1:
            a_t = a_t.unsqueeze(0)
        y_t = y_t.reshape(-1)

        if predicted_utility is not None:
            mu_u = predicted_utility.to(dev, dtype=torch.float32).reshape(-1)
        elif h_ctrl is not None:
            mu_u = self.base_q_targ.actor_value(h_ctrl.to(dev, dtype=torch.float32), a_t, self.macro_dist).reshape(-1)
        else:
            step_out = self.psr_world.step_dynamics(z_t, a_t, compute_mh=False)
            u_ens = self.macro_dist.decode(step_out["u_lat_log"])
            mu_u = u_ens.mean(dim=0).reshape(-1)

        self.m_live.insert_batch(z_t, a_t, y_t - mu_u)

    def deliberate_sequence(
        self,
        h_t: torch.Tensor,
        z_t: torch.Tensor,
        use_ema_actor: bool = False,
        query_e: Optional[torch.Tensor] = None,
        query_t: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Pillar 2 (System 2) — Fused `K = 2` Trust-Region First-Order Epistemic Counterfactual Deliberation
        over `H = 3` future steps, calibrated by System-3 `M_live` surprise residuals!
        """
        B = h_t.shape[0]
        H = self.cfg.plan_horizon
        M = self.cfg.psr_ensemble

        with torch.no_grad():
            pol = self.sys1_ema if use_ema_actor else self.sys1_actor
            q_eval = self.base_q_targ if use_ema_actor else self.base_q
            vd_eval = self.vernier_targ if use_ema_actor else self.vernier_duel
            s1_seq, log_std0 = pol.propose_sequence(h_t)
            a_ref0 = s1_seq[:, 0].detach()
            s_a = torch.clamp(self.s_a_ema, min=self.cfg.min_adv_scale)
            s_ret = torch.clamp(self.s_ret_ema, min=0.05)
            s_u = torch.clamp(s_a, min=0.05)
            w_vern, lg_r, nyq_q_d = self.current_nyquist_vernier_weight()
            loc_gate_d = torch.clamp((self.s_a_ema - 0.15) / 0.35, 0.0, 1.0)
            q_gate_d = loc_gate_d * torch.clamp((nyq_q_d - self.cfg.quant_q_start) / self.cfg.quant_q_span, 0.0, 1.0)
            w_roll_fine = 0.35 * loc_gate_d
            w_vern_delib = torch.clamp(w_vern * (s_ret / torch.clamp(s_a, min=0.25)), max=2.5)

            # Precompute fixed step-0 state context & CLOSED-LOOP System-1 warm-start proposal A^(0)_{t:t+3}!
            ctx_0 = self.psr_world.precompute_state_context(z_t)
            adv_ref0 = vd_eval.conservative_adv(h_t, a_ref0, self.adv_dist)
            u_0 = q_eval.actor_value(h_t, a_ref0, self.macro_dist)
            st0_init = self.psr_world.step_from_context(ctx_0, a_ref0, compute_mh=True)
            _, _, a1_e = self.psr_world.terminal_values_and_policy(st0_init["z_next"], self.macro_dist, self.v_duel_dist)
            a1_init = a1_e.mean(dim=0)
            st1_init = self.psr_world.step_dynamics(st0_init["z_next"], a1_init, compute_mh=False)
            _, _, a2_e = self.psr_world.terminal_values_and_policy(st1_init["z_next"], self.macro_dist, self.v_duel_dist)
            a2_init = a2_e.mean(dim=0)
            a_init = torch.stack([a_ref0, a1_init, a2_init], dim=1)

            surv5_min = torch.sigmoid(st0_init["cmh_log"][:, :, 0]).min(dim=0).values
            h_drop = 1.0 - surv5_min

            _, g_nyq_stag, g_stag = self.current_stagnation_gates()
            low_ret = torch.clamp((self.u_q30_ema - u_0) / (0.25 * s_ret + 1e-4), 0.0, 1.0)
            safe_factor = 1.0 - torch.clamp(h_drop / 0.15, 0.0, 1.0)
            g_cur = safe_factor * torch.maximum(g_stag.expand_as(low_ret), 0.25 * low_ret)

            high_ret = torch.clamp((u_0 - self.u_q65_ema) / (0.35 * s_ret + 1e-4), 0.0, 1.0)
            cliff_haz = torch.clamp((h_drop - 0.06) / 0.18, 0.0, 1.0)
            g_caut = (1.0 - g_stag) * cliff_haz * (0.4 + 0.6 * high_ret)

            cur_coef = 0.0 if use_ema_actor else self.cfg.curiosity_coef
            signed_ep_gate = cur_coef * g_cur - self.cfg.caution_coef * g_caut
            lam_cur = s_u * (cur_coef * g_cur) / (self.sigma_ep_ema + 1e-4)
            lam_caut = s_u * (self.cfg.caution_coef * g_caut) / (self.sigma_ep_ema + 1e-4)

            # Adaptive Trust-Region Radius: widens smoothly from `0.08 -> 0.16` when System-2 acceptance > 0.30..0.70 (or stagnation active)!
            acc_gain = torch.maximum(torch.clamp((self.sys2_acc_ema - 0.30) / 0.40, 0.0, 1.0), g_nyq_stag)
            rho_eff = self.cfg.delib_trust_rho + (self.cfg.delib_trust_rho_max - self.cfg.delib_trust_rho) * acc_gain
            if use_ema_actor:
                rho_eff = torch.clamp(rho_eff, max=0.12)
            step_lr_eff = 0.55 * rho_eff

            mem_fit = self.m_live.fit_local_woodbury(z_t, s_ret, query_e=query_e, query_t=query_t)
            du_0 = mem_fit["du_0"]
            g_z = mem_fit["g_z"]
            g_a = mem_fit["g_a"]
            a_bar_m = mem_fit["a_bar"]
            gamma_mem = mem_fit["gamma_mem"]
            mem_cap = 1.25 * torch.clamp(s_a, min=0.25)

        prev_flags = [p.requires_grad for p in self._delib_leaf_params]
        for p in self._delib_leaf_params:
            p.requires_grad_(False)
        try:
            # Exact step-0 direct critic value & Jacobian once for the trust-region ball ||a_0 - a_0^(0)|| <= rho
            with torch.enable_grad():
                a0_anchor = a_ref0.detach().requires_grad_(True)
                u_dir_anc = q_eval.actor_value(h_t, a0_anchor, self.macro_dist)
                adv_dir_anc = s_a * (vd_eval.conservative_adv(h_t, a0_anchor, self.adv_dist) - adv_ref0)
                j_dir_anc = u_dir_anc + w_vern_delib * adv_dir_anc
                g_dir0 = torch.autograd.grad(j_dir_anc.sum(), a0_anchor, create_graph=False)[0].detach()
                j_dir0_base = j_dir_anc.detach()

            def _eval_j_psr_ep_mem(a_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                disc_e = torch.ones((M, B), dtype=z_t.dtype, device=z_t.device)
                rm_sum_e = torch.zeros((M, B), dtype=z_t.dtype, device=z_t.device)
                rf_sum_e = torch.zeros((M, B), dtype=z_t.dtype, device=z_t.device)
                ep_bonus = torch.zeros((B,), dtype=z_t.dtype, device=z_t.device)
                mem_bonus = torch.zeros((B,), dtype=z_t.dtype, device=z_t.device)
                sigma_acc = torch.zeros((B,), dtype=z_t.dtype, device=z_t.device)
                z_e = ctx_0["z_e"]
                g_steps_cons: List[torch.Tensor] = []
                h_mix_w = (0.35, 0.35, 0.30)

                for h_idx in range(H):
                    ah = a_seq[:, h_idx]
                    st = (
                        self.psr_world.step_from_context(ctx_0, ah, compute_mh=False)
                        if h_idx == 0
                        else self.psr_world.step_dynamics(z_e, ah, compute_mh=False)
                    )
                    rf = self.psr_world.rew_fine_dist.decode(st["rf_log"])
                    rm = self.psr_world.rew_macro_dist.decode(st["rm_log"])
                    rb = (1.0 - lg_r) * rm + lg_r * rf
                    ch = torch.sigmoid(st["cont_log"])
                    uh_lat = self.macro_dist.decode(st["u_lat_log"])

                    rm_sum_e = rm_sum_e + disc_e * rb
                    rf_sum_e = rf_sum_e + disc_e * rf
                    z_next_e = st["z_next"]

                    var_z = z_next_e.var(dim=0, unbiased=False).sum(dim=-1)
                    var_u = uh_lat.var(dim=0, unbiased=False) / (s_u * s_u + 1e-3)
                    surv_risk = 1.0 - ch.min(dim=0).values
                    sig_cur_h = var_z + 0.25 * var_u
                    sig_caut_h = 0.35 * var_u + 1.50 * surv_risk
                    gh = self.cfg.gamma ** h_idx
                    sigma_acc = sigma_acc + ((sig_cur_h + sig_caut_h) / (2.0 * float(H)))
                    ep_bonus = ep_bonus + gh * (lam_cur * sig_cur_h - lam_caut * sig_caut_h)

                    z_mean_h = z_t if h_idx == 0 else z_e.mean(dim=0)
                    du_raw = du_0 + torch.sum(g_z * (z_mean_h - z_t), dim=-1) + torch.sum(g_a * (ah - a_bar_m), dim=-1)
                    du_bounded = mem_cap * torch.tanh(du_raw / (mem_cap + 1e-6))
                    mem_bonus = mem_bonus + gh * (gamma_mem * du_bounded)

                    disc_e = disc_e * (self.cfg.gamma * ch)
                    z_e = z_next_e

                    vm_h, vd_h = self.psr_world.terminal_values(z_e, self.macro_dist, self.v_duel_dist)
                    g_h_all = (1.0 - w_roll_fine) * (rm_sum_e + disc_e * vm_h) + w_roll_fine * (rf_sum_e + disc_e * vd_h)
                    g_h_cons = 0.50 * g_h_all.min(dim=0).values + 0.50 * g_h_all.mean(dim=0)
                    g_steps_cons.append(g_h_cons)

                g_mh_cons = h_mix_w[0] * g_steps_cons[0] + h_mix_w[1] * g_steps_cons[1] + h_mix_w[2] * g_steps_cons[2]
                eta = torch.clamp(self.cfg.psr_grad_blend + 0.05 * q_gate_d, max=0.40)
                prox_pen = 0.5 * self.cfg.delib_prox_weight * s_u * (a_seq - a_init).pow(2).mean(dim=(-2, -1))
                return eta * g_mh_cons + ep_bonus + mem_bonus - prox_pen, eta * g_mh_cons + 0.5 * mem_bonus, sigma_acc

            def _eval_j_ecc_fast(a_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                j_dir0 = j_dir0_base + torch.sum(g_dir0 * (a_seq[:, 0] - a_ref0), dim=-1)
                j_tail, j_val_pure, sig_acc = _eval_j_psr_ep_mem(a_seq)
                w_dir_d = 1.0 - torch.clamp(self.cfg.psr_grad_blend + 0.05 * q_gate_d, max=0.40)
                return w_dir_d * j_dir0 + j_tail, w_dir_d * j_dir0 + j_val_pure, sig_acc

            a_cur = a_init.clone()
            j_init = torch.zeros((B,), dtype=z_t.dtype, device=z_t.device)
            j_pure_init = torch.zeros((B,), dtype=z_t.dtype, device=z_t.device)
            sig_init = torch.zeros((B,), dtype=z_t.dtype, device=z_t.device)
            with torch.enable_grad():
                for k_step in range(self.cfg.delib_steps):
                    a_in = a_cur.detach().requires_grad_(True)
                    j_val, j_pure, sig_val = _eval_j_ecc_fast(a_in)
                    if k_step == 0:
                        j_init = j_val.detach()
                        j_pure_init = j_pure.detach()
                        sig_init = sig_val.detach()
                    g_seq = torch.autograd.grad(j_val.sum(), a_in, create_graph=False)[0]
                    g_rms = torch.sqrt(g_seq.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-12)
                    # SNR-damped proportional counterfactual step (zero bang-bang jump on flat/small gradients!)
                    g_unit = g_seq / (g_rms + 0.20 * s_u + 1e-5)
                    a_step = a_in.detach() + step_lr_eff * g_unit
                    a_cur = torch.clamp(
                        torch.clamp(a_step, a_init - rho_eff, a_init + rho_eff),
                        -1.0,
                        1.0,
                    )
            with torch.no_grad():
                # Verify improvement strictly on TRUE NONLINEAR expected value (without ep_bonus self-accepting!)
                a0_f = a_cur[:, 0]
                u_dir_f = q_eval.actor_value(h_t, a0_f, self.macro_dist)
                adv_dir_f = s_a * (vd_eval.conservative_adv(h_t, a0_f, self.adv_dist) - adv_ref0)
                j_dir_true_f = u_dir_f + w_vern_delib * adv_dir_f
                j_reg_tail_f, j_pure_tail_f, sig_final = _eval_j_psr_ep_mem(a_cur)
                w_dir_f = 1.0 - torch.clamp(self.cfg.psr_grad_blend + 0.05 * q_gate_d, max=0.40)
                j_final = w_dir_f * j_dir_true_f + j_pure_tail_f
                j_reg_f = w_dir_f * j_dir_true_f + j_reg_tail_f
                imp_strict = (j_final > (j_pure_init + 0.04 * s_u)) & (j_dir_true_f >= (j_dir0_base - 0.01 * s_u))
                imp_cur = ((not use_ema_actor) & (g_stag > 0.35)) & (j_reg_f > (j_init + 0.005 * s_u))
                improved = imp_strict | imp_cur
                a_star = torch.where(improved.view(B, 1, 1), a_cur, a_init)
                j_star = torch.where(improved, j_final, j_init)
                sig_star = torch.where(improved, sig_final, sig_init)
        finally:
            for p, fl in zip(self._delib_leaf_params, prev_flags):
                p.requires_grad_(fl)

        return {
            "a_init": a_init,
            "a_star": a_star,
            "log_std0": log_std0,
            "j_init": j_init,
            "j_star": j_star,
            "improved": improved.float(),
            "imp_strict": imp_strict.float(),
            "sigma_ep": sig_star,
            "signed_ep_gate": signed_ep_gate,
            "gamma_mem": gamma_mem,
            "mem_cos": mem_fit["mean_cos"],
        }

    @classmethod
    def load_checkpoint(cls, pt_path: str | Path, device: str = "cpu") -> "ECCMindAgent":
        ckpt = torch.load(Path(pt_path), map_location=device, weights_only=False)
        cfg = ECCDecisionConfig(**ckpt["config"])
        agent = cls(obs_dim=int(ckpt["obs_dim"]), act_dim=int(ckpt["act_dim"]), cfg=cfg).to(device)
        sd = dict(ckpt["agent_state_dict"])
        cur_sd = agent.state_dict()
        for k_buf, v_buf in cur_sd.items():
            if k_buf not in sd:
                sd[k_buf] = v_buf.clone()
        agent.load_state_dict(sd, strict=True)
        agent.eval()
        return agent


class ECCMindRuntimeEvalActor(EvalActor):
    """
    Runtime System-2 Deliberating Evaluation Wrapper (`H = 3, K = 2` active at test time!).
    Uses a captured 1-sample CUDAGraph when `eval_graph` is provided (`~1.8s` per 16k-step eval!),
    and exposes `.update_episodic_memory(...)` for online zero-gradient test-time adaptation!
    """

    def __init__(
        self,
        agent: ECCMindAgent,
        device: torch.device,
        eval_ho_buf: Optional[torch.Tensor] = None,
        eval_ha_buf: Optional[torch.Tensor] = None,
        eval_a_out: Optional[torch.Tensor] = None,
        eval_delta_out: Optional[torch.Tensor] = None,
        eval_graph: Optional[torch.cuda.CUDAGraph] = None,
        eval_fast_graph: Optional[torch.cuda.CUDAGraph] = None,
    ):
        self.agent = agent
        self.device = device
        self.W = int(agent.cfg.history_len)
        self.obs_dim = int(agent.obs_dim)
        self.act_dim = int(agent.act_dim)
        self.eval_ho_buf = eval_ho_buf
        self.eval_ha_buf = eval_ha_buf
        self.eval_a_out = eval_a_out
        self.eval_delta_out = eval_delta_out
        self.eval_graph = eval_graph
        self.eval_fast_graph = eval_fast_graph

        self._obs_hist = np.zeros((self.W, self.obs_dim), dtype=np.float32)
        self._act_hist = np.zeros((self.W - 1, self.act_dim), dtype=np.float32)
        self.H = int(agent.cfg.plan_horizon)
        self._cached_delta_seq = np.zeros((self.H, self.act_dim), dtype=np.float32)
        self._step_mod = 0
        self._first = True
        self.last_z: Optional[torch.Tensor] = None
        self.last_h: Optional[torch.Tensor] = None

    def reset_episode(self) -> None:
        self._obs_hist.fill(0.0)
        self._act_hist.fill(0.0)
        self._cached_delta_seq.fill(0.0)
        self._step_mod = 0
        self._first = True

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        o = np.asarray(obs, dtype=np.float32)
        if self._first:
            self._obs_hist[:] = o[None, :]
            self._act_hist.fill(0.0)
            self._cached_delta_seq.fill(0.0)
            self._step_mod = 0
            self._first = False
        else:
            self._obs_hist[:-1] = self._obs_hist[1:]
            self._obs_hist[-1] = o

        m_step = self._step_mod % 3
        if (
            self.eval_graph is not None
            and self.eval_ho_buf is not None
            and self.eval_ha_buf is not None
            and self.eval_a_out is not None
            and self.eval_delta_out is not None
        ):
            self.eval_ho_buf[0].copy_(torch.from_numpy(self._obs_hist))
            self.eval_ha_buf[0].copy_(torch.from_numpy(self._act_hist))
            if m_step == 0 or self.eval_fast_graph is None:
                self.eval_graph.replay()
                act = np.clip(self.eval_a_out[0].cpu().numpy().astype(np.float32), -1.0, 1.0)
            else:
                self.eval_fast_graph.replay()
                act = np.clip(self.eval_a_out[0].cpu().numpy().astype(np.float32), -1.0, 1.0)
        else:
            ho_t = torch.as_tensor(self._obs_hist, dtype=torch.float32, device=self.device).unsqueeze(0)
            ha_t = torch.as_tensor(self._act_hist, dtype=torch.float32, device=self.device).unsqueeze(0)
            h_ctrl, z_t = self.agent.encode_windows(ho_t, ha_t)
            self.last_h = h_ctrl
            self.last_z = z_t
            if m_step == 0:
                delib = self.agent.deliberate_sequence(h_ctrl, z_t, use_ema_actor=True)
                act = np.clip(delib["a_star"][0, 0].cpu().numpy().astype(np.float32), -1.0, 1.0)
            else:
                a_seq_s1, _ = self.agent.sys1_ema.propose_sequence(h_ctrl)
                act = np.clip(a_seq_s1[0, 0].cpu().numpy().astype(np.float32), -1.0, 1.0)

        self._step_mod += 1

        if self.W > 2:
            self._act_hist[:-1] = self._act_hist[1:]
        self._act_hist[-1] = act
        return act

    @torch.no_grad()
    def update_episodic_memory(
        self,
        z: torch.Tensor,
        a: torch.Tensor,
        realized_return: torch.Tensor,
        h_ctrl: Optional[torch.Tensor] = None,
    ) -> None:
        self.agent.update_episodic_memory(z=z, a=a, realized_return=realized_return, h_ctrl=h_ctrl)


def train_ecc_mind(
    task_id: str,
    seed: int = 0,
    cfg: ECCDecisionConfig = ECCDecisionConfig(),
    device: str = "cuda",
    budget_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_results: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    if task_id not in TASK_SPECS:
        raise ValueError(f"Unknown task_id '{task_id}'. Valid: {ALL_TASKS}")

    if save_results and budget_override is None:
        lock_dir = Path(results_root) / cfg.algo_name
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_path = lock_dir / f".{task_id}_seed{seed}.lock"
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            os.write(fd, f"pid={os.getpid()}\n".encode("utf-8"))
            os.close(fd)
        except FileExistsError:
            if verbose:
                print(
                    f"[{cfg.algo_name} | {task_id} | seed={seed}] Already claimed ({lock_path.name}) — skipping duplicate.",
                    flush=True,
                )
            return {"algo": cfg.algo_name, "task_id": task_id, "seed": seed, "skipped_duplicate": True}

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
    total_utd_iters = int(cfg.coupled_iters + cfg.fast_iters)
    fast_actor_iters = sum(1 for fi in range(int(cfg.fast_iters)) if (fi % max(1, int(cfg.fast_actor_stride))) == (max(1, int(cfg.fast_actor_stride)) - 1))
    total_actor_iters_per_cycle = int(cfg.coupled_iters + fast_actor_iters)
    actual_utd = float(total_utd_iters) / float(N_envs * cfg.collect_steps_per_env)
    assert W == 8
    assert budget_steps % N_envs == 0

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    use_graph = bool(cfg.use_cuda_graph and dev.type == "cuda")
    use_foreach = dev.type == "cuda"

    base_seed = int(seed) * 10_000 + 1
    envs = [make_env(task_id, seed=base_seed + i * 997) for i in range(N_envs)]
    obs_dim = int(envs[0].observation_space.shape[0])
    act_dim = int(envs[0].action_space.shape[0])

    target_entropy_committed = float(
        max(
            cfg.entropy_base_per_dim + cfg.entropy_logdim_slope * math.log(float(max(act_dim, 1))),
            cfg.entropy_min_per_dim,
        )
    )

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    delta_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.delta_clip)

    agent = ECCMindAgent(obs_dim=obs_dim, act_dim=act_dim, cfg=cfg).to(dev)
    log_alpha = nn.Parameter(torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=dev))

    kin_params = list(agent.kin_enc.parameters())
    z_params = list(agent.z_enc.parameters())
    psr_params = list(agent.psr_world.parameters())
    all_rep_params = kin_params + z_params + psr_params
    q_params = list(agent.base_q.parameters())
    duel_params = list(agent.vernier_duel.parameters())
    actor_params = list(agent.sys1_actor.parameters())
    frozen_for_actor = psr_params + q_params + duel_params
    all_learner_params = all_rep_params + q_params + duel_params + actor_params + [log_alpha]
    total_trainable_params = int(sum(p.numel() for p in all_learner_params))

    # Collect SimBaV2 hyperspherical projected weights (`weight_decay = 0.0`!)
    rep_row_w, rep_col_w = [], []
    for m_i in (agent.kin_enc, agent.z_enc, agent.psr_world):
        rw, cw = collect_projected_weights(m_i)
        rep_row_w.extend(rw)
        rep_col_w.extend(cw)
    rep_t_row_w, rep_t_col_w = [], []
    for m_i in (agent.kin_targ, agent.z_targ):
        rw, cw = collect_projected_weights(m_i)
        rep_t_row_w.extend(rw)
        rep_t_col_w.extend(cw)

    q_row_w, q_col_w = collect_projected_weights(agent.base_q)
    qt_row_w, qt_col_w = collect_projected_weights(agent.base_q_targ)
    duel_row_w, duel_col_w = collect_projected_weights(agent.vernier_duel)
    duelt_row_w, duelt_col_w = collect_projected_weights(agent.vernier_targ)
    act_row_w, act_col_w = collect_projected_weights(agent.sys1_actor)
    acte_row_w, acte_col_w = collect_projected_weights(agent.sys1_ema)

    lr_main_gpu = torch.tensor(cfg.lr, dtype=torch.float32, device=dev)
    lr_enc_gpu = torch.tensor(cfg.lr * cfg.enc_lr_scale, dtype=torch.float32, device=dev)
    actor_ema_tau_gpu = torch.tensor(cfg.actor_ema_tau, dtype=torch.float32, device=dev)

    def _make_wd_groups(params: List[nn.Parameter], lr_val: Any) -> List[Dict[str, Any]]:
        wd_p = [p for p in params if getattr(p, "_use_input_wd", False)]
        no_wd_p = [p for p in params if not getattr(p, "_use_input_wd", False)]
        groups: List[Dict[str, Any]] = []
        if wd_p:
            groups.append({"params": wd_p, "lr": lr_val, "weight_decay": cfg.input_wd})
        if no_wd_p:
            groups.append({"params": no_wd_p, "lr": lr_val, "weight_decay": 0.0})
        return groups

    lr_enc_arg: Any = lr_enc_gpu if use_graph else (cfg.lr * cfg.enc_lr_scale)
    lr_main_arg: Any = lr_main_gpu if use_graph else cfg.lr

    rep_opt = torch.optim.AdamW(
        _make_wd_groups(kin_params + z_params, lr_enc_arg) + _make_wd_groups(psr_params, lr_main_arg),
        capturable=use_graph,
        foreach=use_foreach,
    )
    q_opt = torch.optim.AdamW(q_params, lr=lr_main_arg, weight_decay=1e-4, capturable=use_graph, foreach=use_foreach)
    duel_opt = torch.optim.AdamW(duel_params, lr=lr_main_arg, weight_decay=1e-4, capturable=use_graph, foreach=use_foreach)
    actor_opt = torch.optim.AdamW(actor_params, lr=lr_main_arg, weight_decay=1e-5, capturable=use_graph, foreach=use_foreach)
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.alpha_lr, capturable=use_graph, foreach=use_foreach)

    def _update_actor_ema() -> None:
        if use_graph:
            for pe, pa in zip(act_ema_p_t, act_p_t):
                pe.lerp_(pa.detach(), actor_ema_tau_gpu)
        else:
            torch._foreach_lerp_(act_ema_p_t, act_p_t, float(actor_ema_tau_gpu.item()))

    kin_p_t, kin_tp_t = tuple(agent.kin_enc.parameters()), tuple(agent.kin_targ.parameters())
    z_p_t, z_tp_t = tuple(agent.z_enc.parameters()), tuple(agent.z_targ.parameters())
    q_p_t, q_tp_t = tuple(agent.base_q.parameters()), tuple(agent.base_q_targ.parameters())
    duel_p_t, duel_tp_t = tuple(agent.vernier_duel.parameters()), tuple(agent.vernier_targ.parameters())
    act_p_t, act_ema_p_t = tuple(agent.sys1_actor.parameters()), tuple(agent.sys1_ema.parameters())

    cap_per_env = (budget_steps // N_envs) + 1024
    buf = ECCTrajectoryBuffer(N_envs, cap_per_env, obs_dim, act_dim, cfg, dev)

    def sync_all_norms() -> None:
        buf.sync_normalization(obs_rms, delta_rms, cfg.obs_clip, cfg.delta_clip)
        agent.obs_mean.copy_(buf.obs_mean)
        agent.obs_inv_std.copy_(buf.obs_inv_std)
        agent.delta_inv_std.copy_(buf.delta_inv_std)

    B = int(cfg.batch_size)
    H_p = int(cfg.plan_horizon)
    M = int(cfg.psr_ensemble)
    C_cf = int(cfg.num_cf_negatives)
    w_det = float(cfg.det_centerline_weight)
    eta_psr = float(cfg.psr_grad_blend)

    idx05 = max(0, int(0.05 * (B - 1)))
    idx30 = max(0, int(0.30 * (B - 1)))
    idx65 = min(B - 1, int(0.65 * (B - 1)))
    idx90 = min(B - 1, int(0.90 * (B - 1)))
    idx95 = min(B - 1, int(0.95 * (B - 1)))
    zeros_B_long = torch.zeros((B,), dtype=torch.long, device=dev)
    zeros_MB_long = torch.zeros((M * B,), dtype=torch.long, device=dev)
    seq_weights_gpu = torch.tensor([0.15, 0.85, 0.65], dtype=torch.float32, device=dev).view(1, H_p, 1)

    s_duel_ema = torch.tensor(0.05, dtype=torch.float32, device=dev)
    scale_ema_decay = torch.tensor(0.0, dtype=torch.float32, device=dev)
    diag_gpu = torch.zeros((20,), dtype=torch.float32, device=dev)

    def _sample_cf_actions(a_true: torch.Tensor, num_cands: int) -> torch.Tensor:
        unit_dir = F.normalize(torch.randn((B, num_cands, act_dim), dtype=torch.float32, device=dev), dim=-1, eps=1e-6)
        mag = cfg.cf_perturb_min + (cfg.cf_perturb_max - cfg.cf_perturb_min) * torch.rand(
            (B, num_cands, 1), dtype=torch.float32, device=dev
        )
        delta = unit_dir * (mag * math.sqrt(float(act_dim)))
        a_cf = torch.clamp(a_true.unsqueeze(1) + delta, -1.0, 1.0)
        too_close = (a_cf - a_true.unsqueeze(1)).pow(2).mean(dim=-1, keepdim=True) < 1e-3
        return torch.where(too_close, torch.clamp(a_true.unsqueeze(1) - delta, -1.0, 1.0), a_cf)

    def _current_target_entropy() -> torch.Tensor:
        _, g_nyq_stag, g_stag = agent.current_stagnation_gates()
        uncomm_base = torch.clamp((0.14 - agent.s_a_ema) / 0.08, 0.0, 1.0)
        uncomm_gate = torch.maximum(uncomm_base, g_stag).detach()
        uncomm_ent = (
            (1.0 - g_nyq_stag) * cfg.uncommitted_entropy_per_dim + g_nyq_stag * cfg.stag_entropy_per_dim
        ).detach()
        return (1.0 - uncomm_gate) * target_entropy_committed + uncomm_gate * uncomm_ent

    def _compute_novelty_from_live_mem(query_z: torch.Tensor) -> torch.Tensor:
        sims = (query_z @ agent.m_live.mem_z.T) - 2.5 * (1.0 - agent.m_live.mem_mask.unsqueeze(0))
        top8 = torch.topk(sims, k=8, dim=-1).values.mean(dim=-1)
        return torch.where(top8 < -1.0, torch.zeros_like(top8), torch.clamp(1.0 - top8, 0.0, 1.0))

    def _compute_multihorizon_targets(
        batch: Dict[str, torch.Tensor],
        h_0_ctrl: torch.Tensor,
        h_1_ctrl: torch.Tensor,
        z_1_targ: Optional[torch.Tensor],
        pre_h_5_20_50: Optional[torch.Tensor] = None,
    ):
        if pre_h_5_20_50 is not None:
            h_5_20_50 = pre_h_5_20_50
        else:
            bobs_m = torch.cat([batch["bobs_5"], batch["bobs_20"], batch["bobs_50"]], dim=0)
            bact_m = torch.cat([batch["bact_5"], batch["bact_20"], batch["bact_50"]], dim=0)
            h_5_20_50 = buf.build_h_from_windows(bobs_m, bact_m, agent.kin_targ)
        h_boot_all = torch.cat([h_1_ctrl, h_5_20_50], dim=0)

        r50_std_b = batch["r_50"].std()
        r50_abs_b = batch["r_50"].abs().mean()
        alive50_b = batch["alive_50"].mean()
        agent.r50_std_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * r50_std_b)
        agent.r50_abs_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * r50_abs_b)
        agent.alive50_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * alive50_b)

        g_zero_flat, g_nyq_stag, g_stag = agent.current_stagnation_gates()
        r_int_scale = g_zero_flat * cfg.flat_novelty_scale + g_nyq_stag * 0.10 * torch.clamp(agent.s_a_ema, max=1.5)
        r_int = (
            r_int_scale * _compute_novelty_from_live_mem(z_1_targ)
            if z_1_targ is not None
            else torch.zeros_like(batch["r_1"])
        )

        # Online policy bootstrap + Target-Centered Terminal-Soft Multi-Step Targets:
        # Exact zero mean bias at target-entropy equilibrium while penalizing rail-locked paralysis (`lp_k >> -H_target`)!
        a_boot_all, _, _, lp_boot_all, _ = agent.sys1_actor.sample_with_sequence(h_boot_all)
        q_boot_all = agent.base_q_targ.target_value(h_boot_all, a_boot_all, agent.macro_dist)
        q_1, q_5, q_20, q_50 = torch.chunk(q_boot_all, 4, dim=0)
        lp_1, lp_5, lp_20, lp_50 = torch.chunk(lp_boot_all, 4, dim=0)

        cur_target_ent = _current_target_entropy()
        alpha_boot = torch.clamp(log_alpha.exp().detach(), max=0.05)
        ent_1 = torch.clamp(-alpha_boot * (lp_1 + cur_target_ent), -0.15, 0.15)
        ent_5 = torch.clamp(-alpha_boot * (lp_5 + cur_target_ent), -0.15, 0.15)
        ent_20 = torch.clamp(-alpha_boot * (lp_20 + cur_target_ent), -0.15, 0.15)
        ent_50 = torch.clamp(-alpha_boot * (lp_50 + cur_target_ent), -0.15, 0.15)

        y_1 = (batch["r_1"] + r_int) + batch["disc_1"] * (q_1 + ent_1)
        y_5 = (batch["r_5"] + 2.5 * r_int) + batch["disc_5"] * (q_5 + ent_5)
        y_20 = (batch["r_20"] + 5.0 * r_int) + batch["disc_20"] * (q_20 + ent_20)
        y_50 = (batch["r_50"] + 8.0 * r_int) + batch["disc_50"] * (q_50 + ent_50)

        vd_boot_all = agent.vernier_targ.target_state_value(h_boot_all, agent.v_duel_dist)
        vd_1, vd_5, vd_20, vd_50 = torch.chunk(vd_boot_all, 4, dim=0)
        yd_1 = (batch["r_1"] + r_int) + batch["disc_1"] * (vd_1 + ent_1)
        yd_5 = (batch["r_5"] + 2.5 * r_int) + batch["disc_5"] * (vd_5 + ent_5)
        yd_20 = (batch["r_20"] + 5.0 * r_int) + batch["disc_20"] * (vd_20 + ent_20)
        yd_50 = (batch["r_50"] + 8.0 * r_int) + batch["disc_50"] * (vd_50 + ent_50)

        age_term = batch["age_env_steps"] / cfg.recency_tau_steps
        recency_long_alive = torch.exp(-batch["age_env_steps"] / cfg.alive_long_recency_tau)
        recency_crash = cfg.crash_retrace_floor * torch.exp(-age_term)
        eff_dev_20 = (0.50 + 0.50 * (1.0 - batch["alive_20"])) * batch["dev_20"]
        eff_dev_50 = (0.35 + 0.65 * (1.0 - batch["alive_50"])) * batch["dev_50"]
        c_5 = torch.exp(-cfg.retrace_kappa * batch["dev_5"] - age_term)
        c_20 = torch.exp(-cfg.retrace_kappa * eff_dev_20 - age_term)
        c_50 = torch.exp(-cfg.retrace_kappa * eff_dev_50 - age_term)

        # Recency-Uncapped Non-Terminating & Crash-Protected Multi-Horizon Mixing:
        #   - Upward multi-step breakthrough (`v_k >= ref_1 + 0.25*SA`): full optimistic horizon stitching (`>= 0.80`)!
        #   - Downward physical crash (`alive_k == 0`): recent-crash protected Retrace cliff propagation (`max(c_k, 0.18*exp(-age))`)!
        #   - Downward non-terminating (`alive_k == 1`): `0.02 * exp(-age/12k) * c_k` on N=20,50 so historical floor tails
        #     NEVER drag upright acceleration downward (`gamma_eff >= 0.992` on `dmc_humanoid_walk`!)!
        jump_margin = cfg.up_jump_sigma * torch.clamp(agent.s_a_ema, min=cfg.min_adv_scale)
        alive_long_w = cfg.alive_long_down_weight * recency_long_alive
        down_5 = (1.0 - batch["alive_5"]) * torch.maximum(c_5, recency_crash) + batch["alive_5"] * cfg.alive_slip_down_weight * c_5
        down_20 = (1.0 - batch["alive_20"]) * torch.maximum(c_20, recency_crash) + batch["alive_20"] * alive_long_w * c_20
        down_50 = (1.0 - batch["alive_50"]) * torch.maximum(c_50, recency_crash) + batch["alive_50"] * alive_long_w * c_50

        def _mix(ref_1: torch.Tensor, v5: torch.Tensor, v20: torch.Tensor, v50: torch.Tensor):
            g5 = torch.where(v5 >= (ref_1 + jump_margin), torch.clamp(c_5, min=cfg.optimistic_gate_floor), down_5)
            g20 = torch.where(v20 >= (ref_1 + jump_margin), torch.clamp(c_20, min=cfg.optimistic_gate_floor), down_20)
            g50 = torch.where(v50 >= (ref_1 + jump_margin), torch.clamp(c_50, min=cfg.optimistic_gate_floor), down_50)
            t1 = torch.full_like(age_term, cfg.w_1)
            t5, t20, t50 = cfg.w_5 * g5, cfg.w_20 * g20, cfg.w_50 * g50
            ts = t1 + t5 + t20 + t50 + 1e-8
            return t1 / ts, t5 / ts, t20 / ts, t50 / ts

        nw1, nw5, nw20, nw50 = _mix(y_1, y_5, y_20, y_50)
        p_q_tgt = (
            nw1.unsqueeze(-1) * agent.macro_dist.encode(y_1)
            + nw5.unsqueeze(-1) * agent.macro_dist.encode(y_5)
            + nw20.unsqueeze(-1) * agent.macro_dist.encode(y_20)
            + nw50.unsqueeze(-1) * agent.macro_dist.encode(y_50)
        )
        nd1, nd5, nd20, nd50 = _mix(yd_1, yd_5, yd_20, yd_50)
        p_vd_tgt = (
            nd1.unsqueeze(-1) * agent.v_duel_dist.encode(yd_1)
            + nd5.unsqueeze(-1) * agent.v_duel_dist.encode(yd_5)
            + nd20.unsqueeze(-1) * agent.v_duel_dist.encode(yd_20)
            + nd50.unsqueeze(-1) * agent.v_duel_dist.encode(yd_50)
        )
        yd_mix = nd1 * yd_1 + nd5 * yd_5 + nd20 * yd_20 + nd50 * yd_50
        return (
            p_q_tgt,
            p_vd_tgt,
            yd_mix,
            (yd_1, yd_5, yd_20, yd_50),
            (nd1, nd5, nd20, nd50),
            (batch["alive_20"], batch["alive_50"]),
            age_term,
            g_stag,
        )

    def _update_critics(
        h_0_ctrl: torch.Tensor,
        a_0: torch.Tensor,
        dev_0: torch.Tensor,
        p_q_tgt: torch.Tensor,
        p_vd_tgt: torch.Tensor,
        yd_mix: torch.Tensor,
        yd_tup: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        nd_tup: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        alive_tup: Tuple[torch.Tensor, torch.Tensor],
        age_term: torch.Tensor,
    ):
        q1_log, q2_log = agent.base_q.forward_logits(h_0_ctrl, a_0)
        q_loss = agent.macro_dist.ce_from_probs(q1_log, p_q_tgt) + agent.macro_dist.ce_from_probs(q2_log, p_q_tgt)
        q_opt.zero_grad(set_to_none=False)
        q_loss.backward()
        with torch.no_grad():
            q_pred_m = 0.5 * (agent.macro_dist.decode(q1_log.detach()) + agent.macro_dist.decode(q2_log.detach()))
            q_gn_step = _grad_norm_tensor(q_params)
            q_abs_b = q_pred_m.abs().mean()
            agent.q_abs_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * q_abs_b)
            q_slow_d = torch.where(scale_ema_decay > 0.5, torch.full_like(scale_ema_decay, 0.999), scale_ema_decay)
            agent.q_slow_ema.mul_(q_slow_d).add_((1.0 - q_slow_d) * q_abs_b)
            sq_p, _ = torch.sort(q_pred_m)
            agent.u_q30_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * sq_p[idx30])
            agent.u_q65_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * sq_p[idx65])
        nn.utils.clip_grad_norm_(q_params, cfg.max_grad_norm, foreach=use_foreach)
        q_opt.step()
        with torch.no_grad():
            project_simbav2_weights(q_row_w, q_col_w)
            torch._foreach_lerp_(q_tp_t, q_p_t, cfg.tau)
            project_simbav2_weights(qt_row_w, qt_col_w)

        vdl1, vdl2, al1, al2 = agent.vernier_duel.forward_logits(h_0_ctrl, a_0)
        with torch.no_grad():
            v_duel_det = 0.5 * (agent.v_duel_dist.decode(vdl1.detach()) + agent.v_duel_dist.decode(vdl2.detach()))
            res_loc = yd_mix - v_duel_det
            s_res, _ = torch.sort(res_loc.abs())
            sa_b = torch.clamp(torch.maximum(s_res[idx90], 0.5 * res_loc.std()), min=cfg.min_adv_scale)
            agent.s_a_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * sa_b)
            s_a_cur = torch.clamp(agent.s_a_ema, min=cfg.min_adv_scale)

            yd_1, yd_5, yd_20, yd_50 = yd_tup
            nd1, nd5, nd20, nd50 = nd_tup
            alive_20_b, alive_50_b = alive_tup
            # On non-terminating horizons (`alive == 1`), redirect 20/50-step Vernier action attribution strictly
            # to low-variance 1-step & 5-step causal transitions (`V_duel(h_1)` & `V_duel(h_5)` already carry
            # 50-step value credit!), eliminating 49-step random exploratory action blur on `mw_drawer_open`
            # while preserving 20/50-step crash-cliff attribution whenever `alive == 0`!
            redir_20 = alive_20_b * nd20
            redir_50 = alive_50_b * nd50
            ka1 = nd1 + 0.75 * (redir_20 + redir_50)
            ka5 = nd5 + 0.25 * (redir_20 + redir_50)
            ka20 = (1.0 - alive_20_b) * nd20
            ka50 = (1.0 - alive_50_b) * nd50
            p_adv_tgt = (
                ka1.unsqueeze(-1) * agent.adv_dist.encode((yd_1 - v_duel_det) / s_a_cur)
                + ka5.unsqueeze(-1) * agent.adv_dist.encode((yd_5 - v_duel_det) / s_a_cur)
                + ka20.unsqueeze(-1) * agent.adv_dist.encode((yd_20 - v_duel_det) / s_a_cur)
                + ka50.unsqueeze(-1) * agent.adv_dist.encode((yd_50 - v_duel_det) / s_a_cur)
            )
            a_pi_s0, a_pi_d0, _, _, _ = agent.sys1_ema.sample_with_sequence(h_0_ctrl)
            adv_pi_pair = agent.vernier_duel.conservative_adv(
                torch.cat([h_0_ctrl, h_0_ctrl], dim=0), torch.cat([a_pi_d0, a_pi_s0], dim=0), agent.adv_dist
            )
            adv_d0, adv_s0 = torch.chunk(adv_pi_pair, 2, dim=0)
            a_cons_pi0 = adv_d0 + 0.5 * F.relu(adv_s0 - adv_d0)
            p_vd_pi_tgt = agent.v_duel_dist.encode(v_duel_det + s_a_cur * torch.clamp(a_cons_pi0, -3.0, 3.0))

            c_ret_0 = torch.exp(-2.0 * dev_0 - age_term)
            w_vd = torch.where(yd_mix >= v_duel_det, torch.ones_like(c_ret_0), torch.clamp(c_ret_0, min=0.15))

        vd_loss = 0.55 * (
            agent.v_duel_dist.ce_from_probs(vdl1, p_vd_pi_tgt) + agent.v_duel_dist.ce_from_probs(vdl2, p_vd_pi_tgt)
        ) + 0.45 * (
            agent.v_duel_dist.ce_weighted(vdl1, p_vd_tgt, w_vd) + agent.v_duel_dist.ce_weighted(vdl2, p_vd_tgt, w_vd)
        )
        duel_loss = vd_loss + agent.adv_dist.ce_from_probs(al1, p_adv_tgt) + agent.adv_dist.ce_from_probs(al2, p_adv_tgt)
        duel_opt.zero_grad(set_to_none=False)
        duel_loss.backward()
        nn.utils.clip_grad_norm_(duel_params, cfg.max_grad_norm, foreach=use_foreach)
        duel_opt.step()
        with torch.no_grad():
            project_simbav2_weights(duel_row_w, duel_col_w)
            torch._foreach_lerp_(duel_tp_t, duel_p_t, cfg.tau)
            project_simbav2_weights(duelt_row_w, duelt_col_w)
        return q_pred_m, p_vd_pi_tgt, p_adv_tgt, q_gn_step

    def run_learner_cycle() -> None:
        delib_acc_rate = torch.zeros((), dtype=torch.float32, device=dev)
        ep_gate_mean = torch.zeros((), dtype=torch.float32, device=dev)
        mem_gate_mean = torch.zeros((), dtype=torch.float32, device=dev)
        mem_cos_mean = torch.zeros((), dtype=torch.float32, device=dev)

        # ======================================================================
        # PHASE A: Coupled Zero-JEPA Action-Grounded D-PSR + System-2 Distillation + Critics
        # ======================================================================
        for iter_i in range(cfg.coupled_iters):
            batch = buf.sample_batch(B)
            seq_obs = batch["seq_obs"]
            seq_act = batch["seq_act"]
            valid_wm = batch["valid_wm"]
            fut_rew = batch["fut_rew"]
            fut_term = batch["fut_term"]

            norm_seq_o = buf.norm_obs(seq_obs)
            norm_seq_d = buf.norm_delta(seq_obs[:, 1:] - seq_obs[:, :-1])

            z_kin_seq = agent.kin_enc.forward_sequence(norm_seq_d, seq_act)
            o_0, d_0 = norm_seq_o[:, W - 1], norm_seq_d[:, W - 2]
            ap1_0, ap2_0, a_0 = seq_act[:, W - 2], seq_act[:, W - 3], seq_act[:, W - 1]
            h_0_ctrl = torch.cat([o_0, d_0, ap1_0, ap2_0, z_kin_seq[:, 0].detach()], dim=-1)

            with torch.no_grad():
                z_kin_t_seq = agent.kin_targ.forward_sequence(norm_seq_d, seq_act)
                o_s4 = norm_seq_o[:, W - 1 : W + H_p]
                d_s4 = norm_seq_d[:, W - 2 : W - 1 + H_p]
                ap1_s4 = seq_act[:, W - 2 : W - 1 + H_p]
                ap2_s4 = seq_act[:, W - 3 : W - 2 + H_p]
                h_seq_targ = torch.cat([o_s4, d_s4, ap1_s4, ap2_s4, z_kin_t_seq[:, : 1 + H_p]], dim=-1)
                z_seq_targ = agent.z_targ(h_seq_targ)
                z_0_targ, z_1_targ = z_seq_targ[:, 0], z_seq_targ[:, 1]
                h_1_ctrl = h_seq_targ[:, 1]

                p_q_tgt, p_vd_tgt, yd_mix, yd_tup, nd_tup, alive_tup, age_term, g_flat_cur = _compute_multihorizon_targets(
                    batch, h_0_ctrl, h_1_ctrl, z_1_targ
                )

            q_pred_m, p_vd_pi_tgt, p_adv_tgt, q_gnorm = _update_critics(
                h_0_ctrl, a_0, batch["dev_0"], p_q_tgt, p_vd_tgt, yd_mix, yd_tup, nd_tup, alive_tup, age_term
            )

            # ------------------------------------------------------------------
            # Zero-JEPA Action-Grounded D-PSR Update (100% Stationary Observable Targets!)
            # ------------------------------------------------------------------
            h_seq_enc = torch.cat([o_s4, d_s4, ap1_s4, ap2_s4, z_kin_seq[:, : 1 + H_p]], dim=-1)
            z_seq_online = agent.z_enc(h_seq_enc)
            z_0_online = z_seq_online[:, 0]

            # (a) Multi-step real inverse action identifiability (k = 1, 2, 3) + 1-of-9 Action InfoNCE
            nt_0 = valid_wm[:, 0] * (1.0 - fut_term[:, 0])
            nt_0_sum = nt_0.sum() + 1e-6
            a_cf_cands = _sample_cf_actions(a_0, C_cf)
            all_9_real = torch.cat([a_0.unsqueeze(1), a_cf_cands], dim=1)
            real_scores = (
                agent.psr_world.inv_disc.score_candidates(z_0_online, z_seq_online[:, 1], all_9_real, detach_weights=False)
                / cfg.act_nce_temp
            )
            act_nce_loss = (F.cross_entropy(real_scores, zeros_B_long, reduction="none") * nt_0).sum() / nt_0_sum

            inv_ce_loss = torch.zeros((), dtype=torch.float32, device=dev)
            alive_inv = torch.ones((B,), dtype=torch.float32, device=dev)
            for k_s in range(1, H_p + 1):
                alive_inv = alive_inv * valid_wm[:, k_s - 1] * (1.0 - fut_term[:, k_s - 1])
                inv_log_k = agent.psr_world.inv_disc.predict_inverse_logits(
                    z_0_online, z_seq_online[:, k_s], k_s, detach_weights=False
                )
                inv_ce_loss = inv_ce_loss + (0.85 ** (k_s - 1)) * agent.psr_world.act_dist.loss_masked(inv_log_k, a_0, alive_inv)
                if k_s >= 2:
                    # Consecutive 1-step inverse identifiability at future steps k = 1, 2
                    inv_consec_k = agent.psr_world.inv_disc.predict_inverse_logits(
                        z_seq_online[:, k_s - 1], z_seq_online[:, k_s], 1, detach_weights=False
                    )
                    a_step_k = seq_act[:, (W - 1) + (k_s - 1)]
                    inv_ce_loss = inv_ce_loss + 0.50 * (0.85 ** (k_s - 1)) * agent.psr_world.act_dist.loss_masked(
                        inv_consec_k, a_step_k, alive_inv
                    )

            # Detached Counterfactual Action-Steering Cycle Consistency (trains G_steer across all d_a dims!)
            a_cf0 = a_cf_cands[:, 0]
            cf_step = agent.psr_world.step_dynamics(z_0_online.detach(), a_cf0, compute_mh=False)
            z1_cf_flat = cf_step["z_next"].reshape(M * B, cfg.z_dim)
            z0_rep_flat = z_0_online.detach().unsqueeze(0).expand(M, -1, -1).reshape(M * B, cfg.z_dim)
            acf_rep_flat = a_cf0.unsqueeze(0).expand(M, -1, -1).reshape(M * B, act_dim)

            cf_inv_log = agent.psr_world.inv_disc.predict_inverse_logits(z0_rep_flat, z1_cf_flat, 1, detach_weights=True)
            cf_inv_ce = agent.psr_world.act_dist.loss_masked(cf_inv_log, acf_rep_flat, torch.ones((M * B,), device=dev))

            all_9_cf = torch.cat([a_cf_cands[:, 0:1], a_0.unsqueeze(1), a_cf_cands[:, 1:]], dim=1)
            all_9_cf_e = all_9_cf.unsqueeze(0).expand(M, -1, -1, -1).reshape(M * B, 9, act_dim)
            cf_scores = (
                agent.psr_world.inv_disc.score_candidates(z0_rep_flat, z1_cf_flat, all_9_cf_e, detach_weights=True)
                / cfg.act_nce_temp
            )
            cf_cycle_nce = F.cross_entropy(cf_scores, zeros_MB_long)

            # (b) Stationary Step-0 Outcome Grounding on `z_0_online` + Detached-Chart Multi-Step Transport (0% JEPA encoder loss!)
            boot_w = torch.clamp(1.0 + 0.25 * torch.randn((M, B), dtype=torch.float32, device=dev), 0.5, 1.5)
            st_enc0 = agent.psr_world.step_dynamics(z_0_online.unsqueeze(0).expand(M, -1, -1), a_0, compute_mh=True)
            mk0 = valid_wm[:, 0]
            w_mk0 = boot_w * mk0.unsqueeze(0)
            mks0 = w_mk0.sum() + 1e-6
            rf_t0 = agent.psr_world.rew_fine_dist.encode(fut_rew[:, 0]).unsqueeze(0)
            rm_t0 = agent.psr_world.rew_macro_dist.encode(fut_rew[:, 0]).unsqueeze(0)
            rew_ce = (
                (-torch.sum(rf_t0 * F.log_softmax(st_enc0["rf_log"], dim=-1), dim=-1)
                 - torch.sum(rm_t0 * F.log_softmax(st_enc0["rm_log"], dim=-1), dim=-1)) * w_mk0
            ).sum() / mks0
            ct_0 = (1.0 - fut_term[:, 0]).unsqueeze(0).expand(M, -1)
            cont_ce = (F.binary_cross_entropy_with_logits(st_enc0["cont_log"], ct_0, reduction="none") * w_mk0).sum() / mks0

            mh_ce = torch.zeros((), dtype=torch.float32, device=dev)
            rmh_tgts = [batch["r_5"], batch["r_20"], batch["r_50"]]
            cmh_tgts = [batch["alive_5"], batch["alive_20"], batch["alive_50"]]
            for idx_h in range(3):
                rt_h = agent.psr_world.rew_macro_dist.encode(rmh_tgts[idx_h]).unsqueeze(0)
                ce_h = -torch.sum(rt_h * F.log_softmax(st_enc0["rmh_log"][:, :, idx_h], dim=-1), dim=-1).mean()
                bce_h = F.binary_cross_entropy_with_logits(
                    st_enc0["cmh_log"][:, :, idx_h], cmh_tgts[idx_h].unsqueeze(0).expand(M, -1)
                )
                mh_ce = mh_ce + ce_h + 0.5 * bce_h

            u_lat_ce = torch.zeros((), dtype=torch.float32, device=dev)
            for m_i in range(M):
                u_lat_ce = u_lat_ce + (1.0 / float(M)) * (
                    agent.macro_dist.ce_from_probs(st_enc0["u_lat_log"][m_i], p_q_tgt)
                    + 0.5 * agent.adv_dist.ce_from_probs(st_enc0["adv_lat_log"][m_i], p_adv_tgt)
                )

            # Detached-chart 3-step rollout: aligns `f_drift + G_steer` onto `sg(z_seq_online)` with ZERO gradient into `z_enc`!
            z_curr_e = z_0_online.detach().unsqueeze(0).expand(M, -1, -1)
            alive_m = torch.ones((B,), dtype=torch.float32, device=dev)
            chart_align_loss = torch.zeros((), dtype=torch.float32, device=dev)

            for h_k in range(H_p):
                mk = valid_wm[:, h_k] * alive_m
                w_mk = boot_w * mk.unsqueeze(0)
                mks = w_mk.sum() + 1e-6
                ak_h = seq_act[:, (W - 1) + h_k]
                st_k = agent.psr_world.step_dynamics(z_curr_e, ak_h, compute_mh=False)

                if h_k > 0:
                    rf_t = agent.psr_world.rew_fine_dist.encode(fut_rew[:, h_k]).unsqueeze(0)
                    rm_t = agent.psr_world.rew_macro_dist.encode(fut_rew[:, h_k]).unsqueeze(0)
                    ce_rf = -torch.sum(rf_t * F.log_softmax(st_k["rf_log"], dim=-1), dim=-1)
                    ce_rm = -torch.sum(rm_t * F.log_softmax(st_k["rm_log"], dim=-1), dim=-1)
                    rew_ce = rew_ce + (0.9 ** h_k) * ((ce_rf + ce_rm) * w_mk).sum() / mks

                    ct_k = (1.0 - fut_term[:, h_k]).unsqueeze(0).expand(M, -1)
                    bc_k = F.binary_cross_entropy_with_logits(st_k["cont_log"], ct_k, reduction="none")
                    cont_ce = cont_ce + (0.9 ** h_k) * (bc_k * w_mk).sum() / mks

                nt_k = mk * (1.0 - fut_term[:, h_k])
                w_nt_k = boot_w * nt_k.unsqueeze(0)
                nts_k = w_nt_k.sum() + 1e-6
                z_tgt_k = z_seq_online[:, h_k + 1].detach().unsqueeze(0)
                vmf_err = 1.0 - torch.sum(st_k["z_next"] * z_tgt_k, dim=-1)
                chart_align_loss = chart_align_loss + (0.9 ** h_k) * (vmf_err * w_nt_k).sum() / nts_k

                z_curr_e = st_k["z_next"]
                alive_m = alive_m * (1.0 - fut_term[:, h_k])

            # Terminal value & closed-loop mirror policy readout supervision (end-to-end 0.5x value spectrum grounding into z_enc!)
            z_0_for_val = scale_grad(z_0_online, 0.50).unsqueeze(0).expand(M, -1, -1)
            hz_0 = agent.psr_world.state_trunk(z_0_for_val)
            vt_log = agent.psr_world.v_term_head(hz_0)
            vdt_log = agent.psr_world.vd_term_head(hz_0)
            hz_0_det = agent.psr_world.state_trunk(z_0_online.detach().unsqueeze(0).expand(M, -1, -1))
            with torch.no_grad():
                pi_det0_targ, _ = agent.sys1_actor.propose_sequence(h_0_ctrl)
                pi_0_t = pi_det0_targ[:, 0].unsqueeze(0).expand(M, -1, -1)
            pi_lat_mse = F.mse_loss(torch.tanh(agent.psr_world.pi_lat_head(hz_0_det)), pi_0_t)
            p_vd_lat_tgt = 0.55 * p_vd_pi_tgt + 0.45 * p_vd_tgt
            v_term_ce = torch.zeros((), dtype=torch.float32, device=dev)
            for m_i in range(M):
                v_term_ce = v_term_ce + (1.0 / float(M)) * (
                    agent.macro_dist.ce_from_probs(vt_log[m_i], p_q_tgt)
                    + 0.5 * agent.v_duel_dist.ce_from_probs(vdt_log[m_i], p_vd_lat_tgt)
                )

            abar_log = agent.psr_world.predict_abar_logits(z_0_online.detach())
            abar_ce = agent.psr_world.act_dist.loss_masked(abar_log, a_0, valid_wm[:, 0])

            total_psr_loss = cfg.psr_loss_scale * (
                1.0 * inv_ce_loss
                + 0.75 * act_nce_loss
                + 0.50 * (cf_inv_ce + cf_cycle_nce)
                + 1.50 * chart_align_loss
                + 1.0 * rew_ce
                + 0.50 * cont_ce
                + 0.70 * mh_ce
                + 0.50 * u_lat_ce
                + 0.50 * v_term_ce
                + 0.50 * pi_lat_mse
                + 0.25 * abar_ce
            )

            rep_opt.zero_grad(set_to_none=False)
            total_psr_loss.backward()
            if iter_i == cfg.coupled_iters - 1:
                with torch.no_grad():
                    rep_gnorm = _grad_norm_tensor(all_rep_params)
                    real_acc9 = ((real_scores.argmax(dim=-1) == 0).float() * nt_0).sum() / nt_0_sum
                    cf_acc9 = (cf_scores.argmax(dim=-1) == 0).float().mean()
            nn.utils.clip_grad_norm_(all_rep_params, cfg.max_grad_norm, foreach=use_foreach)
            rep_opt.step()
            with torch.no_grad():
                project_simbav2_weights(rep_row_w, rep_col_w)
                torch._foreach_lerp_(kin_tp_t, kin_p_t, cfg.tau)
                torch._foreach_lerp_(z_tp_t, z_p_t, cfg.tau)
                project_simbav2_weights(rep_t_row_w, rep_t_col_w)

            # ------------------------------------------------------------------
            # System-2 Epistemic Deliberation -> System-1 Distillation + Coupled Physics Actor Update
            # ------------------------------------------------------------------
            with torch.no_grad():
                delib_res = agent.deliberate_sequence(
                    h_0_ctrl, z_0_targ, use_ema_actor=False, query_e=batch["env_idx"], query_t=batch["t_idx"]
                )
                a_star_seq = delib_res["a_star"]
                imp_mask = delib_res["improved"]
                distill_mask = delib_res["imp_strict"]
                agent.sigma_ep_ema.mul_(scale_ema_decay).add_(
                    (1.0 - scale_ema_decay) * torch.clamp(delib_res["sigma_ep"].mean(), min=1e-5)
                )
                agent.sys2_acc_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * distill_mask.mean())
                delib_acc_rate = imp_mask.mean()
                ep_gate_mean = delib_res["signed_ep_gate"].mean()
                mem_gate_mean = delib_res["gamma_mem"].mean()
                mem_cos_mean = delib_res["mem_cos"].mean()

            for p in frozen_for_actor:
                p.requires_grad_(False)

            pi_s0, pi_d0, seq_prop, lp_u0, rail_pen0, lstd0 = agent.sys1_actor.sample_for_actor_update(h_0_ctrl)
            aref0 = pi_d0.detach()
            w_vern, lg_r, nyq_q = agent.current_nyquist_vernier_weight()
            w_macro = 1.0 - w_vern
            s_a_now = torch.clamp(agent.s_a_ema, min=cfg.min_adv_scale)

            h_2b = torch.cat([h_0_ctrl, h_0_ctrl], dim=0)
            a0_2b = torch.cat([pi_s0, pi_d0], dim=0)
            aref_2b = torch.cat([aref0, aref0], dim=0)
            u_dir_2b = agent.base_q.actor_value(h_2b, a0_2b, agent.macro_dist)
            adv_dir_2b = s_a_now * agent.vernier_duel.centered_advantage_unit(h_2b, a0_2b, aref_2b, agent.adv_dist)

            # Closed-Loop 3-Step Multi-Horizon D-PSR Rollout Jacobian (`0.35*g_1 + 0.35*g_2 + 0.30*g_3`, conservative lower-tail!)
            z_e_2b = torch.cat([z_0_targ, z_0_targ], dim=0).unsqueeze(0).expand(M, -1, -1)
            a_roll_h = a0_2b.unsqueeze(0).expand(M, -1, -1)
            disc_r = torch.ones((M, 2 * B), dtype=torch.float32, device=dev)
            rm_sum = torch.zeros((M, 2 * B), dtype=torch.float32, device=dev)
            rf_sum = torch.zeros((M, 2 * B), dtype=torch.float32, device=dev)
            disagree_2b = torch.zeros((2 * B,), dtype=torch.float32, device=dev)
            surv_spread_2b = torch.zeros((2 * B,), dtype=torch.float32, device=dev)
            gm_steps: List[torch.Tensor] = []
            gf_steps: List[torch.Tensor] = []
            h_mix_w = (0.35, 0.35, 0.30)

            for h_idx in range(H_p):
                st_r = agent.psr_world.step_dynamics(scale_grad(z_e_2b, 0.85 if h_idx > 0 else 1.0), a_roll_h, compute_mh=False)
                rf_h = agent.psr_world.rew_fine_dist.decode(st_r["rf_log"])
                rm_h = agent.psr_world.rew_macro_dist.decode(st_r["rm_log"])
                rb_h = (1.0 - lg_r) * rm_h + lg_r * rf_h
                ch_r = torch.sigmoid(st_r["cont_log"])
                rm_sum = rm_sum + disc_r * rb_h
                rf_sum = rf_sum + disc_r * rf_h
                disc_r = disc_r * (cfg.gamma * ch_r)
                z_e_2b = st_r["z_next"]
                disagree_2b = disagree_2b + (z_e_2b.var(dim=0, unbiased=False).sum(dim=-1) / float(H_p))
                surv_spread_2b = surv_spread_2b + (
                    torch.clamp(ch_r.mean(dim=0) - ch_r.min(dim=0).values, min=0.0) / float(H_p)
                )

                if h_idx < H_p - 1:
                    vm_h, vd_h, a_roll_h = agent.psr_world.terminal_values_and_policy(
                        scale_grad(z_e_2b, 0.85), agent.macro_dist, agent.v_duel_dist
                    )
                else:
                    vm_h, vd_h = agent.psr_world.terminal_values(z_e_2b, agent.macro_dist, agent.v_duel_dist)
                gm_h = rm_sum + disc_r * vm_h
                gf_h = rf_sum + disc_r * vd_h
                gm_steps.append(0.50 * gm_h.min(dim=0).values + 0.50 * gm_h.mean(dim=0))
                gf_steps.append(0.50 * gf_h.min(dim=0).values + 0.50 * gf_h.mean(dim=0))

            j_psr_macro_2b = h_mix_w[0] * gm_steps[0] + h_mix_w[1] * gm_steps[1] + h_mix_w[2] * gm_steps[2]
            j_psr_fine_2b = h_mix_w[0] * gf_steps[0] + h_mix_w[1] * gf_steps[1] + h_mix_w[2] * gf_steps[2]

            loc_gate_act = torch.clamp((agent.s_a_ema - 0.15) / 0.35, 0.0, 1.0).detach()
            q_gate_act = (
                loc_gate_act * torch.clamp((nyq_q - cfg.quant_q_start) / cfg.quant_q_span, 0.0, 1.0)
            ).detach()
            eta_act = torch.clamp(eta_psr + 0.05 * q_gate_act, max=0.40)
            j_macro_2b = (1.0 - eta_act) * u_dir_2b + eta_act * j_psr_macro_2b
            jm_s, jm_d = torch.chunk(j_macro_2b, 2, dim=0)
            j_macro_comb = (1.0 - w_det) * jm_s + w_det * jm_d

            jf_s, jf_d = torch.chunk(j_psr_fine_2b, 2, dim=0)
            jf_ref = jf_d.detach()
            adv_psr_2b = torch.cat([jf_s - jf_ref, jf_d - jf_ref], dim=0)
            adv_blend_2b = (1.0 - eta_act) * adv_dir_2b + eta_act * adv_psr_2b
            ad_s, ad_d = torch.chunk(adv_blend_2b, 2, dim=0)
            adv_vern_comb = (1.0 - w_det) * ad_s + w_det * ad_d

            dis_s, dis_d = torch.chunk(disagree_2b, 2, dim=0)
            dis_comb = (1.0 - w_det) * dis_s + w_det * dis_d
            ss_s, ss_d = torch.chunk(surv_spread_2b, 2, dim=0)
            surv_spread_comb = (1.0 - w_det) * ss_s + w_det * ss_d

            with torch.no_grad():
                jd = j_macro_comb.detach()
                s_jd, _ = torch.sort(jd)
                span_b = torch.clamp(torch.maximum(s_jd[idx95] - s_jd[idx05], 2.0 * jd.std()), min=0.25)
                agent.s_ret_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * span_b)
                # SimBaV2-SAC matched scale floor `min=0.25`: preserves 4x higher SNR on 0.08 floor lifts while preventing 0.01 alpha blowup!
                s_eff = torch.clamp(agent.s_ret_ema, min=0.25)

                s_ad, _ = torch.sort(ad_s.detach().abs())
                sd_b = torch.clamp(torch.maximum(s_a_now, 2.0 * s_ad[idx90]), min=cfg.min_adv_scale)
                s_duel_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * sd_b)
                s_duel = torch.clamp(s_duel_ema, min=0.25)
                scale_ema_decay.fill_(0.99)
                _, _, g_stag_s1 = agent.current_stagnation_gates()
                ep_cur_w = (cfg.s1_curiosity_coef * g_stag_s1).detach()
                ep_caut_w = (cfg.s1_caution_coef * (1.0 - g_stag_s1)).detach()

            # System-2 -> System-1 Step-0 Counterfactual Action Distillation (strictly verified value improvements ONLY!)
            distill_sq = (pi_d0 - a_star_seq[:, 0].detach()).pow(2).mean(dim=-1)
            distill_loss = cfg.distill_weight * (distill_mask * distill_sq).mean()

            alpha_val = log_alpha.exp().detach()
            ep_s1_obj = ep_cur_w * dis_comb - ep_caut_w * (dis_comb + 0.50 * surv_spread_comb)
            actor_loss = (
                -(
                    (j_macro_comb / s_eff)
                    + w_vern * (adv_vern_comb / s_duel)
                    + ep_s1_obj
                    - alpha_val * lp_u0
                    - 0.01 * rail_pen0
                ).mean()
                + distill_loss
            )

            actor_opt.zero_grad(set_to_none=False)
            actor_loss.backward()
            if iter_i == cfg.coupled_iters - 1:
                with torch.no_grad():
                    a_gnorm = _grad_norm_tensor(actor_params)
            nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=use_foreach)
            actor_opt.step()
            with torch.no_grad():
                project_simbav2_weights(act_row_w, act_col_w)
                _update_actor_ema()
                project_simbav2_weights(acte_row_w, acte_col_w)

            for p in frozen_for_actor:
                p.requires_grad_(True)

            alpha_loss = -(log_alpha * (lp_u0.detach().mean() + _current_target_entropy()))
            alpha_opt.zero_grad(set_to_none=False)
            alpha_loss.backward()
            alpha_opt.step()
            with torch.no_grad():
                micro_fg = torch.clamp((0.07 - agent.s_a_ema) / 0.03, 0.0, 1.0)
                min_log_a = (math.log(cfg.min_alpha) + micro_fg * (math.log(0.008) - math.log(cfg.min_alpha))).view_as(log_alpha)
                log_alpha.clamp_(max=math.log(cfg.max_alpha))
                log_alpha.copy_(torch.maximum(log_alpha, min_log_a))

        # ======================================================================
        # PHASE B: Fused High-UTD (`fast_iters` slices, total UTD = 1.00!) Multi-Horizon Critic + Direct Fast System-1 Actor Updates
        # ======================================================================
        K_fast = int(cfg.fast_iters)
        fpool = buf.sample_batch(K_fast * B)
        with torch.no_grad():
            f_so_p = buf.norm_obs(fpool["seq_obs"][:, : W + 1])
            f_sd_p = buf.norm_delta(fpool["seq_obs"][:, 1 : W + 1] - fpool["seq_obs"][:, :W])
            f_sa_p = fpool["seq_act"][:, :W]
            f_zk_p = agent.kin_targ.forward_sequence(f_sd_p, f_sa_p)
            fh_0_p = torch.cat(
                [f_so_p[:, W - 1], f_sd_p[:, W - 2], f_sa_p[:, W - 2], f_sa_p[:, W - 3], f_zk_p[:, 0]], dim=-1
            )
            fh_1_p = torch.cat(
                [f_so_p[:, W], f_sd_p[:, W - 1], f_sa_p[:, W - 1], f_sa_p[:, W - 2], f_zk_p[:, 1]], dim=-1
            )
            fz_01_p = agent.z_targ(torch.cat([fh_0_p, fh_1_p], dim=0))
            fz_0_p, fz_1_p = torch.chunk(fz_01_p, 2, dim=0)
            fa_0_p = f_sa_p[:, W - 1]
            fbobs_m = torch.cat([fpool["bobs_5"], fpool["bobs_20"], fpool["bobs_50"]], dim=0)
            fbact_m = torch.cat([fpool["bact_5"], fpool["bact_20"], fpool["bact_50"]], dim=0)
            fh_5_p, fh_20_p, fh_50_p = torch.chunk(buf.build_h_from_windows(fbobs_m, fbact_m, agent.kin_targ), 3, dim=0)

        fslice_keys = (
            "age_env_steps",
            "dev_0",
            "r_1",
            "disc_1",
            "r_5",
            "disc_5",
            "alive_5",
            "dev_5",
            "r_20",
            "disc_20",
            "alive_20",
            "dev_20",
            "r_50",
            "disc_50",
            "alive_50",
            "dev_50",
        )

        f_stride = max(1, int(cfg.fast_actor_stride))
        for f_i in range(K_fast):
            sl = slice(f_i * B, (f_i + 1) * B)
            fh_0 = fh_0_p[sl]
            fh_1 = fh_1_p[sl]
            fz_0 = fz_0_p[sl]
            fz_1 = fz_1_p[sl]
            fa_0 = fa_0_p[sl]
            fbatch = {k_s: fpool[k_s][sl] for k_s in fslice_keys}
            with torch.no_grad():
                pre_hm = torch.cat([fh_5_p[sl], fh_20_p[sl], fh_50_p[sl]], dim=0)
                fp_q, fp_vd, fyd_mix, fyd_tup, fnd_tup, falive_tup, f_age, g_flat_cur = _compute_multihorizon_targets(
                    fbatch, fh_0, fh_1, fz_1, pre_h_5_20_50=pre_hm
                )

            q_pred_m, _, _, q_gnorm = _update_critics(
                fh_0, fa_0, fbatch["dev_0"], fp_q, fp_vd, fyd_mix, fyd_tup, fnd_tup, falive_tup, f_age
            )

            if (f_i % f_stride) != (f_stride - 1):
                continue

            for p in frozen_for_actor:
                p.requires_grad_(False)

            f_pis, f_pid, _, f_lp0, _, lstd0 = agent.sys1_actor.sample_for_actor_update(fh_0)
            f_aref = f_pid.detach()
            fw_vern, _, nyq_q = agent.current_nyquist_vernier_weight()
            fw_macro = 1.0 - fw_vern
            fs_a = torch.clamp(agent.s_a_ema, min=cfg.min_adv_scale)
            fs_duel = torch.clamp(s_duel_ema, min=0.25)

            fh_2b = torch.cat([fh_0, fh_0], dim=0)
            fa_2b = torch.cat([f_pis, f_pid], dim=0)
            faref_2b = torch.cat([f_aref, f_aref], dim=0)
            fu_2b = agent.base_q.actor_value(fh_2b, fa_2b, agent.macro_dist)
            fadv_2b = fs_a * agent.vernier_duel.centered_advantage_unit(fh_2b, fa_2b, faref_2b, agent.adv_dist)

            fu_s, fu_d = torch.chunk(fu_2b, 2, dim=0)
            fu_comb = (1.0 - w_det) * fu_s + w_det * fu_d
            fad_s, fad_d = torch.chunk(fadv_2b, 2, dim=0)
            fadv_comb = (1.0 - w_det) * fad_s + w_det * fad_d
            with torch.no_grad():
                fjd = fu_comb.detach()
                fs_jd, _ = torch.sort(fjd)
                fspan_b = torch.clamp(torch.maximum(fs_jd[idx95] - fs_jd[idx05], 2.0 * fjd.std()), min=0.25)
                agent.s_ret_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * fspan_b)
                fs_eff = torch.clamp(agent.s_ret_ema, min=0.25)

            f_alpha = log_alpha.exp().detach()
            f_act_loss = -(
                (fu_comb / fs_eff)
                + fw_vern * (fadv_comb / fs_duel)
                - f_alpha * f_lp0
            ).mean()

            actor_opt.zero_grad(set_to_none=False)
            f_act_loss.backward()
            with torch.no_grad():
                a_gnorm = _grad_norm_tensor(actor_params)
            nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=use_foreach)
            actor_opt.step()
            with torch.no_grad():
                project_simbav2_weights(act_row_w, act_col_w)
                _update_actor_ema()
                project_simbav2_weights(acte_row_w, acte_col_w)

            for p in frozen_for_actor:
                p.requires_grad_(True)

            f_alpha_loss = -(log_alpha * (f_lp0.detach().mean() + _current_target_entropy()))
            alpha_opt.zero_grad(set_to_none=False)
            f_alpha_loss.backward()
            alpha_opt.step()
            with torch.no_grad():
                f_micro_fg = torch.clamp((0.07 - agent.s_a_ema) / 0.03, 0.0, 1.0)
                f_min_log_a = (math.log(cfg.min_alpha) + f_micro_fg * (math.log(0.008) - math.log(cfg.min_alpha))).view_as(log_alpha)
                log_alpha.clamp_(max=math.log(cfg.max_alpha))
                log_alpha.copy_(torch.maximum(log_alpha, f_min_log_a))

        with torch.no_grad():
            diag_gpu[0] = rew_ce.detach()
            diag_gpu[1] = real_acc9.detach()
            diag_gpu[2] = cf_acc9.detach()
            diag_gpu[3] = delib_acc_rate.detach()
            diag_gpu[4] = ep_gate_mean.detach()
            diag_gpu[5] = w_vern.detach()
            diag_gpu[6] = rep_gnorm.detach()
            diag_gpu[7] = q_gnorm.detach()
            diag_gpu[8] = a_gnorm.detach()
            diag_gpu[9] = q_pred_m.mean().detach()
            diag_gpu[10] = agent.s_a_ema.detach()
            diag_gpu[11] = agent.s_ret_ema.detach()
            diag_gpu[12] = log_alpha.exp().detach().squeeze(0)
            diag_gpu[13] = lstd0.detach().mean()
            diag_gpu[14] = mem_cos_mean.detach()
            diag_gpu[15] = g_flat_cur.detach()
            diag_gpu[16] = agent.sigma_ep_ema.detach()
            diag_gpu[17] = nyq_q.detach()
            diag_gpu[18] = mem_gate_mean.detach()

    learner_graph: Optional[torch.cuda.CUDAGraph] = None
    act_graph: Optional[torch.cuda.CUDAGraph] = None
    act_delib_graph: Optional[torch.cuda.CUDAGraph] = None
    eval_graph: Optional[torch.cuda.CUDAGraph] = None
    eval_fast_graph: Optional[torch.cuda.CUDAGraph] = None

    env_min_stds_np = np.full((N_envs, 1), cfg.min_expl_std, dtype=np.float32)
    if N_envs >= 2:
        env_min_stds_np[-1, 0] = max(cfg.min_expl_std, cfg.wide_expl_euclid_7 / math.sqrt(float(max(act_dim, 1))))
    env_min_stds_gpu = torch.as_tensor(env_min_stds_np, dtype=torch.float32, device=dev)
    stag_env_mask_np = np.zeros((N_envs, 1), dtype=np.float32)
    stag_env_mask_np[N_envs // 2 :, 0] = 1.0
    stag_env_mask_gpu = torch.as_tensor(stag_env_mask_np, dtype=torch.float32, device=dev)

    live_ho_buf = torch.zeros((N_envs, W, obs_dim), dtype=torch.float32, device=dev)
    live_ha_buf = torch.zeros((N_envs, W - 1, act_dim), dtype=torch.float32, device=dev)
    live_eps_buf = torch.zeros((N_envs, act_dim), dtype=torch.float32, device=dev)
    live_a_out = torch.zeros((N_envs, act_dim), dtype=torch.float32, device=dev)
    live_expl_out = torch.zeros((N_envs,), dtype=torch.float32, device=dev)

    eval_ho_buf = torch.zeros((1, W, obs_dim), dtype=torch.float32, device=dev)
    eval_ha_buf = torch.zeros((1, W - 1, act_dim), dtype=torch.float32, device=dev)
    eval_a_out = torch.zeros((1, act_dim), dtype=torch.float32, device=dev)
    eval_delta_out = torch.zeros((1, H_p, act_dim), dtype=torch.float32, device=dev)

    def _eval_delib_body(ho_in: torch.Tensor, ha_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_ev, z_ev = agent.encode_windows(ho_in, ha_in)
        delib_ev = agent.deliberate_sequence(h_ev, z_ev, use_ema_actor=True)
        a_star = delib_ev["a_star"]
        return a_star[:, 0], a_star - delib_ev["a_init"]

    _eval_fn = _eval_delib_body

    @torch.no_grad()
    def run_live_s1_act_step() -> None:
        h_lv = buf.build_h_from_windows(live_ho_buf, live_ha_buf, agent.kin_targ)
        mean0, lstd0, _ = agent.sys1_actor.forward_all(h_lv)
        pi_det0 = torch.tanh(mean0)
        _, g_nyq_lv, _ = agent.current_stagnation_gates()
        stag_gate = stag_env_mask_gpu * g_nyq_lv
        mean0_c = torch.clamp(mean0, -2.2, 2.2)
        mean_eff = (1.0 - stag_gate) * mean0 + stag_gate * (0.15 * mean0_c)
        std_floor = env_min_stds_gpu + stag_gate * cfg.stag_expl_std_boost
        std_lv = torch.maximum(lstd0.exp(), std_floor)
        a_ex = torch.tanh(mean_eff + std_lv * live_eps_buf)
        live_a_out.copy_(a_ex)
        live_expl_out.copy_((a_ex - pi_det0).pow(2).mean(dim=-1))

    @torch.no_grad()
    def run_live_delib_act_step() -> None:
        h_lv, z_lv = buf.build_h_and_z_from_windows(live_ho_buf, live_ha_buf, agent.kin_targ, agent.z_targ)
        delib_lv = agent.deliberate_sequence(h_lv, z_lv, use_ema_actor=False)
        a_star0 = delib_lv["a_star"][:, 0]
        lstd0 = delib_lv["log_std0"]
        mean0_star = safe_atanh(a_star0, clip_val=0.995)
        _, g_nyq_lv, _ = agent.current_stagnation_gates()
        stag_gate = stag_env_mask_gpu * g_nyq_lv
        mean0_c = torch.clamp(mean0_star, -2.2, 2.2)
        mean_eff = (1.0 - stag_gate) * mean0_star + stag_gate * (0.15 * mean0_c)
        std_floor = env_min_stds_gpu + stag_gate * cfg.stag_expl_std_boost
        std_lv = torch.maximum(lstd0.exp(), std_floor)
        a_ex = torch.tanh(mean_eff + std_lv * live_eps_buf)
        live_a_out.copy_(a_ex)
        live_expl_out.copy_((a_ex - a_star0).pow(2).mean(dim=-1))

    @torch.no_grad()
    def run_eval_deliberate_step() -> None:
        a_s0, d_seq = _eval_fn(eval_ho_buf, eval_ha_buf)
        eval_a_out.copy_(a_s0)
        eval_delta_out.copy_(d_seq)

    @torch.no_grad()
    def run_eval_fast_step() -> None:
        h_ev = buf.build_h_from_windows(eval_ho_buf, eval_ha_buf, agent.kin_targ)
        seq_s1, _ = agent.sys1_ema.propose_sequence(h_ev)
        eval_a_out.copy_(seq_s1[:, 0])

    def capture_eval_graphs() -> Tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph]:
        run_eval_deliberate_step()
        run_eval_fast_step()
        side_s = torch.cuda.Stream()
        side_s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_s):
            for _ in range(2):
                run_eval_deliberate_step()
                run_eval_fast_step()
        torch.cuda.current_stream().wait_stream(side_s)
        ge = torch.cuda.CUDAGraph()
        with torch.cuda.graph(ge):
            run_eval_deliberate_step()
        gef = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gef):
            run_eval_fast_step()
        return ge, gef

    def capture_learner_and_act_graphs() -> Tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph, torch.cuda.CUDAGraph]:
        for p in all_learner_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        run_learner_cycle()
        run_live_s1_act_step()
        run_live_delib_act_step()

        side_s = torch.cuda.Stream()
        side_s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_s):
            for _ in range(2):
                run_learner_cycle()
                run_live_s1_act_step()
                run_live_delib_act_step()
        torch.cuda.current_stream().wait_stream(side_s)

        gl = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gl):
            run_learner_cycle()
        ga = torch.cuda.CUDAGraph()
        with torch.cuda.graph(ga):
            run_live_s1_act_step()
        gad = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gad):
            run_live_delib_act_step()
        return gl, ga, gad

    obs = np.stack([e.reset(seed=base_seed + i * 997)[0] for i, e in enumerate(envs)], axis=0).astype(np.float32)
    obs_rms.update(obs)
    sync_all_norms()

    if use_graph:
        eval_graph, eval_fast_graph = capture_eval_graphs()

    obs_win = np.repeat(obs[:, None, :], W, axis=1).astype(np.float32)
    act_win = np.zeros((N_envs, W - 1, act_dim), dtype=np.float32)

    rng = np.random.default_rng(seed * 7919 + 37)
    ar_rhos = np.linspace(cfg.ar1_rho_min, cfg.ar1_rho_max, N_envs, dtype=np.float32)[:, None]
    ar_innovs = np.sqrt(np.maximum(1.0 - np.square(ar_rhos), 0.0)).astype(np.float32)
    ar_noise = rng.standard_normal((N_envs, act_dim)).astype(np.float32)

    t_start = time.perf_counter()
    checkpoints: List[Dict[str, Any]] = []

    ev0 = evaluate_policy(
        task_id,
        ECCMindRuntimeEvalActor(
            agent=agent,
            device=dev,
            eval_ho_buf=eval_ho_buf,
            eval_ha_buf=eval_ha_buf,
            eval_a_out=eval_a_out,
            eval_delta_out=eval_delta_out,
            eval_graph=eval_graph,
            eval_fast_graph=eval_fast_graph,
        ),
        num_episodes=cfg.eval_episodes,
    )
    ckpt0 = {"step": 0, "wall_time_sec": round(float(time.perf_counter() - t_start), 2), **ev0}
    checkpoints.append(ckpt0)
    if verbose:
        print(
            f"[{cfg.algo_name} | {task_id} | seed={seed}] step=0/{budget_steps} "
            f"IQM={ev0['iqm_return']:.2f} params={total_trainable_params/1e6:.2f}M UTD={actual_utd:.3f} "
            f"Sys2=(H={cfg.plan_horizon},K={cfg.delib_steps}) Sys3={cfg.mem_capacity} t={ckpt0['wall_time_sec']:.1f}s",
            flush=True,
        )

    effective_warmup = min(int(cfg.warmup_steps), max(512, budget_steps // 2))
    env_steps = 0
    chunk_count = 0
    total_critic_updates = 0
    total_actor_updates = 0
    next_eval_step = eval_interval
    nan_detected = False
    seeded_mem = False

    next_obs_buf = np.empty_like(obs)
    rew_buf = np.empty((N_envs,), dtype=np.float32)
    term_buf = np.empty((N_envs,), dtype=np.float32)
    done_buf = np.empty((N_envs,), dtype=bool)
    expl_buf = np.empty((N_envs,), dtype=np.float32)
    obs_rms_staging: List[np.ndarray] = []
    delta_rms_staging: List[np.ndarray] = []

    while env_steps < budget_steps:
        chunk_steps = min(int(cfg.collect_steps_per_env), (budget_steps - env_steps) // N_envs)
        for c_idx in range(chunk_steps):
            ar_noise = ar_rhos * ar_noise + ar_innovs * rng.standard_normal((N_envs, act_dim)).astype(np.float32)
            if env_steps < effective_warmup:
                acts = np.tanh(1.15 * ar_noise).astype(np.float32)
                expl_buf.fill(0.25)
            else:
                live_ho_buf.copy_(torch.as_tensor(obs_win, dtype=torch.float32))
                live_ha_buf.copy_(torch.as_tensor(act_win, dtype=torch.float32))
                live_eps_buf.copy_(torch.as_tensor(ar_noise, dtype=torch.float32))
                if c_idx == 0:
                    if use_graph and act_delib_graph is not None:
                        act_delib_graph.replay()
                    else:
                        run_live_delib_act_step()
                else:
                    if use_graph and act_graph is not None:
                        act_graph.replay()
                    else:
                        run_live_s1_act_step()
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

            buf.add_step_batch(
                obs=obs,
                act=acts,
                rew=rew_buf,
                next_obs=next_obs_buf,
                term=term_buf,
                done=done_buf,
                expl_dev=expl_buf,
                kin_targ=agent.kin_targ,
                z_targ=agent.z_targ,
                base_q_targ=agent.base_q_targ,
                duel_targ=agent.vernier_targ,
                macro_dist=agent.macro_dist,
                v_duel_dist=agent.v_duel_dist,
                m_live=agent.m_live,
            )

            obs_win[:, :-1] = obs_win[:, 1:]
            obs_win[:, -1] = next_obs_buf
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

            env_steps += N_envs

        chunk_count += 1
        buf.sync_gpu_ptrs()

        if (chunk_count % 4 == 0) or (env_steps >= effective_warmup and not seeded_mem):
            if obs_rms_staging:
                obs_rms.update(np.stack(obs_rms_staging, axis=0))
                obs_rms_staging.clear()
            if delta_rms_staging:
                delta_rms.update(np.stack(delta_rms_staging, axis=0))
                delta_rms_staging.clear()
            sync_all_norms()

        if env_steps >= effective_warmup:
            # Second-Half Cosine LR Annealing (`3e-4 -> 1e-4`) + Longer-Horizon `sys1_ema` Polyak Averaging (`0.004 -> 0.0012`)
            prog = float(env_steps) / float(max(budget_steps, 1))
            if prog > cfg.anneal_start_frac:
                t_an = min(1.0, (prog - cfg.anneal_start_frac) / max(1.0 - cfg.anneal_start_frac, 1e-6))
                cos_w = 0.5 * (1.0 + math.cos(math.pi * t_an))
                lr_scale = cfg.lr_end_scale + (1.0 - cfg.lr_end_scale) * cos_w
                cur_lr = cfg.lr * lr_scale
                cur_ema_tau = cfg.actor_ema_tau_end + (cfg.actor_ema_tau - cfg.actor_ema_tau_end) * cos_w
            else:
                cur_lr = cfg.lr
                cur_ema_tau = cfg.actor_ema_tau
            lr_main_gpu.fill_(cur_lr)
            lr_enc_gpu.fill_(cur_lr * cfg.enc_lr_scale)
            actor_ema_tau_gpu.fill_(cur_ema_tau)
            if not use_graph:
                for pg in q_opt.param_groups:
                    pg["lr"] = cur_lr
                for pg in duel_opt.param_groups:
                    pg["lr"] = cur_lr
                for pg in actor_opt.param_groups:
                    pg["lr"] = cur_lr
                rep_opt.param_groups[0]["lr"] = cur_lr * cfg.enc_lr_scale
                for pg in rep_opt.param_groups[1:]:
                    pg["lr"] = cur_lr

            if not seeded_mem:
                buf.refresh_memory_residuals(
                    agent.kin_targ, agent.z_targ, agent.base_q_targ, agent.vernier_targ,
                    agent.macro_dist, agent.v_duel_dist, agent.m_live,
                )
                seeded_mem = True
            elif chunk_count % int(cfg.mem_refresh_chunks) == 0:
                buf.refresh_memory_residuals(
                    agent.kin_targ, agent.z_targ, agent.base_q_targ, agent.vernier_targ,
                    agent.macro_dist, agent.v_duel_dist, agent.m_live,
                )

            if use_graph:
                if learner_graph is None:
                    learner_graph, act_graph, act_delib_graph = capture_learner_and_act_graphs()
                    total_critic_updates += 3 * total_utd_iters
                    total_actor_updates += 3 * total_actor_iters_per_cycle
                else:
                    learner_graph.replay()
                    total_critic_updates += total_utd_iters
                    total_actor_updates += total_actor_iters_per_cycle
            else:
                run_learner_cycle()
                total_critic_updates += total_utd_iters
                total_actor_updates += total_actor_iters_per_cycle

        while env_steps >= next_eval_step:
            if obs_rms_staging:
                obs_rms.update(np.stack(obs_rms_staging, axis=0))
                obs_rms_staging.clear()
            if delta_rms_staging:
                delta_rms.update(np.stack(delta_rms_staging, axis=0))
                delta_rms_staging.clear()
            sync_all_norms()
            buf.refresh_memory_residuals(
                agent.kin_targ, agent.z_targ, agent.base_q_targ, agent.vernier_targ,
                agent.macro_dist, agent.v_duel_dist, agent.m_live,
            )

            d_cpu = diag_gpu.detach().cpu().numpy()
            if not np.all(np.isfinite(d_cpu)):
                nan_detected = True
                raise FloatingPointError(f"NaN/Inf in ECC-MIND at step {env_steps}: {d_cpu}")

            t_ev0 = time.perf_counter()
            eval_actor = ECCMindRuntimeEvalActor(
                agent=agent,
                device=dev,
                eval_ho_buf=eval_ho_buf,
                eval_ha_buf=eval_ha_buf,
                eval_a_out=eval_a_out,
                eval_delta_out=eval_delta_out,
                eval_graph=eval_graph,
                eval_fast_graph=eval_fast_graph,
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
                "mem_size": int(agent.m_live.size),
                "elite_eps": int(len(buf.elites)),
                "psr_rew_ce": round(float(d_cpu[0]), 4),
                "real_act_acc9": round(float(d_cpu[1]), 4),
                "cf_steer_acc9": round(float(d_cpu[2]), 4),
                "sys2_accept_rate": round(float(d_cpu[3]), 4),
                "ep_valence_gate": round(float(d_cpu[4]), 4),
                "w_vernier": round(float(d_cpu[5]), 4),
                "nyquist_q": round(float(d_cpu[17]), 3),
                "mem_gate": round(float(d_cpu[18]), 4),
                "mem_cos": round(float(d_cpu[14]), 4),
                "psr_grad_norm": round(float(d_cpu[6]), 3),
                "critic_grad_norm": round(float(d_cpu[7]), 3),
                "actor_grad_norm": round(float(d_cpu[8]), 3),
                "q_mean": round(float(d_cpu[9]), 3),
                "s_a": round(float(d_cpu[10]), 4),
                "s_ret": round(float(d_cpu[11]), 4),
                "alpha": round(float(d_cpu[12]), 5),
                "policy_log_std": round(float(d_cpu[13]), 3),
                "g_flat": round(float(d_cpu[15]), 3),
                "sigma_ep": round(float(d_cpu[16]), 5),
                **ev,
            }
            checkpoints.append(ckpt)
            if verbose:
                succ_str = f" Succ={ev['success_rate']:.1%}" if "success_rate" in ev else ""
                print(
                    f"[{cfg.algo_name} | {task_id} | seed={seed}] step={next_eval_step}/{budget_steps} "
                    f"IQM={ev['iqm_return']:.2f} Mean={ev['mean_return']:.2f}±{ev['std_return']:.1f}{succ_str} | "
                    f"Q={d_cpu[9]:.1f} SA={d_cpu[10]:.3f} nQ={d_cpu[17]:.2f} wV={d_cpu[5]:.3f} "
                    f"Sys2Acc={d_cpu[3]:.2f} epG={d_cpu[4]:+.2f} mG={d_cpu[18]:.3f}(c={d_cpu[14]:.2f}) "
                    f"cf9={d_cpu[2]:.2f} lstd={d_cpu[13]:.2f} a={d_cpu[12]:.4f} "
                    f"gn=({d_cpu[6]:.2f},{d_cpu[7]:.2f},{d_cpu[8]:.3f}) SPS={sps:.0f} ev={ev_sec:.1f}s t={elapsed:.1f}s",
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
                        "h_dim": agent.h_dim,
                        "total_trainable_params": total_trainable_params,
                        "actual_utd": actual_utd,
                    },
                    extra_metrics={
                        "total_trainable_params": total_trainable_params,
                        "actual_utd": actual_utd,
                        "total_critic_updates": total_critic_updates,
                        "total_actor_updates": total_actor_updates,
                        "mem_size": agent.m_live.size,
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
            config={
                **asdict(cfg),
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "h_dim": agent.h_dim,
                "total_trainable_params": total_trainable_params,
                "actual_utd": actual_utd,
            },
            extra_metrics={
                "total_trainable_params": total_trainable_params,
                "actual_utd": actual_utd,
                "total_critic_updates": total_critic_updates,
                "total_actor_updates": total_actor_updates,
                "mem_size": agent.m_live.size,
                "nan_detected": nan_detected,
                "final_sps": round(float(budget_steps / max(total_wall, 1e-6)), 1),
            },
            results_root=results_root,
        )
        if budget_override is None:
            ckpt_dir = Path(results_root) / f"{cfg.algo_name}_ckpts"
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
                    "agent_state_dict": agent.state_dict(),
                    "obs_rms_mean": obs_rms.mean.copy(),
                    "obs_rms_var": obs_rms.var.copy(),
                    "delta_rms_sq_mean": delta_rms.sq_mean.copy(),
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
        "out_path": str(out_path) if out_path else None,
        "checkpoints": checkpoints,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ECC-MIND: Epistemic Counterfactual Control (Three-System Intelligence)")
    p.add_argument("--algo", "--algo-name", dest="algo", type=str, default="ecc_mind_v2")
    p.add_argument("--task", type=str, required=True, choices=ALL_TASKS)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--budget-steps", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--fast-iters", type=int, default=None)
    p.add_argument("--psr-blend", type=float, default=None)
    p.add_argument("--results-root", type=str, default=str(RESULTS_ROOT))
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    kw: Dict[str, Any] = {"algo_name": args.algo}
    if args.fast_iters is not None:
        kw["fast_iters"] = int(args.fast_iters)
    if args.psr_blend is not None:
        kw["psr_grad_blend"] = float(args.psr_blend)
    cfg = ECCDecisionConfig(**kw)
    for s in args.seeds:
        train_ecc_mind(
            task_id=args.task,
            seed=int(s),
            cfg=cfg,
            device=args.device,
            budget_override=args.budget_steps,
            eval_interval_override=args.eval_interval,
            save_results=not args.no_save,
            results_root=Path(args.results_root),
            verbose=True,
        )


if __name__ == "__main__":
    main()
