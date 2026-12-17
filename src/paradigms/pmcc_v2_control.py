"""
PMCC v2: Product-Sphere Precision-Balanced Multi-Horizon Causal Control (`src/paradigms/pmcc_v2_control.py`).

Principled First-Principles 3-Module Architecture Addressing All 4 Variance & Representation Laws:
  1. Unified Product-Sphere Causal State Shared Identically Across Prediction, Value, and Action (Zero Pose Shortcut):
       `z_t^ctrl = sqrt(D_ctrl) * [sqrt(0.60) * u_tilde_t, sqrt(0.20) * c_t^EMA, sqrt(0.20) * h_t^EMA] in sqrt(D_ctrl) S^{D_ctrl - 1}`
     - `u_tilde_t = SphereNorm([u_t / sqrt(d_u), 1])` preserves 100% lossless instantaneous `[o_t, delta_o_t, a_{t-1}, a_{t-2}]`.
     - `c_t = Phi_sys(delta_o_{t-6:t}, a_{t-7:t-1}) in S^{31}` sees ONLY finite-difference interaction history (never static pose `o_t`),
       supervised by 1-step forward acceleration identification `hat_delta_o_{t+1}(c_t, sg(o_t), delta_o_t, a_t)` so hidden
       `(mass, friction, motor_gain, qvel)` cannot be bypassed by a pose-identity shortcut.
     - `h_t = Psi_psi(u_tilde_t, c_t) in S^{255}` (`256D`) is the unified multi-horizon predictive & value-aligned latent state.

  2. Structurally Causal (Action-Steerable) Centered Dynamics on `S^{255}`:
       `hat_h_{t+1} = SphereNorm(h_t + f_drift(h_t) + [g_steer(h_t, a_t) - g_steer(h_t, 0)])`
     - Exact zero action effect when `a_t == 0` (`||Delta_h_steer(h_t, 0)|| == 0` bitwise), preventing passive inertia from
       explaining away action effects, paired with multi-step (`k = 1, 2, 3`) inverse action identifiability `I_psi(h_t, h_{t+k}) -> a_t`.

  3. Principled Hyperspherical Normalization (`SimBaV2`) + Collapse-Free Correlation Isotropy Regularization:
     - Optional full `SimBaV2` post-update unit-row weight projection (`W <- W / ||W||_2`) + geodesic spherical LERP blocks +
       dimension-invariant Dual-Sphere Critic (`c_s = sqrt(d_s), c_a = sqrt(d_a)`).
     - Soft off-diagonal correlation whitening `lambda_iso * ||Corr(c_t) - I||_{off}^2` (`0` VICReg cliff-flattening, `0` InfoNCE gait repulsion).

  4. Principled Three-Objective Balance Law + Clean Target Separation + Parameter-Free Antithetic `+/- eps` Action Gradient:
     - Relative-Precision Gradient Projection at `h_t`:
         `||grad_{h_t} L_val||_2 <= (rho_max / (1 + 2 * sigma_TD^2)) * ||grad_{h_t} L_phys||_EMA` (`rho_max = 0.20`)
       via single-pass CUDAGraph-safe autograd hooks (`PhysGradTrack` & `RelPrecisionGradProject`).
     - Separates continuous sampled-horizon spectrum `V_bar_psi(h_t, H)` (`H ~ LogUniform{1..100}`) from crash-filtered on-policy
       3-step MVE rollout value `V_ctrl(h_t)` (trained strictly on `p_ctrl_mix` with `2.80` non-terminating wipeout truncation).
     - Unbiased antithetic variational action evaluation `0.5 * [J(tanh(mu + sigma*eps)) + J(tanh(mu - sigma*eps))]` (`0` hand-picked weights).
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
    BatchedSimBaV2UnitLinear,
    SimBaV2LERPBlock,
    SimBaV2UnitLinear,
    collect_projected_weights,
    hypersphere_norm,
    project_simbav2_weights,
)
from src.common.building_blocks import RunningMeanStd, SimBaTrunk, set_global_seed
from src.envs.suite import ALL_TASKS, TASK_SPECS, make_env
from src.eval.protocol import RESULTS_ROOT, EvalActor, evaluate_policy, save_run_result
from src.paradigms.amhc_control import (
    AMHCTrajectoryBuffer,
    BatchedEnsembleLinear,
    BatchedEnsembleSimBaBlock,
    EnsembleLayerNorm,
    ExactSymExpCategorical,
    LinearActionCategorical,
    LiveEpisodicSurpriseMemory,
    ZeroCenteredRMS,
    _grad_norm_tensor,
    scale_grad,
)
from src.paradigms.verify_multi_horizon_sampling import (
    HorizonFourierEmbed,
    PROBE_HORIZONS,
    sample_random_horizons_from_buffer,
)

VALID_PMCC_V2_ARMS = (
    "v2_base_fixes",
    "v2_rel_grad_iso",
    "v2_hybrid_simbav2_ctrl",
    "v2_full_simbav2",
)


@dataclass
class PMCCV2Config:
    algo_name: str = "pmcc_v2"
    arm: str = "v2_rel_grad_iso"
    history_len: int = 8

    sys_dim: int = 32
    latent_dim: int = 256
    hist_hidden_dim: int = 160
    enc_hidden_dim: int = 256
    dyn_hidden_dim: int = 256
    control_hidden_dim: int = 384
    num_blocks: int = 2
    ensemble_size: int = 2
    phys_horizon: int = 3

    beta_unc: float = 0.15
    rate_loss_weight: float = 0.25
    rel_val_rho_max: float = 0.20
    iso_reg_weight: float = 0.015
    gamma: float = 0.99

    num_bins: int = 101
    vmin_symlog: float = -10.0
    vmax_symlog: float = 10.0
    atom_scale: float = 1.0
    rate_bins: int = 255
    rate_symlog_max: float = 13.0
    rate_atom_scale: float = 0.02
    target_smooth_eps: float = 0.04

    lr: float = 3e-4
    enc_lr_scale: float = 0.6
    tau: float = 0.005
    actor_ema_tau: float = 0.004
    max_grad_norm: float = 10.0
    batch_size: int = 256
    num_envs: int = 8
    update_every_env_steps: int = 16
    iters_per_update: int = 2
    warmup_steps: int = 4_000
    recent_window_per_env: int = 3_000
    recent_batch_frac: float = 0.60
    use_cuda_graph: bool = True

    ar1_rho_min: float = 0.25
    ar1_rho_max: float = 0.90
    min_expl_std: float = 0.06
    init_alpha: float = 0.015
    alpha_min: float = 1e-4
    alpha_max: float = 0.25
    entropy_base_per_dim: float = -0.56
    entropy_logdim_slope: float = -0.06
    entropy_min_per_dim: float = -0.70
    log_std_min: float = -5.0
    log_std_max: float = 1.2
    obs_clip: float = 10.0
    delta_clip: float = 5.0

    mem_capacity: int = 8_192
    k_mem: int = 32
    eval_episodes: int = 16


# =============================================================================
# Single-Pass CUDAGraph-Safe Relative-Precision Gradient Balancing Hooks
# =============================================================================


class _PhysGradTrackFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, phys_gn_ema: torch.Tensor, last_phys_gn: torch.Tensor) -> torch.Tensor:
        ctx.phys_gn_ema = phys_gn_ema
        ctx.last_phys_gn = last_phys_gn
        return h

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        with torch.no_grad():
            gn = torch.linalg.vector_norm(grad_out, dim=-1).mean().clamp_min(1e-6)
            ctx.last_phys_gn.copy_(gn)
            ctx.phys_gn_ema.lerp_(gn, 0.05)
        return grad_out, None, None


class _RelPrecisionGradProjectFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        phys_gn_ema: torch.Tensor,
        td_unc_ema: torch.Tensor,
        last_val_gn_post: torch.Tensor,
        rho_max: float,
    ) -> torch.Tensor:
        ctx.phys_gn_ema = phys_gn_ema
        ctx.td_unc_ema = td_unc_ema
        ctx.last_val_gn_post = last_val_gn_post
        ctx.rho_max = float(rho_max)
        return h

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        with torch.no_grad():
            val_gn = torch.linalg.vector_norm(grad_out, dim=-1).mean().clamp_min(1e-6)
            prec_gate = ctx.rho_max / (1.0 + 2.0 * torch.clamp(ctx.td_unc_ema, min=0.0))
            max_allowed = prec_gate * torch.clamp(ctx.phys_gn_ema, min=1e-5)
            scale = torch.clamp(max_allowed / val_gn, max=1.0)
            ctx.last_val_gn_post.copy_(val_gn * scale)
        return grad_out * scale, None, None, None, None


def track_phys_grad(h: torch.Tensor, phys_gn_ema: torch.Tensor, last_phys_gn: torch.Tensor) -> torch.Tensor:
    return _PhysGradTrackFn.apply(h, phys_gn_ema, last_phys_gn)


def project_rel_val_grad(
    h: torch.Tensor,
    phys_gn_ema: torch.Tensor,
    td_unc_ema: torch.Tensor,
    last_val_gn_post: torch.Tensor,
    rho_max: float,
) -> torch.Tensor:
    return _RelPrecisionGradProjectFn.apply(h, phys_gn_ema, td_unc_ema, last_val_gn_post, rho_max)


def off_diag_corr_loss(x: torch.Tensor) -> torch.Tensor:
    """
    Dimension-invariant off-diagonal correlation penalty `(1 / D) * sum_{i != j} Corr(x)_{i,j}^2`.
    Gives O(1) per-coordinate isotropy gradient across both `32D` `c_t` and `256D` `h_t`, with zero variance-expansion
    cliff-flattening (`VICReg`) and zero periodic-gait false-negative repulsion (`InfoNCE`).
    """
    B, D = x.shape
    xc = x - x.mean(dim=0, keepdim=True)
    xn = xc * torch.rsqrt(xc.pow(2).mean(dim=0, keepdim=True) + 1e-4)
    corr = (xn.t() @ xn) / float(max(B, 1))
    diag = torch.diagonal(corr)
    off_sq = corr.pow(2).sum() - diag.pow(2).sum()
    return off_sq / float(max(D, 1))


def dim_invariant_polar_sphere(x: torch.Tensor, dim_d: int) -> torch.Tensor:
    """Injective dimension-invariant polar embedding `[x / sqrt(d), 1] / ||...||_2 in S^d` (zero tensor allocation)."""
    inv_rt = 1.0 / math.sqrt(float(max(dim_d, 1)))
    return hypersphere_norm(F.pad(x * inv_rt, (0, 1), value=1.0))


# =============================================================================
# Dimension-Invariant SimBaV2 Hyperspherical Trunks (Unit-Sphere Input Ready)
# =============================================================================


class UnitSphereSimBaV2Trunk(nn.Module):
    """SimBaV2 Trunk operating directly on an already unit-normalized hyperspherical input `x_unit in S^{in_dim - 1}`."""

    def __init__(self, in_dim: int, hidden_dim: int, num_blocks: int = 2, mlp_ratio: float = 1.0):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.out_scale = math.sqrt(float(hidden_dim))
        inner_dim = max(64, int(round(hidden_dim * mlp_ratio / 16.0)) * 16)
        alpha_init = 1.0 / float(num_blocks + 1)
        self.proj = SimBaV2UnitLinear(in_dim, hidden_dim)
        self.in_sc = nn.Parameter(torch.full((hidden_dim,), 1.0 / self.out_scale))
        self.blocks = nn.ModuleList(
            [SimBaV2LERPBlock(hidden_dim, inner_dim, alpha_init=alpha_init) for _ in range(num_blocks)]
        )

    def forward(self, x_unit: torch.Tensor) -> torch.Tensor:
        h = hypersphere_norm(self.proj(x_unit) * (self.in_sc * self.out_scale))
        for blk in self.blocks:
            h = blk(h)
        # Return `sqrt(H) * h` (`Var(h_i) == 1.0`) so downstream readout heads share identical scale with LayerNorm!
        return h * self.out_scale


class BatchedUnitSphereSimBaV2Trunk(nn.Module):
    """Batched ensemble (`[M, N, in_dim]`) SimBaV2 Trunk on unit-normalized hyperspherical inputs."""

    def __init__(self, ensemble_size: int, in_dim: int, hidden_dim: int, num_blocks: int = 2, mlp_ratio: float = 1.0):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.out_scale = math.sqrt(float(hidden_dim))
        inner_dim = max(64, int(round(hidden_dim * mlp_ratio / 16.0)) * 16)
        alpha_init = 1.0 / float(num_blocks + 1)
        self.proj = BatchedSimBaV2UnitLinear(ensemble_size, in_dim, hidden_dim)
        self.in_sc = nn.Parameter(torch.full((ensemble_size, 1, hidden_dim), 1.0 / self.out_scale))
        self.blocks = nn.ModuleList(
            [BatchedSimBaV2LERPBlock(ensemble_size, hidden_dim, inner_dim, alpha_init=alpha_init) for _ in range(num_blocks)]
        )

    def forward(self, x_unit: torch.Tensor) -> torch.Tensor:
        h = hypersphere_norm(self.proj(x_unit) * (self.in_sc * self.out_scale))
        for blk in self.blocks:
            h = blk(h)
        return h * self.out_scale


# =============================================================================
# Module 1: Unified Product-Sphere Causal Encoder & Action-Steerable Dynamics
# =============================================================================


class ProductSphereCausalEncoder(nn.Module):
    """
    Module 1: Unified Product-Sphere Causal State & Centered Action-Steerable Dynamics.
    Exposes ONE unified representation `z_ctrl` (`60%` lossless `u_tilde` + `20%` shortcut-free `c_sys` + `20%` `256D` `h_lat`)
    shared identically across Prediction, Multi-Horizon Value, Critic, and Policy!
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        pd_dim: int,
        sys_dim: int = 32,
        latent_dim: int = 256,
        hist_hidden: int = 160,
        enc_hidden: int = 256,
        dyn_hidden: int = 256,
        ensemble_size: int = 2,
        num_blocks: int = 2,
        num_bins: int = 101,
        rate_bins: int = 255,
        centered_steer: bool = True,
        use_simbav2: bool = False,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.pd_dim = int(pd_dim)
        self.sys_dim = int(sys_dim)
        self.latent_dim = int(latent_dim)
        self.ensemble_size = int(ensemble_size)
        self.centered_steer = bool(centered_steer)
        self.use_simbav2 = bool(use_simbav2)

        self.u_unit_dim = self.pd_dim + 1
        self.ctrl_unit_dim = self.u_unit_dim + self.sys_dim + self.latent_dim
        self.ctrl_scale = math.sqrt(float(self.ctrl_unit_dim))
        self.lat_scale = math.sqrt(float(self.latent_dim))
        self.w_u = math.sqrt(0.60)
        self.w_c = math.sqrt(0.20)
        self.w_h = math.sqrt(0.20)
        self.inv_sqrt2 = 1.0 / math.sqrt(2.0)

        # 1. Shortcut-Free 7-Step Interaction System-ID Stem (`(norm_delta_o, act)` ONLY — zero access to static pose `o_t`!)
        self.hist_in = nn.Linear(obs_dim + act_dim, hist_hidden)
        self.hist_in_norm = nn.LayerNorm(hist_hidden)
        self.conv1 = nn.Conv1d(hist_hidden, hist_hidden, kernel_size=4, bias=True)
        self.norm1 = nn.LayerNorm(hist_hidden)
        self.conv2 = nn.Conv1d(hist_hidden, hist_hidden, kernel_size=4, bias=True)
        self.norm2 = nn.LayerNorm(hist_hidden)
        self.sys_proj = nn.Linear(hist_hidden, sys_dim)
        nn.init.orthogonal_(self.hist_in.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.hist_in.bias)
        for cv in (self.conv1, self.conv2):
            nn.init.orthogonal_(cv.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(cv.bias)
        nn.init.orthogonal_(self.sys_proj.weight, gain=1.0)
        nn.init.zeros_(self.sys_proj.bias)

        # Dedicated 1-step forward acceleration System-ID probe `(c_t, sg(o_t), delta_o_t, a_t) -> delta_o_{t+1}`
        # Forces `c_t` to identify hidden `(mass, friction, motor_gain, qvel)` with ZERO pose-identity shortcut!
        self.sys_accel_head = nn.Sequential(
            nn.Linear(sys_dim + 2 * obs_dim + act_dim, hist_hidden),
            nn.LayerNorm(hist_hidden),
            nn.SiLU(),
            nn.Linear(hist_hidden, obs_dim),
        )

        # 2. Unified Product-Sphere Fusion `[sqrt(0.70)*u_tilde, sqrt(0.30)*c_unit] -> h_unit in S^{latent_dim - 1}`
        in_fuse_dim = self.u_unit_dim + self.sys_dim
        self.fuse_scale = math.sqrt(float(in_fuse_dim))
        if self.use_simbav2:
            self.enc_trunk: nn.Module = UnitSphereSimBaV2Trunk(in_fuse_dim, enc_hidden, num_blocks=num_blocks)
        else:
            self.enc_trunk = SimBaTrunk(in_fuse_dim, enc_hidden, num_blocks=num_blocks, sphere_norm=False)
        self.enc_proj = nn.Linear(enc_hidden, latent_dim)
        nn.init.orthogonal_(self.enc_proj.weight, gain=1.0)
        nn.init.zeros_(self.enc_proj.bias)

        # 3. Structurally Action-Steerable Centered Ensemble Dynamics on `S^{latent_dim - 1}`
        #    Passive drift `f_drift(h)` + Zero-centered action steering `g_steer(h, a) - g_steer(h, 0)`!
        if self.use_simbav2:
            self.drift_trunk: nn.Module = BatchedUnitSphereSimBaV2Trunk(ensemble_size, latent_dim, dyn_hidden, num_blocks=1)
            self.steer_trunk: nn.Module = BatchedUnitSphereSimBaV2Trunk(
                ensemble_size, latent_dim + (act_dim + 1), dyn_hidden, num_blocks=num_blocks
            )
        else:
            self.drift_in = BatchedEnsembleLinear(ensemble_size, latent_dim, dyn_hidden, gain=math.sqrt(2.0))
            self.drift_blk = BatchedEnsembleSimBaBlock(ensemble_size, dyn_hidden)
            self.drift_norm = EnsembleLayerNorm(ensemble_size, dyn_hidden)

            self.steer_in = BatchedEnsembleLinear(ensemble_size, latent_dim + act_dim, dyn_hidden, gain=math.sqrt(2.0))
            self.steer_blks = nn.ModuleList([BatchedEnsembleSimBaBlock(ensemble_size, dyn_hidden) for _ in range(num_blocks)])
            self.steer_norm = EnsembleLayerNorm(ensemble_size, dyn_hidden)

        self.delta_drift_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, latent_dim, gain=0.08)
        self.delta_steer_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, latent_dim, gain=0.12)
        self.rew_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, num_bins, gain=0.01)
        self.cont_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, 1, gain=0.1, init_bias=3.0)

        self.kin_decoder = nn.Sequential(
            nn.Linear(latent_dim, dyn_hidden),
            nn.LayerNorm(dyn_hidden),
            nn.SiLU(),
            nn.Linear(dyn_hidden, 2 * obs_dim),
        )
        self.act_inv_dist = LinearActionCategorical(65, 1.0, 0.02)
        self.inv_net = nn.Sequential(
            nn.Linear(2 * latent_dim + 3, dyn_hidden),
            nn.LayerNorm(dyn_hidden),
            nn.SiLU(),
            nn.Linear(dyn_hidden, dyn_hidden),
            nn.LayerNorm(dyn_hidden),
            nn.SiLU(),
            nn.Linear(dyn_hidden, act_dim * 65),
        )

        # 4A. Continuous Horizon-Sampled State-Value Spectrum `V_bar_psi(h_t, H)` (`H in [1..100]`)
        self.h_embed = HorizonFourierEmbed(16)
        self.v_rate_trunks = nn.ModuleList(
            [SimBaTrunk(latent_dim + 16, dyn_hidden, num_blocks=num_blocks, sphere_norm=False) for _ in range(2)]
        )
        self.v_rate_films = nn.ModuleList([nn.Linear(16, dyn_hidden * 2) for _ in range(2)])
        self.v_rate_heads = nn.ModuleList([nn.Linear(dyn_hidden, rate_bins) for _ in range(2)])
        for vf, vh in zip(self.v_rate_films, self.v_rate_heads):
            nn.init.orthogonal_(vf.weight, gain=0.1)
            nn.init.zeros_(vf.bias)
            nn.init.orthogonal_(vh.weight, gain=0.01)
            nn.init.zeros_(vh.bias)

        # 4B. Clean Crash-Filtered On-Policy Rollout Terminal Value `V_ctrl(h_t)` (trained STRICTLY on `p_ctrl_mix`!)
        if self.use_simbav2:
            self.v_ctrl_trunks = nn.ModuleList(
                [UnitSphereSimBaV2Trunk(latent_dim, dyn_hidden, num_blocks=num_blocks) for _ in range(2)]
            )
        else:
            self.v_ctrl_trunks = nn.ModuleList(
                [SimBaTrunk(latent_dim, dyn_hidden, num_blocks=num_blocks, sphere_norm=False) for _ in range(2)]
            )
        self.v_ctrl_heads = nn.ModuleList([nn.Linear(dyn_hidden, num_bins) for _ in range(2)])
        for ch in self.v_ctrl_heads:
            nn.init.orthogonal_(ch.weight, gain=0.01)
            nn.init.zeros_(ch.bias)

        self.register_buffer("k_eye3", torch.eye(3, dtype=torch.float32))
        self.register_buffer("probe_h4", torch.tensor([1.0, 5.0, 20.0, 50.0], dtype=torch.float32))

    @property
    def ctrl_dim(self) -> int:
        return self.ctrl_unit_dim

    def encode_history_seq(self, norm_delta_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        x = torch.cat([norm_delta_seq, act_seq], dim=-1)
        h = F.silu(self.hist_in_norm(self.hist_in(x)))
        c1 = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h1 = h[:, 3:, :] + F.silu(self.norm1(c1))
        c2 = self.conv2(h1.transpose(1, 2)).transpose(1, 2)
        h2 = h1[:, 3:, :] + F.silu(self.norm2(c2))
        return hypersphere_norm(self.sys_proj(h2))

    def encode_h_unit(self, u_raw: torch.Tensor, c_unit: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u_tilde = dim_invariant_polar_sphere(u_raw, self.pd_dim)
        x_unit = torch.cat([math.sqrt(0.70) * u_tilde, math.sqrt(0.30) * c_unit], dim=-1)
        inp = x_unit if self.use_simbav2 else (x_unit * self.fuse_scale)
        h_unit = hypersphere_norm(self.enc_proj(self.enc_trunk(inp)))
        return u_tilde, h_unit

    def build_ctrl_state(self, u_tilde: torch.Tensor, c_unit: torch.Tensor, h_unit: torch.Tensor) -> torch.Tensor:
        """Return `z_ctrl in sqrt(D_ctrl) S^{D_ctrl - 1}` (`||z_ctrl||_2 == sqrt(D_ctrl)`, exact `60/20/20%` energy balance)."""
        z_unit = torch.cat([self.w_u * u_tilde, self.w_c * c_unit, self.w_h * h_unit], dim=-1)
        return z_unit * self.ctrl_scale

    def encode_window(
        self, norm_obs_8: torch.Tensor, norm_delta_7: torch.Tensor, act_prev_7: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode one `[B, 8, d_o]` window -> `(z_ctrl, u_raw, c_unit, h_unit)`."""
        u_t = torch.cat([norm_obs_8[:, -1], norm_delta_7[:, -1], act_prev_7[:, -1], act_prev_7[:, -2]], dim=-1)
        c_unit = self.encode_history_seq(norm_delta_7, act_prev_7).squeeze(1)
        u_tilde, h_unit = self.encode_h_unit(u_t, c_unit)
        z_ctrl = self.build_ctrl_state(u_tilde, c_unit, h_unit)
        return z_ctrl, u_t, c_unit, h_unit

    def _forward_drift_feat(self, h_unit: torch.Tensor) -> torch.Tensor:
        if self.use_simbav2:
            return self.drift_trunk(h_unit)
        d = self.drift_in(h_unit * self.lat_scale)
        return self.drift_norm(self.drift_blk(d))

    def _forward_steer_feat(self, h_unit: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        if self.use_simbav2:
            a_sph = dim_invariant_polar_sphere(a, self.act_dim)
            ha_unit = self.inv_sqrt2 * torch.cat([h_unit, a_sph], dim=-1)
            return self.steer_trunk(ha_unit)
        d = self.steer_in(torch.cat([h_unit * self.lat_scale, a], dim=-1))
        for blk in self.steer_blks:
            d = blk(d)
        return self.steer_norm(d)

    def step_physics(
        self, h_unit: torch.Tensor, a: torch.Tensor, detach_zero_baseline: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Centered Action-Steerable Transition on `S^{latent_dim - 1}`:
          `h_next = SphereNorm(h_unit + delta_drift(h_unit) + [delta_steer(h_unit, a) - delta_steer(h_unit, 0)])`
        Guarantees `delta_steer(h_unit, 0) == 0` identically so passive inertia cannot absorb action effects!
        """
        d_drift = self._forward_drift_feat(h_unit)
        dh_drift = self.delta_drift_head(d_drift) / self.lat_scale
        if self.centered_steer:
            d_act = self._forward_steer_feat(h_unit, a)
            if detach_zero_baseline:
                with torch.no_grad():
                    d_act0 = self._forward_steer_feat(h_unit.detach(), torch.zeros_like(a))
                    dh_act0 = self.delta_steer_head(d_act0)
            else:
                d_act0 = self._forward_steer_feat(h_unit, torch.zeros_like(a))
                dh_act0 = self.delta_steer_head(d_act0)
            d_tot = d_drift + (d_act - d_act0)
            dh_steer = (self.delta_steer_head(d_act) - dh_act0) / self.lat_scale
        else:
            d_act = self._forward_steer_feat(h_unit, a)
            d_tot = d_drift + d_act
            dh_steer = self.delta_steer_head(d_act) / self.lat_scale

        h_next = hypersphere_norm(h_unit + dh_drift + dh_steer)
        return h_next, self.rew_head(d_tot), self.cont_head(d_tot).squeeze(-1)

    def decode_kinematics(self, h_unit: torch.Tensor) -> torch.Tensor:
        return self.kin_decoder(h_unit * self.lat_scale)

    def forward_v_rate_logits(self, h_unit: torch.Tensor, h_val: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = h_unit.shape[:-1]
        h_scaled = (h_unit * self.lat_scale).reshape(-1, self.latent_dim)
        c = self.h_embed(h_val.reshape(-1))
        hc = torch.cat([h_scaled, c], dim=-1)
        outs = []
        for m in range(2):
            f = self.v_rate_trunks[m](hc)
            g, b = self.v_rate_films[m](c).chunk(2, dim=-1)
            fm = f * (1.0 + 0.5 * torch.tanh(g)) + 0.5 * b
            outs.append(self.v_rate_heads[m](fm).reshape(*orig_shape, -1))
        return outs[0], outs[1]

    def predict_v_rate_return(
        self, h_unit: torch.Tensor, h_val: torch.Tensor, rate_dist: ExactSymExpCategorical
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        l1, l2 = self.forward_v_rate_logits(h_unit, h_val)
        r1, r2 = rate_dist.decode(l1), rate_dist.decode(l2)
        return h_val * (0.75 * torch.minimum(r1, r2) + 0.25 * 0.5 * (r1 + r2)), h_val * (r1 - r2).abs()

    def forward_v_ctrl_logits(self, h_unit: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = h_unit.shape[:-1]
        inp = h_unit.reshape(-1, self.latent_dim)
        if not self.use_simbav2:
            inp = inp * self.lat_scale
        l1 = self.v_ctrl_heads[0](self.v_ctrl_trunks[0](inp)).reshape(*orig_shape, -1)
        l2 = self.v_ctrl_heads[1](self.v_ctrl_trunks[1](inp)).reshape(*orig_shape, -1)
        return l1, l2

    def predict_v_ctrl(self, h_unit: torch.Tensor, val_dist: ExactSymExpCategorical) -> Tuple[torch.Tensor, torch.Tensor]:
        l1, l2 = self.forward_v_ctrl_logits(h_unit)
        v1, v2 = val_dist.decode(l1), val_dist.decode(l2)
        v_cons = 0.75 * torch.minimum(v1, v2) + 0.25 * 0.5 * (v1 + v2)
        return v_cons, (v1 - v2).abs()

    def multi_horizon_lag_sq(
        self, h_unit: torch.Tensor, rate_dist: ExactSymExpCategorical, s_eff: torch.Tensor
    ) -> torch.Tensor:
        B = h_unit.shape[0]
        h_rep = h_unit.unsqueeze(1).expand(B, 4, -1)
        hor_rep = self.probe_h4.unsqueeze(0).expand(B, 4)
        l1, l2 = self.forward_v_rate_logits(h_rep, hor_rep)
        r1, r2 = rate_dist.decode(l1), rate_dist.decode(l2)
        rm = 0.5 * (r1 + r2)
        ens_noise = 0.5 * ((r1 - r2).abs()[:, 3:4] + (r1 - r2).abs()[:, :3])
        clean_diff = F.relu((rm[:, 3:4] - rm[:, :3]).abs() - ens_noise)
        gap_50 = (50.0 * clean_diff / torch.clamp(s_eff, min=0.15)).pow(2)
        return torch.clamp(torch.cat([gap_50, torch.zeros((B, 1), dtype=h_unit.dtype, device=h_unit.device)], dim=-1), max=1.50)


# =============================================================================
# Module 2: Precision-Balanced Multi-Horizon Distributional Critic
# =============================================================================


class PrecisionBalancedCritic(nn.Module):
    """
    Module 2: Twin Distributional Critic on `(z_t^ctrl, a_t)` With Proper Non-Terminating Wipeout Truncation
    and Optional Dimension-Invariant Dual-Sphere `SimBaV2` Trunk (`50%` state sphere + `50%` action sphere `c_a = sqrt(d_a)`).
    """

    def __init__(
        self,
        s_dim: int,
        act_dim: int,
        hidden_dim: int = 384,
        num_blocks: int = 2,
        num_bins: int = 101,
        use_simbav2: bool = False,
    ):
        super().__init__()
        self.s_dim = int(s_dim)
        self.act_dim = int(act_dim)
        self.num_bins = int(num_bins)
        self.use_simbav2 = bool(use_simbav2)
        self.inv_s_scale = 1.0 / math.sqrt(float(s_dim))
        self.inv_sqrt2 = 1.0 / math.sqrt(2.0)

        if self.use_simbav2:
            dual_dim = s_dim + (act_dim + 1)
            self.q_trunk_ens = BatchedUnitSphereSimBaV2Trunk(2, dual_dim, hidden_dim, num_blocks=num_blocks)
            self.q_head_ens = BatchedEnsembleLinear(2, hidden_dim, num_bins, gain=0.01)
        else:
            self.q_trunks = nn.ModuleList(
                [SimBaTrunk(s_dim + act_dim, hidden_dim, num_blocks=num_blocks, sphere_norm=False) for _ in range(2)]
            )
            self.q_heads = nn.ModuleList([nn.Linear(hidden_dim, num_bins) for _ in range(2)])
            for qh in self.q_heads:
                nn.init.orthogonal_(qh.weight, gain=0.01)
                nn.init.zeros_(qh.bias)

        self.register_buffer("gamma2n_vec", torch.tensor([[0.99 ** 2, 0.99 ** 10, 0.99 ** 40, 0.99 ** 100]], dtype=torch.float32))
        self.register_buffer("age_scale_vec", torch.tensor([[0.0, 0.25, 0.65, 1.0]], dtype=torch.float32))
        self.register_buffer("mc_var_vec", torch.tensor([[0.0, 0.03, 0.09, 0.18]], dtype=torch.float32))

        self.sens_net = nn.Sequential(
            nn.Linear(s_dim + 8, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 2),
        )
        nn.init.zeros_(self.sens_net[-1].weight)
        nn.init.zeros_(self.sens_net[-1].bias)

    def forward_logits(self, s_ctrl: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_simbav2:
            s_unit = s_ctrl * self.inv_s_scale
            a_sph = dim_invariant_polar_sphere(a, self.act_dim)
            sa_unit = (self.inv_sqrt2 * torch.cat([s_unit, a_sph], dim=-1)).unsqueeze(0).expand(2, -1, -1)
            logits = self.q_head_ens(self.q_trunk_ens(sa_unit))
            return logits[0], logits[1]
        sa = torch.cat([s_ctrl, a], dim=-1)
        return self.q_heads[0](self.q_trunks[0](sa)), self.q_heads[1](self.q_trunks[1](sa))

    def evaluate(
        self, s_ctrl: torch.Tensor, a: torch.Tensor, val_dist: ExactSymExpCategorical, s_eff: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        l1, l2 = self.forward_logits(s_ctrl, a)
        q1, v1 = val_dist.decode_mean_and_norm_var(l1, s_eff)
        q2, v2 = val_dist.decode_mean_and_norm_var(l2, s_eff)
        q_min = torch.minimum(q1, q2)
        q_actor = 0.75 * q_min + 0.25 * 0.5 * (q1 + q2)
        inv_s = 1.0 / torch.clamp(s_eff, min=0.05)
        ens_var = ((q1 - q2) * inv_s).pow(2)
        dist_var = 0.5 * (v1 + v2)
        return {
            "l1": l1,
            "l2": l2,
            "q_min": q_min,
            "q_actor": q_actor,
            "q_mean": 0.5 * (q1 + q2),
            "ens_var": ens_var,
            "dist_var": dist_var,
            "ens_std": (q1 - q2).abs(),
        }

    def compute_pd_horizon_weights(
        self,
        s_ctrl: torch.Tensor,
        sig_boot_sq: torch.Tensor,
        y_all: torch.Tensor,
        raw_dev_vec: torch.Tensor,
        ex_dev_vec: torch.Tensor,
        age_norm: torch.Tensor,
        alive_vec: torch.Tensor,
        mh_lag_sq: torch.Tensor,
        s_eff: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        inv_s = 1.0 / torch.clamp(s_eff, min=0.05)
        y_1 = y_all[:, 0:1]
        neg_drop = F.relu(y_1 - y_all) * inv_s  # strictly 0 whenever Y_n >= Y_1!
        pos_gain_50 = F.relu(y_all[:, 3:4] - y_all[:, :3]) * inv_s
        pos_trust = torch.exp(-0.20 * ex_dev_vec[:, 3] - 0.30 * age_norm).unsqueeze(-1)
        pos_lag_sq = torch.cat([pos_gain_50.pow(2) * pos_trust, torch.zeros_like(y_1)], dim=-1)
        lag_sq = torch.clamp(torch.maximum(mh_lag_sq, pos_lag_sq), max=1.60)

        feat = torch.cat([torch.log1p(lag_sq.detach()), torch.log1p(neg_drop.detach() * raw_dev_vec)], dim=-1)
        ab = self.sens_net(torch.cat([s_ctrl.detach(), feat], dim=-1))
        kappa = 2.20 * torch.exp(0.8 * torch.tanh(ab[:, 0:1]))
        beta = 0.75 * torch.exp(0.8 * torch.tanh(ab[:, 1:2]))

        boot_err = self.gamma2n_vec.to(dtype=s_ctrl.dtype) * alive_vec * sig_boot_sq.unsqueeze(-1) + self.mc_var_vec.to(
            dtype=s_ctrl.dtype
        )
        crash_subopt = kappa * neg_drop.detach() * raw_dev_vec
        # Proper non-terminating wipeout truncation (`max = 2.80`):
        # - Moderate drops under normal on-policy exploration (`neg_drop <= 0.35`, `ex_dev == 0`) keep `w_20+50 >= 0.32`
        #   reality anchor on `dmc_humanoid_walk` upright transitions.
        # - Severe exploratory wipeouts (`neg_drop >= 0.8`, `raw_dev >= 5.0` — upside-down Cheetah flips & Drawer unhooks!)
        #   receive up to `2.80` truncation penalty (`w_50 -> 0.07`), eliminating exploratory wipeout poisoning!
        nd_d = neg_drop.detach()
        alive_subopt = torch.clamp(kappa * nd_d * (0.12 + 0.85 * nd_d * raw_dev_vec + 0.50 * ex_dev_vec), max=2.80)
        subopt_err = torch.where(alive_vec > 0.5, alive_subopt, crash_subopt)

        is_nonpos = (y_all <= (y_1 + 0.02 * s_eff)).float()
        age_err = beta * (0.20 + 0.80 * is_nonpos) * age_norm.unsqueeze(-1) * self.age_scale_vec.to(dtype=s_ctrl.dtype)

        tot_err = boot_err.detach() + subopt_err + age_err + lag_sq.detach()
        inv_err = 1.0 / (tot_err + 0.08)
        w_h = inv_err / torch.sum(inv_err, dim=-1, keepdim=True)
        return w_h, lag_sq[:, 0].detach()


# =============================================================================
# Module 3: Antithetic Locally-Linear Product-Sphere Actor
# =============================================================================


class AntitheticProductSphereActor(nn.Module):
    """
    Module 3: Locally-Linear PD/Queue Skip `W_pd * u_t` + Product-Sphere Residual Policy `SimBa(z_t^ctrl)`
    with Parameter-Free Antithetic Variational Sampling `(tanh(mu + sigma*eps), tanh(mu - sigma*eps))`!
    """

    def __init__(
        self,
        s_dim: int,
        pd_dim: int,
        act_dim: int,
        hidden_dim: int = 384,
        num_blocks: int = 2,
        log_std_min: float = -5.0,
        log_std_max: float = 1.2,
        use_simbav2: bool = False,
    ):
        super().__init__()
        self.s_dim = int(s_dim)
        self.pd_dim = int(pd_dim)
        self.act_dim = int(act_dim)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.use_simbav2 = bool(use_simbav2)
        self.inv_s_scale = 1.0 / math.sqrt(float(s_dim))

        self.fc_pd = nn.Linear(pd_dim, act_dim)
        if self.use_simbav2:
            self.trunk: nn.Module = UnitSphereSimBaV2Trunk(s_dim, hidden_dim, num_blocks=num_blocks)
        else:
            self.trunk = SimBaTrunk(in_dim=s_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.fc_res_mean = nn.Linear(hidden_dim, act_dim)
        self.fc_log_std = nn.Linear(hidden_dim, act_dim)

        nn.init.orthogonal_(self.fc_pd.weight, gain=0.02)
        nn.init.zeros_(self.fc_pd.bias)
        nn.init.orthogonal_(self.fc_res_mean.weight, gain=0.01)
        nn.init.zeros_(self.fc_res_mean.bias)
        nn.init.orthogonal_(self.fc_log_std.weight, gain=0.01)
        nn.init.constant_(self.fc_log_std.bias, -0.4)

    def forward(self, s_ctrl: torch.Tensor, u_pd: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = (s_ctrl * self.inv_s_scale) if self.use_simbav2 else s_ctrl
        h = self.trunk(inp)
        mean = self.fc_pd(u_pd) + self.fc_res_mean(h)
        log_std = torch.clamp(self.fc_log_std(h), self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample_antithetic(
        self, s_ctrl: torch.Tensor, u_pd: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(a_pos, a_neg, mean_antithetic_log_prob, log_std)` using exact `(+eps, -eps)` symmetry."""
        mean, log_std = self.forward(s_ctrl, u_pd)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        u_pos = mean + eps * std
        u_neg = mean - eps * std
        a_pos = torch.tanh(u_pos)
        a_neg = torch.tanh(u_neg)

        lp_u = -0.5 * (eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        ldj_pos = 2.0 * (math.log(2.0) - u_pos - F.softplus(-2.0 * u_pos))
        ldj_neg = 2.0 * (math.log(2.0) - u_neg - F.softplus(-2.0 * u_neg))
        mean_lp = 0.5 * ((lp_u - ldj_pos).mean(dim=-1) + (lp_u - ldj_neg).mean(dim=-1))
        return a_pos, a_neg, mean_lp, log_std

    @torch.no_grad()
    def act_deterministic(self, s_ctrl: torch.Tensor, u_pd: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(s_ctrl, u_pd)
        return torch.tanh(mean)


# =============================================================================
# Evaluators & 5-Horizon + Causal Action-Steerability Audit Probes
# =============================================================================


class FastCPUPMCCV2EvalActor(EvalActor):
    def __init__(
        self,
        enc_targ: ProductSphereCausalEncoder,
        actor_ema: AntitheticProductSphereActor,
        obs_rms: RunningMeanStd,
        delta_rms: ZeroCenteredRMS,
        obs_dim: int,
        act_dim: int,
        history_len: int,
        obs_clip: float,
        delta_clip: float,
    ):
        self.obs_dim, self.act_dim, self.W = int(obs_dim), int(act_dim), int(history_len)
        self.obs_clip, self.delta_clip = float(obs_clip), float(delta_clip)
        self.obs_mean = obs_rms.mean.astype(np.float32).copy()
        self.obs_inv_std = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
        self.delta_inv_rms = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).copy()

        enc_cpu = copy.deepcopy(enc_targ).cpu().eval()
        act_cpu = copy.deepcopy(actor_ema).cpu().eval()

        class _FusedStep(nn.Module):
            def __init__(self, e: ProductSphereCausalEncoder, a: AntitheticProductSphereActor):
                super().__init__()
                self.e = e
                self.a = a

            def forward(self, no8: torch.Tensor, nd7: torch.Tensor, ha7: torch.Tensor) -> torch.Tensor:
                z_ctrl, u_t, _, _ = self.e.encode_window(no8, nd7, ha7)
                mu, _ = self.a(z_ctrl, u_t)
                return torch.tanh(mu)

        with torch.no_grad():
            d_no8 = torch.zeros((1, self.W, self.obs_dim), dtype=torch.float32)
            d_nd7 = torch.zeros((1, self.W - 1, self.obs_dim), dtype=torch.float32)
            d_ha7 = torch.zeros((1, self.W - 1, self.act_dim), dtype=torch.float32)
            self.traced = torch.jit.trace(_FusedStep(enc_cpu, act_cpu), (d_no8, d_nd7, d_ha7))

        self._hist_obs = np.zeros((self.W, self.obs_dim), dtype=np.float32)
        self._hist_act = np.zeros((self.W - 1, self.act_dim), dtype=np.float32)
        self._has_obs = False

    def reset_episode(self) -> None:
        self._hist_obs.fill(0.0)
        self._hist_act.fill(0.0)
        self._has_obs = False

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = np.asarray(obs, dtype=np.float32)
        if not self._has_obs:
            self._hist_obs[:] = o[None, :]
            self._has_obs = True
        else:
            self._hist_obs[:-1] = self._hist_obs[1:]
            self._hist_obs[-1] = o
        no8 = np.clip((self._hist_obs - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)
        nd7 = np.clip((self._hist_obs[1:] - self._hist_obs[:-1]) * self.delta_inv_rms, -self.delta_clip, self.delta_clip)
        with torch.no_grad():
            a_t = self.traced(
                torch.from_numpy(no8).unsqueeze(0),
                torch.from_numpy(nd7).unsqueeze(0),
                torch.from_numpy(self._hist_act).unsqueeze(0),
            )
        a_np = np.clip(a_t[0].numpy().astype(np.float32), -1.0, 1.0)
        self._hist_act[:-1] = self._hist_act[1:]
        self._hist_act[-1] = a_np
        return a_np


class PMCCV2EvalActor(EvalActor):
    def __init__(
        self,
        enc_targ: ProductSphereCausalEncoder,
        actor_ema: AntitheticProductSphereActor,
        critic_targ: PrecisionBalancedCritic,
        val_dist: ExactSymExpCategorical,
        memory: LiveEpisodicSurpriseMemory,
        obs_rms: RunningMeanStd,
        delta_rms: ZeroCenteredRMS,
        obs_dim: int,
        act_dim: int,
        history_len: int,
        obs_clip: float,
        delta_clip: float,
        device: torch.device,
        s_eff_val: float = 1.0,
        use_sys2: bool = True,
        record_h: bool = False,
    ):
        self.enc, self.actor, self.critic = enc_targ, actor_ema, critic_targ
        self.val_dist, self.memory = val_dist, memory
        self.obs_dim, self.act_dim, self.W = int(obs_dim), int(act_dim), int(history_len)
        self.obs_clip, self.delta_clip, self.device = float(obs_clip), float(delta_clip), device
        self.use_sys2, self.record_h = bool(use_sys2), bool(record_h)
        self.obs_mean = obs_rms.mean.astype(np.float32).copy()
        self.obs_inv_std = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
        self.delta_inv_rms = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).copy()
        self.s_eff_val = max(float(s_eff_val), 0.05)

        self._hist_obs = np.zeros((self.W, self.obs_dim), dtype=np.float32)
        self._hist_act = np.zeros((self.W - 1, self.act_dim), dtype=np.float32)
        self._has_obs = False
        self._sig_hist: List[float] = []
        self.sys2_calls, self.total_calls = 0, 0
        self.last_h_scaled: Optional[np.ndarray] = None
        self.last_c_unit: Optional[np.ndarray] = None

    def reset_episode(self) -> None:
        self._hist_obs.fill(0.0)
        self._hist_act.fill(0.0)
        self._has_obs = False
        self.last_h_scaled = None
        self.last_c_unit = None

    def _deliberate(self, s_t: torch.Tensor, h_unit: torch.Tensor, a_init: torch.Tensor) -> torch.Tensor:
        s_eff_t = torch.tensor(self.s_eff_val, dtype=torch.float32, device=self.device)
        h_mem_key = h_unit * self.enc.lat_scale
        with torch.no_grad():
            q_base = self.critic.evaluate(s_t, a_init, self.val_dist, s_eff_t)["q_min"]
            mem_r0, mem_ga, mem_ab, mem_gate = (
                self.memory.query_local_linear(h_mem_key, self.s_eff_val)
                if self.memory.size >= 48
                else (
                    torch.zeros((1,), device=self.device),
                    torch.zeros((1, self.act_dim), device=self.device),
                    a_init,
                    torch.zeros((1,), device=self.device),
                )
            )

        leaf_p = list(self.critic.parameters()) + list(self.enc.parameters())
        prev_req = [p.requires_grad for p in leaf_p]
        for p in leaf_p:
            p.requires_grad_(False)
        try:
            def _score(ac: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                ev_q = self.critic.evaluate(s_t, ac, self.val_dist, s_eff_t)
                M = self.enc.ensemble_size
                h1, r0_l, c0_l = self.enc.step_physics(
                    h_unit.unsqueeze(0).expand(M, -1, -1), ac.unsqueeze(0).expand(M, -1, -1), detach_zero_baseline=True
                )
                v1, _ = self.enc.predict_v_ctrl(h1, self.val_dist)
                g1 = (self.val_dist.decode(r0_l) + 0.99 * torch.sigmoid(c0_l) * v1).mean(dim=0)
                unc = (h1 * self.enc.lat_scale).var(dim=0, unbiased=False).mean(dim=-1)
                mem_t = mem_gate * (mem_r0 + torch.sum(mem_ga * (ac - mem_ab), dim=-1))
                return 0.65 * ev_q["q_actor"] + 0.35 * g1 - 0.15 * unc + mem_t, ev_q["q_min"]

            a_cur, rho, j0 = a_init.clone(), 0.06, torch.zeros((1,), device=self.device)
            with torch.enable_grad():
                for ki in range(2):
                    av = a_cur.detach().requires_grad_(True)
                    jm, _ = _score(av)
                    if ki == 0:
                        j0 = jm.detach()
                    (g,) = torch.autograd.grad(jm.sum(), av, create_graph=False)
                    gn = torch.linalg.vector_norm(g, dim=-1, keepdim=True) + 1e-6
                    a_cur = torch.clamp(
                        torch.clamp(av.detach() + 0.035 * (g / gn) * math.sqrt(float(self.act_dim)), a_init - rho, a_init + rho),
                        -1.0,
                        1.0,
                    )
            with torch.no_grad():
                jf, qmf = _score(a_cur)
                return torch.where(((jf >= (j0 + 0.005 * self.s_eff_val)) & (qmf >= q_base)).unsqueeze(-1), a_cur, a_init)
        finally:
            for p, fl in zip(leaf_p, prev_req):
                p.requires_grad_(fl)

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = np.asarray(obs, dtype=np.float32)
        if not self._has_obs:
            self._hist_obs[:] = o[None, :]
            self._has_obs = True
        else:
            self._hist_obs[:-1] = self._hist_obs[1:]
            self._hist_obs[-1] = o
        self.total_calls += 1

        no8 = np.clip((self._hist_obs - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)
        nd7 = np.clip((self._hist_obs[1:] - self._hist_obs[:-1]) * self.delta_inv_rms, -self.delta_clip, self.delta_clip)

        with torch.no_grad():
            no8_t = torch.as_tensor(no8, dtype=torch.float32, device=self.device).unsqueeze(0)
            nd7_t = torch.as_tensor(nd7, dtype=torch.float32, device=self.device).unsqueeze(0)
            ha7_t = torch.as_tensor(self._hist_act, dtype=torch.float32, device=self.device).unsqueeze(0)
            s_t, u_t, c_unit, h_unit = self.enc.encode_window(no8_t, nd7_t, ha7_t)
            a_out = self.actor.act_deterministic(s_t, u_t)

            if self.use_sys2:
                s_eff_t = torch.tensor(self.s_eff_val, dtype=torch.float32, device=self.device)
                ev_q = self.critic.evaluate(s_t, a_out, self.val_dist, s_eff_t)
                sig = float((ev_q["ens_std"][0] / max(self.s_eff_val, 0.25)).item())
                self._sig_hist.append(sig)
                self._sig_hist = self._sig_hist[-256:]
                if self.memory.size >= 48 and len(self._sig_hist) >= 32 and sig > max(
                    float(np.quantile(self._sig_hist[:-1], 0.88)),
                    float(np.mean(self._sig_hist[:-1]) + 1.0 * np.std(self._sig_hist[:-1])),
                ):
                    self.sys2_calls += 1
                    a_out = self._deliberate(s_t, h_unit, a_out)
            if self.record_h:
                self.last_h_scaled = (h_unit[0] * self.enc.lat_scale).detach().cpu().numpy().copy()
                self.last_c_unit = c_unit[0].detach().cpu().numpy().copy()

        a_np = np.clip(a_out[0].detach().cpu().numpy().astype(np.float32), -1.0, 1.0)
        self._hist_act[:-1] = self._hist_act[1:]
        self._hist_act[-1] = a_np
        return a_np


@torch.no_grad()
def probe_pmcc_v2_horizon_and_steerability(
    task_id: str,
    enc_targ: ProductSphereCausalEncoder,
    actor_ema: AntitheticProductSphereActor,
    rate_dist: ExactSymExpCategorical,
    obs_rms: RunningMeanStd,
    delta_rms: ZeroCenteredRMS,
    device: torch.device,
    num_episodes: int = 8,
) -> Dict[str, Any]:
    """
    Simultaneously audit:
      1. Held-out 5-horizon uncalibrated raw R^2(H) across `H in {1, 5, 20, 50, 100}`.
      2. Representation effective rank `eRank%` on BOTH `c_t` (`32D` System-ID) and `h_t` (`256D` Unified Latent).
      3. Counterfactual Action-Steerability Ratio `||h_next(h, a) - h_next(h, -a)|| / ||h_next(h, 0) - h||`!
    """
    env = make_env(task_id, seed=555_001)
    act_dim = int(env.action_space.shape[0])
    W = 8
    obs_mean = obs_rms.mean.astype(np.float32)
    obs_inv_std = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).astype(np.float32)
    delta_inv = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).astype(np.float32)
    rng = np.random.default_rng(20261216)

    all_h, all_c, all_a = [], [], []
    mc_targets: Dict[int, List[float]] = {h: [] for h in PROBE_HORIZONS}

    for ep in range(num_episodes):
        o, _ = env.reset(seed=555_001 + ep * 137)
        hist_o = np.repeat(o[None, :].astype(np.float32), W, axis=0)
        hist_a = np.zeros((W - 1, act_dim), dtype=np.float32)
        ep_h, ep_c, ep_a, ep_r, ep_term = [], [], [], [], []
        done = False
        while not done:
            no8 = np.clip((hist_o - obs_mean) * obs_inv_std, -10.0, 10.0)
            nd7 = np.clip((hist_o[1:] - hist_o[:-1]) * delta_inv, -5.0, 5.0)
            st, ut, ct, ht = enc_targ.encode_window(
                torch.as_tensor(no8, dtype=torch.float32, device=device).unsqueeze(0),
                torch.as_tensor(nd7, dtype=torch.float32, device=device).unsqueeze(0),
                torch.as_tensor(hist_a, dtype=torch.float32, device=device).unsqueeze(0),
            )
            a_det = actor_ema.act_deterministic(st, ut)[0].cpu().numpy()
            a_exec = np.clip(a_det + (0.20 if (len(ep_r) % 3 == 0) else 0.0) * rng.standard_normal(act_dim).astype(np.float32), -1.0, 1.0)
            no_next, r, term, trunc, _ = env.step(a_exec)
            ep_h.append(ht[0].cpu().numpy())
            ep_c.append(ct[0].cpu().numpy())
            ep_a.append(a_exec.copy())
            ep_r.append(float(r))
            ep_term.append(bool(term))
            hist_o[:-1] = hist_o[1:]
            hist_o[-1] = no_next
            hist_a[:-1] = hist_a[1:]
            hist_a[-1] = a_exec
            done = bool(term or trunc)

        T = len(ep_r)
        valid_until = T if ep_term[-1] else max(0, T - 100)
        for t in range(0, valid_until, 3):
            all_h.append(ep_h[t])
            all_c.append(ep_c[t])
            all_a.append(ep_a[t])
            for h in PROBE_HORIZONS:
                gam_h = 0.0 if h == 1 else (1.0 - 1.0 / float(h))
                acc, disc = 0.0, 1.0
                for j in range(1 if h == 1 else min(T - t, 300)):
                    acc += disc * ep_r[t + j]
                    disc *= gam_h
                mc_targets[h].append(acc)
    env.close()

    if len(all_h) < 16:
        return {"n_probe_states": len(all_h)}

    H_np = np.stack(all_h, axis=0)
    C_np = np.stack(all_c, axis=0)
    A_np = np.stack(all_a, axis=0)

    def _calc_erank(X: np.ndarray) -> Tuple[float, float]:
        Xc = X - X.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(Xc, compute_uv=False)
        p = (sv ** 2) / (np.sum(sv ** 2) + 1e-12)
        er = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
        return round(er, 2), round(100.0 * er / float(X.shape[1]), 2)

    h_erank, h_erank_pct = _calc_erank(H_np)
    c_erank, c_erank_pct = _calc_erank(C_np)

    H_t = torch.as_tensor(H_np, dtype=torch.float32, device=device)
    A_t = torch.as_tensor(A_np, dtype=torch.float32, device=device)
    N = H_t.shape[0]
    M = enc_targ.ensemble_size
    ns = min(N, 256)
    h_sub = H_t[:ns].unsqueeze(0).expand(M, -1, -1)
    a_sub = A_t[:ns].unsqueeze(0).expand(M, -1, -1)
    hn_pos, _, _ = enc_targ.step_physics(h_sub, a_sub)
    hn_neg, _, _ = enc_targ.step_physics(h_sub, -a_sub)
    hn_zer, _, _ = enc_targ.step_physics(h_sub, torch.zeros_like(a_sub))
    cf_steer_disp = torch.linalg.vector_norm(hn_pos - hn_neg, dim=-1).mean().item()
    drift_disp = torch.linalg.vector_norm(hn_zer - h_sub, dim=-1).mean().item()
    steer_ratio = float(cf_steer_disp / max(drift_disp, 1e-6))

    per_h, preds = {}, {}
    for h in PROBE_HORIZONS:
        hv = torch.full((N,), float(h), dtype=torch.float32, device=device)
        l1, l2 = enc_targ.forward_v_rate_logits(H_t, hv)
        yp = (float(h) * 0.5 * (rate_dist.decode(l1) + rate_dist.decode(l2))).cpu().numpy()
        preds[h] = yp
        yt = np.asarray(mc_targets[h], dtype=np.float64)
        vy = float(np.var(yt))
        r2 = float(1.0 - np.mean((yt - yp) ** 2) / max(vy, 1e-8)) if vy > 1e-8 else 0.0
        corr = float(np.corrcoef(yt, yp)[0, 1]) if (np.std(yt) > 1e-8 and np.std(yp) > 1e-8) else 0.0
        per_h[f"H={h}"] = {
            "pearson_r": round(corr, 4),
            "raw_r2": round(r2, 4),
            "true_mean": round(float(np.mean(yt)), 2),
            "pred_mean": round(float(np.mean(yp)), 2),
        }

    p1, p100 = preds[1], preds[100]
    c1_100 = float(np.corrcoef(p1, p100)[0, 1]) if (np.std(p1) > 1e-8 and np.std(p100) > 1e-8) else 1.0
    ratio = float(np.mean(np.abs(p100)) / max(float(np.mean(np.abs(p1))), 1e-6))
    return {
        "n_probe_states": int(N),
        "per_horizon": per_h,
        "pred_H1_vs_H100_corr": round(c1_100, 4),
        "pred_scale_ratio_H100_over_H1": round(ratio, 3),
        "h_erank": h_erank,
        "h_erank_pct": h_erank_pct,
        "c_sys_erank": c_erank,
        "c_sys_erank_pct": c_erank_pct,
        "cf_action_steer_disp": round(cf_steer_disp, 4),
        "passive_drift_disp": round(drift_disp, 4),
        "action_steer_to_drift_ratio": round(steer_ratio, 4),
    }


# =============================================================================
# Main PMCC v2 Training Loop (100% CUDAGraph-Captured)
# =============================================================================


def resolve_arm_flags(arm: str) -> Tuple[bool, bool, float, bool, bool]:
    """Return `(centered_steer, rel_val_grad, iso_weight, simbav2_enc_crit, simbav2_actor)`."""
    if arm not in VALID_PMCC_V2_ARMS:
        raise ValueError(f"Unknown arm='{arm}'. Valid: {VALID_PMCC_V2_ARMS}")
    if arm == "v2_base_fixes":
        return False, False, 0.0, False, False
    if arm == "v2_rel_grad_iso":
        return True, True, 0.015, False, False
    if arm == "v2_hybrid_simbav2_ctrl":
        return True, True, 0.015, True, False
    return True, True, 0.015, True, True


def _collect_non_scaler_clip_params(module: nn.Module) -> List[nn.Parameter]:
    """Exclude SimBaV2 `1/sqrt(H)`-reparameterized 1D scalers (`s1`, `alpha_param`, `in_sc`) from global Euclidean norm clipping."""
    scaler_ids = set()
    for sub in module.modules():
        if isinstance(sub, (SimBaV2LERPBlock, BatchedSimBaV2LERPBlock)):
            scaler_ids.add(id(sub.s1))
            scaler_ids.add(id(sub.alpha_param))
        elif isinstance(sub, (UnitSphereSimBaV2Trunk, BatchedUnitSphereSimBaV2Trunk)):
            scaler_ids.add(id(sub.in_sc))
    return [p for p in module.parameters() if id(p) not in scaler_ids]


def _build_adamw_with_zero_wd_on_unit_weights(
    param_groups_spec: List[Tuple[List[nn.Parameter], float, float]],
    unit_param_ids: set,
    use_graph: bool,
    use_fe: bool,
) -> torch.optim.AdamW:
    groups = []
    for params, lr, wd in param_groups_spec:
        unit_p = [p for p in params if id(p) in unit_param_ids]
        eucl_p = [p for p in params if id(p) not in unit_param_ids]
        if unit_p:
            groups.append({"params": unit_p, "lr": lr, "weight_decay": 0.0})
        if eucl_p:
            groups.append({"params": eucl_p, "lr": lr, "weight_decay": wd})
    return torch.optim.AdamW(groups, capturable=use_graph, foreach=use_fe)


def train_pmcc_v2(
    task_id: str,
    seed: int = 0,
    cfg: PMCCV2Config = PMCCV2Config(),
    max_steps_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_result: bool = True,
    save_ckpt_dir: Optional[Path] = None,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    centered_steer, rel_val_grad, iso_w, sb2_ec, sb2_act = resolve_arm_flags(cfg.arm)

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    set_global_seed(seed)

    spec = TASK_SPECS[task_id]
    budget_steps = int(max_steps_override) if max_steps_override is not None else int(spec.budget_steps)
    eval_interval = int(eval_interval_override) if eval_interval_override is not None else int(spec.eval_interval)
    eff_warmup = min(int(cfg.warmup_steps), max(320, budget_steps // 3))
    N_envs, W, B = int(cfg.num_envs), int(cfg.history_len), int(cfg.batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph = bool(cfg.use_cuda_graph and device.type == "cuda")
    use_fe = device.type == "cuda"

    envs = [make_env(task_id, seed=seed * 10_000 + 1 + i * 997) for i in range(N_envs)]
    obs_dim = int(envs[0].observation_space.shape[0])
    act_dim = int(envs[0].action_space.shape[0])
    pd_dim = 2 * obs_dim + 2 * act_dim

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    delta_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.delta_clip)
    obs_mean_gpu = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
    obs_inv_std_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    delta_inv_rms_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)

    def sync_rms_to_gpu() -> None:
        obs_mean_gpu.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=device))
        obs_inv_std_gpu.copy_(torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=device) + 1e-8))
        delta_inv_rms_gpu.copy_(torch.rsqrt(torch.as_tensor(delta_rms.sq_mean, dtype=torch.float32, device=device) + 1e-6))

    def norm_obs_torch(raw_o: torch.Tensor) -> torch.Tensor:
        return torch.clamp((raw_o - obs_mean_gpu) * obs_inv_std_gpu, -cfg.obs_clip, cfg.obs_clip)

    def norm_delta_torch(raw_d: torch.Tensor) -> torch.Tensor:
        return torch.clamp(raw_d * delta_inv_rms_gpu, -cfg.delta_clip, cfg.delta_clip)

    rew_dist = ExactSymExpCategorical(cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, 0.0, atom_scale=cfg.atom_scale).to(device)
    val_dist = ExactSymExpCategorical(cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, cfg.target_smooth_eps, atom_scale=cfg.atom_scale).to(device)
    rate_dist = ExactSymExpCategorical(cfg.rate_bins, -cfg.rate_symlog_max, cfg.rate_symlog_max, cfg.target_smooth_eps, atom_scale=cfg.rate_atom_scale).to(device)

    encoder = ProductSphereCausalEncoder(
        obs_dim,
        act_dim,
        pd_dim,
        cfg.sys_dim,
        cfg.latent_dim,
        cfg.hist_hidden_dim,
        cfg.enc_hidden_dim,
        cfg.dyn_hidden_dim,
        cfg.ensemble_size,
        cfg.num_blocks,
        cfg.num_bins,
        cfg.rate_bins,
        centered_steer=centered_steer,
        use_simbav2=sb2_ec,
    ).to(device)
    enc_targ = copy.deepcopy(encoder).to(device).requires_grad_(False)
    s_dim = encoder.ctrl_dim

    critic = PrecisionBalancedCritic(s_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.num_bins, use_simbav2=sb2_ec).to(device)
    critic_targ = copy.deepcopy(critic).to(device).requires_grad_(False)

    actor = AntitheticProductSphereActor(
        s_dim, pd_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.log_std_min, cfg.log_std_max, use_simbav2=sb2_act
    ).to(device)
    actor_ema = copy.deepcopy(actor).to(device).requires_grad_(False)

    memory = LiveEpisodicSurpriseMemory(cfg.latent_dim, act_dim, cap=cfg.mem_capacity, k_mem=cfg.k_mem).to(device)
    log_alpha = nn.Parameter(torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=device))
    targ_ent_per_dim = max(
        cfg.entropy_base_per_dim + cfg.entropy_logdim_slope * math.log(float(act_dim)),
        cfg.entropy_min_per_dim,
    )

    enc_rw, enc_cw = collect_projected_weights(encoder)
    enc_trw, enc_tcw = collect_projected_weights(enc_targ)
    crit_rw, crit_cw = collect_projected_weights(critic)
    crit_trw, crit_tcw = collect_projected_weights(critic_targ)
    act_rw, act_cw = collect_projected_weights(actor)
    act_trw, act_tcw = collect_projected_weights(actor_ema)
    unit_ids = {id(w) for w in (enc_rw + enc_cw + crit_rw + crit_cw + act_rw + act_cw)}

    stem_params = (
        list(encoder.hist_in.parameters())
        + list(encoder.hist_in_norm.parameters())
        + list(encoder.conv1.parameters())
        + list(encoder.norm1.parameters())
        + list(encoder.conv2.parameters())
        + list(encoder.norm2.parameters())
        + list(encoder.sys_proj.parameters())
        + list(encoder.enc_trunk.parameters())
        + list(encoder.enc_proj.parameters())
    )
    stem_ids = {id(p) for p in stem_params}
    head_enc_params = [p for p in encoder.parameters() if id(p) not in stem_ids]
    all_enc_params = stem_params + head_enc_params
    crit_params = list(critic.parameters())
    actor_params = list(actor.parameters())
    enc_clip_params = _collect_non_scaler_clip_params(encoder)
    crit_clip_params = _collect_non_scaler_clip_params(critic)
    act_clip_params = _collect_non_scaler_clip_params(actor)
    frozen_for_actor = all_enc_params + crit_params + list(actor_ema.parameters())

    enc_opt = _build_adamw_with_zero_wd_on_unit_weights(
        [(stem_params, cfg.lr * cfg.enc_lr_scale, 1e-4), (head_enc_params, cfg.lr, 1e-4)], unit_ids, use_graph, use_fe
    )
    crit_opt = _build_adamw_with_zero_wd_on_unit_weights([(crit_params, cfg.lr, 1e-4)], unit_ids, use_graph, use_fe)
    actor_opt = _build_adamw_with_zero_wd_on_unit_weights([(actor_params, cfg.lr, 1e-5)], unit_ids, use_graph, use_fe)
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.lr, capturable=use_graph, foreach=use_fe)

    enc_p_t, enc_tp_t = tuple(encoder.parameters()), tuple(enc_targ.parameters())
    crit_p_t, crit_tp_t = tuple(critic.parameters()), tuple(critic_targ.parameters())
    actor_p_t, actor_ema_p_t = tuple(actor.parameters()), tuple(actor_ema.parameters())

    buffer = AMHCTrajectoryBuffer(N_envs, (budget_steps // N_envs) + 1024, obs_dim, act_dim, cfg.gamma, 50, cfg.recent_window_per_env, device)

    M, K_phys = cfg.ensemble_size, cfg.phys_horizon
    idx05, idx95 = max(0, int(0.05 * (B - 1))), min(B - 1, int(0.95 * (B - 1)))

    ret_scale_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    dev_step_ema = torch.tensor(0.15, dtype=torch.float32, device=device)
    ema_decay = torch.tensor(0.0, dtype=torch.float32, device=device)
    phys_gn_ema = torch.tensor(0.25, dtype=torch.float32, device=device)
    td_unc_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    last_phys_gn = torch.tensor(0.25, dtype=torch.float32, device=device)
    last_val_gn_post = torch.tensor(0.0, dtype=torch.float32, device=device)
    diag_buf = torch.zeros((18,), dtype=torch.float32, device=device)

    def encode_targ_windows(b_obs: torch.Tensor, b_act_prev7: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        no8 = norm_obs_torch(b_obs)
        nd7 = norm_delta_torch(b_obs[:, 1:] - b_obs[:, :-1])
        return enc_targ.encode_window(no8, nd7, b_act_prev7)

    def eval_3step_analytical_queue_mve(
        h0_unit_2b: torch.Tensor,
        c0_unit_2b: torch.Tensor,
        a0_2b: torch.Tensor,
        ap1_2b: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        3-Step Action-Steered Analytical-FIFO-Queue MVE Bootstrapping STRICTLY on Crash-Filtered On-Policy `V_ctrl(h_k)`!
        """
        N_in = a0_2b.shape[0]
        h0_ens = h0_unit_2b.unsqueeze(0).expand(M, -1, -1)
        c0_ens = c0_unit_2b.unsqueeze(0).expand(M, -1, -1)
        a0_ens = a0_2b.unsqueeze(0).expand(M, -1, -1)
        ap1_ens = ap1_2b.unsqueeze(0).expand(M, -1, -1)

        h1, r0_log, c0_log = encoder.step_physics(h0_ens, a0_ens, detach_zero_baseline=True)
        r0, cont0 = rew_dist.decode(r0_log), torch.sigmoid(c0_log)
        v1, vd1 = encoder.predict_v_ctrl(h1, val_dist)
        g1 = r0 + cfg.gamma * cont0 * v1

        h1_in = scale_grad(h1, 0.85)
        kin1 = encoder.decode_kinematics(h1_in)
        u1 = torch.cat([kin1, a0_ens, ap1_ens], dim=-1)
        s1_ctrl = encoder.build_ctrl_state(dim_invariant_polar_sphere(u1, pd_dim), c0_ens, h1_in)
        a1_ens = actor_ema.act_deterministic(s1_ctrl.reshape(M * N_in, -1), u1.reshape(M * N_in, -1)).view(M, N_in, act_dim)

        h2, r1_log, c1_log = encoder.step_physics(h1_in, a1_ens, detach_zero_baseline=True)
        disc1 = cfg.gamma * cont0
        disc2 = disc1 * (cfg.gamma * torch.sigmoid(c1_log))
        v2, vd2 = encoder.predict_v_ctrl(h2, val_dist)
        g2 = r0 + disc1 * rew_dist.decode(r1_log) + disc2 * v2

        h2_in = scale_grad(h2, 0.85)
        kin2 = encoder.decode_kinematics(h2_in)
        u2 = torch.cat([kin2, a1_ens, a0_ens], dim=-1)
        s2_ctrl = encoder.build_ctrl_state(dim_invariant_polar_sphere(u2, pd_dim), c0_ens, h2_in)
        a2_ens = actor_ema.act_deterministic(s2_ctrl.reshape(M * N_in, -1), u2.reshape(M * N_in, -1)).view(M, N_in, act_dim)

        h3, r2_log, c2_log = encoder.step_physics(h2_in, a2_ens, detach_zero_baseline=True)
        disc3 = disc2 * (cfg.gamma * torch.sigmoid(c2_log))
        v3, vd3 = encoder.predict_v_ctrl(h3, val_dist)
        g3 = r0 + disc1 * rew_dist.decode(r1_log) + disc2 * rew_dist.decode(r2_log) + disc3 * v3

        g_ens = 0.35 * g1 + 0.35 * g2 + 0.30 * g3
        vd_mean = (0.35 * disc1 * vd1 + 0.35 * disc2 * vd2 + 0.30 * disc3 * vd3).mean(dim=0)
        q_phys_mean = g_ens.mean(dim=0)
        inv_s = 1.0 / torch.clamp(ret_scale_ema, min=0.05)
        dyn_var = ((g_ens[0] - g_ens[1]) * inv_s).pow(2) if M >= 2 else torch.zeros_like(q_phys_mean)
        q_phys_var = dyn_var + (vd_mean * inv_s).pow(2)
        sc_sq = encoder.lat_scale ** 2
        disagree = sc_sq * (
            h1.var(dim=0, unbiased=False).mean(dim=-1)
            + h2.var(dim=0, unbiased=False).mean(dim=-1)
            + h3.var(dim=0, unbiased=False).mean(dim=-1)
        ) / 3.0
        return q_phys_mean, q_phys_var, disagree

    def run_learner_cycle() -> None:
        for iter_i in range(cfg.iters_per_update):
            batch = buffer.sample_batch(B, W, K_phys, recent_frac=cfg.recent_batch_frac)
            h_batch = sample_random_horizons_from_buffer(buffer, B, W, K_phys, recent_frac=cfg.recent_batch_frac)

            seq_obs, seq_act = batch["seq_obs"], batch["seq_act"]
            valid_phys, fut_rew, fut_term = batch["valid_phys"], batch["fut_rew"], batch["fut_term"]
            h5, h20, h50 = batch["h5"], batch["h20"], batch["h50"]
            ps, pl = h_batch["pack_short"], h_batch["pack_long"]

            norm_seq_o = norm_obs_torch(seq_obs)
            norm_seq_d = norm_delta_torch(seq_obs[:, 1:] - seq_obs[:, :-1])
            o_0, d_0 = norm_seq_o[:, W - 1], norm_seq_d[:, W - 2]
            a_prev1_0, a_prev2_0, a_0 = seq_act[:, W - 2], seq_act[:, W - 3], seq_act[:, W - 1]
            u_0 = torch.cat([o_0, d_0, a_prev1_0, a_prev2_0], dim=-1)

            # Online Module 1 encoding
            c_seq_on = encoder.encode_history_seq(norm_seq_d, seq_act)
            c_0_on = c_seq_on[:, 0]
            _, h_0_on = encoder.encode_h_unit(u_0, c_0_on)

            h_nso8 = norm_obs_torch(h_batch["seq_obs"][:, :W])
            h_nsd7 = norm_delta_torch(h_batch["seq_obs"][:, 1:W] - h_batch["seq_obs"][:, : W - 1])
            h_sa7 = h_batch["seq_act"][:, : W - 1]
            _, _, _, hh_0_on = encoder.encode_window(h_nso8, h_nsd7, h_sa7)

            with torch.no_grad():
                s_eff_cur = torch.clamp(ret_scale_ema, min=0.05)

                # Slow EMA Product-Sphere State `s_0_ctrl` shared identically by Policy and Critic
                c_seq_targ = enc_targ.encode_history_seq(norm_seq_d, seq_act)
                c_0_targ = c_seq_targ[:, 0]
                u_tilde_0, h_0_targ = enc_targ.encode_h_unit(u_0, c_0_targ)
                s_0_ctrl = enc_targ.build_ctrl_state(u_tilde_0, c_0_targ, h_0_targ)

                o_fut = norm_seq_o[:, W : W + K_phys]
                d_fut = norm_seq_d[:, W - 1 : W - 1 + K_phys]
                u_fut = torch.cat([o_fut, d_fut, seq_act[:, W - 1 : W - 1 + K_phys], seq_act[:, W - 2 : W - 2 + K_phys]], dim=-1)
                u_tilde_fut, h_fut_targ = enc_targ.encode_h_unit(u_fut, c_seq_targ[:, 1:])

                # Continuous Sampled-Horizon Targets (`H ~ LogUniform{1..100}`, `gamma_H = 1 - 1/H`)
                _, _, _, hb_unit_rate = encode_targ_windows(
                    torch.cat([ps["bobs"], pl["bobs"]], dim=0), torch.cat([ps["bact"], pl["bact"]], dim=0)
                )
                hb_hor = torch.cat([ps["h_f"], pl["h_f"]], dim=0)
                ub_rate, _ = enc_targ.predict_v_rate_return(hb_unit_rate, hb_hor, rate_dist)
                ub_rs, ub_rl = ub_rate.chunk(2, dim=0)
                rate_tgt_both = torch.cat(
                    [(ps["r_sum"] + ps["boot_disc"] * ub_rs) / ps["h_f"], (pl["r_sum"] + pl["boot_disc"] * ub_rl) / pl["h_f"]],
                    dim=0,
                )
                p_rate_both = rate_dist.encode(rate_tgt_both)

                # Survival-Completed `{1, 5, 20, 50}` Control Targets `Y^{(n)}`
                s_boot_1 = enc_targ.build_ctrl_state(u_tilde_fut[:, 0], c_seq_targ[:, 1], h_fut_targ[:, 0])
                u_boot_1 = u_fut[:, 0]
                s_boot_rest, u_boot_rest, _, _ = encode_targ_windows(
                    torch.cat([h5["bobs"], h20["bobs"], h50["bobs"]], dim=0),
                    torch.cat([h5["bact"], h20["bact"], h50["bact"]], dim=0),
                )
                s_boot_all = torch.cat([s_boot_1, s_boot_rest], dim=0)
                u_boot_all = torch.cat([u_boot_1, u_boot_rest], dim=0)
                ab_pos, _, _, _ = actor_ema.sample_antithetic(s_boot_all, u_boot_all)
                ev_boot = critic_targ.evaluate(s_boot_all, ab_pos, val_dist, s_eff_cur)
                v_1, v_5, v_20, v_50 = ev_boot["q_min"].chunk(4, dim=0)

                y_1 = batch["r_1"] + batch["disc_1"] * v_1
                y_5 = h5["r"] + h5["disc"] * v_5
                y_20 = h20["r"] + h20["disc"] * v_20
                y_50 = h50["r"] + h50["disc"] * v_50
                y_all = torch.stack([y_1, y_5, y_20, y_50], dim=1)
                p_tgt_spec = val_dist.encode(y_all)

                age_norm = batch["age_env_steps"] / 30_000.0
                raw_dev_vec = torch.stack([torch.zeros_like(age_norm), h5["dev"], h20["dev"], h50["dev"]], dim=1)
                dev_step_ema.mul_(ema_decay).add_((1.0 - ema_decay) * (h5["dev"] / 4.0).mean())
                ex_d5 = 2.0 * F.relu(h5["dev"] / 4.0 - 1.15 * dev_step_ema)
                ex_d20 = math.sqrt(19.0) * F.relu(h20["dev"] / 19.0 - 1.15 * dev_step_ema)
                ex_d50 = 7.0 * F.relu(h50["dev"] / 49.0 - 1.15 * dev_step_ema)
                ex_dev_vec = torch.stack([torch.zeros_like(age_norm), ex_d5, ex_d20, ex_d50], dim=1)
                alive_vec = torch.stack([batch["alive_1"], h5["alive"], h20["alive"], h50["alive"]], dim=1)
                mh_lag_sq = enc_targ.multi_horizon_lag_sq(h_0_targ, rate_dist, s_eff_cur)
                near_onpol_w = torch.exp(-1.0 * ex_d20 - 0.8 * age_norm)

            # =========================================================================
            # 1. Module 2 Update: Twin Distributional Critic + Performance-Difference Gate
            # =========================================================================
            ev_q0 = critic.evaluate(s_0_ctrl, a_0, val_dist, s_eff_cur)
            sig_boot_sq = torch.clamp(0.20 * ev_q0["dist_var"].detach() + 0.5 * ev_q0["ens_var"].detach() + 0.12, 0.12, 25.0)
            with torch.no_grad():
                td_unc_ema.lerp_((0.20 * ev_q0["dist_var"].detach() + ev_q0["ens_var"].detach()).mean(), 0.05)

            w_traj, b1_sq_v = critic.compute_pd_horizon_weights(
                s_0_ctrl, sig_boot_sq, y_all, raw_dev_vec, ex_dev_vec, age_norm, alive_vec, mh_lag_sq, s_eff_cur
            )
            with torch.no_grad():
                w_d = w_traj.detach()
                p_ctrl_mix = torch.sum(w_d.unsqueeze(-1) * p_tgt_spec, dim=1)

            ce_ctrl = val_dist.ce_from_probs(ev_q0["l1"], p_ctrl_mix) + val_dist.ce_from_probs(ev_q0["l2"], p_ctrl_mix)
            y_mix_w = torch.sum(w_traj * y_all, dim=-1)
            y_ref_on = torch.where(y_50 >= y_1, y_50, 0.5 * (y_1 + y_20))
            sens_loss = (near_onpol_w * ((y_mix_w - y_ref_on) / s_eff_cur).pow(2)).sum() / (near_onpol_w.sum() + 1e-6)

            crit_loss = ce_ctrl + 0.15 * sens_loss
            crit_opt.zero_grad(set_to_none=False)
            crit_loss.backward()
            with torch.no_grad():
                q_pred_mean = ev_q0["q_mean"].detach()
                if iter_i == cfg.iters_per_update - 1:
                    c_gn_t = _grad_norm_tensor(crit_clip_params)
                    w_log_vec = w_d.mean(dim=0)
                    b1_sq_mean = b1_sq_v.mean()
            nn.utils.clip_grad_norm_(crit_clip_params, cfg.max_grad_norm, foreach=use_fe)
            crit_opt.step()
            if crit_rw or crit_cw:
                project_simbav2_weights(crit_rw, crit_cw)
            with torch.no_grad():
                torch._foreach_lerp_(crit_tp_t, crit_p_t, cfg.tau)
            if crit_trw or crit_tcw:
                project_simbav2_weights(crit_trw, crit_tcw)

            # =========================================================================
            # 2. Module 1 Update: Stationary Causal Physics + Relative-Precision Multi-Horizon Value
            # =========================================================================
            h_0_phys = track_phys_grad(h_0_on, phys_gn_ema, last_phys_gn)

            # Dedicated 1-step forward acceleration identification on `c_0_on` (zero pose shortcut!)
            m1 = valid_phys[:, 0] * (1.0 - fut_term[:, 0])
            m1_sum = m1.sum() + 1e-6
            pred_d1 = encoder.sys_accel_head(torch.cat([c_0_on, o_0.detach(), d_0, a_0], dim=-1))
            sys_id_loss = (F.smooth_l1_loss(pred_d1, d_fut[:, 0], reduction="none").mean(dim=-1) * m1).sum() / m1_sum

            kin_loss = F.smooth_l1_loss(encoder.decode_kinematics(h_0_phys), torch.cat([o_0, d_0], dim=-1))
            lat_loss = torch.zeros((), dtype=torch.float32, device=device)
            rew_loss = torch.zeros((), dtype=torch.float32, device=device)
            cont_loss = torch.zeros((), dtype=torch.float32, device=device)
            h_curr = h_0_phys.unsqueeze(0).expand(M, -1, -1)
            alive_mask = torch.ones((B,), dtype=torch.float32, device=device)
            step_norm = 0.0
            for k in range(K_phys):
                sw = 0.9 ** k
                step_norm += sw
                mask_k = valid_phys[:, k] * alive_mask
                msum = mask_k.sum() + 1e-6
                ak_ens = seq_act[:, (W - 1) + k].unsqueeze(0).expand(M, -1, -1)
                h_next, r_logits, c_logits = encoder.step_physics(h_curr, ak_ens, detach_zero_baseline=False)
                ce_r = -torch.sum(rew_dist.encode(fut_rew[:, k]).unsqueeze(0) * F.log_softmax(r_logits, dim=-1), dim=-1)
                rew_loss = rew_loss + sw * (ce_r * mask_k.unsqueeze(0)).sum() / (M * msum)
                bce_c = F.binary_cross_entropy_with_logits(c_logits, (1.0 - fut_term[:, k]).unsqueeze(0).expand(M, -1), reduction="none")
                cont_loss = cont_loss + sw * (bce_c * mask_k.unsqueeze(0)).sum() / (M * msum)
                nt_mask = mask_k * (1.0 - fut_term[:, k])
                nt_sum = nt_mask.sum() + 1e-6
                # `h_next` and `h_fut_targ` are unit-norm -> `sum((h_next - h_fut)^2)` == `mean((scaled_h - scaled_targ)^2)` in `[0, 4]`!
                sq_lat = (h_next - h_fut_targ[:, k].unsqueeze(0)).pow(2).sum(dim=-1)
                lat_loss = lat_loss + sw * (sq_lat * nt_mask.unsqueeze(0)).sum() / (M * nt_sum)
                kin_k_tgt = torch.cat([o_fut[:, k], d_fut[:, k]], dim=-1).unsqueeze(0).expand(M, -1, -1)
                kin_loss = kin_loss + sw * (
                    F.smooth_l1_loss(encoder.decode_kinematics(h_next), kin_k_tgt, reduction="none").mean(dim=-1) * nt_mask.unsqueeze(0)
                ).sum() / (M * nt_sum)
                h_curr = h_next
                alive_mask = alive_mask * (1.0 - fut_term[:, k])

            m2 = m1 * valid_phys[:, 1] * (1.0 - fut_term[:, 1])
            m3 = m2 * valid_phys[:, 2] * (1.0 - fut_term[:, 2])
            inv_l0 = encoder.inv_net(torch.cat([h_0_phys, h_fut_targ[:, 0] - h_0_phys, encoder.k_eye3[0].expand(B, -1)], dim=-1)).view(B, act_dim, 65)
            inv_l1 = encoder.inv_net(torch.cat([h_0_phys, h_fut_targ[:, 1] - h_0_phys, encoder.k_eye3[1].expand(B, -1)], dim=-1)).view(B, act_dim, 65)
            inv_l2 = encoder.inv_net(torch.cat([h_0_phys, h_fut_targ[:, 2] - h_0_phys, encoder.k_eye3[2].expand(B, -1)], dim=-1)).view(B, act_dim, 65)
            loss_inv = (
                encoder.act_inv_dist.loss_masked(inv_l0, a_0, m1)
                + 0.7 * encoder.act_inv_dist.loss_masked(inv_l1, a_0, m2)
                + 0.5 * encoder.act_inv_dist.loss_masked(inv_l2, a_0, m3)
            ) / 2.2

            # Multi-horizon value spectrum shapes `h` via Uncertainty-Gated Relative Gradient-Norm Projection
            # (`||g_val|| <= 0.20 / (1 + 2 * sig_TD^2) * ||g_phys||`); `v_ctrl` reads detached `h_0_on` as a pure MVE readout!
            if rel_val_grad:
                hh_0_val = project_rel_val_grad(hh_0_on, phys_gn_ema, td_unc_ema, last_val_gn_post, cfg.rel_val_rho_max)
            else:
                hh_0_val = hh_0_on.detach()
            h_0_vctrl = h_0_on.detach()

            rl1_b, rl2_b = encoder.forward_v_rate_logits(torch.cat([hh_0_val, hh_0_val], dim=0), hb_hor)
            ce_sampled_rate = rate_dist.ce_from_probs(rl1_b, p_rate_both) + rate_dist.ce_from_probs(rl2_b, p_rate_both)

            vcl1, vcl2 = encoder.forward_v_ctrl_logits(h_0_vctrl)
            ce_v_ctrl = val_dist.ce_from_probs(vcl1, p_ctrl_mix) + val_dist.ce_from_probs(vcl2, p_ctrl_mix)

            iso_loss = (off_diag_corr_loss(c_0_on) + 0.5 * off_diag_corr_loss(h_0_on)) if iso_w > 0.0 else torch.zeros_like(kin_loss)

            enc_total_loss = (
                1.6 * (kin_loss / (1.0 + step_norm))
                + 0.8 * sys_id_loss
                + 1.5 * (lat_loss / step_norm)
                + 1.0 * (rew_loss / step_norm)
                + 0.5 * (cont_loss / step_norm)
                + 0.15 * loss_inv
                + cfg.rate_loss_weight * ce_sampled_rate
                + 0.45 * ce_v_ctrl
                + iso_w * iso_loss
            )
            enc_opt.zero_grad(set_to_none=False)
            enc_total_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    e_gn_t = _grad_norm_tensor(enc_clip_params)
            nn.utils.clip_grad_norm_(enc_clip_params, cfg.max_grad_norm, foreach=use_fe)
            enc_opt.step()
            if enc_rw or enc_cw:
                project_simbav2_weights(enc_rw, enc_cw)
            with torch.no_grad():
                torch._foreach_lerp_(enc_tp_t, enc_p_t, cfg.tau)
            if enc_trw or enc_tcw:
                project_simbav2_weights(enc_trw, enc_tcw)

            # =========================================================================
            # 3. Module 3 Update: Parameter-Free Antithetic `(+eps, -eps)` Precision Action Gradient
            # =========================================================================
            for p in frozen_for_actor:
                p.requires_grad_(False)

            a_pos, a_neg, mean_lp, lstd = actor.sample_antithetic(s_0_ctrl, u_0)
            s_2b = torch.cat([s_0_ctrl, s_0_ctrl], dim=0)
            a_2b = torch.cat([a_pos, a_neg], dim=0)

            ev_act_q = critic.evaluate(s_2b, a_2b, val_dist, s_eff_cur)
            q_dir_2b = ev_act_q["q_actor"]
            q_phys_2b, var_phys_2b, dis_2b = eval_3step_analytical_queue_mve(
                torch.cat([h_0_targ, h_0_targ], dim=0),
                torch.cat([c_0_targ, c_0_targ], dim=0),
                a_2b,
                torch.cat([a_prev1_0, a_prev1_0], dim=0),
            )
            with torch.no_grad():
                sig_q_sq = ev_act_q["ens_var"].detach() + 2e-4
                sig_p_sq = var_phys_2b.detach() + 2e-4
                lam_phys_2b = torch.clamp(sig_q_sq / (sig_q_sq + sig_p_sq), 0.15, 0.55)
                lam_phys_mean = lam_phys_2b.mean()

            j_2b = (1.0 - lam_phys_2b) * q_dir_2b + lam_phys_2b * q_phys_2b
            j_pos, j_neg = j_2b.chunk(2, dim=0)
            dis_pos, dis_neg = dis_2b.chunk(2, dim=0)
            # Exact unbiased antithetic expectation `0.5 * (J(+eps) + J(-eps))` — zero hand-picked weights!
            j_combined = 0.5 * (j_pos + j_neg)
            disagree = 0.5 * (dis_pos + dis_neg)

            with torch.no_grad():
                j_d = j_combined.detach()
                sj, _ = torch.sort(j_d)
                b_sc = torch.clamp(torch.maximum(sj[idx95] - sj[idx05], 2.0 * j_d.std()), min=0.05)
                ret_scale_ema.mul_(ema_decay).add_((1.0 - ema_decay) * b_sc)
                s_eff = torch.clamp(ret_scale_ema, min=0.05)
                ema_decay.fill_(0.99)

            alpha = log_alpha.exp().detach()
            actor_loss = -(j_combined / s_eff - cfg.beta_unc * disagree - alpha * mean_lp).mean()
            actor_opt.zero_grad(set_to_none=False)
            actor_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    a_gn_t = _grad_norm_tensor(act_clip_params)
            nn.utils.clip_grad_norm_(act_clip_params, cfg.max_grad_norm, foreach=use_fe)
            actor_opt.step()
            if act_rw or act_cw:
                project_simbav2_weights(act_rw, act_cw)

            for p in frozen_for_actor:
                p.requires_grad_(True)
            for p in actor_ema.parameters():
                p.requires_grad_(False)
            with torch.no_grad():
                torch._foreach_lerp_(actor_ema_p_t, actor_p_t, cfg.actor_ema_tau)
            if act_trw or act_tcw:
                project_simbav2_weights(act_trw, act_tcw)

            alpha_loss = -(log_alpha * (mean_lp.detach() + targ_ent_per_dim)).mean()
            alpha_opt.zero_grad(set_to_none=False)
            alpha_loss.backward()
            alpha_opt.step()
            with torch.no_grad():
                log_alpha.clamp_(math.log(cfg.alpha_min), math.log(cfg.alpha_max))

        with torch.no_grad():
            diag_buf[0] = crit_loss.detach()
            diag_buf[1] = ce_sampled_rate.detach()
            diag_buf[2] = q_pred_mean.mean()
            diag_buf[3] = s_eff
            diag_buf[4] = lam_phys_mean
            diag_buf[5:9] = w_log_vec
            diag_buf[9] = b1_sq_mean
            diag_buf[10] = log_alpha.exp().detach().squeeze(0)
            diag_buf[11] = lstd.detach().mean()
            diag_buf[12] = c_gn_t
            diag_buf[13] = e_gn_t
            diag_buf[14] = a_gn_t
            diag_buf[15] = last_phys_gn
            diag_buf[16] = last_val_gn_post
            diag_buf[17] = iso_loss.detach()

    learner_graph: Optional[torch.cuda.CUDAGraph] = None

    def capture_learner_graph() -> torch.cuda.CUDAGraph:
        for p in crit_params + all_enc_params + actor_params + [log_alpha]:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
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

    def refresh_episodic_memory(n_samp: int = 128) -> None:
        with torch.no_grad():
            mb = buffer.sample_batch(n_samp, W, K_phys, recent_frac=1.0)
            no8 = norm_obs_torch(mb["seq_obs"][:, :W])
            nd7 = norm_delta_torch(mb["seq_obs"][:, 1:W] - mb["seq_obs"][:, : W - 1])
            sa7 = mb["seq_act"][:, : W - 1]
            sm, _, _, hm_unit = enc_targ.encode_window(no8, nd7, sa7)
            am = mb["seq_act"][:, W - 1]
            sb20, ub20, _, _ = encode_targ_windows(mb["h20"]["bobs"], mb["h20"]["bact"])
            ab20 = actor_ema.act_deterministic(sb20, ub20)
            v20 = critic_targ.evaluate(sb20, ab20, val_dist, ret_scale_ema)["q_min"]
            y20 = mb["h20"]["r"] + mb["h20"]["disc"] * v20
            q0 = critic_targ.evaluate(sm, am, val_dist, ret_scale_ema)["q_min"]
            memory.insert_batch(hm_unit * enc_targ.lat_scale, am, y20 - q0)

    rng = np.random.default_rng(seed * 7919 + 31)
    obs_np = np.stack([env.reset(seed=seed * 10_000 + 1 + i * 997)[0] for i, env in enumerate(envs)], axis=0).astype(np.float32)
    obs_rms.update(obs_np)
    sync_rms_to_gpu()

    hist_obs_env = np.repeat(obs_np[:, None, :], W, axis=1)
    hist_act_env = np.zeros((N_envs, W - 1, act_dim), dtype=np.float32)
    ar_rhos = np.linspace(cfg.ar1_rho_min, cfg.ar1_rho_max, N_envs, dtype=np.float32)[:, None]
    ar_innov = np.sqrt(np.maximum(1.0 - ar_rhos * ar_rhos, 0.0)).astype(np.float32)
    ar1_eps = rng.standard_normal((N_envs, act_dim)).astype(np.float32)
    t0 = time.perf_counter()

    def do_eval(step_num: int) -> Dict[str, Any]:
        if step_num == budget_steps and memory.size >= 48:
            ev_act: EvalActor = PMCCV2EvalActor(
                enc_targ,
                actor_ema,
                critic_targ,
                val_dist,
                memory,
                obs_rms,
                delta_rms,
                obs_dim,
                act_dim,
                W,
                cfg.obs_clip,
                cfg.delta_clip,
                device,
                float(ret_scale_ema.item()),
                use_sys2=True,
            )
        else:
            ev_act = FastCPUPMCCV2EvalActor(
                enc_targ, actor_ema, obs_rms, delta_rms, obs_dim, act_dim, W, cfg.obs_clip, cfg.delta_clip
            )
        ev = evaluate_policy(task_id, ev_act, num_episodes=cfg.eval_episodes)
        ev["step"] = int(step_num)
        ev["wall_time_sec"] = round(time.perf_counter() - t0, 3)
        ev["w_horizons"] = [round(float(diag_buf[5 + j].item()), 4) for j in range(4)]
        ev["lam_phys"] = round(float(diag_buf[4].item()), 4)
        if verbose:
            succ_s = f" succ={ev['success_rate']*100:5.1f}%" if "success_rate" in ev else ""
            w_s = f"w=[{diag_buf[5]:.2f},{diag_buf[6]:.2f},{diag_buf[7]:.2f},{diag_buf[8]:.2f}]"
            print(
                f"[{cfg.algo_name} | {task_id:22s} | s{seed}] step={step_num:7d} "
                f"IQM={ev['iqm_return']:8.1f} Mean={ev['mean_return']:8.1f}{succ_s} "
                f"Q={float(diag_buf[2]):6.1f} {w_s} lamP={float(diag_buf[4]):.2f} t={ev['wall_time_sec']:5.1f}s",
                flush=True,
            )
        return ev

    checkpoints: List[Dict[str, Any]] = [do_eval(0)]
    env_steps, cycle_idx, nan_count, next_eval = 0, 0, 0, eval_interval
    collect_rounds = max(1, cfg.update_every_env_steps // N_envs)

    while env_steps < budget_steps:
        for _ in range(collect_rounds):
            ar1_eps = ar_rhos * ar1_eps + ar_innov * rng.standard_normal((N_envs, act_dim)).astype(np.float32)
            if env_steps < eff_warmup:
                act_np = np.tanh(1.15 * ar1_eps).astype(np.float32)
                expl_dev_np = np.ones((N_envs,), dtype=np.float32)
            else:
                with torch.no_grad():
                    no8_t = norm_obs_torch(torch.as_tensor(hist_obs_env, dtype=torch.float32, device=device))
                    nd7_t = norm_delta_torch(torch.as_tensor(hist_obs_env[:, 1:] - hist_obs_env[:, :-1], dtype=torch.float32, device=device))
                    ha7_t = torch.as_tensor(hist_act_env, dtype=torch.float32, device=device)
                    s_c, u_c, _, _ = enc_targ.encode_window(no8_t, nd7_t, ha7_t)
                    mu_c, lstd_c = actor(s_c, u_c)
                    det_c = torch.tanh(mu_c).cpu().numpy()
                    std_c = np.maximum(lstd_c.exp().cpu().numpy(), cfg.min_expl_std)
                    act_np = np.tanh(mu_c.cpu().numpy() + std_c * ar1_eps).astype(np.float32)
                    expl_dev_np = np.mean(np.square(act_np - det_c), axis=-1).astype(np.float32)

            nobs_l, robs_l, rew_l, term_l, done_l = [], [], [], [], []
            for i, env in enumerate(envs):
                no_i, r_i, term_i, trunc_i, _ = env.step(act_np[i])
                di = bool(term_i or trunc_i)
                nobs_l.append(no_i)
                rew_l.append(float(r_i))
                term_l.append(1.0 if term_i else 0.0)
                done_l.append(di)
                if di:
                    robs_l.append(env.reset()[0])
                    ar1_eps[i] = rng.standard_normal((act_dim,)).astype(np.float32)
                else:
                    robs_l.append(no_i)

            nobs_np, robs_np = np.stack(nobs_l).astype(np.float32), np.stack(robs_l).astype(np.float32)
            rew_np, term_np, done_np = np.asarray(rew_l, dtype=np.float32), np.asarray(term_l, dtype=np.float32), np.asarray(done_l, dtype=bool)
            if np.any(~done_np):
                delta_rms.update(nobs_np[~done_np] - obs_np[~done_np])
            obs_rms.update(robs_np)
            sync_rms_to_gpu()
            buffer.add_step_batch(obs_np, act_np, rew_np, nobs_np, term_np, done_np, expl_dev_np)

            hist_act_env[:, :-1] = hist_act_env[:, 1:]
            hist_act_env[:, -1] = act_np
            hist_obs_env[:, :-1] = hist_obs_env[:, 1:]
            hist_obs_env[:, -1] = robs_np
            for i in range(N_envs):
                if done_np[i]:
                    hist_obs_env[i] = robs_np[i][None, :]
                    hist_act_env[i].fill(0.0)
            obs_np = robs_np
            env_steps += N_envs

        cycle_idx += 1
        if env_steps >= eff_warmup:
            if memory.size == 0:
                refresh_episodic_memory(256)
            if not use_graph:
                run_learner_cycle()
            elif learner_graph is None:
                learner_graph = capture_learner_graph()
            else:
                learner_graph.replay()
            if torch.isnan(diag_buf).any():
                nan_count += 1
            if cycle_idx % 20 == 0:
                refresh_episodic_memory(128)

        while next_eval <= budget_steps and env_steps >= next_eval:
            checkpoints.append(do_eval(next_eval))
            next_eval += eval_interval
        if env_steps >= budget_steps and checkpoints[-1]["step"] != budget_steps:
            checkpoints.append(do_eval(budget_steps))

    for env in envs:
        env.close()

    probe = probe_pmcc_v2_horizon_and_steerability(task_id, enc_targ, actor_ema, rate_dist, obs_rms, delta_rms, device)
    unit_err = 0.0
    for w in enc_rw + crit_rw + act_rw:
        unit_err = max(unit_err, float((torch.linalg.vector_norm(w, dim=-1) - 1.0).abs().max().item()))
    for w in enc_cw + crit_cw + act_cw:
        unit_err = max(unit_err, float((torch.linalg.vector_norm(w, dim=1) - 1.0).abs().max().item()))

    extra = {
        "arm": cfg.arm,
        "nan_count": int(nan_count),
        "steps_per_sec": round(budget_steps / max(time.perf_counter() - t0, 1e-6), 1),
        "final_ret_scale": round(float(ret_scale_ema.item()), 4),
        "final_lam_phys": round(float(diag_buf[4].item()), 4),
        "final_w_horizons": [round(float(diag_buf[5 + j].item()), 4) for j in range(4)],
        "final_b1_sq": round(float(diag_buf[9].item()), 4),
        "final_alpha": round(float(diag_buf[10].item()), 5),
        "final_log_std": round(float(diag_buf[11].item()), 4),
        "critic_grad_norm": round(float(diag_buf[12].item()), 4),
        "encoder_grad_norm": round(float(diag_buf[13].item()), 4),
        "actor_grad_norm": round(float(diag_buf[14].item()), 4),
        "boundary_phys_grad_norm": round(float(diag_buf[15].item()), 5),
        "boundary_val_grad_norm_projected": round(float(diag_buf[16].item()), 5),
        "final_iso_corr_loss": round(float(diag_buf[17].item()), 5),
        "max_unit_weight_norm_err": round(unit_err, 7),
        "mem_size": int(memory.size),
        "multi_horizon_probe": probe,
    }
    if save_result:
        save_run_result(cfg.algo_name, task_id, seed, checkpoints, asdict(cfg), extra_metrics=extra, results_root=results_root)
    if save_ckpt_dir is not None:
        save_ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algo": cfg.algo_name,
                "arm": cfg.arm,
                "task_id": task_id,
                "seed": seed,
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "config": asdict(cfg),
                "enc_targ": enc_targ.state_dict(),
                "actor_ema": actor_ema.state_dict(),
                "critic_targ": critic_targ.state_dict(),
                "obs_rms_mean": obs_rms.mean,
                "obs_rms_var": obs_rms.var,
                "delta_rms_sq": delta_rms.sq_mean,
                "s_eff": float(ret_scale_ema.item()),
                "extra_metrics": extra,
            },
            save_ckpt_dir / f"{task_id}_seed{seed}.pt",
        )
    return {"checkpoints": checkpoints, "extra_metrics": extra}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=str, default="humanoid", choices=ALL_TASKS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", type=str, default="v2_rel_grad_iso", choices=VALID_PMCC_V2_ARMS)
    ap.add_argument("--algo-name", type=str, default="pmcc_v2")
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--eval-interval", type=int, default=None)
    ap.add_argument("--ckpt-dir", type=str, default=None)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    cfg = PMCCV2Config(algo_name=args.algo_name, arm=args.arm)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir is not None else None
    train_pmcc_v2(
        task_id=args.task,
        seed=args.seed,
        cfg=cfg,
        max_steps_override=args.budget,
        eval_interval_override=args.eval_interval,
        save_result=not args.no_save,
        save_ckpt_dir=ckpt_dir,
    )


if __name__ == "__main__":
    main()
