"""
AMHC: Adaptive Multi-Horizon Causal Control (`src/paradigms/amhc_control.py`).

First-Principles General Decision-Making Architecture & Controlled 4-Arm Ablation Suite:
  - Arm 0 (`arm0_heuristic_ref`):
      Reference PCHD engine with hand-coded optimistic gate `y_N >= y_1 -> g_N >= 0.75`,
      single coarse 101-bin SymExp Q, 32D Euclidean SysID + raw kin_decoder, constant `-beta_unc`.
  - Arm 1 (`arm1_learned_horizon_cv`):
      Replaces heuristic `y_N >= y_1` optimism with:
        (a) Zero-Mean Stochastic Terminal-Crash Control Variate:
              `Delta_crash = [Q_targ(x_last, a_beh) - Q_targ(x_last, a_stoch)]_-` (`<= 0` only on
              future off-policy exploratory terminations `term[last_q] == 1, M >= 1`), canceling
              exploratory fall bias on Humanoid/Walker/Hopper with ZERO 48-step Jensen inflation!
        (b) Learned 4-Horizon Distributional Value Spectrum `{p^{(1)}, p^{(5)}, p^{(20)}, p^{(50)}}`
            + Learned Empirical-Bayes Trajectory Precision Gate `w_h^*(x_t, tau) propto 1 / E_h(x_t, tau)`:
              `E_h = gamma^{2h} * alive_h * sigma_boot^2
                   + ((Y_CV^{(50)} - Y_CV^{(h)}) / s_eff)^2 * exp(-1.2 * D_50(tau))
                   + kappa_omega(x_t) * dev_h + beta_omega(x_t) * (age / 30000)`
            where `(kappa_omega(x_t), beta_omega(x_t))` are LEARNED via cross-horizon predictive
            accuracy against fresh near-on-policy returns! Automatically shifts weight toward `h=20,50`
            on delayed/bundled/sparse tasks (`hopper_delayed50`, `dmc_cartpole_sparse`) and toward
            `h=1,5` on off-policy dense Markov replay (`mw_drawer_open`, `dmc_humanoid_walk`).
  - Arm 2 (`arm2_shift_equivariant_adv`):
      Adds Unified Coarse-to-Fine Shift-Equivariant Vernier Residual + Soft-Bellman Empowerment:
        `Q^{(h)}(x, a) = Q_coarse^{(h)}(x, a) + 0.5 * s_A * (A_fine(x, a) - sg(A_fine(x, pi_ema(x))))`
      where `A_fine` (101-bin ExactSymExp on `[-3, 3]`) resolves millimeter-scale 1-step local action
      differentials around arbitrary value offsets (`V = +450` on `mw_drawer_open`) while preserving
      100% of `Q_coarse`'s global fall-cliff coupling and zero baseline drift at `a = pi_ema(x)`.
  - Arm 3 (`arm3_amhc_full`):
      Adds Energy-Matched SimBaV2 Hyperspherical Zero-JEPA D-PSR (`Conv1d(k=4)`, zero static `kin_decoder`,
      multi-step inverse action identifiability + counterfactual steering cycle + unit-norm weight projection),
      Smooth Epistemic Valence `lambda_ep` (curiosity under safe value flatness <-> caution under cliff risk),
      and Surprise-Gated Runtime System 2/3 (`LiveEpisodicSurpriseMemory`, `Delta_theta == 0` adaptation).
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

from src.baselines.simbav2_sac import (
    BatchedSimBaV2LERPBlock,
    BatchedSimBaV2ReadoutHead,
    SimBaV2UnitLinear,
    collect_projected_weights,
    hypersphere_norm,
    project_simbav2_weights,
)
from src.common.building_blocks import (
    CausalHistoryEvalAdapter,
    RunningMeanStd,
    SimBaTrunk,
    set_global_seed,
    symlog,
    symexp,
)
from src.envs.suite import ALL_TASKS, TASK_SPECS, make_env
from src.eval.protocol import RESULTS_ROOT, EvalActor, evaluate_policy, save_run_result

VALID_ARMS = (
    "arm0_heuristic_ref",
    "arm1_learned_horizon_cv",
    "arm2_shift_equivariant_adv",
    "arm3_amhc_full",
)


@dataclass
class AMHCConfig:
    algo_name: str = "amhc"
    arm: str = "arm3_amhc_full"
    history_len: int = 8  # W=8 observations -> 7 causal (delta_o, a) transitions

    sysid_dim: int = 64
    sysid_hidden: int = 160
    control_hidden_dim: int = 384
    adv_hidden_dim: int = 256
    num_blocks: int = 2
    phys_latent_dim: int = 256
    phys_hidden_dim: int = 256
    phys_ensemble: int = 2
    phys_horizon: int = 3

    phys_grad_blend: float = 0.40
    det_centerline_weight: float = 0.25
    beta_unc: float = 0.15
    beta_cur: float = 0.12
    vernier_weight: float = 0.50

    gamma: float = 0.99
    num_bins: int = 255
    vmin_symlog: float = -13.0
    vmax_symlog: float = 13.0
    atom_scale: float = 0.03  # 0.03 * symexp([-13, 13]) -> [-13272, +13272] w/ 0.0031 origin spacing!
    adv_bins: int = 101
    adv_symlog_max: float = 2.5
    target_smooth_eps: float = 0.04

    # Arm-0 legacy heuristic params (unused in Arms 1..3)
    retrace_kappa: float = 1.50
    recency_tau_steps: float = 30_000.0
    optimistic_gate_floor: float = 0.75
    alive_anchor_floor: float = 0.25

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
    recent_batch_frac: float = 0.60
    use_cuda_graph: bool = True

    ar1_rho_min: float = 0.25
    ar1_rho_max: float = 0.90
    min_expl_std: float = 0.06
    init_alpha: float = 0.02
    alpha_min: float = 1e-4
    alpha_max: float = 0.25
    target_entropy_per_dim: float = -0.65
    log_std_min: float = -5.0
    log_std_max: float = 1.5
    obs_clip: float = 10.0
    delta_clip: float = 5.0

    mem_capacity: int = 8_192
    k_mem: int = 32
    eval_episodes: int = 16


class ZeroCenteredRMS:
    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-4, clip: float = 5.0):
        self.sq_mean = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)
        self.clip = float(clip)

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == len(self.sq_mean.shape):
            arr = arr[None, ...]
        bc = float(arr.shape[0])
        bsq = np.mean(np.square(arr), axis=0)
        tot = self.count + bc
        self.sq_mean = np.maximum((self.sq_mean * self.count + bsq * bc) / tot, 1e-6)
        self.count = tot


def sphere_norm_fixed(x: torch.Tensor, radius: float, eps: float = 1e-8) -> torch.Tensor:
    return x * (radius / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + eps))


def scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    return x if scale == 1.0 else (x * scale + x.detach() * (1.0 - scale))


def _grad_norm_tensor(params: List[nn.Parameter]) -> torch.Tensor:
    grads = [torch.linalg.vector_norm(p.grad.detach()) for p in params if p.grad is not None]
    return torch.linalg.vector_norm(torch.stack(grads)) if grads else torch.zeros(())


class ExactSymExpCategorical(nn.Module):
    def __init__(
        self,
        num_bins: int = 255,
        vmin_symlog: float = -13.0,
        vmax_symlog: float = 13.0,
        smooth_eps: float = 0.04,
        atom_scale: float = 1.0,
    ):
        super().__init__()
        self.num_bins = int(num_bins)
        self.vmin_symlog = float(vmin_symlog)
        self.vmax_symlog = float(vmax_symlog)
        self.smooth_eps = float(smooth_eps)
        self.atom_scale = float(atom_scale)
        symlog_bins = torch.linspace(self.vmin_symlog, self.vmax_symlog, self.num_bins)
        atom_values = self.atom_scale * symexp(symlog_bins)
        self.register_buffer("symlog_bins", symlog_bins)
        self.register_buffer("atom_values", atom_values)

    def encode(self, target: torch.Tensor) -> torch.Tensor:
        t_clamped = torch.clamp(target, self.atom_values[0], self.atom_values[-1])
        y = symlog(t_clamped / self.atom_scale)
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
            eh = 0.5 * self.smooth_eps
            probs = (1.0 - self.smooth_eps) * probs + eh * (
                torch.cat([probs[..., :1], probs[..., :-1]], dim=-1)
                + torch.cat([probs[..., 1:], probs[..., -1:]], dim=-1)
            )
        return probs

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.sum(F.softmax(logits, dim=-1) * self.atom_values, dim=-1)

    def decode_mean_and_norm_var(
        self, logits: torch.Tensor, scale_norm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        probs = F.softmax(logits, dim=-1)
        mean = torch.sum(probs * self.atom_values, dim=-1)
        inv_s = 1.0 / torch.clamp(scale_norm, min=0.05)
        diff_norm = torch.clamp((self.atom_values - mean.unsqueeze(-1)) * inv_s, -25.0, 25.0)
        var_norm = torch.sum(probs * diff_norm.pow(2), dim=-1)
        return mean, var_norm

    def ce_from_probs(self, logits: torch.Tensor, tgt_probs: torch.Tensor) -> torch.Tensor:
        return -torch.sum(tgt_probs * F.log_softmax(logits, dim=-1), dim=-1).mean()


class LinearActionCategorical(nn.Module):
    def __init__(self, num_bins: int = 65, vmax: float = 1.0, smooth_eps: float = 0.02):
        super().__init__()
        self.num_bins, self.vmin, self.vmax, self.smooth_eps = int(num_bins), -float(vmax), float(vmax), float(smooth_eps)
        self.step = (self.vmax - self.vmin) / float(self.num_bins - 1)
        self.register_buffer("atom_values", torch.linspace(self.vmin, self.vmax, self.num_bins))

    def loss_masked(self, logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            pos = (torch.clamp(target.detach(), self.vmin, self.vmax) - self.vmin) / self.step
            lo = torch.clamp(pos.floor().long(), 0, self.num_bins - 2)
            hi = lo + 1
            f = torch.clamp(pos - lo.float(), 0.0, 1.0).unsqueeze(-1)
            p = torch.zeros((*target.shape, self.num_bins), dtype=target.dtype, device=target.device)
            p.scatter_add_(-1, lo.unsqueeze(-1), 1.0 - f)
            p.scatter_add_(-1, hi.unsqueeze(-1), f)
            if self.smooth_eps > 0.0:
                eh = 0.5 * self.smooth_eps
                p = (1.0 - self.smooth_eps) * p + eh * (
                    torch.cat([p[..., :1], p[..., :-1]], dim=-1) + torch.cat([p[..., 1:], p[..., -1:]], dim=-1)
                )
        ce = -torch.sum(p * F.log_softmax(logits, dim=-1), dim=-1).mean(dim=-1)
        return (ce * mask).sum() / (mask.sum() + 1e-6)


class CausalSysIDEncoder(nn.Module):
    """2-Layer Causal Conv1d(k=4) over 7-step `(norm_delta_o, act)` cause-effect windows."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        pd_dim: int,
        hidden_dim: int = 160,
        out_dim: int = 64,
        simbav2_mode: bool = False,
    ):
        super().__init__()
        self.simbav2_mode = bool(simbav2_mode)
        self.out_dim = int(out_dim)
        self.sphere_radius = (
            math.sqrt(min(32.0, max(12.0, 0.35 * float(pd_dim))))
            if self.simbav2_mode
            else math.sqrt(float(out_dim))
        )
        self.in_proj = nn.Linear(obs_dim + act_dim, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim)
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4, bias=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4, bias=True)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.out_proj = (
            SimBaV2UnitLinear(hidden_dim, out_dim) if self.simbav2_mode else nn.Linear(hidden_dim, out_dim)
        )

        nn.init.orthogonal_(self.in_proj.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.in_proj.bias)
        for cv in (self.conv1, self.conv2):
            nn.init.orthogonal_(cv.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(cv.bias)
        if not self.simbav2_mode:
            nn.init.orthogonal_(self.out_proj.weight, gain=1.0)
            nn.init.zeros_(self.out_proj.bias)

    def forward_sequence(self, norm_delta_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        x = torch.cat([norm_delta_seq, act_seq], dim=-1)
        h = F.silu(self.in_norm(self.in_proj(x)))
        c1 = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h1 = h[:, 3:, :] + F.silu(self.norm1(c1))
        c2 = self.conv2(h1.transpose(1, 2)).transpose(1, 2)
        h2 = h1[:, 3:, :] + F.silu(self.norm2(c2))
        if self.simbav2_mode:
            s_d = math.sqrt(float(h2.shape[-1]))
            return hypersphere_norm(self.out_proj(hypersphere_norm(h2) * s_d)) * self.sphere_radius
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


class ActionGroundedPhysicsModel(nn.Module):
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
        zero_jepa_dpsr: bool = False,
    ):
        super().__init__()
        self.ensemble_size = int(ensemble_size)
        self.latent_dim = int(latent_dim)
        self.act_dim = int(act_dim)
        self.zero_jepa_dpsr = bool(zero_jepa_dpsr)
        self.sphere_radius = math.sqrt(float(latent_dim))

        self.enc_trunk = SimBaTrunk(in_dim=x_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.enc_proj = (
            SimBaV2UnitLinear(hidden_dim, latent_dim)
            if self.zero_jepa_dpsr
            else nn.Linear(hidden_dim, latent_dim)
        )
        if not self.zero_jepa_dpsr:
            nn.init.orthogonal_(self.enc_proj.weight, gain=1.0)
            nn.init.zeros_(self.enc_proj.bias)

        self.dyn_in = BatchedEnsembleLinear(ensemble_size, latent_dim + act_dim, hidden_dim, gain=math.sqrt(2.0))
        self.dyn_blocks = nn.ModuleList(
            [BatchedEnsembleSimBaBlock(ensemble_size, hidden_dim) for _ in range(num_blocks)]
        )
        self.dyn_norm = EnsembleLayerNorm(ensemble_size, hidden_dim)
        self.delta_h_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, latent_dim, gain=0.1)
        self.rew_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, num_bins, gain=0.01)
        self.cont_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, 1, gain=0.1, init_bias=3.0)

        if self.zero_jepa_dpsr:
            self.drift_blk = BatchedSimBaV2LERPBlock(ensemble_size, latent_dim, latent_dim, 0.35)
            self.drift_head = BatchedSimBaV2ReadoutHead(ensemble_size, latent_dim, latent_dim, init_scale=0.08)
            self.act_dist = LinearActionCategorical(65, 1.0, 0.02)
            self.inv_net = nn.Sequential(
                nn.Linear(2 * latent_dim + 3, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, act_dim * 65),
            )
        # Preserve static 3D goal & full posture + velocity grounding [norm_o, norm_delta_o] across all arms!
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
        for vh in (self.v_head1, self.v_head2):
            nn.init.orthogonal_(vh.weight, gain=0.01)
            nn.init.zeros_(vh.bias)

        self.pi_mirror = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, act_dim),
        )

    def set_inv_grad(self, flag: bool) -> None:
        if self.zero_jepa_dpsr:
            for p in self.inv_net.parameters():
                p.requires_grad_(flag)

    def encode(self, x_full: torch.Tensor) -> torch.Tensor:
        if self.zero_jepa_dpsr:
            t_out = self.enc_trunk(x_full)
            t_sph = sphere_norm_fixed(t_out, math.sqrt(float(t_out.shape[-1])))
            return sphere_norm_fixed(self.enc_proj(t_sph), self.sphere_radius)
        return sphere_norm_fixed(self.enc_proj(self.enc_trunk(x_full)), self.sphere_radius)

    def _dyn_features(self, h: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        d = self.dyn_in(torch.cat([h, a], dim=-1))
        for blk in self.dyn_blocks:
            d = blk(d)
        return self.dyn_norm(d)

    def step(
        self, h: torch.Tensor, a: torch.Tensor, a_ref: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        d = self._dyn_features(h, a)
        steer = self.delta_h_head(d)
        # Preserve full-rank action Jacobian grad_a h_next without drift-canceling steer!
        h_next = sphere_norm_fixed(h + steer, self.sphere_radius)
        return h_next, self.rew_head(d), self.cont_head(d).squeeze(-1), steer

    def inverse_logits(self, h0: torch.Tensor, hk: torch.Tensor, k_idx: int) -> torch.Tensor:
        koh = torch.zeros((h0.shape[0], 3), dtype=h0.dtype, device=h0.device)
        koh[:, k_idx] = 1.0
        return self.inv_net(
            torch.cat([h0 / self.sphere_radius, (hk - h0) / self.sphere_radius, koh], dim=-1)
        ).view(h0.shape[0], self.act_dim, 65)

    def predict_value_logits(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig = h.shape[:-1]
        flat = h.reshape(-1, h.shape[-1])
        return (
            self.v_head1(self.v_trunk1(flat)).reshape(*orig, -1),
            self.v_head2(self.v_trunk2(flat)).reshape(*orig, -1),
        )

    def conservative_latent_value(self, h: torch.Tensor, dist: ExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.predict_value_logits(h)
        v1, v2 = dist.decode(l1), dist.decode(l2)
        return 0.75 * torch.minimum(v1, v2) + 0.25 * 0.5 * (v1 + v2)

    def predict_mirror_action(self, h: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.pi_mirror(h))


class AdaptiveMultiHorizonCritic(nn.Module):
    """
    Unified Multi-Horizon Distributional Critic:
      - Arm 0: Single 101-bin ExactSymExp Q(x, a).
      - Arm 1: 4-Horizon (`h in {1, 5, 20, 50}`) Value Spectrum `{p_m^{(h)}(.|x,a)}`
               + Learned Empirical-Bayes Precision Gate `w_h^*(x_t, tau)` with learned state-conditioned
               off-policy sensitivity `(kappa_omega(x_t), beta_omega(x_t))` + residual meta-gate!
      - Arms 2 & 3: + Coarse-to-Fine Shift-Equivariant Vernier Residual:
               `U^{(h)}(x, a) = Q_coarse^{(h)}(x, a) + 0.5 * s_A * (A_fine(x, a) - sg(A_fine(x, pi_ema(x))))`
               giving 0.0 baseline drift, full fall-cliff coupling, and millimeter local pull precision!
    """

    def __init__(
        self,
        x_dim: int,
        act_dim: int,
        hidden_dim: int = 384,
        adv_hidden_dim: int = 256,
        num_blocks: int = 2,
        num_bins: int = 255,
        adv_bins: int = 101,
        multi_horizon_heads: bool = True,
        shift_equivariant: bool = True,
        vernier_weight: float = 0.50,
    ):
        super().__init__()
        self.num_bins = int(num_bins)
        self.multi_horizon_heads = bool(multi_horizon_heads)
        self.shift_equivariant = bool(shift_equivariant)
        self.vernier_weight = float(vernier_weight)
        self.num_h = 4 if self.multi_horizon_heads else 1
        out_bins = self.num_h * self.num_bins

        self.q_trunks = nn.ModuleList(
            [
                SimBaTrunk(in_dim=x_dim + act_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
                for _ in range(2)
            ]
        )
        self.q_heads = nn.ModuleList([nn.Linear(hidden_dim, out_bins) for _ in range(2)])
        for qh in self.q_heads:
            nn.init.orthogonal_(qh.weight, gain=0.01)
            nn.init.zeros_(qh.bias)

        if self.shift_equivariant:
            self.v_trunk = SimBaTrunk(in_dim=x_dim, hidden_dim=adv_hidden_dim, num_blocks=num_blocks, sphere_norm=False)
            self.v_head = nn.Linear(adv_hidden_dim, num_bins)
            nn.init.zeros_(self.v_head.weight)
            nn.init.zeros_(self.v_head.bias)
            self.adv_trunks = nn.ModuleList(
                [
                    SimBaTrunk(
                        in_dim=x_dim + act_dim,
                        hidden_dim=adv_hidden_dim,
                        num_blocks=num_blocks,
                        sphere_norm=False,
                    )
                    for _ in range(2)
                ]
            )
            self.adv_heads = nn.ModuleList([nn.Linear(adv_hidden_dim, adv_bins) for _ in range(2)])
            for ah in self.adv_heads:
                nn.init.zeros_(ah.weight)
                nn.init.zeros_(ah.bias)

        if self.multi_horizon_heads:
            self.register_buffer(
                "gamma2h_vec",
                torch.tensor([[0.99 ** 2, 0.99 ** 10, 0.99 ** 40, 0.99 ** 100]], dtype=torch.float32),
            )
            self.register_buffer(
                "age_scale_vec",
                torch.tensor([[0.0, 0.25, 0.65, 1.0]], dtype=torch.float32),
            )
            self.register_buffer(
                "onpol_slope_vec",
                torch.tensor([[0.0, 0.04, 0.12, 0.22]], dtype=torch.float32),
            )
            # Learned state-conditioned off-policy sensitivity `(log_kappa, log_beta)` + 4-horizon residual gate!
            self.horizon_learner = nn.Sequential(
                nn.Linear(x_dim + 8, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Linear(128, 6),  # [0]: delta_log_kappa, [1]: delta_log_beta, [2:6]: meta_residual_logits
            )
            nn.init.zeros_(self.horizon_learner[-1].weight)
            nn.init.zeros_(self.horizon_learner[-1].bias)

    def forward_q_spectrum_logits(self, x: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xa = torch.cat([x, a], dim=-1)
        B = x.shape[0]
        return (
            self.q_heads[0](self.q_trunks[0](xa)).view(B, self.num_h, self.num_bins),
            self.q_heads[1](self.q_trunks[1](xa)).view(B, self.num_h, self.num_bins),
        )

    def forward_v_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.v_head(self.v_trunk(x))

    def forward_adv_logits(self, x: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xa = torch.cat([x, a], dim=-1)
        return self.adv_heads[0](self.adv_trunks[0](xa)), self.adv_heads[1](self.adv_trunks[1](xa))

    def centered_vernier_adv(
        self, x: torch.Tensor, a: torch.Tensor, a_ref: torch.Tensor, adv_dist: ExactSymExpCategorical
    ) -> torch.Tensor:
        al1, al2 = self.forward_adv_logits(x, a)
        a1, a2 = adv_dist.decode(al1), adv_dist.decode(al2)
        a_cons = 0.75 * torch.minimum(a1, a2) + 0.25 * 0.5 * (a1 + a2)
        with torch.no_grad():
            rl1, rl2 = self.forward_adv_logits(x.detach(), a_ref.detach())
            r1, r2 = adv_dist.decode(rl1), adv_dist.decode(rl2)
            r_cons = 0.75 * torch.minimum(r1, r2) + 0.25 * 0.5 * (r1 + r2)
        return a_cons - r_cons

    def compute_horizon_weights(
        self,
        x: torch.Tensor,
        q1: torch.Tensor,
        q2: torch.Tensor,
        dist_var: torch.Tensor,
        s_eff: torch.Tensor,
        dev_vec: Optional[torch.Tensor] = None,
        age_norm: Optional[torch.Tensor] = None,
        alive_vec: Optional[torch.Tensor] = None,
        td_gap_sq_vec: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute learned task- and trajectory-adaptive horizon weights `w_h [B, 4]` from:
          `E_h(x, tau) = gamma^{2h} * alive_h * sigma_boot^2
                       + td_gap_h^2
                       + kappa_omega(x) * dev_h + beta_omega(x) * age_norm`
        Note: When `dev_vec` / `age_norm` are None (e.g., evaluating `V(x_boot)` or `pi(x)` for a
        FUTURE hypothetical on-policy trajectory!), `dev_h = 0, age = 0`, and bias is read directly
        from the learned value-spectrum divergence `(mu^{(50)} - mu^{(h)})^2`!
        """
        B = x.shape[0]
        if not self.multi_horizon_heads:
            return (
                torch.ones((B, 1), dtype=x.dtype, device=x.device),
                torch.zeros((B, 1), dtype=x.dtype, device=x.device),
                torch.zeros((B,), dtype=x.dtype, device=x.device),
            )

        inv_s = 1.0 / torch.clamp(s_eff, min=0.05)
        q_mean = 0.5 * (q1 + q2)
        ens_var = 0.5 * ((q1 - q2) * inv_s).pow(2)
        sig_pred_sq = torch.clamp(0.25 * dist_var + ens_var + 0.04, min=0.04, max=50.0)

        g2h = self.gamma2h_vec.to(dtype=x.dtype)
        al_v = torch.ones((B, 4), dtype=x.dtype, device=x.device) if alive_vec is None else alive_vec
        boot_err_h = g2h * al_v * sig_pred_sq

        pred_gap_sq = F.relu(((q_mean[:, 3:4] - q_mean) * inv_s).pow(2) - 0.25 * sig_pred_sq[:, 3:4])
        pred_gap_sq = torch.cat([pred_gap_sq[:, :3], torch.zeros_like(pred_gap_sq[:, 3:4])], dim=-1)
        bias_h_sq = pred_gap_sq if td_gap_sq_vec is None else torch.maximum(pred_gap_sq, td_gap_sq_vec)

        stats_feat = torch.cat([torch.log1p(bias_h_sq), torch.log1p(sig_pred_sq)], dim=-1).detach()
        hl_out = self.horizon_learner(torch.cat([x.detach(), stats_feat], dim=-1))
        # Positive learned drift sensitivities kappa in [0.25, 6.0], beta in [0.15, 4.0]
        kappa = 1.25 * torch.exp(1.5 * torch.tanh(hl_out[:, 0:1]))
        beta = 0.80 * torch.exp(1.5 * torch.tanh(hl_out[:, 1:2]))
        meta_res = 0.45 * torch.tanh(hl_out[:, 2:6])

        if dev_vec is not None and age_norm is not None:
            age_scale = self.age_scale_vec.to(dtype=x.dtype)
            off_err_h = kappa * dev_vec + beta * age_norm.unsqueeze(-1) * age_scale
        else:
            # Hypothetical on-policy evaluation (actor / bootstrap): mild horizon variance slope only
            off_err_h = self.onpol_slope_vec.to(dtype=x.dtype)

        tot_err_h = boot_err_h.detach() + bias_h_sq.detach() + off_err_h
        eb_log_prec = -torch.log(tot_err_h + 0.05)
        w_h = F.softmax(eb_log_prec + meta_res, dim=-1)
        return w_h, eb_log_prec.detach(), bias_h_sq[:, 0].detach()

    def evaluate_for_control(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        a_ref: torch.Tensor,
        val_dist: ExactSymExpCategorical,
        adv_dist: ExactSymExpCategorical,
        s_a: torch.Tensor,
        s_eff: torch.Tensor,
        fixed_w_h: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        l1, l2 = self.forward_q_spectrum_logits(x, a)
        q1, var1 = val_dist.decode_mean_and_norm_var(l1, s_eff)
        q2, var2 = val_dist.decode_mean_and_norm_var(l2, s_eff)
        q_min_h = torch.minimum(q1, q2)
        q_act_h = 0.75 * q_min_h + 0.25 * 0.5 * (q1 + q2)

        if fixed_w_h is None:
            w_h, _, b1_sq = self.compute_horizon_weights(x, q1, q2, 0.5 * (var1 + var2), s_eff)
        else:
            w_h = fixed_w_h
            b1_sq = torch.zeros((x.shape[0],), dtype=x.dtype, device=x.device)

        q_min = torch.sum(w_h * q_min_h, dim=-1)
        q_actor = torch.sum(w_h * q_act_h, dim=-1)
        if self.shift_equivariant:
            vernier = self.vernier_weight * torch.clamp(s_a, min=0.05) * self.centered_vernier_adv(x, a, a_ref, adv_dist)
            q_actor = q_actor + vernier
        return {
            "q_min": q_min,
            "q_actor": q_actor,
            "w_h": w_h,
            "b1_sq": b1_sq,
            "ens_std": (q1 - q2).abs().mean(dim=-1),
        }


class LocallyLinearSimBaActor(nn.Module):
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

    def sample_with_centerline(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(x)
        det_action = torch.tanh(mean)
        std = log_std.exp()
        eps = torch.randn_like(mean)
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


class LiveEpisodicSurpriseMemory(nn.Module):
    def __init__(self, z_dim: int, act_dim: int, cap: int = 8_192, k_mem: int = 32):
        super().__init__()
        self.cap, self.z_dim, self.act_dim, self.k_mem = int(cap), int(z_dim), int(act_dim), min(int(k_mem), int(cap))
        self.ptr, self.size = 0, 0
        self.register_buffer("mem_z", torch.zeros((self.cap, self.z_dim)))
        self.register_buffer("mem_a", torch.zeros((self.cap, self.act_dim)))
        self.register_buffer("mem_res", torch.zeros((self.cap,)))
        self.register_buffer("mem_mask", torch.zeros((self.cap,)))
        self.register_buffer("eye_k", torch.eye(self.k_mem).unsqueeze(0))

    @torch.no_grad()
    def insert_batch(self, z: torch.Tensor, a: torch.Tensor, res: torch.Tensor) -> None:
        zt = hypersphere_norm(z.detach().float().reshape(-1, self.z_dim))
        at = a.detach().float().reshape(-1, self.act_dim)
        rt = res.detach().float().reshape(-1)
        n = min(int(zt.shape[0]), self.cap)
        if n == 0:
            return
        zt, at, rt = zt[-n:], at[-n:], rt[-n:]
        end = self.ptr + n
        if end <= self.cap:
            self.mem_z[self.ptr : end].copy_(zt)
            self.mem_a[self.ptr : end].copy_(at)
            self.mem_res[self.ptr : end].copy_(rt)
            self.mem_mask[self.ptr : end].fill_(1.0)
        else:
            f = self.cap - self.ptr
            self.mem_z[self.ptr :].copy_(zt[:f])
            self.mem_z[: n - f].copy_(zt[f:])
            self.mem_a[self.ptr :].copy_(at[:f])
            self.mem_a[: n - f].copy_(at[f:])
            self.mem_res[self.ptr :].copy_(rt[:f])
            self.mem_res[: n - f].copy_(rt[f:])
            self.mem_mask[self.ptr :].fill_(1.0)
            self.mem_mask[: n - f].fill_(1.0)
        self.ptr = end % self.cap
        self.size = min(self.size + n, self.cap)

    @torch.no_grad()
    def query_local_linear(self, qz: torch.Tensor, s_eff: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        qz_u = hypersphere_norm(qz)
        sims, idx = torch.topk((qz_u @ self.mem_z.T) - 3.0 * (1.0 - self.mem_mask.unsqueeze(0)), k=self.k_mem, dim=-1)
        nb_a, nb_r = self.mem_a[idx], self.mem_res[idx]
        w = F.softmax(16.0 * (sims - sims.max(dim=-1, keepdim=True).values), dim=-1)
        r_bar = torch.sum(w * nb_r, dim=-1, keepdim=True)
        a_bar = torch.bmm(w.unsqueeze(1), nb_a).squeeze(1)
        sw = torch.sqrt(w + 1e-8)
        ha = sw.unsqueeze(-1) * (nb_a - a_bar.unsqueeze(1))
        hy = (sw * (nb_r - r_bar)).unsqueeze(-1)
        gram = torch.bmm(ha, ha.transpose(1, 2)) + 0.15 * self.eye_k
        alpha = torch.linalg.solve(gram, hy)
        g_a = torch.bmm(ha.transpose(1, 2), alpha).squeeze(-1)
        g_dens = torch.clamp((sims[:, :8].mean(dim=-1) - 0.72) / 0.15, 0.0, 1.0)
        g_surp = torch.clamp(r_bar.squeeze(-1).abs() / (0.25 * max(s_eff, 0.1) + 0.25), 0.0, 1.0)
        gate = 0.45 * float(self.size >= 48) * g_dens * g_surp
        return r_bar.squeeze(-1), g_a, a_bar, gate


class AMHCTrajectoryBuffer:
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

        self.gamma_pows = self.gamma ** torch.arange(max_horizon + 2, dtype=torch.float32, device=device)
        self.zero_act = torch.zeros((1, 1, self.act_dim), dtype=torch.float32, device=device)
        self._offs_cache: Dict[Tuple[int, int], torch.Tensor] = {}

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
        p = self.ptr
        self.obs[:, p].copy_(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        self.act[:, p].copy_(torch.as_tensor(act, dtype=torch.float32, device=self.device))
        self.rew[:, p].copy_(torch.as_tensor(rew, dtype=torch.float32, device=self.device))
        self.next_obs[:, p].copy_(torch.as_tensor(next_obs, dtype=torch.float32, device=self.device))
        self.term[:, p].copy_(torch.as_tensor(term, dtype=torch.float32, device=self.device))
        self.expl_dev[:, p].copy_(torch.as_tensor(expl_dev, dtype=torch.float32, device=self.device))
        self.ep_start[:, p].copy_(torch.as_tensor(self.cur_ep_start, dtype=torch.long, device=self.device))

        for i in range(self.num_envs):
            if done[i]:
                s_i = int(self.cur_ep_start[i])
                self.ep_end[i, s_i : p + 1] = p
                self.cur_ep_start[i] = p + 1

        self.ptr = p + 1
        self.ptr_f64_gpu.fill_(float(self.ptr))
        self.ptr_f32_gpu.fill_(float(self.ptr))
        self.max_ptr_gpu.fill_(max(self.ptr - 1, 0))
        rec_lo = max(0, self.ptr - self.recent_window_per_env)
        self.rec_lo_f64_gpu.fill_(float(rec_lo))
        self.rec_span_f64_gpu.fill_(float(max(self.ptr - rec_lo, 1)))

    def _extract_at_window(
        self, env_idx: torch.Tensor, q_step: torch.Tensor, s: torch.Tensor, W: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        offs_obs = self._get_arange(-(W - 1), 1)
        obs_w = self.obs[env_idx[:, None], torch.maximum(q_step[:, None] + offs_obs[None, :], s[:, None])]
        offs_pa = self._get_arange(-(W - 1), 0)
        raw_pa = q_step[:, None] + offs_pa[None, :]
        prev_act = torch.where(
            (raw_pa >= s[:, None]).unsqueeze(-1),
            self.act[env_idx[:, None], torch.maximum(raw_pa, s[:, None])],
            self.zero_act,
        )
        return obs_w, prev_act, self.act[env_idx, q_step]

    def _extract_after_window(
        self, env_idx: torch.Tensor, last_q: torch.Tensor, s: torch.Tensor, W: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        offs_prev = self._get_arange(-(W - 2), 1)
        slots_prev = torch.maximum(last_q[:, None] + offs_prev[None, :], s[:, None])
        boot_obs = torch.cat([self.obs[env_idx[:, None], slots_prev], self.next_obs[env_idx, last_q].unsqueeze(1)], dim=1)
        raw_act_slots = last_q[:, None] + offs_prev[None, :]
        boot_act = torch.where(
            (raw_act_slots >= s[:, None]).unsqueeze(-1),
            self.act[env_idx[:, None], torch.maximum(raw_act_slots, s[:, None])],
            self.zero_act,
        )
        return boot_obs, boot_act

    def _horizon_with_crash_cv(
        self,
        env_idx: torch.Tensor,
        t_idx: torch.Tensor,
        s: torch.Tensor,
        e: torch.Tensor,
        horizon_n: int,
        W: int,
    ) -> Dict[str, torch.Tensor]:
        offs = self._get_arange(0, horizon_n)
        q_grid = t_idx[:, None] + offs[None, :]
        valid = q_grid <= e[:, None]
        q_clamped = torch.minimum(q_grid, e[:, None])
        rews = torch.where(valid, self.rew[env_idx[:, None], q_clamped], 0.0)
        disc_rew_sum = torch.matmul(rews, self.gamma_pows[:horizon_n])

        devs = torch.where(valid[:, 1:], self.expl_dev[env_idx[:, None], q_clamped[:, 1:]], 0.0)
        cum_expl_dev = devs.sum(dim=-1)

        last_q = torch.minimum(t_idx + (horizon_n - 1), e)
        M_step = last_q - t_idx  # 0 .. horizon_n - 1
        steps_taken = M_step + 1
        term_last = self.term[env_idx, last_q]
        alive_after = 1.0 - term_last
        boot_discount = self.gamma_pows[steps_taken] * alive_after
        boot_obs, boot_act = self._extract_after_window(env_idx, last_q, s, W)

        # Future-step terminal crash weight (ONLY fires when a FUTURE step j >= 1 terminated the episode!)
        crash_w = ((M_step >= 1) & (term_last > 0.5)).float() * self.gamma_pows[torch.clamp(M_step, min=0)]
        q_last_safe = torch.minimum(torch.maximum(last_q, t_idx), e)
        lo_obs, lo_pa, lo_ca = self._extract_at_window(env_idx, q_last_safe, s, W)

        return {
            "r": disc_rew_sum,
            "disc": boot_discount,
            "alive": alive_after,
            "dev": cum_expl_dev,
            "bobs": boot_obs,
            "bact": boot_act,
            "crash_w": crash_w,
            "lo_obs": lo_obs,
            "lo_pa": lo_pa,
            "lo_ca": lo_ca,
        }

    def sample_batch(
        self, batch_size: int, W: int, K_phys: int, recent_frac: float = 0.60
    ) -> Dict[str, Any]:
        B = int(batch_size)
        B_rec = int(round(B * recent_frac))
        B_uni = B - B_rec

        env_idx = torch.clamp(
            (torch.rand((B,), dtype=torch.float64, device=self.device) * float(self.num_envs)).long(),
            0,
            self.num_envs - 1,
        )
        t_uni = torch.minimum(
            (torch.rand((B_uni,), dtype=torch.float64, device=self.device) * self.ptr_f64_gpu).long(),
            self.max_ptr_gpu,
        )
        t_rec = torch.minimum(
            (
                self.rec_lo_f64_gpu
                + torch.rand((B_rec,), dtype=torch.float64, device=self.device) * self.rec_span_f64_gpu
            ).long(),
            self.max_ptr_gpu,
        )
        t_idx = torch.cat([t_uni, t_rec], dim=0)
        age_env_steps = torch.clamp(self.ptr_f32_gpu - t_idx.float(), min=0.0) * float(self.num_envs)

        s = self.ep_start[env_idx, t_idx]
        e = torch.minimum(self.ep_end[env_idx, t_idx], self.max_ptr_gpu)

        offs_hist = self._get_arange(-(W - 1), 1)
        obs_hist = self.obs[env_idx[:, None], torch.maximum(t_idx[:, None] + offs_hist[None, :], s[:, None])]
        offs_fut = self._get_arange(0, K_phys)
        q_fut_raw = t_idx[:, None] + offs_fut[None, :]
        valid_phys = (q_fut_raw <= e[:, None]).float()
        q_fut = torch.minimum(q_fut_raw, e[:, None])
        seq_obs = torch.cat([obs_hist, self.next_obs[env_idx[:, None], q_fut]], dim=1)

        offs_act = self._get_arange(-(W - 1), K_phys)
        q_act_raw = t_idx[:, None] + offs_act[None, :]
        act_valid = (q_act_raw >= s[:, None]) & (q_act_raw <= e[:, None])
        seq_act = torch.where(
            act_valid.unsqueeze(-1),
            self.act[env_idx[:, None], torch.clamp(q_act_raw, s[:, None], e[:, None])],
            self.zero_act,
        )

        fut_rew = torch.where(valid_phys > 0.5, self.rew[env_idx[:, None], q_fut], 0.0)
        fut_term = torch.where(valid_phys > 0.5, self.term[env_idx[:, None], q_fut], 0.0)

        h5 = self._horizon_with_crash_cv(env_idx, t_idx, s, e, 5, W)
        h20 = self._horizon_with_crash_cv(env_idx, t_idx, s, e, 20, W)
        h50 = self._horizon_with_crash_cv(env_idx, t_idx, s, e, 50, W)

        return {
            "seq_obs": seq_obs,
            "seq_act": seq_act,
            "age_env_steps": age_env_steps,
            "valid_phys": valid_phys,
            "fut_rew": fut_rew,
            "fut_term": fut_term,
            "r_1": fut_rew[:, 0],
            "disc_1": self.gamma * (1.0 - fut_term[:, 0]),
            "alive_1": 1.0 - fut_term[:, 0],
            "h5": h5,
            "h20": h20,
            "h50": h50,
        }


class _CombinedCPUEvalModule(nn.Module):
    """Fused TorchScript-traceable CPU deterministic controller (~1.1s for 16 eval episodes, 0 GPU contention!)."""

    def __init__(self, sysid: CausalSysIDEncoder, actor: LocallyLinearSimBaActor):
        super().__init__()
        self.sysid = sysid
        self.actor = actor

    def forward(self, norm_delta_7: torch.Tensor, hist_act_7: torch.Tensor, norm_o_cur: torch.Tensor) -> torch.Tensor:
        z_sys = self.sysid.forward_single(norm_delta_7, hist_act_7)
        x_t = torch.cat([norm_o_cur, norm_delta_7[:, -1], hist_act_7[:, -1], hist_act_7[:, -2], z_sys], dim=-1)
        mean, _ = self.actor(x_t)
        return torch.tanh(mean)


def build_fast_cpu_eval_actor(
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
    o_clip, d_clip = float(obs_clip), float(delta_clip)

    @torch.no_grad()
    def _policy_fn(hist_obs: np.ndarray, hist_act: np.ndarray) -> np.ndarray:
        norm_o_cur = np.clip((hist_obs[-1:] - obs_mean) * obs_inv_std, -o_clip, o_clip)
        norm_delta = np.clip((hist_obs[1:] - hist_obs[:-1]) * delta_inv_rms, -d_clip, d_clip)
        act_t = traced(
            torch.from_numpy(norm_delta).unsqueeze(0),
            torch.from_numpy(hist_act).unsqueeze(0),
            torch.from_numpy(norm_o_cur),
        )
        return np.clip(act_t.squeeze(0).numpy().astype(np.float32), -1.0, 1.0)

    return CausalHistoryEvalAdapter(
        obs_dim=obs_dim, act_dim=act_dim, history_len=history_len, policy_fn=_policy_fn, chunk_exec_steps=1
    )


class AMHCSurpriseGatedEvalActor(EvalActor):
    """
    Fast & Slow Runtime Controller (used at final checkpoint & test-time OOD / Zero-Grad Fault Recovery):
      - Default steps: 1-pass deterministic System 1 (`0.37 ms`).
      - High-surprise / damage states (`ens_std` in top 12% tail + episodic memory active):
        2-step trust-region 1st-order counterfactual steering + `LiveEpisodicSurpriseMemory`.
    """

    def __init__(
        self,
        sysid_enc: CausalSysIDEncoder,
        actor: LocallyLinearSimBaActor,
        critic: AdaptiveMultiHorizonCritic,
        phys_model: ActionGroundedPhysicsModel,
        val_dist: ExactSymExpCategorical,
        adv_dist: ExactSymExpCategorical,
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
        s_a_val: float = 0.25,
        use_sys2: bool = True,
        record_z: bool = False,
    ):
        self.sysid, self.actor, self.critic, self.phys = sysid_enc, actor, critic, phys_model
        self.val_dist, self.adv_dist, self.memory = val_dist, adv_dist, memory
        self.obs_dim, self.act_dim, self.W = int(obs_dim), int(act_dim), int(history_len)
        self.obs_clip, self.delta_clip, self.device = float(obs_clip), float(delta_clip), device
        self.use_sys2, self.record_z = bool(use_sys2), bool(record_z)
        self.obs_mean = obs_rms.mean.astype(np.float32).copy()
        self.obs_inv_std = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
        self.delta_inv_rms = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).copy()
        self.s_eff_val, self.s_a_val = max(float(s_eff_val), 0.05), max(float(s_a_val), 0.05)

        self._hist_obs = np.zeros((self.W, self.obs_dim), dtype=np.float32)
        self._hist_act = np.zeros((self.W - 1, self.act_dim), dtype=np.float32)
        self._has_obs = False
        self._sig_hist: List[float] = []
        self.sys2_calls = 0
        self.total_calls = 0
        self.last_z: Optional[np.ndarray] = None
        self.last_x: Optional[torch.Tensor] = None

    def reset_episode(self) -> None:
        self._hist_obs.fill(0.0)
        self._hist_act.fill(0.0)
        self._has_obs = False
        self.last_z = None
        self.last_x = None

    def _deliberate(self, x_t: torch.Tensor, h_0: torch.Tensor, a_init: torch.Tensor) -> torch.Tensor:
        s_eff_t = torch.tensor(self.s_eff_val, dtype=torch.float32, device=self.device)
        s_a_t = torch.tensor(self.s_a_val, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            sp0 = self.critic.evaluate_for_control(x_t, a_init, a_init, self.val_dist, self.adv_dist, s_a_t, s_eff_t)
            w_fix, q_base = sp0["w_h"], sp0["q_min"]
            mem_r0, mem_ga, mem_ab, mem_gate = (
                self.memory.query_local_linear(h_0, self.s_eff_val)
                if self.memory.size >= 48
                else (
                    torch.zeros((1,), device=self.device),
                    torch.zeros((1, self.act_dim), device=self.device),
                    a_init,
                    torch.zeros((1,), device=self.device),
                )
            )

        leaf_p = list(self.critic.parameters()) + list(self.phys.parameters())
        prev_req = [p.requires_grad for p in leaf_p]
        for p in leaf_p:
            p.requires_grad_(False)
        try:
            def _score(ac: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                sp = self.critic.evaluate_for_control(
                    x_t, ac, a_init, self.val_dist, self.adv_dist, s_a_t, s_eff_t, fixed_w_h=w_fix
                )
                M = self.phys.ensemble_size
                h1, r0_l, c0_l, _ = self.phys.step(
                    h_0.unsqueeze(0).expand(M, -1, -1),
                    ac.unsqueeze(0).expand(M, -1, -1),
                    a_ref=a_init.unsqueeze(0).expand(M, -1, -1),
                )
                g1 = (self.val_dist.decode(r0_l) + 0.99 * torch.sigmoid(c0_l) * self.phys.conservative_latent_value(h1, self.val_dist)).mean(dim=0)
                unc = h1.var(dim=0, unbiased=False).mean(dim=-1)
                mem_t = mem_gate * (mem_r0 + torch.sum(mem_ga * (ac - mem_ab), dim=-1))
                return 0.70 * sp["q_actor"] + 0.30 * g1 - 0.15 * unc + mem_t, sp["q_min"]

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

        no_cur = np.clip((self._hist_obs[-1:] - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)
        nd_7 = np.clip((self._hist_obs[1:] - self._hist_obs[:-1]) * self.delta_inv_rms, -self.delta_clip, self.delta_clip)

        with torch.no_grad():
            nd_t = torch.as_tensor(nd_7, dtype=torch.float32, device=self.device).unsqueeze(0)
            ha_t = torch.as_tensor(self._hist_act, dtype=torch.float32, device=self.device).unsqueeze(0)
            no_t = torch.as_tensor(no_cur, dtype=torch.float32, device=self.device)
            z_sys = self.sysid.forward_single(nd_t, ha_t)
            x_t = torch.cat([no_t, nd_t[:, -1], ha_t[:, -1], ha_t[:, -2], z_sys], dim=-1)
            a_out = self.actor.act_deterministic(x_t)

            if self.use_sys2:
                s_eff_t = torch.tensor(self.s_eff_val, dtype=torch.float32, device=self.device)
                s_a_t = torch.tensor(self.s_a_val, dtype=torch.float32, device=self.device)
                sp = self.critic.evaluate_for_control(x_t, a_out, a_out, self.val_dist, self.adv_dist, s_a_t, s_eff_t)
                sig = float((sp["ens_std"][0] / max(self.s_eff_val, 0.25)).item())
                self._sig_hist.append(sig)
                self._sig_hist = self._sig_hist[-256:]
                if self.memory.size >= 48 and len(self._sig_hist) >= 32 and sig > max(
                    float(np.quantile(self._sig_hist[:-1], 0.88)),
                    float(np.mean(self._sig_hist[:-1]) + 1.0 * np.std(self._sig_hist[:-1])),
                ):
                    self.sys2_calls += 1
                    a_out = self._deliberate(x_t, self.phys.encode(x_t), a_out)
            if self.record_z:
                self.last_z = self.phys.encode(x_t)[0].detach().cpu().numpy().copy()
                self.last_x = x_t.detach().clone()

        a_np = np.clip(a_out[0].detach().cpu().numpy().astype(np.float32), -1.0, 1.0)
        self._hist_act[:-1] = self._hist_act[1:]
        self._hist_act[-1] = a_np
        return a_np


def collect_unit_weights_for_projection(module: nn.Module) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    row_w, col_w = collect_projected_weights(module)
    conv_w: List[torch.Tensor] = []
    for sub in module.modules():
        if isinstance(sub, CausalSysIDEncoder) and sub.simbav2_mode:
            conv_w.extend([sub.conv1.weight, sub.conv2.weight])
    return row_w, col_w, conv_w


@torch.no_grad()
def project_unit_weights(row_w: List[torch.Tensor], col_w: List[torch.Tensor], conv_w: List[torch.Tensor]) -> None:
    if row_w or col_w:
        project_simbav2_weights(row_w, col_w)
    for cw in conv_w:
        flat = cw.view(cw.shape[0], -1)
        flat.div_(torch.linalg.vector_norm(flat, dim=-1, keepdim=True).clamp_min(1e-8))


def train_amhc(
    task_id: str,
    seed: int = 0,
    cfg: AMHCConfig = AMHCConfig(),
    max_steps_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_result: bool = True,
    save_ckpt_dir: Optional[Path] = None,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    if task_id not in TASK_SPECS:
        raise ValueError(f"Unknown task_id='{task_id}'. Valid: {ALL_TASKS}")
    if cfg.arm not in VALID_ARMS:
        raise ValueError(f"Unknown arm='{cfg.arm}'. Valid: {VALID_ARMS}")

    use_learned_horizon = cfg.arm in ("arm1_learned_horizon_cv", "arm2_shift_equivariant_adv", "arm3_amhc_full")
    use_shift_equiv = cfg.arm in ("arm2_shift_equivariant_adv", "arm3_amhc_full")
    use_dpsr_epistemic = cfg.arm == "arm3_amhc_full"

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    set_global_seed(seed)

    spec = TASK_SPECS[task_id]
    budget_steps = int(max_steps_override) if max_steps_override is not None else int(spec.budget_steps)
    eval_interval = int(eval_interval_override) if eval_interval_override is not None else int(spec.eval_interval)
    eff_warmup = min(int(cfg.warmup_steps), max(320, budget_steps // 3))
    N_envs = int(cfg.num_envs)
    W = int(cfg.history_len)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph = bool(cfg.use_cuda_graph and device.type == "cuda")
    use_fe = device.type == "cuda"

    envs = [make_env(task_id, seed=seed * 10_000 + 1 + i * 997) for i in range(N_envs)]
    obs_dim = int(envs[0].observation_space.shape[0])
    act_dim = int(envs[0].action_space.shape[0])
    pd_dim = 2 * obs_dim + 2 * act_dim
    sysid_dim = int(cfg.sysid_dim) if use_dpsr_epistemic else 32
    x_dim = pd_dim + sysid_dim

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

    eff_bins = int(cfg.num_bins) if use_shift_equiv else 101
    eff_vmin = float(cfg.vmin_symlog) if use_shift_equiv else -10.0
    eff_vmax = float(cfg.vmax_symlog) if use_shift_equiv else 10.0
    eff_ascale = float(cfg.atom_scale) if use_shift_equiv else 1.0

    rew_dist = ExactSymExpCategorical(eff_bins, eff_vmin, eff_vmax, smooth_eps=0.0, atom_scale=eff_ascale).to(device)
    val_dist = ExactSymExpCategorical(
        eff_bins, eff_vmin, eff_vmax, smooth_eps=cfg.target_smooth_eps, atom_scale=eff_ascale
    ).to(device)
    adv_dist = ExactSymExpCategorical(cfg.adv_bins, -cfg.adv_symlog_max, cfg.adv_symlog_max, smooth_eps=0.02, atom_scale=1.0).to(device)

    sysid_enc = CausalSysIDEncoder(
        obs_dim=obs_dim,
        act_dim=act_dim,
        pd_dim=pd_dim,
        hidden_dim=cfg.sysid_hidden if use_dpsr_epistemic else 128,
        out_dim=sysid_dim,
        simbav2_mode=use_dpsr_epistemic,
    ).to(device)
    sysid_targ = copy.deepcopy(sysid_enc).to(device).requires_grad_(False)

    phys_model = ActionGroundedPhysicsModel(
        x_dim=x_dim,
        obs_dim=obs_dim,
        act_dim=act_dim,
        latent_dim=cfg.phys_latent_dim,
        hidden_dim=cfg.phys_hidden_dim,
        ensemble_size=cfg.phys_ensemble,
        num_blocks=cfg.num_blocks,
        num_bins=eff_bins,
        zero_jepa_dpsr=use_dpsr_epistemic,
    ).to(device)
    phys_enc_targ_trunk = copy.deepcopy(phys_model.enc_trunk).to(device).requires_grad_(False)
    phys_enc_targ_proj = copy.deepcopy(phys_model.enc_proj).to(device).requires_grad_(False)

    critic = AdaptiveMultiHorizonCritic(
        x_dim=x_dim,
        act_dim=act_dim,
        hidden_dim=cfg.control_hidden_dim,
        adv_hidden_dim=cfg.adv_hidden_dim,
        num_blocks=cfg.num_blocks,
        num_bins=eff_bins,
        adv_bins=cfg.adv_bins,
        multi_horizon_heads=use_learned_horizon,
        shift_equivariant=use_shift_equiv,
        vernier_weight=cfg.vernier_weight,
    ).to(device)
    critic_targ = copy.deepcopy(critic).to(device).requires_grad_(False)

    actor = LocallyLinearSimBaActor(
        x_dim=x_dim,
        pd_dim=pd_dim,
        act_dim=act_dim,
        hidden_dim=cfg.control_hidden_dim,
        num_blocks=cfg.num_blocks,
        log_std_min=cfg.log_std_min,
        log_std_max=cfg.log_std_max,
    ).to(device)
    actor_ema = copy.deepcopy(actor).to(device).requires_grad_(False)
    memory = LiveEpisodicSurpriseMemory(cfg.phys_latent_dim, act_dim, cap=cfg.mem_capacity, k_mem=cfg.k_mem).to(device)

    log_alpha = nn.Parameter(torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=device))

    sysid_params = list(sysid_enc.parameters())
    phys_params = list(phys_model.parameters())
    all_phys_sysid_params = sysid_params + phys_params
    crit_params = list(critic.parameters())
    actor_params = list(actor.parameters())
    frozen_for_actor = phys_params + crit_params

    unit_online = collect_unit_weights_for_projection(nn.ModuleList([sysid_enc, phys_model]))
    unit_targ = collect_unit_weights_for_projection(nn.ModuleList([sysid_targ, phys_enc_targ_proj]))
    if use_dpsr_epistemic:
        project_unit_weights(*unit_online)
        project_unit_weights(*unit_targ)

    crit_opt = torch.optim.AdamW(crit_params, lr=cfg.lr, weight_decay=1e-4, capturable=use_graph, foreach=use_fe)
    phys_opt = torch.optim.AdamW(
        [
            {"params": sysid_params, "lr": cfg.lr * cfg.sysid_lr_scale, "weight_decay": 0.0 if use_dpsr_epistemic else 1e-4},
            {"params": phys_params, "lr": cfg.lr, "weight_decay": 1e-4},
        ],
        capturable=use_graph,
        foreach=use_fe,
    )
    actor_opt = torch.optim.AdamW(actor_params, lr=cfg.lr, weight_decay=1e-5, capturable=use_graph, foreach=use_fe)
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.lr, capturable=use_graph, foreach=use_fe)

    sysid_p_t, sysid_tp_t = tuple(sysid_enc.parameters()), tuple(sysid_targ.parameters())
    p_enc_p_t = tuple(list(phys_model.enc_trunk.parameters()) + list(phys_model.enc_proj.parameters()))
    p_enc_tp_t = tuple(list(phys_enc_targ_trunk.parameters()) + list(phys_enc_targ_proj.parameters()))
    crit_p_t, crit_tp_t = tuple(critic.parameters()), tuple(critic_targ.parameters())
    actor_p_t, actor_ema_p_t = tuple(actor.parameters()), tuple(actor_ema.parameters())

    buffer = AMHCTrajectoryBuffer(
        num_envs=N_envs,
        cap_per_env=(budget_steps // N_envs) + 1024,
        obs_dim=obs_dim,
        act_dim=act_dim,
        gamma=cfg.gamma,
        max_horizon=50,
        recent_window_per_env=cfg.recent_window_per_env,
        device=device,
    )

    M = cfg.phys_ensemble
    B = cfg.batch_size
    K_phys = cfg.phys_horizon
    idx05 = max(0, int(0.05 * (B - 1)))
    idx90 = min(B - 1, int(0.90 * (B - 1)))
    idx95 = min(B - 1, int(0.95 * (B - 1)))

    ret_scale_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    s_a_ema = torch.tensor(0.25, dtype=torch.float32, device=device)
    s_a_raw_ema = torch.tensor(0.25, dtype=torch.float32, device=device)
    al50_ema = torch.tensor(0.5, dtype=torch.float32, device=device)
    dev_step_ema = torch.tensor(0.15, dtype=torch.float32, device=device)
    unc_ema = torch.tensor(0.05, dtype=torch.float32, device=device)
    ret_ema_decay = torch.tensor(0.0, dtype=torch.float32, device=device)
    neg_beta_unc_gpu = torch.full((), -cfg.beta_unc, dtype=torch.float32, device=device)
    diag_buf = torch.zeros((16,), dtype=torch.float32, device=device)

    def build_x_targ_windows(b_obs: torch.Tensor, b_act_prev7: torch.Tensor) -> torch.Tensor:
        no = norm_obs_torch(b_obs[:, -1])
        nd_7 = norm_delta_torch(b_obs[:, 1:] - b_obs[:, :-1])
        z_sys = sysid_targ.forward_single(nd_7, b_act_prev7)
        return torch.cat([no, nd_7[:, -1], b_act_prev7[:, -1], b_act_prev7[:, -2], z_sys], dim=-1)

    def encode_phys_target(x_targ: torch.Tensor) -> torch.Tensor:
        if use_dpsr_epistemic:
            t_out = phys_enc_targ_trunk(x_targ)
            t_sph = sphere_norm_fixed(t_out, math.sqrt(float(t_out.shape[-1])))
            return sphere_norm_fixed(phys_enc_targ_proj(t_sph), phys_model.sphere_radius)
        return sphere_norm_fixed(phys_enc_targ_proj(phys_enc_targ_trunk(x_targ)), phys_model.sphere_radius)

    def eval_3step_physics_rollout(
        h_init_ens: torch.Tensor, a0_in: torch.Tensor, a_ref0: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        a0_ens = a0_in.unsqueeze(0).expand(M, -1, -1)
        ar0_ens = a_ref0.unsqueeze(0).expand(M, -1, -1)
        h_1, r0_log, c0_log, _ = phys_model.step(h_init_ens, a0_ens, a_ref=ar0_ens)
        r_0 = rew_dist.decode(r0_log)
        c_0 = torch.sigmoid(c0_log)
        v_1 = phys_model.conservative_latent_value(h_1, val_dist)
        g_1 = r_0 + cfg.gamma * c_0 * v_1

        h_1_in = scale_grad(h_1, 0.85)
        a1_ens = phys_model.predict_mirror_action(h_1_in)
        h_2, r1_log, c1_log, _ = phys_model.step(h_1_in, a1_ens, a_ref=a1_ens.detach())
        r_1_hat = rew_dist.decode(r1_log)
        c_1_hat = torch.sigmoid(c1_log)
        v_2 = phys_model.conservative_latent_value(h_2, val_dist)
        disc_1 = cfg.gamma * c_0
        disc_2 = disc_1 * (cfg.gamma * c_1_hat)
        g_2 = r_0 + disc_1 * r_1_hat + disc_2 * v_2

        h_2_in = scale_grad(h_2, 0.85)
        a2_ens = phys_model.predict_mirror_action(h_2_in)
        h_3, r2_log, c2_log, _ = phys_model.step(h_2_in, a2_ens, a_ref=a2_ens.detach())
        r_2_hat = rew_dist.decode(r2_log)
        c_2_hat = torch.sigmoid(c2_log)
        v_3 = phys_model.conservative_latent_value(h_3, val_dist)
        disc_3 = disc_2 * (cfg.gamma * c_2_hat)
        g_3 = r_0 + disc_1 * r_1_hat + disc_2 * r_2_hat + disc_3 * v_3

        j_phys = (0.35 * g_1 + 0.35 * g_2 + 0.30 * g_3).mean(dim=0)
        disagree = (
            h_1.var(dim=0, unbiased=False).mean(dim=-1)
            + h_2.var(dim=0, unbiased=False).mean(dim=-1)
            + h_3.var(dim=0, unbiased=False).mean(dim=-1)
        ) / 3.0
        return j_phys, disagree

    def run_learner_cycle() -> None:
        for iter_i in range(cfg.iters_per_update):
            batch = buffer.sample_batch(B, W, K_phys, recent_frac=cfg.recent_batch_frac)
            seq_obs, seq_act = batch["seq_obs"], batch["seq_act"]
            valid_phys, fut_rew, fut_term = batch["valid_phys"], batch["fut_rew"], batch["fut_term"]
            h5, h20, h50 = batch["h5"], batch["h20"], batch["h50"]

            norm_seq_o = norm_obs_torch(seq_obs)
            norm_seq_d = norm_delta_torch(seq_obs[:, 1:] - seq_obs[:, :-1])
            o_0, d_0 = norm_seq_o[:, W - 1], norm_seq_d[:, W - 2]
            a_prev1_0, a_prev2_0, a_0 = seq_act[:, W - 2], seq_act[:, W - 3], seq_act[:, W - 1]

            z_sys_seq = sysid_enc.forward_sequence(norm_seq_d, seq_act)
            z_sys_0 = z_sys_seq[:, 0]
            x_0_ctrl = torch.cat([o_0, d_0, a_prev1_0, a_prev2_0, z_sys_0.detach()], dim=-1)
            x_0_phys = torch.cat([o_0, d_0, a_prev1_0, a_prev2_0, z_sys_0], dim=-1)
            h_0 = phys_model.encode(x_0_phys)

            with torch.no_grad():
                al50_ema.mul_(ret_ema_decay).add_((1.0 - ret_ema_decay) * h50["alive"].mean())
                s_eff_cur = torch.clamp(ret_scale_ema, min=0.05)
                s_a_cur = torch.clamp(s_a_ema, min=0.05)

                z_sys_targ_seq = sysid_targ.forward_sequence(norm_seq_d, seq_act)
                x_boot_1 = torch.cat([norm_seq_o[:, W], norm_seq_d[:, W - 1], a_0, a_prev1_0, z_sys_targ_seq[:, 1]], dim=-1)
                bobs_rest = torch.cat([h5["bobs"], h20["bobs"], h50["bobs"]], dim=0)
                bact_rest = torch.cat([h5["bact"], h20["bact"], h50["bact"]], dim=0)
                x_boot_all = torch.cat([x_boot_1, build_x_targ_windows(bobs_rest, bact_rest)], dim=0)

                a_boot_stoch, a_boot_det, lp_boot_all, _ = actor_ema.sample_with_centerline(x_boot_all)
                sp_boot = critic_targ.evaluate_for_control(
                    x_boot_all, a_boot_stoch, a_boot_det, val_dist, adv_dist, s_a_cur, s_eff_cur
                )
                # Dimension-consistent mild Soft-Bellman empowerment in Arms 2-3 (unlocks 21-DoF floor-to-walk!)
                ent_bonus = (
                    -math.sqrt(float(act_dim)) * 0.20 * log_alpha.exp().detach() * lp_boot_all
                    if use_shift_equiv
                    else torch.zeros_like(lp_boot_all)
                )
                v_boot_all = sp_boot["q_min"] + ent_bonus
                v_1, v_5, v_20, v_50 = torch.chunk(v_boot_all, 4, dim=0)

                y_1_raw = batch["r_1"] + batch["disc_1"] * v_1
                y_5_raw = h5["r"] + h5["disc"] * v_5
                y_20_raw = h20["r"] + h20["disc"] * v_20
                y_50_raw = h50["r"] + h50["disc"] * v_50

                age_norm = batch["age_env_steps"] / cfg.recency_tau_steps
                pi_det_0 = actor.act_deterministic(x_0_ctrl)
                pi_ema_0 = actor_ema.act_deterministic(x_0_ctrl)

                if not use_learned_horizon:
                    c_ret_5 = torch.exp(-cfg.retrace_kappa * h5["dev"] - age_norm)
                    c_ret_50 = torch.exp(-cfg.retrace_kappa * h50["dev"] - age_norm)
                    g_5 = torch.where(
                        y_5_raw >= y_1_raw,
                        torch.clamp(c_ret_5, min=cfg.optimistic_gate_floor),
                        torch.maximum(c_ret_5, cfg.alive_anchor_floor * h5["alive"]),
                    )
                    g_50 = torch.where(
                        y_50_raw >= y_1_raw,
                        torch.clamp(c_ret_50, min=cfg.optimistic_gate_floor),
                        torch.maximum(c_ret_50, cfg.alive_anchor_floor * h50["alive"]),
                    )
                    tw_1 = torch.full_like(age_norm, 0.25)
                    tw_5 = 0.25 * g_5
                    tw_50 = 0.50 * g_50
                    tw_sum = tw_1 + tw_5 + tw_50 + 1e-8
                    p_tgt_single = (
                        (tw_1 / tw_sum).unsqueeze(-1) * val_dist.encode(y_1_raw)
                        + (tw_5 / tw_sum).unsqueeze(-1) * val_dist.encode(y_5_raw)
                        + (tw_50 / tw_sum).unsqueeze(-1) * val_dist.encode(y_50_raw)
                    )
                    p_lat_tgt = p_tgt_single
                    w_log_vec = torch.stack(
                        [(tw_1 / tw_sum).mean(), (tw_5 / tw_sum).mean(), torch.zeros((), device=device), (tw_50 / tw_sum).mean()]
                    )
                else:
                    # Exact Zero-Mean Stochastic Terminal-Crash Control Variate (1 eval per horizon, 0 Jensen inflation!):
                    lo_obs_all = torch.cat([h5["lo_obs"], h20["lo_obs"], h50["lo_obs"]], dim=0)
                    lo_pa_all = torch.cat([h5["lo_pa"], h20["lo_pa"], h50["lo_pa"]], dim=0)
                    lo_ca_all = torch.cat([h5["lo_ca"], h20["lo_ca"], h50["lo_ca"]], dim=0)
                    x_lo_all = build_x_targ_windows(lo_obs_all, lo_pa_all)
                    a_lo_stoch, a_lo_det, _, _ = actor_ema.sample_with_centerline(x_lo_all)

                    sp_lo_beh = critic_targ.evaluate_for_control(
                        x_lo_all, lo_ca_all, a_lo_det, val_dist, adv_dist, s_a_cur, s_eff_cur
                    )
                    sp_lo_pi = critic_targ.evaluate_for_control(
                        x_lo_all, a_lo_stoch, a_lo_det, val_dist, adv_dist, s_a_cur, s_eff_cur
                    )
                    c_trust = 1.0 / (1.0 + sp_lo_beh["ens_std"] / torch.clamp(s_eff_cur, min=0.25))
                    # Only cancel negative exploratory crash drops (<= 0), strictly bounded by [-4 * s_eff, 0]!
                    neg_drop = F.relu(sp_lo_pi["q_min"] - sp_lo_beh["q_min"])
                    crash_delta = (-c_trust * torch.minimum(neg_drop, 4.0 * s_eff_cur)).view(3, B)

                    y_5_cv = y_5_raw - h5["crash_w"] * crash_delta[0]
                    y_20_cv = y_20_raw - h20["crash_w"] * crash_delta[1]
                    y_50_cv = y_50_raw - h50["crash_w"] * crash_delta[2]
                    y_all_cv = torch.stack([y_1_raw, y_5_cv, y_20_cv, y_50_cv], dim=1)  # [B, 4]
                    p_tgt_spec = val_dist.encode(y_all_cv)

                    # Subtract normal on-policy exploration noise `dev_step_ema` so on-policy stochastic rollouts
                    # are NOT misclassified as off-policy policy-shift drift!
                    recent_step_dev = (h5["dev"] / 4.0).mean()
                    dev_step_ema.mul_(ret_ema_decay).add_((1.0 - ret_ema_decay) * recent_step_dev)
                    base_step_d = 1.15 * dev_step_ema
                    ex_d5 = 2.0 * F.relu(h5["dev"] / 4.0 - base_step_d)
                    ex_d20 = math.sqrt(19.0) * F.relu(h20["dev"] / 19.0 - base_step_d)
                    ex_d50 = 7.0 * F.relu(h50["dev"] / 49.0 - base_step_d)

                    dev_vec = torch.stack([torch.zeros_like(age_norm), ex_d5, ex_d20, ex_d50], dim=1)
                    alive_vec = torch.stack([batch["alive_1"], h5["alive"], h20["alive"], h50["alive"]], dim=1)
                    onpol_trust = torch.exp(-1.0 * ex_d50 - 0.5 * age_norm).unsqueeze(-1)
                    td_gap_sq_vec = (((y_50_cv.unsqueeze(-1) - y_all_cv) / s_eff_cur).pow(2) * onpol_trust)
                    td_gap_sq_vec = torch.clamp(
                        torch.cat([td_gap_sq_vec[:, :3], torch.zeros_like(td_gap_sq_vec[:, 3:4])], dim=-1),
                        max=36.0,
                    )
                    # Near-on-policy ground-truth anchor weight for learning `(kappa_omega, beta_omega, meta_res)`!
                    near_onpol_w = torch.exp(-1.2 * ex_d20 - 0.8 * age_norm)

                o_fut = norm_seq_o[:, W : W + K_phys]
                d_fut = norm_seq_d[:, W - 1 : W - 1 + K_phys]
                ap1_fut = seq_act[:, W - 1 : W - 1 + K_phys]
                ap2_fut = seq_act[:, W - 2 : W - 2 + K_phys]
                x_fut_targ = torch.cat([o_fut, d_fut, ap1_fut, ap2_fut, z_sys_targ_seq[:, 1:]], dim=-1)
                h_fut_targ = encode_phys_target(x_fut_targ)

            # 1. Critic Update
            l1, l2 = critic.forward_q_spectrum_logits(x_0_ctrl, a_0)
            if not use_learned_horizon:
                crit_loss = val_dist.ce_from_probs(l1[:, 0], p_tgt_single) + val_dist.ce_from_probs(l2[:, 0], p_tgt_single)
                with torch.no_grad():
                    q_pred_mean = 0.5 * (val_dist.decode(l1[:, 0].detach()) + val_dist.decode(l2[:, 0].detach()))
                    b1_sq_mean = torch.zeros((), device=device)
            else:
                ce_spec = val_dist.ce_from_probs(l1, p_tgt_spec) + val_dist.ce_from_probs(l2, p_tgt_spec)
                q1_d, var1_d = val_dist.decode_mean_and_norm_var(l1.detach(), s_eff_cur)
                q2_d, var2_d = val_dist.decode_mean_and_norm_var(l2.detach(), s_eff_cur)
                w_traj, eb_lp, b1_sq_v = critic.compute_horizon_weights(
                    x_0_ctrl,
                    q1_d,
                    q2_d,
                    0.5 * (var1_d + var2_d),
                    s_eff_cur,
                    dev_vec=dev_vec,
                    age_norm=age_norm,
                    alive_vec=alive_vec,
                    td_gap_sq_vec=td_gap_sq_vec,
                )
                # Also train `horizon_learner` so `w_traj`-mixed target predictions accurately match realized
                # near-on-policy multi-step returns (preventing 1-step self-confirming collapse)!
                p_anchor = 0.5 * p_tgt_spec[:, 2] + 0.5 * p_tgt_spec[:, 3]
                nll_each = -0.5 * (
                    torch.sum(p_anchor.unsqueeze(1) * F.log_softmax(l1.detach(), dim=-1), dim=-1)
                    + torch.sum(p_anchor.unsqueeze(1) * F.log_softmax(l2.detach(), dim=-1), dim=-1)
                )
                eb_p = F.softmax(eb_lp, dim=-1)
                kl_eb = torch.sum(w_traj * (torch.log(w_traj + 1e-8) - torch.log(eb_p + 1e-8)), dim=-1)
                gate_loss = (
                    (near_onpol_w * torch.sum(w_traj * nll_each, dim=-1)).sum() / (near_onpol_w.sum() + 1e-6)
                    + 0.30 * kl_eb.mean()
                )
                crit_loss = ce_spec + 0.25 * gate_loss

                if use_shift_equiv:
                    v0_logits = critic.forward_v_logits(x_0_ctrl)
                    al1, al2 = critic.forward_adv_logits(x_0_ctrl, a_0)
                    with torch.no_grad():
                        rl1_pi, rl2_pi = critic.forward_q_spectrum_logits(x_0_ctrl, pi_ema_0)
                        q_pi_1 = torch.minimum(val_dist.decode(rl1_pi[:, 0].detach()), val_dist.decode(rl2_pi[:, 0].detach()))
                        p_v0 = val_dist.encode(q_pi_1)
                        v0_det = val_dist.decode(v0_logits.detach())
                        adv_1_raw = y_1_raw - v0_det
                        s_sorted, _ = torch.sort(adv_1_raw.abs())
                        raw_sa = torch.clamp(torch.maximum(s_sorted[idx90], 0.5 * adv_1_raw.std()), min=1e-4)
                        s_a_raw_ema.mul_(ret_ema_decay).add_((1.0 - ret_ema_decay) * raw_sa)
                        batch_sa = torch.clamp(raw_sa, min=0.05)
                        s_a_ema.mul_(ret_ema_decay).add_((1.0 - ret_ema_decay) * batch_sa)
                        s_a_cur = torch.clamp(s_a_ema, min=0.05)

                        arl1, arl2 = critic.forward_adv_logits(x_0_ctrl, pi_ema_0)
                        aref_v = 0.5 * (adv_dist.decode(arl1.detach()) + adv_dist.decode(arl2.detach()))
                        p_adv_1 = adv_dist.encode(adv_1_raw / s_a_cur + aref_v)
                    crit_loss = (
                        crit_loss
                        + val_dist.ce_from_probs(v0_logits, p_v0)
                        + adv_dist.ce_from_probs(al1, p_adv_1)
                        + adv_dist.ce_from_probs(al2, p_adv_1)
                    )

                with torch.no_grad():
                    w_d = w_traj.detach()
                    q_pred_mean = torch.sum(w_d * 0.5 * (q1_d + q2_d), dim=-1)
                    p_lat_tgt = torch.sum(w_d.unsqueeze(-1) * p_tgt_spec, dim=1)
                    w_log_vec = w_d.mean(dim=0)
                    b1_sq_mean = b1_sq_v.mean()

            crit_opt.zero_grad(set_to_none=False)
            crit_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    c_gn_t = _grad_norm_tensor(crit_params)
            nn.utils.clip_grad_norm_(crit_params, cfg.max_grad_norm, foreach=use_fe)
            crit_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(crit_tp_t, crit_p_t, cfg.tau)

            # 2. Physics / Stationary Zero-JEPA D-PSR Update
            lat_loss = torch.zeros((), dtype=torch.float32, device=device)
            rew_loss = torch.zeros((), dtype=torch.float32, device=device)
            cont_loss = torch.zeros((), dtype=torch.float32, device=device)
            kin_or_innov_loss = F.smooth_l1_loss(phys_model.kin_decoder(h_0), torch.cat([o_0, d_0], dim=-1))

            h_curr = h_0.unsqueeze(0).expand(M, -1, -1)
            alive_mask = torch.ones((B,), dtype=torch.float32, device=device)
            step_norm = 0.0

            for k in range(K_phys):
                sw = 0.9 ** k
                step_norm += sw
                mask_k = valid_phys[:, k] * alive_mask
                msum = mask_k.sum() + 1e-6
                ak_ens = seq_act[:, (W - 1) + k].unsqueeze(0).expand(M, -1, -1)
                ar_k = pi_det_0.unsqueeze(0).expand(M, -1, -1) if k == 0 else None
                h_next, r_logits, c_logits, innov_pred = phys_model.step(h_curr, ak_ens, a_ref=ar_k)

                r_tgt_p = rew_dist.encode(fut_rew[:, k]).unsqueeze(0)
                ce_r = -torch.sum(r_tgt_p * F.log_softmax(r_logits, dim=-1), dim=-1)
                rew_loss = rew_loss + sw * (ce_r * mask_k.unsqueeze(0)).sum() / (M * msum)

                c_tgt = (1.0 - fut_term[:, k]).unsqueeze(0).expand(M, -1)
                bce_c = F.binary_cross_entropy_with_logits(c_logits, c_tgt, reduction="none")
                cont_loss = cont_loss + sw * (bce_c * mask_k.unsqueeze(0)).sum() / (M * msum)

                nt_mask = mask_k * (1.0 - fut_term[:, k])
                nt_sum = nt_mask.sum() + 1e-6
                sq_lat = (h_next - h_fut_targ[:, k].unsqueeze(0)).pow(2).mean(dim=-1) / (phys_model.sphere_radius ** 2)
                lat_loss = lat_loss + sw * (sq_lat * nt_mask.unsqueeze(0)).sum() / (M * nt_sum)

                kin_k_tgt = torch.cat([o_fut[:, k], d_fut[:, k]], dim=-1).unsqueeze(0).expand(M, -1, -1)
                k_err = F.smooth_l1_loss(phys_model.kin_decoder(h_next), kin_k_tgt, reduction="none").mean(dim=-1)
                kin_or_innov_loss = kin_or_innov_loss + sw * (k_err * nt_mask.unsqueeze(0)).sum() / (M * nt_sum)

                h_curr = h_next
                alive_mask = alive_mask * (1.0 - fut_term[:, k])

            lat_loss = lat_loss / step_norm
            rew_loss = rew_loss / step_norm
            cont_loss = cont_loss / step_norm
            kin_or_innov_loss = kin_or_innov_loss / (1.0 + step_norm)

            inv_total = torch.zeros((), dtype=torch.float32, device=device)
            if use_dpsr_epistemic:
                m1 = valid_phys[:, 0] * (1.0 - fut_term[:, 0])
                m2 = m1 * valid_phys[:, 1] * (1.0 - fut_term[:, 1])
                m3 = m2 * valid_phys[:, 2] * (1.0 - fut_term[:, 2])
                loss_inv = (
                    phys_model.act_dist.loss_masked(phys_model.inverse_logits(h_0, h_fut_targ[:, 0], 0), a_0, m1)
                    + 0.7 * phys_model.act_dist.loss_masked(phys_model.inverse_logits(h_0, h_fut_targ[:, 1], 1), a_0, m2)
                    + 0.5 * phys_model.act_dist.loss_masked(phys_model.inverse_logits(h_0, h_fut_targ[:, 2], 2), a_0, m3)
                ) / 2.2
                inv_total = 0.25 * loss_inv

            vl1_lat, vl2_lat = phys_model.predict_value_logits(h_0.detach())
            v_lat_loss = val_dist.ce_from_probs(vl1_lat, p_lat_tgt) + val_dist.ce_from_probs(vl2_lat, p_lat_tgt)
            pi_mirror_loss = F.mse_loss(phys_model.predict_mirror_action(h_0.detach()), pi_det_0)

            phys_total_loss = (
                1.8 * kin_or_innov_loss
                + 1.5 * lat_loss
                + 1.0 * rew_loss
                + 0.5 * cont_loss
                + inv_total
                + 0.5 * v_lat_loss
                + 0.5 * pi_mirror_loss
            )
            phys_opt.zero_grad(set_to_none=False)
            phys_total_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    p_gn_t = _grad_norm_tensor(all_phys_sysid_params)
            nn.utils.clip_grad_norm_(all_phys_sysid_params, cfg.max_grad_norm, foreach=use_fe)
            phys_opt.step()
            with torch.no_grad():
                if use_dpsr_epistemic:
                    project_unit_weights(*unit_online)
                torch._foreach_lerp_(sysid_tp_t, sysid_p_t, cfg.tau)
                torch._foreach_lerp_(p_enc_tp_t, p_enc_p_t, cfg.tau)
                if use_dpsr_epistemic:
                    project_unit_weights(*unit_targ)

            # 3. Coupled Stochastic + Deterministic-Centerline Physics-Coupled Vector Actor Update
            for p in frozen_for_actor:
                p.requires_grad_(False)

            x_actor = x_0_ctrl.detach()
            h_start = h_0.detach().unsqueeze(0).expand(M, -1, -1)
            pi_stoch, pi_det, mean_lp, lstd = actor.sample_with_centerline(x_actor)
            a_ref_det = pi_det.detach()

            x_2b = torch.cat([x_actor, x_actor], dim=0)
            a_2b = torch.cat([pi_stoch, pi_det], dim=0)
            aref_2b = torch.cat([a_ref_det, a_ref_det], dim=0)

            with torch.no_grad():
                w_act = critic.evaluate_for_control(
                    x_actor, a_ref_det, a_ref_det, val_dist, adv_dist, s_a_cur, s_eff_cur
                )["w_h"].detach()
            sp_act = critic.evaluate_for_control(
                x_2b, a_2b, aref_2b, val_dist, adv_dist, s_a_cur, s_eff_cur, fixed_w_h=torch.cat([w_act, w_act], dim=0)
            )
            j_dir_2b = sp_act["q_actor"]

            h_2b = torch.cat([h_start, h_start], dim=1)
            j_phys_2b, disagree_2b = eval_3step_physics_rollout(h_2b, a_2b, aref_2b)

            eta = float(cfg.phys_grad_blend)
            j_blend_2b = (1.0 - eta) * j_dir_2b + eta * j_phys_2b
            j_stoch, j_det_c = torch.chunk(j_blend_2b, 2, dim=0)
            dis_stoch, dis_det_c = torch.chunk(disagree_2b, 2, dim=0)

            w_det = float(cfg.det_centerline_weight)
            j_combined = (1.0 - w_det) * j_stoch + w_det * j_det_c
            disagree = (1.0 - w_det) * dis_stoch + w_det * dis_det_c

            with torch.no_grad():
                j_d = j_combined.detach()
                sorted_j, _ = torch.sort(j_d)
                batch_scale = torch.clamp(torch.maximum(sorted_j[idx95] - sorted_j[idx05], 2.0 * j_d.std()), min=0.05)
                ret_scale_ema.mul_(ret_ema_decay).add_((1.0 - ret_ema_decay) * batch_scale)
                s_eff = torch.clamp(ret_scale_ema, min=0.05)
                unc_ema.mul_(ret_ema_decay).add_((1.0 - ret_ema_decay) * torch.clamp(disagree.detach().mean(), min=1e-4))
                ret_ema_decay.fill_(0.99)

                if use_dpsr_epistemic:
                    # Dimensionless Within-State Action-to-Baseline Signal Ratio `SNR_A = s_A_raw / (|Q| + 0.20)`:
                    # Unifies 0-reward hanging equilibrium (`Cartpole-Sparse`, SNR_A ~ 0.0005) AND high-offset
                    # handle-hover local optimum (`MW-Drawer`, s_A=0.55 / Q=480 -> SNR_A ~ 0.0011), while staying
                    # 0.0 on active locomotion (`Humanoid` / `Walker` / `DMC-Walk`, SNR_A > 0.05)!
                    snr_a = s_a_raw_ema / (q_pred_mean.abs().mean() + 0.20)
                    flat_safe = torch.exp(-snr_a / 0.0045) * torch.clamp(al50_ema, 0.0, 1.0).pow(4)
                    lam_ep = cfg.beta_cur * flat_safe - cfg.beta_unc * (1.0 - flat_safe)
                else:
                    flat_safe = torch.zeros((), dtype=torch.float32, device=device)
                    lam_ep = neg_beta_unc_gpu

                # Natural local action-variation scaling (`max(2.0 * s_A, 1.0)` capped by `s_eff`):
                # Eliminates across-goal baseline variance dilution on MW-Drawer (`s_eff=240` vs `s_A=1.6`)
                # while matching `s_eff` identically on Humanoid (`2 * s_A >= s_eff`)!
                s_act = (
                    torch.clamp(torch.minimum(s_eff, torch.clamp(2.0 * s_a_cur, min=1.0)), min=0.05)
                    if use_shift_equiv
                    else s_eff
                )

            # `disagree` on radius-sqrt(D) sphere is ALREADY dimensionless per-coord variance in [0, 1]!
            alpha = torch.maximum(log_alpha.exp().detach(), 0.08 * flat_safe)
            actor_loss = -(j_combined / s_act + lam_ep * disagree - alpha * mean_lp).mean()

            actor_opt.zero_grad(set_to_none=False)
            actor_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    a_gn_t = _grad_norm_tensor(actor_params)
            nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=use_fe)
            actor_opt.step()

            for p in frozen_for_actor:
                p.requires_grad_(True)
            with torch.no_grad():
                torch._foreach_lerp_(actor_ema_p_t, actor_p_t, cfg.actor_ema_tau)

            alpha_loss = -(log_alpha * (mean_lp.detach() + cfg.target_entropy_per_dim)).mean()
            alpha_opt.zero_grad(set_to_none=False)
            alpha_loss.backward()
            alpha_opt.step()
            with torch.no_grad():
                log_alpha.clamp_(math.log(cfg.alpha_min), math.log(cfg.alpha_max))

        with torch.no_grad():
            diag_buf[0] = crit_loss.detach()
            diag_buf[1] = phys_total_loss.detach()
            diag_buf[2] = q_pred_mean.mean()
            diag_buf[3] = s_eff
            diag_buf[4] = s_a_ema
            diag_buf[5] = w_log_vec[0]
            diag_buf[6] = w_log_vec[1]
            diag_buf[7] = w_log_vec[2]
            diag_buf[8] = w_log_vec[3]
            diag_buf[9] = b1_sq_mean
            diag_buf[10] = lam_ep
            diag_buf[11] = log_alpha.exp().detach().squeeze(0)
            diag_buf[12] = lstd.detach().mean()
            diag_buf[13] = c_gn_t
            diag_buf[14] = p_gn_t
            diag_buf[15] = a_gn_t

    learner_graph: Optional[torch.cuda.CUDAGraph] = None

    def capture_learner_graph() -> torch.cuda.CUDAGraph:
        for p in crit_params + all_phys_sysid_params + actor_params + [log_alpha]:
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
        if not use_dpsr_epistemic:
            return
        with torch.no_grad():
            mb = buffer.sample_batch(n_samp, W, K_phys, recent_frac=1.0)
            nso = norm_obs_torch(mb["seq_obs"])
            nsd = norm_delta_torch(mb["seq_obs"][:, 1:] - mb["seq_obs"][:, :-1])
            zs = sysid_targ.forward_sequence(nsd, mb["seq_act"])[:, 0]
            xm = torch.cat([nso[:, W - 1], nsd[:, W - 2], mb["seq_act"][:, W - 2], mb["seq_act"][:, W - 3], zs], dim=-1)
            hm = encode_phys_target(xm)
            am = mb["seq_act"][:, W - 1]
            xb20 = build_x_targ_windows(mb["h20"]["bobs"], mb["h20"]["bact"])
            ab20 = actor_ema.act_deterministic(xb20)
            sp20 = critic_targ.evaluate_for_control(xb20, ab20, ab20, val_dist, adv_dist, s_a_ema, ret_scale_ema)
            y20 = mb["h20"]["r"] + mb["h20"]["disc"] * sp20["q_min"]
            am_pi = actor_ema.act_deterministic(xm)
            sp0 = critic_targ.evaluate_for_control(xm, am, am_pi, val_dist, adv_dist, s_a_ema, ret_scale_ema)
            memory.insert_batch(hm, am, y20 - sp0["q_min"])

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
        # Use TorchScript CPU eval (~1.1s, 0 GPU contention) for intermediate checkpoints, and
        # Surprise-Gated Fast & Slow System 1+2+3 at final checkpoint of Arm 3!
        if use_dpsr_epistemic and step_num == budget_steps and memory.size >= 48:
            ev_act: EvalActor = AMHCSurpriseGatedEvalActor(
                sysid_enc=sysid_targ,
                actor=actor_ema,
                critic=critic_targ,
                phys_model=phys_model,
                val_dist=val_dist,
                adv_dist=adv_dist,
                memory=memory,
                obs_rms=obs_rms,
                delta_rms=delta_rms,
                obs_dim=obs_dim,
                act_dim=act_dim,
                history_len=W,
                obs_clip=cfg.obs_clip,
                delta_clip=cfg.delta_clip,
                device=device,
                s_eff_val=float(ret_scale_ema.item()),
                s_a_val=float(s_a_ema.item()),
                use_sys2=True,
            )
        else:
            ev_act = build_fast_cpu_eval_actor(
                sysid_enc=sysid_targ,
                eval_policy=actor_ema,
                obs_rms=obs_rms,
                delta_rms=delta_rms,
                obs_dim=obs_dim,
                act_dim=act_dim,
                history_len=W,
                obs_clip=cfg.obs_clip,
                delta_clip=cfg.delta_clip,
            )
        ev = evaluate_policy(task_id, ev_act, num_episodes=cfg.eval_episodes)
        ev["step"] = int(step_num)
        ev["wall_time_sec"] = round(time.perf_counter() - t0, 3)
        ev["w_horizons"] = [round(float(diag_buf[5 + j].item()), 4) for j in range(4)]
        ev["b1_sq"] = round(float(diag_buf[9].item()), 4)
        ev["lam_ep"] = round(float(diag_buf[10].item()), 4)
        if verbose:
            succ_s = f" succ={ev['success_rate']*100:5.1f}%" if "success_rate" in ev else ""
            w_s = f"w=[{diag_buf[5]:.2f},{diag_buf[6]:.2f},{diag_buf[7]:.2f},{diag_buf[8]:.2f}]"
            print(
                f"[{cfg.algo_name} | {task_id:22s} | s{seed}] step={step_num:7d} "
                f"IQM={ev['iqm_return']:8.1f} Mean={ev['mean_return']:8.1f}{succ_s} "
                f"Q={float(diag_buf[2]):6.1f} {w_s} b1={float(diag_buf[9]):5.2f} "
                f"ep={float(diag_buf[10]):+5.2f} t={ev['wall_time_sec']:5.1f}s",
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
                    no_t = norm_obs_torch(torch.as_tensor(hist_obs_env[:, -1], dtype=torch.float32, device=device))
                    nd_t = norm_delta_torch(
                        torch.as_tensor(hist_obs_env[:, 1:] - hist_obs_env[:, :-1], dtype=torch.float32, device=device)
                    )
                    ha_t = torch.as_tensor(hist_act_env, dtype=torch.float32, device=device)
                    z_sys_c = sysid_enc.forward_single(nd_t, ha_t)
                    x_c = torch.cat([no_t, nd_t[:, -1], ha_t[:, -1], ha_t[:, -2], z_sys_c], dim=-1)
                    mu_c, lstd_c = actor(x_c)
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

            nobs_np = np.stack(nobs_l).astype(np.float32)
            robs_np = np.stack(robs_l).astype(np.float32)
            rew_np = np.asarray(rew_l, dtype=np.float32)
            term_np = np.asarray(term_l, dtype=np.float32)
            done_np = np.asarray(done_l, dtype=bool)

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
            if use_dpsr_epistemic and memory.size == 0:
                refresh_episodic_memory(256)
            if not use_graph:
                run_learner_cycle()
            elif learner_graph is None:
                learner_graph = capture_learner_graph()
            else:
                learner_graph.replay()
            if torch.isnan(diag_buf).any():
                nan_count += 1
            if use_dpsr_epistemic and cycle_idx % 20 == 0:
                refresh_episodic_memory(128)

        while next_eval <= budget_steps and env_steps >= next_eval:
            checkpoints.append(do_eval(next_eval))
            next_eval += eval_interval
        if env_steps >= budget_steps and checkpoints[-1]["step"] != budget_steps:
            checkpoints.append(do_eval(budget_steps))

    for env in envs:
        env.close()

    extra = {
        "arm": cfg.arm,
        "nan_count": int(nan_count),
        "steps_per_sec": round(budget_steps / max(time.perf_counter() - t0, 1e-6), 1),
        "final_ret_scale": round(float(ret_scale_ema.item()), 4),
        "final_s_a": round(float(s_a_ema.item()), 4),
        "final_w_horizons": [round(float(diag_buf[5 + j].item()), 4) for j in range(4)],
        "final_b1_sq": round(float(diag_buf[9].item()), 4),
        "final_lam_ep": round(float(diag_buf[10].item()), 4),
        "final_alpha": round(float(diag_buf[11].item()), 5),
        "final_log_std": round(float(diag_buf[12].item()), 4),
        "critic_grad_norm": round(float(diag_buf[13].item()), 4),
        "phys_grad_norm": round(float(diag_buf[14].item()), 4),
        "actor_grad_norm": round(float(diag_buf[15].item()), 4),
        "mem_size": int(memory.size),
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
                "sysid_targ": sysid_targ.state_dict(),
                "actor_ema": actor_ema.state_dict(),
                "critic_targ": critic_targ.state_dict(),
                "phys_model": phys_model.state_dict(),
                "obs_rms_mean": obs_rms.mean,
                "obs_rms_var": obs_rms.var,
                "delta_rms_sq": delta_rms.sq_mean,
                "s_eff": float(ret_scale_ema.item()),
                "s_a": float(s_a_ema.item()),
                "extra_metrics": extra,
            },
            save_ckpt_dir / f"{task_id}_seed{seed}.pt",
        )
    return {"checkpoints": checkpoints, "extra_metrics": extra}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=str, default="humanoid", choices=ALL_TASKS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", type=str, default="arm3_amhc_full", choices=VALID_ARMS)
    ap.add_argument("--algo-name", type=str, default=None)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--eval-interval", type=int, default=None)
    ap.add_argument("--ckpt-dir", type=str, default=None)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    algo_name = args.algo_name if args.algo_name is not None else f"amhc_{args.arm}"
    cfg = AMHCConfig(algo_name=algo_name, arm=args.arm)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir is not None else None
    train_amhc(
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
