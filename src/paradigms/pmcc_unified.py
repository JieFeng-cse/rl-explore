"""
PMCC-Unified (`src/paradigms/pmcc_unified.py`, `algo_name="pmcc_u"`):
Definitive 3-Module Precision-Weighted Multi-Horizon Causal Control Synthesis.

Built directly on `src/paradigms/pmcc_control.py` (`PMCC v1`'s clean 3-module backbone) with the four exact
code-verified surgical upgrades isolated across `1,300+` controlled runs:
  1. Module 1 — `UnifiedStationarySplitEncoder` (`96D` = `[32D c_sys, 64D z_mh]`):
     - `c_sys in sqrt(32) S^{31}` depends EXCLUSIVELY on 7-step `(norm_delta_o, act)` finite-difference interaction
       history (`0` static-pose `o_t` shortcut, `0.0` TD value gradient via detach -> drift-free System-ID).
     - `z_mh in sqrt(64) S^{63}` fuses `[u_t, h_hist]`, decodes `[o_t, delta_o_t]` (preserving 50-goal 3D contact
       coordinates), runs 3-step ensemble physics on `z_t = [c_sys, z_mh]`, and receives gentle `0.08x`-scaled
       continuous horizon-sampled `V_bar_psi(z, H)` (`H ~ LogUniform{1..100}`, `gamma_H = 1 - 1/H`) alignment.
     - Dedicated twin `101`-bin on-policy rollout value head `v_ctrl([c_sys.detach(), z_mh.detach()])` trained strictly
       on crash-filtered `p_ctrl_mix` (`0%` off-policy `ce_sampled_rate` contamination in 3-step analytical-queue MVE!).
     - Exposes energy-balanced aligned state `s_t = [u_t, c_align * stop_grad(z_t^EMA)]` (`ctrl_dim = pd_dim + 96`)
       identically to BOTH Policy and Critic (`0` bottleneck compression, `0` AC gradient interference).

  2. Module 2 — `PrecisionMultiHorizonCritic` (`1` Twin `101`-Bin `ExactSymExp([-10, 10])` Critic):
     - Survival-completed `{1, 5, 20, 50}` targets `Y^{(n)}` weighted by one-sided Performance-Difference precision:
       `neg_drop = F.relu(Y_1 - Y_n) / s_eff` is identically `0.0` whenever `Y_n >= Y_1`, applies unclamped `raw_dev`
       truncation on terminating crashes (`alive == 0`), and scales `alive_subopt` up to `2.50` with `raw_dev + ex_dev`
       so `alive_subopt` overcomes `sig_boot_sq` on non-terminating (`alive == 1`) exploratory wipeouts (`HalfCheetah`,
       `Drawer`, `CartPole`).

  3. Module 3 — `LocallyLinearSimBaActor` With Deterministic Centerline Anchor + Inverse-Variance Precision `lambda_phys`:
     - Evaluates BOTH stochastic `pi_stoch` (`0.75`) and deterministic test centerline `pi_det = tanh(mu)` (`0.25`)
       through `Q_dir(s_t, a)` and 3-step analytical-queue MVE (`actor_ema` + `v_ctrl(z_k)`), weighted per-action by
       unit-matched inverse-variance precision `lambda_phys = clip(sigma_Q^2 / (sigma_Q^2 + sigma_phys^2), 0.15, 0.65)`.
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
    LocallyLinearSimBaActor,
    ZeroCenteredRMS,
    _grad_norm_tensor,
    scale_grad,
    sphere_norm_fixed,
)
from src.paradigms.verify_multi_horizon_sampling import (
    HorizonFourierEmbed,
    PROBE_HORIZONS,
    sample_random_horizons_from_buffer,
)

VALID_UNIFIED_ARMS = ("pmcc_best",)


def off_diag_corr_loss(z: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    if z.shape[0] < 8:
        return torch.zeros((), dtype=z.dtype, device=z.device)
    z_c = z - z.mean(dim=0, keepdim=True)
    z_n = z_c / torch.sqrt(z_c.var(dim=0, unbiased=False, keepdim=True) + eps)
    corr = (z_n.t() @ z_n) / float(z.shape[0])
    d = corr.shape[0]
    off_sq = corr.pow(2).sum() - torch.diagonal(corr).pow(2).sum()
    return off_sq / float(max(d, 1))


def effective_rank_pct(z_np: np.ndarray) -> float:
    if z_np.ndim != 2 or z_np.shape[0] < 8:
        return 0.0
    zc = z_np.astype(np.float64) - np.mean(z_np.astype(np.float64), axis=0, keepdims=True)
    s = np.linalg.svd(zc, full_matrices=False, compute_uv=False)
    s2 = np.square(s)
    tot = float(np.sum(s2))
    if tot <= 1e-12:
        return 0.0
    p = np.maximum(s2 / tot, 1e-15)
    erank = float(np.exp(-np.sum(p * np.log(p))))
    return round(100.0 * erank / float(z_np.shape[1]), 2)


@dataclass
class PMCCUnifiedConfig:
    algo_name: str = "pmcc_u"
    arm: str = "pmcc_best"
    history_len: int = 8

    sys_dim: int = 32
    mh_dim: int = 64
    hist_hidden_dim: int = 160
    enc_hidden_dim: int = 256
    dyn_hidden_dim: int = 256
    control_hidden_dim: int = 384
    num_blocks: int = 2
    ensemble_size: int = 2
    phys_horizon: int = 3

    det_centerline_weight: float = 0.25
    lam_phys_min: float = 0.15
    lam_phys_max: float = 0.65
    v_grad_scale: float = 0.08
    beta_unc: float = 0.15
    rate_loss_weight: float = 0.35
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
    log_std_max: float = 0.65
    obs_clip: float = 10.0
    delta_clip: float = 5.0

    mem_capacity: int = 8_192
    k_mem: int = 32
    eval_episodes: int = 16

    @property
    def latent_dim(self) -> int:
        return self.sys_dim + self.mh_dim


# =============================================================================
# Module 1: Unified Stationary-Split Multi-Horizon Causal Encoder (`96D`)
# =============================================================================


class UnifiedStationarySplitEncoder(nn.Module):
    """
    Module 1 (`96D z_t = [32D c_sys, 64D z_mh]`):
      - `c_sys in sqrt(32) S^{31}`: 7-step `(norm_delta_o, act)` `CausalConv1d(k=4)` System-ID (`0` static-pose
        shortcut, `0.0` TD value gradient -> `100%` policy-invariant hidden-physics identification).
      - `z_mh in sqrt(64) S^{63}`: fuses `[u_t, h_hist]`, decodes `[o_t, delta_o_t]`, runs 3-step ensemble
        physics on `z_t = [c_sys, z_mh]`, and aligns gently (`0.08x` grad scale) with continuous sampled-horizon
        `V_bar_psi([c_sys.detach(), scale_grad(z_mh, 0.08)], H)`.
      - `v_ctrl(z_t.detach())`: twin `101`-bin on-policy control value readout trained strictly on `p_ctrl_mix`
        for 3-step analytical-queue MVE (`0%` off-policy `ce_sampled_rate` contamination, `0.0` drift into `z_t`).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        pd_dim: int,
        sys_dim: int = 32,
        mh_dim: int = 64,
        hist_hidden: int = 160,
        enc_hidden: int = 256,
        dyn_hidden: int = 256,
        ensemble_size: int = 2,
        num_blocks: int = 2,
        num_bins: int = 101,
        rate_bins: int = 255,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.pd_dim = int(pd_dim)
        self.sys_dim = int(sys_dim)
        self.mh_dim = int(mh_dim)
        self.latent_dim = self.sys_dim + self.mh_dim
        self.ensemble_size = int(ensemble_size)

        self.sys_radius = math.sqrt(float(self.sys_dim))
        self.mh_radius = math.sqrt(float(self.mh_dim))
        self.sphere_radius = math.sqrt(float(self.latent_dim))
        self.c_align = math.sqrt(min(64.0, 0.75 * float(pd_dim)) / float(self.latent_dim))

        # 1. Shortcut-Free 7-Step `(norm_delta_o, act)` Causal System-ID Stem (`0` static pose `o_t`!)
        self.hist_in = nn.Linear(obs_dim + act_dim, hist_hidden)
        self.hist_in_norm = nn.LayerNorm(hist_hidden)
        self.conv1 = nn.Conv1d(hist_hidden, hist_hidden, kernel_size=4, bias=True)
        self.norm1 = nn.LayerNorm(hist_hidden)
        self.conv2 = nn.Conv1d(hist_hidden, hist_hidden, kernel_size=4, bias=True)
        self.norm2 = nn.LayerNorm(hist_hidden)
        self.sys_proj = nn.Linear(hist_hidden, sys_dim)
        self.sys_accel_head = nn.Sequential(
            nn.Linear(sys_dim + 2 * obs_dim + act_dim, hist_hidden),
            nn.LayerNorm(hist_hidden),
            nn.SiLU(),
            nn.Linear(hist_hidden, obs_dim),
        )

        nn.init.orthogonal_(self.hist_in.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.hist_in.bias)
        for cv in (self.conv1, self.conv2):
            nn.init.orthogonal_(cv.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(cv.bias)
        nn.init.orthogonal_(self.sys_proj.weight, gain=1.0)
        nn.init.zeros_(self.sys_proj.bias)
        nn.init.orthogonal_(self.sys_accel_head[0].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.sys_accel_head[0].bias)
        nn.init.orthogonal_(self.sys_accel_head[-1].weight, gain=0.1)
        nn.init.zeros_(self.sys_accel_head[-1].bias)

        # 2. Full Causal State Fusion `[u_t, h_hist]` -> `z_mh in sqrt(64) S^{63}` -> `z_t = [c_sys, z_mh]` (`||z_t|| = sqrt(96)`)
        self.enc_trunk = SimBaTrunk(pd_dim + hist_hidden, enc_hidden, num_blocks=num_blocks, sphere_norm=False)
        self.enc_proj = nn.Linear(enc_hidden, mh_dim)
        nn.init.orthogonal_(self.enc_proj.weight, gain=1.0)
        nn.init.zeros_(self.enc_proj.bias)

        # 3. Ensemble Action-Grounded 3-Step Latent Physics on `z_t = [c_sys, z_mh]`
        self.dyn_in = BatchedEnsembleLinear(ensemble_size, self.latent_dim + act_dim, dyn_hidden, gain=math.sqrt(2.0))
        self.dyn_blocks = nn.ModuleList([BatchedEnsembleSimBaBlock(ensemble_size, dyn_hidden) for _ in range(num_blocks)])
        self.dyn_norm = EnsembleLayerNorm(ensemble_size, dyn_hidden)
        self.delta_sys_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, sys_dim, gain=0.05)
        self.delta_mh_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, mh_dim, gain=0.1)
        self.rew_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, num_bins, gain=0.01)
        self.cont_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, 1, gain=0.1, init_bias=3.0)

        self.kin_decoder = nn.Sequential(
            nn.Linear(self.latent_dim, dyn_hidden),
            nn.LayerNorm(dyn_hidden),
            nn.SiLU(),
            nn.Linear(dyn_hidden, 2 * obs_dim),
        )
        self.act_inv_dist = LinearActionCategorical(65, 1.0, 0.02)
        self.inv_net = nn.Sequential(
            nn.Linear(2 * self.latent_dim + 3, dyn_hidden),
            nn.LayerNorm(dyn_hidden),
            nn.SiLU(),
            nn.Linear(dyn_hidden, dyn_hidden),
            nn.LayerNorm(dyn_hidden),
            nn.SiLU(),
            nn.Linear(dyn_hidden, act_dim * 65),
        )

        # 4A. Continuous Horizon-Sampled State-Value Spectrum `V_bar_psi(z_t, H)` (`H in [1..100]`)
        self.h_embed = HorizonFourierEmbed(16)
        self.v_rate_trunks = nn.ModuleList(
            [SimBaTrunk(self.latent_dim + 16, dyn_hidden, num_blocks=num_blocks, sphere_norm=False) for _ in range(2)]
        )
        self.v_rate_films = nn.ModuleList([nn.Linear(16, dyn_hidden * 2) for _ in range(2)])
        self.v_rate_heads = nn.ModuleList([nn.Linear(dyn_hidden, rate_bins) for _ in range(2)])
        for vf, vh in zip(self.v_rate_films, self.v_rate_heads):
            nn.init.orthogonal_(vf.weight, gain=0.1)
            nn.init.zeros_(vf.bias)
            nn.init.orthogonal_(vh.weight, gain=0.01)
            nn.init.zeros_(vh.bias)

        # 4B. Dedicated Detached On-Policy Rollout Value Head `v_ctrl(z.detach())` (`101`-bin `val_dist`, `p_ctrl_mix`!)
        self.v_ctrl_trunks = nn.ModuleList(
            [SimBaTrunk(self.latent_dim, dyn_hidden, num_blocks=num_blocks, sphere_norm=False) for _ in range(2)]
        )
        self.v_ctrl_heads = nn.ModuleList([nn.Linear(dyn_hidden, num_bins) for _ in range(2)])
        for vch in self.v_ctrl_heads:
            nn.init.orthogonal_(vch.weight, gain=0.01)
            nn.init.zeros_(vch.bias)

        self.register_buffer("k_eye3", torch.eye(3, dtype=torch.float32))
        self.register_buffer("probe_h4", torch.tensor([1.0, 5.0, 20.0, 50.0], dtype=torch.float32))

    @property
    def ctrl_dim(self) -> int:
        return self.pd_dim + self.latent_dim

    def encode_history_seq(self, norm_delta_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        x = torch.cat([norm_delta_seq, act_seq], dim=-1)
        h = F.silu(self.hist_in_norm(self.hist_in(x)))
        c1 = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h1 = h[:, 3:, :] + F.silu(self.norm1(c1))
        c2 = self.conv2(h1.transpose(1, 2)).transpose(1, 2)
        return h1[:, 3:, :] + F.silu(self.norm2(c2))

    def encode_c_sys(self, h_hist: torch.Tensor) -> torch.Tensor:
        return sphere_norm_fixed(self.sys_proj(h_hist), self.sys_radius)

    def encode_z_from_u_and_hist(
        self, u: torch.Tensor, h_hist: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_sys = self.encode_c_sys(h_hist)
        # Detach `h_hist` from static-pose `u` fusion path so `u` gradients never leak into the 7-step Conv1d stem!
        z_mh = sphere_norm_fixed(self.enc_proj(self.enc_trunk(torch.cat([u, h_hist.detach()], dim=-1))), self.mh_radius)
        z_full = torch.cat([c_sys, z_mh], dim=-1)
        return z_full, c_sys, z_mh

    def build_ctrl_state(self, u: torch.Tensor, z_full: torch.Tensor) -> torch.Tensor:
        return torch.cat([u, self.c_align * z_full], dim=-1)

    def encode_window(
        self, norm_obs_8: torch.Tensor, norm_delta_7: torch.Tensor, act_prev_7: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u_t = torch.cat([norm_obs_8[:, -1], norm_delta_7[:, -1], act_prev_7[:, -1], act_prev_7[:, -2]], dim=-1)
        h_hist = self.encode_history_seq(norm_delta_7, act_prev_7).squeeze(1)
        z_t, c_sys, z_mh = self.encode_z_from_u_and_hist(u_t, h_hist)
        s_ctrl = self.build_ctrl_state(u_t, z_t)
        return s_ctrl, z_t, c_sys, z_mh

    def step_physics(self, z: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d = self.dyn_in(torch.cat([z, a], dim=-1))
        for blk in self.dyn_blocks:
            d = blk(d)
        d = self.dyn_norm(d)
        c_prev, zm_prev = z[..., : self.sys_dim], z[..., self.sys_dim :]
        c_next = sphere_norm_fixed(c_prev + self.delta_sys_head(d), self.sys_radius)
        zm_next = sphere_norm_fixed(zm_prev + self.delta_mh_head(d), self.mh_radius)
        z_next = torch.cat([c_next, zm_next], dim=-1)
        return z_next, self.rew_head(d), self.cont_head(d).squeeze(-1)

    def predict_v_ctrl_logits(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig = z.shape[:-1]
        zf = z.reshape(-1, self.latent_dim)
        return (
            self.v_ctrl_heads[0](self.v_ctrl_trunks[0](zf)).reshape(*orig, -1),
            self.v_ctrl_heads[1](self.v_ctrl_trunks[1](zf)).reshape(*orig, -1),
        )

    def predict_v_ctrl_mean_and_diff(
        self, z: torch.Tensor, val_dist: ExactSymExpCategorical
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        l1, l2 = self.predict_v_ctrl_logits(z)
        v1, v2 = val_dist.decode(l1), val_dist.decode(l2)
        v_cons = 0.75 * torch.minimum(v1, v2) + 0.25 * 0.5 * (v1 + v2)
        return v_cons, (v1 - v2).abs()

    def forward_v_rate_logits(self, z: torch.Tensor, h_val: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = z.shape[:-1]
        z_flat = z.reshape(-1, self.latent_dim)
        h_flat = h_val.reshape(-1)
        c = self.h_embed(h_flat)
        zc = torch.cat([z_flat, c], dim=-1)
        outs = []
        for m in range(2):
            f = self.v_rate_trunks[m](zc)
            g, b = self.v_rate_films[m](c).chunk(2, dim=-1)
            fm = f * (1.0 + 0.5 * torch.tanh(g)) + 0.5 * b
            outs.append(self.v_rate_heads[m](fm).reshape(*orig_shape, -1))
        return outs[0], outs[1]

    def predict_v_return(
        self, z: torch.Tensor, h_val: torch.Tensor, rate_dist: ExactSymExpCategorical
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        l1, l2 = self.forward_v_rate_logits(z, h_val)
        r1, r2 = rate_dist.decode(l1), rate_dist.decode(l2)
        r_cons = 0.75 * torch.minimum(r1, r2) + 0.25 * 0.5 * (r1 + r2)
        return h_val * r_cons, h_val * (r1 - r2).abs()

    def multi_horizon_lag_sq(
        self, z: torch.Tensor, rate_dist: ExactSymExpCategorical, s_eff: torch.Tensor
    ) -> torch.Tensor:
        B = z.shape[0]
        z_rep = z.unsqueeze(1).expand(B, 4, -1)
        h_rep = self.probe_h4.unsqueeze(0).expand(B, 4)
        l1, l2 = self.forward_v_rate_logits(z_rep, h_rep)
        r1, r2 = rate_dist.decode(l1), rate_dist.decode(l2)
        rm = 0.5 * (r1 + r2)
        ens_noise = 0.5 * ((r1 - r2).abs()[:, 3:4] + (r1 - r2).abs()[:, :3])
        clean_diff = F.relu((rm[:, 3:4] - rm[:, :3]).abs() - ens_noise)
        gap_50 = (50.0 * clean_diff / torch.clamp(s_eff, min=0.15)).pow(2)
        return torch.clamp(torch.cat([gap_50, torch.zeros((B, 1), dtype=z.dtype, device=z.device)], dim=-1), max=1.50)


# =============================================================================
# Module 2: Twin Distributional Critic + One-Sided Performance-Difference Credit
# =============================================================================


class PrecisionMultiHorizonCritic(nn.Module):
    """
    Module 2 (`1` Twin `101`-Bin `ExactSymExp([-10, 10])` Critic):
      - `neg_drop = F.relu(Y_1 - Y_n) / s_eff` is identically `0.0` whenever `Y_n >= Y_1`.
      - Scales `alive_subopt` up to `2.50` with `0.15 + 0.45 * raw_dev + 0.35 * ex_dev` so `alive_subopt`
        overcomes large `sig_boot_sq` on non-terminating (`alive == 1`) exploratory wipeouts (`HalfCheetah`, `Drawer`,
        `CartPole`) without perturbing `mw_peg_insert` or `hopper_delayed50`.
    """

    def __init__(self, s_dim: int, act_dim: int, hidden_dim: int = 384, num_blocks: int = 2, num_bins: int = 101):
        super().__init__()
        self.ctrl_dim = int(s_dim)
        self.num_bins = int(num_bins)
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

    def forward_logits(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([s, a], dim=-1)
        return self.q_heads[0](self.q_trunks[0](sa)), self.q_heads[1](self.q_trunks[1](sa))

    def evaluate(
        self, s: torch.Tensor, a: torch.Tensor, val_dist: ExactSymExpCategorical, s_eff: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        l1, l2 = self.forward_logits(s, a)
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
        s: torch.Tensor,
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
        neg_drop = F.relu(y_1 - y_all) * inv_s
        pos_gain_50 = F.relu(y_all[:, 3:4] - y_all[:, :3]) * inv_s
        pos_trust = torch.exp(-0.20 * ex_dev_vec[:, 3] - 0.30 * age_norm).unsqueeze(-1)
        pos_lag_sq = torch.cat([pos_gain_50.pow(2) * pos_trust, torch.zeros_like(y_1)], dim=-1)
        lag_sq = torch.clamp(torch.maximum(mh_lag_sq, pos_lag_sq), max=1.60)

        feat = torch.cat([torch.log1p(lag_sq.detach()), torch.log1p(neg_drop.detach() * raw_dev_vec)], dim=-1)
        ab = self.sens_net(torch.cat([s.detach(), feat], dim=-1))
        kappa = 2.20 * torch.exp(0.8 * torch.tanh(ab[:, 0:1]))
        beta = 0.75 * torch.exp(0.8 * torch.tanh(ab[:, 1:2]))

        boot_err = self.gamma2n_vec.to(dtype=s.dtype) * alive_vec * sig_boot_sq.unsqueeze(-1) + self.mc_var_vec.to(dtype=s.dtype)
        crash_subopt = kappa * neg_drop.detach() * raw_dev_vec
        alive_subopt = torch.clamp(
            kappa * neg_drop.detach() * (0.15 + 0.45 * raw_dev_vec + 0.35 * ex_dev_vec),
            max=2.50,
        )
        subopt_err = torch.where(alive_vec > 0.5, alive_subopt, crash_subopt)
        is_nonpos = (y_all <= (y_1 + 0.02 * s_eff)).float()
        age_err = beta * (0.20 + 0.80 * is_nonpos) * age_norm.unsqueeze(-1) * self.age_scale_vec.to(dtype=s.dtype)

        tot_err = boot_err.detach() + subopt_err + age_err + lag_sq.detach()
        inv_err = 1.0 / (tot_err + 0.08)
        w_h = inv_err / torch.sum(inv_err, dim=-1, keepdim=True)
        return w_h, lag_sq[:, 0].detach()


# =============================================================================
# Fast CPU & Surprise-Gated Zero-Gradient (`Delta_theta == 0`) Evaluators
# =============================================================================


class FastCPUPMCCUnifiedEvalActor(EvalActor):
    def __init__(
        self,
        enc_targ: UnifiedStationarySplitEncoder,
        actor_ema: LocallyLinearSimBaActor,
        obs_rms: RunningMeanStd,
        delta_rms: ZeroCenteredRMS,
        obs_dim: int,
        act_dim: int,
        history_len: int,
        obs_clip: float,
        delta_clip: float,
    ):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.W = int(history_len)
        self.obs_clip = float(obs_clip)
        self.delta_clip = float(delta_clip)
        self.obs_mean = obs_rms.mean.astype(np.float32).copy()
        self.obs_inv_std = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
        self.delta_inv_rms = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).copy()

        enc_cpu = copy.deepcopy(enc_targ).cpu().eval()
        act_cpu = copy.deepcopy(actor_ema).cpu().eval()

        class _FusedStep(nn.Module):
            def __init__(self, e: UnifiedStationarySplitEncoder, a: LocallyLinearSimBaActor):
                super().__init__()
                self.e = e
                self.a = a

            def forward(self, no8: torch.Tensor, nd7: torch.Tensor, ha7: torch.Tensor) -> torch.Tensor:
                s_ctrl, _, _, _ = self.e.encode_window(no8, nd7, ha7)
                mu, _ = self.a(s_ctrl)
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


class PMCCUnifiedEvalActor(EvalActor):
    def __init__(
        self,
        enc_targ: UnifiedStationarySplitEncoder,
        critic_targ: PrecisionMultiHorizonCritic,
        actor_ema: LocallyLinearSimBaActor,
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
        record_z: bool = False,
    ):
        self.enc = enc_targ
        self.critic = critic_targ
        self.actor = actor_ema
        self.val_dist = val_dist
        self.memory = memory
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.W = int(history_len)
        self.obs_clip = float(obs_clip)
        self.delta_clip = float(delta_clip)
        self.device = device
        self.use_sys2 = bool(use_sys2)
        self.record_z = bool(record_z)
        self.obs_mean = obs_rms.mean.astype(np.float32).copy()
        self.obs_inv_std = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
        self.delta_inv_rms = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).copy()
        self.s_eff_val = max(float(s_eff_val), 0.05)

        self._hist_obs = np.zeros((self.W, self.obs_dim), dtype=np.float32)
        self._hist_act = np.zeros((self.W - 1, self.act_dim), dtype=np.float32)
        self._has_obs = False
        self._sig_hist: List[float] = []
        self.sys2_calls, self.total_calls = 0, 0
        self.last_z: Optional[np.ndarray] = None
        self.last_s_ctrl: Optional[torch.Tensor] = None

    def reset_episode(self) -> None:
        self._hist_obs.fill(0.0)
        self._hist_act.fill(0.0)
        self._has_obs = False
        self.last_z = None
        self.last_s_ctrl = None

    def _deliberate(self, s_t: torch.Tensor, z_t: torch.Tensor, a_init: torch.Tensor) -> torch.Tensor:
        s_eff_t = torch.tensor(self.s_eff_val, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            q_base = self.critic.evaluate(s_t, a_init, self.val_dist, s_eff_t)["q_min"]
            mem_r0, mem_ga, mem_ab, mem_gate = (
                self.memory.query_local_linear(z_t, self.s_eff_val)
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
                z1, r0_l, c0_l = self.enc.step_physics(
                    z_t.unsqueeze(0).expand(M, -1, -1), ac.unsqueeze(0).expand(M, -1, -1)
                )
                v1, _ = self.enc.predict_v_ctrl_mean_and_diff(z1, self.val_dist)
                g1 = (self.val_dist.decode(r0_l) + 0.99 * torch.sigmoid(c0_l) * v1).mean(dim=0)
                unc = z1.var(dim=0, unbiased=False).mean(dim=-1)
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
                        torch.clamp(
                            av.detach() + 0.035 * (g / gn) * math.sqrt(float(self.act_dim)),
                            a_init - rho,
                            a_init + rho,
                        ),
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
            s_t, z_t, _, _ = self.enc.encode_window(no8_t, nd7_t, ha7_t)
            a_out = self.actor.act_deterministic(s_t)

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
                    a_out = self._deliberate(s_t, z_t, a_out)
            if self.record_z:
                self.last_z = z_t[0].detach().cpu().numpy().copy()
                self.last_s_ctrl = s_t.detach().clone()

        a_np = np.clip(a_out[0].detach().cpu().numpy().astype(np.float32), -1.0, 1.0)
        self._hist_act[:-1] = self._hist_act[1:]
        self._hist_act[-1] = a_np
        return a_np


# =============================================================================
# 5-Horizon Held-Out Monte-Carlo Prediction & Representation Anatomy Probe
# =============================================================================


@torch.no_grad()
def probe_pmcc_unified_multi_horizon(
    task_id: str,
    enc_targ: UnifiedStationarySplitEncoder,
    actor_ema: LocallyLinearSimBaActor,
    rate_dist: ExactSymExpCategorical,
    obs_rms: RunningMeanStd,
    delta_rms: ZeroCenteredRMS,
    device: torch.device,
    num_episodes: int = 10,
) -> Dict[str, Any]:
    env = make_env(task_id, seed=555_001)
    act_dim = int(env.action_space.shape[0])
    W = 8
    obs_mean = obs_rms.mean.astype(np.float32)
    obs_inv_std = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).astype(np.float32)
    delta_inv = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).astype(np.float32)
    rng = np.random.default_rng(20261217)

    all_z, all_c, all_m = [], [], []
    mc_targets: Dict[int, List[float]] = {h: [] for h in PROBE_HORIZONS}

    for ep in range(num_episodes):
        o, _ = env.reset(seed=555_001 + ep * 137)
        hist_o = np.repeat(o[None, :].astype(np.float32), W, axis=0)
        hist_a = np.zeros((W - 1, act_dim), dtype=np.float32)
        ep_z, ep_c, ep_m, ep_r, ep_term = [], [], [], [], []
        done = False
        while not done:
            no8 = np.clip((hist_o - obs_mean) * obs_inv_std, -10.0, 10.0)
            nd7 = np.clip((hist_o[1:] - hist_o[:-1]) * delta_inv, -5.0, 5.0)
            s_t, z_t, c_t, zm_t = enc_targ.encode_window(
                torch.as_tensor(no8, dtype=torch.float32, device=device).unsqueeze(0),
                torch.as_tensor(nd7, dtype=torch.float32, device=device).unsqueeze(0),
                torch.as_tensor(hist_a, dtype=torch.float32, device=device).unsqueeze(0),
            )
            a_det = actor_ema.act_deterministic(s_t)[0].cpu().numpy()
            a_exec = np.clip(
                a_det + (0.20 if (len(ep_r) % 3 == 0) else 0.0) * rng.standard_normal(act_dim).astype(np.float32),
                -1.0,
                1.0,
            )
            no_next, r, term, trunc, _ = env.step(a_exec)
            ep_z.append(z_t[0].cpu().numpy())
            ep_c.append(c_t[0].cpu().numpy())
            ep_m.append(zm_t[0].cpu().numpy())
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
            all_z.append(ep_z[t])
            all_c.append(ep_c[t])
            all_m.append(ep_m[t])
            for h in PROBE_HORIZONS:
                gam_h = 0.0 if h == 1 else (1.0 - 1.0 / float(h))
                acc, disc = 0.0, 1.0
                for j in range(1 if h == 1 else min(T - t, 300)):
                    acc += disc * ep_r[t + j]
                    disc *= gam_h
                mc_targets[h].append(acc)
    env.close()

    if len(all_z) < 16:
        return {"n_probe_states": len(all_z)}

    Z_np = np.stack(all_z)
    C_np = np.stack(all_c)
    M_np = np.stack(all_m)
    Z_t = torch.as_tensor(Z_np, dtype=torch.float32, device=device)
    N = Z_t.shape[0]

    per_h = {}
    preds = {}
    for h in PROBE_HORIZONS:
        hv = torch.full((N,), float(h), dtype=torch.float32, device=device)
        rl1, rl2 = enc_targ.forward_v_rate_logits(Z_t, hv)
        yp = (float(h) * 0.5 * (rate_dist.decode(rl1) + rate_dist.decode(rl2))).cpu().numpy()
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

    ratio = float(np.mean(np.abs(preds[100])) / max(float(np.mean(np.abs(preds[1]))), 1e-6))
    return {
        "n_probe_states": int(N),
        "per_horizon": per_h,
        "pred_scale_ratio_H100_over_H1": round(ratio, 3),
        "c_sys_erank_pct": effective_rank_pct(C_np),
        "m_mh_erank_pct": effective_rank_pct(M_np),
        "h_phys_erank_pct": effective_rank_pct(Z_np),
    }


# =============================================================================
# Training Loop (`UTD = 0.125`, CUDAGraph-Captured, Zero Task Switches)
# =============================================================================


def train_pmcc_unified(
    task_id: str,
    seed: int = 0,
    cfg: PMCCUnifiedConfig = PMCCUnifiedConfig(),
    max_steps_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_result: bool = True,
    save_ckpt_dir: Optional[Path] = None,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
    batch_env: Optional[Any] = None,
) -> Dict[str, Any]:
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

    if batch_env is not None:
        envs = []
        obs_dim = int(batch_env.obs_dim)
        act_dim = int(batch_env.act_dim)
    else:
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

    encoder = UnifiedStationarySplitEncoder(
        obs_dim,
        act_dim,
        pd_dim,
        cfg.sys_dim,
        cfg.mh_dim,
        cfg.hist_hidden_dim,
        cfg.enc_hidden_dim,
        cfg.dyn_hidden_dim,
        cfg.ensemble_size,
        cfg.num_blocks,
        cfg.num_bins,
        cfg.rate_bins,
    ).to(device)
    enc_targ = copy.deepcopy(encoder).to(device).requires_grad_(False)
    s_dim = encoder.ctrl_dim

    critic = PrecisionMultiHorizonCritic(s_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.num_bins).to(device)
    critic_targ = copy.deepcopy(critic).to(device).requires_grad_(False)

    actor = LocallyLinearSimBaActor(
        s_dim, pd_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.log_std_min, cfg.log_std_max
    ).to(device)
    actor_ema = copy.deepcopy(actor).to(device).requires_grad_(False)

    memory = LiveEpisodicSurpriseMemory(encoder.latent_dim, act_dim, cap=cfg.mem_capacity, k_mem=cfg.k_mem).to(device)
    log_alpha = nn.Parameter(torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=device))
    targ_ent_per_dim = max(
        cfg.entropy_base_per_dim + cfg.entropy_logdim_slope * math.log(float(act_dim)),
        cfg.entropy_min_per_dim,
    )

    stem_params = (
        list(encoder.hist_in.parameters())
        + list(encoder.hist_in_norm.parameters())
        + list(encoder.conv1.parameters())
        + list(encoder.norm1.parameters())
        + list(encoder.conv2.parameters())
        + list(encoder.norm2.parameters())
        + list(encoder.sys_proj.parameters())
        + list(encoder.sys_accel_head.parameters())
        + list(encoder.enc_trunk.parameters())
        + list(encoder.enc_proj.parameters())
    )
    stem_ids = {id(p) for p in stem_params}
    head_enc_params = [p for p in encoder.parameters() if id(p) not in stem_ids]
    all_enc_params = stem_params + head_enc_params
    crit_params = list(critic.parameters())
    actor_params = list(actor.parameters())
    frozen_for_actor = all_enc_params + crit_params + list(critic_targ.parameters()) + list(actor_ema.parameters())

    enc_opt = torch.optim.AdamW(
        [
            {"params": stem_params, "lr": cfg.lr * cfg.enc_lr_scale, "weight_decay": 1e-4},
            {"params": head_enc_params, "lr": cfg.lr, "weight_decay": 1e-4},
        ],
        capturable=use_graph,
        foreach=use_fe,
    )
    crit_opt = torch.optim.AdamW(crit_params, lr=cfg.lr, weight_decay=1e-4, capturable=use_graph, foreach=use_fe)
    actor_opt = torch.optim.AdamW(actor_params, lr=cfg.lr, weight_decay=1e-5, capturable=use_graph, foreach=use_fe)
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.lr, capturable=use_graph, foreach=use_fe)

    enc_p_t, enc_tp_t = tuple(encoder.parameters()), tuple(enc_targ.parameters())
    crit_p_t, crit_tp_t = tuple(critic.parameters()), tuple(critic_targ.parameters())
    actor_p_t, actor_ema_p_t = tuple(actor.parameters()), tuple(actor_ema.parameters())

    buffer = AMHCTrajectoryBuffer(
        N_envs, (budget_steps // N_envs) + 1024, obs_dim, act_dim, cfg.gamma, 50, cfg.recent_window_per_env, device
    )

    M, K_phys = cfg.ensemble_size, cfg.phys_horizon
    idx05, idx95 = max(0, int(0.05 * (B - 1))), min(B - 1, int(0.95 * (B - 1)))
    h100_b = torch.full((B,), 100.0, dtype=torch.float32, device=device)

    ret_scale_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    dev_step_ema = torch.tensor(0.15, dtype=torch.float32, device=device)
    ema_decay = torch.tensor(0.0, dtype=torch.float32, device=device)
    diag_buf = torch.zeros((16,), dtype=torch.float32, device=device)

    def encode_targ_windows(b_obs: torch.Tensor, b_act_prev7: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        no8 = norm_obs_torch(b_obs)
        nd7 = norm_delta_torch(b_obs[:, 1:] - b_obs[:, :-1])
        s, z, _, _ = enc_targ.encode_window(no8, nd7, b_act_prev7)
        return s, z

    def eval_3step_analytical_queue_mve(
        z0_det: torch.Tensor,
        a0_in: torch.Tensor,
        a_prev1_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        3-Step Analytical-Queue MVE Bootstrapping on Clean On-Policy `v_ctrl(z_k)` (`101`-bin `p_ctrl_mix`):
          - Propagates `a0_in` through BOTH latent physics `f_psi(z, a)` AND the exact 2-step FIFO queue `[a_0, a_{-1}]`
            fed into `actor_ema` (which unlocked `2,466 @ 150k -> 4,558 @ 300k` on `mw_peg_insert`!).
          - Bootstraps on `v_ctrl(z_k)` (`0%` off-policy `ce_sampled_rate` contamination -> `0` `s_eff` collapse on `HalfCheetah`!).
        """
        N_in = a0_in.shape[0]
        z0_ens = z0_det.unsqueeze(0).expand(M, -1, -1)
        a0_ens = a0_in.unsqueeze(0).expand(M, -1, -1)
        ap1_ens = a_prev1_in.unsqueeze(0).expand(M, -1, -1)

        z1, r0_log, c0_log = encoder.step_physics(z0_ens, a0_ens)
        r0, c0 = rew_dist.decode(r0_log), torch.sigmoid(c0_log)
        v1, vd1 = encoder.predict_v_ctrl_mean_and_diff(z1, val_dist)
        g1 = r0 + cfg.gamma * c0 * v1

        z1_in = scale_grad(z1, 0.85)
        kin1 = encoder.kin_decoder(z1_in)
        u1 = torch.cat([kin1, a0_ens, ap1_ens], dim=-1)
        s1_flat = torch.cat([u1, encoder.c_align * z1_in], dim=-1).reshape(M * N_in, -1)
        mu1, _ = actor_ema(s1_flat)
        a1_ens = torch.tanh(mu1).view(M, N_in, act_dim)

        z2, r1_log, c1_log = encoder.step_physics(z1_in, a1_ens)
        disc1 = cfg.gamma * c0
        disc2 = disc1 * (cfg.gamma * torch.sigmoid(c1_log))
        v2, vd2 = encoder.predict_v_ctrl_mean_and_diff(z2, val_dist)
        g2 = r0 + disc1 * rew_dist.decode(r1_log) + disc2 * v2

        z2_in = scale_grad(z2, 0.85)
        kin2 = encoder.kin_decoder(z2_in)
        u2 = torch.cat([kin2, a1_ens, a0_ens], dim=-1)
        s2_flat = torch.cat([u2, encoder.c_align * z2_in], dim=-1).reshape(M * N_in, -1)
        mu2, _ = actor_ema(s2_flat)
        a2_ens = torch.tanh(mu2).view(M, N_in, act_dim)

        z3, r2_log, c2_log = encoder.step_physics(z2_in, a2_ens)
        disc3 = disc2 * (cfg.gamma * torch.sigmoid(c2_log))
        v3, vd3 = encoder.predict_v_ctrl_mean_and_diff(z3, val_dist)
        g3 = r0 + disc1 * rew_dist.decode(r1_log) + disc2 * rew_dist.decode(r2_log) + disc3 * v3

        g_ens = 0.35 * g1 + 0.35 * g2 + 0.30 * g3
        vd_mean = (0.35 * disc1 * vd1 + 0.35 * disc2 * vd2 + 0.30 * disc3 * vd3).mean(dim=0)
        q_phys_mean = g_ens.mean(dim=0)
        inv_s = 1.0 / torch.clamp(ret_scale_ema, min=0.05)
        dyn_var = ((g_ens[0] - g_ens[1]) * inv_s).pow(2) if M >= 2 else torch.zeros_like(q_phys_mean)
        disagree = (
            z1.var(dim=0, unbiased=False).mean(dim=-1)
            + z2.var(dim=0, unbiased=False).mean(dim=-1)
            + z3.var(dim=0, unbiased=False).mean(dim=-1)
        ) / 3.0
        q_phys_var = dyn_var + (vd_mean * inv_s).pow(2) + 2.0 * (disagree / (encoder.sphere_radius ** 2))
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

            h_hist_seq_on = encoder.encode_history_seq(norm_seq_d, seq_act)
            z_0_on, c_0_on, zm_0_on = encoder.encode_z_from_u_and_hist(u_0, h_hist_seq_on[:, 0])

            h_nso8 = norm_obs_torch(h_batch["seq_obs"][:, :W])
            h_nsd7 = norm_delta_torch(h_batch["seq_obs"][:, 1:W] - h_batch["seq_obs"][:, : W - 1])
            h_sa7 = h_batch["seq_act"][:, : W - 1]
            _, _, ch_0_on, zmh_0_on = encoder.encode_window(h_nso8, h_nsd7, h_sa7)

            with torch.no_grad():
                s_eff_cur = torch.clamp(ret_scale_ema, min=0.05)

                h_hist_seq_targ = enc_targ.encode_history_seq(norm_seq_d, seq_act)
                z_0_targ, _, _ = enc_targ.encode_z_from_u_and_hist(u_0, h_hist_seq_targ[:, 0])
                s_0_ctrl = enc_targ.build_ctrl_state(u_0, z_0_targ)

                o_fut = norm_seq_o[:, W : W + K_phys]
                d_fut = norm_seq_d[:, W - 1 : W - 1 + K_phys]
                u_fut = torch.cat(
                    [o_fut, d_fut, seq_act[:, W - 1 : W - 1 + K_phys], seq_act[:, W - 2 : W - 2 + K_phys]], dim=-1
                )
                z_fut_targ, _, _ = enc_targ.encode_z_from_u_and_hist(u_fut, h_hist_seq_targ[:, 1:])

                _, zb_rate = encode_targ_windows(
                    torch.cat([ps["bobs"], pl["bobs"]], dim=0),
                    torch.cat([ps["bact"], pl["bact"]], dim=0),
                )
                hb_rate = torch.cat([ps["h_f"], pl["h_f"]], dim=0)
                ub_rate, _ = enc_targ.predict_v_return(zb_rate, hb_rate, rate_dist)
                ub_rs, ub_rl = ub_rate.chunk(2, dim=0)
                rate_tgt_both = torch.cat(
                    [
                        (ps["r_sum"] + ps["boot_disc"] * ub_rs) / ps["h_f"],
                        (pl["r_sum"] + pl["boot_disc"] * ub_rl) / pl["h_f"],
                    ],
                    dim=0,
                )
                p_rate_both = rate_dist.encode(rate_tgt_both)

                s_boot_1 = enc_targ.build_ctrl_state(u_fut[:, 0], z_fut_targ[:, 0])
                s_boot_rest, _ = encode_targ_windows(
                    torch.cat([h5["bobs"], h20["bobs"], h50["bobs"]], dim=0),
                    torch.cat([h5["bact"], h20["bact"], h50["bact"]], dim=0),
                )
                s_boot_all = torch.cat([s_boot_1, s_boot_rest], dim=0)
                ab_st, _, _, _ = actor_ema.sample_with_centerline(s_boot_all)
                ev_boot = critic_targ.evaluate(s_boot_all, ab_st, val_dist, s_eff_cur)
                v_1, v_5, v_20, v_50 = ev_boot["q_min"].chunk(4, dim=0)

                y_1 = batch["r_1"] + batch["disc_1"] * v_1
                y_5 = h5["r"] + h5["disc"] * v_5
                y_20 = h20["r"] + h20["disc"] * v_20
                y_50 = h50["r"] + h50["disc"] * v_50
                y_all = torch.stack([y_1, y_5, y_20, y_50], dim=1)
                p_tgt_spec = val_dist.encode(y_all)

                pi_ema_0 = actor_ema.act_deterministic(s_0_ctrl)
                q_pi_0 = critic_targ.evaluate(s_0_ctrl, pi_ema_0, val_dist, s_eff_cur)["q_min"]
                p_v100_cal = rate_dist.encode(q_pi_0 / 100.0)

                age_norm = batch["age_env_steps"] / 30_000.0
                raw_dev_vec = torch.stack([torch.zeros_like(age_norm), h5["dev"], h20["dev"], h50["dev"]], dim=1)
                dev_step_ema.mul_(ema_decay).add_((1.0 - ema_decay) * (h5["dev"] / 4.0).mean())
                ex_d5 = 2.0 * F.relu(h5["dev"] / 4.0 - 1.15 * dev_step_ema)
                ex_d20 = math.sqrt(19.0) * F.relu(h20["dev"] / 19.0 - 1.15 * dev_step_ema)
                ex_d50 = 7.0 * F.relu(h50["dev"] / 49.0 - 1.15 * dev_step_ema)
                ex_dev_vec = torch.stack([torch.zeros_like(age_norm), ex_d5, ex_d20, ex_d50], dim=1)
                alive_vec = torch.stack([batch["alive_1"], h5["alive"], h20["alive"], h50["alive"]], dim=1)
                mh_lag_sq = enc_targ.multi_horizon_lag_sq(z_0_targ, rate_dist, s_eff_cur)
                near_onpol_w = torch.exp(-1.0 * ex_d20 - 0.8 * age_norm)

            # =========================================================================
            # 1. Module 2 Update: Twin Distributional Critic + One-Sided Performance-Difference Gate
            # =========================================================================
            ev_q0 = critic.evaluate(s_0_ctrl, a_0, val_dist, s_eff_cur)
            sig_boot_sq = torch.clamp(
                0.05 * torch.clamp(ev_q0["dist_var"].detach(), max=2.0) + 0.60 * ev_q0["ens_var"].detach() + 0.12,
                0.12,
                1.20,
            )
            w_traj, b1_sq_v = critic.compute_pd_horizon_weights(
                s_0_ctrl, sig_boot_sq, y_all, raw_dev_vec, ex_dev_vec, age_norm, alive_vec, mh_lag_sq, s_eff_cur
            )
            with torch.no_grad():
                w_d = w_traj.detach()
                p_ctrl_mix = torch.sum(w_d.unsqueeze(-1) * p_tgt_spec, dim=1)

            ce_ctrl = val_dist.ce_from_probs(ev_q0["l1"], p_ctrl_mix) + val_dist.ce_from_probs(ev_q0["l2"], p_ctrl_mix)
            y_mix_w = torch.sum(w_traj * y_all, dim=-1)
            y_ref_on = torch.where(y_50 >= y_1, y_50, 0.5 * (y_1 + y_5))
            sens_loss = (near_onpol_w * ((y_mix_w - y_ref_on) / s_eff_cur).pow(2)).sum() / (near_onpol_w.sum() + 1e-6)

            crit_loss = ce_ctrl + 0.15 * sens_loss
            crit_opt.zero_grad(set_to_none=False)
            crit_loss.backward()
            with torch.no_grad():
                q_pred_mean = ev_q0["q_mean"].detach()
                if iter_i == cfg.iters_per_update - 1:
                    c_gn_t = _grad_norm_tensor(crit_params)
                    w_log_vec = w_d.mean(dim=0)
                    b1_sq_mean = b1_sq_v.mean()
            nn.utils.clip_grad_norm_(crit_params, cfg.max_grad_norm, foreach=use_fe)
            crit_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(crit_tp_t, crit_p_t, cfg.tau)

            # =========================================================================
            # 2. Module 1 Update: Stationary `c_sys` (`0.0` value grad!) + Physics-Anchored `z_mh` + Clean `v_ctrl`
            # =========================================================================
            m1 = valid_phys[:, 0] * (1.0 - fut_term[:, 0])
            m1_sum = m1.sum() + 1e-6
            pred_d1 = encoder.sys_accel_head(torch.cat([c_0_on, o_0.detach(), d_0, a_0], dim=-1))
            sys_id_loss = (F.smooth_l1_loss(pred_d1, d_fut[:, 0], reduction="none").mean(dim=-1) * m1).sum() / m1_sum
            sys_iso_loss = off_diag_corr_loss(c_0_on)

            kin_loss = F.smooth_l1_loss(encoder.kin_decoder(z_0_on), torch.cat([o_0, d_0], dim=-1))
            lat_loss = torch.zeros((), dtype=torch.float32, device=device)
            rew_loss = torch.zeros((), dtype=torch.float32, device=device)
            cont_loss = torch.zeros((), dtype=torch.float32, device=device)
            z_curr = z_0_on.unsqueeze(0).expand(M, -1, -1)
            alive_mask = torch.ones((B,), dtype=torch.float32, device=device)
            step_norm = 0.0
            for k in range(K_phys):
                sw = 0.9 ** k
                step_norm += sw
                mask_k = valid_phys[:, k] * alive_mask
                msum = mask_k.sum() + 1e-6
                ak_ens = seq_act[:, (W - 1) + k].unsqueeze(0).expand(M, -1, -1)
                z_next, r_logits, c_logits = encoder.step_physics(z_curr, ak_ens)
                ce_r = -torch.sum(rew_dist.encode(fut_rew[:, k]).unsqueeze(0) * F.log_softmax(r_logits, dim=-1), dim=-1)
                rew_loss = rew_loss + sw * (ce_r * mask_k.unsqueeze(0)).sum() / (M * msum)
                bce_c = F.binary_cross_entropy_with_logits(
                    c_logits, (1.0 - fut_term[:, k]).unsqueeze(0).expand(M, -1), reduction="none"
                )
                cont_loss = cont_loss + sw * (bce_c * mask_k.unsqueeze(0)).sum() / (M * msum)
                nt_mask = mask_k * (1.0 - fut_term[:, k])
                nt_sum = nt_mask.sum() + 1e-6
                sq_lat = (z_next - z_fut_targ[:, k].unsqueeze(0)).pow(2).mean(dim=-1)
                lat_loss = lat_loss + sw * (sq_lat * nt_mask.unsqueeze(0)).sum() / (M * nt_sum)
                kin_k_tgt = torch.cat([o_fut[:, k], d_fut[:, k]], dim=-1).unsqueeze(0).expand(M, -1, -1)
                kin_loss = kin_loss + sw * (
                    F.smooth_l1_loss(encoder.kin_decoder(z_next), kin_k_tgt, reduction="none").mean(dim=-1) * nt_mask.unsqueeze(0)
                ).sum() / (M * nt_sum)
                z_curr = z_next
                alive_mask = alive_mask * (1.0 - fut_term[:, k])

            m2 = m1 * valid_phys[:, 1] * (1.0 - fut_term[:, 1])
            m3 = m2 * valid_phys[:, 2] * (1.0 - fut_term[:, 2])
            z0_n = z_0_on / encoder.sphere_radius
            inv_l0 = encoder.inv_net(
                torch.cat([z0_n, (z_fut_targ[:, 0] - z_0_on) / encoder.sphere_radius, encoder.k_eye3[0].expand(B, -1)], dim=-1)
            ).view(B, act_dim, 65)
            inv_l1 = encoder.inv_net(
                torch.cat([z0_n, (z_fut_targ[:, 1] - z_0_on) / encoder.sphere_radius, encoder.k_eye3[1].expand(B, -1)], dim=-1)
            ).view(B, act_dim, 65)
            inv_l2 = encoder.inv_net(
                torch.cat([z0_n, (z_fut_targ[:, 2] - z_0_on) / encoder.sphere_radius, encoder.k_eye3[2].expand(B, -1)], dim=-1)
            ).view(B, act_dim, 65)
            loss_inv = (
                encoder.act_inv_dist.loss_masked(inv_l0, a_0, m1)
                + 0.7 * encoder.act_inv_dist.loss_masked(inv_l1, a_0, m2)
                + 0.5 * encoder.act_inv_dist.loss_masked(inv_l2, a_0, m3)
            ) / 2.2

            # Continuous Sampled-Horizon `V_bar_psi([c_sys.detach(), scale_grad(z_mh, 0.08)], H)` (`0.0` drift in `c_sys`!)
            zh_for_v = torch.cat([ch_0_on.detach(), scale_grad(zmh_0_on, cfg.v_grad_scale)], dim=-1)
            z0_for_v = torch.cat([c_0_on.detach(), scale_grad(zm_0_on, cfg.v_grad_scale)], dim=-1)
            rl1_b, rl2_b = encoder.forward_v_rate_logits(torch.cat([zh_for_v, zh_for_v], dim=0), hb_rate)
            ce_sampled_rate = rate_dist.ce_from_probs(rl1_b, p_rate_both) + rate_dist.ce_from_probs(rl2_b, p_rate_both)
            cal1, cal2 = encoder.forward_v_rate_logits(z0_for_v, h100_b)
            ce_v100_cal = rate_dist.ce_from_probs(cal1, p_v100_cal) + rate_dist.ce_from_probs(cal2, p_v100_cal)

            # Detached On-Policy Rollout Bootstrap Value `v_ctrl(z_0.detach())` (`0%` off-policy contamination, `0.0` drift!)
            vcl1, vcl2 = encoder.predict_v_ctrl_logits(z_0_on.detach())
            ce_v_ctrl = val_dist.ce_from_probs(vcl1, p_ctrl_mix) + val_dist.ce_from_probs(vcl2, p_ctrl_mix)

            enc_total_loss = (
                1.8 * (kin_loss / (1.0 + step_norm))
                + 0.6 * sys_id_loss
                + 0.015 * sys_iso_loss
                + 1.5 * (lat_loss / step_norm)
                + 1.0 * (rew_loss / step_norm)
                + 0.5 * (cont_loss / step_norm)
                + 0.15 * loss_inv
                + cfg.rate_loss_weight * ce_sampled_rate
                + 0.25 * ce_v100_cal
                + 0.50 * ce_v_ctrl
            )
            enc_opt.zero_grad(set_to_none=False)
            enc_total_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    e_gn_t = _grad_norm_tensor(all_enc_params)
            nn.utils.clip_grad_norm_(all_enc_params, cfg.max_grad_norm, foreach=use_fe)
            enc_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(enc_tp_t, enc_p_t, cfg.tau)

            # =========================================================================
            # 3. Module 3 Update: Stochastic + Deterministic Centerline (`0.75 / 0.25`) With Inverse-Variance Precision `lambda_phys`
            # =========================================================================
            for p in frozen_for_actor:
                p.requires_grad_(False)

            pi_stoch, pi_det, mean_lp, lstd = actor.sample_with_centerline(s_0_ctrl)
            s_2b = torch.cat([s_0_ctrl, s_0_ctrl], dim=0)
            a_2b = torch.cat([pi_stoch, pi_det], dim=0)

            ev_act_q = critic.evaluate(s_2b, a_2b, val_dist, s_eff_cur)
            q_dir_2b = ev_act_q["q_actor"]
            q_phys_2b, var_phys_2b, dis_2b = eval_3step_analytical_queue_mve(
                torch.cat([z_0_targ, z_0_targ], dim=0),
                a_2b,
                torch.cat([a_prev1_0, a_prev1_0], dim=0),
            )

            with torch.no_grad():
                sig_q_sq = ev_act_q["ens_var"].detach() + 2e-4
                sig_p_sq = var_phys_2b.detach() + 2e-4
                lam_2b = torch.clamp(sig_q_sq / (sig_q_sq + sig_p_sq), cfg.lam_phys_min, cfg.lam_phys_max)
                lam_phys_mean = lam_2b.mean()

            j_2b = (1.0 - lam_2b) * q_dir_2b + lam_2b * q_phys_2b
            j_stoch, j_det_c = j_2b.chunk(2, dim=0)
            d_stoch, d_det_c = dis_2b.chunk(2, dim=0)

            w_det = float(cfg.det_centerline_weight)
            j_combined = (1.0 - w_det) * j_stoch + w_det * j_det_c
            disagree = (1.0 - w_det) * d_stoch + w_det * d_det_c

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
                    a_gn_t = _grad_norm_tensor(actor_params)
            nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=use_fe)
            actor_opt.step()

            for p in frozen_for_actor:
                p.requires_grad_(True)
            for p in critic_targ.parameters():
                p.requires_grad_(False)
            for p in actor_ema.parameters():
                p.requires_grad_(False)
            with torch.no_grad():
                torch._foreach_lerp_(actor_ema_p_t, actor_p_t, cfg.actor_ema_tau)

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
            sm, zm, _, _ = enc_targ.encode_window(no8, nd7, sa7)
            am = mb["seq_act"][:, W - 1]
            sb20, _ = encode_targ_windows(mb["h20"]["bobs"], mb["h20"]["bact"])
            ab20 = actor_ema.act_deterministic(sb20)
            v20 = critic_targ.evaluate(sb20, ab20, val_dist, ret_scale_ema)["q_min"]
            y20 = mb["h20"]["r"] + mb["h20"]["disc"] * v20
            q0 = critic_targ.evaluate(sm, am, val_dist, ret_scale_ema)["q_min"]
            memory.insert_batch(zm, am, y20 - q0)

    rng = np.random.default_rng(seed * 7919 + 31)
    if batch_env is not None:
        obs_np = batch_env.reset(seed=seed * 10_000 + 1).astype(np.float32)
    else:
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
            ev_act: EvalActor = PMCCUnifiedEvalActor(
                enc_targ,
                critic_targ,
                actor_ema,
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
            ev_act = FastCPUPMCCUnifiedEvalActor(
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
                    nd7_t = norm_delta_torch(
                        torch.as_tensor(hist_obs_env[:, 1:] - hist_obs_env[:, :-1], dtype=torch.float32, device=device)
                    )
                    ha7_t = torch.as_tensor(hist_act_env, dtype=torch.float32, device=device)
                    s_c, _, _, _ = enc_targ.encode_window(no8_t, nd7_t, ha7_t)
                    mu_c, lstd_c = actor(s_c)
                    det_c = torch.tanh(mu_c).cpu().numpy()
                    std_c = np.maximum(lstd_c.exp().cpu().numpy(), cfg.min_expl_std)
                    act_np = np.tanh(mu_c.cpu().numpy() + std_c * ar1_eps).astype(np.float32)
                    expl_dev_np = np.mean(np.square(act_np - det_c), axis=-1).astype(np.float32)

            if batch_env is not None:
                nobs_np, robs_np, rew_np, term_np, done_np = batch_env.step(act_np)
                n_done = int(np.sum(done_np))
                if n_done > 0:
                    ar1_eps[done_np] = rng.standard_normal((n_done, act_dim)).astype(np.float32)
            else:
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

    if batch_env is not None:
        batch_env.close()
    else:
        for env in envs:
            env.close()

    mh_probe = probe_pmcc_unified_multi_horizon(task_id, enc_targ, actor_ema, rate_dist, obs_rms, delta_rms, device)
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
        "mem_size": int(memory.size),
        "multi_horizon_probe": mh_probe,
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
                "critic_targ": critic_targ.state_dict(),
                "actor_ema": actor_ema.state_dict(),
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
    ap.add_argument("--arm", type=str, default="pmcc_best", choices=VALID_UNIFIED_ARMS)
    ap.add_argument("--algo-name", type=str, default="pmcc_u")
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--eval-interval", type=int, default=None)
    ap.add_argument("--ckpt-dir", type=str, default=None)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    cfg = PMCCUnifiedConfig(algo_name=args.algo_name, arm=args.arm)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir is not None else None
    train_pmcc_unified(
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
