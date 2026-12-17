"""
PMCC-Stationary (`src/paradigms/pmcc_stationary.py`):
Zero-Policy-Drift Stationary Causal Representation + One-Way Multi-Horizon Return-Forecast DAG + Precision Control.

Supports Two Controlled Stationary Arms Under One Identical Hyperparameter Configuration:
  1. `arm="pure_stationary"` (Module 1 `100%` Stationary -> Critic & Policy see `z_t^phys` only; Multi-Horizon Forecast internal to Module 2):
     - Module 1 (`StationaryCausalWorldEncoder`) has `0.000` gradient from `V^pi` or `pi` (`z_t^phys = [u_t, alpha_c c_t^EMA, alpha_h h_t^EMA]`).
     - Module 2 (`DualBranchStationaryCritic`) predicts continuous sampled-horizon return rates `V_bar_phi(m_t, H)` (`H in [1..100]`)
       for cross-horizon credit lag `Delta_mh^2` and `{1, 5, 20, 50}` control `Q_phi(z_t^phys, a_t)`.
     - Module 3 (`AntitheticCausalActor`) acts on `z_t^phys` with differentiable 3-step `Direct-Q MVE` + Precision `lambda_phys`.

  2. `arm="mh_dag_actor"` (One-Way DAG: Stationary Module 1 `z_t^phys` -> Detached Module 2 Multi-Horizon Forecast `m_t^EMA` -> Policy & Critic):
     - Module 1 (`z_t^phys`) STILL has `0.000` gradient from `V^pi` or `pi` (zero physics/kinematics drift!).
     - Module 2 summarizes the state's multi-horizon return forecast (`H ~ LogUniform{1..100}`, `gamma_H = 1 - 1/H`) into an
       EMA-stabilized hyperspherical forecast vector `m_t^EMA in S^{31}` (`tau = 0.005`) and shares
       `s_t^ctrl = [z_t^phys, alpha_m * sg(m_t^EMA)]` forward into BOTH `Q_phi` and `pi_theta` (including differentiably
       through `z_k^phys -> m_k^EMA(z_k^phys)` during the 3-step `Direct-Q MVE` rollout!).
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

from src.baselines.simbav2_sac import hypersphere_norm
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
from src.paradigms.pmcc_v2_control import off_diag_corr_loss
from src.paradigms.pmcc_v3_control import AntitheticCausalActor
from src.paradigms.verify_multi_horizon_sampling import (
    HorizonFourierEmbed,
    PROBE_HORIZONS,
    sample_random_horizons_from_buffer,
)

VALID_STATIONARY_ARMS = (
    "pure_stationary",
    "mh_dag_actor",
    "mh_dag_pessimistic",
    "mh_dag_latv",
    "mh_dag_255",
    "mh_dag_notaylorfloor_255",
    "mh_dag_valhint_255",
    "mh_dag_final",
    "mh_dag_255_cal",
    "mh_dag_255_normcap",
)


@dataclass
class PMCCStationaryConfig:
    algo_name: str = "pmcc_s"
    arm: str = "mh_dag_actor"
    history_len: int = 8

    sys_dim: int = 32
    latent_dim: int = 128
    mh_dim: int = 32
    hist_hidden_dim: int = 160
    enc_hidden_dim: int = 256
    dyn_hidden_dim: int = 256
    control_hidden_dim: int = 384
    num_blocks: int = 2
    ensemble_size: int = 2
    phys_horizon: int = 3

    beta_unc: float = 0.15
    aux_rate_weight: float = 0.25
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
# Module 1: 100% Policy-Invariant Stationary Causal World Encoder
# =============================================================================


class StationaryCausalWorldEncoder(nn.Module):
    """
    Module 1: Strictly Policy-Invariant World Representation & Zero-Centered Action-Steerable Dynamics.
    ZERO gradients from any policy-dependent value `V^pi` or policy `pi` ever enter `c_t` or `h_t`!
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        pd_dim: int,
        sys_dim: int = 32,
        latent_dim: int = 128,
        hist_hidden: int = 160,
        enc_hidden: int = 256,
        dyn_hidden: int = 256,
        ensemble_size: int = 2,
        num_blocks: int = 2,
        num_bins: int = 101,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.pd_dim = int(pd_dim)
        self.sys_dim = int(sys_dim)
        self.latent_dim = int(latent_dim)
        self.ensemble_size = int(ensemble_size)

        self.sys_scale = math.sqrt(float(sys_dim))
        self.lat_scale = math.sqrt(float(latent_dim))
        self.ctrl_sys_scale = math.sqrt(min(32.0, 0.35 * float(pd_dim)))
        self.ctrl_lat_scale = math.sqrt(min(56.0, 0.55 * float(pd_dim)))
        self._phys_dim = pd_dim + sys_dim + latent_dim

        # 1. Shortcut-Free 7-Step `(norm_delta_o, act)` Causal System-ID Stem (`0` access to static pose `o_t`!)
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

        self.sys_accel_head = nn.Sequential(
            nn.Linear(sys_dim + 2 * obs_dim + act_dim, hist_hidden),
            nn.LayerNorm(hist_hidden),
            nn.SiLU(),
            nn.Linear(hist_hidden, obs_dim),
        )

        # 2. Stationary World Latent `[u_t, sqrt(32)*c_t] -> h_t in S^{D_h - 1}`
        self.enc_trunk = SimBaTrunk(pd_dim + sys_dim, enc_hidden, num_blocks=num_blocks, sphere_norm=False)
        self.enc_proj = nn.Linear(enc_hidden, latent_dim)
        nn.init.orthogonal_(self.enc_proj.weight, gain=1.0)
        nn.init.zeros_(self.enc_proj.bias)

        # 3. Zero-Centered Action-Steerable Ensemble Dynamics on `S^{D_h - 1}` (`100%` Policy-Invariant!)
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
        self.register_buffer("k_eye3", torch.eye(3, dtype=torch.float32))

    @property
    def phys_dim(self) -> int:
        return self._phys_dim

    def encode_history_seq(self, norm_delta_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        x = torch.cat([norm_delta_seq, act_seq], dim=-1)
        h = F.silu(self.hist_in_norm(self.hist_in(x)))
        c1 = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h1 = h[:, 3:, :] + F.silu(self.norm1(c1))
        c2 = self.conv2(h1.transpose(1, 2)).transpose(1, 2)
        h2 = h1[:, 3:, :] + F.silu(self.norm2(c2))
        return hypersphere_norm(self.sys_proj(h2))

    def encode_h_unit(self, u_raw: torch.Tensor, c_unit: torch.Tensor) -> torch.Tensor:
        x = torch.cat([u_raw, c_unit * self.sys_scale], dim=-1)
        return hypersphere_norm(self.enc_proj(self.enc_trunk(x)))

    def build_phys_state(self, u_raw: torch.Tensor, c_unit: torch.Tensor, h_unit: torch.Tensor) -> torch.Tensor:
        return torch.cat([u_raw, c_unit * self.ctrl_sys_scale, h_unit * self.ctrl_lat_scale], dim=-1)

    def encode_window(
        self, norm_obs_8: torch.Tensor, norm_delta_7: torch.Tensor, act_prev_7: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u_t = torch.cat([norm_obs_8[:, -1], norm_delta_7[:, -1], act_prev_7[:, -1], act_prev_7[:, -2]], dim=-1)
        c_unit = self.encode_history_seq(norm_delta_7, act_prev_7).squeeze(1)
        h_unit = self.encode_h_unit(u_t, c_unit)
        z_phys = self.build_phys_state(u_t, c_unit, h_unit)
        return z_phys, u_t, c_unit, h_unit

    def _forward_drift_feat(self, h_unit: torch.Tensor) -> torch.Tensor:
        d = self.drift_in(h_unit * self.lat_scale)
        return self.drift_norm(self.drift_blk(d))

    def _forward_steer_feat(self, h_unit: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        d = self.steer_in(torch.cat([h_unit * self.lat_scale, a], dim=-1))
        for blk in self.steer_blks:
            d = blk(d)
        return self.steer_norm(d)

    def step_physics(
        self, h_unit: torch.Tensor, a: torch.Tensor, detach_zero_baseline: bool = False, rew_stem_scale: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d_drift = self._forward_drift_feat(h_unit)
        dh_drift = self.delta_drift_head(d_drift) / self.lat_scale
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
        h_next = hypersphere_norm(h_unit + dh_drift + dh_steer)
        d_rew = scale_grad(d_tot, rew_stem_scale) if (not detach_zero_baseline and rew_stem_scale < 1.0) else d_tot
        return h_next, self.rew_head(d_rew), self.cont_head(d_tot).squeeze(-1)

    def decode_kinematics(self, h_unit: torch.Tensor) -> torch.Tensor:
        return self.kin_decoder(h_unit * self.lat_scale)


# =============================================================================
# Module 2: Dual-Branch Multi-Horizon Forecast & Control Critic
# =============================================================================


class DualBranchStationaryCritic(nn.Module):
    """
    Module 2: Houses `100%` of Policy-Dependent Multi-Horizon Return Forecasting & Value Estimation on Stationary `z_t^phys`!
      - Branch A (State Multi-Horizon Return-Forecast Trunk):
          `m_t = SphereNorm(Phi_MH(z_t^phys)) in S^{31} -> V_bar_phi(m_t, H)` (`H ~ LogUniform{1..100}`, `gamma_H = 1 - 1/H`).
          * Zero gradient into Module 1 (`z_t^phys` is detached!).
          * When `share_mh_with_actor=True` (`arm="mh_dag_actor"`), `critic_targ.augment_for_control(z_t^phys)` appends
            `alpha_m * m_t^EMA` into `s_t^ctrl = [z_t^phys, alpha_m * m_t^EMA]` for BOTH `Q_phi` and `pi_theta` via a strict one-way DAG!
      - Branch B (Survival-Completed `{1, 5, 20, 50}` Control Head `Q_phi(s_t^ctrl, a_t)`):
          * Direct Second-Order Taylor Performance-Difference + Affine-Invariant Impulse-Bundling Credit `w_n^*`.
    """

    def __init__(
        self,
        phys_dim: int,
        pd_dim: int,
        act_dim: int,
        mh_dim: int = 32,
        share_mh_with_actor: bool = True,
        hidden_dim: int = 384,
        rate_hidden_dim: int = 256,
        num_blocks: int = 2,
        num_bins: int = 101,
        rate_bins: int = 255,
    ):
        super().__init__()
        self.phys_dim = int(phys_dim)
        self.pd_dim = int(pd_dim)
        self.act_dim = int(act_dim)
        self.mh_dim = int(mh_dim)
        self.share_mh_with_actor = bool(share_mh_with_actor)
        self.mh_scale = math.sqrt(float(mh_dim))
        self.ctrl_mh_scale = math.sqrt(min(24.0, 0.25 * float(pd_dim)))
        self.s_dim = phys_dim + (mh_dim if share_mh_with_actor else 0)

        # Branch A: State Multi-Horizon Return-Forecast Trunk `z_t^phys -> m_t in S^{31} -> V_bar(m_t, H)`
        self.mh_trunk = SimBaTrunk(phys_dim, rate_hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.mh_proj = nn.Linear(rate_hidden_dim, mh_dim)
        nn.init.orthogonal_(self.mh_proj.weight, gain=1.0)
        nn.init.zeros_(self.mh_proj.bias)

        self.h_embed = HorizonFourierEmbed(16)
        self.rate_trunks = nn.ModuleList(
            [SimBaTrunk(mh_dim + 16, rate_hidden_dim, num_blocks=1, sphere_norm=False) for _ in range(2)]
        )
        self.rate_films = nn.ModuleList([nn.Linear(16, rate_hidden_dim * 2) for _ in range(2)])
        self.rate_heads = nn.ModuleList([nn.Linear(rate_hidden_dim, rate_bins) for _ in range(2)])
        for rf, rh in zip(self.rate_films, self.rate_heads):
            nn.init.orthogonal_(rf.weight, gain=0.1)
            nn.init.zeros_(rf.bias)
            nn.init.orthogonal_(rh.weight, gain=0.01)
            nn.init.zeros_(rh.bias)

        # Branch B: Twin Distributional Control Critic `Q_phi(s_t^ctrl, a_t)`
        self.q_trunks = nn.ModuleList(
            [SimBaTrunk(self.s_dim + act_dim, hidden_dim, num_blocks=num_blocks, sphere_norm=False) for _ in range(2)]
        )
        self.q_heads = nn.ModuleList([nn.Linear(hidden_dim, num_bins) for _ in range(2)])
        for qh in self.q_heads:
            nn.init.orthogonal_(qh.weight, gain=0.01)
            nn.init.zeros_(qh.bias)

        # In-distribution pure-latent on-policy rollout value readout `V_lat_phi(c_t, h_t)` (`255`-bin `rate_dist`, `0` `kin_decoder -> critic` OOD shift, `0` Module 1 drift!)
        self.v_lat_trunks = nn.ModuleList(
            [SimBaTrunk(32 + 128, rate_hidden_dim, num_blocks=num_blocks, sphere_norm=False) for _ in range(2)]
        )
        self.v_lat_heads = nn.ModuleList([nn.Linear(rate_hidden_dim, rate_bins) for _ in range(2)])
        for vh in self.v_lat_heads:
            nn.init.orthogonal_(vh.weight, gain=0.01)
            nn.init.zeros_(vh.bias)

        self.register_buffer("gamma2n_vec", torch.tensor([[0.99 ** 2, 0.99 ** 10, 0.99 ** 40, 0.99 ** 100]], dtype=torch.float32))
        self.register_buffer("age_scale_vec", torch.tensor([[0.0, 0.30, 0.70, 1.0]], dtype=torch.float32))
        self.register_buffer("mc_var_vec", torch.tensor([[0.0, 0.03, 0.09, 0.18]], dtype=torch.float32))
        self.register_buffer("bundle_lag_profile", torch.tensor([[1.0, 0.80, 0.35, 0.0]], dtype=torch.float32))
        self.register_buffer("probe_h4", torch.tensor([1.0, 5.0, 20.0, 50.0], dtype=torch.float32))

        self.sens_net = nn.Sequential(
            nn.Linear(self.s_dim + 9, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 2),
        )
        nn.init.zeros_(self.sens_net[-1].weight)
        nn.init.zeros_(self.sens_net[-1].bias)

    @property
    def ctrl_dim(self) -> int:
        return self.s_dim

    def encode_mh_unit(self, z_phys: torch.Tensor) -> torch.Tensor:
        return hypersphere_norm(self.mh_proj(self.mh_trunk(z_phys)))

    def augment_for_control(self, z_phys: torch.Tensor) -> torch.Tensor:
        if not self.share_mh_with_actor:
            return z_phys
        m_unit = self.encode_mh_unit(z_phys)
        return torch.cat([z_phys, m_unit * self.ctrl_mh_scale], dim=-1)

    def forward_rate_from_m(self, m_unit: torch.Tensor, h_val: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c = self.h_embed(h_val)
        x = torch.cat([m_unit * self.mh_scale, c], dim=-1)
        f1, f2 = self.rate_trunks[0](x), self.rate_trunks[1](x)
        g1, b1 = self.rate_films[0](c).chunk(2, dim=-1)
        g2, b2 = self.rate_films[1](c).chunk(2, dim=-1)
        m1 = f1 * (1.0 + 0.5 * torch.tanh(g1)) + 0.5 * b1
        m2 = f2 * (1.0 + 0.5 * torch.tanh(g2)) + 0.5 * b2
        return self.rate_heads[0](m1), self.rate_heads[1](m2)

    def forward_sampled_rate_logits(self, z_phys: torch.Tensor, h_val: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        m_unit = self.encode_mh_unit(z_phys)
        return self.forward_rate_from_m(m_unit, h_val)

    def predict_sampled_return(
        self, z_phys: torch.Tensor, h_val: torch.Tensor, rate_dist: ExactSymExpCategorical
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rl1, rl2 = self.forward_sampled_rate_logits(z_phys, h_val)
        r1, r2 = rate_dist.decode(rl1), rate_dist.decode(rl2)
        return h_val * torch.minimum(r1, r2), (r1 - r2).abs()

    def multi_horizon_lag_sq(
        self, z_phys: torch.Tensor, rate_dist: ExactSymExpCategorical, s_eff: torch.Tensor
    ) -> torch.Tensor:
        B = z_phys.shape[0]
        m_unit = self.encode_mh_unit(z_phys)
        m_rep = m_unit.unsqueeze(1).expand(B, 4, -1).reshape(B * 4, -1)
        h_rep = self.probe_h4.unsqueeze(0).expand(B, 4).reshape(B * 4)
        rl1, rl2 = self.forward_rate_from_m(m_rep, h_rep)
        r1 = rate_dist.decode(rl1).view(B, 4)
        r2 = rate_dist.decode(rl2).view(B, 4)
        rm = 0.5 * (r1 + r2)
        ens_noise = 0.5 * ((r1 - r2).abs()[:, 3:4] + (r1 - r2).abs()[:, :3])
        clean_diff = F.relu((rm[:, 3:4] - rm[:, :3]).abs() - ens_noise)
        gap_50 = (50.0 * clean_diff / torch.clamp(s_eff, min=0.15)).pow(2)
        return torch.clamp(torch.cat([gap_50, torch.zeros((B, 1), dtype=z_phys.dtype, device=z_phys.device)], dim=-1), max=1.50)

    def forward_logits(self, s_ctrl: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([s_ctrl, a], dim=-1)
        return self.q_heads[0](self.q_trunks[0](sa)), self.q_heads[1](self.q_trunks[1](sa))

    def forward_v_lat_logits(self, c_unit: torch.Tensor, h_unit: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = h_unit.shape[:-1]
        x = torch.cat([c_unit * math.sqrt(float(c_unit.shape[-1])), h_unit * math.sqrt(float(h_unit.shape[-1]))], dim=-1)
        xf = x.reshape(-1, x.shape[-1])
        l1 = self.v_lat_heads[0](self.v_lat_trunks[0](xf)).reshape(*orig_shape, -1)
        l2 = self.v_lat_heads[1](self.v_lat_trunks[1](xf)).reshape(*orig_shape, -1)
        return l1, l2

    def predict_v_lat(
        self, c_unit: torch.Tensor, h_unit: torch.Tensor, rate_dist: ExactSymExpCategorical
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        l1, l2 = self.forward_v_lat_logits(c_unit, h_unit)
        r1, r2 = 100.0 * rate_dist.decode(l1), 100.0 * rate_dist.decode(l2)
        return 0.75 * torch.minimum(r1, r2) + 0.25 * 0.5 * (r1 + r2), (r1 - r2).abs()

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

    def compute_taylor_bundle_weights(
        self,
        s_ctrl: torch.Tensor,
        sig_boot_sq: torch.Tensor,
        y_all: torch.Tensor,
        raw_dev_vec: torch.Tensor,
        eff_drag_vec: torch.Tensor,
        ex_dev_vec: torch.Tensor,
        age_norm: torch.Tensor,
        alive_vec: torch.Tensor,
        mh_lag_sq: torch.Tensor,
        rho_bundle: torch.Tensor,
        s_eff: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        inv_s = 1.0 / torch.clamp(s_eff, min=0.05)
        y_1 = y_all[:, 0:1]
        sig_boot = torch.sqrt(sig_boot_sq).unsqueeze(-1)
        signed_diff = (y_all - y_1) * inv_s
        neg_drop = F.relu(-signed_diff)

        rec_trust = torch.exp(-0.25 * ex_dev_vec - 0.35 * age_norm.unsqueeze(-1))
        p_gain = torch.sigmoid((signed_diff - 0.15 * sig_boot) / 0.10).detach() * rec_trust

        pos_gain_50 = F.relu(signed_diff[:, 3:4] - signed_diff[:, :3])
        pos_lag_sq = torch.cat([pos_gain_50.pow(2) * rec_trust[:, 3:4], torch.zeros_like(y_1)], dim=-1)
        bundle_sq = 1.65 * rho_bundle.pow(2) * self.bundle_lag_profile.to(dtype=s_ctrl.dtype)
        lag_sq = torch.clamp(torch.maximum(torch.maximum(mh_lag_sq, pos_lag_sq), bundle_sq), max=2.30)

        rho_col = rho_bundle.view(1, 1).expand(s_ctrl.shape[0], 1)
        feat = torch.cat([torch.log1p(lag_sq.detach()), torch.log1p(eff_drag_vec), rho_col], dim=-1)
        ab = self.sens_net(torch.cat([s_ctrl.detach(), feat], dim=-1))
        kappa_drag = 0.55 * torch.exp(0.7 * torch.tanh(ab[:, 0:1]))
        beta_age = 0.85 * torch.exp(0.7 * torch.tanh(ab[:, 1:2]))

        boot_err = self.gamma2n_vec.to(dtype=s_ctrl.dtype) * alive_vec * sig_boot_sq.unsqueeze(-1) + self.mc_var_vec.to(
            dtype=s_ctrl.dtype
        )
        bundle_relax = 1.0 - 0.72 * rho_bundle * alive_vec
        drag_cap = 1.40 if getattr(self, "pessimistic_mode", False) else 3.00
        taylor_drag = torch.clamp((1.0 - p_gain) * bundle_relax * kappa_drag * eff_drag_vec + p_gain * 0.12 * ex_dev_vec, max=drag_cap)
        crash_err = (1.0 - alive_vec) * 2.50 * neg_drop.detach() * raw_dev_vec
        age_err = beta_age * (1.0 - 0.80 * p_gain) * age_norm.unsqueeze(-1) * self.age_scale_vec.to(dtype=s_ctrl.dtype)

        tot_err = boot_err.detach() + taylor_drag + crash_err.detach() + age_err + lag_sq.detach()
        inv_err = 1.0 / (tot_err + 0.08)
        w_h = inv_err / torch.sum(inv_err, dim=-1, keepdim=True)
        return w_h, lag_sq[:, 0].detach()


# =============================================================================
# Fast TorchScript CPU Evaluator & Runtime Deliberative Evaluator
# =============================================================================


class FastCPUPMCCStationaryEvalActor(EvalActor):
    def __init__(
        self,
        enc_targ: StationaryCausalWorldEncoder,
        critic_targ: DualBranchStationaryCritic,
        actor_ema: AntitheticCausalActor,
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
        crit_cpu = copy.deepcopy(critic_targ).cpu().eval()
        act_cpu = copy.deepcopy(actor_ema).cpu().eval()

        class _FusedStep(nn.Module):
            def __init__(self, e: StationaryCausalWorldEncoder, c: DualBranchStationaryCritic, a: AntitheticCausalActor):
                super().__init__()
                self.e = e
                self.c = c
                self.a = a

            def forward(self, no8: torch.Tensor, nd7: torch.Tensor, ha7: torch.Tensor) -> torch.Tensor:
                z_phys, u_t, _, _ = self.e.encode_window(no8, nd7, ha7)
                s_ctrl = self.c.augment_for_control(z_phys)
                mu, _ = self.a(s_ctrl, u_t)
                return torch.tanh(mu)

        with torch.no_grad():
            d_no8 = torch.zeros((1, self.W, self.obs_dim), dtype=torch.float32)
            d_nd7 = torch.zeros((1, self.W - 1, self.obs_dim), dtype=torch.float32)
            d_ha7 = torch.zeros((1, self.W - 1, self.act_dim), dtype=torch.float32)
            self.traced = torch.jit.trace(_FusedStep(enc_cpu, crit_cpu, act_cpu), (d_no8, d_nd7, d_ha7))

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


class PMCCStationaryEvalActor(EvalActor):
    def __init__(
        self,
        enc_targ: StationaryCausalWorldEncoder,
        actor_ema: AntitheticCausalActor,
        critic_targ: DualBranchStationaryCritic,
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
        self.last_s_ctrl: Optional[torch.Tensor] = None

    def reset_episode(self) -> None:
        self._hist_obs.fill(0.0)
        self._hist_act.fill(0.0)
        self._has_obs = False
        self.last_h_scaled = None

    def _deliberate(self, s_t: torch.Tensor, c_unit: torch.Tensor, h_unit: torch.Tensor, ap1: torch.Tensor, a_init: torch.Tensor) -> torch.Tensor:
        s_eff_t = torch.tensor(self.s_eff_val, dtype=torch.float32, device=self.device)
        h_mem_key = h_unit * self.enc.lat_scale
        with torch.no_grad():
            q_base = self.critic.evaluate(s_t, a_init, self.val_dist, s_eff_t)["q_min"]
            mem_r0, mem_ga, mem_ab, mem_gate = (
                self.memory.query_local_linear(h_mem_key, self.s_eff_val)
                if self.memory.size >= 16
                else (
                    torch.zeros((1,), device=self.device),
                    torch.zeros((1, self.act_dim), device=self.device),
                    a_init,
                    torch.zeros((1,), device=self.device),
                )
            )

        leaf_p = list(self.critic.parameters()) + list(self.enc.parameters()) + list(self.actor.parameters())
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
                kin1 = self.enc.decode_kinematics(h1)
                u1 = torch.cat([kin1, ac.unsqueeze(0).expand(M, -1, -1), ap1.unsqueeze(0).expand(M, -1, -1)], dim=-1)
                zp1 = self.enc.build_phys_state(u1, c_unit.unsqueeze(0).expand(M, -1, -1), h1).reshape(M, -1)
                s1 = self.critic.augment_for_control(zp1)
                mu1, _ = self.actor(s1, u1.reshape(M, -1))
                v1 = self.critic.evaluate(s1, torch.tanh(mu1), self.val_dist, s_eff_t)["q_actor"].view(M, 1)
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
            z_phys, u_t, c_unit, h_unit = self.enc.encode_window(no8_t, nd7_t, ha7_t)
            s_t = self.critic.augment_for_control(z_phys)
            a_out = self.actor.act_deterministic(s_t, u_t)

            if self.use_sys2:
                s_eff_t = torch.tensor(self.s_eff_val, dtype=torch.float32, device=self.device)
                ev_q = self.critic.evaluate(s_t, a_out, self.val_dist, s_eff_t)
                sig = float((ev_q["ens_std"][0] / max(self.s_eff_val, 0.25)).item())
                self._sig_hist.append(sig)
                self._sig_hist = self._sig_hist[-256:]
                if self.memory.size >= 16 and len(self._sig_hist) >= 8 and sig > max(
                    float(np.quantile(self._sig_hist[:-1], 0.88)),
                    float(np.mean(self._sig_hist[:-1]) + 1.0 * np.std(self._sig_hist[:-1])),
                ):
                    self.sys2_calls += 1
                    a_out = self._deliberate(s_t, c_unit, h_unit, ha7_t[:, -1], a_out)
            if self.record_h:
                self.last_h_scaled = (h_unit[0] * self.enc.lat_scale).detach().cpu().numpy().copy()
                self.last_s_ctrl = s_t.detach().clone()

        a_np = np.clip(a_out[0].detach().cpu().numpy().astype(np.float32), -1.0, 1.0)
        self._hist_act[:-1] = self._hist_act[1:]
        self._hist_act[-1] = a_np
        return a_np


@torch.no_grad()
def probe_pmcc_stationary_horizon_and_steerability(
    task_id: str,
    enc_targ: StationaryCausalWorldEncoder,
    critic_targ: DualBranchStationaryCritic,
    actor_ema: AntitheticCausalActor,
    rate_dist: ExactSymExpCategorical,
    obs_rms: RunningMeanStd,
    delta_rms: ZeroCenteredRMS,
    device: torch.device,
    num_episodes: int = 8,
) -> Dict[str, Any]:
    env = make_env(task_id, seed=555_001)
    act_dim = int(env.action_space.shape[0])
    W = 8
    obs_mean = obs_rms.mean.astype(np.float32)
    obs_inv_std = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).astype(np.float32)
    delta_inv = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).astype(np.float32)
    rng = np.random.default_rng(20261216)

    all_zp, all_h, all_c, all_m, all_a = [], [], [], [], []
    mc_targets: Dict[int, List[float]] = {h: [] for h in PROBE_HORIZONS}

    for ep in range(num_episodes):
        o, _ = env.reset(seed=555_001 + ep * 137)
        hist_o = np.repeat(o[None, :].astype(np.float32), W, axis=0)
        hist_a = np.zeros((W - 1, act_dim), dtype=np.float32)
        ep_zp, ep_h, ep_c, ep_m, ep_a, ep_r, ep_term = [], [], [], [], [], [], []
        done = False
        while not done:
            no8 = np.clip((hist_o - obs_mean) * obs_inv_std, -10.0, 10.0)
            nd7 = np.clip((hist_o[1:] - hist_o[:-1]) * delta_inv, -5.0, 5.0)
            zpt, ut, ct, ht = enc_targ.encode_window(
                torch.as_tensor(no8, dtype=torch.float32, device=device).unsqueeze(0),
                torch.as_tensor(nd7, dtype=torch.float32, device=device).unsqueeze(0),
                torch.as_tensor(hist_a, dtype=torch.float32, device=device).unsqueeze(0),
            )
            mt = critic_targ.encode_mh_unit(zpt)
            st = critic_targ.augment_for_control(zpt)
            a_det = actor_ema.act_deterministic(st, ut)[0].cpu().numpy()
            a_exec = np.clip(a_det + (0.20 if (len(ep_r) % 3 == 0) else 0.0) * rng.standard_normal(act_dim).astype(np.float32), -1.0, 1.0)
            no_next, r, term, trunc, _ = env.step(a_exec)
            ep_zp.append(zpt[0].cpu().numpy())
            ep_h.append(ht[0].cpu().numpy())
            ep_c.append(ct[0].cpu().numpy())
            ep_m.append(mt[0].cpu().numpy())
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
            all_zp.append(ep_zp[t])
            all_h.append(ep_h[t])
            all_c.append(ep_c[t])
            all_m.append(ep_m[t])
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

    ZP_np = np.stack(all_zp, axis=0)
    H_np = np.stack(all_h, axis=0)
    C_np = np.stack(all_c, axis=0)
    M_np = np.stack(all_m, axis=0)
    A_np = np.stack(all_a, axis=0)

    def _calc_erank(X: np.ndarray) -> Tuple[float, float]:
        Xc = X - X.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(Xc, compute_uv=False)
        p = (sv ** 2) / (np.sum(sv ** 2) + 1e-12)
        er = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
        return round(er, 2), round(100.0 * er / float(X.shape[1]), 2)

    h_erank, h_erank_pct = _calc_erank(H_np)
    c_erank, c_erank_pct = _calc_erank(C_np)
    m_erank, m_erank_pct = _calc_erank(M_np)

    ZP_t = torch.as_tensor(ZP_np, dtype=torch.float32, device=device)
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

    m_probe = critic_targ.encode_mh_unit(ZP_t)
    per_h, preds = {}, {}
    for h in PROBE_HORIZONS:
        hv = torch.full((N,), float(h), dtype=torch.float32, device=device)
        rl1, rl2 = critic_targ.forward_rate_from_m(m_probe, hv)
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
        "mh_forecast_erank": m_erank,
        "mh_forecast_erank_pct": m_erank_pct,
        "cf_action_steer_disp": round(cf_steer_disp, 4),
        "passive_drift_disp": round(drift_disp, 4),
        "action_steer_to_drift_ratio": round(steer_ratio, 4),
    }


# =============================================================================
# Main PMCC-Stationary CUDAGraph Learner
# =============================================================================


def train_pmcc_stationary(
    task_id: str,
    seed: int = 0,
    cfg: PMCCStationaryConfig = PMCCStationaryConfig(),
    max_steps_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_result: bool = True,
    save_ckpt_dir: Optional[Path] = None,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    if cfg.arm not in VALID_STATIONARY_ARMS:
        raise ValueError(f"Unknown arm={cfg.arm!r}. Valid: {VALID_STATIONARY_ARMS}")
    share_mh = cfg.arm != "pure_stationary"
    pessimistic_risk = cfg.arm == "mh_dag_pessimistic"
    use_latent_v_mve = cfg.arm == "mh_dag_latv"
    use_fine_255 = cfg.arm in ("mh_dag_255", "mh_dag_notaylorfloor_255", "mh_dag_valhint_255", "mh_dag_final", "mh_dag_255_cal", "mh_dag_255_normcap")
    is_final_arm = cfg.arm == "mh_dag_final"
    is_normcap_arm = cfg.arm == "mh_dag_255_normcap"
    rew_stem_sc = 0.30 if cfg.arm == "mh_dag_255_cal" else (0.60 if is_normcap_arm else 1.00)
    eff_actor_ema_tau = 0.0025 if is_normcap_arm else cfg.actor_ema_tau
    no_taylor_floor = cfg.arm in ("mh_dag_notaylorfloor_255", "mh_dag_valhint_255")
    use_tiny_val_hint = cfg.arm == "mh_dag_valhint_255"
    eff_log_std_max = 0.65 if pessimistic_risk else cfg.log_std_max
    eff_num_bins = 255 if use_fine_255 else cfg.num_bins
    eff_vmin = -13.0 if use_fine_255 else cfg.vmin_symlog
    eff_vmax = 13.0 if use_fine_255 else cfg.vmax_symlog
    eff_atom_scale = 0.03 if use_fine_255 else cfg.atom_scale
    eff_rew_smooth = cfg.target_smooth_eps if is_final_arm else 0.0
    eff_rew_weight = 0.50 if is_final_arm else 1.00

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

    rew_dist = ExactSymExpCategorical(eff_num_bins, eff_vmin, eff_vmax, eff_rew_smooth, atom_scale=eff_atom_scale).to(device)
    val_dist = ExactSymExpCategorical(eff_num_bins, eff_vmin, eff_vmax, cfg.target_smooth_eps, atom_scale=eff_atom_scale).to(device)
    rate_dist = ExactSymExpCategorical(cfg.rate_bins, -cfg.rate_symlog_max, cfg.rate_symlog_max, cfg.target_smooth_eps, atom_scale=cfg.rate_atom_scale).to(device)

    encoder = StationaryCausalWorldEncoder(
        obs_dim, act_dim, pd_dim, cfg.sys_dim, cfg.latent_dim, cfg.hist_hidden_dim,
        cfg.enc_hidden_dim, cfg.dyn_hidden_dim, cfg.ensemble_size, cfg.num_blocks, eff_num_bins
    ).to(device)
    enc_targ = copy.deepcopy(encoder).to(device).requires_grad_(False)

    critic = DualBranchStationaryCritic(
        encoder.phys_dim, pd_dim, act_dim, cfg.mh_dim, share_mh,
        cfg.control_hidden_dim, cfg.dyn_hidden_dim, cfg.num_blocks, eff_num_bins, cfg.rate_bins
    ).to(device)
    critic.pessimistic_mode = pessimistic_risk
    critic_targ = copy.deepcopy(critic).to(device).requires_grad_(False)
    s_dim = critic.ctrl_dim

    actor = AntitheticCausalActor(
        s_dim, pd_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.log_std_min, eff_log_std_max
    ).to(device)
    actor_ema = copy.deepcopy(actor).to(device).requires_grad_(False)

    memory = LiveEpisodicSurpriseMemory(cfg.latent_dim, act_dim, cap=cfg.mem_capacity, k_mem=cfg.k_mem).to(device)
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

    buffer = AMHCTrajectoryBuffer(N_envs, (budget_steps // N_envs) + 1024, obs_dim, act_dim, cfg.gamma, 50, cfg.recent_window_per_env, device)

    M, K_phys = cfg.ensemble_size, cfg.phys_horizon
    idx05 = max(0, int(0.05 * (B - 1)))
    idx50 = B // 2
    idx95 = min(B - 1, int(0.95 * (B - 1)))
    idx99 = min(B - 1, int(0.99 * (B - 1)))

    ret_scale_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    q05_ema = torch.tensor(0.0, dtype=torch.float32, device=device)
    q95_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    rho_bundle_ema = torch.tensor(0.0, dtype=torch.float32, device=device)
    dev_step_ema = torch.tensor(0.15, dtype=torch.float32, device=device)
    ema_decay = torch.tensor(0.0, dtype=torch.float32, device=device)
    diag_buf = torch.zeros((18,), dtype=torch.float32, device=device)

    def encode_targ_windows(b_obs: torch.Tensor, b_act_prev7: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        no8 = norm_obs_torch(b_obs)
        nd7 = norm_delta_torch(b_obs[:, 1:] - b_obs[:, :-1])
        return enc_targ.encode_window(no8, nd7, b_act_prev7)

    def eval_3step_direct_q_mve(
        h0_unit_2b: torch.Tensor,
        c0_unit_2b: torch.Tensor,
        a0_2b: torch.Tensor,
        ap1_2b: torch.Tensor,
        s_eff_cur: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Differentiable On-Policy 3-Step Direct-Q MVE With One-Way Multi-Horizon Forecast Propagation:
          `h_k -> kin_k -> u_k -> z_phys_k -> s_ctrl_k = critic_targ.augment_for_control(z_phys_k) -> mu_k = actor_ema(s_ctrl_k, u_k) -> critic(s_ctrl_k, tanh(mu_k))`
          - Fully differentiable through BOTH `tanh(mu_k)` (`0` `@torch.no_grad()`!) and `m_k^EMA(z_phys_k)`!
          - `0.000` gradient into Module 1 or Module 2 weights (`frozen_for_actor` has `requires_grad=False`)!
        """
        N_in = a0_2b.shape[0]
        h0_ens = h0_unit_2b.unsqueeze(0).expand(M, -1, -1)
        c0_ens = c0_unit_2b.unsqueeze(0).expand(M, -1, -1)
        a0_ens = a0_2b.unsqueeze(0).expand(M, -1, -1)
        ap1_ens = ap1_2b.unsqueeze(0).expand(M, -1, -1)

        # Step 1
        h1, r0_log, c0_log = encoder.step_physics(h0_ens, a0_ens, detach_zero_baseline=True)
        r0, cont0 = rew_dist.decode(r0_log), torch.sigmoid(c0_log)
        h1_in = scale_grad(h1, 0.85)
        kin1 = encoder.decode_kinematics(h1_in)
        u1 = torch.cat([kin1, a0_ens, ap1_ens], dim=-1)
        zp1_f = encoder.build_phys_state(u1, c0_ens, h1_in).reshape(M * N_in, -1)
        u1_f = u1.reshape(M * N_in, -1)
        s1_f = critic_targ.augment_for_control(zp1_f)
        mu1, _ = actor_ema(s1_f, u1_f)
        a1_f = torch.tanh(mu1)
        if use_latent_v_mve:
            v1, vd1 = critic.predict_v_lat(c0_ens, h1, rate_dist)
        else:
            ev1 = critic.evaluate(s1_f, a1_f, val_dist, s_eff_cur)
            v1 = ev1["q_actor"].view(M, N_in)
            vd1 = ev1["ens_std"].view(M, N_in)
        disc1 = cfg.gamma * cont0
        g1 = r0 + disc1 * v1

        # Step 2
        a1_ens = a1_f.view(M, N_in, act_dim)
        h2, r1_log, c1_log = encoder.step_physics(h1_in, a1_ens, detach_zero_baseline=True)
        r1 = rew_dist.decode(r1_log)
        disc2 = disc1 * (cfg.gamma * torch.sigmoid(c1_log))
        h2_in = scale_grad(h2, 0.85)
        kin2 = encoder.decode_kinematics(h2_in)
        u2 = torch.cat([kin2, a1_ens, a0_ens], dim=-1)
        zp2_f = encoder.build_phys_state(u2, c0_ens, h2_in).reshape(M * N_in, -1)
        u2_f = u2.reshape(M * N_in, -1)
        s2_f = critic_targ.augment_for_control(zp2_f)
        mu2, _ = actor_ema(s2_f, u2_f)
        a2_f = torch.tanh(mu2)
        if use_latent_v_mve:
            v2, vd2 = critic.predict_v_lat(c0_ens, h2, rate_dist)
        else:
            ev2 = critic.evaluate(s2_f, a2_f, val_dist, s_eff_cur)
            v2 = ev2["q_actor"].view(M, N_in)
            vd2 = ev2["ens_std"].view(M, N_in)
        g2 = r0 + disc1 * r1 + disc2 * v2

        # Step 3
        a2_ens = a2_f.view(M, N_in, act_dim)
        h3, r2_log, c2_log = encoder.step_physics(h2_in, a2_ens, detach_zero_baseline=True)
        r2 = rew_dist.decode(r2_log)
        disc3 = disc2 * (cfg.gamma * torch.sigmoid(c2_log))
        if use_latent_v_mve:
            v3, vd3 = critic.predict_v_lat(c0_ens, h3, rate_dist)
        else:
            h3_in = scale_grad(h3, 0.85)
            kin3 = encoder.decode_kinematics(h3_in)
            u3 = torch.cat([kin3, a2_ens, a1_ens], dim=-1)
            zp3_f = encoder.build_phys_state(u3, c0_ens, h3_in).reshape(M * N_in, -1)
            u3_f = u3.reshape(M * N_in, -1)
            s3_f = critic_targ.augment_for_control(zp3_f)
            mu3, _ = actor_ema(s3_f, u3_f)
            a3_f = torch.tanh(mu3)
            ev3 = critic.evaluate(s3_f, a3_f, val_dist, s_eff_cur)
            v3 = ev3["q_actor"].view(M, N_in)
            vd3 = ev3["ens_std"].view(M, N_in)
        g3 = r0 + disc1 * r1 + disc2 * r2 + disc3 * v3

        g_ens = 0.35 * g1 + 0.35 * g2 + 0.30 * g3
        vd_mean = (0.35 * disc1 * vd1 + 0.35 * disc2 * vd2 + 0.30 * disc3 * vd3).mean(dim=0)
        q_phys_mean = g_ens.mean(dim=0)
        inv_s = 1.0 / torch.clamp(s_eff_cur, min=0.05)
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

            # Online Module 1 encoding (100% policy-invariant!)
            c_seq_on = encoder.encode_history_seq(norm_seq_d, seq_act)
            c_0_on = c_seq_on[:, 0]
            h_0_on = encoder.encode_h_unit(u_0, c_0_on)

            with torch.no_grad():
                s_eff_cur = torch.clamp(ret_scale_ema, min=0.05)

                # Stationary EMA physics state `z_0_phys` -> One-way DAG control state `s_0_ctrl`
                c_seq_targ = enc_targ.encode_history_seq(norm_seq_d, seq_act)
                c_0_targ = c_seq_targ[:, 0]
                h_0_targ = enc_targ.encode_h_unit(u_0, c_0_targ)
                z_0_phys = enc_targ.build_phys_state(u_0, c_0_targ, h_0_targ)
                s_0_ctrl = critic_targ.augment_for_control(z_0_phys)

                o_fut = norm_seq_o[:, W : W + K_phys]
                d_fut = norm_seq_d[:, W - 1 : W - 1 + K_phys]
                u_fut = torch.cat([o_fut, d_fut, seq_act[:, W - 1 : W - 1 + K_phys], seq_act[:, W - 2 : W - 2 + K_phys]], dim=-1)
                h_fut_targ = enc_targ.encode_h_unit(u_fut, c_seq_targ[:, 1:])

                # Stationary physics states for Module 2's Sampled-Horizon State-Forecast Trunk (`0.0` grad into Module 1!)
                zph_0, _, _, _ = encode_targ_windows(h_batch["seq_obs"][:, :W], h_batch["seq_act"][:, : W - 1])
                zpb_rate, _, _, _ = encode_targ_windows(
                    torch.cat([ps["bobs"], pl["bobs"]], dim=0), torch.cat([ps["bact"], pl["bact"]], dim=0)
                )
                hb_hor = torch.cat([ps["h_f"], pl["h_f"]], dim=0)
                ub_rate, _ = critic_targ.predict_sampled_return(zpb_rate, hb_hor, rate_dist)
                ub_rs, ub_rl = ub_rate.chunk(2, dim=0)
                rate_tgt_both = torch.cat(
                    [(ps["r_sum"] + ps["boot_disc"] * ub_rs) / ps["h_f"], (pl["r_sum"] + pl["boot_disc"] * ub_rl) / pl["h_f"]],
                    dim=0,
                )

                # Also anchor long-horizon `H = 100` forecast to live on-policy `Q(s_0, pi(s_0)) / 100` so `m_t` tracks live policy value!
                pi_ema_0 = actor_ema.act_deterministic(s_0_ctrl, u_0)
                q_onpol_0 = critic_targ.evaluate(s_0_ctrl, pi_ema_0, val_dist, s_eff_cur)["q_min"]
                p_onpol_rate = rate_dist.encode(q_onpol_0 / 100.0)
                p_rate_all = rate_dist.encode(torch.cat([rate_tgt_both, q_onpol_0 / 100.0], dim=0))
                h_rate_all = torch.cat([hb_hor, torch.full((B,), 100.0, dtype=torch.float32, device=device)], dim=0)

                # Survival-Completed `{1, 5, 20, 50}` Control Targets `Y^{(n)}`
                zp_boot_1 = enc_targ.build_phys_state(u_fut[:, 0], c_seq_targ[:, 1], h_fut_targ[:, 0])
                u_boot_1 = u_fut[:, 0]
                zp_boot_rest, u_boot_rest, _, _ = encode_targ_windows(
                    torch.cat([h5["bobs"], h20["bobs"], h50["bobs"]], dim=0),
                    torch.cat([h5["bact"], h20["bact"], h50["bact"]], dim=0),
                )
                zp_boot_all = torch.cat([zp_boot_1, zp_boot_rest], dim=0)
                s_boot_all = critic_targ.augment_for_control(zp_boot_all)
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

                # Affine-Invariant (`r -> a*r + b`) Temporal Impulse-Bundling Ratio `B_impulse`:
                # Equals `1.0..2.5` on ALL dense AND sparse-zone tasks (`HalfCheetah`, `Drawer`, `CartPole-Sparse` -> `rho_bundle == 0.0`),
                # and equals `~35.0` on bundled delayed credit (`Hopper-Delayed50` -> `rho_bundle == 1.0`)!
                r_1_b = batch["r_1"]
                r1_sort, _ = torch.sort(r_1_b)
                r_med = r1_sort[idx50]
                eff_len50 = (1.0 - h50["disc"]) / max(1.0 - cfg.gamma, 1e-6)
                r_bar_50 = h50["r"] / torch.clamp(eff_len50, min=1.0)
                d1_sort, _ = torch.sort((r_1_b - r_med).abs())
                d50_sort, _ = torch.sort(((r_bar_50 - r_med).abs() * h50["alive"]))
                b_impulse = d1_sort[idx99] / torch.clamp(d50_sort[idx99], min=1e-4)
                batch_bundle = torch.where(
                    d50_sort[idx99] > 1e-4,
                    torch.clamp((b_impulse - 6.0) / 12.0, 0.0, 1.0),
                    rho_bundle_ema,
                )
                rho_bundle_ema.mul_(ema_decay).add_((1.0 - ema_decay) * batch_bundle)

                # Epistemic Risk Coefficient `beta_risk(s_0)`:
                # `mh_dag_pessimistic` enforces strictly positive epistemic pessimism `+beta_unc` (`+0.15`, never `< 0`),
                # preventing negative-risk contact-collision seeking on `mw_peg_insert` and takeoff lunges on `humanoid`!
                q_sorted, _ = torch.sort(q_onpol_0)
                q05_ema.mul_(ema_decay).add_((1.0 - ema_decay) * q_sorted[idx05])
                q95_ema.mul_(ema_decay).add_((1.0 - ema_decay) * q_sorted[idx95])
                if pessimistic_risk:
                    beta_risk_vec = torch.full_like(q_onpol_0, cfg.beta_unc)
                elif use_latent_v_mve or is_final_arm:
                    q_span = q95_ema - q05_ema
                    q_down = torch.where(
                        q_span > 1e-3,
                        torch.clamp((q_onpol_0 - q05_ema) / torch.clamp(q_span, min=1e-3), 0.0, 1.0),
                        torch.zeros_like(q_onpol_0),
                    )
                    # Strictly non-negative affine-invariant Quantile VaR `[+0.0375, +0.165]` (never `< 0` collision-seeking!)
                    beta_risk_vec = cfg.beta_unc * (0.25 + 0.85 * q_down)
                else:
                    q_span = q95_ema - q05_ema
                    q_down = torch.where(
                        q_span > 1e-3,
                        torch.clamp((q_onpol_0 - q05_ema) / torch.clamp(q_span, min=1e-3), 0.0, 1.0),
                        torch.zeros_like(q_onpol_0),
                    )
                    beta_risk_vec = cfg.beta_unc * (1.30 * q_down - 0.30)

                age_norm = batch["age_env_steps"] / 30_000.0
                raw_dev_vec = torch.stack([torch.zeros_like(age_norm), h5["dev"], h20["dev"], h50["dev"]], dim=1)
                dev_step_ema.mul_(ema_decay).add_((1.0 - ema_decay) * (h5["dev"] / 4.0).mean())
                if no_taylor_floor:
                    eff_drag_vec = 0.45 * raw_dev_vec
                else:
                    eff_drag_vec = 0.50 * raw_dev_vec + 0.08 * (raw_dev_vec / torch.clamp(dev_step_ema, min=0.015))
                ex_d5 = 2.0 * F.relu(h5["dev"] / 4.0 - 1.15 * dev_step_ema)
                ex_d20 = math.sqrt(19.0) * F.relu(h20["dev"] / 19.0 - 1.15 * dev_step_ema)
                ex_d50 = 7.0 * F.relu(h50["dev"] / 49.0 - 1.15 * dev_step_ema)
                ex_dev_vec = torch.stack([torch.zeros_like(age_norm), ex_d5, ex_d20, ex_d50], dim=1)
                alive_vec = torch.stack([batch["alive_1"], h5["alive"], h20["alive"], h50["alive"]], dim=1)
                mh_lag_sq = critic_targ.multi_horizon_lag_sq(z_0_phys, rate_dist, s_eff_cur)
                near_onpol_w = torch.exp(-1.0 * ex_d20 - 0.8 * age_norm)

            # =========================================================================
            # 1. Module 2 Update: Multi-Horizon Forecast Trunk `m_t` + Control Critic `Q_phi` (`0.0` grad into Module 1!)
            # =========================================================================
            ev_q0 = critic.evaluate(s_0_ctrl, a_0, val_dist, s_eff_cur)
            sig_boot_sq = torch.clamp(0.20 * ev_q0["dist_var"].detach() + 0.5 * ev_q0["ens_var"].detach() + 0.12, 0.12, 25.0)
            w_traj, b1_sq_v = critic.compute_taylor_bundle_weights(
                s_0_ctrl, sig_boot_sq, y_all, raw_dev_vec, eff_drag_vec, ex_dev_vec,
                age_norm, alive_vec, mh_lag_sq, rho_bundle_ema, s_eff_cur
            )
            with torch.no_grad():
                w_d = w_traj.detach()
                p_ctrl_mix = torch.sum(w_d.unsqueeze(-1) * p_tgt_spec, dim=1)

            ce_ctrl = val_dist.ce_from_probs(ev_q0["l1"], p_ctrl_mix) + val_dist.ce_from_probs(ev_q0["l2"], p_ctrl_mix)

            m_all = critic.encode_mh_unit(torch.cat([zph_0, zph_0, z_0_phys], dim=0))
            rl1_b, rl2_b = critic.forward_rate_from_m(m_all, h_rate_all)
            ce_sampled_rate = rate_dist.ce_from_probs(rl1_b, p_rate_all) + rate_dist.ce_from_probs(rl2_b, p_rate_all)
            mh_iso_loss = off_diag_corr_loss(m_all[:B])

            y_mix_w = torch.sum(w_traj * y_all, dim=-1)
            y_ref_on = torch.where(y_50 >= y_1, y_50, 0.5 * (y_1 + y_5))
            sens_loss = (near_onpol_w * ((y_mix_w - y_ref_on) / s_eff_cur).pow(2)).sum() / (near_onpol_w.sum() + 1e-6)

            if use_latent_v_mve:
                vl1_lat, vl2_lat = critic.forward_v_lat_logits(c_0_targ, h_0_targ)
                ce_v_lat = rate_dist.ce_from_probs(vl1_lat, p_onpol_rate) + rate_dist.ce_from_probs(vl2_lat, p_onpol_rate)
            else:
                ce_v_lat = torch.zeros((), dtype=torch.float32, device=device)

            crit_loss = ce_ctrl + cfg.aux_rate_weight * ce_sampled_rate + 0.50 * ce_v_lat + 0.15 * sens_loss + cfg.iso_reg_weight * mh_iso_loss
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
            # 2. Module 1 Update: 100% Policy-Invariant Action-Conditioned World Dynamics (`0.0` Policy Drift!)
            # =========================================================================
            m1 = valid_phys[:, 0] * (1.0 - fut_term[:, 0])
            m1_sum = m1.sum() + 1e-6
            pred_d1 = encoder.sys_accel_head(torch.cat([c_0_on, o_0.detach(), d_0, a_0], dim=-1))
            sys_id_loss = (F.smooth_l1_loss(pred_d1, d_fut[:, 0], reduction="none").mean(dim=-1) * m1).sum() / m1_sum

            kin_loss = F.smooth_l1_loss(encoder.decode_kinematics(h_0_on), torch.cat([o_0, d_0], dim=-1))
            lat_loss = torch.zeros((), dtype=torch.float32, device=device)
            rew_loss = torch.zeros((), dtype=torch.float32, device=device)
            cont_loss = torch.zeros((), dtype=torch.float32, device=device)
            h_curr = h_0_on.unsqueeze(0).expand(M, -1, -1)
            alive_mask = torch.ones((B,), dtype=torch.float32, device=device)
            step_norm = 0.0
            for k in range(K_phys):
                sw = 0.9 ** k
                step_norm += sw
                mask_k = valid_phys[:, k] * alive_mask
                msum = mask_k.sum() + 1e-6
                ak_ens = seq_act[:, (W - 1) + k].unsqueeze(0).expand(M, -1, -1)
                h_next, r_logits, c_logits = encoder.step_physics(h_curr, ak_ens, detach_zero_baseline=False, rew_stem_scale=rew_stem_sc)
                ce_r = -torch.sum(rew_dist.encode(fut_rew[:, k]).unsqueeze(0) * F.log_softmax(r_logits, dim=-1), dim=-1)
                rew_loss = rew_loss + sw * (ce_r * mask_k.unsqueeze(0)).sum() / (M * msum)
                bce_c = F.binary_cross_entropy_with_logits(c_logits, (1.0 - fut_term[:, k]).unsqueeze(0).expand(M, -1), reduction="none")
                cont_loss = cont_loss + sw * (bce_c * mask_k.unsqueeze(0)).sum() / (M * msum)
                nt_mask = mask_k * (1.0 - fut_term[:, k])
                nt_sum = nt_mask.sum() + 1e-6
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
            inv_l0 = encoder.inv_net(torch.cat([h_0_on, h_fut_targ[:, 0] - h_0_on, encoder.k_eye3[0].expand(B, -1)], dim=-1)).view(B, act_dim, 65)
            inv_l1 = encoder.inv_net(torch.cat([h_0_on, h_fut_targ[:, 1] - h_0_on, encoder.k_eye3[1].expand(B, -1)], dim=-1)).view(B, act_dim, 65)
            inv_l2 = encoder.inv_net(torch.cat([h_0_on, h_fut_targ[:, 2] - h_0_on, encoder.k_eye3[2].expand(B, -1)], dim=-1)).view(B, act_dim, 65)
            loss_inv = (
                encoder.act_inv_dist.loss_masked(inv_l0, a_0, m1)
                + 0.7 * encoder.act_inv_dist.loss_masked(inv_l1, a_0, m2)
                + 0.5 * encoder.act_inv_dist.loss_masked(inv_l2, a_0, m3)
            ) / 2.2

            iso_loss = off_diag_corr_loss(c_0_on) + 0.45 * off_diag_corr_loss(h_0_on)
            if use_tiny_val_hint:
                z_hint = encoder.build_phys_state(u_0, c_0_on.detach(), scale_grad(h_0_on, 0.06))
                for p in critic_targ.parameters():
                    p.requires_grad_(False)
                rl1_h, rl2_h = critic_targ.forward_sampled_rate_logits(z_hint, torch.full((B,), 100.0, dtype=torch.float32, device=device))
                val_hint_loss = 0.25 * (rate_dist.ce_from_probs(rl1_h, p_onpol_rate) + rate_dist.ce_from_probs(rl2_h, p_onpol_rate))
            else:
                val_hint_loss = torch.zeros((), dtype=torch.float32, device=device)

            enc_total_loss = (
                1.6 * (kin_loss / (1.0 + step_norm))
                + 0.8 * sys_id_loss
                + 1.5 * (lat_loss / step_norm)
                + eff_rew_weight * (rew_loss / step_norm)
                + 0.5 * (cont_loss / step_norm)
                + 0.15 * loss_inv
                + val_hint_loss
                + cfg.iso_reg_weight * iso_loss
            )
            enc_opt.zero_grad(set_to_none=False)
            enc_total_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    e_gn_t = _grad_norm_tensor(stem_params)
            if is_normcap_arm:
                nn.utils.clip_grad_norm_(stem_params, 2.50, foreach=use_fe)
                nn.utils.clip_grad_norm_(head_enc_params, cfg.max_grad_norm, foreach=use_fe)
            else:
                nn.utils.clip_grad_norm_(all_enc_params, cfg.max_grad_norm, foreach=use_fe)
            enc_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(enc_tp_t, enc_p_t, cfg.tau)

            # =========================================================================
            # 3. Module 3 Update: Antithetic Direct-Q Precision Actor + Affine-Invariant Quantile VaR
            # =========================================================================
            for p in frozen_for_actor:
                p.requires_grad_(False)

            a_pos, a_neg, mean_lp, lstd = actor.sample_antithetic(s_0_ctrl, u_0)
            s_2b = torch.cat([s_0_ctrl, s_0_ctrl], dim=0)
            a_2b = torch.cat([a_pos, a_neg], dim=0)

            ev_act_q = critic.evaluate(s_2b, a_2b, val_dist, s_eff_cur)
            q_dir_2b = ev_act_q["q_actor"]
            q_phys_2b, var_phys_2b, dis_2b = eval_3step_direct_q_mve(
                torch.cat([h_0_targ, h_0_targ], dim=0),
                torch.cat([c_0_targ, c_0_targ], dim=0),
                a_2b,
                torch.cat([a_prev1_0, a_prev1_0], dim=0),
                s_eff_cur,
            )
            with torch.no_grad():
                sig_q_sq = ev_act_q["ens_var"].detach() + 2e-4
                sig_p_sq = var_phys_2b.detach() + 2e-4
                lam_phys_2b = torch.clamp(sig_q_sq / (sig_q_sq + sig_p_sq), 0.15, 0.55)
                lam_phys_mean = lam_phys_2b.mean()

            j_2b = (1.0 - lam_phys_2b) * q_dir_2b + lam_phys_2b * q_phys_2b
            j_pos, j_neg = j_2b.chunk(2, dim=0)
            dis_pos, dis_neg = dis_2b.chunk(2, dim=0)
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
            actor_loss = -(j_combined / s_eff - beta_risk_vec * disagree - alpha * mean_lp).mean()
            actor_opt.zero_grad(set_to_none=False)
            actor_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    a_gn_t = _grad_norm_tensor(actor_params)
            nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=use_fe)
            actor_opt.step()

            for p in all_enc_params + crit_params:
                p.requires_grad_(True)
            for p in list(critic_targ.parameters()) + list(actor_ema.parameters()):
                p.requires_grad_(False)
            with torch.no_grad():
                torch._foreach_lerp_(actor_ema_p_t, actor_p_t, eff_actor_ema_tau)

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
            diag_buf[15] = rho_bundle_ema
            diag_buf[16] = b_impulse
            diag_buf[17] = beta_risk_vec.mean()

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
            zpm, _, _, hm_unit = enc_targ.encode_window(no8, nd7, sa7)
            sm = critic_targ.augment_for_control(zpm)
            am = mb["seq_act"][:, W - 1]
            zpb20, ub20, _, _ = encode_targ_windows(mb["h20"]["bobs"], mb["h20"]["bact"])
            sb20 = critic_targ.augment_for_control(zpb20)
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
            ev_act: EvalActor = PMCCStationaryEvalActor(
                enc_targ, actor_ema, critic_targ, val_dist, memory, obs_rms, delta_rms,
                obs_dim, act_dim, W, cfg.obs_clip, cfg.delta_clip, device, float(ret_scale_ema.item()), use_sys2=True
            )
        else:
            ev_act = FastCPUPMCCStationaryEvalActor(
                enc_targ, critic_targ, actor_ema, obs_rms, delta_rms, obs_dim, act_dim, W, cfg.obs_clip, cfg.delta_clip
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
                f"Q={float(diag_buf[2]):6.1f} {w_s} rhoB={float(diag_buf[15]):.2f} lamP={float(diag_buf[4]):.2f} t={ev['wall_time_sec']:5.1f}s",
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
                    zp_c, u_c, _, _ = enc_targ.encode_window(no8_t, nd7_t, ha7_t)
                    s_c = critic_targ.augment_for_control(zp_c)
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

    probe = probe_pmcc_stationary_horizon_and_steerability(
        task_id, enc_targ, critic_targ, actor_ema, rate_dist, obs_rms, delta_rms, device
    )
    extra = {
        "arm": cfg.arm,
        "share_mh_with_actor": bool(share_mh),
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
        "final_rho_bundle": round(float(diag_buf[15].item()), 4),
        "final_b_impulse": round(float(diag_buf[16].item()), 4),
        "final_beta_risk_mean": round(float(diag_buf[17].item()), 5),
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
    ap.add_argument("--algo-name", type=str, default="pmcc_s")
    ap.add_argument("--arm", type=str, default="mh_dag_actor", choices=VALID_STATIONARY_ARMS)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--eval-interval", type=int, default=None)
    ap.add_argument("--ckpt-dir", type=str, default=None)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    cfg = PMCCStationaryConfig(algo_name=args.algo_name, arm=args.arm)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir is not None else None
    train_pmcc_stationary(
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
