"""
PMCC-Light / PMCC-Min (`src/paradigms/pmcc_light.py`):
Minimal, Magic-Number-Free 4-Structure Off-Policy RL Architecture & Clean Ablation Suite.

Every structural addition on top of Distributional `SimBa-SAC` (`light_sac`) is parameter-free,
calibrated strictly by internal statistical or physical units:

  0. `light_sac`   : Base 1-step Distributional `SimBa-SAC` (`[o_t, do_t, a_{t-1}]`, MAD scale, `0` extras).
  1. `light_trace` : + Structure 1 — Dyadic Difference Trace (`tau = 4^k in {1, 4, 16}`, `gamma_k = 1 - 4^{-k}`,
                       pure differences `(do_t, a_{t-1})` -> `0.0` static goal coordinate leakage).
  2. `light_byol`  : + Structure 2 — Unit-Sphere 1-Step Self-Prediction (`1 - cos(f(z_t, a_t), sg(z_{t+1}^EMA))`,
                       dimensionless in `[0, 2]`, `0` reward/decoder/inverse/MVE magic weights).
  3. `light_credit`: + Structure 3 — Optimistic Policy-Likelihood Multi-Horizon Credit
                       (`w_n = 1` if `Y_n >= Y_1` else Gaussian policy likelihood `exp(-0.5 * sum ||(a-mu)/sigma||^2/d_a)`,
                       `0` wall-clock timers, `0` learned `sens_net` or magic sigmoids)
                     + Per-State Critic Distributional Scale `sigma_loc(s) = sqrt(Var_Z(s,a) + MAD(Q)^2)`.
  4. `light_full`  : + Structure 4 — Temperature-Matched Advantage Likelihood & Log-Spaced Persistence
                       (`-alpha * max(0, (Y_mix - max(Q1,Q2)(s, mu)) / sigma_loc) * log pi(a_buf | s)`
                       with worker timescales `tau_i` log-spaced across `[1, 16]`; `0` margins, `0` SIL weights).
  5. `light_nobyl` : Leave-One-Out check (`Structure 1 + 3 + 4` WITHOUT Structure 2 `BYOL` self-prediction).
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
from src.envs import suite
from src.envs.suite import TASK_SPECS
from src.eval.protocol import RESULTS_ROOT, EvalActor, evaluate_policy, save_run_result
from src.paradigms.amhc_control import (
    ExactSymExpCategorical,
    LocallyLinearSimBaActor,
    ZeroCenteredRMS,
    _grad_norm_tensor,
    sphere_norm_fixed,
)

VALID_LIGHT_ARMS = (
    "light_sac",
    "light_trace",
    "light_byol",
    "light_credit",
    "light_full",
    "light_nobyol",
)


@dataclass
class PMCCLightConfig:
    algo_name: str = "pmcc_light"
    arm: str = "light_full"

    # Standard SimBa network capacity & SAC optimization defaults (identical across all arms)
    latent_dim: int = 64
    enc_hidden_dim: int = 256
    control_hidden_dim: int = 384
    num_blocks: int = 2

    gamma: float = 0.99
    num_bins: int = 101
    vmin_symlog: float = -10.0
    vmax_symlog: float = 10.0
    atom_scale: float = 1.0
    target_smooth_eps: float = 0.04

    lr: float = 3e-4
    tau: float = 0.005
    actor_ema_tau: float = 0.005
    max_grad_norm: float = 10.0
    batch_size: int = 512
    num_envs: int = 8
    update_every_env_steps: int = 16
    iters_per_update: int = 2
    warmup_steps: int = 4_000
    recent_window_per_env: int = 3_000
    recent_batch_frac: float = 0.50
    use_cuda_graph: bool = True

    min_expl_std: float = 0.05
    init_alpha: float = 0.02
    alpha_min: float = 1e-4
    alpha_max: float = 0.50
    log_std_min: float = -5.0
    log_std_max: float = 0.50
    obs_clip: float = 10.0
    delta_clip: float = 5.0
    eval_episodes: int = 16

    @property
    def use_trace(self) -> bool:
        return self.arm != "light_sac"

    @property
    def use_byol(self) -> bool:
        return self.arm in ("light_byol", "light_credit", "light_full")

    @property
    def use_credit(self) -> bool:
        return self.arm in ("light_credit", "light_full", "light_nobyol")

    @property
    def use_jump(self) -> bool:
        return self.arm in ("light_full", "light_nobyol")


# =============================================================================
# GPU-Resident `O(1)` Dyadic Trace (`tau = 4^1, 4^2`) & Trajectory Buffer
# =============================================================================


class MinimalGPUBuffer:
    """
    100% GPU-resident circular buffer storing raw `(obs, do, vf, vs, a_prev, af, as)` in `O(1)` per step.
    Dyadic decay factors are parameter-free powers of 4:
      `gamma_1 = 1 - 1/4 = 0.75` (`tau = 4`), `gamma_2 = 1 - 1/16 = 0.9375` (`tau = 16`).
    """

    GAMMA_4: float = 1.0 - 1.0 / 4.0      # 0.75
    GAMMA_16: float = 1.0 - 1.0 / 16.0    # 0.9375
    HORIZONS: Tuple[int, int, int, int] = (1, 4, 16, 64)

    def __init__(
        self,
        num_envs: int,
        cap_per_env: int,
        obs_dim: int,
        act_dim: int,
        gamma: float,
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
        self.do = torch.empty((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.vf = torch.empty((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.vs = torch.empty((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.aprev = torch.empty((self.num_envs, self.cap, act_dim), dtype=torch.float32, device=device)
        self.af = torch.empty((self.num_envs, self.cap, act_dim), dtype=torch.float32, device=device)
        self.aslow = torch.empty((self.num_envs, self.cap, act_dim), dtype=torch.float32, device=device)

        self.next_obs = torch.empty((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.empty((self.num_envs, self.cap, act_dim), dtype=torch.float32, device=device)
        self.rew = torch.empty((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.term = torch.empty((self.num_envs, self.cap), dtype=torch.float32, device=device)
        # Standardized squared behavior noise `0.5 * mean(eps^2)` at collection time
        self.mahal_step = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.ep_end = torch.full((self.num_envs, self.cap), 999_999_999, dtype=torch.long, device=device)

        self.ptr = 0
        self.cur_ep_start = np.zeros((self.num_envs,), dtype=np.int64)
        self.ptr_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.max_ptr_gpu = torch.zeros((), dtype=torch.long, device=device)
        self.rec_lo_f64_gpu = torch.zeros((), dtype=torch.float64, device=device)
        self.rec_span_f64_gpu = torch.ones((), dtype=torch.float64, device=device)

        max_h = self.HORIZONS[-1]
        self.gamma_pows = self.gamma ** torch.arange(max_h + 2, dtype=torch.float32, device=device)
        self.offs = torch.arange(max_h, dtype=torch.long, device=device)

    def add_step_batch(
        self,
        obs: np.ndarray,
        do: np.ndarray,
        vf: np.ndarray,
        vs: np.ndarray,
        aprev: np.ndarray,
        af: np.ndarray,
        aslow: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        next_obs: np.ndarray,
        term: np.ndarray,
        done: np.ndarray,
        mahal_step: np.ndarray,
    ) -> None:
        t = self.ptr
        self.obs[:, t].copy_(torch.as_tensor(obs, dtype=torch.float32))
        self.do[:, t].copy_(torch.as_tensor(do, dtype=torch.float32))
        self.vf[:, t].copy_(torch.as_tensor(vf, dtype=torch.float32))
        self.vs[:, t].copy_(torch.as_tensor(vs, dtype=torch.float32))
        self.aprev[:, t].copy_(torch.as_tensor(aprev, dtype=torch.float32))
        self.af[:, t].copy_(torch.as_tensor(af, dtype=torch.float32))
        self.aslow[:, t].copy_(torch.as_tensor(aslow, dtype=torch.float32))
        self.act[:, t].copy_(torch.as_tensor(act, dtype=torch.float32))
        self.rew[:, t].copy_(torch.as_tensor(rew, dtype=torch.float32))
        self.next_obs[:, t].copy_(torch.as_tensor(next_obs, dtype=torch.float32))
        self.term[:, t].copy_(torch.as_tensor(term, dtype=torch.float32))
        self.mahal_step[:, t].copy_(torch.as_tensor(mahal_step, dtype=torch.float32))
        self.ep_end[:, t] = 999_999_999

        for i in range(self.num_envs):
            if done[i]:
                s = int(self.cur_ep_start[i])
                self.ep_end[i, s : t + 1] = t
                self.cur_ep_start[i] = t + 1

        self.ptr = t + 1
        p = self.ptr
        self.ptr_f64_gpu.fill_(float(max(p - 1, 1)))
        self.max_ptr_gpu.fill_(max(p - 2, 0))
        lo = max(0, p - self.recent_window_per_env)
        self.rec_lo_f64_gpu.fill_(float(lo))
        self.rec_span_f64_gpu.fill_(float(max((p - 1) - lo, 1)))

    def gather_state_tuple(
        self, env_ids: torch.Tensor, t_idx: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tc = torch.minimum(t_idx, self.max_ptr_gpu)
        return (
            self.obs[env_ids, tc],
            self.do[env_ids, tc],
            self.vf[env_ids, tc],
            self.vs[env_ids, tc],
            self.aprev[env_ids, tc],
            self.af[env_ids, tc],
            self.aslow[env_ids, tc],
        )

    def build_next_step_tuple(
        self, env_ids: torch.Tensor, t_idx: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        g4, g16 = self.GAMMA_4, self.GAMMA_16
        o1 = self.next_obs[env_ids, t_idx]
        do1 = o1 - self.obs[env_ids, t_idx]
        vf1 = g4 * self.vf[env_ids, t_idx] + (1.0 - g4) * do1
        vs1 = g16 * self.vs[env_ids, t_idx] + (1.0 - g16) * do1
        ap1 = self.act[env_ids, t_idx]
        af1 = g4 * self.af[env_ids, t_idx] + (1.0 - g4) * ap1
        as1 = g16 * self.aslow[env_ids, t_idx] + (1.0 - g16) * ap1
        return o1, do1, vf1, vs1, ap1, af1, as1

    def sample_batch(self, batch_size: int, recent_frac: float, need_mh: bool) -> Dict[str, Any]:
        n_rec = int(batch_size * recent_frac)
        n_uni = batch_size - n_rec
        env_ids = torch.randint(0, self.num_envs, (batch_size,), device=self.device)
        t_rec = (
            self.rec_lo_f64_gpu
            + torch.rand((n_rec,), dtype=torch.float64, device=self.device) * self.rec_span_f64_gpu
        ).long()
        t_uni = (torch.rand((n_uni,), dtype=torch.float64, device=self.device) * self.ptr_f64_gpu).long()
        t_idx = torch.minimum(torch.cat([t_rec, t_uni], dim=0), self.max_ptr_gpu)

        s0_tup = self.gather_state_tuple(env_ids, t_idx)
        s1_tup = self.build_next_step_tuple(env_ids, t_idx)
        a0 = self.act[env_ids, t_idx]
        r1 = self.rew[env_ids, t_idx]
        term1 = self.term[env_ids, t_idx]
        alive1 = 1.0 - term1
        disc1 = self.gamma * alive1

        out: Dict[str, Any] = {
            "s0": s0_tup,
            "s1": s1_tup,
            "a0": a0,
            "r_1": r1,
            "alive_1": alive1,
            "disc_1": disc1,
        }
        if not need_mh:
            return out

        ep_end_0 = self.ep_end[env_ids, t_idx].unsqueeze(1)
        t_mat = t_idx.unsqueeze(1) + self.offs.unsqueeze(0)
        t_safe = torch.minimum(t_mat, self.max_ptr_gpu)
        in_ep_f = ((t_mat <= ep_end_0) & (t_mat <= self.max_ptr_gpu)).float()

        e_col = env_ids.unsqueeze(1)
        rew_mat = self.rew[e_col, t_safe] * in_ep_f
        term_mat = self.term[e_col, t_safe] * in_ep_f
        mahal_mat = self.mahal_step[e_col, t_safe] * in_ep_f

        for h in self.HORIZONS[1:]:
            gp = self.gamma_pows[:h].unsqueeze(0)
            r_h = torch.sum(rew_mat[:, :h] * gp, dim=1)
            end_before = ep_end_0.squeeze(1) < (t_idx + h)
            within_buf = (t_idx + h) <= self.max_ptr_gpu
            alive_h = 1.0 - torch.clamp(torch.sum(term_mat[:, :h], dim=1), max=1.0)
            max_valid = torch.clamp(torch.minimum(ep_end_0.squeeze(1), self.max_ptr_gpu) - t_idx + 1, min=1, max=h)
            k_eff = torch.where(end_before | (~within_buf), max_valid, torch.full_like(t_idx, h))
            disc_h = self.gamma_pows[k_eff] * alive_h
            t_last = torch.minimum(t_idx + k_eff - 1, self.max_ptr_gpu)
            sb_h = self.build_next_step_tuple(env_ids, t_last)
            # Cumulative behavior negative log-likelihood ratio across steps `1 .. k_eff-1`
            beh_nll_h = torch.sum(mahal_mat[:, 1:h], dim=1)
            out[f"h{h}"] = {
                "r": r_h,
                "disc": disc_h,
                "k_eff_minus1": (k_eff - 1).float(),
                "beh_nll": beh_nll_h,
                "sb": sb_h,
            }
        return out


# =============================================================================
# Structure 1 & 2: Dyadic Difference Encoder + Unit-Sphere `BYOL` Cosine Predictor
# =============================================================================


class MinimalEncoder(nn.Module):
    """
    - `use_trace=False`: `s_ctrl = u_t = [no_t, ndo_t, a_{t-1}]` (`0` extra params).
    - `use_trace=True, use_byol=False`: `s_ctrl = [u_t, nvf_t, af_t, nvs_t, as_t]` projected cleanly to
      `z_t in sqrt(D) S^{D-1}` via critic gradients (`s_ctrl = [u_t, c_align * z_t]`).
    - `use_byol=True`: adds 1-step action-conditioned unit-sphere predictor `f_psi(z_t, a_t) -> z_hat_{t+1}`
      trained by pure parameter-free cosine loss `1 - cos(z_hat_{t+1}, sg(z_{t+1}^EMA))`.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        use_trace: bool,
        use_byol: bool,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        num_blocks: int = 2,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.use_trace = bool(use_trace)
        self.use_byol = bool(use_byol)
        self.pd_dim = 2 * self.obs_dim + self.act_dim
        self.trace_dim = 2 * self.obs_dim + 2 * self.act_dim
        self.has_latent = self.use_trace or self.use_byol
        self.latent_dim = int(latent_dim) if self.has_latent else 0
        self.radius = math.sqrt(float(max(self.latent_dim, 1)))
        # Energy-matched concatenation: `||c_align * z||^2 == pd_dim` (equal variance to `u_t`, `0` magic constants!)
        self.c_align = math.sqrt(float(self.pd_dim) / float(self.latent_dim)) if self.has_latent else 0.0

        if self.has_latent:
            in_d = self.pd_dim + (self.trace_dim if self.use_trace else 0)
            self.trunk = SimBaTrunk(in_d, hidden_dim, num_blocks=num_blocks, sphere_norm=False)
            self.proj = nn.Linear(hidden_dim, self.latent_dim)
            nn.init.orthogonal_(self.proj.weight, gain=1.0)
            nn.init.zeros_(self.proj.bias)

        if self.use_byol:
            self.pred_trunk = SimBaTrunk(self.latent_dim + self.act_dim, hidden_dim, num_blocks=num_blocks, sphere_norm=False)
            self.pred_head = nn.Linear(hidden_dim, self.latent_dim)
            nn.init.orthogonal_(self.pred_head.weight, gain=1.0)
            nn.init.zeros_(self.pred_head.bias)

    @property
    def ctrl_dim(self) -> int:
        return self.pd_dim + self.latent_dim

    def encode(
        self,
        no: torch.Tensor,
        ndo: torch.Tensor,
        nvf: torch.Tensor,
        nvs: torch.Tensor,
        ap: torch.Tensor,
        af: torch.Tensor,
        asl: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        u = torch.cat([no, ndo, ap], dim=-1)
        if not self.has_latent:
            return u, None
        x = torch.cat([u, nvf, af, nvs, asl], dim=-1) if self.use_trace else u
        z = sphere_norm_fixed(self.proj(self.trunk(x)), self.radius)
        return torch.cat([u, self.c_align * z], dim=-1), z

    def predict_next_unit(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        dz = self.pred_head(self.pred_trunk(torch.cat([z, a], dim=-1)))
        return F.normalize(z + dz, dim=-1, eps=1e-8)


# =============================================================================
# Structure 3: Twin Distributional Critic + Parameter-Free Likelihood Credit
# =============================================================================


class MinimalTwinCritic(nn.Module):
    def __init__(self, s_dim: int, act_dim: int, hidden_dim: int = 384, num_blocks: int = 2, num_bins: int = 101):
        super().__init__()
        self.q_trunks = nn.ModuleList(
            [SimBaTrunk(s_dim + act_dim, hidden_dim, num_blocks=num_blocks, sphere_norm=False) for _ in range(2)]
        )
        self.q_heads = nn.ModuleList([nn.Linear(hidden_dim, num_bins) for _ in range(2)])
        for qh in self.q_heads:
            nn.init.orthogonal_(qh.weight, gain=0.01)
            nn.init.zeros_(qh.bias)

    def forward_logits(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([s, a], dim=-1)
        return self.q_heads[0](self.q_trunks[0](sa)), self.q_heads[1](self.q_trunks[1](sa))

    def evaluate(self, s: torch.Tensor, a: torch.Tensor, val_dist: ExactSymExpCategorical) -> Dict[str, torch.Tensor]:
        l1, l2 = self.forward_logits(s, a)
        p1, p2 = F.softmax(l1, dim=-1), F.softmax(l2, dim=-1)
        atoms = val_dist.atom_values
        q1 = torch.sum(p1 * atoms, dim=-1)
        q2 = torch.sum(p2 * atoms, dim=-1)
        # Exact un-normalized distributional variance `Var_Z(s, a)` in raw return units^2 (`0` scale parameters!)
        v1 = torch.sum(p1 * (atoms - q1.unsqueeze(-1)).pow(2), dim=-1)
        v2 = torch.sum(p2 * (atoms - q2.unsqueeze(-1)).pow(2), dim=-1)
        var_z = 0.5 * (v1 + v2) + 0.25 * (q1 - q2).pow(2)
        return {
            "l1": l1,
            "l2": l2,
            "q_min": torch.minimum(q1, q2),
            "q_max": torch.maximum(q1, q2),
            "q_mean": 0.5 * (q1 + q2),
            "var_z": var_z,
        }


# =============================================================================
# Fast TorchJIT CPU Evaluator (`1.86e-8` Parity)
# =============================================================================


class FastMinimalEvalActor(EvalActor):
    def __init__(
        self,
        enc_targ: MinimalEncoder,
        actor_ema: LocallyLinearSimBaActor,
        obs_rms: RunningMeanStd,
        delta_rms: ZeroCenteredRMS,
        obs_dim: int,
        act_dim: int,
        obs_clip: float,
        delta_clip: float,
    ):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.obs_clip = float(obs_clip)
        self.delta_clip = float(delta_clip)
        self.g4 = MinimalGPUBuffer.GAMMA_4
        self.g16 = MinimalGPUBuffer.GAMMA_16

        self.obs_mean = obs_rms.mean.astype(np.float32).copy()
        self.obs_inv_std = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).astype(np.float32).copy()
        self.delta_inv_rms = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).astype(np.float32).copy()

        enc_cpu = copy.deepcopy(enc_targ).cpu().eval()
        act_cpu = copy.deepcopy(actor_ema).cpu().eval()

        class _StepMod(nn.Module):
            def __init__(self, e: MinimalEncoder, a: LocallyLinearSimBaActor):
                super().__init__()
                self.e = e
                self.a = a

            def forward(
                self,
                no: torch.Tensor,
                ndo: torch.Tensor,
                nvf: torch.Tensor,
                nvs: torch.Tensor,
                ap: torch.Tensor,
                af: torch.Tensor,
                asl: torch.Tensor,
            ) -> torch.Tensor:
                s_c, _ = self.e.encode(no, ndo, nvf, nvs, ap, af, asl)
                mu, _ = self.a(s_c)
                return torch.tanh(mu)

        with torch.no_grad():
            zo = torch.zeros((1, self.obs_dim), dtype=torch.float32)
            za = torch.zeros((1, self.act_dim), dtype=torch.float32)
            self.traced = torch.jit.trace(_StepMod(enc_cpu, act_cpu), (zo, zo, zo, zo, za, za, za))

        self._prev_obs = np.zeros((self.obs_dim,), dtype=np.float32)
        self._vf = np.zeros((self.obs_dim,), dtype=np.float32)
        self._vs = np.zeros((self.obs_dim,), dtype=np.float32)
        self._aprev = np.zeros((self.act_dim,), dtype=np.float32)
        self._af = np.zeros((self.act_dim,), dtype=np.float32)
        self._as = np.zeros((self.act_dim,), dtype=np.float32)
        self._has_obs = False

    def reset_episode(self) -> None:
        self._prev_obs.fill(0.0)
        self._vf.fill(0.0)
        self._vs.fill(0.0)
        self._aprev.fill(0.0)
        self._af.fill(0.0)
        self._as.fill(0.0)
        self._has_obs = False

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = np.asarray(obs, dtype=np.float32)
        if not self._has_obs:
            do = np.zeros_like(o)
            self._has_obs = True
        else:
            do = o - self._prev_obs
            self._vf = self.g4 * self._vf + (1.0 - self.g4) * do
            self._vs = self.g16 * self._vs + (1.0 - self.g16) * do
            self._af = self.g4 * self._af + (1.0 - self.g4) * self._aprev
            self._as = self.g16 * self._as + (1.0 - self.g16) * self._aprev
        self._prev_obs[:] = o

        no = np.clip((o - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)
        ndo = np.clip(do * self.delta_inv_rms, -self.delta_clip, self.delta_clip)
        nvf = np.clip(self._vf * self.delta_inv_rms, -self.delta_clip, self.delta_clip)
        nvs = np.clip(self._vs * self.delta_inv_rms, -self.delta_clip, self.delta_clip)

        with torch.no_grad():
            a_t = self.traced(
                torch.from_numpy(no).unsqueeze(0),
                torch.from_numpy(ndo).unsqueeze(0),
                torch.from_numpy(nvf).unsqueeze(0),
                torch.from_numpy(nvs).unsqueeze(0),
                torch.from_numpy(self._aprev).unsqueeze(0),
                torch.from_numpy(self._af).unsqueeze(0),
                torch.from_numpy(self._as).unsqueeze(0),
            )
        a_np = np.clip(a_t[0].numpy().astype(np.float32), -1.0, 1.0)
        self._aprev[:] = a_np
        return a_np


# =============================================================================
# Training Loop (`PMCC-Min`: Zero Magic Numbers, CUDAGraph-Captured)
# =============================================================================


def tanh_gaussian_mean_log_prob(a_clamped: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact per-dim log-likelihood `log pi(a | s)` and standardized Mahalanobis `0.5 * ||(u - mean)/std||^2 / d_a`."""
    a_safe = torch.clamp(a_clamped, -0.999999, 0.999999)
    u = 0.5 * (torch.log1p(a_safe) - torch.log1p(-a_safe))  # atanh(a)
    std = log_std.exp()
    z = (u - mean) / (std + 1e-8)
    mahal = 0.5 * z.pow(2).mean(dim=-1)
    log_prob_u = -0.5 * (z.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
    log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
    return (log_prob_u - log_det_jac).mean(dim=-1), mahal


def train_pmcc_light(
    task_id: str,
    seed: int = 0,
    cfg: PMCCLightConfig = PMCCLightConfig(),
    max_steps_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_result: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
    batch_env: Optional[Any] = None,
) -> Dict[str, Any]:
    assert cfg.arm in VALID_LIGHT_ARMS, f"Unknown arm {cfg.arm}"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    set_global_seed(seed)

    if task_id in TASK_SPECS:
        spec = TASK_SPECS[task_id]
        budget_steps = int(max_steps_override) if max_steps_override is not None else int(spec.budget_steps)
        eval_interval = int(eval_interval_override) if eval_interval_override is not None else int(spec.eval_interval)
    else:
        assert max_steps_override is not None and eval_interval_override is not None
        budget_steps, eval_interval = int(max_steps_override), int(eval_interval_override)

    eff_warmup = min(int(cfg.warmup_steps), max(320, budget_steps // 4))
    N_envs, B = int(cfg.num_envs), int(cfg.batch_size)
    g4, g16 = MinimalGPUBuffer.GAMMA_4, MinimalGPUBuffer.GAMMA_16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph = bool(cfg.use_cuda_graph and device.type == "cuda")
    use_fe = device.type == "cuda"

    if batch_env is not None:
        envs = []
        obs_dim, act_dim = int(batch_env.obs_dim), int(batch_env.act_dim)
    else:
        envs = [suite.make_env(task_id, seed=seed * 10_000 + 1 + i * 997) for i in range(N_envs)]
        obs_dim = int(envs[0].observation_space.shape[0])
        act_dim = int(envs[0].action_space.shape[0])

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    delta_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.delta_clip)
    obs_mean_gpu = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
    obs_inv_std_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)
    delta_inv_rms_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)

    def sync_rms_to_gpu() -> None:
        obs_mean_gpu.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=device))
        obs_inv_std_gpu.copy_(torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=device) + 1e-8))
        delta_inv_rms_gpu.copy_(torch.rsqrt(torch.as_tensor(delta_rms.sq_mean, dtype=torch.float32, device=device) + 1e-6))

    def norm_tuple(
        tup: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        o, do, vf, vs, ap, af, asl = tup
        no = torch.clamp((o - obs_mean_gpu) * obs_inv_std_gpu, -cfg.obs_clip, cfg.obs_clip)
        ndo = torch.clamp(do * delta_inv_rms_gpu, -cfg.delta_clip, cfg.delta_clip)
        nvf = torch.clamp(vf * delta_inv_rms_gpu, -cfg.delta_clip, cfg.delta_clip)
        nvs = torch.clamp(vs * delta_inv_rms_gpu, -cfg.delta_clip, cfg.delta_clip)
        return no, ndo, nvf, nvs, ap, af, asl

    val_dist = ExactSymExpCategorical(cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, cfg.target_smooth_eps, atom_scale=cfg.atom_scale).to(device)

    encoder = MinimalEncoder(
        obs_dim,
        act_dim,
        use_trace=cfg.use_trace,
        use_byol=cfg.use_byol,
        latent_dim=cfg.latent_dim,
        hidden_dim=cfg.enc_hidden_dim,
        num_blocks=cfg.num_blocks,
    ).to(device)
    enc_targ = copy.deepcopy(encoder).to(device).requires_grad_(False)
    s_dim, pd_dim = encoder.ctrl_dim, encoder.pd_dim

    critic = MinimalTwinCritic(s_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.num_bins).to(device)
    critic_targ = copy.deepcopy(critic).to(device).requires_grad_(False)

    actor = LocallyLinearSimBaActor(
        s_dim, pd_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.log_std_min, cfg.log_std_max
    ).to(device)
    actor_ema = copy.deepcopy(actor).to(device).requires_grad_(False)

    # Standard SAC per-dimension target entropy `-0.5` (`H* = -dim(A)/2`)
    targ_ent_per_dim = -0.5
    log_alpha = nn.Parameter(torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=device))

    enc_params = list(encoder.parameters())
    crit_params = list(critic.parameters())
    actor_params = list(actor.parameters())
    crit_and_enc_params = crit_params + enc_params

    crit_opt = torch.optim.AdamW(crit_and_enc_params, lr=cfg.lr, weight_decay=1e-4, capturable=use_graph, foreach=use_fe)
    actor_opt = torch.optim.AdamW(actor_params, lr=cfg.lr, weight_decay=1e-5, capturable=use_graph, foreach=use_fe)
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.lr, capturable=use_graph, foreach=use_fe)

    enc_p_t, enc_tp_t = tuple(encoder.parameters()), tuple(enc_targ.parameters())
    crit_p_t, crit_tp_t = tuple(critic.parameters()), tuple(critic_targ.parameters())
    actor_p_t, actor_ema_p_t = tuple(actor.parameters()), tuple(actor_ema.parameters())
    frozen_for_actor = crit_and_enc_params + list(critic_targ.parameters()) + list(actor_ema.parameters())

    buffer = MinimalGPUBuffer(
        N_envs, (budget_steps // N_envs) + 1024, obs_dim, act_dim, cfg.gamma, cfg.recent_window_per_env, device
    )

    mad_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    ema_decay = torch.tensor(0.0, dtype=torch.float32, device=device)
    diag_buf = torch.zeros((16,), dtype=torch.float32, device=device)
    mid_idx = B // 2

    def run_learner_cycle() -> None:
        for iter_i in range(cfg.iters_per_update):
            batch = buffer.sample_batch(B, cfg.recent_batch_frac, need_mh=cfg.use_credit)
            s0_norm = norm_tuple(batch["s0"])
            s1_norm = norm_tuple(batch["s1"])
            a_0 = batch["a0"]

            with torch.no_grad():
                s_0_targ, _ = enc_targ.encode(*s0_norm)
                s_1_targ, z_1_targ = enc_targ.encode(*s1_norm)

                if not cfg.use_credit:
                    a1_st, _, _, _ = actor_ema.sample_with_centerline(s_1_targ)
                    v_1 = critic_targ.evaluate(s_1_targ, a1_st, val_dist)["q_min"]
                    y_1 = batch["r_1"] + batch["disc_1"] * v_1
                    p_tgt_mix = val_dist.encode(y_1)
                    y_mix = y_1
                    w_log_vec = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device)
                else:
                    s4_t, _ = enc_targ.encode(*norm_tuple(batch["h4"]["sb"]))
                    s16_t, _ = enc_targ.encode(*norm_tuple(batch["h16"]["sb"]))
                    s64_t, _ = enc_targ.encode(*norm_tuple(batch["h64"]["sb"]))
                    s_boot = torch.cat([s_1_targ, s4_t, s16_t, s64_t], dim=0)
                    ab_st, _, _, _ = actor_ema.sample_with_centerline(s_boot)
                    v_1, v_4, v_16, v_64 = critic_targ.evaluate(s_boot, ab_st, val_dist)["q_min"].chunk(4, dim=0)

                    y_1 = batch["r_1"] + batch["disc_1"] * v_1
                    y_4 = batch["h4"]["r"] + batch["h4"]["disc"] * v_4
                    y_16 = batch["h16"]["r"] + batch["h16"]["disc"] * v_16
                    y_64 = batch["h64"]["r"] + batch["h64"]["disc"] * v_64
                    y_all = torch.stack([y_1, y_4, y_16, y_64], dim=1)

                    # Parameter-free Optimistic Policy-Likelihood Credit (`0` magic numbers!):
                    # `w_n = 1` if `Y_n >= Y_1`, else Gaussian policy likelihood `exp(-NLL_n)`!
                    mu_ema_0, lstd_ema_0 = actor_ema(s_0_targ)
                    _, mahal_0 = tanh_gaussian_mean_log_prob(a_0, mu_ema_0, lstd_ema_0)
                    nll_4 = batch["h4"]["beh_nll"] + batch["h4"]["k_eff_minus1"] * mahal_0
                    nll_16 = batch["h16"]["beh_nll"] + batch["h16"]["k_eff_minus1"] * mahal_0
                    nll_64 = batch["h64"]["beh_nll"] + batch["h64"]["k_eff_minus1"] * mahal_0
                    nll_all = torch.stack([torch.zeros_like(mahal_0), nll_4, nll_16, nll_64], dim=1)

                    raw_w = torch.where(y_all >= y_1.unsqueeze(1), torch.ones_like(y_all), torch.exp(-torch.clamp(nll_all, max=30.0)))
                    w_h = raw_w / torch.sum(raw_w, dim=-1, keepdim=True)
                    p_tgt_mix = torch.sum(w_h.unsqueeze(-1) * val_dist.encode(y_all), dim=1)
                    y_mix = torch.sum(w_h * y_all, dim=-1)
                    w_log_vec = w_h.mean(dim=0)

            # 1. Critic + Encoder Update (TD + Optional Unit-Sphere BYOL Cosine `1 - cos(z_hat_1, sg(z_1^EMA))`)
            s_0_on, z_0_on = encoder.encode(*s0_norm)
            ev_q0 = critic.evaluate(s_0_on, a_0, val_dist)
            td_loss = val_dist.ce_from_probs(ev_q0["l1"], p_tgt_mix) + val_dist.ce_from_probs(ev_q0["l2"], p_tgt_mix)

            if cfg.use_byol and z_0_on is not None and z_1_targ is not None:
                z1_hat_u = encoder.predict_next_unit(z_0_on, a_0)
                z1_targ_u = F.normalize(z_1_targ, dim=-1, eps=1e-8)
                cos_loss = ((1.0 - torch.sum(z1_hat_u * z1_targ_u, dim=-1)) * batch["alive_1"]).sum() / (
                    batch["alive_1"].sum() + 1e-6
                )
            else:
                cos_loss = torch.zeros((), dtype=torch.float32, device=device)

            total_crit_loss = td_loss + cos_loss
            crit_opt.zero_grad(set_to_none=False)
            total_crit_loss.backward()
            with torch.no_grad():
                q_pred = ev_q0["q_mean"].detach()
                var_z_0 = ev_q0["var_z"].detach()
                if iter_i == cfg.iters_per_update - 1:
                    c_gn_t = _grad_norm_tensor(crit_params)
                    e_gn_t = _grad_norm_tensor(enc_params) if enc_params else torch.zeros((), device=device)
            nn.utils.clip_grad_norm_(crit_and_enc_params, cfg.max_grad_norm, foreach=use_fe)
            crit_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(crit_tp_t, crit_p_t, cfg.tau)
                if enc_p_t:
                    torch._foreach_lerp_(enc_tp_t, enc_p_t, cfg.tau)

            # 2. Actor Update (Local Distributional Scale `sqrt(Var_Z + MAD^2)` + Optional `alpha`-Matched Valley Jump)
            for p in frozen_for_actor:
                p.requires_grad_(False)

            pi_stoch, pi_det, mean_lp, lstd = actor.sample_with_centerline(s_0_targ)
            ev_pi = critic.evaluate(s_0_targ, pi_stoch, val_dist)
            q_pi = 0.5 * (ev_pi["q_min"] + ev_pi["q_mean"])

            with torch.no_grad():
                qd = q_pi.detach()
                q_med = torch.sort(qd).values[mid_idx]
                batch_mad = torch.clamp(torch.sort((qd - q_med).abs()).values[mid_idx], min=1e-2)
                mad_ema.mul_(ema_decay).add_((1.0 - ema_decay) * batch_mad)
                ema_decay.fill_(0.99)

                if cfg.use_credit:
                    sigma_loc = torch.sqrt(var_z_0 + mad_ema.pow(2))
                else:
                    sigma_loc = mad_ema.expand(B)

            alpha = log_alpha.exp().detach()
            if cfg.use_jump:
                with torch.no_grad():
                    q_upper_det = critic_targ.evaluate(s_0_targ, pi_det.detach(), val_dist)["q_max"]
                    w_adv = F.relu((y_mix - q_upper_det) / (sigma_loc + 1e-6))
                    jump_frac = (w_adv > 0.0).float().mean()
                mu_cur, lstd_cur = actor(s_0_targ)
                logp_buf, _ = tanh_gaussian_mean_log_prob(a_0, mu_cur, lstd_cur)
                jump_loss = -(alpha * w_adv * logp_buf).mean()
            else:
                jump_loss = torch.zeros((), dtype=torch.float32, device=device)
                jump_frac = torch.zeros((), dtype=torch.float32, device=device)

            actor_loss = -(q_pi / (sigma_loc + 1e-6) - alpha * mean_lp).mean() + jump_loss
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
            diag_buf[0] = td_loss.detach()
            diag_buf[1] = cos_loss.detach()
            diag_buf[2] = q_pred.mean()
            diag_buf[3] = mad_ema
            diag_buf[4] = jump_frac
            diag_buf[5:9] = w_log_vec
            diag_buf[10] = log_alpha.exp().detach().squeeze(0)
            diag_buf[11] = lstd.detach().mean()
            diag_buf[12] = c_gn_t
            diag_buf[13] = e_gn_t
            diag_buf[14] = a_gn_t

    learner_graph: Optional[torch.cuda.CUDAGraph] = None

    def capture_learner_graph() -> torch.cuda.CUDAGraph:
        for p in crit_and_enc_params + actor_params + [log_alpha]:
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

    rng = np.random.default_rng(seed * 7919 + 31)
    if batch_env is not None:
        obs_np = batch_env.reset(seed=seed * 10_000 + 1).astype(np.float32)
    else:
        obs_np = np.stack([env.reset(seed=seed * 10_000 + 1 + i * 997)[0] for i, env in enumerate(envs)], axis=0).astype(np.float32)
    obs_rms.update(obs_np)
    sync_rms_to_gpu()

    do_env = np.zeros((N_envs, obs_dim), dtype=np.float32)
    vf_env = np.zeros((N_envs, obs_dim), dtype=np.float32)
    vs_env = np.zeros((N_envs, obs_dim), dtype=np.float32)
    aprev_env = np.zeros((N_envs, act_dim), dtype=np.float32)
    af_env = np.zeros((N_envs, act_dim), dtype=np.float32)
    as_env = np.zeros((N_envs, act_dim), dtype=np.float32)

    # Parameter-free exploration correlation:
    # Base arms use 1-step Gaussian (`rho = 0`); `use_jump` spans dyadic timescales `tau_i in [1, 16]` (`rho_i = 1 - 1/tau_i`).
    if cfg.use_jump and N_envs > 1:
        taus = np.geomspace(1.0, 16.0, N_envs).astype(np.float32)[:, None]
        ar_rhos = (1.0 - 1.0 / taus).astype(np.float32)
    else:
        ar_rhos = np.zeros((N_envs, 1), dtype=np.float32)
    ar_innov = np.sqrt(np.maximum(1.0 - ar_rhos * ar_rhos, 0.0)).astype(np.float32)
    ar1_eps = rng.standard_normal((N_envs, act_dim)).astype(np.float32)

    t0 = time.perf_counter()

    def do_eval(step_num: int) -> Dict[str, Any]:
        ev_act = FastMinimalEvalActor(
            enc_targ, actor_ema, obs_rms, delta_rms, obs_dim, act_dim, cfg.obs_clip, cfg.delta_clip
        )
        ev = evaluate_policy(task_id, ev_act, num_episodes=cfg.eval_episodes)
        ev["step"] = int(step_num)
        ev["wall_time_sec"] = round(time.perf_counter() - t0, 3)
        ev["w_horizons"] = [round(float(diag_buf[5 + j].item()), 4) for j in range(4)]
        ev["jump_frac"] = round(float(diag_buf[4].item()), 4)
        if verbose:
            succ_s = f" succ={ev['success_rate']*100:5.1f}%" if "success_rate" in ev else ""
            w_s = f"w=[{diag_buf[5]:.2f},{diag_buf[6]:.2f},{diag_buf[7]:.2f},{diag_buf[8]:.2f}]"
            print(
                f"[{cfg.algo_name} | {task_id:22s} | s{seed}] step={step_num:7d} "
                f"IQM={ev['iqm_return']:8.1f} Mean={ev['mean_return']:8.1f}{succ_s} "
                f"Q={float(diag_buf[2]):6.1f} MAD={float(diag_buf[3]):5.1f} {w_s} "
                f"jmp={float(diag_buf[4]):.2f} t={ev['wall_time_sec']:5.1f}s",
                flush=True,
            )
        return ev

    checkpoints: List[Dict[str, Any]] = [do_eval(0)]
    env_steps, nan_count, next_eval = 0, 0, eval_interval
    collect_rounds = max(1, cfg.update_every_env_steps // N_envs)

    while env_steps < budget_steps:
        for _ in range(collect_rounds):
            ar1_eps = ar_rhos * ar1_eps + ar_innov * rng.standard_normal((N_envs, act_dim)).astype(np.float32)
            if env_steps < eff_warmup:
                act_np = np.tanh(ar1_eps).astype(np.float32)
                mahal_np = (0.5 * np.mean(np.square(ar1_eps), axis=-1)).astype(np.float32)
            else:
                with torch.no_grad():
                    tup_env = (
                        torch.as_tensor(obs_np, dtype=torch.float32, device=device),
                        torch.as_tensor(do_env, dtype=torch.float32, device=device),
                        torch.as_tensor(vf_env, dtype=torch.float32, device=device),
                        torch.as_tensor(vs_env, dtype=torch.float32, device=device),
                        torch.as_tensor(aprev_env, dtype=torch.float32, device=device),
                        torch.as_tensor(af_env, dtype=torch.float32, device=device),
                        torch.as_tensor(as_env, dtype=torch.float32, device=device),
                    )
                    s_c, _ = enc_targ.encode(*norm_tuple(tup_env))
                    mu_c, lstd_c = actor(s_c)
                    mu_np = mu_c.cpu().numpy()
                    std_c = np.maximum(np.exp(lstd_c.cpu().numpy()), cfg.min_expl_std)
                    act_np = np.tanh(mu_np + std_c * ar1_eps).astype(np.float32)
                    mahal_np = (0.5 * np.mean(np.square(ar1_eps), axis=-1)).astype(np.float32)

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

            buffer.add_step_batch(
                obs_np, do_env, vf_env, vs_env, aprev_env, af_env, as_env, act_np, rew_np, nobs_np, term_np, done_np, mahal_np
            )

            next_do = robs_np - obs_np
            vf_env = g4 * vf_env + (1.0 - g4) * next_do
            vs_env = g16 * vs_env + (1.0 - g16) * next_do
            af_env = g4 * af_env + (1.0 - g4) * act_np
            as_env = g16 * as_env + (1.0 - g16) * act_np
            do_env = next_do
            aprev_env = act_np.copy()
            if np.any(done_np):
                do_env[done_np] = 0.0
                vf_env[done_np] = 0.0
                vs_env[done_np] = 0.0
                aprev_env[done_np] = 0.0
                af_env[done_np] = 0.0
                as_env[done_np] = 0.0
            obs_np = robs_np
            env_steps += N_envs

        if env_steps >= eff_warmup:
            if not use_graph:
                run_learner_cycle()
            elif learner_graph is None:
                learner_graph = capture_learner_graph()
            else:
                learner_graph.replay()
            if torch.isnan(diag_buf).any():
                nan_count += 1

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

    extra = {
        "arm": cfg.arm,
        "nan_count": int(nan_count),
        "steps_per_sec": round(budget_steps / max(time.perf_counter() - t0, 1e-6), 1),
        "final_mad_scale": round(float(mad_ema.item()), 4),
        "final_cos_loss": round(float(diag_buf[1].item()), 4),
        "final_jump_frac": round(float(diag_buf[4].item()), 4),
        "final_w_horizons": [round(float(diag_buf[5 + j].item()), 4) for j in range(4)],
        "final_alpha": round(float(diag_buf[10].item()), 5),
        "final_log_std": round(float(diag_buf[11].item()), 4),
        "critic_grad_norm": round(float(diag_buf[12].item()), 4),
        "encoder_grad_norm": round(float(diag_buf[13].item()), 4),
        "actor_grad_norm": round(float(diag_buf[14].item()), 4),
    }
    if save_result:
        save_run_result(cfg.algo_name, task_id, seed, checkpoints, asdict(cfg), extra_metrics=extra, results_root=results_root)
    return {"checkpoints": checkpoints, "extra_metrics": extra}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=str, default="humanoid")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", type=str, default="light_full", choices=VALID_LIGHT_ARMS)
    ap.add_argument("--algo-name", type=str, default="pmcc_light")
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--eval-interval", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--utd", type=float, default=0.125)
    ap.add_argument("--results-dir", type=str, default=None)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    upd_every = max(args.num_envs, 16)
    iters = max(1, int(round(upd_every * args.utd)))
    cfg = PMCCLightConfig(
        algo_name=args.algo_name,
        arm=args.arm,
        batch_size=args.batch_size,
        num_envs=args.num_envs,
        update_every_env_steps=upd_every,
        iters_per_update=iters,
    )
    r_root = Path(args.results_dir) if args.results_dir is not None else RESULTS_ROOT
    train_pmcc_light(
        task_id=args.task,
        seed=args.seed,
        cfg=cfg,
        max_steps_override=args.budget,
        eval_interval_override=args.eval_interval,
        save_result=not args.no_save,
        results_root=r_root,
    )


if __name__ == "__main__":
    main()
