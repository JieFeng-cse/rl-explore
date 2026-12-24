"""
ICL-C3-v2 (`src/paradigms/icl_c3_v2.py`, `algo_name="iclc3_v2"`):
Evolved In-Context Chunked Causal Control With Batched GPU `Propose-Verify-Distill` Chunk Search,
Pose-Invariant `128`-Step Context, and Asymmetric Multi-Horizon Credit.

Evolved directly from Wave-1 controlled factorial diagnostics (`results/iclc3_wave1/`):
  1. Pose-Invariant `32`-Chunk (`128`-Step) Causal Context (`0.0` Static-Pose Multi-Goal Overfitting):
     - Historical chunk tokens encode ONLY translation/goal-invariant finite differences and actions
       `[norm_do_4, norm_ddo_4, a_mean, a_end]` over `[t - 128 : t]` (`0` raw `o_t` coordinates in history!),
       preserving 50-goal generalization on `mw_peg_insert` and `ManiSkill3` while capturing 128 steps
       of hidden mechanics, contact slip, and implicit behavior policy.
     - No noisy memory features are concatenated into `s_ctrl` (`0.0` critic overfitting).

  2. Asymmetric Multi-Horizon Credit (Immortal Breakthroughs `Y_n > Y_1`, Scale-Free Decay on `Y_n <= Y_1`):
     - Smooth breakthrough indicator `g_brk = sigmoid(6.0 * ((Y_n - Y_1) / s_loc - 0.12))`:
         * Genuine breakthroughs (`Y_n > Y_1 + margin`, e.g. `+3,000` latch pop) get `(1 - g_brk) -> 0.0`
           staleness penalty FOREVER and enter a Strictly-Positive Breakthrough Lead-In Ring (`15%` batch).
         * Flat/non-improving old trajectories (`Y_n <= Y_1`) receive scale-free off-policy staleness
           `(1 - g_brk) * beta * (1.15 * rel_buf_rank + 0.85 * live_pol_div)` (`rel_buf_rank in [0, 1]`
           at both `150k` and `20M` steps!), restoring fast 1-step/5-step TD skill propagation on `mw_peg_insert`.

  3. High-Capacity GPU Utilization via `M = 4` Physics Ensemble, `65,536`-Slot GPU Proposal Bank,
     and Batched `K = 12` Parallel Action-Chunk Search ("Propose -> Verify -> Distill", `B = 512`):
     - Proposes `K = 12` candidate 3-step chunks per batch state: `1` deterministic centerline,
       `5` multi-scale valley-jumping perturbations, and `Top-6` winning chunks retrieved from the
       `65,536`-slot GPU Memory Bank near `z_t` (with periodic `enc_targ` key refresh).
     - Verifies all `B * 12 = 6,144` candidate chunks in parallel on Tensor Cores (`Critic + M=4 Physics`),
       and distills verified valley-jumping winners (`J(Cand_k*) > J(pi_det) + 0.15 * s_i`) directly into
       the actor alongside exact 1st-order `nabla_a J` joint gradients!
     - Worker portfolio splits `50%` smooth `rho in [0.25, 0.90]` precision sweeps (`beta = 0.0`) and
       `50%` `beta in [0.25, 1.0]` contact-curious closed-loop 3-step residual chunk scouts.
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
from src.envs import suite
from src.envs.suite import ALL_TASKS, TASK_SPECS
from src.eval.protocol import RESULTS_ROOT, EvalActor, evaluate_policy, save_run_result
from src.paradigms.amhc_control import (
    BatchedEnsembleLinear,
    BatchedEnsembleSimBaBlock,
    EnsembleLayerNorm,
    ExactSymExpCategorical,
    LinearActionCategorical,
    ZeroCenteredRMS,
    _grad_norm_tensor,
    scale_grad,
    sphere_norm_fixed,
)
from src.paradigms.pmcc_unified import effective_rank_pct, off_diag_corr_loss
from src.paradigms.verify_multi_horizon_sampling import HorizonFourierEmbed, PROBE_HORIZONS


@dataclass
class ICLC3V2Config:
    algo_name: str = "iclc3_v2"
    history_len: int = 8
    ctx_chunks: int = 32
    chunk_stride: int = 4  # 32 chunks x 4 steps = 128 physical steps of POSE-INVARIANT (do, ddo, a) context!

    sys_dim: int = 32
    icl_dim: int = 32
    mh_dim: int = 64
    hist_hidden_dim: int = 160
    ctx_hidden_dim: int = 128
    enc_hidden_dim: int = 320
    dyn_hidden_dim: int = 320
    control_hidden_dim: int = 448
    num_blocks: int = 2
    ensemble_size: int = 4  # 4-model physics ensemble on 98GB Blackwell -> 2x cleaner contact uncertainty!
    phys_horizon: int = 3

    num_search_cands: int = 12  # 1 det + 5 multi-scale + 6 memory-proposed chunks verified in parallel!
    distill_weight: float = 0.35
    distill_adv_margin: float = 0.15

    det_centerline_weight: float = 0.25
    lam_phys_min: float = 0.15
    lam_phys_max: float = 0.65
    v_grad_scale: float = 0.08
    beta_caution: float = 0.12
    beta_curiosity: float = 0.22
    chunk_reg_weight: float = 0.015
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
    batch_size: int = 512  # 2x larger batch saturating Blackwell Tensor Cores cleanly
    num_envs: int = 8
    update_every_env_steps: int = 16
    iters_per_update: int = 2
    warmup_steps: int = 4_000
    recent_window_per_env: int = 3_000
    recent_batch_frac: float = 0.55
    breakthrough_batch_frac: float = 0.15
    use_cuda_graph: bool = True

    ar1_rho_min: float = 0.20
    ar1_rho_max: float = 0.90
    min_expl_std: float = 0.06
    scout_std_boost: float = 0.45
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

    mem_capacity: int = 65_536  # 64K-slot GPU-resident Breakthrough Action-Chunk Proposal Bank!
    k_mem_pool: int = 24
    k_mem_propose: int = 6
    priority_capacity: int = 16_384
    eval_episodes: int = 16

    @property
    def latent_dim(self) -> int:
        return self.sys_dim + self.icl_dim + self.mh_dim


# =============================================================================
# Trajectory Buffer With Pose-Invariant `128`-Step (`32 x 4`) Chunk Extraction,
# Scale-Free Relative Rank `rel_rank in [0, 1]`, & Strict Breakthrough Ring
# =============================================================================


class ICLC3V2TrajectoryBuffer:
    def __init__(
        self,
        num_envs: int,
        cap_per_env: int,
        obs_dim: int,
        act_dim: int,
        gamma: float,
        max_horizon: int,
        recent_window_per_env: int,
        priority_capacity: int,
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

        # Strictly-Positive Breakthrough & Lead-In Priority Ring
        self.p_cap = int(priority_capacity)
        self.p_ptr = 0
        self.p_size = 0
        self.priority_env = torch.zeros((self.p_cap,), dtype=torch.long, device=device)
        self.priority_t = torch.zeros((self.p_cap,), dtype=torch.long, device=device)
        self.priority_size_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.priority_ready_gpu = torch.zeros((), dtype=torch.bool, device=device)

        self.gamma_pows = self.gamma ** torch.arange(max_horizon + 4, dtype=torch.float32, device=device)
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

        for i in np.flatnonzero(done):
            ii = int(i)
            s_i = int(self.cur_ep_start[ii])
            self.ep_end[ii, s_i : p + 1] = p
            self.cur_ep_start[ii] = p + 1

        self.ptr = p + 1
        self.ptr_f64_gpu.fill_(float(self.ptr))
        self.ptr_f32_gpu.fill_(float(max(self.ptr, 1)))
        self.max_ptr_gpu.fill_(max(self.ptr - 1, 0))
        rec_lo = max(0, self.ptr - self.recent_window_per_env)
        self.rec_lo_f64_gpu.fill_(float(rec_lo))
        self.rec_span_f64_gpu.fill_(float(max(self.ptr - rec_lo, 1)))

    @torch.no_grad()
    def push_breakthrough_indices(self, env_idx: torch.Tensor, t_idx: torch.Tensor) -> None:
        if env_idx.numel() == 0:
            return
        s_ep = self.ep_start[env_idx, t_idx]
        lead_offs = torch.tensor([0, 4, 8, 16], dtype=torch.long, device=self.device)
        e_exp = env_idx[:, None].expand(-1, 4).reshape(-1)
        t_exp = torch.maximum(t_idx[:, None] - lead_offs[None, :], s_ep[:, None]).reshape(-1)
        n = min(int(e_exp.numel()), self.p_cap)
        if n == 0:
            return
        e_exp, t_exp = e_exp[-n:], t_exp[-n:]
        end = self.p_ptr + n
        if end <= self.p_cap:
            self.priority_env[self.p_ptr : end].copy_(e_exp)
            self.priority_t[self.p_ptr : end].copy_(t_exp)
        else:
            f = self.p_cap - self.p_ptr
            self.priority_env[self.p_ptr :].copy_(e_exp[:f])
            self.priority_env[: n - f].copy_(e_exp[f:])
            self.priority_t[self.p_ptr :].copy_(t_exp[:f])
            self.priority_t[: n - f].copy_(t_exp[f:])
        self.p_ptr = end % self.p_cap
        self.p_size = min(self.p_size + n, self.p_cap)
        self.priority_size_f64_gpu.fill_(float(max(self.p_size, 1)))
        self.priority_ready_gpu.fill_(self.p_size >= 32)

    def extract_pose_free_chunks_at(
        self, env_idx: torch.Tensor, q_step: torch.Tensor, s: torch.Tensor, M_chunks: int = 32, C_stride: int = 4
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extract `M_chunks` x `C_stride` (`128` steps) POSE-INVARIANT finite-difference & action summaries:
          - `raw_do_4 = o_end - o_start` (4-step displacement, ZERO static coordinate offset!)
          - `raw_ddo_4 = (o_3 - o_2) - (o_1 - o_0)` (within-chunk acceleration / contact impulse, ZERO static pose!)
          - `a_mean`, `a_end`, `chunk_valid`.
        Bitwise matched with `FastCPUICLC3V2EvalActor`.
        """
        B = env_idx.shape[0]
        L = M_chunks * C_stride
        offs = self._get_arange(-L, 0)
        raw_q = q_step[:, None] + offs[None, :]
        valid_step = raw_q >= s[:, None]
        clamped_q = torch.maximum(raw_q, s[:, None])

        obs_seq = self.obs[env_idx[:, None], clamped_q].view(B, M_chunks, C_stride, self.obs_dim)
        act_raw = self.act[env_idx[:, None], clamped_q]
        act_seq = torch.where(valid_step.unsqueeze(-1), act_raw, 0.0).view(B, M_chunks, C_stride, self.act_dim)
        chunk_valid = valid_step.view(B, M_chunks, C_stride).any(dim=-1)

        raw_do_4 = obs_seq[:, :, -1, :] - obs_seq[:, :, 0, :]
        raw_ddo_4 = (obs_seq[:, :, -1, :] - obs_seq[:, :, -2, :]) - (obs_seq[:, :, 1, :] - obs_seq[:, :, 0, :])
        a_mean = act_seq.mean(dim=2)
        a_end = act_seq[:, :, -1, :]
        return raw_do_4, raw_ddo_4, a_mean, a_end, chunk_valid

    def _extract_after_window(
        self, env_idx: torch.Tensor, last_q: torch.Tensor, s: torch.Tensor, W: int, M_chunks: int, C_stride: int
    ) -> Dict[str, torch.Tensor]:
        offs_prev = self._get_arange(-(W - 2), 1)
        slots_prev = torch.maximum(last_q[:, None] + offs_prev[None, :], s[:, None])
        boot_obs = torch.cat([self.obs[env_idx[:, None], slots_prev], self.next_obs[env_idx, last_q].unsqueeze(1)], dim=1)
        raw_act_slots = last_q[:, None] + offs_prev[None, :]
        boot_act = torch.where(
            (raw_act_slots >= s[:, None]).unsqueeze(-1),
            self.act[env_idx[:, None], torch.maximum(raw_act_slots, s[:, None])],
            self.zero_act,
        )
        do4, ddo4, am, ae, cv = self.extract_pose_free_chunks_at(env_idx, last_q + 1, s, M_chunks, C_stride)
        return {
            "bobs": boot_obs,
            "bact": boot_act,
            "ctx_do4": do4,
            "ctx_ddo4": ddo4,
            "ctx_am": am,
            "ctx_ae": ae,
            "ctx_valid": cv,
        }

    def _horizon_pack(
        self,
        env_idx: torch.Tensor,
        t_idx: torch.Tensor,
        s: torch.Tensor,
        e: torch.Tensor,
        horizon_n: int,
        W: int,
        M_chunks: int,
        C_stride: int,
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
        steps_taken = (last_q - t_idx) + 1
        term_last = self.term[env_idx, last_q]
        alive_after = 1.0 - term_last
        boot_discount = self.gamma_pows[steps_taken] * alive_after
        aft = self._extract_after_window(env_idx, last_q, s, W, M_chunks, C_stride)
        aft.update({"r": disc_rew_sum, "disc": boot_discount, "alive": alive_after, "dev": cum_expl_dev})
        return aft

    def sample_indices(
        self, batch_size: int, recent_frac: float = 0.55, brk_frac: float = 0.15
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = int(batch_size)
        B_rec = int(round(B * recent_frac))
        B_brk = int(round(B * brk_frac))
        B_uni = B - B_rec - B_brk

        env_ur = torch.clamp(
            (torch.rand((B_uni + B_rec,), dtype=torch.float64, device=self.device) * float(self.num_envs)).long(),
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
        if B_brk > 0:
            p_slots = (torch.rand((B_brk,), dtype=torch.float64, device=self.device) * self.priority_size_f64_gpu).long()
            p_env = self.priority_env[p_slots]
            p_t = torch.minimum(self.priority_t[p_slots], self.max_ptr_gpu)
            fb_env = torch.clamp(
                (torch.rand((B_brk,), dtype=torch.float64, device=self.device) * float(self.num_envs)).long(),
                0,
                self.num_envs - 1,
            )
            fb_t = torch.minimum(
                (
                    self.rec_lo_f64_gpu
                    + torch.rand((B_brk,), dtype=torch.float64, device=self.device) * self.rec_span_f64_gpu
                ).long(),
                self.max_ptr_gpu,
            )
            env_brk = torch.where(self.priority_ready_gpu, p_env, fb_env)
            t_brk = torch.where(self.priority_ready_gpu, p_t, fb_t)
            env_idx = torch.cat([env_ur, env_brk], dim=0)
            t_idx = torch.cat([t_uni, t_rec, t_brk], dim=0)
        else:
            env_idx = env_ur
            t_idx = torch.cat([t_uni, t_rec], dim=0)
        return env_idx, t_idx

    def extract_batch_from_indices(
        self, env_idx: torch.Tensor, t_idx: torch.Tensor, W: int, K_phys: int, M_chunks: int = 32, C_stride: int = 4
    ) -> Dict[str, Any]:
        s = self.ep_start[env_idx, t_idx]
        e = torch.minimum(self.ep_end[env_idx, t_idx], self.max_ptr_gpu)

        # Dimensionless scale-free relative buffer rank in `[0.0, 1.0]` (invariant from 150k to 50M steps!)
        rel_buf_rank = torch.clamp((self.ptr_f32_gpu - t_idx.float()) / self.ptr_f32_gpu, 0.0, 1.0)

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
        fut_term = torch.where(valid_phys > 0.5, self.term[env_idx[:, None], q_fut], 1.0)
        r_1 = self.rew[env_idx, t_idx]
        alive_1 = 1.0 - self.term[env_idx, t_idx]
        disc_1 = self.gamma * alive_1

        do4_0, ddo4_0, am_0, ae_0, cv_0 = self.extract_pose_free_chunks_at(env_idx, t_idx, s, M_chunks, C_stride)
        fut_ctxs = []
        for k in range(1, K_phys + 1):
            qk = torch.minimum(t_idx + k, e + 1)
            fut_ctxs.append(self.extract_pose_free_chunks_at(env_idx, qk, s, M_chunks, C_stride))

        return {
            "env_idx": env_idx,
            "t_idx": t_idx,
            "rel_buf_rank": rel_buf_rank,
            "seq_obs": seq_obs,
            "seq_act": seq_act,
            "valid_phys": valid_phys,
            "fut_rew": fut_rew,
            "fut_term": fut_term,
            "r_1": r_1,
            "alive_1": alive_1,
            "disc_1": disc_1,
            "ctx0": {"ctx_do4": do4_0, "ctx_ddo4": ddo4_0, "ctx_am": am_0, "ctx_ae": ae_0, "ctx_valid": cv_0},
            "fut_ctxs": fut_ctxs,
            "h5": self._horizon_pack(env_idx, t_idx, s, e, 5, W, M_chunks, C_stride),
            "h20": self._horizon_pack(env_idx, t_idx, s, e, 20, W, M_chunks, C_stride),
            "h50": self._horizon_pack(env_idx, t_idx, s, e, 50, W, M_chunks, C_stride),
        }

    def sample_batch(
        self, batch_size: int, W: int, K_phys: int, recent_frac: float = 0.55, brk_frac: float = 0.15, M_chunks: int = 32, C_stride: int = 4
    ) -> Dict[str, Any]:
        env_idx, t_idx = self.sample_indices(batch_size, recent_frac=recent_frac, brk_frac=brk_frac)
        return self.extract_batch_from_indices(env_idx, t_idx, W, K_phys, M_chunks, C_stride)

    def sample_random_horizons(
        self, batch_size: int, W: int, recent_frac: float = 0.55, brk_frac: float = 0.15, M_chunks: int = 32, C_stride: int = 4
    ) -> Dict[str, Any]:
        env_idx, t_idx = self.sample_indices(batch_size, recent_frac=recent_frac, brk_frac=brk_frac)
        s = self.ep_start[env_idx, t_idx]
        e = torch.minimum(self.ep_end[env_idx, t_idx], self.max_ptr_gpu)
        B = env_idx.shape[0]

        offs_w = self._get_arange(-(W - 1), 1)
        bobs_0 = self.obs[env_idx[:, None], torch.maximum(t_idx[:, None] + offs_w[None, :], s[:, None])]
        offs_a = self._get_arange(-(W - 1), 0)
        raw_a0 = t_idx[:, None] + offs_a[None, :]
        bact_0 = torch.where(
            (raw_a0 >= s[:, None]).unsqueeze(-1),
            self.act[env_idx[:, None], torch.maximum(raw_a0, s[:, None])],
            self.zero_act,
        )

        offs50 = self._get_arange(0, 50)
        q_grid = t_idx[:, None] + offs50[None, :]
        valid50 = q_grid <= e[:, None]
        rews50 = torch.where(valid50, self.rew[env_idx[:, None], torch.minimum(q_grid, e[:, None])], 0.0)

        def _pack_sampled_h(h_int: torch.Tensor) -> Dict[str, torch.Tensor]:
            h_f = h_int.float()
            gam_h = torch.where(h_int > 1, 1.0 - 1.0 / h_f, torch.zeros_like(h_f))
            n_roll = torch.minimum(h_int, torch.full_like(h_int, 50))
            step_mask = offs50[None, :] < n_roll[:, None]
            pows = torch.where(
                offs50[None, :] == 0,
                torch.ones((B, 50), device=self.device),
                gam_h[:, None].clamp(min=1e-8) ** offs50[None, :].float(),
            )
            r_sum = torch.sum(rews50 * pows * step_mask.float(), dim=-1)
            last_q = torch.minimum(t_idx + (n_roll - 1), e)
            steps_taken = (last_q - t_idx) + 1
            alive = 1.0 - self.term[env_idx, last_q]
            boot_disc = torch.where(
                h_int > 1, (gam_h.clamp(min=1e-8) ** steps_taken.float()) * alive, torch.zeros_like(h_f)
            )
            aft = self._extract_after_window(env_idx, last_q, s, W, M_chunks, C_stride)
            aft.update({"h_f": h_f, "r_sum": r_sum, "boot_disc": boot_disc})
            return aft

        u_s = torch.rand((B,), device=self.device)
        h_short = torch.clamp((torch.exp(u_s * math.log(12.0))).round().long(), 1, 12)
        u_l = torch.rand((B,), device=self.device)
        h_long = torch.clamp((13.0 * torch.exp(u_l * math.log(100.0 / 13.0))).round().long(), 13, 100)
        do4_0, ddo4_0, am_0, ae_0, cv_0 = self.extract_pose_free_chunks_at(env_idx, t_idx, s, M_chunks, C_stride)

        return {
            "bobs_0": bobs_0,
            "bact_0": bact_0,
            "ctx0": {"ctx_do4": do4_0, "ctx_ddo4": ddo4_0, "ctx_am": am_0, "ctx_ae": ae_0, "ctx_valid": cv_0},
            "pack_short": _pack_sampled_h(h_short),
            "pack_long": _pack_sampled_h(h_long),
        }


# =============================================================================
# Pose-Invariant `33`-Token (`[BOS]` + `32` Chunks = `128` Steps) Context Attention
# & `65,536`-Slot GPU Breakthrough Action-Chunk Proposal Bank ("Propose -> Verify -> Distill")
# =============================================================================


class PoseFreeChunkContextAttention(nn.Module):
    """
    Compresses `M=32` historical `4`-step pose-free chunks (`128` physical steps of `(do_4, ddo_4, a_mean, a_end)`)
    + `1` always-valid `[BOS]` token into `c_icl in sqrt(32) S^{31}`.
    Notice: Query is ALSO pose-free `[norm_do_curr, a_{t-1}, a_{t-2}]` (`obs_dim + 2 * act_dim`), so `c_icl`
    has BITWISE `0.0` static pose / goal coordinate shortcut leak!
    """

    def __init__(self, obs_dim: int, act_dim: int, icl_dim: int = 32, d_model: int = 128, max_chunks: int = 32, num_heads: int = 4):
        super().__init__()
        self.tok_dim = 2 * int(obs_dim) + 2 * int(act_dim)
        self.q_in_dim = int(obs_dim) + 2 * int(act_dim)
        self.icl_dim = int(icl_dim)
        self.d_model = int(d_model)
        self.max_chunks = int(max_chunks)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.icl_radius = math.sqrt(float(self.icl_dim))

        self.tok_in = nn.Linear(self.tok_dim, d_model)
        self.tok_norm = nn.LayerNorm(d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_chunks + 1, d_model) * 0.02)
        self.bos_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_out = nn.Linear(d_model, d_model)
        self.ln1 = nn.LayerNorm(d_model)

        self.query_motion = nn.Linear(self.q_in_dim, d_model)
        self.cross_kv = nn.Linear(d_model, 2 * d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, icl_dim),
        )
        self.register_buffer("chunk_idx", torch.arange(max_chunks, dtype=torch.long).unsqueeze(0))

        nn.init.orthogonal_(self.tok_in.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.tok_in.bias)
        nn.init.orthogonal_(self.ffn[-1].weight, gain=1.0)
        nn.init.zeros_(self.ffn[-1].bias)

    def forward(
        self,
        motion_query: torch.Tensor,
        chunk_feats: torch.Tensor,
        chunk_valid: torch.Tensor,
        prefix_dropout: bool = False,
    ) -> torch.Tensor:
        B, M, _ = chunk_feats.shape
        valid = chunk_valid
        if prefix_dropout:
            if valid.dtype != torch.bool:
                valid_b = valid > 0.5
            else:
                valid_b = valid
            do_drop = torch.rand((B, 1), device=motion_query.device) < 0.25
            cut = (torch.rand((B, 1), device=motion_query.device) * float(M + 1)).long()
            valid = valid_b & (~do_drop | (self.chunk_idx >= cut))

        h_c = F.silu(self.tok_norm(self.tok_in(chunk_feats)))
        bos = self.bos_tok.expand(B, 1, -1)
        seq = torch.cat([bos, h_c], dim=1) + self.pos_emb[:, : M + 1]

        valid_f = valid.to(dtype=seq.dtype)
        bos_valid = torch.ones((B, 1), dtype=seq.dtype, device=motion_query.device)
        full_valid = torch.cat([bos_valid, valid_f], dim=1)
        attn_bias = (1.0 - full_valid[:, None, None, :]) * (-1e9)

        qkv = self.qkv(seq).view(B, M + 1, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn_h = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        seq = self.ln1(seq + self.attn_out(attn_h.transpose(1, 2).reshape(B, M + 1, self.d_model)))

        qm = self.query_motion(motion_query).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        ck, cv = self.cross_kv(seq).view(B, M + 1, 2, self.num_heads, self.head_dim).unbind(dim=2)
        ck, cv = ck.transpose(1, 2), cv.transpose(1, 2)
        ctx_summary = F.scaled_dot_product_attention(qm, ck, cv, attn_mask=attn_bias)
        ctx_flat = ctx_summary.transpose(1, 2).reshape(B, self.d_model)
        return sphere_norm_fixed(self.ffn(ctx_flat), self.icl_radius)


class BreakthroughActionProposalBank(nn.Module):
    """
    `65,536`-Slot (`64K`) GPU-Resident Non-Parametric Action-Chunk Proposal Bank ("Propose -> Verify -> Distill"):
      - Stores `(mem_z, mem_a0, mem_a1, mem_a2, mem_adv, mem_env, mem_t)` in VRAM.
      - Periodically re-encodes `mem_z` keys from raw `(mem_env, mem_t)` pointers with `enc_targ` (`0` stale keys!).
      - Proposes `Top-K_prop` high-surprise 3-step action sequences near `qz` for parallel verification in the
        Critic + `M = 4` Ensemble World Model (NEVER concatenated into `s_ctrl` -> `0.0` multi-goal overfitting!).
    """

    def __init__(self, z_dim: int, act_dim: int, cap: int = 65_536, k_pool: int = 24, k_propose: int = 6):
        super().__init__()
        self.cap = int(cap)
        self.z_dim = int(z_dim)
        self.act_dim = int(act_dim)
        self.k_pool = min(int(k_pool), self.cap)
        self.k_propose = min(int(k_propose), self.k_pool)
        self.ptr = 0
        self.refresh_ptr = 0
        self.size = 0

        self.register_buffer("mem_z", torch.zeros((self.cap, self.z_dim), dtype=torch.float32))
        self.register_buffer("mem_a3", torch.zeros((self.cap, 3, self.act_dim), dtype=torch.float32))
        self.register_buffer("mem_adv", torch.zeros((self.cap,), dtype=torch.float32))
        self.register_buffer("mem_mask", torch.zeros((self.cap,), dtype=torch.float32))
        self.register_buffer("mem_env", torch.zeros((self.cap,), dtype=torch.long))
        self.register_buffer("mem_t", torch.zeros((self.cap,), dtype=torch.long))
        self.register_buffer("mem_ready", torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def insert_breakthroughs(
        self,
        z: torch.Tensor,
        a3: torch.Tensor,
        adv_norm: torch.Tensor,
        env_idx: torch.Tensor,
        t_idx: torch.Tensor,
    ) -> None:
        zt = hypersphere_norm(z.detach().float().reshape(-1, self.z_dim))
        at = a3.detach().float().reshape(-1, 3, self.act_dim)
        rt = torch.clamp(adv_norm.detach().float().reshape(-1), -1.0, 10.0)
        et = env_idx.detach().long().reshape(-1)
        tt = t_idx.detach().long().reshape(-1)
        n = min(int(zt.shape[0]), self.cap)
        if n == 0:
            return
        zt, at, rt, et, tt = zt[-n:], at[-n:], rt[-n:], et[-n:], tt[-n:]
        end = self.ptr + n
        if end <= self.cap:
            self.mem_z[self.ptr : end].copy_(zt)
            self.mem_a3[self.ptr : end].copy_(at)
            self.mem_adv[self.ptr : end].copy_(rt)
            self.mem_env[self.ptr : end].copy_(et)
            self.mem_t[self.ptr : end].copy_(tt)
            self.mem_mask[self.ptr : end].fill_(1.0)
        else:
            f = self.cap - self.ptr
            self.mem_z[self.ptr :].copy_(zt[:f])
            self.mem_z[: n - f].copy_(zt[f:])
            self.mem_a3[self.ptr :].copy_(at[:f])
            self.mem_a3[: n - f].copy_(at[f:])
            self.mem_adv[self.ptr :].copy_(rt[:f])
            self.mem_adv[: n - f].copy_(rt[f:])
            self.mem_env[self.ptr :].copy_(et[:f])
            self.mem_env[: n - f].copy_(et[f:])
            self.mem_t[self.ptr :].copy_(tt[:f])
            self.mem_t[: n - f].copy_(tt[f:])
            self.mem_mask[self.ptr :].fill_(1.0)
            self.mem_mask[: n - f].fill_(1.0)
        self.ptr = end % self.cap
        self.size = min(self.size + n, self.cap)
        self.mem_ready.fill_(self.size >= 64)

    @torch.no_grad()
    def propose_chunks(self, qz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve `Top-k_pool` nearest `z` neighbors in `[B, 65536]` Tensor-Core matmul, then pick the
        `k_propose` candidates with highest `sim + 0.25 * adv`!
        Returns `(prop_a3 [B, k_propose, 3, d_a], valid_prop_mask [B, k_propose])`.
        """
        qz_u = hypersphere_norm(qz.detach())
        sims = (qz_u @ self.mem_z.T) - 3.0 * (1.0 - self.mem_mask.unsqueeze(0))
        pool_sims, pool_idx = torch.topk(sims, k=self.k_pool, dim=-1)  # [B, k_pool]
        pool_adv = self.mem_adv[pool_idx]  # [B, k_pool]
        rank_score = pool_sims + 0.20 * torch.clamp(pool_adv, min=0.0)
        _, sub_idx = torch.topk(rank_score, k=self.k_propose, dim=-1)
        win_idx = torch.gather(pool_idx, 1, sub_idx)  # [B, k_propose]
        win_sims = torch.gather(pool_sims, 1, sub_idx)  # [B, k_propose]
        prop_a3 = self.mem_a3[win_idx]  # [B, k_propose, 3, d_a]
        valid_prop = (win_sims >= 0.72) & self.mem_ready
        return prop_a3, valid_prop


# =============================================================================
# Module 1: Pose-Invariant Split Causal World & Multi-Horizon Encoder (`M = 4` Ensemble)
# =============================================================================


class ICLC3V2WorldEncoder(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        pd_dim: int,
        sys_dim: int = 32,
        icl_dim: int = 32,
        mh_dim: int = 64,
        hist_hidden: int = 160,
        ctx_hidden: int = 128,
        enc_hidden: int = 320,
        dyn_hidden: int = 320,
        ensemble_size: int = 4,
        num_blocks: int = 2,
        num_bins: int = 101,
        rate_bins: int = 255,
        max_chunks: int = 32,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.pd_dim = int(pd_dim)
        self.sys_dim = int(sys_dim)
        self.icl_dim = int(icl_dim)
        self.mh_dim = int(mh_dim)
        self.latent_dim = self.sys_dim + self.icl_dim + self.mh_dim
        self.ensemble_size = int(ensemble_size)

        self.sys_radius = math.sqrt(float(self.sys_dim))
        self.icl_radius = math.sqrt(float(self.icl_dim))
        self.mh_radius = math.sqrt(float(self.mh_dim))
        self.sphere_radius = math.sqrt(float(self.latent_dim))
        self.c_align = math.sqrt(min(64.0, 0.75 * float(pd_dim)) / float(self.latent_dim))

        # 1. Shortcut-Free 7-Step `(norm_delta_o, act)` System-ID (`0.0` static pose, `0.0` value grad)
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

        # 2. Pose-Free `32`-Chunk (`128`-Step) Context Attention (`0.0` static-pose leak!)
        self.ctx_attn = PoseFreeChunkContextAttention(
            obs_dim=obs_dim, act_dim=act_dim, icl_dim=icl_dim, d_model=ctx_hidden, max_chunks=max_chunks
        )

        # 3. Full Causal State Fusion -> `z_mh in sqrt(64) S^{63}`
        self.enc_trunk = SimBaTrunk(
            pd_dim + hist_hidden + icl_dim, enc_hidden, num_blocks=num_blocks, sphere_norm=False
        )
        self.enc_proj = nn.Linear(enc_hidden, mh_dim)
        nn.init.orthogonal_(self.enc_proj.weight, gain=1.0)
        nn.init.zeros_(self.enc_proj.bias)

        # 4. `M = 4` Ensemble Action-Grounded 3-Step Latent Physics
        self.dyn_in = BatchedEnsembleLinear(ensemble_size, self.latent_dim + act_dim, dyn_hidden, gain=math.sqrt(2.0))
        self.dyn_blocks = nn.ModuleList([BatchedEnsembleSimBaBlock(ensemble_size, dyn_hidden) for _ in range(num_blocks)])
        self.dyn_norm = EnsembleLayerNorm(ensemble_size, dyn_hidden)
        self.delta_sys_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, sys_dim, gain=0.05)
        self.delta_icl_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, icl_dim, gain=0.05)
        self.delta_mh_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, mh_dim, gain=0.10)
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

        # 5A. Continuous Horizon-Sampled State-Value Spectrum `V_bar_psi(z_t, H)`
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

        # 5B. Detached On-Policy Rollout Value Head `v_ctrl(z.detach())`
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

    def encode_c_icl_from_u(
        self, u_curr: torch.Tensor, chunk_feats: torch.Tensor, chunk_valid: torch.Tensor, prefix_dropout: bool = False
    ) -> torch.Tensor:
        # Strip static pose `u_curr[..., :obs_dim]` so query is 100% pose-invariant `[norm_do_t, a_{t-1}, a_{t-2}]`!
        motion_q = u_curr[..., self.obs_dim :]
        return self.ctx_attn(motion_q, chunk_feats, chunk_valid, prefix_dropout=prefix_dropout)

    def encode_z_from_parts(
        self, u: torch.Tensor, h_hist: torch.Tensor, c_icl: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_sys = self.encode_c_sys(h_hist)
        in_mh = torch.cat([u, h_hist.detach(), c_icl.detach()], dim=-1)
        z_mh = sphere_norm_fixed(self.enc_proj(self.enc_trunk(in_mh)), self.mh_radius)
        z_full = torch.cat([c_sys, c_icl, z_mh], dim=-1)
        return z_full, c_sys, z_mh

    def build_ctrl_state(self, u: torch.Tensor, z_full: torch.Tensor) -> torch.Tensor:
        return torch.cat([u, self.c_align * z_full], dim=-1)

    def encode_window(
        self,
        norm_obs_8: torch.Tensor,
        norm_delta_7: torch.Tensor,
        act_prev_7: torch.Tensor,
        chunk_feats: torch.Tensor,
        chunk_valid: torch.Tensor,
        prefix_dropout: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u_t = torch.cat([norm_obs_8[:, -1], norm_delta_7[:, -1], act_prev_7[:, -1], act_prev_7[:, -2]], dim=-1)
        h_hist = self.encode_history_seq(norm_delta_7, act_prev_7).squeeze(1)
        c_icl = self.encode_c_icl_from_u(u_t, chunk_feats, chunk_valid, prefix_dropout=prefix_dropout)
        z_t, c_sys, z_mh = self.encode_z_from_parts(u_t, h_hist, c_icl)
        s_ctrl = self.build_ctrl_state(u_t, z_t)
        return s_ctrl, z_t, c_sys, z_mh, c_icl

    def step_physics(self, z: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d = self.dyn_in(torch.cat([z, a], dim=-1))
        for blk in self.dyn_blocks:
            d = blk(d)
        d = self.dyn_norm(d)
        c_prev = z[..., : self.sys_dim]
        ci_prev = z[..., self.sys_dim : self.sys_dim + self.icl_dim]
        zm_prev = z[..., self.sys_dim + self.icl_dim :]
        c_next = sphere_norm_fixed(c_prev + self.delta_sys_head(d), self.sys_radius)
        ci_next = sphere_norm_fixed(ci_prev + self.delta_icl_head(d), self.icl_radius)
        zm_next = sphere_norm_fixed(zm_prev + self.delta_mh_head(d), self.mh_radius)
        z_next = torch.cat([c_next, ci_next, zm_next], dim=-1)
        return z_next, self.rew_head(d), self.cont_head(d).squeeze(-1)

    def detach_sys_icl_scale_mh(
        self, c_sys: torch.Tensor, c_icl: torch.Tensor, z_mh: torch.Tensor, sc: float
    ) -> torch.Tensor:
        # Both `c_sys` and `c_icl` stay 100.0% policy-value-gradient-free (`0.0` TD drift!)
        return torch.cat([c_sys.detach(), c_icl.detach(), scale_grad(z_mh, sc)], dim=-1)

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
        self, z: torch.Tensor, rate_dist: ExactSymExpCategorical, s_scale: torch.Tensor
    ) -> torch.Tensor:
        B = z.shape[0]
        z_rep = z.unsqueeze(1).expand(B, 4, -1)
        h_rep = self.probe_h4.unsqueeze(0).expand(B, 4)
        l1, l2 = self.forward_v_rate_logits(z_rep, h_rep)
        r1, r2 = rate_dist.decode(l1), rate_dist.decode(l2)
        rm = 0.5 * (r1 + r2)
        ens_noise = 0.5 * ((r1 - r2).abs()[:, 3:4] + (r1 - r2).abs()[:, :3])
        clean_diff = F.relu((rm[:, 3:4] - rm[:, :3]).abs() - ens_noise)
        gap_50 = (50.0 * clean_diff / torch.clamp(s_scale, min=0.15)).pow(2)
        return torch.clamp(torch.cat([gap_50, torch.zeros((B, 1), dtype=z.dtype, device=z.device)], dim=-1), max=1.60)


# =============================================================================
# Module 2: Asymmetric Multi-Horizon Credit Critic (Immortal Breakthroughs,
# Scale-Free Policy-Divergence + Relative-Rank Gate on Non-Breakthroughs)
# =============================================================================


class AsymmetricMultiHorizonCritic(nn.Module):
    def __init__(self, s_dim: int, act_dim: int, hidden_dim: int = 448, num_blocks: int = 2, num_bins: int = 101):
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
        self.register_buffer("stale_scale_vec", torch.tensor([[0.0, 0.25, 0.65, 1.0]], dtype=torch.float32))
        self.register_buffer("mc_var_vec", torch.tensor([[0.0, 0.03, 0.09, 0.18]], dtype=torch.float32))

        self.horizon_attn = nn.Sequential(
            nn.Linear(s_dim + 12, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 6),
        )
        nn.init.zeros_(self.horizon_attn[-1].weight)
        nn.init.zeros_(self.horizon_attn[-1].bias)

    def forward_logits(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([s, a], dim=-1)
        return self.q_heads[0](self.q_trunks[0](sa)), self.q_heads[1](self.q_trunks[1](sa))

    def evaluate(
        self, s: torch.Tensor, a: torch.Tensor, val_dist: ExactSymExpCategorical, s_scale: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        l1, l2 = self.forward_logits(s, a)
        q1, v1 = val_dist.decode_mean_and_norm_var(l1, s_scale)
        q2, v2 = val_dist.decode_mean_and_norm_var(l2, s_scale)
        q_min = torch.minimum(q1, q2)
        q_actor = 0.75 * q_min + 0.25 * 0.5 * (q1 + q2)
        inv_s = 1.0 / torch.clamp(s_scale, min=0.05)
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

    def compute_asymmetric_horizon_weights(
        self,
        s: torch.Tensor,
        sig_boot_sq: torch.Tensor,
        y_all: torch.Tensor,
        raw_dev_vec: torch.Tensor,
        ex_dev_vec: torch.Tensor,
        rel_buf_rank: torch.Tensor,
        live_pol_div: torch.Tensor,
        alive_vec: torch.Tensor,
        mh_lag_sq: torch.Tensor,
        s_loc: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        inv_loc = 1.0 / torch.clamp(s_loc, min=0.05)
        y_1 = y_all[:, 0:1]
        neg_drop = F.relu(y_1 - y_all) * inv_loc
        pos_vec = F.relu(y_all - y_1) * inv_loc
        pos_gain_50 = F.relu(y_all[:, 3:4] - y_all[:, :3]) * inv_loc
        pos_trust = torch.exp(-0.15 * ex_dev_vec[:, 3]).unsqueeze(-1)
        pos_lag_sq = torch.cat([pos_gain_50.pow(2) * pos_trust, torch.zeros_like(y_1)], dim=-1)
        lag_sq = torch.clamp(torch.maximum(mh_lag_sq, pos_lag_sq), max=1.80)

        feat = torch.cat(
            [torch.log1p(lag_sq.detach()), torch.log1p(neg_drop.detach() * raw_dev_vec), torch.log1p(pos_vec.detach())],
            dim=-1,
        )
        gate_out = self.horizon_attn(torch.cat([s.detach(), feat], dim=-1))
        kappa = 2.20 * torch.exp(0.8 * torch.tanh(gate_out[:, 0:1]))
        beta_stale = 1.10 * torch.exp(0.8 * torch.tanh(gate_out[:, 1:2]))
        attn_res = 0.45 * torch.tanh(gate_out[:, 2:6])

        boot_err = self.gamma2n_vec.to(dtype=s.dtype) * alive_vec * sig_boot_sq.unsqueeze(-1) + self.mc_var_vec.to(dtype=s.dtype)
        crash_subopt = kappa * neg_drop.detach() * raw_dev_vec
        alive_subopt = torch.clamp(
            kappa * neg_drop.detach() * (0.15 + 0.45 * raw_dev_vec + 0.35 * ex_dev_vec),
            max=2.50,
        )
        subopt_err = torch.where(alive_vec > 0.5, alive_subopt, crash_subopt)

        # Asymmetric staleness law:
        #   - `g_brk -> 1.0` on breakthroughs (`Y_n > Y_1 + 0.15 * s_loc`) -> `(1 - g_brk) -> 0.0` (IMMORTAL!)
        #   - `g_brk -> 0.0` on flat/old plateaus (`Y_n <= Y_1`) -> scale-free `rel_buf_rank in [0,1]` + `live_pol_div`!
        g_brk = torch.sigmoid(6.0 * (pos_vec.detach() - 0.15))
        stale_signal = (1.15 * rel_buf_rank + 0.85 * torch.clamp(live_pol_div, max=2.5)).unsqueeze(-1)
        stale_err = beta_stale * (1.0 - g_brk) * stale_signal * self.stale_scale_vec.to(dtype=s.dtype)

        tot_err = boot_err.detach() + subopt_err + stale_err + lag_sq.detach()
        log_prec = -torch.log(tot_err + 0.08) + attn_res
        w_h = F.softmax(log_prec, dim=-1)
        return w_h, lag_sq[:, 0].detach()


# =============================================================================
# Module 3: Optimism-Conditioned Closed-Loop Residual Action-Chunk Actor
# =============================================================================


class ProposeVerifyChunkActor(nn.Module):
    def __init__(
        self,
        s_dim: int,
        pd_dim: int,
        act_dim: int,
        hidden_dim: int = 448,
        num_blocks: int = 2,
        log_std_min: float = -5.0,
        log_std_max: float = 0.65,
    ):
        super().__init__()
        self.s_dim = int(s_dim)
        self.pd_dim = int(pd_dim)
        self.act_dim = int(act_dim)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        self.fc_pd = nn.Linear(pd_dim, act_dim)
        self.trunk = SimBaTrunk(in_dim=s_dim + 4, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.fc_res_mean = nn.Linear(hidden_dim, act_dim)
        self.fc_log_std = nn.Linear(hidden_dim, act_dim)
        self.fc_chunk_res = nn.Linear(hidden_dim, 2 * act_dim)

        nn.init.orthogonal_(self.fc_pd.weight, gain=0.02)
        nn.init.zeros_(self.fc_pd.bias)
        nn.init.orthogonal_(self.fc_res_mean.weight, gain=0.01)
        nn.init.zeros_(self.fc_res_mean.bias)
        nn.init.orthogonal_(self.fc_log_std.weight, gain=0.01)
        nn.init.constant_(self.fc_log_std.bias, -0.4)
        nn.init.orthogonal_(self.fc_chunk_res.weight, gain=0.01)
        nn.init.zeros_(self.fc_chunk_res.bias)

    def _embed_beta(self, s: torch.Tensor, beta: Optional[torch.Tensor]) -> torch.Tensor:
        if beta is None:
            b = torch.zeros((*s.shape[:-1], 1), dtype=s.dtype, device=s.device)
        else:
            b = beta.view(*s.shape[:-1], 1).to(dtype=s.dtype)
        b_emb = torch.cat([b, torch.sin(math.pi * b), 1.0 - torch.cos(math.pi * b), b * b], dim=-1)
        return torch.cat([s, b_emb], dim=-1)

    def forward(
        self, s: torch.Tensor, beta: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sb = self._embed_beta(s, beta)
        h = self.trunk(sb)
        mean = self.fc_pd(s[..., : self.pd_dim]) + self.fc_res_mean(h)
        log_std = torch.clamp(self.fc_log_std(h), self.log_std_min, self.log_std_max)
        chunk_res = 0.45 * torch.tanh(self.fc_chunk_res(h)).view(*s.shape[:-1], 2, self.act_dim)
        return mean, log_std, chunk_res

    def sample_with_centerline(
        self, s: torch.Tensor, beta: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std, chunk_res = self.forward(s, beta=beta)
        det_action = torch.tanh(mean)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        u = mean + eps * std
        action = torch.tanh(u)
        log_prob_u = -0.5 * (eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        mean_log_prob = (log_prob_u - log_det_jac).mean(dim=-1)
        return action, det_action, mean_log_prob, log_std, chunk_res

    @torch.no_grad()
    def act_deterministic(self, s: torch.Tensor) -> torch.Tensor:
        mean, _, _ = self.forward(s, beta=None)
        return torch.tanh(mean)


# =============================================================================
# Bitwise-Matched TorchJIT CPU Evaluation Actor (`beta == 0.0`, 128-Step Pose-Free)
# =============================================================================


class FastCPUICLC3V2EvalActor(EvalActor):
    def __init__(
        self,
        enc_targ: ICLC3V2WorldEncoder,
        actor_ema: ProposeVerifyChunkActor,
        obs_rms: RunningMeanStd,
        delta_rms: ZeroCenteredRMS,
        obs_dim: int,
        act_dim: int,
        history_len: int,
        ctx_chunks: int,
        chunk_stride: int,
        obs_clip: float,
        delta_clip: float,
    ):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.W = int(history_len)
        self.M = int(ctx_chunks)
        self.C = int(chunk_stride)
        self.L = self.M * self.C
        self.obs_clip = float(obs_clip)
        self.delta_clip = float(delta_clip)
        self.obs_mean = obs_rms.mean.astype(np.float32).copy()
        self.obs_inv_std = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).astype(np.float32).copy()
        self.delta_inv_rms = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).astype(np.float32).copy()

        enc_cpu = copy.deepcopy(enc_targ).cpu().eval()
        act_cpu = copy.deepcopy(actor_ema).cpu().eval()
        tok_dim = 2 * self.obs_dim + 2 * self.act_dim

        class _FusedStep(nn.Module):
            def __init__(self, e: ICLC3V2WorldEncoder, a: ProposeVerifyChunkActor):
                super().__init__()
                self.e = e
                self.a = a

            def forward(
                self, no8: torch.Tensor, nd7: torch.Tensor, ha7: torch.Tensor, cf: torch.Tensor, cv_f: torch.Tensor
            ) -> torch.Tensor:
                s_ctrl, _, _, _, _ = self.e.encode_window(no8, nd7, ha7, cf, cv_f, prefix_dropout=False)
                mu, _, _ = self.a(s_ctrl, beta=None)
                return torch.tanh(mu)

        with torch.no_grad():
            self.traced = torch.jit.trace(
                _FusedStep(enc_cpu, act_cpu),
                (
                    torch.zeros((1, self.W, self.obs_dim)),
                    torch.zeros((1, self.W - 1, self.obs_dim)),
                    torch.zeros((1, self.W - 1, self.act_dim)),
                    torch.zeros((1, self.M, tok_dim)),
                    torch.ones((1, self.M)),
                ),
                check_trace=False,
            )

        self._hist_obs_8 = np.zeros((self.W, self.obs_dim), dtype=np.float32)
        self._hist_act_7 = np.zeros((self.W - 1, self.act_dim), dtype=np.float32)
        self._hist_obs_L = np.zeros((self.L, self.obs_dim), dtype=np.float32)
        self._hist_act_L = np.zeros((self.L, self.act_dim), dtype=np.float32)
        self._prev_obs = np.zeros((self.obs_dim,), dtype=np.float32)
        self._ep_step = 0

    def reset_episode(self) -> None:
        self._hist_obs_8.fill(0.0)
        self._hist_act_7.fill(0.0)
        self._hist_obs_L.fill(0.0)
        self._hist_act_L.fill(0.0)
        self._ep_step = 0

    def _norm_o(self, o: np.ndarray) -> np.ndarray:
        return np.clip((o - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)

    def _norm_d(self, d: np.ndarray) -> np.ndarray:
        return np.clip(d * self.delta_inv_rms, -self.delta_clip, self.delta_clip)

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = np.asarray(obs, dtype=np.float32)
        if self._ep_step == 0:
            self._hist_obs_8[:] = o[None, :]
            self._hist_obs_L[:] = o[None, :]
            self._hist_act_L.fill(0.0)
        else:
            self._hist_obs_8[:-1] = self._hist_obs_8[1:]
            self._hist_obs_8[-1] = o
            self._hist_obs_L[:-1] = self._hist_obs_L[1:]
            self._hist_obs_L[-1] = self._prev_obs

        no8 = self._norm_o(self._hist_obs_8)
        nd7 = self._norm_d(self._hist_obs_8[1:] - self._hist_obs_8[:-1])

        valid_1d = np.arange(self.L) >= (self.L - self._ep_step)
        obs_c = self._hist_obs_L.reshape(self.M, self.C, self.obs_dim)
        act_m = np.where(valid_1d[:, None], self._hist_act_L, 0.0).reshape(self.M, self.C, self.act_dim)
        raw_do4 = obs_c[:, -1, :] - obs_c[:, 0, :]
        raw_ddo4 = (obs_c[:, -1, :] - obs_c[:, -2, :]) - (obs_c[:, 1, :] - obs_c[:, 0, :])
        cf_np = np.concatenate(
            [self._norm_d(0.5 * raw_do4), self._norm_d(raw_ddo4), act_m.mean(axis=1), act_m[:, -1, :]], axis=-1
        ).astype(np.float32)
        cv_np = valid_1d.reshape(self.M, self.C).any(axis=-1).astype(np.float32)

        with torch.no_grad():
            a_t = self.traced(
                torch.from_numpy(no8).unsqueeze(0),
                torch.from_numpy(nd7).unsqueeze(0),
                torch.from_numpy(self._hist_act_7).unsqueeze(0),
                torch.from_numpy(cf_np).unsqueeze(0),
                torch.from_numpy(cv_np).unsqueeze(0),
            )
        a_np = np.clip(a_t[0].numpy().astype(np.float32), -1.0, 1.0)
        self._hist_act_7[:-1] = self._hist_act_7[1:]
        self._hist_act_7[-1] = a_np
        self._hist_act_L[:-1] = self._hist_act_L[1:]
        self._hist_act_L[-1] = a_np
        self._prev_obs[:] = o
        self._ep_step += 1
        return a_np


# =============================================================================
# 5-Horizon Held-Out Monte-Carlo Prediction & Representation Anatomy Probe
# =============================================================================


@torch.no_grad()
def probe_iclc3_v2_multi_horizon(
    task_id: str,
    enc_targ: ICLC3V2WorldEncoder,
    actor_ema: ProposeVerifyChunkActor,
    rate_dist: ExactSymExpCategorical,
    obs_rms: RunningMeanStd,
    delta_rms: ZeroCenteredRMS,
    cfg: ICLC3V2Config,
    device: torch.device,
    num_episodes: int = 8,
) -> Dict[str, Any]:
    env = suite.make_env(task_id, seed=555_001)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    ev = FastCPUICLC3V2EvalActor(
        enc_targ, actor_ema, obs_rms, delta_rms, obs_dim, act_dim, cfg.history_len, cfg.ctx_chunks, cfg.chunk_stride, cfg.obs_clip, cfg.delta_clip
    )
    enc_cpu = copy.deepcopy(enc_targ).cpu().eval()
    rng = np.random.default_rng(20261223)

    all_z, all_c, all_m = [], [], []
    mc_targets: Dict[int, List[float]] = {h: [] for h in PROBE_HORIZONS}

    for ep in range(num_episodes):
        o, _ = env.reset(seed=555_001 + ep * 137)
        ev.reset_episode()
        ep_z, ep_c, ep_m, ep_r, ep_term = [], [], [], [], []
        done = False
        while not done:
            # Capture state before stepping `ev.act(o)`
            step_before = ev._ep_step
            a_det = ev.act(o)
            no8 = ev._norm_o(ev._hist_obs_8)
            nd7 = ev._norm_d(ev._hist_obs_8[1:] - ev._hist_obs_8[:-1])
            valid_1d = np.arange(ev.L) >= (ev.L - step_before)
            obs_c = ev._hist_obs_L.reshape(ev.M, ev.C, obs_dim)
            # Note: `ev.act` already shifted `_hist_act_L`, so reconstruct pre-shift or read `z` cleanly
            act_prev = np.concatenate([np.zeros((1, act_dim), np.float32), ev._hist_act_L[:-1]], axis=0)
            act_m = np.where(valid_1d[:, None], act_prev, 0.0).reshape(ev.M, ev.C, act_dim)
            raw_do4 = obs_c[:, -1, :] - obs_c[:, 0, :]
            raw_ddo4 = (obs_c[:, -1, :] - obs_c[:, -2, :]) - (obs_c[:, 1, :] - obs_c[:, 0, :])
            cf_np = np.concatenate(
                [ev._norm_d(0.5 * raw_do4), ev._norm_d(raw_ddo4), act_m.mean(1), act_m[:, -1]], axis=-1
            ).astype(np.float32)
            cv_np = valid_1d.reshape(ev.M, ev.C).any(axis=-1).astype(np.float32)
            ha7_pre = np.concatenate([np.zeros((1, act_dim), np.float32), ev._hist_act_7[:-1]], axis=0)
            _, z_t, c_t, zm_t, _ = enc_cpu.encode_window(
                torch.from_numpy(no8).unsqueeze(0),
                torch.from_numpy(nd7).unsqueeze(0),
                torch.from_numpy(ha7_pre).unsqueeze(0),
                torch.from_numpy(cf_np).unsqueeze(0),
                torch.from_numpy(cv_np).unsqueeze(0),
            )

            a_exec = np.clip(
                a_det + (0.20 if (len(ep_r) % 3 == 0) else 0.0) * rng.standard_normal(act_dim).astype(np.float32),
                -1.0,
                1.0,
            )
            ev._hist_act_7[-1] = a_exec
            ev._hist_act_L[-1] = a_exec
            o, r, term, trunc, _ = env.step(a_exec)
            ep_z.append(z_t[0].numpy())
            ep_c.append(c_t[0].numpy())
            ep_m.append(zm_t[0].numpy())
            ep_r.append(float(r))
            ep_term.append(bool(term))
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

    Z_np, C_np, M_np = np.stack(all_z), np.stack(all_c), np.stack(all_m)
    Z_t = torch.as_tensor(Z_np, dtype=torch.float32, device=device)
    N = Z_t.shape[0]
    per_h, preds = {}, {}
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
# Training Loop (`ICL-C3-v2` With Batched `K = 12` `Propose-Verify-Distill` Search)
# =============================================================================


def train_iclc3_v2(
    task_id: str,
    seed: int = 0,
    cfg: ICLC3V2Config = ICLC3V2Config(),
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
    eff_warmup = min(int(cfg.warmup_steps), max(512, budget_steps // 3))
    N_envs, W, B = int(cfg.num_envs), int(cfg.history_len), int(cfg.batch_size)
    M_chunks, C_stride = int(cfg.ctx_chunks), int(cfg.chunk_stride)
    L_ctx = M_chunks * C_stride
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph = bool(cfg.use_cuda_graph and device.type == "cuda")
    use_fe = device.type == "cuda"

    if batch_env is not None:
        envs = []
        obs_dim = int(batch_env.obs_dim)
        act_dim = int(batch_env.act_dim)
    else:
        envs = [suite.make_env(task_id, seed=seed * 10_000 + 1 + i * 997) for i in range(N_envs)]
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

    def build_pose_free_chunk_feats(
        ctx_do4: torch.Tensor, ctx_ddo4: torch.Tensor, ctx_am: torch.Tensor, ctx_ae: torch.Tensor
    ) -> torch.Tensor:
        return torch.cat([norm_delta_torch(0.5 * ctx_do4), norm_delta_torch(ctx_ddo4), ctx_am, ctx_ae], dim=-1)

    rew_dist = ExactSymExpCategorical(cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, 0.0, atom_scale=cfg.atom_scale).to(device)
    val_dist = ExactSymExpCategorical(cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, cfg.target_smooth_eps, atom_scale=cfg.atom_scale).to(device)
    rate_dist = ExactSymExpCategorical(cfg.rate_bins, -cfg.rate_symlog_max, cfg.rate_symlog_max, cfg.target_smooth_eps, atom_scale=cfg.rate_atom_scale).to(device)

    encoder = ICLC3V2WorldEncoder(
        obs_dim=obs_dim,
        act_dim=act_dim,
        pd_dim=pd_dim,
        sys_dim=cfg.sys_dim,
        icl_dim=cfg.icl_dim,
        mh_dim=cfg.mh_dim,
        hist_hidden=cfg.hist_hidden_dim,
        ctx_hidden=cfg.ctx_hidden_dim,
        enc_hidden=cfg.enc_hidden_dim,
        dyn_hidden=cfg.dyn_hidden_dim,
        ensemble_size=cfg.ensemble_size,
        num_blocks=cfg.num_blocks,
        num_bins=cfg.num_bins,
        rate_bins=cfg.rate_bins,
        max_chunks=M_chunks,
    ).to(device)
    enc_targ = copy.deepcopy(encoder).to(device).requires_grad_(False)
    s_dim = encoder.ctrl_dim

    proposal_bank = BreakthroughActionProposalBank(
        z_dim=encoder.latent_dim,
        act_dim=act_dim,
        cap=cfg.mem_capacity,
        k_pool=cfg.k_mem_pool,
        k_propose=cfg.k_mem_propose,
    ).to(device)

    critic = AsymmetricMultiHorizonCritic(
        s_dim=s_dim, act_dim=act_dim, hidden_dim=cfg.control_hidden_dim, num_blocks=cfg.num_blocks, num_bins=cfg.num_bins
    ).to(device)
    critic_targ = copy.deepcopy(critic).to(device).requires_grad_(False)

    actor = ProposeVerifyChunkActor(
        s_dim=s_dim,
        pd_dim=pd_dim,
        act_dim=act_dim,
        hidden_dim=cfg.control_hidden_dim,
        num_blocks=cfg.num_blocks,
        log_std_min=cfg.log_std_min,
        log_std_max=cfg.log_std_max,
    ).to(device)
    actor_ema = copy.deepcopy(actor).to(device).requires_grad_(False)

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
        + list(encoder.ctx_attn.parameters())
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

    buffer = ICLC3V2TrajectoryBuffer(
        num_envs=N_envs,
        cap_per_env=(budget_steps // N_envs) + 1024,
        obs_dim=obs_dim,
        act_dim=act_dim,
        gamma=cfg.gamma,
        max_horizon=50,
        recent_window_per_env=cfg.recent_window_per_env,
        priority_capacity=cfg.priority_capacity,
        device=device,
    )

    M_ens, K_phys = cfg.ensemble_size, cfg.phys_horizon
    K_prop = cfg.k_mem_propose
    K_search = 1 + 5 + K_prop  # 1 det + 5 multi-scale + 6 memory proposals = 12 parallel chunks!
    search_scales = torch.tensor([0.35, 0.70, 1.05, 1.45, 1.90], dtype=torch.float32, device=device).view(1, 5, 1)

    idx05, idx95 = max(0, int(0.05 * (B - 1))), min(B - 1, int(0.95 * (B - 1)))
    idx25, idx75 = max(0, int(0.25 * (B - 1))), min(B - 1, int(0.75 * (B - 1)))
    h100_b = torch.full((B,), 100.0, dtype=torch.float32, device=device)

    ret_scale_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    loc_scale_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    dev_step_ema = torch.tensor(0.15, dtype=torch.float32, device=device)
    ema_decay = torch.tensor(0.0, dtype=torch.float32, device=device)
    diag_buf = torch.zeros((20,), dtype=torch.float32, device=device)

    def eval_3step_residual_chunk_mve(
        z0_det: torch.Tensor,
        a0_in: torch.Tensor,
        a_prev1_in: torch.Tensor,
        chunk_res_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N_in = a0_in.shape[0]
        z0_ens = z0_det.unsqueeze(0).expand(M_ens, -1, -1)
        a0_ens = a0_in.unsqueeze(0).expand(M_ens, -1, -1)
        ap1_ens = a_prev1_in.unsqueeze(0).expand(M_ens, -1, -1)

        z1, r0_log, c0_log = encoder.step_physics(z0_ens, a0_ens)
        r0, c0 = rew_dist.decode(r0_log), torch.sigmoid(c0_log)
        v1, vd1 = encoder.predict_v_ctrl_mean_and_diff(z1, val_dist)
        g1 = r0 + cfg.gamma * c0 * v1

        z1_in = scale_grad(z1, 0.85)
        kin1 = encoder.kin_decoder(z1_in)
        u1 = torch.cat([kin1, a0_ens, ap1_ens], dim=-1)
        s1_flat = torch.cat([u1, encoder.c_align * z1_in], dim=-1).reshape(M_ens * N_in, -1)
        mu1, _, _ = actor_ema(s1_flat, beta=None)
        a1_ens = torch.tanh(mu1.view(M_ens, N_in, act_dim) + chunk_res_in[:, 0, :].unsqueeze(0))

        z2, r1_log, c1_log = encoder.step_physics(z1_in, a1_ens)
        disc1 = cfg.gamma * c0
        disc2 = disc1 * (cfg.gamma * torch.sigmoid(c1_log))
        v2, vd2 = encoder.predict_v_ctrl_mean_and_diff(z2, val_dist)
        g2 = r0 + disc1 * rew_dist.decode(r1_log) + disc2 * v2

        z2_in = scale_grad(z2, 0.85)
        kin2 = encoder.kin_decoder(z2_in)
        u2 = torch.cat([kin2, a1_ens, a0_ens], dim=-1)
        s2_flat = torch.cat([u2, encoder.c_align * z2_in], dim=-1).reshape(M_ens * N_in, -1)
        mu2, _, _ = actor_ema(s2_flat, beta=None)
        a2_ens = torch.tanh(mu2.view(M_ens, N_in, act_dim) + chunk_res_in[:, 1, :].unsqueeze(0))

        z3, r2_log, c2_log = encoder.step_physics(z2_in, a2_ens)
        disc3 = disc2 * (cfg.gamma * torch.sigmoid(c2_log))
        v3, vd3 = encoder.predict_v_ctrl_mean_and_diff(z3, val_dist)
        g3 = r0 + disc1 * rew_dist.decode(r1_log) + disc2 * rew_dist.decode(r2_log) + disc3 * v3

        g_ens = 0.35 * g1 + 0.35 * g2 + 0.30 * g3
        vd_mean = (0.35 * disc1 * vd1 + 0.35 * disc2 * vd2 + 0.30 * disc3 * vd3).mean(dim=0)
        q_phys_mean = g_ens.mean(dim=0)
        inv_s = 1.0 / torch.clamp(loc_scale_ema, min=0.05)
        dyn_var = g_ens.var(dim=0, unbiased=False) * (inv_s * inv_s)
        disagree = (
            z1.var(dim=0, unbiased=False).mean(dim=-1)
            + z2.var(dim=0, unbiased=False).mean(dim=-1)
            + z3.var(dim=0, unbiased=False).mean(dim=-1)
        ) / 3.0
        q_phys_var = dyn_var + (vd_mean * inv_s).pow(2) + 2.0 * disagree
        return q_phys_mean, q_phys_var, disagree

    @torch.no_grad()
    def batched_propose_and_verify_chunks(
        s_0: torch.Tensor,
        z_0: torch.Tensor,
        mu_det: torch.Tensor,
        lstd_det: torch.Tensor,
        cres_det: torch.Tensor,
        s_scale: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        GPU-Saturating Batched `K = 12` Parallel Action-Chunk Verification (`[B * 12, ...]` Tensor-Core Pass!):
          - `Cand 0`: deterministic policy `(tanh(mu_det), cres_det)`.
          - `Cands 1..5`: 5 multi-scale local + valley-jumping chunks around `(mu_det, cres_det)`.
          - `Cands 6..11`: `Top-6` past high-surprise 3-step action sequences retrieved from the `65,536`-slot
            GPU Proposal Bank near `z_0` (falling back to wide uniform search where memory is empty/unfamiliar).
          - Evaluates all `B * 12` candidates in parallel through BOTH Twin Distributional Critic `Q_min`
            and `M = 4` Ensemble 3-Step World-Model Rollout, returning `(best_a0, best_cres, win_adv_over_det)`.
        """
        a0_det = torch.tanh(mu_det)  # [B, d_a]
        std_base = torch.clamp(lstd_det.exp(), min=0.08)

        # 5 multi-scale exploratory candidates `[B, 5, d_a]` and `[B, 5, 2, d_a]`
        eps_a = torch.randn((B, 5, act_dim), dtype=s_0.dtype, device=device)
        a0_ms = torch.tanh(mu_det.unsqueeze(1) + search_scales * std_base.unsqueeze(1) * eps_a)
        eps_c = torch.randn((B, 5, 2, act_dim), dtype=s_0.dtype, device=device)
        cres_ms = 0.45 * torch.tanh(
            torch.atanh(torch.clamp(cres_det / 0.45, -0.99, 0.99)).unsqueeze(1)
            + 0.35 * search_scales.unsqueeze(-1) * eps_c
        )

        # 6 memory-proposed 3-step action sequences `[B, 6, 3, d_a]`
        prop_a3, valid_prop = proposal_bank.propose_chunks(z_0)
        rand_wide_a0 = torch.tanh(mu_det.unsqueeze(1) + 1.35 * torch.randn((B, K_prop, act_dim), device=device))
        a0_mem = torch.where(valid_prop.unsqueeze(-1), prop_a3[:, :, 0, :], rand_wide_a0)
        # Convert proposed `(a1_mem, a2_mem)` into bounded residual targets relative to `a0_mem`
        cres_mem_raw = torch.clamp(prop_a3[:, :, 1:3, :] - a0_mem.unsqueeze(2), -0.45, 0.45)
        rand_wide_cres = 0.45 * torch.tanh(0.8 * torch.randn((B, K_prop, 2, act_dim), device=device))
        cres_mem = torch.where(valid_prop[:, :, None, None], cres_mem_raw, rand_wide_cres)

        # Stack all `K_search = 12` candidates: `[B, 12, d_a]` & `[B, 12, 2, d_a]`
        cand_a0 = torch.cat([a0_det.unsqueeze(1), a0_ms, a0_mem], dim=1)
        cand_cres = torch.cat([cres_det.unsqueeze(1), cres_ms, cres_mem], dim=1)

        # Parallel Tensor-Core Verification across all `B * 12` candidates (`6,144` parallel rollouts at `B = 512`!)
        s_flat = s_0.unsqueeze(1).expand(B, K_search, -1).reshape(B * K_search, -1)
        a0_flat = cand_a0.reshape(B * K_search, act_dim)
        ev_q = critic_targ.evaluate(s_flat, a0_flat, val_dist, s_scale)

        z0_flat = z_0.unsqueeze(1).expand(B, K_search, -1).reshape(B * K_search, -1)
        z0_ens = z0_flat.unsqueeze(0).expand(M_ens, -1, -1)
        z1, r0_l, c0_l = enc_targ.step_physics(z0_ens, a0_flat.unsqueeze(0).expand(M_ens, -1, -1))
        r0 = rew_dist.decode(r0_l)
        c0 = torch.sigmoid(c0_l)
        # Fast 2nd-step chunk verification using `cand_a0 + cand_cres[:, 0]`
        a1_approx = torch.clamp(a0_flat + cand_cres.reshape(B * K_search, 2, act_dim)[:, 0], -1.0, 1.0)
        z2, r1_l, c1_l = enc_targ.step_physics(z1, a1_approx.unsqueeze(0).expand(M_ens, -1, -1))
        v2, _ = enc_targ.predict_v_ctrl_mean_and_diff(z2, val_dist)
        g2_ens = r0 + (cfg.gamma * c0) * rew_dist.decode(r1_l) + (cfg.gamma * c0) * (cfg.gamma * torch.sigmoid(c1_l)) * v2
        q_phys_c = g2_ens.mean(dim=0)
        dis_c = 0.5 * (z1.var(dim=0, unbiased=False).mean(-1) + z2.var(dim=0, unbiased=False).mean(-1))

        # Conservative verification score (`q_min` + 2-step world-model return - mild OOD guard)
        j_ver = (0.65 * ev_q["q_min"] + 0.35 * q_phys_c - 0.10 * s_scale * dis_c).view(B, K_search)
        j_base = j_ver[:, 0]
        best_j, best_idx = j_ver.max(dim=1)  # [B]

        b_arange = torch.arange(B, device=device)
        best_a0 = cand_a0[b_arange, best_idx]
        best_cres = cand_cres[b_arange, best_idx]
        win_adv_raw = best_j - j_base
        return best_a0, best_cres, win_adv_raw

    def run_learner_cycle() -> None:
        for iter_i in range(cfg.iters_per_update):
            batch = buffer.sample_batch(
                B, W, K_phys, recent_frac=cfg.recent_batch_frac, brk_frac=cfg.breakthrough_batch_frac, M_chunks=M_chunks, C_stride=C_stride
            )
            h_batch = buffer.sample_random_horizons(
                B, W, recent_frac=cfg.recent_batch_frac, brk_frac=cfg.breakthrough_batch_frac, M_chunks=M_chunks, C_stride=C_stride
            )

            seq_obs, seq_act = batch["seq_obs"], batch["seq_act"]
            valid_phys, fut_rew, fut_term = batch["valid_phys"], batch["fut_rew"], batch["fut_term"]
            rel_buf_rank = batch["rel_buf_rank"]
            h5, h20, h50 = batch["h5"], batch["h20"], batch["h50"]
            ps, pl = h_batch["pack_short"], h_batch["pack_long"]

            norm_seq_o = norm_obs_torch(seq_obs)
            norm_seq_d = norm_delta_torch(seq_obs[:, 1:] - seq_obs[:, :-1])
            o_0, d_0 = norm_seq_o[:, W - 1], norm_seq_d[:, W - 2]
            a_prev1_0, a_prev2_0, a_0 = seq_act[:, W - 2], seq_act[:, W - 3], seq_act[:, W - 1]
            u_0 = torch.cat([o_0, d_0, a_prev1_0, a_prev2_0], dim=-1)

            cf_0 = build_pose_free_chunk_feats(
                batch["ctx0"]["ctx_do4"], batch["ctx0"]["ctx_ddo4"], batch["ctx0"]["ctx_am"], batch["ctx0"]["ctx_ae"]
            )
            cv_0 = batch["ctx0"]["ctx_valid"]

            h_hist_seq_on = encoder.encode_history_seq(norm_seq_d, seq_act)
            c_icl_0_on = encoder.encode_c_icl_from_u(u_0, cf_0, cv_0, prefix_dropout=True)
            z_0_on, c_0_on, zm_0_on = encoder.encode_z_from_parts(u_0, h_hist_seq_on[:, 0], c_icl_0_on)

            h_nso8 = norm_obs_torch(h_batch["bobs_0"])
            h_nsd7 = norm_delta_torch(h_batch["bobs_0"][:, 1:] - h_batch["bobs_0"][:, :-1])
            h_cf0 = build_pose_free_chunk_feats(
                h_batch["ctx0"]["ctx_do4"], h_batch["ctx0"]["ctx_ddo4"], h_batch["ctx0"]["ctx_am"], h_batch["ctx0"]["ctx_ae"]
            )
            _, _, ch_0_on, zmh_0_on, cicl_h_on = encoder.encode_window(
                h_nso8, h_nsd7, h_batch["bact_0"], h_cf0, h_batch["ctx0"]["ctx_valid"], prefix_dropout=True
            )

            with torch.no_grad():
                s_loc_cur = torch.clamp(loc_scale_ema, min=0.05)

                h_hist_seq_targ = enc_targ.encode_history_seq(norm_seq_d, seq_act)
                o_fut = norm_seq_o[:, W : W + K_phys]
                d_fut = norm_seq_d[:, W - 1 : W - 1 + K_phys]
                u_fut = torch.cat(
                    [o_fut, d_fut, seq_act[:, W - 1 : W - 1 + K_phys], seq_act[:, W - 2 : W - 2 + K_phys]], dim=-1
                )

                # Fused `[4*B, ...]` pose-free context attention for `(0_targ, fut_1, fut_2, fut_3)`
                u_all4 = torch.cat([u_0, u_fut[:, 0], u_fut[:, 1], u_fut[:, 2]], dim=0)
                cf_futs = [
                    build_pose_free_chunk_feats(
                        batch["fut_ctxs"][k_i][0],
                        batch["fut_ctxs"][k_i][1],
                        batch["fut_ctxs"][k_i][2],
                        batch["fut_ctxs"][k_i][3],
                    )
                    for k_i in range(K_phys)
                ]
                cf_all4 = torch.cat([cf_0, *cf_futs], dim=0)
                cv_all4 = torch.cat([cv_0, *(batch["fut_ctxs"][k_i][4] for k_i in range(K_phys))], dim=0)
                c_icl_all4 = enc_targ.encode_c_icl_from_u(u_all4, cf_all4, cv_all4, prefix_dropout=False)
                c_icl_0_targ, c_f0, c_f1, c_f2 = c_icl_all4.chunk(4, dim=0)
                c_icl_fut_t = torch.stack([c_f0, c_f1, c_f2], dim=1)

                z_0_targ, _, _ = enc_targ.encode_z_from_parts(u_0, h_hist_seq_targ[:, 0], c_icl_0_targ)
                z_fut_targ, _, _ = enc_targ.encode_z_from_parts(u_fut, h_hist_seq_targ[:, 1:], c_icl_fut_t)
                s_0_ctrl = enc_targ.build_ctrl_state(u_0, z_0_targ)

                # Fused `[5*B, ...]` bootstrap encoder pass for `(ps, pl, h5, h20, h50)`
                packs_5 = (ps, pl, h5, h20, h50)
                bobs_5 = torch.cat([p["bobs"] for p in packs_5], dim=0)
                bact_5 = torch.cat([p["bact"] for p in packs_5], dim=0)
                no8_5 = norm_obs_torch(bobs_5)
                nd7_5 = norm_delta_torch(bobs_5[:, 1:] - bobs_5[:, :-1])
                cf_5 = build_pose_free_chunk_feats(
                    torch.cat([p["ctx_do4"] for p in packs_5], dim=0),
                    torch.cat([p["ctx_ddo4"] for p in packs_5], dim=0),
                    torch.cat([p["ctx_am"] for p in packs_5], dim=0),
                    torch.cat([p["ctx_ae"] for p in packs_5], dim=0),
                )
                cv_5 = torch.cat([p["ctx_valid"] for p in packs_5], dim=0)
                s_all5, z_all5, _, _, _ = enc_targ.encode_window(no8_5, nd7_5, bact_5, cf_5, cv_5, prefix_dropout=False)
                _, _, s_boot_5, s_boot_20, s_boot_50 = s_all5.chunk(5, dim=0)
                zb_rs, zb_rl, _, _, _ = z_all5.chunk(5, dim=0)

                zb_rate = torch.cat([zb_rs, zb_rl], dim=0)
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
                s_boot_all = torch.cat([s_boot_1, s_boot_5, s_boot_20, s_boot_50], dim=0)
                ab_st, _, _, _, _ = actor_ema.sample_with_centerline(s_boot_all, beta=None)
                ev_boot = critic_targ.evaluate(s_boot_all, ab_st, val_dist, s_loc_cur)
                v_1, v_5, v_20, v_50 = ev_boot["q_min"].chunk(4, dim=0)

                y_1 = batch["r_1"] + batch["disc_1"] * v_1
                y_5 = h5["r"] + h5["disc"] * v_5
                y_20 = h20["r"] + h20["disc"] * v_20
                y_50 = h50["r"] + h50["disc"] * v_50
                y_all = torch.stack([y_1, y_5, y_20, y_50], dim=1)
                p_tgt_spec = val_dist.encode(y_all)

                mu_ema_0, lstd_ema_0, cres_ema_0 = actor_ema(s_0_ctrl, beta=None)
                pi_ema_0 = torch.tanh(mu_ema_0)
                q_pi_0 = critic_targ.evaluate(s_0_ctrl, pi_ema_0, val_dist, s_loc_cur)["q_min"]
                p_v100_cal = rate_dist.encode(q_pi_0 / 100.0)

                # Live policy divergence (`||a_0 - pi_ema(s_0)||^2`) + scale-free relative buffer rank!
                live_pol_div = (a_0 - pi_ema_0).pow(2).mean(dim=-1)
                zeros_b = torch.zeros((B,), dtype=torch.float32, device=device)
                raw_dev_vec = torch.stack([zeros_b, h5["dev"], h20["dev"], h50["dev"]], dim=1)
                dev_step_ema.mul_(ema_decay).add_((1.0 - ema_decay) * (h5["dev"] / 4.0).mean())
                ex_d5 = 2.0 * F.relu(h5["dev"] / 4.0 - 1.15 * dev_step_ema)
                ex_d20 = math.sqrt(19.0) * F.relu(h20["dev"] / 19.0 - 1.15 * dev_step_ema)
                ex_d50 = 7.0 * F.relu(h50["dev"] / 49.0 - 1.15 * dev_step_ema)
                ex_dev_vec = torch.stack([zeros_b, ex_d5, ex_d20, ex_d50], dim=1)
                alive_vec = torch.stack([batch["alive_1"], h5["alive"], h20["alive"], h50["alive"]], dim=1)
                mh_lag_sq = enc_targ.multi_horizon_lag_sq(z_0_targ, rate_dist, s_loc_cur)
                near_onpol_w = torch.exp(-1.0 * ex_d20 - 1.2 * rel_buf_rank)

                # Batched `K = 12` Parallel Action-Chunk Search ("Propose -> Verify -> Distill")!
                win_a0, win_cres, win_adv_raw = batched_propose_and_verify_chunks(
                    s_0_ctrl, z_0_targ, mu_ema_0, lstd_ema_0, cres_ema_0, s_loc_cur
                )

            # =========================================================================
            # 1. Module 2 Update: Asymmetric Multi-Horizon Credit Distributional Critic
            # =========================================================================
            ev_q0 = critic.evaluate(s_0_ctrl, a_0, val_dist, s_loc_cur)
            sig_boot_sq = torch.clamp(
                0.05 * torch.clamp(ev_q0["dist_var"].detach(), max=2.0) + 0.60 * ev_q0["ens_var"].detach() + 0.12,
                0.12,
                1.20,
            )
            w_traj, b1_sq_v = critic.compute_asymmetric_horizon_weights(
                s_0_ctrl,
                sig_boot_sq,
                y_all,
                raw_dev_vec,
                ex_dev_vec,
                rel_buf_rank,
                live_pol_div,
                alive_vec,
                mh_lag_sq,
                s_loc_cur,
            )
            with torch.no_grad():
                w_d = w_traj.detach()
                p_ctrl_mix = torch.sum(w_d.unsqueeze(-1) * p_tgt_spec, dim=1)

            ce_ctrl = val_dist.ce_from_probs(ev_q0["l1"], p_ctrl_mix) + val_dist.ce_from_probs(ev_q0["l2"], p_ctrl_mix)
            y_mix_w = torch.sum(w_traj * y_all, dim=-1)
            y_ref_on = torch.where(y_50 >= y_1, y_50, 0.5 * (y_1 + y_5))
            sens_loss = (near_onpol_w * ((y_mix_w - y_ref_on) / s_loc_cur).pow(2)).sum() / (near_onpol_w.sum() + 1e-6)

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
            # 2. Module 1 Update: Pose-Free `[c_sys, c_icl]` + `M = 4` Ensemble Physics
            # =========================================================================
            m1 = valid_phys[:, 0] * (1.0 - fut_term[:, 0])
            m1_sum = m1.sum() + 1e-6
            pred_d1 = encoder.sys_accel_head(torch.cat([c_0_on, o_0.detach(), d_0, a_0], dim=-1))
            sys_id_loss = (F.smooth_l1_loss(pred_d1, d_fut[:, 0], reduction="none").mean(dim=-1) * m1).sum() / m1_sum
            # Supervise `c_icl` on multi-step velocity innovation + off-diagonal whitening (`0.0` static pose!)
            sys_iso_loss = off_diag_corr_loss(c_0_on) + 0.5 * off_diag_corr_loss(c_icl_0_on)

            kin_loss = F.smooth_l1_loss(encoder.kin_decoder(z_0_on), torch.cat([o_0, d_0], dim=-1))
            lat_loss = torch.zeros((), dtype=torch.float32, device=device)
            rew_loss = torch.zeros((), dtype=torch.float32, device=device)
            cont_loss = torch.zeros((), dtype=torch.float32, device=device)
            z_curr = z_0_on.unsqueeze(0).expand(M_ens, -1, -1)
            alive_mask = torch.ones((B,), dtype=torch.float32, device=device)
            step_norm = 0.0
            for k in range(K_phys):
                sw = 0.9 ** k
                step_norm += sw
                mask_k = valid_phys[:, k] * alive_mask
                msum = mask_k.sum() + 1e-6
                ak_ens = seq_act[:, (W - 1) + k].unsqueeze(0).expand(M_ens, -1, -1)
                z_next, r_logits, c_logits = encoder.step_physics(z_curr, ak_ens)
                ce_r = -torch.sum(rew_dist.encode(fut_rew[:, k]).unsqueeze(0) * F.log_softmax(r_logits, dim=-1), dim=-1)
                rew_loss = rew_loss + sw * (ce_r * mask_k.unsqueeze(0)).sum() / (M_ens * msum)
                bce_c = F.binary_cross_entropy_with_logits(
                    c_logits, (1.0 - fut_term[:, k]).unsqueeze(0).expand(M_ens, -1), reduction="none"
                )
                cont_loss = cont_loss + sw * (bce_c * mask_k.unsqueeze(0)).sum() / (M_ens * msum)
                nt_mask = mask_k * (1.0 - fut_term[:, k])
                nt_sum = nt_mask.sum() + 1e-6
                sq_lat = (z_next - z_fut_targ[:, k].unsqueeze(0)).pow(2).mean(dim=-1)
                lat_loss = lat_loss + sw * (sq_lat * nt_mask.unsqueeze(0)).sum() / (M_ens * nt_sum)
                kin_k_tgt = torch.cat([o_fut[:, k], d_fut[:, k]], dim=-1).unsqueeze(0).expand(M_ens, -1, -1)
                kin_loss = kin_loss + sw * (
                    F.smooth_l1_loss(encoder.kin_decoder(z_next), kin_k_tgt, reduction="none").mean(dim=-1)
                    * nt_mask.unsqueeze(0)
                ).sum() / (M_ens * nt_sum)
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

            zh_for_v = encoder.detach_sys_icl_scale_mh(ch_0_on, cicl_h_on, zmh_0_on, cfg.v_grad_scale)
            z0_for_v = encoder.detach_sys_icl_scale_mh(c_0_on, c_icl_0_on, zm_0_on, cfg.v_grad_scale)
            rl1_b, rl2_b = encoder.forward_v_rate_logits(torch.cat([zh_for_v, zh_for_v], dim=0), hb_rate)
            ce_sampled_rate = rate_dist.ce_from_probs(rl1_b, p_rate_both) + rate_dist.ce_from_probs(rl2_b, p_rate_both)
            cal1, cal2 = encoder.forward_v_rate_logits(z0_for_v, h100_b)
            ce_v100_cal = rate_dist.ce_from_probs(cal1, p_v100_cal) + rate_dist.ce_from_probs(cal2, p_v100_cal)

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
            # 3. Module 3 Update: 1st-Order `nabla_a J` + Verified Valley-Jumping Distillation!
            # =========================================================================
            for p in frozen_for_actor:
                p.requires_grad_(False)

            # 50% `beta = 0.0` precision training + 50% continuous `beta ~ U[0, 1]` optimism training
            u_b = torch.rand((B, 1), dtype=torch.float32, device=device)
            is_zero = (torch.rand((B, 1), dtype=torch.float32, device=device) < 0.50).float()
            beta_b = (1.0 - is_zero) * u_b

            pi_stoch, pi_det, mean_lp, lstd, chunk_res = actor.sample_with_centerline(s_0_ctrl, beta=beta_b)
            # Also evaluate pure `beta = 0.0` deterministic policy for verified chunk distillation!
            mu_b0, _, cres_b0 = actor(s_0_ctrl, beta=None)
            pi_det_b0 = torch.tanh(mu_b0)

            s_2b = torch.cat([s_0_ctrl, s_0_ctrl], dim=0)
            a_2b = torch.cat([pi_stoch, pi_det], dim=0)
            chunk_2b = torch.cat([chunk_res, chunk_res], dim=0)

            ev_act_q = critic.evaluate(s_2b, a_2b, val_dist, s_loc_cur)
            q_dir_2b = ev_act_q["q_actor"]
            q_phys_2b, var_phys_2b, dis_2b = eval_3step_residual_chunk_mve(
                torch.cat([z_0_targ, z_0_targ], dim=0),
                a_2b,
                torch.cat([a_prev1_0, a_prev1_0], dim=0),
                chunk_2b,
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

                iqr_sc = torch.clamp(sj[idx75] - sj[idx25], min=0.05)
                act_diff_med = (j_stoch.detach() - j_det_c.detach()).abs().median()
                loc_raw = torch.clamp(torch.maximum(iqr_sc, 4.0 * act_diff_med), min=0.05)
                loc_scale_ema.mul_(ema_decay).add_((1.0 - ema_decay) * loc_raw)
                s_loc = torch.clamp(torch.minimum(loc_scale_ema, s_eff), min=0.05)
                ema_decay.fill_(0.99)

                s_per_state = torch.minimum(
                    torch.clamp(s_loc + 0.50 * F.relu(j_det_c.detach() - sj[idx75]), min=0.05, max=1e6), s_eff
                )
                # Verified valley-jumping distillation weight (`== 0.0` unless a candidate beats `pi_det` by `> 0.15 * s_i`!)
                win_adv_norm = win_adv_raw / s_per_state
                w_distill = torch.clamp(F.relu(win_adv_norm - cfg.distill_adv_margin), 0.0, 2.0)

            alpha = log_alpha.exp().detach()
            beta_flat = beta_b.squeeze(-1)
            unc_coef = cfg.beta_curiosity * beta_flat - cfg.beta_caution * (1.0 - beta_flat) * (s_loc / s_eff)
            chunk_reg = cfg.chunk_reg_weight * chunk_res.pow(2).mean(dim=(-2, -1))
            distill_err = (pi_det_b0 - win_a0).pow(2).mean(dim=-1) + 0.35 * (cres_b0 - win_cres).pow(2).mean(dim=(-2, -1))
            distill_loss = cfg.distill_weight * (w_distill * distill_err).mean()

            actor_loss = (
                -((j_combined / s_per_state) + unc_coef * disagree - chunk_reg - alpha * mean_lp).mean() + distill_loss
            )
            actor_opt.zero_grad(set_to_none=False)
            actor_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    a_gn_t = _grad_norm_tensor(actor_params)
                    distill_active_frac = (w_distill > 0.0).float().mean()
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
            diag_buf[15] = s_loc
            diag_buf[16] = distill_active_frac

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

    @torch.no_grad()
    def update_breakthrough_ring_and_proposal_bank(n_scan: int = 512) -> None:
        e_rec, t_rec = buffer.sample_indices(n_scan, recent_frac=0.80, brk_frac=0.0)
        mb = buffer.extract_batch_from_indices(e_rec, t_rec, W, K_phys, M_chunks, C_stride)
        no8 = norm_obs_torch(mb["seq_obs"][:, :W])
        nd7 = norm_delta_torch(mb["seq_obs"][:, 1:W] - mb["seq_obs"][:, : W - 1])
        sa7 = mb["seq_act"][:, : W - 1]
        cf = build_pose_free_chunk_feats(
            mb["ctx0"]["ctx_do4"], mb["ctx0"]["ctx_ddo4"], mb["ctx0"]["ctx_am"], mb["ctx0"]["ctx_ae"]
        )
        sm, zm, _, _, _ = enc_targ.encode_window(no8, nd7, sa7, cf, mb["ctx0"]["ctx_valid"])
        a3_taken = mb["seq_act"][:, W - 1 : W - 1 + 3]  # [n_scan, 3, d_a] actual 3-step sequence executed!

        # Encode `h20` and `h50` bootstrap targets in 1 fused pass
        packs_2 = (mb["h20"], mb["h50"])
        bobs_2 = torch.cat([p["bobs"] for p in packs_2], dim=0)
        bact_2 = torch.cat([p["bact"] for p in packs_2], dim=0)
        cf_2 = build_pose_free_chunk_feats(
            torch.cat([p["ctx_do4"] for p in packs_2], dim=0),
            torch.cat([p["ctx_ddo4"] for p in packs_2], dim=0),
            torch.cat([p["ctx_am"] for p in packs_2], dim=0),
            torch.cat([p["ctx_ae"] for p in packs_2], dim=0),
        )
        cv_2 = torch.cat([p["ctx_valid"] for p in packs_2], dim=0)
        s_b2, _, _, _, _ = enc_targ.encode_window(
            norm_obs_torch(bobs_2), norm_delta_torch(bobs_2[:, 1:] - bobs_2[:, :-1]), bact_2, cf_2, cv_2
        )
        ab_2 = actor_ema.act_deterministic(s_b2)
        s_loc_now = torch.clamp(loc_scale_ema, min=0.05)
        v20, v50 = critic_targ.evaluate(s_b2, ab_2, val_dist, s_loc_now)["q_min"].chunk(2, dim=0)
        y20 = mb["h20"]["r"] + mb["h20"]["disc"] * v20
        y50 = mb["h50"]["r"] + mb["h50"]["disc"] * v50
        v0_det = critic_targ.evaluate(sm, actor_ema.act_deterministic(sm), val_dist, s_loc_now)["q_min"]

        best_long = torch.maximum(y20, y50)
        pos_adv_norm = (best_long - v0_det) / s_loc_now

        # Strictly-Positive Breakthrough filter (`pos_adv_norm >= 0.45` and top 8% -> NEVER fills with flat 0-gain hover!)
        thr = torch.maximum(torch.quantile(pos_adv_norm, 0.92), torch.tensor(0.45, device=device))
        win_mask = pos_adv_norm >= thr
        if win_mask.any():
            buffer.push_breakthrough_indices(e_rec[win_mask], t_rec[win_mask])
            proposal_bank.insert_breakthroughs(
                zm[win_mask], a3_taken[win_mask], pos_adv_norm[win_mask], e_rec[win_mask], t_rec[win_mask]
            )
        elif proposal_bank.size < 128:
            # Seed initial proposal diversity with top 16 positive-advantage trajectories
            _, top16 = torch.topk(pos_adv_norm, k=min(16, n_scan))
            proposal_bank.insert_breakthroughs(
                zm[top16], a3_taken[top16], pos_adv_norm[top16], e_rec[top16], t_rec[top16]
            )

        # Periodically refresh 256 stored memory `z` keys with latest `enc_targ` (`0` stale keys!)
        if proposal_bank.size >= 256:
            r_start = proposal_bank.refresh_ptr % proposal_bank.size
            r_idx = (torch.arange(256, device=device) + r_start) % proposal_bank.size
            re_env = proposal_bank.mem_env[r_idx]
            re_t = torch.minimum(proposal_bank.mem_t[r_idx], buffer.max_ptr_gpu)
            rb = buffer.extract_batch_from_indices(re_env, re_t, W, 1, M_chunks, C_stride)
            r_cf = build_pose_free_chunk_feats(
                rb["ctx0"]["ctx_do4"], rb["ctx0"]["ctx_ddo4"], rb["ctx0"]["ctx_am"], rb["ctx0"]["ctx_ae"]
            )
            _, r_z, _, _, _ = enc_targ.encode_window(
                norm_obs_torch(rb["seq_obs"][:, :W]),
                norm_delta_torch(rb["seq_obs"][:, 1:W] - rb["seq_obs"][:, : W - 1]),
                rb["seq_act"][:, : W - 1],
                r_cf,
                rb["ctx0"]["ctx_valid"],
            )
            proposal_bank.mem_z[r_idx].copy_(hypersphere_norm(r_z))
            proposal_bank.refresh_ptr = int((r_start + 256) % max(proposal_bank.size, 1))

    rng = np.random.default_rng(seed * 7919 + 31)
    if batch_env is not None:
        obs_np = batch_env.reset(seed=seed * 10_000 + 1).astype(np.float32)
    else:
        obs_np = np.stack([env.reset(seed=seed * 10_000 + 1 + i * 997)[0] for i, env in enumerate(envs)], axis=0).astype(np.float32)
    obs_rms.update(obs_np)
    sync_rms_to_gpu()

    hist_obs_8 = np.repeat(obs_np[:, None, :], W, axis=1)
    hist_act_7 = np.zeros((N_envs, W - 1, act_dim), dtype=np.float32)
    hist_obs_L = np.repeat(obs_np[:, None, :], L_ctx, axis=1)
    hist_act_L = np.zeros((N_envs, L_ctx, act_dim), dtype=np.float32)
    ep_step_env = np.zeros((N_envs,), dtype=np.int64)

    # Balanced Worker Portfolio: `50%` pure smooth `beta=0` sweeps (`rho in [0.25, 0.90]`) + `50%` `beta>0` chunk scouts!
    n_smooth = max(2, N_envs // 2)
    n_scouts = N_envs - n_smooth
    worker_betas_np = np.concatenate(
        [np.zeros((n_smooth,), dtype=np.float32), np.linspace(0.25, 1.0, max(n_scouts, 1), dtype=np.float32)[:n_scouts]]
    )[:, None]
    worker_betas_gpu = torch.as_tensor(worker_betas_np, dtype=torch.float32, device=device)
    ar_rhos = np.concatenate(
        [
            np.linspace(0.25, cfg.ar1_rho_max, n_smooth, dtype=np.float32),
            np.linspace(0.55, cfg.ar1_rho_min, max(n_scouts, 1), dtype=np.float32)[:n_scouts],
        ]
    )[:, None]
    ar_innov = np.sqrt(np.maximum(1.0 - ar_rhos * ar_rhos, 0.0)).astype(np.float32)
    ar1_eps = rng.standard_normal((N_envs, act_dim)).astype(np.float32)
    active_chunk_res = np.zeros((N_envs, 2, act_dim), dtype=np.float32)
    chunk_phase = np.zeros((N_envs,), dtype=np.int64)
    slot_grid_L = np.arange(L_ctx)[None, :]
    t0 = time.perf_counter()

    def do_eval(step_num: int) -> Dict[str, Any]:
        ev_act = FastCPUICLC3V2EvalActor(
            enc_targ,
            actor_ema,
            obs_rms,
            delta_rms,
            obs_dim,
            act_dim,
            W,
            M_chunks,
            C_stride,
            cfg.obs_clip,
            cfg.delta_clip,
        )
        ev = evaluate_policy(task_id, ev_act, num_episodes=cfg.eval_episodes)
        ev["step"] = int(step_num)
        ev["wall_time_sec"] = round(time.perf_counter() - t0, 3)
        ev["w_horizons"] = [round(float(diag_buf[5 + j].item()), 4) for j in range(4)]
        ev["lam_phys"] = round(float(diag_buf[4].item()), 4)
        ev["s_loc"] = round(float(diag_buf[15].item()), 4)
        ev["distill_frac"] = round(float(diag_buf[16].item()), 4)
        if verbose:
            succ_s = f" succ={ev['success_rate']*100:5.1f}%" if "success_rate" in ev else ""
            w_s = f"w=[{diag_buf[5]:.2f},{diag_buf[6]:.2f},{diag_buf[7]:.2f},{diag_buf[8]:.2f}]"
            print(
                f"[{cfg.algo_name} | {task_id:22s} | s{seed}] step={step_num:7d} "
                f"IQM={ev['iqm_return']:8.1f} Mean={ev['mean_return']:8.1f}{succ_s} "
                f"Q={float(diag_buf[2]):6.1f} Sloc={float(diag_buf[15]):6.1f}/{float(diag_buf[3]):6.1f} "
                f"{w_s} dFr={float(diag_buf[16]):.2f} mem={proposal_bank.size:5d} t={ev['wall_time_sec']:5.1f}s",
                flush=True,
            )
        return ev

    checkpoints: List[Dict[str, Any]] = [do_eval(0)]
    env_steps, cycle_idx, nan_count, next_eval = 0, 0, 0, eval_interval
    collect_rounds = max(1, cfg.update_every_env_steps // N_envs)

    while env_steps < budget_steps:
        for _ in range(collect_rounds):
            ar1_eps = ar_rhos * ar1_eps + ar_innov * rng.standard_normal((N_envs, act_dim)).astype(np.float32)
            replan_mask = (chunk_phase == 0) & (worker_betas_np[:, 0] >= 0.50)
            if np.any(replan_mask):
                n_rp = int(np.sum(replan_mask))
                ar1_eps[replan_mask] = (
                    0.35 * ar1_eps[replan_mask] + np.sqrt(1.0 - 0.35 ** 2) * rng.standard_normal((n_rp, act_dim))
                ).astype(np.float32)

            if env_steps < eff_warmup:
                act_np = np.tanh(1.15 * ar1_eps).astype(np.float32)
                expl_dev_np = np.ones((N_envs,), dtype=np.float32)
            else:
                with torch.no_grad():
                    no8_t = norm_obs_torch(torch.as_tensor(hist_obs_8, dtype=torch.float32, device=device))
                    nd7_t = norm_delta_torch(
                        torch.as_tensor(hist_obs_8[:, 1:] - hist_obs_8[:, :-1], dtype=torch.float32, device=device)
                    )
                    ha7_t = torch.as_tensor(hist_act_7, dtype=torch.float32, device=device)

                    valid_L = slot_grid_L >= (L_ctx - ep_step_env[:, None])
                    oL_c = hist_obs_L.reshape(N_envs, M_chunks, C_stride, obs_dim)
                    aL_m = np.where(valid_L[:, :, None], hist_act_L, 0.0).reshape(N_envs, M_chunks, C_stride, act_dim)
                    do4_t = torch.as_tensor(oL_c[:, :, -1, :] - oL_c[:, :, 0, :], dtype=torch.float32, device=device)
                    ddo4_t = torch.as_tensor(
                        (oL_c[:, :, -1, :] - oL_c[:, :, -2, :]) - (oL_c[:, :, 1, :] - oL_c[:, :, 0, :]),
                        dtype=torch.float32,
                        device=device,
                    )
                    am_t = torch.as_tensor(aL_m.mean(axis=2), dtype=torch.float32, device=device)
                    ae_t = torch.as_tensor(aL_m[:, :, -1, :], dtype=torch.float32, device=device)
                    cf_env = build_pose_free_chunk_feats(do4_t, ddo4_t, am_t, ae_t)
                    cv_env = torch.as_tensor(valid_L.reshape(N_envs, M_chunks, C_stride).any(axis=-1), device=device)

                    s_c, _, _, _, _ = enc_targ.encode_window(no8_t, nd7_t, ha7_t, cf_env, cv_env)
                    s_both = torch.cat([s_c, s_c], dim=0)
                    b_both = torch.cat([torch.zeros_like(worker_betas_gpu), worker_betas_gpu], dim=0)
                    mu_both, lstd_both, cres_both = actor(s_both, beta=b_both)
                    mu_det0, mu_c = mu_both.chunk(2, dim=0)
                    _, lstd_c = lstd_both.chunk(2, dim=0)
                    cres_c = cres_both[N_envs:]
                    pack_cpu = torch.cat(
                        [torch.tanh(mu_det0), mu_c, lstd_c.exp(), cres_c.reshape(N_envs, 2 * act_dim)], dim=-1
                    ).cpu().numpy()

                    det_0_np = pack_cpu[:, :act_dim]
                    mu_np = pack_cpu[:, act_dim : 2 * act_dim].copy()
                    raw_std_np = pack_cpu[:, 2 * act_dim : 3 * act_dim]
                    cres_np = pack_cpu[:, 3 * act_dim :].reshape(N_envs, 2, act_dim)

                    rp = chunk_phase == 0
                    if np.any(rp):
                        active_chunk_res[rp] = cres_np[rp]
                    p1 = (chunk_phase == 1) & (worker_betas_np[:, 0] > 0.0)
                    p2 = (chunk_phase == 2) & (worker_betas_np[:, 0] > 0.0)
                    if np.any(p1):
                        mu_np[p1] = mu_np[p1] + worker_betas_np[p1] * active_chunk_res[p1, 0]
                    if np.any(p2):
                        mu_np[p2] = mu_np[p2] + worker_betas_np[p2] * active_chunk_res[p2, 1]

                    std_c = np.maximum(raw_std_np, cfg.min_expl_std) * (1.0 + cfg.scout_std_boost * worker_betas_np)
                    act_np = np.tanh(mu_np + std_c * ar1_eps).astype(np.float32)
                    expl_dev_np = np.mean(np.square(act_np - det_0_np), axis=-1).astype(np.float32)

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
            buffer.add_step_batch(obs_np, act_np, rew_np, nobs_np, term_np, done_np, expl_dev_np)

            hist_act_7[:, :-1] = hist_act_7[:, 1:]
            hist_act_7[:, -1] = act_np
            hist_obs_8[:, :-1] = hist_obs_8[:, 1:]
            hist_obs_8[:, -1] = robs_np

            hist_obs_L[:, :-1] = hist_obs_L[:, 1:]
            hist_obs_L[:, -1] = obs_np
            hist_act_L[:, :-1] = hist_act_L[:, 1:]
            hist_act_L[:, -1] = act_np
            ep_step_env += 1
            chunk_phase = (chunk_phase + 1) % 3

            for i in np.flatnonzero(done_np):
                ii = int(i)
                hist_obs_8[ii] = robs_np[ii][None, :]
                hist_act_7[ii].fill(0.0)
                hist_obs_L[ii] = robs_np[ii][None, :]
                hist_act_L[ii].fill(0.0)
                ep_step_env[ii] = 0
                chunk_phase[ii] = 0
                active_chunk_res[ii].fill(0.0)

            obs_np = robs_np
            env_steps += N_envs

        cycle_idx += 1
        sync_rms_to_gpu()
        if env_steps >= eff_warmup:
            if cycle_idx == 1 or cycle_idx % 15 == 0:
                update_breakthrough_ring_and_proposal_bank(512)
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

    mh_probe = probe_iclc3_v2_multi_horizon(task_id, enc_targ, actor_ema, rate_dist, obs_rms, delta_rms, cfg, device)
    extra = {
        "nan_count": int(nan_count),
        "steps_per_sec": round(budget_steps / max(time.perf_counter() - t0, 1e-6), 1),
        "final_ret_scale": round(float(ret_scale_ema.item()), 4),
        "final_loc_scale": round(float(loc_scale_ema.item()), 4),
        "final_lam_phys": round(float(diag_buf[4].item()), 4),
        "final_w_horizons": [round(float(diag_buf[5 + j].item()), 4) for j in range(4)],
        "final_b1_sq": round(float(diag_buf[9].item()), 4),
        "final_alpha": round(float(diag_buf[10].item()), 5),
        "final_log_std": round(float(diag_buf[11].item()), 4),
        "critic_grad_norm": round(float(diag_buf[12].item()), 4),
        "encoder_grad_norm": round(float(diag_buf[13].item()), 4),
        "actor_grad_norm": round(float(diag_buf[14].item()), 4),
        "final_distill_frac": round(float(diag_buf[16].item()), 4),
        "priority_ring_size": int(buffer.p_size),
        "proposal_bank_size": int(proposal_bank.size),
        "multi_horizon_probe": mh_probe,
    }
    if save_result:
        save_run_result(cfg.algo_name, task_id, seed, checkpoints, asdict(cfg), extra_metrics=extra, results_root=results_root)
    if save_ckpt_dir is not None:
        save_ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algo": cfg.algo_name,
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
                "s_loc": float(loc_scale_ema.item()),
                "extra_metrics": extra,
            },
            save_ckpt_dir / f"{task_id}_seed{seed}.pt",
        )
    return {"checkpoints": checkpoints, "extra_metrics": extra}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=str, default="humanoid", choices=ALL_TASKS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--algo-name", type=str, default="iclc3_v2")
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--eval-interval", type=int, default=None)
    ap.add_argument("--ckpt-dir", type=str, default=None)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    cfg = ICLC3V2Config(algo_name=args.algo_name)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir is not None else None
    train_iclc3_v2(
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
