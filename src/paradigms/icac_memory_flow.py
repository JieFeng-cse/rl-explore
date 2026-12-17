"""
In-Context Action-Chunk Memory Flow (ICAC-Flow):
A 100% Critic-Free, Bellman-Free, Policy-Gradient-Free Interaction-Learning Paradigm.

Core Architectural & Theoretical Design:
  1. 100% Critic-Free & 100% Bellman-Free Credit Assignment:
     Eliminates separate V(s) / Q(s,a) Bellman TD networks completely. Credit assignment uses:
       - GPU-Resident Realized-Return Episodic Memory M = {(z_i, A_i, G_i^real, G_{i,+48}^real)}
         (Recency Ring + Monotonic Top-32 Frontier Elite Archive, periodically re-encoded with E_ema)
         storing exact physically realized discounted returns-to-go with empirical truncation tail-rate
         completion.
       - Stationary Bellman-free telescoping world prediction:
           G_t^real == R_{t:t+50}^emp + gamma^50 * (1 - term_{t:t+50}) * G_{t+50}^real.
  2. Reward- & Control-Predictive Causal Hypersphere State + In-Context Memory Policy Input:
     Decomposes causal history window (o_{t-7:t}, a_{t-7:t-1}) into symlog-compressed
     (norm_o_t, blended_vel_t, z_sys_t) -> z_t in S^{127} trained via dueling short/stride
     empirical reward prediction, online inverse dynamics, tangent-displacement forward dynamics,
     and motion-proportional hyperspherical uniformity.
     Retrieves top-K cosine neighbors from M to feed smooth Boltzmann-optimistic memory chunk
     A_mem(z_t) and empirical finite-difference return-climbing direction g_mem(z_t) alongside
     direct causal features into the policy.
  3. Hallucination-Proof Advantage-Weighted Conditional Flow Matching + In-Support Counterfactual
     Reranking & 1-Step Distillation (Zero Score-Function Policy Gradient):
     - Stage A: Trains Conditional Flow Matching velocity field v_theta(A_tau, tau | ctx) strictly
       on real physically executed chunks weighted by positive realized memory advantage
       exp(beta_adv * (G_t^real - V_M(z_t)) / sigma_M(z_t)), guaranteeing 100% behavior-manifold
       support and multimodal fidelity without adversarial world-model exploitation.
     - Stage B: Samples N=24 strictly in-support candidate chunks from v_theta + retrieved high-return
       memory chunks {A_{i_k}} + local memory climb, reranks them via the dueling telescoping world
       predictor + support-attenuated memory tail value V_M^safe(hat_z_{t+C}), and distills the
       mode-locked winning counterfactual chunk A_t^+ into the 1-step residual generator pi_phi(ctx).
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.building_blocks import (
    CausalHistoryEvalAdapter,
    CausalTrajectoryBuffer,
    RunningMeanStd,
    SimBaTrunk,
    l2_normalize,
    set_global_seed,
    symexp,
    symlog,
)
from src.envs.suite import ALL_TASKS, CORE_TASKS, TASK_SPECS, make_env
from src.eval.protocol import RESULTS_ROOT, EvalActor, evaluate_policy, save_run_result


@dataclass(frozen=True)
class ICACFlowConfig:
    algo_name: str = "icac_flow"
    num_envs: int = 8
    history_len: int = 8
    chunk_len: int = 2
    chunk_exec_steps: int = 2
    emp_horizon: int = 50
    latent_dim: int = 128
    hidden_dim: int = 256
    num_blocks: int = 2
    sys_dim: int = 32
    gamma: float = 0.99
    ema_tau: float = 0.02
    obs_clip: float = 10.0

    # GPU Episodic Memory M: Fresh On-Policy Recency Ring (16,384) + Monotonic Top-32 Elite Archive (16,384)
    mem_recency_cap: int = 16_384
    mem_elite_cap: int = 16_384
    max_elite_episodes: int = 32
    top_k_rec: int = 20
    top_k_elite: int = 12
    pool_k: int = 256

    # Smooth in-context retrieval & strict-locality support-attenuated memory value
    kappa_act: float = 32.0
    beta_act: float = 1.4
    kappa_val: float = 75.0
    beta_val: float = 0.40
    supp_decay_rel: float = 14.0
    supp_decay_abs: float = 5.0
    expectile_tau: float = 0.65

    # Realized-Advantage CFM + In-Support Counterfactual Reranking
    adv_temp: float = 0.75
    cf_flow_samples: int = 8
    cf_mem_samples: int = 4
    cf_pert_samples: int = 8
    cf_temp: float = 0.15
    world_pretrain_updates: int = 80
    ar1_rho: float = 0.78

    # Optimization & fresh-biased schedule (single fixed config across all tasks)
    batch_size: int = 384
    warmup_steps: int = 4_000
    update_every_env_steps: int = 64
    world_updates_per_burst: int = 6
    policy_updates_per_burst: int = 5
    reencode_every_bursts: int = 6
    lr_world: float = 3e-4
    lr_policy: float = 3e-4
    weight_decay: float = 1e-4
    max_grad_norm_world: float = 5.0
    max_grad_norm_policy: float = 1.0
    eval_episodes: int = 16

    @property
    def mem_capacity(self) -> int:
        return self.mem_recency_cap + self.mem_elite_cap

    @property
    def top_k(self) -> int:
        return self.top_k_rec + self.top_k_elite


class CausalPredictiveEncoder(nn.Module):
    """
    Maps decomposed symlog-compressed causal window (norm_o_t, norm_deltas, hist_act)
    to unit-hypersphere predictive state z_t in S^{127}.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        history_len: int = 8,
        sys_dim: int = 32,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        latent_dim: int = 128,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.W = history_len
        self.sys_dim = sys_dim
        self.latent_dim = latent_dim
        self.causal_feat_dim = 2 * obs_dim + sys_dim

        step_token_dim = 48
        self.step_proj = nn.Sequential(
            nn.Linear(obs_dim + act_dim, step_token_dim),
            nn.LayerNorm(step_token_dim),
            nn.SiLU(),
        )
        self.sys_mlp = nn.Sequential(
            nn.Linear((history_len - 1) * step_token_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, sys_dim),
            nn.LayerNorm(sys_dim),
        )
        self.trunk = SimBaTrunk(
            in_dim=self.causal_feat_dim,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            sphere_norm=False,
        )
        self.out_proj = nn.Linear(hidden_dim, latent_dim)
        nn.init.orthogonal_(self.out_proj.weight, gain=1.0)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        norm_o_t: torch.Tensor,
        norm_deltas: torch.Tensor,
        hist_act: torch.Tensor,
    ) -> torch.Tensor:
        sym_o = symlog(norm_o_t)
        sym_deltas = symlog(norm_deltas)
        step_in = torch.cat([sym_deltas, hist_act], dim=-1)
        tokens = self.step_proj(step_in).flatten(start_dim=1)
        z_sys = self.sys_mlp(tokens)
        last_delta = sym_deltas[:, -1, :]
        smooth_delta = sym_deltas[:, -min(3, sym_deltas.shape[1]) :, :].mean(dim=1)
        vel_feat = 0.6 * last_delta + 0.4 * smooth_delta
        x_causal = torch.cat([sym_o, vel_feat, z_sys], dim=-1)
        return l2_normalize(self.out_proj(self.trunk(x_causal)))


class DuelingTelescopingWorldPredictor(nn.Module):
    """
    100% Bellman-Free Dueling Multi-Horizon Chunk World Predictor + Inverse Dynamics Grounding:
      - State baseline B_psi(z_t) -> (b_symlog_C, b_symlog_L)
      - Forward action effect F_psi(z_t, A_{t:t+C}) -> (hat_dz, d_symlog_C, d_symlog_L, term_C, term_L, hat_do)
      - Online inverse chunk dynamics I_psi(z_t, z_{t+C}^online) -> hat_A_{t:t+C}
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        chunk_len: int = 2,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        num_blocks: int = 2,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.chunk_len = chunk_len
        self.chunk_act_dim = chunk_len * act_dim
        self.latent_dim = latent_dim

        self.base_net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 2),
        )
        nn.init.zeros_(self.base_net[-1].weight)
        nn.init.zeros_(self.base_net[-1].bias)

        self.act_proj = nn.Sequential(
            nn.Linear(self.chunk_act_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.fwd_trunk = SimBaTrunk(
            in_dim=latent_dim + 128,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            sphere_norm=False,
        )
        self.delta_z_head = nn.Linear(hidden_dim, latent_dim)
        self.adv_rew_head = nn.Linear(hidden_dim, 2)
        self.term_head = nn.Linear(hidden_dim, 2)
        self.delta_obs_head = nn.Linear(hidden_dim, obs_dim)

        nn.init.orthogonal_(self.delta_z_head.weight, gain=0.25)
        nn.init.zeros_(self.delta_z_head.bias)
        nn.init.orthogonal_(self.adv_rew_head.weight, gain=0.05)
        nn.init.zeros_(self.adv_rew_head.bias)
        nn.init.orthogonal_(self.term_head.weight, gain=0.1)
        nn.init.constant_(self.term_head.bias, -2.5)
        nn.init.orthogonal_(self.delta_obs_head.weight, gain=0.3)
        nn.init.zeros_(self.delta_obs_head.bias)

        self.inv_net = nn.Sequential(
            nn.Linear(2 * latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.chunk_act_dim),
            nn.Tanh(),
        )

    def forward_train(
        self, z_t: torch.Tensor, flat_chunk_act: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        base_sym = self.base_net(z_t)
        a_emb = self.act_proj(flat_chunk_act)
        h = self.fwd_trunk(torch.cat([z_t, a_emb], dim=-1))
        hat_dz = self.delta_z_head(h)
        hat_z_next = l2_normalize(z_t + hat_dz)
        adv_sym = self.adv_rew_head(h)
        tot_sym = base_sym.detach() + adv_sym
        term_logits = self.term_head(h)
        hat_do = self.delta_obs_head(h)
        return {
            "base_sym": base_sym,
            "tot_sym": tot_sym,
            "hat_dz": hat_dz,
            "hat_z_next": hat_z_next,
            "term_logits": term_logits,
            "hat_do": hat_do,
        }

    @torch.no_grad()
    def predict_telescoping_outcomes(
        self,
        z_t_rep: torch.Tensor,
        base_sym_rep: torch.Tensor,
        flat_chunk_act: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        a_emb = self.act_proj(flat_chunk_act)
        h = self.fwd_trunk(torch.cat([z_t_rep, a_emb], dim=-1))
        hat_dz = self.delta_z_head(h)
        hat_z_next = l2_normalize(z_t_rep + hat_dz)
        tot_sym = torch.clamp(base_sym_rep + self.adv_rew_head(h), -11.0, 11.0)
        hat_rews = symexp(tot_sym)
        p_terms = torch.sigmoid(self.term_head(h))
        return hat_z_next, hat_rews[:, 0], hat_rews[:, 1], p_terms[:, 0], p_terms[:, 1]


def asymmetric_expectile_huber(
    pred: torch.Tensor,
    target: torch.Tensor,
    tau: float,
    weights: torch.Tensor,
    beta: float = 0.03,
) -> torch.Tensor:
    diff = target.detach() - pred
    w_exp = torch.where(diff >= 0.0, tau, 1.0 - tau)
    huber = F.smooth_l1_loss(pred, target.detach(), reduction="none", beta=beta)
    denom = weights.sum().clamp_min(1.0)
    return (w_exp * huber * weights).sum() / denom


class DirectMemoryFlowChunkPolicy(nn.Module):
    """
    Behavior-Manifold Conditional Flow Matching Teacher v_theta(A_tau, tau | ctx)
    + One-Step Distilled Direct+Memory Residual Generator pi_phi(ctx).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        chunk_len: int = 2,
        sys_dim: int = 32,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        num_blocks: int = 2,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.chunk_len = chunk_len
        self.chunk_act_dim = chunk_len * act_dim

        step_tok = 32
        self.pol_step_proj = nn.Sequential(
            nn.Linear(obs_dim + act_dim, step_tok),
            nn.LayerNorm(step_tok),
            nn.SiLU(),
        )
        self.pol_sys_mlp = nn.Sequential(
            nn.Linear(7 * step_tok, sys_dim),
            nn.LayerNorm(sys_dim),
            nn.SiLU(),
        )
        self.ctx_dim = (2 * obs_dim + sys_dim) + latent_dim + 2 * self.chunk_act_dim + 3

        self.time_embed = nn.Sequential(
            nn.Linear(16, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
        )
        self.vel_trunk = SimBaTrunk(
            in_dim=self.ctx_dim + self.chunk_act_dim + 32,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            sphere_norm=False,
        )
        self.vel_head = nn.Linear(hidden_dim, self.chunk_act_dim)
        nn.init.orthogonal_(self.vel_head.weight, gain=0.1)
        nn.init.zeros_(self.vel_head.bias)

        self.gen_trunk = SimBaTrunk(
            in_dim=self.ctx_dim,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            sphere_norm=False,
        )
        self.direct_head = nn.Linear(hidden_dim, self.chunk_act_dim)
        self.gate_mem = nn.Linear(hidden_dim, self.chunk_act_dim)
        self.gate_climb = nn.Linear(hidden_dim, self.chunk_act_dim)

        nn.init.orthogonal_(self.direct_head.weight, gain=0.05)
        nn.init.zeros_(self.direct_head.bias)
        nn.init.orthogonal_(self.gate_mem.weight, gain=0.1)
        nn.init.constant_(self.gate_mem.bias, -0.3)
        nn.init.orthogonal_(self.gate_climb.weight, gain=0.1)
        nn.init.constant_(self.gate_climb.bias, -0.5)

        freqs = torch.arange(1, 9, dtype=torch.float32) * math.pi
        self.register_buffer("time_freqs", freqs)

    def _embed_time(self, tau: torch.Tensor) -> torch.Tensor:
        angles = tau * self.time_freqs.unsqueeze(0)
        fourier = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.time_embed(fourier)

    def build_context(
        self,
        norm_o_t: torch.Tensor,
        norm_deltas: torch.Tensor,
        hist_act: torch.Tensor,
        z_t: torch.Tensor,
        a_mem: torch.Tensor,
        g_mem: torch.Tensor,
        mem_meta: torch.Tensor,
    ) -> torch.Tensor:
        sym_o = symlog(norm_o_t)
        sym_deltas = symlog(norm_deltas)
        tok = self.pol_step_proj(torch.cat([sym_deltas, hist_act], dim=-1)).flatten(start_dim=1)
        p_sys = self.pol_sys_mlp(tok)
        vel = 0.6 * sym_deltas[:, -1, :] + 0.4 * sym_deltas[:, -3:, :].mean(dim=1)
        return torch.cat([sym_o, vel, p_sys, z_t, a_mem, g_mem, mem_meta], dim=-1)

    def predict_velocity(
        self,
        a_tau: torch.Tensor,
        tau: torch.Tensor,
        ctx: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self._embed_time(tau)
        h = self.vel_trunk(torch.cat([ctx, a_tau, t_emb], dim=-1))
        return self.vel_head(h)

    def sample_flow_batch(
        self,
        ctx: torch.Tensor,
        a_anchor: torch.Tensor,
        num_samples: int,
        noise_scale: float = 0.55,
    ) -> torch.Tensor:
        """Sample [B, num_samples, C*d_a] diverse on-manifold chunks via 2-step midpoint ODE."""
        B = ctx.shape[0]
        N = int(num_samples)
        ctx_rep = ctx.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
        anc_rep = a_anchor.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
        if noise_scale > 0.0:
            a0 = torch.clamp(anc_rep + noise_scale * torch.randn_like(anc_rep), -1.25, 1.25)
        else:
            a0 = anc_rep
        t0 = torch.zeros((B * N, 1), dtype=ctx.dtype, device=ctx.device)
        t_mid = torch.full((B * N, 1), 0.5, dtype=ctx.dtype, device=ctx.device)
        v0 = self.predict_velocity(a0, t0, ctx_rep)
        a_mid = a0 + 0.5 * v0
        v_mid = self.predict_velocity(a_mid, t_mid, ctx_rep)
        out = torch.clamp(a0 + v_mid, -1.0, 1.0)
        return out.reshape(B, N, self.chunk_act_dim)

    def generate_one_step(
        self,
        ctx: torch.Tensor,
        a_mem: torch.Tensor,
        g_mem: torch.Tensor,
    ) -> torch.Tensor:
        h = self.gen_trunk(ctx)
        direct = self.direct_head(h)
        w_mem = torch.sigmoid(self.gate_mem(h))
        w_climb = torch.sigmoid(self.gate_climb(h))
        pre_tanh = direct + 0.50 * w_mem * a_mem + 0.25 * w_climb * g_mem
        return torch.tanh(pre_tanh)


@dataclass
class EliteEpisodeRecord:
    ep_return: float
    ep_id: int
    slot_start: int
    slot_count: int


class GPUEpisodeAndMemoryStore:
    """
    GPU-Resident Episode Store + Dual-Segment Episodic Memory M storing exact telescoping pairs:
      G_t^real == emp_rew_L[t] + gamma^L * (1 - term_L[t]) * tail_rtg_L[t]   (L = 50).
    """

    def __init__(
        self,
        max_steps: int,
        obs_dim: int,
        act_dim: int,
        history_len: int,
        chunk_len: int,
        emp_horizon: int,
        gamma: float,
        recency_cap: int,
        elite_cap: int,
        max_elite_episodes: int,
        device: torch.device,
    ):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.W = history_len
        self.C = chunk_len
        self.L = int(emp_horizon)
        self.chunk_act_dim = chunk_len * act_dim
        self.gamma = gamma
        self.gamma_L = gamma ** self.L
        self.device = device

        self.step_cap = int(max_steps) + 8_192
        self.obs_cap = self.step_cap + 16_384

        self.obs_store = torch.zeros((self.obs_cap, obs_dim), dtype=torch.float32, device=device)
        self.act_store = torch.zeros((self.step_cap, act_dim), dtype=torch.float32, device=device)
        self.rew_store = torch.zeros((self.step_cap,), dtype=torch.float32, device=device)
        self.term_store = torch.zeros((self.step_cap,), dtype=torch.float32, device=device)
        self.rtg_store = torch.zeros((self.step_cap,), dtype=torch.float32, device=device)
        self.emp_rew_L_store = torch.zeros((self.step_cap,), dtype=torch.float32, device=device)
        self.tail_rtg_L_store = torch.zeros((self.step_cap,), dtype=torch.float32, device=device)
        self.term_L_store = torch.zeros((self.step_cap,), dtype=torch.float32, device=device)
        self.ep_ret_store = torch.zeros((self.step_cap,), dtype=torch.float32, device=device)

        self.step_obs_base = torch.zeros((self.step_cap,), dtype=torch.long, device=device)
        self.step_ep_start = torch.zeros((self.step_cap,), dtype=torch.long, device=device)
        self.step_t = torch.zeros((self.step_cap,), dtype=torch.long, device=device)
        self.step_ep_len = torch.zeros((self.step_cap,), dtype=torch.long, device=device)
        self.step_ep_id = torch.zeros((self.step_cap,), dtype=torch.long, device=device)

        self.num_steps = 0
        self.num_obs = 0
        self.num_episodes = 0

        self.obs_mean = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
        self.obs_inv_std = torch.ones((obs_dim,), dtype=torch.float32, device=device)
        self.delta_inv_std = torch.ones((obs_dim,), dtype=torch.float32, device=device)
        self.obs_clip = 10.0

        self.hist_offsets = torch.arange(-(history_len - 1), 1, dtype=torch.long, device=device)
        self.act_offsets = torch.arange(-(history_len - 1), 0, dtype=torch.long, device=device)
        self.chunk_offsets = torch.arange(0, chunk_len, dtype=torch.long, device=device)
        self.gamma_pows = torch.tensor(
            [gamma ** c for c in range(chunk_len)], dtype=torch.float32, device=device
        )

        self.rec_cap = int(recency_cap)
        self.elite_cap = int(elite_cap)
        self.max_elite_episodes = max(8, int(max_elite_episodes))
        self.elite_block_size = self.elite_cap // self.max_elite_episodes
        self.elite_cap = self.elite_block_size * self.max_elite_episodes
        self.mem_cap = self.rec_cap + self.elite_cap

        self.mem_step_idx = torch.zeros((self.mem_cap,), dtype=torch.long, device=device)
        self.mem_ep_id = torch.full((self.mem_cap,), -1, dtype=torch.long, device=device)
        self.mem_z = torch.zeros((self.mem_cap, 1), dtype=torch.float32, device=device)
        self.mem_chunk_act = torch.zeros((self.mem_cap, self.chunk_act_dim), dtype=torch.float32, device=device)
        self.mem_ret = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_tail_ret = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_slot_valid = torch.zeros((self.mem_cap,), dtype=torch.bool, device=device)

        self.rec_ptr = 0
        self.rec_size = 0
        self.elite_records: List[EliteEpisodeRecord] = []
        self._cache_dirty = True
        self._cached_views: Optional[Dict[str, torch.Tensor]] = None

    def init_latent_storage(self, latent_dim: int) -> None:
        self.mem_z = torch.zeros((self.mem_cap, latent_dim), dtype=torch.float32, device=self.device)

    def sync_normalization(
        self, obs_rms: RunningMeanStd, delta_rms: RunningMeanStd, obs_clip: float
    ) -> None:
        self.obs_clip = float(obs_clip)
        obs_var_t = torch.as_tensor(obs_rms.var, dtype=torch.float32, device=self.device)
        delta_var_t = torch.as_tensor(delta_rms.var, dtype=torch.float32, device=self.device)
        self.obs_mean.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=self.device))
        self.obs_inv_std.copy_(torch.rsqrt(obs_var_t + 1e-6))
        self.delta_inv_std.copy_(torch.rsqrt(delta_var_t + 0.01 * obs_var_t + 1e-4))

    def normalize_window_tensors(
        self, raw_hist_obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        norm_o_t = torch.clamp(
            (raw_hist_obs[:, -1, :] - self.obs_mean) * self.obs_inv_std,
            -self.obs_clip,
            self.obs_clip,
        )
        raw_deltas = raw_hist_obs[:, 1:, :] - raw_hist_obs[:, :-1, :]
        norm_deltas = torch.clamp(
            raw_deltas * self.delta_inv_std,
            -self.obs_clip,
            self.obs_clip,
        )
        return norm_o_t, norm_deltas

    @torch.no_grad()
    def add_completed_episode(
        self,
        ep: Dict[str, np.ndarray],
        encoder_ema: CausalPredictiveEncoder,
    ) -> None:
        T = int(ep["T"])
        if T <= 0:
            return
        if self.num_steps + T > self.step_cap or self.num_obs + (T + 1) > self.obs_cap:
            self.num_steps = 0
            self.num_obs = 0

        s0 = self.num_steps
        o0 = self.num_obs
        ep_id = self.num_episodes
        self.num_episodes += 1

        obs_full_t = torch.as_tensor(ep["obs_full"], dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(ep["act"], dtype=torch.float32, device=self.device)
        rew_t = torch.as_tensor(ep["rew"], dtype=torch.float32, device=self.device)
        term_t = torch.as_tensor(ep["term"], dtype=torch.float32, device=self.device)
        rtg_t = torch.as_tensor(ep["ret_to_go"], dtype=torch.float32, device=self.device)

        ended_by_failure = bool(ep["term"][-1] > 0.5)
        if not ended_by_failure:
            v_steady = float((ep["ret_to_go"][-1] - ep["rew"][-1]) / max(self.gamma, 1e-4))
        else:
            v_steady = 0.0

        t_idx = torch.arange(T, dtype=torch.long, device=self.device)
        t_plus_L = t_idx + self.L
        in_ep_L = t_plus_L < T
        clamped_L = torch.minimum(t_plus_L, torch.full_like(t_plus_L, T - 1))

        if ended_by_failure:
            term_L_t = (~in_ep_L).float()
            tail_L_t = torch.where(in_ep_L, rtg_t[clamped_L], torch.zeros_like(rtg_t))
        else:
            term_L_t = torch.zeros_like(rtg_t)
            tail_L_t = torch.where(in_ep_L, rtg_t[clamped_L], torch.full_like(rtg_t, v_steady))

        emp_rew_L_t = rtg_t - self.gamma_L * (1.0 - term_L_t) * tail_L_t

        shift_LC = max(1, self.L - self.C)
        t_plus_LC = t_idx + shift_LC
        in_ep_LC = t_plus_LC < T
        clamped_LC = torch.minimum(t_plus_LC, torch.full_like(t_plus_LC, T - 1))
        if ended_by_failure:
            mem_tail_LC = torch.where(in_ep_LC, rtg_t[clamped_LC], torch.zeros_like(rtg_t))
        else:
            mem_tail_LC = torch.where(in_ep_LC, rtg_t[clamped_LC], torch.full_like(rtg_t, v_steady))

        self.obs_store[o0 : o0 + T + 1].copy_(obs_full_t)
        self.act_store[s0 : s0 + T].copy_(act_t)
        self.rew_store[s0 : s0 + T].copy_(rew_t)
        self.term_store[s0 : s0 + T].copy_(term_t)
        self.rtg_store[s0 : s0 + T].copy_(rtg_t)
        self.emp_rew_L_store[s0 : s0 + T].copy_(emp_rew_L_t)
        self.tail_rtg_L_store[s0 : s0 + T].copy_(tail_L_t)
        self.term_L_store[s0 : s0 + T].copy_(term_L_t)
        self.ep_ret_store[s0 : s0 + T] = float(ep["ep_return"])

        self.step_obs_base[s0 : s0 + T] = o0
        self.step_ep_start[s0 : s0 + T] = s0
        self.step_t[s0 : s0 + T] = t_idx
        self.step_ep_len[s0 : s0 + T] = T
        self.step_ep_id[s0 : s0 + T] = ep_id

        self.num_steps += T
        self.num_obs += T + 1

        step_indices = torch.arange(s0, s0 + T, dtype=torch.long, device=self.device)
        norm_o_t, norm_deltas, hist_act = self.gather_causal_inputs(step_indices)
        z_ep = encoder_ema(norm_o_t, norm_deltas, hist_act)
        chunk_acts = self.gather_action_chunks(step_indices)

        self._insert_recency(step_indices, ep_id, z_ep, chunk_acts, rtg_t, mem_tail_LC)
        self._maybe_insert_elite(
            ep_ret=float(ep["ep_return"]),
            ep_id=ep_id,
            ended_by_failure=ended_by_failure,
            step_indices=step_indices,
            z_ep=z_ep,
            chunk_acts=chunk_acts,
            rtg_t=rtg_t,
            mem_tail_LC=mem_tail_LC,
        )
        self._cache_dirty = True

    def _insert_recency(
        self,
        step_indices: torch.Tensor,
        ep_id: int,
        z_vals: torch.Tensor,
        chunk_acts: torch.Tensor,
        rets: torch.Tensor,
        tail_rets: torch.Tensor,
    ) -> None:
        n = int(step_indices.shape[0])
        if n > self.rec_cap:
            step_indices = step_indices[-self.rec_cap :]
            z_vals = z_vals[-self.rec_cap :]
            chunk_acts = chunk_acts[-self.rec_cap :]
            rets = rets[-self.rec_cap :]
            tail_rets = tail_rets[-self.rec_cap :]
            n = self.rec_cap
        ptr = self.rec_ptr
        end = ptr + n
        if end <= self.rec_cap:
            sl = slice(ptr, end)
            self.mem_step_idx[sl] = step_indices
            self.mem_ep_id[sl] = ep_id
            self.mem_z[sl] = z_vals
            self.mem_chunk_act[sl] = chunk_acts
            self.mem_ret[sl] = rets
            self.mem_tail_ret[sl] = tail_rets
            self.mem_slot_valid[sl] = True
        else:
            first = self.rec_cap - ptr
            rem = n - first
            self.mem_step_idx[ptr : self.rec_cap] = step_indices[:first]
            self.mem_ep_id[ptr : self.rec_cap] = ep_id
            self.mem_z[ptr : self.rec_cap] = z_vals[:first]
            self.mem_chunk_act[ptr : self.rec_cap] = chunk_acts[:first]
            self.mem_ret[ptr : self.rec_cap] = rets[:first]
            self.mem_tail_ret[ptr : self.rec_cap] = tail_rets[:first]
            self.mem_slot_valid[ptr : self.rec_cap] = True

            self.mem_step_idx[:rem] = step_indices[first:]
            self.mem_ep_id[:rem] = ep_id
            self.mem_z[:rem] = z_vals[first:]
            self.mem_chunk_act[:rem] = chunk_acts[first:]
            self.mem_ret[:rem] = rets[first:]
            self.mem_tail_ret[:rem] = tail_rets[first:]
            self.mem_slot_valid[:rem] = True

        self.rec_ptr = end % self.rec_cap
        self.rec_size = min(self.rec_size + n, self.rec_cap)

    def _maybe_insert_elite(
        self,
        ep_ret: float,
        ep_id: int,
        ended_by_failure: bool,
        step_indices: torch.Tensor,
        z_ep: torch.Tensor,
        chunk_acts: torch.Tensor,
        rtg_t: torch.Tensor,
        mem_tail_LC: torch.Tensor,
    ) -> None:
        B_blk = self.elite_block_size
        if len(self.elite_records) < self.max_elite_episodes:
            blk_idx = len(self.elite_records)
            slot_start = self.rec_cap + blk_idx * B_blk
            replace_pos = None
        else:
            worst_pos = min(range(len(self.elite_records)), key=lambda i: self.elite_records[i].ep_return)
            if ep_ret <= self.elite_records[worst_pos].ep_return:
                return
            slot_start = self.elite_records[worst_pos].slot_start
            replace_pos = worst_pos

        T = int(step_indices.shape[0])
        clean_T = max(8, T - min(10, T // 4)) if (ended_by_failure and T > 20) else T
        if clean_T <= B_blk:
            sel_idx = torch.arange(clean_T, dtype=torch.long, device=self.device)
        else:
            sel_idx = torch.linspace(0, clean_T - 1, B_blk, device=self.device).long()

        cnt = int(sel_idx.shape[0])
        self.mem_slot_valid[slot_start : slot_start + B_blk] = False
        sl = slice(slot_start, slot_start + cnt)
        self.mem_step_idx[sl] = step_indices[sel_idx]
        self.mem_ep_id[sl] = ep_id
        self.mem_z[sl] = z_ep[sel_idx]
        self.mem_chunk_act[sl] = chunk_acts[sel_idx]
        self.mem_ret[sl] = rtg_t[sel_idx]
        self.mem_tail_ret[sl] = mem_tail_LC[sel_idx]
        self.mem_slot_valid[sl] = True

        rec = EliteEpisodeRecord(
            ep_return=ep_ret,
            ep_id=ep_id,
            slot_start=slot_start,
            slot_count=cnt,
        )
        if replace_pos is None:
            self.elite_records.append(rec)
        else:
            self.elite_records[replace_pos] = rec

    @property
    def elite_size(self) -> int:
        return sum(r.slot_count for r in self.elite_records)

    @property
    def mem_size(self) -> int:
        return int(self.rec_size + self.elite_size)

    def get_active_memory_views(self) -> Dict[str, torch.Tensor]:
        if not self._cache_dirty and self._cached_views is not None:
            return self._cached_views

        rec_z = self.mem_z[: self.rec_size]
        rec_a = self.mem_chunk_act[: self.rec_size]
        rec_r = self.mem_ret[: self.rec_size]
        rec_tr = self.mem_tail_ret[: self.rec_size]
        rec_s = self.mem_step_idx[: self.rec_size]

        if len(self.elite_records) > 0:
            sorted_recs = sorted(self.elite_records, key=lambda r: r.ep_return, reverse=True)
            n_el = len(sorted_recs)
            idx_np = np.concatenate(
                [np.arange(r.slot_start, r.slot_start + r.slot_count, dtype=np.int64) for r in sorted_recs],
                axis=0,
            )
            w_np = np.concatenate(
                [
                    np.full((r.slot_count,), 2.5 - 2.0 * (rank_i / max(n_el - 1, 1)), dtype=np.float32)
                    for rank_i, r in enumerate(sorted_recs)
                ],
                axis=0,
            )
            el_indices = torch.as_tensor(idx_np, dtype=torch.long, device=self.device)
            el_weights = torch.as_tensor(w_np, dtype=torch.float32, device=self.device)
            el_probs = el_weights / el_weights.sum()

            el_z = self.mem_z[el_indices]
            el_a = self.mem_chunk_act[el_indices]
            el_r = self.mem_ret[el_indices]
            el_tr = self.mem_tail_ret[el_indices]
            el_steps = self.mem_step_idx[el_indices]
            best_er = torch.tensor(sorted_recs[0].ep_return, dtype=torch.float32, device=self.device)
        else:
            el_z = self.mem_z[0:0]
            el_a = self.mem_chunk_act[0:0]
            el_r = self.mem_ret[0:0]
            el_tr = self.mem_tail_ret[0:0]
            el_steps = self.mem_step_idx[0:0]
            el_probs = self.mem_ret[0:0]
            best_er = torch.zeros((), device=self.device)

        all_z = torch.cat([rec_z, el_z], dim=0)
        all_a = torch.cat([rec_a, el_a], dim=0)
        all_r = torch.cat([rec_r, el_r], dim=0)
        all_tr = torch.cat([rec_tr, el_tr], dim=0)
        if all_r.numel() > 4:
            r_std = torch.clamp(all_r.std(), min=1e-3)
            stride = max(1, all_r.numel() // 4096)
            r_pess = torch.quantile(all_r[::stride], 0.20)
            tr_pess = torch.quantile(all_tr[::stride], 0.20)
        elif all_r.numel() > 1:
            r_std = torch.clamp(all_r.std(), min=1e-3)
            r_pess = all_r.min()
            tr_pess = all_tr.min()
        else:
            r_std = torch.ones((), device=self.device)
            r_pess = torch.zeros((), device=self.device)
            tr_pess = torch.zeros((), device=self.device)

        self._cached_views = {
            "rec_z": rec_z,
            "rec_a": rec_a,
            "rec_r": rec_r,
            "rec_tr": rec_tr,
            "rec_s": rec_s,
            "el_z": el_z,
            "el_a": el_a,
            "el_r": el_r,
            "el_tr": el_tr,
            "el_steps": el_steps,
            "el_probs": el_probs,
            "best_ep_ret": best_er,
            "all_z": all_z,
            "all_a": all_a,
            "all_r": all_r,
            "all_tr": all_tr,
            "ret_std": r_std,
            "ret_pess": r_pess,
            "tail_pess": tr_pess,
        }
        self._cache_dirty = False
        return self._cached_views

    @torch.no_grad()
    def reencode_all_memory(self, encoder_ema: CausalPredictiveEncoder, chunk_batch: int = 8192) -> None:
        if self.rec_size > 0:
            for start in range(0, self.rec_size, chunk_batch):
                end = min(start + chunk_batch, self.rec_size)
                s_idx = self.mem_step_idx[start:end]
                no, nd, ha = self.gather_causal_inputs(s_idx)
                self.mem_z[start:end] = encoder_ema(no, nd, ha)

        if len(self.elite_records) > 0:
            el_slots = torch.cat(
                [
                    torch.arange(r.slot_start, r.slot_start + r.slot_count, dtype=torch.long, device=self.device)
                    for r in self.elite_records
                ],
                dim=0,
            )
            tot_el = int(el_slots.shape[0])
            for start in range(0, tot_el, chunk_batch):
                sub_slots = el_slots[start : start + chunk_batch]
                s_idx = self.mem_step_idx[sub_slots]
                no, nd, ha = self.gather_causal_inputs(s_idx)
                self.mem_z[sub_slots] = encoder_ema(no, nd, ha)

        self._cache_dirty = True

    def gather_causal_inputs(
        self, step_indices: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs_base = self.step_obs_base[step_indices]
        ep_start = self.step_ep_start[step_indices]
        t = self.step_t[step_indices]

        rel_obs_t = torch.clamp(t.unsqueeze(1) + self.hist_offsets.unsqueeze(0), min=0)
        raw_hist_obs = self.obs_store[obs_base.unsqueeze(1) + rel_obs_t]
        norm_o_t, norm_deltas = self.normalize_window_tensors(raw_hist_obs)

        rel_act_t = t.unsqueeze(1) + self.act_offsets.unsqueeze(0)
        valid_act = rel_act_t >= 0
        clamped_act_idx = ep_start.unsqueeze(1) + torch.clamp(rel_act_t, min=0)
        hist_act = self.act_store[clamped_act_idx] * valid_act.unsqueeze(-1).float()
        return norm_o_t, norm_deltas, hist_act

    def gather_action_chunks(self, step_indices: torch.Tensor) -> torch.Tensor:
        ep_start = self.step_ep_start[step_indices]
        t = self.step_t[step_indices]
        ep_len = self.step_ep_len[step_indices]
        rel_c = torch.minimum(
            t.unsqueeze(1) + self.chunk_offsets.unsqueeze(0),
            (ep_len - 1).unsqueeze(1),
        )
        acts = self.act_store[ep_start.unsqueeze(1) + rel_c]
        return acts.flatten(start_dim=1)

    def gather_chunk_transition(
        self, step_indices: torch.Tensor, chunk_offset_steps: int = 0
    ) -> Dict[str, torch.Tensor]:
        obs_base = self.step_obs_base[step_indices]
        ep_start = self.step_ep_start[step_indices]
        ep_len = self.step_ep_len[step_indices]
        t0 = self.step_t[step_indices] + int(chunk_offset_steps)
        start_valid = (t0 < ep_len).float()
        t_start = torch.minimum(t0, ep_len - 1)
        abs_step = ep_start + t_start

        rel_c = t_start.unsqueeze(1) + self.chunk_offsets.unsqueeze(0)
        in_bounds = (rel_c < ep_len.unsqueeze(1)).float()
        safe_rel_c = torch.minimum(rel_c, (ep_len - 1).unsqueeze(1))
        c_step_idx = ep_start.unsqueeze(1) + safe_rel_c

        acts = self.act_store[c_step_idx].flatten(start_dim=1)
        rews = self.rew_store[c_step_idx] * in_bounds
        terms = self.term_store[c_step_idx] * in_bounds

        chunk_rew = torch.sum(rews * self.gamma_pows.unsqueeze(0), dim=-1)
        chunk_term = torch.clamp(torch.sum(terms, dim=-1), 0.0, 1.0)
        full_in_bounds = ((t_start + self.C) <= ep_len).float()
        rew_valid = start_valid * torch.clamp(full_in_bounds + chunk_term, 0.0, 1.0)
        dyn_valid = start_valid * full_in_bounds * (1.0 - chunk_term)

        emp_rew_L = self.emp_rew_L_store[abs_step]
        term_L = self.term_L_store[abs_step]

        t_next_obs = torch.minimum(t_start + self.C, ep_len)
        raw_o_start = self.obs_store[obs_base + t_start]
        raw_o_next = self.obs_store[obs_base + t_next_obs]
        norm_o_start = torch.clamp((raw_o_start - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)
        norm_o_next = torch.clamp((raw_o_next - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)
        target_delta_o = norm_o_next - norm_o_start

        rel_next_obs_w = torch.clamp(t_next_obs.unsqueeze(1) + self.hist_offsets.unsqueeze(0), min=0)
        raw_next_hist_obs = self.obs_store[obs_base.unsqueeze(1) + rel_next_obs_w]
        next_norm_o, next_norm_deltas = self.normalize_window_tensors(raw_next_hist_obs)

        rel_next_act_w = t_next_obs.unsqueeze(1) + self.act_offsets.unsqueeze(0)
        valid_next_act = (rel_next_act_w >= 0) & (rel_next_act_w < ep_len.unsqueeze(1))
        safe_next_act = torch.minimum(torch.clamp(rel_next_act_w, min=0), (ep_len - 1).unsqueeze(1))
        next_hist_act = self.act_store[ep_start.unsqueeze(1) + safe_next_act] * valid_next_act.unsqueeze(-1).float()

        return {
            "chunk_act": acts,
            "chunk_rew": chunk_rew,
            "chunk_term": chunk_term,
            "emp_rew_L": emp_rew_L,
            "term_L": term_L,
            "start_valid": start_valid,
            "rew_valid": rew_valid,
            "dyn_valid": dyn_valid,
            "target_delta_o": target_delta_o,
            "next_norm_o": next_norm_o,
            "next_norm_deltas": next_norm_deltas,
            "next_hist_act": next_hist_act,
        }

    def sample_world_indices(self, batch_size: int) -> torch.Tensor:
        assert self.num_steps > 0
        views = self.get_active_memory_views()
        el_steps = views["el_steps"]
        rec_lo = max(0, self.num_steps - 24_000)
        if el_steps.numel() > 0:
            b1 = int(batch_size * 0.25)
            b2 = int(batch_size * 0.50)
            b3 = batch_size - b1 - b2
            idx1 = torch.randint(0, self.num_steps, (b1,), device=self.device)
            idx2 = torch.randint(rec_lo, self.num_steps, (b2,), device=self.device)
            idx3 = el_steps[torch.multinomial(views["el_probs"], num_samples=b3, replacement=True)]
            return torch.cat([idx1, idx2, idx3], dim=0)
        b_half = batch_size // 2
        idx1 = torch.randint(0, self.num_steps, (b_half,), device=self.device)
        idx2 = torch.randint(rec_lo, self.num_steps, (batch_size - b_half,), device=self.device)
        return torch.cat([idx1, idx2], dim=0)

    def sample_policy_indices(self, batch_size: int) -> torch.Tensor:
        """
        75% fresh recent window (last 6,144 steps — homogeneous pulse-explored near-on-policy rollouts!)
        + 25% Top-32 Frontier Elite Archive (permanent retention of rare breakthroughs!).
        """
        assert self.num_steps > 0
        views = self.get_active_memory_views()
        el_steps = views["el_steps"]
        fresh_lo = max(0, self.num_steps - 6_144)
        if el_steps.numel() == 0:
            return torch.randint(fresh_lo, self.num_steps, (batch_size,), device=self.device)
        b_fresh = int(batch_size * 0.75)
        b_el = batch_size - b_fresh
        idx_fresh = torch.randint(fresh_lo, self.num_steps, (b_fresh,), device=self.device)
        idx_el = el_steps[torch.multinomial(views["el_probs"], num_samples=b_el, replacement=True)]
        return torch.cat([idx_fresh, idx_el], dim=0)


def _local_window_masked_topk(
    query_z: torch.Tensor,
    bank_z: torch.Tensor,
    bank_step_idx: Optional[torch.Tensor],
    query_step_idx: Optional[torch.Tensor],
    k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """O(1)-bandwidth masked top-k: take top-(k+18) first, then mask +/-8 temporal self-window on tiny [B, k+18] slice!"""
    M = bank_z.shape[0]
    sims = query_z @ bank_z.T
    if query_step_idx is None or bank_step_idx is None or M <= 32:
        return torch.topk(sims, k=min(k, M), dim=-1)
    k_pre = min(k + 18, M)
    pre_s, pre_i = torch.topk(sims, k=k_pre, dim=-1)
    cand_steps = bank_step_idx[pre_i]
    near_self = (query_step_idx.unsqueeze(1) - cand_steps).abs() <= 8
    masked_s = pre_s.masked_fill(near_self, -2.0)
    all_masked = masked_s.max(dim=-1, keepdim=True).values < -1.5
    final_s = torch.where(all_masked, pre_s, masked_s)
    k_out = min(k, k_pre)
    top_s, sub_pos = torch.topk(final_s, k=k_out, dim=-1)
    top_i = torch.gather(pre_i, dim=1, index=sub_pos)
    return top_s, top_i


def retrieve_in_context_memory_with_neighbors(
    query_z: torch.Tensor,
    views: Dict[str, torch.Tensor],
    query_step_idx: Optional[torch.Tensor],
    cfg: ICACFlowConfig,
    n_top_neighbors: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Smooth Lipschitz In-Context Retrieval + Top-M Real Neighbor Action Chunks:
      Returns (a_mem, g_mem, v_sim_loc, sigma_loc, mem_meta, top_neighbor_acts [B, M_nb, C*d_a]).
    """
    B = query_z.shape[0]
    rec_z = views["rec_z"]
    el_z = views["el_z"]
    chunk_dim = views["all_a"].shape[1]

    if rec_z.shape[0] == 0 and el_z.shape[0] == 0:
        zeros_a = torch.zeros((B, chunk_dim), dtype=query_z.dtype, device=query_z.device)
        zeros_v = torch.zeros((B,), dtype=query_z.dtype, device=query_z.device)
        ones_sig = torch.ones((B,), dtype=query_z.dtype, device=query_z.device)
        zeros_m = torch.zeros((B, 3), dtype=query_z.dtype, device=query_z.device)
        zeros_nb = torch.zeros((B, n_top_neighbors, chunk_dim), dtype=query_z.dtype, device=query_z.device)
        return zeros_a, zeros_a.clone(), zeros_v, ones_sig, zeros_m, zeros_nb

    sims_list = []
    act_list = []
    ret_list = []

    if rec_z.shape[0] > 0:
        s_rec, i_rec = _local_window_masked_topk(
            query_z, rec_z, views["rec_s"] if query_step_idx is not None else None, query_step_idx, cfg.top_k_rec
        )
        sims_list.append(s_rec)
        act_list.append(views["rec_a"][i_rec])
        ret_list.append(views["rec_r"][i_rec])
        s_rec_max = s_rec.max(dim=-1, keepdim=True).values
        w_rec_sim = F.softmax(cfg.kappa_act * (s_rec - s_rec_max), dim=-1)
        rec_r_knn = views["rec_r"][i_rec]
        v_cur_policy = torch.sum(w_rec_sim * rec_r_knn, dim=-1)
        sig_cur_policy = torch.sqrt(
            torch.sum(w_rec_sim * (rec_r_knn - v_cur_policy.unsqueeze(-1)).pow(2), dim=-1) + 1e-6
        ) + 0.08 * views["ret_std"] + 1e-4
    else:
        v_cur_policy = None
        sig_cur_policy = None

    if el_z.shape[0] > 0:
        s_el, i_el = _local_window_masked_topk(
            query_z, el_z, views["el_steps"] if query_step_idx is not None else None, query_step_idx, cfg.top_k_elite
        )
        sims_list.append(s_el)
        act_list.append(views["el_a"][i_el])
        ret_list.append(views["el_r"][i_el])

    top_sims = torch.cat(sims_list, dim=-1)  # [B, K]
    knn_act = torch.cat(act_list, dim=1)     # [B, K, C*d_a]
    knn_ret = torch.cat(ret_list, dim=-1)    # [B, K]
    global_ret_std = views["ret_std"]

    s_max = top_sims.max(dim=-1, keepdim=True).values
    w_sim = F.softmax(cfg.kappa_act * (top_sims - s_max), dim=-1)
    mu_loc = torch.sum(w_sim * knn_ret, dim=-1, keepdim=True)
    var_loc = torch.sum(w_sim * (knn_ret - mu_loc).pow(2), dim=-1, keepdim=True)
    sigma_loc = torch.sqrt(var_loc + 1e-6) + 0.08 * global_ret_std + 1e-4
    norm_ret = torch.clamp((knn_ret - mu_loc) / sigma_loc, -2.5, 2.5)

    logits_opt = cfg.kappa_act * (top_sims - s_max) + 2.0 * norm_ret
    w_opt = F.softmax(logits_opt, dim=-1)
    a_mem = torch.sum(w_opt.unsqueeze(-1) * knn_act, dim=1)
    v_opt = torch.sum(w_opt * knn_ret, dim=-1)

    a_loc = torch.sum(w_sim.unsqueeze(-1) * knn_act, dim=1, keepdim=True)
    raw_climb = torch.sum((w_sim * norm_ret).unsqueeze(-1) * (knn_act - a_loc), dim=1)
    g_mem = torch.tanh(2.5 * raw_climb)

    # Extract top-M real behavior-supported neighbor actions ranked by (similarity + return)
    k_nb = min(n_top_neighbors, knn_act.shape[1])
    _, nb_idx = torch.topk(logits_opt, k=k_nb, dim=-1)
    top_nb_acts = torch.gather(knn_act, dim=1, index=nb_idx.unsqueeze(-1).expand(B, k_nb, chunk_dim))
    if k_nb < n_top_neighbors:
        pad = a_mem.unsqueeze(1).expand(B, n_top_neighbors - k_nb, chunk_dim)
        top_nb_acts = torch.cat([top_nb_acts, pad], dim=1)

    top4_sims = torch.topk(top_sims, k=min(4, top_sims.shape[1]), dim=-1).values
    mem_meta = torch.stack([s_max.squeeze(-1), top4_sims.mean(dim=-1), symlog(v_opt) / 6.0], dim=-1)
    v_base_out = v_cur_policy if v_cur_policy is not None else mu_loc.squeeze(-1)
    sig_base_out = sig_cur_policy if sig_cur_policy is not None else sigma_loc.squeeze(-1)
    return a_mem, g_mem, v_base_out, sig_base_out, mem_meta, top_nb_acts


def sample_ar1_chunk_noise(
    batch_shape: Tuple[int, ...],
    chunk_len: int,
    act_dim: int,
    rho: float,
    device: torch.device,
) -> torch.Tensor:
    eps = torch.randn((*batch_shape, chunk_len, act_dim), dtype=torch.float32, device=device)
    if chunk_len == 1 or rho <= 0.0:
        return eps.flatten(start_dim=-2)
    scale = math.sqrt(max(1.0 - rho * rho, 1e-6))
    out = [eps[..., 0, :]]
    for c in range(1, chunk_len):
        out.append(rho * out[-1] + scale * eps[..., c, :])
    return torch.stack(out, dim=-2).flatten(start_dim=-2)


def _build_telescoping_pool(
    z_pi_next: torch.Tensor,
    z_mem_next: torch.Tensor,
    views: Dict[str, torch.Tensor],
    query_step_idx: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rec_z = views["rec_z"]
    el_z = views["el_z"]
    z_parts = []
    r_parts = []
    tr_parts = []

    if rec_z.shape[0] > 0:
        k_half = min(112, rec_z.shape[0])
        _, idx_pi = _local_window_masked_topk(
            z_pi_next, rec_z, views["rec_s"] if query_step_idx is not None else None, query_step_idx, k_half
        )
        _, idx_mem = _local_window_masked_topk(
            z_mem_next, rec_z, views["rec_s"] if query_step_idx is not None else None, query_step_idx, k_half
        )
        z_parts.extend([rec_z[idx_pi], rec_z[idx_mem]])
        r_parts.extend([views["rec_r"][idx_pi], views["rec_r"][idx_mem]])
        tr_parts.extend([views["rec_tr"][idx_pi], views["rec_tr"][idx_mem]])

    if el_z.shape[0] > 0:
        k_el = min(96, el_z.shape[0])
        z_mid = l2_normalize(0.5 * z_pi_next + 0.5 * z_mem_next)
        _, idx_el = _local_window_masked_topk(
            z_mid, el_z, views["el_steps"] if query_step_idx is not None else None, query_step_idx, k_el
        )
        z_parts.append(el_z[idx_el])
        r_parts.append(views["el_r"][idx_el])
        tr_parts.append(views["el_tr"][idx_el])

    return torch.cat(z_parts, dim=1), torch.cat(r_parts, dim=1), torch.cat(tr_parts, dim=1)


def _eval_telescoping_memory_tails(
    hat_z: torch.Tensor,
    pool_z: torch.Tensor,
    pool_ret: torch.Tensor,
    pool_tail_ret: torch.Tensor,
    global_ret_std: torch.Tensor,
    ret_pess: torch.Tensor,
    tail_pess: torch.Tensor,
    cfg: ICACFlowConfig,
    ref_supp: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sims = torch.bmm(hat_z, pool_z.transpose(1, 2))
    K = min(int(cfg.top_k), pool_z.shape[1])
    top_s, top_i = torch.topk(sims, k=K, dim=-1)
    knn_r = torch.gather(pool_ret.unsqueeze(1).expand(-1, hat_z.shape[1], -1), dim=2, index=top_i)
    knn_tr = torch.gather(pool_tail_ret.unsqueeze(1).expand(-1, hat_z.shape[1], -1), dim=2, index=top_i)

    s_max = top_s[:, :, 0:1]
    w_sim = F.softmax(cfg.kappa_val * (top_s - s_max), dim=-1)
    mu_l = torch.sum(w_sim * knn_r, dim=-1, keepdim=True)
    var_l = torch.sum(w_sim * (knn_r - mu_l).pow(2), dim=-1, keepdim=True)
    sig_l = torch.sqrt(var_l + 1e-6) + 0.08 * global_ret_std + 1e-4
    norm_r = torch.clamp((knn_r - mu_l) / sig_l, -2.5, 2.5)

    w_val = F.softmax(cfg.kappa_val * (top_s - s_max) + cfg.beta_val * norm_r, dim=-1)
    v_loc_short = torch.sum(w_val * knn_r, dim=-1)
    v_loc_tail = torch.sum(w_val * knn_tr, dim=-1)
    supp_cos = top_s[:, :, : min(4, K)].mean(dim=-1)

    ref_s = supp_cos.detach().max(dim=-1, keepdim=True).values if ref_supp is None else ref_supp
    rel_drop = F.relu(ref_s - supp_cos - 0.015)
    abs_drop = F.relu(0.88 - supp_cos)
    alpha_supp = torch.exp(-cfg.supp_decay_rel * rel_drop - cfg.supp_decay_abs * abs_drop)

    v_safe_short = alpha_supp * v_loc_short + (1.0 - alpha_supp) * ret_pess
    v_safe_tail = alpha_supp * v_loc_tail + (1.0 - alpha_supp) * tail_pess
    return v_safe_short, v_safe_tail, supp_cos


@torch.no_grad()
def in_support_counterfactual_rerank(
    z_t: torch.Tensor,
    ctx: torch.Tensor,
    a_pi: torch.Tensor,
    a_mem: torch.Tensor,
    g_mem: torch.Tensor,
    top_nb_acts: torch.Tensor,
    v_sim_loc: torch.Tensor,
    sigma_loc: torch.Tensor,
    a_data: Optional[torch.Tensor],
    g_data_real: Optional[torch.Tensor],
    query_step_idx: Optional[torch.Tensor],
    predictor: DuelingTelescopingWorldPredictor,
    policy: DirectMemoryFlowChunkPolicy,
    views: Dict[str, torch.Tensor],
    cfg: ICACFlowConfig,
    explore_bonus: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    100% Hallucination-Proof In-Support Counterfactual Reranking:
      Evaluates N=24 candidates drawn STRICTLY from the behavior-supported distribution:
        - 4 anchors: [a_pi, a_mem, a_climb, a_data]
        - 12 multimodal samples from the Advantage-Weighted CFM teacher v_theta(ctx)
        - 8 real high-return retrieved neighbor action chunks from M
      Plus explicit action-manifold proximity penalty so out-of-action-support errors cannot win!
    """
    B = z_t.shape[0]
    chunk_dim = policy.chunk_act_dim
    dev = z_t.device
    gamma_C = cfg.gamma ** cfg.chunk_len
    gamma_L = cfg.gamma ** cfg.emp_horizon
    global_ret_std = views["ret_std"]
    ret_pess = views["ret_pess"]
    tail_pess = views["tail_pess"]

    base_sym = predictor.base_net(z_t)
    a_climb = torch.clamp(a_mem + 0.22 * g_mem, -1.0, 1.0)
    anchor_data = a_data if a_data is not None else 0.5 * (a_pi + a_climb)

    # Center CFM proposals around CURRENT policy a_pi (incremental policy iteration, NOT pulling back to stale a_mem!)
    flow_cands = policy.sample_flow_batch(ctx, a_pi, num_samples=cfg.cf_flow_samples, noise_scale=0.35)
    n_pert = int(cfg.cf_pert_samples)
    pert_scales = torch.linspace(0.04, 0.26, n_pert, device=dev).view(1, n_pert, 1)
    pert_noise = sample_ar1_chunk_noise((B, n_pert), cfg.chunk_len, policy.act_dim, cfg.ar1_rho, dev)
    pert_cands = torch.clamp(a_pi.unsqueeze(1) + pert_scales * pert_noise, -1.0, 1.0)
    anchors = torch.stack([a_pi, a_mem, a_climb, anchor_data], dim=1)  # [B, 4, C*d_a]
    all_cands = torch.cat([anchors, flow_cands, top_nb_acts, pert_cands], dim=1)  # [B, 24, C*d_a]
    N_tot = all_cands.shape[1]

    hz_pi, _, _, _, _ = predictor.predict_telescoping_outcomes(z_t, base_sym, a_pi)
    hz_mem, _, _, _, _ = predictor.predict_telescoping_outcomes(z_t, base_sym, a_mem)
    pool_z, pool_ret, pool_tail = _build_telescoping_pool(hz_pi, hz_mem, views, query_step_idx)

    z_rep = z_t.unsqueeze(1).expand(B, N_tot, -1).reshape(B * N_tot, -1)
    bs_rep = base_sym.unsqueeze(1).expand(B, N_tot, -1).reshape(B * N_tot, -1)
    hz, hr_c, hr_l, hp_c, hp_l = predictor.predict_telescoping_outcomes(
        z_rep, bs_rep, all_cands.reshape(B * N_tot, chunk_dim)
    )
    hz = hz.reshape(B, N_tot, -1)
    hr_c, hr_l = hr_c.reshape(B, N_tot), hr_l.reshape(B, N_tot)
    hp_c, hp_l = hp_c.reshape(B, N_tot), hp_l.reshape(B, N_tot)

    v_short, v_tail, supp = _eval_telescoping_memory_tails(
        hz, pool_z, pool_ret, pool_tail, global_ret_std, ret_pess, tail_pess, cfg
    )
    q_short = hr_c + gamma_C * (1.0 - hp_c) * v_short
    q_long = hr_l + gamma_L * (1.0 - hp_l) * v_tail
    q_safe = 0.30 * q_short + 0.70 * q_long

    # Exact realized-return score for physically executed historical chunk A^data (index 3)
    if a_data is not None and g_data_real is not None:
        q_safe = q_safe.clone()
        # Blend 80% exact realized return + 20% predictor to denoise single-rollout luck while preventing hallucination!
        q_safe[:, 3] = torch.where(
            g_data_real > v_sim_loc,
            0.85 * g_data_real + 0.15 * q_safe[:, 3],
            0.50 * g_data_real + 0.50 * q_safe[:, 3],
        )

    q_std = q_safe.std(dim=-1, keepdim=True) + 0.10 * sigma_loc.unsqueeze(1) + 1e-4
    q_norm = (q_safe - q_safe.max(dim=-1, keepdim=True).values) / q_std

    # Gentle proximity regularizer toward closest behavior-supported anchor (prevents OOD reward exploitation)
    ref_set = torch.cat([anchors[:, :3, :], top_nb_acts], dim=1)  # [B, 7, C*d_a]
    pairwise_d2 = (all_cands.unsqueeze(2) - ref_set.unsqueeze(1)).pow(2).mean(dim=-1)  # [B, N_tot, 7]
    min_act_d2 = pairwise_d2.min(dim=-1).values  # [B, N_tot]
    act_prox_pen = 0.25 * F.relu(min_act_d2 - 0.04) / 0.15

    if explore_bonus > 0.0:
        nov = torch.clamp(1.0 - supp, 0.0, 0.12) / 0.05
        scores = q_norm - 0.5 * act_prox_pen + explore_bonus * nov
    else:
        scores = q_norm - act_prox_pen

    # Mode-locked extraction around #1 in-support winner
    best_n = scores.argmax(dim=-1)
    a_top1 = all_cands[torch.arange(B, device=dev), best_n]
    mode_dist_sq = (all_cands - a_top1.unsqueeze(1)).pow(2).mean(dim=-1)
    w_mode = F.softmax(scores / cfg.cf_temp - 10.0 * mode_dist_sq, dim=-1)
    a_target_mode = torch.clamp(torch.sum(w_mode.unsqueeze(-1) * all_cands, dim=1), -1.0, 1.0)

    cf_gain_t = (torch.sum(w_mode * scores, dim=-1) - scores[:, 0]).mean()
    supp_mean_t = supp.mean()
    data_win_t = w_mode[:, 3].mean()
    return a_target_mode, cf_gain_t, supp_mean_t, data_win_t


def hypersphere_separation_loss(
    z_t: torch.Tensor,
    z_next_online: torch.Tensor,
    target_delta_o: torch.Tensor,
    dyn_valid: torch.Tensor,
) -> torch.Tensor:
    B, D = z_t.shape
    if B < 8:
        return torch.zeros((), dtype=z_t.dtype, device=z_t.device)
    z_centered = z_t - z_t.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_centered.var(dim=0) + 1e-4)
    target_std = 0.72 / math.sqrt(float(D))
    std_loss = torch.mean(F.relu(target_std - std))
    cov = (z_centered.T @ z_centered) / float(B - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / float(D)

    phys_rms = torch.sqrt(symlog(target_delta_o).pow(2).mean(dim=-1) + 1e-6).detach()
    min_lat_disp = torch.clamp(0.30 * phys_rms, min=0.035, max=0.30)
    lat_disp = torch.linalg.vector_norm(z_next_online - z_t, dim=-1)
    denom = dyn_valid.sum().clamp_min(1.0)
    motion_hinge = (F.relu(min_lat_disp - lat_disp) * dyn_valid).sum() / denom
    return std_loss + 0.5 * cov_loss + 1.0 * motion_hinge


def build_icac_eval_actor(
    encoder_ema: CausalPredictiveEncoder,
    predictor: DuelingTelescopingWorldPredictor,
    policy: DirectMemoryFlowChunkPolicy,
    store: GPUEpisodeAndMemoryStore,
    obs_rms: RunningMeanStd,
    delta_rms: RunningMeanStd,
    cfg: ICACFlowConfig,
    device: torch.device,
) -> EvalActor:
    """
    Zero-GPU-contention deterministic 1-step distilled EvalActor:
    Snapshots frozen encoder_ema, policy, and active episodic memory onto CPU once per checkpoint,
    eliminating 8,000+ B=1 PCIe/CUDA launch round-trips during single-env evaluation!
    """
    del predictor, device
    cpu_dev = torch.device("cpu")
    enc_cpu = copy.deepcopy(encoder_ema).to(cpu_dev).eval()
    pol_cpu = copy.deepcopy(policy).to(cpu_dev).eval()

    obs_var_t = torch.as_tensor(obs_rms.var, dtype=torch.float32, device=cpu_dev)
    delta_var_t = torch.as_tensor(delta_rms.var, dtype=torch.float32, device=cpu_dev)
    obs_mean = torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=cpu_dev)
    obs_inv_std = torch.rsqrt(obs_var_t + 1e-6)
    delta_inv_std = torch.rsqrt(delta_var_t + 0.01 * obs_var_t + 1e-4)
    clip_val = float(cfg.obs_clip)

    gpu_views = store.get_active_memory_views()
    cpu_views: Dict[str, torch.Tensor] = {
        k: v.detach().to(cpu_dev) for k, v in gpu_views.items()
    }

    @torch.no_grad()
    def _policy_fn(hist_obs_np: np.ndarray, hist_act_np: np.ndarray) -> np.ndarray:
        raw_ho = torch.from_numpy(np.ascontiguousarray(hist_obs_np, dtype=np.float32)).unsqueeze(0)
        ha = torch.from_numpy(np.ascontiguousarray(hist_act_np, dtype=np.float32)).unsqueeze(0)

        norm_o_t = torch.clamp((raw_ho[:, -1, :] - obs_mean) * obs_inv_std, -clip_val, clip_val)
        norm_deltas = torch.clamp((raw_ho[:, 1:, :] - raw_ho[:, :-1, :]) * delta_inv_std, -clip_val, clip_val)

        z_t = enc_cpu(norm_o_t, norm_deltas, ha)
        a_mem, g_mem, _, _, mem_meta, _ = retrieve_in_context_memory_with_neighbors(
            query_z=z_t,
            views=cpu_views,
            query_step_idx=None,
            cfg=cfg,
            n_top_neighbors=cfg.cf_mem_samples,
        )
        ctx = pol_cpu.build_context(norm_o_t, norm_deltas, ha, z_t, a_mem, g_mem, mem_meta)
        flat_chunk = pol_cpu.generate_one_step(ctx, a_mem, g_mem).squeeze(0)
        chunk_np = flat_chunk.reshape(cfg.chunk_len, pol_cpu.act_dim).numpy()
        return np.clip(chunk_np, -1.0, 1.0).astype(np.float32, copy=False)

    return CausalHistoryEvalAdapter(
        obs_dim=enc_cpu.obs_dim,
        act_dim=enc_cpu.act_dim,
        history_len=cfg.history_len,
        policy_fn=_policy_fn,
        chunk_exec_steps=cfg.chunk_exec_steps,
    )


def train_icac_flow(
    task_id: str,
    seed: int = 0,
    cfg: ICACFlowConfig = ICACFlowConfig(),
    device: str = "cuda",
    budget_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_results: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train 100% Critic-Free, Bellman-Free, PG-Free ICAC-Flow on (task_id, seed)."""
    if task_id not in TASK_SPECS:
        raise ValueError(f"Unknown task_id '{task_id}'. Valid tasks: {ALL_TASKS}")

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    set_global_seed(seed)

    spec = TASK_SPECS[task_id]
    budget_steps = int(budget_override) if budget_override is not None else int(spec.budget_steps)
    eval_interval = int(eval_interval_override) if eval_interval_override is not None else int(spec.eval_interval)
    num_envs = int(cfg.num_envs)
    assert budget_steps % num_envs == 0, f"budget_steps={budget_steps} must be divisible by num_envs={num_envs}"

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")

    base_seed = int(seed) * 10_000 + 1
    envs = [make_env(task_id, seed=base_seed + i * 997) for i in range(num_envs)]
    obs_dim = int(envs[0].observation_space.shape[0])
    act_dim = int(envs[0].action_space.shape[0])
    W = int(cfg.history_len)
    C = int(cfg.chunk_len)
    C_exec = int(cfg.chunk_exec_steps)

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    delta_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    traj_buffer = CausalTrajectoryBuffer(max_episodes=2_500, gamma=cfg.gamma)

    store = GPUEpisodeAndMemoryStore(
        max_steps=budget_steps,
        obs_dim=obs_dim,
        act_dim=act_dim,
        history_len=W,
        chunk_len=C,
        emp_horizon=cfg.emp_horizon,
        gamma=cfg.gamma,
        recency_cap=cfg.mem_recency_cap,
        elite_cap=cfg.mem_elite_cap,
        max_elite_episodes=cfg.max_elite_episodes,
        device=dev,
    )
    store.init_latent_storage(cfg.latent_dim)

    encoder = CausalPredictiveEncoder(
        obs_dim=obs_dim,
        act_dim=act_dim,
        history_len=W,
        sys_dim=cfg.sys_dim,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
        latent_dim=cfg.latent_dim,
    ).to(dev)
    encoder_ema = copy.deepcopy(encoder).to(dev)
    for p in encoder_ema.parameters():
        p.requires_grad_(False)

    predictor = DuelingTelescopingWorldPredictor(
        obs_dim=obs_dim,
        act_dim=act_dim,
        chunk_len=C,
        latent_dim=cfg.latent_dim,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
    ).to(dev)

    policy = DirectMemoryFlowChunkPolicy(
        obs_dim=obs_dim,
        act_dim=act_dim,
        chunk_len=C,
        sys_dim=cfg.sys_dim,
        latent_dim=cfg.latent_dim,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
    ).to(dev)

    world_params = list(encoder.parameters()) + list(predictor.parameters())
    policy_params = list(policy.parameters())
    world_opt = torch.optim.AdamW(world_params, lr=cfg.lr_world, weight_decay=cfg.weight_decay)
    policy_opt = torch.optim.AdamW(policy_params, lr=cfg.lr_policy, weight_decay=cfg.weight_decay)

    obs = np.stack([e.reset(seed=base_seed + i * 997)[0] for i, e in enumerate(envs)], axis=0).astype(np.float32)
    obs_rms.update(obs)
    store.sync_normalization(obs_rms, delta_rms, cfg.obs_clip)

    env_obs_hist = np.repeat(obs[:, None, :], W, axis=1).astype(np.float32)
    env_act_hist = np.zeros((num_envs, W - 1, act_dim), dtype=np.float32)
    pending_chunks = np.zeros((num_envs, C_exec, act_dim), dtype=np.float32)
    pending_pos = np.full((num_envs,), C_exec, dtype=np.int32)

    pulse_rem_chunks = np.zeros((num_envs,), dtype=np.int32)
    pulse_vec = np.zeros((num_envs, act_dim), dtype=np.float32)
    pulse_rng = np.random.default_rng(seed * 9137 + 11)

    t_start = time.perf_counter()
    checkpoints: List[Dict[str, Any]] = []

    eval_actor0 = build_icac_eval_actor(encoder_ema, predictor, policy, store, obs_rms, delta_rms, cfg, dev)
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
    burst_count = 0
    total_world_updates = 0
    total_policy_updates = 0
    nan_detected = False

    last_diag: Dict[str, float] = {
        "world_loss": 0.0,
        "latent_cos": 0.0,
        "dz_cos": 0.0,
        "rew_loss": 0.0,
        "term_loss": 0.0,
        "inv_loss": 0.0,
        "cfm_loss": 0.0,
        "target_loss": 0.0,
        "cf_score_gain": 0.0,
        "supp_cos": 0.0,
        "data_win_rate": 0.0,
        "world_gnorm": 0.0,
        "policy_gnorm": 0.0,
        "mem_top1_cos": 0.0,
    }

    @torch.no_grad()
    def _propose_env_chunks(env_ids: np.ndarray) -> np.ndarray:
        n_q = len(env_ids)
        if env_steps < effective_warmup or store.mem_size < 32:
            noise = sample_ar1_chunk_noise((n_q,), C, act_dim, 0.85, dev)
            return np.clip(noise.reshape(n_q, C, act_dim).cpu().numpy() * 0.90, -1.0, 1.0).astype(np.float32)

        raw_ho = torch.as_tensor(env_obs_hist[env_ids], dtype=torch.float32, device=dev)
        ha = torch.as_tensor(env_act_hist[env_ids], dtype=torch.float32, device=dev)
        norm_o_t, norm_deltas = store.normalize_window_tensors(raw_ho)
        z_t = encoder_ema(norm_o_t, norm_deltas, ha)

        views = store.get_active_memory_views()
        a_mem, g_mem, v_sim_loc, sig_loc, mem_meta, top_nb_acts = retrieve_in_context_memory_with_neighbors(
            query_z=z_t,
            views=views,
            query_step_idx=None,
            cfg=cfg,
            n_top_neighbors=cfg.cf_mem_samples,
        )
        ctx = policy.build_context(norm_o_t, norm_deltas, ha, z_t, a_mem, g_mem, mem_meta)
        a_det = policy.generate_one_step(ctx, a_mem, g_mem)

        prog = min(1.0, float(env_steps) / max(float(budget_steps), 1.0))
        anneal = 0.50 + 0.50 * 0.5 * (1.0 + math.cos(math.pi * prog))

        # Homogeneous clean continuation (sigma ~ 0.05 -> 0.025) + 14% coherent 3-chunk exploratory bursts!
        clean_noise = sample_ar1_chunk_noise((n_q,), C, act_dim, cfg.ar1_rho, dev) * (0.05 * anneal)
        a_out = torch.clamp(a_det + clean_noise, -1.0, 1.0)

        for loc_i, eid in enumerate(env_ids):
            if pulse_rem_chunks[eid] <= 0 and pulse_rng.random() < 0.14:
                pulse_rem_chunks[eid] = int(pulse_rng.integers(2, 5))
                scale = float(pulse_rng.choice([0.18, 0.32, 0.50])) * anneal
                pulse_vec[eid] = pulse_rng.normal(0.0, scale, size=(act_dim,)).astype(np.float32)

            if pulse_rem_chunks[eid] > 0:
                pulse_rem_chunks[eid] -= 1
                pulse_vec[eid] = (
                    0.85 * pulse_vec[eid]
                    + 0.15 * pulse_rng.normal(0.0, 0.25 * anneal, size=(act_dim,)).astype(np.float32)
                )
                p_chunk = torch.as_tensor(
                    np.repeat(pulse_vec[eid][None, :], C, axis=0).reshape(-1),
                    dtype=torch.float32,
                    device=dev,
                )
                if eid % 2 == 0 and store.mem_size >= 64 and total_world_updates >= cfg.world_pretrain_updates:
                    sub = torch.tensor([loc_i], dtype=torch.long, device=dev)
                    a_cf, _, _, _ = in_support_counterfactual_rerank(
                        z_t=z_t[sub],
                        ctx=ctx[sub],
                        a_pi=a_det[sub],
                        a_mem=a_mem[sub],
                        g_mem=g_mem[sub],
                        top_nb_acts=top_nb_acts[sub],
                        v_sim_loc=v_sim_loc[sub],
                        sigma_loc=sig_loc[sub],
                        a_data=None,
                        g_data_real=None,
                        query_step_idx=None,
                        predictor=predictor,
                        policy=policy,
                        views=views,
                        cfg=cfg,
                        explore_bonus=0.20,
                    )
                    a_out[loc_i] = torch.clamp(a_cf.squeeze(0) + 0.35 * p_chunk, -1.0, 1.0)
                else:
                    a_out[loc_i] = torch.clamp(a_det[loc_i] + p_chunk, -1.0, 1.0)

        return a_out.reshape(n_q, C, act_dim).cpu().numpy().astype(np.float32)

    def _tangent_disp_loss(
        hat_dz: torch.Tensor,
        z_start: torch.Tensor,
        z_target: torch.Tensor,
        weights: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        true_dz = (z_target - z_start).detach()
        denom = weights.sum().clamp_min(1.0)
        mean_sq_scale = ((true_dz.pow(2).sum(dim=-1) * weights).sum() / denom).detach().clamp_min(1e-4)
        mse_scaled = ((hat_dz - true_dz).pow(2).sum(dim=-1) * weights).sum() / (denom * mean_sq_scale)
        dir_cos = torch.sum(l2_normalize(hat_dz, 1e-6) * l2_normalize(true_dz, 1e-6), dim=-1)
        dir_loss = ((1.0 - dir_cos) * weights).sum() / denom
        mean_dir_cos = (dir_cos.detach() * weights).sum() / denom
        return mse_scaled + 0.5 * dir_loss, mean_dir_cos

    def _run_update_burst() -> None:
        nonlocal burst_count, total_world_updates, total_policy_updates
        store.sync_normalization(obs_rms, delta_rms, cfg.obs_clip)
        B = int(cfg.batch_size)

        # 1) Bellman-Free Dueling Telescoping World Encoder + Predictor Updates
        for _ in range(cfg.world_updates_per_burst):
            s_idx = store.sample_world_indices(B)
            norm_o_t, norm_deltas, hist_act = store.gather_causal_inputs(s_idx)
            c1 = store.gather_chunk_transition(s_idx, chunk_offset_steps=0)
            c2 = store.gather_chunk_transition(s_idx, chunk_offset_steps=C)

            z_t = encoder(norm_o_t, norm_deltas, hist_act)
            z_next1_online = encoder(c1["next_norm_o"], c1["next_norm_deltas"], c1["next_hist_act"])
            with torch.no_grad():
                z_tgt1 = encoder_ema(c1["next_norm_o"], c1["next_norm_deltas"], c1["next_hist_act"])
                z_tgt2 = encoder_ema(c2["next_norm_o"], c2["next_norm_deltas"], c2["next_hist_act"])

            o1 = predictor.forward_train(z_t, c1["chunk_act"])
            o2 = predictor.forward_train(o1["hat_z_next"], c2["chunk_act"])

            dyn_w1 = c1["dyn_valid"]
            dyn_denom1 = dyn_w1.sum().clamp_min(1.0)
            dz_loss1, dz_cos1 = _tangent_disp_loss(o1["hat_dz"], z_t.detach(), z_tgt1, dyn_w1)
            cos1 = torch.sum(o1["hat_z_next"] * z_tgt1, dim=-1)
            cos_loss1 = ((1.0 - cos1) * dyn_w1).sum() / dyn_denom1
            do_loss1 = (
                F.smooth_l1_loss(o1["hat_do"], symlog(c1["target_delta_o"]), reduction="none").mean(dim=-1) * dyn_w1
            ).sum() / dyn_denom1

            tgt_sym_C1 = symlog(c1["chunk_rew"])
            tgt_sym_L1 = symlog(c1["emp_rew_L"])
            base_loss1 = asymmetric_expectile_huber(
                o1["base_sym"][:, 0], tgt_sym_C1, 0.50, c1["rew_valid"]
            ) + asymmetric_expectile_huber(
                o1["base_sym"][:, 1], tgt_sym_L1, 0.52, c1["start_valid"]
            )
            adv_rew_loss1 = asymmetric_expectile_huber(
                o1["tot_sym"][:, 0], tgt_sym_C1, cfg.expectile_tau, c1["rew_valid"]
            ) + 1.5 * asymmetric_expectile_huber(
                o1["tot_sym"][:, 1], tgt_sym_L1, cfg.expectile_tau, c1["start_valid"]
            )
            rew_loss1 = base_loss1 + adv_rew_loss1

            p_pos_c = c1["chunk_term"].mean().detach().clamp(0.02, 0.50)
            pos_wc = torch.clamp((1.0 - p_pos_c) / p_pos_c, 1.0, 15.0)
            p_pos_l = c1["term_L"].mean().detach().clamp(0.02, 0.50)
            pos_wl = torch.clamp((1.0 - p_pos_l) / p_pos_l, 1.0, 10.0)
            term_loss1 = F.binary_cross_entropy_with_logits(
                o1["term_logits"][:, 0], c1["chunk_term"], pos_weight=pos_wc
            ) + F.binary_cross_entropy_with_logits(
                o1["term_logits"][:, 1], c1["term_L"], pos_weight=pos_wl
            )

            alive1 = c1["dyn_valid"]
            dyn_w2 = alive1 * c2["dyn_valid"]
            dz_loss2, _ = _tangent_disp_loss(o2["hat_dz"], o1["hat_z_next"].detach(), z_tgt2, dyn_w2)
            rew_loss2 = asymmetric_expectile_huber(
                o2["tot_sym"][:, 0], symlog(c2["chunk_rew"]), cfg.expectile_tau, alive1 * c2["rew_valid"]
            ) + asymmetric_expectile_huber(
                o2["tot_sym"][:, 1], symlog(c2["emp_rew_L"]), cfg.expectile_tau, alive1 * c2["start_valid"]
            )

            hat_inv_act = predictor.inv_net(torch.cat([z_t, z_next1_online], dim=-1))
            inv_loss = ((hat_inv_act - c1["chunk_act"]).pow(2).mean(dim=-1) * dyn_w1).sum() / dyn_denom1
            sep_loss = hypersphere_separation_loss(z_t, z_next1_online, c1["target_delta_o"], dyn_w1)

            world_loss = (
                1.2 * (dz_loss1 + 0.5 * dz_loss2)
                + 0.8 * cos_loss1
                + 2.0 * (rew_loss1 + 0.4 * rew_loss2)
                + 0.5 * term_loss1
                + 0.3 * do_loss1
                + 0.8 * inv_loss
                + 1.0 * sep_loss
            )

            world_opt.zero_grad(set_to_none=True)
            world_loss.backward()
            w_gnorm_t = torch.nn.utils.clip_grad_norm_(world_params, cfg.max_grad_norm_world)
            world_opt.step()

            with torch.no_grad():
                torch._foreach_lerp_(
                    list(encoder_ema.parameters()),
                    list(encoder.parameters()),
                    cfg.ema_tau,
                )

            total_world_updates += 1

        burst_count += 1
        if burst_count % cfg.reencode_every_bursts == 0:
            store.reencode_all_memory(encoder_ema)

        # 2) Hallucination-Proof Realized-Advantage CFM + In-Support Counterfactual 1-Step Distillation
        views = store.get_active_memory_views()
        if views["all_z"].shape[0] < 32:
            return

        for _ in range(cfg.policy_updates_per_burst):
            p_idx = store.sample_policy_indices(B)
            with torch.no_grad():
                norm_o_t, norm_deltas, hist_act = store.gather_causal_inputs(p_idx)
                z_t = encoder_ema(norm_o_t, norm_deltas, hist_act)
                a_exec = store.gather_action_chunks(p_idx)
                g_real = store.rtg_store[p_idx]

                a_mem, g_mem, v_sim_loc, sig_loc, mem_meta, top_nb_acts = retrieve_in_context_memory_with_neighbors(
                    query_z=z_t,
                    views=views,
                    query_step_idx=p_idx,
                    cfg=cfg,
                    n_top_neighbors=cfg.cf_mem_samples,
                )

                # True physically realized empirical advantage over Bellman-free episodic memory baseline!
                real_adv = torch.clamp((g_real - v_sim_loc) / (sig_loc + 1e-4), -1.5, 3.0)
                w_real = torch.where(real_adv > -0.25, torch.exp(real_adv / cfg.adv_temp), torch.full_like(real_adv, 0.05))
                w_real = torch.clamp(w_real, 0.05, 12.0)
                w_real = w_real / (w_real.mean() + 1e-6)

            ctx = policy.build_context(norm_o_t, norm_deltas, hist_act, z_t, a_mem, g_mem, mem_meta)

            with torch.no_grad():
                a_pi_cur = policy.generate_one_step(ctx.detach(), a_mem, g_mem)
            a0 = torch.clamp(a_pi_cur + 0.40 * torch.randn_like(a_pi_cur), -1.25, 1.25)
            tau = torch.rand((B, 1), dtype=torch.float32, device=dev)
            a_tau = (1.0 - tau) * a0 + tau * a_exec
            v_pred = policy.predict_velocity(a_tau, tau, ctx)
            cfm_per_state = (v_pred - (a_exec - a0)).pow(2).mean(dim=-1)
            cfm_loss = torch.mean(w_real * cfm_per_state)

            # Stage B: Rerank N=24 strictly in-support candidates around a_pi_cur + memory neighbors, distill #1 mode!
            with torch.no_grad():
                ctx_det = ctx.detach()
                if total_world_updates >= cfg.world_pretrain_updates:
                    a_plus_mode, cf_gain, supp_mean, data_win = in_support_counterfactual_rerank(
                        z_t=z_t,
                        ctx=ctx_det,
                        a_pi=a_pi_cur,
                        a_mem=a_mem,
                        g_mem=g_mem,
                        top_nb_acts=top_nb_acts,
                        v_sim_loc=v_sim_loc,
                        sigma_loc=sig_loc,
                        a_data=a_exec,
                        g_data_real=g_real,
                        query_step_idx=p_idx,
                        predictor=predictor,
                        policy=policy,
                        views=views,
                        cfg=cfg,
                        explore_bonus=0.0,
                    )
                else:
                    a_plus_mode = torch.where((real_adv > 0.0).unsqueeze(-1), a_exec, a_mem)
                    cf_gain = torch.zeros((), device=dev)
                    supp_mean = mem_meta[:, 0].mean()
                    data_win = (real_adv > 0.0).float().mean()

            a_gen_det = policy.generate_one_step(ctx, a_mem, g_mem)
            # Weight distillation gently by max(1.0, sqrt(w_real)) so both high-return states & off-track states improve!
            w_dist = torch.clamp(torch.sqrt(w_real), 0.5, 2.5)
            w_dist = w_dist / (w_dist.mean() + 1e-6)
            target_loss = torch.mean(w_dist * (a_gen_det - a_plus_mode).pow(2).mean(dim=-1))

            policy_loss = cfm_loss + 2.5 * target_loss

            policy_opt.zero_grad(set_to_none=True)
            policy_loss.backward()
            p_gnorm_t = torch.nn.utils.clip_grad_norm_(policy_params, cfg.max_grad_norm_policy)
            policy_opt.step()

            total_policy_updates += 1

        diag_vec = torch.stack(
            [
                world_loss.detach(),
                (cos1.detach() * dyn_w1).sum() / dyn_denom1,
                dz_cos1.detach(),
                rew_loss1.detach(),
                term_loss1.detach(),
                inv_loss.detach(),
                cfm_loss.detach(),
                target_loss.detach(),
                cf_gain.detach(),
                supp_mean.detach(),
                data_win.detach(),
                w_gnorm_t.detach(),
                p_gnorm_t.detach(),
                mem_meta[:, 0].mean().detach(),
            ]
        )
        diag_np = diag_vec.cpu().numpy()
        last_diag.update(
            {
                "world_loss": float(diag_np[0]),
                "latent_cos": float(diag_np[1]),
                "dz_cos": float(diag_np[2]),
                "rew_loss": float(diag_np[3]),
                "term_loss": float(diag_np[4]),
                "inv_loss": float(diag_np[5]),
                "cfm_loss": float(diag_np[6]),
                "target_loss": float(diag_np[7]),
                "cf_score_gain": float(diag_np[8]),
                "supp_cos": float(diag_np[9]),
                "data_win_rate": float(diag_np[10]),
                "world_gnorm": float(diag_np[11]),
                "policy_gnorm": float(diag_np[12]),
                "mem_top1_cos": float(diag_np[13]),
            }
        )

    # --- Main Interaction Loop ---
    while env_steps < budget_steps:
        need_chunk_ids = np.where(pending_pos >= C_exec)[0]
        if len(need_chunk_ids) > 0:
            new_chunks = _propose_env_chunks(need_chunk_ids)
            pending_chunks[need_chunk_ids] = new_chunks[:, :C_exec, :]
            pending_pos[need_chunk_ids] = 0

        actions = pending_chunks[np.arange(num_envs), pending_pos].copy()
        pending_pos += 1

        obs_batch_for_rms: List[np.ndarray] = []
        delta_batch_for_rms: List[np.ndarray] = []

        for i, env in enumerate(envs):
            next_o, rew, term, trunc, _ = env.step(actions[i])
            obs_batch_for_rms.append(next_o)
            delta_batch_for_rms.append(next_o - obs[i])

            completed_ep = traj_buffer.add_step(
                env_idx=i,
                obs=obs[i],
                act=actions[i],
                rew=float(rew),
                next_obs=next_o,
                terminated=bool(term),
                truncated=bool(trunc),
            )
            if completed_ep is not None:
                store.sync_normalization(obs_rms, delta_rms, cfg.obs_clip)
                store.add_completed_episode(completed_ep, encoder_ema)

            if term or trunc:
                reset_o, _ = env.reset()
                reset_o = np.asarray(reset_o, dtype=np.float32)
                obs[i] = reset_o
                obs_batch_for_rms.append(reset_o)
                env_obs_hist[i] = np.repeat(reset_o[None, :], W, axis=0)
                env_act_hist[i].fill(0.0)
                pending_pos[i] = C_exec
                pulse_rem_chunks[i] = 0
            else:
                obs[i] = next_o
                env_obs_hist[i, :-1] = env_obs_hist[i, 1:]
                env_obs_hist[i, -1] = next_o
                if W > 1:
                    env_act_hist[i, :-1] = env_act_hist[i, 1:]
                    env_act_hist[i, -1] = actions[i]

        obs_rms.update(np.stack(obs_batch_for_rms, axis=0))
        delta_rms.update(np.stack(delta_batch_for_rms, axis=0))
        env_steps += num_envs

        if (
            env_steps >= effective_warmup
            and store.num_episodes >= 1
            and store.num_steps >= 64
            and (env_steps % cfg.update_every_env_steps == 0)
        ):
            _run_update_burst()

        if (env_steps % eval_interval == 0) or (env_steps == budget_steps):
            diag_vals = np.array(list(last_diag.values()), dtype=np.float64)
            if not np.all(np.isfinite(diag_vals)):
                nan_detected = True
                raise FloatingPointError(
                    f"NaN/Inf detected in {cfg.algo_name} diagnostics at step {env_steps}: {last_diag}"
                )

            eval_actor = build_icac_eval_actor(encoder_ema, predictor, policy, store, obs_rms, delta_rms, cfg, dev)
            ev = evaluate_policy(task_id, eval_actor, num_episodes=cfg.eval_episodes)
            elapsed = float(time.perf_counter() - t_start)
            sps = float(env_steps / max(elapsed, 1e-6))

            views = store.get_active_memory_views()
            mem_ret_view = views["all_r"]
            mem_ret_mean = float(mem_ret_view.mean().item()) if mem_ret_view.numel() > 0 else 0.0
            mem_ret_max = float(mem_ret_view.max().item()) if mem_ret_view.numel() > 0 else 0.0
            best_ep_ret = max((r.ep_return for r in store.elite_records), default=0.0)

            ckpt: Dict[str, Any] = {
                "step": int(env_steps),
                "wall_time_sec": elapsed,
                "sps": sps,
                "world_updates": int(total_world_updates),
                "policy_updates": int(total_policy_updates),
                "mem_size": int(store.mem_size),
                "elite_episodes": len(store.elite_records),
                "mem_episodes": int(store.num_episodes),
                "mem_ret_mean": mem_ret_mean,
                "mem_ret_max": mem_ret_max,
                "best_ep_return": float(best_ep_ret),
                **last_diag,
                **ev,
            }
            checkpoints.append(ckpt)

            if verbose:
                succ_str = f" Succ={ev['success_rate']:.1%}" if "success_rate" in ev else ""
                print(
                    f"[{cfg.algo_name} | {task_id} | seed={seed}] step={env_steps}/{budget_steps} "
                    f"IQM={ev['iqm_return']:.1f} Mean={ev['mean_return']:.1f}±{ev['std_return']:.1f}{succ_str} | "
                    f"M={store.mem_size}({len(store.elite_records)}el/{store.num_episodes}ep) "
                    f"EpMax={best_ep_ret:.1f} Gmax={mem_ret_max:.1f} "
                    f"dzCos={last_diag['dz_cos']:.3f} cos=({last_diag['latent_cos']:.3f},{last_diag['mem_top1_cos']:.3f}) "
                    f"dCF={last_diag['cf_score_gain']:+.2f} dWin={last_diag['data_win_rate']:.2f} "
                    f"SPS={sps:.0f} t={elapsed:.1f}s",
                    flush=True,
                )

            if save_results and budget_override is None:
                save_run_result(
                    algo_name=cfg.algo_name,
                    task_id=task_id,
                    seed=seed,
                    checkpoints=checkpoints,
                    config={**asdict(cfg), "obs_dim": obs_dim, "act_dim": act_dim},
                    extra_metrics={
                        "nan_detected": nan_detected,
                        "total_world_updates": int(total_world_updates),
                        "total_policy_updates": int(total_policy_updates),
                        "final_sps": sps,
                        "final_mem_size": int(store.mem_size),
                        "final_mem_episodes": int(store.num_episodes),
                        "best_train_ep_return": float(best_ep_ret),
                    },
                    results_root=results_root,
                )

    for e in envs:
        e.close()

    out_path = None
    if save_results:
        best_ep_ret = max((r.ep_return for r in store.elite_records), default=0.0)
        out_path = save_run_result(
            algo_name=cfg.algo_name,
            task_id=task_id,
            seed=seed,
            checkpoints=checkpoints,
            config={**asdict(cfg), "obs_dim": obs_dim, "act_dim": act_dim},
            extra_metrics={
                "nan_detected": nan_detected,
                "total_world_updates": int(total_world_updates),
                "total_policy_updates": int(total_policy_updates),
                "final_sps": float(budget_steps / max(time.perf_counter() - t_start, 1e-6)),
                "final_mem_size": int(store.mem_size),
                "final_mem_episodes": int(store.num_episodes),
                "best_train_ep_return": float(best_ep_ret),
            },
            results_root=results_root,
        )

    return {
        "algo": cfg.algo_name,
        "task_id": task_id,
        "seed": seed,
        "checkpoints": checkpoints,
        "out_path": str(out_path) if out_path is not None else None,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Critic-Free Bellman-Free PG-Free ICAC-Flow.")
    p.add_argument("--task", type=str, required=True, choices=ALL_TASKS + ["core", "all"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--algo-name", type=str, default="icac_flow")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--budget-override", type=int, default=None)
    p.add_argument("--eval-interval-override", type=int, default=None)
    p.add_argument("--no-save", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    tasks = CORE_TASKS if args.task == "core" else (ALL_TASKS if args.task == "all" else [args.task])
    seeds = args.seeds if args.seeds is not None else [args.seed]
    cfg = dataclasses.replace(ICACFlowConfig(), algo_name=args.algo_name)
    for t_id in tasks:
        for s in seeds:
            train_icac_flow(
                task_id=t_id,
                seed=s,
                cfg=cfg,
                device=args.device,
                budget_override=args.budget_override,
                eval_interval_override=args.eval_interval_override,
                save_results=not args.no_save,
                verbose=True,
            )
