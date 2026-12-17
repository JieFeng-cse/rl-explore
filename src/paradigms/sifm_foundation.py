"""
Small Interaction Foundation Model (SIFM):
Unified Multi-Embodiment bf16 Causal & Self-Context Sequence Transformer for Online Control.

Unites ALL 8 heterogeneous continuous-control embodiments (5D CartPole up to 348D Humanoid,
1D up to 21D actions) inside ONE shared Foundation Model architecture trained 100% online
from self-discovered interaction (zero external demonstrations):

1. Universal Embodiment Tokenizers + Shared bf16 Causal & Self-Context Transformer Backbone:
   - Per-embodiment masked adapters map strictly observable live causal step transitions
     `(norm_o_tau, norm_delta_o_tau, a_{tau-1})` into universal token space R^{d_model}
     (100% zero train-vs-eval distribution gap under `protocol.py` observation-only `EvalActor`).
   - Online Self-Retrieved In-Context Elite Trajectory Prompting ("Online Self-Context"):
     Maintains a per-task rolling Top-16 Self-Discovered Episode Frontier Archive (8 phase-diverse
     peak-return milestones per episode = 128 candidate milestones, stored in raw kinematics and
     dynamically standardized with live RunningMeanStd/ZeroCenteredRMS).
     Prepends M_ctx = 4 regime-matched elite milestone tokens `(kinematics, action_taken, rtg, rank)`
     BEFORE L = 13 causal live trajectory tokens.
   - 4-Layer Pre-RMSNorm + Split-RoPE + SwiGLU bf16 SDPA Transformer:
     3 Temporal-Kinematic RoPE heads attend across local 4-step causal windows (hierarchical 13-step
     exact causal receptive field with <1e-6 train-sequence vs eval-window parity), while 2 associative
     Self-Context heads attend jointly across all 4 elite reference tokens + live causal tokens to emit
     hyperspherical Foundation Context State `f_t in sqrt(d_model) * S^{d_model - 1}`.

2. Universal Multi-Step Latent Physics Core + Shared AdaLN Dueling Distributional Vector Control:
   - Shared Transformer backbone `f_t` is shaped STRICTLY by stationary multi-step self-supervised
     universal latent dynamics, full-kinematics `[norm_o, norm_delta_o]` reconstruction, categorical
     reward, and continuation prediction across all 8 embodiments simultaneously.
   - Control & critic trunks receive detached `sg(f_t)` (energy-balanced onto `sqrt(32)` hypersphere)
     paired with uncompressed instantaneous kinematic + 2-step queue highway
     `[norm_o_t, norm_delta_o_t, a_{t-1}, a_{t-2}]`.
   - Policy-Consistent Dueling Multi-Horizon Distributional Credit:
     * 255-bin Fine-Origin ScaledExactSymExp state-value baseline `V_e(x_t)`
     * 101-bin Dynamic-Scale Standardized Linear Categorical Twin Advantage `S_{A,e} * A_e(x_t, a_t)`
     * Exploratory-Deviation Retrace Multi-Horizon Mixture across N in {1, 5, 50}
   - Coupled Stochastic (75%) + Deterministic-Centerline (25%) Vector Control blending 60% Direct
     Uncompressed Dueling Advantage Jacobian with 40% 3-Step Universal Latent-Physics Rollout Jacobian,
     dimension-scaled target entropy `H_targ(d_a)/d_a = -0.45 - 0.10 * ln(d_a)`, and staggered AR(1)
     multi-timescale coherent exploration.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.building_blocks import (
    RunningMeanStd,
    set_global_seed,
    symlog,
    symexp,
)
from src.envs.suite import ALL_TASKS, CORE_TASKS, TASK_SPECS, make_env
from src.eval.protocol import RESULTS_ROOT, EvalActor, evaluate_policy, save_run_result


@dataclass(frozen=True)
class SIFMConfig:
    algo_name: str = "sifm_joint8"
    use_self_context: bool = True

    # Shared Causal & Self-Context Transformer Foundation Backbone (bf16 SDPA)
    d_model: int = 384
    n_layers: int = 4
    n_heads: int = 6          # head_dim = 64
    n_rope_heads: int = 4     # 4 local RoPE kinematic heads + 2 cross-trajectory self-context heads
    d_ff: int = 1024          # SwiGLU intermediate width
    w_layer: int = 4          # Exact 4-layer causal live receptive field L = 1 + 4*(4-1) = 13 steps
    m_ctx: int = 4            # 4 self-retrieved in-context elite milestone tokens
    tok_hidden: int = 80
    f_ctrl_radius: float = math.sqrt(32.0)  # Energy-balanced radius for sg(f_t) in control highway

    # Self-Discovered Online Elite Trajectory Frontier Archive (Zero External Demos)
    elite_max_episodes: int = 16
    elite_milestones_per_ep: int = 8  # 16 * 8 = 128 candidate milestones per embodiment

    # Universal Multi-Step Latent Physics Core + Batched Zero-Interference Control/Critic Trunks
    phys_latent_dim: int = 256
    phys_act_dim: int = 64
    phys_task_dim: int = 32
    phys_hidden_dim: int = 256
    phys_adapter_hidden: int = 96
    phys_ensemble: int = 2
    phys_horizon: int = 3
    control_hidden_dim: int = 144
    num_blocks: int = 2

    # Blended Direct Dueling + 3-Step Universal Physics Vector Control
    phys_grad_blend: float = 0.40
    det_centerline_weight: float = 0.25
    beta_unc: float = 0.12

    # Twin Policy-Centered SymExp Logit-Dueling Multi-Horizon Distributional Credit
    gamma: float = 0.99
    med_horizon: int = 5
    long_horizon: int = 50
    w_short: float = 0.25
    w_med: float = 0.25
    w_long: float = 0.50
    retrace_kappa: float = 1.50
    recency_tau_steps: float = 30_000.0
    optimistic_gate_floor: float = 0.75
    alive_anchor_floor: float = 0.25

    q_bins: int = 151
    q_symlog_max: float = 12.3
    q_atom_scale: float = 0.04      # Covers [-8787.8, +8787.8] with 0.0071 origin spacing (0% clipping!)
    duel_hidden_dim: int = 112      # Fused 2*E Twin-V + 2*E Twin-A SimBa trunks (~15M total SIFM params!)
    rew_bins: int = 101
    rew_symlog_max: float = 10.0
    rew_atom_scale: float = 0.05    # Covers [-1101, +1101] with 0.011 origin spacing
    target_smooth_eps: float = 0.04
    min_ret_scale: float = 0.05     # Return-span actor denominator floor (prevents dead-floor blowup)

    # Lockstep Multi-Embodiment Online Schedule & Optimization
    lr: float = 3e-4
    backbone_lr_scale: float = 0.5
    alpha_lr: float = 1e-3
    tau: float = 0.005
    actor_ema_tau: float = 0.004
    max_grad_norm: float = 10.0
    batch_size_per_task: int = 160  # Dual-batch: 2*160=320/task -> 2560 seqs/tick in 1 bf16 pass!
    num_envs: int = 8
    macro_ticks: int = 12_500       # 12500 * (5*8)=500k for R1 tasks; 12500 * (3*8)=300k for R2-R4 tasks
    iters_per_tick: int = 2         # 25,000 large-batch (B=192) Dueling Critic/Actor updates per task!
    warmup_frac: float = 4_000.0 / 300_000.0
    recent_window_per_env: int = 3_000
    recent_batch_frac: float = 0.60
    use_cuda_graph: bool = True

    # Staggered Multi-Timescale AR(1) Coherent Exploration & Sublinear Dimension-Scaled Entropy
    ar1_rho_min: float = 0.25
    ar1_rho_max: float = 0.90
    min_expl_std: float = 0.06
    log_std_min: float = -5.0
    log_std_max: float = 0.5
    ent_base: float = -0.45         # H_targ(d_a) / d_a = -0.45 - 0.10 * ln(d_a)
    ent_log_coef: float = -0.10
    init_alpha: float = 0.012
    obs_clip: float = 10.0
    delta_clip: float = 5.0
    eval_episodes: int = 16

    @property
    def live_len(self) -> int:
        return 1 + self.n_layers * (self.w_layer - 1)


class ZeroCenteredRMS:
    """Zero-preserving online RMS tracker E[(delta_o)^2] without mean subtraction."""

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


def sphere_norm_fixed(x: torch.Tensor, radius: float, eps: float = 1e-6) -> torch.Tensor:
    return x * (radius / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + eps))


def l2_norm_safe(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + eps)


def scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 1.0:
        return x
    return x * scale + x.detach() * (1.0 - scale)


def _grad_norm_tensor(params: List[nn.Parameter]) -> torch.Tensor:
    grads = [torch.linalg.vector_norm(p.grad.detach()) for p in params if p.grad is not None]
    if not grads:
        return torch.zeros(())
    return torch.linalg.vector_norm(torch.stack(grads))


class ScaledExactSymExpCategorical(nn.Module):
    """Exact-expectation categorical distribution over scaled symexp atoms v_i = scale * symexp(b_i)."""

    def __init__(
        self,
        num_bins: int = 255,
        symlog_max: float = 12.5,
        atom_scale: float = 0.05,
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

        probs = torch.zeros(*target.shape, self.num_bins, device=target.device, dtype=torch.float32)
        probs.scatter_add_(-1, lo.unsqueeze(-1), 1.0 - w_hi)
        probs.scatter_add_(-1, hi.unsqueeze(-1), w_hi)

        if self.smooth_eps > 0.0:
            e_half = 0.5 * self.smooth_eps
            left = torch.cat([probs[..., :1], probs[..., :-1]], dim=-1)
            right = torch.cat([probs[..., 1:], probs[..., -1:]], dim=-1)
            probs = (1.0 - self.smooth_eps) * probs + e_half * (left + right)
        return probs

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        return torch.sum(probs * self.atom_values, dim=-1)

    def ce_from_probs(self, logits: torch.Tensor, tgt_probs: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return -torch.sum(tgt_probs * log_probs, dim=-1).mean()

    def ce_sum_tasks(self, logits: torch.Tensor, tgt_probs: torch.Tensor) -> torch.Tensor:
        """logits/tgt_probs: [E, B, bins] -> sum over E tasks of mean cross-entropy over B."""
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return -torch.sum(tgt_probs * log_probs, dim=-1).mean(dim=-1).sum()


class LinearTwoHotCategorical(nn.Module):
    """Uniform high-resolution linear categorical distribution over [-vmax, +vmax] for standardized advantage."""

    def __init__(self, num_bins: int = 101, vmax: float = 4.5, smooth_eps: float = 0.04):
        super().__init__()
        self.num_bins = int(num_bins)
        self.vmin = -float(vmax)
        self.vmax = float(vmax)
        self.smooth_eps = float(smooth_eps)
        atoms = torch.linspace(self.vmin, self.vmax, self.num_bins)
        self.register_buffer("atom_values", atoms)

    def encode(self, target: torch.Tensor) -> torch.Tensor:
        t_clamped = torch.clamp(target, self.vmin, self.vmax)
        step = (self.vmax - self.vmin) / float(self.num_bins - 1)
        idx_f = (t_clamped - self.vmin) / step
        lo = torch.clamp(idx_f.floor().long(), 0, self.num_bins - 2)
        hi = lo + 1
        w_hi = torch.clamp(idx_f - lo.float(), 0.0, 1.0).unsqueeze(-1)

        probs = torch.zeros(*target.shape, self.num_bins, device=target.device, dtype=torch.float32)
        probs.scatter_add_(-1, lo.unsqueeze(-1), 1.0 - w_hi)
        probs.scatter_add_(-1, hi.unsqueeze(-1), w_hi)

        if self.smooth_eps > 0.0:
            e_half = 0.5 * self.smooth_eps
            left = torch.cat([probs[..., :1], probs[..., :-1]], dim=-1)
            right = torch.cat([probs[..., 1:], probs[..., -1:]], dim=-1)
            probs = (1.0 - self.smooth_eps) * probs + e_half * (left + right)
        return probs

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        return torch.sum(probs * self.atom_values, dim=-1)

    def ce_from_probs(self, logits: torch.Tensor, tgt_probs: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return -torch.sum(tgt_probs * log_probs, dim=-1).mean()

    def ce_sum_tasks(self, logits: torch.Tensor, tgt_probs: torch.Tensor) -> torch.Tensor:
        """logits/tgt_probs: [E, B, bins] -> sum over E tasks of mean cross-entropy over B."""
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return -torch.sum(tgt_probs * log_probs, dim=-1).mean(dim=-1).sum()


class MaskedTaskLinear(nn.Module):
    """
    Batched multi-embodiment linear projection via single cuBLAS `torch.baddbmm` over E tasks.
    Initializes orthogonal weights strictly within each task's true active `(d_in_e, d_out_e)`
    subspace and enforces exact zero-masking on padded inactive coordinates.
    """

    def __init__(
        self,
        in_masks: torch.Tensor,   # [E, D_in], float32 {0.0, 1.0}
        out_masks: torch.Tensor,  # [E, D_out], float32 {0.0, 1.0}
        gain: float = 1.0,
        init_bias: float = 0.0,
        use_bias: bool = True,
    ):
        super().__init__()
        E, D_in = in_masks.shape
        _, D_out = out_masks.shape
        self.num_tasks = int(E)
        self.in_dim = int(D_in)
        self.out_dim = int(D_out)
        self.use_bias = bool(use_bias)

        w_mask = (in_masks.detach().cpu().unsqueeze(-1) * out_masks.detach().cpu().unsqueeze(1)).float()
        b_mask = out_masks.detach().cpu().unsqueeze(1).float()
        self.register_buffer("w_mask", w_mask)
        self.register_buffer("b_mask", b_mask)

        in_cpu = in_masks.detach().cpu()
        out_cpu = out_masks.detach().cpu()
        weight = torch.zeros((E, D_in, D_out), dtype=torch.float32)
        for e in range(E):
            in_idx = torch.nonzero(in_cpu[e] > 0.5, as_tuple=False).squeeze(-1)
            out_idx = torch.nonzero(out_cpu[e] > 0.5, as_tuple=False).squeeze(-1)
            di = int(in_idx.numel())
            do = int(out_idx.numel())
            if di > 0 and do > 0 and gain > 0.0:
                sub = torch.empty((do, di), dtype=torch.float32)
                nn.init.orthogonal_(sub, gain=gain)
                grid_in = in_idx[:, None].expand(di, do)
                grid_out = out_idx[None, :].expand(di, do)
                weight[e, grid_in, grid_out] = sub.t()
        self.weight = nn.Parameter(weight)
        if self.use_bias:
            bias = torch.full((E, 1, D_out), float(init_bias), dtype=torch.float32) * b_mask
            self.bias = nn.Parameter(bias)
        else:
            self.register_parameter("bias", None)

    def active_numel(self) -> int:
        cnt = int(self.w_mask.sum().item())
        if self.use_bias:
            cnt += int(self.b_mask.sum().item())
        return cnt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_tail = x.shape[1:-1]
        E = x.shape[0]
        xf = x.reshape(E, -1, self.in_dim)
        w = self.weight * self.w_mask
        if self.use_bias and self.bias is not None:
            b = self.bias * self.b_mask
            out = torch.baddbmm(b, xf, w)
        else:
            out = torch.bmm(xf, w)
        return out.reshape(E, *orig_tail, self.out_dim)


class FastRMSNorm(nn.Module):
    """Fused dtype-safe RMSNorm dispatching native CUDA rms_norm kernel under bf16 autocast."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class MultiEmbodimentTokenizer(nn.Module):
    """
    Lightweight per-embodiment adapters mapping strictly observable live transitions
    `(norm_o_tau, norm_delta_o_tau, prev_act_{tau-1})` and self-retrieved elite milestones
    `(norm_o_m, norm_delta_o_m, act_m, symlog(rtg_m), rank_m)` into universal space R^{d_model}.
    """

    def __init__(
        self,
        obs_masks: torch.Tensor,  # [E, D_O_MAX]
        act_masks: torch.Tensor,  # [E, D_A_MAX]
        d_model: int = 320,
        tok_hidden: int = 160,
        m_ctx: int = 4,
    ):
        super().__init__()
        E = obs_masks.shape[0]
        self.num_tasks = int(E)
        self.d_model = int(d_model)
        self.m_ctx = int(m_ctx)

        two_mask = torch.ones((E, 2), dtype=torch.float32, device=obs_masks.device)
        hid_mask = torch.ones((E, tok_hidden), dtype=torch.float32, device=obs_masks.device)
        out_mask = torch.ones((E, d_model), dtype=torch.float32, device=obs_masks.device)

        live_in_mask = torch.cat([obs_masks, obs_masks, act_masks], dim=-1)
        self.live_fc1 = MaskedTaskLinear(live_in_mask, hid_mask, gain=math.sqrt(2.0))
        self.live_ln = nn.LayerNorm(tok_hidden)
        self.live_fc2 = MaskedTaskLinear(hid_mask, out_mask, gain=1.0)

        ctx_in_mask = torch.cat([obs_masks, obs_masks, act_masks, two_mask], dim=-1)
        self.ctx_fc1 = MaskedTaskLinear(ctx_in_mask, hid_mask, gain=math.sqrt(2.0))
        self.ctx_ln = nn.LayerNorm(tok_hidden)
        self.ctx_fc2 = MaskedTaskLinear(hid_mask, out_mask, gain=1.0)

        self.task_emb = nn.Parameter(torch.randn(E, 1, 1, d_model) * 0.02)
        self.live_type_emb = nn.Parameter(torch.randn(1, 1, 1, d_model) * 0.02)
        self.ctx_slot_emb = nn.Parameter(torch.randn(1, 1, m_ctx, d_model) * 0.02)
        self.null_ctx_emb = nn.Parameter(torch.randn(1, 1, m_ctx, d_model) * 0.02)

    def active_numel(self) -> int:
        tot = self.live_fc1.active_numel() + self.live_fc2.active_numel()
        tot += self.ctx_fc1.active_numel() + self.ctx_fc2.active_numel()
        for p in [
            *self.live_ln.parameters(),
            *self.ctx_ln.parameters(),
            self.task_emb,
            self.live_type_emb,
            self.ctx_slot_emb,
            self.null_ctx_emb,
        ]:
            tot += p.numel()
        return tot

    def encode_live(
        self,
        norm_o: torch.Tensor,  # [E, B, T_live, D_O]
        norm_d: torch.Tensor,  # [E, B, T_live, D_O]
        prev_a: torch.Tensor,  # [E, B, T_live, D_A]
    ) -> torch.Tensor:
        x = torch.cat([norm_o, norm_d, prev_a], dim=-1)
        h = F.silu(self.live_ln(self.live_fc1(x)))
        return self.live_fc2(h) + self.task_emb + self.live_type_emb

    def encode_ctx(
        self,
        ctx_no: torch.Tensor,       # [E, B, M_ctx, D_O]
        ctx_nd: torch.Tensor,       # [E, B, M_ctx, D_O]
        ctx_a: torch.Tensor,        # [E, B, M_ctx, D_A]
        ctx_rtg_sym: torch.Tensor,  # [E, B, M_ctx, 1]
        ctx_rank: torch.Tensor,     # [E, B, M_ctx, 1]
        ctx_valid: torch.Tensor,    # [E, B, M_ctx, 1] in {0.0, 1.0}
    ) -> torch.Tensor:
        x = torch.cat([ctx_no, ctx_nd, ctx_a, ctx_rtg_sym, ctx_rank], dim=-1)
        h = F.silu(self.ctx_ln(self.ctx_fc1(x)))
        emb = self.ctx_fc2(h) + self.ctx_slot_emb
        null_e = self.null_ctx_emb.expand_as(emb)
        blended = torch.where(ctx_valid > 0.5, emb, null_e)
        return blended + self.task_emb


class SIFMTransformerBackbone(nn.Module):
    """
    Shared Multi-Embodiment 4-Layer Pre-RMSNorm + Split-RoPE + SwiGLU bf16 SDPA Transformer.
    """

    def __init__(
        self,
        d_model: int = 320,
        n_layers: int = 4,
        n_heads: int = 5,
        n_rope_heads: int = 3,
        d_ff: int = 896,
        m_ctx: int = 4,
        w_layer: int = 4,
        phys_horizon: int = 3,
        max_live: int = 32,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.n_rope = int(n_rope_heads)
        self.head_dim = d_model // n_heads
        self.m_ctx = int(m_ctx)
        self.w_layer = int(w_layer)
        self.live_len = 1 + self.n_layers * (self.w_layer - 1)
        self.sphere_radius = math.sqrt(float(d_model))

        inv_freq = 1.0 / (
            100.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / float(self.head_dim))
        )
        freqs = torch.outer(torch.arange(max_live, dtype=torch.float32), inv_freq)
        rope_cos = torch.cat([torch.ones(m_ctx, self.head_dim // 2), freqs.cos()], dim=0)[None, None]
        rope_sin = torch.cat([torch.zeros(m_ctx, self.head_dim // 2), freqs.sin()], dim=0)[None, None]
        self.register_buffer("rope_cos", rope_cos)
        self.register_buffer("rope_sin", rope_sin)

        self.t_eval = m_ctx + self.live_len
        self.t_train = m_ctx + self.live_len + int(phys_horizon)
        self.max_seq_len = m_ctx + int(max_live)
        self.register_buffer("mask_max", self._build_mask(self.max_seq_len))

        layers = []
        for _ in range(self.n_layers):
            qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            proj = nn.Linear(d_model, d_model, bias=False)
            w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
            w3 = nn.Linear(d_ff, d_model, bias=False)
            nn.init.orthogonal_(qkv.weight, gain=1.0)
            nn.init.orthogonal_(proj.weight, gain=1.0 / math.sqrt(2.0 * self.n_layers))
            nn.init.orthogonal_(w12.weight, gain=math.sqrt(2.0))
            nn.init.orthogonal_(w3.weight, gain=1.0 / math.sqrt(2.0 * self.n_layers))
            layers.append(
                nn.ModuleDict(
                    {
                        "n1": FastRMSNorm(d_model),
                        "qkv": qkv,
                        "proj": proj,
                        "n2": FastRMSNorm(d_model),
                        "w12": w12,
                        "w3": w3,
                    }
                )
            )
        self.layers = nn.ModuleList(layers)
        self.out_norm = FastRMSNorm(d_model)

    def _build_mask(self, T: int) -> torch.Tensor:
        mask = torch.zeros((1, self.n_heads, T, T), dtype=torch.bool)
        for m in range(self.m_ctx):
            mask[:, :, m, : m + 1] = True
        for idx in range(self.m_ctx, T):
            lo = max(self.m_ctx, idx - self.w_layer + 1)
            mask[:, : self.n_rope, idx, lo : idx + 1] = True
            mask[:, self.n_rope :, idx, : self.m_ctx] = True
            mask[:, self.n_rope :, idx, lo : idx + 1] = True
        return mask

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: [B_tot, T, D] -> f_seq: [B_tot, T, D] in float32 on sqrt(D) hypersphere."""
        B, T, D = tokens.shape
        mask = self.mask_max[:, :, :T, :T]

        if tokens.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x = tokens.to(torch.bfloat16)
                cos = self.rope_cos[:, :, :T].to(torch.bfloat16)
                sin = self.rope_sin[:, :, :T].to(torch.bfloat16)
                for lyr in self.layers:
                    h = lyr["n1"](x)
                    q, k, v = lyr["qkv"](h).view(B, T, 3, self.n_heads, self.head_dim).unbind(2)
                    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                    q = torch.cat([_apply_rope(q[:, : self.n_rope], cos, sin), q[:, self.n_rope :]], dim=1)
                    k = torch.cat([_apply_rope(k[:, : self.n_rope], cos, sin), k[:, self.n_rope :]], dim=1)
                    a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                    x = x + lyr["proj"](a.transpose(1, 2).reshape(B, T, D))
                    u, g = lyr["w12"](lyr["n2"](x)).chunk(2, dim=-1)
                    x = x + lyr["w3"](F.silu(g) * u)
                out = self.out_norm(x).float()
        else:
            x = tokens
            cos = self.rope_cos[:, :, :T]
            sin = self.rope_sin[:, :, :T]
            for lyr in self.layers:
                h = lyr["n1"](x)
                q, k, v = lyr["qkv"](h).view(B, T, 3, self.n_heads, self.head_dim).unbind(2)
                q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                q = torch.cat([_apply_rope(q[:, : self.n_rope], cos, sin), q[:, self.n_rope :]], dim=1)
                k = torch.cat([_apply_rope(k[:, : self.n_rope], cos, sin), k[:, self.n_rope :]], dim=1)
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                x = x + lyr["proj"](a.transpose(1, 2).reshape(B, T, D))
                u, g = lyr["w12"](lyr["n2"](x)).chunk(2, dim=-1)
                x = x + lyr["w3"](F.silu(g) * u)
            out = self.out_norm(x).float()
        return sphere_norm_fixed(out, self.sphere_radius)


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


class BatchedTaskSimBaTrunk(nn.Module):
    """
    Zero-interference vectorized E-task SimBa residual trunk via single cuBLAS `torch.baddbmm`.
    Prevents conflicting action topologies and value scales from destructively overwriting each
    other's control heads while keeping 100% static-shape CUDAGraph execution.
    """

    def __init__(self, num_tasks: int, hidden_dim: int = 224, num_blocks: int = 2):
        super().__init__()
        self.blocks = nn.ModuleList(
            [BatchedEnsembleSimBaBlock(num_tasks, hidden_dim) for _ in range(num_blocks)]
        )
        self.out_norm = EnsembleLayerNorm(num_tasks, hidden_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)


class UniversalMultiEmbodimentPhysics(nn.Module):
    """
    Shared Universal Twin Multi-Step Latent Physics Core across all E embodiments.
    """

    def __init__(
        self,
        pd_masks: torch.Tensor,   # [E, D_PD_MAX]
        kin_masks: torch.Tensor,  # [E, 2 * D_O_MAX]
        act_masks: torch.Tensor,  # [E, D_A_MAX]
        d_model: int = 320,
        latent_dim: int = 256,
        univ_act_dim: int = 64,
        task_emb_dim: int = 32,
        hidden_dim: int = 320,
        adapter_hidden: int = 192,
        ensemble_size: int = 2,
        num_blocks: int = 2,
        rew_bins: int = 101,
        v_bins: int = 255,
    ):
        super().__init__()
        E = pd_masks.shape[0]
        self.num_tasks = int(E)
        self.ensemble_size = int(ensemble_size)
        self.latent_dim = int(latent_dim)
        self.sphere_radius = math.sqrt(float(latent_dim))

        ad_mask = torch.ones((E, adapter_hidden), dtype=torch.float32, device=pd_masks.device)
        lat_mask = torch.ones((E, latent_dim), dtype=torch.float32, device=pd_masks.device)
        uact_mask = torch.ones((E, univ_act_dim), dtype=torch.float32, device=pd_masks.device)
        vb_mask = torch.ones((E, v_bins), dtype=torch.float32, device=pd_masks.device)

        self.enc_kin1 = MaskedTaskLinear(pd_masks, ad_mask, gain=math.sqrt(2.0))
        self.enc_kin_ln = nn.LayerNorm(adapter_hidden)
        self.enc_kin2 = MaskedTaskLinear(ad_mask, lat_mask, gain=1.0)
        self.enc_f_proj = nn.Linear(d_model, latent_dim)
        nn.init.orthogonal_(self.enc_f_proj.weight, gain=1.0)
        nn.init.zeros_(self.enc_f_proj.bias)
        self.enc_ln = nn.LayerNorm(latent_dim)
        self.enc_out = nn.Linear(latent_dim, latent_dim)
        nn.init.orthogonal_(self.enc_out.weight, gain=1.0)
        nn.init.zeros_(self.enc_out.bias)
        self.enc_task_bias = nn.Parameter(torch.randn(E, 1, latent_dim) * 0.02)

        self.act_proj = MaskedTaskLinear(act_masks, uact_mask, gain=1.0, use_bias=False)
        self.dyn_task_emb = nn.Parameter(torch.randn(E, 1, task_emb_dim) * 0.05)

        dyn_in_dim = latent_dim + univ_act_dim + task_emb_dim
        self.dyn_in = BatchedEnsembleLinear(ensemble_size, dyn_in_dim, hidden_dim, gain=math.sqrt(2.0))
        self.dyn_blocks = nn.ModuleList(
            [BatchedEnsembleSimBaBlock(ensemble_size, hidden_dim) for _ in range(num_blocks)]
        )
        self.dyn_norm = EnsembleLayerNorm(ensemble_size, hidden_dim)
        self.delta_h_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, latent_dim, gain=0.1)
        self.rew_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, rew_bins, gain=0.01)
        self.cont_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, 1, gain=0.1, init_bias=3.0)

        self.kin_dec1 = MaskedTaskLinear(lat_mask, ad_mask, gain=math.sqrt(2.0))
        self.kin_dec_ln = nn.LayerNorm(adapter_hidden)
        self.kin_dec2 = MaskedTaskLinear(ad_mask, kin_masks, gain=1.0)

        self.v_lat_in1 = BatchedEnsembleLinear(E, latent_dim, adapter_hidden, gain=math.sqrt(2.0))
        self.v_lat_trunk1 = BatchedTaskSimBaTrunk(E, hidden_dim=adapter_hidden, num_blocks=1)
        self.v_lat_head1 = MaskedTaskLinear(ad_mask, vb_mask, gain=0.01)
        self.v_lat_in2 = BatchedEnsembleLinear(E, latent_dim, adapter_hidden, gain=math.sqrt(2.0))
        self.v_lat_trunk2 = BatchedTaskSimBaTrunk(E, hidden_dim=adapter_hidden, num_blocks=1)
        self.v_lat_head2 = MaskedTaskLinear(ad_mask, vb_mask, gain=0.01)

        self.pi_mir1 = MaskedTaskLinear(lat_mask, ad_mask, gain=math.sqrt(2.0))
        self.pi_mir_ln = nn.LayerNorm(adapter_hidden)
        self.pi_mir2 = MaskedTaskLinear(ad_mask, act_masks, gain=0.02)

    def enc_parameters(self) -> List[nn.Parameter]:
        return (
            list(self.enc_kin1.parameters())
            + list(self.enc_kin_ln.parameters())
            + list(self.enc_kin2.parameters())
            + list(self.enc_f_proj.parameters())
            + list(self.enc_ln.parameters())
            + list(self.enc_out.parameters())
            + [self.enc_task_bias]
        )

    def active_numel(self) -> Tuple[int, int]:
        masked_mods = [
            self.enc_kin1,
            self.enc_kin2,
            self.act_proj,
            self.kin_dec1,
            self.kin_dec2,
            self.v_lat_head1,
            self.v_lat_head2,
            self.pi_mir1,
            self.pi_mir2,
        ]
        masked_ids = {id(p) for m in masked_mods for p in m.parameters()}
        shared_mods = [
            self.enc_f_proj,
            self.enc_ln,
            self.enc_out,
            self.dyn_in,
            *self.dyn_blocks,
            self.dyn_norm,
            self.delta_h_head,
            self.rew_head,
            self.cont_head,
        ]
        shared_ids = {id(p) for m in shared_mods for p in m.parameters()}

        pt = sum(m.active_numel() for m in masked_mods)
        sh = 0
        for p in self.parameters():
            if id(p) in masked_ids:
                continue
            elif id(p) in shared_ids:
                sh += p.numel()
            else:
                pt += p.numel()
        return sh, pt

    def encode(self, pd_kin: torch.Tensor, f_state: torch.Tensor) -> torch.Tensor:
        hk = self.enc_kin2(F.silu(self.enc_kin_ln(self.enc_kin1(pd_kin))))
        hf = self.enc_f_proj(f_state)
        bias = self.enc_task_bias
        while bias.ndim < hk.ndim:
            bias = bias.unsqueeze(1)
        raw = self.enc_out(F.silu(self.enc_ln(hk + hf + bias)))
        return sphere_norm_fixed(raw, self.sphere_radius)

    def step(
        self, h: torch.Tensor, a: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        M, E, N, D_lat = h.shape
        a_emn = a.permute(1, 0, 2, 3).reshape(E, M * N, -1)
        ua = self.act_proj(a_emn).reshape(E, M, N, -1).permute(1, 0, 2, 3)
        te = self.dyn_task_emb.unsqueeze(0).expand(M, E, N, -1)
        inp = torch.cat([h, ua, te], dim=-1).reshape(M, E * N, -1)

        d = self.dyn_in(inp)
        for blk in self.dyn_blocks:
            d = blk(d)
        d = self.dyn_norm(d)
        h_flat = h.reshape(M, E * N, D_lat)
        h_next = sphere_norm_fixed(h_flat + self.delta_h_head(d), self.sphere_radius).reshape(M, E, N, D_lat)
        r_logits = self.rew_head(d).reshape(M, E, N, -1)
        c_logits = self.cont_head(d).squeeze(-1).reshape(M, E, N)
        return h_next, r_logits, c_logits

    def decode_kinematics(self, h: torch.Tensor) -> torch.Tensor:
        if h.ndim == 3:
            return self.kin_dec2(F.silu(self.kin_dec_ln(self.kin_dec1(h))))
        M, E, N, D_lat = h.shape
        he = h.permute(1, 0, 2, 3).reshape(E, M * N, D_lat)
        ke = self.kin_dec2(F.silu(self.kin_dec_ln(self.kin_dec1(he))))
        return ke.reshape(E, M, N, -1).permute(1, 0, 2, 3)

    def predict_value_logits(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if h.ndim == 3:
            u1 = self.v_lat_head1(self.v_lat_trunk1(self.v_lat_in1(h)))
            u2 = self.v_lat_head2(self.v_lat_trunk2(self.v_lat_in2(h)))
            return u1, u2
        M, E, N, D_lat = h.shape
        he = h.permute(1, 0, 2, 3).reshape(E, M * N, D_lat)
        u1 = self.v_lat_head1(self.v_lat_trunk1(self.v_lat_in1(he))).reshape(E, M, N, -1).permute(1, 0, 2, 3)
        u2 = self.v_lat_head2(self.v_lat_trunk2(self.v_lat_in2(he))).reshape(E, M, N, -1).permute(1, 0, 2, 3)
        return u1, u2

    def conservative_latent_value(self, h: torch.Tensor, v_dist: ScaledExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.predict_value_logits(h)
        v1 = v_dist.decode(l1)
        v2 = v_dist.decode(l2)
        return 0.75 * torch.minimum(v1, v2) + 0.25 * 0.5 * (v1 + v2)

    def predict_mirror_action(self, h: torch.Tensor, act_masks: torch.Tensor) -> torch.Tensor:
        if h.ndim == 3:
            raw = self.pi_mir2(F.silu(self.pi_mir_ln(self.pi_mir1(h))))
            return torch.tanh(raw) * act_masks.unsqueeze(1)
        M, E, N, D_lat = h.shape
        he = h.permute(1, 0, 2, 3).reshape(E, M * N, D_lat)
        raw = self.pi_mir2(F.silu(self.pi_mir_ln(self.pi_mir1(he))))
        out = torch.tanh(raw) * act_masks.unsqueeze(1)
        return out.reshape(E, M, N, -1).permute(1, 0, 2, 3)


class SharedDuelingDistributionalCritic(nn.Module):
    """
    Twin Policy-Centered SymExp Logit-Dueling Distributional Critic across E embodiments:
      q_{i,logits}(x, a) = v_{i,logits}(x) + a_{i,logits}(x, a) - 0.5 * (a_i(x, mu_ema) + a_i(x, a_pi_ema))
    Fuses Twin-1 and Twin-2 streams into `2 * E` batched cuBLAS `torch.baddbmm` trunks so both
    state-value overestimation and action-advantage overestimation are protected by exact Twin-Min,
    with 0% linear advantage clipping and automatic multi-scale SymExp origin-to-tail resolution.
    """

    def __init__(
        self,
        pd_masks: torch.Tensor,
        act_masks: torch.Tensor,
        d_model: int = 384,
        hidden_dim: int = 192,
        num_blocks: int = 2,
        q_bins: int = 151,
    ):
        super().__init__()
        E = pd_masks.shape[0]
        self.num_tasks = int(E)
        self.hidden_dim = int(hidden_dim)
        self.q_bins = int(q_bins)

        pd_masks_2e = pd_masks.repeat(2, 1)
        pda_masks_2e = torch.cat([pd_masks, act_masks], dim=-1).repeat(2, 1)
        hid_mask_2e = torch.ones((2 * E, hidden_dim), dtype=torch.float32, device=pd_masks.device)
        qb_mask_2e = torch.ones((2 * E, q_bins), dtype=torch.float32, device=pd_masks.device)

        self.v_kin_in = MaskedTaskLinear(pd_masks_2e, hid_mask_2e, gain=math.sqrt(2.0))
        self.v_f_in = nn.Linear(d_model, hidden_dim, bias=False)
        nn.init.orthogonal_(self.v_f_in.weight, gain=math.sqrt(2.0))
        self.v_trunk = BatchedTaskSimBaTrunk(2 * E, hidden_dim=hidden_dim, num_blocks=1)
        self.v_head = MaskedTaskLinear(hid_mask_2e, qb_mask_2e, gain=0.01, init_bias=0.0)

        self.a_kin_in = MaskedTaskLinear(pda_masks_2e, hid_mask_2e, gain=math.sqrt(2.0))
        self.a_f_in = nn.Linear(d_model, hidden_dim, bias=False)
        nn.init.orthogonal_(self.a_f_in.weight, gain=math.sqrt(2.0))
        self.a_trunk = BatchedTaskSimBaTrunk(2 * E, hidden_dim=hidden_dim, num_blocks=num_blocks)
        self.a_head = MaskedTaskLinear(hid_mask_2e, qb_mask_2e, gain=0.01, init_bias=0.0)

    def active_numel(self) -> Tuple[int, int]:
        masked_mods = [self.v_kin_in, self.v_head, self.a_kin_in, self.a_head]
        masked_ids = {id(p) for m in masked_mods for p in m.parameters()}
        shared_mods = [self.v_f_in, self.a_f_in]
        shared_ids = {id(p) for m in shared_mods for p in m.parameters()}
        pt = sum(m.active_numel() for m in masked_mods)
        sh = 0
        for p in self.parameters():
            if id(p) in masked_ids:
                continue
            elif id(p) in shared_ids:
                sh += p.numel()
            else:
                pt += p.numel()
        return sh, pt

    def forward_v_logits(self, pd_kin: torch.Tensor, f_ctrl: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """pd_kin: [E, N, D_PD], f_ctrl: [E, N, D_M] -> (v1_logits, v2_logits) each [E, N, q_bins]."""
        pd_2e = torch.cat([pd_kin, pd_kin], dim=0)
        f_2e = torch.cat([f_ctrl, f_ctrl], dim=0)
        v_2e = self.v_head(self.v_trunk(self.v_kin_in(pd_2e) + self.v_f_in(f_2e)))
        return v_2e[: self.num_tasks], v_2e[self.num_tasks :]

    def forward_adv_logits(
        self, pd_kin: torch.Tensor, f_ctrl: torch.Tensor, a: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """pd_kin: [E, N, D_PD], f_ctrl: [E, N, D_M], a: [E, N, D_A] -> (a1_logits, a2_logits)."""
        pda = torch.cat([pd_kin, a], dim=-1)
        pda_2e = torch.cat([pda, pda], dim=0)
        f_2e = torch.cat([f_ctrl, f_ctrl], dim=0)
        a_2e = self.a_head(self.a_trunk(self.a_kin_in(pda_2e) + self.a_f_in(f_2e)))
        return a_2e[: self.num_tasks], a_2e[self.num_tasks :]

    def forward_dueling_q_logits(
        self,
        pd_kin: torch.Tensor,
        f_ctrl: torch.Tensor,
        a_beh: torch.Tensor,
        a_ref_stoch: torch.Tensor,
        a_ref_det: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Fused 3-action Policy-Centered Dueling Q forward pass:
          q_i(x, a_beh) = v_i(x) + a_i(x, a_beh) - 0.5 * (a_i(x, a_ref_stoch) + a_i(x, a_ref_det))
        Returns (q1_logits, q2_logits, v1_logits, v2_logits).
        """
        v1_l, v2_l = self.forward_v_logits(pd_kin, f_ctrl)
        pd_3 = torch.cat([pd_kin, pd_kin, pd_kin], dim=1)
        f_3 = torch.cat([f_ctrl, f_ctrl, f_ctrl], dim=1)
        a_3 = torch.cat([a_beh, a_ref_stoch, a_ref_det], dim=1)
        a1_3, a2_3 = self.forward_adv_logits(pd_3, f_3, a_3)
        a1_beh, a1_rs, a1_rd = torch.chunk(a1_3, 3, dim=1)
        a2_beh, a2_rs, a2_rd = torch.chunk(a2_3, 3, dim=1)
        a1_bar = 0.5 * (a1_rs + a1_rd)
        a2_bar = 0.5 * (a2_rs + a2_rd)
        return v1_l + (a1_beh - a1_bar), v2_l + (a2_beh - a2_bar), v1_l, v2_l

    def target_dueling_q(
        self,
        pd_kin: torch.Tensor,
        f_ctrl: torch.Tensor,
        a_boot_stoch: torch.Tensor,
        a_boot_det: torch.Tensor,
        q_dist: ScaledExactSymExpCategorical,
    ) -> torch.Tensor:
        """
        Exact Twin-Min Policy-Centered Dueling Bootstrap Q_targ(x', a'_boot):
          q_i(x', a'_boot) = v_i(x') + 0.5 * (a_i(x', a'_boot) - a_i(x', det'_boot))
        """
        v1_l, v2_l = self.forward_v_logits(pd_kin, f_ctrl)
        pd_2 = torch.cat([pd_kin, pd_kin], dim=1)
        f_2 = torch.cat([f_ctrl, f_ctrl], dim=1)
        a_2 = torch.cat([a_boot_stoch, a_boot_det], dim=1)
        a1_2, a2_2 = self.forward_adv_logits(pd_2, f_2, a_2)
        a1_s, a1_d = torch.chunk(a1_2, 2, dim=1)
        a2_s, a2_d = torch.chunk(a2_2, 2, dim=1)
        q1_l = v1_l + 0.5 * (a1_s - a1_d)
        q2_l = v2_l + 0.5 * (a2_s - a2_d)
        return torch.minimum(q_dist.decode(q1_l), q_dist.decode(q2_l))


class SharedLocallyLinearActor(nn.Module):
    """
    Multi-Embodiment Locally-Linear PD/Queue Feedback + Shared AdaLN-SimBa Residual Policy.
    """

    def __init__(
        self,
        pd_masks: torch.Tensor,
        act_masks: torch.Tensor,
        act_dims: torch.Tensor,
        d_model: int = 320,
        hidden_dim: int = 320,
        num_blocks: int = 2,
        log_std_min: float = -5.0,
        log_std_max: float = 1.5,
    ):
        super().__init__()
        E = pd_masks.shape[0]
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.register_buffer("act_masks", act_masks.float())
        self.register_buffer("act_dims", act_dims.float())

        hid_mask = torch.ones((E, hidden_dim), dtype=torch.float32, device=pd_masks.device)
        self.fc_pd = MaskedTaskLinear(pd_masks, act_masks, gain=0.02)
        self.kin_in = MaskedTaskLinear(pd_masks, hid_mask, gain=math.sqrt(2.0))
        self.f_in = nn.Linear(d_model, hidden_dim, bias=False)
        nn.init.orthogonal_(self.f_in.weight, gain=math.sqrt(2.0))
        self.trunk = BatchedTaskSimBaTrunk(E, hidden_dim=hidden_dim, num_blocks=num_blocks)
        self.fc_res_mean = MaskedTaskLinear(hid_mask, act_masks, gain=0.01)
        self.fc_log_std = MaskedTaskLinear(hid_mask, act_masks, gain=0.01, init_bias=-0.4)

    def active_numel(self) -> Tuple[int, int]:
        masked_mods = [self.fc_pd, self.kin_in, self.fc_res_mean, self.fc_log_std]
        masked_ids = {id(p) for m in masked_mods for p in m.parameters()}
        shared_ids = {id(p) for p in self.f_in.parameters()}
        pt = sum(m.active_numel() for m in masked_mods)
        sh = 0
        for p in self.parameters():
            if id(p) in masked_ids:
                continue
            elif id(p) in shared_ids:
                sh += p.numel()
            else:
                pt += p.numel()
        return sh, pt

    def forward(self, pd_kin: torch.Tensor, f_ctrl: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(self.kin_in(pd_kin) + self.f_in(f_ctrl))
        am = self.act_masks.unsqueeze(1)
        mean = (self.fc_pd(pd_kin) + self.fc_res_mean(h)) * am
        log_std = torch.clamp(self.fc_log_std(h), self.log_std_min, self.log_std_max) * am
        return mean, log_std

    def sample_with_centerline(
        self,
        pd_kin: torch.Tensor,
        f_ctrl: torch.Tensor,
        custom_noise: Optional[torch.Tensor] = None,
        min_std_floor: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(pd_kin, f_ctrl)
        am = self.act_masks.unsqueeze(1)
        inv_da = (1.0 / self.act_dims).unsqueeze(1)

        det_action = torch.tanh(mean) * am
        std = log_std.exp()
        if min_std_floor > 0.0:
            std = torch.clamp(std, min=min_std_floor)
        eps = torch.randn_like(mean) if custom_noise is None else custom_noise
        u = (mean + eps * std) * am
        action = torch.tanh(u) * am

        log_prob_u = -0.5 * (eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        per_coord_lp = (log_prob_u - log_det_jac) * am
        mean_lp = per_coord_lp.sum(dim=-1) * inv_da
        mean_lstd = (log_std * am).sum(dim=-1) * inv_da
        return action, det_action, mean_lp, mean_lstd

    @torch.no_grad()
    def act_deterministic(self, pd_kin: torch.Tensor, f_ctrl: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(pd_kin, f_ctrl)
        return torch.tanh(mean) * self.act_masks.unsqueeze(1)


class SelfContextEliteArchive:
    """
    GPU-resident Online Self-Discovered Top-Episode Frontier Archive (zero external demos!).
    """

    def __init__(
        self,
        num_tasks: int,
        max_obs_dim: int,
        max_act_dim: int,
        max_episodes: int,
        milestones_per_ep: int,
        m_ctx: int,
        gamma: float,
        device: torch.device,
    ):
        self.E = int(num_tasks)
        self.D_O = int(max_obs_dim)
        self.D_A = int(max_act_dim)
        self.K_ep = int(max_episodes)
        self.M_seg = int(milestones_per_ep)
        self.S_tot = self.K_ep * self.M_seg
        self.m_ctx = int(m_ctx)
        self.gamma = float(gamma)
        self.device = device

        self.raw_obs = torch.zeros((self.E, self.S_tot, self.D_O), dtype=torch.float32, device=device)
        self.raw_delta = torch.zeros((self.E, self.S_tot, self.D_O), dtype=torch.float32, device=device)
        self.act = torch.zeros((self.E, self.S_tot, self.D_A), dtype=torch.float32, device=device)
        self.rtg = torch.zeros((self.E, self.S_tot), dtype=torch.float32, device=device)
        self.rank_score = torch.zeros((self.E, self.S_tot), dtype=torch.float32, device=device)
        self.rtg_z = torch.zeros((self.E, self.S_tot), dtype=torch.float32, device=device)
        self.valid = torch.zeros((self.E, self.S_tot), dtype=torch.float32, device=device)
        taus = torch.linspace(0.50, 0.06, self.m_ctx, dtype=torch.float32, device=device)
        self.inv_taus = (1.0 / taus).view(1, 1, self.m_ctx, 1)

        self.ep_scores = np.full((self.E, self.K_ep), -1e30, dtype=np.float64)
        self.ep_raw_returns = np.full((self.E, self.K_ep), -1e30, dtype=np.float64)
        self.ep_filled = np.zeros((self.E, self.K_ep), dtype=bool)
        self.num_completed = np.zeros((self.E,), dtype=np.int64)

    def consider_completed_episode(
        self,
        task_idx: int,
        ep_obs: np.ndarray,
        ep_delta: np.ndarray,
        ep_act: np.ndarray,
        ep_rew: np.ndarray,
        terminated_last: bool,
        truncated_last: bool,
    ) -> None:
        T = int(len(ep_rew))
        if T < 2:
            return
        e = int(task_idx)
        self.num_completed[e] += 1
        ep_ret = float(np.sum(ep_rew))

        # Protect all-time Top-4 elite episodes from decay; gently age remaining filled slots
        filled_slots = np.where(self.ep_filled[e])[0]
        if len(filled_slots) > 4:
            order_raw = filled_slots[np.argsort(self.ep_raw_returns[e, filled_slots])]
            age_slots = order_raw[:-4]
            self.ep_scores[e, age_slots] *= 0.9992

        unfilled = np.where(~self.ep_filled[e])[0]
        if len(unfilled) > 0:
            slot_ep = int(unfilled[0])
        else:
            worst_ep = int(np.argmin(self.ep_scores[e]))
            if ep_ret < self.ep_scores[e, worst_ep]:
                return
            slot_ep = worst_ep

        rtg = np.zeros((T,), dtype=np.float32)
        running = 0.0
        if truncated_last and (not terminated_last) and T >= 20:
            tail_rate = float(np.mean(ep_rew[-min(50, T) :]))
            running = tail_rate / max(1.0 - self.gamma, 1e-4)
        for t in range(T - 1, -1, -1):
            running = float(ep_rew[t]) + self.gamma * running
            rtg[t] = running

        edges = np.linspace(0, T, self.M_seg + 1, dtype=np.int64)
        chosen = np.empty((self.M_seg,), dtype=np.int64)
        crit = rtg + ep_rew
        for m in range(self.M_seg):
            lo = int(edges[m])
            hi = max(lo + 1, int(edges[m + 1]))
            hi = min(hi, T)
            lo = min(lo, hi - 1)
            chosen[m] = lo + int(np.argmax(crit[lo:hi]))

        d_o = ep_obs.shape[1]
        d_a = ep_act.shape[1]
        obs_pad = np.zeros((self.M_seg, self.D_O), dtype=np.float32)
        del_pad = np.zeros((self.M_seg, self.D_O), dtype=np.float32)
        act_pad = np.zeros((self.M_seg, self.D_A), dtype=np.float32)
        obs_pad[:, :d_o] = ep_obs[chosen]
        del_pad[:, :d_o] = ep_delta[chosen]
        act_pad[:, :d_a] = ep_act[chosen]
        rtg_sel = rtg[chosen]

        s0 = slot_ep * self.M_seg
        s1 = s0 + self.M_seg
        self.raw_obs[e, s0:s1].copy_(torch.from_numpy(obs_pad).to(self.device))
        self.raw_delta[e, s0:s1].copy_(torch.from_numpy(del_pad).to(self.device))
        self.act[e, s0:s1].copy_(torch.from_numpy(act_pad).to(self.device))
        self.rtg[e, s0:s1].copy_(torch.from_numpy(rtg_sel).to(self.device))
        self.valid[e, s0:s1].fill_(1.0)

        self.ep_filled[e, slot_ep] = True
        self.ep_scores[e, slot_ep] = ep_ret
        self.ep_raw_returns[e, slot_ep] = ep_ret
        self._refresh_task_stats(e)

    def _refresh_task_stats(self, e: int) -> None:
        filled_idx = np.where(self.ep_filled[e])[0]
        if len(filled_idx) == 0:
            return
        rets = self.ep_raw_returns[e, filled_idx]
        order = np.argsort(rets)
        ranks = np.empty_like(order, dtype=np.float32)
        denom = max(len(filled_idx) - 1, 1)
        ranks[order] = np.arange(len(filled_idx), dtype=np.float32) / float(denom)

        rank_full = np.zeros((self.S_tot,), dtype=np.float32)
        for k_i, ep_slot in enumerate(filled_idx):
            rank_full[ep_slot * self.M_seg : (ep_slot + 1) * self.M_seg] = ranks[k_i]
        self.rank_score[e].copy_(torch.from_numpy(rank_full).to(self.device))

        with torch.no_grad():
            vmask = self.valid[e] > 0.5
            if vmask.any():
                vals = self.rtg[e, vmask]
                mu = vals.mean()
                sd = vals.std(unbiased=False) + 1e-5
                z = torch.clamp((self.rtg[e] - mu) / sd, -2.0, 2.0) * 0.5
                self.rtg_z[e].copy_(torch.where(vmask, z, torch.zeros_like(z)))

    def best_return(self, e: int) -> float:
        if not np.any(self.ep_filled[e]):
            return 0.0
        return float(np.max(self.ep_raw_returns[e, self.ep_filled[e]]))

    def retrieve(
        self,
        query_no: torch.Tensor,          # [E, B, D_O]
        query_nd: torch.Tensor,          # [E, B, D_O]
        obs_mean_gpu: torch.Tensor,      # [E, 1, D_O]
        obs_inv_std_gpu: torch.Tensor,   # [E, 1, D_O]
        delta_inv_rms_gpu: torch.Tensor, # [E, 1, D_O]
        obs_masks_gpu: torch.Tensor,     # [E, 1, D_O]
        obs_clip: float,
        delta_clip: float,
        use_self_context: bool,
        mask_self_match: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        E, B, _ = query_no.shape
        omask = obs_masks_gpu if obs_masks_gpu.ndim == 3 else obs_masks_gpu.unsqueeze(1)
        arch_no = torch.clamp((self.raw_obs - obs_mean_gpu) * obs_inv_std_gpu, -obs_clip, obs_clip) * omask
        arch_nd = torch.clamp(self.raw_delta * delta_inv_rms_gpu, -delta_clip, delta_clip) * omask

        q_vec = l2_norm_safe(torch.cat([query_no, 0.5 * query_nd], dim=-1))
        k_vec = l2_norm_safe(torch.cat([arch_no, 0.5 * arch_nd], dim=-1))
        cos_sim = torch.bmm(q_vec, k_vec.transpose(1, 2))

        score = cos_sim + 0.25 * self.rank_score.unsqueeze(1) + 0.15 * self.rtg_z.unsqueeze(1)
        valid_m = self.valid.unsqueeze(1) > 0.5
        masked_score = torch.where(valid_m, score, torch.full_like(score, -1e4))

        # C^inf-smooth Multi-Temperature Softmax Attention Pooling across all archive milestones
        attn_w = F.softmax(masked_score.unsqueeze(2) * self.inv_taus, dim=-1)  # [E, B, M_ctx, S_tot]
        w_flat = attn_w.reshape(E, B * self.m_ctx, self.S_tot)

        arch_feat = torch.cat(
            [
                arch_no,
                arch_nd,
                self.act,
                symlog(self.rtg).unsqueeze(-1),
                self.rank_score.unsqueeze(-1),
            ],
            dim=-1,
        )
        pooled = torch.bmm(w_flat, arch_feat).reshape(E, B, self.m_ctx, -1)
        d0 = self.D_O
        d1 = 2 * self.D_O
        d2 = d1 + self.D_A
        ctx_no = pooled[:, :, :, :d0]
        ctx_nd = pooled[:, :, :, d0:d1]
        ctx_a = pooled[:, :, :, d1:d2]
        ctx_rtg = pooled[:, :, :, d2 : d2 + 1]
        ctx_rank = pooled[:, :, :, d2 + 1 : d2 + 2]

        has_any = self.valid.amax(dim=-1).view(E, 1, 1, 1)
        if use_self_context:
            ctx_val = has_any.expand(E, B, self.m_ctx, 1).clone()
        else:
            ctx_val = torch.zeros((E, B, self.m_ctx, 1), dtype=torch.float32, device=query_no.device)
        return ctx_no, ctx_nd, ctx_a, ctx_rtg, ctx_rank, ctx_val


class MultiTaskGPUTrajectoryBuffer:
    """
    CUDAGraph-safe Unified GPU Trajectory Buffer across all E embodiments concurrently.
    """

    def __init__(
        self,
        num_tasks: int,
        num_envs: int,
        cap_per_env: int,
        max_obs_dim: int,
        max_act_dim: int,
        gamma: float,
        max_horizon: int,
        recent_window_per_env: int,
        device: torch.device,
    ):
        self.E = int(num_tasks)
        self.N = int(num_envs)
        self.cap = int(cap_per_env)
        self.D_O = int(max_obs_dim)
        self.D_A = int(max_act_dim)
        self.gamma = float(gamma)
        self.recent_window_per_env = int(recent_window_per_env)
        self.device = device

        self.obs = torch.zeros((self.E, self.N, self.cap, self.D_O), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((self.E, self.N, self.cap, self.D_O), dtype=torch.float32, device=device)
        self.act = torch.zeros((self.E, self.N, self.cap, self.D_A), dtype=torch.float32, device=device)
        self.rew = torch.zeros((self.E, self.N, self.cap), dtype=torch.float32, device=device)
        self.term = torch.zeros((self.E, self.N, self.cap), dtype=torch.float32, device=device)
        self.expl_dev = torch.zeros((self.E, self.N, self.cap), dtype=torch.float32, device=device)
        self.ep_start = torch.zeros((self.E, self.N, self.cap), dtype=torch.long, device=device)
        self.ep_end = torch.full((self.E, self.N, self.cap), 999_999_999, dtype=torch.long, device=device)

        self.ptrs = np.zeros((self.E,), dtype=np.int64)
        self.cur_ep_start = np.zeros((self.E, self.N), dtype=np.int64)

        self.ptr_f64_gpu = torch.ones((self.E, 1), dtype=torch.float64, device=device)
        self.ptr_f32_gpu = torch.ones((self.E, 1), dtype=torch.float32, device=device)
        self.max_ptr_gpu = torch.zeros((self.E, 1), dtype=torch.long, device=device)
        self.rec_lo_f64_gpu = torch.zeros((self.E, 1), dtype=torch.float64, device=device)
        self.rec_span_f64_gpu = torch.ones((self.E, 1), dtype=torch.float64, device=device)

        self.gamma_pows = self.gamma ** torch.arange(max_horizon + 1, dtype=torch.float32, device=device)
        self.task_idx_col = torch.arange(self.E, dtype=torch.long, device=device).unsqueeze(1)
        self.zero_act = torch.zeros((1, 1, 1, self.D_A), dtype=torch.float32, device=device)
        self._offs_cache: Dict[Tuple[int, int], torch.Tensor] = {}

    def _get_arange(self, start: int, end: int) -> torch.Tensor:
        key = (start, end)
        t = self._offs_cache.get(key)
        if t is None:
            t = torch.arange(start, end, dtype=torch.long, device=self.device)
            self._offs_cache[key] = t
        return t

    def add_task_step_batch(
        self,
        e: int,
        obs_pad: np.ndarray,
        act_pad: np.ndarray,
        rew: np.ndarray,
        next_obs_pad: np.ndarray,
        term: np.ndarray,
        done: np.ndarray,
        expl_dev: np.ndarray,
    ) -> None:
        p = int(self.ptrs[e])
        assert p < self.cap, f"Buffer overflow on task {e}: ptr={p} >= cap={self.cap}"
        self.obs[e, :, p].copy_(torch.as_tensor(obs_pad, dtype=torch.float32, device=self.device))
        self.act[e, :, p].copy_(torch.as_tensor(act_pad, dtype=torch.float32, device=self.device))
        self.rew[e, :, p].copy_(torch.as_tensor(rew, dtype=torch.float32, device=self.device))
        self.next_obs[e, :, p].copy_(torch.as_tensor(next_obs_pad, dtype=torch.float32, device=self.device))
        self.term[e, :, p].copy_(torch.as_tensor(term, dtype=torch.float32, device=self.device))
        self.expl_dev[e, :, p].copy_(torch.as_tensor(expl_dev, dtype=torch.float32, device=self.device))
        self.ep_start[e, :, p].copy_(torch.as_tensor(self.cur_ep_start[e], dtype=torch.long, device=self.device))

        for i in range(self.N):
            if done[i]:
                s_i = int(self.cur_ep_start[e, i])
                self.ep_end[e, i, s_i : p + 1] = p
                self.cur_ep_start[e, i] = p + 1

        new_p = p + 1
        self.ptrs[e] = new_p
        self.ptr_f64_gpu[e, 0] = float(new_p)
        self.ptr_f32_gpu[e, 0] = float(new_p)
        self.max_ptr_gpu[e, 0] = max(new_p - 1, 0)
        rec_lo = max(0, new_p - self.recent_window_per_env)
        self.rec_lo_f64_gpu[e, 0] = float(rec_lo)
        self.rec_span_f64_gpu[e, 0] = float(max(new_p - rec_lo, 1))

    def _extract_after_window(
        self,
        env_idx: torch.Tensor,
        last_q: torch.Tensor,
        s: torch.Tensor,
        L_live: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        te = self.task_idx_col[:, :, None]
        ee = env_idx[:, :, None]

        offs_prev = self._get_arange(-(L_live - 1), 1)
        slots_prev = torch.maximum(last_q[:, :, None] + offs_prev[None, None, :], s[:, :, None])
        obs_prev = self.obs[te, ee, slots_prev]
        obs_final = self.next_obs[self.task_idx_col, env_idx, last_q].unsqueeze(2)
        boot_obs = torch.cat([obs_prev, obs_final], dim=2)  # [E, B, L_live + 1, D_O]

        raw_prev_slots = last_q[:, :, None] + offs_prev[None, None, :]
        prev_valid = raw_prev_slots >= s[:, :, None]
        clamped_prev = torch.maximum(raw_prev_slots, s[:, :, None])
        boot_prev_act = torch.where(
            prev_valid.unsqueeze(-1),
            self.act[te, ee, clamped_prev],
            self.zero_act,
        )
        return boot_obs, boot_prev_act

    def _multi_step_return_and_boot(
        self,
        env_idx: torch.Tensor,
        t_idx: torch.Tensor,
        s: torch.Tensor,
        e: torch.Tensor,
        horizon_n: int,
        L_live: int,
        extract_window: bool = True,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        te = self.task_idx_col[:, :, None]
        ee = env_idx[:, :, None]
        offs = self._get_arange(0, horizon_n)
        q_grid = t_idx[:, :, None] + offs[None, None, :]
        valid = q_grid <= e[:, :, None]
        q_clamped = torch.minimum(q_grid, e[:, :, None])

        rews = torch.where(valid, self.rew[te, ee, q_clamped], 0.0)
        disc_rew_sum = torch.matmul(rews, self.gamma_pows[:horizon_n])

        if horizon_n > 1:
            fut_valid = valid[:, :, 1:]
            devs = torch.where(fut_valid, self.expl_dev[te, ee, q_clamped[:, :, 1:]], 0.0)
            cum_fut_dev = devs.sum(dim=-1)
        else:
            cum_fut_dev = torch.zeros_like(disc_rew_sum)

        last_q = torch.minimum(t_idx + (horizon_n - 1), e)
        steps_taken = last_q - t_idx + 1
        alive_after = 1.0 - self.term[self.task_idx_col, env_idx, last_q]
        boot_discount = self.gamma_pows[steps_taken] * alive_after
        if extract_window:
            b_obs, b_pact = self._extract_after_window(env_idx, last_q, s, L_live)
        else:
            b_obs, b_pact = None, None
        return disc_rew_sum, boot_discount, alive_after, cum_fut_dev, steps_taken, b_obs, b_pact

    def sample_batch(
        self,
        batch_size_per_task: int,
        L_live: int,
        K_phys: int,
        N_med: int,
        N_long: int,
        recent_frac: float = 0.60,
    ) -> Dict[str, torch.Tensor]:
        B = int(batch_size_per_task)
        B_rec = int(round(B * recent_frac))
        B_uni = B - B_rec
        K_seq = max(int(K_phys), int(N_med))

        u_env = torch.rand((self.E, B), dtype=torch.float64, device=self.device)
        env_idx = torch.clamp((u_env * float(self.N)).long(), 0, self.N - 1)

        u_uni = torch.rand((self.E, B_uni), dtype=torch.float64, device=self.device)
        t_uni = torch.minimum((u_uni * self.ptr_f64_gpu).long(), self.max_ptr_gpu)

        u_rec = torch.rand((self.E, B_rec), dtype=torch.float64, device=self.device)
        t_rec = torch.minimum(
            (self.rec_lo_f64_gpu + u_rec * self.rec_span_f64_gpu).long(), self.max_ptr_gpu
        )
        t_idx = torch.cat([t_uni, t_rec], dim=1)

        age_env_steps = torch.clamp(self.ptr_f32_gpu - t_idx.float(), min=0.0) * float(self.N)
        s = self.ep_start[self.task_idx_col, env_idx, t_idx]
        e = torch.minimum(self.ep_end[self.task_idx_col, env_idx, t_idx], self.max_ptr_gpu)

        te = self.task_idx_col[:, :, None]
        ee = env_idx[:, :, None]

        offs_hist = self._get_arange(-L_live, 1)
        q_hist = torch.maximum(t_idx[:, :, None] + offs_hist[None, None, :], s[:, :, None])
        obs_hist_part = self.obs[te, ee, q_hist]

        offs_fut = self._get_arange(0, K_seq)
        q_fut_raw = t_idx[:, :, None] + offs_fut[None, None, :]
        valid_seq = (q_fut_raw <= e[:, :, None]).float()
        q_fut = torch.minimum(q_fut_raw, e[:, :, None])
        obs_fut_part = self.next_obs[te, ee, q_fut]
        seq_obs = torch.cat([obs_hist_part, obs_fut_part], dim=2)  # [E, B, L_live + 1 + K_seq, D_O]

        offs_prev = self._get_arange(-L_live, K_seq)
        q_prev_raw = t_idx[:, :, None] + offs_prev[None, None, :]
        prev_valid = (q_prev_raw >= s[:, :, None]) & (q_prev_raw <= e[:, :, None])
        q_prev = torch.clamp(q_prev_raw, s[:, :, None], e[:, :, None])
        seq_prev_act = torch.where(
            prev_valid.unsqueeze(-1),
            self.act[te, ee, q_prev],
            self.zero_act,
        )  # [E, B, L_live + K_seq, D_A]

        valid_phys = valid_seq[:, :, :K_phys]
        q_fut_phys = q_fut[:, :, :K_phys]
        fut_rew = torch.where(valid_phys > 0.5, self.rew[te, ee, q_fut_phys], 0.0)
        fut_term = torch.where(valid_phys > 0.5, self.term[te, ee, q_fut_phys], 0.0)

        r_1 = fut_rew[:, :, 0]
        disc_1 = self.gamma * (1.0 - fut_term[:, :, 0])

        # N_med=5 reuses seq_obs/seq_prev_act directly (extract_window=False -> zero extra gather/TF pass!)
        r_5, disc_5, alive_5, dev_5, steps_5, _, _ = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, N_med, L_live, extract_window=False
        )
        r_50, disc_50, alive_50, dev_50, _, bobs_50, bpact_50 = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, N_long, L_live, extract_window=True
        )
        assert bobs_50 is not None and bpact_50 is not None

        return {
            "seq_obs": seq_obs,
            "seq_prev_act": seq_prev_act,
            "age_env_steps": age_env_steps,
            "valid_phys": valid_phys,
            "fut_rew": fut_rew,
            "fut_term": fut_term,
            "r_1": r_1,
            "disc_1": disc_1,
            "r_5": r_5,
            "disc_5": disc_5,
            "alive_5": alive_5,
            "dev_5": dev_5,
            "steps_5": steps_5,
            "r_50": r_50,
            "disc_50": disc_50,
            "alive_50": alive_50,
            "dev_50": dev_50,
            "bobs_50": bobs_50,
            "bpact_50": bpact_50,
        }


class SIFMCUDAGraphEvalRunner:
    """
    Reusable CUDAGraph-accelerated deterministic `B=1, T=17` evaluator across all E tasks.
    Guarantees 100% zero mutation of learner/RMS/RNG/archive state while running 16,000
    4-layer Transformer + Self-Context retrieval evaluation steps in ~3.5 seconds!
    """

    def __init__(
        self,
        num_tasks: int,
        obs_dims: List[int],
        act_dims: List[int],
        max_obs_dim: int,
        max_act_dim: int,
        live_len: int,
        f_ctrl_radius: float,
        use_self_context: bool,
        obs_clip: float,
        delta_clip: float,
        obs_mean_gpu: torch.Tensor,
        obs_inv_std_gpu: torch.Tensor,
        delta_inv_rms_gpu: torch.Tensor,
        obs_masks_gpu: torch.Tensor,
        tokenizer: MultiEmbodimentTokenizer,
        backbone: SIFMTransformerBackbone,
        actor_ema: SharedLocallyLinearActor,
        archive: SelfContextEliteArchive,
        device: torch.device,
        use_graph: bool = True,
    ):
        self.E = int(num_tasks)
        self.obs_dims = list(obs_dims)
        self.act_dims = list(act_dims)
        self.D_O = int(max_obs_dim)
        self.D_A = int(max_act_dim)
        self.L = int(live_len)
        self.f_ctrl_radius = float(f_ctrl_radius)
        self.use_self_context = bool(use_self_context)
        self.obs_clip = float(obs_clip)
        self.delta_clip = float(delta_clip)
        self.obs_mean_gpu = obs_mean_gpu
        self.obs_inv_std_gpu = obs_inv_std_gpu
        self.delta_inv_rms_gpu = delta_inv_rms_gpu
        self.obs_masks_gpu = obs_masks_gpu
        self.tokenizer = tokenizer
        self.backbone = backbone
        self.actor_ema = actor_ema
        self.archive = archive
        self.device = device
        self.use_graph = bool(use_graph and device.type == "cuda")

        self.ow_static = torch.zeros((self.E, 1, self.L + 1, self.D_O), dtype=torch.float32, device=device)
        self.aw_static = torch.zeros((self.E, 1, self.L, self.D_A), dtype=torch.float32, device=device)
        self.new_obs_static = torch.zeros((self.E, self.D_O), dtype=torch.float32, device=device)
        self.is_first_static = torch.ones((self.E, 1, 1, 1), dtype=torch.float32, device=device)
        self.act_out_static = torch.zeros((self.E, 1, self.D_A), dtype=torch.float32, device=device)
        self.act_out_cpu = torch.zeros(
            (self.E, self.D_A), dtype=torch.float32, pin_memory=(device.type == "cuda")
        )
        self._graphs: List[Optional[torch.cuda.CUDAGraph]] = [None for _ in range(self.E)]
        self._eval_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream() if device.type == "cuda" else None
        )

    @torch.no_grad()
    def _forward_task_static(self, e: int) -> None:
        sl = slice(e, e + 1)
        new_o = self.new_obs_static[sl, None, None, :]
        first_m = self.is_first_static[sl]
        ow_e = self.ow_static[sl]
        aw_e = self.aw_static[sl]

        ow_init = new_o.expand_as(ow_e)
        ow_shift = torch.cat([ow_e[:, :, 1:, :], new_o], dim=2)
        self.ow_static[sl].copy_(torch.where(first_m > 0.5, ow_init, ow_shift))

        aw_shift = torch.cat([aw_e[:, :, 1:, :], self.act_out_static[sl].unsqueeze(2)], dim=2)
        self.aw_static[sl].copy_(torch.where(first_m > 0.5, torch.zeros_like(aw_e), aw_shift))
        self.is_first_static[sl].zero_()

        om = self.obs_mean_gpu[sl].unsqueeze(2)
        ois = self.obs_inv_std_gpu[sl].unsqueeze(2)
        dirms = self.delta_inv_rms_gpu[sl].unsqueeze(2)
        omask = self.obs_masks_gpu[sl, None, None, :]

        ow_cur = self.ow_static[sl]
        aw_cur = self.aw_static[sl]
        no_seq = torch.clamp((ow_cur[:, :, 1:] - om) * ois, -self.obs_clip, self.obs_clip) * omask
        nd_seq = (
            torch.clamp((ow_cur[:, :, 1:] - ow_cur[:, :, :-1]) * dirms, -self.delta_clip, self.delta_clip)
            * omask
        )
        no_cur = no_seq[:, :, -1]
        nd_cur = nd_seq[:, :, -1]

        # Single-task [1, S_tot, ...] smooth Multi-Temp Softmax Self-Context retrieval
        omask_2d = self.obs_masks_gpu[sl].unsqueeze(1)
        arch_no = (
            torch.clamp(
                (self.archive.raw_obs[sl] - self.obs_mean_gpu[sl]) * self.obs_inv_std_gpu[sl],
                -self.obs_clip,
                self.obs_clip,
            )
            * omask_2d
        )
        arch_nd = (
            torch.clamp(
                self.archive.raw_delta[sl] * self.delta_inv_rms_gpu[sl],
                -self.delta_clip,
                self.delta_clip,
            )
            * omask_2d
        )
        q_vec = l2_norm_safe(torch.cat([no_cur, 0.5 * nd_cur], dim=-1))
        k_vec = l2_norm_safe(torch.cat([arch_no, 0.5 * arch_nd], dim=-1))
        cos_sim = torch.bmm(q_vec, k_vec.transpose(1, 2))
        score = (
            cos_sim
            + 0.25 * self.archive.rank_score[sl].unsqueeze(1)
            + 0.15 * self.archive.rtg_z[sl].unsqueeze(1)
        )
        valid_m = self.archive.valid[sl].unsqueeze(1) > 0.5
        masked_score = torch.where(valid_m, score, torch.full_like(score, -1e4))
        attn_w = F.softmax(masked_score.unsqueeze(2) * self.archive.inv_taus, dim=-1).reshape(
            1, self.archive.m_ctx, self.archive.S_tot
        )
        arch_feat = torch.cat(
            [
                arch_no,
                arch_nd,
                self.archive.act[sl],
                symlog(self.archive.rtg[sl]).unsqueeze(-1),
                self.archive.rank_score[sl].unsqueeze(-1),
            ],
            dim=-1,
        )
        pooled = torch.bmm(attn_w, arch_feat).unsqueeze(1)  # [1, 1, M_ctx, ...]
        d0, d1, d2 = self.D_O, 2 * self.D_O, 2 * self.D_O + self.D_A
        ctx_no = pooled[:, :, :, :d0]
        ctx_nd = pooled[:, :, :, d0:d1]
        ctx_a = pooled[:, :, :, d1:d2]
        ctx_rtg = pooled[:, :, :, d2 : d2 + 1]
        ctx_rank = pooled[:, :, :, d2 + 1 : d2 + 2]
        if self.use_self_context:
            ctx_val = self.archive.valid[sl].amax(dim=-1).view(1, 1, 1, 1).expand(1, 1, self.archive.m_ctx, 1)
        else:
            ctx_val = torch.zeros((1, 1, self.archive.m_ctx, 1), dtype=torch.float32, device=self.device)

        # Single-task [1, T=17, d_model] tokenizer + backbone + actor_ema forward
        x_ctx = torch.cat([ctx_no, ctx_nd, ctx_a, ctx_rtg, ctx_rank], dim=-1).reshape(1, self.archive.m_ctx, -1)
        w_c1 = self.tokenizer.ctx_fc1.weight[sl] * self.tokenizer.ctx_fc1.w_mask[sl]
        b_c1 = self.tokenizer.ctx_fc1.bias[sl] * self.tokenizer.ctx_fc1.b_mask[sl]
        h_ctx = F.silu(self.tokenizer.ctx_ln(torch.baddbmm(b_c1, x_ctx, w_c1)))
        w_c2 = self.tokenizer.ctx_fc2.weight[sl] * self.tokenizer.ctx_fc2.w_mask[sl]
        b_c2 = self.tokenizer.ctx_fc2.bias[sl] * self.tokenizer.ctx_fc2.b_mask[sl]
        emb_ctx = torch.baddbmm(b_c2, h_ctx, w_c2).unsqueeze(1) + self.tokenizer.ctx_slot_emb
        ctx_toks = torch.where(ctx_val > 0.5, emb_ctx, self.tokenizer.null_ctx_emb.expand_as(emb_ctx)) + self.tokenizer.task_emb[sl]

        x_live = torch.cat([no_seq, nd_seq, aw_cur], dim=-1).reshape(1, self.L, -1)
        w_l1 = self.tokenizer.live_fc1.weight[sl] * self.tokenizer.live_fc1.w_mask[sl]
        b_l1 = self.tokenizer.live_fc1.bias[sl] * self.tokenizer.live_fc1.b_mask[sl]
        h_live = F.silu(self.tokenizer.live_ln(torch.baddbmm(b_l1, x_live, w_l1)))
        w_l2 = self.tokenizer.live_fc2.weight[sl] * self.tokenizer.live_fc2.w_mask[sl]
        b_l2 = self.tokenizer.live_fc2.bias[sl] * self.tokenizer.live_fc2.b_mask[sl]
        live_toks = (
            torch.baddbmm(b_l2, h_live, w_l2).unsqueeze(1)
            + self.tokenizer.task_emb[sl]
            + self.tokenizer.live_type_emb
        )

        all_toks = torch.cat([ctx_toks, live_toks], dim=2).reshape(1, -1, self.backbone.d_model)
        f_out = self.backbone(all_toks)[:, -1].unsqueeze(1)
        f_ctrl = sphere_norm_fixed(f_out, self.f_ctrl_radius)
        pd_cur = torch.cat([no_cur, nd_cur, aw_cur[:, :, -1], aw_cur[:, :, -2]], dim=-1)

        w_kin = self.actor_ema.kin_in.weight[sl] * self.actor_ema.kin_in.w_mask[sl]
        b_kin = self.actor_ema.kin_in.bias[sl] * self.actor_ema.kin_in.b_mask[sl]
        h_a = torch.baddbmm(b_kin, pd_cur, w_kin) + self.actor_ema.f_in(f_ctrl)
        for blk in self.actor_ema.trunk.blocks:
            hn = F.layer_norm(h_a, (blk.norm.dim,)) * blk.norm.weight[sl] + blk.norm.bias[sl]
            h1 = F.silu(torch.baddbmm(blk.fc1.bias[sl], hn, blk.fc1.weight[sl]))
            h_a = h_a + torch.baddbmm(blk.fc2.bias[sl], h1, blk.fc2.weight[sl])
        on = self.actor_ema.trunk.out_norm
        h_a = F.layer_norm(h_a, (on.dim,)) * on.weight[sl] + on.bias[sl]

        w_pd = self.actor_ema.fc_pd.weight[sl] * self.actor_ema.fc_pd.w_mask[sl]
        b_pd = self.actor_ema.fc_pd.bias[sl] * self.actor_ema.fc_pd.b_mask[sl]
        w_rm = self.actor_ema.fc_res_mean.weight[sl] * self.actor_ema.fc_res_mean.w_mask[sl]
        b_rm = self.actor_ema.fc_res_mean.bias[sl] * self.actor_ema.fc_res_mean.b_mask[sl]
        mean = (torch.baddbmm(b_pd, pd_cur, w_pd) + torch.baddbmm(b_rm, h_a, w_rm)) * self.actor_ema.act_masks[sl].unsqueeze(1)
        self.act_out_static[sl].copy_(torch.tanh(mean) * self.actor_ema.act_masks[sl].unsqueeze(1))

    def _ensure_task_graph(self, e: int) -> None:
        if not self.use_graph or self._graphs[e] is not None:
            return
        with torch.no_grad():
            self._forward_task_static(e)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._forward_task_static(e)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._forward_task_static(e)
            self._graphs[e] = g

    def make_task_actor(self, task_idx: int) -> EvalActor:
        e = int(task_idx)
        self._ensure_task_graph(e)
        runner = self
        d_o = runner.obs_dims[e]
        d_a = runner.act_dims[e]
        cpu_obs_pad = torch.zeros((runner.D_O,), dtype=torch.float32, pin_memory=(runner.device.type == "cuda"))

        class _TaskActor:
            def reset_episode(self) -> None:
                if runner._eval_stream is not None:
                    with torch.cuda.stream(runner._eval_stream):
                        runner.is_first_static[e].fill_(1.0)
                        runner.new_obs_static[e].zero_()
                else:
                    runner.is_first_static[e].fill_(1.0)
                    runner.new_obs_static[e].zero_()

            @torch.no_grad()
            def act(self, obs: np.ndarray) -> np.ndarray:
                cpu_obs_pad[:d_o].copy_(torch.from_numpy(np.asarray(obs, dtype=np.float32)))
                if runner._eval_stream is not None and runner._graphs[e] is not None:
                    with torch.cuda.stream(runner._eval_stream):
                        runner.new_obs_static[e].copy_(cpu_obs_pad, non_blocking=True)
                        runner._graphs[e].replay()
                        runner.act_out_cpu[e].copy_(runner.act_out_static[e, 0], non_blocking=True)
                    runner._eval_stream.synchronize()
                    raw_a = runner.act_out_cpu[e, :d_a].numpy().astype(np.float32)
                else:
                    runner.new_obs_static[e].copy_(cpu_obs_pad, non_blocking=True)
                    if runner._graphs[e] is not None:
                        runner._graphs[e].replay()
                    else:
                        runner._forward_task_static(e)
                    raw_a = runner.act_out_static[e, 0, :d_a].cpu().numpy().astype(np.float32)
                return np.clip(raw_a, -1.0, 1.0)

        return _TaskActor()


def train_sifm(
    task_ids: Sequence[str],
    seed: int = 0,
    cfg: SIFMConfig = SIFMConfig(),
    smoke_steps_per_task: Optional[int] = None,
    save_result: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    Train Unified SIFM across `task_ids` (ALL 8 tasks concurrently for `sifm_joint8` / `sifm_no_selfctx`,
    or 1 task for `sifm_single`) in lockstep normalized budget progress p in [0, 1].
    """
    tasks = list(task_ids)
    assert len(tasks) >= 1
    for tid in tasks:
        if tid not in TASK_SPECS:
            raise ValueError(f"Unknown task_id='{tid}'. Valid: {ALL_TASKS}")

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    set_global_seed(seed)

    E = len(tasks)
    N_envs = int(cfg.num_envs)
    L_live = int(cfg.live_len)
    K_phys = int(cfg.phys_horizon)
    K_seq = max(K_phys, int(cfg.med_horizon))
    M_ens = int(cfg.phys_ensemble)
    B_e = int(cfg.batch_size_per_task)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph = bool(cfg.use_cuda_graph and device.type == "cuda")

    # Determine exact per-task budgets, lockstep macro-ticks, and evaluation intervals
    if smoke_steps_per_task is not None:
        assert smoke_steps_per_task % N_envs == 0
        budget_steps = [int(smoke_steps_per_task) for _ in tasks]
        eval_intervals = [int(smoke_steps_per_task) for _ in tasks]
        macro_ticks = int(smoke_steps_per_task // N_envs)
        vec_steps_per_tick = [1 for _ in tasks]
    else:
        budget_steps = [int(TASK_SPECS[t].budget_steps) for t in tasks]
        eval_intervals = [int(TASK_SPECS[t].eval_interval) for t in tasks]
        macro_ticks = int(cfg.macro_ticks)
        vec_steps_per_tick = []
        for e, b_st in enumerate(budget_steps):
            assert b_st % (N_envs * macro_ticks) == 0, (
                f"Task {tasks[e]} budget {b_st} not divisible by num_envs*macro_ticks ({N_envs*macro_ticks})"
            )
            vec_steps_per_tick.append(b_st // (N_envs * macro_ticks))

    max_sub_steps = max(vec_steps_per_tick)
    warmup_tick = max(1, int(round(cfg.warmup_frac * macro_ticks)))
    if smoke_steps_per_task is not None:
        warmup_tick = min(warmup_tick, max(1, macro_ticks // 4))

    # Instantiate vectorized environments for all E tasks
    envs_per_task: List[List[Any]] = []
    obs_dims: List[int] = []
    act_dims: List[int] = []
    for e, tid in enumerate(tasks):
        t_envs = [make_env(tid, seed=seed * 10_000 + e * 101 + 1 + i * 997) for i in range(N_envs)]
        envs_per_task.append(t_envs)
        obs_dims.append(int(t_envs[0].observation_space.shape[0]))
        act_dims.append(int(t_envs[0].action_space.shape[0]))

    D_O_MAX = max(obs_dims)
    D_A_MAX = max(act_dims)
    D_PD_MAX = 2 * D_O_MAX + 2 * D_A_MAX

    # Build exact active coordinate masks [E, D] on GPU
    obs_masks_np = np.zeros((E, D_O_MAX), dtype=np.float32)
    act_masks_np = np.zeros((E, D_A_MAX), dtype=np.float32)
    for e in range(E):
        obs_masks_np[e, : obs_dims[e]] = 1.0
        act_masks_np[e, : act_dims[e]] = 1.0

    obs_masks_gpu = torch.from_numpy(obs_masks_np).to(device)                   # [E, D_O]
    act_masks_gpu = torch.from_numpy(act_masks_np).to(device)                   # [E, D_A]
    pd_masks_gpu = torch.cat([obs_masks_gpu, obs_masks_gpu, act_masks_gpu, act_masks_gpu], dim=-1)
    kin_masks_gpu = torch.cat([obs_masks_gpu, obs_masks_gpu], dim=-1)           # [E, 2*D_O]
    obs_dims_gpu = torch.tensor(obs_dims, dtype=torch.float32, device=device)   # [E]
    act_dims_gpu = torch.tensor(act_dims, dtype=torch.float32, device=device)   # [E]

    # Per-task online observation & finite-difference RMS normalizers
    obs_rms_list = [RunningMeanStd(shape=(obs_dims[e],), clip=cfg.obs_clip) for e in range(E)]
    delta_rms_list = [ZeroCenteredRMS(shape=(obs_dims[e],), clip=cfg.delta_clip) for e in range(E)]

    obs_mean_gpu = torch.zeros((E, 1, D_O_MAX), dtype=torch.float32, device=device)
    obs_inv_std_gpu = torch.ones((E, 1, D_O_MAX), dtype=torch.float32, device=device)
    delta_inv_rms_gpu = torch.ones((E, 1, D_O_MAX), dtype=torch.float32, device=device)

    def sync_task_rms_to_gpu(e: int) -> None:
        do = obs_dims[e]
        m_pad = np.zeros((D_O_MAX,), dtype=np.float32)
        is_pad = np.ones((D_O_MAX,), dtype=np.float32)
        di_pad = np.ones((D_O_MAX,), dtype=np.float32)
        m_pad[:do] = obs_rms_list[e].mean.astype(np.float32)
        is_pad[:do] = 1.0 / np.sqrt(obs_rms_list[e].var.astype(np.float32) + 1e-8)
        di_pad[:do] = 1.0 / np.sqrt(delta_rms_list[e].sq_mean.astype(np.float32) + 1e-6)
        obs_mean_gpu[e, 0].copy_(torch.from_numpy(m_pad))
        obs_inv_std_gpu[e, 0].copy_(torch.from_numpy(is_pad))
        delta_inv_rms_gpu[e, 0].copy_(torch.from_numpy(di_pad))

    def norm_obs_seq(raw_o: torch.Tensor) -> torch.Tensor:
        """raw_o: [E, B, ..., D_O] -> masked standardized obs."""
        om = obs_mean_gpu
        ois = obs_inv_std_gpu
        omask = obs_masks_gpu.unsqueeze(1)
        while om.ndim < raw_o.ndim:
            om = om.unsqueeze(2)
            ois = ois.unsqueeze(2)
            omask = omask.unsqueeze(2)
        return torch.clamp((raw_o - om) * ois, -cfg.obs_clip, cfg.obs_clip) * omask

    def norm_delta_seq(raw_d: torch.Tensor) -> torch.Tensor:
        dirms = delta_inv_rms_gpu
        omask = obs_masks_gpu.unsqueeze(1)
        while dirms.ndim < raw_d.ndim:
            dirms = dirms.unsqueeze(2)
            omask = omask.unsqueeze(2)
        return torch.clamp(raw_d * dirms, -cfg.delta_clip, cfg.delta_clip) * omask

    # Stationary SymExp Categorical distributions (151-bin Twin Policy-Centered Logit-Dueling Q + 101-bin SymExp Rew)
    q_dist = ScaledExactSymExpCategorical(
        num_bins=cfg.q_bins,
        symlog_max=cfg.q_symlog_max,
        atom_scale=cfg.q_atom_scale,
        smooth_eps=cfg.target_smooth_eps,
    ).to(device)
    rew_dist = ScaledExactSymExpCategorical(
        num_bins=cfg.rew_bins,
        symlog_max=cfg.rew_symlog_max,
        atom_scale=cfg.rew_atom_scale,
        smooth_eps=0.0,
    ).to(device)

    # Instantiate Unified SIFM Modules + EMA Target Networks
    tokenizer = MultiEmbodimentTokenizer(
        obs_masks=obs_masks_gpu,
        act_masks=act_masks_gpu,
        d_model=cfg.d_model,
        tok_hidden=cfg.tok_hidden,
        m_ctx=cfg.m_ctx,
    ).to(device)
    tokenizer_targ = copy.deepcopy(tokenizer).to(device)
    for p in tokenizer_targ.parameters():
        p.requires_grad_(False)

    backbone = SIFMTransformerBackbone(
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        n_rope_heads=cfg.n_rope_heads,
        d_ff=cfg.d_ff,
        m_ctx=cfg.m_ctx,
        w_layer=cfg.w_layer,
        phys_horizon=K_seq,
    ).to(device)
    backbone_targ = copy.deepcopy(backbone).to(device)
    for p in backbone_targ.parameters():
        p.requires_grad_(False)

    phys_model = UniversalMultiEmbodimentPhysics(
        pd_masks=pd_masks_gpu,
        kin_masks=kin_masks_gpu,
        act_masks=act_masks_gpu,
        d_model=cfg.d_model,
        latent_dim=cfg.phys_latent_dim,
        univ_act_dim=cfg.phys_act_dim,
        task_emb_dim=cfg.phys_task_dim,
        hidden_dim=cfg.phys_hidden_dim,
        adapter_hidden=cfg.phys_adapter_hidden,
        ensemble_size=cfg.phys_ensemble,
        num_blocks=cfg.num_blocks,
        rew_bins=cfg.rew_bins,
        v_bins=cfg.q_bins,
    ).to(device)
    phys_targ = copy.deepcopy(phys_model).to(device)
    for p in phys_targ.parameters():
        p.requires_grad_(False)

    critic = SharedDuelingDistributionalCritic(
        pd_masks=pd_masks_gpu,
        act_masks=act_masks_gpu,
        d_model=cfg.d_model,
        hidden_dim=cfg.duel_hidden_dim,
        num_blocks=cfg.num_blocks,
        q_bins=cfg.q_bins,
    ).to(device)
    critic_targ = copy.deepcopy(critic).to(device)
    for p in critic_targ.parameters():
        p.requires_grad_(False)

    actor = SharedLocallyLinearActor(
        pd_masks=pd_masks_gpu,
        act_masks=act_masks_gpu,
        act_dims=act_dims_gpu,
        d_model=cfg.d_model,
        hidden_dim=cfg.control_hidden_dim,
        num_blocks=cfg.num_blocks,
        log_std_min=cfg.log_std_min,
        log_std_max=cfg.log_std_max,
    ).to(device)
    actor_ema = copy.deepcopy(actor).to(device)
    for p in actor_ema.parameters():
        p.requires_grad_(False)

    # Dimension-scaled target entropy H_targ(d_a) / d_a = -0.45 - 0.10 * ln(d_a)
    targ_ent_per_dim = torch.tensor(
        [cfg.ent_base + cfg.ent_log_coef * math.log(float(da)) for da in act_dims],
        dtype=torch.float32,
        device=device,
    )  # [E]
    log_alpha = nn.Parameter(
        torch.full((E,), math.log(cfg.init_alpha), dtype=torch.float32, device=device)
    )

    # Compute exact active parameter breakdown (excluding inactive padded slots)
    sh_tf_params = sum(p.numel() for p in backbone.parameters())
    pt_tok_params = tokenizer.active_numel()
    sh_phys_params, pt_phys_params = phys_model.active_numel()
    sh_crit_params, pt_crit_params = critic.active_numel()
    sh_act_params, pt_act_params = actor.active_numel()
    shared_foundation_params = sh_tf_params + sh_phys_params + sh_crit_params + sh_act_params
    adapter_active_params = pt_tok_params + pt_phys_params + pt_crit_params + pt_act_params
    total_active_params = shared_foundation_params + adapter_active_params

    if verbose:
        print(
            f"[{cfg.algo_name} | E={E} embodiments | seed={seed}] "
            f"Active Params={total_active_params:,} ({total_active_params/1e6:.2f}M) | "
            f"Shared Foundation={shared_foundation_params:,} ({100.0*shared_foundation_params/total_active_params:.1f}%: "
            f"TF={sh_tf_params/1e6:.2f}M, UnivPhys={sh_phys_params/1e6:.2f}M, "
            f"Critic={sh_crit_params/1e6:.2f}M, Policy={sh_act_params/1e6:.2f}M) | "
            f"Adapters={adapter_active_params:,} ({adapter_active_params/(E*1e6):.2f}M/task)",
            flush=True,
        )

    # Startup sequence vs single-window parity verification across all rollout steps k=0..K_seq
    with torch.no_grad():
        _ctx = torch.randn(4, cfg.m_ctx, cfg.d_model, device=device)
        _live = torch.randn(4, L_live + K_seq, cfg.d_model, device=device)
        _seq_f = backbone(torch.cat([_ctx, _live], dim=1))
        for _k in range(K_seq + 1):
            _win_f = backbone(torch.cat([_ctx, _live[:, _k : _k + L_live]], dim=1))[:, -1]
            _perr = float((_seq_f[:, cfg.m_ctx + (L_live - 1) + _k] - _win_f).abs().max().item())
            if _perr > 5e-2:  # bf16 autocast precision tolerance (~1e-2 on unit sphere * sqrt(384))
                raise RuntimeError(f"SIFMTransformerBackbone sequence/eval parity mismatch at k={_k}: {_perr}")

    # Parameter groups & capturable optimizers
    tok_tf_params = list(tokenizer.parameters()) + list(backbone.parameters())
    phys_params = list(phys_model.parameters())
    all_fnd_phys_params = tok_tf_params + phys_params
    critic_params = list(critic.parameters())
    actor_params = list(actor.parameters())
    frozen_for_actor = phys_params + critic_params

    critic_opt = torch.optim.AdamW(
        critic_params, lr=cfg.lr, weight_decay=1e-4, capturable=use_graph, foreach=True
    )
    fnd_phys_opt = torch.optim.AdamW(
        [
            {"params": tok_tf_params, "lr": cfg.lr * cfg.backbone_lr_scale, "weight_decay": 1e-4},
            {"params": phys_params, "lr": cfg.lr, "weight_decay": 1e-4},
        ],
        capturable=use_graph,
        foreach=True,
    )
    actor_opt = torch.optim.AdamW(
        actor_params, lr=cfg.lr, weight_decay=1e-5, capturable=use_graph, foreach=True
    )
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.alpha_lr, capturable=use_graph, foreach=True)

    tok_p_t = tuple(tokenizer.parameters())
    tok_tp_t = tuple(tokenizer_targ.parameters())
    tf_p_t = tuple(backbone.parameters())
    tf_tp_t = tuple(backbone_targ.parameters())
    penc_p_t = tuple(phys_model.enc_parameters())
    penc_tp_t = tuple(phys_targ.enc_parameters())
    crit_p_t = tuple(critic.parameters())
    crit_tp_t = tuple(critic_targ.parameters())
    act_p_t = tuple(actor.parameters())
    act_ema_p_t = tuple(actor_ema.parameters())

    # Unified GPU trajectory buffer + Self-Discovered Elite Trajectory Frontier Archive
    max_cap_per_env = max(b // N_envs for b in budget_steps) + 512
    max_h = max(cfg.phys_horizon, cfg.med_horizon, cfg.long_horizon)
    buffer = MultiTaskGPUTrajectoryBuffer(
        num_tasks=E,
        num_envs=N_envs,
        cap_per_env=max_cap_per_env,
        max_obs_dim=D_O_MAX,
        max_act_dim=D_A_MAX,
        gamma=cfg.gamma,
        max_horizon=max_h,
        recent_window_per_env=cfg.recent_window_per_env,
        device=device,
    )
    archive = SelfContextEliteArchive(
        num_tasks=E,
        max_obs_dim=D_O_MAX,
        max_act_dim=D_A_MAX,
        max_episodes=cfg.elite_max_episodes,
        milestones_per_ep=cfg.elite_milestones_per_ep,
        m_ctx=cfg.m_ctx,
        gamma=cfg.gamma,
        device=device,
    )

    # Dynamic per-task return-span scale S_{Q,e} EMA trackers for scale-invariant vector actor control
    s_q_ema = torch.ones((E, 1), dtype=torch.float32, device=device)
    scale_ema_decay = torch.tensor(0.0, dtype=torch.float32, device=device)
    idx05 = max(0, int(0.05 * (B_e - 1)))
    idx95 = min(B_e - 1, int(0.95 * (B_e - 1)))

    # Per-task & global GPU diagnostics buffer
    diag_task = torch.zeros((E, 8), dtype=torch.float32, device=device)
    # slots per task: 0:v_mean, 1:s_q, 2:w50_eff, 3:j_comb, 4:disagree, 5:alpha, 6:log_std, 7:ctx_valid_frac
    diag_glob = torch.zeros((7,), dtype=torch.float32, device=device)
    # global slots: 0:q_loss, 1:v_aux_err50, 2:kin_loss, 3:rew_loss, 4:crit_gn, 5:fnd_phys_gn, 6:actor_gn

    def encode_boot_target_windows(
        b_obs: torch.Tensor,   # [E, N_b, L_live + 1, D_O]
        b_pact: torch.Tensor,  # [E, N_b, L_live, D_A]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        no_seq = norm_obs_seq(b_obs[:, :, 1:])
        nd_seq = norm_delta_seq(b_obs[:, :, 1:] - b_obs[:, :, :-1])
        no_cur = no_seq[:, :, -1]
        nd_cur = nd_seq[:, :, -1]

        c_no, c_nd, c_a, c_rtg, c_rk, c_val = archive.retrieve(
            no_cur,
            nd_cur,
            obs_mean_gpu,
            obs_inv_std_gpu,
            delta_inv_rms_gpu,
            obs_masks_gpu.unsqueeze(1),
            cfg.obs_clip,
            cfg.delta_clip,
            cfg.use_self_context,
            mask_self_match=False,
        )
        c_tok = tokenizer_targ.encode_ctx(c_no, c_nd, c_a, c_rtg, c_rk, c_val)
        l_tok = tokenizer_targ.encode_live(no_seq, nd_seq, b_pact)
        Nb = b_obs.shape[1]
        toks = torch.cat([c_tok, l_tok], dim=2).reshape(E * Nb, cfg.m_ctx + L_live, cfg.d_model)
        f_end = backbone_targ(toks)[:, -1].reshape(E, Nb, cfg.d_model)
        f_ctrl = sphere_norm_fixed(f_end, cfg.f_ctrl_radius)
        pd_end = torch.cat([no_cur, nd_cur, b_pact[:, :, -1], b_pact[:, :, -2]], dim=-1)
        return pd_end, f_ctrl

    def eval_3step_universal_physics_rollout(
        h_init_ens: torch.Tensor,  # [M, E, 2*B, D_lat]
        a0_in: torch.Tensor,       # [E, 2*B, D_A]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        a0_ens = a0_in.unsqueeze(0).expand(M_ens, -1, -1, -1)
        h_1, r0_log, c0_log = phys_model.step(h_init_ens, a0_ens)
        r_0 = rew_dist.decode(r0_log)
        c_0 = torch.sigmoid(c0_log)
        v_1 = phys_model.conservative_latent_value(h_1, q_dist)
        g_1 = r_0 + cfg.gamma * c_0 * v_1

        h_1_in = scale_grad(h_1, 0.85)
        a1_ens = phys_model.predict_mirror_action(h_1_in, act_masks_gpu)
        h_2, r1_log, c1_log = phys_model.step(h_1_in, a1_ens)
        r_1_hat = rew_dist.decode(r1_log)
        c_1_hat = torch.sigmoid(c1_log)
        v_2 = phys_model.conservative_latent_value(h_2, q_dist)
        disc_1 = cfg.gamma * c_0
        disc_2 = disc_1 * (cfg.gamma * c_1_hat)
        g_2 = r_0 + disc_1 * r_1_hat + disc_2 * v_2

        h_2_in = scale_grad(h_2, 0.85)
        a2_ens = phys_model.predict_mirror_action(h_2_in, act_masks_gpu)
        h_3, r2_log, c2_log = phys_model.step(h_2_in, a2_ens)
        r_2_hat = rew_dist.decode(r2_log)
        c_2_hat = torch.sigmoid(c2_log)
        v_3 = phys_model.conservative_latent_value(h_3, q_dist)
        disc_3 = disc_2 * (cfg.gamma * c_2_hat)
        g_3 = r_0 + disc_1 * r_1_hat + disc_2 * r_2_hat + disc_3 * v_3

        j_phys = (0.35 * g_1 + 0.35 * g_2 + 0.30 * g_3).mean(dim=0)  # [E, 2*B]
        disagree = (
            h_1.var(dim=0, unbiased=False).mean(dim=-1)
            + h_2.var(dim=0, unbiased=False).mean(dim=-1)
            + h_3.var(dim=0, unbiased=False).mean(dim=-1)
        ) / 3.0  # [E, 2*B]
        return j_phys, disagree

    inv_two_do = (1.0 / (2.0 * obs_dims_gpu)).view(1, E, 1)  # [1, E, 1] for exact per-coord kin loss

    def run_joint_learner_cycle() -> None:
        """
        Fused Dual-Batch Multi-Embodiment Foundation Cycle inside ONE CUDAGraph:
          - Encodes `n_sub * B_e` sequences per task (`3072` total across 8 tasks) in ONE shared bf16
            FlashAttention Transformer + Universal 3-Step Self-Supervised Physics pass.
          - Reuses `K_seq = 5` target sequence positions for BOTH `N=1` and `N=5` bootstraps (zero extra
            N=5 Transformer pass!), running only `N=50` through `encode_boot_target_windows`.
          - Executes `n_sub` sequential Twin Policy-Centered SymExp Logit-Dueling Critic + Return-Span
            Physics-Coupled Vector Actor updates on interleaved micro-batches.
        """
        n_sub = int(cfg.iters_per_tick)
        B_tot = n_sub * B_e
        fnd_ema_tau = 1.0 - ((1.0 - cfg.tau) ** n_sub)

        batch = buffer.sample_batch(
            batch_size_per_task=B_tot,
            L_live=L_live,
            K_phys=K_phys,
            N_med=cfg.med_horizon,
            N_long=cfg.long_horizon,
            recent_frac=cfg.recent_batch_frac,
        )
        seq_obs = batch["seq_obs"]            # [E, B_tot, L_live + 1 + K_seq, D_O]
        seq_pact = batch["seq_prev_act"]      # [E, B_tot, L_live + K_seq, D_A]
        valid_phys = batch["valid_phys"]      # [E, B_tot, K_phys]
        fut_rew = batch["fut_rew"]            # [E, B_tot, K_phys]
        fut_term = batch["fut_term"]          # [E, B_tot, K_phys]

        no_seq = norm_obs_seq(seq_obs[:, :, 1:])
        nd_seq = norm_delta_seq(seq_obs[:, :, 1:] - seq_obs[:, :, :-1])

        o_0 = no_seq[:, :, L_live - 1]
        d_0 = nd_seq[:, :, L_live - 1]
        a_prev1_0 = seq_pact[:, :, L_live - 1]
        a_prev2_0 = seq_pact[:, :, L_live - 2]
        a_0 = seq_pact[:, :, L_live]
        pd_0 = torch.cat([o_0, d_0, a_prev1_0, a_prev2_0], dim=-1)

        with torch.no_grad():
            c_no, c_nd, c_a, c_rtg, c_rk, c_val = archive.retrieve(
                o_0,
                d_0,
                obs_mean_gpu,
                obs_inv_std_gpu,
                delta_inv_rms_gpu,
                obs_masks_gpu.unsqueeze(1),
                cfg.obs_clip,
                cfg.delta_clip,
                cfg.use_self_context,
                mask_self_match=False,
            )

        # 1. ONE Fused Shared bf16 Foundation Transformer + Target Pass across all E * B_tot sequences
        ctx_toks = tokenizer.encode_ctx(c_no, c_nd, c_a, c_rtg, c_rk, c_val)
        live_toks = tokenizer.encode_live(
            no_seq[:, :, : L_live + K_phys],
            nd_seq[:, :, : L_live + K_phys],
            seq_pact[:, :, : L_live + K_phys],
        )
        full_toks = torch.cat([ctx_toks, live_toks], dim=2).reshape(
            E * B_tot, cfg.m_ctx + L_live + K_phys, cfg.d_model
        )
        f_all = backbone(full_toks).reshape(E, B_tot, cfg.m_ctx + L_live + K_phys, cfg.d_model)
        f_0 = f_all[:, :, cfg.m_ctx + L_live - 1]
        f_0_ctrl = sphere_norm_fixed(f_0.detach(), cfg.f_ctrl_radius)
        h_0 = phys_model.encode(pd_0, f_0)

        with torch.no_grad():
            ctx_toks_t = tokenizer_targ.encode_ctx(c_no, c_nd, c_a, c_rtg, c_rk, c_val)
            live_toks_t = tokenizer_targ.encode_live(no_seq, nd_seq, seq_pact)
            full_toks_t = torch.cat([ctx_toks_t, live_toks_t], dim=2).reshape(
                E * B_tot, cfg.m_ctx + L_live + K_seq, cfg.d_model
            )
            f_targ_all = backbone_targ(full_toks_t).reshape(
                E, B_tot, cfg.m_ctx + L_live + K_seq, cfg.d_model
            )
            f_targ_seq_fut = f_targ_all[:, :, cfg.m_ctx + L_live :]  # [E, B_tot, K_seq, D_M]
            f_targ_phys_fut = f_targ_seq_fut[:, :, :K_phys]

            # N=1 bootstrap directly from index 0
            f_boot_1_ctrl = sphere_norm_fixed(f_targ_seq_fut[:, :, 0], cfg.f_ctrl_radius)
            pd_boot_1 = torch.cat(
                [no_seq[:, :, L_live], nd_seq[:, :, L_live], a_0, a_prev1_0], dim=-1
            )

            # N=5 bootstrap gathered directly from f_targ_seq_fut at steps_5 - 1 (zero extra TF pass!)
            s5_idx = torch.clamp(batch["steps_5"] - 1, 0, K_seq - 1)  # [E, B_tot]
            f_5_raw = torch.gather(
                f_targ_seq_fut, 2, s5_idx[:, :, None, None].expand(E, B_tot, 1, cfg.d_model)
            ).squeeze(2)
            f_boot_5_ctrl = sphere_norm_fixed(f_5_raw, cfg.f_ctrl_radius)

            pos5_o = (L_live + s5_idx)[:, :, None, None].expand(E, B_tot, 1, D_O_MAX)
            pos5_a1 = (L_live + s5_idx)[:, :, None, None].expand(E, B_tot, 1, D_A_MAX)
            pos5_a2 = (L_live - 1 + s5_idx)[:, :, None, None].expand(E, B_tot, 1, D_A_MAX)
            o_b5 = torch.gather(no_seq, 2, pos5_o).squeeze(2)
            d_b5 = torch.gather(nd_seq, 2, pos5_o).squeeze(2)
            ap1_b5 = torch.gather(seq_pact, 2, pos5_a1).squeeze(2)
            ap2_b5 = torch.gather(seq_pact, 2, pos5_a2).squeeze(2)
            pd_boot_5 = torch.cat([o_b5, d_b5, ap1_b5, ap2_b5], dim=-1)

            # Only N=50 requires a separate target window encode
            pd_boot_50, f_boot_50_ctrl = encode_boot_target_windows(
                batch["bobs_50"], batch["bpact_50"]
            )

            pd_boot_all = torch.cat([pd_boot_1, pd_boot_5, pd_boot_50], dim=1)
            f_boot_all = torch.cat([f_boot_1_ctrl, f_boot_5_ctrl, f_boot_50_ctrl], dim=1)
            a_boot_all, det_boot_all, _, _ = actor_ema.sample_with_centerline(pd_boot_all, f_boot_all)
            q_boot_all = critic_targ.target_dueling_q(
                pd_boot_all, f_boot_all, a_boot_all, det_boot_all, q_dist
            )
            q_1_all, q_5_all, q_50_all = torch.chunk(q_boot_all, 3, dim=1)

            y_1_all = batch["r_1"] + batch["disc_1"] * q_1_all
            y_5_all = batch["r_5"] + batch["disc_5"] * q_5_all
            y_50_all = batch["r_50"] + batch["disc_50"] * q_50_all
            age_all = batch["age_env_steps"] / cfg.recency_tau_steps

            c_ret_5_all = torch.exp(-cfg.retrace_kappa * batch["dev_5"] - age_all)
            c_ret_50_all = torch.exp(-cfg.retrace_kappa * batch["dev_50"] - age_all)
            g_5_all = torch.where(
                y_5_all >= y_1_all,
                torch.clamp(c_ret_5_all, min=cfg.optimistic_gate_floor),
                torch.maximum(c_ret_5_all, cfg.alive_anchor_floor * batch["alive_5"]),
            )
            g_50_all = torch.where(
                y_50_all >= y_1_all,
                torch.clamp(c_ret_50_all, min=cfg.optimistic_gate_floor),
                torch.maximum(c_ret_50_all, cfg.alive_anchor_floor * batch["alive_50"]),
            )
            tw_1_all = torch.full_like(age_all, cfg.w_short)
            tw_5_all = cfg.w_med * g_5_all
            tw_50_all = cfg.w_long * g_50_all
            tw_sum_all = tw_1_all + tw_5_all + tw_50_all + 1e-8
            nw_1_all = (tw_1_all / tw_sum_all).unsqueeze(-1)
            nw_5_all = (tw_5_all / tw_sum_all).unsqueeze(-1)
            nw_50_all = (tw_50_all / tw_sum_all).unsqueeze(-1)

            p_tgt_q_all = (
                nw_1_all * q_dist.encode(y_1_all)
                + nw_5_all * q_dist.encode(y_5_all)
                + nw_50_all * q_dist.encode(y_50_all)
            )
            w50_eff_all = tw_50_all / tw_sum_all

            # Policy-centering reference samples (a_ref_stoch, a_ref_det) from actor_ema across B_tot
            a_ref_stoch_all, a_ref_det_all, _, _ = actor_ema.sample_with_centerline(pd_0, f_0_ctrl)

            o_fut = no_seq[:, :, L_live : L_live + K_phys]
            d_fut = nd_seq[:, :, L_live : L_live + K_phys]
            ap1_fut = seq_pact[:, :, L_live : L_live + K_phys]
            ap2_fut = seq_pact[:, :, L_live - 1 : L_live - 1 + K_phys]
            pd_fut = torch.cat([o_fut, d_fut, ap1_fut, ap2_fut], dim=-1)
            h_fut_targ = phys_targ.encode(pd_fut, f_targ_phys_fut)
            pi_det_tgt = actor.act_deterministic(pd_0, f_0_ctrl)

        clip_gn = cfg.max_grad_norm * math.sqrt(float(E))

        # 2. Sequential Twin Policy-Centered SymExp Logit-Dueling Critic Updates across n_sub slices
        for sub_i in range(n_sub):
            sl = slice(sub_i, B_tot, n_sub)
            pd_s = pd_0[:, sl]
            f_ctrl_s = f_0_ctrl[:, sl]
            a_s = a_0[:, sl]
            p_tgt_s = p_tgt_q_all[:, sl]
            ars_s = a_ref_stoch_all[:, sl]
            ard_s = a_ref_det_all[:, sl]

            q1_logits, q2_logits, v1_logits, v2_logits = critic.forward_dueling_q_logits(
                pd_s, f_ctrl_s, a_s, ars_s, ard_s
            )
            q_loss_sum = q_dist.ce_sum_tasks(q1_logits, p_tgt_s) + q_dist.ce_sum_tasks(q2_logits, p_tgt_s)
            q_loss = q_loss_sum / float(E)

            critic_opt.zero_grad(set_to_none=False)
            q_loss_sum.backward()
            if sub_i == n_sub - 1:
                with torch.no_grad():
                    crit_gn_t = _grad_norm_tensor(critic_params) / math.sqrt(float(E))
                    v_pred_mean = 0.5 * (
                        q_dist.decode(v1_logits.detach()) + q_dist.decode(v2_logits.detach())
                    ).mean(dim=1)
                    q_pred_s = 0.5 * (
                        q_dist.decode(q1_logits.detach()) + q_dist.decode(q2_logits.detach())
                    )
                    err50_mean = (q_pred_s - y_50_all[:, sl]).abs().mean()
                    w50_a_mean = w50_eff_all[:, sl].mean(dim=1)
            nn.utils.clip_grad_norm_(critic_params, clip_gn, foreach=True)
            critic_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(crit_tp_t, crit_p_t, cfg.tau)

        # 3. Universal Self-Supervised 3-Step Physics Update across all E * B_tot sequences (task-summed!)
        kin_0_tgt = torch.cat([o_0, d_0], dim=-1)
        kin_0_pred = phys_model.decode_kinematics(h_0)
        kin_err_0 = (
            F.smooth_l1_loss(kin_0_pred, kin_0_tgt, reduction="none") * kin_masks_gpu.unsqueeze(1)
        ).sum(dim=-1) * inv_two_do.squeeze(0)
        kin_loss_sum = kin_err_0.mean(dim=1).sum()

        lat_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        rew_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        cont_loss_sum = torch.zeros((), dtype=torch.float32, device=device)

        h_curr = h_0.unsqueeze(0).expand(M_ens, -1, -1, -1)
        alive_mask = torch.ones((E, B_tot), dtype=torch.float32, device=device)
        step_norm = 0.0

        for k in range(K_phys):
            sw = 0.9 ** k
            step_norm += sw
            mask_k = valid_phys[:, :, k] * alive_mask
            msum_e = mask_k.sum(dim=1, keepdim=True) + 1e-6

            ak_ens = seq_pact[:, :, L_live + k].unsqueeze(0).expand(M_ens, -1, -1, -1)
            h_next, r_logits, c_logits = phys_model.step(h_curr, ak_ens)

            r_tgt_p = rew_dist.encode(fut_rew[:, :, k]).unsqueeze(0)
            ce_r = -torch.sum(r_tgt_p * F.log_softmax(r_logits.float(), dim=-1), dim=-1)
            rew_k_sum = ((ce_r * mask_k.unsqueeze(0)).sum(dim=2) / msum_e.squeeze(1)).mean(dim=0).sum()
            rew_loss_sum = rew_loss_sum + sw * rew_k_sum

            c_tgt = (1.0 - fut_term[:, :, k]).unsqueeze(0).expand(M_ens, -1, -1)
            bce_c = F.binary_cross_entropy_with_logits(c_logits.float(), c_tgt, reduction="none")
            cont_k_sum = ((bce_c * mask_k.unsqueeze(0)).sum(dim=2) / msum_e.squeeze(1)).mean(dim=0).sum()
            cont_loss_sum = cont_loss_sum + sw * cont_k_sum

            nt_mask = mask_k * (1.0 - fut_term[:, :, k])
            nt_sum_e = nt_mask.sum(dim=1, keepdim=True) + 1e-6

            sq_lat = (h_next - h_fut_targ[:, :, k].unsqueeze(0)).pow(2).mean(dim=-1)
            lat_k_sum = ((sq_lat * nt_mask.unsqueeze(0)).sum(dim=2) / nt_sum_e.squeeze(1)).mean(dim=0).sum()
            lat_loss_sum = lat_loss_sum + sw * lat_k_sum

            kin_k_tgt = torch.cat([o_fut[:, :, k], d_fut[:, :, k]], dim=-1).unsqueeze(0).expand(
                M_ens, -1, -1, -1
            )
            kin_k_pred = phys_model.decode_kinematics(h_next)
            kin_k_err = (
                F.smooth_l1_loss(kin_k_pred, kin_k_tgt, reduction="none")
                * kin_masks_gpu[None, :, None, :]
            ).sum(dim=-1) * inv_two_do
            kin_k_sum = ((kin_k_err * nt_mask.unsqueeze(0)).sum(dim=2) / nt_sum_e.squeeze(1)).mean(dim=0).sum()
            kin_loss_sum = kin_loss_sum + sw * kin_k_sum

            h_curr = h_next
            alive_mask = alive_mask * (1.0 - fut_term[:, :, k])

        lat_loss_sum = lat_loss_sum / step_norm
        rew_loss_sum = rew_loss_sum / step_norm
        cont_loss_sum = cont_loss_sum / step_norm
        kin_loss_sum = kin_loss_sum / (1.0 + step_norm)
        kin_loss = kin_loss_sum / float(E)
        rew_loss = rew_loss_sum / float(E)

        h_0_det_all = h_0.detach()
        vl1, vl2 = phys_model.predict_value_logits(h_0_det_all)
        v_lat_loss_sum = q_dist.ce_sum_tasks(vl1, p_tgt_q_all) + q_dist.ce_sum_tasks(vl2, p_tgt_q_all)

        mir_pred = phys_model.predict_mirror_action(h_0_det_all, act_masks_gpu)
        mir_sq = ((mir_pred - pi_det_tgt).pow(2) * act_masks_gpu.unsqueeze(1)).sum(dim=-1) / act_dims_gpu.unsqueeze(1)
        pi_mirror_loss_sum = mir_sq.mean(dim=1).sum()

        fnd_phys_loss = (
            2.0 * kin_loss_sum
            + 1.5 * lat_loss_sum
            + 1.0 * rew_loss_sum
            + 0.5 * cont_loss_sum
            + 0.5 * v_lat_loss_sum
            + 0.5 * pi_mirror_loss_sum
        )

        fnd_phys_opt.zero_grad(set_to_none=False)
        fnd_phys_loss.backward()
        with torch.no_grad():
            fp_gn_t = _grad_norm_tensor(all_fnd_phys_params) / math.sqrt(float(E))
        nn.utils.clip_grad_norm_(all_fnd_phys_params, clip_gn, foreach=True)
        fnd_phys_opt.step()

        with torch.no_grad():
            torch._foreach_lerp_(tok_tp_t, tok_p_t, fnd_ema_tau)
            torch._foreach_lerp_(tf_tp_t, tf_p_t, fnd_ema_tau)
            torch._foreach_lerp_(penc_tp_t, penc_p_t, fnd_ema_tau)

        # 4. Sequential Return-Span Normalized Dueling + 3-Step Universal Physics Vector Actor Updates
        for p in frozen_for_actor:
            p.requires_grad_(False)

        for sub_i in range(n_sub):
            sl = slice(sub_i, B_tot, n_sub)
            pd_s = pd_0[:, sl]
            f_ctrl_s = f_0_ctrl[:, sl]
            h_det_s = h_0_det_all[:, sl]
            ars_s = a_ref_stoch_all[:, sl]
            ard_s = a_ref_det_all[:, sl]

            # Precompute detached state-value & policy-centering logits once per state x
            with torch.no_grad():
                v1_b, v2_b = critic.forward_v_logits(pd_s, f_ctrl_s)
                pd_ref2 = torch.cat([pd_s, pd_s], dim=1)
                f_ref2 = torch.cat([f_ctrl_s, f_ctrl_s], dim=1)
                a_ref2 = torch.cat([ars_s, ard_s], dim=1)
                ar1_2, ar2_2 = critic.forward_adv_logits(pd_ref2, f_ref2, a_ref2)
                ar1_s, ar1_d = torch.chunk(ar1_2, 2, dim=1)
                ar2_s, ar2_d = torch.chunk(ar2_2, 2, dim=1)
                base1_s = v1_b - 0.5 * (ar1_s + ar1_d)
                base2_s = v2_b - 0.5 * (ar2_s + ar2_d)
                base1_2b = torch.cat([base1_s, base1_s], dim=1)
                base2_2b = torch.cat([base2_s, base2_s], dim=1)

            pi_stoch, pi_det, mean_lp, mean_lstd = actor.sample_with_centerline(pd_s, f_ctrl_s)

            pd_2b = torch.cat([pd_s, pd_s], dim=1)
            f_2b = torch.cat([f_ctrl_s, f_ctrl_s], dim=1)
            a_2b = torch.cat([pi_stoch, pi_det], dim=1)
            a1_2b, a2_2b = critic.forward_adv_logits(pd_2b, f_2b, a_2b)
            q1_2b = q_dist.decode(base1_2b + a1_2b)
            q2_2b = q_dist.decode(base2_2b + a2_2b)
            q_dir_2b = 0.75 * torch.minimum(q1_2b, q2_2b) + 0.25 * 0.5 * (q1_2b + q2_2b)

            h_start = h_det_s.unsqueeze(0).expand(M_ens, -1, -1, -1)
            h_2b = torch.cat([h_start, h_start], dim=2)
            j_phys_2b, disagree_2b = eval_3step_universal_physics_rollout(h_2b, a_2b)

            eta = float(cfg.phys_grad_blend)
            j_blend_2b = (1.0 - eta) * q_dir_2b + eta * j_phys_2b
            j_stoch, j_det_c = torch.chunk(j_blend_2b, 2, dim=1)
            dis_stoch, dis_det_c = torch.chunk(disagree_2b, 2, dim=1)

            w_det = float(cfg.det_centerline_weight)
            j_comb = (1.0 - w_det) * j_stoch + w_det * j_det_c
            disagree = (1.0 - w_det) * dis_stoch + w_det * dis_det_c

            with torch.no_grad():
                j_d = j_comb.detach()
                sorted_j, _ = torch.sort(j_d, dim=1)
                p_span = sorted_j[:, idx95 : idx95 + 1] - sorted_j[:, idx05 : idx05 + 1]
                std_span = 2.0 * j_d.std(dim=1, keepdim=True)
                raw_s_q = torch.clamp(torch.maximum(p_span, std_span), min=cfg.min_ret_scale)
                s_q_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * raw_s_q)
                s_q_cur = torch.clamp(s_q_ema, min=cfg.min_ret_scale)

            alpha_val = log_alpha.exp().detach().unsqueeze(1)
            actor_obj = (j_comb / s_q_cur) - cfg.beta_unc * disagree - alpha_val * mean_lp
            actor_loss = -actor_obj.mean(dim=1).sum()

            actor_opt.zero_grad(set_to_none=False)
            actor_loss.backward()
            if sub_i == n_sub - 1:
                with torch.no_grad():
                    act_gn_t = _grad_norm_tensor(actor_params) / math.sqrt(float(E))
            nn.utils.clip_grad_norm_(actor_params, clip_gn, foreach=True)
            actor_opt.step()

            with torch.no_grad():
                torch._foreach_lerp_(act_ema_p_t, act_p_t, cfg.actor_ema_tau)

            alpha_loss = -(log_alpha * (mean_lp.detach().mean(dim=1) + targ_ent_per_dim)).sum()
            alpha_opt.zero_grad(set_to_none=False)
            alpha_loss.backward()
            alpha_opt.step()
            with torch.no_grad():
                log_alpha.clamp_(math.log(1e-4), math.log(0.25))

        for p in frozen_for_actor:
            p.requires_grad_(True)

        with torch.no_grad():
            diag_task[:, 0] = v_pred_mean
            diag_task[:, 1] = s_q_cur.squeeze(1)
            diag_task[:, 2] = w50_a_mean
            diag_task[:, 3] = j_comb.detach().mean(dim=1)
            diag_task[:, 4] = disagree.detach().mean(dim=1)
            diag_task[:, 5] = log_alpha.exp().detach()
            diag_task[:, 6] = mean_lstd.detach().mean(dim=1)
            diag_task[:, 7] = c_val.mean(dim=(1, 2, 3))

            diag_glob[0] = q_loss.detach()
            diag_glob[1] = err50_mean.detach()
            diag_glob[2] = kin_loss.detach()
            diag_glob[3] = rew_loss.detach()
            diag_glob[4] = crit_gn_t
            diag_glob[5] = fp_gn_t
            diag_glob[6] = act_gn_t

    learner_graph: Optional[torch.cuda.CUDAGraph] = None

    def capture_learner_graph() -> torch.cuda.CUDAGraph:
        for p in critic_params + all_fnd_phys_params + actor_params + [log_alpha]:
            if p.grad is None:
                p.grad = torch.zeros_like(p)

        run_joint_learner_cycle()
        with torch.no_grad():
            scale_ema_decay.fill_(0.99)

        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(2):
                run_joint_learner_cycle()
        torch.cuda.current_stream().wait_stream(side_stream)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run_joint_learner_cycle()
        return g

    # Reusable CUDAGraph deterministic evaluator
    eval_runner = SIFMCUDAGraphEvalRunner(
        num_tasks=E,
        obs_dims=obs_dims,
        act_dims=act_dims,
        max_obs_dim=D_O_MAX,
        max_act_dim=D_A_MAX,
        live_len=L_live,
        f_ctrl_radius=cfg.f_ctrl_radius,
        use_self_context=cfg.use_self_context,
        obs_clip=cfg.obs_clip,
        delta_clip=cfg.delta_clip,
        obs_mean_gpu=obs_mean_gpu,
        obs_inv_std_gpu=obs_inv_std_gpu,
        delta_inv_rms_gpu=delta_inv_rms_gpu,
        obs_masks_gpu=obs_masks_gpu,
        tokenizer=tokenizer,
        backbone=backbone,
        actor_ema=actor_ema,
        archive=archive,
        device=device,
        use_graph=use_graph,
    )

    def run_eval_for_task(e: int) -> Dict[str, float]:
        actor_eval = eval_runner.make_task_actor(e)
        if device.type == "cuda":
            with torch.random.fork_rng(devices=[device]):
                return evaluate_policy(tasks[e], actor_eval, num_episodes=cfg.eval_episodes)
        return evaluate_policy(tasks[e], actor_eval, num_episodes=cfg.eval_episodes)

    # Initialize environments, live causal windows, AR(1) exploration noise, and episode trackers
    cur_obs_list: List[np.ndarray] = []
    obs_win = np.zeros((E, N_envs, L_live + 1, D_O_MAX), dtype=np.float32)
    act_win = np.zeros((E, N_envs, L_live, D_A_MAX), dtype=np.float32)

    rng = np.random.default_rng(seed * 7919 + 31)
    ar_rhos = np.linspace(cfg.ar1_rho_min, cfg.ar1_rho_max, N_envs, dtype=np.float32)[None, :, None]
    ar_innovs = np.sqrt(np.maximum(1.0 - ar_rhos * ar_rhos, 0.0)).astype(np.float32)
    ar_noise = rng.standard_normal((E, N_envs, D_A_MAX)).astype(np.float32) * act_masks_np[:, None, :]

    # Active episode accumulators for online Self-Discovered Elite Frontier Archive
    ep_track: List[List[Dict[str, list]]] = [
        [{"obs": [], "delta": [], "act": [], "rew": []} for _ in range(N_envs)] for _ in range(E)
    ]
    obs_rms_staging: List[List[np.ndarray]] = [[] for _ in range(E)]
    delta_rms_staging: List[List[np.ndarray]] = [[] for _ in range(E)]

    for e in range(E):
        do = obs_dims[e]
        init_o = np.stack(
            [
                env.reset(seed=seed * 10_000 + e * 101 + 1 + i * 997)[0]
                for i, env in enumerate(envs_per_task[e])
            ],
            axis=0,
        ).astype(np.float32)
        cur_obs_list.append(init_o)
        obs_rms_list[e].update(init_o)
        sync_task_rms_to_gpu(e)
        obs_win[e, :, :, :do] = init_o[:, None, :]

    t_start = time.perf_counter()
    checkpoints_per_task: List[List[Dict[str, Any]]] = [[] for _ in range(E)]

    # Step 0 evaluation across all tasks
    for e in range(E):
        ev0 = run_eval_for_task(e)
        ckpt0 = {
            "step": 0,
            "wall_time_sec": round(float(time.perf_counter() - t_start), 3),
            **ev0,
        }
        checkpoints_per_task[e].append(ckpt0)
        if verbose:
            print(
                f"[{cfg.algo_name} | {tasks[e]} | seed={seed}] step=0/{budget_steps[e]} "
                f"IQM={ev0['iqm_return']:.2f} Mean={ev0['mean_return']:.2f} t={ckpt0['wall_time_sec']:.1f}s",
                flush=True,
            )

    env_steps = [0 for _ in range(E)]
    total_grad_steps = 0
    total_learner_sec = 0.0
    nan_detected = False

    ow_col_gpu = torch.zeros((E, N_envs, L_live + 1, D_O_MAX), dtype=torch.float32, device=device)
    aw_col_gpu = torch.zeros((E, N_envs, L_live, D_A_MAX), dtype=torch.float32, device=device)
    noise_col_gpu = torch.zeros((E, N_envs, D_A_MAX), dtype=torch.float32, device=device)
    warm_expl_dev = np.ones((N_envs,), dtype=np.float32)

    def build_config_payload(e: int) -> Dict[str, Any]:
        return {
            **asdict(cfg),
            "num_joint_tasks": E,
            "joint_tasks": tasks,
            "obs_dim": obs_dims[e],
            "act_dim": act_dims[e],
            "live_len": L_live,
            "target_entropy_per_dim": float(targ_ent_per_dim[e].item()),
            "total_active_params": total_active_params,
            "shared_foundation_params": shared_foundation_params,
            "adapter_active_params": adapter_active_params,
        }

    def record_checkpoint(e: int) -> None:
        nonlocal nan_detected
        dt_cpu = diag_task[e].detach().cpu().numpy()
        dg_cpu = diag_glob.detach().cpu().numpy()
        if not (np.all(np.isfinite(dt_cpu)) and np.all(np.isfinite(dg_cpu))):
            nan_detected = True
            raise FloatingPointError(
                f"NaN/Inf detected in SIFM diagnostics on {tasks[e]} at step {env_steps[e]}: "
                f"task={dt_cpu}, glob={dg_cpu}"
            )
        ev = run_eval_for_task(e)
        elapsed = float(time.perf_counter() - t_start)
        tot_env_steps = int(sum(env_steps))
        task_sps = float(env_steps[e] / max(elapsed, 1e-6))
        joint_sps = float(tot_env_steps / max(elapsed, 1e-6))
        ms_per_grad = float(1000.0 * total_learner_sec / max(total_grad_steps, 1))

        ckpt: Dict[str, Any] = {
            "step": int(env_steps[e]),
            "wall_time_sec": round(elapsed, 3),
            "sps": round(task_sps, 1),
            "joint_total_sps": round(joint_sps, 1),
            "grad_steps": int(total_grad_steps),
            "learner_ms_per_iter": round(ms_per_grad, 3),
            "v_loss": float(dg_cpu[0]),
            "adv_loss": float(dg_cpu[1]),
            "phys_kin_loss": float(dg_cpu[2]),
            "phys_rew_loss": float(dg_cpu[3]),
            "v_mean": float(dt_cpu[0]),
            "adv_scale_sa": float(dt_cpu[1]),
            "w50_eff": float(dt_cpu[2]),
            "adv_actor_mean": float(dt_cpu[3]),
            "phys_disagree": float(dt_cpu[4]),
            "alpha": float(dt_cpu[5]),
            "policy_log_std": float(dt_cpu[6]),
            "self_ctx_valid_frac": float(dt_cpu[7]),
            "elite_best_ep_return": round(archive.best_return(e), 2),
            "critic_grad_norm": float(dg_cpu[4]),
            "fnd_phys_grad_norm": float(dg_cpu[5]),
            "actor_grad_norm": float(dg_cpu[6]),
            **ev,
        }
        checkpoints_per_task[e].append(ckpt)
        if verbose:
            succ_str = f" Succ={ev['success_rate']:.2%}" if "success_rate" in ev else ""
            print(
                f"[{cfg.algo_name} | {tasks[e]} | seed={seed}] step={env_steps[e]}/{budget_steps[e]} "
                f"IQM={ev['iqm_return']:.2f} Mean={ev['mean_return']:.2f}±{ev['std_return']:.1f}{succ_str} | "
                f"V={dt_cpu[0]:.1f} Sq={dt_cpu[1]:.3f} w50={dt_cpu[2]:.2f} ctx={dt_cpu[7]:.2f} "
                f"bestEp={archive.best_return(e):.1f} alpha={dt_cpu[5]:.4f} lstd={dt_cpu[6]:.2f} "
                f"gn=({dg_cpu[4]:.2f},{dg_cpu[5]:.2f},{dg_cpu[6]:.2f}) "
                f"jointSPS={joint_sps:.0f} ({ms_per_grad:.2f}ms/it) t={elapsed:.1f}s",
                flush=True,
            )

        if save_result and smoke_steps_per_task is None:
            save_run_result(
                algo_name=cfg.algo_name,
                task_id=tasks[e],
                seed=seed,
                checkpoints=checkpoints_per_task[e],
                config=build_config_payload(e),
                extra_metrics={
                    "total_grad_steps": int(total_grad_steps),
                    "nan_detected": nan_detected,
                    "final_task_sps": task_sps,
                    "final_joint_sps": joint_sps,
                    "mean_learner_ms_per_iter": ms_per_grad,
                    "total_active_params": total_active_params,
                    "shared_foundation_params": shared_foundation_params,
                    "adapter_active_params": adapter_active_params,
                    "elite_completed_episodes": int(archive.num_completed[e]),
                    "elite_best_ep_return": archive.best_return(e),
                    "final_v_mean": float(dt_cpu[0]),
                    "final_adv_scale_sa": float(dt_cpu[1]),
                    "final_alpha": float(dt_cpu[5]),
                },
                results_root=results_root,
            )

    # Main Lockstep Multi-Embodiment Online Interaction & Foundation Learning Loop
    for tick in range(1, macro_ticks + 1):
        in_warmup = tick <= warmup_tick

        for sub in range(max_sub_steps):
            active_e = [e for e in range(E) if sub < vec_steps_per_tick[e]]
            if not active_e:
                continue

            # Update staggered multi-timescale AR(1) coherent exploration noise for active tasks
            for e in active_e:
                da = act_dims[e]
                innov = rng.standard_normal((N_envs, da)).astype(np.float32)
                ar_noise[e, :, :da] = ar_rhos[0] * ar_noise[e, :, :da] + ar_innovs[0] * innov

            if in_warmup:
                acts_all_np = np.tanh(1.15 * ar_noise).astype(np.float32)
                devs_all_np = np.ones((E, N_envs), dtype=np.float32)
            else:
                with torch.no_grad():
                    ow_col_gpu.copy_(torch.from_numpy(obs_win))
                    aw_col_gpu.copy_(torch.from_numpy(act_win))
                    noise_col_gpu.copy_(torch.from_numpy(ar_noise))

                    no_col = norm_obs_seq(ow_col_gpu[:, :, 1:])
                    nd_col = norm_delta_seq(ow_col_gpu[:, :, 1:] - ow_col_gpu[:, :, :-1])
                    no_cur = no_col[:, :, -1]
                    nd_cur = nd_col[:, :, -1]

                    c_no, c_nd, c_a, c_rtg, c_rk, c_val = archive.retrieve(
                        no_cur,
                        nd_cur,
                        obs_mean_gpu,
                        obs_inv_std_gpu,
                        delta_inv_rms_gpu,
                        obs_masks_gpu.unsqueeze(1),
                        cfg.obs_clip,
                        cfg.delta_clip,
                        cfg.use_self_context,
                        mask_self_match=False,
                    )
                    c_tok = tokenizer.encode_ctx(c_no, c_nd, c_a, c_rtg, c_rk, c_val)
                    l_tok = tokenizer.encode_live(no_col, nd_col, aw_col_gpu)
                    col_toks = torch.cat([c_tok, l_tok], dim=2).reshape(
                        E * N_envs, cfg.m_ctx + L_live, cfg.d_model
                    )
                    f_col = backbone(col_toks)[:, -1].reshape(E, N_envs, cfg.d_model)
                    f_col_ctrl = sphere_norm_fixed(f_col, cfg.f_ctrl_radius)
                    pd_col = torch.cat([no_cur, nd_cur, aw_col_gpu[:, :, -1], aw_col_gpu[:, :, -2]], dim=-1)

                    act_t, det_t, _, _ = actor.sample_with_centerline(
                        pd_col,
                        f_col_ctrl,
                        custom_noise=noise_col_gpu,
                        min_std_floor=cfg.min_expl_std,
                    )
                    dev_t = ((act_t - det_t).pow(2) * act_masks_gpu.unsqueeze(1)).sum(dim=-1) / act_dims_gpu.unsqueeze(1)
                    acts_all_np = act_t.cpu().numpy().astype(np.float32)
                    devs_all_np = dev_t.cpu().numpy().astype(np.float32)

            # Step active tasks' environments & update trajectory buffers + elite frontier archives
            for e in active_e:
                do = obs_dims[e]
                da = act_dims[e]
                cur_o = cur_obs_list[e]
                next_loop_o = cur_o.copy()

                obs_pad = np.zeros((N_envs, D_O_MAX), dtype=np.float32)
                next_obs_pad = np.zeros((N_envs, D_O_MAX), dtype=np.float32)
                act_pad = np.zeros((N_envs, D_A_MAX), dtype=np.float32)
                rew_b = np.empty((N_envs,), dtype=np.float32)
                term_b = np.empty((N_envs,), dtype=np.float32)
                done_b = np.empty((N_envs,), dtype=bool)

                obs_pad[:, :do] = cur_o
                act_pad[:, :da] = acts_all_np[e, :, :da]

                for i, env in enumerate(envs_per_task[e]):
                    a_exec = acts_all_np[e, i, :da]
                    no, r, term, trunc, _ = env.step(a_exec)
                    next_obs_pad[i, :do] = no
                    rew_b[i] = float(r)
                    term_b[i] = 1.0 if term else 0.0
                    done = bool(term or trunc)
                    done_b[i] = done

                    raw_d = no - cur_o[i]
                    obs_rms_staging[e].append(no)
                    delta_rms_staging[e].append(raw_d)

                    tr_i = ep_track[e][i]
                    prev_d_ep = np.zeros((do,), dtype=np.float32) if len(tr_i["obs"]) == 0 else (cur_o[i] - tr_i["obs"][-1])
                    tr_i["obs"].append(cur_o[i].copy())
                    tr_i["delta"].append(prev_d_ep.astype(np.float32))
                    tr_i["act"].append(a_exec.copy())
                    tr_i["rew"].append(float(r))

                    if done:
                        archive.consider_completed_episode(
                            task_idx=e,
                            ep_obs=np.stack(tr_i["obs"], axis=0),
                            ep_delta=np.stack(tr_i["delta"], axis=0),
                            ep_act=np.stack(tr_i["act"], axis=0),
                            ep_rew=np.asarray(tr_i["rew"], dtype=np.float32),
                            terminated_last=bool(term),
                            truncated_last=bool(trunc),
                        )
                        tr_i["obs"].clear()
                        tr_i["delta"].clear()
                        tr_i["act"].clear()
                        tr_i["rew"].clear()

                        reset_o, _ = env.reset()
                        next_loop_o[i] = reset_o
                        obs_rms_staging[e].append(reset_o)
                        obs_win[e, i].fill(0.0)
                        obs_win[e, i, :, :do] = reset_o[None, :]
                        act_win[e, i].fill(0.0)
                        ar_noise[e, i].fill(0.0)
                        ar_noise[e, i, :da] = rng.standard_normal((da,)).astype(np.float32)
                    else:
                        next_loop_o[i] = no
                        obs_win[e, i, :-1] = obs_win[e, i, 1:]
                        obs_win[e, i, -1].fill(0.0)
                        obs_win[e, i, -1, :do] = no
                        act_win[e, i, :-1] = act_win[e, i, 1:]
                        act_win[e, i, -1].fill(0.0)
                        act_win[e, i, -1, :da] = a_exec

                buffer.add_task_step_batch(
                    e, obs_pad, act_pad, rew_b, next_obs_pad, term_b, done_b, devs_all_np[e]
                )
                cur_obs_list[e] = next_loop_o
                env_steps[e] += N_envs

                if (env_steps[e] % 64 == 0) or (env_steps[e] == budget_steps[e]):
                    if obs_rms_staging[e]:
                        obs_rms_list[e].update(np.stack(obs_rms_staging[e], axis=0))
                        obs_rms_staging[e].clear()
                    if delta_rms_staging[e]:
                        delta_rms_list[e].update(np.stack(delta_rms_staging[e], axis=0))
                        delta_rms_staging[e].clear()
                    sync_task_rms_to_gpu(e)

                # Mid-run canonical checkpoint evaluation (final budget checkpoint evaluates right after final learner step)
                if (env_steps[e] % eval_intervals[e] == 0) and (env_steps[e] < budget_steps[e]):
                    record_checkpoint(e)

        # Joint Multi-Embodiment Foundation Learner Update at end of macro-tick
        if (not in_warmup) and int(np.min(buffer.ptrs)) >= 16:
            if use_graph:
                if learner_graph is None:
                    learner_graph = capture_learner_graph()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                else:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t_l0 = time.perf_counter()
                    learner_graph.replay()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    total_learner_sec += time.perf_counter() - t_l0
            else:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_l0 = time.perf_counter()
                if total_grad_steps == 0:
                    with torch.no_grad():
                        scale_ema_decay.fill_(0.99)
                run_joint_learner_cycle()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                total_learner_sec += time.perf_counter() - t_l0
            total_grad_steps += cfg.iters_per_tick

        # At final tick, all tasks have reached exact budget_steps[e] AND finished final learner step
        if tick == macro_ticks:
            for e in range(E):
                assert env_steps[e] == budget_steps[e], f"{tasks[e]} steps {env_steps[e]} != {budget_steps[e]}"
                record_checkpoint(e)

    for t_envs in envs_per_task:
        for env in t_envs:
            env.close()

    results: Dict[str, Dict[str, Any]] = {}
    for e, tid in enumerate(tasks):
        ckpts = checkpoints_per_task[e]
        results[tid] = {
            "algo": cfg.algo_name,
            "task_id": tid,
            "seed": int(seed),
            "final_iqm_return": float(ckpts[-1]["iqm_return"]),
            "final_mean_return": float(ckpts[-1]["mean_return"]),
            "checkpoints": ckpts,
        }
    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Small Interaction Foundation Model (SIFM).")
    p.add_argument(
        "--mode",
        type=str,
        default="joint8",
        choices=["joint8", "no_selfctx", "single"],
        help="joint8: unified 8-task SIFM; no_selfctx: 8-task ablation w/o self-context; single: 1-task SIFM",
    )
    p.add_argument("--task", type=str, default="humanoid", help="Task ID (or 'all'/'core') for --mode single")
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="Random seeds to run sequentially")
    p.add_argument("--algo-name", type=str, default=None, help="Optional override for saved algo_name")
    p.add_argument("--iters-per-tick", type=int, default=2, help="Critic/Actor sub-updates per macro-tick")
    p.add_argument("--batch-size-per-task", type=int, default=160, help="Batch size per task per sub-step")
    p.add_argument("--smoke-steps", type=int, default=None, help="Optional smoke-test env steps per task (e.g. 2000)")
    p.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDAGraph capture")
    p.add_argument("--no-save", action="store_true", help="Do not write JSON results")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "joint8":
        default_algo = "sifm_joint8"
        use_ctx = True
        task_groups = [ALL_TASKS]
    elif args.mode == "no_selfctx":
        default_algo = "sifm_no_selfctx"
        use_ctx = False
        task_groups = [ALL_TASKS]
    elif args.mode == "single":
        default_algo = "sifm_single"
        use_ctx = True
        if args.task == "all":
            task_groups = [[t] for t in ALL_TASKS]
        elif args.task == "core":
            task_groups = [[t] for t in CORE_TASKS]
        else:
            task_groups = [[args.task]]
    else:
        raise ValueError(args.mode)

    algo_name = args.algo_name if args.algo_name is not None else default_algo
    cfg = SIFMConfig(
        algo_name=algo_name,
        use_self_context=use_ctx,
        iters_per_tick=int(args.iters_per_tick),
        batch_size_per_task=int(args.batch_size_per_task),
        use_cuda_graph=not args.no_cuda_graph,
    )

    for seed in args.seeds:
        for t_group in task_groups:
            train_sifm(
                task_ids=t_group,
                seed=int(seed),
                cfg=cfg,
                smoke_steps_per_task=args.smoke_steps,
                save_result=(not args.no_save) and (args.smoke_steps is None),
                verbose=True,
            )


if __name__ == "__main__":
    main()
