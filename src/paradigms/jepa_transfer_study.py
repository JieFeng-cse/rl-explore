"""
Controlled Cross-Embodiment Foundation Pretraining -> Unseen-Task Transfer Study
(`src/paradigms/jepa_transfer_study.py`).

Answers the Core Foundation-Model Transfer Question:
Does pretraining a shared causal Split-RoPE + Self-Context Sequence Transformer and Universal
Multi-Step Latent JEPA Predictor (+ VICReg/SIGReg isotropy, ZERO observation decoders) across
8 diverse continuous-control embodiments accelerate online adaptation on STRICTLY HELD-OUT
UNSEEN TASKS & EMBODIMENTS compared to:
  1. Generative Observation-Reconstruction Pretraining (`transfer_gen_pretrained`),
  2. Identical Transformer + Adapter Architecture Trained from Scratch (`transfer_scratch_transformer`),
  3. Standard On-Policy Baseline (`ppo_gae` @ 150k steps)?

Strict Disjoint Split:
  - 8 Source Pretraining Embodiments/Tasks (250,000 online steps/task = 2.0M steps, 0 external demos):
      1. `dmc_humanoid_walk`      (67D obs, 21D act - DMControl 21-DoF articulated walk)
      2. `mw_drawer_open`         (39D obs,  4D act - Meta-World 50-goal drawer opening)
      3. `dmc_cartpole_sparse`    ( 5D obs,  1D act - DMControl sparse energy-pumping swingup)
      4. `halfcheetah_latentphys` (17D obs,  6D act - HalfCheetah + hidden mass/friction shifts + 2-step delay)
      5. `src_dmc_cheetah_run`    (17D obs,  6D act - DMControl planar high-speed cheetah run)
      6. `src_dmc_quadruped_walk` (78D obs, 12D act - DMControl 3D 4-legged quadruped locomotion)
      7. `src_mw_reach`           (39D obs,  4D act - Meta-World 50-goal 3D end-effector reaching)
      8. `src_gym_ant`            (105D obs, 8D act - Gymnasium Ant-v5 3D contact-force locomotion)

  - 4 Strictly Held-Out Unseen Target Tasks/Embodiments (150,000 online adaptation steps x seeds 0, 1, 2):
      1. `humanoid`          (348D obs, 17D act - unseen 348D Gymnasium Humanoid-v5 + survival cliff)
      2. `mw_peg_insert`     ( 39D obs,  4D act - unseen tight-tolerance peg-in-hole contact geometry)
      3. `hopper_delayed50`  ( 11D obs,  3D act - unseen monopedal hopper + 50-step withheld rewards)
      4. `walker2d_posonly`  (  8D obs,  6D act - unseen planar biped with ALL velocities masked out)

Also executes the Step-10,000 Frozen-Backbone Early Few-Episode Representation Probe comparing
`JEPA-Pretrained` vs `Generative-Pretrained` vs `Random-Init` on multi-step (k=1,3,5) future state
predictability, Monte-Carlo return predictability, attention entropy, and latent effective rank.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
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
from src.envs.suite import (
    CORE_TASKS,
    DMControlGymWrapper,
    Float32CanonicalWrapper,
    MetaWorldMT1Wrapper,
    TASK_SPECS,
    make_env,
)
from src.eval.protocol import (
    RESULTS_ROOT,
    EvalActor,
    bootstrap_ci,
    compute_iqm,
    evaluate_policy,
    save_run_result,
)


# ---------------------------------------------------------------------------
# Strict Disjoint 8-Source -> 4-Held-Out-Target Task Definitions
# ---------------------------------------------------------------------------

SOURCE_TASKS: List[str] = [
    "dmc_humanoid_walk",
    "mw_drawer_open",
    "dmc_cartpole_sparse",
    "halfcheetah_latentphys",
    "src_dmc_cheetah_run",
    "src_dmc_quadruped_walk",
    "src_mw_reach",
    "src_gym_ant",
]

TARGET_TASKS: List[str] = [
    "humanoid",
    "mw_peg_insert",
    "hopper_delayed50",
    "walker2d_posonly",
]

assert set(SOURCE_TASKS).isdisjoint(set(TARGET_TASKS)), "Source and Target tasks MUST be strictly disjoint!"


def make_study_env(task_id: str, seed: int = 0) -> gym.Env:
    """Instantiate either a standard suite.py task or one of the 4 extra source pretraining tasks."""
    if task_id in TASK_SPECS:
        return make_env(task_id, seed=seed)
    if task_id == "src_dmc_cheetah_run":
        return DMControlGymWrapper("cheetah", "run", seed=seed)
    if task_id == "src_dmc_quadruped_walk":
        return DMControlGymWrapper("quadruped", "walk", seed=seed)
    if task_id == "src_mw_reach":
        return MetaWorldMT1Wrapper("reach-v3", seed=seed)
    if task_id == "src_gym_ant":
        return Float32CanonicalWrapper(gym.make("Ant-v5"))
    raise ValueError(f"Unknown study task_id='{task_id}'")


class _PicklableEnvFactory:
    """Top-level picklable environment constructor for forkserver/spawn AsyncVectorEnv."""

    def __init__(self, task_id: str, seed: int):
        self.task_id = str(task_id)
        self.seed = int(seed)

    def __call__(self) -> gym.Env:
        os.environ.setdefault("MUJOCO_GL", "egl")
        return make_study_env(self.task_id, seed=self.seed)


def evaluate_study_policy(
    task_id: str,
    actor: EvalActor,
    num_episodes: int = 16,
    eval_seed_base: int = 100_000,
) -> Dict[str, float]:
    """
    Use exact `src.eval.protocol.evaluate_policy` for all benchmark tasks (100% tamper-proof parity),
    and an identical held-out seed evaluator for the 4 extra source pretraining tasks.
    """
    if task_id in TASK_SPECS:
        return evaluate_policy(task_id, actor, num_episodes=num_episodes, eval_seed_base=eval_seed_base)

    env = make_study_env(task_id, seed=eval_seed_base)
    returns: List[float] = []
    lengths: List[int] = []
    successes: List[float] = []
    for ep in range(num_episodes):
        ep_seed = eval_seed_base + ep * 131
        obs, _ = env.reset(seed=ep_seed)
        actor.reset_episode()
        done = False
        ep_ret = 0.0
        ep_len = 0
        ep_succ = 0.0
        while not done:
            act = actor.act(obs)
            obs, r, term, trunc, info = env.step(act)
            ep_ret += float(r)
            ep_len += 1
            if "is_success" in info:
                ep_succ = max(ep_succ, float(info["is_success"]))
            done = bool(term or trunc)
        returns.append(ep_ret)
        lengths.append(ep_len)
        if "is_success" in info:
            successes.append(ep_succ)
    env.close()
    ret_arr = np.asarray(returns, dtype=np.float64)
    res: Dict[str, float] = {
        "mean_return": float(np.mean(ret_arr)),
        "iqm_return": compute_iqm(ret_arr),
        "std_return": float(np.std(ret_arr)),
        "median_return": float(np.median(ret_arr)),
        "min_return": float(np.min(ret_arr)),
        "max_return": float(np.max(ret_arr)),
        "mean_length": float(np.mean(lengths)),
    }
    if successes:
        res["success_rate"] = float(np.mean(successes))
    return res


# ---------------------------------------------------------------------------
# Unified Hyperparameter Configuration (ONE Fixed Config Across All Tasks!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JEPATransferConfig:
    algo_name: str = "transfer_jepa_pretrained"
    # "jepa" (L2 Multi-Step JEPA + VICReg/SIGReg) | "gen" (L2 Multi-Step Obs Decoder)
    # | "simplicial_infonce" (Non-Regression L=24xV=16 Simplicial CE + Action/Trans InfoNCE + Multi-Horizon Outcome Spectrum)
    repr_mode: str = "jepa"
    use_self_context: bool = True

    # Simplicial Softmax Embedding & InfoNCE Non-Regression Hyperparameters (active in "simplicial_infonce")
    simp_groups: int = 24             # L = 24 simplices * V = 16 vertices = 384D
    simp_vertices: int = 16
    simp_logit_scale: float = 2.0
    simp_targ_temp: float = 0.65
    simp_ce_weight: float = 1.50
    simp_marg_weight: float = 1.50
    trans_infonce_temp: float = 0.12
    act_infonce_temp: float = 0.15
    trans_infonce_weight: float = 1.00
    act_infonce_weight: float = 0.75
    cf_infonce_weight: float = 0.75
    outcome_spec_weight: float = 0.75

    # Shared bf16 Split-RoPE + Self-Context Transformer Foundation Backbone
    d_model: int = 384
    n_layers: int = 4
    n_heads: int = 6          # head_dim = 64
    n_rope_heads: int = 4     # 4 local Split-RoPE kinematic heads + 2 associative Self-Context heads
    d_ff: int = 1024          # SwiGLU intermediate width
    w_layer: int = 4          # 4-layer causal receptive field L = 1 + 4*(4-1) = 13 live steps
    m_ctx: int = 4            # 4 online self-retrieved elite milestone tokens
    tok_hidden: int = 96

    # Online Self-Discovered Elite Trajectory Archive (Zero External Demos)
    elite_max_episodes: int = 16
    elite_milestones_per_ep: int = 8  # 128 candidate milestones per embodiment

    # Universal Multi-Step Latent Predictor (operates directly on f_t in R^{d_model}!)
    phys_act_dim: int = 64
    phys_task_dim: int = 32
    phys_hidden_dim: int = 384
    phys_adapter_hidden: int = 112
    phys_ensemble: int = 2
    phys_horizon: int = 3

    # VICReg + SIGReg Isotropy + Action-Steerable Counterfactual JEPA Regularization
    vicreg_std_target: float = 0.85
    vicreg_var_weight: float = 1.00
    vicreg_cov_weight: float = 0.50
    sigreg_weight: float = 0.50
    sigreg_num_proj: int = 64
    jepa_lat_weight: float = 2.00
    inv_dyn_weight: float = 0.75      # I_shared(f_t, sg(f_targ_{t+1})) -> e_act(a_t)
    cf_cycle_weight: float = 0.75     # I_shared^{sg}(sg(f_t), f_hat(f_t, a^cf)) -> sg(e_act(a^cf))
    act_bar_weight: float = 0.50      # e_act_bar(sg(f_t)) -> sg(e_act(a_t))
    act_ortho_weight: float = 0.25    # Isometric active-row semi-orthogonality on W_act
    gen_kin_weight: float = 2.50
    v_rep_grad_scale: float = 0.12  # gentle value-alignment gradient during downstream adaptation only

    # Control & Dueling Distributional Critic Trunks
    control_hidden_dim: int = 160
    duel_hidden_dim: int = 128
    num_blocks: int = 2
    phys_grad_blend: float = 0.40
    det_centerline_weight: float = 0.25
    beta_unc: float = 0.12

    # Multi-Horizon Policy-Centered SymExp Logit-Dueling Credit Assignment
    gamma: float = 0.99
    med_horizon: int = 5
    long_horizon: int = 50
    w_short: float = 0.25
    w_med: float = 0.25
    w_long: float = 0.50
    retrace_kappa: float = 1.50
    recency_tau_steps: float = 25_000.0
    optimistic_gate_floor: float = 0.75
    alive_anchor_floor: float = 0.25

    q_bins: int = 151
    q_symlog_max: float = 12.3
    q_atom_scale: float = 0.04
    rew_bins: int = 101
    rew_symlog_max: float = 10.0
    rew_atom_scale: float = 0.05
    target_smooth_eps: float = 0.04
    min_ret_scale: float = 0.05

    # Optimization & Schedule
    lr: float = 3e-4
    backbone_lr_scale: float = 0.30   # 0.3x lower LR on shared Transformer & universal dynamics core!
    alpha_lr: float = 1e-3
    tau: float = 0.005
    actor_ema_tau: float = 0.005
    max_grad_norm: float = 10.0
    batch_size_per_task: int = 192
    num_envs: int = 8
    vec_steps_per_tick: int = 2       # 16 env steps/tick -> 9,375 ticks for 150k adaptation
    iters_per_tick: int = 3           # 3 micro-batches/tick -> 28,125 updates in 150k steps (UTD = 0.1875)
    warmup_steps_per_task: int = 3_200
    recent_window_per_env: int = 3_000
    recent_batch_frac: float = 0.60
    use_cuda_graph: bool = True
    async_envs: bool = True

    # Coherent Multi-Timescale AR(1) Exploration & Dimension-Scaled Target Entropy
    ar1_rho_min: float = 0.25
    ar1_rho_max: float = 0.90
    min_expl_std: float = 0.06
    log_std_min: float = -5.0
    log_std_max: float = 0.5
    ent_base: float = -0.45
    ent_log_coef: float = -0.10
    init_alpha: float = 0.012
    obs_clip: float = 10.0
    delta_clip: float = 5.0
    eval_episodes: int = 16

    @property
    def live_len(self) -> int:
        return 1 + self.n_layers * (self.w_layer - 1)


# ---------------------------------------------------------------------------
# Core Numeric & Architectural Building Blocks
# ---------------------------------------------------------------------------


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


def l2_norm_safe(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x / (torch.linalg.vector_norm(x, dim=dim, keepdim=True) + eps)


def scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 1.0:
        return x
    if scale == 0.0:
        return x.detach()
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
        num_bins: int = 151,
        symlog_max: float = 12.3,
        atom_scale: float = 0.04,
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

    def ce_sum_tasks(self, logits: torch.Tensor, tgt_probs: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return -torch.sum(tgt_probs * log_probs, dim=-1).mean(dim=-1).sum()


class MaskedTaskLinear(nn.Module):
    """Batched multi-embodiment linear projection with active-subspace orthogonal initialization."""

    def __init__(
        self,
        in_masks: torch.Tensor,
        out_masks: torch.Tensor,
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
    """Per-embodiment input adapters + shared universal token-type & context-slot embeddings."""

    def __init__(
        self,
        obs_masks: torch.Tensor,
        act_masks: torch.Tensor,
        d_model: int = 384,
        tok_hidden: int = 96,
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

        # Embodiment-specific bias (fresh on unseen target tasks)
        self.task_emb = nn.Parameter(torch.zeros(E, 1, 1, d_model))
        # Universal token-role markers (shared & transferred across embodiments!)
        self.live_type_emb = nn.Parameter(torch.randn(1, 1, 1, d_model) * 0.02)
        self.ctx_slot_emb = nn.Parameter(torch.randn(1, 1, m_ctx, d_model) * 0.02)
        self.null_ctx_emb = nn.Parameter(torch.randn(1, 1, m_ctx, d_model) * 0.02)

    def shared_parameters(self) -> List[nn.Parameter]:
        return [self.live_type_emb, self.ctx_slot_emb, self.null_ctx_emb]

    def adapter_parameters(self) -> List[nn.Parameter]:
        sh_ids = {id(p) for p in self.shared_parameters()}
        return [p for p in self.parameters() if id(p) not in sh_ids]

    def active_numel(self) -> Tuple[int, int]:
        sh = sum(p.numel() for p in self.shared_parameters())
        pt = (
            self.live_fc1.active_numel()
            + self.live_fc2.active_numel()
            + self.ctx_fc1.active_numel()
            + self.ctx_fc2.active_numel()
            + sum(p.numel() for p in self.live_ln.parameters())
            + sum(p.numel() for p in self.ctx_ln.parameters())
            + self.task_emb.numel()
        )
        return sh, pt

    def encode_live(self, norm_o: torch.Tensor, norm_d: torch.Tensor, prev_a: torch.Tensor) -> torch.Tensor:
        x = torch.cat([norm_o, norm_d, prev_a], dim=-1)
        h = F.silu(self.live_ln(self.live_fc1(x)))
        return self.live_fc2(h) + self.task_emb + self.live_type_emb

    def encode_ctx(
        self,
        ctx_no: torch.Tensor,
        ctx_nd: torch.Tensor,
        ctx_a: torch.Tensor,
        ctx_rtg_sym: torch.Tensor,
        ctx_rank: torch.Tensor,
        ctx_valid: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([ctx_no, ctx_nd, ctx_a, ctx_rtg_sym, ctx_rank], dim=-1)
        h = F.silu(self.ctx_ln(self.ctx_fc1(x)))
        emb = self.ctx_fc2(h) + self.ctx_slot_emb
        null_e = self.null_ctx_emb.expand_as(emb)
        blended = torch.where(ctx_valid > 0.5, emb, null_e)
        return blended + self.task_emb


class SplitRoPEFoundationTransformer(nn.Module):
    """
    Shared Multi-Embodiment 4-Layer Pre-RMSNorm + Split-RoPE + SwiGLU bf16 SDPA Transformer.
    Includes explicit attention-entropy introspection for the Step-10k Representation Transfer Probe.
    """

    def __init__(
        self,
        d_model: int = 384,
        n_layers: int = 4,
        n_heads: int = 6,
        n_rope_heads: int = 4,
        d_ff: int = 1024,
        m_ctx: int = 4,
        w_layer: int = 4,
        max_live: int = 32,
        use_simplicial: bool = False,
        simp_groups: int = 24,
        simp_vertices: int = 16,
        simp_logit_scale: float = 2.0,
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
        self.use_simplicial = bool(use_simplicial)
        self.simp_groups = int(simp_groups)
        self.simp_vertices = int(simp_vertices)
        self.simp_logit_scale = float(simp_logit_scale)
        if self.use_simplicial:
            assert self.simp_groups * self.simp_vertices == self.d_model

        inv_freq = 1.0 / (
            100.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / float(self.head_dim))
        )
        freqs = torch.outer(torch.arange(max_live, dtype=torch.float32), inv_freq)
        rope_cos = torch.cat([torch.ones(m_ctx, self.head_dim // 2), freqs.cos()], dim=0)[None, None]
        rope_sin = torch.cat([torch.zeros(m_ctx, self.head_dim // 2), freqs.sin()], dim=0)[None, None]
        self.register_buffer("rope_cos", rope_cos)
        self.register_buffer("rope_sin", rope_sin)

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

    def _project_output(self, raw_out: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not self.use_simplicial:
            return sphere_norm_fixed(raw_out, self.sphere_radius), None
        logits = raw_out.view(*raw_out.shape[:-1], self.simp_groups, self.simp_vertices) * self.simp_logit_scale
        probs = F.softmax(logits, dim=-1)
        inv_v = 1.0 / float(self.simp_vertices)
        scale_v = math.sqrt(float(self.simp_vertices))
        z_simp = (scale_v * (probs - inv_v)).reshape(*raw_out.shape)
        return z_simp, logits

    def forward_with_logits(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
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
        return self._project_output(out)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        z_out, _ = self.forward_with_logits(tokens)
        return z_out

    @torch.no_grad()
    def forward_with_attention_stats(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Exact float32 evaluation pass returning representations and layer/head attention entropies."""
        B, T, D = tokens.shape
        mask = self.mask_max[:, :, :T, :T]
        x = tokens.float()
        cos = self.rope_cos[:, :, :T].float()
        sin = self.rope_sin[:, :, :T].float()
        scale = 1.0 / math.sqrt(float(self.head_dim))

        rope_ents_per_layer: List[float] = []
        ctx_ents_per_layer: List[float] = []
        rope_norm_ents_per_layer: List[float] = []
        ctx_norm_ents_per_layer: List[float] = []

        # Query positions of live causal tokens (specifically the final live token index T-1)
        q_idx = T - 1
        n_valid_rope = float(mask[0, 0, q_idx].sum().item())
        n_valid_ctx = float(mask[0, self.n_rope, q_idx].sum().item())

        for lyr in self.layers:
            h = lyr["n1"](x)
            q, k, v = lyr["qkv"](h).view(B, T, 3, self.n_heads, self.head_dim).unbind(2)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            q = torch.cat([_apply_rope(q[:, : self.n_rope], cos, sin), q[:, self.n_rope :]], dim=1)
            k = torch.cat([_apply_rope(k[:, : self.n_rope], cos, sin), k[:, self.n_rope :]], dim=1)

            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            scores = scores.masked_fill(~mask, -1e9)
            probs = F.softmax(scores, dim=-1)

            # Shannon entropy on live query positions [m_ctx : T]
            live_p = probs[:, :, self.m_ctx :, :]
            ent = -(live_p * torch.log(torch.clamp(live_p, min=1e-12))).sum(dim=-1)  # [B, H, T_live]
            # Final causal decision token entropy
            ent_last = ent[:, :, -1]  # [B, H]
            rope_e = float(ent_last[:, : self.n_rope].mean().item())
            ctx_e = float(ent_last[:, self.n_rope :].mean().item())
            rope_ents_per_layer.append(rope_e)
            ctx_ents_per_layer.append(ctx_e)
            rope_norm_ents_per_layer.append(rope_e / max(math.log(max(n_valid_rope, 2.0)), 1e-6))
            ctx_norm_ents_per_layer.append(ctx_e / max(math.log(max(n_valid_ctx, 2.0)), 1e-6))

            a = torch.matmul(probs, v)
            x = x + lyr["proj"](a.transpose(1, 2).reshape(B, T, D))
            u, g = lyr["w12"](lyr["n2"](x)).chunk(2, dim=-1)
            x = x + lyr["w3"](F.silu(g) * u)

        out, _ = self._project_output(self.out_norm(x).float())
        stats = {
            "attn_entropy_rope_nats": float(np.mean(rope_ents_per_layer)),
            "attn_entropy_ctx_nats": float(np.mean(ctx_ents_per_layer)),
            "attn_entropy_rope_norm": float(np.mean(rope_norm_ents_per_layer)),
            "attn_entropy_ctx_norm": float(np.mean(ctx_norm_ents_per_layer)),
            "attn_entropy_all_norm": float(
                0.5 * (np.mean(rope_norm_ents_per_layer) + np.mean(ctx_norm_ents_per_layer))
            ),
            "rope_entropy_by_layer": [round(v, 4) for v in rope_ents_per_layer],
            "ctx_entropy_by_layer": [round(v, 4) for v in ctx_ents_per_layer],
        }
        return out, stats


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
    def __init__(self, num_tasks: int, hidden_dim: int = 160, num_blocks: int = 2):
        super().__init__()
        self.blocks = nn.ModuleList(
            [BatchedEnsembleSimBaBlock(num_tasks, hidden_dim) for _ in range(num_blocks)]
        )
        self.out_norm = EnsembleLayerNorm(num_tasks, hidden_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)


class UniversalLatentWorldCore(nn.Module):
    """
    Action-Steerable Universal Multi-Step Latent Predictor operating DIRECTLY on the Transformer's
    universal state `z_0 = f_t in sqrt(d_model) * S^{d_model - 1}` (ZERO per-task bypass encoder!):

      1. Decomposes latent transition into Passive Drift + Zero-Centered Action-Steered Innovation:
           delta_u_t = e_act(a_t) - sg(e_act_bar(z_t))
           Delta_z(z_t, a_t) = d_passive(z_t) + G_steer(z_t, delta_u_t),   with G_steer(z_t, 0) == 0!
           z_hat_{t+1} = SphereNorm(z_t + Delta_z(z_t, a_t), sqrt(d_model))

      2. Enforces Counterfactual Action Cycle-Consistency via Shared Inverse Dynamics `I_shared`:
           I_shared(z_t, sg(z_targ_{t+1})) -> e_act(a_t)                         (real transitions)
           I_shared^{sg}(sg(z_t), z_hat_{t+1}(z_t, a^{cf})) -> sg(e_act(a^{cf})) (counterfactual actions)
         paired with active-row semi-orthogonality on `act_proj` so `e_act` is strictly isometric/non-collapsing.

      3. Controlled Pretraining Modes:
         - `repr_mode == "jepa"`: `has_decoder = False` (ZERO observation decoder parameters!), trained with
           Action-Steerable Multi-Step Latent JEPA + Counterfactual Cycle + VICReg/SIGReg + Rew/Cont.
         - `repr_mode == "gen"`:  `has_decoder = True`, trained with Multi-Step Generative Observation &
           Kinematics Reconstruction Decoders + Rew/Cont (ZERO Latent JEPA / VICReg / CF-Cycle).
    """

    def __init__(
        self,
        kin_masks: torch.Tensor,  # [E, 2 * D_O_MAX] (only used when has_decoder=True)
        act_masks: torch.Tensor,  # [E, D_A_MAX]
        d_model: int = 384,
        univ_act_dim: int = 64,
        task_emb_dim: int = 32,
        hidden_dim: int = 384,
        adapter_hidden: int = 112,
        ensemble_size: int = 2,
        num_blocks: int = 2,
        rew_bins: int = 101,
        v_bins: int = 151,
        has_decoder: bool = False,
        use_simplicial: bool = False,
        simp_groups: int = 24,
        simp_vertices: int = 16,
    ):
        super().__init__()
        E = act_masks.shape[0]
        self.num_tasks = int(E)
        self.ensemble_size = int(ensemble_size)
        self.latent_dim = int(d_model)
        self.univ_act_dim = int(univ_act_dim)
        self.hidden_dim = int(hidden_dim)
        self.sphere_radius = math.sqrt(float(d_model))
        self.has_decoder = bool(has_decoder)
        self.use_simplicial = bool(use_simplicial)
        self.simp_groups = int(simp_groups)
        self.simp_vertices = int(simp_vertices)

        ad_mask = torch.ones((E, adapter_hidden), dtype=torch.float32, device=act_masks.device)
        lat_mask = torch.ones((E, d_model), dtype=torch.float32, device=act_masks.device)
        uact_mask = torch.ones((E, univ_act_dim), dtype=torch.float32, device=act_masks.device)
        vb_mask = torch.ones((E, v_bins), dtype=torch.float32, device=act_masks.device)
        self.register_buffer("act_masks_buf", act_masks.float())

        # Isometric Per-Embodiment Action Projector e_act(a_t) in [-1, 1]^{univ_act_dim}
        self.act_proj = MaskedTaskLinear(act_masks, uact_mask, gain=1.0, use_bias=False)
        self.dyn_task_emb = nn.Parameter(torch.zeros(E, 1, task_emb_dim))

        # Shared Expected Universal Action Predictor e_act_bar(z_t) -> E[e_act(a_t) | z_t]
        self.e_act_bar_ln = nn.LayerNorm(d_model)
        self.e_act_bar_fc1 = nn.Linear(d_model, hidden_dim // 2)
        self.e_act_bar_fc2 = nn.Linear(hidden_dim // 2, univ_act_dim)
        nn.init.orthogonal_(self.e_act_bar_fc1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.e_act_bar_fc1.bias)
        nn.init.orthogonal_(self.e_act_bar_fc2.weight, gain=0.1)
        nn.init.zeros_(self.e_act_bar_fc2.bias)

        # 1. Shared Passive Drift Stream d_passive(z_t, task_emb) (strictly action-independent!)
        pas_in_dim = d_model + task_emb_dim
        self.passive_in = BatchedEnsembleLinear(ensemble_size, pas_in_dim, hidden_dim, gain=math.sqrt(2.0))
        self.passive_blocks = nn.ModuleList(
            [BatchedEnsembleSimBaBlock(ensemble_size, hidden_dim) for _ in range(num_blocks)]
        )
        self.passive_norm = EnsembleLayerNorm(ensemble_size, hidden_dim)
        self.d_passive_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, d_model, gain=0.1)

        # 2. Shared Zero-Centered Action-Steered Innovation Stream G_steer(z_t, delta_u_t)
        #    All weights along delta_u_t are strictly BIAS-FREE so G_steer(z_t, 0) === 0 identically!
        self.steer_u1_w = nn.Parameter(torch.empty(ensemble_size, univ_act_dim, hidden_dim))
        self.steer_u2_w = nn.Parameter(torch.empty(ensemble_size, hidden_dim, hidden_dim))
        self.steer_out_w = nn.Parameter(torch.empty(ensemble_size, hidden_dim, d_model))
        for m in range(ensemble_size):
            w1 = torch.empty(hidden_dim, univ_act_dim)
            w2 = torch.empty(hidden_dim, hidden_dim)
            wo = torch.empty(d_model, hidden_dim)
            nn.init.orthogonal_(w1, gain=math.sqrt(2.0))
            nn.init.orthogonal_(w2, gain=0.5)
            nn.init.orthogonal_(wo, gain=0.25)
            self.steer_u1_w.data[m].copy_(w1.t())
            self.steer_u2_w.data[m].copy_(w2.t())
            self.steer_out_w.data[m].copy_(wo.t())
        self.steer_gate1 = BatchedEnsembleLinear(ensemble_size, hidden_dim, hidden_dim, gain=0.5, init_bias=0.0)
        self.steer_gate2 = BatchedEnsembleLinear(ensemble_size, hidden_dim, hidden_dim, gain=0.5, init_bias=0.0)

        # Reward & continuation heads receive combined passive + steered hidden representation (p_hid + s_hid)
        self.rew_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, rew_bins, gain=0.01)
        self.cont_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, 1, gain=0.1, init_bias=3.0)

        # 3. Shared Universal Inverse-Dynamics Head I_shared(z_t, z_{t+1}) -> e_act(a_t)
        self.inv_ln = nn.LayerNorm(3 * d_model)
        self.inv_fc1 = nn.Linear(3 * d_model, hidden_dim)
        self.inv_fc2 = nn.Linear(hidden_dim, univ_act_dim)
        nn.init.orthogonal_(self.inv_fc1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.inv_fc1.bias)
        nn.init.orthogonal_(self.inv_fc2.weight, gain=0.5)
        nn.init.zeros_(self.inv_fc2.bias)

        # Optional generative observation/kinematics decoder (ONLY instantiated in generative pretraining!)
        if self.has_decoder:
            self.kin_dec1 = MaskedTaskLinear(lat_mask, ad_mask, gain=math.sqrt(2.0))
            self.kin_dec_ln = nn.LayerNorm(adapter_hidden)
            self.kin_dec2 = MaskedTaskLinear(ad_mask, kin_masks, gain=1.0)
        else:
            self.kin_dec1 = None
            self.kin_dec_ln = None
            self.kin_dec2 = None

        # Non-Regression Simplicial-InfoNCE + Multi-Horizon Outcome Spectrum Heads (active when use_simplicial=True)
        if self.use_simplicial:
            self.trans_q_proj = nn.Linear(d_model, 128)
            self.trans_k_proj = nn.Linear(d_model, 128)
            nn.init.orthogonal_(self.trans_q_proj.weight, gain=1.0)
            nn.init.zeros_(self.trans_q_proj.bias)
            nn.init.orthogonal_(self.trans_k_proj.weight, gain=1.0)
            nn.init.zeros_(self.trans_k_proj.bias)

            self.spec_ln = nn.LayerNorm(d_model + univ_act_dim)
            self.spec_fc = nn.Linear(d_model + univ_act_dim, hidden_dim)
            self.spec_rew5_head = nn.Linear(hidden_dim, rew_bins)
            self.spec_rew50_head = nn.Linear(hidden_dim, v_bins)
            self.spec_alive_head = nn.Linear(hidden_dim, 2)
            nn.init.orthogonal_(self.spec_fc.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(self.spec_fc.bias)
            nn.init.orthogonal_(self.spec_rew5_head.weight, gain=0.01)
            nn.init.zeros_(self.spec_rew5_head.bias)
            nn.init.orthogonal_(self.spec_rew50_head.weight, gain=0.01)
            nn.init.zeros_(self.spec_rew50_head.bias)
            nn.init.orthogonal_(self.spec_alive_head.weight, gain=0.1)
            nn.init.constant_(self.spec_alive_head.bias, 2.5)
        else:
            self.trans_q_proj = None
            self.trans_k_proj = None
            self.spec_ln = None
            self.spec_fc = None
            self.spec_rew5_head = None
            self.spec_rew50_head = None
            self.spec_alive_head = None

        # Per-task latent value & policy-mirror rollout heads
        self.v_lat_in1 = BatchedEnsembleLinear(E, d_model, adapter_hidden, gain=math.sqrt(2.0))
        self.v_lat_trunk1 = BatchedTaskSimBaTrunk(E, hidden_dim=adapter_hidden, num_blocks=1)
        self.v_lat_head1 = MaskedTaskLinear(ad_mask, vb_mask, gain=0.01)
        self.v_lat_in2 = BatchedEnsembleLinear(E, d_model, adapter_hidden, gain=math.sqrt(2.0))
        self.v_lat_trunk2 = BatchedTaskSimBaTrunk(E, hidden_dim=adapter_hidden, num_blocks=1)
        self.v_lat_head2 = MaskedTaskLinear(ad_mask, vb_mask, gain=0.01)

        self.pi_mir1 = MaskedTaskLinear(lat_mask, ad_mask, gain=math.sqrt(2.0))
        self.pi_mir_ln = nn.LayerNorm(adapter_hidden)
        self.pi_mir2 = MaskedTaskLinear(ad_mask, act_masks, gain=0.02)

    def shared_dynamics_modules(self) -> nn.ModuleDict:
        base = {
            "e_act_bar_ln": self.e_act_bar_ln,
            "e_act_bar_fc1": self.e_act_bar_fc1,
            "e_act_bar_fc2": self.e_act_bar_fc2,
            "passive_in": self.passive_in,
            "passive_blocks": self.passive_blocks,
            "passive_norm": self.passive_norm,
            "d_passive_head": self.d_passive_head,
            "steer_gate1": self.steer_gate1,
            "steer_gate2": self.steer_gate2,
            "rew_head": self.rew_head,
            "cont_head": self.cont_head,
            "inv_ln": self.inv_ln,
            "inv_fc1": self.inv_fc1,
            "inv_fc2": self.inv_fc2,
        }
        if self.use_simplicial:
            assert self.trans_q_proj is not None and self.trans_k_proj is not None
            assert self.spec_ln is not None and self.spec_fc is not None
            assert self.spec_rew5_head is not None and self.spec_rew50_head is not None and self.spec_alive_head is not None
            base.update(
                {
                    "trans_q_proj": self.trans_q_proj,
                    "trans_k_proj": self.trans_k_proj,
                    "spec_ln": self.spec_ln,
                    "spec_fc": self.spec_fc,
                    "spec_rew5_head": self.spec_rew5_head,
                    "spec_rew50_head": self.spec_rew50_head,
                    "spec_alive_head": self.spec_alive_head,
                }
            )
        return nn.ModuleDict(base)

    def shared_extra_tensors(self) -> Dict[str, torch.Tensor]:
        return {
            "steer_u1_w": self.steer_u1_w,
            "steer_u2_w": self.steer_u2_w,
            "steer_out_w": self.steer_out_w,
        }

    def shared_parameters(self) -> List[nn.Parameter]:
        mods = list(self.shared_dynamics_modules().values())
        return [p for m in mods for p in m.parameters()] + [
            self.steer_u1_w,
            self.steer_u2_w,
            self.steer_out_w,
        ]

    def adapter_parameters(self) -> List[nn.Parameter]:
        sh_ids = {id(p) for p in self.shared_parameters()}
        return [p for p in self.parameters() if id(p) not in sh_ids]

    def active_numel(self) -> Tuple[int, int]:
        masked_mods = [self.act_proj, self.v_lat_head1, self.v_lat_head2, self.pi_mir1, self.pi_mir2]
        if self.has_decoder and self.kin_dec1 is not None and self.kin_dec2 is not None:
            masked_mods.extend([self.kin_dec1, self.kin_dec2])
        masked_ids = {id(p) for m in masked_mods for p in m.parameters()}
        sh_params = self.shared_parameters()
        sh_ids = {id(p) for p in sh_params}
        sh = sum(p.numel() for p in sh_params)
        pt = sum(m.active_numel() for m in masked_mods)
        for p in self.parameters():
            if id(p) not in masked_ids and id(p) not in sh_ids:
                pt += p.numel()
        return sh, pt

    def embed_action(self, a: torch.Tensor) -> torch.Tensor:
        """a: [E, ..., D_A] -> e_act(a) in [-1, 1]^{univ_act_dim}."""
        return torch.tanh(self.act_proj(a))

    def predict_expected_action_emb(self, z: torch.Tensor) -> torch.Tensor:
        """z: [..., D_lat] -> e_act_bar(z) in [-1, 1]^{univ_act_dim}."""
        h = F.silu(self.e_act_bar_fc1(self.e_act_bar_ln(z)))
        return torch.tanh(self.e_act_bar_fc2(h))

    def action_proj_orthogonality_loss(self) -> torch.Tensor:
        """Enforces active-row semi-orthogonality W_e W_e^T = I_{d_a} so e_act(a) never collapses."""
        w = self.act_proj.weight * self.act_proj.w_mask  # [E, D_A, D_U]
        gram = torch.bmm(w, w.transpose(1, 2))           # [E, D_A, D_A]
        am = self.act_masks_buf
        row_pair_mask = am.unsqueeze(-1) * am.unsqueeze(1)
        eye = torch.eye(w.shape[1], device=w.device, dtype=torch.float32).unsqueeze(0) * row_pair_mask
        err_sq = ((gram - eye) * row_pair_mask).pow(2).sum(dim=(1, 2))
        denom = torch.clamp(row_pair_mask.sum(dim=(1, 2)), min=1.0)
        return (err_sq / denom).sum()

    def predict_inverse_raw(self, z_t: torch.Tensor, z_tp1: torch.Tensor) -> torch.Tensor:
        dz = z_tp1 - z_t
        feat = torch.cat([z_t, dz, (z_t * dz) / self.sphere_radius], dim=-1)
        h = F.silu(self.inv_fc1(self.inv_ln(feat)))
        return self.inv_fc2(h)

    def predict_inverse_raw_detached_weights(self, z_t: torch.Tensor, z_tp1: torch.Tensor) -> torch.Tensor:
        dz = z_tp1 - z_t
        feat = torch.cat([z_t, dz, (z_t * dz) / self.sphere_radius], dim=-1)
        normed = F.layer_norm(
            feat, (feat.shape[-1],), self.inv_ln.weight.detach(), self.inv_ln.bias.detach()
        )
        h = F.silu(F.linear(normed, self.inv_fc1.weight.detach(), self.inv_fc1.bias.detach()))
        return F.linear(h, self.inv_fc2.weight.detach(), self.inv_fc2.bias.detach())

    def predict_inverse_action_emb(self, z_t: torch.Tensor, z_tp1: torch.Tensor) -> torch.Tensor:
        """Shared universal inverse dynamics I_shared(z_t, z_{t+1}) -> e_act(a_t)."""
        return torch.tanh(self.predict_inverse_raw(z_t, z_tp1))

    def predict_inverse_action_emb_detached_weights(self, z_t: torch.Tensor, z_tp1: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.predict_inverse_raw_detached_weights(z_t, z_tp1))

    def predict_outcome_spectrum(
        self, z_0: torch.Tensor, a_0: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Categorical Multi-Horizon Outcome Spectrum (H = 5, 50 rewards & survival) on simplicial state."""
        assert self.use_simplicial and self.spec_ln is not None and self.spec_fc is not None
        assert self.spec_rew5_head is not None and self.spec_rew50_head is not None and self.spec_alive_head is not None
        u_0 = self.embed_action(a_0)
        h = F.silu(self.spec_fc(self.spec_ln(torch.cat([z_0, u_0], dim=-1))))
        return self.spec_rew5_head(h), self.spec_rew50_head(h), self.spec_alive_head(h)

    def step_with_components(
        self,
        z: torch.Tensor,
        a: Optional[torch.Tensor] = None,
        zero_innovation: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        z: [M, E, N, D_lat], a: [M, E, N, D_A] (ignored if zero_innovation=True).
        Returns `(z_next, r_logits, c_logits, d_passive, g_steer)` with exact G_steer(z, 0) === 0.
        """
        M, E, N, D_lat = z.shape
        te = self.dyn_task_emb.unsqueeze(0).expand(M, E, N, -1)
        pas_inp = torch.cat([z, te], dim=-1).reshape(M, E * N, -1)

        p_hid = self.passive_in(pas_inp)
        for blk in self.passive_blocks:
            p_hid = blk(p_hid)
        p_hid = self.passive_norm(p_hid)
        d_passive = self.d_passive_head(p_hid)  # [M, E*N, D_lat]

        if zero_innovation or a is None:
            s_hid = torch.zeros_like(p_hid)
            g_steer = torch.zeros_like(d_passive)
        else:
            a_emn = a.permute(1, 0, 2, 3).reshape(E, M * N, -1)
            u_act = self.embed_action(a_emn).reshape(E, M, N, -1).permute(1, 0, 2, 3)  # [M, E, N, D_U]
            with torch.no_grad():
                u_bar = self.predict_expected_action_emb(z.detach())                   # [M, E, N, D_U]
            delta_u = (u_act - u_bar).reshape(M, E * N, -1)                            # [M, E*N, D_U]

            # Bias-free state-gated action steering: delta_u == 0 => s1 == 0 => s_hid == 0 => g_steer == 0!
            u1 = torch.bmm(delta_u, self.steer_u1_w)                                   # [M, E*N, H]
            gate1 = 1.0 + torch.tanh(self.steer_gate1(p_hid))
            s1 = gate1 * u1
            gate2 = torch.sigmoid(self.steer_gate2(p_hid))
            s_nl = torch.bmm(F.silu(s1 * gate2), self.steer_u2_w)                      # [M, E*N, H]
            s_hid = s1 + s_nl
            g_steer = torch.bmm(s_hid, self.steer_out_w)                               # [M, E*N, D_lat]

        comb_hid = p_hid + s_hid
        z_flat = z.reshape(M, E * N, D_lat)
        if self.use_simplicial:
            inv_v = 1.0 / float(self.simp_vertices)
            scale_v = math.sqrt(float(self.simp_vertices))
            p_cur = torch.clamp(z_flat / scale_v + inv_v, min=1e-6, max=1.0).view(
                M, E * N, self.simp_groups, self.simp_vertices
            )
            delta_logits = (d_passive + g_steer).view(M, E * N, self.simp_groups, self.simp_vertices)
            next_logits = torch.clamp(torch.log(p_cur) + delta_logits, -12.0, 12.0)
            p_next = F.softmax(next_logits, dim=-1)
            z_next = (scale_v * (p_next - inv_v)).reshape(M, E, N, D_lat)
        else:
            z_next = sphere_norm_fixed(z_flat + d_passive + g_steer, self.sphere_radius).reshape(M, E, N, D_lat)
        r_logits = self.rew_head(comb_hid).reshape(M, E, N, -1)
        c_logits = self.cont_head(comb_hid).squeeze(-1).reshape(M, E, N)
        return (
            z_next,
            r_logits,
            c_logits,
            d_passive.reshape(M, E, N, D_lat),
            g_steer.reshape(M, E, N, D_lat),
        )

    def step(self, z: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_next, r_logits, c_logits, _, _ = self.step_with_components(z, a, zero_innovation=False)
        return z_next, r_logits, c_logits

    def decode_kinematics(self, z: torch.Tensor) -> torch.Tensor:
        assert self.has_decoder and self.kin_dec1 is not None and self.kin_dec_ln is not None and self.kin_dec2 is not None
        if z.ndim == 3:
            return self.kin_dec2(F.silu(self.kin_dec_ln(self.kin_dec1(z))))
        M, E, N, D_lat = z.shape
        ze = z.permute(1, 0, 2, 3).reshape(E, M * N, D_lat)
        ke = self.kin_dec2(F.silu(self.kin_dec_ln(self.kin_dec1(ze))))
        return ke.reshape(E, M, N, -1).permute(1, 0, 2, 3)

    def predict_value_logits(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if z.ndim == 3:
            u1 = self.v_lat_head1(self.v_lat_trunk1(self.v_lat_in1(z)))
            u2 = self.v_lat_head2(self.v_lat_trunk2(self.v_lat_in2(z)))
            return u1, u2
        M, E, N, D_lat = z.shape
        ze = z.permute(1, 0, 2, 3).reshape(E, M * N, D_lat)
        u1 = self.v_lat_head1(self.v_lat_trunk1(self.v_lat_in1(ze))).reshape(E, M, N, -1).permute(1, 0, 2, 3)
        u2 = self.v_lat_head2(self.v_lat_trunk2(self.v_lat_in2(ze))).reshape(E, M, N, -1).permute(1, 0, 2, 3)
        return u1, u2

    def conservative_latent_value(self, z: torch.Tensor, q_dist: ScaledExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.predict_value_logits(z)
        v1 = q_dist.decode(l1)
        v2 = q_dist.decode(l2)
        return 0.75 * torch.minimum(v1, v2) + 0.25 * 0.5 * (v1 + v2)

    def predict_mirror_action(self, z: torch.Tensor, act_masks: torch.Tensor) -> torch.Tensor:
        if z.ndim == 3:
            raw = self.pi_mir2(F.silu(self.pi_mir_ln(self.pi_mir1(z))))
            return torch.tanh(raw) * act_masks.unsqueeze(1)
        M, E, N, D_lat = z.shape
        ze = z.permute(1, 0, 2, 3).reshape(E, M * N, D_lat)
        raw = self.pi_mir2(F.silu(self.pi_mir_ln(self.pi_mir1(ze))))
        out = torch.tanh(raw) * act_masks.unsqueeze(1)
        return out.reshape(E, M, N, -1).permute(1, 0, 2, 3)


def compute_vicreg_sigreg_isotropy(
    f_state: torch.Tensor,           # [E, B, D] on sqrt(D) hypersphere
    eye_d: torch.Tensor,             # [1, D, D]
    sigreg_omegas: torch.Tensor,     # [1, 1, 1, M_freq]
    sigreg_target_cf: torch.Tensor,  # [1, 1, M_freq] = exp(-0.5 * omega^2)
    std_target: float = 0.85,
    num_proj: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Per-embodiment Batch VICReg (Variance Hinge + Off-Diagonal Covariance) + Epps-Pulley SIGReg
    (Sketched Isotropic Gaussian Characteristic-Function Regularization).
    Returns task-summed `(var_loss_sum, cov_loss_sum, sigreg_loss_sum)` in float32.
    """
    E, B, D = f_state.shape
    f32 = f_state.float()
    centered = f32 - f32.mean(dim=1, keepdim=True)  # [E, B, D]

    # 1. VICReg Variance Hinge per coordinate within each task
    std = torch.sqrt(centered.var(dim=1, unbiased=False) + 1e-4)  # [E, D]
    var_loss_sum = F.relu(float(std_target) - std).mean(dim=-1).sum()

    # 2. VICReg Off-Diagonal Covariance Decorrelation within each task
    cov = torch.bmm(centered.transpose(1, 2), centered) / float(max(B - 1, 1))  # [E, D, D]
    cov_off = cov * (1.0 - eye_d)
    cov_loss_sum = (cov_off.pow(2).sum(dim=(1, 2)) / float(D * (D - 1))).sum()

    # 3. SIGReg (Sketched Isotropic Gaussian Regularizer via 1D random projections & characteristic function)
    rand_dirs = l2_norm_safe(torch.randn((E, D, num_proj), device=f32.device, dtype=torch.float32), dim=1)
    proj = torch.bmm(centered, rand_dirs)  # [E, B, P]
    proj_std = proj / torch.sqrt(proj.var(dim=1, keepdim=True, unbiased=False) + 1e-4)
    angles = proj_std.unsqueeze(-1) * sigreg_omegas  # [E, B, P, M_freq]
    cf_real = torch.cos(angles).mean(dim=1)          # [E, P, M_freq]
    cf_imag = torch.sin(angles).mean(dim=1)          # [E, P, M_freq]
    ep_err = sigreg_target_cf * ((cf_real - sigreg_target_cf).pow(2) + cf_imag.pow(2))
    sigreg_loss_sum = ep_err.mean(dim=(1, 2)).sum()

    return var_loss_sum, cov_loss_sum, sigreg_loss_sum


class BalancedDuelingDistributionalCritic(nn.Module):
    """
    Twin Policy-Centered SymExp Logit-Dueling Distributional Critic with 1:1 LayerNorm-balanced
    kinematic + Foundation Transformer (`f_t`) fusion so pretrained temporal representations have
    full O(1) signal-to-noise ratio from step 0 across 8D up to 348D embodiments.
    """

    def __init__(
        self,
        pd_masks: torch.Tensor,
        act_masks: torch.Tensor,
        d_model: int = 384,
        hidden_dim: int = 128,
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
        self.v_kin_ln = EnsembleLayerNorm(2 * E, hidden_dim)
        self.v_f_in = BatchedEnsembleLinear(2 * E, d_model, hidden_dim, gain=math.sqrt(2.0))
        self.v_f_ln = EnsembleLayerNorm(2 * E, hidden_dim)
        self.v_trunk = BatchedTaskSimBaTrunk(2 * E, hidden_dim=hidden_dim, num_blocks=1)
        self.v_head = MaskedTaskLinear(hid_mask_2e, qb_mask_2e, gain=0.01, init_bias=0.0)

        self.a_kin_in = MaskedTaskLinear(pda_masks_2e, hid_mask_2e, gain=math.sqrt(2.0))
        self.a_kin_ln = EnsembleLayerNorm(2 * E, hidden_dim)
        self.a_f_in = BatchedEnsembleLinear(2 * E, d_model, hidden_dim, gain=math.sqrt(2.0))
        self.a_f_ln = EnsembleLayerNorm(2 * E, hidden_dim)
        self.a_trunk = BatchedTaskSimBaTrunk(2 * E, hidden_dim=hidden_dim, num_blocks=num_blocks)
        self.a_head = MaskedTaskLinear(hid_mask_2e, qb_mask_2e, gain=0.01, init_bias=0.0)

    def active_numel(self) -> int:
        masked_mods = [self.v_kin_in, self.v_head, self.a_kin_in, self.a_head]
        masked_ids = {id(p) for m in masked_mods for p in m.parameters()}
        tot = sum(m.active_numel() for m in masked_mods)
        for p in self.parameters():
            if id(p) not in masked_ids:
                tot += p.numel()
        return tot

    def forward_v_logits(self, pd_kin: torch.Tensor, f_ctrl: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pd_2e = torch.cat([pd_kin, pd_kin], dim=0)
        f_2e = torch.cat([f_ctrl, f_ctrl], dim=0)
        h = 0.7071 * (self.v_kin_ln(self.v_kin_in(pd_2e)) + self.v_f_ln(self.v_f_in(f_2e)))
        v_2e = self.v_head(self.v_trunk(h))
        return v_2e[: self.num_tasks], v_2e[self.num_tasks :]

    def forward_adv_logits(
        self, pd_kin: torch.Tensor, f_ctrl: torch.Tensor, a: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pda = torch.cat([pd_kin, a], dim=-1)
        pda_2e = torch.cat([pda, pda], dim=0)
        f_2e = torch.cat([f_ctrl, f_ctrl], dim=0)
        h = 0.7071 * (self.a_kin_ln(self.a_kin_in(pda_2e)) + self.a_f_ln(self.a_f_in(f_2e)))
        a_2e = self.a_head(self.a_trunk(h))
        return a_2e[: self.num_tasks], a_2e[self.num_tasks :]

    def forward_dueling_q_logits(
        self,
        pd_kin: torch.Tensor,
        f_ctrl: torch.Tensor,
        a_beh: torch.Tensor,
        a_ref_stoch: torch.Tensor,
        a_ref_det: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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


class BalancedLocallyLinearActor(nn.Module):
    """Locally-Linear PD/Queue Feedback + 1:1 LayerNorm-Balanced Foundation Context SimBa Residual Policy."""

    def __init__(
        self,
        pd_masks: torch.Tensor,
        act_masks: torch.Tensor,
        act_dims: torch.Tensor,
        d_model: int = 384,
        hidden_dim: int = 160,
        num_blocks: int = 2,
        log_std_min: float = -5.0,
        log_std_max: float = 0.5,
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
        self.kin_ln = EnsembleLayerNorm(E, hidden_dim)
        self.f_in = BatchedEnsembleLinear(E, d_model, hidden_dim, gain=math.sqrt(2.0))
        self.f_ln = EnsembleLayerNorm(E, hidden_dim)
        self.trunk = BatchedTaskSimBaTrunk(E, hidden_dim=hidden_dim, num_blocks=num_blocks)
        self.fc_res_mean = MaskedTaskLinear(hid_mask, act_masks, gain=0.01)
        self.fc_log_std = MaskedTaskLinear(hid_mask, act_masks, gain=0.01, init_bias=-0.4)

    def active_numel(self) -> int:
        masked_mods = [self.fc_pd, self.kin_in, self.fc_res_mean, self.fc_log_std]
        masked_ids = {id(p) for m in masked_mods for p in m.parameters()}
        tot = sum(m.active_numel() for m in masked_mods)
        for p in self.parameters():
            if id(p) not in masked_ids:
                tot += p.numel()
        return tot

    def forward(self, pd_kin: torch.Tensor, f_ctrl: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_in = 0.7071 * (self.kin_ln(self.kin_in(pd_kin)) + self.f_ln(self.f_in(f_ctrl)))
        h = self.trunk(h_in)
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


# ---------------------------------------------------------------------------
# Online Self-Context Frontier Archive & GPU Trajectory Buffer
# ---------------------------------------------------------------------------


class SelfContextEliteArchive:
    """GPU-resident Online Self-Discovered Top-Episode Frontier Archive (zero external demos)."""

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
        query_no: torch.Tensor,
        query_nd: torch.Tensor,
        obs_mean_gpu: torch.Tensor,
        obs_inv_std_gpu: torch.Tensor,
        delta_inv_rms_gpu: torch.Tensor,
        obs_masks_gpu: torch.Tensor,
        obs_clip: float,
        delta_clip: float,
        use_self_context: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        E, B, _ = query_no.shape
        omask = obs_masks_gpu if obs_masks_gpu.ndim == 3 else obs_masks_gpu.unsqueeze(1)
        arch_no = torch.clamp((self.raw_obs - obs_mean_gpu) * obs_inv_std_gpu, -obs_clip, obs_clip) * omask
        arch_nd = torch.clamp(self.raw_delta * delta_inv_rms_gpu, -delta_clip, delta_clip) * omask

        q_vec = l2_norm_safe(torch.cat([query_no, 0.5 * query_nd], dim=-1), dim=-1)
        k_vec = l2_norm_safe(torch.cat([arch_no, 0.5 * arch_nd], dim=-1), dim=-1)
        cos_sim = torch.bmm(q_vec, k_vec.transpose(1, 2))

        score = cos_sim + 0.25 * self.rank_score.unsqueeze(1) + 0.15 * self.rtg_z.unsqueeze(1)
        valid_m = self.valid.unsqueeze(1) > 0.5
        masked_score = torch.where(valid_m, score, torch.full_like(score, -1e4))

        attn_w = F.softmax(masked_score.unsqueeze(2) * self.inv_taus, dim=-1)
        w_flat = attn_w.reshape(E, B * self.m_ctx, self.S_tot)
        arch_feat = torch.cat(
            [arch_no, arch_nd, self.act, symlog(self.rtg).unsqueeze(-1), self.rank_score.unsqueeze(-1)],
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
    """CUDAGraph-safe GPU Trajectory Buffer across E embodiments."""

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
        boot_obs = torch.cat([obs_prev, obs_final], dim=2)

        raw_prev_slots = last_q[:, :, None] + offs_prev[None, None, :]
        prev_valid = raw_prev_slots >= s[:, :, None]
        clamped_prev = torch.maximum(raw_prev_slots, s[:, :, None])
        boot_prev_act = torch.where(prev_valid.unsqueeze(-1), self.act[te, ee, clamped_prev], self.zero_act)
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
        t_rec = torch.minimum((self.rec_lo_f64_gpu + u_rec * self.rec_span_f64_gpu).long(), self.max_ptr_gpu)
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
        seq_obs = torch.cat([obs_hist_part, obs_fut_part], dim=2)

        offs_prev = self._get_arange(-L_live, K_seq)
        q_prev_raw = t_idx[:, :, None] + offs_prev[None, None, :]
        prev_valid = (q_prev_raw >= s[:, :, None]) & (q_prev_raw <= e[:, :, None])
        q_prev = torch.clamp(q_prev_raw, s[:, :, None], e[:, :, None])
        seq_prev_act = torch.where(prev_valid.unsqueeze(-1), self.act[te, ee, q_prev], self.zero_act)

        valid_phys = valid_seq[:, :, :K_phys]
        q_fut_phys = q_fut[:, :, :K_phys]
        fut_rew = torch.where(valid_phys > 0.5, self.rew[te, ee, q_fut_phys], 0.0)
        fut_term = torch.where(valid_phys > 0.5, self.term[te, ee, q_fut_phys], 0.0)

        r_1 = fut_rew[:, :, 0]
        disc_1 = self.gamma * (1.0 - fut_term[:, :, 0])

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


# ---------------------------------------------------------------------------
# CUDAGraph Deterministic Evaluator & Rollout Actor Runner
# ---------------------------------------------------------------------------


class TransferCUDAGraphEvalRunner:
    """CUDAGraph-accelerated B=1 deterministic EvalActor across all E tasks."""

    def __init__(
        self,
        num_tasks: int,
        obs_dims: List[int],
        act_dims: List[int],
        max_obs_dim: int,
        max_act_dim: int,
        live_len: int,
        use_self_context: bool,
        obs_clip: float,
        delta_clip: float,
        obs_mean_gpu: torch.Tensor,
        obs_inv_std_gpu: torch.Tensor,
        delta_inv_rms_gpu: torch.Tensor,
        obs_masks_gpu: torch.Tensor,
        tokenizer: MultiEmbodimentTokenizer,
        backbone: SplitRoPEFoundationTransformer,
        actor_ema: BalancedLocallyLinearActor,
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
            torch.clamp(self.archive.raw_delta[sl] * self.delta_inv_rms_gpu[sl], -self.delta_clip, self.delta_clip)
            * omask_2d
        )
        q_vec = l2_norm_safe(torch.cat([no_cur, 0.5 * nd_cur], dim=-1), dim=-1)
        k_vec = l2_norm_safe(torch.cat([arch_no, 0.5 * arch_nd], dim=-1), dim=-1)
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
        pooled = torch.bmm(attn_w, arch_feat).unsqueeze(1)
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

        x_ctx = torch.cat([ctx_no, ctx_nd, ctx_a, ctx_rtg, ctx_rank], dim=-1).reshape(1, self.archive.m_ctx, -1)
        w_c1 = self.tokenizer.ctx_fc1.weight[sl] * self.tokenizer.ctx_fc1.w_mask[sl]
        b_c1 = self.tokenizer.ctx_fc1.bias[sl] * self.tokenizer.ctx_fc1.b_mask[sl]
        h_ctx = F.silu(self.tokenizer.ctx_ln(torch.baddbmm(b_c1, x_ctx, w_c1)))
        w_c2 = self.tokenizer.ctx_fc2.weight[sl] * self.tokenizer.ctx_fc2.w_mask[sl]
        b_c2 = self.tokenizer.ctx_fc2.bias[sl] * self.tokenizer.ctx_fc2.b_mask[sl]
        emb_ctx = torch.baddbmm(b_c2, h_ctx, w_c2).unsqueeze(1) + self.tokenizer.ctx_slot_emb
        ctx_toks = (
            torch.where(ctx_val > 0.5, emb_ctx, self.tokenizer.null_ctx_emb.expand_as(emb_ctx))
            + self.tokenizer.task_emb[sl]
        )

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
        f_ctrl = self.backbone(all_toks)[:, -1].unsqueeze(1)  # [1, 1, d_model] on sqrt(d_model) sphere
        pd_cur = torch.cat([no_cur, nd_cur, aw_cur[:, :, -1], aw_cur[:, :, -2]], dim=-1)

        w_kin = self.actor_ema.kin_in.weight[sl] * self.actor_ema.kin_in.w_mask[sl]
        b_kin = self.actor_ema.kin_in.bias[sl] * self.actor_ema.kin_in.b_mask[sl]
        kin_raw = torch.baddbmm(b_kin, pd_cur, w_kin)
        kin_n = (
            F.layer_norm(kin_raw, (self.actor_ema.kin_ln.dim,)) * self.actor_ema.kin_ln.weight[sl]
            + self.actor_ema.kin_ln.bias[sl]
        )
        f_raw = torch.baddbmm(self.actor_ema.f_in.bias[sl], f_ctrl, self.actor_ema.f_in.weight[sl])
        f_n = (
            F.layer_norm(f_raw, (self.actor_ema.f_ln.dim,)) * self.actor_ema.f_ln.weight[sl]
            + self.actor_ema.f_ln.bias[sl]
        )
        h_a = 0.7071 * (kin_n + f_n)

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
        mean = (torch.baddbmm(b_pd, pd_cur, w_pd) + torch.baddbmm(b_rm, h_a, w_rm)) * self.actor_ema.act_masks[
            sl
        ].unsqueeze(1)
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


# ---------------------------------------------------------------------------
# Checkpoint Serialization Helpers for Clean Foundation Pretrain -> Transfer
# ---------------------------------------------------------------------------


def save_foundation_checkpoint(
    ckpt_path: Path,
    cfg: JEPATransferConfig,
    seed: int,
    source_tasks: Sequence[str],
    backbone: SplitRoPEFoundationTransformer,
    tokenizer: MultiEmbodimentTokenizer,
    world_core: UniversalLatentWorldCore,
    backbone_targ: SplitRoPEFoundationTransformer,
    world_targ: UniversalLatentWorldCore,
    pretrain_metrics: Dict[str, Any],
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "repr_mode": cfg.repr_mode,
        "seed": int(seed),
        "source_tasks": list(source_tasks),
        "config": asdict(cfg),
        "backbone": backbone.state_dict(),
        "backbone_targ": backbone_targ.state_dict(),
        "tokenizer_universal": {
            "live_type_emb": tokenizer.live_type_emb.detach().cpu(),
            "ctx_slot_emb": tokenizer.ctx_slot_emb.detach().cpu(),
            "null_ctx_emb": tokenizer.null_ctx_emb.detach().cpu(),
        },
        "world_shared_dynamics": world_core.shared_dynamics_modules().state_dict(),
        "world_shared_extra": {k: v.detach().cpu() for k, v in world_core.shared_extra_tensors().items()},
        "world_targ_shared_dynamics": world_targ.shared_dynamics_modules().state_dict(),
        "world_targ_shared_extra": {k: v.detach().cpu() for k, v in world_targ.shared_extra_tensors().items()},
        "pretrain_metrics": pretrain_metrics,
    }
    torch.save(payload, ckpt_path)


def load_foundation_into_target_models(
    ckpt_path: Path,
    backbone: SplitRoPEFoundationTransformer,
    backbone_targ: SplitRoPEFoundationTransformer,
    tokenizer: MultiEmbodimentTokenizer,
    tokenizer_targ: MultiEmbodimentTokenizer,
    world_core: UniversalLatentWorldCore,
    world_targ: UniversalLatentWorldCore,
    device: torch.device,
) -> Dict[str, Any]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    backbone.load_state_dict(payload["backbone"], strict=True)
    backbone_targ.load_state_dict(payload["backbone_targ"], strict=True)

    uni_tok = payload["tokenizer_universal"]
    with torch.no_grad():
        for tok_m in (tokenizer, tokenizer_targ):
            tok_m.live_type_emb.copy_(uni_tok["live_type_emb"].to(device))
            tok_m.ctx_slot_emb.copy_(uni_tok["ctx_slot_emb"].to(device))
            tok_m.null_ctx_emb.copy_(uni_tok["null_ctx_emb"].to(device))

    world_core.shared_dynamics_modules().load_state_dict(payload["world_shared_dynamics"], strict=True)
    world_targ.shared_dynamics_modules().load_state_dict(payload["world_targ_shared_dynamics"], strict=True)
    with torch.no_grad():
        for k, p in world_core.shared_extra_tensors().items():
            p.copy_(payload["world_shared_extra"][k].to(device))
        for k, p in world_targ.shared_extra_tensors().items():
            p.copy_(payload["world_targ_shared_extra"][k].to(device))
    return payload


# ---------------------------------------------------------------------------
# Unified Multi-Task Pretraining & Single-Task Unseen Adaptation Engine
# ---------------------------------------------------------------------------


def run_foundation_training(
    task_ids: Sequence[str],
    budget_per_task: int,
    eval_interval_per_task: int,
    seed: int = 0,
    cfg: JEPATransferConfig = JEPATransferConfig(),
    pretrained_ckpt_path: Optional[Path] = None,
    save_ckpt_path: Optional[Path] = None,
    is_target_adaptation: bool = False,
    smoke_steps_per_task: Optional[int] = None,
    save_result: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    Unified CUDAGraph + AsyncVectorEnv engine for:
      - Stage 1: 8-Source-Task Foundation Pretraining (`repr_mode="jepa"` vs `repr_mode="gen"`, 250k steps/task)
      - Stage 3: Unseen Target-Task Online Adaptation (`transfer_jepa_pretrained`, `transfer_gen_pretrained`,
                 `transfer_scratch_transformer`, 150k steps/task)
    """
    tasks = list(task_ids)
    assert len(tasks) >= 1
    assert cfg.repr_mode in ("jepa", "gen", "simplicial_infonce"), f"Invalid repr_mode={cfg.repr_mode}"
    is_simp_mode = cfg.repr_mode == "simplicial_infonce"

    E = len(tasks)
    N_envs = int(cfg.num_envs)
    L_live = int(cfg.live_len)
    K_phys = int(cfg.phys_horizon)
    K_seq = max(K_phys, int(cfg.med_horizon))
    M_ens = int(cfg.phys_ensemble)
    B_e = int(cfg.batch_size_per_task)
    vec_steps = int(cfg.vec_steps_per_tick)
    step_per_tick = N_envs * vec_steps

    if smoke_steps_per_task is not None:
        eff_budget = int(smoke_steps_per_task)
        eff_eval_interval = int(smoke_steps_per_task)
    else:
        eff_budget = int(budget_per_task)
        eff_eval_interval = int(eval_interval_per_task)

    assert eff_budget % step_per_tick == 0, (
        f"Budget {eff_budget} must be divisible by num_envs*vec_steps_per_tick ({step_per_tick})"
    )
    assert eff_eval_interval % N_envs == 0, (
        f"Eval interval {eff_eval_interval} must be divisible by num_envs ({N_envs})"
    )
    macro_ticks = eff_budget // step_per_tick
    warmup_ticks = max(1, int(round(cfg.warmup_steps_per_task / float(step_per_tick))))
    if smoke_steps_per_task is not None:
        warmup_ticks = min(warmup_ticks, max(1, macro_ticks // 4))

    # 1. Spawn vectorized environments BEFORE CUDA initialization to keep forkserver workers lightweight
    vec_envs: List[gym.vector.VectorEnv] = []
    obs_dims: List[int] = []
    act_dims: List[int] = []
    for e, tid in enumerate(tasks):
        fns = [
            _PicklableEnvFactory(tid, seed=seed * 10_000 + e * 101 + 1 + i * 997)
            for i in range(N_envs)
        ]
        if cfg.async_envs and N_envs > 1:
            venv = gym.vector.AsyncVectorEnv(
                fns,
                context="forkserver",
                autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
            )
        else:
            venv = gym.vector.SyncVectorEnv(
                fns,
                autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
            )
        vec_envs.append(venv)
        obs_dims.append(int(venv.single_observation_space.shape[0]))
        act_dims.append(int(venv.single_action_space.shape[0]))

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    set_global_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph = bool(cfg.use_cuda_graph and device.type == "cuda")

    D_O_MAX = max(obs_dims)
    D_A_MAX = max(act_dims)

    obs_masks_np = np.zeros((E, D_O_MAX), dtype=np.float32)
    act_masks_np = np.zeros((E, D_A_MAX), dtype=np.float32)
    for e in range(E):
        obs_masks_np[e, : obs_dims[e]] = 1.0
        act_masks_np[e, : act_dims[e]] = 1.0

    obs_masks_gpu = torch.from_numpy(obs_masks_np).to(device)
    act_masks_gpu = torch.from_numpy(act_masks_np).to(device)
    pd_masks_gpu = torch.cat([obs_masks_gpu, obs_masks_gpu, act_masks_gpu, act_masks_gpu], dim=-1)
    kin_masks_gpu = torch.cat([obs_masks_gpu, obs_masks_gpu], dim=-1)
    obs_dims_gpu = torch.tensor(obs_dims, dtype=torch.float32, device=device)
    act_dims_gpu = torch.tensor(act_dims, dtype=torch.float32, device=device)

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

    # Instantiate Foundation Modules & Fresh Embodiment Adapters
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

    backbone = SplitRoPEFoundationTransformer(
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        n_rope_heads=cfg.n_rope_heads,
        d_ff=cfg.d_ff,
        m_ctx=cfg.m_ctx,
        w_layer=cfg.w_layer,
        use_simplicial=is_simp_mode,
        simp_groups=cfg.simp_groups,
        simp_vertices=cfg.simp_vertices,
        simp_logit_scale=cfg.simp_logit_scale,
    ).to(device)
    backbone_targ = copy.deepcopy(backbone).to(device)
    for p in backbone_targ.parameters():
        p.requires_grad_(False)

    has_gen_decoder = cfg.repr_mode == "gen"
    world_core = UniversalLatentWorldCore(
        kin_masks=kin_masks_gpu,
        act_masks=act_masks_gpu,
        d_model=cfg.d_model,
        univ_act_dim=cfg.phys_act_dim,
        task_emb_dim=cfg.phys_task_dim,
        hidden_dim=cfg.phys_hidden_dim,
        adapter_hidden=cfg.phys_adapter_hidden,
        ensemble_size=cfg.phys_ensemble,
        num_blocks=cfg.num_blocks,
        rew_bins=cfg.rew_bins,
        v_bins=cfg.q_bins,
        has_decoder=has_gen_decoder,
        use_simplicial=is_simp_mode,
        simp_groups=cfg.simp_groups,
        simp_vertices=cfg.simp_vertices,
    ).to(device)
    world_targ = copy.deepcopy(world_core).to(device)
    for p in world_targ.parameters():
        p.requires_grad_(False)

    # Load Pretrained Foundation Core if adapting from `pretrain_jepa` or `pretrain_gen`!
    loaded_pretrain_meta: Optional[Dict[str, Any]] = None
    if pretrained_ckpt_path is not None:
        loaded = load_foundation_into_target_models(
            ckpt_path=pretrained_ckpt_path,
            backbone=backbone,
            backbone_targ=backbone_targ,
            tokenizer=tokenizer,
            tokenizer_targ=tokenizer_targ,
            world_core=world_core,
            world_targ=world_targ,
            device=device,
        )
        loaded_pretrain_meta = {
            "pretrained_from": str(pretrained_ckpt_path),
            "pretrained_repr_mode": loaded.get("repr_mode"),
            "pretrained_source_tasks": loaded.get("source_tasks"),
            "pretrained_seed": loaded.get("seed"),
        }

    critic = BalancedDuelingDistributionalCritic(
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

    actor = BalancedLocallyLinearActor(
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

    targ_ent_per_dim = torch.tensor(
        [cfg.ent_base + cfg.ent_log_coef * math.log(float(da)) for da in act_dims],
        dtype=torch.float32,
        device=device,
    )
    log_alpha = nn.Parameter(
        torch.full((E,), math.log(cfg.init_alpha), dtype=torch.float32, device=device)
    )

    # Parameter accounting & strict LR separation (`0.3x` on shared foundation core, `1.0x` on adapters!)
    sh_tf_params = sum(p.numel() for p in backbone.parameters())
    sh_tok_params, pt_tok_params = tokenizer.active_numel()
    sh_wld_params, pt_wld_params = world_core.active_numel()
    pt_crit_params = critic.active_numel()
    pt_act_params = actor.active_numel()
    shared_foundation_params = sh_tf_params + sh_tok_params + sh_wld_params
    adapter_active_params = pt_tok_params + pt_wld_params + pt_crit_params + pt_act_params
    total_active_params = shared_foundation_params + adapter_active_params

    if verbose:
        src_tag = f"loaded={pretrained_ckpt_path.name}" if pretrained_ckpt_path is not None else "scratch-init"
        print(
            f"[{cfg.algo_name} | mode={cfg.repr_mode} | {src_tag} | E={E} | seed={seed}] "
            f"Active={total_active_params:,} ({total_active_params/1e6:.2f}M) | "
            f"Transferred Shared Core={shared_foundation_params:,} (TF={sh_tf_params/1e6:.2f}M, "
            f"UnivDyn={sh_wld_params/1e6:.2f}M, has_decoder={has_gen_decoder}) | "
            f"Embodiment Adapters+Ctrl={adapter_active_params:,}",
            flush=True,
        )

    # Startup sequence vs single-window parity check
    with torch.no_grad():
        _ctx = torch.randn(2, cfg.m_ctx, cfg.d_model, device=device)
        _live = torch.randn(2, L_live + K_seq, cfg.d_model, device=device)
        _seq_f = backbone(torch.cat([_ctx, _live], dim=1))
        _tol = 0.15 if is_simp_mode else 5e-2
        for _k in range(K_seq + 1):
            _win_f = backbone(torch.cat([_ctx, _live[:, _k : _k + L_live]], dim=1))[:, -1]
            _perr = float((_seq_f[:, cfg.m_ctx + (L_live - 1) + _k] - _win_f).abs().max().item())
            if _perr > _tol:
                raise RuntimeError(f"SplitRoPEFoundationTransformer causal parity mismatch at k={_k}: {_perr}")

    # Shared Foundation Core gets `lr * backbone_lr_scale` (0.3x); Embodiment Adapters get `lr * 1.0x`!
    shared_core_params = (
        list(backbone.parameters())
        + tokenizer.shared_parameters()
        + world_core.shared_parameters()
    )
    world_adapter_params = tokenizer.adapter_parameters() + world_core.adapter_parameters()
    all_fnd_world_params = shared_core_params + world_adapter_params
    world_all_params = list(world_core.parameters())
    critic_params = list(critic.parameters())
    actor_params = list(actor.parameters())
    frozen_for_actor = world_all_params + critic_params

    critic_opt = torch.optim.AdamW(
        critic_params, lr=cfg.lr, weight_decay=1e-4, capturable=use_graph, foreach=True
    )
    fnd_world_opt = torch.optim.AdamW(
        [
            {"params": shared_core_params, "lr": cfg.lr * cfg.backbone_lr_scale, "weight_decay": 1e-4},
            {"params": world_adapter_params, "lr": cfg.lr, "weight_decay": 1e-4},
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
    crit_p_t = tuple(critic.parameters())
    crit_tp_t = tuple(critic_targ.parameters())
    act_p_t = tuple(actor.parameters())
    act_ema_p_t = tuple(actor_ema.parameters())

    # Static buffers for VICReg/SIGReg and Simplicial-InfoNCE DINO-centering
    eye_d_gpu = torch.eye(cfg.d_model, dtype=torch.float32, device=device).unsqueeze(0)
    sigreg_omegas_gpu = torch.tensor([0.3, 0.7, 1.2, 1.8, 2.4], dtype=torch.float32, device=device).view(
        1, 1, 1, -1
    )
    sigreg_target_cf_gpu = torch.exp(-0.5 * sigreg_omegas_gpu.squeeze(0).pow(2))  # [1, 1, M_freq]
    simp_center_ema = torch.zeros(
        (E, 1, 1, cfg.simp_groups, cfg.simp_vertices), dtype=torch.float32, device=device
    )
    nce_labels_gpu = (
        torch.arange(int(cfg.iters_per_tick) * B_e, device=device, dtype=torch.long)
        .unsqueeze(0)
        .expand(E, int(cfg.iters_per_tick) * B_e)
        .reshape(-1)
    )
    inv_two_do = (1.0 / (2.0 * obs_dims_gpu)).view(1, E, 1)

    max_cap_per_env = (eff_budget // N_envs) + 512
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

    s_q_ema = torch.ones((E, 1), dtype=torch.float32, device=device)
    scale_ema_decay = torch.tensor(0.0, dtype=torch.float32, device=device)
    idx05 = max(0, int(0.05 * (B_e - 1)))
    idx95 = min(B_e - 1, int(0.95 * (B_e - 1)))

    diag_task = torch.zeros((E, 8), dtype=torch.float32, device=device)
    diag_glob = torch.zeros((11,), dtype=torch.float32, device=device)
    # diag_glob: 0:q_loss, 1:err50, 2:jepa_lat_loss, 3:gen_kin_loss, 4:vic_sig_loss, 5:rew_loss,
    #            6:crit_gn, 7:fnd_gn, 8:act_gn, 9:inv_dyn_loss, 10:cf_cycle_loss

    def encode_boot_target_windows(
        b_obs: torch.Tensor,
        b_pact: torch.Tensor,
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
        )
        c_tok = tokenizer_targ.encode_ctx(c_no, c_nd, c_a, c_rtg, c_rk, c_val)
        l_tok = tokenizer_targ.encode_live(no_seq, nd_seq, b_pact)
        Nb = b_obs.shape[1]
        toks = torch.cat([c_tok, l_tok], dim=2).reshape(E * Nb, cfg.m_ctx + L_live, cfg.d_model)
        f_end = backbone_targ(toks)[:, -1].reshape(E, Nb, cfg.d_model)
        pd_end = torch.cat([no_cur, nd_cur, b_pact[:, :, -1], b_pact[:, :, -2]], dim=-1)
        return pd_end, f_end

    def eval_3step_universal_rollout(
        z_init_ens: torch.Tensor,
        a0_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        a0_ens = a0_in.unsqueeze(0).expand(M_ens, -1, -1, -1)
        z_1, r0_log, c0_log = world_core.step(z_init_ens, a0_ens)
        r_0 = rew_dist.decode(r0_log)
        c_0 = torch.sigmoid(c0_log)
        v_1 = world_core.conservative_latent_value(z_1, q_dist)
        g_1 = r_0 + cfg.gamma * c_0 * v_1

        z_1_in = scale_grad(z_1, 0.85)
        a1_ens = world_core.predict_mirror_action(z_1_in, act_masks_gpu)
        z_2, r1_log, c1_log = world_core.step(z_1_in, a1_ens)
        r_1_hat = rew_dist.decode(r1_log)
        c_1_hat = torch.sigmoid(c1_log)
        v_2 = world_core.conservative_latent_value(z_2, q_dist)
        disc_1 = cfg.gamma * c_0
        disc_2 = disc_1 * (cfg.gamma * c_1_hat)
        g_2 = r_0 + disc_1 * r_1_hat + disc_2 * v_2

        z_2_in = scale_grad(z_2, 0.85)
        a2_ens = world_core.predict_mirror_action(z_2_in, act_masks_gpu)
        z_3, r2_log, c2_log = world_core.step(z_2_in, a2_ens)
        r_2_hat = rew_dist.decode(r2_log)
        c_2_hat = torch.sigmoid(c2_log)
        v_3 = world_core.conservative_latent_value(z_3, q_dist)
        disc_3 = disc_2 * (cfg.gamma * c_2_hat)
        g_3 = r_0 + disc_1 * r_1_hat + disc_2 * r_2_hat + disc_3 * v_3

        j_phys = (0.35 * g_1 + 0.35 * g_2 + 0.30 * g_3).mean(dim=0)
        disagree = (
            z_1.var(dim=0, unbiased=False).mean(dim=-1)
            + z_2.var(dim=0, unbiased=False).mean(dim=-1)
            + z_3.var(dim=0, unbiased=False).mean(dim=-1)
        ) / 3.0
        return j_phys, disagree

    def run_learner_cycle() -> None:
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
        seq_obs = batch["seq_obs"]
        seq_pact = batch["seq_prev_act"]
        valid_phys = batch["valid_phys"]
        fut_rew = batch["fut_rew"]
        fut_term = batch["fut_term"]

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
            )

        # 1. Shared bf16 Split-RoPE Transformer Forward Pass
        ctx_toks = tokenizer.encode_ctx(c_no, c_nd, c_a, c_rtg, c_rk, c_val)
        live_toks = tokenizer.encode_live(
            no_seq[:, :, : L_live + K_phys],
            nd_seq[:, :, : L_live + K_phys],
            seq_pact[:, :, : L_live + K_phys],
        )
        full_toks = torch.cat([ctx_toks, live_toks], dim=2).reshape(
            E * B_tot, cfg.m_ctx + L_live + K_phys, cfg.d_model
        )
        f_all_flat, logits_all_flat = backbone.forward_with_logits(full_toks)
        f_all = f_all_flat.reshape(E, B_tot, cfg.m_ctx + L_live + K_phys, cfg.d_model)
        f_0 = f_all[:, :, cfg.m_ctx + L_live - 1]
        f_0_ctrl = f_0.detach()

        with torch.no_grad():
            ctx_toks_t = tokenizer_targ.encode_ctx(c_no, c_nd, c_a, c_rtg, c_rk, c_val)
            if cfg.repr_mode in ("jepa", "simplicial_infonce"):
                # Prevent trivial prev_a echo shortcut in future targets & inverse dynamics / action InfoNCE:
                # keep 100% exact prev_a in causal history [0:L_live], apply 50% masking on future slots [L_live:]!
                fut_pa_keep = (
                    torch.rand((E, B_tot, K_seq, 1), device=device, dtype=torch.float32) > 0.5
                ).float()
                pact_for_targ = torch.cat(
                    [seq_pact[:, :, :L_live], seq_pact[:, :, L_live:] * fut_pa_keep], dim=2
                )
            else:
                pact_for_targ = seq_pact
            live_toks_t = tokenizer_targ.encode_live(no_seq, nd_seq, pact_for_targ)
            full_toks_t = torch.cat([ctx_toks_t, live_toks_t], dim=2).reshape(
                E * B_tot, cfg.m_ctx + L_live + K_seq, cfg.d_model
            )
            f_targ_flat, logits_targ_flat = backbone_targ.forward_with_logits(full_toks_t)
            f_targ_all = f_targ_flat.reshape(
                E, B_tot, cfg.m_ctx + L_live + K_seq, cfg.d_model
            )
            f_targ_seq_fut = f_targ_all[:, :, cfg.m_ctx + L_live :]
            f_targ_phys_fut = f_targ_seq_fut[:, :, :K_phys]
            if is_simp_mode and logits_targ_flat is not None:
                logits_targ_all = logits_targ_flat.reshape(
                    E, B_tot, cfg.m_ctx + L_live + K_seq, cfg.simp_groups, cfg.simp_vertices
                )
                logits_targ_fut = logits_targ_all[:, :, cfg.m_ctx + L_live : cfg.m_ctx + L_live + K_phys]
                q_targ_phys_fut = F.softmax((logits_targ_fut - simp_center_ema) / cfg.simp_targ_temp, dim=-1)
                simp_center_ema.lerp_(logits_targ_fut.mean(dim=(1, 2), keepdim=True), 0.02)
            else:
                q_targ_phys_fut = None

            f_boot_1_ctrl = f_targ_seq_fut[:, :, 0]
            pd_boot_1 = torch.cat([no_seq[:, :, L_live], nd_seq[:, :, L_live], a_0, a_prev1_0], dim=-1)

            s5_idx = torch.clamp(batch["steps_5"] - 1, 0, K_seq - 1)
            f_boot_5_ctrl = torch.gather(
                f_targ_seq_fut, 2, s5_idx[:, :, None, None].expand(E, B_tot, 1, cfg.d_model)
            ).squeeze(2)

            pos5_o = (L_live + s5_idx)[:, :, None, None].expand(E, B_tot, 1, D_O_MAX)
            pos5_a1 = (L_live + s5_idx)[:, :, None, None].expand(E, B_tot, 1, D_A_MAX)
            pos5_a2 = (L_live - 1 + s5_idx)[:, :, None, None].expand(E, B_tot, 1, D_A_MAX)
            o_b5 = torch.gather(no_seq, 2, pos5_o).squeeze(2)
            d_b5 = torch.gather(nd_seq, 2, pos5_o).squeeze(2)
            ap1_b5 = torch.gather(seq_pact, 2, pos5_a1).squeeze(2)
            ap2_b5 = torch.gather(seq_pact, 2, pos5_a2).squeeze(2)
            pd_boot_5 = torch.cat([o_b5, d_b5, ap1_b5, ap2_b5], dim=-1)

            pd_boot_50, f_boot_50_ctrl = encode_boot_target_windows(batch["bobs_50"], batch["bpact_50"])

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
            a_ref_stoch_all, a_ref_det_all, _, _ = actor_ema.sample_with_centerline(pd_0, f_0_ctrl)

            o_fut = no_seq[:, :, L_live : L_live + K_phys]
            d_fut = nd_seq[:, :, L_live : L_live + K_phys]
            pi_det_tgt = actor.act_deterministic(pd_0, f_0_ctrl)

        clip_gn = cfg.max_grad_norm * math.sqrt(float(E))

        # 2. Sequential Twin Policy-Centered Dueling Distributional Critic Updates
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

        # 3. Self-Supervised Foundation Representation & Action-Steerable Universal Multi-Step Dynamics Update
        jepa_lat_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        gen_kin_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        rew_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        cont_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        vic_sig_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        inv_dyn_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        cf_cycle_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        outcome_spec_loss_sum = torch.zeros((), dtype=torch.float32, device=device)

        # Expected action embedding baseline e_act_bar(sg(f_0)) -> sg(e_act(a_0)) & isometric W_act orthogonality
        # (Note: f_0_ctrl = f_0.detach() -> ZERO L2 gradient ever touches the Transformer backbone!)
        u_0_emb = world_core.embed_action(a_0)  # [E, B_tot, D_U]
        u_0_bar = world_core.predict_expected_action_emb(f_0_ctrl)
        act_bar_loss_sum = (u_0_bar - u_0_emb.detach()).pow(2).mean(dim=-1).mean(dim=1).sum()
        act_ortho_loss_sum = world_core.action_proj_orthogonality_loss()

        nt_0 = valid_phys[:, :, 0] * (1.0 - fut_term[:, :, 0])
        nt_0_sum = nt_0.sum(dim=1) + 1e-6

        if cfg.repr_mode == "gen":
            kin_0_tgt = torch.cat([o_0, d_0], dim=-1)
            kin_0_pred = world_core.decode_kinematics(f_0)
            kin_err_0 = (
                F.smooth_l1_loss(kin_0_pred, kin_0_tgt, reduction="none") * kin_masks_gpu.unsqueeze(1)
            ).sum(dim=-1) * inv_two_do.squeeze(0)
            gen_kin_loss_sum = kin_err_0.mean(dim=1).sum()
        elif cfg.repr_mode == "jepa":
            # L2-Regression Latent JEPA mode:
            # (a) VICReg + SIGReg Isotropy across live Transformer states
            f_iso = f_all[:, :, cfg.m_ctx + L_live - 1 : cfg.m_ctx + L_live + K_phys].reshape(
                E, B_tot * (1 + K_phys), cfg.d_model
            )
            var_l, cov_l, sig_l = compute_vicreg_sigreg_isotropy(
                f_state=f_iso,
                eye_d=eye_d_gpu,
                sigreg_omegas=sigreg_omegas_gpu,
                sigreg_target_cf=sigreg_target_cf_gpu,
                std_target=cfg.vicreg_std_target,
                num_proj=cfg.sigreg_num_proj,
            )
            vic_sig_loss_sum = (
                cfg.vicreg_var_weight * var_l
                + cfg.vicreg_cov_weight * cov_l
                + cfg.sigreg_weight * sig_l
            )

            # (b) Real Inverse Dynamics L2: I_shared(f_0, sg(f_targ_{t+1})) -> e_act(a_0)
            u_inv_real = world_core.predict_inverse_action_emb(f_0, f_targ_phys_fut[:, :, 0])
            inv_err = (u_inv_real - u_0_emb).pow(2).mean(dim=-1)
            inv_dyn_loss_sum = ((inv_err * nt_0).sum(dim=1) / nt_0_sum).sum()

            # (c) Counterfactual Action Cycle-Consistency L2
            a_cf = (2.0 * torch.rand_like(a_0) - 1.0) * act_masks_gpu.unsqueeze(1)
            u_cf_tgt = world_core.embed_action(a_cf).detach()
            z_cf_next, _, _ = world_core.step(
                f_0.unsqueeze(0).expand(M_ens, -1, -1, -1),
                a_cf.unsqueeze(0).expand(M_ens, -1, -1, -1),
            )
            u_cf_rec = world_core.predict_inverse_action_emb_detached_weights(
                f_0_ctrl.unsqueeze(0).expand_as(z_cf_next), z_cf_next
            )
            cf_cycle_loss_sum = (u_cf_rec - u_cf_tgt.unsqueeze(0)).pow(2).mean(dim=-1).mean(dim=2).mean(dim=0).sum()
        else:
            # 100% NON-REGRESSION Simplicial-InfoNCE + Multi-Horizon Outcome Spectrum Mode!
            # (ZERO L2 latent regression, ZERO isotropic Gaussian VICReg/SIGReg, ZERO observation decoders!)
            assert logits_all_flat is not None
            logits_live_win = logits_all_flat.reshape(
                E, B_tot, cfg.m_ctx + L_live + K_phys, cfg.simp_groups, cfg.simp_vertices
            )[:, :, cfg.m_ctx + L_live - 1 : cfg.m_ctx + L_live + K_phys]
            p_online = F.softmax(logits_live_win, dim=-1).reshape(
                E, B_tot * (1 + K_phys), cfg.simp_groups, cfg.simp_vertices
            )
            # (a) Simplicial Batch-Marginal Vertex Uniformity KL(p_marg || Unif_V) + Sharpness
            p_marg = p_online.mean(dim=1)  # [E, L=24, V=16]
            marg_kl = (
                p_marg * (torch.log(torch.clamp(p_marg, min=1e-8)) + math.log(float(cfg.simp_vertices)))
            ).sum(dim=-1).mean(dim=-1).sum()
            cond_ent = -(p_online * torch.log(torch.clamp(p_online, min=1e-8))).sum(dim=-1).mean(dim=(1, 2)).sum()
            vic_sig_loss_sum = cfg.simp_marg_weight * marg_kl + 0.08 * cond_ent

            # (b) Contrastive Action InfoNCE (Real Transitions vs In-Batch + Same-Seq Past + CF Negatives!)
            inv_tau_act = 1.0 / float(cfg.act_infonce_temp)
            k_a0 = l2_norm_safe(world_core.act_proj(a_0), dim=-1)
            k_ap1 = l2_norm_safe(world_core.act_proj(a_prev1_0), dim=-1)
            k_ap2 = l2_norm_safe(world_core.act_proj(a_prev2_0), dim=-1)
            a_cf = (2.0 * torch.rand_like(a_0) - 1.0) * act_masks_gpu.unsqueeze(1)
            k_acf = l2_norm_safe(world_core.act_proj(a_cf), dim=-1)

            q_inv_real = l2_norm_safe(world_core.predict_inverse_raw(f_0, f_targ_phys_fut[:, :, 0]), dim=-1)
            act_ib = torch.bmm(q_inv_real, k_a0.transpose(1, 2)) * inv_tau_act
            act_sp1 = (q_inv_real * k_ap1).sum(dim=-1, keepdim=True) * inv_tau_act
            act_sp2 = (q_inv_real * k_ap2).sum(dim=-1, keepdim=True) * inv_tau_act
            act_scf = (q_inv_real * k_acf).sum(dim=-1, keepdim=True) * inv_tau_act
            logits_act = torch.cat([act_ib, act_sp1, act_sp2, act_scf], dim=-1)
            ce_act = F.cross_entropy(
                logits_act.reshape(E * B_tot, B_tot + 3), nce_labels_gpu, reduction="none"
            ).reshape(E, B_tot)
            inv_dyn_loss_sum = ((ce_act * nt_0).sum(dim=1) / nt_0_sum).sum()

            # (c) Counterfactual Steered Action InfoNCE (Detached I_shared weights!)
            z_cf_next, _, _ = world_core.step(
                f_0.unsqueeze(0).expand(M_ens, -1, -1, -1),
                a_cf.unsqueeze(0).expand(M_ens, -1, -1, -1),
            )
            q_inv_cf = l2_norm_safe(
                world_core.predict_inverse_raw_detached_weights(
                    f_0_ctrl.unsqueeze(0).expand_as(z_cf_next), z_cf_next
                ).mean(dim=0),
                dim=-1,
            )
            k_acf_d = k_acf.detach()
            cf_ib = torch.bmm(q_inv_cf, k_acf_d.transpose(1, 2)) * inv_tau_act
            cf_sa0 = (q_inv_cf * k_a0.detach()).sum(dim=-1, keepdim=True) * inv_tau_act
            cf_sap1 = (q_inv_cf * k_ap1.detach()).sum(dim=-1, keepdim=True) * inv_tau_act
            logits_cf = torch.cat([cf_ib, cf_sa0, cf_sap1], dim=-1)
            ce_cf = F.cross_entropy(
                logits_cf.reshape(E * B_tot, B_tot + 2), nce_labels_gpu, reduction="none"
            ).reshape(E, B_tot)
            cf_cycle_loss_sum = ce_cf.mean(dim=1).sum()

            # (d) Categorical Multi-Horizon Outcome Spectrum (H = 5, 50 SymExp Return & Survival Classification!)
            r5_log, r50_log, al5_50_log = world_core.predict_outcome_spectrum(f_0, a_0)
            spec_r5_ce = rew_dist.ce_sum_tasks(r5_log, rew_dist.encode(batch["r_5"]))
            spec_r50_ce = q_dist.ce_sum_tasks(r50_log, q_dist.encode(batch["r_50"]))
            al_tgt = torch.stack([batch["alive_5"], batch["alive_50"]], dim=-1)
            spec_al_bce = (
                F.binary_cross_entropy_with_logits(al5_50_log.float(), al_tgt, reduction="none")
                .mean(dim=(1, 2))
                .sum()
            )
            outcome_spec_loss_sum = 0.35 * spec_r5_ce + 0.45 * spec_r50_ce + 0.30 * spec_al_bce

        z_curr = f_0.unsqueeze(0).expand(M_ens, -1, -1, -1)
        alive_mask = torch.ones((E, B_tot), dtype=torch.float32, device=device)
        step_norm = 0.0
        trans_infonce_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        inv_v_s = 1.0 / float(cfg.simp_vertices)
        scale_v_s = math.sqrt(float(cfg.simp_vertices))

        for k in range(K_phys):
            sw = 0.9 ** k
            step_norm += sw
            mask_k = valid_phys[:, :, k] * alive_mask
            msum_e = mask_k.sum(dim=1, keepdim=True) + 1e-6

            ak_ens = seq_pact[:, :, L_live + k].unsqueeze(0).expand(M_ens, -1, -1, -1)
            z_next, r_logits, c_logits = world_core.step(z_curr, ak_ens)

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

            if cfg.repr_mode == "jepa":
                sq_lat = (z_next - f_targ_phys_fut[:, :, k].unsqueeze(0)).pow(2).mean(dim=-1)
                lat_k_sum = ((sq_lat * nt_mask.unsqueeze(0)).sum(dim=2) / nt_sum_e.squeeze(1)).mean(dim=0).sum()
                jepa_lat_loss_sum = jepa_lat_loss_sum + sw * lat_k_sum
            elif cfg.repr_mode == "gen":
                kin_k_tgt = torch.cat([o_fut[:, :, k], d_fut[:, :, k]], dim=-1).unsqueeze(0).expand(
                    M_ens, -1, -1, -1
                )
                kin_k_pred = world_core.decode_kinematics(z_next)
                kin_k_err = (
                    F.smooth_l1_loss(kin_k_pred, kin_k_tgt, reduction="none") * kin_masks_gpu[None, :, None, :]
                ).sum(dim=-1) * inv_two_do
                kin_k_sum = ((kin_k_err * nt_mask.unsqueeze(0)).sum(dim=2) / nt_sum_e.squeeze(1)).mean(dim=0).sum()
                gen_kin_loss_sum = gen_kin_loss_sum + sw * kin_k_sum
            else:
                # (e) Multi-Step Simplicial Categorical KL Divergence on Delta_{16}^{24}!
                assert q_targ_phys_fut is not None
                p_pred_k = torch.clamp(z_next / scale_v_s + inv_v_s, min=1e-7, max=1.0).view(
                    M_ens, E, B_tot, cfg.simp_groups, cfg.simp_vertices
                )
                q_tk = q_targ_phys_fut[:, :, k].unsqueeze(0)
                kl_k = (
                    q_tk * (torch.log(torch.clamp(q_tk, min=1e-7)) - torch.log(p_pred_k))
                ).sum(dim=-1).mean(dim=-1)  # [M_ens, E, B_tot]
                kl_k_sum = ((kl_k * nt_mask.unsqueeze(0)).sum(dim=2) / nt_sum_e.squeeze(1)).mean(dim=0).sum()
                jepa_lat_loss_sum = jepa_lat_loss_sum + sw * kl_k_sum

                # (f) Contrastive Transition InfoNCE at k=0 (In-Batch + Hard Same-Seq t, t-3, t+3 Negatives!)
                if k == 0:
                    assert world_core.trans_q_proj is not None and world_core.trans_k_proj is not None
                    inv_tau_tr = 1.0 / float(cfg.trans_infonce_temp)
                    q_tr = l2_norm_safe(world_core.trans_q_proj(z_next.mean(dim=0)), dim=-1)
                    k_pos = l2_norm_safe(world_core.trans_k_proj(f_targ_phys_fut[:, :, 0]), dim=-1)
                    k_sc = l2_norm_safe(world_core.trans_k_proj(f_targ_all[:, :, cfg.m_ctx + L_live - 1]), dim=-1)
                    k_sp = l2_norm_safe(world_core.trans_k_proj(f_targ_all[:, :, cfg.m_ctx + L_live - 4]), dim=-1)
                    k_sf = l2_norm_safe(world_core.trans_k_proj(f_targ_seq_fut[:, :, 2]), dim=-1)

                    tr_ib = torch.bmm(q_tr, k_pos.transpose(1, 2)) * inv_tau_tr
                    tr_sc = (q_tr * k_sc).sum(dim=-1, keepdim=True) * inv_tau_tr
                    tr_sp = (q_tr * k_sp).sum(dim=-1, keepdim=True) * inv_tau_tr
                    tr_sf = (q_tr * k_sf).sum(dim=-1, keepdim=True) * inv_tau_tr
                    logits_tr = torch.cat([tr_ib, tr_sc, tr_sp, tr_sf], dim=-1)
                    ce_tr = F.cross_entropy(
                        logits_tr.reshape(E * B_tot, B_tot + 3), nce_labels_gpu, reduction="none"
                    ).reshape(E, B_tot)
                    trans_infonce_loss_sum = ((ce_tr * nt_0).sum(dim=1) / nt_0_sum).sum()

            z_curr = z_next
            alive_mask = alive_mask * (1.0 - fut_term[:, :, k])

        rew_loss_sum = rew_loss_sum / step_norm
        cont_loss_sum = cont_loss_sum / step_norm
        if cfg.repr_mode in ("jepa", "simplicial_infonce"):
            jepa_lat_loss_sum = jepa_lat_loss_sum / step_norm
        else:
            gen_kin_loss_sum = gen_kin_loss_sum / (1.0 + step_norm)

        z_for_v = scale_grad(f_0, cfg.v_rep_grad_scale) if is_target_adaptation else f_0_ctrl
        vl1, vl2 = world_core.predict_value_logits(z_for_v)
        v_lat_loss_sum = q_dist.ce_sum_tasks(vl1, p_tgt_q_all) + q_dist.ce_sum_tasks(vl2, p_tgt_q_all)

        mir_pred = world_core.predict_mirror_action(f_0_ctrl, act_masks_gpu)
        mir_sq = (
            ((mir_pred - pi_det_tgt).pow(2) * act_masks_gpu.unsqueeze(1)).sum(dim=-1)
            / act_dims_gpu.unsqueeze(1)
        )
        pi_mirror_loss_sum = mir_sq.mean(dim=1).sum()

        if cfg.repr_mode == "jepa":
            fnd_world_loss = (
                cfg.jepa_lat_weight * jepa_lat_loss_sum
                + vic_sig_loss_sum
                + cfg.inv_dyn_weight * inv_dyn_loss_sum
                + cfg.cf_cycle_weight * cf_cycle_loss_sum
                + cfg.act_bar_weight * act_bar_loss_sum
                + cfg.act_ortho_weight * act_ortho_loss_sum
                + 1.0 * rew_loss_sum
                + 0.5 * cont_loss_sum
                + 0.5 * v_lat_loss_sum
                + 0.5 * pi_mirror_loss_sum
            )
        elif cfg.repr_mode == "gen":
            fnd_world_loss = (
                cfg.gen_kin_weight * gen_kin_loss_sum
                + cfg.act_bar_weight * act_bar_loss_sum
                + cfg.act_ortho_weight * act_ortho_loss_sum
                + 1.0 * rew_loss_sum
                + 0.5 * cont_loss_sum
                + 0.5 * v_lat_loss_sum
                + 0.5 * pi_mirror_loss_sum
            )
        else:
            fnd_world_loss = (
                cfg.simp_ce_weight * jepa_lat_loss_sum
                + vic_sig_loss_sum
                + cfg.trans_infonce_weight * trans_infonce_loss_sum
                + cfg.act_infonce_weight * inv_dyn_loss_sum
                + cfg.cf_infonce_weight * cf_cycle_loss_sum
                + cfg.outcome_spec_weight * outcome_spec_loss_sum
                + cfg.act_bar_weight * act_bar_loss_sum
                + cfg.act_ortho_weight * act_ortho_loss_sum
                + 1.0 * rew_loss_sum
                + 0.5 * cont_loss_sum
                + 0.5 * v_lat_loss_sum
                + 0.5 * pi_mirror_loss_sum
            )

        fnd_world_opt.zero_grad(set_to_none=False)
        fnd_world_loss.backward()
        with torch.no_grad():
            fw_gn_t = _grad_norm_tensor(all_fnd_world_params) / math.sqrt(float(E))
        nn.utils.clip_grad_norm_(all_fnd_world_params, clip_gn, foreach=True)
        fnd_world_opt.step()

        with torch.no_grad():
            torch._foreach_lerp_(tok_tp_t, tok_p_t, fnd_ema_tau)
            torch._foreach_lerp_(tf_tp_t, tf_p_t, fnd_ema_tau)

        # 4. Sequential Return-Span Dueling + 3-Step Universal World Rollout Actor Updates
        for p in frozen_for_actor:
            p.requires_grad_(False)

        for sub_i in range(n_sub):
            sl = slice(sub_i, B_tot, n_sub)
            pd_s = pd_0[:, sl]
            f_ctrl_s = f_0_ctrl[:, sl]
            ars_s = a_ref_stoch_all[:, sl]
            ard_s = a_ref_det_all[:, sl]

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

            z_start = f_ctrl_s.unsqueeze(0).expand(M_ens, -1, -1, -1)
            z_2b = torch.cat([z_start, z_start], dim=2)
            j_phys_2b, disagree_2b = eval_3step_universal_rollout(z_2b, a_2b)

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
            diag_glob[2] = (jepa_lat_loss_sum / float(E)).detach()
            diag_glob[3] = (gen_kin_loss_sum / float(E)).detach()
            diag_glob[4] = (vic_sig_loss_sum / float(E)).detach()
            diag_glob[5] = (rew_loss_sum / float(E)).detach()
            diag_glob[6] = crit_gn_t
            diag_glob[7] = fw_gn_t
            diag_glob[8] = act_gn_t
            diag_glob[9] = (inv_dyn_loss_sum / float(E)).detach()
            diag_glob[10] = (cf_cycle_loss_sum / float(E)).detach()

    learner_graph: Optional[torch.cuda.CUDAGraph] = None

    def capture_learner_graph() -> torch.cuda.CUDAGraph:
        for p in critic_params + all_fnd_world_params + actor_params + [log_alpha]:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        run_learner_cycle()
        with torch.no_grad():
            scale_ema_decay.fill_(0.99)
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(2):
                run_learner_cycle()
        torch.cuda.current_stream().wait_stream(side_stream)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run_learner_cycle()
        return g

    # CUDAGraph Rollout Inference Runner (B = N_envs across all E tasks simultaneously!)
    ow_col_gpu = torch.zeros((E, N_envs, L_live + 1, D_O_MAX), dtype=torch.float32, device=device)
    aw_col_gpu = torch.zeros((E, N_envs, L_live, D_A_MAX), dtype=torch.float32, device=device)
    noise_col_gpu = torch.zeros((E, N_envs, D_A_MAX), dtype=torch.float32, device=device)
    act_col_out_gpu = torch.zeros((E, N_envs, D_A_MAX), dtype=torch.float32, device=device)
    dev_col_out_gpu = torch.zeros((E, N_envs), dtype=torch.float32, device=device)

    @torch.no_grad()
    def _rollout_forward_static() -> None:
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
        )
        c_tok = tokenizer.encode_ctx(c_no, c_nd, c_a, c_rtg, c_rk, c_val)
        l_tok = tokenizer.encode_live(no_col, nd_col, aw_col_gpu)
        col_toks = torch.cat([c_tok, l_tok], dim=2).reshape(E * N_envs, cfg.m_ctx + L_live, cfg.d_model)
        f_col = backbone(col_toks)[:, -1].reshape(E, N_envs, cfg.d_model)
        pd_col = torch.cat([no_cur, nd_cur, aw_col_gpu[:, :, -1], aw_col_gpu[:, :, -2]], dim=-1)
        act_t, det_t, _, _ = actor.sample_with_centerline(
            pd_col, f_col, custom_noise=noise_col_gpu, min_std_floor=cfg.min_expl_std
        )
        dev_t = ((act_t - det_t).pow(2) * act_masks_gpu.unsqueeze(1)).sum(dim=-1) / act_dims_gpu.unsqueeze(1)
        act_col_out_gpu.copy_(act_t)
        dev_col_out_gpu.copy_(dev_t)

    rollout_graph: Optional[torch.cuda.CUDAGraph] = None

    def ensure_rollout_graph() -> Optional[torch.cuda.CUDAGraph]:
        nonlocal rollout_graph
        if not use_graph or rollout_graph is not None:
            return rollout_graph
        with torch.no_grad():
            _rollout_forward_static()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    _rollout_forward_static()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _rollout_forward_static()
            rollout_graph = g
        return rollout_graph

    eval_runner = TransferCUDAGraphEvalRunner(
        num_tasks=E,
        obs_dims=obs_dims,
        act_dims=act_dims,
        max_obs_dim=D_O_MAX,
        max_act_dim=D_A_MAX,
        live_len=L_live,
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
                return evaluate_study_policy(tasks[e], actor_eval, num_episodes=cfg.eval_episodes)
        return evaluate_study_policy(tasks[e], actor_eval, num_episodes=cfg.eval_episodes)

    # Reset environments and initialize causal sliding windows
    cur_obs_list: List[np.ndarray] = []
    obs_win = np.zeros((E, N_envs, L_live + 1, D_O_MAX), dtype=np.float32)
    act_win = np.zeros((E, N_envs, L_live, D_A_MAX), dtype=np.float32)

    rng = np.random.default_rng(seed * 7919 + 31)
    ar_rhos = np.linspace(cfg.ar1_rho_min, cfg.ar1_rho_max, N_envs, dtype=np.float32)[None, :, None]
    ar_innovs = np.sqrt(np.maximum(1.0 - ar_rhos * ar_rhos, 0.0)).astype(np.float32)
    ar_noise = rng.standard_normal((E, N_envs, D_A_MAX)).astype(np.float32) * act_masks_np[:, None, :]

    ep_track: List[List[Dict[str, list]]] = [
        [{"obs": [], "delta": [], "act": [], "rew": []} for _ in range(N_envs)] for _ in range(E)
    ]
    obs_rms_staging: List[List[np.ndarray]] = [[] for _ in range(E)]
    delta_rms_staging: List[List[np.ndarray]] = [[] for _ in range(E)]

    for e in range(E):
        do = obs_dims[e]
        init_o, _ = vec_envs[e].reset(seed=seed * 10_000 + e * 101 + 1)
        init_o = np.asarray(init_o, dtype=np.float32)
        cur_obs_list.append(init_o)
        obs_rms_list[e].update(init_o)
        sync_task_rms_to_gpu(e)
        obs_win[e, :, :, :do] = init_o[:, None, :]

    t_start = time.perf_counter()
    checkpoints_per_task: List[List[Dict[str, Any]]] = [[] for _ in range(E)]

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
                f"[{cfg.algo_name} | {tasks[e]} | seed={seed}] step=0/{eff_budget} "
                f"IQM={ev0['iqm_return']:.2f} Mean={ev0['mean_return']:.2f} t={ckpt0['wall_time_sec']:.1f}s",
                flush=True,
            )

    env_steps = [0 for _ in range(E)]
    total_grad_steps = 0
    total_learner_sec = 0.0
    nan_detected = False

    def build_config_payload(e: int) -> Dict[str, Any]:
        base = {
            **asdict(cfg),
            "adaptation_budget_steps": eff_budget,
            "num_joint_tasks": E,
            "joint_tasks": tasks,
            "obs_dim": obs_dims[e],
            "act_dim": act_dims[e],
            "live_len": L_live,
            "target_entropy_per_dim": float(targ_ent_per_dim[e].item()),
            "total_active_params": total_active_params,
            "shared_foundation_params": shared_foundation_params,
            "adapter_active_params": adapter_active_params,
            "is_target_adaptation": is_target_adaptation,
        }
        if loaded_pretrain_meta is not None:
            base.update(loaded_pretrain_meta)
        return base

    def record_checkpoint(e: int) -> None:
        nonlocal nan_detected
        dt_cpu = diag_task[e].detach().cpu().numpy()
        dg_cpu = diag_glob.detach().cpu().numpy()
        if not (np.all(np.isfinite(dt_cpu)) and np.all(np.isfinite(dg_cpu))):
            nan_detected = True
            raise FloatingPointError(
                f"NaN/Inf detected in {cfg.algo_name} diagnostics on {tasks[e]} at step {env_steps[e]}: "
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
            "q_loss": float(dg_cpu[0]),
            "err50_abs": float(dg_cpu[1]),
            "jepa_lat_loss": float(dg_cpu[2]),
            "gen_kin_loss": float(dg_cpu[3]),
            "vicreg_sigreg_loss": float(dg_cpu[4]),
            "rew_loss": float(dg_cpu[5]),
            "inv_dyn_loss": float(dg_cpu[9]),
            "cf_cycle_loss": float(dg_cpu[10]),
            "v_mean": float(dt_cpu[0]),
            "ret_scale_sq": float(dt_cpu[1]),
            "w50_eff": float(dt_cpu[2]),
            "actor_j_mean": float(dt_cpu[3]),
            "world_disagree": float(dt_cpu[4]),
            "alpha": float(dt_cpu[5]),
            "policy_log_std": float(dt_cpu[6]),
            "self_ctx_valid_frac": float(dt_cpu[7]),
            "elite_best_ep_return": round(archive.best_return(e), 2),
            "critic_grad_norm": float(dg_cpu[6]),
            "fnd_world_grad_norm": float(dg_cpu[7]),
            "actor_grad_norm": float(dg_cpu[8]),
            **ev,
        }
        checkpoints_per_task[e].append(ckpt)
        if verbose:
            succ_str = f" Succ={ev['success_rate']:.2%}" if "success_rate" in ev else ""
            if cfg.repr_mode == "jepa":
                rep_str = f"jepa={dg_cpu[2]:.3f} iso={dg_cpu[4]:.3f} cf={dg_cpu[10]:.3f}"
            elif cfg.repr_mode == "simplicial_infonce":
                rep_str = f"simpKL={dg_cpu[2]:.3f} marg={dg_cpu[4]:.3f} nce=({dg_cpu[9]:.2f},{dg_cpu[10]:.2f})"
            else:
                rep_str = f"genKin={dg_cpu[3]:.3f}"
            print(
                f"[{cfg.algo_name} | {tasks[e]} | seed={seed}] step={env_steps[e]}/{eff_budget} "
                f"IQM={ev['iqm_return']:.2f} Mean={ev['mean_return']:.2f}±{ev['std_return']:.1f}{succ_str} | "
                f"V={dt_cpu[0]:.1f} {rep_str} bestEp={archive.best_return(e):.1f} "
                f"gn=({dg_cpu[6]:.2f},{dg_cpu[7]:.2f},{dg_cpu[8]:.2f}) "
                f"SPS={joint_sps:.0f} ({ms_per_grad:.2f}ms/it) t={elapsed:.1f}s",
                flush=True,
            )

        if save_result and (smoke_steps_per_task is None) and (tasks[e] in TASK_SPECS) and is_target_adaptation:
            save_run_result(
                algo_name=cfg.algo_name,
                task_id=tasks[e],
                seed=seed,
                checkpoints=checkpoints_per_task[e],
                config=build_config_payload(e),
                extra_metrics={
                    "adaptation_budget_steps": eff_budget,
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
                    "final_jepa_lat_loss": float(dg_cpu[2]),
                    "final_gen_kin_loss": float(dg_cpu[3]),
                    "final_vicreg_sigreg_loss": float(dg_cpu[4]),
                    **(loaded_pretrain_meta or {}),
                },
                results_root=results_root,
            )

    # Main Online Interaction & Foundation Learning Loop
    for tick in range(1, macro_ticks + 1):
        in_warmup = tick <= warmup_ticks

        for _sub in range(vec_steps):
            for e in range(E):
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
                    rg = ensure_rollout_graph()
                    if rg is not None:
                        rg.replay()
                    else:
                        _rollout_forward_static()
                    acts_all_np = act_col_out_gpu.cpu().numpy().astype(np.float32)
                    devs_all_np = dev_col_out_gpu.cpu().numpy().astype(np.float32)

            # Fire all E vectorized environments concurrently across worker processes!
            for e in range(E):
                da = act_dims[e]
                vec_envs[e].step_async(acts_all_np[e, :, :da])

            for e in range(E):
                do = obs_dims[e]
                da = act_dims[e]
                cur_o = cur_obs_list[e]
                no_batch, rew_batch, term_batch, trunc_batch, infos = vec_envs[e].step_wait()

                no_batch = np.asarray(no_batch, dtype=np.float32)
                rew_b = np.asarray(rew_batch, dtype=np.float32)
                term_bool = np.asarray(term_batch, dtype=bool)
                trunc_bool = np.asarray(trunc_batch, dtype=bool)
                done_b = term_bool | trunc_bool
                term_b = term_bool.astype(np.float32)

                obs_pad = np.zeros((N_envs, D_O_MAX), dtype=np.float32)
                next_obs_pad = np.zeros((N_envs, D_O_MAX), dtype=np.float32)
                act_pad = np.zeros((N_envs, D_A_MAX), dtype=np.float32)
                obs_pad[:, :do] = cur_o
                act_pad[:, :da] = acts_all_np[e, :, :da]

                final_obs_arr = infos.get("final_obs", None)
                next_loop_o = no_batch.copy()

                for i in range(N_envs):
                    a_exec = acts_all_np[e, i, :da]
                    if done_b[i] and final_obs_arr is not None and final_obs_arr[i] is not None:
                        true_no = np.asarray(final_obs_arr[i], dtype=np.float32)
                    else:
                        true_no = no_batch[i]

                    next_obs_pad[i, :do] = true_no
                    raw_d = true_no - cur_o[i]
                    obs_rms_staging[e].append(true_no)
                    delta_rms_staging[e].append(raw_d)

                    tr_i = ep_track[e][i]
                    prev_d_ep = (
                        np.zeros((do,), dtype=np.float32)
                        if len(tr_i["obs"]) == 0
                        else (cur_o[i] - tr_i["obs"][-1])
                    )
                    tr_i["obs"].append(cur_o[i].copy())
                    tr_i["delta"].append(prev_d_ep.astype(np.float32))
                    tr_i["act"].append(a_exec.copy())
                    tr_i["rew"].append(float(rew_b[i]))

                    if done_b[i]:
                        archive.consider_completed_episode(
                            task_idx=e,
                            ep_obs=np.stack(tr_i["obs"], axis=0),
                            ep_delta=np.stack(tr_i["delta"], axis=0),
                            ep_act=np.stack(tr_i["act"], axis=0),
                            ep_rew=np.asarray(tr_i["rew"], dtype=np.float32),
                            terminated_last=bool(term_bool[i]),
                            truncated_last=bool(trunc_bool[i]),
                        )
                        tr_i["obs"].clear()
                        tr_i["delta"].clear()
                        tr_i["act"].clear()
                        tr_i["rew"].clear()

                        reset_o = no_batch[i]  # AutoresetMode.SAME_STEP already returned reset obs in no_batch[i]!
                        obs_rms_staging[e].append(reset_o)
                        obs_win[e, i].fill(0.0)
                        obs_win[e, i, :, :do] = reset_o[None, :]
                        act_win[e, i].fill(0.0)
                        ar_noise[e, i].fill(0.0)
                        ar_noise[e, i, :da] = rng.standard_normal((da,)).astype(np.float32)
                    else:
                        obs_win[e, i, :-1] = obs_win[e, i, 1:]
                        obs_win[e, i, -1].fill(0.0)
                        obs_win[e, i, -1, :do] = true_no
                        act_win[e, i, :-1] = act_win[e, i, 1:]
                        act_win[e, i, -1].fill(0.0)
                        act_win[e, i, -1, :da] = a_exec

                buffer.add_task_step_batch(
                    e, obs_pad, act_pad, rew_b, next_obs_pad, term_b, done_b, devs_all_np[e]
                )
                cur_obs_list[e] = next_loop_o
                env_steps[e] += N_envs

                if (env_steps[e] % 64 == 0) or (env_steps[e] == eff_budget):
                    if obs_rms_staging[e]:
                        obs_rms_list[e].update(np.stack(obs_rms_staging[e], axis=0))
                        obs_rms_staging[e].clear()
                    if delta_rms_staging[e]:
                        delta_rms_list[e].update(np.stack(delta_rms_staging[e], axis=0))
                        delta_rms_staging[e].clear()
                    sync_task_rms_to_gpu(e)

                if (env_steps[e] % eff_eval_interval == 0) and (env_steps[e] < eff_budget):
                    record_checkpoint(e)

        # Learner Update Cycle at End of Macro-Tick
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
                run_learner_cycle()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                total_learner_sec += time.perf_counter() - t_l0
            total_grad_steps += cfg.iters_per_tick

        if tick == macro_ticks:
            for e in range(E):
                assert env_steps[e] == eff_budget, f"{tasks[e]} steps {env_steps[e]} != {eff_budget}"
                record_checkpoint(e)

    for venv in vec_envs:
        venv.close()

    results: Dict[str, Dict[str, Any]] = {}
    for e, tid in enumerate(tasks):
        ckpts = checkpoints_per_task[e]
        results[tid] = {
            "algo": cfg.algo_name,
            "repr_mode": cfg.repr_mode,
            "task_id": tid,
            "seed": int(seed),
            "final_iqm_return": float(ckpts[-1]["iqm_return"]),
            "final_mean_return": float(ckpts[-1]["mean_return"]),
            "wall_time_sec": float(ckpts[-1]["wall_time_sec"]),
            "checkpoints": ckpts,
        }

    if save_ckpt_path is not None:
        save_foundation_checkpoint(
            ckpt_path=save_ckpt_path,
            cfg=cfg,
            seed=seed,
            source_tasks=tasks,
            backbone=backbone,
            tokenizer=tokenizer,
            world_core=world_core,
            backbone_targ=backbone_targ,
            world_targ=world_targ,
            pretrain_metrics=results,
        )
        json_meta_path = save_ckpt_path.with_suffix(".json")
        with open(json_meta_path, "w") as f:
            json.dump(
                {
                    "algo_name": cfg.algo_name,
                    "repr_mode": cfg.repr_mode,
                    "seed": int(seed),
                    "budget_per_task": eff_budget,
                    "source_tasks": tasks,
                    "results": results,
                },
                f,
                indent=2,
            )
        if verbose:
            print(f"[Saved Foundation Checkpoint] -> {save_ckpt_path}", flush=True)

    return results


# ---------------------------------------------------------------------------
# Stage 2: Step-10,000 Early Few-Episode Frozen-Backbone Representation Probe
# ---------------------------------------------------------------------------


def _compute_effective_rank(feats: torch.Tensor) -> Tuple[float, float]:
    """
    Roy & Vetterli (2007) Effective Rank `exp(-sum p_i log p_i)` where `p_i = sigma_i / sum sigma_j`
    are normalized singular values of centered features `[N, D]`, plus top-10 variance fraction.
    """
    x = feats.float() - feats.float().mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(x)
    sv = torch.clamp(sv, min=1e-10)
    p = sv / sv.sum()
    ent = -(p * torch.log(p)).sum().item()
    erank = float(math.exp(ent))
    var_sv = sv.pow(2)
    top10_frac = float((var_sv[:10].sum() / (var_sv.sum() + 1e-12)).item())
    return erank, top10_frac


def _closed_form_ridge_r2(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    ridge_lambda: float = 10.0,
) -> Tuple[float, float]:
    """Fit closed-form ridge regression on train split and compute held-out R^2 and Pearson r."""
    ones_tr = torch.ones((x_train.shape[0], 1), dtype=torch.float64, device=x_train.device)
    ones_te = torch.ones((x_test.shape[0], 1), dtype=torch.float64, device=x_test.device)
    Xtr = torch.cat([x_train.double(), ones_tr], dim=-1)
    Xte = torch.cat([x_test.double(), ones_te], dim=-1)
    Ytr = y_train.double()
    Yte = y_test.double()

    D1 = Xtr.shape[1]
    reg = torch.eye(D1, dtype=torch.float64, device=Xtr.device) * float(ridge_lambda)
    reg[-1, -1] = 1e-6  # unpenalized intercept
    W = torch.linalg.solve(Xtr.t() @ Xtr + reg, Xtr.t() @ Ytr)
    Yhat = Xte @ W

    ss_res = (Yte - Yhat).pow(2).sum(dim=0)
    y_mean = Yte.mean(dim=0, keepdim=True)
    ss_tot = (Yte - y_mean).pow(2).sum(dim=0)
    valid_dims = ss_tot > 1e-6
    if valid_dims.any():
        r2_per_dim = 1.0 - (ss_res[valid_dims] / ss_tot[valid_dims])
        # Clamp extreme negative outliers on near-constant coordinates while preserving exact ranking
        r2 = float(torch.clamp(r2_per_dim, min=-1.0, max=1.0).mean().item())
    else:
        r2 = 0.0

    # Average coordinate Pearson correlation
    yc = Yte[:, valid_dims] - Yte[:, valid_dims].mean(dim=0, keepdim=True)
    hc = Yhat[:, valid_dims] - Yhat[:, valid_dims].mean(dim=0, keepdim=True)
    num = (yc * hc).sum(dim=0)
    den = torch.sqrt(yc.pow(2).sum(dim=0) * hc.pow(2).sum(dim=0) + 1e-12)
    corr = float((num / den).mean().item()) if valid_dims.any() else 0.0
    return r2, corr


def run_10k_representation_probe(
    jepa_ckpt_paths: Dict[int, Path],
    gen_ckpt_paths: Dict[int, Path],
    simplicial_ckpt_paths: Optional[Dict[int, Path]] = None,
    target_tasks: Sequence[str] = TARGET_TASKS,
    seeds: Sequence[int] = (0, 1, 2),
    probe_steps: int = 10_000,
    align_iters: int = 350,
    cfg: JEPATransferConfig = JEPATransferConfig(),
    out_json_path: Path = RESULTS_ROOT / "jepa_transfer_linear_probe_10k.json",
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Step-10,000 Early Few-Episode Frozen-Backbone Representation Transfer Probe across 4 Conditions:
      - `simplicial_infonce` (Non-Regression Simplicial CE + Action/Transition InfoNCE + Outcome Spectrum)
      - `jepa_pretrained`    (L2-Regression Multi-Step JEPA + VICReg/SIGReg)
      - `gen_pretrained`     (L2 Generative Multi-Step Observation Reconstruction)
      - `random_init`        (Scratch untrained backbone)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N_envs = 8
    assert probe_steps % N_envs == 0
    steps_per_env = probe_steps // N_envs
    L_live = cfg.live_len
    K_max = 5

    cond_keys = ["jepa_pretrained", "gen_pretrained", "random_init"]
    if simplicial_ckpt_paths:
        cond_keys = ["simplicial_infonce"] + cond_keys

    all_records: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        tid: {ck: [] for ck in cond_keys} for tid in target_tasks
    }

    for tid in target_tasks:
        for seed in seeds:
            set_global_seed(seed * 100 + 7)
            envs = [make_study_env(tid, seed=seed * 10_000 + 503 + i * 997) for i in range(N_envs)]
            d_o = int(envs[0].observation_space.shape[0])
            d_a = int(envs[0].action_space.shape[0])

            obs_buf = np.zeros((N_envs, steps_per_env, d_o), dtype=np.float32)
            nobs_buf = np.zeros((N_envs, steps_per_env, d_o), dtype=np.float32)
            act_buf = np.zeros((N_envs, steps_per_env, d_a), dtype=np.float32)
            rew_buf = np.zeros((N_envs, steps_per_env), dtype=np.float32)
            done_buf = np.zeros((N_envs, steps_per_env), dtype=bool)
            ep_start_buf = np.zeros((N_envs, steps_per_env), dtype=np.int64)
            ep_end_buf = np.full((N_envs, steps_per_env), steps_per_env - 1, dtype=np.int64)

            cur_ep_s = np.zeros((N_envs,), dtype=np.int64)
            cur_o = np.stack(
                [env.reset(seed=seed * 10_000 + 503 + i * 997)[0] for i, env in enumerate(envs)],
                axis=0,
            ).astype(np.float32)

            rng = np.random.default_rng(seed * 9137 + 19)
            ar_rhos = np.linspace(cfg.ar1_rho_min, cfg.ar1_rho_max, N_envs, dtype=np.float32)[:, None]
            ar_innovs = np.sqrt(np.maximum(1.0 - ar_rhos * ar_rhos, 0.0)).astype(np.float32)
            ar_noise = rng.standard_normal((N_envs, d_a)).astype(np.float32)

            obs_rms = RunningMeanStd(shape=(d_o,), clip=cfg.obs_clip)
            delta_rms = ZeroCenteredRMS(shape=(d_o,), clip=cfg.delta_clip)
            obs_rms.update(cur_o)

            for t in range(steps_per_env):
                ar_noise = ar_rhos * ar_noise + ar_innovs * rng.standard_normal((N_envs, d_a)).astype(np.float32)
                acts = np.tanh(1.15 * ar_noise).astype(np.float32)
                obs_buf[:, t] = cur_o
                act_buf[:, t] = acts
                ep_start_buf[:, t] = cur_ep_s

                next_o = cur_o.copy()
                for i, env in enumerate(envs):
                    no, r, term, trunc, _ = env.step(acts[i])
                    nobs_buf[i, t] = no
                    rew_buf[i, t] = float(r)
                    done = bool(term or trunc)
                    done_buf[i, t] = done
                    obs_rms.update(no)
                    delta_rms.update(no - cur_o[i])
                    if done:
                        ep_end_buf[i, cur_ep_s[i] : t + 1] = t
                        cur_ep_s[i] = t + 1
                        ro, _ = env.reset()
                        next_o[i] = ro
                        obs_rms.update(ro)
                        ar_noise[i] = rng.standard_normal((d_a,)).astype(np.float32)
                    else:
                        next_o[i] = no
                cur_o = next_o

            for env in envs:
                env.close()

            # Compute 100-step within-episode discounted return G_t^{(gamma)} for every (env, t)
            mc_ret_buf = np.zeros((N_envs, steps_per_env), dtype=np.float32)
            for i in range(N_envs):
                running = 0.0
                for t in range(steps_per_env - 1, -1, -1):
                    if t < steps_per_env - 1 and done_buf[i, t]:
                        running = float(rew_buf[i, t])
                    else:
                        running = float(rew_buf[i, t]) + cfg.gamma * running
                    mc_ret_buf[i, t] = running

            # Build valid multi-step causal sequence dataset (strictly interior transitions with k=5 future steps!)
            om = obs_rms.mean.astype(np.float32)
            ois = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).astype(np.float32)
            dirms = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).astype(np.float32)

            def build_split_tensors(t_lo: int, t_hi: int) -> Dict[str, torch.Tensor]:
                x_seq_list = []      # [N_s, L_live + 3, 2*d_o + d_a]
                a_fut_list = []      # [N_s, K_max, d_a]
                y_fut1_list = []     # [N_s, 2*d_o]
                y_fut3_list = []     # [N_s, 2*d_o]
                y_fut5_list = []     # [N_s, 2*d_o]
                y_ret_list = []      # [N_s, 1]

                for i in range(N_envs):
                    for t in range(t_lo, min(t_hi, steps_per_env - K_max)):
                        e_end = int(ep_end_buf[i, t])
                        if t + K_max - 1 > e_end:
                            continue
                        s_st = int(ep_start_buf[i, t])
                        idxs_o = np.maximum(np.arange(t - L_live, t + 1), s_st)
                        o_hist = obs_buf[i, idxs_o]
                        o_next3 = nobs_buf[i, t : t + 3]
                        o_cat = np.concatenate([o_hist, o_next3], axis=0)

                        no_seq = np.clip((o_cat[1:] - om) * ois, -cfg.obs_clip, cfg.obs_clip)
                        nd_seq = np.clip((o_cat[1:] - o_cat[:-1]) * dirms, -cfg.delta_clip, cfg.delta_clip)

                        prev_a_seq = np.zeros((L_live + 3, d_a), dtype=np.float32)
                        for k_l, tau in enumerate(range(t - L_live + 1, t + 4)):
                            if tau - 1 >= s_st:
                                prev_a_seq[k_l] = act_buf[i, tau - 1]

                        x_seq = np.concatenate([no_seq, nd_seq, prev_a_seq], axis=-1)
                        a_fut = act_buf[i, t : t + K_max]

                        def _fut_kin(step_k: int) -> np.ndarray:
                            o_k = nobs_buf[i, t + step_k - 1]
                            o_prev = obs_buf[i, t + step_k - 1]
                            no_k = np.clip((o_k - om) * ois, -cfg.obs_clip, cfg.obs_clip)
                            nd_k = np.clip((o_k - o_prev) * dirms, -cfg.delta_clip, cfg.delta_clip)
                            return np.concatenate([no_k, nd_k], axis=-1)

                        x_seq_list.append(x_seq)
                        a_fut_list.append(a_fut)
                        y_fut1_list.append(_fut_kin(1))
                        y_fut3_list.append(_fut_kin(3))
                        y_fut5_list.append(_fut_kin(5))
                        y_ret_list.append([mc_ret_buf[i, t]])

                return {
                    "x_seq": torch.from_numpy(np.stack(x_seq_list, axis=0)).to(device),
                    "a_fut": torch.from_numpy(np.stack(a_fut_list, axis=0)).to(device),
                    "y_fut1": torch.from_numpy(np.stack(y_fut1_list, axis=0)).to(device),
                    "y_fut3": torch.from_numpy(np.stack(y_fut3_list, axis=0)).to(device),
                    "y_fut5": torch.from_numpy(np.stack(y_fut5_list, axis=0)).to(device),
                    "y_ret": torch.from_numpy(np.asarray(y_ret_list, dtype=np.float32)).to(device),
                }

            split_t = int(0.75 * steps_per_env)
            tr_data = build_split_tensors(0, split_t - 10)
            te_data = build_split_tensors(split_t + 10, steps_per_env)
            N_tr = tr_data["x_seq"].shape[0]
            N_te = te_data["x_seq"].shape[0]

            # Evaluate all frozen backbone conditions on this EXACT same 10k dataset
            j_ckpt = jepa_ckpt_paths[int(seed)] if int(seed) in jepa_ckpt_paths else next(iter(jepa_ckpt_paths.values()))
            g_ckpt = gen_ckpt_paths[int(seed)] if int(seed) in gen_ckpt_paths else next(iter(gen_ckpt_paths.values()))
            cond_list: List[Tuple[str, Optional[Path], bool]] = []
            if simplicial_ckpt_paths:
                s_ckpt = (
                    simplicial_ckpt_paths[int(seed)]
                    if int(seed) in simplicial_ckpt_paths
                    else next(iter(simplicial_ckpt_paths.values()))
                )
                cond_list.append(("simplicial_infonce", s_ckpt, True))
            cond_list.extend(
                [
                    ("jepa_pretrained", j_ckpt, False),
                    ("gen_pretrained", g_ckpt, False),
                    ("random_init", None, False),
                ]
            )

            for cond_name, ckpt_p, is_simp_c in cond_list:
                set_global_seed(seed * 1000 + 99)
                obs_m = torch.ones((1, d_o), dtype=torch.float32, device=device)
                act_m = torch.ones((1, d_a), dtype=torch.float32, device=device)
                kin_m = torch.ones((1, 2 * d_o), dtype=torch.float32, device=device)

                backbone = SplitRoPEFoundationTransformer(
                    d_model=cfg.d_model,
                    n_layers=cfg.n_layers,
                    n_heads=cfg.n_heads,
                    n_rope_heads=cfg.n_rope_heads,
                    d_ff=cfg.d_ff,
                    m_ctx=cfg.m_ctx,
                    w_layer=cfg.w_layer,
                    use_simplicial=is_simp_c,
                    simp_groups=cfg.simp_groups,
                    simp_vertices=cfg.simp_vertices,
                    simp_logit_scale=cfg.simp_logit_scale,
                ).to(device)
                tokenizer_tmp = MultiEmbodimentTokenizer(
                    obs_masks=obs_m, act_masks=act_m, d_model=cfg.d_model, tok_hidden=cfg.tok_hidden, m_ctx=cfg.m_ctx
                ).to(device)
                world_core = UniversalLatentWorldCore(
                    kin_masks=kin_m,
                    act_masks=act_m,
                    d_model=cfg.d_model,
                    univ_act_dim=cfg.phys_act_dim,
                    task_emb_dim=cfg.phys_task_dim,
                    hidden_dim=cfg.phys_hidden_dim,
                    adapter_hidden=cfg.phys_adapter_hidden,
                    ensemble_size=cfg.phys_ensemble,
                    num_blocks=cfg.num_blocks,
                    rew_bins=cfg.rew_bins,
                    v_bins=cfg.q_bins,
                    has_decoder=False,
                    use_simplicial=is_simp_c,
                    simp_groups=cfg.simp_groups,
                    simp_vertices=cfg.simp_vertices,
                ).to(device)

                if ckpt_p is not None:
                    payload = torch.load(ckpt_p, map_location=device, weights_only=False)
                    backbone.load_state_dict(payload["backbone"], strict=True)
                    uni_tok = payload["tokenizer_universal"]
                    with torch.no_grad():
                        tokenizer_tmp.live_type_emb.copy_(uni_tok["live_type_emb"].to(device))
                        tokenizer_tmp.null_ctx_emb.copy_(uni_tok["null_ctx_emb"].to(device))
                    world_core.shared_dynamics_modules().load_state_dict(
                        payload["world_shared_dynamics"], strict=True
                    )
                    if "world_shared_extra" in payload:
                        with torch.no_grad():
                            for k_ex, p_ex in world_core.shared_extra_tensors().items():
                                p_ex.copy_(payload["world_shared_extra"][k_ex].to(device))

                # FREEZE Backbone and Universal Dynamics Core 100%!
                for p in backbone.parameters():
                    p.requires_grad_(False)
                for p in world_core.shared_parameters():
                    p.requires_grad_(False)
                backbone.eval()
                world_core.eval()

                null_ctx_tok = tokenizer_tmp.null_ctx_emb.detach().squeeze(0)  # [1, m_ctx, d_model]
                live_type_tok = tokenizer_tmp.live_type_emb.detach().squeeze(0)  # [1, 1, d_model]

                # Fit ONLY a strictly linear kinematic input projection W_in: [norm_o, norm_delta_o] -> R^{d_model}
                # (excluding prev_a so f_{t+1} has ZERO direct copy of a_t and all inverse/steering R^2 reflects
                # true physical state dynamics!), linear action projection W_act, and mean-action baseline e_act_bar!
                d_kin_in = 2 * d_o
                lin_in = nn.Linear(d_kin_in, cfg.d_model, bias=True).to(device)
                nn.init.orthogonal_(lin_in.weight, gain=1.0)
                nn.init.zeros_(lin_in.bias)
                bar_params = (
                    list(world_core.e_act_bar_ln.parameters())
                    + list(world_core.e_act_bar_fc1.parameters())
                    + list(world_core.e_act_bar_fc2.parameters())
                )
                for p in list(world_core.act_proj.parameters()) + bar_params:
                    p.requires_grad_(True)

                probe_opt = torch.optim.AdamW(
                    list(lin_in.parameters()) + list(world_core.act_proj.parameters()) + bar_params,
                    lr=1e-3,
                    weight_decay=1e-4,
                )

                B_p = min(256, N_tr)
                probe_labels = torch.arange(B_p, device=device, dtype=torch.long)
                inv_v_p = 1.0 / float(cfg.simp_vertices)
                scale_v_p = math.sqrt(float(cfg.simp_vertices))
                for _it in range(align_iters):
                    idx = torch.randint(0, N_tr, (B_p,), device=device)
                    xs = tr_data["x_seq"][idx, : L_live + 1, :d_kin_in]
                    a0 = tr_data["a_fut"][idx, 0]

                    live_all = lin_in(xs) + live_type_tok
                    ctx_b = null_ctx_tok.expand(B_p, -1, -1)
                    f_seq, log_seq = backbone.forward_with_logits(torch.cat([ctx_b, live_all], dim=1))
                    f_t = f_seq[:, cfg.m_ctx + L_live - 1]
                    f_tp1 = f_seq[:, cfg.m_ctx + L_live].detach()

                    u0_emb = world_core.embed_action(a0.unsqueeze(0)).squeeze(0)
                    u0_bar = world_core.predict_expected_action_emb(f_t.detach())
                    bar_loss = (u0_bar - u0_emb.detach()).pow(2).mean()

                    z0_ens = f_t.unsqueeze(0).unsqueeze(1).expand(cfg.phys_ensemble, 1, B_p, cfg.d_model)
                    a0_ens = a0.unsqueeze(0).unsqueeze(1).expand(cfg.phys_ensemble, 1, B_p, d_a)
                    z1_pred, _, _ = world_core.step(z0_ens, a0_ens)

                    if is_simp_c and log_seq is not None:
                        p_t = F.softmax(log_seq[:, cfg.m_ctx + L_live - 1], dim=-1)
                        p_marg = p_t.mean(dim=0)
                        marg_kl = (
                            p_marg * (torch.log(torch.clamp(p_marg, min=1e-8)) + math.log(float(cfg.simp_vertices)))
                        ).sum(dim=-1).mean()
                        q_tp1 = F.softmax(log_seq[:, cfg.m_ctx + L_live].detach() / cfg.simp_targ_temp, dim=-1)
                        p_pred1 = torch.clamp(z1_pred.squeeze(1) / scale_v_p + inv_v_p, 1e-7, 1.0).view(
                            cfg.phys_ensemble, B_p, cfg.simp_groups, cfg.simp_vertices
                        )
                        simp_kl = (
                            q_tp1.unsqueeze(0)
                            * (torch.log(torch.clamp(q_tp1.unsqueeze(0), min=1e-7)) - torch.log(p_pred1))
                        ).sum(dim=-1).mean()

                        k_a0 = l2_norm_safe(world_core.act_proj(a0.unsqueeze(0)).squeeze(0), dim=-1)
                        q_inv = l2_norm_safe(world_core.predict_inverse_raw(f_t.detach(), f_tp1), dim=-1)
                        nce_act = F.cross_entropy((q_inv @ k_a0.t()) / cfg.act_infonce_temp, probe_labels)
                        loss = (
                            1.5 * simp_kl
                            + 1.5 * marg_kl
                            + 0.25 * (nce_act + world_core.action_proj_orthogonality_loss())
                            + 0.50 * bar_loss
                        )
                    else:
                        jepa_1step = (z1_pred.squeeze(1) - f_tp1.unsqueeze(0)).pow(2).mean()
                        u0_inv = world_core.predict_inverse_action_emb(f_t.detach(), f_tp1)
                        inv_align = (u0_emb - u0_inv.detach()).pow(2).mean() + world_core.action_proj_orthogonality_loss()
                        centered = f_t - f_t.mean(dim=0, keepdim=True)
                        std_f = torch.sqrt(centered.var(dim=0, unbiased=False) + 1e-4)
                        var_hinge = F.relu(0.75 - std_f).mean()
                        loss = jepa_1step + 0.25 * inv_align + 0.50 * bar_loss + 0.35 * var_hinge

                    probe_opt.zero_grad()
                    loss.backward()
                    probe_opt.step()

                # Extract frozen multi-step rolled-out features (steered, passive, and counterfactual)
                @torch.no_grad()
                def _extract_split_features(split_d: Dict[str, torch.Tensor], with_attn: bool = False):
                    N_s = split_d["x_seq"].shape[0]
                    f0_l, f1_l, f3_l = [], [], []
                    z1_l, z3_l, z5_l = [], [], []
                    zp1_l, zp3_l = [], []
                    attn_acc: List[Dict[str, Any]] = []
                    chunk = 512
                    for s0 in range(0, N_s, chunk):
                        s1 = min(N_s, s0 + chunk)
                        nb = s1 - s0
                        xs_all = split_d["x_seq"][s0:s1, :, :d_kin_in]  # [nb, L_live + 3, 2*d_o] pure kinematics!
                        af_c = split_d["a_fut"][s0:s1]

                        toks_all = torch.cat(
                            [null_ctx_tok.expand(nb, -1, -1), lin_in(xs_all) + live_type_tok], dim=1
                        )
                        f_seq_all = backbone(toks_all)
                        f_c = f_seq_all[:, cfg.m_ctx + L_live - 1]
                        f_1_true = f_seq_all[:, cfg.m_ctx + L_live]
                        f_3_true = f_seq_all[:, cfg.m_ctx + L_live + 2]

                        if with_attn:
                            _, a_st = backbone.forward_with_attention_stats(
                                toks_all[:, : cfg.m_ctx + L_live]
                            )
                            attn_acc.append(a_st)

                        f0_l.append(f_c)
                        f1_l.append(f_1_true)
                        f3_l.append(f_3_true)

                        # Action-steered rollout (zero_innovation=False) vs Pure Passive rollout (zero_innovation=True)
                        zc = f_c.unsqueeze(0).unsqueeze(1).expand(cfg.phys_ensemble, 1, nb, cfg.d_model)
                        zp = zc.clone()
                        z_steps = []
                        zp_steps = []
                        for k_s in range(K_max):
                            ak_c = af_c[:, k_s].unsqueeze(0).unsqueeze(1).expand(cfg.phys_ensemble, 1, nb, d_a)
                            zc, _, _ = world_core.step(zc, ak_c)
                            z_steps.append(zc.mean(dim=0).squeeze(0))
                            if k_s < 3:
                                zp, _, _, _, _ = world_core.step_with_components(zp, None, zero_innovation=True)
                                zp_steps.append(zp.mean(dim=0).squeeze(0))

                        z1_l.append(z_steps[0])
                        z3_l.append(z_steps[2])
                        z5_l.append(z_steps[4])
                        zp1_l.append(zp_steps[0])
                        zp3_l.append(zp_steps[2])

                    attn_summary = {}
                    if attn_acc:
                        for k_a in [
                            "attn_entropy_rope_nats",
                            "attn_entropy_ctx_nats",
                            "attn_entropy_rope_norm",
                            "attn_entropy_ctx_norm",
                            "attn_entropy_all_norm",
                        ]:
                            attn_summary[k_a] = float(np.mean([d[k_a] for d in attn_acc]))
                        attn_summary["rope_entropy_by_layer"] = attn_acc[0]["rope_entropy_by_layer"]
                        attn_summary["ctx_entropy_by_layer"] = attn_acc[0]["ctx_entropy_by_layer"]
                    return {
                        "f0": torch.cat(f0_l, dim=0),
                        "f1_true": torch.cat(f1_l, dim=0),
                        "f3_true": torch.cat(f3_l, dim=0),
                        "z1": torch.cat(z1_l, dim=0),
                        "z3": torch.cat(z3_l, dim=0),
                        "z5": torch.cat(z5_l, dim=0),
                        "zp1": torch.cat(zp1_l, dim=0),
                        "zp3": torch.cat(zp3_l, dim=0),
                        "attn": attn_summary,
                    }

                tr_f = _extract_split_features(tr_data, with_attn=False)
                te_f = _extract_split_features(te_data, with_attn=True)
                f_tr, z1_tr, z3_tr, z5_tr = tr_f["f0"], tr_f["z1"], tr_f["z3"], tr_f["z5"]
                f_te, z1_te, z3_te, z5_te = te_f["f0"], te_f["z1"], te_f["z3"], te_f["z5"]
                attn_te = te_f["attn"]

                r2_f1, _ = _closed_form_ridge_r2(
                    torch.cat([f_tr, z1_tr], dim=-1), tr_data["y_fut1"],
                    torch.cat([f_te, z1_te], dim=-1), te_data["y_fut1"],
                )
                r2_f3, _ = _closed_form_ridge_r2(
                    torch.cat([f_tr, z3_tr], dim=-1), tr_data["y_fut3"],
                    torch.cat([f_te, z3_te], dim=-1), te_data["y_fut3"],
                )
                r2_f5, _ = _closed_form_ridge_r2(
                    torch.cat([f_tr, z5_tr], dim=-1), tr_data["y_fut5"],
                    torch.cat([f_te, z5_te], dim=-1), te_data["y_fut5"],
                )
                r2_ret, corr_ret = _closed_form_ridge_r2(
                    f_tr, tr_data["y_ret"], f_te, te_data["y_ret"], ridge_lambda=25.0
                )

                # --- Explicit Counterfactual Action-Steerability R^2 Metrics ---
                # (1) Passive-subtracted Latent Action-Steering R^2 (k=1 and k=3):
                #     How accurately action-steered innovation (z_steer_k - z_pas_k) predicts true
                #     target passive-subtracted latent displacement (f_{t+k} - z_pas_k) on held-out episodes!
                steer_pred_tr_1 = z1_tr - tr_f["zp1"]
                steer_true_tr_1 = tr_f["f1_true"] - tr_f["zp1"]
                steer_pred_te_1 = z1_te - te_f["zp1"]
                steer_true_te_1 = te_f["f1_true"] - te_f["zp1"]
                steer_r2_k1, _ = _closed_form_ridge_r2(
                    steer_pred_tr_1, steer_true_tr_1, steer_pred_te_1, steer_true_te_1, ridge_lambda=15.0
                )

                steer_pred_tr_3 = z3_tr - tr_f["zp3"]
                steer_true_tr_3 = tr_f["f3_true"] - tr_f["zp3"]
                steer_pred_te_3 = z3_te - te_f["zp3"]
                steer_true_te_3 = te_f["f3_true"] - te_f["zp3"]
                steer_r2_k3, _ = _closed_form_ridge_r2(
                    steer_pred_tr_3, steer_true_tr_3, steer_pred_te_3, steer_true_te_3, ridge_lambda=15.0
                )

                # (2) Counterfactual Action Cycle-Steerability R^2 (`cf_action_steer_r2` & `cf_univ_cycle_r2`):
                #     Fit linear inverse dynamics W_inv: [f_t, l2_norm(f_{t+1} - f_t)] -> a_t on REAL train transitions;
                #     then inject random COUNTERFACTUAL actions a^{cf} into the frozen predictor on held-out test
                #     states f_te, and measure held-out R^2 of recovering a^{cf} from [f_te, l2_norm(z_hat(f_te, a^{cf}) - zp_pas_1)]
                #     as well as universal cycle R^2 of I_shared(f_te, z_hat(f_te, a^{cf})) -> e_act(a^{cf})!
                with torch.no_grad():
                    dz_real_tr = l2_norm_safe(tr_f["f1_true"] - tr_f["zp1"], dim=-1) * math.sqrt(float(cfg.d_model))
                    dz_real_te = l2_norm_safe(te_f["f1_true"] - te_f["zp1"], dim=-1) * math.sqrt(float(cfg.d_model))
                    x_inv_tr = torch.cat([f_tr, dz_real_tr], dim=-1)
                    x_inv_te_real = torch.cat([f_te, dz_real_te], dim=-1)
                    y_act_tr = tr_data["a_fut"][:, 0]
                    y_act_te_real = te_data["a_fut"][:, 0]
                    real_inv_r2, _ = _closed_form_ridge_r2(
                        x_inv_tr, y_act_tr, x_inv_te_real, y_act_te_real, ridge_lambda=10.0
                    )

                    gen_cf = torch.Generator(device=device)
                    gen_cf.manual_seed(int(seed) * 31337 + 17)
                    a_cf_te = 2.0 * torch.rand((N_te, d_a), generator=gen_cf, device=device, dtype=torch.float32) - 1.0
                    z_cf_list = []
                    for s0 in range(0, N_te, 512):
                        s1 = min(N_te, s0 + 512)
                        nb = s1 - s0
                        z0_c = f_te[s0:s1].unsqueeze(0).unsqueeze(1).expand(cfg.phys_ensemble, 1, nb, cfg.d_model)
                        acf_c = a_cf_te[s0:s1].unsqueeze(0).unsqueeze(1).expand(cfg.phys_ensemble, 1, nb, d_a)
                        z1_cf_c, _, _ = world_core.step(z0_c, acf_c)
                        z_cf_list.append(z1_cf_c.mean(dim=0).squeeze(0))
                    z1_cf_te = torch.cat(z_cf_list, dim=0)
                    dz_cf_te = l2_norm_safe(z1_cf_te - te_f["zp1"], dim=-1) * math.sqrt(float(cfg.d_model))
                    x_inv_te_cf = torch.cat([f_te, dz_cf_te], dim=-1)
                    cf_action_steer_r2, cf_action_steer_corr = _closed_form_ridge_r2(
                        x_inv_tr, y_act_tr, x_inv_te_cf, a_cf_te, ridge_lambda=10.0
                    )

                    u_cf_true = world_core.embed_action(a_cf_te.unsqueeze(0)).squeeze(0)
                    u_cf_pred = world_core.predict_inverse_action_emb(f_te, z1_cf_te)
                    ss_res_u = (u_cf_true - u_cf_pred).pow(2).sum(dim=0)
                    ss_tot_u = (u_cf_true - u_cf_true.mean(dim=0, keepdim=True)).pow(2).sum(dim=0)
                    val_u = ss_tot_u > 1e-5
                    cf_univ_cycle_r2 = (
                        float(torch.clamp(1.0 - ss_res_u[val_u] / ss_tot_u[val_u], -1.0, 1.0).mean().item())
                        if val_u.any()
                        else 0.0
                    )

                r2_z1_only, _ = _closed_form_ridge_r2(z1_tr, tr_data["y_fut1"], z1_te, te_data["y_fut1"])
                r2_z3_only, _ = _closed_form_ridge_r2(z3_tr, tr_data["y_fut3"], z3_te, te_data["y_fut3"])
                r2_z5_only, _ = _closed_form_ridge_r2(z5_tr, tr_data["y_fut5"], z5_te, te_data["y_fut5"])

                erank, top10_var = _compute_effective_rank(f_te)

                rec = {
                    "task_id": tid,
                    "seed": int(seed),
                    "condition": cond_name,
                    "probe_steps": int(probe_steps),
                    "n_train": int(N_tr),
                    "n_test": int(N_te),
                    "r2_fut1_state": round(r2_f1, 4),
                    "r2_fut3_state": round(r2_f3, 4),
                    "r2_fut5_state": round(r2_f5, 4),
                    "r2_multistep_mean": round(float((r2_f1 + r2_f3 + r2_f5) / 3.0), 4),
                    "r2_z_only_multistep": round(float((r2_z1_only + r2_z3_only + r2_z5_only) / 3.0), 4),
                    "r2_mc_return": round(r2_ret, 4),
                    "corr_mc_return": round(corr_ret, 4),
                    "steer_delta_f_r2_k1": round(steer_r2_k1, 4),
                    "steer_delta_f_r2_k3": round(steer_r2_k3, 4),
                    "steer_delta_f_r2_mean": round(float(0.5 * (steer_r2_k1 + steer_r2_k3)), 4),
                    "real_inv_dyn_r2": round(real_inv_r2, 4),
                    "cf_action_steer_r2": round(cf_action_steer_r2, 4),
                    "cf_action_steer_corr": round(cf_action_steer_corr, 4),
                    "cf_univ_cycle_r2": round(cf_univ_cycle_r2, 4),
                    "effective_rank_384": round(erank, 2),
                    "top10_sv_var_frac": round(top10_var, 4),
                    **attn_te,
                }
                all_records[tid][cond_name].append(rec)
                if verbose:
                    print(
                        f"[Probe@10k | {tid:18s} | seed={seed} | {cond_name:18s}] "
                        f"FutR2={rec['r2_multistep_mean']:.3f} (zOnly={rec['r2_z_only_multistep']:.3f}) | "
                        f"RetR2={r2_ret:.3f} | SteerDeltaR2=({steer_r2_k1:.3f}/{steer_r2_k3:.3f}) | "
                        f"CF-SteerR2={cf_action_steer_r2:.3f} | eRank={erank:.1f}/384 | "
                        f"AttnEnt=({attn_te['attn_entropy_rope_nats']:.3f}/{attn_te['attn_entropy_ctx_nats']:.3f})",
                        flush=True,
                    )

    # Aggregate across seeds per (task_id, condition) and overall across 4 unseen tasks
    summary_by_task: Dict[str, Dict[str, Any]] = {}
    overall_by_cond: Dict[str, Dict[str, float]] = {}
    metric_keys = [
        "r2_fut1_state",
        "r2_fut3_state",
        "r2_fut5_state",
        "r2_multistep_mean",
        "r2_z_only_multistep",
        "r2_mc_return",
        "corr_mc_return",
        "steer_delta_f_r2_k1",
        "steer_delta_f_r2_k3",
        "steer_delta_f_r2_mean",
        "real_inv_dyn_r2",
        "cf_action_steer_r2",
        "cf_action_steer_corr",
        "cf_univ_cycle_r2",
        "effective_rank_384",
        "top10_sv_var_frac",
        "attn_entropy_rope_nats",
        "attn_entropy_ctx_nats",
        "attn_entropy_rope_norm",
        "attn_entropy_ctx_norm",
        "attn_entropy_all_norm",
    ]
    for tid in target_tasks:
        summary_by_task[tid] = {}
        for cond_name in cond_keys:
            recs = all_records[tid][cond_name]
            agg_m = {}
            for mk in metric_keys:
                vals = np.asarray([r[mk] for r in recs], dtype=np.float64)
                agg_m[f"{mk}_mean"] = round(float(np.mean(vals)), 4)
                agg_m[f"{mk}_std"] = round(float(np.std(vals)), 4)
            summary_by_task[tid][cond_name] = agg_m

    for cond_name in cond_keys:
        overall_by_cond[cond_name] = {}
        for mk in metric_keys:
            vals = [summary_by_task[tid][cond_name][f"{mk}_mean"] for tid in target_tasks]
            overall_by_cond[cond_name][mk] = round(float(np.mean(vals)), 4)

    out_payload = {
        "probe_steps": int(probe_steps),
        "align_iters": int(align_iters),
        "target_tasks": list(target_tasks),
        "seeds": [int(s) for s in seeds],
        "overall_mean_across_unseen_tasks": overall_by_cond,
        "by_task": summary_by_task,
        "raw_records": all_records,
    }
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w") as f:
        json.dump(out_payload, f, indent=2)
    if verbose:
        print(f"[Saved Step-10k Representation Probe Summary] -> {out_json_path}", flush=True)
    return out_payload


# ---------------------------------------------------------------------------
# Stage 4: Quantitative Unseen-Task Adaptation Curve & AULC Speedup Summary
# ---------------------------------------------------------------------------


def summarize_transfer_study(
    results_root: Path = RESULTS_ROOT,
    max_step: int = 150_000,
    out_json_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Aggregate all 4 conditions (`transfer_jepa_pretrained`, `transfer_gen_pretrained`,
    `transfer_scratch_transformer`, and `ppo_gae` truncated strictly to `step <= 150,000`)
    across the 4 Unseen Target Tasks and seeds 0, 1, 2.
    """
    conditions = [
        "transfer_simplicial_infonce",
        "transfer_jepa_pretrained",
        "transfer_gen_pretrained",
        "transfer_scratch_transformer",
        "ppo_gae",
    ]
    ckpt_grid = [0, 25_000, 50_000, 75_000, 100_000, 125_000, 150_000]
    summary: Dict[str, Any] = {"max_step": max_step, "tasks": {}, "cross_task_normalized": {}}

    for tid in TARGET_TASKS:
        summary["tasks"][tid] = {}
        for cond in conditions:
            cond_dir = results_root / cond
            files = sorted(cond_dir.glob(f"{tid}_seed*.json"))
            if not files:
                continue
            runs = [json.loads(p.read_text()) for p in files]

            seed_finals_mean = []
            seed_finals_iqm = []
            seed_aulcs_mean = []
            seed_aulcs_iqm = []
            seed_walls = []
            step_to_means: Dict[int, List[float]] = {st: [] for st in ckpt_grid}
            step_to_iqms: Dict[int, List[float]] = {st: [] for st in ckpt_grid}
            step_to_succs: Dict[int, List[float]] = {st: [] for st in ckpt_grid}

            for r in runs:
                ckpts = [c for c in r["checkpoints"] if int(c["step"]) <= max_step]
                if not ckpts:
                    continue
                steps = np.asarray([c["step"] for c in ckpts], dtype=np.float64)
                means = np.asarray([c["mean_return"] for c in ckpts], dtype=np.float64)
                iqms = np.asarray([c["iqm_return"] for c in ckpts], dtype=np.float64)
                aulc_m = float(np.trapezoid(means, steps) / max(steps[-1] - steps[0], 1.0))
                aulc_i = float(np.trapezoid(iqms, steps) / max(steps[-1] - steps[0], 1.0))
                seed_finals_mean.append(float(means[-1]))
                seed_finals_iqm.append(float(iqms[-1]))
                seed_aulcs_mean.append(aulc_m)
                seed_aulcs_iqm.append(aulc_i)
                seed_walls.append(float(ckpts[-1].get("wall_time_sec", 0.0)))
                for c in ckpts:
                    st = int(c["step"])
                    if st in step_to_means:
                        step_to_means[st].append(float(c["mean_return"]))
                        step_to_iqms[st].append(float(c["iqm_return"]))
                        if "success_rate" in c:
                            step_to_succs[st].append(float(c["success_rate"]))

            f_mean_arr = np.asarray(seed_finals_mean, dtype=np.float64)
            aulc_m_arr = np.asarray(seed_aulcs_mean, dtype=np.float64)
            iqm_pt, iqm_lo, iqm_hi = bootstrap_ci(f_mean_arr, compute_iqm)

            curve_dict = {}
            for st in ckpt_grid:
                if step_to_means[st]:
                    arr_m = np.asarray(step_to_means[st], dtype=np.float64)
                    arr_i = np.asarray(step_to_iqms[st], dtype=np.float64)
                    entry: Dict[str, Any] = {
                        "iqm_across_seeds": round(compute_iqm(arr_m), 2),
                        "mean_of_seed_iqms": round(float(np.mean(arr_i)), 2),
                        "mean": round(float(np.mean(arr_m)), 2),
                        "std": round(float(np.std(arr_m)), 2),
                        "n_seeds": len(arr_m),
                    }
                    if step_to_succs[st]:
                        entry["success_rate_mean"] = round(float(np.mean(step_to_succs[st])), 4)
                    curve_dict[str(st)] = entry

            summary["tasks"][tid][cond] = {
                "n_seeds": len(f_mean_arr),
                "final_150k_iqm": round(iqm_pt, 2),
                "final_150k_iqm_ci95": [round(iqm_lo, 2), round(iqm_hi, 2)],
                "final_150k_mean": round(float(np.mean(f_mean_arr)), 2),
                "final_150k_std": round(float(np.std(f_mean_arr)), 2),
                "aulc_150k_iqm": round(compute_iqm(aulc_m_arr), 2),
                "aulc_150k_mean": round(float(np.mean(aulc_m_arr)), 2),
                "aulc_150k_std": round(float(np.std(aulc_m_arr)), 2),
                "mean_wall_time_150k_sec": round(float(np.mean(seed_walls)), 2),
                "curve": curve_dict,
            }

        # Compute direct AULC & Final-150k speedups/ratios across all paradigms
        t_d = summary["tasks"][tid]
        ratios = {}
        for lead_tag, lead_key in [
            ("simp", "transfer_simplicial_infonce"),
            ("jepa", "transfer_jepa_pretrained"),
        ]:
            if lead_key in t_d:
                l_aulc = t_d[lead_key]["aulc_150k_mean"]
                l_fin = t_d[lead_key]["final_150k_mean"]
                for ref in (
                    "transfer_jepa_pretrained",
                    "transfer_gen_pretrained",
                    "transfer_scratch_transformer",
                    "ppo_gae",
                ):
                    if ref != lead_key and ref in t_d:
                        r_aulc = t_d[ref]["aulc_150k_mean"]
                        r_fin = t_d[ref]["final_150k_mean"]
                        ratios[f"{lead_tag}_vs_{ref}_aulc_ratio"] = round(l_aulc / max(abs(r_aulc), 1.0), 3)
                        ratios[f"{lead_tag}_vs_{ref}_final_ratio"] = round(l_fin / max(abs(r_fin), 1.0), 3)
                        ratios[f"{lead_tag}_minus_{ref}_aulc_delta"] = round(l_aulc - r_aulc, 2)
                        ratios[f"{lead_tag}_minus_{ref}_final_delta"] = round(l_fin - r_fin, 2)
        summary["tasks"][tid]["comparisons"] = ratios

    if out_json_path is None:
        out_json_path = results_root / "jepa_transfer_study_summary.json"
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Saved Transfer Study Master Summary] -> {out_json_path}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Controlled Cross-Embodiment JEPA Pretraining -> Unseen Transfer Study")
    p.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["pretrain", "probe10k", "adapt", "summarize"],
    )
    p.add_argument(
        "--pretrain-mode",
        type=str,
        default="jepa",
        choices=["jepa", "gen", "simplicial_infonce"],
        help="For --stage pretrain: 'jepa' | 'gen' | 'simplicial_infonce'",
    )
    p.add_argument(
        "--condition",
        type=str,
        default="jepa",
        choices=["jepa", "gen", "scratch", "simplicial_infonce"],
        help="For --stage adapt: 'jepa' | 'gen' | 'scratch' | 'simplicial_infonce'",
    )
    p.add_argument("--tasks", type=str, nargs="+", default=TARGET_TASKS, help="Target tasks for adaptation/probe")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Random seeds")
    p.add_argument(
        "--ckpt-dir",
        type=str,
        default=str(RESULTS_ROOT / "jepa_transfer_ckpts"),
        help="Directory storing pretrained foundation checkpoints",
    )
    p.add_argument("--pretrain-steps", type=int, default=250_000, help="Steps per source task during pretraining")
    p.add_argument("--adapt-steps", type=int, default=150_000, help="Adaptation steps per held-out target task")
    p.add_argument("--probe-steps", type=int, default=10_000, help="Warmup steps for frozen-backbone probe")
    p.add_argument("--smoke-steps", type=int, default=None, help="Smoke-test step override (e.g., 2000)")
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument("--sync-envs", action="store_true")
    p.add_argument("--no-save", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "pretrain":
        mode = args.pretrain_mode
        algo_name = f"pretrain8_{mode}"
        cfg = JEPATransferConfig(
            algo_name=algo_name,
            repr_mode=mode,
            num_envs=10,
            vec_steps_per_tick=2,      # 20 env steps/task/tick -> 12,500 ticks for 250,000 steps/task
            iters_per_tick=2,          # 25,000 updates across 8 source tasks concurrently
            batch_size_per_task=128,   # 256 seqs/task * 8 = 2,048 seqs/tick in bf16 SDPA
            warmup_steps_per_task=4_000,
            backbone_lr_scale=0.50,    # 0.5x backbone LR during 8-source pretraining
            eval_episodes=4,           # Fast 4-ep source-task tracking; target adaptation uses full 16-ep protocol.py!
            use_cuda_graph=not args.no_cuda_graph,
            async_envs=not args.sync_envs,
        )
        for seed in args.seeds:
            suffix = f"_smoke{args.smoke_steps}" if args.smoke_steps is not None else ""
            ckpt_path = ckpt_dir / f"pretrain_{mode}_seed{seed}{suffix}.pt"
            run_foundation_training(
                task_ids=SOURCE_TASKS,
                budget_per_task=int(args.pretrain_steps),
                eval_interval_per_task=125_000,
                seed=int(seed),
                cfg=cfg,
                pretrained_ckpt_path=None,
                save_ckpt_path=ckpt_path if not args.no_save else None,
                is_target_adaptation=False,
                smoke_steps_per_task=args.smoke_steps,
                save_result=False,
                verbose=True,
            )

    elif args.stage == "probe10k":
        suffix = f"_smoke{args.smoke_steps}" if args.smoke_steps is not None else ""
        jepa_ckpts: Dict[int, Path] = {}
        gen_ckpts: Dict[int, Path] = {}
        simp_ckpts: Dict[int, Path] = {}
        for s in args.seeds:
            jp = ckpt_dir / f"pretrain_jepa_seed{s}{suffix}.pt"
            gp = ckpt_dir / f"pretrain_gen_seed{s}{suffix}.pt"
            sp = ckpt_dir / f"pretrain_simplicial_infonce_seed{s}{suffix}.pt"
            if not jp.exists():
                jp = ckpt_dir / f"pretrain_jepa_seed0{suffix}.pt"
            if not gp.exists():
                gp = ckpt_dir / f"pretrain_gen_seed0{suffix}.pt"
            if not sp.exists():
                sp = ckpt_dir / f"pretrain_simplicial_infonce_seed0{suffix}.pt"
            assert jp.exists(), f"Missing JEPA checkpoint {jp}"
            assert gp.exists(), f"Missing Generative checkpoint {gp}"
            jepa_ckpts[int(s)] = jp
            gen_ckpts[int(s)] = gp
            if sp.exists():
                simp_ckpts[int(s)] = sp

        eff_probe_steps = int(args.smoke_steps) if args.smoke_steps is not None else int(args.probe_steps)
        out_p = (
            ckpt_dir / f"probe10k_smoke{eff_probe_steps}.json"
            if args.smoke_steps is not None
            else RESULTS_ROOT / "jepa_transfer_linear_probe_10k.json"
        )
        run_10k_representation_probe(
            jepa_ckpt_paths=jepa_ckpts,
            gen_ckpt_paths=gen_ckpts,
            simplicial_ckpt_paths=simp_ckpts if simp_ckpts else None,
            target_tasks=args.tasks,
            seeds=args.seeds,
            probe_steps=eff_probe_steps,
            align_iters=80 if args.smoke_steps is not None else 350,
            out_json_path=out_p,
            verbose=True,
        )

    elif args.stage == "adapt":
        cond = args.condition
        algo_map = {
            "jepa": "transfer_jepa_pretrained",
            "gen": "transfer_gen_pretrained",
            "scratch": "transfer_scratch_transformer",
            "simplicial_infonce": "transfer_simplicial_infonce",
        }
        algo_name = algo_map[cond]
        adapt_repr_mode = "simplicial_infonce" if cond == "simplicial_infonce" else "jepa"
        cfg = JEPATransferConfig(
            algo_name=algo_name,
            repr_mode=adapt_repr_mode,
            num_envs=8,
            vec_steps_per_tick=2,      # 16 env steps/tick -> 9,375 ticks for 150,000 steps
            iters_per_tick=3,          # 28,125 critic/actor updates in 150k steps (UTD = 0.1875)
            batch_size_per_task=192,
            warmup_steps_per_task=3_200,
            backbone_lr_scale=0.30,    # 0.3x lower backbone LR to preserve pretrained causal attention heads!
            use_cuda_graph=not args.no_cuda_graph,
            async_envs=not args.sync_envs,
        )
        suffix = f"_smoke{args.smoke_steps}" if args.smoke_steps is not None else ""
        for seed in args.seeds:
            if cond == "scratch":
                ckpt_p = None
            else:
                cand = ckpt_dir / f"pretrain_{cond}_seed{seed}{suffix}.pt"
                if not cand.exists():
                    cand = ckpt_dir / f"pretrain_{cond}_seed0{suffix}.pt"
                assert cand.exists(), f"Missing pretrained checkpoint: {cand}"
                ckpt_p = cand

            for tid in args.tasks:
                assert tid in TARGET_TASKS, (
                    f"Target task '{tid}' must be one of the 4 held-out unseen tasks {TARGET_TASKS}!"
                )
                run_foundation_training(
                    task_ids=[tid],
                    budget_per_task=int(args.adapt_steps),
                    eval_interval_per_task=25_000,
                    seed=int(seed),
                    cfg=cfg,
                    pretrained_ckpt_path=ckpt_p,
                    save_ckpt_path=None,
                    is_target_adaptation=True,
                    smoke_steps_per_task=args.smoke_steps,
                    save_result=(not args.no_save) and (args.smoke_steps is None),
                    verbose=True,
                )

    elif args.stage == "summarize":
        summarize_transfer_study(results_root=RESULTS_ROOT, max_step=int(args.adapt_steps))


if __name__ == "__main__":
    main()
