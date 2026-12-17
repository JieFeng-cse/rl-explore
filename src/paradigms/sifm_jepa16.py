"""
SIFM-JEPA-16 (`algo_name="sifm_jepa16"`):
16-Task Multi-Domain Decoder-Free Action-Steerable Control-JEPA & Adaptive Self-Context Foundation Model.

Trains ONE shared bf16 Causal & Adaptive Self-Context Transformer + Universal Action-Steerable
Control-JEPA simultaneously across ALL 16 heterogeneous continuous-control embodiments (`T1-T16`:
5D CartPole up to 348D Humanoid and 223D/38-DoF Articulated Dog, 5 Meta-World robot arm skills,
quadruped/cheetah locomotion, contact spinner, sparse reacher, 50-step delayed Hopper, velocity-masked
Walker2d, latent-physics shifting HalfCheetah, and compound velocity-masked + 20-step delayed 3D Ant).

Three Core Architectural & Scaling Upgrades over Round-3 `sifm_joint8`:
1. Universal Decoder-Free Multi-Step Action-Steerable Control-JEPA + Dual-Space VICReg Isotropy:
   - Eliminates per-task raw observation reconstruction decoders (`0` reconstruction parameters),
     fusing instantaneous kinematics/action-queue `pd_t` and Transformer context `f_t` into universal
     hyperspherical JEPA state `z_t = Pi_S(Enc(pd_t, f_t)) in sqrt(256) * S^{255}` supervised
     strictly in latent space against EMA target `z_{t+k}^{ema}` across `k = 1, 2, 3`.
   - Prevents the continuous-control JEPA passive-inertia shortcut via exact drift/steering decomposition:
       z_hat_{t+1} = Pi_S( z_t + sg(d_passive(z_t)) + G_steer(z_t, e_act(a_t) - sg(e_bar_act(z_t))) )
     where `d_passive(z_t)` fits action-marginalized drift, `e_bar_act(z_t)` centers state-expected
     actions, and zero-preserving `G_steer(z_t, 0) === 0` fits pure action-induced innovation residuals.
   - Enforces full-rank action controllability across 1D-38D embodiments via Real Latent Action-Effect
     Inverse Dynamics `I_shared(z_t, z_{t+1}) -> e_act(a_t)` PLUS weight-detached Counterfactual
     Action-Steering Cycle Consistency `I_shared^{sg}(sg(z_t), z_hat_{t+1}^{cf}) -> e_act(a^{cf})`.
   - Prevents spherical collapse and task-centroid collapse via joint 16-task + within-task VICReg
     Variance-Covariance Isotropy on BOTH `f_t` and `z_t` (`std_glob >= 1.0`, `std_within >= 0.75`,
     off-diagonal `Cov^2 -> 0`).

2. Convex `no_selfctx <-> joint_ctx` Learned Regime-Adaptive Self-Context Gate `g_ctx in [0, 1]`:
   - Task-ID-free per-layer, per-head sigmoid gate conditioned on live Transformer sequence state +
     6D kinematic and transition-dynamics cosine agreement `cos(Delta_o_live, Delta_o_elite)`.
   - Convexly interpolates strictly between pure-live causal attention (`g_ctx = 0`, exact `sifm_no_selfctx`)
     and joint softmax elite+live attention (`g_ctx = 1`, exact `sifm_joint8`), preventing forced
     bad-archive injection while closing automatically when unobserved physics shifts disagree.

3. Doubled Per-Task UTD (`0.100` on 500k, `0.167` on 300k; `50,000` updates/task) + Floor Entropy Guard
   (`alpha >= 0.004` when `S_Q < 0.5`) + High-Resolution 255-Bin Dueling Critic + 16-Worker CPU Pool:
   - Eliminates `sifm_joint8`'s `0.05` UTD starvation on 500k `humanoid` & `dmc_humanoid_walk` (`2.0x`
     more updates per task in `12,500` lockstep macro-ticks) while preserving pure `1 / S_Q` scale
     consistency (preventing `Sq/Sa` dual-scale `alpha` inflation).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import asdict, dataclass
import math
import multiprocessing as mp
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
from src.envs.suite_ext16 import (
    ALL_TASKS_16,
    BASE_TASKS_8,
    EXPANSION_TASKS_8,
    EXT16_TASK_SPECS,
    evaluate_ext16_policy,
    make_ext16_env,
    save_ext16_result,
)
from src.eval.protocol import RESULTS_ROOT, EvalActor


@dataclass(frozen=True)
class SIFMJEPA16Config:
    algo_name: str = "sifm_jepa16"
    use_self_context: bool = True
    use_adaptive_ctx_gate: bool = True

    # Shared Causal & Convex-Gated Adaptive Self-Context Transformer Foundation Backbone (bf16 SDPA)
    d_model: int = 384
    n_layers: int = 4
    n_heads: int = 6          # head_dim = 64
    n_rope_heads: int = 4     # 4 local RoPE kinematic heads + 2 convex-gated self-context heads
    d_ff: int = 1024          # SwiGLU intermediate width
    w_layer: int = 4          # Exact 4-layer causal live receptive field L = 1 + 4*(4-1) = 13 steps
    m_ctx: int = 4            # 4 self-retrieved in-context elite milestone tokens
    agree_dim: int = 6        # Kinematic + transition-dynamics cosine agreement descriptor
    tok_hidden: int = 88
    f_ctrl_radius: float = math.sqrt(32.0)

    # Self-Discovered Online Elite Trajectory Frontier Archive (Zero External Demos)
    elite_max_episodes: int = 16
    elite_milestones_per_ep: int = 8  # 16 * 8 = 128 candidate milestones per embodiment

    # Universal Decoder-Free Action-Steerable Control-JEPA (`z_t in sqrt(256) * S^{255}`, 0 decoders!)
    jepa_latent_dim: int = 256
    jepa_act_dim: int = 64            # >= max(d_a)=38 so orthonormal action embedding is full-rank!
    jepa_task_dim: int = 32
    jepa_hidden_dim: int = 256
    jepa_adapter_hidden: int = 96
    jepa_ensemble: int = 2
    jepa_horizon: int = 3
    vicreg_var_weight: float = 0.75
    vicreg_cov_weight: float = 0.03
    cf_cycle_weight: float = 0.60
    inv_dyn_weight: float = 0.60

    # Batched Zero-Interference Control & 255-Bin Policy-Centered Dueling Critic Trunks
    control_hidden_dim: int = 144
    duel_hidden_dim: int = 116
    num_blocks: int = 2

    # Blended Direct Dueling + 3-Step Action-Steerable Universal JEPA Vector Control
    jepa_grad_blend: float = 0.40
    det_centerline_weight: float = 0.25
    beta_unc: float = 0.12

    # Multi-Horizon Exploratory-Deviation Retrace Distributional Credit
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

    q_bins: int = 255                 # 70% finer origin-to-tail resolution than sifm_joint8's 151 bins!
    q_symlog_max: float = 12.3
    q_atom_scale: float = 0.04        # Covers [-8787.8, +8787.8] with 0.0039 fine origin spacing
    rew_bins: int = 101
    rew_symlog_max: float = 10.0
    rew_atom_scale: float = 0.05
    target_smooth_eps: float = 0.04
    min_ret_scale: float = 0.05

    # Lockstep 12,500-Tick Doubled-UTD Schedule (50,000 updates/task: UTD=0.100 on 500k, 0.167 on 300k!)
    lr: float = 3e-4
    backbone_lr_scale: float = 0.5
    alpha_lr: float = 1e-3
    tau: float = 0.005
    actor_ema_tau: float = 0.004
    max_grad_norm: float = 10.0
    batch_size_per_task: int = 80     # 4 * 80 = 320 seqs/task/tick (exact match to sifm_joint8's 320!)
    num_envs: int = 8
    macro_ticks: int = 12_500         # 12500*(5*8)=500k for T1-T2; 12500*(3*8)=300k for T3-T16
    iters_per_tick: int = 4           # 50,000 updates/task (2.0x sifm_joint8 -> UTD=0.100 on 500k!)
    warmup_frac: float = 4_000.0 / 300_000.0
    recent_window_per_env: int = 3_000
    recent_batch_frac: float = 0.60
    use_cuda_graph: bool = True
    parallel_env_workers: bool = True
    eval_parallel_threads: int = 8

    # Staggered AR(1) Coherent Exploration & Floor-Guarded Sublinear Target Entropy
    ar1_rho_min: float = 0.25
    ar1_rho_max: float = 0.90
    min_expl_std: float = 0.06
    log_std_min: float = -5.0
    log_std_max: float = 0.5
    ent_base: float = -0.45
    ent_log_coef: float = -0.10
    ent_min_per_dim: float = -0.72    # Prevents 38D Dog & 21D Humanoid Walk extreme negative target entropy
    init_alpha: float = 0.012
    floor_guard_alpha: float = 0.004  # Enforces alpha >= 0.004 whenever S_Q < 0.5
    floor_guard_sq_thresh: float = 0.50
    min_alpha: float = 1e-4
    max_alpha: float = 0.25
    obs_clip: float = 10.0
    delta_clip: float = 5.0
    eval_episodes: int = 16

    @property
    def live_len(self) -> int:
        return 1 + self.n_layers * (self.w_layer - 1)


def _cpu_task_env_worker(
    conn: Any,
    task_id: str,
    num_envs: int,
    base_seed: int,
) -> None:
    """Isolated pure-CPU environment worker (`CUDA_VISIBLE_DEVICES=""`, zero GPU footprint)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("MUJOCO_GL", "egl")

    from src.envs.suite_ext16 import make_ext16_env

    envs = [make_ext16_env(task_id, seed=base_seed + i * 997) for i in range(num_envs)]
    obs_dim = int(envs[0].observation_space.shape[0])

    try:
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "reset_all":
                init_o = np.empty((num_envs, obs_dim), dtype=np.float32)
                for i, env in enumerate(envs):
                    o, _ = env.reset(seed=base_seed + i * 997)
                    init_o[i] = o
                conn.send(init_o)
            elif cmd == "step":
                acts = msg[1]
                no_b = np.empty((num_envs, obs_dim), dtype=np.float32)
                reset_o_b = np.empty((num_envs, obs_dim), dtype=np.float32)
                rew_b = np.empty((num_envs,), dtype=np.float32)
                term_b = np.empty((num_envs,), dtype=np.float32)
                trunc_b = np.empty((num_envs,), dtype=bool)
                done_b = np.empty((num_envs,), dtype=bool)
                for i, env in enumerate(envs):
                    no, r, term, trunc, _ = env.step(acts[i])
                    no_b[i] = no
                    rew_b[i] = float(r)
                    term_b[i] = 1.0 if term else 0.0
                    trunc_b[i] = bool(trunc)
                    done = bool(term or trunc)
                    done_b[i] = done
                    if done:
                        ro, _ = env.reset()
                        reset_o_b[i] = ro
                    else:
                        reset_o_b[i] = no
                conn.send((no_b, reset_o_b, rew_b, term_b, trunc_b, done_b))
            elif cmd == "close":
                for env in envs:
                    env.close()
                conn.close()
                break
    except EOFError:
        for env in envs:
            env.close()


class ParallelMultiTaskEnvPool:
    """Manages E persistent pure-CPU worker processes (`spawn` context, zero GPU footprint)."""

    def __init__(
        self,
        tasks: Sequence[str],
        num_envs: int,
        seed: int,
        parallel: bool = True,
    ):
        self.tasks = list(tasks)
        self.E = len(self.tasks)
        self.N = int(num_envs)
        self.parallel = bool(parallel and self.E > 1)
        self.obs_dims: List[int] = []
        self.act_dims: List[int] = []

        for tid in self.tasks:
            probe = make_ext16_env(tid, seed=0)
            self.obs_dims.append(int(probe.observation_space.shape[0]))
            self.act_dims.append(int(probe.action_space.shape[0]))
            probe.close()

        self._procs: List[Any] = []
        self._conns: List[Any] = []
        self._local_envs: List[List[Any]] = []
        self._base_seeds = [seed * 10_000 + e * 101 + 1 for e in range(self.E)]

        if self.parallel:
            ctx = mp.get_context("spawn")
            for e, tid in enumerate(self.tasks):
                parent_conn, child_conn = ctx.Pipe()
                proc = ctx.Process(
                    target=_cpu_task_env_worker,
                    args=(child_conn, tid, self.N, self._base_seeds[e]),
                    daemon=True,
                )
                proc.start()
                child_conn.close()
                self._procs.append(proc)
                self._conns.append(parent_conn)
        else:
            for e, tid in enumerate(self.tasks):
                bseed = self._base_seeds[e]
                self._local_envs.append(
                    [make_ext16_env(tid, seed=bseed + i * 997) for i in range(self.N)]
                )

    def reset_all(self) -> List[np.ndarray]:
        if self.parallel:
            for conn in self._conns:
                conn.send(("reset_all",))
            return [conn.recv() for conn in self._conns]
        out: List[np.ndarray] = []
        for e in range(self.E):
            bseed = self._base_seeds[e]
            init_o = np.stack(
                [env.reset(seed=bseed + i * 997)[0] for i, env in enumerate(self._local_envs[e])],
                axis=0,
            ).astype(np.float32)
            out.append(init_o)
        return out

    def step_active(
        self,
        active_e: Sequence[int],
        acts_all_np: np.ndarray,
    ) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        if self.parallel:
            for e in active_e:
                da = self.act_dims[e]
                self._conns[e].send(("step", np.ascontiguousarray(acts_all_np[e, :, :da], dtype=np.float32)))
            return {e: self._conns[e].recv() for e in active_e}

        results: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for e in active_e:
            do = self.obs_dims[e]
            da = self.act_dims[e]
            no_b = np.empty((self.N, do), dtype=np.float32)
            ro_b = np.empty((self.N, do), dtype=np.float32)
            rew_b = np.empty((self.N,), dtype=np.float32)
            term_b = np.empty((self.N,), dtype=np.float32)
            trunc_b = np.empty((self.N,), dtype=bool)
            done_b = np.empty((self.N,), dtype=bool)
            for i, env in enumerate(self._local_envs[e]):
                no, r, term, trunc, _ = env.step(acts_all_np[e, i, :da])
                no_b[i] = no
                rew_b[i] = float(r)
                term_b[i] = 1.0 if term else 0.0
                trunc_b[i] = bool(trunc)
                done = bool(term or trunc)
                done_b[i] = done
                if done:
                    ro, _ = env.reset()
                    ro_b[i] = ro
                else:
                    ro_b[i] = no
            results[e] = (no_b, ro_b, rew_b, term_b, trunc_b, done_b)
        return results

    def close(self) -> None:
        if self.parallel:
            for conn in self._conns:
                try:
                    conn.send(("close",))
                except Exception:
                    pass
            for proc in self._procs:
                proc.join(timeout=3.0)
                if proc.is_alive():
                    proc.terminate()
            self._conns.clear()
            self._procs.clear()
        else:
            for t_envs in self._local_envs:
                for env in t_envs:
                    env.close()
            self._local_envs.clear()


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
    """
    Batched multi-embodiment linear projection via single cuBLAS `torch.baddbmm` over E tasks.
    Initializes orthogonal weights strictly within each task's true active `(d_in_e, d_out_e)`
    subspace and enforces exact zero-masking on padded inactive coordinates.
    """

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
    def __init__(
        self,
        obs_masks: torch.Tensor,
        act_masks: torch.Tensor,
        d_model: int = 384,
        tok_hidden: int = 88,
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
        norm_o: torch.Tensor,
        norm_d: torch.Tensor,
        prev_a: torch.Tensor,
    ) -> torch.Tensor:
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


class SIFMAdaptiveContextBackbone(nn.Module):
    """
    Shared 16-Task 4-Layer Pre-RMSNorm + Split-RoPE + SwiGLU bf16 SDPA Transformer
    with Convex `no_selfctx <-> joint_ctx` Learned Regime-Adaptive Self-Context Gating:
      a_assoc = (1 - g_ctx) * SDPA_pure_live + g_ctx * SDPA_joint_ctx_plus_live
    Guarantees natural joint-softmax dot-product competition at `g_ctx -> 1` (exact `sifm_joint8`)
    and pure 13-step causal live system-ID at `g_ctx -> 0` (exact `sifm_no_selfctx`)!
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
        agree_dim: int = 6,
        use_adaptive_gate: bool = True,
        max_live: int = 32,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.n_rope = int(n_rope_heads)
        self.n_ctx = int(n_heads - n_rope_heads)
        assert self.n_ctx > 0
        self.head_dim = d_model // n_heads
        self.m_ctx = int(m_ctx)
        self.w_layer = int(w_layer)
        self.agree_dim = int(agree_dim)
        self.use_adaptive_gate = bool(use_adaptive_gate)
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

        max_seq = m_ctx + max_live
        # mask_joint: exact sifm_joint8 mask [1, H, T, T]
        mask_joint = torch.zeros((1, self.n_heads, max_seq, max_seq), dtype=torch.bool)
        for m in range(m_ctx):
            mask_joint[:, :, m, : m + 1] = True
        for idx in range(m_ctx, max_seq):
            lo = max(m_ctx, idx - self.w_layer + 1)
            mask_joint[:, : self.n_rope, idx, lo : idx + 1] = True
            mask_joint[:, self.n_rope :, idx, :m_ctx] = True
            mask_joint[:, self.n_rope :, idx, lo : idx + 1] = True

        # mask_pure_live_assoc: pure live local causal window for the n_ctx associative heads
        mask_live_only = torch.zeros((1, 1, max_live, max_live), dtype=torch.bool)
        for idx in range(max_live):
            lo = max(0, idx - self.w_layer + 1)
            mask_live_only[:, :, idx, lo : idx + 1] = True

        self.register_buffer("mask_joint", mask_joint)
        self.register_buffer("mask_live_only", mask_live_only)

        layers = []
        for _ in range(self.n_layers):
            qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            proj = nn.Linear(d_model, d_model, bias=False)
            w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
            w3 = nn.Linear(d_ff, d_model, bias=False)
            gate_h = nn.Linear(d_model, self.n_ctx, bias=True)
            gate_psi = nn.Linear(agree_dim, self.n_ctx, bias=False)
            nn.init.orthogonal_(qkv.weight, gain=1.0)
            nn.init.orthogonal_(proj.weight, gain=1.0 / math.sqrt(2.0 * self.n_layers))
            nn.init.orthogonal_(w12.weight, gain=math.sqrt(2.0))
            nn.init.orthogonal_(w3.weight, gain=1.0 / math.sqrt(2.0 * self.n_layers))
            nn.init.orthogonal_(gate_h.weight, gain=0.1)
            nn.init.constant_(gate_h.bias, 0.4)  # Init sigmoid(0.4) ~= 0.60 toward joint self-context
            nn.init.orthogonal_(gate_psi.weight, gain=0.5)
            layers.append(
                nn.ModuleDict(
                    {
                        "n1": FastRMSNorm(d_model),
                        "qkv": qkv,
                        "proj": proj,
                        "n2": FastRMSNorm(d_model),
                        "w12": w12,
                        "w3": w3,
                        "gate_h": gate_h,
                        "gate_psi": gate_psi,
                    }
                )
            )
        self.layers = nn.ModuleList(layers)
        self.out_norm = FastRMSNorm(d_model)

    def _run_layers(
        self,
        x: torch.Tensor,
        psi_agree: torch.Tensor,
        ctx_valid_any: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        M = self.m_ctx
        T_live = T - M
        m_joint = self.mask_joint[:, :, :T, :T]
        m_live = self.mask_live_only[:, :, :T_live, :T_live]
        gate_acc = torch.zeros((B, 1), dtype=torch.float32, device=x.device)

        for lyr in self.layers:
            h = lyr["n1"](x)
            q, k, v = lyr["qkv"](h).view(B, T, 3, self.n_heads, self.head_dim).unbind(2)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            q = torch.cat([_apply_rope(q[:, : self.n_rope], cos, sin), q[:, self.n_rope :]], dim=1)
            k = torch.cat([_apply_rope(k[:, : self.n_rope], cos, sin), k[:, self.n_rope :]], dim=1)

            # 1. Joint softmax self-context + live causal SDPA across all heads (exact sifm_joint8)
            a_joint = F.scaled_dot_product_attention(q, k, v, attn_mask=m_joint)

            # 2. Pure-live causal SDPA on associative heads for live tokens (exact sifm_no_selfctx)
            q_assoc_l = q[:, self.n_rope :, M:]
            k_assoc_l = k[:, self.n_rope :, M:]
            v_assoc_l = v[:, self.n_rope :, M:]
            a_pure_live = F.scaled_dot_product_attention(
                q_assoc_l, k_assoc_l, v_assoc_l, attn_mask=m_live
            )

            if self.use_adaptive_gate:
                h_live = h[:, M:]
                g_logits = lyr["gate_h"](h_live) + lyr["gate_psi"](psi_agree).unsqueeze(1)
                g_ctx = torch.sigmoid(g_logits).transpose(1, 2).unsqueeze(-1) * ctx_valid_any.to(x.dtype)
            else:
                g_ctx = torch.ones(
                    (B, self.n_ctx, T_live, 1), dtype=x.dtype, device=x.device
                ) * ctx_valid_any.to(x.dtype)

            a_assoc_blended = (1.0 - g_ctx) * a_pure_live + g_ctx * a_joint[:, self.n_rope :, M:]
            a_live_out = torch.cat([a_joint[:, : self.n_rope, M:], a_assoc_blended], dim=1)
            a_full = torch.cat([a_joint[:, :, :M], a_live_out], dim=2)

            x = x + lyr["proj"](a_full.transpose(1, 2).reshape(B, T, D))
            u, g = lyr["w12"](lyr["n2"](x)).chunk(2, dim=-1)
            x = x + lyr["w3"](F.silu(g) * u)
            gate_acc = gate_acc + g_ctx[:, :, -1, 0].float().mean(dim=1, keepdim=True)

        out = self.out_norm(x).float()
        return sphere_norm_fixed(out, self.sphere_radius), gate_acc / float(self.n_layers)

    def forward_with_gate(
        self,
        tokens: torch.Tensor,
        agree_feat: torch.Tensor,
        ctx_valid_any: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, T, _ = tokens.shape
        if tokens.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x = tokens.to(torch.bfloat16)
                psi = agree_feat.to(torch.bfloat16)
                cos = self.rope_cos[:, :, :T].to(torch.bfloat16)
                sin = self.rope_sin[:, :, :T].to(torch.bfloat16)
                return self._run_layers(x, psi, ctx_valid_any, cos, sin)
        return self._run_layers(
            tokens, agree_feat, ctx_valid_any, self.rope_cos[:, :, :T], self.rope_sin[:, :, :T]
        )

    def forward(
        self,
        tokens: torch.Tensor,
        agree_feat: torch.Tensor,
        ctx_valid_any: torch.Tensor,
    ) -> torch.Tensor:
        f_seq, _ = self.forward_with_gate(tokens, agree_feat, ctx_valid_any)
        return f_seq


class BatchedEnsembleLinear(nn.Module):
    def __init__(
        self,
        ensemble_size: int,
        in_dim: int,
        out_dim: int,
        gain: float = 1.0,
        init_bias: float = 0.0,
        use_bias: bool = True,
    ):
        super().__init__()
        self.use_bias = bool(use_bias)
        self.weight = nn.Parameter(torch.empty(ensemble_size, in_dim, out_dim))
        if self.use_bias:
            self.bias = nn.Parameter(torch.full((ensemble_size, 1, out_dim), float(init_bias)))
        else:
            self.register_parameter("bias", None)
        for m in range(ensemble_size):
            w = torch.empty(out_dim, in_dim)
            if gain > 0.0:
                nn.init.orthogonal_(w, gain=gain)
            else:
                nn.init.zeros_(w)
            self.weight.data[m].copy_(w.t())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_bias and self.bias is not None:
            return torch.baddbmm(self.bias, x, self.weight)
        return torch.bmm(x, self.weight)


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
    def __init__(self, num_tasks: int, hidden_dim: int = 144, num_blocks: int = 2):
        super().__init__()
        self.blocks = nn.ModuleList(
            [BatchedEnsembleSimBaBlock(num_tasks, hidden_dim) for _ in range(num_blocks)]
        )
        self.out_norm = EnsembleLayerNorm(num_tasks, hidden_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)


class UniversalActionSteerableJEPA(nn.Module):
    """
    100% Decoder-Free Shared Multi-Step Action-Steerable Universal Control-JEPA across E=16 tasks.

    Fuses uncompressed `[pd_t, f_t]` into universal latent `z_t in sqrt(256) * S^{255}` with ZERO
    raw observation decoders (`kin_dec` completely absent!), enforcing:
      1. Dimension-Invariant Full-Rank Orthonormal Action Embedding (`u_t in [-1, 1]^64`, `64 >= 38`).
      2. Action-Marginalized Passive Drift + Zero-Preserving Centered Action-Steered Innovation:
         `z_hat_{t+1}^{(m)} = Pi_S( z_t + sg(d_passive(z_t)) + G_steer^{(m)}(z_t, u_t - sg(u_bar(z_t))) )`
         with `G_steer^{(m)}(z_t, 0) === 0` algebraically.
      3. Shared Latent Action-Effect Inverse Head `I_shared(z_t, z_{t+1}) -> u_t` + weight-detached
         Counterfactual Action-Steering Cycle Consistency `I_shared^{sg}(sg(z_t), z_hat_{t+1}^{cf}) -> u^{cf}`.
    """

    def __init__(
        self,
        pd_masks: torch.Tensor,
        act_masks: torch.Tensor,
        act_dims: torch.Tensor,
        d_model: int = 384,
        latent_dim: int = 256,
        univ_act_dim: int = 64,
        task_emb_dim: int = 32,
        hidden_dim: int = 256,
        adapter_hidden: int = 96,
        ensemble_size: int = 2,
        num_blocks: int = 2,
        rew_bins: int = 101,
        v_bins: int = 255,
    ):
        super().__init__()
        E = pd_masks.shape[0]
        self.num_tasks = int(E)
        self.latent_dim = int(latent_dim)
        self.univ_act_dim = int(univ_act_dim)
        self.hidden_dim = int(hidden_dim)
        self.ensemble_size = int(ensemble_size)
        self.sphere_radius = math.sqrt(float(latent_dim))

        ad_mask = torch.ones((E, adapter_hidden), dtype=torch.float32, device=pd_masks.device)
        lat_mask = torch.ones((E, latent_dim), dtype=torch.float32, device=pd_masks.device)
        uact_mask = torch.ones((E, univ_act_dim), dtype=torch.float32, device=pd_masks.device)
        vb_mask = torch.ones((E, v_bins), dtype=torch.float32, device=pd_masks.device)

        # Fused [pd_t, f_t] -> z_t Universal JEPA State Encoder (has EMA target copy; zero obs decoders!)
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

        self.register_buffer("inv_sqrt_da", (1.0 / torch.sqrt(act_dims.float())).view(E, 1, 1))
        self.act_proj = MaskedTaskLinear(act_masks, uact_mask, gain=1.0, use_bias=False)
        self.jepa_task_emb = nn.Parameter(torch.randn(E, 1, task_emb_dim) * 0.05)

        state_in_dim = latent_dim + task_emb_dim

        # 100% Shared Expected Action Baseline e_bar_act(z_t) -> R^{univ_act_dim}
        self.abase_fc1 = nn.Linear(state_in_dim, hidden_dim)
        self.abase_ln = nn.LayerNorm(hidden_dim)
        self.abase_fc2 = nn.Linear(hidden_dim, univ_act_dim)
        nn.init.orthogonal_(self.abase_fc1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.abase_fc1.bias)
        nn.init.orthogonal_(self.abase_fc2.weight, gain=0.1)
        nn.init.zeros_(self.abase_fc2.bias)

        # 100% Shared Action-Marginalized Passive Drift Head d_passive(z_t) -> R^{latent_dim}
        self.pass_fc1 = nn.Linear(state_in_dim, hidden_dim)
        self.pass_ln1 = nn.LayerNorm(hidden_dim)
        self.pass_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.pass_ln2 = nn.LayerNorm(hidden_dim)
        self.pass_out = nn.Linear(hidden_dim, latent_dim)
        nn.init.orthogonal_(self.pass_fc1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.pass_fc1.bias)
        nn.init.orthogonal_(self.pass_fc2.weight, gain=1.0)
        nn.init.zeros_(self.pass_fc2.bias)
        nn.init.orthogonal_(self.pass_out.weight, gain=0.1)
        nn.init.zeros_(self.pass_out.bias)

        # 100% Shared Ensemble State Feature + Zero-Preserving Action-Steered Innovation Operator G_steer
        self.state_in = BatchedEnsembleLinear(ensemble_size, state_in_dim, hidden_dim, gain=math.sqrt(2.0))
        self.state_blocks = nn.ModuleList(
            [BatchedEnsembleSimBaBlock(ensemble_size, hidden_dim) for _ in range(num_blocks)]
        )
        self.state_norm = EnsembleLayerNorm(ensemble_size, hidden_dim)
        self.steer_mod = BatchedEnsembleLinear(ensemble_size, hidden_dim, 2 * hidden_dim, gain=0.5)

        self.steer_u1 = BatchedEnsembleLinear(
            ensemble_size, univ_act_dim, hidden_dim, gain=math.sqrt(2.0), use_bias=False
        )
        self.steer_u2 = BatchedEnsembleLinear(
            ensemble_size, univ_act_dim, hidden_dim, gain=math.sqrt(2.0), use_bias=False
        )
        self.steer_delta = BatchedEnsembleLinear(
            ensemble_size, hidden_dim, latent_dim, gain=0.25, use_bias=False
        )

        # 100% Shared State+Action Reward & Continuation Heads
        self.rc_u = BatchedEnsembleLinear(ensemble_size, univ_act_dim, hidden_dim, gain=math.sqrt(2.0))
        self.rc_block = BatchedEnsembleSimBaBlock(ensemble_size, hidden_dim)
        self.rc_norm = EnsembleLayerNorm(ensemble_size, hidden_dim)
        self.rew_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, rew_bins, gain=0.01)
        self.cont_head = BatchedEnsembleLinear(ensemble_size, hidden_dim, 1, gain=0.1, init_bias=3.0)

        # 100% Shared Latent Action-Effect Inverse Dynamics Head I_shared(z_t, z_{t+1}) -> u_t
        self.inv_fc1 = nn.Linear(3 * latent_dim, hidden_dim)
        self.inv_ln = nn.LayerNorm(hidden_dim)
        self.inv_fc2 = nn.Linear(hidden_dim, univ_act_dim)
        nn.init.orthogonal_(self.inv_fc1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.inv_fc1.bias)
        nn.init.orthogonal_(self.inv_fc2.weight, gain=0.2)
        nn.init.zeros_(self.inv_fc2.bias)

        # Batched Latent Twin Value & Policy-Mirror Rollout Heads (0 observation decoders!)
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
            self.abase_fc1,
            self.abase_ln,
            self.abase_fc2,
            self.pass_fc1,
            self.pass_ln1,
            self.pass_fc2,
            self.pass_ln2,
            self.pass_out,
            self.state_in,
            *self.state_blocks,
            self.state_norm,
            self.steer_mod,
            self.steer_u1,
            self.steer_u2,
            self.steer_delta,
            self.rc_u,
            self.rc_block,
            self.rc_norm,
            self.rew_head,
            self.cont_head,
            self.inv_fc1,
            self.inv_ln,
            self.inv_fc2,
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

    def encode_action(self, a: torch.Tensor) -> torch.Tensor:
        if a.ndim == 3:
            raw = self.act_proj(a) * self.inv_sqrt_da
            return torch.tanh(1.5 * raw)
        M, E, N, _ = a.shape
        a_emn = a.permute(1, 0, 2, 3).reshape(E, M * N, -1)
        raw = self.act_proj(a_emn) * self.inv_sqrt_da
        return torch.tanh(1.5 * raw).reshape(E, M, N, -1).permute(1, 0, 2, 3)

    def _concat_task_emb(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim == 3:
            E, N, _ = z.shape
            te = self.jepa_task_emb.expand(E, N, -1)
            return torch.cat([z, te], dim=-1)
        M, E, N, _ = z.shape
        te = self.jepa_task_emb.unsqueeze(0).expand(M, E, N, -1)
        return torch.cat([z, te], dim=-1)

    def predict_expected_action(self, z: torch.Tensor) -> torch.Tensor:
        inp = self._concat_task_emb(z)
        h = F.silu(self.abase_ln(self.abase_fc1(inp)))
        return torch.tanh(self.abase_fc2(h))

    def predict_passive_drift(self, z: torch.Tensor) -> torch.Tensor:
        inp = self._concat_task_emb(z)
        h1 = F.silu(self.pass_ln1(self.pass_fc1(inp)))
        h2 = h1 + F.silu(self.pass_ln2(self.pass_fc2(h1)))
        return self.pass_out(h2)

    def _encode_state_ens(self, z_ens: torch.Tensor) -> torch.Tensor:
        M, E, N, _ = z_ens.shape
        inp = self._concat_task_emb(z_ens).reshape(M, E * N, -1)
        phi = self.state_in(inp)
        for blk in self.state_blocks:
            phi = blk(phi)
        return self.state_norm(phi)

    def _steered_delta_from_phi(self, phi: torch.Tensor, u_tilde_flat: torch.Tensor) -> torch.Tensor:
        gam, bet = self.steer_mod(phi).chunk(2, dim=-1)
        lin_u = self.steer_u1(u_tilde_flat)
        nonlin_u = F.silu(self.steer_u2(u_tilde_flat))
        mod_u = (1.0 + 0.5 * torch.tanh(gam)) * lin_u + (0.5 * torch.tanh(bet)) * nonlin_u
        return self.steer_delta(mod_u)

    def step(
        self,
        z_ens: torch.Tensor,  # [M, E, N, D_lat]
        a_ens: torch.Tensor,  # [M, E, N, D_A]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        M, E, N, D_lat = z_ens.shape
        u_ens = self.encode_action(a_ens)
        u_bar = self.predict_expected_action(z_ens.detach())
        u_tilde = (u_ens - u_bar.detach()).reshape(M, E * N, -1)

        d_pass = self.predict_passive_drift(scale_grad(z_ens, 0.25))
        z_pass = sphere_norm_fixed(z_ens + d_pass, self.sphere_radius)

        phi = self._encode_state_ens(z_ens)
        g_steer = self._steered_delta_from_phi(phi, u_tilde)
        z_flat = z_ens.reshape(M, E * N, D_lat)
        d_pass_sg = d_pass.detach().reshape(M, E * N, D_lat)
        z_next = sphere_norm_fixed(z_flat + d_pass_sg + g_steer, self.sphere_radius).reshape(M, E, N, D_lat)

        u_flat = u_ens.reshape(M, E * N, -1)
        rc_h = self.rc_norm(self.rc_block(phi + self.rc_u(u_flat)))
        r_logits = self.rew_head(rc_h).reshape(M, E, N, -1)
        c_logits = self.cont_head(rc_h).squeeze(-1).reshape(M, E, N)
        return z_next, z_pass, r_logits, c_logits

    def step_counterfactual(
        self,
        z_0_sg: torch.Tensor,
        a_cf: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        M = self.ensemble_size
        E, N, D_lat = z_0_sg.shape
        u_cf = self.encode_action(a_cf)
        with torch.no_grad():
            u_bar_0 = self.predict_expected_action(z_0_sg)
            d_pass_0 = self.predict_passive_drift(z_0_sg)

        z_ens = z_0_sg.unsqueeze(0).expand(M, -1, -1, -1)
        with torch.no_grad():
            phi_sg = self._encode_state_ens(z_ens)
        u_tilde_cf = (u_cf - u_bar_0).unsqueeze(0).expand(M, -1, -1, -1).reshape(M, E * N, -1)
        g_cf = self._steered_delta_from_phi(phi_sg, u_tilde_cf)
        base_flat = (z_0_sg + d_pass_0).unsqueeze(0).expand(M, -1, -1, -1).reshape(M, E * N, D_lat)
        z_cf = sphere_norm_fixed(base_flat + g_cf, self.sphere_radius).reshape(M, E, N, D_lat)
        return z_cf, u_cf

    def predict_inverse_action(self, z_curr: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z_curr, z_next, z_next - z_curr], dim=-1)
        h = F.silu(self.inv_ln(self.inv_fc1(x)))
        return torch.tanh(self.inv_fc2(h))

    def predict_inverse_action_detached_weights(
        self, z_curr_sg: torch.Tensor, z_next_cf: torch.Tensor
    ) -> torch.Tensor:
        x = torch.cat([z_curr_sg, z_next_cf, z_next_cf - z_curr_sg], dim=-1)
        h = F.linear(x, self.inv_fc1.weight.detach(), self.inv_fc1.bias.detach())
        h = F.layer_norm(
            h, (self.hidden_dim,), self.inv_ln.weight.detach(), self.inv_ln.bias.detach()
        )
        h = F.silu(h)
        out = F.linear(h, self.inv_fc2.weight.detach(), self.inv_fc2.bias.detach())
        return torch.tanh(out)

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

    def conservative_latent_value(self, z: torch.Tensor, v_dist: ScaledExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.predict_value_logits(z)
        v1 = v_dist.decode(l1)
        v2 = v_dist.decode(l2)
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


class SharedDuelingDistributionalCritic(nn.Module):
    """
    255-Bin Fine-Origin Twin Policy-Centered SymExp Logit-Dueling Distributional Critic across E=16 tasks:
      q_{i,logits}(x, a) = v_{i,logits}(x) + a_{i,logits}(x, a) - 0.5 * (a_i(x, a_ref_s) + a_i(x, a_ref_d))
    """

    def __init__(
        self,
        pd_masks: torch.Tensor,
        act_masks: torch.Tensor,
        d_model: int = 384,
        hidden_dim: int = 116,
        num_blocks: int = 2,
        q_bins: int = 255,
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
        pd_2e = torch.cat([pd_kin, pd_kin], dim=0)
        f_2e = torch.cat([f_ctrl, f_ctrl], dim=0)
        v_2e = self.v_head(self.v_trunk(self.v_kin_in(pd_2e) + self.v_f_in(f_2e)))
        return v_2e[: self.num_tasks], v_2e[self.num_tasks :]

    def forward_adv_logits(
        self, pd_kin: torch.Tensor, f_ctrl: torch.Tensor, a: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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


class SharedLocallyLinearActor(nn.Module):
    def __init__(
        self,
        pd_masks: torch.Tensor,
        act_masks: torch.Tensor,
        act_dims: torch.Tensor,
        d_model: int = 384,
        hidden_dim: int = 144,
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

    def retrieve_slice(
        self,
        sl: slice,
        query_no: torch.Tensor,
        query_nd: torch.Tensor,
        obs_mean_gpu: torch.Tensor,
        obs_inv_std_gpu: torch.Tensor,
        delta_inv_rms_gpu: torch.Tensor,
        obs_masks_gpu: torch.Tensor,
        obs_clip: float,
        delta_clip: float,
        use_self_context: bool,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        E_sl, B, _ = query_no.shape
        omask = obs_masks_gpu if obs_masks_gpu.ndim == 3 else obs_masks_gpu.unsqueeze(1)
        raw_o = self.raw_obs[sl]
        raw_d = self.raw_delta[sl]
        act_a = self.act[sl]
        rtg_a = self.rtg[sl]
        rk_a = self.rank_score[sl]
        rz_a = self.rtg_z[sl]
        val_a = self.valid[sl]

        arch_no = torch.clamp((raw_o - obs_mean_gpu) * obs_inv_std_gpu, -obs_clip, obs_clip) * omask
        arch_nd = torch.clamp(raw_d * delta_inv_rms_gpu, -delta_clip, delta_clip) * omask

        q_vec = l2_norm_safe(torch.cat([query_no, 0.5 * query_nd], dim=-1))
        k_vec = l2_norm_safe(torch.cat([arch_no, 0.5 * arch_nd], dim=-1))
        cos_sim = torch.bmm(q_vec, k_vec.transpose(1, 2))

        score = cos_sim + 0.25 * rk_a.unsqueeze(1) + 0.15 * rz_a.unsqueeze(1)
        valid_m = val_a.unsqueeze(1) > 0.5
        masked_score = torch.where(valid_m, score, torch.full_like(score, -1e4))

        attn_w = F.softmax(masked_score.unsqueeze(2) * self.inv_taus, dim=-1)
        w_flat = attn_w.reshape(E_sl, B * self.m_ctx, self.S_tot)

        arch_feat = torch.cat(
            [
                arch_no,
                arch_nd,
                act_a,
                symlog(rtg_a).unsqueeze(-1),
                rk_a.unsqueeze(-1),
            ],
            dim=-1,
        )
        pooled = torch.bmm(w_flat, arch_feat).reshape(E_sl, B, self.m_ctx, -1)
        d0 = self.D_O
        d1 = 2 * self.D_O
        d2 = d1 + self.D_A
        ctx_no = pooled[:, :, :, :d0]
        ctx_nd = pooled[:, :, :, d0:d1]
        ctx_a = pooled[:, :, :, d1:d2]
        ctx_rtg = pooled[:, :, :, d2 : d2 + 1]
        ctx_rank = pooled[:, :, :, d2 + 1 : d2 + 2]

        has_any = val_a.amax(dim=-1).view(E_sl, 1, 1, 1)
        if use_self_context:
            ctx_val_any = has_any.expand(E_sl, B, 1, 1).clone()
            ctx_val = has_any.expand(E_sl, B, self.m_ctx, 1).clone()
        else:
            ctx_val_any = torch.zeros((E_sl, B, 1, 1), dtype=torch.float32, device=query_no.device)
            ctx_val = torch.zeros((E_sl, B, self.m_ctx, 1), dtype=torch.float32, device=query_no.device)

        valid_cos = torch.where(valid_m, cos_sim, torch.full_like(cos_sim, -1.0))
        max_cos_kin = valid_cos.amax(dim=-1, keepdim=True)

        q_kin_m = l2_norm_safe(torch.cat([query_no, 0.5 * query_nd], dim=-1)).unsqueeze(2)
        c_kin_m = l2_norm_safe(torch.cat([ctx_no, 0.5 * ctx_nd], dim=-1))
        slot_cos_kin = (q_kin_m * c_kin_m).sum(dim=-1)
        mean_cos_kin = slot_cos_kin.mean(dim=-1, keepdim=True)
        std_cos_kin = slot_cos_kin.std(dim=-1, unbiased=False, keepdim=True)

        q_dyn_m = l2_norm_safe(query_nd).unsqueeze(2)
        c_dyn_m = l2_norm_safe(ctx_nd)
        mean_cos_dyn = (q_dyn_m * c_dyn_m).sum(dim=-1).mean(dim=-1, keepdim=True)

        mean_rk = ctx_rank.squeeze(-1).mean(dim=-1, keepdim=True)
        mean_rtg_n = torch.tanh(0.25 * ctx_rtg.squeeze(-1).mean(dim=-1, keepdim=True))

        val_flat = ctx_val_any.squeeze(-1)
        agree_feat = (
            torch.cat(
                [max_cos_kin, mean_cos_kin, mean_cos_dyn, std_cos_kin, mean_rk, mean_rtg_n],
                dim=-1,
            )
            * val_flat
        )
        return ctx_no, ctx_nd, ctx_a, ctx_rtg, ctx_rank, ctx_val, agree_feat, ctx_val_any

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
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        return self.retrieve_slice(
            slice(0, self.E),
            query_no,
            query_nd,
            obs_mean_gpu,
            obs_inv_std_gpu,
            delta_inv_rms_gpu,
            obs_masks_gpu,
            obs_clip,
            delta_clip,
            use_self_context,
        )


class MultiTaskGPUTrajectoryBuffer:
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
        seq_obs = torch.cat([obs_hist_part, obs_fut_part], dim=2)

        offs_prev = self._get_arange(-L_live, K_seq)
        q_prev_raw = t_idx[:, :, None] + offs_prev[None, None, :]
        prev_valid = (q_prev_raw >= s[:, :, None]) & (q_prev_raw <= e[:, :, None])
        q_prev = torch.clamp(q_prev_raw, s[:, :, None], e[:, :, None])
        seq_prev_act = torch.where(
            prev_valid.unsqueeze(-1),
            self.act[te, ee, q_prev],
            self.zero_act,
        )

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


class SIFMJEPA16CUDAGraphEvalRunner:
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
        backbone: SIFMAdaptiveContextBackbone,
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
        self._eval_streams: List[Optional[torch.cuda.Stream]] = [
            (torch.cuda.Stream() if device.type == "cuda" else None) for _ in range(self.E)
        ]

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

        ctx_no, ctx_nd, ctx_a, ctx_rtg, ctx_rank, ctx_val, agree_f, ctx_val_any = self.archive.retrieve_slice(
            sl,
            no_cur,
            nd_cur,
            self.obs_mean_gpu[sl],
            self.obs_inv_std_gpu[sl],
            self.delta_inv_rms_gpu[sl],
            self.obs_masks_gpu[sl].unsqueeze(1),
            self.obs_clip,
            self.delta_clip,
            self.use_self_context,
        )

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
        f_out = self.backbone(
            all_toks,
            agree_f.reshape(1, -1),
            ctx_val_any.reshape(1, 1, 1, 1),
        )[:, -1].unsqueeze(1)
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
        am_e = self.actor_ema.act_masks[sl].unsqueeze(1)
        mean = (torch.baddbmm(b_pd, pd_cur, w_pd) + torch.baddbmm(b_rm, h_a, w_rm)) * am_e
        self.act_out_static[sl].copy_(torch.tanh(mean) * am_e)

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
        ev_stream = runner._eval_streams[e]
        cpu_obs_pad = torch.zeros((runner.D_O,), dtype=torch.float32, pin_memory=(runner.device.type == "cuda"))

        class _TaskActor:
            def reset_episode(self) -> None:
                if ev_stream is not None:
                    with torch.cuda.stream(ev_stream):
                        runner.is_first_static[e].fill_(1.0)
                        runner.new_obs_static[e].zero_()
                else:
                    runner.is_first_static[e].fill_(1.0)
                    runner.new_obs_static[e].zero_()

            @torch.no_grad()
            def act(self, obs: np.ndarray) -> np.ndarray:
                cpu_obs_pad[:d_o].copy_(torch.from_numpy(np.asarray(obs, dtype=np.float32)))
                if ev_stream is not None and runner._graphs[e] is not None:
                    with torch.cuda.stream(ev_stream):
                        runner.new_obs_static[e].copy_(cpu_obs_pad, non_blocking=True)
                        runner._graphs[e].replay()
                        runner.act_out_cpu[e].copy_(runner.act_out_static[e, 0], non_blocking=True)
                    ev_stream.synchronize()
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


def _vicreg_isotropy_loss(
    x: torch.Tensor,          # [E, B_tot, D]
    off_diag_mask: torch.Tensor,
    var_w: float,
    cov_w: float,
) -> torch.Tensor:
    E, B_tot, D = x.shape
    xg = x.reshape(E * B_tot, D)
    xg_c = xg - xg.mean(dim=0, keepdim=True)
    std_g = torch.sqrt(xg_c.pow(2).mean(dim=0) + 1e-4)
    var_g = F.relu(1.0 - std_g).mean()
    cov_g = (xg_c.t() @ xg_c) / float(E * B_tot - 1)
    cov_l_g = ((cov_g * off_diag_mask).pow(2).sum()) / float(D)

    xw_c = x - x.mean(dim=1, keepdim=True)
    std_w = torch.sqrt(xw_c.pow(2).mean(dim=1) + 1e-4)
    var_w_l = F.relu(0.75 - std_w).mean()
    xwf = xw_c.reshape(E * B_tot, D)
    cov_w_m = (xwf.t() @ xwf) / float(E * B_tot - 1)
    cov_l_w = ((cov_w_m * off_diag_mask).pow(2).sum()) / float(D)
    return var_w * (var_g + var_w_l) + cov_w * (cov_l_g + cov_l_w)


def train_sifm_jepa16(
    task_ids: Sequence[str],
    seed: int = 0,
    cfg: SIFMJEPA16Config = SIFMJEPA16Config(),
    smoke_steps_per_task: Optional[int] = None,
    save_result: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Dict[str, Any]]:
    tasks = list(task_ids)
    assert len(tasks) >= 1
    for tid in tasks:
        if tid not in EXT16_TASK_SPECS:
            raise ValueError(f"Unknown task_id='{tid}'. Valid: {ALL_TASKS_16}")

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    set_global_seed(seed)

    E = len(tasks)
    N_envs = int(cfg.num_envs)
    L_live = int(cfg.live_len)
    K_phys = int(cfg.jepa_horizon)
    K_seq = max(K_phys, int(cfg.med_horizon))
    M_ens = int(cfg.jepa_ensemble)
    B_e = int(cfg.batch_size_per_task)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph = bool(cfg.use_cuda_graph and device.type == "cuda")

    if smoke_steps_per_task is not None:
        assert smoke_steps_per_task % N_envs == 0
        budget_steps = [int(smoke_steps_per_task) for _ in tasks]
        eval_intervals = [int(smoke_steps_per_task) for _ in tasks]
        macro_ticks = int(smoke_steps_per_task // N_envs)
        vec_steps_per_tick = [1 for _ in tasks]
    else:
        budget_steps = [int(EXT16_TASK_SPECS[t].budget_steps) for t in tasks]
        eval_intervals = [int(EXT16_TASK_SPECS[t].eval_interval) for t in tasks]
        macro_ticks = int(cfg.macro_ticks)
        vec_steps_per_tick = []
        for e, b_st in enumerate(budget_steps):
            assert b_st % (N_envs * macro_ticks) == 0
            vec_steps_per_tick.append(b_st // (N_envs * macro_ticks))

    max_sub_steps = max(vec_steps_per_tick)
    warmup_tick = max(1, int(round(cfg.warmup_frac * macro_ticks)))
    if smoke_steps_per_task is not None:
        warmup_tick = min(warmup_tick, max(1, macro_ticks // 4))

    env_pool = ParallelMultiTaskEnvPool(
        tasks=tasks,
        num_envs=N_envs,
        seed=seed,
        parallel=cfg.parallel_env_workers,
    )
    obs_dims = list(env_pool.obs_dims)
    act_dims = list(env_pool.act_dims)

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

    backbone = SIFMAdaptiveContextBackbone(
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        n_rope_heads=cfg.n_rope_heads,
        d_ff=cfg.d_ff,
        m_ctx=cfg.m_ctx,
        w_layer=cfg.w_layer,
        agree_dim=cfg.agree_dim,
        use_adaptive_gate=cfg.use_adaptive_ctx_gate,
    ).to(device)
    backbone_targ = copy.deepcopy(backbone).to(device)
    for p in backbone_targ.parameters():
        p.requires_grad_(False)

    jepa_model = UniversalActionSteerableJEPA(
        pd_masks=pd_masks_gpu,
        act_masks=act_masks_gpu,
        act_dims=act_dims_gpu,
        d_model=cfg.d_model,
        latent_dim=cfg.jepa_latent_dim,
        univ_act_dim=cfg.jepa_act_dim,
        task_emb_dim=cfg.jepa_task_dim,
        hidden_dim=cfg.jepa_hidden_dim,
        adapter_hidden=cfg.jepa_adapter_hidden,
        ensemble_size=cfg.jepa_ensemble,
        num_blocks=cfg.num_blocks,
        rew_bins=cfg.rew_bins,
        v_bins=cfg.q_bins,
    ).to(device)
    jepa_targ = copy.deepcopy(jepa_model).to(device)
    for p in jepa_targ.parameters():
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

    targ_ent_per_dim = torch.tensor(
        [
            max(cfg.ent_base + cfg.ent_log_coef * math.log(float(da)), cfg.ent_min_per_dim)
            for da in act_dims
        ],
        dtype=torch.float32,
        device=device,
    )
    log_alpha = nn.Parameter(
        torch.full((E,), math.log(cfg.init_alpha), dtype=torch.float32, device=device)
    )

    sh_tf_params = sum(p.numel() for p in backbone.parameters())
    pt_tok_params = tokenizer.active_numel()
    sh_jepa_params, pt_jepa_params = jepa_model.active_numel()
    sh_crit_params, pt_crit_params = critic.active_numel()
    sh_act_params, pt_act_params = actor.active_numel()
    shared_foundation_params = sh_tf_params + sh_jepa_params + sh_crit_params + sh_act_params
    adapter_active_params = pt_tok_params + pt_jepa_params + pt_crit_params + pt_act_params
    total_active_params = shared_foundation_params + adapter_active_params

    if verbose:
        print(
            f"[{cfg.algo_name} | E={E} embodiments | seed={seed}] "
            f"Active Params={total_active_params:,} ({total_active_params/1e6:.2f}M = {total_active_params/(E*1e6):.2f}M/task) | "
            f"Shared Foundation={shared_foundation_params:,} ({100.0*shared_foundation_params/total_active_params:.1f}%: "
            f"TF={sh_tf_params/1e6:.2f}M, UnivJEPA={sh_jepa_params/1e6:.2f}M, "
            f"Critic={sh_crit_params/1e6:.2f}M, Policy={sh_act_params/1e6:.2f}M) | "
            f"Adapters={adapter_active_params:,} ({adapter_active_params/(E*1e6):.2f}M/task) | "
            f"Updates/task={macro_ticks*cfg.iters_per_tick:,}",
            flush=True,
        )

    # Startup sequence vs single-window parity verification across rollout steps k=0..K_seq
    with torch.no_grad():
        _ctx = torch.randn(4, cfg.m_ctx, cfg.d_model, device=device)
        _live = torch.randn(4, L_live + K_seq, cfg.d_model, device=device)
        _agree = torch.randn(4, cfg.agree_dim, device=device)
        _val = torch.ones(4, 1, 1, 1, device=device)
        _seq_f = backbone(torch.cat([_ctx, _live], dim=1), _agree, _val)
        for _k in range(K_seq + 1):
            _win_f = backbone(torch.cat([_ctx, _live[:, _k : _k + L_live]], dim=1), _agree, _val)[:, -1]
            _perr = float((_seq_f[:, cfg.m_ctx + (L_live - 1) + _k] - _win_f).abs().max().item())
            if _perr > 6e-2:
                env_pool.close()
                raise RuntimeError(f"SIFMAdaptiveContextBackbone sequence/eval parity mismatch at k={_k}: {_perr}")

    tok_tf_params = list(tokenizer.parameters()) + list(backbone.parameters())
    jepa_params = list(jepa_model.parameters())
    all_fnd_jepa_params = tok_tf_params + jepa_params
    critic_params = list(critic.parameters())
    actor_params = list(actor.parameters())
    frozen_for_actor = jepa_params + critic_params

    critic_opt = torch.optim.AdamW(
        critic_params, lr=cfg.lr, weight_decay=1e-4, capturable=use_graph, foreach=True
    )
    fnd_jepa_opt = torch.optim.AdamW(
        [
            {"params": tok_tf_params, "lr": cfg.lr * cfg.backbone_lr_scale, "weight_decay": 1e-4},
            {"params": jepa_params, "lr": cfg.lr, "weight_decay": 1e-4},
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
    jenc_p_t = tuple(jepa_model.enc_parameters())
    jenc_tp_t = tuple(jepa_targ.enc_parameters())
    crit_p_t = tuple(critic.parameters())
    crit_tp_t = tuple(critic_targ.parameters())
    act_p_t = tuple(actor.parameters())
    act_ema_p_t = tuple(actor_ema.parameters())

    max_cap_per_env = max(b // N_envs for b in budget_steps) + 512
    max_h = max(cfg.jepa_horizon, cfg.med_horizon, cfg.long_horizon)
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
    off_diag_f = 1.0 - torch.eye(cfg.d_model, dtype=torch.float32, device=device)
    off_diag_z = 1.0 - torch.eye(cfg.jepa_latent_dim, dtype=torch.float32, device=device)
    idx05 = max(0, int(0.05 * (B_e - 1)))
    idx95 = min(B_e - 1, int(0.95 * (B_e - 1)))

    diag_task = torch.zeros((E, 9), dtype=torch.float32, device=device)
    # 0:v_mean, 1:s_q, 2:w50_eff, 3:j_comb, 4:disagree, 5:alpha, 6:log_std, 7:ctx_gate_mean, 8:cos_dyn_mean
    diag_glob = torch.zeros((10,), dtype=torch.float32, device=device)
    # 0:q_loss, 1:err50, 2:jepa_lat_loss, 3:rew_loss, 4:vicreg_loss, 5:inv_loss, 6:cf_cycle_loss, 7:crit_gn, 8:jepa_gn, 9:act_gn

    def encode_boot_target_windows(
        b_obs: torch.Tensor,
        b_pact: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        no_seq = norm_obs_seq(b_obs[:, :, 1:])
        nd_seq = norm_delta_seq(b_obs[:, :, 1:] - b_obs[:, :, :-1])
        no_cur = no_seq[:, :, -1]
        nd_cur = nd_seq[:, :, -1]

        c_no, c_nd, c_a, c_rtg, c_rk, c_val, agree_f, c_val_any = archive.retrieve(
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
        f_end = backbone_targ(
            toks,
            agree_f.reshape(E * Nb, cfg.agree_dim),
            c_val_any.reshape(E * Nb, 1, 1, 1),
        )[:, -1].reshape(E, Nb, cfg.d_model)
        f_ctrl = sphere_norm_fixed(f_end, cfg.f_ctrl_radius)
        pd_end = torch.cat([no_cur, nd_cur, b_pact[:, :, -1], b_pact[:, :, -2]], dim=-1)
        return pd_end, f_ctrl

    def eval_3step_jepa_rollout(
        z_init_ens: torch.Tensor,  # [M, E, 2*B, D_lat]
        a0_in: torch.Tensor,       # [E, 2*B, D_A]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        a0_ens = a0_in.unsqueeze(0).expand(M_ens, -1, -1, -1)
        z_1, _, r0_log, c0_log = jepa_model.step(z_init_ens, a0_ens)
        r_0 = rew_dist.decode(r0_log)
        c_0 = torch.sigmoid(c0_log)
        v_1 = jepa_model.conservative_latent_value(z_1, q_dist)
        g_1 = r_0 + cfg.gamma * c_0 * v_1

        z_1_in = scale_grad(z_1, 0.85)
        a1_ens = jepa_model.predict_mirror_action(z_1_in, act_masks_gpu)
        z_2, _, r1_log, c1_log = jepa_model.step(z_1_in, a1_ens)
        r_1_hat = rew_dist.decode(r1_log)
        c_1_hat = torch.sigmoid(c1_log)
        v_2 = jepa_model.conservative_latent_value(z_2, q_dist)
        disc_1 = cfg.gamma * c_0
        disc_2 = disc_1 * (cfg.gamma * c_1_hat)
        g_2 = r_0 + disc_1 * r_1_hat + disc_2 * v_2

        z_2_in = scale_grad(z_2, 0.85)
        a2_ens = jepa_model.predict_mirror_action(z_2_in, act_masks_gpu)
        z_3, _, r2_log, c2_log = jepa_model.step(z_2_in, a2_ens)
        r_2_hat = rew_dist.decode(r2_log)
        c_2_hat = torch.sigmoid(c2_log)
        v_3 = jepa_model.conservative_latent_value(z_3, q_dist)
        disc_3 = disc_2 * (cfg.gamma * c_2_hat)
        g_3 = r_0 + disc_1 * r_1_hat + disc_2 * r_2_hat + disc_3 * v_3

        j_jepa = (0.35 * g_1 + 0.35 * g_2 + 0.30 * g_3).mean(dim=0)
        disagree = (
            z_1.var(dim=0, unbiased=False).mean(dim=-1)
            + z_2.var(dim=0, unbiased=False).mean(dim=-1)
            + z_3.var(dim=0, unbiased=False).mean(dim=-1)
        ) / 3.0
        return j_jepa, disagree

    def run_joint_learner_cycle() -> None:
        n_sub = int(cfg.iters_per_tick)
        B_tot = n_sub * B_e
        fnd_ema_tau = 1.0 - ((1.0 - cfg.tau) ** min(n_sub, 2))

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
            c_no, c_nd, c_a, c_rtg, c_rk, c_val, agree_f, c_val_any = archive.retrieve(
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

        # 1. Shared bf16 Convex-Gated Foundation Transformer Online + EMA Target Passes
        ctx_toks = tokenizer.encode_ctx(c_no, c_nd, c_a, c_rtg, c_rk, c_val)
        live_toks = tokenizer.encode_live(
            no_seq[:, :, : L_live + K_phys],
            nd_seq[:, :, : L_live + K_phys],
            seq_pact[:, :, : L_live + K_phys],
        )
        full_toks = torch.cat([ctx_toks, live_toks], dim=2).reshape(
            E * B_tot, cfg.m_ctx + L_live + K_phys, cfg.d_model
        )
        f_all_flat, gate_mean_flat = backbone.forward_with_gate(
            full_toks,
            agree_f.reshape(E * B_tot, cfg.agree_dim),
            c_val_any.reshape(E * B_tot, 1, 1, 1),
        )
        f_all = f_all_flat.reshape(E, B_tot, cfg.m_ctx + L_live + K_phys, cfg.d_model)
        gate_task_mean = gate_mean_flat.reshape(E, B_tot).mean(dim=1)

        f_0 = f_all[:, :, cfg.m_ctx + L_live - 1]
        f_1_online = f_all[:, :, cfg.m_ctx + L_live]
        f_0_ctrl = sphere_norm_fixed(f_0.detach(), cfg.f_ctrl_radius)
        pd_1 = torch.cat([no_seq[:, :, L_live], nd_seq[:, :, L_live], a_0, a_prev1_0], dim=-1)
        z_0 = jepa_model.encode(pd_0, f_0)
        z_1_online = jepa_model.encode(pd_1, f_1_online)

        with torch.no_grad():
            ctx_toks_t = tokenizer_targ.encode_ctx(c_no, c_nd, c_a, c_rtg, c_rk, c_val)
            live_toks_t = tokenizer_targ.encode_live(no_seq, nd_seq, seq_pact)
            full_toks_t = torch.cat([ctx_toks_t, live_toks_t], dim=2).reshape(
                E * B_tot, cfg.m_ctx + L_live + K_seq, cfg.d_model
            )
            f_targ_all = backbone_targ(
                full_toks_t,
                agree_f.reshape(E * B_tot, cfg.agree_dim),
                c_val_any.reshape(E * B_tot, 1, 1, 1),
            ).reshape(E, B_tot, cfg.m_ctx + L_live + K_seq, cfg.d_model)
            f_targ_seq_fut = f_targ_all[:, :, cfg.m_ctx + L_live :]
            f_targ_jepa_fut = f_targ_seq_fut[:, :, :K_phys]

            f_boot_1_ctrl = sphere_norm_fixed(f_targ_seq_fut[:, :, 0], cfg.f_ctrl_radius)
            pd_boot_1 = pd_1

            s5_idx = torch.clamp(batch["steps_5"] - 1, 0, K_seq - 1)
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

            a_ref_stoch_all, a_ref_det_all, _, _ = actor_ema.sample_with_centerline(pd_0, f_0_ctrl)

            o_fut = no_seq[:, :, L_live : L_live + K_phys]
            d_fut = nd_seq[:, :, L_live : L_live + K_phys]
            ap1_fut = seq_pact[:, :, L_live : L_live + K_phys]
            ap2_fut = seq_pact[:, :, L_live - 1 : L_live - 1 + K_phys]
            pd_fut = torch.cat([o_fut, d_fut, ap1_fut, ap2_fut], dim=-1)
            z_fut_targ = jepa_targ.encode(pd_fut, f_targ_jepa_fut)
            pi_det_tgt = actor.act_deterministic(pd_0, f_0_ctrl)

        clip_gn = cfg.max_grad_norm * math.sqrt(float(E))

        # 2. Sequential 255-Bin Twin Policy-Centered SymExp Logit-Dueling Critic Updates
        for sub_i in range(n_sub):
            sl = slice(sub_i, B_tot, n_sub)
            pd_s = pd_0[:, sl]
            f_ctrl_s = f_0_ctrl[:, sl]
            a_s = a_0[:, sl]
            p_tgt_s = p_tgt_q_all[:, sl]
            ars_s = a_ref_stoch_all[:, sl]
            ard_s = a_ref_det_all[:, sl]

            q1_l, q2_l, v1_l, v2_l = critic.forward_dueling_q_logits(
                pd_s, f_ctrl_s, a_s, ars_s, ard_s
            )
            q_loss_sum = q_dist.ce_sum_tasks(q1_l, p_tgt_s) + q_dist.ce_sum_tasks(q2_l, p_tgt_s)
            q_loss = q_loss_sum / float(E)

            critic_opt.zero_grad(set_to_none=False)
            q_loss_sum.backward()
            if sub_i == n_sub - 1:
                with torch.no_grad():
                    crit_gn_t = _grad_norm_tensor(critic_params) / math.sqrt(float(E))
                    v_pred_mean = 0.5 * (
                        q_dist.decode(v1_l.detach()) + q_dist.decode(v2_l.detach())
                    ).mean(dim=1)
                    q_pred_s = 0.5 * (q_dist.decode(q1_l.detach()) + q_dist.decode(q2_l.detach()))
                    err50_mean = (q_pred_s - y_50_all[:, sl]).abs().mean()
                    w50_a_mean = w50_eff_all[:, sl].mean(dim=1)
            nn.utils.clip_grad_norm_(critic_params, clip_gn, foreach=True)
            critic_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(crit_tp_t, crit_p_t, cfg.tau)

        # 3. Decoder-Free Multi-Step Action-Steerable Universal Control-JEPA + Dual-Space VICReg + Cycle Loss
        lat_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        pass_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        rew_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        cont_loss_sum = torch.zeros((), dtype=torch.float32, device=device)

        z_curr = z_0.unsqueeze(0).expand(M_ens, -1, -1, -1)
        alive_mask = torch.ones((E, B_tot), dtype=torch.float32, device=device)
        step_norm = 0.0

        for k in range(K_phys):
            sw = 0.9 ** k
            step_norm += sw
            mask_k = valid_phys[:, :, k] * alive_mask
            msum_e = mask_k.sum(dim=1, keepdim=True) + 1e-6

            ak_ens = seq_pact[:, :, L_live + k].unsqueeze(0).expand(M_ens, -1, -1, -1)
            z_next, z_pass, r_logits, c_logits = jepa_model.step(z_curr, ak_ens)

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
            z_tgt_k = z_fut_targ[:, :, k].unsqueeze(0)

            sq_lat = (z_next - z_tgt_k).pow(2).mean(dim=-1)
            lat_k_sum = ((sq_lat * nt_mask.unsqueeze(0)).sum(dim=2) / nt_sum_e.squeeze(1)).mean(dim=0).sum()
            lat_loss_sum = lat_loss_sum + sw * lat_k_sum

            sq_pass = (z_pass - z_tgt_k).pow(2).mean(dim=-1)
            pass_k_sum = ((sq_pass * nt_mask.unsqueeze(0)).sum(dim=2) / nt_sum_e.squeeze(1)).mean(dim=0).sum()
            pass_loss_sum = pass_loss_sum + sw * pass_k_sum

            z_curr = z_next
            alive_mask = alive_mask * (1.0 - fut_term[:, :, k])

        lat_loss_sum = lat_loss_sum / step_norm
        pass_loss_sum = pass_loss_sum / step_norm
        rew_loss_sum = rew_loss_sum / step_norm
        cont_loss_sum = cont_loss_sum / step_norm

        z_0_det_all = z_0.detach()
        u_0 = jepa_model.encode_action(a_0)
        u_0_sg = u_0.detach()
        u_bar_0 = jepa_model.predict_expected_action(z_0_det_all)
        abase_loss_sum = (u_bar_0 - u_0_sg).pow(2).mean(dim=-1).mean(dim=1).sum()

        # Real Latent Action-Effect Inverse Consistency on live online (z_0, z_1_online) -> sg(u_0)
        nt_0 = valid_phys[:, :, 0] * (1.0 - fut_term[:, :, 0])
        nt_0_sum = nt_0.sum(dim=1) + 1e-6
        u_inv_real = jepa_model.predict_inverse_action(z_0, z_1_online)
        inv_err = (u_inv_real - u_0_sg).pow(2).mean(dim=-1)
        inv_loss_sum = ((inv_err * nt_0).sum(dim=1) / nt_0_sum).sum()

        # Weight-Detached Counterfactual Action-Steering Cycle Consistency
        rand_cf = (2.0 * torch.rand_like(a_0) - 1.0) * act_masks_gpu.unsqueeze(1)
        a_0_cf = torch.clamp(0.40 * a_0 + 0.90 * rand_cf, -1.0, 1.0) * act_masks_gpu.unsqueeze(1)
        z_1_cf_ens, u_0_cf = jepa_model.step_counterfactual(z_0_det_all, a_0_cf)
        z_0_ens_sg = z_0_det_all.unsqueeze(0).expand(M_ens, -1, -1, -1)
        u_inv_cf = jepa_model.predict_inverse_action_detached_weights(z_0_ens_sg, z_1_cf_ens)
        cf_err = (u_inv_cf - u_0_cf.detach().unsqueeze(0)).pow(2).mean(dim=-1)
        cf_cycle_loss_sum = cf_err.mean(dim=0).mean(dim=1).sum()

        # Dual-Space Joint 16-Task + Within-Task VICReg Variance-Covariance Isotropy on BOTH f_0 and z_0
        vicreg_f = _vicreg_isotropy_loss(f_0, off_diag_f, cfg.vicreg_var_weight, cfg.vicreg_cov_weight)
        vicreg_z = _vicreg_isotropy_loss(z_0, off_diag_z, cfg.vicreg_var_weight, cfg.vicreg_cov_weight)
        vicreg_per_task = 0.5 * (vicreg_f + vicreg_z)
        vicreg_loss_sum = vicreg_per_task * float(E)

        vl1, vl2 = jepa_model.predict_value_logits(z_0_det_all)
        v_lat_loss_sum = q_dist.ce_sum_tasks(vl1, p_tgt_q_all) + q_dist.ce_sum_tasks(vl2, p_tgt_q_all)

        mir_pred = jepa_model.predict_mirror_action(z_0_det_all, act_masks_gpu)
        mir_sq = (
            ((mir_pred - pi_det_tgt).pow(2) * act_masks_gpu.unsqueeze(1)).sum(dim=-1)
            / act_dims_gpu.unsqueeze(1)
        )
        pi_mirror_loss_sum = mir_sq.mean(dim=1).sum()

        fnd_jepa_loss = (
            2.0 * lat_loss_sum
            + 0.75 * pass_loss_sum
            + 1.0 * rew_loss_sum
            + 0.5 * cont_loss_sum
            + 0.5 * abase_loss_sum
            + cfg.inv_dyn_weight * inv_loss_sum
            + cfg.cf_cycle_weight * cf_cycle_loss_sum
            + vicreg_loss_sum
            + 0.5 * v_lat_loss_sum
            + 0.5 * pi_mirror_loss_sum
        )

        fnd_jepa_opt.zero_grad(set_to_none=False)
        fnd_jepa_loss.backward()
        with torch.no_grad():
            fj_gn_t = _grad_norm_tensor(all_fnd_jepa_params) / math.sqrt(float(E))
        nn.utils.clip_grad_norm_(all_fnd_jepa_params, clip_gn, foreach=True)
        fnd_jepa_opt.step()

        with torch.no_grad():
            torch._foreach_lerp_(tok_tp_t, tok_p_t, fnd_ema_tau)
            torch._foreach_lerp_(tf_tp_t, tf_p_t, fnd_ema_tau)
            torch._foreach_lerp_(jenc_tp_t, jenc_p_t, fnd_ema_tau)

        # 4. Sequential Return-Span Normalized Dueling + 3-Step Action-Steerable JEPA Vector Actor Updates
        for p in frozen_for_actor:
            p.requires_grad_(False)

        for sub_i in range(n_sub):
            sl = slice(sub_i, B_tot, n_sub)
            pd_s = pd_0[:, sl]
            f_ctrl_s = f_0_ctrl[:, sl]
            z_det_s = z_0_det_all[:, sl]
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

            z_start = z_det_s.unsqueeze(0).expand(M_ens, -1, -1, -1)
            z_ens_2b = torch.cat([z_start, z_start], dim=2)
            j_jepa_2b, disagree_2b = eval_3step_jepa_rollout(z_ens_2b, a_2b)

            eta = float(cfg.jepa_grad_blend)
            j_blend_2b = (1.0 - eta) * q_dir_2b + eta * j_jepa_2b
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
                min_log_a = torch.where(
                    s_q_cur.squeeze(1) < cfg.floor_guard_sq_thresh,
                    torch.full_like(log_alpha, math.log(cfg.floor_guard_alpha)),
                    torch.full_like(log_alpha, math.log(cfg.min_alpha)),
                )
                log_alpha.copy_(torch.clamp(torch.maximum(log_alpha, min_log_a), max=math.log(cfg.max_alpha)))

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
            diag_task[:, 7] = gate_task_mean.detach()
            diag_task[:, 8] = agree_f[:, :, 2].mean(dim=1)

            diag_glob[0] = q_loss.detach()
            diag_glob[1] = err50_mean.detach()
            diag_glob[2] = (lat_loss_sum / float(E)).detach()
            diag_glob[3] = (rew_loss_sum / float(E)).detach()
            diag_glob[4] = vicreg_per_task.detach()
            diag_glob[5] = (inv_loss_sum / float(E)).detach()
            diag_glob[6] = (cf_cycle_loss_sum / float(E)).detach()
            diag_glob[7] = crit_gn_t
            diag_glob[8] = fj_gn_t
            diag_glob[9] = act_gn_t

    learner_graph: Optional[torch.cuda.CUDAGraph] = None

    def capture_learner_graph() -> torch.cuda.CUDAGraph:
        for p in critic_params + all_fnd_jepa_params + actor_params + [log_alpha]:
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

    eval_runner = SIFMJEPA16CUDAGraphEvalRunner(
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

    def run_eval_batch(eval_task_indices: Sequence[int]) -> Dict[int, Dict[str, float]]:
        idxs = list(eval_task_indices)
        if not idxs:
            return {}
        actors = {e: eval_runner.make_task_actor(e) for e in idxs}
        if device.type == "cuda":
            torch.cuda.synchronize()

        out_map: Dict[int, Dict[str, float]] = {}
        mw_idxs = [e for e in idxs if tasks[e].startswith("mw_")]
        other_idxs = [e for e in idxs if not tasks[e].startswith("mw_")]

        if mw_idxs:
            np_rng_state = np.random.get_state()
            try:
                for e in mw_idxs:
                    out_map[e] = evaluate_ext16_policy(tasks[e], actors[e], num_episodes=cfg.eval_episodes)
            finally:
                np.random.set_state(np_rng_state)

        if other_idxs:
            n_workers = min(len(other_idxs), max(1, int(cfg.eval_parallel_threads)))
            if n_workers <= 1:
                for e in other_idxs:
                    out_map[e] = evaluate_ext16_policy(tasks[e], actors[e], num_episodes=cfg.eval_episodes)
            else:
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    futs = {
                        e: pool.submit(
                            evaluate_ext16_policy, tasks[e], actors[e], cfg.eval_episodes
                        )
                        for e in other_idxs
                    }
                    for e in other_idxs:
                        out_map[e] = futs[e].result()
        return out_map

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

    cur_obs_list = env_pool.reset_all()
    for e in range(E):
        do = obs_dims[e]
        obs_rms_list[e].update(cur_obs_list[e])
        sync_task_rms_to_gpu(e)
        obs_win[e, :, :, :do] = cur_obs_list[e][:, None, :]

    t_start = time.perf_counter()
    checkpoints_per_task: List[List[Dict[str, Any]]] = [[] for _ in range(E)]

    ev0_map = run_eval_batch(list(range(E)))
    for e in range(E):
        ev0 = ev0_map[e]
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

    def build_config_payload(e: int) -> Dict[str, Any]:
        return {
            **asdict(cfg),
            "num_joint_tasks": E,
            "joint_tasks": tasks,
            "obs_dim": obs_dims[e],
            "act_dim": act_dims[e],
            "live_len": L_live,
            "per_task_utd": round(float(macro_ticks * cfg.iters_per_tick) / float(budget_steps[e]), 4),
            "target_entropy_per_dim": float(targ_ent_per_dim[e].item()),
            "total_active_params": total_active_params,
            "shared_foundation_params": shared_foundation_params,
            "adapter_active_params": adapter_active_params,
        }

    def record_checkpoint(e: int, ev: Dict[str, float], is_final: bool = False) -> None:
        nonlocal nan_detected
        dt_cpu = diag_task[e].detach().cpu().numpy()
        dg_cpu = diag_glob.detach().cpu().numpy()
        if not (np.all(np.isfinite(dt_cpu)) and np.all(np.isfinite(dg_cpu))):
            nan_detected = True
            env_pool.close()
            raise FloatingPointError(
                f"NaN/Inf detected in SIFM-JEPA-16 diagnostics on {tasks[e]} at step {env_steps[e]}: "
                f"task={dt_cpu}, glob={dg_cpu}"
            )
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
            "jepa_lat_loss": float(dg_cpu[2]),
            "jepa_rew_loss": float(dg_cpu[3]),
            "vicreg_loss": float(dg_cpu[4]),
            "jepa_inv_loss": float(dg_cpu[5]),
            "jepa_cf_cycle_loss": float(dg_cpu[6]),
            "v_mean": float(dt_cpu[0]),
            "adv_scale_sa": float(dt_cpu[1]),
            "w50_eff": float(dt_cpu[2]),
            "adv_actor_mean": float(dt_cpu[3]),
            "jepa_disagree": float(dt_cpu[4]),
            "alpha": float(dt_cpu[5]),
            "policy_log_std": float(dt_cpu[6]),
            "adaptive_ctx_gate": float(dt_cpu[7]),
            "dyn_cos_agree": float(dt_cpu[8]),
            "elite_best_ep_return": round(archive.best_return(e), 2),
            "critic_grad_norm": float(dg_cpu[7]),
            "fnd_jepa_grad_norm": float(dg_cpu[8]),
            "actor_grad_norm": float(dg_cpu[9]),
            **ev,
        }
        checkpoints_per_task[e].append(ckpt)
        if verbose:
            succ_str = f" Succ={ev['success_rate']:.2%}" if "success_rate" in ev else ""
            fin_tag = " [FINAL]" if is_final else ""
            print(
                f"[{cfg.algo_name} | {tasks[e]} | seed={seed}]{fin_tag} step={env_steps[e]}/{budget_steps[e]} "
                f"IQM={ev['iqm_return']:.2f} Mean={ev['mean_return']:.2f}±{ev['std_return']:.1f}{succ_str} | "
                f"V={dt_cpu[0]:.1f} Sq={dt_cpu[1]:.2f} gate={dt_cpu[7]:.2f} dynCos={dt_cpu[8]:.2f} "
                f"bestEp={archive.best_return(e):.1f} a={dt_cpu[5]:.4f} lstd={dt_cpu[6]:.2f} "
                f"gn=({dg_cpu[7]:.2f},{dg_cpu[8]:.2f},{dg_cpu[9]:.2f}) "
                f"jointSPS={joint_sps:.0f} ({ms_per_grad:.2f}ms/it) t={elapsed:.1f}s",
                flush=True,
            )

        if save_result and smoke_steps_per_task is None:
            save_ext16_result(
                algo_name=cfg.algo_name,
                task_id=tasks[e],
                seed=seed,
                checkpoints=checkpoints_per_task[e],
                config=build_config_payload(e),
                extra_metrics={
                    "total_grad_steps": int(total_grad_steps),
                    "realized_utd": round(float(total_grad_steps) / max(float(env_steps[e]), 1.0), 4),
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
                    "final_adaptive_ctx_gate": float(dt_cpu[7]),
                    "final_dyn_cos_agree": float(dt_cpu[8]),
                },
                results_root=results_root,
            )

    try:
        for tick in range(1, macro_ticks + 1):
            in_warmup = tick <= warmup_tick
            pending_mid_evals: List[int] = []

            for sub in range(max_sub_steps):
                active_e = [e for e in range(E) if sub < vec_steps_per_tick[e]]
                if not active_e:
                    continue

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

                        c_no, c_nd, c_a, c_rtg, c_rk, c_val, agree_f, c_val_any = archive.retrieve(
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
                        col_toks = torch.cat([c_tok, l_tok], dim=2).reshape(
                            E * N_envs, cfg.m_ctx + L_live, cfg.d_model
                        )
                        f_col = backbone(
                            col_toks,
                            agree_f.reshape(E * N_envs, cfg.agree_dim),
                            c_val_any.reshape(E * N_envs, 1, 1, 1),
                        )[:, -1].reshape(E, N_envs, cfg.d_model)
                        f_col_ctrl = sphere_norm_fixed(f_col, cfg.f_ctrl_radius)
                        pd_col = torch.cat(
                            [no_cur, nd_cur, aw_col_gpu[:, :, -1], aw_col_gpu[:, :, -2]], dim=-1
                        )

                        act_t, det_t, _, _ = actor.sample_with_centerline(
                            pd_col,
                            f_col_ctrl,
                            custom_noise=noise_col_gpu,
                            min_std_floor=cfg.min_expl_std,
                        )
                        dev_t = (
                            ((act_t - det_t).pow(2) * act_masks_gpu.unsqueeze(1)).sum(dim=-1)
                            / act_dims_gpu.unsqueeze(1)
                        )
                        acts_all_np = act_t.cpu().numpy().astype(np.float32)
                        devs_all_np = dev_t.cpu().numpy().astype(np.float32)

                step_outs = env_pool.step_active(active_e, acts_all_np)

                for e in active_e:
                    do = obs_dims[e]
                    da = act_dims[e]
                    cur_o = cur_obs_list[e]
                    no_b, reset_o_b, rew_b, term_b, trunc_b, done_b = step_outs[e]

                    obs_pad = np.zeros((N_envs, D_O_MAX), dtype=np.float32)
                    next_obs_pad = np.zeros((N_envs, D_O_MAX), dtype=np.float32)
                    act_pad = np.zeros((N_envs, D_A_MAX), dtype=np.float32)
                    obs_pad[:, :do] = cur_o
                    next_obs_pad[:, :do] = no_b
                    act_pad[:, :da] = acts_all_np[e, :, :da]

                    for i in range(N_envs):
                        a_exec = acts_all_np[e, i, :da]
                        no = no_b[i]
                        raw_d = no - cur_o[i]
                        obs_rms_staging[e].append(no)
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
                                terminated_last=bool(term_b[i] > 0.5),
                                truncated_last=bool(trunc_b[i]),
                            )
                            tr_i["obs"].clear()
                            tr_i["delta"].clear()
                            tr_i["act"].clear()
                            tr_i["rew"].clear()

                            reset_o = reset_o_b[i]
                            obs_rms_staging[e].append(reset_o)
                            obs_win[e, i].fill(0.0)
                            obs_win[e, i, :, :do] = reset_o[None, :]
                            act_win[e, i].fill(0.0)
                            ar_noise[e, i].fill(0.0)
                            ar_noise[e, i, :da] = rng.standard_normal((da,)).astype(np.float32)
                        else:
                            obs_win[e, i, :-1] = obs_win[e, i, 1:]
                            obs_win[e, i, -1].fill(0.0)
                            obs_win[e, i, -1, :do] = no
                            act_win[e, i, :-1] = act_win[e, i, 1:]
                            act_win[e, i, -1].fill(0.0)
                            act_win[e, i, -1, :da] = a_exec

                    buffer.add_task_step_batch(
                        e, obs_pad, act_pad, rew_b, next_obs_pad, term_b, done_b, devs_all_np[e]
                    )
                    cur_obs_list[e] = reset_o_b.copy()
                    env_steps[e] += N_envs

                    if (env_steps[e] % 64 == 0) or (env_steps[e] == budget_steps[e]):
                        if obs_rms_staging[e]:
                            obs_rms_list[e].update(np.stack(obs_rms_staging[e], axis=0))
                            obs_rms_staging[e].clear()
                        if delta_rms_staging[e]:
                            delta_rms_list[e].update(np.stack(delta_rms_staging[e], axis=0))
                            delta_rms_staging[e].clear()
                        sync_task_rms_to_gpu(e)

                    if (env_steps[e] % eval_intervals[e] == 0) and (env_steps[e] < budget_steps[e]):
                        pending_mid_evals.append(e)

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

            if pending_mid_evals:
                uniq_mid = list(dict.fromkeys(pending_mid_evals))
                ev_map = run_eval_batch(uniq_mid)
                for e in uniq_mid:
                    record_checkpoint(e, ev_map[e], is_final=False)

            if tick == macro_ticks:
                for e in range(E):
                    assert env_steps[e] == budget_steps[e]
                ev_fin = run_eval_batch(list(range(E)))
                for e in range(E):
                    record_checkpoint(e, ev_fin[e], is_final=True)
    finally:
        env_pool.close()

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
    p = argparse.ArgumentParser(description="Train 16-Task SIFM-JEPA-16 Foundation Model.")
    p.add_argument(
        "--suite",
        type=str,
        default="ext16",
        choices=["ext16", "base8", "exp8"],
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--algo-name", type=str, default="sifm_jepa16")
    p.add_argument("--no-selfctx", action="store_true")
    p.add_argument("--fixed-ctx-gate", action="store_true")
    p.add_argument("--iters-per-tick", type=int, default=4)
    p.add_argument("--batch-size-per-task", type=int, default=80)
    p.add_argument("--smoke-steps", type=int, default=None)
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument("--no-parallel-envs", action="store_true")
    p.add_argument("--no-save", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.suite == "ext16":
        tasks = ALL_TASKS_16
    elif args.suite == "base8":
        tasks = BASE_TASKS_8
    elif args.suite == "exp8":
        tasks = EXPANSION_TASKS_8
    else:
        raise ValueError(args.suite)

    cfg = SIFMJEPA16Config(
        algo_name=args.algo_name,
        use_self_context=not args.no_selfctx,
        use_adaptive_ctx_gate=not args.fixed_ctx_gate,
        iters_per_tick=int(args.iters_per_tick),
        batch_size_per_task=int(args.batch_size_per_task),
        use_cuda_graph=not args.no_cuda_graph,
        parallel_env_workers=not args.no_parallel_envs,
    )

    for seed in args.seeds:
        train_sifm_jepa16(
            task_ids=tasks,
            seed=int(seed),
            cfg=cfg,
            smoke_steps_per_task=args.smoke_steps,
            save_result=(not args.no_save) and (args.smoke_steps is None),
            verbose=True,
        )


if __name__ == "__main__":
    main()
