r"""
D-PSR-v2 & SCAR-v2 on SimBaV2 Hyperspherical Normalization (`dpsr_v2`, `scar_v2`, + Scaling Ladder).

Unifies three core scientific advances under ONE locked, task-agnostic configuration across all 8 tasks:
  1. Exact ICML 2025 `SimBaV2` Hyperspherical Architecture (`Lee et al., 2025`):
     - Magnitude-preserving polar hyperspherical input embedding (`[x, c_shift] -> S^{d_in}`).
     - Bias-free unit-norm linear layers with in-place post-step hyperspherical weight projection
       (`W <- W / ||W||_2`, `weight_decay = 0.0`), preventing weight-norm drift across widths and UTDs.
     - Hyperspherical LERP residual blocks with width-invariant `sqrt(2 * d_h)` scalers.
  2. Controlled Representation Paradigm (`mode="dpsr"` [default `dpsr_v2`] vs `mode="scar_jepa"` [`scar_v2`]):
     - `dpsr_v2` (Distributional Predictive State Representation — Zero Latent-to-Latent JEPA!):
       Eliminates self-referential moving-target `hat_z -> z_ema` drag, L1/L2 kinematic regression, and
       isotropic VICReg completely. Shapes causal predictive state purely on 100% stationary ground-truth
       observable interaction targets:
         (a) Multi-step (`k = 1, 2, 3`) categorical & `1-of-9` contrastive inverse action identifiability
             `I_psi(z_t, z_{t+k}) -> a_t`, and
         (b) Direct 3-step interventional PSR test & multi-horizon (`N = 1, 5, 20, 50`) categorical
             reward/return & continuation spectra anchored directly on real `z_t` (zero rollout drift!).
     - `scar_v2` (Simplicial Contrastive Action-Steerable JEPA):
       Controlled comparison using 3-step self-referential Simplicial-JEPA (`hat_p -> p_ema`) + InfoNCE.
  3. Dual-Resolution `{1, 5, 20, 50}`-Step Multi-Horizon Distributional Critics + Nyquist Handoff +
     `50k`-TTL Age-Fresh Episodic Frontier Memory & Terminal-Flush Deconvolution, with exact
     Iso-Parameter x Iso-UTD Scaling Presets (`Scale S ~0.7M @ UTD 0.125`, `Scale M ~3.05M @ UTD 0.50`,
     `Scale L ~12.7M @ UTD 1.00`) matched 1:1 against `SimBaV2-SAC`.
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
    BatchedSimBaV2ReadoutHead,
    BatchedSimBaV2Trunk,
    ExactSymExpCategorical,
    SimBaV2ReadoutHead,
    SimBaV2Trunk,
    SimBaV2UnitLinear,
    collect_projected_weights,
    hypersphere_norm,
    project_simbav2_weights,
)
from src.common.building_blocks import CausalHistoryEvalAdapter, RunningMeanStd, set_global_seed
from src.envs.suite import ALL_TASKS, CORE_TASKS, TASK_SPECS, make_env
from src.eval.protocol import RESULTS_ROOT, EvalActor, evaluate_policy, save_run_result


def scale_grad(x: torch.Tensor, factor: float) -> torch.Tensor:
    if factor == 1.0:
        return x
    if factor == 0.0:
        return x.detach()
    return x * factor + x.detach() * (1.0 - factor)


def sphere_norm_fixed(x: torch.Tensor, radius: float, eps: float = 1e-8) -> torch.Tensor:
    return x * (radius / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + eps))


def hellinger_embed(p_flat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    z_sqrt = torch.sqrt(torch.clamp(p_flat, min=0.0) + eps)
    return z_sqrt / (torch.linalg.vector_norm(z_sqrt, dim=-1, keepdim=True) + 1e-8)


def center_simplex_coords(p_flat: torch.Tensor, vocab_size: int = 8) -> torch.Tensor:
    inv_v = 1.0 / float(vocab_size)
    return (p_flat - inv_v) * math.sqrt(float(vocab_size))


def batched_spd_cg_solve(A: torch.Tensor, b: torch.Tensor, iters: int = 4) -> torch.Tensor:
    inv_diag = 1.0 / torch.clamp(A.diagonal(dim1=-2, dim2=-1), min=1e-5).unsqueeze(-1)
    x = torch.zeros_like(b)
    r = b
    z = inv_diag * r
    p = z
    rz = torch.sum(r * z, dim=1, keepdim=True)
    for _ in range(iters):
        Ap = torch.bmm(A, p)
        pAp = torch.clamp(torch.sum(p * Ap, dim=1, keepdim=True), min=1e-12)
        active = rz > 1e-11
        alpha = torch.where(active, rz / pAp, torch.zeros_like(rz))
        x = x + alpha * p
        r = r - alpha * Ap
        z = inv_diag * r
        rz_new = torch.sum(r * z, dim=1, keepdim=True)
        beta = torch.where(active, rz_new / torch.clamp(rz, min=1e-12), torch.zeros_like(rz))
        p = z + beta * p
        rz = rz_new
    return x


def _grad_norm_tensor(params: List[nn.Parameter]) -> torch.Tensor:
    valid = [torch.linalg.vector_norm(p.grad.detach()) for p in params if p.grad is not None]
    if not valid:
        return torch.zeros(())
    return torch.linalg.vector_norm(torch.stack(valid))


class ZeroCenteredRMS:
    """Online second-moment tracker E[(delta_o)^2] preserving exact `delta_o == 0`."""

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


class WeightedExactSymExpCategorical(ExactSymExpCategorical):
    def ce_weighted(
        self,
        logits: torch.Tensor,
        tgt_probs: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ce = -torch.sum(tgt_probs * F.log_softmax(logits, dim=-1), dim=-1)
        if weights is not None:
            return (ce * weights).mean()
        return ce.mean()


class LinearCategorical(nn.Module):
    """Uniform linear categorical over `[-vmax, +vmax]` for standardized fine advantages & actions."""

    def __init__(self, num_bins: int = 101, vmax: float = 4.0, smooth_eps: float = 0.02):
        super().__init__()
        self.num_bins = int(num_bins)
        self.vmin = -float(vmax)
        self.vmax = float(vmax)
        self.smooth_eps = float(smooth_eps)
        self.step = (self.vmax - self.vmin) / float(self.num_bins - 1)
        self.register_buffer("atom_values", torch.linspace(self.vmin, self.vmax, self.num_bins))

    def encode(self, target: torch.Tensor) -> torch.Tensor:
        t = torch.clamp(target.detach(), self.vmin, self.vmax)
        idx_f = (t - self.vmin) / self.step
        lo = torch.clamp(idx_f.floor().long(), 0, self.num_bins - 2)
        hi = lo + 1
        w_hi = torch.clamp(idx_f - lo.float(), 0.0, 1.0).unsqueeze(-1)
        probs = torch.zeros(*t.shape, self.num_bins, device=t.device, dtype=t.dtype)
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

    def ce_from_probs(self, logits: torch.Tensor, tgt_probs: torch.Tensor) -> torch.Tensor:
        return -torch.sum(tgt_probs * F.log_softmax(logits, dim=-1), dim=-1).mean()

    def loss_masked(self, logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        tgt_p = self.encode(target)
        ce = -torch.sum(tgt_p * F.log_softmax(logits, dim=-1), dim=-1)
        if ce.ndim > mask.ndim:
            ce = ce.mean(dim=-1)
        return (ce * mask).sum() / (mask.sum() + 1e-6)


@dataclass(frozen=True)
class SCARControlConfig:
    algo_name: str = "dpsr_v2"
    rep_mode: str = "dpsr"  # "dpsr" (zero latent-JEPA stationary PSR!) or "scar_jepa"
    scale_tag: str = "M"

    # Iso-Parameter x Iso-UTD Scale-M Default (~3.05M params, UTD = 0.50 -> 8 updates / 16 env steps)
    num_envs: int = 8
    collect_steps_per_env: int = 2
    utd: float = 0.50
    coupled_iters: int = 2
    batch_size: int = 256
    warmup_steps: int = 4_000
    recent_window_per_env: int = 3_200
    recent_batch_frac: float = 0.50
    elite_batch_frac: float = 0.15
    elite_ttl_steps: int = 50_000
    qbank_refresh_chunks: int = 32
    use_cuda_graph: bool = True

    # SimBaV2 Network Widths (matched iso-parameter to SimBaV2-SAC across S / M / L!)
    history_len: int = 8
    sysid_dim: int = 32
    sysid_hidden: int = 96
    num_simplices: int = 16
    simplex_vocab: int = 8  # 128D Simplicial / Hellinger state
    q_hidden_dim: int = 384
    actor_hidden_dim: int = 256
    duel_hidden_dim: int = 256
    rep_hidden_dim: int = 256
    num_blocks: int = 3
    rep_blocks: int = 2
    mlp_ratio: float = 0.65
    ensemble_size: int = 2
    wm_horizon: int = 3

    # Non-Regression Representation Objectives (balanced 0.25x global representation weight!)
    rep_loss_scale: float = 0.25
    act_bins: int = 65
    num_cf_negatives: int = 8
    cf_perturb_min: float = 0.12
    cf_perturb_max: float = 0.55
    act_nce_temp: float = 0.15
    nce_temp: float = 0.10
    target_sharp_temp: float = 0.72

    # Multi-Horizon {1, 5, 20, 50}-Step Retrace Distributional Credit Assignment
    gamma: float = 0.99
    h_short: int = 5
    h_mid: int = 20
    h_long: int = 50
    w_1: float = 0.20
    w_5: float = 0.20
    w_20: float = 0.25
    w_50: float = 0.35
    retrace_kappa: float = 1.50
    recency_tau_steps: float = 30_000.0
    optimistic_gate_floor: float = 0.75
    alive_anchor_floor: float = 0.25

    # Dual-Resolution Categorical Supports (Anti-Shattering Macro + 255-Bin Fine Dueling)
    macro_bins: int = 101
    macro_symlog_max: float = 10.0
    macro_atom_scale: float = 1.0
    rew_fine_bins: int = 151
    rew_symlog_max: float = 10.0
    rew_fine_atom_scale: float = 0.02
    v_duel_bins: int = 255
    v_duel_symlog_max: float = 10.5
    v_duel_atom_scale: float = 0.05
    adv_bins: int = 101
    adv_vmax: float = 4.0
    min_adv_scale: float = 0.05
    target_smooth_eps: float = 0.04

    # Feedback-free Flat-Floor Novelty & Soft-Entropy Gate (`>0` ONLY when 50-step extrinsic reward std < 0.40)
    flat_r50_std_thresh: float = 0.40
    flat_novelty_scale: float = 0.025

    # Age-Fresh Stratified Hellinger Episodic Frontier Memory
    mem_recency_cap: int = 16_384
    mem_frontier_cap: int = 12_288
    max_frontier_episodes: int = 36
    fast_query_bank_cap: int = 2_048
    top_k_rec: int = 24
    top_k_front: int = 24
    kappa_sim: float = 36.0
    beta_opt: float = 0.45
    ridge_lambda0: float = 0.25
    ridge_lambda_rel: float = 0.06
    act_ridge_nu: float = 0.45
    supp_cos_low: float = 0.78
    supp_cos_high: float = 0.93
    max_std_slope_norm: float = 3.0
    mem_val_blend: float = 0.16
    mem_act_blend: float = 0.08

    # Nyquist-Calibrated Dual-Resolution + 35% 3-Step PSR/Simplicial Rollout Actor
    psr_grad_blend: float = 0.35
    duel_dim_scale: float = 0.45
    max_base_duel_lam: float = 0.10
    quant_q_start: float = 4.5
    quant_q_span: float = 4.5
    det_centerline_weight: float = 0.25
    beta_unc: float = 0.12

    # Staggered AR(1) Exploration & Sublinear Per-Dim Dual Entropy
    ar1_rho_min: float = 0.25
    ar1_rho_max: float = 0.90
    min_expl_std: float = 0.06
    wide_expl_euclid_7: float = 1.10
    log_std_min: float = -5.0
    log_std_max: float = 1.5
    entropy_base_per_dim: float = -0.45
    entropy_logdim_slope: float = -0.10
    entropy_min_per_dim: float = -0.70
    init_alpha: float = 0.01
    min_alpha: float = 1e-4
    max_alpha: float = 0.25

    # SimBaV2 Optimization (weight_decay = 0.0 + post-step hyperspherical weight projection!)
    lr: float = 3e-4
    alpha_lr: float = 1.5e-4
    enc_lr_scale: float = 0.50
    tau: float = 0.005
    actor_ema_tau: float = 0.004
    max_grad_norm: float = 10.0
    obs_clip: float = 10.0
    delta_clip: float = 5.0
    eval_episodes: int = 16

    @property
    def simp_dim(self) -> int:
        return int(self.num_simplices * self.simplex_vocab)


def make_scar_scale_config(
    scale: str = "M",
    rep_mode: str = "dpsr",
    algo_name: Optional[str] = None,
) -> SCARControlConfig:
    s = scale.upper()
    mode = rep_mode.lower()
    if mode not in ("dpsr", "scar_jepa"):
        raise ValueError(f"Unknown rep_mode '{rep_mode}'; expected 'dpsr' or 'scar_jepa'.")
    default_base = "dpsr_v2" if mode == "dpsr" else "scar_v2"

    if s == "S":
        return SCARControlConfig(
            algo_name=algo_name or f"scar_scale_S",
            rep_mode=mode,
            scale_tag="S",
            utd=0.125,
            coupled_iters=2,
            sysid_hidden=64,
            q_hidden_dim=192,
            actor_hidden_dim=144,
            duel_hidden_dim=128,
            rep_hidden_dim=144,
            num_blocks=2,
            rep_blocks=1,
            mlp_ratio=0.60,
        )
    if s == "M":
        return SCARControlConfig(
            algo_name=algo_name or default_base,
            rep_mode=mode,
            scale_tag="M",
            utd=0.50,
            coupled_iters=2,
            sysid_hidden=96,
            q_hidden_dim=384,
            actor_hidden_dim=256,
            duel_hidden_dim=256,
            rep_hidden_dim=256,
            num_blocks=3,
            rep_blocks=2,
            mlp_ratio=0.60,
        )
    if s == "L":
        return SCARControlConfig(
            algo_name=algo_name or f"scar_scale_L",
            rep_mode=mode,
            scale_tag="L",
            utd=1.00,
            coupled_iters=3,
            sysid_hidden=160,
            q_hidden_dim=768,
            actor_hidden_dim=512,
            duel_hidden_dim=512,
            rep_hidden_dim=512,
            num_blocks=4,
            rep_blocks=3,
            mlp_ratio=0.58,
        )
    raise ValueError(f"Unknown scale '{scale}'; expected S, M, or L.")


class CausalSysIDEncoder(nn.Module):
    """2-layer Causal Conv1d + SimBaV2 unit-row projection over 7-step `(norm_delta_o, act)` windows."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 96, out_dim: int = 32):
        super().__init__()
        self.sphere_radius = math.sqrt(float(out_dim))
        self.in_proj = nn.Linear(obs_dim + act_dim, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim)
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.out_proj = SimBaV2UnitLinear(hidden_dim, out_dim)

        for mod in (self.in_proj, self.conv1, self.conv2):
            nn.init.orthogonal_(mod.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(mod.bias)

    def forward_sequence(self, norm_delta_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        x = torch.cat([norm_delta_seq, act_seq], dim=-1)
        h = F.silu(self.in_norm(self.in_proj(x)))
        c1 = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h1 = h[:, 3:, :] + F.silu(self.norm1(c1))
        c2 = self.conv2(h1.transpose(1, 2)).transpose(1, 2)
        h2 = h1[:, 3:, :] + F.silu(self.norm2(c2))
        return sphere_norm_fixed(self.out_proj(hypersphere_norm(h2)), self.sphere_radius)

    def forward_single(self, norm_delta_7: torch.Tensor, act_7: torch.Tensor) -> torch.Tensor:
        return self.forward_sequence(norm_delta_7, act_7).squeeze(1)


class SimBaV2SimplicialEncoder(nn.Module):
    """Maps `x_t^{phys} = [norm_o, norm_delta, a_{t-1}, a_{t-2}, z_sys]` to `Delta_8^{16}` & Hellinger `S_+^{127}`."""

    def __init__(self, x_dim: int, cfg: SCARControlConfig):
        super().__init__()
        self.L = int(cfg.num_simplices)
        self.V = int(cfg.simplex_vocab)
        self.simp_dim = self.L * self.V
        self.trunk = SimBaV2Trunk(
            x_dim,
            hidden_dim=cfg.rep_hidden_dim,
            num_blocks=cfg.rep_blocks,
            mlp_ratio=cfg.mlp_ratio,
        )
        self.logit_head = SimBaV2ReadoutHead(cfg.rep_hidden_dim, self.simp_dim, init_scale=0.35, init_bias=0.0)

    def forward(self, x_phys: torch.Tensor, sharp_temp: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        orig = x_phys.shape[:-1]
        h = self.trunk(x_phys.reshape(-1, x_phys.shape[-1]))
        logits = self.logit_head(h).reshape(*orig, self.L, self.V)
        probs = F.softmax(logits / float(sharp_temp), dim=-1).reshape(*orig, self.simp_dim)
        return probs, logits


class ActionContrastiveAndInverseModule(nn.Module):
    """
    Multi-step (`k = 1, 2, 3`) 65-Bin Categorical Inverse Dynamics `I_psi(z_t, z_{t+k}, k) -> a_t`
    + `1-of-9` Contrastive Action-Steerability Discriminator `D_psi(z_t, z_{t+1}, a)`.
    """

    def __init__(self, simp_dim: int, act_dim: int, hidden_dim: int = 256, act_bins: int = 65):
        super().__init__()
        self.simp_dim = int(simp_dim)
        self.act_dim = int(act_dim)
        self.act_bins = int(act_bins)
        self.hidden_dim = int(hidden_dim)

        # Multi-step k in {1, 2, 3} categorical inverse dynamics (3-dim one-hot horizon tag)
        self.inv_trunk = SimBaV2Trunk(2 * self.simp_dim + 3, hidden_dim=hidden_dim, num_blocks=1, mlp_ratio=0.65)
        self.inv_head = SimBaV2ReadoutHead(hidden_dim, self.act_dim * self.act_bins, init_scale=0.05)

        # 1-of-9 contrastive discriminator
        self.z_embed = SimBaV2Trunk(2 * self.simp_dim, hidden_dim=hidden_dim, num_blocks=1, mlp_ratio=0.65)
        self.a_embed = SimBaV2Trunk(self.act_dim, hidden_dim=hidden_dim, num_blocks=1, mlp_ratio=0.65)

    def predict_inverse_logits(self, zh_t: torch.Tensor, zh_tk: torch.Tensor, k_step: int) -> torch.Tensor:
        B = zh_t.shape[0]
        k_oh = torch.zeros((B, 3), dtype=zh_t.dtype, device=zh_t.device)
        k_oh[:, min(max(k_step - 1, 0), 2)] = 1.0
        inp = torch.cat([zh_t, zh_tk - zh_t, k_oh], dim=-1)
        return self.inv_head(self.inv_trunk(inp)).reshape(B, self.act_dim, self.act_bins)

    def score_candidates(self, zh_curr: torch.Tensor, zh_next: torch.Tensor, a_cands: torch.Tensor) -> torch.Tensor:
        B, C, _ = a_cands.shape
        hz = self.z_embed(torch.cat([zh_curr, zh_next - zh_curr], dim=-1))
        ha = self.a_embed(a_cands.reshape(B * C, self.act_dim)).reshape(B, C, self.hidden_dim)
        return torch.bmm(ha, hz.unsqueeze(-1)).squeeze(-1)


class DistributionalPSRAndSimplicialModule(nn.Module):
    r"""
    Unified `SimBaV2` Representation & Interventional Outcome Module supporting:
      - `mode="dpsr"` (`D-PSR`): 100% stationary ground-truth PSR tests (multi-step inverse action CE/InfoNCE
        + direct 3-step interventional `[a_0, a_1, a_2]` reward/continuation/multi-horizon `{5, 20, 50}`
        empirical outcome spectra anchored directly on real `\tilde{z}_t` — ZERO `hat_z -> z_ema`!).
      - `mode="scar_jepa"` (`SCAR-JEPA`): 3-step self-referential Simplicial-JEPA (`hat_p -> p_ema`) + InfoNCE.
    """

    def __init__(self, act_dim: int, cfg: SCARControlConfig):
        super().__init__()
        self.L = int(cfg.num_simplices)
        self.V = int(cfg.simplex_vocab)
        self.simp_dim = self.L * self.V
        self.act_dim = int(act_dim)
        self.ens = int(cfg.ensemble_size)
        self.rep_mode = cfg.rep_mode
        hid = int(cfg.rep_hidden_dim)

        self.act_dist = LinearCategorical(num_bins=cfg.act_bins, vmax=1.0, smooth_eps=0.02)
        self.rew_fine_dist = ExactSymExpCategorical(
            num_bins=cfg.rew_fine_bins, symlog_max=cfg.rew_symlog_max, atom_scale=cfg.rew_fine_atom_scale, smooth_eps=0.0
        )
        self.rew_macro_dist = ExactSymExpCategorical(
            num_bins=cfg.macro_bins, symlog_max=cfg.macro_symlog_max, atom_scale=cfg.macro_atom_scale, smooth_eps=0.0
        )

        self.inv_disc = ActionContrastiveAndInverseModule(
            simp_dim=self.simp_dim, act_dim=self.act_dim, hidden_dim=hid, act_bins=cfg.act_bins
        )

        # Sequential 2-step future policy mirror `\pi_{seq}(\tilde{z}_t, a_0) -> (\hat{a}_1, \hat{a}_2)`
        self.seq_pi_trunk = SimBaV2Trunk(
            self.simp_dim + self.act_dim, hidden_dim=hid, num_blocks=1, mlp_ratio=cfg.mlp_ratio
        )
        self.seq_pi_head = SimBaV2ReadoutHead(hid, 2 * self.act_dim * cfg.act_bins, init_scale=0.05)

        if self.rep_mode == "dpsr":
            # Direct 3-Step Interventional PSR Test Trunk: `(\tilde{z}_t, a_0, a_1, a_2) -> outcomes`
            psr_in = self.simp_dim + 3 * self.act_dim
            self.psr_trunk = BatchedSimBaV2Trunk(
                self.ens, psr_in, hidden_dim=hid, num_blocks=cfg.rep_blocks, mlp_ratio=cfg.mlp_ratio
            )
            self.psr_r_fine_head = BatchedSimBaV2ReadoutHead(self.ens, hid, 3 * cfg.rew_fine_bins, init_scale=0.03)
            self.psr_r_macro_head = BatchedSimBaV2ReadoutHead(self.ens, hid, 3 * cfg.macro_bins, init_scale=0.03)
            self.psr_cont3_head = BatchedSimBaV2ReadoutHead(self.ens, hid, 3, init_scale=0.05, init_bias=3.0)
            # Ground-truth multi-horizon {5, 20, 50}-step empirical reward-sum & survival test heads!
            self.psr_rmh_head = BatchedSimBaV2ReadoutHead(self.ens, hid, 3 * cfg.macro_bins, init_scale=0.03)
            self.psr_cmh_head = BatchedSimBaV2ReadoutHead(self.ens, hid, 3, init_scale=0.05, init_bias=2.5)
            # 3-step outcome-conditioned terminal value readouts (macro 101-bin & fine 255-bin)
            self.psr_v_macro_head = BatchedSimBaV2ReadoutHead(self.ens, hid, cfg.macro_bins, init_scale=0.03)
            self.psr_v_duel_head = BatchedSimBaV2ReadoutHead(self.ens, hid, cfg.v_duel_bins, init_scale=0.03)
        else:
            # SCAR-JEPA self-referential latent-to-latent dynamics on `Delta_8^{16}`
            self.abar_trunk = SimBaV2Trunk(self.simp_dim, hidden_dim=hid, num_blocks=1, mlp_ratio=cfg.mlp_ratio)
            self.abar_head = SimBaV2ReadoutHead(hid, self.act_dim * cfg.act_bins, init_scale=0.04)
            self.pass_trunk = SimBaV2Trunk(self.simp_dim, hidden_dim=hid, num_blocks=1, mlp_ratio=cfg.mlp_ratio)
            self.pass_head = SimBaV2ReadoutHead(hid, self.simp_dim, init_scale=0.10)

            self.jepa_trunk = BatchedSimBaV2Trunk(
                self.ens, self.simp_dim + self.act_dim, hidden_dim=hid, num_blocks=cfg.rep_blocks, mlp_ratio=cfg.mlp_ratio
            )
            self.jepa_dlog_head = BatchedSimBaV2ReadoutHead(self.ens, hid, self.simp_dim, init_scale=0.12)
            self.jepa_rfine_head = BatchedSimBaV2ReadoutHead(self.ens, hid, cfg.rew_fine_bins, init_scale=0.03)
            self.jepa_rmacro_head = BatchedSimBaV2ReadoutHead(self.ens, hid, cfg.macro_bins, init_scale=0.03)
            self.jepa_cont_head = BatchedSimBaV2ReadoutHead(self.ens, hid, 1, init_scale=0.05, init_bias=3.0)
            self.jepa_vmacro_head = BatchedSimBaV2ReadoutHead(self.ens, hid, cfg.macro_bins, init_scale=0.03)
            self.jepa_vduel_head = BatchedSimBaV2ReadoutHead(self.ens, hid, cfg.v_duel_bins, init_scale=0.03)

    def predict_seq_actions_logits(self, zh_t: torch.Tensor, a_0: torch.Tensor) -> torch.Tensor:
        B = zh_t.shape[0]
        h = self.seq_pi_trunk(torch.cat([zh_t, a_0], dim=-1))
        return self.seq_pi_head(h).reshape(B, 2, self.act_dim, self.act_dist.num_bins)

    def predict_seq_actions(self, zh_t: torch.Tensor, a_0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        acts = self.act_dist.decode(self.predict_seq_actions_logits(zh_t, a_0))
        return acts[:, 0], acts[:, 1]

    def forward_dpsr_test(
        self,
        zh_t: torch.Tensor,
        a_0: torch.Tensor,
        a_1: torch.Tensor,
        a_2: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B = zh_t.shape[0]
        inp = torch.cat([zh_t, a_0, a_1, a_2], dim=-1).unsqueeze(0).expand(self.ens, -1, -1)
        h = self.psr_trunk(inp)
        return {
            "feat": h,
            "r_fine_log": self.psr_r_fine_head(h).reshape(self.ens, B, 3, -1),
            "r_macro_log": self.psr_r_macro_head(h).reshape(self.ens, B, 3, -1),
            "cont3_log": self.psr_cont3_head(h),
            "rmh_log": self.psr_rmh_head(h).reshape(self.ens, B, 3, -1),
            "cmh_log": self.psr_cmh_head(h),
            "v_macro_log": self.psr_v_macro_head(h),
            "v_duel_log": self.psr_v_duel_head(h),
        }

    def step_scar_jepa(
        self, p_e: torch.Tensor, a_e: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = p_e.shape[1]
        log_prior = torch.log(torch.clamp(p_e, min=1e-6))
        zc_det = center_simplex_coords(p_e.detach(), self.V).reshape(-1, self.simp_dim)
        pass_dlog = self.pass_head(self.pass_trunk(zc_det)).reshape(self.ens, B, self.L, self.V)
        pass_logits = log_prior.reshape(self.ens, B, self.L, self.V) + pass_dlog

        with torch.no_grad():
            abar = self.act_dist.decode(
                self.abar_head(self.abar_trunk(zc_det)).reshape(self.ens, B, self.act_dim, -1)
            )
        delta_a = a_e - abar
        zc = center_simplex_coords(p_e, self.V)
        h = self.jepa_trunk(torch.cat([zc, delta_a], dim=-1))
        d_logits = 3.0 * torch.tanh(self.jepa_dlog_head(h).reshape(self.ens, B, self.L, self.V) / 3.0)
        steered_logits = pass_logits.detach() + d_logits
        next_p = F.softmax(steered_logits, dim=-1).reshape(self.ens, B, self.simp_dim)
        return (
            next_p,
            pass_logits,
            steered_logits,
            self.jepa_rfine_head(h),
            self.jepa_rmacro_head(h),
            self.jepa_cont_head(h).squeeze(-1),
        )


class BaseMultiHorizonPotential(nn.Module):
    """Isolated Fused-Twin `SimBaV2` 101-Bin (`atom_scale=1.0`) Multi-Horizon Base Potential `Q_{1,2}(x, a)`."""

    def __init__(self, x_dim: int, act_dim: int, cfg: SCARControlConfig):
        super().__init__()
        self.xa_dim = int(x_dim + act_dim)
        self.trunk = BatchedSimBaV2Trunk(
            2, self.xa_dim, hidden_dim=cfg.q_hidden_dim, num_blocks=cfg.num_blocks, mlp_ratio=cfg.mlp_ratio
        )
        self.q_head = BatchedSimBaV2ReadoutHead(2, cfg.q_hidden_dim, cfg.macro_bins, init_scale=0.03)

    def forward_logits(self, x: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig = x.shape[:-1]
        xa = torch.cat([x, a], dim=-1).reshape(1, -1, self.xa_dim).expand(2, -1, -1)
        q_both = self.q_head(self.trunk(xa))
        return q_both[0].reshape(*orig, -1), q_both[1].reshape(*orig, -1)

    def target_value(self, x: torch.Tensor, a: torch.Tensor, dist: ExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.forward_logits(x, a)
        return torch.minimum(dist.decode(l1), dist.decode(l2))

    def actor_value(self, x: torch.Tensor, a: torch.Tensor, dist: ExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.forward_logits(x, a)
        q1, q2 = dist.decode(l1), dist.decode(l2)
        return 0.75 * torch.minimum(q1, q2) + 0.25 * 0.5 * (q1 + q2)


class MultiHorizonDuelingCritic(nn.Module):
    """Isolated Fused-Twin `SimBaV2` 255-Bin `V_duel(x)` + 101-Bin Linear `A_duel(x, a)`."""

    def __init__(self, x_dim: int, act_dim: int, cfg: SCARControlConfig):
        super().__init__()
        self.x_dim = int(x_dim)
        self.xa_dim = int(x_dim + act_dim)
        self.v_trunk = BatchedSimBaV2Trunk(
            2, self.x_dim, hidden_dim=cfg.duel_hidden_dim, num_blocks=cfg.num_blocks, mlp_ratio=cfg.mlp_ratio
        )
        self.v_head = BatchedSimBaV2ReadoutHead(2, cfg.duel_hidden_dim, cfg.v_duel_bins, init_scale=0.03)

        self.a_trunk = BatchedSimBaV2Trunk(
            2, self.xa_dim, hidden_dim=cfg.duel_hidden_dim, num_blocks=cfg.num_blocks, mlp_ratio=cfg.mlp_ratio
        )
        self.a_head = BatchedSimBaV2ReadoutHead(2, cfg.duel_hidden_dim, cfg.adv_bins, init_scale=0.02)

    def forward_v_logits(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig = x.shape[:-1]
        xf = x.reshape(1, -1, self.x_dim).expand(2, -1, -1)
        vl = self.v_head(self.v_trunk(xf))
        return vl[0].reshape(*orig, -1), vl[1].reshape(*orig, -1)

    def forward_adv_logits(self, x: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig = x.shape[:-1]
        xa = torch.cat([x, a], dim=-1).reshape(1, -1, self.xa_dim).expand(2, -1, -1)
        al = self.a_head(self.a_trunk(xa))
        return al[0].reshape(*orig, -1), al[1].reshape(*orig, -1)

    def forward_logits(
        self, x: torch.Tensor, a: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        vl1, vl2 = self.forward_v_logits(x)
        al1, al2 = self.forward_adv_logits(x, a)
        return vl1, vl2, al1, al2

    def target_state_value(self, x: torch.Tensor, v_dist: ExactSymExpCategorical) -> torch.Tensor:
        vl1, vl2 = self.forward_v_logits(x)
        return torch.minimum(v_dist.decode(vl1), v_dist.decode(vl2))

    def conservative_adv(self, x: torch.Tensor, a: torch.Tensor, adv_dist: LinearCategorical) -> torch.Tensor:
        al1, al2 = self.forward_adv_logits(x, a)
        a1, a2 = adv_dist.decode(al1), adv_dist.decode(al2)
        return 0.75 * torch.minimum(a1, a2) + 0.25 * 0.5 * (a1 + a2)

    def centered_advantage_unit(
        self, x: torch.Tensor, a: torch.Tensor, a_ref_det: torch.Tensor, adv_dist: LinearCategorical
    ) -> torch.Tensor:
        adv_a = self.conservative_adv(x, a, adv_dist)
        with torch.no_grad():
            adv_ref = self.conservative_adv(x.detach(), a_ref_det.detach(), adv_dist)
        return adv_a - adv_ref


class SimBaV2LocallyLinearActor(nn.Module):
    """Direct PD + Actuator-Queue Linear Feedback (`pd_dim`) + `SimBaV2` Hyperspherical Residual Policy."""

    def __init__(self, x_dim: int, pd_dim: int, act_dim: int, cfg: SCARControlConfig):
        super().__init__()
        self.pd_dim = int(pd_dim)
        self.log_std_min = float(cfg.log_std_min)
        self.log_std_max = float(cfg.log_std_max)

        self.fc_pd = nn.Linear(self.pd_dim, act_dim)
        nn.init.orthogonal_(self.fc_pd.weight, gain=0.02)
        nn.init.zeros_(self.fc_pd.bias)

        self.trunk = SimBaV2Trunk(
            x_dim, hidden_dim=cfg.actor_hidden_dim, num_blocks=cfg.num_blocks, mlp_ratio=cfg.mlp_ratio
        )
        self.res_mean_head = SimBaV2ReadoutHead(cfg.actor_hidden_dim, act_dim, init_scale=0.02, init_bias=0.0)
        self.log_std_head = SimBaV2ReadoutHead(cfg.actor_hidden_dim, act_dim, init_scale=0.02, init_bias=-0.4)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        mean = self.fc_pd(x[..., : self.pd_dim]) + self.res_mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample_with_centerline(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(x)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        u = mean + eps * std
        pi_stoch = torch.tanh(u)
        pi_det = torch.tanh(mean)
        log_prob_u = -0.5 * (eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        mean_lp = (log_prob_u - log_det_jac).mean(dim=-1)
        return pi_stoch, pi_det, mean_lp, log_std

    @torch.no_grad()
    def act_deterministic(self, x: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(x)
        return torch.tanh(mean)


@dataclass
class FrontierEpisodeRecord:
    ep_return: float
    ep_id: int
    slot_start: int
    slot_count: int
    env_i: int
    s_i: int
    e_i: int


class TrajectoryAndFrontierStore:
    """GPU Trajectory Buffer + `50k`-TTL Elite Replay + Hellinger Frontier Memory + Terminal-Flush Deconvolution."""

    def __init__(
        self,
        num_envs: int,
        cap_per_env: int,
        obs_dim: int,
        act_dim: int,
        cfg: SCARControlConfig,
        device: torch.device,
    ):
        self.num_envs = int(num_envs)
        self.cap = int(cap_per_env)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.simp_dim = int(cfg.simp_dim)
        self.W = int(cfg.history_len)
        self.gamma = float(cfg.gamma)
        self.cfg = cfg
        self.device = device
        self.ttl_ptr_span = max(128, int(cfg.elite_ttl_steps) // self.num_envs)

        self.obs = torch.zeros((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((self.num_envs, self.cap, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((self.num_envs, self.cap, act_dim), dtype=torch.float32, device=device)
        self.raw_rew = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.rew = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.term = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.expl_dev = torch.zeros((self.num_envs, self.cap), dtype=torch.float32, device=device)
        self.ep_start = torch.zeros((self.num_envs, self.cap), dtype=torch.long, device=device)
        self.ep_end = torch.full((self.num_envs, self.cap), 999_999_999, dtype=torch.long, device=device)
        self.ep_id_grid = torch.full((self.num_envs, self.cap), -1, dtype=torch.long, device=device)

        self.ptr = 0
        self.num_episodes = 0
        self.cur_ep_start = np.zeros((self.num_envs,), dtype=np.int64)
        self.cur_ep_id = np.arange(self.num_envs, dtype=np.int64)
        self.next_ep_id = int(self.num_envs)

        self.ptr_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.ptr_f32_gpu = torch.ones((), dtype=torch.float32, device=device)
        self.max_ptr_gpu = torch.zeros((), dtype=torch.long, device=device)
        self.rec_lo_f64_gpu = torch.zeros((), dtype=torch.float64, device=device)
        self.rec_span_f64_gpu = torch.ones((), dtype=torch.float64, device=device)

        self.max_frontier_episodes = max(4, int(cfg.max_frontier_episodes))
        self.elite_env_gpu = torch.zeros((self.max_frontier_episodes,), dtype=torch.long, device=device)
        self.elite_s_gpu = torch.zeros((self.max_frontier_episodes,), dtype=torch.long, device=device)
        self.elite_span_f64_gpu = torch.ones((self.max_frontier_episodes,), dtype=torch.float64, device=device)
        self.num_elite_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.max_elite_idx_gpu = torch.zeros((), dtype=torch.long, device=device)
        self.has_elite_gpu = torch.zeros((), dtype=torch.bool, device=device)

        max_h = max(cfg.wm_horizon, cfg.h_short, cfg.h_mid, cfg.h_long, 128)
        steps_ar = torch.arange(max_h + 1, dtype=torch.float32, device=device)
        self.gamma_pows = self.gamma ** steps_ar
        self.zero_act = torch.zeros((1, 1, self.act_dim), dtype=torch.float32, device=device)

        self.obs_mean = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
        self.obs_inv_std = torch.ones((obs_dim,), dtype=torch.float32, device=device)
        self.delta_inv_std = torch.ones((obs_dim,), dtype=torch.float32, device=device)
        self.obs_clip = float(cfg.obs_clip)
        self.delta_clip = float(cfg.delta_clip)

        self.rec_cap = int(cfg.mem_recency_cap)
        self.frontier_block_size = max(1, int(cfg.mem_frontier_cap) // self.max_frontier_episodes)
        self.frontier_cap = self.frontier_block_size * self.max_frontier_episodes
        self.mem_cap = self.rec_cap + self.frontier_cap

        self.mem_env_idx = torch.zeros((self.mem_cap,), dtype=torch.long, device=device)
        self.mem_t_idx = torch.zeros((self.mem_cap,), dtype=torch.long, device=device)
        self.mem_ep_end = torch.zeros((self.mem_cap,), dtype=torch.long, device=device)
        self.mem_ep_id = torch.full((self.mem_cap,), -1, dtype=torch.long, device=device)
        self.mem_z_hell = torch.zeros((self.mem_cap, self.simp_dim), dtype=torch.float32, device=device)
        self.mem_act = torch.zeros((self.mem_cap, self.act_dim), dtype=torch.float32, device=device)
        self.mem_r50 = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_disc50 = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_g_real = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_g_tilde = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)
        self.mem_dg_resid = torch.zeros((self.mem_cap,), dtype=torch.float32, device=device)

        self.qbank_half = max(256, int(cfg.fast_query_bank_cap) // 2)
        self.qbank_cap = 2 * self.qbank_half
        self.qbank_z = torch.zeros((self.qbank_cap, self.simp_dim), dtype=torch.float32, device=device)
        self.qbank_a = torch.zeros((self.qbank_cap, self.act_dim), dtype=torch.float32, device=device)
        self.qbank_g = torch.zeros((self.qbank_cap,), dtype=torch.float32, device=device)
        self.qbank_dg = torch.zeros((self.qbank_cap,), dtype=torch.float32, device=device)
        self.qbank_e = torch.zeros((self.qbank_cap,), dtype=torch.long, device=device)
        self.qbank_t = torch.zeros((self.qbank_cap,), dtype=torch.long, device=device)
        self.qbank_resid_std = torch.full((), 0.1, dtype=torch.float32, device=device)

        self.rec_ptr = 0
        self.rec_size = 0
        self.frontier_records: List[FrontierEpisodeRecord] = []
        self.free_frontier_slots: List[int] = [
            self.rec_cap + k * self.frontier_block_size for k in range(self.max_frontier_episodes)
        ]

    def _expire_stale_frontier_records(self) -> None:
        if not self.frontier_records:
            return
        min_valid_e = self.ptr - self.ttl_ptr_span
        kept: List[FrontierEpisodeRecord] = []
        changed = False
        for r in self.frontier_records:
            if r.e_i < min_valid_e:
                self.free_frontier_slots.append(r.slot_start)
                changed = True
            else:
                kept.append(r)
        if changed:
            self.frontier_records = kept
            self._sync_elite_gpu_table()

    def sync_gpu_ptrs(self) -> None:
        self._expire_stale_frontier_records()
        p = max(self.ptr, 1)
        rec_lo = max(0, p - int(self.cfg.recent_window_per_env))
        self.ptr_f64_gpu.fill_(float(p))
        self.ptr_f32_gpu.fill_(float(p))
        self.max_ptr_gpu.fill_(p - 1)
        self.rec_lo_f64_gpu.fill_(float(rec_lo))
        self.rec_span_f64_gpu.fill_(float(max(1, p - rec_lo)))

    def _sync_elite_gpu_table(self) -> None:
        n_el = len(self.frontier_records)
        if n_el == 0:
            self.has_elite_gpu.fill_(False)
            self.num_elite_f64_gpu.fill_(1.0)
            self.max_elite_idx_gpu.fill_(0)
            return
        envs_np = np.array([r.env_i for r in self.frontier_records], dtype=np.int64)
        s_np = np.array([r.s_i for r in self.frontier_records], dtype=np.int64)
        span_np = np.array([max(1, r.e_i - r.s_i + 1) for r in self.frontier_records], dtype=np.float64)
        self.elite_env_gpu[:n_el].copy_(torch.as_tensor(envs_np, dtype=torch.long, device=self.device))
        self.elite_s_gpu[:n_el].copy_(torch.as_tensor(s_np, dtype=torch.long, device=self.device))
        self.elite_span_f64_gpu[:n_el].copy_(torch.as_tensor(span_np, dtype=torch.float64, device=self.device))
        self.num_elite_f64_gpu.fill_(float(n_el))
        self.max_elite_idx_gpu.fill_(n_el - 1)
        self.has_elite_gpu.fill_(True)

    def sync_normalization(
        self, obs_rms: RunningMeanStd, delta_rms: ZeroCenteredRMS, obs_clip: float, delta_clip: float
    ) -> None:
        self.obs_clip = float(obs_clip)
        self.delta_clip = float(delta_clip)
        self.obs_mean.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=self.device))
        self.obs_inv_std.copy_(torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=self.device) + 1e-8))
        self.delta_inv_std.copy_(
            torch.rsqrt(torch.as_tensor(delta_rms.sq_mean, dtype=torch.float32, device=self.device) + 1e-6)
        )

    def norm_obs(self, raw_o: torch.Tensor) -> torch.Tensor:
        return torch.clamp((raw_o - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)

    def norm_delta(self, raw_d: torch.Tensor) -> torch.Tensor:
        return torch.clamp(raw_d * self.delta_inv_std, -self.delta_clip, self.delta_clip)

    @torch.no_grad()
    def build_x_from_windows(self, win_obs: torch.Tensor, win_act: torch.Tensor, sysid_targ: CausalSysIDEncoder) -> torch.Tensor:
        no = self.norm_obs(win_obs[:, -1])
        nd = self.norm_delta(win_obs[:, 1:] - win_obs[:, :-1])
        z_sys = sysid_targ.forward_single(nd, win_act)
        return torch.cat([no, nd[:, -1], win_act[:, -1], win_act[:, -2], z_sys], dim=-1)

    @torch.no_grad()
    def build_zh_and_x_from_windows(
        self,
        win_obs: torch.Tensor,
        win_act: torch.Tensor,
        sysid_targ: CausalSysIDEncoder,
        simp_targ: SimBaV2SimplicialEncoder,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_ctrl = self.build_x_from_windows(win_obs, win_act, sysid_targ)
        p_simp, _ = simp_targ(x_ctrl)
        return hellinger_embed(p_simp), x_ctrl

    def _gather_windows_at_step(self, env_idx: torch.Tensor, t_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.ep_start[env_idx, t_idx]
        offs_h = torch.arange(-(self.W - 1), 1, dtype=torch.long, device=self.device)
        q_obs = torch.maximum(t_idx[:, None] + offs_h[None, :], s[:, None])
        win_obs = self.obs[env_idx[:, None], q_obs]

        offs_a = torch.arange(-(self.W - 1), 0, dtype=torch.long, device=self.device)
        raw_qa = t_idx[:, None] + offs_a[None, :]
        act_val = raw_qa >= s[:, None]
        qa = torch.maximum(raw_qa, s[:, None])
        win_act = torch.where(act_val.unsqueeze(-1), self.act[env_idx[:, None], qa], self.zero_act)
        return win_obs, win_act

    def _gather_after_windows(
        self, env_idx: torch.Tensor, last_q: torch.Tensor, s: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        offs_prev = torch.arange(-(self.W - 2), 1, dtype=torch.long, device=self.device)
        slots_prev = torch.maximum(last_q[:, None] + offs_prev[None, :], s[:, None])
        obs_prev = self.obs[env_idx[:, None], slots_prev]
        obs_final = self.next_obs[env_idx, last_q].unsqueeze(1)
        boot_obs = torch.cat([obs_prev, obs_final], dim=1)

        raw_act_slots = last_q[:, None] + offs_prev[None, :]
        act_valid = raw_act_slots >= s[:, None]
        clamped_act_slots = torch.maximum(raw_act_slots, s[:, None])
        boot_act = torch.where(act_valid.unsqueeze(-1), self.act[env_idx[:, None], clamped_act_slots], self.zero_act)
        return boot_obs, boot_act

    @property
    def frontier_size(self) -> int:
        return sum(r.slot_count for r in self.frontier_records)

    @property
    def mem_size(self) -> int:
        return int(self.rec_size + self.frontier_size)

    def _active_slot_indices(self) -> torch.Tensor:
        parts = []
        if self.rec_size > 0:
            parts.append(torch.arange(0, self.rec_size, dtype=torch.long, device=self.device))
        for r in self.frontier_records:
            parts.append(torch.arange(r.slot_start, r.slot_start + r.slot_count, dtype=torch.long, device=self.device))
        if not parts:
            return torch.empty((0,), dtype=torch.long, device=self.device)
        return torch.cat(parts, dim=0)

    @torch.no_grad()
    def add_step_batch(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        next_obs: np.ndarray,
        term: np.ndarray,
        done: np.ndarray,
        expl_dev: np.ndarray,
        sysid_targ: CausalSysIDEncoder,
        simp_targ: SimBaV2SimplicialEncoder,
        duel_targ: MultiHorizonDuelingCritic,
        v_duel_dist: ExactSymExpCategorical,
    ) -> None:
        p = self.ptr
        assert p < self.cap
        rew_t = torch.as_tensor(rew, dtype=torch.float32, device=self.device)
        self.obs[:, p].copy_(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        self.act[:, p].copy_(torch.as_tensor(act, dtype=torch.float32, device=self.device))
        self.raw_rew[:, p].copy_(rew_t)
        self.rew[:, p].copy_(rew_t)
        self.next_obs[:, p].copy_(torch.as_tensor(next_obs, dtype=torch.float32, device=self.device))
        self.term[:, p].copy_(torch.as_tensor(term, dtype=torch.float32, device=self.device))
        self.expl_dev[:, p].copy_(torch.as_tensor(expl_dev, dtype=torch.float32, device=self.device))
        self.ep_start[:, p].copy_(torch.as_tensor(self.cur_ep_start, dtype=torch.long, device=self.device))
        self.ep_id_grid[:, p].copy_(torch.as_tensor(self.cur_ep_id, dtype=torch.long, device=self.device))
        self.ptr = p + 1

        for i in range(self.num_envs):
            if done[i]:
                s_i = int(self.cur_ep_start[i])
                eid_num = int(self.cur_ep_id[i])
                T = p - s_i + 1
                self.ep_end[i, s_i : p + 1] = p
                self.num_episodes += 1

                raw_ep_ret = float(self.raw_rew[i, s_i : p + 1].sum().item())
                ended_by_failure = bool(term[i] > 0.5)

                # Task-agnostic causal terminal-flush deconvolution (e.g., hopper_delayed50 failure flush)
                if (
                    ended_by_failure
                    and T >= 2
                    and float(rew[i]) > 0.0
                    and float(self.raw_rew[i, p - 1].item()) == 0.0
                ):
                    prev_r = self.raw_rew[i, s_i:p]
                    nz = torch.nonzero(prev_r.abs() > 1e-8, as_tuple=False)
                    first_zero = int(s_i + int(nz[-1].item()) + 1) if nz.numel() > 0 else s_i
                    n_alive_zero = p - first_zero
                    if n_alive_zero >= 1:
                        self.rew[i, first_zero:p] = float(rew[i]) / float(n_alive_zero)
                        self.rew[i, p] = 0.0

                self._ingest_completed_episode(
                    env_i=i,
                    s_i=s_i,
                    e_i=p,
                    ep_id=eid_num,
                    raw_ep_ret=raw_ep_ret,
                    ended_by_failure=ended_by_failure,
                    sysid_targ=sysid_targ,
                    simp_targ=simp_targ,
                    duel_targ=duel_targ,
                    v_duel_dist=v_duel_dist,
                )
                self.cur_ep_start[i] = p + 1
                self.cur_ep_id[i] = self.next_ep_id
                self.next_ep_id += 1

    @torch.no_grad()
    def _ingest_completed_episode(
        self,
        env_i: int,
        s_i: int,
        e_i: int,
        ep_id: int,
        raw_ep_ret: float,
        ended_by_failure: bool,
        sysid_targ: CausalSysIDEncoder,
        simp_targ: SimBaV2SimplicialEncoder,
        duel_targ: MultiHorizonDuelingCritic,
        v_duel_dist: ExactSymExpCategorical,
        allow_frontier: bool = True,
    ) -> None:
        T = e_i - s_i + 1
        ep_rews = self.rew[env_i, s_i : e_i + 1]
        if not ended_by_failure and T >= 20:
            v_tail = float(ep_rews[max(0, T - 50) :].mean().item()) / max(1.0 - self.gamma, 1e-4)
        else:
            v_tail = 0.0

        ep_rews_np = ep_rews.cpu().numpy()
        rtg_np = np.empty((T,), dtype=np.float32)
        running = float(v_tail)
        for idx_rev in range(T - 1, -1, -1):
            running = float(ep_rews_np[idx_rev]) + self.gamma * running
            rtg_np[idx_rev] = running
        g_real = torch.as_tensor(rtg_np, dtype=torch.float32, device=self.device)

        t_coords = torch.arange(s_i, e_i + 1, dtype=torch.long, device=self.device)
        e_coords = torch.full_like(t_coords, env_i)
        ep_end_vec = torch.full_like(t_coords, e_i)
        s_vec = torch.full_like(t_coords, s_i)

        w_obs, w_act = self._gather_windows_at_step(e_coords, t_coords)
        term_obs, term_act = self._gather_after_windows(e_coords[-1:], t_coords[-1:], s_vec[-1:])
        all_zh, all_x = self.build_zh_and_x_from_windows(
            torch.cat([w_obs, term_obs], dim=0),
            torch.cat([w_act, term_act], dim=0),
            sysid_targ,
            simp_targ,
        )
        x_ep = all_x[:T]
        zh_ep = all_zh[:T]
        x50_ep = all_x[torch.clamp(torch.arange(T, dtype=torch.long, device=self.device) + self.cfg.h_long, max=T)]

        offs50 = torch.arange(self.cfg.h_long, dtype=torch.long, device=self.device)
        q_grid = t_coords[:, None] + offs50[None, :]
        valid = q_grid <= e_i
        rews50 = torch.where(valid, self.rew[env_i, torch.clamp(q_grid, max=e_i)], 0.0)
        r50 = torch.matmul(rews50, self.gamma_pows[: self.cfg.h_long])
        last_q = torch.clamp(t_coords + (self.cfg.h_long - 1), max=e_i)
        disc50 = self.gamma_pows[last_q - t_coords + 1] * (1.0 - self.term[env_i, last_q])
        acts_ep = self.act[env_i, s_i : e_i + 1]

        v_both = duel_targ.target_state_value(torch.cat([x_ep, x50_ep], dim=0), v_duel_dist)
        v0_ep, v50_ep = torch.chunk(v_both, 2, dim=0)
        g_tilde = torch.maximum(g_real, r50 + disc50 * v50_ep)
        dg_resid = g_tilde - v0_ep

        self._insert_recency(
            e_coords, t_coords, ep_end_vec, ep_id, zh_ep, acts_ep, r50, disc50, g_real, g_tilde, dg_resid
        )
        if allow_frontier and T >= 8:
            self._maybe_insert_frontier(
                raw_ep_ret, ep_id, env_i, s_i, e_i, e_coords, t_coords, ep_end_vec,
                zh_ep, acts_ep, r50, disc50, g_real, g_tilde, dg_resid,
            )

    def _write_slots(
        self, sl: slice, e_c: torch.Tensor, t_c: torch.Tensor, end_c: torch.Tensor, ep_id: int,
        zh: torch.Tensor, act: torch.Tensor, r50: torch.Tensor, disc50: torch.Tensor,
        g_real: torch.Tensor, g_tilde: torch.Tensor, dg_resid: torch.Tensor,
    ) -> None:
        self.mem_env_idx[sl] = e_c
        self.mem_t_idx[sl] = t_c
        self.mem_ep_end[sl] = end_c
        self.mem_ep_id[sl] = ep_id
        self.mem_z_hell[sl] = zh
        self.mem_act[sl] = act
        self.mem_r50[sl] = r50
        self.mem_disc50[sl] = disc50
        self.mem_g_real[sl] = g_real
        self.mem_g_tilde[sl] = g_tilde
        self.mem_dg_resid[sl] = dg_resid

    def _insert_recency(
        self, e_c: torch.Tensor, t_c: torch.Tensor, end_c: torch.Tensor, ep_id: int,
        zh: torch.Tensor, act: torch.Tensor, r50: torch.Tensor, disc50: torch.Tensor,
        g_real: torch.Tensor, g_tilde: torch.Tensor, dg_resid: torch.Tensor,
    ) -> None:
        n = int(t_c.shape[0])
        if n > self.rec_cap:
            e_c, t_c, end_c = e_c[-self.rec_cap :], t_c[-self.rec_cap :], end_c[-self.rec_cap :]
            zh, act = zh[-self.rec_cap :], act[-self.rec_cap :]
            r50, disc50 = r50[-self.rec_cap :], disc50[-self.rec_cap :]
            g_real, g_tilde, dg_resid = g_real[-self.rec_cap :], g_tilde[-self.rec_cap :], dg_resid[-self.rec_cap :]
            n = self.rec_cap
        ptr = self.rec_ptr
        end = ptr + n
        if end <= self.rec_cap:
            self._write_slots(slice(ptr, end), e_c, t_c, end_c, ep_id, zh, act, r50, disc50, g_real, g_tilde, dg_resid)
        else:
            f = self.rec_cap - ptr
            self._write_slots(
                slice(ptr, self.rec_cap), e_c[:f], t_c[:f], end_c[:f], ep_id, zh[:f], act[:f],
                r50[:f], disc50[:f], g_real[:f], g_tilde[:f], dg_resid[:f],
            )
            rem = n - f
            self._write_slots(
                slice(0, rem), e_c[f:], t_c[f:], end_c[f:], ep_id, zh[f:], act[f:],
                r50[f:], disc50[f:], g_real[f:], g_tilde[f:], dg_resid[f:],
            )
        self.rec_ptr = end % self.rec_cap
        self.rec_size = min(self.rec_size + n, self.rec_cap)

    def _maybe_insert_frontier(
        self, ep_ret: float, ep_id: int, env_i: int, s_i: int, e_i: int,
        e_c: torch.Tensor, t_c: torch.Tensor, end_c: torch.Tensor,
        zh: torch.Tensor, act: torch.Tensor, r50: torch.Tensor, disc50: torch.Tensor,
        g_real: torch.Tensor, g_tilde: torch.Tensor, dg_resid: torch.Tensor,
    ) -> None:
        self._expire_stale_frontier_records()
        B_blk = self.frontier_block_size
        if self.free_frontier_slots:
            slot_start = self.free_frontier_slots.pop()
            replace_pos = None
        else:
            worst_pos = min(
                range(len(self.frontier_records)),
                key=lambda idx: (self.frontier_records[idx].ep_return, self.frontier_records[idx].e_i),
            )
            if ep_ret < self.frontier_records[worst_pos].ep_return:
                return
            slot_start = self.frontier_records[worst_pos].slot_start
            replace_pos = worst_pos

        T = int(t_c.shape[0])
        sel = (
            torch.arange(T, dtype=torch.long, device=self.device)
            if T <= B_blk
            else torch.linspace(0, T - 1, B_blk, device=self.device).long()
        )
        cnt = int(sel.shape[0])
        self._write_slots(
            slice(slot_start, slot_start + cnt), e_c[sel], t_c[sel], end_c[sel], ep_id,
            zh[sel], act[sel], r50[sel], disc50[sel], g_real[sel], g_tilde[sel], dg_resid[sel],
        )
        rec = FrontierEpisodeRecord(
            ep_return=ep_ret, ep_id=ep_id, slot_start=slot_start, slot_count=cnt, env_i=env_i, s_i=s_i, e_i=e_i
        )
        if replace_pos is None:
            self.frontier_records.append(rec)
        else:
            self.frontier_records[replace_pos] = rec
        self._sync_elite_gpu_table()

    @torch.no_grad()
    def seed_initial_live_segments_if_empty(
        self,
        sysid_targ: CausalSysIDEncoder,
        simp_targ: SimBaV2SimplicialEncoder,
        duel_targ: MultiHorizonDuelingCritic,
        v_duel_dist: ExactSymExpCategorical,
    ) -> None:
        if self.mem_size == 0 and self.ptr >= self.cfg.h_long + 16:
            e_end = self.ptr - 1
            for i in range(self.num_envs):
                s_i = int(self.cur_ep_start[i])
                if (e_end - s_i + 1) >= self.cfg.h_long + 8:
                    self._ingest_completed_episode(
                        env_i=i,
                        s_i=s_i,
                        e_i=e_end,
                        ep_id=int(self.cur_ep_id[i]),
                        raw_ep_ret=float(self.raw_rew[i, s_i : e_end + 1].sum().item()),
                        ended_by_failure=False,
                        sysid_targ=sysid_targ,
                        simp_targ=simp_targ,
                        duel_targ=duel_targ,
                        v_duel_dist=v_duel_dist,
                        allow_frontier=False,
                    )
        self.refresh_static_query_bank(sysid_targ, simp_targ, duel_targ, v_duel_dist)

    @torch.no_grad()
    def refresh_static_query_bank(
        self,
        sysid_targ: CausalSysIDEncoder,
        simp_targ: SimBaV2SimplicialEncoder,
        duel_targ: MultiHorizonDuelingCritic,
        v_duel_dist: ExactSymExpCategorical,
    ) -> None:
        self._expire_stale_frontier_records()
        slots = self._active_slot_indices()
        N = int(slots.shape[0])
        if N == 0:
            return
        H = self.qbank_half
        rec_pick = (
            torch.linspace(0, self.rec_size - 1, H, device=self.device).long()
            if self.rec_size > 0
            else slots[torch.arange(H, device=self.device) % N]
        )
        if len(self.frontier_records) > 0:
            fr_all = torch.cat(
                [torch.arange(r.slot_start, r.slot_start + r.slot_count, dtype=torch.long, device=self.device) for r in self.frontier_records],
                dim=0,
            )
            Nf = int(fr_all.shape[0])
            fr_pick = (
                fr_all[torch.linspace(0, Nf - 1, H, device=self.device).long()]
                if Nf >= H
                else fr_all[torch.arange(H, device=self.device) % Nf]
            )
        else:
            fr_pick = rec_pick

        bank_idx = torch.cat([rec_pick, fr_pick], dim=0)
        e_b = self.mem_env_idx[bank_idx]
        t_b = self.mem_t_idx[bank_idx]
        end_b = self.mem_ep_end[bank_idx]
        s_b = self.ep_start[e_b, t_b]

        wo_0, wa_0 = self._gather_windows_at_step(e_b, t_b)
        zh0_b, x0_b = self.build_zh_and_x_from_windows(wo_0, wa_0, sysid_targ, simp_targ)
        last50 = torch.minimum(t_b + (self.cfg.h_long - 1), end_b)
        wo_50, wa_50 = self._gather_after_windows(e_b, last50, s_b)
        x50_b = self.build_x_from_windows(wo_50, wa_50, sysid_targ)

        v_both = duel_targ.target_state_value(torch.cat([x0_b, x50_b], dim=0), v_duel_dist)
        v0_b, v50_b = torch.chunk(v_both, 2, dim=0)
        g_tilde_b = torch.maximum(self.mem_g_real[bank_idx], self.mem_r50[bank_idx] + self.mem_disc50[bank_idx] * v50_b)
        dg_b = g_tilde_b - v0_b

        self.mem_z_hell[bank_idx] = zh0_b
        self.mem_g_tilde[bank_idx] = g_tilde_b
        self.mem_dg_resid[bank_idx] = dg_b
        self.qbank_z.copy_(zh0_b)
        self.qbank_a.copy_(self.mem_act[bank_idx])
        self.qbank_g.copy_(g_tilde_b)
        self.qbank_dg.copy_(dg_b)
        self.qbank_e.copy_(e_b)
        self.qbank_t.copy_(t_b)
        self.qbank_resid_std.copy_(torch.clamp(dg_b.std(), min=1e-3))

    def _sample_stratified_coords(self, total_b: int) -> Tuple[torch.Tensor, torch.Tensor]:
        b_rec = int(round(total_b * self.cfg.recent_batch_frac))
        b_eli = int(round(total_b * self.cfg.elite_batch_frac))
        b_uni = total_b - b_rec - b_eli

        u_env = torch.rand((total_b,), dtype=torch.float64, device=self.device)
        env_rand = torch.clamp((u_env * float(self.num_envs)).long(), 0, self.num_envs - 1)
        t_uni = torch.minimum((torch.rand((b_uni,), dtype=torch.float64, device=self.device) * self.ptr_f64_gpu).long(), self.max_ptr_gpu)
        t_rec = torch.minimum(
            (self.rec_lo_f64_gpu + torch.rand((b_rec,), dtype=torch.float64, device=self.device) * self.rec_span_f64_gpu).long(),
            self.max_ptr_gpu,
        )
        u_ek = torch.rand((b_eli,), dtype=torch.float64, device=self.device)
        k_eli = torch.minimum((u_ek * self.num_elite_f64_gpu).long(), self.max_elite_idx_gpu)
        u_et = torch.rand((b_eli,), dtype=torch.float64, device=self.device)
        t_eli_raw = self.elite_s_gpu[k_eli] + (u_et * self.elite_span_f64_gpu[k_eli]).long()
        t_eli_fb = torch.minimum((u_et * self.ptr_f64_gpu).long(), self.max_ptr_gpu)
        t_eli = torch.where(self.has_elite_gpu, torch.minimum(t_eli_raw, self.max_ptr_gpu), t_eli_fb)
        env_eli = torch.where(self.has_elite_gpu, self.elite_env_gpu[k_eli], env_rand[b_uni + b_rec :])

        env_idx = torch.cat([env_rand[: b_uni + b_rec], env_eli], dim=0)
        t_idx = torch.cat([t_uni, t_rec, t_eli], dim=0)
        perm = torch.argsort(torch.rand((total_b,), dtype=torch.float32, device=self.device))
        return env_idx[perm], t_idx[perm]

    def _multi_step_return_and_boot(
        self, env_idx: torch.Tensor, t_idx: torch.Tensor, s: torch.Tensor, e: torch.Tensor, horizon_n: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        offs = torch.arange(horizon_n, dtype=torch.long, device=self.device)
        q_grid = t_idx[:, None] + offs[None, :]
        valid = q_grid <= e[:, None]
        q_clamped = torch.minimum(q_grid, e[:, None])

        rews = torch.where(valid, self.rew[env_idx[:, None], q_clamped], 0.0)
        disc_rew_sum = torch.matmul(rews, self.gamma_pows[:horizon_n])
        devs = torch.where(valid[:, 1:], self.expl_dev[env_idx[:, None], q_clamped[:, 1:]], 0.0)
        cum_expl_dev = devs.sum(dim=-1)

        last_q = torch.minimum(t_idx + (horizon_n - 1), e)
        steps_taken = last_q - t_idx + 1
        alive_after = 1.0 - self.term[env_idx, last_q]
        boot_discount = self.gamma_pows[steps_taken] * alive_after
        boot_obs, boot_act = self._gather_after_windows(env_idx, last_q, s)
        return disc_rew_sum, boot_discount, alive_after, cum_expl_dev, boot_obs, boot_act

    def sample_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        B = int(batch_size)
        H_wm = max(3, int(self.cfg.wm_horizon))
        env_idx, t_idx = self._sample_stratified_coords(B)
        age_env_steps = torch.clamp(self.ptr_f32_gpu - t_idx.float(), min=0.0) * float(self.num_envs)
        dev_0 = self.expl_dev[env_idx, t_idx]

        s = self.ep_start[env_idx, t_idx]
        e = torch.minimum(self.ep_end[env_idx, t_idx], self.max_ptr_gpu)

        offs_hist = torch.arange(-(self.W - 1), 1, dtype=torch.long, device=self.device)
        q_hist = torch.maximum(t_idx[:, None] + offs_hist[None, :], s[:, None])
        obs_hist = self.obs[env_idx[:, None], q_hist]

        offs_fut = torch.arange(0, H_wm, dtype=torch.long, device=self.device)
        q_fut_raw = t_idx[:, None] + offs_fut[None, :]
        valid_wm = (q_fut_raw <= e[:, None]).float()
        q_fut = torch.minimum(q_fut_raw, e[:, None])
        obs_fut = self.next_obs[env_idx[:, None], q_fut]
        seq_obs = torch.cat([obs_hist, obs_fut], dim=1)

        offs_act = torch.arange(-(self.W - 1), H_wm, dtype=torch.long, device=self.device)
        q_act_raw = t_idx[:, None] + offs_act[None, :]
        act_valid = (q_act_raw >= s[:, None]) & (q_act_raw <= e[:, None])
        q_act = torch.clamp(q_act_raw, s[:, None], e[:, None])
        seq_act = torch.where(act_valid.unsqueeze(-1), self.act[env_idx[:, None], q_act], self.zero_act)

        fut_rew = torch.where(valid_wm > 0.5, self.rew[env_idx[:, None], q_fut], 0.0)
        fut_term = torch.where(valid_wm > 0.5, self.term[env_idx[:, None], q_fut], 0.0)

        r_5, disc_5, alive_5, dev_5, bobs_5, bact_5 = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, self.cfg.h_short
        )
        r_20, disc_20, alive_20, dev_20, bobs_20, bact_20 = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, self.cfg.h_mid
        )
        r_50, disc_50, alive_50, dev_50, bobs_50, bact_50 = self._multi_step_return_and_boot(
            env_idx, t_idx, s, e, self.cfg.h_long
        )

        return {
            "env_idx": env_idx,
            "t_idx": t_idx,
            "age_env_steps": age_env_steps,
            "dev_0": dev_0,
            "seq_obs": seq_obs,
            "seq_act": seq_act,
            "valid_wm": valid_wm,
            "fut_rew": fut_rew,
            "fut_term": fut_term,
            "r_1": fut_rew[:, 0],
            "disc_1": self.gamma * (1.0 - fut_term[:, 0]),
            "r_5": r_5,
            "disc_5": disc_5,
            "alive_5": alive_5,
            "dev_5": dev_5,
            "bobs_5": bobs_5,
            "bact_5": bact_5,
            "r_20": r_20,
            "disc_20": disc_20,
            "alive_20": alive_20,
            "dev_20": dev_20,
            "bobs_20": bobs_20,
            "bact_20": bact_20,
            "r_50": r_50,
            "disc_50": disc_50,
            "alive_50": alive_50,
            "dev_50": dev_50,
            "bobs_50": bobs_50,
            "bact_50": bact_50,
        }


@torch.no_grad()
def fit_hellinger_frontier_memory(
    query_zh: torch.Tensor,
    qbank_z: torch.Tensor,
    qbank_a: torch.Tensor,
    qbank_g: torch.Tensor,
    qbank_dg: torch.Tensor,
    resid_std: torch.Tensor,
    cfg: SCARControlConfig,
    qbank_e: torch.Tensor,
    qbank_t: torch.Tensor,
    query_e: torch.Tensor,
    query_t: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    B, d = query_zh.shape
    H = qbank_z.shape[0] // 2
    d_f = float(d)
    kr = min(int(cfg.top_k_rec), H)
    kf = min(int(cfg.top_k_front), H)

    def _half_retrieve(sl: slice, k_out: int) -> Tuple[torch.Tensor, torch.Tensor]:
        bz = qbank_z[sl]
        sims = query_zh @ bz.T
        be = qbank_e[sl]
        bt = qbank_t[sl]
        k_pre = min(k_out + 16, H)
        ps, pi = torch.topk(sims, k=k_pre, dim=-1)
        near = (be[pi] == query_e.unsqueeze(1)) & ((bt[pi] - query_t.unsqueeze(1)).abs() <= 8)
        ms = ps.masked_fill(near, -2.0)
        all_m = ms.max(dim=-1, keepdim=True).values < -1.5
        fs = torch.where(all_m, ps, ms)
        ts, pos = torch.topk(fs, k=k_out, dim=-1)
        return ts, torch.gather(pi, dim=1, index=pos)

    sr, ir = _half_retrieve(slice(0, H), kr)
    sf, idx_f = _half_retrieve(slice(H, 2 * H), kf)
    idx_both = torch.cat([ir, idx_f + H], dim=1)
    sims = torch.cat([sr, sf], dim=1)
    K = idx_both.shape[1]

    nb_z = qbank_z[idx_both]
    nb_a = qbank_a[idx_both]
    nb_g = qbank_g[idx_both]
    nb_dg = qbank_dg[idx_both]

    delta_z = nb_z - sims.unsqueeze(-1) * query_zh.unsqueeze(1)
    s_max = sims.max(dim=-1, keepdim=True).values
    w_sim = F.softmax(cfg.kappa_sim * (sims - s_max), dim=-1)

    mu_opt = torch.sum(w_sim * nb_g, dim=-1, keepdim=True)
    sig_opt = torch.sqrt(torch.sum(w_sim * (nb_g - mu_opt).pow(2), dim=-1, keepdim=True) + 1e-6) + 1e-4
    tilde_opt = torch.clamp((nb_g - mu_opt) / sig_opt, -3.0, 3.0)
    w = F.softmax(cfg.kappa_sim * (sims - s_max) + cfg.beta_opt * tilde_opt, dim=-1)

    mu_loc = torch.sum(w_sim * nb_dg, dim=-1, keepdim=True)
    var_loc = torch.sum(w_sim * (nb_dg - mu_loc).pow(2), dim=-1, keepdim=True)
    sig_loc = torch.sqrt(var_loc + 1e-6) + 0.05 * resid_std + 1e-4

    d_bar = torch.bmm(w.unsqueeze(1), delta_z).squeeze(1)
    tilde_z = (delta_z - d_bar.unsqueeze(1)) * math.sqrt(d_f)
    dg_bar = torch.sum(w * nb_dg, dim=-1, keepdim=True)
    delta_y_std = torch.clamp((nb_dg - dg_bar) / sig_loc, -4.0, 4.0)

    sqrt_w = torch.sqrt(w + 1e-8)
    hat_z = sqrt_w.unsqueeze(-1) * tilde_z
    hat_y = (sqrt_w * delta_y_std).unsqueeze(-1)

    act_dim = nb_a.shape[-1]
    gamma_a = float(cfg.act_ridge_nu) * math.sqrt(d_f / float(max(act_dim, 1)))
    a_bar = torch.bmm(w.unsqueeze(1), nb_a).squeeze(1)
    hat_a = sqrt_w.unsqueeze(-1) * ((nb_a - a_bar.unsqueeze(1)) * gamma_a)

    gram = torch.bmm(hat_z, hat_z.transpose(1, 2)) + torch.bmm(hat_a, hat_a.transpose(1, 2))
    tr_gram = gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    lam = cfg.ridge_lambda0 + cfg.ridge_lambda_rel * tr_gram
    reg_gram = gram + lam * torch.eye(K, dtype=gram.dtype, device=gram.device).unsqueeze(0)

    alpha_ridge = (
        batched_spd_cg_solve(reg_gram, hat_y, iters=4) if reg_gram.is_cuda else torch.linalg.solve(reg_gram, hat_y)
    )

    g_std_ridge = torch.bmm(hat_z.transpose(1, 2), alpha_ridge).squeeze(-1) * math.sqrt(d_f)
    g_std_tan = g_std_ridge - torch.sum(g_std_ridge * query_zh, dim=-1, keepdim=True) * query_zh
    g_norm = torch.linalg.vector_norm(g_std_tan, dim=-1, keepdim=True) + 1e-8
    max_n = float(cfg.max_std_slope_norm) * math.sqrt(d_f)
    g_std_tan = g_std_tan * (max_n * torch.tanh(g_norm / max_n) / g_norm)

    top4_cos = torch.topk(sims, k=min(4, K), dim=-1).values.mean(dim=-1, keepdim=True)
    alpha_supp = torch.clamp(
        (top4_cos - cfg.supp_cos_low) / max(cfg.supp_cos_high - cfg.supp_cos_low, 1e-4), 0.0, 1.0
    )

    dg_z = alpha_supp * sig_loc * g_std_tan
    dv_0 = (alpha_supp * (dg_bar - torch.sum(dg_z * d_bar, dim=-1, keepdim=True))).squeeze(-1)
    # Note: hat_a already includes `gamma_a`, so `hat_a^T alpha_ridge` is already in action coordinates!
    g_a_raw = torch.bmm(hat_a.transpose(1, 2), alpha_ridge).squeeze(-1)
    dg_a = alpha_supp * sig_loc * g_a_raw

    return {
        "dv_0": dv_0,
        "dg_z": dg_z,
        "dg_a": dg_a,
        "top4_cos": top4_cos.squeeze(-1),
    }


@torch.no_grad()
def compute_hellinger_novelty(query_zh: torch.Tensor, qbank_z: torch.Tensor) -> torch.Tensor:
    sims = query_zh @ qbank_z.T
    top8 = torch.topk(sims, k=min(8, qbank_z.shape[0]), dim=-1).values.mean(dim=-1)
    return torch.clamp(1.0 - top8, 0.0, 1.0)


class _CombinedCPUEvalModule(nn.Module):
    def __init__(self, sysid: CausalSysIDEncoder, actor: SimBaV2LocallyLinearActor):
        super().__init__()
        self.sysid = sysid
        self.actor = actor

    def forward(self, norm_o_cur: torch.Tensor, norm_delta_7: torch.Tensor, hist_act_7: torch.Tensor) -> torch.Tensor:
        z_sys = self.sysid.forward_single(norm_delta_7, hist_act_7)
        x_ctrl = torch.cat([norm_o_cur, norm_delta_7[:, -1], hist_act_7[:, -1], hist_act_7[:, -2], z_sys], dim=-1)
        mean, _ = self.actor(x_ctrl)
        return torch.tanh(mean)


def build_cpu_eval_actor(
    sysid_targ: CausalSysIDEncoder,
    eval_policy: SimBaV2LocallyLinearActor,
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
        copy.deepcopy(sysid_targ).to(cpu_dev).eval(),
        copy.deepcopy(eval_policy).to(cpu_dev).eval(),
    ).eval()
    with torch.no_grad():
        traced = torch.jit.trace(
            combined,
            (
                torch.zeros((1, obs_dim), dtype=torch.float32),
                torch.zeros((1, history_len - 1, obs_dim), dtype=torch.float32),
                torch.zeros((1, history_len - 1, act_dim), dtype=torch.float32),
            ),
            check_trace=False,
        )
    obs_mean = obs_rms.mean.astype(np.float32).copy()
    obs_inv_std = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
    delta_inv_rms = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).copy()
    o_clip = float(obs_clip)
    d_clip = float(delta_clip)

    @torch.no_grad()
    def _policy_fn(hist_obs: np.ndarray, hist_act: np.ndarray) -> np.ndarray:
        norm_o_cur = np.clip((hist_obs[-1:] - obs_mean) * obs_inv_std, -o_clip, o_clip)
        norm_delta = np.clip((hist_obs[1:] - hist_obs[:-1]) * delta_inv_rms, -d_clip, d_clip)
        act_t = traced(
            torch.from_numpy(norm_o_cur),
            torch.from_numpy(norm_delta).unsqueeze(0),
            torch.from_numpy(np.ascontiguousarray(hist_act, dtype=np.float32)).unsqueeze(0),
        )
        return np.clip(act_t.squeeze(0).numpy().astype(np.float32), -1.0, 1.0)

    return CausalHistoryEvalAdapter(
        obs_dim=obs_dim, act_dim=act_dim, history_len=history_len, policy_fn=_policy_fn, chunk_exec_steps=1
    )


def train_scar_control(
    task_id: str,
    seed: int = 0,
    cfg: SCARControlConfig = make_scar_scale_config("M", rep_mode="dpsr", algo_name="dpsr_v2"),
    device: str = "cuda",
    budget_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_results: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    if task_id not in TASK_SPECS:
        raise ValueError(f"Unknown task_id '{task_id}'. Valid: {ALL_TASKS}")

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    set_global_seed(seed)

    spec = TASK_SPECS[task_id]
    budget_steps = int(budget_override) if budget_override is not None else int(spec.budget_steps)
    eval_interval = int(eval_interval_override) if eval_interval_override is not None else int(spec.eval_interval)
    N_envs = int(cfg.num_envs)
    W = int(cfg.history_len)
    env_steps_per_cycle = N_envs * int(cfg.collect_steps_per_env)
    total_utd_iters = max(1, int(round(float(env_steps_per_cycle) * float(cfg.utd))))
    coupled_iters = min(int(cfg.coupled_iters), total_utd_iters)
    fast_iters = max(0, total_utd_iters - coupled_iters)
    actual_utd = float(total_utd_iters) / float(env_steps_per_cycle)
    assert W == 8
    assert budget_steps % N_envs == 0

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    use_graph = bool(cfg.use_cuda_graph and dev.type == "cuda")
    use_foreach = dev.type == "cuda"

    base_seed = int(seed) * 10_000 + 1
    envs = [make_env(task_id, seed=base_seed + i * 997) for i in range(N_envs)]
    obs_dim = int(envs[0].observation_space.shape[0])
    act_dim = int(envs[0].action_space.shape[0])
    pd_dim = 2 * obs_dim + 2 * act_dim
    x_dim = pd_dim + int(cfg.sysid_dim)
    simp_dim = cfg.simp_dim

    target_entropy_per_dim = float(
        max(
            cfg.entropy_base_per_dim + cfg.entropy_logdim_slope * math.log(float(max(act_dim, 1))),
            cfg.entropy_min_per_dim,
        )
    )
    base_duel_lam = float(min(cfg.max_base_duel_lam, cfg.duel_dim_scale / (float(act_dim) + 1.0)))
    symlog_step_factor = float(math.exp((2.0 * cfg.macro_symlog_max) / float(cfg.macro_bins - 1)) - 1.0)

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    delta_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.delta_clip)

    macro_dist = WeightedExactSymExpCategorical(
        num_bins=cfg.macro_bins,
        symlog_max=cfg.macro_symlog_max,
        atom_scale=cfg.macro_atom_scale,
        smooth_eps=cfg.target_smooth_eps,
    ).to(dev)
    v_duel_dist = WeightedExactSymExpCategorical(
        num_bins=cfg.v_duel_bins,
        symlog_max=cfg.v_duel_symlog_max,
        atom_scale=cfg.v_duel_atom_scale,
        smooth_eps=0.02,
    ).to(dev)
    adv_dist = LinearCategorical(num_bins=cfg.adv_bins, vmax=cfg.adv_vmax, smooth_eps=0.02).to(dev)

    sysid_enc = CausalSysIDEncoder(
        obs_dim=obs_dim, act_dim=act_dim, hidden_dim=cfg.sysid_hidden, out_dim=cfg.sysid_dim
    ).to(dev)
    sysid_targ = copy.deepcopy(sysid_enc).to(dev)
    for p in sysid_targ.parameters():
        p.requires_grad_(False)

    simp_enc = SimBaV2SimplicialEncoder(x_dim=x_dim, cfg=cfg).to(dev)
    simp_targ = copy.deepcopy(simp_enc).to(dev)
    for p in simp_targ.parameters():
        p.requires_grad_(False)

    psr_mod = DistributionalPSRAndSimplicialModule(act_dim=act_dim, cfg=cfg).to(dev)
    base_q = BaseMultiHorizonPotential(x_dim=x_dim, act_dim=act_dim, cfg=cfg).to(dev)
    base_q_targ = copy.deepcopy(base_q).to(dev)
    for p in base_q_targ.parameters():
        p.requires_grad_(False)

    duel_critic = MultiHorizonDuelingCritic(x_dim=x_dim, act_dim=act_dim, cfg=cfg).to(dev)
    duel_targ = copy.deepcopy(duel_critic).to(dev)
    for p in duel_targ.parameters():
        p.requires_grad_(False)

    actor = SimBaV2LocallyLinearActor(x_dim=x_dim, pd_dim=pd_dim, act_dim=act_dim, cfg=cfg).to(dev)
    actor_ema = copy.deepcopy(actor).to(dev)
    for p in actor_ema.parameters():
        p.requires_grad_(False)

    log_alpha = nn.Parameter(torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=dev))

    sysid_params = list(sysid_enc.parameters())
    simp_params = list(simp_enc.parameters())
    psr_params = list(psr_mod.parameters())
    all_rep_params = sysid_params + simp_params + psr_params
    q_params = list(base_q.parameters())
    duel_params = list(duel_critic.parameters())
    actor_params = list(actor.parameters())
    frozen_for_actor = psr_params + q_params + duel_params
    all_learner_params = all_rep_params + q_params + duel_params + actor_params + [log_alpha]
    total_trainable_params = int(sum(p.numel() for p in all_learner_params))

    # Collect post-step SimBaV2 hyperspherical projected weights (weight_decay = 0.0!)
    rep_row_w, rep_col_w = [], []
    for m_i in (sysid_enc, simp_enc, psr_mod):
        rw, cw = collect_projected_weights(m_i)
        rep_row_w.extend(rw)
        rep_col_w.extend(cw)
    rep_t_row_w, rep_t_col_w = [], []
    for m_i in (sysid_targ, simp_targ):
        rw, cw = collect_projected_weights(m_i)
        rep_t_row_w.extend(rw)
        rep_t_col_w.extend(cw)

    q_row_w, q_col_w = collect_projected_weights(base_q)
    qt_row_w, qt_col_w = collect_projected_weights(base_q_targ)
    duel_row_w, duel_col_w = collect_projected_weights(duel_critic)
    duelt_row_w, duelt_col_w = collect_projected_weights(duel_targ)
    act_row_w, act_col_w = collect_projected_weights(actor)
    acte_row_w, acte_col_w = collect_projected_weights(actor_ema)

    rep_opt = torch.optim.AdamW(
        [
            {"params": sysid_params + simp_params, "lr": cfg.lr * cfg.enc_lr_scale, "weight_decay": 0.0},
            {"params": psr_params, "lr": cfg.lr, "weight_decay": 0.0},
        ],
        capturable=use_graph,
        foreach=use_foreach,
    )
    q_opt = torch.optim.AdamW(q_params, lr=cfg.lr, weight_decay=0.0, capturable=use_graph, foreach=use_foreach)
    duel_opt = torch.optim.AdamW(duel_params, lr=cfg.lr, weight_decay=0.0, capturable=use_graph, foreach=use_foreach)
    actor_opt = torch.optim.AdamW(actor_params, lr=cfg.lr, weight_decay=0.0, capturable=use_graph, foreach=use_foreach)
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.alpha_lr, capturable=use_graph, foreach=use_foreach)

    sys_p_t, sys_tp_t = tuple(sysid_enc.parameters()), tuple(sysid_targ.parameters())
    simp_p_t, simp_tp_t = tuple(simp_enc.parameters()), tuple(simp_targ.parameters())
    q_p_t, q_tp_t = tuple(base_q.parameters()), tuple(base_q_targ.parameters())
    duel_p_t, duel_tp_t = tuple(duel_critic.parameters()), tuple(duel_targ.parameters())
    act_p_t, act_ema_p_t = tuple(actor.parameters()), tuple(actor_ema.parameters())

    cap_per_env = (budget_steps // N_envs) + 1024
    store = TrajectoryAndFrontierStore(
        num_envs=N_envs, cap_per_env=cap_per_env, obs_dim=obs_dim, act_dim=act_dim, cfg=cfg, device=dev
    )

    B = int(cfg.batch_size)
    H_wm = int(cfg.wm_horizon)
    L_s = int(cfg.num_simplices)
    V_s = int(cfg.simplex_vocab)
    M = int(cfg.ensemble_size)
    C_cf = int(cfg.num_cf_negatives)
    w_det = float(cfg.det_centerline_weight)
    eta_psr = float(cfg.psr_grad_blend)

    idx05 = max(0, int(0.05 * (B - 1)))
    idx90 = min(B - 1, int(0.90 * (B - 1)))
    idx95 = min(B - 1, int(0.95 * (B - 1)))
    arange_B = torch.arange(B, dtype=torch.long, device=dev)
    zeros_B_long = torch.zeros((B,), dtype=torch.long, device=dev)

    q_abs_ema = torch.tensor(0.0, dtype=torch.float32, device=dev)
    s_a_ema = torch.tensor(0.05, dtype=torch.float32, device=dev)
    s_ret_ema = torch.tensor(1.00, dtype=torch.float32, device=dev)
    s_duel_ema = torch.tensor(0.05, dtype=torch.float32, device=dev)
    r50_std_ema = torch.tensor(1.00, dtype=torch.float32, device=dev)
    unc_ema = torch.tensor(0.005, dtype=torch.float32, device=dev)
    scale_ema_decay = torch.tensor(0.0, dtype=torch.float32, device=dev)
    diag_gpu = torch.zeros((18,), dtype=torch.float32, device=dev)

    def _sample_counterfactual_actions(a_true: torch.Tensor, num_cands: int) -> torch.Tensor:
        B_n = a_true.shape[0]
        unit_dir = F.normalize(torch.randn((B_n, num_cands, act_dim), dtype=torch.float32, device=dev), dim=-1, eps=1e-6)
        mag = cfg.cf_perturb_min + (cfg.cf_perturb_max - cfg.cf_perturb_min) * torch.rand(
            (B_n, num_cands, 1), dtype=torch.float32, device=dev
        )
        delta = unit_dir * (mag * math.sqrt(float(act_dim)))
        a_cf = torch.clamp(a_true.unsqueeze(1) + delta, -1.0, 1.0)
        too_close = (a_cf - a_true.unsqueeze(1)).pow(2).mean(dim=-1, keepdim=True) < 1e-3
        return torch.where(too_close, torch.clamp(a_true.unsqueeze(1) - delta, -1.0, 1.0), a_cf)

    def _eval_3step_psr_or_simplicial(
        zh0_2b: torch.Tensor,
        p0_2b: torch.Tensor,
        a0_2b: torch.Tensor,
        lg_r: torch.Tensor,
        dv0_2b: torch.Tensor,
        dgz_2b: torch.Tensor,
        mem_cap: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if cfg.rep_mode == "dpsr":
            # Anchored 3-step Interventional PSR Test: ZERO latent-to-latent rollout drift!
            a1_2b, a2_2b = psr_mod.predict_seq_actions(zh0_2b, a0_2b)
            out = psr_mod.forward_dpsr_test(zh0_2b, a0_2b, a1_2b, a2_2b)
            rf = psr_mod.rew_fine_dist.decode(out["r_fine_log"])
            rm = psr_mod.rew_macro_dist.decode(out["r_macro_log"])
            rb = (1.0 - lg_r) * rm + lg_r * rf
            c3 = torch.sigmoid(out["cont3_log"])
            vm = macro_dist.decode(out["v_macro_log"])
            vd = v_duel_dist.decode(out["v_duel_log"])
            vm_cons = 0.75 * torch.minimum(vm[0], vm[1]) + 0.25 * 0.5 * (vm[0] + vm[1])
            vd_cons = 0.75 * torch.minimum(vd[0], vd[1]) + 0.25 * 0.5 * (vd[0] + vd[1])

            d1 = cfg.gamma * c3[:, :, 0]
            d2 = d1 * (cfg.gamma * c3[:, :, 1])
            d3 = d2 * (cfg.gamma * c3[:, :, 2])

            rmh = psr_mod.rew_macro_dist.decode(out["rmh_log"])
            cmh = torch.sigmoid(out["cmh_log"])
            # Blend 3-step interventional PSR return + {20, 50}-step direct PSR reward/survival test!
            g3_macro = (rb[:, :, 0] + d1 * rb[:, :, 1] + d2 * rb[:, :, 2]).mean(dim=0) + d3.mean(dim=0) * vm_cons
            g_mh_test = 0.5 * (rmh[:, :, 1] + (cfg.gamma ** 20) * cmh[:, :, 1] * vm).mean(dim=0) + 0.5 * (
                rmh[:, :, 2] + (cfg.gamma ** 50) * cmh[:, :, 2] * vm
            ).mean(dim=0)
            mem_0 = cfg.mem_val_blend * mem_cap * torch.tanh(dv0_2b / (mem_cap + 1e-6))
            j_base = 0.75 * g3_macro + 0.25 * g_mh_test + mem_0

            j_duel = (rf[:, :, 0] + d1 * rf[:, :, 1] + d2 * rf[:, :, 2]).mean(dim=0) + d3.mean(dim=0) * vd_cons
            disagree = out["feat"].var(dim=0, unbiased=False).mean(dim=-1)
            return j_base, j_duel, disagree

        # SCAR-JEPA 3-step self-referential Simplicial rollout
        p_e = p0_2b.unsqueeze(0).expand(M, -1, -1)
        a0_e = a0_2b.unsqueeze(0).expand(M, -1, -1)
        p_1, _, _, rf0_l, rm0_l, c0_l = psr_mod.step_scar_jepa(p_e, a0_e)
        a1_2b, a2_2b = psr_mod.predict_seq_actions(hellinger_embed(p_1.mean(dim=0)), a0_2b)
        p_2, _, _, rf1_l, rm1_l, c1_l = psr_mod.step_scar_jepa(scale_grad(p_1, 0.85), a1_2b.unsqueeze(0).expand(M, -1, -1))
        p_3, _, _, rf2_l, rm2_l, c2_l = psr_mod.step_scar_jepa(scale_grad(p_2, 0.85), a2_2b.unsqueeze(0).expand(M, -1, -1))

        rf0, rf1, rf2 = psr_mod.rew_fine_dist.decode(rf0_l), psr_mod.rew_fine_dist.decode(rf1_l), psr_mod.rew_fine_dist.decode(rf2_l)
        rm0, rm1, rm2 = psr_mod.rew_macro_dist.decode(rm0_l), psr_mod.rew_macro_dist.decode(rm1_l), psr_mod.rew_macro_dist.decode(rm2_l)
        rb0 = (1.0 - lg_r) * rm0 + lg_r * rf0
        rb1 = (1.0 - lg_r) * rm1 + lg_r * rf1
        rb2 = (1.0 - lg_r) * rm2 + lg_r * rf2
        c0, c1, c2 = torch.sigmoid(c0_l), torch.sigmoid(c1_l), torch.sigmoid(c2_l)

        h3 = psr_mod.jepa_trunk(torch.cat([center_simplex_coords(p_3, V_s), a2_2b.unsqueeze(0).expand(M, -1, -1)], dim=-1))
        vm3 = macro_dist.decode(psr_mod.jepa_vmacro_head(h3))
        vd3 = v_duel_dist.decode(psr_mod.jepa_vduel_head(h3))
        zh_3 = hellinger_embed(p_3)
        mem_3 = cfg.mem_val_blend * mem_cap * torch.tanh(
            (dv0_2b.unsqueeze(0) + torch.sum(dgz_2b.unsqueeze(0) * (zh_3 - zh0_2b.unsqueeze(0)), dim=-1)) / (mem_cap + 1e-6)
        )
        d1 = cfg.gamma * c0
        d2 = d1 * (cfg.gamma * c1)
        d3 = d2 * (cfg.gamma * c2)
        j_base = (rb0 + d1 * rb1 + d2 * rb2 + d3 * (vm3 + mem_3)).mean(dim=0)
        j_duel = (rf0 + d1 * rf1 + d2 * rf2 + d3 * vd3).mean(dim=0)
        disagree = zh_3.var(dim=0, unbiased=False).sum(dim=-1)
        return j_base, j_duel, disagree

    def _compute_multihorizon_critic_targets(
        batch: Dict[str, torch.Tensor],
        x_0_ctrl: torch.Tensor,
        x_1_ctrl: torch.Tensor,
        zh_1_targ: Optional[torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        bobs_m = torch.cat([batch["bobs_5"], batch["bobs_20"], batch["bobs_50"]], dim=0)
        bact_m = torch.cat([batch["bact_5"], batch["bact_20"], batch["bact_50"]], dim=0)
        x_5_20_50 = store.build_x_from_windows(bobs_m, bact_m, sysid_targ)
        x_boot_all = torch.cat([x_1_ctrl, x_5_20_50], dim=0)

        r50_std_b = batch["r_50"].std()
        r50_std_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * r50_std_b)
        g_flat = torch.clamp(1.0 - r50_std_ema / cfg.flat_r50_std_thresh, 0.0, 1.0)
        if zh_1_targ is not None:
            r_int = (g_flat * cfg.flat_novelty_scale) * compute_hellinger_novelty(zh_1_targ, store.qbank_z)
        else:
            r_int = torch.zeros_like(batch["r_1"])

        a_boot_all, _, lp_boot_all, _ = actor_ema.sample_with_centerline(x_boot_all)
        q_boot_all = base_q_targ.target_value(x_boot_all, a_boot_all, macro_dist)
        q_1, q_5, q_20, q_50 = torch.chunk(q_boot_all, 4, dim=0)
        lp_1, lp_5, lp_20, lp_50 = torch.chunk(lp_boot_all, 4, dim=0)

        # Strictly non-negative flat-floor empowerment (`>= 0`, zero negative-Q drift!)
        emp_coef = g_flat * log_alpha.exp()
        emp_1 = emp_coef * F.relu(-lp_1 + 0.5)
        emp_5 = emp_coef * F.relu(-lp_5 + 0.5)
        emp_20 = emp_coef * F.relu(-lp_20 + 0.5)
        emp_50 = emp_coef * F.relu(-lp_50 + 0.5)

        y_1 = (batch["r_1"] + r_int) + batch["disc_1"] * (q_1 + emp_1)
        y_5 = (batch["r_5"] + 2.5 * r_int) + batch["disc_5"] * (q_5 + emp_5)
        y_20 = (batch["r_20"] + 5.0 * r_int) + batch["disc_20"] * (q_20 + emp_20)
        y_50 = (batch["r_50"] + 8.0 * r_int) + batch["disc_50"] * (q_50 + emp_50)

        vd_boot_all = duel_targ.target_state_value(x_boot_all, v_duel_dist)
        vd_1, vd_5, vd_20, vd_50 = torch.chunk(vd_boot_all, 4, dim=0)
        yd_1 = (batch["r_1"] + r_int) + batch["disc_1"] * (vd_1 + emp_1)
        yd_5 = (batch["r_5"] + 2.5 * r_int) + batch["disc_5"] * (vd_5 + emp_5)
        yd_20 = (batch["r_20"] + 5.0 * r_int) + batch["disc_20"] * (vd_20 + emp_20)
        yd_50 = (batch["r_50"] + 8.0 * r_int) + batch["disc_50"] * (vd_50 + emp_50)

        age_term = batch["age_env_steps"] / cfg.recency_tau_steps
        c_5 = torch.exp(-cfg.retrace_kappa * batch["dev_5"] - age_term)
        c_20 = torch.exp(-cfg.retrace_kappa * (0.5 * batch["dev_20"]) - age_term)
        c_50 = torch.exp(-cfg.retrace_kappa * (0.35 * batch["dev_50"]) - age_term)

        def _mix_weights(ref_1: torch.Tensor, v5: torch.Tensor, v20: torch.Tensor, v50: torch.Tensor):
            g5 = torch.where(v5 >= ref_1, torch.clamp(c_5, min=cfg.optimistic_gate_floor), torch.maximum(c_5, cfg.alive_anchor_floor * batch["alive_5"]))
            g20 = torch.where(v20 >= ref_1, torch.clamp(c_20, min=cfg.optimistic_gate_floor), torch.maximum(c_20, cfg.alive_anchor_floor * batch["alive_20"]))
            g50 = torch.where(v50 >= ref_1, torch.clamp(c_50, min=cfg.optimistic_gate_floor), torch.maximum(c_50, cfg.alive_anchor_floor * batch["alive_50"]))
            t1 = torch.full_like(age_term, cfg.w_1)
            t5 = cfg.w_5 * g5
            t20 = cfg.w_20 * g20
            t50 = cfg.w_50 * g50
            ts = t1 + t5 + t20 + t50 + 1e-8
            return t1 / ts, t5 / ts, t20 / ts, t50 / ts

        nw1, nw5, nw20, nw50 = _mix_weights(y_1, y_5, y_20, y_50)
        p_q_tgt = (
            nw1.unsqueeze(-1) * macro_dist.encode(y_1)
            + nw5.unsqueeze(-1) * macro_dist.encode(y_5)
            + nw20.unsqueeze(-1) * macro_dist.encode(y_20)
            + nw50.unsqueeze(-1) * macro_dist.encode(y_50)
        )

        nd1, nd5, nd20, nd50 = _mix_weights(yd_1, yd_5, yd_20, yd_50)
        p_vd_tgt = (
            nd1.unsqueeze(-1) * v_duel_dist.encode(yd_1)
            + nd5.unsqueeze(-1) * v_duel_dist.encode(yd_5)
            + nd20.unsqueeze(-1) * v_duel_dist.encode(yd_20)
            + nd50.unsqueeze(-1) * v_duel_dist.encode(yd_50)
        )
        yd_mix = nd1 * yd_1 + nd5 * yd_5 + nd20 * yd_20 + nd50 * yd_50
        return p_q_tgt, p_vd_tgt, yd_mix, (yd_1, yd_5, yd_20, yd_50), (nd1, nd5, nd20, nd50), age_term, g_flat

    def _update_critics_step(
        x_0_ctrl: torch.Tensor,
        a_0: torch.Tensor,
        dev_0: torch.Tensor,
        p_q_tgt: torch.Tensor,
        p_vd_tgt: torch.Tensor,
        yd_mix: torch.Tensor,
        yd_tuple: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        nd_tuple: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        age_term: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q1_log, q2_log = base_q.forward_logits(x_0_ctrl, a_0)
        q_loss = macro_dist.ce_from_probs(q1_log, p_q_tgt) + macro_dist.ce_from_probs(q2_log, p_q_tgt)
        q_opt.zero_grad(set_to_none=False)
        q_loss.backward()
        with torch.no_grad():
            q_pred_m = 0.5 * (macro_dist.decode(q1_log.detach()) + macro_dist.decode(q2_log.detach()))
            q_abs_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * q_pred_m.abs().mean())
        nn.utils.clip_grad_norm_(q_params, cfg.max_grad_norm, foreach=use_foreach)
        q_opt.step()
        with torch.no_grad():
            project_simbav2_weights(q_row_w, q_col_w)
            torch._foreach_lerp_(q_tp_t, q_p_t, cfg.tau)
            project_simbav2_weights(qt_row_w, qt_col_w)

        vdl1_log, vdl2_log, al1_log, al2_log = duel_critic.forward_logits(x_0_ctrl, a_0)
        with torch.no_grad():
            v_duel_det = 0.5 * (v_duel_dist.decode(vdl1_log.detach()) + v_duel_dist.decode(vdl2_log.detach()))
            res_loc = yd_mix - v_duel_det
            s_res, _ = torch.sort(res_loc.abs())
            sa_batch = torch.clamp(torch.maximum(s_res[idx90], 0.5 * res_loc.std()), min=cfg.min_adv_scale)
            s_a_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * sa_batch)
            s_a_cur = torch.clamp(s_a_ema, min=cfg.min_adv_scale)

            yd_1, yd_5, yd_20, yd_50 = yd_tuple
            nd1, nd5, nd20, nd50 = nd_tuple
            p_adv_tgt = (
                nd1.unsqueeze(-1) * adv_dist.encode((yd_1 - v_duel_det) / s_a_cur)
                + nd5.unsqueeze(-1) * adv_dist.encode((yd_5 - v_duel_det) / s_a_cur)
                + nd20.unsqueeze(-1) * adv_dist.encode((yd_20 - v_duel_det) / s_a_cur)
                + nd50.unsqueeze(-1) * adv_dist.encode((yd_50 - v_duel_det) / s_a_cur)
            )
            a_pi_s0, a_pi_d0, _, _ = actor_ema.sample_with_centerline(x_0_ctrl)
            adv_pi_pair = duel_critic.conservative_adv(
                torch.cat([x_0_ctrl, x_0_ctrl], dim=0), torch.cat([a_pi_d0, a_pi_s0], dim=0), adv_dist
            )
            adv_d0, adv_s0 = torch.chunk(adv_pi_pair, 2, dim=0)
            a_cons_pi0 = adv_d0 + 0.5 * F.relu(adv_s0 - adv_d0)
            p_vd_pi_tgt = v_duel_dist.encode(v_duel_det + s_a_cur * torch.clamp(a_cons_pi0, -3.0, 3.0))

            c_ret_0 = torch.exp(-2.0 * dev_0 - age_term)
            w_vd = torch.where(yd_mix >= v_duel_det, torch.ones_like(c_ret_0), torch.clamp(c_ret_0, min=0.15))

        vd_loss = 0.55 * (
            v_duel_dist.ce_from_probs(vdl1_log, p_vd_pi_tgt) + v_duel_dist.ce_from_probs(vdl2_log, p_vd_pi_tgt)
        ) + 0.45 * (
            v_duel_dist.ce_weighted(vdl1_log, p_vd_tgt, w_vd) + v_duel_dist.ce_weighted(vdl2_log, p_vd_tgt, w_vd)
        )
        duel_loss = vd_loss + adv_dist.ce_from_probs(al1_log, p_adv_tgt) + adv_dist.ce_from_probs(al2_log, p_adv_tgt)
        duel_opt.zero_grad(set_to_none=False)
        duel_loss.backward()
        nn.utils.clip_grad_norm_(duel_params, cfg.max_grad_norm, foreach=use_foreach)
        duel_opt.step()
        with torch.no_grad():
            project_simbav2_weights(duel_row_w, duel_col_w)
            torch._foreach_lerp_(duel_tp_t, duel_p_t, cfg.tau)
            project_simbav2_weights(duelt_row_w, duelt_col_w)
        return q_pred_m, p_vd_pi_tgt, p_vd_tgt

    def run_learner_cycle() -> None:
        # ======================================================================
        # PHASE A: Coupled Representation/PSR + Multi-Horizon Critics + Steering Actor
        # ======================================================================
        for iter_i in range(coupled_iters):
            batch = store.sample_batch(B)
            seq_obs = batch["seq_obs"]
            seq_act = batch["seq_act"]
            valid_wm = batch["valid_wm"]
            fut_rew = batch["fut_rew"]
            fut_term = batch["fut_term"]

            norm_seq_o = store.norm_obs(seq_obs)
            norm_seq_d = store.norm_delta(seq_obs[:, 1:] - seq_obs[:, :-1])

            z_sys_seq = sysid_enc.forward_sequence(norm_seq_d, seq_act)
            z_sys_0 = z_sys_seq[:, 0]
            o_0 = norm_seq_o[:, W - 1]
            d_0 = norm_seq_d[:, W - 2]
            ap1_0 = seq_act[:, W - 2]
            ap2_0 = seq_act[:, W - 3]
            a_0 = seq_act[:, W - 1]

            x_0_ctrl = torch.cat([o_0, d_0, ap1_0, ap2_0, z_sys_0.detach()], dim=-1)

            with torch.no_grad():
                z_sys_targ_seq = sysid_targ.forward_sequence(norm_seq_d, seq_act)
                o_seq_4 = norm_seq_o[:, W - 1 : W + H_wm]
                d_seq_4 = norm_seq_d[:, W - 2 : W - 1 + H_wm]
                ap1_seq_4 = seq_act[:, W - 2 : W - 1 + H_wm]
                ap2_seq_4 = seq_act[:, W - 3 : W - 2 + H_wm]
                x_seq_targ = torch.cat([o_seq_4, d_seq_4, ap1_seq_4, ap2_seq_4, z_sys_targ_seq[:, : 1 + H_wm]], dim=-1)
                p_seq_targ, logits_seq_targ = simp_targ(x_seq_targ, sharp_temp=1.0)
                zh_seq_targ = hellinger_embed(p_seq_targ)
                zh_0_targ = zh_seq_targ[:, 0]
                zh_1_targ = zh_seq_targ[:, 1]
                x_1_ctrl = x_seq_targ[:, 1]

                p_q_tgt, p_vd_tgt, yd_mix, yd_tup, nd_tup, age_term, g_flat_cur = _compute_multihorizon_critic_targets(
                    batch, x_0_ctrl, x_1_ctrl, zh_1_targ
                )
                pi_det_12 = actor_ema.act_deterministic(x_seq_targ[:, 1:3].reshape(2 * B, x_dim)).reshape(B, 2, act_dim)

            q_pred_m, p_vd_pi_tgt, _ = _update_critics_step(
                x_0_ctrl, a_0, batch["dev_0"], p_q_tgt, p_vd_tgt, yd_mix, yd_tup, nd_tup, age_term
            )
            if iter_i == coupled_iters - 1 and fast_iters == 0:
                with torch.no_grad():
                    q_gnorm = _grad_norm_tensor(q_params)

            # Representation & PSR / Simplicial-JEPA Update (balanced by `cfg.rep_loss_scale`!)
            x_seq_phys = torch.cat([o_seq_4, d_seq_4, ap1_seq_4, ap2_seq_4, z_sys_seq[:, : 1 + H_wm]], dim=-1)
            p_seq_online, _ = simp_enc(x_seq_phys, sharp_temp=1.0)
            zh_seq_online = hellinger_embed(p_seq_online)
            p_0_online = p_seq_online[:, 0]
            zh_0_online = zh_seq_online[:, 0]

            nt_0 = valid_wm[:, 0] * (1.0 - fut_term[:, 0])
            nt_0_sum = nt_0.sum() + 1e-6
            a_cf_cands = _sample_counterfactual_actions(a_0, C_cf)
            all_9_real = torch.cat([a_0.unsqueeze(1), a_cf_cands], dim=1)
            act_scores = psr_mod.inv_disc.score_candidates(zh_0_online, zh_seq_online[:, 1], all_9_real) / cfg.act_nce_temp
            act_nce_loss = (F.cross_entropy(act_scores, zeros_B_long, reduction="none") * nt_0).sum() / nt_0_sum

            inv_ce_loss = torch.zeros((), dtype=torch.float32, device=dev)
            alive_inv = torch.ones((B,), dtype=torch.float32, device=dev)
            for k_s in range(1, H_wm + 1):
                alive_inv = alive_inv * valid_wm[:, k_s - 1] * (1.0 - fut_term[:, k_s - 1])
                inv_log_k = psr_mod.inv_disc.predict_inverse_logits(zh_0_online, zh_seq_online[:, k_s], k_s)
                inv_ce_loss = inv_ce_loss + (0.85 ** (k_s - 1)) * psr_mod.act_dist.loss_masked(inv_log_k, a_0, alive_inv)

            seq_pi_log = psr_mod.predict_seq_actions_logits(zh_0_online.detach(), a_0)
            seq_pi_loss = 0.5 * (
                psr_mod.act_dist.loss_masked(seq_pi_log[:, 0], pi_det_12[:, 0], valid_wm[:, 0])
                + psr_mod.act_dist.loss_masked(seq_pi_log[:, 1], pi_det_12[:, 1], valid_wm[:, 1])
            )
            loc_gate_cur = torch.clamp((s_a_ema - 0.15) / 0.35, 0.0, 1.0)
            p_vd_lat_tgt = 0.55 * p_vd_pi_tgt + 0.45 * p_vd_tgt

            if cfg.rep_mode == "dpsr":
                a_1_real = seq_act[:, W]
                a_2_real = seq_act[:, W + 1]
                psr_out = psr_mod.forward_dpsr_test(zh_0_online, a_0, a_1_real, a_2_real)

                rew_ce = torch.zeros((), dtype=torch.float32, device=dev)
                cont_ce = torch.zeros((), dtype=torch.float32, device=dev)
                alive_m = torch.ones((B,), dtype=torch.float32, device=dev)
                for k in range(3):
                    mk = valid_wm[:, k] * alive_m
                    mks = mk.sum() + 1e-6
                    rf_t = psr_mod.rew_fine_dist.encode(fut_rew[:, k]).unsqueeze(0)
                    rm_t = psr_mod.rew_macro_dist.encode(fut_rew[:, k]).unsqueeze(0)
                    ce_rf = -torch.sum(rf_t * F.log_softmax(psr_out["r_fine_log"][:, :, k], dim=-1), dim=-1)
                    ce_rm = -torch.sum(rm_t * F.log_softmax(psr_out["r_macro_log"][:, :, k], dim=-1), dim=-1)
                    rew_ce = rew_ce + (0.9 ** k) * ((ce_rf + ce_rm) * mk.unsqueeze(0)).sum() / (M * mks)

                    ct = (1.0 - fut_term[:, k]).unsqueeze(0).expand(M, -1)
                    bc = F.binary_cross_entropy_with_logits(psr_out["cont3_log"][:, :, k], ct, reduction="none")
                    cont_ce = cont_ce + (0.9 ** k) * (bc * mk.unsqueeze(0)).sum() / (M * mks)
                    alive_m = alive_m * (1.0 - fut_term[:, k])

                # Multi-horizon {5, 20, 50}-step stationary ground-truth outcome-spectrum CE!
                rmh_tgts = [batch["r_5"], batch["r_20"], batch["r_50"]]
                cmh_tgts = [batch["alive_5"], batch["alive_20"], batch["alive_50"]]
                mh_ce = torch.zeros((), dtype=torch.float32, device=dev)
                for idx_h in range(3):
                    rt_h = psr_mod.rew_macro_dist.encode(rmh_tgts[idx_h]).unsqueeze(0)
                    ce_h = -torch.sum(rt_h * F.log_softmax(psr_out["rmh_log"][:, :, idx_h], dim=-1), dim=-1).mean()
                    bce_h = F.binary_cross_entropy_with_logits(
                        psr_out["cmh_log"][:, :, idx_h], cmh_tgts[idx_h].unsqueeze(0).expand(M, -1)
                    )
                    mh_ce = mh_ce + ce_h + 0.5 * bce_h

                v_psr_loss = (
                    macro_dist.ce_from_probs(psr_out["v_macro_log"][0], p_q_tgt)
                    + macro_dist.ce_from_probs(psr_out["v_macro_log"][1], p_q_tgt)
                    + 0.5 * v_duel_dist.ce_from_probs(psr_out["v_duel_log"][0], p_vd_lat_tgt)
                    + 0.5 * v_duel_dist.ce_from_probs(psr_out["v_duel_log"][1], p_vd_lat_tgt)
                )
                # Gentle batch simplex diversity floor (prevents dead softmax vertices without fighting control)
                p_lv = p_0_online.reshape(B, L_s, V_s)
                marg_p = p_lv.mean(dim=0)
                marg_kl = torch.sum(marg_p * torch.log(torch.clamp(marg_p * float(V_s), min=1e-8)), dim=-1).mean()
                indiv_ent = -torch.sum(p_lv * torch.log(torch.clamp(p_lv, min=1e-8)), dim=-1).mean()

                raw_rep_loss = (
                    1.0 * inv_ce_loss
                    + 0.75 * act_nce_loss
                    + 1.0 * rew_ce
                    + 0.5 * cont_ce
                    + 0.75 * mh_ce
                    + 0.5 * v_psr_loss
                    + 0.4 * seq_pi_loss
                    + 0.15 * marg_kl
                )
                rep_metric_main = rew_ce.detach()
                rep_acc_1 = ((act_scores.argmax(dim=-1) == 0).float() * nt_0).sum() / nt_0_sum
                rep_acc_2 = rep_acc_1
            else:
                with torch.no_grad():
                    marg_targ = torch.clamp(p_seq_targ.reshape(-1, L_s, V_s).mean(dim=0), min=1e-4)
                    c_logits = logits_seq_targ[:, 1 : 1 + H_wm] - 0.5 * torch.log(marg_targ * float(V_s)).view(1, 1, L_s, V_s)
                    p_fut_sharp = F.softmax(c_logits / cfg.target_sharp_temp, dim=-1)

                p_curr = p_0_online.unsqueeze(0).expand(M, -1, -1)
                alive_m = torch.ones((B,), dtype=torch.float32, device=dev)
                jepa_ce = torch.zeros((), dtype=torch.float32, device=dev)
                pass_ce = torch.zeros((), dtype=torch.float32, device=dev)
                rew_ce = torch.zeros((), dtype=torch.float32, device=dev)
                cont_ce = torch.zeros((), dtype=torch.float32, device=dev)
                hat_p1_m = p_0_online

                for k in range(H_wm):
                    mk = valid_wm[:, k] * alive_m
                    mks = mk.sum() + 1e-6
                    ak_e = seq_act[:, (W - 1) + k].unsqueeze(0).expand(M, -1, -1)
                    hat_p, pass_l, steer_l, rf_l, rm_l, c_l = psr_mod.step_scar_jepa(p_curr, ak_e)
                    rf_t = psr_mod.rew_fine_dist.encode(fut_rew[:, k]).unsqueeze(0)
                    rm_t = psr_mod.rew_macro_dist.encode(fut_rew[:, k]).unsqueeze(0)
                    ce_r = -torch.sum(rf_t * F.log_softmax(rf_l, dim=-1), dim=-1) - torch.sum(
                        rm_t * F.log_softmax(rm_l, dim=-1), dim=-1
                    )
                    rew_ce = rew_ce + (0.9 ** k) * (ce_r * mk.unsqueeze(0)).sum() / (M * mks)
                    bc = F.binary_cross_entropy_with_logits(c_l, (1.0 - fut_term[:, k]).unsqueeze(0).expand(M, -1), reduction="none")
                    cont_ce = cont_ce + (0.9 ** k) * (bc * mk.unsqueeze(0)).sum() / (M * mks)

                    ntk = mk * (1.0 - fut_term[:, k])
                    nts = ntk.sum() + 1e-6
                    tp = p_fut_sharp[:, k].unsqueeze(0)
                    pass_ce = pass_ce + (0.9 ** k) * (-torch.sum(tp * F.log_softmax(pass_l, dim=-1), dim=-1).mean(-1) * ntk.unsqueeze(0)).sum() / (M * nts)
                    jepa_ce = jepa_ce + (0.9 ** k) * (-torch.sum(tp * F.log_softmax(steer_l, dim=-1), dim=-1).mean(-1) * ntk.unsqueeze(0)).sum() / (M * nts)
                    if k == 0:
                        hat_p1_m = hat_p.mean(dim=0)
                    p_curr = hat_p
                    alive_m = alive_m * (1.0 - fut_term[:, k])

                zh_p1 = hellinger_embed(hat_p1_m)
                zh_pos1 = hellinger_embed(p_fut_sharp[:, 0].reshape(B, simp_dim))
                nce_log = (zh_p1 @ zh_pos1.T) / cfg.nce_temp
                trans_nce = (F.cross_entropy(nce_log, arange_B, reduction="none") * nt_0).sum() / nt_0_sum

                h0_v = psr_mod.jepa_trunk(
                    torch.cat([center_simplex_coords(p_0_online.detach().unsqueeze(0).expand(M, -1, -1), V_s), a_0.unsqueeze(0).expand(M, -1, -1)], dim=-1)
                )
                v_jepa_l = (
                    macro_dist.ce_from_probs(psr_mod.jepa_vmacro_head(h0_v)[0], p_q_tgt)
                    + macro_dist.ce_from_probs(psr_mod.jepa_vmacro_head(h0_v)[1], p_q_tgt)
                    + 0.5 * v_duel_dist.ce_from_probs(psr_mod.jepa_vduel_head(h0_v)[0], p_vd_lat_tgt)
                    + 0.5 * v_duel_dist.ce_from_probs(psr_mod.jepa_vduel_head(h0_v)[1], p_vd_lat_tgt)
                )
                abar_l = psr_mod.act_dist.loss_masked(
                    psr_mod.abar_head(psr_mod.abar_trunk(center_simplex_coords(p_0_online.detach(), V_s))).reshape(B, act_dim, -1),
                    a_0,
                    valid_wm[:, 0],
                )
                p_lv = p_0_online.reshape(B, L_s, V_s)
                marg_p = p_lv.mean(dim=0)
                marg_kl = torch.sum(marg_p * torch.log(torch.clamp(marg_p * float(V_s), min=1e-8)), dim=-1).mean()
                indiv_ent = -torch.sum(p_lv * torch.log(torch.clamp(p_lv, min=1e-8)), dim=-1).mean()

                raw_rep_loss = (
                    1.25 * jepa_ce
                    + 0.75 * pass_ce
                    + 0.60 * trans_nce
                    + 0.75 * inv_ce_loss
                    + 0.75 * act_nce_loss
                    + 0.50 * marg_kl
                    + 0.12 * indiv_ent
                    + 1.0 * rew_ce
                    + 0.5 * cont_ce
                    + 0.5 * v_jepa_l
                    + 0.4 * seq_pi_loss
                    + 0.25 * abar_l
                )
                rep_metric_main = jepa_ce.detach()
                rep_acc_1 = ((nce_log.argmax(dim=-1) == arange_B).float() * nt_0).sum() / nt_0_sum
                rep_acc_2 = ((act_scores.argmax(dim=-1) == 0).float() * nt_0).sum() / nt_0_sum

            total_rep_loss = cfg.rep_loss_scale * raw_rep_loss
            rep_opt.zero_grad(set_to_none=False)
            total_rep_loss.backward()
            if iter_i == coupled_iters - 1:
                with torch.no_grad():
                    w_gnorm = _grad_norm_tensor(all_rep_params)
            nn.utils.clip_grad_norm_(all_rep_params, cfg.max_grad_norm, foreach=use_foreach)
            rep_opt.step()
            with torch.no_grad():
                project_simbav2_weights(rep_row_w, rep_col_w)
                torch._foreach_lerp_(sys_tp_t, sys_p_t, cfg.tau)
                torch._foreach_lerp_(simp_tp_t, simp_p_t, cfg.tau)
                project_simbav2_weights(rep_t_row_w, rep_t_col_w)
                scale_ema_decay.fill_(0.99)

            # Coupled Actor Update (Direct Multi-Horizon + 35% 3-Step PSR/Simplicial + Frontier Memory)
            for p in frozen_for_actor:
                p.requires_grad_(False)

            with torch.no_grad():
                mem_fit = fit_hellinger_frontier_memory(
                    zh_0_targ, store.qbank_z, store.qbank_a, store.qbank_g, store.qbank_dg,
                    store.qbank_resid_std, cfg, store.qbank_e, store.qbank_t, batch["env_idx"], batch["t_idx"],
                )
                top4_mem_cos = mem_fit["top4_cos"].mean()
                s_a_now = torch.clamp(s_a_ema, min=cfg.min_adv_scale)
                mem_cap = 1.25 * torch.clamp(s_a_now, min=0.25)
                dga_raw = mem_fit["dg_a"]
                dga_norm = torch.linalg.vector_norm(dga_raw, dim=-1, keepdim=True) + 1e-8
                max_dga = 0.35 * s_a_now
                dga_0 = dga_raw * torch.clamp(max_dga / dga_norm, max=1.0)
                dv0_2b = torch.cat([mem_fit["dv_0"], mem_fit["dv_0"]], dim=0)
                dgz_2b = torch.cat([mem_fit["dg_z"], mem_fit["dg_z"]], dim=0)
                zh0_2b = torch.cat([zh_0_targ, zh_0_targ], dim=0)
                p0_2b = torch.cat([p_seq_targ[:, 0], p_seq_targ[:, 0]], dim=0)

            pi_stoch, pi_det, mean_lp, lstd = actor.sample_with_centerline(x_0_ctrl)
            a_ref_0 = pi_det.detach()
            x_2b = torch.cat([x_0_ctrl, x_0_ctrl], dim=0)
            a_2b = torch.cat([pi_stoch, pi_det], dim=0)
            aref_2b = torch.cat([a_ref_0, a_ref_0], dim=0)

            j_dir_2b = base_q.actor_value(x_2b, a_2b, macro_dist)
            adv_dir_2b = s_a_now * duel_critic.centered_advantage_unit(x_2b, a_2b, aref_2b, adv_dist)
            j_psr_base_2b, j_psr_duel_2b, disagree_2b = _eval_3step_psr_or_simplicial(
                zh0_2b, p0_2b, a_2b, loc_gate_cur, dv0_2b, dgz_2b, mem_cap
            )

            j_blend_2b = (1.0 - eta_psr) * j_dir_2b + eta_psr * j_psr_base_2b
            jb_s, jb_d = torch.chunk(j_blend_2b, 2, dim=0)
            mem_act_bonus = cfg.mem_act_blend * (
                (1.0 - w_det) * torch.sum(dga_0 * (pi_stoch - a_ref_0), dim=-1)
                + w_det * torch.sum(dga_0 * (pi_det - a_ref_0), dim=-1)
            )
            j_combined = (1.0 - w_det) * jb_s + w_det * jb_d + torch.clamp(mem_act_bonus, -mem_cap, mem_cap)

            jpd_s, jpd_d = torch.chunk(j_psr_duel_2b, 2, dim=0)
            jpd_ref = jpd_d.detach()
            adv_psr_2b = torch.cat([jpd_s - jpd_ref, jpd_d - jpd_ref], dim=0)
            adv_blend_2b = (1.0 - eta_psr) * adv_dir_2b + eta_psr * adv_psr_2b
            ad_s, ad_d = torch.chunk(adv_blend_2b, 2, dim=0)
            adv_duel_comb = (1.0 - w_det) * ad_s + w_det * ad_d

            dis_s, dis_d = torch.chunk(disagree_2b, 2, dim=0)
            disagree = (1.0 - w_det) * dis_s + w_det * dis_d

            with torch.no_grad():
                jd = j_combined.detach()
                s_jd, _ = torch.sort(jd)
                span_b = torch.clamp(torch.maximum(s_jd[idx95] - s_jd[idx05], 2.0 * jd.std()), min=0.05)
                s_ret_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * span_b)
                s_eff = torch.clamp(s_ret_ema, min=0.05)

                ad_abs = ad_s.detach().abs()
                s_ad, _ = torch.sort(ad_abs)
                s_duel_b = torch.clamp(torch.maximum(s_a_now, 2.0 * s_ad[idx90]), min=cfg.min_adv_scale)
                s_duel_ema.mul_(scale_ema_decay).add_((1.0 - scale_ema_decay) * s_duel_b)
                s_duel = torch.clamp(s_duel_ema, min=cfg.min_adv_scale)

                # Exact 101-bin ExactSymExp Nyquist Quantization Handoff!
                loc_gate = torch.clamp((s_a_ema - 0.15) / 0.35, 0.0, 1.0)
                delta_bin_q = symlog_step_factor * (q_abs_ema + 1.0)
                nyquist_q = delta_bin_q / (s_a_ema + 1e-6)
                quant_gate = torch.clamp((nyquist_q - cfg.quant_q_start) / cfg.quant_q_span, 0.0, 1.0)
                w_duel = loc_gate * (base_duel_lam + quant_gate * (0.90 - base_duel_lam))
                w_base = 1.0 - w_duel

                unc_ema.mul_(scale_ema_decay).add_(
                    (1.0 - scale_ema_decay) * torch.clamp(disagree.detach().mean(), min=1e-6)
                )

            alpha_val = log_alpha.exp().detach()
            actor_obj = (
                w_base * (j_combined / s_eff)
                + w_duel * (adv_duel_comb / s_duel)
                - cfg.beta_unc * disagree
                - alpha_val * mean_lp
            )
            actor_loss = -actor_obj.mean()

            actor_opt.zero_grad(set_to_none=False)
            actor_loss.backward()
            if iter_i == coupled_iters - 1 and fast_iters == 0:
                with torch.no_grad():
                    a_gnorm = _grad_norm_tensor(actor_params)
            nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=use_foreach)
            actor_opt.step()
            with torch.no_grad():
                project_simbav2_weights(act_row_w, act_col_w)
                torch._foreach_lerp_(act_ema_p_t, act_p_t, cfg.actor_ema_tau)
                project_simbav2_weights(acte_row_w, acte_col_w)

            for p in frozen_for_actor:
                p.requires_grad_(True)

            alpha_loss = -(log_alpha * (mean_lp.detach().mean() + target_entropy_per_dim))
            alpha_opt.zero_grad(set_to_none=False)
            alpha_loss.backward()
            alpha_opt.step()
            with torch.no_grad():
                log_alpha.clamp_(math.log(cfg.min_alpha), math.log(cfg.max_alpha))

        # ======================================================================
        # PHASE B: High-UTD Fast SimBaV2 Multi-Horizon Critics + Direct Actor Updates
        # ======================================================================
        for f_i in range(fast_iters):
            fbatch = store.sample_batch(B)
            with torch.no_grad():
                f_so = store.norm_obs(fbatch["seq_obs"][:, : W + 1])
                f_sd = store.norm_delta(fbatch["seq_obs"][:, 1 : W + 1] - fbatch["seq_obs"][:, :W])
                f_sa = fbatch["seq_act"][:, :W]
                f_zsys = sysid_targ.forward_sequence(f_sd, f_sa)
                fx_0 = torch.cat([f_so[:, W - 1], f_sd[:, W - 2], f_sa[:, W - 2], f_sa[:, W - 3], f_zsys[:, 0]], dim=-1)
                fx_1 = torch.cat([f_so[:, W], f_sd[:, W - 1], f_sa[:, W - 1], f_sa[:, W - 2], f_zsys[:, 1]], dim=-1)
                fa_0 = f_sa[:, W - 1]
                fp_q, fp_vd, fyd_mix, fyd_tup, fnd_tup, f_age, g_flat_cur = _compute_multihorizon_critic_targets(
                    fbatch, fx_0, fx_1, None
                )

            q_pred_m, _, _ = _update_critics_step(
                fx_0, fa_0, fbatch["dev_0"], fp_q, fp_vd, fyd_mix, fyd_tup, fnd_tup, f_age
            )
            if f_i == fast_iters - 1:
                with torch.no_grad():
                    q_gnorm = _grad_norm_tensor(q_params)

            for p in q_params + duel_params:
                p.requires_grad_(False)

            pi_s_f, pi_d_f, mlp_f, lstd = actor.sample_with_centerline(fx_0)
            aref_f = pi_d_f.detach()
            fx_2b = torch.cat([fx_0, fx_0], dim=0)
            fa_2b = torch.cat([pi_s_f, pi_d_f], dim=0)
            faref_2b = torch.cat([aref_f, aref_f], dim=0)

            s_a_f = torch.clamp(s_a_ema, min=cfg.min_adv_scale)
            qd_2b = base_q.actor_value(fx_2b, fa_2b, macro_dist)
            ad_2b = s_a_f * duel_critic.centered_advantage_unit(fx_2b, fa_2b, faref_2b, adv_dist)
            qd_s, qd_d = torch.chunk(qd_2b, 2, dim=0)
            ad_sf, ad_df = torch.chunk(ad_2b, 2, dim=0)
            q_comb_f = (1.0 - w_det) * qd_s + w_det * qd_d
            a_comb_f = (1.0 - w_det) * ad_sf + w_det * ad_df

            s_eff_f = torch.clamp(s_ret_ema, min=0.05)
            s_duel_f = torch.clamp(s_duel_ema, min=cfg.min_adv_scale)
            alpha_f = log_alpha.exp().detach()
            act_loss_f = -(w_base * (q_comb_f / s_eff_f) + w_duel * (a_comb_f / s_duel_f) - alpha_f * mlp_f).mean()

            actor_opt.zero_grad(set_to_none=False)
            act_loss_f.backward()
            if f_i == fast_iters - 1:
                with torch.no_grad():
                    a_gnorm = _grad_norm_tensor(actor_params)
            nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=use_foreach)
            actor_opt.step()
            with torch.no_grad():
                project_simbav2_weights(act_row_w, act_col_w)
                torch._foreach_lerp_(act_ema_p_t, act_p_t, cfg.actor_ema_tau)
                project_simbav2_weights(acte_row_w, acte_col_w)

            for p in q_params + duel_params:
                p.requires_grad_(True)

            alpha_loss_f = -(log_alpha * (mlp_f.detach().mean() + target_entropy_per_dim))
            alpha_opt.zero_grad(set_to_none=False)
            alpha_loss_f.backward()
            alpha_opt.step()
            with torch.no_grad():
                log_alpha.clamp_(math.log(cfg.min_alpha), math.log(cfg.max_alpha))

        with torch.no_grad():
            diag_gpu[0] = rep_metric_main
            diag_gpu[1] = rep_acc_1.detach()
            diag_gpu[2] = rep_acc_2.detach()
            diag_gpu[3] = marg_kl.detach()
            diag_gpu[4] = indiv_ent.detach()
            diag_gpu[5] = w_duel.detach()
            diag_gpu[6] = w_gnorm.detach()
            diag_gpu[7] = q_gnorm.detach()
            diag_gpu[8] = a_gnorm.detach()
            diag_gpu[9] = q_pred_m.mean().detach()
            diag_gpu[10] = s_a_ema.detach()
            diag_gpu[11] = s_ret_ema.detach()
            diag_gpu[12] = log_alpha.exp().detach().squeeze(0)
            diag_gpu[13] = lstd.detach().mean()
            diag_gpu[14] = top4_mem_cos.detach()
            diag_gpu[15] = g_flat_cur.detach()
            diag_gpu[16] = unc_ema.detach()
            diag_gpu[17] = nyquist_q.detach()

    learner_graph: Optional[torch.cuda.CUDAGraph] = None
    act_graph: Optional[torch.cuda.CUDAGraph] = None

    env_min_stds_np = np.full((N_envs, 1), cfg.min_expl_std, dtype=np.float32)
    if N_envs >= 2:
        env_min_stds_np[-1, 0] = max(cfg.min_expl_std, cfg.wide_expl_euclid_7 / math.sqrt(float(max(act_dim, 1))))
    env_min_stds_gpu = torch.as_tensor(env_min_stds_np, dtype=torch.float32, device=dev)

    live_ho_buf = torch.zeros((N_envs, W, obs_dim), dtype=torch.float32, device=dev)
    live_ha_buf = torch.zeros((N_envs, W - 1, act_dim), dtype=torch.float32, device=dev)
    live_eps_buf = torch.zeros((N_envs, act_dim), dtype=torch.float32, device=dev)
    live_a_out = torch.zeros((N_envs, act_dim), dtype=torch.float32, device=dev)
    live_expl_out = torch.zeros((N_envs,), dtype=torch.float32, device=dev)

    @torch.no_grad()
    def run_live_act_step() -> None:
        x_lv = store.build_x_from_windows(live_ho_buf, live_ha_buf, sysid_targ)
        mean_lv, lstd_lv = actor(x_lv)
        a_ctr = torch.tanh(mean_lv)
        std_lv = torch.maximum(lstd_lv.exp(), env_min_stds_gpu)
        a_ex = torch.tanh(mean_lv + std_lv * live_eps_buf)
        live_a_out.copy_(a_ex)
        live_expl_out.copy_((a_ex - a_ctr).pow(2).mean(dim=-1))

    def capture_cuda_graphs() -> Tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph]:
        for p in all_learner_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        run_learner_cycle()
        run_live_act_step()
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(2):
                run_learner_cycle()
                run_live_act_step()
        torch.cuda.current_stream().wait_stream(side_stream)
        gl = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gl):
            run_learner_cycle()
        ga = torch.cuda.CUDAGraph()
        with torch.cuda.graph(ga):
            run_live_act_step()
        return gl, ga

    obs = np.stack([e.reset(seed=base_seed + i * 997)[0] for i, e in enumerate(envs)], axis=0).astype(np.float32)
    obs_rms.update(obs)
    store.sync_normalization(obs_rms, delta_rms, cfg.obs_clip, cfg.delta_clip)

    obs_win = np.repeat(obs[:, None, :], W, axis=1).astype(np.float32)
    act_win = np.zeros((N_envs, W - 1, act_dim), dtype=np.float32)

    rng = np.random.default_rng(seed * 7919 + 37)
    ar_rhos = np.linspace(cfg.ar1_rho_min, cfg.ar1_rho_max, N_envs, dtype=np.float32)[:, None]
    ar_innovs = np.sqrt(np.maximum(1.0 - np.square(ar_rhos), 0.0)).astype(np.float32)
    ar_noise = rng.standard_normal((N_envs, act_dim)).astype(np.float32)

    t_start = time.perf_counter()
    checkpoints: List[Dict[str, Any]] = []

    ev0 = evaluate_policy(
        task_id,
        build_cpu_eval_actor(sysid_targ, actor_ema, obs_rms, delta_rms, obs_dim, act_dim, W, cfg.obs_clip, cfg.delta_clip),
        num_episodes=cfg.eval_episodes,
    )
    ckpt0 = {"step": 0, "wall_time_sec": round(float(time.perf_counter() - t_start), 2), **ev0}
    checkpoints.append(ckpt0)
    if verbose:
        print(
            f"[{cfg.algo_name} ({cfg.rep_mode}) | {task_id} | seed={seed}] step=0/{budget_steps} "
            f"IQM={ev0['iqm_return']:.2f} params={total_trainable_params/1e6:.2f}M UTD={actual_utd:.3f} "
            f"({coupled_iters}c+{fast_iters}f) wDuel0={base_duel_lam:.3f}",
            flush=True,
        )

    effective_warmup = min(int(cfg.warmup_steps), max(512, budget_steps // 2))
    env_steps = 0
    chunk_count = 0
    total_critic_updates = 0
    total_actor_updates = 0
    next_eval_step = eval_interval
    nan_detected = False
    seeded_live = False

    next_obs_buf = np.empty_like(obs)
    rew_buf = np.empty((N_envs,), dtype=np.float32)
    term_buf = np.empty((N_envs,), dtype=np.float32)
    done_buf = np.empty((N_envs,), dtype=bool)
    expl_buf = np.empty((N_envs,), dtype=np.float32)
    obs_rms_staging: List[np.ndarray] = []
    delta_rms_staging: List[np.ndarray] = []

    while env_steps < budget_steps:
        chunk_steps = min(int(cfg.collect_steps_per_env), (budget_steps - env_steps) // N_envs)
        for _ in range(chunk_steps):
            ar_noise = ar_rhos * ar_noise + ar_innovs * rng.standard_normal((N_envs, act_dim)).astype(np.float32)
            if env_steps < effective_warmup:
                acts = np.tanh(1.15 * ar_noise).astype(np.float32)
                expl_buf.fill(0.25)
            else:
                live_ho_buf.copy_(torch.as_tensor(obs_win, dtype=torch.float32))
                live_ha_buf.copy_(torch.as_tensor(act_win, dtype=torch.float32))
                live_eps_buf.copy_(torch.as_tensor(ar_noise, dtype=torch.float32))
                if use_graph and act_graph is not None:
                    act_graph.replay()
                else:
                    run_live_act_step()
                acts = live_a_out.cpu().numpy().astype(np.float32, copy=False)
                expl_buf[:] = live_expl_out.cpu().numpy()

            for i, e in enumerate(envs):
                no, r, term, trunc, _ = e.step(acts[i])
                next_obs_buf[i] = no
                rew_buf[i] = float(r)
                term_buf[i] = 1.0 if term else 0.0
                done_buf[i] = bool(term or trunc)
                obs_rms_staging.append(no)
                delta_rms_staging.append(no - obs[i])

            store.add_step_batch(
                obs=obs,
                act=acts,
                rew=rew_buf,
                next_obs=next_obs_buf,
                term=term_buf,
                done=done_buf,
                expl_dev=expl_buf,
                sysid_targ=sysid_targ,
                simp_targ=simp_targ,
                duel_targ=duel_targ,
                v_duel_dist=v_duel_dist,
            )

            obs_win[:, :-1] = obs_win[:, 1:]
            obs_win[:, -1] = next_obs_buf
            act_win[:, :-1] = act_win[:, 1:]
            act_win[:, -1] = acts
            obs = next_obs_buf.copy()

            for i, d_flag in enumerate(done_buf):
                if d_flag:
                    ro, _ = envs[i].reset()
                    obs[i] = ro
                    obs_rms_staging.append(ro)
                    obs_win[i] = ro[None, :]
                    act_win[i].fill(0.0)
                    ar_noise[i] = rng.standard_normal((act_dim,)).astype(np.float32)

            env_steps += N_envs

        chunk_count += 1
        store.sync_gpu_ptrs()

        if (chunk_count % 4 == 0) or (env_steps >= effective_warmup and not seeded_live):
            if obs_rms_staging:
                obs_rms.update(np.stack(obs_rms_staging, axis=0))
                obs_rms_staging.clear()
            if delta_rms_staging:
                delta_rms.update(np.stack(delta_rms_staging, axis=0))
                delta_rms_staging.clear()
            store.sync_normalization(obs_rms, delta_rms, cfg.obs_clip, cfg.delta_clip)

        if env_steps >= effective_warmup:
            if not seeded_live:
                store.seed_initial_live_segments_if_empty(sysid_targ, simp_targ, duel_targ, v_duel_dist)
                seeded_live = True
            elif chunk_count % int(cfg.qbank_refresh_chunks) == 0:
                store.refresh_static_query_bank(sysid_targ, simp_targ, duel_targ, v_duel_dist)

            if use_graph:
                if learner_graph is None:
                    learner_graph, act_graph = capture_cuda_graphs()
                    total_critic_updates += 3 * total_utd_iters
                    total_actor_updates += 3 * total_utd_iters
                else:
                    learner_graph.replay()
                    total_critic_updates += total_utd_iters
                    total_actor_updates += total_utd_iters
            else:
                run_learner_cycle()
                total_critic_updates += total_utd_iters
                total_actor_updates += total_utd_iters

        while env_steps >= next_eval_step:
            if obs_rms_staging:
                obs_rms.update(np.stack(obs_rms_staging, axis=0))
                obs_rms_staging.clear()
            if delta_rms_staging:
                delta_rms.update(np.stack(delta_rms_staging, axis=0))
                delta_rms_staging.clear()
            store.sync_normalization(obs_rms, delta_rms, cfg.obs_clip, cfg.delta_clip)
            store.refresh_static_query_bank(sysid_targ, simp_targ, duel_targ, v_duel_dist)

            diag_cpu = diag_gpu.detach().cpu().numpy()
            if not np.all(np.isfinite(diag_cpu)):
                nan_detected = True
                raise FloatingPointError(f"NaN/Inf detected at step {env_steps}: {diag_cpu}")

            t_ev0 = time.perf_counter()
            ev = evaluate_policy(
                task_id,
                build_cpu_eval_actor(
                    sysid_targ, actor_ema, obs_rms, delta_rms, obs_dim, act_dim, W, cfg.obs_clip, cfg.delta_clip
                ),
                num_episodes=cfg.eval_episodes,
            )
            ev_sec = float(time.perf_counter() - t_ev0)
            elapsed = float(time.perf_counter() - t_start)
            sps = float(env_steps / max(elapsed, 1e-6))

            ckpt = {
                "step": int(next_eval_step),
                "wall_time_sec": round(elapsed, 2),
                "eval_sec": round(ev_sec, 2),
                "sps": round(sps, 1),
                "mem_size": int(store.mem_size),
                "frontier_eps": int(len(store.frontier_records)),
                "rep_loss": round(float(diag_cpu[0]), 4),
                "rep_acc1": round(float(diag_cpu[1]), 4),
                "act_acc9": round(float(diag_cpu[2]), 4),
                "marg_kl": round(float(diag_cpu[3]), 4),
                "simplex_ent": round(float(diag_cpu[4]), 4),
                "w_duel": round(float(diag_cpu[5]), 4),
                "nyquist_q": round(float(diag_cpu[17]), 3),
                "rep_grad_norm": round(float(diag_cpu[6]), 3),
                "critic_grad_norm": round(float(diag_cpu[7]), 3),
                "actor_grad_norm": round(float(diag_cpu[8]), 3),
                "q_mean": round(float(diag_cpu[9]), 3),
                "s_a": round(float(diag_cpu[10]), 4),
                "s_ret": round(float(diag_cpu[11]), 4),
                "alpha": round(float(diag_cpu[12]), 5),
                "policy_log_std": round(float(diag_cpu[13]), 3),
                "mem_top4_cos": round(float(diag_cpu[14]), 4),
                "g_flat": round(float(diag_cpu[15]), 3),
                "psr_unc": round(float(diag_cpu[16]), 5),
                **ev,
            }
            checkpoints.append(ckpt)
            if verbose:
                succ_str = f" Succ={ev['success_rate']:.1%}" if "success_rate" in ev else ""
                print(
                    f"[{cfg.algo_name} | {task_id} | seed={seed}] step={next_eval_step}/{budget_steps} "
                    f"IQM={ev['iqm_return']:.2f} Mean={ev['mean_return']:.2f}±{ev['std_return']:.1f}{succ_str} | "
                    f"Q={diag_cpu[9]:.1f} SA={diag_cpu[10]:.3f} nQ={diag_cpu[17]:.2f} wD={diag_cpu[5]:.3f} "
                    f"lstd={diag_cpu[13]:.2f} acc9={diag_cpu[2]:.3f} mCos={diag_cpu[14]:.3f} gF={diag_cpu[15]:.2f} "
                    f"a={diag_cpu[12]:.4f} gn=({diag_cpu[6]:.2f},{diag_cpu[7]:.2f},{diag_cpu[8]:.3f}) "
                    f"SPS={sps:.0f} ev={ev_sec:.1f}s t={elapsed:.1f}s",
                    flush=True,
                )

            if save_results and budget_override is None:
                save_run_result(
                    algo_name=cfg.algo_name,
                    task_id=task_id,
                    seed=seed,
                    checkpoints=checkpoints,
                    config={
                        **asdict(cfg),
                        "obs_dim": obs_dim,
                        "act_dim": act_dim,
                        "x_dim": x_dim,
                        "total_trainable_params": total_trainable_params,
                        "actual_utd": actual_utd,
                    },
                    extra_metrics={
                        "total_trainable_params": total_trainable_params,
                        "actual_utd": actual_utd,
                        "total_critic_updates": total_critic_updates,
                        "total_actor_updates": total_actor_updates,
                        "mem_size": store.mem_size,
                        "frontier_eps": len(store.frontier_records),
                        "nan_detected": nan_detected,
                        "sps": round(sps, 1),
                    },
                    results_root=results_root,
                )
            next_eval_step += eval_interval

    for e in envs:
        e.close()

    total_wall = float(time.perf_counter() - t_start)
    out_path = None
    if save_results:
        out_path = save_run_result(
            algo_name=cfg.algo_name,
            task_id=task_id,
            seed=seed,
            checkpoints=checkpoints,
            config={
                **asdict(cfg),
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "x_dim": x_dim,
                "total_trainable_params": total_trainable_params,
                "actual_utd": actual_utd,
            },
            extra_metrics={
                "total_trainable_params": total_trainable_params,
                "actual_utd": actual_utd,
                "total_critic_updates": total_critic_updates,
                "total_actor_updates": total_actor_updates,
                "mem_size": store.mem_size,
                "frontier_eps": len(store.frontier_records),
                "nan_detected": nan_detected,
                "final_sps": round(float(budget_steps / max(total_wall, 1e-6)), 1),
            },
            results_root=results_root,
        )
        if verbose:
            print(f"[{cfg.algo_name} | {task_id} | seed={seed}] Saved -> {out_path}", flush=True)

    return {
        "algo": cfg.algo_name,
        "rep_mode": cfg.rep_mode,
        "task_id": task_id,
        "seed": seed,
        "total_trainable_params": total_trainable_params,
        "actual_utd": actual_utd,
        "out_path": str(out_path) if out_path else None,
        "checkpoints": checkpoints,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="D-PSR-v2 & SCAR-v2 on SimBaV2 Hyperspherical Control")
    p.add_argument("--algo", type=str, default=None)
    p.add_argument("--mode", type=str, default="dpsr", choices=["dpsr", "scar_jepa"])
    p.add_argument("--scale", type=str, default="M", choices=["S", "M", "L"])
    p.add_argument("--task", type=str, required=True, choices=ALL_TASKS)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--budget-steps", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--results-root", type=str, default=str(RESULTS_ROOT))
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = make_scar_scale_config(scale=args.scale, rep_mode=args.mode, algo_name=args.algo)
    for s in args.seeds:
        train_scar_control(
            task_id=args.task,
            seed=int(s),
            cfg=cfg,
            device=args.device,
            budget_override=args.budget_steps,
            eval_interval_override=args.eval_interval,
            save_results=not args.no_save,
            results_root=Path(args.results_root),
            verbose=True,
        )


if __name__ == "__main__":
    main()
