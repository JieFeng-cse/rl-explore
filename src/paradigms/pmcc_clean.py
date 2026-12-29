"""
PMCC-Clean (`src/paradigms/pmcc_clean.py`):
Simplest Systematic Distillation of `PMCC-Unified` & 4-Arm Causal Isolation Suite.

Strips all 6 redundant auxiliary modules from `PMCC-Unified` (`255`-bin `v_rate + FiLM`,
`65`-bin `inv_net`, `sys_accel_head`, `off_diag_corr_loss`, `sens_net`, and `Sys2` memory
deliberation — reducing `1,597` lines to a clean 3-module core) and isolates why `PMCC-Unified`
froze on `dmc_humanoid_walk` (`[3.0, 2.2, 368.8]`) and `adroit_hand_door` (`[-56.5, 3169.1]`):

  - `c1_stripped`    : Pure stripped `PMCC-Unified` (drops the 6 auxiliary modules; keeps `PMCC-Unified`'s
                       `-0.15 * disagree` pessimism, `log_std_max=0.65`, `age/30k` timer, global `P95-P05`, 3-step MVE).
  - `c2_no_pess`     : `c1_stripped` WITHOUT double-counted `-0.15 * disagree` offline pessimism and `log_std_max=0.65`
                       clamp (relies purely on parameter-free inverse-variance `lambda_phys = sig_Q^2 / (sig_Q^2 + sig_P^2)`).
  - `c3_clean_3step` : Full `PMCC-Clean` — `c2_no_pess` replacing `age/30k` + global `P95-P05` with parameter-free
                       Excess-NLL trace cutting (`Y_n < Y_1`) and per-state local critic scale
                       `sigma_loc(s) = sqrt(Var_Z(s,a) + (2 * sigma_MAD(J))^2)` + `alpha`-matched breakthrough likelihood.
  - `c4_clean_1step` : Minimal `1`-Step `PMCC-Clean` — drops `kin_decoder` and `3`-step `actor_ema` queue unroll
                       (`Q_phys = r_0 + gamma * c_0 * V(z_1)`), testing whether `1`-step latent physics suffices.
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
    AMHCTrajectoryBuffer,
    BatchedEnsembleLinear,
    BatchedEnsembleSimBaBlock,
    EnsembleLayerNorm,
    ExactSymExpCategorical,
    LocallyLinearSimBaActor,
    ZeroCenteredRMS,
    _grad_norm_tensor,
    scale_grad,
    sphere_norm_fixed,
)

VALID_CLEAN_ARMS = (
    "c1_stripped",
    "c2_no_pess",
    "c3_clean_3step",
    "c4_clean_1step",
    "c5_core_plus",
    "c6_general",
    "c7_icl_history",
    "c8_scalefree_horizon",
    "c9_scalefree_unified",
    "c10_scalefree_gamma",
    "c11_scalefree_quartet",
    "c12_unbiased_snr",
    "c13_aligned_causal_rep",
    # Leave-one-out necessity knockouts anchored directly on `c13_aligned_causal_rep`:
    "k1_no_mh_rep",
    "k2_no_inv_act",
    "k3_no_sys_id",
    "k4_no_pess_clamp",
    "k5_no_jump",
    "k6_no_mve_rollout",
    "k7_no_unbiased_snr",
    # Full First-Principles Architecture (`c14_first_principles`) + 6 Orthogonal Single-Factor Knockouts (`f1..f6`):
    "c14_first_principles",
    "f1_no_v_rep",
    "f2_no_inv_phys",
    "f3_no_sys_id",
    "f4_no_pess_clamp",
    "f5_no_jump",
    "f6_no_mve_rollout",
    # Resolved First-Principles Architecture (`c15_resolved`), Plateau-Gated Curiosity (`c16_curiosity`), & Re-Anchored Knockouts (`g1..g6`):
    "c15_resolved",
    "c16_curiosity",
    "g1_no_v_rep",
    "g2_no_inv_phys",
    "g3_no_sys_id",
    "g4_no_pess_clamp",
    "g5_no_jump",
    "g6_no_mve_rollout",
    # Live-Actor Multi-Step BPTT + Median Action-Grad Capping (`c17_bptt_seq`) & Re-Anchored Knockouts (`h1..h5`):
    "c17_bptt_seq",
    "h1_no_v_rep",
    "h2_no_sys_id",
    "h3_ema_rollout",
    "h4_no_jump",
    "h5_no_mve_rollout",
    # Pruned Clean First-Principles Final Candidate (`c18_clean_fp`) & Wave-3 Leave-One-Out Knockouts (`j1..j4`):
    "c18_clean_fp",
    "j1_no_v_rep",
    "j2_no_exact_dpol",
    "j3_no_live_bptt",
    "j4_no_curiosity_gate",
    # Action-Penalty-Free Representation + Zero-Constant `1/MSE` Value Evolution (`v1..v3`):
    "v1_proven_core",
    "v2_zero_const_asym",
    "v3_zero_const_vsub",
    # Unified Action-Penalty-Free Representation + Asymmetric Memory Value Core (`v4`) & Wave-3 Knockouts (`w1..w5`):
    "v4_rep_val_final",
    "w1_no_v_rep",
    "w2_no_old_asym",
    "w3_no_mve_rollout",
    "w4_no_curiosity",
    "w5_1step_bellman",
    # Drop-Only Asymmetric Memory + Unpenalized MVE Representation-Value Core (`v5`) & Wave-3 Knockouts (`x1..x5`):
    "v5_rep_val_clean",
    "x1_no_v_rep",
    "x2_no_old_asym",
    "x3_no_mve_rollout",
    "x4_no_curiosity",
    "x5_1step_bellman",
    # Bellman-First Breakthrough Value + Pruned Representation Core (`v6`) & Wave-3 Knockouts (`y1..y5`):
    "v6_bellman_breakthrough",
    "y1_no_v_rep",
    "y2_no_crash_asym",
    "y3_no_mve_rollout",
    "y4_no_curiosity",
    "y5_1step_bellman",
    # Unified PMCC-Final Candidate (`v7_pmcc_final`: Attenuated-Stem Latent-Physics + Value-Grounded Rep + Goldilocks Multi-Horizon Quartet) & Complete Wave-3 Knockouts + Empirical-Compromise Checks (`z1..z10`):
    "v7_pmcc_final",
    "z1_no_sys_id",
    "z2_no_v_rep",
    "z3_no_crash_asym",
    "z4_no_mve_rollout",
    "z5_no_curiosity",
    "z6_1step_bellman",
    "z7_no_stem_damp",
    "z8_detach_sys_stem",
    "z9_paramfree_boot_var",
    "z10_zero_boot_floor",
    "v8_pmcc_paramfree",
    # Wave-4 Principled Exploration-Exploitation, Target-Epistemic Horizon Averaging & Schedule-Free AdamW (`m1..m3`, `v9`):
    "m1_opt_averaging",
    "m2_expl_exploit",
    "m3_schedule_free",
    "v9_pmcc_principled",
    "v10_pmcc_clean_opt",
    "v11_pmcc_epistemic_saddle",
    # Wave-5 Boundary-Pushing Variational Softmax-Q (MPO), Return-Unit OAC & High-UTD Scaling (`p1..p3`, `v12_apex`):
    "p1_mpo_actor",
    "p2_oac_return",
    "p3_utd050",
    "v12_apex_fast",
    "v12_apex",
    # Wave-5B Multi-Horizon Trajectory Extraction (`lstd.detach()`) + Dual-Regime OAC + Bounded-Norm UTD=0.25:
    "v13_traj_clean",
    "v13_apex",
    "v13_utd025_norm",
    # Wave-5C Undiluted Multi-Horizon Trajectory Peak (`y_traj_best`) + Decoupled Variance-Only OAC + Action-Deviation Credit Hygiene:
    "v14_apex",
    "v14_clean_enc",
    # Wave-5D Anti-Ratchet Target-Epistemic Horizon Precision (`pos_lag <= 1.6`, linear `alive_subopt <= 3.5`, `4/B` floor) + Bimodal-Safe MAD Trajectory Extraction:
    "v15_apex",
    "v15_clean_enc",
    # Wave-5E Realized-Breakthrough Conditional Trajectory Extraction (`y_real_best` without `raw_dev` exploration punishment + `/ max(n_jump, 16)` rarity normalization):
    "v16_apex",
    "v16_clean_enc",
    # Wave-5F Pure Epistemic Target-State Bootstrap Variance (`0.80 * ens_var + 0.04 * clamp(dist_var, max=2.0)` eliminating bimodal cliff `Var(Z)` contamination) + Gaussian Tail-Excess Rarity-Gated Breakthrough Pull:
    "v17_apex",
    "v17_clean_enc",
    # Wave-6 Unified Retrace-Bellman Value & Zero-Jump Clean Policy (`0` `Var(Z)` penalty on `1`-step Bellman, on-policy multi-step trace + off-policy `1`-step truncation, `0` actor `jump_loss` patchwork):
    "v18_apex",
    "v18_clean_enc",
    # Wave-6B Unbiased Symmetric Retrace-Bellman (pre-clamped innovation weighted outside by Retrace continuation `c_n`, symmetric `alive==1` disconfirmation, N_envs-invariant 24k on-policy window, entropy-coupled directional variance):
    "v19_apex",
    "v19_clean_enc",
    # Wave-7 Stage-Local Advantage Scaling & Learning-Progress Frontier Curiosity (per-state within-state action-contrast `denom_vec` preventing later-stage across-state values from crushing earlier-stage gradients, plus learning-progress stagnation-gated dimensionless world-model curiosity & directional variance):
    "v20_apex",
    "v20_clean_enc",
    # Wave-8 Pure-Value Actor + State-Safe Real-Environment Rollout Exploration (zero world-model curiosity gradient in actor_loss, zero target-entropy bump, per-state within-state action-contrast scaling `denom_vec`, confidence-weighted 3-step world-model value derivatives, and slow median-LP-gated state-safe AR(1) rollout probing):
    "v21_apex",
    "v21_clean_enc",
    # Wave-9 Radical Simplification: Telescoping Retrace(lambda) Critic + Non-Self-Cancelling Percentile/State-Value Actor + Go-Then-Explore Directed Epistemic Rollouts (zero 10-constant anchor heuristics, zero |dJ| self-cancellation, zero 2*std outlier blowup, single SAC entropy owner, zero global stagnation heuristics):
    "v22_apex",
    "v22_clean_enc",
)


class _MedianClipActionGradFn(torch.autograd.Function):
    """
    CUDAGraph-safe per-sample BPTT action-gradient norm capping relative to batch median.
    Leaves forward values 100% unbiased while filtering stiff-contact / OOD model Jacobian spikes in backward.
    Computes medians separately across the stochastic half `[:B]` and deterministic half `[B:]`.
    """

    @staticmethod
    def forward(ctx: Any, act: torch.Tensor, clip_mult: float) -> torch.Tensor:
        ctx.clip_mult = float(clip_mult)
        return act

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[torch.Tensor, None]:
        gn = torch.linalg.vector_norm(grad_out, dim=-1, keepdim=True)
        n_tot = grad_out.shape[-2]
        n_half = n_tot // 2
        if n_half >= 2 and (2 * n_half == n_tot):
            gn_s, gn_d = gn[..., :n_half, :], gn[..., n_half:, :]
            med_s = torch.sort(gn_s, dim=-2).values[..., n_half // 2 : n_half // 2 + 1, :]
            med_d = torch.sort(gn_d, dim=-2).values[..., n_half // 2 : n_half // 2 + 1, :]
            med = torch.cat([med_s.expand_as(gn_s), med_d.expand_as(gn_d)], dim=-2)
        else:
            med = torch.sort(gn, dim=-2).values[..., n_tot // 2 : n_tot // 2 + 1, :].expand_as(gn)
        cap = ctx.clip_mult * med + 1e-6
        scale = torch.clamp(cap / (gn + 1e-6), max=1.0)
        return grad_out * scale, None


def median_clip_action_grad(act: torch.Tensor, clip_mult: float = 3.0) -> torch.Tensor:
    return _MedianClipActionGradFn.apply(act, clip_mult)


def off_diag_corr_loss(z: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    if z.shape[0] < 8:
        return torch.zeros((), dtype=z.dtype, device=z.device)
    z_c = z - z.mean(dim=0, keepdim=True)
    z_n = z_c / torch.sqrt(z_c.var(dim=0, unbiased=False, keepdim=True) + eps)
    corr = (z_n.t() @ z_n) / float(z.shape[0])
    d = corr.shape[0]
    off_sq = corr.pow(2).sum() - torch.diagonal(corr).pow(2).sum()
    return off_sq / float(max(d, 1))

# Exact Gaussian MAD-to-sigma mathematical constant `1 / Phi^{-1}(0.75)`
NORMAL_MAD_TO_STD: float = 1.482602218505602


@dataclass
class PMCCCleanConfig:
    algo_name: str = "pmcc_clean"
    arm: str = "c3_clean_3step"
    history_len: int = 8

    sys_dim: int = 32
    mh_dim: int = 64
    hist_hidden_dim: int = 160
    enc_hidden_dim: int = 256
    dyn_hidden_dim: int = 256
    control_hidden_dim: int = 384
    num_blocks: int = 2
    ensemble_size: int = 2

    gamma: float = 0.99
    num_bins: int = 101
    vmin_symlog: float = -10.0
    vmax_symlog: float = 10.0
    atom_scale: float = 1.0
    target_smooth_eps: float = 0.04

    lr: float = 3e-4
    enc_lr_scale: float = 0.6
    tau: float = 0.005
    actor_ema_tau: float = 0.004
    max_grad_norm: float = 10.0
    batch_size: int = 512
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
    obs_clip: float = 10.0
    delta_clip: float = 5.0
    eval_episodes: int = 16

    @property
    def no_pess(self) -> bool:
        return self.arm in (
            "c2_no_pess",
            "c3_clean_3step",
            "c4_clean_1step",
            "k4_no_pess_clamp",
            "f4_no_pess_clamp",
            "g4_no_pess_clamp",
        )

    @property
    def _is_v22_family(self) -> bool:
        return self.arm in (
            "v22_apex",
            "v22_clean_enc",
        )

    @property
    def _is_v21_family(self) -> bool:
        return self._is_v22_family or self.arm in (
            "v21_apex",
            "v21_clean_enc",
        )

    @property
    def _is_v20_family(self) -> bool:
        return self._is_v21_family or self.arm in (
            "v20_apex",
            "v20_clean_enc",
        )

    @property
    def _is_v19_family(self) -> bool:
        return self._is_v20_family or self.arm in (
            "v19_apex",
            "v19_clean_enc",
        )

    @property
    def _is_v18_family(self) -> bool:
        return self._is_v19_family or self.arm in (
            "v18_apex",
            "v18_clean_enc",
        )

    @property
    def _is_v17_family(self) -> bool:
        return self.arm in (
            "v17_apex",
            "v17_clean_enc",
        )

    @property
    def _is_v16_family(self) -> bool:
        return self._is_v17_family or self.arm in (
            "v16_apex",
            "v16_clean_enc",
        )

    @property
    def _is_v15_family(self) -> bool:
        return self._is_v18_family or self._is_v16_family or self.arm in (
            "v15_apex",
            "v15_clean_enc",
        )

    @property
    def _is_v14_family(self) -> bool:
        return self._is_v15_family or self.arm in (
            "v14_apex",
            "v14_clean_enc",
        )

    @property
    def _is_v13_family(self) -> bool:
        return self._is_v14_family or self.arm in (
            "v13_traj_clean",
            "v13_apex",
            "v13_utd025_norm",
        )

    @property
    def _is_v12_family(self) -> bool:
        return self._is_v13_family or self.arm in (
            "p1_mpo_actor",
            "p2_oac_return",
            "p3_utd050",
            "v12_apex_fast",
            "v12_apex",
        )

    @property
    def _is_v9_family(self) -> bool:
        return self._is_v12_family or self.arm in (
            "m1_opt_averaging",
            "m2_expl_exploit",
            "m3_schedule_free",
            "v9_pmcc_principled",
            "v10_pmcc_clean_opt",
            "v11_pmcc_epistemic_saddle",
        )

    @property
    def use_opt_horizon_averaging(self) -> bool:
        return self._is_v12_family or self.arm in (
            "m1_opt_averaging",
            "v9_pmcc_principled",
            "v10_pmcc_clean_opt",
            "v11_pmcc_epistemic_saddle",
        )

    @property
    def use_mpo_variational_actor(self) -> bool:
        return self.arm in ("p1_mpo_actor", "v12_apex_fast", "v12_apex")

    @property
    def use_detached_traj_jump(self) -> bool:
        return self.arm in (
            "v13_traj_clean",
            "v13_apex",
            "v13_utd025_norm",
        )

    @property
    def use_undiluted_traj_jump(self) -> bool:
        return self.arm in ("v14_apex", "v14_clean_enc")

    @property
    def use_bimodal_safe_traj_jump(self) -> bool:
        return self.arm in ("v15_apex", "v15_clean_enc")

    @property
    def use_realized_cond_jump(self) -> bool:
        return self._is_v16_family

    @property
    def use_pure_epistemic_boot(self) -> bool:
        return self._is_v17_family

    @property
    def use_retrace_bellman_precision(self) -> bool:
        return self._is_v18_family

    @property
    def use_unbiased_retrace_bellman(self) -> bool:
        return self._is_v19_family

    @property
    def use_stage_local_lp(self) -> bool:
        return self._is_v20_family

    @property
    def use_rollout_stage_exploration(self) -> bool:
        return self.arm in ("v21_apex", "v21_clean_enc")

    @property
    def use_clean_retrace_frontier(self) -> bool:
        return self._is_v22_family

    @property
    def use_anti_ratchet_precision(self) -> bool:
        return self._is_v15_family

    @property
    def use_decoupled_sigma_oac(self) -> bool:
        return self._is_v14_family and (not self.use_clean_retrace_frontier)

    @property
    def use_dev_credit_hygiene(self) -> bool:
        return self._is_v14_family

    @property
    def use_oac_return_units(self) -> bool:
        return self.arm in ("p2_oac_return", "v12_apex_fast", "v12_apex", "v13_apex", "v13_utd025_norm")

    @property
    def keep_zero_rew_curiosity_with_oac(self) -> bool:
        return self.arm in ("v13_apex", "v13_utd025_norm")

    @property
    def use_utd_invariant_scaling(self) -> bool:
        return self.arm in ("p3_utd050", "v12_apex", "v13_utd025_norm")

    @property
    def use_bounded_row_norm(self) -> bool:
        return self.arm == "v13_utd025_norm"

    @property
    def use_expl_exploit_coupling(self) -> bool:
        return self.arm in ("m2_expl_exploit", "v9_pmcc_principled")

    @property
    def use_schedule_free_actor(self) -> bool:
        return self.arm in ("m3_schedule_free", "v9_pmcc_principled")

    @property
    def use_passive_polyak_eval(self) -> bool:
        return self.arm == "v10_pmcc_clean_opt"

    @property
    def use_conservative_saddle_extract(self) -> bool:
        return self.arm == "v10_pmcc_clean_opt"

    @property
    def use_epistemic_saddle_extract(self) -> bool:
        return self.arm == "v11_pmcc_epistemic_saddle"

    @property
    def _is_v7_family(self) -> bool:
        return self._is_v9_family or self.arm in (
            "v7_pmcc_final",
            "z1_no_sys_id",
            "z2_no_v_rep",
            "z3_no_crash_asym",
            "z4_no_mve_rollout",
            "z5_no_curiosity",
            "z6_1step_bellman",
            "z7_no_stem_damp",
            "z8_detach_sys_stem",
            "z9_paramfree_boot_var",
            "z10_zero_boot_floor",
            "v8_pmcc_paramfree",
        )

    @property
    def _is_v6_family(self) -> bool:
        return self.arm in (
            "v6_bellman_breakthrough",
            "y1_no_v_rep",
            "y2_no_crash_asym",
            "y3_no_mve_rollout",
            "y4_no_curiosity",
            "y5_1step_bellman",
        )

    @property
    def _is_v5_family(self) -> bool:
        return self.arm in (
            "v5_rep_val_clean",
            "x1_no_v_rep",
            "x2_no_old_asym",
            "x3_no_mve_rollout",
            "x4_no_curiosity",
            "x5_1step_bellman",
        )

    @property
    def _is_v4_family(self) -> bool:
        return self.arm in (
            "v4_rep_val_final",
            "w1_no_v_rep",
            "w2_no_old_asym",
            "w3_no_mve_rollout",
            "w4_no_curiosity",
            "w5_1step_bellman",
        )

    @property
    def _is_v_family(self) -> bool:
        return (
            self._is_v7_family
            or self._is_v6_family
            or self._is_v5_family
            or self._is_v4_family
            or self.arm in ("v1_proven_core", "v2_zero_const_asym", "v3_zero_const_vsub")
        )

    @property
    def use_zero_const_mse(self) -> bool:
        return self.arm in ("v2_zero_const_asym", "v3_zero_const_vsub")

    @property
    def use_plateau_curiosity(self) -> bool:
        if (
            self.use_clean_retrace_frontier
            or self.use_rollout_stage_exploration
            or self.arm in ("w4_no_curiosity", "x4_no_curiosity", "y4_no_curiosity", "z5_no_curiosity")
        ):
            return False
        return self.arm == "c16_curiosity" or self._is_v_family or (self._is_c18_family and self.arm != "j4_no_curiosity_gate")

    @property
    def use_signal_alpha_floor(self) -> bool:
        return self._is_c18_family and (self.arm != "j4_no_curiosity_gate")

    @property
    def use_stored_centerline(self) -> bool:
        return self._is_c18_family

    @property
    def clean_credit_and_scale(self) -> bool:
        return self.arm in ("c3_clean_3step", "c4_clean_1step")

    @property
    def _is_c18_family(self) -> bool:
        return self.arm in (
            "c18_clean_fp",
            "j1_no_v_rep",
            "j2_no_exact_dpol",
            "j3_no_live_bptt",
            "j4_no_curiosity_gate",
        )

    @property
    def _is_c17_family(self) -> bool:
        return self._is_c18_family or self.arm in (
            "c17_bptt_seq",
            "h1_no_v_rep",
            "h2_no_sys_id",
            "h3_ema_rollout",
            "h4_no_jump",
            "h5_no_mve_rollout",
        )

    @property
    def _is_c15_family(self) -> bool:
        return self._is_v_family or self._is_c17_family or self.arm in (
            "c15_resolved",
            "c16_curiosity",
            "g1_no_v_rep",
            "g2_no_inv_phys",
            "g3_no_sys_id",
            "g4_no_pess_clamp",
            "g5_no_jump",
            "g6_no_mve_rollout",
        )

    @property
    def _is_c14_family(self) -> bool:
        return self._is_c15_family or self.arm in (
            "c14_first_principles",
            "f1_no_v_rep",
            "f2_no_inv_phys",
            "f3_no_sys_id",
            "f4_no_pess_clamp",
            "f5_no_jump",
            "f6_no_mve_rollout",
        )

    @property
    def _is_c13_family(self) -> bool:
        return self.arm in (
            "c13_aligned_causal_rep",
            "k1_no_mh_rep",
            "k2_no_inv_act",
            "k3_no_sys_id",
            "k4_no_pess_clamp",
            "k5_no_jump",
            "k6_no_mve_rollout",
            "k7_no_unbiased_snr",
        )

    @property
    def use_sys_id(self) -> bool:
        if self._is_v7_family:
            return self.arm not in (
                "z1_no_sys_id",
                "v14_clean_enc",
                "v15_clean_enc",
                "v16_clean_enc",
                "v17_clean_enc",
                "v18_clean_enc",
                "v19_clean_enc",
                "v20_clean_enc",
                "v21_clean_enc",
                "v22_clean_enc",
            )
        if self._is_v_family or self._is_c18_family or self.arm in ("k3_no_sys_id", "f3_no_sys_id", "g3_no_sys_id", "h2_no_sys_id"):
            return False
        return self._is_c14_family or self._is_c13_family or self.arm in (
            "c5_core_plus",
            "c6_general",
            "c7_icl_history",
            "c8_scalefree_horizon",
            "c9_scalefree_unified",
            "c10_scalefree_gamma",
            "c11_scalefree_quartet",
            "c12_unbiased_snr",
        )

    @property
    def use_alpha_jump(self) -> bool:
        if self._is_v_family or self._is_c18_family or self.arm in ("k5_no_jump", "f5_no_jump", "g5_no_jump", "h4_no_jump"):
            return False
        return self._is_c14_family or self._is_c13_family or self.arm in (
            "c3_clean_3step",
            "c4_clean_1step",
            "c5_core_plus",
            "c6_general",
            "c7_icl_history",
            "c8_scalefree_horizon",
            "c9_scalefree_unified",
            "c10_scalefree_gamma",
            "c11_scalefree_quartet",
            "c12_unbiased_snr",
        )

    @property
    def use_timerfree_general(self) -> bool:
        return self._is_c14_family or self._is_c13_family or self.arm in (
            "c6_general",
            "c7_icl_history",
            "c8_scalefree_horizon",
            "c9_scalefree_unified",
            "c10_scalefree_gamma",
            "c11_scalefree_quartet",
            "c12_unbiased_snr",
        )

    @property
    def use_icl_end2end_history(self) -> bool:
        return self._is_c14_family or self._is_c13_family or self.arm in (
            "c7_icl_history",
            "c8_scalefree_horizon",
            "c9_scalefree_unified",
            "c10_scalefree_gamma",
            "c11_scalefree_quartet",
            "c12_unbiased_snr",
        )

    @property
    def use_scalefree_horizon(self) -> bool:
        return self._is_c14_family or self._is_c13_family or self.arm in (
            "c8_scalefree_horizon",
            "c9_scalefree_unified",
            "c10_scalefree_gamma",
            "c11_scalefree_quartet",
            "c12_unbiased_snr",
        )

    @property
    def use_unified_arc_trust(self) -> bool:
        return self.arm == "c9_scalefree_unified"

    @property
    def use_gamma_horizon_arc(self) -> bool:
        return self._is_c14_family or self._is_c13_family or self.arm in (
            "c10_scalefree_gamma",
            "c11_scalefree_quartet",
            "c12_unbiased_snr",
        )

    @property
    def use_scalefree_quartet(self) -> bool:
        return self._is_c14_family or self._is_c13_family or self.arm in ("c11_scalefree_quartet", "c12_unbiased_snr")

    @property
    def use_direct_policy_agreement(self) -> bool:
        return self._is_c14_family

    @property
    def use_regularized_scale(self) -> bool:
        return self._is_c14_family

    @property
    def use_c14_v_rep_grad(self) -> bool:
        return self._is_c14_family and (
            self.arm
            not in (
                "f1_no_v_rep",
                "g1_no_v_rep",
                "h1_no_v_rep",
                "j1_no_v_rep",
                "w1_no_v_rep",
                "x1_no_v_rep",
                "y1_no_v_rep",
                "z2_no_v_rep",
            )
        )

    @property
    def use_c14_inv_phys(self) -> bool:
        return (
            self._is_c14_family
            and (not self._is_c17_family)
            and (not self._is_v_family)
            and (self.arm not in ("f2_no_inv_phys", "g2_no_inv_phys"))
        )

    @property
    def use_live_bptt_seq(self) -> bool:
        return self._is_c17_family and (self.arm not in ("h3_ema_rollout", "j3_no_live_bptt"))

    @property
    def use_c15_resolved_fixes(self) -> bool:
        return self._is_c15_family

    @property
    def use_unbiased_snr_credit(self) -> bool:
        if self.arm == "k7_no_unbiased_snr" or self._is_c14_family:
            return False
        return self._is_c13_family or self.arm == "c12_unbiased_snr"

    @property
    def use_mh_rep_grounding(self) -> bool:
        return self._is_c13_family and (self.arm != "k1_no_mh_rep")

    @property
    def use_inv_act_grounding(self) -> bool:
        return (self._is_c13_family and (self.arm != "k2_no_inv_act")) or self.use_c14_inv_phys

    @property
    def use_mve_actor_rollout(self) -> bool:
        return self.arm not in (
            "k6_no_mve_rollout",
            "f6_no_mve_rollout",
            "g6_no_mve_rollout",
            "h5_no_mve_rollout",
            "j3_no_live_bptt",
            "w3_no_mve_rollout",
            "x3_no_mve_rollout",
            "y3_no_mve_rollout",
            "z4_no_mve_rollout",
        )

    @property
    def track_pol_arc(self) -> bool:
        if self._is_c14_family:
            return False
        return self._is_c13_family or self.arm in (
            "c9_scalefree_unified",
            "c10_scalefree_gamma",
            "c11_scalefree_quartet",
            "c12_unbiased_snr",
        )

    @property
    def phys_horizon(self) -> int:
        if self.use_live_bptt_seq and (not self._is_c18_family):
            return 5
        return 1 if self.arm == "c4_clean_1step" else 3

    @property
    def log_std_max(self) -> float:
        return 1.5 if (self.no_pess or self.use_alpha_jump or self._is_c18_family or self._is_v_family) else 0.65


# =============================================================================
# Module 1: Clean Stationary-Split Causal World Model (`96D = [32D c_sys, 64D z_mh]`)
# =============================================================================


class CleanStationarySplitEncoder(nn.Module):
    """
    Pure Module 1 of `PMCC-Unified` stripped of `v_rate 255-bin + FiLM`, `65-bin inv_net`,
    `sys_accel_head`, and `off_diag_corr_loss`:
      - `c_sys in sqrt(32) S^{31}`: 7-step `(norm_delta_o, act)` `CausalConv1d` (`0` static pose `o_t`, `0` TD drift).
      - `z_mh in sqrt(64) S^{63}`: fuses `[u_t, sg(h_hist)]` and runs ensemble latent physics `step_physics(z, a)`.
      - `v_ctrl(z.detach())`: twin `101`-bin value readout for MVE bootstrapping (`0` representation value drift).
      - `kin_decoder`: included only when `phys_horizon == 3` (`c4_clean_1step` drops `kin_decoder` completely!).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        pd_dim: int,
        phys_horizon: int = 3,
        use_sys_id: bool = False,
        icl_end2end_history: bool = False,
        use_mh_rep: bool = False,
        use_inv_act: bool = False,
        sys_dim: int = 32,
        mh_dim: int = 64,
        hist_hidden: int = 160,
        enc_hidden: int = 256,
        dyn_hidden: int = 256,
        ensemble_size: int = 2,
        num_blocks: int = 2,
        num_bins: int = 101,
        sys_stem_grad_scale: float = 1.0,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.pd_dim = int(pd_dim)
        self.phys_horizon = int(phys_horizon)
        self.use_sys_id = bool(use_sys_id)
        self.icl_end2end_history = bool(icl_end2end_history)
        self.use_mh_rep = bool(use_mh_rep)
        self.use_inv_act = bool(use_inv_act)
        self.sys_stem_grad_scale = float(sys_stem_grad_scale)
        self.sys_dim = int(sys_dim)
        self.mh_dim = int(mh_dim)
        self.latent_dim = self.sys_dim + self.mh_dim
        self.ensemble_size = int(ensemble_size)

        self.sys_radius = math.sqrt(float(self.sys_dim))
        self.mh_radius = math.sqrt(float(self.mh_dim))
        self.sphere_radius = math.sqrt(float(self.latent_dim))
        self.c_align = math.sqrt(min(64.0, 0.75 * float(self.pd_dim)) / float(self.latent_dim))

        # 1. Pose-Free 7-Step `(norm_delta_o, act)` Causal System-ID Stem (`0` static pose `o_t`)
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

        if self.use_sys_id:
            # Non-shortcut Newton's-2nd-Law acceleration System-ID target (`z_mh` excluded, `u_t` / `o_t` detached!)
            sys_in_dim = (sys_dim + pd_dim + act_dim) if self.icl_end2end_history else (sys_dim + 2 * obs_dim + act_dim)
            self.sys_accel_head: Optional[nn.Module] = nn.Sequential(
                nn.Linear(sys_in_dim, hist_hidden),
                nn.LayerNorm(hist_hidden),
                nn.SiLU(),
                nn.Linear(hist_hidden, obs_dim),
            )
            nn.init.orthogonal_(self.sys_accel_head[0].weight, gain=math.sqrt(2.0))
            nn.init.zeros_(self.sys_accel_head[0].bias)
            nn.init.orthogonal_(self.sys_accel_head[-1].weight, gain=0.1)
            nn.init.zeros_(self.sys_accel_head[-1].bias)
        else:
            self.sys_accel_head = None

        # 2. Full State Fusion `[u_t, sg(h_hist)] -> z_mh in sqrt(64) S^{63}`
        self.enc_trunk = SimBaTrunk(pd_dim + hist_hidden, enc_hidden, num_blocks=num_blocks, sphere_norm=False)
        self.enc_proj = nn.Linear(enc_hidden, mh_dim)
        nn.init.orthogonal_(self.enc_proj.weight, gain=1.0)
        nn.init.zeros_(self.enc_proj.bias)

        # 3. Ensemble Latent Physics `(z, a) -> (z_next, rew_logits, cont_logit)`
        self.dyn_in = BatchedEnsembleLinear(ensemble_size, self.latent_dim + act_dim, dyn_hidden, gain=math.sqrt(2.0))
        self.dyn_blocks = nn.ModuleList([BatchedEnsembleSimBaBlock(ensemble_size, dyn_hidden) for _ in range(num_blocks)])
        self.dyn_norm = EnsembleLayerNorm(ensemble_size, dyn_hidden)
        self.delta_sys_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, sys_dim, gain=0.05)
        self.delta_mh_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, mh_dim, gain=0.1)
        self.rew_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, num_bins, gain=0.01)
        self.cont_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, 1, gain=0.1, init_bias=3.0)

        if self.phys_horizon > 1:
            self.kin_decoder: Optional[nn.Module] = nn.Sequential(
                nn.Linear(self.latent_dim, dyn_hidden),
                nn.LayerNorm(dyn_hidden),
                nn.SiLU(),
                nn.Linear(dyn_hidden, 2 * obs_dim),
            )
        else:
            self.kin_decoder = None

        # 4. Detached On-Policy Rollout Value Head `v_ctrl(z.detach())`
        self.v_ctrl_trunks = nn.ModuleList(
            [SimBaTrunk(self.latent_dim, dyn_hidden, num_blocks=num_blocks, sphere_norm=False) for _ in range(2)]
        )
        self.v_ctrl_heads = nn.ModuleList([nn.Linear(dyn_hidden, num_bins) for _ in range(2)])
        for vch in self.v_ctrl_heads:
            nn.init.orthogonal_(vch.weight, gain=0.01)
            nn.init.zeros_(vch.bias)

        # 5A. Scale-Free Multi-Horizon Quartet Outcome Head `[z_t, phi_H(n)] -> (rew_rate_logits, alive_logit)` (`0` 255-bin FiLM!)
        if self.use_mh_rep:
            self.mh_outcome_head: Optional[nn.Module] = nn.Sequential(
                nn.Linear(self.latent_dim + 4, dyn_hidden),
                nn.LayerNorm(dyn_hidden),
                nn.SiLU(),
                nn.Linear(dyn_hidden, dyn_hidden),
                nn.LayerNorm(dyn_hidden),
                nn.SiLU(),
                nn.Linear(dyn_hidden, num_bins + 1),
            )
            nn.init.orthogonal_(self.mh_outcome_head[0].weight, gain=math.sqrt(2.0))
            nn.init.zeros_(self.mh_outcome_head[0].bias)
            nn.init.orthogonal_(self.mh_outcome_head[3].weight, gain=math.sqrt(2.0))
            nn.init.zeros_(self.mh_outcome_head[3].bias)
            nn.init.orthogonal_(self.mh_outcome_head[-1].weight, gain=0.01)
            nn.init.zeros_(self.mh_outcome_head[-1].bias)
            with torch.no_grad():
                self.mh_outcome_head[-1].bias[-1] = 2.5
        else:
            self.mh_outcome_head = None

        # 5B. Continuous Multi-Step Action-Controllability Head `(z_0, z_k - z_0, e_k) -> a_0 in [-1, 1]^{d_a}` (`0` 65-bin bloat!)
        if self.use_inv_act:
            self.register_buffer("k_eye3", torch.eye(3, dtype=torch.float32))
            self.inv_act_head: Optional[nn.Module] = nn.Sequential(
                nn.Linear(2 * self.latent_dim + 3, dyn_hidden),
                nn.LayerNorm(dyn_hidden),
                nn.SiLU(),
                nn.Linear(dyn_hidden, act_dim),
            )
            nn.init.orthogonal_(self.inv_act_head[0].weight, gain=math.sqrt(2.0))
            nn.init.zeros_(self.inv_act_head[0].bias)
            nn.init.orthogonal_(self.inv_act_head[-1].weight, gain=0.1)
            nn.init.zeros_(self.inv_act_head[-1].bias)
        else:
            self.inv_act_head = None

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

    def encode_z_from_u_and_hist(
        self, u: torch.Tensor, h_hist: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.sys_stem_grad_scale <= 0.0:
            h_sys = h_hist.detach()
        elif self.training and self.sys_stem_grad_scale < 1.0 and h_hist.requires_grad:
            h_sys = scale_grad(h_hist, self.sys_stem_grad_scale)
        else:
            h_sys = h_hist
        c_sys = sphere_norm_fixed(self.sys_proj(h_sys), self.sys_radius)
        h_in = h_hist if self.icl_end2end_history else h_hist.detach()
        z_mh = sphere_norm_fixed(self.enc_proj(self.enc_trunk(torch.cat([u, h_in], dim=-1))), self.mh_radius)
        z_full = torch.cat([c_sys, z_mh], dim=-1)
        return z_full, c_sys, z_mh

    def encode_zmh_detached_hist(self, u: torch.Tensor, h_hist: torch.Tensor) -> torch.Tensor:
        return sphere_norm_fixed(self.enc_proj(self.enc_trunk(torch.cat([u, h_hist.detach()], dim=-1))), self.mh_radius)

    def forward_inv_act(self, x: torch.Tensor, detach_weights: bool = False) -> torch.Tensor:
        assert self.inv_act_head is not None
        l0, ln, act_fn, l1 = self.inv_act_head[0], self.inv_act_head[1], self.inv_act_head[2], self.inv_act_head[3]
        if detach_weights:
            h = F.linear(x, l0.weight.detach(), l0.bias.detach())
            h = F.layer_norm(h, ln.normalized_shape, ln.weight.detach(), ln.bias.detach(), ln.eps)
            return torch.tanh(F.linear(act_fn(h), l1.weight.detach(), l1.bias.detach()))
        return torch.tanh(self.inv_act_head(x))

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
        return torch.cat([c_next, zm_next], dim=-1), self.rew_head(d), self.cont_head(d).squeeze(-1)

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


# =============================================================================
# Module 2: Twin Distributional Critic (Stripped Reference vs Parameter-Free Clean)
# =============================================================================


class CleanMultiHorizonCritic(nn.Module):
    def __init__(self, s_dim: int, act_dim: int, hidden_dim: int = 384, num_blocks: int = 2, num_bins: int = 101):
        super().__init__()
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
        self.register_buffer("steps_minus1", torch.tensor([[0.0, 4.0, 19.0, 49.0]], dtype=torch.float32))

    def forward_logits(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([s, a], dim=-1)
        return self.q_heads[0](self.q_trunks[0](sa)), self.q_heads[1](self.q_trunks[1](sa))

    def evaluate(
        self, s: torch.Tensor, a: torch.Tensor, val_dist: ExactSymExpCategorical, s_scale: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        l1, l2 = self.forward_logits(s, a)
        p1, p2 = F.softmax(l1, dim=-1), F.softmax(l2, dim=-1)
        atoms = val_dist.atom_values
        q1 = torch.sum(p1 * atoms, dim=-1)
        q2 = torch.sum(p2 * atoms, dim=-1)

        # Raw distributional variance `Var_Z(s, a)` in return^2 units (for parameter-free `sigma_loc`)
        raw_v1 = torch.sum(p1 * (atoms - q1.unsqueeze(-1)).pow(2), dim=-1)
        raw_v2 = torch.sum(p2 * (atoms - q2.unsqueeze(-1)).pow(2), dim=-1)
        raw_var_z = 0.5 * (raw_v1 + raw_v2) + 0.25 * (q1 - q2).pow(2)

        inv_s = 1.0 / torch.clamp(s_scale, min=0.05)
        ens_var = ((q1 - q2) * inv_s).pow(2)
        dist_var = 0.5 * (raw_v1 + raw_v2) * (inv_s.pow(2))
        q_min = torch.minimum(q1, q2)
        q_max = torch.maximum(q1, q2)
        return {
            "l1": l1,
            "l2": l2,
            "q_min": q_min,
            "q_max": q_max,
            "q_actor": 0.75 * q_min + 0.25 * 0.5 * (q1 + q2),
            "q_mean": 0.5 * (q1 + q2),
            "ens_var": ens_var,
            "dist_var": dist_var,
            "raw_var_z": raw_var_z,
            "target_boot_var": 0.25 * (q1 - q2).pow(2) + 0.25 * torch.minimum(raw_v1, raw_v2),
        }

    def legacy_stripped_weights(
        self,
        sig_boot_sq: torch.Tensor,
        y_all: torch.Tensor,
        raw_dev_vec: torch.Tensor,
        ex_dev_vec: torch.Tensor,
        age_norm: torch.Tensor,
        alive_vec: torch.Tensor,
        s_eff: torch.Tensor,
    ) -> torch.Tensor:
        """`PMCC-Unified`'s horizon rule with `sens_net` & `mh_lag_sq` dropped (`kappa=2.2, beta=0.75` init baselines)."""
        inv_s = 1.0 / torch.clamp(s_eff, min=0.05)
        y_1 = y_all[:, 0:1]
        neg_drop = F.relu(y_1 - y_all) * inv_s
        pos_gain_50 = F.relu(y_all[:, 3:4] - y_all[:, :3]) * inv_s
        pos_trust = torch.exp(-0.20 * ex_dev_vec[:, 3] - 0.30 * age_norm).unsqueeze(-1)
        pos_lag_sq = torch.clamp(torch.cat([pos_gain_50.pow(2) * pos_trust, torch.zeros_like(y_1)], dim=-1), max=1.60)

        boot_err = self.gamma2n_vec.to(y_all.dtype) * alive_vec * sig_boot_sq.unsqueeze(-1) + self.mc_var_vec.to(y_all.dtype)
        crash_subopt = 2.20 * neg_drop * raw_dev_vec
        alive_subopt = torch.clamp(2.20 * neg_drop * (0.15 + 0.45 * raw_dev_vec + 0.35 * ex_dev_vec), max=2.50)
        subopt_err = torch.where(alive_vec > 0.5, alive_subopt, crash_subopt)
        is_nonpos = (y_all <= (y_1 + 0.02 * s_eff)).float()
        age_err = 0.75 * (0.20 + 0.80 * is_nonpos) * age_norm.unsqueeze(-1) * self.age_scale_vec.to(y_all.dtype)

        inv_err = 1.0 / (boot_err + subopt_err + age_err + pos_lag_sq + 0.08)
        return inv_err / torch.sum(inv_err, dim=-1, keepdim=True)

    def clean_likelihood_weights(
        self,
        raw_var_z: torch.Tensor,
        sigma_loc: torch.Tensor,
        y_all: torch.Tensor,
        raw_dev_vec: torch.Tensor,
        mahal_0: torch.Tensor,
        mean_actor_var: torch.Tensor,
        alive_vec: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameter-free Gauss-Markov + Excess Policy-NLL horizon precision (`0` timers, `0` magic constants):
          - `sig_boot_sq = Var_Z / sigma_loc^2 in (0, 1)`
          - `excess_nll_n` cuts off-policy/exploratory trajectories ONLY when `Y_n < Y_1`!
        """
        sig_boot_sq = raw_var_z / (sigma_loc.pow(2) + 1e-6)
        boot_err = self.gamma2n_vec.to(y_all.dtype) * alive_vec * sig_boot_sq.unsqueeze(-1)

        # Standardized excess NLL above expected on-policy entropy (`0.5` per step under unit Gaussian)
        steps_m1 = self.steps_minus1.to(y_all.dtype)
        beh_excess = F.relu(raw_dev_vec / (2.0 * mean_actor_var + 1e-4) - 0.5 * steps_m1)
        drift_excess = steps_m1 * F.relu(mahal_0.unsqueeze(-1) - 0.5)
        is_worse = (y_all < y_all[:, 0:1]).to(y_all.dtype)
        off_err = is_worse * (beh_excess + drift_excess)

        eps_bin = 1.0 / float(self.num_bins)
        inv_err = 1.0 / (boot_err + off_err + eps_bin)
        return inv_err / torch.sum(inv_err, dim=-1, keepdim=True)

    def general_timerfree_weights(
        self,
        sig_boot_sq: torch.Tensor,
        y_all: torch.Tensor,
        raw_dev_vec: torch.Tensor,
        ex_dev_vec: torch.Tensor,
        pol_drift_0: torch.Tensor,
        alive_vec: torch.Tensor,
        s_eff: torch.Tensor,
        gate_mc_on_breakthrough: bool = False,
    ) -> torch.Tensor:
        """
        Horizon-agnostic general rule (`c6_general` / `c7_icl_history`, `0` wall-clock `30,000` timers!):
          - Preserves `c1`'s smooth magnitude-weighted `neg_drop` truncation on crashes & stumbles.
          - Replaces `age_env_steps / 30,000` completely with live policy drift `pol_drift_0`,
            gated strictly to `0.0` whenever `Y_n > Y_1` so positive breakthroughs never decay at `500k-20M+` steps!
        """
        inv_s = 1.0 / torch.clamp(s_eff, min=0.05)
        y_1 = y_all[:, 0:1]
        neg_drop = F.relu(y_1 - y_all) * inv_s
        pos_gain_50 = F.relu(y_all[:, 3:4] - y_all[:, :3]) * inv_s
        pos_trust = torch.exp(-0.20 * ex_dev_vec[:, 3]).unsqueeze(-1)
        pos_lag_sq = torch.clamp(torch.cat([pos_gain_50.pow(2) * pos_trust, torch.zeros_like(y_1)], dim=-1), max=1.60)

        # Smooth non-improvement gate: -> 0 on breakthroughs (Y_n > Y_1), -> 1 on stale plateaus/drops
        nonpos_gate = torch.sigmoid(-10.0 * ((y_all - y_1) * inv_s - 0.02))
        mc_term = (nonpos_gate if gate_mc_on_breakthrough else 1.0) * self.mc_var_vec.to(y_all.dtype)
        boot_err = self.gamma2n_vec.to(y_all.dtype) * alive_vec * sig_boot_sq.unsqueeze(-1) + mc_term
        crash_subopt = 2.20 * neg_drop * raw_dev_vec
        alive_subopt = torch.clamp(2.20 * neg_drop * (0.15 + 0.45 * raw_dev_vec + 0.35 * ex_dev_vec), max=2.50)
        subopt_err = torch.where(alive_vec > 0.5, alive_subopt, crash_subopt)

        drift_err = 0.75 * nonpos_gate * pol_drift_0.unsqueeze(-1) * self.age_scale_vec.to(y_all.dtype)

        inv_err = 1.0 / (boot_err + subopt_err + drift_err + pos_lag_sq + 0.08)
        return inv_err / torch.sum(inv_err, dim=-1, keepdim=True)

    def scalefree_timerfree_weights(
        self,
        sig_boot_sq: torch.Tensor,
        y_all: torch.Tensor,
        raw_dev_vec: torch.Tensor,
        ex_dev_vec: torch.Tensor,
        pol_drift_0: torch.Tensor,
        alive_vec: torch.Tensor,
        steps_vec: torch.Tensor,
        gamma: float,
        s_eff: torch.Tensor,
    ) -> torch.Tensor:
        """
        100% Scale-Free Unbounded Horizon Rule (`c8_scalefree_horizon`: `{1, n_i ~ LogUniform(2, L_i), L_i}`):
          - ZERO manual horizon integers (`{5, 20, 50}` dropped!) and ZERO hardcoded 4-vectors!
          - Analytical geometric variance accumulation `var_acc(n) = 1 - gamma^{2(n-1)} in [0, 1]`.
          - Reaches full episode end `L_i` (up to `1,000` steps) in a single update when `Y^{(L_i)} > Y^{(1)}`,
            while cutting failed off-policy trajectories via exact cumulative action deviation.
        """
        inv_s = 1.0 / torch.clamp(s_eff, min=0.05)
        y_1 = y_all[:, 0:1]
        neg_drop = F.relu(y_1 - y_all) * inv_s

        steps_m1 = torch.clamp(steps_vec - 1.0, min=0.0)
        gamma2n = gamma ** (2.0 * steps_vec)
        var_acc = 1.0 - (gamma ** (2.0 * steps_m1))

        # Lag penalty relative to whichever horizon (`n_i` or `L_i`) found the best trustworthy breakthrough
        trust_vec = torch.exp(-0.20 * ex_dev_vec)
        trusted_y = y_1 + trust_vec * F.relu(y_all - y_1)
        y_best = trusted_y.max(dim=-1, keepdim=True).values
        pos_lag_sq = torch.clamp(((y_best - trusted_y) * inv_s).pow(2), max=1.60)

        nonpos_gate = torch.sigmoid(-10.0 * ((y_all - y_1) * inv_s - 0.02))
        boot_err = gamma2n * alive_vec * sig_boot_sq.unsqueeze(-1) + 0.18 * nonpos_gate * var_acc
        crash_subopt = 2.20 * neg_drop * raw_dev_vec
        alive_subopt = torch.clamp(2.20 * neg_drop * (0.15 + 0.45 * raw_dev_vec + 0.35 * ex_dev_vec), max=3.50)
        subopt_err = torch.where(alive_vec > 0.5, alive_subopt, crash_subopt)
        drift_err = 0.75 * nonpos_gate * pol_drift_0.unsqueeze(-1) * var_acc

        inv_err = 1.0 / (boot_err + subopt_err + drift_err + pos_lag_sq + 0.08)
        return inv_err / torch.sum(inv_err, dim=-1, keepdim=True)

    def scalefree_unified_weights(
        self,
        sig_boot_sq: torch.Tensor,
        y_all: torch.Tensor,
        raw_dev_vec: torch.Tensor,
        ex_dev_vec: torch.Tensor,
        pol_arc: torch.Tensor,
        alive_vec: torch.Tensor,
        steps_vec: torch.Tensor,
        gamma: float,
        s_eff: torch.Tensor,
    ) -> torch.Tensor:
        """
        Unified Scale-Free Horizon Precision (`c9_scalefree_unified`: `0` `{1,5,20,50}` integers, `0` `30k` timer!):
          - Measures true trajectory staleness via cumulative policy parameter rotation `pol_arc` (radians of
            `actor_ema` arc-length since transition collection) rather than t=0 action surprise `mahal_0`.
          - Decays positive-lag trust smoothly with total cumulative off-policy action deviation `raw_dev_vec`
            so `900`-step noisy or non-stationary trajectories (`HalfCheetah` mid-episode physics shift,
            `Walker2d-PosOnly`) never overwrite local Bellman targets, while clean sparse/delayed breakthroughs
            propagate across the entire episode in a single update.
        """
        inv_s = 1.0 / torch.clamp(s_eff, min=0.05)
        y_1 = y_all[:, 0:1]
        neg_drop = F.relu(y_1 - y_all) * inv_s

        steps_m1 = torch.clamp(steps_vec - 1.0, min=0.0)
        gamma2n = gamma ** (2.0 * steps_vec)
        var_acc = 1.0 - (gamma ** (2.0 * steps_m1))

        pol_arc_col = pol_arc.unsqueeze(-1)
        trust_vec = torch.exp(-0.10 * raw_dev_vec - 0.25 * ex_dev_vec - 0.45 * pol_arc_col * var_acc)
        trusted_y = y_1 + trust_vec * F.relu(y_all - y_1)
        y_best = trusted_y.max(dim=-1, keepdim=True).values
        pos_lag_sq = torch.clamp(((y_best - trusted_y) * inv_s).pow(2), max=1.60)

        nonpos_gate = torch.sigmoid(-10.0 * ((y_all - y_1) * inv_s - 0.02))
        off_var_floor = 0.03 * raw_dev_vec + 0.15 * (1.0 - trust_vec) * pol_arc_col * var_acc
        boot_err = gamma2n * alive_vec * sig_boot_sq.unsqueeze(-1) + 0.18 * nonpos_gate * var_acc + off_var_floor
        crash_subopt = 2.20 * neg_drop * raw_dev_vec
        alive_subopt = torch.clamp(2.20 * neg_drop * (0.15 + 0.45 * raw_dev_vec + 0.35 * ex_dev_vec), max=3.50)
        subopt_err = torch.where(alive_vec > 0.5, alive_subopt, crash_subopt)
        drift_err = 0.75 * nonpos_gate * pol_arc_col * var_acc

        inv_err = 1.0 / (boot_err + subopt_err + drift_err + pos_lag_sq + 0.08)
        return inv_err / torch.sum(inv_err, dim=-1, keepdim=True)

    def scalefree_unbiased_snr_weights(
        self,
        sig_boot_sq: torch.Tensor,
        raw_var_z: torch.Tensor,
        y_all: torch.Tensor,
        raw_dev_vec: torch.Tensor,
        ex_dev_vec: torch.Tensor,
        pol_arc: torch.Tensor,
        alive_vec: torch.Tensor,
        steps_vec: torch.Tensor,
        gamma: float,
        s_eff: torch.Tensor,
    ) -> torch.Tensor:
        """
        Horizon-Matched Unbiased Distributional-SNR Scale-Free Precision (`c12_unbiased_snr` / `c13_aligned_causal_rep`):
          - Keeps irreducible n-step MC variance `0.18 * var_acc` active unconditionally (eliminating upward-noise overestimation).
          - Computes exact horizon-accumulated innovation std `sigma_delta(n) = sigma_Z * sqrt(1 - gamma^{2(n-1)})`.
          - Debiases 4-horizon max-operator `y_best` by `0.25 * sigma_delta(n)` and decays stale replay via `pol_arc * var_acc`.
          - Gates policy-drift relaxation by dimensionless horizon-matched SNR `z_pos = (Y_n - Y_1) / sigma_delta(n)` with `0.20` floor.
        """
        s_clamped = torch.clamp(s_eff, min=0.05)
        inv_s = 1.0 / s_clamped
        y_1 = y_all[:, 0:1]
        neg_drop = F.relu(y_1 - y_all) * inv_s

        steps_m1 = torch.clamp(steps_vec - 1.0, min=0.0)
        gamma2n = gamma ** (2.0 * steps_vec)
        var_acc = 1.0 - (gamma ** (2.0 * steps_m1))

        pol_arc_col = pol_arc.unsqueeze(-1)
        sigma_z = torch.sqrt(raw_var_z + (0.04 * s_clamped).pow(2)).unsqueeze(-1)
        sigma_delta = sigma_z * torch.sqrt(torch.clamp(var_acc, min=0.0))
        z_pos = (y_all - y_1) / (sigma_delta + 0.04 * s_clamped + 1e-6)

        trust_vec = torch.exp(-0.20 * ex_dev_vec - 0.30 * pol_arc_col * var_acc)
        trusted_gain = trust_vec * F.relu(y_all - y_1 - 0.25 * sigma_delta)
        trusted_y = y_1 + trusted_gain
        y_best = trusted_y.max(dim=-1, keepdim=True).values
        pos_lag_sq = torch.clamp(((y_best - trusted_y) * inv_s).pow(2), max=1.60)

        nonbreak_gate = 0.20 + 0.80 * torch.sigmoid(2.0 * (1.0 - z_pos))
        boot_err = gamma2n * alive_vec * sig_boot_sq.unsqueeze(-1) + 0.18 * var_acc
        crash_subopt = 2.20 * neg_drop * raw_dev_vec
        alive_subopt = torch.clamp(2.20 * neg_drop * (0.15 + 0.45 * raw_dev_vec + 0.35 * ex_dev_vec), max=3.50)
        subopt_err = torch.where(alive_vec > 0.5, alive_subopt, crash_subopt)
        drift_err = 0.75 * nonbreak_gate * pol_arc_col * var_acc

        inv_err = 1.0 / (boot_err + subopt_err + drift_err + pos_lag_sq + 0.08)
        return inv_err / torch.sum(inv_err, dim=-1, keepdim=True)

    def scalefree_first_principles_weights(
        self,
        sig_boot_sq: torch.Tensor,
        raw_var_z: torch.Tensor,
        sigma_ep_0: torch.Tensor,
        y_all: torch.Tensor,
        raw_dev_vec: torch.Tensor,
        ex_dev_vec: torch.Tensor,
        d_pol_vec: torch.Tensor,
        alive_vec: torch.Tensor,
        steps_vec: torch.Tensor,
        gamma: float,
        s_reg: torch.Tensor,
    ) -> torch.Tensor:
        """
        First-Principles Scale-Free Horizon Precision (`c14_first_principles`):
          - ZERO clock-age timers (`0` `30k`) and ZERO parameter-drift proxies (`0` `pol_arc`!).
          - Direct Current-Policy Action Agreement `d_pol_vec` (Student-t / Excess-NLL divergence of the stored
            trajectory's future continuation actions under `actor_ema` today): identically `0` when matching
            today's policy (so real on-policy crashes fix overoptimistic critics, and 2M-step optimal demos never decay),
            while cutting old suboptimal mistakes (`Y^{(n)} < Y^{(1)}` with `d_pol > 0`).
          - Epistemic twin-error breakthrough margin `sigma_ep` + unconditional `0.18 * var_acc` MC variance.
        """
        inv_s = 1.0 / s_reg
        y_1 = y_all[:, 0:1]
        neg_drop = F.relu(y_1 - y_all) * inv_s

        steps_m1 = torch.clamp(steps_vec - 1.0, min=0.0)
        gamma2n = gamma ** (2.0 * steps_vec)
        var_acc = 1.0 - (gamma ** (2.0 * steps_m1))

        raw_sig_z = torch.sqrt(raw_var_z + (0.04 * s_reg).pow(2))
        sigma_z = (torch.minimum(raw_sig_z, s_reg) if cap_sigma_z else raw_sig_z).unsqueeze(-1)
        sigma_delta = sigma_z * torch.sqrt(torch.clamp(var_acc, min=0.0))
        z_pos = (y_all - y_1) / (sigma_delta + 0.04 * s_reg + 1e-6)

        trust_vec = torch.exp(-0.20 * ex_dev_vec - 0.35 * d_pol_vec * var_acc)
        trusted_gain = trust_vec * F.relu(y_all - y_1 - sigma_ep_0.unsqueeze(-1))
        trusted_y = y_1 + trusted_gain
        y_best = trusted_y.max(dim=-1, keepdim=True).values
        pos_lag_sq = torch.clamp(((y_best - trusted_y) * inv_s).pow(2), max=1.60)

        nonbreak_gate = 0.20 + 0.80 * torch.sigmoid(2.0 * (1.0 - z_pos))
        boot_err = gamma2n * alive_vec * sig_boot_sq.unsqueeze(-1) + 0.18 * var_acc
        crash_subopt = 2.20 * neg_drop * (raw_dev_vec + 0.85 * d_pol_vec)
        alive_subopt = torch.clamp(2.20 * neg_drop * (0.45 * raw_dev_vec + 0.35 * ex_dev_vec + 0.85 * d_pol_vec), max=3.50)
        subopt_err = torch.where(alive_vec > 0.5, alive_subopt, crash_subopt)
        drift_err = 0.75 * nonbreak_gate * d_pol_vec * var_acc

        inv_err = 1.0 / (boot_err + subopt_err + drift_err + pos_lag_sq + 0.08)
        return inv_err / torch.sum(inv_err, dim=-1, keepdim=True)

    def scalefree_resolved_weights(
        self,
        sig_boot_sq: torch.Tensor,
        raw_var_z: torch.Tensor,
        y_all: torch.Tensor,
        raw_dev_vec: torch.Tensor,
        ex_dev_vec: torch.Tensor,
        d_pol_vec: torch.Tensor,
        alive_vec: torch.Tensor,
        steps_vec: torch.Tensor,
        gamma: float,
        s_reg: torch.Tensor,
    ) -> torch.Tensor:
        """
        Exploration-Cancelled Direct Policy-Agreement Horizon Precision (`c15_resolved`):
          - `d_pol_vec` cancels collection-time exploration noise via `2 * ReLU(sqrt(e_now) - sqrt(e_old) - 0.03)` so
            fresh on-policy transitions have `d_pol == 0` identically (restoring full `~64%` 20-100 step credit weight
            `w ~ [0.36, 0.30, 0.20, 0.14]` on delayed/manipulation tasks, unlike `c14`'s Taylor-variance false positive).
          - Horizon-scaled `0.20 * sigma_delta` debiasing + unconditional `0.18 * var_acc` stops upward noise ratcheting.
        """
        inv_s = 1.0 / s_reg
        y_1 = y_all[:, 0:1]
        neg_drop = F.relu(y_1 - y_all) * inv_s

        steps_m1 = torch.clamp(steps_vec - 1.0, min=0.0)
        gamma2n = gamma ** (2.0 * steps_vec)
        var_acc = 1.0 - (gamma ** (2.0 * steps_m1))

        raw_sig_z = torch.sqrt(raw_var_z + (0.04 * s_reg).pow(2))
        sigma_z = (torch.minimum(raw_sig_z, s_reg) if cap_sigma_z else raw_sig_z).unsqueeze(-1)
        sigma_delta = sigma_z * torch.sqrt(torch.clamp(var_acc, min=0.0))
        z_pos = (y_all - y_1) / (sigma_delta + 0.04 * s_reg + 1e-6)

        trust_vec = torch.exp(-0.20 * ex_dev_vec - 0.30 * d_pol_vec * var_acc)
        trusted_gain = trust_vec * F.relu(y_all - y_1 - 0.20 * sigma_delta)
        trusted_y = y_1 + trusted_gain
        y_best = trusted_y.max(dim=-1, keepdim=True).values
        pos_lag_sq = torch.clamp(((y_best - trusted_y) * inv_s).pow(2), max=1.60)

        nonbreak_gate = 0.20 + 0.80 * torch.sigmoid(2.0 * (1.0 - z_pos))
        boot_err = gamma2n * alive_vec * sig_boot_sq.unsqueeze(-1) + 0.18 * var_acc
        crash_subopt = 2.20 * neg_drop * (raw_dev_vec + 0.60 * d_pol_vec)
        alive_subopt = torch.clamp(
            2.20 * neg_drop * (0.15 + 0.45 * raw_dev_vec + 0.35 * ex_dev_vec + 0.60 * d_pol_vec), max=3.50
        )
        subopt_err = torch.where(alive_vec > 0.5, alive_subopt, crash_subopt)
        drift_err = 0.75 * nonbreak_gate * d_pol_vec * var_acc

        inv_err = 1.0 / (boot_err + subopt_err + drift_err + pos_lag_sq + 0.08)
        return inv_err / torch.sum(inv_err, dim=-1, keepdim=True)

    def pure_inverse_mse_weights(
        self,
        td_innov_sq: torch.Tensor,
        boot_ep_sq_vec: torch.Tensor,
        y_all: torch.Tensor,
        subopt_bias_sq: torch.Tensor,
        alive_vec: torch.Tensor,
        steps_vec: torch.Tensor,
        gamma: float,
        s_reg: torch.Tensor,
    ) -> torch.Tensor:
        """
        Zero-Magic-Constant Inverse-MSE Multi-Horizon Bellman Fusion (`v2_zero_const_asym` / `v3_zero_const_vsub`):
          - Every term is in exact `Return^2` units (`Return^2` cancels out identically under normalization):
            1. Bootstrap variance: `gamma^{2n} * alive_n * (sigma_td^2 + (Q_1(s_{t+n}) - Q_2(s_{t+n}))^2)`
            2. Accumulated innovation variance: `(1 - gamma^{2(n-1)}) * sigma_td^2`
            3. Downward bootstrap-lag bias^2: `ReLU(max_m(Y_m - sigma_mc(m)) - Y_n)^2`
            4. Off-policy drop bias^2 (`Y_n < Y_1` only; identically `0` on breakthroughs `Y_n >= Y_1` and `0` action-shift penalty!)
        """
        y_1 = y_all[:, 0:1]
        steps_m1 = torch.clamp(steps_vec - 1.0, min=0.0)
        gamma2n = gamma ** (2.0 * steps_vec)
        var_acc = 1.0 - (gamma ** (2.0 * steps_m1))

        boot_var = gamma2n * alive_vec * (td_innov_sq + boot_ep_sq_vec)
        mc_var = var_acc * td_innov_sq
        sigma_mc = torch.sqrt(mc_var + 1e-8)

        y_debiased = torch.maximum(y_1, y_all - sigma_mc)
        y_star = y_debiased.max(dim=-1, keepdim=True).values
        lag_bias_sq = F.relu(y_star - y_all).pow(2)

        eps_sq = (s_reg / float(self.num_bins)).pow(2)
        mse_n = boot_var + mc_var + lag_bias_sq + subopt_bias_sq + eps_sq
        inv_mse = 1.0 / mse_n
        return inv_mse / torch.sum(inv_mse, dim=-1, keepdim=True)

    def scalefree_asymmetric_memory_weights(
        self,
        sig_boot_sq: torch.Tensor,
        raw_var_z: torch.Tensor,
        y_all: torch.Tensor,
        raw_dev_vec: torch.Tensor,
        ex_dev_vec: torch.Tensor,
        is_old_col: torch.Tensor,
        alive_vec: torch.Tensor,
        steps_vec: torch.Tensor,
        gamma: float,
        s_reg: torch.Tensor,
        include_old_plateau: bool = True,
    ) -> torch.Tensor:
        """
        Action-Penalty-Free Asymmetric On-Policy Window / Lifetime-Memory Horizon Precision (`v4_rep_val_final`):
          - ZERO action-shift penalty (`0` `||a_today - a_old||`, `0` `d_pol`, `0` `det_act_buf`), ZERO clock timers, ZERO `pol_arc`.
          - Recent on-policy window (`is_old == 0`, `60%+` of batch): full multi-horizon `{1, n_low, n_high, L_rem}` targets
            (trusts both positive multi-step breakthroughs and deterministic multi-step crashes; downweights only
            collection-time exploration stumbles `raw_dev_vec`, `ex_dev_vec` when `Y_n < Y_1`).
          - Historical lifetime memory (`is_old == 1`, `<40%` of batch, `t_idx < rec_lo`): preserves positive multi-step
            breakthroughs (`Y_n > Y_1`, Bellman optimality lower bound) while falling back to off-policy-exact `1`-step
            Bellman `Y_1` on historical suboptimal drops (`Y_n < Y_1`) and flat historical plateaus.
        """
        inv_s = 1.0 / s_reg
        y_1 = y_all[:, 0:1]
        neg_drop = F.relu(y_1 - y_all) * inv_s

        steps_m1 = torch.clamp(steps_vec - 1.0, min=0.0)
        gamma2n = gamma ** (2.0 * steps_vec)
        var_acc = 1.0 - (gamma ** (2.0 * steps_m1))
        is_old_vec = is_old_col * (steps_vec > 1.5).to(y_all.dtype)

        raw_sig_z = torch.sqrt(raw_var_z + (0.04 * s_reg).pow(2))
        sigma_z = (torch.minimum(raw_sig_z, s_reg) if cap_sigma_z else raw_sig_z).unsqueeze(-1)
        sigma_delta = sigma_z * torch.sqrt(torch.clamp(var_acc, min=0.0))
        z_pos = (y_all - y_1) / (sigma_delta + 0.04 * s_reg + 1e-6)

        trust_vec = torch.exp(-0.20 * ex_dev_vec)
        trusted_gain = trust_vec * F.relu(y_all - y_1 - 0.20 * sigma_delta)
        trusted_y = y_1 + trusted_gain
        y_best = trusted_y.max(dim=-1, keepdim=True).values
        pos_lag_sq = torch.clamp(((y_best - trusted_y) * inv_s).pow(2), max=1.60)

        nonbreak_gate = 0.20 + 0.80 * torch.sigmoid(2.0 * (1.0 - z_pos))
        boot_err = gamma2n * alive_vec * sig_boot_sq.unsqueeze(-1) + 0.18 * var_acc
        old_drop_err = 2.20 * is_old_vec * neg_drop * (1.0 + neg_drop)
        crash_subopt = 2.20 * neg_drop * raw_dev_vec + old_drop_err
        alive_subopt = torch.clamp(
            2.20 * neg_drop * (0.15 + 0.45 * raw_dev_vec + 0.35 * ex_dev_vec), max=3.50
        ) + old_drop_err
        subopt_err = torch.where(alive_vec > 0.5, alive_subopt, crash_subopt)
        old_plateau_err = (0.75 * nonbreak_gate * is_old_vec * var_acc) if include_old_plateau else 0.0

        inv_err = 1.0 / (boot_err + subopt_err + old_plateau_err + pos_lag_sq + 0.08)
        return inv_err / torch.sum(inv_err, dim=-1, keepdim=True)

    def scalefree_bellman_breakthrough_weights(
        self,
        sig_boot_sq: torch.Tensor,
        raw_var_z: torch.Tensor,
        y_all: torch.Tensor,
        raw_dev_vec: torch.Tensor,
        ex_dev_vec: torch.Tensor,
        is_old_col: torch.Tensor,
        alive_vec: torch.Tensor,
        steps_vec: torch.Tensor,
        gamma: float,
        s_reg: torch.Tensor,
        use_crash_asym: bool = True,
        paramfree_eps: bool = False,
    ) -> torch.Tensor:
        """
        Bellman-First Multi-Horizon Breakthrough Precision (`v6_bellman_breakthrough`):
          - ZERO action-shift penalties (`0` `||a_today - a_old||`), ZERO clock timers, ZERO `pol_arc`, ZERO `{1,5,20,50}`.
          - Defaults cleanly toward off-policy-exact `1`-step Bellman `Y_1` once twin critics agree (`sig_boot_sq -> 0.01`)
            and trajectories carry collection-time exploration noise (`raw_dev_vec`) or historical staleness (`is_old`)
            without a breakthrough — unlocking `1`-step Bellman's `43.5` IQM / `93.8%` `StackCube`, `3/3` upright `HalfCheetah`,
            `100%` `AdroitHandDoor`, and stable `500k` `Humanoid`.
          - Escapes `1`-step Bellman immediately (`80-92%` multi-step weight) whenever multi-step interaction discovers a
            positive breakthrough (`Y_n > Y_1 -> pos_lag_sq`) or a recent low-noise multi-step crash (`alive == 0`), while
            rejecting historical terminal crashes (`alive == 0, is_old == 1`) with ZERO false drop penalty on `alive == 1`
            delayed-reward segments (`Hopper-Delayed50`).
        """
        inv_s = 1.0 / s_reg
        y_1 = y_all[:, 0:1]
        neg_drop = F.relu(y_1 - y_all) * inv_s

        steps_m1 = torch.clamp(steps_vec - 1.0, min=0.0)
        gamma2n = gamma ** (2.0 * steps_vec)
        var_acc = 1.0 - (gamma ** (2.0 * steps_m1))
        is_old_vec = is_old_col * (steps_vec > 1.5).to(y_all.dtype)

        raw_sig_z = torch.sqrt(raw_var_z + (0.04 * s_reg).pow(2))
        sigma_z = (torch.minimum(raw_sig_z, s_reg) if cap_sigma_z else raw_sig_z).unsqueeze(-1)
        sigma_delta = sigma_z * torch.sqrt(torch.clamp(var_acc, min=0.0))
        z_pos = (y_all - y_1) / (sigma_delta + 0.04 * s_reg + 1e-6)

        trust_vec = torch.exp(-0.20 * ex_dev_vec - 0.08 * raw_dev_vec - 0.25 * is_old_vec * var_acc)
        trusted_gain = trust_vec * F.relu(y_all - y_1 - 0.15 * sigma_delta)
        trusted_y = y_1 + trusted_gain
        y_best = trusted_y.max(dim=-1, keepdim=True).values
        pos_lag_sq = torch.clamp(((y_best - trusted_y) * inv_s).pow(2), max=1.60)

        nonbreak_gate = 0.20 + 0.80 * torch.sigmoid(2.0 * (1.0 - z_pos))
        off_traj_var = nonbreak_gate * (0.16 * raw_dev_vec + 0.30 * is_old_vec * var_acc)
        boot_err = gamma2n * alive_vec * sig_boot_sq.unsqueeze(-1) + 0.20 * var_acc + off_traj_var

        old_crash_err = (2.20 * is_old_vec * neg_drop * (1.0 + neg_drop)) if use_crash_asym else 0.0
        crash_subopt = 2.20 * neg_drop * raw_dev_vec + old_crash_err
        alive_subopt = torch.clamp(
            2.20 * neg_drop * (0.15 + 0.45 * raw_dev_vec + 0.35 * ex_dev_vec), max=3.50
        )
        subopt_err = torch.where(alive_vec > 0.5, alive_subopt, crash_subopt)

        inv_err = 1.0 / (boot_err + subopt_err + pos_lag_sq + 0.04)
        return inv_err / torch.sum(inv_err, dim=-1, keepdim=True)

    def scalefree_goldilocks_weights(
        self,
        sig_boot_sq: torch.Tensor,
        raw_var_z: torch.Tensor,
        y_all: torch.Tensor,
        raw_dev_vec: torch.Tensor,
        ex_dev_vec: torch.Tensor,
        is_old_col: torch.Tensor,
        alive_vec: torch.Tensor,
        steps_vec: torch.Tensor,
        gamma: float,
        s_reg: torch.Tensor,
        use_crash_asym: bool = True,
        paramfree_eps: bool = False,
    ) -> torch.Tensor:
        """
        Goldilocks Balanced Multi-Horizon Breakthrough Precision (`v7_pmcc_final`):
          - ZERO action-shift penalties (`0` `||a_today - a_old||`), ZERO clock timers, ZERO `pol_arc`, ZERO `{1,5,20,50}`.
          - Preserves `~38-42%` long-horizon (`n_high + L_rem`) credit on flat sparse/floor plateaus (`Humanoid-Walk 3/3`,
            `CartPole-Sparse 786`, `Drawer-Open 100%`) and `~65-82%` long-horizon credit on breakthroughs (`Walker2d 5339+`,
            `Hopper-Delayed50 1876+`, `MW-Peg-Insert 4356+`), while shifting stale historical non-breakthroughs smoothly
            to `[0.45-0.50, 0.31, 0.14, 0.05]` (`AdroitHandDoor 100%`, stable `500k` `Humanoid`) and rejecting historical
            terminal crashes (`alive == 0, is_old == 1`) with `0` false drop penalty on `alive == 1`.
        """
        inv_s = 1.0 / s_reg
        y_1 = y_all[:, 0:1]
        neg_drop = F.relu(y_1 - y_all) * inv_s

        steps_m1 = torch.clamp(steps_vec - 1.0, min=0.0)
        gamma2n = gamma ** (2.0 * steps_vec)
        var_acc = 1.0 - (gamma ** (2.0 * steps_m1))
        is_old_vec = is_old_col * (steps_vec > 1.5).to(y_all.dtype)

        raw_sig_z = torch.sqrt(raw_var_z + (0.04 * s_reg).pow(2))
        sigma_z = (torch.minimum(raw_sig_z, s_reg) if cap_sigma_z else raw_sig_z).unsqueeze(-1)
        sigma_delta = sigma_z * torch.sqrt(torch.clamp(var_acc, min=0.0))
        z_pos = (y_all - y_1) / (sigma_delta + 0.04 * s_reg + 1e-6)

        trust_vec = torch.exp(-0.20 * ex_dev_vec - 0.15 * is_old_vec * var_acc)
        trusted_gain = trust_vec * F.relu(y_all - y_1 - 0.15 * sigma_delta)
        trusted_y = y_1 + trusted_gain
        y_best = trusted_y.max(dim=-1, keepdim=True).values
        pos_lag_sq = torch.clamp(((y_best - trusted_y) * inv_s).pow(2), max=1.60)

        nonbreak_gate = 0.20 + 0.80 * torch.sigmoid(2.0 * (1.0 - z_pos))
        off_traj_var = nonbreak_gate * (0.06 * raw_dev_vec + 0.16 * is_old_vec * var_acc)
        boot_err = gamma2n * alive_vec * sig_boot_sq.unsqueeze(-1) + 0.18 * var_acc + off_traj_var

        old_crash_err = (2.20 * is_old_vec * neg_drop * (1.0 + neg_drop)) if use_crash_asym else 0.0
        crash_subopt = 2.20 * neg_drop * raw_dev_vec + old_crash_err
        alive_subopt = torch.clamp(
            2.20 * neg_drop * (0.15 + 0.45 * raw_dev_vec + 0.35 * ex_dev_vec), max=3.50
        )
        subopt_err = torch.where(alive_vec > 0.5, alive_subopt, crash_subopt)

        eps_reg = (1.0 / float(max(self.num_bins, 1))) if paramfree_eps else 0.08
        inv_err = 1.0 / (boot_err + subopt_err + pos_lag_sq + eps_reg)
        return inv_err / torch.sum(inv_err, dim=-1, keepdim=True)

    def scalefree_principled_weights(
        self,
        sig_boot_sq_vec: torch.Tensor,
        raw_var_z: torch.Tensor,
        y_all: torch.Tensor,
        raw_dev_vec: torch.Tensor,
        ex_dev_vec: torch.Tensor,
        is_old_col: torch.Tensor,
        alive_vec: torch.Tensor,
        steps_vec: torch.Tensor,
        gamma: float,
        s_reg: torch.Tensor,
        use_dev_credit_hygiene: bool = False,
        use_anti_ratchet: bool = False,
        cap_sigma_z: bool = False,
        use_retrace_trunc: bool = False,
        use_unbiased_retrace: bool = False,
        use_stage_local: bool = False,
        use_clean_retrace: bool = False,
        d_pol_ext: Optional[torch.Tensor] = None,
        return_y_best: bool = False,
    ) -> Any:
        """
        Bayes-Optimal Target-Epistemic Multi-Horizon Precision (`m1_opt_averaging` / `v15_apex`):
          - `sig_boot_sq_vec` (`[B, 4]`): evaluated at the actual bootstrap target states `s_{t+h}` rather than
            bimodal source `(s_t, a_t)`, preventing sharp bimodal bottleneck transitions (`AdroitHandDoor`, `StackCube`)
            from falsely penalizing `1`-step Bellman `Y_1`.
          - When `use_anti_ratchet=True` (`v15`): eliminates the one-way self-sealing overestimation ratchet on
            non-terminating `alive == 1` multi-stage tasks (`AdroitHandDoor`, `Unitree G1 PlaceApple`, `PegInsertSide`)
            by bounding upward 1-episode lag `pos_lag_sq <= 1.60` and linear downward `alive_subopt <= 3.50` so real
            disconfirming multi-step rollouts continuously ground `Q(s, a)` back to reality.
        """
        inv_s = 1.0 / s_reg
        y_1 = y_all[:, 0:1]
        neg_drop = F.relu(y_1 - y_all) * inv_s

        steps_m1 = torch.clamp(steps_vec - 1.0, min=0.0)
        gamma2n = gamma ** (2.0 * steps_vec)
        var_acc = 1.0 - (gamma ** (2.0 * steps_m1))
        is_old_vec = is_old_col * (steps_vec > 1.5).to(y_all.dtype)
        off_drift_vec = (is_old_vec + d_pol_ext) if (use_retrace_trunc and d_pol_ext is not None) else is_old_vec

        if use_clean_retrace:
            c0_ret = torch.clamp(0.48 + 0.35 * sig_boot_sq_vec[:, 0:1], 0.48, 0.80)
            c_trace = (
                c0_ret
                * (0.965 ** steps_m1[:, 1:])
                * torch.exp(
                    -0.15 * raw_dev_vec[:, 1:]
                    - 0.35 * ex_dev_vec[:, 1:]
                    - 3.00 * off_drift_vec[:, 1:] * var_acc[:, 1:]
                )
            )
            c1 = torch.clamp(c_trace[:, 0:1], 0.0, 0.92)
            c2 = torch.minimum(c1, c_trace[:, 1:2])
            c3 = torch.minimum(c2, c_trace[:, 2:3])
            w_out = torch.cat([1.0 - c1, c1 - c2, c2 - c3, c3], dim=1)
            if return_y_best:
                return w_out, y_1.squeeze(-1)
            return w_out

        if use_stage_local:
            retrace_c = torch.exp(-0.18 * raw_dev_vec - 0.25 * ex_dev_vec - 1.20 * off_drift_vec * var_acc)
            sigma_z = (0.25 * s_reg).unsqueeze(-1)
            sigma_delta = sigma_z * torch.sqrt(torch.clamp(var_acc, min=0.0))
            up_sq = torch.clamp((F.relu(y_all - y_1 - 0.15 * sigma_delta) * inv_s).pow(2), max=1.60)
            dn_sq = alive_vec * torch.clamp((F.relu(y_1 - y_all - 0.15 * sigma_delta) * inv_s).pow(2), max=1.60)
            w_up = retrace_c * up_sq
            w_dn = retrace_c * dn_sq
            pos_lag_sq = (w_up.max(dim=-1, keepdim=True).values - w_up) + (w_dn.max(dim=-1, keepdim=True).values - w_dn)
            y_best = y_1 + (retrace_c * F.relu(y_all - y_1 - 0.15 * sigma_delta)).max(dim=-1, keepdim=True).values

            off_traj_var = 0.20 * raw_dev_vec + 0.25 * ex_dev_vec + 1.00 * off_drift_vec * var_acc
            boot_err = gamma2n * alive_vec * sig_boot_sq_vec + 0.18 * var_acc + off_traj_var

            crash_subopt = 2.20 * neg_drop * raw_dev_vec + 2.20 * off_drift_vec * neg_drop * (1.0 + neg_drop)
            alive_subopt = torch.clamp(1.20 * off_drift_vec * neg_drop, max=3.50)
            subopt_err = torch.where(alive_vec > 0.5, alive_subopt, crash_subopt)
            eps_reg = 4.0 / float(max(self.num_bins, 1))

            inv_err = 1.0 / (boot_err + subopt_err + pos_lag_sq + eps_reg)
            w_out = inv_err / torch.sum(inv_err, dim=-1, keepdim=True)
            if return_y_best:
                return w_out, y_best.squeeze(-1)
            return w_out

        if use_unbiased_retrace:
            retrace_c = torch.exp(-0.15 * raw_dev_vec - 0.25 * ex_dev_vec - 1.20 * off_drift_vec * var_acc)
            sigma_z = (0.25 * s_reg).unsqueeze(-1)
            sigma_delta = sigma_z * torch.sqrt(torch.clamp(var_acc, min=0.0))
            z_up = torch.clamp(F.relu(y_all - y_1 - 0.15 * sigma_delta) * inv_s, max=1.25)
            z_dn = alive_vec * torch.clamp(F.relu(y_1 - y_all - 0.15 * sigma_delta) * inv_s, max=1.25)
            z_signed = retrace_c * (z_up - z_dn)
            z_best_up = z_signed.max(dim=-1, keepdim=True).values
            z_best_dn = z_signed.min(dim=-1, keepdim=True).values
            pos_lag_sq = (z_best_up - z_signed).pow(2) + (z_signed - z_best_dn).pow(2)
            y_best = y_1 + s_reg * z_best_up

            off_traj_var = 0.20 * raw_dev_vec + 0.25 * ex_dev_vec + 1.00 * off_drift_vec * var_acc
            boot_err = gamma2n * alive_vec * sig_boot_sq_vec + 0.18 * var_acc + off_traj_var

            crash_subopt = 2.20 * neg_drop * raw_dev_vec + 2.20 * off_drift_vec * neg_drop * (1.0 + neg_drop)
            alive_subopt = torch.clamp(1.20 * off_drift_vec * neg_drop, max=3.50)
            subopt_err = torch.where(alive_vec > 0.5, alive_subopt, crash_subopt)
            eps_reg = 4.0 / float(max(self.num_bins, 1))

            inv_err = 1.0 / (boot_err + subopt_err + pos_lag_sq + eps_reg)
            w_out = inv_err / torch.sum(inv_err, dim=-1, keepdim=True)
            if return_y_best:
                return w_out, y_best.squeeze(-1)
            return w_out

        if use_retrace_trunc:
            sigma_z = (0.25 * s_reg).unsqueeze(-1)
        else:
            raw_sig_z = torch.sqrt(raw_var_z + (0.04 * s_reg).pow(2))
            sigma_z = (torch.minimum(raw_sig_z, s_reg) if cap_sigma_z else raw_sig_z).unsqueeze(-1)
        sigma_delta = sigma_z * torch.sqrt(torch.clamp(var_acc, min=0.0))
        z_pos = (y_all - y_1) / (sigma_delta + 0.04 * s_reg + 1e-6)

        if use_retrace_trunc:
            trust_vec = torch.exp(-0.20 * ex_dev_vec - 0.08 * raw_dev_vec - 0.35 * off_drift_vec * var_acc)
        elif use_dev_credit_hygiene:
            trust_vec = torch.exp(-0.20 * ex_dev_vec - 0.08 * raw_dev_vec - 0.25 * is_old_vec * var_acc)
        else:
            trust_vec = torch.exp(-0.20 * ex_dev_vec - 0.15 * is_old_vec * var_acc)
        trusted_gain = trust_vec * F.relu(y_all - y_1 - 0.15 * sigma_delta)
        trusted_y = y_1 + trusted_gain
        y_best = trusted_y.max(dim=-1, keepdim=True).values
        lag_cap = 1.60 if use_anti_ratchet else 1e4
        pos_lag_sq = torch.clamp(((y_best - trusted_y) * inv_s).pow(2), max=lag_cap)

        nonbreak_gate = 0.20 + 0.80 * torch.sigmoid(2.0 * (1.0 - z_pos))
        if use_retrace_trunc:
            off_traj_var = nonbreak_gate * (0.16 * raw_dev_vec + 0.65 * off_drift_vec * var_acc)
        elif use_dev_credit_hygiene:
            off_traj_var = nonbreak_gate * (0.16 * raw_dev_vec + 0.30 * is_old_vec * var_acc)
        else:
            off_traj_var = nonbreak_gate * (0.06 * raw_dev_vec + 0.16 * is_old_vec * var_acc)
        boot_err = gamma2n * alive_vec * sig_boot_sq_vec + 0.18 * var_acc + off_traj_var

        old_crash_err = 2.20 * off_drift_vec * neg_drop * (1.0 + neg_drop)
        if use_anti_ratchet:
            crash_subopt = 2.20 * neg_drop * raw_dev_vec + old_crash_err
            old_alive_drop = (0.80 * off_drift_vec * neg_drop) if use_retrace_trunc else 0.0
            alive_subopt = torch.clamp(
                2.20 * neg_drop * (0.15 + 0.45 * raw_dev_vec + 0.35 * ex_dev_vec) + old_alive_drop, max=3.50
            )
            eps_reg = 4.0 / float(max(self.num_bins, 1))
        else:
            crash_subopt = torch.clamp(2.20 * neg_drop * raw_dev_vec * (1.0 + 0.5 * neg_drop) + old_crash_err, max=1e4)
            alive_subopt = torch.clamp(
                2.20 * neg_drop * (0.15 + (0.45 * raw_dev_vec + 0.35 * ex_dev_vec) * (1.0 + 0.5 * neg_drop)), max=1e4
            )
            eps_reg = 1.0 / float(max(self.num_bins, 1))
        subopt_err = torch.where(alive_vec > 0.5, alive_subopt, crash_subopt)

        inv_err = 1.0 / (boot_err + subopt_err + pos_lag_sq + eps_reg)
        w_out = inv_err / torch.sum(inv_err, dim=-1, keepdim=True)
        if return_y_best:
            return w_out, y_best.squeeze(-1)
        return w_out


# =============================================================================
# Fast TorchJIT CPU Evaluator (`1.86e-8` Exact Train-Test Parity, `0` Sys2 Overhead)
# =============================================================================


class FastCPUPMCCCleanEvalActor(EvalActor):
    def __init__(
        self,
        enc_targ: CleanStationarySplitEncoder,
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
            def __init__(self, e: CleanStationarySplitEncoder, a: LocallyLinearSimBaActor):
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


# =============================================================================
# Training Loop (`PMCC-Clean` 4-Arm Causal Isolation)
# =============================================================================


def tanh_gaussian_logp_and_mahal(
    a_clamped: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    a_safe = torch.clamp(a_clamped, -0.999999, 0.999999)
    u = 0.5 * (torch.log1p(a_safe) - torch.log1p(-a_safe))
    std = log_std.exp()
    z = (u - mean) / (std + 1e-8)
    mahal = 0.5 * z.pow(2).mean(dim=-1)
    log_prob_u = -0.5 * (z.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
    log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
    return (log_prob_u - log_det_jac).mean(dim=-1), mahal


def sample_scalefree_batch(
    buf: AMHCTrajectoryBuffer,
    batch_size: int,
    W: int,
    K_phys: int,
    gamma_pows_ep: torch.Tensor,
    offs_ep: torch.Tensor,
    recent_frac: float = 0.60,
    born_travel_buf: Optional[torch.Tensor] = None,
    cum_pol_travel: Optional[torch.Tensor] = None,
    horizon_cap: Optional[int] = None,
    quartet: bool = False,
    log_pol_arc: bool = False,
    det_act_buf: Optional[torch.Tensor] = None,
    is_warm_buf: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """
    Scale-Free Unbounded `{1, n_i ~ LogUniform(2, L_i), L_i (Episode-End)}` Trajectory Sampler:
      - Zero hardcoded horizon integers (`{5, 20, 50}` completely eliminated).
      - 100% static tensor shapes (`[B, 1000]` prefix sum) -> CUDAGraph-safe & O(1) per anchor!
    """
    B = int(batch_size)
    B_rec = int(round(B * recent_frac))
    B_uni = B - B_rec
    max_scan = int(offs_ep.shape[0])

    env_idx = torch.clamp(
        (torch.rand((B,), dtype=torch.float64, device=buf.device) * float(buf.num_envs)).long(),
        0,
        buf.num_envs - 1,
    )
    t_uni = torch.minimum(
        (torch.rand((B_uni,), dtype=torch.float64, device=buf.device) * buf.ptr_f64_gpu).long(),
        buf.max_ptr_gpu,
    )
    t_rec = torch.minimum(
        (buf.rec_lo_f64_gpu + torch.rand((B_rec,), dtype=torch.float64, device=buf.device) * buf.rec_span_f64_gpu).long(),
        buf.max_ptr_gpu,
    )
    t_idx = torch.cat([t_uni, t_rec], dim=0)
    age_env_steps = torch.clamp(buf.ptr_f32_gpu - t_idx.float(), min=0.0) * float(buf.num_envs)
    is_old = (t_idx.to(torch.float64) < buf.rec_lo_f64_gpu).to(torch.float32).unsqueeze(-1)

    s = buf.ep_start[env_idx, t_idx]
    e = torch.minimum(buf.ep_end[env_idx, t_idx], buf.max_ptr_gpu)

    offs_hist = buf._get_arange(-(W - 1), 1)
    obs_hist = buf.obs[env_idx[:, None], torch.maximum(t_idx[:, None] + offs_hist[None, :], s[:, None])]
    offs_fut = buf._get_arange(0, K_phys)
    q_fut_raw = t_idx[:, None] + offs_fut[None, :]
    valid_phys = (q_fut_raw <= e[:, None]).float()
    q_fut = torch.minimum(q_fut_raw, e[:, None])
    seq_obs = torch.cat([obs_hist, buf.next_obs[env_idx[:, None], q_fut]], dim=1)

    offs_act = buf._get_arange(-(W - 1), K_phys)
    q_act_raw = t_idx[:, None] + offs_act[None, :]
    act_valid = (q_act_raw >= s[:, None]) & (q_act_raw <= e[:, None])
    seq_act = torch.where(
        act_valid.unsqueeze(-1),
        buf.act[env_idx[:, None], torch.clamp(q_act_raw, s[:, None], e[:, None])],
        buf.zero_act,
    )

    fut_rew = torch.where(valid_phys > 0.5, buf.rew[env_idx[:, None], q_fut], 0.0)
    fut_term = torch.where(valid_phys > 0.5, buf.term[env_idx[:, None], q_fut], 0.0)

    eff_cap = min(max_scan, int(horizon_cap)) if horizon_cap is not None else max_scan
    L_rem = torch.clamp(e - t_idx + 1, min=1, max=eff_cap)
    log_lo = math.log(2.0)
    log_hi = torch.log(torch.clamp(L_rem.float(), min=2.0))
    n_end = L_rem
    if quartet:
        # 2-stratum log-partition of [2, L_rem] around geometric midpoint sqrt(2 * L_rem) + exact boundaries {1, L_rem}
        log_mid = 0.5 * (log_lo + log_hi)
        u1 = torch.rand((B,), dtype=torch.float32, device=buf.device)
        u2 = torch.rand((B,), dtype=torch.float32, device=buf.device)
        n_low = torch.minimum(torch.clamp(torch.exp(log_lo + u1 * (log_mid - log_lo)).floor().long(), min=1), L_rem)
        n_high = torch.minimum(torch.clamp(torch.exp(log_mid + u2 * (log_hi - log_mid)).floor().long(), min=1), L_rem)
    else:
        u_r = torch.rand((B,), dtype=torch.float32, device=buf.device)
        n_mid = torch.minimum(torch.clamp(torch.exp(log_lo + u_r * (log_hi - log_lo)).floor().long(), min=1), L_rem)

    q_ep_raw = t_idx[:, None] + offs_ep[None, :]
    valid_ep = q_ep_raw <= e[:, None]
    q_ep = torch.minimum(q_ep_raw, e[:, None])
    rews_ep = torch.where(valid_ep, buf.rew[env_idx[:, None], q_ep], 0.0) * gamma_pows_ep[:max_scan][None, :]
    devs_ep = torch.where(valid_ep, buf.expl_dev[env_idx[:, None], q_ep], 0.0)
    csum_r = torch.cumsum(rews_ep, dim=1)
    csum_d = torch.cumsum(devs_ep, dim=1) - devs_ep[:, 0:1]

    def _pack_anchor(n_steps: torch.Tensor) -> Dict[str, torch.Tensor]:
        idx = n_steps - 1
        r_sum = csum_r.gather(1, idx.unsqueeze(1)).squeeze(1)
        d_sum = csum_d.gather(1, idx.unsqueeze(1)).squeeze(1)
        last_q = t_idx + idx
        alive_a = 1.0 - buf.term[env_idx, last_q]
        disc_a = gamma_pows_ep[n_steps] * alive_a
        bobs_a, bact_a = buf._extract_after_window(env_idx, last_q, s, W)
        return {
            "r": r_sum,
            "disc": disc_a,
            "alive": alive_a,
            "dev": d_sum,
            "bobs": bobs_a,
            "bact": bact_a,
        }

    h_end = _pack_anchor(n_end)
    if born_travel_buf is not None and cum_pol_travel is not None:
        raw_arc = torch.clamp(cum_pol_travel - born_travel_buf[env_idx, t_idx], min=0.0)
        pol_arc = torch.log1p(raw_arc) if log_pol_arc else (3.0 * raw_arc)
    else:
        pol_arc = torch.zeros((B,), dtype=torch.float32, device=buf.device)

    out_batch: Dict[str, Any] = {
        "seq_obs": seq_obs,
        "seq_act": seq_act,
        "age_env_steps": age_env_steps,
        "is_old": is_old,
        "pol_arc": pol_arc,
        "valid_phys": valid_phys,
        "fut_rew": fut_rew,
        "fut_term": fut_term,
        "r_1": fut_rew[:, 0],
        "disc_1": buf.gamma * (1.0 - fut_term[:, 0]),
        "alive_1": 1.0 - fut_term[:, 0],
        "h_end": h_end,
    }
    if quartet:
        out_batch["h_low"] = _pack_anchor(n_low)
        out_batch["h_high"] = _pack_anchor(n_high)
        out_batch["steps_vec"] = torch.stack([torch.ones_like(n_end), n_low, n_high, n_end], dim=1).float()
        q_c1 = t_idx + 1
        q_clow = t_idx + n_low
        q_chigh = t_idx + n_high
        out_batch["v_c1"] = (q_c1 <= e).float()
        out_batch["v_clow"] = (q_clow <= e).float()
        out_batch["v_chigh"] = (q_chigh <= e).float()
        out_batch["a_c1"] = buf.act[env_idx, torch.minimum(q_c1, e)]
        out_batch["a_clow"] = buf.act[env_idx, torch.minimum(q_clow, e)]
        out_batch["a_chigh"] = buf.act[env_idx, torch.minimum(q_chigh, e)]
        out_batch["e_c1"] = buf.expl_dev[env_idx, torch.minimum(q_c1, e)]
        out_batch["e_clow"] = buf.expl_dev[env_idx, torch.minimum(q_clow, e)]
        out_batch["e_chigh"] = buf.expl_dev[env_idx, torch.minimum(q_chigh, e)]
        if det_act_buf is not None and is_warm_buf is not None:
            qc1_m = torch.minimum(q_c1, e)
            qcl_m = torch.minimum(q_clow, e)
            qch_m = torch.minimum(q_chigh, e)
            out_batch["det_c1"] = det_act_buf[env_idx, qc1_m]
            out_batch["det_clow"] = det_act_buf[env_idx, qcl_m]
            out_batch["det_chigh"] = det_act_buf[env_idx, qch_m]
            out_batch["wrm_c1"] = is_warm_buf[env_idx, qc1_m]
            out_batch["wrm_clow"] = is_warm_buf[env_idx, qcl_m]
            out_batch["wrm_chigh"] = is_warm_buf[env_idx, qch_m]
    else:
        out_batch["h_mid"] = _pack_anchor(n_mid)
        out_batch["steps_vec"] = torch.stack([torch.ones_like(n_mid), n_mid, n_end], dim=1).float()
    return out_batch


def train_pmcc_clean(
    task_id: str,
    seed: int = 0,
    cfg: PMCCCleanConfig = PMCCCleanConfig(),
    max_steps_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_result: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
    batch_env: Optional[Any] = None,
) -> Dict[str, Any]:
    assert cfg.arm in VALID_CLEAN_ARMS, f"Unknown arm {cfg.arm}"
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

    eff_warmup = min(int(cfg.warmup_steps), max(320, budget_steps // 3))
    N_envs, W, B = int(cfg.num_envs), int(cfg.history_len), int(cfg.batch_size)
    M, K_phys = int(cfg.ensemble_size), int(cfg.phys_horizon)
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

    encoder = CleanStationarySplitEncoder(
        obs_dim,
        act_dim,
        pd_dim,
        phys_horizon=K_phys,
        use_sys_id=cfg.use_sys_id,
        icl_end2end_history=cfg.use_icl_end2end_history,
        use_mh_rep=cfg.use_mh_rep_grounding,
        use_inv_act=cfg.use_inv_act_grounding,
        sys_dim=cfg.sys_dim,
        mh_dim=cfg.mh_dim,
        hist_hidden=cfg.hist_hidden_dim,
        enc_hidden=cfg.enc_hidden_dim,
        dyn_hidden=cfg.dyn_hidden_dim,
        ensemble_size=M,
        num_blocks=cfg.num_blocks,
        num_bins=cfg.num_bins,
        sys_stem_grad_scale=(
            1.0
            if (
                not cfg._is_v7_family
                or cfg.arm
                in (
                    "z7_no_stem_damp",
                    "v14_clean_enc",
                    "v15_clean_enc",
                    "v16_clean_enc",
                    "v17_clean_enc",
                    "v18_clean_enc",
                    "v19_clean_enc",
                    "v20_clean_enc",
                    "v21_clean_enc",
                    "v22_clean_enc",
                )
            )
            else (0.0 if (cfg.arm in ("z8_detach_sys_stem", "v8_pmcc_paramfree") or cfg._is_v9_family) else 0.25)
        ),
    ).to(device)
    enc_targ = copy.deepcopy(encoder).to(device).requires_grad_(False)
    s_dim = encoder.ctrl_dim

    critic = CleanMultiHorizonCritic(s_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.num_bins).to(device)
    critic_targ = copy.deepcopy(critic).to(device).requires_grad_(False)

    actor = LocallyLinearSimBaActor(
        s_dim, pd_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.log_std_min, cfg.log_std_max
    ).to(device)
    actor_ema = copy.deepcopy(actor).to(device).requires_grad_(False)
    actor_polyak = copy.deepcopy(actor).to(device).requires_grad_(False) if cfg.use_passive_polyak_eval else None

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
        + (list(encoder.sys_accel_head.parameters()) if encoder.sys_accel_head is not None else [])
        + list(encoder.enc_trunk.parameters())
        + list(encoder.enc_proj.parameters())
    )
    stem_ids = {id(p) for p in stem_params}
    head_enc_params = [p for p in encoder.parameters() if id(p) not in stem_ids]
    all_enc_params = stem_params + head_enc_params
    crit_params = list(critic.parameters())
    actor_params = list(actor.parameters())
    frozen_for_actor = (
        all_enc_params
        + crit_params
        + list(critic_targ.parameters())
        + list(actor_ema.parameters())
        + (list(actor_polyak.parameters()) if actor_polyak is not None else [])
    )

    actual_utd = float(cfg.iters_per_update) / float(max(cfg.update_every_env_steps, 1))
    utd_mult = max(1.0, actual_utd / 0.125) if cfg.use_utd_invariant_scaling else 1.0
    alpha_lr = cfg.lr / utd_mult
    eff_tau = cfg.tau / math.sqrt(utd_mult)
    eff_actor_ema_tau = cfg.actor_ema_tau / math.sqrt(utd_mult)
    eff_ema_decay = 1.0 - (1.0 - 0.99) / utd_mult

    enc_opt = torch.optim.AdamW(
        [
            {"params": stem_params, "lr": cfg.lr * cfg.enc_lr_scale, "weight_decay": 1e-4},
            {"params": head_enc_params, "lr": cfg.lr, "weight_decay": 1e-4},
        ],
        capturable=use_graph,
        foreach=use_fe,
    )
    crit_opt = torch.optim.AdamW(crit_params, lr=cfg.lr, weight_decay=1e-4, capturable=use_graph, foreach=use_fe)
    actor_betas = (0.0, 0.999) if cfg.use_schedule_free_actor else (0.9, 0.999)
    actor_opt = torch.optim.AdamW(
        actor_params, lr=cfg.lr, betas=actor_betas, weight_decay=1e-5, capturable=use_graph, foreach=use_fe
    )
    alpha_opt = torch.optim.Adam([log_alpha], lr=alpha_lr, capturable=use_graph, foreach=use_fe)

    enc_p_t, enc_tp_t = tuple(encoder.parameters()), tuple(enc_targ.parameters())
    crit_p_t, crit_tp_t = tuple(critic.parameters()), tuple(critic_targ.parameters())
    actor_p_t, actor_ema_p_t = tuple(actor.parameters()), tuple(actor_ema.parameters())
    bounded_row_weights = (
        [
            (
                p,
                torch.clamp(2.5 * torch.linalg.vector_norm(p.detach(), dim=-1, keepdim=True), min=2.5),
            )
            for p in (all_enc_params + crit_params + actor_params)
            if p.ndim >= 2
        ]
        if cfg.use_bounded_row_norm
        else []
    )

    @torch.no_grad()
    def _apply_max_row_norm() -> None:
        for w, cap_rn in bounded_row_weights:
            rn = torch.linalg.vector_norm(w, dim=-1, keepdim=True)
            w.mul_(torch.clamp(cap_rn / (rn + 1e-8), max=1.0))
    actor_polyak_p_t = tuple(actor_polyak.parameters()) if actor_polyak is not None else ()
    actor_z_t = tuple(p.detach().clone() for p in actor_p_t) if cfg.use_schedule_free_actor else ()
    sf_step = torch.zeros((), dtype=torch.float32, device=device)
    sf_wsum = torch.zeros((), dtype=torch.float32, device=device)

    eff_recent_win = (
        max(188, (cfg.recent_window_per_env * 8 + N_envs - 1) // N_envs)
        if cfg.use_unbiased_retrace_bellman
        else cfg.recent_window_per_env
    )
    buffer = AMHCTrajectoryBuffer(
        N_envs, (budget_steps // N_envs) + 1024, obs_dim, act_dim, cfg.gamma, 50, eff_recent_win, device
    )
    gamma_horizon_cap: Optional[int] = (
        int(round(1.0 / max(1.0 - cfg.gamma, 1e-4))) if cfg.use_gamma_horizon_arc else None
    )
    max_ep_scan = min(1000, gamma_horizon_cap) if gamma_horizon_cap is not None else 1000
    gamma_pows_ep = cfg.gamma ** torch.arange(max_ep_scan + 2, dtype=torch.float32, device=device)
    offs_ep = torch.arange(0, max_ep_scan, dtype=torch.long, device=device)
    born_travel_buf = torch.zeros((N_envs, (budget_steps // N_envs) + 1024), dtype=torch.float32, device=device)
    cum_pol_travel = torch.zeros((), dtype=torch.float32, device=device)
    det_act_buf = (
        torch.zeros((N_envs, (budget_steps // N_envs) + 1024, act_dim), dtype=torch.float32, device=device)
        if cfg.use_stored_centerline
        else None
    )
    is_warm_buf = (
        torch.zeros((N_envs, (budget_steps // N_envs) + 1024), dtype=torch.float32, device=device)
        if cfg.use_stored_centerline
        else None
    )

    idx05, idx95 = max(0, int(0.05 * (B - 1))), min(B - 1, int(0.95 * (B - 1)))
    mid_idx = B // 2
    b_rec_cnt = int(round(B * cfg.recent_batch_frac))
    b_uni_cnt = B - b_rec_cnt
    is_uni_col = torch.cat(
        [
            torch.ones((b_uni_cnt, 1), dtype=torch.float32, device=device),
            torch.zeros((b_rec_cnt, 1), dtype=torch.float32, device=device),
        ],
        dim=0,
    )
    ret_scale_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    perc_scale_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    mad_2std_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    act_scale_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    q_fast_ema = torch.tensor(0.0, dtype=torch.float32, device=device)
    q_slow_ema = torch.tensor(0.0, dtype=torch.float32, device=device)
    ce_gn_fast_ema = torch.tensor(0.10, dtype=torch.float32, device=device)
    ce_gn_base_ema = torch.tensor(0.10, dtype=torch.float32, device=device)
    lp_init_done = torch.tensor(0.0, dtype=torch.float32, device=device)
    stag_rollout_ema = torch.tensor(0.0, dtype=torch.float32, device=device)
    dev_step_ema = torch.tensor(0.15, dtype=torch.float32, device=device)
    disagree_ema = torch.tensor(0.10, dtype=torch.float32, device=device)
    ema_decay = torch.tensor(0.0, dtype=torch.float32, device=device)
    diag_buf = torch.zeros((17,), dtype=torch.float32, device=device)

    def encode_targ_windows(b_obs: torch.Tensor, b_act_prev7: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        no8 = norm_obs_torch(b_obs)
        nd7 = norm_delta_torch(b_obs[:, 1:] - b_obs[:, :-1])
        s, z, _, _ = enc_targ.encode_window(no8, nd7, b_act_prev7)
        return s, z

    def eval_mve_rollout(
        z0_det: torch.Tensor,
        a0_in: torch.Tensor,
        a_prev1_in: torch.Tensor,
        norm_scale: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N_in = a0_in.shape[0]
        z0_ens = z0_det.unsqueeze(0).expand(M, -1, -1)
        a0_ens = a0_in.unsqueeze(0).expand(M, -1, -1)

        if K_phys == 1 or encoder.kin_decoder is None:
            z1, r0_log, c0_log = encoder.step_physics(z0_ens, a0_ens)
            r0, c0 = rew_dist.decode(r0_log), torch.sigmoid(c0_log)
            v1, vd1 = encoder.predict_v_ctrl_mean_and_diff(z1, val_dist)
            g_ens = r0 + cfg.gamma * c0 * v1
            vd_mean = (cfg.gamma * c0 * vd1).mean(dim=0)
            disagree = z1.var(dim=0, unbiased=False).mean(dim=-1)
        elif cfg.use_live_bptt_seq:
            # SuperMimic-style Live-Actor Multi-Step BPTT (`K_phys = 5`) + Per-Sample Median Action-Grad Capping
            z_k = z0_ens
            a_prev1_k = a_prev1_in.unsqueeze(0).expand(M, -1, -1)
            a_prev_exec = a0_ens
            cum_rew = torch.zeros((M, N_in), dtype=z0_det.dtype, device=z0_det.device)
            cum_disc = torch.ones((M, N_in), dtype=z0_det.dtype, device=z0_det.device)
            g_acc = torch.zeros((M, N_in), dtype=z0_det.dtype, device=z0_det.device)
            vd_acc = torch.zeros((M, N_in), dtype=z0_det.dtype, device=z0_det.device)
            dis_acc = torch.zeros((N_in,), dtype=z0_det.dtype, device=z0_det.device)
            w_sum = 0.0
            for k_step in range(K_phys):
                if k_step == 0:
                    z_in = z_k
                    a_k = median_clip_action_grad(a0_ens, 3.0)
                else:
                    z_in = scale_grad(z_k, 0.85)
                    kin_k = encoder.kin_decoder(z_in)
                    u_k = torch.cat([kin_k, a_prev_exec, a_prev1_k], dim=-1)
                    s_k_flat = torch.cat([u_k, encoder.c_align * z_in], dim=-1).reshape(M * N_in, -1)
                    mu_k, _ = actor(s_k_flat)
                    a_k = median_clip_action_grad(torch.tanh(mu_k).view(M, N_in, act_dim), 3.0)
                    a_prev1_k = a_prev_exec
                z_next_k, rk_log, ck_log = encoder.step_physics(z_in, a_k)
                rk, ck = rew_dist.decode(rk_log), torch.sigmoid(ck_log)
                cum_rew = cum_rew + cum_disc * rk
                cum_disc = cum_disc * (cfg.gamma * ck)
                vk, vdk = encoder.predict_v_ctrl_mean_and_diff(z_next_k, val_dist)
                wk = 0.90 ** k_step
                w_sum += wk
                g_acc = g_acc + wk * (cum_rew + cum_disc * vk)
                vd_acc = vd_acc + wk * (cum_disc * vdk)
                dis_acc = dis_acc + z_next_k.var(dim=0, unbiased=False).mean(dim=-1)
                a_prev_exec = a_k
                z_k = z_next_k
            g_ens = g_acc / w_sum
            vd_mean = (vd_acc / w_sum).mean(dim=0)
            disagree = dis_acc / float(K_phys)
        else:
            z1, r0_log, c0_log = encoder.step_physics(z0_ens, a0_ens)
            r0, c0 = rew_dist.decode(r0_log), torch.sigmoid(c0_log)
            v1, vd1 = encoder.predict_v_ctrl_mean_and_diff(z1, val_dist)
            g1 = r0 + cfg.gamma * c0 * v1
            ap1_ens = a_prev1_in.unsqueeze(0).expand(M, -1, -1)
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
            disagree = (
                z1.var(dim=0, unbiased=False).mean(dim=-1)
                + z2.var(dim=0, unbiased=False).mean(dim=-1)
                + z3.var(dim=0, unbiased=False).mean(dim=-1)
            ) / 3.0

        if cfg.use_oac_return_units and N_in == 2 * B:
            g_unbiased = g_ens.mean(dim=0) + 0.375 * vd_mean
            g_ep_diff = ((g_ens[0] - g_ens[1]).abs() if M >= 2 else torch.zeros_like(g_unbiased)) + vd_mean
            q_phys_mean = torch.cat(
                [
                    g_unbiased[:B] + 0.375 * g_ep_diff[:B],
                    g_unbiased[B:] - 0.375 * g_ep_diff[B:],
                ],
                dim=0,
            )
        elif cfg._is_v4_family and M >= 2:
            q_phys_mean = 0.75 * torch.minimum(g_ens[0], g_ens[1]) + 0.25 * g_ens.mean(dim=0)
        else:
            q_phys_mean = g_ens.mean(dim=0)
        inv_s = 1.0 / torch.clamp(norm_scale, min=0.05)
        dyn_var = ((g_ens[0] - g_ens[1]) * inv_s).pow(2) if M >= 2 else torch.zeros_like(q_phys_mean)
        q_phys_var = dyn_var + (vd_mean * inv_s).pow(2) + (disagree / (encoder.sphere_radius ** 2))
        return q_phys_mean, q_phys_var, disagree

    def run_learner_cycle() -> None:
        for iter_i in range(cfg.iters_per_update):
            if cfg.use_scalefree_horizon:
                batch = sample_scalefree_batch(
                    buffer,
                    B,
                    W,
                    K_phys,
                    gamma_pows_ep,
                    offs_ep,
                    recent_frac=cfg.recent_batch_frac,
                    born_travel_buf=born_travel_buf if cfg.track_pol_arc else None,
                    cum_pol_travel=cum_pol_travel if cfg.track_pol_arc else None,
                    horizon_cap=gamma_horizon_cap,
                    quartet=cfg.use_scalefree_quartet,
                    log_pol_arc=cfg.use_scalefree_quartet,
                    det_act_buf=det_act_buf,
                    is_warm_buf=is_warm_buf,
                )
            else:
                batch = buffer.sample_batch(B, W, K_phys, recent_frac=cfg.recent_batch_frac)
                h5, h20, h50 = batch["h5"], batch["h20"], batch["h50"]
            seq_obs, seq_act = batch["seq_obs"], batch["seq_act"]
            valid_phys, fut_rew, fut_term = batch["valid_phys"], batch["fut_rew"], batch["fut_term"]

            norm_seq_o = norm_obs_torch(seq_obs)
            norm_seq_d = norm_delta_torch(seq_obs[:, 1:] - seq_obs[:, :-1])
            o_0, d_0 = norm_seq_o[:, W - 1], norm_seq_d[:, W - 2]
            a_prev1_0, a_prev2_0, a_0 = seq_act[:, W - 2], seq_act[:, W - 3], seq_act[:, W - 1]
            u_0 = torch.cat([o_0, d_0, a_prev1_0, a_prev2_0], dim=-1)

            h_hist_seq_on = encoder.encode_history_seq(norm_seq_d, seq_act)
            z_0_on, c_0_on, zm_0_on = encoder.encode_z_from_u_and_hist(u_0, h_hist_seq_on[:, 0])

            with torch.no_grad():
                if cfg.use_clean_retrace_frontier:
                    s_raw_0 = torch.minimum(perc_scale_ema, 2.5 * mad_2std_ema)
                    s_base = torch.sqrt(s_raw_0.pow(2) + 1.0)
                elif cfg.use_stage_local_lp:
                    s_raw_0 = torch.minimum(ret_scale_ema, 2.0 * mad_2std_ema)
                    s_base = torch.sqrt(s_raw_0.pow(2) + 1.0)
                elif cfg.use_regularized_scale:
                    s_raw_0 = torch.minimum(ret_scale_ema, 4.0 * mad_2std_ema)
                    s_base = torch.sqrt(s_raw_0.pow(2) + 1.0)
                elif cfg.clean_credit_and_scale:
                    s_base = torch.clamp(mad_2std_ema, min=0.05)
                elif cfg.use_timerfree_general:
                    # Batch-uniform outlier-capped scale: identical to `ret_scale_ema` on unimodal tasks,
                    # caps bimodal <10% cliff spikes so 90% pre-cliff states never lose 1st-order gradients!
                    s_base = torch.clamp(torch.minimum(ret_scale_ema, 4.0 * mad_2std_ema), min=0.05)
                else:
                    s_base = torch.clamp(ret_scale_ema, min=0.05)

                h_hist_seq_targ = enc_targ.encode_history_seq(norm_seq_d, seq_act)
                z_0_targ, _, _ = enc_targ.encode_z_from_u_and_hist(u_0, h_hist_seq_targ[:, 0])
                s_0_ctrl = enc_targ.build_ctrl_state(u_0, z_0_targ)

                o_fut = norm_seq_o[:, W : W + K_phys]
                d_fut = norm_seq_d[:, W - 1 : W - 1 + K_phys]
                u_fut = torch.cat(
                    [o_fut, d_fut, seq_act[:, W - 1 : W - 1 + K_phys], seq_act[:, W - 2 : W - 2 + K_phys]], dim=-1
                )
                z_fut_targ, _, _ = enc_targ.encode_z_from_u_and_hist(u_fut, h_hist_seq_targ[:, 1:])

                s_boot_1 = enc_targ.build_ctrl_state(u_fut[:, 0], z_fut_targ[:, 0])
                y_traj_best_opt: Optional[torch.Tensor] = None
                if cfg.use_scalefree_horizon:
                    h_end, steps_vec = batch["h_end"], batch["steps_vec"]
                    age_norm = batch["age_env_steps"] / 30_000.0
                    if cfg.use_scalefree_quartet:
                        h_low, h_high = batch["h_low"], batch["h_high"]
                        s_boot_rest, _ = encode_targ_windows(
                            torch.cat([h_low["bobs"], h_high["bobs"], h_end["bobs"]], dim=0),
                            torch.cat([h_low["bact"], h_high["bact"], h_end["bact"]], dim=0),
                        )
                        s_boot_all = torch.cat([s_boot_1, s_boot_rest], dim=0)
                        ab_st, ab_det, _, lstd_boot = actor_ema.sample_with_centerline(s_boot_all)
                        ev_boot = critic_targ.evaluate(s_boot_all, ab_st, val_dist, s_base)
                        v_1, v_low, v_high, v_end = ev_boot["q_min"].chunk(4, dim=0)
                        bep1, bepl, beph, bepe = (ev_boot["q_max"] - ev_boot["q_min"]).pow(2).chunk(4, dim=0)
                        boot_ep_sq_vec = torch.stack([bep1, bepl, beph, bepe], dim=1)
                        tbv1, tbvl, tbvh, tbve = ev_boot["target_boot_var"].chunk(4, dim=0)
                        target_boot_var_vec = torch.stack([tbv1, tbvl, tbvh, tbve], dim=1)
                        bev1, bevl, bevh, beve = ev_boot["ens_var"].chunk(4, dim=0)
                        boot_ens_var_vec = torch.stack([bev1, bevl, bevh, beve], dim=1)
                        bdv1, bdvl, bdvh, bdve = ev_boot["dist_var"].chunk(4, dim=0)
                        boot_dist_var_vec = torch.stack([bdv1, bdvl, bdvh, bdve], dim=1)
                        y_1 = batch["r_1"] + batch["disc_1"] * v_1
                        y_low = h_low["r"] + h_low["disc"] * v_low
                        y_high = h_high["r"] + h_high["disc"] * v_high
                        y_end = h_end["r"] + h_end["disc"] * v_end
                        y_all = torch.stack([y_1, y_low, y_high, y_end], dim=1)
                        p_tgt_spec = val_dist.encode(y_all)
                        r_cum_vec = torch.stack([batch["r_1"], h_low["r"], h_high["r"], h_end["r"]], dim=1)
                        raw_dev_vec = torch.stack([torch.zeros_like(age_norm), h_low["dev"], h_high["dev"], h_end["dev"]], dim=1)
                        alive_vec = torch.stack([batch["alive_1"], h_low["alive"], h_high["alive"], h_end["alive"]], dim=1)
                    else:
                        h_mid = batch["h_mid"]
                        s_boot_rest, _ = encode_targ_windows(
                            torch.cat([h_mid["bobs"], h_end["bobs"]], dim=0),
                            torch.cat([h_mid["bact"], h_end["bact"]], dim=0),
                        )
                        s_boot_all = torch.cat([s_boot_1, s_boot_rest], dim=0)
                        ab_st, _, _, _ = actor_ema.sample_with_centerline(s_boot_all)
                        ev_boot = critic_targ.evaluate(s_boot_all, ab_st, val_dist, s_base)
                        v_1, v_mid, v_end = ev_boot["q_min"].chunk(3, dim=0)

                        y_1 = batch["r_1"] + batch["disc_1"] * v_1
                        y_mid = h_mid["r"] + h_mid["disc"] * v_mid
                        y_end = h_end["r"] + h_end["disc"] * v_end
                        y_all = torch.stack([y_1, y_mid, y_end], dim=1)
                        p_tgt_spec = val_dist.encode(y_all)
                        raw_dev_vec = torch.stack([torch.zeros_like(age_norm), h_mid["dev"], h_end["dev"]], dim=1)
                        alive_vec = torch.stack([batch["alive_1"], h_mid["alive"], h_end["alive"]], dim=1)
                else:
                    s_boot_rest, _ = encode_targ_windows(
                        torch.cat([h5["bobs"], h20["bobs"], h50["bobs"]], dim=0),
                        torch.cat([h5["bact"], h20["bact"], h50["bact"]], dim=0),
                    )
                    s_boot_all = torch.cat([s_boot_1, s_boot_rest], dim=0)
                    ab_st, _, _, _ = actor_ema.sample_with_centerline(s_boot_all)
                    ev_boot = critic_targ.evaluate(s_boot_all, ab_st, val_dist, s_base)
                    v_1, v_5, v_20, v_50 = ev_boot["q_min"].chunk(4, dim=0)

                    y_1 = batch["r_1"] + batch["disc_1"] * v_1
                    y_5 = h5["r"] + h5["disc"] * v_5
                    y_20 = h20["r"] + h20["disc"] * v_20
                    y_50 = h50["r"] + h50["disc"] * v_50
                    y_all = torch.stack([y_1, y_5, y_20, y_50], dim=1)
                    p_tgt_spec = val_dist.encode(y_all)

                    age_norm = batch["age_env_steps"] / 30_000.0
                    raw_dev_vec = torch.stack([torch.zeros_like(age_norm), h5["dev"], h20["dev"], h50["dev"]], dim=1)
                    alive_vec = torch.stack([batch["alive_1"], h5["alive"], h20["alive"], h50["alive"]], dim=1)

            # 1. Module 2 Update: Twin Distributional Critic
            ev_q0 = critic.evaluate(s_0_ctrl, a_0, val_dist, s_base)
            with torch.no_grad():
                raw_var_z_0 = ev_q0["raw_var_z"].detach()
                sigma_loc = torch.sqrt(raw_var_z_0 + mad_2std_ema.pow(2))

                y_traj_best_opt: Optional[torch.Tensor] = None
                if cfg.use_scalefree_horizon:
                    steps_m1 = torch.clamp(steps_vec - 1.0, min=0.0)
                    step_d_mid = (raw_dev_vec[:, 1] / torch.clamp(steps_m1[:, 1], min=1.0)).mean()
                    dev_step_ema.mul_(ema_decay).add_((1.0 - ema_decay) * step_d_mid)
                    mean_step_dev = raw_dev_vec / torch.clamp(steps_m1, min=1.0)
                    ex_dev_vec = torch.sqrt(steps_m1) * F.relu(mean_step_dev - 1.15 * dev_step_ema)
                    if cfg._is_v7_family:
                        if cfg.use_opt_horizon_averaging:
                            if cfg.use_retrace_bellman_precision:
                                # Pure twin-critic mean disagreement + modest 0.08 on-policy GAE prior (`0` bimodal Var(Z)!)
                                sig_boot_sq_vec = torch.clamp(0.80 * boot_ens_var_vec + 0.08, 0.08, 1.20)
                            elif cfg.use_pure_epistemic_boot:
                                sig_boot_sq_vec = torch.clamp(
                                    0.80 * boot_ens_var_vec + 0.04 * torch.clamp(boot_dist_var_vec, max=2.0),
                                    0.01,
                                    1.20,
                                )
                            else:
                                sig_boot_sq_vec = target_boot_var_vec / (target_boot_var_vec + mad_2std_ema.pow(2) + 1e-6)
                            sig_boot_sq = sig_boot_sq_vec[:, 0]
                        elif cfg.arm in ("z9_paramfree_boot_var", "v8_pmcc_paramfree") or cfg._is_v9_family:
                            sig_boot_sq = raw_var_z_0 / (sigma_loc.pow(2) + 1e-6)
                        elif cfg.arm == "z10_zero_boot_floor":
                            sig_boot_sq = torch.clamp(
                                0.05 * torch.clamp(ev_q0["dist_var"].detach(), max=2.0)
                                + 0.65 * ev_q0["ens_var"].detach(),
                                0.01,
                                1.20,
                            )
                        else:
                            sig_boot_sq = torch.clamp(
                                0.05 * torch.clamp(ev_q0["dist_var"].detach(), max=2.0)
                                + 0.65 * ev_q0["ens_var"].detach()
                                + 0.08,
                                0.08,
                                1.20,
                            )
                    elif cfg._is_v6_family:
                        sig_boot_sq = torch.clamp(
                            0.04 * torch.clamp(ev_q0["dist_var"].detach(), max=2.0) + 0.80 * ev_q0["ens_var"].detach(),
                            0.01,
                            1.20,
                        )
                    else:
                        sig_boot_sq = torch.clamp(
                            0.05 * torch.clamp(ev_q0["dist_var"].detach(), max=2.0)
                            + 0.60 * ev_q0["ens_var"].detach()
                            + 0.12,
                            0.12,
                            1.20,
                        )
                    if cfg._is_v7_family:
                        if cfg.arm == "z6_1step_bellman":
                            w_d = torch.zeros_like(y_all)
                            w_d[:, 0] = 1.0
                        elif cfg.use_opt_horizon_averaging:
                            d_pol_rt: Optional[torch.Tensor] = None
                            if cfg.use_retrace_bellman_precision:
                                det_3_rt = ab_det[: 3 * B]
                                a_st_3_rt = torch.cat([batch["a_c1"], batch["a_clow"], batch["a_chigh"]], dim=0)
                                e_now_3_rt = (a_st_3_rt - det_3_rt).pow(2).mean(dim=-1)
                                e_old_3_rt = torch.cat([batch["e_c1"], batch["e_clow"], batch["e_chigh"]], dim=0)
                                d_s1_rt, d_sl_rt, d_sh_rt = (
                                    2.0 * F.relu(torch.sqrt(e_now_3_rt + 1e-6) - torch.sqrt(e_old_3_rt + 1e-6) - 0.03)
                                ).chunk(3, dim=0)
                                w1_rt = batch["v_c1"]
                                wl_rt = batch["v_clow"] * (steps_vec[:, 2] > (steps_vec[:, 1] + 0.5)).float()
                                wh_rt = batch["v_chigh"] * (steps_vec[:, 3] > (steps_vec[:, 2] + 0.5)).float()
                                d_pol_rt = torch.stack(
                                    [
                                        torch.zeros_like(d_s1_rt),
                                        (steps_vec[:, 1] > 1.5).float() * w1_rt * d_s1_rt,
                                        (steps_vec[:, 2] > 1.5).float()
                                        * (w1_rt * d_s1_rt + wl_rt * d_sl_rt)
                                        / (w1_rt + wl_rt + 1e-6),
                                        (steps_vec[:, 3] > 1.5).float()
                                        * (w1_rt * d_s1_rt + wl_rt * d_sl_rt + wh_rt * d_sh_rt)
                                        / (w1_rt + wl_rt + wh_rt + 1e-6),
                                    ],
                                    dim=1,
                                )
                            w_d, y_traj_best_opt = critic.scalefree_principled_weights(
                                sig_boot_sq_vec,
                                raw_var_z_0,
                                y_all,
                                raw_dev_vec,
                                ex_dev_vec,
                                batch["is_old"],
                                alive_vec,
                                steps_vec,
                                cfg.gamma,
                                s_base,
                                use_dev_credit_hygiene=cfg.use_dev_credit_hygiene,
                                use_anti_ratchet=cfg.use_anti_ratchet_precision,
                                cap_sigma_z=cfg.use_pure_epistemic_boot,
                                use_retrace_trunc=cfg.use_retrace_bellman_precision,
                                use_unbiased_retrace=cfg.use_unbiased_retrace_bellman,
                                use_stage_local=cfg.use_stage_local_lp,
                                use_clean_retrace=cfg.use_clean_retrace_frontier,
                                d_pol_ext=d_pol_rt,
                                return_y_best=True,
                            )
                        else:
                            is_old_c = (
                                torch.zeros_like(batch["is_old"]) if cfg.arm == "z3_no_crash_asym" else batch["is_old"]
                            )
                            w_d = critic.scalefree_goldilocks_weights(
                                sig_boot_sq,
                                raw_var_z_0,
                                y_all,
                                raw_dev_vec,
                                ex_dev_vec,
                                is_old_c,
                                alive_vec,
                                steps_vec,
                                cfg.gamma,
                                s_base,
                                use_crash_asym=(cfg.arm != "z3_no_crash_asym"),
                                paramfree_eps=(cfg.arm in ("z9_paramfree_boot_var", "v8_pmcc_paramfree") or cfg._is_v9_family),
                            )
                    elif cfg._is_v6_family:
                        if cfg.arm == "y5_1step_bellman":
                            w_d = torch.zeros_like(y_all)
                            w_d[:, 0] = 1.0
                        else:
                            is_old_c = (
                                torch.zeros_like(batch["is_old"]) if cfg.arm == "y2_no_crash_asym" else batch["is_old"]
                            )
                            w_d = critic.scalefree_bellman_breakthrough_weights(
                                sig_boot_sq,
                                raw_var_z_0,
                                y_all,
                                raw_dev_vec,
                                ex_dev_vec,
                                is_old_c,
                                alive_vec,
                                steps_vec,
                                cfg.gamma,
                                s_base,
                                use_crash_asym=(cfg.arm != "y2_no_crash_asym"),
                            )
                    elif cfg._is_v4_family or cfg._is_v5_family:
                        if cfg.arm in ("w5_1step_bellman", "x5_1step_bellman"):
                            w_d = torch.zeros_like(y_all)
                            w_d[:, 0] = 1.0
                        else:
                            is_old_c = (
                                torch.zeros_like(batch["is_old"])
                                if cfg.arm in ("w2_no_old_asym", "x2_no_old_asym")
                                else batch["is_old"]
                            )
                            w_d = critic.scalefree_asymmetric_memory_weights(
                                sig_boot_sq,
                                raw_var_z_0,
                                y_all,
                                raw_dev_vec,
                                ex_dev_vec,
                                is_old_c,
                                alive_vec,
                                steps_vec,
                                cfg.gamma,
                                s_base,
                                include_old_plateau=cfg._is_v4_family,
                            )
                    elif cfg.use_zero_const_mse:
                        y_1_col = y_all[:, 0:1]
                        q0_ep_sq = (ev_q0["q_max"].detach() - ev_q0["q_min"].detach()).pow(2)
                        td1_res_sq = (y_1 - ev_q0["q_mean"].detach()).pow(2)
                        td_med_sq = torch.sort(td1_res_sq).values[mid_idx]
                        td_innov_sq = (td_med_sq + q0_ep_sq).unsqueeze(-1)
                        is_drop = (y_all < y_1_col).float()
                        if cfg.arm == "v2_zero_const_asym":
                            subopt_bias_sq = is_uni_col * F.relu(y_1_col - y_all).pow(2)
                        else:
                            a_stored_3 = torch.cat([batch["a_c1"], batch["a_clow"], batch["a_chigh"]], dim=0)
                            ev_st = critic_targ.evaluate(s_boot_all[: 3 * B], a_stored_3, val_dist, s_base)
                            v_boot_3 = torch.cat([v_1, v_low, v_high], dim=0)
                            dv_1, dv_l, dv_h = F.relu(v_boot_3 - ev_st["q_min"]).chunk(3, dim=0)
                            w1_c = batch["v_c1"]
                            wl_c = batch["v_clow"] * (steps_vec[:, 2] > (steps_vec[:, 1] + 0.5)).float()
                            wh_c = batch["v_chigh"] * (steps_vec[:, 3] > (steps_vec[:, 2] + 0.5)).float()
                            dv_m0 = torch.zeros_like(dv_1)
                            dv_m1 = (steps_vec[:, 1] > 1.5).float() * w1_c * dv_1
                            dv_m2 = (steps_vec[:, 2] > 1.5).float() * (w1_c * dv_1 + wl_c * dv_l) / (w1_c + wl_c + 1e-6)
                            dv_m3 = (steps_vec[:, 3] > 1.5).float() * (w1_c * dv_1 + wl_c * dv_l + wh_c * dv_h) / (
                                w1_c + wl_c + wh_c + 1e-6
                            )
                            dv_vec = torch.stack([dv_m0, dv_m1, dv_m2, dv_m3], dim=1)
                            h_eff_sub = (1.0 - (cfg.gamma ** steps_m1)) / max(1.0 - cfg.gamma, 1e-4)
                            subopt_bias_sq = is_drop * (h_eff_sub * dv_vec).pow(2)
                        w_d = critic.pure_inverse_mse_weights(
                            td_innov_sq,
                            boot_ep_sq_vec,
                            y_all,
                            subopt_bias_sq,
                            alive_vec,
                            steps_vec,
                            cfg.gamma,
                            s_base,
                        )
                    elif cfg.use_direct_policy_agreement:
                        det_3 = ab_det[: 3 * B]
                        a_stored_3 = torch.cat([batch["a_c1"], batch["a_clow"], batch["a_chigh"]], dim=0)
                        if cfg.arm in ("j2_no_exact_dpol", "v1_proven_core"):
                            d_s1 = torch.zeros((B,), dtype=det_3.dtype, device=det_3.device)
                            d_slow = d_s1
                            d_shigh = d_s1
                        elif cfg.use_stored_centerline:
                            det_old_3 = torch.cat([batch["det_c1"], batch["det_clow"], batch["det_chigh"]], dim=0)
                            wrm_3 = torch.cat([batch["wrm_c1"], batch["wrm_clow"], batch["wrm_chigh"]], dim=0)
                            shift_rms_3 = torch.sqrt((det_3 - det_old_3).pow(2).mean(dim=-1) + 1e-8)
                            d_all_3 = (1.0 - wrm_3) * (2.5 * F.relu(shift_rms_3 - 0.02)) + 0.85 * wrm_3
                            d_s1, d_slow, d_shigh = d_all_3.chunk(3, dim=0)
                        elif cfg.use_c15_resolved_fixes:
                            e_now_3 = (a_stored_3 - det_3).pow(2).mean(dim=-1)
                            e_old_3 = torch.cat([batch["e_c1"], batch["e_clow"], batch["e_chigh"]], dim=0)
                            d_all_3 = 2.0 * F.relu(torch.sqrt(e_now_3 + 1e-6) - torch.sqrt(e_old_3 + 1e-6) - 0.03)
                            d_s1, d_slow, d_shigh = d_all_3.chunk(3, dim=0)
                        else:
                            std_3 = torch.clamp(lstd_boot[: 3 * B].exp(), min=cfg.min_expl_std)
                            act_var_3 = ((1.0 - det_3.pow(2)) * std_3).pow(2) + (cfg.min_expl_std ** 2)
                            ratio_3 = ((a_stored_3 - det_3).pow(2) / act_var_3).mean(dim=-1)
                            d_s1, d_slow, d_shigh = torch.log1p(F.relu(ratio_3 - 1.0)).chunk(3, dim=0)
                        w1_c = batch["v_c1"]
                        wl_c = batch["v_clow"] * (steps_vec[:, 2] > (steps_vec[:, 1] + 0.5)).float()
                        wh_c = batch["v_chigh"] * (steps_vec[:, 3] > (steps_vec[:, 2] + 0.5)).float()
                        d_pol_0 = torch.zeros_like(d_s1)
                        d_pol_1 = (steps_vec[:, 1] > 1.5).float() * w1_c * d_s1
                        d_pol_2 = (steps_vec[:, 2] > 1.5).float() * (w1_c * d_s1 + wl_c * d_slow) / (w1_c + wl_c + 1e-6)
                        d_pol_3 = (steps_vec[:, 3] > 1.5).float() * (w1_c * d_s1 + wl_c * d_slow + wh_c * d_shigh) / (
                            w1_c + wl_c + wh_c + 1e-6
                        )
                        d_pol_vec = torch.stack([d_pol_0, d_pol_1, d_pol_2, d_pol_3], dim=1)
                        if cfg.use_c15_resolved_fixes:
                            w_d = critic.scalefree_resolved_weights(
                                sig_boot_sq,
                                raw_var_z_0,
                                y_all,
                                raw_dev_vec,
                                ex_dev_vec,
                                d_pol_vec,
                                alive_vec,
                                steps_vec,
                                cfg.gamma,
                                s_base,
                            )
                        else:
                            sigma_ep_0 = 0.5 * (ev_q0["q_max"] - ev_q0["q_min"]).detach()
                            w_d = critic.scalefree_first_principles_weights(
                                sig_boot_sq,
                                raw_var_z_0,
                                sigma_ep_0,
                                y_all,
                                raw_dev_vec,
                                ex_dev_vec,
                                d_pol_vec,
                                alive_vec,
                                steps_vec,
                                cfg.gamma,
                                s_base,
                            )
                    elif cfg.use_unbiased_snr_credit:
                        w_d = critic.scalefree_unbiased_snr_weights(
                            sig_boot_sq,
                            raw_var_z_0,
                            y_all,
                            raw_dev_vec,
                            ex_dev_vec,
                            batch["pol_arc"],
                            alive_vec,
                            steps_vec,
                            cfg.gamma,
                            s_base,
                        )
                    elif cfg.use_unified_arc_trust:
                        w_d = critic.scalefree_unified_weights(
                            sig_boot_sq,
                            y_all,
                            raw_dev_vec,
                            ex_dev_vec,
                            batch["pol_arc"],
                            alive_vec,
                            steps_vec,
                            cfg.gamma,
                            s_base,
                        )
                    elif cfg.use_gamma_horizon_arc:
                        # Unsuppressed scale-free `{1, LogUniform(2, L_gamma), L_gamma}` (`L_gamma = min(L_rem, 1/(1-gamma))`)
                        # with true cumulative policy parameter rotation `pol_arc` (0 manual horizon ints, 0 timers!)
                        w_d = critic.scalefree_timerfree_weights(
                            sig_boot_sq,
                            y_all,
                            raw_dev_vec,
                            ex_dev_vec,
                            batch["pol_arc"],
                            alive_vec,
                            steps_vec,
                            cfg.gamma,
                            s_base,
                        )
                    else:
                        mu_ema_0, lstd_ema_0 = actor_ema(s_0_ctrl)
                        _, mahal_0 = tanh_gaussian_logp_and_mahal(a_0, mu_ema_0, lstd_ema_0)
                        pol_drift_0 = F.relu(mahal_0 - 0.5)
                        w_d = critic.scalefree_timerfree_weights(
                            sig_boot_sq, y_all, raw_dev_vec, ex_dev_vec, pol_drift_0, alive_vec, steps_vec, cfg.gamma, s_base
                        )
                elif not cfg.clean_credit_and_scale:
                    dev_step_ema.mul_(ema_decay).add_((1.0 - ema_decay) * (h5["dev"] / 4.0).mean())
                    ex_d5 = 2.0 * F.relu(h5["dev"] / 4.0 - 1.15 * dev_step_ema)
                    ex_d20 = math.sqrt(19.0) * F.relu(h20["dev"] / 19.0 - 1.15 * dev_step_ema)
                    ex_d50 = 7.0 * F.relu(h50["dev"] / 49.0 - 1.15 * dev_step_ema)
                    ex_dev_vec = torch.stack([torch.zeros_like(age_norm), ex_d5, ex_d20, ex_d50], dim=1)
                    sig_boot_sq = torch.clamp(
                        0.05 * torch.clamp(ev_q0["dist_var"].detach(), max=2.0) + 0.60 * ev_q0["ens_var"].detach() + 0.12,
                        0.12,
                        1.20,
                    )
                    if cfg.use_timerfree_general:
                        mu_ema_0, lstd_ema_0 = actor_ema(s_0_ctrl)
                        _, mahal_0 = tanh_gaussian_logp_and_mahal(a_0, mu_ema_0, lstd_ema_0)
                        pol_drift_0 = F.relu(mahal_0 - 0.5)
                        w_d = critic.general_timerfree_weights(
                            sig_boot_sq,
                            y_all,
                            raw_dev_vec,
                            ex_dev_vec,
                            pol_drift_0,
                            alive_vec,
                            s_base,
                            gate_mc_on_breakthrough=cfg.use_icl_end2end_history,
                        )
                    else:
                        w_d = critic.legacy_stripped_weights(
                            sig_boot_sq, y_all, raw_dev_vec, ex_dev_vec, age_norm, alive_vec, s_base
                        )
                else:
                    mu_ema_0, lstd_ema_0 = actor_ema(s_0_ctrl)
                    _, mahal_0 = tanh_gaussian_logp_and_mahal(a_0, mu_ema_0, lstd_ema_0)
                    mean_actor_var = torch.clamp((2.0 * lstd_ema_0).exp().mean(), min=cfg.min_expl_std ** 2)
                    w_d = critic.clean_likelihood_weights(
                        raw_var_z_0, sigma_loc, y_all, raw_dev_vec, mahal_0, mean_actor_var, alive_vec
                    )

                p_ctrl_mix = torch.sum(w_d.unsqueeze(-1) * p_tgt_spec, dim=1)
                y_mix = torch.sum(w_d * y_all, dim=-1)
                y_traj_best = y_traj_best_opt if (y_traj_best_opt is not None) else y_mix
                if cfg.use_realized_cond_jump and cfg.use_scalefree_horizon:
                    var_acc_r = 1.0 - (cfg.gamma ** (2.0 * torch.clamp(steps_vec - 1.0, min=0.0)))
                    raw_sig_zr = torch.sqrt(raw_var_z_0 + (0.04 * s_base).pow(2))
                    sig_z_r = (
                        torch.minimum(raw_sig_zr, s_base) if cfg.use_pure_epistemic_boot else raw_sig_zr
                    ).unsqueeze(-1)
                    sig_del_r = sig_z_r * torch.sqrt(torch.clamp(var_acc_r, min=0.0))
                    y_real_best = (y_all[:, 0:1] + F.relu(y_all - y_all[:, 0:1] - 0.25 * sig_del_r)).max(dim=-1).values
                else:
                    y_real_best = y_traj_best
                w_mean = w_d.mean(dim=0)
                w_log_vec = (
                    torch.cat([w_mean, torch.zeros((4 - w_mean.shape[0],), dtype=w_mean.dtype, device=w_mean.device)], dim=0)
                    if w_mean.shape[0] < 4
                    else w_mean[:4]
                )

            crit_loss = val_dist.ce_from_probs(ev_q0["l1"], p_ctrl_mix) + val_dist.ce_from_probs(ev_q0["l2"], p_ctrl_mix)
            crit_opt.zero_grad(set_to_none=False)
            crit_loss.backward()
            with torch.no_grad():
                q_pred_mean = ev_q0["q_mean"].detach()
                if iter_i == cfg.iters_per_update - 1:
                    c_gn_t = _grad_norm_tensor(crit_params)
            nn.utils.clip_grad_norm_(crit_params, cfg.max_grad_norm, foreach=use_fe)
            crit_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(crit_tp_t, crit_p_t, eff_tau)

            # 2. Module 1 Update: Clean Latent Physics + Detached `v_ctrl` (`0` bloat heads!)
            kin_loss = (
                F.smooth_l1_loss(encoder.kin_decoder(z_0_on), torch.cat([o_0, d_0], dim=-1))
                if encoder.kin_decoder is not None
                else torch.zeros((), dtype=torch.float32, device=device)
            )
            lat_loss = torch.zeros((), dtype=torch.float32, device=device)
            rew_loss = torch.zeros((), dtype=torch.float32, device=device)
            cont_loss = torch.zeros((), dtype=torch.float32, device=device)
            z_curr = z_0_on.unsqueeze(0).expand(M, -1, -1)
            alive_mask = torch.ones((B,), dtype=torch.float32, device=device)
            step_norm = 0.0
            z_pred_means: List[torch.Tensor] = []
            for k in range(K_phys):
                sw = 0.9 ** k
                step_norm += sw
                mask_k = valid_phys[:, k] * alive_mask
                msum = mask_k.sum() + 1e-6
                ak_ens = seq_act[:, (W - 1) + k].unsqueeze(0).expand(M, -1, -1)
                z_next, r_logits, c_logits = encoder.step_physics(z_curr, ak_ens)
                z_pred_means.append(z_next.mean(dim=0))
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
                if encoder.kin_decoder is not None:
                    kin_k_tgt = torch.cat([o_fut[:, k], d_fut[:, k]], dim=-1).unsqueeze(0).expand(M, -1, -1)
                    kin_loss = kin_loss + sw * (
                        F.smooth_l1_loss(encoder.kin_decoder(z_next), kin_k_tgt, reduction="none").mean(dim=-1)
                        * nt_mask.unsqueeze(0)
                    ).sum() / (M * nt_sum)
                z_curr = z_next
                alive_mask = alive_mask * (1.0 - fut_term[:, k])

            if cfg.use_c14_v_rep_grad:
                zm_0_val = encoder.encode_zmh_detached_hist(u_0, h_hist_seq_on[:, 0])
                z_for_v = torch.cat([c_0_on.detach(), scale_grad(zm_0_val, 0.08)], dim=-1)
            elif cfg.use_mh_rep_grounding:
                z_for_v = torch.cat([c_0_on.detach(), scale_grad(zm_0_on, 0.08)], dim=-1)
            else:
                z_for_v = z_0_on.detach()
            vcl1, vcl2 = encoder.predict_v_ctrl_logits(z_for_v)
            ce_v_ctrl = val_dist.ce_from_probs(vcl1, p_ctrl_mix) + val_dist.ce_from_probs(vcl2, p_ctrl_mix)

            if encoder.mh_outcome_head is not None and cfg.use_scalefree_quartet:
                with torch.no_grad():
                    log_cap = math.log(float(max(max_ep_scan, 2)))
                    steps_m1_mh = torch.clamp(steps_vec - 1.0, min=0.0)
                    var_acc_mh = 1.0 - (cfg.gamma ** (2.0 * steps_m1_mh))
                    phi_h = torch.stack(
                        [
                            torch.log(torch.clamp(steps_vec, min=1.0)) / log_cap,
                            1.0 - (cfg.gamma ** steps_vec),
                            cfg.gamma ** steps_vec,
                            torch.sqrt(torch.clamp(var_acc_mh, min=0.0)),
                        ],
                        dim=-1,
                    )
                    h_eff_vec = torch.clamp((1.0 - (cfg.gamma ** steps_vec)) / max(1.0 - cfg.gamma, 1e-4), min=1.0)
                    p_mh_rate_tgt = rew_dist.encode(r_cum_vec / h_eff_vec)
                    mh_w = torch.exp(-0.25 * ex_dev_vec - 0.30 * batch["pol_arc"].unsqueeze(-1) * var_acc_mh)
                    mh_w_sum = mh_w.sum() + 1e-6
                z_for_mh = torch.cat([c_0_on.detach(), scale_grad(zm_0_on, 0.12)], dim=-1).unsqueeze(1).expand(-1, 4, -1)
                mh_out = encoder.mh_outcome_head(torch.cat([z_for_mh, phi_h], dim=-1))
                mh_r_logits, mh_alive_logits = mh_out[..., :-1], mh_out[..., -1]
                ce_mh_r = -torch.sum(p_mh_rate_tgt * F.log_softmax(mh_r_logits, dim=-1), dim=-1)
                bce_mh_a = F.binary_cross_entropy_with_logits(mh_alive_logits, alive_vec, reduction="none")
                mh_aux = 0.25 * ((ce_mh_r * mh_w).sum() / mh_w_sum) + 0.15 * ((bce_mh_a * mh_w).sum() / mh_w_sum)
            else:
                mh_aux = torch.zeros((), dtype=torch.float32, device=device)

            if encoder.inv_act_head is not None and K_phys >= 3:
                m1_inv = valid_phys[:, 0] * (1.0 - fut_term[:, 0])
                m2_inv = m1_inv * valid_phys[:, 1] * (1.0 - fut_term[:, 1])
                m3_inv = m2_inv * valid_phys[:, 2] * (1.0 - fut_term[:, 2])
                inv_masks = (m1_inv, m2_inv, m3_inv)
                inv_weights = (1.0, 0.7, 0.5)
                inv_loss_acc = torch.zeros((), dtype=torch.float32, device=device)
                if cfg.use_c14_inv_phys:
                    z0_t_n = z_0_targ / encoder.sphere_radius
                    z_c_det = z_0_targ.unsqueeze(0).expand(M, -1, -1)
                    if cfg.use_c15_resolved_fixes:
                        # Pure 1-step Markov operator controllability (`k=0` only): zero conflict with `a_1, a_2`!
                        mk = inv_masks[0]
                        mk_sum = mk.sum() + 1e-6
                        ak_e = seq_act[:, W - 1].unsqueeze(0).expand(M, -1, -1)
                        z1_det, _, _ = encoder.step_physics(z_c_det, ak_e)
                        z1_mean = z1_det.mean(dim=0)
                        ek0 = encoder.k_eye3[0].unsqueeze(0).expand(B, -1)
                        pred_a_fit = encoder.forward_inv_act(
                            torch.cat([z0_t_n, (z_fut_targ[:, 0] - z_0_targ) / encoder.sphere_radius, ek0], dim=-1),
                            detach_weights=False,
                        )
                        pred_a_phys = encoder.forward_inv_act(
                            torch.cat([z0_t_n, (z1_mean - z_0_targ) / encoder.sphere_radius, ek0], dim=-1),
                            detach_weights=True,
                        )
                        err_fit = (F.smooth_l1_loss(pred_a_fit, a_0, reduction="none").mean(dim=-1) * mk).sum() / mk_sum
                        err_phys = (F.smooth_l1_loss(pred_a_phys, a_0, reduction="none").mean(dim=-1) * mk).sum() / mk_sum
                        inv_aux = 0.15 * err_fit + 0.10 * err_phys
                    else:
                        for k_i in range(3):
                            mk = inv_masks[k_i]
                            mk_sum = mk.sum() + 1e-6
                            ak_e = seq_act[:, (W - 1) + k_i].unsqueeze(0).expand(M, -1, -1)
                            z_c_det, _, _ = encoder.step_physics(z_c_det, ak_e)
                            z_p_mean = z_c_det.mean(dim=0)
                            ek = encoder.k_eye3[k_i].unsqueeze(0).expand(B, -1)
                            pred_a_fit = encoder.forward_inv_act(
                                torch.cat([z0_t_n, (z_fut_targ[:, k_i] - z_0_targ) / encoder.sphere_radius, ek], dim=-1),
                                detach_weights=False,
                            )
                            pred_a_phys = encoder.forward_inv_act(
                                torch.cat([z0_t_n, (z_p_mean - z_0_targ) / encoder.sphere_radius, ek], dim=-1),
                                detach_weights=True,
                            )
                            err_fit = (F.smooth_l1_loss(pred_a_fit, a_0, reduction="none").mean(dim=-1) * mk).sum() / mk_sum
                            err_phys = (F.smooth_l1_loss(pred_a_phys, a_0, reduction="none").mean(dim=-1) * mk).sum() / mk_sum
                            inv_loss_acc = inv_loss_acc + inv_weights[k_i] * (err_fit + 0.5 * err_phys)
                        inv_aux = 0.25 * (inv_loss_acc / 2.2)
                else:
                    z0_n = z_0_on / encoder.sphere_radius
                    z0_det_n = z0_n.detach()
                    for k_i in range(3):
                        mk = inv_masks[k_i]
                        mk_sum = mk.sum() + 1e-6
                        ek = encoder.k_eye3[k_i].unsqueeze(0).expand(B, -1)
                        pred_a_real = torch.tanh(
                            encoder.inv_act_head(torch.cat([z0_n, (z_fut_targ[:, k_i] - z_0_on) / encoder.sphere_radius, ek], dim=-1))
                        )
                        pred_a_phys = torch.tanh(
                            encoder.inv_act_head(
                                torch.cat([z0_det_n, (z_pred_means[k_i] - z_0_on.detach()) / encoder.sphere_radius, ek], dim=-1)
                            )
                        )
                        err_real = (F.smooth_l1_loss(pred_a_real, a_0, reduction="none").mean(dim=-1) * mk).sum() / mk_sum
                        err_phys = (F.smooth_l1_loss(pred_a_phys, a_0, reduction="none").mean(dim=-1) * mk).sum() / mk_sum
                        inv_loss_acc = inv_loss_acc + inv_weights[k_i] * (0.5 * err_real + 0.5 * err_phys)
                    inv_aux = 0.25 * (inv_loss_acc / 2.2)
            else:
                inv_aux = torch.zeros((), dtype=torch.float32, device=device)

            if encoder.sys_accel_head is not None:
                m1 = valid_phys[:, 0] * (1.0 - fut_term[:, 0])
                sys_x = (
                    torch.cat([c_0_on, u_0.detach(), a_0], dim=-1)
                    if cfg.use_icl_end2end_history
                    else torch.cat([c_0_on, o_0.detach(), d_0, a_0], dim=-1)
                )
                pred_d1 = encoder.sys_accel_head(sys_x)
                sys_id_loss = (F.smooth_l1_loss(pred_d1, d_fut[:, 0], reduction="none").mean(dim=-1) * m1).sum() / (
                    m1.sum() + 1e-6
                )
                sys_w = 0.25 if cfg._is_v7_family else 0.60
                sys_aux = sys_w * sys_id_loss + 0.015 * off_diag_corr_loss(c_0_on)
            else:
                sys_aux = torch.zeros((), dtype=torch.float32, device=device)

            enc_total_loss = (
                (1.8 * (kin_loss / (1.0 + step_norm)) if encoder.kin_decoder is not None else 0.0)
                + sys_aux
                + mh_aux
                + inv_aux
                + 1.5 * (lat_loss / step_norm)
                + 1.0 * (rew_loss / step_norm)
                + 0.5 * (cont_loss / step_norm)
                + 0.5 * ce_v_ctrl
            )
            enc_opt.zero_grad(set_to_none=False)
            enc_total_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    e_gn_t = _grad_norm_tensor(all_enc_params)
                    if cfg.use_stage_local_lp:
                        ce_gn_cur = c_gn_t + 0.35 * e_gn_t
                        ce_gn_fast_ema.mul_(0.96).add_(0.04 * ce_gn_cur)
                        ce_gn_base_ema.copy_(
                            torch.where(
                                ce_gn_cur > ce_gn_base_ema,
                                0.90 * ce_gn_base_ema + 0.10 * ce_gn_cur,
                                0.998 * ce_gn_base_ema + 0.002 * ce_gn_cur,
                            )
                        )
            nn.utils.clip_grad_norm_(all_enc_params, cfg.max_grad_norm, foreach=use_fe)
            enc_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(enc_tp_t, enc_p_t, eff_tau)

            # 3. Module 3 Update: Inverse-Variance Model-Guided Actor
            for p in frozen_for_actor:
                p.requires_grad_(False)

            pi_sigma_only: Optional[torch.Tensor] = None
            if cfg.use_mpo_variational_actor:
                mu_cur_mpo, lstd = actor(s_0_ctrl)
                pi_det = torch.tanh(mu_cur_mpo)
                std_cur_mpo = lstd.exp()
                eps_mpo_1 = torch.randn_like(mu_cur_mpo)
                u_mpo_1 = mu_cur_mpo + eps_mpo_1 * std_cur_mpo
                pi_stoch = torch.tanh(u_mpo_1)
                lp_u1 = -0.5 * (eps_mpo_1.pow(2) + 2.0 * lstd + math.log(2.0 * math.pi))
                ldj_1 = 2.0 * (math.log(2.0) - u_mpo_1 - F.softplus(-2.0 * u_mpo_1))
                mean_lp = (lp_u1 - ldj_1).mean(dim=-1)
            elif cfg.use_decoupled_sigma_oac:
                mu_cur_mpo, lstd = actor(s_0_ctrl)
                pi_det = torch.tanh(mu_cur_mpo)
                std_cur_mpo = lstd.exp()
                eps_mpo_1 = torch.randn_like(mu_cur_mpo)
                u_mpo_1 = mu_cur_mpo + eps_mpo_1 * std_cur_mpo
                pi_stoch = torch.tanh(u_mpo_1)
                lp_u1 = -0.5 * (eps_mpo_1.pow(2) + 2.0 * lstd + math.log(2.0 * math.pi))
                ldj_1 = 2.0 * (math.log(2.0) - u_mpo_1 - F.softplus(-2.0 * u_mpo_1))
                mean_lp = (lp_u1 - ldj_1).mean(dim=-1)
                pi_sigma_only = torch.tanh(mu_cur_mpo.detach() + eps_mpo_1 * std_cur_mpo)
            else:
                mu_cur_mpo = None
                u_mpo_1 = None
                pi_stoch, pi_det, mean_lp, lstd = actor.sample_with_centerline(s_0_ctrl)
            s_2b = torch.cat([s_0_ctrl, s_0_ctrl], dim=0)
            a_2b = torch.cat([pi_stoch, pi_det], dim=0)
            norm_2b = torch.cat([sigma_loc, sigma_loc], dim=0) if cfg.clean_credit_and_scale else s_base

            ev_act_q = critic.evaluate(s_2b, a_2b, val_dist, norm_2b)
            if cfg.use_oac_return_units:
                q_opt_stoch = 0.75 * ev_act_q["q_max"][:B] + 0.25 * ev_act_q["q_mean"][:B]
                q_cons_det = ev_act_q["q_actor"][B:]
                q_dir_2b = torch.cat([q_opt_stoch, q_cons_det], dim=0)
            else:
                q_dir_2b = ev_act_q["q_actor"]
            if cfg.use_mve_actor_rollout:
                q_phys_2b, var_phys_2b, dis_2b = eval_mve_rollout(
                    torch.cat([z_0_targ, z_0_targ], dim=0),
                    a_2b,
                    torch.cat([a_prev1_0, a_prev1_0], dim=0),
                    norm_2b,
                )

                with torch.no_grad():
                    sig_q_sq = ev_act_q["ens_var"].detach() + 2e-4
                    sig_p_sq = var_phys_2b.detach() + 2e-4
                    raw_lam = sig_q_sq / (sig_q_sq + sig_p_sq)
                    if cfg._is_c17_family or cfg._is_v4_family:
                        lam_2b = torch.clamp(raw_lam, max=0.65)
                    elif cfg.no_pess:
                        lam_2b = raw_lam
                    else:
                        lam_2b = torch.clamp(raw_lam, 0.15, 0.65)
                    lam_phys_mean = lam_2b.mean()

                j_2b = (1.0 - lam_2b) * q_dir_2b + lam_2b * q_phys_2b
            else:
                j_2b = q_dir_2b
                dis_2b = torch.zeros_like(q_dir_2b)
                lam_phys_mean = torch.zeros((), dtype=torch.float32, device=device)
            j_stoch, j_det_c = j_2b.chunk(2, dim=0)
            d_stoch, d_det_c = dis_2b.chunk(2, dim=0)
            if cfg.use_expl_exploit_coupling or cfg.use_oac_return_units:
                j_combined = 0.50 * j_stoch + 0.50 * j_det_c
                disagree = 0.50 * d_stoch + 0.50 * d_det_c
            else:
                j_combined = 0.75 * j_stoch + 0.25 * j_det_c
                disagree = 0.75 * d_stoch + 0.25 * d_det_c

            with torch.no_grad():
                j_d = j_combined.detach()
                sj, _ = torch.sort(j_d)
                sc_min = 0.0 if cfg.use_regularized_scale else 0.05
                b_sc = torch.clamp(torch.maximum(sj[idx95] - sj[idx05], 2.0 * j_d.std()), min=sc_min)
                b_p95_p05 = torch.clamp(sj[idx95] - sj[idx05], min=sc_min)
                j_med = sj[mid_idx]
                b_mad_2std = torch.clamp(2.0 * NORMAL_MAD_TO_STD * torch.sort((j_d - j_med).abs()).values[mid_idx], min=sc_min)
                act_diff_i = 0.5 * (
                    (j_stoch.detach() - j_det_c.detach()).abs()
                    + (ev_q0["q_mean"].detach() - ev_act_q["q_mean"][B:].detach()).abs()
                )
                b_act_sc = 2.5 * NORMAL_MAD_TO_STD * torch.sort(act_diff_i).values[mid_idx]
                ret_scale_ema.mul_(ema_decay).add_((1.0 - ema_decay) * b_sc)
                perc_scale_ema.mul_(ema_decay).add_((1.0 - ema_decay) * b_p95_p05)
                mad_2std_ema.mul_(ema_decay).add_((1.0 - ema_decay) * b_mad_2std)
                act_scale_ema.mul_(ema_decay).add_((1.0 - ema_decay) * b_act_sc)
                disagree_ema.mul_(ema_decay).add_((1.0 - ema_decay) * disagree.detach().mean())
                ema_decay.fill_(eff_ema_decay)
                if cfg.use_rollout_stage_exploration:
                    q_fast_ema.copy_(torch.where(lp_init_done > 0.5, 0.99 * q_fast_ema + 0.01 * j_med, j_med))
                    q_slow_ema.copy_(torch.where(lp_init_done > 0.5, 0.9995 * q_slow_ema + 0.0005 * j_med, j_med))
                    lp_init_done.fill_(1.0)
                elif cfg.use_stage_local_lp:
                    j_det_mean = j_det_c.detach().mean()
                    q_fast_ema.copy_(torch.where(lp_init_done > 0.5, 0.98 * q_fast_ema + 0.02 * j_det_mean, j_det_mean))
                    q_slow_ema.copy_(torch.where(lp_init_done > 0.5, 0.999 * q_slow_ema + 0.001 * j_det_mean, j_det_mean))
                    lp_init_done.fill_(1.0)

            alpha = log_alpha.exp().detach()
            plateau_gate = sig_boot_sq.mean().detach()
            stag_gate = plateau_gate
            if cfg.use_clean_retrace_frontier:
                det_bulk_sc = torch.minimum(perc_scale_ema, 2.5 * mad_2std_ema)
                denom_vec = torch.sqrt(
                    det_bulk_sc.pow(2) + (0.25 * (j_det_c.detach() - j_med).abs()).pow(2) + 1.0
                )
                denom = torch.sqrt(det_bulk_sc.pow(2) + 1.0)
            elif cfg.use_rollout_stage_exploration:
                denom_vec = torch.sqrt((2.5 * act_diff_i).pow(2) + act_scale_ema.pow(2) + 1.0)
                denom = torch.sqrt(act_scale_ema.pow(2) + 1.0)
                with torch.no_grad():
                    lp_med = F.relu(q_fast_ema - q_slow_ema) / (mad_2std_ema + 1.0)
                    div_ratio = mad_2std_ema / (ret_scale_ema + 1.0)
                    ce_act_ratio = torch.clamp(ce_gn_fast_ema / (ce_gn_base_ema + 1e-4), 0.0, 2.0)
                    active_prog = 3.0 * lp_med + 2.0 * div_ratio * ce_act_ratio
                    stag_inst = torch.clamp(torch.exp(-2.0 * active_prog), min=0.0, max=1.0)
                    stag_lr = torch.where(stag_inst > stag_rollout_ema, 0.0005, 0.005)
                    stag_rollout_ema.add_(stag_lr * (stag_inst - stag_rollout_ema))
                stag_gate = stag_rollout_ema
            elif cfg.use_stage_local_lp:
                denom_vec = torch.sqrt((2.5 * act_diff_i).pow(2) + act_scale_ema.pow(2) + 1.0)
                denom = torch.sqrt(act_scale_ema.pow(2) + 1.0)
                lp_val = F.relu(q_fast_ema - q_slow_ema) / (act_scale_ema + 1.0)
                div_ratio = mad_2std_ema / (ret_scale_ema + 1.0)
                ce_act_ratio = torch.clamp(ce_gn_fast_ema / (ce_gn_base_ema + 1e-4), 0.0, 2.0)
                active_prog = 2.5 * lp_val + 0.9 * div_ratio * ce_act_ratio
                stag_gate = torch.clamp(torch.exp(-1.5 * active_prog), min=0.05, max=1.0)
            elif cfg.use_regularized_scale:
                s_raw_a = torch.minimum(ret_scale_ema, 4.0 * mad_2std_ema)
                denom = torch.sqrt(s_raw_a.pow(2) + 1.0)
                denom_vec = denom
            elif cfg.clean_credit_and_scale:
                denom = torch.sqrt(raw_var_z_0 + mad_2std_ema.pow(2))
                denom_vec = denom
            elif cfg.use_timerfree_general:
                denom = torch.clamp(torch.minimum(ret_scale_ema, 4.0 * mad_2std_ema), min=0.05)
                denom_vec = denom
            else:
                denom = torch.clamp(ret_scale_ema, min=0.05)
                denom_vec = denom
            if (
                cfg.use_clean_retrace_frontier
                or cfg.use_rollout_stage_exploration
                or (cfg.use_oac_return_units and (not cfg.keep_zero_rew_curiosity_with_oac))
            ):
                pess_term = torch.zeros_like(disagree)
            elif cfg.use_stage_local_lp and cfg.use_plateau_curiosity:
                # Learning-progress stagnation-gated dimensionless frontier curiosity on `d_stoch` ONLY (`pi_det` calm!):
                # stays active across Stage 1 -> Stage 2 -> ... -> Stage K whenever learning progress stalls (`stag_gate -> 1`),
                # regardless of earlier-stage reward scale, and quiets automatically during active skill acquisition.
                pess_term = -(0.30 * stag_gate) * d_stoch
            elif cfg.use_expl_exploit_coupling and cfg.use_plateau_curiosity:
                # Scale-invariant plateau curiosity (`+0.10 * E[1 - R^2_critic] * (disagree / disagree_ema)`):
                # active on both initial flat plateaus AND non-zero Stage-1 sub-goal plateaus (`PlaceApple` at 19.9),
                # while vanishing automatically once across-state value contrast `R^2_critic -> 1` emerges.
                pess_term = -0.10 * plateau_gate * (disagree / (disagree_ema + 1e-6))
            elif cfg.use_plateau_curiosity:
                # Plateau-gated controllable curiosity (`+0.15 * disagree / sqrt(s_raw^2 + 1)`):
                # active when extrinsic value spread `s_raw << 1`, vanishes automatically as task reward appears (`s_raw >> 1`).
                pess_term = -0.15 * (disagree / denom)
            elif cfg.no_pess or cfg._is_c17_family:
                pess_term = torch.zeros_like(disagree)
            elif cfg.use_c15_resolved_fixes:
                # Bounded pessimism (`<= 0.075` in normalized advantage units) so mid-episode physics shifts (`disagree > 1`)
                # never slam exploratory upright gaits back into familiar low-return postures.
                pess_term = 0.15 * torch.clamp(disagree, max=0.50)
            else:
                pess_term = 0.15 * disagree

            if cfg.use_alpha_jump:
                with torch.no_grad():
                    ev_det = critic_targ.evaluate(s_0_ctrl, pi_det.detach(), val_dist, s_base)
                    if cfg.use_unified_arc_trust:
                        q_thresh_det = ev_det["q_max"] + 0.35 * denom
                        jump_coeff = torch.clamp(alpha, min=0.025)
                    elif cfg.use_gamma_horizon_arc:
                        # 2-sigma_Z threshold (`jump_frac = 0.0` once running!) + strong 0.06 floor-escape impulse when Q ~ 0
                        q_thresh_det = ev_det["q_max"] + 2.0 * torch.sqrt(ev_det["raw_var_z"] + 1e-6)
                        jump_coeff = torch.clamp(alpha, min=0.06)
                    elif cfg.use_icl_end2end_history:
                        # 2-sigma distributional breakthrough threshold: fires at 100% strength on flat Q=0 plateaus
                        # (where Var_Z ~ 0), while filtering out ordinary noisy replay fluctuations once running!
                        q_thresh_det = ev_det["q_max"] + 2.0 * torch.sqrt(ev_det["raw_var_z"] + 1e-6)
                        jump_coeff = torch.clamp(alpha, min=cfg.init_alpha)
                    else:
                        q_thresh_det = ev_det["q_max"]
                        jump_coeff = alpha
                    w_adv = F.relu((y_mix - q_thresh_det) / (denom + 1e-6))
                    jump_frac = (w_adv > 0.0).float().mean()
                mu_cur, lstd_cur = actor(s_0_ctrl)
                logp_buf, _ = tanh_gaussian_logp_and_mahal(a_0, mu_cur, lstd_cur)
                jump_loss = -(jump_coeff * w_adv * logp_buf).mean()
            elif cfg.use_expl_exploit_coupling:
                with torch.no_grad():
                    q_rep_ver = torch.minimum(y_mix, ev_q0["q_max"].detach())
                    q_det_base = j_det_c.detach() + torch.sqrt(ev_act_q["raw_var_z"][B:].detach() + 1e-6)
                    z_break = (q_rep_ver - q_det_base) / denom
                    w_break = F.relu(z_break) / (1.0 + F.relu(z_break))
                    jump_frac = (w_break > 0.0).float().mean()
                jump_loss = 0.5 * (w_break * (pi_det - a_0).pow(2).mean(dim=-1)).mean()
            elif cfg.use_conservative_saddle_extract:
                with torch.no_grad():
                    q_rep_cons = torch.minimum(y_mix, ev_q0["q_min"].detach())
                    q_det_opt = torch.maximum(j_det_c.detach(), ev_act_q["q_max"][B:].detach()) + 2.0 * torch.sqrt(
                        ev_act_q["raw_var_z"][B:].detach() + 1e-6
                    )
                    z_break = (q_rep_cons - q_det_opt) / denom
                    w_break = F.relu(z_break) / (1.0 + F.relu(z_break))
                    jump_frac = (w_break > 0.0).float().mean()
                jump_loss = 0.5 * (w_break * (pi_det - a_0).pow(2).mean(dim=-1)).mean()
            elif cfg.use_epistemic_saddle_extract:
                with torch.no_grad():
                    # Epistemic-Dominance Multi-Horizon Saddle Extraction (`v11_pmcc_epistemic_saddle`):
                    #   - Avoids bimodal `raw_var_z(s_0, pi_det)` self-blocking at sharp bifurcations (`-54 vs +3000` latch)
                    #     AND parametric critic rarity smoothing at 1:3000 saddle frames by comparing precision-weighted
                    #     multi-horizon return `y_mix` against `max(J_det, Q_max(pi_det)) + |Q_1 - Q_2| + mad_2std_ema`
                    #     (where 50%-breakdown `mad_2std_ema` stays anchored to Stage-1 spread on deceptive plateaus,
                    #     while filtering out `< 2 sigma` single-basin fluctuations on smooth unimodal tasks).
                    #   - Pulls ONLY deterministic centerline `pi_det` (`log_std` untouched for SAC entropy control).
                    q_det_ep = (ev_act_q["q_max"][B:] - ev_act_q["q_min"][B:]).detach()
                    q_det_ucb = (
                        torch.maximum(j_det_c.detach(), ev_act_q["q_max"][B:].detach())
                        + q_det_ep
                        + mad_2std_ema
                    )
                    z_break = (y_mix - q_det_ucb) / denom
                    w_break = F.relu(z_break) / (1.0 + F.relu(z_break))
                    jump_frac = (w_break > 0.0).float().mean()
                jump_loss = 0.5 * (w_break * (pi_det - a_0).pow(2).mean(dim=-1)).mean()
            elif cfg.use_mpo_variational_actor:
                assert mu_cur_mpo is not None and u_mpo_1 is not None
                with torch.no_grad():
                    mu_d_mpo = mu_cur_mpo.detach()
                    std_d_mpo = lstd.detach().exp()
                    u_c2 = mu_d_mpo + std_d_mpo * torch.randn_like(mu_d_mpo)
                    u_c3 = mu_d_mpo + std_d_mpo * torch.randn_like(mu_d_mpo)
                    a_c2, a_c3 = torch.tanh(u_c2), torch.tanh(u_c3)
                    ev_extra_q = critic.evaluate(
                        torch.cat([s_0_ctrl, s_0_ctrl], dim=0),
                        torch.cat([a_c2, a_c3], dim=0),
                        val_dist,
                        norm_2b,
                    )
                    q_c2, q_c3 = ev_extra_q["q_min"].chunk(2, dim=0)
                    q_c0 = ev_q0["q_min"].detach()
                    q_cstoch = ev_act_q["q_min"][:B].detach()
                    q_cdet = ev_act_q["q_min"][B:].detach()

                    q_cands = torch.stack([q_c0, q_cdet, q_cstoch, q_c2, q_c3], dim=1)
                    tau_mpo = 0.20 * denom
                    p_cands = F.softmax((q_cands - q_cands.max(dim=1, keepdim=True).values) / tau_mpo, dim=1)
                    v_mpo = torch.sum(p_cands * q_cands, dim=1)
                    g_mpo = F.relu(v_mpo - q_cdet) / denom
                    jump_frac = p_cands[:, 0].mean()

                    a0_cl = torch.clamp(a_0, -0.999, 0.999)
                    u_c0 = 0.5 * (torch.log1p(a0_cl) - torch.log1p(-a0_cl))
                    u_cands = torch.stack([u_c0, mu_d_mpo, u_mpo_1.detach(), u_c2, u_c3], dim=1)
                huber_k = F.smooth_l1_loss(
                    mu_cur_mpo.unsqueeze(1).expand_as(u_cands), u_cands, reduction="none", beta=1.0
                ).mean(dim=-1)
                jump_loss = 0.25 * (g_mpo * torch.sum(p_cands * huber_k, dim=1)).mean()
            elif cfg.use_detached_traj_jump:
                with torch.no_grad():
                    ev_det = critic_targ.evaluate(s_0_ctrl, pi_det.detach(), val_dist, s_base)
                    q_thresh_det = ev_det["q_max"] + 2.0 * torch.sqrt(ev_det["raw_var_z"] + 1e-6)
                    jump_coeff = torch.clamp(alpha, min=0.05)
                    w_adv = F.relu((y_mix - q_thresh_det) / (denom + 1e-6))
                    jump_frac = (w_adv > 0.0).float().mean()
                mu_cur_j, lstd_cur_j = actor(s_0_ctrl)
                logp_buf, _ = tanh_gaussian_logp_and_mahal(
                    a_0, mu_cur_j, torch.clamp(lstd_cur_j.detach(), min=-1.0)
                )
                jump_loss = -(jump_coeff * w_adv * logp_buf).mean()
            elif cfg.use_undiluted_traj_jump:
                assert mu_cur_mpo is not None
                with torch.no_grad():
                    ev_det = critic_targ.evaluate(s_0_ctrl, pi_det.detach(), val_dist, s_base)
                    q_thresh_det = ev_det["q_max"] + 2.0 * torch.sqrt(ev_det["raw_var_z"] + 1e-6)
                    jump_coeff = torch.clamp(alpha, min=0.05)
                    w_adv = F.relu((y_traj_best - q_thresh_det) / (denom + 1e-6))
                    jump_frac = (w_adv > 0.0).float().mean()
                logp_buf, _ = tanh_gaussian_logp_and_mahal(
                    a_0, mu_cur_mpo, torch.clamp(lstd.detach(), min=-1.0)
                )
                jump_loss = -(jump_coeff * w_adv * logp_buf).mean()
            elif cfg.use_bimodal_safe_traj_jump:
                assert mu_cur_mpo is not None
                with torch.no_grad():
                    ev_det = critic_targ.evaluate(s_0_ctrl, pi_det.detach(), val_dist, s_base)
                    q_det_ep = ev_det["q_max"] - ev_det["q_min"]
                    q_thresh_det = ev_det["q_max"] + q_det_ep + mad_2std_ema
                    jump_coeff = torch.clamp(alpha, min=0.05)
                    z_adv = F.relu((y_traj_best - q_thresh_det) / (denom + 1e-6))
                    w_adv = z_adv / (1.0 + 0.25 * z_adv)
                    jump_frac = (w_adv > 0.0).float().mean()
                logp_buf, _ = tanh_gaussian_logp_and_mahal(
                    a_0, mu_cur_mpo, torch.clamp(lstd.detach(), min=-1.0)
                )
                jump_loss = -(jump_coeff * w_adv * logp_buf).mean()
            elif cfg.use_realized_cond_jump:
                assert mu_cur_mpo is not None
                with torch.no_grad():
                    ev_det = critic_targ.evaluate(s_0_ctrl, pi_det.detach(), val_dist, s_base)
                    q_det_ep = ev_det["q_max"] - ev_det["q_min"]
                    q_thresh_det = ev_det["q_max"] + q_det_ep + mad_2std_ema
                    jump_coeff = torch.clamp(alpha, min=0.06)
                    z_adv = F.relu((y_real_best - q_thresh_det) / (denom + 1e-6))
                    w_adv = z_adv / (1.0 + 0.25 * z_adv)
                    is_jump = (w_adv > 0.0).float()
                    jump_frac = is_jump.mean()
                    n_cond = torch.clamp(is_jump.sum(), min=16.0)
                    if cfg.use_pure_epistemic_boot:
                        rarity_gate = torch.clamp(
                            (F.relu(ret_scale_ema - 2.0 * mad_2std_ema) + 1.0) / (ret_scale_ema + 1.0),
                            0.0,
                            1.0,
                        )
                        inv_n_eff = rarity_gate / n_cond + (1.0 - rarity_gate) / float(B)
                    else:
                        inv_n_eff = 1.0 / n_cond
                logp_buf, _ = tanh_gaussian_logp_and_mahal(
                    a_0, mu_cur_mpo, torch.clamp(lstd.detach(), min=-1.0)
                )
                jump_loss = -(jump_coeff * (w_adv * logp_buf).sum() * inv_n_eff)
            else:
                jump_loss = torch.zeros((), dtype=torch.float32, device=device)
                jump_frac = torch.zeros((), dtype=torch.float32, device=device)

            if cfg.use_clean_retrace_frontier:
                raw_adv_v = (j_combined - j_det_c.detach()) / denom_vec
                adv_term = 4.0 * torch.tanh(raw_adv_v / 4.0)
            elif cfg.use_stage_local_lp:
                adv_term = (j_combined - j_det_c.detach()) / denom_vec
            elif cfg.use_regularized_scale:
                adv_term = (j_combined - j_combined.detach().mean()) / denom
            else:
                adv_term = j_combined / (denom + 1e-6)
            if cfg.use_decoupled_sigma_oac:
                assert pi_sigma_only is not None
                ev_ep_sig = critic.evaluate(s_0_ctrl, pi_sigma_only, val_dist, s_base)
                if cfg.use_rollout_stage_exploration:
                    ep_dir_gain = (ev_ep_sig["q_max"] - ev_ep_sig["q_min"]) - (
                        ev_act_q["q_max"][B:] - ev_act_q["q_min"][B:]
                    ).detach()
                    ep_gate = torch.clamp(
                        2.0 * torch.clamp(sig_boot_sq.mean().detach() - 0.08, min=0.0) + 12.0 * alpha,
                        max=0.50,
                    )
                    ep_sigma_term = ep_gate * (ep_dir_gain / denom_vec)
                elif cfg.use_stage_local_lp:
                    ep_dir_gain = (ev_ep_sig["q_max"] - ev_ep_sig["q_min"]) - (
                        ev_act_q["q_max"][B:] - ev_act_q["q_min"][B:]
                    ).detach()
                    ep_gate = torch.clamp(0.50 * stag_gate + 8.0 * alpha, max=0.50)
                    ep_sigma_term = ep_gate * (ep_dir_gain / denom_vec)
                elif cfg.use_unbiased_retrace_bellman:
                    ep_dir_gain = (ev_ep_sig["q_max"] - ev_ep_sig["q_min"]) - (
                        ev_act_q["q_max"][B:] - ev_act_q["q_min"][B:]
                    ).detach()
                    ep_gate = torch.clamp(
                        2.0 * torch.clamp(sig_boot_sq.mean().detach() - 0.08, min=0.0) + 12.0 * alpha,
                        max=0.50,
                    )
                    ep_sigma_term = ep_gate * (ep_dir_gain / denom)
                else:
                    ep_sigma_term = 0.50 * ((ev_ep_sig["q_max"] - ev_ep_sig["q_min"]) / denom)
            else:
                ep_sigma_term = torch.zeros_like(adv_term)
            actor_loss = -(adv_term + ep_sigma_term - pess_term - alpha * mean_lp).mean() + jump_loss
            actor_opt.zero_grad(set_to_none=False)
            actor_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    a_gn_t = _grad_norm_tensor(actor_params)
            nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=use_fe)
            if cfg.use_schedule_free_actor:
                with torch.no_grad():
                    torch._foreach_copy_(actor_p_t, actor_z_t)
                actor_opt.step()
                with torch.no_grad():
                    torch._foreach_copy_(actor_z_t, actor_p_t)
                    sf_step.add_(1.0)
                    sf_wt = sf_step.pow(2.0)
                    sf_wsum.add_(sf_wt)
                    sf_ct = torch.clamp(sf_wt / sf_wsum, min=4e-4)
                    for p_ema, p_z in zip(actor_ema_p_t, actor_z_t):
                        p_ema.lerp_(p_z, sf_ct)
                    torch._foreach_copy_(actor_p_t, actor_ema_p_t)
                    torch._foreach_lerp_(actor_p_t, actor_z_t, 0.10)
            else:
                actor_opt.step()

            for p in frozen_for_actor:
                p.requires_grad_(True)
            for p in critic_targ.parameters():
                p.requires_grad_(False)
            for p in actor_ema.parameters():
                p.requires_grad_(False)
            if actor_polyak is not None:
                for p in actor_polyak.parameters():
                    p.requires_grad_(False)
            with torch.no_grad():
                if cfg.use_bounded_row_norm:
                    _apply_max_row_norm()
                if cfg.track_pol_arc:
                    diff_sq = torch.zeros((), dtype=torch.float32, device=device)
                    norm_sq = torch.zeros((), dtype=torch.float32, device=device)
                    for pa, pe in zip(actor_p_t, actor_ema_p_t):
                        diff_sq = diff_sq + (pa - pe).pow(2).sum()
                        norm_sq = norm_sq + pe.pow(2).sum()
                    cum_pol_travel.add_(eff_actor_ema_tau * torch.sqrt(diff_sq / (norm_sq + 1e-8)))
                if not cfg.use_schedule_free_actor:
                    torch._foreach_lerp_(actor_ema_p_t, actor_p_t, eff_actor_ema_tau)
                if cfg.use_passive_polyak_eval:
                    sf_step.add_(1.0)
                    sf_wt = sf_step.pow(2.0)
                    sf_wsum.add_(sf_wt)
                    sf_ct = torch.clamp(sf_wt / sf_wsum, min=8e-4)
                    for p_pol, p_a in zip(actor_polyak_p_t, actor_p_t):
                        p_pol.lerp_(p_a, sf_ct)

            if cfg.use_stage_local_lp and (not cfg.use_rollout_stage_exploration) and (not cfg.use_clean_retrace_frontier):
                eff_targ_ent = targ_ent_per_dim + 0.12 * stag_gate
            elif cfg.use_expl_exploit_coupling:
                eff_targ_ent = targ_ent_per_dim + 0.35 * plateau_gate
            else:
                eff_targ_ent = targ_ent_per_dim
            alpha_loss = -(log_alpha * (mean_lp.detach() + eff_targ_ent)).mean()
            alpha_opt.zero_grad(set_to_none=False)
            alpha_loss.backward()
            alpha_opt.step()
            with torch.no_grad():
                if cfg.use_signal_alpha_floor:
                    alpha_floor_t = cfg.alpha_min + (cfg.init_alpha - cfg.alpha_min) / denom.detach()
                    log_alpha.copy_(torch.maximum(log_alpha, torch.log(alpha_floor_t).unsqueeze(0)))
                    log_alpha.clamp_(max=math.log(cfg.alpha_max))
                else:
                    log_alpha.clamp_(math.log(cfg.alpha_min), math.log(cfg.alpha_max))

        with torch.no_grad():
            diag_buf[0] = crit_loss.detach()
            diag_buf[1] = jump_frac
            diag_buf[2] = q_pred_mean.mean()
            diag_buf[3] = perc_scale_ema if cfg.use_clean_retrace_frontier else ret_scale_ema
            diag_buf[4] = lam_phys_mean
            diag_buf[5:9] = w_log_vec
            diag_buf[10] = log_alpha.exp().detach().squeeze(0)
            diag_buf[11] = lstd.detach().mean()
            diag_buf[12] = c_gn_t
            diag_buf[13] = e_gn_t
            diag_buf[14] = a_gn_t
            diag_buf[15] = mad_2std_ema
            diag_buf[16] = stag_rollout_ema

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

    rng = np.random.default_rng(seed * 7919 + 31)
    if batch_env is not None:
        obs_np = batch_env.reset(seed=seed * 10_000 + 1).astype(np.float32)
    else:
        obs_np = np.stack([env.reset(seed=seed * 10_000 + 1 + i * 997)[0] for i, env in enumerate(envs)], axis=0).astype(np.float32)
    obs_rms.update(obs_np)
    sync_rms_to_gpu()

    hist_obs_env = np.repeat(obs_np[:, None, :], W, axis=1)
    hist_act_env = np.zeros((N_envs, W - 1, act_dim), dtype=np.float32)
    if (cfg.clean_credit_and_scale or cfg.use_alpha_jump or cfg._is_c18_family or cfg._is_v_family) and N_envs > 1:
        # Parameter-free log-spaced persistence `tau_i in [1, 16]` (`rho_i = 1 - 1/tau_i`)
        taus = np.geomspace(1.0, 16.0, N_envs).astype(np.float32)[:, None]
        ar_rhos = (1.0 - 1.0 / taus).astype(np.float32)
    else:
        ar_rhos = np.linspace(cfg.ar1_rho_min, cfg.ar1_rho_max, N_envs, dtype=np.float32)[:, None]
    ar_innov = np.sqrt(np.maximum(1.0 - ar_rhos * ar_rhos, 0.0)).astype(np.float32)
    ar1_eps = rng.standard_normal((N_envs, act_dim)).astype(np.float32)
    if N_envs <= 1:
        env_expl_prof_np = np.array([[0.22]], dtype=np.float32)
    else:
        n_pure = N_envs // 2
        env_expl_prof_np = np.concatenate(
            [
                np.zeros((n_pure,), dtype=np.float32),
                np.linspace(0.12, 0.36, N_envs - n_pure, dtype=np.float32),
            ],
            axis=0,
        )[:, None]
    env_expl_prof_gpu = torch.as_tensor(env_expl_prof_np, dtype=torch.float32, device=device)
    n_pure_front = 0 if N_envs <= 1 else (N_envs // 2)
    n_front_envs = N_envs - n_pure_front
    ep_cur_step = np.zeros((N_envs,), dtype=np.int32)
    ep_last_len = np.full((N_envs,), 50, dtype=np.int32)
    ep_switch_step = np.zeros((N_envs,), dtype=np.int32)
    if cfg.use_clean_retrace_frontier:
        for i_f in range(n_pure_front, N_envs):
            ep_switch_step[i_f] = int(rng.integers(0, 38))
        front_dir_np = rng.standard_normal((n_front_envs, act_dim)).astype(np.float32)
    else:
        front_dir_np = np.zeros((n_front_envs, act_dim), dtype=np.float32)
    front_taus = np.geomspace(6.0, 16.0, max(1, n_front_envs)).astype(np.float32)[:, None]
    front_rhos = (1.0 - 1.0 / front_taus).astype(np.float32)
    front_innov = np.sqrt(np.maximum(1.0 - front_rhos * front_rhos, 0.0)).astype(np.float32)
    front_betas_gpu = torch.as_tensor(
        np.linspace(0.60, 1.40, max(1, n_front_envs), dtype=np.float32),
        dtype=torch.float32,
        device=device,
    )
    front_probe_ema = 0.0
    t0 = time.perf_counter()

    def do_eval(step_num: int) -> Dict[str, Any]:
        eval_actor_net = actor_polyak if (actor_polyak is not None) else actor_ema
        ev_act = FastCPUPMCCCleanEvalActor(
            enc_targ, eval_actor_net, obs_rms, delta_rms, obs_dim, act_dim, W, cfg.obs_clip, cfg.delta_clip
        )
        ev = evaluate_policy(task_id, ev_act, num_episodes=cfg.eval_episodes)
        ev["step"] = int(step_num)
        ev["wall_time_sec"] = round(time.perf_counter() - t0, 3)
        ev["w_horizons"] = [round(float(diag_buf[5 + j].item()), 4) for j in range(4)]
        ev["lam_phys"] = round(float(diag_buf[4].item()), 4)
        ev["jump_frac"] = round(float(diag_buf[1].item()), 4)
        if verbose:
            succ_s = f" succ={ev['success_rate']*100:5.1f}%" if "success_rate" in ev else ""
            w_s = f"w=[{diag_buf[5]:.2f},{diag_buf[6]:.2f},{diag_buf[7]:.2f},{diag_buf[8]:.2f}]"
            if cfg.use_clean_retrace_frontier:
                st_s = f" fp={front_probe_ema:.2f}"
            elif cfg.use_rollout_stage_exploration:
                st_s = f" st={float(diag_buf[16]):.2f}"
            else:
                st_s = f" jf={float(diag_buf[1]):.3f}"
            print(
                f"[{cfg.algo_name} | {task_id:22s} | s{seed}] step={step_num:7d} "
                f"IQM={ev['iqm_return']:8.1f} Mean={ev['mean_return']:8.1f}{succ_s} "
                f"Q={float(diag_buf[2]):6.1f} S={float(diag_buf[15]):5.1f}/{float(diag_buf[3]):5.1f} "
                f"{w_s} lamP={float(diag_buf[4]):.2f}{st_s} a={float(diag_buf[10]):.4f} t={ev['wall_time_sec']:5.1f}s",
                flush=True,
            )
        return ev

    checkpoints: List[Dict[str, Any]] = [do_eval(0)]
    env_steps, nan_count, next_eval = 0, 0, eval_interval
    collect_rounds = max(1, cfg.update_every_env_steps // N_envs)

    while env_steps < budget_steps:
        for _ in range(collect_rounds):
            ar1_eps = ar_rhos * ar1_eps + ar_innov * rng.standard_normal((N_envs, act_dim)).astype(np.float32)
            if cfg.use_clean_retrace_frontier:
                front_dir_np = (
                    front_rhos * front_dir_np
                    + front_innov * rng.standard_normal((n_front_envs, act_dim)).astype(np.float32)
                )
            if env_steps < eff_warmup:
                act_np = np.tanh(1.15 * ar1_eps).astype(np.float32)
                expl_dev_np = np.ones((N_envs,), dtype=np.float32)
                det_c_gpu_cur = None
            else:
                with torch.no_grad():
                    no8_t = norm_obs_torch(torch.as_tensor(hist_obs_env, dtype=torch.float32, device=device))
                    nd7_t = norm_delta_torch(
                        torch.as_tensor(hist_obs_env[:, 1:] - hist_obs_env[:, :-1], dtype=torch.float32, device=device)
                    )
                    ha7_t = torch.as_tensor(hist_act_env, dtype=torch.float32, device=device)
                    s_c, _, _, _ = enc_targ.encode_window(no8_t, nd7_t, ha7_t)
                    mu_c, lstd_c = actor(s_c)
                    det_c_gpu_cur = torch.tanh(mu_c)
                    if cfg.use_clean_retrace_frontier:
                        ar1_eps_t = torch.as_tensor(ar1_eps, dtype=torch.float32, device=device)
                        base_std_t = torch.clamp(lstd_c.exp(), min=cfg.min_expl_std)
                        act_base_t = torch.tanh(mu_c + base_std_t * ar1_eps_t)
                        is_expl_mask = ep_cur_step[n_pure_front:] >= ep_switch_step[n_pure_front:]
                        if np.any(is_expl_mask):
                            s_f = s_c[n_pure_front:]
                            mu_f = mu_c[n_pure_front:]
                            bstd_f = base_std_t[n_pure_front:]
                            fdir_t = torch.as_tensor(front_dir_np, dtype=torch.float32, device=device)
                            new_dir_np = rng.standard_normal((n_front_envs, act_dim)).astype(np.float32)
                            ndir_t = torch.as_tensor(new_dir_np, dtype=torch.float32, device=device)

                            c0_t = act_base_t[n_pure_front:]
                            c1_t = torch.tanh(mu_f + torch.clamp(bstd_f, min=0.20) * fdir_t)
                            c2_t = torch.tanh(mu_f + torch.clamp(bstd_f, min=0.38) * fdir_t)
                            c3_t = torch.tanh(mu_f + torch.clamp(bstd_f, min=0.28) * ndir_t)

                            s_4f = s_f.repeat(4, 1)
                            a_4f = torch.cat([c0_t, c1_t, c2_t, c3_t], dim=0)
                            s_f_scale = torch.sqrt(torch.minimum(perc_scale_ema, 2.5 * mad_2std_ema).pow(2) + 1.0)
                            ev_4f = critic_targ.evaluate(s_4f, a_4f, val_dist, s_f_scale)
                            qm_4f = ev_4f["q_mean"].view(4, n_front_envs)
                            qep_4f = (ev_4f["q_max"] - ev_4f["q_min"]).view(4, n_front_envs)
                            scores_4f = qm_4f + front_betas_gpu.unsqueeze(0) * qep_4f
                            best_k = scores_4f.argmax(dim=0)
                            cands_stack = torch.stack([c0_t, c1_t, c2_t, c3_t], dim=0)
                            chosen_f = cands_stack.gather(
                                0, best_k.view(1, n_front_envs, 1).expand(1, n_front_envs, act_dim)
                            ).squeeze(0)

                            expl_mask_t = torch.as_tensor(is_expl_mask, dtype=torch.bool, device=device).unsqueeze(-1)
                            act_front_t = torch.where(expl_mask_t, chosen_f, c0_t)
                            act_t = torch.cat([act_base_t[:n_pure_front], act_front_t], dim=0)

                            best_k_np = best_k.cpu().numpy()
                            front_probe_ema = 0.995 * front_probe_ema + 0.005 * float(
                                np.mean((best_k_np[is_expl_mask] > 0).astype(np.float32))
                            )
                            adopt_new = is_expl_mask & (best_k_np == 3)
                            if np.any(adopt_new):
                                front_dir_np[adopt_new] = new_dir_np[adopt_new]
                        else:
                            act_t = act_base_t
                        act_np = act_t.cpu().numpy()
                        det_c = det_c_gpu_cur.cpu().numpy()
                        expl_dev_np = np.mean(np.square(act_np - det_c), axis=-1).astype(np.float32)
                    elif cfg.use_rollout_stage_exploration:
                        ar1_eps_t = torch.as_tensor(ar1_eps, dtype=torch.float32, device=device)
                        base_std_t = torch.clamp(lstd_c.exp(), min=cfg.min_expl_std)
                        raw_extra_t = stag_rollout_ema * env_expl_prof_gpu
                        a_cand_t = torch.tanh(mu_c + (base_std_t + raw_extra_t) * ar1_eps_t)
                        s_roll_scale = torch.sqrt(torch.minimum(ret_scale_ema, 2.0 * mad_2std_ema).pow(2) + 1.0)
                        ev_roll = critic_targ.evaluate(
                            torch.cat([s_c, s_c], dim=0),
                            torch.cat([det_c_gpu_cur, a_cand_t], dim=0),
                            val_dist,
                            s_roll_scale,
                        )
                        q_det_r, q_cand_r = ev_roll["q_min"].chunk(2, dim=0)
                        drop_denom = 0.25 * s_roll_scale + act_scale_ema + 1.0
                        q_drop_norm = F.relu(q_det_r - q_cand_r) / drop_denom
                        safety_w = torch.clamp(torch.exp(-1.25 * q_drop_norm), min=0.10, max=1.0).unsqueeze(-1)
                        act_t = torch.tanh(mu_c + (base_std_t + safety_w * raw_extra_t) * ar1_eps_t)
                        act_np = act_t.cpu().numpy()
                        det_c = det_c_gpu_cur.cpu().numpy()
                        expl_dev_np = np.mean(np.square(act_np - det_c), axis=-1).astype(np.float32)
                    else:
                        mu_np = mu_c.cpu().numpy()
                        det_c = np.tanh(mu_np)
                        std_c = np.maximum(np.exp(lstd_c.cpu().numpy()), cfg.min_expl_std)
                        act_np = np.tanh(mu_np + std_c * ar1_eps).astype(np.float32)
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
            if cfg.track_pol_arc:
                born_travel_buf[:, buffer.ptr].fill_(cum_pol_travel)
            if det_act_buf is not None and is_warm_buf is not None:
                if det_c_gpu_cur is None:
                    det_act_buf[:, buffer.ptr].zero_()
                    is_warm_buf[:, buffer.ptr].fill_(1.0)
                else:
                    det_act_buf[:, buffer.ptr].copy_(det_c_gpu_cur)
                    is_warm_buf[:, buffer.ptr].zero_()
            buffer.add_step_batch(obs_np, act_np, rew_np, nobs_np, term_np, done_np, expl_dev_np)

            hist_act_env[:, :-1] = hist_act_env[:, 1:]
            hist_act_env[:, -1] = act_np
            hist_obs_env[:, :-1] = hist_obs_env[:, 1:]
            hist_obs_env[:, -1] = robs_np
            ep_cur_step += 1
            for i in range(N_envs):
                if done_np[i]:
                    hist_obs_env[i] = robs_np[i][None, :]
                    hist_act_env[i].fill(0.0)
                    if cfg.use_clean_retrace_frontier:
                        ep_last_len[i] = max(16, int(ep_cur_step[i]))
                        ep_cur_step[i] = 0
                        if i >= n_pure_front:
                            ep_switch_step[i] = int(rng.integers(0, int(0.75 * ep_last_len[i]) + 1))
                            front_dir_np[i - n_pure_front] = rng.standard_normal((act_dim,)).astype(np.float32)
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
        "final_ret_scale": round(
            float((perc_scale_ema if cfg.use_clean_retrace_frontier else ret_scale_ema).item()), 4
        ),
        "final_mad_2std_scale": round(float(mad_2std_ema.item()), 4),
        "final_lam_phys": round(float(diag_buf[4].item()), 4),
        "final_jump_frac": round(float(diag_buf[1].item()), 4),
        "final_w_horizons": [round(float(diag_buf[5 + j].item()), 4) for j in range(4)],
        "final_alpha": round(float(diag_buf[10].item()), 5),
        "final_log_std": round(float(diag_buf[11].item()), 4),
        "critic_grad_norm": round(float(diag_buf[12].item()), 4),
        "encoder_grad_norm": round(float(diag_buf[13].item()), 4),
        "actor_grad_norm": round(float(diag_buf[14].item()), 4),
        "final_stag_rollout": round(
            float(front_probe_ema if cfg.use_clean_retrace_frontier else diag_buf[16].item()), 4
        ),
    }
    if save_result:
        save_run_result(cfg.algo_name, task_id, seed, checkpoints, asdict(cfg), extra_metrics=extra, results_root=results_root)
    return {"checkpoints": checkpoints, "extra_metrics": extra}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=str, default="humanoid")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", type=str, default="c3_clean_3step", choices=VALID_CLEAN_ARMS)
    ap.add_argument("--algo-name", type=str, default="pmcc_clean")
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--eval-interval", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--utd", type=float, default=0.125)
    ap.add_argument("--results-dir", type=str, default=None)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    if args.task not in TASK_SPECS:
        from src.eval.external_robotics_generalization import register_external_runtime_hooks

        register_external_runtime_hooks()

    upd_every = max(args.num_envs, 16)
    iters = max(1, int(round(upd_every * args.utd)))
    cfg = PMCCCleanConfig(
        algo_name=args.algo_name,
        arm=args.arm,
        batch_size=args.batch_size,
        num_envs=args.num_envs,
        update_every_env_steps=upd_every,
        iters_per_update=iters,
    )
    r_root = Path(args.results_dir) if args.results_dir is not None else RESULTS_ROOT
    train_pmcc_clean(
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
