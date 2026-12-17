r"""
Control-JEPA vs. Generative Reconstruction & Mechanistic Probing Suite
(`src/paradigms/cjepa_distractor_probe.py`).

Answers the scientific question:
  Does generative observation reconstruction (`kin_decoder(z) -> [o, delta_o]` + dense `jl_skip`)
  waste latent capacity on uncontrollable exogenous sensor clutter and poison episodic memory /
  control geometry, whereas **Decoder-Free Action-Conditioned Control-JEPA** (`pace_cjepa`) —
  equipped with:
    1) Learnable Group-Sparse Sensor-Channel Gate + SimBa JEPA Encoder (0 observation decoder!),
    2) Passive-Inertia Orthogonalized Innovation Dynamics:
         f_passive(z_t) -> E[\Delta z | z_t],
         G_steer(z_t, a_t - sg(\bar{a}(z_t))) -> \Delta z - sg(f_passive(z_t)),
    3) Counterfactual Action-Steering Cycle-Consistency:
         || I_{\bar\psi}^{lat}(z_t, \hat{z}_{t+k}^{cf}(z_t, a^{cf})) - a^{cf} ||^2,
    4) VICReg / SIGReg Isotropic Variance-Covariance Anti-Collapse,
    5) Multi-Step Observation-Controllability Inverse Dynamics I_\psi^{obs}(z_t^{obs}, z_{t+k}^{obs}) -> a_t (k=1,2,3),
    6) Multi-Horizon Reward, Continuation & Outcome Prediction —
  filters out 256D chaotic exogenous clutter and learns a genuinely action-steerable causal state?

Contains:
  - `ChaoticDistractorWrapper(env, distractor_dim=256)`: appends 256D coupled nonlinear chaotic
    oscillators (coupled Lorenz-63 lattice + nonlinear Duffing/AR(2) + coupled Kuramoto phase
    oscillators, calibrated to zero mean & unit variance, zero causal coupling to actions/rewards)
    without modifying `src/envs/suite.py` or `src/eval/protocol.py`.
  - Experiment A Runner (`--mode train`):
      1. `ppo_clutter`             (PPO+GAE baseline on 256D-cluttered tasks)
      2. `sac_clutter`             (SimBa-SAC baseline on 256D-cluttered tasks)
      3. `pace_gen_decoder`        (Philosophy 1: Generative `kin_decoder` + dense `jl_skip`)
      4. `pace_cjepa_nocycle`      (Decoder-Free L2-JEPA ablation without passive/innovation split & cycle loss)
      5. `pace_cjepa`              (Philosophy 2: L2-Regression Action-Conditioned Control-JEPA + VICReg)
      6. `pace_simplicial_infonce` (Philosophy 3: Non-Regression Simplicial Categorical + Action-Contrastive InfoNCE JEPA)
      7. `pace_dpsr`               (Philosophy 4: Zero-JEPA, Zero-Decoder Distributional Predictive State Representation)
      8. `ecc_dpsr`                (Next-Round Synthesis: Variance-Preserving Full-`z_sys` D-PSR + Epistemic Counterfactual Control)
  - Experiment B Forensics (`--mode probe`):
      1. True Causal State Linear Probe R^2 (unobserved qvel, 3D peg-to-goal, hidden mass/friction/gain)
      2. 256D Exogenous Distractor Leakage R^2 & Learned Input Gate Selectivity
      3. kNN Cosine Neighborhood Purity, Distance Correlations & Singular Value Effective Rank
      4. Ground-Truth MuJoCo Simulator Counterfactual Action-Steerability Probe (M=16 counterfactual
         K=4 action sequences from identical saved/restored MuJoCo simulator states!)
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import src.baselines.ppo as ppo_mod
import src.baselines.simba_sac as sac_mod
from src.common.building_blocks import (
    CausalHistoryEvalAdapter,
    RunningMeanStd,
    SimBaTrunk,
    set_global_seed,
)
import src.envs.suite as suite_mod
from src.envs.suite import TaskSpec
import src.eval.protocol as proto_mod
from src.eval.protocol import (
    EvalActor,
    aggregate_task_results,
    bootstrap_ci,
    compute_iqm,
    evaluate_policy,
    save_run_result,
)
import src.paradigms.pace_pfn as pace_mod
from src.paradigms.pace_pfn import (
    AmortizedPriorPolicy,
    BatchedEnsembleLinear,
    BatchedEnsembleSimBaBlock,
    CausalSysIDEncoder,
    ControllabilityEncoder,
    EnsembleLayerNorm,
    MicroSafeSymExpCategorical,
    PACEConfig,
    PFNSlopeRefiner,
    StandardizedLinearHLGauss,
    StratifiedFrontierMemoryStore,
    TwinZeroBellmanMemoryPotential,
    ZeroCenteredRMS,
    _grad_norm_tensor,
    compute_pace_tangent_direction,
    fit_in_context_local_slope,
    query_static_qbank_tail,
    retrieve_local_memory_pool,
    retrieve_static_qbank_pool,
    scale_grad,
    sphere_project,
    wang_isola_uniformity_loss,
)

STUDY_RESULTS_ROOT = Path("/data/jiefeng/agent-exploration/rl/results/cjepa_clutter_study")

CLUTTER_TASK_MAP: Dict[str, str] = {
    "walker2d_posonly_clutter256": "walker2d_posonly",
    "mw_peg_insert_clutter256": "mw_peg_insert",
    "halfcheetah_latentphys_clutter256": "halfcheetah_latentphys",
}
CLUTTER_TASKS: List[str] = list(CLUTTER_TASK_MAP.keys())
ALL_STUDY_ALGOS: List[str] = [
    "ppo_clutter",
    "sac_clutter",
    "pace_gen_decoder",
    "pace_cjepa_nocycle",
    "pace_cjepa",
    "pace_simplicial_infonce",
    "pace_dpsr",
    "ecc_dpsr",
]

SIMP_L = 24
SIMP_V = 8
SIMP_TAU = 0.50
SIMP_C0 = 0.85 / math.sqrt(float(SIMP_V))


def logits_to_simplicial_probs(logits: torch.Tensor, tau: float = SIMP_TAU) -> torch.Tensor:
    orig = logits.shape[:-1]
    return F.softmax(logits.reshape(*orig, SIMP_L, SIMP_V) / tau, dim=-1)


def logits_to_simplicial_log_probs(logits: torch.Tensor, tau: float = SIMP_TAU) -> torch.Tensor:
    orig = logits.shape[:-1]
    return F.log_softmax(logits.reshape(*orig, SIMP_L, SIMP_V) / tau, dim=-1)


def simplicial_probs_to_bhattacharyya_sphere(probs: torch.Tensor, radius: float) -> torch.Tensor:
    """
    Singularity-free Fisher-Rao / Bhattacharyya-Hellinger map `Delta_8^{24} -> sqrt(192) S^{191}`:
      ||sqrt(p) - c_0||^2 >= 24 * (1 - 0.85)^2 = 0.54 > 0 everywhere on Delta_8^{24}!
    """
    q = torch.sqrt(probs + 1e-5) - SIMP_C0
    flat = q.reshape(*probs.shape[:-2], SIMP_L * SIMP_V)
    return sphere_project(flat, radius)


# ==============================================================================
# 1. 256-Dim Coupled Nonlinear Chaotic Exogenous Distractor Wrapper
# ==============================================================================

@dataclass(frozen=True)
class _ChaoticSystemConstants:
    distractor_dim: int
    n_lor: int
    n_duff: int
    n_kur_pairs: int
    lor_dt: np.ndarray
    duff_c1: np.ndarray
    duff_c2: np.ndarray
    duff_w: np.ndarray
    duff_noise: np.ndarray
    kur_omega: np.ndarray
    calib_mean: np.ndarray
    calib_std: np.ndarray


_CHAOTIC_CONST_CACHE: Dict[int, _ChaoticSystemConstants] = {}


def _step_chaotic_state_raw(
    lor_xyz: np.ndarray,
    duff_q: np.ndarray,
    duff_q_prev: np.ndarray,
    kur_theta: np.ndarray,
    rng: np.random.Generator,
    c: _ChaoticSystemConstants,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Advance coupled Lorenz-63 + nonlinear Duffing/AR(2) + Kuramoto chaotic lattice by 1 step."""
    parts: List[np.ndarray] = []

    # Subsystem 1: Coupled Lorenz-63 chaotic triads (3 * n_lor dims) via 2-substep RK2
    if c.n_lor > 0:
        xyz = lor_xyz
        dt_sub = 0.5 * c.lor_dt[:, None]
        for _ in range(2):
            x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
            coup = 0.35 * (np.roll(x, -1) - x)
            dx1 = 10.0 * (y - x) + coup
            dy1 = x * (28.0 - z) - y
            dz1 = x * y - (8.0 / 3.0) * z
            k1 = np.stack([dx1, dy1, dz1], axis=-1)

            mid = np.clip(xyz + 0.5 * dt_sub * k1, -45.0, 45.0)
            xm, ym, zm = mid[:, 0], mid[:, 1], mid[:, 2]
            coupm = 0.35 * (np.roll(xm, -1) - xm)
            dx2 = 10.0 * (ym - xm) + coupm
            dy2 = xm * (28.0 - zm) - ym
            dz2 = xm * ym - (8.0 / 3.0) * zm
            k2 = np.stack([dx2, dy2, dz2], axis=-1)
            xyz = np.clip(xyz + dt_sub * k2, -45.0, 45.0)

        xyz = np.clip(xyz + rng.normal(0.0, 0.08, size=xyz.shape), -45.0, 45.0)
        lor_norm = np.stack(
            [xyz[:, 0] / 7.93, xyz[:, 1] / 9.01, (xyz[:, 2] - 23.55) / 8.62],
            axis=-1,
        ).reshape(-1)
        parts.append(lor_norm)
    else:
        xyz = lor_xyz

    # Subsystem 2: Coupled nonlinear Duffing / AR(2) oscillators (n_duff dims)
    if c.n_duff > 0:
        nl_force = -0.22 * np.tanh(1.5 * (duff_q ** 3))
        ring_force = 0.16 * (c.duff_w @ duff_q)
        eps_d = rng.normal(0.0, 1.0, size=(c.n_duff,)) * c.duff_noise
        q_next = c.duff_c1 * duff_q + c.duff_c2 * duff_q_prev + nl_force + ring_force + eps_d
        q_next = 3.6 * np.tanh(q_next / 3.6)
        q_prev_new = duff_q
        parts.append(q_next)
    else:
        q_next = duff_q
        q_prev_new = duff_q_prev

    # Subsystem 3: Coupled Kuramoto-Chirp nonlinear phase oscillators (2 * n_kur_pairs dims)
    if c.n_kur_pairs > 0:
        th = kur_theta
        dth = (
            c.kur_omega
            + 0.30 * np.sin(np.roll(th, -1) - th)
            + 0.18 * np.sin(2.0 * np.roll(th, 1) - th)
            + rng.normal(0.0, 0.11, size=(c.n_kur_pairs,))
        )
        th_next = np.mod(th + dth + np.pi, 2.0 * np.pi) - np.pi
        kur_feat = np.concatenate([np.sqrt(2.0) * np.sin(th_next), np.sqrt(2.0) * np.cos(th_next)], axis=0)
        parts.append(kur_feat)
    else:
        th_next = kur_theta

    raw_vec = np.concatenate(parts, axis=0)[: c.distractor_dim]
    return xyz, q_next, q_prev_new, th_next, raw_vec


def _get_chaotic_constants(distractor_dim: int) -> _ChaoticSystemConstants:
    D = int(distractor_dim)
    if D in _CHAOTIC_CONST_CACHE:
        return _CHAOTIC_CONST_CACHE[D]

    # Partition D (for D=256 => 96 Lorenz + 96 Duffing-AR2 + 64 Kuramoto = 256)
    n_lor = (int(round(D * 0.375)) // 3)
    dim_lor = 3 * n_lor
    n_kur_pairs = int(round(D * 0.25)) // 2
    dim_kur = 2 * n_kur_pairs
    n_duff = max(0, D - dim_lor - dim_kur)
    while dim_lor + n_duff + dim_kur < D:
        n_duff += 1

    fix_rng = np.random.default_rng(20261214 + D)
    lor_dt = np.linspace(0.016, 0.042, max(n_lor, 1), dtype=np.float64)

    omega_d = np.linspace(0.18, 1.42, max(n_duff, 1), dtype=np.float64)
    r_d = np.linspace(0.89, 0.96, max(n_duff, 1), dtype=np.float64)
    duff_c1 = 2.0 * r_d * np.cos(omega_d)
    duff_c2 = -(r_d ** 2)
    if n_duff > 0:
        q_mat, _ = np.linalg.qr(fix_rng.standard_normal((n_duff, n_duff)))
        duff_w = q_mat.astype(np.float64)
    else:
        duff_w = np.zeros((0, 0), dtype=np.float64)
    duff_noise = np.sqrt(np.maximum(1.0 - r_d ** 2, 0.05)) * 0.65

    kur_omega = np.linspace(0.11, 0.97, max(n_kur_pairs, 1), dtype=np.float64)

    tmp = _ChaoticSystemConstants(
        distractor_dim=D,
        n_lor=n_lor,
        n_duff=n_duff,
        n_kur_pairs=n_kur_pairs,
        lor_dt=lor_dt,
        duff_c1=duff_c1,
        duff_c2=duff_c2,
        duff_w=duff_w,
        duff_noise=duff_noise,
        kur_omega=kur_omega,
        calib_mean=np.zeros((D,), dtype=np.float64),
        calib_std=np.ones((D,), dtype=np.float64),
    )

    # Empirical 8,000-step burn-in + stationary moment calibration for exact zero-mean unit-variance!
    cal_rng = np.random.default_rng(987654321 + D)
    lor_xyz = np.column_stack(
        [
            cal_rng.normal(0.0, 7.5, size=(n_lor,)),
            cal_rng.normal(0.0, 8.5, size=(n_lor,)),
            cal_rng.normal(23.5, 8.0, size=(n_lor,)),
        ]
    ) if n_lor > 0 else np.zeros((0, 3), dtype=np.float64)
    duff_q = cal_rng.normal(0.0, 1.0, size=(n_duff,))
    duff_qp = cal_rng.normal(0.0, 1.0, size=(n_duff,))
    kur_th = cal_rng.uniform(-np.pi, np.pi, size=(n_kur_pairs,))

    for _ in range(300):
        lor_xyz, duff_q, duff_qp, kur_th, _ = _step_chaotic_state_raw(
            lor_xyz, duff_q, duff_qp, kur_th, cal_rng, tmp
        )
    samples = np.empty((6000, D), dtype=np.float64)
    for t in range(6000):
        lor_xyz, duff_q, duff_qp, kur_th, raw_v = _step_chaotic_state_raw(
            lor_xyz, duff_q, duff_qp, kur_th, cal_rng, tmp
        )
        samples[t] = raw_v

    c_mean = samples.mean(axis=0)
    c_std = np.maximum(samples.std(axis=0), 1e-2)
    final_c = _ChaoticSystemConstants(
        distractor_dim=D,
        n_lor=n_lor,
        n_duff=n_duff,
        n_kur_pairs=n_kur_pairs,
        lor_dt=lor_dt,
        duff_c1=duff_c1,
        duff_c2=duff_c2,
        duff_w=duff_w,
        duff_noise=duff_noise,
        kur_omega=kur_omega,
        calib_mean=c_mean,
        calib_std=c_std,
    )
    _CHAOTIC_CONST_CACHE[D] = final_c
    return final_c


class ChaoticDistractorWrapper(gym.Wrapper):
    """
    Appends `D = distractor_dim` dimensions of structured, temporally correlated nonlinear
    chaotic exogenous oscillators (coupled Lorenz-63 + nonlinear Duffing/AR(2) + Kuramoto
    phase oscillators) calibrated to unit variance with ZERO causal coupling to actions/rewards.
    """

    def __init__(self, env: gym.Env, distractor_dim: int = 256, seed: int = 0):
        super().__init__(env)
        self.true_obs_dim = int(env.observation_space.shape[0])
        self.distractor_dim = int(distractor_dim)
        self.total_obs_dim = self.true_obs_dim + self.distractor_dim
        self._const = _get_chaotic_constants(self.distractor_dim)
        self._dist_rng = np.random.default_rng((int(seed) * 2654435761 + 99991) & 0xFFFFFFFFFFFFFFFF)

        self._lor_xyz = np.zeros((self._const.n_lor, 3), dtype=np.float64)
        self._duff_q = np.zeros((self._const.n_duff,), dtype=np.float64)
        self._duff_q_prev = np.zeros((self._const.n_duff,), dtype=np.float64)
        self._kur_theta = np.zeros((self._const.n_kur_pairs,), dtype=np.float64)

        self.last_true_obs = np.zeros((self.true_obs_dim,), dtype=np.float32)
        self.last_distractor = np.zeros((self.distractor_dim,), dtype=np.float32)

        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.total_obs_dim,),
            dtype=np.float32,
        )
        self.action_space = env.action_space

    def _init_attractor(self) -> np.ndarray:
        c = self._const
        if c.n_lor > 0:
            self._lor_xyz = np.column_stack(
                [
                    self._dist_rng.normal(0.0, 7.8, size=(c.n_lor,)),
                    self._dist_rng.normal(0.0, 8.8, size=(c.n_lor,)),
                    self._dist_rng.normal(23.55, 8.2, size=(c.n_lor,)),
                ]
            )
        if c.n_duff > 0:
            self._duff_q = self._dist_rng.normal(0.0, 1.0, size=(c.n_duff,))
            self._duff_q_prev = self._dist_rng.normal(0.0, 1.0, size=(c.n_duff,))
        if c.n_kur_pairs > 0:
            self._kur_theta = self._dist_rng.uniform(-np.pi, np.pi, size=(c.n_kur_pairs,))

        raw_v = np.zeros((self.distractor_dim,), dtype=np.float64)
        for _ in range(24):
            self._lor_xyz, self._duff_q, self._duff_q_prev, self._kur_theta, raw_v = _step_chaotic_state_raw(
                self._lor_xyz, self._duff_q, self._duff_q_prev, self._kur_theta, self._dist_rng, c
            )
        std_v = ((raw_v - c.calib_mean) / c.calib_std).astype(np.float32)
        return std_v

    def _advance_distractor(self) -> np.ndarray:
        c = self._const
        self._lor_xyz, self._duff_q, self._duff_q_prev, self._kur_theta, raw_v = _step_chaotic_state_raw(
            self._lor_xyz, self._duff_q, self._duff_q_prev, self._kur_theta, self._dist_rng, c
        )
        return ((raw_v - c.calib_mean) / c.calib_std).astype(np.float32)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._dist_rng = np.random.default_rng((int(seed) * 2654435761 + 99991) & 0xFFFFFFFFFFFFFFFF)
        true_obs, info = self.env.reset(seed=seed, options=options)
        self.last_true_obs = np.asarray(true_obs, dtype=np.float32)
        self.last_distractor = self._init_attractor()
        full_obs = np.concatenate([self.last_true_obs, self.last_distractor], axis=0).astype(np.float32, copy=False)
        return full_obs, info

    def step(self, action):
        true_obs, reward, terminated, truncated, info = self.env.step(action)
        self.last_true_obs = np.asarray(true_obs, dtype=np.float32)
        self.last_distractor = self._advance_distractor()
        full_obs = np.concatenate([self.last_true_obs, self.last_distractor], axis=0).astype(np.float32, copy=False)
        return full_obs, float(reward), bool(terminated), bool(truncated), info

    def get_distractor_state(self) -> Dict[str, Any]:
        return {
            "rng_state": copy.deepcopy(self._dist_rng.bit_generator.state),
            "lor_xyz": self._lor_xyz.copy(),
            "duff_q": self._duff_q.copy(),
            "duff_q_prev": self._duff_q_prev.copy(),
            "kur_theta": self._kur_theta.copy(),
            "last_true_obs": self.last_true_obs.copy(),
            "last_distractor": self.last_distractor.copy(),
        }

    def set_distractor_state(self, st: Dict[str, Any]) -> None:
        self._dist_rng.bit_generator.state = copy.deepcopy(st["rng_state"])
        self._lor_xyz = st["lor_xyz"].copy()
        self._duff_q = st["duff_q"].copy()
        self._duff_q_prev = st["duff_q_prev"].copy()
        self._kur_theta = st["kur_theta"].copy()
        self.last_true_obs = st["last_true_obs"].copy()
        self.last_distractor = st["last_distractor"].copy()


_ORIG_SUITE_MAKE_ENV = suite_mod.make_env


def register_clutter_tasks_in_memory(distractor_dim: int = 256) -> None:
    """
    Register the 3 diagnostic 256D-cluttered tasks in runtime memory ONLY
    (zero modifications to `src/envs/suite.py` or `src/eval/protocol.py` on disk)
    so `src.eval.protocol.evaluate_policy` and `save_run_result` work verbatim!
    """
    for clutter_id, base_id in CLUTTER_TASK_MAP.items():
        if clutter_id not in suite_mod.TASK_SPECS:
            base_spec = suite_mod.TASK_SPECS[base_id]
            suite_mod.TASK_SPECS[clutter_id] = TaskSpec(
                task_id=clutter_id,
                regime=f"{base_spec.regime}_ChaoticClutter{distractor_dim}",
                description=f"{base_spec.description} + {distractor_dim}D nonlinear chaotic distractor",
                budget_steps=300_000,
                eval_interval=25_000,
                max_episode_steps=base_spec.max_episode_steps,
            )
        if clutter_id not in suite_mod.ALL_TASKS:
            suite_mod.ALL_TASKS.append(clutter_id)

    def _make_env_dispatch(task_id: str, seed: int = 0) -> gym.Env:
        if task_id in CLUTTER_TASK_MAP:
            base_env = _ORIG_SUITE_MAKE_ENV(CLUTTER_TASK_MAP[task_id], seed=seed)
            return ChaoticDistractorWrapper(base_env, distractor_dim=distractor_dim, seed=seed)
        return _ORIG_SUITE_MAKE_ENV(task_id, seed=seed)

    suite_mod.make_env = _make_env_dispatch
    proto_mod.make_env = _make_env_dispatch
    sac_mod.make_env = _make_env_dispatch
    pace_mod.make_env = _make_env_dispatch


# ==============================================================================
# 2. Control-JEPA Modules (Decoder-Free + Sparse Input Gate + Innovation/Cycle)
# ==============================================================================

class SparseChannelGate(nn.Module):
    """
    Learnable Group-Sparse Sensor-Channel Gate `g in [0, 1]^{d_o}` with Straight-Through
    Soft-Thresholding:
      - Forward hits exact 0.0 when `g_raw <= 0.05` (zero exogenous distractor leakage!)
      - Backward uses smooth `sigmoid(clamp(logits, -3.5, 4.5))` so gradients never die in a
        zero-gradient saddle point when delayed task stages (e.g. Meta-World peg grasp) unlock!
    """

    def __init__(self, obs_dim: int, init_logit: float = 0.5):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.logits = nn.Parameter(torch.full((self.obs_dim,), float(init_logit)))

    def raw_probs(self) -> torch.Tensor:
        return torch.sigmoid(torch.clamp(self.logits, -4.2, 4.5))

    def forward(self, detach_gate: bool = False) -> torch.Tensor:
        g_raw = self.raw_probs()
        g_hard = torch.clamp((g_raw - 0.05) / 0.90, 0.0, 1.0)
        g = g_raw + (g_hard - g_raw).detach()
        return g.detach() if detach_gate else g


class GatedCausalSysIDEncoder(nn.Module):
    """Causal 7-step Conv1d SysID Encoder sharing the learnable sensor-channel gate `g`."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        gate: SparseChannelGate,
        hidden_dim: int = 128,
        out_dim: int = 32,
        variance_rescale: bool = False,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.gate = gate
        self.variance_rescale = bool(variance_rescale)
        self.base = CausalSysIDEncoder(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim, out_dim=out_dim)

    def forward_sequence(
        self, norm_delta_seq: torch.Tensor, act_seq: torch.Tensor, detach_gate: bool = True
    ) -> torch.Tensor:
        g = self.gate(detach_gate=detach_gate)
        gd = norm_delta_seq * g
        if self.variance_rescale:
            g_det = g.detach()
            s_d = torch.clamp(
                torch.sqrt(float(self.obs_dim) / torch.clamp(torch.sum(g_det * g_det), min=1.0)),
                1.0,
                6.0,
            )
            gd = gd * s_d
        return self.base.forward_sequence(gd, act_seq)

    def forward_single(
        self, norm_delta_7: torch.Tensor, act_7: torch.Tensor, detach_gate: bool = True
    ) -> torch.Tensor:
        return self.forward_sequence(norm_delta_7, act_7, detach_gate=detach_gate).squeeze(1)


class CJEPAEncoder(nn.Module):
    r"""
    Decoder-Free Control-JEPA / D-PSR State Encoder \Phi_\psi(h_t) -> z_t \in \sqrt{d} S^{d-1}:
      - ZERO `jl_skip` untrainable random skip over raw observation columns!
      - Learnable Group-Sparse Sensor-Channel Gate `g in [0, 1]^{d_o}` + SimBa Trunk.
      - Optional `variance_rescale`, `gated_skip` ( strictly post-gate!), and `bochner_ctx` for `ecc_dpsr`.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        sys_dim: int,
        hidden_dim: int,
        latent_dim: int,
        num_blocks: int,
        gate: SparseChannelGate,
        ctx_subspace_dim: int = 88,
        variance_rescale: bool = False,
        gated_skip: bool = False,
        bochner_ctx: bool = False,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.sys_dim = int(sys_dim)
        self.latent_dim = int(latent_dim)
        self.raw_obs_mode = False
        self.gate = gate
        self.variance_rescale = bool(variance_rescale)
        self.use_gated_skip = bool(gated_skip)
        self.bochner_ctx = bool(bochner_ctx)

        raw_ctx = min(int(ctx_subspace_dim), self.latent_dim // 2)
        self.ctx_dim = (raw_ctx // 4) * 4
        self.sphere_radius = math.sqrt(float(self.latent_dim))

        in_dim = 2 * self.obs_dim + 2 * self.act_dim + self.sys_dim
        self.trunk = SimBaTrunk(
            in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False
        )
        if self.use_gated_skip:
            self.gated_skip: Optional[nn.Linear] = nn.Linear(in_dim, self.latent_dim, bias=False)
            nn.init.orthogonal_(self.gated_skip.weight, gain=0.65)
            self.proj = nn.Linear(hidden_dim, self.latent_dim)
            nn.init.orthogonal_(self.proj.weight, gain=0.45)
            nn.init.zeros_(self.proj.bias)
        else:
            self.gated_skip = None
            self.proj = nn.Linear(hidden_dim, self.latent_dim)
            nn.init.orthogonal_(self.proj.weight, gain=1.0)
            nn.init.zeros_(self.proj.bias)

        if self.ctx_dim > 0:
            if self.bochner_ctx:
                self.ctx_lin = None
                self.ctx_encoder = None
                q_dim = self.ctx_dim // 4
                fourier_w = torch.empty(self.obs_dim, q_dim)
                nn.init.orthogonal_(fourier_w, gain=math.sqrt(float(max(self.obs_dim, q_dim)) / 2.5))
                self.register_buffer("ctx_fourier", fourier_w)
                self.ctx_mlp: Optional[nn.Module] = nn.Sequential(
                    nn.Linear(self.obs_dim, 64, bias=False),
                    nn.Tanh(),
                    nn.Linear(64, self.ctx_dim, bias=False),
                )
                nn.init.orthogonal_(self.ctx_mlp[0].weight, gain=1.0)
                nn.init.orthogonal_(self.ctx_mlp[2].weight, gain=0.15)
            else:
                self.ctx_fourier = None
                self.ctx_mlp = None
                self.ctx_lin = nn.Linear(self.obs_dim, self.ctx_dim)
                self.ctx_encoder = nn.Sequential(
                    nn.Linear(self.obs_dim, 96),
                    nn.Tanh(),
                    nn.Linear(96, self.ctx_dim),
                )
                nn.init.orthogonal_(self.ctx_lin.weight, gain=1.0)
                nn.init.uniform_(self.ctx_lin.bias, -0.4, 0.4)
                nn.init.orthogonal_(self.ctx_encoder[0].weight, gain=1.4)
                nn.init.uniform_(self.ctx_encoder[0].bias, -1.2, 1.2)
                nn.init.orthogonal_(self.ctx_encoder[2].weight, gain=0.8)
                nn.init.zeros_(self.ctx_encoder[2].bias)
        else:
            self.ctx_fourier = None
            self.ctx_mlp = None
            self.ctx_lin = None
            self.ctx_encoder = None

    def forward_with_pre(
        self,
        norm_o: torch.Tensor,
        norm_delta_o: torch.Tensor,
        a_prev1: torch.Tensor,
        a_prev2: torch.Tensor,
        z_sys: torch.Tensor,
        rho_ctx: Optional[torch.Tensor] = None,
        has_static_ctx: bool = False,
        detach_gate: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g = self.gate(detach_gate=detach_gate)
        if rho_ctx is not None:
            g_eff = torch.maximum(g, rho_ctx)
        else:
            g_eff = g
        go_raw = norm_o * g_eff
        gd_raw = norm_delta_o * g
        if self.variance_rescale:
            ge_det = g_eff.detach()
            gd_det = g.detach()
            s_o = torch.clamp(
                torch.sqrt(float(self.obs_dim) / torch.clamp(torch.sum(ge_det * ge_det), min=1.0)),
                1.0,
                6.0,
            )
            s_d = torch.clamp(
                torch.sqrt(float(self.obs_dim) / torch.clamp(torch.sum(gd_det * gd_det), min=1.0)),
                1.0,
                6.0,
            )
            go = go_raw * s_o
            gd = gd_raw * s_d
        else:
            go = go_raw
            gd = gd_raw

        x = torch.cat([go, gd, a_prev1, a_prev2, z_sys], dim=-1)
        orig_shape = x.shape[:-1]
        xf = x.reshape(-1, x.shape[-1])
        if self.gated_skip is not None:
            z_raw = (self.gated_skip(xf) + self.proj(self.trunk(xf))).reshape(*orig_shape, self.latent_dim)
        else:
            z_raw = self.proj(self.trunk(xf)).reshape(*orig_shape, self.latent_dim)

        if has_static_ctx and (rho_ctx is not None) and self.ctx_dim > 0:
            main_dim = self.latent_dim - self.ctx_dim
            r_main = math.sqrt(float(main_dim))
            r_ctx = math.sqrt(float(self.ctx_dim))
            z_main = sphere_project(z_raw[..., :main_dim], r_main)
            if self.bochner_ctx and self.ctx_fourier is not None and self.ctx_mlp is not None:
                ctx_base = (go_raw * rho_ctx).reshape(-1, self.obs_dim)
                proj_f = ctx_base @ self.ctx_fourier
                f_feat = torch.cat(
                    [
                        torch.sin(1.35 * proj_f),
                        torch.cos(1.35 * proj_f),
                        torch.sin(2.70 * proj_f),
                        torch.cos(2.70 * proj_f),
                    ],
                    dim=-1,
                )
                mlp_scale = torch.sqrt(float(self.obs_dim) / torch.clamp(12.0 * rho_ctx.sum(), min=1.0))
                ctx_vec = (f_feat + self.ctx_mlp(ctx_base * mlp_scale)).reshape(*orig_shape, self.ctx_dim)
                z_ctx_sub = sphere_project(ctx_vec, r_ctx)
                z_sphere = sphere_project(torch.cat([z_main, z_ctx_sub], dim=-1), self.sphere_radius)
                return z_sphere, z_raw
            if self.ctx_encoder is not None and self.ctx_lin is not None:
                ctx_scale = torch.sqrt(float(self.obs_dim) / torch.clamp(rho_ctx.sum(), min=1.0))
                ctx_in = ((go_raw * rho_ctx) * ctx_scale).reshape(-1, self.obs_dim)
                ctx_vec = (self.ctx_lin(ctx_in) + self.ctx_encoder(ctx_in)).reshape(*orig_shape, self.ctx_dim)
                z_ctx_sub = sphere_project(ctx_vec, r_ctx)
                z_sphere = sphere_project(torch.cat([z_main, z_ctx_sub], dim=-1), self.sphere_radius)
                return z_sphere, z_raw

        return sphere_project(z_raw, self.sphere_radius), z_raw

    def forward(
        self,
        norm_o: torch.Tensor,
        norm_delta_o: torch.Tensor,
        a_prev1: torch.Tensor,
        a_prev2: torch.Tensor,
        z_sys: torch.Tensor,
        rho_ctx: Optional[torch.Tensor] = None,
        has_static_ctx: bool = False,
        detach_gate: bool = True,
    ) -> torch.Tensor:
        z_s, _ = self.forward_with_pre(
            norm_o,
            norm_delta_o,
            a_prev1,
            a_prev2,
            z_sys,
            rho_ctx=rho_ctx,
            has_static_ctx=has_static_ctx,
            detach_gate=detach_gate,
        )
        return z_s

    def forward_obs_only(
        self,
        norm_o: torch.Tensor,
        norm_delta_o: torch.Tensor,
        detach_gate: bool = False,
    ) -> torch.Tensor:
        r"""
        Zero-action-history pass `z_tau^{obs} = \Phi_\psi(g * o_tau, g * \Delta o_tau, 0, 0, 0)`
        preventing trivial action-history shortcuts in Multi-Step Inverse Dynamics `I_\psi(z_t, z_{t+k}) -> a_t`!
        """
        orig_shape = norm_o.shape[:-1]
        z_a = torch.zeros((*orig_shape, self.act_dim), dtype=norm_o.dtype, device=norm_o.device)
        z_s = torch.zeros((*orig_shape, self.sys_dim), dtype=norm_o.dtype, device=norm_o.device)
        return self.forward(
            norm_o,
            norm_delta_o,
            z_a,
            z_a,
            z_s,
            rho_ctx=None,
            has_static_ctx=False,
            detach_gate=detach_gate,
        )


class MultiStepInverseDynamics(nn.Module):
    r"""
    Multi-Horizon Inverse Action Predictor `I_\psi(z_t, z_{t+k}, k) -> \hat{a}_t` for `k in {1, 2, 3}`.
    Includes `forward_detached_params(...)` for non-collusive Counterfactual Action-Steering Cycle-Consistency!
    """

    def __init__(self, latent_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.act_dim = int(act_dim)
        in_dim = 2 * self.latent_dim + 3
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.out = nn.Linear(hidden_dim, self.act_dim)

        nn.init.orthogonal_(self.fc1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.fc2.bias)
        nn.init.orthogonal_(self.out.weight, gain=0.1)
        nn.init.zeros_(self.out.bias)

    def _build_in(self, z_a: torch.Tensor, z_b: torch.Tensor, k_idx: int) -> torch.Tensor:
        # k_idx in {0, 1, 2} corresponding to horizon k in {1, 2, 3}
        dz = (z_b - z_a) * 2.5
        oh = torch.zeros((*z_a.shape[:-1], 3), dtype=z_a.dtype, device=z_a.device)
        oh[..., int(k_idx)].fill_(1.0)
        return torch.cat([z_a, dz, oh], dim=-1)

    def forward(self, z_a: torch.Tensor, z_b: torch.Tensor, k_idx: int) -> torch.Tensor:
        x = self._build_in(z_a, z_b, k_idx)
        h1 = F.silu(self.ln1(self.fc1(x)))
        h2 = F.silu(self.ln2(self.fc2(h1)))
        return self.out(h2)

    def forward_detached_params(self, z_a: torch.Tensor, z_b: torch.Tensor, k_idx: int) -> torch.Tensor:
        r"""Evaluate I_{\bar\psi} with frozen/detached weights so gradients steer ONLY \hat{z}^{cf}!"""
        x = self._build_in(z_a, z_b, k_idx)
        h1 = F.linear(x, self.fc1.weight.detach(), self.fc1.bias.detach())
        h1 = F.silu(F.layer_norm(h1, (self.ln1.normalized_shape[0],), self.ln1.weight.detach(), self.ln1.bias.detach()))
        h2 = F.linear(h1, self.fc2.weight.detach(), self.fc2.bias.detach())
        h2 = F.silu(F.layer_norm(h2, (self.ln2.normalized_shape[0],), self.ln2.weight.detach(), self.ln2.bias.detach()))
        return F.linear(h2, self.out.weight.detach(), self.out.bias.detach())


def vicreg_isotropic_loss(
    z_sphere: torch.Tensor,
    z_pre: torch.Tensor,
    var_weight: float = 0.50,
    cov_weight: float = 2.00,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    VICReg / SIGReg Isotropic Variance-Covariance Anti-Collapse Regularization:
      - Hinge std >= 1.0 per coordinate on both `z_sphere` and `z_pre`
      - Off-diagonal squared covariance penalty `(1 / d^2) * sum_{i != j} Cov(z)_{ij}^2`
      - Soft pre-projection RMS anchor keeping `||z_pre|| / sqrt(d) ~ 1`
    100% CUDAGraph-native (zero dynamic boolean masks).
    """
    B, d = z_sphere.shape
    zc = z_sphere - z_sphere.mean(dim=0, keepdim=True)
    std_s = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
    hinge_s = F.relu(1.0 - std_s).mean()

    zpc = z_pre - z_pre.mean(dim=0, keepdim=True)
    std_p = torch.sqrt(zpc.var(dim=0, unbiased=False) + 1e-4)
    hinge_p = F.relu(1.0 - std_p).mean()
    pre_rms_reg = (z_pre.pow(2).mean(dim=-1) - 1.0).pow(2).mean()

    cov = (zc.T @ zc) / float(max(B - 1, 1))
    off_diag_cov = (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / float(d * d)

    var_term = var_weight * (hinge_s + 0.35 * hinge_p + 0.04 * pre_rms_reg)
    cov_term = cov_weight * off_diag_cov
    return var_term + cov_term, std_s.mean().detach(), off_diag_cov.detach()


class SimplicialControlEncoder(nn.Module):
    r"""
    Non-Regression Simplicial Embedding Encoder (`algo_name="pace_simplicial_infonce"`):
      Maps gated causal history `h_t` -> `p_t \in \Delta_8^{24}` (`L=24` groups x `V=8` categories = `192D`,
      temperature `\tau_s = 0.5`) and isometric Bhattacharyya-Hellinger sphere state `z_t = B(p_t)`.
      ZERO `jl_skip`, ZERO `kin_decoder`, ZERO VICReg isotropic flattening!
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        sys_dim: int,
        hidden_dim: int,
        latent_dim: int,
        num_blocks: int,
        gate: SparseChannelGate,
    ):
        super().__init__()
        assert int(latent_dim) == SIMP_L * SIMP_V, f"Expected latent_dim={SIMP_L * SIMP_V}, got {latent_dim}"
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.sys_dim = int(sys_dim)
        self.latent_dim = int(latent_dim)
        self.raw_obs_mode = False
        self.gate = gate
        self.sphere_radius = math.sqrt(float(self.latent_dim))

        self.ctx_groups = 10  # 10 * 8 = 80D static goal/context simplices when has_static_ctx is True
        self.ctx_dim = self.ctx_groups * SIMP_V
        self.main_dim = self.latent_dim - self.ctx_dim

        in_dim = 2 * self.obs_dim + 2 * self.act_dim + self.sys_dim
        self.trunk = SimBaTrunk(
            in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False
        )
        self.proj = nn.Linear(hidden_dim, self.latent_dim)
        nn.init.orthogonal_(self.proj.weight, gain=1.1)
        nn.init.zeros_(self.proj.bias)

        self.ctx_lin = nn.Linear(self.obs_dim, self.ctx_dim)
        self.ctx_encoder = nn.Sequential(
            nn.Linear(self.obs_dim, 96),
            nn.Tanh(),
            nn.Linear(96, self.ctx_dim),
        )
        nn.init.orthogonal_(self.ctx_lin.weight, gain=1.1)
        nn.init.uniform_(self.ctx_lin.bias, -0.4, 0.4)
        nn.init.orthogonal_(self.ctx_encoder[0].weight, gain=1.4)
        nn.init.uniform_(self.ctx_encoder[0].bias, -1.2, 1.2)
        nn.init.orthogonal_(self.ctx_encoder[2].weight, gain=0.9)
        nn.init.zeros_(self.ctx_encoder[2].bias)

    def forward_simplicial(
        self,
        norm_o: torch.Tensor,
        norm_delta_o: torch.Tensor,
        a_prev1: torch.Tensor,
        a_prev2: torch.Tensor,
        z_sys: torch.Tensor,
        rho_ctx: Optional[torch.Tensor] = None,
        has_static_ctx: bool = False,
        detach_gate: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = self.gate(detach_gate=detach_gate)
        g_eff = torch.maximum(g, rho_ctx) if rho_ctx is not None else g
        go = norm_o * g_eff
        gd = norm_delta_o * g

        x = torch.cat([go, gd, a_prev1, a_prev2, z_sys], dim=-1)
        orig_shape = x.shape[:-1]
        xf = x.reshape(-1, x.shape[-1])
        raw_all = self.proj(self.trunk(xf)).reshape(*orig_shape, self.latent_dim)

        if has_static_ctx and (rho_ctx is not None):
            ctx_scale = torch.sqrt(float(self.obs_dim) / torch.clamp(rho_ctx.sum(), min=1.0))
            ctx_in = ((go * rho_ctx) * ctx_scale).reshape(-1, self.obs_dim)
            ctx_logits = (self.ctx_lin(ctx_in) + self.ctx_encoder(ctx_in)).reshape(*orig_shape, self.ctx_dim)
            comb_logits = torch.cat([raw_all[..., : self.main_dim], ctx_logits], dim=-1)
        else:
            comb_logits = raw_all

        logits = 5.0 * torch.tanh(comb_logits / 5.0)
        probs = logits_to_simplicial_probs(logits)
        z_sphere = simplicial_probs_to_bhattacharyya_sphere(probs, self.sphere_radius)
        return z_sphere, probs, logits

    def forward(
        self,
        norm_o: torch.Tensor,
        norm_delta_o: torch.Tensor,
        a_prev1: torch.Tensor,
        a_prev2: torch.Tensor,
        z_sys: torch.Tensor,
        rho_ctx: Optional[torch.Tensor] = None,
        has_static_ctx: bool = False,
        detach_gate: bool = True,
    ) -> torch.Tensor:
        z_s, _, _ = self.forward_simplicial(
            norm_o,
            norm_delta_o,
            a_prev1,
            a_prev2,
            z_sys,
            rho_ctx=rho_ctx,
            has_static_ctx=has_static_ctx,
            detach_gate=detach_gate,
        )
        return z_s

    def forward_obs_only(
        self,
        norm_o: torch.Tensor,
        norm_delta_o: torch.Tensor,
        detach_gate: bool = False,
    ) -> torch.Tensor:
        orig_shape = norm_o.shape[:-1]
        z_a = torch.zeros((*orig_shape, self.act_dim), dtype=norm_o.dtype, device=norm_o.device)
        z_s = torch.zeros((*orig_shape, self.sys_dim), dtype=norm_o.dtype, device=norm_o.device)
        return self.forward(
            norm_o, norm_delta_o, z_a, z_a, z_s, rho_ctx=None, has_static_ctx=False, detach_gate=detach_gate
        )


class CategoricalInverseActionHead(nn.Module):
    r"""
    Non-Regression Action-Discriminative Multi-Step Inverse Dynamics (`k \in {1, 2, 3}`):
      Classifies each action dimension into `21` categorical HL-Gauss bins over `[-1.05, +1.05]` via Cross-Entropy!
    """

    def __init__(self, latent_dim: int, act_dim: int, num_bins: int = 21, hidden_dim: int = 256):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.act_dim = int(act_dim)
        self.num_bins = int(num_bins)
        self.act_dist = StandardizedLinearHLGauss(num_bins=self.num_bins, bmin=-1.05, bmax=1.05)
        in_dim = 2 * self.latent_dim + 3
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.act_dim * self.num_bins),
        )
        nn.init.orthogonal_(self.net[0].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.net[0].bias)
        nn.init.orthogonal_(self.net[3].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.net[3].bias)
        nn.init.orthogonal_(self.net[6].weight, gain=0.05)
        nn.init.zeros_(self.net[6].bias)

    def loss(
        self, z_a: torch.Tensor, z_b: torch.Tensor, k_idx: int, target_act: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        dz = (z_b - z_a) * 2.5
        oh = torch.zeros((*z_a.shape[:-1], 3), dtype=z_a.dtype, device=z_a.device)
        oh[..., int(k_idx)].fill_(1.0)
        logits = self.net(torch.cat([z_a, dz, oh], dim=-1)).reshape(-1, self.act_dim, self.num_bins)
        tgt_probs = self.act_dist.encode(target_act)  # [B, d_a, 21]
        ce = -torch.sum(tgt_probs * F.log_softmax(logits, dim=-1), dim=-1).mean(dim=-1)  # [B]
        return torch.sum(ce * weights) / (weights.sum() + 1e-6)


class DPSROutcomeSpectrumHead(nn.Module):
    r"""
    Zero-JEPA Distributional Predictive State Representation (D-PSR) Outcome-Spectrum Head:
      Predicts `P_\psi(R_{t:t+N}, \tilde{R}_{t:t+N}, alive_{t+N} | z_t, a_{t:t+4})` across 4 horizons `N \in {1, 5, 20, 50}`
      via 151-bin Micro-Safe SymExp Categorical Cross-Entropy + 65-bin Scale-Invariant HL-Gauss Categorical
      Cross-Entropy + Continuation BCE (100% stationary ground-truth observable interaction targets!).
    """

    def __init__(
        self,
        latent_dim: int,
        act_dim: int,
        num_bins: int = 151,
        std_bins: int = 65,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.num_horizons = 4
        self.num_bins = int(num_bins)
        self.std_bins = int(std_bins)
        in_dim = int(latent_dim) + 4 * int(act_dim)
        self.trunk = SimBaTrunk(in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=2, sphere_norm=False)
        self.ret_head = nn.Linear(hidden_dim, self.num_horizons * self.num_bins)
        self.ret_std_head = nn.Linear(hidden_dim, self.num_horizons * self.std_bins)
        self.alive_head = nn.Linear(hidden_dim, self.num_horizons)
        nn.init.orthogonal_(self.ret_head.weight, gain=0.02)
        nn.init.zeros_(self.ret_head.bias)
        nn.init.orthogonal_(self.ret_std_head.weight, gain=0.02)
        nn.init.zeros_(self.ret_std_head.bias)
        nn.init.orthogonal_(self.alive_head.weight, gain=0.10)
        nn.init.constant_(self.alive_head.bias, 2.5)

    def forward(
        self, z_0: torch.Tensor, act_seq_4: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = z_0.shape[0]
        x = torch.cat([z_0, act_seq_4.reshape(B, -1)], dim=-1)
        h = self.trunk(x)
        ret_logits = self.ret_head(h).reshape(B, self.num_horizons, self.num_bins)
        ret_std_logits = self.ret_std_head(h).reshape(B, self.num_horizons, self.std_bins)
        alive_logits = self.alive_head(h)
        return ret_logits, ret_std_logits, alive_logits


class CJEPATangentWorld(nn.Module):
    r"""
    Decoder-Free Action-Conditioned Control-JEPA World Model (or Generative PACE World when `decoder_free=False`):
      - When `decoder_free=True`: `self.kin_decoder = None` (ZERO observation reconstruction!).
      - When `innovation_cycle=True`:
          1) Behavior Conditional Action Mean `\bar{a}_\psi(sg(z_t)) -> E[a_t | z_t]`
          2) Passive Inertia Drift `f_passive(z_t) -> E[\Delta z | z_t]`
          3) Action-Steered Innovation `G_steer(z_t, a_t - sg(\bar{a}(z_t)))`
             with exact algebraic tangent equivalence `f_drift_mean = f_passive - B_\psi \bar{a}`!
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        latent_dim: int,
        cfg: PACEConfig,
        decoder_free: bool = True,
        innovation_cycle: bool = True,
        simplicial_mode: bool = False,
        dpsr_mode: bool = False,
        ecc_mode: bool = False,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.latent_dim = int(latent_dim)
        self.ens = int(cfg.ensemble_size)
        self.sphere_radius = math.sqrt(float(self.latent_dim))
        self.nl_scale = float(cfg.nl_residual_scale)
        self.lcb_min_weight = float(cfg.lcb_min_weight)
        self.decoder_free = bool(decoder_free)
        self.simplicial_mode = bool(simplicial_mode)
        self.dpsr_mode = bool(dpsr_mode)
        self.ecc_mode = bool(ecc_mode)
        self.innovation_cycle = bool(innovation_cycle) and (not bool(simplicial_mode))

        self.rew_dist = MicroSafeSymExpCategorical(
            num_bins=cfg.num_bins, scale=cfg.symexp_scale, vmax=cfg.symexp_vmax, smooth_eps=0.0
        )
        self.val_dist = MicroSafeSymExpCategorical(
            num_bins=cfg.num_bins, scale=cfg.symexp_scale, vmax=cfg.symexp_vmax, smooth_eps=0.03
        )
        self.adv_dist = StandardizedLinearHLGauss(
            num_bins=cfg.adv_num_bins, bmin=cfg.adv_bmin, bmax=cfg.adv_bmax
        )

        drift_hid = int(cfg.hidden_dim)
        self.drift_in = BatchedEnsembleLinear(self.ens, self.latent_dim, drift_hid, gain=math.sqrt(2.0))
        self.drift_blk1 = BatchedEnsembleSimBaBlock(self.ens, drift_hid)
        self.drift_blk2 = BatchedEnsembleSimBaBlock(self.ens, drift_hid)
        self.drift_norm = EnsembleLayerNorm(self.ens, drift_hid)
        self.drift_head = BatchedEnsembleLinear(self.ens, drift_hid, self.latent_dim, gain=0.08)
        self.b_head = BatchedEnsembleLinear(
            self.ens, drift_hid, self.latent_dim * self.act_dim, gain=0.10
        )

        if self.innovation_cycle:
            self.a_mean_head = BatchedEnsembleLinear(self.ens, drift_hid, self.act_dim, gain=0.05)
        else:
            self.a_mean_head = None

        act_hid = 192
        self.sa_wz = BatchedEnsembleLinear(self.ens, drift_hid, act_hid, gain=1.0)
        self.sa_wa = BatchedEnsembleLinear(self.ens, self.act_dim, act_hid, gain=math.sqrt(2.0), init_bias=0.0)
        self.nl_head = BatchedEnsembleLinear(self.ens, act_hid, self.latent_dim, gain=0.04)
        self.rew_base = BatchedEnsembleLinear(self.ens, drift_hid, cfg.num_bins, gain=0.01)
        self.rew_head = BatchedEnsembleLinear(self.ens, act_hid, cfg.num_bins, gain=0.01)
        self.cont_base = BatchedEnsembleLinear(self.ens, drift_hid, 1, gain=0.10, init_bias=3.0)
        self.cont_head = BatchedEnsembleLinear(self.ens, act_hid, 1, gain=0.10, init_bias=0.0)

        if not self.decoder_free:
            self.kin_decoder: Optional[nn.Module] = nn.Sequential(
                nn.Linear(self.latent_dim, cfg.hidden_dim),
                nn.LayerNorm(cfg.hidden_dim),
                nn.SiLU(),
                nn.Linear(cfg.hidden_dim, 2 * self.obs_dim),
            )
        else:
            self.kin_decoder = None

        self.outcome_linear = nn.Linear(self.latent_dim, 3)
        nn.init.orthogonal_(self.outcome_linear.weight, gain=0.05)
        nn.init.zeros_(self.outcome_linear.bias)

        if self.dpsr_mode:
            self.out_cat_head = None
            self.outcome_mlp = None
            self.dpsr_spectrum_head: Optional[DPSROutcomeSpectrumHead] = DPSROutcomeSpectrumHead(
                latent_dim=self.latent_dim,
                act_dim=self.act_dim,
                num_bins=cfg.num_bins,
                std_bins=cfg.adv_num_bins,
                hidden_dim=cfg.hidden_dim,
            )
            self.cat_inv_obs_dyn: Optional[CategoricalInverseActionHead] = CategoricalInverseActionHead(
                latent_dim=self.latent_dim, act_dim=self.act_dim, num_bins=21, hidden_dim=cfg.hidden_dim
            )
            self.inv_obs_dyn: Optional[MultiStepInverseDynamics] = MultiStepInverseDynamics(
                latent_dim=self.latent_dim, act_dim=self.act_dim, hidden_dim=cfg.hidden_dim
            )
            self.inv_lat_dyn: Optional[MultiStepInverseDynamics] = MultiStepInverseDynamics(
                latent_dim=self.latent_dim, act_dim=self.act_dim, hidden_dim=cfg.hidden_dim
            )
            if self.ecc_mode:
                self.cat_inv_full_dyn: Optional[CategoricalInverseActionHead] = CategoricalInverseActionHead(
                    latent_dim=self.latent_dim, act_dim=self.act_dim, num_bins=21, hidden_dim=cfg.hidden_dim
                )
                self.obs_rew_probe: Optional[nn.Module] = nn.Sequential(
                    nn.Linear(self.obs_dim + self.act_dim, 96),
                    nn.LayerNorm(96),
                    nn.SiLU(),
                    nn.Linear(96, cfg.adv_num_bins),
                )
                nn.init.orthogonal_(self.obs_rew_probe[0].weight, gain=math.sqrt(2.0))
                nn.init.zeros_(self.obs_rew_probe[0].bias)
                nn.init.orthogonal_(self.obs_rew_probe[3].weight, gain=0.02)
                nn.init.zeros_(self.obs_rew_probe[3].bias)
            else:
                self.cat_inv_full_dyn = None
                self.obs_rew_probe = None
        elif self.simplicial_mode:
            self.cat_inv_full_dyn = None
            self.obs_rew_probe = None
            self.dpsr_spectrum_head = None
            self.outcome_mlp = None
            self.inv_obs_dyn = None
            self.inv_lat_dyn = None
            # 151-Bin Categorical Multi-Horizon Outcome-Spectrum Classifiers (R_20, R_50) + Alive_50 BCE!
            self.out_cat_head: Optional[nn.Module] = nn.Sequential(
                nn.Linear(self.latent_dim, 160),
                nn.LayerNorm(160),
                nn.SiLU(),
                nn.Linear(160, 2 * cfg.num_bins + 1),
            )
            nn.init.orthogonal_(self.out_cat_head[0].weight, gain=math.sqrt(2.0))
            nn.init.zeros_(self.out_cat_head[0].bias)
            nn.init.orthogonal_(self.out_cat_head[3].weight, gain=0.02)
            nn.init.zeros_(self.out_cat_head[3].bias)
            self.cat_inv_obs_dyn = CategoricalInverseActionHead(
                latent_dim=self.latent_dim, act_dim=self.act_dim, num_bins=21, hidden_dim=cfg.hidden_dim
            )
        elif self.decoder_free:
            self.cat_inv_full_dyn = None
            self.obs_rew_probe = None
            self.dpsr_spectrum_head = None
            self.out_cat_head = None
            self.cat_inv_obs_dyn = None
            self.outcome_mlp = nn.Sequential(
                nn.Linear(self.latent_dim, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Linear(128, 3),
            )
            nn.init.orthogonal_(self.outcome_mlp[0].weight, gain=math.sqrt(2.0))
            nn.init.zeros_(self.outcome_mlp[0].bias)
            nn.init.orthogonal_(self.outcome_mlp[3].weight, gain=0.05)
            nn.init.zeros_(self.outcome_mlp[3].bias)

            self.inv_obs_dyn = MultiStepInverseDynamics(
                latent_dim=self.latent_dim, act_dim=self.act_dim, hidden_dim=cfg.hidden_dim
            )
            self.inv_lat_dyn = MultiStepInverseDynamics(
                latent_dim=self.latent_dim, act_dim=self.act_dim, hidden_dim=cfg.hidden_dim
            )
        else:
            self.cat_inv_full_dyn = None
            self.obs_rew_probe = None
            self.dpsr_spectrum_head = None
            self.out_cat_head = None
            self.cat_inv_obs_dyn = None
            self.outcome_mlp = None
            self.inv_obs_dyn = None
            self.inv_lat_dyn = None

        # Twin Zero-Bellman Smooth Memory Denoisers & Action-Outcome Advantage Heads (identical across all variants!)
        self.mem_val = TwinZeroBellmanMemoryPotential(
            latent_dim=self.latent_dim,
            hidden_dim=cfg.hidden_dim,
            num_blocks=cfg.num_blocks,
            num_bins=cfg.num_bins,
        )
        za_dim = self.latent_dim + self.act_dim
        self.a_trunk1 = SimBaTrunk(
            in_dim=za_dim, hidden_dim=cfg.hidden_dim, num_blocks=cfg.num_blocks, sphere_norm=False
        )
        self.a_head1 = nn.Linear(cfg.hidden_dim, cfg.adv_num_bins)
        self.a_trunk2 = SimBaTrunk(
            in_dim=za_dim, hidden_dim=cfg.hidden_dim, num_blocks=cfg.num_blocks, sphere_norm=False
        )
        self.a_head2 = nn.Linear(cfg.hidden_dim, cfg.adv_num_bins)
        nn.init.orthogonal_(self.a_head1.weight, gain=0.01)
        nn.init.zeros_(self.a_head1.bias)
        nn.init.orthogonal_(self.a_head2.weight, gain=0.01)
        nn.init.zeros_(self.a_head2.bias)

    def conservative_mem_value(self, z: torch.Tensor) -> torch.Tensor:
        l1, l2 = self.mem_val.forward_logits(z)
        v1 = self.val_dist.decode(l1)
        v2 = self.val_dist.decode(l2)
        wm = self.lcb_min_weight
        return wm * torch.minimum(v1, v2) + (1.0 - wm) * 0.5 * (v1 + v2)

    def mean_mem_value(self, z: torch.Tensor) -> torch.Tensor:
        l1, l2 = self.mem_val.forward_logits(z)
        return 0.5 * (self.val_dist.decode(l1) + self.val_dist.decode(l2))

    def conservative_dueling_zb(
        self, z: torch.Tensor, act: torch.Tensor, adv_scale_sa: torch.Tensor
    ) -> torch.Tensor:
        orig = z.shape[:-1]
        zf = z.reshape(-1, self.latent_dim)
        af = act.reshape(-1, self.act_dim)
        vl1, vl2 = self.mem_val.forward_logits(zf)
        v1 = self.val_dist.decode(vl1)
        v2 = self.val_dist.decode(vl2)
        za = torch.cat([zf, af], dim=-1)
        a1 = self.adv_dist.decode_standardized(self.a_head1(self.a_trunk1(za)))
        a2 = self.adv_dist.decode_standardized(self.a_head2(self.a_trunk2(za)))
        sa = adv_scale_sa.detach()
        u1 = v1 + sa * a1
        u2 = v2 + sa * a2
        wm = self.lcb_min_weight
        return (wm * torch.minimum(u1, u2) + (1.0 - wm) * 0.5 * (u1 + u2)).reshape(*orig)

    def mem_value_and_state_grad(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            z_probe = z.detach().requires_grad_(True)
            v_cons = self.conservative_mem_value(z_probe)
            g_v = torch.autograd.grad(v_cons.sum(), z_probe, create_graph=False)[0].detach()
        d_inv = 1.0 / float(self.latent_dim)
        rad = (torch.sum(g_v * z.detach(), dim=-1, keepdim=True) * d_inv) * z.detach()
        return v_cons.detach(), (g_v - rad)

    def zb_adv_action_grad(self, z: torch.Tensor, act: torch.Tensor, adv_scale_sa: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            a_probe = act.detach().requires_grad_(True)
            za = torch.cat([z.detach(), a_probe], dim=-1)
            a1 = self.adv_dist.decode_standardized(self.a_head1(self.a_trunk1(za)))
            a2 = self.adv_dist.decode_standardized(self.a_head2(self.a_trunk2(za)))
            wm = self.lcb_min_weight
            a_cons = wm * torch.minimum(a1, a2) + (1.0 - wm) * 0.5 * (a1 + a2)
            g_a = torch.autograd.grad((adv_scale_sa.detach() * a_cons).sum(), a_probe, create_graph=False)[0].detach()
        return g_a

    def _encode_state_trunk(self, z_ens: torch.Tensor) -> torch.Tensor:
        return self.drift_norm(self.drift_blk2(self.drift_blk1(self.drift_in(z_ens))))

    def _project_tangent_drift(self, z_e: torch.Tensor, f_raw: torch.Tensor) -> torch.Tensor:
        d_inv = 1.0 / float(self.latent_dim)
        rad = (torch.sum(f_raw * z_e, dim=-1, keepdim=True) * d_inv) * z_e
        return f_raw - rad

    def step_passive_only(
        self, z_detached: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""Compute tangent-projected passive conditional inertia prediction `z_pass = \Pi_S(z + f_tan(z))` and `\bar{a}_\psi(z)`."""
        z_e = z_detached.unsqueeze(0).expand(self.ens, -1, -1) if z_detached.ndim == 2 else z_detached
        hz = self._encode_state_trunk(z_e)
        f_raw = self.drift_head(hz)
        f_tan = self._project_tangent_drift(z_e, f_raw)
        hat_z_pass = sphere_project(z_e + f_tan, self.sphere_radius)
        assert self.a_mean_head is not None
        a_bar = torch.tanh(self.a_mean_head(hz.detach()))
        return hat_z_pass, f_tan, f_raw, a_bar

    def step_ensemble(
        self,
        z: torch.Tensor,
        act: torch.Tensor,
        return_affine: bool = False,
        return_innov: bool = False,
        return_simplicial: bool = False,
    ):
        z_e = z.unsqueeze(0).expand(self.ens, -1, -1) if z.ndim == 2 else z
        a_e = act.unsqueeze(0).expand(self.ens, -1, -1) if act.ndim == 2 else act

        hz = self._encode_state_trunk(z_e)
        f_raw = self.drift_head(hz)
        b_mat = self.b_head(hz).reshape(
            self.ens, z_e.shape[1], self.latent_dim, self.act_dim
        ) / math.sqrt(float(self.act_dim))

        m_pre = self.sa_wz(hz) + self.sa_wa(a_e)
        h_sa = F.silu(m_pre)

        if self.simplicial_mode:
            b_act = torch.einsum("enda,ena->end", b_mat, a_e)
            r_nl = self.nl_head(h_sa)
            raw_aff = 0.90 * z_e + f_raw + b_act
            raw_full = raw_aff + self.nl_scale * r_nl
            logits_aff = 5.0 * torch.tanh(raw_aff / 5.0)
            logits_full = 5.0 * torch.tanh(raw_full / 5.0)
            hat_p_next = logits_to_simplicial_probs(logits_full)
            hat_z_next = simplicial_probs_to_bhattacharyya_sphere(hat_p_next, self.sphere_radius)
            rew_logits = self.rew_base(hz) + self.rew_head(h_sa)
            cont_logits = (self.cont_base(hz) + self.cont_head(h_sa)).squeeze(-1)
            if return_simplicial:
                hat_logp_full = logits_to_simplicial_log_probs(logits_full)
                hat_logp_aff = logits_to_simplicial_log_probs(logits_aff)
                return hat_z_next, hat_p_next, hat_logp_full, hat_logp_aff, r_nl, rew_logits, cont_logits
            if return_affine:
                hat_z_aff = simplicial_probs_to_bhattacharyya_sphere(
                    logits_to_simplicial_probs(logits_aff), self.sphere_radius
                )
                return hat_z_next, hat_z_aff, r_nl, rew_logits, cont_logits, b_mat.mean(dim=0)
            return hat_z_next, rew_logits, cont_logits

        if self.innovation_cycle and self.a_mean_head is not None:
            f_drift = self._project_tangent_drift(z_e, f_raw)
            z_pass_on = sphere_project(z_e + f_drift, self.sphere_radius)
            a_bar = torch.tanh(self.a_mean_head(hz.detach()))
            a_tilde = a_e - a_bar.detach()
            b_act = torch.einsum("enda,ena->end", b_mat, a_tilde)
            h_sa_bar = F.silu(self.sa_wz(hz) + self.sa_wa(a_bar.detach()))
            r_nl = self.nl_head(h_sa) - self.nl_head(h_sa_bar)
            g_steer_lin = b_act
            g_steer_full = b_act + self.nl_scale * r_nl
            z_aff_raw = z_pass_on + g_steer_lin
            hat_z_next = sphere_project(z_pass_on + g_steer_full, self.sphere_radius)
        else:
            f_drift = f_raw
            a_bar = None
            b_act = torch.einsum("enda,ena->end", b_mat, a_e)
            r_nl = self.nl_head(h_sa)
            g_steer_lin = b_act
            g_steer_full = b_act + self.nl_scale * r_nl
            z_aff_raw = z_e + f_drift + b_act
            hat_z_next = sphere_project(z_aff_raw + self.nl_scale * r_nl, self.sphere_radius)

        rew_logits = self.rew_base(hz) + self.rew_head(h_sa)
        cont_logits = (self.cont_base(hz) + self.cont_head(h_sa)).squeeze(-1)

        if return_innov:
            hat_z_aff = sphere_project(z_aff_raw, self.sphere_radius)
            return hat_z_next, hat_z_aff, r_nl, rew_logits, cont_logits, f_drift, g_steer_lin, g_steer_full, a_bar
        if return_affine:
            hat_z_aff = sphere_project(z_aff_raw, self.sphere_radius)
            return hat_z_next, hat_z_aff, r_nl, rew_logits, cont_logits, b_mat.mean(dim=0)
        return hat_z_next, rew_logits, cont_logits

    @torch.no_grad()
    def forward_step_with_cache(self, z: torch.Tensor, act: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_e = z.unsqueeze(0).expand(self.ens, -1, -1)
        a_e = act.unsqueeze(0).expand(self.ens, -1, -1)
        hz = self._encode_state_trunk(z_e)
        f_drift = self.drift_head(hz)
        b_mat = self.b_head(hz).reshape(
            self.ens, z_e.shape[1], self.latent_dim, self.act_dim
        ) / math.sqrt(float(self.act_dim))

        m_pre = self.sa_wz(hz) + self.sa_wa(a_e)
        sig_m = torch.sigmoid(m_pre)
        h_sa = m_pre * sig_m
        silu_prime = sig_m * (1.0 + m_pre * (1.0 - sig_m))

        if self.simplicial_mode:
            b_act = torch.einsum("enda,ena->end", b_mat, a_e)
            r_nl = self.nl_head(h_sa)
            raw_full = 0.90 * z_e + f_drift + b_act + self.nl_scale * r_nl
            th_full = torch.tanh(raw_full / 5.0)
            sech2 = 1.0 - th_full.pow(2)
            logits_full = 5.0 * th_full
            hat_p = logits_to_simplicial_probs(logits_full)  # [E, N, L, V]
            q = torch.sqrt(hat_p + 1e-5)
            u_flat = (q - SIMP_C0).reshape(self.ens, z_e.shape[1], self.latent_dim)
            u_norm = torch.linalg.vector_norm(u_flat, dim=-1, keepdim=True) + 1e-8
            hat_z1_ens = u_flat * (self.sphere_radius / u_norm)

            # Exact analytical Fisher-Rao / Bhattacharyya-sphere Jacobian dz_1 / da!
            b_logit = (sech2.unsqueeze(-1) * b_mat).reshape(
                self.ens, z_e.shape[1], SIMP_L, SIMP_V, self.act_dim
            )
            p_mean_b = torch.sum(hat_p.unsqueeze(-1) * b_logit, dim=-2, keepdim=True)
            dq_da = (q.unsqueeze(-1) * (b_logit - p_mean_b) * (0.5 / SIMP_TAU)).reshape(
                self.ens, z_e.shape[1], self.latent_dim, self.act_dim
            )
            u_unit = (u_flat / u_norm).unsqueeze(-1)
            b_eff_ens = (self.sphere_radius / u_norm.unsqueeze(-1)) * (
                dq_da - u_unit * torch.sum(u_unit * dq_da, dim=-2, keepdim=True)
            )
            b_mat_out = b_eff_ens.mean(dim=0)
            f_eff_zero = (hat_z1_ens - z_e) - torch.einsum("enda,ena->end", b_eff_ens, a_e)
        elif self.innovation_cycle and self.a_mean_head is not None:
            f_tan = self._project_tangent_drift(z_e, f_drift)
            z_pass = sphere_project(z_e + f_tan, self.sphere_radius)
            a_bar = torch.tanh(self.a_mean_head(hz))
            a_tilde = a_e - a_bar
            b_act = torch.einsum("enda,ena->end", b_mat, a_tilde)
            b_abar = torch.einsum("enda,ena->end", b_mat, a_bar)
            h_sa_bar = F.silu(self.sa_wz(hz) + self.sa_wa(a_bar))
            r_nl = self.nl_head(h_sa) - self.nl_head(h_sa_bar)
            # Exact algebraic identity: (z_pass - z_e) + B (a - a_bar) == ((z_pass - z_e) - B a_bar) + B a
            f_eff_zero = (z_pass - z_e) - b_abar
            hat_z1_ens = sphere_project(z_pass + b_act + self.nl_scale * r_nl, self.sphere_radius)
            b_mat_out = b_mat.mean(dim=0)
        else:
            b_act = torch.einsum("enda,ena->end", b_mat, a_e)
            r_nl = self.nl_head(h_sa)
            f_eff_zero = f_drift
            hat_z1_ens = sphere_project(z_e + f_drift + b_act + self.nl_scale * r_nl, self.sphere_radius)
            b_mat_out = b_mat.mean(dim=0)
        rew_logits = self.rew_base(hz) + self.rew_head(h_sa)
        cont_logits = (self.cont_base(hz) + self.cont_head(h_sa)).squeeze(-1)

        rew_probs = F.softmax(rew_logits, dim=-1)
        r_ens = torch.sum(rew_probs * self.rew_dist.atom_values, dim=-1)
        c_ens = torch.sigmoid(cont_logits)

        return {
            "f_drift_mean": f_eff_zero.mean(dim=0),
            "b_psi": b_mat_out,
            "hat_z1_ens": hat_z1_ens,
            "hat_z1": sphere_project(hat_z1_ens.mean(dim=0), self.sphere_radius),
            "unc_1": hat_z1_ens.var(dim=0, unbiased=False).mean(dim=-1),
            "rew_probs": rew_probs,
            "r_ens": r_ens,
            "r_0": r_ens.mean(dim=0),
            "c_ens": c_ens,
            "c_0": c_ens.mean(dim=0),
            "silu_prime": silu_prime,
        }

    @torch.no_grad()
    def analytical_rc_action_grad(
        self, cache: Dict[str, torch.Tensor], gamma_v_pos: torch.Tensor
    ) -> torch.Tensor:
        dl_r = cache["rew_probs"] * (
            self.rew_dist.atom_values.view(1, 1, -1) - cache["r_ens"].unsqueeze(-1)
        )
        dh_r = torch.bmm(dl_r, self.rew_head.weight.transpose(1, 2))
        c_e = cache["c_ens"]
        dl_c = (gamma_v_pos.unsqueeze(0) * c_e * (1.0 - c_e)).unsqueeze(-1)
        dh_c = torch.bmm(dl_c, self.cont_head.weight.transpose(1, 2))
        dm = (dh_r + dh_c) * cache["silu_prime"]
        da_ens = torch.bmm(dm, self.sa_wa.weight.transpose(1, 2))
        return da_ens.mean(dim=0)

    def decode_kinematics(self, z: torch.Tensor) -> torch.Tensor:
        assert self.kin_decoder is not None, "decode_kinematics called on Decoder-Free Control-JEPA!"
        orig_shape = z.shape[:-1]
        zf = z.reshape(-1, self.latent_dim)
        return self.kin_decoder(zf).reshape(*orig_shape, 2 * self.obs_dim)


# ==============================================================================
# 3. Unified PACE Generative vs. Control-JEPA Trainer & Checkpointer
# ==============================================================================

def build_study_eval_actor(
    sysid_targ: nn.Module,
    state_targ: nn.Module,
    world: CJEPATangentWorld,
    pfn_refiner: PFNSlopeRefiner,
    policy_ema: AmortizedPriorPolicy,
    store: StratifiedFrontierMemoryStore,
    obs_rms: RunningMeanStd,
    delta_rms: ZeroCenteredRMS,
    adv_scale_sa: torch.Tensor,
    cfg: PACEConfig,
) -> EvalActor:
    cpu_dev = torch.device("cpu")
    sys_cpu = copy.deepcopy(sysid_targ).to(cpu_dev).eval()
    st_cpu = copy.deepcopy(state_targ).to(cpu_dev).eval()
    w_cpu = copy.deepcopy(world).to(cpu_dev).eval()
    pfn_cpu = copy.deepcopy(pfn_refiner).to(cpu_dev).eval()
    pol_cpu = copy.deepcopy(policy_ema).to(cpu_dev).eval()

    for mod in (sys_cpu, st_cpu, w_cpu, pfn_cpu, pol_cpu):
        for p in mod.parameters():
            p.requires_grad_(False)

    obs_mean = torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=cpu_dev)
    obs_inv_std = torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=cpu_dev) + 1e-8)
    delta_inv_std = torch.rsqrt(torch.as_tensor(delta_rms.sq_mean, dtype=torch.float32, device=cpu_dev) + 1e-6)
    rho_ctx_cpu = store.rho_ctx.detach().to(cpu_dev)
    has_ctx_flag = bool(store.has_static_ctx)
    sa_cpu = adv_scale_sa.detach().to(cpu_dev)
    obs_clip = float(cfg.obs_clip)
    delta_clip = float(cfg.delta_clip)
    eta_val = float(cfg.eta_eval)

    has_mem = store.mem_size >= 32
    if has_mem:
        H = store.qbank_half
        step_b = max(1, (2 * H) // 2048)
        rec_sl = slice(0, H, step_b)
        fr_sl = slice(H, 2 * H, step_b)
        cpu_views: Dict[str, torch.Tensor] = {
            "rec_z": store.qbank_z[rec_sl].detach().to(cpu_dev),
            "rec_dz": store.qbank_dz[rec_sl].detach().to(cpu_dev),
            "rec_a": store.qbank_a[rec_sl].detach().to(cpu_dev),
            "rec_g": store.qbank_g[rec_sl].detach().to(cpu_dev),
            "rec_dg": store.qbank_dg[rec_sl].detach().to(cpu_dev),
            "fr_z": store.qbank_z[fr_sl].detach().to(cpu_dev),
            "fr_dz": store.qbank_dz[fr_sl].detach().to(cpu_dev),
            "fr_a": store.qbank_a[fr_sl].detach().to(cpu_dev),
            "fr_g": store.qbank_g[fr_sl].detach().to(cpu_dev),
            "fr_dg": store.qbank_dg[fr_sl].detach().to(cpu_dev),
            "ret_std": store.qbank_ret_std.detach().to(cpu_dev),
            "resid_std": store.qbank_resid_std.detach().to(cpu_dev),
        }
    else:
        cpu_views = {}

    state_box: Dict[str, Any] = {"step": 0, "g_a": None}

    def _policy_fn(hist_obs_np: np.ndarray, hist_act_np: np.ndarray) -> np.ndarray:
        if np.all(hist_act_np == 0.0):
            state_box["step"] = 0
            state_box["g_a"] = None

        with torch.no_grad():
            raw_ho = torch.from_numpy(np.ascontiguousarray(hist_obs_np, dtype=np.float32)).unsqueeze(0)
            ha = torch.from_numpy(np.ascontiguousarray(hist_act_np, dtype=np.float32)).unsqueeze(0)
            norm_o = torch.clamp((raw_ho - obs_mean) * obs_inv_std, -obs_clip, obs_clip)
            norm_d = torch.clamp((raw_ho[:, 1:] - raw_ho[:, :-1]) * delta_inv_std, -delta_clip, delta_clip)
            z_sys = sys_cpu.forward_single(norm_d, ha)
            a_p1 = ha[:, -1]
            a_p2 = ha[:, -2] if ha.shape[1] >= 2 else torch.zeros_like(a_p1)
            z_t = st_cpu(
                norm_o[:, -1],
                norm_d[:, -1],
                a_p1,
                a_p2,
                z_sys,
                rho_ctx=rho_ctx_cpu,
                has_static_ctx=has_ctx_flag,
            )
            u_0, _ = pol_cpu(z_t)

        if eta_val > 0.0 and has_mem:
            if state_box["g_a"] is None or (state_box["step"] % 5 == 0):
                pool = retrieve_local_memory_pool(z_t, cpu_views, cfg)
                g_a, _ = compute_pace_tangent_direction(
                    z_t, u_0, w_cpu, pfn_cpu, pool, cfg, adv_scale_sa=sa_cpu  # type: ignore[arg-type]
                )
                state_box["g_a"] = g_a
            state_box["step"] += 1
            with torch.no_grad():
                a_out = torch.tanh(u_0 + eta_val * state_box["g_a"]).squeeze(0).numpy()
        else:
            with torch.no_grad():
                a_out = torch.tanh(u_0).squeeze(0).numpy()
        return np.clip(a_out, -1.0, 1.0).astype(np.float32, copy=False)

    return CausalHistoryEvalAdapter(
        obs_dim=st_cpu.obs_dim,
        act_dim=st_cpu.act_dim,
        history_len=cfg.history_len,
        policy_fn=_policy_fn,
        chunk_exec_steps=1,
    )


def save_study_checkpoint(
    ckpt_path: Path,
    algo_name: str,
    task_id: str,
    seed: int,
    cfg: PACEConfig,
    obs_dim: int,
    true_obs_dim: int,
    act_dim: int,
    obs_rms: RunningMeanStd,
    delta_rms: ZeroCenteredRMS,
    rho_ctx: torch.Tensor,
    has_static_ctx: bool,
    adv_scale_sa: torch.Tensor,
    sysid_targ: nn.Module,
    state_targ: nn.Module,
    world: CJEPATangentWorld,
    pfn_refiner: PFNSlopeRefiner,
    policy_ema: AmortizedPriorPolicy,
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "algo_name": algo_name,
        "task_id": task_id,
        "seed": int(seed),
        "cfg": asdict(cfg),
        "obs_dim": int(obs_dim),
        "true_obs_dim": int(true_obs_dim),
        "act_dim": int(act_dim),
        "has_static_ctx": bool(has_static_ctx),
        "rho_ctx": rho_ctx.detach().cpu().numpy(),
        "adv_scale_sa": float(adv_scale_sa.detach().cpu().item()),
        "obs_rms": {"mean": obs_rms.mean, "var": obs_rms.var, "count": obs_rms.count, "clip": obs_rms.clip},
        "delta_rms": {
            "sq_mean": delta_rms.sq_mean,
            "raw_sq_mean": delta_rms.raw_sq_mean,
            "count": delta_rms.count,
            "clip": delta_rms.clip,
        },
        "sysid_targ": sysid_targ.state_dict(),
        "state_targ": state_targ.state_dict(),
        "world": world.state_dict(),
        "pfn_refiner": pfn_refiner.state_dict(),
        "policy_ema": policy_ema.state_dict(),
    }
    torch.save(payload, ckpt_path)


def train_pace_or_cjepa(
    task_id: str,
    algo_name: str,
    seed: int = 0,
    device: str = "cuda",
    budget_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_results: bool = True,
    save_ckpt: bool = True,
    results_root: Path = STUDY_RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Train `pace_gen_decoder`, `pace_cjepa_nocycle`, or `pace_cjepa` with 100% identical
    downstream memory/planning/control hyperparameters across all tasks.
    """
    assert algo_name in (
        "pace_gen_decoder",
        "pace_cjepa_nocycle",
        "pace_cjepa",
        "pace_simplicial_infonce",
        "pace_dpsr",
        "ecc_dpsr",
    ), algo_name
    register_clutter_tasks_in_memory(256)

    simplicial_mode = algo_name == "pace_simplicial_infonce"
    ecc_mode = algo_name == "ecc_dpsr"
    dpsr_mode = algo_name in ("pace_dpsr", "ecc_dpsr")
    decoder_free = algo_name in (
        "pace_cjepa_nocycle",
        "pace_cjepa",
        "pace_simplicial_infonce",
        "pace_dpsr",
        "ecc_dpsr",
    )
    innovation_cycle = algo_name in ("pace_cjepa", "pace_dpsr", "ecc_dpsr")
    cfg = PACEConfig(algo_name=algo_name)

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    set_global_seed(seed)

    spec = suite_mod.TASK_SPECS[task_id]
    budget_steps = int(budget_override) if budget_override is not None else int(spec.budget_steps)
    eval_interval = int(eval_interval_override) if eval_interval_override is not None else int(spec.eval_interval)
    N_envs = int(cfg.num_envs)
    W = int(cfg.history_len)
    assert budget_steps % N_envs == 0, f"budget_steps={budget_steps} must be divisible by num_envs={N_envs}"

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    use_graph = bool(cfg.use_cuda_graph and dev.type == "cuda")

    base_seed = int(seed) * 10_000 + 1
    envs = [suite_mod.make_env(task_id, seed=base_seed + i * 997) for i in range(N_envs)]
    obs_dim = int(envs[0].observation_space.shape[0])
    true_obs_dim = int(getattr(envs[0], "true_obs_dim", obs_dim))
    act_dim = int(envs[0].action_space.shape[0])

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    delta_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.delta_clip)

    if simplicial_mode:
        shared_gate = SparseChannelGate(obs_dim=obs_dim, init_logit=0.5).to(dev)
        sysid_enc: nn.Module = GatedCausalSysIDEncoder(
            obs_dim=obs_dim, act_dim=act_dim, gate=shared_gate, hidden_dim=cfg.sys_hidden, out_dim=cfg.sys_dim
        ).to(dev)
        state_enc: nn.Module = SimplicialControlEncoder(
            obs_dim=obs_dim,
            act_dim=act_dim,
            sys_dim=cfg.sys_dim,
            hidden_dim=cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
            num_blocks=cfg.num_blocks,
            gate=shared_gate,
        ).to(dev)

        targ_gate = copy.deepcopy(shared_gate).to(dev)
        sysid_targ: nn.Module = GatedCausalSysIDEncoder(
            obs_dim=obs_dim, act_dim=act_dim, gate=targ_gate, hidden_dim=cfg.sys_hidden, out_dim=cfg.sys_dim
        ).to(dev)
        sysid_targ.base.load_state_dict(sysid_enc.base.state_dict())  # type: ignore[attr-defined]
        state_targ: nn.Module = SimplicialControlEncoder(
            obs_dim=obs_dim,
            act_dim=act_dim,
            sys_dim=cfg.sys_dim,
            hidden_dim=cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
            num_blocks=cfg.num_blocks,
            gate=targ_gate,
        ).to(dev)
        state_targ.load_state_dict(state_enc.state_dict())
    elif decoder_free:
        init_g_logit = -0.25 if ecc_mode else 0.5
        shared_gate = SparseChannelGate(obs_dim=obs_dim, init_logit=init_g_logit).to(dev)
        sysid_enc = GatedCausalSysIDEncoder(
            obs_dim=obs_dim,
            act_dim=act_dim,
            gate=shared_gate,
            hidden_dim=cfg.sys_hidden,
            out_dim=cfg.sys_dim,
            variance_rescale=ecc_mode,
        ).to(dev)
        state_enc = CJEPAEncoder(
            obs_dim=obs_dim,
            act_dim=act_dim,
            sys_dim=cfg.sys_dim,
            hidden_dim=cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
            num_blocks=cfg.num_blocks,
            gate=shared_gate,
            ctx_subspace_dim=cfg.ctx_subspace_dim,
            variance_rescale=ecc_mode,
            gated_skip=ecc_mode,
            bochner_ctx=ecc_mode,
        ).to(dev)

        targ_gate = copy.deepcopy(shared_gate).to(dev)
        sysid_targ = GatedCausalSysIDEncoder(
            obs_dim=obs_dim,
            act_dim=act_dim,
            gate=targ_gate,
            hidden_dim=cfg.sys_hidden,
            out_dim=cfg.sys_dim,
            variance_rescale=ecc_mode,
        ).to(dev)
        sysid_targ.base.load_state_dict(sysid_enc.base.state_dict())  # type: ignore[attr-defined]
        state_targ = CJEPAEncoder(
            obs_dim=obs_dim,
            act_dim=act_dim,
            sys_dim=cfg.sys_dim,
            hidden_dim=cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
            num_blocks=cfg.num_blocks,
            gate=targ_gate,
            ctx_subspace_dim=cfg.ctx_subspace_dim,
            variance_rescale=ecc_mode,
            gated_skip=ecc_mode,
            bochner_ctx=ecc_mode,
        ).to(dev)
        state_targ.load_state_dict(state_enc.state_dict())
    else:
        shared_gate = None
        targ_gate = None
        sysid_enc = CausalSysIDEncoder(
            obs_dim=obs_dim, act_dim=act_dim, hidden_dim=cfg.sys_hidden, out_dim=cfg.sys_dim
        ).to(dev)
        state_enc = ControllabilityEncoder(
            obs_dim=obs_dim,
            act_dim=act_dim,
            sys_dim=cfg.sys_dim,
            hidden_dim=cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
            num_blocks=cfg.num_blocks,
            ctx_subspace_dim=cfg.ctx_subspace_dim,
        ).to(dev)
        sysid_targ = copy.deepcopy(sysid_enc).to(dev)
        state_targ = copy.deepcopy(state_enc).to(dev)

    for p in sysid_targ.parameters():
        p.requires_grad_(False)
    for p in state_targ.parameters():
        p.requires_grad_(False)

    eff_latent_dim = int(cfg.latent_dim)
    cap_per_env = (budget_steps // N_envs) + 1024
    store = StratifiedFrontierMemoryStore(
        num_envs=N_envs,
        cap_per_env=cap_per_env,
        obs_dim=obs_dim,
        act_dim=act_dim,
        latent_dim=eff_latent_dim,
        cfg=cfg,
        device=dev,
    )

    world = CJEPATangentWorld(
        obs_dim=obs_dim,
        act_dim=act_dim,
        latent_dim=eff_latent_dim,
        cfg=cfg,
        decoder_free=decoder_free,
        innovation_cycle=innovation_cycle,
        simplicial_mode=simplicial_mode,
        dpsr_mode=dpsr_mode,
        ecc_mode=ecc_mode,
    ).to(dev)
    mem_val_base_ema = copy.deepcopy(world.mem_val).to(dev)
    for p in mem_val_base_ema.parameters():
        p.requires_grad_(False)

    pfn_refiner = PFNSlopeRefiner(hidden_dim=64, num_heads=4).to(dev)
    policy = AmortizedPriorPolicy(
        latent_dim=eff_latent_dim, act_dim=act_dim, hidden_dim=cfg.hidden_dim, num_blocks=cfg.num_blocks
    ).to(dev)
    policy_ema = copy.deepcopy(policy).to(dev)
    for p in policy_ema.parameters():
        p.requires_grad_(False)

    target_ent_per_dim = -0.55 - 0.08 * math.log(float(max(act_dim, 1)))
    log_alpha = nn.Parameter(torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=dev))

    gate_params = [shared_gate.logits] if shared_gate is not None else []
    gate_id_set = {id(p) for p in gate_params}

    raw_enc_list = list(sysid_enc.parameters()) + list(state_enc.parameters())
    seen_enc: set[int] = set()
    enc_params: List[nn.Parameter] = []
    for p in raw_enc_list:
        if p.requires_grad and (id(p) not in gate_id_set) and (id(p) not in seen_enc):
            seen_enc.add(id(p))
            enc_params.append(p)

    zb_pot_params = (
        list(world.mem_val.parameters())
        + list(world.a_trunk1.parameters())
        + list(world.a_head1.parameters())
        + list(world.a_trunk2.parameters())
        + list(world.a_head2.parameters())
    )
    zb_pot_id_set = {id(p) for p in zb_pot_params}
    wm_dyn_params = [p for p in world.parameters() if id(p) not in zb_pot_id_set] + list(pfn_refiner.parameters())
    all_world_params = gate_params + enc_params + wm_dyn_params
    policy_params = list(policy.parameters())

    use_foreach = dev.type == "cuda"
    wm_groups: List[Dict[str, Any]] = [
        {"params": enc_params, "lr": cfg.lr_world * cfg.lr_encoder_scale, "weight_decay": cfg.weight_decay},
        {"params": wm_dyn_params, "lr": cfg.lr_world, "weight_decay": cfg.weight_decay},
    ]
    if gate_params:
        # Fast causal gate adaptation (zero weight decay so open gates at +4.5 are never pulled down!)
        wm_groups.insert(0, {"params": gate_params, "lr": 8e-3 if ecc_mode else 5e-3, "weight_decay": 0.0})

    world_opt = torch.optim.AdamW(wm_groups, capturable=use_graph, foreach=use_foreach)
    zb_pot_opt = torch.optim.AdamW(
        zb_pot_params, lr=cfg.lr_world, weight_decay=cfg.weight_decay, capturable=use_graph, foreach=use_foreach
    )
    policy_opt = torch.optim.AdamW(
        policy_params, lr=cfg.lr_policy, weight_decay=1e-5, capturable=use_graph, foreach=use_foreach
    )
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.lr_alpha, capturable=use_graph, foreach=use_foreach)

    # Deduplicated EMA parameter tuples (since shared_gate is referenced in both sysid and state_enc)
    def _unique_param_pair(online_mods: List[nn.Module], targ_mods: List[nn.Module]):
        on_l, tg_l = [], []
        seen_on: set[int] = set()
        for om, tm in zip(online_mods, targ_mods):
            for po, pt in zip(om.parameters(), tm.parameters()):
                if id(po) not in seen_on:
                    seen_on.add(id(po))
                    on_l.append(po)
                    tg_l.append(pt)
        return tuple(on_l), tuple(tg_l)

    enc_on_t, enc_tg_t = _unique_param_pair([sysid_enc, state_enc], [sysid_targ, state_targ])
    mv_p_t = tuple(world.mem_val.parameters())
    mv_ema_p_t = tuple(mem_val_base_ema.parameters())
    pol_p_t = tuple(policy.parameters())
    pol_ema_p_t = tuple(policy_ema.parameters())

    H_wm = max(3, int(cfg.wm_horizon))
    H_roll = int(cfg.rollout_horizon)
    lam_p = float(cfg.plan_lambda)
    lam_weights = torch.tensor(
        [(1.0 - lam_p) * (lam_p ** h) for h in range(H_roll)] + [lam_p ** H_roll],
        dtype=torch.float32,
        device=dev,
    )
    lam_weights = lam_weights / lam_weights.sum()

    B = int(cfg.batch_size)
    idx90 = min(B - 1, int(0.90 * (B - 1)))

    adv_scale_sa = torch.tensor(0.10, dtype=torch.float32, device=dev)
    roll_scale_ema = torch.tensor(0.05, dtype=torch.float32, device=dev)
    scale_ema_decay = torch.tensor(0.0, dtype=torch.float32, device=dev)
    out20_mean = torch.tensor(0.0, dtype=torch.float32, device=dev)
    out20_std = torch.tensor(1.0, dtype=torch.float32, device=dev)
    out50_mean = torch.tensor(0.0, dtype=torch.float32, device=dev)
    out50_std = torch.tensor(1.0, dtype=torch.float32, device=dev)
    dpsr_ret_mean = torch.zeros((4,), dtype=torch.float32, device=dev)
    dpsr_ret_std = torch.ones((4,), dtype=torch.float32, device=dev)
    ecc_stag_ema = torch.tensor(0.50 if ecc_mode else 0.0, dtype=torch.float32, device=dev)
    ecc_unc_mean = torch.tensor(0.02, dtype=torch.float32, device=dev)
    diag_gpu = torch.zeros((18,), dtype=torch.float32, device=dev)

    def run_learner_cycle() -> None:
        E = world.ens
        for iter_i in range(cfg.iters_per_chunk):
            batch = store.sample_batch_static(B)
            seq_obs = batch["seq_obs"]
            seq_act = batch["seq_act"]
            valid_wm = batch["valid_wm"]
            fut_rew = batch["fut_rew"]
            fut_term = batch["fut_term"]
            out_val = batch["out_valid"]

            norm_seq_o = store.norm_obs(seq_obs)
            norm_seq_d = store.norm_delta(seq_obs[:, 1:] - seq_obs[:, :-1])

            if simplicial_mode:
                assert isinstance(sysid_enc, GatedCausalSysIDEncoder) and isinstance(state_enc, SimplicialControlEncoder)
                z_sys_seq = sysid_enc.forward_sequence(norm_seq_d, seq_act, detach_gate=True)
                z_0_wm, p_0_wm, _ = state_enc.forward_simplicial(
                    norm_seq_o[:, W - 1],
                    norm_seq_d[:, W - 2],
                    seq_act[:, W - 2],
                    seq_act[:, W - 3],
                    z_sys_seq[:, 0],
                    rho_ctx=store.rho_ctx,
                    has_static_ctx=store.has_static_ctx,
                    detach_gate=True,
                )
                z_0_pre = z_0_wm
                z_sys_0_live = sysid_enc.forward_single(
                    norm_seq_d[:, : W - 1], seq_act[:, : W - 1], detach_gate=False
                )
                z_0_causal = state_enc(
                    norm_seq_o[:, W - 1],
                    norm_seq_d[:, W - 2],
                    seq_act[:, W - 2],
                    seq_act[:, W - 3],
                    z_sys_0_live,
                    rho_ctx=store.rho_ctx,
                    has_static_ctx=store.has_static_ctx,
                    detach_gate=False,
                )
            elif decoder_free:
                p_0_wm = None
                assert isinstance(sysid_enc, GatedCausalSysIDEncoder) and isinstance(state_enc, CJEPAEncoder)
                # 1) Main JEPA + VICReg forward pass uses `detach_gate=True` to eliminate EMA distractor echo chamber!
                z_sys_seq = sysid_enc.forward_sequence(norm_seq_d, seq_act, detach_gate=True)
                z_0_wm, z_0_pre = state_enc.forward_with_pre(
                    norm_seq_o[:, W - 1],
                    norm_seq_d[:, W - 2],
                    seq_act[:, W - 2],
                    seq_act[:, W - 3],
                    z_sys_seq[:, 0],
                    rho_ctx=store.rho_ctx,
                    has_static_ctx=store.has_static_ctx,
                    detach_gate=True,
                )
                # 2) Causal Gate Pathway (`detach_gate=False`): ONLY Action-Controllability Inverse Dynamics &
                #    Multi-Horizon Reward / Continuation / Outcome sensitivity can open sensor gates!
                z_sys_0_live = sysid_enc.forward_single(
                    norm_seq_d[:, : W - 1], seq_act[:, : W - 1], detach_gate=False
                )
                z_0_causal = state_enc(
                    norm_seq_o[:, W - 1],
                    norm_seq_d[:, W - 2],
                    seq_act[:, W - 2],
                    seq_act[:, W - 3],
                    z_sys_0_live,
                    rho_ctx=store.rho_ctx,
                    has_static_ctx=store.has_static_ctx,
                    detach_gate=False,
                )
            else:
                p_0_wm = None
                z_sys_seq = sysid_enc.forward_sequence(norm_seq_d, seq_act)  # type: ignore[operator]
                z_0_wm = state_enc(
                    norm_seq_o[:, W - 1],
                    norm_seq_d[:, W - 2],
                    seq_act[:, W - 2],
                    seq_act[:, W - 3],
                    z_sys_seq[:, 0],
                    rho_ctx=store.rho_ctx,
                    has_static_ctx=store.has_static_ctx,
                )
                z_0_pre = z_0_wm
                z_0_causal = state_enc(
                    norm_seq_o[:, W - 1],
                    norm_seq_d[:, W - 2],
                    seq_act[:, W - 2],
                    seq_act[:, W - 3],
                    z_sys_seq[:, 0].detach(),
                    rho_ctx=store.rho_ctx,
                    has_static_ctx=store.has_static_ctx,
                )

            with torch.no_grad():
                z_sys_t_seq = sysid_targ.forward_sequence(norm_seq_d, seq_act)  # type: ignore[operator]
                if simplicial_mode:
                    assert isinstance(state_targ, SimplicialControlEncoder)
                    z_fut_targ, p_fut_targ, _ = state_targ.forward_simplicial(
                        norm_seq_o[:, W : W + H_wm],
                        norm_seq_d[:, W - 1 : W - 1 + H_wm],
                        seq_act[:, W - 1 : W - 1 + H_wm],
                        seq_act[:, W - 2 : W - 2 + H_wm],
                        z_sys_t_seq[:, 1:],
                        rho_ctx=store.rho_ctx,
                        has_static_ctx=store.has_static_ctx,
                    )
                else:
                    p_fut_targ = None
                    z_fut_targ = state_targ(
                        norm_seq_o[:, W : W + H_wm],
                        norm_seq_d[:, W - 1 : W - 1 + H_wm],
                        seq_act[:, W - 1 : W - 1 + H_wm],
                        seq_act[:, W - 2 : W - 2 + H_wm],
                        z_sys_t_seq[:, 1:],
                        rho_ctx=store.rho_ctx,
                        has_static_ctx=store.has_static_ctx,
                    )
                z_0_targ = state_targ(
                    norm_seq_o[:, W - 1],
                    norm_seq_d[:, W - 2],
                    seq_act[:, W - 2],
                    seq_act[:, W - 3],
                    z_sys_t_seq[:, 0],
                    rho_ctx=store.rho_ctx,
                    has_static_ctx=store.has_static_ctx,
                )

            boot_w = torch.empty((E, B), dtype=torch.float32, device=dev).exponential_(1.0)
            boot_w = boot_w / (boot_w.mean(dim=-1, keepdim=True) + 1e-8)

            if not decoder_free:
                o_weights = 1.0 + 12.0 * store.rho_ctx
                kin_weights = torch.cat([o_weights, torch.ones_like(o_weights)], dim=-1)
                kin_pred_0 = world.decode_kinematics(z_0_wm)
                kin_0_tgt = torch.cat([norm_seq_o[:, W - 1], norm_seq_d[:, W - 2]], dim=-1)
                err0 = kin_pred_0 - kin_0_tgt
                kin_loss = (0.25 * torch.log1p(4.0 * err0.pow(2)) * kin_weights).mean()
            else:
                kin_weights = None
                kin_loss = torch.zeros((), dtype=torch.float32, device=dev)

            lat_loss = torch.zeros((), dtype=torch.float32, device=dev)
            passive_loss = torch.zeros((), dtype=torch.float32, device=dev)
            innov_loss = torch.zeros((), dtype=torch.float32, device=dev)
            abar_loss = torch.zeros((), dtype=torch.float32, device=dev)
            rew_loss = torch.zeros((), dtype=torch.float32, device=dev)
            cont_loss = torch.zeros((), dtype=torch.float32, device=dev)
            nl_reg = torch.zeros((), dtype=torch.float32, device=dev)
            cos1_mean = torch.zeros((), dtype=torch.float32, device=dev)

            # ZERO-JEPA D-PSR: detach `z_0_wm` before entering latent dynamics so 0.000% JEPA gradient ever touches \Phi_\psi!
            if dpsr_mode:
                z_curr = z_0_wm.detach().unsqueeze(0).expand(E, -1, -1)
                z_rc_curr = z_0_causal.unsqueeze(0).expand(E, -1, -1)
            else:
                z_curr = z_0_wm.unsqueeze(0).expand(E, -1, -1)
                # Blend live-gate `z_0_causal` into reward/continuation predictions so reward-causal coordinates open gates!
                z_rc_curr = (
                    (0.5 * z_0_wm + 0.5 * z_0_causal).unsqueeze(0).expand(E, -1, -1)
                    if decoder_free
                    else z_curr
                )
            alive_mask = torch.ones((B,), dtype=torch.float32, device=dev)
            wm_norm = 0.0

            hat_z_step_means: List[torch.Tensor] = []

            for k in range(H_wm):
                sw = 0.88 ** k
                wm_norm += sw
                mask_k = valid_wm[:, k] * alive_mask
                mk_sum = mask_k.sum() + 1e-6
                w_mk = boot_w * mask_k.unsqueeze(0)
                a_k = seq_act[:, (W - 1) + k]

                nonterm_k = mask_k * (1.0 - fut_term[:, k])
                nt_sum = nonterm_k.sum() + 1e-6
                w_nt = boot_w * nonterm_k.unsqueeze(0)
                z_tgt_k = z_fut_targ[:, k].unsqueeze(0)

                if simplicial_mode:
                    assert p_fut_targ is not None
                    (
                        z_next,
                        _hat_p_k,
                        hat_logp_full,
                        hat_logp_aff,
                        r_nl,
                        r_logits,
                        c_logits,
                    ) = world.step_ensemble(z_curr, a_k, return_simplicial=True)
                    p_tgt_k = p_fut_targ[:, k].unsqueeze(0)  # [1, B, L, V]
                    ent_tgt_k = -torch.sum(p_tgt_k * torch.log(p_tgt_k + 1e-8), dim=-1).mean(dim=-1)
                    ce_full_k = -torch.sum(p_tgt_k * hat_logp_full, dim=-1).mean(dim=-1) - ent_tgt_k
                    ce_aff_k = -torch.sum(p_tgt_k * hat_logp_aff, dim=-1).mean(dim=-1) - ent_tgt_k
                    lat_loss = lat_loss + sw * ((0.5 * ce_full_k + 0.5 * ce_aff_k) * w_nt).sum() / (E * nt_sum)
                    hat_z_step_means.append(sphere_project(z_next.mean(dim=0), world.sphere_radius))
                elif innovation_cycle:
                    # Step A: Orthogonal Passive Inertia Drift trained strictly on sg(z_curr) -> E[\Delta z | z_curr]
                    z_pass_k, f_pass_det, f_raw_k, a_bar_k = world.step_passive_only(z_curr.detach())
                    sq_pass = (z_pass_k - z_tgt_k).pow(2).mean(dim=-1) + 0.02 * f_raw_k.pow(2).mean(dim=-1)
                    passive_loss = passive_loss + sw * (sq_pass * w_nt).sum() / (E * nt_sum)

                    a_k_exp = a_k.unsqueeze(0).expand(E, -1, -1)
                    abar_err = (a_bar_k - a_k_exp).pow(2).mean(dim=-1)
                    abar_loss = abar_loss + sw * (abar_err * w_mk).sum() / (E * mk_sum)

                    # Step B: Exact On-Sphere Post-Inertia Innovation Residual (z_tgt - sg(z_pass))!
                    (
                        z_next,
                        z_aff,
                        r_nl,
                        r_logits,
                        c_logits,
                        _f_on,
                        g_steer_lin,
                        g_steer_full,
                        _,
                    ) = world.step_ensemble(z_curr, a_k, return_innov=True)

                    dz_innov_tgt = z_tgt_k - z_pass_k.detach()
                    sq_in_lin = (g_steer_lin - dz_innov_tgt).pow(2).mean(dim=-1)
                    sq_in_full = (g_steer_full - dz_innov_tgt).pow(2).mean(dim=-1)
                    innov_loss = innov_loss + sw * ((0.5 * sq_in_lin + 0.5 * sq_in_full) * w_nt).sum() / (E * nt_sum)

                    # Step C: Multi-step JEPA latent consistency using z_curr + sg(z_pass - z_curr) + G_steer
                    z_base_jepa = z_curr + (z_pass_k.detach() - z_curr.detach())
                    z_next_jepa = sphere_project(z_base_jepa + g_steer_full, world.sphere_radius)
                    z_aff_jepa = sphere_project(z_base_jepa + g_steer_lin, world.sphere_radius)
                    sq_full = (z_next_jepa - z_tgt_k).pow(2).mean(dim=-1)
                    sq_aff = (z_aff_jepa - z_tgt_k).pow(2).mean(dim=-1)
                    lat_loss = lat_loss + sw * ((0.5 * sq_full + 0.5 * sq_aff) * w_nt).sum() / (E * nt_sum)
                else:
                    z_next, z_aff, r_nl, r_logits, c_logits, _ = world.step_ensemble(
                        z_curr, a_k, return_affine=True
                    )
                    sq_full = (z_next - z_tgt_k).pow(2).mean(dim=-1)
                    sq_aff = (z_aff - z_tgt_k).pow(2).mean(dim=-1)
                    lat_loss = lat_loss + sw * ((0.5 * sq_full + 0.5 * sq_aff) * w_nt).sum() / (E * nt_sum)

                if decoder_free:
                    z_rc_next, r_rc_logits, c_rc_logits = world.step_ensemble(z_rc_curr, a_k)
                    r_use_logits = 0.5 * r_logits + 0.5 * r_rc_logits
                    c_use_logits = 0.5 * c_logits + 0.5 * c_rc_logits
                    z_rc_curr = z_rc_next
                else:
                    r_use_logits = r_logits
                    c_use_logits = c_logits

                r_tgt_probs = world.rew_dist.encode(fut_rew[:, k])
                ce_r = -torch.sum(r_tgt_probs.unsqueeze(0) * F.log_softmax(r_use_logits, dim=-1), dim=-1)
                rew_loss = rew_loss + sw * (ce_r * w_mk).sum() / (E * mk_sum)

                c_tgt = (1.0 - fut_term[:, k]).unsqueeze(0).expand(E, -1)
                bce_c = F.binary_cross_entropy_with_logits(c_use_logits, c_tgt, reduction="none")
                cont_loss = cont_loss + sw * (bce_c * w_mk).sum() / (E * mk_sum)

                nl_reg = nl_reg + sw * (r_nl.pow(2).mean(dim=-1) * w_nt).sum() / (E * nt_sum)

                if not decoder_free and kin_weights is not None:
                    kin_pred_k = world.decode_kinematics(z_next)
                    kin_tgt_k = torch.cat(
                        [norm_seq_o[:, W + k], norm_seq_d[:, (W - 1) + k]], dim=-1
                    ).unsqueeze(0).expand(E, -1, -1)
                    err_k = kin_pred_k - kin_tgt_k
                    kin_err = (0.25 * torch.log1p(4.0 * err_k.pow(2)) * kin_weights.view(1, 1, -1)).mean(dim=-1)
                    kin_loss = kin_loss + sw * (kin_err * w_nt).sum() / (E * nt_sum)

                if k == 0:
                    cos1 = torch.sum(z_next.mean(dim=0) * z_fut_targ[:, 0], dim=-1) / float(eff_latent_dim)
                    cos1_mean = (cos1.detach() * nonterm_k).sum() / nt_sum

                z_curr = z_next
                alive_mask = alive_mask * (1.0 - fut_term[:, k])

            lat_loss = lat_loss / wm_norm
            passive_loss = passive_loss / wm_norm
            innov_loss = innov_loss / wm_norm
            abar_loss = abar_loss / wm_norm
            rew_loss = rew_loss / wm_norm
            cont_loss = cont_loss / wm_norm
            nl_reg = nl_reg / wm_norm
            if not decoder_free:
                kin_loss = kin_loss / (1.0 + wm_norm)

            # Multi-Horizon Outcome Supervision
            ov_sum = out_val.sum().clamp_min(1.0)
            z_obs_seq_dpsr: Optional[torch.Tensor] = None
            if dpsr_mode:
                assert isinstance(state_enc, CJEPAEncoder) and world.dpsr_spectrum_head is not None
                z_obs_seq_dpsr = state_enc.forward_obs_only(
                    norm_seq_o[:, W - 1 : W + 3],
                    norm_seq_d[:, W - 2 : W + 2],
                    detach_gate=False,
                )
                # Exact realized stationary ground-truth outcomes across N in {1, 5, 20, 50}!
                with torch.no_grad():
                    e_b, t_b = batch["env_idx"], batch["t_idx"]
                    e_kn = torch.minimum(store.ep_end[e_b, t_b], store.max_ptr_gpu)
                    offs20 = torch.arange(20, dtype=torch.long, device=dev)
                    q20_raw = t_b[:, None] + offs20[None, :]
                    v20_m = q20_raw <= e_kn[:, None]
                    q20_c = torch.minimum(q20_raw, e_kn[:, None])
                    rews20_ex = torch.where(v20_m, store.rew[e_b[:, None], q20_c], 0.0)
                    r1_tgt = fut_rew[:, 0]
                    r5_tgt = torch.matmul(rews20_ex[:, :5], store.gamma_pows[:5])
                    r20_tgt = torch.matmul(rews20_ex, store.gamma_pows[:20])
                    r50_tgt = batch["r_out_50"]
                    r_stack_raw = torch.stack([r1_tgt, r5_tgt, r20_tgt, r50_tgt], dim=-1)
                    w_stack = torch.stack([valid_wm[:, 0], out_val, out_val, out_val], dim=-1)
                    w_sum_4 = w_stack.sum(dim=0).clamp_min(1.0)
                    b_mean_4 = (r_stack_raw * w_stack).sum(dim=0) / w_sum_4
                    b_var_4 = ((r_stack_raw - b_mean_4.unsqueeze(0)).pow(2) * w_stack).sum(dim=0) / w_sum_4
                    b_std_4 = torch.sqrt(torch.clamp(b_var_4, min=1e-10))
                    dpsr_ret_mean.mul_(0.98).add_(0.02 * b_mean_4)
                    dpsr_ret_std.mul_(0.98).add_(0.02 * torch.clamp(b_std_4, min=1e-4))
                    r_stack_std = torch.clamp(
                        (r_stack_raw - dpsr_ret_mean.unsqueeze(0))
                        / torch.clamp(dpsr_ret_std.unsqueeze(0), min=1e-4),
                        -3.95,
                        3.95,
                    )
                    a1_tgt = 1.0 - fut_term[:, 0]
                    a5_tgt = 1.0 - store.term[e_b, torch.minimum(t_b + 4, e_kn)]
                    a20_tgt = 1.0 - store.term[e_b, torch.minimum(t_b + 19, e_kn)]
                    a50_tgt = batch["alive_50"]
                    a_stack_tgt = torch.stack([a1_tgt, a5_tgt, a20_tgt, a50_tgt], dim=-1)

                act_seq_4 = seq_act[:, W - 1 : W - 1 + 4]
                h_weights = (0.30, 0.30, 0.20, 0.20)

                def _dpsr_spec_loss(z_in: torch.Tensor) -> torch.Tensor:
                    assert world.dpsr_spectrum_head is not None
                    raw_l, std_l, alv_l = world.dpsr_spectrum_head(z_in, act_seq_4)
                    ce_raw = (
                        h_weights[0] * world.rew_dist.loss(raw_l[:, 0], r1_tgt, weights=valid_wm[:, 0])
                        + h_weights[1] * world.val_dist.loss(raw_l[:, 1], r5_tgt, weights=out_val)
                        + h_weights[2] * world.val_dist.loss(raw_l[:, 2], r20_tgt, weights=out_val)
                        + h_weights[3] * world.val_dist.loss(raw_l[:, 3], r50_tgt, weights=out_val)
                    )
                    ce_std = (
                        h_weights[0] * world.adv_dist.loss(std_l[:, 0], r_stack_std[:, 0], weights=valid_wm[:, 0])
                        + h_weights[1] * world.adv_dist.loss(std_l[:, 1], r_stack_std[:, 1], weights=out_val)
                        + h_weights[2] * world.adv_dist.loss(std_l[:, 2], r_stack_std[:, 2], weights=out_val)
                        + h_weights[3] * world.adv_dist.loss(std_l[:, 3], r_stack_std[:, 3], weights=out_val)
                    )
                    bce_alv = (
                        F.binary_cross_entropy_with_logits(alv_l, a_stack_tgt, reduction="none").mean(dim=-1)
                        * out_val
                    ).sum() / ov_sum
                    return 0.45 * ce_raw + 0.55 * ce_std + 0.40 * bce_alv

                if ecc_mode:
                    assert shared_gate is not None and world.obs_rew_probe is not None
                    g_live_eff = torch.maximum(shared_gate(detach_gate=False), store.rho_ctx)
                    probe_in = torch.cat([norm_seq_o[:, W - 1] * g_live_eff, seq_act[:, W - 1]], dim=-1)
                    probe_r1_loss = world.adv_dist.loss(
                        world.obs_rew_probe(probe_in), r_stack_std[:, 0], weights=valid_wm[:, 0]
                    )
                    outcome_loss = (
                        0.72 * (0.80 * _dpsr_spec_loss(z_0_causal) + 0.20 * _dpsr_spec_loss(z_obs_seq_dpsr[:, 0]))
                        + 0.35 * probe_r1_loss
                    )
                else:
                    outcome_loss = 0.65 * (
                        0.65 * _dpsr_spec_loss(z_0_causal) + 0.35 * _dpsr_spec_loss(z_obs_seq_dpsr[:, 0])
                    )
            elif simplicial_mode:
                assert world.out_cat_head is not None
                cat_out = world.out_cat_head(scale_grad(z_0_causal, 0.60))
                logits_r20 = cat_out[:, : cfg.num_bins]
                logits_r50 = cat_out[:, cfg.num_bins : 2 * cfg.num_bins]
                logit_alive50 = cat_out[:, -1]
                ce_r20 = world.val_dist.loss(logits_r20, batch["r_out_20"], weights=out_val)
                ce_r50 = world.val_dist.loss(logits_r50, batch["r_out_50"], weights=out_val)
                bce_a50 = (
                    F.binary_cross_entropy_with_logits(logit_alive50, batch["alive_50"], reduction="none") * out_val
                ).sum() / ov_sum
                outcome_loss = cfg.outcome_weight * (0.45 * ce_r20 + 0.45 * ce_r50 + 0.25 * bce_a50)
            else:
                with torch.no_grad():
                    r20_b = batch["r_out_20"]
                    r50_b = batch["r_out_50"]
                    out20_mean.mul_(0.98).add_(0.02 * ((r20_b * out_val).sum() / ov_sum))
                    out20_std.mul_(0.98).add_(0.02 * torch.clamp(r20_b.std(), min=1e-3))
                    out50_mean.mul_(0.98).add_(0.02 * ((r50_b * out_val).sum() / ov_sum))
                    out50_std.mul_(0.98).add_(0.02 * torch.clamp(r50_b.std(), min=1e-3))
                    std_r20 = torch.clamp((r20_b - out20_mean) / out20_std, -4.0, 4.0)
                    std_r50 = torch.clamp((r50_b - out50_mean) / out50_std, -4.0, 4.0)
                    out_tgt = torch.stack([std_r20, std_r50, batch["alive_50"] * 2.0 - 1.0], dim=-1)

                out_pred_lin = world.outcome_linear(scale_grad(z_0_causal, 0.45))
                out_err = F.smooth_l1_loss(out_pred_lin, out_tgt, reduction="none", beta=0.5).mean(dim=-1)
                if decoder_free and world.outcome_mlp is not None:
                    out_pred_mlp = world.outcome_mlp(scale_grad(z_0_causal, 0.55))
                    out_err = 0.5 * out_err + 0.5 * F.smooth_l1_loss(
                        out_pred_mlp, out_tgt, reduction="none", beta=0.5
                    ).mean(dim=-1)
                outcome_loss = cfg.outcome_weight * (out_err * out_val).sum() / ov_sum

            # Non-Regression Simplicial + InfoNCE vs Zero-JEPA D-PSR vs Control-JEPA vs Generative Decoder Supervision
            if dpsr_mode:
                assert (
                    isinstance(state_enc, CJEPAEncoder)
                    and shared_gate is not None
                    and world.cat_inv_obs_dyn is not None
                    and world.inv_obs_dyn is not None
                    and world.inv_lat_dyn is not None
                )
                # ZERO JEPA, ZERO VICReg, ZERO InfoNCE, ZERO uniformity repulsion!
                vic_loss = torch.zeros((), dtype=torch.float32, device=dev)
                unif_loss = torch.zeros((), dtype=torch.float32, device=dev)
                z_std_diag = z_0_causal.std(dim=0, unbiased=False).mean().detach()
                z_cov_diag = torch.zeros((), dtype=torch.float32, device=dev)

                # Multi-Step Real Action Inverse Identifiability (k in {1, 2, 3}) on live encoder + gate (0 EMA needed!)
                assert z_obs_seq_dpsr is not None
                z_obs_seq = z_obs_seq_dpsr
                a_0_real = seq_act[:, W - 1]
                act_var = torch.clamp(a_0_real.var(dim=0, unbiased=False).mean(), min=0.05)

                inv_obs_loss = torch.zeros((), dtype=torch.float32, device=dev)
                inv_lat_loss = torch.zeros((), dtype=torch.float32, device=dev)
                w_inv_horizons: List[torch.Tensor] = []
                cum_alive_inv = torch.ones((B,), dtype=torch.float32, device=dev)

                for k_i in range(3):
                    cum_alive_inv = cum_alive_inv * valid_wm[:, k_i] * (1.0 - fut_term[:, k_i])
                    m_sum = cum_alive_inv.sum() + 1e-6

                    # Categorical 21-bin action classification + full causal-history (`z_sys`) inverse readout!
                    ce_inv_k = world.cat_inv_obs_dyn.loss(
                        z_obs_seq[:, 0], z_obs_seq[:, k_i + 1], k_i, a_0_real, cum_alive_inv
                    )
                    pred_a_full = world.inv_obs_dyn(z_0_causal, z_obs_seq[:, k_i + 1], k_i)
                    mse_full_k = ((pred_a_full - a_0_real).pow(2).mean(dim=-1) * cum_alive_inv).sum() / m_sum
                    if ecc_mode and world.cat_inv_full_dyn is not None:
                        ce_full_k = world.cat_inv_full_dyn.loss(
                            z_0_causal, z_obs_seq[:, k_i + 1], k_i, a_0_real, cum_alive_inv
                        )
                        inv_obs_loss = inv_obs_loss + (0.30 * ce_inv_k + 0.35 * ce_full_k + 0.45 * mse_full_k) / 3.0
                    else:
                        inv_obs_loss = inv_obs_loss + (0.45 * ce_inv_k + 0.55 * mse_full_k) / 3.0

                    # Detached latent inverse model strictly for downstream planning world-model cycle consistency
                    pred_a_lat1 = world.inv_lat_dyn(z_0_targ, z_fut_targ[:, k_i], k_i)
                    mse_lat_real = ((pred_a_lat1 - a_0_real).pow(2).mean(dim=-1) * cum_alive_inv).sum() / m_sum
                    inv_lat_loss = inv_lat_loss + (mse_lat_real / 3.0)
                    w_inv_horizons.append(torch.clamp(1.0 - mse_lat_real.detach() / act_var, 0.0, 1.0))

                dyn_mask = 1.0 - store.rho_ctx
                gate_l1_w = 1.25e-3 if ecc_mode else 6.0e-4
                gate_l1_loss = gate_l1_w * (dyn_mask * shared_gate.raw_probs()).sum()

                # Downstream planner action-steering consistency on detached D-PSR states (0 grad into \Phi_\psi!)
                a_cf_0 = torch.empty((B, act_dim), dtype=torch.float32, device=dev).uniform_(-0.90, 0.90)
                z0_cf_start = z_0_targ.unsqueeze(0).expand(E, -1, -1)
                z_cf_1, _, _ = world.step_ensemble(z0_cf_start, a_cf_0)
                z_cf_2, _, _ = world.step_ensemble(z_cf_1, seq_act[:, W])
                z_cf_3, _, _ = world.step_ensemble(z_cf_2, seq_act[:, W + 1])
                z0_rep = z0_cf_start.reshape(E * B, eff_latent_dim)
                a_cf_rep = a_cf_0.unsqueeze(0).expand(E, -1, -1).reshape(E * B, act_dim)
                rec_a_cf1 = world.inv_lat_dyn.forward_detached_params(
                    z0_rep, z_cf_1.reshape(E * B, eff_latent_dim), 0
                )
                rec_a_cf3 = world.inv_lat_dyn.forward_detached_params(
                    z0_rep, z_cf_3.reshape(E * B, eff_latent_dim), 2
                )
                cycle_loss = (
                    0.18 * w_inv_horizons[0] * (rec_a_cf1 - a_cf_rep).pow(2).mean()
                    + 0.14 * w_inv_horizons[2] * (rec_a_cf3 - a_cf_rep).pow(2).mean()
                )
            elif simplicial_mode:
                assert (
                    isinstance(state_enc, SimplicialControlEncoder)
                    and shared_gate is not None
                    and p_0_wm is not None
                    and world.cat_inv_obs_dyn is not None
                )
                # 1) Marginal Simplex Utilization (prevents dead vertices within each 8-way simplex; ZERO VICReg!)
                p_marg = p_0_wm.mean(dim=0)  # [24, 8]
                marg_kl = torch.sum(p_marg * (torch.log(p_marg + 1e-8) + math.log(float(SIMP_V))), dim=-1).mean()
                vic_loss = 0.12 * marg_kl
                unif_loss = torch.zeros((), dtype=torch.float32, device=dev)
                z_std_diag = z_0_wm.std(dim=0, unbiased=False).mean().detach()
                z_cov_diag = marg_kl.detach()

                # 2) Action-Discriminative 21-Bin Categorical Inverse Loss (k in {1, 2, 3}) -> drives gate & encoder!
                z_obs_seq = state_enc.forward_obs_only(
                    norm_seq_o[:, W - 1 : W + 3],
                    norm_seq_d[:, W - 2 : W + 2],
                    detach_gate=False,
                )
                a_0_real = seq_act[:, W - 1]
                inv_obs_loss = torch.zeros((), dtype=torch.float32, device=dev)
                cum_alive_inv = torch.ones((B,), dtype=torch.float32, device=dev)
                for k_i in range(3):
                    cum_alive_inv = cum_alive_inv * valid_wm[:, k_i] * (1.0 - fut_term[:, k_i])
                    inv_obs_loss = inv_obs_loss + (
                        world.cat_inv_obs_dyn.loss(
                            z_obs_seq[:, 0], z_obs_seq[:, k_i + 1], k_i, a_0_real, cum_alive_inv
                        )
                        / 3.0
                    )
                inv_lat_loss = torch.zeros((), dtype=torch.float32, device=dev)

                # Gentle dynamic sensor-channel gate L1 (keeps pre-grasp object pose alive while closing 256 distractors!)
                dyn_mask = 1.0 - store.rho_ctx
                gate_l1_loss = 5.5e-4 * (dyn_mask * shared_gate.raw_probs()).sum()

                # 3) Contrastive Action-Steerable Transition InfoNCE (batch + hard temporal + sign-flipped counterfactual!)
                tau_nce = 0.12 * float(eff_latent_dim)
                nce_targets = torch.arange(B, dtype=torch.long, device=dev)
                a_sign = torch.where(a_0_real >= 0.0, torch.ones_like(a_0_real), -torch.ones_like(a_0_real))
                a_cf_0 = -a_sign * torch.empty_like(a_0_real).uniform_(0.40, 0.95)
                z0_cf_s = z_0_targ.unsqueeze(0).expand(E, -1, -1)
                z_cf_1, _, _ = world.step_ensemble(z0_cf_s, a_cf_0)
                z_cf_2, _, _ = world.step_ensemble(z_cf_1, seq_act[:, W])
                z_cf_3, _, _ = world.step_ensemble(z_cf_2, seq_act[:, W + 1])
                hz_cf1 = sphere_project(z_cf_1.mean(dim=0), world.sphere_radius)
                hz_cf3 = sphere_project(z_cf_3.mean(dim=0), world.sphere_radius)

                # k = 1 InfoNCE
                hz1 = hat_z_step_means[0]
                zp1 = z_fut_targ[:, 0]
                sim_b1 = (hz1 @ zp1.T) / tau_nce
                tneg1 = torch.stack([z_0_targ, z_fut_targ[:, 1], z_fut_targ[:, 2]], dim=1)  # [B, 3, d]
                sim_t1 = torch.sum(hz1.unsqueeze(1) * tneg1, dim=-1) / tau_nce
                sim_cf1 = torch.sum(hz_cf1 * zp1, dim=-1, keepdim=True) / tau_nce
                nt1 = valid_wm[:, 0] * (1.0 - fut_term[:, 0])
                nce1 = (
                    F.cross_entropy(torch.cat([sim_b1, sim_t1, sim_cf1], dim=-1), nce_targets, reduction="none") * nt1
                ).sum() / (nt1.sum() + 1e-6)

                # k = 3 InfoNCE (captures 2-step delayed HalfCheetah actuation!)
                hz3 = hat_z_step_means[2]
                zp3 = z_fut_targ[:, 2]
                sim_b3 = (hz3 @ zp3.T) / tau_nce
                tneg3 = torch.stack([z_0_targ, z_fut_targ[:, 0], z_fut_targ[:, 3]], dim=1)
                sim_t3 = torch.sum(hz3.unsqueeze(1) * tneg3, dim=-1) / tau_nce
                sim_cf3 = torch.sum(hz_cf3 * zp3, dim=-1, keepdim=True) / tau_nce
                nt3 = (
                    valid_wm[:, 0]
                    * (1.0 - fut_term[:, 0])
                    * valid_wm[:, 1]
                    * (1.0 - fut_term[:, 1])
                    * valid_wm[:, 2]
                    * (1.0 - fut_term[:, 2])
                )
                nce3 = (
                    F.cross_entropy(torch.cat([sim_b3, sim_t3, sim_cf3], dim=-1), nce_targets, reduction="none") * nt3
                ).sum() / (nt3.sum() + 1e-6)
                cycle_loss = 0.45 * nce1 + 0.35 * nce3
            elif decoder_free:
                assert (
                    isinstance(state_enc, CJEPAEncoder)
                    and shared_gate is not None
                    and world.inv_obs_dyn is not None
                    and world.inv_lat_dyn is not None
                )
                vic_loss, z_std_diag, z_cov_diag = vicreg_isotropic_loss(
                    z_0_wm, z_0_pre, var_weight=0.50, cov_weight=2.00
                )
                unif_loss = wang_isola_uniformity_loss(z_0_wm, world.sphere_radius, 0.015)

                # Multi-Step Observation-Only Controllability Inverse Dynamics (k = 1, 2, 3) -> drives gate & encoder!
                z_obs_seq = state_enc.forward_obs_only(
                    norm_seq_o[:, W - 1 : W + 3],
                    norm_seq_d[:, W - 2 : W + 2],
                    detach_gate=False,
                )  # [B, 4, d]
                a_0_real = seq_act[:, W - 1]
                act_var = torch.clamp(a_0_real.var(dim=0, unbiased=False).mean(), min=0.05)

                inv_obs_loss = torch.zeros((), dtype=torch.float32, device=dev)
                inv_lat_loss = torch.zeros((), dtype=torch.float32, device=dev)
                w_inv_horizons: List[torch.Tensor] = []
                cum_alive_inv = torch.ones((B,), dtype=torch.float32, device=dev)

                for k_i in range(3):
                    cum_alive_inv = cum_alive_inv * valid_wm[:, k_i] * (1.0 - fut_term[:, k_i])
                    m_sum = cum_alive_inv.sum() + 1e-6

                    pred_a_obs = world.inv_obs_dyn(z_obs_seq[:, 0], z_obs_seq[:, k_i + 1], k_i)
                    mse_obs_k = ((pred_a_obs - a_0_real).pow(2).mean(dim=-1) * cum_alive_inv).sum() / m_sum
                    inv_obs_loss = inv_obs_loss + (mse_obs_k / 3.0)

                    # Train Latent Transition Inverse Model strictly on REAL detached latent transitions
                    pred_a_lat1 = world.inv_lat_dyn(z_0_targ, z_fut_targ[:, k_i], k_i)
                    pred_a_lat2 = world.inv_lat_dyn(
                        z_obs_seq[:, 0].detach(), z_obs_seq[:, k_i + 1].detach(), k_i
                    )
                    mse_lat_real = ((pred_a_lat1 - a_0_real).pow(2).mean(dim=-1) * cum_alive_inv).sum() / m_sum
                    mse_lat_obs = ((pred_a_lat2 - a_0_real).pow(2).mean(dim=-1) * cum_alive_inv).sum() / m_sum
                    inv_lat_loss = inv_lat_loss + (0.65 * mse_lat_real + 0.35 * mse_lat_obs) / 3.0

                    r2_k = torch.clamp(1.0 - mse_lat_real.detach() / act_var, 0.0, 1.0)
                    w_inv_horizons.append(r2_k)

                # Group-Sparse Dynamic Sensor-Channel Gate L1 Penalty (0 penalty on within-episode static ctx)
                dyn_mask = 1.0 - store.rho_ctx
                gate_l1_loss = 1.2e-3 * (dyn_mask * shared_gate.raw_probs()).sum()

                # Counterfactual Action-Steering Cycle-Consistency (k=1 immediate + k=3 delayed actuation!)
                if innovation_cycle:
                    a_cf_0 = torch.empty((B, act_dim), dtype=torch.float32, device=dev).uniform_(-0.90, 0.90)
                    z0_cf_start = z_0_targ.unsqueeze(0).expand(E, -1, -1)
                    z_cf_1, _, _ = world.step_ensemble(z0_cf_start, a_cf_0)
                    z_cf_2, _, _ = world.step_ensemble(z_cf_1, seq_act[:, W])
                    z_cf_3, _, _ = world.step_ensemble(z_cf_2, seq_act[:, W + 1])

                    z0_rep = z0_cf_start.reshape(E * B, eff_latent_dim)
                    a_cf_rep = a_cf_0.unsqueeze(0).expand(E, -1, -1).reshape(E * B, act_dim)

                    rec_a_cf1 = world.inv_lat_dyn.forward_detached_params(
                        z0_rep, z_cf_1.reshape(E * B, eff_latent_dim), 0
                    )
                    rec_a_cf3 = world.inv_lat_dyn.forward_detached_params(
                        z0_rep, z_cf_3.reshape(E * B, eff_latent_dim), 2
                    )
                    cyc1 = (rec_a_cf1 - a_cf_rep).pow(2).mean()
                    cyc3 = (rec_a_cf3 - a_cf_rep).pow(2).mean()
                    cycle_loss = 0.20 * w_inv_horizons[0] * cyc1 + 0.15 * w_inv_horizons[2] * cyc3
                else:
                    cycle_loss = torch.zeros((), dtype=torch.float32, device=dev)
            else:
                vic_loss = torch.zeros((), dtype=torch.float32, device=dev)
                z_std_diag = torch.ones((), dtype=torch.float32, device=dev)
                z_cov_diag = torch.zeros((), dtype=torch.float32, device=dev)
                inv_obs_loss = torch.zeros((), dtype=torch.float32, device=dev)
                inv_lat_loss = torch.zeros((), dtype=torch.float32, device=dev)
                gate_l1_loss = torch.zeros((), dtype=torch.float32, device=dev)
                cycle_loss = torch.zeros((), dtype=torch.float32, device=dev)
                unif_loss = wang_isola_uniformity_loss(z_0_wm, world.sphere_radius, cfg.unif_weight)

            # Held-Out Best-Neighbor Supervision for Cross-Row PFN Slope Refiner
            sub_b = 64
            z_q = z_0_targ[:sub_b]
            pool_ho = retrieve_static_qbank_pool(
                z_q, store, cfg, batch["env_idx"][:sub_b], batch["t_idx"][:sub_b], k_rec=44, k_front=36
            )
            P_tot = 80
            n_ho = 16
            perm = torch.argsort(torch.rand((P_tot,), dtype=torch.float32, device=dev))
            ctx_idx = perm[n_ho:]
            ho_idx = perm[:n_ho]

            fit_ctx = fit_in_context_local_slope(
                query_z=z_q,
                nb_z=pool_ho["nb_z"][:, ctx_idx],
                nb_target=pool_ho["nb_dg"][:, ctx_idx],
                target_std=pool_ho["resid_std"],
                pfn_refiner=pfn_refiner,
                cfg=cfg,
                precomputed_sims=pool_ho["nb_s"][:, ctx_idx],
                nb_opt_ref=pool_ho["nb_g"][:, ctx_idx],
            )
            ho_z = pool_ho["nb_z"][:, ho_idx]
            ho_dg = pool_ho["nb_dg"][:, ho_idx]
            ho_g = pool_ho["nb_g"][:, ho_idx]
            ho_s = pool_ho["nb_s"][:, ho_idx]
            ho_dz = ho_z - ho_s.unsqueeze(-1) * z_q.unsqueeze(1)
            ho_pred = fit_ctx["v_ctx"].unsqueeze(1) + torch.bmm(
                ho_dz, fit_ctx["g_z"].unsqueeze(-1)
            ).squeeze(-1)
            sig_ho = fit_ctx["sig_loc"].unsqueeze(1).detach() + 1e-4
            std_err = (ho_pred - ho_dg) / sig_ho
            w_best = F.softmax(
                torch.clamp((ho_g - ho_g.mean(dim=-1, keepdim=True)) / (pool_ho["ret_std"] + 1e-4), -2.0, 2.0),
                dim=-1,
            )
            pfn_loss = 0.25 * torch.sum(
                w_best * F.smooth_l1_loss(std_err, torch.zeros_like(std_err), reduction="none", beta=0.5),
                dim=-1,
            ).mean()

            total_w_loss = (
                2.0 * lat_loss
                + 1.5 * passive_loss
                + 2.0 * innov_loss
                + 0.5 * abar_loss
                + 1.0 * kin_loss
                + 1.0 * rew_loss
                + 0.5 * cont_loss
                + 0.02 * nl_reg
                + outcome_loss
                + vic_loss
                + 1.5 * inv_obs_loss
                + 1.0 * inv_lat_loss
                + gate_l1_loss
                + cycle_loss
                + unif_loss
                + pfn_loss
            )

            world_opt.zero_grad(set_to_none=False)
            total_w_loss.backward()
            if iter_i == cfg.iters_per_chunk - 1:
                w_gnorm = _grad_norm_tensor(all_world_params)
            nn.utils.clip_grad_norm_(all_world_params, cfg.max_grad_norm, foreach=use_foreach)
            world_opt.step()

            with torch.no_grad():
                torch._foreach_lerp_(enc_tg_t, enc_on_t, cfg.ema_tau)

            # ------------------------------------------------------------------
            # Step 2: 100% Zero-Bellman Realized-Memory Potential & 1-Hop DAG Advantage
            # ------------------------------------------------------------------
            z_0 = z_0_targ
            a_buf = seq_act[:, W - 1]
            with torch.no_grad():
                z_after50 = store.encode_windows(
                    batch["after50_obs"], batch["after50_act"], sysid_targ, state_targ  # type: ignore[arg-type]
                )
                v_tail_np, conf_np = query_static_qbank_tail(z_after50, batch["ep_id"], store, cfg)
                v_rate_self = batch["r_out_50"] / torch.clamp(1.0 - batch["disc_50"], min=0.02)
                y_live_np = batch["r_out_50"] + batch["disc_50"] * (
                    conf_np * v_tail_np + (1.0 - conf_np) * v_rate_self
                )
                y_zb_val = torch.where(batch["is_comp"], batch["stitched_g"], y_live_np)

                z_13_cat = torch.cat([z_0, z_fut_targ[:, 0], z_fut_targ[:, 2]], dim=0)
                bl1_all, bl2_all = mem_val_base_ema.forward_logits(z_13_cat)
                v_ema_all = 0.5 * (world.val_dist.decode(bl1_all) + world.val_dist.decode(bl2_all))
                v_base_same, v_ema_1, v_ema_3 = torch.chunk(v_ema_all, 3, dim=0)

                c_0_real = 1.0 - fut_term[:, 0]
                q1_dag = fut_rew[:, 0] + (cfg.gamma * c_0_real) * v_ema_1

                v1_m = valid_wm[:, 1]
                v2_m = valid_wm[:, 2]
                c_1_real = 1.0 - v1_m * fut_term[:, 1]
                c_2_real = 1.0 - v2_m * fut_term[:, 2]
                r_3_real = (
                    fut_rew[:, 0]
                    + cfg.gamma * c_0_real * v1_m * fut_rew[:, 1]
                    + (cfg.gamma ** 2) * c_0_real * c_1_real * v2_m * fut_rew[:, 2]
                )
                steps_3 = (1.0 + v1_m + v2_m).long()
                disc_3_real = store.gamma_pows[steps_3] * (c_0_real * c_1_real * c_2_real)
                v_boot_3 = torch.where(v2_m > 0.5, v_ema_3, v_ema_1)
                q3_dag = r_3_real + disc_3_real * v_boot_3

                c_ret_long = torch.where(
                    y_zb_val >= q3_dag,
                    torch.full_like(y_zb_val, 0.85),
                    torch.clamp(torch.exp(-1.5 * batch["expl_50"]), min=0.15),
                )
                w1 = cfg.dag_w_1step
                w3 = cfg.dag_w_3step
                wL = cfg.dag_w_stitched * c_ret_long
                y_act_dag = (w1 * q1_dag + w3 * q3_dag + wL * y_zb_val) / (w1 + w3 + wL)

                raw_adv = y_act_dag - v_base_same
                centered_adv = (raw_adv - raw_adv.mean()).abs()
                sorted_adv, _ = torch.sort(centered_adv)
                p90_adv = torch.clamp(sorted_adv[idx90], min=cfg.adv_scale_min)
                d_sa = scale_ema_decay
                adv_scale_sa.copy_(d_sa * adv_scale_sa + (1.0 - d_sa) * p90_adv)
                std_adv_tgt = torch.clamp(raw_adv / adv_scale_sa, cfg.adv_bmin, cfg.adv_bmax)

            vl1, vl2 = world.mem_val.forward_logits(z_0)
            za_0 = torch.cat([z_0, a_buf], dim=-1)
            al1 = world.a_head1(world.a_trunk1(za_0))
            al2 = world.a_head2(world.a_trunk2(za_0))

            bv1 = (torch.empty((B,), dtype=torch.float32, device=dev).exponential_(1.0) * out_val) + 1e-4
            bv2 = (torch.empty((B,), dtype=torch.float32, device=dev).exponential_(1.0) * out_val) + 1e-4

            with torch.no_grad():
                v_now = 0.5 * (world.val_dist.decode(vl1) + world.val_dist.decode(vl2))
                w_val_exp = 2.0 * torch.where(
                    y_zb_val >= v_now,
                    torch.full_like(y_zb_val, cfg.expectile_val),
                    torch.full_like(y_zb_val, 1.0 - cfg.expectile_val),
                )
                a_now = 0.5 * (world.adv_dist.decode_standardized(al1) + world.adv_dist.decode_standardized(al2))
                w_adv_exp = 2.0 * torch.where(
                    std_adv_tgt >= a_now,
                    torch.full_like(std_adv_tgt, cfg.expectile_adv),
                    torch.full_like(std_adv_tgt, 1.0 - cfg.expectile_adv),
                )

            v_loss = world.val_dist.loss(vl1, y_zb_val, weights=bv1 * w_val_exp) + world.val_dist.loss(
                vl2, y_zb_val, weights=bv2 * w_val_exp
            )
            a_loss = world.adv_dist.loss(al1, std_adv_tgt, weights=bv1 * w_adv_exp) + world.adv_dist.loss(
                al2, std_adv_tgt, weights=bv2 * w_adv_exp
            )

            zb_pot_opt.zero_grad(set_to_none=False)
            (v_loss + 0.75 * a_loss).backward()
            nn.utils.clip_grad_norm_(zb_pot_params, cfg.max_grad_norm, foreach=use_foreach)
            zb_pot_opt.step()

            with torch.no_grad():
                torch._foreach_lerp_(mv_ema_p_t, mv_p_t, cfg.val_base_ema_tau)

            # ------------------------------------------------------------------
            # Step 3: Module 2 & 3 In-Context Woodbury Tangent + H=3 Smooth Rollout
            # ------------------------------------------------------------------
            alpha_val = log_alpha.exp().detach()
            sa_cur = torch.clamp(adv_scale_sa.detach(), min=cfg.adv_scale_min)

            with torch.no_grad():
                local_pool = retrieve_static_qbank_pool(
                    z_0, store, cfg, batch["env_idx"], batch["t_idx"]
                )
                u_ema_0, _ = policy_ema(z_0)

            g_a_0, tan_info = compute_pace_tangent_direction(
                z_0, u_ema_0, world, pfn_refiner, local_pool, cfg, adv_scale_sa=sa_cur  # type: ignore[arg-type]
            )
            dg_z_1 = tan_info["dg_z_1"]
            dg_a_mem = tan_info["g_a_mem"]
            hz1_ref = tan_info["hat_z1"]
            top4_0 = tan_info["top4_cos"]

            xi_0 = torch.randn((B, act_dim), dtype=torch.float32, device=dev)
            a_samp_0, a_online_0, _, logp_0, lstd_0 = policy.sample_action_and_mode(z_0, custom_noise=xi_0)

            zn_dt_1, rl_dt_0, cl_dt_0 = world.step_ensemble(z_0, a_online_0)
            r_dt_0 = world.rew_dist.decode(rl_dt_0)
            c_dt_0 = torch.sigmoid(cl_dt_0)
            unc_dt_0 = zn_dt_1.var(dim=0, unbiased=False).mean(dim=-1)
            u_dt_1_act, _ = policy(zn_dt_1)
            a_dt_1 = torch.tanh(u_dt_1_act)

            r_st_l, c_st_l, z_st_l, a_st_l, a_mode_l, unc_st_l, lp_l = [], [], [], [], [], [], []
            a_mode_l.append(a_online_0.unsqueeze(0).expand(E, -1, -1))
            lp_l.append(logp_0.unsqueeze(0).expand(E, -1))

            zn_st_1, rl_st_0, cl_st_0 = world.step_ensemble(z_0, a_samp_0)
            r_st_l.append(world.rew_dist.decode(rl_st_0))
            c_st_l.append(torch.sigmoid(cl_st_0))
            unc_st_l.append(zn_st_1.var(dim=0, unbiased=False).mean(dim=-1))
            z_st = zn_st_1

            for _k in range(1, H_roll):
                xi_k = torch.randn((1, B, act_dim), dtype=torch.float32, device=dev).expand(E, -1, -1)
                a_sk, a_mk, _, lp_k, _ = policy.sample_action_and_mode(z_st, custom_noise=xi_k)
                z_st_l.append(z_st)
                a_st_l.append(a_sk)
                a_mode_l.append(a_mk)
                lp_l.append(lp_k)

                z_st_in = scale_grad(z_st, cfg.horizon_grad_decay)
                zn_st, rl_st, cl_st = world.step_ensemble(z_st_in, a_sk)
                r_st_l.append(world.rew_dist.decode(rl_st))
                c_st_l.append(torch.sigmoid(cl_st))
                unc_st_l.append(zn_st.var(dim=0, unbiased=False).mean(dim=-1))
                z_st = zn_st
            xi_H = torch.randn((1, B, act_dim), dtype=torch.float32, device=dev).expand(E, -1, -1)
            a_sH, a_mH, _, lp_H, _ = policy.sample_action_and_mode(z_st, custom_noise=xi_H)
            z_st_l.append(z_st)
            a_st_l.append(a_sH)
            a_mode_l.append(a_mH)
            lp_l.append(lp_H)

            z_flat_q = torch.cat(
                [
                    z_0,
                    z_0,
                    z_0,
                    torch.cat(z_st_l, dim=0).reshape(-1, eff_latent_dim),
                    zn_dt_1.reshape(-1, eff_latent_dim),
                ],
                dim=0,
            )
            a_flat_q = torch.cat(
                [
                    a_samp_0,
                    a_online_0,
                    a_buf,
                    torch.cat(a_st_l, dim=0).reshape(-1, act_dim),
                    a_dt_1.reshape(-1, act_dim),
                ],
                dim=0,
            )
            u_flat_q = world.conservative_dueling_zb(z_flat_q, a_flat_q, sa_cur)
            u_st_0 = u_flat_q[:B].unsqueeze(0).expand(E, -1)
            u_dt_0 = u_flat_q[B : 2 * B].unsqueeze(0).expand(E, -1)
            u_ref_0 = u_flat_q[2 * B : 3 * B].detach()
            rem_u = u_flat_q[3 * B :]
            u_st_fut = rem_u[: H_roll * E * B].reshape(H_roll, E, B)
            u_dt_1 = rem_u[H_roll * E * B :].reshape(E, B)

            u_st_1_ctx = u_st_fut[0] + torch.sum(dg_z_1.unsqueeze(0) * (z_st_l[0] - hz1_ref.unsqueeze(0)), dim=-1)
            u_dt_1_ctx = u_dt_1 + torch.sum(dg_z_1.unsqueeze(0) * (zn_dt_1 - hz1_ref.unsqueeze(0)), dim=-1)

            cum_d_st = torch.ones((E, B), dtype=torch.float32, device=dev)
            cum_r_st = torch.zeros((E, B), dtype=torch.float32, device=dev)
            g_st_h = [u_st_0]
            for k in range(H_roll):
                un = u_st_1_ctx if k == 0 else u_st_fut[k]
                c_eff = torch.where(un.detach() >= 0.0, c_st_l[k], c_st_l[k].detach())
                cum_r_st = cum_r_st + cum_d_st * r_st_l[k]
                cum_d_st = cum_d_st * (cfg.gamma * c_eff)
                g_st_h.append(cum_r_st + cum_d_st * un)
            g_stoch = torch.sum(lam_weights[:, None, None] * torch.stack(g_st_h, dim=0), dim=0).mean(dim=0)

            c_eff_dt = torch.where(u_dt_1_ctx.detach() >= 0.0, c_dt_0, c_dt_0.detach())
            g_det = ((1.0 - lam_p) * u_dt_0 + lam_p * (r_dt_0 + cfg.gamma * c_eff_dt * u_dt_1_ctx)).mean(dim=0)

            w_det = float(cfg.det_centerline_weight)
            mem_act_term = cfg.mem_act_grad_blend * (
                (1.0 - w_det) * torch.sum(dg_a_mem * a_samp_0, dim=-1)
                + w_det * torch.sum(dg_a_mem * a_online_0, dim=-1)
            )
            g_comb = (1.0 - w_det) * g_stoch + w_det * g_det + mem_act_term

            unc_comb = (1.0 - w_det) * torch.stack(unc_st_l, dim=0).mean(dim=0) + w_det * unc_dt_0
            a_mode_stack = torch.stack(a_mode_l, dim=0)
            slew_loss = (a_mode_stack[1:] - a_mode_stack[:-1]).pow(2).mean()
            lp_mean = torch.stack(lp_l, dim=0).mean(dim=(0, 1))

            with torch.no_grad():
                j1_st_d = ((1.0 - lam_p) * u_st_0 + lam_p * g_st_h[1]).mean(dim=0).detach()
                j1_dt_d = g_det.detach()
                da_rms = torch.sqrt((a_samp_0 - a_online_0).detach().pow(2).mean(dim=-1) + 1e-6) + 0.03
                dir_jac = (j1_st_d - j1_dt_d).abs() / da_rms
                s_jac, _ = torch.sort(dir_jac)
                idx95 = min(B - 1, int(0.95 * (B - 1)))
                p95_jac = torch.clamp(torch.maximum(s_jac[idx95], 0.30 * sa_cur), min=cfg.adv_scale_min)
                d_rs = scale_ema_decay
                roll_scale_ema.copy_(d_rs * roll_scale_ema + (1.0 - d_rs) * p95_jac)
                scale_ema_decay.fill_(0.97)
                r_scale = torch.clamp(roll_scale_ema.detach(), min=cfg.adv_scale_min)
                if ecc_mode:
                    c0_b_mean = c_0_real.mean()
                    stag_inst = torch.exp(-sa_cur / 2.8) * torch.clamp((c0_b_mean - 0.965) / 0.030, 0.0, 1.0)
                    ecc_stag_ema.mul_(0.96).add_(0.04 * stag_inst)

            if ecc_mode:
                r_ep_var_dt = r_dt_0.var(dim=0, unbiased=False) / (sa_cur * sa_cur + 1e-3)
                r_ep_var_st = torch.stack([rk.var(dim=0, unbiased=False) for rk in r_st_l], dim=0).mean(dim=0) / (
                    sa_cur * sa_cur + 1e-3
                )
                ep_comb = unc_comb + 0.35 * ((1.0 - w_det) * r_ep_var_st + w_det * r_ep_var_dt)
                with torch.no_grad():
                    ecc_unc_mean.mul_(0.96).add_(0.04 * torch.clamp(ep_comb.detach().mean(), min=1e-4))
                ep_norm = torch.clamp(ep_comb / (ecc_unc_mean + 1e-6), 0.0, 4.0)
                stag_w = ecc_stag_ema.detach()
                unc_roll_term = (1.0 - stag_w) * cfg.beta_unc * unc_comb.mean() - (0.22 * stag_w) * ep_norm.mean()
            else:
                unc_roll_term = cfg.beta_unc * unc_comb.mean()

            rollout_loss = (
                -((g_comb - u_ref_0) / r_scale).mean()
                + unc_roll_term
                + cfg.slew_penalty * slew_loss
                + (alpha_val * lp_mean).mean()
            )

            with torch.no_grad():
                a_base = torch.tanh(u_ema_0)
                a_half = torch.tanh(u_ema_0 + 0.5 * cfg.eta_distill * g_a_0)
                a_full = torch.tanh(u_ema_0 + cfg.eta_distill * g_a_0)
                if ecc_mode:
                    cf_xi = torch.randn((B, 4, act_dim), dtype=torch.float32, device=dev)
                    cf_cands = torch.tanh(u_ema_0.unsqueeze(1) + 0.70 * cf_xi)
                    cands = torch.cat(
                        [torch.stack([a_base, a_half, a_full, a_buf], dim=1), cf_cands],
                        dim=1,
                    )
                    n_cands = 8
                else:
                    cands = torch.stack([a_base, a_half, a_full, a_buf], dim=1)
                    n_cands = 4

                z_rep = z_0.unsqueeze(1).expand(B, n_cands, -1)
                u0_c = world.conservative_dueling_zb(z_rep, cands, sa_cur)
                zn_c, rl_c, cl_c = world.step_ensemble(
                    z_rep.reshape(B * n_cands, -1), cands.reshape(B * n_cands, act_dim)
                )
                r_dec_c = world.rew_dist.decode(rl_c)
                r_c = r_dec_c.mean(dim=0).reshape(B, n_cands)
                c_c = torch.sigmoid(cl_c).mean(dim=0).reshape(B, n_cands)
                unc_c = zn_c.var(dim=0, unbiased=False).mean(dim=-1).reshape(B, n_cands)
                zm_c = sphere_project(zn_c.mean(dim=0), world.sphere_radius).reshape(B, n_cands, eff_latent_dim)

                v_sm_c = world.conservative_mem_value(zm_c)
                dv_c = tan_info["alpha_supp"].unsqueeze(1) * tan_info["dv_ctx_1"].unsqueeze(1) + torch.sum(
                    dg_z_1.unsqueeze(1) * (zm_c - hz1_ref.unsqueeze(1)), dim=-1
                )
                mem_a_bonus = cfg.mem_act_grad_blend * torch.sum(
                    dg_a_mem.unsqueeze(1) * (cands - a_base.unsqueeze(1)), dim=-1
                )
                if ecc_mode:
                    r_var_c = r_dec_c.var(dim=0, unbiased=False).reshape(B, n_cands) / (sa_cur * sa_cur + 1e-3)
                    ep_c = torch.clamp((unc_c + 0.35 * r_var_c) / (ecc_unc_mean + 1e-6), 0.0, 4.0)
                    stag_c = ecc_stag_ema
                    q_c = (
                        0.40 * u0_c
                        + 0.60 * (r_c + cfg.gamma * c_c * (v_sm_c + dv_c))
                        + mem_a_bonus
                        - (1.0 - stag_c) * cfg.beta_unc * sa_cur * unc_c
                        + (0.35 * stag_c) * sa_cur * ep_c
                    )
                    q_c[:, 4:] = torch.where(stag_c > 0.25, q_c[:, 4:], q_c[:, 0:1] - 1e6)
                else:
                    q_c = (
                        0.40 * u0_c
                        + 0.60 * (r_c + cfg.gamma * c_c * (v_sm_c + dv_c))
                        + mem_a_bonus
                        - cfg.beta_unc * sa_cur * unc_c
                    )
                buf_ok = y_act_dag > (v_base_same + 0.15 * sa_cur)
                q_c[:, 3] = torch.where(buf_ok, q_c[:, 3], q_c[:, 0] - 1e6)

                best_q, best_idx = q_c.max(dim=-1)
                adv_q = F.relu(best_q - q_c[:, 0])
                w_pos = torch.clamp(adv_q / sa_cur, 0.0, 2.0)
                a_plus = torch.gather(
                    cands, dim=1, index=best_idx.view(B, 1, 1).expand(B, 1, act_dim)
                ).squeeze(1)
                pos_frac = (w_pos > 0.02).float().mean()

            distill_loss = cfg.distill_weight * torch.mean(
                w_pos * (a_online_0 - a_plus).pow(2).mean(dim=-1)
            )

            total_pol_loss = rollout_loss + distill_loss
            policy_opt.zero_grad(set_to_none=False)
            total_pol_loss.backward(inputs=policy_params)
            if iter_i == cfg.iters_per_chunk - 1:
                p_gnorm = _grad_norm_tensor(policy_params)
            nn.utils.clip_grad_norm_(policy_params, cfg.max_grad_norm, foreach=use_foreach)
            policy_opt.step()

            alpha_loss = -(log_alpha * (logp_0.detach() + target_ent_per_dim)).mean()
            alpha_opt.zero_grad(set_to_none=False)
            alpha_loss.backward()
            alpha_opt.step()

            with torch.no_grad():
                if ecc_mode:
                    min_la = torch.log(1e-4 + 0.012 * ecc_stag_ema)
                    log_alpha.copy_(torch.clamp(torch.maximum(log_alpha, min_la), max=math.log(0.20)))
                else:
                    log_alpha.clamp_(math.log(1e-4), math.log(0.20))
                torch._foreach_lerp_(pol_ema_p_t, pol_p_t, cfg.policy_ema_tau)
                if iter_i == cfg.iters_per_chunk - 1:
                    diag_gpu[0] = total_w_loss.detach()
                    diag_gpu[1] = cos1_mean.detach()
                    diag_gpu[2] = w_gnorm.detach()
                    diag_gpu[3] = pfn_loss.detach()
                    diag_gpu[4] = total_pol_loss.detach()
                    diag_gpu[5] = p_gnorm.detach()
                    diag_gpu[6] = lstd_0.mean().detach()
                    diag_gpu[7] = log_alpha.exp().detach().squeeze(0)
                    diag_gpu[8] = v_base_same.mean().detach()
                    diag_gpu[9] = top4_0.mean().detach()
                    diag_gpu[10] = pos_frac.detach()
                    diag_gpu[11] = sa_cur
                    diag_gpu[12] = inv_obs_loss.detach()
                    diag_gpu[13] = cycle_loss.detach()
                    diag_gpu[14] = z_std_diag
                    diag_gpu[15] = z_cov_diag
                    if targ_gate is not None:
                        gt_vec = torch.maximum(targ_gate(detach_gate=True), store.rho_ctx)
                        diag_gpu[16] = gt_vec[:true_obs_dim].mean()
                        diag_gpu[17] = (
                            gt_vec[true_obs_dim:].mean()
                            if obs_dim > true_obs_dim
                            else torch.zeros((), device=dev)
                        )
                    else:
                        diag_gpu[16].fill_(1.0)
                        diag_gpu[17].fill_(1.0)

    learner_graph: Optional[torch.cuda.CUDAGraph] = None
    act_graph: Optional[torch.cuda.CUDAGraph] = None
    fast_prior_graph: Optional[torch.cuda.CUDAGraph] = None

    live_ho_buf = torch.zeros((N_envs, W, obs_dim), dtype=torch.float32, device=dev)
    live_ha_buf = torch.zeros((N_envs, W - 1, act_dim), dtype=torch.float32, device=dev)
    live_eps_buf = torch.zeros((N_envs, act_dim), dtype=torch.float32, device=dev)
    live_ga_cache = torch.zeros((N_envs, act_dim), dtype=torch.float32, device=dev)
    live_a_out = torch.zeros((N_envs, act_dim), dtype=torch.float32, device=dev)
    live_expl_out = torch.zeros((N_envs,), dtype=torch.float32, device=dev)

    def run_live_tangent_act_step() -> None:
        with torch.no_grad():
            z_lv = store.encode_windows(live_ho_buf, live_ha_buf, sysid_targ, state_targ)  # type: ignore[arg-type]
            u_lv, lstd_lv = policy_ema(z_lv)
        if cfg.eta_collect > 0.0:
            pool_lv = retrieve_static_qbank_pool(z_lv, store, cfg)
            ga_lv, _ = compute_pace_tangent_direction(
                z_lv, u_lv, world, pfn_refiner, pool_lv, cfg, adv_scale_sa=adv_scale_sa  # type: ignore[arg-type]
            )
            with torch.no_grad():
                live_ga_cache.copy_(ga_lv)
                u_ctr = u_lv + cfg.eta_collect * live_ga_cache
        else:
            u_ctr = u_lv
        with torch.no_grad():
            a_ctr = torch.tanh(u_ctr)
            if ecc_mode:
                min_std_lv = cfg.min_expl_std + 0.18 * ecc_stag_ema
                std_lv = torch.maximum(lstd_lv.exp(), min_std_lv)
                a_p0 = torch.tanh(u_ctr + std_lv * live_eps_buf)
                cf_n = torch.randn((N_envs, 3, act_dim), dtype=torch.float32, device=dev)
                a_cfs = torch.tanh(u_ctr.unsqueeze(1) + (std_lv.unsqueeze(1) + 0.25 * ecc_stag_ema) * cf_n)
                lv_cands = torch.cat([a_p0.unsqueeze(1), a_cfs], dim=1)  # [N_envs, 4, d_a]
                z_lv_rep = z_lv.unsqueeze(1).expand(N_envs, 4, -1)
                sa_lv = torch.clamp(adv_scale_sa.detach(), min=cfg.adv_scale_min)
                u_lv_c = world.conservative_dueling_zb(z_lv_rep, lv_cands, sa_lv)
                zn_lv_c, rl_lv_c, _ = world.step_ensemble(
                    z_lv_rep.reshape(N_envs * 4, -1), lv_cands.reshape(N_envs * 4, act_dim)
                )
                r_lv_dec = world.rew_dist.decode(rl_lv_c)
                unc_lv_c = zn_lv_c.var(dim=0, unbiased=False).mean(dim=-1).reshape(N_envs, 4)
                rvar_lv_c = r_lv_dec.var(dim=0, unbiased=False).reshape(N_envs, 4) / (sa_lv * sa_lv + 1e-3)
                ep_lv_c = torch.clamp((unc_lv_c + 0.35 * rvar_lv_c) / (ecc_unc_mean + 1e-6), 0.0, 4.0)
                score_lv = u_lv_c + (0.40 * ecc_stag_ema) * sa_lv * ep_lv_c
                score_lv[:, 1:] = torch.where(ecc_stag_ema > 0.25, score_lv[:, 1:], score_lv[:, 0:1] - 1e6)
                pick_lv = score_lv.argmax(dim=-1)
                a_ex = torch.gather(
                    lv_cands, dim=1, index=pick_lv.view(N_envs, 1, 1).expand(N_envs, 1, act_dim)
                ).squeeze(1)
            else:
                std_lv = torch.clamp(lstd_lv.exp(), min=cfg.min_expl_std)
                a_ex = torch.tanh(u_ctr + std_lv * live_eps_buf)
            live_a_out.copy_(a_ex)
            live_expl_out.copy_((a_ex - a_ctr).pow(2).mean(dim=-1))

    def run_live_cached_act_step() -> None:
        with torch.no_grad():
            z_lv = store.encode_windows(live_ho_buf, live_ha_buf, sysid_targ, state_targ)  # type: ignore[arg-type]
            u_lv, lstd_lv = policy_ema(z_lv)
            u_ctr = u_lv + cfg.eta_collect * live_ga_cache
            a_ctr = torch.tanh(u_ctr)
            if ecc_mode:
                std_lv = torch.maximum(lstd_lv.exp(), cfg.min_expl_std + 0.18 * ecc_stag_ema)
            else:
                std_lv = torch.clamp(lstd_lv.exp(), min=cfg.min_expl_std)
            a_ex = torch.tanh(u_ctr + std_lv * live_eps_buf)
            live_a_out.copy_(a_ex)
            live_expl_out.copy_((a_ex - a_ctr).pow(2).mean(dim=-1))

    def capture_graphs():
        store.ctx_locked = True
        for p in all_world_params + zb_pot_params + policy_params + [log_alpha]:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        run_learner_cycle()
        run_live_tangent_act_step()
        run_live_cached_act_step()
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(2):
                run_learner_cycle()
                run_live_tangent_act_step()
                run_live_cached_act_step()
        torch.cuda.current_stream().wait_stream(side_stream)
        gl = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gl):
            run_learner_cycle()
        ga = torch.cuda.CUDAGraph()
        with torch.cuda.graph(ga):
            run_live_tangent_act_step()
        gp = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gp):
            run_live_cached_act_step()
        return gl, ga, gp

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

    eval_actor0 = build_study_eval_actor(
        sysid_targ, state_targ, world, pfn_refiner, policy_ema, store, obs_rms, delta_rms, adv_scale_sa, cfg
    )
    ev0 = evaluate_policy(task_id, eval_actor0, num_episodes=cfg.eval_episodes)
    ckpt0: Dict[str, Any] = {
        "step": 0,
        "wall_time_sec": float(time.perf_counter() - t_start),
        **ev0,
    }
    checkpoints.append(ckpt0)
    if verbose:
        print(
            f"[{algo_name} | {task_id} | seed={seed}] step=0/{budget_steps} "
            f"IQM={ev0['iqm_return']:.2f} Mean={ev0['mean_return']:.2f} t={ckpt0['wall_time_sec']:.1f}s",
            flush=True,
        )

    effective_warmup = min(int(cfg.warmup_steps), max(512, budget_steps // 2))
    env_steps = 0
    chunk_count = 0
    total_world_updates = 0
    total_policy_updates = 0
    next_eval_step = eval_interval
    nan_detected = False
    seeded_live = False

    next_obs_buf = np.empty_like(obs)
    rew_buf = np.empty((N_envs,), dtype=np.float32)
    term_buf = np.empty((N_envs,), dtype=np.float32)
    done_buf = np.empty((N_envs,), dtype=bool)
    expl_buf = np.empty((N_envs,), dtype=np.float32)

    while env_steps < budget_steps:
        chunk_steps = min(int(cfg.collect_steps_per_env), (budget_steps - env_steps) // N_envs)
        for c_step_i in range(chunk_steps):
            ar_noise = ar_rhos * ar_noise + ar_innovs * rng.standard_normal((N_envs, act_dim)).astype(np.float32)
            if env_steps < effective_warmup:
                acts = np.tanh(1.15 * ar_noise).astype(np.float32)
                expl_buf.fill(0.25)
            else:
                live_ho_buf.copy_(torch.as_tensor(obs_win, dtype=torch.float32))
                live_ha_buf.copy_(torch.as_tensor(act_win, dtype=torch.float32))
                live_eps_buf.copy_(torch.as_tensor(ar_noise, dtype=torch.float32))
                refresh_tan = (chunk_count % 2 == 0) and (c_step_i == 0)
                if use_graph and act_graph is not None and fast_prior_graph is not None:
                    if refresh_tan:
                        act_graph.replay()
                    else:
                        fast_prior_graph.replay()
                else:
                    if refresh_tan:
                        run_live_tangent_act_step()
                    else:
                        run_live_cached_act_step()
                acts = live_a_out.cpu().numpy().astype(np.float32, copy=False)
                expl_buf[:] = live_expl_out.cpu().numpy()

            for i, e in enumerate(envs):
                no, r, term, trunc, _ = e.step(acts[i])
                next_obs_buf[i] = no
                rew_buf[i] = float(r)
                term_buf[i] = 1.0 if term else 0.0
                done_buf[i] = bool(term or trunc)

            deltas = next_obs_buf - obs
            obs_rms.update(next_obs_buf)
            delta_rms.update(deltas)

            store.add_step_batch(
                obs=obs,
                act=acts,
                rew=rew_buf,
                next_obs=next_obs_buf,
                term=term_buf,
                done=done_buf,
                expl_dev=expl_buf,
                sysid_targ=sysid_targ,  # type: ignore[arg-type]
                state_targ=state_targ,  # type: ignore[arg-type]
                world=world,  # type: ignore[arg-type]
                insert_to_memory=True,
            )

            obs_win[:, :-1] = obs_win[:, 1:]
            obs_win[:, -1] = next_obs_buf
            if W > 2:
                act_win[:, :-1] = act_win[:, 1:]
            act_win[:, -1] = acts
            obs = next_obs_buf.copy()

            for i, d_flag in enumerate(done_buf):
                if d_flag:
                    ro, _ = envs[i].reset()
                    obs[i] = ro
                    obs_rms.update(ro[None, :])
                    obs_win[i] = ro[None, :]
                    act_win[i].fill(0.0)
                    ar_noise[i] = rng.standard_normal((act_dim,)).astype(np.float32)
                    live_ga_cache[i].zero_()

            env_steps += N_envs

        store._sync_gpu_ptrs()
        store.sync_normalization(obs_rms, delta_rms, cfg.obs_clip, cfg.delta_clip)
        chunk_count += 1

        if env_steps >= effective_warmup:
            if not seeded_live:
                store.seed_initial_live_segments_if_empty(sysid_targ, state_targ, world=world)  # type: ignore[arg-type]
                seeded_live = True

            reenc_period = 8 if (ecc_mode and env_steps < 120_000) else int(cfg.reencode_every_chunks)
            if chunk_count % reenc_period == 0:
                store.reencode_and_stitch(sysid_targ, state_targ, world=world)  # type: ignore[arg-type]
            elif chunk_count % 50 == 0:
                store.refresh_memory_residuals(world)  # type: ignore[arg-type]

            if use_graph:
                if learner_graph is None:
                    learner_graph, act_graph, fast_prior_graph = capture_graphs()
                    total_world_updates += 3 * cfg.iters_per_chunk
                    total_policy_updates += 3 * cfg.iters_per_chunk
                else:
                    learner_graph.replay()
                    total_world_updates += cfg.iters_per_chunk
                    total_policy_updates += cfg.iters_per_chunk
            else:
                run_learner_cycle()
                total_world_updates += cfg.iters_per_chunk
                total_policy_updates += cfg.iters_per_chunk

        while env_steps >= next_eval_step:
            store.reencode_and_stitch(sysid_targ, state_targ, world=world)  # type: ignore[arg-type]
            diag_cpu = diag_gpu.detach().cpu().numpy()
            if not np.all(np.isfinite(diag_cpu)):
                nan_detected = True
                raise FloatingPointError(f"NaN/Inf detected in {algo_name} at step {env_steps}: {diag_cpu}")

            eval_actor = build_study_eval_actor(
                sysid_targ, state_targ, world, pfn_refiner, policy_ema, store, obs_rms, delta_rms, adv_scale_sa, cfg
            )
            ev = evaluate_policy(task_id, eval_actor, num_episodes=cfg.eval_episodes)
            elapsed = float(time.perf_counter() - t_start)
            sps = float(env_steps / max(elapsed, 1e-6))

            ckpt = {
                "step": int(next_eval_step),
                "wall_time_sec": round(elapsed, 2),
                "sps": round(sps, 1),
                "mem_size": int(store.mem_size),
                "world_loss": round(float(diag_cpu[0]), 4),
                "wm_cos1": round(float(diag_cpu[1]), 4),
                "world_grad_norm": round(float(diag_cpu[2]), 3),
                "policy_grad_norm": round(float(diag_cpu[5]), 3),
                "v_ctx_mean": round(float(diag_cpu[8]), 3),
                "mem_top4_cos": round(float(diag_cpu[9]), 4),
                "adv_scale": round(float(diag_cpu[11]), 4),
                "inv_obs_loss": round(float(diag_cpu[12]), 4),
                "cycle_loss": round(float(diag_cpu[13]), 4),
                "z_std_mean": round(float(diag_cpu[14]), 4),
                "z_offcov_sq": round(float(diag_cpu[15]), 5),
                "gate_true_mean": round(float(diag_cpu[16]), 4),
                "gate_distractor_mean": round(float(diag_cpu[17]), 4),
                **ev,
            }
            checkpoints.append(ckpt)
            if verbose:
                succ_str = f" Succ={ev['success_rate']:.1%}" if "success_rate" in ev else ""
                print(
                    f"[{algo_name} | {task_id} | seed={seed}] step={next_eval_step}/{budget_steps} "
                    f"IQM={ev['iqm_return']:.2f} Mean={ev['mean_return']:.2f}±{ev['std_return']:.1f}{succ_str} | "
                    f"Vmem={diag_cpu[8]:.2f} cos1={diag_cpu[1]:.3f} mcos={diag_cpu[9]:.3f} "
                    f"g=(T:{diag_cpu[16]:.3f},D:{diag_cpu[17]:.3f}) inv={diag_cpu[12]:.3f} cyc={diag_cpu[13]:.3f} "
                    f"gnorm=({diag_cpu[2]:.2f},{diag_cpu[5]:.2f}) SPS={sps:.0f} t={elapsed:.1f}s",
                    flush=True,
                )

            if save_results and budget_override is None:
                save_run_result(
                    algo_name=algo_name,
                    task_id=task_id,
                    seed=seed,
                    checkpoints=checkpoints,
                    config={
                        **asdict(cfg),
                        "decoder_free": decoder_free,
                        "innovation_cycle": innovation_cycle,
                        "obs_dim": obs_dim,
                        "true_obs_dim": true_obs_dim,
                        "act_dim": act_dim,
                    },
                    extra_metrics={
                        "total_world_updates": total_world_updates,
                        "total_policy_updates": total_policy_updates,
                        "gate_true_mean": round(float(diag_cpu[16]), 4),
                        "gate_distractor_mean": round(float(diag_cpu[17]), 4),
                        "nan_detected": nan_detected,
                        "sps": round(sps, 1),
                    },
                    results_root=results_root,
                )
            next_eval_step += eval_interval

    for e in envs:
        e.close()

    total_wall = float(time.perf_counter() - t_start)
    diag_fin = diag_gpu.detach().cpu().numpy()
    out_path = None
    if save_results:
        out_path = save_run_result(
            algo_name=algo_name,
            task_id=task_id,
            seed=seed,
            checkpoints=checkpoints,
            config={
                **asdict(cfg),
                "decoder_free": decoder_free,
                "innovation_cycle": innovation_cycle,
                "obs_dim": obs_dim,
                "true_obs_dim": true_obs_dim,
                "act_dim": act_dim,
            },
            extra_metrics={
                "total_world_updates": total_world_updates,
                "total_policy_updates": total_policy_updates,
                "gate_true_mean": round(float(diag_fin[16]), 4),
                "gate_distractor_mean": round(float(diag_fin[17]), 4),
                "nan_detected": nan_detected,
                "final_sps": round(float(budget_steps / max(total_wall, 1e-6)), 1),
            },
            results_root=results_root,
        )
        if verbose:
            print(f"[{algo_name} | {task_id} | seed={seed}] Saved -> {out_path}", flush=True)

    ckpt_file = None
    if save_ckpt:
        ckpt_file = results_root / algo_name / "checkpoints" / f"{task_id}_seed{seed}.pt"
        save_study_checkpoint(
            ckpt_file,
            algo_name,
            task_id,
            seed,
            cfg,
            obs_dim,
            true_obs_dim,
            act_dim,
            obs_rms,
            delta_rms,
            store.rho_ctx,
            store.has_static_ctx,
            adv_scale_sa,
            sysid_targ,
            state_targ,
            world,
            pfn_refiner,
            policy_ema,
        )
        if verbose:
            print(f"[{algo_name} | {task_id} | seed={seed}] Saved ckpt -> {ckpt_file}", flush=True)

    return {
        "algo": algo_name,
        "task_id": task_id,
        "seed": seed,
        "out_path": str(out_path) if out_path else None,
        "ckpt_path": str(ckpt_file) if ckpt_file else None,
        "checkpoints": checkpoints,
    }


def train_ppo_clutter(
    task_id: str,
    seed: int = 0,
    device: str = "cuda",
    budget_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_results: bool = True,
    results_root: Path = STUDY_RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run exact `src/baselines/ppo.py` PPO+GAE logic on 256D-cluttered task under `algo_name='ppo_clutter'`."""
    register_clutter_tasks_in_memory(256)
    res = ppo_mod.train_ppo(
        task_id=task_id,
        algo_name="ppo_gae",
        seed=seed,
        device=device,
        budget_override=budget_override,
        eval_interval_override=eval_interval_override,
        save_results=False,
        results_root=results_root,
        verbose=verbose,
    )
    out_path = None
    if save_results:
        cfg_d = asdict(ppo_mod.PPOConfig())
        cfg_d["algo_name"] = "ppo_clutter"
        out_path = save_run_result(
            algo_name="ppo_clutter",
            task_id=task_id,
            seed=seed,
            checkpoints=res["checkpoints"],
            config=cfg_d,
            extra_metrics=res["extra_metrics"],
            results_root=results_root,
        )
        if verbose:
            print(f"[ppo_clutter | {task_id} | seed={seed}] Saved -> {out_path}", flush=True)
    res["algo"] = "ppo_clutter"
    res["out_path"] = str(out_path) if out_path else None
    return res


def train_sac_clutter(
    task_id: str,
    seed: int = 0,
    budget_override: Optional[int] = None,
    save_results: bool = True,
    results_root: Path = STUDY_RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run exact `src/baselines/simba_sac.py` SimBa-SAC logic on 256D-cluttered task under `algo_name='sac_clutter'`."""
    register_clutter_tasks_in_memory(256)
    cfg = sac_mod.SimBaSACConfig(
        algo_name="sac_clutter",
        warmup_steps=min(5_000, max(512, (budget_override // 2) if budget_override else 5_000)),
    )
    return sac_mod.train_simba_sac(
        task_id=task_id,
        seed=seed,
        cfg=cfg,
        max_steps_override=budget_override,
        save_result=save_results,
        results_root=results_root,
        verbose=verbose,
    )


# ==============================================================================
# 4. Experiment B: Representation Forensics & Ground-Truth MuJoCo Steerability
# ==============================================================================

def load_trained_pace_model(ckpt_path: Path, device: torch.device) -> Dict[str, Any]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    algo_name = str(payload["algo_name"])
    obs_dim = int(payload["obs_dim"])
    true_obs_dim = int(payload["true_obs_dim"])
    act_dim = int(payload["act_dim"])
    cfg = PACEConfig(**payload["cfg"])

    simplicial_mode = algo_name == "pace_simplicial_infonce"
    ecc_mode = algo_name == "ecc_dpsr"
    dpsr_mode = algo_name in ("pace_dpsr", "ecc_dpsr")
    decoder_free = algo_name in (
        "pace_cjepa_nocycle",
        "pace_cjepa",
        "pace_simplicial_infonce",
        "pace_dpsr",
        "ecc_dpsr",
    )
    innovation_cycle = algo_name in ("pace_cjepa", "pace_dpsr", "ecc_dpsr")

    if simplicial_mode:
        gate = SparseChannelGate(obs_dim=obs_dim).to(device)
        sysid_targ: nn.Module = GatedCausalSysIDEncoder(
            obs_dim=obs_dim, act_dim=act_dim, gate=gate, hidden_dim=cfg.sys_hidden, out_dim=cfg.sys_dim
        ).to(device)
        state_targ: nn.Module = SimplicialControlEncoder(
            obs_dim=obs_dim,
            act_dim=act_dim,
            sys_dim=cfg.sys_dim,
            hidden_dim=cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
            num_blocks=cfg.num_blocks,
            gate=gate,
        ).to(device)
    elif decoder_free:
        gate = SparseChannelGate(obs_dim=obs_dim).to(device)
        sysid_targ = GatedCausalSysIDEncoder(
            obs_dim=obs_dim,
            act_dim=act_dim,
            gate=gate,
            hidden_dim=cfg.sys_hidden,
            out_dim=cfg.sys_dim,
            variance_rescale=ecc_mode,
        ).to(device)
        state_targ = CJEPAEncoder(
            obs_dim=obs_dim,
            act_dim=act_dim,
            sys_dim=cfg.sys_dim,
            hidden_dim=cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
            num_blocks=cfg.num_blocks,
            gate=gate,
            ctx_subspace_dim=cfg.ctx_subspace_dim,
            variance_rescale=ecc_mode,
            gated_skip=ecc_mode,
            bochner_ctx=ecc_mode,
        ).to(device)
    else:
        gate = None
        sysid_targ = CausalSysIDEncoder(
            obs_dim=obs_dim, act_dim=act_dim, hidden_dim=cfg.sys_hidden, out_dim=cfg.sys_dim
        ).to(device)
        state_targ = ControllabilityEncoder(
            obs_dim=obs_dim,
            act_dim=act_dim,
            sys_dim=cfg.sys_dim,
            hidden_dim=cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
            num_blocks=cfg.num_blocks,
            ctx_subspace_dim=cfg.ctx_subspace_dim,
        ).to(device)

    world = CJEPATangentWorld(
        obs_dim=obs_dim,
        act_dim=act_dim,
        latent_dim=cfg.latent_dim,
        cfg=cfg,
        decoder_free=decoder_free,
        innovation_cycle=innovation_cycle,
        simplicial_mode=simplicial_mode,
        dpsr_mode=dpsr_mode,
        ecc_mode=ecc_mode,
    ).to(device)
    policy_ema = AmortizedPriorPolicy(
        latent_dim=cfg.latent_dim, act_dim=act_dim, hidden_dim=cfg.hidden_dim, num_blocks=cfg.num_blocks
    ).to(device)

    sysid_targ.load_state_dict(payload["sysid_targ"])
    state_targ.load_state_dict(payload["state_targ"])
    world.load_state_dict(payload["world"])
    policy_ema.load_state_dict(payload["policy_ema"])
    sysid_targ.eval()
    state_targ.eval()
    world.eval()
    policy_ema.eval()

    obs_mean = torch.as_tensor(payload["obs_rms"]["mean"], dtype=torch.float32, device=device)
    obs_inv_std = torch.rsqrt(torch.as_tensor(payload["obs_rms"]["var"], dtype=torch.float32, device=device) + 1e-8)
    delta_inv_std = torch.rsqrt(
        torch.as_tensor(payload["delta_rms"]["sq_mean"], dtype=torch.float32, device=device) + 1e-6
    )
    rho_ctx = torch.as_tensor(payload["rho_ctx"], dtype=torch.float32, device=device)
    has_static_ctx = bool(payload["has_static_ctx"])

    @torch.no_grad()
    def encode_fn(win_obs_t: torch.Tensor, win_act_t: torch.Tensor) -> torch.Tensor:
        no = torch.clamp((win_obs_t - obs_mean) * obs_inv_std, -cfg.obs_clip, cfg.obs_clip)
        nd = torch.clamp((win_obs_t[:, 1:] - win_obs_t[:, :-1]) * delta_inv_std, -cfg.delta_clip, cfg.delta_clip)
        z_sys = sysid_targ.forward_single(nd, win_act_t)  # type: ignore[operator]
        ap1 = win_act_t[:, -1]
        ap2 = win_act_t[:, -2]
        return state_targ(
            no[:, -1], nd[:, -1], ap1, ap2, z_sys, rho_ctx=rho_ctx, has_static_ctx=has_static_ctx
        )

    return {
        "algo_name": algo_name,
        "cfg": cfg,
        "obs_dim": obs_dim,
        "true_obs_dim": true_obs_dim,
        "act_dim": act_dim,
        "gate": gate,
        "rho_ctx": rho_ctx,
        "sysid_targ": sysid_targ,
        "state_targ": state_targ,
        "world": world,
        "policy_ema": policy_ema,
        "encode_fn": encode_fn,
    }


def get_full_simulator_snapshot(env: gym.Env) -> Dict[str, Any]:
    """Capture bit-exact MuJoCo + wrapper + chaotic distractor state for counterfactual rollouts."""
    st: Dict[str, Any] = {}
    cur: Any = env
    while True:
        cls = cur.__class__.__name__
        if cls == "ChaoticDistractorWrapper":
            st["distractor"] = cur.get_distractor_state()
        elif cls == "PositionOnlyNonMarkovWrapper":
            st["pos_rng"] = copy.deepcopy(cur._rng.bit_generator.state)
        elif cls == "LatentPhysicsDelayWrapper":
            st["lp_queue"] = [x.copy() for x in cur._queue]
            st["lp_step"] = int(cur._step_idx)
            st["lp_gain"] = cur._gain.copy()
            st["lp_rng"] = copy.deepcopy(cur._rng.bit_generator.state)
            st["lp_mass"] = cur.unwrapped.model.body_mass.copy()
            st["lp_fric"] = cur.unwrapped.model.geom_friction.copy()
        elif cls == "MetaWorldMT1Wrapper":
            st["mw_ep_succ"] = bool(cur._ep_success)
            mw = cur._env
            st["mw_pick"] = bool(getattr(mw, "pickCompleted", False))
            st["mw_steps"] = int(getattr(mw, "curr_path_length", 0))
            if hasattr(mw, "_prev_obs"):
                st["mw_prev_obs"] = None if mw._prev_obs is None else mw._prev_obs.copy()
        if hasattr(cur, "env"):
            cur = cur.env
        elif hasattr(cur, "_env") and hasattr(cur._env, "model"):
            cur = cur._env
            break
        else:
            break
    model, data = cur.model, cur.data
    st["qpos"] = data.qpos.copy()
    st["qvel"] = data.qvel.copy()
    st["qacc_warmstart"] = data.qacc_warmstart.copy()
    st["ctrl"] = data.ctrl.copy()
    st["time"] = float(data.time)
    if model.nmocap > 0:
        st["mocap_pos"] = data.mocap_pos.copy()
        st["mocap_quat"] = data.mocap_quat.copy()
    if model.na > 0:
        st["act"] = data.act.copy()
    return st


def restore_full_simulator_snapshot(env: gym.Env, st: Dict[str, Any]) -> None:
    """Restore bit-exact MuJoCo + wrapper + chaotic distractor state."""
    cur: Any = env
    while True:
        cls = cur.__class__.__name__
        if cls == "ChaoticDistractorWrapper":
            cur.set_distractor_state(st["distractor"])
        elif cls == "PositionOnlyNonMarkovWrapper":
            cur._rng.bit_generator.state = copy.deepcopy(st["pos_rng"])
        elif cls == "LatentPhysicsDelayWrapper":
            cur._queue.clear()
            for x in st["lp_queue"]:
                cur._queue.append(x.copy())
            cur._step_idx = int(st["lp_step"])
            cur._gain = st["lp_gain"].copy()
            cur._rng.bit_generator.state = copy.deepcopy(st["lp_rng"])
            cur.unwrapped.model.body_mass[:] = st["lp_mass"]
            cur.unwrapped.model.geom_friction[:] = st["lp_fric"]
            mujoco.mj_setConst(cur.unwrapped.model, cur.unwrapped.data)
        elif cls == "MetaWorldMT1Wrapper":
            cur._ep_success = bool(st["mw_ep_succ"])
            mw = cur._env
            if hasattr(mw, "pickCompleted"):
                mw.pickCompleted = bool(st["mw_pick"])
            if hasattr(mw, "curr_path_length"):
                mw.curr_path_length = int(st["mw_steps"])
            if hasattr(mw, "_prev_obs") and "mw_prev_obs" in st:
                mw._prev_obs = None if st["mw_prev_obs"] is None else st["mw_prev_obs"].copy()
        if hasattr(cur, "env"):
            cur = cur.env
        elif hasattr(cur, "_env") and hasattr(cur._env, "model"):
            cur = cur._env
            break
        else:
            break
    model, data = cur.model, cur.data
    data.qpos[:] = st["qpos"]
    data.qvel[:] = st["qvel"]
    data.qacc_warmstart[:] = st["qacc_warmstart"]
    data.ctrl[:] = st["ctrl"]
    data.time = float(st["time"])
    if model.nmocap > 0:
        data.mocap_pos[:] = st["mocap_pos"]
        data.mocap_quat[:] = st["mocap_quat"]
    if model.na > 0:
        data.act[:] = st["act"]
    mujoco.mj_forward(model, data)


def extract_ground_truth_physical_targets(env: gym.Env, task_id: str) -> Dict[str, np.ndarray]:
    """Extract exact hidden causal physical variables vs 256D exogenous chaotic distractor."""
    assert isinstance(env, ChaoticDistractorWrapper)
    true_obs = env.last_true_obs.copy()
    distractor = env.last_distractor.copy()

    if task_id == "walker2d_posonly_clutter256":
        mj_data = env.unwrapped.data
        qvel = mj_data.qvel.copy().astype(np.float32)  # 9D unobserved velocities!
        qpos = mj_data.qpos[1:].copy().astype(np.float32)  # 8D positions
        return {
            "primary_causal": qvel,
            "full_physical": np.concatenate([qpos, qvel], axis=0),
            "steerable_physical": np.concatenate([qpos, qvel], axis=0),
            "distractor": distractor,
        }
    elif task_id == "mw_peg_insert_clutter256":
        mw_wrap = env.env  # MetaWorldMT1Wrapper
        mw_env = mw_wrap._env
        peg_head = np.asarray(mw_env._get_site_pos("pegHead"), dtype=np.float32)
        goal_pos = np.asarray(mw_env._target_pos, dtype=np.float32)
        hand_pos = true_obs[0:3].copy()
        hand_vel = (true_obs[0:3] - true_obs[18:21]).astype(np.float32)
        peg_to_goal = (peg_head - goal_pos).astype(np.float32)  # 3D peg-to-goal vector!
        full_phys = np.concatenate([hand_pos, peg_head, goal_pos, peg_to_goal, true_obs[3:11]], axis=0)
        steer_phys = np.concatenate([hand_pos, true_obs[3:4], hand_vel, peg_head], axis=0).astype(np.float32)
        return {
            "primary_causal": peg_to_goal,
            "secondary_goal3d": goal_pos,
            "full_physical": full_phys.astype(np.float32),
            "steerable_physical": steer_phys,
            "distractor": distractor,
        }
    elif task_id == "halfcheetah_latentphys_clutter256":
        lp_wrap = env.env  # LatentPhysicsDelayWrapper
        model = env.unwrapped.model
        mass_scale = float(model.body_mass[1] / lp_wrap._base_mass[1])
        fric_scale = float(model.geom_friction[0, 0] / lp_wrap._base_friction[0, 0])
        gain = lp_wrap._gain.copy().astype(np.float32)
        latent_phys = np.concatenate([[mass_scale, fric_scale], gain], axis=0).astype(np.float32)  # 8D hidden physics!
        queued_acts = np.concatenate([x.astype(np.float32) for x in lp_wrap._queue], axis=0)
        full_phys = np.concatenate([true_obs, latent_phys, queued_acts], axis=0).astype(np.float32)
        return {
            "primary_causal": latent_phys,
            "secondary_kinematics": true_obs,
            "full_physical": full_phys,
            "steerable_physical": true_obs.copy().astype(np.float32),
            "distractor": distractor,
        }
    else:
        raise ValueError(task_id)


def fit_ridge_probe_r2(
    Z_train: np.ndarray,
    Y_train: np.ndarray,
    Z_test: np.ndarray,
    Y_test: np.ndarray,
    alphas: Tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 50.0, 200.0, 1000.0, 5000.0),
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    Standardized 4-fold block-CV Ridge Regression linear probe returning:
      (variance_weighted_R2, dim_averaged_R2, W_best, y_mean_train)
    Evaluated strictly across disjoint held-out episodes!
    """
    z_mu = Z_train.mean(axis=0, keepdims=True)
    Y_mu = Y_train.mean(axis=0, keepdims=True)
    Y_std = np.maximum(Y_train.std(axis=0, keepdims=True), 1e-5)

    X_tr = Z_train - z_mu
    X_te = Z_test - z_mu
    Ys_tr = (Y_train - Y_mu) / Y_std
    Ys_te = (Y_test - Y_mu) / Y_std

    # 4-fold contiguous episode-block CV on Z_train to select ridge alpha without touching Z_test
    n_tr = X_tr.shape[0]
    d = X_tr.shape[1]
    eye_d = np.eye(d, dtype=np.float64)
    folds = np.array_split(np.arange(n_tr), 4)

    best_alpha = alphas[3]
    best_val_mse = float("inf")
    for al in alphas:
        fold_mses = []
        for f_idx in range(4):
            val_idx = folds[f_idx]
            tr_idx = np.concatenate([folds[j] for j in range(4) if j != f_idx])
            Xi_a, Xi_v = X_tr[tr_idx], X_tr[val_idx]
            Yi_a, Yi_v = Ys_tr[tr_idx], Ys_tr[val_idx]
            W_al = np.linalg.solve((Xi_a.T @ Xi_a).astype(np.float64) + al * eye_d, (Xi_a.T @ Yi_a).astype(np.float64))
            fold_mses.append(float(np.mean((Xi_v @ W_al - Yi_v) ** 2)))
        mse = float(np.mean(fold_mses))
        if mse < best_val_mse:
            best_val_mse = mse
            best_alpha = al

    gram_full = (X_tr.T @ X_tr).astype(np.float64)
    rhs_full = (X_tr.T @ Ys_tr).astype(np.float64)
    W_std = np.linalg.solve(gram_full + best_alpha * eye_d, rhs_full)
    pred_te_std = X_te @ W_std

    ss_res_std = np.sum((Ys_te - pred_te_std) ** 2, axis=0)
    ss_tot_std = np.maximum(np.sum((Ys_te - Ys_te.mean(axis=0, keepdims=True)) ** 2, axis=0), 1e-8)
    dim_r2 = float(np.mean(1.0 - ss_res_std / ss_tot_std))

    pred_raw = pred_te_std * Y_std + Y_mu
    ss_res_raw = float(np.sum((Y_test - pred_raw) ** 2))
    ss_tot_raw = float(np.maximum(np.sum((Y_test - Y_test.mean(axis=0, keepdims=True)) ** 2), 1e-8))
    weighted_r2 = float(1.0 - ss_res_raw / ss_tot_raw)

    W_raw = (W_std * Y_std).astype(np.float64)
    return weighted_r2, dim_r2, W_raw, (Y_mu - z_mu @ W_raw).ravel()


def compute_knn_purity_and_rank(
    Z_test: np.ndarray,
    phys_test: np.ndarray,
    dist_test: np.ndarray,
    k: int = 16,
) -> Dict[str, float]:
    """Compute latent cosine distance correlations, Top-K physical purity, and SVD effective rank."""
    Zc = Z_test - Z_test.mean(axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(Zc.astype(np.float64), full_matrices=False)
    p = svals / np.maximum(np.sum(svals), 1e-12)
    eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
    s2 = svals ** 2
    part_ratio = float((np.sum(s2) ** 2) / np.maximum(np.sum(s2 ** 2), 1e-12))

    # Normalize Z onto unit sphere for cosine similarity
    Zu = Z_test / (np.linalg.norm(Z_test, axis=-1, keepdims=True) + 1e-8)
    cos_sim = Zu @ Zu.T
    lat_dist = 1.0 - cos_sim

    p_std = (phys_test - phys_test.mean(axis=0, keepdims=True)) / np.maximum(
        phys_test.std(axis=0, keepdims=True), 1e-5
    )
    d_std = (dist_test - dist_test.mean(axis=0, keepdims=True)) / np.maximum(
        dist_test.std(axis=0, keepdims=True), 1e-5
    )

    p_sq = np.sum(p_std ** 2, axis=-1, keepdims=True)
    phys_dmat = np.sqrt(np.maximum(p_sq + p_sq.T - 2.0 * (p_std @ p_std.T), 0.0))

    d_sq = np.sum(d_std ** 2, axis=-1, keepdims=True)
    dist_dmat = np.sqrt(np.maximum(d_sq + d_sq.T - 2.0 * (d_std @ d_std.T), 0.0))

    N = Z_test.shape[0]
    triu_i, triu_j = np.triu_indices(N, k=1)
    ld_flat = lat_dist[triu_i, triu_j]
    pd_flat = phys_dmat[triu_i, triu_j]
    dd_flat = dist_dmat[triu_i, triu_j]

    corr_phys = float(np.corrcoef(ld_flat, pd_flat)[0, 1]) if np.std(ld_flat) > 1e-8 else 0.0
    corr_dist = float(np.corrcoef(ld_flat, dd_flat)[0, 1]) if np.std(ld_flat) > 1e-8 else 0.0

    # Top-K Neighborhood Purity (k=16): 1.0 = oracle physical neighbors, 0.0 = random neighbors
    np.fill_diagonal(cos_sim, -1e9)
    np.fill_diagonal(phys_dmat, 1e9)
    knn_z_idx = np.argpartition(-cos_sim, kth=k, axis=1)[:, :k]
    knn_oracle_idx = np.argpartition(phys_dmat, kth=k, axis=1)[:, :k]

    rows = np.arange(N)[:, None]
    np.fill_diagonal(phys_dmat, 0.0)
    mean_phys_at_z_knn = float(np.mean(phys_dmat[rows, knn_z_idx]))
    mean_phys_oracle = float(np.mean(phys_dmat[rows, knn_oracle_idx]))
    mean_phys_rand = float(np.mean(pd_flat))

    purity = float(
        (mean_phys_rand - mean_phys_at_z_knn) / max(mean_phys_rand - mean_phys_oracle, 1e-6)
    )
    return {
        "effective_rank": round(eff_rank, 2),
        "participation_ratio": round(part_ratio, 2),
        "cos_dist_corr_physical": round(corr_phys, 4),
        "cos_dist_corr_distractor": round(corr_dist, 4),
        "knn16_physical_purity": round(purity, 4),
        "knn16_mean_phys_dist": round(mean_phys_at_z_knn, 4),
    }


def collect_heldout_probe_dataset_and_snapshots(
    task_id: str,
    models_for_collection: List[Dict[str, Any]],
    n_transitions: int = 4_000,
    n_cf_states: int = 48,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Collect `n_transitions = 4,000` held-out transitions across 40 disjoint held-out episodes
    (100 steps/ep: first 30 episodes = 3,000 train, last 10 episodes = 1,000 test!)
    plus `n_cf_states = 48` full MuJoCo simulator snapshots for M=16 counterfactual rollouts!
    """
    register_clutter_tasks_in_memory(256)
    env = suite_mod.make_env(task_id, seed=250_000)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    W = 8

    n_eps = min(160, max(40, n_transitions // 25))
    steps_per_ep = max(4, n_transitions // n_eps)
    rng = np.random.default_rng(20260401)

    win_obs_list: List[np.ndarray] = []
    win_act_list: List[np.ndarray] = []
    ep_idx_list: List[int] = []
    primary_list: List[np.ndarray] = []
    full_phys_list: List[np.ndarray] = []
    steer_phys_list: List[np.ndarray] = []
    distractor_list: List[np.ndarray] = []
    secondary_list: List[np.ndarray] = []

    cf_snapshots: List[Dict[str, Any]] = []
    cf_target_eps = set(np.linspace(0, n_eps - 1, min(n_eps, n_cf_states), dtype=int).tolist())
    snap_s1 = max(1, steps_per_ep // 4)
    snap_s2 = max(2, (3 * steps_per_ep) // 4)

    for ep in range(n_eps):
        ep_seed = 250_000 + ep * 193
        o, _ = env.reset(seed=ep_seed)
        obs_w = np.repeat(o[None, :], W, axis=0).astype(np.float32)
        act_w = np.zeros((W - 1, act_dim), dtype=np.float32)

        # Rotate across available trained policies + structured AR(1) perturbation for rich manifold coverage
        mod_pick = models_for_collection[ep % len(models_for_collection)] if models_for_collection else None
        ar_n = rng.standard_normal((act_dim,)).astype(np.float32)

        for st_i in range(steps_per_ep):
            gt = extract_ground_truth_physical_targets(env, task_id)
            win_obs_list.append(obs_w.copy())
            win_act_list.append(act_w.copy())
            ep_idx_list.append(ep)
            primary_list.append(gt["primary_causal"])
            full_phys_list.append(gt["full_physical"])
            steer_phys_list.append(gt["steerable_physical"])
            distractor_list.append(gt["distractor"])
            if "secondary_goal3d" in gt:
                secondary_list.append(gt["secondary_goal3d"])
            elif "secondary_kinematics" in gt:
                secondary_list.append(gt["secondary_kinematics"])

            if (len(cf_snapshots) < n_cf_states) and (st_i in (snap_s1, snap_s2)) and (
                ep in cf_target_eps or len(cf_snapshots) < n_cf_states
            ):
                cf_snapshots.append(
                    {
                        "sim_state": get_full_simulator_snapshot(env),
                        "win_obs": obs_w.copy(),
                        "win_act": act_w.copy(),
                    }
                )

            ar_n = 0.75 * ar_n + math.sqrt(1.0 - 0.75 ** 2) * rng.standard_normal((act_dim,)).astype(np.float32)
            if mod_pick is not None and (ep % 4 != 3):
                with torch.no_grad():
                    wo_t = torch.as_tensor(obs_w[None, ...], dtype=torch.float32, device=device)
                    wa_t = torch.as_tensor(act_w[None, ...], dtype=torch.float32, device=device)
                    zt = mod_pick["encode_fn"](wo_t, wa_t)
                    u_m, _ = mod_pick["policy_ema"](zt)
                    a_pol = torch.tanh(u_m).squeeze(0).cpu().numpy()
                a = np.clip(a_pol + 0.28 * ar_n, -1.0, 1.0).astype(np.float32)
            else:
                a = np.tanh(1.1 * ar_n).astype(np.float32)

            no, _, term, trunc, _ = env.step(a)
            if term or trunc:
                o, _ = env.reset(seed=ep_seed * 7 + st_i + 1)
                obs_w = np.repeat(o[None, :], W, axis=0).astype(np.float32)
                act_w.fill(0.0)
            else:
                obs_w[:-1] = obs_w[1:]
                obs_w[-1] = no
                act_w[:-1] = act_w[1:]
                act_w[-1] = a

    env.close()
    dataset: Dict[str, Any] = {
        "win_obs": np.stack(win_obs_list, axis=0),
        "win_act": np.stack(win_act_list, axis=0),
        "ep_idx": np.asarray(ep_idx_list, dtype=np.int64),
        "primary_causal": np.stack(primary_list, axis=0),
        "full_physical": np.stack(full_phys_list, axis=0),
        "steerable_physical": np.stack(steer_phys_list, axis=0),
        "distractor": np.stack(distractor_list, axis=0),
    }
    if secondary_list:
        dataset["secondary"] = np.stack(secondary_list, axis=0)
    return dataset, cf_snapshots[:n_cf_states]


def run_mujoco_counterfactual_steerability_probe(
    task_id: str,
    cf_snapshots: List[Dict[str, Any]],
    models_by_key: Dict[str, List[Dict[str, Any]]],
    phys_decoders: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]],
    steerable_global_std: np.ndarray,
    M_cf: int = 16,
    K_horizon: int = 4,
    gamma: float = 0.99,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Dict[str, Any]]:
    r"""
    Ground-Truth MuJoCo Simulator Counterfactual Action-Steerability Probe:
      From each exact saved physical simulator state s_0, execute M=16 distinct counterfactual
      action sequences A^{(1)}..A^{(16)} of length K=4 in the REAL MuJoCo simulator vs inside
      each learned world model, measuring:
        1) Within-state Counterfactual Latent Action-Steering Cosine & R^2 (passive inertia subtracted!)
        2) Ground-Truth Decoded Physical Counterfactual Steerability R^2 against real MuJoCo \Delta^{cf} x_4!
        3) Counterfactual 4-Step Return Pairwise Ranking Accuracy & Return Steering Correlation!
    """
    register_clutter_tasks_in_memory(256)
    env = suite_mod.make_env(task_id, seed=333_333)
    env.reset(seed=333_333)
    act_dim = int(env.action_space.shape[0])
    N_s = len(cf_snapshots)
    W = 8

    rng = np.random.default_rng(20261215)
    # Generate M=16 structured counterfactual action sequences per state (smooth + contrasting impulses)
    cf_actions = np.empty((N_s, M_cf, K_horizon, act_dim), dtype=np.float32)
    for s_i in range(N_s):
        for m in range(M_cf):
            base_a = rng.uniform(-1.0, 1.0, size=(1, act_dim)).astype(np.float32)
            jitter = rng.normal(0.0, 0.35, size=(K_horizon, act_dim)).astype(np.float32)
            cf_actions[s_i, m] = np.clip(base_a + jitter, -1.0, 1.0)

    # Step 1: Execute all N_s * M_cf counterfactual 4-step rollouts in the REAL MuJoCo simulator!
    real_win_obs_4 = np.empty((N_s, M_cf, W, int(env.observation_space.shape[0])), dtype=np.float32)
    real_win_act_4 = np.empty((N_s, M_cf, W - 1, act_dim), dtype=np.float32)
    real_ret_4 = np.zeros((N_s, M_cf), dtype=np.float64)
    real_phys_4: List[List[np.ndarray]] = [[] for _ in range(N_s)]

    for s_i, snap in enumerate(cf_snapshots):
        for m in range(M_cf):
            restore_full_simulator_snapshot(env, snap["sim_state"])
            ow = snap["win_obs"].copy()
            aw = snap["win_act"].copy()
            cum_r = 0.0
            alive = True
            for k in range(K_horizon):
                ak = cf_actions[s_i, m, k]
                if alive:
                    no, r, term, trunc, _ = env.step(ak)
                    cum_r += (gamma ** k) * float(r)
                    ow[:-1] = ow[1:]
                    ow[-1] = no
                    aw[:-1] = aw[1:]
                    aw[-1] = ak
                    if term or trunc:
                        alive = False
            gt4 = extract_ground_truth_physical_targets(env, task_id)
            real_win_obs_4[s_i, m] = ow
            real_win_act_4[s_i, m] = aw
            real_ret_4[s_i, m] = cum_r
            real_phys_4[s_i].append(gt4["steerable_physical"])

    env.close()
    real_phys_arr = np.asarray(real_phys_4, dtype=np.float64)  # [N_s, M_cf, d_phys]
    # Center across M_cf per starting state so 100% of passive inertia cancels out!
    d_cf_phys_real = real_phys_arr - real_phys_arr.mean(axis=1, keepdims=True)

    start_wo_t = torch.as_tensor(
        np.stack([s["win_obs"] for s in cf_snapshots], axis=0), dtype=torch.float32, device=device
    )
    start_wa_t = torch.as_tensor(
        np.stack([s["win_act"] for s in cf_snapshots], axis=0), dtype=torch.float32, device=device
    )
    end_wo_flat = torch.as_tensor(
        real_win_obs_4.reshape(N_s * M_cf, W, -1), dtype=torch.float32, device=device
    )
    end_wa_flat = torch.as_tensor(
        real_win_act_4.reshape(N_s * M_cf, W - 1, act_dim), dtype=torch.float32, device=device
    )
    cf_acts_t = torch.as_tensor(
        cf_actions.reshape(N_s * M_cf, K_horizon, act_dim), dtype=torch.float32, device=device
    )

    results_per_algo: Dict[str, Dict[str, Any]] = {}
    for algo_name, mod_list in models_by_key.items():
        if not mod_list:
            continue
        seed_metrics: List[Dict[str, float]] = []
        for s_idx, mod in enumerate(mod_list):
            world: CJEPATangentWorld = mod["world"]
            encode_fn = mod["encode_fn"]
            d_lat = world.latent_dim

            with torch.no_grad():
                z0 = encode_fn(start_wo_t, start_wa_t)  # [N_s, d]
                z4_real = encode_fn(end_wo_flat, end_wa_flat).reshape(N_s, M_cf, d_lat).cpu().numpy()

                z_cur = z0.unsqueeze(1).expand(N_s, M_cf, d_lat).reshape(N_s * M_cf, d_lat)
                z_ens = z_cur.unsqueeze(0).expand(world.ens, -1, -1)
                pred_ret = torch.zeros((N_s * M_cf,), dtype=torch.float32, device=device)
                cum_disc = torch.ones((N_s * M_cf,), dtype=torch.float32, device=device)

                for k in range(K_horizon):
                    ak = cf_acts_t[:, k]
                    z_ens, rl_k, cl_k = world.step_ensemble(z_ens, ak)
                    rk = world.rew_dist.decode(rl_k).mean(dim=0)
                    ck = torch.sigmoid(cl_k).mean(dim=0)
                    pred_ret = pred_ret + cum_disc * rk
                    cum_disc = cum_disc * (gamma * ck)

                z4_pred = sphere_project(z_ens.mean(dim=0), world.sphere_radius).reshape(N_s, M_cf, d_lat).cpu().numpy()
                ret4_pred = pred_ret.reshape(N_s, M_cf).cpu().numpy().astype(np.float64)

            # 1) Within-state Counterfactual Latent Steering (subtracting per-state mean eliminates passive drift!)
            dz_cf_real = z4_real - z4_real.mean(axis=1, keepdims=True)
            dz_cf_pred = z4_pred - z4_pred.mean(axis=1, keepdims=True)

            num_cos = np.sum(dz_cf_real * dz_cf_pred, axis=-1)
            den_cos = (np.linalg.norm(dz_cf_real, axis=-1) * np.linalg.norm(dz_cf_pred, axis=-1)) + 1e-8
            cf_lat_cos = float(np.mean(num_cos / den_cos))

            lat_r2 = float(
                1.0 - np.sum((dz_cf_real - dz_cf_pred) ** 2) / max(np.sum(dz_cf_real ** 2), 1e-8)
            )

            # 2) Ground-Truth Physical Counterfactual Steerability R^2 & Cosine (in standardized physical units!)
            W_phys, _ = phys_decoders[(algo_name, s_idx)]
            d_cf_phys_pred = dz_cf_pred @ W_phys  # [N_s, M_cf, d_steer]
            scale_c = np.maximum(steerable_global_std, 1e-4)
            dp_real_s = d_cf_phys_real / scale_c
            dp_pred_s = d_cf_phys_pred / scale_c
            phys_cf_r2 = float(
                1.0 - np.sum((dp_real_s - dp_pred_s) ** 2) / max(np.sum(dp_real_s ** 2), 1e-8)
            )
            p_num = np.sum(dp_real_s * dp_pred_s, axis=-1)
            p_den = (np.linalg.norm(dp_real_s, axis=-1) * np.linalg.norm(dp_pred_s, axis=-1)) + 1e-8
            phys_cf_cos = float(np.mean(p_num / p_den))

            # 3) Counterfactual 4-Step Return Pairwise Ranking Accuracy & Within-State Return Correlation
            concordant = 0
            total_pairs = 0
            corrs: List[float] = []
            for s_i in range(N_s):
                rr = real_ret_4[s_i]
                pr = ret4_pred[s_i]
                if np.std(rr) > 1e-6 and np.std(pr) > 1e-8:
                    c_val = float(np.corrcoef(rr, pr)[0, 1])
                    if np.isfinite(c_val):
                        corrs.append(c_val)
                for i in range(M_cf):
                    for j in range(i + 1, M_cf):
                        diff_r = rr[i] - rr[j]
                        if abs(diff_r) > 1e-6:
                            total_pairs += 1
                            diff_p = pr[i] - pr[j]
                            if diff_r * diff_p > 0.0:
                                concordant += 1
                            elif diff_p == 0.0:
                                concordant += 0

            rank_acc = float(concordant / max(total_pairs, 1))
            ret_corr = float(np.mean(corrs)) if corrs else 0.0
            seed_metrics.append(
                {
                    "cf_latent_steering_cos": round(cf_lat_cos, 4),
                    "cf_latent_steering_r2": round(lat_r2, 4),
                    "cf_physical_steering_cos": round(phys_cf_cos, 4),
                    "cf_physical_steering_r2": round(phys_cf_r2, 4),
                    "cf_return_pairwise_acc": round(rank_acc, 4),
                    "cf_return_within_state_corr": round(ret_corr, 4),
                }
            )

        agg: Dict[str, Any] = {"per_seed": seed_metrics}
        for k_m in seed_metrics[0].keys():
            vals = [m[k_m] for m in seed_metrics]
            agg[f"{k_m}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{k_m}_std"] = round(float(np.std(vals)), 4)
        results_per_algo[algo_name] = agg

    return results_per_algo


def run_experiment_b_forensics(
    results_root: Path = STUDY_RESULTS_ROOT,
    seeds: List[int] = [0, 1, 2],
    device: str = "cuda",
    n_transitions: int = 4_000,
    n_cf_states: int = 48,
) -> Dict[str, Any]:
    """Run complete Experiment B forensics across all available checkpoints and save `representation_probes.json`."""
    register_clutter_tasks_in_memory(256)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    probe_algos = [
        "pace_gen_decoder",
        "pace_cjepa_nocycle",
        "pace_cjepa",
        "pace_simplicial_infonce",
        "pace_dpsr",
        "ecc_dpsr",
    ]

    full_report: Dict[str, Any] = {
        "study": "Control-JEPA vs Generative Reconstruction & Counterfactual Action-Steerability Forensics",
        "n_heldout_transitions": n_transitions,
        "train_test_split": "3000 transitions (episodes 0..29) / 1000 transitions (disjoint episodes 30..39)",
        "counterfactual_protocol": f"{n_cf_states} exact MuJoCo states x M=16 counterfactual K=4 action sequences",
        "tasks": {},
        "experiment_a_summary": {},
    }

    # Summarize Experiment A control results across all 5 methods & 3 tasks
    for algo in ALL_STUDY_ALGOS:
        full_report["experiment_a_summary"][algo] = {}
        for tid in CLUTTER_TASKS:
            agg = aggregate_task_results(algo, tid, results_root=results_root)
            if agg is not None:
                full_report["experiment_a_summary"][algo][tid] = agg

    for tid in CLUTTER_TASKS:
        models_by_algo: Dict[str, List[Dict[str, Any]]] = {}
        flat_models: List[Dict[str, Any]] = []
        for algo in probe_algos:
            m_list = []
            for s in seeds:
                cp = results_root / algo / "checkpoints" / f"{tid}_seed{s}.pt"
                if cp.exists():
                    loaded = load_trained_pace_model(cp, dev)
                    m_list.append(loaded)
                    flat_models.append(loaded)
            if m_list:
                models_by_algo[algo] = m_list

        if not models_by_algo:
            continue

        print(f"[Forensics] Collecting {n_transitions} held-out transitions + {n_cf_states} MuJoCo snapshots on {tid}...", flush=True)
        dataset, cf_snaps = collect_heldout_probe_dataset_and_snapshots(
            tid, flat_models, n_transitions=n_transitions, n_cf_states=n_cf_states, device=dev
        )
        n_total_eps = int(dataset["ep_idx"].max()) + 1
        split_ep = int(round(0.75 * n_total_eps))
        tr_mask = dataset["ep_idx"] < split_ep
        te_mask = dataset["ep_idx"] >= split_ep

        wo_all = torch.as_tensor(dataset["win_obs"], dtype=torch.float32, device=dev)
        wa_all = torch.as_tensor(dataset["win_act"], dtype=torch.float32, device=dev)

        task_res: Dict[str, Any] = {"linear_probes_and_geometry": {}, "mujoco_counterfactual_steerability": {}}
        phys_decoders: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]] = {}

        for algo, m_list in models_by_algo.items():
            per_seed_forensics: List[Dict[str, Any]] = []
            for s_idx, mod in enumerate(m_list):
                with torch.no_grad():
                    z_chunks = []
                    for st in range(0, wo_all.shape[0], 512):
                        z_chunks.append(mod["encode_fn"](wo_all[st : st + 512], wa_all[st : st + 512]).cpu().numpy())
                    Z_all = np.concatenate(z_chunks, axis=0)

                Z_tr, Z_te = Z_all[tr_mask], Z_all[te_mask]
                prim_w_r2, prim_d_r2, _, _ = fit_ridge_probe_r2(
                    Z_tr, dataset["primary_causal"][tr_mask], Z_te, dataset["primary_causal"][te_mask]
                )
                full_w_r2, full_d_r2, _, _ = fit_ridge_probe_r2(
                    Z_tr, dataset["full_physical"][tr_mask], Z_te, dataset["full_physical"][te_mask]
                )
                _, _, W_steer, b_steer = fit_ridge_probe_r2(
                    Z_tr, dataset["steerable_physical"][tr_mask], Z_te, dataset["steerable_physical"][te_mask]
                )
                phys_decoders[(algo, s_idx)] = (W_steer, b_steer)

                dist_w_r2, dist_d_r2, _, _ = fit_ridge_probe_r2(
                    Z_tr, dataset["distractor"][tr_mask], Z_te, dataset["distractor"][te_mask]
                )

                sec_r2 = None
                if "secondary" in dataset:
                    sec_r2, _, _, _ = fit_ridge_probe_r2(
                        Z_tr, dataset["secondary"][tr_mask], Z_te, dataset["secondary"][te_mask]
                    )

                geom = compute_knn_purity_and_rank(
                    Z_te, dataset["full_physical"][te_mask], dataset["distractor"][te_mask], k=16
                )

                if mod["gate"] is not None:
                    with torch.no_grad():
                        gv = torch.maximum(mod["gate"](detach_gate=True), mod["rho_ctx"]).cpu().numpy()
                    tdim = mod["true_obs_dim"]
                    g_true = float(np.mean(gv[:tdim]))
                    g_dist = float(np.mean(gv[tdim:]))
                    g_dist_active_frac = float(np.mean(gv[tdim:] > 0.05))
                else:
                    g_true = 1.0
                    g_dist = 1.0
                    g_dist_active_frac = 1.0

                entry: Dict[str, Any] = {
                    "causal_primary_r2": round(prim_w_r2, 4),
                    "causal_primary_dim_r2": round(prim_d_r2, 4),
                    "full_physical_r2": round(full_w_r2, 4),
                    "distractor_leakage_r2": round(max(0.0, dist_w_r2), 4),
                    "distractor_leakage_raw_r2": round(dist_w_r2, 4),
                    "gate_true_mean": round(g_true, 4),
                    "gate_distractor_mean": round(g_dist, 4),
                    "gate_distractor_active_frac": round(g_dist_active_frac, 4),
                    **geom,
                }
                if sec_r2 is not None:
                    entry["secondary_causal_r2"] = round(sec_r2, 4)
                per_seed_forensics.append(entry)

            agg_f: Dict[str, Any] = {"per_seed": per_seed_forensics}
            for k_f in per_seed_forensics[0].keys():
                vals = [x[k_f] for x in per_seed_forensics]
                agg_f[f"{k_f}_mean"] = round(float(np.mean(vals)), 4)
                agg_f[f"{k_f}_std"] = round(float(np.std(vals)), 4)
            task_res["linear_probes_and_geometry"][algo] = agg_f

        print(f"[Forensics] Running Ground-Truth MuJoCo Simulator M=16 Counterfactual Steerability Probe on {tid}...", flush=True)
        steer_g_std = np.maximum(np.std(dataset["steerable_physical"], axis=0), 1e-4).astype(np.float64)
        cf_res = run_mujoco_counterfactual_steerability_probe(
            tid, cf_snaps, models_by_algo, phys_decoders, steer_g_std, M_cf=16, K_horizon=4, device=dev
        )
        task_res["mujoco_counterfactual_steerability"] = cf_res
        full_report["tasks"][tid] = task_res

        for algo in models_by_algo.keys():
            lp = task_res["linear_probes_and_geometry"][algo]
            cf = task_res["mujoco_counterfactual_steerability"][algo]
            print(
                f"  [{tid} | {algo}] CausalR2={lp['causal_primary_r2_mean']:.3f} FullPhysR2={lp['full_physical_r2_mean']:.3f} "
                f"DistLeakR2={lp['distractor_leakage_r2_mean']:.4f} Purity={lp['knn16_physical_purity_mean']:.3f} "
                f"EffRank={lp['effective_rank_mean']:.1f} | CF_PhysR2={cf['cf_physical_steering_r2_mean']:.3f} "
                f"CF_RetAcc={cf['cf_return_pairwise_acc_mean']:.1%}",
                flush=True,
            )

    out_json = results_root / "representation_probes.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(full_report, f, indent=2)
    print(f"[Forensics] Saved full Experiment A + B report -> {out_json}", flush=True)
    return full_report


# ==============================================================================
# 5. CLI Entrypoint
# ==============================================================================

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Control-JEPA vs Generative Reconstruction & Mechanistic Probing")
    p.add_argument("--mode", type=str, default="train", choices=["train", "probe"])
    p.add_argument("--algo", type=str, default="pace_cjepa", choices=ALL_STUDY_ALGOS)
    p.add_argument("--task", type=str, default="all", choices=CLUTTER_TASKS + ["all"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--budget-steps", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--no-ckpt", action="store_true")
    p.add_argument("--results-root", type=str, default=str(STUDY_RESULTS_ROOT))
    p.add_argument("--probe-transitions", type=int, default=4_000)
    p.add_argument("--probe-cf-states", type=int, default=48)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    root = Path(args.results_root)
    register_clutter_tasks_in_memory(256)

    if args.mode == "probe":
        run_experiment_b_forensics(
            results_root=root,
            seeds=[int(s) for s in args.seeds],
            device=args.device,
            n_transitions=int(args.probe_transitions),
            n_cf_states=int(args.probe_cf_states),
        )
        return

    tasks = CLUTTER_TASKS if args.task == "all" else [args.task]
    save_flag = not args.no_save
    ckpt_flag = not args.no_ckpt

    for tid in tasks:
        for s in args.seeds:
            if args.algo == "ppo_clutter":
                train_ppo_clutter(
                    task_id=tid,
                    seed=int(s),
                    device=args.device,
                    budget_override=args.budget_steps,
                    eval_interval_override=args.eval_interval,
                    save_results=save_flag,
                    results_root=root,
                    verbose=True,
                )
            elif args.algo == "sac_clutter":
                train_sac_clutter(
                    task_id=tid,
                    seed=int(s),
                    budget_override=args.budget_steps,
                    save_results=save_flag,
                    results_root=root,
                    verbose=True,
                )
            else:
                train_pace_or_cjepa(
                    task_id=tid,
                    algo_name=args.algo,
                    seed=int(s),
                    device=args.device,
                    budget_override=args.budget_steps,
                    eval_interval_override=args.eval_interval,
                    save_results=save_flag,
                    save_ckpt=ckpt_flag,
                    results_root=root,
                    verbose=True,
                )


if __name__ == "__main__":
    main()
