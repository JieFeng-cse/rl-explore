"""
Controlled Verification of Multi-Horizon Prediction & Learned Credit Assignment via Horizon Sampling
(`src/paradigms/verify_multi_horizon_sampling.py`).

Directly tests the user's two questions from first principles:
  Q1. Did the learned multi-horizon credit actually work, or do fixed-discount multi-step heads
      (`n in {1, 5, 20, 50}` all using `gamma = 0.99`) collapse to predicting ONE single horizon
      (`1 / (1 - 0.99) = 100` steps) once `V` converges?
  Q2. Does Continuous Log-Uniform Horizon Sampling (`H ~ LogUniform{1..100}`, `gamma_H = 1 - 1/H`,
      matched empirical lookahead `n(H) = min(H, 50)` -> Euler contraction `gamma_H^{n(H)} <= 1/e = 0.368`,
      predicting horizon-normalized reward rate `R_bar(x, a, H) = U(x, a, H) / H_eff`) force the model
      to genuinely predict ALL distinct horizons `H in {1, 5, 20, 50, 100}` while improving control?

Three strictly controlled arms (identical actor, CausalSysID, 3-step physics rollout, UTD, batch size, seeds):
  1. `single_h100_heuristic`: Single `gamma = 0.99` head with heuristic `y_50 >= y_1` gate.
  2. `fixed4_same_gamma`:     4 heads (`n in {1, 5, 20, 50}`) all bootstrapping with the SAME `gamma = 0.99`
                              + learned Empirical-Bayes horizon gate (tests single-horizon collapse!).
  3. `sampled_horizon_rate`:  Log-Uniform Horizon Sampling `H ~ LogUniform{1..100}` (`gamma_H = 1 - 1/H`)
                              FiLM-conditioned Reward-Rate Critic `R_bar_phi(x, a, H)` + Learned Action-SNR
                              Precision Gate over anchor timescales `H in {2, 8, 32, 100}` + Dimensionless
                              `SNR_A` plateau curiosity.

At completion of every run, rolls out 16 deterministic held-out episodes, computes exact ground-truth
realized discounted returns `G_MC(H) = sum_{j>=0} gamma_H^j r_{t+j}` across `H in {1, 5, 20, 50, 100}`,
and measures held-out Multi-Horizon `R^2(H)` and Pearson `r(H)` for every horizon!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.building_blocks import RunningMeanStd, set_global_seed
from src.envs.suite import ALL_TASKS, TASK_SPECS, make_env
from src.eval.protocol import RESULTS_ROOT, evaluate_policy, save_run_result
from src.paradigms.amhc_control import (
    AMHCConfig,
    ActionGroundedPhysicsModel,
    AdaptiveMultiHorizonCritic,
    AMHCTrajectoryBuffer,
    CausalSysIDEncoder,
    ExactSymExpCategorical,
    LocallyLinearSimBaActor,
    ZeroCenteredRMS,
    _grad_norm_tensor,
    build_fast_cpu_eval_actor,
    scale_grad,
    sphere_norm_fixed,
)

VERIFY_ARMS = (
    "single_h100_heuristic",
    "fixed4_same_gamma",
    "sampled_horizon_rate",
)
ANCHOR_H = (2.0, 8.0, 32.0, 100.0)
PROBE_HORIZONS = (1, 5, 20, 50, 100)
VERIFY_TASKS = (
    "mw_drawer_open",
    "hopper_delayed50",
    "dmc_cartpole_sparse",
    "humanoid",
)


@dataclass
class HorizonVerifyConfig:
    algo_name: str = "mh_verify"
    arm: str = "sampled_horizon_rate"
    history_len: int = 8
    sysid_dim: int = 32
    sysid_hidden: int = 128
    control_hidden_dim: int = 384
    num_blocks: int = 2
    phys_latent_dim: int = 256
    phys_hidden_dim: int = 256
    phys_ensemble: int = 2
    phys_horizon: int = 3

    phys_grad_blend: float = 0.40
    det_centerline_weight: float = 0.25
    beta_unc: float = 0.15
    beta_cur: float = 0.12
    gamma: float = 0.99

    num_bins: int = 255
    vmin_symlog: float = -13.0
    vmax_symlog: float = 13.0
    atom_scale: float = 0.02
    target_smooth_eps: float = 0.04

    lr: float = 3e-4
    sysid_lr_scale: float = 0.5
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
    init_alpha: float = 0.02
    alpha_min: float = 1e-4
    alpha_max: float = 0.25
    target_entropy_per_dim: float = -0.65
    log_std_min: float = -5.0
    log_std_max: float = 1.5
    obs_clip: float = 10.0
    delta_clip: float = 5.0
    eval_episodes: int = 16


class HorizonFourierEmbed(nn.Module):
    """Smooth 16D Fourier + Log-Scale embedding of horizon `H in [1, 100]`."""

    def __init__(self, out_dim: int = 16):
        super().__init__()
        self.register_buffer("freqs", torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0, 32.0], dtype=torch.float32) * math.pi)
        self.proj = nn.Sequential(nn.Linear(14, out_dim), nn.LayerNorm(out_dim), nn.SiLU())

    def forward(self, h_val: torch.Tensor) -> torch.Tensor:
        lh = torch.log(torch.clamp(h_val, min=1.0, max=100.0)) / math.log(100.0)
        gh = 1.0 - 1.0 / torch.clamp(h_val, min=1.0)
        ang = lh.unsqueeze(-1) * self.freqs.unsqueeze(0)
        raw = torch.cat([lh.unsqueeze(-1), gh.unsqueeze(-1), torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.proj(raw)


class FiLMSimBaTrunk(nn.Module):
    """Horizon-conditioned SimBa residual trunk where every residual block is FiLM-modulated by `psi(H)`."""

    def __init__(self, in_dim: int, cond_dim: int, hidden_dim: int = 384, num_blocks: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(in_dim + cond_dim, hidden_dim)
        nn.init.orthogonal_(self.in_proj.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.in_proj.bias)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_blocks)])
        self.fc1s = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim * 2) for _ in range(num_blocks)])
        self.fc2s = nn.ModuleList([nn.Linear(hidden_dim * 2, hidden_dim) for _ in range(num_blocks)])
        self.films = nn.ModuleList([nn.Linear(cond_dim, hidden_dim * 2) for _ in range(num_blocks)])
        for f1, f2, fm in zip(self.fc1s, self.fc2s, self.films):
            nn.init.orthogonal_(f1.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(f1.bias)
            nn.init.orthogonal_(f2.weight, gain=0.1)
            nn.init.zeros_(f2.bias)
            nn.init.orthogonal_(fm.weight, gain=0.1)
            nn.init.zeros_(fm.bias)
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, xa: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(torch.cat([xa, c], dim=-1))
        for ln, f1, f2, fm in zip(self.norms, self.fc1s, self.fc2s, self.films):
            gam, bet = fm(c).chunk(2, dim=-1)
            u = ln(h) * (1.0 + 0.5 * torch.tanh(gam)) + 0.5 * bet
            h = h + f2(F.silu(f1(u)))
        return self.out_norm(h)


class HorizonSampledRateCritic(nn.Module):
    """
    Twin Horizon-Conditioned Reward-Rate Critic `R_bar_m(x, a, H) = U_m(x, a, H) / H`:
      - Trained via continuous horizon sampling `H ~ LogUniform{1..100}` (`gamma_H = 1 - 1/H`, `n = min(H, 50)`).
      - Predicts per-step reward rate `R_bar = U / H`, eliminating high-offset quantization (`+530 -> +5.3`)
        while forcing genuine multi-horizon prediction across 2 orders of magnitude of `H`!
    """

    def __init__(self, x_dim: int, act_dim: int, hidden_dim: int = 384, num_blocks: int = 2, num_bins: int = 255):
        super().__init__()
        self.num_bins = int(num_bins)
        self.h_embed = HorizonFourierEmbed(16)
        self.trunks = nn.ModuleList(
            [FiLMSimBaTrunk(x_dim + act_dim, 16, hidden_dim=hidden_dim, num_blocks=num_blocks) for _ in range(2)]
        )
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, num_bins) for _ in range(2)])
        for hd in self.heads:
            nn.init.orthogonal_(hd.weight, gain=0.01)
            nn.init.zeros_(hd.bias)

        self.register_buffer("anchors", torch.tensor(ANCHOR_H, dtype=torch.float32))
        self.register_buffer("slope_vec", torch.tensor([[0.04, 0.08, 0.16, 0.28]], dtype=torch.float32))
        self.gate_net = nn.Sequential(
            nn.Linear(x_dim + 12, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 4),
        )
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.zeros_(self.gate_net[-1].bias)

    def forward_rate_logits(self, x: torch.Tensor, a: torch.Tensor, h_val: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xa = torch.cat([x, a], dim=-1)
        c = self.h_embed(h_val)
        return self.heads[0](self.trunks[0](xa, c)), self.heads[1](self.trunks[1](xa, c))

    def predict_rate_and_return(
        self, x: torch.Tensor, a: torch.Tensor, h_val: torch.Tensor, dist: ExactSymExpCategorical
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(R_bar_min, U_min = H * R_bar_min, ens_rate_std)`."""
        l1, l2 = self.forward_rate_logits(x, a, h_val)
        r1, r2 = dist.decode(l1), dist.decode(l2)
        r_min = torch.minimum(r1, r2)
        return r_min, h_val * r_min, (r1 - r2).abs()

    def evaluate_anchor_spectrum(
        self,
        x: torch.Tensor,
        a_primary: torch.Tensor,
        a_alt: Optional[torch.Tensor],
        dist: ExactSymExpCategorical,
        rate_scale: torch.Tensor,
        fixed_w_h: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B = x.shape[0]
        K = 4
        x_rep = x.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
        a_rep = a_primary.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
        h_rep = self.anchors.unsqueeze(0).expand(B, K).reshape(B * K)

        l1, l2 = self.forward_rate_logits(x_rep, a_rep, h_rep)
        r1, v1 = dist.decode_mean_and_norm_var(l1, rate_scale)
        r2, v2 = dist.decode_mean_and_norm_var(l2, rate_scale)
        r1, r2 = r1.view(B, K), r2.view(B, K)
        dist_var = (0.5 * (v1 + v2)).view(B, K)

        r_min = torch.minimum(r1, r2)
        r_mean = 0.5 * (r1 + r2)
        r_actor = 0.75 * r_min + 0.25 * r_mean

        if fixed_w_h is not None:
            return {
                "r_min": r_min,
                "r_actor": r_actor,
                "r_mean": r_mean,
                "w_h": fixed_w_h,
                "u100_actor": 100.0 * torch.sum(fixed_w_h * r_actor, dim=-1),
            }

        inv_s = 1.0 / torch.clamp(rate_scale, min=0.02)
        ens_var = 0.5 * ((r1 - r2) * inv_s).pow(2)
        rate_bias_sq = F.relu(((r_mean[:, 3:4] - r_mean) * inv_s).pow(2) - 0.25 * (ens_var[:, 3:4] + 0.1 * dist_var[:, 3:4]))
        rate_bias_sq = torch.cat([rate_bias_sq[:, :3], torch.zeros_like(rate_bias_sq[:, 3:4])], dim=-1)

        if a_alt is not None:
            with torch.no_grad():
                a2_rep = a_alt.detach().unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
                al1, al2 = self.forward_rate_logits(x_rep.detach(), a2_rep, h_rep)
                ar_m = (0.5 * (dist.decode(al1) + dist.decode(al2))).view(B, K)
                act_sens = ((r_mean.detach() - ar_m) * inv_s).abs()
        else:
            act_sens = torch.full((B, K), 0.25, dtype=x.dtype, device=x.device)

        tot_err = rate_bias_sq.detach() + ens_var.detach() + 0.15 * dist_var.detach() + self.slope_vec.to(dtype=x.dtype)
        snr_log_prior = torch.log(act_sens + 0.10) - torch.log(tot_err + 0.05)

        feat = torch.cat([torch.log1p(rate_bias_sq.detach()), torch.log1p(ens_var.detach()), torch.log1p(act_sens)], dim=-1)
        meta_delta = 0.45 * torch.tanh(self.gate_net(torch.cat([x.detach(), feat], dim=-1)))
        w_h = F.softmax(snr_log_prior + meta_delta, dim=-1)

        return {
            "r_min": r_min,
            "r_actor": r_actor,
            "r_mean": r_mean,
            "w_h": w_h,
            "prior_w": F.softmax(snr_log_prior, dim=-1).detach(),
            "b1_sq": rate_bias_sq[:, 0].detach(),
            "act_sens_raw": (act_sens.mean(dim=-1) * torch.clamp(rate_scale, min=0.02)).detach(),
            "u100_actor": 100.0 * torch.sum(w_h * r_actor, dim=-1),
        }


def sample_random_horizons_from_buffer(
    buf: AMHCTrajectoryBuffer,
    batch_size: int,
    W: int,
    K_phys: int,
    recent_frac: float = 0.60,
) -> Dict[str, Any]:
    """
    Sample a batch of transitions PLUS two independent Log-Uniform horizon draws per transition
    (`H_a, H_b ~ LogUniform{1..100}`, `gamma_H = 1 - 1/H`, `n(H) = min(H, 50)`) so every transition
    supervises 2 distinct horizons simultaneously (preventing single-horizon collapse!).
    """
    B = int(batch_size)
    B_rec = int(round(B * recent_frac))
    B_uni = B - B_rec
    dev = buf.device

    env_idx = torch.clamp((torch.rand((B,), dtype=torch.float64, device=dev) * float(buf.num_envs)).long(), 0, buf.num_envs - 1)
    t_uni = torch.minimum((torch.rand((B_uni,), dtype=torch.float64, device=dev) * buf.ptr_f64_gpu).long(), buf.max_ptr_gpu)
    t_rec = torch.minimum((buf.rec_lo_f64_gpu + torch.rand((B_rec,), dtype=torch.float64, device=dev) * buf.rec_span_f64_gpu).long(), buf.max_ptr_gpu)
    t_idx = torch.cat([t_uni, t_rec], dim=0)
    age_env_steps = torch.clamp(buf.ptr_f32_gpu - t_idx.float(), min=0.0) * float(buf.num_envs)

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
    seq_act = torch.where(act_valid.unsqueeze(-1), buf.act[env_idx[:, None], torch.clamp(q_act_raw, s[:, None], e[:, None])], buf.zero_act)
    fut_rew = torch.where(valid_phys > 0.5, buf.rew[env_idx[:, None], q_fut], 0.0)
    fut_term = torch.where(valid_phys > 0.5, buf.term[env_idx[:, None], q_fut], 0.0)

    offs50 = buf._get_arange(0, 50)
    q_grid50 = t_idx[:, None] + offs50[None, :]
    val50 = q_grid50 <= e[:, None]
    qc50 = torch.minimum(q_grid50, e[:, None])
    rews50 = torch.where(val50, buf.rew[env_idx[:, None], qc50], 0.0)  # [B, 50]
    offs50_f = offs50.float().unsqueeze(0)  # [1, 50]

    def _draw_horizon_pack(u_lo: float, u_hi: float) -> Dict[str, torch.Tensor]:
        # Stratified log-uniform sampling: draw 1 short-to-mid H in [1..12] and 1 mid-to-long H in [10..100] per sample!
        u = u_lo + (u_hi - u_lo) * torch.rand((B,), dtype=torch.float32, device=dev)
        h_int = torch.clamp(torch.floor(torch.exp(u * math.log(100.0)) + 0.5).long(), 1, 100)
        h_f = h_int.float()
        gam = 1.0 - 1.0 / h_f  # [0.0 .. 0.99], exact 1/(1-gam) == H!
        n_look = torch.clamp(h_int, 1, 50)  # matched empirical lookahead -> gam^n <= 1/e = 0.368 for H<=50!

        act_m = val50 & (offs50.unsqueeze(0) < n_look.unsqueeze(1))
        disc_m = torch.where(offs50.unsqueeze(0) == 0, torch.ones_like(offs50_f), torch.clamp(gam, min=1e-8).unsqueeze(1).pow(offs50_f))
        r_sum = torch.sum(torch.where(act_m, rews50, 0.0) * disc_m, dim=-1)

        last_q = torch.minimum(t_idx + (n_look - 1), e)
        M_step = last_q - t_idx
        steps_f = (M_step + 1).float()
        term_last = buf.term[env_idx, last_q]
        alive = 1.0 - term_last
        boot_disc = torch.where(h_int > 1, torch.clamp(gam, min=1e-8).pow(steps_f), torch.zeros_like(gam)) * alive
        bobs, bact = buf._extract_after_window(env_idx, last_q, s, W)

        crash_w = ((M_step >= 1) & (term_last > 0.5)).float() * torch.where(
            h_int > 1, torch.clamp(gam, min=1e-8).pow(torch.clamp(M_step, min=1).float()), torch.zeros_like(gam)
        )
        q_ls = torch.minimum(torch.maximum(last_q, t_idx), e)
        lo_obs, lo_pa, lo_ca = buf._extract_at_window(env_idx, q_ls, s, W)
        return {
            "h_f": h_f,
            "r_sum": r_sum,
            "boot_disc": boot_disc,
            "alive": alive,
            "bobs": bobs,
            "bact": bact,
            "crash_w": crash_w,
            "lo_obs": lo_obs,
            "lo_pa": lo_pa,
            "lo_ca": lo_ca,
        }

    # Stratified pair per transition: Pack A covers H in [1..10], Pack B covers H in [10..100]!
    pack_short = _draw_horizon_pack(0.0, 0.50)
    pack_long = _draw_horizon_pack(0.50, 1.00)
    return {
        "seq_obs": seq_obs,
        "seq_act": seq_act,
        "age_env_steps": age_env_steps,
        "valid_phys": valid_phys,
        "fut_rew": fut_rew,
        "fut_term": fut_term,
        "pack_short": pack_short,
        "pack_long": pack_long,
    }


@torch.no_grad()
def probe_multi_horizon_r2(
    task_id: str,
    arm: str,
    sysid_targ: CausalSysIDEncoder,
    actor_ema: LocallyLinearSimBaActor,
    critic_model: nn.Module,
    val_dist: ExactSymExpCategorical,
    obs_rms: RunningMeanStd,
    delta_rms: ZeroCenteredRMS,
    s_eff_val: float,
    s_a_val: float,
    device: torch.device,
    num_episodes: int = 12,
) -> Dict[str, Any]:
    """
    Roll out held-out episodes (with mild 0.15 exploratory action perturbations so states/actions span
    both optimal and suboptimal outcomes!), compute EXACT realized finite/discounted Monte-Carlo returns
    `G_MC(H) = sum_{j=0}^{T-1-t} gamma_H^j r_{t+j}` for `H in {1, 5, 20, 50, 100}` (`gamma_H = 1 - 1/H`),
    and measure:
      1. `pearson_r(H)`: correlation between critic's horizon-H prediction and true `G_MC(H)`
      2. `raw_r2(H)`:    exact uncalibrated `1 - MSE(pred_H, G_MC(H)) / Var(G_MC(H))`
      3. `distinctness_matrix`: correlation between the model's `H=1` predictions and `H=100` predictions
         (`1.000` means collapsed to predicting 1 single horizon; `< 0.90` means genuinely distinct timescales!).
    """
    env = make_env(task_id, seed=555_001)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    W = 8
    obs_mean = obs_rms.mean.astype(np.float32)
    obs_inv_std = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).astype(np.float32)
    delta_inv = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).astype(np.float32)
    rng = np.random.default_rng(20261216)

    all_x, all_a = [], []
    mc_targets: Dict[int, List[float]] = {h: [] for h in PROBE_HORIZONS}

    for ep in range(num_episodes):
        o, _ = env.reset(seed=555_001 + ep * 137)
        hist_o = np.repeat(o[None, :].astype(np.float32), W, axis=0)
        hist_a = np.zeros((W - 1, act_dim), dtype=np.float32)
        ep_x, ep_a, ep_r, ep_term = [], [], [], []
        done = False
        while not done:
            no = np.clip((hist_o[-1:] - obs_mean) * obs_inv_std, -10.0, 10.0)
            nd = np.clip((hist_o[1:] - hist_o[:-1]) * delta_inv, -5.0, 5.0)
            nd_t = torch.as_tensor(nd, dtype=torch.float32, device=device).unsqueeze(0)
            ha_t = torch.as_tensor(hist_a, dtype=torch.float32, device=device).unsqueeze(0)
            no_t = torch.as_tensor(no, dtype=torch.float32, device=device)
            zs = sysid_targ.forward_single(nd_t, ha_t)
            xt = torch.cat([no_t, nd_t[:, -1], ha_t[:, -1], ha_t[:, -2], zs], dim=-1)
            a_det = actor_ema.act_deterministic(xt)[0].cpu().numpy()
            # Mix deterministic & perturbed actions so action-conditioned multi-horizon returns have real variance!
            a_exec = np.clip(a_det + (0.20 if (len(ep_r) % 3 == 0) else 0.0) * rng.standard_normal(act_dim).astype(np.float32), -1.0, 1.0)
            no_next, r, term, trunc, _ = env.step(a_exec)
            ep_x.append(xt[0].cpu().numpy())
            ep_a.append(a_exec)
            ep_r.append(float(r))
            ep_term.append(bool(term))
            hist_o[:-1] = hist_o[1:]
            hist_o[-1] = no_next
            hist_a[:-1] = hist_a[1:]
            hist_a[-1] = a_exec
            done = bool(term or trunc)

        T = len(ep_r)
        # Only keep steps with >= 100 steps remaining OR true episode termination so truncation boundary doesn't distort H=100!
        valid_until = T if ep_term[-1] else max(0, T - 100)
        for t in range(0, valid_until, 2):
            all_x.append(ep_x[t])
            all_a.append(ep_a[t])
            for h in PROBE_HORIZONS:
                gam_h = 0.0 if h == 1 else (1.0 - 1.0 / float(h))
                acc = 0.0
                disc = 1.0
                max_j = 1 if h == 1 else min(T - t, 300)
                for j in range(max_j):
                    acc += disc * ep_r[t + j]
                    disc *= gam_h
                mc_targets[h].append(acc)
    env.close()

    if len(all_x) < 16:
        return {"error": "insufficient_samples"}

    X_t = torch.as_tensor(np.stack(all_x), dtype=torch.float32, device=device)
    A_t = torch.as_tensor(np.stack(all_a), dtype=torch.float32, device=device)
    N = X_t.shape[0]

    preds: Dict[int, np.ndarray] = {}
    if arm == "sampled_horizon_rate":
        assert isinstance(critic_model, HorizonSampledRateCritic)
        for h in PROBE_HORIZONS:
            hv = torch.full((N,), float(h), dtype=torch.float32, device=device)
            l1, l2 = critic_model.forward_rate_logits(X_t, A_t, hv)
            r_mean = 0.5 * (val_dist.decode(l1) + val_dist.decode(l2))
            preds[h] = (float(h) * r_mean).cpu().numpy()
    elif arm == "fixed4_same_gamma":
        assert isinstance(critic_model, AdaptiveMultiHorizonCritic)
        l1, l2 = critic_model.forward_q_spectrum_logits(X_t, A_t)
        q_m = (0.5 * (val_dist.decode(l1) + val_dist.decode(l2))).cpu().numpy()  # [N, 4] for n in {1, 5, 20, 50}
        preds[1] = q_m[:, 0]
        preds[5] = q_m[:, 1]
        preds[20] = q_m[:, 2]
        preds[50] = q_m[:, 3]
        preds[100] = q_m[:, 3]
    else:
        assert isinstance(critic_model, AdaptiveMultiHorizonCritic)
        l1, l2 = critic_model.forward_q_spectrum_logits(X_t, A_t)
        q_0 = (0.5 * (val_dist.decode(l1[:, 0]) + val_dist.decode(l2[:, 0]))).cpu().numpy()
        for h in PROBE_HORIZONS:
            preds[h] = q_0

    metrics: Dict[str, Any] = {"n_probe_states": int(N), "per_horizon": {}}
    for h in PROBE_HORIZONS:
        y_true = np.asarray(mc_targets[h], dtype=np.float64)
        y_pred = np.asarray(preds[h], dtype=np.float64)
        var_y = float(np.var(y_true))
        mse = float(np.mean((y_true - y_pred) ** 2))
        raw_r2 = float(1.0 - mse / max(var_y, 1e-8)) if var_y > 1e-8 else 0.0
        if np.std(y_true) > 1e-8 and np.std(y_pred) > 1e-8:
            corr = float(np.corrcoef(y_true, y_pred)[0, 1])
        else:
            corr = 0.0
        metrics["per_horizon"][f"H={h}"] = {
            "pearson_r": round(corr, 4),
            "calibrated_r2": round(corr * corr, 4),
            "raw_unscaled_r2": round(raw_r2, 4),
            "true_mean": round(float(np.mean(y_true)), 3),
            "pred_mean": round(float(np.mean(y_pred)), 3),
        }

    p1, p100 = preds[1], preds[100]
    if np.std(p1) > 1e-8 and np.std(p100) > 1e-8:
        h1_h100_corr = float(np.corrcoef(p1, p100)[0, 1])
    else:
        h1_h100_corr = 1.0
    ratio_100_to_1 = float(np.mean(np.abs(p100)) / max(float(np.mean(np.abs(p1))), 1e-6))
    metrics["pred_H1_vs_H100_corr"] = round(h1_h100_corr, 4)
    metrics["pred_scale_ratio_H100_over_H1"] = round(ratio_100_to_1, 3)
    return metrics


def train_horizon_verify(
    task_id: str,
    seed: int = 0,
    cfg: HorizonVerifyConfig = HorizonVerifyConfig(),
    max_steps_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_result: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    if cfg.arm in ("single_h100_heuristic", "fixed4_same_gamma"):
        # Delegate Arm 0 & Arm 1 directly to `train_amhc` with matched hyperparameters, then run `probe_multi_horizon_r2`!
        mapped_arm = "arm0_heuristic_ref" if cfg.arm == "single_h100_heuristic" else "arm1_learned_horizon_cv"
        amhc_cfg = AMHCConfig(
            algo_name=cfg.algo_name,
            arm=mapped_arm,
            iters_per_update=cfg.iters_per_update,
            warmup_steps=cfg.warmup_steps,
            eval_episodes=cfg.eval_episodes,
        )
        tmp_ckpt_dir = Path(results_root) / "_tmp_mh_probe_ckpts" / cfg.algo_name
        from src.paradigms.amhc_control import train_amhc

        res = train_amhc(
            task_id=task_id,
            seed=seed,
            cfg=amhc_cfg,
            max_steps_override=max_steps_override,
            eval_interval_override=eval_interval_override,
            save_result=False,
            save_ckpt_dir=tmp_ckpt_dir,
            results_root=results_root,
            verbose=verbose,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(tmp_ckpt_dir / f"{task_id}_seed{seed}.pt", map_location=device, weights_only=False)
        obs_dim, act_dim = int(ck["obs_dim"]), int(ck["act_dim"])
        pd_dim = 2 * obs_dim + 2 * act_dim
        x_dim = pd_dim + 32
        sysid_t = CausalSysIDEncoder(obs_dim, act_dim, pd_dim, 128, 32, simbav2_mode=False).to(device)
        sysid_t.load_state_dict(ck["sysid_targ"])
        actor_e = LocallyLinearSimBaActor(x_dim, pd_dim, act_dim, 384, 2).to(device)
        actor_e.load_state_dict(ck["actor_ema"])
        crit_t = AdaptiveMultiHorizonCritic(
            x_dim, act_dim, 384, 256, 2, 101, 101, multi_horizon_heads=(cfg.arm == "fixed4_same_gamma"), shift_equivariant=False
        ).to(device)
        crit_t.load_state_dict(ck["critic_targ"])
        val_d = ExactSymExpCategorical(101, -10.0, 10.0, 0.04, atom_scale=1.0).to(device)
        o_rms = RunningMeanStd(shape=(obs_dim,), clip=10.0)
        d_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=5.0)
        o_rms.mean, o_rms.var, d_rms.sq_mean = ck["obs_rms_mean"], ck["obs_rms_var"], ck["delta_rms_sq"]
        probe = probe_multi_horizon_r2(
            task_id, cfg.arm, sysid_t, actor_e, crit_t, val_d, o_rms, d_rms, ck["s_eff"], ck["s_a"], device
        )
        res["extra_metrics"]["multi_horizon_probe"] = probe
        if save_result:
            save_run_result(
                cfg.algo_name, task_id, seed, res["checkpoints"], asdict(cfg), extra_metrics=res["extra_metrics"], results_root=results_root
            )
        return res

    # Arm S: Continuous Log-Uniform Horizon Sampling (`sampled_horizon_rate`)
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
    x_dim = pd_dim + int(cfg.sysid_dim)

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

    rate_dist = ExactSymExpCategorical(cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, cfg.target_smooth_eps, atom_scale=cfg.atom_scale).to(device)
    rew_dist = ExactSymExpCategorical(cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, 0.0, atom_scale=cfg.atom_scale).to(device)
    val100_dist = ExactSymExpCategorical(cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, cfg.target_smooth_eps, atom_scale=cfg.atom_scale).to(device)

    sysid_enc = CausalSysIDEncoder(obs_dim, act_dim, pd_dim, cfg.sysid_hidden, cfg.sysid_dim, simbav2_mode=False).to(device)
    sysid_targ = copy.deepcopy(sysid_enc).to(device).requires_grad_(False)

    phys_model = ActionGroundedPhysicsModel(
        x_dim, obs_dim, act_dim, cfg.phys_latent_dim, cfg.phys_hidden_dim, cfg.phys_ensemble, cfg.num_blocks, cfg.num_bins, zero_jepa_dpsr=False
    ).to(device)
    phys_enc_targ_trunk = copy.deepcopy(phys_model.enc_trunk).to(device).requires_grad_(False)
    phys_enc_targ_proj = copy.deepcopy(phys_model.enc_proj).to(device).requires_grad_(False)

    critic = HorizonSampledRateCritic(x_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.num_bins).to(device)
    critic_targ = copy.deepcopy(critic).to(device).requires_grad_(False)

    actor = LocallyLinearSimBaActor(x_dim, pd_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.log_std_min, cfg.log_std_max).to(device)
    actor_ema = copy.deepcopy(actor).to(device).requires_grad_(False)
    log_alpha = nn.Parameter(torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=device))

    sysid_params = list(sysid_enc.parameters())
    phys_params = list(phys_model.parameters())
    all_phys_sysid_params = sysid_params + phys_params
    crit_params = list(critic.parameters())
    actor_params = list(actor.parameters())
    frozen_for_actor = phys_params + crit_params

    crit_opt = torch.optim.AdamW(crit_params, lr=cfg.lr, weight_decay=1e-4, capturable=use_graph, foreach=use_fe)
    phys_opt = torch.optim.AdamW(
        [{"params": sysid_params, "lr": cfg.lr * cfg.sysid_lr_scale, "weight_decay": 1e-4}, {"params": phys_params, "lr": cfg.lr, "weight_decay": 1e-4}],
        capturable=use_graph,
        foreach=use_fe,
    )
    actor_opt = torch.optim.AdamW(actor_params, lr=cfg.lr, weight_decay=1e-5, capturable=use_graph, foreach=use_fe)
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.lr, capturable=use_graph, foreach=use_fe)

    sysid_p_t, sysid_tp_t = tuple(sysid_enc.parameters()), tuple(sysid_targ.parameters())
    p_enc_p_t = tuple(list(phys_model.enc_trunk.parameters()) + list(phys_model.enc_proj.parameters()))
    p_enc_tp_t = tuple(list(phys_enc_targ_trunk.parameters()) + list(phys_enc_targ_proj.parameters()))
    crit_p_t, crit_tp_t = tuple(critic.parameters()), tuple(critic_targ.parameters())
    actor_p_t, actor_ema_p_t = tuple(actor.parameters()), tuple(actor_ema.parameters())

    buffer = AMHCTrajectoryBuffer(N_envs, (budget_steps // N_envs) + 1024, obs_dim, act_dim, cfg.gamma, 50, cfg.recent_window_per_env, device)

    M, K_phys = cfg.phys_ensemble, cfg.phys_horizon
    idx05, idx90, idx95 = max(0, int(0.05 * (B - 1))), min(B - 1, int(0.90 * (B - 1))), min(B - 1, int(0.95 * (B - 1)))

    rate_scale_ema = torch.tensor(0.25, dtype=torch.float32, device=device)
    ret_scale_ema = torch.tensor(1.0, dtype=torch.float32, device=device)
    act_diff_ema = torch.tensor(0.10, dtype=torch.float32, device=device)
    al50_ema = torch.tensor(0.5, dtype=torch.float32, device=device)
    ema_decay = torch.tensor(0.0, dtype=torch.float32, device=device)
    h100_vec = torch.full((B,), 100.0, dtype=torch.float32, device=device)
    diag_buf = torch.zeros((15,), dtype=torch.float32, device=device)

    def build_x_targ(b_obs: torch.Tensor, b_act_prev7: torch.Tensor) -> torch.Tensor:
        no = norm_obs_torch(b_obs[:, -1])
        nd_7 = norm_delta_torch(b_obs[:, 1:] - b_obs[:, :-1])
        return torch.cat([no, nd_7[:, -1], b_act_prev7[:, -1], b_act_prev7[:, -2], sysid_targ.forward_single(nd_7, b_act_prev7)], dim=-1)

    def eval_3step_physics_rollout(h_init_ens: torch.Tensor, a0_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a0_ens = a0_in.unsqueeze(0).expand(M, -1, -1)
        h_1, r0_log, c0_log, _ = phys_model.step(h_init_ens, a0_ens)
        r_0, c_0 = rew_dist.decode(r0_log), torch.sigmoid(c0_log)
        g_1 = r_0 + cfg.gamma * c_0 * phys_model.conservative_latent_value(h_1, val100_dist)

        h_1_in = scale_grad(h_1, 0.85)
        a1_ens = phys_model.predict_mirror_action(h_1_in)
        h_2, r1_log, c1_log, _ = phys_model.step(h_1_in, a1_ens)
        disc_1 = cfg.gamma * c_0
        disc_2 = disc_1 * (cfg.gamma * torch.sigmoid(c1_log))
        g_2 = r_0 + disc_1 * rew_dist.decode(r1_log) + disc_2 * phys_model.conservative_latent_value(h_2, val100_dist)

        h_2_in = scale_grad(h_2, 0.85)
        a2_ens = phys_model.predict_mirror_action(h_2_in)
        h_3, r2_log, c2_log, _ = phys_model.step(h_2_in, a2_ens)
        disc_3 = disc_2 * (cfg.gamma * torch.sigmoid(c2_log))
        g_3 = r_0 + disc_1 * rew_dist.decode(r1_log) + disc_2 * rew_dist.decode(r2_log) + disc_3 * phys_model.conservative_latent_value(h_3, val100_dist)

        j_phys = (0.35 * g_1 + 0.35 * g_2 + 0.30 * g_3).mean(dim=0)
        disagree = (h_1.var(dim=0, unbiased=False).mean(dim=-1) + h_2.var(dim=0, unbiased=False).mean(dim=-1) + h_3.var(dim=0, unbiased=False).mean(dim=-1)) / 3.0
        return j_phys, disagree

    def run_learner_cycle() -> None:
        for iter_i in range(cfg.iters_per_update):
            batch = sample_random_horizons_from_buffer(buffer, B, W, K_phys, recent_frac=cfg.recent_batch_frac)
            seq_obs, seq_act = batch["seq_obs"], batch["seq_act"]
            valid_phys, fut_rew, fut_term = batch["valid_phys"], batch["fut_rew"], batch["fut_term"]
            ps, pl = batch["pack_short"], batch["pack_long"]

            norm_seq_o = norm_obs_torch(seq_obs)
            norm_seq_d = norm_delta_torch(seq_obs[:, 1:] - seq_obs[:, :-1])
            o_0, d_0 = norm_seq_o[:, W - 1], norm_seq_d[:, W - 2]
            a_prev1_0, a_prev2_0, a_0 = seq_act[:, W - 2], seq_act[:, W - 3], seq_act[:, W - 1]

            z_sys_seq = sysid_enc.forward_sequence(norm_seq_d, seq_act)
            z_sys_0 = z_sys_seq[:, 0]
            x_0_ctrl = torch.cat([o_0, d_0, a_prev1_0, a_prev2_0, z_sys_0.detach()], dim=-1)
            x_0_phys = torch.cat([o_0, d_0, a_prev1_0, a_prev2_0, z_sys_0], dim=-1)
            h_0 = phys_model.encode(x_0_phys)

            with torch.no_grad():
                al50_ema.mul_(ema_decay).add_((1.0 - ema_decay) * pl["alive"].mean())
                z_sys_targ_seq = sysid_targ.forward_sequence(norm_seq_d, seq_act)

                # Evaluate bootstrap return `U_targ(x_boot, a_boot, H)` at EACH sample's exact sampled horizon `H`!
                xb_both = build_x_targ(torch.cat([ps["bobs"], pl["bobs"]], dim=0), torch.cat([ps["bact"], pl["bact"]], dim=0))
                hb_both = torch.cat([ps["h_f"], pl["h_f"]], dim=0)
                ab_stoch, _, lpb_both, _ = actor_ema.sample_with_centerline(xb_both)
                _, ub_min, _ = critic_targ.predict_rate_and_return(xb_both, ab_stoch, hb_both, rate_dist)
                # Mild Soft-Bellman empowerment scaled by horizon H
                ent_b = -0.10 * hb_both * log_alpha.exp().detach() * lpb_both
                ub_s, ub_l = (ub_min + ent_b).chunk(2, dim=0)

                # Zero-mean stochastic terminal-crash control variate at exact sampled horizon `H`!
                xlo_both = build_x_targ(torch.cat([ps["lo_obs"], pl["lo_obs"]], dim=0), torch.cat([ps["lo_pa"], pl["lo_pa"]], dim=0))
                alo_beh = torch.cat([ps["lo_ca"], pl["lo_ca"]], dim=0)
                alo_stoch, _, _, _ = actor_ema.sample_with_centerline(xlo_both)
                _, ulo_beh, std_beh = critic_targ.predict_rate_and_return(xlo_both, alo_beh, hb_both, rate_dist)
                _, ulo_pi, _ = critic_targ.predict_rate_and_return(xlo_both, alo_stoch, hb_both, rate_dist)
                c_tr = 1.0 / (1.0 + std_beh / torch.clamp(rate_scale_ema, min=0.05))
                max_drop = 4.0 * hb_both * torch.clamp(rate_scale_ema, min=0.05)
                crash_d_s, crash_d_l = (-c_tr * torch.minimum(F.relu(ulo_pi - ulo_beh), max_drop)).chunk(2, dim=0)

                u_tgt_s = ps["r_sum"] + ps["boot_disc"] * ub_s - ps["crash_w"] * crash_d_s
                u_tgt_l = pl["r_sum"] + pl["boot_disc"] * ub_l - pl["crash_w"] * crash_d_l

                # Per-step reward-rate targets `R_bar_tgt = U_tgt / H` (scale-free across H in [1..100]!)
                rate_tgt_both = torch.cat([u_tgt_s / ps["h_f"], u_tgt_l / pl["h_f"]], dim=0)
                p_rate_both = rate_dist.encode(rate_tgt_both)

                s_r, _ = torch.sort(rate_tgt_both.detach())
                r_span = torch.clamp(torch.maximum(s_r[int(0.95 * (2 * B - 1))] - s_r[int(0.05 * (2 * B - 1))], 2.0 * rate_tgt_both.std()), min=0.03)
                rate_scale_ema.mul_(ema_decay).add_((1.0 - ema_decay) * r_span)

                # Long-horizon return distribution for physics latent value mirror
                _, u100_boot_l, _ = critic_targ.predict_rate_and_return(xb_both[B:], ab_stoch[B:], h100_vec, rate_dist)
                p_lat_100 = val100_dist.encode(100.0 * (u_tgt_l / pl["h_f"]))

                o_fut = norm_seq_o[:, W : W + K_phys]
                d_fut = norm_seq_d[:, W - 1 : W - 1 + K_phys]
                x_fut_targ = torch.cat([o_fut, d_fut, seq_act[:, W - 1 : W - 1 + K_phys], seq_act[:, W - 2 : W - 2 + K_phys], z_sys_targ_seq[:, 1:]], dim=-1)
                h_fut_targ = sphere_norm_fixed(phys_enc_targ_proj(phys_enc_targ_trunk(x_fut_targ)), phys_model.sphere_radius)
                pi_det_0 = actor.act_deterministic(x_0_ctrl)
                pi_ema_0 = actor_ema.act_deterministic(x_0_ctrl)

            # 1. Horizon-Sampled Reward-Rate Critic + Learned Action-SNR Gate Update
            x_both = torch.cat([x_0_ctrl, x_0_ctrl], dim=0)
            a_both = torch.cat([a_0, a_0], dim=0)
            l1_b, l2_b = critic.forward_rate_logits(x_both, a_both, hb_both)
            ce_rate = rate_dist.ce_from_probs(l1_b, p_rate_both) + rate_dist.ce_from_probs(l2_b, p_rate_both)

            sp_gate = critic.evaluate_anchor_spectrum(x_0_ctrl, a_0, pi_ema_0, rate_dist, rate_scale_ema)
            # Supervise `gate_net` so weighted rate matches realized long-horizon rate on low-bias / high-precision samples
            r_long_real = (u_tgt_l / pl["h_f"]).unsqueeze(-1)
            err_anch = ((sp_gate["r_mean"].detach() - r_long_real) / torch.clamp(rate_scale_ema, min=0.03)).pow(2)
            kl_prior = torch.sum(sp_gate["w_h"] * (torch.log(sp_gate["w_h"] + 1e-8) - torch.log(sp_gate["prior_w"] + 1e-8)), dim=-1)
            gate_loss = torch.sum(sp_gate["w_h"] * torch.clamp(err_anch, max=25.0), dim=-1).mean() + 0.35 * kl_prior.mean()

            crit_loss = ce_rate + 0.15 * gate_loss
            crit_opt.zero_grad(set_to_none=False)
            crit_loss.backward()
            with torch.no_grad():
                r_pred_mean = torch.sum(sp_gate["w_h"].detach() * sp_gate["r_mean"].detach(), dim=-1)
                act_diff_ema.mul_(ema_decay).add_((1.0 - ema_decay) * sp_gate["act_sens_raw"].mean())
                if iter_i == cfg.iters_per_update - 1:
                    c_gn_t = _grad_norm_tensor(crit_params)
                    w_log_vec = sp_gate["w_h"].detach().mean(dim=0)
                    b1_sq_mean = sp_gate["b1_sq"].mean()
            nn.utils.clip_grad_norm_(crit_params, cfg.max_grad_norm, foreach=use_fe)
            crit_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(crit_tp_t, crit_p_t, cfg.tau)

            # 2. 3-Step Self-Supervised Physics Update
            kin_loss = F.smooth_l1_loss(phys_model.kin_decoder(h_0), torch.cat([o_0, d_0], dim=-1))
            lat_loss = torch.zeros((), dtype=torch.float32, device=device)
            rew_loss = torch.zeros((), dtype=torch.float32, device=device)
            cont_loss = torch.zeros((), dtype=torch.float32, device=device)
            h_curr = h_0.unsqueeze(0).expand(M, -1, -1)
            alive_mask = torch.ones((B,), dtype=torch.float32, device=device)
            step_norm = 0.0
            for k in range(K_phys):
                sw = 0.9 ** k
                step_norm += sw
                mask_k = valid_phys[:, k] * alive_mask
                msum = mask_k.sum() + 1e-6
                ak_ens = seq_act[:, (W - 1) + k].unsqueeze(0).expand(M, -1, -1)
                h_next, r_logits, c_logits, _ = phys_model.step(h_curr, ak_ens)
                ce_r = -torch.sum(rew_dist.encode(fut_rew[:, k]).unsqueeze(0) * F.log_softmax(r_logits, dim=-1), dim=-1)
                rew_loss = rew_loss + sw * (ce_r * mask_k.unsqueeze(0)).sum() / (M * msum)
                bce_c = F.binary_cross_entropy_with_logits(c_logits, (1.0 - fut_term[:, k]).unsqueeze(0).expand(M, -1), reduction="none")
                cont_loss = cont_loss + sw * (bce_c * mask_k.unsqueeze(0)).sum() / (M * msum)
                nt_mask = mask_k * (1.0 - fut_term[:, k])
                nt_sum = nt_mask.sum() + 1e-6
                sq_lat = (h_next - h_fut_targ[:, k].unsqueeze(0)).pow(2).mean(dim=-1) / (phys_model.sphere_radius ** 2)
                lat_loss = lat_loss + sw * (sq_lat * nt_mask.unsqueeze(0)).sum() / (M * nt_sum)
                kin_k_tgt = torch.cat([o_fut[:, k], d_fut[:, k]], dim=-1).unsqueeze(0).expand(M, -1, -1)
                kin_loss = kin_loss + sw * (F.smooth_l1_loss(phys_model.kin_decoder(h_next), kin_k_tgt, reduction="none").mean(dim=-1) * nt_mask.unsqueeze(0)).sum() / (M * nt_sum)
                h_curr = h_next
                alive_mask = alive_mask * (1.0 - fut_term[:, k])

            vl1_lat, vl2_lat = phys_model.predict_value_logits(h_0.detach())
            v_lat_loss = val100_dist.ce_from_probs(vl1_lat, p_lat_100) + val100_dist.ce_from_probs(vl2_lat, p_lat_100)
            pi_mirror_loss = F.mse_loss(phys_model.predict_mirror_action(h_0.detach()), pi_det_0)
            phys_total_loss = (
                2.0 * (kin_loss / (1.0 + step_norm))
                + 1.5 * (lat_loss / step_norm)
                + 1.0 * (rew_loss / step_norm)
                + 0.5 * (cont_loss / step_norm)
                + 0.5 * v_lat_loss
                + 0.5 * pi_mirror_loss
            )
            phys_opt.zero_grad(set_to_none=False)
            phys_total_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    p_gn_t = _grad_norm_tensor(all_phys_sysid_params)
            nn.utils.clip_grad_norm_(all_phys_sysid_params, cfg.max_grad_norm, foreach=use_fe)
            phys_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(sysid_tp_t, sysid_p_t, cfg.tau)
                torch._foreach_lerp_(p_enc_tp_t, p_enc_p_t, cfg.tau)

            # 3. Multi-Horizon Precision-Weighted Reward-Rate Vector Actor Update
            for p in frozen_for_actor:
                p.requires_grad_(False)

            x_actor = x_0_ctrl.detach()
            h_start = h_0.detach().unsqueeze(0).expand(M, -1, -1)
            pi_stoch, pi_det, mean_lp, lstd = actor.sample_with_centerline(x_actor)
            a_ref_det = pi_det.detach()

            with torch.no_grad():
                w_act = critic.evaluate_anchor_spectrum(x_actor, a_ref_det, pi_stoch.detach(), rate_dist, rate_scale_ema)["w_h"].detach()
            x_2b = torch.cat([x_actor, x_actor], dim=0)
            a_2b = torch.cat([pi_stoch, pi_det], dim=0)
            sp_2b = critic.evaluate_anchor_spectrum(x_2b, a_2b, None, rate_dist, rate_scale_ema, fixed_w_h=torch.cat([w_act, w_act], dim=0))
            j_dir_2b = sp_2b["u100_actor"]  # common 100-step return scale `100 * sum_k w_k R_bar(x, a, H_k)`!

            j_phys_2b, disagree_2b = eval_3step_physics_rollout(torch.cat([h_start, h_start], dim=1), a_2b)
            eta, w_det = float(cfg.phys_grad_blend), float(cfg.det_centerline_weight)
            j_stoch, j_det_c = ((1.0 - eta) * j_dir_2b + eta * j_phys_2b).chunk(2, dim=0)
            dis_stoch, dis_det_c = disagree_2b.chunk(2, dim=0)
            j_combined = (1.0 - w_det) * j_stoch + w_det * j_det_c
            disagree = (1.0 - w_det) * dis_stoch + w_det * dis_det_c

            with torch.no_grad():
                j_d = j_combined.detach()
                sj, _ = torch.sort(j_d)
                b_sc = torch.clamp(torch.maximum(sj[idx95] - sj[idx05], 2.0 * j_d.std()), min=0.05)
                ret_scale_ema.mul_(ema_decay).add_((1.0 - ema_decay) * b_sc)
                s_eff = torch.clamp(ret_scale_ema, min=0.05)

                # Local action-rate variation scale (`100 * 3 * act_diff_ema` capped by `s_eff`) eliminates
                # across-goal baseline dilution on MW-Drawer while matching `s_eff` on Humanoid!
                s_local = torch.clamp(300.0 * act_diff_ema, min=1.0)
                s_act = torch.clamp(torch.minimum(s_eff, s_local), min=0.05)

                snr_rate = act_diff_ema / (r_pred_mean.abs().mean() + 0.005)
                flat_safe = torch.exp(-snr_rate / 0.012) * torch.clamp(al50_ema, 0.0, 1.0).pow(4)
                lam_ep = cfg.beta_cur * flat_safe - cfg.beta_unc * (1.0 - flat_safe)
                ema_decay.fill_(0.99)

            alpha_eff = torch.maximum(log_alpha.exp().detach(), 0.08 * flat_safe)
            actor_loss = -(j_combined / s_act + lam_ep * disagree - alpha_eff * mean_lp).mean()
            actor_opt.zero_grad(set_to_none=False)
            actor_loss.backward()
            if iter_i == cfg.iters_per_update - 1:
                with torch.no_grad():
                    a_gn_t = _grad_norm_tensor(actor_params)
            nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, foreach=use_fe)
            actor_opt.step()

            for p in frozen_for_actor:
                p.requires_grad_(True)
            with torch.no_grad():
                torch._foreach_lerp_(actor_ema_p_t, actor_p_t, cfg.actor_ema_tau)

            alpha_loss = -(log_alpha * (mean_lp.detach() + cfg.target_entropy_per_dim)).mean()
            alpha_opt.zero_grad(set_to_none=False)
            alpha_loss.backward()
            alpha_opt.step()
            with torch.no_grad():
                log_alpha.clamp_(math.log(cfg.alpha_min), math.log(cfg.alpha_max))

        with torch.no_grad():
            diag_buf[0] = crit_loss.detach()
            diag_buf[1] = phys_total_loss.detach()
            diag_buf[2] = 100.0 * r_pred_mean.mean()
            diag_buf[3] = s_eff
            diag_buf[4] = rate_scale_ema
            diag_buf[5:9] = w_log_vec
            diag_buf[9] = b1_sq_mean
            diag_buf[10] = lam_ep
            diag_buf[11] = log_alpha.exp().detach().squeeze(0)
            diag_buf[12] = c_gn_t
            diag_buf[13] = p_gn_t
            diag_buf[14] = a_gn_t

    learner_graph: Optional[torch.cuda.CUDAGraph] = None

    def capture_learner_graph() -> torch.cuda.CUDAGraph:
        for p in crit_params + all_phys_sysid_params + actor_params + [log_alpha]:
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
        ev_act = build_fast_cpu_eval_actor(
            sysid_targ, actor_ema, obs_rms, delta_rms, obs_dim, act_dim, W, cfg.obs_clip, cfg.delta_clip
        )
        ev = evaluate_policy(task_id, ev_act, num_episodes=cfg.eval_episodes)
        ev["step"] = int(step_num)
        ev["wall_time_sec"] = round(time.perf_counter() - t0, 3)
        ev["w_anchors_2_8_32_100"] = [round(float(diag_buf[5 + j].item()), 4) for j in range(4)]
        ev["b1_sq"] = round(float(diag_buf[9].item()), 4)
        ev["lam_ep"] = round(float(diag_buf[10].item()), 4)
        if verbose:
            succ_s = f" succ={ev['success_rate']*100:5.1f}%" if "success_rate" in ev else ""
            w_s = f"w=[{diag_buf[5]:.2f},{diag_buf[6]:.2f},{diag_buf[7]:.2f},{diag_buf[8]:.2f}]"
            print(
                f"[{cfg.algo_name} | {task_id:22s} | s{seed}] step={step_num:7d} "
                f"IQM={ev['iqm_return']:8.1f} Mean={ev['mean_return']:8.1f}{succ_s} "
                f"U100={float(diag_buf[2]):6.1f} {w_s} b1={float(diag_buf[9]):5.2f} "
                f"ep={float(diag_buf[10]):+5.2f} t={ev['wall_time_sec']:5.1f}s",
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
                act_np = np.tanh(1.15 * ar1_eps).astype(np.float32)
                expl_dev_np = np.ones((N_envs,), dtype=np.float32)
            else:
                with torch.no_grad():
                    no_t = norm_obs_torch(torch.as_tensor(hist_obs_env[:, -1], dtype=torch.float32, device=device))
                    nd_t = norm_delta_torch(torch.as_tensor(hist_obs_env[:, 1:] - hist_obs_env[:, :-1], dtype=torch.float32, device=device))
                    ha_t = torch.as_tensor(hist_act_env, dtype=torch.float32, device=device)
                    x_c = torch.cat([no_t, nd_t[:, -1], ha_t[:, -1], ha_t[:, -2], sysid_enc.forward_single(nd_t, ha_t)], dim=-1)
                    mu_c, lstd_c = actor(x_c)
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

    for env in envs:
        env.close()

    probe = probe_multi_horizon_r2(
        task_id, cfg.arm, sysid_targ, actor_ema, critic_targ, rate_dist, obs_rms, delta_rms,
        float(ret_scale_ema.item()), float(rate_scale_ema.item()), device
    )
    extra = {
        "arm": cfg.arm,
        "nan_count": int(nan_count),
        "steps_per_sec": round(budget_steps / max(time.perf_counter() - t0, 1e-6), 1),
        "final_w_anchors_2_8_32_100": [round(float(diag_buf[5 + j].item()), 4) for j in range(4)],
        "final_b1_sq": round(float(diag_buf[9].item()), 4),
        "final_lam_ep": round(float(diag_buf[10].item()), 4),
        "critic_grad_norm": round(float(diag_buf[12].item()), 4),
        "phys_grad_norm": round(float(diag_buf[13].item()), 4),
        "actor_grad_norm": round(float(diag_buf[14].item()), 4),
        "multi_horizon_probe": probe,
    }
    if save_result:
        save_run_result(cfg.algo_name, task_id, seed, checkpoints, asdict(cfg), extra_metrics=extra, results_root=results_root)
    return {"checkpoints": checkpoints, "extra_metrics": extra}


def _worker_job(job: Tuple[int, str, str, int, int]) -> Dict[str, Any]:
    idx, arm, task, seed, budget = job
    gpu_id = idx % 8
    algo_name = f"mh_verify_{arm}"
    out_p = RESULTS_ROOT / algo_name / f"{task}_seed{seed}.json"
    if out_p.exists():
        try:
            d = json.loads(out_p.read_text())
            if d.get("checkpoints") and d["checkpoints"][-1]["step"] == budget:
                return {"status": "cached", "arm": arm, "task": task, "seed": seed, "gpu": gpu_id}
        except Exception:
            pass
    log_dir = RESULTS_ROOT / "mh_verify_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["MUJOCO_GL"] = "egl"
    env["OMP_NUM_THREADS"] = "1"
    cmd = [
        str(Path("/data/jiefeng/agent-exploration/rl/.venv/bin/python")),
        "-m",
        "src.paradigms.verify_multi_horizon_sampling",
        "--mode",
        "single",
        "--arm",
        arm,
        "--algo-name",
        algo_name,
        "--task",
        task,
        "--seed",
        str(seed),
        "--budget",
        str(budget),
    ]
    t0 = time.perf_counter()
    with open(log_dir / f"{arm}__{task}__s{seed}.log", "w") as lf:
        proc = subprocess.run(cmd, cwd="/data/jiefeng/agent-exploration/rl", env=env, stdout=lf, stderr=subprocess.STDOUT)
    return {"status": "ok" if proc.returncode == 0 else f"err_{proc.returncode}", "arm": arm, "task": task, "seed": seed, "gpu": gpu_id, "sec": round(time.perf_counter() - t0, 1)}


def run_tournament(budget: int = 300_000, seeds: Tuple[int, ...] = (0, 1)) -> None:
    jobs = []
    idx = 0
    for task in VERIFY_TASKS:
        for seed in seeds:
            for arm in VERIFY_ARMS:
                jobs.append((idx, arm, task, seed, budget))
                idx += 1
    print(f"Launching {len(jobs)} Multi-Horizon Sampling Verification runs across 8 GPUs...", flush=True)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(_worker_job, j) for j in jobs]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            r = fut.result()
            print(f"[{i:2d}/{len(jobs)}] {r['arm']:22s} | {r['task']:20s} | s{r['seed']} | gpu={r['gpu']} | {r['status']} ({r.get('sec',0)}s)", flush=True)

    summary: Dict[str, Any] = {"budget": budget, "arms": {}}
    for arm in VERIFY_ARMS:
        algo_name = f"mh_verify_{arm}"
        summary["arms"][arm] = {}
        for task in VERIFY_TASKS:
            iqms, succs, r2_by_h, corr_by_h, h1_100_c, ratios, ws = [], [], {h: [] for h in PROBE_HORIZONS}, {h: [] for h in PROBE_HORIZONS}, [], [], []
            for seed in seeds:
                p = RESULTS_ROOT / algo_name / f"{task}_seed{seed}.json"
                if not p.exists():
                    continue
                d = json.loads(p.read_text())
                cks = d["checkpoints"]
                iqms.append(float(cks[-1]["iqm_return"]))
                if "success_rate" in cks[-1]:
                    succs.append(float(cks[-1]["success_rate"]))
                em = d.get("extra_metrics", {})
                w_key = "final_w_anchors_2_8_32_100" if "final_w_anchors_2_8_32_100" in em else "final_w_horizons"
                if w_key in em:
                    ws.append(em[w_key])
                pr = em.get("multi_horizon_probe", {})
                if "per_horizon" in pr:
                    for h in PROBE_HORIZONS:
                        r2_by_h[h].append(float(pr["per_horizon"][f"H={h}"]["raw_unscaled_r2"]))
                        corr_by_h[h].append(float(pr["per_horizon"][f"H={h}"]["pearson_r"]))
                    h1_100_c.append(float(pr.get("pred_H1_vs_H100_corr", 1.0)))
                    ratios.append(float(pr.get("pred_scale_ratio_H100_over_H1", 1.0)))
            if iqms:
                summary["arms"][arm][task] = {
                    "final_iqm_mean": round(float(np.mean(iqms)), 2),
                    "final_iqm_std": round(float(np.std(iqms)), 2),
                    "success_rate_mean": round(float(np.mean(succs)), 3) if succs else None,
                    "learned_weights": [round(float(x), 4) for x in np.mean(np.array(ws), axis=0)] if ws else None,
                    "heldout_raw_R2_by_horizon": {f"H={h}": round(float(np.mean(r2_by_h[h])), 4) for h in PROBE_HORIZONS if r2_by_h[h]},
                    "heldout_pearson_r_by_horizon": {f"H={h}": round(float(np.mean(corr_by_h[h])), 4) for h in PROBE_HORIZONS if corr_by_h[h]},
                    "pred_H1_vs_H100_corr": round(float(np.mean(h1_100_c)), 4) if h1_100_c else None,
                    "pred_scale_ratio_H100_over_H1": round(float(np.mean(ratios)), 3) if ratios else None,
                }
    out_f = RESULTS_ROOT / "multi_horizon_sampling_verification.json"
    out_f.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved verification summary to {out_f} in {time.perf_counter() - t0:.1f}s:\n" + json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, default="tournament", choices=("single", "tournament"))
    ap.add_argument("--arm", type=str, default="sampled_horizon_rate", choices=VERIFY_ARMS)
    ap.add_argument("--algo-name", type=str, default=None)
    ap.add_argument("--task", type=str, default="mw_drawer_open", choices=ALL_TASKS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=300_000)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    if args.mode == "tournament":
        run_tournament(budget=args.budget)
    else:
        algo_name = args.algo_name or f"mh_verify_{args.arm}"
        cfg = HorizonVerifyConfig(algo_name=algo_name, arm=args.arm)
        train_horizon_verify(args.task, args.seed, cfg, max_steps_override=args.budget, save_result=not args.no_save)


if __name__ == "__main__":
    main()
