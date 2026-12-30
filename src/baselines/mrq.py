"""
MR.Q Baseline (`algo_name="mrq"`, Fujimoto et al., ICLR 2025: "Towards General-Purpose Model-Free RL").

Faithful single-hyperparameter-set, CUDAGraph-capturable, GPU-vectorized implementation of MR.Q:
  1. Detached Model-Based Representation Without Planning:
       - State encoder `z_s = f(norm_o_t)` projected onto fixed-radius hypersphere `sqrt(d_zs) * S^{d_zs - 1}`.
       - State-action encoder `z_sa = g(z_s, a)` trained SOLELY by `H = 5`-step unrolled latent dynamics MSE
         against target encoder `f_targ(norm_o_{t+k+1})`, two-hot symlog reward cross-entropy (`65` bins),
         and terminal-flag binary cross-entropy (`0` critic or actor gradient into `f` or `g`!).
  2. Uncorrected `n = 3`-Step TD3 Twin Critics with Dynamic Target Reward Scaling:
       - `G_t^(3) = sum_{k=0}^2 gamma^k r_{t+k} + gamma^3 * min(Q1_targ, Q2_targ) * sigma_targ`,
         normalized by target reward scale `sigma_targ` (`SmoothL1` / Huber loss) for 5-order-of-magnitude scale invariance.
  3. Deterministic Policy with Pre-Activation Regularization & Target Policy Smoothing:
       - `pi(z_s.detach()) = tanh(u)`, `L_pi = -Q_mean(g_targ(z_s.detach(), pi(z_s.detach()))) + 1e-4 * u^2`.
  4. Single Fixed Configuration Across All Tasks (`UTD = 0.50`, `batch_size = 512`, `H = 5`, `n = 3`).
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

from src.common.building_blocks import RunningMeanStd, set_global_seed
from src.envs import suite
from src.eval.protocol import RESULTS_ROOT, EvalActor, evaluate_policy, save_run_result
from src.paradigms.amhc_control import ExactSymExpCategorical, sphere_norm_fixed


@dataclass(frozen=True)
class MRQConfig:
    algo_name: str = "mrq"
    zs_dim: int = 512
    zsa_dim: int = 512
    hidden_dim: int = 512
    enc_horizon: int = 5
    n_step: int = 3
    gamma: float = 0.99

    batch_size: int = 512
    utd: float = 0.50
    num_envs: int = 16
    collect_steps_per_env: int = 2
    warmup_steps: int = 4_000

    enc_lr: float = 1e-4
    critic_lr: float = 3e-4
    actor_lr: float = 3e-4
    weight_decay: float = 1e-4
    max_grad_norm: float = 10.0
    target_update_freq: int = 250

    expl_noise: float = 0.20
    policy_noise: float = 0.20
    noise_clip: float = 0.30
    pre_act_weight: float = 1e-4

    num_rew_bins: int = 65
    rew_symlog_max: float = 10.0
    obs_clip: float = 10.0
    eval_episodes: int = 16
    use_cuda_graph: bool = True


class MRQEncoder(nn.Module):
    """MR.Q state encoder `f(o) -> z_s` and state-action dynamics/reward/done encoder `g(z_s, a) -> z_sa`."""

    def __init__(self, obs_dim: int, act_dim: int, zs_dim: int = 512, zsa_dim: int = 512, hidden_dim: int = 512, num_rew_bins: int = 65):
        super().__init__()
        self.zs_dim = int(zs_dim)
        self.zs_radius = math.sqrt(float(zs_dim))
        self.f_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, zs_dim),
        )
        self.g_net = nn.Sequential(
            nn.Linear(zs_dim + act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, zsa_dim),
            nn.LayerNorm(zsa_dim),
            nn.ELU(),
        )
        self.dyn_head = nn.Linear(zsa_dim, zs_dim)
        self.rew_head = nn.Linear(zsa_dim, num_rew_bins)
        self.done_head = nn.Linear(zsa_dim, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.dyn_head.weight, gain=0.1)
        nn.init.orthogonal_(self.rew_head.weight, gain=0.01)
        nn.init.orthogonal_(self.done_head.weight, gain=0.1)

    def zs(self, norm_obs: torch.Tensor) -> torch.Tensor:
        return sphere_norm_fixed(self.f_net(norm_obs), self.zs_radius)

    def zsa(self, zs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.g_net(torch.cat([zs, act], dim=-1))

    def step_model(self, zs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zsa = self.zsa(zs, act)
        zs_next = sphere_norm_fixed(zs + self.dyn_head(zsa), self.zs_radius)
        rew_logits = self.rew_head(zsa)
        done_logit = self.done_head(zsa).squeeze(-1)
        return zsa, zs_next, rew_logits, done_logit


class MRQTwinCritic(nn.Module):
    """Twin MLP Q-critics operating strictly on `z_sa`."""

    def __init__(self, zsa_dim: int = 512, hidden_dim: int = 512):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(zsa_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(zsa_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.q1[-1].weight, gain=0.01)  # type: ignore[arg-type]
        nn.init.orthogonal_(self.q2[-1].weight, gain=0.01)  # type: ignore[arg-type]

    def forward(self, zsa: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.q1(zsa).squeeze(-1), self.q2(zsa).squeeze(-1)


class MRQPolicy(nn.Module):
    """Deterministic TD3 policy `pi(z_s) = tanh(u)` returning `(action, pre_tanh_u)`."""

    def __init__(self, zs_dim: int = 512, act_dim: int = 6, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(zs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, act_dim),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)  # type: ignore[arg-type]

    def forward(self, zs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u = self.net(zs)
        return torch.tanh(u), u


class _MRQSeqBuffer:
    """Contiguous GPU per-env trajectory buffer supporting exact episode-safe `K`-step rollouts (`K = max(H, n)`)."""

    def __init__(self, num_envs: int, cap_per_env: int, obs_dim: int, act_dim: int, device: torch.device):
        self.N = int(num_envs)
        self.C = int(cap_per_env)
        self.device = device
        self.obs = torch.zeros((self.N, self.C, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((self.N, self.C, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((self.N, self.C, act_dim), dtype=torch.float32, device=device)
        self.rew = torch.zeros((self.N, self.C), dtype=torch.float32, device=device)
        self.term = torch.zeros((self.N, self.C), dtype=torch.float32, device=device)
        self.ep_end = torch.full((self.N, self.C), self.C - 1, dtype=torch.long, device=device)
        self.cur_ep_start = np.zeros((self.N,), dtype=np.int64)
        self.ptr = 0
        self.ptr_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.max_ptr_gpu = torch.zeros((), dtype=torch.long, device=device)

    @torch.no_grad()
    def add_step(self, obs_np: np.ndarray, act_np: np.ndarray, rew_np: np.ndarray, nobs_np: np.ndarray, term_np: np.ndarray, done_np: np.ndarray) -> None:
        t = self.ptr
        self.obs[:, t].copy_(torch.as_tensor(obs_np, dtype=torch.float32, device=self.device))
        self.act[:, t].copy_(torch.as_tensor(act_np, dtype=torch.float32, device=self.device))
        self.rew[:, t].copy_(torch.as_tensor(rew_np, dtype=torch.float32, device=self.device))
        self.next_obs[:, t].copy_(torch.as_tensor(nobs_np, dtype=torch.float32, device=self.device))
        self.term[:, t].copy_(torch.as_tensor(term_np, dtype=torch.float32, device=self.device))
        self.ep_end[:, t].fill_(self.C - 1)
        for e in range(self.N):
            if done_np[e]:
                s0 = int(self.cur_ep_start[e])
                self.ep_end[e, s0 : t + 1].fill_(t)
                self.cur_ep_start[e] = t + 1
        self.ptr += 1
        self.ptr_f64_gpu.fill_(float(self.ptr))
        self.max_ptr_gpu.fill_(max(0, self.ptr - 1))

    def sample_k_slice(self, batch_size: int, K: int, offs_k: torch.Tensor) -> Dict[str, torch.Tensor]:
        env_idx = torch.clamp((torch.rand((batch_size,), dtype=torch.float64, device=self.device) * float(self.N)).long(), 0, self.N - 1)
        t0 = torch.minimum((torch.rand((batch_size,), dtype=torch.float64, device=self.device) * self.ptr_f64_gpu).long(), self.max_ptr_gpu)
        e_lim = torch.minimum(self.ep_end[env_idx, t0], self.max_ptr_gpu)
        q_raw = t0[:, None] + offs_k[None, :]
        valid = (q_raw <= e_lim[:, None]).float()
        q = torch.minimum(q_raw, e_lim[:, None])
        return {
            "o0": self.obs[env_idx, t0],
            "nobs": self.next_obs[env_idx[:, None], q],
            "act": self.act[env_idx[:, None], q],
            "rew": torch.where(valid > 0.5, self.rew[env_idx[:, None], q], 0.0),
            "term": torch.where(valid > 0.5, self.term[env_idx[:, None], q], 0.0),
            "valid": valid,
        }


class MRQEvalActor(EvalActor):
    def __init__(self, encoder: MRQEncoder, policy: MRQPolicy, obs_rms: RunningMeanStd):
        self.enc = copy.deepcopy(encoder).to("cpu").eval()
        self.pol = copy.deepcopy(policy).to("cpu").eval()
        self.obs_mean = obs_rms.mean.astype(np.float32).copy()
        self.obs_inv_std = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
        self.clip = float(obs_rms.clip)

    def reset_episode(self) -> None:
        pass

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        no = np.clip((np.asarray(obs, dtype=np.float32) - self.obs_mean) * self.obs_inv_std, -self.clip, self.clip)
        zs = self.enc.zs(torch.from_numpy(no).unsqueeze(0))
        a, _ = self.pol(zs)
        return np.clip(a.squeeze(0).numpy().astype(np.float32), -1.0, 1.0)


def train_mrq(
    task_id: str,
    seed: int = 0,
    cfg: MRQConfig = MRQConfig(),
    budget_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_results: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
    batch_env: Optional[Any] = None,
) -> Dict[str, Any]:
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    set_global_seed(seed)

    spec = suite.TASK_SPECS[task_id]
    budget_steps = int(budget_override) if budget_override is not None else int(spec.budget_steps)
    eval_interval = int(eval_interval_override) if eval_interval_override is not None else int(spec.eval_interval)
    num_envs = int(cfg.num_envs)
    env_steps_per_cycle = num_envs * int(cfg.collect_steps_per_env)
    grad_steps_per_cycle = max(1, int(round(float(env_steps_per_cycle) * float(cfg.utd))))
    actual_utd = float(grad_steps_per_cycle) / float(env_steps_per_cycle)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph = bool(cfg.use_cuda_graph and device.type == "cuda")
    use_fe = device.type == "cuda"

    if batch_env is not None:
        envs: List[Any] = []
        obs_dim, act_dim = int(batch_env.obs_dim), int(batch_env.act_dim)
    else:
        envs = [suite.make_env(task_id, seed=seed * 10_000 + 1 + i * 997) for i in range(num_envs)]
        obs_dim = int(envs[0].observation_space.shape[0])
        act_dim = int(envs[0].action_space.shape[0])

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    mean_gpu = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
    inv_std_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)

    def sync_rms() -> None:
        mean_gpu.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=device))
        inv_std_gpu.copy_(torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=device) + 1e-8))

    def norm_o(x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - mean_gpu) * inv_std_gpu, -cfg.obs_clip, cfg.obs_clip)

    rew_dist = ExactSymExpCategorical(cfg.num_rew_bins, -cfg.rew_symlog_max, cfg.rew_symlog_max, 0.0, atom_scale=1.0).to(device)
    encoder = MRQEncoder(obs_dim, act_dim, cfg.zs_dim, cfg.zsa_dim, cfg.hidden_dim, cfg.num_rew_bins).to(device)
    enc_targ = copy.deepcopy(encoder).to(device).requires_grad_(False)
    critic = MRQTwinCritic(cfg.zsa_dim, cfg.hidden_dim).to(device)
    critic_targ = copy.deepcopy(critic).to(device).requires_grad_(False)
    policy = MRQPolicy(cfg.zs_dim, act_dim, cfg.hidden_dim).to(device)
    policy_targ = copy.deepcopy(policy).to(device).requires_grad_(False)

    enc_params = list(encoder.parameters())
    crit_params = list(critic.parameters())
    pol_params = list(policy.parameters())
    enc_opt = torch.optim.AdamW(enc_params, lr=cfg.enc_lr, weight_decay=cfg.weight_decay, capturable=use_graph, foreach=use_fe)
    crit_opt = torch.optim.AdamW(crit_params, lr=cfg.critic_lr, weight_decay=cfg.weight_decay, capturable=use_graph, foreach=use_fe)
    pol_opt = torch.optim.AdamW(pol_params, lr=cfg.actor_lr, weight_decay=cfg.weight_decay, capturable=use_graph, foreach=use_fe)

    cap_per_env = (budget_steps // num_envs) + 512
    buffer = _MRQSeqBuffer(num_envs, cap_per_env, obs_dim, act_dim, device)
    K_max = max(int(cfg.enc_horizon), int(cfg.n_step))
    offs_k = torch.arange(0, K_max, dtype=torch.long, device=device)
    gammas_n = torch.tensor([cfg.gamma ** k for k in range(cfg.n_step)], dtype=torch.float32, device=device)

    # Dynamic MR.Q reward scale (running scale synced into target scale every target_update_freq steps)
    r_scale_live = torch.tensor(1.0, dtype=torch.float32, device=device)
    r_scale_targ = torch.tensor(1.0, dtype=torch.float32, device=device)
    r_scale_prev = torch.tensor(1.0, dtype=torch.float32, device=device)
    gamma_t = torch.tensor(float(cfg.gamma), dtype=torch.float32, device=device)
    batch_rows = torch.arange(cfg.batch_size, dtype=torch.long, device=device)
    diag_buf = torch.zeros((5,), dtype=torch.float32, device=device)

    enc_p_t, enc_tp_t = tuple(encoder.parameters()), tuple(enc_targ.parameters())
    crit_p_t, crit_tp_t = tuple(critic.parameters()), tuple(critic_targ.parameters())
    pol_p_t, pol_tp_t = tuple(policy.parameters()), tuple(policy_targ.parameters())

    def _single_grad_step() -> None:
        b = buffer.sample_k_slice(cfg.batch_size, K_max, offs_k)
        o0 = norm_o(b["o0"])
        nobs = norm_o(b["nobs"])
        act_seq = b["act"]
        rew_seq = b["rew"]
        term_seq = b["term"]
        val_seq = b["valid"]

        # 1. Encoder H=5 predictive update (0 critic/actor grad!)
        with torch.no_grad():
            zs_fut_targ = enc_targ.zs(nobs[:, : cfg.enc_horizon])
            r_abs_mean = rew_seq[:, 0].abs().mean()
            r_scale_live.copy_(torch.clamp(0.99 * r_scale_live + 0.01 * torch.clamp(r_abs_mean, min=0.01), min=0.01))

        zs_cur = encoder.zs(o0)
        alive = torch.ones((cfg.batch_size,), dtype=torch.float32, device=device)
        dyn_loss = torch.zeros((), dtype=torch.float32, device=device)
        rew_loss = torch.zeros((), dtype=torch.float32, device=device)
        done_loss = torch.zeros((), dtype=torch.float32, device=device)
        for k in range(cfg.enc_horizon):
            mk = val_seq[:, k] * alive
            msum = mk.sum() + 1e-6
            _, zs_next_pred, r_log, d_log = encoder.step_model(zs_cur, act_seq[:, k])
            nt_k = mk * (1.0 - term_seq[:, k])
            dyn_loss = dyn_loss + ((zs_next_pred - zs_fut_targ[:, k]).pow(2).mean(dim=-1) * nt_k).sum() / (nt_k.sum() + 1e-6)
            ce_r = -torch.sum(rew_dist.encode(rew_seq[:, k]) * F.log_softmax(r_log, dim=-1), dim=-1)
            rew_loss = rew_loss + (ce_r * mk).sum() / msum
            bce_d = F.binary_cross_entropy_with_logits(d_log, term_seq[:, k], reduction="none")
            done_loss = done_loss + (bce_d * mk).sum() / msum
            zs_cur = zs_next_pred
            alive = alive * (1.0 - term_seq[:, k]) * val_seq[:, k]

        enc_loss = (dyn_loss + rew_loss + 0.1 * done_loss) / float(cfg.enc_horizon)
        enc_opt.zero_grad(set_to_none=False)
        enc_loss.backward()
        nn.utils.clip_grad_norm_(enc_params, cfg.max_grad_norm, foreach=use_fe)
        enc_opt.step()

        # 2. Critic n=3-step TD3 update on detached (zs, zsa) with exact time-limit truncation bootstrapping
        with torch.no_grad():
            n = cfg.n_step
            alive_n = torch.ones((cfg.batch_size,), dtype=torch.float32, device=device)
            n_valid = torch.zeros((cfg.batch_size,), dtype=torch.long, device=device)
            g_rew = torch.zeros((cfg.batch_size,), dtype=torch.float32, device=device)
            for k in range(n):
                mk_n = val_seq[:, k] * alive_n
                g_rew = g_rew + (gammas_n[k] * mk_n) * rew_seq[:, k]
                n_valid = n_valid + (mk_n > 0.5).long()
                alive_n = torch.where(val_seq[:, k] > 0.5, alive_n * (1.0 - term_seq[:, k]), alive_n)
            boot_idx = torch.clamp(n_valid - 1, min=0, max=n - 1)
            o_boot = nobs[batch_rows, boot_idx]
            zs_boot = enc_targ.zs(o_boot)
            a_boot, _ = policy_targ(zs_boot)
            noise = torch.clamp(torch.randn_like(a_boot) * cfg.policy_noise, -cfg.noise_clip, cfg.noise_clip)
            a_boot_noisy = torch.clamp(a_boot + noise, -1.0, 1.0)
            zsa_boot = enc_targ.zsa(zs_boot, a_boot_noisy)
            tq1, tq2 = critic_targ(zsa_boot)
            v_boot = torch.minimum(tq1, tq2) * r_scale_prev
            disc_boot = torch.pow(gamma_t, n_valid.float()) * alive_n
            q_tgt_norm = (g_rew + disc_boot * v_boot) / r_scale_targ

            zs0_det = encoder.zs(o0)
            zsa0_det = encoder.zsa(zs0_det, act_seq[:, 0])

        q1, q2 = critic(zsa0_det)
        crit_loss = F.smooth_l1_loss(q1, q_tgt_norm) + F.smooth_l1_loss(q2, q_tgt_norm)
        crit_opt.zero_grad(set_to_none=False)
        crit_loss.backward()
        nn.utils.clip_grad_norm_(crit_params, cfg.max_grad_norm, foreach=use_fe)
        crit_opt.step()

        # 3. Deterministic policy update on frozen live encoder.zsa(zs0_det, pi_a) (0 grad into encoder!)
        for p in crit_params + enc_params:
            p.requires_grad_(False)
        pi_a, pre_u = policy(zs0_det)
        zsa_pi = encoder.zsa(zs0_det, pi_a)
        pq1, pq2 = critic(zsa_pi)
        pol_loss = -(0.5 * (pq1 + pq2)).mean() + cfg.pre_act_weight * pre_u.pow(2).mean()
        pol_opt.zero_grad(set_to_none=False)
        pol_loss.backward()
        nn.utils.clip_grad_norm_(pol_params, cfg.max_grad_norm, foreach=use_fe)
        pol_opt.step()
        for p in crit_params + enc_params:
            p.requires_grad_(True)

        with torch.no_grad():
            diag_buf[0] = enc_loss.detach()
            diag_buf[1] = crit_loss.detach()
            diag_buf[2] = (0.5 * (q1.detach() + q2.detach()) * r_scale_targ).mean()
            diag_buf[3] = r_scale_targ

    @torch.no_grad()
    def _sync_targets() -> None:
        r_scale_prev.copy_(r_scale_targ)
        r_scale_targ.copy_(torch.maximum(r_scale_targ, r_scale_live))
        if use_fe:
            torch._foreach_copy_(enc_tp_t, enc_p_t)
            torch._foreach_copy_(crit_tp_t, crit_p_t)
            torch._foreach_copy_(pol_tp_t, pol_p_t)
        else:
            for tp, op in zip(enc_tp_t + crit_tp_t + pol_tp_t, enc_p_t + crit_p_t + pol_p_t):
                tp.copy_(op)

    step_graph: Optional[torch.cuda.CUDAGraph] = None

    def _run_grad_steps(n_steps: int, cur_updates: int) -> int:
        nonlocal step_graph
        if use_graph and step_graph is None:
            for p in enc_params + crit_params + pol_params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    _single_grad_step()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _single_grad_step()
            step_graph = g

        for _ in range(n_steps):
            if step_graph is not None:
                step_graph.replay()
            else:
                _single_grad_step()
            cur_updates += 1
            if cur_updates % int(cfg.target_update_freq) == 0:
                _sync_targets()
        return cur_updates

    if batch_env is not None:
        obs = batch_env.reset(seed=seed * 10_000 + 1).astype(np.float32)
    else:
        obs = np.stack([e.reset(seed=seed * 10_000 + 1 + i * 997)[0] for i, e in enumerate(envs)], axis=0).astype(np.float32)
    obs_rms.update(obs)
    sync_rms()

    t_start = time.perf_counter()
    ev0 = evaluate_policy(task_id, MRQEvalActor(encoder, policy, obs_rms), num_episodes=cfg.eval_episodes)
    checkpoints: List[Dict[str, Any]] = [{"step": 0, "wall_time_sec": round(time.perf_counter() - t_start, 2), **ev0}]
    if verbose:
        print(f"[{cfg.algo_name} | {task_id} | s{seed}] step=0/{budget_steps} IQM={ev0['iqm_return']:.2f}", flush=True)

    eff_warmup = min(int(cfg.warmup_steps), max(256, budget_steps // 3))
    env_steps = 0
    next_eval = eval_interval
    total_updates = 0
    rng = np.random.default_rng(seed * 7919 + 17)

    while env_steps < budget_steps:
        chunk = min(int(cfg.collect_steps_per_env), max(1, (budget_steps - env_steps) // num_envs))
        for _ in range(chunk):
            if env_steps < eff_warmup:
                acts = rng.uniform(-1.0, 1.0, size=(num_envs, act_dim)).astype(np.float32)
            else:
                with torch.no_grad():
                    no_t = norm_o(torch.as_tensor(obs, dtype=torch.float32, device=device))
                    a_det, _ = policy(encoder.zs(no_t))
                    acts = np.clip(
                        a_det.cpu().numpy() + rng.normal(0.0, cfg.expl_noise, size=(num_envs, act_dim)),
                        -1.0,
                        1.0,
                    ).astype(np.float32)

            if batch_env is not None:
                nobs_np, robs_np, rew_np, term_np, done_np = batch_env.step(acts)
            else:
                nobs_l, robs_l, rew_l, term_l, done_l = [], [], [], [], []
                for i, e in enumerate(envs):
                    no_i, r_i, term_i, trunc_i, _ = e.step(acts[i])
                    d_i = bool(term_i or trunc_i)
                    nobs_l.append(no_i)
                    rew_l.append(float(r_i))
                    term_l.append(1.0 if term_i else 0.0)
                    done_l.append(d_i)
                    robs_l.append(e.reset()[0] if d_i else no_i)
                nobs_np = np.stack(nobs_l).astype(np.float32)
                robs_np = np.stack(robs_l).astype(np.float32)
                rew_np = np.asarray(rew_l, dtype=np.float32)
                term_np = np.asarray(term_l, dtype=np.float32)
                done_np = np.asarray(done_l, dtype=bool)

            buffer.add_step(obs, acts, rew_np, nobs_np, term_np, done_np)
            obs = robs_np
            obs_rms.update(robs_np)
            sync_rms()
            env_steps += num_envs

        if env_steps >= eff_warmup and buffer.ptr >= K_max + 2:
            total_updates = _run_grad_steps(grad_steps_per_cycle, total_updates)

        while next_eval <= budget_steps and env_steps >= next_eval:
            d_cpu = diag_buf.detach().cpu().numpy()
            ev = evaluate_policy(task_id, MRQEvalActor(encoder, policy, obs_rms), num_episodes=cfg.eval_episodes)
            elapsed = round(time.perf_counter() - t_start, 2)
            ck = {
                "step": int(next_eval),
                "wall_time_sec": elapsed,
                "enc_loss": round(float(d_cpu[0]), 4),
                "critic_loss": round(float(d_cpu[1]), 4),
                "q_mean": round(float(d_cpu[2]), 2),
                "r_scale": round(float(d_cpu[3]), 3),
                **ev,
            }
            checkpoints.append(ck)
            if verbose:
                succ_s = f" Succ={ev['success_rate']*100:5.1f}%" if "success_rate" in ev else ""
                print(
                    f"[{cfg.algo_name} | {task_id:24s} | s{seed}] step={next_eval:7d}/{budget_steps} "
                    f"IQM={ev['iqm_return']:8.1f}{succ_s} Q={d_cpu[2]:6.1f} rSc={d_cpu[3]:.2f} t={elapsed:5.1f}s",
                    flush=True,
                )
            next_eval += eval_interval

    if batch_env is not None:
        batch_env.close()
    else:
        for e in envs:
            e.close()

    total_wall = round(time.perf_counter() - t_start, 2)
    extra = {
        "actual_utd": actual_utd,
        "total_grad_updates": total_updates,
        "final_sps": round(float(budget_steps / max(total_wall, 1e-6)), 1),
    }
    if save_results:
        out_p = save_run_result(
            algo_name=cfg.algo_name,
            task_id=task_id,
            seed=seed,
            checkpoints=checkpoints,
            config=asdict(cfg),
            extra_metrics=extra,
            results_root=results_root,
        )
        if verbose:
            print(f"[{cfg.algo_name} | {task_id} | s{seed}] Saved -> {out_p}", flush=True)
    return {"checkpoints": checkpoints, "extra_metrics": extra}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", type=str, default="mrq")
    ap.add_argument("--task", type=str, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-steps", type=int, default=None)
    ap.add_argument("--eval-interval", type=int, default=None)
    ap.add_argument("--results-root", type=str, default=str(RESULTS_ROOT))
    args = ap.parse_args()

    from src.eval.external_robotics_generalization import register_external_runtime_hooks

    register_external_runtime_hooks()
    train_mrq(
        task_id=args.task,
        seed=args.seed,
        cfg=MRQConfig(algo_name=args.algo),
        budget_override=args.budget_steps,
        eval_interval_override=args.eval_interval,
        results_root=Path(args.results_root),
    )
