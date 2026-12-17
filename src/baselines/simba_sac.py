"""
SimBa-SAC Baseline (algo_name = "simba_sac").

Orthodox off-policy 1-step Bellman Actor-Critic with SimBa residual LayerNorm trunks:
  - Strictly Markovian observation input o_t standardized via online RunningMeanStd
  - SimBaTrunk(hidden_dim=256, num_blocks=2) for actor and twin Q-critics (Q1, Q2)
  - 1-step Bellman MSE target with Polyak target networks (tau=0.005, gamma=0.99)
  - Tanh-squashed Gaussian actor (log_std in [-10, 2])
  - Automatic entropy temperature tuning (target_entropy = -0.5 * act_dim)
  - Vectorized environment collection (num_envs=8) + GPU-resident replay buffer
    + CUDAGraph multi-step updates for high throughput on Blackwell GPUs.
"""
from __future__ import annotations

import argparse
import json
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

from src.common.building_blocks import RunningMeanStd, SimBaTrunk, set_global_seed
from src.envs.suite import ALL_TASKS, TASK_SPECS, make_env
from src.eval.protocol import RESULTS_ROOT, EvalActor, evaluate_policy, save_run_result

LOG_STD_MIN = -10.0
LOG_STD_MAX = 2.0


@dataclass(frozen=True)
class SimBaSACConfig:
    algo_name: str = "simba_sac"
    hidden_dim: int = 256
    num_blocks: int = 2
    gamma: float = 0.99
    tau: float = 0.005
    lr: float = 3e-4
    batch_size: int = 256
    warmup_steps: int = 5_000
    num_envs: int = 8
    grad_steps_per_iter: int = 8  # 8 grad steps per 8 env steps => UTD = 1.0
    target_entropy_scale: float = -0.5
    obs_clip: float = 10.0
    buffer_capacity: int = 500_000
    eval_episodes: int = 16
    use_cuda_graph: bool = True


class SimBaGaussianActor(nn.Module):
    """Tanh-squashed diagonal Gaussian policy over Markov observation o_t."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
    ):
        super().__init__()
        self.trunk = SimBaTrunk(
            in_dim=obs_dim,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            sphere_norm=False,
        )
        self.fc_mean = nn.Linear(hidden_dim, act_dim)
        self.fc_log_std = nn.Linear(hidden_dim, act_dim)
        nn.init.orthogonal_(self.fc_mean.weight, gain=0.01)
        nn.init.zeros_(self.fc_mean.bias)
        nn.init.orthogonal_(self.fc_log_std.weight, gain=0.01)
        nn.init.zeros_(self.fc_log_std.bias)

    def forward(self, obs_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs_norm)
        mean = self.fc_mean(h)
        log_std = torch.clamp(self.fc_log_std(h), LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, obs_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(obs_norm)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        u = mean + eps * std
        action = torch.tanh(u)
        # Numerically stable squashed Gaussian log-density:
        # log(1 - tanh^2(u)) = 2 * (log(2) - u - softplus(-2u))
        log_prob_u = -0.5 * (eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        log_prob = (log_prob_u - log_det_jac).sum(dim=-1)
        return action, log_prob, log_std

    @torch.no_grad()
    def act_deterministic(self, obs_norm: torch.Tensor) -> torch.Tensor:
        h = self.trunk(obs_norm)
        return torch.tanh(self.fc_mean(h))


class TwinSimBaCritic(nn.Module):
    """Independent twin 1-step Bellman MSE Q-networks with SimBa residual trunks."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
    ):
        super().__init__()
        in_dim = obs_dim + act_dim
        self.trunk1 = SimBaTrunk(in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.q1_head = nn.Linear(hidden_dim, 1)
        self.trunk2 = SimBaTrunk(in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.q2_head = nn.Linear(hidden_dim, 1)

        nn.init.orthogonal_(self.q1_head.weight, gain=1.0)
        nn.init.zeros_(self.q1_head.bias)
        nn.init.orthogonal_(self.q2_head.weight, gain=1.0)
        nn.init.zeros_(self.q2_head.bias)

    def forward(self, obs_norm: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xu = torch.cat([obs_norm, act], dim=-1)
        q1 = self.q1_head(self.trunk1(xu)).squeeze(-1)
        q2 = self.q2_head(self.trunk2(xu)).squeeze(-1)
        return q1, q2


class GPUReplayBuffer:
    """Pre-allocated GPU ring buffer storing raw transitions (normalized on-the-fly)."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.obs = torch.empty((self.capacity, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.empty((self.capacity, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.empty((self.capacity, act_dim), dtype=torch.float32, device=device)
        self.rew = torch.empty((self.capacity,), dtype=torch.float32, device=device)
        self.term = torch.empty((self.capacity,), dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0
        # Static device scalars for CUDAGraph-safe uniform index generation
        self.size_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self.max_idx_gpu = torch.zeros((), dtype=torch.long, device=device)

    def add_batch(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        next_obs: np.ndarray,
        term: np.ndarray,
    ) -> None:
        n = obs.shape[0]
        end = self.ptr + n
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act, dtype=torch.float32, device=self.device)
        rew_t = torch.as_tensor(rew, dtype=torch.float32, device=self.device)
        nobs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
        term_t = torch.as_tensor(term, dtype=torch.float32, device=self.device)

        if end <= self.capacity:
            self.obs[self.ptr : end].copy_(obs_t)
            self.act[self.ptr : end].copy_(act_t)
            self.rew[self.ptr : end].copy_(rew_t)
            self.next_obs[self.ptr : end].copy_(nobs_t)
            self.term[self.ptr : end].copy_(term_t)
        else:
            first = self.capacity - self.ptr
            rem = n - first
            self.obs[self.ptr :].copy_(obs_t[:first])
            self.act[self.ptr :].copy_(act_t[:first])
            self.rew[self.ptr :].copy_(rew_t[:first])
            self.next_obs[self.ptr :].copy_(nobs_t[:first])
            self.term[self.ptr :].copy_(term_t[:first])
            self.obs[:rem].copy_(obs_t[first:])
            self.act[:rem].copy_(act_t[first:])
            self.rew[:rem].copy_(rew_t[first:])
            self.next_obs[:rem].copy_(nobs_t[first:])
            self.term[:rem].copy_(term_t[first:])

        self.ptr = end % self.capacity
        self.size = min(self.size + n, self.capacity)
        self.size_f64_gpu.fill_(float(self.size))
        self.max_idx_gpu.fill_(max(self.size - 1, 0))

    def sample_indices(self, batch_size: int) -> torch.Tensor:
        u = torch.rand((batch_size,), dtype=torch.float64, device=self.device)
        idx = (u * self.size_f64_gpu).long()
        return torch.minimum(idx, self.max_idx_gpu)


class SimBaSACEvalActor(EvalActor):
    """Stateless Markov evaluation wrapper using frozen RunningMeanStd."""

    def __init__(
        self,
        actor: SimBaGaussianActor,
        obs_rms: RunningMeanStd,
        device: torch.device,
    ):
        self.actor = actor
        self.obs_rms = obs_rms
        self.device = device

    def reset_episode(self) -> None:
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        norm_obs = self.obs_rms.normalize(obs)
        obs_t = torch.as_tensor(norm_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        act_t = self.actor.act_deterministic(obs_t).squeeze(0)
        return np.clip(act_t.cpu().numpy().astype(np.float32), -1.0, 1.0)


def _param_grad_norm(params) -> float:
    sq_sum = 0.0
    for p in params:
        if p.grad is not None:
            g = float(p.grad.detach().norm().item())
            sq_sum += g * g
    return math.sqrt(sq_sum)


def train_simba_sac(
    task_id: str,
    seed: int = 0,
    cfg: SimBaSACConfig = SimBaSACConfig(),
    max_steps_override: Optional[int] = None,
    save_result: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train SimBa-SAC on a single (task_id, seed) and evaluate on the canonical step grid."""
    if task_id not in TASK_SPECS:
        raise ValueError(f"Unknown task_id={task_id}. Expected one of {ALL_TASKS}")

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    set_global_seed(seed)

    spec = TASK_SPECS[task_id]
    budget_steps = int(max_steps_override) if max_steps_override is not None else int(spec.budget_steps)
    eval_interval = int(spec.eval_interval)
    num_envs = int(cfg.num_envs)
    assert budget_steps % num_envs == 0, f"budget_steps ({budget_steps}) must be divisible by num_envs ({num_envs})"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Instantiate synchronous per-seed training environments (strictly disjoint from eval seeds >= 100_000)
    envs = [make_env(task_id, seed=seed * 10_000 + i * 997) for i in range(num_envs)]
    obs_dim = int(envs[0].observation_space.shape[0])
    act_dim = int(envs[0].action_space.shape[0])
    target_entropy = float(cfg.target_entropy_scale * act_dim)

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    mean_gpu = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
    inv_std_gpu = torch.ones((obs_dim,), dtype=torch.float32, device=device)

    def sync_rms_to_gpu() -> None:
        mean_gpu.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32))
        inv_std_gpu.copy_(
            torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=device) + 1e-8)
        )

    actor = SimBaGaussianActor(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
    ).to(device)
    critic = TwinSimBaCritic(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
    ).to(device)
    critic_target = TwinSimBaCritic(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
    ).to(device)
    critic_target.load_state_dict(critic.state_dict())
    for p in critic_target.parameters():
        p.requires_grad_(False)

    log_alpha = nn.Parameter(torch.zeros((1,), dtype=torch.float32, device=device))

    use_graph = bool(cfg.use_cuda_graph and device.type == "cuda")
    critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.lr, capturable=use_graph)
    actor_alpha_opt = torch.optim.Adam([*actor.parameters(), log_alpha], lr=cfg.lr, capturable=use_graph)

    actor_params = tuple(actor.parameters())
    critic_params = tuple(critic.parameters())
    critic_targ_params = tuple(critic_target.parameters())

    buf_cap = max(min(int(cfg.buffer_capacity), budget_steps + num_envs), cfg.batch_size * 4)
    buffer = GPUReplayBuffer(capacity=buf_cap, obs_dim=obs_dim, act_dim=act_dim, device=device)

    # Metric buffers updated inside multi-step update
    diag_buf = torch.zeros((9,), dtype=torch.float32, device=device)
    # slots: [critic_loss, actor_loss, alpha, q_mean, q_std, td_abs_err, log_std_mean, c_gnorm, a_gnorm]

    def run_grad_updates(n_updates: int) -> None:
        for step_i in range(n_updates):
            idx = buffer.sample_indices(cfg.batch_size)
            o = torch.clamp((buffer.obs[idx] - mean_gpu) * inv_std_gpu, -cfg.obs_clip, cfg.obs_clip)
            no = torch.clamp((buffer.next_obs[idx] - mean_gpu) * inv_std_gpu, -cfg.obs_clip, cfg.obs_clip)
            a = buffer.act[idx]
            r = buffer.rew[idx]
            d = buffer.term[idx]

            critic_opt.zero_grad(set_to_none=False)
            with torch.no_grad():
                na, nlp, _ = actor.sample(no)
                tq1, tq2 = critic_target(no, na)
                alpha_val = log_alpha.exp()
                min_tq = torch.minimum(tq1, tq2) - alpha_val * nlp
                target_q = r + cfg.gamma * (1.0 - d) * min_tq

            q1, q2 = critic(o, a)
            critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
            critic_loss.backward()
            if step_i == n_updates - 1:
                with torch.no_grad():
                    c_gn = torch.linalg.vector_norm(
                        torch.stack([torch.linalg.vector_norm(p.grad.detach()) for p in critic_params])
                    )
            critic_opt.step()

            with torch.no_grad():
                torch._foreach_lerp_(critic_targ_params, critic_params, cfg.tau)

            actor_alpha_opt.zero_grad(set_to_none=False)
            pi_a, log_pi, log_std = actor.sample(o)
            pq1, pq2 = critic(o, pi_a)
            min_pq = torch.minimum(pq1, pq2)
            alpha_detached = log_alpha.exp().detach()
            actor_loss = (alpha_detached * log_pi - min_pq).mean()
            alpha_loss = -(log_alpha * (log_pi.detach() + target_entropy)).mean()
            (actor_loss + alpha_loss).backward()
            if step_i == n_updates - 1:
                with torch.no_grad():
                    a_gn = torch.linalg.vector_norm(
                        torch.stack([torch.linalg.vector_norm(p.grad.detach()) for p in actor_params])
                    )
            actor_alpha_opt.step()

            with torch.no_grad():
                log_alpha.clamp_(-15.0, 3.0)

        with torch.no_grad():
            diag_buf[0] = critic_loss.detach()
            diag_buf[1] = actor_loss.detach()
            diag_buf[2] = log_alpha.exp().detach().squeeze(0)
            diag_buf[3] = q1.detach().mean()
            diag_buf[4] = q1.detach().std()
            diag_buf[5] = (q1.detach() - target_q).abs().mean()
            diag_buf[6] = log_std.detach().mean()
            diag_buf[7] = c_gn
            diag_buf[8] = a_gn

    update_graph: Optional[torch.cuda.CUDAGraph] = None

    def capture_cuda_graph() -> torch.cuda.CUDAGraph:
        # Allocate grad buffers explicitly before warmup/capture
        for p in critic.parameters():
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        for p in actor.parameters():
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        if log_alpha.grad is None:
            log_alpha.grad = torch.zeros_like(log_alpha)

        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(2):
                run_grad_updates(cfg.grad_steps_per_iter)
        torch.cuda.current_stream().wait_stream(side_stream)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run_grad_updates(cfg.grad_steps_per_iter)
        return g

    # Reset environments
    obs = np.stack([e.reset(seed=seed * 10_000 + i * 997)[0] for i, e in enumerate(envs)], axis=0)
    obs_rms.update(obs)
    sync_rms_to_gpu()

    eval_actor = SimBaSACEvalActor(actor=actor, obs_rms=obs_rms, device=device)
    t_start = time.perf_counter()
    checkpoints: List[Dict[str, Any]] = []

    # Step 0 evaluation checkpoint
    eval0 = evaluate_policy(task_id, eval_actor, num_episodes=cfg.eval_episodes)
    ckpt0: Dict[str, Any] = {
        "step": 0,
        "wall_time_sec": float(time.perf_counter() - t_start),
        **eval0,
    }
    checkpoints.append(ckpt0)
    if verbose:
        print(
            f"[simba_sac | {task_id} | seed={seed}] step=0/{budget_steps} "
            f"IQM={eval0['iqm_return']:.2f} Mean={eval0['mean_return']:.2f} "
            f"t={ckpt0['wall_time_sec']:.1f}s",
            flush=True,
        )

    env_steps = 0
    total_grad_steps = 0
    next_obs_buf = np.empty_like(obs)
    rew_buf = np.empty((num_envs,), dtype=np.float32)
    term_buf = np.empty((num_envs,), dtype=np.float32)
    rng = np.random.default_rng(seed * 7919 + 17)

    ep_returns_recent: List[float] = []
    running_ep_ret = np.zeros((num_envs,), dtype=np.float64)
    nan_detected = False

    while env_steps < budget_steps:
        if env_steps < cfg.warmup_steps:
            actions = rng.uniform(-1.0, 1.0, size=(num_envs, act_dim)).astype(np.float32)
        else:
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                obs_norm_t = torch.clamp((obs_t - mean_gpu) * inv_std_gpu, -cfg.obs_clip, cfg.obs_clip)
                act_t, _, _ = actor.sample(obs_norm_t)
                actions = act_t.cpu().numpy().astype(np.float32)

        obs_for_rms: List[np.ndarray] = []
        next_loop_obs = obs.copy()
        for i, env in enumerate(envs):
            no, r, term, trunc, _ = env.step(actions[i])
            next_obs_buf[i] = no
            rew_buf[i] = float(r)
            term_buf[i] = 1.0 if term else 0.0
            obs_for_rms.append(no)
            running_ep_ret[i] += float(r)
            if term or trunc:
                ep_returns_recent.append(float(running_ep_ret[i]))
                if len(ep_returns_recent) > 50:
                    ep_returns_recent.pop(0)
                running_ep_ret[i] = 0.0
                reset_o, _ = env.reset()
                next_loop_obs[i] = reset_o
                obs_for_rms.append(reset_o)
            else:
                next_loop_obs[i] = no

        buffer.add_batch(obs, actions, rew_buf, next_obs_buf, term_buf)
        obs_rms.update(np.stack(obs_for_rms, axis=0))
        sync_rms_to_gpu()
        obs = next_loop_obs
        env_steps += num_envs

        if env_steps >= cfg.warmup_steps and buffer.size >= cfg.batch_size:
            if use_graph:
                if update_graph is None:
                    update_graph = capture_cuda_graph()
                    # Warmup + capture already performed 3 * grad_steps_per_iter updates; count one nominal iter
                else:
                    update_graph.replay()
            else:
                run_grad_updates(cfg.grad_steps_per_iter)
            total_grad_steps += cfg.grad_steps_per_iter

        if (env_steps % eval_interval == 0) or (env_steps == budget_steps):
            diag_cpu = diag_buf.detach().cpu().numpy()
            if not np.all(np.isfinite(diag_cpu)):
                nan_detected = True
                raise FloatingPointError(
                    f"NaN/Inf detected in SimBa-SAC learner diagnostics at step {env_steps}: {diag_cpu}"
                )
            c_gnorm = float(diag_cpu[7])
            a_gnorm = float(diag_cpu[8])

            ev = evaluate_policy(task_id, eval_actor, num_episodes=cfg.eval_episodes)
            elapsed = float(time.perf_counter() - t_start)
            sps = float(env_steps / max(elapsed, 1e-6))
            ckpt: Dict[str, Any] = {
                "step": int(env_steps),
                "wall_time_sec": elapsed,
                "sps": sps,
                "grad_steps": int(total_grad_steps),
                "critic_loss": float(diag_cpu[0]),
                "actor_loss": float(diag_cpu[1]),
                "alpha": float(diag_cpu[2]),
                "q_mean": float(diag_cpu[3]),
                "q_std": float(diag_cpu[4]),
                "td_abs_err": float(diag_cpu[5]),
                "policy_log_std": float(diag_cpu[6]),
                "critic_grad_norm": float(c_gnorm),
                "actor_grad_norm": float(a_gnorm),
                **ev,
            }
            checkpoints.append(ckpt)
            if verbose:
                succ_str = f" Succ={ev['success_rate']:.2%}" if "success_rate" in ev else ""
                print(
                    f"[simba_sac | {task_id} | seed={seed}] step={env_steps}/{budget_steps} "
                    f"IQM={ev['iqm_return']:.2f} Mean={ev['mean_return']:.2f}±{ev['std_return']:.1f}{succ_str} | "
                    f"Q={diag_cpu[3]:.1f} |TD|={diag_cpu[5]:.2f} alpha={diag_cpu[2]:.3f} "
                    f"log_std={diag_cpu[6]:.2f} gnorm=({c_gnorm:.2f},{a_gnorm:.2f}) "
                    f"SPS={sps:.0f} t={elapsed:.1f}s",
                    flush=True,
                )
            if save_result and max_steps_override is None:
                save_run_result(
                    algo_name=cfg.algo_name,
                    task_id=task_id,
                    seed=seed,
                    checkpoints=checkpoints,
                    config={
                        **asdict(cfg),
                        "effective_utd": float(cfg.grad_steps_per_iter) / float(cfg.num_envs),
                        "obs_dim": obs_dim,
                        "act_dim": act_dim,
                        "target_entropy": target_entropy,
                    },
                    extra_metrics={
                        "total_grad_steps": int(total_grad_steps),
                        "nan_detected": nan_detected,
                        "final_sps": sps,
                        "final_q_mean": float(diag_cpu[3]),
                        "final_td_abs_err": float(diag_cpu[5]),
                        "final_alpha": float(diag_cpu[2]),
                        "final_policy_log_std": float(diag_cpu[6]),
                    },
                    results_root=results_root,
                )

    for e in envs:
        e.close()

    total_wall = float(time.perf_counter() - t_start)
    out_path = None
    if save_result:
        out_path = save_run_result(
            algo_name=cfg.algo_name,
            task_id=task_id,
            seed=seed,
            checkpoints=checkpoints,
            config={
                **asdict(cfg),
                "effective_utd": float(cfg.grad_steps_per_iter) / float(cfg.num_envs),
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "target_entropy": target_entropy,
            },
            extra_metrics={
                "total_grad_steps": int(total_grad_steps),
                "nan_detected": nan_detected,
                "final_sps": float(budget_steps / max(total_wall, 1e-6)),
                "final_q_mean": float(checkpoints[-1].get("q_mean", 0.0)),
                "final_td_abs_err": float(checkpoints[-1].get("td_abs_err", 0.0)),
                "final_alpha": float(checkpoints[-1].get("alpha", 0.0)),
                "final_policy_log_std": float(checkpoints[-1].get("policy_log_std", 0.0)),
            },
            results_root=results_root,
        )

    return {
        "task_id": task_id,
        "seed": seed,
        "wall_time_sec": total_wall,
        "out_path": str(out_path) if out_path else None,
        "final_checkpoint": checkpoints[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SimBa-SAC baseline.")
    parser.add_argument("--task_id", type=str, required=True, help="Task ID in TASK_SPECS or 'all'")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="Seeds to run sequentially in this worker")
    parser.add_argument("--grad_steps_per_iter", type=int, default=8, help="Grad steps per 8 env steps (8=>UTD 1.0, 4=>UTD 0.5)")
    parser.add_argument("--max_steps", type=int, default=None, help="Optional step override ONLY for smoke tests")
    parser.add_argument("--no_save", action="store_true", help="Do not write JSON result file")
    parser.add_argument("--no_cuda_graph", action="store_true", help="Disable CUDAGraph capture")
    parser.add_argument("--results_root", type=str, default=str(RESULTS_ROOT))
    args = parser.parse_args()

    cfg = SimBaSACConfig(
        grad_steps_per_iter=int(args.grad_steps_per_iter),
        use_cuda_graph=not args.no_cuda_graph,
    )
    tasks = ALL_TASKS if args.task_id == "all" else [args.task_id]
    save_flag = (not args.no_save) and (args.max_steps is None)

    for tid in tasks:
        for s in args.seeds:
            train_simba_sac(
                task_id=tid,
                seed=int(s),
                cfg=cfg,
                max_steps_override=args.max_steps,
                save_result=save_flag,
                results_root=Path(args.results_root),
                verbose=True,
            )


if __name__ == "__main__":
    main()
