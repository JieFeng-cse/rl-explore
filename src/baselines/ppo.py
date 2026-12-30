"""
SOTA Continuous-Control PPO + GAE Baseline (Markov `ppo_gae` & Causal-Window `ppo_hist8`).

Implements a single fixed continuous-control hyperparameter configuration across all 8 tasks
(T1-T8) without per-task tuning:
  - Separate Actor and Critic (256, 256) Tanh MLPs with orthogonal initialization
  - Tanh-squashed Gaussian policy mapped cleanly to [-1, 1] storing pre-squash samples
    (exact log-ratio without inverse-tanh numerical instability)
  - Online Welford RunningMeanStd observation normalization
  - Online discounted-return std reward scaling (without centering rewards)
  - Exact time-limit truncation value bootstrapping + episode-boundary GAE reset
  - Modes:
      * `ppo_gae`:    Orthodox pointwise Markov input o_t
      * `ppo_hist8`:  8-step causal interaction window (norm_obs_{t-7:t}, act_{t-7:t-1})
                      evaluated via CausalHistoryEvalAdapter
      * `ppo_gae_2m`: 2,000,000-step asymptotic ceiling check for pointwise PPO+GAE
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.building_blocks import (
    CausalHistoryEvalAdapter,
    RunningMeanStd,
    set_global_seed,
)
from src.envs.suite import ALL_TASKS, CORE_TASKS, TASK_SPECS, make_vec_env
from src.eval.protocol import (
    RESULTS_ROOT,
    EvalActor,
    FunctionEvalActor,
    evaluate_policy,
    save_run_result,
)


@dataclass(frozen=True)
class PPOConfig:
    num_envs: int = 16
    rollout_steps: int = 128  # batch_size = 16 * 128 = 2048
    minibatch_size: int = 256
    update_epochs: int = 10
    lr: float = 3e-4
    adam_eps: float = 1e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    hidden_dims: Tuple[int, int] = (256, 256)
    history_len: int = 8
    obs_clip: float = 10.0
    rew_clip: float = 10.0
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    eval_episodes: int = 16

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.rollout_steps


def _ortho_linear(in_features: int, out_features: int, gain: float = math.sqrt(2.0), bias: float = 0.0) -> nn.Linear:
    layer = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, bias)
    return layer


class PPOActorCritic(nn.Module):
    """Separate Actor-Critic Tanh MLP with numerically exact Tanh-squashed Gaussian policy."""

    def __init__(
        self,
        in_dim: int,
        act_dim: int,
        hidden_dims: Tuple[int, int] = (256, 256),
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
    ):
        super().__init__()
        h1, h2 = hidden_dims
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        self.critic = nn.Sequential(
            _ortho_linear(in_dim, h1, gain=math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_linear(h1, h2, gain=math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_linear(h2, 1, gain=1.0),
        )
        self.actor_mean = nn.Sequential(
            _ortho_linear(in_dim, h1, gain=math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_linear(h1, h2, gain=math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_linear(h2, act_dim, gain=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    @staticmethod
    def _squash_log_prob(normal: torch.distributions.Normal, pre_tanh_u: torch.Tensor) -> torch.Tensor:
        # Exact identity: log(1 - tanh^2(u)) = 2 * (log(2) - u - softplus(-2u))
        log_det_jac = 2.0 * (math.log(2.0) - pre_tanh_u - F.softplus(-2.0 * pre_tanh_u))
        return (normal.log_prob(pre_tanh_u) - log_det_jac).sum(dim=-1)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)

    def act_deterministic_torch(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor_mean(x))

    def sample_action_and_value(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(x)
        logstd = torch.clamp(self.actor_logstd, self.log_std_min, self.log_std_max).expand_as(mean)
        std = torch.exp(logstd)
        normal = torch.distributions.Normal(mean, std)
        pre_tanh_u = normal.sample()
        action = torch.tanh(pre_tanh_u)
        logprob = self._squash_log_prob(normal, pre_tanh_u)
        value = self.critic(x).squeeze(-1)
        return action, pre_tanh_u, logprob, value

    def evaluate_actions_and_value(
        self, x: torch.Tensor, pre_tanh_u: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(x)
        logstd = torch.clamp(self.actor_logstd, self.log_std_min, self.log_std_max).expand_as(mean)
        std = torch.exp(logstd)
        normal = torch.distributions.Normal(mean, std)
        logprob = self._squash_log_prob(normal, pre_tanh_u)
        gaussian_entropy = normal.entropy().sum(dim=-1)
        value = self.critic(x).squeeze(-1)
        return logprob, gaussian_entropy, value

    def export_numpy_actor_fn(self) -> Callable[[np.ndarray], np.ndarray]:
        """Export zero-overhead float32 numpy forward pass of `tanh(actor_mean(x))` for fast single-env eval."""
        linear_layers = [m for m in self.actor_mean if isinstance(m, nn.Linear)]
        weights = [
            (
                np.ascontiguousarray(layer.weight.detach().cpu().numpy().T, dtype=np.float32),
                np.ascontiguousarray(layer.bias.detach().cpu().numpy(), dtype=np.float32),
            )
            for layer in linear_layers
        ]
        (w1, b1), (w2, b2), (w3, b3) = weights

        def _forward(feat: np.ndarray) -> np.ndarray:
            h1 = np.tanh(feat @ w1 + b1)
            h2 = np.tanh(h1 @ w2 + b2)
            return np.clip(np.tanh(h2 @ w3 + b3), -1.0, 1.0).astype(np.float32, copy=False)

        return _forward


def build_eval_actor(
    model: PPOActorCritic,
    obs_rms: RunningMeanStd,
    obs_dim: int,
    act_dim: int,
    use_history: bool,
    history_len: int,
) -> EvalActor:
    """Build deterministic EvalActor without mutating learner normalization or history state."""
    mlp_fn = model.export_numpy_actor_fn()
    mean_np = obs_rms.mean.astype(np.float32).copy()
    std_np = np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)
    clip_val = float(obs_rms.clip)

    if not use_history:
        def _markov_act(raw_obs: np.ndarray) -> np.ndarray:
            norm_o = np.clip((np.asarray(raw_obs, dtype=np.float32) - mean_np) / std_np, -clip_val, clip_val)
            return mlp_fn(norm_o)

        return FunctionEvalActor(_markov_act)

    def _hist_policy_fn(hist_obs: np.ndarray, hist_act: np.ndarray) -> np.ndarray:
        norm_ho = np.clip((np.asarray(hist_obs, dtype=np.float32) - mean_np) / std_np, -clip_val, clip_val)
        feat = np.concatenate(
            [norm_ho.reshape(-1), np.asarray(hist_act, dtype=np.float32).reshape(-1)],
            axis=0,
        )
        return mlp_fn(feat)

    return CausalHistoryEvalAdapter(
        obs_dim=obs_dim,
        act_dim=act_dim,
        history_len=history_len,
        policy_fn=_hist_policy_fn,
        chunk_exec_steps=1,
    )


def train_ppo(
    task_id: str,
    algo_name: str = "ppo_gae",
    seed: int = 0,
    device: str = "cuda",
    budget_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
    save_results: bool = True,
    results_root: Path = RESULTS_ROOT,
    verbose: bool = True,
    cfg: PPOConfig = PPOConfig(),
) -> Dict[str, Any]:
    """
    Train PPO+GAE (`ppo_gae`, `ppo_hist8`, `ppo_hist16`, or `ppo_gae_2m`) on `task_id` for a single seed.
    """
    if algo_name not in ("ppo_gae", "ppo_hist8", "ppo_hist16", "ppo_gae_2m"):
        raise ValueError(
            f"Unsupported algo_name '{algo_name}'. Expected 'ppo_gae', 'ppo_hist8', 'ppo_hist16', or 'ppo_gae_2m'."
        )

    use_history = algo_name in ("ppo_hist8", "ppo_hist16")
    if algo_name == "ppo_hist16" and cfg.history_len != 16:
        cfg = dataclasses.replace(cfg, history_len=16)
    spec = TASK_SPECS[task_id]
    total_budget = int(budget_override) if budget_override is not None else (
        2_000_000 if algo_name == "ppo_gae_2m" else spec.budget_steps
    )
    eval_interval = int(eval_interval_override) if eval_interval_override is not None else spec.eval_interval

    set_global_seed(seed)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")

    # Ensure training seeds [1 .. 45_000] are strictly disjoint from held-out eval seeds (100_000 + ep * 131)
    base_seed = int(seed) * 10_000 + 1
    venv = make_vec_env(task_id, num_envs=cfg.num_envs, base_seed=base_seed, async_envs=False)
    # Use SAME_STEP autoreset in Gymnasium 1.0+ so every step executes genuine transitions
    # and provides exact terminal/truncated observations in infos["final_obs"].
    venv.autoreset_mode = gym.vector.AutoresetMode.SAME_STEP

    obs_dim = int(venv.single_observation_space.shape[0])
    act_dim = int(venv.single_action_space.shape[0])
    W = cfg.history_len
    in_dim = (W * obs_dim + (W - 1) * act_dim) if use_history else obs_dim

    model = PPOActorCritic(
        in_dim=in_dim,
        act_dim=act_dim,
        hidden_dims=cfg.hidden_dims,
        log_std_min=cfg.log_std_min,
        log_std_max=cfg.log_std_max,
    ).to(dev)

    actor_params = list(model.actor_mean.parameters()) + [model.actor_logstd]
    critic_params = list(model.critic.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=cfg.adam_eps)

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    return_rms = RunningMeanStd(shape=(), clip=cfg.rew_clip)
    ret_running = np.zeros(cfg.num_envs, dtype=np.float64)

    obs, _ = venv.reset(seed=[base_seed + i * 997 for i in range(cfg.num_envs)])
    obs = np.asarray(obs, dtype=np.float32)
    obs_rms.update(obs)

    if use_history:
        obs_win = np.repeat(obs[:, None, :], W, axis=1).astype(np.float32)
        act_win = np.zeros((cfg.num_envs, W - 1, act_dim), dtype=np.float32)
    else:
        obs_win = np.empty((0,), dtype=np.float32)
        act_win = np.empty((0,), dtype=np.float32)

    def _build_features(cur_obs: np.ndarray, cur_obs_w: np.ndarray, cur_act_w: np.ndarray) -> np.ndarray:
        if not use_history:
            return obs_rms.normalize(cur_obs)
        norm_w = obs_rms.normalize(cur_obs_w)
        n = cur_obs_w.shape[0]
        return np.concatenate([norm_w.reshape(n, -1), cur_act_w.reshape(n, -1)], axis=1)

    # Pre-allocate rollout storage on target device
    T = cfg.rollout_steps
    N = cfg.num_envs
    b_feats = torch.zeros((T, N, in_dim), dtype=torch.float32, device=dev)
    b_pre_tanh_u = torch.zeros((T, N, act_dim), dtype=torch.float32, device=dev)
    b_logprobs = torch.zeros((T, N), dtype=torch.float32, device=dev)
    b_rewards = torch.zeros((T, N), dtype=torch.float32, device=dev)
    b_dones = torch.zeros((T, N), dtype=torch.float32, device=dev)
    b_trunc_boots = torch.zeros((T, N), dtype=torch.float32, device=dev)
    b_values = torch.zeros((T, N), dtype=torch.float32, device=dev)

    t_start = time.perf_counter()
    global_step = 0
    num_updates = math.ceil(total_budget / cfg.batch_size)

    checkpoints: List[Dict[str, Any]] = []

    # Verify numpy vs torch deterministic actor parity once at initialization
    with torch.no_grad():
        init_feat = _build_features(obs[:1], obs_win[:1] if use_history else obs_win, act_win[:1] if use_history else act_win)
        t_out = model.act_deterministic_torch(torch.as_tensor(init_feat, dtype=torch.float32, device=dev)).cpu().numpy()[0]
        n_out = model.export_numpy_actor_fn()(init_feat[0])
        max_parity_err = float(np.max(np.abs(t_out - n_out)))
        if max_parity_err > 1e-4:
            raise RuntimeError(f"Numpy/Torch actor parity mismatch: {max_parity_err}")

    # Step 0 checkpoint evaluation
    eval_actor = build_eval_actor(model, obs_rms, obs_dim, act_dim, use_history, W)
    eval_res0 = evaluate_policy(task_id, eval_actor, num_episodes=cfg.eval_episodes)
    ckpt0 = {
        "step": 0,
        "actual_env_steps": 0,
        "wall_time_sec": round(time.perf_counter() - t_start, 3),
        **eval_res0,
    }
    checkpoints.append(ckpt0)
    if verbose:
        print(
            f"[{algo_name} | {task_id} | seed={seed}] step=0/{total_budget} "
            f"IQM={eval_res0['iqm_return']:.2f} Mean={eval_res0['mean_return']:.2f} "
            f"t={ckpt0['wall_time_sec']:.1f}s",
            flush=True,
        )

    next_eval_step = eval_interval
    latest_diag: Dict[str, float] = {}
    diag_history: List[Dict[str, float]] = []

    for update_idx in range(num_updates):
        # Linear learning rate annealing
        frac = max(0.0, 1.0 - float(update_idx) / float(max(num_updates, 1)))
        lr_now = cfg.lr * frac
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        act_abs_sum = 0.0
        act_sat_count = 0

        for t in range(T):
            feat_np = _build_features(obs, obs_win, act_win)
            feat_t = torch.as_tensor(feat_np, dtype=torch.float32, device=dev)
            with torch.no_grad():
                act_t, u_t, logprob_t, val_t = model.sample_action_and_value(feat_t)

            act_np = act_t.cpu().numpy()
            act_abs_sum += float(np.mean(np.abs(act_np)))
            act_sat_count += int(np.sum(np.abs(act_np) > 0.95))

            b_feats[t] = feat_t
            b_pre_tanh_u[t] = u_t
            b_logprobs[t] = logprob_t
            b_values[t] = val_t

            next_obs, raw_rew, term, trunc, infos = venv.step(act_np)
            next_obs = np.asarray(next_obs, dtype=np.float32)
            raw_rew = np.asarray(raw_rew, dtype=np.float64)
            done = np.logical_or(term, trunc)

            # Update observation statistics on all visited observations
            if np.any(done) and "final_obs" in infos:
                final_mask = infos.get("_final_obs", done)
                final_obs_batch = [
                    np.asarray(infos["final_obs"][i], dtype=np.float32)
                    for i in range(N)
                    if final_mask[i] and infos["final_obs"][i] is not None
                ]
                if final_obs_batch:
                    obs_rms.update(np.stack(final_obs_batch, axis=0))
            obs_rms.update(next_obs)

            # Scale rewards by discounted-return std ONLY (never subtract mean)
            ret_running = ret_running * cfg.gamma + raw_rew
            return_rms.update(ret_running)
            rew_std = float(np.sqrt(return_rms.var + 1e-8))
            scaled_rew = np.clip(raw_rew / rew_std, -cfg.rew_clip, cfg.rew_clip).astype(np.float32)
            ret_running[done] = 0.0

            # Exact time-limit truncation bootstrapping (trunc=True and term=False)
            trunc_only = np.logical_and(trunc, np.logical_not(term))
            trunc_boot = np.zeros(N, dtype=np.float32)
            if np.any(trunc_only) and "final_obs" in infos:
                trunc_idx = np.where(trunc_only)[0]
                if not use_history:
                    f_obs = np.stack(
                        [np.asarray(infos["final_obs"][i], dtype=np.float32) for i in trunc_idx],
                        axis=0,
                    )
                    f_feat = obs_rms.normalize(f_obs)
                else:
                    f_obs_w = np.empty((len(trunc_idx), W, obs_dim), dtype=np.float32)
                    f_act_w = np.empty((len(trunc_idx), W - 1, act_dim), dtype=np.float32)
                    for k_i, env_i in enumerate(trunc_idx):
                        f_obs_w[k_i, :-1] = obs_win[env_i, 1:]
                        f_obs_w[k_i, -1] = np.asarray(infos["final_obs"][env_i], dtype=np.float32)
                        if W > 2:
                            f_act_w[k_i, :-1] = act_win[env_i, 1:]
                        f_act_w[k_i, -1] = act_np[env_i]
                    norm_fw = obs_rms.normalize(f_obs_w)
                    f_feat = np.concatenate(
                        [norm_fw.reshape(len(trunc_idx), -1), f_act_w.reshape(len(trunc_idx), -1)],
                        axis=1,
                    )
                with torch.no_grad():
                    v_final = model.get_value(torch.as_tensor(f_feat, dtype=torch.float32, device=dev)).cpu().numpy()
                trunc_boot[trunc_idx] = v_final

            b_rewards[t] = torch.as_tensor(scaled_rew, dtype=torch.float32, device=dev)
            b_dones[t] = torch.as_tensor(done.astype(np.float32), dtype=torch.float32, device=dev)
            b_trunc_boots[t] = torch.as_tensor(trunc_boot, dtype=torch.float32, device=dev)

            # Advance state / causal history window to t+1
            obs = next_obs
            if use_history:
                not_done = np.logical_not(done)
                if np.any(not_done):
                    obs_win[not_done, :-1] = obs_win[not_done, 1:]
                    obs_win[not_done, -1] = next_obs[not_done]
                    if W > 2:
                        act_win[not_done, :-1] = act_win[not_done, 1:]
                    act_win[not_done, -1] = act_np[not_done]
                if np.any(done):
                    # Replicate reset obs across W and zero past actions (exact match with CausalHistoryEvalAdapter)
                    obs_win[done] = next_obs[done, None, :]
                    act_win[done] = 0.0

        global_step += cfg.batch_size

        # Compute GAE(gamma, lambda) with episode boundary resets & truncation bootstrap
        with torch.no_grad():
            next_feat = _build_features(obs, obs_win, act_win)
            next_value = model.get_value(torch.as_tensor(next_feat, dtype=torch.float32, device=dev))
            advantages = torch.zeros_like(b_rewards, device=dev)
            lastgaelam = torch.zeros(N, dtype=torch.float32, device=dev)
            for t in reversed(range(T)):
                next_nonterminal = 1.0 - b_dones[t]
                next_vals = next_value if t == T - 1 else b_values[t + 1]
                delta = (
                    b_rewards[t]
                    + cfg.gamma * b_trunc_boots[t]
                    + cfg.gamma * next_nonterminal * next_vals
                    - b_values[t]
                )
                lastgaelam = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * lastgaelam
                advantages[t] = lastgaelam
            returns = advantages + b_values

        # Flatten batch [T, N, ...] -> [B, ...]
        flat_feats = b_feats.reshape(cfg.batch_size, in_dim)
        flat_u = b_pre_tanh_u.reshape(cfg.batch_size, act_dim)
        flat_logprobs = b_logprobs.reshape(cfg.batch_size)
        flat_adv = advantages.reshape(cfg.batch_size)
        flat_returns = returns.reshape(cfg.batch_size)
        flat_values = b_values.reshape(cfg.batch_size)

        # Critic explained variance before update
        with torch.no_grad():
            var_y = torch.var(flat_returns)
            explained_var = float(1.0 - torch.var(flat_returns - flat_values) / (var_y + 1e-8))

        clip_fracs: List[float] = []
        approx_kls: List[float] = []
        pg_losses: List[float] = []
        vf_losses: List[float] = []
        grad_norms: List[float] = []
        actor_grad_norms: List[float] = []
        critic_grad_norms: List[float] = []

        for _epoch in range(cfg.update_epochs):
            perm = torch.randperm(cfg.batch_size, device=dev)
            for start in range(0, cfg.batch_size, cfg.minibatch_size):
                mb_idx = perm[start : start + cfg.minibatch_size]
                new_logprob, entropy, new_value = model.evaluate_actions_and_value(
                    flat_feats[mb_idx], flat_u[mb_idx]
                )
                logratio = new_logprob - flat_logprobs[mb_idx]
                ratio = torch.exp(logratio)

                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - logratio).mean().item())
                    clip_frac = float((torch.abs(ratio - 1.0) > cfg.clip_coef).float().mean().item())
                    approx_kls.append(approx_kl)
                    clip_fracs.append(clip_frac)

                mb_adv = flat_adv[mb_idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Unclipped value MSE avoids gradient dead-zone on sparse/delayed return jumps
                v_loss = 0.5 * F.mse_loss(new_value, flat_returns[mb_idx])
                ent_loss = entropy.mean()
                loss = pg_loss - cfg.ent_coef * ent_loss + cfg.vf_coef * v_loss

                if not torch.isfinite(loss):
                    venv.close()
                    raise FloatingPointError(
                        f"Non-finite PPO loss encountered at step {global_step}: loss={loss.item()}"
                    )

                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                with torch.no_grad():
                    a_gn = float(
                        torch.linalg.vector_norm(
                            torch.stack([p.grad.detach().norm() for p in actor_params if p.grad is not None])
                        ).item()
                    )
                    c_gn = float(
                        torch.linalg.vector_norm(
                            torch.stack([p.grad.detach().norm() for p in critic_params if p.grad is not None])
                        ).item()
                    )
                total_gn = float(nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm).item())

                optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(v_loss.item()))
                grad_norms.append(total_gn)
                actor_grad_norms.append(a_gn)
                critic_grad_norms.append(c_gn)

        with torch.no_grad():
            cur_std = float(
                torch.exp(torch.clamp(model.actor_logstd, cfg.log_std_min, cfg.log_std_max)).mean().item()
            )

        elapsed = time.perf_counter() - t_start
        latest_diag = {
            "explained_variance": round(explained_var, 4),
            "approx_kl": round(float(np.mean(approx_kls)), 5),
            "clip_frac": round(float(np.mean(clip_fracs)), 4),
            "pg_loss": round(float(np.mean(pg_losses)), 5),
            "vf_loss": round(float(np.mean(vf_losses)), 5),
            "grad_norm_preclip": round(float(np.mean(grad_norms)), 4),
            "actor_grad_norm": round(float(np.mean(actor_grad_norms)), 4),
            "critic_grad_norm": round(float(np.mean(critic_grad_norms)), 4),
            "action_std_mean": round(cur_std, 4),
            "action_abs_mean": round(act_abs_sum / float(T), 4),
            "action_sat_frac": round(act_sat_count / float(cfg.batch_size * act_dim), 4),
            "return_rms_std": round(float(np.sqrt(return_rms.var + 1e-8)), 4),
            "lr": round(lr_now, 7),
            "steps_per_sec": round(global_step / max(elapsed, 1e-6), 1),
        }

        while next_eval_step <= total_budget and global_step >= next_eval_step:
            eval_actor = build_eval_actor(model, obs_rms, obs_dim, act_dim, use_history, W)
            eval_res = evaluate_policy(task_id, eval_actor, num_episodes=cfg.eval_episodes)
            wall_now = round(time.perf_counter() - t_start, 3)
            ckpt = {
                "step": int(next_eval_step),
                "actual_env_steps": int(global_step),
                "wall_time_sec": wall_now,
                "explained_variance": latest_diag["explained_variance"],
                "action_std_mean": latest_diag["action_std_mean"],
                **eval_res,
            }
            checkpoints.append(ckpt)
            diag_history.append({"step": int(next_eval_step), **latest_diag})
            if verbose:
                succ_str = (
                    f" Succ={eval_res['success_rate']:.2%}" if "success_rate" in eval_res else ""
                )
                print(
                    f"[{algo_name} | {task_id} | seed={seed}] step={next_eval_step}/{total_budget} "
                    f"IQM={eval_res['iqm_return']:.2f} Mean={eval_res['mean_return']:.2f}±{eval_res['std_return']:.2f}"
                    f"{succ_str} EV={latest_diag['explained_variance']:.3f} "
                    f"KL={latest_diag['approx_kl']:.4f} SPS={latest_diag['steps_per_sec']:.0f} t={wall_now:.1f}s",
                    flush=True,
                )
            next_eval_step += eval_interval

    venv.close()

    total_wall = round(time.perf_counter() - t_start, 3)
    extra_metrics = {
        "actual_budget_steps": total_budget,
        "actual_env_steps_run": global_step,
        "in_dim": in_dim,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "use_history": use_history,
        "history_len": W if use_history else 1,
        "total_wall_time_sec": total_wall,
        "mean_steps_per_sec": round(global_step / max(total_wall, 1e-6), 1),
        "final_diagnostics": latest_diag,
        "diagnostic_curve": diag_history,
    }
    cfg_dict = dataclasses.asdict(cfg)
    cfg_dict["use_history"] = use_history
    cfg_dict["total_budget_steps"] = total_budget

    out_path: Optional[Path] = None
    if save_results:
        out_path = save_run_result(
            algo_name=algo_name,
            task_id=task_id,
            seed=seed,
            checkpoints=checkpoints,
            config=cfg_dict,
            extra_metrics=extra_metrics,
            results_root=results_root,
        )
        if verbose:
            print(f"[{algo_name} | {task_id} | seed={seed}] Saved -> {out_path}", flush=True)

    return {
        "algo": algo_name,
        "task_id": task_id,
        "seed": seed,
        "out_path": str(out_path) if out_path else None,
        "checkpoints": checkpoints,
        "extra_metrics": extra_metrics,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PPO+GAE Continuous Control Baseline")
    parser.add_argument(
        "--algo", type=str, default="ppo_gae", choices=["ppo_gae", "ppo_hist8", "ppo_hist16", "ppo_gae_2m"]
    )
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--budget-steps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--torch-threads", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    torch.set_num_threads(max(1, args.torch_threads))
    train_ppo(
        task_id=args.task,
        algo_name=args.algo,
        seed=args.seed,
        device=args.device,
        budget_override=args.budget_steps,
        eval_interval_override=args.eval_interval,
        save_results=not args.no_save,
        verbose=True,
    )


if __name__ == "__main__":
    main()
