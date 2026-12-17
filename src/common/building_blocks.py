"""
Shared High-Throughput Building Blocks for Interaction-Learning Research.

Includes:
  - RunningMeanStd (Welford online observation normalization)
  - SimBa residual LayerNorm trunk + hyperspherical L2 normalization
  - SymExpTwoHot & HL-Gauss distributional categorical losses ("Stop Regressing")
  - CausalTrajectoryBuffer: episode-structured buffer supporting O(1) batch sampling of:
      * causal history windows (o_{t-W+1:t}, a_{t-W+1:t-1})
      * multi-step future rollouts (o_{t:t+K+1}, a_{t:t+K}, r_{t:t+K}, done_{t:t+K})
      * TRUE realized return-to-go G_t^real (for completed episodes) & N-step empirical returns
"""
from __future__ import annotations

import math
import random
from collections import deque
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RunningMeanStd:
    """Online Welford mean/variance tracker for observation standardization."""

    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-4, clip: float = 10.0):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)
        self.clip = float(clip)

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == len(self.mean.shape):
            arr = arr[None, ...]
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        batch_count = arr.shape[0]
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = np.maximum(m2 / tot_count, 1e-6)
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        normed = (np.asarray(x, dtype=np.float32) - self.mean.astype(np.float32)) / np.sqrt(
            self.var.astype(np.float32) + 1e-8
        )
        return np.clip(normed, -self.clip, self.clip)

    def normalize_torch(self, x: torch.Tensor, device: torch.device) -> torch.Tensor:
        mean_t = torch.as_tensor(self.mean, dtype=torch.float32, device=device)
        std_t = torch.sqrt(torch.as_tensor(self.var, dtype=torch.float32, device=device) + 1e-8)
        return torch.clamp((x - mean_t) / std_t, -self.clip, self.clip)


def l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + eps)


class SimBaBlock(nn.Module):
    """Residual LayerNorm MLP block (Lee et al., SimBa) preventing deep RL rank collapse."""

    def __init__(self, hidden_dim: int, expansion: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * expansion)
        self.fc2 = nn.Linear(hidden_dim * expansion, hidden_dim)
        nn.init.orthogonal_(self.fc1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=0.1)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(self.fc1(h))
        h = self.fc2(h)
        return x + h


class SimBaTrunk(nn.Module):
    """Input projection + stacked SimBa residual blocks + final LayerNorm (optional L2 sphere)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        sphere_norm: bool = False,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList([SimBaBlock(hidden_dim) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.sphere_norm = sphere_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        if self.sphere_norm:
            h = l2_normalize(h)
        return h


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.expm1(torch.abs(x)))


class SymExpTwoHot(nn.Module):
    """Scale-invariant categorical value/reward representation in symlog space (DreamerV3/TD-MPC2)."""

    def __init__(self, num_bins: int = 101, vmin: float = -15.0, vmax: float = 15.0):
        super().__init__()
        self.num_bins = num_bins
        bins = torch.linspace(vmin, vmax, num_bins)
        self.register_buffer("bins", bins)

    def encode(self, target: torch.Tensor) -> torch.Tensor:
        y = torch.clamp(symlog(target), self.bins[0], self.bins[-1])
        step = (self.bins[-1] - self.bins[0]) / (self.num_bins - 1)
        idx = (y - self.bins[0]) / step
        lo = torch.clamp(idx.floor().long(), 0, self.num_bins - 1)
        hi = torch.clamp(lo + 1, 0, self.num_bins - 1)
        w_hi = (idx - lo.float()).unsqueeze(-1)
        two_hot = torch.zeros(*target.shape, self.num_bins, device=target.device, dtype=target.dtype)
        two_hot.scatter_add_(-1, lo.unsqueeze(-1), 1.0 - w_hi)
        two_hot.scatter_add_(-1, hi.unsqueeze(-1), w_hi)
        return two_hot

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        symlog_val = torch.sum(probs * self.bins, dim=-1)
        return symexp(symlog_val)

    def loss(self, logits: torch.Tensor, target: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        two_hot = self.encode(target.detach())
        log_probs = F.log_softmax(logits, dim=-1)
        ce = -torch.sum(two_hot * log_probs, dim=-1)
        if weights is not None:
            return torch.mean(ce * weights)
        return torch.mean(ce)


class HLGaussLoss(nn.Module):
    """Histogram Loss with Gaussian smoothing in symlog space (Farebrother et al., ICML 2024)."""

    def __init__(self, num_bins: int = 101, vmin: float = -12.0, vmax: float = 12.0, sigma_ratio: float = 0.75):
        super().__init__()
        self.num_bins = num_bins
        edges = torch.linspace(vmin, vmax, num_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bin_width = float((vmax - vmin) / num_bins)
        self.sigma = sigma_ratio * bin_width
        self.register_buffer("edges", edges)
        self.register_buffer("centers", centers)

    def encode(self, target: torch.Tensor) -> torch.Tensor:
        y = torch.clamp(symlog(target), self.centers[0], self.centers[-1]).unsqueeze(-1)
        cdf = 0.5 * (1.0 + torch.erf((self.edges - y) / (math.sqrt(2.0) * self.sigma)))
        probs = cdf[..., 1:] - cdf[..., :-1]
        return probs / (probs.sum(dim=-1, keepdim=True) + 1e-8)

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        return symexp(torch.sum(probs * self.centers, dim=-1))

    def loss(self, logits: torch.Tensor, target: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        tgt_probs = self.encode(target.detach())
        ce = -torch.sum(tgt_probs * F.log_softmax(logits, dim=-1), dim=-1)
        if weights is not None:
            return torch.mean(ce * weights)
        return torch.mean(ce)


class CausalTrajectoryBuffer:
    """
    Episode-structured trajectory store supporting:
      1) Causal history windows (o_{t-W+1:t}, a_{t-W+1:t-1}) with zero-padding at t < W-1
      2) Multi-step future sequences (o_{t:t+K+1}, a_{t:t+K}, r_{t:t+K}, terminated_{t:t+K})
      3) Exact realized discounted return-to-go G_t^real & episode total return R_ep for completed episodes!
    """

    def __init__(self, max_episodes: int = 2500, gamma: float = 0.99):
        self.max_episodes = int(max_episodes)
        self.gamma = float(gamma)
        self.episodes: deque = deque(maxlen=self.max_episodes)
        self._active: Dict[int, Dict[str, list]] = {}
        self.total_transitions = 0

    def add_step(
        self,
        env_idx: int,
        obs: np.ndarray,
        act: np.ndarray,
        rew: float,
        next_obs: np.ndarray,
        terminated: bool,
        truncated: bool,
    ) -> Optional[Dict[str, np.ndarray]]:
        if env_idx not in self._active:
            self._active[env_idx] = {
                "obs": [],
                "act": [],
                "rew": [],
                "next_obs": [],
                "term": [],
                "trunc": [],
            }
        buf = self._active[env_idx]
        buf["obs"].append(np.asarray(obs, dtype=np.float32))
        buf["act"].append(np.asarray(act, dtype=np.float32))
        buf["rew"].append(float(rew))
        buf["next_obs"].append(np.asarray(next_obs, dtype=np.float32))
        buf["term"].append(bool(terminated))
        buf["trunc"].append(bool(truncated))
        self.total_transitions += 1

        if terminated or truncated:
            ep = self._finalize_episode(buf)
            del self._active[env_idx]
            self.episodes.append(ep)
            return ep
        return None

    def _finalize_episode(self, buf: Dict[str, list]) -> Dict[str, np.ndarray]:
        T = len(buf["rew"])
        obs = np.stack(buf["obs"], axis=0)  # [T, d_o]
        next_obs = np.stack(buf["next_obs"], axis=0)  # [T, d_o]
        obs_full = np.concatenate([obs, next_obs[-1:]], axis=0)  # [T+1, d_o]
        act = np.stack(buf["act"], axis=0)  # [T, d_a]
        rew = np.asarray(buf["rew"], dtype=np.float32)  # [T]
        term = np.asarray(buf["term"], dtype=np.float32)  # [T]
        trunc = np.asarray(buf["trunc"], dtype=np.float32)  # [T]

        # Compute exact realized discounted return-to-go G_t^real
        # Note: if episode ended by time-limit truncation (not physical failure),
        # late steps t near T have artificially short remaining window unless handled.
        # For pure empirical tail correction on truncated episodes, estimate steady-state step rate:
        ret_to_go = np.zeros(T, dtype=np.float32)
        running = 0.0
        if trunc[-1] > 0.5 and term[-1] < 0.5 and T >= 20:
            tail_rate = float(np.mean(rew[-min(50, T):]))
            running = tail_rate / max(1.0 - self.gamma, 1e-4)
        for t in range(T - 1, -1, -1):
            if term[t] > 0.5:
                running = float(rew[t])
            else:
                running = float(rew[t]) + self.gamma * running
            ret_to_go[t] = running

        return {
            "T": T,
            "obs_full": obs_full,  # [T+1, d_o]
            "act": act,  # [T, d_a]
            "rew": rew,  # [T]
            "term": term,  # [T]
            "trunc": trunc,  # [T]
            "ret_to_go": ret_to_go,  # [T]
            "ep_return": float(np.sum(rew)),
        }

    def num_completed_episodes(self) -> int:
        return len(self.episodes)

    def sample_sequences(
        self,
        batch_size: int,
        history_len: int = 8,
        horizon: int = 8,
        device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Sample `batch_size` causal windows + future rollouts from completed episodes.
        Returns tensors:
          - hist_obs:   [B, W, d_o]     (o_{t-W+1} .. o_t)
          - hist_act:   [B, W-1, d_a]   (a_{t-W+1} .. a_{t-1})
          - future_obs: [B, K+1, d_o]   (o_t .. o_{t+K}, clamped at T)
          - future_act: [B, K, d_a]     (a_t .. a_{t+K-1})
          - future_rew: [B, K]          (r_t .. r_{t+K-1})
          - future_term:[B, K]          (term_t .. term_{t+K-1})
          - valid_mask: [B, K]          (1.0 where t+k < T else 0.0)
          - ret_to_go:  [B]             (G_t^real at step t)
          - tail_ret:   [B]             (G_{t+K}^real at step min(t+K, T-1), 0 if terminated)
          - ep_return:  [B]
        """
        eps = list(self.episodes)
        n_eps = len(eps)
        assert n_eps > 0, "Need at least 1 completed episode in CausalTrajectoryBuffer"

        lengths = np.array([e["T"] for e in eps], dtype=np.float64)
        probs = lengths / np.sum(lengths)
        ep_indices = np.random.choice(n_eps, size=batch_size, replace=True, p=probs)

        d_o = eps[0]["obs_full"].shape[1]
        d_a = eps[0]["act"].shape[1]
        W = int(history_len)
        K = int(horizon)

        hist_obs = np.zeros((batch_size, W, d_o), dtype=np.float32)
        hist_act = np.zeros((batch_size, max(W - 1, 1), d_a), dtype=np.float32)
        future_obs = np.zeros((batch_size, K + 1, d_o), dtype=np.float32)
        future_act = np.zeros((batch_size, K, d_a), dtype=np.float32)
        future_rew = np.zeros((batch_size, K), dtype=np.float32)
        future_term = np.zeros((batch_size, K), dtype=np.float32)
        valid_mask = np.zeros((batch_size, K), dtype=np.float32)
        ret_to_go = np.zeros((batch_size,), dtype=np.float32)
        tail_ret = np.zeros((batch_size,), dtype=np.float32)
        ep_ret = np.zeros((batch_size,), dtype=np.float32)

        for b, e_idx in enumerate(ep_indices):
            ep = eps[e_idx]
            T = ep["T"]
            t = np.random.randint(0, T)

            # History window ending at t: [t-W+1 .. t]
            h_start = t - W + 1
            if h_start >= 0:
                hist_obs[b] = ep["obs_full"][h_start : t + 1]
                if W > 1:
                    hist_act[b] = ep["act"][h_start:t]
            else:
                pad = -h_start
                hist_obs[b, :pad] = ep["obs_full"][0:1]
                hist_obs[b, pad:] = ep["obs_full"][0 : t + 1]
                if W > 1 and t > 0:
                    hist_act[b, pad:] = ep["act"][0:t]

            # Future rollout [t .. t+K]
            end_k = min(K, T - t)
            future_obs[b, : end_k + 1] = ep["obs_full"][t : t + end_k + 1]
            if end_k < K:
                future_obs[b, end_k + 1 :] = ep["obs_full"][T : T + 1]
            future_act[b, :end_k] = ep["act"][t : t + end_k]
            future_rew[b, :end_k] = ep["rew"][t : t + end_k]
            future_term[b, :end_k] = ep["term"][t : t + end_k]
            valid_mask[b, :end_k] = 1.0

            ret_to_go[b] = ep["ret_to_go"][t]
            if t + K < T:
                tail_ret[b] = ep["ret_to_go"][t + K]
            else:
                if ep["term"][-1] > 0.5:
                    tail_ret[b] = 0.0
                else:
                    tail_ret[b] = ep["ret_to_go"][-1] * self.gamma
            ep_ret[b] = ep["ep_return"]

        out = {
            "hist_obs": torch.from_numpy(hist_obs),
            "hist_act": torch.from_numpy(hist_act),
            "future_obs": torch.from_numpy(future_obs),
            "future_act": torch.from_numpy(future_act),
            "future_rew": torch.from_numpy(future_rew),
            "future_term": torch.from_numpy(future_term),
            "valid_mask": torch.from_numpy(valid_mask),
            "ret_to_go": torch.from_numpy(ret_to_go),
            "tail_ret": torch.from_numpy(tail_ret),
            "ep_return": torch.from_numpy(ep_ret),
        }
        if device is not None:
            out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
        return out


class CausalHistoryEvalAdapter:
    """
    Wraps a causal history-conditioned (and optionally action-chunked) policy into EvalActor.
    Maintains a per-episode causal deque of normalized/raw observations and emitted actions.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        history_len: int,
        policy_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
        chunk_exec_steps: int = 1,
    ):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.W = history_len
        self.policy_fn = policy_fn  # (hist_obs [W, d_o], hist_act [W-1, d_a]) -> action [d_a] or [C, d_a]
        self.chunk_exec_steps = chunk_exec_steps
        self._obs_hist: List[np.ndarray] = []
        self._act_hist: List[np.ndarray] = []
        self._pending_chunk: deque = deque()

    def reset_episode(self) -> None:
        self._obs_hist.clear()
        self._act_hist.clear()
        self._pending_chunk.clear()

    def get_window(self, current_obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self._obs_hist.append(np.asarray(current_obs, dtype=np.float32))
        t = len(self._obs_hist) - 1
        W = self.W
        hist_obs = np.zeros((W, self.obs_dim), dtype=np.float32)
        hist_act = np.zeros((max(W - 1, 1), self.act_dim), dtype=np.float32)
        h_start = t - W + 1
        if h_start >= 0:
            hist_obs[:] = np.stack(self._obs_hist[h_start : t + 1], axis=0)
            if W > 1:
                hist_act[:] = np.stack(self._act_hist[h_start:t], axis=0)
        else:
            pad = -h_start
            hist_obs[:pad] = self._obs_hist[0]
            hist_obs[pad:] = np.stack(self._obs_hist[0 : t + 1], axis=0)
            if W > 1 and t > 0:
                hist_act[pad:] = np.stack(self._act_hist[0:t], axis=0)
        return hist_obs, hist_act

    def act(self, obs: np.ndarray) -> np.ndarray:
        hist_obs, hist_act = self.get_window(obs)
        if not self._pending_chunk:
            pred = np.asarray(self.policy_fn(hist_obs, hist_act), dtype=np.float32)
            if pred.ndim == 1:
                self._pending_chunk.append(pred)
            else:
                for step_i in range(min(self.chunk_exec_steps, pred.shape[0])):
                    self._pending_chunk.append(pred[step_i])
        a = np.clip(self._pending_chunk.popleft(), -1.0, 1.0)
        self._act_hist.append(a)
        return a
