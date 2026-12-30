"""Sequence-aware contiguous trajectory buffer + Dual O(1) GPU HBM causal transition caches + exact backward scans."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch


class CleanTrajectoryBuffer:
    """
    GPU-resident contiguous per-env trajectory buffer storing:
      obs, act, rew, next_obs (pre-reset!), term, done, is_on_policy, is_warmup, is_macro_probe,
      coll_noise_rms, beh_logp_sum, ep_start, ep_end.
    When `use_gpu_window_cache=True`, pre-materializes dual contiguous FP32 transition caches in GPU HBM3e:
      - `win_hist_raw`:   `[N, C, W-1, d_o + d_a]` exact pre-transition `(raw_delta_wm1, act_wm1)`
      - `after_hist_raw`: `[N, C, W-1, d_o + d_a]` exact post-transition pre-reset `(after_delta_wm1, after_act_wm1)`
    giving zero-gather O(1) reads (eliminating 16x norm_obs, delta subtraction, and torch.cat on every update)
    while productively utilizing 18-30 GiB of HBM3e per heavy robotics/high-DoF worker!
    """

    def __init__(
        self,
        num_envs: int,
        capacity_per_env: int,
        obs_dim: int,
        act_dim: int,
        gamma: float,
        recent_window_per_env: int,
        device: torch.device,
        history_len: int = 8,
        use_gpu_window_cache: bool = False,
        window_cache_max_steps: int = 2_500_000,
    ):
        self.num_envs = int(num_envs)
        self.cap = int(capacity_per_env)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.gamma = float(gamma)
        self.recent_window_per_env = int(max(16, recent_window_per_env))
        self.device = device
        self.W = int(history_len)

        N, C = self.num_envs, self.cap
        self.obs = torch.zeros((N, C, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((N, C, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((N, C, act_dim), dtype=torch.float32, device=device)
        self.rew = torch.zeros((N, C), dtype=torch.float32, device=device)
        self.term = torch.zeros((N, C), dtype=torch.float32, device=device)
        self.done = torch.zeros((N, C), dtype=torch.bool, device=device)
        self.is_on_policy = torch.zeros((N, C), dtype=torch.bool, device=device)
        self.is_warmup = torch.zeros((N, C), dtype=torch.bool, device=device)
        self.is_macro_probe = torch.zeros((N, C), dtype=torch.bool, device=device)
        self.coll_noise_rms = torch.zeros((N, C), dtype=torch.float32, device=device)
        self.beh_logp = torch.zeros((N, C), dtype=torch.float32, device=device)
        self.ep_start = torch.zeros((N, C), dtype=torch.long, device=device)
        self.ep_end = torch.full((N, C), C - 1, dtype=torch.long, device=device)
        self.zero_act = torch.zeros((1, 1, act_dim), dtype=torch.float32, device=device)

        dual_cache_bytes = 2 * int(N) * int(C) * int(max(1, self.W - 1)) * int(obs_dim + act_dim) * 4
        max_win_bytes = 48 * (1024 ** 3)  # Up to 48 GiB so PlaceApple (23.4 GiB) & Humanoid (21.2 GiB) cache in HBM!
        reserve_bytes = 12 * (1024 ** 3)  # Keep >= 12 GiB HBM headroom for networks, CUDAGraph pool & PhysX!
        want_win_cache = bool(
            use_gpu_window_cache
            and (N * C <= int(window_cache_max_steps) + N * 2048)
            and (dual_cache_bytes <= max_win_bytes)
        )
        if want_win_cache and device.type == "cuda":
            try:
                free_b, _ = torch.cuda.mem_get_info(device)
                if int(free_b) < int(dual_cache_bytes + reserve_bytes):
                    want_win_cache = False
            except Exception:
                pass
        self.use_win_cache = want_win_cache
        self.win_hist_raw: Optional[torch.Tensor] = None
        self.after_hist_raw: Optional[torch.Tensor] = None
        if self.use_win_cache:
            try:
                self.win_hist_raw = torch.zeros(
                    (N, C, self.W - 1, obs_dim + act_dim), dtype=torch.float32, device=device
                )
                self.after_hist_raw = torch.zeros(
                    (N, C, self.W - 1, obs_dim + act_dim), dtype=torch.float32, device=device
                )
            except torch.cuda.OutOfMemoryError:
                self.win_hist_raw = None
                self.after_hist_raw = None
                self.use_win_cache = False
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        self.cur_ep_start = np.zeros((N,), dtype=np.int64)
        self.ptr = 0
        self.total_steps = 0
        self.ptr_f64_gpu = torch.zeros((), dtype=torch.float64, device=device)
        self.max_ptr_gpu = torch.zeros((), dtype=torch.long, device=device)
        self.rec_lo_f64_gpu = torch.zeros((), dtype=torch.float64, device=device)
        self.rec_span_f64_gpu = torch.ones((), dtype=torch.float64, device=device)
        self._arange_cache: Dict[Tuple[int, int], torch.Tensor] = {}

    def _get_arange(self, lo: int, hi: int) -> torch.Tensor:
        key = (lo, hi)
        if key not in self._arange_cache:
            self._arange_cache[key] = torch.arange(lo, hi, dtype=torch.long, device=self.device)
        return self._arange_cache[key]

    @torch.no_grad()
    def add_step_batch(
        self,
        obs_np: np.ndarray,
        act_np: np.ndarray,
        rew_np: np.ndarray,
        nobs_np: np.ndarray,
        term_np: np.ndarray,
        done_np: np.ndarray,
        is_on_policy_np: np.ndarray,
        is_warmup_flag: bool,
        beh_logp_np: np.ndarray,
        is_macro_probe_np: Optional[np.ndarray] = None,
        coll_noise_rms_np: Optional[np.ndarray] = None,
    ) -> None:
        t = self.ptr
        assert t < self.cap, f"Buffer overflow: ptr={t} >= cap={self.cap}"
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act_np, dtype=torch.float32, device=self.device)
        nobs_t = torch.as_tensor(nobs_np, dtype=torch.float32, device=self.device)
        ep_s_t = torch.as_tensor(self.cur_ep_start, dtype=torch.long, device=self.device)

        self.obs[:, t].copy_(obs_t)
        self.act[:, t].copy_(act_t)
        self.rew[:, t].copy_(torch.as_tensor(rew_np, dtype=torch.float32, device=self.device))
        self.next_obs[:, t].copy_(nobs_t)
        self.term[:, t].copy_(torch.as_tensor(term_np, dtype=torch.float32, device=self.device))
        self.done[:, t].copy_(torch.as_tensor(done_np, dtype=torch.bool, device=self.device))
        self.is_on_policy[:, t].copy_(torch.as_tensor(is_on_policy_np, dtype=torch.bool, device=self.device))
        self.is_warmup[:, t].fill_(bool(is_warmup_flag))
        if is_macro_probe_np is not None:
            self.is_macro_probe[:, t].copy_(torch.as_tensor(is_macro_probe_np, dtype=torch.bool, device=self.device))
        else:
            self.is_macro_probe[:, t].fill_(bool(is_warmup_flag))
        if coll_noise_rms_np is not None:
            self.coll_noise_rms[:, t].copy_(torch.as_tensor(coll_noise_rms_np, dtype=torch.float32, device=self.device))
        else:
            self.coll_noise_rms[:, t].fill_(0.0)
        self.beh_logp[:, t].copy_(torch.as_tensor(beh_logp_np, dtype=torch.float32, device=self.device))
        self.ep_start[:, t].copy_(ep_s_t)
        self.ep_end[:, t].fill_(self.cap - 1)

        # Exact O(1) recurrence populating both pre-transition and post-transition history caches in GPU HBM!
        if self.use_win_cache and self.win_hist_raw is not None and self.after_hist_raw is not None:
            if t == 0:
                self.win_hist_raw[:, 0].zero_()
            else:
                same_ep = (ep_s_t < t).view(self.num_envs, 1, 1).to(torch.float32)
                torch.mul(self.after_hist_raw[:, t - 1], same_ep, out=self.win_hist_raw[:, t])
            self.after_hist_raw[:, t, :-1, :].copy_(self.win_hist_raw[:, t, 1:, :])
            self.after_hist_raw[:, t, -1, : self.obs_dim].copy_(nobs_t - obs_t)
            self.after_hist_raw[:, t, -1, self.obs_dim :].copy_(act_t)

        for e in range(self.num_envs):
            if done_np[e]:
                s0 = int(self.cur_ep_start[e])
                self.ep_end[e, s0 : t + 1].fill_(t)
                self.cur_ep_start[e] = t + 1

        self.ptr += 1
        self.total_steps += self.num_envs
        rec_lo = max(0, self.ptr - self.recent_window_per_env)
        self.ptr_f64_gpu.fill_(float(self.ptr))
        self.max_ptr_gpu.fill_(self.ptr - 1)
        self.rec_lo_f64_gpu.fill_(float(rec_lo))
        self.rec_span_f64_gpu.fill_(float(max(1, self.ptr - rec_lo)))

    def extract_obs_act_window(
        self, env_idx: torch.Tensor, t_idx: torch.Tensor, W: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract exact W-step observation window and (W-1)-step preceding action window ending at (env_idx, t_idx)."""
        s = self.ep_start[env_idx, t_idx]
        offs_o = self._get_arange(-(W - 1), 1)
        q_o = torch.maximum(t_idx[:, None] + offs_o[None, :], s[:, None])
        obs_w = self.obs[env_idx[:, None], q_o]

        offs_a = self._get_arange(-(W - 1), 0)
        q_a_raw = t_idx[:, None] + offs_a[None, :]
        valid_a = q_a_raw >= s[:, None]
        q_a = torch.maximum(q_a_raw, s[:, None])
        act_wm1 = torch.where(valid_a.unsqueeze(-1), self.act[env_idx[:, None], q_a], self.zero_act)
        return obs_w, act_wm1

    def extract_after_window(
        self, env_idx: torch.Tensor, t_idx: torch.Tensor, W: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract exact post-transition window ending at `next_obs[env_idx, t_idx]` (pre-reset safe!)."""
        s = self.ep_start[env_idx, t_idx]
        offs_o = self._get_arange(-(W - 2), 1)
        q_o = torch.maximum(t_idx[:, None] + offs_o[None, :], s[:, None])
        prev_obs = self.obs[env_idx[:, None], q_o]
        nobs = self.next_obs[env_idx, t_idx].unsqueeze(1)
        obs_w = torch.cat([prev_obs, nobs], dim=1)

        offs_a = self._get_arange(-(W - 2), 1)
        q_a_raw = t_idx[:, None] + offs_a[None, :]
        valid_a = q_a_raw >= s[:, None]
        q_a = torch.maximum(q_a_raw, s[:, None])
        act_wm1 = torch.where(valid_a.unsqueeze(-1), self.act[env_idx[:, None], q_a], self.zero_act)
        return obs_w, act_wm1

    def extract_cur_and_hist(
        self, env_idx: torch.Tensor, t_idx: torch.Tensor, W: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast O(1) read returning `(obs_cur [B, d_o], raw_delta_wm1 [B, W-1, d_o], act_wm1 [B, W-1, d_a])`."""
        if self.use_win_cache and W == self.W and self.win_hist_raw is not None:
            o_cur = self.obs[env_idx, t_idx]
            h_raw = self.win_hist_raw[env_idx, t_idx]
            return o_cur, h_raw[:, :, : self.obs_dim], h_raw[:, :, self.obs_dim :]
        obs_w, act_wm1 = self.extract_obs_act_window(env_idx, t_idx, W)
        return obs_w[:, -1], obs_w[:, 1:] - obs_w[:, :-1], act_wm1

    def extract_after_cur_and_hist(
        self, env_idx: torch.Tensor, t_idx: torch.Tensor, W: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast O(1) post-transition read returning `(nobs_cur [B, d_o], after_delta_wm1 [B, W-1, d_o], after_act_wm1 [B, W-1, d_a])`."""
        if self.use_win_cache and W == self.W and self.after_hist_raw is not None:
            no_cur = self.next_obs[env_idx, t_idx]
            ah_raw = self.after_hist_raw[env_idx, t_idx]
            return no_cur, ah_raw[:, :, : self.obs_dim], ah_raw[:, :, self.obs_dim :]
        obs_w, act_wm1 = self.extract_after_window(env_idx, t_idx, W)
        return obs_w[:, -1], obs_w[:, 1:] - obs_w[:, :-1], act_wm1

    def extract_world_model_fast(
        self, env_idx: torch.Tensor, t_idx: torch.Tensor, W: int, K_phys: int
    ) -> Dict[str, torch.Tensor]:
        """Fast O(1)-assisted World Model slice returning `(o_0, d_hist_wm1, a_hist_wm1, o_fut, d_fut, a_fut, valid_phys, fut_rew, fut_term)`."""
        o_0, d_wm1, a_wm1 = self.extract_cur_and_hist(env_idx, t_idx, W)
        e = torch.minimum(self.ep_end[env_idx, t_idx], self.max_ptr_gpu)
        offs_fut = self._get_arange(0, K_phys)
        q_fut_raw = t_idx[:, None] + offs_fut[None, :]
        valid_phys = (q_fut_raw <= e[:, None]).float()
        q_fut = torch.minimum(q_fut_raw, e[:, None])
        o_fut = self.next_obs[env_idx[:, None], q_fut]  # [B, K_phys, d_o]
        prev_o = torch.cat([o_0.unsqueeze(1), o_fut[:, :-1]], dim=1)
        d_fut = torch.where((valid_phys > 0.5).unsqueeze(-1), o_fut - prev_o, 0.0)
        a_fut = torch.where((valid_phys > 0.5).unsqueeze(-1), self.act[env_idx[:, None], q_fut], 0.0)
        fut_rew = torch.where(valid_phys > 0.5, self.rew[env_idx[:, None], q_fut], 0.0)
        fut_term = torch.where(valid_phys > 0.5, self.term[env_idx[:, None], q_fut], 0.0)
        return {
            "o_0": o_0,
            "o_fut": o_fut,
            "seq_raw_d": torch.cat([d_wm1, d_fut], dim=1),     # [B, W - 1 + K_phys, d_o]
            "seq_act": torch.cat([a_wm1, a_fut], dim=1),       # [B, W - 1 + K_phys, d_a]
            "valid_phys": valid_phys,
            "fut_rew": fut_rew,
            "fut_term": fut_term,
        }

    def extract_world_model_slice(
        self, env_idx: torch.Tensor, t_idx: torch.Tensor, W: int, K_phys: int
    ) -> Dict[str, torch.Tensor]:
        """Legacy `[B, W + K_phys]` obs + `[B, W - 1 + K_phys]` act slice."""
        s = self.ep_start[env_idx, t_idx]
        e = torch.minimum(self.ep_end[env_idx, t_idx], self.max_ptr_gpu)

        offs_hist = self._get_arange(-(W - 1), 1)
        obs_hist = self.obs[env_idx[:, None], torch.maximum(t_idx[:, None] + offs_hist[None, :], s[:, None])]
        offs_fut = self._get_arange(0, K_phys)
        q_fut_raw = t_idx[:, None] + offs_fut[None, :]
        valid_phys = (q_fut_raw <= e[:, None]).float()
        q_fut = torch.minimum(q_fut_raw, e[:, None])
        seq_obs = torch.cat([obs_hist, self.next_obs[env_idx[:, None], q_fut]], dim=1)

        offs_act = self._get_arange(-(W - 1), K_phys)
        q_act_raw = t_idx[:, None] + offs_act[None, :]
        act_valid = (q_act_raw >= s[:, None]) & (q_act_raw <= e[:, None])
        seq_act = torch.where(
            act_valid.unsqueeze(-1),
            self.act[env_idx[:, None], torch.clamp(q_act_raw, s[:, None], e[:, None])],
            self.zero_act,
        )
        fut_rew = torch.where(valid_phys > 0.5, self.rew[env_idx[:, None], q_fut], 0.0)
        fut_term = torch.where(valid_phys > 0.5, self.term[env_idx[:, None], q_fut], 0.0)
        return {
            "seq_obs": seq_obs,
            "seq_act": seq_act,
            "valid_phys": valid_phys,
            "fut_rew": fut_rew,
            "fut_term": fut_term,
        }


@torch.no_grad()
def build_policy_follow_block_cache(
    rew_blk: torch.Tensor,
    term_blk: torch.Tensor,
    done_blk: torch.Tensor,
    onpol_blk: torch.Tensor,
    t_start: int,
    gamma: float,
) -> Dict[str, torch.Tensor]:
    N, L = rew_blk.shape
    device = rew_blk.device
    r_cum = torch.empty((N, L), dtype=torch.float32, device=device)
    disc = torch.empty((N, L), dtype=torch.float32, device=device)
    boot_t = torch.empty((N, L), dtype=torch.long, device=device)
    horizon = torch.empty((N, L), dtype=torch.float32, device=device)

    for j in range(L - 1, -1, -1):
        rj = rew_blk[:, j]
        term_j = term_blk[:, j] > 0.5
        done_j = done_blk[:, j]
        if j == L - 1:
            follow = torch.zeros((N,), dtype=torch.bool, device=device)
        else:
            follow = (~done_j) & onpol_blk[:, j + 1]

        t_j = torch.full((N,), t_start + j, dtype=torch.long, device=device)
        if j == L - 1:
            r_cum[:, j] = rj
            disc[:, j] = torch.where(term_j, 0.0, gamma)
            boot_t[:, j] = t_j
            horizon[:, j] = 1.0
        else:
            r_cut = rj
            d_cut = torch.where(term_j, 0.0, gamma)
            r_cum[:, j] = torch.where(follow, rj + gamma * r_cum[:, j + 1], r_cut)
            disc[:, j] = torch.where(follow, gamma * disc[:, j + 1], d_cut)
            boot_t[:, j] = torch.where(follow, boot_t[:, j + 1], t_j)
            horizon[:, j] = torch.where(follow, 1.0 + horizon[:, j + 1], 1.0)

    return {"r_cum": r_cum, "disc": disc, "boot_t": boot_t, "horizon": horizon}


@torch.no_grad()
def compute_td_retrace_targets(
    rew: torch.Tensor,
    term: torch.Tensor,
    done: torch.Tensor,
    q_targ: torch.Tensor,
    v_next: torch.Tensor,
    c_trace: torch.Tensor,
    gamma: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, H = rew.shape
    device = rew.device
    delta = rew + gamma * (1.0 - term) * v_next - q_targ
    G = torch.empty((B, H), dtype=torch.float32, device=device)
    eff_h = torch.empty((B, H), dtype=torch.float32, device=device)

    G[:, H - 1] = q_targ[:, H - 1] + delta[:, H - 1]
    eff_h[:, H - 1] = 1.0
    not_done = (~done).float()

    for k in range(H - 2, -1, -1):
        step_c = not_done[:, k] * c_trace[:, k + 1]
        G[:, k] = q_targ[:, k] + delta[:, k] + gamma * step_c * (G[:, k + 1] - q_targ[:, k + 1])
        eff_h[:, k] = 1.0 + step_c * eff_h[:, k + 1]

    return G, eff_h


@torch.no_grad()
def compute_td_lambda_targets(
    rew: torch.Tensor,
    term: torch.Tensor,
    done: torch.Tensor,
    v_next: torch.Tensor,
    c_trace: torch.Tensor,
    gamma: float,
    intra_probe: Optional[torch.Tensor] = None,
    eta_probe: Optional[torch.Tensor] = None,
    probe_lam: float = 0.0,
    delta_cv: Optional[torch.Tensor] = None,
    probe_lam_neg: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, H = rew.shape
    device = rew.device
    G = torch.empty((B, H), dtype=torch.float32, device=device)
    eff_h = torch.empty((B, H), dtype=torch.float32, device=device)

    G[:, H - 1] = rew[:, H - 1] + gamma * (1.0 - term[:, H - 1]) * v_next[:, H - 1]
    eff_h[:, H - 1] = 1.0
    not_done = (~done).float()
    use_p = intra_probe is not None and eta_probe is not None and (probe_lam > 0.0 or probe_lam_neg > 0.0)

    for k in range(H - 2, -1, -1):
        step_c = not_done[:, k] * c_trace[:, k + 1]
        g_next = G[:, k + 1]
        vn_k = v_next[:, k]
        if delta_cv is not None:
            lo_k = torch.minimum(g_next, vn_k)
            hi_k = torch.maximum(g_next, vn_k)
            g_next_eff = torch.clamp(g_next + delta_cv[:, k + 1], lo_k, hi_k)
        else:
            g_next_eff = g_next
        cont_val = (1.0 - step_c) * vn_k + step_c * g_next_eff
        if use_p:
            assert intra_probe is not None and eta_probe is not None
            diff_k = g_next - vn_k
            psi_pos = torch.minimum(
                probe_lam * torch.clamp(diff_k, min=0.0), torch.clamp(diff_k - eta_probe[:, k], min=0.0)
            )
            if probe_lam_neg > 0.0:
                diff_eff_k = g_next_eff - vn_k
                psi_neg = probe_lam_neg * torch.clamp(diff_eff_k, max=0.0)
                psi_k = psi_pos + psi_neg
                c_pos = psi_pos / torch.clamp(diff_k, min=1e-6)
                c_neg = psi_neg / torch.clamp(diff_eff_k, max=-1e-6)
                c_p_eff = not_done[:, k] * torch.where(diff_k >= 0.0, c_pos, c_neg)
            else:
                psi_k = psi_pos
                c_p_eff = not_done[:, k] * (psi_k / torch.clamp(diff_k, min=1e-6))
            cont_p = vn_k + not_done[:, k] * psi_k
            ip_k = intra_probe[:, k]
            cont_val = torch.where(ip_k, cont_p, cont_val)
            step_c = torch.where(ip_k, c_p_eff, step_c)
        G[:, k] = rew[:, k] + gamma * (1.0 - term[:, k]) * cont_val
        eff_h[:, k] = 1.0 + step_c * eff_h[:, k + 1]

    return G, eff_h
