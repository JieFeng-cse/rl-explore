"""Clean modular networks for CleanRL: Causal WorldModel, Batched Twin Distributional Critic, Squashed Gaussian Actor, Stationary RND."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.building_blocks import SimBaTrunk
from src.paradigms.amhc_control import (
    BatchedEnsembleLinear,
    BatchedEnsembleSimBaBlock,
    EnsembleLayerNorm,
    ExactSymExpCategorical,
    scale_grad,
    sphere_norm_fixed,
)


def tanh_gaussian_logp(
    action: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (sum_log_prob, mean_log_prob) of squashed action under tanh(N(mean, std^2)) in exact FP32."""
    action_f, mean_f, log_std_f = action.float(), mean.float(), log_std.float()
    a_safe = torch.clamp(action_f, -0.999995, 0.999995)
    u = 0.5 * (torch.log1p(a_safe) - torch.log1p(-a_safe))
    std = log_std_f.exp()
    z = (u - mean_f) / (std + 1e-8)
    log_prob_u = -0.5 * (z.pow(2) + 2.0 * log_std_f + math.log(2.0 * math.pi))
    log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
    lp_per_dim = log_prob_u - log_det_jac
    return lp_per_dim.sum(dim=-1), lp_per_dim.mean(dim=-1)


class FastEnsembleLayerNorm(nn.Module):
    """Native-dtype affine LayerNorm (FP32 stats + single BF16/FP32 addcmul; strict=True compatible with EnsembleLayerNorm)."""

    def __init__(self, ensemble_size: int, dim: int):
        super().__init__()
        self.dim = int(dim)
        self.weight = nn.Parameter(torch.ones(ensemble_size, 1, dim))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.layer_norm(x.float(), (self.dim,)).to(x.dtype)
        return torch.addcmul(self.bias.to(x.dtype), y, self.weight.to(x.dtype))


class FastBatchedEnsembleSimBaBlock(nn.Module):
    """Native-BF16 BatchedEnsembleSimBaBlock (eliminates FP32 residual upcast; strict=True checkpoint compatible)."""

    def __init__(self, ensemble_size: int, hidden_dim: int, expansion: int = 2):
        super().__init__()
        self.norm = FastEnsembleLayerNorm(ensemble_size, hidden_dim)
        self.fc1 = BatchedEnsembleLinear(ensemble_size, hidden_dim, hidden_dim * expansion, gain=math.sqrt(2.0))
        self.fc2 = BatchedEnsembleLinear(ensemble_size, hidden_dim * expansion, hidden_dim, gain=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


def sparse_symexp_targets(target: torch.Tensor, dist: ExactSymExpCategorical) -> Tuple[torch.Tensor, torch.Tensor]:
    """O(1) sparse 2-column two-hot index/weight encoding (100x smaller than dense [..., num_bins] scatter)."""
    t_c = torch.clamp(target, dist.atom_values[0], dist.atom_values[-1])
    y = torch.sign(t_c) * torch.log1p((t_c / dist.atom_scale).abs())
    step = (dist.vmax_symlog - dist.vmin_symlog) / float(dist.num_bins - 1)
    lo = torch.clamp(((y - dist.vmin_symlog) / step).floor().long(), 0, dist.num_bins - 2)
    hi = lo + 1
    v_lo = dist.atom_values[lo]
    w_hi = torch.clamp((t_c - v_lo) / (dist.atom_values[hi] - v_lo + 1e-8), 0.0, 1.0)
    return torch.stack([lo, hi], dim=-1), w_hi


def sparse_symexp_ce(logits: torch.Tensor, idx_pair: torch.Tensor, w_hi: torch.Tensor) -> torch.Tensor:
    """Exact FP32 cross-entropy against sparse two-hot targets (0 dense [..., num_bins] log_softmax HBM writes!)."""
    logits_f = logits.float()
    lse = torch.logsumexp(logits_f, dim=-1)
    if logits_f.ndim > idx_pair.ndim:
        lead = logits_f.shape[: logits_f.ndim - idx_pair.ndim]
        idx_e = idx_pair.view(*([1] * len(lead)), *idx_pair.shape).expand(*lead, *idx_pair.shape)
        w_e = w_hi.view(*([1] * len(lead)), *w_hi.shape)
    else:
        idx_e = idx_pair
        w_e = w_hi
    picked = logits_f.gather(-1, idx_e)
    return lse - ((1.0 - w_e) * picked[..., 0] + w_e * picked[..., 1])


class BatchedTwinSimBa(nn.Module):
    """Fused M=2 baddbmm twin SimBa trunk + categorical head (collapses 2 sequential ModuleList trunks into 1 GEMM chain)."""

    def __init__(self, in_dim: int, hidden_dim: int, num_blocks: int, num_bins: int):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_bins = int(num_bins)
        self.trunk_in = BatchedEnsembleLinear(2, in_dim, hidden_dim, gain=math.sqrt(2.0))
        self.trunk_blocks = nn.ModuleList([FastBatchedEnsembleSimBaBlock(2, hidden_dim) for _ in range(num_blocks)])
        self.trunk_out_norm = FastEnsembleLayerNorm(2, hidden_dim)
        self.head = BatchedEnsembleLinear(2, hidden_dim, num_bins, gain=0.01)

    @torch.no_grad()
    def set_head_bias(self, g_bias: torch.Tensor) -> None:
        self.head.bias.copy_(g_bias.view(1, 1, -1).expand(2, 1, -1))

    def forward_logits_stacked(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape[:-1]
        xf = x.reshape(1, -1, self.in_dim).expand(2, -1, -1)
        h = self.trunk_in(xf)
        for blk in self.trunk_blocks:
            h = blk(h)
        h = self.trunk_out_norm(h)
        return self.head(h).reshape(2, *orig, self.num_bins)

    def forward_logits(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.forward_logits_stacked(x)
        return logits[0], logits[1]


class StationaryRND(nn.Module):
    """Lightweight stationary Random Network Distillation on normalized (o, delta_o) for frontier exploration."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, out_dim: int = 64):
        super().__init__()
        self.target = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.predictor = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)

    def novelty_error(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            tgt = self.target(x)
        pred = self.predictor(x)
        return (pred - tgt).pow(2).mean(dim=-1)


class CausalWorldModel(nn.Module):
    """
    Stationary-split causal history encoder + 3-step ensemble latent dynamics + detached V_lat (& optional pi_lat).
      - c_sys in sqrt(sys_dim) S^{sys_dim-1}: 7-step (W=8) or 15-step dilated [1,2,4] (W=16) CausalConv1d (0 pose shortcut).
      - z_mh  in sqrt(mh_dim)  S^{mh_dim-1}: fuses [u_t, h_hist].
      - v_ctrl(sg(z)): twin ExactSymExp on-policy state value readout (ZERO gradient into z; batched baddbmm in v4).
      - pi_lat(sg(z)): optional detached on-policy latent action mirror for pure-latent MVE (ZERO kin_decoder OOD!).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        use_action_bypass: bool = True,
        phys_horizon: int = 3,
        sys_dim: int = 32,
        mh_dim: int = 64,
        hist_hidden: int = 160,
        enc_hidden: int = 256,
        dyn_hidden: int = 256,
        ensemble_size: int = 2,
        num_blocks: int = 2,
        num_bins: int = 101,
        use_dilated_hist: bool = False,
        use_pure_latent_mve: bool = False,
        ablate_no_history: bool = False,
        ablate_no_direct_u: bool = False,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.use_action_bypass = bool(use_action_bypass)
        self.pd_dim = (2 * obs_dim + 2 * act_dim) if self.use_action_bypass else (2 * obs_dim)
        self.phys_horizon = int(phys_horizon)
        self.sys_dim = int(sys_dim)
        self.mh_dim = int(mh_dim)
        self.latent_dim = self.sys_dim + self.mh_dim
        self.ensemble_size = int(ensemble_size)
        self.use_dilated_hist = bool(use_dilated_hist)
        self.use_pure_latent_mve = bool(use_pure_latent_mve)
        self.ablate_no_history = bool(ablate_no_history)
        self.ablate_no_direct_u = bool(ablate_no_direct_u)

        self.sys_radius = math.sqrt(float(self.sys_dim))
        self.mh_radius = math.sqrt(float(self.mh_dim))
        self.sphere_radius = math.sqrt(float(self.latent_dim))
        self.c_align = math.sqrt(min(64.0, 0.75 * float(self.pd_dim)) / float(self.latent_dim))

        # 1. Pose-free causal Conv1d stem
        self.hist_in = nn.Linear(obs_dim + act_dim, hist_hidden)
        self.hist_in_norm = nn.LayerNorm(hist_hidden)
        if self.use_dilated_hist:
            self.conv1 = nn.Conv1d(hist_hidden, hist_hidden, kernel_size=3, dilation=1, bias=True)
            self.norm1 = nn.LayerNorm(hist_hidden)
            self.conv2 = nn.Conv1d(hist_hidden, hist_hidden, kernel_size=3, dilation=2, bias=True)
            self.norm2 = nn.LayerNorm(hist_hidden)
            self.conv3: Optional[nn.Conv1d] = nn.Conv1d(hist_hidden, hist_hidden, kernel_size=3, dilation=4, bias=True)
            self.norm3: Optional[nn.LayerNorm] = nn.LayerNorm(hist_hidden)
            convs = [self.conv1, self.conv2, self.conv3]
        else:
            self.conv1 = nn.Conv1d(hist_hidden, hist_hidden, kernel_size=4, bias=True)
            self.norm1 = nn.LayerNorm(hist_hidden)
            self.conv2 = nn.Conv1d(hist_hidden, hist_hidden, kernel_size=4, bias=True)
            self.norm2 = nn.LayerNorm(hist_hidden)
            self.conv3 = None
            self.norm3 = None
            convs = [self.conv1, self.conv2]
        self.sys_proj = nn.Linear(hist_hidden, sys_dim)

        nn.init.orthogonal_(self.hist_in.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.hist_in.bias)
        for cv in convs:
            assert cv is not None
            nn.init.orthogonal_(cv.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(cv.bias)
        nn.init.orthogonal_(self.sys_proj.weight, gain=1.0)
        nn.init.zeros_(self.sys_proj.bias)

        # 2. Full state fusion [u_t, h_hist] -> z_mh
        self.enc_trunk = SimBaTrunk(self.pd_dim + hist_hidden, enc_hidden, num_blocks=num_blocks, sphere_norm=False)
        self.enc_proj = nn.Linear(enc_hidden, mh_dim)
        nn.init.orthogonal_(self.enc_proj.weight, gain=1.0)
        nn.init.zeros_(self.enc_proj.bias)

        # 3. Ensemble latent physics (z, a) -> (z_next, rew_logits, cont_logit)
        self.dyn_in = BatchedEnsembleLinear(ensemble_size, self.latent_dim + act_dim, dyn_hidden, gain=math.sqrt(2.0))
        self.dyn_blocks = nn.ModuleList([FastBatchedEnsembleSimBaBlock(ensemble_size, dyn_hidden) for _ in range(num_blocks)])
        self.dyn_norm = FastEnsembleLayerNorm(ensemble_size, dyn_hidden)
        self.delta_sys_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, sys_dim, gain=0.05)
        self.delta_mh_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, mh_dim, gain=0.1)
        self.rew_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, num_bins, gain=0.01)
        self.cont_head = BatchedEnsembleLinear(ensemble_size, dyn_hidden, 1, gain=0.1, init_bias=3.0)

        self.kin_decoder = nn.Sequential(
            nn.Linear(self.latent_dim, dyn_hidden),
            nn.LayerNorm(dyn_hidden),
            nn.SiLU(),
            nn.Linear(dyn_hidden, 2 * obs_dim),
        )

        # 4. Detached on-policy V_lat (& pi_lat):
        #    Keep legacy v_ctrl_trunks/heads when use_pure_latent_mve=False for strict=True Wave 1-3 checkpoint reloads;
        #    Use fused BatchedTwinSimBa when use_pure_latent_mve=True (v4) for 6x faster MVE!
        if self.use_pure_latent_mve:
            self.v_ctrl_batched: Optional[BatchedTwinSimBa] = BatchedTwinSimBa(
                self.latent_dim, dyn_hidden, num_blocks, num_bins
            )
            self.v_ctrl_trunks = None
            self.v_ctrl_heads = None
            self.pi_lat_trunk: Optional[SimBaTrunk] = SimBaTrunk(
                self.latent_dim, dyn_hidden, num_blocks=num_blocks, sphere_norm=False
            )
            self.pi_lat_head: Optional[nn.Linear] = nn.Linear(dyn_hidden, act_dim)
            nn.init.orthogonal_(self.pi_lat_head.weight, gain=0.02)
            nn.init.zeros_(self.pi_lat_head.bias)
        else:
            self.v_ctrl_batched = None
            self.v_ctrl_trunks = nn.ModuleList(
                [SimBaTrunk(self.latent_dim, dyn_hidden, num_blocks=num_blocks, sphere_norm=False) for _ in range(2)]
            )
            self.v_ctrl_heads = nn.ModuleList([nn.Linear(dyn_hidden, num_bins) for _ in range(2)])
            for vch in self.v_ctrl_heads:
                nn.init.orthogonal_(vch.weight, gain=0.01)
                nn.init.zeros_(vch.bias)
            self.pi_lat_trunk = None
            self.pi_lat_head = None

    @property
    def ctrl_dim(self) -> int:
        return self.pd_dim + self.latent_dim

    @torch.no_grad()
    def set_v_ctrl_bias(self, g_bias: torch.Tensor) -> None:
        if self.v_ctrl_batched is not None:
            self.v_ctrl_batched.set_head_bias(g_bias)
        elif self.v_ctrl_heads is not None:
            for vh in self.v_ctrl_heads:
                vh.bias.copy_(g_bias)

    @torch.no_grad()
    def set_rew_head_bias(self, g_bias: torch.Tensor) -> None:
        self.rew_head.bias.data.copy_(g_bias.view(1, 1, -1).expand_as(self.rew_head.bias))

    def stem_parameters(self) -> List[nn.Parameter]:
        ps = (
            list(self.hist_in.parameters())
            + list(self.hist_in_norm.parameters())
            + list(self.conv1.parameters())
            + list(self.norm1.parameters())
            + list(self.conv2.parameters())
            + list(self.norm2.parameters())
            + list(self.sys_proj.parameters())
            + list(self.enc_trunk.parameters())
            + list(self.enc_proj.parameters())
        )
        if self.conv3 is not None and self.norm3 is not None:
            ps = ps + list(self.conv3.parameters()) + list(self.norm3.parameters())
        return ps

    def build_u(
        self, o: torch.Tensor, d: torch.Tensor, a_prev1: torch.Tensor, a_prev2: torch.Tensor
    ) -> torch.Tensor:
        if self.use_action_bypass:
            return torch.cat([o, d, a_prev1, a_prev2], dim=-1)
        return torch.cat([o, d], dim=-1)

    def build_ctrl_state(self, u: torch.Tensor, z_full: torch.Tensor) -> torch.Tensor:
        if self.ablate_no_direct_u:
            u = torch.zeros_like(u)
        return torch.cat([u, self.c_align * z_full], dim=-1)

    def encode_history_seq(self, norm_delta_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        x = torch.cat([norm_delta_seq, act_seq], dim=-1)
        h = F.silu(self.hist_in_norm(self.hist_in(x)))
        if self.use_dilated_hist:
            assert self.conv3 is not None and self.norm3 is not None
            hh = self.conv1.out_channels
            w1 = self.conv1.weight.permute(0, 2, 1).reshape(hh, 3 * hh)
            c1 = F.linear(torch.cat([h[:, :-2, :], h[:, 1:-1, :], h[:, 2:, :]], dim=-1), w1, self.conv1.bias)
            h1 = h[:, 2:, :] + F.silu(self.norm1(c1))
            w2 = self.conv2.weight.permute(0, 2, 1).reshape(hh, 3 * hh)
            c2 = F.linear(torch.cat([h1[:, :-4, :], h1[:, 2:-2, :], h1[:, 4:, :]], dim=-1), w2, self.conv2.bias)
            h2 = h1[:, 4:, :] + F.silu(self.norm2(c2))
            w3 = self.conv3.weight.permute(0, 2, 1).reshape(hh, 3 * hh)
            c3 = F.linear(torch.cat([h2[:, :-8, :], h2[:, 4:-4, :], h2[:, 8:, :]], dim=-1), w3, self.conv3.bias)
            return h2[:, 8:, :] + F.silu(self.norm3(c3))
        c1 = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h1 = h[:, 3:, :] + F.silu(self.norm1(c1))
        c2 = self.conv2(h1.transpose(1, 2)).transpose(1, 2)
        return h1[:, 3:, :] + F.silu(self.norm2(c2))

    def encode_z_from_u_and_hist(
        self, u: torch.Tensor, h_hist: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.ablate_no_history:
            h_hist = torch.zeros_like(h_hist)
        c_sys = sphere_norm_fixed(self.sys_proj(h_hist), self.sys_radius)
        z_mh = sphere_norm_fixed(self.enc_proj(self.enc_trunk(torch.cat([u, h_hist], dim=-1))), self.mh_radius)
        return torch.cat([c_sys, z_mh], dim=-1), c_sys, z_mh

    def encode_cur_and_hist(
        self, norm_o_cur: torch.Tensor, norm_delta_wm1: torch.Tensor, act_prev_wm1: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast encoder normalizing ONLY current `o_t` (`16x` less norm_obs work than `encode_window`)."""
        u_t = self.build_u(norm_o_cur, norm_delta_wm1[:, -1], act_prev_wm1[:, -1], act_prev_wm1[:, -2])
        h_hist = self.encode_history_seq(norm_delta_wm1, act_prev_wm1).squeeze(1)
        z_t, _, _ = self.encode_z_from_u_and_hist(u_t, h_hist)
        return self.build_ctrl_state(u_t, z_t), z_t

    def encode_window(
        self, norm_obs_w: torch.Tensor, norm_delta_wm1: torch.Tensor, act_prev_wm1: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode `[..., W, d_o]`, `[..., W-1, d_o]`, `[..., W-1, d_a]` -> `(s_ctrl, z_t)`."""
        return self.encode_cur_and_hist(norm_obs_w[:, -1], norm_delta_wm1, act_prev_wm1)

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
        if self.v_ctrl_batched is not None:
            return self.v_ctrl_batched.forward_logits(z)
        assert self.v_ctrl_trunks is not None and self.v_ctrl_heads is not None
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
        v1, v2 = val_dist.decode(l1.float()), val_dist.decode(l2.float())
        v_cons = 0.75 * torch.minimum(v1, v2) + 0.25 * 0.5 * (v1 + v2)
        return v_cons, (v1 - v2).abs()

    def predict_pi_lat_action(self, z: torch.Tensor) -> torch.Tensor:
        assert self.pi_lat_trunk is not None and self.pi_lat_head is not None
        orig = z.shape[:-1]
        zf = z.reshape(-1, self.latent_dim)
        mu = self.pi_lat_head(self.pi_lat_trunk(zf)).reshape(*orig, -1)
        return torch.tanh(mu.float()).to(z.dtype)


class TwinDistributionalCritic(nn.Module):
    """Fused M=2 baddbmm twin ExactSymExp action-value critic."""

    def __init__(
        self,
        s_dim: int,
        act_dim: int,
        hidden_dim: int = 384,
        num_blocks: int = 2,
        num_bins: int = 101,
        ablate_single_critic: bool = False,
    ):
        super().__init__()
        self.num_bins = int(num_bins)
        self.ablate_single_critic = bool(ablate_single_critic)
        self.twin_net = BatchedTwinSimBa(s_dim + act_dim, hidden_dim, num_blocks, num_bins)

    @torch.no_grad()
    def set_head_bias(self, g_bias: torch.Tensor) -> None:
        self.twin_net.set_head_bias(g_bias)

    def forward_logits_stacked(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        out = self.twin_net.forward_logits_stacked(torch.cat([s, a], dim=-1))
        return out[:1].expand_as(out) if self.ablate_single_critic else out

    def forward_logits(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        l1, l2 = self.twin_net.forward_logits(torch.cat([s, a], dim=-1))
        return (l1, l1) if self.ablate_single_critic else (l1, l2)

    def evaluate(
        self, s: torch.Tensor, a: torch.Tensor, val_dist: ExactSymExpCategorical, s_scale: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        l1_r, l2_r = self.forward_logits(s, a)
        l1, l2 = l1_r.float(), l2_r.float()
        p1, p2 = F.softmax(l1, dim=-1), F.softmax(l2, dim=-1)
        atoms = val_dist.atom_values
        q1 = torch.sum(p1 * atoms, dim=-1)
        q2 = torch.sum(p2 * atoms, dim=-1)
        inv_s = 1.0 / torch.clamp(s_scale.float(), min=0.05)
        q_min = torch.minimum(q1, q2)
        q_max = torch.maximum(q1, q2)
        return {
            "l1": l1,
            "l2": l2,
            "q1": q1,
            "q2": q2,
            "q_min": q_min,
            "q_max": q_max,
            "q_mean": 0.5 * (q1 + q2),
            "q_actor": 0.75 * q_min + 0.25 * 0.5 * (q1 + q2),
            "ens_var": ((q1 - q2) * inv_s).pow(2),
            "ep_diff": (q1 - q2).abs(),
        }


class CleanGaussianActor(nn.Module):
    """Locally-linear + SimBa residual squashed Gaussian actor."""

    def __init__(
        self,
        s_dim: int,
        pd_dim: int,
        act_dim: int,
        hidden_dim: int = 384,
        num_blocks: int = 2,
        log_std_min: float = -5.0,
        log_std_max: float = 1.5,
    ):
        super().__init__()
        self.pd_dim = int(pd_dim)
        self.act_dim = int(act_dim)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        self.fc_pd = nn.Linear(pd_dim, act_dim)
        self.trunk = SimBaTrunk(s_dim, hidden_dim, num_blocks=num_blocks, sphere_norm=False)
        self.fc_res_mean = nn.Linear(hidden_dim, act_dim)
        self.fc_log_std = nn.Linear(hidden_dim, act_dim)

        nn.init.orthogonal_(self.fc_pd.weight, gain=0.02)
        nn.init.zeros_(self.fc_pd.bias)
        nn.init.orthogonal_(self.fc_res_mean.weight, gain=0.01)
        nn.init.zeros_(self.fc_res_mean.bias)
        nn.init.orthogonal_(self.fc_log_std.weight, gain=0.01)
        nn.init.constant_(self.fc_log_std.bias, -0.4)

    def forward(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(s)
        mean = self.fc_pd(s[..., : self.pd_dim]) + self.fc_res_mean(h)
        log_std = torch.clamp(self.fc_log_std(h), self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample_with_centerline(
        self, s: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean_r, log_std_r = self.forward(s)
        mean, log_std = mean_r.float(), log_std_r.float()
        det_action = torch.tanh(mean)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        u = mean + eps * std
        action = torch.tanh(u)
        log_prob_u = -0.5 * (eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        mean_log_prob = (log_prob_u - log_det_jac).mean(dim=-1)
        return action, det_action, mean_log_prob, log_std, mean


def eval_mve_rollout(
    encoder: CausalWorldModel,
    actor_ema: CleanGaussianActor,
    val_dist: ExactSymExpCategorical,
    rew_dist: ExactSymExpCategorical,
    z0_det: torch.Tensor,
    a0_in: torch.Tensor,
    a_prev1_in: torch.Tensor,
    norm_scale: torch.Tensor,
    gamma: float,
    phys_horizon: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused 3-step (or 1-step) latent MVE rollout (stacks 3-step V_lat & reward decoding into 1 batched GEMM pass)."""
    M = encoder.ensemble_size
    N_in = a0_in.shape[0]
    act_dim = a0_in.shape[-1]
    z0_ens = z0_det.unsqueeze(0).expand(M, -1, -1)
    a0_ens = a0_in.unsqueeze(0).expand(M, -1, -1)

    z1, r0_log, c0_log = encoder.step_physics(z0_ens, a0_ens)
    c0 = torch.sigmoid(c0_log.float())

    if phys_horizon <= 1:
        r0 = rew_dist.decode(r0_log.float())
        v1, vd1 = encoder.predict_v_ctrl_mean_and_diff(z1, val_dist)
        g_ens = r0 + gamma * c0 * v1
        vd_mean = (gamma * c0 * vd1).mean(dim=0)
        disagree = z1.float().var(dim=0, unbiased=False).mean(dim=-1)
    else:
        z1_in = scale_grad(z1, 0.85)
        if encoder.use_pure_latent_mve:
            a1_ens = encoder.predict_pi_lat_action(z1_in)
        else:
            ap1_ens = a_prev1_in.unsqueeze(0).expand(M, -1, -1)
            kin1 = encoder.kin_decoder(z1_in)
            u1 = torch.cat([kin1, a0_ens, ap1_ens], dim=-1) if encoder.use_action_bypass else kin1
            s1_flat = encoder.build_ctrl_state(u1, z1_in).reshape(M * N_in, -1)
            mu1, _ = actor_ema(s1_flat)
            a1_ens = torch.tanh(mu1).view(M, N_in, act_dim)

        z2, r1_log, c1_log = encoder.step_physics(z1_in, a1_ens)
        z2_in = scale_grad(z2, 0.85)
        if encoder.use_pure_latent_mve:
            a2_ens = encoder.predict_pi_lat_action(z2_in)
        else:
            kin2 = encoder.kin_decoder(z2_in)
            u2 = torch.cat([kin2, a1_ens, a0_ens], dim=-1) if encoder.use_action_bypass else kin2
            s2_flat = encoder.build_ctrl_state(u2, z2_in).reshape(M * N_in, -1)
            mu2, _ = actor_ema(s2_flat)
            a2_ens = torch.tanh(mu2).view(M, N_in, act_dim)

        z3, r2_log, c2_log = encoder.step_physics(z2_in, a2_ens)

        # Single stacked batched call for all 3 steps of V_lat & reward decoding (6x fewer kernel launches!)
        z_stack = torch.stack([z1, z2, z3], dim=0)                        # [3, M, N_in, latent_dim]
        v_all, vd_all = encoder.predict_v_ctrl_mean_and_diff(z_stack, val_dist)
        v1, v2, v3 = v_all[0], v_all[1], v_all[2]
        vd1, vd2, vd3 = vd_all[0], vd_all[1], vd_all[2]

        r_all = rew_dist.decode(torch.stack([r0_log, r1_log, r2_log], dim=0).float())
        r0, r1_dec, r2_dec = r_all[0], r_all[1], r_all[2]

        disc1 = gamma * c0
        disc2 = disc1 * (gamma * torch.sigmoid(c1_log.float()))
        disc3 = disc2 * (gamma * torch.sigmoid(c2_log.float()))

        g1 = r0 + disc1 * v1
        g2 = r0 + disc1 * r1_dec + disc2 * v2
        g3 = r0 + disc1 * r1_dec + disc2 * r2_dec + disc3 * v3

        g_ens = 0.35 * g1 + 0.35 * g2 + 0.30 * g3
        vd_mean = (0.35 * disc1 * vd1 + 0.35 * disc2 * vd2 + 0.30 * disc3 * vd3).mean(dim=0)
        disagree = z_stack.float().var(dim=1, unbiased=False).mean(dim=(0, -1))

    if M == 2:
        q_phys_mean = 0.75 * torch.minimum(g_ens[0], g_ens[1]) + 0.25 * g_ens.mean(dim=0)
        inv_s = 1.0 / torch.clamp(norm_scale.float(), min=0.05)
        dyn_var = ((g_ens[0] - g_ens[1]) * inv_s).pow(2)
    elif M > 2:
        q_phys_mean = 0.75 * g_ens.min(dim=0).values + 0.25 * g_ens.mean(dim=0)
        inv_s = 1.0 / torch.clamp(norm_scale.float(), min=0.05)
        dyn_var = 4.0 * g_ens.var(dim=0, unbiased=False) * (inv_s.pow(2))
    else:
        q_phys_mean = g_ens.mean(dim=0)
        inv_s = 1.0 / torch.clamp(norm_scale.float(), min=0.05)
        dyn_var = torch.zeros_like(q_phys_mean)
    q_phys_var = dyn_var + (vd_mean * inv_s).pow(2) + (
        disagree if encoder.use_pure_latent_mve else (disagree / (encoder.sphere_radius ** 2))
    )
    return q_phys_mean, q_phys_var


def _weight_norm_dim(w: torch.Tensor) -> int:
    # 2D nn.Linear has rows [out_dim, in_dim] -> dim=-1; 3D BatchedEnsembleLinear has cols [M, in_dim, out_dim] -> dim=1
    return -1 if w.ndim == 2 else 1


def collect_trunk_weight_matrices(module: nn.Module) -> List[torch.Tensor]:
    """Return hidden linear weight matrices suitable for row/col norm projection (excludes final heads & LayerNorm)."""
    mats: List[torch.Tensor] = []
    for name, sub in module.named_modules():
        if "trunk" in name and isinstance(sub, (nn.Linear, BatchedEnsembleLinear)):
            mats.append(sub.weight)
    return mats


@torch.no_grad()
def project_unit_row_norm(weights: List[torch.Tensor], eps: float = 1e-8) -> None:
    for w in weights:
        d = _weight_norm_dim(w)
        w.div_(torch.linalg.vector_norm(w, dim=d, keepdim=True) + eps)


def build_bounded_row_caps(module: nn.Module, mult: float = 2.0, min_cap: float = 1.0) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Return `(weight_param, per_output_cap)` pairs preserving gentle residual init norms (fc2 gain=0.1 -> cap=0.20)."""
    caps: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for w in collect_trunk_weight_matrices(module):
        d = _weight_norm_dim(w)
        init_rn = torch.linalg.vector_norm(w.detach(), dim=d, keepdim=True)
        caps.append((w, torch.clamp(mult * init_rn, min=min_cap)))
    return caps


def build_encoder_bounded_caps(
    encoder: CausalWorldModel, mult: float = 2.0, min_cap: float = 0.20
) -> List[Tuple[torch.Tensor, torch.Tensor, int | Tuple[int, int]]]:
    """
    Return `(weight_param, per_output_cap, norm_dim)` triples covering ALL hidden trunk & causal stem weights of
    `CausalWorldModel` (`hist_in`, `conv1..3` with exact fan-in `dim=(1, 2)`, `enc_trunk.*`, `dyn_in`, `dyn_blocks.*`,
    `kin_decoder[0]`, `v_ctrl_batched.trunk_*` / `v_ctrl_trunks.*`, `pi_lat_trunk.*`), strictly excluding all readout /
    sphere projection heads and LayerNorms.
    """
    specs: List[Tuple[torch.Tensor, int | Tuple[int, int]]] = []
    seen_ids: set[int] = set()

    def _add(w: torch.Tensor, d: int | Tuple[int, int]) -> None:
        if id(w) not in seen_ids:
            seen_ids.add(id(w))
            specs.append((w, d))

    _add(encoder.hist_in.weight, -1)
    for cv in (encoder.conv1, encoder.conv2, encoder.conv3):
        if cv is not None:
            _add(cv.weight, (1, 2))
    for w in collect_trunk_weight_matrices(encoder):
        _add(w, _weight_norm_dim(w))
    _add(encoder.dyn_in.weight, 1)
    for blk in encoder.dyn_blocks:
        _add(blk.fc1.weight, 1)
        _add(blk.fc2.weight, 1)
    if encoder.kin_decoder is not None and len(encoder.kin_decoder) > 0 and isinstance(encoder.kin_decoder[0], nn.Linear):
        _add(encoder.kin_decoder[0].weight, -1)

    caps: List[Tuple[torch.Tensor, torch.Tensor, int | Tuple[int, int]]] = []
    for w, d in specs:
        init_rn = torch.linalg.vector_norm(w.detach(), dim=d, keepdim=True)
        caps.append((w, torch.clamp(mult * init_rn, min=min_cap), d))
    return caps


@torch.no_grad()
def apply_bounded_row_norm(
    caps: List[Tuple[torch.Tensor, torch.Tensor]] | List[Tuple[torch.Tensor, torch.Tensor, int | Tuple[int, int]]],
    eps: float = 1e-8,
) -> None:
    for item in caps:
        if len(item) == 3:
            w, cap, d = item  # type: ignore[misc]
        else:
            w, cap = item  # type: ignore[misc]
            d = _weight_norm_dim(w)
        rn = torch.linalg.vector_norm(w, dim=d, keepdim=True)
        w.mul_(torch.clamp(cap / (rn + eps), max=1.0))
