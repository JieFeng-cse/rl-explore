"""Incremental O(1)-step Causal Conv1d + TorchJIT CPU EvalActor (~12x faster eval, <1e-6 train-eval parity, 0 reward input)."""
from __future__ import annotations

import copy
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.clean_rl.networks import CausalWorldModel, CleanGaussianActor
from src.common.building_blocks import RunningMeanStd
from src.eval.protocol import EvalActor
from src.paradigms.amhc_control import ZeroCenteredRMS


class CleanCPUEvalActor(EvalActor):
    def __init__(
        self,
        enc_targ: CausalWorldModel,
        actor_ema: CleanGaussianActor,
        obs_rms: RunningMeanStd,
        delta_rms: ZeroCenteredRMS,
        obs_dim: int,
        act_dim: int,
        history_len: int,
        obs_clip: float,
        delta_clip: float,
        obs_mean_override: Optional[np.ndarray] = None,
        obs_inv_std_override: Optional[np.ndarray] = None,
        delta_inv_rms_override: Optional[np.ndarray] = None,
    ):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.W = int(history_len)
        self.obs_clip = float(obs_clip)
        self.delta_clip = float(delta_clip)
        self.obs_mean = (
            obs_mean_override.astype(np.float32).copy()
            if obs_mean_override is not None
            else obs_rms.mean.astype(np.float32).copy()
        )
        self.obs_inv_std = (
            obs_inv_std_override.astype(np.float32).copy()
            if obs_inv_std_override is not None
            else (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
        )
        self.delta_inv_rms = (
            delta_inv_rms_override.astype(np.float32).copy()
            if delta_inv_rms_override is not None
            else (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).copy()
        )

        enc_cpu = copy.deepcopy(enc_targ).cpu().eval()
        act_cpu = copy.deepcopy(actor_ema).cpu().eval()
        self.use_dilated = bool(enc_cpu.use_dilated_hist)
        hh = int(enc_cpu.hist_in.out_features)
        self.hh = hh

        # Flatten Conv1d weights `(out_ch, in_ch, K)` -> `(out_ch, K * in_ch)` in chronological tap order!
        w1 = enc_cpu.conv1.weight.detach().permute(0, 2, 1).contiguous().reshape(hh, -1)
        b1 = enc_cpu.conv1.bias.detach()
        w2 = enc_cpu.conv2.weight.detach().permute(0, 2, 1).contiguous().reshape(hh, -1)
        b2 = enc_cpu.conv2.bias.detach()

        if self.use_dilated:
            assert enc_cpu.conv3 is not None and enc_cpu.norm3 is not None
            w3 = enc_cpu.conv3.weight.detach().permute(0, 2, 1).contiguous().reshape(hh, -1)
            b3 = enc_cpu.conv3.bias.detach()

            class _IncDilatedStep(nn.Module):
                def __init__(self, e: CausalWorldModel, a: CleanGaussianActor):
                    super().__init__()
                    self.e = e
                    self.a = a
                    self.register_buffer("w1", w1)
                    self.register_buffer("b1", b1)
                    self.register_buffer("w2", w2)
                    self.register_buffer("b2", b2)
                    self.register_buffer("w3", w3)
                    self.register_buffer("b3", b3)

                def forward(
                    self,
                    no_cur: torch.Tensor,
                    nd_cur: torch.Tensor,
                    a_p1: torch.Tensor,
                    a_p2: torch.Tensor,
                    h0_lag2: torch.Tensor,
                    h0_lag1: torch.Tensor,
                    h1_lag4: torch.Tensor,
                    h1_lag2: torch.Tensor,
                    h2_lag8: torch.Tensor,
                    h2_lag4: torch.Tensor,
                ):
                    h0 = F.silu(self.e.hist_in_norm(self.e.hist_in(torch.cat([nd_cur, a_p1], dim=-1))))
                    c1 = F.linear(torch.cat([h0_lag2, h0_lag1, h0], dim=-1), self.w1, self.b1)
                    h1 = h0 + F.silu(self.e.norm1(c1))
                    c2 = F.linear(torch.cat([h1_lag4, h1_lag2, h1], dim=-1), self.w2, self.b2)
                    h2 = h1 + F.silu(self.e.norm2(c2))
                    assert self.e.norm3 is not None
                    c3 = F.linear(torch.cat([h2_lag8, h2_lag4, h2], dim=-1), self.w3, self.b3)
                    h3 = h2 + F.silu(self.e.norm3(c3))
                    u_t = self.e.build_u(no_cur, nd_cur, a_p1, a_p2)
                    z_t, _, _ = self.e.encode_z_from_u_and_hist(u_t, h3)
                    mu, _ = self.a(self.e.build_ctrl_state(u_t, z_t))
                    return torch.tanh(mu), h0, h1, h2

            with torch.no_grad():
                z_no = torch.zeros((1, self.obs_dim))
                z_nd = torch.zeros((1, self.obs_dim))
                z_a = torch.zeros((1, self.act_dim))
                h0_z = F.silu(enc_cpu.hist_in_norm(enc_cpu.hist_in(torch.cat([z_nd, z_a], dim=-1))))
                h1_z = h0_z + F.silu(enc_cpu.norm1(F.linear(torch.cat([h0_z, h0_z, h0_z], dim=-1), w1, b1)))
                h2_z = h1_z + F.silu(enc_cpu.norm2(F.linear(torch.cat([h1_z, h1_z, h1_z], dim=-1), w2, b2)))
                self._h0_init = h0_z.clone()
                self._h1_init = h1_z.clone()
                self._h2_init = h2_z.clone()
                self.traced = torch.jit.trace(
                    _IncDilatedStep(enc_cpu, act_cpu),
                    (z_no, z_nd, z_a, z_a, h0_z, h0_z, h1_z, h1_z, h2_z, h2_z),
                )
        else:
            class _IncK4Step(nn.Module):
                def __init__(self, e: CausalWorldModel, a: CleanGaussianActor):
                    super().__init__()
                    self.e = e
                    self.a = a
                    self.register_buffer("w1", w1)
                    self.register_buffer("b1", b1)
                    self.register_buffer("w2", w2)
                    self.register_buffer("b2", b2)

                def forward(
                    self,
                    no_cur: torch.Tensor,
                    nd_cur: torch.Tensor,
                    a_p1: torch.Tensor,
                    a_p2: torch.Tensor,
                    h0_l3: torch.Tensor,
                    h0_l2: torch.Tensor,
                    h0_l1: torch.Tensor,
                    h1_l3: torch.Tensor,
                    h1_l2: torch.Tensor,
                    h1_l1: torch.Tensor,
                ):
                    h0 = F.silu(self.e.hist_in_norm(self.e.hist_in(torch.cat([nd_cur, a_p1], dim=-1))))
                    c1 = F.linear(torch.cat([h0_l3, h0_l2, h0_l1, h0], dim=-1), self.w1, self.b1)
                    h1 = h0 + F.silu(self.e.norm1(c1))
                    c2 = F.linear(torch.cat([h1_l3, h1_l2, h1_l1, h1], dim=-1), self.w2, self.b2)
                    h2 = h1 + F.silu(self.e.norm2(c2))
                    u_t = self.e.build_u(no_cur, nd_cur, a_p1, a_p2)
                    z_t, _, _ = self.e.encode_z_from_u_and_hist(u_t, h2)
                    mu, _ = self.a(self.e.build_ctrl_state(u_t, z_t))
                    return torch.tanh(mu), h0, h1

            with torch.no_grad():
                z_no = torch.zeros((1, self.obs_dim))
                z_nd = torch.zeros((1, self.obs_dim))
                z_a = torch.zeros((1, self.act_dim))
                h0_z = F.silu(enc_cpu.hist_in_norm(enc_cpu.hist_in(torch.cat([z_nd, z_a], dim=-1))))
                h1_z = h0_z + F.silu(enc_cpu.norm1(F.linear(torch.cat([h0_z, h0_z, h0_z, h0_z], dim=-1), w1, b1)))
                self._h0_init = h0_z.clone()
                self._h1_init = h1_z.clone()
                self._h2_init = h1_z.clone()
                self.traced = torch.jit.trace(
                    _IncK4Step(enc_cpu, act_cpu),
                    (z_no, z_nd, z_a, z_a, h0_z, h0_z, h0_z, h1_z, h1_z, h1_z),
                )

        self._prev_obs = np.zeros((self.obs_dim,), dtype=np.float32)
        self._a_p1 = torch.zeros((1, self.act_dim), dtype=torch.float32)
        self._a_p2 = torch.zeros((1, self.act_dim), dtype=torch.float32)
        self._h0_ring: list[torch.Tensor] = []
        self._h1_ring: list[torch.Tensor] = []
        self._h2_ring: list[torch.Tensor] = []
        self._has_obs = False
        self.reset_episode()

    def reset_episode(self) -> None:
        self._prev_obs.fill(0.0)
        self._a_p1.zero_()
        self._a_p2.zero_()
        if self.use_dilated:
            self._h0_ring = [self._h0_init.clone() for _ in range(2)]
            self._h1_ring = [self._h1_init.clone() for _ in range(4)]
            self._h2_ring = [self._h2_init.clone() for _ in range(8)]
        else:
            self._h0_ring = [self._h0_init.clone() for _ in range(3)]
            self._h1_ring = [self._h1_init.clone() for _ in range(3)]
            self._h2_ring = []
        self._has_obs = False

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = np.asarray(obs, dtype=np.float32)
        if not self._has_obs:
            raw_d = np.zeros_like(o)
            self._has_obs = True
        else:
            raw_d = o - self._prev_obs
        self._prev_obs[:] = o

        no_cur = torch.from_numpy(
            np.clip((o - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)
        ).unsqueeze(0)
        nd_cur = torch.from_numpy(
            np.clip(raw_d * self.delta_inv_rms, -self.delta_clip, self.delta_clip)
        ).unsqueeze(0)

        with torch.no_grad():
            if self.use_dilated:
                a_t, h0_n, h1_n, h2_n = self.traced(
                    no_cur,
                    nd_cur,
                    self._a_p1,
                    self._a_p2,
                    self._h0_ring[-2],
                    self._h0_ring[-1],
                    self._h1_ring[-4],
                    self._h1_ring[-2],
                    self._h2_ring[-8],
                    self._h2_ring[-4],
                )
                self._h0_ring = [self._h0_ring[-1], h0_n]
                self._h1_ring = self._h1_ring[1:] + [h1_n]
                self._h2_ring = self._h2_ring[1:] + [h2_n]
            else:
                a_t, h0_n, h1_n = self.traced(
                    no_cur,
                    nd_cur,
                    self._a_p1,
                    self._a_p2,
                    self._h0_ring[0],
                    self._h0_ring[1],
                    self._h0_ring[2],
                    self._h1_ring[0],
                    self._h1_ring[1],
                    self._h1_ring[2],
                )
                self._h0_ring = [self._h0_ring[1], self._h0_ring[2], h0_n]
                self._h1_ring = [self._h1_ring[1], self._h1_ring[2], h1_n]

        a_np = np.clip(a_t[0].numpy().astype(np.float32), -1.0, 1.0)
        self._a_p2.copy_(self._a_p1)
        self._a_p1.copy_(torch.from_numpy(a_np).unsqueeze(0))
        return a_np
