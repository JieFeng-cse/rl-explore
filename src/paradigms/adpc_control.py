"""ADPC: Asymmetric Dual-Pathway Causal Control (`algo_name="adpc"`).
Pathway A (Hyperspherical World Manifold): SimBaV2 Conv1d(k=4) Zero-JEPA D-PSR (`z_t in S^{d-1}`, 0.000 AC grad interference).
Pathway B (Euclidean Residual Control): SimBaTrunk + Locally-Linear PD Skip on `[p_t, sg(z_t)]` + Nyquist Vernier Retrace + Sys2/3."""
from __future__ import annotations
import argparse, copy, math, os, time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from src.baselines.simbav2_sac import (BatchedSimBaV2LERPBlock, BatchedSimBaV2ReadoutHead, BatchedSimBaV2UnitLinear, ExactSymExpCategorical, SimBaV2LERPBlock, SimBaV2ReadoutHead, SimBaV2UnitLinear, collect_projected_weights, hypersphere_norm, project_simbav2_weights)
from src.common.building_blocks import RunningMeanStd, SimBaTrunk, set_global_seed, symlog
from src.envs.suite import ALL_TASKS, TASK_SPECS, make_env
from src.eval.protocol import RESULTS_ROOT, EvalActor, evaluate_policy, save_run_result
ADPC_CKPT_DIR = RESULTS_ROOT / "adpc_ckpts"

@dataclass
class ADPCConfig:
    algo_name: str = "adpc"
    seq_len: int = 12; z_dim: int = 64; actor_hidden: int = 384; critic_hidden: int = 384; adv_hidden: int = 256
    num_blocks: int = 2; dpsr_ens: int = 3; plan_horizon: int = 3; rollout_blend: float = 0.35
    beta_unc: float = 0.15; gamma: float = 0.99; det_weight: float = 0.25
    num_bins: int = 101; symlog_max: float = 10.0; atom_scale: float = 1.0
    v_duel_bins: int = 255; v_duel_symlog_max: float = 10.5; v_duel_atom_scale: float = 0.05
    lr: float = 3e-4; input_wd: float = 1e-4; pol_ema_tau: float = 0.004; targ_ema_tau: float = 0.005
    batch_size: int = 256; iters_per_update: int = 2; num_envs: int = 8; collect_steps_per_env: int = 2
    warmup_steps: int = 4_000; recent_window_per_env: int = 3_000; recent_frac: float = 0.50; elite_frac: float = 0.15
    mem_capacity: int = 16_384; k_mem: int = 48; eval_episodes: int = 16; use_cuda_graph: bool = True

class ZeroCenteredRMS:
    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-4, clip: float = 5.0):
        self.sq_mean, self.count, self.clip = np.ones(shape, dtype=np.float64), float(epsilon), float(clip)
    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == len(self.sq_mean.shape): arr = arr[None, ...]
        bc, bsq = float(arr.shape[0]), np.mean(np.square(arr), axis=0)
        self.sq_mean, self.count = np.maximum((self.sq_mean * self.count + bsq * bc) / (self.count + bc), 1e-6), self.count + bc

def scale_grad(x: torch.Tensor, lam: float) -> torch.Tensor: return x if lam >= 1.0 else (lam * x + (1.0 - lam) * x.detach())
def _capture_graph(fn: Callable[[], None]) -> torch.cuda.CUDAGraph:
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g

def batched_spd_cg_solve(a_mat: torch.Tensor, b_vec: torch.Tensor, iters: int = 4) -> torch.Tensor:
    x, r = torch.zeros_like(b_vec), b_vec.clone(); p, rs_old = r.clone(), torch.sum(r * r, dim=1, keepdim=True)
    for _ in range(iters):
        ap = torch.bmm(a_mat, p); alpha = rs_old / (torch.sum(p * ap, dim=1, keepdim=True) + 1e-8)
        x, r = x + alpha * p, r - alpha * ap; rs_new = torch.sum(r * r, dim=1, keepdim=True)
        p, rs_old = r + (rs_new / (rs_old + 1e-8)) * p, rs_new
    return x

class LinearCategorical(nn.Module):
    def __init__(self, num_bins: int = 101, vmax: float = 4.0, smooth_eps: float = 0.02):
        super().__init__()
        self.num_bins, self.vmin, self.vmax, self.smooth_eps = int(num_bins), -float(vmax), float(vmax), float(smooth_eps)
        self.step = (self.vmax - self.vmin) / float(self.num_bins - 1); self.register_buffer("atom_values", torch.linspace(self.vmin, self.vmax, self.num_bins))
    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pos = (torch.clamp(x.detach(), self.vmin, self.vmax) - self.vmin) / self.step
        lo = torch.clamp(pos.floor().long(), 0, self.num_bins - 2); hi, f = lo + 1, torch.clamp(pos - lo.float(), 0.0, 1.0).unsqueeze(-1)
        p = torch.zeros((*x.shape, self.num_bins), dtype=x.dtype, device=x.device); p.scatter_add_(-1, lo.unsqueeze(-1), 1.0 - f); p.scatter_add_(-1, hi.unsqueeze(-1), f)
        if self.smooth_eps > 0.0: p = (1.0 - self.smooth_eps) * p + (0.5 * self.smooth_eps) * (torch.cat([p[..., :1], p[..., :-1]], dim=-1) + torch.cat([p[..., 1:], p[..., -1:]], dim=-1))
        return p
    def decode(self, logits: torch.Tensor) -> torch.Tensor: return torch.sum(F.softmax(logits, dim=-1) * self.atom_values, dim=-1)
    def ce_from_probs(self, logits: torch.Tensor, tgt_p: torch.Tensor) -> torch.Tensor: return -torch.sum(tgt_p * F.log_softmax(logits, dim=-1), dim=-1).mean()
    def loss_masked(self, logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (-torch.sum(self.encode(target) * F.log_softmax(logits, dim=-1), dim=-1).mean(dim=-1) * mask).sum() / (mask.sum() + 1e-6)

class CausalConv1dMixer(nn.Module):
    def __init__(self, d_model: int, alpha_init: float, kernel_size: int = 4):
        super().__init__()
        self.pad, p_init, p_scale = int(kernel_size - 1), 1.0 / math.sqrt(float(d_model)), math.sqrt(float(d_model))
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, bias=False)
        w = torch.empty(d_model, d_model * kernel_size); nn.init.orthogonal_(w, gain=1.0)
        self.conv.weight.data.copy_((w / (torch.linalg.vector_norm(w, dim=-1, keepdim=True) + 1e-8)).view(d_model, d_model, kernel_size))
        self.s_conv, self.o_proj, self.alpha_const, self.alpha_param = math.sqrt(2.0 * float(d_model)), SimBaV2UnitLinear(d_model, d_model), float(alpha_init) * p_scale, nn.Parameter(torch.full((d_model,), p_init))
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        g = hypersphere_norm(self.o_proj(F.silu(self.s_conv * self.conv(torch.cat([h[:, :1, :].expand(-1, self.pad, -1), h], dim=1).transpose(1, 2)).transpose(1, 2))))
        return hypersphere_norm(h + (self.alpha_const * self.alpha_param) * (g - h))

class HybridCausalEncoder(nn.Module):
    """Pathway A: 2-Layer SimBaV2 `CausalConv1dMixer(k=4)` -> `z_t in S^{d-1}` (NO SSM blur!)."""
    def __init__(self, obs_dim: int, act_dim: int, cfg: ADPCConfig):
        super().__init__()
        self.obs_dim, self.act_dim, self.z_dim = int(obs_dim), int(act_dim), int(cfg.z_dim); D, in_d = self.z_dim, 2 * self.obs_dim + self.act_dim + 2
        self.co, self.ck = max(3.0, 0.40 * math.sqrt(float(obs_dim))), max(3.0, 0.40 * math.sqrt(float(obs_dim + act_dim)))
        self.wo, self.wk, self.tok_proj, self.cur_proj = math.sqrt(0.55), math.sqrt(0.45), nn.Linear(in_d, D), nn.Linear(in_d, D)
        for m in (self.tok_proj, self.cur_proj): nn.init.orthogonal_(m.weight, gain=1.0); nn.init.zeros_(m.bias); m.weight._use_input_wd = True  # type: ignore[attr-defined]
        self.conv1, self.ffn1, self.conv2, self.ffn2 = CausalConv1dMixer(D, 0.20, 4), SimBaV2LERPBlock(D, D, 0.20), CausalConv1dMixer(D, 0.20, 4), SimBaV2LERPBlock(D, D, 0.20)
        self.alpha_cur_c, self.alpha_cur_p = 0.35 * math.sqrt(float(D)), nn.Parameter(torch.full((D,), 1.0 / math.sqrt(float(D))))
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        co, ck = torch.full((*tokens.shape[:-1], 1), self.co, dtype=tokens.dtype, device=tokens.device), torch.full((*tokens.shape[:-1], 1), self.ck, dtype=tokens.dtype, device=tokens.device)
        x_sph = torch.cat([self.wo * hypersphere_norm(torch.cat([tokens[..., : self.obs_dim], co], dim=-1)), self.wk * hypersphere_norm(torch.cat([tokens[..., self.obs_dim :], ck], dim=-1))], dim=-1)
        h, u_cur = self.ffn2(self.conv2(self.ffn1(self.conv1(hypersphere_norm(self.tok_proj(x_sph)))))), hypersphere_norm(self.cur_proj(x_sph[:, -1, :]))
        return hypersphere_norm(h[:, -1, :] + (self.alpha_cur_c * self.alpha_cur_p) * (u_cur - h[:, -1, :]))

class BatchedDualSphereTrunk(nn.Module):
    def __init__(self, ens: int, s_dim: int, a_dim: int, hidden_dim: int, num_blocks: int = 2):
        super().__init__()
        self.ca, self.inv_rt2, in_d, self.p_scale = math.sqrt(float(a_dim)), 1.0 / math.sqrt(2.0), s_dim + a_dim + 1, math.sqrt(float(hidden_dim))
        self.proj, self.in_sc = BatchedSimBaV2UnitLinear(ens, in_d, hidden_dim), nn.Parameter(torch.full((ens, 1, hidden_dim), 1.0 / self.p_scale))
        self.blocks = nn.ModuleList([BatchedSimBaV2LERPBlock(ens, hidden_dim, hidden_dim, alpha_init=1.0 / float(num_blocks + 1)) for _ in range(num_blocks)])
    def forward(self, s_e: torch.Tensor, a_e: torch.Tensor) -> torch.Tensor:
        xa = hypersphere_norm(torch.cat([a_e, torch.full((*a_e.shape[:-1], 1), self.ca, dtype=a_e.dtype, device=a_e.device)], dim=-1))
        h = hypersphere_norm(self.proj(self.inv_rt2 * torch.cat([s_e, xa], dim=-1)) * (self.in_sc * self.p_scale))
        for blk in self.blocks: h = blk(h)
        return h

class ActionGroundedDPSR(nn.Module):
    """Pathway A: M=3 Dual-Sphere (`ca = sqrt(d_a)`) Zero-JEPA D-PSR on `S^{d-1}` with Dual-Resolution Latent Value Mirrors."""
    def __init__(self, obs_dim: int, act_dim: int, cfg: ADPCConfig):
        super().__init__()
        self.ens, self.z_dim, self.act_dim = int(cfg.dpsr_ens), int(cfg.z_dim), int(act_dim); D = self.z_dim
        self.act_dist = LinearCategorical(65, 1.0, 0.02)
        self.rew_dist = ExactSymExpCategorical(num_bins=151, symlog_max=10.0, atom_scale=0.02, smooth_eps=0.02)
        self.drift_blk, self.drift_head = BatchedSimBaV2LERPBlock(self.ens, D, D, 0.50), BatchedSimBaV2ReadoutHead(self.ens, D, D, init_scale=0.10)
        self.dyn_trunk = BatchedDualSphereTrunk(self.ens, D, act_dim, D, num_blocks=2)
        self.steer_head, self.do_head = BatchedSimBaV2ReadoutHead(self.ens, D, D, init_scale=0.10), BatchedSimBaV2ReadoutHead(self.ens, D, 2 * obs_dim, init_scale=0.05)
        self.rew_head, self.cont_head = BatchedSimBaV2ReadoutHead(self.ens, D, 453, init_scale=0.0), BatchedSimBaV2ReadoutHead(self.ens, D, 3, init_scale=0.04, init_bias=2.8)
        self.inv_proj, self.inv_sc = SimBaV2UnitLinear(2 * D + 3, D), nn.Parameter(torch.full((D,), 1.0 / math.sqrt(float(D))))
        self.inv_blk, self.inv_out = SimBaV2LERPBlock(D, D, 0.50), SimBaV2ReadoutHead(D, act_dim * 65, init_scale=0.03)
        self.v_lat_blk, self.v_lat_head = BatchedSimBaV2LERPBlock(2, D, D, 0.50), BatchedSimBaV2ReadoutHead(2, D, cfg.num_bins, init_scale=0.01)
        self.vd_lat_blk, self.vd_lat_head = BatchedSimBaV2LERPBlock(2, D, D, 0.50), BatchedSimBaV2ReadoutHead(2, D, cfg.v_duel_bins, init_scale=0.0)
        self.pi_lat_blk, self.pi_lat_head = SimBaV2LERPBlock(D, D, 0.50), SimBaV2ReadoutHead(D, act_dim, init_scale=0.02)
    def set_inv_grad(self, flag: bool) -> None:
        for m in (self.inv_proj, self.inv_blk, self.inv_out): m.requires_grad_(flag)
        self.inv_sc.requires_grad_(flag)
    def pi_lat_action(self, z: torch.Tensor) -> torch.Tensor: return torch.tanh(self.pi_lat_head(self.pi_lat_blk(z)))
    def v_lat_logits(self, z: torch.Tensor) -> torch.Tensor: return self.v_lat_head(self.v_lat_blk(z.unsqueeze(0).expand(2, -1, -1) if z.ndim == 2 else z))
    def vd_lat_logits(self, z: torch.Tensor) -> torch.Tensor: return self.vd_lat_head(self.vd_lat_blk(z.unsqueeze(0).expand(2, -1, -1) if z.ndim == 2 else z))
    def min_v_lat(self, z: torch.Tensor, dist: ExactSymExpCategorical) -> torch.Tensor:
        vm = dist.decode(self.v_lat_logits(z.reshape(-1, self.z_dim))); return (0.75 * torch.minimum(vm[0], vm[1]) + 0.125 * (vm[0] + vm[1])).view(z.shape[:-1])
    def cons_vd_lat(self, z: torch.Tensor, dist: ExactSymExpCategorical) -> torch.Tensor:
        vm = dist.decode(self.vd_lat_logits(z.reshape(-1, self.z_dim))); return (0.75 * torch.minimum(vm[0], vm[1]) + 0.125 * (vm[0] + vm[1])).view(z.shape[:-1])
    def steer_base(self, z: torch.Tensor, a_bar: torch.Tensor) -> torch.Tensor:
        z_e = z.unsqueeze(0).expand(self.ens, -1, -1) if z.ndim == 2 else z
        return self.steer_head(self.dyn_trunk(z_e, a_bar.unsqueeze(0).expand(self.ens, -1, -1) if a_bar.ndim == 2 else a_bar))
    def forward_ens(self, z: torch.Tensor, a: torch.Tensor, a_bar: Optional[torch.Tensor] = None, pre_g_base: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_e = z.unsqueeze(0).expand(self.ens, -1, -1) if z.ndim == 2 else z
        a_e = a.unsqueeze(0).expand(self.ens, -1, -1) if a.ndim == 2 else a
        if pre_g_base is not None: g_base = pre_g_base
        else:
            with torch.no_grad():
                ab_e = self.pi_lat_action(z_e.detach().reshape(-1, self.z_dim)).view_as(a_e) if a_bar is None else (a_bar.unsqueeze(0).expand_as(a_e) if a_bar.ndim == 2 else a_bar).detach()
                g_base = self.steer_head(self.dyn_trunk(z_e.detach(), ab_e))
        h = self.dyn_trunk(z_e, a_e)
        zn = hypersphere_norm(z_e + 0.35 * (self.drift_head(self.drift_blk(z_e)) + (self.steer_head(h) - g_base)))
        return zn, self.do_head(h), self.rew_head(h).view(self.ens, z_e.shape[1], 3, -1), self.cont_head(h)
    def inverse_logits(self, z0: torch.Tensor, zk: torch.Tensor, k_idx: int) -> torch.Tensor:
        koh = torch.zeros((z0.shape[0], 3), dtype=z0.dtype, device=z0.device); koh[:, k_idx] = 1.0 / math.sqrt(3.0)
        x = hypersphere_norm(torch.cat([z0, hypersphere_norm(zk - z0), koh], dim=-1))
        return self.inv_out(self.inv_blk(hypersphere_norm(self.inv_proj(x) * (self.inv_sc * math.sqrt(float(self.z_dim)))))).view(z0.shape[0], self.act_dim, 65)

class DualSphereCategoricalCritic(nn.Module):
    """Pathway B: Exact PCHD SimBaTrunk Twin 101-Bin Base Utility + Self-Bootstrapped 255-Bin Dueling & 101-Bin Vernier Advantage."""
    def __init__(self, obs_dim: int, d_p: int, z_dim: int, act_dim: int, cfg: ADPCConfig):
        super().__init__()
        hid, ahid, s_dim = int(cfg.critic_hidden), int(cfg.adv_hidden), int(d_p) + int(z_dim)
        self.d_p, self.rz = int(d_p), math.sqrt(min(32.0, 0.65 * float(d_p)))
        self.q_t1, self.q_h1 = SimBaTrunk(s_dim + act_dim, hid, cfg.num_blocks, False), nn.Linear(hid, cfg.num_bins)
        self.q_t2, self.q_h2 = SimBaTrunk(s_dim + act_dim, hid, cfg.num_blocks, False), nn.Linear(hid, cfg.num_bins)
        for hd in (self.q_h1, self.q_h2): nn.init.orthogonal_(hd.weight, gain=0.01); nn.init.zeros_(hd.bias)
        self.vd_t1, self.vd_h1 = SimBaTrunk(s_dim, ahid, cfg.num_blocks, False), nn.Linear(ahid, cfg.v_duel_bins)
        self.vd_t2, self.vd_h2 = SimBaTrunk(s_dim, ahid, cfg.num_blocks, False), nn.Linear(ahid, cfg.v_duel_bins)
        self.adv_t1, self.adv_h1 = SimBaTrunk(s_dim + act_dim, ahid, cfg.num_blocks, False), nn.Linear(ahid, 101)
        self.adv_t2, self.adv_h2 = SimBaTrunk(s_dim + act_dim, ahid, cfg.num_blocks, False), nn.Linear(ahid, 101)
        for hd in (self.vd_h1, self.vd_h2, self.adv_h1, self.adv_h2): nn.init.zeros_(hd.weight); nn.init.zeros_(hd.bias)
    def base_parameters(self) -> List[nn.Parameter]:
        return list(self.q_t1.parameters()) + list(self.q_h1.parameters()) + list(self.q_t2.parameters()) + list(self.q_h2.parameters())
    def duel_parameters(self) -> List[nn.Parameter]:
        return list(self.vd_t1.parameters()) + list(self.vd_h1.parameters()) + list(self.vd_t2.parameters()) + list(self.vd_h2.parameters()) + list(self.adv_t1.parameters()) + list(self.adv_h1.parameters()) + list(self.adv_t2.parameters()) + list(self.adv_h2.parameters())
    def _prep_s(self, s: torch.Tensor) -> torch.Tensor: return torch.cat([s[:, : self.d_p], self.rz * s[:, self.d_p :]], dim=-1)
    def forward_q_logits(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xa = torch.cat([self._prep_s(s), a], dim=-1); return self.q_h1(self.q_t1(xa)), self.q_h2(self.q_t2(xa))
    def forward_duel_logits(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._prep_s(s); xa = torch.cat([x, a], dim=-1)
        return self.vd_h1(self.vd_t1(x)), self.vd_h2(self.vd_t2(x)), self.adv_h1(self.adv_t1(xa)), self.adv_h2(self.adv_t2(xa))
    def q_pair(self, s: torch.Tensor, a: torch.Tensor, val_dist: ExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.forward_q_logits(s, a); return torch.stack([val_dist.decode(l1), val_dist.decode(l2)], dim=0)
    def min_q(self, s: torch.Tensor, a: torch.Tensor, val_dist: ExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.forward_q_logits(s, a); return torch.minimum(val_dist.decode(l1), val_dist.decode(l2))
    def actor_q(self, s: torch.Tensor, a: torch.Tensor, val_dist: ExactSymExpCategorical) -> torch.Tensor:
        l1, l2 = self.forward_q_logits(s, a); u1, u2 = val_dist.decode(l1), val_dist.decode(l2)
        return 0.75 * torch.minimum(u1, u2) + 0.125 * (u1 + u2)
    def target_v_duel(self, s: torch.Tensor, vd_dist: ExactSymExpCategorical) -> torch.Tensor:
        x = self._prep_s(s); return torch.minimum(vd_dist.decode(self.vd_h1(self.vd_t1(x))), vd_dist.decode(self.vd_h2(self.vd_t2(x))))
    def cons_adv(self, s: torch.Tensor, a: torch.Tensor, adv_dist: LinearCategorical) -> torch.Tensor:
        xa = torch.cat([self._prep_s(s), a], dim=-1); a1, a2 = adv_dist.decode(self.adv_h1(self.adv_t1(xa))), adv_dist.decode(self.adv_h2(self.adv_t2(xa)))
        return 0.75 * torch.minimum(a1, a2) + 0.125 * (a1 + a2)
    def centered_adv_unit(self, s: torch.Tensor, a: torch.Tensor, a_ref: torch.Tensor, adv_dist: LinearCategorical) -> torch.Tensor:
        with torch.no_grad(): ar = self.cons_adv(s.detach(), a_ref.detach(), adv_dist)
        return self.cons_adv(s, a, adv_dist) - ar

class TrustRegionPolicyHead(nn.Module):
    """Pathway B: Exact PCHD Locally-Linear PD/Queue Skip + SimBaTrunk Residual Policy."""
    def __init__(self, obs_dim: int, d_p: int, z_dim: int, act_dim: int, cfg: ADPCConfig):
        super().__init__()
        hid, s_dim = int(cfg.actor_hidden), int(d_p) + int(z_dim); self.d_p, self.rz = int(d_p), math.sqrt(min(32.0, 0.65 * float(d_p)))
        self.fc_pd = nn.Linear(d_p, act_dim); self.trunk = SimBaTrunk(s_dim, hid, cfg.num_blocks, sphere_norm=False)
        self.mean_head, self.std_head = nn.Linear(hid, act_dim), nn.Linear(hid, act_dim)
        nn.init.orthogonal_(self.fc_pd.weight, gain=0.02); nn.init.zeros_(self.fc_pd.bias)
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01); nn.init.zeros_(self.mean_head.bias)
        nn.init.orthogonal_(self.std_head.weight, gain=0.01); nn.init.constant_(self.std_head.bias, -0.4)
    def forward_trunk(self, s: torch.Tensor) -> torch.Tensor:
        return self.trunk(torch.cat([s[:, : self.d_p], self.rz * s[:, self.d_p :]], dim=-1))
    def forward(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.forward_trunk(s)
        return self.fc_pd(s[:, : self.d_p]) + self.mean_head(h), torch.clamp(self.std_head(h), -5.0, 1.5)
    def det_action(self, s: torch.Tensor) -> torch.Tensor: return torch.tanh(self.forward(s)[0])
    @torch.no_grad()
    def act_deterministic(self, s: torch.Tensor) -> torch.Tensor: return torch.tanh(self.forward(s)[0])
    def sample_both(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, lstd = self.forward(s); eps = torch.randn_like(mu); u = mu + eps * lstd.exp()
        lp = -0.5 * (eps.pow(2) + 2.0 * lstd + math.log(2.0 * math.pi)) - 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        return torch.tanh(u), torch.tanh(mu), lp.mean(dim=-1), lstd

class LiveEpisodicSurpriseMemory(nn.Module):
    def __init__(self, z_dim: int, act_dim: int, cap: int = 16_384, k_mem: int = 48):
        super().__init__()
        self.cap, self.z_dim, self.act_dim, self.k_mem, self.ptr, self.size = int(cap), int(z_dim), int(act_dim), min(int(k_mem), int(cap)), 0, 0
        for nm, shp in (("mem_z", (self.cap, self.z_dim)), ("mem_a", (self.cap, self.act_dim)), ("mem_res", (self.cap,)), ("mem_mask", (self.cap,)), ("mem_count", ())):
            self.register_buffer(nm, torch.zeros(shp, dtype=torch.float32))
        self.register_buffer("resid_std", torch.tensor(0.10, dtype=torch.float32)); self.register_buffer("eye_k", torch.eye(self.k_mem, dtype=torch.float32).unsqueeze(0))
    @torch.no_grad()
    def insert_batch(self, z: torch.Tensor, a: torch.Tensor, delta_u_res: torch.Tensor) -> None:
        zt = hypersphere_norm(z.detach().to(self.mem_z.device, dtype=torch.float32).reshape(-1, self.z_dim))
        at, rt = a.detach().to(self.mem_a.device, dtype=torch.float32).reshape(-1, self.act_dim), delta_u_res.detach().to(self.mem_res.device, dtype=torch.float32).reshape(-1)
        n = int(zt.shape[0])
        if n == 0: return
        if n > self.cap: zt, at, rt, n = zt[-self.cap :], at[-self.cap :], rt[-self.cap :], self.cap
        end = self.ptr + n
        if end <= self.cap:
            self.mem_z[self.ptr : end].copy_(zt); self.mem_a[self.ptr : end].copy_(at); self.mem_res[self.ptr : end].copy_(rt); self.mem_mask[self.ptr : end].fill_(1.0)
        else:
            f = self.cap - self.ptr
            self.mem_z[self.ptr :].copy_(zt[:f]); self.mem_z[: n - f].copy_(zt[f:]); self.mem_a[self.ptr :].copy_(at[:f]); self.mem_a[: n - f].copy_(at[f:])
            self.mem_res[self.ptr :].copy_(rt[:f]); self.mem_res[: n - f].copy_(rt[f:]); self.mem_mask[self.ptr :].fill_(1.0); self.mem_mask[: n - f].fill_(1.0)
        self.ptr, self.size = end % self.cap, min(self.size + n, self.cap); self.mem_count.fill_(float(self.size))
        if self.size >= 8: self.resid_std.copy_(torch.clamp(self.mem_res[: self.size].std(), min=1e-3))
    @torch.no_grad()
    def fit_local_woodbury(self, query_z: torch.Tensor, s_ret: torch.Tensor) -> Dict[str, torch.Tensor]:
        d_f = float(self.z_dim)
        sims, idx = torch.topk((query_z @ self.mem_z.T) - 2.5 * (1.0 - self.mem_mask.unsqueeze(0)), k=self.k_mem, dim=-1)
        nb_z, nb_a, nb_res = self.mem_z[idx], self.mem_a[idx], self.mem_res[idx]
        w = F.softmax(18.0 * (sims - sims.max(dim=-1, keepdim=True).values), dim=-1)
        res_bar = torch.sum(w * nb_res, dim=-1, keepdim=True); var_loc = torch.sum(w * (nb_res - res_bar).pow(2), dim=-1, keepdim=True)
        sig_loc = torch.sqrt(var_loc + 1e-6) + 0.05 * self.resid_std + 1e-4
        z_bar, a_bar, sw = torch.bmm(w.unsqueeze(1), nb_z).squeeze(1), torch.bmm(w.unsqueeze(1), nb_a).squeeze(1), torch.sqrt(w + 1e-8)
        hat_z = sw.unsqueeze(-1) * ((nb_z - z_bar.unsqueeze(1)) * math.sqrt(d_f))
        hat_a = sw.unsqueeze(-1) * ((nb_a - a_bar.unsqueeze(1)) * (0.65 * math.sqrt(d_f / float(max(self.act_dim, 1)))))
        hat_y = (sw * torch.clamp((nb_res - res_bar) / sig_loc, -4.0, 4.0)).unsqueeze(-1)
        gram = torch.bmm(hat_z, hat_z.transpose(1, 2)) + torch.bmm(hat_a, hat_a.transpose(1, 2))
        reg_gram = gram + (0.25 + 0.04 * gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)) * self.eye_k
        alpha_r = batched_spd_cg_solve(reg_gram, hat_y, iters=4) if reg_gram.is_cuda else torch.linalg.solve(reg_gram, hat_y)
        g_z_raw = torch.bmm(hat_z.transpose(1, 2), alpha_r).squeeze(-1) * math.sqrt(d_f)
        g_z_tan = g_z_raw - torch.sum(g_z_raw * query_z, dim=-1, keepdim=True) * query_z
        gz_n, max_gz = torch.linalg.vector_norm(g_z_tan, dim=-1, keepdim=True) + 1e-8, 2.5 * math.sqrt(d_f)
        g_z, g_a = sig_loc * (g_z_tan * (max_gz * torch.tanh(gz_n / max_gz) / gz_n)), sig_loc * torch.bmm(hat_a.transpose(1, 2), alpha_r).squeeze(-1)
        du_0 = (res_bar + torch.sum(g_z * (query_z - z_bar), dim=-1, keepdim=True)).squeeze(-1)
        g_dens = torch.clamp((sims[:, : min(16, self.k_mem)].mean(dim=-1) - 0.75) / 0.15, 0.0, 1.0)
        g_surp = torch.clamp((res_bar.squeeze(-1).abs() + torch.sqrt(var_loc.squeeze(-1) + 1e-8)) / (0.30 * s_ret + 0.35), 0.0, 1.0)
        return {"du_0": du_0, "g_a": g_a, "a_bar": a_bar, "gamma_mem": 0.45 * (self.mem_count >= 64.0).to(query_z.dtype) * g_dens * g_surp}

class ADPCAgent(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, cfg: ADPCConfig):
        super().__init__()
        self.obs_dim, self.act_dim, self.cfg, self.d_p = int(obs_dim), int(act_dim), cfg, 2 * int(obs_dim) + 2 * int(act_dim)
        self.s_dim = self.d_p + int(cfg.z_dim)
        self.val_dist = ExactSymExpCategorical(cfg.num_bins, cfg.symlog_max, cfg.atom_scale, 0.04)
        self.v_duel_dist = ExactSymExpCategorical(cfg.v_duel_bins, cfg.v_duel_symlog_max, cfg.v_duel_atom_scale, 0.02)
        self.adv_dist = LinearCategorical(101, 4.0, 0.02)
        self.encoder, self.dpsr = HybridCausalEncoder(obs_dim, act_dim, cfg), ActionGroundedDPSR(obs_dim, act_dim, cfg)
        self.critic, self.policy = DualSphereCategoricalCritic(obs_dim, self.d_p, cfg.z_dim, act_dim, cfg), TrustRegionPolicyHead(obs_dim, self.d_p, cfg.z_dim, act_dim, cfg)
        self.memory, self._dpsr_params = LiveEpisodicSurpriseMemory(cfg.z_dim, act_dim, cap=cfg.mem_capacity, k_mem=cfg.k_mem), list(self.dpsr.parameters())
        self.register_buffer("unc_ema", torch.tensor(0.02, dtype=torch.float32))
    def ctrl_state(self, tokens: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.cat([tokens[:, -1, : 2 * self.obs_dim], tokens[:, -1, 2 * self.obs_dim :], tokens[:, -2, 2 * self.obs_dim :], hypersphere_norm(z.detach())], dim=-1)
    @torch.no_grad()
    def update_episodic_memory(self, z: torch.Tensor, a: torch.Tensor, realized_return: torch.Tensor, s_ctrl: Optional[torch.Tensor] = None, predicted_q: Optional[torch.Tensor] = None, crit_ref: Optional[DualSphereCategoricalCritic] = None) -> None:
        dev = self.unc_ema.device; cr = self.critic if crit_ref is None else crit_ref
        zt, at, yt = z.to(dev, dtype=torch.float32).reshape(-1, self.cfg.z_dim), a.to(dev, dtype=torch.float32).reshape(-1, self.act_dim), realized_return.to(dev, dtype=torch.float32).reshape(-1)
        qp = predicted_q.to(dev, dtype=torch.float32).reshape(-1) if predicted_q is not None else (cr.min_q(s_ctrl.to(dev, dtype=torch.float32).reshape(-1, self.s_dim), at, self.val_dist).reshape(-1) if s_ctrl is not None else self.dpsr.min_v_lat(zt, self.val_dist).reshape(-1))
        self.memory.insert_batch(zt, at, yt - qp)
    def eval_3step_dual_rollout(self, z_start: torch.Tensor, a0_2b: torch.Tensor, a_bar0_2b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B2, H, M, dz_f = a0_2b.shape[0], self.cfg.plan_horizon, self.cfg.dpsr_ens, float(self.cfg.z_dim)
        ze = z_start.unsqueeze(0).expand(M, -1, -1)
        with torch.no_grad(): gb0 = self.dpsr.steer_base(ze.detach(), a_bar0_2b)
        alive, ret = torch.ones((M, B2), dtype=z_start.dtype, device=z_start.device), torch.zeros((M, B2), dtype=z_start.dtype, device=z_start.device)
        unc = torch.zeros((B2,), dtype=z_start.dtype, device=z_start.device)
        gb_acc, gd_acc, w_h = torch.zeros((M, B2), dtype=z_start.dtype, device=z_start.device), torch.zeros((M, B2), dtype=z_start.dtype, device=z_start.device), (0.35, 0.35, 0.30)
        for h in range(H):
            zin = ze if h == 0 else scale_grad(ze, 0.85)
            ac = a0_2b if h == 0 else self.dpsr.pi_lat_action(zin.reshape(M * B2, self.cfg.z_dim)).view(M, B2, self.act_dim)
            zn, _, r_l, c_l = self.dpsr.forward_ens(zin, ac, pre_g_base=gb0 if h == 0 else None)
            ret = ret + (self.cfg.gamma ** h) * alive * self.dpsr.rew_dist.decode(r_l[:, :, 0])
            alive, unc, ze = alive * torch.sigmoid(c_l[:, :, 0]), unc + dz_f * zn.var(dim=0, unbiased=False).mean(dim=-1), zn
            wh, z_ev = (w_h[h] if h < 3 else 1.0 / float(H)), scale_grad(ze, 0.85)
            disc_next = (self.cfg.gamma ** (h + 1)) * alive
            gb_acc = gb_acc + wh * (ret + disc_next * self.dpsr.min_v_lat(z_ev, self.val_dist))
            gd_acc = gd_acc + wh * (ret + disc_next * self.dpsr.cons_vd_lat(z_ev, self.v_duel_dist))
        return gb_acc.mean(dim=0), gd_acc.mean(dim=0), unc / float(H)
    def deliberate_sys2_sys3(self, s0: torch.Tensor, z0: torch.Tensor, pol_net: TrustRegionPolicyHead, crit_net: DualSphereCategoricalCritic, s_ret: torch.Tensor, s_a: torch.Tensor, steps: int = 2) -> torch.Tensor:
        B, H, M, dz_f = z0.shape[0], self.cfg.plan_horizon, self.cfg.dpsr_ens, float(self.cfg.z_dim)
        s_eff = torch.clamp(s_ret, min=0.12); sa_c = torch.clamp(s_a, min=0.01)
        leaf_p = self._dpsr_params + list(crit_net.parameters()); prev_fl = [p.requires_grad for p in leaf_p]
        for p in leaf_p: p.requires_grad_(False)
        try:
            with torch.no_grad():
                a0_ref = pol_net.act_deterministic(s0); a_list, g_bases, zp = [a0_ref], [], z0.unsqueeze(0).expand(M, -1, -1)
                for h in range(H):
                    gb = self.dpsr.steer_base(zp, a_list[-1]); g_bases.append(gb)
                    if h + 1 < H:
                        zp = self.dpsr.forward_ens(zp, a_list[-1], pre_g_base=gb)[0]
                        a_list.append(self.dpsr.pi_lat_action(hypersphere_norm(zp.mean(dim=0))))
                a_init, mem_q = torch.stack(a_list, dim=1), self.memory.fit_local_woodbury(z0, s_ret)
                ar0 = crit_net.cons_adv(s0.detach(), a0_ref.detach(), self.adv_dist)
                q0_base = crit_net.min_q(s0, a0_ref, self.val_dist)
            def _eval_seq(a_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                q0 = crit_net.min_q(s0, a_seq[:, 0], self.val_dist) + 0.35 * sa_c * (crit_net.cons_adv(s0, a_seq[:, 0], self.adv_dist) - ar0)
                ze, alive, ret, unc = z0.unsqueeze(0).expand(M, -1, -1), torch.ones((M, B), dtype=z0.dtype, device=z0.device), torch.zeros((M, B), dtype=z0.dtype, device=z0.device), torch.zeros((B,), dtype=z0.dtype, device=z0.device)
                for h in range(H):
                    zn, _, r_l, c_l = self.dpsr.forward_ens(ze, a_seq[:, h], pre_g_base=g_bases[h])
                    ret = ret + (self.cfg.gamma ** h) * alive * self.dpsr.rew_dist.decode(r_l[:, :, 0])
                    alive, unc, ze = alive * torch.sigmoid(c_l[:, :, 0]), unc + dz_f * zn.var(dim=0, unbiased=False).mean(dim=-1), zn
                jv = 0.70 * q0 + 0.30 * (ret + (self.cfg.gamma ** H) * alive * self.dpsr.min_v_lat(ze, self.val_dist)).mean(dim=0) - self.cfg.beta_unc * s_eff * unc
                jm = jv + mem_q["gamma_mem"] * (mem_q["du_0"] + torch.sum(mem_q["g_a"] * (a_seq[:, 0] - mem_q["a_bar"]), dim=-1))
                return jm, q0
            a_cur, rho, j0 = a_init.clone(), 0.06, torch.zeros((B,), dtype=z0.dtype, device=z0.device)
            with torch.enable_grad():
                for ki in range(steps):
                    a_var = a_cur.detach().requires_grad_(True); jm, _ = _eval_seq(a_var)
                    if ki == 0: j0 = jm.detach()
                    (g,) = torch.autograd.grad(jm.sum(), a_var, create_graph=False)
                    gn = torch.linalg.vector_norm(g.reshape(B, -1), dim=-1, keepdim=True).unsqueeze(-1) + 1e-6
                    a_cur = torch.clamp(torch.clamp(a_var.detach() + 0.035 * (g / gn) * math.sqrt(float(H * self.act_dim)), a_init - rho, a_init + rho), -1.0, 1.0)
            with torch.no_grad():
                jf, q0_f = _eval_seq(a_cur)
                return torch.where(((jf >= (j0 + 0.005 * s_eff)) & (q0_f >= (q0_base - 0.05 * sa_c))).unsqueeze(-1), a_cur[:, 0], a_init[:, 0])
        finally:
            for p, fl in zip(leaf_p, prev_fl): p.requires_grad_(fl)

def collect_all_unit_weights(module: nn.Module) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    row_w, col_w = collect_projected_weights(module)
    return row_w, col_w, [sub.conv.weight for sub in module.modules() if isinstance(sub, CausalConv1dMixer)]

@torch.no_grad()
def project_all_unit_weights(row_w: List[torch.Tensor], col_w: List[torch.Tensor], conv_w: List[torch.Tensor]) -> None:
    project_simbav2_weights(row_w, col_w)
    for cw in conv_w: flat = cw.view(cw.shape[0], -1); flat.div_(torch.linalg.vector_norm(flat, dim=-1, keepdim=True).clamp_min(1e-8))

class ADPCTrajectoryBuffer:
    def __init__(self, num_envs: int, cap: int, obs_dim: int, act_dim: int, cfg: ADPCConfig, device: torch.device):
        self.num_envs, self.cap, self.obs_dim, self.act_dim, self.L, self.gamma, self.cfg, self.device = int(num_envs), int(cap), int(obs_dim), int(act_dim), int(cfg.seq_len), float(cfg.gamma), cfg, device
        self.max_elites, self.elites = 32, []
        self.obs, self.next_obs, self.act = torch.zeros((num_envs, cap, obs_dim), device=device), torch.zeros((num_envs, cap, obs_dim), device=device), torch.zeros((num_envs, cap, act_dim), device=device)
        self.rew, self.term, self.expl_dev = torch.zeros((num_envs, cap), device=device), torch.zeros((num_envs, cap), device=device), torch.zeros((num_envs, cap), device=device)
        self.ep_start, self.ep_end, self.ptr = torch.zeros((num_envs, cap), dtype=torch.long, device=device), torch.full((num_envs, cap), 999_999_999, dtype=torch.long, device=device), 0
        self.cur_ep_start, self.cur_raw_ret = np.zeros((num_envs,), dtype=np.int64), np.zeros((num_envs,), dtype=np.float64)
        self.ptr_f64, self.ptr_f32, self.true_max_ptr = torch.ones((), dtype=torch.float64, device=device), torch.ones((), dtype=torch.float32, device=device), torch.zeros((), dtype=torch.long, device=device)
        self.rec_lo_f64, self.rec_span_f64 = torch.zeros((), dtype=torch.float64, device=device), torch.ones((), dtype=torch.float64, device=device)
        self.el_env, self.el_s, self.el_span = torch.zeros((32,), dtype=torch.long, device=device), torch.zeros((32,), dtype=torch.long, device=device), torch.ones((32,), dtype=torch.float64, device=device)
        self.el_n_f64, self.el_max_i, self.has_el = torch.ones((), dtype=torch.float64, device=device), torch.zeros((), dtype=torch.long, device=device), torch.zeros((), dtype=torch.bool, device=device)
        self.obs_mean, self.obs_inv_std, self.delta_inv_std = torch.zeros((obs_dim,), device=device), torch.ones((obs_dim,), device=device), torch.ones((obs_dim,), device=device)
        self.gamma_pows = self.gamma ** torch.arange(64, dtype=torch.float32, device=device)
        self.zero_act, self.offs_at_o, self.offs_at_p, self.offs_af = torch.zeros((1, 1, act_dim), device=device), torch.arange(-self.L, 1, device=device), torch.arange(-self.L, 0, device=device), torch.arange(-(self.L - 1), 1, device=device)
    def sync_rms(self, obs_rms: RunningMeanStd, delta_rms: ZeroCenteredRMS) -> None:
        self.obs_mean.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=self.device))
        self.obs_inv_std.copy_(torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=self.device) + 1e-8))
        self.delta_inv_std.copy_(torch.rsqrt(torch.as_tensor(delta_rms.sq_mean, dtype=torch.float32, device=self.device) + 1e-6))
    def norm_obs(self, o: torch.Tensor) -> torch.Tensor: return torch.clamp((o - self.obs_mean) * self.obs_inv_std, -10.0, 10.0)
    def norm_delta(self, d: torch.Tensor) -> torch.Tensor: return torch.clamp(d * self.delta_inv_std, -5.0, 5.0)
    @torch.no_grad()
    def add_step(self, obs: np.ndarray, act: np.ndarray, rew: np.ndarray, next_obs: np.ndarray, term: np.ndarray, done: np.ndarray, expl_dev: np.ndarray) -> None:
        p = self.ptr
        for dst, src in ((self.obs, obs), (self.act, act), (self.rew, rew), (self.next_obs, next_obs), (self.term, term), (self.expl_dev, expl_dev)):
            dst[:, p].copy_(torch.as_tensor(src, dtype=torch.float32, device=self.device))
        self.ep_start[:, p].copy_(torch.as_tensor(self.cur_ep_start, dtype=torch.long, device=self.device))
        self.cur_raw_ret += rew; self.ptr = p + 1; el_dirty = False
        for i in range(self.num_envs):
            if done[i]:
                s_i, ep_r = int(self.cur_ep_start[i]), float(self.cur_raw_ret[i]); self.cur_raw_ret[i] = 0.0
                self.ep_end[i, s_i : p + 1] = p; self.cur_ep_start[i] = p + 1
                if (p - s_i + 1) >= 8:
                    rec_el = (ep_r, int(i), s_i, int(p))
                    if len(self.elites) < self.max_elites: self.elites.append(rec_el); self.elites.sort(key=lambda x: (x[0], x[3])); el_dirty = True
                    elif ep_r >= self.elites[0][0]: self.elites[0] = rec_el; self.elites.sort(key=lambda x: (x[0], x[3])); el_dirty = True
        if el_dirty:
            m_el, ea, sa, spa = len(self.elites), np.zeros((32,), np.int64), np.zeros((32,), np.int64), np.ones((32,), np.float64)
            for idx_e, (_, ei, si, pi) in enumerate(self.elites): ea[idx_e], sa[idx_e], spa[idx_e] = ei, si, float(max(pi - si + 1, 1))
            self.el_env.copy_(torch.from_numpy(ea)); self.el_s.copy_(torch.from_numpy(sa)); self.el_span.copy_(torch.from_numpy(spa))
            self.el_n_f64.fill_(float(max(m_el, 1))); self.el_max_i.fill_(max(m_el - 1, 0)); self.has_el.fill_(m_el > 0)
        self.ptr_f64.fill_(float(self.ptr)); self.ptr_f32.fill_(float(self.ptr)); self.true_max_ptr.fill_(max(self.ptr - 1, 0))
        rlo = max(0, self.ptr - self.cfg.recent_window_per_env)
        self.rec_lo_f64.fill_(float(rlo)); self.rec_span_f64.fill_(float(max(self.ptr - rlo, 1)))
    def _pack_tokens(self, o_w: torch.Tensor, raw_p: torch.Tensor, env_i: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        valid_p, qp = raw_p >= s[:, None], torch.maximum(raw_p, s[:, None])
        return torch.cat([self.norm_obs(o_w[:, 1:]), self.norm_delta(o_w[:, 1:] - o_w[:, :-1]) * valid_p.unsqueeze(-1).float(), torch.where(valid_p.unsqueeze(-1), self.act[env_i[:, None], qp], self.zero_act)], dim=-1)
    def _tokens_after(self, env_i: torch.Tensor, last_q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        raw_p = last_q[:, None] + self.offs_af[None, :]
        return self._pack_tokens(torch.cat([self.obs[env_i[:, None], torch.maximum(raw_p, s[:, None])], self.next_obs[env_i, last_q].unsqueeze(1)], dim=1), raw_p, env_i, s)
    def _horizon(self, env_i: torch.Tensor, t_i: torch.Tensor, s: torch.Tensor, e: torch.Tensor, n: int):
        offs = torch.arange(n, dtype=torch.long, device=self.device); qg = t_i[:, None] + offs[None, :]; val, qc = qg <= e[:, None], torch.minimum(qg, e[:, None])
        r_sum = torch.matmul(torch.where(val, self.rew[env_i[:, None], qc], 0.0), self.gamma_pows[:n])
        edev = torch.where(val & (offs[None, :] > 0), self.expl_dev[env_i[:, None], qc], 0.0).sum(dim=-1)
        last_q = torch.minimum(t_i + (n - 1), e); steps, alive = last_q - t_i + 1, 1.0 - self.term[env_i, last_q]
        return r_sum, alive, self.gamma_pows[steps] * alive, edev, self._tokens_after(env_i, last_q, s)
    def sample_batch(self, batch_size: int, with_dpsr: bool = True, recent_only: bool = False) -> Dict[str, torch.Tensor]:
        B_rec = batch_size if recent_only else int(round(batch_size * self.cfg.recent_frac))
        B_el = 0 if recent_only else int(round(batch_size * self.cfg.elite_frac)); B_uni = batch_size - B_rec - B_el
        er = torch.clamp((torch.rand((B_rec,), dtype=torch.float64, device=self.device) * self.num_envs).long(), 0, self.num_envs - 1)
        t_r = torch.minimum((self.rec_lo_f64 + torch.rand((B_rec,), dtype=torch.float64, device=self.device) * self.rec_span_f64).long(), self.true_max_ptr)
        parts_e, parts_t = [er], [t_r]
        if B_uni > 0:
            eu = torch.clamp((torch.rand((B_uni,), dtype=torch.float64, device=self.device) * self.num_envs).long(), 0, self.num_envs - 1)
            t_u = torch.minimum((torch.rand((B_uni,), dtype=torch.float64, device=self.device) * self.ptr_f64).long(), self.true_max_ptr)
            parts_e.append(eu); parts_t.append(t_u)
        if B_el > 0:
            ki = torch.minimum((torch.rand((B_el,), dtype=torch.float64, device=self.device) * self.el_n_f64).long(), self.el_max_i)
            ee_c = self.el_env[ki]; te_c = torch.minimum(self.el_s[ki] + (torch.rand((B_el,), dtype=torch.float64, device=self.device) * self.el_span[ki]).long(), self.true_max_ptr)
            eu_f = torch.clamp((torch.rand((B_el,), dtype=torch.float64, device=self.device) * self.num_envs).long(), 0, self.num_envs - 1)
            tu_f = torch.minimum((torch.rand((B_el,), dtype=torch.float64, device=self.device) * self.ptr_f64).long(), self.true_max_ptr)
            parts_e.append(torch.where(self.has_el, ee_c, eu_f)); parts_t.append(torch.where(self.has_el, te_c, tu_f))
        env_i, t_i = torch.cat(parts_e), torch.cat(parts_t)
        age = torch.clamp((self.ptr_f32 - t_i.float()) * float(self.num_envs), min=0.0); s, e = self.ep_start[env_i, t_i], torch.minimum(self.ep_end[env_i, t_i], self.true_max_ptr)
        tok0 = self._pack_tokens(self.obs[env_i[:, None], torch.maximum(t_i[:, None] + self.offs_at_o[None, :], s[:, None])], t_i[:, None] + self.offs_at_p[None, :], env_i, s)
        r1, al1, bd1, _, btok1 = self._horizon(env_i, t_i, s, e, 1); r5, al5, bd5, dev5, btok5 = self._horizon(env_i, t_i, s, e, 5)
        r20, al20, bd20, _, btok20 = self._horizon(env_i, t_i, s, e, 20); r50, al50, bd50, dev50, btok50 = self._horizon(env_i, t_i, s, e, 50)
        out = {"tok0": tok0, "a0": self.act[env_i, t_i], "dev0": self.expl_dev[env_i, t_i], "age": age, "r1": r1, "al1": al1, "bd1": bd1, "btok1": btok1, "r5": r5, "al5": al5, "bd5": bd5, "dev5": dev5, "btok5": btok5, "r20": r20, "al20": al20, "bd20": bd20, "btok20": btok20, "r50": r50, "al50": al50, "bd50": bd50, "dev50": dev50, "btok50": btok50}
        if not with_dpsr: return out
        q1, q2 = torch.minimum(t_i + 1, e), torch.minimum(t_i + 2, e)
        kin1 = torch.cat([self.norm_obs(self.next_obs[env_i, t_i]), symlog((self.next_obs[env_i, t_i] - self.obs[env_i, t_i]) * self.delta_inv_std)], dim=-1)
        kin2 = torch.cat([self.norm_obs(self.next_obs[env_i, q1]), symlog((self.next_obs[env_i, q1] - self.obs[env_i, q1]) * self.delta_inv_std)], dim=-1)
        out.update({"kin1": kin1, "kin2": kin2, "a1": self.act[env_i, q1], "r_step2": self.rew[env_i, q1], "tok_k2": self._tokens_after(env_i, q1, s), "tok_k3": self._tokens_after(env_i, q2, s), "m_k1": (self.term[env_i, t_i] < 0.5).float(), "m_k2": ((t_i + 1 <= e) & (self.term[env_i, t_i] < 0.5)).float(), "m_k3": ((t_i + 2 <= e) & (self.term[env_i, t_i] < 0.5) & (self.term[env_i, q1] < 0.5)).float()})
        return out

class ADPCEvalActor(EvalActor):
    def __init__(self, agent: ADPCAgent, pol_eval: TrustRegionPolicyHead, crit_eval: DualSphereCategoricalCritic, enc_eval: HybridCausalEncoder, obs_rms: RunningMeanStd, delta_rms: ZeroCenteredRMS, s_ret_val: float, s_a_val: float, device: torch.device, use_sys2: bool = False, record_z: bool = False):
        self.agent, self.pol, self.crit, self.enc, self.cfg, self.obs_dim, self.act_dim, self.dev = agent, pol_eval, crit_eval, enc_eval, agent.cfg, agent.obs_dim, agent.act_dim, device
        self.L, self.tok_dim, self.use_sys2, self.allow_sys2, self.record_z = self.cfg.seq_len, 2 * self.obs_dim + self.act_dim, bool(use_sys2), bool(use_sys2), bool(record_z)
        self.s_ret_t, self.s_a_t = torch.tensor(float(s_ret_val), dtype=torch.float32, device=device), torch.tensor(float(s_a_val), dtype=torch.float32, device=device)
        self.sync_stats(obs_rms, delta_rms, s_ret_val, s_a_val)
        self._st_tok, self._st_z, self._st_s = torch.zeros((1, self.L, self.tok_dim), device=device), torch.zeros((1, self.cfg.z_dim), device=device), torch.zeros((1, self.agent.s_dim), device=device)
        self._st_act, self._st_delib, self._st_sig = torch.zeros((1, self.act_dim), device=device), torch.zeros((1, self.act_dim), device=device), torch.zeros((1,), device=device)
        def _infer_fast() -> None:
            with torch.no_grad():
                zg = self.enc(self._st_tok); sg = self.agent.ctrl_state(self._st_tok, zg); af = self.pol.act_deterministic(sg)
                self._st_z.copy_(zg); self._st_s.copy_(sg); self._st_act.copy_(af)
                if self.use_sys2: qp = self.crit.q_pair(sg, af, self.agent.val_dist); self._st_sig[0] = (qp[0, 0] - qp[1, 0]).abs() / torch.clamp(self.s_ret_t, min=0.5)
        def _infer_delib() -> None:
            with torch.no_grad(): self._st_delib.copy_(self.agent.deliberate_sys2_sys3(self._st_s, self._st_z, self.pol, self.crit, self.s_ret_t, self.s_a_t))
        self._fast_fn, self._delib_fn = _infer_fast, _infer_delib; use_g = device.type == "cuda" and self.cfg.use_cuda_graph
        self._fast_graph, self._delib_graph = (_capture_graph(_infer_fast) if use_g else None), (_capture_graph(_infer_delib) if (use_g and self.use_sys2) else None)
        self._buf, self._prev_act, self._sig_hist, self._prev_obs, self.last_z, self.last_s = np.zeros((self.L, self.tok_dim), dtype=np.float32), np.zeros((self.act_dim,), dtype=np.float32), [], None, None, None
    def sync_stats(self, obs_rms: RunningMeanStd, delta_rms: ZeroCenteredRMS, s_ret_val: float, s_a_val: float) -> None:
        self.obs_mean, self.obs_inv_std, self.delta_inv_std = obs_rms.mean.astype(np.float32).copy(), (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy(), (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).copy()
        self.s_ret_t.fill_(float(s_ret_val)); self.s_a_t.fill_(float(s_a_val))
    def reset_episode(self) -> None: self._buf.fill(0.0); self._prev_act.fill(0.0); self._sig_hist.clear(); self._prev_obs, self.last_z, self.last_s = None, None, None
    def act(self, obs: np.ndarray) -> np.ndarray:
        o = np.asarray(obs, dtype=np.float32); no = np.clip((o - self.obs_mean) * self.obs_inv_std, -10.0, 10.0)
        if self._prev_obs is None: self._buf[:] = np.concatenate([no, np.zeros_like(no), self._prev_act], axis=0).astype(np.float32)[None, :]
        else: ndo = np.clip((o - self._prev_obs) * self.delta_inv_std, -5.0, 5.0); self._buf[:-1] = self._buf[1:]; self._buf[-1] = np.concatenate([no, ndo, self._prev_act], axis=0).astype(np.float32)
        self._prev_obs = o.copy(); self._st_tok[0].copy_(torch.from_numpy(self._buf))
        self._fast_graph.replay() if self._fast_graph is not None else self._fast_fn(); use_d = False
        if self.use_sys2 and self.allow_sys2 and self.agent.memory.size >= 64:
            sv = float(self._st_sig[0].item()); self._sig_hist.append(sv); self._sig_hist = self._sig_hist[-256:]
            if len(self._sig_hist) >= 32: arr = np.asarray(self._sig_hist[:-1], dtype=np.float64); use_d = sv > max(float(np.quantile(arr, 0.88)), float(arr.mean() + 1.00 * arr.std()))
        if use_d: self._delib_graph.replay() if self._delib_graph is not None else self._delib_fn(); a_np = np.clip(self._st_delib[0].detach().cpu().numpy().astype(np.float32), -1.0, 1.0)
        else: a_np = np.clip(self._st_act[0].detach().cpu().numpy().astype(np.float32), -1.0, 1.0)
        if self.record_z: self.last_z, self.last_s = self._st_z[0].detach().cpu().numpy().copy(), self._st_s.detach().clone()
        self._prev_act = a_np.copy(); return a_np
    @torch.no_grad()
    def update_episodic_memory(self, z: torch.Tensor, a: torch.Tensor, realized_return: torch.Tensor, s_ctrl: Optional[torch.Tensor] = None) -> None:
        self.agent.update_episodic_memory(z=z, a=a, realized_return=realized_return, s_ctrl=s_ctrl, crit_ref=self.crit)

def load_adpc_checkpoint(pt_path: str | Path, device: str | torch.device = "cuda"):
    dev = torch.device(device); ck = torch.load(Path(pt_path), map_location=dev, weights_only=False)
    cfg = ADPCConfig(**{k: v for k, v in ck["config"].items() if k in ADPCConfig.__dataclass_fields__})
    agent = ADPCAgent(ck["obs_dim"], ck["act_dim"], cfg).to(dev); agent.load_state_dict(ck["agent_state"], strict=False)
    enc_e, crit_e, pol_e = copy.deepcopy(agent.encoder).to(dev), copy.deepcopy(agent.critic).to(dev), copy.deepcopy(agent.policy).to(dev)
    enc_e.load_state_dict(ck["enc_ema_state"], strict=False); crit_e.load_state_dict(ck["crit_ema_state"], strict=False); pol_e.load_state_dict(ck["pol_ema_state"], strict=False)
    for m in (agent, enc_e, crit_e, pol_e): m.eval().requires_grad_(False)
    o_rms, d_rms = RunningMeanStd(shape=(ck["obs_dim"],), clip=10.0), ZeroCenteredRMS(shape=(ck["obs_dim"],), clip=5.0)
    o_rms.mean, o_rms.var, d_rms.sq_mean = ck["obs_rms_mean"], ck["obs_rms_var"], ck["delta_rms_sq"]
    return agent, pol_e, crit_e, enc_e, o_rms, d_rms, float(ck["s_ret"]), float(ck["s_a"])

def train_adpc(task_id: str, seed: int = 0, cfg: ADPCConfig = ADPCConfig(), budget_override: Optional[int] = None, eval_interval_override: Optional[int] = None, save_results: bool = True, results_root: Path = RESULTS_ROOT, verbose: bool = True) -> Dict[str, Any]:
    assert task_id in TASK_SPECS, f"Unknown task '{task_id}'"
    if save_results and budget_override is None:
        lock_dir = Path(results_root) / cfg.algo_name; lock_dir.mkdir(parents=True, exist_ok=True); lock_path = lock_dir / f".{task_id}_seed{seed}.lock"
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644); os.write(fd, f"pid={os.getpid()}\n".encode("utf-8")); os.close(fd)
        except FileExistsError:
            if verbose: print(f"[{cfg.algo_name} | {task_id} | s{seed}] Already claimed — skipping.", flush=True)
            return {"algo": cfg.algo_name, "task_id": task_id, "seed": seed, "skipped": True}
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; torch.set_float32_matmul_precision("high"); set_global_seed(seed)
    spec = TASK_SPECS[task_id]; budget_steps = int(budget_override) if budget_override is not None else int(spec.budget_steps)
    eff_warmup, eval_interval = min(int(cfg.warmup_steps), max(320, budget_steps // 3)), int(eval_interval_override or spec.eval_interval)
    N, B, device = cfg.num_envs, cfg.batch_size, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph, use_fe = bool(cfg.use_cuda_graph and device.type == "cuda"), device.type == "cuda"
    envs = [make_env(task_id, seed=seed * 10_000 + 1 + i * 997) for i in range(N)]
    obs_dim, act_dim = int(envs[0].observation_space.shape[0]), int(envs[0].action_space.shape[0])
    tok_dim, targ_ent = 2 * obs_dim + act_dim, float(max(-0.45 - 0.10 * math.log(float(max(act_dim, 1))), -0.70))
    base_duel_lam, symlog_step_f = float(min(0.60, 1.20 / (float(act_dim) + 1.0))), float(math.exp(20.0 / 100.0) - 1.0)
    obs_rms, delta_rms = RunningMeanStd(shape=(obs_dim,), clip=10.0), ZeroCenteredRMS(shape=(obs_dim,), clip=5.0)
    agent = ADPCAgent(obs_dim, act_dim, cfg).to(device)
    enc_targ, crit_targ, pol_ema = copy.deepcopy(agent.encoder).to(device).requires_grad_(False), copy.deepcopy(agent.critic).to(device).requires_grad_(False), copy.deepcopy(agent.policy).to(device).requires_grad_(False)
    log_alpha = nn.Parameter(torch.tensor([math.log(0.01)], dtype=torch.float32, device=device))
    enc_wd = [p for p in agent.encoder.parameters() if getattr(p, "_use_input_wd", False)]
    enc_nowd = [p for p in agent.encoder.parameters() if not getattr(p, "_use_input_wd", False)]
    dpsr_params, q_base_params, duel_params, pol_params = list(agent.dpsr.parameters()), agent.critic.base_parameters(), agent.critic.duel_parameters(), list(agent.policy.parameters())
    pathway_a_params, frozen_for_actor = enc_wd + enc_nowd + dpsr_params, dpsr_params + q_base_params + duel_params
    all_learner_params = pathway_a_params + q_base_params + duel_params + pol_params + [log_alpha]
    a_u, et_u = collect_all_unit_weights(nn.ModuleList([agent.encoder, agent.dpsr])), collect_all_unit_weights(enc_targ)
    project_all_unit_weights(*a_u); project_all_unit_weights(*et_u)
    dpsr_opt = torch.optim.AdamW([{"params": enc_wd, "lr": cfg.lr * 0.5, "weight_decay": cfg.input_wd}, {"params": enc_nowd + dpsr_params, "lr": cfg.lr, "weight_decay": 0.0}], capturable=use_graph, foreach=use_fe)
    q_opt = torch.optim.AdamW(q_base_params, lr=cfg.lr, weight_decay=1e-4, capturable=use_graph, foreach=use_fe)
    duel_opt = torch.optim.AdamW(duel_params, lr=cfg.lr, weight_decay=1e-4, capturable=use_graph, foreach=use_fe)
    pol_opt = torch.optim.AdamW(pol_params, lr=cfg.lr, weight_decay=1e-5, capturable=use_graph, foreach=use_fe)
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.lr, capturable=use_graph, foreach=use_fe)
    en_pt, ent_pt = tuple(agent.encoder.parameters()), tuple(enc_targ.parameters())
    qb_pt, qbt_pt = tuple(agent.critic.base_parameters()), tuple(crit_targ.base_parameters())
    du_pt, dut_pt = tuple(agent.critic.duel_parameters()), tuple(crit_targ.duel_parameters())
    po_pt, poe_pt = tuple(agent.policy.parameters()), tuple(pol_ema.parameters())
    buffer = ADPCTrajectoryBuffer(N, (budget_steps // N) + 256, obs_dim, act_dim, cfg, device)
    idx05, idx90, idx95 = max(0, int(0.05 * (B - 1))), min(B - 1, int(0.90 * (B - 1))), min(B - 1, int(0.95 * (B - 1)))
    s_ret_ema, s_a_ema, s_duel_ema = torch.tensor(1.0, device=device), torch.tensor(0.05, device=device), torch.tensor(0.05, device=device)
    q_abs_ema, al50_ema, ema_dec, diag = torch.tensor(0.0, device=device), torch.tensor(0.5, device=device), torch.tensor(0.0, device=device), torch.zeros((9,), device=device)

    def run_learner_cycle() -> None:
        for _ in range(cfg.iters_per_update):
            b = buffer.sample_batch(B, with_dpsr=True)
            z0, z1, z2, z3 = agent.encoder(torch.cat([b["tok0"], b["btok1"], b["tok_k2"], b["tok_k3"]], dim=0)).chunk(4, dim=0)
            s0 = agent.ctrl_state(b["tok0"], z0.detach())
            with torch.no_grad():
                al50_ema.mul_(ema_dec).add_((1.0 - ema_dec) * b["al50"].mean())
                zt1, zt5, zt50 = enc_targ(torch.cat([b["btok1"], b["btok5"], b["btok50"]], dim=0)).chunk(3, dim=0)
                st_cat = torch.cat([agent.ctrl_state(b["btok1"], zt1), agent.ctrl_state(b["btok5"], zt5), agent.ctrl_state(b["btok50"], zt50)], dim=0)
                ab_cat, _, lpb_cat, _ = pol_ema.sample_both(st_cat)
                qb1, qb5, qb50 = crit_targ.min_q(st_cat, ab_cat, agent.val_dist).chunk(3, dim=0)
                vd1, vd5, vd50 = crit_targ.target_v_duel(st_cat, agent.v_duel_dist).chunk(3, dim=0)
                lp1, lp5, lp50 = lpb_cat.chunk(3, dim=0)
                fl_g = torch.clamp(1.0 - q_abs_ema / 5.0, 0.0, 1.0) * torch.clamp((al50_ema - 0.95) / 0.03, 0.0, 1.0)
                tau_fl = fl_g * float(max(act_dim - 4, 0)) * 0.25 * torch.clamp(log_alpha.exp().detach(), max=0.015)
                y1, y5, y50 = b["r1"] + b["bd1"] * (qb1 - tau_fl * lp1), b["r5"] + b["bd5"] * (qb5 - tau_fl * lp5), b["r50"] + b["bd50"] * (qb50 - tau_fl * lp50)
                yd1, yd5, yd50 = b["r1"] + b["bd1"] * (vd1 - tau_fl * lp1), b["r5"] + b["bd5"] * (vd5 - tau_fl * lp5), b["r50"] + b["bd50"] * (vd50 - tau_fl * lp50)
                age_t = b["age"] / 30_000.0
                c5, c50 = torch.exp(-1.5 * b["dev5"] - age_t), torch.exp(-1.5 * b["dev50"] - age_t)
                g5 = torch.where(y5 >= y1, torch.clamp(c5, min=0.75), torch.maximum(c5, 0.25 * b["al5"]))
                g50 = torch.where(y50 >= y1, torch.clamp(c50, min=0.75), torch.maximum(c50, 0.25 * b["al50"]))
                tw1, tw5, tw50 = torch.full_like(y1, 0.25), 0.25 * g5, 0.50 * g50; tws = tw1 + tw5 + tw50 + 1e-8
                nw1, nw5, nw50 = (tw1 / tws).unsqueeze(-1), (tw5 / tws).unsqueeze(-1), (tw50 / tws).unsqueeze(-1)
                p_q = nw1 * agent.val_dist.encode(y1) + nw5 * agent.val_dist.encode(y5) + nw50 * agent.val_dist.encode(y50)
                gd5 = torch.where(yd5 >= yd1, torch.clamp(c5, min=0.75), torch.maximum(c5, 0.25 * b["al5"]))
                gd50 = torch.where(yd50 >= yd1, torch.clamp(c50, min=0.75), torch.maximum(c50, 0.25 * b["al50"]))
                twd5, twd50 = 0.25 * gd5, 0.50 * gd50; twds = tw1 + twd5 + twd50 + 1e-8
                nwd1_1, nwd5_1, nwd50_1 = tw1 / twds, twd5 / twds, twd50 / twds
                p_vd_mh = nwd1_1.unsqueeze(-1) * agent.v_duel_dist.encode(yd1) + nwd5_1.unsqueeze(-1) * agent.v_duel_dist.encode(yd5) + nwd50_1.unsqueeze(-1) * agent.v_duel_dist.encode(yd50)
                yd_mix = nwd1_1 * yd1 + nwd5_1 * yd5 + nwd50_1 * yd50
                a_bar0, a_bar1 = agent.policy.act_deterministic(s0), pol_ema.act_deterministic(st_cat[:B])

            # 1a. Isolated Base Twin 101-Bin Action-Utility Update
            ql1, ql2 = agent.critic.forward_q_logits(s0, b["a0"])
            q_loss = -torch.sum(p_q * F.log_softmax(ql1, dim=-1), dim=-1).mean() - torch.sum(p_q * F.log_softmax(ql2, dim=-1), dim=-1).mean()
            q_opt.zero_grad(set_to_none=False); q_loss.backward()
            c_gn = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.detach()) for p in q_base_params if p.grad is not None]))
            nn.utils.clip_grad_norm_(q_base_params, 10.0, foreach=use_fe); q_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(qbt_pt, qb_pt, cfg.targ_ema_tau)
                qp_m = 0.5 * (agent.val_dist.decode(ql1.detach()) + agent.val_dist.decode(ql2.detach()))
                q_abs_ema.mul_(ema_dec).add_((1.0 - ema_dec) * qp_m.abs().mean())

            # 1b. Isolated Self-Bootstrapped 255-Bin Dueling + 101-Bin Vernier Advantage Update
            vdl1, vdl2, al1, al2 = agent.critic.forward_duel_logits(s0, b["a0"])
            with torch.no_grad():
                vd_det = 0.5 * (agent.v_duel_dist.decode(vdl1.detach()) + agent.v_duel_dist.decode(vdl2.detach()))
                res_loc = yd_mix - vd_det; s_res, _ = torch.sort(res_loc.abs())
                s_a_ema.mul_(ema_dec).add_((1.0 - ema_dec) * torch.clamp(torch.maximum(s_res[idx90], 0.5 * res_loc.std()), min=0.01))
                sa_cur = torch.clamp(s_a_ema, min=0.01)
                p_adv = nwd1_1.unsqueeze(-1) * agent.adv_dist.encode((yd1 - vd_det) / sa_cur) + nwd5_1.unsqueeze(-1) * agent.adv_dist.encode((yd5 - vd_det) / sa_cur) + nwd50_1.unsqueeze(-1) * agent.adv_dist.encode((yd50 - vd_det) / sa_cur)
                api_s, api_d, _, _ = pol_ema.sample_both(s0)
                adv_pi_d, adv_pi_s = agent.critic.cons_adv(torch.cat([s0, s0], dim=0), torch.cat([api_d, api_s], dim=0), agent.adv_dist).chunk(2, dim=0)
                p_vd_pi = agent.v_duel_dist.encode(vd_det + sa_cur * torch.clamp(adv_pi_d + 0.5 * F.relu(adv_pi_s - adv_pi_d), -3.0, 3.0))
                w_vd = torch.where(yd_mix >= vd_det, torch.ones_like(yd_mix), torch.clamp(torch.exp(-2.0 * b["dev0"] - age_t), min=0.15))
                p_vd_lat = 0.55 * p_vd_pi + 0.45 * p_vd_mh
            ce_vd_pi = -torch.sum(p_vd_pi * F.log_softmax(vdl1, dim=-1), dim=-1).mean() - torch.sum(p_vd_pi * F.log_softmax(vdl2, dim=-1), dim=-1).mean()
            ce_vd_mh = (-torch.sum(p_vd_mh * F.log_softmax(vdl1, dim=-1), dim=-1) * w_vd).mean() + (-torch.sum(p_vd_mh * F.log_softmax(vdl2, dim=-1), dim=-1) * w_vd).mean()
            ce_adv = agent.adv_dist.ce_from_probs(al1, p_adv) + agent.adv_dist.ce_from_probs(al2, p_adv)
            duel_loss = 0.55 * ce_vd_pi + 0.45 * ce_vd_mh + ce_adv
            duel_opt.zero_grad(set_to_none=False); duel_loss.backward()
            nn.utils.clip_grad_norm_(duel_params, 10.0, foreach=use_fe); duel_opt.step()
            with torch.no_grad(): torch._foreach_lerp_(dut_pt, du_pt, cfg.targ_ema_tau)

            # 2. Pathway A: Stationary SimBaV2 Zero-JEPA D-PSR + Dual Latent Value Mirrors
            with torch.no_grad(): gb0_tr = agent.dpsr.steer_base(z0.detach(), a_bar0)
            zh1, do_p1, r_log1, c_log1 = agent.dpsr.forward_ens(z0, b["a0"], pre_g_base=gb0_tr)
            zh2, do_p2, r_log2, _ = agent.dpsr.forward_ens(zh1, b["a1"], a_bar=a_bar1)
            r_tgts = torch.stack([agent.dpsr.rew_dist.encode(b["r1"]), agent.dpsr.rew_dist.encode(b["r5"] / 4.0), agent.dpsr.rew_dist.encode(b["r20"] / 15.0)], dim=1)
            ce_r2 = -torch.sum(agent.dpsr.rew_dist.encode(b["r_step2"]).unsqueeze(0) * F.log_softmax(r_log2[:, :, 0], dim=-1), dim=-1)
            loss_rew = -torch.sum(r_tgts.unsqueeze(0) * F.log_softmax(r_log1, dim=-1), dim=-1).mean() + 0.75 * (ce_r2 * b["m_k2"].unsqueeze(0)).sum() / (cfg.dpsr_ens * b["m_k2"].sum() + 1e-6)
            loss_cont = F.binary_cross_entropy_with_logits(c_log1, torch.stack([b["al1"], b["al5"], b["al20"]], dim=-1).unsqueeze(0).expand_as(c_log1))
            ed2 = F.smooth_l1_loss(do_p2, b["kin2"].unsqueeze(0).expand_as(do_p2), reduction="none", beta=0.5).mean(dim=-1)
            innov = F.smooth_l1_loss(do_p1, b["kin1"].unsqueeze(0).expand_as(do_p1), beta=0.5) + 0.75 * (ed2 * b["m_k2"].unsqueeze(0)).sum() / (cfg.dpsr_ens * b["m_k2"].sum() + 1e-6)
            loss_lat = (1.0 - torch.sum(zh1 * z1.detach().unsqueeze(0), dim=-1)).mean() + 0.75 * (((1.0 - torch.sum(zh2 * z2.detach().unsqueeze(0), dim=-1)).mean(dim=0) * b["m_k2"]).sum() / (b["m_k2"].sum() + 1e-6))
            loss_inv = (agent.dpsr.act_dist.loss_masked(agent.dpsr.inverse_logits(z0, z1, 0), b["a0"], b["m_k1"]) + 0.7 * agent.dpsr.act_dist.loss_masked(agent.dpsr.inverse_logits(z0, z2, 1), b["a0"], b["m_k2"]) + 0.5 * agent.dpsr.act_dist.loss_masked(agent.dpsr.inverse_logits(z0, z3, 2), b["a0"], b["m_k3"])) / 2.2
            a_cf = torch.clamp(b["a0"] + torch.empty_like(b["a0"]).uniform_(-0.60, 0.60), -1.0, 1.0); zh_cf = agent.dpsr.forward_ens(z0.detach(), a_cf, pre_g_base=gb0_tr)[0]
            agent.dpsr.set_inv_grad(False); inv_cf = agent.dpsr.act_dist.loss_masked(agent.dpsr.inverse_logits(z0.detach().repeat(cfg.dpsr_ens, 1), zh_cf.reshape(-1, cfg.z_dim), 0), a_cf.repeat(cfg.dpsr_ens, 1), torch.ones((cfg.dpsr_ens * B,), device=device)); agent.dpsr.set_inv_grad(True)
            vl_lat, vdl_lat = agent.dpsr.v_lat_logits(z0.detach()), agent.dpsr.vd_lat_logits(z0.detach())
            loss_mir = (-torch.sum(p_q.unsqueeze(0) * F.log_softmax(vl_lat, dim=-1), dim=-1).sum(dim=0).mean()
                        - 0.5 * torch.sum(p_vd_lat.unsqueeze(0) * F.log_softmax(vdl_lat, dim=-1), dim=-1).sum(dim=0).mean()
                        + 0.5 * F.mse_loss(agent.dpsr.pi_lat_action(z0.detach()), a_bar0))
            dpsr_loss = 1.5 * innov + 0.40 * (loss_inv + inv_cf) + 0.45 * loss_rew + 0.25 * loss_cont + 0.45 * loss_lat + 0.50 * loss_mir
            dpsr_opt.zero_grad(set_to_none=False); dpsr_loss.backward()
            a_gn = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.detach()) for p in pathway_a_params if p.grad is not None]))
            nn.utils.clip_grad_norm_(pathway_a_params, 10.0, foreach=use_fe); dpsr_opt.step()
            with torch.no_grad(): project_all_unit_weights(*a_u); torch._foreach_lerp_(ent_pt, en_pt, cfg.targ_ema_tau); project_all_unit_weights(*et_u)

            # 3. Nyquist-Gated Dual-Resolution Physics-Coupled Vector Actor Update
            for p in frozen_for_actor: p.requires_grad_(False)
            pi_st, pi_dt, mlp0, _ = agent.policy.sample_both(s0); a_ref_f = pi_dt.detach()
            s_2b, a_2b, aref_2b, z_2b = torch.cat([s0, s0], dim=0), torch.cat([pi_st, pi_dt], dim=0), torch.cat([a_ref_f, a_ref_f], dim=0), torch.cat([z0.detach(), z0.detach()], dim=0)
            j_dir_2b = agent.critic.actor_q(s_2b, a_2b, agent.val_dist)
            adv_dir_2b = sa_cur * agent.critic.centered_adv_unit(s_2b, a_2b, aref_2b, agent.adv_dist)
            jp_b_2b, jp_d_2b, dis_2b = agent.eval_3step_dual_rollout(z_2b, a_2b, aref_2b)
            eta, wd = float(cfg.rollout_blend), float(cfg.det_weight)
            jb_s, jb_d = ((1.0 - eta) * j_dir_2b + eta * jp_b_2b).chunk(2, dim=0)
            j_comb = (1.0 - wd) * jb_s + wd * jb_d
            jpd_s, jpd_d = jp_d_2b.chunk(2, dim=0); jpd_r = jpd_d.detach()
            ad_s, ad_d = ((1.0 - eta) * adv_dir_2b + eta * torch.cat([jpd_s - jpd_r, jpd_d - jpd_r], dim=0)).chunk(2, dim=0)
            adv_comb = (1.0 - wd) * ad_s + wd * ad_d
            ds_s, ds_d = dis_2b.chunk(2, dim=0); disagree = (1.0 - wd) * ds_s + wd * ds_d
            with torch.no_grad():
                agent.unc_ema.mul_(0.99).add_(0.01 * torch.clamp(disagree.detach().mean(), min=1e-5))
                sj, _ = torch.sort(j_comb.detach())
                s_ret_ema.mul_(ema_dec).add_((1.0 - ema_dec) * torch.clamp(torch.maximum(sj[idx95] - sj[idx05], 2.0 * j_comb.detach().std()), min=0.05))
                s_eff = torch.clamp(s_ret_ema, min=0.05)
                sad, _ = torch.sort(ad_s.detach().abs())
                s_duel_ema.mul_(ema_dec).add_((1.0 - ema_dec) * torch.clamp(torch.maximum(sa_cur, 2.0 * sad[idx90]), min=0.01))
                s_duel = torch.clamp(s_duel_ema, min=0.01)
                loc_g = torch.clamp((s_a_ema - 0.15) / 0.35, 0.0, 1.0)
                nyq_q = (symlog_step_f * (q_abs_ema + 1.0)) / (torch.clamp(s_a_ema, min=0.05) + 1e-6)
                q_gate = torch.clamp((nyq_q - 4.5) / 4.5, 0.0, 1.0)
                fl_vern = 0.35 * torch.clamp(1.0 - q_abs_ema / 5.0, 0.0, 1.0) * torch.clamp((al50_ema - 0.95) / 0.03, 0.0, 1.0)
                w_duel = torch.maximum(loc_g * (base_duel_lam + q_gate * (1.0 - base_duel_lam)), fl_vern)
                w_base = 1.0 - w_duel
                plat_g = torch.clamp((nyq_q - 52.0) / 14.0, 0.0, 1.0) * torch.clamp((al50_ema - 0.97) / 0.02, 0.0, 1.0) * torch.clamp((q_abs_ema - 150.0) / 100.0, 0.0, 1.0)
                ema_dec.fill_(0.99)
            alpha_eff = torch.maximum(log_alpha.exp().detach(), 0.045 * plat_g)
            pol_loss = -(w_base * (j_comb / s_eff) + w_duel * (adv_comb / s_duel) - cfg.beta_unc * disagree - alpha_eff * mlp0).mean()
            pol_opt.zero_grad(set_to_none=False); pol_loss.backward()
            p_gn = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.detach()) for p in pol_params if p.grad is not None]))
            nn.utils.clip_grad_norm_(pol_params, 10.0, foreach=use_fe); pol_opt.step()
            with torch.no_grad(): torch._foreach_lerp_(poe_pt, po_pt, cfg.pol_ema_tau)
            for p in frozen_for_actor: p.requires_grad_(True)
            alpha_opt.zero_grad(set_to_none=False); (-(log_alpha * (mlp0.detach().mean() + targ_ent))).backward(); alpha_opt.step()
            with torch.no_grad(): log_alpha.clamp_(math.log(5e-4), math.log(0.25))
        with torch.no_grad():
            diag[0], diag[1], diag[2], diag[3], diag[4], diag[5], diag[6], diag[7], diag[8] = q_loss.detach(), dpsr_loss.detach(), pol_loss.detach(), log_alpha.exp().detach().squeeze(0), qp_m.mean(), s_eff.detach(), a_gn, c_gn, p_gn

    learner_graph: Optional[torch.cuda.CUDAGraph] = None
    def capture_learner_graph() -> torch.cuda.CUDAGraph:
        for p in all_learner_params:
            if p.grad is None: p.grad = torch.zeros_like(p)
        run_learner_cycle()
        with torch.no_grad(): ema_dec.fill_(0.99)
        return _capture_graph(run_learner_cycle)

    obs_np = np.stack([env.reset(seed=seed * 10_000 + 1 + i * 997)[0] for i, env in enumerate(envs)], axis=0).astype(np.float32)
    obs_rms.update(obs_np); buffer.sync_rms(obs_rms, delta_rms)
    env_tok = torch.zeros((N, cfg.seq_len, tok_dim), device=device); env_tok[:, :, :obs_dim] = buffer.norm_obs(torch.as_tensor(obs_np, device=device)).unsqueeze(1)
    ar_rhos = np.linspace(0.25, 0.90, N, dtype=np.float32)[:, None]
    ar_innov = np.sqrt(np.maximum(1.0 - ar_rhos * ar_rhos, 0.0)).astype(np.float32)
    env_min_stds = np.full((N, 1), 0.06, dtype=np.float32)
    if N >= 2: env_min_stds[-1, 0] = max(0.06, 1.10 / math.sqrt(float(max(act_dim, 1))))
    env_min_stds_t = torch.as_tensor(env_min_stds, dtype=torch.float32, device=device)
    rng, t0 = np.random.default_rng(seed * 7919 + 31), time.perf_counter()
    ar1_eps = rng.standard_normal((N, act_dim)).astype(np.float32)
    ev_actor = ADPCEvalActor(agent, pol_ema, crit_targ, enc_targ, obs_rms, delta_rms, float(s_ret_ema.item()), float(s_a_ema.item()), device, use_sys2=False)
    def _refresh_mem(n_samp: int = 128) -> None:
        with torch.no_grad():
            mb = buffer.sample_batch(n_samp, with_dpsr=False, recent_only=True); zm, zt20_m = enc_targ(mb["tok0"]), enc_targ(mb["btok20"])
            sm, st20_m = agent.ctrl_state(mb["tok0"], zm), agent.ctrl_state(mb["btok20"], zt20_m)
            y_real = mb["r20"] + mb["bd20"] * crit_targ.min_q(st20_m, pol_ema.act_deterministic(st20_m), agent.val_dist)
            agent.memory.insert_batch(zm, mb["a0"], y_real - crit_targ.min_q(sm, mb["a0"], agent.val_dist))
    def do_eval(step_num: int) -> Dict[str, Any]:
        ev_actor.sync_stats(obs_rms, delta_rms, float(s_ret_ema.item()), float(s_a_ema.item()))
        ev = evaluate_policy(task_id, ev_actor, num_episodes=cfg.eval_episodes); ev["step"], ev["wall_time_sec"] = int(step_num), round(time.perf_counter() - t0, 3)
        if verbose:
            succ_s = f" succ={ev['success_rate']*100:5.1f}%" if "success_rate" in ev else ""
            print(f"[{cfg.algo_name} | {task_id:22s} | s{seed}] step={step_num:7d} IQM={ev['iqm_return']:8.1f} Mean={ev['mean_return']:8.1f}{succ_s} Q={float(diag[4]):6.1f} dpsr={float(diag[1]):5.2f} sn={float(diag[5]):5.2f} el={len(buffer.elites):2d} t={ev['wall_time_sec']:5.1f}s", flush=True)
        return ev

    checkpoints, env_steps, cycle_idx, nan_count, next_eval = [do_eval(0)], 0, 0, 0, eval_interval
    while env_steps < budget_steps:
        for _ in range(cfg.collect_steps_per_env):
            ar1_eps = ar_rhos * ar1_eps + ar_innov * rng.standard_normal((N, act_dim)).astype(np.float32)
            if env_steps < eff_warmup:
                act_np, edev_np = np.tanh(1.15 * ar1_eps).astype(np.float32), np.ones((N,), dtype=np.float32)
            else:
                with torch.no_grad():
                    zc = agent.encoder(env_tok); sc = agent.ctrl_state(env_tok, zc); mu_c, lstd_c = agent.policy(sc)
                    a_det = torch.tanh(mu_c)
                    a_act = torch.tanh(mu_c + torch.maximum(lstd_c.exp(), env_min_stds_t) * torch.as_tensor(ar1_eps, device=device))
                    edev_t = (a_act - a_det).pow(2).mean(dim=-1, keepdim=True)
                    pack_cpu = torch.cat([a_act, edev_t], dim=-1).cpu().numpy()
                    act_np, edev_np = pack_cpu[:, :act_dim].astype(np.float32), pack_cpu[:, act_dim].astype(np.float32)
            nobs_l, robs_l, rew_l, term_l, done_l = [], [], [], [], []
            for i, env in enumerate(envs):
                no_i, r_i, term_i, trunc_i, _ = env.step(act_np[i]); di = bool(term_i or trunc_i)
                nobs_l.append(no_i); rew_l.append(float(r_i)); term_l.append(1.0 if term_i else 0.0); done_l.append(di)
                if di: robs_l.append(env.reset()[0]); ar1_eps[i] = rng.standard_normal((act_dim,)).astype(np.float32)
                else: robs_l.append(no_i)
            nobs_np, robs_np, rew_np, term_np, done_np = np.stack(nobs_l).astype(np.float32), np.stack(robs_l).astype(np.float32), np.asarray(rew_l, dtype=np.float32), np.asarray(term_l, dtype=np.float32), np.asarray(done_l, dtype=bool)
            if np.any(~done_np): delta_rms.update(nobs_np[~done_np] - obs_np[~done_np])
            obs_rms.update(robs_np); buffer.add_step(obs_np, act_np, rew_np, nobs_np, term_np, done_np, edev_np); buffer.sync_rms(obs_rms, delta_rms)
            with torch.no_grad():
                ro_t, oo_t = torch.as_tensor(robs_np, device=device), torch.as_tensor(obs_np, device=device); no_t = buffer.norm_obs(ro_t)
                env_tok[:, :-1].copy_(env_tok[:, 1:].clone()); env_tok[:, -1].copy_(torch.cat([no_t, buffer.norm_delta(ro_t - oo_t), torch.as_tensor(act_np, device=device)], dim=-1))
                for i in range(N):
                    if done_np[i]: env_tok[i].zero_(); env_tok[i, :, :obs_dim] = no_t[i].unsqueeze(0)
            obs_np, env_steps = robs_np, env_steps + N
        cycle_idx += 1
        if env_steps >= eff_warmup:
            if agent.memory.size == 0: _refresh_mem(256)
            if not use_graph: run_learner_cycle()
            elif learner_graph is None: learner_graph = capture_learner_graph()
            else: learner_graph.replay()
            if torch.isnan(diag).any(): nan_count += 1
            if cycle_idx % 20 == 0: _refresh_mem(128)
        while next_eval <= budget_steps and env_steps >= next_eval: checkpoints.append(do_eval(next_eval)); next_eval += eval_interval
        if env_steps >= budget_steps and checkpoints[-1]["step"] != budget_steps: checkpoints.append(do_eval(budget_steps))
    for env in envs: env.close()
    _refresh_mem(512)
    extra = {"nan_count": nan_count, "steps_per_sec": round(budget_steps / max(time.perf_counter() - t0, 1e-6), 1), "final_s_ret": round(float(s_ret_ema.item()), 4), "final_s_a": round(float(s_a_ema.item()), 4), "final_alpha": round(float(diag[3].item()), 5), "dpsr_grad_norm": round(float(diag[6].item()), 4), "critic_grad_norm": round(float(diag[7].item()), 4), "policy_grad_norm": round(float(diag[8].item()), 4), "mem_size": int(agent.memory.size)}
    if save_results:
        save_run_result(cfg.algo_name, task_id, seed, checkpoints, asdict(cfg), extra_metrics=extra, results_root=results_root); ADPC_CKPT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({"algo": cfg.algo_name, "task_id": task_id, "seed": seed, "obs_dim": obs_dim, "act_dim": act_dim, "config": asdict(cfg), "agent_state": agent.state_dict(), "enc_ema_state": enc_targ.state_dict(), "crit_ema_state": crit_targ.state_dict(), "pol_ema_state": pol_ema.state_dict(), "obs_rms_mean": obs_rms.mean, "obs_rms_var": obs_rms.var, "delta_rms_sq": delta_rms.sq_mean, "s_ret": float(s_ret_ema.item()), "s_a": float(s_a_ema.item()), "extra_metrics": extra}, ADPC_CKPT_DIR / f"{task_id}_seed{seed}.pt")
    return {"checkpoints": checkpoints, "extra_metrics": extra}

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--task", type=str, default="humanoid", choices=ALL_TASKS); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--budget", type=int, default=None); ap.add_argument("--eval-interval", type=int, default=None); ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args(); train_adpc(args.task, args.seed, budget_override=args.budget, eval_interval_override=args.eval_interval, save_results=not args.no_save)
if __name__ == "__main__": main()
