"""First-Principles Component Necessity, Sequence Backbone, Normalization & System-Unification Study."""
from __future__ import annotations

import argparse, copy, math, os, time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

from src.baselines.simbav2_sac import (BatchedSimBaV2LERPBlock, BatchedSimBaV2ReadoutHead, BatchedSimBaV2UnitLinear, ExactSymExpCategorical, SimBaV2LERPBlock, SimBaV2ReadoutHead, SimBaV2Trunk, SimBaV2UnitLinear, collect_projected_weights, hypersphere_norm, project_simbav2_weights)
from src.common.building_blocks import RunningMeanStd, SimBaBlock, set_global_seed, symlog
from src.envs.suite import TASK_SPECS, make_env
from src.eval.protocol import EvalActor, evaluate_policy, save_run_result
from src.paradigms.ecc_decision import (BatchedEuclideanSimBaTrunk, CompactSimBaTrunk, ECCDecisionConfig, LinearCategorical, LiveEpisodicSurpriseMemory, ZeroCenteredRMS, scale_grad)

RL_ROOT = Path("/data/jiefeng/agent-exploration/rl")
UNIFY_RESULTS_ROOT = RL_ROOT / "results" / "unify_ablations"
CKPT_DIR = UNIFY_RESULTS_ROOT / "ckpts"
ARM_NAMES = ("unified_attn_1pass", "unified_plus_sys2_sys3", "ablate_seq_gated_ssm", "ablate_seq_conv1d", "ablate_disconnected_trunks", "ablate_unreg_euclidean")
DIAGNOSTIC_TASKS = ("humanoid", "dmc_humanoid_walk", "mw_peg_insert", "walker2d_posonly", "halfcheetah_latentphys")


@dataclass(frozen=True)
class UnifyConfig:
    arm: str = "unified_attn_1pass"
    seq_len: int = 16; z_dim: int = 256; n_layers: int = 2; n_heads: int = 4; dpsr_ens: int = 3
    critic_hidden: int = 320; num_blocks: int = 2; num_envs: int = 8; collect_steps_per_env: int = 2
    fast_slices: int = 3; batch_size: int = 256; warmup_steps: int = 4_000; recent_window_per_env: int = 3_500
    gamma: float = 0.99; lr: float = 3e-4; input_wd: float = 1e-4
    num_bins: int = 151; symlog_max: float = 12.5; atom_scale: float = 0.03
    plan_horizon: int = 3; rollout_blend: float = 0.30; beta_unc: float = 0.15
    tr_ema_w: float = 0.004; tr_dz_w: float = 0.025; tr_dz: float = 0.18
    mem_capacity: int = 8_192; k_mem: int = 32; eval_episodes: int = 16; use_cuda_graph: bool = True


def _capture_graph(fn: Callable[[], None]) -> torch.cuda.CUDAGraph:
    sw = torch.cuda.Stream(); sw.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(sw): fn(); fn()
    torch.cuda.current_stream().wait_stream(sw)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g

def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class DualModalityTokenEmbed(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, d_model: int, spherical: bool = True):
        super().__init__()
        self.spherical, tok_dim = bool(spherical), 2 * int(obs_dim) + int(act_dim) + 1
        self.c_tok, self.proj = max(3.0, 0.40 * math.sqrt(float(tok_dim))), nn.Linear(tok_dim + (1 if spherical else 0), d_model)
        nn.init.orthogonal_(self.proj.weight, gain=1.0 if spherical else math.sqrt(2.0)); nn.init.zeros_(self.proj.bias)
        if spherical: self.proj.weight._use_input_wd = True  # type: ignore[attr-defined]
        else: self.ln = nn.LayerNorm(d_model)

    def forward(self, tok: torch.Tensor) -> torch.Tensor:
        if not self.spherical: return self.ln(self.proj(tok))
        ct = torch.full((*tok.shape[:-1], 1), self.c_tok, dtype=tok.dtype, device=tok.device)
        return hypersphere_norm(self.proj(hypersphere_norm(torch.cat([tok, ct], dim=-1))))


class CausalAttentionMixer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, seq_len: int, alpha_init: float, spherical: bool = True):
        super().__init__()
        self.n_heads, self.head_dim, self.spherical = int(n_heads), d_model // n_heads, bool(spherical)
        Lin = SimBaV2UnitLinear if spherical else nn.Linear
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = Lin(d_model, d_model), Lin(d_model, d_model), Lin(d_model, d_model), Lin(d_model, d_model)
        if spherical:
            p_init, p_scale = 1.0 / math.sqrt(float(d_model)), math.sqrt(float(d_model))
            self.qk_scale = nn.Parameter(torch.ones(1, n_heads, 1, 1))
            self.alpha_c, self.alpha_p = float(alpha_init) * p_scale, nn.Parameter(torch.full((d_model,), p_init))
        else:
            self.ln = nn.LayerNorm(d_model)
            for m in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                nn.init.orthogonal_(m.weight, gain=1.0); nn.init.zeros_(m.bias)
        inv_f = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / float(self.head_dim)))
        ang = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv_f)
        self.register_buffer("rope_cos", torch.cos(ang).view(1, 1, seq_len, self.head_dim // 2))
        self.register_buffer("rope_sin", torch.sin(ang).view(1, 1, seq_len, self.head_dim // 2))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, L, D = h.shape
        x = h if self.spherical else self.ln(h)
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        if self.spherical:
            rt_hd = math.sqrt(float(self.head_dim))
            q, k = hypersphere_norm(q) * (rt_hd * self.qk_scale), hypersphere_norm(k) * rt_hd
        q, k = _apply_rope(q, self.rope_cos[:, :, :L], self.rope_sin[:, :, :L]), _apply_rope(k, self.rope_cos[:, :, :L], self.rope_sin[:, :, :L])
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, L, D)
        return (h + self.o_proj(y)) if not self.spherical else hypersphere_norm(h + (self.alpha_c * self.alpha_p) * (hypersphere_norm(self.o_proj(y)) - h))


class MultiScaleGatedSSMMixer(nn.Module):
    def __init__(self, d_model: int, seq_len: int, alpha_init: float, betas: Tuple[float, ...] = (0.0, 0.4, 0.75, 0.92)):
        super().__init__()
        self.n_banks, self.bank_dim = len(betas), d_model // len(betas)
        p_init, p_scale = 1.0 / math.sqrt(float(d_model)), math.sqrt(float(d_model))
        self.u_proj, self.gin_proj = SimBaV2UnitLinear(d_model, d_model), SimBaV2UnitLinear(d_model, d_model)
        self.gout_proj, self.o_proj = SimBaV2UnitLinear(d_model, d_model), SimBaV2UnitLinear(d_model, d_model)
        self.g_const, self.alpha_c, self.alpha_p = math.sqrt(float(d_model)), float(alpha_init) * p_scale, nn.Parameter(torch.full((d_model,), p_init))
        kern = torch.zeros((self.n_banks, seq_len, seq_len), dtype=torch.float32)
        for b, beta in enumerate(betas):
            for i in range(seq_len):
                kern[b, i, 0] = (beta ** i) if beta > 0.0 else float(i == 0)
                for j in range(1, i + 1):
                    kern[b, i, j] = ((1.0 - beta) * (beta ** (i - j))) if beta > 0.0 else float(i == j)
        self.register_buffer("ema_kernel", kern)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, L, D = h.shape
        ub = (self.u_proj(h) * torch.sigmoid(self.g_const * self.gin_proj(h))).view(B, L, self.n_banks, self.bank_dim).permute(0, 2, 1, 3)
        y = torch.matmul(self.ema_kernel[:, :L, :L], ub).permute(0, 2, 1, 3).reshape(B, L, D)
        g = hypersphere_norm(self.o_proj(hypersphere_norm(y * F.silu(self.g_const * self.gout_proj(h)))))
        return hypersphere_norm(h + (self.alpha_c * self.alpha_p) * (g - h))


class CausalConv1dMixer(nn.Module):
    def __init__(self, d_model: int, alpha_init: float, kernel_size: int = 4):
        super().__init__()
        self.pad, p_init, p_scale = int(kernel_size - 1), 1.0 / math.sqrt(float(d_model)), math.sqrt(float(d_model))
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, bias=False)
        w = torch.empty(d_model, d_model * kernel_size); nn.init.orthogonal_(w, gain=1.0)
        self.conv.weight.data.copy_((w / (torch.linalg.vector_norm(w, dim=-1, keepdim=True) + 1e-8)).view(d_model, d_model, kernel_size))
        self.s_conv, self.o_proj = math.sqrt(2.0 * float(d_model)), SimBaV2UnitLinear(d_model, d_model)
        self.alpha_c, self.alpha_p = float(alpha_init) * p_scale, nn.Parameter(torch.full((d_model,), p_init))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hp = torch.cat([h[:, :1, :].expand(-1, self.pad, -1), h], dim=1)
        g = hypersphere_norm(self.o_proj(F.silu(self.s_conv * self.conv(hp.transpose(1, 2)).transpose(1, 2))))
        return hypersphere_norm(h + (self.alpha_c * self.alpha_p) * (g - h))


class UnifiedSequenceBackbone(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, cfg: UnifyConfig):
        super().__init__()
        self.spherical, self.cur_dim = cfg.arm != "ablate_unreg_euclidean", 2 * int(obs_dim) + int(act_dim)
        D, a_init = int(cfg.z_dim), 1.0 / float(2 * cfg.n_layers + 1)
        self.embed = DualModalityTokenEmbed(obs_dim, act_dim, D, spherical=self.spherical)
        mixers, ffns = [], []
        for _ in range(cfg.n_layers):
            mixers.append(MultiScaleGatedSSMMixer(D, cfg.seq_len, a_init) if cfg.arm == "ablate_seq_gated_ssm" else (CausalConv1dMixer(D, a_init, 4) if cfg.arm == "ablate_seq_conv1d" else CausalAttentionMixer(D, cfg.n_heads, cfg.seq_len, a_init, spherical=self.spherical)))
            ffns.append(SimBaV2LERPBlock(D, D, alpha_init=a_init) if self.spherical else SimBaBlock(D, expansion=1))
        self.mixers, self.ffns = nn.ModuleList(mixers), nn.ModuleList(ffns)
        self.c_cur, self.cur_proj = max(3.0, 0.40 * math.sqrt(float(self.cur_dim))), nn.Linear(self.cur_dim + (1 if self.spherical else 0), D)
        nn.init.orthogonal_(self.cur_proj.weight, gain=1.0); nn.init.zeros_(self.cur_proj.bias)
        if self.spherical:
            self.cur_proj.weight._use_input_wd = True  # type: ignore[attr-defined]
            self.alpha_cur_c, self.alpha_cur_p = 0.35 * math.sqrt(float(D)), nn.Parameter(torch.full((D,), 1.0 / math.sqrt(float(D))))
        else:
            self.out_ln = nn.LayerNorm(D)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.embed(tokens)
        for mix, ffn in zip(self.mixers, self.ffns):
            h = ffn(mix(h))
        hl, cur_in = h[:, -1, :], tokens[:, -1, : self.cur_dim]
        if not self.spherical:
            return self.out_ln(hl + 0.35 * self.cur_proj(cur_in))
        cc = torch.full((cur_in.shape[0], 1), self.c_cur, dtype=tokens.dtype, device=tokens.device)
        u_cur = hypersphere_norm(self.cur_proj(hypersphere_norm(torch.cat([cur_in, cc], dim=-1))))
        return hypersphere_norm(hl + (self.alpha_cur_c * self.alpha_cur_p) * (u_cur - hl))


class BatchedDualSphereTrunk(nn.Module):
    def __init__(self, ens: int, s_dim: int, a_dim: int, hidden_dim: int, num_blocks: int = 2, spherical: bool = True, s_is_unit_sphere: bool = True):
        super().__init__()
        self.spherical, self.s_is_unit = bool(spherical), bool(s_is_unit_sphere)
        self.ca, self.cs, self.inv_rt2 = math.sqrt(float(a_dim)), max(3.0, 0.40 * math.sqrt(float(s_dim))), 1.0 / math.sqrt(2.0)
        if spherical:
            in_d, self.p_scale = (s_dim if s_is_unit_sphere else s_dim + 1) + a_dim + 1, math.sqrt(float(hidden_dim))
            self.proj, self.in_sc = BatchedSimBaV2UnitLinear(ens, in_d, hidden_dim), nn.Parameter(torch.full((ens, 1, hidden_dim), 1.0 / self.p_scale))
            self.blocks = nn.ModuleList([BatchedSimBaV2LERPBlock(ens, hidden_dim, hidden_dim, alpha_init=1.0 / float(num_blocks + 1)) for _ in range(num_blocks)])
        else:
            self.euclid = BatchedEuclideanSimBaTrunk(ens, s_dim + a_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, expansion=1, kaiming_in=False)

    def forward(self, s_e: torch.Tensor, a_e: torch.Tensor) -> torch.Tensor:
        if not self.spherical:
            return self.euclid(torch.cat([s_e, a_e], dim=-1))
        xs = s_e if self.s_is_unit else hypersphere_norm(torch.cat([s_e, torch.full((*s_e.shape[:-1], 1), self.cs, dtype=s_e.dtype, device=s_e.device)], dim=-1))
        xa = hypersphere_norm(torch.cat([a_e, torch.full((*a_e.shape[:-1], 1), self.ca, dtype=a_e.dtype, device=a_e.device)], dim=-1))
        h = hypersphere_norm(self.proj(self.inv_rt2 * torch.cat([xs, xa], dim=-1)) * (self.in_sc * self.p_scale))
        for blk in self.blocks:
            h = blk(h)
        return h


class ActionGroundedDPSR(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, cfg: UnifyConfig):
        super().__init__()
        self.ens, self.z_dim, self.act_dim, self.spherical = int(cfg.dpsr_ens), int(cfg.z_dim), int(act_dim), cfg.arm != "ablate_unreg_euclidean"
        hid = self.z_dim
        self.act_dist, self.rew_dist = LinearCategorical(num_bins=65, vmax=1.0, smooth_eps=0.02), ExactSymExpCategorical(num_bins=101, symlog_max=9.0, atom_scale=0.03, smooth_eps=0.04)
        self.dyn_trunk = BatchedDualSphereTrunk(self.ens, hid, act_dim, hid, num_blocks=2, spherical=self.spherical, s_is_unit_sphere=self.spherical)
        self.dz_head, self.do_head = BatchedSimBaV2ReadoutHead(self.ens, hid, hid, init_scale=0.10), BatchedSimBaV2ReadoutHead(self.ens, hid, obs_dim, init_scale=0.05)
        self.rew_head, self.cont_head = BatchedSimBaV2ReadoutHead(self.ens, hid, 303, init_scale=0.0), BatchedSimBaV2ReadoutHead(self.ens, hid, 3, init_scale=0.04, init_bias=2.8)
        if not self.spherical:
            for hd in (self.dz_head, self.do_head, self.rew_head, self.cont_head):
                hd.in_scale = 1.0
        self.inv_net, self.inv_out = CompactSimBaTrunk(2 * hid + 3, hidden_dim=hid, num_blocks=1, expansion=1), nn.Linear(hid, act_dim * 65)
        nn.init.orthogonal_(self.inv_out.weight, gain=0.03); nn.init.zeros_(self.inv_out.bias)

    def set_inv_grad(self, flag: bool) -> None:
        self.inv_net.requires_grad_(flag); self.inv_out.requires_grad_(flag)

    def forward_ens(self, z: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_e = z.unsqueeze(0).expand(self.ens, -1, -1) if z.ndim == 2 else z
        a_e = a.unsqueeze(0).expand(self.ens, -1, -1) if a.ndim == 2 else a
        h = self.dyn_trunk(z_e, a_e)
        zn = hypersphere_norm(z_e + 0.35 * self.dz_head(h)) if self.spherical else (z_e + 0.35 * self.dz_head(h))
        return zn, self.do_head(h), self.rew_head(h).view(self.ens, z_e.shape[1], 3, -1), self.cont_head(h)

    def inverse_logits(self, z0: torch.Tensor, zk: torch.Tensor, k_idx: int) -> torch.Tensor:
        koh = torch.zeros((z0.shape[0], 3), dtype=z0.dtype, device=z0.device); koh[:, k_idx] = 1.0
        diff = hypersphere_norm(zk - z0) if self.spherical else (zk - z0)
        return self.inv_out(self.inv_net(torch.cat([z0, diff, koh], dim=-1))).view(z0.shape[0], self.act_dim, 65)


class DualSphereCategoricalCritic(nn.Module):
    def __init__(self, s_dim: int, act_dim: int, cfg: UnifyConfig, s_is_unit_sphere: bool = True):
        super().__init__()
        self.sph, self.s_is_unit = cfg.arm != "ablate_unreg_euclidean", bool(s_is_unit_sphere)
        self.cs, hid = max(3.0, 0.40 * math.sqrt(float(s_dim))), int(cfg.critic_hidden)
        if self.sph:
            sin_d, self.p_scale = (s_dim if s_is_unit_sphere else s_dim + 1), math.sqrt(float(hid))
            self.v_proj, self.v_sc = BatchedSimBaV2UnitLinear(2, sin_d, hid), nn.Parameter(torch.full((2, 1, hid), 1.0 / self.p_scale))
            self.v_blk = BatchedSimBaV2LERPBlock(2, hid, hid, alpha_init=0.5)
        else:
            self.v_euclid = BatchedEuclideanSimBaTrunk(2, s_dim, hidden_dim=hid, num_blocks=1, expansion=1, kaiming_in=False)
        self.trunk = BatchedDualSphereTrunk(2, s_dim, act_dim, hid, num_blocks=cfg.num_blocks, spherical=self.sph, s_is_unit_sphere=s_is_unit_sphere)
        self.v_head, self.q_head, self.adv_head = BatchedSimBaV2ReadoutHead(2, hid, cfg.num_bins, init_scale=0.0), BatchedSimBaV2ReadoutHead(2, hid, cfg.num_bins, init_scale=0.0), BatchedSimBaV2ReadoutHead(2, hid, cfg.num_bins, init_scale=0.0)
        if not self.sph:
            for hd in (self.v_head, self.q_head, self.adv_head):
                hd.in_scale = 1.0

    def forward_v_logits(self, s: torch.Tensor) -> torch.Tensor:
        se = s.unsqueeze(0).expand(2, -1, -1)
        if not self.sph:
            return self.v_head(self.v_euclid(se))
        xs = se if self.s_is_unit else hypersphere_norm(torch.cat([se, torch.full((*se.shape[:-1], 1), self.cs, dtype=s.dtype, device=s.device)], dim=-1))
        return self.v_head(self.v_blk(hypersphere_norm(self.v_proj(xs) * (self.v_sc * self.p_scale))))

    def forward_all(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_sa = self.trunk(s.unsqueeze(0).expand(2, -1, -1), a.unsqueeze(0).expand(2, -1, -1))
        return self.forward_v_logits(s), self.q_head(h_sa), self.adv_head(h_sa)

    def min_q(self, s: torch.Tensor, a: torch.Tensor, val_dist: ExactSymExpCategorical, adv_dist: Optional[ExactSymExpCategorical] = None, a_ref: Optional[torch.Tensor] = None, s_a: Optional[torch.Tensor] = None) -> torch.Tensor:
        se = s.unsqueeze(0).expand(2, -1, -1)
        h_sa = self.trunk(se, a.unsqueeze(0).expand(2, -1, -1))
        qm = val_dist.decode(self.q_head(h_sa))
        if adv_dist is not None and a_ref is not None and s_a is not None:
            with torch.no_grad():
                adv_r = adv_dist.decode(self.adv_head(self.trunk(se.detach(), a_ref.detach().unsqueeze(0).expand(2, -1, -1))))
            qm = qm + 0.50 * s_a * (adv_dist.decode(self.adv_head(h_sa)) - adv_r)
        return torch.minimum(qm[0], qm[1])


class TrustRegionPolicyHead(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, cfg: UnifyConfig, in_is_unit_sphere: bool = True):
        super().__init__()
        sph, hid = cfg.arm != "ablate_unreg_euclidean", int(cfg.z_dim)
        self.direct_sphere = bool(sph and in_is_unit_sphere)
        if self.direct_sphere:
            self.b1, self.b2 = SimBaV2LERPBlock(hid, hid, alpha_init=0.33), SimBaV2LERPBlock(hid, hid, alpha_init=0.33)
            self.skip_head = SimBaV2ReadoutHead(hid, act_dim, init_scale=0.02)
        else:
            self.trunk = SimBaV2Trunk(in_dim, hidden_dim=hid, num_blocks=cfg.num_blocks, mlp_ratio=1.0) if sph else CompactSimBaTrunk(in_dim, hidden_dim=hid, num_blocks=cfg.num_blocks, expansion=1)
            self.skip_head = nn.Linear(in_dim, act_dim); nn.init.orthogonal_(self.skip_head.weight, gain=0.02); nn.init.zeros_(self.skip_head.bias)
        self.mean_head, self.std_head = SimBaV2ReadoutHead(hid, act_dim, init_scale=0.02), SimBaV2ReadoutHead(hid, act_dim, init_scale=0.02, init_bias=-0.4)

    def forward_trunk(self, s: torch.Tensor) -> torch.Tensor: return self.b2(self.b1(s)) if self.direct_sphere else self.trunk(s)
    def det_action(self, s: torch.Tensor) -> torch.Tensor: return torch.tanh(self.forward(s)[0])
    @torch.no_grad()
    def act_deterministic(self, s: torch.Tensor) -> torch.Tensor: return torch.tanh(self.forward(s)[0])

    def forward(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.forward_trunk(s)
        return 4.5 * torch.tanh((self.skip_head(s) + self.mean_head(h)) / 4.5), torch.clamp(self.std_head(h), -6.0, 0.50)

    def sample_both(self, s: torch.Tensor, detach_std: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, lstd = self.forward(s); le = lstd.detach() if detach_std else lstd; eps = torch.randn_like(mu); u = mu + eps * le.exp()
        lp = -0.5 * (eps.pow(2) + 2.0 * le + math.log(2.0 * math.pi)) - 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        return torch.tanh(u), torch.tanh(mu), lp.mean(dim=-1), lstd


class UnifiedAgent(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, cfg: UnifyConfig):
        super().__init__()
        self.obs_dim, self.act_dim, self.cfg = int(obs_dim), int(act_dim), cfg
        self.disconnected, self.use_sys2_sys3, self.spherical = cfg.arm == "ablate_disconnected_trunks", cfg.arm == "unified_plus_sys2_sys3", cfg.arm != "ablate_unreg_euclidean"
        self.val_dist = ExactSymExpCategorical(num_bins=cfg.num_bins, symlog_max=cfg.symlog_max, atom_scale=cfg.atom_scale, smooth_eps=0.04)
        self.adv_dist = ExactSymExpCategorical(num_bins=cfg.num_bins, symlog_max=2.5, atom_scale=1.0, smooth_eps=0.04)
        self.backbone, self.dpsr = UnifiedSequenceBackbone(obs_dim, act_dim, cfg), ActionGroundedDPSR(obs_dim, act_dim, cfg)
        ctrl_dim, s_unit = ((2 * obs_dim) if self.disconnected else cfg.z_dim), ((not self.disconnected) and self.spherical)
        self.critic = DualSphereCategoricalCritic(ctrl_dim, act_dim, cfg, s_is_unit_sphere=s_unit)
        self.policy = TrustRegionPolicyHead(ctrl_dim, act_dim, cfg, in_is_unit_sphere=s_unit)
        self.memory = LiveEpisodicSurpriseMemory(cfg.z_dim, act_dim, ECCDecisionConfig(mem_capacity=cfg.mem_capacity, k_mem=cfg.k_mem)) if self.use_sys2_sys3 else None

    def ctrl_state(self, tokens: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return tokens[:, -1, : 2 * self.obs_dim] if self.disconnected else z

    def deliberate_sys2_sys3(self, z0: torch.Tensor, pol_net: TrustRegionPolicyHead, s_ret: torch.Tensor, s_a: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, H, M = z0.shape[0], self.cfg.plan_horizon, self.cfg.dpsr_ens
        sa_eff = s_ret * 0.15 if s_a is None else s_a
        with torch.no_grad():
            a0_ref = pol_net.act_deterministic(z0)
            a_init = a0_ref.unsqueeze(1).expand(-1, H, -1).contiguous()
            mem_q = self.memory.fit_local_woodbury(z0, s_ret) if self.memory is not None else None

        def _eval_seq(a_seq: torch.Tensor) -> torch.Tensor:
            q0 = self.critic.min_q(z0, a_seq[:, 0], self.val_dist, self.adv_dist, a0_ref, sa_eff)
            ze, alive, ret, unc = z0.unsqueeze(0).expand(M, -1, -1), torch.ones((M, B), dtype=z0.dtype, device=z0.device), torch.zeros((M, B), dtype=z0.dtype, device=z0.device), torch.zeros((B,), dtype=z0.dtype, device=z0.device)
            for h in range(H):
                zn, _, r_log, c_log = self.dpsr.forward_ens(ze, a_seq[:, h])
                ret = ret + (self.cfg.gamma ** h) * alive * self.dpsr.rew_dist.decode(r_log[:, :, 0])
                alive, unc, ze = alive * torch.sigmoid(c_log[:, :, 0]), unc + zn.var(dim=0).mean(dim=-1), zn
            zf = ze.reshape(-1, self.cfg.z_dim)
            qf = self.critic.min_q(zf, pol_net.det_action(zf), self.val_dist).view(M, B)
            jv = 0.70 * q0 + 0.30 * ((ret + (self.cfg.gamma ** H) * alive * qf).mean(dim=0)) - self.cfg.beta_unc * s_ret * unc
            return jv + mem_q["gamma_mem"] * (mem_q["du_0"] + torch.sum(mem_q["g_a"] * (a_seq[:, 0] - mem_q["a_bar"]), dim=-1)) if mem_q is not None else jv

        a_cur, rho, j0 = a_init.clone(), 0.06, torch.zeros((B,), dtype=z0.dtype, device=z0.device)
        with torch.enable_grad():
            for ki in range(2):
                a_var = a_cur.detach().requires_grad_(True); jv = _eval_seq(a_var)
                if ki == 0:
                    j0 = jv.detach()
                (g,) = torch.autograd.grad(jv.sum(), a_var, create_graph=False)
                gn = torch.linalg.vector_norm(g.reshape(B, -1), dim=-1, keepdim=True).unsqueeze(-1) + 1e-6
                a_cur = torch.clamp(torch.clamp(a_var.detach() + 0.035 * (g / gn) * math.sqrt(float(H * self.act_dim)), a_init - rho, a_init + rho), -1.0, 1.0)
        with torch.no_grad():
            return torch.where((_eval_seq(a_cur) >= (j0 + 0.005 * sa_eff)).unsqueeze(-1), a_cur[:, 0], a_init[:, 0])


def collect_all_unit_weights(module: nn.Module) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    row_w, col_w = collect_projected_weights(module)
    return row_w, col_w, [sub.conv.weight for sub in module.modules() if isinstance(sub, CausalConv1dMixer)]


@torch.no_grad()
def project_all_unit_weights(row_w: List[torch.Tensor], col_w: List[torch.Tensor], conv_w: List[torch.Tensor]) -> None:
    project_simbav2_weights(row_w, col_w)
    for cw in conv_w:
        flat = cw.view(cw.shape[0], -1)
        flat.div_(torch.linalg.vector_norm(flat, dim=-1, keepdim=True).clamp_min(1e-8))


class UnifiedTrajectoryBuffer:
    def __init__(self, num_envs: int, cap: int, obs_dim: int, act_dim: int, cfg: UnifyConfig, device: torch.device):
        self.num_envs, self.cap, self.obs_dim, self.act_dim = int(num_envs), int(cap), int(obs_dim), int(act_dim)
        self.L, self.gamma, self.cfg, self.device = int(cfg.seq_len), float(cfg.gamma), cfg, device
        self.obs, self.next_obs = torch.zeros((num_envs, cap, obs_dim), device=device), torch.zeros((num_envs, cap, obs_dim), device=device)
        self.act = torch.zeros((num_envs, cap, act_dim), device=device)
        self.rew, self.term, self.expl_dev = torch.zeros((num_envs, cap), device=device), torch.zeros((num_envs, cap), device=device), torch.zeros((num_envs, cap), device=device)
        self.ep_start, self.ep_end = torch.zeros((num_envs, cap), dtype=torch.long, device=device), torch.full((num_envs, cap), 999_999_999, dtype=torch.long, device=device)
        self.ptr, self.cur_ep_start = 0, np.zeros((num_envs,), dtype=np.int64)
        self.ptr_f64, self.max_ptr = torch.ones((), dtype=torch.float64, device=device), torch.zeros((), dtype=torch.long, device=device)
        self.rec_lo_f64, self.rec_span_f64 = torch.zeros((), dtype=torch.float64, device=device), torch.ones((), dtype=torch.float64, device=device)
        self.obs_mean, self.obs_inv_std, self.delta_inv_std = torch.zeros((obs_dim,), device=device), torch.ones((obs_dim,), device=device), torch.ones((obs_dim,), device=device)
        ar = torch.arange(25, dtype=torch.float32, device=device)
        self.gamma_pows, self.ent_disc_pows = self.gamma ** ar, self.gamma * (1.0 - (self.gamma ** ar)) / max(1.0 - self.gamma, 1e-8)
        self.zero_act = torch.zeros((1, 1, act_dim), device=device)
        self.offs_at_o, self.offs_at_p, self.offs_af = torch.arange(-self.L, 1, device=device), torch.arange(-self.L, 0, device=device), torch.arange(-(self.L - 1), 1, device=device)

    def sync_rms(self, obs_rms: RunningMeanStd, delta_rms: ZeroCenteredRMS) -> None:
        self.obs_mean.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=self.device))
        self.obs_inv_std.copy_(torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=self.device) + 1e-8))
        self.delta_inv_std.copy_(torch.rsqrt(torch.as_tensor(delta_rms.sq_mean, dtype=torch.float32, device=self.device) + 1e-6))

    def norm_obs(self, o: torch.Tensor) -> torch.Tensor: return torch.clamp((o - self.obs_mean) * self.obs_inv_std, -10.0, 10.0)
    def norm_delta(self, d: torch.Tensor) -> torch.Tensor: return torch.clamp(d * self.delta_inv_std, -10.0, 10.0)

    def add_step(self, obs: np.ndarray, act: np.ndarray, rew: np.ndarray, next_obs: np.ndarray, term: np.ndarray, done: np.ndarray, expl_dev: np.ndarray) -> None:
        p = self.ptr
        for dst, src in ((self.obs, obs), (self.act, act), (self.rew, rew), (self.next_obs, next_obs), (self.term, term), (self.expl_dev, expl_dev)):
            dst[:, p].copy_(torch.as_tensor(src, dtype=torch.float32, device=self.device))
        self.ep_start[:, p].copy_(torch.as_tensor(self.cur_ep_start, dtype=torch.long, device=self.device))
        for i in range(self.num_envs):
            if done[i]:
                self.ep_end[i, int(self.cur_ep_start[i]) : p + 1] = p; self.cur_ep_start[i] = p + 1
        self.ptr, rlo = p + 1, max(0, p + 1 - self.cfg.recent_window_per_env)
        self.ptr_f64.fill_(float(self.ptr)); self.max_ptr.fill_(max(self.ptr - 1, 0))
        self.rec_lo_f64.fill_(float(rlo)); self.rec_span_f64.fill_(float(max(self.ptr - rlo, 1)))

    def _pack_tokens(self, o_w: torch.Tensor, raw_p: torch.Tensor, env_i: torch.Tensor, s: torch.Tensor, r_keep: torch.Tensor) -> torch.Tensor:
        valid_p, qp = raw_p >= s[:, None], torch.maximum(raw_p, s[:, None])
        pa = torch.where(valid_p.unsqueeze(-1), self.act[env_i[:, None], qp], self.zero_act)
        pr = symlog(torch.where(valid_p, self.rew[env_i[:, None], qp], 0.0)).unsqueeze(-1) * r_keep
        return torch.cat([self.norm_obs(o_w[:, 1:]), self.norm_delta(o_w[:, 1:] - o_w[:, :-1]) * valid_p.unsqueeze(-1).float(), pa, pr], dim=-1)

    def _tokens_after(self, env_i: torch.Tensor, last_q: torch.Tensor, s: torch.Tensor, r_keep: torch.Tensor) -> torch.Tensor:
        raw_p = last_q[:, None] + self.offs_af[None, :]
        o_w = torch.cat([self.obs[env_i[:, None], torch.maximum(raw_p, s[:, None])], self.next_obs[env_i, last_q].unsqueeze(1)], dim=1)
        return self._pack_tokens(o_w, raw_p, env_i, s, r_keep)

    def _horizon(self, env_i: torch.Tensor, t_i: torch.Tensor, s: torch.Tensor, e: torch.Tensor, n: int, r_keep: torch.Tensor):
        offs = torch.arange(n, dtype=torch.long, device=self.device)
        qg = t_i[:, None] + offs[None, :]
        val, qc = qg <= e[:, None], torch.minimum(qg, e[:, None])
        r_sum = torch.matmul(torch.where(val, self.rew[env_i[:, None], qc], 0.0), self.gamma_pows[:n])
        edev = torch.where(val & (offs[None, :] > 0), self.expl_dev[env_i[:, None], qc], 0.0).sum(dim=-1)
        last_q = torch.minimum(t_i + (n - 1), e)
        steps, alive = last_q - t_i + 1, 1.0 - self.term[env_i, last_q]
        return r_sum, alive, self.gamma_pows[steps] * alive, self.ent_disc_pows[steps] * alive, edev, self._tokens_after(env_i, last_q, s, r_keep)

    def sample_batch(self, batch_size: int, with_dpsr: bool = True, num_slices: int = 1) -> Dict[str, torch.Tensor]:
        Bs = batch_size // num_slices; B_rec, B_uni = Bs // 2, Bs - (Bs // 2)
        env_i = torch.clamp((torch.rand((batch_size,), dtype=torch.float64, device=self.device) * self.num_envs).long(), 0, self.num_envs - 1)
        t_u = torch.minimum((torch.rand((num_slices, B_uni), dtype=torch.float64, device=self.device) * self.ptr_f64).long(), self.max_ptr)
        t_r = torch.minimum((self.rec_lo_f64 + torch.rand((num_slices, B_rec), dtype=torch.float64, device=self.device) * self.rec_span_f64).long(), self.max_ptr)
        t_i = torch.cat([t_u, t_r], dim=1).reshape(-1)
        age = torch.clamp((self.ptr_f64.float() - t_i.float()) * float(self.num_envs), min=0.0)
        s, e = self.ep_start[env_i, t_i], torch.minimum(self.ep_end[env_i, t_i], self.max_ptr)
        r_keep = (torch.rand((batch_size, 1, 1), device=self.device) > 0.50).float()
        o_w0 = self.obs[env_i[:, None], torch.maximum(t_i[:, None] + self.offs_at_o[None, :], s[:, None])]
        tok0 = self._pack_tokens(o_w0, t_i[:, None] + self.offs_at_p[None, :], env_i, s, r_keep)
        r1, al1, bd1, ed1, _, btok1 = self._horizon(env_i, t_i, s, e, 1, r_keep)
        r5, al5, bd5, ed5, dev5, btok5 = self._horizon(env_i, t_i, s, e, 5, r_keep)
        r20, al20, bd20, ed20, dev20, btok20 = self._horizon(env_i, t_i, s, e, 20, r_keep)
        out = {"tok0": tok0, "a0": self.act[env_i, t_i], "age": age, "r1": r1, "al1": al1, "bd1": bd1, "ed1": ed1, "btok1": btok1, "r5": r5, "al5": al5, "bd5": bd5, "ed5": ed5, "dev5": dev5, "btok5": btok5, "r20": r20, "al20": al20, "bd20": bd20, "ed20": ed20, "dev20": dev20, "btok20": btok20}
        if with_dpsr:
            q1, q2 = torch.minimum(t_i + 1, e), torch.minimum(t_i + 2, e)
            sdo1 = symlog((self.next_obs[env_i, t_i] - self.obs[env_i, t_i]) * self.delta_inv_std)
            sdo2 = symlog((self.next_obs[env_i, q1] - self.obs[env_i, q1]) * self.delta_inv_std)
            out.update({"sdo1": sdo1, "sdo2": sdo2, "a1": self.act[env_i, q1], "r_step2": self.rew[env_i, q1], "tok_k2": self._tokens_after(env_i, q1, s, r_keep), "tok_k3": self._tokens_after(env_i, q2, s, r_keep), "m_k1": torch.ones_like(r1), "m_k2": ((t_i + 1 <= e) & (self.term[env_i, t_i] < 0.5)).float(), "m_k3": ((t_i + 2 <= e) & (self.term[env_i, t_i] < 0.5) & (self.term[env_i, q1] < 0.5)).float()})
        return out


class UnifiedEvalActor(EvalActor):
    def __init__(self, agent: UnifiedAgent, pol_eval: TrustRegionPolicyHead, obs_rms: RunningMeanStd, delta_rms: ZeroCenteredRMS, s_ret_val: float, device: torch.device, record_z: bool = False, bb_eval: Optional[UnifiedSequenceBackbone] = None, s_a_val: Optional[float] = None):
        self.cfg, self.obs_dim, self.act_dim, self.dev = agent.cfg, agent.obs_dim, agent.act_dim, device
        self.L, self.tok_dim, self.use_sys2, self.record_z = self.cfg.seq_len, 2 * self.obs_dim + self.act_dim + 1, agent.use_sys2_sys3, record_z
        self.agent, self.pol, self.bb = agent, pol_eval, (agent.backbone if bb_eval is None else bb_eval)
        self.obs_mean, self.obs_inv_std = obs_rms.mean.astype(np.float32).copy(), (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8)).copy()
        self.delta_inv_std = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6)).copy()
        self.s_ret_t = torch.tensor(float(s_ret_val), dtype=torch.float32, device=device)
        self.s_a_t = torch.tensor(float(0.15 * s_ret_val if s_a_val is None else s_a_val), dtype=torch.float32, device=device)
        self._st_tok, self._st_z, self._st_act = torch.zeros((1, self.L, self.tok_dim), device=device), torch.zeros((1, self.cfg.z_dim), device=device), torch.zeros((1, self.act_dim), device=device)

        def _infer() -> None:
            with torch.no_grad():
                zg = self.bb(self._st_tok); self._st_z.copy_(zg)
                self._st_act.copy_(self.agent.deliberate_sys2_sys3(zg, self.pol, self.s_ret_t, self.s_a_t) if self.use_sys2 else self.pol.act_deterministic(self.agent.ctrl_state(self._st_tok, zg)))

        self._infer_fn = _infer
        self._graph = _capture_graph(_infer) if (device.type == "cuda" and self.cfg.use_cuda_graph) else None
        self._buf, self._prev_act = np.zeros((self.L, self.tok_dim), dtype=np.float32), np.zeros((self.act_dim,), dtype=np.float32)
        self._prev_obs, self._prev_rew, self.last_z = None, 0.0, None

    def reset_episode(self) -> None: self._buf.fill(0.0); self._prev_act.fill(0.0); self._prev_obs, self._prev_rew, self.last_z = None, 0.0, None
    def observe_reward(self, r: float) -> None: self._prev_rew = float(r)

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = np.asarray(obs, dtype=np.float32)
        no = np.clip((o - self.obs_mean) * self.obs_inv_std, -10.0, 10.0)
        if self._prev_obs is None:
            self._buf[:] = np.concatenate([no, np.zeros_like(no), self._prev_act, [0.0]], axis=0).astype(np.float32)[None, :]
        else:
            ndo = np.clip((o - self._prev_obs) * self.delta_inv_std, -10.0, 10.0)
            sr = float(np.sign(self._prev_rew) * np.log1p(abs(self._prev_rew)))
            self._buf[:-1] = self._buf[1:]
            self._buf[-1] = np.concatenate([no, ndo, self._prev_act, [sr]], axis=0).astype(np.float32)
        self._prev_obs = o.copy()
        self._st_tok[0].copy_(torch.from_numpy(self._buf))
        self._graph.replay() if self._graph is not None else self._infer_fn()
        if self.record_z:
            self.last_z = self._st_z[0].detach().cpu().numpy().copy()
        a_np = np.clip(self._st_act[0].detach().cpu().numpy().astype(np.float32), -1.0, 1.0)
        self._prev_act, self._prev_rew = a_np.copy(), 0.0
        return a_np


def load_unify_ckpt(arm: str, task_id: str, seed: int, device: torch.device):
    ck = torch.load(CKPT_DIR / f"{arm}_{task_id}_seed{seed}.pt", map_location=device, weights_only=False)
    cfg = UnifyConfig(**{k: v for k, v in ck["config"].items() if k in UnifyConfig.__dataclass_fields__})
    ag = UnifiedAgent(ck["obs_dim"], ck["act_dim"], cfg).to(device); ag.load_state_dict(ck["agent_state"])
    if arm != "ablate_unreg_euclidean" and "bb_ema_state" in ck:
        ag.backbone.load_state_dict(ck["bb_ema_state"])
    pol_e = copy.deepcopy(ag.policy).to(device); pol_e.load_state_dict(ck["pol_ema_state"])
    ag.eval().requires_grad_(False); pol_e.eval().requires_grad_(False)
    o_rms, d_rms = RunningMeanStd(shape=(ck["obs_dim"],), clip=10.0), ZeroCenteredRMS(shape=(ck["obs_dim"],), clip=10.0)
    o_rms.mean, o_rms.var, d_rms.sq_mean = ck["obs_rms_mean"], ck["obs_rms_var"], ck["delta_rms_sq"]
    return ag, (ag.policy if arm == "ablate_unreg_euclidean" else pol_e), o_rms, d_rms, float(ck["s_ret"])


def train_unify_arm(arm: str, task_id: str, seed: int = 0, budget_override: Optional[int] = 300_000, eval_interval_override: Optional[int] = None, save_results: bool = True, verbose: bool = True) -> Dict[str, Any]:
    assert arm in ARM_NAMES and task_id in TASK_SPECS
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high"); set_global_seed(seed)

    unreg = arm == "ablate_unreg_euclidean"
    cfg = UnifyConfig(arm=arm, tr_ema_w=0.0 if unreg else 0.004, tr_dz_w=0.0 if unreg else 0.025)
    spec = TASK_SPECS[task_id]
    budget_steps = int(budget_override) if budget_override is not None else int(spec.budget_steps)
    eff_warmup, eval_interval = min(int(cfg.warmup_steps), max(320, budget_steps // 3)), int(eval_interval_override or spec.eval_interval)
    N, B, device = cfg.num_envs, cfg.batch_size, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph, use_fe = bool(cfg.use_cuda_graph and device.type == "cuda"), device.type == "cuda"

    envs = [make_env(task_id, seed=seed * 10_000 + 1 + i * 997) for i in range(N)]
    obs_dim, act_dim = int(envs[0].observation_space.shape[0]), int(envs[0].action_space.shape[0])
    tok_dim, targ_ent = 2 * obs_dim + act_dim + 1, -0.50
    obs_rms, delta_rms = RunningMeanStd(shape=(obs_dim,), clip=10.0), ZeroCenteredRMS(shape=(obs_dim,), clip=10.0)

    agent = UnifiedAgent(obs_dim, act_dim, cfg).to(device)
    bb_targ, crit_targ, pol_ema = copy.deepcopy(agent.backbone).to(device).requires_grad_(False), copy.deepcopy(agent.critic).to(device).requires_grad_(False), copy.deepcopy(agent.policy).to(device).requires_grad_(False)
    log_alpha = nn.Parameter(torch.tensor([math.log(0.03)], dtype=torch.float32, device=device))

    tracked_w = [(p, float(p.detach().norm().item())) for p in agent.parameters() if p.ndim >= 2 and float(p.detach().norm().item()) >= 4.0]
    bb_wd = [p for p in agent.backbone.parameters() if getattr(p, "_use_input_wd", False)]
    bb_nowd = [p for p in agent.backbone.parameters() if not getattr(p, "_use_input_wd", False)]
    dpsr_params, crit_params, pol_params = list(agent.dpsr.parameters()), list(agent.critic.parameters()), list(agent.policy.parameters())
    world_params = bb_wd + bb_nowd + dpsr_params + crit_params
    w_u, bt_u = collect_all_unit_weights(nn.ModuleList([agent.backbone, agent.dpsr, agent.critic])), collect_all_unit_weights(nn.ModuleList([bb_targ, crit_targ]))
    c_u, ct_u, p_u, pe_u = collect_all_unit_weights(agent.critic), collect_all_unit_weights(crit_targ), collect_all_unit_weights(agent.policy), collect_all_unit_weights(pol_ema)

    rep_opt = torch.optim.AdamW([{"params": bb_wd, "lr": cfg.lr, "weight_decay": 0.0 if unreg else cfg.input_wd}, {"params": bb_nowd, "lr": cfg.lr, "weight_decay": 0.0}, {"params": dpsr_params, "lr": cfg.lr, "weight_decay": 0.0}], capturable=use_graph, foreach=use_fe)
    crit_opt = torch.optim.AdamW(crit_params, lr=cfg.lr, weight_decay=0.0, capturable=use_graph, foreach=use_fe)
    pol_opt = torch.optim.AdamW(pol_params, lr=cfg.lr, weight_decay=0.0, capturable=use_graph, foreach=use_fe)
    alpha_opt = torch.optim.Adam([log_alpha], lr=1.5e-4, capturable=use_graph, foreach=use_fe)
    bb_pt, bbt_pt, cr_pt, crt_pt, po_pt, poe_pt = tuple(agent.backbone.parameters()), tuple(bb_targ.parameters()), tuple(agent.critic.parameters()), tuple(crit_targ.parameters()), tuple(agent.policy.parameters()), tuple(pol_ema.parameters())

    buffer = UnifiedTrajectoryBuffer(N, (budget_steps // N) + 64, obs_dim, act_dim, cfg, device)
    idx05, idx95 = max(0, int(0.05 * (B - 1))), min(B - 1, int(0.95 * (B - 1)))
    s_ret_ema, s_a_ema, ema_dec, diag = torch.tensor(1.0, device=device), torch.tensor(0.5, device=device), torch.tensor(0.0, device=device), torch.zeros((8,), device=device)
    pol_boot = agent.policy if unreg else pol_ema

    @torch.no_grad()
    def _build_p_tgt(b: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        zt1, zt5, zt20 = bb_targ(torch.cat([b["btok1"], b["btok5"], b["btok20"]], dim=0)).chunk(3, dim=0)
        st_cat = torch.cat([agent.ctrl_state(b["btok1"], zt1), agent.ctrl_state(b["btok5"], zt5), agent.ctrl_state(b["btok20"], zt20)], dim=0)
        ab_cat, _, lpb_cat, _ = pol_boot.sample_both(st_cat)
        qb1, qb5, qb20 = crit_targ.min_q(st_cat, ab_cat, agent.val_dist).chunk(3, dim=0)
        lp1, lp5, lp20 = lpb_cat.chunk(3, dim=0)
        tau_e = log_alpha.exp() * torch.clamp(s_a_ema, min=2e-3)
        y1, y5, y20 = b["r1"] + b["bd1"] * qb1 - b["ed1"] * tau_e * lp1, b["r5"] + b["bd5"] * qb5 - b["ed5"] * tau_e * lp5, b["r20"] + b["bd20"] * qb20 - b["ed20"] * tau_e * lp20
        w1 = torch.full_like(y1, 0.55)
        w5, w20 = 0.25 * torch.exp(-b["age"] / 20_000.0) * torch.exp(-1.2 * b["dev5"]), 0.20 * torch.exp(-b["age"] / 25_000.0) * torch.exp(-1.0 * b["dev20"])
        p_q = (w1.unsqueeze(-1) * agent.val_dist.encode(y1) + w5.unsqueeze(-1) * agent.val_dist.encode(y5) + w20.unsqueeze(-1) * agent.val_dist.encode(y20)) / (w1 + w5 + w20).unsqueeze(-1)
        return p_q, y1

    def _critic_loss(s_in: torch.Tensor, a_in: torch.Tensor, p_q: torch.Tensor, y1: torch.Tensor) -> torch.Tensor:
        vl, ql, al = agent.critic.forward_all(s_in, a_in)
        with torch.no_grad():
            vm = agent.val_dist.decode(vl).mean(dim=0)
            adv_raw = y1 - vm
            s_a_ema.mul_(ema_dec).add_((1.0 - ema_dec) * torch.clamp(torch.sqrt(adv_raw.pow(2).mean() + 1e-8), min=2e-3))
            a_pi = agent.policy.sample_both(s_in.detach())[0]
            pv, pa = agent.val_dist.encode(agent.critic.min_q(s_in.detach(), a_pi, agent.val_dist)), agent.adv_dist.encode(adv_raw / torch.clamp(s_a_ema, min=2e-3))
        return (-torch.sum(p_q.unsqueeze(0) * F.log_softmax(ql, dim=-1), dim=-1).mean()
                - 0.5 * torch.sum(pv.unsqueeze(0) * F.log_softmax(vl, dim=-1), dim=-1).mean()
                - 0.5 * torch.sum(pa.unsqueeze(0) * F.log_softmax(al, dim=-1), dim=-1).mean())

    def _update_policy(z0_d: torch.Tensor, s0_act: torch.Tensor, use_rollout: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        for p in world_params:
            p.requires_grad_(False)
        with torch.no_grad():
            a_ema_ref = pol_ema.act_deterministic(s0_act)
        a_st, a_dt, mlp0, lstd0 = agent.policy.sample_both(s0_act)
        q_dir = 0.75 * agent.critic.min_q(s0_act, a_st, agent.val_dist, agent.adv_dist, a_ema_ref, s_a_ema) + 0.25 * agent.critic.min_q(s0_act, a_dt, agent.val_dist, agent.adv_dist, a_ema_ref, s_a_ema)
        with torch.no_grad():
            sq, _ = torch.sort(q_dir.detach())
            s_ret_ema.mul_(ema_dec).add_((1.0 - ema_dec) * torch.clamp(torch.maximum(sq[idx95] - sq[idx05], 2.0 * q_dir.detach().std()), min=2e-2))
            s_norm = torch.clamp(torch.maximum(2.5 * s_a_ema, 0.35 * s_ret_ema), min=1e-2); ema_dec.fill_(0.985)
        alpha_det = log_alpha.exp().detach()
        if use_rollout and (not agent.disconnected):
            M = cfg.dpsr_ens
            zc, ac, lpc = z0_d.unsqueeze(0).expand(M, -1, -1), a_st.unsqueeze(0).expand(M, -1, -1), mlp0.unsqueeze(0).expand(M, -1)
            alive_c, ret_c, unc_c = torch.ones((M, B), device=device), torch.zeros((M, B), device=device), torch.zeros((B,), device=device)
            for h in range(cfg.plan_horizon):
                if h > 0:
                    acf, dhf, lpcf, _ = agent.policy.sample_both(scale_grad(zc, 0.85).reshape(M * B, cfg.z_dim), detach_std=True)
                    ac, lpc = (0.5 * acf + 0.5 * dhf).view(M, B, act_dim), lpcf.view(M, B)
                zn, _, r_l, c_l = agent.dpsr.forward_ens(zc, ac)
                ret_c = ret_c + (cfg.gamma ** h) * alive_c * (agent.dpsr.rew_dist.decode(r_l[:, :, 0]) - ((alpha_det * s_norm) * lpc if h > 0 else 0.0))
                alive_c, unc_c, zc = alive_c * torch.sigmoid(c_l[:, :, 0]), unc_c + zn.var(dim=0).mean(dim=-1), zn
            zf3 = scale_grad(zc, 0.85).reshape(M * B, cfg.z_dim)
            q3 = agent.critic.min_q(zf3, agent.policy.det_action(zf3), agent.val_dist).view(M, B)
            u_tot = (1.0 - cfg.rollout_blend) * q_dir + cfg.rollout_blend * ((ret_c + (cfg.gamma ** cfg.plan_horizon) * alive_c * q3).mean(dim=0) - cfg.beta_unc * s_norm * unc_c)
        else:
            u_tot = q_dir
        diff_tr = a_dt - a_ema_ref
        tr_pen = (cfg.tr_ema_w * diff_tr.pow(2).mean(dim=-1) + cfg.tr_dz_w * F.relu(diff_tr.abs() - cfg.tr_dz).pow(2).mean(dim=-1)).mean() if cfg.tr_ema_w > 0.0 else 0.0
        pol_loss = (alpha_det * mlp0 - (u_tot / s_norm) + 1e-3 * F.relu(-3.5 - lstd0).pow(2).mean(dim=-1)).mean() + tr_pen
        pol_opt.zero_grad(set_to_none=False); pol_loss.backward()
        p_gn = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.detach()) for p in pol_params if p.grad is not None]))
        nn.utils.clip_grad_norm_(pol_params, 10.0, foreach=use_fe); pol_opt.step()
        with torch.no_grad():
            project_all_unit_weights(*p_u); torch._foreach_lerp_(poe_pt, po_pt, 0.005); project_all_unit_weights(*pe_u)
        for p in world_params:
            p.requires_grad_(True)
        alpha_opt.zero_grad(set_to_none=False); (-(log_alpha * (mlp0.detach().mean() + targ_ent))).backward(); alpha_opt.step()
        with torch.no_grad():
            log_alpha.clamp_(math.log(1e-4), math.log(0.25))
        return pol_loss.detach(), q_dir.detach().mean(), s_norm.detach(), p_gn

    def run_learner_cycle() -> None:
        b = buffer.sample_batch(B, with_dpsr=True)
        z0, z1, z2, z3 = agent.backbone(torch.cat([b["tok0"], b["btok1"], b["tok_k2"], b["tok_k3"]], dim=0)).chunk(4, dim=0)
        p_q, y1 = _build_p_tgt(b)
        crit_loss = _critic_loss(agent.ctrl_state(b["tok0"], scale_grad(z0, 0.25)), b["a0"], p_q, y1)
        zh1, do_p1, r_log1, c_log1 = agent.dpsr.forward_ens(z0, b["a0"])
        zh2, do_p2, r_log2, _ = agent.dpsr.forward_ens(zh1, b["a1"])
        r_tgts = torch.stack([agent.dpsr.rew_dist.encode(b["r1"]), agent.dpsr.rew_dist.encode(b["r5"] / 4.0), agent.dpsr.rew_dist.encode(b["r20"] / 15.0)], dim=1)
        ce_r2 = -torch.sum(agent.dpsr.rew_dist.encode(b["r_step2"]).unsqueeze(0) * F.log_softmax(r_log2[:, :, 0], dim=-1), dim=-1)
        loss_rew = -torch.sum(r_tgts.unsqueeze(0) * F.log_softmax(r_log1, dim=-1), dim=-1).mean() + 0.75 * (ce_r2 * b["m_k2"].unsqueeze(0)).sum() / (cfg.dpsr_ens * b["m_k2"].sum() + 1e-6)
        loss_cont = F.binary_cross_entropy_with_logits(c_log1, torch.stack([b["al1"], b["al5"], b["al20"]], dim=-1).unsqueeze(0).expand_as(c_log1))
        ed2 = F.smooth_l1_loss(do_p2, b["sdo2"].unsqueeze(0).expand_as(do_p2), reduction="none", beta=0.5).mean(dim=-1)
        innov = F.smooth_l1_loss(do_p1, b["sdo1"].unsqueeze(0).expand_as(do_p1), beta=0.5) + 0.75 * (ed2 * b["m_k2"].unsqueeze(0)).sum() / (cfg.dpsr_ens * b["m_k2"].sum() + 1e-6)
        loss_lat = (1.0 - torch.sum(zh1 * z1.detach().unsqueeze(0), dim=-1)).mean() if agent.spherical else F.smooth_l1_loss(zh1, z1.detach().unsqueeze(0).expand_as(zh1))
        loss_inv = (agent.dpsr.act_dist.loss_masked(agent.dpsr.inverse_logits(z0, z1, 0), b["a0"], b["m_k1"]) + 0.7 * agent.dpsr.act_dist.loss_masked(agent.dpsr.inverse_logits(z0, z2, 1), b["a0"], b["m_k2"]) + 0.5 * agent.dpsr.act_dist.loss_masked(agent.dpsr.inverse_logits(z0, z3, 2), b["a0"], b["m_k3"])) / 2.2
        a_cf = torch.clamp(b["a0"] + torch.empty_like(b["a0"]).uniform_(-0.60, 0.60), -1.0, 1.0)
        zh_cf = agent.dpsr.forward_ens(z0.detach(), a_cf)[0]
        agent.dpsr.set_inv_grad(False)
        inv_cf = agent.dpsr.act_dist.loss_masked(agent.dpsr.inverse_logits(z0.detach().repeat(cfg.dpsr_ens, 1), zh_cf.reshape(-1, cfg.z_dim), 0), a_cf.repeat(cfg.dpsr_ens, 1), torch.ones((cfg.dpsr_ens * B,), device=device))
        agent.dpsr.set_inv_grad(True)
        dpsr_loss = innov + 0.35 * (loss_inv + inv_cf) + 0.35 * loss_rew + 0.25 * loss_cont + 0.35 * loss_lat
        rep_opt.zero_grad(set_to_none=False); crit_opt.zero_grad(set_to_none=False); (crit_loss + dpsr_loss).backward()
        w_gn = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.detach()) for p in world_params if p.grad is not None]))
        nn.utils.clip_grad_norm_(world_params, 10.0, foreach=use_fe); rep_opt.step(); crit_opt.step()
        with torch.no_grad():
            project_all_unit_weights(*w_u); torch._foreach_lerp_(bbt_pt, bb_pt, 0.005); torch._foreach_lerp_(crt_pt, cr_pt, 0.005); project_all_unit_weights(*bt_u)
        pol_l, q_m, s_ef, p_gn = _update_policy(z0.detach(), agent.ctrl_state(b["tok0"], z0.detach()), True)

        K = cfg.fast_slices
        with torch.no_grad():
            bp = buffer.sample_batch(K * B, with_dpsr=False, num_slices=K)
            zp_all = agent.backbone(bp["tok0"]).chunk(K, dim=0)
            sp_all = agent.ctrl_state(bp["tok0"], torch.cat(zp_all, dim=0)).chunk(K, dim=0)
            pq_all, y1_all = _build_p_tgt(bp)
            ap_all, pq_c, y1_c = bp["a0"].chunk(K, dim=0), pq_all.chunk(K, dim=0), y1_all.chunk(K, dim=0)
        for ki in range(K):
            crit_loss = _critic_loss(sp_all[ki], ap_all[ki], pq_c[ki], y1_c[ki])
            crit_opt.zero_grad(set_to_none=False); crit_loss.backward()
            nn.utils.clip_grad_norm_(crit_params, 10.0, foreach=use_fe); crit_opt.step()
            with torch.no_grad():
                project_all_unit_weights(*c_u); torch._foreach_lerp_(crt_pt, cr_pt, 0.005); project_all_unit_weights(*ct_u)
            pol_l, q_m, s_ef, p_gn = _update_policy(zp_all[ki], sp_all[ki], False)
        with torch.no_grad():
            diag[0], diag[1], diag[2], diag[3] = crit_loss.detach(), dpsr_loss.detach(), pol_l, log_alpha.exp().detach().squeeze(0)
            diag[4], diag[5], diag[6], diag[7] = q_m, s_ef, w_gn, p_gn

    learner_graph: Optional[torch.cuda.CUDAGraph] = None
    obs_np = np.stack([env.reset(seed=seed * 10_000 + 1 + i * 997)[0] for i, env in enumerate(envs)], axis=0).astype(np.float32)
    obs_rms.update(obs_np); buffer.sync_rms(obs_rms, delta_rms)
    env_tok = torch.zeros((N, cfg.seq_len, tok_dim), device=device)
    env_tok[:, :, :obs_dim] = buffer.norm_obs(torch.as_tensor(obs_np, device=device)).unsqueeze(1)
    rhos, ar1_eps = np.linspace(0.0, 0.35, N, dtype=np.float32)[:, None], np.zeros((N, act_dim), dtype=np.float32)
    rng, t0 = np.random.default_rng(seed * 7919 + 17), time.perf_counter()
    pol_for_eval, bb_for_eval = (agent.policy if unreg else pol_ema), (agent.backbone if unreg else bb_targ)

    def do_eval(step_num: int) -> Dict[str, Any]:
        ev = evaluate_policy(task_id, UnifiedEvalActor(agent, pol_for_eval, obs_rms, delta_rms, float(s_ret_ema.item()), device, bb_eval=bb_for_eval, s_a_val=float(s_a_ema.item())), num_episodes=cfg.eval_episodes)
        ev["step"], ev["wall_time_sec"] = int(step_num), round(time.perf_counter() - t0, 3)
        if verbose:
            print(f"[{arm:26s} | {task_id:22s} | s{seed}] step={step_num:7d} IQM={ev['iqm_return']:8.1f} Mean={ev['mean_return']:8.1f} Q={float(diag[4]):6.1f} dpsr={float(diag[1]):5.2f} t={ev['wall_time_sec']:5.1f}s", flush=True)
        return ev

    checkpoints, env_steps, cycle_idx, nan_count, next_eval = [do_eval(0)], 0, 0, 0, eval_interval
    while env_steps < budget_steps:
        for _ in range(cfg.collect_steps_per_env):
            if env_steps < eff_warmup:
                act_np, edev_np = rng.uniform(-1.0, 1.0, size=(N, act_dim)).astype(np.float32), np.zeros((N,), dtype=np.float32)
            else:
                with torch.no_grad():
                    z_c = agent.backbone(env_tok)
                    mu_c, lstd_c = agent.policy(agent.ctrl_state(env_tok, z_c))
                    if agent.use_sys2_sys3 and agent.memory is not None and agent.memory.size >= 64:
                        a_base = agent.deliberate_sys2_sys3(z_c, pol_ema, s_ret_ema, s_a_ema)
                        mu_base = torch.atanh(torch.clamp(a_base, -0.995, 0.995))
                    else:
                        a_base, mu_base = torch.tanh(mu_c), mu_c
                    std_np = np.maximum(lstd_c.exp().cpu().numpy(), 0.05)
                    ar1_eps = rhos * ar1_eps + np.sqrt(1.0 - rhos * rhos) * rng.standard_normal((N, act_dim)).astype(np.float32)
                    act_np = np.tanh(mu_base.cpu().numpy() + std_np * ar1_eps).astype(np.float32)
                    edev_np = np.mean(np.square(act_np - a_base.cpu().numpy()), axis=-1).astype(np.float32)

            nobs_l, robs_l, rew_l, term_l, done_l = [], [], [], [], []
            for i, env in enumerate(envs):
                no_i, r_i, term_i, trunc_i, _ = env.step(act_np[i]); di = bool(term_i or trunc_i)
                nobs_l.append(no_i); rew_l.append(float(r_i)); term_l.append(1.0 if term_i else 0.0); done_l.append(di)
                if di: robs_l.append(env.reset()[0]); ar1_eps[i] = 0.0
                else: robs_l.append(no_i)
            nobs_np, robs_np = np.stack(nobs_l).astype(np.float32), np.stack(robs_l).astype(np.float32)
            rew_np, term_np, done_np = np.asarray(rew_l, dtype=np.float32), np.asarray(term_l, dtype=np.float32), np.asarray(done_l, dtype=bool)
            if np.any(~done_np): delta_rms.update(nobs_np[~done_np] - obs_np[~done_np])
            obs_rms.update(robs_np); buffer.add_step(obs_np, act_np, rew_np, nobs_np, term_np, done_np, edev_np); buffer.sync_rms(obs_rms, delta_rms)
            with torch.no_grad():
                ro_t, oo_t = torch.as_tensor(robs_np, device=device), torch.as_tensor(obs_np, device=device)
                no_t = buffer.norm_obs(ro_t)
                new_tok = torch.cat([no_t, buffer.norm_delta(ro_t - oo_t), torch.as_tensor(act_np, device=device), symlog(torch.as_tensor(rew_np, device=device)).unsqueeze(-1)], dim=-1)
                env_tok[:, :-1].copy_(env_tok[:, 1:].clone()); env_tok[:, -1].copy_(new_tok)
                for i in range(N):
                    if done_np[i]:
                        env_tok[i].zero_(); env_tok[i, :, :obs_dim] = no_t[i].unsqueeze(0)
            obs_np, env_steps = robs_np, env_steps + N

        cycle_idx += 1
        if env_steps >= eff_warmup:
            if not use_graph: run_learner_cycle()
            elif learner_graph is None: learner_graph = _capture_graph(run_learner_cycle)
            else: learner_graph.replay()
            if torch.isnan(diag).any(): nan_count += 1
            if agent.use_sys2_sys3 and agent.memory is not None and (cycle_idx % 20 == 0):
                with torch.no_grad():
                    mb = buffer.sample_batch(128, with_dpsr=False)
                    zm, zt20_m = bb_targ(mb["tok0"]), bb_targ(mb["btok20"])
                    y_real = mb["r20"] + mb["bd20"] * crit_targ.min_q(zt20_m, pol_ema.act_deterministic(zt20_m), agent.val_dist)
                    agent.memory.insert_batch(zm, mb["a0"], y_real - agent.critic.min_q(zm, mb["a0"], agent.val_dist))

        while next_eval <= budget_steps and env_steps >= next_eval:
            checkpoints.append(do_eval(next_eval)); next_eval += eval_interval
        if env_steps >= budget_steps and checkpoints[-1]["step"] != budget_steps:
            checkpoints.append(do_eval(budget_steps))

    for env in envs:
        env.close()
    w_drift, wall_sec = float(np.mean([float(p.detach().norm().item()) / in0 for p, in0 in tracked_w])), time.perf_counter() - t0
    extra = {"arm": arm, "nan_count": nan_count, "steps_per_sec": round(budget_steps / max(wall_sec, 1e-6), 1), "weight_norm_ratio": round(w_drift, 4), "final_s_ret": round(float(s_ret_ema.item()), 4), "final_s_a": round(float(s_a_ema.item()), 4), "final_alpha": round(float(diag[3].item()), 5), "world_grad_norm": round(float(diag[6].item()), 4), "policy_grad_norm": round(float(diag[7].item()), 4)}
    if save_results:
        save_run_result(arm, task_id, seed, checkpoints, asdict(cfg), extra_metrics=extra, results_root=UNIFY_RESULTS_ROOT)
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({"arm": arm, "task_id": task_id, "seed": seed, "obs_dim": obs_dim, "act_dim": act_dim, "config": asdict(cfg), "agent_state": agent.state_dict(), "bb_ema_state": bb_targ.state_dict(), "pol_ema_state": pol_ema.state_dict(), "obs_rms_mean": obs_rms.mean, "obs_rms_var": obs_rms.var, "delta_rms_sq": delta_rms.sq_mean, "s_ret": float(s_ret_ema.item()), "s_a": float(s_a_ema.item()), "extra_metrics": extra}, CKPT_DIR / f"{arm}_{task_id}_seed{seed}.pt")
    return {"checkpoints": checkpoints, "extra_metrics": extra}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=str, default="unified_attn_1pass"); ap.add_argument("--task", type=str, default="humanoid")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--budget", type=int, default=300_000)
    ap.add_argument("--eval-interval", type=int, default=25_000); ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    train_unify_arm(args.arm, args.task, args.seed, args.budget, args.eval_interval, save_results=not args.no_save)


if __name__ == "__main__":
    main()
