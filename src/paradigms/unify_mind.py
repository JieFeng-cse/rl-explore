r"""
UNIFY-MIND (`algo_name="unify_mind"`): Unified Hyperspherical In-Context Predictive-Control Model.
  1. `HypersphericalCausalBackbone`: 2-layer nGPT/SimBaV2 Unrotated QK-Norm + ALiBi Causal Transformer (L=16) -> z_t in S^{255}.
  2. `DualSphereWorldCritic`: M=3 full-rank Dual-Sphere D-PSR Dynamics & Decoupled Multi-Horizon Nyquist-Vernier Critic on z_t.
  3. `UnifyMindAgent`: Shared-z_t (CKA=1.0) policy trained via H=3 rollouts + epistemic valence + TR-EMA + 1-step polish.
  4. `SequenceReplayBuffer`: On-GPU episode trajectory buffer with causal terminal-flush deconvolution.
"""
from __future__ import annotations
import argparse, copy, math, os, time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from src.baselines.simbav2_sac import (BatchedSimBaV2LERPBlock, BatchedSimBaV2ReadoutHead, BatchedSimBaV2UnitLinear,
    ExactSymExpCategorical, SimBaV2LERPBlock, SimBaV2ReadoutHead, SimBaV2UnitLinear, collect_projected_weights, hypersphere_norm, project_simbav2_weights)
from src.common.building_blocks import RunningMeanStd, set_global_seed, symlog
from src.envs.suite import ALL_TASKS, CORE_TASKS, TASK_SPECS, make_env
from src.eval.protocol import RESULTS_ROOT, evaluate_policy, save_run_result

CKPT_ROOT = RESULTS_ROOT / "unify_mind_ckpts"
def scale_grad(x: torch.Tensor, factor: float) -> torch.Tensor: return x * factor + x.detach() * (1.0 - factor)
def _grad_norm(params: List[nn.Parameter]) -> torch.Tensor:
    gs = [torch.linalg.vector_norm(p.grad.detach()) for p in params if p.grad is not None]
    return torch.linalg.vector_norm(torch.stack(gs)) if gs else torch.zeros(())
def _twin_order_q(q_m: torch.Tensor) -> torch.Tensor:
    qs = q_m.sort(dim=0).values; return 0.75 * qs[0] + 0.25 * qs[1]
def _action_ce(logits: torch.Tensor, target_a: torch.Tensor, num_bins: int = 65) -> torch.Tensor:
    idx_f = (torch.clamp(target_a.detach(), -1.0, 1.0) + 1.0) * (0.5 * float(num_bins - 1))
    lo = torch.clamp(idx_f.floor().long(), 0, num_bins - 2)
    w_hi, lp = idx_f - lo.float(), F.log_softmax(logits, dim=-1)
    return -((1.0 - w_hi) * lp.gather(-1, lo.unsqueeze(-1)).squeeze(-1) + w_hi * lp.gather(-1, (lo + 1).unsqueeze(-1)).squeeze(-1)).mean()


@dataclass(frozen=True)
class UnifyMindConfig:
    algo_name: str = "unify_mind"
    seq_len: int = 16; d_model: int = 256; n_heads: int = 4; n_layers: int = 2
    ensemble_size: int = 3; world_blocks: int = 2; ac_grad_scale: float = 0.50
    gamma: float = 0.99; h_short: int = 5; h_long: int = 25; plan_horizon: int = 3
    qv_bins: int = 101; rew_bins: int = 101; adv_bins: int = 101; act_bins: int = 65
    curiosity_coef: float = 0.22; caution_coef: float = 0.18; det_blend: float = 0.25
    tr_ema_weight: float = 0.002; tr_deadzone_weight: float = 0.020; tr_deadzone: float = 0.20; slew_weight: float = 0.002
    log_std_min: float = -5.0; log_std_max: float = 1.2; mean_limit: float = 4.5
    init_alpha: float = 0.01; min_alpha: float = 5e-4; max_alpha: float = 0.25
    ar1_rho_min: float = 0.20; ar1_rho_max: float = 0.88
    runtime_polish: bool = True; polish_lr: float = 0.035; polish_rho: float = 0.06
    num_envs: int = 8; collect_steps_per_env: int = 2; coupled_iters: int = 1; fast_iters: int = 3
    batch_size: int = 256; warmup_steps: int = 4_000; recent_window_per_env: int = 3_500; recent_batch_frac: float = 0.50
    lr: float = 3e-4; lr_end: float = 1e-4; alpha_lr: float = 1.5e-4; input_wd: float = 1e-4
    tau_targ: float = 0.005; tau_ema: float = 0.005; max_grad_norm: float = 10.0
    obs_clip: float = 10.0; eval_episodes: int = 16; use_cuda_graph: bool = True


class HypersphericalCausalBackbone(nn.Module):
    """2-Layer nGPT/SimBaV2 Unrotated QK-Norm + Multi-Timescale ALiBi Causal Transformer -> z_t in S^{d-1}."""
    def __init__(self, obs_dim: int, act_dim: int, cfg: UnifyMindConfig):
        super().__init__()
        self.obs_dim, self.act_dim, self.d = int(obs_dim), int(act_dim), int(cfg.d_model)
        self.n_heads, self.seq_len, self.head_dim = int(cfg.n_heads), int(cfg.seq_len), self.d // int(cfg.n_heads)
        self.p_scale, p_init = math.sqrt(float(self.d)), 1.0 / math.sqrt(float(cfg.d_model))
        tok_dim, cur_dim = 2 * self.obs_dim + self.act_dim + 1, 3 * self.obs_dim + 2 * self.act_dim
        self.c_tok, self.c_cur = max(3.0, 0.40 * math.sqrt(float(tok_dim))), max(3.0, 0.40 * math.sqrt(float(cur_dim)))
        self.in_proj, self.cur_proj = nn.Linear(tok_dim + 1, self.d), nn.Linear(cur_dim + 1, self.d)
        for lin in (self.in_proj, self.cur_proj):
            nn.init.orthogonal_(lin.weight, gain=1.0); nn.init.zeros_(lin.bias); lin.weight._use_input_wd = True  # type: ignore[attr-defined]
        self.in_sc, self.cur_sc = nn.Parameter(torch.full((self.d,), p_init)), nn.Parameter(torch.full((self.d,), p_init))
        self.qkv_projs = nn.ModuleList([SimBaV2UnitLinear(self.d, 3 * self.d) for _ in range(cfg.n_layers)])
        self.out_projs = nn.ModuleList([SimBaV2UnitLinear(self.d, self.d) for _ in range(cfg.n_layers)])
        self.ffns = nn.ModuleList([SimBaV2LERPBlock(self.d, self.d, alpha_init=0.25) for _ in range(cfg.n_layers)])
        self.post_block = SimBaV2LERPBlock(self.d, self.d, alpha_init=0.35)
        self.s_qk = nn.ParameterList([nn.Parameter(torch.full((1, self.n_heads, 1, 1), p_init)) for _ in range(cfg.n_layers)])
        self.alpha_attn = nn.ParameterList([nn.Parameter(torch.full((self.d,), p_init)) for _ in range(cfg.n_layers)])
        self.s_qk_const, self.alpha_attn_const, self.alpha_ctx_const = math.sqrt(float(self.head_dim)) * self.p_scale, 0.25 * self.p_scale, 0.35 * self.p_scale
        self.alpha_ctx = nn.Parameter(torch.full((self.d,), p_init))
        idx = torch.arange(self.seq_len, dtype=torch.float32)
        lag = (idx.unsqueeze(1) - idx.unsqueeze(0)).view(1, 1, self.seq_len, self.seq_len)
        slopes = torch.tensor([1.10, 0.40, 0.14, 0.03], dtype=torch.float32)[: self.n_heads].view(1, self.n_heads, 1, 1)
        self.register_buffer("alibi_mask", torch.where(lag >= 0, -slopes * lag, float("-inf")))

    def forward(self, tokens: torch.Tensor, static_gate: torch.Tensor) -> torch.Tensor:
        B, L, _ = tokens.shape
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=tokens.is_cuda):
            ct = torch.full((B, L, 1), self.c_tok, dtype=tokens.dtype, device=tokens.device)
            h, mask = hypersphere_norm(self.in_proj(hypersphere_norm(torch.cat([tokens, ct], dim=-1))) * (self.in_sc * self.p_scale)), self.alibi_mask[:, :, :L, :L]
            for i, ffn in enumerate(self.ffns):
                qkv = self.qkv_projs[i](h).view(B, L, 3, self.n_heads, self.head_dim)
                q, k, v = hypersphere_norm(qkv[:, :, 0].transpose(1, 2)), hypersphere_norm(qkv[:, :, 1].transpose(1, 2)), qkv[:, :, 2].transpose(1, 2)
                g_a = hypersphere_norm(self.out_projs[i](F.scaled_dot_product_attention(q * (self.s_qk[i] * self.s_qk_const), k, v, attn_mask=mask, scale=1.0).transpose(1, 2).reshape(B, L, self.d)))
                h = ffn(hypersphere_norm(h + (self.alpha_attn[i] * self.alpha_attn_const) * (g_a - h)))
            o_t, do_t, pa_t = tokens[:, -1, : self.obs_dim], tokens[:, -1, self.obs_dim : 2 * self.obs_dim], tokens[:, -1, 2 * self.obs_dim : 2 * self.obs_dim + self.act_dim]
            pa2_t = tokens[:, -2, 2 * self.obs_dim : 2 * self.obs_dim + self.act_dim] if L >= 2 else torch.zeros_like(pa_t)
            cc = torch.full((B, 1), self.c_cur, dtype=tokens.dtype, device=tokens.device)
            u_cur = hypersphere_norm(self.cur_proj(hypersphere_norm(torch.cat([o_t, 1.5 * (o_t * static_gate), do_t, 1.5 * pa_t, 1.5 * pa2_t, cc], dim=-1))) * (self.cur_sc * self.p_scale))
            out = self.post_block(hypersphere_norm(u_cur + (self.alpha_ctx * self.alpha_ctx_const) * (h[:, -1, :] - u_cur)))
        return hypersphere_norm(out.float())


class DualSphereWorldCritic(nn.Module):
    """M=3 Full-Rank Dual-Sphere Action-Grounded D-PSR Dynamics & Interference-Free Multi-Horizon Critic on z_t."""
    def __init__(self, obs_dim: int, act_dim: int, cfg: UnifyMindConfig):
        super().__init__()
        self.ens, self.obs_dim, self.act_dim, self.d = int(cfg.ensemble_size), int(obs_dim), int(act_dim), int(cfg.d_model)
        self.act_bins, self.rew_bins = int(cfg.act_bins), int(cfg.rew_bins)
        self.ca_val, self.inv_sqrt2, self.p_scale = 0.50 * math.sqrt(float(max(self.act_dim, 1))), 1.0 / math.sqrt(2.0), math.sqrt(float(self.d))
        p_init, a_sa = 1.0 / self.p_scale, 1.0 / float(cfg.world_blocks + 1)
        # Branch A (Multi-Horizon Critic & Vernier) and Branch B (D-PSR Dynamics, Innovation & Spectra) on z_t
        self.vs_proj, self.vs_sc = BatchedSimBaV2UnitLinear(self.ens, self.d, self.d), nn.Parameter(torch.full((self.ens, 1, self.d), p_init))
        self.vs_block, self.v_head = BatchedSimBaV2LERPBlock(self.ens, self.d, self.d, 0.35), BatchedSimBaV2ReadoutHead(self.ens, self.d, cfg.qv_bins, 0.0)
        self.qsa_proj, self.qsa_sc = BatchedSimBaV2UnitLinear(self.ens, self.d + self.act_dim + 1, self.d), nn.Parameter(torch.full((self.ens, 1, self.d), p_init))
        self.qsa_blocks = nn.ModuleList([BatchedSimBaV2LERPBlock(self.ens, self.d, self.d, a_sa) for _ in range(cfg.world_blocks)])
        self.q_head, self.adv_head = BatchedSimBaV2ReadoutHead(self.ens, self.d, cfg.qv_bins, 0.01), BatchedSimBaV2ReadoutHead(self.ens, self.d, cfg.adv_bins, 0.0)
        self.ds_proj, self.ds_sc = BatchedSimBaV2UnitLinear(self.ens, self.d, self.d), nn.Parameter(torch.full((self.ens, 1, self.d), p_init))
        self.ds_block, self.drift_head = BatchedSimBaV2LERPBlock(self.ens, self.d, self.d, 0.35), BatchedSimBaV2UnitLinear(self.ens, self.d, self.d)
        self.alpha_drift, self.alpha_drift_const = nn.Parameter(torch.full((self.ens, 1, self.d), p_init)), 0.25 * self.p_scale
        self.dsa_proj, self.dsa_sc = BatchedSimBaV2UnitLinear(self.ens, self.d + self.act_dim + 1, self.d), nn.Parameter(torch.full((self.ens, 1, self.d), p_init))
        self.dsa_blocks = nn.ModuleList([BatchedSimBaV2LERPBlock(self.ens, self.d, self.d, a_sa) for _ in range(cfg.world_blocks)])
        self.steer_head, self.delta_o_head = BatchedSimBaV2ReadoutHead(self.ens, self.d, self.d, 0.15), BatchedSimBaV2ReadoutHead(self.ens, self.d, self.obs_dim, 0.05)
        self.rmh_head, self.cmh_head = BatchedSimBaV2ReadoutHead(self.ens, self.d, 3 * self.rew_bins, 0.0), BatchedSimBaV2ReadoutHead(self.ens, self.d, 3, 0.05, 3.0)
        self.inv_proj, self.inv_sc = SimBaV2UnitLinear(2 * self.d + 3, self.d), nn.Parameter(torch.full((self.d,), p_init))
        self.inv_block, self.inv_head = SimBaV2LERPBlock(self.d, self.d, 0.35), SimBaV2ReadoutHead(self.d, self.act_dim * self.act_bins, 0.05)

    def critic_modules(self) -> nn.ModuleList: return nn.ModuleList([self.vs_proj, self.vs_block, self.v_head, self.qsa_proj, self.qsa_blocks, self.q_head, self.adv_head])
    def critic_parameters(self) -> List[nn.Parameter]: return list(self.critic_modules().parameters()) + [self.vs_sc, self.qsa_sc]
    def dyn_modules(self) -> nn.ModuleList: return nn.ModuleList([self.ds_proj, self.ds_block, self.drift_head, self.dsa_proj, self.dsa_blocks, self.steer_head, self.delta_o_head, self.rmh_head, self.cmh_head, self.inv_proj, self.inv_block, self.inv_head])
    def dyn_parameters(self) -> List[nn.Parameter]: return list(self.dyn_modules().parameters()) + [self.ds_sc, self.alpha_drift, self.dsa_sc, self.inv_sc]
    def _ens(self, x: torch.Tensor) -> torch.Tensor: return x if x.ndim == 3 else x.unsqueeze(0).expand(self.ens, -1, -1)

    def _dual_in(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        ze, ae = self._ens(z), self._ens(a)
        ca = torch.full((*ae.shape[:-1], 1), self.ca_val, dtype=ae.dtype, device=ae.device)
        return self.inv_sqrt2 * torch.cat([ze, hypersphere_norm(torch.cat([ae, ca], dim=-1))], dim=-1)

    def forward_q_trunk(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        h = hypersphere_norm(self.qsa_proj(self._dual_in(z, a)) * (self.qsa_sc * self.p_scale))
        for blk in self.qsa_blocks: h = blk(h)
        return h
    def forward_dyn_trunk(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        h = hypersphere_norm(self.dsa_proj(self._dual_in(z, a)) * (self.dsa_sc * self.p_scale))
        for blk in self.dsa_blocks: h = blk(h)
        return h
    def set_inv_grad(self, flag: bool) -> None:
        for mod in (self.inv_proj, self.inv_block, self.inv_head): mod.requires_grad_(flag)
        self.inv_sc.requires_grad_(flag)

    def forward_critic(self, z: torch.Tensor, a: torch.Tensor) -> Dict[str, torch.Tensor]:
        ze = self._ens(z)
        hv = self.vs_block(hypersphere_norm(self.vs_proj(ze) * (self.vs_sc * self.p_scale)))
        hq = self.forward_q_trunk(z, a)
        return {"v_logits": self.v_head(hv), "q_logits": self.q_head(hq), "adv_logits": self.adv_head(hq)}

    def forward_dynamics(self, z: torch.Tensor, a: torch.Tensor, a_bar: torch.Tensor, compute_spectra: bool = True) -> Dict[str, torch.Tensor]:
        ze = self._ens(z)
        hd_s = self.ds_block(hypersphere_norm(self.ds_proj(ze) * (self.ds_sc * self.p_scale)))
        f_drift = hypersphere_norm(ze + (self.alpha_drift * self.alpha_drift_const) * (hypersphere_norm(self.drift_head(hd_s)) - ze))
        hd, hd_ref = self.forward_dyn_trunk(z, a), self.forward_dyn_trunk(z.detach(), a_bar.detach())
        out = {"z_next": hypersphere_norm(f_drift + (self.steer_head(hd) - self.steer_head(hd_ref))), "pred_delta_o": self.delta_o_head(hd)}
        if compute_spectra:
            out["rmh_logits"], out["cmh_logits"] = self.rmh_head(hd).view(self.ens, hd.shape[1], 3, self.rew_bins), self.cmh_head(hd)
        return out

    def predict_inverse_action(self, z_t: torch.Tensor, z_fut: torch.Tensor, step_k: int) -> torch.Tensor:
        k_oh = F.one_hot(torch.full((z_t.shape[0],), int(step_k - 1), dtype=torch.long, device=z_t.device), num_classes=3).to(z_t.dtype)
        inp = hypersphere_norm(torch.cat([z_t, hypersphere_norm(z_fut - z_t), k_oh], dim=-1))
        return self.inv_head(self.inv_block(hypersphere_norm(self.inv_proj(inp) * (self.inv_sc * self.p_scale)))).view(z_t.shape[0], self.act_dim, self.act_bins)


class UnifyMindAgent(nn.Module):
    """Unified Hyperspherical Agent combining Backbone, World-Critic, and Shared-z_t Decision Head."""
    def __init__(self, obs_dim: int, act_dim: int, cfg: UnifyMindConfig = UnifyMindConfig()):
        super().__init__()
        self.obs_dim, self.act_dim, self.cfg = int(obs_dim), int(act_dim), cfg
        self.backbone, self.world = HypersphericalCausalBackbone(obs_dim, act_dim, cfg), DualSphereWorldCritic(obs_dim, act_dim, cfg)
        self.pi_net = nn.ModuleList([SimBaV2LERPBlock(cfg.d_model, cfg.d_model, 0.33), SimBaV2LERPBlock(cfg.d_model, cfg.d_model, 0.33),
                                     SimBaV2ReadoutHead(cfg.d_model, act_dim, 0.02), SimBaV2ReadoutHead(cfg.d_model, act_dim, 0.02), SimBaV2ReadoutHead(cfg.d_model, act_dim, 0.02, -0.4)])
        self.backbone_ema, self.world_targ, self.pi_net_ema = copy.deepcopy(self.backbone), copy.deepcopy(self.world), copy.deepcopy(self.pi_net)
        for mod in (self.backbone_ema, self.world_targ, self.pi_net_ema): mod.requires_grad_(False)
        self.qv_dist, self.rew_dist, self.adv_dist = ExactSymExpCategorical(cfg.qv_bins, 10.0, 1.0, 0.04), ExactSymExpCategorical(cfg.rew_bins, 9.0, 0.03, 0.04), ExactSymExpCategorical(cfg.adv_bins, 2.0, 1.0, 0.04)
        for k in ("obs_mean", "static_gate"): self.register_buffer(k, torch.zeros((obs_dim,), dtype=torch.float32))
        for k in ("obs_inv_std", "delta_inv_rms"): self.register_buffer(k, torch.ones((obs_dim,), dtype=torch.float32))
        for k in ("s_a_ema", "s_ret_ema", "q_abs_ema", "q_hi_ema", "alive_ema"): self.register_buffer(k, torch.tensor(1.0, dtype=torch.float32))
        self._raw_pack_np, self._last_eval_act, self._eval_step = np.zeros((1, cfg.seq_len, 2 * obs_dim + act_dim + 2), np.float32), np.zeros((act_dim,), np.float32), 0
        self._eval_graph: Optional[torch.cuda.CUDAGraph] = None; self._eval_in_gpu: Optional[torch.Tensor] = None; self._eval_out_gpu: Optional[torch.Tensor] = None

    def build_tokens(self, obs_s: torch.Tensor, prev_obs_s: torch.Tensor, prev_act_s: torch.Tensor, clk_s: torch.Tensor, valid_d: torch.Tensor) -> torch.Tensor:
        no, vm = torch.clamp((obs_s - self.obs_mean) * self.obs_inv_std, -self.cfg.obs_clip, self.cfg.obs_clip), valid_d.unsqueeze(-1)
        return torch.cat([no, torch.clamp((obs_s - prev_obs_s) * vm * self.delta_inv_rms, -self.cfg.obs_clip, self.cfg.obs_clip), prev_act_s * vm, clk_s], dim=-1)

    def encode_tokens(self, tokens: torch.Tensor, use_ema: bool = False) -> torch.Tensor: return (self.backbone_ema if use_ema else self.backbone)(tokens, self.static_gate)
    def target_q(self, z_targ: torch.Tensor, a_next: torch.Tensor) -> torch.Tensor: return _twin_order_q(self.qv_dist.decode(self.world_targ.q_head(self.world_targ.forward_q_trunk(z_targ, a_next))))
    def reset_episode(self) -> None: self._raw_pack_np.fill(0.0); self._eval_step = 0

    def encode_window(self, obs_hist: torch.Tensor, act_hist: torch.Tensor, ep_step: Optional[torch.Tensor] = None, use_ema: bool = True) -> torch.Tensor:
        B, L, _ = obs_hist.shape
        prev_obs = torch.cat([obs_hist[:, :1, :], obs_hist[:, :-1, :]], dim=1)
        prev_act = torch.cat([torch.zeros((B, 1, self.act_dim), dtype=obs_hist.dtype, device=obs_hist.device), act_hist], dim=1) if act_hist.shape[1] == L - 1 else act_hist
        valid_d = (prev_act.abs().sum(dim=-1) + (obs_hist - prev_obs).abs().sum(dim=-1) > 1e-12).float()
        offs = torch.arange(-(L - 1), 1, dtype=obs_hist.dtype, device=obs_hist.device).view(1, L)
        clk = symlog((torch.arange(L, dtype=obs_hist.dtype, device=obs_hist.device).view(1, L, 1).expand(B, -1, -1) if ep_step is None else torch.clamp(ep_step.view(B, 1) + offs, min=0.0).unsqueeze(-1)) * 0.02)
        return self.encode_tokens(self.build_tokens(obs_hist, prev_obs, prev_act, clk, valid_d), use_ema=use_ema)

    def policy_forward(self, z: torch.Tensor, use_ema: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        b1, b2, sk, mh, sh = self.pi_net_ema if use_ema else self.pi_net
        zf = z.reshape(-1, z.shape[-1])
        hf, lim = b2(b1(zf)), self.cfg.mean_limit
        return (lim * torch.tanh((sk(zf) + mh(hf)) / lim)).reshape(*z.shape[:-1], self.act_dim), torch.clamp(sh(hf), self.cfg.log_std_min, self.cfg.log_std_max).reshape(*z.shape[:-1], self.act_dim)

    def policy_sample(self, z: torch.Tensor, custom_noise: Optional[torch.Tensor] = None, use_ema: bool = False, detach_std: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.policy_forward(z, use_ema=use_ema)
        lstd_eff = log_std.detach() if detach_std else log_std
        eps = torch.randn_like(mean) if custom_noise is None else custom_noise
        u = mean + eps * lstd_eff.exp()
        lp = -0.5 * (eps.pow(2) + 2.0 * lstd_eff + math.log(2.0 * math.pi)) - 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        return torch.tanh(u), torch.tanh(mean), lp.mean(dim=-1), log_std

    def nyquist_weight(self) -> torch.Tensor:
        loc_gate = torch.clamp((self.s_a_ema - 0.15) / 0.35, 0.0, 1.0)
        return loc_gate * torch.clamp(0.15 + 0.70 * torch.clamp((0.2214 * (self.q_abs_ema + 1.0) / (self.s_a_ema + 1e-4) - 3.5) / 5.5, 0.0, 1.0), 0.0, 0.85)

    def step_latent(self, z: torch.Tensor, a: torch.Tensor, use_targ: bool = False) -> torch.Tensor:
        with torch.no_grad(): a_bar = torch.tanh(self.policy_forward(z.detach(), use_ema=True)[0])
        return (self.world_targ if use_targ else self.world).forward_dynamics(z, a, a_bar, compute_spectra=False)["z_next"]

    def epistemic_valence(self, q0_est: torch.Tensor, c0_min: torch.Tensor) -> torch.Tensor:
        plat = torch.sigmoid((0.015 - self.s_a_ema / (self.q_abs_ema + 0.20)) / 0.004) * torch.sigmoid((self.alive_ema - 0.97) / 0.008)
        high = torch.sigmoid((q0_est.detach() - self.q_hi_ema) / (0.5 * self.s_ret_ema + 0.10))
        return self.cfg.curiosity_coef * plat - self.cfg.caution_coef * torch.maximum(torch.clamp((0.97 - c0_min.detach()) / 0.05, 0.0, 1.0), high * torch.sigmoid((0.995 - self.alive_ema) / 0.005))

    def evaluate_fast_objective(self, z0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w_nyq, s_eff = self.nyquist_weight(), torch.clamp(self.s_ret_ema, min=0.25)
        a_s, a_d, lp0, lstd0 = self.policy_sample(z0, use_ema=False)
        with torch.no_grad():
            a_bar = torch.tanh(self.policy_forward(z0, use_ema=True)[0])
            adv_ref = self.adv_dist.decode(self.world.adv_head(self.world.forward_q_trunk(z0, a_bar)))
        hq_pair = self.world.forward_q_trunk(torch.cat([z0, z0], dim=0), torch.cat([a_s, a_d], dim=0))
        qm_pair = self.qv_dist.decode(self.world.q_head(hq_pair)) + w_nyq * self.s_a_ema * (self.adv_dist.decode(self.world.adv_head(hq_pair)) - adv_ref.repeat(1, 2))
        qs_m, qd_m = torch.chunk(qm_pair, 2, dim=1)
        q_st, q_dt = _twin_order_q(qs_m), _twin_order_q(qd_m)
        dyn_d = self.world.forward_dynamics(z0.detach(), a_d, a_bar, compute_spectra=False)
        sig_ep = qd_m.std(dim=0, unbiased=False) + 0.35 * s_eff * dyn_d["z_next"].std(dim=0, unbiased=False).norm(dim=-1)
        return (1.0 - self.cfg.det_blend) * q_st + self.cfg.det_blend * q_dt + self.epistemic_valence(q_st, self.alive_ema.expand_as(q_st)) * sig_ep, lp0, lstd0, a_d

    def evaluate_counterfactual_rollout(self, z0: torch.Tensor, horizon: int = 3) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        M, B, w_nyq, s_eff = self.cfg.ensemble_size, z0.shape[0], self.nyquist_weight(), torch.clamp(self.s_ret_ema, min=0.25)
        z_cur, q_l, r_l, c_l, sig_l, det_a = z0.unsqueeze(0).expand(M, -1, -1), [], [], [], [], []
        lp0, lstd0, q_det0 = torch.zeros((B,), dtype=z0.dtype, device=z0.device), torch.zeros((B, self.act_dim), dtype=z0.dtype, device=z0.device), torch.zeros((B,), dtype=z0.dtype, device=z0.device)
        for h in range(horizon):
            z_in = z_cur if h == 0 else scale_grad(z_cur, 0.85)
            a_s, dh, lp_h, lstd_h = self.policy_sample(z_in, custom_noise=torch.randn((1, B, self.act_dim), dtype=z0.dtype, device=z0.device).expand(M, -1, -1), use_ema=False, detach_std=(h > 0))
            det_a.append(dh[0] if h == 0 else dh.mean(dim=0))
            with torch.no_grad():
                a_bar = torch.tanh(self.policy_forward(z_in.detach(), use_ema=True)[0])
                adv_ref = self.adv_dist.decode(self.world.adv_head(self.world.forward_q_trunk(z_in.detach(), a_bar)))
            act_h = a_s if h == 0 else (0.5 * a_s + 0.5 * dh)
            hq = self.world.forward_q_trunk(z_in, act_h)
            q_m = self.qv_dist.decode(self.world.q_head(hq)) + w_nyq * self.s_a_ema * (self.adv_dist.decode(self.world.adv_head(hq)) - adv_ref)
            dyn = self.world.forward_dynamics(z_in, act_h, a_bar, compute_spectra=True)
            c_m, zn = torch.sigmoid(dyn["cmh_logits"][:, :, 0]), dyn["z_next"]
            if h == 0:
                lp0, lstd0, hd0 = lp_h[0], lstd_h[0], self.world.forward_q_trunk(z0, dh[0])
                qd0_m = self.qv_dist.decode(self.world.q_head(hd0)) + w_nyq * self.s_a_ema * (self.adv_dist.decode(self.world.adv_head(hd0)) - adv_ref)
                q_det0 = _twin_order_q(qd0_m)
                dyn0_d = self.world.forward_dynamics(z0.detach(), dh[0], a_bar[0], compute_spectra=False)
                sig_z = dyn0_d["z_next"].std(dim=0, unbiased=False).norm(dim=-1) + 0.25 * dyn0_d["pred_delta_o"].std(dim=0, unbiased=False).mean(dim=-1)
                sig_l.append(qd0_m.std(dim=0, unbiased=False) + 0.40 * s_eff * sig_z)
            else:
                sig_z = zn.std(dim=0, unbiased=False).norm(dim=-1) + 0.25 * dyn["pred_delta_o"].std(dim=0, unbiased=False).mean(dim=-1)
                sig_l.append(q_m.std(dim=0, unbiased=False) + 0.40 * s_eff * sig_z)
            q_l.append(_twin_order_q(q_m)); r_l.append(self.rew_dist.decode(dyn["rmh_logits"][:, :, 0, :]).mean(dim=0)); c_l.append(0.5 * c_m.min(dim=0).values + 0.5 * c_m.mean(dim=0))
            z_cur = zn
        lam_ep, gam = self.epistemic_valence(q_l[0], c_l[0]), self.cfg.gamma
        v3 = _twin_order_q(self.qv_dist.decode(self.world.v_head(self.world.vs_block(hypersphere_norm(self.world.vs_proj(z_cur) * (self.world.vs_sc * self.world.p_scale))))))
        g1, g2 = r_l[0] + gam * c_l[0] * q_l[1], r_l[0] + gam * c_l[0] * (r_l[1] + gam * c_l[1] * q_l[2])
        g3 = r_l[0] + gam * c_l[0] * (r_l[1] + gam * c_l[1] * (r_l[2] + gam * c_l[2] * v3))
        ep_j = (sig_l[0] + gam * c_l[0].detach() * sig_l[1] + (gam ** 2) * (c_l[0] * c_l[1]).detach() * sig_l[2]) / 2.97
        return (1.0 - self.cfg.det_blend) * (0.40 * q_l[0] + 0.20 * g1 + 0.20 * g2 + 0.20 * g3) + self.cfg.det_blend * q_det0 + lam_ep * ep_j, lp0, lstd0, det_a[0], (det_a[1] - det_a[0]).pow(2).mean(dim=-1)

    def runtime_select_action(self, z_t: torch.Tensor, polish: Optional[bool] = None) -> torch.Tensor:
        with torch.no_grad(): a0 = torch.tanh(self.policy_forward(z_t, use_ema=True)[0])
        if not (self.cfg.runtime_polish if polish is None else bool(polish)): return a0
        w_nyq, s_eff, wt = self.nyquist_weight(), torch.clamp(self.s_ret_ema, min=0.25), self.world_targ
        with torch.no_grad(): adv_ref = self.adv_dist.decode(wt.adv_head(wt.forward_q_trunk(z_t, a0)))
        def _j_sa(ac: torch.Tensor) -> torch.Tensor:
            hq = wt.forward_q_trunk(z_t, ac)
            qm = self.qv_dist.decode(wt.q_head(hq)) + w_nyq * self.s_a_ema * (self.adv_dist.decode(wt.adv_head(hq)) - adv_ref)
            mu_q = _twin_order_q(qm)
            return mu_q + torch.clamp(self.epistemic_valence(mu_q, self.alive_ema.expand_as(mu_q)), max=0.0) * qm.std(dim=0, unbiased=False)
        with torch.enable_grad():
            a_in = a0.detach().requires_grad_(True); j0 = _j_sa(a_in); g = torch.autograd.grad(j0.sum(), a_in, create_graph=False)[0]
        with torch.no_grad():
            step = self.cfg.polish_lr * g / (torch.sqrt(g.pow(2).mean(dim=-1, keepdim=True) + 1e-12) + 0.20 * s_eff + 1e-5)
            a_prop = torch.clamp(torch.clamp(a0 + step, a0 - self.cfg.polish_rho, a0 + self.cfg.polish_rho), -1.0, 1.0)
            return torch.where((_j_sa(a_prop) >= (j0.detach() + 0.005 * self.s_a_ema)).unsqueeze(-1), a_prop, a0)

    def _run_packed_eval(self, pack: torch.Tensor) -> torch.Tensor:
        d_o, d_a = self.obs_dim, self.act_dim
        return self.runtime_select_action(self.encode_tokens(self.build_tokens(pack[:, :, :d_o], pack[:, :, d_o : 2 * d_o], pack[:, :, 2 * d_o : 2 * d_o + d_a], pack[:, :, -2:-1], pack[:, :, -1]), use_ema=True))

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        o, d_o, d_a = np.asarray(obs, dtype=np.float32), self.obs_dim, self.act_dim
        if self._eval_step == 0:
            self._raw_pack_np.fill(0.0); self._raw_pack_np[0, :, :d_o], self._raw_pack_np[0, :, d_o : 2 * d_o] = o[None, :], o[None, :]
        else:
            prev_o = self._raw_pack_np[0, -1, :d_o].copy(); self._raw_pack_np[0, :-1] = self._raw_pack_np[0, 1:]
            self._raw_pack_np[0, -1, :d_o], self._raw_pack_np[0, -1, d_o : 2 * d_o] = o, prev_o
            self._raw_pack_np[0, -1, 2 * d_o : 2 * d_o + d_a], self._raw_pack_np[0, -1, -2], self._raw_pack_np[0, -1, -1] = self._last_eval_act, math.log1p(float(self._eval_step) * 0.02), 1.0
        dev = self.obs_mean.device
        if dev.type == "cuda" and self.cfg.use_cuda_graph:
            if self._eval_graph is None or self._eval_in_gpu is None or self._eval_in_gpu.device != dev:
                self._eval_in_gpu = torch.from_numpy(self._raw_pack_np).to(dev); self._eval_out_gpu = self._run_packed_eval(self._eval_in_gpu)
                s = torch.cuda.Stream(device=dev); s.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(s): self._eval_out_gpu = self._run_packed_eval(self._eval_in_gpu)
                torch.cuda.current_stream(dev).wait_stream(s); self._eval_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._eval_graph): self._eval_out_gpu = self._run_packed_eval(self._eval_in_gpu)
            self._eval_in_gpu.copy_(torch.from_numpy(self._raw_pack_np)); self._eval_graph.replay()
            act = np.clip(self._eval_out_gpu[0].cpu().numpy().astype(np.float32), -1.0, 1.0)  # type: ignore[index]
        else:
            act = np.clip(self._run_packed_eval(torch.as_tensor(self._raw_pack_np, dtype=torch.float32, device=dev))[0].cpu().numpy().astype(np.float32), -1.0, 1.0)
        self._last_eval_act, self._eval_step = act, self._eval_step + 1
        return act

    def save_checkpoint(self, path: Path, task_id: str, seed: int) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True); torch.save({"task_id": task_id, "seed": int(seed), "obs_dim": self.obs_dim, "act_dim": self.act_dim, "config": asdict(self.cfg), "agent_state_dict": self.state_dict()}, path); return path

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str = "cpu") -> "UnifyMindAgent":
        ckpt = torch.load(Path(path), map_location=device, weights_only=False)
        agent = cls(int(ckpt["obs_dim"]), int(ckpt["act_dim"]), UnifyMindConfig(**{k: v for k, v in ckpt["config"].items() if k in UnifyMindConfig.__dataclass_fields__})).to(device)
        agent.load_state_dict(ckpt["agent_state_dict"], strict=True); return agent.eval()


class SequenceReplayBuffer:
    """On-GPU Trajectory Store supporting L=16 token windows, {1,2,3,5,25}-step outcomes & terminal deconvolution."""
    def __init__(self, num_envs: int, cap_per_env: int, obs_dim: int, act_dim: int, cfg: UnifyMindConfig, device: torch.device):
        self.num_envs, self.cap, self.obs_dim, self.act_dim, self.cfg, self.L, self.device = int(num_envs), int(cap_per_env), int(obs_dim), int(act_dim), cfg, int(cfg.seq_len), device
        self.obs, self.next_obs = torch.zeros((self.num_envs, self.cap, obs_dim), device=device), torch.zeros((self.num_envs, self.cap, obs_dim), device=device)
        self.act = torch.zeros((self.num_envs, self.cap, act_dim), device=device)
        self.raw_rew, self.rew, self.term = [torch.zeros((self.num_envs, self.cap), device=device) for _ in range(3)]
        self.ep_start, self.ep_end = torch.zeros((self.num_envs, self.cap), dtype=torch.long, device=device), torch.full((self.num_envs, self.cap), 999_999_999, dtype=torch.long, device=device)
        self.ptr, self.cur_ep_start = 0, np.zeros((self.num_envs,), dtype=np.int64)
        self.ptr_f64, self.ptr_f32, self.max_ptr = torch.ones((), dtype=torch.float64, device=device), torch.ones((), device=device), torch.zeros((), dtype=torch.long, device=device)
        self.rec_lo_f64, self.rec_span_f64 = torch.zeros((), dtype=torch.float64, device=device), torch.ones((), dtype=torch.float64, device=device)
        self.gamma_pows = cfg.gamma ** torch.arange(max(cfg.h_long, 25) + 1, dtype=torch.float32, device=device)
        self.win_offs = torch.arange(-(self.L - 1), 1, dtype=torch.long, device=device)

    @torch.no_grad()
    def add_step_batch(self, obs: np.ndarray, act: np.ndarray, rew: np.ndarray, next_obs: np.ndarray, term: np.ndarray, done: np.ndarray) -> None:
        p, rew_t = self.ptr, torch.as_tensor(rew, dtype=torch.float32, device=self.device)
        self.obs[:, p].copy_(torch.as_tensor(obs, dtype=torch.float32, device=self.device)); self.act[:, p].copy_(torch.as_tensor(act, dtype=torch.float32, device=self.device))
        self.raw_rew[:, p].copy_(rew_t); self.rew[:, p].copy_(rew_t)
        self.next_obs[:, p].copy_(torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)); self.term[:, p].copy_(torch.as_tensor(term, dtype=torch.float32, device=self.device))
        self.ep_start[:, p].copy_(torch.as_tensor(self.cur_ep_start, dtype=torch.long, device=self.device))
        for i in range(self.num_envs):
            if done[i]:
                s_i = int(self.cur_ep_start[i]); self.ep_end[i, s_i : p + 1] = p
                if bool(term[i] > 0.5) and (p - s_i + 1) >= 2 and float(rew[i]) > 0.0 and float(self.raw_rew[i, p - 1].item()) == 0.0:
                    nz = torch.nonzero(self.raw_rew[i, s_i:p].abs() > 1e-8, as_tuple=False)
                    first_z = int(s_i + int(nz[-1].item()) + 1) if nz.numel() > 0 else s_i
                    if p > first_z: self.rew[i, first_z:p], self.rew[i, p] = float(rew[i]) / float(p - first_z), 0.0
                self.cur_ep_start[i] = p + 1
        self.ptr, rec_lo = p + 1, max(0, p + 1 - self.cfg.recent_window_per_env)
        self.ptr_f64.fill_(float(self.ptr)); self.ptr_f32.fill_(float(self.ptr)); self.max_ptr.fill_(max(self.ptr - 1, 0))
        self.rec_lo_f64.fill_(float(rec_lo)); self.rec_span_f64.fill_(float(max(1, self.ptr - rec_lo)))

    def gather_tokens_at(self, agent: UnifyMindAgent, env_idx: torch.Tensor, step_idx: torch.Tensor, s_ep: torch.Tensor, after_step: bool = False) -> torch.Tensor:
        if not after_step:
            raw_s = step_idx[:, None] + self.win_offs[None, :]
            obs_w, pcl = self.obs[env_idx[:, None], torch.maximum(raw_s, s_ep[:, None])], torch.maximum(raw_s - 1, s_ep[:, None])
        else:
            raw_s = step_idx[:, None] + (self.win_offs + 1)[None, :]
            pcl, cpre = torch.clamp(raw_s - 1, min=s_ep[:, None]), torch.clamp(raw_s[:, :-1], min=s_ep[:, None])
            obs_w = torch.cat([self.obs[env_idx[:, None], cpre], self.next_obs[env_idx, step_idx].unsqueeze(1)], dim=1)
        return agent.build_tokens(obs_w, self.obs[env_idx[:, None], pcl], self.act[env_idx[:, None], pcl], symlog(torch.clamp((raw_s - s_ep[:, None]).float(), min=0.0).unsqueeze(-1) * 0.02), (raw_s > s_ep[:, None]).float())

    def _horizon_return(self, env_idx: torch.Tensor, t_idx: torch.Tensor, e_ep: torch.Tensor, horizon_n: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q_raw = t_idx[:, None] + torch.arange(horizon_n, dtype=torch.long, device=self.device)[None, :]
        rews = torch.where(q_raw <= e_ep[:, None], self.rew[env_idx[:, None], torch.minimum(q_raw, e_ep[:, None])], 0.0)
        last_q = torch.minimum(t_idx + (horizon_n - 1), e_ep)
        steps_n, alive = last_q - t_idx + 1, 1.0 - self.term[env_idx, last_q]
        return torch.matmul(rews, self.gamma_pows[:horizon_n]), self.gamma_pows[steps_n] * alive, alive, last_q

    def sample(self, agent: UnifyMindAgent, batch_size: int, num_slices: int, include_3step: bool) -> Dict[str, torch.Tensor]:
        K, B_sl = int(num_slices), int(batch_size) // int(num_slices)
        B_rec = int(round(B_sl * self.cfg.recent_batch_frac))
        env_idx = torch.clamp((torch.rand((K * B_sl,), dtype=torch.float64, device=self.device) * float(self.num_envs)).long(), 0, self.num_envs - 1)
        t_uni = torch.minimum((torch.rand((K, B_sl - B_rec), dtype=torch.float64, device=self.device) * self.ptr_f64).long(), self.max_ptr)
        t_rec = torch.minimum((self.rec_lo_f64 + torch.rand((K, B_rec), dtype=torch.float64, device=self.device) * self.rec_span_f64).long(), self.max_ptr)
        t_idx = torch.cat([t_uni, t_rec], dim=1).reshape(-1)
        s_ep, e_ep = self.ep_start[env_idx, t_idx], torch.minimum(self.ep_end[env_idx, t_idx], self.max_ptr)
        r_1, alive_1 = self.rew[env_idx, t_idx], 1.0 - self.term[env_idx, t_idx]
        r_5, disc_5, alive_5, last_5 = self._horizon_return(env_idx, t_idx, e_ep, self.cfg.h_short)
        r_20, disc_20, alive_20, last_20 = self._horizon_return(env_idx, t_idx, e_ep, self.cfg.h_long)
        out: Dict[str, torch.Tensor] = {
            "tok_0": self.gather_tokens_at(agent, env_idx, t_idx, s_ep, False), "tok_1": self.gather_tokens_at(agent, env_idx, t_idx, s_ep, True),
            "tok_5": self.gather_tokens_at(agent, env_idx, last_5, s_ep, True), "tok_20": self.gather_tokens_at(agent, env_idx, last_20, s_ep, True),
            "act_0": self.act[env_idx, t_idx], "age_steps": (self.ptr_f32 - t_idx.float()) * float(self.num_envs),
            "r_1": r_1, "alive_1": alive_1, "r_5": r_5, "disc_5": disc_5, "alive_5": alive_5, "r_20": r_20, "disc_20": disc_20, "alive_20": alive_20,
        }
        if include_3step:
            q1, q2 = torch.minimum(t_idx + 1, e_ep), torch.minimum(t_idx + 2, e_ep)
            out["valid_k2"], out["valid_k3"] = ((t_idx + 1 <= e_ep).float()) * alive_1, ((t_idx + 2 <= e_ep).float()) * alive_1 * (1.0 - self.term[env_idx, q1])
            out["tok_k2"], out["tok_k3"] = self.gather_tokens_at(agent, env_idx, q1, s_ep, True), self.gather_tokens_at(agent, env_idx, q2, s_ep, True)
            out["act_seq3"], out["rew_seq3"] = torch.stack([self.act[env_idx, t_idx], self.act[env_idx, q1], self.act[env_idx, q2]], dim=1), torch.stack([r_1, self.rew[env_idx, q1], self.rew[env_idx, q2]], dim=1)
            out["symlog_delta3"] = symlog(torch.clamp(torch.stack([self.next_obs[env_idx, q] - self.obs[env_idx, q] for q in (t_idx, q1, q2)], dim=1) * agent.delta_inv_rms, -self.cfg.obs_clip, self.cfg.obs_clip))
        return out


def train_unify_mind(
    task_id: str, seed: int = 0, cfg: UnifyMindConfig = UnifyMindConfig(), budget_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None, save_results: bool = True, results_root: Path = RESULTS_ROOT,
    ckpt_root: Path = CKPT_ROOT, verbose: bool = True,
) -> Dict[str, Any]:
    if task_id not in TASK_SPECS: raise ValueError(f"Unknown task_id={task_id}. Valid: {ALL_TASKS}")
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high"); set_global_seed(seed)
    spec = TASK_SPECS[task_id]
    budget_steps = int(budget_override) if budget_override is not None else int(spec.budget_steps)
    eval_interval = int(eval_interval_override) if eval_interval_override is not None else int(spec.eval_interval)
    N_envs, L, B, M = int(cfg.num_envs), int(cfg.seq_len), int(cfg.batch_size), int(cfg.ensemble_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph, use_foreach = bool(cfg.use_cuda_graph and device.type == "cuda"), device.type == "cuda"
    envs = [make_env(task_id, seed=seed * 10_000 + 1 + i * 997) for i in range(N_envs)]
    obs_dim, act_dim = int(envs[0].observation_space.shape[0]), int(envs[0].action_space.shape[0])
    target_ent = float(max(-0.45 - 0.10 * math.log(float(max(act_dim, 1))), -0.70))
    obs_rms, delta_sq_mean, delta_count = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip), np.ones((obs_dim,), dtype=np.float64), 1e-4
    agent, log_alpha = UnifyMindAgent(obs_dim, act_dim, cfg).to(device), nn.Parameter(torch.tensor([math.log(cfg.init_alpha)], dtype=torch.float32, device=device))

    def sync_normalizers() -> None:
        o_var, d_sq = torch.as_tensor(obs_rms.var, dtype=torch.float32, device=device), torch.as_tensor(delta_sq_mean, dtype=torch.float32, device=device)
        agent.obs_mean.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=device)); agent.obs_inv_std.copy_(torch.rsqrt(o_var + 1e-6))
        agent.delta_inv_rms.copy_(torch.rsqrt(d_sq + 1e-6)); agent.static_gate.copy_(torch.exp(-100.0 * d_sq / (o_var + 1e-5)))

    bb_params, dyn_params, q_params, pi_params = list(agent.backbone.parameters()), agent.world.dyn_parameters(), agent.world.critic_parameters(), list(agent.pi_net.parameters())
    total_params = int(sum(p.numel() for p in bb_params + dyn_params + q_params + pi_params + [log_alpha]))
    bb_row, bb_col = collect_projected_weights(agent.backbone); bbe_row, bbe_col = collect_projected_weights(agent.backbone_ema)
    dy_row, dy_col = collect_projected_weights(agent.world.dyn_modules()); dyt_row, dyt_col = collect_projected_weights(agent.world_targ.dyn_modules())
    qc_row, qc_col = collect_projected_weights(agent.world.critic_modules()); qct_row, qct_col = collect_projected_weights(agent.world_targ.critic_modules())
    pi_row, pi_col = collect_projected_weights(agent.pi_net); pie_row, pie_col = collect_projected_weights(agent.pi_net_ema)

    lr_gpu = torch.tensor(cfg.lr, dtype=torch.float32, device=device)
    lr_arg: Any = lr_gpu if use_graph else cfg.lr
    wd_p, sph_p = [p for p in bb_params if getattr(p, "_use_input_wd", False)], [p for p in bb_params if not getattr(p, "_use_input_wd", False)]
    bb_opt = torch.optim.AdamW([{"params": wd_p, "lr": lr_arg, "weight_decay": cfg.input_wd}, {"params": sph_p, "lr": lr_arg, "weight_decay": 0.0}], capturable=use_graph, foreach=use_foreach)
    dyn_opt = torch.optim.AdamW(dyn_params, lr=lr_arg, weight_decay=0.0, capturable=use_graph, foreach=use_foreach)
    q_opt = torch.optim.AdamW(q_params, lr=lr_arg, weight_decay=0.0, capturable=use_graph, foreach=use_foreach)
    pi_opt = torch.optim.AdamW(pi_params, lr=lr_arg, weight_decay=0.0, capturable=use_graph, foreach=use_foreach)
    alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.alpha_lr, capturable=use_graph, foreach=use_foreach)

    bb_p, bb_ep = tuple(bb_params), tuple(agent.backbone_ema.parameters())
    dy_p, dy_tp = tuple(dyn_params), tuple(agent.world_targ.dyn_parameters())
    qc_p, qc_tp = tuple(q_params), tuple(agent.world_targ.critic_parameters())
    pi_p, pi_ep = tuple(pi_params), tuple(agent.pi_net_ema.parameters())
    tau_bb_step = 1.0 - ((1.0 - cfg.tau_targ) ** (float(cfg.coupled_iters + cfg.fast_iters) / float(max(cfg.coupled_iters + (1 if cfg.fast_iters > 0 else 0), 1))))
    tau_dy_step = 1.0 - ((1.0 - cfg.tau_targ) ** (float(cfg.coupled_iters + cfg.fast_iters) / float(max(cfg.coupled_iters, 1))))

    buf = SequenceReplayBuffer(N_envs, (budget_steps // N_envs) + 128, obs_dim, act_dim, cfg, device)
    idx05, idx70, idx95 = max(0, int(0.05 * (B - 1))), int(0.70 * (B - 1)), min(B - 1, int(0.95 * (B - 1)))
    ema_ready, diag_buf = torch.tensor(0.0, dtype=torch.float32, device=device), torch.zeros((12,), dtype=torch.float32, device=device)

    def _bellman_targets(zt1: torch.Tensor, zt5: torch.Tensor, zt20: torch.Tensor, dat: Dict[str, torch.Tensor], sl: Optional[slice] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = lambda k: dat[k] if sl is None else dat[k][sl]
        z_cat = torch.cat([zt1, zt5, zt20], dim=0)
        a_cat, _, lp_cat, _ = agent.policy_sample(z_cat, use_ema=False)
        q1, q5, q20 = torch.chunk(agent.target_q(z_cat, a_cat) - log_alpha.exp() * lp_cat, 3, dim=0)
        return g("r_1") + cfg.gamma * g("alive_1") * q1, g("r_5") + g("disc_5") * q5, g("r_20") + g("disc_20") * q20

    def _critic_loss(st: Dict[str, torch.Tensor], y1: torch.Tensor, y5: torch.Tensor, y20: torch.Tensor, dat: Dict[str, torch.Tensor], z_v: torch.Tensor, sl: Optional[slice] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        g = lambda k: dat[k] if sl is None else dat[k][sl]
        age, al1 = g("age_steps"), g("alive_1")
        with torch.no_grad():
            v_m, q_m = agent.qv_dist.decode(st["v_logits"]).mean(dim=0), agent.qv_dist.decode(st["q_logits"]).mean(dim=0)
            rec5, rec20, w1 = torch.exp(-age / 25_000.0), torch.exp(-age / 30_000.0), torch.full_like(y1, 0.30)
            w5 = 0.40 * torch.where(y5 >= y1, torch.clamp(rec5, min=0.40), torch.maximum(rec5, 0.25 * g("alive_5")))
            w20 = 0.30 * torch.where(y20 > (y1 + 0.35 * agent.s_a_ema), torch.clamp(rec20, min=0.55), torch.maximum(rec20, 0.20 * g("alive_20")))
            w_sum = w1 + w5 + w20
            nw1, nw5, nw20 = (w1 / w_sum).unsqueeze(-1), (w5 / w_sum).unsqueeze(-1), (w20 / w_sum).unsqueeze(-1)
            adv_raw = (w1 * y1 + w5 * y5 + w20 * y20) / w_sum - v_m
            agent.s_a_ema.mul_(ema_ready).add_((1.0 - ema_ready) * torch.clamp(torch.sqrt(adv_raw.pow(2).mean() + 1e-8), min=1e-2))
            agent.q_abs_ema.mul_(ema_ready).add_((1.0 - ema_ready) * q_m.abs().mean())
            agent.alive_ema.mul_(ema_ready).add_((1.0 - ema_ready) * al1.mean())
            ema_ready.fill_(0.985)
            p_q = nw1 * agent.qv_dist.encode(y1) + nw5 * agent.qv_dist.encode(y5) + nw20 * agent.qv_dist.encode(y20)
            a_pi, _, lp_pi, _ = agent.policy_sample(z_v.detach(), use_ema=False)
            p_v = agent.qv_dist.encode(_twin_order_q(agent.qv_dist.decode(agent.world.q_head(agent.world.forward_q_trunk(z_v.detach(), a_pi)))) - log_alpha.exp() * lp_pi)
            sa_c = torch.clamp(agent.s_a_ema, min=1e-2)
            p_a = nw1 * agent.adv_dist.encode((y1 - v_m) / sa_c) + nw5 * agent.adv_dist.encode((y5 - v_m) / sa_c) + nw20 * agent.adv_dist.encode((y20 - v_m) / sa_c)
        ce_q = -torch.sum(p_q.unsqueeze(0) * F.log_softmax(st["q_logits"], dim=-1), dim=-1).mean(dim=-1).sum()
        ce_v = -torch.sum(p_v.unsqueeze(0) * F.log_softmax(st["v_logits"], dim=-1), dim=-1).mean(dim=-1).sum()
        ce_a = -torch.sum(p_a.unsqueeze(0) * F.log_softmax(st["adv_logits"], dim=-1), dim=-1).mean(dim=-1).sum()
        return ce_q + 0.5 * ce_v + 0.5 * ce_a, q_m

    def _actor_step(z_det: torch.Tensor, use_rollout: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        agent.backbone.requires_grad_(False); agent.world.requires_grad_(False)
        alpha_det = log_alpha.exp().detach()
        if use_rollout: j_ep, lp0, lstd0, a0_det, slew = agent.evaluate_counterfactual_rollout(z_det, horizon=cfg.plan_horizon)
        else:
            j_ep, lp0, lstd0, a0_det = agent.evaluate_fast_objective(z_det)
            slew = torch.zeros_like(lp0)
        with torch.no_grad():
            sq, _ = torch.sort(j_ep.detach())
            agent.s_ret_ema.mul_(ema_ready).add_((1.0 - ema_ready) * torch.clamp(torch.maximum(sq[idx95] - sq[idx05], 2.0 * j_ep.detach().std()), min=0.25))
            agent.q_hi_ema.mul_(ema_ready).add_((1.0 - ema_ready) * sq[idx70])
            s_norm, a_ema_ref = torch.clamp(agent.s_ret_ema, min=0.25), torch.tanh(agent.policy_forward(z_det, use_ema=True)[0])
        diff_tr = a0_det - a_ema_ref
        tr_pen = cfg.tr_ema_weight * diff_tr.pow(2).mean(dim=-1) + cfg.tr_deadzone_weight * F.relu(diff_tr.abs() - cfg.tr_deadzone).pow(2).mean(dim=-1)
        pi_opt.zero_grad(set_to_none=False)
        (alpha_det * lp0 - (j_ep / s_norm) + tr_pen + cfg.slew_weight * slew + 1e-3 * F.relu(-3.5 - lstd0).pow(2).mean(dim=-1)).mean().backward()
        with torch.no_grad(): pi_gn = _grad_norm(pi_params)
        nn.utils.clip_grad_norm_(pi_params, cfg.max_grad_norm, foreach=use_foreach); pi_opt.step()
        alpha_opt.zero_grad(set_to_none=False); (-(log_alpha * (lp0.detach().mean() + target_ent))).backward(); alpha_opt.step()
        with torch.no_grad():
            log_alpha.clamp_(math.log(cfg.min_alpha), math.log(cfg.max_alpha))
            project_simbav2_weights(pi_row, pi_col); torch._foreach_lerp_(pi_ep, pi_p, cfg.tau_ema); project_simbav2_weights(pie_row, pie_col)
        agent.backbone.requires_grad_(True); agent.world.requires_grad_(True)
        return lstd0.detach().mean(), pi_gn

    def run_learner_cycle() -> None:
        for _ in range(cfg.coupled_iters):
            b = buf.sample(agent, B, num_slices=1, include_3step=True)
            z_0, z_1, z_2, z_3 = torch.chunk(agent.encode_tokens(torch.cat([b["tok_0"], b["tok_1"], b["tok_k2"], b["tok_k3"]], dim=0), False), 4, dim=0)
            with torch.no_grad():
                zt_1, zt_5, zt_20 = torch.chunk(agent.encode_tokens(torch.cat([b["tok_1"], b["tok_5"], b["tok_20"]], dim=0), True), 3, dim=0)
                y1, y5, y20 = _bellman_targets(zt_1, zt_5, zt_20, b)
                a_bar_0 = torch.tanh(agent.policy_forward(z_0.detach(), use_ema=True)[0])
            inv1 = _action_ce(agent.world.predict_inverse_action(z_0, z_1, 1), b["act_0"], cfg.act_bins)
            inv2 = _action_ce(agent.world.predict_inverse_action(z_0, z_2, 2), b["act_0"], cfg.act_bins)
            inv3 = _action_ce(agent.world.predict_inverse_action(z_0, z_3, 3), b["act_0"], cfg.act_bins)
            inv_real = (inv1 + 0.7 * b["valid_k2"].mean() * inv2 + 0.5 * b["valid_k3"].mean() * inv3) / 2.2
            a_cf = torch.clamp(b["act_0"] + torch.empty_like(b["act_0"]).uniform_(-0.60, 0.60), -1.0, 1.0)
            st_cf = agent.world.forward_dynamics(z_0.detach(), a_cf, a_bar_0, compute_spectra=False)
            agent.world.set_inv_grad(False)
            inv_cf = _action_ce(agent.world.predict_inverse_action(z_0.detach().repeat(M, 1), st_cf["z_next"].reshape(M * B, cfg.d_model), 1), a_cf.repeat(M, 1), cfg.act_bins)
            agent.world.set_inv_grad(True)

            z_ac = scale_grad(z_0, cfg.ac_grad_scale)
            val_loss, q_pred_m = _critic_loss(agent.world.forward_critic(z_ac, b["act_0"]), y1, y5, y20, b, z_ac)
            st0_dyn = agent.world.forward_dynamics(z_0, b["act_0"], a_bar_0, compute_spectra=True)
            p_rmh = torch.stack([agent.rew_dist.encode(b["r_1"]), agent.rew_dist.encode(b["r_5"] / 4.0), agent.rew_dist.encode(b["r_20"] / 15.0)], dim=1).unsqueeze(0)
            spec_r = -torch.sum(p_rmh * F.log_softmax(st0_dyn["rmh_logits"], dim=-1), dim=-1).mean()
            spec_c = F.binary_cross_entropy_with_logits(st0_dyn["cmh_logits"], torch.stack([b["alive_1"], b["alive_5"], b["alive_20"]], dim=-1).unsqueeze(0).expand(M, -1, -1))
            innov_loss = F.smooth_l1_loss(st0_dyn["pred_delta_o"], b["symlog_delta3"][:, 0].unsqueeze(0).expand(M, -1, -1), beta=0.5)
            z_roll, unroll_r = st0_dyn["z_next"], torch.zeros((), dtype=torch.float32, device=device)
            for h_i, mk in ((1, b["valid_k2"]), (2, b["valid_k3"])):
                with torch.no_grad(): ab_h = torch.tanh(agent.policy_forward(z_roll.detach(), use_ema=True)[0])
                sth = agent.world.forward_dynamics(z_roll, b["act_seq3"][:, h_i], ab_h, compute_spectra=True)
                ed = F.smooth_l1_loss(sth["pred_delta_o"], b["symlog_delta3"][:, h_i].unsqueeze(0).expand(M, -1, -1), reduction="none", beta=0.5).mean(dim=-1)
                innov_loss = innov_loss + (0.75 ** h_i) * (ed * mk.unsqueeze(0)).sum() / (M * mk.sum() + 1e-6)
                ce_rh = -torch.sum(agent.rew_dist.encode(b["rew_seq3"][:, h_i]).unsqueeze(0) * F.log_softmax(sth["rmh_logits"][:, :, 0, :], dim=-1), dim=-1)
                unroll_r, z_roll = unroll_r + (0.75 ** h_i) * (ce_rh * mk.unsqueeze(0)).sum() / (M * mk.sum() + 1e-6), sth["z_next"]

            with torch.no_grad():
                pv1_tgt = F.softmax(agent.world_targ.v_head(agent.world_targ.vs_block(hypersphere_norm(agent.world_targ.vs_proj(zt_1.unsqueeze(0).expand(M, -1, -1)) * (agent.world_targ.vs_sc * agent.world_targ.p_scale)))), dim=-1)
            v1_pred = agent.world_targ.v_head(agent.world_targ.vs_block(hypersphere_norm(agent.world_targ.vs_proj(st0_dyn["z_next"]) * (agent.world_targ.vs_sc * agent.world_targ.p_scale))))
            veq_loss = -torch.sum(pv1_tgt * F.log_softmax(v1_pred, dim=-1), dim=-1).mean()
            bb_opt.zero_grad(set_to_none=False); dyn_opt.zero_grad(set_to_none=False); q_opt.zero_grad(set_to_none=False)
            (val_loss + innov_loss + 0.35 * (inv_real + inv_cf) + 0.35 * (spec_r + unroll_r + veq_loss) + 0.25 * spec_c).backward()
            with torch.no_grad(): rw_gn = _grad_norm(bb_params + dyn_params + q_params)
            nn.utils.clip_grad_norm_(bb_params, cfg.max_grad_norm, foreach=use_foreach); nn.utils.clip_grad_norm_(dyn_params, cfg.max_grad_norm, foreach=use_foreach); nn.utils.clip_grad_norm_(q_params, cfg.max_grad_norm, foreach=use_foreach)
            bb_opt.step(); dyn_opt.step(); q_opt.step()
            with torch.no_grad():
                project_simbav2_weights(bb_row, bb_col); project_simbav2_weights(dy_row, dy_col); project_simbav2_weights(qc_row, qc_col)
                torch._foreach_lerp_(bb_ep, bb_p, tau_bb_step); torch._foreach_lerp_(dy_tp, dy_p, tau_dy_step); torch._foreach_lerp_(qc_tp, qc_p, cfg.tau_targ)
                project_simbav2_weights(bbe_row, bbe_col); project_simbav2_weights(dyt_row, dyt_col); project_simbav2_weights(qct_row, qct_col)
            lstd_m, pi_gn = _actor_step(z_0.detach(), use_rollout=True)

        if cfg.fast_iters > 0:
            Kf = int(cfg.fast_iters)
            fb = buf.sample(agent, Kf * B, num_slices=Kf, include_3step=False)
            zf0_grad = agent.encode_tokens(fb["tok_0"][:B], False)
            with torch.no_grad():
                zf_rest = agent.encode_tokens(fb["tok_0"][B:], False) if Kf > 1 else zf0_grad[:0]
                zft_1, zft_5, zft_20 = torch.chunk(agent.encode_tokens(torch.cat([fb["tok_1"], fb["tok_5"], fb["tok_20"]], dim=0), True), 3, dim=0)
            for si in range(Kf):
                sl = slice(si * B, (si + 1) * B)
                zf_0 = zf0_grad if si == 0 else zf_rest[(si - 1) * B : si * B]
                with torch.no_grad(): yf1, yf5, yf20 = _bellman_targets(zft_1[sl], zft_5[sl], zft_20[sl], fb, sl=sl)
                vf_loss, q_pred_m = _critic_loss(agent.world.forward_critic(zf_0, fb["act_0"][sl]), yf1, yf5, yf20, fb, zf_0, sl=sl)
                if si == 0: bb_opt.zero_grad(set_to_none=False)
                q_opt.zero_grad(set_to_none=False); vf_loss.backward(); nn.utils.clip_grad_norm_(q_params, cfg.max_grad_norm, foreach=use_foreach); q_opt.step()
                if si == 0:
                    nn.utils.clip_grad_norm_(bb_params, cfg.max_grad_norm, foreach=use_foreach); bb_opt.step()
                    with torch.no_grad(): project_simbav2_weights(bb_row, bb_col); torch._foreach_lerp_(bb_ep, bb_p, tau_bb_step); project_simbav2_weights(bbe_row, bbe_col)
                with torch.no_grad():
                    project_simbav2_weights(qc_row, qc_col); torch._foreach_lerp_(qc_tp, qc_p, cfg.tau_targ); project_simbav2_weights(qct_row, qct_col)
                lstd_m, pi_gn = _actor_step(zf_0.detach(), use_rollout=False)

        with torch.no_grad():
            diag_buf.copy_(torch.stack([val_loss.detach(), innov_loss.detach(), inv_real.detach(), inv_cf.detach(), q_pred_m.detach().mean(), agent.s_a_ema.detach(), agent.s_ret_ema.detach(), log_alpha.exp().detach().squeeze(0), lstd_m, rw_gn, pi_gn, agent.alive_ema.detach()]))

    learner_graph: Optional[torch.cuda.CUDAGraph] = None
    def capture_graph() -> torch.cuda.CUDAGraph:
        for p in bb_params + dyn_params + q_params + pi_params + [log_alpha]:
            if p.grad is None: p.grad = torch.zeros_like(p)
        run_learner_cycle(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s): run_learner_cycle()
        torch.cuda.current_stream().wait_stream(s); g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): run_learner_cycle()
        return g

    obs = np.stack([e.reset(seed=seed * 10_000 + 1 + i * 997)[0] for i, e in enumerate(envs)], axis=0)
    obs_rms.update(obs); sync_normalizers()
    obs_win = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(1).repeat(1, L, 1)
    act_win, clk_win, val_win = torch.zeros((N_envs, L, act_dim), device=device), torch.zeros((N_envs, L, 1), device=device), torch.zeros((N_envs, L), device=device)
    ep_steps_env, rng = np.zeros((N_envs,), dtype=np.int64), np.random.default_rng(seed * 7919 + 31)
    ar_rho = np.linspace(cfg.ar1_rho_min, cfg.ar1_rho_max, N_envs, dtype=np.float32)[:, None]
    ar_noise, ar_innov = rng.standard_normal((N_envs, act_dim)).astype(np.float32), np.sqrt(np.maximum(1.0 - ar_rho ** 2, 0.0)).astype(np.float32)

    t_start = time.perf_counter()
    ev0 = evaluate_policy(task_id, agent, num_episodes=cfg.eval_episodes)
    checkpoints: List[Dict[str, Any]] = [{"step": 0, "wall_time_sec": round(float(time.perf_counter() - t_start), 3), **ev0}]
    if verbose: print(f"[{cfg.algo_name} | {task_id} | seed={seed} | {total_params/1e6:.2f}M] step=0 IQM={ev0['iqm_return']:.2f}", flush=True)

    env_steps, grad_steps, next_eval, updates_per_cycle, out_path = 0, 0, eval_interval, cfg.coupled_iters + cfg.fast_iters, None
    next_obs_b, rew_b, term_b, done_b = np.empty_like(obs), np.empty((N_envs,), np.float32), np.empty((N_envs,), np.float32), np.empty((N_envs,), bool)

    while env_steps < budget_steps:
        n_collect = min(cfg.collect_steps_per_env, max(1, (budget_steps - env_steps) // N_envs))
        obs_rms_batch, del_rms_batch = [], []
        for _ in range(n_collect):
            ar_noise = ar_rho * ar_noise + ar_innov * rng.standard_normal((N_envs, act_dim)).astype(np.float32)
            if env_steps < cfg.warmup_steps:
                actions = np.tanh(1.15 * ar_noise).astype(np.float32)
            else:
                with torch.no_grad():
                    tok_t = agent.build_tokens(obs_win, torch.cat([obs_win[:, :1, :], obs_win[:, :-1, :]], dim=1), act_win, clk_win, val_win)
                    actions = agent.policy_sample(agent.encode_tokens(tok_t, False), torch.as_tensor(ar_noise, device=device), False)[0].cpu().numpy().astype(np.float32)
            next_loop_obs = obs.copy()
            for i, env in enumerate(envs):
                no, r, term, trunc, _ = env.step(actions[i])
                next_obs_b[i], rew_b[i], term_b[i], done_b[i] = no, float(r), (1.0 if term else 0.0), bool(term or trunc)
                obs_rms_batch.append(no); del_rms_batch.append(no - obs[i])
                if done_b[i]:
                    ro, _ = env.reset()
                    next_loop_obs[i], ep_steps_env[i], ar_noise[i] = ro, 0, rng.standard_normal((act_dim,)).astype(np.float32)
                    obs_rms_batch.append(ro)
                else:
                    next_loop_obs[i], ep_steps_env[i] = no, ep_steps_env[i] + 1
            with torch.no_grad():
                nlo_t, act_t = torch.as_tensor(next_loop_obs, dtype=torch.float32, device=device), torch.as_tensor(actions, dtype=torch.float32, device=device)
                obs_win, act_win = torch.cat([obs_win[:, 1:, :], nlo_t.unsqueeze(1)], dim=1), torch.cat([act_win[:, 1:, :], act_t.unsqueeze(1)], dim=1)
                clk_win = torch.cat([clk_win[:, 1:, :], torch.as_tensor(np.log1p(ep_steps_env.astype(np.float32) * 0.02), device=device).view(N_envs, 1, 1)], dim=1)
                val_win = torch.cat([val_win[:, 1:], torch.ones((N_envs, 1), device=device)], dim=1)
                for i in range(N_envs):
                    if done_b[i]: obs_win[i], act_win[i], clk_win[i], val_win[i] = nlo_t[i].unsqueeze(0), 0.0, 0.0, 0.0
            buf.add_step_batch(obs, actions, rew_b, next_obs_b, term_b, done_b)
            obs, env_steps = next_loop_obs, env_steps + N_envs

        obs_rms.update(np.stack(obs_rms_batch, axis=0))
        d_arr = np.stack(del_rms_batch, axis=0).astype(np.float64)
        tot_dc = delta_count + float(d_arr.shape[0])
        delta_sq_mean, delta_count = np.maximum((delta_sq_mean * delta_count + np.sum(np.square(d_arr), axis=0)) / tot_dc, 1e-6), tot_dc
        sync_normalizers()

        if env_steps >= cfg.warmup_steps and buf.ptr >= L + 4:
            prog = min(1.0, max(0.0, float(env_steps - cfg.warmup_steps) / float(max(budget_steps - cfg.warmup_steps, 1))))
            lr_now = cfg.lr if prog <= 0.5 else (cfg.lr_end + 0.5 * (cfg.lr - cfg.lr_end) * (1.0 + math.cos(math.pi * (prog - 0.5) / 0.5)))
            if use_graph:
                lr_gpu.fill_(lr_now); learner_graph = capture_graph() if learner_graph is None else (learner_graph.replay() or learner_graph)
            else:
                for opt in (bb_opt, dyn_opt, q_opt, pi_opt):
                    for pg in opt.param_groups: pg["lr"] = lr_now
                run_learner_cycle()
            grad_steps += updates_per_cycle

        while next_eval <= budget_steps and env_steps >= next_eval:
            d_cpu = diag_buf.detach().cpu().numpy()
            if grad_steps > 0 and not np.all(np.isfinite(d_cpu)):
                for e in envs: e.close()
                raise FloatingPointError(f"NaN/Inf detected at step={env_steps}: {d_cpu}")
            diag = {k: float(d_cpu[i]) for i, k in enumerate(("val_loss", "innov_loss", "inv_real_loss", "inv_cf_loss", "q_mean", "s_a", "s_ret", "alpha", "log_std", "rw_grad_norm", "pi_grad_norm", "alive_ema"))}
            ev = evaluate_policy(task_id, agent, num_episodes=cfg.eval_episodes)
            elapsed, sps = float(time.perf_counter() - t_start), float(env_steps / max(time.perf_counter() - t_start, 1e-6))
            checkpoints.append({"step": int(next_eval), "wall_time_sec": round(elapsed, 3), "sps": round(sps, 1), "grad_steps": int(grad_steps), **diag, **ev})
            if verbose:
                sr = f" Succ={ev['success_rate']:.0%}" if "success_rate" in ev else ""
                print(f"[{cfg.algo_name} | {task_id} | s={seed}] step={next_eval}/{budget_steps} IQM={ev['iqm_return']:.1f} Mean={ev['mean_return']:.1f}±{ev['std_return']:.1f}{sr} | Q={diag['q_mean']:.1f} SA={diag['s_a']:.3f} inn={diag['innov_loss']:.3f} inv=({diag['inv_real_loss']:.2f},{diag['inv_cf_loss']:.2f}) std={math.exp(diag['log_std']):.2f} gn=({diag['rw_grad_norm']:.2f},{diag['pi_grad_norm']:.2f}) SPS={sps:.0f}", flush=True)
            if save_results and budget_override is None:
                out_path = save_run_result(cfg.algo_name, task_id, seed, checkpoints, {**asdict(cfg), "obs_dim": obs_dim, "act_dim": act_dim, "params": total_params}, extra_metrics={"grad_steps": grad_steps, "sps": round(sps, 1), **diag}, results_root=results_root)
                agent.save_checkpoint(ckpt_root / f"{task_id}_seed{seed}.pt", task_id, seed)
            next_eval += eval_interval
    for e in envs: e.close()
    return {"algo": cfg.algo_name, "task_id": task_id, "seed": seed, "out_path": str(out_path), "final": checkpoints[-1]}

def main() -> None:
    p = argparse.ArgumentParser(description="UNIFY-MIND Hyperspherical In-Context Predictive Control.")
    p.add_argument("--algo_name", type=str, default="unify_mind"); p.add_argument("--task_id", type=str, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0]); p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--eval_interval", type=int, default=None); p.add_argument("--warmup_steps", type=int, default=4000)
    p.add_argument("--no_cuda_graph", action="store_true"); p.add_argument("--no_save", action="store_true")
    args = p.parse_args()
    cfg = UnifyMindConfig(algo_name=args.algo_name, warmup_steps=args.warmup_steps, use_cuda_graph=not args.no_cuda_graph)
    for tid in (ALL_TASKS if args.task_id == "all" else (CORE_TASKS if args.task_id == "core" else [args.task_id])):
        for s in args.seeds:
            train_unify_mind(tid, int(s), cfg=cfg, budget_override=args.max_steps, eval_interval_override=args.eval_interval, save_results=(not args.no_save) and (args.max_steps is None), verbose=True)

if __name__ == "__main__": main()
