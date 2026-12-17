r"""
Experiment 3 — Frozen-Weight Zero-Gradient In-Context Test-Time Adaptation Proof.

Evaluates trained `pace_pfn` models on `halfcheetah_latentphys` and `walker2d_posonly` with
100% FROZEN neural weights (`requires_grad = False`, bitwise weight checksum verified == 0.0 delta)
across 5 unseen extreme out-of-distribution (OOD) physics shifts (mass, friction, and asymmetric
actuator gain faults strictly outside training bounds).

Protocol per (task, seed, OOD shift):
  1) Wipe test-time Episodic Frontier Memory M_test completely empty (`mem_size == 0`).
  2) Run 20 sequential episodes on held-out seeds comparing:
       (a) `pace_pfn_live_mem`:   Live episodic memory append + 2-hop realized stitching +
                                  in-context OOD drift/tangent correction (`0` gradient steps!),
       (b) `pace_pfn_frozen_mem`: Frozen/disabled memory adaptation (`eta_eval = 0.0`),
       (c) `ppo_gae_frozen`:      Trained & frozen `ppo_gae` baseline (`300k` steps),
       (d) `simba_sac_frozen`:    Trained & frozen `simba_sac` baseline (`300k` steps).
  3) Saves full quantitative per-episode curves & summary metrics to:
       `/data/jiefeng/agent-exploration/rl/results/pace_zero_grad_adaptation.json`
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.baselines.ppo import PPOActorCritic, PPOConfig, build_eval_actor as build_ppo_actor
from src.baselines.simba_sac import SimBaGaussianActor, SimBaSACConfig, SimBaSACEvalActor
from src.common.building_blocks import RunningMeanStd, set_global_seed
from src.envs.suite import TASK_SPECS, make_env, make_vec_env
from src.eval.protocol import RESULTS_ROOT, EvalActor, compute_iqm
from src.paradigms.pace_pfn import (
    AmortizedPriorPolicy,
    CausalSysIDEncoder,
    ControlAffineTangentWorld,
    ControllabilityEncoder,
    PACEConfig,
    PFNSlopeRefiner,
    StratifiedFrontierMemoryStore,
    ZeroCenteredRMS,
    fit_in_context_local_slope,
    fit_in_context_residual_b,
    retrieve_local_memory_pool,
    sphere_project,
)


OOD_PHYSICS_SHIFTS: List[Dict[str, Any]] = [
    {
        "shift_id": "shift1_heavy_ice_alt_gain",
        "description": "Heavy payload (1.70x mass) + ice (0.35x friction) + alternating [0.4, 1.4] joint gains",
        "mass_scale": 1.70,
        "fric_scale": 0.35,
        "gain": [0.40, 1.40, 0.40, 1.40, 0.40, 1.40],
    },
    {
        "shift_id": "shift2_light_sticky_front_fault",
        "description": "Light body (0.45x mass) + sticky floor (2.10x friction) + front/left actuator fault [1.45,1.45,1.3,0.35,0.35,0.4]",
        "mass_scale": 0.45,
        "fric_scale": 2.10,
        "gain": [1.45, 1.45, 1.30, 0.35, 0.35, 0.40],
    },
    {
        "shift_id": "shift3_overload_rear_crippled",
        "description": "Extreme 1.85x mass overload + 0.70x friction + rear/thigh motor damage [0.35,0.40,0.45,1.45,1.45,1.35]",
        "mass_scale": 1.85,
        "fric_scale": 0.70,
        "gain": [0.35, 0.40, 0.45, 1.45, 1.45, 1.35],
    },
    {
        "shift_id": "shift4_black_ice_brownout",
        "description": "1.35x mass + extreme black ice (0.28x friction) + global ~50% power brownout [0.45,0.50,...]",
        "mass_scale": 1.35,
        "fric_scale": 0.28,
        "gain": [0.45, 0.50, 0.45, 0.50, 0.45, 0.50],
    },
    {
        "shift_id": "shift5_heavy_rough_asymmetric",
        "description": "1.65x mass + high-drag 1.85x friction + severe asymmetric actuator gains [1.50,0.35,1.50,0.35,0.40,1.50]",
        "mass_scale": 1.65,
        "fric_scale": 1.85,
        "gain": [1.50, 0.35, 1.50, 0.35, 0.40, 1.50],
    },
]


class ExtremeOODPhysicsWrapper(gym.Wrapper):
    """
    Applies a fixed, deterministic out-of-distribution MuJoCo physics shift (mass, friction,
    and per-joint actuator gain) without modifying `src/envs/suite.py`.
      - On `halfcheetah_latentphys` (`LatentPhysicsDelayWrapper`), preserves the exact 2-step FIFO
        action delay queue while locking `_gain`, `body_mass`, and `geom_friction` to the OOD shift
        (preventing step-500 in-distribution resampling).
      - On `walker2d_posonly` (`PositionOnlyNonMarkovWrapper`), preserves the 8D position-only +
        0.01 sensor noise filter while applying the OOD mass, friction, and actuator gain shift.
    """

    def __init__(self, env: gym.Env, mass_scale: float, fric_scale: float, gain: List[float]):
        super().__init__(env)
        self._mass_scale = float(mass_scale)
        self._fric_scale = float(fric_scale)
        act_dim = int(self.action_space.shape[0])
        assert len(gain) == act_dim, f"Expected gain of len {act_dim}, got {len(gain)}"
        self._ood_gain = np.asarray(gain, dtype=np.float32)

        model = self.unwrapped.model
        if hasattr(self.env, "_base_mass"):
            self._base_mass = self.env._base_mass.copy()
            self._base_friction = self.env._base_friction.copy()
            self._is_latent_delay_wrapper = True
        else:
            self._base_mass = model.body_mass.copy()
            self._base_friction = model.geom_friction.copy()
            self._is_latent_delay_wrapper = False

    def _apply_ood_physics(self) -> None:
        model = self.unwrapped.model
        data = self.unwrapped.data
        qpos_saved = data.qpos.copy()
        qvel_saved = data.qvel.copy()
        model.body_mass[:] = self._base_mass * self._mass_scale
        model.geom_friction[:, 0] = self._base_friction[:, 0] * self._fric_scale
        mujoco.mj_setConst(model, data)
        data.qpos[:] = qpos_saved
        data.qvel[:] = qvel_saved
        mujoco.mj_forward(model, data)
        if self._is_latent_delay_wrapper:
            self.env._gain = self._ood_gain.copy()
            self.env._shift_step = 999_999_999

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._apply_ood_physics()
        return np.asarray(obs, dtype=np.float32), info

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if self._is_latent_delay_wrapper:
            # LatentPhysicsDelayWrapper already multiplies delayed_a by self.env._gain (= self._ood_gain)
            return self.env.step(a)
        effective_a = np.clip(a * self._ood_gain, -1.0, 1.0)
        return self.env.step(effective_a)


def _parameter_checksum(modules: List[nn.Module]) -> float:
    total = 0.0
    for m in modules:
        for p in m.parameters():
            total += float(p.detach().double().abs().sum().item())
    return total


def train_or_load_frozen_ppo(
    task_id: str, seed: int, ckpt_dir: Path, device: torch.device
) -> EvalActor:
    """Train (if not cached) and freeze a canonical 300k-step `ppo_gae` actor."""
    ckpt_path = ckpt_dir / f"ppo_gae_{task_id}_seed{seed}.pt"
    spec = TASK_SPECS[task_id]
    cfg = PPOConfig()
    tmp_env = make_env(task_id, seed=0)
    obs_dim = int(tmp_env.observation_space.shape[0])
    act_dim = int(tmp_env.action_space.shape[0])
    tmp_env.close()

    if not ckpt_path.exists():
        print(f"[Exp3 Baseline] Training frozen reference ppo_gae on {task_id} seed={seed}...", flush=True)
        set_global_seed(seed)
        base_seed = int(seed) * 10_000 + 1
        venv = make_vec_env(task_id, num_envs=cfg.num_envs, base_seed=base_seed, async_envs=False)
        venv.autoreset_mode = gym.vector.AutoresetMode.SAME_STEP

        model = PPOActorCritic(
            in_dim=obs_dim,
            act_dim=act_dim,
            hidden_dims=cfg.hidden_dims,
            log_std_min=cfg.log_std_min,
            log_std_max=cfg.log_std_max,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=cfg.adam_eps)
        obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
        return_rms = RunningMeanStd(shape=(), clip=cfg.rew_clip)
        ret_running = np.zeros(cfg.num_envs, dtype=np.float64)

        obs, _ = venv.reset(seed=[base_seed + i * 997 for i in range(cfg.num_envs)])
        obs = np.asarray(obs, dtype=np.float32)
        obs_rms.update(obs)

        T, N = cfg.rollout_steps, cfg.num_envs
        b_feats = torch.zeros((T, N, obs_dim), dtype=torch.float32, device=device)
        b_u = torch.zeros((T, N, act_dim), dtype=torch.float32, device=device)
        b_lp = torch.zeros((T, N), dtype=torch.float32, device=device)
        b_rew = torch.zeros((T, N), dtype=torch.float32, device=device)
        b_done = torch.zeros((T, N), dtype=torch.float32, device=device)
        b_tboot = torch.zeros((T, N), dtype=torch.float32, device=device)
        b_val = torch.zeros((T, N), dtype=torch.float32, device=device)

        num_updates = math.ceil(spec.budget_steps / cfg.batch_size)
        for upd in range(num_updates):
            lr_now = cfg.lr * max(0.0, 1.0 - float(upd) / float(max(num_updates, 1)))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            for t in range(T):
                feat_t = torch.as_tensor(obs_rms.normalize(obs), dtype=torch.float32, device=device)
                with torch.no_grad():
                    act_t, u_t, lp_t, val_t = model.sample_action_and_value(feat_t)
                b_feats[t] = feat_t
                b_u[t] = u_t
                b_lp[t] = lp_t
                b_val[t] = val_t

                next_obs, rew, term, trunc, infos = venv.step(act_t.cpu().numpy())
                next_obs = np.asarray(next_obs, dtype=np.float32)
                rew = np.asarray(rew, dtype=np.float32)
                term = np.asarray(term, dtype=bool)
                trunc = np.asarray(trunc, dtype=bool)
                done = term | trunc

                ret_running = ret_running * cfg.gamma + rew
                return_rms.update(ret_running)
                ret_running[done] = 0.0
                r_std = float(np.sqrt(return_rms.var + 1e-8))
                scaled_r = np.clip(rew / r_std, -cfg.rew_clip, cfg.rew_clip).astype(np.float32)

                tboot = np.zeros(N, dtype=np.float32)
                if np.any(trunc) and "final_obs" in infos:
                    f_mask = trunc & (~term)
                    if np.any(f_mask):
                        f_obs = np.stack([infos["final_obs"][j] for j in np.where(f_mask)[0]], axis=0)
                        obs_rms.update(f_obs)
                        with torch.no_grad():
                            f_v = model.get_value(
                                torch.as_tensor(obs_rms.normalize(f_obs), dtype=torch.float32, device=device)
                            ).cpu().numpy()
                        tboot[f_mask] = cfg.gamma * f_v

                obs_rms.update(next_obs)
                b_rew[t] = torch.as_tensor(scaled_r, device=device)
                b_done[t] = torch.as_tensor(done.astype(np.float32), device=device)
                b_tboot[t] = torch.as_tensor(tboot, device=device)
                obs = next_obs

            with torch.no_grad():
                next_v = model.get_value(
                    torch.as_tensor(obs_rms.normalize(obs), dtype=torch.float32, device=device)
                )
                adv = torch.zeros_like(b_rew)
                lastgae = torch.zeros(N, dtype=torch.float32, device=device)
                for t in range(T - 1, -1, -1):
                    nv = next_v if t == T - 1 else b_val[t + 1]
                    nonterm = 1.0 - b_done[t]
                    delta = b_rew[t] + b_tboot[t] + cfg.gamma * nv * nonterm - b_val[t]
                    lastgae = delta + cfg.gamma * cfg.gae_lambda * nonterm * lastgae
                    adv[t] = lastgae
                rets = adv + b_val

            f_b = b_feats.reshape(-1, obs_dim)
            u_b = b_u.reshape(-1, act_dim)
            lp_b = b_lp.reshape(-1)
            adv_b = adv.reshape(-1)
            ret_b = rets.reshape(-1)
            val_b = b_val.reshape(-1)

            inds = np.arange(cfg.batch_size)
            for _ in range(cfg.update_epochs):
                np.random.shuffle(inds)
                for st in range(0, cfg.batch_size, cfg.minibatch_size):
                    mb = inds[st : st + cfg.minibatch_size]
                    new_lp, ent, new_v = model.evaluate_actions_and_value(f_b[mb], u_b[mb])
                    ratio = (new_lp - lp_b[mb]).exp()
                    mb_adv = (adv_b[mb] - adv_b[mb].mean()) / (adv_b[mb].std() + 1e-8)
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.maximum(pg1, pg2).mean()
                    v_clip = val_b[mb] + torch.clamp(new_v - val_b[mb], -cfg.clip_coef, cfg.clip_coef)
                    v_loss = 0.5 * torch.maximum((new_v - ret_b[mb]).pow(2), (v_clip - ret_b[mb]).pow(2)).mean()
                    loss = pg_loss - cfg.ent_coef * ent.mean() + cfg.vf_coef * v_loss
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

        venv.close()
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "obs_rms": {"mean": obs_rms.mean, "var": obs_rms.var, "count": obs_rms.count, "clip": obs_rms.clip},
            },
            ckpt_path,
        )

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = PPOActorCritic(in_dim=obs_dim, act_dim=act_dim).eval()
    model.load_state_dict(payload["model"])
    for p in model.parameters():
        p.requires_grad_(False)
    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=float(payload["obs_rms"]["clip"]))
    obs_rms.mean = payload["obs_rms"]["mean"]
    obs_rms.var = payload["obs_rms"]["var"]
    obs_rms.count = float(payload["obs_rms"]["count"])
    return build_ppo_actor(model, obs_rms, obs_dim, act_dim, use_history=False, history_len=1)


def train_or_load_frozen_sac(
    task_id: str, seed: int, ckpt_dir: Path, device: torch.device
) -> EvalActor:
    """Train (if not cached) and freeze a canonical 300k-step CUDAGraph `simba_sac` actor."""
    ckpt_path = ckpt_dir / f"simba_sac_{task_id}_seed{seed}.pt"
    spec = TASK_SPECS[task_id]
    use_graph = device.type == "cuda"
    cfg = SimBaSACConfig(use_cuda_graph=use_graph)
    tmp_env = make_env(task_id, seed=0)
    obs_dim = int(tmp_env.observation_space.shape[0])
    act_dim = int(tmp_env.action_space.shape[0])
    tmp_env.close()

    if not ckpt_path.exists():
        print(f"[Exp3 Baseline] Training frozen reference simba_sac on {task_id} seed={seed}...", flush=True)
        from src.baselines.simba_sac import GPUReplayBuffer, TwinSimBaCritic

        set_global_seed(seed)
        envs = [make_env(task_id, seed=seed * 10_000 + i * 997) for i in range(cfg.num_envs)]
        target_ent = float(cfg.target_entropy_scale * act_dim)
        obs_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
        mean_g = torch.zeros((obs_dim,), dtype=torch.float32, device=device)
        istd_g = torch.ones((obs_dim,), dtype=torch.float32, device=device)

        actor = SimBaGaussianActor(obs_dim, act_dim, cfg.hidden_dim, cfg.num_blocks).to(device)
        critic = TwinSimBaCritic(obs_dim, act_dim, cfg.hidden_dim, cfg.num_blocks).to(device)
        critic_targ = copy.deepcopy(critic).to(device)
        for p in critic_targ.parameters():
            p.requires_grad_(False)
        log_alpha = nn.Parameter(torch.zeros((1,), dtype=torch.float32, device=device))

        c_opt = torch.optim.Adam(critic.parameters(), lr=cfg.lr, capturable=use_graph, foreach=use_graph)
        a_opt = torch.optim.Adam([*actor.parameters(), log_alpha], lr=cfg.lr, capturable=use_graph, foreach=use_graph)
        c_p = tuple(critic.parameters())
        ct_p = tuple(critic_targ.parameters())
        buf = GPUReplayBuffer(spec.budget_steps + 64, obs_dim, act_dim, device)

        def _sac_learner_step() -> None:
            for _ in range(cfg.grad_steps_per_iter):
                idx = buf.sample_indices(cfg.batch_size)
                o_b = torch.clamp((buf.obs[idx] - mean_g) * istd_g, -cfg.obs_clip, cfg.obs_clip)
                no_b = torch.clamp((buf.next_obs[idx] - mean_g) * istd_g, -cfg.obs_clip, cfg.obs_clip)
                a_b, r_b, d_b = buf.act[idx], buf.rew[idx], buf.term[idx]

                c_opt.zero_grad(set_to_none=False)
                with torch.no_grad():
                    na, nlp, _ = actor.sample(no_b)
                    tq1, tq2 = critic_targ(no_b, na)
                    tq = r_b + cfg.gamma * (1.0 - d_b) * (torch.minimum(tq1, tq2) - log_alpha.exp() * nlp)
                q1, q2 = critic(o_b, a_b)
                closs = F.mse_loss(q1, tq) + F.mse_loss(q2, tq)
                closs.backward()
                c_opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(ct_p, c_p, cfg.tau)

                a_opt.zero_grad(set_to_none=False)
                pa, lp, _ = actor.sample(o_b)
                pq1, pq2 = critic(o_b, pa)
                aloss = (log_alpha.exp().detach() * lp - torch.minimum(pq1, pq2)).mean()
                tloss = -(log_alpha * (lp.detach() + target_ent)).mean()
                (aloss + tloss).backward()
                a_opt.step()
                with torch.no_grad():
                    log_alpha.clamp_(-15.0, 3.0)

        sac_graph: Optional[torch.cuda.CUDAGraph] = None

        obs = np.stack([e.reset(seed=seed * 10_000 + i * 997)[0] for i, e in enumerate(envs)], axis=0).astype(np.float32)
        obs_rms.update(obs)
        rng = np.random.default_rng(seed * 7919 + 17)
        steps = 0
        nobs = np.empty_like(obs)
        rew = np.empty((cfg.num_envs,), dtype=np.float32)
        term = np.empty((cfg.num_envs,), dtype=np.float32)
        done = np.empty((cfg.num_envs,), dtype=bool)

        while steps < spec.budget_steps:
            if steps < cfg.warmup_steps:
                acts = rng.uniform(-1.0, 1.0, size=(cfg.num_envs, act_dim)).astype(np.float32)
            else:
                with torch.no_grad():
                    ot = torch.as_tensor(obs_rms.normalize(obs), dtype=torch.float32, device=device)
                    at, _, _ = actor.sample(ot)
                    acts = at.cpu().numpy().astype(np.float32)
            for i, e in enumerate(envs):
                no, r, tm, tr, _ = e.step(acts[i])
                nobs[i] = no
                rew[i] = float(r)
                term[i] = 1.0 if tm else 0.0
                done[i] = bool(tm or tr)
            obs_rms.update(nobs)
            buf.add_batch(obs, acts, rew, nobs, term)
            obs = nobs.copy()
            for i, df in enumerate(done):
                if df:
                    ro, _ = envs[i].reset()
                    obs[i] = ro
                    obs_rms.update(ro[None, :])
            steps += cfg.num_envs

            if steps >= cfg.warmup_steps:
                mean_g.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=device))
                istd_g.copy_(torch.rsqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=device) + 1e-8))
                if use_graph:
                    if sac_graph is None:
                        for p in [*critic.parameters(), *actor.parameters(), log_alpha]:
                            if p.grad is None:
                                p.grad = torch.zeros_like(p)
                        _sac_learner_step()
                        s_st = torch.cuda.Stream()
                        s_st.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(s_st):
                            _sac_learner_step()
                            _sac_learner_step()
                        torch.cuda.current_stream().wait_stream(s_st)
                        sac_graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(sac_graph):
                            _sac_learner_step()
                    else:
                        sac_graph.replay()
                else:
                    _sac_learner_step()

        for e in envs:
            e.close()
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor": actor.state_dict(),
                "obs_rms": {"mean": obs_rms.mean, "var": obs_rms.var, "count": obs_rms.count, "clip": obs_rms.clip},
            },
            ckpt_path,
        )

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    actor = SimBaGaussianActor(obs_dim, act_dim).eval()
    actor.load_state_dict(payload["actor"])
    for p in actor.parameters():
        p.requires_grad_(False)
    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=float(payload["obs_rms"]["clip"]))
    obs_rms.mean = payload["obs_rms"]["mean"]
    obs_rms.var = payload["obs_rms"]["var"]
    obs_rms.count = float(payload["obs_rms"]["count"])
    return SimBaSACEvalActor(actor, obs_rms, torch.device("cpu"))


@torch.no_grad()
def refresh_calibrated_ood_residuals(
    store: StratifiedFrontierMemoryStore, world: ControlAffineTangentWorld
) -> Tuple[float, float]:
    r"""
    Closed-form 2-parameter scalar OLS calibration of frozen in-distribution `\bar{V}_\psi^{mem}(z)`
    onto realized OOD stitched returns `\tilde{G}_{OOD}` in M_test (0 gradient steps!):
      \hat{V}_{cal}(z) = c_0 + c_1 * \bar{V}_\psi^{mem}(z),   \delta G_{cal,i} = \tilde{G}_{OOD,i} - \hat{V}_{cal}(z_i)
    Prevents sign inversion when extreme OOD physics scales overall returns down by c_1 < 1!
    """
    slots = store._active_slot_indices()
    N = int(slots.shape[0])
    if N < 32:
        return 1.0, 0.0
    v_id_list = []
    for st in range(0, N, 4096):
        sub = slots[st : min(st + 4096, N)]
        v_id_list.append(world.mean_mem_value(store.mem_z[sub]))
    v_id = torch.cat(v_id_list, dim=0)
    g_ood = store.mem_g_tilde[slots]

    v_mean = v_id.mean()
    g_mean = g_ood.mean()
    dv = v_id - v_mean
    dg = g_ood - g_mean
    var_v = torch.sum(dv * dv) / float(max(N, 1))
    if float(var_v.item()) > 1e-4:
        cov_vg = torch.sum(dv * dg) / float(max(N, 1))
        c1 = float(torch.clamp(cov_vg / (var_v + 1e-6), 0.05, 2.0).item())
    else:
        c1 = 0.5
    c0 = float((g_mean - c1 * v_mean).item())
    store.mem_dg_resid[slots] = g_ood - (c0 + c1 * v_id)
    store._cache_dirty = True
    store.get_active_memory_views()
    return c1, c0


def compute_zero_grad_ood_pace_correction(
    z_t: torch.Tensor,
    u_0: torch.Tensor,
    world: ControlAffineTangentWorld,
    pfn_refiner: PFNSlopeRefiner,
    store: StratifiedFrontierMemoryStore,
    cfg: PACEConfig,
    eta_eval: float,
    cal_c1: float,
    cal_c0: float,
) -> torch.Tensor:
    r"""
    100% Zero-Gradient In-Context Test-Time Action Correction `du_ood` over M_test:
      1) Retrieves local OOD neighbors from M_test around z_t.
      2) Fits in-context OOD drift residual \Delta f_{ctx}^{OOD}(z_t) & control-matrix residual \Delta B_{ctx}^{OOD}(z_t)
         directly from real OOD transitions stored in M_test!
      3) Combines OLS-calibrated frozen memory slope `c_1 \nabla_z \bar{V}_\psi^{mem}(\hat{z}_1^{OOD})` with
         live in-context residual slope `\delta \vec{g}_z^{ctx}(\hat{z}_1^{OOD}; M_test)` & `\delta \vec{g}_{a,mem}^{OOD}`,
         plus positive-advantage local frontier action kernel attraction toward superior OOD trajectories!
    """
    with torch.no_grad():
        if eta_eval <= 0.0 or store.mem_size < 64:
            return torch.zeros_like(u_0)

        views = store.get_active_memory_views()
        pool = retrieve_local_memory_pool(z_t, views, cfg)
        if pool is None or pool["nb_z"].shape[1] < 16:
            return torch.zeros_like(u_0)

        a_base = torch.tanh(u_0)
        cache0 = world.forward_step_with_cache(z_t, a_base)
        b_psi = cache0["b_psi"]
        f_drift = cache0["f_drift_mean"]

        ood_cfg = copy.replace(cfg, ctx_b_scale=0.85, ctx_b_ridge_lambda=0.80) if hasattr(copy, "replace") else PACEConfig(
            **{**cfg.__dict__, "ctx_b_scale": 0.85, "ctx_b_ridge_lambda": 0.80}
        )

        fit_z0 = fit_in_context_local_slope(
            z_t,
            pool["nb_z"],
            pool["nb_dg"],
            pool["resid_std"],
            None,
            ood_cfg,
            pool["nb_s"],
            nb_a=pool["nb_a"],
            nb_opt_ref=pool["nb_g"],
        )
        w0 = fit_z0["w"]
        alpha_supp = fit_z0["alpha_supp"]
        dg_a_mem = fit_z0["g_a_mem"]
        K = w0.shape[1]
        nb_a = pool["nb_a"][:, :K]
        nb_dz = pool["nb_dz"][:, :K]
        nb_g = pool["nb_g"][:, :K]
        nb_s = pool["nb_s"][:, :K]

        pred_dz_nb = f_drift.unsqueeze(1) + torch.bmm(nb_a, b_psi.transpose(1, 2))
        err_dz_nb = nb_dz - pred_dz_nb
        delta_f_ctx = torch.bmm(w0.unsqueeze(1), err_dz_nb).squeeze(1)
        a_bar_w = torch.bmm(w0.unsqueeze(1), nb_a).squeeze(1)

        b_eff = fit_in_context_residual_b(
            query_z=z_t,
            b_psi=b_psi,
            f_drift_mean=f_drift,
            nb_a=nb_a,
            nb_dz=nb_dz,
            w=w0,
            alpha_supp=alpha_supp,
            cfg=ood_cfg,
        )
        delta_b_ctx = b_eff - b_psi

        ood_shift_base = alpha_supp.unsqueeze(-1) * delta_f_ctx + torch.bmm(
            (a_base - a_bar_w).unsqueeze(1), delta_b_ctx.transpose(1, 2)
        ).squeeze(1)
        hat_z1_ood = sphere_project(cache0["hat_z1"] + 0.75 * ood_shift_base, world.sphere_radius)

    v_sm_1, gz_sm_1 = world.mem_value_and_state_grad(hat_z1_ood)

    with torch.no_grad():
        fit1 = fit_in_context_local_slope(
            hat_z1_ood,
            pool["nb_z"],
            pool["nb_dg"],
            pool["resid_std"],
            pfn_refiner,
            ood_cfg,
            nb_opt_ref=pool["nb_g"],
        )
        dv_ctx_1 = fit1["alpha_supp"] * fit1["v_ctx"]
        dg_z_1 = fit1["g_z"]
        v_ctx_1 = (cal_c0 + cal_c1 * v_sm_1) + dv_ctx_1
        g_z_tot = cal_c1 * gz_sm_1 + dg_z_1
        sig_loc = fit1["sig_loc"] + 0.08 * (cal_c1 * v_sm_1).abs()

        g_rc = world.analytical_rc_action_grad(cache0, cfg.gamma * F.relu(v_ctx_1))
        g_phys = (
            cfg.gamma
            * cache0["c_0"].unsqueeze(-1)
            * torch.bmm(b_eff.transpose(1, 2), g_z_tot.unsqueeze(-1)).squeeze(-1)
        )
        # Prioritize OOD-adapted B_eff^T g_z_tot and OOD residual action slope dg_a_mem over unadapted ID rew_head
        g_raw = 0.15 * g_rc + 0.55 * g_phys + 0.70 * dg_a_mem
        s_loc = torch.maximum(torch.maximum(sig_loc, cache0["r_0"].abs()), torch.full_like(sig_loc, 1e-3))
        tau_g = (0.05 * s_loc + 1e-6).unsqueeze(-1)
        g_a = g_raw / torch.sqrt(g_raw.pow(2).mean(dim=-1, keepdim=True) + tau_g.pow(2))

        # Positive-advantage local OOD frontier action kernel anchor (pulls toward actions that strictly beat local mean!)
        s_max = nb_s.max(dim=-1, keepdim=True).values
        w_sim = F.softmax(cfg.kappa_sim * (nb_s - s_max), dim=-1)
        g_loc_mean = torch.sum(w_sim * nb_g, dim=-1, keepdim=True)
        g_loc_std = torch.sqrt(torch.sum(w_sim * (nb_g - g_loc_mean).pow(2), dim=-1, keepdim=True) + 1e-6) + 1e-4
        adv_nb = (nb_g - g_loc_mean) / g_loc_std
        best_adv = adv_nb.max(dim=-1).values
        w_elite = F.softmax(cfg.kappa_sim * (nb_s - s_max) + 2.4 * torch.clamp(adv_nb, -2.0, 3.0), dim=-1)
        a_elite = torch.clamp(torch.bmm(w_elite.unsqueeze(1), nb_a).squeeze(1), -0.995, 0.995)
        u_elite = 0.5 * torch.log((1.0 + a_elite) / (1.0 - a_elite))
        elite_gate = (alpha_supp * torch.clamp((best_adv - 0.45) / 1.5, 0.0, 1.0)).unsqueeze(-1)

        mem_maturity = min(1.0, float(store.mem_size) / 2500.0)
        du_tan = (eta_eval * mem_maturity * alpha_supp.unsqueeze(-1)) * g_a
        du_front = (1.35 * eta_eval * mem_maturity * elite_gate) * torch.clamp(u_elite - u_0, -1.0, 1.0)
        return du_tan + du_front


def run_pace_20ep_sequence(
    task_id: str,
    shift_spec: Dict[str, Any],
    ckpt_payload: Dict[str, Any],
    device: torch.device,
    live_memory_append: bool,
    eta_eval: float,
    num_episodes: int = 20,
    seed_base: int = 200_000,
) -> Dict[str, Any]:
    cfg_dict = dict(ckpt_payload["cfg"])
    cfg = PACEConfig(**cfg_dict)
    obs_dim = int(ckpt_payload["obs_dim"])
    act_dim = int(ckpt_payload["act_dim"])
    W = int(cfg.history_len)

    sysid = CausalSysIDEncoder(obs_dim, act_dim, cfg.sys_hidden, cfg.sys_dim).to(device).eval()
    state_enc = ControllabilityEncoder(
        obs_dim,
        act_dim,
        cfg.sys_dim,
        cfg.hidden_dim,
        cfg.latent_dim,
        cfg.num_blocks,
        ctx_subspace_dim=cfg.ctx_subspace_dim,
        raw_obs_mode=False,
        kin_only_mode=False,
    ).to(device).eval()
    world = ControlAffineTangentWorld(obs_dim, act_dim, state_enc.latent_dim, cfg).to(device).eval()
    pfn_ref = PFNSlopeRefiner(64, 4).to(device).eval()
    policy = AmortizedPriorPolicy(state_enc.latent_dim, act_dim, cfg.hidden_dim, cfg.num_blocks).to(device).eval()

    sysid.load_state_dict(ckpt_payload["sysid_targ"])
    state_enc.load_state_dict(ckpt_payload["state_targ"])
    world.load_state_dict(ckpt_payload["world"])
    pfn_ref.load_state_dict(ckpt_payload["pfn_refiner"])
    policy.load_state_dict(ckpt_payload["policy_ema"])

    modules = [sysid, state_enc, world, pfn_ref, policy]
    for m in modules:
        for p in m.parameters():
            p.requires_grad_(False)

    trainable_count = sum(p.numel() for m in modules for p in m.parameters() if p.requires_grad)
    assert trainable_count == 0, f"Expected 0 trainable params, got {trainable_count}"
    checksum_before = _parameter_checksum(modules)

    obs_rms = RunningMeanStd(shape=(obs_dim,), clip=float(ckpt_payload["obs_rms"]["clip"]))
    obs_rms.mean = ckpt_payload["obs_rms"]["mean"]
    obs_rms.var = ckpt_payload["obs_rms"]["var"]
    obs_rms.count = float(ckpt_payload["obs_rms"]["count"])

    delta_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=float(ckpt_payload["delta_rms"]["clip"]))
    delta_rms.sq_mean = ckpt_payload["delta_rms"]["sq_mean"]
    if "raw_sq_mean" in ckpt_payload["delta_rms"]:
        delta_rms.raw_sq_mean = ckpt_payload["delta_rms"]["raw_sq_mean"]
    else:
        delta_rms.raw_sq_mean = ckpt_payload["delta_rms"]["sq_mean"]
    delta_rms.count = float(ckpt_payload["delta_rms"]["count"])

    max_ep_steps = TASK_SPECS[task_id].max_episode_steps
    store = StratifiedFrontierMemoryStore(
        num_envs=1,
        cap_per_env=num_episodes * (max_ep_steps + 16),
        obs_dim=obs_dim,
        act_dim=act_dim,
        latent_dim=state_enc.latent_dim,
        cfg=cfg,
        device=device,
    )
    store.sync_normalization(obs_rms, delta_rms, cfg.obs_clip, cfg.delta_clip)
    store.clear_memory_only()
    assert store.mem_size == 0

    base_env = make_env(task_id, seed=seed_base)
    env = ExtremeOODPhysicsWrapper(
        base_env,
        mass_scale=shift_spec["mass_scale"],
        fric_scale=shift_spec["fric_scale"],
        gain=shift_spec["gain"],
    )

    ep_returns: List[float] = []
    ep_lengths: List[int] = []
    mem_sizes: List[int] = []
    rng_probe = np.random.default_rng(seed_base + 911)
    cal_c1, cal_c0 = 1.0, 0.0
    eta_tr = float(eta_eval)

    for ep in range(num_episodes):
        if live_memory_append and store.mem_size >= 64:
            cal_c1, cal_c0 = refresh_calibrated_ood_residuals(store, world)
            # Zero-gradient Levenberg-Marquardt in-context trust-region step size over realized episode returns
            if len(ep_returns) >= 2:
                r0_ref = ep_returns[0]
                r_prev = ep_returns[-1]
                if r_prev < r0_ref - 0.12 * max(abs(r0_ref), 50.0):
                    eta_tr = max(0.03, 0.55 * eta_tr)
                elif r_prev > r0_ref + 0.03 * max(abs(r0_ref), 25.0):
                    eta_tr = min(1.35 * eta_eval, 1.18 * eta_tr)

        ep_seed = seed_base + ep * 131
        obs, _ = env.reset(seed=ep_seed)
        obs_win = np.repeat(obs[None, None, :], W, axis=1).astype(np.float32)
        act_win = np.zeros((1, W - 1, act_dim), dtype=np.float32)
        ar_dither = np.zeros((act_dim,), dtype=np.float32)
        probe_std = (0.04 * max(0.0, 1.0 - (ep - 1) / 5.0)) if (live_memory_append and 1 <= ep <= 5) else 0.0

        done = False
        ep_ret = 0.0
        ep_len = 0
        mem_sizes.append(int(store.mem_size))
        cached_du: Optional[torch.Tensor] = None

        while not done:
            ho_t = torch.as_tensor(obs_win, dtype=torch.float32, device=device)
            ha_t = torch.as_tensor(act_win, dtype=torch.float32, device=device)
            with torch.no_grad():
                z_t = store.encode_windows(ho_t, ha_t, sysid, state_enc)
                u_0, _ = policy(z_t)

            if live_memory_append and eta_tr > 0.0 and store.mem_size >= 64:
                if cached_du is None or (ep_len % 2 == 0):
                    cached_du = compute_zero_grad_ood_pace_correction(
                        z_t, u_0, world, pfn_ref, store, cfg, eta_tr, cal_c1, cal_c0
                    )
                with torch.no_grad():
                    a_det_t = torch.tanh(u_0 + cached_du)
            else:
                with torch.no_grad():
                    a_det_t = torch.tanh(u_0)
            a_det = a_det_t.detach().squeeze(0).cpu().numpy()

            if probe_std > 0.0:
                ar_dither = 0.75 * ar_dither + math.sqrt(1.0 - 0.75 ** 2) * rng_probe.standard_normal(
                    act_dim
                ).astype(np.float32)
                act = np.clip(a_det + probe_std * ar_dither, -1.0, 1.0).astype(np.float32)
                expl_val = float(np.mean(np.square(act - a_det)))
            else:
                act = np.clip(a_det, -1.0, 1.0).astype(np.float32)
                expl_val = 0.0

            next_obs, r, term, trunc, _ = env.step(act)
            done = bool(term or trunc)
            ep_ret += float(r)
            ep_len += 1

            if live_memory_append:
                store.add_step_batch(
                    obs=obs[None, :],
                    act=act[None, :],
                    rew=np.array([float(r)], dtype=np.float32),
                    next_obs=next_obs[None, :],
                    term=np.array([1.0 if term else 0.0], dtype=np.float32),
                    done=np.array([done], dtype=bool),
                    expl_dev=np.array([expl_val], dtype=np.float32),
                    sysid_targ=sysid,
                    state_targ=state_enc,
                    world=world,
                    insert_to_memory=True,
                )

            obs_win[:, :-1] = obs_win[:, 1:]
            obs_win[:, -1] = next_obs[None, :]
            act_win[:, :-1] = act_win[:, 1:]
            act_win[:, -1] = act[None, :]
            obs = next_obs

        ep_returns.append(float(ep_ret))
        ep_lengths.append(int(ep_len))

    env.close()
    checksum_after = _parameter_checksum(modules)
    weight_delta = abs(checksum_after - checksum_before)
    assert weight_delta == 0.0, f"Frozen weight checksum changed by {weight_delta}!"

    return {
        "episode_returns": ep_returns,
        "episode_lengths": ep_lengths,
        "mem_sizes_at_ep_start": mem_sizes,
        "ep1_return": float(ep_returns[0]),
        "first3_mean": float(np.mean(ep_returns[:3])),
        "last5_mean": float(np.mean(ep_returns[-5:])),
        "best_ep_return": float(np.max(ep_returns)),
        "adaptation_gain_last5_vs_ep1": float(np.mean(ep_returns[-5:]) - ep_returns[0]),
        "adaptation_gain_last5_vs_first3": float(np.mean(ep_returns[-5:]) - np.mean(ep_returns[:3])),
        "gradient_steps": 0,
        "trainable_params": 0,
        "weight_checksum_delta": float(weight_delta),
    }


def run_frozen_baseline_20ep_sequence(
    task_id: str,
    shift_spec: Dict[str, Any],
    actor: EvalActor,
    num_episodes: int = 20,
    seed_base: int = 200_000,
) -> Dict[str, Any]:
    base_env = make_env(task_id, seed=seed_base)
    env = ExtremeOODPhysicsWrapper(
        base_env,
        mass_scale=shift_spec["mass_scale"],
        fric_scale=shift_spec["fric_scale"],
        gain=shift_spec["gain"],
    )
    ep_returns: List[float] = []
    ep_lengths: List[int] = []

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed_base + ep * 131)
        actor.reset_episode()
        done = False
        ep_ret = 0.0
        ep_len = 0
        while not done:
            act = actor.act(obs)
            obs, r, term, trunc, _ = env.step(act)
            ep_ret += float(r)
            ep_len += 1
            done = bool(term or trunc)
        ep_returns.append(float(ep_ret))
        ep_lengths.append(int(ep_len))

    env.close()
    return {
        "episode_returns": ep_returns,
        "episode_lengths": ep_lengths,
        "ep1_return": float(ep_returns[0]),
        "first3_mean": float(np.mean(ep_returns[:3])),
        "last5_mean": float(np.mean(ep_returns[-5:])),
        "best_ep_return": float(np.max(ep_returns)),
        "adaptation_gain_last5_vs_ep1": float(np.mean(ep_returns[-5:]) - ep_returns[0]),
        "gradient_steps": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PACE Frozen-Weight Zero-Gradient OOD Adaptation Benchmark")
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=["halfcheetah_latentphys", "walker2d_posonly"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--eta-test", type=float, default=0.20)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--out-json",
        type=str,
        default=str(RESULTS_ROOT / "pace_zero_grad_adaptation.json"),
    )
    args = parser.parse_args()

    torch.set_num_threads(1)
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    baseline_ckpt_dir = RESULTS_ROOT / "pace_pfn" / "exp3_baseline_ckpts"
    pace_ckpt_dir = RESULTS_ROOT / "pace_pfn" / "checkpoints"

    t0 = time.perf_counter()
    full_report: Dict[str, Any] = {
        "experiment": "Experiment_3_Frozen_Weight_Zero_Gradient_In_Context_Adaptation",
        "num_sequential_episodes": int(args.episodes),
        "eta_test": float(args.eta_test),
        "gradient_steps_for_all_methods": 0,
        "ood_shifts": OOD_PHYSICS_SHIFTS,
        "tasks": {},
    }

    methods = ["pace_pfn_live_mem", "pace_pfn_frozen_mem", "ppo_gae_frozen", "simba_sac_frozen"]

    for task_id in args.tasks:
        avail_seeds = [
            int(s) for s in args.seeds if (pace_ckpt_dir / f"{task_id}_seed{s}.pt").exists()
        ]
        if not avail_seeds:
            raise FileNotFoundError(
                f"No trained pace_pfn checkpoints found in {pace_ckpt_dir} for task '{task_id}'"
            )

        ppo_actors = {s: train_or_load_frozen_ppo(task_id, s, baseline_ckpt_dir, dev) for s in avail_seeds}
        sac_actors = {s: train_or_load_frozen_sac(task_id, s, baseline_ckpt_dir, dev) for s in avail_seeds}
        pace_ckpts = {
            s: torch.load(pace_ckpt_dir / f"{task_id}_seed{s}.pt", map_location="cpu", weights_only=False)
            for s in avail_seeds
        }

        per_shift_results: Dict[str, Any] = {}
        method_all_ep_curves: Dict[str, List[List[float]]] = {m: [] for m in methods}

        for s_idx, shift in enumerate(OOD_PHYSICS_SHIFTS):
            sid = shift["shift_id"]
            seed_runs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}

            for s in avail_seeds:
                sb = 200_000 + s_idx * 5_000 + s * 701
                r_live = run_pace_20ep_sequence(
                    task_id, shift, pace_ckpts[s], dev,
                    live_memory_append=True, eta_eval=args.eta_test,
                    num_episodes=args.episodes, seed_base=sb,
                )
                r_froz = run_pace_20ep_sequence(
                    task_id, shift, pace_ckpts[s], dev,
                    live_memory_append=False, eta_eval=0.0,
                    num_episodes=args.episodes, seed_base=sb,
                )
                r_ppo = run_frozen_baseline_20ep_sequence(
                    task_id, shift, ppo_actors[s], num_episodes=args.episodes, seed_base=sb
                )
                r_sac = run_frozen_baseline_20ep_sequence(
                    task_id, shift, sac_actors[s], num_episodes=args.episodes, seed_base=sb
                )

                seed_runs["pace_pfn_live_mem"].append(r_live)
                seed_runs["pace_pfn_frozen_mem"].append(r_froz)
                seed_runs["ppo_gae_frozen"].append(r_ppo)
                seed_runs["simba_sac_frozen"].append(r_sac)

                method_all_ep_curves["pace_pfn_live_mem"].append(r_live["episode_returns"])
                method_all_ep_curves["pace_pfn_frozen_mem"].append(r_froz["episode_returns"])
                method_all_ep_curves["ppo_gae_frozen"].append(r_ppo["episode_returns"])
                method_all_ep_curves["simba_sac_frozen"].append(r_sac["episode_returns"])

            shift_summary: Dict[str, Any] = {"description": shift["description"], "methods": {}}
            for m in methods:
                curves = np.asarray([r["episode_returns"] for r in seed_runs[m]], dtype=np.float64)
                last5 = np.mean(curves[:, -5:], axis=1)
                ep1 = curves[:, 0]
                first3 = np.mean(curves[:, :3], axis=1)
                shift_summary["methods"][m] = {
                    "ep1_mean": float(np.mean(ep1)),
                    "first3_mean": float(np.mean(first3)),
                    "last5_mean": float(np.mean(last5)),
                    "last5_iqm": compute_iqm(last5),
                    "last5_std": float(np.std(last5)),
                    "overall_20ep_mean": float(np.mean(curves)),
                    "gain_last5_vs_ep1": float(np.mean(last5 - ep1)),
                    "gain_last5_vs_first3": float(np.mean(last5 - first3)),
                    "mean_episode_curve": [round(float(x), 2) for x in np.mean(curves, axis=0)],
                }
            print(
                f"[Exp3 Zero-Grad | {task_id} | {sid}] "
                f"PACE(live,0-grad) Ep1={shift_summary['methods']['pace_pfn_live_mem']['ep1_mean']:.1f} "
                f"-> Last5={shift_summary['methods']['pace_pfn_live_mem']['last5_mean']:.1f} | "
                f"PACE(eta=0)={shift_summary['methods']['pace_pfn_frozen_mem']['last5_mean']:.1f} | "
                f"PPO={shift_summary['methods']['ppo_gae_frozen']['last5_mean']:.1f} | "
                f"SAC={shift_summary['methods']['simba_sac_frozen']['last5_mean']:.1f}",
                flush=True,
            )
            per_shift_results[sid] = shift_summary

        agg_methods: Dict[str, Any] = {}
        for m in methods:
            mat = np.asarray(method_all_ep_curves[m], dtype=np.float64)  # [N_shifts * N_seeds, 20]
            ep1_all = mat[:, 0]
            first3_all = np.mean(mat[:, :3], axis=1)
            last5_all = np.mean(mat[:, -5:], axis=1)
            best_all = np.max(mat, axis=1)
            agg_methods[m] = {
                "n_shift_seed_pairs": int(mat.shape[0]),
                "ep1_mean": round(float(np.mean(ep1_all)), 2),
                "ep1_iqm": round(compute_iqm(ep1_all), 2),
                "first3_mean": round(float(np.mean(first3_all)), 2),
                "last5_mean": round(float(np.mean(last5_all)), 2),
                "last5_iqm": round(compute_iqm(last5_all), 2),
                "last5_std": round(float(np.std(last5_all)), 2),
                "best_ep_mean": round(float(np.mean(best_all)), 2),
                "overall_20ep_mean": round(float(np.mean(mat)), 2),
                "mean_gain_last5_vs_ep1": round(float(np.mean(last5_all - ep1_all)), 2),
                "mean_gain_last5_vs_first3": round(float(np.mean(last5_all - first3_all)), 2),
                "mean_20ep_curve": [round(float(x), 2) for x in np.mean(mat, axis=0)],
                "iqm_20ep_curve": [
                    round(compute_iqm(mat[:, ep_i]), 2) for ep_i in range(mat.shape[1])
                ],
            }

        full_report["tasks"][task_id] = {
            "seeds": avail_seeds,
            "aggregate_across_5_ood_shifts": agg_methods,
            "per_shift": per_shift_results,
        }

    full_report["wall_time_sec"] = round(float(time.perf_counter() - t0), 2)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        json.dump(full_report, f, indent=2)
    print(f"[Exp3 Zero-Grad] Saved standalone report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
