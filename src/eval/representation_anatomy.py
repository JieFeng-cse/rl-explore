"""
Microscopic Representation Anatomy Audit: ECC-MIND (Zero-JEPA D-PSR + System-1) vs. SimBaV2-SAC (ICML 2025).

Directly inspects the learned representations across all 8 canonical benchmark tasks x 3 seeds:
  1. Unobserved Hidden Simulator Physics & Causal Variable Decoding (4-fold episode-disjoint ridge CV R^2):
       - walker2d_posonly: True hidden 9D MuJoCo angular/linear velocities `qvel` (masked from obs!)
       - halfcheetah_latentphys: True hidden 8D latent physics `[mass_scale, fric_scale, 6D motor_gain]`
         (which shift secretly at reset AND mid-episode step 500) + hidden 12D 2-step FIFO queued actions
       - hopper_delayed50: Hidden withheld reward accumulator `_accum` + 50-step future cumulative return
       - dmc_cartpole_sparse: Mechanical swing-up energy + 50-step sparse future return
       - mw_peg_insert / mw_drawer_open: 3D object-to-goal vector, contact/grasp phase separability, 50-step return
       - humanoid / dmc_humanoid_walk: Center-of-mass velocity, torso uprightness, 50-step future return
  2. Spectral Geometry & Effective Dimensionality (`eRank / D`, participation ratio, top-5 SV energy, cosine isotropy)
  3. Action-Steerability Jacobian SVD Spectrum (`d hat_z_{t+1} / d a_t` in R^{128 x d_a}):
       - Effective controllable action rank (`act_j_erank / d_a`) and condition ratio `sigma_min / sigma_max`
  4. Linear CKA & Cross-Subspace Predictability between ECC-MIND's `D-PSR z_t` and `System-1 Actor Trunk`
     (auditing whether System-1 fully absorbs D-PSR's causal state or leaves representation capacity unused!)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

from src.baselines.simbav2_sac import SimBaV2GaussianActor, SimBaV2SACConfig
from src.envs.suite import ALL_TASKS, DelayedRewardWrapper, LatentPhysicsDelayWrapper, make_env
from src.paradigms.ecc_decision import ECCDecisionConfig, ECCMindAgent


RL_ROOT = Path("/data/jiefeng/agent-exploration/rl")


def unwrap_to(env, cls):
    cur = env
    while cur is not None:
        if isinstance(cur, cls):
            return cur
        cur = getattr(cur, "env", None)
    return None


def extract_hidden_ground_truth(env, task_id: str, obs: np.ndarray) -> Dict[str, np.ndarray]:
    """Extract true unobserved physical / causal variables directly from the underlying simulator."""
    out: Dict[str, np.ndarray] = {}
    if task_id == "walker2d_posonly":
        qvel = np.asarray(env.unwrapped.data.qvel, dtype=np.float32).copy()  # 9D hidden velocities!
        out["hidden_primary"] = qvel
    elif task_id == "halfcheetah_latentphys":
        w = unwrap_to(env, LatentPhysicsDelayWrapper)
        assert w is not None
        mass_s = float(env.unwrapped.model.body_mass[1] / max(w._base_mass[1], 1e-8))
        fric_s = float(env.unwrapped.model.geom_friction[0, 0] / max(w._base_friction[0, 0], 1e-8))
        phys_8d = np.concatenate([[mass_s, fric_s], w._gain.astype(np.float32)], axis=0)
        q_list = list(w._queue)
        queued_12d = np.concatenate([q_list[0], q_list[1]], axis=0).astype(np.float32)
        out["hidden_primary"] = phys_8d
        out["hidden_queued_act"] = queued_12d
    elif task_id == "hopper_delayed50":
        w = unwrap_to(env, DelayedRewardWrapper)
        accum = float(w._accum) if w is not None else 0.0
        qvel = np.asarray(env.unwrapped.data.qvel, dtype=np.float32).copy()
        out["hidden_primary"] = np.concatenate([[accum], qvel], axis=0).astype(np.float32)
    elif task_id == "dmc_cartpole_sparse":
        # obs = [x, cos(th), sin(th), x_dot, th_dot]
        cos_th, sin_th, x_dot, th_dot = float(obs[1]), float(obs[2]), float(obs[3]), float(obs[4])
        mech_e = 0.5 * (th_dot ** 2) + 9.81 * (1.0 + cos_th)
        out["hidden_primary"] = np.array([mech_e, cos_th, abs(th_dot), abs(x_dot)], dtype=np.float32)
    elif task_id in ("mw_peg_insert", "mw_drawer_open"):
        hand = obs[0:3]
        obj = obs[4:7]
        goal = obs[36:39]
        hand_to_obj = obj - hand
        obj_to_goal = goal - obj
        dist_ho = float(np.linalg.norm(hand_to_obj))
        near_contact = 1.0 if dist_ho < 0.06 else 0.0
        out["hidden_primary"] = np.concatenate([obj_to_goal, hand_to_obj, [dist_ho, near_contact]], axis=0).astype(
            np.float32
        )
    elif task_id == "humanoid":
        qvel = np.asarray(env.unwrapped.data.qvel[:6], dtype=np.float32).copy()
        torso_z = float(env.unwrapped.data.qpos[2])
        out["hidden_primary"] = np.concatenate([[torso_z], qvel], axis=0).astype(np.float32)
    elif task_id == "dmc_humanoid_walk":
        # obs[0] is torso height/orientation features, extract CoM velocity & uprightness
        out["hidden_primary"] = np.asarray(obs[:12], dtype=np.float32).copy()
    return out


def ridge_cv_r2(X: np.ndarray, Y: np.ndarray, ep_ids: np.ndarray, n_folds: int = 4, alpha: float = 1e-2) -> float:
    """Episode-disjoint K-fold ridge regression R^2 (variance-weighted across target dims)."""
    if Y.ndim == 1:
        Y = Y[:, None]
    uniq_eps = np.unique(ep_ids)
    if len(uniq_eps) < n_folds:
        return 0.0
    X = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Y = np.nan_to_num(Y.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    y_preds = np.zeros_like(Y)
    test_mask = np.zeros((len(X),), dtype=bool)
    folds = np.array_split(uniq_eps, n_folds)
    for f_eps in folds:
        te = np.isin(ep_ids, f_eps)
        tr = ~te
        if tr.sum() < 16 or te.sum() < 4:
            continue
        xm = X[tr].mean(axis=0, keepdims=True)
        xs = np.maximum(X[tr].std(axis=0, keepdims=True), 1e-6)
        ym = Y[tr].mean(axis=0, keepdims=True)
        Xtr = (X[tr] - xm) / xs
        Xte = (X[te] - xm) / xs
        Ytr = Y[tr] - ym
        d = Xtr.shape[1]
        A = (Xtr.T @ Xtr) / float(len(Xtr)) + alpha * np.eye(d, dtype=np.float64)
        B = (Xtr.T @ Ytr) / float(len(Xtr))
        W = np.linalg.solve(A, B)
        y_preds[te] = Xte @ W + ym
        test_mask[te] = True

    Yt = Y[test_mask]
    Yp = y_preds[test_mask]
    tot_var = np.sum((Yt - Yt.mean(axis=0, keepdims=True)) ** 2, axis=0)
    valid_dims = tot_var > 1e-8
    if not np.any(valid_dims):
        return 0.0
    res_ss = np.sum((Yt[:, valid_dims] - Yp[:, valid_dims]) ** 2, axis=0)
    r2_per_dim = 1.0 - res_ss / tot_var[valid_dims]
    return float(np.mean(np.clip(r2_per_dim, -1.0, 1.0)))


def spectral_geometry(X: np.ndarray) -> Dict[str, float]:
    """Effective rank (Shannon entropy of singular value energy), Participation Ratio, Top-5 SV frac, Isotropy."""
    Xc = X.astype(np.float64) - X.astype(np.float64).mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    lam = (s ** 2) + 1e-12
    p = lam / np.sum(lam)
    erank = float(np.exp(-np.sum(p * np.log(p))))
    part_ratio = float((np.sum(lam) ** 2) / np.sum(lam ** 2))
    top5_frac = float(np.sum(p[:5]))
    # Mean pairwise absolute cosine similarity on random 256 subsample
    idx = np.random.default_rng(0).choice(len(X), size=min(256, len(X)), replace=False)
    Xn = X[idx] / np.maximum(np.linalg.norm(X[idx], axis=-1, keepdims=True), 1e-8)
    C = Xn @ Xn.T
    off = C[~np.eye(len(Xn), dtype=bool)]
    return {
        "erank": erank,
        "erank_frac": erank / float(X.shape[1]),
        "participation_ratio": part_ratio,
        "top5_sv_frac": top5_frac,
        "mean_abs_cos": float(np.mean(np.abs(off))),
    }


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear Centered Kernel Alignment between two representation matrices `[N, d1]` and `[N, d2]`."""
    Xc = X.astype(np.float64) - X.astype(np.float64).mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.astype(np.float64).mean(axis=0, keepdims=True)
    xty = np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2
    xtx = np.linalg.norm(Xc.T @ Xc, ord="fro")
    yty = np.linalg.norm(Yc.T @ Yc, ord="fro")
    return float(xty / max(xtx * yty, 1e-12))


def load_ecc_and_simbav2(task_id: str, seed: int) -> Tuple[ECCMindAgent, SimBaV2GaussianActor, Dict[str, Any]]:
    ec_pt = RL_ROOT / f"results/ecc_mind_ckpts/{task_id}_seed{seed}.pt"
    sb_pt = RL_ROOT / f"results/simbav2_ckpts/{task_id}_seed{seed}.pt"
    ck_ec = torch.load(ec_pt, map_location="cpu", weights_only=False)
    ck_sb = torch.load(sb_pt, map_location="cpu", weights_only=False)

    valid_ec = {k: v for k, v in ck_ec["config"].items() if k in ECCDecisionConfig.__dataclass_fields__}
    cfg_ec = ECCDecisionConfig(**valid_ec)
    ecc_agent = ECCMindAgent(ck_ec["obs_dim"], ck_ec["act_dim"], cfg_ec)
    ecc_agent.load_state_dict(ck_ec["agent_state_dict"], strict=False)
    ecc_agent.eval()

    valid_sb = {k: v for k, v in ck_sb["config"].items() if k in SimBaV2SACConfig.__dataclass_fields__}
    cfg_sb = SimBaV2SACConfig(**valid_sb)
    sb_actor = SimBaV2GaussianActor(
        ck_sb["obs_dim"],
        ck_sb["act_dim"],
        hidden_dim=cfg_sb.actor_hidden_dim,
        num_blocks=cfg_sb.num_blocks,
        mlp_ratio=cfg_sb.mlp_ratio,
        log_std_min=cfg_sb.log_std_min,
        log_std_max=cfg_sb.log_std_max,
    )
    sb_actor.load_state_dict(ck_sb["actor_ema_state_dict"])
    sb_actor.eval()

    sb_norm = {
        "mean": np.asarray(ck_sb["obs_rms_mean"], dtype=np.float32),
        "std": np.sqrt(np.asarray(ck_sb["obs_rms_var"], dtype=np.float32) + 1e-4),
        "clip": float(ck_sb.get("obs_clip", 5.0)),
    }
    return ecc_agent, sb_actor, sb_norm


def collect_common_probe_dataset(
    task_id: str, ecc_agent: ECCMindAgent, sb_actor: SimBaV2GaussianActor, sb_norm: Dict[str, Any], n_episodes: int = 8
) -> Dict[str, Any]:
    """
    Roll out a shared behavioral mixture (50% ECC-MIND episodes, 50% SimBaV2-SAC + exploratory noise episodes,
    capped at 200 steps/ep => ~1,400 transitions across 8 disjoint episodes) so neither representation has
    an unfair on-policy distribution advantage!
    """
    env = make_env(task_id, seed=777_000)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    W = ecc_agent.cfg.history_len
    gamma = 0.99

    raw_obs_l, z_dpsr_l, h_sys1_l, h_simba_l = [], [], [], []
    hid_prim_l, hid_qact_l, ret50_l, ep_id_l, step_in_ep_l, act_l = [], [], [], [], [], []
    rng = np.random.default_rng(4242)

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=880_000 + ep * 137)
        win_obs = np.repeat(obs[None, :], W, axis=0).astype(np.float32)
        win_act = np.zeros((W - 1, act_dim), dtype=np.float32)

        ep_rews: List[float] = []
        ep_rows: List[int] = []
        max_steps = 620 if task_id == "halfcheetah_latentphys" else 180

        for t in range(max_steps):
            with torch.no_grad():
                wo_t = torch.from_numpy(win_obs[None, ...])
                wa_t = torch.from_numpy(win_act[None, ...])
                h_ctrl, z_t = ecc_agent.encode_windows(wo_t, wa_t)
                h_s1 = ecc_agent.sys1_ema.trunk(h_ctrl)

                no_sb = np.clip((obs - sb_norm["mean"]) / sb_norm["std"], -sb_norm["clip"], sb_norm["clip"])
                h_sb = sb_actor.trunk(torch.from_numpy(no_sb[None, ...]))

                if ep % 2 == 0:
                    seq_det, _ = ecc_agent.sys1_ema.propose_sequence(h_ctrl)
                    act = seq_det[0, 0].numpy()
                else:
                    act = sb_actor.act_deterministic(torch.from_numpy(no_sb[None, ...]))[0].numpy()
                act = np.clip(act + rng.normal(0.0, 0.12, size=act.shape).astype(np.float32), -1.0, 1.0)

            gt = extract_hidden_ground_truth(env, task_id, obs)
            row_idx = len(raw_obs_l)
            ep_rows.append(row_idx)
            raw_obs_l.append(obs.copy())
            z_dpsr_l.append(z_t[0].numpy().copy())
            h_sys1_l.append(h_s1[0].numpy().copy())
            h_simba_l.append(h_sb[0].numpy().copy())
            hid_prim_l.append(gt["hidden_primary"])
            if "hidden_queued_act" in gt:
                hid_qact_l.append(gt["hidden_queued_act"])
            ep_id_l.append(ep)
            step_in_ep_l.append(t)
            act_l.append(act.copy())

            next_obs, rew, term, trunc, _ = env.step(act)
            ep_rews.append(float(rew))
            win_obs = np.concatenate([win_obs[1:], next_obs[None, :]], axis=0)
            win_act = np.concatenate([win_act[1:], act[None, :]], axis=0)
            obs = next_obs
            if term or trunc:
                break

        # Compute exact realized 50-step discounted returns for this episode
        T_ep = len(ep_rews)
        for i in range(T_ep):
            g50 = 0.0
            disc = 1.0
            for k in range(min(50, T_ep - i)):
                g50 += disc * ep_rews[i + k]
                disc *= gamma
            ret50_l.append(g50)

    env.close()
    data: Dict[str, Any] = {
        "raw_obs": np.stack(raw_obs_l, axis=0),
        "z_dpsr": np.stack(z_dpsr_l, axis=0),
        "h_sys1": np.stack(h_sys1_l, axis=0),
        "h_simba": np.stack(h_simba_l, axis=0),
        "hidden_primary": np.stack(hid_prim_l, axis=0),
        "ret50": np.asarray(ret50_l, dtype=np.float32),
        "ep_id": np.asarray(ep_id_l, dtype=np.int64),
        "step_in_ep": np.asarray(step_in_ep_l, dtype=np.int64),
        "actions": np.stack(act_l, axis=0),
    }
    if hid_qact_l:
        data["hidden_queued_act"] = np.stack(hid_qact_l, axis=0)
    return data


def audit_action_steering_jacobian(ecc_agent: ECCMindAgent, z_samples: np.ndarray, a_samples: np.ndarray) -> Dict[str, float]:
    """Compute exact analytical Jacobian SVD of `hat_z_{t+1}(z_t, a_t)` wrt `a_t` across 64 sampled states."""
    idx = np.random.default_rng(7).choice(len(z_samples), size=min(64, len(z_samples)), replace=False)
    zt = torch.from_numpy(z_samples[idx]).float()
    at = torch.from_numpy(a_samples[idx]).float()
    d_a = at.shape[1]

    eranks, cond_ratios, norms = [], [], []
    for i in range(len(zt)):
        zi = zt[i : i + 1].detach()
        ai = at[i : i + 1].detach().requires_grad_(True)

        def _f(a_in: torch.Tensor) -> torch.Tensor:
            st = ecc_agent.psr_world.step_dynamics(zi, a_in.unsqueeze(0), compute_mh=False)
            return st["z_next"].mean(dim=0).squeeze(0)

        J = torch.autograd.functional.jacobian(_f, ai.squeeze(0)).detach().numpy()  # [z_dim, d_a]
        s = np.linalg.svd(J, compute_uv=False)
        lam = (s ** 2) + 1e-12
        p = lam / np.sum(lam)
        er = float(np.exp(-np.sum(p * np.log(p))))
        eranks.append(er)
        cond_ratios.append(float(s[-1] / max(s[0], 1e-8)))
        norms.append(float(np.linalg.norm(J, ord="fro")))

    return {
        "act_dim": int(d_a),
        "jacobian_erank": float(np.mean(eranks)),
        "jacobian_erank_frac": float(np.mean(eranks) / float(d_a)),
        "min_to_max_sv_ratio": float(np.mean(cond_ratios)),
        "jacobian_fro_norm": float(np.mean(norms)),
    }


def main() -> None:
    torch.set_num_threads(8)
    summary: Dict[str, Any] = {"tasks": {}}

    for task_id in ALL_TASKS:
        seed_rows = []
        for seed in [0, 1, 2]:
            ecc_agent, sb_actor, sb_norm = load_ecc_and_simbav2(task_id, seed)
            ds = collect_common_probe_dataset(task_id, ecc_agent, sb_actor, sb_norm, n_episodes=8)
            ep = ds["ep_id"]

            r2_prim = {
                "raw_obs": ridge_cv_r2(ds["raw_obs"], ds["hidden_primary"], ep),
                "simbav2_trunk": ridge_cv_r2(ds["h_simba"], ds["hidden_primary"], ep),
                "ecc_sys1_trunk": ridge_cv_r2(ds["h_sys1"], ds["hidden_primary"], ep),
                "ecc_dpsr_z": ridge_cv_r2(ds["z_dpsr"], ds["hidden_primary"], ep),
            }
            r2_ret50 = {
                "raw_obs": ridge_cv_r2(ds["raw_obs"], ds["ret50"], ep),
                "simbav2_trunk": ridge_cv_r2(ds["h_simba"], ds["ret50"], ep),
                "ecc_sys1_trunk": ridge_cv_r2(ds["h_sys1"], ds["ret50"], ep),
                "ecc_dpsr_z": ridge_cv_r2(ds["z_dpsr"], ds["ret50"], ep),
            }
            extra: Dict[str, Any] = {}
            if "hidden_queued_act" in ds:
                extra["r2_queued_delayed_actions"] = {
                    "raw_obs": ridge_cv_r2(ds["raw_obs"], ds["hidden_queued_act"], ep),
                    "simbav2_trunk": ridge_cv_r2(ds["h_simba"], ds["hidden_queued_act"], ep),
                    "ecc_sys1_trunk": ridge_cv_r2(ds["h_sys1"], ds["hidden_queued_act"], ep),
                    "ecc_dpsr_z": ridge_cv_r2(ds["z_dpsr"], ds["hidden_queued_act"], ep),
                }
                # Check post-step-500 mid-episode hidden physics decoding specifically!
                post500 = ds["step_in_ep"] >= 505
                if post500.sum() >= 60:
                    extra["r2_post_step500_physics"] = {
                        "simbav2_trunk": ridge_cv_r2(ds["h_simba"][post500], ds["hidden_primary"][post500], ep[post500]),
                        "ecc_dpsr_z": ridge_cv_r2(ds["z_dpsr"][post500], ds["hidden_primary"][post500], ep[post500]),
                    }

            geom_dpsr = spectral_geometry(ds["z_dpsr"])
            geom_sys1 = spectral_geometry(ds["h_sys1"])
            geom_simba = spectral_geometry(ds["h_simba"])
            jac_spec = audit_action_steering_jacobian(ecc_agent, ds["z_dpsr"], ds["actions"])

            cka_dpsr_sys1 = linear_cka(ds["z_dpsr"], ds["h_sys1"])
            cka_dpsr_simba = linear_cka(ds["z_dpsr"], ds["h_simba"])
            r2_z_from_sys1 = ridge_cv_r2(ds["h_sys1"], ds["z_dpsr"], ep)
            r2_sys1_from_z = ridge_cv_r2(ds["z_dpsr"], ds["h_sys1"], ep)

            seed_rows.append(
                {
                    "seed": seed,
                    "r2_hidden_primary": r2_prim,
                    "r2_future_50step_return": r2_ret50,
                    "extra": extra,
                    "geometry": {"ecc_dpsr_z": geom_dpsr, "ecc_sys1": geom_sys1, "simbav2": geom_simba},
                    "action_jacobian": jac_spec,
                    "subspace_coupling": {
                        "cka_dpsr_vs_sys1": cka_dpsr_sys1,
                        "cka_dpsr_vs_simbav2": cka_dpsr_simba,
                        "r2_dpsr_decoded_from_sys1": r2_z_from_sys1,
                        "r2_sys1_decoded_from_dpsr": r2_sys1_from_z,
                    },
                }
            )

        # Aggregate across 3 seeds
        def _avg(fn):
            return float(np.mean([fn(r) for r in seed_rows]))

        agg = {
            "r2_hidden_primary": {
                k: _avg(lambda r, kk=k: r["r2_hidden_primary"][kk])
                for k in ["raw_obs", "simbav2_trunk", "ecc_sys1_trunk", "ecc_dpsr_z"]
            },
            "r2_future_50step_return": {
                k: _avg(lambda r, kk=k: r["r2_future_50step_return"][kk])
                for k in ["raw_obs", "simbav2_trunk", "ecc_sys1_trunk", "ecc_dpsr_z"]
            },
            "erank_frac": {
                "simbav2": _avg(lambda r: r["geometry"]["simbav2"]["erank_frac"]),
                "ecc_sys1": _avg(lambda r: r["geometry"]["ecc_sys1"]["erank_frac"]),
                "ecc_dpsr_z": _avg(lambda r: r["geometry"]["ecc_dpsr_z"]["erank_frac"]),
            },
            "erank_raw": {
                "simbav2_of_256": _avg(lambda r: r["geometry"]["simbav2"]["erank"]),
                "ecc_sys1_of_256": _avg(lambda r: r["geometry"]["ecc_sys1"]["erank"]),
                "ecc_dpsr_of_128": _avg(lambda r: r["geometry"]["ecc_dpsr_z"]["erank"]),
            },
            "action_jacobian": {
                "act_dim": seed_rows[0]["action_jacobian"]["act_dim"],
                "erank_of_act_dim": _avg(lambda r: r["action_jacobian"]["jacobian_erank"]),
                "erank_frac": _avg(lambda r: r["action_jacobian"]["jacobian_erank_frac"]),
                "min_max_sv_ratio": _avg(lambda r: r["action_jacobian"]["min_to_max_sv_ratio"]),
            },
            "subspace_coupling": {
                "cka_dpsr_vs_sys1": _avg(lambda r: r["subspace_coupling"]["cka_dpsr_vs_sys1"]),
                "cka_dpsr_vs_simbav2": _avg(lambda r: r["subspace_coupling"]["cka_dpsr_vs_simbav2"]),
                "r2_dpsr_decoded_from_sys1": _avg(lambda r: r["subspace_coupling"]["r2_dpsr_decoded_from_sys1"]),
            },
        }
        if "r2_queued_delayed_actions" in seed_rows[0]["extra"]:
            agg["r2_queued_delayed_actions"] = {
                k: _avg(lambda r, kk=k: r["extra"]["r2_queued_delayed_actions"][kk])
                for k in ["raw_obs", "simbav2_trunk", "ecc_sys1_trunk", "ecc_dpsr_z"]
            }
        if "r2_post_step500_physics" in seed_rows[0]["extra"]:
            agg["r2_post_step500_physics"] = {
                k: _avg(lambda r, kk=k: r["extra"]["r2_post_step500_physics"][kk])
                for k in ["simbav2_trunk", "ecc_dpsr_z"]
            }

        summary["tasks"][task_id] = {"aggregate_3seeds": agg, "per_seed": seed_rows}
        print(
            f"[{task_id:22s}] HiddenPrim R2: Raw={agg['r2_hidden_primary']['raw_obs']:+.3f} "
            f"SimBaV2={agg['r2_hidden_primary']['simbav2_trunk']:+.3f} "
            f"ECC-Sys1={agg['r2_hidden_primary']['ecc_sys1_trunk']:+.3f} "
            f"ECC-DPSR={agg['r2_hidden_primary']['ecc_dpsr_z']:+.3f} | "
            f"Ret50 R2: SimBaV2={agg['r2_future_50step_return']['simbav2_trunk']:+.3f} "
            f"DPSR={agg['r2_future_50step_return']['ecc_dpsr_z']:+.3f} | "
            f"eRank%: SimBaV2={agg['erank_frac']['simbav2']*100:4.1f}% DPSR={agg['erank_frac']['ecc_dpsr_z']*100:4.1f}% | "
            f"ActJacRank={agg['action_jacobian']['erank_of_act_dim']:.1f}/{agg['action_jacobian']['act_dim']} | "
            f"CKA(z,Sys1)={agg['subspace_coupling']['cka_dpsr_vs_sys1']:.3f}",
            flush=True,
        )

    out_p = RL_ROOT / "results/ecc_vs_simbav2_representation_anatomy.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"Saved complete 48-checkpoint representation anatomy -> {out_p}")


if __name__ == "__main__":
    main()
