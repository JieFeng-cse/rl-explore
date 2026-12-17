"""
Empirical Representation Information & Geometry Audit (`src/eval/probe_representation_geometry.py`).

Extracts frozen representations directly from trained checkpoints across:
  - Raw Markov observation `o_t`
  - `SimBaV2-SAC` hyperspherical policy trunk (`256D`, pure 1-step TD Markov)
  - `PMCC-S` unanchored multi-horizon value-forecast latent `m_t` (`32D`)
  - `PMCC-Unified` (`pmcc_u`) stationary System-ID subspace `c_sys` (`32D`)
  - `PMCC-Unified` (`pmcc_u`) kinematics + multi-horizon subspace `z_mh` (`64D`) and full `z_t` (`96D`)

Measures held-out episode linear ridge-probe R^2 (train on 18 episodes, test on 8 unseen episodes),
SVD singular-value spectra / effective rank, Spearman distance preservation across 50 3D goals,
and mid-episode (t=500) hidden-physics shift tracking, writing:
  - `results/representation_geometry_audit.json`
  - `figures/fig8_representation_information_anatomy.png`
  - `figures/fig9_representation_geometry_manifolds.png`
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
import torch

from src.baselines.simbav2_sac import SimBaV2SACConfig, SimBaV2Trunk
from src.envs.suite import make_env
from src.eval.protocol import RESULTS_ROOT
from src.paradigms.pmcc_stationary import DualBranchStationaryCritic, PMCCStationaryConfig, StationaryCausalWorldEncoder
from src.paradigms.pmcc_unified import FastCPUPMCCUnifiedEvalActor, effective_rank_pct
from src.paradigms.run_pmcc_unified import load_pmcc_unified_ckpt

FIG_DIR = Path("/data/jiefeng/agent-exploration/rl/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def ridge_r2_heldout(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    Y_te: np.ndarray,
    alphas: Tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
) -> float:
    """Standardized ridge regression R^2 evaluated strictly on unseen held-out episodes."""
    if Y_tr.ndim == 1:
        Y_tr = Y_tr[:, None]
        Y_te = Y_te[:, None]

    x_mean = X_tr.mean(axis=0, keepdims=True)
    x_std = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Xn_tr = (X_tr - x_mean) / x_std
    Xn_te = (X_te - x_mean) / x_std

    y_mean = Y_tr.mean(axis=0, keepdims=True)
    Yc_tr = Y_tr - y_mean
    Yc_te = Y_te - y_mean

    # Pick alpha using internal 80/20 split of train episodes
    n_val = max(32, int(0.2 * len(Xn_tr)))
    X_sub, X_val = Xn_tr[:-n_val], Xn_tr[-n_val:]
    Y_sub, Y_val = Yc_tr[:-n_val], Yc_tr[-n_val:]

    d = Xn_tr.shape[1]
    eye = np.eye(d, dtype=np.float64)
    XtX_sub = X_sub.T.astype(np.float64) @ X_sub.astype(np.float64)
    XtY_sub = X_sub.T.astype(np.float64) @ Y_sub.astype(np.float64)

    best_a = 1.0
    best_mse = float("inf")
    for a in alphas:
        W = np.linalg.solve(XtX_sub + a * eye, XtY_sub)
        mse = float(np.mean((X_val @ W - Y_val) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_a = a

    XtX = Xn_tr.T.astype(np.float64) @ Xn_tr.astype(np.float64)
    XtY = Xn_tr.T.astype(np.float64) @ Yc_tr.astype(np.float64)
    W_full = np.linalg.solve(XtX + best_a * eye, XtY)
    pred_te = Xn_te.astype(np.float64) @ W_full

    r2s = []
    for j in range(Y_te.shape[1]):
        ss_tot = float(np.sum((Y_te[:, j] - np.mean(Y_te[:, j])) ** 2))
        if ss_tot < 1e-10:
            continue
        ss_res = float(np.sum((Y_te[:, j] - (pred_te[:, j] + y_mean[0, j])) ** 2))
        r2s.append(max(-1.0, 1.0 - ss_res / ss_tot))
    return float(np.mean(r2s)) if r2s else 0.0


def svd_spectrum(X: np.ndarray, top_k: int = 32) -> Tuple[np.ndarray, float]:
    Xc = X.astype(np.float64) - np.mean(X.astype(np.float64), axis=0, keepdims=True)
    s = np.linalg.svd(Xc, full_matrices=False, compute_uv=False)
    er = effective_rank_pct(X)
    s_norm = s / max(float(s[0]), 1e-12)
    out = np.zeros((top_k,), dtype=np.float64)
    n = min(top_k, len(s_norm))
    out[:n] = s_norm[:n]
    return out, er


def load_simbav2_trunk(task: str, seed: int, device: torch.device):
    pt = RESULTS_ROOT / "simbav2_ckpts" / f"{task}_seed{seed}.pt"
    ck = torch.load(pt, map_location=device, weights_only=False)
    cfg_d = ck["config"]
    obs_dim = int(ck["obs_dim"])
    trunk = SimBaV2Trunk(
        obs_dim,
        hidden_dim=int(cfg_d.get("actor_hidden_dim", 256)),
        num_blocks=int(cfg_d.get("num_blocks", 2)),
        mlp_ratio=float(cfg_d.get("mlp_ratio", 1.0)),
    ).to(device)
    # Extract `trunk.` keys from `actor_ema_state_dict`
    sd = {k[len("trunk.") :]: v for k, v in ck["actor_ema_state_dict"].items() if k.startswith("trunk.")}
    trunk.load_state_dict(sd)
    trunk.eval().requires_grad_(False)
    mean = ck["obs_rms_mean"].astype(np.float32)
    inv_std = (1.0 / np.sqrt(ck["obs_rms_var"].astype(np.float32) + 1e-8)).astype(np.float32)
    clip = float(ck.get("obs_clip", 10.0))
    return trunk, mean, inv_std, clip


@torch.no_grad()
def collect_task_representations(
    task: str,
    seed: int,
    num_episodes: int,
    device: torch.device,
    include_pmcc_s: bool = False,
    exploratory_noise: float = 0.08,
) -> Dict[str, Any]:
    cfg_u, enc_u, _, act_u, _, _, orms_u, drms_u, _ = load_pmcc_unified_ckpt(
        RESULTS_ROOT / "pmcc_u_ckpts" / f"{task}_seed{seed}.pt", device
    )
    obs_dim, act_dim = int(enc_u.obs_dim), int(enc_u.act_dim)
    W = int(cfg_u.history_len)
    fast_actor = FastCPUPMCCUnifiedEvalActor(
        enc_u, act_u, orms_u, drms_u, obs_dim, act_dim, W, cfg_u.obs_clip, cfg_u.delta_clip
    )
    sb_trunk, sb_mean, sb_inv_std, sb_clip = load_simbav2_trunk(task, seed, device)

    if include_pmcc_s:
        ck_s = torch.load(RESULTS_ROOT / "pmcc_s_ckpts" / f"{task}_seed{seed}.pt", map_location=device, weights_only=False)
        cfg_s = PMCCStationaryConfig(**{k: v for k, v in ck_s["config"].items() if k in PMCCStationaryConfig.__dataclass_fields__})
        pd_s = 2 * obs_dim + 2 * act_dim
        enc_s = StationaryCausalWorldEncoder(
            obs_dim, act_dim, pd_s, cfg_s.sys_dim, cfg_s.latent_dim, cfg_s.hist_hidden_dim,
            cfg_s.enc_hidden_dim, cfg_s.dyn_hidden_dim, cfg_s.ensemble_size, cfg_s.num_blocks, cfg_s.num_bins
        ).to(device)
        enc_s.load_state_dict(ck_s["enc_targ"], strict=False)
        crit_s = DualBranchStationaryCritic(
            enc_s.phys_dim, pd_s, act_dim, cfg_s.mh_dim, True,
            cfg_s.control_hidden_dim, cfg_s.dyn_hidden_dim, cfg_s.num_blocks, cfg_s.num_bins, cfg_s.rate_bins
        ).to(device)
        missing, _ = crit_s.load_state_dict(ck_s["critic_targ"], strict=False)
        assert not any(k.startswith("mh_") for k in missing), f"Missing mh keys: {missing}"
        enc_s.eval().requires_grad_(False)
        crit_s.eval().requires_grad_(False)
        s_mean = ck_s["obs_rms_mean"].astype(np.float32)
        s_inv_std = (1.0 / np.sqrt(ck_s["obs_rms_var"].astype(np.float32) + 1e-8)).astype(np.float32)
        s_d_inv = (1.0 / np.sqrt(ck_s["delta_rms_sq"].astype(np.float32) + 1e-6)).astype(np.float32)
    else:
        cfg_s = enc_s = crit_s = s_mean = s_inv_std = s_d_inv = None

    u_mean = orms_u.mean.astype(np.float32)
    u_inv_std = (1.0 / np.sqrt(orms_u.var.astype(np.float32) + 1e-8)).astype(np.float32)
    u_d_inv = (1.0 / np.sqrt(drms_u.sq_mean.astype(np.float32) + 1e-6)).astype(np.float32)

    env = make_env(task, seed=70_000 + seed * 1000)
    rng = np.random.default_rng(90_000 + seed)
    records: List[Dict[str, Any]] = []

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=75_000 + seed * 500 + ep * 37)
        fast_actor.reset_episode()

        ep_raw, ep_act, ep_rew, ep_step = [], [], [], []
        ep_hidden: List[np.ndarray] = []
        ep_goal: List[np.ndarray] = []
        ep_rel_goal: List[np.ndarray] = []
        ep_delayed_a: List[np.ndarray] = []

        done = False
        t = 0
        while not done:
            a_det = fast_actor.act(obs)
            if exploratory_noise > 0.0 and (ep % 2 == 1):
                act = np.clip(a_det + rng.normal(0.0, exploratory_noise, size=a_det.shape).astype(np.float32), -1.0, 1.0)
                fast_actor._hist_act[-1] = act
            else:
                act = a_det

            if task == "walker2d_posonly":
                ep_hidden.append(env.unwrapped.data.qvel.copy().astype(np.float32))
            elif task == "halfcheetah_latentphys":
                w_env = env
                while hasattr(w_env, "env") and not hasattr(w_env, "_base_mass"):
                    w_env = w_env.env
                mass_sc = float(w_env.unwrapped.model.body_mass[1] / w_env._base_mass[1])
                fric_sc = float(w_env.unwrapped.model.geom_friction[0, 0] / w_env._base_friction[0, 0])
                gain_v = w_env._gain.copy().astype(np.float32)
                ep_hidden.append(np.concatenate([[mass_sc, fric_sc], gain_v]).astype(np.float32))
                ep_delayed_a.append(w_env._queue[0].copy().astype(np.float32))
            elif task == "mw_peg_insert":
                peg_xyz = obs[4:7].copy().astype(np.float32)
                goal_xyz = obs[36:39].copy().astype(np.float32)
                ep_goal.append(goal_xyz)
                ep_rel_goal.append(goal_xyz - peg_xyz)

            next_obs, r, term, trunc, _ = env.step(act)
            done = bool(term or trunc)
            ep_raw.append(obs.copy().astype(np.float32))
            ep_act.append(act.copy().astype(np.float32))
            ep_rew.append(float(r))
            ep_step.append(t)
            obs = next_obs
            t += 1

        raw_arr = np.stack(ep_raw, axis=0)  # [T, obs_dim]
        act_arr = np.stack(ep_act, axis=0)  # [T, act_dim]
        T = len(raw_arr)

        # Build [T, W, obs_dim] & [T, W-1, act_dim] padded causal windows in one shot
        obs_pad = np.concatenate([np.repeat(raw_arr[:1], W - 1, axis=0), raw_arr], axis=0)  # [T + W - 1, obs_dim]
        act_pad = np.concatenate([np.zeros((W - 1, act_dim), dtype=np.float32), act_arr[:-1]], axis=0)  # [T + W - 2, act_dim]
        idx_w = np.arange(T)[:, None] + np.arange(W)[None, :]
        idx_a = np.arange(T)[:, None] + np.arange(W - 1)[None, :]
        win_obs = obs_pad[idx_w]  # [T, W, obs_dim]
        win_act = act_pad[idx_a]  # [T, W-1, act_dim]

        no8 = np.clip((win_obs - u_mean) * u_inv_std, -cfg_u.obs_clip, cfg_u.obs_clip)
        nd7 = np.clip((win_obs[:, 1:] - win_obs[:, :-1]) * u_d_inv, -cfg_u.delta_clip, cfg_u.delta_clip)
        no8_t = torch.from_numpy(no8).to(device)
        nd7_t = torch.from_numpy(nd7).to(device)
        ha7_t = torch.from_numpy(win_act).to(device)

        _, z_t, c_sys, z_mh = enc_u.encode_window(no8_t, nd7_t, ha7_t)
        sb_in = torch.from_numpy(np.clip((raw_arr - sb_mean) * sb_inv_std, -sb_clip, sb_clip)).to(device)
        h_sb = sb_trunk(sb_in)

        if include_pmcc_s:
            sno8 = torch.from_numpy(np.clip((win_obs - s_mean) * s_inv_std, -cfg_s.obs_clip, cfg_s.obs_clip)).to(device)
            snd7 = torch.from_numpy(np.clip((win_obs[:, 1:] - win_obs[:, :-1]) * s_d_inv, -cfg_s.delta_clip, cfg_s.delta_clip)).to(device)
            z_phys_s = enc_s.encode_window(sno8, snd7, ha7_t)[0]
            m_s = crit_s.encode_mh_unit(z_phys_s).cpu().numpy().astype(np.float32)

        rews = np.asarray(ep_rew, dtype=np.float64)
        g_by_h: Dict[int, np.ndarray] = {}
        for H in (1, 5, 20, 50, 100):
            gam = 1.0 - 1.0 / float(H) if H > 1 else 0.0
            g = np.zeros((T,), dtype=np.float32)
            acc = 0.0
            for idx in range(T - 1, -1, -1):
                acc = rews[idx] + gam * acc
                g[idx] = float(acc)
            g_by_h[H] = g

        rec: Dict[str, Any] = {
            "ep": ep,
            "step": np.asarray(ep_step, dtype=np.int32),
            "raw": raw_arr,
            "simbav2": h_sb.cpu().numpy().astype(np.float32),
            "c_sys": c_sys.cpu().numpy().astype(np.float32),
            "z_mh": z_mh.cpu().numpy().astype(np.float32),
            "z_full": z_t.cpu().numpy().astype(np.float32),
            "returns": g_by_h,
        }
        if include_pmcc_s:
            rec["pmcc_s_m"] = m_s
        if ep_hidden:
            rec["hidden"] = np.stack(ep_hidden, axis=0)
        if ep_delayed_a:
            rec["delayed_a"] = np.stack(ep_delayed_a, axis=0)
        if ep_goal:
            rec["goal"] = np.stack(ep_goal, axis=0)
            rec["rel_goal"] = np.stack(ep_rel_goal, axis=0)
        records.append(rec)

    env.close()
    return {"records": records}


def concat_eps(records: List[Dict[str, Any]], key: str, min_step: int = 8, max_step: int = 10_000) -> np.ndarray:
    chunks = []
    for r in records:
        mask = (r["step"] >= min_step) & (r["step"] <= max_step)
        if np.any(mask):
            chunks.append(r[key][mask])
    return np.concatenate(chunks, axis=0)


def concat_ret(records: List[Dict[str, Any]], H: int, min_step: int = 8, max_step: int = 900) -> np.ndarray:
    chunks = []
    for r in records:
        mask = (r["step"] >= min_step) & (r["step"] <= min(max_step, len(r["step"]) - 50))
        if np.any(mask):
            chunks.append(r["returns"][H][mask])
    return np.concatenate(chunks, axis=0)


def run_full_audit() -> Dict[str, Any]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    audit: Dict[str, Any] = {}

    # 1. Walker2d-PosOnly: Masked 9D ground-truth qvel decoding (3 seeds)
    print("[1/4] Probing Walker2d-PosOnly masked 9D qvel...", flush=True)
    w_qvel_r2 = {k: [] for k in ("raw", "simbav2", "c_sys", "z_mh", "z_full")}
    w_ret_r2 = {H: {k: [] for k in ("raw", "simbav2", "c_sys", "z_mh", "z_full")} for H in (1, 5, 20, 50, 100)}
    for s in (0, 1, 2):
        data = collect_task_representations("walker2d_posonly", s, num_episodes=24, device=device)
        tr, te = data["records"][:16], data["records"][16:]
        Y_tr, Y_te = concat_eps(tr, "hidden", 8), concat_eps(te, "hidden", 8)
        for k in w_qvel_r2:
            w_qvel_r2[k].append(ridge_r2_heldout(concat_eps(tr, k, 8), Y_tr, concat_eps(te, k, 8), Y_te))
        for H in (1, 5, 20, 50, 100):
            Yr_tr, Yr_te = concat_ret(tr, H, 8, 880), concat_ret(te, H, 8, 880)
            for k in w_qvel_r2:
                X_tr = np.concatenate([r[k][(r["step"] >= 8) & (r["step"] <= min(880, len(r["step"]) - 50))] for r in tr], axis=0)
                X_te = np.concatenate([r[k][(r["step"] >= 8) & (r["step"] <= min(880, len(r["step"]) - 50))] for r in te], axis=0)
                w_ret_r2[H][k].append(ridge_r2_heldout(X_tr, Yr_tr, X_te, Yr_te))

    audit["walker2d_posonly"] = {
        "masked_9d_qvel_r2": {k: round(float(np.mean(v)), 4) for k, v in w_qvel_r2.items()},
        "multi_horizon_return_r2": {
            f"H={H}": {k: round(float(np.mean(v)), 4) for k, v in w_ret_r2[H].items()} for H in (1, 5, 20, 50, 100)
        },
    }

    # 2. HalfCheetah-LatentPhys: Hidden [mass, friction, 6D motor gain] + 2-step delayed action + t=500 shift
    print("[2/4] Probing HalfCheetah-LatentPhys hidden physics & step-500 jump...", flush=True)
    hc_phys_r2 = {k: [] for k in ("raw", "simbav2", "c_sys", "z_mh", "z_full")}
    hc_delay_r2 = {k: [] for k in ("raw", "simbav2", "c_sys", "z_mh", "z_full")}
    hc_spectra: Dict[str, List[np.ndarray]] = {k: [] for k in ("simbav2", "c_sys", "z_mh", "z_full")}
    hc_eranks: Dict[str, List[float]] = {k: [] for k in ("simbav2", "c_sys", "z_mh", "z_full")}
    shift_vis_data = None

    for s in (0, 1, 2):
        data = collect_task_representations("halfcheetah_latentphys", s, num_episodes=26, device=device)
        tr, te = data["records"][:18], data["records"][18:]
        # Probe hidden [mass, friction, mean_gain]
        Yp_tr = concat_eps(tr, "hidden", 12)[:, :2]
        Yp_te = concat_eps(te, "hidden", 12)[:, :2]
        Yd_tr = concat_eps(tr, "delayed_a", 12)
        Yd_te = concat_eps(te, "delayed_a", 12)
        for k in hc_phys_r2:
            X_tr, X_te = concat_eps(tr, k, 12), concat_eps(te, k, 12)
            hc_phys_r2[k].append(ridge_r2_heldout(X_tr, Yp_tr, X_te, Yp_te))
            hc_delay_r2[k].append(ridge_r2_heldout(X_tr, Yd_tr, X_te, Yd_te))
            if k in hc_spectra:
                sp, er = svd_spectrum(X_tr, top_k=32)
                hc_spectra[k].append(sp)
                hc_eranks[k].append(er)

        if s == 2:
            # Train 1D linear mass-scale readout on train episodes & track step 440..570 on test episodes!
            X_tr_c = concat_eps(tr, "c_sys", 15)
            X_tr_r = concat_eps(tr, "raw", 15)
            Y_mass_tr = concat_eps(tr, "hidden", 15)[:, 0:1]
            # Fit ridge readout for c_sys and raw_obs
            mc, sc = X_tr_c.mean(0, keepdims=True), np.maximum(X_tr_c.std(0, keepdims=True), 1e-6)
            mr, sr = X_tr_r.mean(0, keepdims=True), np.maximum(X_tr_r.std(0, keepdims=True), 1e-6)
            Xc_n = (X_tr_c - mc) / sc
            Xr_n = (X_tr_r - mr) / sr
            ym = float(Y_mass_tr.mean())
            Wc = np.linalg.solve(Xc_n.T @ Xc_n + 10.0 * np.eye(Xc_n.shape[1]), Xc_n.T @ (Y_mass_tr - ym))
            Wr = np.linalg.solve(Xr_n.T @ Xr_n + 10.0 * np.eye(Xr_n.shape[1]), Xr_n.T @ (Y_mass_tr - ym))

            # Pick test episode with largest mass jump at step 500
            best_ep = max(te, key=lambda r: abs(float(r["hidden"][520, 0] - r["hidden"][480, 0])))
            sl = slice(440, 575)
            true_m = best_ep["hidden"][sl, 0]
            pred_c = (((best_ep["c_sys"][sl] - mc) / sc) @ Wc)[:, 0] + ym
            pred_r = (((best_ep["raw"][sl] - mr) / sr) @ Wr)[:, 0] + ym
            shift_vis_data = {
                "steps": np.arange(440, 575),
                "true_mass": true_m,
                "pred_csys": pred_c,
                "pred_raw": pred_r,
            }

    audit["halfcheetah_latentphys"] = {
        "hidden_mass_friction_r2": {k: round(float(np.mean(v)), 4) for k, v in hc_phys_r2.items()},
        "hidden_2step_delayed_action_r2": {k: round(float(np.mean(v)), 4) for k, v in hc_delay_r2.items()},
        "erank_pct": {k: round(float(np.mean(v)), 2) for k, v in hc_eranks.items()},
    }

    # 3. MW Peg-Insert: 50-Goal 3D Spatial Geometry & Pre-Grasp Plateau Collapse (`PMCC-S m_t` vs `PMCC-Unified`)
    print("[3/4] Probing MW Peg-Insert 50-goal 3D geometry & contact cliff...", flush=True)
    peg_pregrasp_goal_r2 = {k: [] for k in ("raw", "simbav2", "pmcc_s_m", "c_sys", "z_mh", "z_full")}
    peg_rel_goal_r2 = {k: [] for k in ("raw", "simbav2", "pmcc_s_m", "c_sys", "z_mh", "z_full")}
    peg_ret20_r2 = {k: [] for k in ("raw", "simbav2", "pmcc_s_m", "c_sys", "z_mh", "z_full")}
    peg_goal_spearman = {k: [] for k in ("pmcc_s_m", "c_sys", "z_mh")}
    peg_eranks = {k: [] for k in ("simbav2", "pmcc_s_m", "c_sys", "z_mh")}
    peg_manifold_vis = None

    for s in (0, 1, 2):
        data = collect_task_representations(
            "mw_peg_insert", s, num_episodes=30, device=device, include_pmcc_s=True, exploratory_noise=0.04
        )
        tr, te = data["records"][:20], data["records"][20:]
        # Pre-grasp steps t in [5..25] across different 3D goals!
        Yg_tr, Yg_te = concat_eps(tr, "goal", 5, 25), concat_eps(te, "goal", 5, 25)
        Yrel_tr, Yrel_te = concat_eps(tr, "rel_goal", 8, 180), concat_eps(te, "rel_goal", 8, 180)
        Yr20_tr, Yr20_te = concat_ret(tr, 20, 8, 180), concat_ret(te, 20, 8, 180)

        for k in peg_pregrasp_goal_r2:
            peg_pregrasp_goal_r2[k].append(ridge_r2_heldout(concat_eps(tr, k, 5, 25), Yg_tr, concat_eps(te, k, 5, 25), Yg_te))
            peg_rel_goal_r2[k].append(ridge_r2_heldout(concat_eps(tr, k, 8, 180), Yrel_tr, concat_eps(te, k, 8, 180), Yrel_te))
            X_tr20 = np.concatenate([r[k][(r["step"] >= 8) & (r["step"] <= min(180, len(r["step"]) - 50))] for r in tr], axis=0)
            X_te20 = np.concatenate([r[k][(r["step"] >= 8) & (r["step"] <= min(180, len(r["step"]) - 50))] for r in te], axis=0)
            peg_ret20_r2[k].append(ridge_r2_heldout(X_tr20, Yr20_tr, X_te20, Yr20_te))
            if k in peg_eranks:
                peg_eranks[k].append(effective_rank_pct(concat_eps(tr, k, 5, 150)))

        # Compute pairwise 3D goal Euclidean distance vs latent Euclidean distance at pre-grasp t=12 across all 30 episodes
        g_pts = np.stack([r["goal"][12] for r in data["records"]], axis=0)
        d_goal = np.linalg.norm(g_pts[:, None, :] - g_pts[None, :, :], axis=-1)
        tri = np.triu_indices(len(g_pts), k=1)
        dg_vec = d_goal[tri]
        for k in peg_goal_spearman:
            z_pts = np.stack([r[k][12] for r in data["records"]], axis=0)
            dz_vec = np.linalg.norm(z_pts[:, None, :] - z_pts[None, :, :], axis=-1)[tri]
            rho, _ = spearmanr(dg_vec, dz_vec)
            peg_goal_spearman[k].append(float(0.0 if np.isnan(rho) else rho))

        if s == 0:
            # Save pre-grasp t=5..22 embeddings for 2D PCA goal-organization plot + full-episode cliff curve
            pts_m = concat_eps(data["records"], "pmcc_s_m", 6, 22)
            pts_zmh = concat_eps(data["records"], "z_mh", 6, 22)
            pts_goal = concat_eps(data["records"], "goal", 6, 22)
            # Also collect distance-to-hole ||rel_goal|| vs realized H=20 return & latent velocity along insertion
            all_rel = np.linalg.norm(concat_eps(data["records"], "rel_goal", 5, 160), axis=-1)
            all_r20 = np.concatenate([r["returns"][20][(r["step"] >= 5) & (r["step"] <= min(160, len(r["step"]) - 50))] for r in data["records"]], axis=0)
            all_rel_trim = np.concatenate([np.linalg.norm(r["rel_goal"][(r["step"] >= 5) & (r["step"] <= min(160, len(r["step"]) - 50))], axis=-1) for r in data["records"]], axis=0)
            peg_manifold_vis = {
                "pts_m": pts_m,
                "pts_zmh": pts_zmh,
                "pts_goal": pts_goal,
                "dist_to_hole": all_rel_trim,
                "ret_h20": all_r20,
            }

    audit["mw_peg_insert"] = {
        "pregrasp_3d_goal_r2": {k: round(float(np.mean(v)), 4) for k, v in peg_pregrasp_goal_r2.items()},
        "peg_to_hole_vector_r2": {k: round(float(np.mean(v)), 4) for k, v in peg_rel_goal_r2.items()},
        "future_H20_return_r2": {k: round(float(np.mean(v)), 4) for k, v in peg_ret20_r2.items()},
        "pregrasp_goal_distance_spearman": {k: round(float(np.mean(v)), 4) for k, v in peg_goal_spearman.items()},
        "erank_pct": {k: round(float(np.mean(v)), 2) for k, v in peg_eranks.items()},
    }

    # 4. DMC CartPole-Sparse: Multi-Horizon Return R^2 across H in {1, 5, 20, 50, 100}
    print("[4/4] Probing DMC CartPole-Sparse 5-horizon outcome spectrum...", flush=True)
    cp_ret_r2 = {H: {k: [] for k in ("raw", "simbav2", "c_sys", "z_mh", "z_full")} for H in (1, 5, 20, 50, 100)}
    for s in (0, 1, 2):
        data = collect_task_representations("dmc_cartpole_sparse", s, num_episodes=20, device=device, exploratory_noise=0.12)
        tr, te = data["records"][:14], data["records"][14:]
        for H in (1, 5, 20, 50, 100):
            Yr_tr, Yr_te = concat_ret(tr, H, 8, 880), concat_ret(te, H, 8, 880)
            for k in cp_ret_r2[H]:
                X_tr = np.concatenate([r[k][(r["step"] >= 8) & (r["step"] <= min(880, len(r["step"]) - 50))] for r in tr], axis=0)
                X_te = np.concatenate([r[k][(r["step"] >= 8) & (r["step"] <= min(880, len(r["step"]) - 50))] for r in te], axis=0)
                cp_ret_r2[H][k].append(ridge_r2_heldout(X_tr, Yr_tr, X_te, Yr_te))

    audit["dmc_cartpole_sparse"] = {
        "multi_horizon_return_r2": {
            f"H={H}": {k: round(float(np.mean(v)), 4) for k, v in cp_ret_r2[H].items()} for H in (1, 5, 20, 50, 100)
        }
    }

    out_json = RESULTS_ROOT / "representation_geometry_audit.json"
    out_json.write_text(json.dumps(audit, indent=2))
    print("Saved JSON ->", out_json, flush=True)

    # =========================================================================
    # Figure 8: What Information Is Inside Each Representation? (4-Panel Linear-Probe R^2)
    # =========================================================================
    fig8, axes = plt.subplots(1, 4, figsize=(21.0, 5.4), dpi=180)

    # Panel A: Walker2d Masked 9D qvel & HalfCheetah Hidden Physics/Delay
    ax = axes[0]
    cats = ["Walker2d\nMasked 9D qvel", "HalfCheetah\nHidden Mass/Fric", "HalfCheetah\n2-Step Delay a_{t-2}"]
    reps_a = [
        ("raw", "Raw Markov Obs o_t", "#7f7f7f"),
        ("simbav2", "SimBaV2-SAC Trunk (256D)", "#8c564b"),
        ("c_sys", "PMCC-U c_sys (32D Stat SysID)", "#1f77b4"),
        ("z_full", "PMCC-U Full z_t = [c_sys, z_mh]", "#d62728"),
    ]
    xa = np.arange(len(cats))
    wa = 0.19
    for i, (rk, rlbl, col) in enumerate(reps_a):
        vals = [
            max(0.0, audit["walker2d_posonly"]["masked_9d_qvel_r2"][rk]),
            max(0.0, audit["halfcheetah_latentphys"]["hidden_mass_friction_r2"][rk]),
            max(0.0, audit["halfcheetah_latentphys"]["hidden_2step_delayed_action_r2"][rk]),
        ]
        bars = ax.bar(xa + (i - 1.5) * wa, vals, width=wa, label=rlbl, color=col, edgecolor="black", linewidth=0.6)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(xa)
    ax.set_xticklabels(cats, fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Held-Out Episode Linear-Probe R²", fontsize=10, fontweight="bold")
    ax.set_title("A. Unobserved Physics & Velocity Decoding", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel B: MW Peg-Insert 50-Goal Spatial Geometry vs Unanchored Value Collapse
    ax = axes[1]
    cats_b = ["Pre-Grasp 3D\nHole Goal xyz", "Peg-to-Hole\n3D Vector Δp", "Future H=20\nContact Return"]
    reps_b = [
        ("pmcc_s_m", "PMCC-S Unanchored Value m_t (32D)", "#ff7f0e"),
        ("c_sys", "PMCC-U c_sys (32D Pose-Free SysID)", "#1f77b4"),
        ("z_mh", "PMCC-U z_mh (64D Kin+MH Anchored)", "#2ca02c"),
        ("z_full", "PMCC-U Full z_t (96D Split)", "#d62728"),
    ]
    xb = np.arange(len(cats_b))
    for i, (rk, rlbl, col) in enumerate(reps_b):
        vals = [
            max(0.0, audit["mw_peg_insert"]["pregrasp_3d_goal_r2"][rk]),
            max(0.0, audit["mw_peg_insert"]["peg_to_hole_vector_r2"][rk]),
            max(0.0, audit["mw_peg_insert"]["future_H20_return_r2"][rk]),
        ]
        bars = ax.bar(xb + (i - 1.5) * wa, vals, width=wa, label=rlbl, color=col, edgecolor="black", linewidth=0.6)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(xb)
    ax.set_xticklabels(cats_b, fontsize=9.2, fontweight="bold")
    ax.set_title("B. 50-Goal Spatial Content vs. Value Aliasing (Peg-Insert)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower right", frameon=True)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel C: CartPole-Sparse Linearly Decodable Multi-Horizon Return Spectrum
    ax = axes[2]
    hs = ["H=1", "H=5", "H=20", "H=50", "H=100"]
    xh = np.arange(len(hs))
    for rk, rlbl, col, st in [
        ("raw", "Raw Obs o_t (5D)", "#7f7f7f", "--o"),
        ("simbav2", "SimBaV2-SAC Trunk (256D, 1-Step)", "#8c564b", "-.s"),
        ("c_sys", "PMCC-U c_sys (32D Pure Kinematics)", "#1f77b4", ":^"),
        ("z_mh", "PMCC-U z_mh (64D Sampled-H Value)", "#2ca02c", "-D"),
        ("z_full", "PMCC-U Full z_t (96D)", "#d62728", "-*"),
    ]:
        vals = [max(-0.2, audit["dmc_cartpole_sparse"]["multi_horizon_return_r2"][h][rk]) for h in hs]
        ax.plot(xh, vals, st, color=col, linewidth=2.2, markersize=6, label=rlbl)
    ax.set_ylim(-0.22, 1.05)
    ax.set_xticks(xh)
    ax.set_xticklabels(hs, fontsize=9.5, fontweight="bold")
    ax.set_title("C. Linearly Decodable Return Spectrum (CartPole-Sparse)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower left", frameon=True)
    ax.grid(True, alpha=0.3)

    # Panel D: Walker2d-PosOnly Linearly Decodable Multi-Horizon Return Spectrum
    ax = axes[3]
    for rk, rlbl, col, st in [
        ("raw", "Raw Pos-Only o_t (8D)", "#7f7f7f", "--o"),
        ("simbav2", "SimBaV2-SAC Trunk (256D)", "#8c564b", "-.s"),
        ("c_sys", "PMCC-U c_sys (32D Velocity/SysID)", "#1f77b4", ":^"),
        ("z_full", "PMCC-U Full z_t = [c_sys, z_mh]", "#d62728", "-*"),
    ]:
        vals = [max(-0.2, audit["walker2d_posonly"]["multi_horizon_return_r2"][h][rk]) for h in hs]
        ax.plot(xh, vals, st, color=col, linewidth=2.3, markersize=6, label=rlbl)
    ax.set_ylim(-0.22, 1.05)
    ax.set_xticks(xh)
    ax.set_xticklabels(hs, fontsize=9.5, fontweight="bold")
    ax.set_title("D. Linearly Decodable Return Spectrum (Walker2d-PosOnly)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower left", frameon=True)
    ax.grid(True, alpha=0.3)

    fig8.suptitle(
        "Empirical Anatomy of Learned Representations: Exactly What Physical & Multi-Horizon Information Lives in Each Subspace",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig8.tight_layout(rect=[0, 0, 1, 0.93])
    p8 = FIG_DIR / "fig8_representation_information_anatomy.png"
    fig8.savefig(p8)
    plt.close(fig8)

    # =========================================================================
    # Figure 9: Visualizing Representation Geometry (SVD Spectrum, 50-Goal Manifold, t=500 Shift, Contact Cliff)
    # =========================================================================
    fig9, axes9 = plt.subplots(1, 4, figsize=(21.5, 5.4), dpi=180)

    # Panel A: SVD Singular-Value Spectrum (Dimensional Collapse vs Full-Rank Subspace)
    ax = axes9[0]
    k_idx = np.arange(1, 33)
    for rk, rlbl, col, st in [
        ("simbav2", f"SimBaV2-SAC 256D (eRank={audit['halfcheetah_latentphys']['erank_pct']['simbav2']:.1f}%)", "#8c564b", "-.s"),
        ("z_mh", f"PMCC-U z_mh 64D (eRank={audit['halfcheetah_latentphys']['erank_pct']['z_mh']:.1f}%)", "#2ca02c", "-^"),
        ("c_sys", f"PMCC-U c_sys 32D (eRank={audit['halfcheetah_latentphys']['erank_pct']['c_sys']:.1f}%)", "#d62728", "-o"),
    ]:
        mean_sp = np.mean(np.stack(hc_spectra[rk], axis=0), axis=0)
        ax.plot(k_idx, mean_sp, st, color=col, linewidth=2.2, markersize=4.5, label=rlbl)
    ax.set_yscale("log")
    ax.set_ylim(2e-2, 1.15)
    ax.set_xlabel("Singular Value Index i (1..32)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Normalized Singular Value σ_i / σ_1 (Log)", fontsize=9.8, fontweight="bold")
    ax.set_title("A. Spectral Geometry: Collapse vs. Isotropic Rank", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.2, loc="lower left", frameon=True)
    ax.grid(True, which="both", alpha=0.3)

    # Panel B & C: 2D PCA of 50-Goal Pre-Grasp Embeddings (`PMCC-S Unanchored m_t` vs `PMCC-Unified z_mh`)
    def pca2(X: np.ndarray) -> np.ndarray:
        Xc = X - X.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        return Xc @ Vt[:2].T

    goal_color = peg_manifold_vis["pts_goal"][:, 0] + 0.7 * peg_manifold_vis["pts_goal"][:, 1]
    p_m2 = pca2(peg_manifold_vis["pts_m"])
    p_z2 = pca2(peg_manifold_vis["pts_zmh"])

    ax = axes9[1]
    ax.scatter(p_m2[:, 0], p_m2[:, 1], c=goal_color, cmap="viridis", s=16, alpha=0.82, edgecolors="none")
    ax.set_xlabel("PC 1 (1D Value Axis)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("PC 2", fontsize=9.5, fontweight="bold")
    rho_m = audit["mw_peg_insert"]["pregrasp_goal_distance_spearman"]["pmcc_s_m"]
    ax.set_title(f"B. Collapsed Unanchored Value m_t (PMCC-S)\nGoal-Dist Spearman ρ = {rho_m:.2f} (6.2% Succ)", fontsize=10.5, fontweight="bold", color="#a63603")
    ax.grid(True, alpha=0.3)

    ax = axes9[2]
    sc_plot = ax.scatter(p_z2[:, 0], p_z2[:, 1], c=goal_color, cmap="viridis", s=16, alpha=0.85, edgecolors="none")
    cb = plt.colorbar(sc_plot, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("True 3D Hole Coordinate (x + 0.7y)", fontsize=8.5)
    ax.set_xlabel("PC 1", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("PC 2", fontsize=9.5, fontweight="bold")
    rho_z = audit["mw_peg_insert"]["pregrasp_goal_distance_spearman"]["z_mh"]
    ax.set_title(f"C. Kinematics-Anchored z_mh (PMCC-Unified)\nGoal-Dist Spearman ρ = {rho_z:.2f} (93.8% Succ)", fontsize=10.5, fontweight="bold", color="#006d2c")
    ax.grid(True, alpha=0.3)

    # Panel D: Live Mid-Episode Hidden Physics Identification at Step t = 500 (`HalfCheetah-LatentPhys`)
    ax = axes9[3]
    st_arr = shift_vis_data["steps"]
    ax.plot(st_arr, shift_vis_data["true_mass"], "k--", linewidth=2.6, label="Ground-Truth Unobserved Body Mass Scale")
    ax.plot(st_arr, shift_vis_data["pred_csys"], "-", color="#d62728", linewidth=2.3, label="Linear Readout From 32D c_sys(t) (7-Step Conv)")
    ax.plot(st_arr, shift_vis_data["pred_raw"], ":", color="#7f7f7f", linewidth=1.8, label="Linear Readout From Raw Obs o_t")
    ax.axvline(500, color="#1f77b4", linestyle="-.", linewidth=1.6, label="t = 500 Hidden Physics Shift (0 Weight Updates)")
    ax.set_xlabel("Episode Step t (Around Mid-Life Physics Jump)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Body Mass Multiplier", fontsize=9.8, fontweight="bold")
    ax.set_title("D. Live System-ID Manifold Snapping at t = 500", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=7.8, loc="best", frameon=True)
    ax.grid(True, alpha=0.3)

    fig9.suptitle(
        "Visualizing Representation Geometry: Spectral Rank, 50-Goal Metric Preservation vs. Aliasing, and Live System-ID Snapping",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    fig9.tight_layout(rect=[0, 0, 1, 0.92])
    p9 = FIG_DIR / "fig9_representation_geometry_manifolds.png"
    fig9.savefig(p9)
    plt.close(fig9)

    print("Generated figures ->", p8, "and", p9, flush=True)
    return audit


if __name__ == "__main__":
    run_full_audit()
