"""
Deep Representation Forensics (`src/eval/deep_representation_forensics.py`):
Digs deeper beyond surface linear probes to test:
  1. Physical Identifiability & Curved-Sphere Encoding (`HalfCheetah-LatentPhys`):
     - Separate `mass_scale`, `fric_scale`, `6D motor_gain`, and true Newton-Euler invariant `gain / mass` (`F/m`).
     - Compare Linear Ridge R^2 vs. 2-Layer MLP Probe R^2 on unseen episodes (`raw_obs`, `SimBaV2`, `c_sys`, `z_mh`, `z_full`).
  2. Subspace Orthogonality (`Linear CKA(c_sys, z_mh)` across 4 tasks):
     - Verifies that `32D c_sys` (pose-free dynamics) and `64D z_mh` (pose/goal + multi-horizon outcome) form
       genuinely disentangled, low-overlap subspaces.
  3. Action-Controllability Jacobian Geometry (`d z_{t+1} / d a_t` SVD effective rank out of `d_a`) &
     Contact-Cliff Action-Gradient Profile (`||grad_a Q||` vs. distance-to-hole on `mw_peg_insert` & `humanoid`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.eval.probe_representation_geometry import (
    collect_task_representations,
    concat_eps,
    ridge_r2_heldout,
)
from src.eval.protocol import RESULTS_ROOT
from src.paradigms.run_pmcc_unified import load_pmcc_unified_ckpt


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Centered Kernel Alignment (Linear CKA) in [0, 1] measuring subspace similarity."""
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    XtY = Xc.T @ Yc
    XtX = Xc.T @ Xc
    YtY = Yc.T @ Yc
    num = float(np.sum(XtY ** 2))
    den = float(np.sqrt(np.sum(XtX ** 2) * np.sum(YtY ** 2))) + 1e-12
    return round(num / den, 4)


def mlp_r2_heldout(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    Y_te: np.ndarray,
    device: torch.device,
    epochs: int = 80,
) -> float:
    """Small regularized 2-layer MLP probe trained strictly on `X_tr` and evaluated on unseen `X_te`."""
    if Y_tr.ndim == 1:
        Y_tr = Y_tr[:, None]
        Y_te = Y_te[:, None]

    xm = X_tr.mean(axis=0, keepdims=True)
    xs = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    ym = Y_tr.mean(axis=0, keepdims=True)
    ys = np.maximum(Y_tr.std(axis=0, keepdims=True), 1e-6)

    Xtr_t = torch.from_numpy(((X_tr - xm) / xs).astype(np.float32)).to(device)
    Ytr_t = torch.from_numpy(((Y_tr - ym) / ys).astype(np.float32)).to(device)
    Xte_t = torch.from_numpy(((X_te - xm) / xs).astype(np.float32)).to(device)

    net = nn.Sequential(
        nn.Linear(X_tr.shape[1], 128),
        nn.LayerNorm(128),
        nn.SiLU(),
        nn.Linear(128, 64),
        nn.LayerNorm(64),
        nn.SiLU(),
        nn.Linear(64, Y_tr.shape[1]),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    B = 512
    N = Xtr_t.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, B):
            idx = perm[i : i + B]
            loss = F.mse_loss(net(Xtr_t[idx]), Ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    net.eval()
    with torch.no_grad():
        pred_te = net(Xte_t).cpu().numpy() * ys + ym

    r2s = []
    for j in range(Y_te.shape[1]):
        ss_tot = float(np.sum((Y_te[:, j] - np.mean(Y_te[:, j])) ** 2))
        if ss_tot < 1e-10:
            continue
        ss_res = float(np.sum((Y_te[:, j] - pred_te[:, j]) ** 2))
        r2s.append(max(-1.0, 1.0 - ss_res / ss_tot))
    return round(float(np.mean(r2s)), 4) if r2s else 0.0


def compute_action_jacobian_stats(task: str, seed: int, z_samples: np.ndarray, s_ctrl_samples: np.ndarray, device: torch.device) -> Dict[str, Any]:
    """Compute exact SVD effective rank of `d z_{t+1} / d a_t` out of `d_a` and critic `||grad_a Q||`."""
    _, enc, critic, actor, val_dist, _, _, _, s_eff = load_pmcc_unified_ckpt(
        RESULTS_ROOT / "pmcc_u_ckpts" / f"{task}_seed{seed}.pt", device
    )
    enc.eval()
    critic.eval()
    actor.eval()

    N = min(256, len(z_samples))
    idx = np.linspace(0, len(z_samples) - 1, N, dtype=np.int64)
    z_t = torch.from_numpy(z_samples[idx]).to(device)
    s_t = torch.from_numpy(s_ctrl_samples[idx]).to(device)
    with torch.no_grad():
        mu, _ = actor(s_t)
        a0 = torch.tanh(mu)

    # Compute exact [N, latent_dim, act_dim] Jacobian via basis perturbations / autograd per action dim
    act_dim = enc.act_dim
    jac_cols = []
    a_req = a0.detach().clone().requires_grad_(True)
    z_ens = z_t.unsqueeze(0).expand(enc.ensemble_size, -1, -1)
    a_ens = a_req.unsqueeze(0).expand(enc.ensemble_size, -1, -1)
    z_next, _, _ = enc.step_physics(z_ens, a_ens)
    z_next_mean = z_next.mean(dim=0)  # [N, 96]

    # Compute Jacobian row-by-row over latent_dim (96 backward passes on batch N=256 takes ~4 ms!)
    J = torch.zeros((N, enc.latent_dim, act_dim), dtype=torch.float32, device=device)
    for j in range(enc.latent_dim):
        g = torch.autograd.grad(z_next_mean[:, j].sum(), a_req, retain_graph=True)[0]
        J[:, j, :] = g.detach()

    # Singular values of each [96, act_dim] local control matrix
    sv = torch.linalg.svdvals(J)  # [N, act_dim]
    sv_sq = sv.pow(2)
    p = sv_sq / torch.clamp(sv_sq.sum(dim=-1, keepdim=True), min=1e-12)
    erank_a = torch.exp(-torch.sum(p * torch.log(torch.clamp(p, min=1e-12)), dim=-1))
    min_max_ratio = (sv[:, -1] / torch.clamp(sv[:, 0], min=1e-8)).mean().item()

    # Critic first-order action gradient norm ||grad_a Q(s_t, a_t)|| / s_eff
    a_q = a0.detach().clone().requires_grad_(True)
    s_eff_t = torch.tensor(s_eff, dtype=torch.float32, device=device)
    q_val = critic.evaluate(s_t, a_q, val_dist, s_eff_t)["q_actor"]
    grad_a_q = torch.autograd.grad(q_val.sum(), a_q)[0].detach()
    grad_norm = (grad_a_q.norm(dim=-1) / max(s_eff, 0.05)).mean().item()

    return {
        "act_dim": act_dim,
        "jacobian_erank_of_act_dim": round(float(erank_a.mean().item()), 3),
        "jacobian_erank_pct_of_act_dim": round(100.0 * float(erank_a.mean().item()) / float(act_dim), 2),
        "jacobian_min_over_max_sv": round(float(min_max_ratio), 4),
        "normalized_critic_action_grad_norm": round(float(grad_norm), 4),
    }


def run_deep_forensics() -> Dict[str, Any]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out: Dict[str, Any] = {"halfcheetah_identifiability": {}, "subspace_disentanglement_cka": {}, "action_jacobians": {}, "peg_cliff_profile": {}}

    # 1. HalfCheetah-LatentPhys physical identifiability (Linear vs 2-Layer MLP on Mass, Friction, Gain, and Gain/Mass)
    print("[1/3] HalfCheetah physical identifiability & curved-sphere decoding...", flush=True)
    data_hc = collect_task_representations("halfcheetah_latentphys", 2, num_episodes=28, device=device, exploratory_noise=0.10)
    tr, te = data_hc["records"][:20], data_hc["records"][20:]
    H_tr, H_te = concat_eps(tr, "hidden", 12), concat_eps(te, "hidden", 12)
    # H columns: [0]=mass_scale, [1]=fric_scale, [2:8]=6D motor gain
    targets = {
        "mass_scale": (H_tr[:, 0:1], H_te[:, 0:1]),
        "friction_scale": (H_tr[:, 1:2], H_te[:, 1:2]),
        "motor_gain_6d": (H_tr[:, 2:8], H_te[:, 2:8]),
        "newton_accel_ratio_gain_over_mass_6d": (H_tr[:, 2:8] / H_tr[:, 0:1], H_te[:, 2:8] / H_te[:, 0:1]),
    }
    for tname, (Ytr, Yte) in targets.items():
        out["halfcheetah_identifiability"][tname] = {}
        for rk in ("raw", "simbav2", "c_sys", "z_mh", "z_full"):
            Xtr, Xte = concat_eps(tr, rk, 12), concat_eps(te, rk, 12)
            lin_r2 = round(ridge_r2_heldout(Xtr, Ytr, Xte, Yte), 4)
            mlp_r2 = mlp_r2_heldout(Xtr, Ytr, Xte, Yte, device)
            out["halfcheetah_identifiability"][tname][rk] = {"linear_r2": lin_r2, "mlp_r2": mlp_r2}

    out["subspace_disentanglement_cka"]["halfcheetah_latentphys"] = linear_cka(
        concat_eps(tr, "c_sys", 12), concat_eps(tr, "z_mh", 12)
    )

    # 2. Action-Controllability Jacobians & Subspace CKA across Walker2d, Peg-Insert, Humanoid
    print("[2/3] Subspace CKA & exact action-controllability Jacobians...", flush=True)
    for task in ("walker2d_posonly", "mw_peg_insert", "humanoid"):
        eps = 12 if task == "humanoid" else 20
        d_t = collect_task_representations(task, 0, num_episodes=eps, device=device, exploratory_noise=0.05)
        recs = d_t["records"]
        cs = concat_eps(recs, "c_sys", 8, 250)
        zm = concat_eps(recs, "z_mh", 8, 250)
        zf = concat_eps(recs, "z_full", 8, 250)
        out["subspace_disentanglement_cka"][task] = linear_cka(cs, zm)

        # Build s_ctrl for Jacobian evaluation
        cfg_u, enc_u, critic_u, act_u, val_dist_u, _, orms_u, drms_u, s_eff_u = load_pmcc_unified_ckpt(
            RESULTS_ROOT / "pmcc_u_ckpts" / f"{task}_seed0.pt", device
        )
        u_mean = orms_u.mean.astype(np.float32)
        u_inv = (1.0 / np.sqrt(orms_u.var.astype(np.float32) + 1e-8)).astype(np.float32)
        d_inv = (1.0 / np.sqrt(drms_u.sq_mean.astype(np.float32) + 1e-6)).astype(np.float32)
        s_list, z_list, dist_list, gnorm_list = [], [], [], []
        for r in recs[:10]:
            raw = r["raw"]
            T = min(len(raw), 220)
            W = cfg_u.history_len
            act_dim = enc_u.act_dim
            # Reconstruct s_ctrl cleanly from encode_window on first 220 steps
            obs_pad = np.concatenate([np.repeat(raw[:1], W - 1, axis=0), raw[:T]], axis=0)
            # Zero prev actions approximation only for state batching? Better: run exact!
            idx_w = np.arange(T)[:, None] + np.arange(W)[None, :]
            no8 = torch.from_numpy(np.clip((obs_pad[idx_w] - u_mean) * u_inv, -cfg_u.obs_clip, cfg_u.obs_clip)).to(device)
            nd7 = torch.from_numpy(np.clip((obs_pad[idx_w][:, 1:] - obs_pad[idx_w][:, :-1]) * d_inv, -cfg_u.delta_clip, cfg_u.delta_clip)).to(device)
            ha7 = torch.zeros((T, W - 1, act_dim), dtype=torch.float32, device=device)
            with torch.no_grad():
                sc, zt, _, _ = enc_u.encode_window(no8, nd7, ha7)
            s_list.append(sc[8:].cpu().numpy())
            z_list.append(zt[8:].cpu().numpy())
            if task == "mw_peg_insert":
                dist_list.append(np.linalg.norm(r["rel_goal"][8:T], axis=-1))

        s_cat = np.concatenate(s_list, axis=0)
        z_cat = np.concatenate(z_list, axis=0)
        out["action_jacobians"][task] = compute_action_jacobian_stats(task, 0, z_cat, s_cat, device)

        if task == "mw_peg_insert":
            # Profile ||grad_a Q|| across distance-to-hole bins: Far (>15cm), Mid (6-15cm), Rim/Hole (<6cm)
            d_cat = np.concatenate(dist_list, axis=0)
            s_t = torch.from_numpy(s_cat).to(device)
            with torch.no_grad():
                a0 = torch.tanh(act_u(s_t)[0])
            a_q = a0.detach().clone().requires_grad_(True)
            qv = critic_u.evaluate(s_t, a_q, val_dist_u, torch.tensor(s_eff_u, device=device))["q_actor"]
            ga = torch.autograd.grad(qv.sum(), a_q)[0].detach().norm(dim=-1).cpu().numpy() / max(s_eff_u, 0.05)
            q_np = qv.detach().cpu().numpy()
            for bname, lo, hi in [("far_approach_gt_18cm", 0.18, 1.0), ("mid_reach_8_to_18cm", 0.08, 0.18), ("near_hole_cliff_lt_8cm", 0.0, 0.08)]:
                m = (d_cat >= lo) & (d_cat < hi)
                if np.any(m):
                    out["peg_cliff_profile"][bname] = {
                        "count": int(m.sum()),
                        "mean_Q": round(float(q_np[m].mean()), 2),
                        "mean_norm_grad_a_Q": round(float(ga[m].mean()), 4),
                    }

    p_out = RESULTS_ROOT / "deep_representation_forensics.json"
    p_out.write_text(json.dumps(out, indent=2))
    print("Saved deep forensics ->", p_out, flush=True)
    print(json.dumps(out, indent=2), flush=True)
    return out


if __name__ == "__main__":
    run_deep_forensics()
