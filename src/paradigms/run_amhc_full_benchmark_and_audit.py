"""
Canonical 24/24 (`8 Tasks x Seeds 0, 1, 2`) Production Benchmark + Multi-Horizon R^2(H), Representation,
and Bitwise Zero-Gradient (`Delta_theta == 0.0`) Fault-Recovery Audit for AMHC (`src/paradigms/amhc_general.py`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

from src.envs.suite import ALL_TASKS, TASK_SPECS, make_env
from src.paradigms.amhc_control import (
    ActionGroundedPhysicsModel,
    CausalSysIDEncoder,
    ExactSymExpCategorical,
    LiveEpisodicSurpriseMemory,
    LocallyLinearSimBaActor,
    RunningMeanStd,
    ZeroCenteredRMS,
)
from src.paradigms.amhc_general import (
    AMHCGeneralConfig,
    AMHCGeneralEvalActor,
    DualBranchMultiHorizonCritic,
)
from src.paradigms.verify_multi_horizon_sampling import PROBE_HORIZONS

ROOT = Path("/data/jiefeng/agent-exploration/rl")
RESULTS_DIR = ROOT / "results"
CKPT_DIR = RESULTS_DIR / "amhc_ckpts"
SEEDS = (0, 1, 2)
NUM_GPUS = 8


def run_prod_job(job: Tuple[int, str, int, str]) -> Dict[str, Any]:
    job_idx, task, seed, algo_name = job
    gpu_id = job_idx % NUM_GPUS
    spec = TASK_SPECS[task]
    out_json = RESULTS_DIR / algo_name / f"{task}_seed{seed}.json"
    out_ckpt = CKPT_DIR / f"{task}_seed{seed}.pt"
    if out_json.exists() and out_ckpt.exists():
        try:
            d = json.loads(out_json.read_text())
            if d.get("checkpoints") and d["checkpoints"][-1]["step"] == spec.budget_steps:
                return {"status": "cached", "task": task, "seed": seed, "gpu": gpu_id}
        except Exception:
            pass

    log_dir = RESULTS_DIR / "amhc_prod_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{task}__s{seed}.log"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["MUJOCO_GL"] = "egl"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    cmd = [
        str(ROOT / ".venv/bin/python"),
        "-m",
        "src.paradigms.amhc_general",
        "--algo-name",
        algo_name,
        "--task",
        task,
        "--seed",
        str(seed),
        "--ckpt-dir",
        str(CKPT_DIR),
    ]
    t0 = time.perf_counter()
    with open(log_file, "w") as lf:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    return {
        "status": "ok" if proc.returncode == 0 else f"err_{proc.returncode}",
        "task": task,
        "seed": seed,
        "gpu": gpu_id,
        "sec": round(time.perf_counter() - t0, 1),
    }


def load_ckpt_for_audit(pt_path: Path, device: torch.device):
    ck = torch.load(pt_path, map_location=device, weights_only=False)
    cfg = AMHCGeneralConfig(**{k: v for k, v in ck["config"].items() if k in AMHCGeneralConfig.__dataclass_fields__})
    obs_dim, act_dim = int(ck["obs_dim"]), int(ck["act_dim"])
    pd_dim = 2 * obs_dim + 2 * act_dim
    x_dim = pd_dim + int(cfg.sysid_dim)

    sysid = CausalSysIDEncoder(obs_dim, act_dim, pd_dim, cfg.sysid_hidden, cfg.sysid_dim, simbav2_mode=False).to(device)
    sysid.load_state_dict(ck["sysid_targ"])
    actor = LocallyLinearSimBaActor(
        x_dim, pd_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.log_std_min, cfg.log_std_max
    ).to(device)
    actor.load_state_dict(ck["actor_ema"])
    critic = DualBranchMultiHorizonCritic(
        x_dim,
        act_dim,
        cfg.control_hidden_dim,
        cfg.num_blocks,
        cfg.num_bins,
        cfg.rate_bins,
    ).to(device)
    critic.load_state_dict(ck["critic_targ"])
    phys = ActionGroundedPhysicsModel(
        x_dim, obs_dim, act_dim, cfg.phys_latent_dim, cfg.phys_hidden_dim, cfg.phys_ensemble, cfg.num_blocks, cfg.num_bins, zero_jepa_dpsr=False
    ).to(device)
    phys.load_state_dict(ck["phys_model"])
    for m in (sysid, actor, critic, phys):
        m.eval().requires_grad_(False)

    o_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    d_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.delta_clip)
    o_rms.mean, o_rms.var, d_rms.sq_mean = ck["obs_rms_mean"], ck["obs_rms_var"], ck["delta_rms_sq"]
    val_dist = ExactSymExpCategorical(cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, cfg.target_smooth_eps, atom_scale=cfg.atom_scale).to(device)
    mem = LiveEpisodicSurpriseMemory(cfg.phys_latent_dim, act_dim, cap=cfg.mem_capacity, k_mem=cfg.k_mem).to(device)
    return cfg, sysid, actor, critic, phys, val_dist, mem, o_rms, d_rms, float(ck["s_eff"])


def run_intelligence_audit(algo_name: str) -> Dict[str, Any]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    audit: Dict[str, Any] = {"algo": algo_name, "tasks": {}, "zero_grad_fault_recovery": {}}

    for task in ALL_TASKS:
        # Aggregate multi-horizon probe + learned horizon weights across all 3 seeds from JSONs
        w_list, ratio_list = [], []
        r2_h: Dict[int, List[float]] = {h: [] for h in PROBE_HORIZONS}
        corr_h: Dict[int, List[float]] = {h: [] for h in PROBE_HORIZONS}
        iqms, peaks, aulcs, succs = [], [], [], []
        for s in SEEDS:
            pj = RESULTS_DIR / algo_name / f"{task}_seed{s}.json"
            if not pj.exists():
                continue
            d = json.loads(pj.read_text())
            cks = d["checkpoints"]
            st = np.array([c["step"] for c in cks], dtype=np.float64)
            iq = np.array([c["iqm_return"] for c in cks], dtype=np.float64)
            iqms.append(float(iq[-1]))
            peaks.append(float(np.max(iq)))
            aulcs.append(float(np.trapezoid(iq, st) / max(st[-1], 1.0)))
            if "success_rate" in cks[-1]:
                succs.append(float(cks[-1]["success_rate"]))
            em = d.get("extra_metrics", {})
            if "final_w_horizons" in em:
                w_list.append(em["final_w_horizons"])
            pr = em.get("multi_horizon_probe", {})
            if "per_horizon" in pr:
                for h in PROBE_HORIZONS:
                    r2_h[h].append(float(pr["per_horizon"][f"H={h}"]["raw_r2"]))
                    corr_h[h].append(float(pr["per_horizon"][f"H={h}"]["pearson_r"]))
                ratio_list.append(float(pr.get("pred_scale_ratio_H100_over_H1", 1.0)))

        p_pt = CKPT_DIR / f"{task}_seed0.pt"
        erank, erank_pct, ms_step = 0.0, 0.0, 0.0
        if p_pt.exists():
            cfg, sysid, actor, critic, phys, val_dist, mem, o_rms, d_rms, s_eff = load_ckpt_for_audit(p_pt, device)
            env = make_env(task, seed=777_001)
            ev_fast = AMHCGeneralEvalActor(
                sysid, actor, critic, phys, val_dist, mem, o_rms, d_rms,
                int(env.observation_space.shape[0]), int(env.action_space.shape[0]),
                cfg.history_len, cfg.obs_clip, cfg.delta_clip, device, s_eff, use_sys2=False, record_z=True
            )
            zs = []
            obs, _ = env.reset(seed=777_001)
            ev_fast.reset_episode()
            t_lat0 = time.perf_counter()
            for _ in range(256):
                a = ev_fast.act(obs)
                if ev_fast.last_z is not None:
                    zs.append(ev_fast.last_z)
                obs, _, term, trunc, _ = env.step(a)
                if term or trunc:
                    obs, _ = env.reset()
                    ev_fast.reset_episode()
            ms_step = 1000.0 * (time.perf_counter() - t_lat0) / 256.0
            env.close()
            Z = np.stack(zs, axis=0)
            Zc = Z - Z.mean(axis=0, keepdims=True)
            sv = np.linalg.svd(Zc, compute_uv=False)
            p_sv = (sv ** 2) / (np.sum(sv ** 2) + 1e-12)
            erank = float(np.exp(-np.sum(p_sv * np.log(p_sv + 1e-12))))
            erank_pct = 100.0 * erank / Z.shape[1]

        if iqms:
            audit["tasks"][task] = {
                "final_iqm_mean": round(float(np.mean(iqms)), 2),
                "final_iqm_std": round(float(np.std(iqms)), 2),
                "peak_iqm_mean": round(float(np.mean(peaks)), 2),
                "aulc_mean": round(float(np.mean(aulcs)), 2),
                "success_rate_mean": round(float(np.mean(succs)), 3) if succs else None,
                "learned_control_w_1_5_20_50": [round(float(x), 4) for x in np.mean(np.array(w_list), axis=0)] if w_list else None,
                "sampled_horizon_pearson_r": {f"H={h}": round(float(np.mean(corr_h[h])), 4) for h in PROBE_HORIZONS if corr_h[h]},
                "sampled_horizon_raw_R2": {f"H={h}": round(float(np.mean(r2_h[h])), 4) for h in PROBE_HORIZONS if r2_h[h]},
                "pred_scale_ratio_H100_over_H1": round(float(np.mean(ratio_list)), 3) if ratio_list else None,
                "fast_ms_per_step": round(ms_step, 3),
                "latent_erank": round(erank, 2),
                "latent_erank_pct": round(erank_pct, 2),
            }

    for fault_task in ("halfcheetah_latentphys", "walker2d_posonly"):
        p_pt = CKPT_DIR / f"{fault_task}_seed0.pt"
        if not p_pt.exists():
            continue
        cfg, sysid, actor, critic, phys, val_dist, mem, o_rms, d_rms, s_eff = load_ckpt_for_audit(p_pt, device)
        w_snap = [p.detach().clone() for m in (sysid, actor, critic, phys) for p in m.parameters()]
        obs_dim, act_dim = int(o_rms.mean.shape[0]), int(actor.act_dim)

        def _eval_fault(use_adapt: bool) -> Tuple[float, float]:
            mem_loc = LiveEpisodicSurpriseMemory(cfg.phys_latent_dim, act_dim, cap=4096, k_mem=32).to(device)
            ev = AMHCGeneralEvalActor(
                sysid, actor, critic, phys, val_dist, mem_loc, o_rms, d_rms,
                obs_dim, act_dim, cfg.history_len, cfg.obs_clip, cfg.delta_clip, device,
                s_eff, use_sys2=use_adapt, record_z=use_adapt
            )
            env = make_env(fault_task, seed=888_001)
            ep_rets = []
            for ep in range(8):
                obs, _ = env.reset(seed=888_001 + ep * 97)
                ev.reset_episode()
                traj_z, traj_a, traj_r = [], [], []
                tot_r = 0.0
                for _ in range(1000):
                    a = ev.act(obs)
                    if use_adapt and ev.last_z is not None:
                        traj_z.append(torch.as_tensor(ev.last_z, device=device))
                        traj_a.append(torch.as_tensor(a, device=device))
                    a_damaged = a.copy()
                    a_damaged[0] = -1.0 * a_damaged[0]
                    if act_dim > 1:
                        a_damaged[1] = 0.5 * a_damaged[1]
                    obs, r, term, trunc, _ = env.step(a_damaged)
                    tot_r += float(r)
                    if use_adapt:
                        traj_r.append(float(r))
                    if term or trunc:
                        break
                ep_rets.append(tot_r)
                if use_adapt and len(traj_r) >= 16:
                    T_ep = len(traj_r)
                    ret20 = np.zeros((T_ep,), dtype=np.float32)
                    for ti in range(T_ep):
                        acc, disc = 0.0, 1.0
                        for h in range(min(20, T_ep - ti)):
                            acc += disc * traj_r[ti + h]
                            disc *= 0.99
                        ret20[ti] = acc
                    zt = torch.stack(traj_z[:T_ep], dim=0)
                    at = torch.stack(traj_a[:T_ep], dim=0)
                    with torch.no_grad():
                        v_pred = phys.conservative_latent_value(zt, val_dist)
                        mem_loc.insert_batch(zt, at, torch.as_tensor(ret20, device=device) - (1.0 - 0.99 ** 20) * v_pred)
            env.close()
            return float(np.mean(ep_rets[-4:])), float(ev.sys2_calls) / max(float(ev.total_calls), 1.0)

        frozen_ret, _ = _eval_fault(use_adapt=False)
        adapt_ret, fire_rate = _eval_fault(use_adapt=True)
        w_after = [p.detach() for m in (sysid, actor, critic, phys) for p in m.parameters()]
        max_dw = max(float((a - b).abs().max().item()) for a, b in zip(w_snap, w_after))
        audit["zero_grad_fault_recovery"][fault_task] = {
            "frozen_sys1_last4_mean": round(frozen_ret, 2),
            "adaptive_sys123_last4_mean": round(adapt_ret, 2),
            "delta_return": round(adapt_ret - frozen_ret, 2),
            "sys2_fire_rate": round(fire_rate, 4),
            "max_weight_delta": max_dw,
        }

    out_p = RESULTS_DIR / "amhc_intelligence_audit.json"
    out_p.write_text(json.dumps(audit, indent=2))
    return audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo-name", type=str, default="amhc")
    args = ap.parse_args()

    jobs: List[Tuple[int, str, int, str]] = []
    idx = 0
    for task in ALL_TASKS:
        for seed in SEEDS:
            jobs.append((idx, task, seed, args.algo_name))
            idx += 1

    print(f"Launching 24/24 canonical AMHC benchmark ({args.algo_name}) across {NUM_GPUS} GPUs...", flush=True)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(run_prod_job, j) for j in jobs]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            r = fut.result()
            print(f"[{i:2d}/24] {r['task']:22s} | s{r['seed']} | gpu={r['gpu']} | {r['status']} ({r.get('sec', 0)}s)", flush=True)

    print(f"24/24 completed in {time.perf_counter() - t0:.1f}s. Running intelligence & multi-horizon R^2 audit...", flush=True)
    audit = run_intelligence_audit(args.algo_name)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
