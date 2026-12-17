"""
8-GPU Parallel Runner for PMCC Controlled 3-Arm Ablation (`--stage ablation`, 24 runs) and
Canonical `24 / 24` (`8 Tasks x Seeds 0, 1, 2`) Full Benchmark + 5-Horizon R^2(H) & Zero-Grad Audit (`--stage full`).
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

from src.common.building_blocks import RunningMeanStd
from src.envs.suite import ALL_TASKS, TASK_SPECS, make_env
from src.paradigms.amhc_control import (
    ExactSymExpCategorical,
    LiveEpisodicSurpriseMemory,
    LocallyLinearSimBaActor,
    ZeroCenteredRMS,
)
from src.paradigms.pmcc_control import (
    PMCCConfig,
    PMCCEvalActor,
    PrecisionMultiHorizonCritic,
    UnifiedMultiHorizonEncoder,
    VALID_PMCC_ARMS,
)
from src.paradigms.verify_multi_horizon_sampling import PROBE_HORIZONS

ROOT = Path("/data/jiefeng/agent-exploration/rl")
RESULTS_DIR = ROOT / "results"
NUM_GPUS = 8

ABLATION_TASKS = (
    "dmc_humanoid_walk",
    "hopper_delayed50",
    "humanoid",
    "mw_peg_insert",
)
ABLATION_ARMS = (
    "pmcc_gate_only",
    "pmcc_aligned_z",
    "pmcc",
)


def run_job(job: Tuple[int, str, str, str, int, bool]) -> Dict[str, Any]:
    job_idx, algo_name, arm, task, seed, save_ckpt = job
    gpu_id = job_idx % NUM_GPUS
    spec = TASK_SPECS[task]
    out_json = RESULTS_DIR / algo_name / f"{task}_seed{seed}.json"
    ckpt_dir = RESULTS_DIR / f"{algo_name}_ckpts"
    out_ckpt = ckpt_dir / f"{task}_seed{seed}.pt"

    if out_json.exists() and (not save_ckpt or out_ckpt.exists()):
        try:
            d = json.loads(out_json.read_text())
            if d.get("checkpoints") and d["checkpoints"][-1]["step"] == spec.budget_steps:
                return {"status": "cached", "algo": algo_name, "arm": arm, "task": task, "seed": seed, "gpu": gpu_id, "sec": 0.0}
        except Exception:
            pass

    log_dir = RESULTS_DIR / "pmcc_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{algo_name}__{task}__s{seed}.log"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["MUJOCO_GL"] = "egl"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    cmd = [
        str(ROOT / ".venv/bin/python"),
        "-m",
        "src.paradigms.pmcc_control",
        "--algo-name",
        algo_name,
        "--arm",
        arm,
        "--task",
        task,
        "--seed",
        str(seed),
    ]
    if save_ckpt:
        cmd.extend(["--ckpt-dir", str(ckpt_dir)])

    t0 = time.perf_counter()
    with open(log_file, "w") as lf:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    return {
        "status": "ok" if proc.returncode == 0 else f"err_{proc.returncode}",
        "algo": algo_name,
        "arm": arm,
        "task": task,
        "seed": seed,
        "gpu": gpu_id,
        "sec": round(time.perf_counter() - t0, 1),
    }


def summarize_algo_tasks(algo_name: str, tasks: Tuple[str, ...], seeds: Tuple[int, ...]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for task in tasks:
        iqms, peaks, aulcs, succs, ws, lams, ratios = [], [], [], [], [], [], []
        r2_h: Dict[int, List[float]] = {h: [] for h in PROBE_HORIZONS}
        for s in seeds:
            p = RESULTS_DIR / algo_name / f"{task}_seed{s}.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text())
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
                ws.append(em["final_w_horizons"])
            if "final_lam_phys" in em:
                lams.append(float(em["final_lam_phys"]))
            pr = em.get("multi_horizon_probe", {})
            if "per_horizon" in pr:
                for h in PROBE_HORIZONS:
                    key_r2 = "raw_r2" if "raw_r2" in pr["per_horizon"][f"H={h}"] else "raw_unscaled_r2"
                    r2_h[h].append(float(pr["per_horizon"][f"H={h}"][key_r2]))
                ratios.append(float(pr.get("pred_scale_ratio_H100_over_H1", 1.0)))
        if iqms:
            out[task] = {
                "n_seeds": len(iqms),
                "final_iqm_mean": round(float(np.mean(iqms)), 2),
                "final_iqm_std": round(float(np.std(iqms)), 2),
                "peak_iqm_mean": round(float(np.mean(peaks)), 2),
                "aulc_mean": round(float(np.mean(aulcs)), 2),
                "seed_finals": [round(x, 1) for x in iqms],
                "success_rate_mean": round(float(np.mean(succs)), 3) if succs else None,
                "w_1_5_20_50": [round(float(x), 4) for x in np.mean(np.array(ws), axis=0)] if ws else None,
                "lam_phys_mean": round(float(np.mean(lams)), 4) if lams else None,
                "heldout_raw_R2": {f"H={h}": round(float(np.mean(r2_h[h])), 4) for h in PROBE_HORIZONS if r2_h[h]},
                "pred_scale_ratio_H100_over_H1": round(float(np.mean(ratios)), 3) if ratios else None,
            }
    return out


def load_pmcc_ckpt(pt_path: Path, device: torch.device):
    ck = torch.load(pt_path, map_location=device, weights_only=False)
    cfg = PMCCConfig(**{k: v for k, v in ck["config"].items() if k in PMCCConfig.__dataclass_fields__})
    obs_dim, act_dim = int(ck["obs_dim"]), int(ck["act_dim"])
    pd_dim = 2 * obs_dim + 2 * act_dim
    align_z = cfg.arm in ("pmcc_aligned_z", "pmcc")
    precision_act = cfg.arm == "pmcc"

    enc = UnifiedMultiHorizonEncoder(
        obs_dim, act_dim, pd_dim, cfg.latent_dim, cfg.hist_hidden_dim, cfg.enc_hidden_dim, cfg.dyn_hidden_dim,
        cfg.ensemble_size, cfg.num_blocks, cfg.num_bins, cfg.rate_bins, align_with_policy=align_z
    ).to(device)
    enc.load_state_dict(ck["enc_targ"])
    s_dim = enc.ctrl_dim
    critic = PrecisionMultiHorizonCritic(s_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.num_bins).to(device)
    critic.load_state_dict(ck["critic_targ"])
    actor = LocallyLinearSimBaActor(
        s_dim, pd_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.log_std_min, cfg.log_std_max if precision_act else 1.5
    ).to(device)
    actor.load_state_dict(ck["actor_ema"])
    for m in (enc, critic, actor):
        m.eval().requires_grad_(False)

    o_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    d_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.delta_clip)
    o_rms.mean, o_rms.var, d_rms.sq_mean = ck["obs_rms_mean"], ck["obs_rms_var"], ck["delta_rms_sq"]
    val_dist = ExactSymExpCategorical(cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, cfg.target_smooth_eps, atom_scale=cfg.atom_scale).to(device)
    rate_dist = ExactSymExpCategorical(cfg.rate_bins, -cfg.rate_symlog_max, cfg.rate_symlog_max, cfg.target_smooth_eps, atom_scale=cfg.rate_atom_scale).to(device)
    mem = LiveEpisodicSurpriseMemory(cfg.latent_dim, act_dim, cap=cfg.mem_capacity, k_mem=cfg.k_mem).to(device)
    return cfg, enc, actor, critic, val_dist, rate_dist, mem, o_rms, d_rms, float(ck["s_eff"])


def run_pmcc_intelligence_audit(algo_name: str) -> Dict[str, Any]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_dir = RESULTS_DIR / f"{algo_name}_ckpts"
    audit: Dict[str, Any] = {
        "algo": algo_name,
        "tasks": summarize_algo_tasks(algo_name, ALL_TASKS, (0, 1, 2)),
        "zero_grad_fault_recovery": {},
    }

    for task in ALL_TASKS:
        p_pt = ckpt_dir / f"{task}_seed0.pt"
        if not p_pt.exists() or task not in audit["tasks"]:
            continue
        cfg, enc, actor, critic, val_dist, rate_dist, mem, o_rms, d_rms, s_eff = load_pmcc_ckpt(p_pt, device)
        env = make_env(task, seed=777_001)
        ev_fast = PMCCEvalActor(
            enc, actor, critic, val_dist, rate_dist, mem, o_rms, d_rms,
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
        audit["tasks"][task]["fast_ms_per_step"] = round(ms_step, 3)
        audit["tasks"][task]["latent_erank"] = round(erank, 2)
        audit["tasks"][task]["latent_erank_pct"] = round(100.0 * erank / Z.shape[1], 2)

    for fault_task in ("halfcheetah_latentphys", "walker2d_posonly"):
        p_pt = ckpt_dir / f"{fault_task}_seed0.pt"
        if not p_pt.exists():
            continue
        cfg, enc, actor, critic, val_dist, rate_dist, mem, o_rms, d_rms, s_eff = load_pmcc_ckpt(p_pt, device)
        w_snap = [p.detach().clone() for m in (enc, actor, critic) for p in m.parameters()]
        obs_dim, act_dim = int(o_rms.mean.shape[0]), int(actor.act_dim)

        def _eval_fault(use_adapt: bool) -> Tuple[float, float]:
            mem_loc = LiveEpisodicSurpriseMemory(cfg.latent_dim, act_dim, cap=4096, k_mem=32).to(device)
            ev = PMCCEvalActor(
                enc, actor, critic, val_dist, rate_dist, mem_loc, o_rms, d_rms,
                obs_dim, act_dim, cfg.history_len, cfg.obs_clip, cfg.delta_clip, device,
                s_eff, use_sys2=use_adapt, record_z=use_adapt
            )
            env = make_env(fault_task, seed=888_001)
            ep_rets = []
            h100_v = torch.tensor(100.0, dtype=torch.float32, device=device)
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
                        v_pred, _ = enc.predict_v_return(zt, h100_v.expand(T_ep), rate_dist)
                        mem_loc.insert_batch(zt, at, torch.as_tensor(ret20, device=device) - (1.0 - 0.99 ** 20) * v_pred)
            env.close()
            return float(np.mean(ep_rets[-4:])), float(ev.sys2_calls) / max(float(ev.total_calls), 1.0)

        frozen_ret, _ = _eval_fault(use_adapt=False)
        adapt_ret, fire_rate = _eval_fault(use_adapt=True)
        w_after = [p.detach() for m in (enc, actor, critic) for p in m.parameters()]
        max_dw = max(float((a - b).abs().max().item()) for a, b in zip(w_snap, w_after))
        audit["zero_grad_fault_recovery"][fault_task] = {
            "frozen_sys1_last4_mean": round(frozen_ret, 2),
            "adaptive_sys123_last4_mean": round(adapt_ret, 2),
            "delta_return": round(adapt_ret - frozen_ret, 2),
            "sys2_fire_rate": round(fire_rate, 4),
            "max_weight_delta": max_dw,
        }

    out_p = RESULTS_DIR / f"{algo_name}_intelligence_audit.json"
    out_p.write_text(json.dumps(audit, indent=2))
    return audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, default="ablation", choices=("ablation", "full"))
    ap.add_argument("--arm", type=str, default="pmcc", choices=VALID_PMCC_ARMS)
    ap.add_argument("--algo-name", type=str, default="pmcc")
    args = ap.parse_args()

    if args.stage == "ablation":
        jobs: List[Tuple[int, str, str, str, int, bool]] = []
        idx = 0
        for task in ABLATION_TASKS:
            for seed in (0, 1):
                for arm in ABLATION_ARMS:
                    # Save checkpoints for `pmcc` so Stage 2 (`full`) reuses them with zero recompute!
                    jobs.append((idx, arm, arm, task, seed, arm == "pmcc"))
                    idx += 1
        print(f"Launching 24 controlled 3-arm PMCC ablation runs across {NUM_GPUS} GPUs...", flush=True)
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
            futs = [ex.submit(run_job, j) for j in jobs]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                r = fut.result()
                print(
                    f"[{i:2d}/24] {r['arm']:16s} | {r['task']:22s} | s{r['seed']} | gpu={r['gpu']} | {r['status']} ({r['sec']}s)",
                    flush=True,
                )
        summary = {
            "seeds": [0, 1],
            "amhc_baseline_2seed": summarize_algo_tasks("amhc", ABLATION_TASKS, (0, 1)),
            "arms": {arm: summarize_algo_tasks(arm, ABLATION_TASKS, (0, 1)) for arm in ABLATION_ARMS},
        }
        out_p = RESULTS_DIR / "pmcc_ablation_summary.json"
        out_p.write_text(json.dumps(summary, indent=2))
        print(f"\nAblation 24/24 completed in {time.perf_counter() - t0:.1f}s!", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    else:
        jobs = []
        idx = 0
        for task in ALL_TASKS:
            for seed in (0, 1, 2):
                jobs.append((idx, args.algo_name, args.arm, task, seed, True))
                idx += 1
        print(f"Launching 24/24 canonical PMCC benchmark ({args.algo_name}, arm={args.arm}) across {NUM_GPUS} GPUs...", flush=True)
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
            futs = [ex.submit(run_job, j) for j in jobs]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                r = fut.result()
                print(
                    f"[{i:2d}/24] {r['algo']:16s} | {r['task']:22s} | s{r['seed']} | gpu={r['gpu']} | {r['status']} ({r['sec']}s)",
                    flush=True,
                )
        print(f"24/24 completed in {time.perf_counter() - t0:.1f}s. Running intelligence & 5-horizon R^2 audit...", flush=True)
        audit = run_pmcc_intelligence_audit(args.algo_name)
        print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
