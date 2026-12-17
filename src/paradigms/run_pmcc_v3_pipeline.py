"""
8-GPU Parallel Pipeline for Reviewed PMCC v3:
  1. `--stage audit`: Microscopic CUDAGraph & Invariance Audit (including Affine Reward Shift/Scale Invariance of `beta_risk`!).
  2. `--stage evolve_150k`: Controlled `3 Arms x 5 Tasks x 3 Seeds = 45 Runs` @ `150,000` steps across 8 GPUs
     testing all reviewed design choices head-to-head:
       - `v3_taylor_polar`   (Polar-warped `u_t` + Direct Taylor PD Gate + Direct-Q MVE)
       - `v3_euc_prod_fixed` (Unwarped Euclidean-x-Sphere + Direct Taylor PD Gate + Direct-Q MVE + Fixed `beta_unc`)
       - `v3_full_reviewed`  (Unwarped Euclidean-x-Sphere + Direct Taylor PD Gate + Direct-Q MVE + Affine-Invariant Quantile VaR)
  3. `--stage full --arm <winning_arm> --algo-name pmcc_v3`: Full Canonical `24 / 24` (`8 Tasks x Seeds 0, 1, 2`)
     Benchmark + 5-Horizon R^2(H), `eRank%`, Action Steerability, Latency, and Zero-Gradient (`max |Delta_theta| == 0.0`) Fault Audit.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

from src.common.building_blocks import RunningMeanStd
from src.envs.suite import ALL_TASKS, TASK_SPECS, make_env
from src.paradigms.amhc_control import ExactSymExpCategorical, LiveEpisodicSurpriseMemory, ZeroCenteredRMS
from src.paradigms.pmcc_v3_control import (
    AntitheticCausalActor,
    CausalWorldSpectrumEncoder,
    PMCCV3Config,
    PMCCV3EvalActor,
    TaylorPerformanceDifferenceCritic,
    VALID_PMCC_V3_ARMS,
    resolve_v3_flags,
    train_pmcc_v3,
)
from src.paradigms.run_pmcc_v2_pipeline import summarize_algo_at_step
from src.paradigms.verify_multi_horizon_sampling import PROBE_HORIZONS

ROOT = Path("/data/jiefeng/agent-exploration/rl")
RESULTS_DIR = ROOT / "results"
NUM_GPUS = 8

EVOLVE_150K_TASKS = (
    "halfcheetah_latentphys",
    "mw_drawer_open",
    "dmc_cartpole_sparse",
    "hopper_delayed50",
    "walker2d_posonly",
)
EVOLVE_BUDGET = 150_000
EVOLVE_EVAL_INTERVAL = 25_000


def run_v3_audit() -> Dict[str, Any]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    report: Dict[str, Any] = {"device": str(device), "invariance_checks": {}, "cudagraph_smoke": {}}

    # 1. Verify exact Affine Reward Invariance (`q -> a * q + b`) of `beta_risk`!
    q_raw = torch.linspace(-5.0, 25.0, 256, device=device)
    idx05, idx95 = int(0.05 * 255), int(0.95 * 255)

    def _compute_beta_risk(qv: torch.Tensor) -> torch.Tensor:
        qs, _ = torch.sort(qv)
        q05, q95 = qs[idx05], qs[idx95]
        qd = torch.clamp((qv - q05) / torch.clamp(q95 - q05, min=1e-5), 0.0, 1.0)
        return 0.15 * (1.30 * qd - 0.30)

    b_orig = _compute_beta_risk(q_raw)
    b_shifted_neg = _compute_beta_risk(0.01 * q_raw - 500.0)
    b_shifted_pos = _compute_beta_risk(1000.0 * q_raw + 10_000.0)
    affine_err = max(
        float((b_orig - b_shifted_neg).abs().max().item()),
        float((b_orig - b_shifted_pos).abs().max().item()),
    )

    # 2. Verify Euclidean translation invariance of `u_t` wrt velocity norm spikes!
    enc = CausalWorldSpectrumEncoder(39, 4, 86, unwarped_euclidean_u=True).to(device)
    no8 = torch.randn((16, 8, 39), device=device)
    nd7_a = torch.randn((16, 7, 39), device=device)
    nd7_b = nd7_a.clone()
    nd7_b[:, -1, 10:20] += 5.0  # Spike joint velocities on dims 10..20 while keeping 3D pose `no8[:, -1, :9]` identical!
    ha7 = torch.zeros((16, 7, 4), device=device)
    za, _, ca, _ = enc.encode_window(no8, nd7_a, ha7)
    zb, _, _, _ = enc.encode_window(no8, nd7_b, ha7)
    pose_warp_err = float((za[:, :9] - zb[:, :9]).abs().max().item())

    no8_shift = no8 + 7.0
    _, _, ca_shift, _ = enc.encode_window(no8_shift, nd7_a, ha7)
    pose_leak_c = float((ca - ca_shift).abs().max().item())

    report["invariance_checks"] = {
        "affine_reward_invariance_max_err": round(affine_err, 8),
        "euclidean_3d_pose_velocity_warp_err": round(pose_warp_err, 8),
        "pose_shortcut_leak_into_c_sys": round(pose_leak_c, 8),
        "has_duplicate_v_ctrl_head": hasattr(enc, "v_ctrl_heads"),
    }

    # 3. Live CUDAGraph smoke across all 3 v3 arms
    import src.paradigms.pmcc_v3_control as pm3
    orig_probe = pm3.probe_pmcc_v3_horizon_and_steerability
    pm3.probe_pmcc_v3_horizon_and_steerability = lambda *a, **kw: orig_probe(*a, num_episodes=2)

    for arm in VALID_PMCC_V3_ARMS:
        cfg = PMCCV3Config(algo_name=f"audit_{arm}", arm=arm, eval_episodes=1)
        res = train_pmcc_v3(
            task_id="halfcheetah_latentphys",
            seed=0,
            cfg=cfg,
            max_steps_override=2400,
            eval_interval_override=2400,
            save_result=False,
            verbose=False,
        )
        em = res["extra_metrics"]
        report["cudagraph_smoke"][arm] = {
            "nan_count": em["nan_count"],
            "w_horizons": em["final_w_horizons"],
            "lam_phys": em["final_lam_phys"],
            "beta_risk_mean": em["final_beta_risk_mean"],
            "grad_norms_enc_crit_act": [em["encoder_grad_norm"], em["critic_grad_norm"], em["actor_grad_norm"]],
            "val_to_phys_gn_ratio": round(em["boundary_val_grad_norm_projected"] / max(em["boundary_phys_grad_norm"], 1e-6), 4),
            "c_sys_erank_pct": em["multi_horizon_probe"].get("c_sys_erank_pct"),
            "steer_to_drift_ratio": em["multi_horizon_probe"].get("action_steer_to_drift_ratio"),
        }

    out_p = RESULTS_DIR / "pmcc_v3_implementation_audit.json"
    out_p.write_text(json.dumps(report, indent=2))
    return report


def run_job(job: Tuple[int, str, str, str, int, Optional[int], Optional[int], bool]) -> Dict[str, Any]:
    job_idx, algo_name, arm, task, seed, budget, eval_int, save_ckpt = job
    gpu_id = job_idx % NUM_GPUS
    target_budget = int(budget) if budget is not None else int(TASK_SPECS[task].budget_steps)
    out_json = RESULTS_DIR / algo_name / f"{task}_seed{seed}.json"
    ckpt_dir = RESULTS_DIR / f"{algo_name}_ckpts"
    out_ckpt = ckpt_dir / f"{task}_seed{seed}.pt"

    if out_json.exists() and (not save_ckpt or out_ckpt.exists()):
        try:
            d = json.loads(out_json.read_text())
            if d.get("checkpoints") and d["checkpoints"][-1]["step"] == target_budget:
                return {"status": "cached", "algo": algo_name, "arm": arm, "task": task, "seed": seed, "gpu": gpu_id, "sec": 0.0}
        except Exception:
            pass

    log_dir = RESULTS_DIR / "pmcc_v3_logs"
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
        "src.paradigms.pmcc_v3_control",
        "--algo-name",
        algo_name,
        "--arm",
        arm,
        "--task",
        task,
        "--seed",
        str(seed),
    ]
    if budget is not None:
        cmd.extend(["--budget", str(budget)])
    if eval_int is not None:
        cmd.extend(["--eval-interval", str(eval_int)])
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


def load_pmcc_v3_ckpt(pt_path: Path, device: torch.device):
    ck = torch.load(pt_path, map_location=device, weights_only=False)
    cfg = PMCCV3Config(**{k: v for k, v in ck["config"].items() if k in PMCCV3Config.__dataclass_fields__})
    unwarped_u, _ = resolve_v3_flags(cfg.arm)
    obs_dim, act_dim = int(ck["obs_dim"]), int(ck["act_dim"])
    pd_dim = 2 * obs_dim + 2 * act_dim

    enc = CausalWorldSpectrumEncoder(
        obs_dim, act_dim, pd_dim, cfg.sys_dim, cfg.latent_dim, cfg.hist_hidden_dim, cfg.enc_hidden_dim, cfg.dyn_hidden_dim,
        cfg.ensemble_size, cfg.num_blocks, cfg.num_bins, cfg.rate_bins, unwarped_euclidean_u=unwarped_u
    ).to(device)
    enc.load_state_dict(ck["enc_targ"])
    s_dim = enc.ctrl_dim
    critic = TaylorPerformanceDifferenceCritic(s_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.num_bins).to(device)
    critic.load_state_dict(ck["critic_targ"])
    actor = AntitheticCausalActor(
        s_dim, pd_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.log_std_min, cfg.log_std_max
    ).to(device)
    actor.load_state_dict(ck["actor_ema"])
    for m in (enc, critic, actor):
        m.eval().requires_grad_(False)

    o_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    d_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.delta_clip)
    o_rms.mean, o_rms.var, d_rms.sq_mean = ck["obs_rms_mean"], ck["obs_rms_var"], ck["delta_rms_sq"]
    val_dist = ExactSymExpCategorical(cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, cfg.target_smooth_eps, atom_scale=cfg.atom_scale).to(device)
    mem = LiveEpisodicSurpriseMemory(cfg.latent_dim, act_dim, cap=cfg.mem_capacity, k_mem=cfg.k_mem).to(device)
    return cfg, enc, actor, critic, val_dist, mem, o_rms, d_rms, float(ck["s_eff"])


def run_pmcc_v3_intelligence_audit(algo_name: str) -> Dict[str, Any]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_dir = RESULTS_DIR / f"{algo_name}_ckpts"
    audit: Dict[str, Any] = {
        "algo": algo_name,
        "tasks": summarize_algo_at_step(algo_name, ALL_TASKS, (0, 1, 2)),
        "zero_grad_fault_recovery": {},
    }

    for task in ALL_TASKS:
        p_pt = ckpt_dir / f"{task}_seed0.pt"
        if not p_pt.exists() or task not in audit["tasks"]:
            continue
        cfg, enc, actor, critic, val_dist, mem, o_rms, d_rms, s_eff = load_pmcc_v3_ckpt(p_pt, device)
        env = make_env(task, seed=777_001)
        ev_fast = PMCCV3EvalActor(
            enc, actor, critic, val_dist, mem, o_rms, d_rms,
            int(env.observation_space.shape[0]), int(env.action_space.shape[0]),
            cfg.history_len, cfg.obs_clip, cfg.delta_clip, device, s_eff, use_sys2=False, record_h=False
        )
        obs, _ = env.reset(seed=777_001)
        ev_fast.reset_episode()
        t_lat0 = time.perf_counter()
        for _ in range(256):
            a = ev_fast.act(obs)
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                obs, _ = env.reset()
                ev_fast.reset_episode()
        ms_step = 1000.0 * (time.perf_counter() - t_lat0) / 256.0
        env.close()
        audit["tasks"][task]["fast_ms_per_step"] = round(ms_step, 3)

    for fault_task in ("halfcheetah_latentphys", "walker2d_posonly"):
        p_pt = ckpt_dir / f"{fault_task}_seed0.pt"
        if not p_pt.exists():
            continue
        cfg, enc, actor, critic, val_dist, mem, o_rms, d_rms, s_eff = load_pmcc_v3_ckpt(p_pt, device)
        w_snap = [p.detach().clone() for m in (enc, actor, critic) for p in m.parameters()]
        obs_dim, act_dim = int(o_rms.mean.shape[0]), int(actor.act_dim)
        s_eff_t = torch.tensor(s_eff, dtype=torch.float32, device=device)

        def _eval_fault(use_adapt: bool) -> Tuple[float, float]:
            mem_loc = LiveEpisodicSurpriseMemory(cfg.latent_dim, act_dim, cap=4096, k_mem=32).to(device)
            ev = PMCCV3EvalActor(
                enc, actor, critic, val_dist, mem_loc, o_rms, d_rms,
                obs_dim, act_dim, cfg.history_len, cfg.obs_clip, cfg.delta_clip, device,
                s_eff, use_sys2=use_adapt, record_h=use_adapt
            )
            env = make_env(fault_task, seed=888_001)
            ep_rets = []
            for ep in range(8):
                obs, _ = env.reset(seed=888_001 + ep * 97)
                ev.reset_episode()
                traj_h, traj_s, traj_a, traj_r = [], [], [], []
                tot_r = 0.0
                for _ in range(1000):
                    a = ev.act(obs)
                    if use_adapt and ev.last_h_scaled is not None and ev.last_s_ctrl is not None:
                        traj_h.append(torch.as_tensor(ev.last_h_scaled, device=device))
                        traj_s.append(ev.last_s_ctrl.squeeze(0))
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
                    ht_scaled = torch.stack(traj_h[:T_ep], dim=0)
                    st_all = torch.stack(traj_s[:T_ep], dim=0)
                    at = torch.stack(traj_a[:T_ep], dim=0)
                    with torch.no_grad():
                        q_pred = critic.evaluate(st_all, at, val_dist, s_eff_t)["q_min"]
                        mem_loc.insert_batch(ht_scaled, at, torch.as_tensor(ret20, device=device) - (1.0 - 0.99 ** 20) * q_pred)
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
    ap.add_argument("--stage", type=str, default="audit", choices=("audit", "evolve_150k", "full"))
    ap.add_argument("--arm", type=str, default="v3_full_reviewed", choices=VALID_PMCC_V3_ARMS)
    ap.add_argument("--algo-name", type=str, default="pmcc_v3")
    args = ap.parse_args()

    if args.stage == "audit":
        rep = run_v3_audit()
        print(json.dumps(rep, indent=2), flush=True)
        return

    if args.stage == "evolve_150k":
        jobs: List[Tuple[int, str, str, str, int, Optional[int], Optional[int], bool]] = []
        idx = 0
        for task in EVOLVE_150K_TASKS:
            for seed in (0, 1, 2):
                for arm in VALID_PMCC_V3_ARMS:
                    algo_tag = f"pmcc_{arm}_150k"
                    jobs.append((idx, algo_tag, arm, task, seed, EVOLVE_BUDGET, EVOLVE_EVAL_INTERVAL, False))
                    idx += 1
        print(f"Launching 45 controlled 150k PMCC v3 evolution runs (3 arms x 5 tasks x 3 seeds) across {NUM_GPUS} GPUs...", flush=True)
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
            futs = [ex.submit(run_job, j) for j in jobs]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                r = fut.result()
                print(
                    f"[{i:2d}/45] {r['arm']:20s} | {r['task']:22s} | s{r['seed']} | gpu={r['gpu']} | {r['status']} ({r['sec']}s)",
                    flush=True,
                )
        summary = {
            "budget_steps": EVOLVE_BUDGET,
            "seeds": [0, 1, 2],
            "amhc_ref_at_150k": summarize_algo_at_step("amhc", EVOLVE_150K_TASKS, (0, 1, 2), max_step=EVOLVE_BUDGET),
            "pmcc_v1_ref_at_150k": summarize_algo_at_step("pmcc", EVOLVE_150K_TASKS, (0, 1, 2), max_step=EVOLVE_BUDGET),
            "arms": {
                arm: summarize_algo_at_step(f"pmcc_{arm}_150k", EVOLVE_150K_TASKS, (0, 1, 2), max_step=EVOLVE_BUDGET)
                for arm in VALID_PMCC_V3_ARMS
            },
        }
        out_p = RESULTS_DIR / "pmcc_v3_evolve_150k_summary.json"
        out_p.write_text(json.dumps(summary, indent=2))
        print(f"\nEvolution 45/45 completed in {time.perf_counter() - t0:.1f}s!", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        return

    jobs = []
    idx = 0
    for task in ALL_TASKS:
        for seed in (0, 1, 2):
            jobs.append((idx, args.algo_name, args.arm, task, seed, None, None, True))
            idx += 1
    print(f"Launching 24/24 canonical PMCC v3 benchmark ({args.algo_name}, arm={args.arm}) across {NUM_GPUS} GPUs...", flush=True)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            r = fut.result()
            print(
                f"[{i:2d}/24] {r['algo']:16s} | {r['task']:22s} | s{r['seed']} | gpu={r['gpu']} | {r['status']} ({r['sec']}s)",
                flush=True,
            )
    print(f"24/24 completed in {time.perf_counter() - t0:.1f}s. Running intelligence & 5-horizon R^2 + steerability audit...", flush=True)
    audit = run_pmcc_v3_intelligence_audit(args.algo_name)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
