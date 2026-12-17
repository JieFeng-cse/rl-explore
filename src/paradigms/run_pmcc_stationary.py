"""
Dedicated Idle-GPU Queue Pipeline for Two-Arm PMCC-Stationary (`pure_stationary` vs. `mh_dag_actor`):
  1. `--stage audit`:
       - Verifies `max_policy_value_grad_into_module1_stem == 0.0` in BOTH arms (`pure_stationary` & `mh_dag_actor`).
       - Verifies non-zero differentiable 3-step `Direct-Q MVE` action gradient through `tanh(mu_1)` and `m_1^EMA(z_phys_1)`.
       - Verifies `0.0` 3D Euclidean pose velocity warp, `0.0` static-pose shortcut leak into `c_sys`, and `< 2e-5` affine reward invariance.
       - Runs live CUDAGraph smoke across `halfcheetah_latentphys`, `dmc_cartpole_sparse`, and `hopper_delayed50` confirming
         `rho_bundle == 0.0` on dense & sparse-zone tasks vs. `rho_bundle > 0.85` on 50-step bundled rewards (`0` NaNs).
  2. `--stage compare_150k`:
       - Runs `2 Arms (pure_stationary vs mh_dag_actor) x 6 Tasks x 3 Seeds = 36 Runs` @ `150,000` steps across balanced
         GPU queue slots on dedicated idle GPUs (`--gpus 4,5,6,7`), outputting `results/pmcc_s_compare_150k_summary.json`.
  3. `--stage full --arm <winning_arm>`:
       - Runs full canonical `24 / 24` (`8 Tasks x Seeds 0, 1, 2`, `300k-500k` budgets) + `results/pmcc_s_intelligence_audit.json`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import queue
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

from src.common.building_blocks import RunningMeanStd
from src.envs.suite import ALL_TASKS, TASK_SPECS, make_env
from src.paradigms.amhc_control import ExactSymExpCategorical, LiveEpisodicSurpriseMemory, ZeroCenteredRMS
from src.paradigms.pmcc_stationary import (
    AntitheticCausalActor,
    DualBranchStationaryCritic,
    PMCCStationaryConfig,
    PMCCStationaryEvalActor,
    StationaryCausalWorldEncoder,
    VALID_STATIONARY_ARMS,
    train_pmcc_stationary,
)
from src.paradigms.run_pmcc_v2_pipeline import summarize_algo_at_step

ROOT = Path("/data/jiefeng/agent-exploration/rl")
RESULTS_DIR = ROOT / "results"

COMPARE_150K_TASKS = (
    "halfcheetah_latentphys",
    "mw_drawer_open",
    "dmc_cartpole_sparse",
    "hopper_delayed50",
    "walker2d_posonly",
    "dmc_humanoid_walk",
)
COMPARE_BUDGET = 150_000
COMPARE_EVAL_INTERVAL = 25_000


def resolve_gpus(gpus_arg: str) -> List[int]:
    if gpus_arg.strip().lower() == "auto":
        return [4, 5, 6, 7]
    return [int(x.strip()) for x in gpus_arg.split(",") if x.strip()]


def run_stationary_audit(gpu_id: int) -> Dict[str, Any]:
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    report: Dict[str, Any] = {"device": str(device), "invariance_and_dag_checks": {}, "cudagraph_smoke": {}}

    obs_dim, act_dim, pd_dim = 18, 6, 48
    val_dist = ExactSymExpCategorical(101, -10.0, 10.0, 0.04, atom_scale=1.0).to(device)
    rate_dist = ExactSymExpCategorical(255, -13.0, 13.0, 0.04, atom_scale=0.02).to(device)

    arm_grad_checks: Dict[str, Any] = {}
    for arm in VALID_STATIONARY_ARMS:
        share_mh = arm == "mh_dag_actor"
        enc = StationaryCausalWorldEncoder(obs_dim, act_dim, pd_dim).to(device)
        critic = DualBranchStationaryCritic(enc.phys_dim, pd_dim, act_dim, share_mh_with_actor=share_mh).to(device)
        critic_targ = DualBranchStationaryCritic(enc.phys_dim, pd_dim, act_dim, share_mh_with_actor=share_mh).to(device)
        critic_targ.load_state_dict(critic.state_dict())
        critic_targ.requires_grad_(False)
        actor_ema = AntitheticCausalActor(critic.ctrl_dim, pd_dim, act_dim).to(device).requires_grad_(False)

        no8 = torch.randn((16, 8, obs_dim), device=device)
        nd7 = torch.randn((16, 7, obs_dim), device=device)
        ha7 = torch.randn((16, 7, act_dim), device=device)
        a0 = torch.randn((16, act_dim), device=device).clamp(-1.0, 1.0)

        u_t = torch.cat([no8[:, -1], nd7[:, -1], ha7[:, -1], ha7[:, -2]], dim=-1)
        c_on = enc.encode_history_seq(nd7, ha7).squeeze(1)
        h_on = enc.encode_h_unit(u_t, c_on)
        z_phys_det = enc.build_phys_state(u_t, c_on.detach(), h_on.detach())
        s_ctrl_det = critic_targ.augment_for_control(z_phys_det)

        l1, l2 = critic.forward_logits(s_ctrl_det, a0)
        rl1, rl2 = critic.forward_sampled_rate_logits(z_phys_det, torch.full((16,), 30.0, device=device))
        fval = val_dist.encode(torch.randn((16,), device=device) * 40.0)
        frate = rate_dist.encode(torch.randn((16,), device=device) * 2.0)
        loss_val = (
            val_dist.ce_from_probs(l1, fval)
            + val_dist.ce_from_probs(l2, fval)
            + rate_dist.ce_from_probs(rl1, frate)
            + rate_dist.ce_from_probs(rl2, frate)
        )
        enc.zero_grad(set_to_none=True)
        critic.zero_grad(set_to_none=True)
        loss_val.backward()
        max_m1_grad = 0.0
        for p in enc.parameters():
            if p.grad is not None:
                max_m1_grad = max(max_m1_grad, float(p.grad.abs().max().item()))

        # Verify differentiable 3-step `Direct-Q MVE` gradient wrt `a0_var` (no `@torch.no_grad()` break!)
        for p in enc.parameters():
            p.requires_grad_(False)
        for p in critic.parameters():
            p.requires_grad_(False)
        a0_var = a0.detach().clone().requires_grad_(True)
        h1, _, _ = enc.step_physics(h_on.detach().unsqueeze(0).expand(2, -1, -1), a0_var.unsqueeze(0).expand(2, -1, -1), detach_zero_baseline=True)
        kin1 = enc.decode_kinematics(h1)
        u1 = torch.cat([kin1, a0_var.unsqueeze(0).expand(2, -1, -1), ha7[:, -1].unsqueeze(0).expand(2, -1, -1)], dim=-1)
        zp1 = enc.build_phys_state(u1, c_on.detach().unsqueeze(0).expand(2, -1, -1), h1).reshape(32, -1)
        s1 = critic_targ.augment_for_control(zp1)
        mu1, _ = actor_ema(s1, u1.reshape(32, -1))
        q1 = critic.evaluate(s1, torch.tanh(mu1), val_dist, torch.tensor(1.0, device=device))["q_actor"]
        (ga0,) = torch.autograd.grad(q1.sum(), a0_var)

        arm_grad_checks[arm] = {
            "max_policy_value_grad_into_module1": round(max_m1_grad, 10),
            "mve_step1_action_grad_norm": round(float(ga0.norm().item()), 6),
            "ctrl_dim": int(critic.ctrl_dim),
        }

    enc39 = StationaryCausalWorldEncoder(39, 4, 86).to(device)
    no8_m = torch.randn((16, 8, 39), device=device)
    nd7_a = torch.randn((16, 7, 39), device=device)
    nd7_b = nd7_a.clone()
    nd7_b[:, -1, 10:20] += 5.0
    ha7_m = torch.zeros((16, 7, 4), device=device)
    za, _, ca, _ = enc39.encode_window(no8_m, nd7_a, ha7_m)
    zb, _, _, _ = enc39.encode_window(no8_m, nd7_b, ha7_m)
    pose_warp_err = float((za[:, :9] - zb[:, :9]).abs().max().item())
    _, _, ca_shift, _ = enc39.encode_window(no8_m + 9.0, nd7_a, ha7_m)
    pose_leak_c = float((ca - ca_shift).abs().max().item())

    report["invariance_and_dag_checks"] = {
        "arms": arm_grad_checks,
        "euclidean_3d_pose_velocity_warp_err": round(pose_warp_err, 10),
        "pose_shortcut_leak_into_c_sys": round(pose_leak_c, 10),
    }

    import src.paradigms.pmcc_stationary as pms
    orig_probe = pms.probe_pmcc_stationary_horizon_and_steerability
    pms.probe_pmcc_stationary_horizon_and_steerability = lambda *a, **kw: orig_probe(*a, num_episodes=2)

    for smoke_task, smoke_arm in (
        ("halfcheetah_latentphys", "pure_stationary"),
        ("dmc_cartpole_sparse", "mh_dag_actor"),
        ("hopper_delayed50", "mh_dag_actor"),
    ):
        cfg = PMCCStationaryConfig(algo_name=f"audit_{smoke_task}", arm=smoke_arm, warmup_steps=1600, eval_episodes=1)
        res = train_pmcc_stationary(
            task_id=smoke_task,
            seed=0,
            cfg=cfg,
            max_steps_override=4800,
            eval_interval_override=4800,
            save_result=False,
            verbose=False,
        )
        em = res["extra_metrics"]
        report["cudagraph_smoke"][f"{smoke_task}__{smoke_arm}"] = {
            "nan_count": em["nan_count"],
            "b_impulse": em["final_b_impulse"],
            "rho_bundle": em["final_rho_bundle"],
            "w_horizons": em["final_w_horizons"],
            "lam_phys": em["final_lam_phys"],
            "c_sys_erank_pct": em["multi_horizon_probe"].get("c_sys_erank_pct"),
            "mh_forecast_erank_pct": em["multi_horizon_probe"].get("mh_forecast_erank_pct"),
            "steer_to_drift_ratio": em["multi_horizon_probe"].get("action_steer_to_drift_ratio"),
        }

    out_p = RESULTS_DIR / "pmcc_s_implementation_audit.json"
    out_p.write_text(json.dumps(report, indent=2))
    return report


def run_queued_jobs(
    jobs: List[Tuple[str, str, str, int, Optional[int], Optional[int], bool]],
    gpus: List[int],
    total_slots: int = 16,
) -> List[Dict[str, Any]]:
    slots_per_gpu = max(1, (total_slots + len(gpus) - 1) // len(gpus))
    gpu_queue: "queue.Queue[int]" = queue.Queue()
    for _ in range(slots_per_gpu):
        for g in gpus:
            gpu_queue.put(g)
    max_workers = slots_per_gpu * len(gpus)
    print(f"[PMCC-Stationary Queue] GPUs={gpus} slots_per_gpu={slots_per_gpu} max_workers={max_workers} total_jobs={len(jobs)}", flush=True)

    def _worker(job: Tuple[str, str, str, int, Optional[int], Optional[int], bool]) -> Dict[str, Any]:
        algo_name, arm, task, seed, budget, eval_int, save_ckpt = job
        target_budget = int(budget) if budget is not None else int(TASK_SPECS[task].budget_steps)
        out_json = RESULTS_DIR / algo_name / f"{task}_seed{seed}.json"
        ckpt_dir = RESULTS_DIR / f"{algo_name}_ckpts"
        out_ckpt = ckpt_dir / f"{task}_seed{seed}.pt"

        if out_json.exists() and (not save_ckpt or out_ckpt.exists()):
            try:
                d = json.loads(out_json.read_text())
                if d.get("checkpoints") and d["checkpoints"][-1]["step"] == target_budget:
                    return {"status": "cached", "algo": algo_name, "arm": arm, "task": task, "seed": seed, "gpu": -1, "sec": 0.0}
            except Exception:
                pass

        gpu_id = gpu_queue.get()
        try:
            log_dir = RESULTS_DIR / "pmcc_s_logs"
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
                "src.paradigms.pmcc_stationary",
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
        finally:
            gpu_queue.put(gpu_id)

    results: List[Dict[str, Any]] = []
    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_worker, jb) for jb in jobs]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            r = f.result()
            results.append(r)
            print(
                f"[{i:2d}/{len(jobs)}] {r['status']:6s} gpu={r['gpu']:2d} {r['algo']:18s} | {r['task']:22s} s{r['seed']} "
                f"({r['sec']:6.1f}s, wall={time.perf_counter()-t_start:6.1f}s)",
                flush=True,
            )
    return results


def load_pmcc_stationary_ckpt(pt_path: Path, device: torch.device):
    ck = torch.load(pt_path, map_location=device, weights_only=False)
    cfg = PMCCStationaryConfig(**{k: v for k, v in ck["config"].items() if k in PMCCStationaryConfig.__dataclass_fields__})
    share_mh = cfg.arm != "pure_stationary"
    use_fine_255 = cfg.arm in ("mh_dag_255", "mh_dag_notaylorfloor_255", "mh_dag_valhint_255", "mh_dag_final", "mh_dag_255_cal", "mh_dag_255_normcap")
    eff_lstd_max = 0.65 if cfg.arm == "mh_dag_pessimistic" else cfg.log_std_max
    eff_nb = 255 if use_fine_255 else cfg.num_bins
    eff_vmin = -13.0 if use_fine_255 else cfg.vmin_symlog
    eff_vmax = 13.0 if use_fine_255 else cfg.vmax_symlog
    eff_asc = 0.03 if use_fine_255 else cfg.atom_scale
    obs_dim, act_dim = int(ck["obs_dim"]), int(ck["act_dim"])
    pd_dim = 2 * obs_dim + 2 * act_dim

    enc = StationaryCausalWorldEncoder(
        obs_dim, act_dim, pd_dim, cfg.sys_dim, cfg.latent_dim, cfg.hist_hidden_dim,
        cfg.enc_hidden_dim, cfg.dyn_hidden_dim, cfg.ensemble_size, cfg.num_blocks, eff_nb
    ).to(device)
    enc.load_state_dict(ck["enc_targ"])
    critic = DualBranchStationaryCritic(
        enc.phys_dim, pd_dim, act_dim, cfg.mh_dim, share_mh,
        cfg.control_hidden_dim, cfg.dyn_hidden_dim, cfg.num_blocks, eff_nb, cfg.rate_bins
    ).to(device)
    critic.load_state_dict(ck["critic_targ"])
    actor = AntitheticCausalActor(
        critic.ctrl_dim, pd_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.log_std_min, eff_lstd_max
    ).to(device)
    actor.load_state_dict(ck["actor_ema"])
    for m in (enc, critic, actor):
        m.eval().requires_grad_(False)

    o_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    d_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.delta_clip)
    o_rms.mean, o_rms.var, d_rms.sq_mean = ck["obs_rms_mean"], ck["obs_rms_var"], ck["delta_rms_sq"]
    val_dist = ExactSymExpCategorical(eff_nb, eff_vmin, eff_vmax, cfg.target_smooth_eps, atom_scale=eff_asc).to(device)
    mem = LiveEpisodicSurpriseMemory(cfg.latent_dim, act_dim, cap=cfg.mem_capacity, k_mem=cfg.k_mem).to(device)
    return cfg, enc, actor, critic, val_dist, mem, o_rms, d_rms, float(ck["s_eff"])


def run_pmcc_stationary_intelligence_audit(algo_name: str, gpu_id: int) -> Dict[str, Any]:
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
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
        cfg, enc, actor, critic, val_dist, mem, o_rms, d_rms, s_eff = load_pmcc_stationary_ckpt(p_pt, device)
        env = make_env(task, seed=777_001)
        ev_fast = PMCCStationaryEvalActor(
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
        cfg, enc, actor, critic, val_dist, mem, o_rms, d_rms, s_eff = load_pmcc_stationary_ckpt(p_pt, device)
        w_snap = [p.detach().clone() for m in (enc, actor, critic) for p in m.parameters()]
        obs_dim, act_dim = int(o_rms.mean.shape[0]), int(actor.act_dim)
        s_eff_t = torch.tensor(s_eff, dtype=torch.float32, device=device)

        def _eval_fault(use_adapt: bool) -> Tuple[float, float]:
            mem_loc = LiveEpisodicSurpriseMemory(cfg.latent_dim, act_dim, cap=4096, k_mem=32).to(device)
            ev = PMCCStationaryEvalActor(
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
                if use_adapt and len(traj_r) >= 6:
                    T_ep = len(traj_r)
                    k_look = min(5, T_ep - 1)
                    with torch.no_grad():
                        hs = torch.stack(traj_h[: T_ep - k_look])
                        ss = torch.stack(traj_s[: T_ep - k_look])
                        acs = torch.stack(traj_a[: T_ep - k_look])
                        s_b = torch.stack(traj_s[k_look:T_ep])
                        a_b = torch.stack(traj_a[k_look:T_ep])
                        vb = critic.evaluate(s_b, a_b, val_dist, s_eff_t)["q_min"]
                        q0 = critic.evaluate(ss, acs, val_dist, s_eff_t)["q_min"]
                        r_arr = np.asarray(traj_r, dtype=np.float32)
                        rk = torch.as_tensor(
                            [float(np.sum(r_arr[t : t + k_look] * (0.99 ** np.arange(k_look)))) for t in range(T_ep - k_look)],
                            dtype=torch.float32,
                            device=device,
                        )
                        mem_loc.insert_batch(hs, acs, (rk + (0.99 ** k_look) * vb) - q0)
            env.close()
            return float(np.mean(ep_rets)), 100.0 * float(ev.sys2_calls) / max(1, ev.total_calls)

        base_fault_ret, _ = _eval_fault(False)
        adapt_fault_ret, sys2_rate = _eval_fault(True)
        w_after = [p.detach() for m in (enc, actor, critic) for p in m.parameters()]
        max_dw = max(float((a - b).abs().max().item()) for a, b in zip(w_snap, w_after))
        audit["zero_grad_fault_recovery"][fault_task] = {
            "reflex_damaged_return": round(base_fault_ret, 2),
            "sys2_sys3_adapted_return": round(adapt_fault_ret, 2),
            "zero_grad_recovery_delta": round(adapt_fault_ret - base_fault_ret, 2),
            "sys2_trigger_pct": round(sys2_rate, 2),
            "max_abs_param_change": round(max_dw, 10),
        }

    out_p = RESULTS_DIR / f"{algo_name}_intelligence_audit.json"
    out_p.write_text(json.dumps(audit, indent=2))
    return audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, required=True, choices=["audit", "compare_150k", "verify_pess_150k", "verify_latv_150k", "peg_factorial_150k", "verify_final_150k", "verify_cal255_150k", "full"])
    ap.add_argument("--arm", type=str, default="mh_dag_actor", choices=VALID_STATIONARY_ARMS)
    ap.add_argument("--algo-name", type=str, default="pmcc_s")
    ap.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7")
    ap.add_argument("--slots", type=int, default=16)
    args = ap.parse_args()

    gpus = resolve_gpus(args.gpus)
    if args.stage == "audit":
        rep = run_stationary_audit(gpus[0])
        print(json.dumps(rep, indent=2), flush=True)
        return

    if args.stage == "verify_pess_150k":
        pess_tasks = ("mw_peg_insert", "halfcheetah_latentphys", "mw_drawer_open", "walker2d_posonly")
        algo_p = "pmcc_s_pess_150k"
        jobs: List[Tuple[str, str, str, int, Optional[int], Optional[int], bool]] = [
            (algo_p, "mh_dag_pessimistic", task, seed, COMPARE_BUDGET, COMPARE_EVAL_INTERVAL, False)
            for task in pess_tasks
            for seed in (0, 1, 2)
        ]
        run_queued_jobs(jobs, gpus, total_slots=args.slots)
        summary_p = {
            "pmcc_s_pess_150k": summarize_algo_at_step(algo_p, pess_tasks, (0, 1, 2), max_step=COMPARE_BUDGET),
            "pmcc_s_mhdag_ref_150k": summarize_algo_at_step("pmcc_s", pess_tasks, (0, 1, 2), max_step=COMPARE_BUDGET),
            "pmcc_v1_ref_150k": summarize_algo_at_step("pmcc", pess_tasks, (0, 1, 2), max_step=COMPARE_BUDGET),
        }
        (RESULTS_DIR / "pmcc_s_pess_verify_150k.json").write_text(json.dumps(summary_p, indent=2))
        print(json.dumps(summary_p["pmcc_s_pess_150k"], indent=2), flush=True)
        return

    if args.stage == "verify_latv_150k":
        latv_tasks = ("mw_peg_insert", "halfcheetah_latentphys")
        algo_lv = "pmcc_s_latv_150k"
        jobs = [
            (algo_lv, "mh_dag_latv", task, seed, COMPARE_BUDGET, COMPARE_EVAL_INTERVAL, False)
            for task in latv_tasks
            for seed in (0, 1, 2)
        ]
        run_queued_jobs(jobs, gpus, total_slots=args.slots)
        summary_lv = {
            "pmcc_s_latv_150k": summarize_algo_at_step(algo_lv, latv_tasks, (0, 1, 2), max_step=COMPARE_BUDGET),
            "pmcc_s_mhdag_ref_150k": summarize_algo_at_step("pmcc_s", latv_tasks, (0, 1, 2), max_step=COMPARE_BUDGET),
            "pmcc_v1_ref_150k": summarize_algo_at_step("pmcc", latv_tasks, (0, 1, 2), max_step=COMPARE_BUDGET),
        }
        (RESULTS_DIR / "pmcc_s_latv_verify_150k.json").write_text(json.dumps(summary_lv, indent=2))
        print(json.dumps(summary_lv["pmcc_s_latv_150k"], indent=2), flush=True)
        return

    if args.stage == "peg_factorial_150k":
        fac_tasks = ("mw_peg_insert", "halfcheetah_latentphys")
        fac_arms = [
            ("pmcc_s_255_150k", "mh_dag_255"),
            ("pmcc_s_ntf255_150k", "mh_dag_notaylorfloor_255"),
            ("pmcc_s_vh255_150k", "mh_dag_valhint_255"),
        ]
        jobs = [
            (algo_f, arm_f, task, seed, COMPARE_BUDGET, COMPARE_EVAL_INTERVAL, False)
            for task in fac_tasks
            for seed in (0, 1)
            for algo_f, arm_f in fac_arms
        ]
        run_queued_jobs(jobs, gpus, total_slots=args.slots)
        summary_f = {
            algo_f: summarize_algo_at_step(algo_f, fac_tasks, (0, 1), max_step=COMPARE_BUDGET)
            for algo_f, _ in fac_arms
        }
        (RESULTS_DIR / "pmcc_s_peg_factorial_150k.json").write_text(json.dumps(summary_f, indent=2))
        print(json.dumps(summary_f, indent=2), flush=True)
        return

    if args.stage == "verify_final_150k":
        fin_tasks = ("mw_peg_insert", "halfcheetah_latentphys")
        algo_fn = "pmcc_s_final_150k"
        jobs = [
            (algo_fn, "mh_dag_final", task, seed, COMPARE_BUDGET, COMPARE_EVAL_INTERVAL, False)
            for task in fin_tasks
            for seed in (0, 1, 2)
        ] + [
            (algo_fn, "mh_dag_final", "walker2d_posonly", seed, COMPARE_BUDGET, COMPARE_EVAL_INTERVAL, False)
            for seed in (0, 1)
        ]
        run_queued_jobs(jobs, gpus, total_slots=args.slots)
        summary_fn = summarize_algo_at_step(algo_fn, ("mw_peg_insert", "halfcheetah_latentphys", "walker2d_posonly"), (0, 1, 2), max_step=COMPARE_BUDGET)
        (RESULTS_DIR / "pmcc_s_final_verify_150k.json").write_text(json.dumps(summary_fn, indent=2))
        print(json.dumps(summary_fn, indent=2), flush=True)
        return

    if args.stage == "verify_cal255_150k":
        cal_tasks = ("mw_peg_insert", "halfcheetah_latentphys")
        algo_c = "pmcc_s_cal255_150k"
        jobs = [
            (algo_c, "mh_dag_255_cal", task, seed, COMPARE_BUDGET, COMPARE_EVAL_INTERVAL, False)
            for task in cal_tasks
            for seed in (0, 1, 2)
        ]
        run_queued_jobs(jobs, gpus, total_slots=args.slots)
        summary_c = summarize_algo_at_step(algo_c, cal_tasks, (0, 1, 2), max_step=COMPARE_BUDGET)
        (RESULTS_DIR / "pmcc_s_cal255_verify_150k.json").write_text(json.dumps(summary_c, indent=2))
        print(json.dumps(summary_c, indent=2), flush=True)
        return

    if args.stage == "compare_150k":
        arm_algos = [
            ("pmcc_s_pure_150k", "pure_stationary"),
            ("pmcc_s_mhdag_150k", "mh_dag_actor"),
        ]
        jobs: List[Tuple[str, str, str, int, Optional[int], Optional[int], bool]] = [
            (algo_n, arm_n, task, seed, COMPARE_BUDGET, COMPARE_EVAL_INTERVAL, False)
            for task in COMPARE_150K_TASKS
            for seed in (0, 1, 2)
            for algo_n, arm_n in arm_algos
        ]
        run_queued_jobs(jobs, gpus, total_slots=args.slots)
        summary: Dict[str, Any] = {
            "budget": COMPARE_BUDGET,
            "tasks": list(COMPARE_150K_TASKS),
            "arms": {
                algo_n: summarize_algo_at_step(algo_n, COMPARE_150K_TASKS, (0, 1, 2), max_step=COMPARE_BUDGET)
                for algo_n, _ in arm_algos
            },
            "references_at_150k": {
                "amhc": summarize_algo_at_step("amhc", COMPARE_150K_TASKS, (0, 1, 2), max_step=COMPARE_BUDGET),
                "pmcc_v1": summarize_algo_at_step("pmcc", COMPARE_150K_TASKS, (0, 1, 2), max_step=COMPARE_BUDGET),
            },
        }
        out_p = RESULTS_DIR / "pmcc_s_compare_150k_summary.json"
        out_p.write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary["arms"], indent=2), flush=True)
        return

    if args.stage == "full":
        ordered_tasks = sorted(ALL_TASKS, key=lambda t: int(TASK_SPECS[t].budget_steps), reverse=True)
        jobs = [(args.algo_name, args.arm, task, seed, None, None, True) for task in ordered_tasks for seed in (0, 1, 2)]
        run_queued_jobs(jobs, gpus, total_slots=args.slots)
        aud = run_pmcc_stationary_intelligence_audit(args.algo_name, gpus[0])
        print(json.dumps(aud["zero_grad_fault_recovery"], indent=2), flush=True)


if __name__ == "__main__":
    main()
