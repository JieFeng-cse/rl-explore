"""
8-GPU Verification & Canonical Benchmark Pipeline for 3-Module PMCC-Unified (`src/paradigms/run_pmcc_unified.py`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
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
import torch.nn.functional as F

from src.common.building_blocks import RunningMeanStd
from src.envs.suite import ALL_TASKS, TASK_SPECS, make_env
from src.paradigms.amhc_control import (
    ExactSymExpCategorical,
    LiveEpisodicSurpriseMemory,
    LocallyLinearSimBaActor,
    ZeroCenteredRMS,
    scale_grad,
)
from src.paradigms.pmcc_unified import (
    PMCCUnifiedConfig,
    PMCCUnifiedEvalActor,
    PrecisionMultiHorizonCritic,
    UnifiedStationarySplitEncoder,
    VALID_UNIFIED_ARMS,
    train_pmcc_unified,
)
from src.paradigms.run_pmcc_v2_pipeline import summarize_algo_at_step

ROOT = Path("/data/jiefeng/agent-exploration/rl")
RESULTS_DIR = ROOT / "results"

VERIFY_150K_TASKS = (
    "mw_peg_insert",
    "halfcheetah_latentphys",
    "mw_drawer_open",
    "walker2d_posonly",
    "hopper_delayed50",
    "dmc_cartpole_sparse",
)
VERIFY_BUDGET = 150_000
VERIFY_EVAL_INTERVAL = 25_000


def run_unified_audit(gpu_id: int = 0) -> Dict[str, Any]:
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    cfg = PMCCUnifiedConfig(algo_name="pmcc_u_audit")

    obs_dim, act_dim = 39, 4
    pd_dim = 2 * obs_dim + 2 * act_dim
    enc = UnifiedStationarySplitEncoder(
        obs_dim, act_dim, pd_dim, cfg.sys_dim, cfg.mh_dim, cfg.hist_hidden_dim,
        cfg.enc_hidden_dim, cfg.dyn_hidden_dim, cfg.ensemble_size, cfg.num_blocks, cfg.num_bins, cfg.rate_bins,
    ).to(device)
    enc_targ = copy.deepcopy(enc).to(device).requires_grad_(False)
    critic = PrecisionMultiHorizonCritic(enc.ctrl_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.num_bins).to(device)
    val_dist = ExactSymExpCategorical(cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, cfg.target_smooth_eps).to(device)
    rate_dist = ExactSymExpCategorical(cfg.rate_bins, -cfg.rate_symlog_max, cfg.rate_symlog_max, cfg.target_smooth_eps, atom_scale=cfg.rate_atom_scale).to(device)

    B = 16
    no8 = torch.randn((B, 8, obs_dim), device=device)
    nd7 = torch.randn((B, 7, obs_dim), device=device)
    ha7 = torch.randn((B, 7, act_dim), device=device)
    a0 = torch.tanh(torch.randn((B, act_dim), device=device))

    # 1. Pose-shortcut invariance of `c_sys`
    no8_shift = no8.clone()
    no8_shift[:, -1] += 50.0
    _, _, c_a, _ = enc.encode_window(no8, nd7, ha7)
    _, _, c_b, _ = enc.encode_window(no8_shift, nd7, ha7)
    pose_leak = float((c_a - c_b).abs().max().item())

    # 2. Zero TD / value gradient leak into `c_sys` 7-step Conv1d stem
    sys_stem_params = (
        list(enc.hist_in.parameters())
        + list(enc.hist_in_norm.parameters())
        + list(enc.conv1.parameters())
        + list(enc.norm1.parameters())
        + list(enc.conv2.parameters())
        + list(enc.norm2.parameters())
        + list(enc.sys_proj.parameters())
    )
    for p in list(enc.parameters()) + list(critic.parameters()):
        if p.grad is not None:
            p.grad.zero_()

    _, z_on, c_on, zm_on = enc.encode_window(no8, nd7, ha7)
    s_targ, _, _, _ = enc_targ.encode_window(no8, nd7, ha7)
    ev_q = critic.evaluate(s_targ.detach(), a0, val_dist, torch.tensor(10.0, device=device))
    z_for_v = torch.cat([c_on.detach(), scale_grad(zm_on, cfg.v_grad_scale)], dim=-1)
    rl1, _ = enc.forward_v_rate_logits(z_for_v, torch.full((B,), 50.0, device=device))
    vcl1, _ = enc.predict_v_ctrl_logits(z_on.detach())
    v_loss = (
        val_dist.ce_from_probs(ev_q["l1"], val_dist.encode(torch.randn((B,), device=device)))
        + rate_dist.ce_from_probs(rl1, rate_dist.encode(torch.randn((B,), device=device)))
        + val_dist.ce_from_probs(vcl1, val_dist.encode(torch.randn((B,), device=device)))
    )
    v_loss.backward()
    max_val_grad_in_csys = max(
        float(p.grad.abs().max().item()) if p.grad is not None else 0.0 for p in sys_stem_params
    )

    assert pose_leak == 0.0
    assert max_val_grad_in_csys == 0.0
    report = {
        "device": str(device),
        "pose_shortcut_leak_into_c_sys": pose_leak,
        "max_value_grad_into_c_sys_stem": max_val_grad_in_csys,
        "ctrl_dim": enc.ctrl_dim,
        "latent_dim": enc.latent_dim,
    }
    (RESULTS_DIR / "pmcc_best_implementation_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return report


def run_gpu_queue(
    jobs: List[Tuple[str, str, str, int, Optional[int], Optional[int], bool]],
    gpu_ids: List[int],
    slots_per_gpu: int = 3,
) -> List[Dict[str, Any]]:
    log_dir = ROOT / "logs" / "pmcc_u"
    log_dir.mkdir(parents=True, exist_ok=True)

    gpu_queue: "queue.Queue[int]" = queue.Queue()
    for _ in range(slots_per_gpu):
        for g in gpu_ids:
            gpu_queue.put(g)

    max_workers = min(len(jobs), len(gpu_ids) * slots_per_gpu)

    def _worker(job: Tuple[str, str, str, int, Optional[int], Optional[int], bool]) -> Dict[str, Any]:
        algo_name, arm, task, seed, budget, eval_int, save_ckpt = job
        gpu_id = gpu_queue.get()
        try:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            env["MUJOCO_GL"] = "egl"
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"

            ckpt_dir = RESULTS_DIR / f"{algo_name}_ckpts"
            log_file = log_dir / f"{algo_name}_{task}_s{seed}.log"
            cmd = [
                str(ROOT / ".venv/bin/python"),
                "-m",
                "src.paradigms.pmcc_unified",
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


def load_pmcc_unified_ckpt(pt_path: Path, device: torch.device):
    ck = torch.load(pt_path, map_location=device, weights_only=False)
    cfg = PMCCUnifiedConfig(**{k: v for k, v in ck["config"].items() if k in PMCCUnifiedConfig.__dataclass_fields__})
    obs_dim, act_dim = int(ck["obs_dim"]), int(ck["act_dim"])
    pd_dim = 2 * obs_dim + 2 * act_dim

    enc = UnifiedStationarySplitEncoder(
        obs_dim, act_dim, pd_dim, cfg.sys_dim, cfg.mh_dim, cfg.hist_hidden_dim,
        cfg.enc_hidden_dim, cfg.dyn_hidden_dim, cfg.ensemble_size, cfg.num_blocks, cfg.num_bins, cfg.rate_bins,
    ).to(device)
    enc.load_state_dict(ck["enc_targ"])

    critic = PrecisionMultiHorizonCritic(enc.ctrl_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.num_bins).to(device)
    critic.load_state_dict(ck["critic_targ"])

    actor = LocallyLinearSimBaActor(
        enc.ctrl_dim, pd_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.log_std_min, cfg.log_std_max
    ).to(device)
    actor.load_state_dict(ck["actor_ema"])

    for m in (enc, critic, actor):
        m.eval().requires_grad_(False)

    o_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    d_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.delta_clip)
    o_rms.mean, o_rms.var, d_rms.sq_mean = ck["obs_rms_mean"], ck["obs_rms_var"], ck["delta_rms_sq"]
    val_dist = ExactSymExpCategorical(cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, cfg.target_smooth_eps, atom_scale=cfg.atom_scale).to(device)
    mem = LiveEpisodicSurpriseMemory(enc.latent_dim, act_dim, cap=cfg.mem_capacity, k_mem=cfg.k_mem).to(device)
    return cfg, enc, critic, actor, val_dist, mem, o_rms, d_rms, float(ck["s_eff"])


def run_pmcc_unified_intelligence_audit(algo_name: str, gpu_id: int = 0) -> Dict[str, Any]:
    if torch.cuda.is_available():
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
        cfg, enc, critic, actor, val_dist, mem, o_rms, d_rms, s_eff = load_pmcc_unified_ckpt(p_pt, device)
        env = make_env(task, seed=777_001)
        ev_fast = PMCCUnifiedEvalActor(
            enc, critic, actor, val_dist, mem, o_rms, d_rms,
            int(env.observation_space.shape[0]), int(env.action_space.shape[0]),
            cfg.history_len, cfg.obs_clip, cfg.delta_clip, device, s_eff, use_sys2=False, record_z=False,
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
        cfg, enc, critic, actor, val_dist, mem, o_rms, d_rms, s_eff = load_pmcc_unified_ckpt(p_pt, device)
        w_snap = [p.detach().clone() for m in (enc, critic, actor) for p in m.parameters()]
        obs_dim, act_dim = int(o_rms.mean.shape[0]), int(actor.act_dim)
        s_eff_t = torch.tensor(s_eff, dtype=torch.float32, device=device)

        def _eval_fault(use_adapt: bool) -> Tuple[float, float]:
            mem_loc = LiveEpisodicSurpriseMemory(enc.latent_dim, act_dim, cap=4096, k_mem=32).to(device)
            ev = PMCCUnifiedEvalActor(
                enc, critic, actor, val_dist, mem_loc, o_rms, d_rms,
                obs_dim, act_dim, cfg.history_len, cfg.obs_clip, cfg.delta_clip, device,
                s_eff, use_sys2=use_adapt, record_z=use_adapt,
            )
            env = make_env(fault_task, seed=888_001)
            ep_rets = []
            for ep in range(8):
                obs, _ = env.reset(seed=888_001 + ep * 97)
                ev.reset_episode()
                traj_z, traj_s, traj_a, traj_r = [], [], [], []
                tot_r = 0.0
                for _ in range(1000):
                    a = ev.act(obs)
                    if use_adapt and ev.last_z is not None and ev.last_s_ctrl is not None:
                        traj_z.append(torch.as_tensor(ev.last_z, device=device))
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
                        zs = torch.stack(traj_z[: T_ep - k_look])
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
                        mem_loc.insert_batch(zs, acs, (rk + (0.99 ** k_look) * vb) - q0)
            env.close()
            return float(np.mean(ep_rets)), 100.0 * float(ev.sys2_calls) / max(1, ev.total_calls)

        base_fault_ret, _ = _eval_fault(False)
        adapt_fault_ret, sys2_rate = _eval_fault(True)
        w_after = [p.detach() for m in (enc, critic, actor) for p in m.parameters()]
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
    print(json.dumps(audit, indent=2), flush=True)
    return audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, required=True, choices=("audit", "verify_150k", "full", "intel_only"))
    ap.add_argument("--algo-name", type=str, default="pmcc_u")
    ap.add_argument("--arm", type=str, default="pmcc_best", choices=VALID_UNIFIED_ARMS)
    ap.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7")
    ap.add_argument("--slots-per-gpu", type=int, default=3)
    ap.add_argument("--tasks", type=str, default=None)
    args = ap.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    if args.stage == "audit":
        run_unified_audit(gpu_ids[0])
        return

    if args.stage == "verify_150k":
        task_list = tuple(x.strip() for x in args.tasks.split(",") if x.strip()) if args.tasks else VERIFY_150K_TASKS
        algo_tag = f"{args.algo_name}_150k"
        jobs = [
            (algo_tag, args.arm, task, seed, VERIFY_BUDGET, VERIFY_EVAL_INTERVAL, False)
            for task in task_list
            for seed in (0, 1, 2)
        ]
        run_gpu_queue(jobs, gpu_ids, slots_per_gpu=args.slots_per_gpu)
        summary = {
            algo_tag: summarize_algo_at_step(algo_tag, task_list, (0, 1, 2), max_step=VERIFY_BUDGET),
            "amhc_ref_150k": summarize_algo_at_step("amhc", task_list, (0, 1, 2), max_step=VERIFY_BUDGET),
            "pmcc_v1_ref_150k": summarize_algo_at_step("pmcc", task_list, (0, 1, 2), max_step=VERIFY_BUDGET),
        }
        out_p = RESULTS_DIR / f"{algo_tag}_verify_summary.json"
        out_p.write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)
        return

    if args.stage == "full":
        ordered_tasks = sorted(ALL_TASKS, key=lambda t: TASK_SPECS[t].budget_steps, reverse=True)
        jobs = [
            (args.algo_name, args.arm, task, seed, None, None, True)
            for task in ordered_tasks
            for seed in (0, 1, 2)
        ]
        run_gpu_queue(jobs, gpu_ids, slots_per_gpu=args.slots_per_gpu)
        run_pmcc_unified_intelligence_audit(args.algo_name, gpu_ids[0])
        return

    if args.stage == "intel_only":
        run_pmcc_unified_intelligence_audit(args.algo_name, gpu_ids[0])


if __name__ == "__main__":
    main()
