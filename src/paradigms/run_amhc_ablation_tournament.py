"""
Parallel 8-GPU Controlled First-Principles Ablation Tournament for AMHC (`64` runs = `4 arms x 8 tasks x 2 seeds @ 300k`).

Tests:
  1. `arm0_heuristic_ref`: Hand-coded optimistic `y_N >= y_1` gate + coarse SymExp Q + 32D SysID + kin_decoder.
  2. `arm1_learned_horizon_cv`: Learned 4-Horizon Spectrum + Control-Variate Off-Policy Debiasing + Empirical-Bayes & Learned Meta-Gate `w_h^*(x,a)`.
  3. `arm2_shift_equivariant_adv`: + Unified Shift-Equivariant Residual-SymExp Decomposition `Q(x,a) = V(x) + s_A * tilde_A(x,a)`.
  4. `arm3_amhc_full`: + Energy-Matched SimBaV2 Zero-JEPA D-PSR (`Conv1d(k=4)`) + Smooth Epistemic Valence + Surprise-Gated Runtime System 2/3.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path("/data/jiefeng/agent-exploration/rl")
RESULTS_DIR = ROOT / "results"
ARMS = (
    "arm0_heuristic_ref",
    "arm1_learned_horizon_cv",
    "arm2_shift_equivariant_adv",
    "arm3_amhc_full",
)
TASKS = (
    "humanoid",
    "dmc_humanoid_walk",
    "mw_drawer_open",
    "mw_peg_insert",
    "dmc_cartpole_sparse",
    "hopper_delayed50",
    "walker2d_posonly",
    "halfcheetah_latentphys",
)
SEEDS = (0, 1)
BUDGET = 300_000
NUM_GPUS = 8


def run_one_job(job: Tuple[int, str, str, int]) -> Dict[str, Any]:
    job_idx, arm, task, seed = job
    gpu_id = job_idx % NUM_GPUS
    algo_name = f"amhc_abl_{arm}"
    out_json = RESULTS_DIR / algo_name / f"{task}_seed{seed}.json"
    if out_json.exists():
        try:
            data = json.loads(out_json.read_text())
            if data.get("checkpoints") and data["checkpoints"][-1]["step"] == BUDGET:
                return {"status": "cached", "arm": arm, "task": task, "seed": seed, "gpu": gpu_id}
        except Exception:
            pass

    log_dir = RESULTS_DIR / "amhc_ablation_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{arm}__{task}__s{seed}.log"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["MUJOCO_GL"] = "egl"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    cmd = [
        str(ROOT / ".venv/bin/python"),
        "-m",
        "src.paradigms.amhc_control",
        "--arm",
        arm,
        "--algo-name",
        algo_name,
        "--task",
        task,
        "--seed",
        str(seed),
        "--budget",
        str(BUDGET),
        "--eval-interval",
        "25000",
    ]
    t0 = time.perf_counter()
    with open(log_file, "w") as lf:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = round(time.perf_counter() - t0, 1)
    return {
        "status": "ok" if proc.returncode == 0 else f"err_{proc.returncode}",
        "arm": arm,
        "task": task,
        "seed": seed,
        "gpu": gpu_id,
        "sec": dt,
    }


def summarize_results() -> Dict[str, Any]:
    summary: Dict[str, Any] = {"budget_steps": BUDGET, "seeds": list(SEEDS), "arms": {}}
    for arm in ARMS:
        algo_name = f"amhc_abl_{arm}"
        arm_dict: Dict[str, Any] = {}
        task_finals: List[float] = []
        for task in TASKS:
            finals, peaks, aulcs, stabs, succs = [], [], [], [], []
            ws_list, b1_list, ep_list = [], [], []
            for seed in SEEDS:
                p = RESULTS_DIR / algo_name / f"{task}_seed{seed}.json"
                if not p.exists():
                    continue
                d = json.loads(p.read_text())
                cks = d["checkpoints"]
                steps = np.array([c["step"] for c in cks], dtype=np.float64)
                iqms = np.array([c["iqm_return"] for c in cks], dtype=np.float64)
                fin = float(iqms[-1])
                pk = float(np.max(iqms))
                aulc = float(np.trapezoid(iqms, steps) / max(steps[-1], 1.0))
                stab = float(fin / max(pk, 1e-6)) if pk > 0 else 1.0
                finals.append(fin)
                peaks.append(pk)
                aulcs.append(aulc)
                stabs.append(stab)
                if "success_rate" in cks[-1]:
                    succs.append(float(cks[-1]["success_rate"]))
                em = d.get("extra_metrics", {})
                if "final_w_horizons" in em:
                    ws_list.append(em["final_w_horizons"])
                if "final_b1_sq" in em:
                    b1_list.append(float(em["final_b1_sq"]))
                if "final_lam_ep" in em:
                    ep_list.append(float(em["final_lam_ep"]))
            if finals:
                m_fin = float(np.mean(finals))
                task_finals.append(m_fin)
                rec: Dict[str, Any] = {
                    "n_seeds": len(finals),
                    "final_iqm_mean": round(m_fin, 2),
                    "final_iqm_std": round(float(np.std(finals)), 2),
                    "peak_iqm_mean": round(float(np.mean(peaks)), 2),
                    "aulc_mean": round(float(np.mean(aulcs)), 2),
                    "stability_ratio": round(float(np.mean(stabs)), 3),
                    "seed_finals": [round(x, 1) for x in finals],
                }
                if succs:
                    rec["success_rate_mean"] = round(float(np.mean(succs)), 3)
                if ws_list:
                    rec["learned_w_horizons"] = [round(float(x), 4) for x in np.mean(np.array(ws_list), axis=0)]
                if b1_list:
                    rec["learned_b1_sq"] = round(float(np.mean(b1_list)), 4)
                if ep_list:
                    rec["learned_lam_ep"] = round(float(np.mean(ep_list)), 4)
                arm_dict[task] = rec
        summary["arms"][arm] = arm_dict
    out_path = RESULTS_DIR / "amhc_ablation_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    jobs: List[Tuple[int, str, str, int]] = []
    idx = 0
    # Interleave tasks & arms across GPUs 0..7 so heavy and light physics balance evenly!
    for task in TASKS:
        for seed in SEEDS:
            for arm in ARMS:
                jobs.append((idx, arm, task, seed))
                idx += 1

    print(f"Launching {len(jobs)} controlled AMHC ablation runs across {NUM_GPUS} GPUs...", flush=True)
    t0 = time.perf_counter()
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(run_one_job, j) for j in jobs]
        done_cnt = 0
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            done_cnt += 1
            if res["status"] not in ("ok", "cached"):
                failures.append(res)
            if done_cnt % 8 == 0 or done_cnt == len(jobs) or res["status"] not in ("ok", "cached"):
                print(
                    f"[{done_cnt:2d}/{len(jobs)}] {res['arm']:28s} | {res['task']:22s} | s{res['seed']} | "
                    f"gpu={res['gpu']} | {res['status']} ({res.get('sec', 0)}s)",
                    flush=True,
                )

    summary = summarize_results()
    print(f"\nCompleted {len(jobs)} jobs in {time.perf_counter() - t0:.1f}s (failures={len(failures)}).", flush=True)
    for task in TASKS:
        row = [f"{summary['arms'][a].get(task, {}).get('final_iqm_mean', -1):8.1f}" for a in ARMS]
        w3 = summary["arms"]["arm3_amhc_full"].get(task, {}).get("learned_w_horizons", [])
        print(f"  {task:22s}: " + " | ".join(row) + f"   w_amhc={w3}", flush=True)


if __name__ == "__main__":
    main()
