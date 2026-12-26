"""
Flagship Community-Recognized Hard Benchmark Suite (`HumanoidBench` HBench-Hard 61-DoF + `DMC-Hard` 38-DoF Dog)
(`src/eval/flagship_hard_benchmarks.py`).

Evaluates zero-tuning, out-of-the-box generalization of our parameter-free paradigm (`v8_pmcc_paramfree` — zero
action-shift penalty, zero empirical `0.25` stem damping, zero empirical `0.08` variance floor) head-to-head
against ICML-2025 `SimBaV2-SAC` (`UTD = 0.25`, 2x more gradient updates) and `PPO+GAE` across the community's
most widely recognized hard continuous-control suites (`SimBaV2` ICML 2025, `FastTD3` 2025, `BRO` NeurIPS 2024,
`TD-MPC2` ICLR 2024):
  1. `HBench-Hard` + Whole-Body Door (`HumanoidBench`, 61-DoF Unitree H1 + Twin 20-DoF Shadow Hands, 151D-177D obs / 61D act, 1M steps):
     - `hb_h1hand_walk`, `hb_h1hand_run`, `hb_h1hand_stair`, `hb_h1hand_sit_hard`, `hb_h1hand_balance_hard`, `hb_h1hand_door`
  2. `DMC-Hard` 38-DoF Pharaoh Hound Dog (`223D` obs / `38D` act, 1M steps):
     - `dmc_dog_trot`, `dmc_dog_walk`, `dmc_dog_stand` (complementing `dmc_dog_run` & `dmc_humanoid_run` in `heldout_2026_hard`)

Leaves `src/envs/suite.py` and `src/eval/protocol.py` 100% untouched on disk.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from src.eval import protocol
from src.eval.external_robotics_2m_benchmark import PPOCompatibleGPUVecEnv, StandardizedGPUBatchEnv
from src.eval.external_robotics_generalization import (
    DMC_HARD_DOG_EXTRA_TASKS,
    EXTERNAL_SPECS,
    HBENCH_HARD_6_TASKS,
    register_external_runtime_hooks,
)

ROOT = Path("/data/jiefeng/agent-exploration/rl")
DEFAULT_RESULTS_DIR = ROOT / "results" / "flagship_hard_benchmarks"
DEFAULT_Tasks = list(HBENCH_HARD_6_TASKS) + list(DMC_HARD_DOG_EXTRA_TASKS)


def count_live_workers_per_gpu() -> Dict[int, int]:
    """Count all live training worker slots per GPU across all active sweeps so GPUs never overload."""
    slots: Dict[int, int] = {g: 0 for g in range(8)}
    my_uid = os.getuid()
    proc_root = Path("/proc")
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == os.getpid():
            continue
        try:
            if entry.stat().st_uid != my_uid:
                continue
            raw_cmd = (entry / "cmdline").read_bytes().decode("utf-8", errors="ignore")
            parts = [x for x in raw_cmd.split("\x00") if x]
            is_sweep_w = ("src.paradigms.run_pmcc_clean_sweep" in parts) and ("--worker" in parts)
            is_ext_w = ("src.eval.external_robotics_2m_benchmark" in parts) and ("worker" in parts)
            is_flag_w = ("src.eval.flagship_hard_benchmarks" in parts) and ("worker" in parts)
            if not (is_sweep_w or is_ext_w or is_flag_w):
                continue
            t_name = ""
            if "--task" in parts:
                ti = parts.index("--task")
                if ti + 1 < len(parts):
                    t_name = parts[ti + 1]
            raw_env = (entry / "environ").read_bytes().decode("utf-8", errors="ignore")
            gpu_id = None
            for kv in raw_env.split("\x00"):
                if kv.startswith("CUDA_VISIBLE_DEVICES="):
                    val = kv.split("=", 1)[1].strip()
                    if val and val.split(",")[0].isdigit():
                        gpu_id = int(val.split(",")[0])
                    break
            if gpu_id is not None and 0 <= gpu_id < 8:
                slots[gpu_id] += 2 if t_name.startswith("ms3_") else 1
        except Exception:
            continue
    return slots


def run_flagship_worker(
    algo: str,
    task: str,
    seed: int,
    budget: int,
    eval_interval: int,
    results_root: Path,
) -> None:
    register_external_runtime_hooks()
    results_root.mkdir(parents=True, exist_ok=True)

    if algo == "pmcc_final":
        from src.paradigms.pmcc_final import PMCCFinalConfig, train_pmcc_final

        # Exact canonical 8-env, UTD=0.125, B=512 off-policy configuration (ZERO task-specific hyperparameter tuning!)
        cfg = PMCCFinalConfig(
            algo_name="pmcc_final",
            batch_size=512,
            num_envs=8,
            update_every_env_steps=16,
            iters_per_update=2,
            recent_window_per_env=3_000,
        )
        train_pmcc_final(
            task_id=task,
            seed=seed,
            cfg=cfg,
            max_steps_override=budget,
            eval_interval_override=eval_interval,
            save_result=True,
            results_root=results_root,
            verbose=True,
            batch_env=None,
        )
    elif algo in ("v8_pmcc_paramfree", "v7_pmcc_final"):
        from src.paradigms.pmcc_clean import PMCCCleanConfig, train_pmcc_clean

        # Exact canonical 8-env, UTD=0.125, B=512 off-policy configuration (ZERO task-specific hyperparameter tuning!)
        cfg = PMCCCleanConfig(
            algo_name=algo,
            arm=algo,
            batch_size=512,
            num_envs=8,
            update_every_env_steps=16,
            iters_per_update=2,
            recent_window_per_env=3_000,
        )
        train_pmcc_clean(
            task_id=task,
            seed=seed,
            cfg=cfg,
            max_steps_override=budget,
            eval_interval_override=eval_interval,
            save_result=True,
            results_root=results_root,
            verbose=True,
            batch_env=None,
        )
    elif algo == "simbav2_sac":
        from src.baselines.simbav2_sac import make_simbav2_sac_scale_config, train_simbav2_sac

        b_env = StandardizedGPUBatchEnv(task, num_envs=16, base_seed=seed * 10_000 + 1)
        base_cfg = make_simbav2_sac_scale_config("1M", algo_name="simbav2_sac")
        cfg = replace(base_cfg, num_envs=16, collect_steps_per_env=1, utd=0.25, buffer_capacity=1_000_000)
        try:
            train_simbav2_sac(
                task_id=task,
                seed=seed,
                cfg=cfg,
                budget_override=budget,
                eval_interval_override=eval_interval,
                results_root=results_root,
                verbose=True,
                batch_env=b_env,
            )
        finally:
            b_env.close()
    elif algo == "ppo_gae":
        from src.baselines import ppo
        from src.baselines.ppo import PPOConfig, train_ppo

        def _make_vec(tid: str, num_envs: int, base_seed: int = 0, async_envs: bool = False):
            return PPOCompatibleGPUVecEnv(StandardizedGPUBatchEnv(tid, num_envs=num_envs, base_seed=base_seed))

        ppo.make_vec_env = _make_vec
        p_cfg = PPOConfig(num_envs=16, rollout_steps=128, minibatch_size=256, update_epochs=8)
        train_ppo(
            task_id=task,
            algo_name="ppo_gae",
            seed=seed,
            device="cuda",
            budget_override=budget,
            eval_interval_override=eval_interval,
            results_root=results_root,
            verbose=True,
            cfg=p_cfg,
        )
    else:
        raise ValueError(f"Unknown algo={algo}")


def summarize_flagship(tasks: List[str], algos: List[str], seeds: List[int], results_root: Path) -> Dict[str, Any]:
    register_external_runtime_hooks()
    summary: Dict[str, Any] = {"tasks": tasks, "algos": algos, "seeds": seeds, "results": {}}
    for algo in algos:
        summary["results"][algo] = {}
        for task in tasks:
            runs = [
                json.loads((results_root / algo / f"{task}_seed{s}.json").read_text())
                for s in seeds
                if (results_root / algo / f"{task}_seed{s}.json").exists()
            ]
            if not runs:
                continue
            iqms = [float(r["final_iqm_return"]) for r in runs]
            aulcs = [float(r["aulc_iqm_return"]) for r in runs]
            summary["results"][algo][task] = {
                "n_seeds": len(runs),
                "final_iqm_mean": round(float(np.mean(iqms)), 2),
                "final_iqm_std": round(float(np.std(iqms)), 2),
                "aulc_iqm_mean": round(float(np.mean(aulcs)), 2),
                "seed_final_iqms": [round(x, 2) for x in iqms],
            }
    out_fp = ROOT / "results" / "flagship_hard_benchmarks_summary.json"
    out_fp.write_text(json.dumps(summary, indent=2))
    print(f"[FLAGSHIP SUMMARY SAVED] {out_fp}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("suite", "worker", "summarize"), default="suite")
    ap.add_argument("--algo", type=str, default="pmcc_final")
    ap.add_argument("--algos", type=str, default="pmcc_final,simbav2_sac,ppo_gae")
    ap.add_argument("--task", type=str, default="hb_h1hand_walk")
    ap.add_argument("--tasks", type=str, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--budget", type=int, default=1_000_000)
    ap.add_argument("--eval-interval", type=int, default=100_000)
    ap.add_argument("--gpus", type=str, default="0,1,2,3,6,7")
    ap.add_argument("--max-gpu-slots", type=int, default=26)
    ap.add_argument("--max-own-workers", type=int, default=27)
    ap.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    args = ap.parse_args()

    res_root = Path(args.results_dir)
    if args.mode == "worker":
        run_flagship_worker(args.algo, args.task, args.seed, args.budget, args.eval_interval, res_root)
        return

    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()] if args.tasks else list(DEFAULT_Tasks)
    algos = [x.strip() for x in args.algos.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    if args.mode == "summarize":
        summarize_flagship(tasks, algos, seeds, res_root)
        return

    # Interleave tasks x algos x seeds so head-to-head curves appear simultaneously for every benchmark!
    pending: List[Tuple[str, str, int]] = []
    for task in tasks:
        for algo in algos:
            for s in seeds:
                out_fp = res_root / algo / f"{task}_seed{s}.json"
                if out_fp.exists():
                    print(f"[SKIP DONE] {algo} | {task} | s{s}", flush=True)
                else:
                    pending.append((algo, task, s))

    py_bin = str(ROOT / ".venv_hb/bin/python") if (ROOT / ".venv_hb/bin/python").exists() else str(ROOT / ".venv_ext/bin/python")
    log_dir = ROOT / "logs" / res_root.name
    log_dir.mkdir(parents=True, exist_ok=True)

    active: List[Tuple[subprocess.Popen[Any], Any, Tuple[str, str, int], int, float]] = []
    total = len(pending)
    done = 0
    print(f"[Flagship Hard Suite] Queued {total} x {args.budget:,}-step runs across GPUs {gpus} using {py_bin}", flush=True)

    while pending or active:
        still = []
        for proc, lf, jb, g, t0 in active:
            rc = proc.poll()
            if rc is None:
                still.append((proc, lf, jb, g, t0))
            else:
                lf.close()
                done += 1
                st = "OK" if rc == 0 else f"ERR({rc})"
                print(f"[{st} {done}/{total}] GPU={g} {jb[0]} | {jb[1]} | s{jb[2]} ({time.perf_counter()-t0:.1f}s)", flush=True)
        active = still

        if pending and len(active) < args.max_own_workers:
            live_slots = count_live_workers_per_gpu()
            while pending and len(active) < args.max_own_workers:
                best_g = min(gpus, key=lambda gg: live_slots.get(gg, 0))
                if live_slots.get(best_g, 0) + 1 > args.max_gpu_slots:
                    break
                algo, task, s = pending.pop(0)
                sp = EXTERNAL_SPECS[task]
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(best_g)
                env["PYTHONPATH"] = str(ROOT)
                env["MUJOCO_GL"] = "egl"
                env["OMP_NUM_THREADS"] = "1"
                env["MKL_NUM_THREADS"] = "1"
                lf_p = log_dir / f"{algo}__{task}__s{s}.log"
                lf = open(lf_p, "w")
                cmd = [
                    py_bin,
                    "-m",
                    "src.eval.flagship_hard_benchmarks",
                    "--mode",
                    "worker",
                    "--algo",
                    algo,
                    "--task",
                    task,
                    "--seed",
                    str(s),
                    "--budget",
                    str(int(sp.budget_steps)),
                    "--eval-interval",
                    str(int(sp.eval_interval)),
                    "--results-dir",
                    str(res_root),
                ]
                p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
                active.append((p, lf, (algo, task, s), best_g, time.perf_counter()))
                live_slots[best_g] = live_slots.get(best_g, 0) + 1
                print(f"[LAUNCH] GPU={best_g} {algo} | {task} | s{s} (budget={sp.budget_steps})", flush=True)

        if pending or active:
            time.sleep(5.0)

    summarize_flagship(tasks, algos, seeds, res_root)


if __name__ == "__main__":
    main()
