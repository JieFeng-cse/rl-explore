"""
Dynamic Multi-GPU `ICL-C3` Factorial Ablation, Evolution & Full Benchmark Runner
(`src/paradigms/run_iclc3_evolution.py`).

Features:
  - Continuously queries `nvidia-smi` before dispatching every job to utilize ALL available free GPUs
    automatically (respecting GPUs occupied by external user processes, while immediately expanding onto
    any GPU whose external memory usage drops below 4,000 MiB).
  - Supports three modes:
      1. `wave1_ablation`: 4-arm (`iclc3_notimer_local`, `iclc3_ctx_mem_attn`, `iclc3_chunk_only`, `iclc3_full`)
         controlled factorial across `adroit_hand_door` (750k, 32-env), `ms3_stack_cube` (500k, 128-env PhysX 5),
         `hopper_delayed50` (150k), `humanoid` (200k), and `halfcheetah_latentphys` (150k).
      2. `external_2m`: Full `2,000,000`-step zero-tuning external modern robotics suite (`ms3_pick_cube`,
         `ms3_stack_cube`, `ms3_peg_insert_side`, `adroit_hand_door`) for direct leaderboard comparison
         against `pmcc_u_2m`, `simbav2_sac_2m`, and `ppo_gae_2m`.
      3. `canonical_8task`: Full `24 / 24` canonical 8-task x 3-seed benchmark suite.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import numpy as np

from src.eval import protocol
from src.eval.external_robotics_2m_benchmark import StandardizedGPUBatchEnv
from src.eval.external_robotics_generalization import (
    EXTERNAL_SPECS,
    make_external_or_suite_env,
    register_external_runtime_hooks,
)
from src.paradigms.icl_c3 import ICLC3Config, VALID_ICLC3_ARMS, train_iclc3
from src.paradigms.icl_c3_v2 import ICLC3V2Config, train_iclc3_v2


class CPUAsyncBatchEnv:
    """
    Multi-core CPU `AsyncVectorEnv` (`autoreset_mode=SAME_STEP`) for BOTH `ManiSkill3` (`CPUGymWrapper`,
    `ignore_terminations=True`) and `AdroitHandDoor` (`PR #220 fix`), utilizing our 256 CPU cores
    with ZERO `PhysxGpuSystem` CUDA stream lock on shared GPUs!
    """

    def __init__(self, task_id: str, num_envs: int = 32, base_seed: int = 0):
        self.task_id = task_id
        self.num_envs = int(num_envs)
        self.base_seed = int(base_seed)
        fns = [(lambda r=i: make_external_or_suite_env(task_id, seed=self.base_seed + r * 997)) for i in range(self.num_envs)]
        self._venv = gym.vector.AsyncVectorEnv(fns, context="forkserver")
        self._venv.autoreset_mode = gym.vector.AutoresetMode.SAME_STEP
        self.single_observation_space = self._venv.single_observation_space
        self.single_action_space = self._venv.single_action_space
        self.obs_dim = int(self.single_observation_space.shape[0])
        self.act_dim = int(self.single_action_space.shape[0])

    def reset(self, seed: Optional[Any] = None):
        s_arg = (
            [self.base_seed + i * 997 for i in range(self.num_envs)]
            if seed is None
            else (seed if isinstance(seed, (list, tuple)) else [int(seed) + i * 997 for i in range(self.num_envs)])
        )
        obs_np, _ = self._venv.reset(seed=s_arg)
        return np.asarray(obs_np, dtype=np.float32)

    def step(self, act_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a = np.clip(np.asarray(act_np, dtype=np.float32), -1.0, 1.0)
        robs, rew, term_b, trunc_b, infos = self._venv.step(a)
        robs = np.asarray(robs, dtype=np.float32)
        rew = np.asarray(rew, dtype=np.float32)
        term_b = np.asarray(term_b, dtype=bool)
        trunc_b = np.asarray(trunc_b, dtype=bool)
        done_b = np.logical_or(term_b, trunc_b)
        nobs = robs.copy()
        if np.any(done_b) and "final_obs" in infos:
            fmask = infos.get("_final_obs", done_b)
            for i in np.flatnonzero(fmask):
                ii = int(i)
                if infos["final_obs"][ii] is not None:
                    nobs[ii] = np.asarray(infos["final_obs"][ii], dtype=np.float32)
        return nobs, robs, rew, term_b.astype(np.float32), done_b

    def close(self) -> None:
        self._venv.close()

ROOT = Path("/data/jiefeng/agent-exploration/rl")
WAVE1_ROOT = protocol.RESULTS_ROOT / "iclc3_wave1"
EXT_2M_ROOT = protocol.RESULTS_ROOT / "external_robotics_2m"


def query_available_gpus(our_pids: Set[int], max_ext_mem_mib: int = 4096) -> List[int]:
    """Return all GPU indices that have < `max_ext_mem_mib` used by non-owned processes."""
    try:
        gpu_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        proc_out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return [3]

    uuid_to_idx: Dict[str, int] = {}
    total_used: Dict[int, int] = {}
    for line in gpu_out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            idx = int(parts[0])
            uuid_to_idx[parts[1]] = idx
            total_used[idx] = int(float(parts[2]))

    ext_used: Dict[int, int] = {idx: 0 for idx in total_used}
    if proc_out:
        for line in proc_out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and parts[0] in uuid_to_idx:
                idx = uuid_to_idx[parts[0]]
                pid = int(parts[1])
                mem = int(float(parts[2]))
                if pid not in our_pids:
                    ext_used[idx] = ext_used.get(idx, 0) + mem

    avail = [idx for idx in sorted(total_used.keys()) if ext_used.get(idx, total_used[idx]) < max_ext_mem_mib]
    return avail if avail else [3]


def run_worker(
    mode: str,
    algo_name: str,
    arm: str,
    task: str,
    seed: int,
    budget: Optional[int],
    eval_interval: Optional[int],
    utd: float = 0.125,
) -> None:
    register_external_runtime_hooks()
    is_ext = task in EXTERNAL_SPECS

    if mode == "wave1_ablation":
        out_root = WAVE1_ROOT
    elif mode == "v2_verify_150k":
        out_root = protocol.RESULTS_ROOT / "iclc3_v2_verify_150k"
    elif mode in ("external_2m", "v2_external_2m"):
        out_root = EXT_2M_ROOT
    else:
        out_root = protocol.RESULTS_ROOT
    out_root.mkdir(parents=True, exist_ok=True)

    if arm == "iclc3_v2":
        if is_ext:
            if task.startswith("ms3_"):
                n_envs = 128
                b_env_v2: Any = StandardizedGPUBatchEnv(task, num_envs=n_envs, base_seed=seed * 10_000 + 1)
            else:
                n_envs = 32
                b_env_v2 = CPUAsyncBatchEnv(task, num_envs=n_envs, base_seed=seed * 10_000 + 1)
            iters = max(1, int(round(n_envs * utd)))
            cfg_v2 = ICLC3V2Config(
                algo_name=algo_name,
                num_envs=n_envs,
                update_every_env_steps=n_envs,
                iters_per_update=iters,
                recent_window_per_env=2_500,
            )
            train_iclc3_v2(
                task_id=task,
                seed=seed,
                cfg=cfg_v2,
                max_steps_override=budget,
                eval_interval_override=eval_interval,
                results_root=out_root,
                verbose=True,
                batch_env=b_env_v2,
            )
        else:
            iters = max(1, int(round(16 * utd)))
            cfg_v2 = ICLC3V2Config(
                algo_name=algo_name,
                num_envs=8,
                update_every_env_steps=16,
                iters_per_update=iters,
            )
            train_iclc3_v2(
                task_id=task,
                seed=seed,
                cfg=cfg_v2,
                max_steps_override=budget,
                eval_interval_override=eval_interval,
                results_root=out_root,
                verbose=True,
            )
        return

    if is_ext:
        if task.startswith("ms3_"):
            n_envs = 128
            b_env: Any = StandardizedGPUBatchEnv(task, num_envs=n_envs, base_seed=seed * 10_000 + 1)
        else:
            n_envs = 32
            b_env = CPUAsyncBatchEnv(task, num_envs=n_envs, base_seed=seed * 10_000 + 1)
        iters = max(1, int(round(n_envs * utd)))
        cfg = ICLC3Config(
            algo_name=algo_name,
            arm=arm,
            num_envs=n_envs,
            update_every_env_steps=n_envs,
            iters_per_update=iters,
            recent_window_per_env=2_000,
        )
        train_iclc3(
            task_id=task,
            seed=seed,
            cfg=cfg,
            max_steps_override=budget,
            eval_interval_override=eval_interval,
            results_root=out_root,
            verbose=True,
            batch_env=b_env,
        )
    else:
        iters = max(1, int(round(16 * utd)))
        cfg = ICLC3Config(
            algo_name=algo_name,
            arm=arm,
            num_envs=8,
            update_every_env_steps=16,
            iters_per_update=iters,
        )
        train_iclc3(
            task_id=task,
            seed=seed,
            cfg=cfg,
            max_steps_override=budget,
            eval_interval_override=eval_interval,
            results_root=out_root,
            verbose=True,
        )


def summarize_results(out_root: Path, algos: List[str], tasks: List[str], seeds: List[int], summary_path: Path) -> Dict[str, Any]:
    register_external_runtime_hooks()
    summary: Dict[str, Any] = {"algos": algos, "tasks": tasks, "seeds": seeds, "results": {}}
    for algo in algos:
        summary["results"][algo] = {}
        for task in tasks:
            agg = protocol.aggregate_task_results(algo, task, results_root=out_root)
            if agg is None:
                continue
            runs = [
                json.loads((out_root / algo / f"{task}_seed{s}.json").read_text())
                for s in seeds
                if (out_root / algo / f"{task}_seed{s}.json").exists()
            ]
            iqms = [float(r["final_iqm_return"]) for r in runs]
            succs = [float(r["final_success_rate"]) for r in runs if r.get("final_success_rate", -1.0) >= 0.0]
            peak_succs = [
                max(float(c.get("success_rate", 0.0)) for c in r["checkpoints"])
                for r in runs
                if r.get("checkpoints")
            ]
            w_hs = [r.get("extra_metrics", {}).get("final_w_horizons") for r in runs if r.get("extra_metrics")]
            summary["results"][algo][task] = {
                "n_seeds": len(runs),
                "final_iqm_mean": round(float(np.mean(iqms)), 2) if iqms else 0.0,
                "final_iqm_std": round(float(np.std(iqms)), 2) if iqms else 0.0,
                "aulc_mean": round(float(agg["aulc_mean"]), 2),
                "final_success_rate_mean": round(float(np.mean(succs)), 4) if succs else None,
                "peak_success_rate_mean": round(float(np.mean(peak_succs)), 4) if peak_succs else None,
                "seed_final_iqms": [round(v, 2) for v in iqms],
                "seed_final_succs": [round(v, 4) for v in succs],
                "w_horizons": w_hs,
            }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved summary -> {summary_path}", flush=True)
    return summary


def orchestrate_jobs(
    mode: str,
    jobs: List[Tuple[str, str, str, int, int, int, float]],
    out_root: Path,
    slots_per_gpu: int = 7,
) -> None:
    """
    `jobs` entries: `(algo_name, arm, task, seed, budget, eval_interval, utd)`.
    Dynamically schedules across all currently available GPUs without touching externally occupied GPUs.
    """
    log_dir = ROOT / "logs" / f"iclc3_{mode}"
    log_dir.mkdir(parents=True, exist_ok=True)
    py_bin = str(ROOT / ".venv_ext" / "bin" / "python")

    pending: List[Tuple[str, str, str, int, int, int, float]] = []
    for job in jobs:
        algo_name, _, task, seed, budget, _, _ = job
        out_f = out_root / algo_name / f"{task}_seed{seed}.json"
        if out_f.exists():
            try:
                d = json.loads(out_f.read_text())
                if d.get("checkpoints") and int(d["checkpoints"][-1]["step"]) == int(budget):
                    print(f"[SKIP DONE] {algo_name} | {task} | s{seed}", flush=True)
                    continue
            except Exception:
                pass
        pending.append(job)

    running: List[Tuple[subprocess.Popen, int, Tuple[str, str, str, int, int, int, float], Any, float]] = []
    done_cnt = len(jobs) - len(pending)
    total_cnt = len(jobs)
    t_start = time.perf_counter()

    while pending or running:
        # Reap finished child processes
        still_running = []
        for proc, gpu_id, job, log_f, t_j in running:
            ret = proc.poll()
            if ret is None:
                still_running.append((proc, gpu_id, job, log_f, t_j))
            else:
                log_f.close()
                done_cnt += 1
                algo_name, arm, task, seed, _, _, _ = job
                dt = time.perf_counter() - t_j
                status = "OK" if ret == 0 else f"ERR({ret})"
                print(
                    f"[{status} {done_cnt}/{total_cnt}] GPU={gpu_id} {algo_name} | {task} | s{seed} ({dt:.1f}s)",
                    flush=True,
                )
        running = still_running

        if pending:
            our_pids = {p.pid for p, _, _, _, _ in running}
            avail_gpus = query_available_gpus(our_pids)
            gpu_loads = {g: 0 for g in avail_gpus}
            for _, g, j_run, _, _ in running:
                t_r = j_run[2]
                c_r = slots_per_gpu if t_r.startswith("ms3_") else (2 if t_r == "adroit_hand_door" else 1)
                gpu_loads[g] = gpu_loads.get(g, 0) + c_r

            launched_any = False
            idx_p = 0
            while idx_p < len(pending):
                cand_job = pending[idx_p]
                t_c = cand_job[2]
                # `ms3_*` PhysX5 GPU sim gets exclusive GPU (`cost = slots_per_gpu`) -> full 2,500+ SPS, zero stream lock!
                # Pure MuJoCo jobs (`adroit` cost=2, `canonical` cost=1) pack concurrently on shared GPUs at full speed!
                w_cost = slots_per_gpu if t_c.startswith("ms3_") else (2 if t_c == "adroit_hand_door" else 1)
                elig_gpus = [g for g in avail_gpus if gpu_loads.get(g, 0) + w_cost <= slots_per_gpu]
                if not elig_gpus:
                    idx_p += 1
                    continue
                best_g = min(elig_gpus, key=lambda g: gpu_loads.get(g, 0))
                next_job = pending.pop(idx_p)
                algo_name, arm, task, seed, budget, eval_int, utd = next_job
                lf_path = log_dir / f"{algo_name}__{task}__s{seed}.log"
                lf = open(lf_path, "w")
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(best_g)
                env["PYTHONPATH"] = str(ROOT)
                env["OMP_NUM_THREADS"] = "1"
                cmd = [
                    py_bin,
                    "-m",
                    "src.paradigms.run_iclc3_evolution",
                    "--worker",
                    "--mode",
                    mode,
                    "--algo-name",
                    algo_name,
                    "--arm",
                    arm,
                    "--task",
                    task,
                    "--seed",
                    str(seed),
                    "--budget",
                    str(budget),
                    "--eval-interval",
                    str(eval_int),
                    "--utd",
                    str(utd),
                ]
                proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
                running.append((proc, best_g, next_job, lf, time.perf_counter()))
                gpu_loads[best_g] = gpu_loads.get(best_g, 0) + w_cost
                launched_any = True
                print(
                    f"[LAUNCH] GPU={best_g} (avail={avail_gpus}) {algo_name} ({arm}) | {task} | s{seed} budget={budget}",
                    flush=True,
                )
            if not launched_any and running:
                time.sleep(4.0)
        elif running:
            time.sleep(4.0)

    print(f"All {total_cnt} jobs finished in {(time.perf_counter() - t_start)/60.0:.2f} min.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument(
        "--mode",
        type=str,
        default="wave1_ablation",
        choices=["wave1_ablation", "external_2m", "canonical_8task", "v2_evolve_all", "v2_external_2m", "v2_verify_150k"],
    )
    ap.add_argument("--algo-name", type=str, default="iclc3_full")
    ap.add_argument("--arm", type=str, default="iclc3_full", choices=(*VALID_ICLC3_ARMS, "iclc3_v2"))
    ap.add_argument("--task", type=str, default="adroit_hand_door")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=750_000)
    ap.add_argument("--eval-interval", type=int, default=125_000)
    ap.add_argument("--utd", type=float, default=0.125)
    ap.add_argument("--slots-per-gpu", type=int, default=4)
    ap.add_argument(
        "--arms",
        type=str,
        default="iclc3_full,iclc3_chunk_only,iclc3_ctx_mem_attn,iclc3_notimer_local",
    )
    ap.add_argument("--tasks", type=str, default="")
    ap.add_argument("--seeds", type=str, default="0,1")
    args = ap.parse_args()

    if args.worker:
        run_worker(args.mode, args.algo_name, args.arm, args.task, args.seed, args.budget, args.eval_interval, args.utd)
        return

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    if args.mode == "wave1_ablation":
        # Fast multi-regime 150k factorial first (~20 min), followed immediately by AdroitHandDoor & ManiSkill3 StackCube!
        task_specs = [
            ("hopper_delayed50", 150_000, 50_000, 0.125),
            ("halfcheetah_latentphys", 150_000, 50_000, 0.125),
            ("mw_peg_insert", 150_000, 50_000, 0.125),
            ("humanoid", 150_000, 50_000, 0.125),
            ("adroit_hand_door", 600_000, 150_000, 0.125),
            ("ms3_stack_cube", 500_000, 125_000, 0.125),
        ]
        if args.tasks:
            keep = {t.strip() for t in args.tasks.split(",")}
            task_specs = [ts for ts in task_specs if ts[0] in keep]
        jobs = []
        for t_id, bud, ev_i, utd in task_specs:
            for arm in arms:
                for s in seeds:
                    jobs.append((arm, arm, t_id, s, bud, ev_i, utd))
        orchestrate_jobs("wave1_ablation", jobs, WAVE1_ROOT, slots_per_gpu=args.slots_per_gpu)
        summarize_results(
            WAVE1_ROOT,
            arms,
            [ts[0] for ts in task_specs],
            seeds,
            protocol.RESULTS_ROOT / "iclc3_wave1_summary.json",
        )
    elif args.mode == "external_2m":
        ext_tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else [
            "adroit_hand_door",
            "ms3_peg_insert_side",
            "ms3_stack_cube",
            "ms3_pick_cube",
        ]
        jobs = []
        for t_id in ext_tasks:
            for s in seeds:
                jobs.append((args.algo_name, args.arm, t_id, s, 2_000_000, 250_000, args.utd))
        orchestrate_jobs("external_2m", jobs, EXT_2M_ROOT, slots_per_gpu=args.slots_per_gpu)
        summarize_results(
            EXT_2M_ROOT,
            ["ppo_gae_2m", "simbav2_sac_2m", "pmcc_u_2m", args.algo_name],
            ["ms3_pick_cube", "ms3_stack_cube", "ms3_peg_insert_side", "adroit_hand_door"],
            seeds,
            protocol.RESULTS_ROOT / "external_robotics_2m_iclc3_summary.json",
        )
    elif args.mode == "canonical_8task":
        from src.envs.suite import ALL_TASKS, TASK_SPECS

        c_tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else list(ALL_TASKS)
        # Longest 500k tasks first
        c_tasks = sorted(c_tasks, key=lambda t: -TASK_SPECS[t].budget_steps)
        jobs = []
        for t_id in c_tasks:
            sp = TASK_SPECS[t_id]
            for s in seeds:
                jobs.append((args.algo_name, args.arm, t_id, s, sp.budget_steps, sp.eval_interval, args.utd))
        orchestrate_jobs("canonical_8task", jobs, protocol.RESULTS_ROOT, slots_per_gpu=args.slots_per_gpu)
        summarize_results(
            protocol.RESULTS_ROOT,
            ["pmcc_u", args.algo_name],
            c_tasks,
            seeds,
            protocol.RESULTS_ROOT / f"{args.algo_name}_canonical_summary.json",
        )
    elif args.mode == "v2_evolve_all":
        # Unified Wave-2 `ICL-C3-v2` Campaign across ALL available 98GB Blackwell GPUs:
        #   1. Launch `adroit_hand_door` 2M (`s0, s1`, UTD=0.25) IMMEDIATELY on GPUs 0 & 1!
        #   2. Concurrently run fast `150k` verification gate (`mw_peg_insert`, `humanoid`, `hopper_delayed50`, `halfcheetah_latentphys`)!
        #   3. Roll seamlessly into `2M` ManiSkill3 PhysX5 (`ms3_pick_cube`, `ms3_stack_cube`, `ms3_peg_insert_side`)!
        v150_root = protocol.RESULTS_ROOT / "iclc3_v2_verify_150k"
        v150_root.mkdir(parents=True, exist_ok=True)
        EXT_2M_ROOT.mkdir(parents=True, exist_ok=True)

        # Support mixed-root jobs by passing explicit mode per job via a thin multi-mode loop:
        mixed_jobs = [
            ("v2_external_2m", "iclc3_v2_2m", "iclc3_v2", "adroit_hand_door", 0, 2_000_000, 250_000, 0.25, EXT_2M_ROOT),
            ("v2_external_2m", "iclc3_v2_2m", "iclc3_v2", "adroit_hand_door", 1, 2_000_000, 250_000, 0.25, EXT_2M_ROOT),
            ("v2_verify_150k", "iclc3_v2_150k", "iclc3_v2", "mw_peg_insert", 0, 150_000, 50_000, 0.125, v150_root),
            ("v2_verify_150k", "iclc3_v2_150k", "iclc3_v2", "mw_peg_insert", 1, 150_000, 50_000, 0.125, v150_root),
            ("v2_verify_150k", "iclc3_v2_150k", "iclc3_v2", "humanoid", 0, 150_000, 50_000, 0.125, v150_root),
            ("v2_verify_150k", "iclc3_v2_150k", "iclc3_v2", "humanoid", 1, 150_000, 50_000, 0.125, v150_root),
            ("v2_verify_150k", "iclc3_v2_150k", "iclc3_v2", "hopper_delayed50", 0, 150_000, 50_000, 0.125, v150_root),
            ("v2_verify_150k", "iclc3_v2_150k", "iclc3_v2", "hopper_delayed50", 1, 150_000, 50_000, 0.125, v150_root),
            ("v2_verify_150k", "iclc3_v2_150k", "iclc3_v2", "halfcheetah_latentphys", 0, 150_000, 50_000, 0.125, v150_root),
            ("v2_verify_150k", "iclc3_v2_150k", "iclc3_v2", "halfcheetah_latentphys", 1, 150_000, 50_000, 0.125, v150_root),
            ("v2_external_2m", "iclc3_v2_2m", "iclc3_v2", "ms3_pick_cube", 0, 2_000_000, 250_000, 0.125, EXT_2M_ROOT),
            ("v2_external_2m", "iclc3_v2_2m", "iclc3_v2", "ms3_pick_cube", 1, 2_000_000, 250_000, 0.125, EXT_2M_ROOT),
            ("v2_external_2m", "iclc3_v2_2m", "iclc3_v2", "ms3_stack_cube", 0, 2_000_000, 250_000, 0.125, EXT_2M_ROOT),
            ("v2_external_2m", "iclc3_v2_2m", "iclc3_v2", "ms3_stack_cube", 1, 2_000_000, 250_000, 0.125, EXT_2M_ROOT),
            ("v2_external_2m", "iclc3_v2_2m", "iclc3_v2", "ms3_peg_insert_side", 0, 2_000_000, 250_000, 0.125, EXT_2M_ROOT),
            ("v2_external_2m", "iclc3_v2_2m", "iclc3_v2", "ms3_peg_insert_side", 1, 2_000_000, 250_000, 0.125, EXT_2M_ROOT),
        ]
        log_dir = ROOT / "logs" / "iclc3_v2_evolve"
        log_dir.mkdir(parents=True, exist_ok=True)
        py_bin = str(ROOT / ".venv_ext" / "bin" / "python")
        pending_m = []
        for mj in mixed_jobs:
            m_tag, a_name, _, t_id, s_id, bud, _, _, o_rt = mj
            out_f = o_rt / a_name / f"{t_id}_seed{s_id}.json"
            if out_f.exists():
                try:
                    d = json.loads(out_f.read_text())
                    if d.get("checkpoints") and int(d["checkpoints"][-1]["step"]) == int(bud):
                        print(f"[SKIP DONE] {a_name} | {t_id} | s{s_id}", flush=True)
                        continue
                except Exception:
                    pass
            pending_m.append(mj)

        running_m: List[Tuple[subprocess.Popen, int, Any, Any, float]] = []
        done_m = len(mixed_jobs) - len(pending_m)
        tot_m = len(mixed_jobs)
        t_s0 = time.perf_counter()
        slots = args.slots_per_gpu

        while pending_m or running_m:
            still = []
            for proc, g_id, mj, lf, tj in running_m:
                ret = proc.poll()
                if ret is None:
                    still.append((proc, g_id, mj, lf, tj))
                else:
                    lf.close()
                    done_m += 1
                    st = "OK" if ret == 0 else f"ERR({ret})"
                    print(f"[{st} {done_m}/{tot_m}] GPU={g_id} {mj[1]} | {mj[3]} | s{mj[4]} ({time.perf_counter()-tj:.1f}s)", flush=True)
            running_m = still

            if pending_m:
                our_pids = {p.pid for p, _, _, _, _ in running_m}
                avail_gpus = query_available_gpus(our_pids)
                gpu_loads = {g: 0 for g in avail_gpus}
                for _, g, jr, _, _ in running_m:
                    tr = jr[3]
                    cr = slots if tr.startswith("ms3_") else (2 if tr == "adroit_hand_door" else 1)
                    gpu_loads[g] = gpu_loads.get(g, 0) + cr

                launched = False
                ip = 0
                while ip < len(pending_m):
                    cj = pending_m[ip]
                    tc = cj[3]
                    wc = slots if tc.startswith("ms3_") else (2 if tc == "adroit_hand_door" else 1)
                    elig = [g for g in avail_gpus if gpu_loads.get(g, 0) + wc <= slots]
                    if not elig:
                        ip += 1
                        continue
                    bg = min(elig, key=lambda g: gpu_loads.get(g, 0))
                    nj = pending_m.pop(ip)
                    m_tag, a_name, arm_n, t_id, s_id, bud, ev_i, utd_v, _ = nj
                    lf_p = log_dir / f"{a_name}__{t_id}__s{s_id}.log"
                    lf = open(lf_p, "w")
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = str(bg)
                    env["PYTHONPATH"] = str(ROOT)
                    env["OMP_NUM_THREADS"] = "1"
                    cmd = [
                        py_bin, "-m", "src.paradigms.run_iclc3_evolution",
                        "--worker", "--mode", m_tag, "--algo-name", a_name, "--arm", arm_n,
                        "--task", t_id, "--seed", str(s_id), "--budget", str(bud),
                        "--eval-interval", str(ev_i), "--utd", str(utd_v),
                    ]
                    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
                    running_m.append((proc, bg, nj, lf, time.perf_counter()))
                    gpu_loads[bg] = gpu_loads.get(bg, 0) + wc
                    launched = True
                    print(f"[LAUNCH] GPU={bg} (avail={avail_gpus}) {a_name} | {t_id} | s{s_id} budget={bud} utd={utd_v}", flush=True)
                if not launched and running_m:
                    time.sleep(4.0)
            elif running_m:
                time.sleep(4.0)

        summarize_results(
            v150_root,
            ["iclc3_v2_150k"],
            ["mw_peg_insert", "humanoid", "hopper_delayed50", "halfcheetah_latentphys"],
            [0, 1],
            protocol.RESULTS_ROOT / "iclc3_v2_verify_150k_summary.json",
        )
        summarize_results(
            EXT_2M_ROOT,
            ["ppo_gae_2m", "simbav2_sac_2m", "pmcc_u_2m", "iclc3_v2_2m"],
            ["ms3_pick_cube", "ms3_stack_cube", "ms3_peg_insert_side", "adroit_hand_door"],
            [0, 1],
            protocol.RESULTS_ROOT / "external_robotics_2m_iclc3_v2_summary.json",
        )
        print(f"Wave-2 ICL-C3-v2 campaign completed in {(time.perf_counter()-t_s0)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
