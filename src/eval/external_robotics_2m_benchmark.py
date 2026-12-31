"""
Multi-Million-Step (`2,000,000` Steps / Run) External Modern Robotics Generalization Benchmark
(`src/eval/external_robotics_2m_benchmark.py`).

Uses ManiSkill3's native NVIDIA PhysX 5.3.1 GPU simulation backend (`sim_backend="gpu"`, `num_envs = 128`,
~10,000 env_steps/sec!) and 32-worker `AsyncVectorEnv` on `28-DoF` `AdroitHandDoor-v1` to test whether
longer multi-million-step training (`2,000,000` steps = `40,000` episodes on `PickCube`/`StackCube`,
`20,000` episodes on `6-DoF` `PegInsertionSide`, `10,000` episodes on `28-DoF` `AdroitHandDoor`) unlocks
high task success rates out-of-the-box without task-specific hyperparameter tuning:
  - `ppo_gae_2m`     (`2M` steps, `num_envs = 128`)
  - `simbav2_sac_2m` (`2M` steps, `num_envs = 128`, `UTD = 0.25` -> `500,000` gradient updates)
  - `pmcc_u_2m`      (`2M` steps, `num_envs = 128`, `UTD = 0.125` -> `250,000` gradient updates, ZERO model tuning!)

Saves all results to `results/external_robotics_2m/` and summary to `results/external_robotics_2m_summary.json`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import replace
import json
import os
from pathlib import Path
import queue
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import numpy as np
import torch

from src.eval import protocol
from src.eval.external_robotics_generalization import (
    EXTERNAL_SPECS,
    make_external_or_suite_env,
    patch_ms3_push_t_headless_guard,
    patch_ms3_rotate_in_hand_nan_guard,
    register_external_runtime_hooks,
)

ROOT = Path("/data/jiefeng/agent-exploration/rl")
EXT_2M_ROOT = protocol.RESULTS_ROOT / "external_robotics_2m"


class StandardizedGPUBatchEnv:
    """
    High-throughput (`~10,000 steps/sec`) vectorized adapter supporting BOTH:
      1. `ManiSkillVectorEnv(..., sim_backend="gpu", ignore_terminations=True)` for PhysX 5 tasks, and
      2. `AsyncVectorEnv(..., autoreset_mode=SAME_STEP)` across multi-core CPUs for `28-DoF` `AdroitHandDoor-v1`.
    Exposes both the 5-tuple `StandardizedBatchEnv` API (`for PMCC-Unified & SimBaV2-SAC`) and Gymnasium 1.0+
    `SAME_STEP` VectorEnv API (`for PPO+GAE`).
    """

    def __init__(self, task_id: str, num_envs: int, base_seed: int = 0):
        self.task_id = task_id
        self.num_envs = int(num_envs)
        self.base_seed = int(base_seed)
        self.is_gpu_ms3 = task_id.startswith("ms3_")

        if self.is_gpu_ms3:
            import mani_skill.envs  # noqa: F401
            from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

            ms_map = {
                "ms3_pick_cube": ("PickCube-v1", "pd_ee_delta_pose"),
                "ms3_stack_cube": ("StackCube-v1", "pd_ee_delta_pose"),
                "ms3_peg_insert_side": ("PegInsertionSide-v1", "pd_ee_delta_pose"),
                "ms3_unitree_g1_place_apple": ("UnitreeG1PlaceAppleInBowl-v1", None),
                "ms3_unitree_g1_transport_box": ("UnitreeG1TransportBox-v1", None),
                "ms3_push_t": ("PushT-v1", "pd_ee_delta_pose"),
                "ms3_pull_cube_tool": ("PullCubeTool-v1", "pd_ee_delta_pose"),
                "ms3_lift_peg_upright": ("LiftPegUpright-v1", "pd_ee_delta_pose"),
                "ms3_poke_cube": ("PokeCube-v1", "pd_ee_delta_pose"),
                "ms3_rotate_valve": ("RotateValveLevel2-v1", None),
                "ms3_allegro_rotate_cube": ("RotateSingleObjectInHandLevel1-v1", None),
                "ms3_place_sphere": ("PlaceSphere-v1", "pd_ee_delta_pose"),
                "ms3_roll_ball": ("RollBall-v1", "pd_ee_delta_pose"),
            }
            eid, cm = ms_map[task_id]
            # Monotonic PhysX 5.3.1 GPUMemoryConfig floors (>= max across all 11 ManiSkill3 _default_sim_config specs
            # including UnitreeG1 2**22 contacts / 2**21 patches and AllegroHand 2**26 found_lost_pairs,
            # preventing mid-run contact/patch/heap/collision-stack overflows at num_envs=256).
            kw_ms: Dict[str, Any] = {
                "num_envs": self.num_envs,
                "obs_mode": "state",
                "sim_backend": "gpu",
                "render_backend": "none",
                "sim_config": {
                    "gpu_memory_config": {
                        "temp_buffer_capacity": 2**25,
                        "max_rigid_contact_count": 2**22,
                        "max_rigid_patch_count": 2**21,
                        "heap_capacity": 2**27,
                        "found_lost_pairs_capacity": 2**26,
                        "found_lost_aggregate_pairs_capacity": 2**19,
                        "total_aggregate_pairs_capacity": 2**19,
                        "collision_stack_size": 2**27,
                    }
                },
            }
            if cm is not None:
                kw_ms["control_mode"] = cm
            if task_id == "ms3_push_t":
                patch_ms3_push_t_headless_guard()
            raw = gym.make(eid, **kw_ms)
            patch_ms3_rotate_in_hand_nan_guard(raw)
            self._venv = ManiSkillVectorEnv(raw, auto_reset=True, ignore_terminations=True, record_metrics=False)
            self.single_observation_space = gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(int(np.prod(self._venv.single_observation_space.shape)),), dtype=np.float32
            )
            self.single_action_space = gym.spaces.Box(
                low=-1.0, high=1.0, shape=(int(np.prod(self._venv.single_action_space.shape)),), dtype=np.float32
            )
            self._device = self._venv.device
        else:
            fns = [(lambda r=i: make_external_or_suite_env(task_id, seed=self.base_seed + r * 997)) for i in range(self.num_envs)]
            self._venv = gym.vector.AsyncVectorEnv(
                fns,
                context="forkserver",
                autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
            )
            self.single_observation_space = self._venv.single_observation_space
            self.single_action_space = self._venv.single_action_space
            self._device = None

        self.obs_dim = int(self.single_observation_space.shape[0])
        self.act_dim = int(self.single_action_space.shape[0])
        self.autoreset_mode = gym.vector.AutoresetMode.SAME_STEP
        self.last_infos: Dict[str, Any] = {}

    def reset(self, seed: Optional[Any] = None, options: Optional[dict] = None):
        if self.is_gpu_ms3:
            s_int = self.base_seed if seed is None else (int(seed[0]) if isinstance(seed, (list, tuple)) else int(seed))
            obs_t, _ = self._venv.reset(seed=s_int)
            obs_np = obs_t.detach().cpu().numpy().astype(np.float32)
            if isinstance(seed, (list, tuple)):
                return obs_np, {}
            return obs_np
        else:
            s_arg = [self.base_seed + i * 997 for i in range(self.num_envs)] if seed is None else (
                seed if isinstance(seed, (list, tuple)) else [int(seed) + i * 997 for i in range(self.num_envs)]
            )
            obs_np, info = self._venv.reset(seed=s_arg)
            obs_np = np.asarray(obs_np, dtype=np.float32)
            if isinstance(seed, (list, tuple)):
                return obs_np, info
            return obs_np

    def step(self, act_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """5-tuple step `(nobs_before_reset, robs_after_reset, rew, term_float, done_bool)` for off-policy buffers."""
        a = np.clip(
            np.nan_to_num(np.asarray(act_np, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0),
            -1.0,
            1.0,
        )
        if self.is_gpu_ms3:
            a_t = torch.as_tensor(a, dtype=torch.float32, device=self._device)
            robs_t, rew_t, term_t, trunc_t, infos = self._venv.step(a_t)
            self.last_infos = infos if isinstance(infos, dict) else {}
            robs = robs_t.detach().cpu().numpy().astype(np.float32)
            rew = rew_t.detach().cpu().numpy().astype(np.float32).ravel()
            term_b = term_t.detach().cpu().numpy().astype(bool).ravel()
            trunc_b = trunc_t.detach().cpu().numpy().astype(bool).ravel()
            done_b = np.logical_or(term_b, trunc_b)
            nobs = robs.copy()
            if np.any(done_b) and "final_observation" in infos:
                fobs = infos["final_observation"].detach().cpu().numpy().astype(np.float32)
                nobs[done_b] = fobs[done_b]
            if not np.all(np.isfinite(rew)):
                rew = np.nan_to_num(rew, nan=0.0, posinf=0.0, neginf=0.0)
            if not np.all(np.isfinite(robs)):
                robs = np.nan_to_num(robs, nan=0.0, posinf=0.0, neginf=0.0)
            if not np.all(np.isfinite(nobs)):
                nobs = np.nan_to_num(nobs, nan=0.0, posinf=0.0, neginf=0.0)
            return nobs, robs, rew, term_b.astype(np.float32), done_b
        else:
            robs, rew, term_b, trunc_b, infos = self._venv.step(a)
            self.last_infos = infos if isinstance(infos, dict) else {}
            robs = np.asarray(robs, dtype=np.float32)
            rew = np.asarray(rew, dtype=np.float32)
            term_b = np.asarray(term_b, dtype=bool)
            trunc_b = np.asarray(trunc_b, dtype=bool)
            done_b = np.logical_or(term_b, trunc_b)
            nobs = robs.copy()
            if np.any(done_b) and "final_obs" in infos:
                fmask = infos.get("_final_obs", done_b)
                for i in range(self.num_envs):
                    if fmask[i] and infos["final_obs"][i] is not None:
                        nobs[i] = np.asarray(infos["final_obs"][i], dtype=np.float32)
            return nobs, robs, rew, term_b.astype(np.float32), done_b

    def close(self):
        self._venv.close()


class PPOCompatibleGPUVecEnv:
    """Exposes Gymnasium 1.0+ `SAME_STEP` VectorEnv `(next_obs, rew, term, trunc, infos)` directly to `train_ppo`."""

    def __init__(self, batch_env: StandardizedGPUBatchEnv):
        self._b = batch_env
        self.num_envs = batch_env.num_envs
        self.single_observation_space = batch_env.single_observation_space
        self.single_action_space = batch_env.single_action_space
        self.autoreset_mode = gym.vector.AutoresetMode.SAME_STEP

    def reset(self, seed: Optional[Any] = None, options: Optional[dict] = None):
        robs = self._b.reset(seed=seed if not isinstance(seed, list) else seed[0])
        if isinstance(robs, tuple):
            return robs
        return robs, {}

    def step(self, act_np: np.ndarray):
        nobs, robs, rew, term_f, done_b = self._b.step(act_np)
        term_b = term_f > 0.5
        trunc_b = np.logical_and(done_b, ~term_b)
        infos: Dict[str, Any] = {}
        if np.any(done_b):
            f_arr = np.empty((self.num_envs,), dtype=object)
            for i in range(self.num_envs):
                f_arr[i] = nobs[i] if done_b[i] else None
            infos["final_obs"] = f_arr
            infos["_final_obs"] = done_b
        return robs, rew, term_b, trunc_b, infos

    def close(self):
        self._b.close()


def run_2m_worker(
    algo: str,
    task: str,
    seed: int,
    budget: int = 2_000_000,
    eval_interval: int = 250_000,
    results_root: Path = EXT_2M_ROOT,
) -> None:
    register_external_runtime_hooks()
    results_root.mkdir(parents=True, exist_ok=True)
    n_envs = 128 if task.startswith("ms3_") else (32 if task.startswith("adroit_") else 16)

    if algo == "pmcc_u_2m":
        from src.paradigms.pmcc_unified import PMCCUnifiedConfig, train_pmcc_unified

        b_env = StandardizedGPUBatchEnv(task, num_envs=n_envs, base_seed=seed * 10_000 + 1)
        # Preserve EXACT canonical UTD = 0.125 (`iters / update_every = 16 / 128 = 0.125` or `4 / 32 = 0.125`)!
        cfg = PMCCUnifiedConfig(
            algo_name="pmcc_u_2m",
            arm="pmcc_best",
            num_envs=n_envs,
            update_every_env_steps=n_envs,
            iters_per_update=n_envs // 8,
            recent_window_per_env=2_000,
        )
        train_pmcc_unified(
            task_id=task,
            seed=seed,
            cfg=cfg,
            max_steps_override=budget,
            eval_interval_override=eval_interval,
            results_root=results_root,
            verbose=True,
            batch_env=b_env,
        )
    elif algo in ("pmcc_v7_2m", "pmcc_z9_paramfree_2m"):
        from src.paradigms.pmcc_clean import PMCCCleanConfig, train_pmcc_clean

        arm_name = "v7_pmcc_final" if algo == "pmcc_v7_2m" else "z9_paramfree_boot_var"
        b_env = StandardizedGPUBatchEnv(task, num_envs=n_envs, base_seed=seed * 10_000 + 1)
        utd_v = 0.25 if task.startswith("adroit_") else 0.125
        upd_ev = max(n_envs, 16)
        cfg = PMCCCleanConfig(
            algo_name=algo,
            arm=arm_name,
            batch_size=512,
            num_envs=n_envs,
            update_every_env_steps=upd_ev,
            iters_per_update=max(1, int(round(upd_ev * utd_v))),
            recent_window_per_env=max(250, min(3_000, 32_000 // max(n_envs, 1))),
        )
        train_pmcc_clean(
            task_id=task,
            seed=seed,
            cfg=cfg,
            max_steps_override=budget,
            eval_interval_override=eval_interval,
            results_root=results_root,
            verbose=True,
            batch_env=b_env,
        )
    elif algo == "simbav2_sac_2m":
        from src.baselines.simbav2_sac import make_simbav2_sac_scale_config, train_simbav2_sac

        b_env = StandardizedGPUBatchEnv(task, num_envs=n_envs, base_seed=seed * 10_000 + 1)
        base_cfg = make_simbav2_sac_scale_config("1M", algo_name="simbav2_sac_2m")
        # Give SimBaV2-SAC UTD = 0.25 (`500,000` gradient updates across 2M steps — 2x MORE updates than PMCC-Unified!)
        cfg = replace(base_cfg, num_envs=n_envs, collect_steps_per_env=1, utd=0.25, buffer_capacity=1_000_000)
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
    elif algo == "ppo_gae_2m":
        from src.baselines import ppo
        from src.baselines.ppo import PPOConfig, train_ppo

        def _make_gpu_ppo_vec(tid: str, num_envs: int, base_seed: int = 0, async_envs: bool = False):
            return PPOCompatibleGPUVecEnv(StandardizedGPUBatchEnv(tid, num_envs=num_envs, base_seed=base_seed))

        ppo.make_vec_env = _make_gpu_ppo_vec
        # Standard GPU-parallel PPO scaling (128 envs x 64 steps = 8192 batch, 512 minibatch)
        p_cfg = PPOConfig(num_envs=n_envs, rollout_steps=64, minibatch_size=512, update_epochs=8)
        train_ppo(
            task_id=task,
            algo_name="ppo_gae_2m",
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


def summarize_2m_suite(tasks: List[str], algos: List[str], seeds: List[int]) -> Dict[str, Any]:
    register_external_runtime_hooks()
    summary: Dict[str, Any] = {"budget_steps": 2_000_000, "tasks": tasks, "algos": algos, "results": {}}
    for algo in algos:
        summary["results"][algo] = {}
        for task in tasks:
            agg = protocol.aggregate_task_results(algo, task, results_root=EXT_2M_ROOT)
            if agg is None:
                continue
            runs = [
                json.loads((EXT_2M_ROOT / algo / f"{task}_seed{s}.json").read_text())
                for s in seeds
                if (EXT_2M_ROOT / algo / f"{task}_seed{s}.json").exists()
            ]
            iqm_finals = [float(r["final_iqm_return"]) for r in runs]
            succs = [float(r["final_success_rate"]) for r in runs if r.get("final_success_rate", -1.0) >= 0.0]
            peak_succs = [
                max(float(c.get("success_rate", 0.0)) for c in r["checkpoints"])
                for r in runs
                if r.get("checkpoints")
            ]
            summary["results"][algo][task] = {
                "n_seeds": len(runs),
                "final_iqm_mean": round(float(np.mean(iqm_finals)), 2) if iqm_finals else 0.0,
                "final_iqm_std": round(float(np.std(iqm_finals)), 2) if iqm_finals else 0.0,
                "final_16ep_mean": round(float(agg["final_mean"]), 2),
                "final_16ep_std": round(float(agg["final_std"]), 2),
                "aulc_mean": round(float(agg["aulc_mean"]), 2),
                "final_success_rate_mean": round(float(np.mean(succs)), 4) if succs else None,
                "peak_success_rate_mean": round(float(np.mean(peak_succs)), 4) if peak_succs else None,
                "seed_final_iqms": [round(v, 2) for v in iqm_finals],
                "seed_final_succs": [round(v, 4) for v in succs],
                "seed_peak_succs": [round(v, 4) for v in peak_succs],
                "curve": agg["curve"],
            }
    out_p = protocol.RESULTS_ROOT / "external_robotics_2m_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print("Saved 2M external robotics summary ->", out_p, flush=True)
    return summary


def launch_2m_suite(
    tasks: List[str],
    algos: List[str],
    seeds: List[int],
    gpus: List[int],
    slots_per_gpu: int = 3,
    budget: int = 2_000_000,
    eval_interval: int = 250_000,
) -> Dict[str, Any]:
    log_dir = ROOT / "logs" / "external_robotics_2m"
    log_dir.mkdir(parents=True, exist_ok=True)

    jobs: List[Tuple[str, str, int]] = []
    ordered_tasks = sorted(tasks, key=lambda t: (0 if "peg" in t else 1, t))
    for t in ordered_tasks:
        for a in algos:
            for s in seeds:
                out_f = EXT_2M_ROOT / a / f"{t}_seed{s}.json"
                if out_f.exists():
                    try:
                        d = json.loads(out_f.read_text())
                        if d.get("checkpoints") and d["checkpoints"][-1]["step"] >= budget:
                            print(f"[Cached 2M] {a:14s} | {t:20s} s{s}", flush=True)
                            continue
                    except Exception:
                        pass
                jobs.append((a, t, s))

    if not jobs:
        return summarize_2m_suite(tasks, algos, seeds)

    gpu_q: "queue.Queue[int]" = queue.Queue()
    for _ in range(slots_per_gpu):
        for g in gpus:
            gpu_q.put(g)

    max_workers = min(len(jobs), len(gpus) * slots_per_gpu)
    print(f"[External 2M Suite] Launching {len(jobs)} x {budget:,}-step runs across GPUs {gpus} (max_workers={max_workers})", flush=True)

    def _run_job(jb: Tuple[str, str, int]) -> Dict[str, Any]:
        algo, task, seed = jb
        gid = gpu_q.get()
        try:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gid)
            env["MUJOCO_GL"] = "egl"
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            cmd = [
                str(ROOT / ".venv_ext/bin/python"),
                "-m",
                "src.eval.external_robotics_2m_benchmark",
                "--mode",
                "worker",
                "--algo",
                algo,
                "--task",
                task,
                "--seed",
                str(seed),
                "--budget",
                str(budget),
                "--eval-interval",
                str(eval_interval),
            ]
            lf_path = log_dir / f"{algo}__{task}__s{seed}.log"
            t0 = time.perf_counter()
            with open(lf_path, "w") as lf:
                proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
            return {
                "status": "ok" if proc.returncode == 0 else f"err_{proc.returncode}",
                "algo": algo,
                "task": task,
                "seed": seed,
                "gpu": gid,
                "sec": round(time.perf_counter() - t0, 1),
            }
        finally:
            gpu_q.put(gid)

    t_all = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_job, jb) for jb in jobs]
        for idx, f in enumerate(concurrent.futures.as_completed(futs), 1):
            r = f.result()
            print(
                f"[{idx:2d}/{len(jobs)}] {r['status']:6s} gpu={r['gpu']} {r['algo']:14s} | {r['task']:20s} s{r['seed']} "
                f"({r['sec']:5.1f}s, wall={time.perf_counter()-t_all:5.1f}s)",
                flush=True,
            )

    return summarize_2m_suite(tasks, algos, seeds)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("suite", "worker", "summarize"), default="suite")
    ap.add_argument("--algo", type=str, default="pmcc_u_2m")
    ap.add_argument("--task", type=str, default="ms3_pick_cube")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=2_000_000)
    ap.add_argument("--eval-interval", type=int, default=250_000)
    ap.add_argument("--gpus", type=str, default="0,1,2,3,7")
    ap.add_argument("--tasks", type=str, default=None)
    ap.add_argument("--algos", type=str, default=None)
    ap.add_argument("--seeds", type=str, default="0,1")
    ap.add_argument("--slots-per-gpu", type=int, default=3)
    ap.add_argument("--results-dir", type=str, default=None)
    args = ap.parse_args()

    res_root = Path(args.results_dir) if args.results_dir else EXT_2M_ROOT
    EXT_2M_ROOT = res_root  # type: ignore[misc]
    tasks_all = [x.strip() for x in args.tasks.split(",") if x.strip()] if args.tasks else list(EXTERNAL_SPECS.keys())
    algos_all = (
        [x.strip() for x in args.algos.split(",") if x.strip()]
        if args.algos
        else [
            "ppo_gae_2m",
            "simbav2_sac_2m",
            "pmcc_u_2m",
            "pmcc_v7_2m",
            "pmcc_z9_paramfree_2m",
        ]
    )
    seed_list = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    gpu_list = [int(x) for x in args.gpus.split(",") if x.strip()]

    if args.mode == "worker":
        eff_bud = EXTERNAL_SPECS[args.task].budget_steps if (args.task in ("dmc_dog_run", "dmc_humanoid_run") and args.budget == 2_000_000) else args.budget
        eff_ev = EXTERNAL_SPECS[args.task].eval_interval if (args.task in ("dmc_dog_run", "dmc_humanoid_run") and args.eval_interval == 250_000) else args.eval_interval
        run_2m_worker(args.algo, args.task, args.seed, eff_bud, eff_ev, results_root=res_root)
    elif args.mode == "summarize":
        summarize_2m_suite(tasks_all, algos_all, seed_list)
    else:
        launch_2m_suite(
            tasks=tasks_all,
            algos=algos_all,
            seeds=seed_list,
            gpus=gpu_list,
            slots_per_gpu=args.slots_per_gpu,
            budget=args.budget,
            eval_interval=args.eval_interval,
        )
