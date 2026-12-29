"""
High-Parallelism Multi-GPU Orchestrator for `PMCC-Clean` (`src/paradigms/run_pmcc_clean_sweep.py`).

Utilizes all available `98 GB` Blackwell GPUs (dynamically detecting GPUs with `< 4,096 MiB` external
memory usage) and packs up to `10` concurrent `B=512` CUDAGraph workers per GPU (`40+` parallel jobs across
4 GPUs, `40 / 256` CPU cores) so full 4-arm x 5-regime x 2-seed causal isolation sweeps complete in one
single parallel wave (~10-12 minutes).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np

from src.envs.suite import ALL_TASKS, TASK_SPECS
from src.paradigms.pmcc_clean import PMCCCleanConfig, VALID_CLEAN_ARMS, train_pmcc_clean

SWEEP_5_TASKS = (
    "dmc_humanoid_walk",
    "hopper_delayed50",
    "mw_peg_insert",
    "humanoid",
    "halfcheetah_latentphys",
)


def query_available_gpus(min_free_mib: int = 18432) -> List[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        avail = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and int(parts[1]) >= min_free_mib:
                avail.append(int(parts[0]))
        return avail if avail else [0]
    except Exception:
        return [0]


def inspect_external_workers(exclude_pids: set[int]) -> tuple[Dict[int, int], int, set[int], set[int], set[tuple[str, str, int]]]:
    """
    Detect any live `src.paradigms.run_pmcc_clean_sweep --worker` OS processes not owned by this
    orchestrator instance so seamless queue handovers never overload a GPU, duplicate a live job, or kill running workers.
    """
    ext_slots: Dict[int, int] = {g: 0 for g in range(8)}
    ext_adroit = 0
    ext_canon_gpus: set[int] = set()
    ext_ms3_gpus: set[int] = set()
    ext_running_jobs: set[tuple[str, str, int]] = set()
    my_uid = os.getuid()
    proc_root = Path("/proc")
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in exclude_pids or pid == os.getpid():
            continue
        try:
            if entry.stat().st_uid != my_uid:
                continue
            raw_cmd = (entry / "cmdline").read_bytes().decode("utf-8", errors="ignore")
            parts = [x for x in raw_cmd.split("\x00") if x]
            if ("src.paradigms.run_pmcc_clean_sweep" not in parts) or ("--worker" not in parts):
                continue
            a_name = ""
            if "--arm" in parts:
                ai = parts.index("--arm")
                if ai + 1 < len(parts):
                    a_name = parts[ai + 1]
            t_name = ""
            if "--task" in parts:
                ti = parts.index("--task")
                if ti + 1 < len(parts):
                    t_name = parts[ti + 1]
            s_val = -1
            if "--seed" in parts:
                si = parts.index("--seed")
                if si + 1 < len(parts) and parts[si + 1].lstrip("-").isdigit():
                    s_val = int(parts[si + 1])
            if a_name and t_name and s_val >= 0:
                ext_running_jobs.add((a_name, t_name, s_val))
            raw_env = (entry / "environ").read_bytes().decode("utf-8", errors="ignore")
            gpu_id = None
            for kv in raw_env.split("\x00"):
                if kv.startswith("CUDA_VISIBLE_DEVICES="):
                    val = kv.split("=", 1)[1].strip()
                    if val and val.split(",")[0].isdigit():
                        gpu_id = int(val.split(",")[0])
                    break
            if gpu_id is not None and 0 <= gpu_id < 8:
                cost = 2 if t_name.startswith("ms3_") else 1
                ext_slots[gpu_id] += cost
                if t_name.startswith("adroit_"):
                    ext_adroit += 1
                elif t_name.startswith("ms3_"):
                    ext_ms3_gpus.add(gpu_id)
                elif t_name in TASK_SPECS or t_name.startswith("dmc_"):
                    ext_canon_gpus.add(gpu_id)
        except Exception:
            continue
    return ext_slots, ext_adroit, ext_canon_gpus, ext_ms3_gpus, ext_running_jobs


def aggregate_summary(results_dir: Path, arms: List[str], tasks: List[str], seeds: List[int], out_json: Path) -> None:
    summary: Dict[str, Any] = {"arms": arms, "tasks": tasks, "seeds": seeds, "results": {}}
    for arm in arms:
        summary["results"][arm] = {}
        for task in tasks:
            iqms, aulcs, succs, walls, alphas, agns, whs = [], [], [], [], [], [], []
            for s in seeds:
                fp = results_dir / arm / f"{task}_seed{s}.json"
                if not fp.exists():
                    continue
                d = json.loads(fp.read_text())
                iqms.append(float(d["final_iqm_return"]))
                aulcs.append(float(d["aulc_iqm_return"]))
                walls.append(float(d["wall_time_sec"]))
                sr = float(d.get("final_success_rate", -1.0))
                if sr >= 0.0:
                    succs.append(sr)
                ex = d.get("extra_metrics", {})
                if "final_alpha" in ex:
                    alphas.append(float(ex["final_alpha"]))
                if "actor_grad_norm" in ex:
                    agns.append(float(ex["actor_grad_norm"]))
                if "final_w_horizons" in ex:
                    whs.append(ex["final_w_horizons"])
            if iqms:
                summary["results"][arm][task] = {
                    "n_seeds": len(iqms),
                    "final_iqm_mean": round(float(np.mean(iqms)), 2),
                    "final_iqm_std": round(float(np.std(iqms)), 2),
                    "aulc_iqm_mean": round(float(np.mean(aulcs)), 2),
                    "final_success_rate_mean": round(float(np.mean(succs)), 4) if succs else None,
                    "mean_wall_sec": round(float(np.mean(walls)), 1),
                    "seed_final_iqms": [round(x, 2) for x in iqms],
                    "seed_final_succs": [round(x, 4) for x in succs],
                    "mean_final_alpha": round(float(np.mean(alphas)), 5) if alphas else None,
                    "mean_actor_grad_norm": round(float(np.mean(agns)), 4) if agns else None,
                    "w_horizons": whs,
                }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"[SUMMARY SAVED] {out_json}", flush=True)


def run_worker(args: argparse.Namespace) -> None:
    benv = None
    if args.task not in TASK_SPECS:
        from src.eval.external_robotics_2m_benchmark import StandardizedGPUBatchEnv
        from src.eval.external_robotics_generalization import register_external_runtime_hooks

        register_external_runtime_hooks()
        if args.task.startswith("ms3_") or args.task.startswith("adroit_"):
            benv = StandardizedGPUBatchEnv(args.task, num_envs=args.num_envs, base_seed=args.seed * 10_000 + 1)

    upd_every = args.iters_override if args.iters_override < 0 else max(args.num_envs, 16)
    if args.mode == "expand_bigbatch":
        # Constant-FLOP Mega-Batch Scaling: B=8192 with 1 fused CUDAGraph pass per 128 env steps
        # (64 samples/env-step for canonical, 128 samples/env-step for Adroit 2M; ~6.5 GB VRAM/worker, 8x fewer launches!)
        upd_every = 64 if args.task == "adroit_hand_door" else 128
        iters = 1
    else:
        upd_every = max(args.num_envs, 16)
        iters = max(1, int(round(upd_every * args.utd)))
    if args.arm in (
        "v5_rep_val_clean",
        "x1_no_v_rep",
        "x2_no_old_asym",
        "x3_no_mve_rollout",
        "x4_no_curiosity",
        "x5_1step_bellman",
        "v6_bellman_breakthrough",
        "y1_no_v_rep",
        "y2_no_crash_asym",
        "y3_no_mve_rollout",
        "y4_no_curiosity",
        "y5_1step_bellman",
        "v7_pmcc_final",
        "z1_no_sys_id",
        "z2_no_v_rep",
        "z3_no_crash_asym",
        "z4_no_mve_rollout",
        "z5_no_curiosity",
        "z6_1step_bellman",
        "z7_no_stem_damp",
        "z8_detach_sys_stem",
        "z9_paramfree_boot_var",
        "z10_zero_boot_floor",
        "v8_pmcc_paramfree",
        "p1_mpo_actor",
        "p2_oac_return",
        "p3_utd050",
        "v12_apex_fast",
        "v12_apex",
        "v13_traj_clean",
        "v13_apex",
        "v13_utd025_norm",
        "v14_apex",
        "v14_clean_enc",
        "v15_apex",
        "v15_clean_enc",
        "v16_apex",
        "v16_clean_enc",
        "v17_apex",
        "v17_clean_enc",
        "v18_apex",
        "v18_clean_enc",
    ):
        rec_win = max(250, min(3_000, 32_000 // max(args.num_envs, 1)))
    else:
        rec_win = 2_000 if args.num_envs >= 64 else 3_000
    cfg = PMCCCleanConfig(
        algo_name=args.arm,
        arm=args.arm,
        batch_size=args.batch_size,
        num_envs=args.num_envs,
        update_every_env_steps=upd_every,
        iters_per_update=iters,
        recent_window_per_env=rec_win,
        lr=args.lr,
    )
    train_pmcc_clean(
        task_id=args.task,
        seed=args.seed,
        cfg=cfg,
        max_steps_override=args.budget,
        eval_interval_override=args.eval_interval,
        save_result=True,
        results_root=Path(args.results_dir),
        verbose=True,
        batch_env=benv,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument(
        "--mode",
        type=str,
        default="clean_ablation",
        choices=(
            "clean_ablation",
            "expand_bigbatch",
            "long_1m_2m",
            "canonical_8task",
            "full_12benchmark",
            "adroit_2m",
            "queued_evolve",
            "evolve_wave2",
            "evolve_wave_ab",
            "knockout_verify",
            "extreme_c14_full",
            "evolve_c17_bptt",
            "evolve_c18_clean_fp",
            "evolve_rep_val_v123",
            "evolve_v4_wave3",
            "evolve_v5_wave3",
            "evolve_v6_wave3",
            "evolve_v7_wave3",
            "evolve_v9_principled",
            "evolve_v10_clean_opt",
            "evolve_v11_epistemic_saddle",
            "evolve_v12_apex",
            "evolve_v13_apex",
            "evolve_v14_apex",
            "evolve_v15_apex",
            "evolve_v16_apex",
            "evolve_v17_apex",
            "evolve_v18_apex",
            "evolve_v19_apex",
            "evolve_v20_apex",
            "evolve_v21_apex",
            "evolve_v22_apex",
            "heldout_2026_hard",
        ),
    )
    ap.add_argument("--wait-for-current", action="store_true")
    ap.add_argument("--wait-for-e1", action="store_true")
    ap.add_argument("--wait-for-substr", type=str, default=None)
    ap.add_argument("--arm", type=str, default="c3_clean_3step")
    ap.add_argument("--arms", type=str, default=None)
    ap.add_argument("--task", type=str, default="humanoid")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--eval-interval", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--iters-override", type=int, default=0)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--utd", type=float, default=0.125)
    ap.add_argument("--slots-per-gpu", type=int, default=10)
    ap.add_argument("--gpus", type=str, default=None)
    ap.add_argument("--results-dir", type=str, default="results/pmcc_clean_ablation")
    args = ap.parse_args()

    if args.worker:
        run_worker(args)
        return

    if args.wait_for_current:
        print("[QUEUE] Waiting for current canonical_8task & clean_ablation round to finish before launching Evolution Wave...", flush=True)
        while True:
            ps_out = subprocess.check_output(["ps", "-eo", "cmd"], text=True)
            n_round1 = sum(
                1
                for ln in ps_out.splitlines()
                if ("run_pmcc_clean_sweep --worker" in ln)
                and (("pmcc_core_canonical_8task" in ln) or ("pmcc_clean_ablation" in ln))
            )
            if n_round1 == 0:
                print("[QUEUE] Round 1 canonical & ablation workers finished! Starting Evolution Wave immediately...", flush=True)
                break
            time.sleep(30.0)

    if args.wait_for_e1:
        print("[QUEUE-E2] Waiting for Evolution Wave E1 (pmcc_evolve_c5_c6) to finish before launching Wave E2...", flush=True)
        while True:
            ps_out = subprocess.check_output(["ps", "-eo", "cmd"], text=True)
            n_e1 = sum(
                1
                for ln in ps_out.splitlines()
                if ("run_pmcc_clean_sweep --worker" in ln) and ("pmcc_evolve_c5_c6" in ln)
            )
            if n_e1 == 0:
                print("[QUEUE-E2] Wave E1 finished! Launching Wave E2 (one-by-one: c7_icl_history -> c8_scalefree_horizon)...", flush=True)
                break
            time.sleep(30.0)

    if args.wait_for_substr:
        print(f"[QUEUE] Waiting for '{args.wait_for_substr}' workers to finish before launching...", flush=True)
        while True:
            ps_out = subprocess.check_output(["ps", "-eo", "cmd"], text=True)
            n_w = sum(
                1
                for ln in ps_out.splitlines()
                if ("run_pmcc_clean_sweep --worker" in ln) and (args.wait_for_substr in ln)
            )
            if n_w == 0:
                print(f"[QUEUE] '{args.wait_for_substr}' workers finished! Launching immediately...", flush=True)
                break
            time.sleep(20.0)

    root = Path("/data/jiefeng/agent-exploration/rl")
    res_dir = root / args.results_dir
    log_dir = root / "logs" / Path(args.results_dir).name
    log_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    if args.mode == "clean_ablation":
        arms = list(VALID_CLEAN_ARMS)
        tasks = list(SWEEP_5_TASKS)
        seeds = [0, 1]
        for task in tasks:
            # Full 500k canonical budget on dmc_humanoid_walk (standing->walking breakout occurs at 300k-500k!);
            # 150k fast diagnostic gate on the other 4 regimes.
            bud = 500_000 if task == "dmc_humanoid_walk" else 150_000
            ev_int = 100_000 if task == "dmc_humanoid_walk" else 50_000
            for arm in arms:
                for seed in seeds:
                    jobs.append((arm, task, seed, bud, ev_int, 8, 0.125, args.batch_size, 1))
        # Also test AdroitHandDoor (paralyzed Seed 0 across clean arms + Seed 1 on c3_clean_3step) simultaneously!
        for arm, ad_seeds in (("c2_no_pess", [0]), ("c3_clean_3step", [0, 1]), ("c4_clean_1step", [0])):
            for s in ad_seeds:
                jobs.append((arm, "adroit_hand_door", s, 2_000_000, 250_000, 32, 0.25, args.batch_size, 2))
        tasks = tasks + ["adroit_hand_door"]
        summary_out = root / "results" / "pmcc_clean_ablation_summary.json"
    elif args.mode == "expand_bigbatch":
        arms = list(VALID_CLEAN_ARMS)
        # 1. Fixed AdroitHandDoor 2M across all 4 arms (Seeds 0, 1) with B=8192 mega-batch + 32-core AsyncVectorEnv
        for arm in arms:
            for s in (0, 1):
                jobs.append((arm, "adroit_hand_door", s, 2_000_000, 250_000, 32, 0.25, args.batch_size, 1))
        # 2. Remaining 3 canonical tasks (walker2d_posonly, mw_drawer_open, dmc_cartpole_sparse) + 3rd seed (s2)
        extra_tasks = ["walker2d_posonly", "mw_drawer_open", "dmc_cartpole_sparse"]
        for task in extra_tasks:
            for arm in arms:
                for s in (0, 1):
                    jobs.append((arm, task, s, 150_000, 50_000, 16, 0.125, args.batch_size, 1))
        for task in SWEEP_5_TASKS:
            bud = 500_000 if task == "dmc_humanoid_walk" else 150_000
            ev_int = 100_000 if task == "dmc_humanoid_walk" else 50_000
            for arm in arms:
                jobs.append((arm, task, 2, bud, ev_int, 16, 0.125, args.batch_size, 1))
        tasks = ["adroit_hand_door"] + extra_tasks + list(SWEEP_5_TASKS)
        seeds = [0, 1, 2]
        summary_out = root / "results" / "pmcc_clean_bigbatch_summary.json"
    elif args.mode == "long_1m_2m":
        # Long-horizon 1M-step multi-arm comparison + 2M-step ManiSkill3 external robotics (ZERO short 150k runs!)
        arms = ["c1_stripped", "c2_no_pess", "c4_clean_1step"]
        long_tasks_1m = ["hopper_delayed50", "mw_peg_insert", "halfcheetah_latentphys", "humanoid"]
        for task in long_tasks_1m:
            for arm in arms:
                for s in (0, 1):
                    jobs.append((arm, task, s, 1_000_000, 200_000, 16, 0.125, args.batch_size, 1))
        for ms_task in ("ms3_pick_cube", "ms3_stack_cube", "ms3_peg_insert_side"):
            for s in (0, 1):
                jobs.append(("c1_stripped", ms_task, s, 2_000_000, 250_000, 32, 0.125, args.batch_size, 2))
        tasks = long_tasks_1m + ["ms3_pick_cube", "ms3_stack_cube", "ms3_peg_insert_side"]
        seeds = [0, 1]
        summary_out = root / "results" / "pmcc_clean_long_1m_2m_summary.json"
    elif args.mode == "adroit_2m":
        arms = [args.arm]
        tasks = ["adroit_hand_door"]
        seeds = [0, 1]
        for seed in seeds:
            jobs.append((args.arm, "adroit_hand_door", seed, 2_000_000, 250_000, 32, 0.25, args.batch_size, 2))
        summary_out = root / "results" / f"pmcc_clean_adroit_2m_{args.arm}_summary.json"
    elif args.mode == "queued_evolve":
        # Evolution Wave E1: Full-budget head-to-head of `c5_core_plus` (PMCC-Core+) and `c6_general` (Timer-Free General)
        # Priority-ordered: decisive full-budget canonical benchmarks first, then full 8-task + 2M external robotics!
        arms = ["c5_core_plus", "c6_general"]
        seeds = [0, 1, 2]
        tier1_tasks = [
            "halfcheetah_latentphys",
            "dmc_humanoid_walk",
            "mw_peg_insert",
            "hopper_delayed50",
            "humanoid",
        ]
        tier2_tasks = [
            "walker2d_posonly",
            "dmc_cartpole_sparse",
            "mw_drawer_open",
        ]
        for task in tier1_tasks + tier2_tasks:
            spec = TASK_SPECS[task]
            for seed in seeds:
                for arm in arms:
                    jobs.append((arm, task, seed, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))
        ext_tasks = ["adroit_hand_door", "ms3_pick_cube", "ms3_stack_cube", "ms3_peg_insert_side"]
        for ext_t in ext_tasks:
            utd_e = 0.25 if ext_t == "adroit_hand_door" else 0.125
            for s in (0, 1):
                for arm in ("c6_general", "c5_core_plus"):
                    jobs.append((arm, ext_t, s, 2_000_000, 250_000, 32, utd_e, args.batch_size, 2))
        tasks = tier1_tasks + tier2_tasks + ext_tasks
        summary_out = root / "results" / "pmcc_evolve_c5_c6_summary.json"
    elif args.mode == "evolve_wave2":
        # Evolution Wave E2 (Strictly One-By-One Causal Progression):
        #   Stage 1: `c7_icl_history` (End-to-End ICL Causal History, no h_hist.detach(), delayed-queue u_0.detach() Sys-ID)
        #   Stage 2: `c8_scalefree_horizon` (Scale-Free Unbounded `{1, LogUniform(2, L_i), Episode-End}` Horizon Basis)
        arms = ["c7_icl_history", "c8_scalefree_horizon"]
        seeds = [0, 1, 2]
        ordered_canonical = [
            "halfcheetah_latentphys",
            "dmc_humanoid_walk",
            "mw_peg_insert",
            "hopper_delayed50",
            "humanoid",
            "walker2d_posonly",
            "dmc_cartpole_sparse",
            "mw_drawer_open",
        ]
        # Enqueue ALL `c7_icl_history` canonical benchmarks FIRST, then ALL `c8_scalefree_horizon` canonical benchmarks!
        for arm in arms:
            for task in ordered_canonical:
                spec = TASK_SPECS[task]
                for seed in seeds:
                    jobs.append((arm, task, seed, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))
        ext_tasks = ["adroit_hand_door", "ms3_pick_cube", "ms3_stack_cube", "ms3_peg_insert_side"]
        for arm in ("c8_scalefree_horizon", "c7_icl_history"):
            for ext_t in ext_tasks:
                utd_e = 0.25 if ext_t == "adroit_hand_door" else 0.125
                for s in (0, 1):
                    jobs.append((arm, ext_t, s, 2_000_000, 250_000, 32, utd_e, args.batch_size, 2))
        tasks = ordered_canonical + ext_tasks
        summary_out = root / "results" / "pmcc_evolve_c7_c8_summary.json"
    elif args.mode == "full_12benchmark":
        arms = [args.arm]
        seeds = [0, 1, 2]
        canonical_tasks = list(ALL_TASKS)
        for task in canonical_tasks:
            spec = TASK_SPECS[task]
            for seed in seeds:
                jobs.append((args.arm, task, seed, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))
        ext_tasks = ["adroit_hand_door", "ms3_pick_cube", "ms3_stack_cube", "ms3_peg_insert_side"]
        for ext_t in ext_tasks:
            n_e = 128 if ext_t.startswith("ms3_") else 32
            utd_e = 0.25 if ext_t == "adroit_hand_door" else 0.125
            for s in (0, 1):
                jobs.append((args.arm, ext_t, s, 2_000_000, 250_000, n_e, utd_e, args.batch_size, 2))
        tasks = canonical_tasks + ext_tasks
        summary_out = root / "results" / f"pmcc_clean_full_12benchmark_{args.arm}_summary.json"
    elif args.mode in ("evolve_wave_ab", "knockout_verify"):
        if args.arms:
            arms = [x.strip() for x in args.arms.split(",") if x.strip()]
        elif args.mode == "evolve_wave_ab":
            arms = ["c13_aligned_causal_rep", "c12_unbiased_snr"]
        else:
            arms = [
                "k1_no_mh_rep",
                "k2_no_inv_act",
                "k3_no_sys_id",
                "k4_no_pess_clamp",
                "k5_no_jump",
                "k6_no_mve_rollout",
                "k7_no_unbiased_snr",
            ]
        seeds = [0, 1, 2]
        tier1_canon = [
            "walker2d_posonly",
            "halfcheetah_latentphys",
            "hopper_delayed50",
            "dmc_humanoid_walk",
        ]
        tier2_canon = [
            "humanoid",
            "mw_peg_insert",
            "dmc_cartpole_sparse",
            "mw_drawer_open",
        ]
        ext_tier1 = ["ms3_stack_cube", "ms3_peg_insert_side"]
        ext_tier2 = ["ms3_pick_cube", "adroit_hand_door"]
        # Makespan-optimal schedule across 4x 98GB Blackwell GPUs:
        # Start critical 2M robotics (`ms3_stack_cube`, `ms3_peg_insert_side`) at t=0 alongside tier1 canonicals,
        # then tier2 canonicals, then remaining 2M robotics (`ms3_pick_cube`, `adroit_hand_door`)!
        for ext_t in ext_tier1:
            for arm in arms:
                for s in (0, 1):
                    jobs.append((arm, ext_t, s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))
        for task in tier1_canon + tier2_canon:
            spec = TASK_SPECS[task]
            for arm in arms:
                for seed in seeds:
                    jobs.append((arm, task, seed, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))
        for ext_t in ext_tier2:
            n_e = 128 if ext_t.startswith("ms3_") else 32
            utd_e = 0.25 if ext_t == "adroit_hand_door" else 0.125
            for arm in arms:
                for s in (0, 1):
                    jobs.append((arm, ext_t, s, 2_000_000, 250_000, n_e, utd_e, args.batch_size, 2))
        tasks = tier1_canon + tier2_canon + ext_tier1 + ext_tier2
        tag = "pmcc_evolve_c12_c13_summary.json" if args.mode == "evolve_wave_ab" else "pmcc_knockout_verify_summary.json"
        summary_out = root / "results" / tag
    elif args.mode == "evolve_rep_val_v123":
        arms = (
            [x.strip() for x in args.arms.split(",") if x.strip()]
            if args.arms
            else ["v2_zero_const_asym", "v3_zero_const_vsub", "v1_proven_core"]
        )
        seeds = [0, 1, 2]
        canon_order = [
            "hopper_delayed50",
            "halfcheetah_latentphys",
            "walker2d_posonly",
            "dmc_humanoid_walk",
            "mw_peg_insert",
            "humanoid",
            "dmc_cartpole_sparse",
            "mw_drawer_open",
        ]
        ext_order = ["adroit_hand_door", "ms3_stack_cube", "ms3_peg_insert_side", "ms3_pick_cube"]
        # Interleave across all 3 action-penalty-free arms on canonicals first (starting with hopper_delayed50, halfcheetah, walker2d, humanoid_walk!)
        for task in canon_order:
            spec = TASK_SPECS[task]
            for s in (0, 1, 2):
                for arm in arms:
                    jobs.append((arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))
        for ext_t in ext_order:
            n_e = 128 if ext_t.startswith("ms3_") else 32
            utd_e = 0.25 if ext_t == "adroit_hand_door" else 0.125
            cost_e = 1 if ext_t == "adroit_hand_door" else 2
            for s in (0, 1, 2):
                for arm in arms:
                    jobs.append((arm, ext_t, s, 2_000_000, 250_000, n_e, utd_e, args.batch_size, cost_e))
        tasks = canon_order + ext_order
        summary_out = root / "results" / "pmcc_rep_val_v123_summary.json"
    elif args.mode == "heldout_2026_hard":
        from src.eval.external_robotics_generalization import EXTERNAL_SPECS, HELDOUT_2026_HARD_TASKS

        default_arms = ["v7_pmcc_final", "z9_paramfree_boot_var", "z8_detach_sys_stem"]
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else default_arms
        tasks = list(HELDOUT_2026_HARD_TASKS)
        seeds = [0, 1, 2]
        for arm in arms:
            for ht in tasks:
                sp = EXTERNAL_SPECS[ht]
                if ht.startswith("ms3_"):
                    jobs.append((arm, ht, 0, int(sp.budget_steps), int(sp.eval_interval), 128, 0.125, args.batch_size, 2))
                    jobs.append((arm, ht, 1, int(sp.budget_steps), int(sp.eval_interval), 128, 0.125, args.batch_size, 2))
                    jobs.append((arm, ht, 2, int(sp.budget_steps), int(sp.eval_interval), 128, 0.125, args.batch_size, 2))
                elif ht.startswith("adroit_"):
                    for s in seeds:
                        jobs.append((arm, ht, s, int(sp.budget_steps), int(sp.eval_interval), 32, 0.25, args.batch_size, 1))
                else:
                    for s in seeds:
                        jobs.append((arm, ht, s, int(sp.budget_steps), int(sp.eval_interval), 8, 0.125, args.batch_size, 1))
        summary_out = root / "results" / "pmcc_heldout_2026_hard_summary.json"
    elif args.mode == "evolve_v9_principled":
        from src.eval.external_robotics_generalization import EXTERNAL_SPECS

        default_arms = [
            "v9_pmcc_principled",
            "m1_opt_averaging",
            "m2_expl_exploit",
            "m3_schedule_free",
        ]
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else default_arms
        canon_order = [
            "humanoid",
            "walker2d_posonly",
            "dmc_humanoid_walk",
            "hopper_delayed50",
            "halfcheetah_latentphys",
            "mw_peg_insert",
            "mw_drawer_open",
            "dmc_cartpole_sparse",
        ]
        ext_priority = [
            "adroit_hand_door",
            "ms3_unitree_g1_place_apple",
            "ms3_unitree_g1_transport_box",
            "ms3_stack_cube",
            "ms3_peg_insert_side",
            "ms3_pick_cube",
        ]
        # 1. Launch unified `v9_pmcc_principled` immediately across bottleneck 2M tasks + all 8 canonical tasks
        if "v9_pmcc_principled" in arms:
            for ext_t in ext_priority:
                n_e = 128 if ext_t.startswith("ms3_") else 32
                utd_e = 0.25 if ext_t.startswith("adroit_") else 0.125
                cost_e = 1 if ext_t.startswith("adroit_") else 2
                for s in (0, 1, 2):
                    jobs.append(("v9_pmcc_principled", ext_t, s, 2_000_000, 250_000, n_e, utd_e, args.batch_size, cost_e))
            for task in canon_order:
                spec = TASK_SPECS[task]
                for s in (0, 1, 2):
                    jobs.append(("v9_pmcc_principled", task, s, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))
        # 2. Isolated Pillar 2 (`m2_expl_exploit`) on `adroit_hand_door` + all isolated Pillars (`m1, m2, m3`) on all 8 canonicals
        if "m2_expl_exploit" in arms:
            for s in (0, 1, 2):
                jobs.append(("m2_expl_exploit", "adroit_hand_door", s, 2_000_000, 250_000, 32, 0.25, args.batch_size, 1))
        iso_arms = [a for a in arms if a != "v9_pmcc_principled"]
        for task in canon_order:
            spec = TASK_SPECS[task]
            for arm in iso_arms:
                for s in (0, 1, 2):
                    jobs.append((arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))
        for ext_t in ["ms3_stack_cube", "ms3_unitree_g1_place_apple"]:
            for arm in iso_arms:
                for s in (0, 1, 2):
                    jobs.append((arm, ext_t, s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))
        tasks = canon_order + ext_priority
        seeds = [0, 1, 2]
        summary_out = root / "results" / "pmcc_v9_principled_summary.json"
    elif args.mode == "evolve_v10_clean_opt":
        default_arms = ["v10_pmcc_clean_opt", "m1_opt_averaging"]
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else default_arms
        canon_order = [
            "humanoid",
            "dmc_humanoid_walk",
            "walker2d_posonly",
            "hopper_delayed50",
            "halfcheetah_latentphys",
            "mw_peg_insert",
            "mw_drawer_open",
            "dmc_cartpole_sparse",
        ]
        ext_priority = [
            "adroit_hand_door",
            "ms3_stack_cube",
            "ms3_peg_insert_side",
            "ms3_pick_cube",
            "ms3_unitree_g1_transport_box",
            "ms3_unitree_g1_place_apple",
        ]
        # 1. Both `v10_pmcc_clean_opt` and `m1_opt_averaging` head-to-head on `adroit_hand_door` (6 slots)
        for arm in arms:
            for s in (0, 1, 2):
                jobs.append((arm, "adroit_hand_door", s, 2_000_000, 250_000, 32, 0.25, args.batch_size, 1))
        # 2. `v10_pmcc_clean_opt` full canonical 8-task + 2M robotics verification (deduplicated automatically for `m1_opt_averaging`)
        for arm in arms:
            for task in canon_order:
                spec = TASK_SPECS[task]
                for s in (0, 1, 2):
                    jobs.append((arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))
        for arm in arms:
            for ext_t in ext_priority:
                if ext_t == "adroit_hand_door":
                    continue
                for s in (0, 1, 2):
                    jobs.append((arm, ext_t, s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))
        tasks = canon_order + ext_priority
        seeds = [0, 1, 2]
        summary_out = root / "results" / "pmcc_v10_clean_opt_summary.json"
    elif args.mode == "evolve_v11_epistemic_saddle":
        default_arms = ["v11_pmcc_epistemic_saddle"]
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else default_arms
        canon_order = [
            "humanoid",
            "dmc_humanoid_walk",
            "walker2d_posonly",
            "hopper_delayed50",
            "halfcheetah_latentphys",
            "mw_peg_insert",
            "mw_drawer_open",
            "dmc_cartpole_sparse",
        ]
        ext_priority = [
            "adroit_hand_door",
            "ms3_stack_cube",
            "ms3_unitree_g1_place_apple",
            "ms3_unitree_g1_transport_box",
            "ms3_peg_insert_side",
            "ms3_pick_cube",
        ]
        # 1. Top priority: `adroit_hand_door` (2M, 3 seeds) + full 8-task canonical verification (24 runs)
        for arm in arms:
            for s in (0, 1, 2):
                jobs.append((arm, "adroit_hand_door", s, 2_000_000, 250_000, 32, 0.25, args.batch_size, 1))
        for arm in arms:
            for task in canon_order:
                spec = TASK_SPECS[task]
                for s in (0, 1, 2):
                    jobs.append((arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))
        # 2. Remaining 2M external robotics tasks as slots open
        for arm in arms:
            for ext_t in ext_priority:
                if ext_t == "adroit_hand_door":
                    continue
                for s in (0, 1, 2):
                    jobs.append((arm, ext_t, s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))
        tasks = canon_order + ext_priority
        seeds = [0, 1, 2]
        summary_out = root / "results" / "pmcc_v11_epistemic_saddle_summary.json"
    elif args.mode == "evolve_v12_apex":
        default_arms = [
            "v12_apex",
            "v12_apex_fast",
            "p1_mpo_actor",
            "p2_oac_return",
            "p3_utd050",
        ]
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else default_arms
        canon_order = [
            "humanoid",
            "dmc_humanoid_walk",
            "hopper_delayed50",
            "walker2d_posonly",
            "halfcheetah_latentphys",
            "mw_peg_insert",
            "dmc_cartpole_sparse",
            "mw_drawer_open",
        ]
        ext_priority = [
            "adroit_hand_door",
            "ms3_unitree_g1_place_apple",
            "ms3_unitree_g1_transport_box",
            "ms3_peg_insert_side",
            "ms3_stack_cube",
            "ms3_pick_cube",
        ]

        def _arm_utd(arm_name: str, is_adroit: bool = False) -> float:
            if arm_name in ("p3_utd050", "v12_apex"):
                return 0.50
            return 0.25 if is_adroit else 0.125

        # Tier 0: Start all 9 long-pole 2M `adroit_hand_door` jobs at t=0 (`v12_apex`, `v12_apex_fast`, `p1_mpo_actor`)
        for ad_arm in ("v12_apex", "v12_apex_fast", "p1_mpo_actor"):
            if ad_arm in arms:
                for s in (0, 1, 2):
                    jobs.append((ad_arm, "adroit_hand_door", s, 2_000_000, 250_000, 32, _arm_utd(ad_arm, True), args.batch_size, 1))

        # Tier 1: Unified `v12_apex` (UTD=0.50) & `v12_apex_fast` (UTD=0.125) head-to-head on top bottleneck 2M tasks + all 8 canonicals
        for lead_arm in ("v12_apex", "v12_apex_fast"):
            if lead_arm in arms:
                for ext_t in ("ms3_unitree_g1_place_apple", "ms3_unitree_g1_transport_box", "ms3_peg_insert_side", "ms3_stack_cube"):
                    for s in (0, 1, 2):
                        jobs.append((lead_arm, ext_t, s, 2_000_000, 250_000, 128, _arm_utd(lead_arm, False), args.batch_size, 2))
                for task in canon_order:
                    spec = TASK_SPECS[task]
                    for s in (0, 1, 2):
                        jobs.append((lead_arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, _arm_utd(lead_arm, False), args.batch_size, 1))

        # Tier 2: Isolated Pillars `p1_mpo_actor`, `p2_oac_return`, `p3_utd050` across their primary 2M bottlenecks + all 8 canonicals
        if "p2_oac_return" in arms:
            for s in (0, 1, 2):
                jobs.append(("p2_oac_return", "ms3_unitree_g1_place_apple", s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))
        if "p3_utd050" in arms:
            for s in (0, 1, 2):
                jobs.append(("p3_utd050", "ms3_peg_insert_side", s, 2_000_000, 250_000, 128, 0.50, args.batch_size, 2))
        for iso_arm in ("p1_mpo_actor", "p2_oac_return", "p3_utd050"):
            if iso_arm in arms:
                for task in canon_order:
                    spec = TASK_SPECS[task]
                    for s in (0, 1, 2):
                        jobs.append((iso_arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, _arm_utd(iso_arm, False), args.batch_size, 1))

        # Tier 3: Complete remaining 2M external tasks for `v12_apex` (`ms3_pick_cube`) and isolated pillars
        if "v12_apex" in arms:
            for s in (0, 1, 2):
                jobs.append(("v12_apex", "ms3_pick_cube", s, 2_000_000, 250_000, 128, 0.50, args.batch_size, 2))
        if "v12_apex_fast" in arms:
            for s in (0, 1, 2):
                jobs.append(("v12_apex_fast", "ms3_pick_cube", s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))
        tasks = canon_order + ext_priority
        seeds = [0, 1, 2]
        summary_out = root / "results" / "pmcc_v12_apex_summary.json"
    elif args.mode == "evolve_v13_apex":
        default_arms = [
            "v13_apex",
            "v13_traj_clean",
            "v13_utd025_norm",
        ]
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else default_arms
        canon_order = [
            "humanoid",
            "dmc_humanoid_walk",
            "hopper_delayed50",
            "walker2d_posonly",
            "halfcheetah_latentphys",
            "mw_peg_insert",
            "dmc_cartpole_sparse",
            "mw_drawer_open",
        ]
        ext_priority = [
            "adroit_hand_door",
            "ms3_unitree_g1_place_apple",
            "ms3_unitree_g1_transport_box",
            "ms3_peg_insert_side",
            "ms3_stack_cube",
            "ms3_pick_cube",
        ]

        def _v13_utd(arm_name: str, is_adroit: bool = False) -> float:
            if arm_name == "v13_utd025_norm":
                return 0.25
            return 0.25 if is_adroit else 0.125

        # Tier 0: Start all 9 long-pole 2M `adroit_hand_door` jobs at t=0 across all 3 arms (`v13_apex`, `v13_traj_clean`, `v13_utd025_norm`)
        for ad_arm in arms:
            for s in (0, 1, 2):
                jobs.append((ad_arm, "adroit_hand_door", s, 2_000_000, 250_000, 32, _v13_utd(ad_arm, True), args.batch_size, 1))

        # Tier 1: Top 2M bottleneck robotics tasks (`Unitree G1`, `PegInsertSide`, `StackCube`) + full 8-task canonical suite for `v13_apex` & `v13_traj_clean`
        for lead_arm in ("v13_apex", "v13_traj_clean", "v13_utd025_norm"):
            if lead_arm in arms:
                for ext_t in ("ms3_unitree_g1_place_apple", "ms3_unitree_g1_transport_box", "ms3_peg_insert_side", "ms3_stack_cube"):
                    for s in (0, 1, 2):
                        jobs.append((lead_arm, ext_t, s, 2_000_000, 250_000, 128, _v13_utd(lead_arm, False), args.batch_size, 2))
                for task in canon_order:
                    spec = TASK_SPECS[task]
                    for s in (0, 1, 2):
                        jobs.append((lead_arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, _v13_utd(lead_arm, False), args.batch_size, 1))

        # Tier 2: Remaining `ms3_pick_cube` 2M verification
        for lead_arm in ("v13_apex", "v13_traj_clean", "v13_utd025_norm"):
            if lead_arm in arms:
                for s in (0, 1, 2):
                    jobs.append((lead_arm, "ms3_pick_cube", s, 2_000_000, 250_000, 128, _v13_utd(lead_arm, False), args.batch_size, 2))

        tasks = canon_order + ext_priority
        seeds = [0, 1, 2]
        summary_out = root / "results" / "pmcc_v13_apex_summary.json"
    elif args.mode == "evolve_v14_apex":
        default_arms = [
            "v14_clean_enc",
            "v14_apex",
        ]
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else default_arms
        canon_order = [
            "humanoid",
            "dmc_humanoid_walk",
            "hopper_delayed50",
            "walker2d_posonly",
            "halfcheetah_latentphys",
            "mw_peg_insert",
            "dmc_cartpole_sparse",
            "mw_drawer_open",
        ]
        ext_priority = [
            "adroit_hand_door",
            "ms3_unitree_g1_place_apple",
            "ms3_unitree_g1_transport_box",
            "ms3_peg_insert_side",
            "ms3_stack_cube",
            "ms3_pick_cube",
        ]

        # Tier 0: Start all 6 long-pole 2M `adroit_hand_door` jobs at t=0 (`v14_clean_enc`, `v14_apex`)
        for ad_arm in arms:
            for s in (0, 1, 2):
                jobs.append((ad_arm, "adroit_hand_door", s, 2_000_000, 250_000, 32, 0.25, args.batch_size, 1))

        # Tier 1: Top 2M bottleneck robotics tasks (`Unitree G1`, `PegInsertSide`, `StackCube`) + full 8-task canonical suite
        for lead_arm in arms:
            for ext_t in ("ms3_unitree_g1_place_apple", "ms3_unitree_g1_transport_box", "ms3_peg_insert_side", "ms3_stack_cube"):
                for s in (0, 1, 2):
                    jobs.append((lead_arm, ext_t, s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))
            for task in canon_order:
                spec = TASK_SPECS[task]
                for s in (0, 1, 2):
                    jobs.append((lead_arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))

        # Tier 2: Remaining `ms3_pick_cube` 2M verification
        for lead_arm in arms:
            for s in (0, 1, 2):
                jobs.append((lead_arm, "ms3_pick_cube", s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))

        tasks = canon_order + ext_priority
        seeds = [0, 1, 2]
        summary_out = root / "results" / "pmcc_v14_apex_summary.json"
    elif args.mode == "evolve_v15_apex":
        default_arms = [
            "v15_clean_enc",
            "v15_apex",
        ]
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else default_arms
        canon_order = [
            "humanoid",
            "dmc_humanoid_walk",
            "hopper_delayed50",
            "walker2d_posonly",
            "halfcheetah_latentphys",
            "mw_peg_insert",
            "dmc_cartpole_sparse",
            "mw_drawer_open",
        ]
        ext_priority = [
            "adroit_hand_door",
            "ms3_unitree_g1_place_apple",
            "ms3_unitree_g1_transport_box",
            "ms3_peg_insert_side",
            "ms3_stack_cube",
            "ms3_pick_cube",
        ]

        # Tier 0: Start all 6 long-pole 2M `adroit_hand_door` jobs at t=0 (`v15_clean_enc`, `v15_apex`)
        for ad_arm in arms:
            for s in (0, 1, 2):
                jobs.append((ad_arm, "adroit_hand_door", s, 2_000_000, 250_000, 32, 0.25, args.batch_size, 1))

        # Tier 1: Top 2M bottleneck robotics tasks (`Unitree G1`, `PegInsertSide`, `StackCube`) + full 8-task canonical suite
        for lead_arm in arms:
            for ext_t in ("ms3_unitree_g1_place_apple", "ms3_unitree_g1_transport_box", "ms3_peg_insert_side", "ms3_stack_cube"):
                for s in (0, 1, 2):
                    jobs.append((lead_arm, ext_t, s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))
            for task in canon_order:
                spec = TASK_SPECS[task]
                for s in (0, 1, 2):
                    jobs.append((lead_arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))

        # Tier 2: Remaining `ms3_pick_cube` 2M verification
        for lead_arm in arms:
            for s in (0, 1, 2):
                jobs.append((lead_arm, "ms3_pick_cube", s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))

        tasks = canon_order + ext_priority
        seeds = [0, 1, 2]
        summary_out = root / "results" / "pmcc_v15_apex_summary.json"
    elif args.mode == "evolve_v16_apex":
        default_arms = [
            "v16_clean_enc",
            "v16_apex",
        ]
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else default_arms
        canon_order = [
            "humanoid",
            "dmc_humanoid_walk",
            "hopper_delayed50",
            "walker2d_posonly",
            "halfcheetah_latentphys",
            "mw_peg_insert",
            "dmc_cartpole_sparse",
            "mw_drawer_open",
        ]
        ext_priority = [
            "adroit_hand_door",
            "ms3_unitree_g1_place_apple",
            "ms3_unitree_g1_transport_box",
            "ms3_peg_insert_side",
            "ms3_stack_cube",
            "ms3_pick_cube",
        ]

        for ad_arm in arms:
            for s in (0, 1, 2):
                jobs.append((ad_arm, "adroit_hand_door", s, 2_000_000, 250_000, 32, 0.25, args.batch_size, 1))

        for lead_arm in arms:
            for ext_t in ("ms3_unitree_g1_place_apple", "ms3_unitree_g1_transport_box", "ms3_peg_insert_side", "ms3_stack_cube"):
                for s in (0, 1, 2):
                    jobs.append((lead_arm, ext_t, s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))
            for task in canon_order:
                spec = TASK_SPECS[task]
                for s in (0, 1, 2):
                    jobs.append((lead_arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))

        for lead_arm in arms:
            for s in (0, 1, 2):
                jobs.append((lead_arm, "ms3_pick_cube", s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))

        tasks = canon_order + ext_priority
        seeds = [0, 1, 2]
        summary_out = root / "results" / "pmcc_v16_apex_summary.json"
    elif args.mode == "evolve_v17_apex":
        default_arms = [
            "v17_clean_enc",
            "v17_apex",
        ]
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else default_arms
        canon_order = [
            "humanoid",
            "dmc_humanoid_walk",
            "hopper_delayed50",
            "walker2d_posonly",
            "halfcheetah_latentphys",
            "mw_peg_insert",
            "dmc_cartpole_sparse",
            "mw_drawer_open",
        ]
        ext_priority = [
            "adroit_hand_door",
            "ms3_unitree_g1_place_apple",
            "ms3_unitree_g1_transport_box",
            "ms3_peg_insert_side",
            "ms3_stack_cube",
            "ms3_pick_cube",
        ]

        for ad_arm in arms:
            for s in (0, 1, 2):
                jobs.append((ad_arm, "adroit_hand_door", s, 2_000_000, 250_000, 32, 0.25, args.batch_size, 1))

        for lead_arm in arms:
            for ext_t in ("ms3_unitree_g1_place_apple", "ms3_unitree_g1_transport_box", "ms3_peg_insert_side", "ms3_stack_cube"):
                for s in (0, 1, 2):
                    jobs.append((lead_arm, ext_t, s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))
            for task in canon_order:
                spec = TASK_SPECS[task]
                for s in (0, 1, 2):
                    jobs.append((lead_arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))

        for lead_arm in arms:
            for s in (0, 1, 2):
                jobs.append((lead_arm, "ms3_pick_cube", s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))

        tasks = canon_order + ext_priority
        seeds = [0, 1, 2]
        summary_out = root / "results" / "pmcc_v17_apex_summary.json"
    elif args.mode == "evolve_v18_apex":
        default_arms = [
            "v18_clean_enc",
            "v18_apex",
        ]
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else default_arms
        canon_order = [
            "dmc_cartpole_sparse",
            "walker2d_posonly",
            "hopper_delayed50",
            "dmc_humanoid_walk",
            "humanoid",
            "halfcheetah_latentphys",
            "mw_drawer_open",
            "mw_peg_insert",
        ]
        ext_priority = [
            "adroit_hand_door",
            "ms3_stack_cube",
            "ms3_unitree_g1_place_apple",
            "ms3_peg_insert_side",
            "ms3_unitree_g1_transport_box",
            "ms3_pick_cube",
        ]

        for ad_arm in arms:
            for s in (0, 1, 2):
                jobs.append((ad_arm, "adroit_hand_door", s, 2_000_000, 250_000, 32, 0.25, args.batch_size, 1))

        for lead_arm in arms:
            for ext_t in ("ms3_stack_cube", "ms3_unitree_g1_place_apple", "ms3_peg_insert_side", "ms3_unitree_g1_transport_box"):
                for s in (0, 1, 2):
                    jobs.append((lead_arm, ext_t, s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))
            for task in canon_order:
                spec = TASK_SPECS[task]
                for s in (0, 1, 2):
                    jobs.append((lead_arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))

        for lead_arm in arms:
            for s in (0, 1, 2):
                jobs.append((lead_arm, "ms3_pick_cube", s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))

        tasks = canon_order + ext_priority
        seeds = [0, 1, 2]
        summary_out = root / "results" / "pmcc_v18_apex_summary.json"
    elif args.mode == "evolve_v19_apex":
        default_arms = [
            "v19_clean_enc",
            "v19_apex",
        ]
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else default_arms
        canon_order = [
            "walker2d_posonly",
            "hopper_delayed50",
            "dmc_cartpole_sparse",
            "dmc_humanoid_walk",
            "humanoid",
            "halfcheetah_latentphys",
            "mw_drawer_open",
            "mw_peg_insert",
        ]
        ext_priority = [
            "adroit_hand_door",
            "ms3_unitree_g1_place_apple",
            "ms3_stack_cube",
            "ms3_peg_insert_side",
            "ms3_unitree_g1_transport_box",
            "ms3_pick_cube",
        ]

        for ad_arm in arms:
            for s in (0, 1, 2):
                jobs.append((ad_arm, "adroit_hand_door", s, 2_000_000, 250_000, 32, 0.25, args.batch_size, 1))

        for lead_arm in arms:
            for ext_t in ("ms3_unitree_g1_place_apple", "ms3_stack_cube", "ms3_peg_insert_side", "ms3_unitree_g1_transport_box"):
                for s in (0, 1, 2):
                    jobs.append((lead_arm, ext_t, s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))
            for task in canon_order:
                spec = TASK_SPECS[task]
                for s in (0, 1, 2):
                    jobs.append((lead_arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))

        for lead_arm in arms:
            for s in (0, 1, 2):
                jobs.append((lead_arm, "ms3_pick_cube", s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))

        tasks = canon_order + ext_priority
        seeds = [0, 1, 2]
        summary_out = root / "results" / "pmcc_v19_apex_summary.json"
    elif args.mode == "evolve_v20_apex":
        default_arms = [
            "v20_clean_enc",
            "v20_apex",
        ]
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else default_arms
        canon_order = [
            "dmc_cartpole_sparse",
            "walker2d_posonly",
            "hopper_delayed50",
            "dmc_humanoid_walk",
            "humanoid",
            "halfcheetah_latentphys",
            "mw_drawer_open",
            "mw_peg_insert",
        ]
        ext_priority = [
            "adroit_hand_door",
            "ms3_unitree_g1_place_apple",
            "ms3_stack_cube",
            "ms3_peg_insert_side",
            "ms3_unitree_g1_transport_box",
            "ms3_pick_cube",
        ]

        for ad_arm in arms:
            for s in (0, 1, 2):
                jobs.append((ad_arm, "adroit_hand_door", s, 2_000_000, 250_000, 32, 0.25, args.batch_size, 1))

        for lead_arm in arms:
            for ext_t in ("ms3_unitree_g1_place_apple", "ms3_stack_cube", "ms3_peg_insert_side", "ms3_unitree_g1_transport_box"):
                for s in (0, 1, 2):
                    jobs.append((lead_arm, ext_t, s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))
            for task in canon_order:
                spec = TASK_SPECS[task]
                for s in (0, 1, 2):
                    jobs.append((lead_arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))

        for lead_arm in arms:
            for s in (0, 1, 2):
                jobs.append((lead_arm, "ms3_pick_cube", s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))

        tasks = canon_order + ext_priority
        seeds = [0, 1, 2]
        summary_out = root / "results" / "pmcc_v20_apex_summary.json"
    elif args.mode == "evolve_v21_apex":
        default_arms = [
            "v21_clean_enc",
            "v21_apex",
        ]
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else default_arms
        canon_order = [
            "dmc_cartpole_sparse",
            "walker2d_posonly",
            "hopper_delayed50",
            "dmc_humanoid_walk",
            "humanoid",
            "halfcheetah_latentphys",
            "mw_drawer_open",
            "mw_peg_insert",
        ]
        ext_priority = [
            "adroit_hand_door",
            "ms3_unitree_g1_place_apple",
            "ms3_stack_cube",
            "ms3_peg_insert_side",
            "ms3_unitree_g1_transport_box",
            "ms3_pick_cube",
        ]

        # Prioritize complete 14-benchmark 3-seed wave for primary arm first, then secondary arm
        for lead_arm in arms:
            for s in (0, 1, 2):
                jobs.append((lead_arm, "adroit_hand_door", s, 2_000_000, 250_000, 32, 0.25, args.batch_size, 1))
            for ext_t in ("ms3_unitree_g1_place_apple", "ms3_stack_cube", "ms3_peg_insert_side", "ms3_unitree_g1_transport_box"):
                for s in (0, 1, 2):
                    jobs.append((lead_arm, ext_t, s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))
            for task in canon_order:
                spec = TASK_SPECS[task]
                for s in (0, 1, 2):
                    jobs.append((lead_arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))
            for s in (0, 1, 2):
                jobs.append((lead_arm, "ms3_pick_cube", s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))

        tasks = canon_order + ext_priority
        seeds = [0, 1, 2]
        summary_out = root / "results" / "pmcc_v21_apex_summary.json"
    elif args.mode == "evolve_v22_apex":
        default_arms = [
            "v22_clean_enc",
            "v22_apex",
        ]
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else default_arms
        canon_order = [
            "dmc_cartpole_sparse",
            "walker2d_posonly",
            "hopper_delayed50",
            "dmc_humanoid_walk",
            "humanoid",
            "halfcheetah_latentphys",
            "mw_drawer_open",
            "mw_peg_insert",
        ]
        ext_priority = [
            "adroit_hand_door",
            "ms3_unitree_g1_place_apple",
            "ms3_stack_cube",
            "ms3_peg_insert_side",
            "ms3_unitree_g1_transport_box",
            "ms3_pick_cube",
        ]

        # Prioritize complete 14-benchmark 3-seed wave for primary arm first, then secondary arm
        for lead_arm in arms:
            for s in (0, 1, 2):
                jobs.append((lead_arm, "adroit_hand_door", s, 2_000_000, 250_000, 32, 0.25, args.batch_size, 1))
            for ext_t in ("ms3_unitree_g1_place_apple", "ms3_stack_cube", "ms3_peg_insert_side", "ms3_unitree_g1_transport_box"):
                for s in (0, 1, 2):
                    jobs.append((lead_arm, ext_t, s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))
            for task in canon_order:
                spec = TASK_SPECS[task]
                for s in (0, 1, 2):
                    jobs.append((lead_arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))
            for s in (0, 1, 2):
                jobs.append((lead_arm, "ms3_pick_cube", s, 2_000_000, 250_000, 128, 0.125, args.batch_size, 2))

        tasks = canon_order + ext_priority
        seeds = [0, 1, 2]
        summary_out = root / "results" / "pmcc_v22_apex_summary.json"
    elif args.mode in ("extreme_c14_full", "evolve_c17_bptt", "evolve_c18_clean_fp", "evolve_v4_wave3", "evolve_v5_wave3", "evolve_v6_wave3", "evolve_v7_wave3"):
        if args.mode == "evolve_v7_wave3":
            main_arm = "v7_pmcc_final"
            default_arms = [
                "v7_pmcc_final",
                "z1_no_sys_id",
                "z2_no_v_rep",
                "z3_no_crash_asym",
                "z4_no_mve_rollout",
                "z5_no_curiosity",
                "z6_1step_bellman",
                "z7_no_stem_damp",
                "z8_detach_sys_stem",
                "z9_paramfree_boot_var",
                "z10_zero_boot_floor",
            ]
        elif args.mode == "evolve_v6_wave3":
            main_arm = "v6_bellman_breakthrough"
            default_arms = [
                "v6_bellman_breakthrough",
                "y1_no_v_rep",
                "y2_no_crash_asym",
                "y3_no_mve_rollout",
                "y4_no_curiosity",
                "y5_1step_bellman",
            ]
        elif args.mode == "evolve_v5_wave3":
            main_arm = "v5_rep_val_clean"
            default_arms = [
                "v5_rep_val_clean",
                "x1_no_v_rep",
                "x2_no_old_asym",
                "x3_no_mve_rollout",
                "x4_no_curiosity",
                "x5_1step_bellman",
            ]
        elif args.mode == "evolve_v4_wave3":
            main_arm = "v4_rep_val_final"
            default_arms = [
                "v4_rep_val_final",
                "w1_no_v_rep",
                "w2_no_old_asym",
                "w3_no_mve_rollout",
                "w4_no_curiosity",
                "w5_1step_bellman",
            ]
        elif args.mode == "evolve_c18_clean_fp":
            main_arm = "c18_clean_fp"
            default_arms = [
                "c18_clean_fp",
                "j1_no_v_rep",
                "j2_no_exact_dpol",
                "j3_no_live_bptt",
                "j4_no_curiosity_gate",
            ]
        elif args.mode == "evolve_c17_bptt":
            main_arm = "c17_bptt_seq"
            default_arms = [
                "c17_bptt_seq",
                "h1_no_v_rep",
                "h2_no_sys_id",
                "h3_ema_rollout",
                "h4_no_jump",
                "h5_no_mve_rollout",
            ]
        else:
            main_arm = "c15_resolved"
            default_arms = [
                "c15_resolved",
                "c16_curiosity",
                "g1_no_v_rep",
                "g2_no_inv_phys",
                "g3_no_sys_id",
                "g4_no_pess_clamp",
                "g5_no_jump",
                "g6_no_mve_rollout",
            ]
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else default_arms
        seeds = [0, 1, 2]
        canon_order = (
            [
                "walker2d_posonly",
                "halfcheetah_latentphys",
                "hopper_delayed50",
                "dmc_humanoid_walk",
                "mw_peg_insert",
                "humanoid",
                "dmc_cartpole_sparse",
                "mw_drawer_open",
            ]
            if args.mode in ("evolve_v4_wave3", "evolve_v5_wave3", "evolve_v6_wave3", "evolve_v7_wave3")
            else [
                "halfcheetah_latentphys",
                "walker2d_posonly",
                "dmc_humanoid_walk",
                "hopper_delayed50",
                "mw_peg_insert",
                "humanoid",
                "dmc_cartpole_sparse",
                "mw_drawer_open",
            ]
        )
        ext_order = ["ms3_stack_cube", "ms3_peg_insert_side", "ms3_pick_cube", "adroit_hand_door"]
        # 1. Top priority: `main_arm` full 3-seed 12-benchmark suite (24 canonical + 12 external 2M = 36 runs)
        if main_arm in arms:
            for task in canon_order:
                spec = TASK_SPECS[task]
                for s in (0, 1, 2):
                    jobs.append((main_arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))
            for ext_t in ext_order:
                n_e = 128 if ext_t.startswith("ms3_") else 32
                utd_e = 0.25 if ext_t == "adroit_hand_door" else 0.125
                cost_e = 1 if ext_t == "adroit_hand_door" else 2
                for s in (0, 1, 2):
                    jobs.append((main_arm, ext_t, s, 2_000_000, 250_000, n_e, utd_e, args.batch_size, cost_e))
        # 2. Leave-one-out necessity knockouts anchored strictly on `main_arm`
        ko_arms = [a for a in arms if a != main_arm]
        for task in canon_order:
            spec = TASK_SPECS[task]
            for arm in ko_arms:
                for s in (0, 1, 2):
                    jobs.append((arm, task, s, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))
        for ext_t in ext_order:
            n_e = 128 if ext_t.startswith("ms3_") else 32
            utd_e = 0.25 if ext_t == "adroit_hand_door" else 0.125
            cost_e = 1 if ext_t == "adroit_hand_door" else 2
            for arm in ko_arms:
                for s in (0, 1):
                    jobs.append((arm, ext_t, s, 2_000_000, 250_000, n_e, utd_e, args.batch_size, cost_e))
        tasks = canon_order + ext_order
        summary_out = root / "results" / f"pmcc_{main_arm}_master_knockout_summary.json"
    else:
        arms = [args.arm]
        tasks = list(ALL_TASKS)
        seeds = [0, 1, 2]
        for task in tasks:
            spec = TASK_SPECS[task]
            for seed in seeds:
                jobs.append((args.arm, task, seed, int(spec.budget_steps), int(spec.eval_interval), 8, 0.125, args.batch_size, 1))
        summary_out = root / "results" / f"pmcc_clean_canonical_8task_{args.arm}_summary.json"

    fixed_gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()] if args.gpus else None
    initial_gpus = fixed_gpus if fixed_gpus is not None else query_available_gpus()
    active_By_gpu: Dict[int, List[Any]] = {g: [] for g in range(8)}
    pending = []
    for jb in jobs:
        arm, task, seed, bud, ev_int, n_env, utd, bsz, cost = jb
        out_fp = res_dir / arm / f"{task}_seed{seed}.json"
        if out_fp.exists():
            print(f"[SKIP DONE] {arm} | {task} | s{seed}", flush=True)
        else:
            pending.append(jb)

    total = len(pending)
    done = 0
    t_start = time.perf_counter()
    print(f"Launching {total} PMCC-Clean jobs across available GPUs {initial_gpus} (slots/gpu={args.slots_per_gpu})...", flush=True)

    saved_canonical_mid = False
    saved_arms_canon: set[str] = set()
    saved_arms_full12: set[str] = set()
    while pending or any(active_By_gpu.values()):
        avail_gpus = fixed_gpus if fixed_gpus is not None else sorted(set(initial_gpus) | set(query_available_gpus()))
        for g, plist in list(active_By_gpu.items()):
            still = []
            for p, lf, jb, t0 in plist:
                rc = p.poll()
                if rc is None:
                    still.append((p, lf, jb, t0))
                else:
                    lf.close()
                    done += 1
                    st = "OK" if rc == 0 else f"ERR({rc})"
                    print(f"[{st} {done}/{total}] GPU={g} {jb[0]} | {jb[1]} | s{jb[2]} ({time.perf_counter()-t0:.1f}s)", flush=True)
            active_By_gpu[g] = still

        if args.mode in ("extreme_c14_full", "evolve_c17_bptt", "evolve_c18_clean_fp", "evolve_rep_val_v123", "evolve_v4_wave3", "evolve_v5_wave3", "evolve_v6_wave3", "evolve_v7_wave3", "evolve_v12_apex", "evolve_v13_apex", "evolve_v14_apex", "evolve_v15_apex", "evolve_v16_apex", "evolve_v17_apex", "evolve_v18_apex"):
            for watch_arm in ("c15_resolved", "c17_bptt_seq", "c18_clean_fp", "v1_proven_core", "v2_zero_const_asym", "v3_zero_const_vsub", "v4_rep_val_final", "v5_rep_val_clean", "v6_bellman_breakthrough", "v7_pmcc_final", "v8_pmcc_paramfree", "v12_apex", "v12_apex_fast", "p1_mpo_actor", "p2_oac_return", "p3_utd050", "v13_apex", "v13_traj_clean", "v13_utd025_norm", "v14_apex", "v14_clean_enc", "v15_apex", "v15_clean_enc", "v16_apex", "v16_clean_enc", "v17_apex", "v17_clean_enc", "v18_apex", "v18_clean_enc"):
                if watch_arm not in saved_arms_canon:
                    if all((res_dir / watch_arm / f"{ct}_seed{cs}.json").exists() for ct in ALL_TASKS for cs in (0, 1, 2)):
                        aggregate_summary(
                            res_dir,
                            [watch_arm],
                            list(ALL_TASKS),
                            [0, 1, 2],
                            root / "results" / f"pmcc_{watch_arm}_canonical_8task_summary.json",
                        )
                        saved_arms_canon.add(watch_arm)
                if watch_arm not in saved_arms_full12:
                    if all((res_dir / watch_arm / f"{t}_seed{cs}.json").exists() for t in tasks for cs in (0, 1, 2)):
                        aggregate_summary(
                            res_dir,
                            [watch_arm],
                            tasks,
                            [0, 1, 2],
                            root / "results" / f"pmcc_{watch_arm}_full_12benchmark_3seed_summary.json",
                        )
                        saved_arms_full12.add(watch_arm)

        if args.mode in ("full_12benchmark", "evolve_wave_ab", "knockout_verify", "extreme_c14_full", "evolve_c17_bptt", "evolve_c18_clean_fp", "evolve_rep_val_v123", "evolve_v4_wave3", "evolve_v5_wave3", "evolve_v6_wave3", "evolve_v7_wave3") and (not saved_canonical_mid):
            canon_done = all((res_dir / a / f"{ct}_seed{cs}.json").exists() for a in arms for ct in ALL_TASKS for cs in (0, 1, 2))
            if canon_done:
                mid_name = (
                    f"pmcc_clean_canonical_8task_{args.arm}_summary.json"
                    if args.mode == "full_12benchmark"
                    else f"pmcc_canonical_8task_{args.mode}_summary.json"
                )
                aggregate_summary(res_dir, arms, list(ALL_TASKS), [0, 1, 2], root / "results" / mid_name)
                saved_canonical_mid = True

        own_pids = {p.pid for g in active_By_gpu for (p, _, _, _) in active_By_gpu[g]}
        ext_slots, ext_adroit, ext_canon_gpus, ext_ms3_gpus, ext_running_jobs = inspect_external_workers(own_pids)
        pending = [jb for jb in pending if not (res_dir / jb[0] / f"{jb[1]}_seed{jb[2]}.json").exists()]
        if (not pending) and (not any(active_By_gpu.values())):
            break

        launched_any = True
        while pending and launched_any:
            launched_any = False
            is_split_mode = args.mode in ("extreme_c14_full", "evolve_c17_bptt", "evolve_c18_clean_fp", "evolve_rep_val_v123", "evolve_v4_wave3", "evolve_v5_wave3", "evolve_v6_wave3", "evolve_v7_wave3", "heldout_2026_hard", "evolve_v12_apex", "evolve_v13_apex", "evolve_v14_apex", "evolve_v15_apex", "evolve_v16_apex", "evolve_v17_apex", "evolve_v18_apex", "evolve_v19_apex", "evolve_v20_apex", "evolve_v21_apex", "evolve_v22_apex")
            if is_split_mode and len(avail_gpus) >= 4:
                has_pending_canon = any(((j[0], j[1], j[2]) not in ext_running_jobs) and (j[1] in TASK_SPECS or j[1].startswith("dmc_")) for j in pending)
                has_active_canon = any((x[2][1] in TASK_SPECS or x[2][1].startswith("dmc_")) for g in avail_gpus for x in active_By_gpu[g]) or bool(
                    ext_canon_gpus & set(avail_gpus)
                )
                physx_gpus = set(avail_gpus[-2:]) if (has_pending_canon or has_active_canon) else set(avail_gpus)
                canon_gpus = set(avail_gpus[:-2]) if has_pending_canon else set(avail_gpus)
            else:
                physx_gpus = set(avail_gpus)
                canon_gpus = set(avail_gpus)

            active_adroit = ext_adroit + sum(1 for g in avail_gpus for x in active_By_gpu[g] if x[2][1].startswith("adroit_"))
            has_pending_ms3 = any(((j[0], j[1], j[2]) not in ext_running_jobs) and j[1].startswith("ms3_") for j in pending)
            picked_idx, best_g = None, None
            for idx_p, jb_cand in enumerate(pending):
                if (jb_cand[0], jb_cand[1], jb_cand[2]) in ext_running_jobs:
                    continue
                c_task, c_cost = jb_cand[1], jb_cand[8]
                if c_task.startswith("adroit_") and active_adroit >= 12:
                    continue
                is_ms3 = c_task.startswith("ms3_")
                cand_gpus = sorted(physx_gpus) if is_ms3 else sorted(canon_gpus)
                if (not is_ms3) and is_split_mode and (not has_pending_ms3):
                    for pg in sorted(physx_gpus):
                        if (pg not in ext_ms3_gpus) and (not any(x[2][1].startswith("ms3_") for x in active_By_gpu[pg])) and pg not in cand_gpus:
                            cand_gpus.append(pg)
                best_load = 999999
                chosen_g = None
                for g in cand_gpus:
                    if is_ms3 and is_split_mode and ((g in ext_canon_gpus) or any((x[2][1] in TASK_SPECS or x[2][1].startswith("dmc_")) for x in active_By_gpu[g])):
                        continue
                    used = ext_slots.get(g, 0) + sum(x[2][8] for x in active_By_gpu[g])
                    gpu_cap = (
                        (args.slots_per_gpu + 6)
                        if (is_ms3 and g in physx_gpus and args.mode in ("evolve_c17_bptt", "evolve_c18_clean_fp", "evolve_rep_val_v123", "evolve_v4_wave3", "evolve_v5_wave3", "evolve_v6_wave3", "evolve_v7_wave3", "heldout_2026_hard"))
                        else args.slots_per_gpu
                    )
                    if used + c_cost <= gpu_cap and used < best_load:
                        best_load = used
                        chosen_g = g
                if chosen_g is not None:
                    picked_idx = idx_p
                    best_g = chosen_g
                    break

            if picked_idx is not None and best_g is not None:
                jb = pending.pop(picked_idx)
                arm, task, seed, bud, ev_int, n_env, utd, bsz, cost = jb
                log_path = log_dir / f"{arm}__{task}__s{seed}.log"
                lf = open(log_path, "w")
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(best_g)
                env["PYTHONPATH"] = str(root)
                cmd = [
                    sys.executable,
                    "-m",
                    "src.paradigms.run_pmcc_clean_sweep",
                    "--worker",
                    "--mode",
                    args.mode,
                    "--arm",
                    arm,
                    "--task",
                    task,
                    "--seed",
                    str(seed),
                    "--budget",
                    str(bud),
                    "--eval-interval",
                    str(ev_int),
                    "--num-envs",
                    str(n_env),
                    "--utd",
                    str(utd),
                    "--batch-size",
                    str(bsz),
                    "--lr",
                    str(args.lr),
                    "--results-dir",
                    str(res_dir),
                ]
                proc = subprocess.Popen(cmd, cwd=str(root), env=env, stdout=lf, stderr=subprocess.STDOUT)
                active_By_gpu[best_g].append((proc, lf, jb, time.perf_counter()))
                print(f"[LAUNCH] GPU={best_g} {arm} | {task} | s{seed} (budget={bud}, B={bsz})", flush=True)
                time.sleep(0.12)
                launched_any = True

        if pending or any(active_By_gpu.values()):
            time.sleep(2.0)

    aggregate_summary(res_dir, arms, tasks, seeds, summary_out)
    print(f"All {total} jobs completed in {(time.perf_counter()-t_start)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
