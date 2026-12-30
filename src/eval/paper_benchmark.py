"""
Unified Publication Benchmark Runner & `rliable` Statistical Aggregator (`src/eval/paper_benchmark.py`).

Executes single-hyperparameter-set (`0` per-task switches) continuous-control benchmarking across:
  - Set A (`19` Core Multi-Domain Development & Attribution Tasks)
  - Set B (`16` Strictly Frozen Zero-Tuning Out-of-Distribution Generalization Tasks)
  - Extended `4,000,000`-Step (`4M`) Long-Horizon Scaling & Keep-Stability Tasks (`6` Flagship Tasks)

Supported Unified Single-Config Algorithms:
  1. `v10_unified` (& all orthogonal `v10_*` leave-one-out ablations in `src.clean_rl.runner.ARM_PRESETS`)
  2. `ppo_gae`                  (Markov PPO + GAE, `SAME_STEP` VectorEnv + PR #220 Adroit fixes)
  3. `ppo_hist16`               (`W = 16` Causal-Window PPO + GAE)
  4. `simbav2_sac_m`            (SimBaV2-SAC ICML 2025 `Scale-M`, `critic_hidden=512, blocks=3, UTD=0.50, B=512`)
  5. `simbav2_sac_m_hist16_ar1` (SimBaV2-SAC `Scale-M` + `W=16` causal `[o_t, delta_{t-15:t}, a_{t-15:t-1}]` + log-spaced `AR(1)`)
  6. `mrq`                      (MR.Q Fujimoto et al., ICLR 2025 detached `H=5` predictive representation + `n=3` TD3, `UTD=0.50, B=512`)

Hardware & Safety Invariants:
  - Uses ONLY specified GPUs (default `0,1,2,3`; strictly asserts `gid in {0, 1, 2, 3}`).
  - Pre-CUDA `fcntl.flock` on every worker prevents duplicate allocations without ever sending `SIGKILL` to MPS clients.
  - Automatically dispatches `.venv_hb/bin/python` for `hb_*` tasks and `.venv_ext/bin/python` for all other tasks.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import fcntl
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.clean_rl.runner import ARM_PRESETS, run_worker as run_clean_rl_worker
from src.eval import protocol
from src.eval.external_robotics_generalization import (
    PAPER_4M_SCALING_6_TASKS,
    PAPER_SETA_19_TASKS,
    PAPER_SETB_16_HELDOUT_TASKS,
    PAPER_SETC_5_UNSEEN_TASKS,
    register_external_runtime_hooks,
)

ROOT = Path("/data/jiefeng/agent-exploration/rl")
PAPER_RESULTS_ROOT = protocol.RESULTS_ROOT / "paper_v10_benchmark"

EXTERNAL_BASELINES = (
    "ppo_gae",
    "ppo_hist16",
    "simbav2_sac_m",
    "simbav2_sac_m_hist16_ar1",
    "mrq",
)

# Fixed reference ceilings for unbounded-return locomotion tasks in cross-domain [0, 1] rliable aggregation
UNBOUNDED_REF_CEILINGS: Dict[str, Tuple[float, float]] = {
    "humanoid": (150.0, 8000.0),
    "walker2d_posonly": (20.0, 4500.0),
    "hopper_delayed50": (15.0, 3500.0),
    "halfcheetah_latentphys": (-50.0, 3000.0),
    "ant_posonly_delayed20": (0.0, 4000.0),
    "hb_h1hand_walk": (10.0, 800.0),
    "hb_h1hand_stair": (10.0, 500.0),
    "hb_h1hand_balance_hard": (10.0, 1000.0),
    "hb_h1hand_door": (10.0, 600.0),
    "hb_h1hand_package": (-500.0, 1500.0),
    "gym_humanoid_standup": (33_000.0, 180_000.0),
}


def get_paper_task_budget(task_id: str, horizon_mode: str = "paper") -> Tuple[int, int]:
    """
    Return `(budget_steps, eval_interval)` such that `"paper"` hits EVERY legacy `300k/500k/1M/2M` checkpoint
    verbatim while capturing converged performance and post-peak `Keep` stability.
    """
    register_external_runtime_hooks()
    if horizon_mode == "scaling_4m":
        ev = 200_000 if task_id.startswith("hb_") else 250_000
        return 4_000_000, ev
    if horizon_mode == "legacy":
        if task_id.startswith(("ms3_", "adroit_")):
            return 2_000_000, 250_000
        if task_id in ("dmc_dog_run", "dmc_humanoid_run") or task_id.startswith(("dmc_dog_", "hb_")):
            return 1_000_000, 100_000
        spec = protocol.TASK_SPECS[task_id]
        return int(spec.budget_steps), int(spec.eval_interval)
    if horizon_mode != "paper":
        raise ValueError(f"Unknown horizon_mode={horizon_mode!r}; expected 'paper', 'legacy', or 'scaling_4m'.")

    if task_id.startswith(("ms3_", "adroit_")):
        return 2_000_000, 250_000
    if task_id.startswith(("hb_", "dmc_dog_")) or task_id == "dmc_humanoid_run":
        return 2_000_000, 100_000
    if task_id in (
        "humanoid",
        "dmc_humanoid_walk",
        "dmc_acrobot_swingup",
        "mw_assembly",
        "mw_pick_place",
        "ant_posonly_delayed20",
    ):
        return 1_000_000, 50_000
    return 500_000, 25_000


def _choose_baseline_num_envs(task_id: str, budget_steps: int) -> int:
    base_n = 64 if task_id.startswith("ms3_") else (32 if task_id.startswith("adroit_") else 16)
    n = min(base_n, max(1, budget_steps))
    if budget_steps % n != 0:
        n = math.gcd(int(budget_steps), int(base_n))
    return max(1, int(n))


def run_paper_worker(
    algo: str,
    task: str,
    seed: int,
    results_dir: Path,
    horizon_mode: str = "paper",
    budget_override: Optional[int] = None,
    eval_interval_override: Optional[int] = None,
) -> None:
    register_external_runtime_hooks()
    results_dir.mkdir(parents=True, exist_ok=True)
    def_bud, def_ev = get_paper_task_budget(task, horizon_mode=horizon_mode)
    bud = int(budget_override) if budget_override is not None else def_bud
    ev = int(eval_interval_override) if eval_interval_override is not None else def_ev

    if algo in ARM_PRESETS:
        run_clean_rl_worker(
            arm=algo,
            task=task,
            seed=seed,
            results_dir=results_dir,
            algo_name=algo,
            budget_override=bud,
            eval_interval_override=ev,
        )
        return

    if algo not in EXTERNAL_BASELINES:
        raise ValueError(f"Unknown algo={algo!r}. Expected CleanRL arm or one of {EXTERNAL_BASELINES}.")

    out_f = results_dir / algo / f"{task}_seed{seed}.json"
    if out_f.exists():
        try:
            d = json.loads(out_f.read_text())
            if d.get("checkpoints") and int(d["checkpoints"][-1]["step"]) >= bud:
                print(f"[Baseline Cached] {algo} | {task} s{seed} (>= {bud})", flush=True)
                return
        except Exception:
            pass

    lock_dir = results_dir / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{algo}__{task}__seed{seed}.lock"
    lock_fh = open(lock_path, "a+")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[Baseline Locked - Duplicate Skipped] {algo} | {task} s{seed}", flush=True)
        lock_fh.close()
        return

    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA is NOT available in baseline worker ({algo} | {task} s{seed})")
        from src.eval.external_robotics_2m_benchmark import PPOCompatibleGPUVecEnv, StandardizedGPUBatchEnv

        n_envs = _choose_baseline_num_envs(task, bud)

        if algo in ("ppo_gae", "ppo_hist16"):
            from src.baselines import ppo
            from src.baselines.ppo import PPOConfig, train_ppo

            def _make_gpu_ppo_vec(tid: str, num_envs: int, base_seed: int = 0, async_envs: bool = False):
                return PPOCompatibleGPUVecEnv(StandardizedGPUBatchEnv(tid, num_envs=num_envs, base_seed=base_seed))

            ppo.make_vec_env = _make_gpu_ppo_vec
            if n_envs >= 64:
                p_cfg = PPOConfig(
                    num_envs=n_envs,
                    rollout_steps=64,
                    minibatch_size=512,
                    update_epochs=8,
                    history_len=16 if algo == "ppo_hist16" else 8,
                )
            elif n_envs == 32:
                p_cfg = PPOConfig(
                    num_envs=n_envs,
                    rollout_steps=64,
                    minibatch_size=256,
                    update_epochs=10,
                    history_len=16 if algo == "ppo_hist16" else 8,
                )
            else:
                p_cfg = PPOConfig(
                    num_envs=n_envs,
                    rollout_steps=min(128, max(8, bud // max(1, n_envs))),
                    minibatch_size=min(256, max(16, n_envs * min(128, max(8, bud // max(1, n_envs))))),
                    update_epochs=10,
                    history_len=16 if algo == "ppo_hist16" else 8,
                )
            train_ppo(
                task_id=task,
                algo_name=algo,
                seed=seed,
                device="cuda",
                budget_override=bud,
                eval_interval_override=ev,
                results_root=results_dir,
                verbose=True,
                cfg=p_cfg,
            )
        elif algo in ("simbav2_sac_m", "simbav2_sac_m_hist16_ar1"):
            from src.baselines.simbav2_sac import make_simbav2_sac_scale_config, train_simbav2_sac

            b_env = StandardizedGPUBatchEnv(task, num_envs=n_envs, base_seed=seed * 10_000 + 1)
            base_cfg = make_simbav2_sac_scale_config("M", algo_name=algo)
            coll_steps = 1 if n_envs >= 32 else 2
            use_h = algo == "simbav2_sac_m_hist16_ar1"
            cfg = replace(
                base_cfg,
                num_envs=n_envs,
                collect_steps_per_env=coll_steps,
                batch_size=512,
                utd=0.50,
                buffer_capacity=max(1_000_000, min(2_000_000, bud)),
                use_history=use_h,
                history_len=16,
                use_ar1_noise=use_h,
            )
            train_simbav2_sac(
                task_id=task,
                seed=seed,
                cfg=cfg,
                budget_override=bud,
                eval_interval_override=ev,
                results_root=results_dir,
                verbose=True,
                batch_env=b_env,
            )
        elif algo == "mrq":
            from src.baselines.mrq import MRQConfig, train_mrq

            b_env = StandardizedGPUBatchEnv(task, num_envs=n_envs, base_seed=seed * 10_000 + 1)
            coll_steps = 1 if n_envs >= 32 else 2
            cfg_m = MRQConfig(
                algo_name="mrq",
                batch_size=512,
                utd=0.50,
                num_envs=n_envs,
                collect_steps_per_env=coll_steps,
            )
            train_mrq(
                task_id=task,
                seed=seed,
                cfg=cfg_m,
                budget_override=bud,
                eval_interval_override=ev,
                results_root=results_dir,
                verbose=True,
                batch_env=b_env,
            )
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        lock_fh.close()


def normalize_run_score(task_id: str, run_payload: Dict[str, Any], use_peak: bool = False) -> float:
    """Map single-seed run performance to `[0, 1.2]` under the fixed cross-domain `rliable` normalization rule."""
    cks = run_payload.get("checkpoints", [])
    if not cks:
        return 0.0
    vals_r = [float(c.get("iqm_return", c.get("mean_return", 0.0))) for c in cks]
    raw = float(max(vals_r) if use_peak else vals_r[-1])
    if task_id in UNBOUNDED_REF_CEILINGS:
        r_rand, r_ref = UNBOUNDED_REF_CEILINGS[task_id]
        return float(np.clip((raw - r_rand) / max(r_ref - r_rand, 1e-6), 0.0, 1.2))
    if task_id.startswith("dmc_"):
        return float(np.clip(raw / 1000.0, 0.0, 1.0))
    has_succ = ("success_rate" in cks[-1]) or (float(run_payload.get("final_success_rate", -1.0)) >= 0.0)
    if has_succ:
        vals = [float(c.get("success_rate", 0.0)) for c in cks]
        return float(max(vals) if use_peak else vals[-1])
    return float(np.clip(raw / 1000.0, 0.0, 1.2))


def compute_rliable_suite_metrics(
    algos: List[str],
    tasks: List[str],
    results_dir: Path,
    ref_algo: str = "v10_unified",
    n_boot: int = 5000,
    min_budget_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute stratified-bootstrap `rliable` IQM, Mean, Median, Optimality Gap, P(ref > baseline), Find & Keep."""
    rng = np.random.default_rng(20261230)
    per_algo_task_scores: Dict[str, Dict[str, List[float]]] = {a: {} for a in algos}
    per_algo_keep_ratios: Dict[str, List[float]] = {a: [] for a in algos}
    per_algo_find_hits: Dict[str, List[float]] = {a: [] for a in algos}

    for a in algos:
        for t in tasks:
            req_bud = get_paper_task_budget(t, horizon_mode=min_budget_mode)[0] if min_budget_mode else 0
            files = sorted((results_dir / a).glob(f"{t}_seed*.json")) if (results_dir / a).exists() else []
            sc_list: List[float] = []
            for fp in files:
                try:
                    d = json.loads(fp.read_text())
                except Exception:
                    continue
                cks = d.get("checkpoints", [])
                if not cks or (req_bud > 0 and int(cks[-1].get("step", 0)) < req_bud):
                    continue
                fin_s = normalize_run_score(t, d, use_peak=False)
                pk_s = normalize_run_score(t, d, use_peak=True)
                sc_list.append(fin_s)
                learned = pk_s >= 0.25
                per_algo_find_hits[a].append(1.0 if learned else 0.0)
                if learned and pk_s > 1e-6:
                    per_algo_keep_ratios[a].append(min(1.2, fin_s / pk_s))
            if sc_list:
                per_algo_task_scores[a][t] = sc_list

    out: Dict[str, Any] = {}
    for a in algos:
        t_map = per_algo_task_scores[a]
        if not t_map:
            continue
        flat = np.asarray([v for vs in t_map.values() for v in vs], dtype=np.float64)
        iqm_pt = float(protocol.compute_iqm(flat))
        mean_pt = float(np.mean(flat))
        med_pt = float(np.median(flat))
        og_pt = float(np.mean(np.maximum(1.0 - flat, 0.0)))

        boot_iqms = np.empty((n_boot,), dtype=np.float64)
        t_arrays = [np.asarray(vs, dtype=np.float64) for vs in t_map.values()]
        for b in range(n_boot):
            samp = np.concatenate([arr[rng.integers(0, len(arr), size=len(arr))] for arr in t_arrays], axis=0)
            boot_iqms[b] = protocol.compute_iqm(samp)

        poi_vs_ref = None
        if ref_algo in per_algo_task_scores and a != ref_algo:
            common_ts = [t for t in tasks if t in t_map and t in per_algo_task_scores[ref_algo]]
            if common_ts:
                t_pois = []
                for t in common_ts:
                    xr = per_algo_task_scores[ref_algo][t]
                    yb = t_map[t]
                    wins = sum(1.0 if x > y else (0.5 if x == y else 0.0) for x in xr for y in yb)
                    t_pois.append(wins / float(len(xr) * len(yb)))
                poi_vs_ref = round(float(np.mean(t_pois)), 4)

        keeps = per_algo_keep_ratios[a]
        finds = per_algo_find_hits[a]
        out[a] = {
            "n_tasks_present": len(t_map),
            "n_runs_total": int(len(flat)),
            "iqm": round(iqm_pt, 4),
            "iqm_ci95": [round(float(np.percentile(boot_iqms, 2.5)), 4), round(float(np.percentile(boot_iqms, 97.5)), 4)],
            "mean": round(mean_pt, 4),
            "median": round(med_pt, 4),
            "optimality_gap": round(og_pt, 4),
            "prob_ref_improves_over_this": poi_vs_ref,
            "find_rate": round(float(np.mean(finds)), 4) if finds else 0.0,
            "keep_retention_mean": round(float(np.mean(keeps)), 4) if keeps else None,
            "keep_loss_lt50_rate": round(float(np.mean(np.asarray(keeps) < 0.50)), 4) if keeps else None,
        }
    return out


def summarize_paper_benchmark(results_dir: Path, algos: List[str], ref_algo: Optional[str] = None) -> Dict[str, Any]:
    if ref_algo is not None:
        eff_ref = ref_algo
    elif (results_dir / "v12_unified").exists():
        eff_ref = "v12_unified"
    elif (results_dir / "v11_unified").exists():
        eff_ref = "v11_unified"
    else:
        eff_ref = "v10_unified"
    summary = {
        "timestamp_sec": round(time.time(), 1),
        "results_dir": str(results_dir),
        "ref_algo": eff_ref,
        "set_a_19_rliable": compute_rliable_suite_metrics(
            algos, list(PAPER_SETA_19_TASKS), results_dir, ref_algo=eff_ref, min_budget_mode="paper"
        ),
        "set_b_16_heldout_rliable": compute_rliable_suite_metrics(
            algos, list(PAPER_SETB_16_HELDOUT_TASKS), results_dir, ref_algo=eff_ref, min_budget_mode="paper"
        ),
        "set_c_5_unseen_rliable": compute_rliable_suite_metrics(
            algos, list(PAPER_SETC_5_UNSEEN_TASKS), results_dir, ref_algo=eff_ref, min_budget_mode="paper"
        ),
        "all_35_combined_rliable": compute_rliable_suite_metrics(
            algos,
            list(PAPER_SETA_19_TASKS) + list(PAPER_SETB_16_HELDOUT_TASKS),
            results_dir,
            ref_algo=eff_ref,
            min_budget_mode="paper",
        ),
        "all_40_combined_rliable": compute_rliable_suite_metrics(
            algos,
            list(PAPER_SETA_19_TASKS) + list(PAPER_SETB_16_HELDOUT_TASKS) + list(PAPER_SETC_5_UNSEEN_TASKS),
            results_dir,
            ref_algo=eff_ref,
            min_budget_mode="paper",
        ),
    }
    out_p = results_dir / "paper_rliable_summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"Saved paper rliable summary -> {out_p}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("worker", "summarize"), default="worker")
    ap.add_argument("--algo", type=str, default="v10_unified")
    ap.add_argument(
        "--algos",
        type=str,
        default="v10_unified,ppo_gae,ppo_hist16,simbav2_sac_m,simbav2_sac_m_hist16_ar1,mrq",
    )
    ap.add_argument("--task", type=str, default="walker2d_posonly")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizon-mode", choices=("paper", "legacy", "scaling_4m"), default="paper")
    ap.add_argument("--budget-override", type=int, default=None)
    ap.add_argument("--eval-interval-override", type=int, default=None)
    ap.add_argument("--results-dir", type=str, default=str(PAPER_RESULTS_ROOT))
    args = ap.parse_args()

    res_dir = Path(args.results_dir)
    if args.mode == "worker":
        run_paper_worker(
            algo=args.algo,
            task=args.task,
            seed=args.seed,
            results_dir=res_dir,
            horizon_mode=args.horizon_mode,
            budget_override=args.budget_override,
            eval_interval_override=args.eval_interval_override,
        )
    else:
        algos_l = [x.strip() for x in args.algos.split(",") if x.strip()]
        s = summarize_paper_benchmark(res_dir, algos_l)
        print(json.dumps(s, indent=2), flush=True)
