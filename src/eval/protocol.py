"""
Standardized, Tamper-Proof Evaluation & Statistical Aggregation Protocol.

Every algorithm (PPO, SAC, and all new interaction-learning paradigms) MUST evaluate
using `evaluate_policy(...)` at checkpoints `0, eval_interval, 2*eval_interval, ..., budget_steps`
on held-out deterministic evaluation seeds (`100_000 + ep * 131`).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import numpy as np

from src.envs.suite import ALL_TASKS, TASK_SPECS, make_env

RESULTS_ROOT = Path("/data/jiefeng/agent-exploration/rl/results")


class EvalActor(Protocol):
    """Protocol for any Markov, history-conditioned, action-chunk, or memory-context controller."""

    def reset_episode(self) -> None:
        """Reset any per-episode causal observation/action history or chunk buffer."""
        ...

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Return deterministic evaluation action in [-1, 1]^d_a given current observation."""
        ...


class FunctionEvalActor:
    """Convenience wrapper turning a stateless callable `fn(obs) -> action` into an EvalActor."""

    def __init__(self, fn: Callable[[np.ndarray], np.ndarray]):
        self._fn = fn

    def reset_episode(self) -> None:
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self._fn(obs)


def compute_iqm(values: np.ndarray) -> float:
    """Interquartile Mean (Agarwal et al., Deep RL at the Edge of the Statistical Precipice)."""
    arr = np.sort(np.asarray(values, dtype=np.float64).ravel())
    n = len(arr)
    if n == 0:
        return 0.0
    if n < 4:
        return float(np.mean(arr))
    q25 = 0.25 * n
    q75 = 0.75 * n
    lo_idx = int(np.floor(q25))
    hi_idx = int(np.ceil(q75))
    weights = np.ones(hi_idx - lo_idx, dtype=np.float64)
    weights[0] -= q25 - lo_idx
    weights[-1] -= hi_idx - q75
    return float(np.sum(arr[lo_idx:hi_idx] * weights) / np.sum(weights))


def bootstrap_ci(
    values: np.ndarray,
    stat_fn: Callable[[np.ndarray], float] = compute_iqm,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Return (point_estimate, ci_low, ci_high) via bootstrap resampling."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    point = float(stat_fn(arr))
    if len(arr) == 1:
        return point, point, point
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample = arr[rng.integers(0, len(arr), size=len(arr))]
        stats[b] = stat_fn(sample)
    alpha = 0.5 * (1.0 - ci)
    lo = float(np.quantile(stats, alpha))
    hi = float(np.quantile(stats, 1.0 - alpha))
    return point, lo, hi


def evaluate_policy(
    task_id: str,
    actor: EvalActor | Callable[[np.ndarray], np.ndarray],
    num_episodes: int = 16,
    eval_seed_base: int = 100_000,
) -> Dict[str, float]:
    """
    Evaluate an agent deterministically on held-out seeds without modifying learner state.
    """
    if not hasattr(actor, "reset_episode"):
        actor = FunctionEvalActor(actor)  # type: ignore[arg-type]

    env = make_env(task_id, seed=eval_seed_base)
    returns: List[float] = []
    lengths: List[int] = []
    successes: List[float] = []

    for ep in range(num_episodes):
        ep_seed = eval_seed_base + ep * 131
        obs, _ = env.reset(seed=ep_seed)
        actor.reset_episode()
        done = False
        ep_ret = 0.0
        ep_len = 0
        ep_succ = 0.0
        while not done:
            act = actor.act(obs)
            obs, r, term, trunc, info = env.step(act)
            ep_ret += float(r)
            ep_len += 1
            if "is_success" in info:
                ep_succ = max(ep_succ, float(info["is_success"]))
            done = bool(term or trunc)
        returns.append(ep_ret)
        lengths.append(ep_len)
        if "is_success" in info:
            successes.append(ep_succ)

    env.close()
    ret_arr = np.asarray(returns, dtype=np.float64)
    res: Dict[str, float] = {
        "mean_return": float(np.mean(ret_arr)),
        "iqm_return": compute_iqm(ret_arr),
        "std_return": float(np.std(ret_arr)),
        "median_return": float(np.median(ret_arr)),
        "min_return": float(np.min(ret_arr)),
        "max_return": float(np.max(ret_arr)),
        "mean_length": float(np.mean(lengths)),
    }
    if successes:
        res["success_rate"] = float(np.mean(successes))
    return res


def save_run_result(
    algo_name: str,
    task_id: str,
    seed: int,
    checkpoints: List[Dict[str, Any]],
    config: Dict[str, Any],
    extra_metrics: Optional[Dict[str, Any]] = None,
    results_root: Path = RESULTS_ROOT,
) -> Path:
    """Save single-seed learning curve and summary metrics to standardized JSON."""
    out_dir = results_root / algo_name
    out_dir.mkdir(parents=True, exist_ok=True)
    steps = np.asarray([c["step"] for c in checkpoints], dtype=np.float64)
    means = np.asarray([c["mean_return"] for c in checkpoints], dtype=np.float64)
    iqms = np.asarray([c["iqm_return"] for c in checkpoints], dtype=np.float64)

    if len(steps) > 1 and (steps[-1] - steps[0]) > 0:
        aulc_mean = float(np.trapezoid(means, steps) / (steps[-1] - steps[0]))
        aulc_iqm = float(np.trapezoid(iqms, steps) / (steps[-1] - steps[0]))
    else:
        aulc_mean = float(means[-1]) if len(means) else 0.0
        aulc_iqm = float(iqms[-1]) if len(iqms) else 0.0

    payload = {
        "algo": algo_name,
        "task_id": task_id,
        "regime": TASK_SPECS[task_id].regime,
        "seed": int(seed),
        "budget_steps": TASK_SPECS[task_id].budget_steps,
        "final_mean_return": float(means[-1]) if len(means) else 0.0,
        "final_iqm_return": float(iqms[-1]) if len(iqms) else 0.0,
        "best_mean_return": float(np.max(means)) if len(means) else 0.0,
        "aulc_mean_return": aulc_mean,
        "aulc_iqm_return": aulc_iqm,
        "final_success_rate": float(checkpoints[-1].get("success_rate", -1.0)) if checkpoints else -1.0,
        "wall_time_sec": float(checkpoints[-1].get("wall_time_sec", 0.0)) if checkpoints else 0.0,
        "config": config,
        "extra_metrics": extra_metrics or {},
        "checkpoints": checkpoints,
    }
    out_path = out_dir / f"{task_id}_seed{seed}.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    return out_path


def aggregate_task_results(
    algo_name: str,
    task_id: str,
    results_root: Path = RESULTS_ROOT,
) -> Optional[Dict[str, Any]]:
    """Aggregate all available seeds for (algo_name, task_id)."""
    out_dir = results_root / algo_name
    if not out_dir.exists():
        return None
    files = sorted(out_dir.glob(f"{task_id}_seed*.json"))
    if not files:
        return None

    runs = [json.loads(p.read_text()) for p in files]
    finals = np.asarray([r["final_mean_return"] for r in runs], dtype=np.float64)
    aulcs = np.asarray([r["aulc_mean_return"] for r in runs], dtype=np.float64)
    iqm_pt, iqm_lo, iqm_hi = bootstrap_ci(finals, compute_iqm)
    mean_pt, mean_lo, mean_hi = bootstrap_ci(finals, lambda x: float(np.mean(x)))
    aulc_iqm = compute_iqm(aulcs)

    # Align checkpoint curves across seeds by step
    step_grid = [c["step"] for c in runs[0]["checkpoints"]]
    curve = []
    for idx, st in enumerate(step_grid):
        vals = [
            r["checkpoints"][idx]["mean_return"]
            for r in runs
            if idx < len(r["checkpoints"]) and r["checkpoints"][idx]["step"] == st
        ]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            curve.append(
                {
                    "step": st,
                    "iqm": compute_iqm(arr),
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr)),
                    "n_seeds": len(vals),
                }
            )

    succs = [r["final_success_rate"] for r in runs if r.get("final_success_rate", -1.0) >= 0.0]
    return {
        "algo": algo_name,
        "task_id": task_id,
        "n_seeds": len(runs),
        "seeds": [r["seed"] for r in runs],
        "final_iqm": iqm_pt,
        "final_iqm_ci95": [iqm_lo, iqm_hi],
        "final_mean": mean_pt,
        "final_mean_ci95": [mean_lo, mean_hi],
        "final_std": float(np.std(finals)),
        "aulc_iqm": aulc_iqm,
        "aulc_mean": float(np.mean(aulcs)),
        "final_success_rate_mean": float(np.mean(succs)) if succs else None,
        "mean_wall_time_sec": float(np.mean([r["wall_time_sec"] for r in runs])),
        "curve": curve,
    }


def summarize_all_results(results_root: Path = RESULTS_ROOT) -> Dict[str, Dict[str, Any]]:
    """Build nested dictionary {algo_name: {task_id: summary_dict}} across all saved runs."""
    summary: Dict[str, Dict[str, Any]] = {}
    if not results_root.exists():
        return summary
    for algo_dir in sorted(results_root.iterdir()):
        if not algo_dir.is_dir():
            continue
        algo = algo_dir.name
        summary[algo] = {}
        for task_id in ALL_TASKS:
            agg = aggregate_task_results(algo, task_id, results_root=results_root)
            if agg is not None:
                summary[algo][task_id] = agg
    return summary
