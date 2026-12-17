"""
Expanded 16-Task Multi-Domain Continuous Control Suite (T1-T16).

Imports T1-T8 unaltered from `src.envs.suite` and adds 8 new expansion tasks (T9-T16):
  - T9:  dmc_dog_walk          (dm_control: dog/walk — 223D obs, 38D act)
  - T10: dmc_quadruped_run     (dm_control: quadruped/run — 78D obs, 12D act)
  - T11: dmc_cheetah_run       (dm_control: cheetah/run — 17D obs, 6D act)
  - T12: dmc_reacher_hard      (dm_control: reacher/hard — 6D obs, 2D act, sparse target)
  - T13: dmc_finger_turn_hard  (dm_control: finger/turn_hard — 12D obs, 2D act, contact turn)
  - T14: mw_button_press       (Meta-World: button-press-topdown-v3 across 50 goals — 39D obs, 4D act)
  - T15: mw_window_open        (Meta-World: window-open-v3 across 50 goals — 39D obs, 4D act)
  - T16: ant_posonly_delayed20 (Ant-v5 velocity-masked qpos[:15] ONLY + 20-step bundled delayed reward)

Also provides `evaluate_ext16_policy` and `save_ext16_result` matching `src.eval.protocol`
with 100% identical held-out evaluation seeds and JSON schema.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import numpy as np

from src.envs.suite import (
    ALL_TASKS as BASE_TASKS_8,
    CORE_TASKS,
    TASK_SPECS as BASE_TASK_SPECS,
    DMControlGymWrapper,
    DelayedRewardWrapper,
    Float32CanonicalWrapper,
    MetaWorldMT1Wrapper,
    PositionOnlyNonMarkovWrapper,
    TaskSpec,
    make_env as make_base_env,
)
from src.eval.protocol import (
    RESULTS_ROOT,
    EvalActor,
    FunctionEvalActor,
    bootstrap_ci,
    compute_iqm,
    evaluate_policy as evaluate_base_policy,
    save_run_result as save_base_run_result,
)


EXPANSION_TASK_SPECS: Dict[str, TaskSpec] = {
    "dmc_dog_walk": TaskSpec(
        task_id="dmc_dog_walk",
        regime="R1_HighDoF_Locomotion",
        description="DMControl dog/walk (223D obs, 38D act): 38-DoF articulated quadruped gait",
        budget_steps=300_000,
        eval_interval=25_000,
        max_episode_steps=1000,
    ),
    "dmc_quadruped_run": TaskSpec(
        task_id="dmc_quadruped_run",
        regime="R1_HighDoF_Locomotion",
        description="DMControl quadruped/run (78D obs, 12D act): 12-DoF 3D quadruped running",
        budget_steps=300_000,
        eval_interval=25_000,
        max_episode_steps=1000,
    ),
    "dmc_cheetah_run": TaskSpec(
        task_id="dmc_cheetah_run",
        regime="R1_HighDoF_Locomotion",
        description="DMControl cheetah/run (17D obs, 6D act): high-speed planar bounding gait",
        budget_steps=300_000,
        eval_interval=25_000,
        max_episode_steps=1000,
    ),
    "dmc_reacher_hard": TaskSpec(
        task_id="dmc_reacher_hard",
        regime="R3_LongHorizon_SparseDelayed",
        description="DMControl reacher/hard (6D obs, 2D act): precision sparse small-sphere target reach",
        budget_steps=300_000,
        eval_interval=25_000,
        max_episode_steps=1000,
    ),
    "dmc_finger_turn_hard": TaskSpec(
        task_id="dmc_finger_turn_hard",
        regime="R2_Contact_Manipulation",
        description="DMControl finger/turn_hard (12D obs, 2D act): non-prehensile spinner contact manipulation",
        budget_steps=300_000,
        eval_interval=25_000,
        max_episode_steps=1000,
    ),
    "mw_button_press": TaskSpec(
        task_id="mw_button_press",
        regime="R2_Contact_Manipulation",
        description="Meta-World button-press-topdown-v3 across 50 randomized goal poses (39D obs, 4D act)",
        budget_steps=300_000,
        eval_interval=25_000,
        max_episode_steps=500,
    ),
    "mw_window_open": TaskSpec(
        task_id="mw_window_open",
        regime="R2_Contact_Manipulation",
        description="Meta-World window-open-v3 across 50 randomized goal poses (39D obs, 4D act)",
        budget_steps=300_000,
        eval_interval=25_000,
        max_episode_steps=500,
    ),
    "ant_posonly_delayed20": TaskSpec(
        task_id="ant_posonly_delayed20",
        regime="R4_NonMarkovian_Adaptive",
        description="Ant-v5 velocity-masked qpos[:15] ONLY (+noise) + 20-step bundled delayed reward (15D obs, 8D act)",
        budget_steps=300_000,
        eval_interval=25_000,
        max_episode_steps=1000,
    ),
}

EXT16_TASK_SPECS: Dict[str, TaskSpec] = {
    **BASE_TASK_SPECS,
    **EXPANSION_TASK_SPECS,
}

EXPANSION_TASKS_8: List[str] = list(EXPANSION_TASK_SPECS.keys())
ALL_TASKS_16: List[str] = list(EXT16_TASK_SPECS.keys())


def make_ext16_env(task_id: str, seed: int = 0) -> gym.Env:
    """Instantiate a single standardized environment from T1-T16."""
    if task_id in BASE_TASK_SPECS:
        return make_base_env(task_id, seed=seed)
    if task_id not in EXPANSION_TASK_SPECS:
        raise ValueError(f"Unknown task_id '{task_id}'. Valid tasks: {ALL_TASKS_16}")

    if task_id == "dmc_dog_walk":
        return DMControlGymWrapper("dog", "walk", seed=seed)
    elif task_id == "dmc_quadruped_run":
        return DMControlGymWrapper("quadruped", "run", seed=seed)
    elif task_id == "dmc_cheetah_run":
        return DMControlGymWrapper("cheetah", "run", seed=seed)
    elif task_id == "dmc_reacher_hard":
        return DMControlGymWrapper("reacher", "hard", seed=seed)
    elif task_id == "dmc_finger_turn_hard":
        return DMControlGymWrapper("finger", "turn_hard", seed=seed)
    elif task_id == "mw_button_press":
        return MetaWorldMT1Wrapper("button-press-topdown-v3", seed=seed)
    elif task_id == "mw_window_open":
        return MetaWorldMT1Wrapper("window-open-v3", seed=seed)
    elif task_id == "ant_posonly_delayed20":
        # Include x,y root positions in obs[:15] so obs[:15] is strictly qpos[:15] with 0% velocity leakage
        base = Float32CanonicalWrapper(
            gym.make("Ant-v5", exclude_current_positions_from_observation=False)
        )
        pos_only = PositionOnlyNonMarkovWrapper(base, pos_dim=15, noise_std=0.01, seed=seed)
        return DelayedRewardWrapper(pos_only, delay_steps=20)
    else:
        raise AssertionError(task_id)


def make_ext16_vec_env(
    task_id: str,
    num_envs: int,
    base_seed: int = 0,
    async_envs: bool = False,
) -> gym.vector.VectorEnv:
    """Create a vectorized environment for any task in T1-T16."""
    fns: List[Callable[[], gym.Env]] = [
        (lambda rank=i: make_ext16_env(task_id, seed=base_seed + rank * 997))
        for i in range(num_envs)
    ]
    if async_envs and num_envs > 1:
        return gym.vector.AsyncVectorEnv(fns)
    return gym.vector.SyncVectorEnv(fns)


def evaluate_ext16_policy(
    task_id: str,
    actor: EvalActor | Callable[[np.ndarray], np.ndarray],
    num_episodes: int = 16,
    eval_seed_base: int = 100_000,
) -> Dict[str, float]:
    """
    Evaluate an agent deterministically on held-out seeds (`100_000 + ep * 131`),
    delegating to `src.eval.protocol.evaluate_policy` on T1-T8 and running the exact
    same protocol on T9-T16.
    """
    if task_id in BASE_TASK_SPECS:
        return evaluate_base_policy(
            task_id=task_id,
            actor=actor,
            num_episodes=num_episodes,
            eval_seed_base=eval_seed_base,
        )

    if not hasattr(actor, "reset_episode"):
        actor = FunctionEvalActor(actor)  # type: ignore[arg-type]

    env = make_ext16_env(task_id, seed=eval_seed_base)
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


def save_ext16_result(
    algo_name: str,
    task_id: str,
    seed: int,
    checkpoints: List[Dict[str, Any]],
    config: Dict[str, Any],
    extra_metrics: Optional[Dict[str, Any]] = None,
    results_root: Path = RESULTS_ROOT,
) -> Path:
    """
    Save single-seed learning curve and summary metrics to `/results/{algo_name}/{task_id}_seed{seed}.json`
    with the exact JSON schema of `src.eval.protocol.save_run_result`.
    """
    if task_id in BASE_TASK_SPECS:
        return save_base_run_result(
            algo_name=algo_name,
            task_id=task_id,
            seed=seed,
            checkpoints=checkpoints,
            config=config,
            extra_metrics=extra_metrics,
            results_root=results_root,
        )

    spec = EXT16_TASK_SPECS[task_id]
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
        "regime": spec.regime,
        "seed": int(seed),
        "budget_steps": spec.budget_steps,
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


def aggregate_ext16_task_results(
    algo_name: str,
    task_id: str,
    results_root: Path = RESULTS_ROOT,
) -> Optional[Dict[str, Any]]:
    """Aggregate all available seeds for (algo_name, task_id) across T1-T16."""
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
