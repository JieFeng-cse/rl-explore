"""
Launcher for Exact `src/baselines/ppo.py` (`ppo_gae`) on the Expanded 16-Task Suite (`T9-T16`).

Does not modify `src/baselines/ppo.py`, `src/envs/suite.py`, or `src/eval/protocol.py`;
executes `ppo.train_ppo` with 100% identical fixed `PPOConfig()` hyperparameters and saves
standardized JSON outputs to `/results/ppo_gae/{task_id}_seed{seed}.json`.
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import torch

import src.baselines.ppo as ppo_mod
from src.envs.suite_ext16 import (
    ALL_TASKS_16,
    EXPANSION_TASKS_8,
    EXT16_TASK_SPECS,
    evaluate_ext16_policy,
    make_ext16_vec_env,
    save_ext16_result,
)

# Bind suite_ext16 specs & protocol-compatible evaluators into ppo_mod namespace
ppo_mod.TASK_SPECS = EXT16_TASK_SPECS
ppo_mod.ALL_TASKS = ALL_TASKS_16
ppo_mod.make_vec_env = make_ext16_vec_env
ppo_mod.evaluate_policy = evaluate_ext16_policy
ppo_mod.save_run_result = save_ext16_result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PPO+GAE Baseline on T9-T16 Expansion Tasks")
    parser.add_argument("--algo", type=str, default="ppo_gae", choices=["ppo_gae", "ppo_hist8", "ppo_gae_2m"])
    parser.add_argument("--tasks", type=str, nargs="+", default=EXPANSION_TASKS_8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--budget-steps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--torch-threads", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(max(1, args.torch_threads))
    for task_id in args.tasks:
        if task_id not in EXT16_TASK_SPECS:
            raise ValueError(f"Unknown task '{task_id}'. Valid: {ALL_TASKS_16}")
        for seed in args.seeds:
            ppo_mod.train_ppo(
                task_id=task_id,
                algo_name=args.algo,
                seed=int(seed),
                device=args.device,
                budget_override=args.budget_steps,
                eval_interval_override=args.eval_interval,
                save_results=not args.no_save,
                verbose=True,
            )


if __name__ == "__main__":
    main()
