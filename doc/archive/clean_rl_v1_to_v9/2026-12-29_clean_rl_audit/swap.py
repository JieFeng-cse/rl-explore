"""Swap only components of trusted saved policies in two selected failures."""
from itertools import product
import json
import sys
from pathlib import Path

import torch

from recheck import BASE, EPISODES, V2, V3, load_actor
from src.eval.protocol import evaluate_policy

if __name__ == "__main__":
    torch.set_num_threads(1)
    task = sys.argv[1]
    wave, algo, seed = {"hopper_delayed50": (2, V2, 1), "walker2d_posonly": (3, V3, 0)}[task]
    paths = {tag: Path(f"results/clean_rl_wave{wave}/{algo}_ckpts/{task}_seed{seed}_{tag}.pt")
             for tag in ["best", "final"]}
    for a, e, r in product(paths, repeat=3):
        _, actor = load_actor(paths[a], paths[e], paths[r])
        metrics = evaluate_policy(task, actor, num_episodes=EPISODES, eval_seed_base=BASE)
        print(json.dumps(dict(task=task, algo=algo, seed=seed, actor=a, encoder=e, stats=r,
                              **metrics)), flush=True)
