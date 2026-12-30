"""Check sensitivity of all Walker and Hopper finals to one saved component at a time."""
import json
import sys
from pathlib import Path

import torch

from recheck import BASE, EPISODES, V2, V3, load_actor
from src.eval.protocol import evaluate_policy

if __name__ == "__main__":
    torch.set_num_threads(1)
    task, wave = sys.argv[1:]
    algo = {"2": V2, "3": V3}[wave]
    for seed in range(3):
        paths = {tag: Path(f"results/clean_rl_wave{wave}/{algo}_ckpts/{task}_seed{seed}_{tag}.pt")
                 for tag in ["best", "final"]}
        earlier = torch.load(paths["best"], map_location="cpu", weights_only=False)["step"]
        if earlier == 300_000:
            continue
        for i, component in enumerate(("actor", "encoder", "stats")):
            params = [paths["final"]]*3
            params[i] = paths["best"]
            _, actor = load_actor(*params)
            metrics = evaluate_policy(task, actor, num_episodes=EPISODES, eval_seed_base=BASE)
            print(json.dumps(dict(task=task, algo=algo, seed=seed, earlier=earlier,
                                  restored=component, **metrics)), flush=True)
