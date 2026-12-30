"""Print the current full-budget CleanRL results, or redirect stdout to a new CSV."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

budgets = dict(walker2d_posonly=300000, hopper_delayed50=300000, dmc_cartpole_sparse=300000,
               halfcheetah_latentphys=300000, dmc_humanoid_walk=500000, humanoid=500000,
               mw_drawer_open=300000, mw_peg_insert=300000)
seen = set()
writer = None
for path in sorted(Path("results").glob("clean_rl_wave*/*/*_seed*.json")):
    data = path.read_bytes()
    run = json.loads(data)
    task, algo, seed = run["task_id"], run["algo"], run["seed"]
    budget = 2_000_000 if task.startswith(("ms3_", "adroit_")) else budgets[task]
    cp = run["checkpoints"]
    if cp[-1]["step"] != budget:
        continue
    assert (task, algo, seed) not in seen
    seen.add((task, algo, seed))
    cfg, metrics = run["config"], run["extra_metrics"]
    assert metrics["total_env_steps"] == budget and run["final_iqm_return"] == cp[-1]["iqm_return"]
    mult = cfg.get("critic_updates_per_actor", 1)
    row = dict(path=str(path), task=task, algo=algo, seed=seed, budget=budget,
               actor_updates=metrics["total_updates"], critic_updates=mult*metrics["total_updates"],
               final_iqm=cp[-1]["iqm_return"], success=cp[-1].get("success_rate", ""),
               late_iqm=mean(x["iqm_return"] for x in cp if x["step"] >= .75*budget),
               aulc_iqm=run["aulc_iqm_return"], peak_iqm=max(x["iqm_return"] for x in cp),
               final_h=cp[-1]["eff_horizon"], nan_count=metrics["nan_count"],
               wall_sec=run["wall_time_sec"], sha256=hashlib.sha256(data).hexdigest())
    if writer is None:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
    writer.writerow(row)
