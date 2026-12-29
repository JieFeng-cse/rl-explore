"""Test: on the sparse cart and pole task, does one-step value learning recover when it simply updates more often?
Unmodified project training code; only the number of learning updates per collected step changes."""
import sys, json, argparse
from pathlib import Path
sys.path.insert(0, '/data/jiefeng/agent-exploration/rl')
from src.paradigms import pmcc_clean
ap = argparse.ArgumentParser(); ap.add_argument('--iters', type=int); ap.add_argument('--arm'); ap.add_argument('--seed', type=int)
a = ap.parse_args()
cfg = pmcc_clean.PMCCCleanConfig(algo_name=f'cartpole__{a.arm}__iters{a.iters}', arm=a.arm, iters_per_update=a.iters)
out = pmcc_clean.train_pmcc_clean('dmc_cartpole_sparse', seed=a.seed, cfg=cfg, save_result=False, verbose=True)
res = {'cond': f'cartpole_iters{a.iters}', 'arm': a.arm, 'seed': a.seed, 'checkpoints': out['checkpoints'], 'extra': out['extra_metrics']}
Path(f'/data/jiefeng/agent-exploration/rl/doc/2026-12-29_review_tests/results/cartpole_iters{a.iters}__{a.arm}__seed{a.seed}.json').write_text(json.dumps(res))
print('DONE')
