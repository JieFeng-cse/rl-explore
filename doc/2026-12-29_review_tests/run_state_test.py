"""Test: does one-step value learning stop failing once the observation contains what the task hides?
Runs the project's own unmodified training code; only the environment constructor is replaced at run time.
  walker_full : Walker2d with velocities visible and no sensor noise (the project's task hides velocities).
  hopper_clock: Hopper with reward every 50 steps, plus two extra observation numbers:
                position inside the 50-step window, and reward accumulated so far in the window."""
import sys, json, argparse
from pathlib import Path
sys.path.insert(0, '/data/jiefeng/agent-exploration/rl')
import numpy as np, gymnasium as gym
from src.envs import suite
from src.eval import protocol
from src.paradigms import pmcc_clean

class DelayedRewardWithClock(suite.DelayedRewardWrapper):
    def __init__(self, env, delay_steps=50):
        super().__init__(env, delay_steps)
        d = int(env.observation_space.shape[0]) + 2
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(d,), dtype=np.float32)
    def _aug(self, obs):
        extra = np.array([(self._steps % self._delay_steps) / self._delay_steps, self._accum / 50.0], dtype=np.float32)
        return np.concatenate([np.asarray(obs, dtype=np.float32), extra])
    def reset(self, **kw):
        obs, info = super().reset(**kw); return self._aug(obs), info
    def step(self, a):
        obs, r, te, tr, info = super().step(a); return self._aug(obs), r, te, tr, info

ORIG_MAKE = suite.make_env
def make_env_patched(task_id, seed=0):
    if COND in ('walker_posonly', 'hopper_orig'):
        return ORIG_MAKE(task_id, seed=seed)
    if COND == 'walker_full':
        return suite.Float32CanonicalWrapper(gym.make('Walker2d-v5'))
    if COND == 'hopper_clock':
        return DelayedRewardWithClock(suite.Float32CanonicalWrapper(gym.make('Hopper-v5')), 50)
    raise ValueError(COND)

ap = argparse.ArgumentParser(); ap.add_argument('--cond'); ap.add_argument('--arm'); ap.add_argument('--seed', type=int)
a = ap.parse_args(); COND = a.cond
suite.make_env = make_env_patched; protocol.make_env = make_env_patched
task = {'walker_full': 'walker2d_posonly', 'walker_posonly': 'walker2d_posonly', 'hopper_clock': 'hopper_delayed50', 'hopper_orig': 'hopper_delayed50'}[COND]   # reuse the task's budget and schedule
cfg = pmcc_clean.PMCCCleanConfig(algo_name=f'{COND}__{a.arm}', arm=a.arm)
out = pmcc_clean.train_pmcc_clean(task, seed=a.seed, cfg=cfg, save_result=False, verbose=True)
res = {'cond': COND, 'arm': a.arm, 'seed': a.seed, 'checkpoints': out['checkpoints'], 'extra': out['extra_metrics']}
Path(f'/data/jiefeng/agent-exploration/rl/doc/2026-12-29_review_tests/results/{COND}__{a.arm}__seed{a.seed}.json').write_text(json.dumps(res))
print('DONE', COND, a.arm, a.seed, out['checkpoints'][-1]['iqm_return'])
