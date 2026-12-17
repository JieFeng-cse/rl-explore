"""
Unified 8-Task Diagnostic Continuous Control Benchmark Suite (T1-T8).

All environments expose a clean Gymnasium API:
  - observation_space: Box(-inf, inf, shape=(d_o,), dtype=np.float32)
  - action_space:      Box(-1.0, 1.0, shape=(d_a,), dtype=np.float32)
  - reset(seed=...) -> (obs: np.float32, info: dict)
  - step(action)    -> (obs: np.float32, reward: float, terminated: bool, truncated: bool, info: dict)

IMPORTANT: Subagents MUST NOT modify this file. All baselines and new paradigms
are evaluated through identical raw observations, [-1, 1] action bounds, and step budgets.
"""
from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import numpy as np


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    regime: str
    description: str
    budget_steps: int
    eval_interval: int
    max_episode_steps: int


TASK_SPECS: Dict[str, TaskSpec] = {
    "humanoid": TaskSpec(
        task_id="humanoid",
        regime="R1_HighDoF_Locomotion",
        description="Gymnasium Humanoid-v5 (348D obs, 17D act): high-DoF 3D locomotion + bimodal fall cliff",
        budget_steps=500_000,
        eval_interval=25_000,
        max_episode_steps=1000,
    ),
    "dmc_humanoid_walk": TaskSpec(
        task_id="dmc_humanoid_walk",
        regime="R1_HighDoF_Locomotion",
        description="DMControl humanoid/walk (67D obs, 21D act): 21-DoF bounded-reward articulated gait",
        budget_steps=500_000,
        eval_interval=25_000,
        max_episode_steps=1000,
    ),
    "mw_drawer_open": TaskSpec(
        task_id="mw_drawer_open",
        regime="R2_Contact_Manipulation",
        description="Meta-World drawer-open-v3 across 50 randomized goal poses (39D obs, 4D act)",
        budget_steps=300_000,
        eval_interval=25_000,
        max_episode_steps=500,
    ),
    "mw_peg_insert": TaskSpec(
        task_id="mw_peg_insert",
        regime="R2_Contact_Manipulation",
        description="Meta-World peg-insert-side-v3 across 50 randomized goal poses (39D obs, 4D act)",
        budget_steps=300_000,
        eval_interval=25_000,
        max_episode_steps=500,
    ),
    "dmc_cartpole_sparse": TaskSpec(
        task_id="dmc_cartpole_sparse",
        regime="R3_LongHorizon_SparseDelayed",
        description="DMControl cartpole/swingup_sparse (5D obs, 1D act): sparse upright balance energy pumping",
        budget_steps=300_000,
        eval_interval=25_000,
        max_episode_steps=1000,
    ),
    "hopper_delayed50": TaskSpec(
        task_id="hopper_delayed50",
        regime="R3_LongHorizon_SparseDelayed",
        description="Hopper-v5 physics with rewards withheld & emitted only every 50 steps or termination",
        budget_steps=300_000,
        eval_interval=25_000,
        max_episode_steps=1000,
    ),
    "walker2d_posonly": TaskSpec(
        task_id="walker2d_posonly",
        regime="R4_NonMarkovian_Adaptive",
        description="Walker2d-v5 strictly non-Markovian: all velocities masked out (8D qpos only) + sensor noise",
        budget_steps=300_000,
        eval_interval=25_000,
        max_episode_steps=1000,
    ),
    "halfcheetah_latentphys": TaskSpec(
        task_id="halfcheetah_latentphys",
        regime="R4_NonMarkovian_Adaptive",
        description="HalfCheetah-v5 with hidden mass/friction/gain shifts (incl. mid-episode) + 2-step action delay",
        budget_steps=300_000,
        eval_interval=25_000,
        max_episode_steps=1000,
    ),
}

ALL_TASKS: List[str] = list(TASK_SPECS.keys())
CORE_TASKS: List[str] = [
    "humanoid",
    "mw_peg_insert",
    "hopper_delayed50",
    "walker2d_posonly",
]


class DMControlGymWrapper(gym.Env):
    """Wraps a dm_control.suite environment into standard float32 Gymnasium format."""

    metadata = {"render_modes": []}

    def __init__(self, domain: str, task: str, seed: int = 0):
        super().__init__()
        from dm_control import suite

        self._domain = domain
        self._task = task
        self._seed = int(seed)
        self._env = suite.load(domain, task, task_kwargs={"random": self._seed})
        obs_spec = self._env.observation_spec()
        self._obs_keys = list(obs_spec.keys())
        obs_dim = sum(int(np.prod(obs_spec[k].shape)) for k in self._obs_keys)
        act_spec = self._env.action_spec()
        self._act_low = act_spec.minimum.astype(np.float32)
        self._act_high = act_spec.maximum.astype(np.float32)
        act_dim = int(np.prod(act_spec.shape))

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float32
        )

    def _flatten_obs(self, obs_dict) -> np.ndarray:
        parts = [np.asarray(obs_dict[k], dtype=np.float32).ravel() for k in self._obs_keys]
        return np.concatenate(parts, axis=0).astype(np.float32, copy=False)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            from dm_control import suite

            self._seed = int(seed)
            self._env = suite.load(
                self._domain, self._task, task_kwargs={"random": self._seed}
            )
        ts = self._env.reset()
        return self._flatten_obs(ts.observation), {}

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        scaled = self._act_low + 0.5 * (a + 1.0) * (self._act_high - self._act_low)
        ts = self._env.step(scaled)
        obs = self._flatten_obs(ts.observation)
        reward = float(ts.reward or 0.0)
        # dm_control suite tasks have fixed 1000-step time limits (truncation, not physical failure)
        truncated = bool(ts.last())
        terminated = False
        return obs, reward, terminated, truncated, {}


class MetaWorldMT1Wrapper(gym.Env):
    """Wraps Meta-World MT1 single-task benchmark with 50 randomized goal configurations."""

    metadata = {"render_modes": []}

    def __init__(self, env_name: str, seed: int = 0):
        super().__init__()
        import metaworld

        self._env_name = env_name
        self._rng = np.random.default_rng(seed)
        self._mt1 = metaworld.MT1(env_name, seed=42)  # Fixed canonical 50 task configs
        self._env = self._mt1.train_classes[env_name]()
        self._tasks = list(self._mt1.train_tasks)
        self._env.set_task(self._tasks[0])

        obs_dim = int(self._env.observation_space.shape[0])
        act_dim = int(self._env.action_space.shape[0])
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float32
        )
        self._ep_success = False

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        task_idx = int(self._rng.integers(0, len(self._tasks)))
        self._env.set_task(self._tasks[task_idx])
        obs, info = self._env.reset()
        self._ep_success = False
        return np.asarray(obs, dtype=np.float32), dict(info)

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        obs, reward, terminated, truncated, info = self._env.step(a)
        succ = float(info.get("success", 0.0)) > 0.5
        if succ:
            self._ep_success = True
        out_info = {"is_success": float(self._ep_success), "step_success": float(succ)}
        return np.asarray(obs, dtype=np.float32), float(reward), bool(terminated), bool(truncated), out_info


class DelayedRewardWrapper(gym.Wrapper):
    """Withholds step rewards and emits accumulated sum every `delay_steps` or episode end."""

    def __init__(self, env: gym.Env, delay_steps: int = 50):
        super().__init__(env)
        self._delay_steps = int(delay_steps)
        self._accum = 0.0
        self._steps = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._accum = 0.0
        self._steps = 0
        return np.asarray(obs, dtype=np.float32), info

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)
        self._accum += float(r)
        self._steps += 1
        if terminated or truncated or (self._steps % self._delay_steps == 0):
            emitted = self._accum
            self._accum = 0.0
        else:
            emitted = 0.0
        return np.asarray(obs, dtype=np.float32), float(emitted), terminated, truncated, info


class PositionOnlyNonMarkovWrapper(gym.Wrapper):
    """Masks out joint/root velocities and adds sensor noise, strictly breaking Markovianity."""

    def __init__(self, env: gym.Env, pos_dim: int = 8, noise_std: float = 0.01, seed: int = 0):
        super().__init__(env)
        self._pos_dim = int(pos_dim)
        self._noise_std = float(noise_std)
        self._rng = np.random.default_rng(seed)
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self._pos_dim,), dtype=np.float32
        )

    def _filter(self, obs: np.ndarray) -> np.ndarray:
        pos = np.asarray(obs[: self._pos_dim], dtype=np.float32)
        if self._noise_std > 0:
            pos = pos + self._rng.normal(0.0, self._noise_std, size=pos.shape).astype(np.float32)
        return pos

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        obs, info = self.env.reset(seed=seed, options=options)
        return self._filter(obs), info

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)
        return self._filter(obs), float(r), terminated, truncated, info


class LatentPhysicsDelayWrapper(gym.Wrapper):
    """
    Perturbs unobserved MuJoCo body masses, geom friction, and per-joint actuator gain
    at episode start AND mid-episode (step 500), plus enforces a 2-step FIFO action delay.
    """

    def __init__(self, env: gym.Env, action_delay: int = 2, shift_step: int = 500, seed: int = 0):
        super().__init__(env)
        self._delay = int(action_delay)
        self._shift_step = int(shift_step)
        self._rng = np.random.default_rng(seed)
        model = self.unwrapped.model
        self._base_mass = model.body_mass.copy()
        self._base_friction = model.geom_friction.copy()
        self._act_dim = int(self.action_space.shape[0])
        self._gain = np.ones(self._act_dim, dtype=np.float32)
        self._queue: deque = deque(maxlen=self._delay + 1)
        self._step_idx = 0

    def _sample_physics(self):
        import mujoco

        mass_scale = float(self._rng.uniform(0.65, 1.45))
        fric_scale = float(self._rng.uniform(0.50, 1.60))
        self._gain = self._rng.uniform(0.65, 1.35, size=(self._act_dim,)).astype(np.float32)
        model = self.unwrapped.model
        model.body_mass[:] = self._base_mass * mass_scale
        model.geom_friction[:, 0] = self._base_friction[:, 0] * fric_scale
        mujoco.mj_setConst(model, self.unwrapped.data)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        obs, info = self.env.reset(seed=seed, options=options)
        self._sample_physics()
        self._queue.clear()
        zero_act = np.zeros(self._act_dim, dtype=np.float32)
        for _ in range(self._delay):
            self._queue.append(zero_act.copy())
        self._step_idx = 0
        return np.asarray(obs, dtype=np.float32), info

    def step(self, action):
        self._step_idx += 1
        if self._step_idx == self._shift_step:
            self._sample_physics()
        a_in = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self._queue.append(a_in)
        delayed_a = self._queue.popleft()
        effective_a = np.clip(delayed_a * self._gain, -1.0, 1.0)
        obs, r, terminated, truncated, info = self.env.step(effective_a)
        return np.asarray(obs, dtype=np.float32), float(r), terminated, truncated, info


class Float32CanonicalWrapper(gym.Wrapper):
    """Ensures float32 observations and canonical [-1.0, 1.0] float32 action space."""

    def __init__(self, env: gym.Env):
        if not (
            np.allclose(env.action_space.low, -1.0)
            and np.allclose(env.action_space.high, 1.0)
        ):
            env = gym.wrappers.RescaleAction(env, -1.0, 1.0)
        super().__init__(env)
        obs_dim = int(env.observation_space.shape[0])
        act_dim = int(env.action_space.shape[0])
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float32
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return np.asarray(obs, dtype=np.float32), info

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        obs, r, term, trunc, info = self.env.step(a)
        return np.asarray(obs, dtype=np.float32), float(r), bool(term), bool(trunc), info


def make_env(task_id: str, seed: int = 0) -> gym.Env:
    """Instantiate a single standardized environment from T1-T8."""
    if task_id not in TASK_SPECS:
        raise ValueError(f"Unknown task_id '{task_id}'. Valid tasks: {ALL_TASKS}")

    if task_id == "humanoid":
        env = gym.make("Humanoid-v5")
        env = Float32CanonicalWrapper(env)
    elif task_id == "dmc_humanoid_walk":
        env = DMControlGymWrapper("humanoid", "walk", seed=seed)
    elif task_id == "mw_drawer_open":
        env = MetaWorldMT1Wrapper("drawer-open-v3", seed=seed)
    elif task_id == "mw_peg_insert":
        env = MetaWorldMT1Wrapper("peg-insert-side-v3", seed=seed)
    elif task_id == "dmc_cartpole_sparse":
        env = DMControlGymWrapper("cartpole", "swingup_sparse", seed=seed)
    elif task_id == "hopper_delayed50":
        base = Float32CanonicalWrapper(gym.make("Hopper-v5"))
        env = DelayedRewardWrapper(base, delay_steps=50)
    elif task_id == "walker2d_posonly":
        base = Float32CanonicalWrapper(gym.make("Walker2d-v5"))
        env = PositionOnlyNonMarkovWrapper(base, pos_dim=8, noise_std=0.01, seed=seed)
    elif task_id == "halfcheetah_latentphys":
        base = Float32CanonicalWrapper(gym.make("HalfCheetah-v5"))
        env = LatentPhysicsDelayWrapper(base, action_delay=2, shift_step=500, seed=seed)
    else:
        raise AssertionError(task_id)

    return env


def make_vec_env(
    task_id: str,
    num_envs: int,
    base_seed: int = 0,
    async_envs: bool = False,
) -> gym.vector.VectorEnv:
    """Create a vectorized environment (Sync by default for low IPC overhead on lightweight MuJoCo)."""
    fns: List[Callable[[], gym.Env]] = [
        (lambda rank=i: make_env(task_id, seed=base_seed + rank * 997))
        for i in range(num_envs)
    ]
    if async_envs and num_envs > 1:
        return gym.vector.AsyncVectorEnv(fns)
    return gym.vector.SyncVectorEnv(fns)
