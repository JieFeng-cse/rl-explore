"""
Zero-Tuning Out-of-Distribution Generalization Benchmark on External Modern Robotics Suites
(`src/eval/external_robotics_generalization.py`).

Tests whether `PMCC-Unified` (`pmcc_u` — ZERO hyperparameter edits, exact fixed `PMCCUnifiedConfig`, `UTD = 0.125`)
generalizes out-of-the-box compared to `SimBaV2-SAC` (ICML 2025, `UTD = 1.0`) and `PPO+GAE` across 4 unseen
modern robotics tasks outside our 8-task development suite:
  1. `ms3_pick_cube`:       ManiSkill3 `PickCube-v1` (SAPIEN 3 / NVIDIA PhysX 5, Franka Panda 42D obs / 7D SE(3)+Gripper)
  2. `ms3_stack_cube`:      ManiSkill3 `StackCube-v1` (NVIDIA PhysX 5 multi-stage pick + align + stack + release, 48D / 7D)
  3. `ms3_peg_insert_side`: ManiSkill3 `PegInsertionSide-v1` (NVIDIA PhysX 5 +-3mm 6-DoF rigid-mesh side-hole insertion, 43D / 7D)
  4. `adroit_hand_door`:    Gymnasium-Robotics `AdroitHandDoor-v1` (28-DoF Shadow Dexterous Hand latch + door pull, 39D / 28D)

Leaves `src/envs/suite.py` and `src/eval/protocol.py` 100% untouched on disk, saving all results to
`results/external_robotics/` and summary to `results/external_robotics_generalization_summary.json`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import queue
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import numpy as np

from src.envs import suite
from src.envs.suite import TaskSpec
from src.eval import protocol

ROOT = Path("/data/jiefeng/agent-exploration/rl")
EXT_RESULTS_ROOT = protocol.RESULTS_ROOT / "external_robotics"

EXTERNAL_4_TASKS = (
    "ms3_pick_cube",
    "ms3_stack_cube",
    "ms3_peg_insert_side",
    "adroit_hand_door",
)

HELDOUT_2026_HARD_TASKS = (
    "ms3_unitree_g1_place_apple",
    "ms3_unitree_g1_transport_box",
    "ms3_push_t",
    "ms3_pull_cube_tool",
    "adroit_hand_pen",
    "dmc_dog_run",
    "dmc_humanoid_run",
)

HBENCH_HARD_6_TASKS = (
    "hb_h1hand_walk",
    "hb_h1hand_run",
    "hb_h1hand_stair",
    "hb_h1hand_sit_hard",
    "hb_h1hand_balance_hard",
    "hb_h1hand_door",
)

DMC_HARD_DOG_EXTRA_TASKS = (
    "dmc_dog_stand",
    "dmc_dog_walk",
    "dmc_dog_trot",
)

PAPER_SETA_19_TASKS = (
    "humanoid",
    "dmc_humanoid_walk",
    "dmc_humanoid_run",
    "dmc_dog_run",
    "walker2d_posonly",
    "halfcheetah_latentphys",
    "hopper_delayed50",
    "dmc_cartpole_sparse",
    "mw_drawer_open",
    "mw_peg_insert",
    "ms3_pick_cube",
    "ms3_stack_cube",
    "ms3_peg_insert_side",
    "ms3_push_t",
    "ms3_pull_cube_tool",
    "ms3_unitree_g1_place_apple",
    "ms3_unitree_g1_transport_box",
    "adroit_hand_door",
    "adroit_hand_pen",
)

PAPER_SETB_16_HELDOUT_TASKS = (
    "hb_h1hand_walk",
    "hb_h1hand_stair",
    "hb_h1hand_balance_hard",
    "hb_h1hand_door",
    "ms3_lift_peg_upright",
    "ms3_poke_cube",
    "ms3_rotate_valve",
    "ms3_allegro_rotate_cube",
    "adroit_hand_hammer",
    "adroit_hand_relocate",
    "dmc_dog_trot",
    "dmc_acrobot_swingup",
    "dmc_finger_turn_hard",
    "mw_assembly",
    "mw_pick_place",
    "ant_posonly_delayed20",
)

PAPER_4M_SCALING_6_TASKS = (
    "ms3_unitree_g1_transport_box",
    "ms3_peg_insert_side",
    "ms3_push_t",
    "hb_h1hand_door",
    "adroit_hand_relocate",
    "ms3_allegro_rotate_cube",
)

PAPER_SETC_5_UNSEEN_TASKS = (
    "dmc_quadruped_escape",
    "mw_bin_picking",
    "ms3_place_sphere",
    "gym_humanoid_standup",
    "hb_h1hand_package",
)

EXTERNAL_SPECS: Dict[str, TaskSpec] = {
    "ms3_pick_cube": TaskSpec(
        task_id="ms3_pick_cube",
        regime="Ext1_ManiSkill3_PhysX5_Grasp",
        description="ManiSkill3 PickCube-v1 (NVIDIA PhysX 5, Franka 42D obs / 7D SE(3)+Gripper, 50 steps/ep)",
        budget_steps=150_000,
        eval_interval=30_000,
        max_episode_steps=50,
    ),
    "ms3_stack_cube": TaskSpec(
        task_id="ms3_stack_cube",
        regime="Ext2_ManiSkill3_PhysX5_MultiStage",
        description="ManiSkill3 StackCube-v1 (NVIDIA PhysX 5 multi-stage stack+release, 48D obs / 7D act, 50 steps/ep)",
        budget_steps=150_000,
        eval_interval=30_000,
        max_episode_steps=50,
    ),
    "ms3_peg_insert_side": TaskSpec(
        task_id="ms3_peg_insert_side",
        regime="Ext3_ManiSkill3_PhysX5_6DoFMeshContact",
        description="ManiSkill3 PegInsertionSide-v1 (NVIDIA PhysX 5 +-3mm 6-DoF rigid-mesh insertion, 43D / 7D, 100 steps/ep)",
        budget_steps=150_000,
        eval_interval=30_000,
        max_episode_steps=100,
    ),
    "adroit_hand_door": TaskSpec(
        task_id="adroit_hand_door",
        regime="Ext4_Dexterous_28DoF_Hand",
        description="Gymnasium-Robotics AdroitHandDoor-v1 (28-DoF 5-Finger Shadow Hand latch+door, 39D / 28D, 200 steps/ep)",
        budget_steps=150_000,
        eval_interval=30_000,
        max_episode_steps=200,
    ),
    "ms3_unitree_g1_place_apple": TaskSpec(
        task_id="ms3_unitree_g1_place_apple",
        regime="HeldOut2026_UnitreeG1_WholeBodyManip",
        description="ManiSkill3 UnitreeG1PlaceAppleInBowl-v1 (25-DoF Unitree G1 humanoid + dexterous hand apple-in-bowl, 74D / 25D, 100 steps/ep)",
        budget_steps=2_000_000,
        eval_interval=250_000,
        max_episode_steps=100,
    ),
    "ms3_unitree_g1_transport_box": TaskSpec(
        task_id="ms3_unitree_g1_transport_box",
        regime="HeldOut2026_UnitreeG1_BimanualBox",
        description="ManiSkill3 UnitreeG1TransportBox-v1 (25-DoF Unitree G1 whole-body bimanual box transport, 77D / 25D, 100 steps/ep)",
        budget_steps=2_000_000,
        eval_interval=250_000,
        max_episode_steps=100,
    ),
    "ms3_push_t": TaskSpec(
        task_id="ms3_push_t",
        regime="HeldOut2026_NonPrehensile_PushT",
        description="ManiSkill3 PushT-v1 (NVIDIA PhysX 5 non-prehensile planar T-block pose alignment, 31D / 6D, 100 steps/ep)",
        budget_steps=2_000_000,
        eval_interval=250_000,
        max_episode_steps=100,
    ),
    "ms3_pull_cube_tool": TaskSpec(
        task_id="ms3_pull_cube_tool",
        regime="HeldOut2026_MultiStage_ToolUse",
        description="ManiSkill3 PullCubeTool-v1 (NVIDIA PhysX 5 multi-stage L-hook tool pickup + out-of-reach object pull, 39D / 7D, 100 steps/ep)",
        budget_steps=2_000_000,
        eval_interval=250_000,
        max_episode_steps=100,
    ),
    "adroit_hand_pen": TaskSpec(
        task_id="adroit_hand_pen",
        regime="HeldOut2026_Dexterous_24DoF_InHandPen",
        description="Gymnasium-Robotics AdroitHandPen-v1 (24-DoF 5-Finger Shadow Hand in-hand 3D pen orientation, 45D / 24D, 200 steps/ep)",
        budget_steps=2_000_000,
        eval_interval=250_000,
        max_episode_steps=200,
    ),
    "dmc_dog_run": TaskSpec(
        task_id="dmc_dog_run",
        regime="HeldOut2026_DMCHard_38DoF_DogRun",
        description="DMControl dog/run (38-DoF Pharaoh Hound 223D obs / 38D act high-speed bounding gait, 1000 steps/ep)",
        budget_steps=1_000_000,
        eval_interval=100_000,
        max_episode_steps=1000,
    ),
    "dmc_humanoid_run": TaskSpec(
        task_id="dmc_humanoid_run",
        regime="HeldOut2026_DMCHard_21DoF_HumanoidRun",
        description="DMControl humanoid/run (21-DoF Humanoid 67D obs / 21D act flight-phase sprinting gait, 1000 steps/ep)",
        budget_steps=1_000_000,
        eval_interval=100_000,
        max_episode_steps=1000,
    ),
    "dmc_dog_stand": TaskSpec(
        task_id="dmc_dog_stand",
        regime="Flagship_DMCHard_38DoF_DogStand",
        description="DMControl dog/stand (38-DoF Pharaoh Hound 223D obs / 38D act upright posture stabilization, 1000 steps/ep)",
        budget_steps=1_000_000,
        eval_interval=100_000,
        max_episode_steps=1000,
    ),
    "dmc_dog_walk": TaskSpec(
        task_id="dmc_dog_walk",
        regime="Flagship_DMCHard_38DoF_DogWalk",
        description="DMControl dog/walk (38-DoF Pharaoh Hound 223D obs / 38D act walking gait, 1000 steps/ep)",
        budget_steps=1_000_000,
        eval_interval=100_000,
        max_episode_steps=1000,
    ),
    "dmc_dog_trot": TaskSpec(
        task_id="dmc_dog_trot",
        regime="Flagship_DMCHard_38DoF_DogTrot",
        description="DMControl dog/trot (38-DoF Pharaoh Hound 223D obs / 38D act trotting gait, 1000 steps/ep)",
        budget_steps=1_000_000,
        eval_interval=100_000,
        max_episode_steps=1000,
    ),
    "hb_h1hand_walk": TaskSpec(
        task_id="hb_h1hand_walk",
        regime="Flagship_HumanoidBench_61DoF_H1Hand",
        description="HumanoidBench h1hand-walk-v0 (61-DoF Unitree H1 + Twin 20-DoF Shadow Hands walking, 151D / 61D, 1000 steps/ep)",
        budget_steps=1_000_000,
        eval_interval=100_000,
        max_episode_steps=1000,
    ),
    "hb_h1hand_run": TaskSpec(
        task_id="hb_h1hand_run",
        regime="Flagship_HumanoidBench_61DoF_H1Hand",
        description="HumanoidBench h1hand-run-v0 (61-DoF Unitree H1 + Twin 20-DoF Shadow Hands sprinting, 151D / 61D, 1000 steps/ep)",
        budget_steps=1_000_000,
        eval_interval=100_000,
        max_episode_steps=1000,
    ),
    "hb_h1hand_stair": TaskSpec(
        task_id="hb_h1hand_stair",
        regime="Flagship_HumanoidBench_61DoF_H1Hand",
        description="HumanoidBench h1hand-stair-v0 (61-DoF Unitree H1 + Twin 20-DoF Shadow Hands stair climbing, 151D / 61D, 1000 steps/ep)",
        budget_steps=1_000_000,
        eval_interval=100_000,
        max_episode_steps=1000,
    ),
    "hb_h1hand_sit_hard": TaskSpec(
        task_id="hb_h1hand_sit_hard",
        regime="Flagship_HumanoidBench_61DoF_H1Hand",
        description="HumanoidBench h1hand-sit_hard-v0 (61-DoF Unitree H1 + Twin 20-DoF Shadow Hands precision chair sitting, 164D / 61D, 1000 steps/ep)",
        budget_steps=1_000_000,
        eval_interval=100_000,
        max_episode_steps=1000,
    ),
    "hb_h1hand_balance_hard": TaskSpec(
        task_id="hb_h1hand_balance_hard",
        regime="Flagship_HumanoidBench_61DoF_H1Hand",
        description="HumanoidBench h1hand-balance_hard-v0 (61-DoF Unitree H1 + Twin 20-DoF Shadow Hands unstable board balance, 177D / 61D, 1000 steps/ep)",
        budget_steps=1_000_000,
        eval_interval=100_000,
        max_episode_steps=1000,
    ),
    "hb_h1hand_door": TaskSpec(
        task_id="hb_h1hand_door",
        regime="Flagship_HumanoidBench_61DoF_H1Hand_Manip",
        description="HumanoidBench h1hand-door-v0 (61-DoF Unitree H1 + Twin 20-DoF Shadow Hands whole-body latch+door opening, 155D / 61D, 1000 steps/ep)",
        budget_steps=1_000_000,
        eval_interval=100_000,
        max_episode_steps=1000,
    ),
    "ms3_lift_peg_upright": TaskSpec(
        task_id="ms3_lift_peg_upright",
        regime="SetB_ManiSkill3_PhysX5_LiftPegUpright",
        description="ManiSkill3 LiftPegUpright-v1 (NVIDIA PhysX 5 grasp + 90deg upright reorient + vertical balance, 32D / 7D, 50 steps/ep)",
        budget_steps=2_000_000,
        eval_interval=250_000,
        max_episode_steps=50,
    ),
    "ms3_poke_cube": TaskSpec(
        task_id="ms3_poke_cube",
        regime="SetB_ManiSkill3_PhysX5_PokeCube",
        description="ManiSkill3 PokeCube-v1 (NVIDIA PhysX 5 multi-stage peg-tool pickup + non-prehensile target poke, 54D / 7D, 50 steps/ep)",
        budget_steps=2_000_000,
        eval_interval=250_000,
        max_episode_steps=50,
    ),
    "ms3_rotate_valve": TaskSpec(
        task_id="ms3_rotate_valve",
        regime="SetB_ManiSkill3_PhysX5_DClawValve",
        description="ManiSkill3 RotateValveLevel2-v1 (9-DoF ROBEL D'Claw randomized 3-5 spoke rotary valve, 51D / 9D, 150 steps/ep)",
        budget_steps=2_000_000,
        eval_interval=250_000,
        max_episode_steps=150,
    ),
    "ms3_allegro_rotate_cube": TaskSpec(
        task_id="ms3_allegro_rotate_cube",
        regime="SetB_ManiSkill3_PhysX5_AllegroTactile",
        description="ManiSkill3 RotateSingleObjectInHandLevel1-v1 (16-DoF tactile Allegro Hand continuous in-hand 3D cube rotation, 105D / 16D, 300 steps/ep)",
        budget_steps=2_000_000,
        eval_interval=250_000,
        max_episode_steps=300,
    ),
    "adroit_hand_hammer": TaskSpec(
        task_id="adroit_hand_hammer",
        regime="SetB_Dexterous_26DoF_Hammer",
        description="Gymnasium-Robotics AdroitHandHammer-v1 (26-DoF Shadow Hand hammer grasp + nail drive, PR#220 sign fix, 46D / 26D, 200 steps/ep)",
        budget_steps=2_000_000,
        eval_interval=250_000,
        max_episode_steps=200,
    ),
    "adroit_hand_relocate": TaskSpec(
        task_id="adroit_hand_relocate",
        regime="SetB_Dexterous_30DoF_Relocate",
        description="Gymnasium-Robotics AdroitHandRelocate-v1 (30-DoF free-wrist Shadow Hand 3D ball relocate, PR#220 sign fix, 39D / 30D, 200 steps/ep)",
        budget_steps=2_000_000,
        eval_interval=250_000,
        max_episode_steps=200,
    ),
    "dmc_acrobot_swingup": TaskSpec(
        task_id="dmc_acrobot_swingup",
        regime="SetB_DMCHard_Underactuated_Acrobot",
        description="DMControl acrobot/swingup (1-actuator underactuated double-pendulum energy pumping, 6D / 1D, 1000 steps/ep)",
        budget_steps=500_000,
        eval_interval=25_000,
        max_episode_steps=1000,
    ),
    "dmc_finger_turn_hard": TaskSpec(
        task_id="dmc_finger_turn_hard",
        regime="SetB_DMC_Contact_FingerTurnHard",
        description="DMControl finger/turn_hard (non-prehensile spinner contact manipulation, 12D / 2D, 1000 steps/ep)",
        budget_steps=500_000,
        eval_interval=25_000,
        max_episode_steps=1000,
    ),
    "mw_assembly": TaskSpec(
        task_id="mw_assembly",
        regime="SetB_MetaWorld_50Goal_Assembly",
        description="Meta-World assembly-v3 across 50 randomized goal poses (multi-stage wrench grasp + precision peg lowering, 39D / 4D, 500 steps/ep)",
        budget_steps=500_000,
        eval_interval=25_000,
        max_episode_steps=500,
    ),
    "mw_pick_place": TaskSpec(
        task_id="mw_pick_place",
        regime="SetB_MetaWorld_50Goal_PickPlace",
        description="Meta-World pick-place-v3 across 50 randomized goal poses (3D grasp, lift & airborne target placement, 39D / 4D, 500 steps/ep)",
        budget_steps=500_000,
        eval_interval=25_000,
        max_episode_steps=500,
    ),
    "ant_posonly_delayed20": TaskSpec(
        task_id="ant_posonly_delayed20",
        regime="SetB_Compound_POMDP_Delayed20_Ant",
        description="Ant-v5 velocity-masked qpos[:15] ONLY (+noise) + 20-step bundled delayed reward (15D / 8D, 1000 steps/ep)",
        budget_steps=500_000,
        eval_interval=25_000,
        max_episode_steps=1000,
    ),
    # Strictly Unseen Set-C Generalization Tasks (0 prior runs across v1..v11):
    "dmc_quadruped_escape": TaskSpec(
        task_id="dmc_quadruped_escape",
        regime="SetC_DMCHard_12DoF_QuadrupedEscape",
        description="DMControl quadruped/escape (12-DoF quadruped escaping bumpy heightfield terrain, 101D / 12D, 1000 steps/ep)",
        budget_steps=500_000,
        eval_interval=25_000,
        max_episode_steps=1000,
    ),
    "mw_bin_picking": TaskSpec(
        task_id="mw_bin_picking",
        regime="SetC_MetaWorld_50Goal_BinPicking",
        description="Meta-World bin-picking-v3 across 50 randomized goal poses (grasp, clear bin wall & place, 39D / 4D, 500 steps/ep)",
        budget_steps=500_000,
        eval_interval=25_000,
        max_episode_steps=500,
    ),
    "ms3_place_sphere": TaskSpec(
        task_id="ms3_place_sphere",
        regime="SetC_ManiSkill3_PhysX5_PlaceSphere",
        description="ManiSkill3 PlaceSphere-v1 (NVIDIA PhysX 5 +-5mm shallow-bin sphere placement + ungrasp stabilization, 39D / 7D, 50 steps/ep)",
        budget_steps=2_000_000,
        eval_interval=250_000,
        max_episode_steps=50,
    ),
    "ms3_roll_ball": TaskSpec(
        task_id="ms3_roll_ball",
        regime="SetC_ManiSkill3_PhysX5_RollBall",
        description="ManiSkill3 RollBall-v1 (NVIDIA PhysX 5 non-prehensile ball rolling to distant target, 44D / 7D, 80 steps/ep)",
        budget_steps=2_000_000,
        eval_interval=250_000,
        max_episode_steps=80,
    ),
    "gym_humanoid_standup": TaskSpec(
        task_id="gym_humanoid_standup",
        regime="SetC_GymMuJoCo_17DoF_HumanoidStandup",
        description="Gymnasium HumanoidStandup-v5 (17-DoF supine-to-upright standup with high-scale ~33-95/step rewards, 348D / 17D, 1000 steps/ep)",
        budget_steps=500_000,
        eval_interval=25_000,
        max_episode_steps=1000,
    ),
    "hb_h1hand_package": TaskSpec(
        task_id="hb_h1hand_package",
        regime="SetC_HumanoidBench_61DoF_H1Hand_Package",
        description="HumanoidBench h1hand-package-v0 (61-DoF Unitree H1 + Twin Shadow Hands whole-body package transport, 173D / 61D, 1000 steps/ep)",
        budget_steps=1_000_000,
        eval_interval=100_000,
        max_episode_steps=1000,
    ),
}


class CanonicalExternalRoboticsWrapper(gym.Env):
    """Normalizes external ManiSkill3 (PhysX 5) & Gymnasium-Robotics tasks to exact float32 [-1, 1] + `is_success` API."""

    metadata = {"render_modes": []}

    def __init__(self, base_env: gym.Env, seed: int = 0):
        super().__init__()
        self._env = base_env
        obs_dim = int(np.prod(self._env.observation_space.shape))
        act_dim = int(np.prod(self._env.action_space.shape))
        self._act_low = np.asarray(self._env.action_space.low, dtype=np.float32)
        self._act_high = np.asarray(self._env.action_space.high, dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float32)
        self._ep_succ = False
        self._seed = int(seed)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        eff_seed = self._seed if seed is None else int(seed)
        self._seed += 1
        obs, info = self._env.reset(seed=eff_seed, options=options)
        self._ep_succ = False
        return np.asarray(obs, dtype=np.float32).ravel(), dict(info)

    def step(self, action: np.ndarray):
        a = np.clip(
            np.nan_to_num(np.asarray(action, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0),
            -1.0,
            1.0,
        )
        scaled = self._act_low + 0.5 * (a + 1.0) * (self._act_high - self._act_low)
        obs, r, terminated, truncated, info = self._env.step(scaled)
        obs_f = np.asarray(obs, dtype=np.float32).ravel()
        if not np.all(np.isfinite(obs_f)):
            obs_f = np.nan_to_num(obs_f, nan=0.0, posinf=0.0, neginf=0.0)
        r_f = float(np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0))
        has_succ_key = isinstance(info, dict) and (("success" in info) or ("is_success" in info))
        if has_succ_key:
            raw_succ = info.get("success", info.get("is_success", False))
            step_succ = bool(np.asarray(raw_succ).item() > 0.5) if raw_succ is not None else False
            if step_succ:
                self._ep_succ = True
            out_info: Dict[str, Any] = {"is_success": float(self._ep_succ), "step_success": float(step_succ)}
        else:
            out_info = {}
        return obs_f, r_f, bool(terminated), bool(truncated), out_info

    def close(self):
        self._env.close()


def patch_ms3_rotate_in_hand_nan_guard(raw_env: Any) -> None:
    """
    Guard ManiSkill3 `RotateSingleObjectInHand.evaluate()` against upstream `0.0 / 0.0 = NaN` gimbal-lock
    singularity when a fallen cube rests on its `+-X` face (`quaternion_apply(q, [1, 0, 0]) || rot_dir = [0, 0, 1]`).
    Bit-identical to upstream whenever `||new_unit_vector|| > 1e-6`.
    """
    uw = raw_env.unwrapped
    if not uw.__class__.__name__.startswith("RotateSingleObjectInHand"):
        return
    if getattr(uw, "_nan_eval_patched", False):
        return
    import torch
    from mani_skill.utils.geometry.rotation_conversions import quaternion_apply
    from mani_skill.utils.structs.pose import vectorize_pose

    def _safe_evaluate(**kwargs: Any) -> dict:
        with torch.device(uw.device):
            obj_pose = uw.obj.pose
            new_unit_vector = quaternion_apply(obj_pose.q, uw.unit_vector)
            new_unit_vector = new_unit_vector - (
                torch.sum(new_unit_vector * uw.rot_dir, dim=-1, keepdim=True) * uw.rot_dir
            )
            uv_norm = torch.linalg.norm(new_unit_vector, dim=-1, keepdim=True)
            new_unit_vector = torch.where(
                uv_norm > 1e-6,
                new_unit_vector / torch.clamp(uv_norm, min=1e-6),
                uw.prev_unit_vector,
            )
            dot = torch.clip(torch.sum(new_unit_vector * uw.prev_unit_vector, dim=-1), 0.0, 1.0)
            angle = torch.clip(torch.acos(dot), -torch.pi / 20, torch.pi / 20)
            uw.prev_unit_vector = new_unit_vector

            obj_vel = torch.linalg.norm(uw.obj.get_linear_velocity(), dim=-1)
            obj_fall = (obj_pose.p[:, 2] < uw.hand_init_height - 0.05).to(torch.bool)
            tip_poses = torch.stack([vectorize_pose(link.pose) for link in uw.agent.tip_links], dim=1)
            obj_tip_vec = tip_poses[..., :3] - obj_pose.p[:, None, :]
            obj_tip_dist = torch.linalg.norm(obj_tip_vec, dim=-1)

            uw.cum_rotation_angle += angle
            success = uw.cum_rotation_angle > uw.success_threshold

            qpos_target = uw.agent.controller._target_qpos
            qpos_error = qpos_target - uw.agent.robot.qpos
            qvel = uw.agent.robot.qvel
            qf = qpos_error * uw.controller_param[0] - qvel * uw.controller_param[1]
            qf = torch.clip(qf, -uw.controller_param[2], uw.controller_param[2])
            power = torch.sum(qf * qvel, dim=-1)
        return dict(
            rotation_angle=angle,
            obj_vel=obj_vel,
            obj_fall=obj_fall,
            obj_tip_vec=obj_tip_vec,
            obj_tip_dist=obj_tip_dist,
            success=success,
            qf=qf,
            power=power,
            fail=obj_fall,
        )

    uw.evaluate = _safe_evaluate
    uw._nan_eval_patched = True


def patch_ms3_push_t_headless_guard() -> None:
    """
    Guard ManiSkill3 `WhiteTableSceneBuilder.build` when `render_backend="none"` (pure state-based RL):
    upstream `push_t.py:53` dereferences `.find_component_by_type(RenderBodyComponent).render_shapes[0]`
    to whiten the visual table mesh, which is `None` under headless state simulation.
    Changes ZERO physics, collision shapes, observations, or rewards.
    """
    from mani_skill.envs.tasks.tabletop import push_t as _ms3_push_t

    cls = _ms3_push_t.WhiteTableSceneBuilder
    if getattr(cls, "_headless_patched", False):
        return
    _orig_super_build = _ms3_push_t.TableSceneBuilder.build

    def _safe_build(self: Any) -> None:
        _orig_super_build(self)
        for part in self.table._objs:
            rb = part.find_component_by_type(_ms3_push_t.sapien.render.RenderBodyComponent)
            if rb is None or not getattr(rb, "render_shapes", None):
                continue
            for triangle in rb.render_shapes[0].parts:
                triangle.material.set_base_color(np.array([255, 255, 255, 255]) / 255)
                triangle.material.set_base_color_texture(None)
                triangle.material.set_normal_texture(None)
                triangle.material.set_emission_texture(None)
                triangle.material.set_transmission_texture(None)
                triangle.material.set_metallic_texture(None)
                triangle.material.set_roughness_texture(None)

    cls.build = _safe_build
    cls._headless_patched = True


_ORIG_MAKE_ENV = suite.make_env


def make_external_or_suite_env(task_id: str, seed: int = 0) -> gym.Env:
    if task_id not in EXTERNAL_SPECS:
        return _ORIG_MAKE_ENV(task_id, seed=seed)

    if task_id.startswith("ms3_"):
        import mani_skill.envs  # noqa: F401
        from mani_skill.utils.wrappers.gymnasium import CPUGymWrapper

        ms_map = {
            "ms3_pick_cube": ("PickCube-v1", "pd_ee_delta_pose"),
            "ms3_stack_cube": ("StackCube-v1", "pd_ee_delta_pose"),
            "ms3_peg_insert_side": ("PegInsertionSide-v1", "pd_ee_delta_pose"),
            "ms3_unitree_g1_place_apple": ("UnitreeG1PlaceAppleInBowl-v1", None),
            "ms3_unitree_g1_transport_box": ("UnitreeG1TransportBox-v1", None),
            "ms3_push_t": ("PushT-v1", "pd_ee_delta_pose"),
            "ms3_pull_cube_tool": ("PullCubeTool-v1", "pd_ee_delta_pose"),
            "ms3_lift_peg_upright": ("LiftPegUpright-v1", "pd_ee_delta_pose"),
            "ms3_poke_cube": ("PokeCube-v1", "pd_ee_delta_pose"),
            "ms3_rotate_valve": ("RotateValveLevel2-v1", None),
            "ms3_allegro_rotate_cube": ("RotateSingleObjectInHandLevel1-v1", None),
            "ms3_place_sphere": ("PlaceSphere-v1", "pd_ee_delta_pose"),
            "ms3_roll_ball": ("RollBall-v1", "pd_ee_delta_pose"),
        }
        eid, cm = ms_map[task_id]
        kw: Dict[str, Any] = {
            "obs_mode": "state",
            "sim_backend": "physx_cpu",
            "render_backend": "none",
        }
        if cm is not None:
            kw["control_mode"] = cm
        if task_id == "ms3_push_t":
            patch_ms3_push_t_headless_guard()
        raw = gym.make(eid, **kw)
        patch_ms3_rotate_in_hand_nan_guard(raw)
        # Official ManiSkill3 continuous-RL wrapper: ignore early termination so fast goal hold accumulates full reward
        cpu_env = CPUGymWrapper(raw, ignore_terminations=True, record_metrics=False)
        return CanonicalExternalRoboticsWrapper(cpu_env, seed=seed)

    if task_id == "adroit_hand_pen":
        import gymnasium_robotics

        gym.register_envs(gymnasium_robotics)
        raw = gym.make("AdroitHandPen-v1")
        return CanonicalExternalRoboticsWrapper(raw, seed=seed)

    if task_id == "dmc_dog_run":
        return suite.DMControlGymWrapper("dog", "run", seed=seed)

    if task_id == "dmc_dog_stand":
        return suite.DMControlGymWrapper("dog", "stand", seed=seed)

    if task_id == "dmc_dog_walk":
        return suite.DMControlGymWrapper("dog", "walk", seed=seed)

    if task_id == "dmc_dog_trot":
        return suite.DMControlGymWrapper("dog", "trot", seed=seed)

    if task_id == "dmc_humanoid_run":
        return suite.DMControlGymWrapper("humanoid", "run", seed=seed)

    if task_id == "dmc_acrobot_swingup":
        return suite.DMControlGymWrapper("acrobot", "swingup", seed=seed)

    if task_id == "dmc_finger_turn_hard":
        return suite.DMControlGymWrapper("finger", "turn_hard", seed=seed)

    if task_id == "mw_assembly":
        return suite.MetaWorldMT1Wrapper("assembly-v3", seed=seed)

    if task_id == "mw_pick_place":
        return suite.MetaWorldMT1Wrapper("pick-place-v3", seed=seed)

    if task_id == "dmc_quadruped_escape":
        return suite.DMControlGymWrapper("quadruped", "escape", seed=seed)

    if task_id == "mw_bin_picking":
        return suite.MetaWorldMT1Wrapper("bin-picking-v3", seed=seed)

    if task_id == "gym_humanoid_standup":
        return suite.Float32CanonicalWrapper(gym.make("HumanoidStandup-v5"))

    if task_id == "ant_posonly_delayed20":
        base = suite.Float32CanonicalWrapper(
            gym.make("Ant-v5", exclude_current_positions_from_observation=False)
        )
        pos_only = suite.PositionOnlyNonMarkovWrapper(base, pos_dim=15, noise_std=0.01, seed=seed)
        return suite.DelayedRewardWrapper(pos_only, delay_steps=20)

    if task_id.startswith("hb_h1hand_"):
        import humanoid_bench  # noqa: F401

        hb_map = {
            "hb_h1hand_walk": "h1hand-walk-v0",
            "hb_h1hand_run": "h1hand-run-v0",
            "hb_h1hand_stair": "h1hand-stair-v0",
            "hb_h1hand_sit_hard": "h1hand-sit_hard-v0",
            "hb_h1hand_balance_hard": "h1hand-balance_hard-v0",
            "hb_h1hand_door": "h1hand-door-v0",
            "hb_h1hand_package": "h1hand-package-v0",
        }
        raw_hb = gym.make(hb_map[task_id], render_mode=None)
        return CanonicalExternalRoboticsWrapper(raw_hb, seed=seed)

    if task_id in ("adroit_hand_hammer", "adroit_hand_relocate"):
        import gymnasium_robotics

        gym.register_envs(gymnasium_robotics)
        eid_adr = "AdroitHandHammer-v1" if task_id == "adroit_hand_hammer" else "AdroitHandRelocate-v1"
        raw_adr = gym.make(eid_adr)

        class AdroitPalmObjPR220FixWrapper(gym.Wrapper):
            """
            Applies the official Farama Gymnasium-Robotics PR #220 (`v2` / original `mjrl` `hammer-v0` & `relocate-v0`)
            dense-reward sign fix for `gymnasium-robotics==1.4.2`, flipping `+0.1 * ||palm_pos - obj_pos||`
            to `-0.1 * ||palm_pos - obj_pos||` while keeping physics, observations, actions, and bonuses identical.
            """

            def step(self, action):
                obs, rew, terminated, truncated, info = self.env.step(action)
                uw = self.env.unwrapped
                if not getattr(uw, "sparse_reward", False):
                    obj_pos = uw.data.xpos[uw.obj_body_id].ravel()
                    palm_pos = uw.data.site_xpos[uw.S_grasp_site_id].ravel()
                    rew = float(rew) - 0.2 * float(np.linalg.norm(palm_pos - obj_pos))
                return obs, float(rew), terminated, truncated, info

        return CanonicalExternalRoboticsWrapper(AdroitPalmObjPR220FixWrapper(raw_adr), seed=seed)

    if task_id == "adroit_hand_door":
        import gymnasium_robotics

        gym.register_envs(gymnasium_robotics)
        raw = gym.make("AdroitHandDoor-v1")

        class AdroitDoorPR220FixWrapper(gym.Wrapper):
            """
            Applies the official Farama Gymnasium-Robotics PR #220 (`AdroitHandDoor-v2` / original `mjrl` `door-v0`)
            reward sign fix for `gymnasium-robotics==1.4.2`, replacing `+0.1 * ||palm - handle||` with
            `-0.1 * ||palm - handle||` while keeping all physics, observations, actions, and bonuses identical.
            """

            def step(self, action):
                obs, _, terminated, truncated, info = self.env.step(action)
                uw = self.env.unwrapped
                goal_distance = float(uw.data.qpos[uw.door_hinge_addrs])
                handle_pos = uw.data.site_xpos[uw.handle_site_id].ravel()
                palm_pos = uw.data.site_xpos[uw.grasp_site_id].ravel()
                rew = -0.1 * float(np.linalg.norm(palm_pos - handle_pos))
                rew += -0.1 * (goal_distance - 1.57) * (goal_distance - 1.57)
                rew += -1e-5 * float(np.sum(uw.data.qvel ** 2))
                if goal_distance > 0.2:
                    rew += 2.0
                if goal_distance > 1.0:
                    rew += 8.0
                if goal_distance > 1.35:
                    rew += 10.0
                return obs, float(rew), terminated, truncated, info

        return CanonicalExternalRoboticsWrapper(AdroitDoorPR220FixWrapper(raw), seed=seed)

    raise ValueError(f"Unknown external task_id={task_id}")


def make_external_vec_env(task_id: str, num_envs: int, base_seed: int = 0, async_envs: bool = False) -> gym.vector.VectorEnv:
    fns: List[Callable[[], gym.Env]] = [
        (lambda rank=i: make_external_or_suite_env(task_id, seed=base_seed + rank * 997))
        for i in range(num_envs)
    ]
    if async_envs and num_envs > 1:
        return gym.vector.AsyncVectorEnv(fns)
    return gym.vector.SyncVectorEnv(fns)


def register_external_runtime_hooks() -> None:
    """Inject external tasks in-memory into `suite`, `protocol`, `ppo`, `simbav2_sac`, and `pmcc_unified`."""
    suite.TASK_SPECS.update(EXTERNAL_SPECS)
    suite.make_env = make_external_or_suite_env
    suite.make_vec_env = make_external_vec_env
    protocol.make_env = make_external_or_suite_env

    from src.baselines import ppo, simbav2_sac
    from src.paradigms import pmcc_unified

    ppo.make_vec_env = make_external_vec_env
    simbav2_sac.make_env = make_external_or_suite_env
    pmcc_unified.make_env = make_external_or_suite_env


def run_single_worker(algo: str, task: str, seed: int, budget: Optional[int], eval_interval: Optional[int]) -> None:
    register_external_runtime_hooks()
    EXT_RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    if algo == "pmcc_u":
        from src.paradigms.pmcc_unified import PMCCUnifiedConfig, train_pmcc_unified

        cfg = PMCCUnifiedConfig(algo_name="pmcc_u", arm="pmcc_best")
        train_pmcc_unified(
            task_id=task,
            seed=seed,
            cfg=cfg,
            max_steps_override=budget,
            eval_interval_override=eval_interval,
            results_root=EXT_RESULTS_ROOT,
            verbose=True,
        )
    elif algo == "simbav2_sac":
        from src.baselines.simbav2_sac import make_simbav2_sac_scale_config, train_simbav2_sac

        cfg = make_simbav2_sac_scale_config("1M", algo_name="simbav2_sac")
        train_simbav2_sac(
            task_id=task,
            seed=seed,
            cfg=cfg,
            budget_override=budget,
            eval_interval_override=eval_interval,
            results_root=EXT_RESULTS_ROOT,
            verbose=True,
        )
    elif algo == "ppo_gae":
        from src.baselines.ppo import PPOConfig, train_ppo

        train_ppo(
            task_id=task,
            algo_name="ppo_gae",
            seed=seed,
            device="cuda",
            budget_override=budget,
            eval_interval_override=eval_interval,
            results_root=EXT_RESULTS_ROOT,
            verbose=True,
            cfg=PPOConfig(),
        )
    else:
        raise ValueError(f"Unsupported algo={algo}")


def summarize_external_suite(tasks: List[str], algos: List[str], seeds: List[int]) -> Dict[str, Any]:
    register_external_runtime_hooks()
    summary: Dict[str, Any] = {"tasks": tasks, "algos": algos, "results": {}}
    for algo in algos:
        summary["results"][algo] = {}
        for task in tasks:
            agg = protocol.aggregate_task_results(algo, task, results_root=EXT_RESULTS_ROOT)
            if agg is None:
                continue
            runs = [
                json.loads((EXT_RESULTS_ROOT / algo / f"{task}_seed{s}.json").read_text())
                for s in seeds
                if (EXT_RESULTS_ROOT / algo / f"{task}_seed{s}.json").exists()
            ]
            iqm_finals = [float(r["final_iqm_return"]) for r in runs]
            succs = [float(r["final_success_rate"]) for r in runs if r.get("final_success_rate", -1.0) >= 0.0]
            peak_succs = [
                max(float(c.get("success_rate", 0.0)) for c in r["checkpoints"])
                for r in runs
                if r.get("checkpoints")
            ]
            summary["results"][algo][task] = {
                "n_seeds": len(runs),
                "final_iqm_mean": round(float(np.mean(iqm_finals)), 2) if iqm_finals else 0.0,
                "final_iqm_std": round(float(np.std(iqm_finals)), 2) if iqm_finals else 0.0,
                "final_16ep_mean": round(float(agg["final_mean"]), 2),
                "final_16ep_std": round(float(agg["final_std"]), 2),
                "aulc_mean": round(float(agg["aulc_mean"]), 2),
                "final_success_rate_mean": round(float(np.mean(succs)), 4) if succs else None,
                "peak_success_rate_mean": round(float(np.mean(peak_succs)), 4) if peak_succs else None,
                "seed_final_iqms": [round(v, 2) for v in iqm_finals],
                "seed_final_succs": [round(v, 4) for v in succs],
                "curve": agg["curve"],
            }
    out_p = protocol.RESULTS_ROOT / "external_robotics_generalization_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print("Saved external robotics summary ->", out_p, flush=True)
    return summary


def launch_parallel_suite(
    tasks: List[str],
    algos: List[str],
    seeds: List[int],
    gpus: List[int],
    slots_per_gpu: int = 5,
    budget: Optional[int] = None,
    eval_interval: Optional[int] = None,
) -> Dict[str, Any]:
    log_dir = ROOT / "logs" / "external_robotics"
    log_dir.mkdir(parents=True, exist_ok=True)

    jobs: List[Tuple[str, str, int]] = []
    # Launch slower mesh-contact PegInsertionSide first so longest jobs start at t=0!
    ordered_tasks = sorted(tasks, key=lambda t: (0 if "peg" in t else 1, t))
    for t in ordered_tasks:
        for a in algos:
            for s in seeds:
                out_f = EXT_RESULTS_ROOT / a / f"{t}_seed{s}.json"
                target_b = int(budget) if budget is not None else EXTERNAL_SPECS[t].budget_steps
                if out_f.exists():
                    try:
                        d = json.loads(out_f.read_text())
                        if d.get("checkpoints") and d["checkpoints"][-1]["step"] >= target_b:
                            print(f"[Cached] {a:12s} | {t:20s} s{s}", flush=True)
                            continue
                    except Exception:
                        pass
                jobs.append((a, t, s))

    if not jobs:
        return summarize_external_suite(tasks, algos, seeds)

    gpu_q: "queue.Queue[int]" = queue.Queue()
    for _ in range(slots_per_gpu):
        for g in gpus:
            gpu_q.put(g)

    max_workers = min(len(jobs), len(gpus) * slots_per_gpu)
    print(f"[External Robotics Suite] Launching {len(jobs)} runs across GPUs {gpus} (max_workers={max_workers})", flush=True)

    def _run_job(jb: Tuple[str, str, int]) -> Dict[str, Any]:
        algo, task, seed = jb
        gid = gpu_q.get()
        try:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gid)
            env["MUJOCO_GL"] = "egl"
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            cmd = [
                str(ROOT / ".venv_ext/bin/python"),
                "-m",
                "src.eval.external_robotics_generalization",
                "--mode",
                "worker",
                "--algo",
                algo,
                "--task",
                task,
                "--seed",
                str(seed),
            ]
            if budget is not None:
                cmd.extend(["--budget", str(budget)])
            if eval_interval is not None:
                cmd.extend(["--eval-interval", str(eval_interval)])

            lf_path = log_dir / f"{algo}__{task}__s{seed}.log"
            t0 = time.perf_counter()
            with open(lf_path, "w") as lf:
                proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
            return {
                "status": "ok" if proc.returncode == 0 else f"err_{proc.returncode}",
                "algo": algo,
                "task": task,
                "seed": seed,
                "gpu": gid,
                "sec": round(time.perf_counter() - t0, 1),
            }
        finally:
            gpu_q.put(gid)

    t_all = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_job, jb) for jb in jobs]
        for idx, f in enumerate(concurrent.futures.as_completed(futs), 1):
            r = f.result()
            print(
                f"[{idx:2d}/{len(jobs)}] {r['status']:6s} gpu={r['gpu']} {r['algo']:12s} | {r['task']:20s} s{r['seed']} "
                f"({r['sec']:5.1f}s, wall={time.perf_counter()-t_all:5.1f}s)",
                flush=True,
            )

    return summarize_external_suite(tasks, algos, seeds)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("suite", "worker", "summarize"), default="suite")
    ap.add_argument("--algo", type=str, default="pmcc_u")
    ap.add_argument("--task", type=str, default="ms3_pick_cube")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--eval-interval", type=int, default=None)
    ap.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7")
    args = ap.parse_args()

    all_ext_tasks = list(EXTERNAL_SPECS.keys())
    all_ext_algos = ["ppo_gae", "simbav2_sac", "pmcc_u"]
    gpu_list = [int(x) for x in args.gpus.split(",") if x.strip()]

    if args.mode == "worker":
        run_single_worker(args.algo, args.task, args.seed, args.budget, args.eval_interval)
    elif args.mode == "summarize":
        summarize_external_suite(all_ext_tasks, all_ext_algos, [0, 1, 2])
    else:
        launch_parallel_suite(
            tasks=all_ext_tasks,
            algos=all_ext_algos,
            seeds=[0, 1, 2],
            gpus=gpu_list,
            slots_per_gpu=5,
            budget=args.budget,
            eval_interval=args.eval_interval,
        )
