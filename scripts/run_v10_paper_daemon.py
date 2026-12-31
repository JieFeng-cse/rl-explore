"""
4-Card Blackwell (`GPUs 0–3`) High-VRAM Autonomous Publication Benchmark Orchestrator
(`scripts/run_v10_paper_daemon.py`).

Drives the frozen `CleanRL v10` (`v10_unified`), 5 reviewer-proof external baselines
(`simbav2_sac_m_hist16_ar1`, `mrq`, `simbav2_sac_m`, `ppo_hist16`, `ppo_gae`),
20 orthogonal `v10_*` leave-one-out paper ablations, and `4,000,000`-step (`4M`)
extended-horizon scaling runs across all 35 tasks (`19` Set A + `16` Frozen Set B):

Strict Hardware & Safety Laws:
  1. Uses EXCLUSIVELY GPUs `0, 1, 2, 3` (`ALLOWED_GPUS = (0, 1, 2, 3)`); NEVER touches GPUs `4..7`.
  2. Reuses or starts isolated per-GPU user-space CUDA MPS daemons on `GPUs 0..3`.
  3. Queries real-time free HBM3e VRAM on each GPU (`nvidia-smi -i 0,1,2,3`) with a per-GPU post-spawn
     settle window so every card stays packed at `68–88 GiB / 97.9 GiB` (`> 40 GB` productive VRAM,
     `100%` utilization) while active Wave-8/Wave-9 runs finish naturally (ZERO `SIGKILL` to MPS clients).
  4. Dispatches `.venv_hb/bin/python` for `hb_*` tasks and `.venv_ext/bin/python` for all other tasks.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import glob
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time
from typing import Dict, List, Optional, Tuple

from src.clean_rl.runner import ARM_PRESETS
from src.eval.external_robotics_generalization import (
    PAPER_4M_SCALING_6_TASKS,
    PAPER_SETA_19_TASKS,
    PAPER_SETB_16_HELDOUT_TASKS,
    PAPER_SETC_5_UNSEEN_TASKS,
)
from src.eval.paper_benchmark import (
    EXTERNAL_BASELINES,
    PAPER_RESULTS_ROOT,
    get_paper_task_budget,
    summarize_paper_benchmark,
)

ROOT = Path("/data/jiefeng/agent-exploration/rl")
ALLOWED_GPUS = (0, 1, 2, 3)


@dataclass(frozen=True)
class BenchJob:
    algo: str
    task: str
    seed: int
    horizon_mode: str  # "paper" | "scaling_4m"
    tier: int
    need_mb: int
    is_heavy: bool
    results_dir: Path
    budget_override: Optional[int] = None
    eval_interval_override: Optional[int] = None


def estimate_job_vram_mb(algo: str, task: str, horizon_mode: str) -> Tuple[int, bool]:
    """Return `(required_free_mib_with_headroom, is_heavy_slot)` for safe 70-88 GiB co-packing."""
    is_clean_rl = algo in ARM_PRESETS
    if is_clean_rl:
        if task.startswith("ms3_"):
            return (36_000 if horizon_mode == "scaling_4m" else 30_500), True
        if task.startswith(("adroit_", "hb_", "dmc_dog_")) or task in (
            "humanoid",
            "dmc_humanoid_run",
            "dmc_humanoid_walk",
        ):
            return 16_500, True
        if task == "gym_humanoid_standup":
            return 12_000, False
        return 9_500, False
    # External baselines (n_envs=64 on ms3_*, 32 on adroit_*, 16 otherwise)
    if task.startswith("ms3_"):
        return 11_500, False
    if task.startswith(("adroit_", "hb_", "dmc_dog_")):
        return 8_000, False
    return 5_800, False


def is_job_cached(job: BenchJob) -> bool:
    def_bud, _ = get_paper_task_budget(job.task, horizon_mode=job.horizon_mode)
    bud = int(job.budget_override) if job.budget_override is not None else def_bud
    out_f = job.results_dir / job.algo / f"{job.task}_seed{job.seed}.json"
    if not out_f.exists():
        return False
    try:
        d = json.loads(out_f.read_text())
        if not (d.get("checkpoints") and int(d["checkpoints"][-1]["step"]) >= bud):
            return False
    except Exception:
        return False
    # Also respect main `results/paper_v10_benchmark` cache when a shortened Wave-1 budget is already covered by a full 1M/2M run!
    return True


def is_job_locked(job: BenchJob) -> bool:
    lock_path = job.results_dir / ".locks" / f"{job.algo}__{job.task}__seed{job.seed}.lock"
    if not lock_path.exists():
        return False
    fh = open(lock_path, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True
    finally:
        fh.close()


def build_phased_publication_queue(
    results_dir: Path,
    primary_algo: str = "v11_unified",
    phase: str = "v11_then_simplify",
) -> List[BenchJob]:
    """Build scientifically prioritized queue across all 35 tasks.

    When `phase == 'v11_then_simplify'` (default late-stage workflow):
      - Tier 0 & Tier 1: `primary_algo` (`v11_unified`) across ALL 35 benchmark tasks (19 Set A + 16 Set B, seeds 0..2).
      - Tier 2: Targeted `v11_*` mechanism attribution & minimal-tricks simplification probes so we can distill
        the shortest-code, minimal-tricks algorithm immediately after validating all 35 tasks, BEFORE running 500+ baselines.
      - Tier 3+: External baselines, `v10_*` ablations, and `4M` scaling backstop so GPUs 0..3 never go idle.
    """
    jobs: List[BenchJob] = []
    seen: set[Tuple[str, str, int, str, Optional[int]]] = set()

    def _add(
        algo: str,
        task: str,
        seed: int,
        horizon_mode: str,
        tier: int,
        res_d: Path = results_dir,
        bud_ov: Optional[int] = None,
        ev_ov: Optional[int] = None,
    ) -> None:
        key = (algo, task, seed, str(res_d), bud_ov)
        if key in seen:
            return
        seen.add(key)
        need_mb, is_hvy = estimate_job_vram_mb(algo, task, horizon_mode)
        jb = BenchJob(
            algo=algo,
            task=task,
            seed=seed,
            horizon_mode=horizon_mode,
            tier=tier,
            need_mb=need_mb,
            is_heavy=is_hvy,
            results_dir=res_d,
            budget_override=bud_ov,
            eval_interval_override=ev_ov,
        )
        # Skip if already satisfied in either `res_d` or full-horizon `results_dir`!
        full_jb = BenchJob(
            algo=algo,
            task=task,
            seed=seed,
            horizon_mode=horizon_mode,
            tier=tier,
            need_mb=need_mb,
            is_heavy=is_hvy,
            results_dir=results_dir,
            budget_override=bud_ov,
            eval_interval_override=ev_ov,
        )
        if not is_job_cached(jb) and not is_job_cached(full_jb):
            jobs.append(jb)

    diag_priority_a = (
        "mw_peg_insert",
        "mw_assembly",
        "dmc_cartpole_sparse",
        "halfcheetah_latentphys",
        "walker2d_posonly",
        "hopper_delayed50",
        "humanoid",
        "ms3_unitree_g1_transport_box",
        "ms3_unitree_g1_place_apple",
        "adroit_hand_door",
    )
    ordered_baselines = (
        "simbav2_sac_m_hist16_ar1",
        "mrq",
        "simbav2_sac_m",
        "ppo_hist16",
        "ppo_gae",
    )

    if phase == "wave1_v12_attribution":
        # =====================================================================
        # Wave 1 Focused Attribution (`doc/2026-12-31_v12_attribution_plan_audit.md` §6):
        #   - Zero edits to `suite.py`, `protocol.py`, or `paper_benchmark.py`; shortened attribution budgets
        #     use `--budget-override` into isolated subdirs (`wave1_500k`, `wave1_1m`).
        #   1. `v11_unified` & `v12_unified`, 8 seeds each (`s0..7`) on `dmc_humanoid_walk` @ 500k (`s0` cached @ 1M).
        #   2. `v12_attr_ALL` (all restorations together), 3 seeds (`s0..2`) on `dmc_humanoid_walk` @ 500k,
        #      `dmc_acrobot_swingup` @ 1M, and `ms3_allegro_rotate_cube` @ 1M.
        #   3. Allegro @ 1M: `v12_attr_A_actor_div_only` (3s), `v12_attr_F_rms_winsor8` (1s),
        #      `v12_attr_AF_div_and_rms8` (1s), `v12_attr_N_twosided_sigma` (1s), `v11_rev_A_actor_div_only` (1s).
        #   4. Acrobot @ 1M: `C1` (3s), `C2` (3s), `B2` (3s), `D` (`v12_td1`, 3s), `G1` (3s), `G2` (3s) + 5-seed baselines.
        #   5. Hopper @ 500k: `v11_unified` & `v12_unified` `s3,4` (to 5 seeds) + `v12_no_subspace_probes` `s0,1`.
        # =====================================================================
        w1_500k_dir = results_dir / "wave1_500k"
        w1_1m_dir = results_dir / "wave1_1m"

        # Tier 0: 8-seed `dmc_humanoid_walk` @ 500k + 3-seed `v12_attr_ALL` sufficiency check + 5-seed Hopper/Acrobot baselines
        for s_h in range(8):
            _add("v11_unified", "dmc_humanoid_walk", s_h, "paper", tier=0, res_d=w1_500k_dir, bud_ov=500_000, ev_ov=25_000)
            _add("v12_unified", "dmc_humanoid_walk", s_h, "paper", tier=0, res_d=w1_500k_dir, bud_ov=500_000, ev_ov=25_000)
        for s_all in (0, 1, 2):
            _add("v12_attr_ALL", "dmc_humanoid_walk", s_all, "paper", tier=0, res_d=w1_500k_dir, bud_ov=500_000, ev_ov=25_000)
            _add("v12_attr_ALL", "dmc_acrobot_swingup", s_all, "paper", tier=0)
            _add("v12_attr_ALL", "ms3_allegro_rotate_cube", s_all, "paper", tier=0, res_d=w1_1m_dir, bud_ov=1_000_000, ev_ov=100_000)
        for s_hop in (3, 4):
            _add("v11_unified", "hopper_delayed50", s_hop, "paper", tier=0)
            _add("v12_unified", "hopper_delayed50", s_hop, "paper", tier=0)
        for s_acr in (2, 3, 4):
            _add("v11_unified", "dmc_acrobot_swingup", s_acr, "paper", tier=0)
        for s_acr12 in (3, 4):
            _add("v12_unified", "dmc_acrobot_swingup", s_acr12, "paper", tier=0)

        # Tier 1: Pure single-change Wave-1 arms on Allegro @ 1M, Acrobot @ 1M, and Hopper @ 500k
        for s_a in (0, 1, 2):
            _add(
                "v12_attr_A_actor_div_only",
                "ms3_allegro_rotate_cube",
                s_a,
                "paper",
                tier=1,
                res_d=w1_1m_dir,
                bud_ov=1_000_000,
                ev_ov=100_000,
            )
        for arm_alg1 in (
            "v12_attr_F_rms_winsor8",
            "v12_attr_AF_div_and_rms8",
            "v12_attr_N_twosided_sigma",
            "v11_rev_A_actor_div_only",
        ):
            _add(arm_alg1, "ms3_allegro_rotate_cube", 0, "paper", tier=1, res_d=w1_1m_dir, bud_ov=1_000_000, ev_ov=100_000)

        for s_hb in (0, 1):
            _add("v12_no_subspace_probes", "hopper_delayed50", s_hb, "paper", tier=1)

        for s_ac in (0, 1, 2):
            for arm_ac in (
                "v12_attr_C1_actor_lr45",
                "v12_attr_C2_prox003",
                "v12_attr_B2_probes_off_5050",
                "v12_td1",
                "v12_attr_G1_hop_cv",
                "v12_attr_G2_trace_cut",
            ):
                _add(arm_ac, "dmc_acrobot_swingup", s_ac, "paper", tier=1)

        # Tier 2+: External Reviewer-Proof Paper Baselines across all 40 tasks (`seeds 0..2`) so GPUs 0-3 never idle
        all_40_tasks = list(PAPER_SETC_5_UNSEEN_TASKS) + list(PAPER_SETB_16_HELDOUT_TASKS) + list(PAPER_SETA_19_TASKS)
        for s in (0, 1, 2):
            for b_algo in ordered_baselines:
                for t in all_40_tasks:
                    _add(b_algo, t, s, "paper", tier=2 + s)
        return jobs

    if phase == "v11_1seed_then_v12":
        v12_algo = "v12_unified" if primary_algo == "v11_unified" else primary_algo
        # Tier 0: Finish 1 seed (`seed 0` ONLY) of `v11_unified` across ALL 35 Set-A/B tasks (auto-resumes latest.pt!).
        for t in diag_priority_a:
            _add("v11_unified", t, 0, "paper", tier=0)
        for t in PAPER_SETB_16_HELDOUT_TASKS:
            _add("v11_unified", t, 0, "paper", tier=0)
        for t in PAPER_SETA_19_TASKS:
            _add("v11_unified", t, 0, "paper", tier=0)

        # Tier 1: `v12_algo` (`v12_unified`) `seed 0` across ALL 40 tasks (35 Set A/B + 5 Unseen Set C)!
        for t in diag_priority_a:
            _add(v12_algo, t, 0, "paper", tier=1)
        for t in PAPER_SETC_5_UNSEEN_TASKS:
            _add(v12_algo, t, 0, "paper", tier=1)
        for t in PAPER_SETB_16_HELDOUT_TASKS:
            _add(v12_algo, t, 0, "paper", tier=1)
        for t in PAPER_SETA_19_TASKS:
            _add(v12_algo, t, 0, "paper", tier=1)

        # Tier 2: `v12_algo` (`v12_unified`) `seeds 1, 2` across ALL 40 tasks -> 120 full 3-seed runs!
        for s in (1, 2):
            for t in diag_priority_a:
                _add(v12_algo, t, s, "paper", tier=2)
            for t in PAPER_SETC_5_UNSEEN_TASKS:
                _add(v12_algo, t, s, "paper", tier=2)
            for t in PAPER_SETB_16_HELDOUT_TASKS:
                _add(v12_algo, t, s, "paper", tier=2)
            for t in PAPER_SETA_19_TASKS:
                _add(v12_algo, t, s, "paper", tier=2)

        # Tier 3: Orthogonal `v12_*` minimal leave-one-out ablations (`seeds 0..2`)
        v12_ablation_plan: List[Tuple[str, Tuple[str, ...], Tuple[int, ...]]] = [
            (
                "v12_no_eval_ema",
                ("walker2d_posonly", "dmc_dog_trot", "humanoid", "ms3_unitree_g1_place_apple", "ms3_unitree_g1_transport_box", "adroit_hand_relocate"),
                (0, 1, 2),
            ),
            (
                "v12_no_subspace_probes",
                ("ms3_unitree_g1_transport_box", "adroit_hand_relocate", "mw_assembly", "mw_peg_insert", "ms3_place_sphere", "walker2d_posonly"),
                (0, 1, 2),
            ),
            (
                "v12_no_bregman_pull",
                ("ms3_unitree_g1_transport_box", "ms3_unitree_g1_place_apple", "mw_assembly", "mw_peg_insert", "dmc_acrobot_swingup", "walker2d_posonly"),
                (0, 1, 2),
            ),
            (
                "v12_no_mve",
                ("humanoid", "walker2d_posonly", "hopper_delayed50", "halfcheetah_latentphys", "mw_peg_insert", "ms3_unitree_g1_transport_box"),
                (0, 1, 2),
            ),
            (
                "v12_td1",
                ("hopper_delayed50", "dmc_cartpole_sparse", "ant_posonly_delayed20", "walker2d_posonly", "adroit_hand_door", "ms3_stack_cube"),
                (0, 1, 2),
            ),
        ]
        for arm_v12, tasks_v12, seeds_v12 in v12_ablation_plan:
            if arm_v12 in ARM_PRESETS:
                for s in seeds_v12:
                    for t in tasks_v12:
                        _add(arm_v12, t, s, "paper", tier=3)

        # Tier 4: External Reviewer-Proof Single-Config Baselines across Set-C (5) + Set-B (16) + Set-A (19) (seeds 0..2)
        all_40_tasks = list(PAPER_SETC_5_UNSEEN_TASKS) + list(PAPER_SETB_16_HELDOUT_TASKS) + list(PAPER_SETA_19_TASKS)
        for s in (0, 1, 2):
            for b_algo in ordered_baselines:
                for t in all_40_tasks:
                    _add(b_algo, t, s, "paper", tier=4)

        # Tier 5: 4M Extended-Horizon Scaling Study + Seeds 3 & 4 Backstop
        scale_4m_dir = results_dir / "scaling_4m"
        for s in (0, 1, 2):
            for t in PAPER_4M_SCALING_6_TASKS:
                for a_4m in (v12_algo, "simbav2_sac_m_hist16_ar1", "mrq", "ppo_gae"):
                    _add(a_4m, t, s, "scaling_4m", tier=5, res_d=scale_4m_dir)
        for s in (3, 4):
            for t in all_40_tasks:
                _add(v12_algo, t, s, "paper", tier=5)
            for b_algo in ordered_baselines:
                for t in all_40_tasks:
                    _add(b_algo, t, s, "paper", tier=5)
        return jobs

    for s in (0, 1, 2):
        for t in diag_priority_a:
            _add(primary_algo, t, s, "paper", tier=0)
        for t in PAPER_SETB_16_HELDOUT_TASKS:
            _add(primary_algo, t, s, "paper", tier=0)

    # Tier 1: Remaining Set-A Core Multi-Stage & Locomotion Suite for `primary_algo` (seeds 0..2) -> All 35 tasks covered!
    for s in (0, 1, 2):
        for t in PAPER_SETA_19_TASKS:
            _add(primary_algo, t, s, "paper", tier=1)

    v11_simplify_and_attrib_plan: List[Tuple[str, Tuple[str, ...], Tuple[int, ...]]] = [
        # Mechanism attribution (§5 of 2026-12-30_v10_slowdown_ablations_and_fix.md):
        (
            "v11_cool_when_return_flat_and_leash_scaled",
            ("mw_peg_insert", "dmc_cartpole_sparse", "walker2d_posonly", "hopper_delayed50", "ms3_unitree_g1_transport_box", "mw_assembly"),
            (0, 1, 2),
        ),
        (
            "v11_fixed_sf",
            ("walker2d_posonly", "hopper_delayed50", "humanoid", "dmc_cartpole_sparse", "mw_peg_insert"),
            (0, 1, 2),
        ),
        (
            "v11_no_saddle_unblock",
            ("mw_peg_insert", "mw_assembly", "ms3_unitree_g1_transport_box", "ms3_unitree_g1_place_apple", "dmc_cartpole_sparse"),
            (0, 1, 2),
        ),
        # Minimal-tricks / shortest-code distillation probes (Phase 2 `CleanRL-Minimal` roadmap):
        (
            "v11_min_no_mve",
            ("walker2d_posonly", "hopper_delayed50", "humanoid", "mw_peg_insert", "dmc_cartpole_sparse", "ms3_unitree_g1_transport_box"),
            (0, 1, 2),
        ),
        (
            "v11_min_simple_td_lambda",
            ("walker2d_posonly", "hopper_delayed50", "dmc_cartpole_sparse", "adroit_hand_door", "mw_peg_insert"),
            (0, 1, 2),
        ),
        (
            "v11_min_one_bregman",
            ("mw_peg_insert", "mw_assembly", "ms3_unitree_g1_transport_box", "ms3_unitree_g1_place_apple", "dmc_cartpole_sparse"),
            (0, 1, 2),
        ),
        (
            "v11_min_dropguard_no_rnd_filter",
            ("ms3_unitree_g1_transport_box", "ms3_unitree_g1_place_apple", "mw_assembly", "adroit_hand_door"),
            (0, 1, 2),
        ),
        (
            "v11_min_plain_perc",
            ("walker2d_posonly", "hopper_delayed50", "humanoid", "mw_peg_insert"),
            (0, 1, 2),
        ),
    ]

    if phase == "v11_then_simplify":
        for arm_s, tasks_s, seeds_s in v11_simplify_and_attrib_plan:
            if arm_s in ARM_PRESETS:
                for s in seeds_s:
                    for t in tasks_s:
                        _add(arm_s, t, s, "paper", tier=2)
        baseline_tier = 3
        v10_ablation_tier = 4
        scaling_tier = 5
    else:
        baseline_tier = 2
        v10_ablation_tier = 3
        scaling_tier = 4

    # External Reviewer-Proof Single-Config Baselines across Set-B (16) + Set-A (19) (seeds 0..2)
    for s in (0, 1, 2):
        for b_algo in ordered_baselines:
            for t in list(PAPER_SETB_16_HELDOUT_TASKS) + list(PAPER_SETA_19_TASKS):
                _add(b_algo, t, s, "paper", tier=baseline_tier)

    if phase != "v11_then_simplify":
        for arm_s, tasks_s, seeds_s in v11_simplify_and_attrib_plan:
            if arm_s in ARM_PRESETS:
                for s in seeds_s:
                    for t in tasks_s:
                        _add(arm_s, t, s, "paper", tier=v10_ablation_tier)

    # Tier 3: Orthogonal v10_* Leave-One-Out Paper Ablations (closing every open row of Table 10 & Table 15!)
    ablation_plan: List[Tuple[str, Tuple[str, ...], Tuple[int, ...]]] = [
        ("v10_v9_uncentered_ns_sf", ("hopper_delayed50", "walker2d_posonly", "humanoid"), (0, 1, 2)),
        (
            "v10_td1_matched",
            (
                "walker2d_posonly",
                "hopper_delayed50",
                "dmc_cartpole_sparse",
                "adroit_hand_door",
                "ms3_stack_cube",
                "ms3_unitree_g1_place_apple",
            ),
            (0, 1, 2),
        ),
        (
            "v10_no_subspace_probes",
            ("ms3_unitree_g1_place_apple", "ms3_unitree_g1_transport_box", "adroit_hand_door", "dmc_humanoid_walk"),
            (0, 1, 2),
        ),
        (
            "v10_no_bregman_pull",
            ("ms3_unitree_g1_place_apple", "ms3_unitree_g1_transport_box", "walker2d_posonly", "hopper_delayed50"),
            (0, 1, 2),
        ),
        (
            "v10_fixed_sf",
            ("walker2d_posonly", "hopper_delayed50", "dmc_cartpole_sparse", "humanoid", "dmc_humanoid_walk"),
            (0, 1, 2),
        ),
        (
            "v10_laprop_polyak",
            ("walker2d_posonly", "hopper_delayed50", "humanoid", "dmc_humanoid_walk", "ms3_unitree_g1_place_apple"),
            (0, 1, 2),
        ),
        (
            "v10_adamw_polyak",
            ("walker2d_posonly", "hopper_delayed50", "humanoid", "dmc_humanoid_walk", "ms3_unitree_g1_place_apple"),
            (0, 1, 2),
        ),
        ("v10_no_slow_bounded_perc", ("walker2d_posonly", "humanoid", "hopper_delayed50"), (0, 1, 2)),
        ("v10_single_critic", ("adroit_hand_door", "walker2d_posonly", "ms3_stack_cube"), (0, 1, 2)),
        ("v10_no_history", ("walker2d_posonly", "halfcheetah_latentphys", "ant_posonly_delayed20"), (0, 1, 2)),
        ("v10_no_direct_u", ("humanoid", "walker2d_posonly", "ms3_stack_cube"), (0, 1, 2)),
        ("v10_unclipped_retrace", ("adroit_hand_door", "ms3_stack_cube", "walker2d_posonly"), (0, 1, 2)),
        ("v10_plain_nstep_no_cut", ("ms3_stack_cube", "adroit_hand_door", "walker2d_posonly"), (0, 1, 2)),
        ("v10_plain_probe_cut", ("adroit_hand_door", "ms3_unitree_g1_place_apple", "ms3_unitree_g1_transport_box"), (0, 1, 2)),
        ("v10_onesided_probe", ("adroit_hand_door", "ms3_unitree_g1_place_apple", "ms3_unitree_g1_transport_box"), (0, 1, 2)),
        ("v10_no_mve", ("hopper_delayed50", "humanoid", "walker2d_posonly", "ms3_stack_cube"), (0, 1, 2)),
        ("v10_no_mirror_actor", ("hopper_delayed50", "humanoid", "ms3_stack_cube"), (0, 1, 2)),
        ("v10_no_prox_anchor", ("walker2d_posonly", "humanoid", "hopper_delayed50"), (0, 1, 2)),
        ("v10_hist8", ("walker2d_posonly", "hopper_delayed50", "halfcheetah_latentphys"), (0, 1, 2)),
        ("v10_critic_utd1", ("walker2d_posonly", "hopper_delayed50", "adroit_hand_door"), (0, 1, 2)),
        ("v10_const_lam_no_cv", ("walker2d_posonly", "hopper_delayed50", "adroit_hand_door"), (0, 1, 2)),
    ]
    for arm_a, tasks_a, seeds_a in ablation_plan:
        for s in seeds_a:
            for t in tasks_a:
                _add(arm_a, t, s, "paper", tier=v10_ablation_tier)

    # Extended Seeds 3 & 4 (3 -> 5 seeds across all 35 tasks) + 4M Extended-Horizon Scaling Study on 6 Flagship Tasks!
    scale_4m_dir = results_dir / "scaling_4m"
    for s in (0, 1, 2):
        for t in PAPER_4M_SCALING_6_TASKS:
            for a_4m in (primary_algo, "simbav2_sac_m_hist16_ar1", "mrq", "ppo_gae"):
                _add(a_4m, t, s, "scaling_4m", tier=scaling_tier, res_d=scale_4m_dir)

    for s in (3, 4):
        for t in list(PAPER_SETB_16_HELDOUT_TASKS) + list(PAPER_SETA_19_TASKS):
            _add(primary_algo, t, s, "paper", tier=scaling_tier)
        for b_algo in ordered_baselines:
            for t in list(PAPER_SETB_16_HELDOUT_TASKS) + list(PAPER_SETA_19_TASKS):
                _add(b_algo, t, s, "paper", tier=scaling_tier)

    return jobs


def query_gpus_0_to_3() -> Dict[int, Tuple[str, int, int]]:
    """Return `{gid: (uuid, used_mib, free_mib)}` strictly querying `-i 0,1,2,3` ONLY."""
    res = subprocess.run(
        ["nvidia-smi", "-i", "0,1,2,3", "--query-gpu=index,uuid,memory.used,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    )
    out: Dict[int, Tuple[str, int, int]] = {}
    for line in res.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            gid = int(parts[0])
            assert gid in ALLOWED_GPUS, f"Forbidden GPU {gid}!"
            out[gid] = (parts[1], int(parts[2]), int(parts[3]))
    return out


def ensure_per_gpu_mps_0_to_3(gpu_info: Dict[int, Tuple[str, int, int]]) -> Dict[int, Tuple[str, str]]:
    """Attach to existing `/tmp/clean_rl_mps_g{gid}_*` pipes or start isolated user-space MPS on `GPUs 0..3`."""
    mps: Dict[int, Tuple[str, str]] = {}
    uid = os.getuid()
    pid = os.getpid()
    for gid in ALLOWED_GPUS:
        assert gid in ALLOWED_GPUS
        existing_p = sorted(glob.glob(f"/tmp/clean_rl_mps_g{gid}_*"))
        existing_l = sorted(glob.glob(f"/tmp/clean_rl_mps_log_g{gid}_*"))
        if existing_p and existing_l and os.path.exists(os.path.join(existing_p[0], "control")):
            mps[gid] = (existing_p[0], existing_l[0])
            continue
        if shutil.which("nvidia-cuda-mps-control") is None:
            continue
        pipe_d = f"/tmp/clean_rl_mps_g{gid}_u{uid}_p{pid}"
        log_d = f"/tmp/clean_rl_mps_log_g{gid}_u{uid}_p{pid}"
        os.makedirs(pipe_d, exist_ok=True)
        os.makedirs(log_d, exist_ok=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_info[gid][0]
        env["CUDA_MPS_PIPE_DIRECTORY"] = pipe_d
        env["CUDA_MPS_LOG_DIRECTORY"] = log_d
        r = subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, capture_output=True, text=True)
        if r.returncode == 0:
            mps[gid] = (pipe_d, log_d)
    return mps


def count_external_workers_per_gpu(gpu_info: Dict[int, Tuple[str, int, int]]) -> Dict[int, Tuple[int, int]]:
    """Return `{gid: (total_other_workers, heavy_other_workers)}` for finishing Wave-8/Wave-9 processes."""
    uuid_to_gid = {u: g for g, (u, _, _) in gpu_info.items()}
    tot = {g: 0 for g in ALLOWED_GPUS}
    hvy = {g: 0 for g in ALLOWED_GPUS}
    my_pid = os.getpid()
    for p_str in os.listdir("/proc"):
        if not p_str.isdigit() or int(p_str) == my_pid:
            continue
        try:
            cmd = open(f"/proc/{p_str}/cmdline", "rb").read().decode("utf-8", "ignore").replace("\x00", " ").strip()
            if ("src.clean_rl.runner --mode worker" not in cmd) and ("src.eval.paper_benchmark --mode worker" not in cmd):
                continue
            ppid = int(open(f"/proc/{p_str}/stat").read().split()[3])
            if ppid == my_pid:
                continue
            env = open(f"/proc/{p_str}/environ", "rb").read().decode("utf-8", "ignore").split("\x00")
            cvd = next((x.split("=", 1)[1] for x in env if x.startswith("CUDA_VISIBLE_DEVICES=")), "")
            gid = uuid_to_gid.get(cvd, -1)
            if gid in ALLOWED_GPUS:
                tot[gid] += 1
                if any(k in cmd for k in ("--task ms3_", "--task adroit_", "--task hb_", "--task dmc_dog_", "--task humanoid", "--task dmc_humanoid_")):
                    hvy[gid] += 1
        except Exception:
            continue
    return {g: (tot[g], hvy[g]) for g in ALLOWED_GPUS}


def run_daemon(
    results_dir: Path,
    log_dir: Path,
    max_procs_per_gpu: int = 5,
    max_heavy_per_gpu: int = 2,
    primary_algo: str = "v11_unified",
    phase: str = "v11_then_simplify",
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    daemon_log_f = log_dir / f"daemon_{primary_algo}.log"

    def _dlog(msg: str) -> None:
        print(msg, flush=True)
        try:
            with open(daemon_log_f, "a") as fh:
                fh.write(msg + "\n")
        except Exception:
            pass

    all_jobs = build_phased_publication_queue(results_dir, primary_algo=primary_algo, phase=phase)
    heavy_q: List[BenchJob] = [j for j in all_jobs if j.is_heavy]
    light_q: List[BenchJob] = [j for j in all_jobs if not j.is_heavy]
    total_jobs = len(all_jobs)

    gpu_info = query_gpus_0_to_3()
    mps_dirs = ensure_per_gpu_mps_0_to_3(gpu_info)
    _dlog(
        f"[Paper Daemon ({primary_algo})] Initialized {total_jobs} jobs (heavy={len(heavy_q)}, light/baseline={len(light_q)}) "
        f"exclusively on GPUs {ALLOWED_GPUS} (mps={sorted(mps_dirs.keys())}, results={results_dir})"
    )
    all_v10_to_v12_arms = sorted(k for k in ARM_PRESETS if k.startswith(("v10_", "v11_", "v12_")))
    summary_algos = list(
        dict.fromkeys([primary_algo, "v12_unified", "v11_unified", "v10_unified", *EXTERNAL_BASELINES, *all_v10_to_v12_arms])
    )
    if total_jobs == 0:
        summarize_paper_benchmark(results_dir, summary_algos, ref_algo=primary_algo)
        return

    lock = threading.RLock()
    stopping = False
    own_active: Dict[int, List[Tuple[subprocess.Popen, BenchJob, float, Path]]] = {g: [] for g in ALLOWED_GPUS}
    pending_vram_mb: Dict[int, Tuple[int, float]] = {g: (0, 0.0) for g in ALLOWED_GPUS}
    retry_counts: Dict[BenchJob, int] = {}
    done_cnt = 0
    t_daemon0 = time.perf_counter()

    def _on_sigterm(signum: int, frame: object) -> None:
        nonlocal stopping
        if stopping:
            return
        stopping = True
        with lock:
            for g in ALLOWED_GPUS:
                for proc, _, _, _ in own_active[g]:
                    try:
                        proc.terminate()  # Graceful SIGTERM ONLY — NEVER SIGKILL MPS clients!
                    except Exception:
                        pass

    signal.signal(signal.SIGTERM, _on_sigterm)

    rr_gid = 0
    while not stopping:
        # 1. Reap finished child processes (verify output JSON exists & retry transient failures once!)
        just_finished = 0
        with lock:
            for g in ALLOWED_GPUS:
                still_live = []
                for proc, jb, t0_j, lf_p in own_active[g]:
                    rc = proc.poll()
                    if rc is None:
                        still_live.append((proc, jb, t0_j, lf_p))
                    else:
                        just_finished += 1
                        dur = round(time.perf_counter() - t0_j, 1)
                        out_f = jb.results_dir / jb.algo / f"{jb.task}_seed{jb.seed}.json"
                        has_valid_out = is_job_cached(jb)
                        sc_s = ""
                        if has_valid_out and out_f.exists():
                            done_cnt += 1
                            st = "ok" if rc == 0 else f"ok_rc{rc}"
                            try:
                                d = json.loads(out_f.read_text())
                                succ = float(d.get("final_success_rate", -1.0))
                                ss = f" succ={succ*100:5.1f}%" if succ >= 0.0 else ""
                                sc_s = f" IQM={float(d.get('final_iqm_return', 0.0)):7.1f}{ss}"
                            except Exception:
                                pass
                        else:
                            st = "no_out" if rc == 0 else f"err_{rc}"
                            prev_r = retry_counts.get(jb, 0)
                            if (not stopping) and prev_r < 1:
                                retry_counts[jb] = prev_r + 1
                                (heavy_q if jb.is_heavy else light_q).append(jb)
                                sc_s = " [re-queued retry 1/1]"
                            else:
                                done_cnt += 1
                                sc_s = " [FAILED - no valid JSON]"
                        _dlog(
                            f"[{done_cnt:4d}/{total_jobs}] {st:6s} gpu={g} T{jb.tier} {jb.algo:24s} | "
                            f"{jb.task:28s} s{jb.seed} ({jb.horizon_mode}){sc_s} ({dur:6.1f}s)"
                        )
                own_active[g] = still_live

        if just_finished > 0 and (done_cnt % 10 == 0 or (not heavy_q and not light_q)):
            try:
                summarize_paper_benchmark(results_dir, summary_algos, ref_algo=primary_algo)
            except Exception as e:
                _dlog(f"[Summary Warning] {e}")

        with lock:
            any_own_live = any(len(own_active[g]) > 0 for g in ALLOWED_GPUS)
            if not heavy_q and not light_q and not any_own_live:
                break

        # 2. Query GPUs 0..3 VRAM and live external (Wave 8/9) workers, then pack available headroom!
        try:
            gpu_info = query_gpus_0_to_3()
            ext_counts = count_external_workers_per_gpu(gpu_info)
        except Exception as e:
            print(f"[GPU Query Warning] {e}", flush=True)
            time.sleep(10.0)
            continue

        launched_any = False
        now_t = time.perf_counter()
        for off in range(len(ALLOWED_GPUS)):
            g = ALLOWED_GPUS[(rr_gid + off) % len(ALLOWED_GPUS)]
            uuid_g, used_mb, free_mb = gpu_info[g]
            pend_mb, pend_until = pending_vram_mb[g]
            eff_free_mb = free_mb - (pend_mb if now_t < pend_until else 0)

            ext_tot, ext_hvy = ext_counts[g]
            own_tot = len(own_active[g])
            own_hvy = sum(1 for _, jb, _, _ in own_active[g] if jb.is_heavy)
            tot_procs = ext_tot + own_tot
            tot_hvy = ext_hvy + own_hvy

            eff_max_procs = (max_procs_per_gpu + 2) if used_mb < 46_000 else max_procs_per_gpu
            eff_max_heavy = (max_heavy_per_gpu + 1) if used_mb < 46_000 else max_heavy_per_gpu
            if tot_procs >= eff_max_procs or eff_free_mb < 6_000:
                continue

            picked: Optional[BenchJob] = None
            # Prefer filling up to `eff_max_heavy` heavy jobs first when sufficient VRAM is free!
            if heavy_q and tot_hvy < eff_max_heavy:
                idx_h = 0
                while idx_h < min(len(heavy_q), 96):
                    cand = heavy_q[idx_h]
                    if is_job_cached(cand):
                        heavy_q.pop(idx_h)
                        continue
                    if is_job_locked(cand):
                        idx_h += 1
                        continue
                    if eff_free_mb >= cand.need_mb:
                        picked = heavy_q.pop(idx_h)
                        break
                    idx_h += 1

            # Co-pack light v10_unified / external baseline / ablation jobs into remaining 6-25 GiB headroom!
            if picked is None and light_q:
                idx_l = 0
                while idx_l < min(len(light_q), 96):
                    cand = light_q[idx_l]
                    if is_job_cached(cand):
                        light_q.pop(idx_l)
                        continue
                    if is_job_locked(cand):
                        idx_l += 1
                        continue
                    if eff_free_mb >= cand.need_mb:
                        picked = light_q.pop(idx_l)
                        break
                    idx_l += 1

            if picked is None:
                continue

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = uuid_g
            if g in mps_dirs:
                env["CUDA_MPS_PIPE_DIRECTORY"] = mps_dirs[g][0]
                env["CUDA_MPS_LOG_DIRECTORY"] = mps_dirs[g][1]
            env["MUJOCO_GL"] = "egl"
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
            env["PYTHONPATH"] = str(ROOT)

            py_bin = str(ROOT / ".venv_hb/bin/python") if picked.task.startswith("hb_") else str(ROOT / ".venv_ext/bin/python")
            cmd = [
                py_bin,
                "-m",
                "src.eval.paper_benchmark",
                "--mode",
                "worker",
                "--algo",
                picked.algo,
                "--task",
                picked.task,
                "--seed",
                str(picked.seed),
                "--horizon-mode",
                picked.horizon_mode,
                "--results-dir",
                str(picked.results_dir),
            ]
            if picked.budget_override is not None:
                cmd.extend(["--budget-override", str(picked.budget_override)])
            if picked.eval_interval_override is not None:
                cmd.extend(["--eval-interval-override", str(picked.eval_interval_override)])
            tag_h = f"__{picked.horizon_mode}" if picked.horizon_mode != "paper" else ""
            if picked.budget_override is not None:
                tag_h += f"__b{picked.budget_override // 1000}k"
            lf_path = log_dir / f"{picked.algo}__{picked.task}__s{picked.seed}{tag_h}.log"
            f_log = open(lf_path, "w")
            proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=f_log, stderr=subprocess.STDOUT)
            f_log.close()

            with lock:
                own_active[g].append((proc, picked, time.perf_counter(), lf_path))
                prev_p = pend_mb if now_t < pend_until else 0
                pending_vram_mb[g] = (prev_p + picked.need_mb, time.perf_counter() + 28.0)
            _dlog(
                f"[Spawn GPU {g}] T{picked.tier} {picked.algo:24s} | {picked.task:28s} s{picked.seed} "
                f"({picked.horizon_mode}, need={picked.need_mb}M, used={used_mb}M, eff_free={eff_free_mb}M, pid={proc.pid})"
            )
            rr_gid = (g + 1) % len(ALLOWED_GPUS)
            launched_any = True

        time.sleep(3.0 if launched_any else 10.0)

    if stopping:
        for g in ALLOWED_GPUS:
            for proc, _, _, _ in own_active[g]:
                try:
                    proc.wait(timeout=35.0)
                except Exception:
                    pass
    else:
        summarize_paper_benchmark(results_dir, summary_algos, ref_algo=primary_algo)
        _dlog(f"[Paper Daemon ({primary_algo})] ALL {total_jobs} jobs completed in {time.perf_counter() - t_daemon0:.1f}s!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=str, default=str(PAPER_RESULTS_ROOT))
    ap.add_argument("--log-dir", type=str, default=str(ROOT / "logs" / "paper_v10_benchmark"))
    ap.add_argument("--primary-algo", type=str, default="v12_unified")
    ap.add_argument(
        "--phase",
        type=str,
        default="wave1_v12_attribution",
        choices=["wave1_v12_attribution", "v11_1seed_then_v12", "v11_then_simplify", "full_publication"],
    )
    ap.add_argument("--max-procs-per-gpu", type=int, default=5)
    ap.add_argument("--max-heavy-per-gpu", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        q = build_phased_publication_queue(Path(args.results_dir), primary_algo=args.primary_algo, phase=args.phase)
        by_t: Dict[int, int] = {}
        for jb in q:
            by_t[jb.tier] = by_t.get(jb.tier, 0) + 1
        print(
            f"Dry-run queue ({args.primary_algo}, phase={args.phase}): total={len(q)} "
            f"(heavy={sum(j.is_heavy for j in q)}, light={sum(not j.is_heavy for j in q)}), by_tier={by_t}"
        )
    else:
        run_daemon(
            Path(args.results_dir),
            Path(args.log_dir),
            max_procs_per_gpu=args.max_procs_per_gpu,
            max_heavy_per_gpu=args.max_heavy_per_gpu,
            primary_algo=args.primary_algo,
            phase=args.phase,
        )
