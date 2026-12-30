# Learning continuous control from interaction

Status as of 30 December 2026.

The goal of this repository is one learning algorithm, with one group of settings, that learns any continuous control task from its own interaction. The current algorithm lives in `src/clean_rl` and is called CleanRL in the code and the documents (it is our own algorithm, not the public library of the same name). Its tenth version, the preset `v10_unified`, was frozen at commit `6a94005` and then run on tasks it had never been tried on. This page reports those results. An eleventh version, `v11_unified`, is training now and has no finished runs yet.

## The algorithm in short

The algorithm repeats four stages. It collects experience with exploration, records it with a mark on every exploratory action, learns a state, a value and a policy from the record, and deploys slowly changing copies of what it learned. It has four parts, each with one job.

| Part | Job | How version 10 does it |
|---|---|---|
| State | Hold everything the outcome depends on | An encoder reads the last 16 observations and actions and is trained only by predicting what happens next. The value and the policy read the state but cannot change it. |
| Value | Judge each action fairly | Two critics that predict a distribution of returns. The training target follows the recorded rewards only while the recording behaves like the current policy, and stops at marked exploratory actions. The critics get four updates for each policy update. |
| Policy | Follow the value | One actor that climbs the critics' estimate, blended with a three-step lookahead through the learned model. The evaluated policy is a running average of the trained one. |
| Exploration | Reach states the policy would not reach by itself | Noise that persists over several steps, plus short periods in which a few joints are held away from the policy's choice. A quarter of the collecting robots act without any exploration. |

Two conditions apply to all four parts. Each part needs enough updates, and what a part has learned must not be undone while the other parts keep changing. The full description with drawings is in [`doc/2026-12-29_robot_learning_technical_review.pdf`](doc/2026-12-29_robot_learning_technical_review.pdf).

## Version 10 benchmark

The benchmark has 35 tasks. 19 are development tasks that shaped the design. 16 are held-out tasks that no version of the algorithm had been run on before the settings were frozen. Every task uses the same settings. The tasks cover walking and running bodies (MuJoCo, the DeepMind Control Suite, HumanoidBench with a 61-joint humanoid), arm manipulation (Meta-World, ManiSkill3), dexterous hands (Adroit) and tasks with hidden velocities or rewards delayed by 20 to 50 steps.

55 runs of version 10 have finished, covering 24 of the 35 tasks (9 development, 15 held-out). The remaining 11 tasks have no finished version 10 run. Each run is scored on 16 test episodes without exploration.

![Final score of version 10 on each task](figures/version10_final_score_by_task.png)

*Final score per task on a common scale. The score is the success rate where the task reports one, return divided by 1,000 for DeepMind Control Suite tasks, and return scaled between a random policy and a fixed reference return otherwise.*

Scores on that common scale, taking the interquartile mean (the mean of the middle half) over all runs:

| Task group | Version 10 | SimBaV2 with history, the one baseline with results |
|---|---|---|
| 9 development tasks | 0.72 over 26 runs | 0.48 over 7 runs |
| 15 held-out tasks | 0.59 over 29 runs | 0.06 over 15 runs |
| All 24 tasks | 0.67 over 55 runs | 0.19 over 22 runs |

Version 10 reaches at least a quarter of the full score at some point in 82% of its 55 runs, and those runs end at 93% of their best score on average.

The baseline is SimBaV2, a published method, given the same 16-step history and persistent exploration noise. It has one seed per task, uses fewer parallel environments and a smaller batch than version 10, and its flat result on `adroit_hand_hammer` looks like a fault. Read the comparison as preliminary. The other four planned baselines (two forms of Proximal Policy Optimization, plain SimBaV2 and MR.Q) have no finished runs.

![Learning curves of version 10 on each task](figures/version10_learning_curves_by_task.png)

*Test score during training for every task with a finished version 10 run.*

Final test score of each run:

| Task | Group | Steps (millions) | Measure | Version 10, per seed | SimBaV2 with history, one seed |
|---|---|---|---|---|---|
| `dmc_cartpole_sparse` | development | 0.5 | return | 722 / 703 / 647 | 742 |
| `halfcheetah_latentphys` | development | 0.5 | return | 1,098 / 1,385 / 2,467 | 1,230 |
| `hopper_delayed50` | development | 0.5 | return | 1,726 / 2,725 / 2,941 | 379 |
| `humanoid` | development | 1 | return | 5,200 / 7,916 / 3,568 | 4,500 |
| `ms3_unitree_g1_place_apple` | development | 2 | success rate | 0.94 / 0.88 / 1.00 | not finished |
| `ms3_unitree_g1_transport_box` | development | 2 | success rate | 0.00 / 0.00 | not finished |
| `mw_drawer_open` | development | 0.5 | success rate | 1.00 / 1.00 / 1.00 | 1.00 |
| `mw_peg_insert` | development | 0.5 | success rate | 0.44 / 0.75 / 0.00 | 0.44 |
| `walker2d_posonly` | development | 0.5 | return | 3,208 / 3,172 / 4,221 | 1,488 |
| `hb_h1hand_walk` | held-out | 2 | return | 681 / 433 | 44 |
| `hb_h1hand_stair` | held-out | 2 | return | 56 / 183 | 48 |
| `hb_h1hand_balance_hard` | held-out | 2 | return | 146 | 58 |
| `hb_h1hand_door` | held-out | 2 | return | 341 | 14 |
| `ms3_lift_peg_upright` | held-out | 2 | success rate | 1.00 / 0.94 / 0.94 | 1.00 |
| `ms3_poke_cube` | held-out | 2 | success rate | 1.00 | 0.00 |
| `ms3_rotate_valve` | held-out | 2 | success rate | 0.00 | 0.31 |
| `adroit_hand_hammer` | held-out | 2 | success rate | 1.00 | 0.00 |
| `adroit_hand_relocate` | held-out | 2 | success rate | 0.31 | 0.00 |
| `dmc_dog_trot` | held-out | 2 | return | 668 | 173 |
| `dmc_acrobot_swingup` | held-out | 1 | return | 414 / 382 / 402 | 327 |
| `dmc_finger_turn_hard` | held-out | 0.5 | return | 955 / 978 / 981 | 0 |
| `mw_assembly` | held-out | 1 | success rate | 0.00 / 0.00 / 0.00 | 0.00 |
| `mw_pick_place` | held-out | 1 | success rate | 1.00 / 1.00 / 1.00 | 0.75 |
| `ant_posonly_delayed20` | held-out | 1 | return | 806 / 1,401 / 775 | 34 |

Where version 10 fails or the number needs care:

- `ms3_unitree_g1_transport_box`, `mw_assembly` and `ms3_rotate_valve` end at 0% success. Version 8 carried the box in 94% of test episodes in one run.
- `ant_posonly_delayed20` pays about 990 for doing nothing, so the version 10 returns of 806, 1,401 and 775 show little learning.
- `adroit_hand_relocate` succeeded at only two of its nine checkpoints (0.19 and 0.31), so the final 0.31 is not a stable result.
- `hb_h1hand_walk` was still climbing when its 2 million steps ended.

## What version 10 got wrong: it learns more slowly than version 8

Version 10 keeps a learned gait better than version 8, and it pays for that in learning speed on other tasks.

![Version 10 against version 8 on four tasks](figures/version10_versus_version8_learning_speed.png)

*Thick lines are the mean over seeds and thin lines are single seeds. Version 8 was run for 300 thousand steps and version 10 for 500 thousand.*

Mean over seeds at 300 thousand steps:

| Task | Measure | Version 8 | Version 10 |
|---|---|---|---|
| `mw_peg_insert` | success rate | 0.67 | 0.06 |
| `dmc_cartpole_sparse` | return | 826 (two seeds) | 653 |
| `halfcheetah_latentphys` | return | 1,784 | 1,255 |
| `walker2d_posonly` | return | 1,302 | 3,692 |

The evaluated policy is a running average of the trained policy. Versions 9 and 10 shrink the weight of new updates in that average over time so that a finished policy stays steady. That is what holds the walking gait. The fault is that the weight shrinks while the policy is still improving, and in these versions a small weight also slows the learning itself. The analysis is in [`doc/2026-12-30_v10_slowdown_ablations_and_fix.md`](doc/2026-12-30_v10_slowdown_ablations_and_fix.md).

## What is running now: version 11

Version 11 (`v11_unified`) changes three things and keeps one group of settings for all tasks.

1. The averaging weight shrinks only when the return of the robots that collect without exploration has stopped rising, and it recovers gradually instead of jumping back.
2. A small averaging weight no longer reduces how far each policy update moves. The actor learning rate goes from 1.0 to 1.5 times the base rate, and the encoder copy that the policy reads is no longer slowed.
3. The exploration periods no longer lower the value of the states they pass through, and the two pulls that move the policy toward actions that turned out better than expected are no longer blocked on tasks with several stages.

It is being run on all 35 tasks with seeds 0 to 2. The 16 held-out tasks are no longer unseen for version 11, because it was designed after looking at the version 10 results on them. After that, five reduced forms of version 11 test which pieces can be deleted without losing score. The plan is in [`doc/2026-12-30_v11_misses_and_simple_unified_plan.md`](doc/2026-12-30_v11_misses_and_simple_unified_plan.md).

## How to run

No plain `python` is installed. Use the environment `.venv_hb` for the HumanoidBench tasks, whose names start with `hb_`, and `.venv_ext` for everything else. Run from this folder.

One training run:

```bash
.venv_ext/bin/python -m src.eval.paper_benchmark --mode worker --algo v10_unified \
    --task walker2d_posonly --seed 0 --horizon-mode paper \
    --results-dir results/paper_v10_benchmark
```

The whole benchmark, queued over graphics cards 0 to 3:

```bash
.venv_ext/bin/python scripts/run_v10_paper_daemon.py --primary-algo v11_unified --phase v11_then_simplify \
    --results-dir results/paper_v10_benchmark --log-dir logs/paper_v10_benchmark
```

Redraw the figures on this page and print the per-task table:

```bash
.venv_ext/bin/python -m src.eval.make_version10_readme_figures
```

## Where things are

| Path | Content |
|---|---|
| `src/clean_rl/` | The algorithm: `trainer.py` (the update), `networks.py`, `buffer.py`, `optimizers.py`, `eval_actor.py` (the test-time policy), `config.py` (all settings) and `runner.py` (the named presets, including `v10_unified`, `v11_unified` and every ablation, which is a preset with one piece changed) |
| `src/baselines/` | Proximal Policy Optimization with and without history, SimBaV2 and MR.Q |
| `src/envs/suite.py`, `src/eval/protocol.py` | Task definitions and the fixed test procedure |
| `src/eval/paper_benchmark.py` | One benchmark run, the common score scale and the summary over runs |
| `scripts/run_v10_paper_daemon.py` | Queues benchmark runs over the graphics cards |
| `results/paper_v10_benchmark/` | One result file per run, with the test score at every checkpoint, and `paper_rliable_summary.json` |
| `results/clean_rl_wave1` to `clean_rl_wave9` | Results of versions 1 to 9 |
| `figures/` | Figures on this page (`version10_*.png`) and figures of the earlier work (`fig1` to `fig11`) |

## Documents

| Document | Content |
|---|---|
| [`doc/2026-12-29_robot_learning_technical_review.pdf`](doc/2026-12-29_robot_learning_technical_review.pdf) (also `.md`, `.html`) | The full account in 14 pages: the goal, each part, the version 10 results, the evidence for each part, how the parts work together, what is open |
| [`doc/2026-12-30_v10_freeze_and_paper_benchmark_protocol.md`](doc/2026-12-30_v10_freeze_and_paper_benchmark_protocol.md) | What was frozen, the 35 tasks and their step budgets, the five baselines, the ablation presets |
| [`doc/2026-12-30_v10_implementation_inventory.md`](doc/2026-12-30_v10_implementation_inventory.md) | Every mechanism in the version 10 code |
| [`doc/2026-12-30_v10_slowdown_ablations_and_fix.md`](doc/2026-12-30_v10_slowdown_ablations_and_fix.md) | Why version 10 learns slowly, and other faults found in the benchmark |
| [`doc/2026-12-30_v11_misses_and_simple_unified_plan.md`](doc/2026-12-30_v11_misses_and_simple_unified_plan.md) | Version 11 and the plan to reduce it to a minimal form |
| [`doc/archive/clean_rl_v1_to_v9/`](doc/archive/clean_rl_v1_to_v9/) (index in [`doc/archive/README.md`](doc/archive/README.md)) | Design notes and reviews for versions 1 to 9 |
| [`doc/archive/pre_clean_rl/SYSTEMATIC_SUMMARY_AND_DESIGN_REVIEW.md`](doc/archive/pre_clean_rl/SYSTEMATIC_SUMMARY_AND_DESIGN_REVIEW.md) | Review of all work before CleanRL |

## Earlier work (before 29 December 2026)

Before CleanRL the repository explored a family of methods named PMCC (precision-weighted multi-horizon causal control) in `src/paradigms/`. Its results and figures are kept in [`doc/archive/pre_clean_rl/REPORT.md`](doc/archive/pre_clean_rl/REPORT.md), [`doc/archive/pre_clean_rl/PMCC_DESIGN_DOC.md`](doc/archive/pre_clean_rl/PMCC_DESIGN_DOC.md), [`doc/archive/pre_clean_rl/DESIGN_EVOLUTION_AND_ABLATIONS.md`](doc/archive/pre_clean_rl/DESIGN_EVOLUTION_AND_ABLATIONS.md) and [`doc/archive/pre_clean_rl/RESEARCH_LOG.md`](doc/archive/pre_clean_rl/RESEARCH_LOG.md).
