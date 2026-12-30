# CleanRL progress and independent checkpoint tests

29 December 2026, 15:39 UTC snapshot. The [123 full-budget results](runs.csv) cover six tasks. I used the final checkpoint and checked the transition count. I evaluated saved policies and ran small tests. I left training, the source code and original results alone.

**Keep `v2_td1_fast_proj` as the reference. Give `v3_lambda_unit` one controlled comparison against it.** The strongest new finding is that the same training recipe can open Door and stack cubes. The largest unresolved issue is reliability. Some policies acquire a skill and then lose it. Some never get started. Those require different interventions.

## What improved

I used the goal in the [one-step design](../2026-12-29_one_step_learner_design.md) and the comparisons in the [general learner plan](../2026-12-29_GENERAL_INTERACTION_LEARNER.md). The goal is one fixed learning procedure across tasks, trained from scratch for each task. No cross-task transfer has been tested here.

Scores below average the final interquartile mean (IQM) over three training seeds, with 16 evaluation episodes per seed. The last two columns report the fraction of episodes that achieved success at least once. A dash means the three-run comparison is unavailable. The older controls are context from the [archive](../2026-12-29_review_tests/all_runs.csv). Their adapters and training budgets per update differ.

| Configuration | Walker | Hopper | Sparse Cartpole | DMC Walk | Door | StackCube |
|---|---:|---:|---:|---:|---:|---:|
| Historical c11 | 3,533 | 1,570 | 752 | 333 | 100% (2 seeds) | 0% (2 seeds) |
| Historical v7 | 4,312 | 1,512 | 766 | 449 | 6.3% | 22.9% |
| td1 | 1,044 | 387 | 307 | 152 | — | — |
| td1_fast | 728 | 1,581 | 754 | 59 | — | — |
| pol_follow | 737 | 387 | 12 | 3 | — | — |
| td_retrace | 1,284 | 549 | 0 | 108 | — | — |
| v2_retrace | 2,029 | 1,635 | 561 | 253 | 4.2% | 87.5% |
| v2_retrace_opt | 2,009 | 771 | 432 | 389 | — | — |
| **v2_td1_fast_proj** | **1,345** | **1,600** | **696** | **468** | **100%** | **100% (2 seeds)** |
| v3_td1_fast | — | 1,083 | 783 | 326 | — | — |
| v3_lambda_fast | 2,755 | 1,443 | 700 | 301 | — | — |
| **v3_lambda_unit** | **2,797** | **2,266** | — | — | — | — |

- Door seed 2 had no deterministic successes through 1.25M. At 1.5M, 1.75M and 2M it scored 1/16, 10/16 and 16/16. An early stop would have changed the conclusion. StackCube seed 2 was unfinished at the cutoff.
- The cleanest rate test is td1 versus td1_fast. Increasing all updates fourfold helped Cartpole in all three paired seeds and Hopper in two. The faster Hopper seeds scored 155, 2,375 and 2,214. One step can work on these tasks. The cause of the earlier z6 failures remains unresolved.
- DMC Walk on v2 scored 656, 2 and 746. Seed 1 hovered around 2 throughout training. In contrast, Walker seed 0 on v3 reached 3,042 at 275k and fell to 218 at 300k. Seed 2 ended at 6,017. The mean hides both failure modes.
- On Walker the v3 advantage deserves follow-up. Its normalized area under the IQM curve exceeded v2 in all three pairs, averaging 1,792 versus 810. Both remain below the historical v7 final score on average. On Hopper the final ranking reverses over the last three evaluations, with v2 at 2,502 and v3 at 2,345. Their full-curve averages were 1,381 and 1,471. Keep the original final metric and report both diagnostics alongside it.

## Independent evaluation

I loaded the saved encoder, actor and running statistics, used the project environment wrappers and deterministic CPU actor, and ran the same 32 new episode seeds per policy, starting at 800,000 with stride 131. The [episode records](episodes.jsonl) include paths and checkpoint steps. The new episodes check sensitivity to evaluation conditions. They add no independent training seeds.

| Final v2 policies | Ever succeeded | Succeeded on last step |
|---|---:|---:|
| Door, seeds 0–2 | 96/96 | 93/96 |
| StackCube, seeds 0–1 | 62/64 | 62/64 |

### Apple moves partway and stays low

I measured the object position at every step in the two available best-so-far snapshots. These were interim policies. The training logs had reached 1.25M of 2M. The means below use 32 episodes per row.

| Policy | Grasp flag per 100 steps | Largest horizontal gain toward bowl | Peak lift while grasp flag on | Closest to bowl center | Closest to target 15 cm above bowl |
|---|---:|---:|---:|---:|---:|
| Seed 0, 1M | 96.6 | 22.8 cm | 3.5 cm | 17.4 cm | 22.2 cm |
| Seed 1, 750k | 85.8 | 24.7 cm | 3.7 cm | 15.5 cm | 20.9 cm |

None of 64 episodes reached the 5 cm placement radius or the 2.5 cm above-bowl reward region. The first bottleneck to investigate is lifting and completing transport. The grasp flag alone cannot distinguish a load-bearing grip from pushing or dragging. The maximum horizontal gain is measured over the whole episode. The [seed 1 training log](../../logs/clean_rl_wave3_apple/v2_td1_fast_proj__ms3_unitree_g1_place_apple__s1.log) reports 0.1% collector success at 500k. Capture those rare episodes and check the object path. A transient success can differ substantially from repeatable placement.

### Can the final policy still perform the skill?

I swapped components between the saved highest-IQM checkpoint and the final checkpoint **within each run**. Each cell is a fresh 32-episode IQM on the same seeds. Intermediate columns start with the final policy and restore just the named component. The earlier checkpoints were selected retrospectively on the original evaluation panel. These swaps diagnose sensitivity and cannot be used as benchmark scores.

| Task and run | Earlier complete | Final complete | Earlier actor | Earlier encoder | Earlier statistics |
|---|---:|---:|---:|---:|---:|
| Hopper v2 seed 0, 275k vs 300k | 2,609 | 1,191 | 2,604 | 1,320 | 1,938 |
| Hopper v2 seed 1, 275k vs 300k | 3,200 | 378 | 3,218 | 348 | 393 |
| Walker v3 seed 0, 225k vs 300k | 3,260 | 230 | 816 | 1,945 | 1,660 |
| Walker v2 seed 0, 175k vs 300k | 3,326 | 1,101 | 311 | 1,163 | 1,127 |

On Hopper v2 seed 1, all four combinations with the early actor score at least 3,012 and all four with the final actor score at most 393. Look first at what drives the actor update late in training. On Walker v3 seed 0, the final actor with the earlier encoder **and** earlier statistics scores 4,428. The earlier actor with the final encoder and statistics scores only 816. This implicates compatibility between the actor and its inputs. A blanket rollback would hurt other runs, as the last row shows. The swaps do not establish why training moved these components.

See the [two full factorial tests](swaps.jsonl) and [single-component tests across all distinct earlier and final pairs](panel.jsonl).

## Reproducing the checks

The [source manifest](reviewed_source.sha256) identifies the files reviewed. The checkout was based on bf7c0f5 with local changes. The training results contain configuration dictionaries but no exact source revision. Some earlier files lack fields added later. The manifest describes the review checkout only. The excluded binary checkpoints must be available locally to rerun policy tests. Apple best files can be overwritten while training continues, so compare checkpoint steps. Use only trusted local model files.

Run from the repository root with the project environment. The ManiSkill simulator requires a visible GPU here even for CPU evaluation. When I hid all devices, its scene setup crashed. The rerun with a visible GPU completed for both tasks.

```bash
export PYTHONPATH="$PWD" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=doc/2026-12-29_clean_rl_audit
python3 "$d/summarize.py" > /tmp/clean_current.csv
.venv_ext/bin/python "$d/checks.py"
for task in adroit_hand_door ms3_stack_cube ms3_unitree_g1_place_apple walker2d_posonly hopper_delayed50
do
    .venv_ext/bin/python "$d/recheck.py" "$task"
done
for task in walker2d_posonly hopper_delayed50
do
    .venv_ext/bin/python "$d/swap.py" "$task"
    for wave in 2 3
    do
        .venv_ext/bin/python "$d/swap_panel.py" "$task" "$wave"
    done
done
```

[Check output](checks.txt) covers the three existing CPU tests, an independent forward calculation of the lambda targets, an exploratory failure, the final grasp flag and a 402-call Door worker test. The grasp test reproduces a missing final-step flag. I did not launch GPU training. The counts in [runs.csv](runs.csv) separate actor updates from critic updates inferred from the saved multiplier. Its late IQM column includes every checkpoint from 75% through 100% of the budget. The last-three comparison in the text uses exactly the last three checkpoints instead.
