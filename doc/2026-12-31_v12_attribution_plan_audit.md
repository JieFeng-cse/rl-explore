# Audit of the step-by-step attribution and fix plan for version 12

Date: 2026-12-31

Audited document: [2026-12-31_v12_step_by_step_attribution_and_fix_plan.md](./2026-12-31_v12_step_by_step_attribution_and_fix_plan.md), which builds on [2026-12-31_v12_performance_drop_diagnosis.md](./2026-12-31_v12_performance_drop_diagnosis.md).

How it was audited: three independent reviewers, all read-only, nothing run on the graphics cards. One rechecked the factual claims of Section 2 against the saved checkpoints, code and result files. One judged the experiment design: coverage, seed counts, decision rules, cost, order. One re-derived the mathematics and judged each proposed fix, with a small simulation on the processor (`/tmp/claude-1006/s/901741352916/scratchpad/sim.py`, a temporary file).

## 1. Verdict

The direction is right: attribute before redesigning, test on wins and losses, check that a mechanism is active, delete what makes no difference. Do not launch it as written. Seven things need fixing first, in this order of importance:

1. Three seeds cannot separate the arms on the tasks that matter, and the largest drop (DeepMind Control humanoid walk) rests on one seed per version.
2. The version 12 code was edited under the running benchmark, uncommitted, with no check that scores are unchanged.
3. The stated run times are wrong by 10 to 17 times. Step 1 is about 340 process hours, roughly a week beside the running benchmark, not an afternoon.
4. Several arms are not single changes, and there is no arm with all restorations together.
5. The order is wrong: the noise estimate fix belongs in Step 1, because the probe arms depend on it.
6. Steps 2b, 3a, 4a and 4b design replacements and state target values before any measurement, and add about 6 tuned numbers. This repeats the mistake the diagnosis described.
7. The decision rules need judgment to apply, and the 6-task gate will reject harmless changes about half the time.

## 2. Fact check of the plan's Section 1 and Section 2

| Claim in the plan | Result | Evidence |
|---|---|---|
| Allegro observation normaliser standard deviation inflated 3,368, 18,268 and 943 times on dimensions 68 to 70, and 8.8 to 19.9 times on the cube channels | Numbers true | Reproduced exactly from the two `ms3_allegro_rotate_cube_seed0_final.pt` checkpoints. Version 11 has `rms_outlier_sigma=8.0` active (`trainer.py:191-200`). |
| Those inputs were "zeroed for the entire 2 million step run" | Not supported | Only final checkpoints exist, so the time of the spike is unknown. One reading near 1.6e8 at any moment gives this figure. |
| The inflation is a cause of the Allegro failure | Unproven | The cube channels may be inflated because the policy fails: the version 12 collector succeeds 1.4% of the time and the cube keeps falling, against 90% in version 11. Arm F tests it. Also 25 dimensions are inflated more than 5 times, including joint velocities, not only those listed. |
| `sigma_td` is 52 times larger on Allegro | True | 10.58 against 0.2016 in the checkpoints. |
| The cause is residuals of about +395 on 0.5% of transitions | No data, wrong arithmetic | No saved residuals exist. 0.5% at 395 gives a root mean square of 27.9, not 10.6. Treat as a guess. |
| The same `sigma_td` feeds the pull gate and the probe drop guard | True | `v12_minimal.py:1010`, `1463`, `1465`. |
| Probes pinned at 5.77% on every task with 2 or more action dimensions | Partly true | 5.3 to 5.9% on most tasks, 4.2 to 4.7% on five ManiSkill tasks. |
| Two older fixed-rate runs on humanoid walk took off only after 300 thousand steps | True | `v4_core_lambda` seed 0 and `v8_laprop_only` seed 0. But the other two `v4_core_lambda` seeds took off at 225 and 300 thousand, and version 12 is flat to 1 million, so lateness does not explain version 12. |
| A 1 million step humanoid walk run takes about 14 minutes; peg insertion to 750 thousand steps takes about 18 minutes | False | Measured: 194 to 239 minutes for humanoid walk; about 135 minutes for peg insertion at 750 thousand. |
| Version 12 collects data with the lagged actor, version 11 with the live one | True | `v12_minimal.py:1387`; `trainer.py:1943-1947`. |
| Before discovery, `alpha` is 0.016 in version 12 against 0.006 | True at 150 thousand steps only | By 300 thousand it is 0.0066 against 0.0048. |
| On acrobot both versions have no probe workers and the same noise mix | True | `trainer.py:1657-1717` and `v12_minimal.py:1150-1170` are identical for one action dimension. The diagnosis had this wrong and has been corrected. |
| Version 10 had a stiffer anchor than version 12 and still scored 382 to 414 on acrobot | Plausible | Version 10's anchor is 0.03 times a multiplier of 3 to 5, so 0.09 to 0.15 against 0.08. This weakens arm C before it runs. |
| Resume does not restore the replay buffer | True | `v12_minimal.py:1213-1245`. |
| The `ms3_push_t` fix leaves physics, observations and rewards alone | True | About 30 lines, not 15, touching only render materials. Uncommitted. |
| 96.4% retention after the peak | True but selective | It averages only runs that found the task. Version 12 finds the task in 66% of runs against 88% for version 11. |
| 19 mechanisms changed at once | Not reproducible | The diagnosis lists 17. No list of 19 exists. |
| `ms3_peg_insert_side` 100% | True, not a win | Version 11 is also 100%. |

## 3. State of the code

All ten presets, five switches and seven logged metrics in the plan already exist in the working tree, uncommitted, edited today between 17:49 and 17:52 (`runner.py:1016-1046`, `v12_minimal.py:157-164` and `1279-1327`; 197 lines changed in `v12_minimal.py`, 53 in `trainer.py`). None of the new runs has started.

Two consequences:

- The running benchmark scheduler launches each job from the working tree. Any `v12_unified` or `v11_unified` seed started after 17:52 runs the edited code, while all 67 finished `v12_unified` result files come from the old code. The only test compares configuration fields, not scores.
- The plan's rule 5 (no change to the evaluation protocol) has one slip: `src/eval/paper_benchmark.py` gained a `peg_750k` budget mode.

Fix: commit now. Run old commit 81b8ba0 and the new code on the processor, same seed, a few thousand steps, and require identical losses. If that cannot be exact, rerun `v12_unified` seed 0 on hopper, sparse cartpole and peg insertion and compare.

## 4. Experiment design

### 4.1 Three seeds are not enough

Spread between seeds of the average of the last three evaluations, and the gap that 3 against 3 seeds can detect four times out of five:

| Task | Spread, version 11 | Spread, version 12 | Gap needed | Gap seen, version 11 minus version 12 |
|---|---|---|---|---|
| `hopper_delayed50` | 279 | 1330 | 900 to 4000 | 1451 |
| `mw_peg_insert` | 28 | 1969 | about 3000 | 2276 |
| `dmc_acrobot_swingup` | 101 (2 seeds) | 74 | about 290 | 190 |
| `dmc_cartpole_sparse` | 76 | 21 | 70 to 250 | minus 97 |
| `walker2d_posonly` | 1127 | 745 | 2400 to 3500 | none |

So the hopper, peg insertion and acrobot drops are themselves not yet established at the usual standard. Hopper and peg insertion are two-outcome tasks (stuck or solved), where a mean misleads.

Humanoid walk is a yes-or-no event with one seed per version. Even 3 of 3 against 0 of 3 is weak evidence. With 10 arms on this task, if version 12 takes off by chance one time in five, each arm has about an even chance of showing at least one take-off, so some arm will appear to fix it by luck.

Fix:

- Before any arm, run `v11_unified` and `v12_unified` with 8 seeds each on `dmc_humanoid_walk`, stopped at 500 thousand steps. Score by the first step at which return exceeds 100, and count take-offs out of 8.
- Use 5 seeds on hopper, peg insertion and acrobot. Score by counts above a fixed line (hopper above 2000, peg insertion above 4000) and by steps to reach it.

### 4.2 Arms that are not single changes

| Arm | What it really changes |
|---|---|
| Run A and the reverse arm | The scale is swapped everywhere it is used, not only in the actor: critic disagreement scaling, model rollout and probe drop guard (`v12_minimal.py:954`, `995`, `1422`), and in version 11 also the trace decay and collector. Also the batch half, the starting value of the running average, and the noise term. |
| Run C | Learning rate and anchor together. Split in two. |
| Run G | Five things: control variate, adaptive decay, trace threshold and rate, standard deviation clamp, probe margin. |
| Run E | Also freezes the collector, as the plan itself says. Drop it, keep E2. |
| Run B2 | Two fields. Acceptable, but it is the clean test of the noise mix only together with B. |

Clean single changes: E2, F, F2, H.

### 4.3 No answer when two changes each break a task

If a task needs two restorations, every single arm comes back empty. If the cause is something no arm covers (the optimizer swap, the removed novelty score, the world model losses, the 0.85 trace ceiling), all 29 humanoid runs teach nothing.

Fix: add one arm with every restoration switched on (A, B2, C, E2, F, G, H) on humanoid walk, Allegro and acrobot. If it recovers the score, remove restorations one at a time. If it fails, the cause is outside the matrix and the single arms can be skipped. Add an arm with A and F together on Allegro, and reverse arms on version 11 for humanoid walk (fixed averaging rate, fixed-schedule probes).

### 4.4 Cost

Step 1 is 92 new runs, about 340 process hours. Measured wall times: humanoid walk at 1 million steps 194 to 239 minutes, Allegro 406 to 470 minutes, humanoid run 331 to 390, acrobot about 185, peg insertion at 500 thousand about 90. The scheduler allows 2 heavy jobs per card. That is about 1.5 days with the four cards free and about a week beside the benchmark, which has finished 140 of 1362 jobs. Humanoid walk and Allegro are 60% of the cost.

### 4.5 Order

Runs B and B2 measure probes while the drop guard is disabled by the inflated noise estimate. Once Step 3 repairs it, probe share should fall from 5.8% toward version 11's 0 to 1.3%, so the Step 4 decision to delete probes would rest on stale data. The epsilon change (Run 2a) is also an attribution arm.

Fix: add a noise estimate arm and an epsilon arm to Step 1. Design Step 2 only after Run A has reported.

### 4.6 Coverage gaps

- Humanoid walk: no arm for the novelty score, the optimizer, or real cooling. `v12_unified` seeds 1 and 2 are not listed.
- `dmc_humanoid_run`: one seed for three arms at 6 hours each on a yes-or-no task. Drop until walk is settled.
- `hb_h1hand_walk` and the 0.85 trace ceiling: absent.
- Acrobot: arm C is weakened by the version 10 anchor fact, and the noise mix is ruled out, so the remaining suspects are the multi-step return (arms D and G) and the divisor being swapped in other places than the actor. Arm G needs splitting to say anything.

### 4.7 Decision rules and the gate

"Matches", "clear gain" and "breaks" are not defined. If each of 6 tasks raises a false alarm one time in ten, a harmless change fails "all 6 tasks" 47% of the time, about 9 of 20 items. Small harms pass and add up. Five of the six gate tasks are version 11 wins, which pulls the design back toward version 11, and there is no held-out task, so the gate invites fitting to those six.

Fix, written down before the runs:

- A task fails if the solved count drops by 2 or more out of 5 seeds, or the late average falls by more than one standard deviation of the baseline.
- An item is rejected on 2 failing tasks, or on 1 that repeats on fresh seeds.
- Every 5 accepted items, confirm on a held-out set with fresh seeds: `dmc_dog_trot`, `dmc_finger_turn_hard`, `mw_drawer_open`, `adroit_hand_relocate`, `ms3_unitree_g1_place_apple`.
- Use the mean over the last 10% of steps instead of the last three evaluations, which span 25% of training on Allegro and 10% on humanoid.
- Log the live actor's score beside the averaged policy's, because arms that change actor speed (C, E2) shift the lag of the averaged one.

## 5. The proposed fixes

| Proposal | Judgment | New numbers |
|---|---|---|
| Section 2.2: the argument against dividing by the root mean square of value at the sampled action minus value at the centre action | Correct | 0 |
| Step 2b: divisor from the critic's slope at a fixed radius of 0.20 | Works in simulation, with conditions. Premature. | 2, plus one critic pass |
| Step 2a: optimizer epsilon 1e-5 to 1e-8 | Safe, not neutral | 0 |
| Step 3a: median absolute deviation for the noise estimate | Wrong first choice | 0 |
| Step 3a, bracketed alternative: two-sided clipped root mean square | Better | 0 if it reuses the existing 3 |
| Step 4a: stall condition for probes | Acceptable, mislabelled | 2 |
| Step 4b: Gaussian trace cut | Flawed | net 0, not a reduction |
| Step 4b: signal-to-noise decay | Fragile | 2 |

Details.

The trap argument is right, and it corrects the diagnosis. The diagnosis proposed dividing by the size of the value difference between the sampled and the centre action. Re-derived from `v12_minimal.py:976-1029`: at a peak the push to narrow the policy is at least (0.866 minus `alpha`) divided by the action dimension, and `alpha` is capped at 0.25, so the policy always narrows. Simulation: the log standard deviation runs to its lower limit of minus 5 with `alpha` stuck at 0.25, in 1, 6 and 20 dimensions. Two refinements: it stops at the floor, so "without limit" is too strong, and the 0.25 ceiling on `alpha` is half of the problem. The ceiling also binds with a plain constant divisor of 15, so it deserves its own look.

The fixed-radius slope divisor. In simulation it holds the policy width on target with `alpha` inside its limits. Conditions the plan does not mention:

- In 20 dimensions the probe step has length about 0.9, far from where the critic has data, so on a flat stretch the measurement is critic error.
- It collapses to the floor when more than 90% of the batch is flat, against 50% for the old median rule. More robust, same kind of failure. Whether sparse cartpole is past 90% is unknown.
- Near the action limits it reads the slope too high and weakens a saturated policy.
- At a peak it grows with dimension to the power 1.5.
- The predicted values, 15 to 35 on Allegro and 12 to 15 on sparse cartpole, are not derived from anything. 15 is version 11's divisor, which is a different quantity.
- They cannot be checked offline: the checkpoints hold no replay states.

A simpler candidate with no new number: the root mean square of value at the replay action minus value at the centre action on the recent half of the batch. Both values are already computed and the critic is evaluated where it was trained. Best course: log all candidate divisors passively during Step 1 and choose from measurements.

Epsilon. Numerically safe: the update is clipped at 3.5 and the optimizer state is 32-bit. The stated rise of the step ratio to 0.97 to 0.99 is correct. But `opt_eps` is shared by the encoder, critic and actor optimizers (`v12_minimal.py:410`, `418`, `426`), so "alone" changes all three, and it roughly doubles the actor's step on tasks that were fine (hopper from 0.53 to about 1). It does nothing about the value term losing to the anchor. Apply it last, to the actor only, and only if the step ratio is still low after the divisor is fixed.

Noise estimate. The median version brings back version 11's collapse when more than half of the residuals are near zero. The pull gate then opens on critic noise and the anchor is switched off for those samples. A root mean square clipped at 3 on both sides collapses only when fewer than 11% of samples are informative, and it reuses the 3 already in the code. The three users should not share one number: the pull gate needs the noise of return targets, the drop guard compares two critic predictions that contain no return noise, and the third use never binds.

Probe stall condition. Two thresholds (0.15 and 8 steps) on top of the hold and cooldown ranges. Simpler than version 11's trigger, which had about 5, but not a "single condition".

Trace cut. It removes two numbers and adds the clamp limits 0.15 and 0.85, so "zero-constant" is not accurate. It is also not the standard correction for data from another policy, which multiplies by the smaller of 1 and the ratio of target to behaviour density. The proposed factor has no behaviour density, so perfectly on-policy data is cut to 0.61 of the decay, an effective decay of about 0.56 against 0.92 now. That shortens returns on walker and sparse cartpole, the tasks the plan says need long returns.

Overall, Steps 2b, 3a, 4a and 4b add about 6 tuned numbers and one critic pass, and state target values before measuring. The plan's rule 1 says to attribute before redesigning. Its later steps do not follow it.

## 6. Recommended changes to the plan

Before any run:

1. Commit the working tree and pass the code identity check of Section 3.
2. Correct the run times and the cost.
3. Write down the decision rules of Section 4.7.
4. Add passive logging of the candidate divisors and of both noise estimates to every run.

First wave, about 46 runs and 125 process hours, roughly 1 to 1.5 days:

| Runs | Task and budget | Purpose |
|---|---|---|
| `v11_unified` and `v12_unified`, 8 seeds each | `dmc_humanoid_walk`, 500 thousand steps | Is the take-off rate really different |
| All restorations together, 3 seeds | humanoid walk at 500 thousand, acrobot, Allegro at 1 million | Is the cause inside the matrix at all |
| Run A with 3 seeds; Run F, the noise estimate arm and the reverse arm with 1 seed each | Allegro at 1 million | The one pinned cause, and the normaliser |
| Arm C split in two, and B2, 3 seeds each | acrobot | Acrobot suspects |
| `v11_unified` and `v12_unified` seeds 3 and 4; Run B with 2 seeds | `hopper_delayed50` | Is the hopper drop real |

Allegro can stop at 1 million steps because version 11 was at 95 against 7 by then.

Deferred until the first wave reports: `dmc_humanoid_run`, arms E, F2 and H, arm G on walker, `ms3_push_t`, and every single arm on humanoid walk.

After the first wave:

1. Restore the outlier clip if arm F confirms it.
2. Make the existing clip at 3 two-sided.
3. Choose the divisor from the logged candidates, preferring one built from values already computed. Look at the 0.25 ceiling on `alpha`.
4. Delete the pull and the probes unless an active version shows a clear gain.
5. Leave the trace decay alone unless arms D and G force a change.
6. Touch epsilon last, on the actor only.
