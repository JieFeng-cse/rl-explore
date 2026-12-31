# Why version 12 dropped after the constants were cut: diagnosis

Date: 2026-12-31

Scope: `v12_unified` (`src/clean_rl/v12_minimal.py`) against `v11_unified` and `v10_unified` (`src/clean_rl/trainer.py`, `optimizers.py`), using the result files and saved checkpoints in `results/paper_v10_benchmark/`. Nothing was run on the graphics cards. Three investigators read the logs, checkpoints and code independently, and a fourth rechecked their claims and corrected the ones that went too far. Where the fourth disagreed, this document follows the fourth.

All scores are the final interquartile mean return of 16 evaluation episodes (the mean of the middle half of the episodes). Most cells have 1 to 3 seeds, so treat single-seed differences as weak.

## 1. Short version

1. The drop is real on four tasks and is not one problem. It has at least three separate causes, and only one of them is pinned down.
2. The cut did not do what it said. Version 12 still holds about 105 tuned numbers, not about 30, and at least 17 independent things changed at the same time, so the benchmark as run cannot say which change caused which drop.
3. The one pinned cause: the number that the actor's value signal is divided by. Version 11 used the smaller of two estimates, version 12 uses the larger. On the Allegro cube task it went from 15 to 1301, and the actor's steps shrank to about one ninth of their normal size.
4. That same old rule was removed for a reason: it becomes too small when most of the replay sits on a solved plateau. So the old rule and the new rule fail in opposite situations. Neither is right, which means the real issue is that both measure the wrong quantity.
5. The result is not surprising given how the cut was made. The lesson is about method: remove one thing at a time, and test each removal on the tasks where the old version succeeded, not only where it failed.

## 2. What actually dropped

| Task | Version 11 | Version 12 | Reading |
|---|---|---|---|
| `dmc_humanoid_walk` (1 seed each) | 875 | 3 | Never learned. Same as the plain baseline (3). |
| `dmc_humanoid_run` (1 seed each) | 428 | 2 | Never learned. |
| `ms3_allegro_rotate_cube` (1 seed each) | 173, 62% success | 6, 0% success | Learned not to drop the cube by 250 thousand steps, then flat to 2 million. |
| `dmc_acrobot_swingup` | 288, 392 (version 10: 414, 382, 402) | 132, 108, 226 | Learns from the start but about 3 times slower. Below the plain baseline's single seed (327). |
| `hopper_delayed50` | 3058, 3259, 2714 | 1254, 3068, 409 | One seed stuck near 380 from 100 thousand steps on, same level where the plain baseline sticks. |
| `mw_peg_insert` | 4603, 4578, 4651 | 4603, 1060, 2848 | Slow, not failed. Two seeds were still rising when the 500 thousand step budget ended. |
| `mw_drawer_open` | 4822 (1 seed) | 4827, 2665, 4765 | One seed flat at 2665. One event against one comparison seed, cannot be told from chance. |

Not a drop, although it looked like one:

- `walker2d_posonly`: every version swings by about 1500 between neighbouring evaluations, so the final number is mostly timing.
- `mw_assembly`: version 11 has 4687 and 3641, version 12 has 3660, 4646, 3775. Same outcome. Version 12 did not improve it.
- `dmc_finger_turn_hard` seed 2 (814 against about 970): still rising at the end.

Where version 12 is at least as good: `dmc_cartpole_sparse` (785 to 799 on all three seeds against 345 to 751), `dmc_dog_trot` (784 against 480), `adroit_hand_relocate`, `ms3_unitree_g1_place_apple`, and most solved manipulation tasks.

## 3. Finding one: the cut was much smaller than claimed, and many things changed at once

The design document says version 12 keeps about 30 numbers. The code says otherwise:

- `CleanRLv12Config` has 79 fields, about 68 of them algorithmic.
- About 40 more numbers are written directly in the code: the value mix 0.75 and 0.25, the rollout blend 0.35, 0.35 and 0.30, the clip at minus 3, six loss weights, the probe offsets 0.50 and 0.90, cooldowns, and so on.
- Total about 105. Ten configuration fields are not in the document's own ledger, among them `alpha_min`, `alpha_max`, `init_alpha` and `v_targ_smooth_scale`.
- The file is 1631 lines, not about 600.

Between version 11 and version 12 at least 17 independent things changed: the actor's optimizer and learning rate (4.5e-4 to 3e-4), removal of the cooling of the averaging rate, the policy that collects data, the target policy and the anchor weight (0.03 to 0.08), the evaluation average, the return scale, the residual scale, the saddle pull, how probes are triggered, the noise of idle probe workers, the drop guard, the multi-step return, the world model losses, the rollout disagreement term, the entropy target, the outlier clipping of the observation normaliser, and the minimum recent window.

Three of these are not mentioned in the design document at all:

- Outlier clipping in the observation normaliser (8 standard deviations, `trainer.py:191-200`) is gone (`v12_minimal.py:1410`).
- The minimum recent window of 384 steps per environment is gone (`v12_minimal.py:434`). With 256 environments, as on every ManiSkill task including Allegro, the recent window fell from 384 to 141 steps per environment.
- The ceiling of 0.85 on the trace standard deviation is gone (`v12_minimal.py:692`).

Only five runs with one part removed exist (evaluation average, probes, pull, model rollout, multi-step return), on 1 to 5 tasks each, and none on the three worst tasks.

No plain bug was found in the rewrite: signs, masks, role flags and first-update initialisation all match the design. Two latent items: resuming restores the networks but not the replay buffer (not triggered, no run was resumed), and the `4 * td_var` arm of the return scale at `v12_minimal.py:919` never binds on any task.

## 4. Finding two: the divisor of the actor's value signal (the one pinned cause)

What the code does. The actor loss has four terms: the value term, the entropy term, the anchor to the lagged policy, and the pull. Only the value term is divided by a scale.

- Version 11, `trainer.py:1313-1314`, no flag around it: divisor = the smaller of (95th minus 5th percentile of values) and (3 times a median-based spread).
- Version 12, `v12_minimal.py:919`, used at line 947: divisor = the larger of (the same percentile range, over the old-replay half of the batch) and (2 times `sigma_td`).

Because only one of four terms is divided, the optimizer's own normalisation cannot cancel it: a larger divisor makes the value term lose against the anchor, which was also raised from 0.03 to 0.08. There is a second effect: the optimizer adds 1e-5 to the running size of the gradient (`optimizers.py:124`), and in version 12 the gradient per weight falls below that 1e-5, so the steps themselves shrink.

Numbers recomputed from the saved checkpoints:

| Task | Divisor, version 11 | Divisor, version 12 | Actor step as a share of normal size, version 11 | Version 12 |
|---|---|---|---|---|
| `ms3_allegro_rotate_cube` | 15 | 1301 | 0.79 | 0.09 |
| `dmc_finger_turn_hard` | 0.27 to 0.39 | 79 to 100 | 0.90 | 0.18 |
| `mw_drawer_open` | 3 to 65 | 200 to 513 | | |
| `mw_peg_insert` | 71 to 178 | 229 to 993 | | |
| `dmc_cartpole_sparse` seed 2 | 2.2 | larger by 5 to 47 times | 0.61 | 0.11 |
| `dmc_acrobot_swingup` | 14 to 38 | 20 to 42 | 0.21 | 0.13 |
| `hopper_delayed50` | 383 to 492 | 154 to 381 | 0.56 | 0.53 |

On Allegro the story is complete. Random early play drops the cube and earns penalties near minus 1200 to minus 1800. Those stay in lifetime replay, so the percentile range stays near 1300 forever, while a good rotation differs from a bad one by a few units. The value signal is about 85 times weaker than in version 11, the actor gradient norm is 0.0035 against 0.187, and the entropy weight `alpha` falls to its floor of 0.0001 because nothing pushes the policy to narrow.

A visible symptom across the benchmark: `alpha` sits on its floor for more than 30% of checkpoints in 12 version 12 runs, against 1 run in version 11 and 2 in version 10.

Two limits on this finding:

- The same large divisor appears on tasks where version 12 does fine (`dmc_finger_turn_hard`, `mw_drawer_open` seed 0, `dmc_cartpole_sparse`). A slowed actor is harmless when the task is easy to finish and harmful when fine improvement is needed after a large early penalty.
- The divisor did not change on acrobot or hopper and is small on the humanoid tasks, so it does not explain those drops. Even for Allegro there is no run that changes the divisor alone.

Why the old rule cannot simply come back. The design document says the median-based spread collapsed on solved plateaus. The checkpoints confirm it: on `dmc_cartpole_sparse` the percentile range is 41 to 45 times the spread on seeds 1 and 2, giving a divisor near 2.2 and gradient spikes. The harm is smaller than the document says: seed 1 had the same collapse and held 751, and seed 2 held 700 to 733 for 250 thousand steps before one last evaluation of 345. So the old rule causes short dips, and one landed on the final evaluation.

The underlying issue: both rules measure how much value differs across states in the replay. The actor needs to know how much value differs across actions in one state. The spread across states is dominated by old penalties on Allegro and by a solved plateau on cartpole, and neither says anything about how much a better action is worth.

## 5. Finding three: the noise estimate grew, so the pull is switched off in practice

Version 12 estimates noise with a mean of squares that is clipped on one side only (`v12_minimal.py:798-806`). Version 11 used a median-based spread (`trainer.py:1300-1306`). The version 12 estimate is larger: 52 times on Allegro, 12 to 35 times on finger, 10 to 17 on cartpole, 3 to 10 on acrobot, 3 to 5 on peg insertion, about equal on drawer and hopper.

The pull opens only when the advantage exceeds 2.5 times this estimate (`v12_minimal.py:927-934`), so it almost never opens: its mean weight is 0 to 0.003 in version 12 against 0.002 to 0.015 before. This is why the run with the pull removed (`v12_no_bregman_pull`) looks the same as the full version 12 within seed noise.

Consequence: one of the four pillars of the version 12 design is not operating, and its test could not have shown anything. There is also no evidence that the pull mattered in version 11, where its weight was already tiny.

## 6. Finding four: probes and the multi-step return are now fixed, and each helps some tasks and hurts others

Probes. Version 11 fired probes only when the arm stalled and they took 0 to 1.3% of steps. Version 12 fires them on a fixed schedule and they sit at the schedule's ceiling of 5.3 to 5.8% of steps on every task, so the drop guard almost never refuses one. Idle probe workers also moved from low noise to full noise. On `mw_peg_insert`, 4 of 9 version 12 runs with probes on are slow, and 0 of 3 with probes off. That is suggestive, not proven. On tasks with 2 or more action dimensions the share of workers at full noise rose from 50% to 75%. On `dmc_acrobot_swingup`, with one action dimension, neither version has probe workers and the noise mix is the same (75% full noise), so probes and noise mix are ruled out there (corrected after the plan audit, `2026-12-31_v12_attribution_plan_audit.md`).

Multi-step return. Version 11 adjusted the trace decay between 0.90 and 0.965 by critic disagreement and corrected for noisy actions (`trainer.py:824-835`, `895-899`). Version 12 uses a constant 0.92 with no correction (`v12_minimal.py:692-704`).

| Task | Version 12 | One-step return (`v12_td1`) |
|---|---|---|
| `hopper_delayed50` | 1254, 3068, 409 | 2618, 3335, 3296 |
| `walker2d_posonly`, best over the run | 3826 to 5161 | never above 3134 |
| `dmc_cartpole_sparse` | 789, 799, 785 | 742, 289, 742 |

So the one-step return helps hopper and hurts walker and cartpole. Removing the 3-step model rollout also frees the stuck hopper seed (1927, 2540, 2424), so the multi-step return is not the only suspect there. This is partial support for the idea that some deleted rules were switching behaviour by situation and that one fixed number cannot serve every task. The evidence is three seeds.

## 7. What is still unexplained

DeepMind Control humanoid walk and run. Version 12 never finds the reward. Nothing is numerically wrong: the divisor is small (0.1 to 2.4), the gradient norm matches version 11 (0.03 to 0.06), and `alpha` is off its floor, so the Allegro mechanism is ruled out. Version 11 was just as flat until 150 thousand steps (walk) and 400 thousand steps (run) and then took off, on one seed each. Remaining candidates: the removed cooling of the averaging rate (version 11 had cooled to 0.0004 just before take-off, version 12 is fixed at 0.005), about 5 to 9 times more probe steps, the removed novelty score, or luck. The entropy target is ruled out by arithmetic: version 11's curve reaches its floor of minus 0.70 per dimension at about 10 action dimensions, so the 17-dimension Gymnasium humanoid, which works, and the 21-dimension DeepMind Control humanoid get the same change. The Gymnasium humanoid and `dmc_dog_trot` work because they pay reward from the first step, so nothing has to be discovered.

Acrobot. Version 12 trails from 50 thousand steps. The divisor is unchanged. Candidates: lower actor learning rate with a stronger anchor (weakened, since version 10 had an anchor at least as strong and scored 382 to 414), the uncorrected multi-step return.

`hb_h1hand_walk`. Version 12 reaches 51, but version 10 was also at 47 to 80 until 1.1 million steps before taking off, and version 11 collapsed to 83. Too early to blame anything.

## 8. Is it surprising

No, for three reasons.

1. Seventeen changes at once, with several per-situation rules replaced by one fixed number each, on a benchmark whose tasks differ by factors of thousands in reward scale and from 1 to 61 action dimensions.
2. The two replaced scale rules were designed from version 11's failures (cartpole, finger) and were never checked on version 11's successes (Allegro, acrobot, humanoid).
3. The runs with one part removed were done on easy and medium tasks only.

What is mildly surprising is how much survived: most solved manipulation tasks, dog, and Gymnasium humanoid are unchanged. So a large part of the 118 constants really was unnecessary. The cut was the right direction, done in a way that cannot say which removals were safe.

## 9. Takeaways

1. A constant that looks like a patch may be a small estimator of something the algorithm needs. The `min(range, 3 × spread)` rule was an attempt to measure how much a better action is worth. Deleting it without a replacement that measures the same thing just moves the failure to other tasks.
2. Counting constants is not the goal. Version 12 moved many numbers from the configuration into the code and reported the count as 30. The honest count is about 105.
3. A removal is only tested if it is tested where the removed part was working. Test on the old version's wins, not only on its losses.
4. One change per run. With 17 at once and 1 seed on the worst tasks, 137 finished runs still cannot attribute the three largest drops.
5. Check that a mechanism is operating before judging it. The pull was inactive, so its test was empty. A logged activity rate would have shown this on day one.
6. Report the average of the last three evaluations, not the last one. Walker and cartpole verdicts both turned on a single final evaluation.

## 10. How to solve it

Step 1, attribute before changing the design. On version 12 code, one change per run, on `ms3_allegro_rotate_cube`, `dmc_humanoid_walk` and `dmc_acrobot_swingup`:

| Run | Change | What it tests |
|---|---|---|
| A | Version 11 divisor at `v12_minimal.py:919` | Finding two. Prediction for Allegro: `alpha` leaves its floor and success returns. |
| B | Probes off | Fixed-schedule probes, mainly for humanoid and peg insertion. |
| C | Actor learning rate 4.5e-4 and anchor 0.03 | Acrobot. |
| D | One-step return | Hopper and acrobot. |
| E | Averaging rate 0.0005 | Humanoid only: the removed cooling. |

Also: version 11 with the version 12 divisor on Allegro and cartpole (the reverse direction), two more seeds of version 11 on `dmc_humanoid_walk` for 300 thousand steps to see whether its take-off is reliable, and resume `mw_peg_insert` seeds 1 and 2 to 750 thousand steps to confirm slow against failed. The humanoid and acrobot runs are short (300 thousand to 1 million steps).

Step 2, fix the divisor by measuring the right thing. Divide the value term by a running root mean square of (value at the sampled action minus value at the policy's centre action) in the same state, with the existing floor. This quantity is already computed near `v12_minimal.py:911`, so it adds no new number. It is small on a solved plateau only if actions truly no longer matter, and it ignores old penalties in replay. It is untested. Correction after the plan audit: this exact form is flawed. At a peak it cancels the policy's width and drives the policy to narrow to its lower limit, confirmed by simulation. See `2026-12-31_v12_attribution_plan_audit.md` Section 5 for the alternatives. Fallback with one number: keep the old spread but clamp it between one tenth of the percentile range and the full range. In both cases lower the optimizer's 1e-5 so that small gradients are not shrunk a second time.

Step 3, fix the noise estimate. Either return to the median-based spread or clip both sides, then confirm the pull's weight is back in the 0.002 to 0.015 range before testing whether the pull is worth keeping. If it still makes no difference once active, delete it.

Step 4, give probes and the trace decay a rule instead of a number, or drop them. Probes: fire only on a stall, as version 11 did, which is one condition. Trace decay: if run D shows the hopper and walker conflict is real with more seeds, restore the disagreement-based decay. If not, keep the constant.

Step 5, continue the cut one item at a time from version 11, each removal judged on a fixed small set that includes the hard cases (Allegro, DeepMind Control humanoid walk, acrobot, delayed hopper, cartpole sparse, peg insertion), with 3 seeds and the average of the last three evaluations.
