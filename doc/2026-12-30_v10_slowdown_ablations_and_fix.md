# Version 10 slowdown: what was found, the ablations to run, and a fix

Date: 2026-12-30

Scope: the frozen preset `v10_unified` in `src/clean_rl/runner.py`, judged from the 52 finished runs in `results/paper_v10_benchmark/v10_unified`, the earlier presets `v8_opt_unified` and `v9_unified`, and three read-only audits (optimizer and gate code, result files and logs, ablation presets and the benchmark daemon). Nothing in the code or the running benchmark was changed.

Words used here:

- Averaging weight: `sf_c_t` in the result files. The actor optimizer keeps a fast copy of the policy and an averaged copy. The averaged copy is the one that is evaluated. The averaging weight is how much of the fast copy is mixed into the averaged copy at each update.
- Cooling: versions 9 and 10 let the averaging weight shrink over time (`use_ns_sf`). Version 8 held it at 0.005.
- Gate: `ns_sf_gate`, a number from 0 to 1. When it opens, the cooling is undone and the weight returns to 0.004.
- Leash: `ns_sf_dual_leash` = 0.001, a pull of the fast copy back toward the averaged copy at every update while the gate is closed. New in version 9.
- Return: the interquartile mean of 16 evaluation episodes.

## 1. Summary

1. Version 10 learns more slowly than version 8 on `mw_peg_insert`, `dmc_cartpole_sparse` and `halfcheetah_latentphys`, and the same pattern shows on most held-out tasks.
2. The cause is not one setting. The averaging weight cools while the policy is still improving, and in versions 9 and 10 a small weight slows learning itself, through the leash, a stronger proximal penalty and a slowed perception target.
3. The ablation arms already planned cannot separate these causes, and the two relevant ones are not scheduled on the slow tasks. Section 4 lists the arms to add.
4. The proposed fix has two parts: cool only when the live return has stopped rising, and stop the cooling from reducing learning speed. Section 5 gives the exact changes.
5. `v10_unified` is declared frozen and the held-out tasks have already been run with it. Any fix is a new preset, and those held-out tasks are no longer unseen for it.

## 2. Evidence for the slowdown

Per seed, compared at the same training step:

| Task | Measure | Version 8 | Version 9 | Version 10 | Version 10 at its longer budget |
|---|---|---|---|---|---|
| `mw_peg_insert` | success at 300 thousand steps | 0.81 / 0.50 / 0.69 | not run | 0.00 / 0.19 / 0.00 | 0.44 / 0.75 / 0.00 at 500 thousand |
| `dmc_cartpole_sparse` | return at 300 thousand steps | 835 / 818 | 829 (one seed) | 501 / 699 / 760 | 722 / 703 / 647 at 500 thousand |
| `halfcheetah_latentphys` | return at 300 thousand steps | 1237 / 1372 / 2742 | 1009 / 1321 / 1812 | 1006 / 1223 / 1536 | 1098 / 1385 / 2467 at 500 thousand |

The data-collecting policy is slow too, so this is not only a lag of the evaluated copy. On `mw_peg_insert` at 300 thousand steps its success is 0.09 / 0.03 / 0.03 in version 10 against 0.69 / 0.69 / 0.53 in version 8.

Held-out tasks, at the step where the averaging weight first falls below 0.0005 (return gained per 100 thousand steps before and after that step):

| Run | Step | Share of best return reached | Gain before | Gain after |
|---|---|---|---|---|
| `hb_h1hand_door` seed 0 | 200 thousand | 40% | 67 | 11 |
| `hb_h1hand_balance_hard` seed 0 | 200 thousand | 31% | 19 | 5 |
| `hb_h1hand_stair` seed 0 | 200 thousand | 43% | 16 | 1 |
| `dmc_dog_trot` seed 0 | 300 thousand | 46% | 101 | 21 |
| `hb_h1hand_walk` seed 0 | 100 thousand | 5% | 32 | 34 |

`hb_h1hand_walk` is still climbing at the end of its 2 million steps (296, 493, 681 at the last three checkpoints of seed 0). `dmc_cartpole_sparse` seed 1 sits at 698 to 703 from 225 to 500 thousand steps with the weight at 0.00023, below the 818 to 835 that version 8 reached.

Cooling does not hurt everywhere. `walker2d_posonly` and `humanoid` cool below 0.001 by 50 thousand steps and still beat version 8. At 300 thousand steps `walker2d_posonly` scores 4459 / 3834 / 2784 in version 10 against 1394 / 1638 / 874 in version 8. Any fix has to keep that.

## 3. Why it is slow

### 3.1 The weight cools whenever nothing jumps

With the gate closed, the weight follows 0.004 / (1 + t/250)^(2/3), where t counts actor updates (`src/clean_rl/optimizers.py` lines 471 to 480). That gives 0.00035 after 10 thousand updates and 0.00014 after 37,500 updates, which is 300 thousand environment steps. The observed 0.0003 to 0.0004 matches an average gate of about 0.001.

The gate opens on a sudden rise of the predicted value (`src/clean_rl/trainer.py` lines 1399 to 1409). Version 10 subtracts the slow average of that rise first. On a steady climb the slow average catches up within about 5,000 updates, so the signal goes to zero. A simulation of the exact statistics confirms it:

| Predicted value over time | Version 10 formula: average gate | Version 9 formula: average gate |
|---|---|---|
| Flat, then a steady climb from 60 to 400 over 40 thousand updates | 0.025, and 0 after update 20 thousand | 0.73 |
| Recorded `mw_peg_insert` seed 0 | 0.038 | 0.78 |
| Recorded `dmc_cartpole_sparse` seed 0 | 0.012 | 0.32 |
| Recorded `halfcheetah_latentphys` seed 0 | 0.041 | 0.10 |
| Plateau at 100, then a jump of 20% | opens for about 1,000 updates | the same |
| Plateau at 100, then a jump of 5% | never opens | never opens |

The live return is used only to close the gate when return falls (`trainer.py` line 2287). A rising return is never used to keep learning fast. That is the missing signal, because the predicted value alone cannot tell real improvement from the replay buffer filling with an already learned gait, which is the false alarm the version 10 change was written to remove.

### 3.2 A small weight slows learning, not only the averaged copy

Four mechanisms tie learning speed to the cooled weight or are slower than version 8 at all times:

| Mechanism | Version 8 | Version 10 | Effect |
|---|---|---|---|
| Leash (`optimizers.py` line 483) | none | 0.001 while the gate is closed | For a fixed gradient direction the policy moves at weight / (weight + 0.001) of the raw step: 0.80 at 0.004, 0.23 at 0.0003, 0.09 at 0.0001 |
| Actor learning rate (`actor_lr_scale`) | 1.67 | 1.0 | Every step is 0.6 times as large |
| Proximal penalty, which holds the fast copy near the averaged copy (`prox_dual_scale`, `trainer.py` lines 1422 to 1426) | multiplier 1 | multiplier 5 with the gate closed, 3 with it open | The pull back is stronger for the same push |
| Perception target update rate (`perc_tau` with the cooling applied to it, `trainer.py` lines 436 to 440) | fixed 0.005 | 0.75 times the averaging weight, 0.000225 at weight 0.0003 | The encoder that the collecting and evaluated policies act through lags by about 4,400 updates |

Leash and learning rate together put the evaluated policy at 0.48 of version 8 speed with the gate fully open, 0.14 at weight 0.0003 and 0.08 at 0.00015. This matches the result files: movement of the averaged policy per update (`actor_ema_rms_drift`) is 0.015 to 0.02 on `mw_peg_insert` in version 10 against 0.03 to 0.05 in version 8.

The speed figures are for a fixed gradient direction. How far they carry over to real training is what the ablations in section 4 measure.

Version 9 is already slower than version 8 on `halfcheetah_latentphys` (seed 0: 1009 against 1237 at 300 thousand steps, weight 0.0008), so the version 10 change to the gate is not the only cause.

### 3.3 Reopening late is harmful too

When the gate snaps open late, the weight jumps back to 0.004 and the action noise collapses:

- `dmc_cartpole_sparse` seed 2 at 475 thousand steps: gate 1.0, logarithm of the action standard deviation from -1.08 to -2.19, actor gradient norm from 0.046 to 0.368, evaluated return from 795 to 279, then 647 at the final checkpoint.
- `dmc_finger_turn_hard` seed 1 at 325 thousand steps shows the same signature without lasting damage.
- `ms3_lift_peg_upright` seed 1 has the gate stuck at 1.0 from 1 to 2 million steps on a solved task.

So a fix that simply holds the weight high, or reopens it fully, brings back instability. The fix must slow the cooling without a sudden reheat.

## 4. Ablations to run

### 4.1 Gaps in the current plan

- `v10_fixed_sf` is scheduled on `walker2d_posonly`, `hopper_delayed50`, `dmc_cartpole_sparse`, `humanoid` and `dmc_humanoid_walk` only. `v10_v9_uncentered_ns_sf` is scheduled on `hopper_delayed50`, `walker2d_posonly` and `humanoid` only. Neither reaches `mw_peg_insert` or `halfcheetah_latentphys`.
- `v10_fixed_sf` on `dmc_cartpole_sparse` waits behind about 513 baseline jobs, roughly 3 to 4 days.
- `v10_fixed_sf` is not version 8's actor. Turning cooling off also removes the leash and the perception slowing, and it leaves the lower learning rate, the multiplier of 5 and the 0.004 floor in place. A result from it cannot be attributed to one mechanism.
- No existing arm isolates the leash, the learning rate, the proximal multiplier or the perception slowing.

### 4.2 Arms

Each arm is `v10_unified` with the listed override and nothing else. The suggested preset names say what the arm changes.

| Suggested preset name | Override on `v10_unified` | Question it answers |
|---|---|---|
| `v8_opt_unified` (exists) | none, rerun on today's code at 500 thousand steps | Is the version 8 speed reproduced on the current code and budget |
| `v10_v9_uncentered_ns_sf` (exists) | `use_centered_live_ns_gate=False` | How much is due to the version 10 gate change alone |
| `v10_fixed_sf` (exists) | `use_ns_sf=False, use_centered_live_ns_gate=False` | How much is due to cooling with all its side effects |
| `v10_no_dual_leash` | `ns_sf_dual_leash=0.0` | Is the leash the main brake |
| `v10_no_prox_dual_scale` | `prox_dual_scale=False` | Is the proximal multiplier a brake |
| `v10_actor_lr_scale_1p67` | `actor_lr_scale=1.67` | Is the lower learning rate a brake |
| `v10_no_perception_cocool` | `ablate_no_perc_cocool=True` | Is the slowed perception target a brake |
| `v10_averaging_floor` | `ns_sf_c_min=0.0005` (weight stays above about 0.001) | Does a simple floor recover speed, and does it bring back late collapse |
| `v10_with_v8_actor` | `use_ns_sf=False, use_centered_live_ns_gate=False, actor_lr_scale=1.67, actor_ema_tau=0.005, prox_dual_scale=False, sf_collect_y=False` | Do the actor changes together explain the whole gap. If this arm is still slow, the cause is in perception or probing |

### 4.3 Tasks, seeds and order

Three seeds (0, 1, 2), 500 thousand steps, evaluation every 25 thousand steps.

| Group | Tasks | Purpose |
|---|---|---|
| Slowed | `mw_peg_insert`, `dmc_cartpole_sparse`, `halfcheetah_latentphys` | Measure the speed recovered |
| Guard | `walker2d_posonly`, `hopper_delayed50`, `dmc_finger_turn_hard` | Check that late stability, the reason cooling was added, is kept, and that reopening does not break the policy |

Run all nine arms on the slowed group first: 81 runs. One run takes 77 to 89 minutes and reserves at most 4 gigabytes of graphics memory, so with 12 running at once this is about 10 hours. Then run the guard group only for the arms that recovered speed.

The daemon has no queue file and no option to reorder. The jobs can be started by hand with the same worker command the daemon uses (`-m src.eval.paper_benchmark --mode worker --algo ... --task ... --seed ... --results-dir ...`). A file lock prevents duplicates, and new presets are picked up because each worker imports `runner.py` afresh. The results should go to a separate folder so they are not mixed into the paper summary.

### 4.4 How to read the results

Reference numbers at 300 thousand steps, mean over seeds:

| Task | Version 8 | Version 10 |
|---|---|---|
| `mw_peg_insert` success | 0.67 | 0.06 |
| `dmc_cartpole_sparse` return | 826 (two seeds) | 653 |
| `halfcheetah_latentphys` return | 1784 | 1255 |

- An arm counts as recovering speed if it closes at least half of the gap to version 8 on two of the three slowed tasks.
- If `v10_no_dual_leash` recovers speed by itself, the leash is the main brake and part B of the fix is the priority.
- If only `v10_v9_uncentered_ns_sf` or `v10_fixed_sf` recovers speed, the cooling signal is the main cause and part A is the priority.
- If no single arm recovers speed but `v10_with_v8_actor` does, the brakes add up and both parts are needed.
- If `v10_with_v8_actor` does not recover speed either, look next at the perception changes with `v10_no_slow_bounded_perc`.

## 5. Proposed fix

The principle: cooling exists to make the evaluated policy steady once learning has finished. It should start only when learning has stopped, and it should never reduce how fast the policy can learn.

### Part A. Cool only when the live return has stopped rising

`trainer.py` lines 2285 to 2289 already compute `z_dr`, the difference between the fast and slow averages of the live return of the workers that act without exploration probes, divided by its standard deviation. Today it is used only to close the gate when return falls.

1. Store `rise = clamp((z_dr - 1.0) / 1.5, 0, 1)` next to `live_ret_gate`, and save and restore it with the checkpoint (lines 1726 and 2374).
2. Pass `rise` to the optimizer and change the growth of the cooling counter at `optimizers.py` line 473 from `(1 - g) * ...` to `(1 - g) * (1 - rise) * ...`. Cooling then pauses while return is rising.
3. At line 472 use `e_decay = max(c_min, 0.08 * g, c_max * rise)`. A weight that cooled during an early plateau then recovers over about 1,000 updates once return starts to rise, instead of jumping back at once.

Why this is safe for `walker2d_posonly`: when the replay buffer fills with an already learned gait the live return is flat, so `rise` is 0 and cooling proceeds as in version 10. Because the reheat is slow, it avoids the noise collapse of section 3.3.

Risk: noise in the return could keep `rise` slightly above zero on a plateau. An average gate of only 0.01 is enough to stop cooling, so `rise` must be exactly 0 on a flat return. The threshold of 1.0 on `z_dr` has to be checked on the `walker2d_posonly` and `hopper_delayed50` plateaus.

### Part B. Cooling must not reduce learning speed

At `optimizers.py` line 483 replace the leash `eta_z0 * (1 - g_t)` with `min(eta_z0, 0.25 * c_t) * (1 - g_t)`. The speed factor then stays at 0.80 for any weight, and cooling only adds averaging.

Risk: the gap between the fast and averaged copies grows about 3.5 times at weight 0.0003, and limiting that gap is what the leash was added for. The guard tasks check this.

If the ablations show the proximal multiplier or the perception slowing to be brakes as well, apply the same rule to them: tie the proximal multiplier to the gate only, and give the perception target rate a floor.

### Candidate presets and acceptance

| Suggested preset name | Content |
|---|---|
| `v11_cool_when_return_flat` | Part A |
| `v11_leash_scaled_to_weight` | Part B |
| `v11_cool_when_return_flat_and_leash_scaled` | Parts A and B |

Each change sits behind a configuration flag that is off by default, so `v10_unified` stays bit for bit the same. Run the three presets on the six tasks of section 4.3 with three seeds.

A candidate is accepted when all of these hold:

| Check | Target | Version 10 today |
|---|---|---|
| `mw_peg_insert` success at 300 thousand steps | at least 0.5 on two of three seeds | 0.00 / 0.19 / 0.00 |
| `dmc_cartpole_sparse` return at 300 thousand steps | at least 800 on two of three seeds | 501 / 699 / 760 |
| `halfcheetah_latentphys` mean return at 300 thousand steps | at least 1700 | 1255 |
| `walker2d_posonly` mean return at 300 and at 500 thousand steps | not below 3300 and 3200 | 3692 and 3534 |
| `hopper_delayed50` mean final return | not below 2200 | 2464 |
| Drop from the previous checkpoint at the final checkpoint on `dmc_cartpole_sparse` and `dmc_finger_turn_hard` | under 15% on every seed | 19% on `dmc_cartpole_sparse` seed 2 |

After acceptance, the frozen benchmark has to be rerun for the new preset, and the 16 held-out tasks are no longer unseen for it. Either new held-out tasks are chosen, or the paper states that the fix was made after seeing the held-out results.

## 6. Other issues found

| Issue | Evidence | Suggested action |
|---|---|---|
| `ant_posonly_delayed20` rewards doing nothing | Zero actions score 998 / 989 / 994. Version 10 ends at 806 / 1401 / 775. The normalisation range is 0 to 4000 | Report against the do-nothing score, or replace the task |
| Evaluation with 16 episodes is two-peaked | `humanoid` seed 0 swings between 1119 and 6742 with unchanged weights, because some episodes fall. `adroit_hand_hammer` evaluates at 0.19 success while its collecting policy is at 0.85 | Use more evaluation episodes or report the mean of the last three checkpoints |
| `ms3_unitree_g1_transport_box` is 0 of 2 seeds | Earlier arms solved 12 of 24 seeds, often seed 2. The action noise is lower than in version 8 (logarithm of standard deviation -0.98 against -0.6 to -0.83) | Wait for seed 2 and include the task in the fix evaluation |
| `ms3_rotate_valve` return and success pull apart | Return rises from 56 to 104 while success goes from 0.31 at 1 million steps to 0 at 2 million | Inspect the reward against the success condition |
| `adroit_hand_relocate` final score looks lucky | Success by checkpoint: 0, 0.19, 0, 0, 0, 0.31. Critic gradient norm 4 to 6.6, the highest of any run | Report the mean of the last three checkpoints |
| The one baseline with results looks broken on some tasks | `simbav2_sac_m_hist16_ar1` is flat near -250 on `adroit_hand_hammer` with a predicted value of 5614, and crashed with not-a-number values on `ms3_allegro_rotate_cube` at step 250,048 | Debug before any comparison is reported |
| Baseline fairness | The baseline uses 16 / 32 / 64 parallel environments against 32 / 64 / 256, batch 512 against 1024, and an update ratio of 0.5 | State these in the paper or match them |
| Protocol document and presets disagree | `v10_no_slow_bounded_perc` changes five settings, the document lists four (`ablate_no_perc_cocool=True` is missing). `v10_adamw_polyak` also switches the encoder and critic optimizers | The two table rows were corrected in the protocol document on 2026-12-30. The heading still says 20 arms where the code has 21 presets |
| Daemon defects (`scripts/run_v10_paper_daemon.py`) | Failed runs count as done and are never retried. Output goes to a terminal only. A worker that exits cleanly without a result file is reported as fine. Ten of the 21 ablation arms are missing from the summary. Ablations on light tasks wait behind all baselines | Fix before the next restart |
| Collector return logged as 0 | Written when no collection episode ended in the interval (`trainer.py` line 1788) | Write an empty value instead |

## 7. What is verified and what is not

Verified from code or result files: the cooling formula and its constants, the weight values over time, the speed law for a fixed gradient direction, that the version 10 gate formula goes to zero on a steady climb, that the live return can only close the gate, the matched-step comparisons, the preset contents and the daemon queue order.

Not verified: how much each mechanism costs in real training, and whether the proposed fix works. No ablation or fix has been run. Section 4 exists to measure the first and section 5's acceptance table to decide the second.
