# Version 11: review and concerns

Date: 2026-12-30

Scope: the preset `v11_unified` in `src/clean_rl/runner.py`, its plan in `doc/2026-12-30_v11_misses_and_simple_unified_plan.md`, and the job queue in `scripts/run_v10_paper_daemon.py`. This is a reading of the code and the documents. No experiment was run for it, and version 11 had no finished run when it was written.

Words used here:

- Averaging weight: the actor optimizer keeps a fast copy of the policy and an averaged copy. The averaged copy is the one that is evaluated. The averaging weight is how much of the fast copy is mixed into the averaged copy at each update.
- Cooling: letting the averaging weight shrink over time, so a finished policy stays steady.
- Leash: a pull of the fast copy back toward the averaged copy at every update.
- Clean workers: the quarter of the collecting robots that act without exploration. Their episode returns are the live return.
- Wave: one environment step on which at least one clean worker finishes an episode. The live return statistics are updated once per wave.

## 1. Summary

1. The direction of version 11 is right. Version 10 cooled the averaging weight while the policy was still improving, and a small weight slowed learning itself. Version 11 addresses both.
2. Version 11 changes twelve settings at once, which between them switch on about ten separate mechanisms. The slowdown document asked for single-change ablations first. They were not run, and the queue does not contain them. Whatever version 11 scores, the result cannot be assigned to a cause.
3. The change that stops cooling from slowing learning probably makes the new return signal much less important. That signal is the most complicated new piece. The preset that would test this, `v11_leash_scaled_to_weight`, exists and is not scheduled.
4. The new pieces carry more than twenty hand-set constants, chosen after looking at results on all 35 tasks, including the 16 that were held out for version 10.
5. The exploration changes answer a failure seen in two runs of a task whose earlier success rate was one seed in two.
6. Recommendation: let the full run continue, and start two single-change presets on six tasks now (section 4). It is 36 runs and about four hours of one graphics card.

## 2. What makes sense

| Change | Why it is sound |
|---|---|
| Cool only when the live return has stopped rising (`use_v11_return_cooling`) | Version 10 opened its gate on a sudden rise of the predicted value. On a steady climb that signal goes to zero, so the weight cooled during learning (0.0003 at 300 thousand steps on `mw_peg_insert`). The live return is the direct measure of whether learning has stopped. |
| Leash proportional to the averaging weight (`ns_sf_coupled_leash`, 0.15) | In version 10 the leash was a fixed 0.001, so the share of each policy step that survived was weight / (weight + 0.001): 0.80 at weight 0.004, 0.23 at 0.0003, 0.09 at 0.0001. With the leash at 0.15 times the weight, the share is 1 / 1.15 = 0.87 at every weight. Cooling then only smooths the evaluated copy. |
| A floor of 0.0004 on the weight (`ns_sf_c_min`) | The weight can no longer reach the 0.00015 seen at the end of version 10 runs. |
| Gradual recovery of the weight | In version 10 a late reopening took the weight from 0.0006 to 0.0039 in about ten updates. On `dmc_cartpole_sparse` seed 2 the action noise collapsed and return fell from 795 to 279. |
| Proximal penalty back to multiplier 1, perception copy no longer slowed | Both tied learning speed to the cooled weight, the same fault as the leash. |

## 3. Concerns

### 3.1 Too many changes at once

`v11_unified` differs from `v10_unified` in these settings:

| Setting | Version 10 | Version 11 | What it controls |
|---|---|---|---|
| `use_centered_live_ns_gate` | on | off | The version 10 gate on the predicted value |
| `use_v11_return_cooling` | off | on | Cooling driven by the live return, gradual recovery |
| `ns_sf_c_min` | 0 | 0.0004 | Floor of the averaging weight |
| `ns_sf_coupled_leash`, `ns_sf_dual_leash` | off, 0.001 | on, 0.15 | Leash proportional to the weight |
| `actor_lr_scale` | 1.0 | 1.5 | Actor learning rate (version 8 used 1.67) |
| `prox_dual_scale` | on (multiplier 5) | off (multiplier 1) | Strength of the proximal penalty |
| `ablate_no_perc_cocool` | off | on | Perception copy no longer slowed with the weight |
| `use_v11_saddle_and_probes` | off | on | New gates on the two pulls toward better-than-expected actions, a new cap inside exploration periods, a new escape rule for exploration |
| `probe_lam_neg` | 0.5 | 0 | Exploration periods no longer lower the value of the states they pass |
| `use_prop_probe_dims` | on | off | How many joints an exploration period holds, and how far from the policy |
| `init_rew_bias_gaussian` | off | on | Starting bias of the reward prediction head |

The slowdown document (`doc/2026-12-30_v10_slowdown_ablations_and_fix.md`, sections 4 and 7) says the cost of each brake in real training is not measured and lists nine single-change arms on `v10_unified` to measure it. None of them has run. Version 11 removes all the suspected brakes together and adds the exploration changes on top.

Consequences:

- If version 11 is faster than version 10, it is not known whether the leash, the learning rate, the proximal multiplier or the perception copy did it. The pieces that did nothing stay in the code, and the next step of the plan is to shorten the code.
- If version 11 is worse on some task, there is no way to tell which of the eleven rows caused it.
- The learning rate of 1.5 is a new value between version 10 (1.0) and version 8 (1.67), and no arm isolates it.

### 3.2 The arms in the queue do not separate the causes

The queue runs `v11_unified` on all 35 tasks with three seeds (105 runs) first. After that come three attribution arms:

| Scheduled arm | What it really contains | Tasks |
|---|---|---|
| `v11_cool_when_return_flat_and_leash_scaled` | Return cooling, the floor, the leash, and also the learning rate of 1.5, the proximal multiplier of 1 and the unslowed perception copy. It is `v11_unified` without the exploration changes. The name mentions two changes and the preset holds seven settings. | `mw_peg_insert`, `dmc_cartpole_sparse`, `walker2d_posonly`, `hopper_delayed50`, `ms3_unitree_g1_transport_box`, `mw_assembly` |
| `v11_fixed_sf` | `v11_unified` with cooling off | `walker2d_posonly`, `hopper_delayed50`, `humanoid`, `dmc_cartpole_sparse`, `mw_peg_insert` |
| `v11_no_saddle_unblock` | `v11_unified` with `use_v11_saddle_and_probes` off. `probe_lam_neg`, `use_prop_probe_dims` and `init_rew_bias_gaussian` stay at their version 11 values. | `mw_peg_insert`, `mw_assembly`, `ms3_unitree_g1_transport_box`, `ms3_unitree_g1_place_apple`, `dmc_cartpole_sparse` |

What is missing:

- `v11_cool_when_return_flat` (return cooling and the floor only) and `v11_leash_scaled_to_weight` (the leash only) are defined in `runner.py` and are not in the queue.
- The nine `v10_*` slowdown arms sit behind the baselines in the queue, which the slowdown document estimated at three to four days.
- `halfcheetah_latentphys`, one of the three tasks where the slowdown was measured, is in none of the three scheduled arms. `dmc_finger_turn_hard`, a guard task for late collapse, is in none either.
- No arm isolates `probe_lam_neg` or `use_prop_probe_dims`, the two exploration settings blamed for the box failure.

### 3.3 The leash change may make the return signal unnecessary

The return signal exists to decide when to cool. A wrong decision was costly in version 10 only because a small weight slowed learning. With the leash proportional to the weight, the proximal multiplier at 1 and the perception copy unslowed, a small weight no longer does that. Cooling too early then costs only some lag of the evaluated copy behind the fast copy, and the floor of 0.0004 bounds that lag.

If that reasoning holds, the simple schedule of version 10 with the new leash would recover the speed, and the return signal could be deleted. The return signal is the largest new piece (section 3.4). `v11_leash_scaled_to_weight` tests exactly this. It uses a leash of 0.25, which gives a surviving share of 1 / 1.25 = 0.80, against 0.87 in `v11_unified`.

One thing the leash-only arm does not cover is the late reopening collapse, because it keeps the version 10 gate. If it recovers speed and still collapses late on `dmc_cartpole_sparse` or `dmc_finger_turn_hard`, the next thing to try is removing the gate, not adding the return signal.

### 3.4 The return signal is complicated and rests on few data points

The rule in `src/clean_rl/trainer.py` (lines 2330 to 2400) keeps three running averages of the live return with time scales of 8, 24 and 96 thousand environment steps, a running variance with outliers clipped at three standard deviations, and the highest value the middle average has reached. From these it computes

    rise = min( clamp((z_slow − 1.35) / 1.50), clamp((z_fast − 0.85) / 1.25) ) × clamp(1 + z_peak / 0.75)

where `z_slow` compares the middle average with the slow one, `z_fast` compares the fastest average with the middle one, and `z_peak` compares the middle average with its own highest value. Each clamp is to the range 0 to 1. Cooling pauses in proportion to `rise`.

Constants in this rule alone: 8,000, 24,000, 96,000, the limits 0.05, 0.55, 0.02, 0.30, 0.004 on the averaging rates, 3.0, 0.05, 0.10 for the clipping, 0.025, 0.020, 0.08 for the noise floors, 1.35, 1.50, 0.85, 1.25, 0.75 for the thresholds, and a hold of two waves. That is about twenty numbers. The slowdown document proposed one threshold: `rise = clamp((z − 1.0) / 1.5)`.

Specific weaknesses:

1. Few data points on long episodes. The light tasks run 32 environments, so 8 are clean workers. With episodes of 1,000 steps that do not end early (`dmc_*` tasks), all 8 finish on the same step, so there is one wave every 32 thousand environment steps. A run of 500 thousand steps has about 15 waves, and a run of 1 million about 31. With 32 thousand steps between waves the averaging rates come out as 0.98, 0.55 and 0.28, so the fastest average is nearly the latest wave alone, and `z_fast` asks whether one mean of 8 episodes is above the recent average. The whole cooling decision on such a task rests on 15 to 31 numbers.
2. Evaluation of these same tasks is known to be noisy. The slowdown document records `humanoid` seed 0 swinging between 1,119 and 6,742 with unchanged weights because some episodes fall. Live returns of 8 workers have the same two-peaked spread. The variance estimate clips outliers at three standard deviations, which makes the estimated noise smaller than the real noise on such a task and the thresholds easier to cross by chance.
3. The highest value never comes down. `rise` is multiplied by a factor that is 0 whenever the middle average is more than 0.75 standard deviations below its own highest value. If a policy loses a skill and learns it again, `rise` stays 0 for the whole recovery, so the weight keeps cooling during a period of real learning. One lucky stretch early in training has the same effect until return passes it. The floor of 0.0004 limits the damage, and the leash change makes a small weight harmless, which is section 3.3 again.
4. Tasks with no reward before discovery. On `dmc_cartpole_sparse` the live return is exactly 0 until the pole is first balanced. `rise` is then 0 from the second wave on and the weight cools to the floor before anything is learned. Recovery has a half-life of about 173 updates once return rises, which is acceptable, but it means the signal does nothing useful on the task type where version 10 was slow.
5. The risk named in the slowdown document remains. `rise` must be exactly 0 on a flat but noisy return, or cooling never completes and the steadier gait on `walker2d_posonly` (3,692 at 300 thousand steps in version 10 against 1,302 in version 8) is lost. The two thresholds and the highest-value factor were added for this. Whether they achieve it is not shown by any run yet.

### 3.5 Constants chosen after seeing every task

Beyond the return signal, the exploration and pull changes add roughly ten more constants: 0.5, 0.008, 2.75 and a cap of 0.35 for the first pull, 24 and 8 for the second, 0.05 and 2 inside exploration periods, a tolerance of 2.5 and a count of 4 for the escape rule. Several are justified in the plan by a single task (`mw_assembly` seed 0, `dmc_cartpole_sparse`, `ms3_lift_peg_upright`).

All of these were set after reading version 10 results on all 35 tasks. The plan says so, and says the paper will state that version 11 came after the held-out results. That is honest, and it leaves the claim of generality without support: there is no longer any task that the settings were not shaped on. The more constants are fitted to named runs, the larger this problem. New held-out tasks are needed before version 11, or whatever replaces it, is frozen.

### 3.6 The exploration changes rest on thin evidence

The plan says that lowering the value along exploration periods (`probe_lam_neg` = 0.5) and centring the held joints on the policy (`use_prop_probe_dims`) broke the box-carrying task, which went from 94% success in version 8 to 0% in version 10.

- The version 8 figure is one run (seed 0). Version 10 has two finished runs (seeds 0 and 1), both at 0%.
- The slowdown document records that earlier versions solved this task in 12 of 24 runs, often on seed 2. Two failures in a row from a one-in-two task happen by chance about one time in four.
- Version 10 also had lower action noise than version 8 on this task (logarithm of the standard deviation −0.98 against −0.6 to −0.83) and all the brakes of section 3.1. Any of these could explain a slower discovery.
- No arm changes only the two exploration settings.

The same holds for `mw_assembly` (0% on three seeds in version 10). The escape rule and the looser gates were designed from seed 0 of that task. The task has never been solved by any version, so there is no evidence yet that exploration is what limits it.

### 3.7 Reading the result will be hard with three seeds

- Final scores of single runs move a lot between checkpoints (`humanoid` above, `adroit_hand_relocate` at 0.19 and 0.31 on two of nine checkpoints and 0 on the rest). A comparison of final checkpoints over three seeds will show differences that are noise.
- The acceptance table in section 5 of the slowdown document was written before any version 11 result and names fixed targets (for example `mw_peg_insert` success of at least 0.5 at 300 thousand steps on two of three seeds, `walker2d_posonly` mean return not below 3,300). It should be used as the pass or fail rule for version 11 as it stands, and compared at matched steps with the mean of the last three checkpoints where a final score is quoted.

## 4. Suggested runs

Start these now, next to the full run, into a separate results folder so they do not mix into the benchmark summary.

| Preset | What it changes on `v10_unified` | Question |
|---|---|---|
| `v11_leash_scaled_to_weight` | Leash proportional to the weight, nothing else | Does the leash alone recover the speed and keep the gait |
| `v11_cool_when_return_flat` | Return cooling and the floor, nothing else | What does the return signal add by itself |

Tasks, three seeds each (0, 1, 2), 500 thousand steps:

| Group | Tasks | Version 10 reference |
|---|---|---|
| Speed | `mw_peg_insert`, `dmc_cartpole_sparse`, `halfcheetah_latentphys` | 0.06 success, 653 return, 1,255 return at 300 thousand steps (version 8: 0.67, 826, 1,784) |
| Stability | `walker2d_posonly`, `hopper_delayed50`, `dmc_finger_turn_hard` | 3,692 return at 300 thousand steps, 2,464 final return, no drop above 15% at the last checkpoint |

That is 36 runs. One run takes about 80 minutes and at most 4 gigabytes of graphics memory, so twelve at a time finish in about four hours. The command is the worker command the daemon uses:

```bash
.venv_ext/bin/python -m src.eval.paper_benchmark --mode worker --algo v11_leash_scaled_to_weight \
    --task mw_peg_insert --seed 0 --horizon-mode paper \
    --results-dir results/version_11_single_change_arms
```

How to read them, together with `v11_unified` on the same six tasks:

| Outcome | Conclusion |
|---|---|
| The leash alone closes at least half of the gap to version 8 on two of the three speed tasks and holds the stability tasks | The return signal can be deleted before the code is shortened. Check late collapse next, by removing the version 10 gate. |
| The leash alone does not recover speed, and return cooling alone does | The cooling schedule itself is the brake and the return signal earns its place. Simplify it toward one threshold and test that. |
| Neither alone recovers speed and `v11_unified` does | The remaining brakes matter. Run `v10_actor_lr_scale_1p67`, `v10_no_prox_dual_scale` and `v10_no_perception_cocool` on the three speed tasks to find which. |
| `v11_unified` does not recover speed either | The cause is outside the actor optimizer. Look at perception and exploration with `v10_with_v8_actor`. |

For the exploration changes, add one arm that is `v11_cool_when_return_flat_and_leash_scaled` plus `probe_lam_neg=0.0` and `use_prop_probe_dims=False` only, on `ms3_unitree_g1_transport_box` with at least five seeds. With a one-in-two base rate, three seeds cannot show a difference.

## 5. What is verified and what is not

Verified from the code: the settings in section 3.1, the content and tasks of the scheduled arms, that the two single-change presets exist and are not queued, the return signal formula and its constants, the number of clean workers and the wave arithmetic for episodes of 1,000 steps that do not end early, and the surviving share of a policy step under both leashes.

Taken from the earlier documents without rechecking: the version 8, 9 and 10 scores, the 12 of 24 earlier successes on the box task, and the collapse on `dmc_cartpole_sparse` seed 2.

Not verified: every statement about what version 11 will do in training. Sections 3.3 and 3.4 are reasoning about the code, and section 4 exists to test them.
