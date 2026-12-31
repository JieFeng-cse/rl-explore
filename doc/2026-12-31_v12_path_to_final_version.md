# What will lead to the final version: an outlook from the results so far

Date: 2026-12-31

Status: opinion based on existing results, not a measured conclusion. No new run was made for this document. The evidence is in [2026-12-31_v12_performance_drop_diagnosis.md](./2026-12-31_v12_performance_drop_diagnosis.md) and [2026-12-31_v12_attribution_plan_audit.md](./2026-12-31_v12_attribution_plan_audit.md).

## 1. The view in one paragraph

The final version is most likely version 12's skeleton (`v12_unified`, `src/clean_rl/v12_minimal.py`) with two to four parts repaired and one or two more deleted. It is not a new design and not a return to version 11 (`v11_unified`). Two runs decide how close this is. The main risk is the method of working, not a missing idea.

## 2. Why it looks close

1. Version 12 matches or beats version 11 on most tasks with far less machinery. Examples: `dmc_cartpole_sparse` 785 to 799 on all three seeds against 345 to 751, `dmc_dog_trot` 784 against 480, Gymnasium `humanoid` 8864 and 8461 against 9012, and the solved manipulation tasks unchanged. So the single optimizer, the fixed averaging rate of 0.005 and the passive evaluation average can stay.
2. The drops concentrate in four tasks: `dmc_humanoid_walk` (875 to 3), `dmc_humanoid_run` (428 to 2), `ms3_allegro_rotate_cube` (173 to 6) and `dmc_acrobot_swingup` (about 390 to about 150). Two more, `hopper_delayed50` and `mw_peg_insert`, became less reliable but are not established at 3 seeds.
3. One cause is already identified. On Allegro the number that divides the actor's value signal went from 15 in version 11 to 1301 in version 12, and the actor's steps shrank to about one ninth of normal size.
4. Two parts look removable:
   - The extra pull on the actor was inactive in version 12 (mean weight 0 to 0.003) and removing it changed nothing beyond seed noise.
   - With probes off, `mw_peg_insert` was solved on three of three seeds against one of three with probes on.

## 3. What the final version is expected to contain beyond version 12

| Part | Expectation | Confidence | What it rests on |
|---|---|---|---|
| Divisor of the actor's value signal | A measure of how much value differs across actions, built from values the code already computes | High that a change is needed, medium on the exact form | Allegro divisor 15 against 1301. The first form proposed in the diagnosis was shown to be flawed in the audit, so the form must be chosen from logged measurements. |
| Outlier clipping of the observation normaliser | Restored as in version 11, one number (8 standard deviations) | Medium | On Allegro the normaliser's standard deviation is inflated up to 18,268 times on three touch channels. It is not yet known whether this causes the failure or results from it. |
| Noise estimate `sigma_td` | The existing clip at 3 applied on both sides, no new number | Medium | The version 12 estimate is 3 to 52 times larger than version 11's on most tasks, which disables the pull gate and the probe guard. |
| Multi-step return | Left as it is, or one correction for noisy actions | Low | One stuck hopper seed in three. One-step return gives 2618, 3335, 3296 on hopper but lowers walker and sparse cartpole. |
| Extra pull on the actor | Deleted | Medium to high | Inactive, and no evidence it mattered in version 11, where its weight was also tiny. |
| Probes | Deleted, or fired only when the arm stalls | Medium | Peg insertion better without them. Meta-World assembly slightly better with them (success 0.75 and 0.31 with, 0, 0.19 and 0 without). |
| Ceiling of 0.25 on the entropy weight `alpha` | Worth a look | Low | In a simulation the ceiling binds even with a plain constant divisor. |

Net effect on the count of tuned numbers if all of this holds: about one added (the outlier clip), and the pull and probes together remove about 8.

## 4. The two runs that decide how close it is

Run 1: `dmc_humanoid_walk`, versions 11 and 12, 8 seeds each, stopped at 500 thousand steps, scored by how many seeds pass a return of 100.

| Outcome | Meaning |
|---|---|
| Version 11 takes off on most seeds, version 12 on none | The drop is real. Something version 11 has is needed to find the reward, and Run 2 says whether it is on the list. |
| Version 11 takes off on only some seeds | The largest drop is partly luck. There is less to fix than it looks, and humanoid walk needs many seeds in any later comparison. |
| Version 12 takes off on some seeds | The single version 12 seed was unlucky. Humanoid walk leaves the list of problems. |

Run 2: version 12 with every version 11 restoration switched on together (the divisor, the 50 and 50 noise mix with probes off, the actor learning rate and anchor, the live actor as collector, the outlier clip, the multi-step corrections, the entropy target), on humanoid walk, Allegro and acrobot, with sparse cartpole as the check that version 12's gain is kept.

| Outcome | Meaning |
|---|---|
| Recovers the three tasks and keeps sparse cartpole | The final version is inside this set. The rest is removing restorations one at a time until a task breaks. |
| Recovers some tasks | Those tasks are settled by pruning. The others have a cause outside the list. |
| Recovers none | The cause is something nobody has listed, such as the optimizer swap, the removed novelty score or the world model losses. This is the only outcome that makes the work long. |

## 5. What could prevent getting there

1. Method. Version 12 went wrong by changing 17 things at once with one seed on the hard tasks. The current plan's later steps begin to repeat this by designing replacements and stating target values before measuring. The remedy is one change per run, enough seeds (8 on humanoid walk, 5 on hopper, peg insertion and acrobot), and every change tested on both the tasks version 11 won and the tasks version 12 won.
2. Code state. The version 12 file was edited under the running benchmark without a check that scores are unchanged. Until it is committed and checked, old and new results cannot be compared with confidence.
3. Fitting to six tasks. A gate of six tasks used for every decision will shape the design to those six. A separate set of tasks, looked at only every few accepted changes, guards against this.

## 6. The open question that cannot be settled from existing results

Do `hopper_delayed50` and `walker2d_posonly` need different lengths of multi-step return? Hopper is better with one-step return and walker is better with the long return, but on three seeds each, with one stuck hopper seed carrying the result. If the conflict is real with more seeds, one adaptive rule has to come back, and this is the one place where a few tuned numbers may be unavoidable. If it is not real, the constant decay of 0.92 stays.

## 7. Expected sequence

1. Commit the code and confirm the old and new code give identical losses.
2. Run 1 and Run 2, plus the Allegro divisor and normaliser arms, with the candidate divisors logged passively in every run.
3. Prune the restorations that Run 2 shows are not needed, one at a time.
4. Choose the divisor from the logged measurements, and make the clip at 3 two-sided.
5. Delete the pull and the probes unless an active version shows a clear gain.
6. Settle the hopper and walker question with 5 seeds.
7. Run the full 40-task benchmark with 3 seeds once the candidate holds both the version 11 wins and the version 12 wins.

If Run 2 recovers the three tasks, steps 3 to 6 are a few rounds of short runs.
