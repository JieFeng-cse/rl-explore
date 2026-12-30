# Review of the new code in `src/clean_rl` and what to change in it next

Date: 2026-12-29, second revision. Written after reading the five other documents in this folder, the new code in `src/clean_rl/`, and all 123 finished runs under `results/clean_rl_wave1`, `clean_rl_wave2`, `clean_rl_wave2_ms3` and `clean_rl_wave3` as of 15:40 UTC. Several runs were still going. They are marked. No project code was changed and no training was started for this review.

## 0. What changed in this revision

The first revision was mostly rule-keeping: more runs, one change at a time, more controls and comparison methods. On a second reading several of its points do not hold. This revision drops all comparison methods and reruns of old versions, and proposes direct changes to the current model.

| Topic | First revision | Now | Why |
|---|---|---|---|
| Long reward sums along recorded policy actions | A main line to revive | Shelved | Its case rested on the hopper's 50-step delay and on the cart and pole. One-step arms now score 1,600 on the hopper and 700 to 780 on the cart and pole. Only the walker still gains from multi-step sums |
| Why multi-step sums help the walker | Not explained | Hypothesis: they value the noisy policy that actually runs, and the length matters little | A reach of 3 to 5 steps already doubles the score. See section 5.1 |
| Humanoid walking "stuck runs" | Read as an early collapse of some runs | Every run sits at a score of 1 to 2 for at least 100,000 steps. Runs differ in when they take off | Checked in the stored curves for this revision. See section 5.3 |
| Finding which of four settings fixed the door | Step 3 of the plan | Dropped | 0 of 15 to 3 of 3 is not noise, and the answer would change no design choice. About 100 card-hours |
| Rerun old versions, add SimBaV2 with memory | Steps 4 and 9 | Dropped | Your decision: no added baselines, change the current model directly |
| "More updates do not help the walker" | Stated as a finding | Withdrawn | 1,044 against 728 with 3 runs each is inside the noise. I broke my own rule |
| Only training runs proposed | Yes | Measurements on saved policies come first | A saved policy exists for every run. Minutes instead of hours |

## 1. Summary

**Where the new code stands.** One arm, `v2_td1_fast_proj`, is the base to build on. It uses a one-step value target, opens the door in 3 of 3 runs, stacks the cube in 2 of 2 finished runs, and matches the old code on the cart and pole, the hopper and humanoid walking. It has two open weaknesses: the walker (1,345 against 4,312 for the old `v7`) and the apple (0% success).

**What the results say about the design.** The long argument about how far to sum rewards is mostly settled by the data: one step is enough on five of seven tasks once the value network gets enough updates. What remains are three narrower questions, each with a direct change to the current model:

| Open weakness | My reading | Direct change to try |
|---|---|---|
| Walker far below the old code | The one-step target values a policy without noise, on a task where a fall ends the episode | Sample the action in the value target (the switch `use_v_targ_stoch`), alone. Then a short model rollout under the policy inside the value target |
| Everything learns slowly in steps | The model and the policy still get 1 update per 8 steps | 1 update per 2 steps and 1 per step for all parts, now that weights are normalized |
| Humanoid walking takes off late or never within the budget | Returns of 1 to 2 are tiny against the floor of the policy scale | Lower or remove the floor (`scale_floor`), measured by the step of take-off |
| Apple: holds, never carries | Unknown whether the value network prefers carrying | First measure on a saved policy. Then either held motions in collection or a change of the policy update |

**How to judge.** Large effects need few runs. Use 3 runs to screen, and 10 runs only for the one or two arms that survive, on the eight standard tasks.

## 2. Words used

- **One-step value target**: the value of a state and action is learned from the reward plus the network's own estimate one step later.
- **Multi-step value target**: several stored rewards are summed first, then the estimate is added.
- **Score**: the project's test measure, the average reward of 16 test episodes after dropping the best and worst quarter.
- **Run**: one complete training from a fresh random start.
- **Arm**: one named group of settings in `ARM_PRESETS` in `src/clean_rl/runner.py`. Arm names are written as in that file.
- **Base arm**: `v2_td1_fast_proj`.

## 3. The results so far

Final score, averaged over 3 runs unless stated. Individual runs in brackets where the spread matters. Old numbers are from `2026-12-29_review_of_all_results_and_proposed_design.md`.

| Task | Old code | `td1` (one step, 1 update per 8 steps) | `td1_fast` (one step, 4 times the updates) | `v2_td1_fast_proj` (base arm) | `v2_retrace` (multi-step) | `v3_lambda_fast` / `v3_lambda_unit` (multi-step) |
|---|---|---|---|---|---|---|
| Door (`adroit_hand_door`), success | 0 of 15 runs solved from `v7` on | not run | not run | 3 of 3 solved | 0 of 3 solved | `v3_lambda_unit` started |
| Stack cube (`ms3_stack_cube`), success | 83% (`v18`), 0% (`c11`) | not run | not run | 100%, 100%, third run going | 94%, 81%, 88% | not run |
| Walker (`walker2d_posonly`) | 4,312 (`v7`) | 1,044 | 728 | 1,345 | 2,029 | 2,755 / 2,797 (218, 2,155, 6,017) |
| Hopper (`hopper_delayed50`) | 1,376 average | 387 | 1,581 | 1,600 | 1,635 | 1,443 / 2,266 |
| Cart and pole (`dmc_cartpole_sparse`) | 719 average | 307 | 754 | 696 | 561 | 700 / going |
| Humanoid walking (`dmc_humanoid_walk`) | 332 average | 152 | 59 | 468 (656, 2, 746) | 253 | 301 / going |
| Apple (`ms3_unitree_g1_place_apple`), success | 1 of 27 runs | not run | not run | 0% at 1,250,000 of 2,000,000 steps, 2 runs going | not run | not run |

One more arm matters below: `v3_td1_fast`, a one-step arm that samples the action in the value target and changes three other things. Its one finished walker run scored 2,087. Two more are going.

## 4. What the results establish

1. **Door and stack cube go together now.** The base arm solves both. On the door the collector succeeds in 90% to 100% of collection episodes at the end, and one run was at 75% test success by 250,000 steps.
2. **One-step learning was slow, not broken.** With the same code and four times the updates, the cart and pole rose from 307 to 754 and the hopper from 387 to 1,581. The hopper pays its reward every 50 steps, and one step is still enough.
3. **Multi-step sums overrate the door.** In `v2_retrace`, run 1, the predicted value reached 3,171 at 750,000 steps with 3% collection success. A solved run sits near 2,100.
4. **The apple is held and not carried.** The grasp flag is on for 76% to 93% of collection steps, the score is 20, and success is 0% in collection and in test.
5. **Only the walker still clearly prefers multi-step sums**, by about 1,400 points over the base arm, with a reach of only 3 to 5 steps.

## 5. Direct changes to the current model

Each change below is one setting or one small edit on top of the base arm. Nothing here has been run.

### 5.1 Walker: value the policy with its own noise

**The reading.** The base arm's target asks "what is this state worth if I act with the mean action from now on". The collector never acts that way: it adds noise that persists for up to 16 steps. On the walker a fall ends the episode, so a policy that is best without noise can sit close to falling with noise. A multi-step sum over stored noisy steps asks a different question, "what is this state worth under the behavior that actually runs", and that answer favors gaits that survive the noise.

Three facts fit this reading and do not fit "the walker needs long credit":

- The multi-step arms reach only 3 to 5 steps and already double the score.
- The earlier review's test C: showing the walker's speeds did not help the old one-step version, so missing information was not the cause.
- The one finished `v3_td1_fast` walker run, one step with a sampled action in the target, scored 2,087 against 1,345 for the base arm. One run, with three other changes, so it is a hint only.

If the reading is right, the door and the walker do not disagree about how far to look. They disagree about which policy to value: the door wants a random fumble ignored, the walker wants the policy's own noise counted.

**Change A, the smallest.** Turn on `use_v_targ_stoch` alone on the base arm. The target then uses an action sampled from the policy's own spread. It counts one step of the policy's own noise and never sums through a stored fumble, so it should keep the door.

**Change B, if A helps only partly.** For the fresh half of each batch, use the action the collector actually took next, in place of a sampled one. This counts the sustained noise too. It needs a small edit in the one-step branch of `build_targets_and_indices` in `trainer.py`. I expect it to help the walker more than A and to put the door at risk, so both tasks must be run.

**Change C, a different route to the same end.** Put the three-step model rollout into the value target. The model already predicts three steps under the policy's own actions and is used only in the policy update. A target built from it looks several steps ahead under the policy, with no stored fumble in it. It separates the two explanations cleanly: if C helps the walker as much as stored sums do, length matters. If only A or B help, noise matters.

**Pass marks.** Walker above 2,500 with the door still solved in 3 of 3 runs.

### 5.2 Give every part more updates

The largest gain of the whole day came from four times more updates to everything (`td1` to `td1_fast`). The base arm then moved the extra updates to the value network alone, so the model and the policy are back at 1 update per 8 collected steps. Row normalization of the weights is now in place, which is what normally keeps networks healthy under many updates.

**Change D.** On the base arm, set all parts to 1 update per 2 steps, then 1 per step, with the value network's extra updates reduced to keep its total the same in the first case. Two new entries in `ARM_PRESETS`, no change to the trainer.

**Cost.** Training time grows about in proportion. A 300,000-step task goes from about 7 minutes to roughly half an hour at 1 update per step.

**Pass marks.** Reaches the base arm's final score in half the steps on at least three of the four fast tasks (walker, hopper, cart and pole, humanoid walking).

### 5.3 Humanoid walking: shorten the wait before take-off

I checked the stored curves of all 15 second-wave and third-wave runs on this task. Every one of them, including those that end at 500 to 750, scores 1 to 2 for at least the first 100,000 steps. Runs do not collapse. They wait, and some do not take off before the budget ends. While they wait, the predicted value is about 0.01 and the weight of the randomness bonus falls from 0.007 toward its lower limit of 0.0001.

The policy's learning signal is the value difference divided by a scale with a floor. In the first wave the floor was 1.0, and 5 of 6 one-step runs ended below 150. In the second wave it was 0.15, and results improved. With values near 0.01, even a floor of 0.15 shrinks the signal about fifteen times.

**Change E.** Lower `scale_floor` from 0.15 to 0.01, one setting. Judge by the step at which the test score first passes 50, which separates arms far better than the final score does.

**Pass marks.** Median take-off step earlier than the base arm's in 5 runs, with no loss on the walker and the hopper, where returns are large and the floor should not matter.

### 5.4 Apple: measure before changing

The agent holds the apple and stays. Holding pays a steady 20, and moving risks a drop. Two different faults give this picture, and they call for different changes.

**Measurement first.** From a saved apple policy, at states where the apple is held, compare the value network's score for the policy's action with its score for an action that moves the hand toward the bowl.

- **If the value network prefers carrying** and the policy does not follow, the fault is in the policy update. The change is then in how the signal is scaled: divide by the spread of values among several sampled actions at the same state, in place of one scale for the whole batch.
- **If the value network does not prefer carrying**, it has never seen carrying pay. The change is then in collection: the arm `v2_td1_fast_held`, held motions on a few joints, which is already queued behind the running apple jobs.

### 5.5 Measurements on saved policies

These take minutes and need no training.

| Measurement | On which saved policy | What it answers |
|---|---|---|
| Predicted value against the return actually obtained, once with the mean action and once with the collector's noise | Walker, base arm | Whether the base arm overrates the noise-free policy, which is the reading in section 5.1 |
| The same | Door, `v2_retrace` run 1 | How large the overrating of section 4, point 3 is |
| Ranking of carrying against holding | Apple, base arm | Section 5.4 |

One limit: only the best and the final policy of each run are saved. Saving one at every evaluation would allow these measurements over the course of training.

## 6. Order of work

| Order | Step | Cost |
|---|---|---|
| 1 | Let the running jobs finish. The `v3_td1_fast` walker runs and the `v3_lambda_unit` door runs bear directly on section 5.1 | none |
| 2 | The three measurements of section 5.5 | minutes |
| 3 | Change A on the walker and the door, 3 runs each | 3 short runs, 3 long runs |
| 4 | Change E on humanoid walking, walker, hopper, 5 runs each | 15 short runs |
| 5 | Change D on the four fast tasks, 3 runs per setting | 24 runs, longer |
| 6 | Changes B and C on the walker and the door, only as far as step 3 leaves a gap | depends |
| 7 | Apple change chosen by the measurement | 3 long runs |
| 8 | Combine the changes that passed into one arm. Run it and the base arm with 10 runs on the eight standard tasks and 5 on the door, stack cube and apple | about 20 card-hours for the standard tasks |

## 7. What I am unsure about

- Whether change A keeps the door. A sampled action in the target is a small step toward counting noise, and the door punished the larger step.
- Whether the walker gap is one cause. The old `v7` at 4,312 also had a different policy update and different exploration terms.
- Whether a lower scale floor makes early training unstable on tasks with small returns.
- Whether more updates for the model help or let it fit too closely to early data.
- All of this still improves a learner that starts each task from nothing. The earlier review argued that a step change needs one agent trained across many tasks. Nothing here moves toward that.

## 8. Small things to fix in the code

- Log the effective horizon as an average over the run. The stored final value comes from the last, shortened block and reads about 1.7 where the run average was about 8.
- Store the average of the last three evaluations next to the final score. On the hopper the base arm reads 1,600 by one measure and 2,502 by the other.
- Save a policy at every evaluation.
- Commit `src/clean_rl/` and the door adapter repair. Both are uncommitted and 123 results depend on them.

## 9. Files read for this review

- `src/clean_rl/trainer.py`, `buffer.py`, `runner.py`, `config.py`: read in full. `networks.py`, `tests.py`, `eval_actor.py`: not read closely.
- All 123 result files of the four result folders, read by script, including the early learning curves on humanoid walking.
- Last lines of the logs of the running jobs.
- Of the five earlier documents, two read in full (`review_of_all_results_and_proposed_design`, `GENERAL_INTERACTION_LEARNER`). The other three are known through the summaries in those two.
