# Review of all results, what does not make sense, and how I would design it

Date: 2026-12-29, second revision. The first revision was written from the project's documents, the prompt archive, the main algorithm file, the task and baseline code, and all 2,962 stored run results. This revision adds what I learned from the four other reports now in this folder and from my own two training tests, which are partly finished. No project code was changed. Scripts and outputs of my tests are in `doc/2026-12-29_review_tests/`.

## 0. What changed in this revision

| Topic | First revision | Now | Why |
|---|---|---|---|
| Why multi-step value targets help on some tasks | Mainly because the state hides information. Complete the state and one-step learning is enough | Not supported. Dropped as the main explanation | My own test: with speeds visible and no sensor noise, the one-step version still scores 110 to 185 on the walker at 75,000 steps, against 600 to 4,700 for a multi-step version (section 9, test C, interim) |
| What the one-step versions `z6` and `x5` show | That one-step learning fails on some tasks | Unclear. They are not clean tests of one-step learning | The report `GENERAL_INTERACTION_LEARNER` found that the one-step switch also changes the label of the rollout's state value and a gradient into the state. Three signals change at once |
| Feeding the previous reward into the memory | Part of the design | Removed from the single-task design. Kept only for the multi-task idea | The test interface gives the agent observations only, and a deployed robot receives no rewards. Raised by two other reports |
| Where long look-ahead should come from | The physics model only | Real sequences in which the agent followed its own policy, recorded as such at collection time. The model stays as a helper | Proposal of `GENERAL_INTERACTION_LEARNER`. It gives long credit without blaming an action for a later exploratory fumble and needs no probability ratios. After test C it is the best option on the table |
| Propose several actions and act on the best | Core of the design | A later step, only if a measurement shows the value ranks actions correctly while the mean action does not follow | It is a large change, and the cheaper diagnosis has not been done |
| Door failure | Unknown cause | Two concrete suspects added: an episode reset fault in the door adapter, and a three times smaller window of recent data in `v7` | Found by `GENERAL_INTERACTION_LEARNER` |
| Statistics wording | "Chance that all versions are equal" | "Result of a test for any difference" | A large value means unresolved, not equal. A correct criticism |
| Label in the bias test | "`v8`, `m1`" | "`m1`" | `v8` uses a different function. The other report measured that one too: +0.33 |

What did not change: the noise finding, the upward bias of the blending rules, the confounded settings, the unequal comparison methods, the crash of `v7` and `v8`, and the multi-task direction.

## 1. Summary

**Where the project stands.** The agent has three parts worth keeping: a short memory of recent observations and actions, a small learned physics model that looks three steps ahead, and a value network that outputs a distribution. Together they clearly beat the two comparison methods on tasks that hide information.

**Why progress stopped.** From version `c11` to `v22` the project changed mostly the rule that blends value targets looking 1, a few, many, and up to 100 steps ahead. Five things kept this loop from converging.

1. **The measurements cannot resolve the differences.** On 7 of the 8 standard tasks a test finds no detectable difference among the 22 main versions (section 3.1). Three runs per version are too few.
2. **The blending rules were biased upward.** Fed four unbiased estimates of the same value, every rule from `c8` to `v18` returns a target that is too high, by 5% to 53% of the value range (section 4.2). This worked as hidden exploration. `v19` and `v22` removed it, and the sparse reward tasks got worse.
3. **The rule decides from the size of the return which sequences to trust.** It cannot know whether a later bad outcome came from the policy or from an exploratory push. Only the data collector knows that (section 4.1).
4. **The comparisons are confounded.** The one-step switch changes three learning signals. Versions differ in the number of simulators and in the window of recent data. Two main versions no longer run. The door adapter mishandles episode resets.
5. **Decisions were made on the tasks that are reported**, with several changes per version and runs stopped early.

**What I would build** (section 6), in this order, each step tested alone:

| Job | Proposed part | Source |
|---|---|---|
| Judge | One value pair. Long look-ahead only along recorded sequences where the agent followed its own policy. One step wherever an exploratory action interrupts | `GENERAL_INTERACTION_LEARNER`, which I now support |
| Imagine | The three-step model as now, with its state value trained on the policy's action | Found by `FRAMEWORK_DEADLOCK_AUDIT`, confirmed by all five reports |
| Find new things | Optimism only when choosing actions for data collection, with one visible strength | This report |
| Know the situation | The current memory plus a clock and a longer reach. No reward input | This report, corrected |
| Improve | The current policy update first. Propose and score several actions only if a measurement calls for it | This report, demoted |

**The bigger idea** (section 7) is unchanged: learning each task from nothing has a floor of roughly 100,000 to 10,000,000 steps. A step change needs one agent trained across many tasks and many kinds of difficulty.

**First step.** Fix the measurement faults in section 8, then run the comparisons there with 10 runs per arm. A standard task takes about 7 minutes alone on one card, so this costs hours, not days.

## 2. What I did

- Read in full: the summary document, the design evolution ledger, the exploration document, the two planning documents from the first day, the README, all 323 prompts, and the four other reports in this folder. Read in part, by search: `REPORT.md`, `RESEARCH_LOG.md`, `PMCC_DESIGN_DOC.md`.
- Read in full: the task file `src/envs/suite.py` and the scoring file `src/eval/protocol.py`. Read about a third of the main file `src/paradigms/pmcc_clean.py` (3,975 lines) closely. The 40 older algorithm files were not read.
- Loaded every run result into one table: 2,962 runs, about 6,245 hours of training time.
- Ran four tests (section 9). Tests A and B use stored results and the project's own functions. Tests C and D are new training runs with the project's training code unchanged. They are at about one third of their length as I write. I will replace the interim numbers when they finish.

Names used below:

- PPO (proximal policy optimization) and SimBaV2 are the two comparison methods in `src/baselines/`.
- "Score" is the project's test measure: the average reward of 16 test episodes after dropping the best and worst quarter.
- "Run" means one complete training from a fresh random start.
- Version names such as `c11`, `v7`, `z6`, `m1` are the names in `pmcc_clean.py`.
- "One-step value learning" learns the value of a state and action from the reward plus the network's own estimate one step later. "Multi-step" sums stored rewards over several later steps first.
- The other reports are named by their file names without the date: `FRAMEWORK_DEADLOCK_AUDIT`, `FIRST_PRINCIPLES_RETHINK`, `one_step_learner_design`, `GENERAL_INTERACTION_LEARNER`.

## 3. What the evidence supports

### 3.1 Most version-to-version differences cannot be resolved

| Task | Average score | Spread between runs of the same version | Expected spread of a 3-run average from noise alone | Actual spread between versions | Test for any difference among the 22 main versions (below 5% means a difference is detected) |
|---|---|---|---|---|---|
| Humanoid running (`humanoid`) | 8,016 | 1,810 | 1,045 | 1,324 | 14% |
| Humanoid walking (`dmc_humanoid_walk`) | 332 | 239 | 138 | 196 | 0.2% |
| Drawer (`mw_drawer_open`) | 4,483 | 745 | 430 | 485 | 80% |
| Peg (`mw_peg_insert`) | 4,132 | 727 | 420 | 839 | 38% |
| Cart and pole (`dmc_cartpole_sparse`) | 719 | 142 | 82 | 130 | 42% |
| Hopper (`hopper_delayed50`) | 1,376 | 645 | 373 | 416 | 60% |
| Walker (`walker2d_posonly`) | 3,403 | 1,323 | 764 | 1,176 | 24% |
| Cheetah (`halfcheetah_latentphys`) | 2,698 | 1,305 | 754 | 667 | 79% |

The first four number columns use every arm with three or more complete runs (39 to 75 arms per task, including removal tests). The last column uses the 22 main versions, 66 runs per task. A large value there does not show the versions are equal. It shows that three runs cannot tell them apart.

Three more facts:

- **Records are what noise produces.** With 22 versions and a noise spread of 764 on the walker, the best version is expected near 3,403 + 1.9 × 764 ≈ 4,850 by luck alone. The best main version scored 5,339.
- **The last evaluation of a run is itself noisy.** On the walker the score of the same run changes by 1,058 between its last two evaluations (median of 27 runs, median final score 2,884). On the hopper it changes by 414 (median final 1,357).
- **Many tasks have two outcomes.** Drawer runs end near 2,660 or near 4,820. Humanoid walking ends near 3 or above 350. Cheetah ends near 1,100 to 1,400 or above 3,000. On the cheetah the bad outcome follows the start number: start number 2 failed in 50 of 65 runs, start numbers 0 and 1 in 18 of 68 and 8 of 68. The first few thousand steps decide the run. That is a weakness of the learner, hidden when read as noise.

### 3.2 Effects large enough to trust

| Finding | Evidence | Caveat |
|---|---|---|
| The one-step versions fail on the walker | Three one-step arms, 9 stored runs, all between 484 and 778. My 5 new runs agree at the interim point. Multi-step siblings average 4,312, 5,339 and 4,532 | The one-step switch changes three signals, so this is a fact about these versions, not yet about one-step learning |
| The one-step versions are strong on stack cube | 88% and 94% (`x5`) against 0%, 0%, 0% for `c15` in the same setup | Same caveat. `z6` was stopped at 750,000 steps |
| The three-step model in the policy objective matters | Removing it: humanoid running 3,160 against 8,711, humanoid walking 133 against 449 | Removing it also zeroed the curiosity term (found by `GENERAL_INTERACTION_LEARNER`). Walker did not change (4,549 against 4,312) |
| The door broke between the `c` versions and `v7` | `c1` to `c11`: 15 of 16 complete runs solved. `v7`, `v8`, `m1`, `v15`, `v16`: 0 of 15 | The adapter's reset fault (section 3.3) affects all of them |
| The apple is unsolved by everything | 1 of 27 project runs passed the second stage. 0 of 6 comparison runs | The one success logged 49,872 collision memory overflows |
| Memory matters when speeds are hidden | Removing it: walker 1,248 against 4,158 | |
| Squeezing everything through one memory hurts | Humanoid running 904 against 7,109 | |

### 3.3 Claims and settings that do not hold

1. **"12 of 14 tasks solved with one fixed setting"**, and "17 of 19" in `FIRST_PRINCIPLES_RETHINK`. No single version has those results. The tables take the best version per task. `v18` alone has the door at 0%, the apple at 0%, the side peg at 6%, the drawer at 67% and the walker at 2,106.
2. **"Identical settings."** Simulators, update rates and the window of recent data differ by task and by version. Stack cube: 32 simulators in the `c` versions, 128 in the `v` versions. Door: the recent window covers 96,000 steps in `c11` and 32,000 in `v7` (from `GENERAL_INTERACTION_LEARNER`).
3. **"No hand-set numbers."** The latest blending rule holds 111 numeric constants, 29 distinct. The update function is 1,175 lines with 121 branches on version switches.
4. **"Retrace" in versions 18 to 22.** These blend a few uncorrected sums (first shown by `FRAMEWORK_DEADLOCK_AUDIT`).
5. **The comparison methods lack the same tools.** SimBaV2 and PPO get no memory and no sustained noise on tasks built to need both.
6. **PPO at 2,000,000 steps on the robot tasks.** PPO is built for thousands of parallel simulators and tens of millions of steps. (Stated from memory, not looked up today.)
7. **`v7_pmcc_final` and `v8_pmcc_paramfree` crash at start** with the committed code (`cap_sigma_z` undefined, line 1648). I hit this when launching my test. `GENERAL_INTERACTION_LEARNER` traced it to a commit and found four more undefined names in older weight functions.
8. **The door adapter mishandles resets** (found and reproduced by `GENERAL_INTERACTION_LEARNER`). After an episode ends, one call is spent on the reset and counted as an action, and the next memory starts from the previous episode's last observation. It affects every method on the door and pen tasks.
9. **The stored budget field is wrong** in long runs (150,000 written, 2,000,000 run). Completion must be read from the last evaluation step. My table does that.

### 3.4 How the five reports compare

| Point | `FRAMEWORK_DEADLOCK_AUDIT` | `FIRST_PRINCIPLES_RETHINK` | `one_step_learner_design` | `GENERAL_INTERACTION_LEARNER` | My check |
|---|---|---|---|---|---|
| The rollout's state value is trained on stored actions | Found it | Agrees | Confirmed | Confirmed, and notes the label is shared with the one-step switch | Confirmed, line 3023. The one finding all five agree on |
| Door: policy gradient 55 times too small | Claimed | Rejects it | Not claimed | Not claimed | Not supported. Solved `c1` runs end with the same gradient size (0.0011) as failed `v7` runs (0.0010 to 0.0026). Test B |
| Door: learned by 250,000 steps, then forgotten | Not claimed | Claimed | Not claimed | Rejects it: the logged value is a prediction on stored data, and the tested policy was at 0 of 16 both times | Agree with the rejection. Collector success was never logged, so nothing shows the skill existed |
| Apple: hovers without grasping | Claimed | Claimed | Says it grasps | Says neither is verified | The score of 20 needs the grasp flag on for at least half the episode. How firm, and whether the apple moves, was never recorded |
| Finer value levels (201 or 255) | Proposed | Proposed | Not now | Shows level spacing is not resolution: 19.9, 20.0, 20.1 are encoded as 19.92, 20.02, 20.12 | Agree with the last. Not needed |
| Value target | True Retrace with probability ratios | A gate on the gap between two value estimates | One step, Retrace beside it if needed | Follow recorded policy actions, cut at exploratory ones | The gate can amplify errors (counterexample in `GENERAL_INTERACTION_LEARNER`). Ratios shrink to near zero with 20 to 40 joints. The recorded-action rule avoids both |
| Reward as an input to the memory | Not discussed | Forbids it | Not discussed | Forbids it without a separate test | They are right. My first revision was wrong for the single-task setting |
| Number of changes at once | About eight | About ten in the base version | Five grouped in one arm | One at a time | One at a time |
| Runs per comparison | 2 to 3 | 2 to 3 | 3, and 5 on the walker | 3 to screen, 5 to confirm, 10 before ranking | 10 on the standard tasks. They are cheap |

`GENERAL_INTERACTION_LEARNER` is the most careful of the five and corrected two of my errors. `FIRST_PRINCIPLES_RETHINK` repeats the best-per-task table, proposes many changes at once, and several of its causes for the door are untested.

## 4. What is not reasonable in the design

### 4.1 The blending rule guesses what only the collector knows

Multi-step targets help on the walker, hopper, cart and pole, and peg. They hurt on stack cube and the door. The accepted reason for the harm is that later stored actions were exploratory fumbles and the earlier good action gets the blame.

The blending rule tries to detect such cases from the returns: their size, their sign, how they differ between look-ahead distances. That cannot work in general. If a cube falls after a good placement, the return looks the same whether the fall came from an exploratory push or from the policy's own next action. In the first case the placement should not be blamed. In the second it should. The only place where the difference is known is the collector, which chose the action. The project never stored it per step in a form the value target uses.

This is the point of `GENERAL_INTERACTION_LEARNER`, and I think it is the right reading of 14 versions of trade-offs.

**My earlier explanation, and what happened to it.** I argued that multi-step targets help mainly where the state hides something, so that completing the state would make one-step learning sufficient. I tested it (section 9, test C). At the interim point it fails: with speeds visible and no sensor noise the one-step version is still far behind on the walker, and giving the hopper a clock and its unpaid reward sum does not help the one-step version either. Two readings remain, and the stored runs cannot separate them:

- one-step learning is too slow at 1 update per 8 collected steps (test D probes this), or
- the one-step versions are damaged by the two other signals that the switch changes.

### 4.2 The value target was biased upward (test A)

The blending weights depend on the returns themselves: a look-ahead distance whose return came out higher gets more weight. Preferring the higher of several noisy numbers gives a result that is too high on average. The main report lists this as a contribution ("zero drag whenever the longer return is at least the one-step return"). Being one-sided is what makes it biased.

I called the project's own weight functions with four unbiased noisy estimates of a true value of 0. The table shows the average blended target as a fraction of the value range. An unbiased rule gives 0.

| Rule | Small noise | Large noise in long sums | Noisy one-step estimate too |
|---|---|---|---|
| `c8` to `c11` | +0.083 | +0.422 | +0.531 |
| `m1` | +0.059 | +0.393 | +0.518 |
| `v15`, `v16` | +0.052 | +0.346 | +0.452 |
| `v18` | +0.051 | +0.346 | +0.452 |
| `v19` | 0.000 | +0.001 | 0.000 |
| `v22` | 0.000 | 0.000 | 0.000 |
| Plain average | 0.000 | +0.001 | 0.000 |

`GENERAL_INTERACTION_LEARNER` repeated this with the historical `v8` function: +0.33 with independent noise and +0.19 when the four estimates share 90% of their noise. So the bias survives realistic correlation. Its size in training is not measured. It is added at every update and partly held back by taking the lower of two value networks.

What this may explain:

- **Why the sparse tasks got worse in `v19` and `v22`.** They are the first unbiased rules. The summary document blames a 1% weight on the far end. The simpler reading is that hidden exploration was removed.
- **Why value predictions on stored door data run high.** The target leans toward the lucky outcomes of noisy behavior.

Optimism helps exploration. The fault is having it inside the value target, unseen, with its strength set by accident.

### 4.3 The memory is short and has no clock

The memory reads 7 recent changes in observation and 7 actions. It has no clock and cannot reach further back than 8 steps. No other length was ever tested.

A clock is allowed: the agent is told when an episode starts and can count. A reward input is not available under the test interface, and a deployed robot does not get one. So the hopper task's hidden running sum cannot be put into the state, and that task keeps needing long credit. My test C gave the one-step version exactly that hidden sum as a diagnosis, and it did not help anyway.

### 4.4 The tested policy may not be the valued policy

- Data is collected with the mean action plus noise that persists for up to 16 steps.
- The value target mixes one-step terms (which describe the policy) and long sums (which describe the noisy collector).
- The test uses the mean action alone.

On a task where only a sustained motion pays, the collector could succeed while the mean never does, and the value would then describe a policy that is never tested. This fits the door numbers but is not shown: nobody logged how often the collector opens the door. Until that is logged it is a hypothesis. The recorded-action rule in section 6.2 removes the mismatch by construction, because long sums are then taken only where the policy itself acted.

### 4.5 The policy's learning signal is divided by a global scale

In a task with stages, once some states are worth 70 and most are worth 20, a 2% difference between two actions at an early state becomes small against the scale. Version 20 divided each state's signal by its own size instead, which erases how much each state matters. `FIRST_PRINCIPLES_RETHINK` points out that SimBaV2 also divides by a global scale and still opens the door, and my test B agrees that the scale does not separate solved from failed door runs. So this is a possible problem for the apple, not an established one.

### 4.6 Exploration is spread over six mechanisms

Sustained noise, a minimum noise size, a randomness bonus with a target, optimism in the value target, model disagreement in the policy objective, and switching to exploration at a random time (`v22`). Three of them change the tested policy. Two switches meant to isolate them do not: removing the rollout also zeros the curiosity term, and turning curiosity off in `z5` turns on a penalty instead (found by `GENERAL_INTERACTION_LEARNER`).

### 4.7 The process

1. Three runs per comparison on tasks that need ten or more.
2. Decisions made on the tasks that are reported. All 19 are used up as a measure of generality.
3. Several changes per version, and long runs stopped at 250,000 steps although door runs first succeed anywhere between 250,000 and 1,750,000 steps.
4. One file with 111 named arms, 22 nested version switches and 56 feature switches. Old arms break silently.
5. Simulator faults: collision memory overflow on the apple, the reset fault on the door, 317 warnings of unstable simulation in the MuJoCo log.
6. Duplicate result folders and a wrong budget field.
7. The disputed quantities were never logged: whether the value is too high, how far credit travels, how often the collector reaches the next stage.

### 4.8 What should be kept

- The direct path for the current observation next to a separate memory.
- Learning the state from prediction of the next state and the reward.
- The value as a distribution over 101 fixed levels.
- A short model rollout inside the policy objective, mixed in by model disagreement.
- Sustained exploration noise.
- Fast decisions (0.4 to 0.6 milliseconds on one processor core).

## 5. The trade-offs

| Choice | Option A | Option B | What decides |
|---|---|---|---|
| Long look-ahead from stored data | Any stored sequence, weighted by a rule: uses all data, blames actions for later exploration, biased if the rule looks at outcomes | Only sequences where the agent followed its policy, cut at exploratory actions: no blame, no ratios, but a quarter to a half of collection is spent following the policy, and the followed policy lags the current one | Whether the lost exploration costs more than the cleaner credit gains. Step 8 in section 8 |
| Long look-ahead from the model | Under the current policy by construction | Only as far as the model is accurate, a few steps | Model quality. Too short for a 50-step delay |
| One step only | Never blames, simplest | Slow to carry news. The one-step versions here fail on four tasks for reasons not yet separated | Test D and step 4 in section 8 |
| Optimism | In the value target: finds rare rewards, overrates luck | In action choice during collection: same benefit, value stays honest | Use the second, with one setting |
| Updates per collected step | 1 per 8 (now): fast in time, slow in steps | 1 per 1 or 2: frugal in steps, slower, networks can degrade without normalized weights | The step budget. Test D |
| What is deployed | One mean action: fast, improves only locally | Best of several proposals: can switch ways, 1 to 2 milliseconds, more machinery | A measurement of whether the value ranks actions correctly |
| Memory | 8 steps | 32 or more with a clock: sees longer delays, costs about 4 times more in the memory | Never tested. Cheap to test |
| Reward as a memory input | Not available at test time on a robot | Lets one agent recognize a new task | Only for the multi-task setting, as a separate study |
| Steps or computing time as the scarce resource | Steps: this design | Time, with thousands of simulators: fresh data or very large batches win | **Your decision. It changes the whole design.** The four arms with a batch of 8,192 and 1 update per 64 steps solved the door in 8 of 8 runs |

## 6. How I would design the algorithm

### 6.1 Principles

1. One part per job, and one setting per part.
2. The collector records what it did. The value target uses that record and never guesses from outcomes.
3. Exploration changes only which data is collected.
4. Every disputed quantity is logged.
5. One change at a time from a control that runs.

### 6.2 Value: follow the recorded policy, cut at exploration

I adopt the rule of `GENERAL_INTERACTION_LEARNER`. In short:

- Collection runs in blocks of 64 steps with a frozen copy of the policy. Half of the simulators explore with sustained noise. A quarter follow the frozen policy exactly. A quarter follow it except for one sampled action at a random step.
- Each stored step carries a flag: this action came directly from the frozen policy, or it did not.
- The value target for a step sums the rewards forward while the following actions carry the flag. At the first action without it, at the end of the block, or at a time limit, it stops and adds the value network's estimate there. For older data it is the one-step target.
- One pair of value networks, 101 levels, lower-leaning mix of the two as now.

Why I prefer it to my first proposal and to Retrace:

- The stack cube case is handled exactly: an exploratory push cuts the sum before it, and a fall caused by the policy counts.
- A reward 50 steps away arrives with weight 0.99^49 = 0.61 on a followed sequence. With the ratio method and its usual decay it would arrive with 0.05 at best.
- The weights never look at outcomes, so the upward bias of section 4.2 cannot occur.
- The long sums describe the policy, so the mismatch of section 4.4 cannot occur.

Its costs, to be measured: less exploration data, a lag between the frozen and the current policy, higher variance of long sums, and no help when a discovery needs several exploratory actions in a row.

### 6.3 Model

As now: two copies, three steps, mixed into the policy objective by disagreement with a cap of 65%. Two corrections, each tested alone:

- The rollout's state value is trained on the value of the policy's action at that state.
- Value losses do not shape the state. Prediction does.

### 6.4 Exploration

Only in data collection:

1. Sustained noise, as now.
2. In some simulators, prefer actions where the two value networks disagree, with one strength setting. This replaces the optimism that was hidden in the value target, which the recorded-action rule removes. Without a replacement I expect the sparse tasks to suffer as they did in `v19` and `v22`.
3. With many simulators, spread the strength and the noise persistence across them.
4. For stages that are many steps apart (carrying the apple), held motions on a few joints as proposed in `one_step_learner_design`, marked as exploratory so the value rule cuts there.

Nothing here guarantees the apple.

### 6.5 State

The current 8-step memory and direct path. Two additions, each tested alone: time since the episode began, and a reach of 32 steps. No reward input.

### 6.6 Improvement

Keep the current update: maximize value at 75% sampled and 25% mean action, divided by one global scale, with one randomness bonus.

Only if the logs show that the value ranks actions correctly on fresh sequences while the tested mean does not follow, add the step I proposed before: the policy proposes 8 to 16 actions, each is nudged uphill on the value and scored, the best is deployed, and the policy is pulled toward the better ones with a limit on how far it moves per update (the published method called maximum a posteriori policy optimization). Its attraction is that it needs no value scale and deploys what it values. Its cost is 2 to 3 times the update time and more machinery.

### 6.7 What is removed

The four-way look-ahead sampling and all 13 weighting rules. Every pull toward stored actions. Curiosity terms in the policy objective. Stagnation detectors. The 22 version switches. The result is a new small package, with the old arms kept runnable as controls.

### 6.8 What I am unsure about

- Whether the recorded-action rule keeps the gains of the old multi-step rules on the walker and the cart and pole once the hidden optimism is gone.
- Whether one-step learning is fine at a higher update rate (test D).
- Whether a quarter of pure policy-following data starves exploration on the humanoid tasks.
- The cause of the door failure.

## 7. The bigger idea

### 7.1 The ceiling of the current path

SimBaV2, TD-MPC2, DreamerV3, MR.Q and this project all learn each task from nothing, and need between 100,000 and 10,000,000 steps on tasks like these. They differ by small factors. A better value rule moves a method inside that band, because the agent must rediscover every time what joints, contacts and objects are. To be efficient across very different tasks, most learning in a new task has to be recognition.

### 7.2 A learner on three time scales

| Time scale | What learns | How | Evidence in this project |
|---|---|---|---|
| Within an episode, seconds | The memory | No weight changes. The memory works out hidden physics and delays | Frozen agents recovered from faults by +233% to +716%. The memory decodes hidden queued actions almost perfectly (0.996) |
| Within a task, minutes to hours | Value and policy | The algorithm of section 6, starting from the shared model | The current results |
| Across tasks, days | Model, policy starting point | One agent trained on all experience from all tasks | One shared model on 8 tasks matched separate models and cut the spread on the cheetah 8.8 times. Pretrained memories reached 678 and 705 on the walker at 150,000 steps against 584 from scratch (3 runs each) |

### 7.3 What would be new

1. **Train on kinds of difficulty, not only kinds of body.** The project already has wrappers that hide speeds, delay actions, delay rewards, change the physics and add clutter. Apply them at random to many base tasks, so that "something is hidden" and "the reward is late" are met thousands of times.
2. **Let the agent read the task from experience.** Here a reward input to the memory makes sense, because during learning the reward is available. This is a separate study from the single-task algorithm, with its own control, as `GENERAL_INTERACTION_LEARNER` asks.
3. **Measure steps to a fixed score on a task never trained on**, for the shared agent against the same agent starting from nothing.

### 7.4 The largest version: learn the learning rule

The last 14 versions were a search by hand over rules that turn returns and disagreement into a value target, judged by a noisy score. That search can be made explicit: a small network produces the target and is trained across thousands of short training runs so that agents using it improve fastest on tasks held back for checking. It needs simulators running thousands of copies on the graphics card and billions of steps. It is the highest risk, and comes only after section 6 exists.

## 8. Experiments, in order

Rules: 10 runs per arm on the eight standard tasks, 5 on the long tasks. The score is the average of the last three evaluations. Pass marks are written before running. One change per arm. No run is stopped early.

**Cost.** A standard task of 300,000 steps takes about 7 minutes alone on one card (700 steps per second, measured today). Eight tasks times 10 runs is about 9 card-hours, a little over an hour on eight cards.

| Order | Step | What it decides | From |
|---|---|---|---|
| 1 | Repair the references: restore the function that `v7` and `v8` need, fix the door reset, raise the collision memory, save the policy at every evaluation | Nothing can be compared before this | `GENERAL_INTERACTION_LEARNER`, `one_step_learner_design` |
| 2 | Add logs: collector success next to tested success, the gap between predicted value and the return the tested policy obtains, how far each target reached, stage counts on the apple | Turns the hypotheses of sections 4.2 and 4.4 into measurements | All reports |
| 3 | Re-run `c11`, `m1` and `v18` with 10 runs on the eight standard tasks | The real reference | This report |
| 4 | Two by two on stack cube and cart and pole: value target (blended or one step) crossed with the rollout's state value label (shared or the policy's own) | Whether the trade-off comes from the look-ahead or from the shared label | `GENERAL_INTERACTION_LEARNER` |
| 5 | One-step target at 1 update per 8, 4, 2, 1 steps | Whether one-step learning was only slow | This report, test D |
| 6 | Door: `v6` against `v7` after the reset fix, then the switches between `c11` and `v7` one at a time, 5 runs each, full length. Include the recent window (96,000 against 32,000 steps) | The cause of the door failure | This report |
| 7 | SimBaV2 with the 8-step memory and sustained noise | How much of the lead is memory and noise | This report |
| 8 | Recorded-action rule: collection only, then with long sums, then long sums without the cut | Section 6.2 | `GENERAL_INTERACTION_LEARNER` |
| 9 | Explicit optimism in collection, on the sparse tasks | Section 6.4 | This report |
| 10 | Clock and 32-step memory | Section 6.5 | This report |
| 11 | Freeze, then the eight new tasks listed in `GENERAL_INTERACTION_LEARNER`, once | The claim of generality | `GENERAL_INTERACTION_LEARNER` |

**Detail for step 6.** `c11` and `v7` differ in 7 named switches: `use_alpha_jump` (the pull toward better stored actions, on in `c11`), `track_pol_arc`, `use_c14_v_rep_grad` (value learning shapes the state), `use_c15_resolved_fixes`, `use_direct_policy_agreement`, `use_plateau_curiosity` and `use_regularized_scale`. They also differ in three places that test the version name: the blending rule, the gradient scale into the memory (0.25 in `v7`), and the weight of the physics identification loss (0.25 in `v7`, 0.60 before). `v6` solved the door in its one run and differs from `v7` only in `use_sys_id` and those three places.

## 9. Tests run for this review

### Test A: is the blending rule biased?

Result in section 4.2. Script: `doc/2026-12-29_review_tests/test_horizon_mixer_bias.py`. One label in its output is wrong: the row printed as "v8/m1 rule" is the `m1` rule only.

### Test B: what separates solved and failed door runs?

Final values of complete door runs, from stored results:

| Group | Runs | Score | Scale dividing the policy objective | Policy gradient size | Value gradient size | Policy spread (log) |
|---|---|---|---|---|---|---|
| `c1`, `c2` solved | 4 | 3,319 to 3,406 | 558 to 606 | 0.0011 to 0.0016 | 0.022 to 0.050 | -0.53 to -0.64 |
| `c7`, `c8`, `c11`, `v6` solved | 7 | 2,910 to 3,295 | 597 to 945 | 0.0031 to 0.0143 | 0.021 to 0.093 | -0.43 to -0.60 |
| `v7`, `v8`, `m1`, `v15` failed | 12 | -63 to -53 | 169 to 1,999 | 0.0007 to 0.0026 | 0.23 to 0.74 | -0.40 to -0.46 |
| `c10` and `v16`, one run each, failed | 2 | -49 | 0.4 to 0.6 | 0.005 to 0.009 | 0.010 | -0.80 to -0.95 |

- The policy gradient size and the dividing scale do not separate solved from failed runs.
- In the third row the value scale is in the hundreds, so large returns were seen in the data, yet the value network never settles (gradient 5 to 30 times larger than in solved runs) and the policy spread stays at its starting value. Whether the collector opened the door often was not logged.
- The fourth row is a different failure: no reward was ever found.
- The other two `v16` runs follow the third row with a wider spread (-0.17 and -0.04).
- Across the 21 runs that ever reached 50% success (17 of this project, 2 of PPO, 2 of SimBaV2), the first success came at 250,000 steps in 3 runs, 500,000 in 5, 750,000 in 7, 1,000,000 in 2, and 1,250,000 to 1,750,000 in 4. Stopping at 250,000 would have judged 18 of the 21 as failures.
- All of these runs used the adapter with the reset fault.

### Test C: does the one-step version recover when the state is complete?

Arms: `z6_1step_bellman` (one step) and `m1_opt_averaging` (blended look-ahead; `v7` could not be used because it crashes). 5 runs each, project training code unchanged, 1 update per 8 steps. The hopper's added numbers include the simulator's unpaid reward sum, which a real agent could not observe. It is a diagnosis, not a design.

**Interim, at 100,000 of 300,000 steps. Single evaluation per run. To be replaced.**

| Task version | One-step version: average (runs) | Multi-step version: average (runs) |
|---|---|---|
| Walker, speeds visible, no sensor noise | 237 (145, 159, 207, 289, 385) | 1,825 (1,288, 1,414, 1,782, 1,931, 2,708) |
| Walker, speeds hidden (the project task) | 243 (132, 207, 213, 330, 333) | 1,655 (876, 1,080, 1,314, 2,354, 2,649) |
| Hopper, with clock and unpaid reward sum added to the observation | 313 (250, 317, 326, 326, 346) | 896 (648, 681, 904, 1,023, 1,226) |
| Hopper, reward every 50 steps (the project task) | 308 (244, 265, 338, 347, 348) | 555 (389, 400, 591, 652, 741) |

Reading so far:

- Making the state complete does not rescue the one-step version on either task. On the walker it is at the same low level with speeds visible as with speeds hidden. My explanation in the first revision is not supported.
- The complete state does help the multi-step version on the hopper (896 against 555 at this point), so the added information is usable. The one-step version simply does not use it.
- A one-step method such as SimBaV2 normally learns the plain walker well. That the project's one-step version cannot points to the update rate or to the other two signals changed by the switch, and away from one-step learning as such.

### Test D: does the one-step version recover on rare rewards with more updates?

Arm: `z6_1step_bellman` on the cart and pole task, 5 runs per setting. Only the number of learning updates changes.

**Interim, at 50,000 of 300,000 steps. Single evaluation per run. To be replaced.**

| Setting | Score: average (runs) | Runs above 300 |
|---|---|---|
| 1 update per 8 collected steps (the project setting) | 1 (0, 0, 0, 0, 3) | 0 of 5 |
| 1 update per 2 collected steps | 22 (0, 5, 28, 30, 46) | 0 of 5 |

Reading so far: too early. With four times more updates, 4 of 5 runs have found some reward by 50,000 steps against 1 of 5 at the project setting. The final table decides.

## 10. Files

- `doc/2026-12-29_review_tests/all_runs.csv`: one row per stored run (2,962 rows), built by `aggregate_results.py` in the same folder.
- `doc/2026-12-29_review_tests/test_horizon_mixer_bias.py`: test A.
- `doc/2026-12-29_review_tests/run_state_test.py` and `run_update_rate_test.py`: tests C and D. They replace the environment constructor at run time and leave the project code untouched.
- `doc/2026-12-29_review_tests/results/`: one file per test run with its learning curve, copied there when the runs finish.
