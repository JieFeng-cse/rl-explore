# Design of one learning algorithm for all control tasks

Date: 2026-12-29. Status: a design. Nothing in it has been run yet.

## 1. Summary

**Goal.** One algorithm, with the same settings on every task, that beats the best existing methods on most tasks, including tasks never used to design it, and does not fail completely on any.

**Design in one paragraph.** The robot compresses its last few observations and actions into a state. A small physics model, trained on that state, imagines three steps ahead. A value network learns one step ahead from stored data. The policy maximizes that value mixed with the imagined rollout. Half of the data collection follows the policy. The other half also tries sustained motions of a few joints at a time, if a separate test shows that this helps.

**How it will be built.** In small steps from a fresh rerun of `c11`, so that every gain or loss can be traced to one group of changes. Section 4.9 lists every setting with its source, its reason and whether it has been tested.

**The main open question.** One-step learning is the best choice for precise handling and the worst choice for rare rewards and hidden information. Section 6 describes the experiment that decides whether faster updates are enough to fix this, or whether a second value estimate that looks many steps ahead is needed. My expectation is that the second estimate will be needed.

## 2. How to read the numbers

- Results are averages of three complete runs unless a count is given. "Success" is the share of 16 test episodes solved. "Score" is the average test reward after dropping the best and worst quarter of episodes.
- Version names (`c11`, `v8`, `z6`) are the names used in `src/paradigms/pmcc_clean.py`.
- PPO (proximal policy optimization) and SimBaV2 are the two existing methods used for comparison.

| Name in this document | Task name in the code | Training steps |
|---|---|---|
| Humanoid running | `humanoid` | 500,000 |
| Humanoid walking | `dmc_humanoid_walk` | 500,000 |
| Cart and pole | `dmc_cartpole_sparse` | 300,000 |
| Walker | `walker2d_posonly` (speeds hidden) | 300,000 |
| Cheetah | `halfcheetah_latentphys` (body changes hidden) | 300,000 |
| Hopper | `hopper_delayed50` (reward arrives 50 steps late) | 300,000 |
| Stack cube | `ms3_stack_cube` | 2,000,000 |
| Side peg | `ms3_peg_insert_side` | 2,000,000 |
| Door | `adroit_hand_door` | 2,000,000 |
| Box | `ms3_unitree_g1_transport_box` | 2,000,000 |
| Apple | `ms3_unitree_g1_place_apple` | 2,000,000 |

## 3. What the experiments so far show

### 3.1 The best distance to look ahead reverses between tasks

This is the strongest pattern in the project. Versions `z6` and `v7` differ only in this one respect, and so do `x5` and `v5`.

| Task | One step only | Same version with several distances blended |
|---|---|---|
| Stack cube, `x5` against `v5` | 88% and 94% at 2,000,000 steps (two runs) | 0%, 0%, 0% at 750,000 steps, then stopped |
| Stack cube, `z6` against `v7` | 94% and 100% at 750,000 steps, then stopped (two runs) | 23% at 2,000,000 steps |
| Walker, `z6` against `v7` | 551 | 4312 |
| Hopper, `z6` against `v7` | 755 | 1512 |
| Cart and pole, `z6` against `v7` | 54 | 766 |
| Peg insertion (`mw_peg_insert`), `z6` against `v7` | 38% | 90% |

A likely explanation is as follows. Looking many steps ahead uses the actions that were stored after the current one. In precise handling, a good action is often followed by a stored fumble, so the good action gets blamed. When rewards are rare or late, looking one step ahead passes the news back too slowly. This explanation has not been tested directly.

Every version so far blends the distances into a single learning target using constants set by hand. Many of the 22 numbered versions changed those constants.

### 3.2 The imagined rollout is needed

Removing it from `v7` gave version `z4`:

| Task | With rollout | Without |
|---|---|---|
| Humanoid running | 8711 | 3160 |
| Humanoid walking | 449 | 133 |
| Cheetah | 2286 | 1335 |
| Peg insertion | 90% | 62% |

### 3.3 The door stopped working between `c11` and `c15`

- Versions `c1` to `c4`, `c7`, `c8` and `c11` solved it in every completed run (two runs each). `c10` and the earlier `pmcc_u` each solved it in one of two.
- `c15` and `v5` were at 0% in all three runs at 750,000 steps, when they were stopped. `v7` reached 0%, 0% and 19% after the full 2,000,000 steps. `v8`, `m1`, `v15` and `v16` reached 0% in all runs.
- `v6` is an exception: its one complete run reached 94%.

The cause is unknown. The changes between `c11` and `c15` that I confirmed in the code are how values are scaled, how old data is trusted, letting value learning shape the state, and an extra loss that recovers the action from two states. There may be others. The training settings of the runs also differ in places, so a comparison must fix those first.

### 3.4 The apple runs already grasp the apple

Earlier notes, including `EXPLORATION_EXPLOITATION_AND_HORIZON_AVERAGING.md`, say the policy stalls while touching the apple because it cannot grasp it. The reward code of the simulator says otherwise. An episode has 100 steps, and the reward is divided by 10:

| Stage | Highest possible episode score |
|---|---|
| Hand at the apple, no grasp | 10 |
| Apple grasped, not moved | about 20.3 |
| The one successful run | 71 (measured) |

Most failed runs end between 19 and 20.5, which is only possible if the simulator counts the apple as grasped for nearly the whole episode. That test is loose: it needs finger contact force within a wide angle, not a proven firm hold.

They stall because the next stage pays almost nothing at first. The target above the bowl is about 43 centimeters away. Moving the apple the first 10 centimeters raises the reward per step from about 2.03 to 2.07, or 2%. Dropping it lowers the reward from about 2 to 1. Holding still is the safe choice.

The one success (`v8`, second run) stayed near 19.5 until 1,750,000 steps and reached 88% success by 2,000,000. Once the bowl was found, learning the rest was fast. What is missing is reaching the bowl for the first time.

### 3.5 Problems in the experimental setup

1. **The simulator's collision memory overflows on the apple task.** Its default is 4,194,304 bytes. The largest amount requested was 28,596,440 bytes, in the successful run, which logged 49,872 overflow messages. Contacts can be lost when this happens. Two of three `v8` runs and two of three current `v22` runs are affected.
2. **The number of learning updates differs by task.** The claim of identical settings is therefore not yet true.

   | Tasks | This project | SimBaV2 |
   |---|---|---|
   | Eight standard tasks | 1 update per 8 steps | 1 per step |
   | ManiSkill3 robot tasks (`ms3_`) | 1 per 8 steps | 1 per 4 steps |
   | Robot hand tasks (`adroit_`) | 1 per 4 steps | 1 per 4 steps |

3. **Runs are stopped too early.** Of the 17 runs up to `v6` that solved the door, five were first seen succeeding after 500,000 steps, and two of those only at 1,500,000. Versions 19 to 21 were stopped before their door runs passed 500,000.
4. **Each version changes several things at once,** so a gain or loss cannot be traced to a cause.

### 3.6 A mismatch in the imagined rollout

The rollout ends by asking a separate network how good the final imagined state is under the current policy. That network is trained on the value of the action stored in memory, not the action the policy would take now (`pmcc_clean.py`, line 3023, where it shares the target built at line 2943). It therefore scores states by past behavior, including old and exploratory actions. The other document in this folder, `2026-12-29_FRAMEWORK_DEADLOCK_AUDIT_AND_BLUEPRINT.md`, found this, and I confirmed it in the code. The rollout supplies up to 65% of the policy's objective, so this is worth fixing. Its effect on results has not been measured.

## 4. The design

This section describes the complete design. Parts that still depend on an experiment are marked **undecided**.

### 4.1 State

Kept from `c11`.

- **Input:** the last 8 observations and 7 actions, normalized by running averages and clipped.
- **Memory:** two convolution layers of width 160 read the seven recent changes in observation together with the actions. They output 32 numbers describing hidden conditions, such as speed or body weight.
- **Situation:** a two-block network of width 256 reads the latest observation, its latest change, the last two actions and the memory. It outputs 64 numbers.
- The value and policy networks receive these 96 numbers plus the latest observation, its change and the last two actions.

**Why:** several tasks hide information that can be recovered only from recent history. Versions with this 8-step window do well on the walker and cheetah, but I found no test of other lengths.

### 4.2 Physics model

Kept from `c11`. Two copies of a two-block network of width 256 take the state and an action, and predict the next state, the reward, and whether the episode continues.

Loss weights, as in the current code: 1.8 for reconstructing observations, 1.5 for the next state, 1.0 for reward and 0.5 for continuation. The small extra loss in `c11`, which predicts the next change in observation from the memory, stays at its current weight of 0.6.

**Only these prediction losses shape the state.** Value learning does not. Letting it do so gave mixed results: removing that influence from `v7` raised humanoid running from 8711 to 9782 but lowered drawer opening from 67% to 35%. `c11` works without it, so the simpler choice is to leave it out.

### 4.3 Value

One pair of networks, each with two blocks of width 384. Each predicts a distribution over 101 value levels, as now. The learning target looks one step ahead:

```
target = reward + 0.99 × (1 if the episode continues, else 0) × V(next state)
V(s)   = value of the slow policy's action at s, from the slow value networks,
         as 0.75 × the lower of the two + 0.25 × their average
```

- The slow networks follow the trained ones at a rate of 0.005 per update.
- Episodes that end only because time ran out are treated as continuing.
- Each batch has 512 samples: 60% from recent data and 40% from everything stored, as now. "Recent" is the last 24,000 steps in total on every task, however many simulators run at once.

**Why one step:** it uses no later stored actions, so a later fumble cannot be blamed on an earlier good action. Section 3.1 shows its strength on precise handling.

### 4.4 State value used by the imagined rollout

A pair of networks predicts the value of a state alone. Its target is `V(s)` from section 4.3, which uses the action the policy would take now. This replaces the mismatched target described in section 3.6.

### 4.5 Policy

The policy outputs an average action and a spread for each joint.

1. **Value part.** The value of the policy's action from the networks in section 4.3, again 0.75 × the lower + 0.25 × the average.
2. **Imagined part.** Roll the physics model forward one, two and three steps, add up the predicted rewards, and finish with the state value. Weight the three results 0.35, 0.35 and 0.30.
3. **Mixing.** The imagined part gets the weight `Uv / (Uv + Up)`, limited to 65%. `Uv` is the squared disagreement between the two value networks. `Up` is the squared disagreement between the two physics copies, plus the state value networks' disagreement.
4. **Scaling.** Divide by the running range between the 5th and 95th percentile of the batch's values, and never by less than 1.
5. **Randomness.** Add one standard bonus for randomness, with its strength adjusted automatically toward the target already used in `c11`.

The objective is evaluated 75% at a randomly sampled action and 25% at the average action, as in `c11`.

**Why this scaling:** without the lower limit of 1, tiny differences are blown up when almost no reward has been found. This rule differs from `c11`, which allows division by as little as 0.05, so it is also a suspect if the door fails.

### 4.6 Data collection

- **First 4,000 steps:** smooth random actions.
- **All simulators after that:** the policy plus smooth noise, as now. The noise stays similar for between 1 and 16 steps, depending on the simulator.
- **Half of the simulators, undecided until section 6.4:** the same behavior up to a random point in the episode, chosen anywhere in its first 75%. From there:
  1. Choose how many joints to move, from one to all, with small numbers more likely. The chance of moving `n` joints is proportional to `1/n`. Then choose which joints at random.
  2. Shift the policy's average action for those joints by a fixed random amount for 8 to 32 steps. The size of the shift is the policy's current spread, but at least 0.3. The usual noise stays on top.
  3. Choose again and repeat until the episode ends.

Exploration changes only which data is collected. It adds nothing to the policy's objective.

**Why held motions:** in the apple task, actions are changes in joint position, so a constant shift gives a steady movement. That suits the missing step, which is to carry a grasped apple 43 centimeters.

**Why only some joints:** 14 of this robot's 25 joints are in the hands. Moving all joints at random would nearly always disturb the fingers and could drop the apple. With the rule above, about one motion in seven leaves every finger alone. The rule uses no knowledge of which joints are fingers, so it applies to every robot.

**Why 8 to 32 steps and at least 0.3:** the arm joints move at most 0.2 radians per step, so a shift of 0.3 moves a joint about 0.06 radians per step. Swinging an arm of roughly 45 centimeters by 43 centimeters takes about 1 radian, or 16 steps. The range covers half to twice that. The arm length is an estimate, and this range has not been tested on any task.

**Why start partway through the episode:** the robot must first reach and grasp the apple using what it has learned.

**Why to be cautious:** `v22` already switches to more persistent motions at a random point. It was still at 0% on the apple in all three runs at 500,000 of 2,000,000 steps. Held motions differ by not fading, moving fewer joints, and not being chosen by a value estimate that has never seen the bowl. The gain may be small.

### 4.7 Training loop

**The update rate is undecided.** The default is the present rate of one update per 8 steps. Section 6.2 tests one per 2 steps. Whichever wins is used on every task.

```
repeat until the step budget is used:
    collect one step from every simulator
    for each 8 steps collected (or 2, if the faster rate wins), one update:
        sample 512 transitions with their 8-step history
        update the state networks, physics model and state value
        update the value pair
        update the policy and the strength of the randomness bonus
        move the slow networks
```

### 4.8 What is left out

| Part | Evidence | Confidence |
|---|---|---|
| Hand-set blending of look-ahead distances | Trades handling against rare rewards (section 3.1) | High |
| Special rules for old crashes | Without them, `v7` rose from 4312 to 5685 on the walker and from 449 to 610 on humanoid walking, but fell from 67% to 33% on drawer opening | Medium |
| Pulling the policy toward stored actions | Adding it to `m1` gave `v11`: hopper fell from 1768 to 830 and peg insertion from 88% to 58%. `c1` and `c2` solved the door without it, but they used a batch of 8192 and far fewer updates, so that comparison is not clean | Medium |
| Curiosity bonus in the policy's objective | Removing it from `v7` changed most tasks little, but humanoid walking fell from 449 to 119 | Low, so recheck if humanoid walking fails |

### 4.9 Every setting, its source and its reason

"Inherited" means copied from `c11` or the current code. I found no experiment that tests it alone, so it is a working value and not a proven choice. Inherited settings stay fixed during the experiments, so they cannot explain a difference between arms.

**State and physics model**

| Setting | Value | Reason | Status |
|---|---|---|---|
| History | 8 steps | Long enough to infer speed and recent delays | Inherited |
| Memory output, situation output | 32 and 64 numbers, each scaled to a fixed length | A fixed length keeps imagined states from growing or shrinking | Inherited |
| Network widths | 160 memory, 256 state and physics, 384 value and policy | Fast to run | Inherited |
| Physics copies | 2 | The fewest that can show disagreement | Inherited |
| Imagined steps | 3 | `c3` with three steps scored 314 on humanoid walking, against 251 for `c4` with one | Tested on one task |
| Weights of the 1, 2 and 3-step results | 0.35, 0.35, 0.30 | Nearly equal, with slightly less for the least certain | Inherited |
| Loss weights | 1.8, 1.5, 1.0, 0.5, and 0.6 for the extra loss | Keep the losses at similar sizes | Inherited |
| Value learning shapes the state | No | Mixed results (section 4.2) | Tested |

**Value and policy**

| Setting | Value | Reason | Status |
|---|---|---|---|
| Look-ahead | 1 step | Section 3.1 | Tested |
| Value levels | 101, spaced finely near zero and widely far from it, covering about −22,000 to 22,000 | One range fits both small and large rewards | Inherited |
| Smoothing of the value target | 0.04 | Avoids overconfident predictions | Inherited |
| Mix of the lower and average value | 0.75 and 0.25 | Counters the habit of overestimating value, without being fully pessimistic | Inherited |
| Largest weight of the imagined rollout | 65% | Real data always keeps a say. `c11` also forces at least 15%, which is dropped so that a poor model can be ignored. | Upper limit inherited, lower limit is a new choice |
| Target of the state value | The current policy's action | Section 3.6 | New, untested |
| Scaling | 5th to 95th percentile range, at least 1 | Section 4.5 | New here, untested alone |
| Sampled and average action | 75% and 25% | The average action is the one tested, so it is trained directly too | Inherited |
| Gradients through the rollout | Pass through the imagined states, reduced by 15% at each later step. Later actions come from the slow policy. The physics model itself is not changed by the policy's update. | Limits errors that build up over the steps | Inherited |

**Randomness**

| Setting | Value | Reason | Status |
|---|---|---|---|
| Target randomness per joint | −0.56 − 0.06 × ln(number of joints), at least −0.70 | Slightly less randomness for robots with many joints | Inherited |
| Strength of the bonus | Starts at 0.015, kept between 0.0001 and 0.25 | Prevents it from vanishing or dominating | Inherited |
| Policy spread | Natural logarithm between −5 and 1.5, and at least 0.06 when collecting data | Collection never becomes fully repetitive | Inherited |

**Data and training**

| Setting | Value | Reason | Status |
|---|---|---|---|
| Batch | 512 | Fits many runs on one graphics card | Inherited |
| Recent and older data | 60% and 40% | Follows the current policy without forgetting | Inherited |
| Meaning of "recent" | Last 24,000 steps in total | Matches `c11` with 8 simulators, and removes the difference between tasks | Differs from `c11` on robot tasks, already used by the newest versions, untested alone |
| Storage | Every step of the run | Runs are short enough to keep everything | Inherited |
| Random first steps | 4,000 | Fills the first batches | Inherited |
| Optimizer | AdamW, weight decay 0.0001, and 0.00001 for the policy | Standard choice | Inherited |
| Learning rate | 0.0003, and 0.00018 for the state networks | The state should change more slowly than what depends on it | Inherited |
| Discount per step | 0.99 | Values about the next 100 steps | Inherited |
| Slow networks | 0.005, and 0.004 for the policy | Steadier targets | Inherited |
| Limit on gradient size | 10 | Protects against rare extreme batches | Inherited |
| Update rate | 1 per 8 steps | Undecided, section 6.2 | To be tested |

**Number of simulators.** This stays different between task groups: 8 for the standard tasks, 32 for the robot hand and 128 for the `ms3_` tasks, because those simulators run efficiently only in large groups. It must be reported openly. It changes how often each simulator contributes and how the noise is spread. The update rate and the meaning of "recent" are counted in total steps, so they do not depend on it.

## 5. The planned addition: a second value pair

**Undecided.** It is added only if the experiment in section 6.2 calls for it.

**What it is.** A second pair, identical in size, whose target looks up to 32 steps ahead along a stored sequence. It is the published Retrace method (2016), using the real action probabilities:

```
G(t)   = Q(t) + sum over k from 0 to 31 of  0.99^k × C(k) × D(t+k)
D(j)   = reward(j) + 0.99 × V(j+1) − Q(j)
C(k)   = c(t+1) × c(t+2) × ... × c(t+k),  with C(0) = 1
c(j)   = 0.95 × min(1, probability of the stored action under the policy now
                       ÷ its probability when it was collected)
```

`Q(j)` is this pair's own slow estimate for the stored state and action. The sum stops where the episode ends.

**Why this form.**
- Subtracting `Q(j)`, the value of the action actually taken, means a known fumble at step `j` is not blamed on step `t`.
- The product `C(k)` ends the look-ahead when a stored action no longer fits the policy.
- It has one constant, 0.95, in place of the roughly ten hand-set constants in the current code. Versions 18 to 22 are described as using Retrace, but they mix a few look-ahead sums with hand-set weights, without subtracting `Q(j)` or using the probability ratio.

**How it is used.** The policy, the state value and `V` in section 4.4 use the plain average of the two pairs. Each pair's own learning target uses only its own slow networks. The mix is fixed at one half each. This can do harm in both directions: the far pair may blur precise handling, and the near pair may hold back tasks with rare rewards. I considered adjusting it automatically by which pair better predicts realized rewards, and rejected that: one action changes the total reward by very little compared with the noise that follows it, so the adjustment would mostly follow noise.

**What must be stored.** The probability of each action at collection time. During held motions this is the probability under the shifted average action, which is known exactly. For the random first steps, set `c` to 0, so the look-ahead stops there.

**Held motions and look-ahead.** This is a partly unsolved conflict. A held motion is where a rare success may first appear, yet its actions are unlikely under the policy, so the look-ahead is cut short. Moving few joints helps: a shift equal to the policy's spread multiplies the ratio by about 0.6 for each moved joint, on average. Shifting many joints still ends the look-ahead almost at once. The news of a success then travels back mainly one step at a time, and faster as the policy learns to repeat the motion. The successful apple run needed under 250,000 steps to learn from the bowl once it was found, so this may be enough.

**Its known weakness.** With many joints, the probability ratio can fall quickly, so the look-ahead may end after a few steps and the second pair becomes a copy of the first. Record the average effective length, which is the sum of `C(k)`. If it is below about 5 steps on the walker, this form is not looking far ahead. In that case use the recent data only and set `c` to 0.95 there without the ratio, accepting some error from older actions.

**Cost.** Each update needs value estimates along whole sequences. Using 64 sequences of 32 steps keeps this to 2,048 states per update.

## 6. Experiments, in order

Rules for every experiment:

- Each arm uses three complete runs per task, and five on the walker. Three are not enough there: `c11` scored 2830, 1544 and 6224.
- Arms are compared with each other in the same setup, not with old numbers.
- "Clearly worse" means that the average falls by more than a quarter, or that most runs fall below the worst run of the arm being compared with.
- No run is stopped early because it has not succeeded yet.
- Only the change being tested differs.

### 6.1 Fix the setup

1. Set the simulator's `collision_stack_size` to 67,108,864 bytes for every `ms3_` task, and stop with an error if an overflow message still appears.
2. Save the policy at every evaluation. I found no saved policy from the successful apple run, so its behavior can no longer be examined.
3. Record during training: the average effective look-ahead, the size of the policy's gradient, the policy's spread and, on the apple, how often it is grasped and its closest distance to the bowl.
4. Write the design as its own file. Do not add it to `pmcc_clean.py`, where each version inherits hidden switches from up to a dozen earlier ones.

### 6.2 Build up from `c11` in steps

Use five tasks: walker, cart and pole, stack cube, door and humanoid running. Each arm is 17 runs, so five arms are 85 runs. Held motions are off.

| Arm | Change from the arm it builds on | Question |
|---|---|---|
| A | `c11` rerun, with one update per 8 steps on every task | Can the old results be reproduced? This is the control. |
| B | A, plus the state value fix, the new scaling, the common meaning of "recent", no forced 15% rollout weight, and no pull toward stored actions | Do the clean-ups do harm? |
| C | B, with the blended look-ahead replaced by one step | Does one step help handling, and what does it cost elsewhere? |
| D | C, plus the second value pair | Does it recover what C lost? |
| E | The better of C and D, with one update per 2 steps | Do faster updates help? |

Arm B groups five changes to limit the cost. If B is clearly worse than A on any task, test its five changes separately.

Old results, as a guide and not as pass marks:

| Task | `c11` | Best evidence for one step |
|---|---|---|
| Walker | 3533 | 551 (`z6`) |
| Cart and pole | 752 | 54 (`z6`) |
| Stack cube | 0% (two runs) | 91% (`x5`, two runs) |
| Door | 100% (two runs) | none |
| Humanoid running | 8746 | 6668 (`z6`) |

**Decisions:**

- **A does not open the door.** Its old runs used one update per 4 steps, so repeat it at that rate. If it still fails, the setup has changed and must be understood before going on.
- **C is not clearly worse than A on any task, and stacks cubes.** Use one pair. It is the simpler algorithm.
- **C is clearly worse on the walker or the cart, and D is not.** Use two pairs, provided D still stacks cubes.
- **D stacks cubes clearly worse than C, or is still clearly worse than A on the walker or cart.** An equal average is the wrong way to combine them. Stop and rethink before adding anything.
- **E is better on some task and clearly worse on none.** Use the faster rate everywhere. Otherwise keep one update per 8 steps.

If C loses on the walker or cart, also run C at the faster rate on those two tasks (8 runs). This shows whether one-step learning was only too slow, in which case the second pair is unnecessary.

**Why I expect C to fall short.** SimBaV2 also learns one step ahead, and on the standard tasks it already makes one update per step, twice the fast rate here. It still scored only 438 on the walker and 0 on the cart. It has no memory, so this is a hint and not proof.

### 6.3 If the door fails

- **It fails in B but not in A:** the cause is one of B's changes. The scaling rule and the missing pull toward stored actions are the first suspects.
- **It fails in C or D but not in B:** the cause is the look-ahead.
- **In either case,** the earlier break between `c11` and `c15` can be left alone, because the control already works.

### 6.4 Test held motions

The chosen design is run with and without held motions on the apple and box. Keep them only if at least two of three apple runs succeed or the box clearly improves, and none of the five tasks in 6.2 gets clearly worse.

If the apple still fails, check the recorded distance to the bowl. If the apple never gets near it, exploration is the problem. If it gets near but the policy does not learn from it, value learning is the problem.

### 6.5 Freeze and compare

1. Freeze the code and settings.
2. Run every existing task.
3. Run about ten tasks that were never used for design, once.
4. Compare with PPO, SimBaV2, TD-MPC2 and DreamerV3, each at its authors' recommended settings. Report computing time as well as score.

## 7. Expected results

These are judgments, not measurements.

| Task | Chance of passing | Reason |
|---|---|---|
| Stack cube | High with one pair, less certain with two | One-step versions reach 88% to 100% |
| Humanoid running | Fairly good | Most versions reach 8000 to 9500, though one of three one-step runs collapsed to 2235 |
| Door | Fairly good | Many early versions solved it, but the later failure is unexplained |
| Walker, hopper, cart and pole | Low with one pair, better with two | Section 3.1 |
| Humanoid walking, side peg, box | Uncertain | Results vary widely between runs |
| Apple | Low to uncertain | One success in 24 complete runs of versions 7 and later |

## 8. What is new here, and what is not

The parts are known: one-step value learning, Retrace, short imagined rollouts, percentile scaling and persistent exploration all exist in published work. The intended contribution is a general algorithm that performs well across very different tasks with one group of settings.

A possible scientific result is the reversal in section 3.1. To support it, change only one property within a single task, for example by hiding the speeds or making the reward rare in cube stacking, and show that the best look-ahead distance flips.

## 9. Relation to the other document in this folder

`2026-12-29_FRAMEWORK_DEADLOCK_AUDIT_AND_BLUEPRINT.md` reached several of the same conclusions independently: write a clean new file, use true Retrace with real action probabilities, use one standard randomness term, and do not stop runs early.

The two differ in these ways:

- **Apple.** It says the policy hovers without grasping. Section 3.4 shows that the score requires a grasp, so its proposal to reward new grasp states targets a stage that is already passed.
- **Number of changes.** It proposes about eight changes together, including finer value levels, a different weight normalization, removing recent actions from the policy's direct input, a pull toward better candidate actions, and a separate curiosity value. Some may help, but this design adds none of them until a test calls for it.
- **Look-ahead.** It replaces one-step learning with Retrace in a single pair. This design keeps a one-step pair, because that is what has been shown to stack cubes, and adds Retrace beside it only if needed.
