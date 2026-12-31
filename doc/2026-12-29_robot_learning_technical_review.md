# Learning continuous control from interaction

*29 December 2026, revised 31 December 2026 for versions 11 and 12*

We want one learning algorithm, with one group of settings, that learns any continuous control task from its own interaction. The algorithm in this report has four parts, each with one job. The state holds what the outcome depends on. The value says what the policy that runs would earn. The policy follows the value. Exploration reaches states the policy would not reach by itself. A run has to find the task, learn it and keep it, and a different part limits each of these three phases.

Three versions are reported. Version 10 was frozen and then run on tasks no version had been tried on. On a scale where 1 means solved, it scores 0.59 on 15 such held-out tasks and 0.72 on 9 tasks used during development. It keeps a skill well and learns slowly. Version 11 stops the smoothing of the tested policy from slowing learning and scores 0.82 on the same 9 development tasks. Version 12 replaces the rules that adapt during a run with fixed numbers. It keeps skills as well as any version, and it scores 0.62 against 0.75 for version 11 on the 33 tasks both have run, because six tasks are no longer found or are learned more slowly.

Three lessons hold across the versions. One number cannot serve two phases. A quantity that sets the size of a training signal has to be measured where the signal is used. A change is tested only when it is made alone, on the tasks where the old design was working.

## 1. The goal and the view we take

The goal is generality. A method for continuous control is usually strong on one family of tasks, such as walking or arm manipulation, and each family is tuned separately. We want one algorithm that needs no knowledge of the task and no change of settings between tasks.

Tasks are hard for different reasons, and each reason puts a demand on a different part of a learning algorithm (Table 1).

| What makes a task hard | Example from our tasks | Part that must handle it |
|---|---|---|
| One sensor reading does not show everything. | A walker whose velocities are hidden. The same pose can mean falling or recovering. | State |
| Reward comes late, or a success is fragile. | A hopper paid every 50 steps. A stacked cube that one twitch knocks off. | Value |
| The action has many dimensions. | A humanoid with hands, 61 joints. | Policy |
| The policy never visits the states it needs. | A humanoid that grips an apple and never lifts it. | Exploration |

*Table 1. Four sources of difficulty and the part of the algorithm each one falls on.*

Our view is that these are four jobs inside one learning loop, not four problems that need four algorithms. If every part does its job, improving the policy is hill climbing. The parts learn at the same time, each from what the others currently produce, and that adds two conditions. The first is speed. A part improves only when it is updated, and a part with too few updates holds back every part that depends on it. The second is stability. A skill that works now rests on parts that keep changing, and it is lost if one of them moves faster than the others can follow.

Seen over time, the same view gives three phases. A run first has to find the task, which means that its data must contain a success. It then has to learn the task, which needs speed. Finally it has to keep the task, which needs stability. Section 6 uses the four parts and the three phases as a frame in which every finding of this report has a place.

The report follows that view. Section 2 describes the algorithm part by part. Section 3 reports the frozen version 10 on development and held-out tasks. Section 4 reports versions 11 and 12. Section 5 gives the evidence for each part, which comes from earlier versions. Section 6 is the framework. Section 7 lists what is open, and Section 8 the takeaways.

## 2. The algorithm

The algorithm repeats four stages (Figure 1). It collects experience with exploration, records it together with a mark on every exploratory action, learns a state, a value and a policy from the record, and deploys slowly changing copies of what it learned. This section describes version 10. Section 4.1 lists what versions 11 and 12 change.

[Figure 1. The learning loop. Exploration exists only in stage 1 and is marked in stage 2, so stage 3 can separate it from the policy's own behavior. See the PDF for the drawing.]

Figure 2 shows stage 3. The main structural rule is the dashed line. The encoder is trained only by prediction. The critics and the actor read the state but cannot change it.

### 2.1 State: a history encoder trained by prediction

The encoder turns recent interaction into a state z. Its input is the last 15 changes of the sensor readings together with the actions taken, summarized by three convolution layers that look only at the past. The state has two parts. The motion part is computed from the history alone, so it has to encode how the body moves and how it responds to actions. The situation part combines the history with the direct input u, which holds the current reading, its last change and the last two actions. The critics and the actor receive u next to z, so the raw reading is never lost.

The encoder is trained together with a predictive model. Given the state and an action, the model predicts the next state, the reward and whether the episode ends. Training rolls the model through 3 recorded actions and compares each predicted state with the state computed from the real continuation. Prediction gives the state a training signal on every step, including the long early phase with little reward. We keep two copies of the model that differ only in their random start. Where they disagree, the data has not yet taught the model that situation.

[Figure 2. Information flow in one update. Black arrows carry values, green arrows carry training signals, and dashed arrows pass values without a training signal. See the PDF for the drawing.]

### 2.2 Value: two critics with frequent updates

A critic estimates the return after taking action a in state s. It outputs probabilities over 201 return levels on a compressed scale, so one group of settings covers tasks whose returns differ by five orders of magnitude. We train two critics that differ only in their random start. The lower of the two sets the training target, which counters the upward drift of an estimate that learns from its own predictions. The gap between the two measures how unsure the value is, and the target, the actor and exploration all use it.

The critics get 4 updates for every update of the actor and the model. They must be accurate before the actor can use them, and extra updates cost computing time but no extra interaction.

### 2.3 The value target follows the recording only where it behaves like the policy

The target for a recorded action is its reward plus a discounted estimate of what follows. Two answers to what follows are available. The first is the critics' own estimate V of what the policy would earn from the next state. The second is what the recording actually earned from there, which is the target G of the next recorded action. The target blends the two with a weight c.

    G_t = r_t + 0.99 [ (1 − c_t+1) V_t+1 + c_t+1 G_t+1 ]

This is the λ-return of TD(λ), applied to stored experience. With c at 0 it is the one-step target, which never trusts the recording past one action and carries a late reward back only one step per update. With c near 1 it carries a late reward back many steps in one update, and it also treats everything the exploring robot did afterwards as if the policy had done it. The stacked cube shows the cost. After a good placement an exploratory twitch knocks the cube off, the target follows the recording through the twitch, and the placement is given the return of a fallen cube.

The weight is therefore set step by step by one question: would the policy have taken the next recorded action (Table 2)?

| Next recorded action | Weight c |
|---|---|
| Random action from the 4,000 warm-up steps, or the first action of a marked exploratory move | 0 |
| The episode ended before it | 0 |
| Any other action | m × exp(−0.6 × max(0, d − 0.85)) |

*Table 2. How the weight is set. The distance d compares the recorded action with the policy's current mean action, in units of the policy's spread. The ceiling m is 0.90 where the two critics agree and rises toward 0.965 where they disagree.*

An action within the policy's own spread keeps the full weight. At a distance of 2 spreads the weight is half the ceiling. The distance uses the current policy, so old recordings stop matching it and their targets shorten on their own. Because every step of the target is a weighted average, the target cannot exceed the largest return that can occur. The rule uses no probability ratios, because they shrink to near zero with 20 to 60 joints. It is a heuristic and carries no guarantee of converging to the policy's true value.

Two details complete the target. Inside a marked move the target continues in a limited way. A recording that did better than the critics expected passes through at up to 88%, and one that did worse passes through at 50%. Only half of each batch uses this target, drawn as chunks from the most recent steps. The other half is drawn from all stored experience and uses the one-step target, because old experience rarely matches the current policy. Measured during training, a reward enters the target with noticeable weight over 3 to 5 steps. Longer delays are bridged by repeated updates.

### 2.4 Policy: one actor that climbs the value

The actor maps s to the mean and the spread of a Gaussian over actions. The mean is a linear map of the direct input plus a residual network, which gives a feedback controller from the first update. The actor is trained to raise a score that blends two estimates of the same action.

    J = (1 − w) Q + w L

Q is the critics' estimate, weighted toward the lower critic. L is a lookahead that rolls both model copies 3 steps from the action and sums the predicted rewards. The weight w is at most 0.65. The lookahead counts more where the critics are unsure and less where the models are unsure. A second small actor that reads only z chooses the later actions inside the lookahead, so the lookahead never feeds the main actor inputs it has not seen. The actor is also pulled toward recorded actions that turned out better than the critics expected, and a randomness bonus keeps its spread from collapsing.

### 2.5 Exploration: only while collecting, and always marked

Exploration must give the value new experience without distorting it. Novelty is never added to the reward, and every deliberate exploratory move is marked in the record so the target treats it separately (Table 2). The parallel simulators share the work in three groups (Table 3).

| Share of simulators | Behavior | Purpose |
|---|---|---|
| Half | Policy plus noise that persists over several steps. | Sustained deviations move a body further than noise redrawn at every step. |
| A quarter | Policy plus one fifth of the noise. | Long stretches close to the policy, where c stays high. Their returns show how the policy itself is doing. |
| A quarter | Policy with one fifth of the noise. When the body has stalled, a few joints are held at a fixed command for 12 to 20 steps while the others keep following the policy. | Reaching states the policy actively steers away from. |

*Table 3. Division of data collection.*

The third behavior exists because a trained policy senses added noise and corrects it. Holding a few joints removes them from that feedback while the remaining joints keep doing their work. Which joints to hold is chosen among four random candidates. The preferred one leads to the least familiar predicted readings, and candidates that the critics expect to lose clear value are rejected.

### 2.6 Keeping what was learned: slow and averaged copies

The policy that is tested is not the network being trained. The actor's optimizer keeps a fast copy that takes the raw steps and an averaged copy. The averaged copy defines V in the target and is the policy we test, and a penalty limits how far the fast copy moves from it. The share of each new step that enters the average is the averaging weight. Versions 9 and 10 let it shrink over time, so a finished policy stays steady, and restore it when the predicted value jumps. The encoder, the critics and the scaling of the readings have slow copies as well, so nothing the tested policy reads can jump.

### 2.7 What we build on

None of the parts is new on its own. The contribution is the combination and the rules that connect the parts (Table 4).

| Source | What we take and what we change |
|---|---|
| Soft Actor-Critic (Haarnoja et al., 2018) | An actor with a randomness bonus, two critics, learning from stored experience. It is the base. |
| SimBa and SimBaV2 (Lee et al., 2025) | Residual blocks with normalization, running input scaling, bounded weight norms. We add a history input and bound each weight row at twice its starting norm. |
| DreamerV3 (Hafner et al., 2023), TD-MPC2 (Hansen et al., 2024), value expansion (Feinberg et al., 2018) | Returns as categories on a compressed scale, a predictive model in the learned state, scoring an action with a short model rollout. We do no planning when acting. |
| TD(λ) (Sutton, 1988), Q(λ) (Watkins, 1989), generalized advantage estimation (Schulman et al., 2016) | The λ-return and cutting it at actions the policy would not take. Only the rule that sets the weight at each step is ours. |
| Schedule-free optimization (Defazio et al., 2024) | An optimizer that keeps an averaged copy of the weights. We let the averaging weight depend on the state of learning. |
| Random network distillation (Burda et al., 2018), Go-Explore (Ecoffet et al., 2021) | A novelty signal, used only to choose exploratory moves. Novelty never enters the value or the policy. |

*Table 4. Prior work behind each part of the design.*

## 3. Version 10 on development and held-out tasks

### 3.1 Protocol

The benchmark has 35 tasks. 19 are development tasks that were run while the design changed. 16 are held-out tasks chosen so that no version of the algorithm had ever been run on them. The settings of version 10 were committed before the first held-out run, and every task uses the same settings. The tasks cover walking and running bodies, a 61-joint humanoid with hands, arm manipulation, dexterous hands, and tasks with hidden velocities or delayed reward. Budgets range from 0.5 to 2 million steps.

Each run is tested on 16 episodes without exploration. To put tasks on one scale, the score is the success rate where the task reports one, and otherwise the return scaled between a random policy and a fixed reference return. So far 55 runs of version 10 have finished, on 9 development and 15 held-out tasks. The 11 remaining tasks, which include the door and cube tasks of Section 5, have no finished run.

### 3.2 Version 10 keeps most of its score on tasks it was not designed on

| Task group | Version 10 | Runs | SimBaV2 with history | Runs |
|---|---|---|---|---|
| 9 development tasks | 0.72 | 26 | 0.48 | 7 |
| 15 held-out tasks | 0.59 | 29 | 0.06 | 15 |
| All 24 tasks | 0.67 | 55 | 0.19 | 22 |

*Table 5. Score over all runs of a group, as the mean of the middle half of the runs.*

The held-out score is 0.59 against 0.72 on the development tasks. Five held-out tasks end above 0.9 in every finished run: an arm picking and placing an object, an arm standing a peg upright, a finger turning a spinner, a hand hammering a nail and an arm poking a cube with a tool, the last two with one run each. The 61-joint humanoid learns to walk, and its walking score was still rising when the 2 million steps ended. On its door task it reaches 0.56 of the reference return in one run. Over all 55 runs, 82% reach at least a quarter of the full score at some point, and those runs end at 93% of their own best score on average. Figure 3 shows every task and Table 6 every run.

[Figure 3. Final score of version 10 on each task. Bars are the mean over runs and open circles are single runs. Diamonds are one run of SimBaV2 given the same history input. See the PDF for the drawing.]

| Task | Million steps | Measure | Version 10, each run | SimBaV2 with history |
|---|---|---|---|---|
| Cartpole with sparse reward | 0.5 | return | 722 / 703 / 647 | 742 |
| Cheetah with hidden physics | 0.5 | return | 1,098 / 1,385 / 2,467 | 1,230 |
| Hopper paid every 50 steps | 0.5 | return | 1,726 / 2,725 / 2,941 | 379 |
| Humanoid walking (MuJoCo) | 1 | return | 5,200 / 7,916 / 3,568 | 4,500 |
| Humanoid places an apple in a bowl | 2 | success rate | 0.94 / 0.88 / 1.00 | no run |
| Humanoid carries a box | 2 | success rate | 0.00 / 0.00 | no run |
| Arm opens a drawer | 0.5 | success rate | 1.00 / 1.00 / 1.00 | 1.00 |
| Arm inserts a peg | 0.5 | success rate | 0.44 / 0.75 / 0.00 | 0.44 |
| Walker with hidden velocities | 0.5 | return | 3,208 / 3,172 / 4,221 | 1,488 |
| 61-joint humanoid walks | 2 | return | 681 / 433 | 44 |
| 61-joint humanoid climbs stairs | 2 | return | 56 / 183 | 48 |
| 61-joint humanoid balances on a board | 2 | return | 146 | 58 |
| 61-joint humanoid opens a door | 2 | return | 341 | 14 |
| Arm stands a peg upright | 2 | success rate | 1.00 / 0.94 / 0.94 | 1.00 |
| Arm pokes a cube with a tool | 2 | success rate | 1.00 | 0.00 |
| Three fingers turn a valve | 2 | success rate | 0.00 | 0.31 |
| Hand hammers a nail | 2 | success rate | 1.00 | 0.00 |
| Hand moves a ball | 2 | success rate | 0.31 | 0.00 |
| Dog trots | 2 | return | 668 | 173 |
| Acrobot swings up | 1 | return | 414 / 382 / 402 | 327 |
| Finger turns a spinner | 0.5 | return | 955 / 978 / 981 | 0 |
| Arm fits a wrench onto a peg | 1 | success rate | 0.00 / 0.00 / 0.00 | 0.00 |
| Arm picks and places an object | 1 | success rate | 1.00 / 1.00 / 1.00 | 0.75 |
| Ant, hidden velocities, late reward | 1 | return | 806 / 1,401 / 775 | 34 |

*Table 6. Final test result of every finished run. Return is the mean of 16 test episodes after dropping the best and worst quarter. The first 9 tasks are development tasks and the other 15 are held-out.*

### 3.3 The comparison with a published method is preliminary

The baseline in Figure 3 is SimBaV2 with the same 16-step history and the same persistent noise as our algorithm, so that the comparison is not decided by the history input. It has one run per task, fewer parallel simulators and a smaller batch than version 10, and its flat result on the hammer task looks like a fault. Four more baselines are planned and have no finished runs: Proximal Policy Optimization with and without history, plain SimBaV2 and MR.Q.

### 3.4 Version 10 holds a gait better than version 8 and learns more slowly

[Figure 4. Test score during training for versions 8 and 10 on four development tasks. Thick lines are the mean over runs and thin lines are single runs. Version 8 was run for 300,000 steps. See the PDF for the drawing.]

| Task, at 300,000 steps | Measure | Version 8 | Version 10 |
|---|---|---|---|
| Arm inserts a peg | success rate | 0.67 | 0.06 |
| Cartpole with sparse reward | return | 826 | 653 |
| Cheetah with hidden physics | return | 1,784 | 1,255 |
| Walker with hidden velocities | return | 1,302 | 3,692 |

*Table 7. Mean over three runs, or two for version 8 on Cartpole.*

The two versions differ mainly in the averaging weight of Section 2.6. Version 8 held it fixed. Versions 9 and 10 let it shrink, and that is what holds the walking gait. The weight also shrinks while a policy is still improving, because the signal that restores it reacts to a sudden jump of the predicted value and not to a steady climb. A small weight then slows learning itself. With the pull toward the averaged copy, the share of each policy step that survives falls from 0.80 at the full weight to about 0.2 at the weights seen late in a run. These causes were read from the code and the result files. Their separate effects have not been measured.

### 3.5 Failures and cautions

Three tasks end at 0% success: a humanoid carrying a box (two runs), an arm fitting a wrench onto a peg (three runs) and three fingers turning a valve (one run). Version 8 carried the box in 94% of test episodes in its one run, and earlier versions solved that task in about half of their runs.

Three results need care. The ant task with hidden velocities pays about 990 for doing nothing, so returns of 806, 1,401 and 775 show little learning. The hand moving a ball succeeded at two of its nine checkpoints, so its final 0.31 is not a stable result. Sixteen test episodes give a noisy score on tasks where some episodes fall. One humanoid run swings between 1,119 and 6,742 with unchanged weights.

## 4. Versions 11 and 12: faster, then simpler

Version 10 keeps skills and learns slowly (Section 3.4). Version 11 was built to restore the speed. Version 12 was built to remove rules, because versions 10 and 11 carry about 118 hand-set numbers and many of them were chosen after looking at single runs. Both versions use one group of settings for every task. Both were designed after the held-out results of version 10 were seen, so those 16 tasks are no longer unseen for them. As of 31 December 49 runs of version 11 and 67 runs of version 12 have finished. Version 11 has one run on most tasks, and version 12 has three runs on the short tasks and one on the long ones.

### 4.1 What each version changes

| Setting | Version 10 | Version 11 | Version 12 |
|---|---|---|---|
| Averaging weight of the tested policy | Shrinks over time. Restored when the predicted value jumps. | Shrinks only when the return of the low-noise simulators has stopped rising. Recovers gradually. | Fixed. The collecting policy is an average of the actor with weight 0.005. The tested policy is a slower average with weight 0.001. |
| What a small weight does to learning | The share of each policy step that survives falls from 0.80 to about 0.2. | The share is 0.87 at every weight. | Nothing. The tested copy is only read. |
| Actor learning rate | 0.0003 | 0.00045 | 0.0003 |
| Ceiling of the weight c in the value target | 0.90 to 0.965, by how much the critics disagree | As in version 10 | Fixed at 0.92 |
| When joints are held | When the body has stalled | When the body has stalled, 0 to 1.3% of steps | On a fixed schedule, 5.3 to 5.8% of steps on most tasks |
| Number that divides the value term of the actor | The smaller of two measures of how much the value differs across stored states | As in version 10 | The larger of two such measures |
| Hand-set numbers | About 118 | About 118, plus those of the new rules | About 105. The stated goal was 30. |

*Table 8. The main differences between the three versions. Version 11 changes 12 settings of version 10, and version 12 changes at least 17 things of version 11.*

### 4.2 Version 11 scores highest, and version 12 is level with version 10 on the development tasks

| Task group | Version 10 | Version 11 | Version 12 | Runs |
|---|---|---|---|---|
| 9 development tasks run by all three | 0.72 | 0.82 | 0.73 | 26 / 19 / 22 |
| 15 tasks held out for version 10 | 0.59 | 0.53 | 0.48 | 29 / 20 / 25 |
| All 24 tasks run by all three | 0.67 | 0.71 | 0.61 | 55 / 39 / 47 |
| 33 tasks run by versions 11 and 12 | no result | 0.75 | 0.62 | 48 / 56 |

*Table 9. Score over all runs of a group, as the mean of the middle half of the runs. Only version 10 saw the held-out tasks before its settings were fixed.*

Version 11 gains on the development tasks and loses on the tasks that were held out for version 10. Version 12 is below version 11 in every group. Figure 5 shows where. The three versions agree on most manipulation tasks, and the differences sit in a few tasks. Version 11 gains on peg insertion, the cheetah and the wrench task. Version 12 loses the two humanoid tasks of DeepMind Control, the hand that rotates a cube, and part of Hopper, Acrobot and peg insertion. The 61-joint humanoid walks only in version 10, at returns of 681 and 433 against 83 and 51 in the single runs of versions 11 and 12. Without that task, versions 10 and 11 are level on the held-out group at 0.57.

[Figure 5. Final score of the three versions on each task, as the mean over the finished runs. Scores above 1 are drawn at 1. See the PDF for the drawing.]

### 4.3 Version 11 restores the speed and gives back part of the hold

| Task, at 300,000 steps | Measure | Version 8 | Version 10 | Version 11 | Version 12 |
|---|---|---|---|---|---|
| Arm inserts a peg | success rate | 0.67 | 0.06 | 0.85 | 0.15 |
| Cartpole with sparse reward | return | 826 | 653 | 738 | 568 |
| Cheetah with hidden physics | return | 1,784 | 1,255 | 2,189 | 1,580 |
| Hopper paid every 50 steps | return | not listed | 2,319 | 2,842 | 1,396 |
| Walker with hidden velocities | return | 1,302 | 3,692 | 1,533 | 3,165 |

*Table 10. Mean over three runs, or two for version 8 on Cartpole.*

Version 11 removes the brakes of Section 3.4. The averaging weight shrinks only when the return has stopped rising, and a small weight no longer reduces how far a policy step moves. Peg insertion reaches 0.85 at 300,000 steps against 0.06, and ends at 1.00, 0.88 and 1.00. The arm fits the wrench onto the peg in one of two runs, a task no earlier version had solved. The price is on Walker, where version 11 is back near version 8 at 300,000 steps and its three runs end at 3,517, 3,139 and 1,463. One Cartpole run held 700 to 733 for 250,000 steps and fell to 345 at the last test. Version 11 changes 12 settings at once, so neither the gains nor the losses can be assigned to one change.

### 4.4 Version 12 keeps skills with a fixed average and loses ground earlier in the run

Version 12 has no rule that changes the averaging weight during a run. On the 24 common tasks its runs that reach a quarter of the full score end at 96% of their own best score, against 93% for version 10 and 90% for version 11. Walker is at 3,165 after 300,000 steps and the three Cartpole runs end at 789, 799 and 785. The rules that shrank and restored the weight in versions 9 to 11 were therefore not needed to keep a skill. A fixed, slow copy that is only read is enough.

The loss is earlier in the run. On the same tasks 66% of the runs of version 12 reach a quarter of the full score, against 82% and 85% (Table 11).

| Task | Measure | Version 11 | Version 12 | Reading |
|---|---|---|---|---|
| Humanoid walks (DeepMind Control) | return | 875 | 3 | Never found. One run each. |
| Humanoid runs (DeepMind Control) | return | 428 | 2 | Never found. One run each. |
| Hand rotates a cube | success rate | 0.62 | 0.00 | Learns not to drop the cube, then stops improving. |
| Acrobot swings up | return | 288 / 392 | 132 / 108 / 226 | Learns from the start, about three times more slowly. |
| Hopper paid every 50 steps | return | 3,058 / 3,259 / 2,714 | 1,254 / 3,068 / 409 | One run is stuck near 380 from 100,000 steps on. |
| Arm inserts a peg | success rate | 1.00 / 0.88 / 1.00 | 1.00 / 0.00 / 0.56 | Slow. Two runs were still rising at the end. |

*Table 11. The tasks on which version 12 ends below version 11. Each run is listed.*

Version 12 is at least as good elsewhere. The dog trots at 784 against 480, the humanoid places the apple in 88% of test episodes against 62%, and most solved manipulation tasks are unchanged. A large part of the removed rules was therefore unnecessary.

### 4.5 Why version 12 dropped: one cause is pinned down

The actor is trained on four terms: the value, the randomness bonus, a penalty that keeps the trained copy near the averaged copy, and a pull toward recorded actions that did better than expected. Only the value term is divided by a scale, so that one group of settings covers tasks whose returns differ by orders of magnitude. Version 11 divides by the smaller of two measures of how much the value differs across the stored states. Version 12 divides by the larger (Table 12).

| Task | Divisor, version 11 | Divisor, version 12 | Actor step, version 11 | Actor step, version 12 |
|---|---|---|---|---|
| Hand rotates a cube | 15 | 1,301 | 0.79 | 0.09 |
| Finger turns a spinner | 0.27 to 0.39 | 79 to 100 | 0.90 | 0.18 |
| Acrobot swings up | 14 to 38 | 20 to 42 | 0.21 | 0.13 |
| Hopper paid every 50 steps | 383 to 492 | 154 to 381 | 0.56 | 0.53 |

*Table 12. The divisor of the value term and the size of the actor's step as a share of its normal size, recomputed from saved runs.*

On the hand task early random play drops the cube and earns penalties near −1,200 to −1,800. They stay in the stored experience for the whole run, so the divisor stays near 1,300 while a good rotation differs from a bad one by a few units. The value term becomes about 85 times weaker than in version 11, the other three terms win, and the actor's step shrinks to 0.09 of its normal size. The same large divisor appears on the spinner, which is solved anyway. A slow actor is harmless when the task is easy to finish and harmful when fine improvement is needed after a large early penalty.

The old rule cannot simply come back, because it fails in the opposite case. When most stored states sit on a solved plateau, the smaller measure collapses. On Cartpole the divisor of version 11 falls to 2.2, the actor's training signal spikes, and that is the run that ended at 345. Both rules measure how much the value differs across states. The actor needs to know how much the value differs across the actions it can choose in one state. No rule for that has been tested in training. The first candidate, the difference between the value of a sampled action and of the mean action, was checked by derivation and by a small simulation and fails, because at a peak it pushes the spread of the policy down to its lower limit.

The divisor does not explain the other drops. It is unchanged on Acrobot and Hopper and small on the humanoid tasks. Four further changes are suspects, and none has been run alone on the tasks that dropped.

| Change in version 12 | What we measured | What it can explain |
|---|---|---|
| The noise estimate is clipped on one side only. | It is 52 times larger on the hand task. The pull opens only above 2.5 times this estimate, so its mean weight is 0 to 0.003. | The pull is switched off in practice, and the check that refuses harmful held-joint moves almost never refuses. |
| Joints are held on a fixed schedule. | 5.3 to 5.8% of steps against 0 to 1.3%. Of 9 peg runs with held joints 4 are slow, and of 3 runs without them none is. | Peg insertion, and possibly the humanoid tasks. |
| The ceiling of the weight c is fixed at 0.92. | Table 14. | The stuck Hopper run. |
| The running scale of the sensor readings no longer clips outliers. | On the hand task the scale of three touch readings is 900 to 18,000 times larger than in version 11, and that of the cube position 9 to 20 times. | Possibly the hand task. The scale may also be large because the cube keeps falling. |

*Table 13. Suspected causes that are not yet tested alone.*

| Task, final return | Version 12 | Version 12 with the one-step target |
|---|---|---|
| Hopper paid every 50 steps | 1,254 / 3,068 / 409 | 2,618 / 3,335 / 3,296 |
| Walker with hidden velocities | 4,867 / 1,902 / 2,969 | 1,649 / 2,061 / 2,032 |
| Cartpole with sparse reward | 789 / 799 / 785 | 742 / 289 / 742 |

*Table 14. A fixed ceiling helps two tasks and hurts one, and the one-step target does the opposite. Three runs each.*

| Task, success rate | Version 12 | Without the pull | Without held joints | Without the lookahead |
|---|---|---|---|---|
| Arm inserts a peg | 1.00 / 0.00 / 0.56 | 1.00 / 0.25 / 1.00 | 1.00 / 0.94 / 0.88 | 0.88 / 0.62 / 0.12 |
| Arm fits a wrench onto a peg | 0.00 / 0.75 / 0.31 | 0.00 / 0.00 / 0.00 | 0.00 / 0.19 / 0.00 | no run |

*Table 15. One part removed from version 12, three runs each. The lookahead is the 3-step model rollout of Section 2.4.*

Removing the pull changes little on peg insertion, which is expected from a mechanism whose weight is near zero, so that comparison says nothing about whether an active pull helps. The wrench task is the exception, at 0% in all three runs without the pull, and three runs cannot separate that from chance. The two humanoid tasks of DeepMind Control are unexplained. Nothing is numerically wrong in those runs. Version 11 was also flat until 150,000 steps on walking and 400,000 on running and then took off, in one run each. The suspects are the fixed averaging weight, the five to nine times more steps with held joints, and chance.

### 4.6 Version 12 on five new unseen tasks

| Task | Million steps | Measure | Version 12, each run | SimBaV2 with history |
|---|---|---|---|---|
| Humanoid stands up from the floor | 0.5 | return | 254,353 / 237,204 / 219,555 | 152,323 |
| Arm places a sphere in a bin | 2 | success rate | 0.94 | 0.00 |
| Four-legged body escapes rough terrain | 0.5 | return | 80 / 180 / 72 | 23 |
| Arm picks an object out of a bin | 0.5 | success rate | 0.00 / 0.00 / 0.00 | 0.00 |
| 61-joint humanoid carries a package | 2 | success rate | 0.00 | no run |

*Table 16. Five tasks no version had been run on before version 12. The return on the terrain task is out of 1,000.*

Version 12 solves two of the five and stays near zero on three. The standing return is above the reference return of 180,000. With 11 runs this is a first look and not a measure of generality.

### 4.7 What these comparisons can and cannot say

The comparison between versions 11 and 12 shows where the scores differ. It cannot say why, for three reasons. At least 17 things changed together. The three largest drops rest on one run per version, and on peg insertion and Acrobot the gap between the versions is smaller than what three runs per version detect reliably. The parts that were removed alone from version 12 were removed on easy and medium tasks, not on the tasks that dropped. The count of numbers is also not what was claimed. Version 12 moved many numbers from the settings into the code, and it holds about 105 of them in 1,631 lines against a stated 30 in 600.

## 5. Evidence for each part

The evidence for the parts comes from earlier versions, in which one thing at a time was changed. Versions 10 and 11 contain all of these parts. The parts that were removed alone from version 12 are in Section 4.5.

### 5.1 State: the history and the direct input are both needed

In an earlier version, removing the history reduced the Walker score from 4,158 to 1,248. Forcing all information through the learned state, without the direct input, reduced the Humanoid score from 7,109 to 904.

### 5.2 Value: the target decides which of two opposite tasks is solved

Opening a door and stacking a cube punish opposite errors of the value target. The cube punishes a target that follows the recording through a later twitch. The door punishes a target that overrates a lucky find, because the latch is found rarely and mostly by chance. Versions with other targets solved one task and failed the other (Table 17).

| Value target | Door opened | Cube stacked |
|---|---|---|
| Multi-step targets mixed with fixed weights | 100% | 0% |
| Retrace (Munos et al., 2016), which adds corrections along the recording | 4% | 88% |
| One-step target with frequent critic updates | 100% | 100% |
| λ-return with the weight of Table 2, version 8 | 97% | 94% |

*Table 17. Test success after 2 million steps. The versions differ in more than the target, and the Retrace runs also had a quarter of the critic updates.*

With Retrace the predicted door return reached 3,171 where 2,000 is the largest return that can occur. Its corrections add up along the sequence and nothing bounds them. The λ-return is an average at every step, and its predicted door returns ended at 1,797 and 1,865.

On tasks with late reward the λ-return improves on the one-step target. In one version it raised Walker from 1,345 to 2,797 and Hopper from 1,600 to 2,266. A control that draws the same chunks and sets every weight to 0 scored 499 on sparse Cartpole against 734, lower in all three runs.

### 5.3 Speed: the update rate mattered more than the reach of the target

We expected sparse and delayed rewards to require multi-step targets. With the one-step target and four times as many updates of every part, sparse Cartpole rose from 307 to 754 and Hopper from 387 to 1,581. Most of that gain remained when only the critics received the extra updates, at 696 and 1,600. One-step learning was slow, not broken, and the value was the part that lagged.

### 5.4 Stability: a lost skill has different causes in different runs

Several runs learned a gait and lost it late in training. For two of them we exchanged the actor, the encoder and the input scaling between the best earlier checkpoint and the final one (Table 18).

| Parts taken from the earlier checkpoint | Hopper | Walker |
|---|---|---|
| All | 3,200 | 3,260 |
| None, the final policy | 378 | 230 |
| Actor only | 3,218 | 816 |
| Encoder and input scaling only | 362 | 4,428 |

*Table 18. Restoring one part recovers the skill, and the part differs between the two runs. Return on 32 test episodes.*

On Hopper the actor had moved. On Walker the final actor was the best one tested, and what it reads had moved. These two results led to the averaged actor and to slow copies of everything the policy reads (Section 2.6). In version 10 the three Walker runs end at 3,208, 3,172 and 4,221, against 1,394, 1,638 and 874 in version 8.

### 5.5 Exploration: a trained policy corrects added noise

A humanoid had learned to grip an apple and slide it toward a bowl without lifting it. Six ways of adding noise to its actions moved the apple by at most 0.3 cm. Holding a few joints, without any further training, lifted the apple above 8 cm in 14.8% of episodes, up from 0%. In training the effect of held joints is not separated from other changes, and some runs without them also placed the apple. Version 10 places it in 94%, 88% and 100% of test episodes.

Version 8 also has finished runs on manipulation tasks that version 10 has not yet reached (Table 19).

| Task, 2 million steps | Proximal Policy Optimization | SimBaV2 | Version 8 |
|---|---|---|---|
| Door opening | 97% | 47% | 97% |
| Cube stacking | 0% | 0% | 94% |
| Arm picks up a cube | 0% | 34% | 88% |
| Arm pulls a cube with a tool | 0% | 15% | 94% |
| Arm pushes a T-shaped block | 0% | 2% | 75% |

*Table 19. Test success of the final policy. The published methods are averaged over 2 or 3 runs and see only the current reading. Version 8 has two runs on the door and one on each other task.*

## 6. A framework for the findings

The findings of this report fit one picture with two axes. Over time, a run has to find the task, learn it and keep it. Across the algorithm, four parts form a loop in which each limits the next. A failure is placed by naming the phase in which the run stopped and the part that limited that phase. Two rules then explain why a fix in one place broke something in another.

### 6.1 A run has to find the task, learn it and keep it

A run passes through three phases, and a different part limits each (Figure 6). In the first the task has to be found, and the score stays near its starting level. Finding can come very late. In the box run of version 8, success was 0% through 1.25 million steps and 94% at the end. In the second phase the score rises. The data show a success first, then the value, then the deployed policy, so the value and the size of the policy step set the pace. In the third phase the skill has to be kept while training goes on.

[Figure 6. The three phases of a run, the part that limits each, and the measurements that showed it. See the PDF for the drawing.]

[Figure 7. What happened in 145 finished runs of 18 earlier versions on four tasks. A run learned the task if it reached a quarter of the best score any run reached. It lost the skill if it ended below half of its own best score. See the PDF for the drawing.]

Earlier versions show how often each phase fails (Figure 7). 40 of the 145 runs never left the first phase. 18 of the 105 runs that learned a task lost it, 12 of them on Hopper, and the critics did not report the loss because the stored experience still contained the successful episodes.

A final score mixes the three phases. A run that never started and a run that learned and lost can end with the same number. Measured separately, the three versions of this report are each strong in a different phase, and none is strong in all three (Table 20).

| Version | Find: runs that reach a quarter of the full score | Learn: peg success at 300,000 steps | Learn: cheetah return at 300,000 steps | Keep: final score as a share of the best score of the run |
|---|---|---|---|---|
| Version 10 | 82% | 0.06 | 1,255 | 93% |
| Version 11 | 85% | 0.85 | 2,189 | 90% |
| Version 12 | 66% | 0.15 | 1,580 | 96% |

*Table 20. The three phases measured separately. Find and keep are over the 24 tasks run by all three versions, with 55, 39 and 47 runs.*

### 6.2 The parts form a loop in which each limits the next

Within each phase the four parts form a loop (Figure 8). The policy can only climb what the value shows. The value can only judge actions that the data contain and that the state tells apart. The data contain only what the policy and its exploration reach. No part can do better than what it receives, so the weakest part sets the score of the whole algorithm, and which part is weakest depends on the task. The door and the cube showed the value target, the apple showed exploration, and Walker showed the stability of what the policy reads.

The loop also shows why the parts must agree on one policy. Every run contains three policies. The collecting policy is the actor with exploration added. The valued policy is the one whose future reward the target describes. The deployed policy is the averaged actor alone, the one we test. Learning works while the three stay close, and most failures we diagnosed are a gap between two of them (Table 21).

[Figure 8. The four parts as a loop. Each arrow names how one part limits the next. The green line in each box is the trade-off that part holds. See the PDF for the drawing.]

| Gap | What we measured |
|---|---|
| The value describes the collecting policy, not the deployed one. | Cube stacked in 0% with fixed multi-step targets. Door return predicted at 3,171 with Retrace. |
| The collecting policy cannot move away from the deployed one. | Six kinds of added noise moved the apple by at most 0.3 cm. |
| The deployed policy changes, and the value is still judged on stored data that contain the earlier successes. | Of 18 runs that lost more than half of their best score, the predicted return did not fall in 16. |
| The stored experience describes policies that no longer run. | In version 12, penalties from early random play hold the divisor of the actor's value term at 1,301 for a whole run. In version 11, a solved plateau that fills the store drops it to 2.2. |

*Table 21. Failures read as a gap between policies.*

The first two rows pull in opposite directions. Exploration needs the collecting policy to differ from the deployed one, and the value needs to know what the deployed policy would earn. The mark on exploratory actions lets both hold. The collecting policy may differ, and the target knows where. The last row is a gap in time. A statistic taken over all stored experience describes the history of the run and not the policy that is being improved now.

### 6.3 One number cannot serve two jobs

A fixed setting buys more of one goal by giving up some of another. The design eases each trade-off in one of two ways. Either another part pays the cost, or a rule decides case by case where a setting used one number for every sample (Table 22).

| Part | Two goals | What eases the trade-off |
|---|---|---|
| State | Information against stability | The raw reading enters next to the state, and what the policy reads has slow copies. |
| Value target | Reach against describing the policy | The weight c follows the recording only while it behaves like the policy. |
| Value updates | Progress per collected step against computing time | Extra updates go to the critics only. |
| Policy | Speed against keeping a skill | The averaged actor is deployed. In version 10 the averaging weight also set the speed of learning (Section 3.4). Versions 11 and 12 separate the two. |
| Exploration | New states against usable data | A few joints are held while the others follow the policy, and the move is marked. |

*Table 22. The trade-off inside each part and the change that eases it.*

Versions 10 to 12 add a sharper form of the same point. Each large loss came from one number that was asked to do two jobs, and each job belongs to a different phase or a different kind of task (Table 23). The number was right for one job and wrong for the other, and tuning it only moved the failure.

| Number | Its two jobs | What failed | Way out |
|---|---|---|---|
| Averaging weight, version 10 | Smooth the tested policy. Set how far each policy step moves. | The weight shrank while the policy was still improving. Peg success at 300,000 steps was 0.06 against 0.85 once the two were separated. | Separate them. Done in versions 11 and 12. |
| Divisor of the actor's value term | Cover the return scales of different tasks. Keep the value above the other terms inside one task. | The larger measure is set by old penalties: actor step at 0.09 on the hand task. The smaller measure collapses on a solved plateau: Cartpole run at 345. | Measure the difference across actions in one state. Not yet tested. |
| Ceiling of the weight c, version 12 | Carry a late reward back quickly. Describe the policy that runs. | Fixed at 0.92, one Hopper run stays at 409. With the one-step target, Walker and Cartpole fall (Table 14). | A rule per step, as in Table 2. To be tested again in version 12. |
| Noise estimate, version 12 | Decide when a recorded action was better than expected. Decide when a held-joint move is harmful. | Rare large surprises raised it 52 times on the hand task. The pull closed and the check stopped refusing. | Clip both sides, and give each use its own estimate. Not yet tested. |
| Schedule of held joints, version 12 | Reach new states. Leave data that the policy can learn from. | On a fixed schedule 4 of 9 peg runs are slow, and none of 3 without held joints. | Hold joints only when the body has stalled, as in versions 10 and 11. |

*Table 23. Five numbers that each served two jobs, and what happened.*

### 6.4 A scale has to be measured where it is used

Three of the failures of version 12 are the same mistake in three places. The divisor of the value term, the noise estimate and the scale of the sensor readings are all running statistics that set the size of a training signal. Each was measured over data that does not match its use. The divisor was measured across states and used to compare actions. The noise estimate was measured on recorded returns and used to compare two predictions of the critics. The scale of the readings was measured over the whole run, including a cube in free fall, and used to read a cube held in the hand.

The two families of statistic fail in opposite cases. A statistic built on the median ignores up to half of the data, so it collapses when more than half of the data is the same, which is a solved plateau. A statistic built on the range or the mean of squares follows rare extremes, so it is set by old penalties. Choosing between them trades one failure for the other. The lasting fix is to measure the quantity that the signal needs. A rule that looks like a patch can be a small estimator of such a quantity, and removing it without a replacement moves the failure to other tasks.

## 7. What is open

| Open question | Evidence so far | Next step |
|---|---|---|
| Whether versions 11 and 12 really differ on humanoid walking. | One run per version. Version 11 was flat until 150,000 steps. | Eight runs of each to 500,000 steps, and count how many take off. |
| Which change caused each drop of version 12. | Only the divisor is pinned down, and only from saved runs. | First restore everything together on the three worst tasks. If the score returns, take the restorations away one at a time. |
| What should divide the actor's value term. | Both rules fail, in opposite cases. The first replacement fails in simulation. | Record the candidate measures during the next runs without using them, and choose from the record. |
| Whether the pull and the held joints are needed. | The pull is switched off in version 12. Held joints slow peg insertion. | Repair the noise estimate, confirm that each mechanism is active, then remove it. Delete it if nothing changes. |
| How the algorithm compares with published methods. | One baseline with one run per task. | Finish five baselines with three runs each. |
| Whether versions 11 and 12 are general. | Both were designed after the held-out results. Version 12 has 11 runs on five new tasks. | Choose new held-out tasks before the next version is frozen. |
| Tasks that stay at 0%. | The humanoid carries the box in none of four runs of versions 10 to 12. Earlier versions did in about half of their runs. | At least five runs per version on the box task. |
| Noisy final scores. | One humanoid run swings between 1,119 and 6,742 with unchanged weights. Walker swings by about 1,500 between neighbouring tests. | Report the mean over the last tenth of training. On tasks that are either stuck or solved, count the runs above a fixed line. |

*Table 24. Open questions and the step that would answer each.*

The plan for the next version follows from this table. It starts from the fixed averaging of version 12, which is simpler and keeps skills. It restores from version 11 only what a single-change run shows to be needed. Every later removal is made alone, with five runs, on a fixed group of tasks that includes the hard cases of this report: the hand that rotates a cube, humanoid walking, Acrobot, the delayed Hopper, sparse Cartpole and peg insertion.

## 8. Takeaways

About the algorithm.

1. One group of settings carries over to unseen tasks. Frozen before the test, version 10 scores 0.59 on 15 held-out tasks against 0.72 on the tasks it was developed on.
2. A run has to find, learn and keep a task, and a different part limits each phase. A final score mixes the three, so they should be reported separately. Version 10 is strongest at keeping, version 11 at learning, and no version is strong in all three.
3. The value target must describe the policy that runs. This is one rule for the weight c and not a choice of how many steps to look ahead. It decides whether the cube is stacked in 0% or in 94% of test episodes.
4. Updates of the critics matter more than the reach of the target. Four times the critic updates raised sparse Cartpole from 307 to 696 with a one-step target.
5. A trained policy corrects added noise, so exploration has to take some joints out of its control. Noise moved the apple by 0.3 cm, and held joints lifted it in 15% of episodes.
6. Keeping a skill needs a slow copy of the policy and of what the policy reads, and nothing more. With a fixed average and no rule that adapts it, version 12 ends at 96% of the best score of each run, against 93% and 90% for the versions with such rules.
7. Smoothing must not set the speed of learning. Separating the two raised peg success at 300,000 steps from 0.06 to 0.85.
8. A scale has to be measured where it is used. A divisor measured across stored states shrank the actor's step to 0.09 of its normal size on one task and let the signal spike on another.

About the method.

9. A rule that looks like a patch can be an estimator the algorithm needs. Remove it only together with a replacement that measures the same quantity.
10. One change per run. Version 11 changed 12 settings and version 12 at least 17, and the three largest drops of version 12 still have no proven cause.
11. Test a removal where the removed part was working. The two scale rules of version 12 were designed on the failures of version 11 and never checked on its successes.
12. Check that a mechanism is active before judging it. The pull had a weight near zero, so the run without it could not show anything.
13. Count the numbers that are really there. Version 12 was described with 30 hand-set numbers and holds about 105.
14. Three runs are too few for tasks that are either stuck or solved, and one final test is too noisy. Use more runs, count the runs above a line, and average the end of training.

The three versions together give the current state. Version 10 is the only one with a clean held-out result. Version 11 has the highest score, at 0.71 on the 24 common tasks against 0.67 and 0.61. Version 12 is the simplest and shows which rules can go. The next version should combine the fixed averaging of version 12 with scales that are measured where they are used, one change at a time.
