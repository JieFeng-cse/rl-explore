# Learning continuous control from interaction

*29 December 2026, revised 30 December 2026 for version 10*

We want one learning algorithm, with one group of settings, that learns any continuous control task from its own interaction. The algorithm in this report has four parts, each with one job. The state holds what the outcome depends on. The value says what the policy that runs would earn. The policy follows the value. Exploration reaches states the policy would not reach by itself. Two conditions apply to all four parts. Each part needs enough updates, and what a part has learned must not be undone while the other parts keep changing.

The tenth version of the algorithm was frozen and then run on tasks no version had been tried on. On a scale where 1 means solved, it scores 0.59 on 15 such held-out tasks and 0.72 on 9 tasks used during development. The held-out tasks it solves include hammering a nail with a 26-joint hand and poking a cube with a tool, and a 61-joint humanoid learns to walk. Three limits remain. Version 10 learns more slowly than version 8 on three tasks. It ends at 0% success on three tasks. The comparison with published methods is unfinished, and no part has yet been removed alone from version 10.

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

The report follows that view. Section 2 describes the algorithm part by part. Section 3 reports the frozen version on development and held-out tasks. Section 4 gives the evidence for each part, which comes from earlier versions. Section 5 shows how the parts depend on each other. Section 6 lists what is open and what the next version changes.

## 2. The algorithm

The algorithm repeats four stages (Figure 1). It collects experience with exploration, records it together with a mark on every exploratory action, learns a state, a value and a policy from the record, and deploys slowly changing copies of what it learned.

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

Each run is tested on 16 episodes without exploration. To put tasks on one scale, the score is the success rate where the task reports one, and otherwise the return scaled between a random policy and a fixed reference return. So far 55 runs of version 10 have finished, on 9 development and 15 held-out tasks. The 11 remaining tasks, which include the door and cube tasks of Section 4, have no finished run.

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

## 4. Evidence for each part

The evidence for the parts comes from earlier versions, in which one thing at a time was changed. Version 10 contains all of these parts, and none of them has yet been removed from it alone (Section 6).

### 4.1 State: the history and the direct input are both needed

In an earlier version, removing the history reduced the Walker score from 4,158 to 1,248. Forcing all information through the learned state, without the direct input, reduced the Humanoid score from 7,109 to 904.

### 4.2 Value: the target decides which of two opposite tasks is solved

Opening a door and stacking a cube punish opposite errors of the value target. The cube punishes a target that follows the recording through a later twitch. The door punishes a target that overrates a lucky find, because the latch is found rarely and mostly by chance. Versions with other targets solved one task and failed the other (Table 8).

| Value target | Door opened | Cube stacked |
|---|---|---|
| Multi-step targets mixed with fixed weights | 100% | 0% |
| Retrace (Munos et al., 2016), which adds corrections along the recording | 4% | 88% |
| One-step target with frequent critic updates | 100% | 100% |
| λ-return with the weight of Table 2, version 8 | 97% | 94% |

*Table 8. Test success after 2 million steps. The versions differ in more than the target, and the Retrace runs also had a quarter of the critic updates.*

With Retrace the predicted door return reached 3,171 where 2,000 is the largest return that can occur. Its corrections add up along the sequence and nothing bounds them. The λ-return is an average at every step, and its predicted door returns ended at 1,797 and 1,865.

On tasks with late reward the λ-return improves on the one-step target. In one version it raised Walker from 1,345 to 2,797 and Hopper from 1,600 to 2,266. A control that draws the same chunks and sets every weight to 0 scored 499 on sparse Cartpole against 734, lower in all three runs.

### 4.3 Speed: the update rate mattered more than the reach of the target

We expected sparse and delayed rewards to require multi-step targets. With the one-step target and four times as many updates of every part, sparse Cartpole rose from 307 to 754 and Hopper from 387 to 1,581. Most of that gain remained when only the critics received the extra updates, at 696 and 1,600. One-step learning was slow, not broken, and the value was the part that lagged.

### 4.4 Stability: a lost skill has different causes in different runs

Several runs learned a gait and lost it late in training. For two of them we exchanged the actor, the encoder and the input scaling between the best earlier checkpoint and the final one (Table 9).

| Parts taken from the earlier checkpoint | Hopper | Walker |
|---|---|---|
| All | 3,200 | 3,260 |
| None, the final policy | 378 | 230 |
| Actor only | 3,218 | 816 |
| Encoder and input scaling only | 362 | 4,428 |

*Table 9. Restoring one part recovers the skill, and the part differs between the two runs. Return on 32 test episodes.*

On Hopper the actor had moved. On Walker the final actor was the best one tested, and what it reads had moved. These two results led to the averaged actor and to slow copies of everything the policy reads (Section 2.6). In version 10 the three Walker runs end at 3,208, 3,172 and 4,221, against 1,394, 1,638 and 874 in version 8.

### 4.5 Exploration: a trained policy corrects added noise

A humanoid had learned to grip an apple and slide it toward a bowl without lifting it. Six ways of adding noise to its actions moved the apple by at most 0.3 cm. Holding a few joints, without any further training, lifted the apple above 8 cm in 14.8% of episodes, up from 0%. In training the effect of held joints is not separated from other changes, and some runs without them also placed the apple. Version 10 places it in 94%, 88% and 100% of test episodes.

Version 8 also has finished runs on manipulation tasks that version 10 has not yet reached (Table 10).

| Task, 2 million steps | Proximal Policy Optimization | SimBaV2 | Version 8 |
|---|---|---|---|
| Door opening | 97% | 47% | 97% |
| Cube stacking | 0% | 0% | 94% |
| Arm picks up a cube | 0% | 34% | 88% |
| Arm pulls a cube with a tool | 0% | 15% | 94% |
| Arm pushes a T-shaped block | 0% | 2% | 75% |

*Table 10. Test success of the final policy. The published methods are averaged over 2 or 3 runs and see only the current reading. Version 8 has two runs on the door and one on each other task.*

## 5. How the parts work together

### 5.1 A loop in which each part limits the next

The four parts form a loop (Figure 5). The policy can only climb what the value shows. The value can only judge actions that the data contain and that the state tells apart. The data contain only what the policy and its exploration reach. No part can do better than what it receives, so the weakest part sets the score of the whole algorithm, and which part is weakest depends on the task. The door and the cube showed the value target, the apple showed exploration, and Walker showed the stability of what the policy reads.

The loop also shows why the parts must agree on one policy. Every run contains three policies. The collecting policy is the actor with exploration added. The valued policy is the one whose future reward the target describes. The deployed policy is the averaged actor alone, the one we test. Learning works while the three stay close, and most failures we diagnosed are a gap between two of them (Table 11).

[Figure 5. The four parts as a loop. Each arrow names how one part limits the next. The green line in each box is the trade-off that part holds. See the PDF for the drawing.]

| Gap | What we measured |
|---|---|
| The value describes the collecting policy, not the deployed one. | Cube stacked in 0% with fixed multi-step targets. Door return predicted at 3,171 with Retrace. |
| The collecting policy cannot move away from the deployed one. | Six kinds of added noise moved the apple by at most 0.3 cm. |
| The deployed policy changes, and the value is still judged on stored data that contain the earlier successes. | Of 18 runs that lost more than half of their best score, the predicted return did not fall in 16. |

*Table 11. Failures read as a gap between two of the three policies.*

The first two rows pull in opposite directions. Exploration needs the collecting policy to differ from the deployed one, and the value needs to know what the deployed policy would earn. The mark on exploratory actions lets both hold. The collecting policy may differ, and the target knows where.

### 5.2 Each part holds a trade-off

A fixed setting buys more of one goal by giving up some of another. The design eases each trade-off in one of two ways. Either another part pays the cost, or a rule decides case by case where a setting used one number for every sample (Table 12).

| Part | Two goals | What eases the trade-off |
|---|---|---|
| State | Information against stability | The raw reading enters next to the state, and what the policy reads has slow copies. |
| Value target | Reach against describing the policy | The weight c follows the recording only while it behaves like the policy. |
| Value updates | Progress per collected step against computing time | Extra updates go to the critics only. |
| Policy | Speed against keeping a skill | The averaged actor is deployed. Version 10 pays for this in speed (Section 3.4). |
| Exploration | New states against usable data | A few joints are held while the others follow the policy, and the move is marked. |

*Table 12. The trade-off inside each part and the change that eases it.*

### 5.3 The part that limits learning changes during a run

[Figure 6. What happened in 145 finished runs of 18 earlier versions on four tasks. A run learned the task if it reached a quarter of the best score any run reached. It lost the skill if it ended below half of its own best score. See the PDF for the drawing.]

A run passes through three phases, and a different part limits each. In the first the task has to be found, and the score stays near its starting level. 40 of the 145 runs never left this phase. Finding can come very late. In the box run of version 8, success was 0% through 1.25 million steps and 94% at the end. In the second phase the score rises, and the value limits it. The data show a success first, then the value, then the deployed policy. In the third phase the skill has to be kept. 18 of the 105 runs that learned a task lost it, 12 of them on Hopper, and the critics did not report the loss because the stored experience still contained the successful episodes.

A final score mixes the three phases. A run that never started and a run that learned and lost can end with the same number. Version 10 moved the balance between the last two phases. It keeps more and learns more slowly.

## 6. What is open and what version 11 changes

| Open question | Evidence | Next step |
|---|---|---|
| Which brake causes the slowdown of version 10. | Three tasks in Table 7. The causes were read from the code and not measured. | Change one setting at a time on those tasks and on three tasks that test late stability. |
| Whether each part is needed in version 10. | The comparisons of Section 4 are from earlier versions. Most mechanisms added later were tested only together. | 21 variants of version 10 that each remove one part are defined. One run of one variant has finished. |
| How version 10 compares with published methods. | One baseline with one run per task. | Finish five baselines with three runs each, and check the baseline's hammer result. |
| Three tasks at 0% success. | Section 3.5. | More runs on the box task, which earlier versions solved in about half of their runs. |
| Noisy final scores. | One humanoid run swings between 1,119 and 6,742 with unchanged weights. | Report the mean of the last three checkpoints, or test on more episodes. |

*Table 13. Open questions and the step that would answer each.*

Version 11 is training now and has no finished run. It keeps one group of settings and changes three things. The averaging weight shrinks only when the return of the simulators that collect with little noise has stopped rising, and it recovers gradually. A small averaging weight no longer reduces how far each policy step moves. The exploratory moves no longer lower the value of the states they pass through, and the pulls toward better actions are loosened on tasks with several stages.

Two cautions apply to version 11. It changes twelve settings at once, so its result cannot be assigned to one cause unless the changes are also run one at a time. It was designed after the held-out results of version 10 were seen, so the 16 held-out tasks are no longer unseen for it. A claim of generality for version 11 needs new held-out tasks.

## 7. Takeaways

One group of settings carries over to unseen tasks. Frozen before the test, version 10 scores 0.59 on 15 held-out tasks against 0.72 on the tasks it was developed on, and it solves held-out tasks with an arm, a hand and a tool.

Each of the four parts and each of the two conditions showed itself in a measurement. The history and the direct input carry the state. The value target must describe the policy that runs, which is one rule for the weight c and not a choice of how many steps to look ahead. Frequent critic updates gave the largest single gain. A trained policy corrects added noise, so exploration has to take some joints out of its control. A learned skill can be lost through the actor or through what the actor reads.

The parts form a loop, and the weakest part sets the score. Version 10 shows this for the two conditions. The change that keeps a gait is the same change that slows learning, and version 11 is an attempt to keep the first without the second. Until its changes are tested one at a time and the baselines are finished, the results in this report describe what one frozen version does, not why each of its parts is there.
