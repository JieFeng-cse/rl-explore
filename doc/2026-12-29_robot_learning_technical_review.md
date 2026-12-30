# Learning continuous control from interaction

*29 December 2026, revised 30 December 2026*

We want one learning algorithm, with one group of settings, that learns any continuous control task from its own interaction. Our starting claim was that this needs two things done well. The agent needs a state that holds everything the decision depends on, which we also call the representation, and it needs a value estimate that judges each action fairly. The results support both and add to them. The algorithm has four parts, each with one job. The representation holds what the outcome depends on. The value describes what the policy that runs would earn. The policy follows the value. Exploration reaches states the policy would not reach by itself. Two conditions apply to all four parts. Each part needs enough updates, and what a part has learned must not be undone while the other parts keep changing. The state is learned only by predicting what happens next. The value is learned from a target that follows recorded experience while the robot acted like its policy and stops at exploratory actions.

With the same settings, the algorithm opens a door in 3 of 3 runs and stacks a cube in 2 of 2 runs. Proximal Policy Optimization and SimBaV2 stack the cube in none. In one version, following recorded rewards for a few steps doubled the average score on a walking task with hidden velocities, from 1,345 to 2,797 over three runs each, with a wide spread between runs. The most recent version did not keep that gain. With the multi-step target it still opens the door, in 100% and 94% of test episodes in its two finished runs, and stacks the cube in 94% in its one finished run. It also solves two humanoid tasks on which both published methods score 0%, placing an apple in a bowl in 100% and carrying a box in 94% of test episodes, one finished run each. Three questions remain open. A learned gait is sometimes lost late in training. We cannot yet say which change solved the apple task. Every task so far shaped the design, so generality is untested.

Taken together, the results give one picture of how the parts work (Section 6). The four parts form a loop in which each one limits the next. Each part holds a trade-off between two goals. The largest gain came from giving the critics more updates. Further gains came from a rule that decides, for each recorded step, how far the target follows the recording.

## 1. Motivation

Current methods for continuous control are each strong on one family of tasks. Our own earlier versions showed the same pattern on two manipulation tasks, and the reason for it shaped the whole design.

The versions differ in the value target. The critic is the network that estimates the future reward of an action, and the value target is the number it is trained to predict for a recorded action. There are two standard ways to build it. The one-step target uses one recorded reward and then the critic's own estimate V of the next state.

    r_t + 0.99 V_t+1

The multi-step target uses n recorded rewards, each discounted by 0.99 per step, and only then the critic's estimate.

    r_t + 0.99 r_t+1 + … + 0.99^(n−1) r_t+n−1 + 0.99^(n) V_t+n

The multi-step target carries a late reward back to an early action in one update. Its cost is that all n recorded steps were taken by the exploring robot, not by the current policy.

| Version | How the value target is built | Door opened | Cube stacked |
|---|---|---|---|
| First version | Multi-step targets of several lengths, mixed with hand-set weights | 100% | 0% |
| Intermediate versions | A mix of a few multi-step targets, with other changes | 0 of 15 runs | 83% |
| Current code, Retrace | Retrace target, defined below, over up to 64 steps | 4% | 88% |
| Current code, one-step | One-step target | 100% | 100% |

*Table 1. Until the last row, every version solved one of the two tasks and failed the other. Success of the final policy after 2 million steps.*

Both failures come from the same place, the value target. A multi-step target assumes the recording shows what the policy would do after the first action. During exploration it does not, and the two tasks expose two different errors.

Stacking fails when the target follows the recording through bad luck. A stacked cube is fragile. After a good placement, almost any exploratory twitch knocks the cube off. A multi-step target follows the recording through that twitch and gives the placement the return of a fallen cube. The value learns that placing is worthless, and the policy stops placing. In a matched earlier comparison, one-step variants stacked the cube in 88% and 94% of trials where the multi-step variant stacked none.

The door fails when the repair for that blame overshoots. The Retrace target is the published repair. It starts from the one-step target and adds a correction from the next recorded step.

    G_t = r_t + 0.99 [ V_t+1 + c_t+1 ( G_t+1 − Q_t+1 ) ]

Here G at the next step is the Retrace target of the next recorded action, Q is the critic's current estimate for that same action, and c is a weight between 0 and 1. The correction is the amount by which the recording did better or worse than the critic expected for the action that was actually taken. If that action was a twitch and the critic already rates it low, the correction is near zero and the earlier placement is not blamed. The Retrace version accordingly stacks the cube in 88% of trials.

The weakness is that the corrections add up along the sequence. The target is no longer an average of returns that can occur, and nothing bounds it. On the door, the latch is found rarely and mostly by chance, so a few recordings do far better than the critic expected. The predicted return reached 3,171 while only 3% of collection episodes succeeded. The true return cannot exceed 2,000. The policy then follows a value that promises more than it can deliver. This part is less certain than the stacking part, because the Retrace runs also had a quarter of the critic updates. The door failures of the intermediate versions were never explained, and those runs used a simulator wrapper with a fault at episode resets.

The one-step target avoids both errors because it never follows the recording past one action. It pays for that on tasks with late rewards. The goal is therefore a target that follows the recording only where the recording behaves like the policy, and that stays an average of returns that can occur. Section 4.3 builds it from the λ-return of TD(λ).

We start from a simple view of where the difficulty sits. Improving a policy is hill climbing once two things are in place.

The first is a good representation. The state the agent decides from must contain what the outcome depends on. A single sensor reading often does not. In our Walker task the velocities are hidden, so the same pose can mean falling or recovering.

The second is a good value. The estimate of future reward must be fair to each action. It must not reward luck, it must not blame a good action for a later exploratory mistake, and it must carry news of a late reward back to the action that earned it.

These two explain most of our results. The door and the cube were failures of the value target. The remaining results add two more parts and two conditions that apply to every part.

The third part is a policy that follows the value. The actor climbs the critics' estimate, blended with a short lookahead through a learned model. When the actor inside that lookahead was fed inputs it had never seen, the lookahead overrated poor actions on 73% of tested Hopper states (Section 4.4).

The fourth part is exploration that reaches new states. A humanoid that grasped an apple did not lift it in the version measured in Section 4.5, because the trained policy corrects every noise we add to its actions. The value then never sees the experience that would improve it.

The first condition is speed. Every part improves only when it is updated. The largest single gain came from updating the critics four times as often (Section 5.2).

The second condition is stability. What a part has learned must not be undone while the other parts keep changing. On Hopper a working gait was lost, and restoring the earlier actor alone recovered it. On Walker the final actor was the best one tested, and the gait was lost because the encoder and the input scaling had moved under it (Section 5.3).

Table 2 lists the failures we met and the design choice each one led to. Section 6 returns to how the parts and the conditions fit together.

| Part or condition | What goes wrong without it | Design choice |
|---|---|---|
| Representation | One reading does not show velocities, delays or the effect of the last action. | An encoder reads a short history of readings and actions (Section 4.1). |
|  | Reward is rare early in training, so reward alone cannot teach a state. | The state is trained only to predict the next state, reward and episode end. |
| Value | An estimate trained on its own predictions drifts upward. | Two critics, and the lower one sets the target (Section 4.2). |
|  | Reward arrives late. Our Hopper task pays every 50 steps. | The target follows recorded rewards for several steps (Section 4.3). |
|  | Recorded experience contains exploratory mistakes. Following through them blames the earlier action. | A weight c stops the target at actions the policy would not take. |
|  | Returns range from 0.01 to 3,000 across tasks. | Returns are predicted as categories on a compressed scale. |
| Policy | Inside the lookahead the actor was fed inputs it had never seen, and poor actions were overrated. | A second actor that reads only the state chooses the actions inside the lookahead (Section 4.4). |
| Exploration | Exploratory actions distort the value. | Exploration acts only during data collection and is marked in the record (Section 4.5). |
|  | A trained policy corrects added noise, so new states are never reached. | A few joints are held at a fixed command while the others follow the policy. |
| Speed | A critic with too few updates is not accurate when the actor uses it. | The critics are updated more often than the actor (Section 4.2). |
| Stability | Later updates move the actor away from a working skill. | A slow copy of the actor is deployed, and a penalty limits how far the trained actor moves from it (Section 4.4). |
|  | The input scaling jumps while the networks move slowly. | Everything the deployed policy reads has a slow copy (Section 4.6). |

*Table 2. Each design choice answers a failure of one of the four parts or of one of the two conditions.*

## 2. What we build on

None of the parts is new on its own. The contribution is the combination and the rules that connect the parts. Table 3 lists the sources.

| Source | What we take | What we change |
|---|---|---|
| Soft Actor-Critic (Haarnoja et al., 2018) | An actor with a randomness bonus, two critics, learning from stored experience. | The base everything else is added to. |
| SimBa and SimBaV2 (Lee et al., 2025) | Residual blocks with layer normalization, running input scaling, bounded weight norms. | We add a history input. We bound each weight row at twice its starting norm, because forcing unit norm inflated one layer tenfold. |
| DreamerV3 (Hafner et al., 2023) and TD-MPC2 (Hansen et al., 2024) | Returns and rewards as categories on a compressed scale. A predictive model in the learned state. | No planning when acting. The model shapes the state and gives a 3-step lookahead during training. |
| Model-based value expansion (Feinberg et al., 2018) | Scoring an action with a short model rollout. | The rollout is weighted by how much two copies of the model agree. |
| TD(λ) (Sutton, 1988), Q(λ) (Watkins, 1989) and generalized advantage estimation (Schulman et al., 2016) | The λ-return, a weighted average of multi-step targets of every length. Cutting it at actions the policy would not take. | Only the rule that sets the weight at each step is ours. It uses action distance and exploration marks. |
| Retrace (Munos et al., 2016) | A multi-step target for stored experience, tested as the alternative. | Not kept. Its target has no bound and overrated the door. |
| Random network distillation (Burda et al., 2018) and Go-Explore (Ecoffet et al., 2021) | A novelty signal, and first returning to a known state before exploring. | Used only to choose exploratory moves. Novelty never enters the value or the policy. |

*Table 3. Prior work behind each part of the design.*

## 3. The algorithm at a glance

The algorithm repeats four stages (Figure 1). It collects experience with exploration, records it together with a mark on every exploratory action, learns a state, a value and a policy from the record, and deploys slow copies of what it learned.

[Figure 1. The learning loop. Exploration exists only in stage 1 and is marked in stage 2, so stage 3 can separate it from the policy's own behavior. See the PDF for the drawing.]

Figure 2 shows stage 3 in detail. The main structural rule is the dashed line. The encoder is trained only by prediction. The critics and the actor read the state but cannot change it.

[Figure 2. Information flow in one update. Black arrows carry values, green arrows carry training signals, and dashed arrows pass values without a training signal. See the PDF for the drawing.]

## 4. The components

Each subsection gives what the part does, why it is built that way, and what evidence exists for it. Numbers are for the current design. The versions in Table 6 used an 8-step history and smaller networks.

### 4.1 State: a history encoder trained by prediction

The encoder turns recent interaction into a state z. Its input is the last 15 changes of the sensor readings together with the actions taken. Three convolution layers over time summarize this history. Each layer looks only at the past.

The state has two parts. The motion part is computed from the history alone. It cannot copy the current pose, so it has to encode how the body is moving and how it responds to actions. The situation part combines the history with the direct input u, which holds the current reading, its last change and the last two actions. Both parts are rescaled to a fixed length, which keeps their size stable through training.

The critics and the actor receive u next to z. This direct path matters. In an earlier version, forcing all information through the learned state reduced the Humanoid score from 7,109 to 904.

The encoder is trained together with a predictive model. Given the state and an action, the model predicts the next state, the reward and whether the episode ends. We keep two copies of this model. They have the same design and do the same job, and they start from different random weights, like the two critics in section 4.2. Where the two copies predict different next states, the recorded data has not yet taught the model that situation. Training rolls both copies through 3 recorded actions and compares each predicted state with the state that a slowly updated copy of the encoder (Section 4.6) computes from the real continuation. A decoder also has to recover the readings and their changes from the state. The critic and actor losses do not reach the encoder.

Is the model trained to know cause and effect? In a limited sense. The encoder is causal in time, because it never sees the future. The model learns the effect of an action, because it predicts what follows a state and an action, and the recorded actions contain random exploration that varies the action in similar states. No objective separates cause from correlation beyond that. It is a predictive model.

The model helps in three ways. Prediction gives the state a training signal on every step, including the long early phase with little reward. A short lookahead under the current policy scores actions without reusing recorded mistakes. The disagreement between the two copies tells the actor how far to trust that lookahead.

Evidence. In an earlier version, removing the history reduced the Walker score from 4,158 to 1,248. A unit test confirms that the value losses send no gradient into the encoder. The step from 8 to 16 history steps has not been tested alone.

### 4.2 Value: two critics

A critic estimates the return after taking action a in state s. It outputs probabilities over 201 return levels spaced on a compressed scale, and the estimate is their weighted mean. One group of settings then covers tasks whose returns differ by five orders of magnitude.

We train two critics that differ only in their random start. There are two reasons.

First, a critic learns from a target that contains its own prediction, and the policy seeks out actions the critic overrates. The errors feed themselves and the estimate drifts upward. Using the lower of two estimates in the target counters the drift.

Second, the gap between the two critics measures how unsure the value is. The actor uses it to weigh the critics against the model lookahead. The exploration rule uses it to reject risky moves.

The critics get 2 updates for every update of the actor and the two model copies. The critics are the bottleneck. They must be accurate before the actor can use them, and extra critic updates cost no extra interaction.

A second, smaller value pair reads only the state z. It estimates the return of following the policy from that state and closes each model lookahead. It is trained to match the main critics and sends no signal to the encoder.

Evidence. Raising the update rate of all parts fourfold lifted sparse Cartpole from 307 to 754 and Hopper from 387 to 1,581. Two critics reduce the upward drift but do not remove it. On Door the true return cannot exceed 2,000, and the predicted return ended at 2,089 and 2,145 in two solved runs. We have not run a single-critic comparison.

### 4.3 The critic target and how c is set

The target for a recorded action at step t is its reward plus a discounted estimate of what follows. What follows is a blend of two answers. This is the λ-return, the target of TD(λ) and the quantity that generalized advantage estimation computes on fresh experience. We apply it to stored experience. The recursion is standard, and only the rule that sets the weight c is ours.

    G_t = r_t + 0.99 [ (1 − c_t+1) V_t+1 + c_t+1 G_t+1 ]

Here r is the recorded reward and 0.99 is the discount. V is the lower of the two slow critics, evaluated at the slow actor's action in the next state. A slow critic or slow actor is a copy of the network that follows it slowly (Sections 4.4 and 4.6). It answers what the policy would earn from there. G at the next step is the target of the next recorded action. It answers what the recording actually earned from there. The weight c lies between 0 and 0.92. At 0 the target is the one-step target. With a constant c it is the λ-return with λ equal to c.

The target is computed backward over a chunk of 32 consecutive recorded steps, so each step reuses the result of the step after it. Because every step is a weighted average, the target cannot exceed the largest possible return. The Retrace target of Section 1 adds a difference instead of averaging, and it predicted 3,171 on Door, where 2,000 is the limit.

The weight is set by one question: would the policy have taken the next recorded action? Three rules answer it.

| Next recorded action | Weight c |
|---|---|
| Random action from the first 4,000 warm-up steps, or marked as a deliberate exploratory move (Section 4.5) | 0 |
| The episode ended before it | 0 |
| Any other action | 0.92 × exp(−0.6 × max(0, d − 0.85)) |

*Table 4. How the continuation weight is set. The distance d compares the recorded action with the slow actor's current mean action, in units of the policy's spread, as a root mean square over joints.*

Stopping the return at actions the policy would not take goes back to Q(λ), which stops at the first such action. Our rule is a gradual version for continuous actions. It uses no probability ratios, because they shrink to near zero with 20 to 40 joints. It is therefore a heuristic and carries no guarantee of converging to the policy's true value.

An action within 0.85 spreads of the policy keeps the full 0.92. At a distance of 2 spreads the weight is 0.46, and at 3 spreads it is 0.25. The distance uses the current policy, not the policy that collected the data. As the policy changes, old recordings stop matching it and their targets shorten on their own.

Only half of each batch uses this target. That half is drawn as chunks from the most recent 24,000 steps. The other half is drawn from all stored experience and uses the one-step target, because old experience rarely matches the current policy.

Reach is the number of recorded steps over which a reward still enters the target with noticeable weight. The reach is short by design. With the full weight, a reward 5 steps ahead enters at 63% and a reward 50 steps ahead at 1%. Measured during training, the average reach is 3 to 5 steps. Longer delays are bridged by repeating updates, not by one long multi-step target.

In the current design, V is averaged over two actions placed symmetrically around the policy mean at 0.75 of its spread. The target then favors behavior that survives the policy's own noise. This matters on Walker, where a gait that works only without noise falls during collection.

Evidence. Unit tests check the backward computation against a direct sum on 1,600 starts. In a two-step example with a later exploratory mistake that costs 10, following through it assigns −8.81 to the earlier good action, and cutting assigns +0.99. In training, the λ-return raised Walker from 1,345 to 2,797 and Hopper from 1,600 to 2,266. That comparison also changed how the batch is drawn. A control that keeps the same chunks and sets every weight to 0 has since finished on sparse Cartpole and confirms the gain (Section 5.4). The cut at marked moves has only been unit tested. The later versions that contain marked moves changed this rule (Section 5.4).

### 4.4 Policy: one actor and its copies

There is one trained actor. It maps s to the mean and the spread of a Gaussian over actions, squashed into the allowed range. The mean is the sum of a linear map of the direct input and a residual network. The linear map gives a feedback controller from the first update.

The actor is trained to raise a score J that blends two estimates of the same action.

    J = (1 − w) Q + w L

Q is the critics' estimate, weighted toward the lower critic. L is the lookahead. Both copies of the model are rolled 3 steps from the action, the predicted rewards are summed, and the small value pair closes the sum. The weight w is the critics' disagreement divided by the sum of the critics' and the models' disagreement, and it is capped at 0.65. The lookahead counts more where the critics are unsure and less where the models are unsure.

The score is divided by its own running range across the batch before the update. The same learning rate then works when returns are near 0.01 and near 3,000. A randomness bonus with an automatically tuned weight keeps the spread from collapsing.

Two copies of the actor exist, each for a specific reason.

The slow actor follows the trained actor at a rate of 0.4% per update. It defines V in the target, it collects the data, and it is the policy we evaluate. A target built from the trained actor would move with every update. The slow copy gives the critics a steady policy to evaluate, and it keeps the deployed behavior from jumping.

The mirror actor reads only the state z and is trained to imitate the slow actor. It chooses the second and third actions inside the lookahead. Earlier, those actions came from the main actor fed with readings reconstructed from the predicted state. The actor had never seen such inputs, and the lookahead then overrated poor actions on 73% of tested Hopper states. The mirror removes that step.

The current design also adds a small penalty on the distance between the trained actor and the slow actor. It limits how far one update can move a working policy.

Evidence. In an earlier version, removing the lookahead reduced Humanoid from 8,711 to 3,160 and left Walker unchanged. That removal also switched off a curiosity term, so the size of the effect is uncertain. The mirror actor and the penalty are part of the five later versions of Section 5.4 and have not been tested alone.

### 4.5 Exploration: only while collecting, and always marked

Exploration must give the value new experience without distorting it. Two rules follow. Novelty is never added to the reward, so the critics and the actor learn the task reward only. Every deliberate exploratory move is marked in the record, so the target stops in front of it (Table 4).

The parallel simulators share the work in three groups.

| Share of simulators | Behavior | Purpose |
|---|---|---|
| Half | Policy plus noise that persists. Persistence ranges from 1 to 16 steps across simulators. | Sustained deviations move a body further than noise redrawn at every step. |
| A quarter | Policy plus one fifth of the noise. | Long stretches close to the policy, where c stays high. |
| A quarter | Policy first. Then a few joints, most often one or two, are held at a fixed command for 12 to 24 steps while the other joints keep following the policy. | Reaching states the policy actively steers away from. |

*Table 5. Division of data collection in the current design. The versions in Table 6 used only the first behavior.*

The third behavior comes from a measurement on a humanoid that had learned to grasp an apple and slide it toward a bowl. We tried six ways of adding noise to its actions. None moved the apple by more than 0.3 cm, because the policy senses the deviation and corrects it. Holding a few joints removes them from that feedback while the remaining joints keep the grip. Without any further training, the share of episodes that lifted the apple above 8 cm rose from 0% to 14.8%.

Which joints to hold is chosen among four random candidates. The preferred candidate leads to the least familiar predicted readings, measured by random network distillation. Candidates that the critics and the two model copies expect to lose clear value are rejected.

### 4.6 Slow copies of everything the policy reads

The deployed policy is the slow encoder followed by the slow actor. Each follows its trained network by about 0.5% per update. Two diagnoses on saved policies showed that this was not enough (Section 5.3). The input scaling that normalizes the readings was updated at once while the networks moved slowly. One violent fall could shift the scaling by half and change what the slow policy sees. The current design gives the scaling a slow copy at the same rate and clips readings beyond 8 standard deviations before they enter the statistics.

## 5. Results

### 5.1 One group of settings across six tasks

Table 6 compares two versions of our algorithm with two published methods. The one-step version sets c to 0 everywhere. The λ-return version uses the target of Section 4.3. Both use the history encoder, two critics with 4 critic updates per actor update, the lookahead and persistent noise.

| Task and budget | PPO | SimBaV2 | Ours, one-step | Ours, λ-return |
|---|---|---|---|---|
| Walker with hidden velocities, 300,000 steps | 800 | 438 | 1,345 | 2,797 |
| Hopper paid every 50 steps, 300,000 steps | 441 | 1,336 | 1,600 | 2,266 |
| Cartpole with sparse reward, 300,000 steps | 5 | 0 | 696 | not run |
| Humanoid walking, 500,000 steps | 1 | 436 | 468 | not run |
| Door opening, 2 million steps, success | 97% | 47% | 100% | not run |
| Cube stacking, 2 million steps, success | 0% | 0% | 100% | not run |

*Table 6. Final score, averaged over 3 training runs, or 2 runs for the PPO and SimBaV2 manipulation rows and for our cube stacking row. Scores are the mean return of 16 test episodes after dropping the best and worst quarter. Higher is better. PPO is Proximal Policy Optimization. Later λ-return results for the last four rows are in Section 5.4.*

The one-step version is the first configuration in this project that solves both manipulation tasks, and it leads or matches the published methods on every task. Three cautions apply. The published methods see only the current reading and use no persistent noise, so part of the gap is the history input. Their Door runs used an earlier simulator wrapper with a fault at episode resets. An older version of our own code scored 4,312 on Walker, which the rewrite has not yet recovered.

### 5.2 The update rate mattered more than the number of steps in the target

We expected sparse and delayed rewards to require multi-step targets. They did not. With the one-step target and four times as many updates, sparse Cartpole rose from 307 to 754 in all three runs, and Hopper rose from 387 to 1,581. One-step learning was slow, not broken.

The number of steps matters on Walker, where the λ-return version doubles the score with an average reach of only 3 to 5 steps. So short a reach suggests the gain comes from valuing the noisy behavior that actually runs, more than from carrying reward over long delays.

### 5.3 A lost skill has different causes in different runs

Several runs learned a gait and lost it in the last part of training. For two of them we exchanged the actor, the encoder and the input scaling between the best earlier checkpoint and the final checkpoint, and tested each combination on the same 32 new episodes.

| Parts taken from the earlier checkpoint | Hopper, one-step | Walker, λ-return |
|---|---|---|
| All | 3,200 | 3,260 |
| None, the final policy | 378 | 230 |
| Actor only | 3,218 | 816 |
| Encoder and input scaling only | 362 | 4,428 |

*Table 7. Restoring one part recovers the skill, and the part differs between the two runs. Scores as in Table 6, on 32 episodes.*

On Hopper the actor had moved. On Walker the final actor was the best one tested, and what it reads had moved. The Walker result led to the slow input scaling of Section 4.6. The Hopper result led to the mirror actor and the penalty of Section 4.4. These changes do not yet prevent the losses. In the most recent version the three Walker runs reached best scores of 2,351, 2,329 and 1,791 and ended at 1,394, 1,638 and 874 (Section 5.4).

### 5.4 Results since the first draft

Five later versions were run after the first draft of this report. All of them use the λ-return and the full design of Section 4. The first of the five adds nothing else. The fifth is called the latest version below, and it adds four changes. The ceiling of c, fixed at 0.92 in Table 4, now varies between 0.90 and 0.965 and is higher where the two critics disagree. Inside a marked exploratory move the target continues when the recording did better than the critics expected, and stops otherwise. The actor is pulled toward recorded actions that did better than expected. The actor's optimizer keeps a running average of the actor and pulls the trained actor back toward it. This averaged actor takes the place of the slow actor of Section 4.4 as the policy that defines the target and is tested. The four additions were tested only together.

The control for the λ-return has finished on one task. It belongs to the first of the five later versions, draws exactly the same chunks and sets every weight c to 0. On sparse Cartpole it scored 499, against 734 with the weights of Table 4, and it was lower in all three runs. Within this version the Cartpole gain comes from following the recording, not from how the batch is drawn. The control was stopped before its Walker and Hopper runs finished, so the gains on those two tasks still lack it.

| Task and budget | One-step | λ-return, earlier versions | Latest version |
|---|---|---|---|
| Walker with hidden velocities, 300,000 steps | 1,345 | 2,797 | 1,302 |
| Hopper paid every 50 steps, 300,000 steps | 1,600 | 2,266 | 2,163 (2 runs) |
| Cartpole with sparse reward, 300,000 steps | 696 | 734 | 826 (2 runs) |
| Humanoid walking, 500,000 steps | 468 | 586 | 444 (1 run) |

*Table 8. Final score of the latest version against the earlier ones, averaged over 3 runs unless stated. The first two Walker and Hopper numbers repeat Table 6. The Cartpole and Humanoid walking numbers in the middle column come from the first of the five later versions.*

Against the earlier λ-return versions the latest version did not improve overall. Cartpole rose from 734 to 826 and Walker fell from 2,797 to 1,302. The Walker average of 2,797 came from runs at 218, 2,155 and 6,017, so one run carries much of it. The difference covers every change made across the five versions, not only the four additions. One comparison isolates the averaged actor, with one run per task. Without it the latest version scored 3,033 on Walker, 354 on Hopper, 299 on Cartpole and 347 on Humanoid walking. The averaged actor may cost Walker and help the other three tasks, and one run per task cannot settle it.

The first runs of 2 million steps on the manipulation tasks have finished (Table 9). Four of the tasks are new to this report. In one a humanoid carries a box. In the other three a robot arm picks up a cube, pulls a cube toward itself with a tool, and pushes a T-shaped block into place.

| Task | PPO | SimBaV2 | Latest version |
|---|---|---|---|
| Door opening | 97% | 47% | 97% (100% and 94%) |
| Cube stacking | 0% | 0% | 94% |
| Humanoid places an apple in a bowl | 0% | 0% | 100% |
| Humanoid carries a box | 0% | 0% | 94% |
| Arm picks up a cube | 0% | 34% | 88% |
| Arm pulls a cube with a tool | 0% | 15% | 94% |
| Arm pushes a T-shaped block | 0% | 2% | 75% |

*Table 9. Test success of the final policy after 2 million steps. PPO and SimBaV2 are averaged over 2 or 3 runs. The latest version has two finished runs on the door and one on every other task. Its other runs are still going or stopped with a fault. The one-step version of Table 6 reached 100% on the door and on the cube.*

The runs that have not finished agree so far. A second apple run stands at 100% after 1.5 million steps, and a third reached 94% after 1 million steps before a simulator fault stopped it. A second cube run stood at 94% when it stopped after 750,000 steps. As in Table 6, the published methods see only the current reading and use no persistent noise, so part of the gap in Table 9 is the history input.

Three readings follow. First, the λ-return keeps both the door and the cube, which the Retrace target did not (Table 1). Its predicted door returns ended at 1,797 and 1,865, below the limit of 2,000, where the one-step version ended at 2,089 and 2,145.

Second, the apple is solved, but no single change can be credited. The first of the five later versions was run in three variants and stopped at 500,000 steps. Five of its apple runs had an evaluation at that step. Two placed the apple in more than half of the test episodes, 62% and 56%. One of the two used the λ-return and the other the one-step control, and neither used held joints. The other three runs held the apple for 56% to 76% of all steps and had not placed it. Runs settle into holding or into carrying. We do not know whether a holding run recovers later.

Third, a task can be found very late. In the box run, test success and success during collection were both 0% at every evaluation through 1.25 million steps. Test success then rose to 69%, 94% and 94% at the last three evaluations. A run stopped at 1.25 million steps would have counted as a failure.

### 5.5 What is tested and what is not

| Part | Status |
|---|---|
| History encoder, direct input path, lookahead | Compared with and without in an earlier version. Not repeated in the current code. |
| Two critics | Used in every run. No single-critic comparison. |
| Higher update rate | Tested with 3 runs per setting on four tasks. |
| λ-return with c from action distance | Tested on Walker and Hopper with 3 runs each. The control with identical sampling finished on Cartpole only, 499 against 734. |
| Cut at marked exploratory moves | Unit tested only. The latest version continues through a marked move when the recording did better than expected. That rule was tested only together with the other additions. |
| Mirror actor, penalty, slow input scaling, 16-step history | Part of all five later versions. Never tested alone. |
| Holding joints during collection | Measured on a saved policy without training. In training it was tested only together with other changes, and apple runs without it also succeeded. |
| The four additions of the latest version | Tested only together. The averaged actor was also removed once, with one run per task. |

*Table 10. Evidence behind each part.*

## 6. How the parts work together

Sections 4 and 5 treat the parts one at a time. The results also show how the parts depend on each other, and this section puts that into one picture. Each part has one job, and two conditions hold for the loop as a whole. The parts form a loop in which each one limits the next. Each part holds a trade-off, and a fixed setting only chooses a point on it. A trade-off can be eased in two ways, by letting another part pay its cost or by a rule that decides case by case. In this section the learned state of Section 4.1 is called the representation.

### 6.1 Four parts and two conditions

Each of the four parts has one job, and each job showed itself through a failure (Table 11).

| Part | Its job | What we saw when the job was not done |
|---|---|---|
| Representation | Hold what the outcome depends on. | Without the history, Walker fell from 4,158 to 1,248. |
| Value | Describe what the policy that runs would earn. | Cube stacked in 0% with plain multi-step targets. Door return predicted at 3,171 with the Retrace target, where 2,000 is the limit. |
| Policy | Follow the value. | The lookahead overrated poor actions on 73% of tested Hopper states, before a second actor chose the actions inside it. |
| Exploration | Reach states the policy would not reach by itself. | Six kinds of added noise moved the apple by at most 0.3 cm. |

*Table 11. The job of each part and what we measured when the job was not done.*

The four parts do not learn one after another. They learn at the same time, each from what the others currently produce, and this places two conditions on the loop as a whole.

The first condition is speed. Every part improves only when it is updated, and an update costs computing time but no new interaction with the robot. A part that receives too few updates lags behind the data it could already have learned from, and every part that depends on it waits. This was the largest effect we measured. With the same code and the same number of collected steps, four times as many updates raised sparse Cartpole from 307 to 754 and Hopper from 387 to 1,581. Most of that gain remained when only the critics received the extra updates, at 696 and 1,600. The value was the part that was lagging.

The second condition is stability. Because every part keeps changing, a skill that works now rests on parts that will be different a few thousand updates later. The policy was trained to act on the representation as it was, and the value was trained to judge the policy as it was. If one of them moves faster than the others can follow, the skill is lost even though nothing was learned wrongly. We saw this in two different places. On Hopper the final policy scored 378, and restoring only the earlier actor brought it back to 3,218. On Walker the final policy scored 230, and restoring only the earlier encoder and input scaling raised it to 4,428, with the final actor left in place.

The two conditions pull against each other. More updates make every part faster, and they also make it move more under the parts that depend on it. This is why the design updates the critics more often than the actor, and why the robot runs on slowly updated copies of the networks and not on the networks being trained.

### 6.2 A loop in which each part limits the next

[Figure 3. The four parts as a loop. Each arrow names how one part limits the next. The green line in each box is the trade-off that part holds. Table 13 gives the value two rows, one for its target and one for its updates. The collected data also feed the value directly, through the recorded rewards. See the PDF for the drawing.]

Figure 3 arranges the parts in the order in which they depend on each other. The policy can only climb what the value shows. The value can only judge actions that the data contain and that the representation tells apart. The data contain only what the policy and its exploration reach. No part can do better than what it receives, so the weakest part sets the score of the whole algorithm.

The loop also shows why the parts must agree on one policy. Every run contains three policies. The collecting policy is the slow actor with exploration added. The valued policy is the one whose future reward the critic target describes. The deployed policy is the slow actor alone, the one we test. Learning works while the three stay close, and most failures we diagnosed can be read as a gap between two of them (Table 12). The table uses the predicted return, which is the critics' average estimate on a batch of stored experience.

| Gap | What goes wrong | Measured |
|---|---|---|
| The value describes the collecting policy, not the deployed one. | Exploratory mistakes and lucky finds enter the value. | Cube stacked in 0% with plain multi-step targets. Door return predicted at 3,171 with the Retrace target, where 2,000 is the limit. |
| The value describes a policy without noise, and the collecting policy runs with noise. | The policy settles on behavior that fails under its own noise. | Walker scored 1,345 with the one-step target and 2,797 with the λ-return. That the noise is the reason is our reading (Section 5.2), not a tested result. |
| The collecting policy cannot move away from the deployed one. | No new states are reached, so the value has nothing new to learn. | Six kinds of added noise moved the apple by at most 0.3 cm. |
| The deployed policy changes, and the value is still judged on stored data that contain the earlier successes. | A skill is lost and the value does not show it. | 18 of the 105 runs that learned a task lost more than half of their best score. In 16 of them the predicted return did not fall. |

*Table 12. Failures read as a gap between two of the three policies. In the last row the gap is between the deployed policy and the stored data. Its counts are explained in Section 6.5.*

The first and the third row pull in opposite directions. Exploration needs the collecting policy to differ from the deployed one. The value needs to know what the deployed policy would earn. This is the conflict between exploration and exploitation as it appears in this algorithm. The mark on exploratory actions is what lets both hold. The collecting policy may differ, and the target knows where.

### 6.3 Each part holds a trade-off

A trade-off is a pair of goals where a fixed setting buys more of one by giving up some of the other. Table 13 names the trade-off inside each part, what we measured at each end of it, and the change that eases it. For the value target the two goals are reach, defined in Section 4.3, and fidelity. Fidelity means that the target describes what the policy itself would earn.

| Part and its two goals | Too little of the first goal | Too little of the second goal | Change that eases it | What the change achieved |
|---|---|---|---|---|
| Representation. Information against stability. | Without the history, Walker fell from 4,158 to 1,248. | The final Walker policy scored 230. With the earlier encoder and input scaling it scored 4,428. | The raw reading enters next to the representation, which is trained by prediction only. What the policy reads has slow copies. | Open. The three Walker runs of the latest version reached 2,351, 2,329 and 1,791 and ended at 1,394, 1,638 and 874. |
| Value target. Reach against fidelity. | One-step target: Hopper 1,600 against 2,266 with the λ-return. Cartpole 499 in the control against 734. | Plain multi-step targets: cube stacked in 0%. Retrace target: door return predicted at 3,171, where 2,000 is the limit. | The weight c follows the recording only while it behaves like the policy. | The gains in the first cell of this row. Door at 100% and 94% and cube at 94% in the latest version. |
| Value updates. Progress per collected step against computing time. | One update per 8 collected steps: Cartpole 307, Hopper 387. | Four times the updates for every part: Cartpole 754, Hopper 1,581, at four times the computing by construction. | Extra updates go to the critics only, 4 per actor update in the one-step version. | Cartpole 696 and Hopper 1,600, close to the scores with four times the updates for every part. |
| Actor. Speed against keeping a skill. | Not measured. A slower actor should learn later. | On Hopper the final policy scored 378, and 3,218 with the earlier actor. | A slowly changing actor is deployed, and the trained actor is pulled back toward it. In the latest version this is the averaged actor. | Open. With the averaged actor: Cartpole 835 and 818, Walker 1,302. Without it, one run each: Cartpole 299, Walker 3,033. |
| Exploration. New states against usable data. | Six kinds of noise near the policy moved the apple by at most 0.3 cm. | Before exploratory moves were marked, a twitch after a placement made the value blame the placement, and the cube was stacked in 0%. | A few joints are held while the others follow the policy, and the move is marked. | The apple was lifted in 14.8% of episodes without training. In training the effect is not separated from other changes. |

*Table 13. The trade-off inside each part, the measured cost at each end and the change that eases it. For the representation and the actor only one end was measured, and the conflict between their two goals is our reading. The numbers are from Sections 4 and 5.*

The changes in Table 13 ease a trade-off in two ways. In the first, another part pays the cost. The one-step target has perfect fidelity and the shortest reach, and frequent critic updates buy the reach back by repetition. In the second, a rule decides case by case where a setting used one number for every sample. The weight c is high where the recording follows the policy and low where it does not. Joints are held only inside a move that is marked in the record.

### 6.4 Where a version sits between two tasks

For two goals, the Pareto frontier is the set of results in which one goal cannot be raised without lowering the other. Figure 4 draws it for the two manipulation tasks, which punish opposite errors of the value target. The door punishes a target that overrates a lucky find. The cube punishes a target that blames a placement for a later twitch.

[Figure 4. Door against cube for each version. Final success after 2 million steps, from Tables 1 and 6. The open point is the latest version in Table 9, with two finished door runs and one finished cube run. The versions differ in more than the value target, and the earlier door runs used a simulator wrapper with a fault (Section 1). See the PDF for the drawing.]

Earlier versions solved one task and failed the other. The one-step target with frequent critic updates solves both, and so does the latest version with the λ-return. The figure does not show the λ-return beating the one-step target on these two tasks. Its measured gains are on Walker, Hopper and Cartpole.

The frontier of the whole algorithm is built from the frontiers of its parts. Because the parts form a loop, a task shows the trade-off of whichever part is weakest on that task. The door and the cube showed the value target. The apple showed exploration. Walker shows the stability of what the policy reads. Easing one part's trade-off therefore raises the score only on tasks where that part was the limit.

### 6.5 The part that limits learning changes during a run

The runs suggest three phases, each limited by a different part. To count them we sorted all 145 finished runs of the current code on four tasks. A run learned the task if its score reached a quarter of the best score any run reached on that task. A run lost the skill if its final score was below half of its own best score. The runs come from 18 versions, including early weak ones, so the counts describe the project and not one version.

[Figure 5. What happened in the 145 finished runs. Of all runs, 40 never learned the task, 87 learned and kept it, and 18 learned and lost it. See the PDF for the drawing.]

| Phase | Sign in the learning curve | Part that limits it | Evidence |
|---|---|---|---|
| Find | The score stays near its starting level. | Not established. Exploration on the apple and the door. In the early versions, too few critic updates. | 40 of 145 runs never learned. On Humanoid walking 13 of 33 never did, and the others reached a quarter of the best score only after a median of 78% of the budget. In earlier door runs the first evaluation above 50% success came anywhere between 250,000 and 1.75 million steps. In the box run of the latest version, success was 0% through 1.25 million steps and 94% at the end. |
| Learn | The score rises. | The value. The data show a success first, then the value, then the deployed policy. | Four times the updates raised Cartpole from 307 to 754. In one door run of the latest version the collecting policy succeeded in 2% and then 9% of episodes at two evaluations, while the deployed policy stayed at 0% and 6%. One evaluation later the deployed policy reached 81%. |
| Keep | The score falls after a peak. | The actor and the stability of what it reads. The value does not report the loss. | 18 of the 105 runs that learned then lost the skill, 12 of them on Hopper. In 16 of the 18 the predicted return at the end was as high as at the peak or higher. |

*Table 14. The three phases of a run and the part that limits each.*

The three phases call for different remedies, and a final score mixes them. A run that never started and a run that learned and lost can end with the same score. The Keep row also explains why a lost skill is hard to prevent. The critics are trained on stored experience, which still contains the successful episodes, so their estimate stays high while the deployed policy fails.

### 6.6 How to make it better

Table 15 turns the picture into next steps, ordered by how much the evidence supports each. None of them has been run.

| Limit | Evidence | Next step |
|---|---|---|
| Skills are lost, and the value does not report it. | 18 of the 105 runs that learned a task. In 16 of them the predicted return did not fall. | During training, compare the predicted return with the return actually obtained in the quarter of simulators that run with little noise (Table 5). Let a growing gap slow the actor, in place of a fixed rate for the slow copy. |
| Recent additions were tested only together. | Walker fell from 2,797 to 1,302 across the five later versions. | Add each change alone to the λ-return version of Section 5.1, starting with the averaged actor, with at least 5 runs on Walker and Hopper. |
| Many runs never start. | 40 of 145 runs. The apple ends in holding or in carrying. | Judge the Find phase by the step at which a run first reaches a quarter of the best score, not by the final score. Test held joints alone on the apple and on Humanoid walking. |
| The latest rule inside marked moves is one-sided. | A target that counts only good surprises can run high. Retrace predicted 3,171 on the door, where 2,000 is the limit. | On the door, compare the predicted with the obtained return under this rule and under the plain cut of Table 4. |
| The control for the λ-return covers one task. | Cartpole only, 499 against 734. | Finish the control on Walker and Hopper. |
| Every task so far shaped the design. | All six tasks of Table 6 were used while the design was changed. | Freeze the settings, then run tasks that were held out. |

*Table 15. Next steps that follow from Sections 6.2 to 6.5.*

## 7. Takeaways

The starting claim holds and is incomplete. A representation that holds what the outcome depends on and a value that is fair to each action are both necessary. The policy and exploration each have a job of their own, and two conditions, speed and stability, apply to all four parts. Table 16 gives the finding for each.

| Part or condition | What the results show | Evidence |
|---|---|---|
| Representation | The representation must hold what the outcome depends on, and the raw reading must stay available next to it. | Without the history, Walker fell from 4,158 to 1,248. Without the direct input, Humanoid fell from 7,109 to 904. Both in an earlier version. |
| Value | The value must describe the policy that runs. The target follows the recording only while the recording behaves like the policy. | With the one-step target, door and cube are both at 100%, where every earlier version failed one of them. In one version the λ-return raised the Walker average from 1,345 to 2,797. The latest version did not keep that gain. |
| Policy | The policy must follow the value on the inputs it actually receives. | Fed inputs it had never seen, the actor inside the lookahead led it to overrate poor actions on 73% of tested Hopper states. The second actor that replaced it has not been tested alone. |
| Exploration | A trained policy corrects added noise. Holding some joints reached new states on a saved policy. In training, runs without held joints also placed the apple, so the need for it is not shown. | Six kinds of added noise moved the apple by at most 0.3 cm. Holding a few joints lifted it in 14.8% of episodes, up from 0%, without training. |
| Speed | Every part needs enough updates, and the value needed them most. | Four times as many updates raised sparse Cartpole from 307 to 754 and Hopper from 387 to 1,581, both with the one-step target. |
| Stability | What a part has learned must not be undone while the others change. The actor can move away from a working skill, and so can what the actor reads. | On Hopper the final policy scored 378, and 3,218 with the earlier actor alone. On Walker the final policy scored 230, and 4,428 with the earlier encoder and input scaling. |

*Table 16. What the results show for each of the four parts and the two conditions.*

For the value, the policy it describes matters more than how far it looks. Door needs an exploratory fumble ignored. Walker needs the policy's own noise counted. These look like opposite demands on the number of steps in the target. They are one demand on c: follow the recording while it behaves like the policy.

The parts are not independent. They form a loop in which each limits the next, and the policy that collects, the policy that is valued and the policy that is deployed must stay close (Section 6). The largest gain came from giving the critics more updates. Further gains came from a rule that decides, for each recorded step, how far the target follows the recording.

Three questions are open. The policy, exploration and stability rows of Table 16 are diagnoses. The changes they led to were tested only together with other changes, and Walker still loses part of its gait. The apple is now placed in the bowl, and we do not know which change achieved it. All tasks so far shaped the design, so the claim of generality still needs tasks held out until the settings are frozen.
