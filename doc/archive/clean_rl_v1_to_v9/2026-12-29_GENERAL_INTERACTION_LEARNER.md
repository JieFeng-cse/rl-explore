# One learner for continuous control

29 December 2026 · Review of `9754bac` and the four other notes in this folder · Research plan

**My recommendation is to change how we collect experience before adding another value network.** Give the agent some opportunities to try an action and then follow its ordinary policy long enough to observe the consequences. Record exactly when that happened. Use those sequences to teach the critic about delayed outcomes. Use a one-step estimate wherever another intervention interrupts the sequence.

Consider stacking a cube. If the agent places it correctly and a new random push knocks it off, the placement should be evaluated up to the push, with a value estimate for what the policy would ordinarily do next. If the ordinary policy itself knocks it off, the placement **should** get credit for that failure. A rule that looks only at the magnitude or sign of the return cannot reliably tell those cases apart. The collector can.

This is a hypothesis. I checked saved runs, executed small code probes and tested the Door reset path. I have not trained the proposed learner.

## 1. What I think of the existing plans

| Document | What I would keep | What I would change |
|---|---|---|
| [Framework audit](2026-12-29_FRAMEWORK_DEADLOCK_AUDIT_AND_BLUEPRINT.md) | The mismatch between the action critic and the state value used in imagined rollouts. The need to measure how far credit actually travels. | Test that mismatch alone. Defer changes to policy geometry, action selection, value bins and novelty rewards. Each can change the result independently. |
| [Architecture rethink](2026-12-29_FIRST_PRINCIPLES_ARCHITECTURE_RETHINK.md) | Separate history, prediction and control. Test identical state construction during collection, replay and evaluation. | Drop the proposed contraction guarantee. Keep absolute observations in the state used for planning. Two stationary hands at different distances from a goal can have identical histories of changes and actions. A decoder cannot recover which hand it saw from those inputs alone. |
| [One-step design](2026-12-29_one_step_learner_design.md) | The strongest starting point. It distinguishes incomplete runs, inspects the Apple reward and proposes incremental experiments. | Split its five-change arm B. Compare credit rules on identical data before spending four times the updates or averaging two critic pairs. Check whether longer targets ever reach a delayed payoff. |
| [Review of all results](2026-12-29_review_of_all_results_and_proposed_design.md) | Audit seed variation, test for selection bias in the horizon weights and give SimBaV2 the same access to history and persistent noise. | A large p-value leaves differences unresolved. It gives no probability that all versions are equal. Test reward-conditioned memory separately because the current evaluation API supplies no reward. The [Hopper diagnostic](2026-12-29_review_tests/run_state_test.py) exposes the simulator's unpaid reward sum, which cannot be reconstructed exactly from previously emitted rewards. |

The [project summary](../SYSTEMATIC_SUMMARY_AND_DESIGN_REVIEW.md) is useful as a record of experiments. Its strongest conclusions exceed the evidence. For example, the table assigns StackCube's 83.3% to `v18` and Hopper's 1,967 to `v19`. The closing section credits both to `v19`. The best result chosen separately for each task tells us what might be attainable. It cannot be the score of one algorithm.

### What the runs support

I used the last checkpoint step to check completion. The [result writer](../src/eval/protocol.py#L151-L181) stores the task specification's budget even when the runner overrides it. [One Door file](../results/pmcc_v7_wave3/v7_pmcc_final/adroit_hand_door_seed0.json) says 150,000 at the top and ends at 2,000,000. For returns I averaged each seed's interquartile mean over 16 evaluation episodes. Success counts below refer to those episodes.

| Comparison | What I found | Consequence |
|---|---|---|
| [v7](../results/pmcc_v7_wave3/v7_pmcc_final/) vs [z6](../results/pmcc_v7_wave3/z6_1step_bellman/) at 300k, three seeds each | With the one-step change, Walker fell from 4,312 to 551, sparse Cartpole from 766 to 54 and Hopper from 1,512 to 755. Each fell in every paired seed. | A one-step control is essential. Adopting it alone would be a large bet against the evidence. |
| Same arms on StackCube, seeds 0 and 1 at **750k** | `v7` scored 0/16 and 0/16. The local `z6` logs show 15/16 and 16/16, then stop. [x5](../results/pmcc_v5_wave3/x5_1step_bellman/) reached 14/16 and 15/16 at 2M on a different parent. | Strong evidence about speed. We still need the full 2M `z6` comparison for retention. |
| [c11](../results/pmcc_evolve_c11/c11_scalefree_quartet/) vs [v18](../results/pmcc_v18_apex/v18_clean_enc/) | `c11` ended at 100% on Door and 0% on StackCube across two seeds. `v18` ended at 75%, 87.5%, 87.5% on StackCube. | Keep both tasks in the same decision. A gain on one cannot excuse losing the other. |
| [v7](../results/pmcc_v7_wave3/v7_pmcc_final/) vs [z4](../results/pmcc_v7_wave3/z4_no_mve_rollout/) | Removing the imagined rollout took Humanoid from 8,711 to 3,160. Walker went from 4,312 to 4,549. | Retain short rollouts initially. Their value varies. Test their contribution separately from curiosity. |

**The most important experimental confound is in the loss.** The [one-step switch](../src/paradigms/pmcc_clean.py#L2651-L2653) changes the weights that produce [`p_ctrl_mix`](../src/paradigms/pmcc_clean.py#L2943-L2964). Both the action critic and [`v_ctrl`](../src/paradigms/pmcc_clean.py#L3015-L3023) fit it. In `v7` that second loss also sends a scaled gradient into the state encoder. Thus one switch changes three learning signals. The smaller [pmcc_final.py](../src/paradigms/pmcc_final.py#L907-L958) still shares the label. There is no clean estimate yet of the effect of changing only the action critic's horizon.

There is a similar issue with exploration. [Disabling rollouts](../src/paradigms/pmcc_clean.py#L3211-L3242) also zeros the disagreement used for curiosity. [Turning curiosity off in z5](../src/paradigms/pmcc_clean.py#L3315-L3342) falls through to a positive disagreement penalty for that configuration. For a neutral control, explicitly set its coefficient to zero while leaving the rollout calculation intact.

## 2. Fix the measurements first

### Restore a runnable reference

I reproduced a `NameError` by calling [scalefree_goldilocks_weights](../src/paradigms/pmcc_clean.py#L1614-L1648) on a two-row CPU batch. Both `v7` and `v8` [select this function](../src/paradigms/pmcc_clean.py#L2701-L2719). It reads `cap_sigma_z` without defining it. Commit `3bdb5b7`, before `b83867e`, used the uncapped expression. Pin that function for these controls and compare its outputs on fixed batches before training. The current checkout also has four other unbound uses in earlier weight functions. This document leaves the source unchanged.

I extended the [synthetic bias test](2026-12-29_review_tests/test_horizon_mixer_bias.py) because it labels the principled rule as `v8/m1` even though `v8` uses the function above. With the historical `v8` function I get a positive mean of **0.332** for independent zero-mean targets and **0.191** for correlation 0.9. The corresponding arithmetic means were within 0.002 of zero. The effect is real in this test. Its size in training depends on errors shared by overlapping trajectories.

To reproduce, use 200,000 rows, Torch seed 0, horizons `n = [1,5,20,100]`, and independent standard Gaussian draws `x` of shape [200000,4] then `z` of shape [200000,1]. Feed `(.05 + sqrt(1 − .99^(2(n−1)))) × (sqrt(ρ) z + sqrt(1−ρ) x)` to the historical function with scale 1, discount .99, bootstrap variance .1, raw value variance .05, raw deviation .15 after the first horizon, all alive, zero excess deviation, zero age flag and `paramfree_eps=True`. Measuring Door overvaluation requires actual continuations from comparable states.

### Door has a reproducible reset error

In [StandardizedGPUBatchEnv](../src/eval/external_robotics_2m_benchmark.py#L90-L101) the parent sets `SAME_STEP` after spawning the workers. With this checkout's `.venv_ext`, Gymnasium 1.4.0 and Gymnasium Robotics 1.4.2, I ran a single Door worker with seed 1 and zero actions for 402 calls.

| Worker setup | Truncation calls | Call 200 includes `final_obs` | Reward at call 201 |
|---|---|---|---|
| Current constructor followed by assignment | 200, 401 | No | 0, empty info, reset only |
| Pass `autoreset_mode=gym.vector.AutoresetMode.SAME_STEP` to the constructor | 200, 400 | Yes | −0.28866451, a real action |

The [collector](../src/paradigms/pmcc_clean.py#L3864-L3886) counts the reset as an action and starts the next history with the previous episode's final observation. Pass the mode at construction, remove the late assignment and test the **worker output**. Assert that replay gets the pre-reset final observation, the actor gets the reset observation and the next call executes an action. Repeat for Pen and for each baseline using the adapter. This error can affect several algorithms. It does not explain their ranking by itself.

The claim that Door was learned by 250k and forgotten by 500k is also premature. The [logged Q](../src/paradigms/pmcc_clean.py#L3618) is a replay-batch prediction. In `v7` seed 1 it went from 160.0 to 79.8, with **0/16** deterministic successes at both checkpoints. The 23.2 at 500k belongs to seed 0. Record actual collector successes, first opening, repeated openings, and success of the saved deterministic policy separately. A policy has to demonstrate a skill before we can diagnose forgetting.

### Apple needs a measurement of transport

I checked ManiSkill 3.0.1 in `.venv_ext`, file `mani_skill/envs/tasks/humanoid/humanoid_pick_place.py`, methods `evaluate` and `compute_dense_reward`. In 100 steps with default normalized dense reward, reaching alone pays at most 10. Away from the special above-bowl and success branches, the per-step reward is

```text
(reach + grasp × (1 + place)) / 10       with reach and place in [0, 1]
```

For an ordinary episode scoring 20 without either override, at least 50 steps must register a grasp. Near the initial position, where the place term is small, the bound is stronger. An aggregate score cannot tell us how long the hold lasted, whether the object moved with the hand, or whether an override fired. The “never grasps” explanation is weak. The “firm grasp, only transport remains” explanation is unverified too.

[The three v8 seeds](../results/heldout_2026_hard/v8_pmcc_paramfree/) finished at 0/16, 14/16 and 0/16. Seed 1 was still at zero at 1.75M. Its local training log contains 49,872 collision-stack overflows. Use a 64 MiB stack as an initial setting for all ManiSkill runs, verify the effective setting and invalidate runs with any remaining overflow. Rerun the controls. Record grasp duration, displacement while grasped, closest distance to the point 15 cm above the bowl, drops, placement and withdrawal. Keep these diagnostics out of learning and selection of training actions.

### Two mathematical checks that change the design

1. **A small value gap does not certify policy agreement.** Consider a zero-reward two-step problem. At the second state the target chooses A, replay chooses B, both terminate, and the estimates are `Q(A)=ε`, `Q(B)=−ε`. All true values are zero. The symmetric gate in the architecture note gives `c=.95 exp(−2ε/τ)`. Its first-state backup is `.99 ε (1+c)`. With `ε=10⁻⁶` and `τ=.001` the error grows by **1.929×** relative to the input maximum error. This disproves the proposed general sup-norm contraction. A bounded correction can still amplify small errors.
2. **Bin spacing is different from mean resolution.** I ran [ExactSymExpCategorical.encode](../src/paradigms/amhc_control.py#L178-L221) on 19.9, 20 and 20.1. The 101-bin grid with smoothing 0.04 gave means 19.9168, 20.0169 and 20.1169. Without smoothing it gave the inputs back to displayed precision. A 4.447 gap between atoms still permits fine differences in their weighted mean. Test smoothing, saturation and gradient quality before spending more capacity on bins.

## 3. The learner I would build

**Scope.** One training procedure and configuration, initialized from scratch per task, for vector observations, bounded continuous actions and scalar rewards. At deployment it gets observations, its own action history and episode resets via [EvalActor](../src/eval/protocol.py#L25-L35). A separate transfer experiment below asks whether learned weights help on a new task. No finite suite establishes optimality on every possible task. If two tasks present identical histories but reward opposite actions, a reward-free policy needs some other way to distinguish them.

### State, model and policy

Start with the [c11 architecture](../src/paradigms/pmcc_clean.py#L838-L952). Keep the eight-observation window, seven preceding executed actions, 32-dimensional history features, 64-dimensional features that also see the current pose, and the direct path from observation, change in observation and last two actions to control. The last two actions are especially useful information to preserve under the [two-step actuator delay](../src/envs/suite.py#L304-L319). At reset repeat the initial observation and zero the past actions everywhere. Store raw histories so normalization can be reproduced.

Train two dynamics models for three steps on real sequences, predicting latent state, reward and continuation. Retain observation reconstruction and the history prediction loss. Train twin 101-bin action critics and a separate latent state-value readout. Initially stop gradients from both value losses at the representation. Use one squashed Gaussian actor. Its deterministic action is the squashed mean. All proposed constants below are starting choices to be tested together across tasks.

### Collect experience that answers a specific question

After 4,000 warmup transitions (round up to a vector step and count the excess), take a snapshot of the moving-average actor, encoder and normalization statistics. Call its deterministic policy `πb`. Freeze those copies for **64 vector steps**, or fewer at a budget boundary. Before acting, randomly assign workers to these schedules, rotating assignments every block.

| Share | Actions in the block | Purpose |
|---|---|---|
| 1/2 | Smooth exploratory noise as in [c11](../src/paradigms/pmcc_clean.py#L3657-L3665), with persistence randomized across these workers | Find new states and multi-action behaviors. |
| 1/4 | Execute `πb` throughout | Observe long consequences and failures of ordinary control. |
| 1/4 | Execute `πb` except at one uniformly chosen step. There draw an action from the snapshot Gaussian, then resume `πb`. | Measure the outcome of changing one action and allowing the policy to recover. |

On reset clear history and noise. A block can span several episodes. Keep the preassigned times and stop every return at the episode boundary. Store worker, episode, step, snapshot ID, executed action, reward, pre-reset next observation, termination, truncation and a flag saying **the scheduled action came directly from πb**. A noisy sample close to the mean still counts as exploration. Never select the length based on the observed outcome.

The agent can now learn the value of **any first action**, including an exploratory one, followed by a known continuation. This avoids estimating likelihood ratios for the existing persistent noise, candidate selection and held motions. For a genuine probability-ratio comparison use a stochastic target, an exactly logged conditional behavior density and a sum over action dimensions. The [existing helper](../src/paradigms/pmcc_clean.py#L1921-L1933) returns a mean over dimensions. A deterministic target has no ordinary density ratio against a continuous Gaussian.

### One critic pair with a rule for when to stop

Let `h` be an observation/action history. Let `Q−` be the lower of the two moving-average critic means, and `Vb(h) = Q−(h, πb(h))`. The critic estimates discounted external reward. Entropy regularizes the actor only. During the update phase for this block, evaluate all reference actions with the same snapshot. Compute detached targets as follows.

```text
For a replay row from an older block or warmup
    G[t] = r[t] + γ × (1 − terminated[t]) × Vb(next_history[t])

For the newest block, scan each worker backward
    follow = next row exists in this block and episode
             and the next action came directly from πb
    if terminated[t]       G[t] = r[t]
    else if follow         G[t] = r[t] + γ × G[t+1]
    else                   G[t] = r[t] + γ × Vb(next_history[t])
```

A time limit stops the scan and bootstraps from the final observation under the project's continuing-task convention. A true terminal has zero bootstrap. For efficient updates, cache each start's discounted reward sum, remaining discount and bootstrap history index once per block. Recompute only the endpoint value with the current target critic. Train both critics by cross-entropy against the encoding of `G[t]`. Do not resample successful trajectories preferentially.

**Why the next action matters.** Suppose the values of continuing normally and pushing a stacked cube are +1 and −1. If a random push at step 4 destroys the stack, the target for step 3 ends with `γ × Vb(h4)`. Step 4 still learns the cost of the push. If the policy chose that push itself, the loss flows back through the placement. No sign threshold is involved.

**Why this could help delay.** [Hopper](../src/envs/suite.py#L212-L236) pays the accumulated sum every 50 steps or at episode end. On a clean 50-step segment a unit payment on the 50th action contributes `.99^49 = .611` to the first target. A 32-step scan cannot see that payment directly. Even with perfect policy overlap, a trace with λ = .95 gives its residual coefficient `(.99 × .95)^49 = .0495`. The new rule only gets the larger contribution when the whole continuation is observed. In a clean 64-step block only 15 starts even have 50 steps left. Log actual coverage.

**Limits.** Long returns have higher variance. A discovery requiring several consecutive exploratory actions initially teaches earlier actions only through bootstrapping. A short history can alias hidden states. The snapshot can also lag behind the improving actor. None of these problems is fixed by knowing the action source. Track errors by length, the fraction of nonzero rewards reached, action drift since the snapshot and how often the policy repeats a discovery.

### Train the imagined rollout to answer the same question

For every real history fit `v_ctrl(stop_gradient(z(h)))` to the encoding of **`Vb(h)`**. This is a distillation target for the snapshot policy at replay states. It is an estimate and can inherit critic errors. It is independent of which first action was stored. Check the value error on held-out real histories and on model predictions separately.

Keep the [one-, two- and three-step imagined returns](../src/paradigms/pmcc_clean.py#L2399-L2434) weighted 0.35, 0.35 and 0.30. After the first candidate action, use the snapshot actor on reconstructed control inputs and finish each rollout with the state-value head. Use snapshot encoder coordinates for control during that block. Train the live model against the corresponding target embeddings and refresh at the next block. Monitor reconstruction error and the difference between snapshot actions on real and reconstructed inputs.

For a candidate action, combine the [direct and imagined scores](../src/paradigms/pmcc_clean.py#L3203-L3242) using the existing detached disagreement weight capped at 0.65, with no forced minimum. Treat disagreement as a heuristic. Two models can agree and both be wrong. Maximize 75% sampled-action score plus 25% deterministic-action score divided by one batch scale, plus the existing adaptive entropy bonus. Use the running 95th minus 5th percentile of scores with a floor of 1. Freeze model and critic weights during actor updates while allowing gradients through their action inputs. Set the separate disagreement bonus and penalty to zero.

### Update schedule and cost

1. Collect a block, append to lifetime replay, then build the scan indices. Start a new snapshot after the block's updates.
2. For every eight real transitions, run one update with 512 starts, 256 uniform from the latest block and 256 uniform from all older data. Fall back to the available pool when one is empty. Keep the split identical in the one-step control.
3. Update the critics, prediction model, latent value, actor and entropy coefficient. Retain c11 optimizer defaults, discount 0.99, critic and encoder moving-average rate 0.005 and actor rate 0.004. Evaluate the latest moving-average policy with frozen statistics.
4. Record actual transitions, updates, sample reuse, wall time and peak memory. With 128 workers a full block means 8,192 transitions and 1,024 updates. This is a material change in learning cadence. Test the cadence alone before attributing any effect to long returns.

Implement this in a separate `src/interaction/` package with a flat config, a collector, a replay sampler, a target builder and a trainer. Reuse tested network components. Keep the historical arms runnable. Use the existing evaluation protocol and save policy, encoder, normalizers, configuration and source revision at each checkpoint.

## 4. What I would run, in order

### First establish a trustworthy control

- Require the reset test above, exact history parity at episode starts, and no physics overflows. Check that a perturbation of future observations cannot change an earlier action. Verify zero value-loss gradients into the detached encoder.
- Unit-test the scan on a terminal reward, a timeout, a snapshot boundary, a random push and an identical push selected by the policy. Changing any reward after a cut must leave the earlier target unchanged with the bootstrap fixed. Compare the batched implementation to a scalar loop. For rewards [0, 0, −1], a terminal last step and a fixed +1 bootstrap before the last action, the first target should be +0.9801 for an exploratory last action and −0.9801 for an ordinary one.
- Rerun `c11` and `v7` on Door with the corrected adapter and their recorded settings. For example both used one update per four steps there, but their recent windows covered 96,000 and 32,000 transitions respectively. Then measure the effect of switching to one update per eight. Keep historical reproduction and common-budget comparisons in separate tables. Match worker counts within each comparison. The archived StackCube configs used 32 workers for `c11` and 128 for `v7`.

**First learning experiment.** Run a 2 × 2 test on StackCube (2M) and sparse Cartpole (300k), seeds 0, 1 and 2. That is 12 runs and 27.6M real transitions. Use the corrected `v7` setup and keep its encoder gradient routing, replay, actor and update rate fixed. Cross the action critic's target (quartet or one step) with the latent value label (same replay label or a detached policy-value label). For this test the policy label uses the same stochastic moving-average action and lower target critic convention as [v7's bootstrap](../src/paradigms/pmcc_clean.py#L2531-L2548), evaluated at the **current** state. Draw this extra sample on a separate random stream.

Compare the two horizons **within the policy-label column**. If the trade-off disappears there, the shared label is a better intervention point than the horizon. If it persists, repeat that column with the representation gradient detached. Inspect whether gains come before the first observed positive reward, in the delay from discovery to reliable evaluation, or in final retention. Full budgets matter in all cases.

### Then isolate the new collection rule

Build the proposed learner first in one-step mode. When porting, check the same batch, weights and random numbers against the reference losses. Introduce deterministic bootstrapping, gradient detachment, neutral curiosity, actor scaling, replay sampling and block cadence individually. Keep an experiment manifest of each difference. Compare the following four arms with identical networks, samples per update and interaction budgets.

| Arm | Collection | Targets | Comparison |
|---|---|---|---|
| A | All workers use smooth noise | One step | Reference under the new cadence |
| B | Three schedules from section 3 | One step | B vs A measures what collecting different experience buys |
| C | Same schedules as B | Follow the recorded policy until the first cut | C vs B measures the value of longer credit |
| D | Same schedules as B | Follow every fresh sequence up to 64 steps, even through exploration | C vs D tests the value of cutting at interventions |

First run B, C and D on a common recorded block with frozen networks. Verify B and C agree immediately before each exploratory action, and C and D agree throughout fully clean sequences. Then train online with paired initializations. As policies diverge, their trajectories will differ. Only the recorded-block comparison holds data exactly fixed.

Use Walker, sparse Cartpole and Hopper at 300k, Humanoid at 500k, and StackCube and Door at 2M. Use three seeds for screening and two additional independent seeds for confirmation. Extend close comparisons on the 300k and 500k tasks to ten seeds before making a ranking claim. No performance-based early stopping. Log per-seed returns, success, area under the learning curve, last-quarter deterioration, and effective horizons by worker schedule. On Hopper also measure the fraction of starts whose targets actually include the next payout.

**Proposed decision rule.** Advance C if it beats B on at least two of Walker, Cartpole and Hopper in four of five paired seeds each, while losing at most five percentage points of mean StackCube success. Require at least 75% mean StackCube success, 80% Door success and 90% of the rerun `c11` mean Humanoid return. Compare against the best fixed control on all six and show any losses. If D matches C within five success points or 5% of the return scale defined below on every task, prefer the simpler rule after checking for rare collapses. These are engineering thresholds set in advance. Five seeds give limited precision.

### How failure would change my plan

| Observation | Next experiment |
|---|---|
| Few successes even in exploratory data | On Apple and Box replace the single probe with a fixed perturbation lasting 8 or 16 steps on a random subset of action coordinates. Mark every perturbed step exploratory. Compare discovery and drop rates with the same number of probe actions spread independently over time. |
| The collector succeeds repeatedly but the deterministic policy fails | Evaluate noisy and deterministic actions from saved snapshots. Compare predicted action rankings with realized continuations on fresh training rollouts. If rankings are wrong, address value learning. If rankings are right, test a small same-state action imitation update for candidates that both critics prefer. |
| Hopper remains weak despite many long targets | Vary payout period over 1, 10 and 50 on the same underlying Hopper. Cross it with eight-step history versus a recurrent encoder with 64-step burn-in. Payout phase and accumulated reward are hidden, so credit length alone may be insufficient. |
| A skill appears and later disappears | Reload early and late snapshots on identical evaluation seeds. Compare the rate of revisiting successful states and their value errors. Test more uniform replay alone if successful regions lose coverage. |
| The model agrees with itself but ranks actions poorly | Disable only its actor contribution. Keep prediction training, data collection and the curiosity coefficient fixed. Test whether error on held-out real trajectories predicts when rollouts hurt. |

## 5. What would count as generalization

**Treat all 19 previously discussed tasks as development data.** Report them all, including failures. Freeze a single code revision, hyperparameter file, run budgets, seed lists, comparison methods and scoring script before training on the following proposed holdouts. I found local registrations and no matching run names in this checkout. Check historical aliases before sealing the list. The adapters still need smoke tests.

| New task group | Proposed environments | Training steps each |
|---|---|---|
| DM Control | `ball_in_cup/catch`, `finger/spin`, `hopper/hop`, `swimmer/swimmer6` | 300k |
| Meta-World | `faucet-open-v3`, `shelf-place-v3` | 300k |
| ManiSkill | `LiftPegUpright-v1`, `RollBall-v1` | 2M |

Use five fresh paired training seeds, 10 through 14, and the standard 16 deterministic evaluation episodes per checkpoint. Report success where provided and episode IQM everywhere. Use the same simulator settings, observation access, task budgets and checkpoint grid for each method. Worker counts may follow backend constraints, recorded in the manifest. No task ID enters the learner. Also test fresh layouts or physics parameters without learning during evaluation, and report those shifts separately from training on new tasks. Compare against fixed `c11`, `v7`, PPO and SimBaV2-SAC. Include a separate SimBaV2 control with eight-step history and the same sustained noise to isolate the contribution of memory and exploration. Report their native update rates, wall time and accelerator hours, plus a matched-time comparison. Limit any winning claim to the methods actually run.

**Scoring.** Use success as the primary metric wherever available, otherwise return IQM. Express success on [0,1]. For returns use a common task scale equal to the maximum of 1 and the largest absolute difference between a fixed baseline's seed mean and a uniform-random policy's mean. Divide each method's improvement over random by that scale. Report raw values beside scaled scores. A random-policy result near the best control makes normalization fragile, so flag those tasks.

Rank fixed methods by the mean of their worst quarter of task scores, breaking ties by overall mean and then learning-curve area. On eight holdouts the worst quarter is two tasks. Show paired seed differences and 95% intervals by resampling tasks and paired training seeds, along with individual seed scores. Evaluation episodes are nested inside a run. Require an improvement in both worst-quarter and overall mean over the strongest fixed comparator, with no new zero-success task where a comparator exceeds 50%. If uncertainty spans a reversal, report the outcome as unresolved. Any redesign consumes this holdout set.

**Separately test whether experience transfers.** The [earlier transfer study](../src/paradigms/jepa_transfer_study.py#L1-L35) is the relevant precedent. At 150k on Walker, the three-seed means were [584 from scratch](../results/transfer_scratch_transformer/), [678 with predictive pretraining](../results/transfer_jepa_pretrained/) and [705 with reconstruction pretraining](../results/transfer_gen_pretrained/). Those are small samples on a different learner. They justify a controlled comparison.

Pretrain the history and dynamics backbone on development tasks only, sampling tasks uniformly with learned input and output adapters for different dimensions. For each new task initialize fresh adapters, reward and value heads, actor, replay and statistics. Compare a transferred backbone with an identical randomly initialized backbone at 10k, 50k, 150k and the full budget. Run this as a prespecified parallel study with no holdout feedback into design. Report the cost of pretraining separately. A gain here would show faster adaptation from past interactions. A strong from-scratch result alone establishes only that the same learning procedure travels well.

**I would start by restoring the reference weighting function, testing resets and separating the two label paths for the 12-run comparison.** If separating the labels recovers precision and delayed credit, keep that simpler solution as the method to beat. The collector proposal earns its extra complexity only by improving the weakest tasks under the same interaction budget.
