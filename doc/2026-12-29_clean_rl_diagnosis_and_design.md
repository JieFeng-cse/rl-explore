# How I would develop CleanRL from here

29 December 2026 · [Plain-language progress report](2026-12-29_clean_rl_progress_in_plain_language.md) · [Independent tests and data](2026-12-29_clean_rl_audit/README.md)

## 1. My judgment

I would keep the rewrite. It has produced a genuinely useful capability and given us enough access to the learned policies to investigate failures. **I would keep one actor, one pair of action critics and the short predictive model. I would freeze the current one-step recipe, test one alternative credit rule under matched sampling, and make retention a separate experiment.**

A good result for this project is one configuration that can be trained from scratch on a new control task with a low chance of failure. It needs to preserve performance on easier tasks, learn hard ones reliably and use a defensible amount of computation. We have evidence for progress on the first part, some evidence on the second, and little on the third. Success on untried tasks is still open.

I agree with the [latest review](2026-12-29_review_of_clean_rl_results_and_next_steps.md) about keeping two candidates. I would change the order of experiments. Before expanding to ten runs across eight tasks, I would isolate a sampling difference, investigate the two reproduced collapses, and finish the tests on Door and StackCube. Starting a broad comparison now could establish which package wins while leaving us unable to explain why.

Throughout the checkpoint comparisons, **v2** means `v2_td1_fast_proj` and **v3** means `v3_lambda_unit`. I use the full names for the other presets. IQM is the average of the middle half of episode returns. Each training seed contributes one IQM to the reported mean.

## 2. What the implementation got right

**The most important result is joint performance.** The same `v2_td1_fast_proj` preset reached 100% final success in all three finished Door runs and both finished StackCube runs. I reloaded the final policies on new episode seeds and got 96/96 and 62/64. The two tasks use different simulator counts and the same update rates per transition. This materially narrows the historical trade-off. It does not identify which change fixed Door. The simulator repair, learning rule, update allocation and optimization all changed relative to historical controls.

**The learner now asks two distinct value questions.** The [critic target](../src/clean_rl/trainer.py#L326-L350) estimates the return after the stored action. The [latent value label](../src/clean_rl/trainer.py#L581-L585) estimates the return after the moving-average policy acts at the current state. The [detached value head](../src/clean_rl/trainer.py#L641-L655) cannot send its loss gradient directly into the history encoder. This addresses the shared-label problem identified in the [general learner design](2026-12-29_GENERAL_INTERACTION_LEARNER.md). The state value can still inherit mistakes from the critic. Test it against actual policy continuations.

**The reset repair works in a real worker.** I ran 402 Door calls with zero actions. Time limits occurred on calls 200 and 400. Replay received the final observation, the actor received a distinct reset observation, and calls 201 and 401 applied actions. See the [adapter](../src/eval/external_robotics_2m_benchmark.py#L92-L155) and [test output](2026-12-29_clean_rl_audit/checks.txt). Old runs through the previous adapter remain useful context. A fair algorithm comparison requires rerunning the relevant controls through the same adapter.

**The tests now support better questions.** The existing CPU tests passed, including the scan against a scalar reference, the intervention example, the detached head and evaluation parity on a synthetic trajectory. I independently checked 1,600 lambda returns against a forward accumulation. The recurrences passed. The first new training experiment also answered a meaningful question. Accelerating all updates in `td1_fast` helped sparse Cartpole in each paired seed. A one-step learner can handle sparse reward in this setup. This narrows the explanation of the earlier failure without identifying its cause.

The main engineering decision I would preserve is the ability to reload a complete policy, including how it processes observations. That made the following tests possible.

## 3. Separate finding a skill, learning it and keeping it

A final score is a poor guide to which part needs work. I would classify each run using the event history below. The diagnosis should determine the next experiment.

| Observation | Example in these runs | What to check next |
|---|---|---|
| Neither exploration nor evaluation develops useful behavior | DMC Walk v2 seed 1 stays near 2 while the other two finish at 656 and 746 | Identify the first sustained improvement in training episodes and how often it recurs. Check whether the actor ever sees useful examples. |
| Exploratory data occasionally succeeds, deterministic evaluation fails | Door v2 seed 2 has collector successes long before its first evaluation success at 1.5M | Save successful episodes and compare how the critic ranks the successful and policy actions from matched histories. |
| A learned behavior degrades | Hopper v2 seed 1 falls from 3,201 at 275k to 379 at 300k | Re-evaluate both snapshots and exchange components. Inspect what changed in action selection. |
| A behavior stops partway through a task | Apple moves horizontally but fails to reach the bowl | Measure height, contact, displacement, placement and withdrawal separately in training and evaluation. |

### What actually changed in the two collapses

I compared the earlier highest-IQM policy and final policy on the same 32 new episode seeds. I then exchanged the actor, encoder and normalization statistics in all eight combinations. These are interventions on saved policies. They establish sensitivity at inference. The cause of the training change could lie elsewhere.

**Hopper, v2 seed 1.** The earlier actor scored 3,012 to 3,218 across all four choices of encoder and statistics. The final actor scored 348 to 393. Restoring only the earlier actor also recovered most of seed 0's lost return, from 1,191 to 2,604. The most useful question is what the actor was encouraged to do in the last 25k transitions. A longer return by itself does not explain the loss of a skill that was working for three consecutive evaluations.

**Walker, v3 lambda unit seed 0.** The complete final policy scored 230. The final actor with the earlier encoder and statistics scored 4,428. Even with both networks fixed at their earlier weights, replacing the earlier statistics with the final statistics reduced the score from 3,260 to 734. This is consistent with sensitivity to how observations are represented. The two checkpoints are 75k steps apart. We cannot tell whether a sudden change at 275k caused the last drop because only the best and final weights survive.

This effect varies by run. Restoring only earlier statistics reduced Walker v3 seed 1 from 1,975 to 1,592. I would avoid a universal rollback rule. [All one-component swaps](2026-12-29_clean_rl_audit/panel.jsonl) and [full comparisons](2026-12-29_clean_rl_audit/swaps.jsonl) include unsuccessful interventions.

### Apple is a more specific problem than the score suggests

The two interim policies came from 1M and 750k. In fresh episodes the apple advanced horizontally by an average maximum of 22.8 and 24.7 cm. While the simulator reported a grasp, the average maximum lift was only 3.5 and 3.7 cm. The closest distance to the bowl center averaged 17.4 and 15.5 cm. The task requires 5 cm and the hand above the bowl. None of 64 trials even reached the placement radius.

This rules out a release-only explanation for those policies. It leaves several possibilities. The hand may be pushing the apple, losing a load-bearing grip when it lifts, or learning to hold a rewarding pose. A grasp indicator does not settle that distinction. One collector interval in seed 1 reports 0.1% success. That is a reason to capture the rare trajectories before assuming complete failure of exploration.

## 4. Where the current comparisons mislead

### Update count is part of the algorithm

The [runner](../src/clean_rl/runner.py) scales updates with worker count. The [trainer](../src/clean_rl/trainer.py#L528-L556) can also take additional critic steps and move the target critic on each of them. The reported `utd` counts outer updates. Compare actual optimization work after warmup.

| Preset | Actor and model updates per transition | Critic updates per transition | Critic updates at 300k |
|---|---:|---:|---:|
| td1, pol_follow, td_retrace, v2_retrace | 0.125 | 0.125 | 37,000 |
| td1_fast | 0.5 | 0.5 | 148,000 |
| v2_td1_fast_proj, v3_td1_fast, v3_lambda_unit | 0.125 | 0.5 | 148,000 |
| v3_lambda_fast | 0.125 | 0.25 | 74,000 |

Thus the 100% versus 4.2% Door comparison between v2 one-step and v2 Retrace also includes a fourfold difference in critic updates and target movement. Turning on projection also disables actor and critic weight decay in the [optimizer setup](../src/clean_rl/trainer.py#L218-L245). A projection experiment should set weight decay explicitly in both conditions. Report actual transition count, actor steps, critic steps, replay samples, elapsed time and device sharing. Matching optimization counts still leaves different forward-pass costs.

### The closest comparison still changes replay

The most informative pair is `v2_td1_fast_proj` and `v3_lambda_unit`. Both use smooth exploration, unit row projection and four critic updates per actor update. On Walker, lambda improves the full learning curve in all three paired runs. On Hopper, the result depends on when one measures it.

| Task and measure | v2 one-step | v3 lambda unit |
|---|---:|---:|
| Walker final | 1,345 | 2,797 |
| Walker mean of last three evaluations | 1,166 | 2,660 |
| Walker area under curve divided by budget | 810 | 1,792 |
| Hopper final | 1,600 | 2,266 |
| Hopper mean of last three evaluations | 2,502 | 2,345 |
| Hopper area under curve divided by budget | 1,381 | 1,471 |

The [one-step sampler](../src/clean_rl/trainer.py#L328-L350) draws 256 independent recent starts. The [sequence sampler](../src/clean_rl/trainer.py#L403-L427) draws 64 recent chunks of 64 steps, then [picks four starts per chunk](../src/clean_rl/trainer.py#L508-L525) from offsets 0 to 15. The latest possible start is at index `ptr - 49`. The newest 48 transitions per worker are excluded from that recent half. With 128 workers, that is 6,144 transitions. They remain eligible in the uniform half. The joint update also passes those sampled indices to the model and actor. This changes sample age and correlation throughout training.

A zero-trace control using the **same chunks and starts** would isolate the return rule. This is a smaller and more informative change than another configuration combining new settings.

### What the return rules actually estimate

The AR(1) collector adds temporally correlated noise. The current v2 Retrace and v3 lambda presets use [action distance](../src/clean_rl/trainer.py#L481-L506) to decide how much of a recorded continuation to keep. They do not use the proposed record of ordinary policy actions. The [optional exact_is mode](../src/clean_rl/trainer.py#L1007-L1010) computes a Gaussian density without conditioning on the previous noise. For correlated noise the conditional mean shifts and the variance shrinks. A deterministic policy step also has a point mass. I would leave this option out of the main comparison and describe the tested method as a heuristic trace.

The lambda recursion correctly computes a weighted combination of returns. But the continuation can include an exploratory mistake. In the [two-step test](2026-12-29_clean_rl_audit/checks.py), ordinary continuation is worth +1 and a later exploratory action pays −10. With continuation weight 0.9, lambda assigns −8.811 to the earlier step. Cutting before the intervention gives +0.99. The corrected residual calculation also gives +0.99 when the critic already knows the mistake is worth −10. That last condition is a substantial assumption. None of these tests proves stability of a learned actor, learned representation and changing critic.

A 64-step chunk does not imply strong 50-step credit. In the v3 unit preset a payout on the 50th action contributes at most `(0.99 × 0.92)^49 = 0.0103` directly to the first target, assuming no cut. Some starts are much closer to a payout, and the value estimate can propagate information through repeated updates. Log the weighted contribution of the next payment as a function of distance. The current effective-horizon metric combines the one-step and sequence halves and stores a single update at each evaluation.

### The recorded-policy experiment is incomplete

The [block collector](../src/clean_rl/trainer.py#L929-L945) acts with a frozen encoder, actor and normalizers. During learning the [bootstrap](../src/clean_rl/trainer.py#L382-L387) uses evolving target networks and current statistics. The imagined policy uses the evolving moving-average actor too. This differs from the frozen continuation specified in the general learner plan. The difference may be small, but it should be measured.

The first wave also changed the update cadence, exploratory share and replay mix. A plain `td1` run with block collection would still sample the recent window instead of the latest block. For the missing control, use the policy-follow code path and set the continuation flags to false **for target construction only**. Keep the true flags for diagnostics. That gives a one-step target at exactly the same starts.

The first-wave Cartpole runs did occasionally collect reward. For example, [pol_follow seed 1](../results/clean_rl_wave1/pol_follow/dmc_cartpole_sparse_seed1.json) ended with collector mean 17.12. The poor outcome is failure to turn sparse observations into reliable control. The recorded-policy hypothesis remains unproven.

### Door exposes a measurable calibration error

The [Door reward](../src/eval/external_robotics_generalization.py#L353-L368) has three bonuses totaling at most 20 and otherwise nonpositive terms. With discount 0.99, a true discounted external return cannot exceed `20 / (1 − 0.99) = 2,000`, even with unlimited continuation. The critic target contains no entropy reward.

The logged [replay-batch mean Q](../src/clean_rl/trainer.py#L735-L739) reached 3,171 in v2 Retrace seed 1 at 750k. It also ended at 2,089 and 2,145 on two successful v2 one-step runs. This is direct evidence of overestimation. It does not establish that overestimation caused Door failure or that only one trace rule has the problem. An undiscounted 200-step evaluation score above 3,000 is compatible with this bound.

Use the bound as an audit signal only. A task-specific cap in the learner would undermine the goal. On replay histories, report both critics, their minimum, their target and the percentage exceeding any known reward bound. On matched simulator states, compare predicted differences between actions with realized discounted differences. A critic can be biased in absolute units while ordering actions usefully.

## 5. The learner I would build

I would start from the working v2 learner. The changes below are proposed experiments. They have not been trained.

### One common base

- **Inputs.** Keep eight observations, seven executed actions, observation differences, the direct recent-action inputs and the current pose. Repeat the reset observation and zero earlier actions. No task identifier, reward history or diagnostic labels enter the deployed actor.
- **Representation.** Keep the two three-step dynamics predictors, observation reconstruction, reward and continuation losses. The two value losses stay detached from the representation. The auxiliary next-change loss proposed in the one-step note is absent from the [current loss](../src/clean_rl/trainer.py#L644-L650). Leave it absent in the reference and document that difference.
- **Control.** Keep the Gaussian actor, deterministic evaluation, twin action critics, separate policy-value readout and current actor scaling. Keep the current ratio of four critic updates per actor update. The actor can consult the short model rollout, but the degree of agreement between two predictions is only a heuristic for accuracy.
- **Collection.** Use the existing smooth noise for the main comparison. Test held changes in motion separately. Never increase replay probability because a transition happened to succeed in this comparison.
- **Implementation.** Separate sampling indices, target calculation and optimization. A sampler returns start indices, future indices and masks. The return operator receives those tensors and frozen bootstrap values. It cannot change which histories the actor and encoder train on. Take training snapshots before changing this interface and compare losses on the same fixed batch.

### First experiment, isolate the effect of longer credit

| Condition | Recent starts | Return |
|---|---|---|
| A, frozen v2 | Independent samples | One step |
| B, sampling control | Same chunks and offsets as C | Lambda scan with all continuation coefficients zero |
| C, frozen v3 lambda unit | Current v3 chunks and offsets | Current v3 lambda coefficients |

Use the v3 unit path for B and C. In both, keep the older half of the batch one-step. Compute identical reference actions and draw identical indices before branching. Assert that B equals a direct one-step calculation on those indices, including resets and timeouts. Use common initialization and separate random streams for replay and exploration. Once actors diverge, online data will differ.

- **B beats A and C tracks B.** The replay distribution deserves the credit. Test whether changing sample age alone reproduces it with cheaper independent draws.
- **C beats B consistently while holding manipulation performance.** Adopt the single lambda pair and stop adding value heads.
- **C beats B on Walker but loses Door or StackCube.** First check how often actual exploratory actions enter the targets. Test the recorded-policy comparison below before adding a second pair.
- **Neither beats A reliably.** Keep v2. Work on retention and exploration using direct evidence from those failures.

### Second experiment, protect demonstrated skills

Save actor, encoder and normalizers together every evaluation. For the last quarter of diagnostic runs, save resumable checkpoints with critics, optimizer state, random streams and replay metadata plus access to the corresponding replay data. A true continuation also requires simulator and collector state. Where restoration is unavailable, run paired independent replicas and label them accordingly. Never deploy the best checkpoint chosen on the reporting seeds.

Keep a fixed sample of raw training histories and actions for diagnosis. At each checkpoint, measure the change in the deterministic action on these same histories, the shift in normalized inputs and the change in encoded state. Log the improvement predicted by the direct critic and by the imagined rollout separately. Compare their action rankings on real matched continuations where the simulator permits it.

**Hopper test.** First disable only the imagined contribution to actor improvement using the existing `use_mve_rollout` switch while retaining model training. If model and critic disagree and the direct actor retains its gait, check that Humanoid still learns before adopting the change. If both scores favor actions that fail, investigate the critic. If action drift is large despite small predicted gains, separately test a penalty on squared changes in deterministic action versus a lagged complete policy on the same raw histories. Choose its coefficient once on development tasks. Apply no penalty in the reference. Reject it if it prevents discovery or delays first success materially.

**Walker test.** Freeze only observation and difference statistics after a predeclared 150k steps on the 300k task. Use the same frozen values in collection, replay and evaluation. Leave the encoder trainable. Compare the final score, the last three evaluations, action drift and clipping rates. If this helps, test a common freeze fraction across tasks that change their state distribution late. If it hurts, check slower encoder updates separately. A swap at inference establishes sensitivity. Its effect during training still needs a controlled test.

Run these as separate tests. Combining them would again obscure which component mattered.

### Third experiment, diagnose exploration

For Apple, the existing `v2_td1_fast_held` offers a separate test of perturbing a subset of joints. Its timing and worker selection differ from the matched action control proposed below. Compare it separately with `v2_td1_fast_proj`. The [held-motion implementation](../src/clean_rl/trainer.py#L978-L992) selects the upper half of the exploratory worker indices. Those workers already have the most persistent noise. Retain the same index assignment in the control, and report worker groups separately. In a later test randomize the treatment within matched persistence groups.

Record peak height, displacement during each continuous grasp, closest approach to the bowl and to the point above it, loss of grasp, placement, withdrawal and sustained success. Inspect a few recorded successes, near misses and ordinary attempts. Keep all of these fields out of the training objective. The current collector reads top-level grasp after autoreset and misses the final-step flag. Select `final_info` under its mask on resetting workers. The [small test](2026-12-29_clean_rl_audit/checks.txt) reproduces the issue. No collision-stack overflow was visible in the new logs I checked. Keep an explicit overflow check and record the effective simulator configuration.

If held motions improve lift and closest approach with no repeated successes, the collector has reached a new stage. If it repeatedly succeeds and the deterministic policy does not, compare candidate action rankings from those states and track how often the successful transitions enter training. If motion coverage and success both stay flat, drop the change. A task-specific lift bonus would answer a different research question.

For sparse Cartpole and DMC Walk, log first positive or sustained high-return episodes, their recurrence and the first reliable evaluation. A zero evaluation can reflect rare discovery, a policy that cannot repeat a discovery, or a lost skill. Choose a sustained-return threshold before each analysis. On Hopper also count the fraction of sampled starts whose target includes the next payout, splitting scheduled payments from episode-end rewards.

### Exploration through representation noise

**Hypothesis.** A small, persistent perturbation inside the actor might produce coordinated changes across joints that adapt as the robot moves. On Apple, the opportunity is to discover a lift while preserving finger contact. The risk is that a small change destroys an already useful grasp. The Walker swaps establish sensitivity to the representation. They give no evidence yet that random perturbations will be useful.

#### Where to inject the noise

For a clean feature vector `h`, let `f(h)` be the rest of the actor, including the final `tanh`. Draw a direction `e` from a standard multivariate Gaussian and use `f(h + σe)`. For small perturbations, the change in action is approximately `σ J_f(h) e`. Across independent draws at a fixed input, its covariance is approximately `σ² J_f(h) J_f(h)ᵀ`. The network can couple joint movements. Those correlations could help or hurt.

One detail of [this actor](../src/clean_rl/networks.py#L234-L268) matters. Its last hidden vector feeds a linear mean head. Adding a constant vector just before that head produces a fixed offset `σ W e` before squashing, for fixed weights. The final `tanh` still changes the size of that effect. I would inject the perturbation just after [`trunk.in_proj`](../src/common/building_blocks.py#L96-L119), **before the nonlinear residual blocks**. This lets the same direction affect the pre-squash action differently as the state changes. Keep the direct `fc_pd` path clean.

For a direct test of state representation noise, perturb only the actor's copy of [`z_mh`](../src/clean_rl/networks.py#L135-L151), the 64 features that combine current pose and history. Restore its original vector norm before applying `c_align`. Keep the 32 history features `c_sys` unchanged. A separate follow-up can vary those features alone if we want to test sensitivity to inferred dynamics.

#### How to run it

Start with `v2_td1_fast_proj` and change only the [collector](../src/clean_rl/trainer.py#L919-L950) after warmup. Draw a separate direction per worker and hold it for 16 environment steps, resampling at every episode reset. Sixteen is an initial experimental choice. Recompute the clean features from the current history on every step. Hold only the random direction. For the actor experiment the proposed calculation is

```text
s = clean control state from the current history
h = actor.trunk.in_proj(s) + σ × worker_direction
h = actor.trunk.out_norm(apply_residual_blocks(h))
action = tanh(actor.fc_pd(direct_inputs) + actor.fc_res_mean(h))
```

In the pure representation conditions, this action replaces the usual noisy collection action. Leave the entropy objective, policy updates, critic, predictive model, bootstrap and deterministic evaluation unchanged. Store raw histories and the action actually executed. Record the perturbation source and duration for diagnostics. Mark perturbed actions as exploratory if later testing the recorded-policy method. Never pass the random direction to the evaluator.

| Collection condition | What it tests |
|---|---|
| Existing smooth AR(1) action noise | Reference performance |
| Direct action offset held for 16 steps before `tanh` | Whether persistence alone explains the gain |
| Actor hidden noise held for 16 steps | Whether the nonlinear actor produces useful coordinated changes |
| Actor hidden noise redrawn every step | Whether persistence matters at the same injection point |
| Actor-only copy of `z_mh`, fresh each step or held for 16 | Whether varying the encoded state helps, and whether it needs persistence |
| Persistent actor hidden noise plus reduced AR(1) noise | Whether combining coordinated changes with local exploration helps |

Start with the first three conditions. Compare them on the same saved training histories before spending a full training budget. For each condition measure the root mean square difference between the perturbed action and the clean deterministic action **after squashing**. Calibrate the noise scale to match the reference magnitude using training histories only. Use the same calibration procedure across tasks. Track the realized magnitude, action saturation, cross-joint correlations and persistence during training. Include both noise sources in the hybrid condition's total budget. Verify that zero perturbation reproduces the clean actor and that a reset clears the old direction.

#### How to decide whether it helped

Use paired training seeds and equal interaction budgets. On **Apple**, measure lift during continuous grasps, drops, closest approach and repeated placements. On **DMC Humanoid Walk**, measure time to sustained walking and how many training runs get stuck. Use **Walker** and **StackCube** to check for loss of balance or precision. Report exploratory performance and deterministic evaluation separately.

If both persistent alternatives improve equally over AR(1), prefer the simpler held action offset. If hidden perturbations improve discovery but the clean policy cannot repeat those successes, inspect what replay and the critic learned from the successful sequences before increasing noise. Advance the method only if the clean policy improves across training seeds and retains existing skills.

A later idea is to give the actor a separate learned behavior code, `π(s, e)`, held constant over several steps. This would require a learning signal that makes different codes produce useful, distinct behavior and a defined way to choose a code at deployment. I would defer that architecture change until the collection-only experiment shows a benefit.

### When I would return to the recorded-policy idea

Only if longer credit helps locomotion and hurts precision under matched sampling, compare three returns on the same frozen collection blocks. Use one step, follow the recorded ordinary policy until the next exploratory action, and follow every action to the block boundary. All three use identical starts, frozen reference actions, replay split and update cadence. Keep the critic reference convention the same. Compare with an ordinary noise control under the same cadence to identify the effect of collection.

Check exact agreement on a fully ordinary block and immediately before an exploratory interruption where appropriate. Verify a terminal, a timeout with a pre-reset bootstrap and a block boundary. Save the snapshot identifier and the action source. Measure how far each target really goes. If the intervention rule buys nothing over the simpler alternatives, retire it. I would consider a second critic pair only after both alternatives have reproducible, complementary errors on the same histories and a single pair fails the cross-task test.

## 6. Run order and decisions

These are proposed research decisions for future runs. They were chosen after seeing the current results. They do not turn the existing runs into a preregistered comparison.

1. **Preserve the current work.** Let full-budget runs finish. Save one immutable source revision, adapter versions, resolved configurations and result hashes. The [runner cache](../src/clean_rl/runner.py#L335-L360) currently checks completion by filename and step. Include the source and configuration hashes in reuse checks. Store actual collection steps at each evaluation because blocks can cross the nominal step. Save snapshots at every evaluation, with training-only diagnostics on separate random streams.
2. **Screen A, B and C on Walker and Hopper.** Pair three training seeds at 300k per task, then add two fresh pairs for confirmation. Five seeds across three conditions and two tasks cost 9M training transitions from scratch. Reuse a saved control only if its code and settings can be verified. Compare B against A and C against B on final IQM, area under the curve and late deterioration. Collect the retention diagnostics during this test.
3. **Check the cost on the robot tasks.** Finish the existing Door and StackCube comparisons. Test the candidate on both at 2M, bringing the reference and candidate to at least five independent training seeds before a strong reliability claim. Reproduce historical Door controls on the corrected adapter if attributing the repair to the algorithm. For the historical Walker control pin a runnable v7 weighting function as described in the [earlier audit](2026-12-29_GENERAL_INTERACTION_LEARNER.md). Use a separate table for historical reproduction.
4. **Choose whether to expand.** As a screening rule, I would want a candidate to improve Walker's learning-curve area in at least four of five training pairs and raise its mean final score. I would require at least 90% mean Door success and 75% StackCube success, with neither success rate declining by more than five percentage points from the reference. Report each failed seed. A gain that depends on a single run, or a change in ranking under the last-three metric, needs more evidence. Five pairs guide spending. They cannot establish small differences. If the decision remains close, extend to ten paired training seeds on the disputed tasks.
5. **Check the remaining tasks and cost.** Compare the selected candidate and reference across all eight standard tasks. Include PPO and SimBaV2 under the same evaluation protocol, plus a SimBaV2 comparison with equivalent history and exploration access. Report interactions, elapsed hours under matched hardware, update counts and any changes to baseline inputs. Keep task scores separate. A high Walker return cannot cancel zero success on a robot task.
6. **Freeze once for generalization.** Treat previously inspected tasks as development tasks. Use the [proposed fresh tasks](2026-12-29_GENERAL_INTERACTION_LEARNER.md) only after checking aliases, pinning budgets and freezing configuration, selection rules and seeds. Report the entire panel once. Reusing a learned representation on a fresh task is a separate transfer experiment requiring an identical randomly initialized control.

## 7. What I would call a result

A strong result today is that the new implementation supports one repeatable recipe for Door and StackCube across the completed runs, and that faster one-step learning works on sparse Cartpole. A second result is that late drops survive fresh evaluation and can have different causes at inference. Those are useful even if the next credit rule fails.

The result I would aim for next is more specific. **Under one fixed training recipe, can the learner acquire a gait reliably, keep it to the end, and still perform the two manipulation tasks?** If the answer is yes under matched comparisons, expand. If the answer is no, the saved histories, value estimates and component tests should tell us which decision to revisit.
