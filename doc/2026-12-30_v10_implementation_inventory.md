# Version 10 implementation inventory: every design and trick, one by one

Date: 2026-12-30

Scope: the frozen preset `v10_unified` as it is in the code today. Files covered: `src/clean_rl/networks.py`, `config.py`, `eval_actor.py`, `trainer.py`, `optimizers.py`, `buffer.py`, `runner.py`, `src/envs/suite.py`, `src/eval/protocol.py`, `src/eval/paper_benchmark.py`, and the environment construction in `src/eval/external_robotics_generalization.py` and `src/eval/external_robotics_2m_benchmark.py`. No code was changed and nothing was run on the graphics cards. Setting values were resolved with the project's own `build_config`.

How it was made: five readers each went through one part of the code from top to bottom and wrote one entry per mechanism. Each entry says what the mechanism does, the formula with its constants, where it is in the code, the setting and its value in `v10_unified`, and the reason. A reason is marked "stated" when it comes from a code comment or a project document and "inferred" otherwise. Small checks were run on the processor only.

Size: 256 numbered entries in five parts.

| Part | Covers | Entries |
|---|---|---|
| 1 | Network architecture, configuration fields, evaluation actor | 58 |
| 2 | Observation normalisation, value targets, critic update, perception and world model losses | 50 |
| 3 | Actor update, entropy coefficient, update schedule, all optimizers | 49 |
| 4 | Data collection, exploration, replay buffer, evaluation, checkpoints, outer loop | 45 |
| 5 | Preset lineage from wave 1 to version 10, per-task settings, environments, evaluation protocol, ablation presets | 54 |

Each part ends with two lists: mechanisms that are in the code but switched off in version 10, and points that look wrong or risky.

## The algorithm in one page

Data collection. Training runs 32, 64 or 256 parallel environments, chosen from the task name. Each environment has a fixed role for the whole run, set by its index: one quarter act without added exploration, one quarter run exploration probes, and one half act with full action noise. Data is collected by the live copy of the actor, which reads the slowly moving target copy of the encoder.

Loop. The trainer collects 128 or 256 environment steps and then runs 16 or 32 updates. That is 0.125 actor updates and 0.5 critic updates per environment step. One update is four critic steps, one encoder and world model step, one actor step and one entropy coefficient step, in that order.

Encoder. The encoder turns the current observation, a window of the last 16 steps and a system identification vector into a latent state. It is trained only by the world model losses (prediction of the next latent, reward and continuation, plus a tether to the target encoder). The critic and actor losses send no gradient into it.

Critic. Two critics each predict a distribution over returns. A batch has 1,024 rows. Half are recent sequence chunks (512 rows from 64 trajectories in the newest 36,000 environment steps, or 98,304 with 256 environments) and get multi-step targets. The other half are drawn uniformly and get one-step targets. The target uses stored rewards only. It contains no model rollout and no entropy term.

Actor. For each state the actor produces one random action and one noise-free action. Both are scored by a blend of the two critics that leans on the lower one. The random action is also scored by a three-step rollout of the learned model. The loss subtracts an entropy term, a penalty for moving away from the averaged actor, and a pull toward stored actions that turned out better than expected.

Actor optimizer. It keeps three copies of the actor weights: a fast copy that takes the raw steps, an averaged copy that is evaluated and used for value targets, and a mix of the two where gradients are taken and which collects data. The weight with which the averaged copy follows the fast copy shrinks over time unless a gate opens. The target encoder and target normalisation statistics slow down in the same proportion.

Evaluation. The averaged actor with the target encoder is run without noise on 16 fixed episodes. The reported score is the interquartile mean of those 16 returns, or the share of the 16 that reached success.

Lineage. Version 10 differs from version 9 in exactly two settings: `use_centered_live_ns_gate` and `window_cache_max_steps`. Part 5, section A shows which version introduced each mechanism.

## Findings that matter most

These are collected from the risk lists at the end of each part. The entry in the part gives the code location.

Learning speed
- The averaging weight of the actor has no lower limit, and its counter never shrinks while the gate is closed. With the pull of the fast copy toward the averaged copy, the policy moves in a steady direction at weight / (weight + 0.001) of the raw step: 0.80 at the full weight of 0.004, 0.50 after about 14,000 gate-closed environment steps, 0.33 after about 48,000.
- The target encoder and the target normalisation statistics follow at 0.75 times that weight, with no floor, while the target critic keeps its rate of 0.005 per critic step. The critic, the actor and the acting policy all read the target encoder, so the representation they see can stop following. This is a second candidate cause of the slowdown, read from the code and not measured.
- The penalty toward the averaged actor is multiplied by 5 with the gate closed and by 3 with it open, so the stated coefficient of 0.03 acts like 0.15 against the other loss terms.
- The live return check can only close the gate. Falling returns let cooling continue.

Settings that do not do what their name suggests
- `use_mve_rollout` changes only the actor objective. The critic target has no model rollout.
- `retrace_onpol_lam` and `retrace_expl_lam` have no effect in version 10. An ablation of either alone changes nothing.
- `bounded_proj_min_cap` = 0.20 never binds. Lowering it has no effect.
- `block_len` = 64 does not shape the loop, and worker roles are never reassigned.
- `gae_qprop_coef` only weights imitation of stored actions. It is not a control variate.
- The random network distillation error is used only to choose among 4 candidate probes. It gives no reward bonus.
- `ablate_single_critic` sets every critic disagreement signal to zero, which switches off every mechanism that reads them. It tests more than "one critic instead of two".

Comparability of runs
- "Zero per-task switches" holds for the preset only. `build_config` sets 256, 64 or 32 parallel environments from the task name. That changes the recent replay window (36,000 against 98,304 steps), the random warm-up per environment (125 against 16 steps), the number of probe workers (8 against 64) and the update burst (16 against 32).
- Resume does not restore the replay buffer. A resumed run continues with trained networks and an empty buffer, and the result file does not record that a resume happened.
- ManiSkill3 tasks are trained on graphics card simulation and evaluated on processor simulation, and the two solve hand pose commands differently.
- Whether the history cache on the graphics card is used depends on free memory at start-up, which can differ between otherwise identical runs when jobs share a card.

Evaluation
- Every score comes from the same 16 evaluation seeds, and the final score is a single evaluation. On Meta-World the 16 episodes cover 12 of the 50 goals.
- The evaluated policy (averaged actor) is not the collecting policy (live actor). Collector diagnostics and the live return gate describe the second one.
- Success is latched: reaching the goal at any step counts, even if the object is dropped afterwards.
- The ratio of final to best score divides one evaluation by the best of up to 21, so it sits below 1 from noise alone.
- The summary pools whatever result files exist, without checking budget, configuration or matching seeds.

Possible errors
- In the model rollout variance the latent disagreement term is not divided by 128 when `use_pure_latent_mve` is True, so it is on a different scale from the other two terms and 128 times larger than in older versions.
- The input layers of the actor trunk, the fusion trunk and the latent actor trunk keep the library default initialisation while other hidden layers are orthogonal, which also gives them tighter row-length caps (about 1.15 against about 1.68).
- The reward head lacks the starting bias that the value heads get, so it starts uniform over a grid reaching plus or minus 40,250.
- At most two time-limit endings per 64-step chunk are bootstrapped from the correct observation.
- The world model mixes two normalisations: live statistics for its inputs and reconstruction targets, target statistics for latent targets and the tether.
- Not-a-number values in the update diagnostics are counted and never acted on.


---

## Part 1. Network architecture and configuration

This part covers `src/clean_rl/networks.py`, `src/clean_rl/config.py`, `src/clean_rl/eval_actor.py`, the helper classes they import from `src/common/building_blocks.py` and `src/paradigms/amhc_control.py`, and the construction code in `src/clean_rl/trainer.py` (lines 148 to 500). All paths below are relative to `/data/jiefeng/agent-exploration/rl`.

How it works end to end. Each time step the agent holds the last 16 raw observations and the last 15 actions. A small stack of three convolutions over time reads the 15 pairs of (observation difference, previous action) and produces one history vector of 256 numbers. That vector gives a 48-number "system identification" vector `c_sys`, and, fused with the current observation, an 80-number state vector `z_mh`. Both are scaled onto spheres and joined into a 128-number latent `z`. The actor and the critic do not read `z` alone: they read the control state, which is the directly passed current inputs `u_t` joined with a down-weighted copy of `z`. The actor outputs a mean and a standard deviation for a Gaussian that is squashed by `tanh`. The critic is two networks that each output 201 logits over a fixed grid of return values. A learned latent dynamics model (two members) predicts the next latent, the reward and whether the episode continues, and it is rolled forward three steps with a small copy of the actor that works purely on the latent, to give a second estimate of the action value. At evaluation time a separate processor-only class replays the encoder and actor one step at a time and returns `tanh` of the mean.

Sizes are given for the resolved `v10_unified` configuration (resolved with `build_config("v10_unified", "walker2d_posonly")`). Where a size depends on the task, the formula is given and the example uses 17 observation numbers and 6 action numbers. For that example the parameter counts are 8,590,670 for the encoder and world model (`CausalWorldModel`), 4,598,162 for the critic and 2,199,334 for the actor.

### 1. Observation normalisation and clipping

- What it does: The current raw observation is shifted by a running mean, divided by a running standard deviation, and clipped. Only the current observation is normalised this way. The older observations in the window enter only as differences (entry 2).
- How: `clamp((o - mean) * inv_std, -10, 10)` with `inv_std = rsqrt(var + 1e-8)`. The running tracker `RunningMeanStd` starts with mean 0, variance 1 and a count of 1e-4, and floors the variance at 1e-6 after each update.
- Where: `src/clean_rl/trainer.py` lines 160 to 207, `src/common/building_blocks.py` lines 34 to 69, `src/clean_rl/eval_actor.py` lines 39 to 48 and 204 to 206.
- Setting: `obs_clip` = 10.0. The epsilon 1e-8 and the floor 1e-6 are fixed in code.
- Why: Stated in code only as "Running normalization". Keeping inputs near unit scale for the networks is inferred.
- Notes: Two sets of statistics exist on the graphics card, a live set and a slowly following "target" set (`obs_mean_targ`, `obs_inv_std_targ`). With `use_ema_target_rms` = True the target encoder, the data collector and the evaluation actor all use the target set. How the target set follows the live set is covered in the training part.

### 2. Observation difference normalisation and clipping

- What it does: The difference between consecutive raw observations is divided by its running root-mean-square size, without subtracting a mean, and clipped.
- How: `clamp((o_t - o_{t-1}) * inv_rms, -5, 5)` with `inv_rms = rsqrt(sq_mean + 1e-6)`. The tracker `ZeroCenteredRMS` starts with squared mean 1 and count 1e-4 and floors the squared mean at 1e-6.
- Where: `src/clean_rl/trainer.py` lines 161, 183, 209 to 210. `src/paradigms/amhc_control.py` lines 148 to 162. `src/clean_rl/eval_actor.py` lines 49 to 53 and 207 to 209.
- Setting: `delta_clip` = 5.0. Epsilon 1e-6 fixed in code.
- Why: Inferred. Not subtracting a mean keeps "no change" mapped exactly to zero, which is also the padding value at the start of an episode.
- Notes: The two epsilons differ (1e-8 for the observation variance, 1e-6 for the difference). This is consistent between training and evaluation.

### 3. History window of 16 steps and its padding

- What it does: The encoder sees the current observation plus 15 pairs of (normalised observation difference, action taken just before that difference was observed). Before the start of an episode the window is padded so that differences are zero and actions are zero.
- How: Window length W = 16 gives W - 1 = 15 differences and 15 previous actions. In replay the observation index is held at the episode start (`torch.maximum(index, ep_start)`), which makes the padded differences exactly zero, and actions before the episode start are replaced by a zero action. The collector does the same by repeating the first observation 16 times and zeroing the action history on reset.
- Where: `src/clean_rl/buffer.py` lines 175 to 189, `src/clean_rl/trainer.py` lines 1555 to 1556 and 2253 to 2254.
- Setting: `history_len` = 16 (class default 8).
- Why: Stated in `config.py` line 43: "W=16 exact 15-transition dilated [1, 2, 4] CausalConv1d stem". The three dilated convolutions of entry 5 need exactly 15 inputs to produce one output.
- Notes: `history_len` and `use_dilated_hist` must be changed together. With `use_dilated_hist` = True and a window other than 16 the convolution stack would return zero or several outputs and the following `.squeeze(1)` would not give one vector.

### 4. History input layer that never sees the absolute observation

- What it does: Each of the 15 history pairs is mapped to 256 numbers. The input is only the observation difference and the previous action, never the observation itself.
- How: `h = silu(LayerNorm(Linear(obs_dim + act_dim -> 256)(x)))`. For the example the input is 17 + 6 = 23 numbers.
- Where: `src/clean_rl/networks.py` lines 205 to 206 and 323 to 325.
- Setting: `hist_hidden_dim` = 256 (class default 160).
- Why: Stated in the code comment "Pose-free causal Conv1d stem" and the class description "0 pose shortcut". The inferred purpose is that the history branch must summarise how the system responds to actions, and cannot simply copy the current position.
- Notes: Initialisation is orthogonal with gain square root of 2 and zero bias (lines 225 to 226).

### 5. Three dilated convolutions over time with residual connections

- What it does: Three convolution layers, each looking at 3 time points spaced 1, 2 and 4 steps apart, shrink the 15 history vectors to one vector `h_hist` of 256 numbers that depends on all 15 steps.
- How: Layer 1 combines positions t-2, t-1, t. Layer 2 combines t-4, t-2, t. Layer 3 combines t-8, t-4, t. After each layer `h_new = h_newest_tap + silu(LayerNorm(conv))`, so the newest time point is carried through unchanged and the convolution adds to it. Lengths go 15 to 13 to 9 to 1. The convolutions are stored as `nn.Conv1d` (kernel 3, 256 channels, bias) but are executed as one `F.linear` on the three taps joined together, with the weight reshaped by `permute(0, 2, 1).reshape(256, 768)`.
- Where: `src/clean_rl/networks.py` lines 207 to 214 and 326 to 337.
- Setting: `use_dilated_hist` = True (class default False).
- Why: The receptive field of exactly 15 steps is stated in the configuration comment. Running the convolution as a plain linear layer is inferred to be for speed and so that the evaluation actor can reuse the same flattened weights one step at a time.
- Notes: I checked by gradient that the single output depends on all 15 input steps. Initialisation is orthogonal with gain square root of 2 and zero bias for all three convolutions (lines 227 to 230). The activation after the residual sum is not normalised again, so `h_hist` is a sum of four terms and its scale is not fixed.

### 6. System identification vector `c_sys`

- What it does: A linear layer maps the history vector to 48 numbers, which are then scaled to a fixed length. This vector depends only on differences and actions.
- How: `c_sys = sphere_norm_fixed(Linear(256 -> 48)(h_hist), radius = sqrt(48) = 6.93)`.
- Where: `src/clean_rl/networks.py` lines 223, 231 to 232, 348.
- Setting: `sys_dim` = 48 (class default 32).
- Why: The class description calls it "c_sys in sqrt(sys_dim) S^{sys_dim-1}" and the trainer split is named "Stationary-split". Inferred: it is meant to hold slowly changing properties of the system, such as how the body responds to actions.
- Notes: `sys_proj` is initialised orthogonal with gain 1.0 and zero bias. Nothing in the architecture forces this vector to be slowly changing. The dynamics model is allowed to change it at every step (entry 19).

### 7. Direct input vector `u_t` with the two previous actions

- What it does: Builds the vector of raw current information that is passed straight to the fusion trunk, the actor and the critic.
- How: `u_t = [normalised current observation, newest normalised difference, action at t-1, action at t-2]`. Its length `pd_dim` is `2 * obs_dim + 2 * act_dim`, which is 46 for the example.
- Where: `src/clean_rl/networks.py` lines 188, 311 to 316, 356.
- Setting: `use_action_bypass` = True (class default True). With False the two actions are left out.
- Why: Inferred. With position-only observations the last actions carry information about velocity and about control delay, and giving them directly avoids relying on the history branch for it.
- Notes: The configuration key is named `use_action_bypass` and the caller's brief calls it the direct action bypass.

### 8. Fusion trunk and the state vector `z_mh`

- What it does: Joins `u_t` with the history vector and maps the result to 80 numbers on a sphere.
- How: `z_mh = sphere_norm_fixed(Linear(384 -> 80)(SimBaTrunk(pd_dim + 256 -> 384, 2 blocks)([u_t, h_hist])), radius = sqrt(80) = 8.94)`. For the example the trunk input is 46 + 256 = 302 numbers.
- Where: `src/clean_rl/networks.py` lines 235 to 238 and 349.
- Setting: `enc_hidden_dim` = 384 (default 256), `mh_dim` = 80 (default 64), `num_blocks` = 2.
- Why: Stated in the class description, "z_mh fuses [u_t, h_hist]".
- Notes: `enc_proj` is orthogonal with gain 1.0 and zero bias. The trunk input layer keeps the default initialisation of the library (see entry 13).

### 9. Fixed-radius sphere normalisation of the latent

- What it does: Rescales a vector so that its length equals the square root of its number of entries. Every entry then has a root-mean-square size of exactly 1.
- How: `x * radius / (norm(x) + 1e-8)`. The full latent `z = [c_sys, z_mh]` has 128 entries and length `sqrt(128) = 11.31`.
- Where: `src/paradigms/amhc_control.py` lines 165 to 166. Used in `src/clean_rl/networks.py` lines 348, 349, 373, 374.
- Setting: Fixed in code. Radii follow from `sys_dim` and `mh_dim`.
- Why: Inferred. A latent of fixed size cannot grow or collapse during training, which keeps the dynamics loss and everything that reads the latent on a stable scale.
- Notes: The two parts are normalised separately, so neither can take size from the other. If the vector before normalisation is exactly zero the output is zero, not a point on the sphere.

### 10. Control state and the balancing factor `c_align`

- What it does: Builds the input of the actor and critic by joining `u_t` with the latent multiplied by a constant below 1.
- How: `s_ctrl = [u_t, c_align * z]` with `c_align = sqrt(min(64, 0.75 * pd_dim) / latent_dim)`. For the example this is `sqrt(34.5 / 128) = 0.519`. The control state length `ctrl_dim` is `pd_dim + 128`, which is 174 for the example.
- Where: `src/clean_rl/networks.py` lines 202, 283 to 285, 318 to 321.
- Setting: Fixed in code. The constants 64 and 0.75 are not configurable.
- Why: Inferred. Since the squared length of `z` is always 128, the factor makes the squared length of the latent part equal to `min(64, 0.75 * pd_dim)`, that is about three quarters of the expected squared length of `u_t` when its entries have unit size, capped at 64. This stops the 128 latent entries from dominating a small direct input.
- Notes: The factor therefore differs from task to task. For tasks with `pd_dim` above 85 the cap of 64 applies and the factor is 0.707. Measured on a freshly built network, the root-mean-square entry size was 1.07 for `u_t` and 0.52 for the scaled latent.

### 11. Only the newest observation is normalised in the fast encoder path

- What it does: `encode_cur_and_hist` takes the already normalised current observation and the 15 normalised differences, instead of a full window of 16 normalised observations.
- How: The replay buffer stores raw differences, so only one observation per sample is mean-shifted. `encode_window` remains as a thin wrapper that picks the last observation and calls the same function.
- Where: `src/clean_rl/networks.py` lines 352 to 365.
- Setting: Fixed in code.
- Why: Stated in the function description, "16x less norm_obs work than encode_window".
- Notes: The returned latent `z_t` is the unscaled one. The scaling by `c_align` exists only inside the control state.

### 12. Residual block `SimBaBlock`

- What it does: The basic block of every single-network trunk (fusion trunk, actor trunk, latent actor trunk). It normalises its input, expands to twice the width, applies the `silu` activation, contracts back and adds the result to the input.
- How: `x + fc2(silu(fc1(LayerNorm(x))))` with `fc1: d -> 2d` and `fc2: 2d -> d`.
- Where: `src/common/building_blocks.py` lines 76 to 93.
- Setting: Expansion factor 2 fixed in code.
- Why: Stated in the class description, "Residual LayerNorm MLP block (Lee et al., SimBa) preventing deep RL rank collapse".
- Notes: `fc1` is orthogonal with gain square root of 2 and `fc2` is orthogonal with gain 0.1, both with zero bias. The small gain of `fc2` makes each block start close to the identity.

### 13. Trunk `SimBaTrunk`

- What it does: A linear input layer, a stack of residual blocks, and a final layer normalisation.
- How: `LayerNorm(blocks(Linear(in -> hidden)(x)))`. There is no normalisation of the input and no activation between the input layer and the first block. The optional unit-length normalisation of the output (`sphere_norm`) is switched off in every use here.
- Where: `src/common/building_blocks.py` lines 96 to 119.
- Setting: `num_blocks` = 2 for all trunks.
- Why: Stated as the SimBa design.
- Notes: The input layer `in_proj` has no explicit initialisation, so it keeps the default of the library (uniform within plus or minus one over the square root of the input size, for weights and bias). Measured row lengths are about 0.58, against about 0.84 for the orthogonally initialised input layer of the critic. The actor trunk, the fusion trunk and the latent actor trunk therefore start with a smaller and differently shaped input layer than the critic, the dynamics model and the latent value network.

### 14. Batched linear layer for ensembles `BatchedEnsembleLinear`

- What it does: Holds the weights of several independent networks in one tensor of shape (members, inputs, outputs) and applies them in one batched matrix product.
- How: `torch.baddbmm(bias, x, weight)`. Each member is initialised separately with an orthogonal matrix of the given gain, and a bias filled with `init_bias` (default 0).
- Where: `src/paradigms/amhc_control.py` lines 316 to 330.
- Setting: Fixed in code.
- Why: Inferred from the class descriptions in `networks.py` ("collapses 2 sequential ModuleList trunks into 1 GEMM chain"): speed.
- Notes: The weight is stored transposed relative to `nn.Linear`. This is why the row-length projection (entry 46) measures length along dimension 1 for these layers and along the last dimension for ordinary layers.

### 15. Layer normalisation for ensembles `FastEnsembleLayerNorm`

- What it does: Layer normalisation with a separate gain and bias per ensemble member.
- How: The statistics are computed in 32-bit floating point (`F.layer_norm(x.float())`), the result is cast back to the type of the input, and gain and bias are applied with one `torch.addcmul`. Gain starts at 1 and bias at 0.
- Where: `src/clean_rl/networks.py` lines 37 to 48.
- Setting: Fixed in code.
- Why: Stated in the class description: full precision statistics, the rest in the reduced 16-bit format, and the parameter names match the older `EnsembleLayerNorm` so old checkpoints load.
- Notes: The epsilon inside the normalisation is the library default 1e-5.

### 16. Residual block for ensembles `FastBatchedEnsembleSimBaBlock`

- What it does: The same residual block as entry 12, for several members at once. Used by the critic, the dynamics model and the latent value network.
- How: `x + fc2(silu(fc1(norm(x))))` with `fc1` gain square root of 2 and `fc2` gain 0.1, zero bias.
- Where: `src/clean_rl/networks.py` lines 51 to 61.
- Setting: Expansion 2 fixed in code.
- Why: Stated: avoids converting the residual sum up to 32-bit.

### 17. Reduced-precision forward passes with full-precision outputs

- What it does: Network forward passes during training run in the 16-bit `bfloat16` number format. Everything that is sensitive is converted back to 32-bit inside the network code.
- How: The trainer wraps forward passes in `torch.autocast("cuda", dtype=torch.bfloat16)`. Inside `networks.py` the following are computed in 32-bit: layer normalisation statistics, the softmax and expected value of the critic (`evaluate`), the decoding of latent values and rewards, the `tanh` of the latent actor, the sampling and log-probability of the actor, the continuation probability, and the cross-entropy.
- Where: `src/clean_rl/trainer.py` lines 146 to 149. `src/clean_rl/networks.py` lines 26, 47, 78, 392, 401, 437, 500, 532, 571.
- Setting: `use_bf16_amp` = True (class default False).
- Why: Stated in the configuration comment: speed on the graphics card with "fp32 losses/targets".
- Notes: The evaluation actor runs entirely in 32-bit on the processor, so training-time and evaluation-time outputs differ by the rounding of the 16-bit format.

### 18. Latent dynamics trunk with two members

- What it does: Takes the latent and an action and produces a hidden vector from which the next latent, the reward and the continuation are predicted. Two independent copies run side by side.
- How: `dyn_in: (128 + act_dim) -> 384` (gain square root of 2), two residual blocks of entry 16, one final layer normalisation. For the example the input is 134 numbers.
- Where: `src/clean_rl/networks.py` lines 241 to 243 and 368 to 371.
- Setting: `dyn_hidden_dim` = 384 (default 256), `ensemble_size` = 2, `num_blocks` = 2.
- Why: The two members give a disagreement signal for the uncertainty of the model rollout (entry 44). Stated in the code comment "Ensemble latent physics".
- Notes: The action enters as 6 raw numbers in the range minus 1 to 1 beside 128 latent numbers of unit size, with no separate embedding.

### 19. Next latent as a small residual change, projected back onto the spheres

- What it does: The model predicts a change to each part of the latent, adds it, and rescales each part to its fixed length.
- How: `c_next = sphere_norm_fixed(c_prev + delta_sys_head(d), sqrt(48))` and `zm_next = sphere_norm_fixed(zm_prev + delta_mh_head(d), sqrt(80))`. Head gains are 0.05 for the system identification part and 0.1 for the state part.
- Where: `src/clean_rl/networks.py` lines 244 to 245 and 372 to 375.
- Setting: Gains fixed in code.
- Why: Inferred. The smaller gain on the system identification part reflects the expectation that it changes more slowly, and the small gains make the untrained model start as "nothing changes".

### 20. Reward head as a distribution over bins

- What it does: Each dynamics member outputs 201 logits over the same kind of value grid used by the critic, and the reward is the expected value under that distribution.
- How: `rew_head: 384 -> 201` with gain 0.01 and zero bias. Decoded by `rew_dist.decode`.
- Where: `src/clean_rl/networks.py` lines 246, 375, 571. `src/clean_rl/trainer.py` line 212.
- Setting: `num_bins` = 201. The reward grid always uses label smoothing 0.
- Why: Inferred. The same grid handles rewards of very different sizes across tasks.
- Notes: The Gaussian initial bias of entry 31 is not applied to the reward head. Its initial logits are near uniform over a grid that reaches plus or minus 40,250, so the initial expected reward is close to zero only because the grid is symmetric.

### 21. Continuation head with an optimistic starting bias

- What it does: Each dynamics member outputs one logit for "the episode continues after this step".
- How: `cont_head: 384 -> 1` with gain 0.1 and bias 3.0. The probability is `sigmoid(logit)`, which starts at 0.953.
- Where: `src/clean_rl/networks.py` lines 247, 375, 532, 575 to 576.
- Setting: Fixed in code.
- Why: Inferred. Starting close to "continues" avoids cutting off the bootstrapped value in model rollouts before the head has learned.

### 22. Decoder from the latent back to observation and difference `kin_decoder`

- What it does: A small network that maps the latent to `2 * obs_dim` numbers, the normalised observation and the normalised difference.
- How: `Linear(128 -> 384)`, layer normalisation, `silu`, `Linear(384 -> 2 * obs_dim)`. Both linear layers keep the default initialisation of the library.
- Where: `src/clean_rl/networks.py` lines 249 to 254.
- Setting: Fixed in code. Width follows `dyn_hidden_dim`.
- Why: In older versions it rebuilt the input of the real actor inside the model rollout. In `v10_unified` the rollout does not use it (entry 41). It is still trained as an auxiliary reconstruction target, and its output on predicted latents is the input of the novelty network during data collection (`src/clean_rl/trainer.py` lines 2017 and 2038).
- Notes: Its first layer is included in the row-length projection (entry 47), its output layer is not.

### 23. Latent state value network `v_ctrl_batched`

- What it does: Two networks that read only the latent and output 201 logits each for the value of the state under the current policy. It supplies the bootstrap value at the end of model rollouts.
- How: `BatchedTwinSimBa(128 -> 384, 2 blocks, 201 bins)`: input layer with gain square root of 2, two residual blocks, layer normalisation, head with gain 0.01. The two decoded values are combined as `0.75 * min(v1, v2) + 0.25 * mean(v1, v2)`, and `|v1 - v2|` is returned as a disagreement.
- Where: `src/clean_rl/networks.py` lines 91 to 119, 259 to 262, 377 to 394.
- Setting: Created in this fused form because `use_pure_latent_mve` = True. Mixing weights 0.75 and 0.25 fixed in code.
- Why: Stated: "v_ctrl(sg(z)): twin ExactSymExp on-policy state value readout (ZERO gradient into z)". The pessimistic mix is inferred to guard against overestimated bootstrap values.
- Notes: The "zero gradient into z" in the description is enforced by the trainer when it computes the loss, not by this class. Inside the model rollout the gradient does flow through this network to the action.

### 24. Latent copy of the actor `pi_lat` (the mirror actor)

- What it does: A small actor that reads only the latent and outputs a deterministic action. It chooses the actions at steps 2 and 3 of the model rollout.
- How: `tanh(Linear(384 -> act_dim)(SimBaTrunk(128 -> 384, 2 blocks)(z)))`. The head is orthogonal with gain 0.02 and zero bias. The `tanh` is computed in 32-bit.
- Where: `src/clean_rl/networks.py` lines 265 to 270 and 396 to 401.
- Setting: `use_pure_latent_mve` = True (class default False).
- Why: Stated in the configuration comment: "distills detached pi_lat(sg(z)), zero kin_decoder OOD in MVE". The real actor needs the observation and difference as input, which would have to be decoded from predicted latents and may fall outside what the actor was trained on. The latent copy avoids that.
- Notes: It is trained by mean squared error to copy the deterministic action of the averaged actor on the target latent (`src/clean_rl/trainer.py` lines 1172 to 1173). It has no standard deviation output. The rollout therefore follows a copy of the policy, and any copying error becomes an error in the rollout value.

### 25. Split of encoder parameters into "stem" and "heads"

- What it does: `stem_parameters` lists the parameters of the history layers, the three convolutions, `sys_proj`, `enc_trunk` and `enc_proj`. Everything else in `CausalWorldModel` (dynamics, heads, decoder, latent value, latent actor) is a "head".
- How: The trainer gives the stem a learning rate of `lr * enc_lr_scale = 3e-4 * 0.6 = 1.8e-4` and the heads `3e-4`.
- Where: `src/clean_rl/networks.py` lines 295 to 309. `src/clean_rl/trainer.py` lines 294 to 299 and 315 to 319.
- Setting: `enc_lr_scale` = 0.60, `lr` = 3e-4.
- Why: Inferred. The stem defines the latent that everything else reads, so it is moved more slowly.
- Notes: The stem has 1,942,528 parameters in the example.

### 26. Novelty network `StationaryRND`

- What it does: A fixed random network and a trained predictor of it. The squared prediction error measures how unfamiliar an input is.
- How: Input is `2 * obs_dim` numbers (normalised observation and difference). Fixed network: `Linear(in -> 256)`, layer normalisation, `silu`, `Linear(256 -> 64)`, with gradients disabled. Predictor: the same with one more hidden layer of 256. All linear layers orthogonal with gain square root of 2 and zero bias. Error is the mean over the 64 outputs of the squared difference.
- Where: `src/clean_rl/networks.py` lines 122 to 153. Built at `src/clean_rl/trainer.py` line 262.
- Setting: `use_rnd_frontier` = True (class default False). Sizes 256 and 64 fixed in code.
- Why: Stated in the class description: "for frontier exploration".
- Notes: The predictor parameters are trained by the encoder optimiser as part of the "head" group (trainer line 298). The output layer also has gain square root of 2, so initial errors are not small.

### 27. Value grid `ExactSymExpCategorical`

- What it does: Defines the 201 fixed return values ("atoms") that the critic, the latent value network and the reward head put probability on.
- How: Atoms are `atom_scale * symexp(linspace(vmin_symlog, vmax_symlog, num_bins))` where `symexp(y) = sign(y) * (exp(|y|) - 1)`. With the `v10_unified` values the grid runs from minus 40,250 to plus 40,250, is symmetric, has an atom at exactly 0, and its smallest non-zero atoms are plus and minus 0.020. The spacing is 0.125 in the transformed scale.
- Where: `src/paradigms/amhc_control.py` lines 178 to 196. Built at `src/clean_rl/trainer.py` lines 212 to 215.
- Setting: `num_bins` = 201 (default 101), `vmin_symlog` = -12.5, `vmax_symlog` = 12.5 (defaults -10 and 10), `atom_scale` = 0.15 (default 1.0).
- Why: Inferred. A grid that is fine near zero and coarse far away covers tasks whose returns differ by many orders of magnitude without rescaling rewards. The scale 0.15 moves the fine region to smaller returns.
- Notes: Near zero neighbouring atoms are about 0.02 apart. At a return of 100 they are about 12.5 apart.

### 28. Two-hot target encoding with weights computed in raw value units

- What it does: A scalar target is turned into probability on its two neighbouring atoms so that the expected value of the encoding equals the target exactly.
- How: The target is clamped to the grid range. The lower bin index is found in the transformed scale and clamped to 0 through 199. The weight on the upper atom is `clamp((t - v_lo) / (v_hi - v_lo + 1e-8), 0, 1)`, computed with the raw atom values. Optional smoothing to the neighbouring bins is controlled by `val_smooth_eps`.
- Where: `src/paradigms/amhc_control.py` lines 198 to 217.
- Setting: `val_smooth_eps` = 0.0, so no smoothing.
- Why: Stated in the configuration comment: "0.0 = unbiased exact two-hot ExactSymExp". Interpolating in raw units rather than in the transformed scale is what makes the decoded mean equal to the target.

### 29. Sparse form of the encoding and of the cross-entropy

- What it does: The same encoding and loss as entry 28 without building a 201-wide target tensor.
- How: `sparse_symexp_targets` returns the pair of bin indices and the upper weight. `sparse_symexp_ce` computes `logsumexp(logits) - ((1 - w) * logit_lo + w * logit_hi)` in 32-bit, and broadcasts the targets over leading dimensions such as the two ensemble members.
- Where: `src/clean_rl/networks.py` lines 64 to 88.
- Setting: `use_sparse_symexp_ce` = True (class default False). The trainer also requires `val_smooth_eps` = 0 (trainer line 480).
- Why: Stated in the function descriptions: memory and speed.
- Notes: The sparse version repeats the formula of `encode` by hand instead of calling it, so the two must be kept in step if either changes.

### 30. Decoding a distribution to a number

- What it does: Converts logits to a value by taking the expected atom value.
- How: `sum(softmax(logits) * atom_values)`. Always on 32-bit logits.
- Where: `src/paradigms/amhc_control.py` lines 219 to 220. `src/clean_rl/networks.py` lines 392, 438 to 441, 571.
- Setting: Fixed in code.
- Why: Standard for this kind of head.
- Notes: Because the outermost atoms are plus and minus 40,250, a probability of only 1e-4 on an extreme atom moves the decoded value by about 4. This is the reason entry 31 exists.

### 31. Gaussian-shaped initial bias on value heads

- What it does: The initial bias of the output layer of the critic and of the latent value network is set so that the starting distribution is a narrow bell centred on the atom at 0, instead of uniform over the whole grid.
- How: `bias = -0.5 * symlog_bins  2`, the same for both twin members. The bias ranges from 0 at the centre to -78.1 at the ends. The starting distribution puts 5.0 percent on the zero atom and has a standard deviation of about 0.47 in return units. The target copies are re-synchronised after the bias is set.
- Where: `src/clean_rl/trainer.py` lines 247 to 254. `src/clean_rl/networks.py` lines 104 to 106 and 287 to 293.
- Setting: `init_val_bias_gaussian` = True (class default False).
- Why: Stated in the configuration comment: "center initial value logits around 0.0".
- Notes: The bias stays a trained parameter, with weight decay 1e-5. It is not applied to the reward head (entry 20).

### 32. Twin critic `TwinDistributionalCritic`

- What it does: Two independent networks that read the control state and an action and each output 201 logits for the action value.
- How: `BatchedTwinSimBa(ctrl_dim + act_dim -> 512, 2 blocks, 201 bins)`. Input layer gain square root of 2, residual blocks of entry 16, final layer normalisation per member, head gain 0.01. The same input is expanded to both members. For the example the input is 174 + 6 = 180 numbers.
- Where: `src/clean_rl/networks.py` lines 91 to 119 and 404 to 431. Built at `src/clean_rl/trainer.py` lines 239 to 254.
- Setting: `ctrl_hidden_dim` = 512 (default 384), `num_blocks` = 2, `num_bins` = 201. The number of members is fixed at 2 in code and is not tied to `ensemble_size`.
- Why: Two critics allow a pessimistic minimum and a disagreement signal. Stated in the class description only as "Fused M=2".
- Notes: The critic does not receive gradients into the encoder through any structure in this file. The action is joined to the state at the input with no separate embedding.

### 33. Outputs of `TwinDistributionalCritic.evaluate`

- What it does: Returns the two expected values and several combinations of them used by the actor loss and by exploration.
- How: `q_min`, `q_max`, `q_mean`. `q_actor = 0.75 * q_min + 0.25 * q_mean`. `ens_var = ((q1 - q2) / max(s_scale, 0.05))  2`. `ep_diff = |q1 - q2|`.
- Where: `src/clean_rl/networks.py` lines 433 to 456.
- Setting: The weights 0.75 and 0.25 and the floor 0.05 are fixed in code.
- Why: Inferred. The mix is a softer form of taking the minimum of the two critics. The normalised squared difference serves as the variance of the critic estimate when it is blended with the model rollout estimate.

### 34. Actor `CleanGaussianActor`: a linear path plus a residual network path

- What it does: The mean of the action distribution is the sum of a single linear layer on the direct inputs and the output of a deep network on the full control state.
- How: `mean = fc_pd(s[..., :pd_dim]) + fc_res_mean(trunk(s))`, with `fc_pd: pd_dim -> act_dim`, `trunk = SimBaTrunk(ctrl_dim -> 512, 2 blocks)` and `fc_res_mean: 512 -> act_dim`. For the example `fc_pd` is 46 to 6 and the trunk input is 174.
- Where: `src/clean_rl/networks.py` lines 459 to 494. Built at `src/clean_rl/trainer.py` lines 256 to 258.
- Setting: `ctrl_hidden_dim` = 512, `num_blocks` = 2.
- Why: The class description says "Locally-linear + SimBa residual". Inferred: the linear layer reads the observation (a proportional term), the observation difference (a derivative term) and the two last actions, so it can represent a simple feedback controller directly, and the deep path corrects it. This matches the name `fc_pd`.
- Notes: The linear path never sees the latent. No clamp is applied to the mean before `tanh`.

### 35. Actor initialisation

- What it does: Makes the starting policy output actions near zero with a moderate, state-independent spread.
- How: `fc_pd` orthogonal with gain 0.02, `fc_res_mean` gain 0.01, `fc_log_std` gain 0.01, all mean biases zero. The bias of `fc_log_std` is -0.4, which gives a starting standard deviation of `exp(-0.4) = 0.67` before squashing.
- Where: `src/clean_rl/networks.py` lines 483 to 488.
- Setting: Fixed in code.
- Why: Inferred. Small gains keep early actions away from the saturated ends of `tanh`.

### 36. Standard deviation head and its hard clamp

- What it does: A linear layer on the trunk output gives the logarithm of the standard deviation per action dimension, clamped to a fixed range.
- How: `log_std = clamp(fc_log_std(h), -5.0, 1.5)`, which is a standard deviation between 0.0067 and 4.48.
- Where: `src/clean_rl/networks.py` lines 481 and 493.
- Setting: `log_std_min` = -5.0, `log_std_max` = 1.5.
- Why: Standard safeguard against a collapsing or exploding spread.
- Notes: The clamp is hard, so once the raw output is outside the range it receives no gradient through the standard deviation. Separate floors on the standard deviation used for data collection (`min_expl_std` = 0.06) are applied in the trainer, not here.

### 37. Sampling, the deterministic "centerline" action and the log-probability

- What it does: `sample_with_centerline` returns a sampled action, the deterministic action `tanh(mean)`, the log-probability averaged over action dimensions, the log standard deviation and the mean.
- How: `u = mean + eps * std`, `action = tanh(u)`. Per dimension the log-probability is `-0.5 * (eps^2 + 2 * log_std + log(2 * pi)) - 2 * (log 2 - u - softplus(-2u))`. The second term is the exact logarithm of `1 - tanh(u)^2` written in a form that does not lose precision for large `|u|`. All of it in 32-bit.
- Where: `src/clean_rl/networks.py` lines 496 to 509.
- Setting: Fixed in code.
- Why: The numerically stable form avoids the usual `log(1 - a^2 + epsilon)`. Returning the deterministic action lets the trainer evaluate both in one critic call.
- Notes: The log-probability is the mean over dimensions, not the sum. The entropy targets in the configuration are therefore "per dimension" values (`entropy_base_per_dim` and related keys).

### 38. Log-probability of a stored action `tanh_gaussian_logp`

- What it does: Computes the log-probability of an already squashed action under a given mean and log standard deviation. Used for the behaviour policy and for off-policy corrections.
- How: The action is clamped to plus or minus 0.999995, inverted with `0.5 * (log1p(a) - log1p(-a))`, standardised with `(u - mean) / (std + 1e-8)`, and the same Jacobian term as entry 37 is subtracted. Returns both the sum and the mean over dimensions.
- Where: `src/clean_rl/networks.py` lines 22 to 34.
- Setting: Fixed in code.
- Why: Stated in the description, "in exact FP32". The clamp keeps the inverse of `tanh` finite for actions stored at exactly plus or minus 1.
- Notes: With the clamp the largest recoverable pre-squash value is about 6.1.

### 39. Model rollout `eval_mve_rollout`: structure

- What it does: Starting from a latent and a first action, rolls the two dynamics members forward and returns an estimate of the action value and an estimate of its variance.
- How: The latent and the action are copied to both members. Each member runs its own chain of `step_physics`. With `phys_horizon` = 3 there are three steps, giving latents `z1`, `z2`, `z3`, three reward distributions and three continuation logits per member. The latent values of all three predicted latents and the three rewards are each decoded in one batched call.
- Where: `src/clean_rl/networks.py` lines 512 to 601. Called from `src/clean_rl/trainer.py` lines 1248 to 1259.
- Setting: `use_mve_rollout` = True, `phys_horizon` = 3. With `mve_on_centerline` = False the rollout is run only for the sampled action, not for the deterministic one.
- Why: Stated in the description: a "3-step latent MVE rollout", that is a short model-based estimate of the value that complements the critic.
- Notes: The trainer passes the live encoder (not the target copy) and the target latent as the start. The arguments `actor_ema` and `a_prev1_in` are not used in `v10_unified` because of entry 41.

### 40. Gradient scaling between rollout steps

- What it does: The latent fed into the next dynamics step passes its value unchanged but only 85 percent of its gradient.
- How: `scale_grad(z, 0.85) = z * 0.85 + z.detach() * 0.15`, applied to `z1` and `z2` before they enter the next step and the latent actor. The latents used for the value read-out (`z_stack`) are the unscaled ones.
- Where: `src/clean_rl/networks.py` lines 541 and 553. `src/paradigms/amhc_control.py` lines 169 to 170.
- Setting: 0.85 fixed in code.
- Why: Inferred. It damps the gradient of the first action through long chains of the learned model, so that a three-step path carries 0.85 squared, about 0.72, of the gradient.

### 41. Rollout actions come from the latent copy of the actor

- What it does: The actions at steps 2 and 3 of the rollout are produced by `pi_lat` on the predicted latents.
- How: `a1 = predict_pi_lat_action(z1_in)` and `a2 = predict_pi_lat_action(z2_in)`. The gradient of the first action flows through these calls.
- Where: `src/clean_rl/networks.py` lines 542 to 543 and 554 to 555.
- Setting: `use_pure_latent_mve` = True.
- Why: Stated, see entry 24.

### 42. Blend of one-, two- and three-step returns with learned continuation

- What it does: Forms three return estimates of different lengths and averages them with fixed weights.
- How: `disc1 = gamma * c0`, `disc2 = disc1 * gamma * c1`, `disc3 = disc2 * gamma * c2`, where each `c` is the sigmoid of the continuation logit. `g1 = r0 + disc1 * v1`. `g2 = r0 + disc1 * r1 + disc2 * v2`. `g3 = r0 + disc1 * r1 + disc2 * r2 + disc3 * v3`. Result per member: `0.35 * g1 + 0.35 * g2 + 0.30 * g3`.
- Where: `src/clean_rl/networks.py` lines 574 to 582.
- Setting: `gamma` = 0.99. Weights 0.35, 0.35, 0.30 fixed in code.
- Why: Inferred. Slightly less weight on the longest rollout, where model error is largest.

### 43. Pessimistic combination of the two dynamics members

- What it does: Combines the two members' returns the same way as the two critics.
- How: `q_phys_mean = 0.75 * min(g_0, g_1) + 0.25 * mean(g_0, g_1)`.
- Where: `src/clean_rl/networks.py` lines 586 to 587.
- Setting: Fixed in code for 2 members. Other branches handle more than 2 members and 1 member.
- Why: Inferred, same as entry 33.

### 44. Variance estimate of the rollout value

- What it does: Returns a single number per sample that says how uncertain the rollout value is. The trainer uses it to weight the rollout value against the critic value.
- How: Sum of three terms. First, the squared difference of the two members' returns divided by `max(norm_scale, 0.05)` squared. Second, the squared weighted disagreement of the twin latent value networks, `(0.35 * disc1 * vd1 + 0.35 * disc2 * vd2 + 0.30 * disc3 * vd3)` averaged over members and divided by the same scale. Third, the variance of the predicted latents across the two members, averaged over the three steps and the 128 latent entries.
- Where: `src/clean_rl/networks.py` lines 583 to 600.
- Setting: Floor 0.05 fixed in code.
- Why: Inferred. All three are signs that the model is outside the region where it is reliable.
- Notes: The third term is in latent units while the first two are in normalised return units. In the older mode it was divided by the squared latent radius (128). In the mode used by `v10_unified` it is not divided, so it is 128 times larger relative to the other two terms than in versions without `use_pure_latent_mve`. The code gives no reason.

### 45. Which weight matrices are projected

- What it does: `collect_trunk_weight_matrices` selects the hidden-layer weight matrices that are subject to the row-length limit.
- How: Every `nn.Linear` or `BatchedEnsembleLinear` whose module path contains the text "trunk". For the critic this is `twin_net.trunk_in` and the `fc1` and `fc2` of both blocks (5 matrices). For the actor it is `trunk.in_proj` and the `fc1` and `fc2` of both blocks (5 matrices). Output heads, `fc_pd` and all layer normalisation gains are left free.
- Where: `src/clean_rl/networks.py` lines 604 to 615.
- Setting: Active because `use_simbav2_proj` = True (class default False).
- Why: Stated in the description: "excludes final heads & LayerNorm".
- Notes: Selection is by name. A hidden layer whose attribute name lacks "trunk" is silently skipped, which is why the encoder needs the explicit list of entry 47.

### 46. Bounded row-length caps for critic and actor

- What it does: For each output unit of each selected matrix, records a maximum allowed length of its incoming weight vector, based on its length at initialisation.
- How: `cap = max(2.0 * initial_length, bounded_proj_min_cap)`. Measured on a fresh network: `fc1` rows start at about 1.0 so the cap is about 2.0. `fc2` rows start at exactly 0.1 so the cap is 0.2. The critic input layer starts at about 0.84 (cap about 1.68) and the actor input layer at about 0.58 (cap about 1.15).
- Where: `src/clean_rl/networks.py` lines 625 to 632. `src/clean_rl/trainer.py` lines 264 to 275.
- Setting: `proj_mode` = "bounded" (class default "unit"), `bounded_proj_min_cap` = 0.20 (class default 1.0). The multiplier 2.0 is fixed in code.
- Why: Stated in the configuration comment: "0.20 in v4 so SimBaBlock.fc2 (init 0.1) stays <= 0.20 instead of 1.0". Keeping the residual branches small preserves the near-identity start of each block.
- Notes: With the value 0.20 the minimum never decides anything. Twice the smallest initial length (0.1) is already 0.20, and every other layer starts higher. The setting only matters if it is raised above 0.20.

### 47. Bounded caps on the encoder and world model

- What it does: The same caps for the hidden layers of `CausalWorldModel`, built from an explicit list.
- How: `hist_in` (length over inputs), the three convolutions (length over input channels and the 3 time taps together, starting at exactly 1.414, cap 2.83), everything found by the "trunk" name rule (`enc_trunk`, `v_ctrl_batched.trunk_*`, `pi_lat_trunk`), `dyn_in`, the `fc1` and `fc2` of both dynamics blocks, and the first layer of `kin_decoder`. Not capped: `sys_proj`, `enc_proj`, the two latent change heads, the reward and continuation heads, the output layers of the decoder, the latent value network and the latent actor.
- Where: `src/clean_rl/networks.py` lines 635 to 669. `src/clean_rl/trainer.py` lines 276 to 280.
- Setting: `use_enc_proj` = True (class default False). It only takes effect when `use_simbav2_proj` is True and `proj_mode` is "bounded".
- Why: Stated in the configuration comment: "SimBaV2 bounded row-norm caps on ALL CausalWorldModel trunks & Conv1d".
- Notes: When the encoder caps exist the encoder weight decay drops from 1e-4 to 1e-5 (trainer line 311).

### 48. Applying the caps

- What it does: After an optimiser step, any row that has grown longer than its cap is scaled back to the cap. Rows below the cap are left alone.
- How: `w *= clamp(cap / (row_length + 1e-8), max = 1.0)`.
- Where: `src/clean_rl/networks.py` lines 672 to 684. Critic: `src/clean_rl/trainer.py` lines 608 to 612, after every critic step and before the target update. Encoder: lines 1202 to 1203. Actor: inside the actor optimiser, `src/clean_rl/optimizers.py` lines 266 to 274 and 519 to 520.
- Setting: Epsilon 1e-8 fixed in code.
- Why: Stated as the SimBaV2-style projection. It bounds how sharply each hidden unit can respond without forcing every row to the same length.
- Notes: For the actor in `v10_unified` (`opt_mode` = "laprop_sf") the caps are applied to the internal variable `z` of the optimiser, not to the live actor weights nor to the averaged actor weights. The trainer's own projection call is skipped for this optimiser (trainer line 1442). Because the caps are built once from the initial weights, they are not rebuilt when a checkpoint is loaded into a freshly initialised network with different random weights, unless the same seed is used.

### 49. Weight decay tied to the projection mode

- What it does: The weight decay of each optimiser depends on which projection is active.
- How: With the bounded projection: critic 1e-5, actor 1e-5, encoder 1e-5. Without projection the values would be 1e-4, 1e-5 and 1e-4. With the unit projection the critic and actor would use 0.
- Where: `src/clean_rl/trainer.py` lines 304 to 311.
- Setting: Fixed in code, selected by `use_simbav2_proj`, `proj_mode` and `use_enc_proj`.
- Why: Inferred. The cap already limits weight size, so less decay is needed.

### 50. Copies of each network

- What it does: Several frozen copies of the networks are kept beside the trained ones.
- How: Encoder: `encoder` (trained), `enc_targ` (slowly following copy), `enc_snap` (snapshot). Critic: `critic` and `critic_targ`. Actor: `actor` (trained), `actor_ema` (averaged copy), `actor_snap` (snapshot). The novelty network has no copy. `critic_targ` moves toward `critic` by a fraction 0.005 after every critic step. `enc_targ` moves toward `encoder` by at most 0.003 per actor step, reduced in step with the averaging rate of the actor optimiser (`min(0.003, 0.75 * c_t)`). `actor_ema` is the averaged sequence maintained by the actor optimiser itself.
- Where: `src/clean_rl/trainer.py` lines 235 to 236, 254, 259 to 260, 436 to 440, 614, 1453 to 1466.
- Setting: `tau` = 0.005, `perc_tau` = 0.003, `actor_ema_tau` = 0.004.
- Why: Stated in the configuration comment: "faster critic_targ (0.005) > actor (0.004) > perception (0.003)".
- Notes: The two snapshots are only used for acting when `collection_mode` is "block_mixed". In `v10_unified` it is "ar1", so the snapshots are refreshed but never used. Data collection uses `enc_targ` with the live `actor` (because `sf_collect_y` = True), and evaluation uses `enc_targ` with `actor_ema` (trainer lines 1853 to 1858 and 1752 to 1754).

### 51. Evaluation actor `CleanCPUEvalActor`: what it is built from

- What it does: At each evaluation it takes deep copies of `enc_targ` and `actor_ema`, moves them to the processor in evaluation mode, and freezes the normalisation statistics.
- How: With `use_ema_target_rms` = True the trainer passes the target statistics as overrides (`obs_mean_targ`, `obs_inv_std_targ`, `delta_inv_rms_targ`), so the `obs_rms` and `delta_rms` arguments are ignored.
- Where: `src/clean_rl/eval_actor.py` lines 19 to 57. `src/clean_rl/trainer.py` lines 1653 to 1662 and 1751 to 1765.
- Setting: `eval_episodes` = 16.
- Why: The target encoder and averaged actor are the smoothest versions of the policy, and they are matched to the target statistics they were updated with.
- Notes: The policy that is evaluated (target encoder plus averaged actor) is not the policy that collects data (target encoder plus live actor).

### 52. Evaluation actor: one-step-at-a-time convolutions

- What it does: Instead of re-running the convolutions over a 16-step window each step, it stores the few intermediate vectors each layer needs and computes only the newest output.
- How: It keeps the last 2 outputs of the input layer, the last 4 outputs of layer 1 and the last 8 outputs of layer 2. Each step computes `h0` from the newest (difference, previous action) pair, then `h1 = h0 + silu(norm1(W1 [h0 two steps ago, h0 one step ago, h0]))`, `h2` from `h1` at lags 4 and 2, `h3` from `h2` at lags 8 and 4. The convolution weights are flattened exactly as in training. The step function is compiled once with `torch.jit.trace`.
- Where: `src/clean_rl/eval_actor.py` lines 61 to 123 and 211 to 227.
- Setting: Fixed in code. Follows `use_dilated_hist`.
- Why: Stated in the file description: about 12 times faster evaluation with a difference below 1e-6 from training.
- Notes: I ran it against `encode_cur_and_hist` plus the actor for 40 steps on random inputs. The largest action difference was 1.8e-6.

### 53. Evaluation actor: state at the start of an episode

- What it does: On reset the stored vectors are filled with the values the layers would produce for an endless past of zero differences and zero actions.
- How: `h0_init = silu(norm(hist_in(0)))`, `h1_init = h0_init + silu(norm1(W1 [h0_init, h0_init, h0_init]))`, `h2_init` likewise. On the first step the raw difference is set to zero and the two previous actions are zero.
- Where: `src/clean_rl/eval_actor.py` lines 110 to 119 and 181 to 202.
- Setting: Fixed in code.
- Why: This reproduces the padding used in training (entry 3), where the first observation is repeated and missing actions are zero.

### 54. Evaluation actor: the action it returns

- What it does: Returns the deterministic action and records it as the previous action for the next step.
- How: `a = tanh(mean)`, then `np.clip(a, -1, 1)`. The standard deviation head is computed and discarded.
- Where: `src/clean_rl/eval_actor.py` lines 105 to 108 and 244 to 247.
- Setting: Fixed in code.
- Why: Evaluation of the mean policy is the stated protocol (`src/eval/protocol.py` line 31).
- Notes: The clip after `tanh` can never change anything.

### 55. Evaluation actor: what it leaves out compared with training

- What it does: Lists the differences from the training-time forward pass.
- How: No sampling noise and no floor on the standard deviation. No critic, dynamics model, latent value, latent actor or novelty network. No exploration probes. 32-bit arithmetic on the processor instead of the 16-bit format on the graphics card. Statistics frozen for the whole evaluation. The reward is never an input.
- Where: `src/clean_rl/eval_actor.py`, whole file.
- Setting: Fixed in code.
- Why: Inferred. Evaluation measures the mean policy alone.
- Notes: The flags `ablate_no_history`, `ablate_no_direct_u` and `use_action_bypass` are honoured because the traced function calls the same `build_u`, `encode_z_from_u_and_hist` and `build_ctrl_state` methods on the copied encoder. Tracing fixes those branches at the time the evaluation actor is built.

### 56. Ablation flag `ablate_no_history`

- What it does: Replaces the history vector with zeros before both of its uses.
- How: `h_hist = zeros_like(h_hist)` at the top of `encode_z_from_u_and_hist`. `c_sys` then becomes the sphere-normalised bias of `sys_proj`, a constant, and `z_mh` depends only on `u_t`.
- Where: `src/clean_rl/networks.py` lines 346 to 347.
- Setting: `ablate_no_history` = False in `v10_unified`. True in the preset `v10_no_history`.
- Why: Stated in the configuration comment: an ablation row, applied in training and evaluation.
- Notes: The convolutions are still computed and their output thrown away. At initialisation the bias of `sys_proj` is zero, so `c_sys` starts as exactly zero rather than on the sphere.

### 57. Ablation flag `ablate_no_direct_u`

- What it does: Zeros the direct inputs in the control state, so the actor and critic see only the latent.
- How: `u = zeros_like(u)` inside `build_ctrl_state`. The fusion trunk still receives the real `u_t`. The actor's linear path `fc_pd` then receives zeros and contributes only its bias.
- Where: `src/clean_rl/networks.py` lines 319 to 320.
- Setting: False in `v10_unified`. True in the preset `v10_no_direct_u`.
- Why: Stated: ablation row.

### 58. Ablation flag `ablate_single_critic`

- What it does: Makes both critic outputs equal to the first member.
- How: `forward_logits` returns `(l1, l1)` and `forward_logits_stacked` returns the first member expanded twice.
- Where: `src/clean_rl/networks.py` lines 425 to 431.
- Setting: False in `v10_unified`. True in the preset `v10_single_critic`.
- Why: Stated: ablation row.
- Notes: The second member is still computed and then discarded, so the ablation saves no time, and the second member receives no gradient. All disagreement signals (`ens_var`, `ep_diff`) become exactly zero, which also changes every mechanism that uses them, not only the minimum.

### Table of every field in `config.py`

Values are those of `build_config("v10_unified", "walker2d_posonly")`. "Default" is the class default in `src/clean_rl/config.py` when it differs. Three values are set by `build_config` from the task rather than by the preset: `num_envs`, `update_every_env_steps` and `iters_per_update` (`src/clean_rl/runner.py` lines 903 to 931).

| Field | Value in `v10_unified` | Default if different | Meaning |
|---|---|---|---|
| `algo_name` | "v10_unified" | "clean_rl" | Name used for result folders |
| `credit_mode` | "td_lambda" | "td_retrace" | How multi-step targets are built |
| `collection_mode` | "ar1" | "block_mixed" | How exploration noise is scheduled |
| `block_len` | 64 | | Block length for block collection |
| `retrace_horizon` | 64 | | Length of replayed sequences |
| `retrace_onpol_lam` | 1.0 | | Trace weight on policy steps |
| `retrace_expl_lam` | 0.92 | | Trace weight on exploratory steps |
| `retrace_kappa` | 0.6 | 0.5 | Trace decay per action deviation |
| `retrace_c_mode` | "hybrid" | | Which trace coefficient formula |
| `retrace_excess_mode` | True | False | Penalise only excess action deviation |
| `retrace_excess_thr` | 0.85 | 1.0 | Deviation allowed before trace decays |
| `retrace_std_floor` | 0.2 | 0.06 | Minimum spread in deviation measure |
| `seq_include_newest` | True | False | Sequences may reach newest step |
| `seq_batch_chunks` | 64 | 0 | Number of sequences per batch |
| `expl_optimism_beta` | 0.0 | | Optimistic candidate selection weight |
| `use_held_subset_motions` | False | | Held offsets on some joints |
| `use_openloop_subspace_probes` | True | False | Open-loop probes on joint subsets |
| `clean_worker_frac` | 0.25 | 0.0 | Share of low-noise collection environments |
| `probe_worker_frac` | 0.25 | | Share of probing collection environments |
| `probe_hold_min` | 12 | | Shortest probe duration in steps |
| `probe_hold_max` | 20 | 24 | Longest probe duration in steps |
| `use_rnd_frontier` | True | False | Novelty network guides probes |
| `history_len` | 16 | 8 | Observation window length in steps |
| `use_dilated_hist` | True | False | Three dilated history convolutions |
| `sys_dim` | 48 | 32 | Size of system identification vector |
| `mh_dim` | 80 | 64 | Size of fused state vector |
| `hist_hidden_dim` | 256 | 160 | Width of history layers |
| `enc_hidden_dim` | 384 | 256 | Width of fusion trunk |
| `dyn_hidden_dim` | 384 | 256 | Width of dynamics and latent heads |
| `ctrl_hidden_dim` | 512 | 384 | Width of actor and critic |
| `num_blocks` | 2 | | Residual blocks in every trunk |
| `ensemble_size` | 2 | | Number of dynamics model members |
| `phys_horizon` | 3 | | Steps of model rollout |
| `use_action_bypass` | True | | Previous two actions fed directly |
| `use_mve_rollout` | True | | Model rollout value in actor loss |
| `use_pure_latent_mve` | True | False | Rollout uses latent actor copy |
| `use_simbav2_proj` | True | False | Limit hidden weight row lengths |
| `proj_mode` | "bounded" | "unit" | Cap lengths rather than fix |
| `bounded_proj_min_cap` | 0.2 | 1.0 | Smallest allowed row-length cap |
| `use_v_targ_stoch` | True | False | Noisy actions in value targets |
| `v_targ_samples` | 2 | 1 | Noisy action samples per target |
| `v_targ_smooth_scale` | 0.75 | | Noise size for those samples |
| `use_ema_target_rms` | True | False | Slowly following target normalisation statistics |
| `rms_outlier_sigma` | 8.0 | | Clip outliers before statistics update |
| `actor_prox_coef` | 0.03 | 0.0 | Pull toward averaged actor's action |
| `use_asym_probe_trace` | True | False | One-sided trace inside probes |
| `probe_trace_lam` | 0.88 | | Trace ceiling inside probes |
| `probe_trace_margin` | 0.05 | | Margin above critic disagreement |
| `agpi_coef` | 0.3 | 0.0 | Weight of verified-action actor pull |
| `agpi_delta_gate` | 0.12 | | Advantage needed to activate pull |
| `agpi_ramp` | 0.25 | | Ramp width to full pull |
| `probe_max_dims` | 5 | 0 | Most joints probed at once |
| `kin_cur_weight` | 0.2 | 1.0 | Weight of current-step decoder loss |
| `mps_yield_every_replays` | 8 | | Yield graphics card between updates |
| `use_equil_subspace_probes` | True | False | Probe only when motion stalls |
| `probe_stag_vel_thr` | 0.22 | | Net movement threshold for stall |
| `probe_stag_eff_thr` | 0.28 | | Path efficiency threshold for stall |
| `probe_stag_steps` | 4 | | Stalled steps before a probe |
| `probe_drop_guard` | 0.15 | | Allowed value drop for probe |
| `mve_on_centerline` | False | True | Rollout also for mean action |
| `use_sparse_symexp_ce` | True | False | Two-index form of cross-entropy |
| `use_torch_compile` | True | False | Compile target and rollout functions |
| `seq_tile_width` | 32 | 16 | Spacing of sequence start points |
| `recent_min_per_env` | 384 | 0 | Minimum recent steps per environment |
| `use_hop_cv_gae` | True | False | Clamped correction in return targets |
| `gae_cv_kappa` | 4.0 | | Strength of that correction gate |
| `use_adaptive_lam` | True | False | Trace length follows critic disagreement |
| `adaptive_lam_base` | 0.9 | | Trace weight when critics agree |
| `adaptive_lam_max` | 0.965 | | Trace weight when critics disagree |
| `adaptive_lam_ep_scale` | 0.15 | | Disagreement giving half the increase |
| `gae_qprop_coef` | 0.18 | 0.0 | Weight of return-based actor pull |
| `gae_res_sigma_gate` | 2.0 | | Noise threshold for that pull |
| `gae_denom_gate` | 0.07 | | Minimum advantage for that pull |
| `gae_scale_denom_frac` | 0.2 | | Scale floor as fraction |
| `gae_act_excess_thr` | 1.25 | | Action deviation allowed at root |
| `gae_act_kappa` | 0.6 | | Decay beyond that deviation |
| `opt_mode` | "laprop_sf" | "adamw" | Which optimiser family is used |
| `opt_beta1` | 0.9 | | First moment averaging rate |
| `opt_beta2` | 0.995 | | Second moment averaging rate |
| `opt_eps` | 1e-05 | | Optimiser division safety constant |
| `actor_lr_scale` | 1.0 | | Actor learning rate multiplier |
| `sf_actor_beta` | 0.8 | | Actor optimiser interpolation weight |
| `sf_actor_inner_mom` | 0.5 | | Momentum on actor update direction |
| `sf_actor_u_clip` | 3.5 | | Clip on normalised actor update |
| `sf_actor_warmup_steps` | 200 | | Actor averaging warm-up length |
| `use_enc_proj` | True | False | Row-length caps on encoder too |
| `perc_tau` | 0.003 | 0.0 | Target encoder following rate |
| `z0_tether_coef` | 0.25 | 0.0 | Keep latent near target latent |
| `prox_dual_scale` | True | False | Scale the pull by five |
| `sf_collect_y` | True | False | Collect data with live actor |
| `use_ns_sf` | True | False | Averaging rate adapts to change |
| `ns_sf_c_min` | 0.0 | | Lower bound on averaging rate |
| `ns_sf_alpha` | 0.6667 | 0.6666667 | Exponent of averaging rate decay |
| `ns_sf_kappa_w` | 0.08 | | Speed of resetting the average |
| `ns_sf_dual_leash` | 0.001 | | Pull on optimiser internal variable |
| `ns_sf_drift_beta` | 0.003 | | Averaging rate of drift measure |
| `probe_lam_neg` | 0.5 | 0.0 | Trace weight for worse probes |
| `use_prop_probe_dims` | True | False | Probe size scales with joints |
| `use_matched_drop_guard` | True | False | Compare probe against matched baseline |
| `use_pose_stag_filter` | True | False | Ignore jittery observations for stall |
| `auto_resume_ckpt` | True | False | Save and resume after interruption |
| `use_centered_live_ns_gate` | True | False | Gate adaptation on live returns |
| `ablate_no_history` | False | | Ablation: zero the history vector |
| `ablate_no_direct_u` | False | | Ablation: zero the direct inputs |
| `ablate_single_critic` | False | | Ablation: use one critic only |
| `ablate_no_probe_cut` | False | | Ablation: no trace cut at probes |
| `ablate_no_perc_cocool` | False | | Ablation: fixed target encoder rate |
| `gamma` | 0.99 | | Discount per environment step |
| `num_bins` | 201 | 101 | Atoms in each value distribution |
| `vmin_symlog` | -12.5 | -10.0 | Lowest atom in transformed scale |
| `vmax_symlog` | 12.5 | 10.0 | Highest atom in transformed scale |
| `atom_scale` | 0.15 | 1.0 | Multiplier on all atom values |
| `val_smooth_eps` | 0.0 | | Label smoothing of value targets |
| `init_val_bias_gaussian` | True | False | Start value distributions near zero |
| `mve_lam_max` | 0.65 | | Largest weight on rollout value |
| `det_centerline_weight` | 0.25 | | Weight of mean-action actor term |
| `scale_floor` | 0.02 | 1.0 | Floor of return scale estimate |
| `init_alpha` | 0.015 | | Starting entropy weight |
| `alpha_min` | 0.0001 | | Smallest entropy weight |
| `alpha_max` | 0.25 | | Largest entropy weight |
| `entropy_base_per_dim` | -0.56 | | Entropy target per action dimension |
| `entropy_logdim_slope` | -0.06 | | Target change with action count |
| `entropy_min_per_dim` | -0.7 | | Lowest entropy target allowed |
| `log_std_min` | -5.0 | | Lower clamp on log spread |
| `log_std_max` | 1.5 | | Upper clamp on log spread |
| `min_expl_std` | 0.06 | | Spread floor during data collection |
| `lr` | 0.0003 | | Base learning rate |
| `enc_lr_scale` | 0.6 | | Learning rate multiplier for stem |
| `tau` | 0.005 | | Target critic following rate |
| `actor_ema_tau` | 0.004 | | Averaged actor following rate |
| `max_grad_norm` | 10.0 | | Gradient length clip |
| `batch_size` | 1024 | 512 | Transitions per update |
| `num_envs` | 32 | 8 | Parallel environments (set by task) |
| `update_every_env_steps` | 128 | 16 | Environment steps between update rounds |
| `iters_per_update` | 16 | 2 | Updates per round (preset says 2) |
| `critic_updates_per_actor` | 4 | 1 | Critic steps per actor step |
| `warmup_steps` | 4000 | | Random steps before learning |
| `recent_window_total_steps` | 36000 | 24000 | Size of recent-data window |
| `recent_batch_frac` | 0.5 | | Share of batch from recent |
| `use_gpu_window_cache` | True | False | Keep history windows on card |
| `window_cache_max_steps` | 4500000 | 2200000 | Capacity of that cache |
| `use_bf16_amp` | True | False | 16-bit format for forward passes |
| `obs_clip` | 10.0 | | Clip on normalised observations |
| `delta_clip` | 5.0 | | Clip on normalised differences |
| `eval_episodes` | 16 | | Episodes per evaluation |
| `use_cuda_graph` | True | | Record updates as replayable graphs |
| `save_checkpoints` | True | | Write checkpoint files |
| `save_every_eval_ckpt` | True | False | Checkpoint at every evaluation |

### Present in the code but off in version 10

- Non-dilated history stem: two convolutions of kernel 4 over a window of 8 (`use_dilated_hist` = False), with its own evaluation step class `_IncK4Step`.
- Separate, unfused latent value networks `v_ctrl_trunks` and `v_ctrl_heads`, kept for loading old checkpoints (`use_pure_latent_mve` = False).
- Model rollout that decodes observations with `kin_decoder` and calls the real averaged actor at steps 2 and 3, including division of the latent disagreement by the squared radius (`use_pure_latent_mve` = False).
- One-step model rollout branch (`phys_horizon` at most 1).
- Rollout branches for more than two and for a single dynamics member.
- Unit row-length projection `project_unit_row_norm`, which forces every row to length exactly 1 and sets critic and actor weight decay to 0 (`proj_mode` = "unit").
- Dense two-hot encoding and `ce_from_probs` loss path (`use_sparse_symexp_ce` = False), and label smoothing of targets (`val_smooth_eps` above 0).
- `use_action_bypass` = False, which drops the two previous actions from the direct inputs.
- Optional unit-length output of `SimBaTrunk` (`sphere_norm` = True), never requested.
- `encode_window`, a wrapper no longer needed by the fast path.
- `decode_mean_and_norm_var` in `ExactSymExpCategorical`, not called by this trainer.
- `EnsembleLayerNorm` and `BatchedEnsembleSimBaBlock`, imported in `networks.py` but not used.
- The three ablation flags of entries 56 to 58.
- Snapshot copies `enc_snap` and `actor_snap` for acting (only with `collection_mode` = "block_mixed").
- Evaluation actor fallback that computes statistics from `obs_rms` and `delta_rms` (only when `use_ema_target_rms` = False).

### Things that look wrong or risky

- The input layer of every `SimBaTrunk` (actor trunk, fusion trunk, latent actor trunk) and both layers of `kin_decoder` keep the library default initialisation, while every other hidden layer is orthogonal. Because the row-length caps are twice the initial length, these input layers also get a tighter cap (about 1.15) than the critic's input layer (about 1.68). Nothing in the code says this is intended.
- `bounded_proj_min_cap` = 0.20 never binds in `v10_unified`, because twice the smallest initial row length is already 0.20. Changing it below 0.20 has no effect at all, which matters for any ablation of that setting.
- In the rollout variance (entry 44) the latent disagreement term is no longer divided by 128 when `use_pure_latent_mve` is True. It is then on a different scale from the two other terms, and 128 times larger than in older versions, which lowers the weight of the rollout value wherever the two dynamics members disagree.
- The row-length caps are computed once from the freshly initialised weights. On resume from a checkpoint the caps come from the new random initialisation of that process. They match the original run only if initialisation is reproduced by the same seed.
- For the actor, the caps are applied to the optimiser's internal variable and not to the live or averaged weights. Whether the weights that actually act stay under the caps depends on the optimiser's interpolation and is not enforced by this file.
- `history_len` and `use_dilated_hist` are independent settings but only the pairs (8, False) and (16, True) work. The preset `v10_hist8` must change both.
- `ablate_single_critic` sets all critic disagreement signals to exactly zero, so it switches off every mechanism that reads them (adaptive trace length, probe margins, the weighting between critic and rollout), not only the pessimistic minimum. The comparison it produces is therefore broader than "one critic instead of two".
- `ablate_no_history` leaves `c_sys` as the normalised bias of `sys_proj`, which is exactly zero at initialisation and a learned constant afterwards, so 48 of the 128 latent entries carry no information but still take part in the dynamics loss.
- The reward head does not get the Gaussian starting bias that the value heads get, so its starting distribution is uniform over a grid reaching plus or minus 40,250. Early reward predictions are near zero only through symmetry and are very sensitive to small logit differences.
- The policy that is evaluated (target encoder with averaged actor, 32-bit) differs from the policy that collects data (target encoder with live actor), and from training-time forward passes (16-bit format). Evaluation scores therefore describe the averaged actor only.
- The balancing factor `c_align` depends on the task through `pd_dim`, so the relative weight of the latent in the actor and critic input changes between tasks (0.52 for the 17-observation example, 0.71 once `pd_dim` reaches 86).

---

## Part 2. Observation normalisation, value targets, critic update, and the perception and world model losses

All line numbers refer to `/data/jiefeng/agent-exploration/rl/src/clean_rl/trainer.py` unless another file is named. All values are the ones `build_config("v10_unified", ...)` returns.

One call of `run_single_update_body` does four critic steps, then one world model step, then one actor step, then one entropy coefficient step. Raw observations are stored unnormalised and are normalised at read time with running statistics, of which there are two copies, a live copy and a slowly following target copy. Every state the critic or the actor sees is produced by a slowly following copy of the encoder (`enc_targ`) using the target copy of the statistics, so the critic loss never sends a gradient into the encoder. Half of each critic batch (512 of 1024 rows) comes from 64-step chunks of the newest 36,000 environment steps and gets a multi-step target computed by one backward pass over the chunk. The other half is drawn uniformly from the whole buffer and gets a plain one-step target. The encoder and the latent dynamics model are trained only by prediction losses (next latent, observation reconstruction, reward, continuation) plus three auxiliary read-outs, and the target encoder follows at a rate that is tied to the averaging weight of the actor optimiser.

A finding that matters for reading the rest: in `v10_unified` the short model rollout (`use_mve_rollout`) is not used in the critic target at all. It is used only inside the actor objective. The critic target is built from real stored rewards only.

### 1. Process-wide numerical settings

- What it does: Limits the processor to one thread for tensor work, allows the faster reduced-precision matrix multiply mode on the graphics card, and seeds all random generators.
- How: `torch.set_num_threads(1)`, `allow_tf32 = True` for matrix multiply and convolutions, `torch.set_float32_matmul_precision("high")`, `set_global_seed(seed)`.
- Where: lines 123 to 127.
- Setting: fixed in code.
- Why: inferred. Speed, and to let many runs share one machine.

### 2. Warm-up length before any learning

- What it does: Collects data with no network updates until a minimum number of environment steps exists. Steps collected here are flagged `is_warmup` in the buffer and later block multi-step credit (entry 23).
- How: `eff_warmup = min(warmup_steps, max(320, budget_steps // 3))`. With `warmup_steps = 4000` and budgets of 300,000 or 500,000 steps this is 4,000 environment steps, which is 125 steps of each of the 32 parallel environments.
- Where: line 137, loop at lines 2427 to 2440.
- Setting: `warmup_steps = 4000`, `num_envs = 32`.
- Why: inferred. The running statistics and the buffer need some data before the first update.

### 3. Mixed precision for network forward passes

- What it does: Runs network forward passes in 16-bit `bfloat16` on the graphics card, and converts every output back to 32-bit before any loss, softmax, target or statistic is computed.
- How: `_amp_ctx()` returns `torch.autocast("cuda", dtype=torch.bfloat16)`. Every use is followed by `.float()`. No gradient scaler is used.
- Where: lines 146 to 149, and every `with _amp_ctx():` block.
- Setting: `use_bf16_amp = True`.
- Why: stated in `config.py` line 182 ("network forward passes" in 16-bit, "fp32 losses/targets").
- Notes: The whole world model loss block (lines 1087 to 1186) sits inside the autocast block, so the three-step latent rollout, including the renormalisation of the latent onto its spheres, runs in 16-bit. Only the final error terms are cast to 32-bit.

### 4. Running mean and variance of observations (live copy)

- What it does: Keeps a running mean and variance per observation dimension over every observation ever seen, used to standardise observations.
- How: `RunningMeanStd` in `src/common/building_blocks.py` lines 34 to 58. A count-weighted merge of the batch mean and variance into the running ones in 64-bit, starting from mean 0, variance 1, count 0.0001. Variance is floored at 0.000001. It is fed the 32 observations that follow each environment step (`robs_np`, which is the first observation of the new episode for environments that just reset). It is also fed the 32 initial observations once before collection starts (line 1551).
- Where: line 160, update call at line 2194, class in `src/common/building_blocks.py`.
- Setting: fixed in code.
- Why: inferred. Standard input standardisation.
- Notes: The statistic never forgets. After N samples a new sample moves it by about 1/N, so late in training the live statistics are almost frozen by construction. For environments that just reset, the true final observation of the finished episode is never added to the statistics, only the reset observation is.

### 5. Running mean square of observation differences (live copy)

- What it does: Keeps a running mean of the squared one-step change in each observation dimension, with no mean subtracted, used to scale observation differences.
- How: `ZeroCenteredRMS` in `src/paradigms/amhc_control.py` lines 148 to 162. Count-weighted running mean of `(next_obs - obs)^2`, starting at 1, floored at 0.000001. Fed only by environments whose episode did not end on that step (`d_valid`, line 2193).
- Where: line 161, lines 2193 to 2194.
- Setting: fixed in code.
- Why: inferred. Differences are treated as centred at zero so that the sign and the zero point of a velocity-like signal are preserved.

### 6. Outlier clipping before the statistics are updated

- What it does: After warm-up, every new observation and every new difference is clipped to within 8 running standard deviations before it is merged into the running statistics, so a single spike cannot inflate the variance.
- How: observation clipped to `mean ± 8 * max(sqrt(var), 0.15)`. Difference clipped to `± 8 * max(sqrt(sq_mean), 0.08)`. During warm-up no clipping is applied.
- Where: `update_rms_safe`, lines 191 to 204.
- Setting: `rms_outlier_sigma = 8.0`, active because `use_ema_target_rms = True`. The floors 0.15 and 0.08 are fixed in code.
- Why: stated in `config.py` lines 64 to 65 (clip outlier spikes before the variance update).
- Notes: The clip is applied only to what enters the statistics. The stored raw observation in the buffer is not clipped. The bound is measured with the statistics' own current spread, so a real, lasting shift in the observation distribution is admitted only gradually.

### 7. Copies of the statistics on the graphics card, and the target copy

- What it does: After every environment step the live statistics are copied to the graphics card. A second, target copy is kept that the target encoder, the critic, the actor and the acting policy all use.
- How: `sync_rms_to_gpu` copies mean, variance and mean square, and precomputes `obs_inv_std = 1/sqrt(var + 1e-8)` and `delta_inv_rms = 1/sqrt(sq_mean + 1e-6)`. During warm-up it is called with `copy_to_targ=True`, so the target copy equals the live copy. After warm-up the target copy is no longer overwritten. It instead moves a small fraction towards the live copy after each update (entry 46), and the interpolation is done on the mean, the variance and the mean square, with the inverse square roots recomputed afterwards.
- Where: lines 162 to 189, call at line 2195, target interpolation at lines 1207 to 1212 and 1461 to 1466.
- Setting: `use_ema_target_rms = True`.
- Why: stated in the code comment at line 159 and `config.py` line 64. The inputs of the target networks should not jump when the statistics change.
- Notes: There is no running statistic for rewards or for returns anywhere in this part. Rewards enter all targets raw. The only return scale is the spread statistic in entry 12.

### 8. Normalising and clamping at read time

- What it does: Turns a raw observation or raw difference into a network input.
- How: `norm_obs(x) = clamp((x - mean) * inv_std, -10, 10)`. `norm_delta(d) = clamp(d * inv_rms, -5, 5)`. Each call says which copy of the statistics to use.
- Where: lines 206 to 210.
- Setting: `obs_clip = 10.0`, `delta_clip = 5.0`.
- Why: inferred. Standard clamp against extreme inputs.
- Notes: Which copy is used where: the target copy for everything that goes through `enc_targ` (critic input, actor input, bootstrap states, future latents used as prediction targets). The live copy for the input of the online encoder, for the observation reconstruction targets and for the novelty predictor input (entries 38, 41, 44).

### 9. Value and reward distributions over fixed bins

- What it does: Both the critic and the reward predictor output a probability over 201 fixed bins instead of one number. The predicted value is the probability-weighted mean of the bin values.
- How: `ExactSymExpCategorical` (`src/paradigms/amhc_control.py` lines 178 to 233). Bin positions `y_i` are 201 evenly spaced points from -12.5 to 12.5 (spacing 0.125). Bin values are `0.15 * sign(y) * (exp(|y|) - 1)`. The representable range is about -40,250 to +40,250. Near zero, neighbouring bins are about 0.02 apart, and the spacing grows by a factor of about 1.13 per bin.
- Where: lines 212 to 215.
- Setting: `num_bins = 201`, `vmin_symlog = -12.5`, `vmax_symlog = 12.5`, `atom_scale = 0.15`, `val_smooth_eps = 0.0` (no label smoothing).
- Why: inferred. A loss whose gradient size does not depend on the size of the returns, so no reward normalisation is needed.
- Notes: Targets outside the range are clamped to the end bins. The same bin layout is used for single-step rewards, whose resolution near zero is therefore also about 0.02.

### 10. Networks created here and their copies

- What it does: Creates the online encoder and world model (`encoder`), its slow copy (`enc_targ`), a second copy used only in another collection mode (`enc_snap`), the twin critic and its slow copy (`critic_targ`), the actor and its averaged copy (`actor_ema`), and the novelty networks (`rnd_net`).
- How: `copy.deepcopy` with gradients disabled on the copies.
- Where: lines 217 to 262.
- Setting: `sys_dim = 48`, `mh_dim = 80` (latent size 128), `hist_hidden_dim = 256`, `enc_hidden_dim = 384`, `dyn_hidden_dim = 384`, `ctrl_hidden_dim = 512`, `num_blocks = 2`, `ensemble_size = 2`, `history_len = 16`, `use_dilated_hist = True`, `use_action_bypass = True`.
- Why: architecture details belong to the networks part.
- Notes: In `v10_unified` (`collection_mode = "ar1"`) `enc_snap` and `actor_snap` are refreshed only at start and on resume and are never read (line 1853).

### 11. Initial value prediction centred on zero

- What it does: Sets the output bias of both critic heads and of the latent value head so that the initial predicted distribution is a bell shape centred on the zero bin.
- How: bias for bin i is `-0.5 * y_i^2`, where `y_i` is the bin position from -12.5 to 12.5. The head weights start at gain 0.01, so the bias dominates at the start. The slow copies are re-synchronised afterwards.
- Where: lines 247 to 254.
- Setting: `init_val_bias_gaussian = True`.
- Why: stated in `config.py` line 149 ("center initial value logits around 0.0"). Without it a uniform distribution over bins whose values reach ±40,250 would give very noisy initial values.

### 12. The return scale `s_base`

- What it does: One number that says how large value differences currently are. It is used to make several thresholds in the target unit-free (entries 22, 24, 26) and it normalises the actor objective.
- How: After each actor step the actor objective values of the batch are sorted. `b_p95` is the 95th minus the 5th percentile. `b_mad` is 2 × 1.4826 × the median absolute deviation from the median. Both are averaged over time with decay 0.99 (the first update writes the first value directly, because the decay variable starts at 0). At the start of each update, `s_base = sqrt(min(perc_scale_ema, 3 * mad_2std_ema)^2 + 0.02^2)`.
- Where: read at lines 673 to 674, written at lines 1274 to 1294.
- Setting: `scale_floor = 0.02`. Percentile positions, the factor 3 and the decay 0.99 are fixed in code.
- Why: stated in `config.py` line 154 (a small floor "unblocks tiny-reward takeoff"). The rest is inferred: a robust spread that outliers cannot inflate.
- Notes: The scale is measured on the actor objective of the current batch, and then feeds back into how the critic target is built. A third statistic, `gae_res_std_ema`, the robust spread of target minus prediction on the recent half, is also kept here but is used only by the actor.

### 13. Optimisers, learning rates and weight decay for critic and encoder

- What it does: Sets up one optimiser for the critic and one for the encoder and world model.
- How: `CapturableLaPropW` with learning rate 0.0003, momentum coefficients 0.9 and 0.995, epsilon 0.00001. Critic weight decay 0.00001. Encoder weight decay 0.00001. The encoder has two parameter groups: the history stem and fusion trunk (`stem_parameters`) at 0.6 × 0.0003 = 0.00018, and all heads (dynamics, reward, continuation, reconstruction, latent value, latent action, plus the novelty predictor) at 0.0003.
- Where: lines 294 to 333.
- Setting: `opt_mode = "laprop_sf"`, `lr = 0.0003`, `enc_lr_scale = 0.6`, `opt_beta1 = 0.9`, `opt_beta2 = 0.995`, `opt_eps = 1e-5`.
- Why: inferred. A slower encoder stem keeps the representation steadier than the heads that read it.
- Notes: The weight decay values depend on the weight norm cap mode (entry 31). With caps off they would be 0.0001 for both critic and encoder.

### 14. The sliding window cache on the graphics card

- What it does: For every stored step the buffer keeps, ready-made, the 15 preceding raw observation differences and actions (`win_hist_raw`) and the same window shifted by one step to end at the true next observation (`after_hist_raw`). Reading a history window is then a single indexed read.
- How: built incrementally when a step is added (`buffer.py` lines 150 to 159). The window is zeroed at the first step of an episode. The cache is created only if the number of stored steps is at most `window_cache_max_steps + 32 × 2048`, the two caches need at most 48 gibibytes, and at least 12 gibibytes stay free. Otherwise reads fall back to index arithmetic that gives the same result.
- Where: `src/clean_rl/buffer.py` lines 60 to 91, 150 to 159, 209 to 229. Buffer creation at lines 390 to 405.
- Setting: `use_gpu_window_cache = True`, `window_cache_max_steps = 4,500,000`.
- Why: stated in the buffer docstring. Removes per-update gather and normalisation work.
- Notes: The cache holds raw differences, so a change of normalisation statistics needs no rebuild. The "after" window ends at the stored pre-reset next observation, which is what makes correct bootstrapping at a time limit possible (entry 20). Buffer capacity is `budget_steps / 32 + 1024` steps per environment, so nothing is ever overwritten.

### 15. Split of each batch into a recent half and a uniform half

- What it does: Each batch of 1,024 rows has 512 rows drawn uniformly from the whole buffer and 512 rows taken from chunks in the recent window.
- How: `B_rec = round(1024 × 0.5) = 512`, `B_old = 512`. The recent window per environment is `max(block_len, retrace_horizon, recent_min_per_env, ceil(36000 / 32)) = 1125` steps, which is 36,000 environment steps in total.
- Where: lines 390 to 392, 460 to 461.
- Setting: `batch_size = 1024`, `recent_batch_frac = 0.5`, `recent_window_total_steps = 36000`, `recent_min_per_env = 384`, `block_len = 64`.
- Why: stated in `config.py` line 178 ("50% recent/fresh + 50% uniform lifetime replay").
- Notes: `block_len` only enters this maximum in `v10_unified`. Its real use is in the other collection mode. The uniform half only ever gets one-step targets, even when the drawn step is recent.

### 16. One shared set of chunks for all four critic steps

- What it does: Once per update, 64 chunks of 64 consecutive steps are read, encoded and evaluated a single time. The four critic steps then use different positions of the same chunks.
- How: `B_seq = seq_batch_chunks = 64` chunks, each `H_ret = retrace_horizon = 64` steps long, each from one randomly drawn environment. Each chunk supplies `starts_per_chunk = ceil(512 / 64) = 8` rows per critic step.
- Where: lines 462 to 475, 693 to 757.
- Setting: `seq_batch_chunks = 64`, `retrace_horizon = 64`.
- Why: stated in the comment at line 692 and `config.py` line 29. One scan serves all critic steps.
- Notes: Targets for all four critic steps are computed before the first critic step, so critic steps two to four use targets that do not reflect the target network movement caused by the earlier steps of the same update.

### 17. Chunk start positions aligned to tiles counted back from the newest step

- What it does: Chunk starts are not uniform. The recent window is cut into tiles of 32 steps counted backwards from the newest stored step, and each chunk starts at the beginning of a randomly chosen tile.
- How: `W_tile = min(seq_tile_width, H_ret // 2) = 32`. Number of tiles `n_tiles = (ptr - rec_lo) // 32`, which is 35 once the window is full. `t_start = max_ptr - 31 - 32 × q` with `q` uniform in 0 to `n_tiles - 1`, clamped at 0. If fewer than 32 steps exist, `t_start = 0`.
- Where: `sync_block_scalars` lines 513 to 523, sampling at lines 725 to 731.
- Setting: `seq_include_newest = True`, `seq_tile_width = 32`.
- Why: stated in `config.py` lines 28 and 90. The newest steps are always reachable, and every used position has a long look-ahead.
- Notes: Only the first 32 positions of each 64-step chunk are ever used as training rows. The second 32 positions exist to give look-ahead. For the newest tile (`q = 0`) the second half lies beyond the newest stored step (entry 19), so rows there have a look-ahead of only 1 to 32 real steps. The flag that says enough steps exist is named `seq_ptr_ge16_gpu` although the threshold is 32.

### 18. Every position of a tile is used exactly once across the four critic steps

- What it does: Within each chunk, the 8 rows of one critic step are 4 steps apart, and the four critic steps use the four different offsets, so together they cover all 32 positions of the tile with no repeats.
- How: `tile_stride = 32 / 8 = 4`. Base positions 0, 4, ..., 28. A random phase 0 to 3 is drawn per chunk. Critic step c adds shift 0, 2, 1, 3 for c = 0, 1, 2, 3, modulo 4. Total 64 chunks × 32 positions = 2,048 distinct recent rows per update, 512 per critic step.
- Where: lines 469 to 473, 708 to 712, `_slice_critic_step` lines 947 to 1017.
- Setting: follows from `seq_batch_chunks = 64`, `seq_tile_width = 32`, `critic_updates_per_actor = 4`. The shift order is fixed in code.
- Why: stated in the comment at line 692 and `config.py` line 90 ("2,048 disjoint transitions/cycle").
- Notes: Rows within one critic batch are strongly correlated: 8 rows from the same trajectory, 4 steps apart, from only 64 trajectories.

### 19. Chunks that run past the newest stored step

- What it does: A chunk may extend beyond the newest stored step. Those positions are clamped to the newest step, marked `at_frontier`, and the multi-step sum is cut there.
- How: `t_grid = min(t_raw, max_ptr)`, `at_frontier = t_raw >= max_ptr`. `done_scan = done | at_frontier`. For those columns the next-state value is replaced by the value of the true next observation of the newest stored step.
- Where: lines 741 to 744, 762 to 763, 848 to 855.
- Setting: `seq_include_newest = True`.
- Why: stated in `config.py` line 28. Without this the newest `retrace_horizon` steps could not be used.

### 20. Time limit versus true termination

- What it does: A true termination removes the bootstrap. An episode end caused by a time limit keeps the bootstrap, and the bootstrap state is the real final observation of that episode, not the first observation of the next one.
- How: The target uses `gamma × (1 - term) × value`. `done` (either kind of episode end) only cuts the multi-step sum. For positions with `done` and not `term` inside a chunk, the value of the "after" window (ending at the stored pre-reset next observation) is substituted. At most two such positions per chunk are handled, found with `topk(k=2)`. The last column of every chunk always uses the after-window value.
- Where: lines 760 to 766, 834 to 847. One-step half at lines 804 to 807.
- Setting: fixed in code. `gamma = 0.99`.
- Why: inferred. Correct bootstrapping at a time limit.
- Notes: If a 64-step chunk contained three or more time-limit ends, the third would bootstrap from the first state of the following episode. This needs episodes shorter than about 32 steps that end by time limit, so it is unlikely in the benchmark tasks.

### 21. One fused encoding and one fused target value pass

- What it does: All states needed by the update are encoded by the target encoder in two calls and evaluated by the target actor and target critic in one call.
- How: 4,096 chunk states, 2,304 next states (2,048 for the uniform rows and 4 per chunk), and 2,048 current states of the uniform rows, 8,448 encodings in total. The target value is then computed for 6,912 of them at once.
- Where: lines 746 to 803.
- Setting: fixed in code.
- Why: stated in the comment at line 768. Throughput.
- Notes: `encode_targ_cur_and_hist` (lines 525 to 532) always uses the target statistics and the target encoder. The states `s_0_ctrl` given to the critic and later to the actor are these same detached outputs.

### 22. The target state value

- What it does: The value of a state is the smaller of the two target critics' expected values, evaluated at actions drawn from the averaged actor with reduced noise, averaged over a mirrored pair of noise draws.
- How: `mu, log_std = actor_ema(s)`. Two actions `tanh(mu + 0.75 × std × e)` and `tanh(mu - 0.75 × std × e)` with one standard normal draw `e`. For each, `q_min = min(E[q1], E[q2])` from `critic_targ`. `v_targ` is the mean of the two `q_min`. The function also returns `v_ep`, the mean absolute difference between the two critics, used as an uncertainty signal.
- Where: `_eval_v_targ`, lines 534 to 585 (the branch at lines 555 to 567 is the one used).
- Setting: `use_v_targ_stoch = True`, `v_targ_samples = 2`, `v_targ_smooth_scale = 0.75`.
- Why: stated in the code comment at line 558 (the mirrored pair cancels odd-order noise at half the cost of four samples) and `config.py` lines 59 to 61 (smoothing the target over nearby actions).
- Notes: There is no entropy term in the target. The actor is trained with an entropy bonus, but the critic estimates reward only. Pessimism is the plain minimum of the two means. The 0.75/0.25 blend of minimum and mean (`q_actor`) is used only by the actor. The comment in `config.py` line 60 says four samples, the preset uses two.

### 23. Where the multi-step sum is cut outright

- What it does: The multi-step sum never continues into a step collected during warm-up or into a step flagged as a probe step (a deliberately perturbed exploratory action).
- How: `hard_cut = is_warmup | is_macro_probe`. Where true, the continuation weight of that step is 0. The sum is also cut after any episode end and at the newest stored step.
- Where: line 862, 889.
- Setting: `ablate_no_probe_cut = False`.
- Why: inferred. Those actions are far from what the current policy would do, so the rewards that follow them say little about the current policy.
- Notes: Inside a run of consecutive probe steps this cut is replaced by the special rule of entry 27.

### 24. Continuation weight from how far the stored action is from the current policy

- What it does: For every chunk step, a weight between 0 and about 0.965 says how much of the observed continuation after that step is trusted. It is high when the stored action is close to what the averaged actor would do now.
- How: `std = clamp(exp(log_std), 0.2, 0.85)`. `rms_dev = sqrt(mean over action dimensions of ((a_stored - tanh(mu)) / std)^2 + 1e-8)`. `dev_eff = max(rms_dev - 0.85, 0)`. `c = lam_ceil × exp(-0.6 × dev_eff)`, and 0 where entry 23 applies.
- Where: lines 873 to 890.
- Setting: `retrace_c_mode = "hybrid"`, `retrace_kappa = 0.6`, `retrace_excess_mode = True`, `retrace_excess_thr = 0.85`, `retrace_std_floor = 0.2`, `min_expl_std = 0.06`. The upper clamp 0.85 is fixed in code and applies because `use_hop_cv_gae` or `use_adaptive_lam` is on.
- Why: stated in `config.py` lines 23 to 27. Decay with action deviation, no penalty for deviation within the policy's own noise, and a floor on the standard deviation so a sharp policy does not collapse the horizon to one step.
- Notes: The deviation compares actions after the squashing function with a standard deviation that lives before the squashing function. Near the action limits this understates the deviation. `retrace_onpol_lam = 1.0` has no effect in `v10_unified`, because the mask it applies to (`is_fresh_onpol`) is all false in `collection_mode = "ar1"` (lines 857 to 861). `retrace_expl_lam = 0.92` also has no effect, because the adaptive ceiling of entry 25 replaces it.

### 25. The ceiling of the continuation weight adapts to critic disagreement

- What it does: The maximum continuation weight is 0.90 where the two target critics agree about the state and rises towards 0.965 where they disagree.
- How: `u = v_ep / s_base`. `lam_ceil = 0.90 + 0.065 × u / (u + 0.15)`.
- Where: lines 882 to 886.
- Setting: `use_adaptive_lam = True`, `adaptive_lam_base = 0.9`, `adaptive_lam_max = 0.965`, `adaptive_lam_ep_scale = 0.15`.
- Why: stated in `config.py` lines 94 to 97. Rely more on observed rewards where the bootstrap value is uncertain.
- Notes: The disagreement used is that of the same step whose action deviation is measured, that is the step being continued into.

### 26. A correction that uses the critic's own estimate of the stored action

- What it does: Before a continuation is mixed in, it is shifted by the difference between the target state value and the target critic's value of the action actually taken, which removes part of the luck of that particular action. The shifted value is not allowed to leave the interval between the raw continuation and the bootstrap value.
- How: `q_mean` is the mean of the two target critics at the stored action. `v_mean = v_targ + 0.5 × v_ep` (the twin mean at the policy action). `excess = 0.5 × max(q_ep - v_ep, 0)`. `w_cv = s_base^2 / (s_base^2 + 4 × excess^2)`. `delta_cv = w_cv × (v_mean - q_mean)`. In the backward pass, `g_next_eff = clamp(G[k+1] + delta_cv[k+1], min(G[k+1], v_next[k]), max(G[k+1], v_next[k]))`.
- Where: lines 811 to 821, and `compute_td_lambda_targets` in `src/clean_rl/buffer.py` lines 389 to 394.
- Setting: `use_hop_cv_gae = True`, `gae_cv_kappa = 4.0`.
- Why: stated in `config.py` lines 92 to 93. A variance reduction term, weighted down where the critic is less sure about the stored action than about the policy action.
- Notes: This costs one more target critic pass over all 4,096 chunk states per update. The correction can only pull the continuation towards the bootstrap value, never past it and never away from it.

### 27. Special continuation rule inside a run of probe steps

- What it does: Between two consecutive probe steps, the normal weight (which would be 0) is replaced by an asymmetric rule. Good news passes through only after it exceeds a margin and at most at 88 percent. Bad news passes through at 50 percent.
- How: For step k with `probe[k]` and `probe[k+1]` and neither in warm-up: `diff = G[k+1] - v_next[k]`. `eta = v_ep_next[k] + 0.05 × s_base`. `psi_pos = min(0.88 × max(diff, 0), max(diff - eta, 0))`. `psi_neg = 0.5 × min(g_next_eff - v_next[k], 0)`. Continuation value `= v_next[k] + not_done × (psi_pos + psi_neg)`.
- Where: lines 893 to 909, `src/clean_rl/buffer.py` lines 396 to 415.
- Setting: `use_asym_probe_trace = True`, `probe_trace_lam = 0.88`, `probe_trace_margin = 0.05`, `probe_lam_neg = 0.5`.
- Why: stated in `config.py` lines 69 to 71 and 128. A probe that finds something better should be credited, but small apparent gains inside the critics' disagreement are ignored. The downward part was added in version 9 so that a bad probe also lowers the estimate.
- Notes: The step that enters a probe run from normal control still gets a hard cut, so nothing learned inside the run propagates back to the state before the probe through the multi-step sum. It can only propagate through the bootstrap value. The upward part uses the raw continuation and the downward part uses the corrected continuation of entry 26.

### 28. The backward pass that builds the multi-step target

- What it does: Builds a target for every position of every chunk in one pass from the last position to the first.
- How: Last position: `G = r + 0.99 × (1 - term) × v_next`. Earlier positions: `step_c = not_done[k] × c[k+1]`, `cont = (1 - step_c) × v_next[k] + step_c × g_next_eff`, replaced by the probe rule where it applies, then `G[k] = r[k] + 0.99 × (1 - term[k]) × cont`.
- Where: `compute_td_lambda_targets`, `src/clean_rl/buffer.py` lines 361 to 419. Called at lines 897 to 909.
- Setting: `credit_mode = "td_lambda"`, `gamma = 0.99`. The function is compiled with `torch.compile` because `use_torch_compile = True` (lines 484 to 492).
- Why: inferred. A mixture of all look-ahead lengths whose mixing weight is decided per step.
- Notes: There is no importance weight on the first action of a row, which is correct for a target of the value of the stored action. The value bootstrapped is always the pessimistic state value of entry 22.

### 29. One-step target for the uniform half

- What it does: Rows drawn uniformly from the whole buffer get `reward + 0.99 × (1 - term) × value of the true next observation`.
- How: as stated, with the value from entry 22.
- Where: lines 694 to 703, 804 to 807.
- Setting: fixed in code.
- Why: stated in `config.py` line 178. Old data is too far from the current policy for multi-step sums, and uniform replay protects against forgetting.

### 30. The effective horizon diagnostic

- What it does: Reports how many steps of real reward the targets contain on average.
- How: In the backward pass `eff_h[k] = 1 + step_c × eff_h[k+1]`. The logged value is the batch mean with every uniform row counted as 1, accumulated over all critic steps and reset at each evaluation.
- Where: `src/clean_rl/buffer.py` line 417, trainer lines 1013, 1022 to 1023, 1478 to 1479, 1746 to 1749.
- Setting: fixed in code.
- Why: inferred. Monitoring only. It does not affect learning.
- Notes: Because half the rows count as 1, a logged value of 10 means about 19 for the recent half. The sum is not discounted.

### 31. The critic loss and step

- What it does: Fits both critics to the target by cross-entropy between the predicted bin distribution and the target spread over its two neighbouring bins.
- How: The target is clamped to the representable range, located between two neighbouring bins, and split between them in proportion to its distance from each in value units (`sparse_symexp_targets`, `src/clean_rl/networks.py` lines 64 to 73). Loss per critic is the batch mean of `logsumexp(logits) - (1 - w) × logit_low - w × logit_high`. The two critics' losses are summed with weight 1 each. Gradient norm is clipped at 10. After the step, each hidden weight row is rescaled if its norm exceeds its cap, which is `max(2 × its norm at initialisation, 0.2)`. Output heads and normalisation layers are not capped.
- Where: `_critic_step_from_targets`, lines 589 to 615. Caps built at lines 266 to 270.
- Setting: `use_sparse_symexp_ce = True`, `max_grad_norm = 10.0`, `use_simbav2_proj = True`, `proj_mode = "bounded"`, `bounded_proj_min_cap = 0.2`, `ablate_single_critic = False`.
- Why: stated in `config.py` line 86 (the two-column form avoids writing a full 201-bin target). The cap is inferred to keep the networks trainable over long runs.
- Notes: The critic input state is detached, so this loss trains only the critic. Both critics receive the same batch and the same target. They differ only by initialisation.

### 32. Target critic update rate

- What it does: The target critic moves 0.5 percent of the way to the critic after every critic step.
- How: `critic_targ = critic_targ + 0.005 × (critic - critic_targ)`, executed inside `_critic_step_from_targets`.
- Where: lines 613 to 614.
- Setting: `tau = 0.005`.
- Why: inferred. Standard slow target.
- Notes: With four critic steps per update this is applied four times, about 2 percent per actor update and about 0.25 percent per environment step.

### 33. Ratio of critic steps to actor steps, and of updates to data

- What it does: Fixes how much learning happens per environment step.
- How: After every 128 environment steps (4 steps of 32 environments), 16 updates run. Each update has 4 critic steps, 1 encoder and world model step, 1 actor step and 1 entropy coefficient step. That is 0.5 critic steps and 0.125 steps of everything else per environment step.
- Where: lines 142, 1019 to 1025, 1078, 2481 to 2490.
- Setting: `critic_updates_per_actor = 4`, `update_every_env_steps = 128`, `iters_per_update = 16`.
- Why: stated in `config.py` lines 173 to 175.
- Notes: The first three critic steps of an update use only the cached encodings. The world model is trained on the batch of the fourth critic step only, so it sees one quarter of the rows the critic sees.

### 34. The update runs as a recorded graph on the graphics card

- What it does: After three ordinary runs, one update is recorded as a `torch.cuda.CUDAGraph` and from then on replayed without running Python.
- How: Anything that changes between updates (buffer length, window bounds, tile counts) is held in scalar tensors on the graphics card and refreshed by `sync_block_scalars` before each group of 16 updates. Every 8 replays the stream is synchronised.
- Where: lines 442 to 452, 504 to 523, 1502 to 1541.
- Setting: `use_cuda_graph = True`, `use_torch_compile = True`, `mps_yield_every_replays = 8`.
- Why: stated in the file docstring. Throughput.
- Notes: Every Python branch and every plain number is frozen at recording time. Within one group of 16 updates the buffer does not grow, so all 16 sample from the same window. A check for not-a-number values in the diagnostics only increments a counter (`nan_count`) and does not stop or repair the run.

### 35. Data slice for the world model

- What it does: For the rows of the final critic batch, reads the 16-step history, the 3 following actions, rewards, termination flags and next observations.
- How: `extract_world_model_fast` (`src/clean_rl/buffer.py` lines 231 to 255). `valid_phys` is 1 for future steps that lie inside the same episode and inside the stored data. Out-of-range steps are zero filled.
- Where: lines 1038 to 1042.
- Setting: `phys_horizon = 3`, `history_len = 16`.
- Why: inferred.

### 36. Online latent from live statistics, target latents from target statistics

- What it does: The online encoder computes the starting latent `z_0_on` from inputs normalised with the live statistics. The target encoder computes the latents of the three future steps from inputs normalised with the target statistics, and these are the prediction targets.
- How: `z_0_on = encoder(u_0_on, history)`. `z_fut_targ = enc_targ(u_fut_tg, history shifted by 1, 2, 3 steps)`, with no gradient.
- Where: lines 1044 to 1061, 1088 to 1089.
- Setting: `use_ema_target_rms = True`.
- Why: inferred. The slowly moving target prevents the latent from collapsing and keeps the target steady.
- Notes: The online encoder is the only place that reads live-normalised inputs, and its output is used only for the world model losses. Critic, actor and acting all use `enc_targ`.

### 37. Three-step latent rollout with two dynamics models

- What it does: Starting from `z_0_on`, both members of the dynamics ensemble predict the next latent, the reward distribution and a continuation signal for the three stored actions, each feeding on its own previous prediction.
- How: `step_physics` adds a predicted change to each of the two latent parts and rescales each part back to its fixed length (`src/clean_rl/networks.py` lines 367 to 375). Gradients flow through all three steps and into the encoder.
- Where: lines 1101 to 1116.
- Setting: `phys_horizon = 3`, `ensemble_size = 2`.
- Why: inferred. Multi-step consistency.
- Notes: The two members get the same data and the same targets. They differ only by initialisation.

### 38. Masks and step weights of the world model losses

- What it does: Decides which predicted steps count and how much.
- How: `alive` is the running product of `1 - term` over earlier future steps. `mask = valid_phys × alive` is used for reward and continuation. `nt = mask × (1 - term at that step)` is used for the latent and reconstruction losses, so the observation after a true termination is not a target. Step k has weight `0.9^k`, that is 1, 0.9, 0.81, and each loss is divided by their sum 2.71. Each step's loss is a masked mean.
- Where: lines 477 to 478, 1118 to 1129.
- Setting: fixed in code.
- Why: inferred. Later steps are less reliable.

### 39. Latent prediction loss

- What it does: Mean squared error between each predicted latent and the target encoder's latent of the true future step.
- How: mean over the 128 latent dimensions, masked mean over rows, averaged over the two ensemble members, weighted by step. Weight in the total: `1.5 / 2.71 = 0.554`.
- Where: lines 1148 to 1149, 1190.
- Setting: weight 1.5 fixed in code.
- Why: inferred. This is the loss that shapes the representation without reconstructing every input detail.
- Notes: The target has no gradient. There is no separate predictor head between the dynamics output and the target latent.

### 40. Observation reconstruction loss

- What it does: A small decoder (`kin_decoder`) must reproduce the normalised observation and the normalised observation difference from the latent, both for the starting latent and for the three predicted latents.
- How: smooth absolute error (quadratic below 1, linear above). Starting step weighted 0.2, future steps weighted by `0.9^k` and masked with `nt`. Weight in the total: `1.8 / (0.2 + 2.71) = 0.619`.
- Where: lines 1092 to 1099, 1152 to 1157, 1189.
- Setting: `kin_cur_weight = 0.2`. Weight 1.8 fixed in code.
- Why: stated in `config.py` line 76 (a low weight on the current step so the latent is pushed to predict, not to copy a noisy current difference).
- Notes: The reconstruction targets are normalised with the live statistics, not the target statistics. The condition at line 1092 selects target statistics only when `use_pure_latent_mve` is False, and it is True in `v10_unified`. So the latent prediction target and the reconstruction target of the same future step are expressed in two slightly different normalisations.

### 41. Reward prediction loss

- What it does: Cross-entropy between each predicted reward distribution and the stored reward spread over its two neighbouring bins.
- How: same bin layout as the value, no smoothing, masked with `mask`, step weighted. Weight in the total: `1.0 / 2.71 = 0.369`.
- Where: lines 1131 to 1134, 1191.
- Setting: weight 1.0 fixed in code.
- Why: inferred. The reward head is needed by the model rollout in the actor objective.

### 42. Continuation prediction loss

- What it does: Binary cross-entropy between the predicted continuation signal and `1 - term`.
- How: masked with `mask`, step weighted. Weight in the total: `0.5 / 2.71 = 0.185`. The head's bias starts at 3.0, so the initial predicted probability of continuing is about 0.95.
- Where: lines 1143 to 1146, 1192. Initial bias at `src/clean_rl/networks.py` line 247.
- Setting: weight 0.5 fixed in code.
- Why: inferred.
- Notes: No class weighting, although terminations are rare.

### 43. Latent state value read-out

- What it does: A twin value head inside the world model (`v_ctrl_batched`) learns the target state value of entry 22 as a function of the latent alone. It supplies the end value of the model rollout in the actor objective.
- How: cross-entropy as in entry 31, both heads against the same target `v_pi_0`. Input is `z_0_targ`, the target encoder's latent, which carries no gradient, so this loss trains only the head. Weight 0.5.
- Where: lines 1069 to 1075, 1159 to 1171, 1193.
- Setting: weight 0.5 fixed in code.
- Why: stated in the class docstring of `CausalWorldModel` ("zero gradient into z").
- Notes: The head is trained on real latents from the target encoder but is later applied to latents predicted by the dynamics model.

### 44. Latent copy of the policy

- What it does: A small network (`pi_lat`) learns to output the averaged actor's mean action from the latent alone. The model rollout in the actor objective uses it to choose actions at imagined steps without decoding an observation.
- How: mean squared error between `tanh(pi_lat(z_0_targ))` and `tanh(mu)` of `actor_ema`. Weight 1.0. Input has no gradient.
- Where: lines 1063, 1172 to 1176, 1194.
- Setting: `use_pure_latent_mve = True`. Weight 1.0 fixed in code.
- Why: stated in `config.py` line 55 (avoids feeding decoded, possibly unrealistic observations to the actor inside the rollout).

### 45. Novelty predictor

- What it does: A predictor network is trained to match a fixed random network on the current normalised observation and difference. Its remaining error is the novelty signal that collection uses.
- How: `rnd_loss` is the batch mean of the mean squared difference over 64 outputs. Input is `kin_0_tgt`, 2 × observation size, live-normalised. Weight 0.5. The predictor's parameters are in the encoder optimiser's head group, so they share its step and its gradient clip.
- Where: line 262, 297 to 298, 1177 to 1181, 1195. Class at `src/clean_rl/networks.py` lines 122 to 153.
- Setting: `use_rnd_frontier = True`. Hidden size 256 and output size 64 fixed in code.
- Why: stated in `config.py` line 39.
- Notes: The predictor does not use the encoder, so this loss does not shape the representation. It does share the gradient norm budget of entry 47. Its input uses live statistics, so the novelty of an unchanged state shifts slightly as the statistics move.

### 46. Tether between the online latent and the target latent

- What it does: Penalises the distance between the online encoder's latent and the target encoder's latent of the same current state.
- How: `0.25 × mean squared error(z_0_on, z_0_targ)`, mean over batch and over the 128 dimensions.
- Where: lines 1182 to 1186, 1196.
- Setting: `z0_tether_coef = 0.25`.
- Why: stated in `config.py` line 119 (a step-zero anchor that costs no extra forward pass).
- Notes: The two latents are computed with different normalisation statistics (live versus target), so part of this penalty makes the online encoder undo the difference between the two sets of statistics.

### 47. The summed encoder loss and its step

- What it does: Adds the eight terms and takes one optimiser step for the encoder, the dynamics model, the heads and the novelty predictor.
- How: `total = 0.619 × reconstruction + 0.554 × latent + 0.369 × reward + 0.185 × continuation + 0.5 × latent value + 1.0 × latent policy + 0.5 × novelty + 0.25 × tether` (the first four written here after division by their step-weight sums). Gradient norm over all these parameters is clipped at 10. After the step, hidden weight rows of the encoder are capped as in entry 31.
- Where: lines 1188 to 1203. Caps built at lines 276 to 280 and `src/clean_rl/networks.py` lines 635 to 669.
- Setting: `max_grad_norm = 10.0`, `use_enc_proj = True`.
- Why: weights are not explained in the code.
- Notes: The critic loss and the actor loss contribute nothing to the encoder. The representation is shaped only by prediction of the next latent, the observation, the reward and the continuation.

### 48. Target encoder and target statistics follow at a rate tied to the actor

- What it does: After each actor step, the target encoder and the target copy of the normalisation statistics move a small fraction towards the online encoder and the live statistics. The fraction is not constant. It is 0.75 times the current averaging weight of the actor optimiser, and never more than 0.003.
- How: `tau_perc = min((perc_tau / actor_ema_tau) × c_t, perc_tau) = min(0.75 × c_t, 0.003)`, where `c_t` is the weight with which the actor optimiser currently folds new iterates into its averaged actor. The same fraction is applied to the statistics.
- Where: lines 436 to 440, 1453 to 1466. The fixed-rate alternative is at lines 1204 to 1212.
- Setting: `perc_tau = 0.003`, `actor_ema_tau = 0.004`, `use_ns_sf = True`, `ablate_no_perc_cocool = False`, `ns_sf_c_min = 0.0`.
- Why: stated in `config.py` line 118 (critic target fastest at 0.005, then actor at 0.004, then perception at 0.003, which becomes 0.75 × `c_t`).
- Notes: `c_t` starts at 1 and is designed to fall towards 0 when the actor optimiser judges the problem stationary (`ns_sf_c_min = 0.0`, see `src/clean_rl/optimizers.py` lines 145 to 151 and 480). When that happens the target encoder and the target statistics stop moving. Because the critic input, the actor input and the acting policy all read the target encoder, the whole control stack then sees a frozen representation even though the online encoder keeps training. This applies once per update, not once per critic step.

### 49. Quantities prepared here for the actor step

- What it does: Before the actor loss begins, the code prepares the predictions of the critic on the batch before its update (`q_on_pre`, `q_on_mean_pre`), a mask of recent rows that are neither warm-up nor probe (`is_clean_rec_0`), and the averaged actor's mean action (`a_det_ema_0`).
- How: plain reads and decodes with no gradient.
- Where: lines 1063 to 1068, 1079 to 1084.
- Setting: fixed in code.
- Why: used by the actor part.

### 50. Saving and restoring this part's state

- What it does: A checkpoint stores both the live statistics (mean, variance, count) and the target statistics, the three scale averages of entry 12 and their decay, all networks and optimisers. On resume the snapshot copies are refreshed.
- How: see lines 1674 to 1714 and 2304 to 2361.
- Where: as given.
- Setting: `auto_resume_ckpt = True`, `save_checkpoints = True`.
- Why: inferred. Runs must survive being stopped.
- Notes: After a resume no updates run until the buffer again holds at least `max(21, 4000 / 32) = 125` steps per environment (line 2397), because the buffer itself is not saved. Targets right after a resume are therefore built from a nearly empty buffer with networks that were trained on a full one.

### Present in the code but off in version 10

- `credit_mode = "td1"`: one-step targets for the whole batch (lines 618 to 638).
- `credit_mode = "pol_follow"` with `collection_mode = "block_mixed"`: sums along freshly collected on-policy blocks from a precomputed table (lines 640 to 670, `build_policy_follow_block_cache`).
- `credit_mode = "td_retrace"`: the same backward pass written around the value of the stored action (`compute_td_retrace_targets`, lines 824 to 832 and 941 to 945).
- `retrace_c_mode = "pol_only"`: continue only through fresh on-policy steps (line 863).
- `retrace_c_mode = "exact_is"`: continuation weight from the true probability ratio of the stored action, using `beh_logp` (lines 865 to 872).
- Fresh on-policy steps with weight `retrace_onpol_lam = 1.0`: only in `block_mixed` collection (lines 857 to 861).
- Fixed ceiling `retrace_expl_lam = 0.92`: used only when `use_adaptive_lam` is False (line 888).
- `retrace_excess_mode = False`: decay on the full deviation with no free threshold (line 881).
- `use_v_targ_stoch = False`: target value at the mean action only (lines 539 to 546).
- `v_targ_samples = 1` or `4`: one noisy action, or two mirrored pairs (lines 547 to 554, 568 to 585).
- `use_ema_target_rms = False`: target statistics copied from live statistics at every environment step, no outlier clipping (lines 184, 192).
- `use_sparse_symexp_ce = False` or `val_smooth_eps > 0`: dense 201-bin targets with optional smoothing to neighbouring bins (lines 597 to 602, 1135 to 1141).
- `proj_mode = "unit"`: every hidden weight row rescaled to length 1 after each step, weight decay 0 (lines 281 to 286, 611 to 612).
- `use_simbav2_proj = False`: no caps, weight decay 0.0001 (line 309).
- `opt_mode` other than `laprop` or `laprop_sf`: `AdamW` for all three optimisers (lines 373 to 383).
- `use_enc_proj = False`: no caps on encoder weights, encoder weight decay 0.0001 (line 311).
- `perc_tau = 0`: the target encoder uses `tau = 0.005` (line 436).
- `ablate_no_perc_cocool = True` or an actor optimiser without averaging: target encoder follows at the fixed rate 0.003 right after the encoder step (lines 1204 to 1212).
- `z0_tether_coef = 0`: no tether (line 1184).
- `use_pure_latent_mve = False`: no latent copy of the policy, legacy separate value heads, and reconstruction targets in target statistics (lines 1092 to 1096, 1166 to 1171).
- `use_rnd_frontier = False`: no novelty networks (line 262).
- `init_val_bias_gaussian = False`: zero initial head bias (line 247).
- `seq_batch_chunks = 0`: chunk count derived as a quarter of the recent half (lines 465 to 468).
- `seq_include_newest = False`: uniform chunk starts that stop `retrace_horizon` steps before the newest step, and a longer warm-up (lines 520 to 521, 732 to 739, 991 to 996, 2429 to 2434).
- Tiling fallback with random positions when the tile width is not a multiple of the rows per chunk (lines 982 to 990).
- `use_asym_probe_trace = False`, `probe_lam_neg = 0`, `use_hop_cv_gae = False`, `use_adaptive_lam = False`: each removes the matching entry above (lines 910 to 940).
- `ablate_no_probe_cut = True`: probe steps no longer cut the sum (line 862).
- `ablate_single_critic = True`: the second critic is a copy of the first, so the minimum does nothing (`src/clean_rl/networks.py` lines 427, 431).
- `use_gpu_window_cache = False`, or a cache that does not fit: history windows built by index arithmetic (`src/clean_rl/buffer.py` lines 175 to 207).
- `use_bf16_amp = False`, `use_cuda_graph = False`, `use_torch_compile = False`: plain 32-bit, ordinary execution.
- `mve_on_centerline = True` and `use_mve_rollout = False`: belong to the actor objective (lines 1225 to 1269).
- `enc_snap`, `actor_snap` and `refresh_snapshot`: only read in `block_mixed` collection.
- `expl_optimism_beta = 0.0`: not read anywhere in this part.

### Things that look wrong or risky

- The target encoder and target statistics can stop moving (entry 48). Their rate is `min(0.75 × c_t, 0.003)` and `c_t` is allowed to fall to 0. The critic, the actor and the acting policy all read the target encoder. If the actor optimiser's weight collapses on a task that is still improving, the representation the controller sees can no longer follow. This is a candidate cause for tasks that slow down. Inferred from the code, not measured here.
- Two normalisations are mixed inside the world model (entries 36, 40, 46). The online encoder input, the reconstruction targets and the novelty input use live statistics. The latent targets and the tether target use target statistics. Once the target statistics lag, the tether partly trains the online encoder to cancel that lag.
- The model rollout is not part of the critic target. Names such as `use_mve_rollout` suggest value expansion for the critic. In `v10_unified` it changes only the actor objective.
- The target has no entropy term while the actor is trained with one (entry 22). This is a choice, not an error, but the critic's value is not the value of the objective the actor optimises.
- The action deviation mixes squashed actions with an unsquashed standard deviation (entry 24).
- At most two time-limit ends per chunk are bootstrapped correctly (entry 20).
- `retrace_onpol_lam` and `retrace_expl_lam` are set in the preset but have no effect (entry 24). An ablation that changes only one of them would change nothing.
- The return scale used inside the critic target comes from the actor objective of the previous batch (entry 12), which couples the critic target to the actor. With a floor of only 0.02, at the start of a sparse-reward task almost any critic disagreement gives the maximum ceiling of entry 25 and the largest probe margin relative to signal.
- The world model gets one step per four critic steps, on one quarter of the rows (entry 33), at 0.125 steps per environment step.
- All four critic steps of an update use targets computed before the first of them (entry 16).
- Rows of a critic batch are highly correlated: 512 recent rows come from only 64 trajectories (entry 18).
- Live statistics never forget (entry 4), and reset observations are counted while final observations of finished episodes are not.
- The effective horizon that is logged is diluted by the uniform half (entry 30).
- A not-a-number in the diagnostics is only counted (entry 34).
- Comments that disagree with the preset: `config.py` line 60 says four target samples (the preset uses two), `config.py` line 90 quotes a mean remaining look-ahead of 48.5 steps, which does not hold for the newest tile where it is 1 to 32 steps, and the variable `seq_ptr_ge16_gpu` tests for 32 steps.

---

## Part 3. The actor update, the entropy coefficient, the update schedule and all optimizers

Each call of `run_single_update_body` in `src/clean_rl/trainer.py` does four critic steps, one encoder and world model step, one actor step and one entropy coefficient step, in that order. The actor step samples one random action and one noise-free action per state, scores them with the critic and (for the random action only) with a three step rollout of the learned model, divides the score by a running scale, and subtracts an entropy term, a penalty for moving away from the averaged actor, and a pull toward stored actions that turned out better than expected. The actor is trained by `CapturableDiscountedSFLaPropW` in `src/clean_rl/optimizers.py`, which keeps three copies of the actor weights: a fast copy `z` that receives the raw steps, an averaged copy `x` that is the network `actor_ema` (used for value targets and for evaluation), and the point `y` that is the live network `actor` (used for gradients and for collecting data). How fast `x` follows `z` is the averaging weight `c_t`. It starts near 1, settles toward `actor_ema_tau` = 0.004, and then keeps shrinking toward zero unless a gate computed in the trainer says that learning is in a changing phase. The critic and the encoder use the simpler `CapturableLaPropW`. All numbers below are the values in `v10_unified` (resolved with `build_config`, identical for `walker2d_posonly` and `mw_peg_insert`).

### 1. Critic and encoder weights are frozen during the actor step, but gradients still pass through them
- What it does: Before the actor loss is built, every encoder and critic parameter is told not to collect gradients. The gradient still flows through those networks to the action, so only the actor receives an update.
- How: `for p in frozen_for_actor: p.requires_grad_(False)` before, and `requires_grad_(True)` after. `frozen_for_actor` is all encoder parameters plus all critic parameters.
- Where: trainer.py 302, 1215-1216, 1448-1449.
- Setting: fixed in code.
- Why: inferred. Saves the cost of computing and storing gradients that would be thrown away, and guarantees the actor loss cannot change the critic or the model.

### 2. The state fed to the actor comes from the slowly moving encoder copy and carries no gradient
- What it does: The actor is evaluated on `s_0_ctrl`, the control state produced by the target encoder `enc_targ` with target normalisation statistics, computed without gradients.
- How: `s_0_ctrl` is built inside `torch.no_grad()` earlier in the update and reused for the last critic step, the actor step and the value targets.
- Where: trainer.py 1027-1036 (creation), 1219 (use).
- Setting: fixed in code.
- Why: stated in a code comment at line 1077 ("stationary s_0_ctrl -> 0 grad into encoder"). The actor always sees the same slowly changing input representation that evaluation uses.

### 3. Two actions per state: one random sample and one noise-free action
- What it does: `actor.sample_with_centerline` returns a random action `pi_stoch`, the noise-free action `pi_det`, the log probability averaged over action dimensions `mean_lp`, the log standard deviation `lstd`, and the mean before squashing `mu_pi`.
- How: `u = mean + eps * std`, `pi_stoch = tanh(u)`, `pi_det = tanh(mean)`. `mean_lp` is the mean over action dimensions of `-0.5*(eps^2 + 2*log_std + log(2*pi)) - 2*(log 2 - u - softplus(-2u))`. The second part is the exact correction for the `tanh` squashing written in a form that does not overflow. The log standard deviation is clamped to [-5.0, 1.5] inside the actor.
- Where: networks.py 490-509, trainer.py 1219.
- Setting: `log_std_min` = -5.0, `log_std_max` = 1.5.
- Why: inferred. The noise-free action gives a gradient for the mean without sampling noise. The random action gives the gradient for the spread.
- Notes: `mean_lp` is an average over action dimensions, not a sum. Every entropy quantity below is therefore "per action dimension".

### 4. Critic score used by the actor: mostly the lower of the two critics
- What it does: Both actions are scored in one critic call on a doubled batch. The actor uses `q_actor`, a blend that leans on the lower critic.
- How: `q_actor = 0.75 * min(q1, q2) + 0.25 * 0.5 * (q1 + q2)`, where `q1`, `q2` are the expected values of the two critics' categorical outputs. The same call returns `ens_var = ((q1 - q2) / max(s_base, 0.05))^2`, the squared critic disagreement in units of the running value scale.
- Where: networks.py 433-456, trainer.py 1220-1223.
- Setting: weights 0.75 and 0.25 fixed in code. `ablate_single_critic` = False.
- Why: inferred. A softer form of the usual "take the minimum of two critics" rule that limits over-estimation while keeping some gradient from both critics.

### 5. Second value path: three step rollout of the learned model, for the random action only
- What it does: For `pi_stoch` only, `eval_mve_rollout` pushes the action through the online encoder's physics model for three steps and returns a model-based value `q_phys_st` and an uncertainty `var_phys_st`. The gradient with respect to the action flows through the model's predicted latent states, rewards, continuation probabilities and latent value head.
- How: Start from the target encoder's latent `z_0_targ`, copied to each of the 2 model ensemble members. Step 1 uses the actor's action. Steps 2 and 3 use `encoder.predict_pi_lat_action`, a small policy head inside the model that is trained elsewhere to imitate the averaged actor. The latent passed to steps 2 and 3 has its gradient multiplied by 0.85 (`scale_grad`). Returns after 1, 2 and 3 steps, each closed with the model's latent value head and discounted by 0.99 times the predicted continuation probability, are blended `0.35*g1 + 0.35*g2 + 0.30*g3`. Across the 2 ensemble members the result is `0.75*min + 0.25*mean`. The uncertainty is the squared ensemble difference of the return in scale units, plus the squared discounted difference of the two latent value heads in scale units, plus the variance of the predicted latents across ensemble members.
- Where: networks.py 512-601, trainer.py 1247-1259.
- Setting: `use_mve_rollout` = True, `mve_on_centerline` = False, `phys_horizon` = 3, `use_pure_latent_mve` = True, `ensemble_size` = 2, `gamma` = 0.99. Blend weights and the 0.85 gradient factor fixed in code.
- Why: inferred. The model gives an action gradient that does not depend on the critic's local slope, which helps when the critic is flat or wrong near the current action.
- Notes: The noise-free action gets no model rollout, so one quarter of the objective (entry 7) uses the critic alone. The rollout uses the online `encoder`, not the target encoder, although it starts from the target encoder's latent. The argument `a_prev1_0` is passed but unused when `use_pure_latent_mve` is True.

### 6. Mixing the two value paths by their uncertainties, with a cap
- What it does: The critic value and the model value of the random action are averaged with a weight that favours whichever is less uncertain. The model can never get more than 65 percent.
- How: `sig_q = ens_var + 2e-4`, `sig_p = var_phys + 2e-4`, `lam = min(sig_q / (sig_q + sig_p), 0.65)`, `j_stoch = (1 - lam) * q_dir_stoch + lam * q_phys_st`. `lam` is computed without gradient.
- Where: trainer.py 1260-1266.
- Setting: `mve_lam_max` = 0.65. The 2e-4 floors are fixed in code.
- Why: inferred. Inverse-variance weighting. The 2e-4 floors make the weight one half when both uncertainties are tiny.
- Notes: `s_base`, the scale used inside both uncertainties, is computed at the top of the update from the running scales before this update refreshes them (trainer.py 673-674).

### 7. `j_combined`: three quarters random action, one quarter noise-free action
- What it does: The final value objective per state is a fixed blend of the random action's score and the noise-free action's score.
- How: `j_combined = 0.75 * j_stoch + 0.25 * j_det`, where `j_det` is the critic's `q_actor` at `pi_det`.
- Where: trainer.py 1271-1272.
- Setting: `det_centerline_weight` = 0.25.
- Why: inferred. The noise-free part gives a low-noise gradient for the mean action.

### 8. Running scale `denom` that the value objective is divided by
- What it does: The value objective is divided by a robust running estimate of how widely `j_combined` spreads over the batch, so the size of the actor gradient does not depend on the reward scale of the task.
- How: Per update, from the detached `j_combined` of 1024 samples: `b_p95` = value at sorted position 971 minus value at sorted position 51 (the 95th minus the 5th percentile), `b_mad` = 2 * 1.4826 * median absolute deviation from the median. Both are smoothed with an exponential moving average of decay 0.99. Then `s_raw_a = min(perc_scale_ema, 3 * mad_2std_ema)` and `denom = sqrt(s_raw_a^2 + 0.02^2)`.
- Where: trainer.py 408-415, 1274-1294. `NORMAL_MAD_TO_STD` = 1.4826 at line 50.
- Setting: `scale_floor` = 0.02. Decay 0.99 and the factor 3 fixed in code.
- Why: stated in config.py line 154 for the floor ("0.02 in v4 unblocks tiny-reward takeoff"). The minimum of two spread measures is inferred to protect against a few extreme values inflating the percentile range.
- Notes: The decay tensor `ema_decay_gpu` starts at 0.0 and is set to 0.99 at the end of the first update, so the first update copies the first batch's spread directly instead of averaging with the initial value 1.0. The same block also maintains `gae_res_std_ema`, a robust standard deviation of `G_tgt - q_on_mean_pre` (return target minus mean critic prediction) on the recent half of the batch, used in entry 12.

### 9. Centring of `j_combined` in the loss has no effect on learning
- What it does: The loss subtracts the batch mean of `j_combined` before dividing by `denom`.
- How: `(j_combined - j_combined.detach().mean()) / denom`.
- Where: trainer.py 1433.
- Setting: fixed in code.
- Why: inferred. It keeps the printed loss value near zero.
- Notes: The subtracted mean is detached, so it is a constant and contributes exactly zero gradient. It is not a baseline in any working sense.

### 10. Entropy term with a per-dimension coefficient
- What it does: The loss rewards a wider action distribution, weighted by `alpha`.
- How: The actor maximises `... - alpha * mean_lp`, where `alpha = exp(log_alpha)` is detached and is the value before this update's coefficient step.
- Where: trainer.py 1296, 1434.
- Setting: `init_alpha` = 0.015.
- Why: inferred. Standard maximum entropy actor objective.
- Notes: The value term is divided by `denom` but the entropy term is not, so `alpha` is expressed relative to the normalised value scale. An `alpha` of 0.015 means one unit of per-dimension log probability is worth 1.5 percent of the batch value spread.

### 11. Distance to the averaged actor, `prox_drift`
- What it does: Measures per state how far the live actor's noise-free action is from the averaged actor's noise-free action.
- How: `prox_drift = mean over action dimensions of (pi_det - a_det_ema_0)^2`, with `a_det_ema_0 = tanh(mu_ema_0)` computed without gradient from `actor_ema` on the same states earlier in the update.
- Where: trainer.py 1063, 1297.
- Setting: fixed in code.
- Why: stated in config.py line 66 ("proximal anchor ... against cliff jumps").

### 12. Weight `w_gae` for recent stored actions whose return beat the policy's expected value
- What it does: For samples in the recent half of the batch that were collected without warm-up noise or probe actions, it gives a weight between 0 and 1 that grows with how much the return target exceeds the value the current policy expects, and shrinks when the stored action is far from the averaged actor's action.
- How: `std_ema_0 = clamp(exp(lstd_ema_0), 0.2, 0.85)`. `rms_dev_0 = sqrt(mean(((a_0 - a_det_ema_0) / std_ema_0)^2) + 1e-8)`. `rho_gae_0 = is_clean_rec_0 * exp(-0.6 * relu(rms_dev_0 - 1.25))`. Baseline `q_pi_base_gae = max(v_pi_0 + 0.5 * v_ep_0, q_actor at pi_det)`, where `v_pi_0` is the target value and `v_ep_0` the absolute difference of the two target critics. `adv_gae = G_tgt - q_pi_base_gae`. Threshold `eta_gae = max(2.0 * gae_res_std_ema, 0.07 * denom)`. Scale `s_gae = max(2 * gae_res_std_ema, 0.20 * denom, 0.02)`. `w_gae = rho_gae_0 * tanh(relu(adv_gae - eta_gae) / s_gae)`.
- Where: trainer.py 1299, 1322-1342.
- Setting: `gae_qprop_coef` = 0.18 (switches the branch on), `gae_act_kappa` = 0.6, `gae_act_excess_thr` = 1.25, `gae_res_sigma_gate` = 2.0, `gae_denom_gate` = 0.07, `gae_scale_denom_frac` = 0.2, `min_expl_std` = 0.06, `retrace_std_floor` = 0.2, `recent_batch_frac` = 0.5. The upper clamp 0.85 is fixed in code.
- Why: stated in config.py lines 98-103. The threshold of 2 residual standard deviations is said to reject 97.7 percent of noise, and the second floor in `denom` units keeps the weight alive when the residual spread is tiny.
- Notes: Despite the name `gae_qprop_coef`, nothing here is a control variate. The weight only selects and scales stored actions to imitate (entry 14). The baseline adds half the critic disagreement to the target value, which makes it harder for a stored action to count as better.

### 13. Weight `w_agpi` for any stored action that several critics agree is better than the policy
- What it does: For every sample in the batch, it gives a weight between 0 and 1 when a deliberately low estimate of the stored action's value still exceeds the policy's value by a margin.
- How: `q_targ_pess = min(q1_targ, q2_targ) - 0.5 * |q1_targ - q2_targ|` from the target critic at the stored action. `q_buf_cons = min(q_on_pre, q_targ_pess)` where `q_on_pre` is the lower of the two online critics before the last critic step. For samples in the recent half or whose next step is terminal, also take the minimum with the return target `G_tgt`. `q_pi_base = max(v_pi_0, min(q1, q2) at pi_det)`. `w_agpi = clamp(((q_buf_ver - q_pi_base) / denom - 0.12) / 0.25, 0, 1)`.
- Where: trainer.py 1298, 1302-1320.
- Setting: `agpi_coef` = 0.3 (switches the branch on), `agpi_delta_gate` = 0.12, `agpi_ramp` = 0.25.
- Why: stated in config.py lines 72-74 ("4-critic + G_tgt verified ... pull"). The weight starts when the advantage exceeds 0.12 of the value spread and is full at 0.37.
- Notes: This costs one extra target critic forward pass per actor update. The ramp divisor is protected by `max(agpi_ramp, 1e-3)`.

### 14. Pull of the actor's mean toward the selected stored actions, in binary cross entropy form
- What it does: Adds a loss term that moves the actor's noise-free action toward the stored action, per sample, with strength set by the two weights above.
- How: Target `p_b_tgt = 0.5 * (clamp(a_0, -0.98, 0.98) + 1)`. `agpi_breg = binary_cross_entropy_with_logits(2 * mu_pi, p_b_tgt)` averaged over action dimensions. Coefficient per sample `breg_coef_vec = clamp(0.18 * w_gae + 0.3 * w_agpi, 0, 0.3)`. `agpi_term = breg_coef_vec * agpi_breg`.
- Where: trainer.py 1344-1356.
- Setting: `gae_qprop_coef` = 0.18, `agpi_coef` = 0.3. The clamp 0.98 and the cap (the larger of the two coefficients, 0.3) are fixed in code.
- Why: partly stated (config comments call it a "Bregman" pull on `mu_pi`), partly inferred. Because `sigmoid(2*mu) = (tanh(mu) + 1) / 2`, the gradient of this loss with respect to `mu_pi` is exactly `tanh(mu_pi) - a_0` per dimension. A plain squared error on `tanh(mu)` would have its gradient multiplied by `1 - tanh^2`, which vanishes when the action is near its limits. This form does not.
- Notes: The loss is not zero when the action matches the target (it equals the entropy of the target), so the logged loss value has an offset. Only the gradient matters.

### 15. The penalty toward the averaged actor is relaxed where the pull is active
- What it does: For samples with a positive pull weight the penalty of entry 11 is reduced, down to zero when the combined weight reaches 1, so the two terms do not fight.
- How: `w_relax = clamp(w_gae + w_agpi, 0, 1)`. `prox_base_vec = 0.03 * (1 - w_relax) * prox_drift`.
- Where: trainer.py 1350, 1357.
- Setting: `actor_prox_coef` = 0.03.
- Why: inferred from the code structure.

### 16. Fast and slow running averages of the critic's mean prediction
- What it does: Tracks whether the average predicted value is rising faster than usual, as evidence that learning has entered a new phase.
- How: Per actor update, `v_obs` = batch mean of the two critics' average prediction (before the last critic step). Fast average with rate 0.005 (`mu_vf_gpu`), slow average with rate 0.0002 (`mu_vs_gpu`). Their difference `dv_ns`. A slow average of that difference `dbar_v_gpu` (rate 0.0002) and a slow average of its squared deviation `var_dv_gpu` (rate 0.0002). On the first update the averages are set to the first observation and the difference statistics to zero.
- Where: trainer.py 1364-1386. State created at 420-429.
- Setting: `use_ns_sf` = True. Rates 0.005 and 0.0002 fixed in code (`bf_ns`, `bs_ns`).
- Why: stated in the optimizer docstring ("external Bellman ... non-stationarity gate").
- Notes: The same four statistics are also computed for the critic loss (`mu_lf_gpu`, `mu_ls_gpu`, `dbar_l_gpu`, `var_dl_gpu`, lines 1387-1398) but in version 10 they are never used, because the branch that reads them is off (see the final list). The slow rate 0.0002 corresponds to about 5,000 actor updates, which is 40,000 environment steps at the version 10 update ratio.

### 17. The value-rise signal, measured against its own usual level
- What it does: Turns the difference of the fast and slow averages into a score in standard deviations, counting only rises above the usual difference.
- How: `zv_pos = relu(dv_ns - dbar_v_gpu) / sqrt(var_dv_gpu + (0.025 * |mu_vs_gpu| + 0.10)^2)`.
- Where: trainer.py 1399-1402.
- Setting: `use_centered_live_ns_gate` = True. Constants 0.025 and 0.10 fixed in code.
- Why: stated in config.py line 135 and runner.py line 741 ("centered zv_pos (removing zl_pos)"). Subtracting `dbar_v_gpu` is inferred to stop a steady slow rise of the value from holding the gate open forever. The floor term prevents a division by a near-zero spread.

### 18. Threshold that rises the longer the actor has been cooling
- What it does: The score must exceed a threshold that grows slowly with `E_t`, the optimizer's count of how long cooling has run (entry 40).
- How: `z_gate = 1.8 + 0.25 * sqrt(log(1 + max(E_t, 0) / 2000))`. This is 1.8 right after a reset, about 2.0 at `E_t` = 2,000 and about 2.2 at `E_t` = 20,000. The gate value is `clamp((zv_pos - z_gate) / 1.2, 0, 1)`, so it is fully open at a score of `z_gate + 1.2`.
- Where: trainer.py 1403-1406.
- Setting: fixed in code.
- Why: inferred. The more updates have been examined, the more likely a large score appears by chance, so the bar is raised.

### 19. Live return check `live_ret_gate_gpu` multiplies the value-rise gate
- What it does: A number between 0 and 1 computed during data collection that falls to 0 when recent episode returns of the clean collecting workers are dropping. It multiplies the value-rise gate, so a rising critic is not treated as progress when real returns are falling.
- How: Each time one or more clean episodes finish in a collection step, their mean return `r_wave` updates a fast average (rate 0.25) and a slow average (rate 0.03) and a variance estimate (rate 0.03, with the surprise limited to 3 standard deviations plus `0.05 * |slow| + 0.10` after 5 such events). `z_dr = (fast - slow) / sqrt(c_delta * var + (0.04 * |slow| + 0.08)^2)`. The gate is `clamp(1 + (z_dr + 1.75) / 1.75, 0, 1)`: 1 when `z_dr` is above -1.75, falling to 0 at -3.5. It is held at 1 for the first 4 events. `rho_bell = live_ret_gate_gpu * clamp((zv_pos - z_gate) / 1.2, 0, 1)`.
- Where: trainer.py 2217-2230 (which episodes count), 2255-2289 (statistics), 1406 (use).
- Setting: `use_centered_live_ns_gate` = True. All constants fixed in code.
- Why: stated in config.py line 135 ("wave-mean Winsorized live_ret_gate_gpu").
- Notes: The value is written from the collection loop in ordinary Python and read inside the recorded graphics card update graph through a tensor, so it changes only between batches of 16 updates.

### 20. Second way to open the gate: the pull weights themselves
- What it does: If the average pull weights of entries 12 and 13 are large, the gate opens regardless of the value-rise signal.
- How: `g_pre = clamp(live_ret_gate_gpu, min=0.25) * clamp((w_gae_mean_t + w_agpi_mean_t) / 0.03, 0, 1)`. `w_gae_mean_t` is the mean over the recent half, `w_agpi_mean_t` the mean over the whole batch.
- Where: trainer.py 1352-1353, 1407-1409.
- Setting: fixed in code.
- Why: inferred. Many stored actions beating the policy means the policy is about to change.
- Notes: The gate is fully open when the two mean weights sum to only 0.03, which is 3 percent of the batch at full weight. Even when live returns are falling this path keeps at least a quarter of its strength.

### 21. The gate is handed to the optimizer before the step, and a combined copy is kept for the penalty
- What it does: The larger of the two gate values is passed to the actor optimizer, which uses it in the same update. A second quantity `ns_rho_gpu` also includes the optimizer's own drift signal and is used by entry 22.
- How: `g_ext = max(rho_bell, g_pre)`, `actor_opt.set_ns_gate(g_ext)` (clamped to [0, 1] inside), `ns_rho_gpu = max(g_ext, actor_opt._drift_gate_t)`.
- Where: trainer.py 1418-1420, optimizers.py 285-287.
- Setting: fixed in code.
- Why: stated in the optimizer docstring.
- Notes: `_drift_gate_t` read here is from the previous actor update, because the optimizer step that refreshes it comes later. `ns_rho_gpu` starts at 1.

### 22. Multiplier on the penalty toward the averaged actor
- What it does: Multiplies the penalty of entry 15 by a factor between 3 and 5, larger when the gate is closed.
- How: `full_dual_mult = 1 / max(1e-3, 1 - 0.8) = 5`. `prox_mult_t = 1 + 4 * (1 - 0.5 * ns_rho_gpu) = 5 - 2 * ns_rho_gpu`. `prox_term = prox_mult_t * prox_base_vec`. The effective coefficient on `prox_drift` is therefore 0.15 when the gate is closed and 0.09 when it is fully open.
- Where: trainer.py 1422-1430.
- Setting: `prox_dual_scale` = True, `sf_actor_beta` = 0.8, `actor_prox_coef` = 0.03.
- Why: stated in config.py line 120 ("restores exact 1/(1-beta_sf) = 5x ... proximal brake"). The gradient is taken at `y = 0.2*z + 0.8*x`, so a step on `z` moves `y` only one fifth as far, and the penalty is scaled up by 5 to compensate.
- Notes: Only the penalty gets this factor of 5. The value term, the entropy term and the pull are subject to the same one-fifth effect and are not scaled up, so relative to them the penalty is five times stronger than `actor_prox_coef` suggests.

### 23. The actor loss
- What it does: Combines the four parts and averages over the batch of 1024.
- How: `actor_loss = -mean( (j_combined - const) / denom - alpha * mean_lp - prox_term - agpi_term )`.
- Where: trainer.py 1432-1437.
- Setting: `batch_size` = 1024.
- Why: stated in the code comment at line 1214.

### 24. Gradient clipping by total norm
- What it does: Before each optimizer step the gradient of that network is rescaled if its total length exceeds 10.
- How: `clip_grad_norm_(params, 10.0)` on the actor (line 1440), the critic (line 605) and all encoder parameters together with the novelty predictor (line 1200). The norm before clipping is logged as `actor_grad_norm`, `critic_grad_norm`.
- Where: trainer.py 605, 1200, 1440.
- Setting: `max_grad_norm` = 10.0.
- Why: inferred. Guard against rare very large gradients.
- Notes: All three optimizers divide the gradient by a running estimate of its size, so clipping changes a step only when a gradient is suddenly much larger than recent ones. The entropy coefficient is not clipped.

### 25. Automatic entropy coefficient `alpha` with a per-dimension target, a floor and a ceiling
- What it does: After the actor step, `log_alpha` is adjusted so that the average log probability per action dimension moves toward minus the target. The result is clamped.
- How: Target `targ_ent_per_dim = max(-0.56 - 0.06 * ln(act_dim), -0.70)`. This is about -0.67 for 6 action dimensions and sits at the floor -0.70 for 11 or more. Loss `-(log_alpha * (mean_lp.detach() + targ_ent_per_dim)).mean()`, optimizer `torch.optim.Adam` with learning rate 0.0003 and default settings, one step per actor update, then `log_alpha` is clamped to `[ln 0.0001, ln 0.25]`.
- Where: trainer.py 288-292, 384, 1468-1474.
- Setting: `entropy_base_per_dim` = -0.56, `entropy_logdim_slope` = -0.06, `entropy_min_per_dim` = -0.7, `init_alpha` = 0.015, `alpha_min` = 0.0001, `alpha_max` = 0.25, `lr` = 0.0003.
- Why: inferred. The usual rule sets the target entropy to minus the number of action dimensions, that is -1 per dimension. This target is less negative, so the policy is kept wider, slightly less so for larger action spaces.
- Notes: `mean_lp` is taken from the live actor before its step. The loss uses `log_alpha` rather than `alpha`, which is the common form.

### 26. Averaged actor is not updated by the trainer in version 10
- What it does: In older modes the trainer moved `actor_ema` toward `actor` by `actor_ema_tau` after each step. With the version 10 actor optimizer that line is skipped, because the optimizer itself writes `actor_ema` (it is the averaged copy `x`).
- How: `if not use_sf_actor: lerp(actor_ema, actor, actor_ema_tau)`. `use_sf_actor` is True.
- Where: trainer.py 312, 1450-1452.
- Setting: `opt_mode` = `laprop_sf`. `actor_ema_tau` = 0.004 is passed to the optimizer as `c_inf`.
- Why: stated in the optimizer docstring ("0 redundant EMA lag").

### 27. Target encoder and target normalisation statistics follow at a rate tied to the actor's averaging weight
- What it does: After the actor step the target encoder `enc_targ` and the target copies of the observation mean, observation variance and observation-change scale move toward their online versions at a rate that shrinks together with the actor's averaging weight.
- How: `tau_perc = min(0.75 * c_t, 0.003)`, where 0.75 = `perc_tau / actor_ema_tau`. Then `lerp` of every target encoder parameter and of `obs_mean_targ`, `obs_var_targ`, `delta_sq_targ`, followed by recomputing the inverse standard deviations with floors 1e-8 and 1e-6.
- Where: trainer.py 436-440, 1453-1466. The plain fixed-rate version at 1204-1212 is skipped.
- Setting: `perc_tau` = 0.003, `actor_ema_tau` = 0.004, `ablate_no_perc_cocool` = False, `use_ema_target_rms` = True.
- Why: stated in config.py line 118 ("critic_targ (0.005) > actor (0.004) > perception (0.003 -> 0.75*c_t)"). The representation the actor and critic read should not move faster than the averaged actor.
- Notes: While `c_t` is above 0.004 the rate is capped at 0.003. Once the actor cools, the target encoder slows in proportion with no lower limit. At `c_t` = 0.0005 the target encoder follows at 0.000375 per actor update. The target critic is not slowed (entry 28).

### 28. Target critic follows at a fixed rate after every critic step
- What it does: After each of the four critic steps the target critic moves toward the online critic.
- How: `lerp(critic_targ, critic, 0.005)`. Four times per actor update, so about 2 percent per actor update.
- Where: trainer.py 613-614.
- Setting: `tau` = 0.005.
- Why: inferred. Standard slowly moving target.

### 29. Four critic steps for every actor step
- What it does: Each call of `run_single_update_body` does three critic-only steps on separate slices of data and then a fourth critic step whose batch is reused by the model step and the actor step.
- How: `K_crit = 4`. Loop of `K_crit - 1` calls to `_critic_step_from_targets`, then one more with `record_gn=True`.
- Where: trainer.py 142, 1019-1025, 1078.
- Setting: `critic_updates_per_actor` = 4.
- Why: inferred. The critic gets more updates than the actor so that the actor follows a better fitted critic.

### 30. Updates per environment step and the collection rhythm
- What it does: The loop collects 4 vectorised steps from 32 environments (128 environment steps), then runs 16 update bodies.
- How: `collect_rounds = 128 // 32 = 4`, then `run_n_updates(16)`. That is 0.125 actor, model and entropy coefficient updates per environment step and 0.5 critic updates per environment step.
- Where: trainer.py 2396, 2481-2490.
- Setting: `update_every_env_steps` = 128, `iters_per_update` = 16, `num_envs` = 32, `collection_mode` = `ar1`.
- Why: inferred. A low update ratio keeps wall-clock time small.
- Notes: One million environment steps give 125,000 actor updates. This number matters for entry 40.

### 31. Random-action warm-up before any update
- What it does: The first environment steps use random smoothed actions and no learning happens.
- How: `eff_warmup = min(4000, max(320, budget_steps // 3))` environment steps. Actions are `tanh(1.15 * noise)` where the noise is correlated over time. Skipped when resuming from a checkpoint.
- Where: trainer.py 137, 1850-1851, 2428-2440.
- Setting: `warmup_steps` = 4000.
- Why: inferred. Fills the buffer and the normalisation statistics before the first update.

### 32. Which actor copy does what
- What it does: The live actor `y` collects data. The averaged actor `x` (`actor_ema`) produces value targets, the anchor of entry 11, and is the network that is evaluated and saved.
- How: Collector picks `actor` when `use_sf_actor and cfg.sf_collect_y`. `_eval_v_targ` and `do_eval` use `actor_ema`.
- Where: trainer.py 1855-1859 (collection), 537 (targets), 1752-1754 (evaluation).
- Setting: `sf_collect_y` = True.
- Why: stated in config.py line 121 ("collector uses live actor y_t, eval/V_targ uses actor_ema x_t").
- Notes: Reported scores are those of the averaged copy. When the averaging weight is very small, the evaluated policy lags far behind the one collecting data.

### 33. Updates are recorded once and replayed on the graphics card
- What it does: The first call runs 3 ordinary updates, records one update as a fixed graph of graphics card operations, and from then on replays that graph. Every 8 replays it waits for the card to finish so other processes sharing the card get a turn.
- How: `torch.cuda.CUDAGraph` capture after `n_warm_g = 3` warm-up runs. `total_updates` is advanced by the requested number. Every 64 updates or so the diagnostic buffer is checked for not-a-number values and a counter `nan_count` is increased.
- Where: trainer.py 1502-1541.
- Setting: `use_cuda_graph` = True, `use_torch_compile` = True, `mps_yield_every_replays` = 8.
- Why: inferred. Removes Python overhead per update.
- Notes: Every Python-level `if` and every Python number inside the update is frozen at recording time. This is why all running state is kept in tensors and why first-update special cases use `torch.where`. The not-a-number check only counts, it does not stop or repair anything.

### 34. `CapturableLaPropW`: the optimizer of the critic and the encoder
- What it does: A variant of Adam in which the gradient is divided by its running size first and the momentum is taken afterwards, so one unusually large gradient cannot leave a large momentum behind.
- How: Per step: weights are multiplied by `1 - lr * weight_decay`. `v = 0.995 * v + 0.005 * g^2`. `u = g / (sqrt(v / (1 - 0.995^t)) + 1e-5)`. `m = 0.9 * m + 0.1 * u`. `p = p - lr / (1 - 0.9^t) * m`. The powers `0.9^t` and `0.995^t` are kept as tensors per parameter group and saved and restored with the checkpoint.
- Where: optimizers.py 12-136.
- Setting: `opt_beta1` = 0.9, `opt_beta2` = 0.995, `opt_eps` = 1e-05.
- Why: stated in the class docstring and config.py lines 108-109. A weight that has been inactive and suddenly gets a gradient moves at most `(1 - 0.9) / sqrt(1 - 0.995)` = 1.41 learning rates, against 13 to 32 in ordinary Adam. The second-moment memory of 0.995 (half-life 138 steps) recovers faster after an outlier than 0.999.

### 35. Critic optimizer settings
- What it does: One `CapturableLaPropW` over all critic parameters.
- How: Learning rate 0.0003, betas (0.9, 0.995), epsilon 1e-05, weight decay 1e-05. After each step the hidden weight matrices are scaled back so that no row exceeds its cap (`apply_bounded_row_norm`), where the cap is twice the row's length at creation and at least 0.2.
- Where: trainer.py 304-309, 326-333, 608-610. Caps at 266-270 and networks.py 625-632, 673-684.
- Setting: `lr` = 0.0003, `use_simbav2_proj` = True, `proj_mode` = `bounded`, `bounded_proj_min_cap` = 0.2.
- Why: inferred. The cap replaces strong weight decay as the means of keeping weights bounded, which is why weight decay is only 1e-05 in this mode.

### 36. Encoder optimizer settings
- What it does: One `CapturableLaPropW` with two groups: the input stem of the encoder at a lower learning rate, and everything else in the encoder plus the novelty predictor at the full rate.
- How: Stem learning rate `0.0003 * 0.6 = 0.00018`, other parameters 0.0003, betas (0.9, 0.995), epsilon 1e-05, weight decay 1e-05 (it would be 1e-04 without the encoder row caps). Row caps are applied after each step.
- Where: trainer.py 294-299, 311, 315-325, 1198-1203.
- Setting: `enc_lr_scale` = 0.6, `use_enc_proj` = True, `use_rnd_frontier` = True.
- Why: inferred. A slower stem keeps the earliest features steadier.

### 37. `CapturableDiscountedSFLaPropW`: construction and the three weight sequences
- What it does: The actor optimizer. It holds `z` (fast copy, stored in optimizer state), `x` (averaged copy, which is the parameter memory of `actor_ema`) and `y` (the parameter memory of `actor`, where gradients are evaluated).
- How: At construction `x` and `z` are set equal to the actor's initial weights. After every step `x = x + c_t * (z - x)` and `y = 0.2 * z + 0.8 * x`.
- Where: optimizers.py 139-268, 524-531. Construction call trainer.py 340-363.
- Setting: `sf_actor_beta` = 0.8 (`beta_sf`), learning rate `lr * actor_lr_scale` = 0.0003.
- Why: stated in the docstring and config.py line 111. This is the "schedule-free" method of Defazio and co-authors: gradients are taken at a point between the fast and the averaged weights, which gives the benefit of momentum and of averaging without a learning rate schedule.
- Notes: Because `y` is only one fifth of the way from `x` to `z`, a raw step of size `s` on `z` moves the collecting policy by `0.2 * s` immediately.

### 38. Gradient normalisation, clipping of the normalised update, and a short inner momentum
- What it does: The gradient is divided by its running size, the result is limited to plus or minus 3.5 per weight, and then lightly smoothed.
- How: `v = 0.995 * v + 0.005 * g^2`. `u = g / (sqrt(v / (1 - 0.995^t)) + 1e-5)`. `u = clamp(u, -3.5, 3.5)`. `m = 0.5 * m + 0.5 * u`. Raw step on the fast copy `z = z - lr * w_lr / (1 - 0.5^t) * m`.
- Where: optimizers.py 382-384, 410-434, 497-506.
- Setting: `opt_beta2` = 0.995, `opt_eps` = 1e-05, `sf_actor_u_clip` = 3.5, `sf_actor_inner_mom` = 0.5.
- Why: stated in config.py lines 112-113. Without the clip a weight that wakes up after being inactive gives `u` up to `1 / sqrt(0.005)` = 14. With the clip and the momentum of 0.5 the first step on `z` is at most 1.75 learning rates, which moves `y` by at most 0.35 learning rates. The inner momentum is said to cut step-to-step jitter of `y` by 41 percent.

### 39. Warm-up of the actor learning rate and of the averaging weights
- What it does: For the first 200 actor updates the step size rises linearly from 0 to its full value, and each step's weight in the average rises with the square of that.
- How: `w_lr = min(t / 200, 1)`, `w_t = w_lr^2`. During these 200 updates the gate inside the optimizer is forced to 1 (`warm_gate`).
- Where: optimizers.py 386-387, 464-465.
- Setting: `sf_actor_warmup_steps` = 200.
- Why: stated in config.py line 114. Early noisy steps get almost no weight in the average.
- Notes: 200 actor updates are 1,600 environment steps.

### 40. The averaging weight `c_t` and the cooling recurrence
- What it does: Sets how fast the averaged copy follows the fast copy. With the gate closed, `c_t` falls without limit toward zero. With the gate open, it is pulled back up toward 0.004.
- How: `W_floor = (1 - 0.004) * W_floor + w_t`, which settles at 250. `E = (1 - max(0, 0.08 * g)) * E + (1 - g) * 0.004 * W_floor_previous`, so with the gate `g` at 0 `E` grows by about 1 per update and never shrinks. `W_eff = W_floor * (1 + E / W_floor)^(2/3)`. `c_t = min(w_t / W_eff, 1)`. With the gate at 0 after warm-up this gives `c_t ≈ 0.004 / (1 + n / 250)^(2/3)`, where `n` counts actor updates since the gate closed. Both sums are kept in 64-bit numbers.
- Where: optimizers.py 436-442, 468-480.
- Setting: `use_ns_sf` = True, `actor_ema_tau` = 0.004 (`c_inf`, used as the maximum), `ns_sf_c_min` = 0.0, `ns_sf_alpha` = 2/3, `ns_sf_kappa_w` = 0.08.
- Why: stated in the docstring and config.py lines 122-125. A weight that shrinks to zero makes the average converge when the problem has stopped changing (the two classical conditions: the weights sum to infinity, their squares do not). With the gate at 1, `E` loses 8 percent per update (half-life about 8 updates), which returns `c_t` to 0.004.
- Notes: I checked the stated formula by running the recurrence on its own. It holds once `W_floor` has reached 250, not earlier: `c_t` is 1.0 at update 1, 0.061 at update 50, 0.018 at update 200, about 0.004 at update 450, 0.0018 at update 1,000 (formula 0.0015), 0.0011 at update 1,950 (formula 0.0010), 0.00049 at update 6,000 (formula 0.00048). There is no lower limit and no decay of `E` while the gate is 0. After 125,000 gate-closed actor updates (one million environment steps) `c_t` would be about 0.00006. A partly open gate has a strong effect: at a constant gate of 0.1, `E` settles near 112 and `c_t` near 0.0031.

### 41. Drift sensor inside the optimizer
- What it does: Detects when the normalised updates of the actor's two mean output layers keep pointing the same way for hundreds of updates, per action dimension, and opens the gate if so.
- How: For `actor.fc_pd.weight` and `actor.fc_res_mean.weight` (one row per action dimension): `u_bar = 0.997 * u_bar + 0.003 * u` with the clipped `u` of entry 38. Per row, `q_bar = 0.997 * q_bar + 0.003 * sum(u^2)`. `R = (2 - 0.003) / (0.003 * (1 + 0.997^t)) * sum(u_bar^2) / (q_bar + 1e-12)`, summed over both layers, and the largest row is taken. `g_drift = clamp((R - 2.5) / 2.5, 0, 1)`. The factor in front makes the expected `R` exactly 1 when successive updates are unrelated noise, at every `t` (I checked the algebra).
- Where: optimizers.py 230-242, 251-252, 444-462.
- Setting: `ns_sf_drift_beta` = 0.003. Thresholds 2.5 and 5.0 fixed in code.
- Why: stated in the docstring and config.py line 127 (a 333-update average of per-actuator drift relative to diffusion).
- Notes: If the two layers did not have the same number of rows the sensor would silently switch off. The sensor reads the update after clipping and before the inner momentum.

### 42. The gate the optimizer actually uses
- What it does: Takes the largest of the trainer's gate, the drift sensor and the warm-up indicator.
- How: `g_t = max(ext_gate, g_drift, warm_gate)`, stored in `_g_eff_t` and logged as `ns_sf_gate`.
- Where: optimizers.py 464-466.
- Setting: fixed in code.
- Why: inferred. Any one sign of change is enough to stop cooling.

### 43. Pull of the fast copy toward the averaged copy (`ns_dual_leash`)
- What it does: Before the raw step, the fast copy `z` is moved a small fraction of the way back to the averaged copy `x`, only when the gate is closed.
- How: `eta_z = 0.001 * (1 - g_t) * w_lr`, `z = z + eta_z * (x - z)`.
- Where: optimizers.py 482-491.
- Setting: `ns_sf_dual_leash` = 0.001.
- Why: stated in config.py line 126 and the docstring ("stationary dual nullspace centering"). Inferred meaning: it stops `z` from wandering away from `x` in directions the objective does not care about.
- Notes: I checked the earlier audit's claim by simulation. For a gradient that keeps the same direction, all three copies end up moving at `c_t / (c_t + 0.001)` of the raw step per update: 0.80 at `c_t` = 0.004, 0.67 at 0.002, 0.50 at 0.001, 0.33 at 0.0005. Combined with entry 40, sustained progress in one direction is slowed more and more the longer the gate stays closed. The gap between `z` and `x` is also limited to about `1 / (c_t + 0.001)` raw steps, at most 1,000.

### 44. Weight decay in the actor optimizer
- What it does: Shrinks the fast copy slightly toward zero, using the values of `y`.
- How: `z = z - lr * 1e-5 * w_lr * y`.
- Where: optimizers.py 415, 504-505, 515-516. Value chosen at trainer.py 304-309.
- Setting: 1e-05 in `bounded` projection mode, fixed in code.
- Why: inferred. Kept tiny because the row caps already bound the weights.
- Notes: The size is 3e-9 of the weight per update, which is negligible.

### 45. Row caps on the actor weights, applied to the fast copy only
- What it does: After the raw step, each row of each hidden weight matrix of `z` is scaled back if it is longer than its cap. `x` and `y` are then formed as weighted averages of points inside the caps, so they are inside as well.
- How: `apply_bounded_row_norm(self._z_caps)`. The cap is twice the row's initial length and at least 0.2, computed on the live actor's hidden layers ("trunk") at creation. Output layers and normalisation layers are not capped.
- Where: optimizers.py 254-275, 519-522. Caps at trainer.py 271-275, networks.py 609-632.
- Setting: `use_simbav2_proj` = True, `proj_mode` = `bounded`, `bounded_proj_min_cap` = 0.2.
- Why: stated in the docstring ("projects dual z onto ... bounded row-norm balls BEFORE convex interpolation ... preserving exact row caps on all 3 sequences by convexity").
- Notes: In the other mode (`unit`, off here) all three copies are explicitly rescaled to length 1, because averages of unit-length rows are shorter than 1.

### 46. Order of operations inside one actor optimizer step
- What it does: Fixes the sequence in which the pieces above are applied.
- How: (1) advance counters and warm-up factors, (2) update `v`, form and clip `u`, (3) drift sensor, (4) gate, (5) update `W_floor`, `E`, `c_t`, (6) pull `z` toward `x`, (7) inner momentum, weight decay and raw step on `z`, (8) row caps on `z`, (9) `x = x + c_t * (z - x)`, (10) `y = 0.2 * z + 0.8 * x`.
- Where: optimizers.py 362-539.
- Setting: fixed in code.
- Why: inferred.
- Notes: The new `c_t` is used in the same step. Parameters without a gradient are skipped entirely.

### 47. Saving and restoring the actor optimizer
- What it does: The checkpoint holds `z`, `v`, `m`, the drift averages, every scalar (`step_t`, `W_t`, `W_floor_t`, `E_t`, `c_t`, the three bias powers, the three gates, `r_drift_max_t`), the per-row drift energy `q_bar_act`, a copy of `x`, and the cap tensors. The trainer's gate statistics, the running scales, `log_alpha` and its optimizer state are saved alongside.
- How: `state_dict` adds a `sf_scalars` entry. `load_state_dict` restores it, fills missing buffers with defaults, and rebuilds the internal references to `z`. If a checkpoint has no actor optimizer state, the trainer sets `W` to 250, `c_t` to 0.004, the step counter to at least 200, and `z` equal to the loaded actor.
- Where: optimizers.py 289-360, trainer.py 1693-1736 (save), 2328-2378 (load).
- Setting: `save_checkpoints` = True, `auto_resume_ckpt` = True.
- Why: stated in config.py line 132 (automatic resume after interruption).
- Notes: The always-saved part of a checkpoint contains only `actor_ema`, `enc_targ` and `critic_targ`, that is the averaged copies.

### 48. Diagnostics written by the actor update
- What it does: Each update overwrites a 17-slot buffer that is read at evaluation time.
- How: Slots include the critic loss, mean prediction, the model weight `lam_mean_t`, `alpha`, mean log standard deviation, the two running scales, the three gradient norms, the root of `prox_drift`, the two mean pull weights, `c_t` (`sf_c_t`) and the effective gate (`ns_sf_gate`).
- Where: trainer.py 1475-1500, 1771-1784.
- Setting: fixed in code.
- Why: inferred. Monitoring.
- Notes: Values are those of the last update before an evaluation, not averages, so the logged gate and pull weights are single-batch snapshots.

### 49. Matched comparison when choosing probe actions (`use_matched_drop_guard`)
- What it does: This flag is not part of the actor update. It lives in data collection, where candidate "probe" actions (a few action dimensions held at chosen values) are screened so that probes expected to lose much value are rejected. With the flag on, the model-based value of each candidate is compared with the model-based value of the unmodified action, instead of with the critic's value.
- How: 4 candidates plus the unmodified action are rolled through the model for 3 steps. `delta_q_matched = 0.5 * (critic value of candidate - critic value of unmodified) + 0.5 * (model value of candidate - model value of unmodified)`. A candidate is safe when `delta_q_matched >= -0.15 * max(scale, 0.05 * |critic value|)`. Safe candidates are ranked by novelty, unsafe ones by how little they lose.
- Where: trainer.py 2003-2027.
- Setting: `use_matched_drop_guard` = True, `probe_drop_guard` = 0.15.
- Why: stated in config.py line 130 ("matched-baseline drop-guard canceling V_lat - Q_targ bias to 0"). Comparing like with like removes any constant offset between the model's value head and the critic.

### Present in the code but off in version 10
- `mve_on_centerline` = False: would also run the model rollout for the noise-free action (trainer.py 1226-1245).
- `use_mve_rollout` False branch: critic-only objective (trainer.py 1267-1269).
- `use_pure_latent_mve` False branch: later rollout actions from `actor_ema` on decoded states instead of the model's own policy head (networks.py 544-561).
- `use_centered_live_ns_gate` False branch: gate from the uncentred value rise or a critic loss rise `zl_pos` with constants 0.06 and 0.03, and no live return check (trainer.py 1410-1417). The loss statistics are still computed in version 10 and unused.
- `use_ns_sf` False branch in the optimizer: `W = (1 - c_inf) * W + w_t`, `c_t = w_t / W`, which settles at 0.004 and never cools (optimizers.py 492-495). Same for the penalty multiplier, a constant 5 (trainer.py 1427-1428).
- `ns_sf_alpha` = 1.0 special case: `W_eff = W_floor + E`, giving cooling like 1/n (optimizers.py 475-476).
- `ns_sf_c_min` > 0: a lower limit for `c_t` and a matching decay of `E` (optimizers.py 438, 472-473). It is 0.0.
- `prox_dual_scale` False: penalty without the multiplier (trainer.py 1429-1430).
- `ablate_no_perc_cocool` True: target encoder at the fixed rate 0.003 right after the encoder step (trainer.py 1204-1212).
- `opt_mode` = `laprop`: plain `CapturableLaPropW` for the actor, with the trainer doing the averaging at rate 0.004 and applying row caps itself (trainer.py 364-372, 1442-1452).
- `opt_mode` = `adamw`: `torch.optim.AdamW` for all three networks (trainer.py 373-383).
- `proj_mode` = `unit`: rows rescaled to length 1, weight decay 0 (trainer.py 281-286, 304-305, optimizers.py 533-537).
- `sf_actor_inner_mom` = 0 and `sf_actor_u_clip` = 0 paths in the optimizer.
- `sf_collect_y` False: collect with `actor_ema`.
- `agpi_coef` = 0 and `gae_qprop_coef` = 0 path: no pull, penalty not relaxed (trainer.py 1358-1362).
- `credit_mode` `td1` or `pol_follow` critic loop (trainer.py 676-690) and `collection_mode` `block_mixed` update schedule (trainer.py 2442-2479).
- Non-`foreach` code paths in both optimizers (used only when not on a graphics card).

### Things that look wrong or risky
- The averaging weight has no lower limit and its counter `E_t` never shrinks while the gate is closed (entry 40). Together with the pull of entry 43 the policy's speed in a steady direction is `c_t / (c_t + 0.001)` of the raw step, which is 0.5 after about 1,750 gate-closed updates (14,000 environment steps) and 0.33 at `c_t` = 0.0005 (about 6,000 updates, 48,000 environment steps). The evaluated policy is the averaged copy, so a gate that fails to open shows up directly as slow improvement in the reported score.
- The target encoder and the target normalisation statistics slow down in the same proportion (entry 27) while the target critic does not (entry 28), so late in training the critic's targets are computed on a representation that is far older than the critic itself.
- The penalty toward the averaged actor is multiplied by 5 when the gate is closed (entry 22) while the value, entropy and pull terms are not, so the stated `actor_prox_coef` of 0.03 acts like 0.15 relative to them. This adds to the slowing above.
- The gate can be opened fully by the pull weights alone at a mean of 0.03 (entry 20), and the pull weights depend on single-batch estimates. The gate is therefore either quite sensitive (if a few percent of stored actions regularly look better) or dependent on the value-rise score, whose slow averages take about 5,000 actor updates to adapt (entry 16).
- The live return check can only close the gate, never open it (entry 19). Falling returns therefore let cooling continue, which makes recovery from a drop slower, not faster.
- The stated formula `0.004 / (1 + n/250)^(2/3)` is only accurate after roughly 450 actor updates. Before that `c_t` is much larger (0.018 at update 200), which is intended but differs from the short description.
- The centring of `j_combined` in the loss does nothing (entry 9), and the critic loss statistics of the gate are computed and saved but unused (entry 16). Both are harmless leftovers that can mislead a reader.
- `ns_rho_gpu` uses the drift sensor's value from the previous update (entry 21). The effect is small.
- Diagnostics are single-update snapshots (entry 48), so logged values of `ns_sf_gate`, `w_gae_mean` and `w_agpi_mean` can miss short openings of the gate between evaluations. The logged `sf_c_t` is the reliable record of what the gate did.
- The check for not-a-number values only counts occurrences (entry 33).

---

## Part 4. Data collection, exploration, replay buffer, evaluation, checkpoints and the outer training loop

All parallel environments step together once per "vector step". In `v10_unified` each environment has a fixed role for the whole run: one quarter act with low noise ("clean" workers), one quarter act with low noise and occasionally hold a few action dimensions at a fixed value for 12 to 20 steps ("probe" workers), and the remaining half act with full time-correlated noise. Every transition of every environment is written into one flat, never-overwritten buffer on the graphics card, together with flags that tell the critic which steps were random warm-up steps or probe steps. The outer loop first collects 4,000 random-action steps, then alternates between collecting 128 environment steps (256 for the ManiSkill tasks) and running a fixed number of updates, so that there is one actor update per 8 environment steps and one critic update per 2 environment steps. At fixed step counts the averaged copy of the actor is evaluated without noise on 16 fixed held-out episodes, diagnostics are attached, and checkpoints are written. Finished episodes of the clean workers also feed a small running statistic, the `live_ret_gate`, which tells the actor optimiser when the live return has dropped.

Values quoted below are for `v10_unified` resolved through `build_config`. The number of environments depends on the task: 32 for the standard tasks and the DeepMind Control dog and humanoid tasks, 64 for the Adroit tasks, 256 for the ManiSkill tasks (`runner.py` lines 907-923). Unless said otherwise, file references are to `/data/jiefeng/agent-exploration/rl/src/clean_rl/trainer.py`.

### 1. Number of environments and the fixed update-to-data ratio

- What it does: The runner picks the number of parallel environments per task family and then sets how many environment steps are collected between update phases and how many updates run in each phase, so that the ratio of updates to environment steps is the same on every task.
- How: `update_every_env_steps = max(num_envs, 128)`. `iters_per_update = round(update_every_env_steps * base_iters / 16)` with `base_iters = 2` from the preset. This gives 128 steps and 16 updates for 32 or 64 environments, and 256 steps and 32 updates for 256 environments. One "update" is one actor and encoder step plus `critic_updates_per_actor` = 4 critic steps. The result is 0.125 actor updates and 0.5 critic updates per environment step.
- Where: `runner.py` lines 896-931. Used at `trainer.py` lines 2396, 2481-2490.
- Setting: `num_envs` = 32 / 64 / 256, `update_every_env_steps` = 128 / 128 / 256, `iters_per_update` = 16 / 16 / 32, `critic_updates_per_actor` = 4.
- Why: stated in the code ("IDENTICAL UTD across all tasks", docstring of `build_config`).
- Notes: The preset value `iters_per_update` is not the value that runs. It is reinterpreted as "updates per 16 environment steps". Budget and evaluation interval are also overridden per family: 2,000,000 steps with evaluation every 250,000 for ManiSkill and Adroit, 1,000,000 with evaluation every 100,000 for the dog and humanoid-run tasks, task defaults otherwise.

### 2. Environment construction and seeds

- What it does: For every version-10 arm the runner builds one `StandardizedGPUBatchEnv`, a wrapper that steps all environments at once and returns both the true final observation and the observation after an automatic reset.
- How: ManiSkill tasks use the simulator on the graphics card through `ManiSkillVectorEnv(auto_reset=True, ignore_terminations=True)`. All other tasks use `gymnasium.vector.AsyncVectorEnv` with `autoreset_mode=SAME_STEP`, one process per environment. Environment `i` is seeded with `seed * 10000 + 1 + i * 997`. The collector's own random generator is `numpy.random.default_rng(seed * 7919 + 31)`.
- Where: `runner.py` lines 992-995, `src/eval/external_robotics_2m_benchmark.py` lines 47-185, `trainer.py` lines 1546-1553.
- Setting: fixed in code.
- Why: inferred. Same-step reset lets the loop keep every environment busy and still store the correct pre-reset observation.
- Notes: Because of `ignore_terminations=True`, ManiSkill training episodes never end early. The stored termination flag is always 0 and every episode ends by time limit at the same step in all 256 environments. The actions sent to the simulator are cleaned first: non-finite values become 0 or plus or minus 1 and everything is clipped to [-1, 1]. Non-finite rewards and observations from ManiSkill are replaced by 0.

### 3. Same-step automatic reset and the two "next observations"

- What it does: Each step returns two observations per environment. `nobs_np` is the observation that really followed the action, even if the episode ended. `robs_np` is what the policy sees next, which is the first observation of the new episode when a reset happened.
- How: `nobs = robs.copy()`, then for finished environments `nobs` is replaced with `infos["final_observation"]` (ManiSkill) or `infos["final_obs"]` (Gymnasium). `done = terminated OR truncated`. `term` is the terminated flag as a float.
- Where: `external_robotics_2m_benchmark.py` lines 144-181, `trainer.py` lines 2142-2175.
- Setting: fixed in code.
- Why: stated in the buffer docstring ("next_obs (pre-reset!)"). The value used for bootstrapping must be the value of the true last state, not of the reset state.
- Notes: If the wrapper does not supply a final observation, `nobs` silently stays equal to the post-reset observation. There is a second code path for a plain list of environments (lines 2152-2175) that does the same thing by hand. It is not used by `v10_unified`.

### 4. Termination versus time-limit truncation

- What it does: The buffer stores two flags. `term` says the task itself ended (no future value). `done` says the episode ended for any reason (the sequence must be cut here).
- How: Targets multiply the next value by `(1 - term)`. Traces across steps are multiplied by `not done`. At a time-limit ending (`done` and not `term`) the next value is taken from the stored pre-reset observation with its full history (`extract_after_cur_and_hist`), so the time limit is treated as "the episode would have continued".
- Where: `buffer.py` lines 48-50, 134-135. Consumers at `trainer.py` lines 754-765, 835-855.
- Setting: fixed in code.
- Why: inferred. This is the standard correct treatment of time limits.
- Notes: Inside one sampled 64-step chunk only the two first time-limit endings get the correct pre-reset value (`torch.topk(..., k=2)` at line 761). A third one in the same chunk would bootstrap from the first state of the next episode. That needs episodes shorter than about 32 steps, so it is rare.

### 5. Reward handling in the collector

- What it does: Rewards are stored exactly as the environment returns them. There is no scaling, clipping or normalisation at collection time.
- How: `rew_np` goes straight into `buffer.rew`. The running episode return `ep_ret_run` adds the raw reward.
- Where: lines 2143, 2185, 2197-2209.
- Setting: fixed in code.
- Why: inferred. Scale handling is done later by the value representation and the running scale estimates (covered in other parts).
- Notes: Only ManiSkill rewards are checked for non-finite values.

### 6. Running statistics of observations, updated during collection

- What it does: After every vector step the running mean and variance of observations and the running mean square of one-step observation changes are updated from the new data.
- How: Observation statistics use the post-reset observations `robs_np`. Change statistics use `nobs - obs` only for environments that did not finish. After warm-up, new values are first clipped to within `rms_outlier_sigma` = 8 running standard deviations, with a floor of 0.15 on the observation standard deviation and 0.08 on the change scale. During warm-up the "target" copy of the statistics is overwritten with the live copy every step (`copy_to_targ=is_warmup_step`). After warm-up the target copy moves slowly (handled in the update code).
- Where: lines 2193-2195, helpers at lines 178-204.
- Setting: `rms_outlier_sigma` = 8.0, `use_ema_target_rms` = True.
- Why: stated in the configuration comment ("Post-warmup Winsorization bound ... before Welford var update").
- Notes: The true final observation of an episode never enters the observation statistics, only the reset observation does. The very first reset observations are added once before the loop (line 1551).

### 7. Time-correlated action noise (`collection_mode="ar1"`)

- What it does: Each environment carries its own noise vector that changes smoothly over time instead of being redrawn every step. Different environments use different smoothness.
- How: `eps <- rho_i * eps + sqrt(1 - rho_i^2) * standard normal`, per action dimension. `rho_i = 1 - 1/tau_i` and the time constants `tau_i` are spaced geometrically from 1 step (environment 0, plain independent noise) to 16 steps (last environment, `rho` = 0.9375). The innovation factor keeps the variance at 1. When an episode ends, that environment's noise vector is redrawn from a standard normal.
- Where: lines 1558-1564, 1844, 2149-2151.
- Setting: `collection_mode` = "ar1". Time constants fixed in code.
- Why: inferred. Smooth noise moves the body further than independent noise, and a spread of time constants avoids choosing one.
- Notes: With a single environment `rho` is 0.5. The noise is advanced on warm-up steps too.

### 8. Warm-up with random actions

- What it does: Before any learning, the collector acts without the policy.
- How: `action = tanh(1.15 * eps)` with the time-correlated noise of entry 7. Warm-up lasts until `eff_warmup = min(warmup_steps, max(320, budget // 3))` environment steps have been collected, which is 4,000 steps (125 vector steps with 32 environments, 16 vector steps and 4,096 steps with 256). Warm-up steps are stored with `is_warmup = True` and `is_macro_probe = True`. No updates run during warm-up.
- Where: lines 137, 1846-1851, 2428-2440.
- Setting: `warmup_steps` = 4000. The factor 1.15 is fixed in code.
- Why: inferred. `tanh(1.15 * normal)` gives a spread of actions that reaches the limits without sitting on them.
- Notes: Warm-up steps count toward the step budget. The extra rule "at least `retrace_horizon` times the number of environments" (line 2434) does not apply because `seq_include_newest` is True.

### 9. Fixed worker roles

- What it does: Each environment gets one of three roles: probe worker (role code 4), clean worker (role code 3), or full-noise worker (role code 0).
- How: `n_probe = max(1, round(N * probe_worker_frac))` and `n_clean = round(N * clean_worker_frac)`. Probe workers are every fourth index starting at 1. Clean workers are then spread evenly over the remaining indices. For 32, 64 and 256 environments the pattern is exactly: index 0 mod 4 is clean, index 1 mod 4 is probe, indices 2 and 3 mod 4 are full-noise. That gives 8 / 8 / 16 workers out of 32.
- Where: lines 1613-1633.
- Setting: `clean_worker_frac` = 0.25, `probe_worker_frac` = 0.25, `use_openloop_subspace_probes` = True.
- Why: inferred. Interleaving roles over the index gives every role the whole range of noise time constants.
- Notes: Roles are never reassigned in `v10_unified`. The function `assign_block_roles` returns immediately unless `collection_mode` is "block_mixed", and the version-10 branch of the main loop never calls it. With fewer than 4 environments there are no clean or probe workers. If the action has a single dimension, probes are impossible (`max_probe_k` = 0) and there are no probe workers.

### 10. Which networks produce the collection action

- What it does: The collector uses the slowly moving target copy of the encoder, the target copy of the observation statistics, and the live actor that the optimiser is currently stepping, not the averaged actor.
- How: `enc_c = enc_targ`. `act_c = actor` because `opt_mode` is "laprop_sf" and `sf_collect_y` is True. Statistics are `obs_mean_targ`, `obs_inv_std_targ`, `delta_inv_rms_targ`. The input is the current normalised observation, the last 15 normalised observation changes and the last 15 actions, kept per environment in `hist_obs_env` and `hist_act_env`.
- Where: lines 1853-1867, 1891-1895.
- Setting: `sf_collect_y` = True, `opt_mode` = "laprop_sf", `use_ema_target_rms` = True.
- Why: stated in the configuration comment (`config.py` line 121: the collector uses the live actor, evaluation and value targets use `actor_ema`).
- Notes: The policy that gathers data is therefore not the policy that is evaluated. The collector return and the evaluation return can disagree for this reason alone. Everything in the collector runs without gradient and in full precision.

### 11. Floor on the exploration standard deviation

- What it does: The actor's standard deviation is not allowed to fall below a floor when used for collection.
- How: `std = max(exp(log_std), min_expl_std)`.
- Where: line 1894.
- Setting: `min_expl_std` = 0.06.
- Why: inferred. It keeps some exploration when the entropy term has driven the policy almost deterministic.

### 12. Action of the full-noise workers

- What it does: Half of the environments act with the policy mean plus the full policy standard deviation times the time-correlated noise.
- How: `action = tanh(mu + std * eps)`.
- Where: line 1898.
- Setting: role 0, fixed in code.
- Why: inferred. This is ordinary policy sampling except that the noise is smooth in time.

### 13. Action of the clean and probe workers outside probes

- What it does: The other half act with one fifth of the noise.
- How: `action = tanh(mu + 0.20 * std * eps)`.
- Where: lines 1936-1941.
- Setting: the factor 0.20 is fixed in code.
- Why: stated in the configuration comment ("low-noise (0.2x) clean policy rollouts"). Inferred purpose: data close to what the policy would really do, and a cleaner live return signal.
- Notes: With the floor of entry 11 the smallest noise scale before the squashing is 0.012.

### 14. When a probe worker is allowed to start a probe: the stagnation test

- What it does: A probe starts only when the body has almost stopped moving, or is shaking in place, for several steps in a row.
- How: Take the last 8 raw observation changes, divide by the observation standard deviation, clamp to plus or minus 10. Sum them to get the net movement over 8 steps per observation dimension. `v_top` is the root mean square of the 12 largest net movements. `e_path` is the length of the net movement divided by the summed lengths of the 8 single steps (1 means straight travel, near 0 means back-and-forth). A step counts as stagnant if the episode is at least 10 steps old and (`v_top` < 0.22, or `v_top` < 0.44 and `e_path` < 0.28). After `probe_stag_steps` = 4 stagnant steps in a row the worker asks for a probe.
- Where: lines 1868-1890, 1946-1964.
- Setting: `use_equil_subspace_probes` = True, `probe_stag_vel_thr` = 0.22, `probe_stag_eff_thr` = 0.28, `probe_stag_steps` = 4.
- Why: stated in configuration comments ("trigger probes ONLY on kinematic arrest", "oscillatory contact dither").
- Notes: The movement is scaled by the spread of the observation, not by the usual size of a one-step change. A worker that is holding a probe or is in a cool-down is skipped, and its cool-down counter goes down by one per step.

### 15. Pose stagnation filter

- What it does: Before the stagnation test, observation dimensions that normally change a lot from step to step (velocity-like readings) are down-weighted, so that jitter in velocities does not hide the fact that the pose is stuck.
- How: Per dimension `ratio = (usual one-step change) / (standard deviation of the observation)`, computed as `obs_inv_std / delta_inv_rms` from the target statistics. Weight `slow_w_raw = clamp((0.85 - ratio) / 0.35, 0, 1)`, which is 1 for ratio at most 0.5 and 0 for ratio at least 0.85. The filter is only applied to the extent that there are enough slow dimensions: `alpha = clamp((sum of weights - 6) / 6, 0, 1)` (the 6 is half of the top-12 count) and the final weight is `1 - alpha * (1 - slow_w_raw)`.
- Where: lines 1872-1878.
- Setting: `use_pose_stag_filter` = True. Constants fixed in code.
- Why: stated in the configuration comment (`config.py` line 131, suppression of velocity dither and a sufficiency gate for HalfCheetah).
- Notes: The weights are recomputed every step from the running statistics, so they drift as the statistics drift.

### 16. How many action dimensions a probe holds

- What it does: A probe fixes a random subset of action dimensions. Small subsets are preferred.
- How: The subset size `k` is drawn from 1 to `eff_k_max` with probability proportional to `1/k`. `eff_k_max = min(act_dim // 2, max(probe_max_dims, ceil(0.40 * act_dim)))`. Examples: 3 for 6 action dimensions, 7 for 17, 15 for 37. The dimensions are chosen uniformly without repeats.
- Where: lines 1573-1584, 1984-1986.
- Setting: `use_prop_probe_dims` = True, `probe_max_dims` = 5.
- Why: stated in the configuration comment (`config.py` line 129, a maximum that grows with the number of joints).

### 17. Values held during a probe

- What it does: For each worker that asks for a probe, four candidate probes are drawn. Two are small offsets from the current noise-free action and two are arbitrary values.
- How: Candidates 0 and 1: `clip(tanh(mu) + uniform(-0.50, 0.50), -0.95, 0.95)` on the chosen dimensions. Candidates 2 and 3: `uniform(-0.90, 0.90)`. Any candidate with more than 5 dimensions is forced to the offset form. All other dimensions keep the noise-free action.
- Where: lines 1978-1999.
- Setting: constants fixed in code. The offset form for candidates 0 and 1 is switched on by `probe_max_dims` > 0 or `use_equil_subspace_probes`.
- Why: stated in part (`config.py` line 129 mentions centring on the deterministic action). Inferred: large arbitrary values on many joints at once would make the robot fall.

### 18. Choosing among candidates: novelty from random network distillation, guarded by predicted value

- What it does: Among the four candidates the collector picks the one predicted to lead to the least familiar states, but only among candidates that are not predicted to lose much value.
- How: Novelty: the learned dynamics model is rolled 3 steps (`phys_horizon`) holding the candidate action, the predicted normalised observation and observation change are decoded at each step, and the error of the `StationaryRND` predictor against its frozen random target network is averaged over the 3 steps and the 2 ensemble members. Value change (`use_matched_drop_guard`): `delta = 0.5 * (Q(candidate) - Q(noise-free action)) + 0.5 * (rollout value of candidate - rollout value of noise-free action)`. `Q` is the smaller of the two target critics. The rollout value is the 3-step sum of predicted rewards with discount `gamma * sigmoid(continue logit)` plus the model's value at the end, taking the smaller of the 2 ensemble members. A candidate is "safe" if `delta >= -probe_drop_guard * max(s, 0.05 * |Q(noise-free)|)`, where `s` is the current value scale `sqrt(min(perc_scale_ema, 3 * mad_2std_ema)^2 + scale_floor^2)`. Score is `novelty + 0.0001` if safe and `delta / max(scale, 0.1)` (negative) otherwise. The highest score wins.
- Where: lines 1970-2047. Network definition in `networks.py` lines 122-153. Training of the predictor at `trainer.py` lines 1095-1098, 1177-1181.
- Setting: `use_rnd_frontier` = True, `use_matched_drop_guard` = True, `probe_drop_guard` = 0.15, `phys_horizon` = 3, `scale_floor` = 0.02.
- Why: stated in configuration comments (novelty with a value drop guard, and a matched baseline that cancels the bias between the model value and the critic).
- Notes: This is the only place where the random network distillation error is used. It does not add a reward bonus and does not weight any loss or any sampling. The predictor is trained on the normalised observation and change of every sampled batch, so the error measures how often a kind of state has been sampled for training.

### 19. Veto and forced probe

- What it does: If no candidate is safe, the probe is cancelled. After four cancellations in a row a probe is forced anyway.
- How: On a cancellation the veto counter rises by one, the stagnation streak is reset and an 8-step cool-down starts. When the counter reaches 4, the better of the two offset-type candidates is applied for exactly `probe_hold_min` = 12 steps and the counter is reset.
- Where: lines 2048-2068.
- Setting: constants 4 and 8 fixed in code.
- Why: inferred from the comment "with true veto". The forced probe stops a stuck worker from never exploring because the critic dislikes everything.

### 20. Executing a probe

- What it does: While a probe is active the chosen dimensions are held at the chosen values, and the other dimensions follow the noise-free policy action recomputed at every step.
- How: `action = where(mask, held value, tanh(mu))`. A normal probe lasts a uniformly drawn 12 to 20 steps. When it ends the worker waits a uniformly drawn 16 to 40 steps before stagnation is counted again. The end of an episode cancels a probe and clears all probe counters.
- Where: lines 2087-2098, 2246-2249.
- Setting: `probe_hold_min` = 12, `probe_hold_max` = 20. Cool-down range fixed in code.
- Why: inferred. Holding for many steps moves the body somewhere that step-by-step noise cannot reach.
- Notes: The probe starts on the same step on which it is chosen. No noise is added on the free dimensions during a probe.

### 21. Marking probe steps for the critic

- What it does: Each stored step carries a flag `is_macro_probe`. It is True for every warm-up step and for every step on which a probe was active.
- How: Stored per step in the buffer. In the return computation the trace coefficient is set to 0 at flagged steps (`hard_cut = warm | probe`), so a multi-step return never passes through a probe or warm-up action as if the policy had taken it. Between two consecutive probe steps a special one-sided rule (`use_asym_probe_trace`, `probe_trace_lam` = 0.88, `probe_lam_neg` = 0.5, `probe_trace_margin` = 0.05) lets part of a better-than-expected outcome flow back. Flagged steps are also excluded from the "clean recent" mask `is_clean_rec_0`.
- Where: written at lines 1846, 2093, 2207. Read at lines 757-758, 862, 894, 1064-1068. Recursion in `buffer.py` lines 361-419.
- Setting: `ablate_no_probe_cut` = False, `use_asym_probe_trace` = True.
- Why: inferred. A held action is far from what the policy would do, so treating what follows as on-policy would bias the value.
- Notes: The details of the return rule belong to the critic part. The fraction of probe steps since the last evaluation is reported as `collector_probe_step_frac`.

### 22. What is written to the buffer on each vector step

- What it does: One row per environment is appended at the shared time index `ptr`.
- How: Stored fields: observation before the action, action actually sent, raw reward, pre-reset next observation, `term`, `done`, `is_on_policy` (always False in this mode), `is_warmup`, `is_macro_probe`, `coll_noise_rms` (root mean square of the noise vector, times 0.20 for low-noise workers), `beh_logp` (always 0 in this mode), `ep_start` (time index where the current episode of that environment began) and `ep_end` (set to the last index of the episode once it finishes, until then the last slot of the buffer).
- Where: `buffer.py` lines 108-173. Call at `trainer.py` lines 2197-2209.
- Setting: fixed in code.
- Why: inferred. Episode start and end indices make it possible to rebuild histories and futures without crossing episode borders.
- Notes: `coll_noise_rms` is written but never read anywhere. `is_on_policy` and `beh_logp` are only meaningful in modes that are off. The loop that fills `ep_end` runs in Python once per finished environment.

### 23. Buffer layout and capacity

- What it does: The buffer is a set of tensors on the graphics card with shape (environments, time). It is not circular. Nothing is ever overwritten or dropped.
- How: `capacity_per_env = budget_steps // num_envs + 1024`. For a 1,000,000-step budget with 32 environments this is 32,274 time slots. An assertion stops the run if the buffer would overflow.
- Where: `trainer.py` lines 393-405, `buffer.py` lines 44-58, 123-124.
- Setting: fixed in code.
- Why: inferred. Keeping every step in time order per environment makes sequence sampling a matter of index arithmetic.
- Notes: The oldest data, including the 4,000 random warm-up steps, stays available for sampling for the whole run.

### 24. History cache on the graphics card

- What it does: For every stored step the buffer also stores, ready-made, the 15-step history that the encoder needs before that step and the 15-step history after it, so that an update only has to read, not gather and subtract.
- How: Two tensors of shape (environments, time, 15, observation size + action size). `win_hist_raw[t]` holds the last 15 pairs (raw observation change, action) before step `t`. `after_hist_raw[t]` is the same history shifted by one with the pair (`next_obs - obs`, action) of step `t` appended. The recurrence is `win_hist_raw[t] = after_hist_raw[t-1]` if the episode started before `t`, else zeros. The cache is created only if environments times capacity is at most `window_cache_max_steps` + 2048 per environment, its size is at most 48 gibibytes, and the card has that much free memory plus 12 gibibytes. Otherwise the same windows are rebuilt on demand by indexing.
- Where: `buffer.py` lines 60-91, 150-159, 209-229.
- Setting: `use_gpu_window_cache` = True, `window_cache_max_steps` = 4,500,000.
- Why: stated in the buffer docstring (removes repeated normalisation, subtraction and concatenation in every update).
- Notes: Whether the cache is on depends on free memory at start-up, so two runs of the same task can take different code paths. The two paths should give identical numbers. If allocation fails the code falls back silently.

### 25. History across episode borders

- What it does: A history window never contains data from a previous episode.
- How: In the cache path the history is zeroed at an episode start (entry 24). In the indexing path, observation indices are clamped to the episode start, which makes the changes before the start zero, and actions before the start are replaced by zeros. The collector does the same for its own inputs: on a reset the observation history is filled with the reset observation and the action history with zeros (lines 2253-2254). The evaluation actor starts every episode with a zero change and zero previous actions.
- Where: `buffer.py` lines 175-207, `trainer.py` lines 1555-1556, 2211-2214, 2253-2254, `eval_actor.py` lines 181-202.
- Setting: fixed in code.
- Why: inferred. Training, collection and evaluation must see the same thing at the start of an episode.

### 26. Future slices for the dynamics model

- What it does: For a sampled step the buffer returns the next `phys_horizon` = 3 observations, changes, actions, rewards and termination flags, with a validity mask.
- How: Indices beyond the end of the episode or beyond the newest stored step are clamped and marked invalid. Invalid changes, actions, rewards and flags are set to 0.
- Where: `buffer.py` lines 231-255 (`extract_world_model_fast`). The older `extract_world_model_slice` at lines 257-288 is not used.
- Setting: `phys_horizon` = 3.
- Why: inferred.

### 27. Sampling: half uniform over all history, half from recent sequence chunks

- What it does: Every critic batch of 1,024 has 512 single steps drawn uniformly from everything collected so far and 512 steps taken from 64-step chunks of recent data.
- How: Old half: environment uniform, time uniform in [0, `ptr`), target is a one-step target. Four independent sets of 512 are drawn per update, one per critic step. Recent half: 64 chunks (`seq_batch_chunks`), each from a uniformly chosen environment. Chunk starts are aligned to tiles of 32 steps (`seq_tile_width`) counted back from the newest step: `t_start = (newest - 31) - 32 * q` with `q` uniform over the tiles that fit in the recent window. Each chunk is 64 steps long (`retrace_horizon`). The multi-step return is computed backward over all 64 steps, but training samples are taken only from the first 32. Each critic step takes 8 positions per chunk, spaced 4 apart, and the four critic steps use the offsets 0, 2, 1, 3, so together they use each of the 32 positions exactly once.
- Where: lines 460-474, 504-523, 692-744, 947-1017.
- Setting: `batch_size` = 1024, `recent_batch_frac` = 0.5, `seq_batch_chunks` = 64, `seq_tile_width` = 32, `retrace_horizon` = 64, `seq_include_newest` = True.
- Why: stated in configuration comments (`config.py` lines 28 and 90: chunks reach the newest step, and 2,048 distinct transitions per update cycle).
- Notes: The recent window is `max(block_len, retrace_horizon, recent_min_per_env, ceil(recent_window_total_steps / num_envs))` time steps per environment: 1,125 for 32 environments, 563 for 64, 384 for 256. For chunk positions past the newest stored step the scan is cut and the value of the newest step's stored next observation is used.

### 28. Outer loop structure

- What it does: After warm-up the loop repeats: collect, update, check for a stop request, evaluate if due.
- How: `collect_rounds = update_every_env_steps // num_envs` vector steps (4 for 32 environments, 2 for 64, 1 for 256), then `sync_block_scalars(0, ptr)` to refresh the sampling ranges, then `run_n_updates(iters_per_update)`. The loop ends when the collected steps reach the budget.
- Where: lines 2480-2497.
- Setting: see entry 1.
- Why: inferred.
- Notes: `block_len` = 64 does not shape the loop in `v10_unified`. Collecting a 64-step block and then updating belongs to `collection_mode="block_mixed"`, which is off. In this version `block_len` only enters as a lower bound of the recent window (entry 27) and as the size of some unused tensors.

### 29. Running the updates as a replayed recorded graph

- What it does: The whole update is recorded once as a graph of graphics card operations and then replayed.
- How: On the first call 3 ordinary updates run, the next one is recorded, and the rest of the phase is replayed. Every `mps_yield_every_replays` = 8 replays the stream is synchronised. A check for not-a-number values in the diagnostics vector runs during the first 16 updates and roughly every 64 updates after that. It only increments `nan_count`.
- Where: lines 1504-1541.
- Setting: `use_cuda_graph` = True, `use_torch_compile` = True, `mps_yield_every_replays` = 8.
- Why: inferred. Replay removes Python overhead. The periodic synchronisation lets other processes sharing the card run.
- Notes: A not-a-number is counted and reported in the result file but does not stop or repair the run.

### 30. Per-step success and grasp extraction (`_extract_step_diagnostics`)

- What it does: Reads success and grasp flags from the information dictionary of the vector environment, for diagnostics only.
- How: Success is the logical "or" of the keys `success`, `is_success`, `step_success` at the top level and inside `final_info` (masked by `_final_info` when present). Grasp is the key `is_grasped`, handled the same way. Tensors and object arrays are converted and thresholded at 0.5. A key is ignored if its length does not match the number of environments.
- Where: lines 53-98, used at line 2144.
- Setting: fixed in code.
- Why: stated in the docstring ("pre-reset safe").
- Notes: An episode counts as successful if any of its steps reported success. These values never enter learning.

### 31. Collector statistics between evaluations

- What it does: The collector keeps lists of finished-episode returns, success flags and grasp flags, and step counters, and empties them at every evaluation.
- How: A finished episode of any worker, including probe and full-noise workers and warm-up episodes, appends its raw undiscounted return to `coll_rets`.
- Where: lines 1602-1611, 2185-2191, 2219-2245, 1836-1837.
- Setting: fixed in code.
- Why: inferred.
- Notes: For one task, `ms3_unitree_g1_place_apple`, extra diagnostics are read from the simulator: peak height the apple was lifted while grasped and the smallest apple-to-bowl distance per episode, in centimetres (lines 1590-1598, 2177-2183).

### 32. The live return gate: forming a wave

- What it does: Whenever at least one clean worker finishes an episode on a vector step after warm-up, the mean of those returns is one "wave" value.
- How: `r_wave = mean(returns of clean workers that finished on this step)`. Clean means role code 3 when such workers exist.
- Where: lines 2215-2230, 2255-2256.
- Setting: fixed in code.
- Why: stated in the configuration comment ("wave-mean"). Inferred: on ManiSkill all environments finish together, so one step yields 64 clean returns and their mean is one sample, not 64.
- Notes: On tasks with early termination a wave is often a single episode, so the waves are much noisier and arrive at irregular times. An episode that began during warm-up and ends after it is counted as clean although part of it used random actions.

### 33. The live return gate: fast and slow averages and the noise estimate

- What it does: Two exponential moving averages of the wave values are kept, a fast one and a slow one, together with an estimate of the wave-to-wave noise variance.
- How: Fast rate 0.25, slow rate 0.03. First wave: both averages are set to the wave value and the variance to the within-wave variance divided by the number of episodes (0 for a single episode). Later waves: `innov = r_wave - fast`. If more than 5 waves have been seen and the variance is positive, the innovation is limited to plus or minus `3 * sqrt(var / 0.875) + 0.05 * |slow| + 0.10` (this is the limit at three standard deviations). Then `var <- 0.97 * var + 0.03 * 0.875 * innov_limited^2`, `fast <- 0.75 * fast + 0.25 * r_wave`, `slow <- 0.97 * slow + 0.03 * r_wave`. The factor 0.875 = (2 - 0.25) / 2 converts the squared innovation against the fast average into the variance of a single wave.
- Where: lines 2257-2281.
- Setting: rates and constants fixed in code.
- Why: stated only as "Winsorized" in the configuration comment. Inferred: one freak wave should not inflate the noise estimate.
- Notes: The limit applies only to the variance update. The fast and slow averages take the raw wave value.

### 34. The live return gate: formula

- What it does: Produces a number between 0 and 1 that is 1 while the fast average is not clearly below the slow average and falls to 0 when it is clearly below.
- How: `sigma = sqrt(0.10304 * var + (0.04 * |slow| + 0.08)^2)`. The constant 0.10304 is the variance of (fast average minus slow average) of unit-variance independent noise for rates 0.25 and 0.03. `z = (fast - slow) / sigma`. `gate = clamp(1 + (z + 1.75) / 1.75, 0, 1)`. So the gate is 1 for `z >= -1.75`, falls linearly, and is 0 for `z <= -3.5`. During the first 4 waves the gate is 1.
- Where: lines 2258-2260, 2282-2289.
- Setting: `use_centered_live_ns_gate` = True (without it the value is computed but not published).
- Why: stated in the configuration comment (`config.py` line 135).
- Notes: The gate is read by the actor optimiser logic at lines 1406-1407 (another part). The floor term `0.04 * |slow| + 0.08` means a drop of less than about 7 percent of the slow average (1.75 times 4 percent) can never lower the gate. The gate is one-sided: improvement never changes it. The state survives a resume.

### 35. When evaluations happen

- What it does: An evaluation runs before any training (labelled step 0) and each time the collected steps pass a multiple of the evaluation interval. A last one runs at the budget if the budget is not a multiple.
- How: `while env_steps >= next_eval: do_eval(next_eval)`. The stored `step` is the nominal multiple. The true count is stored as `actual_env_steps`.
- Where: lines 2391-2395, 2495-2500.
- Setting: evaluation interval per task (entry 1).
- Why: stated in `src/eval/protocol.py` docstring.
- Notes: Training pauses during evaluation and `wall_time_sec` includes evaluation time.

### 36. Which policy is evaluated and with which statistics

- What it does: Evaluation uses the averaged actor `actor_ema` with the target encoder `enc_targ` and the target copy of the observation statistics, copied to the processor.
- How: `CleanCPUEvalActor` copies both networks, traces a step-by-step version of the history encoder, normalises with `obs_mean_targ`, `1/sqrt(obs_var_targ + 1e-8)` and `1/sqrt(delta_sq_targ + 1e-6)`, clips with `obs_clip` = 10 and `delta_clip` = 5, and outputs `tanh(mu)` clipped to [-1, 1]. No noise.
- Where: lines 1653-1662, 1751-1766, `eval_actor.py` lines 18-247.
- Setting: `use_ema_target_rms` = True, `obs_clip` = 10.0, `delta_clip` = 5.0.
- Why: stated in the configuration comment for `sf_collect_y` (evaluation uses `actor_ema`).
- Notes: The evaluation actor rebuilds the history encoder incrementally with its own code. It is a second implementation of the encoder's forward pass and must be kept in step with the training one by hand. Its start-of-episode memory is the response to all-zero inputs.

### 37. Evaluation protocol

- What it does: Runs 16 full episodes one after another in a freshly built single environment with fixed seeds and reports summary statistics.
- How: Episode `k` is reset with seed `100000 + 131 * k`. The same 16 seeds are used at every evaluation, for every training seed and every algorithm. Reported: mean, interquartile mean (the mean of the middle half, here the middle 8 of 16 returns), standard deviation, median, minimum, maximum, mean length and, when the environment reports `is_success`, the fraction of episodes in which it was ever 1.
- Where: `src/eval/protocol.py` lines 48-63, 91-142. Call at `trainer.py` line 1766.
- Setting: `eval_episodes` = 16.
- Why: stated in the protocol docstring ("held-out deterministic evaluation seeds").
- Notes: The evaluation environment is built by `make_env`, not by the batch wrapper used for training. For ManiSkill the training wrapper ignores early termination. Whether the evaluation environment does the same was not checked here and should be.

### 38. Diagnostics attached to each evaluation record

- What it does: Adds learner and collector numbers to the evaluation result.
- How: From the diagnostics vector `diag_buf`, which holds values from the most recent update only: `q_pred` (mean predicted value, slot 1), `v_ctrl_bias` (mean absolute gap between the model's value and the target value, slot 2), `lam_phys` (slot 4), `alpha` (entropy weight, slot 5), `log_std` (mean, slot 6), `critic_grad_norm` (slot 9), `actor_grad_norm` (slot 11), `actor_ema_rms_drift` (slot 12), `w_gae_mean` (slot 13), `w_agpi_mean` (slot 14), `sf_c_t` (slot 15), `ns_sf_gate` (slot 16). `eff_horizon` is different: it is the mean effective return length averaged over all critic and actor batches since the previous evaluation. Also `live_ret_gate`, `total_updates`, `actual_env_steps`, `wall_time_sec`, and `vram_reserved_mib`, the largest memory reserved on the card since the process started.
- Where: lines 1745-1786.
- Setting: fixed in code.
- Why: inferred.
- Notes: Apart from `eff_horizon`, every learner diagnostic is a single-update snapshot and so is noisy. The step-0 record holds zeros because no update has run.

### 39. Collector diagnostics in the record

- What it does: Summarises the episodes finished since the previous evaluation.
- How: `collector_ep_count` is the number of finished episodes. `collector_ep_return_mean` is their mean return, or exactly 0.0 when none finished. `collector_success_rate` appears only if success information was ever seen and at least one episode finished. `collector_probe_step_frac` is probe steps divided by all steps. Grasp fields appear only for environments that report grasping.
- Where: lines 1787-1799.
- Setting: fixed in code.
- Why: inferred.
- Notes: A `collector_ep_return_mean` of 0 with `collector_ep_count` 0 means "no data", not "return zero". The mean mixes all three worker roles, the live actor and, in the first interval, random warm-up episodes, so it is not comparable with the evaluation return.

### 40. Checkpoint files

- What it does: Four kinds of file are written under `<results>/<algo_name>_ckpts/`.
- How: `best` is written when the interquartile mean of an evaluation is strictly higher than any before (not at step 0). `step<N>` is written at every evaluation. `final` is written at the end. These three hold only the target encoder, the averaged actor, the target critic, the target observation statistics, the configuration, task, seed and step. `latest` is written at every evaluation and on a stop request and holds the full training state (entry 41). Files are written to a temporary name and renamed, so a crash cannot leave a half-written file.
- Where: lines 1650, 1664-1740, 1801-1807, 2501.
- Setting: `save_checkpoints` = True, `save_every_eval_ckpt` = True, `auto_resume_ckpt` = True.
- Why: inferred.
- Notes: "Best" is chosen on the same 16 episodes that are reported, from a single evaluation, so the best checkpoint's score is biased upward.

### 41. Contents of the full `latest` checkpoint

- What it does: Stores what is needed to continue learning.
- How: In addition to entry 40: live encoder, critic, actor, the random network distillation networks, the entropy weight, the state of all four optimisers, the live running statistics with their counts, the scale estimates `perc_scale_ema`, `mad_2std_ema`, `gae_res_std_ema`, `ema_decay_gpu`, the statistics of the actor optimiser's gate including the live return gate state (`live_ret_gate`, `live_ret_waves`, `live_ret_f`, `live_ret_s`, `live_ret_var`), `total_updates`, `best_eval_iqm` and the list of all evaluation records so far.
- Where: lines 1693-1736.
- Setting: `auto_resume_ckpt` = True.
- Why: stated in the section comment ("Optional Atomic Auto-Resume").

### 42. Automatic resume and what is not restored

- What it does: At start-up, if a matching `latest` file exists with a step count between 0 and the budget, the state of entry 41 is loaded and the run continues from that step count.
- How: Task and seed must match. After loading, `env_steps` and `buffer.total_steps` are set to the saved step. The random warm-up is skipped. Updates are held back until the new buffer holds at least `max(history_len + phys_horizon + 2, eff_warmup // num_envs)` time steps, which is 125 vector steps (4,000 environment steps) with 32 environments. If loading fails for any reason the run starts from scratch with a printed warning.
- Where: lines 2298-2397, 2468, 2489.
- Setting: `auto_resume_ckpt` = True.
- Why: inferred.
- Notes: The replay buffer is not saved, so a resumed run starts with an empty buffer and has lost all earlier experience, including the random warm-up data. The uniform "old" half of every batch then draws from a few thousand fresh steps. Also not restored: environment state (all environments reset), the collector's random generator (it restarts from the same seed), the noise vectors, probe counters, running episode returns, the diagnostics vector, `nan_count`, the wall-clock origin (so `wall_time_sec` restarts near 0) and the recorded update graph. A resumed run is therefore not equivalent to an uninterrupted one. The configuration stored in the checkpoint is not compared with the current one.

### 43. Graceful shutdown

- What it does: A termination signal does not kill the run mid-update. The run finishes the current collect-and-update round, saves `latest`, closes the environments and exits with code 143.
- How: The handler for `SIGTERM` only sets a flag. The flag is checked after each update phase and after each warm-up step. The previous handler is put back when training ends. The handler is installed only when training runs in the main thread.
- Where: lines 2399-2425, 2439-2440, 2492-2493, 2502-2504.
- Setting: fixed in code.
- Why: stated in the section comment ("Graceful SIGTERM Drain").
- Notes: No evaluation is run on shutdown. The saved step is the true step count at that moment. If the signal arrives during warm-up, the checkpoint is still written and a later resume skips the rest of the warm-up. The interrupt signal from the keyboard is not handled this way.

### 44. Final result file

- What it does: At the end one file `<results>/<algo_name>/<task>_seed<seed>.json` is written with the learning curve and summary numbers.
- How: From `save_run_result`: `final_mean_return` and `final_iqm_return` (last evaluation), `best_mean_return` (largest evaluation mean), `aulc_mean_return` and `aulc_iqm_return` (area under the evaluation curve against steps by the trapezoid rule, divided by the step range, so it is the time-averaged return including the step-0 evaluation), `final_success_rate` (-1 if the task reports no success), `wall_time_sec`, the full configuration, all evaluation records, and `extra_metrics`. The trainer then adds `late3_iqm_return`, the plain mean of the interquartile means of the last three evaluations, and overwrites `budget_steps` with the budget actually used. `extra_metrics` holds: `budget_steps_actual`, `total_env_steps`, `total_actor_updates`, `total_critic_updates` (actor updates times 4), `utd` (0.125), `critic_utd` (0.5), `late3_iqm_return`, `nan_count`, `final_eff_horizon`, `mean_eff_horizon` (mean over evaluations except the first), last-update snapshots `final_v_ctrl_bias`, `final_lam_phys`, `final_alpha`, `final_log_std`, `final_critic_grad_norm`, `final_actor_grad_norm`, `final_actor_ema_rms_drift`, `final_w_gae_mean`, `final_w_agpi_mean`, `final_sf_c_t`, `final_ns_sf_gate`, then `final_live_ret_gate` and `peak_vram_reserved_mib`.
- Where: `trainer.py` lines 2508-2557, `protocol.py` lines 145-188.
- Setting: fixed in code.
- Why: inferred. Averaging the last three evaluations reduces the noise of a single 16-episode evaluation.
- Notes: The file is written only when the run reaches its budget. A run that is still going or was stopped has no result file, and its curve lives only in the `checkpoints` list inside the `latest` checkpoint. With evaluation every 250,000 steps on a 2,000,000-step budget, `late3_iqm_return` spans the last 500,000 steps. The runner skips a job whose result file already reaches the budget with a matching configuration (`runner.py` lines 969-977) and takes a file lock so the same job cannot run twice.

### 45. Numerical settings at start-up that affect this part

- What it does: Sets global numerical behaviour before anything else.
- How: One processor thread for the tensor library, reduced-precision matrix multiplication allowed on the graphics card, and the global seed set from the run seed. Collection and evaluation run in full 32-bit precision. The collector's `evaluate` calls on the target critic and the rollouts in entry 18 are made without the mixed-precision context.
- Where: lines 123-127.
- Setting: fixed in code.
- Why: inferred (speed).

### Present in the code but off in version 10

- `collection_mode="block_mixed"` with `assign_block_roles`: every block of `block_len` steps the roles are reshuffled into half noisy workers, one quarter noise-free workers and one quarter workers that take one single random action per block. Off (`collection_mode` = "ar1").
- `build_policy_follow_block_cache` and `credit_mode="pol_follow"` or `"td1"`: block-wise returns that follow noise-free stretches, and plain one-step targets. Off (`credit_mode` = "td_lambda").
- Snapshot copies `enc_snap` and `actor_snap` for collection: only used in "block_mixed". They are still created and refreshed once at start and on resume.
- `expl_optimism_beta` (value 0.0): half of the workers would pick, among four noisy candidate actions, the one with the highest critic mean plus a bonus for disagreement between the two critics.
- `use_held_subset_motions` (False): half of the full-noise workers would add a constant random offset to a few action dimensions for 8 to 32 steps.
- Probe scheduling by episode position (`held_switch_step`): used only when `use_equil_subspace_probes` is False. The variable is still updated at every episode end.
- Probe choice without random network distillation (lines 2069-2085): one random candidate, no value guard. Used only when `use_rnd_frontier` is False.
- The value guard without a matched baseline (lines 2028-2045). Off because `use_matched_drop_guard` is True.
- `retrace_c_mode="exact_is"`: would store the log-probability of the executed action in `beh_logp`. Off (`retrace_c_mode` = "hybrid"), so `beh_logp` is all zeros.
- `compute_td_retrace_targets` in `buffer.py`: used only with `credit_mode="td_retrace"`.
- `extract_world_model_slice` in `buffer.py`: older version of the future slice, no caller in this path.
- The per-environment list of plain environments (`batch_env is None`): not used by any version-10 arm.
- Statistics taken from the live running values for evaluation and checkpoints (`use_ema_target_rms` = False branch).
- The extra warm-up rule and the chunk sampling that avoids the newest steps (`seq_include_newest` = False branches).

### Things that look wrong or risky

- Resume does not restore the replay buffer. A resumed run restarts with an empty buffer, fully trained networks and no warm-up data, and waits only 4,000 fresh steps (with 32 environments) before updating again. Any run that was interrupted and resumed is not comparable with an uninterrupted one, and a drop in return shortly after a resume is to be expected. The result file does not record that a resume happened.
- The data-collecting policy (live `actor`) is not the evaluated policy (`actor_ema`). The live return gate and all collector diagnostics describe the former, the reported score the latter.
- Roles are fixed for the whole run and tied to the environment index, and so are the noise time constants. Environment 0 is always a clean worker with independent noise. Nothing rotates.
- `collector_ep_return_mean` is written as 0.0 when no episode ended in the interval. On tasks with long episodes and short evaluation intervals this can be read as a collapse.
- The live return gate takes one sample per vector step on which a clean episode ends. On ManiSkill this is a mean of 64 synchronised episodes. On tasks with early termination it is often one episode, so the same constants (rates 0.25 and 0.03, start after 5 waves) mean very different amounts of experience and noise from task to task. The slow average with rate 0.03 needs about 33 waves to settle, which on ManiSkill with 50-step episodes is about 420,000 environment steps and with 1,000-step episodes far longer than the run.
- The first clean episodes after warm-up began under random actions but are counted as clean returns, and they initialise both the fast and the slow average.
- Stagnation for probes is measured in units of the observation's spread, using running statistics that keep changing, with fixed thresholds 0.22 and 0.44. How often probes fire therefore depends on the observation scaling of each task. `collector_probe_step_frac` should be checked per task.
- Only two time-limit endings per 64-step chunk are bootstrapped from the correct pre-reset observation (entry 4).
- If the vector environment does not provide a final observation, the stored next observation at an episode end is silently the reset observation (entry 3).
- `coll_noise_rms` is stored for every step and never used. `is_on_policy` and `beh_logp` are stored and are constant in this mode.
- Whether the history cache is used depends on free graphics card memory at start-up, which can differ between otherwise identical runs when several jobs share a card.
- "Best" checkpoint selection and the reported evaluation use the same 16 fixed episodes.
- The evaluation environment is created through a different constructor from the training environments. For ManiSkill, training ignores early termination. Equality of the two set-ups was not verified in this part.
- Not-a-number values in the update diagnostics are only counted, never acted on.

---

## Part 5. Preset lineage, per-task settings, environments and evaluation protocol

A run is described by a preset name (called an "arm" in the code) and a task name. `build_config` in `src/clean_rl/runner.py` looks the preset up in the dictionary `ARM_PRESETS`, adds a few values that depend on the task family (number of parallel environments, how many environment steps are collected between update rounds, the step budget and the evaluation interval), and returns a `CleanRLConfig`. `run_worker` then builds the training environments, takes a file lock, and calls `train_clean_rl`. Training environments for every preset from version 4 onward come from `StandardizedGPUBatchEnv`, which runs ManiSkill3 tasks on the graphics card and every other task in parallel processor processes. Evaluation always goes through `evaluate_policy` in `src/eval/protocol.py`, which builds one single processor environment and plays 16 episodes with fixed seeds. The publication benchmark in `src/eval/paper_benchmark.py` wraps the same worker with longer step budgets, runs five baselines through the same evaluation function, and turns the result files into normalised scores and suite statistics.

All values below were checked by resolving the presets with the project's python (`build_config(arm, task)` followed by `dataclasses.asdict`), not by reading alone. The check scripts are in /tmp/claude-1006/s/271455688257/scratchpad/part5/ (`lineage.py`, `raw.py`, `envcheck.py`). Each reason is marked "stated" (it appears in a code comment or a document in `doc/`) or "inferred" (my reading).

Files covered: `src/clean_rl/runner.py`, `src/envs/suite.py`, `src/envs/suite_ext16.py`, `src/eval/protocol.py`, `src/eval/paper_benchmark.py`. Three files outside the assigned list had to be read because the version 10 environments and task lists live there: `src/eval/external_robotics_generalization.py`, `src/eval/external_robotics_2m_benchmark.py` and `scripts/run_v10_paper_daemon.py`.

---

## Part 5, section A. Lineage of the presets

`ARM_PRESETS` holds 45 presets. There is no `ARM_PRESETS[...]` inheritance before version 10. Versions 4 to 9 each spread the shared dictionary `_V4_HIGH_VRAM_BASE` (runner.py lines 25 to 60) and then repeat every other key by hand, so each version preset is a full copy of the previous one with edits. Only `v10_unified` inherits by reference: `_V10_FROZEN_UNIFIED = {ARM_PRESETS["v9_unified"], ...}` (lines 746 to 750), and every `v10_*` ablation spreads `_V10_FROZEN_UNIFIED`.

The chain of main presets used for the tables is: dataclass defaults, `td1` and `td_retrace` (wave 1), `v2_retrace`, `v3_lambda_fast`, `v4_unified`, `v5_unified`, `v6_unified`, `v7_gae_unified`, `v8_opt_unified`, `v9_unified`, `v10_unified`. "Old value" is the resolved value in the previous main preset of the chain. Three values are not in the preset but are set by `build_config` from the preset name prefix, and they are listed in the step where they change: `num_envs`, `update_every_env_steps` and the final `iters_per_update`. Values shown are for a task in the default family (for example `walker2d_posonly`).

Many keys were added to a preset with a value equal to today's dataclass default. They are listed as "added" because that version introduced the mechanism they tune, even though the resolved value does not differ from the default.

### A.0 Starting point: the dataclass defaults

The `CleanRLConfig` defaults (config.py) are the wave 1 design. The parts that no preset ever overrides, and which are therefore the same in `v10_unified`, include: `gamma=0.99`, `phys_horizon=3`, `use_action_bypass=True`, `use_mve_rollout=True`, `num_blocks=2`, `ensemble_size=2`, `mve_lam_max=0.65`, `det_centerline_weight=0.25`, `init_alpha=0.015`, `alpha_min=1e-4`, `alpha_max=0.25`, `entropy_base_per_dim=-0.56`, `entropy_logdim_slope=-0.06`, `entropy_min_per_dim=-0.70`, `log_std_min=-5.0`, `log_std_max=1.5`, `min_expl_std=0.06`, `lr=3e-4`, `enc_lr_scale=0.60`, `tau=0.005`, `max_grad_norm=10.0`, `warmup_steps=4000`, `recent_batch_frac=0.50`, `obs_clip=10.0`, `delta_clip=5.0`, `eval_episodes=16`, `use_cuda_graph=True`, `save_checkpoints=True`, `block_len=64`, `retrace_onpol_lam=1.0`, `retrace_c_mode="hybrid"`, `expl_optimism_beta=0.0`, `use_held_subset_motions=False`, `mps_yield_every_replays=8`.

### A.1 Wave 1 (`td1`, `td1_fast`, `pol_follow`, `td_retrace`)

| Preset | Key | Default | Value | Reason |
|---|---|---|---|---|
| `td1` | `credit_mode` | `"td_retrace"` | `"td1"` | One-step value targets as the plain reference. Inferred. |
| `td1` | `collection_mode` | `"block_mixed"` | `"ar1"` | Smooth correlated action noise on every worker. Stated in the config.py comment on `collection_mode`. |
| `td1_fast` | `iters_per_update` | 2 | 8 | Four times the updates per environment step. Stated in `doc/2026-12-29_review_of_clean_rl_results_and_next_steps.md` (table column "4 times the updates"). |
| `pol_follow` | `credit_mode`, `collection_mode`, `block_len` | | `"pol_follow"`, `"block_mixed"`, 64 | Collect in 64-step blocks with a frozen copy of the policy and credit rewards along recorded policy steps. Stated in the config.py comment. |
| `td_retrace` | `credit_mode`, `collection_mode` | | `"td_retrace"`, `"block_mixed"` | Multi-step off-policy target. Inferred. |
| `td_retrace` | `retrace_horizon`, `retrace_onpol_lam`, `retrace_expl_lam`, `retrace_kappa`, `retrace_c_mode` | | 64, 1.0, 0.92, 0.50, `"hybrid"` | Trace weight 1.0 on recorded policy steps, 0.92 on exploratory steps, shrinking by `exp(-kappa * deviation)`. Stated in config.py comments. |

Resolved resource values in waves 1 to 3: `num_envs=8`, `update_every_env_steps=16`, `iters_per_update=2`, which is 0.125 actor updates per environment step.

### A.2 Version 2 (`v2_retrace`, compared with `td_retrace`)

| Key | Old | New | Reason |
|---|---|---|---|
| `collection_mode` | `"block_mixed"` | `"ar1"` | Back to smooth noise on all workers. Inferred. |
| `retrace_expl_lam` | 0.92 | 0.96 | Longer credit on exploratory steps. Inferred. |
| `retrace_kappa` | 0.50 | 1.0 | Faster trace decay with action deviation. Inferred. |
| `retrace_excess_mode` | False | True | Only deviation above a threshold shortens the trace. Stated in the config.py comment. |
| `init_val_bias_gaussian` | False | True | Start the value distribution centred on zero. Stated in the config.py comment. |
| `scale_floor` | 1.0 | 0.15 | Smaller floor on the policy-loss scale so that small returns still give a learning signal. Stated in the review document (section 5.3). |
| `use_simbav2_proj` | False | True | Row-norm projection on critic and actor trunks. Stated in the config.py comment. |

Side presets: `v2_td1_fast_proj` is the same with `credit_mode="td1"` and `critic_updates_per_actor=4`. `v2_td1_fast_held` adds `proj_mode="unit"` and `use_held_subset_motions=True`. The version 4 document calls `v2_td1_fast_proj` the first single recipe that solved both the Adroit door and the ManiSkill3 cube stacking.

### A.3 Version 3 (`v3_lambda_fast`, compared with `v2_retrace`)

| Key | Old | New | Reason |
|---|---|---|---|
| `credit_mode` | `"td_retrace"` | `"td_lambda"` | The Retrace target overshot the largest possible return on the Adroit door (predicted value 3,171 against a ceiling near 2,000). A convex blend of returns cannot overshoot. Stated in the version 4 and version 7 documents. |
| `critic_updates_per_actor` | 1 | 2 | Delayed-reward tasks needed more critic updates. Stated in the version 4 document, section 1. |
| `proj_mode` | `"unit"` | `"bounded"` | Unit row normalisation multiplied the residual layer by ten at start-up. Stated in the version 4 document. |
| `retrace_expl_lam` | 0.96 | 0.95 | Tuning. Inferred. |
| `retrace_kappa` | 1.0 | 0.50 | Tuning. Inferred. |
| `retrace_std_floor` | 0.06 | 0.25 | Floor on the policy standard deviation inside the deviation measure so that a sharp policy does not cut the trace to one step. Stated in the config.py comment. |
| `use_v_targ_stoch` | False | True | Score noisy actions around the policy in the value target so that knife-edge gaits are not overrated. Stated in the review document (section 5.1) and the version 4 document. |
| `val_smooth_eps` | 0.0 | 0.02 | Label smoothing on the value target. Inferred. |

Side presets: `v3_td1_fast` (one-step, 4 critic updates) and `v3_lambda_unit` (unit projection, 4 critic updates, no target smoothing).

### A.4 Version 4 (`v4_unified`, compared with `v3_lambda_fast`). Introduces `_V4_HIGH_VRAM_BASE`

| Key | Old | New | Reason |
|---|---|---|---|
| `history_len`, `use_dilated_hist` | 8, False | 16, True | Longer memory so hidden speeds, mass changes and actuator delays can be read from history. Stated in the version 4 document, part 1. |
| `sys_dim`, `mh_dim`, `hist_hidden_dim`, `enc_hidden_dim`, `dyn_hidden_dim`, `ctrl_hidden_dim` | 32, 64, 160, 256, 256, 384 | 48, 80, 256, 384, 384, 512 | Wider networks to make use of the large graphics card memory. Stated in the version 4 document, section 3. |
| `num_bins`, `vmin_symlog`, `vmax_symlog` | 101, -10.0, 10.0 | 201, -10.5, 10.5 | Finer value distribution. Stated in the version 4 document, section 3 (the range change is not explained). |
| `batch_size` | 512 | 1024 | Larger batches. Stated in the version 4 document, though it says 2,048 where the code has 1,024. |
| `seq_batch_chunks` | 0 | 128 | Number of sequence chunks for the multi-step target is set separately from the batch size. Stated in the config.py comment. |
| `seq_include_newest` | False | True | The earlier sequence sampler skipped the newest 48 steps per environment. Stated in the version 4 document, part 2. |
| `use_gpu_window_cache`, `window_cache_max_steps` | False, 2,200,000 | True, 2,500,000 | History windows are prebuilt in graphics card memory. Stated. Resource setting. |
| `use_bf16_amp` | False | True | 16-bit network forward passes with 32-bit losses. Stated in the config.py comment. Resource setting that also changes numerics. |
| `save_every_eval_ckpt` | False | True | Keep a checkpoint at each evaluation for later inspection. Inferred. |
| `bounded_proj_min_cap` | 1.0 | 0.20 | The cap of 1.0 let the residual layer (initial norm 0.1) grow tenfold. Stated in the version 4 document, part 3. |
| `use_pure_latent_mve` | False | True | Imagination fed reconstructed observations into the policy, which had never seen such inputs. Stated in the version 4 document, section 1 item 1. |
| `use_ema_target_rms`, `rms_outlier_sigma` | False, 8.0 | True, 8.0 | The evaluation policy used slowly averaged networks with an instant observation normaliser, and one violent fall rescaled its inputs by 44 to 62 percent. Stated in the version 4 document, section 1 item 2. |
| `actor_prox_coef` | 0.0 | 0.03 | Small penalty on jumping away from the averaged policy, after Hopper threw away a good gait in 25,000 steps. Stated in the version 4 document, part 3. |
| `scale_floor` | 0.15 | 0.02 | The 0.15 floor shrank the policy signal about fifteen times on tasks with tiny early returns. Stated in the version 4 document. |
| `v_targ_samples`, `v_targ_smooth_scale` | 1, 0.75 | 2, 0.75 | A plus and minus pair of noisy actions in the value target. Stated in the runner.py comment at line 56. The document says four samples. |
| `val_smooth_eps` | 0.02 | 0.0 | Dropped, back to exact two-bin targets. Inferred from the config.py comment "unbiased". |
| `iters_per_update` (preset) | 2 | 4 | World model and actor get twice the updates per environment step (0.25). Stated in the runner.py comment at line 58. |
| `retrace_horizon` | 64 | 32 | Shorter look-ahead window. Inferred. |
| `retrace_expl_lam`, `retrace_kappa`, `retrace_excess_thr`, `retrace_std_floor` | 0.95, 0.50, 1.0, 0.25 | 0.92, 0.60, 0.85, 0.20 | Tuning of the trace rule. Inferred. |
| `clean_worker_frac` | 0.0 | 0.25 | A quarter of the workers follow the policy with 0.2 times the noise so the critic sees real policy consequences. Stated in the version 4 document, part 4. |
| `use_openloop_subspace_probes`, `probe_worker_frac`, `probe_hold_min`, `probe_hold_max` | False | True, 0.25, 12, 24 | A quarter of the workers hold a direct command on a few joints for 12 to 24 steps. Additive noise moved the apple by less than 0.3 centimetres because the policy pushed back. Stated in the version 4 document, section 1 item 4. |
| `use_rnd_frontier` | False | True | A novelty detector steers the probes and the critic vetoes probes expected to drop the object. Stated in the version 4 document, part 4. |
| `num_envs` (from `build_config`) | 8 | 32 | `is_high_vram` is true for names starting `v4_` and later. Resource setting that also changes the worker split. Inferred. |
| `update_every_env_steps`, `iters_per_update` (resolved) | 16, 2 | 32, 8 | Follows from 32 environments and the 0.25 ratio. |

Side presets: `v4_bridge_lambda` (the trace and retention changes on the small version 3 networks), `v4_td1_matched` (trace weight 0, no probes), `v4_core_lambda` (no probes).

### A.5 Version 5 (`v5_unified`, compared with `v4_unified`)

No design document for versions 5 and 6 was found in `doc/`. Reasons are from comments in config.py and runner.py.

| Key | Old | New | Reason |
|---|---|---|---|
| `vmin_symlog`, `vmax_symlog` | -10.5, 10.5 | -12.5, 12.5 | Wider value range. Inferred. |
| `atom_scale` | 1.0 | 0.15 | Finer value resolution for small rewards. Inferred. |
| `recent_window_total_steps` | 24,000 | 128,000 | Larger window for the "recent" half of each batch. Inferred. Version 7 judges this too wide. |
| `use_asym_probe_trace`, `probe_trace_lam`, `probe_trace_margin` | False | True, 0.88, 0.05 | Inside a multi-step probe, let good surprises travel back along the trace instead of cutting everything. Stated in the config.py comment. |
| `agpi_coef`, `agpi_delta_gate`, `agpi_ramp` | 0.0 | 0.30, 0.12, 0.25 | Pull the policy mean toward stored actions that four critics agree are better. Stated in the config.py comment. |
| `probe_max_dims` | 0 (no cap) | 6 | Cap on how many joints a probe holds. Stated in the config.py comment. |
| `kin_cur_weight` | 1.0 | 0.20 | Less weight on copying the current noisy reading in the world model loss. Stated in the config.py comment. |
| `update_every_env_steps`, `iters_per_update` (resolved) | 32, 8 | 128, 32 | `build_config` sets a minimum of 128 environment steps between update rounds for names starting `v5_` and later. Not stated. The actor ratio stays 0.25. |

Side preset: `v5_no_agpi` (`agpi_coef=0.0`).

### A.6 Version 6 (`v6_unified`, compared with `v5_unified`)

| Key | Old | New | Reason |
|---|---|---|---|
| `iters_per_update` (preset) | 4 | 2 | Actor and world model back to 0.125 updates per environment step. Stated in the runner.py comment at line 294. |
| `critic_updates_per_actor` | 2 | 4 | Critic stays at 0.5 updates per environment step and each of the four critic updates uses a different quarter of the sequence targets. Stated in the runner.py comment at line 295. |
| `use_equil_subspace_probes`, `probe_stag_vel_thr`, `probe_stag_eff_thr`, `probe_stag_steps`, `probe_drop_guard` | False | True, 0.22, 0.28, 4, 0.15 | Probes fire only when the body has stopped moving for 4 steps, and hold at most half of the joints. Stated in the config.py comment. |
| `probe_hold_max` | 24 | 20 | Tuning. Inferred. |
| `probe_max_dims` | 6 | 5 | Tuning. Inferred. |
| `mve_on_centerline` | True | False | Imagination runs only on the sampled action, the mean action is scored directly by the critics, halving imagination cost. Stated in the config.py comment. |
| `use_sparse_symexp_ce` | False | True | Faster exact form of the value loss. Stated. Speed setting. |
| `use_torch_compile` | False | True | Compile the multi-step target scan. Stated. Speed setting. |
| `iters_per_update` (resolved) | 32 | 16 | Follows from the ratio change. |

### A.7 Version 7 (`v7_gae_unified`, compared with `v6_unified`)

All reasons are stated in `doc/2026-12-29_v7_gae_literature_panel_and_design.md`.

| Key | Old | New | Reason |
|---|---|---|---|
| `use_hop_cv_gae`, `gae_cv_kappa` | False | True, 4.0 | The multi-step target picked up a downward bias from noisy stored actions. A correction term is added and the result is clamped between the multi-step return and the bootstrap value, so it cannot overshoot. Gap 1 and pillar 1. |
| `use_adaptive_lam`, `adaptive_lam_base`, `adaptive_lam_max`, `adaptive_lam_ep_scale` | False | True, 0.90, 0.965, 0.15 | The trace weight rises toward 0.965 where the two value heads disagree and falls to 0.90 where they agree. Gap 2 and pillar 2. |
| `retrace_horizon` | 32 | 64 | The 32-step chunk left on average 24.5 steps of look-ahead, shorter than the 50-step reward delay. Gap 3. |
| `seq_batch_chunks` | 128 | 64 | Half the chunks at twice the length keeps the cost equal. Pillar 3. |
| `seq_tile_width` | 16 | 32 | Start positions cover 32 columns with no overlap, leaving 33 to 64 steps of look-ahead. Pillar 3. |
| `recent_window_total_steps` | 128,000 | 36,000 | 128,000 steps was 43 percent of a 300,000-step run. Gap 3. |
| `recent_min_per_env` | 0 | 384 | Floor so the 256-environment tasks still keep about four episodes per environment. Pillar 3. |
| `gae_qprop_coef` | 0.0 | 0.18 | Fresh multi-step returns only trained the critic and reached the actor about 150 to 200 updates later. This pulls the policy mean toward fresh actions that did better than expected. Gap 4 and pillar 4. |
| `gae_res_sigma_gate`, `gae_denom_gate`, `gae_scale_denom_frac`, `gae_act_excess_thr`, `gae_act_kappa` | (new) | 2.0, 0.07, 0.20, 1.25, 0.60 | Noise floors and action-deviation limits for that pull. Pillar 4. |

Side preset: `v7_critic_gae_only` (`gae_qprop_coef=0.0`).

### A.8 Version 8 (`v8_opt_unified`, compared with `v7_gae_unified`)

Reasons are stated in `doc/2026-12-29_v8_optimizer_panel_and_schedule_free_design.md` unless noted.

| Key | Old | New | Reason |
|---|---|---|---|
| `opt_mode` | `"adamw"` | `"laprop_sf"` | About 28 percent of runs dropped after their peak while the critic value kept rising. The cause was traced to the averaged actor drifting on flat reward plateaus. Critic and world model switch to the LaProp optimiser, the actor to a schedule-free variant where the averaged actor is part of the optimiser. |
| `opt_beta1`, `opt_beta2`, `opt_eps` | (new, optimiser defaults before were 0.9, 0.999, 1e-8) | 0.90, 0.995, 1e-5 | The tiny epsilon turned sampling noise into full-size steps on flat plateaus. The faster second moment recovers sooner after a jump in scale. |
| `actor_lr_scale` | 1.0 | 1.67 | Actor learning rate 5e-4. Reason not found in what I read. |
| `actor_ema_tau` | 0.004 | 0.005 | Used as the fixed floor of the averaging weight. Stated in the config.py comment on `sf_actor_warmup_steps`. |
| `sf_actor_beta`, `sf_actor_inner_mom`, `sf_actor_u_clip`, `sf_actor_warmup_steps` | (new) | 0.80, 0.50, 3.5, 200 | Interpolation between fast and averaged actor weights, a short momentum filter, a clamp on the normalised step, and a 200-update warm-up. Stated in config.py comments. |

Side preset: `v8_laprop_only` (`opt_mode="laprop"`, `actor_lr_scale=1.0`, `actor_ema_tau=0.004`).

### A.9 Version 9 (`v9_unified`, compared with `v8_opt_unified`)

All reasons are stated in `doc/2026-12-30_v9_literature_panel_and_audited_design.md`.

| Key | Old | New | Reason |
|---|---|---|---|
| `actor_lr_scale` | 1.67 | 1.0 | The higher actor learning rate with a weakened anchor let the fast actor run away from the averaged one (`walker2d_posonly` fell from 3,033 to 1,302). Root cause 1. |
| `actor_ema_tau` | 0.005 | 0.004 | Now the largest averaging weight, not a floor. Pillar 1. |
| `use_ns_sf`, `ns_sf_c_min`, `ns_sf_alpha`, `ns_sf_kappa_w`, `ns_sf_dual_leash`, `ns_sf_drift_beta` | False | True, 0.0, 2/3, 0.08, 0.001, 0.003 | A fixed floor meant the deployed policy kept absorbing batch noise forever. The averaging weight now decays toward zero while learning is stationary and snaps back when the critic or the policy heads show a real change. Pillar 1. |
| `prox_dual_scale` | False | True | The schedule-free interpolation diluted the anchor five times. This multiplies it back by 3 to 5. Root cause 1. |
| `sf_collect_y` | False | True | The collector acts with the fast actor, evaluation and value targets use the averaged actor. Pillar 1. |
| `use_enc_proj` | False | True | World model layers had grown 61 to 110 times in norm. Bounded row norms now apply to every world model trunk and convolution. Root cause 1. |
| `perc_tau` | 0.0 (which meant `tau=0.005`) | 0.003 | The target encoder and normaliser are slowed and cooled together with the actor (`min(0.003, 0.75 * c_t)`). Pillar 1. |
| `z0_tether_coef` | 0.0 | 0.25 | Loss tying the live latent state to the target latent state at the first step. Pillar 1. |
| `probe_lam_neg` | 0.0 | 0.50 | Inside a probe only good news travelled back, so a false value plateau of about 600 on the Adroit door took 500,000 steps to deflate. Bad news now travels back at half weight. Root cause 2. |
| `use_pose_stag_filter` | False | True | Velocity jitter on the Unitree humanoid hid the fact that the body was stopped, so no probe ever fired on `ms3_unitree_g1_transport_box`. Root cause 3. |
| `use_prop_probe_dims` | False | True | Largest number of held joints grows with the number of actuators: `min(act_dim // 2, max(5, ceil(0.4 * act_dim)))`. Stated in the config.py comment. |
| `use_matched_drop_guard` | False | True | The probe veto compared values from two different networks and vetoed safe probes. Root cause 3. |
| `auto_resume_ckpt` | False | True | Atomic checkpoints and resume after a graceful stop, after a forced kill damaged other jobs sharing a graphics card. Root cause 4. Resource setting. |

Side preset: `v9_fixed_sf` (`use_ns_sf=False`).

### A.10 Version 10 (`v10_unified`, compared with `v9_unified`)

Reasons are stated in `doc/2026-12-30_v10_freeze_and_paper_benchmark_protocol.md`, section 1.2.

| Key | Old | New | Reason |
|---|---|---|---|
| `use_centered_live_ns_gate` | False | True | Version 9 subtracted the slow average in the denominator of the critic drift score but not in the numerator, so the wake-up signal fired while a learned gait simply filled the replay buffer and the averaging weight never cooled. Version 10 centres the score, drops the critic-loss spike signal, and adds a gate from the live returns of the clean workers. |
| `window_cache_max_steps` | 2,500,000 | 4,500,000 | Keeps the prebuilt history window cache active for the 2 million and 4 million step runs. Resource setting. The base dictionary keeps 2,500,000 so older presets resolve as before. |

Nothing else differs between `v9_unified` and `v10_unified` in the resolved configuration. The trainer behaviour behind `use_centered_live_ns_gate` is covered by the part on the trainer.

Places where a design document and the code disagree: the version 4 document describes an ensemble of 4 models, a batch of 2,048 and 4 target samples, and the code has `ensemble_size=2`, `batch_size=1024`, `v_targ_samples=2`. The version 10 document's ablation table lists `v10_no_slow_bounded_perc` without `ablate_no_perc_cocool=True`, which the code sets. The same document's heading says 20 ablation arms and the code defines 21.

---

## Part 5, section B. Values set outside the preset

### B1. Preset lookup and result name
- What it does: Copies the preset dictionary and sets the name under which results are stored.
- How: `kw = dict(ARM_PRESETS[arm])`, then `kw["algo_name"] = algo_name or arm`. An unknown preset name fails an assertion.
- Where: runner.py lines 899 to 901.
- Setting: fixed in code. For the frozen algorithm the name is `v10_unified`.
- Why: The result directory and the cache key follow the preset name. Inferred.

### B2. Updates per environment step are fixed as a ratio
- What it does: Turns the preset's `iters_per_update` into a ratio of actor and world model updates per environment step that is the same for every task.
- How: `base_utd = iters_per_update / 16`. In `v10_unified` the preset value is 2, so the ratio is 0.125. With `critic_updates_per_actor=4` the critic gets 0.5 updates per environment step.
- Where: runner.py lines 903 to 904.
- Setting: preset `iters_per_update=2`, divisor 16 fixed in code.
- Why: "IDENTICAL UTD across all tasks" (the code's shortened name for updates per environment step). Stated in the docstring.
- Notes: The constant 16 is the old default of `update_every_env_steps` and is hard-wired.

### B3. Number of parallel environments by task family
- What it does: Chooses how many environments run in parallel during training, from the task name prefix.
- How: names starting `ms3_` get 256. Names starting `adroit_` get 64. `dmc_dog_run`, `dmc_humanoid_run` and names starting `dmc_dog_` or `hb_` get 32. Everything else gets 32. Presets older than version 4 get 128, 32, 16 and 8.
- Where: runner.py lines 905 to 923.
- Setting: fixed in code, keyed on task name. In `v10_unified`: 256 for the 11 ManiSkill3 tasks, 64 for the 4 Adroit tasks, 32 for the other 20 tasks.
- Why: ManiSkill3 simulates on the graphics card at high throughput, and the short Adroit and ManiSkill3 episodes benefit from many environments. Stated in the docstring of `external_robotics_2m_benchmark.py` for the throughput part, otherwise inferred.
- Notes: This is the main place where the claim "zero per-task hyperparameter switches" does not hold in a strict sense. The environment count is not only a resource setting. It changes six learning-relevant quantities, listed in B6.

### B4. Environment steps collected between update rounds
- What it does: Sets how many environment steps are gathered before each burst of updates, and how many updates are in the burst.
- How: `min_upd_every = 128` for version 5 and later. `upd_every = max(n_envs, 128)`. `iters_upd = max(1, round(upd_every * 0.125))`. The trainer collects `upd_every // n_envs` vector steps and then runs `iters_upd` updates.
- Where: runner.py lines 925 to 930, trainer.py lines 2481 to 2491.
- Setting: fixed in code. Result in `v10_unified`:

| Task family | Environments | Environment steps per round | Vector steps per round | Actor updates per round | Critic updates per round |
|---|---|---|---|---|---|
| ManiSkill3 (`ms3_`) | 256 | 256 | 1 | 32 | 128 |
| Adroit (`adroit_`) | 64 | 128 | 2 | 16 | 64 |
| All others | 32 | 128 | 4 | 16 | 64 |

- Why: Not stated. Inferred: larger bursts amortise the cost of switching between collection and compiled update graphs.
- Notes: The ratio is equal across tasks, but on ManiSkill3 the policy is refreshed after every single vector step with twice as many updates per burst. This affects learning dynamics, not only speed.

### B5. Step budget and evaluation interval inside `build_config`
- What it does: Returns an override for the total number of environment steps and the evaluation interval for some task families.
- How: `ms3_` and `adroit_` get 2,000,000 steps and an evaluation every 250,000. The dog, humanoid run and `hb_` tasks get 1,000,000 and 100,000. Everything else returns no override and uses `TASK_SPECS[task].budget_steps` and `.eval_interval`.
- Where: runner.py lines 908 to 923 and 963 to 967.
- Setting: fixed in code, keyed on task name. These are the "legacy" budgets. The publication benchmark replaces them (B7).
- Why: Harder families need more steps. Inferred.
- Notes: The budget feeds the warm-up length and the replay capacity (B6), so it is not purely a stopping rule, although in practice the warm-up comes out at 4,000 steps for every task.

### B6. Quantities the trainer derives from the environment count, the budget and the action dimension
- What it does: Several trainer values are computed from the task-dependent numbers above, so they differ by task family even though the preset is the same.
- How:

| Quantity | Rule | ManiSkill3 (256) | Adroit (64) | Others (32) | Kind |
|---|---|---|---|---|---|
| Warm-up with random collection | `min(4000, max(320, budget // 3))` total steps | 16 vector steps | 63 vector steps | 125 vector steps | Affects learning |
| Recent window per environment | `max(64, 64, 384, ceil(36000 / n_envs))` | 384 steps, 98,304 in total | 563 steps, 36,032 in total | 1,125 steps, 36,000 in total | Affects learning |
| Clean workers | `round(n_envs * 0.25)` | 64 | 16 | 8 | Affects learning |
| Probe workers | `max(1, round(n_envs * 0.25))` | 64 | 16 | 8 | Affects learning |
| Noise correlation times | `geomspace(1, 16, n_envs)` | 256 values from 1 to 16 | 64 values | 32 values | Same range, finer grid |
| Replay capacity per environment | `budget // n_envs + 1024` | 8,836 at 2 million steps | 32,274 | 16,649 to 63,524 | Resource |
| Largest number of held joints in a probe | `min(act_dim // 2, max(5, ceil(0.4 * act_dim)))` | depends on actuators | depends on actuators | depends on actuators | Affects learning, keyed on dimension |
| Entropy target per action dimension | `entropy_base_per_dim + entropy_logdim_slope * log(act_dim)`, floored | depends on actuators | depends on actuators | depends on actuators | Affects learning, keyed on dimension |

- Where: trainer.py lines 137, 389 to 393, 1558 to 1563, 1573 to 1578, 1617 to 1640, 290.
- Setting: derived, no configuration key of its own.
- Why: The recent window floor of 384 is stated in the version 7 document as deliberate ("gives 256-environment tasks 384 steps per environment, 4.9 percent of budget"). The rest is inferred.
- Notes: The recent half of every batch is drawn from the last 98,304 steps on ManiSkill3 and from the last 36,000 steps elsewhere, a factor of 2.7. The warm-up is 16 random steps per environment on ManiSkill3, less than one episode. The dimension-keyed rules are generic formulas, not task switches. Details of each belong to the trainer parts.

### B7. Publication budgets in `get_paper_task_budget`
- What it does: Gives the step budget and evaluation interval used for the publication runs, replacing B5.
- How: three modes. Mode `paper`: `ms3_` and `adroit_` 2,000,000 with evaluation every 250,000. `hb_`, `dmc_dog_` and `dmc_humanoid_run` 2,000,000 every 100,000. `humanoid`, `dmc_humanoid_walk`, `dmc_acrobot_swingup`, `mw_assembly`, `mw_pick_place`, `ant_posonly_delayed20` 1,000,000 every 50,000. Everything else 500,000 every 25,000. Mode `scaling_4m`: 4,000,000 with evaluation every 200,000 for `hb_` tasks and 250,000 otherwise. Mode `legacy`: the same values as B5.
- Where: paper_benchmark.py lines 70 to 102, applied in lines 124 to 137.
- Setting: fixed in code, keyed on task name. Default mode is `paper`.
- Why: "hit every legacy checkpoint verbatim while extending cutoff tasks so that both the peak and the retention after the peak are measured". Stated in the docstring and in the version 10 document, section 3.1.
- Notes: Every task except the 250,000-interval families ends up with 21 evaluations. The 250,000-interval families have 9. The full per-task table is in D9.

### B8. Training environment construction and seeds
- What it does: Builds the vectorised training environment before the trainer starts.
- How: for any preset from version 4 on, `StandardizedGPUBatchEnv(task, num_envs=n_envs, base_seed=seed * 10_000 + 1)`. Environment number `i` is seeded with `base_seed + i * 997` for processor environments. ManiSkill3 receives the single integer `base_seed`. The trainer's own random generator uses `seed * 7919 + 31`.
- Where: runner.py lines 992 to 995, trainer.py lines 1546 to 1551.
- Setting: fixed in code.
- Why: Not stated.
- Notes: For training seeds 0 to 4 no training seed equals any of the 16 evaluation seeds (checked by enumeration for 32 and 64 environments).

### B9. Registration of the tasks that are not in `suite.py`
- What it does: Adds the 31 extra task specifications to `suite.TASK_SPECS` and replaces `suite.make_env`, `suite.make_vec_env` and `protocol.make_env` in memory so that the unchanged evaluation function can build them.
- How: `register_external_runtime_hooks()` is called when the task is in `EXTERNAL_SPECS` or its name starts with `ms3_`, `adroit_`, `dmc_dog_`, `dmc_humanoid_run` or `hb_`. The publication worker calls it for every task.
- Where: runner.py lines 959 to 961, external_robotics_generalization.py lines 651 to 663, paper_benchmark.py line 122.
- Setting: fixed in code.
- Why: "Leaves `src/envs/suite.py` and `src/eval/protocol.py` 100% untouched on disk". Stated in the module docstring.
- Notes: Behaviour depends on a module attribute being replaced at run time. `protocol.evaluate_policy` looks up `make_env` in its module at call time, so the replacement takes effect.

### B10. Skipping runs that are already finished
- What it does: Returns at once when a result file exists for this preset, task and seed with a last checkpoint at or beyond the budget and with the same configuration.
- How: `_configs_match` compares `{asdict(CleanRLConfig()), saved_config} == asdict(target_config)`.
- Where: runner.py lines 934 to 937 and 968 to 976. The same check is in the suite launcher at lines 1154 to 1166.
- Setting: fixed in code.
- Why: Avoid repeating finished work. Inferred.
- Notes: Missing keys in an old file are filled with today's defaults, so adding a new key with a default keeps old results valid. A change in code that is not behind a configuration key is invisible to this check.

### B11. One lock file per run
- What it does: Stops two processes from running the same preset, task and seed.
- How: opens `results_dir/.locks/{algo}__{task}__seed{seed}.lock` and takes an exclusive non-blocking `fcntl.flock`. If the lock is held the worker prints a message and returns normally. The lock is taken before any graphics card context is created and is released in a `finally` block.
- Where: runner.py lines 978 to 989 and 1008 to 1013.
- Setting: fixed in code.
- Why: "so duplicate launches can NEVER double-allocate VRAM or require SIGKILL retirement" (graphics card memory, forced kill). Stated in the comment. The version 9 document traces a crash to a forced kill of a duplicate job.
- Notes: A skipped duplicate exits with status 0, so a launcher reports it as "ok". Lock files are never deleted.

### B12. Heavy and light jobs, and launch order
- What it does: Classifies jobs for packing onto graphics cards and orders the queue.
- How: `is_heavy_task` is true for names starting `ms3_`, `adroit_`, `dmc_dog_`, `dmc_humanoid_run`, `hb_`, and for `humanoid`. At most `max_heavy_per_gpu=2` heavy jobs per card. Heavy jobs are ordered with `ms3_unitree_g1_place_apple` first, then other `adroit_` and `ms3_` tasks. Light jobs put `walker2d_posonly`, `hopper_delayed50`, `dmc_humanoid_walk`, `dmc_cartpole_sparse` first.
- Where: runner.py lines 1030 to 1031, 1123 to 1133, 1212 to 1213, 1238 to 1271.
- Setting: fixed in code and command-line options `--gpu-slots` (default `0:4,1:4,2:4,3:4`) and `--max-heavy-per-gpu`.
- Why: Keep every card full without running out of memory. Stated in the `launch_suite` docstring.
- Notes: Resource setting only. No effect on learning.

### B13. Memory tiers in the publication daemon
- What it does: Estimates the graphics card memory each job needs so the daemon can decide where it fits.
- How: for the project's own presets, 30,500 mebibytes for `ms3_` (36,000 in the 4 million step mode), 16,500 for `adroit_`, `hb_`, `dmc_dog_`, `humanoid`, `dmc_humanoid_run`, `dmc_humanoid_walk`, and 9,500 otherwise. For baselines 11,500, 8,000 and 5,800.
- Where: scripts/run_v10_paper_daemon.py lines 62 to 80.
- Setting: fixed in code, keyed on task name.
- Why: Stated in the docstring ("safe co-packing").
- Notes: Resource setting only.

### B14. Process environment of each job
- What it does: Sets the interpreter and environment variables of the worker process.
- How: tasks starting `hb_` run with `.venv_hb/bin/python`, all others with `.venv_ext/bin/python`. `CUDA_VISIBLE_DEVICES` is set to the card's identifier. `MUJOCO_GL=egl`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`. The trainer also calls `torch.set_num_threads(1)`.
- Where: runner.py lines 1334 to 1343, trainer.py line 122.
- Setting: fixed in code, the interpreter is keyed on task name.
- Why: HumanoidBench needs different package versions. Stated in the paper_benchmark.py docstring.
- Notes: Two different python environments mean library versions (and possibly numerical details) can differ between the `hb_` tasks and the rest. Resource setting in intent.

### B15. Graphics card sharing service and graceful stop
- What it does: Starts one `nvidia-cuda-mps-control` service per card (the vendor's service for sharing one card among processes), and on a termination signal clears the queue and sends a termination signal to each child, waiting up to 30 seconds.
- How: see `start_per_gpu_mps`, `stop_per_gpu_mps`, `_on_suite_sigterm`, `_drain_live_procs`.
- Where: runner.py lines 1034 to 1086 and 1285 to 1320.
- Setting: `--no-mps` turns the service off.
- Why: "NEVER SIGKILL an active CUDA MPS client" (never force-kill a process using the sharing service). Stated in the comment and in the version 9 document, root cause 4.
- Notes: Resource setting only.

### B16. Jobs added while the launcher is running
- What it does: Reads `hot_queue.jsonl` in the results directory each time a slot frees and adds any new jobs.
- How: each line is a record with `arm`, `task`, `seed`, optional `results_dir` and optional `priority: "front"`. If the preset name is unknown, the launcher re-executes the text of runner.py with `exec` and merges any new presets into `ARM_PRESETS`.
- Where: runner.py lines 1135 to 1205.
- Setting: fixed in code.
- Why: "so newly coded/audited arms drop directly into free slots with ZERO downtime". Stated in the docstring.
- Notes: Each worker is a fresh process that imports runner.py from disk at its own start time. A preset edited on disk during a long campaign would silently apply to later jobs. The saved configuration in each result file and the check in B10 are the only guard.

### B17. Diagnostics for one named task
- What it does: For `ms3_unitree_g1_place_apple` only, the trainer reads the apple and bowl positions from the simulator to log how high the apple was lifted and how close it came to the bowl.
- How: `apple_uw = ... if task_id == "ms3_unitree_g1_place_apple" else None`, then per-episode peak lift and smallest bowl distance are logged at each evaluation.
- Where: trainer.py lines 1590 to 1600, 2177 to 2179, 2235 to 2238, 1797 to 1800.
- Setting: fixed in code, keyed on task name.
- Why: Diagnose the apple placement problem described in the version 4 document. Inferred.
- Notes: Logging only, as far as these lines show. It is the only place in the trainer that tests a task name. No value used for learning depends on it.

### B18. Command-line defaults
- What it does: Sets defaults for a manual launch.
- How: default preset `v4_unified`, default presets list `v4_td1_matched,v4_core_lambda,v4_unified`, default tasks `walker2d_posonly,dmc_cartpole_sparse,hopper_delayed50,dmc_humanoid_walk`, default seeds `0,1,2`, default results directory `results/clean_rl_wave4`.
- Where: runner.py lines 1402 to 1448.
- Setting: command line.
- Why: Left from version 4. Inferred.
- Notes: A launch through runner.py without `--budget-override` uses the legacy budgets of B5, not the publication budgets of B7. The suite launcher does not pass a budget to workers at all (lines 1344 to 1358). Only `paper_benchmark.py` applies the publication budgets.

### Summary for B: every place where a value depends on the task

| Value | Keyed on | Resource or learning |
|---|---|---|
| Number of parallel environments (B3) | task name prefix | Both. Changes worker counts, recent window and warm-up per environment |
| Steps per update round and updates per round (B4) | follows environment count | Learning dynamics, same overall ratio |
| Legacy budget and evaluation interval (B5) | task name | Stopping rule and evaluation schedule |
| Publication budget and evaluation interval (B7) | task name | Stopping rule and evaluation schedule |
| Recent window in total steps, 98,304 against 36,000 (B6) | follows environment count | Learning |
| Probe size limit and entropy target (B6) | action dimension | Learning, by a generic formula |
| Simulator backend for training (C11) | `ms3_` prefix | Environment |
| Heavy or light, memory estimate, interpreter (B12 to B14) | task name | Resource |
| Apple diagnostics (B17) | one task name | Logging |
| Score normalisation range (D11) | task name | Reporting |

No key of `CleanRLConfig` other than `num_envs`, `update_every_env_steps` and `iters_per_update` differs between tasks in `v10_unified`. This was confirmed by resolving the preset for all 35 tasks.

---

## Part 5, section C. Environments

Every environment is presented to the learner as a flat 32-bit observation vector and an action vector in the range minus one to one. There is no action repeat, no reward scaling and no reward clipping anywhere in the environment code. Observation and reward normalisation happen inside the trainer and are covered elsewhere. The field `max_episode_steps` of `TaskSpec` is never read by any code. Episode length comes from each underlying library.

### C1. Common interface and `Float32CanonicalWrapper`
- What it does: Makes observations 32-bit and makes the action range exactly minus one to one.
- How: if the wrapped action bounds are not already minus one and one, `gym.wrappers.RescaleAction(env, -1.0, 1.0)` is applied. Incoming actions are clipped to that range.
- Where: suite.py lines 322 to 348.
- Setting: fixed in code.
- Why: "All baselines and new paradigms are evaluated through identical raw observations, [-1, 1] action bounds". Stated in the module docstring.
- Notes: Used for the four Gymnasium MuJoCo bases. `Humanoid-v5` has bounds of plus and minus 0.4 and is rescaled. `Walker2d-v5`, `Hopper-v5`, `HalfCheetah-v5` and `Ant-v5` already have unit bounds.

### C2. `humanoid`
- What it does: Gymnasium `Humanoid-v5`, 348 observations and 17 actions.
- How: `Float32CanonicalWrapper(gym.make("Humanoid-v5"))`. Ends when the robot falls (terminated) or after the library's 1,000-step limit (truncated).
- Where: suite.py lines 356 to 358.
- Setting: fixed in code.
- Why: High-dimensional locomotion with a fall cliff. Stated in the task description.
- Notes: With zero actions one episode lasted 41 steps and returned 205 (checked on evaluation seed 100000).

### C3. `DMControlGymWrapper` (the `dmc_` tasks)
- What it does: Wraps a `dm_control` suite task. Used for `dmc_humanoid_walk`, `dmc_humanoid_run`, `dmc_dog_run`, `dmc_dog_trot`, `dmc_cartpole_sparse` (`cartpole/swingup_sparse`), `dmc_acrobot_swingup`, `dmc_finger_turn_hard`.
- How: observation is the concatenation of all observation entries in the library's order. Action is clipped and mapped linearly from minus one to one onto the library's bounds. Reward is `ts.reward or 0.0`. `terminated` is always False and `truncated` is true on the library's last step, which is step 1,000. A `reset` with a seed reloads the whole task with that seed.
- Where: suite.py lines 112 to 164.
- Setting: fixed in code.
- Why: "fixed 1000-step time limits (truncation, not physical failure)". Stated in the comment.
- Notes: No action repeat, where much published work on these tasks repeats each action twice. One agent step is one control step, so a 500,000-step budget is 500 episodes. Returns are between 0 and 1,000.

### C4. `MetaWorldMT1Wrapper` (the `mw_` tasks)
- What it does: One Meta-World task with 50 goal positions. Used for `mw_drawer_open` (`drawer-open-v3`), `mw_peg_insert` (`peg-insert-side-v3`), `mw_assembly` (`assembly-v3`), `mw_pick_place` (`pick-place-v3`). 39 observations, 4 actions.
- How: `metaworld.MT1(env_name, seed=42)` fixes the same 50 goal configurations for everyone. Each `reset` draws one of the 50 uniformly with the wrapper's own generator and calls `set_task`. The step output carries `is_success` (1 once the library's `success` flag has been above 0.5 at any step of the episode) and `step_success` (this step only). Actions are clipped.
- Where: suite.py lines 167 to 209.
- Setting: fixed in code.
- Why: "Fixed canonical 50 task configs". Stated in the comment.
- Notes: The environment is built from the task class directly, not through `gym.make`. The episode ends by the library's own 500-step limit, confirmed by running it. Success is "succeeded at some point", not "successful at the end". In evaluation the goal index is drawn from a generator seeded with the episode seed, so the 16 evaluation episodes always use goal indexes 7, 13, 36, 25, 26, 22, 0, 33, 13, 38, 10, 7, 49, 7, 0, 34. That is 12 distinct goals out of 50, with one goal used three times.

### C5. `DelayedRewardWrapper` (`hopper_delayed50`)
- What it does: Withholds rewards and pays out the accumulated sum every 50 steps, or at the end of the episode.
- How: `emitted = accumulated sum` when `steps % 50 == 0` or the episode terminates or truncates, otherwise 0.
- Where: suite.py lines 212 to 236, composed at lines 367 to 369 as `DelayedRewardWrapper(Float32CanonicalWrapper(gym.make("Hopper-v5")), delay_steps=50)`.
- Setting: fixed in code, 50 steps.
- Why: Tests long-range credit assignment. Stated in the task description.
- Notes: The episode return is identical to the undelayed task. The agent is not told the step count within the 50-step cycle.

### C6. `PositionOnlyNonMarkovWrapper` (`walker2d_posonly`)
- What it does: Shows only the first 8 observation entries (joint and root positions, no velocities) and adds sensor noise.
- How: `obs[:8] + Normal(0, 0.01)`. The noise generator is seeded at construction and again on any `reset` that passes a seed.
- Where: suite.py lines 239 to 265, composed at lines 370 to 372.
- Setting: fixed in code, 8 entries, noise standard deviation 0.01.
- Why: "strictly breaking Markovianity", which means the current observation alone no longer determines the future. Stated in the docstring.
- Notes: The noise is applied in training and in evaluation alike.

### C7. `ant_posonly_delayed20`
- What it does: `Ant-v5` with positions only and rewards paid every 20 steps. 15 observations, 8 actions.
- How: `DelayedRewardWrapper(PositionOnlyNonMarkovWrapper(Float32CanonicalWrapper(gym.make("Ant-v5", exclude_current_positions_from_observation=False)), pos_dim=15, noise_std=0.01), delay_steps=20)`.
- Where: external_robotics_generalization.py lines 560 to 565 (the version used by version 10) and suite_ext16.py lines 149 to 155 (an identical copy).
- Setting: fixed in code.
- Why: The global position is included so the first 15 entries are exactly the position vector with no velocity. Stated in the comment in suite_ext16.py.
- Notes: With zero actions one episode ran the full 1,000 steps and returned 991, because the task pays about 1 per step for staying upright.

### C8. `LatentPhysicsDelayWrapper` (`halfcheetah_latentphys`)
- What it does: Changes hidden physical properties at the start of each episode and again at step 500, and delays every action by 2 steps.
- How: at reset and at step 500 it draws one mass factor uniformly in 0.65 to 1.45 applied to all bodies, one sliding friction factor in 0.50 to 1.60 applied to all surfaces, and one gain per actuator in 0.65 to 1.35. It then calls `mujoco.mj_setConst`. Actions go through a queue that starts with 2 zero actions. The executed action is `clip(action from 2 steps ago * gain, -1, 1)`.
- Where: suite.py lines 268 to 319, composed at lines 373 to 375.
- Setting: fixed in code.
- Why: Tests adaptation to hidden, changing dynamics. Stated in the task description.
- Notes: The observation is the plain 17-entry state. None of the physical factors is observed. In evaluation the generator is reseeded with the episode seed, so the same 16 pairs of physics draws are used at every checkpoint.

### C9. `CanonicalExternalRoboticsWrapper` (ManiSkill3 evaluation, Adroit, HumanoidBench)
- What it does: Gives the external tasks the common interface and a success flag.
- How: observation flattened to 32-bit. Action cleaned of not-a-number values (replaced by 0, infinities by plus or minus 1), clipped, and mapped linearly onto the library's own bounds. Non-finite observations and rewards are replaced by 0. If the library reports `success` or `is_success`, the output carries `is_success` (1 once any step succeeded) and `step_success`. If no seed is passed to `reset` it uses an internal counter that starts at the construction seed and goes up by one per reset.
- Where: external_robotics_generalization.py lines 374 to 422.
- Setting: fixed in code.
- Why: "Normalizes external ... tasks to exact float32 [-1, 1] + `is_success` API". Stated in the docstring.
- Notes: Replacing a non-finite reward by 0 hides simulator failures from the learner.

### C10. ManiSkill3 evaluation environment (processor simulation)
- What it does: Builds one ManiSkill3 environment on the processor for evaluation.
- How: `gym.make(env_id, obs_mode="state", sim_backend="physx_cpu", render_backend="none", control_mode=...)`. The control mode is `pd_ee_delta_pose` (the action is a change in hand position and orientation plus gripper) for `PickCube-v1`, `StackCube-v1`, `PegInsertionSide-v1`, `PushT-v1`, `PullCubeTool-v1`, `LiftPegUpright-v1`, `PokeCube-v1`. The library default is used for `UnitreeG1PlaceAppleInBowl-v1`, `UnitreeG1TransportBox-v1`, `RotateValveLevel2-v1`, `RotateSingleObjectInHandLevel1-v1`. It is then wrapped in `CPUGymWrapper(raw, ignore_terminations=True, record_metrics=False)` and C9.
- Where: external_robotics_generalization.py lines 495 to 524.
- Setting: fixed in code.
- Why: "ignore early termination so fast goal hold accumulates full reward". Stated in the comment.
- Notes: Episodes always run to the library's time limit (50, 100, 150 or 300 steps by task). The reward mode is the library default and is not set in this code. I could not start a ManiSkill3 environment in a check without access to a graphics card, so the claim that its declared action bounds are minus one to one was not verified by running it.

### C11. ManiSkill3 training environment (graphics card simulation)
- What it does: Runs all 256 training environments in one simulation on the graphics card.
- How: `gym.make(env_id, num_envs=256, obs_mode="state", sim_backend="gpu", render_backend="none", sim_config={gpu_memory_config: ...})` wrapped in `ManiSkillVectorEnv(raw, auto_reset=True, ignore_terminations=True, record_metrics=False)`. The memory configuration raises eight simulator buffer sizes (for example `max_rigid_contact_count=222`, `found_lost_pairs_capacity=226`). Actions are clipped to minus one to one and passed to the library without the linear mapping of C9.
- Where: external_robotics_2m_benchmark.py lines 62 to 112 and 147 to 173.
- Setting: fixed in code.
- Why: Throughput of about 10,000 environment steps per second, and the buffer sizes prevent overflow at 256 environments. Stated in the docstring and the comment.
- Notes: This is the largest difference between training and evaluation in the project. The version 10 document reports that on `ms3_pull_cube_tool` the graphics card collector reached 99.7 percent success while processor evaluation reached 50 percent, and traces it to the two backends using different solvers to turn a hand pose command into joint angles. On the processor the solver returns no solution and freezes the arm for most of the episode when the cube starts far away. The authors chose to leave the evaluation unchanged so that all algorithms face the same evaluation. A second difference is that training skips the action mapping of C9, which is harmless only if the library's bounds are already minus one to one.

### C12. Guard against a division by zero in the in-hand rotation task
- What it does: Replaces the library's `evaluate` function for `RotateSingleObjectInHand` tasks with a copy that avoids dividing zero by zero when the cube lies on a particular face.
- How: where the projected direction vector has length at most 1e-6, the previous vector is kept. Everything else is copied from the library.
- Where: external_robotics_generalization.py lines 425 to 485, applied in both the training and the evaluation construction.
- Setting: fixed in code.
- Why: "Bit-identical to upstream whenever the norm exceeds 1e-6". Stated in the docstring.
- Notes: Affects `ms3_allegro_rotate_cube` only. It is a copy of library logic and would go stale if the library changes.

### C13. Adroit door reward is rebuilt
- What it does: For `adroit_hand_door` (`AdroitHandDoor-v1`), throws away the library's reward and computes a new one.
- How: `reward = -0.1 * distance(palm, handle) - 0.1 * (hinge_angle - 1.57)^2 - 1e-5 * sum(joint_velocity^2)`, plus 2 if the hinge angle exceeds 0.2, plus 8 more above 1.0, plus 10 more above 1.35.
- Where: external_robotics_generalization.py lines 606 to 636.
- Setting: fixed in code.
- Why: The installed library version has the sign of the distance term wrong (it rewards moving the palm away from the handle). The wrapper applies the library's later fix. Stated in the docstring, which cites the library's change request number 220.
- Notes: The same wrapper is used in training and evaluation and for all baselines. The largest reward per step is about 20, which is where the value ceiling of 2,000 quoted in the documents comes from. Reported returns on this task are in the rebuilt reward, not the library's.

### C14. Adroit hammer and relocate reward correction, pen unchanged
- What it does: For `adroit_hand_hammer` and `adroit_hand_relocate`, flips the sign of the palm-to-object distance term. `adroit_hand_pen` uses the library reward unchanged.
- How: `reward = library_reward - 0.2 * distance(palm, object)`, which turns a term of plus 0.1 times distance into minus 0.1 times distance. Skipped if the environment is in sparse reward mode.
- Where: external_robotics_generalization.py lines 526 to 531 (pen) and 581 to 604 (hammer, relocate).
- Setting: fixed in code.
- Why: Same library sign error as C13. Stated in the docstring.
- Notes: All Adroit tasks run 200 steps with no early termination (confirmed by running them) and report a success flag.

### C15. HumanoidBench (`hb_h1hand_*`)
- What it does: Builds `h1hand-walk-v0`, `h1hand-stair-v0`, `h1hand-balance_hard-v0`, `h1hand-door-v0` (and two more not in the publication sets) and wraps them with C9.
- How: `gym.make(name, render_mode=None)`.
- Where: external_robotics_generalization.py lines 567 to 579.
- Setting: fixed in code.
- Why: Unseen 61-actuator humanoid tasks for the held-out set. Stated in the version 10 document.
- Notes: Runs in a separate python environment (B14). Not exercised in my checks.

### C16. Parallel processor environments for training
- What it does: For every task that is not ManiSkill3, runs one copy of the evaluation-style environment per worker process.
- How: `gym.vector.AsyncVectorEnv(fns, context="forkserver", autoreset_mode=SAME_STEP)`, each built by `make_external_or_suite_env(task, seed=base_seed + rank * 997)`.
- Where: external_robotics_2m_benchmark.py lines 113 to 122.
- Setting: fixed in code.
- Why: The reset happens in the same step so the buffer can store both the true last observation and the first observation of the next episode. Stated in the `step` docstring.
- Notes: For these tasks the training and evaluation environments are built by the same function with the same wrappers. They differ only in seeds and in running many copies.

### C17. Step output used by the learner
- What it does: Returns five arrays per step: the next observation before any reset, the observation after reset, the reward, a terminated flag and a done flag.
- How: on a finished episode the true final observation is taken from `final_observation` (ManiSkill3) or `final_obs` (processor). Non-finite rewards and observations are replaced by 0 on the ManiSkill3 path. Actions are cleaned of non-finite values and clipped on both paths.
- Where: external_robotics_2m_benchmark.py lines 147 to 188.
- Setting: fixed in code.
- Why: Off-policy learning needs the real last observation and a terminated flag that is separate from the time limit. Stated in the docstring.
- Notes: Because ManiSkill3 runs with `ignore_terminations=True`, terminated is always false there and every episode end is a time limit. The `dm_control` and Meta-World wrappers also never terminate. Real termination exists only in the Gymnasium MuJoCo tasks (`humanoid`, `walker2d_posonly`, `hopper_delayed50`, `ant_posonly_delayed20`) and possibly HumanoidBench.

### C18. Success signal during training
- What it does: Reads per-environment success and grasp flags from the vector environment's information for collector diagnostics.
- How: takes the logical or of the keys `success`, `is_success`, `step_success`, and of the same keys inside `final_info` masked by `_final_info`. Reads `is_grasped` the same way.
- Where: trainer.py lines 53 to 96 and 2144.
- Setting: fixed in code.
- Why: Report collector success next to evaluation success. Inferred.
- Notes: Used for logging (`collector_success_rate`) as far as the lines I read show. The learner is not given the success flag as an input. The version 10 document states the evaluation actor receives no reward.

### C19. `suite_ext16.py` is not used by version 10
- What it does: Defines 8 extra tasks (`dmc_dog_walk`, `dmc_quadruped_run`, `dmc_cheetah_run`, `dmc_reacher_hard`, `dmc_finger_turn_hard`, `mw_button_press`, `mw_window_open`, `ant_posonly_delayed20`) with its own copies of the evaluation, saving and aggregation functions.
- How: built from the same wrappers as suite.py.
- Where: suite_ext16.py, whole file. Imported only by `src/paradigms/sifm_jepa16.py` and `src/baselines/ppo_ext16.py`.
- Setting: not reached by `v10_unified`.
- Why: An earlier 16-task suite. Stated in its docstring.
- Notes: Two task names exist in both places with different budgets: `dmc_finger_turn_hard` and `ant_posonly_delayed20` have 300,000 steps here and 500,000 in `EXTERNAL_SPECS`. The environments themselves are identical. Its `evaluate_ext16_policy` is a line-for-line copy of `evaluate_policy`.

### Summary for C: training environment compared with evaluation environment

| Task family | Training | Evaluation | Difference |
|---|---|---|---|
| ManiSkill3 (11 tasks) | 256 environments simulated on the graphics card, actions passed straight through | 1 environment simulated on the processor, actions mapped onto library bounds | Different simulation backend and a different solver for hand pose commands. Documented success gap on `ms3_pull_cube_tool` |
| Adroit (4 tasks) | 64 processor processes, same wrappers | 1 process, same wrappers | Seeds only |
| Meta-World (4 tasks) | 32 processes, goal drawn at random from 50 each episode | 16 episodes on a fixed list covering 12 of the 50 goals | Goal coverage |
| `dm_control` (7 tasks) | 32 processes, environment keeps running between episodes | Environment reloaded with the episode seed for each episode | Seeds only |
| Gymnasium MuJoCo variants (5 tasks) | 32 processes, same wrappers | Same wrappers, noise and hidden physics reseeded per episode | Seeds only |
| HumanoidBench (4 tasks) | 32 processes, same wrappers | Same wrappers | Seeds only |

In addition, in every family the training collector acts with the fast actor plus exploration noise and probes, while evaluation uses the slowly averaged actor and the slowly averaged encoder without noise (D3).

---

## Part 5, section D. Evaluation protocol

### D1. When evaluations happen
- What it does: Evaluates before any training, then every `eval_interval` environment steps, then at the end.
- How: an evaluation at step 0 (or at the resumed step). Then `while next_eval <= budget and env_steps >= next_eval: evaluate, next_eval += eval_interval`. If the last checkpoint is not at the budget a final one is added. The recorded step is the scheduled step, and the true count is stored next to it as `actual_env_steps`.
- Where: trainer.py lines 2391 to 2395, 2477 to 2479, 2495 to 2501.
- Setting: budget and interval from B7. 21 evaluations for most tasks, 9 for the ManiSkill3 and Adroit tasks.
- Why: "evaluate ... at checkpoints 0, eval_interval, 2*eval_interval, ..., budget_steps". Stated in the protocol.py docstring.
- Notes: With 256 environments and update rounds of 256 steps, an evaluation can happen up to 255 steps after the scheduled step.

### D2. Episodes and seeds
- What it does: Plays 16 full episodes in one freshly built environment.
- How: `env = make_env(task_id, seed=100_000)`. Episode number `ep` is reset with seed `100_000 + ep * 131`, so the seeds are 100000, 100131, up to 101965.
- Where: protocol.py lines 91 to 129. The count comes from `cfg.eval_episodes`.
- Setting: `eval_episodes=16`. Seeds fixed in code.
- Why: "held-out deterministic evaluation seeds". Stated in the docstring.
- Notes: The same 16 seeds are used at every checkpoint, for every training seed and for every algorithm. Differences between checkpoints are therefore not blurred by different starting states, but every reported number rests on the same 16 situations. On success-based tasks the resolution of one evaluation is one sixteenth, 6.25 percentage points.

### D3. The policy that is evaluated
- What it does: Evaluates a processor copy of the slowly averaged encoder (`enc_targ`) and the slowly averaged actor (`actor_ema`), with the slowly averaged normalisation statistics.
- How: `CleanCPUEvalActor(enc_targ, actor_ema, ...)` with the statistics from `_current_eval_stats_np()`, which returns the target copies because `use_ema_target_rms=True`. The actor keeps its own history of the last 16 observations and actions and is reset at the start of each episode.
- Where: trainer.py lines 1746 to 1766 and 1653 to 1662, eval_actor.py.
- Setting: fixed in code.
- Why: The averaged weights are the deployed policy in the schedule-free design. Stated in the version 9 document ("Collector executes `actor` ..., while `EvalActor` ... use `actor_ema`").
- Notes: The reported score is never the score of the network that collects data. The details of the actor are covered in the part on eval_actor.py.

### D4. Return, length and success of one episode
- What it does: Sums the rewards of the episode, counts steps and records success.
- How: the episode ends on `terminated or truncated`. Success for the episode is the largest `is_success` value seen at any step. An episode contributes to the success list only if the information of its last step contains `is_success`.
- Where: protocol.py lines 108 to 127.
- Setting: fixed in code.
- Why: Not stated.
- Notes: Because the wrappers latch success (C4, C9), a policy that reaches the goal and then leaves it still counts as a success. Tasks without a success flag produce no `success_rate` entry at all.

### D5. Interquartile mean
- What it does: Averages the middle half of a set of values.
- How: sort the values. With `n` values, take positions from `floor(0.25 n)` to `ceil(0.75 n)` and give the two end positions fractional weights so that exactly the middle 50 percent of the mass is used. With fewer than 4 values it is the plain mean, with none it is 0.
- Where: protocol.py lines 48 to 63.
- Setting: fixed in code.
- Why: Robust to a few very good or very bad episodes. Stated by the citation in the docstring.
- Notes: For 16 episodes it is the mean of the 8 middle returns. With 5 values it is a weighted mean of the 3 middle ones with weights 0.75, 1, 0.75.

### D6. Statistics stored per checkpoint
- What it does: Stores a small record for each evaluation.
- How: `mean_return`, `iqm_return`, `std_return`, `median_return`, `min_return`, `max_return`, `mean_length`, and `success_rate` (mean of the per-episode success values) when available. The trainer adds the step, wall time, update counts and about twenty diagnostic values.
- Where: protocol.py lines 130 to 142, trainer.py lines 1767 to 1800.
- Setting: fixed in code.
- Why: Not stated.

### D7. Result file for one run
- What it does: Writes one file per preset, task and seed with all checkpoints and summary numbers.
- How: `results_root/{algo}/{task}_seed{seed}.json` with `final_mean_return`, `final_iqm_return` (last checkpoint), `best_mean_return` (largest mean over checkpoints), `aulc_mean_return` and `aulc_iqm_return` (area under the learning curve by the trapezoid rule divided by the step range), `final_success_rate` (minus 1 if absent), `wall_time_sec`, the full configuration, extra metrics and the checkpoint list. The trainer then reopens the file and overwrites `budget_steps` with the real budget and adds `late3_iqm_return`, the mean of the interquartile means of the last three checkpoints.
- Where: protocol.py lines 145 to 188, trainer.py lines 2509 to 2555.
- Setting: fixed in code.
- Why: The first write stores `TASK_SPECS[task].budget_steps`, which is the legacy budget, so the trainer corrects it. Inferred.
- Notes: The file is written only when the run finishes, and it is not written atomically. `late3_iqm_return` is stored but the publication summary does not use it. The "final" score is one evaluation of 16 episodes.

### D8. Per-task aggregation in protocol.py
- What it does: Combines the seeds of one preset and task.
- How: collects `final_mean_return` over seeds and reports its interquartile mean and plain mean, each with a 95 percent interval from 2,000 bootstrap resamples (generator seed 0, quantiles 2.5 and 97.5). Also the standard deviation, the interquartile mean and mean of the area under the curve, mean success, mean wall time, and a learning curve built by aligning checkpoints by index and step.
- Where: protocol.py lines 66 to 88 and 191 to 248.
- Setting: fixed in code.
- Why: Not stated.
- Notes: This uses the mean return of the last checkpoint, while the publication summary (D11) uses the interquartile mean of the last checkpoint. `summarize_all_results` (lines 251 to 265) loops over `ALL_TASKS`, the 8 original tasks only, so it does not cover the 35 publication tasks. Neither function is called by the publication summary.

### D9. Publication task sets, budgets and seeds
- What it does: Defines the 19 development tasks (set A), the 16 held-out tasks (set B), and the 6 tasks for 4 million step runs.
- How: `PAPER_SETA_19_TASKS`, `PAPER_SETB_16_HELDOUT_TASKS`, `PAPER_4M_SCALING_6_TASKS`. The daemon queues seeds 0, 1, 2 first and seeds 3 and 4 in a later tier, for `v10_unified` and for each of the five baselines on all 35 tasks. Ablations are queued on 3 to 6 chosen tasks each with seeds 0, 1, 2. The 4 million step runs go to a separate directory `scaling_4m`.
- Where: external_robotics_generalization.py lines 72 to 120, scripts/run_v10_paper_daemon.py lines 119 to 226.
- Setting: fixed in code.
- Why: Set B was fixed before any run on it, to test the frozen algorithm on unseen tasks. Stated in the version 10 document, section 3.2.
- Notes: Resolved values for `v10_unified`:

| Task | Set | Environments | Budget in steps | Evaluation interval | Evaluations | Score normalisation |
|---|---|---|---|---|---|---|
| `humanoid` | A | 32 | 1,000,000 | 50,000 | 21 | return from 150 to 8,000 |
| `dmc_humanoid_walk` | A | 32 | 1,000,000 | 50,000 | 21 | return divided by 1,000 |
| `dmc_humanoid_run` | A | 32 | 2,000,000 | 100,000 | 21 | return divided by 1,000 |
| `dmc_dog_run` | A | 32 | 2,000,000 | 100,000 | 21 | return divided by 1,000 |
| `walker2d_posonly` | A | 32 | 500,000 | 25,000 | 21 | return from 20 to 4,500 |
| `halfcheetah_latentphys` | A | 32 | 500,000 | 25,000 | 21 | return from -50 to 3,000 |
| `hopper_delayed50` | A | 32 | 500,000 | 25,000 | 21 | return from 15 to 3,500 |
| `dmc_cartpole_sparse` | A | 32 | 500,000 | 25,000 | 21 | return divided by 1,000 |
| `mw_drawer_open`, `mw_peg_insert` | A | 32 | 500,000 | 25,000 | 21 | success rate |
| `ms3_pick_cube`, `ms3_stack_cube`, `ms3_peg_insert_side`, `ms3_push_t`, `ms3_pull_cube_tool`, `ms3_unitree_g1_place_apple`, `ms3_unitree_g1_transport_box` | A | 256 | 2,000,000 | 250,000 | 9 | success rate |
| `adroit_hand_door`, `adroit_hand_pen` | A | 64 | 2,000,000 | 250,000 | 9 | success rate |
| `hb_h1hand_walk` | B | 32 | 2,000,000 | 100,000 | 21 | return from 10 to 800 |
| `hb_h1hand_stair` | B | 32 | 2,000,000 | 100,000 | 21 | return from 10 to 500 |
| `hb_h1hand_balance_hard` | B | 32 | 2,000,000 | 100,000 | 21 | return from 10 to 1,000 |
| `hb_h1hand_door` | B | 32 | 2,000,000 | 100,000 | 21 | return from 10 to 600 |
| `ms3_lift_peg_upright`, `ms3_poke_cube`, `ms3_rotate_valve`, `ms3_allegro_rotate_cube` | B | 256 | 2,000,000 | 250,000 | 9 | success rate |
| `adroit_hand_hammer`, `adroit_hand_relocate` | B | 64 | 2,000,000 | 250,000 | 9 | success rate |
| `dmc_dog_trot` | B | 32 | 2,000,000 | 100,000 | 21 | return divided by 1,000 |
| `dmc_acrobot_swingup` | B | 32 | 1,000,000 | 50,000 | 21 | return divided by 1,000 |
| `dmc_finger_turn_hard` | B | 32 | 500,000 | 25,000 | 21 | return divided by 1,000 |
| `mw_assembly`, `mw_pick_place` | B | 32 | 1,000,000 | 50,000 | 21 | success rate |
| `ant_posonly_delayed20` | B | 32 | 1,000,000 | 50,000 | 21 | return from 0 to 4,000 |

### D10. Publication worker
- What it does: Runs one algorithm on one task and seed under the publication budget.
- How: if the name is in `ARM_PRESETS` it calls `run_worker` with `budget_override` and `eval_interval_override` from B7. Otherwise it must be one of the five baseline names.
- Where: paper_benchmark.py lines 113 to 138.
- Setting: `--horizon-mode` default `paper`, results directory default `results/paper_v10_benchmark`.
- Why: One entry point for all algorithms. Stated in the docstring.

### D11. Score normalisation per run
- What it does: Maps the raw result of one run onto a score that can be pooled across tasks.
- How: the raw value is the `iqm_return` of the last checkpoint (or the largest over all checkpoints for the peak score). Rules are tried in this order. First, tasks in `UNBOUNDED_REF_CEILINGS` use `clip((raw - floor) / (ceiling - floor), 0, 1.2)` with the floor and ceiling pairs in the table of D9. Second, names starting `dmc_` use `clip(raw / 1000, 0, 1)`. Third, runs whose checkpoints carry a success rate use the success rate of the last checkpoint (or the largest over checkpoints for the peak), in 0 to 1. Fourth, anything else uses `clip(raw / 1000, 0, 1.2)`.
- Where: paper_benchmark.py lines 57 to 67 and 274 to 290.
- Setting: fixed in code.
- Why: "Fixed reference ceilings for unbounded-return locomotion tasks". Stated in the comment. The origin of each floor and ceiling is not stated.
- Notes: The upper limit is 1.2 for the reference-range tasks and 1.0 for the others, so only nine tasks can score above 1. For success tasks the peak score takes the largest success rate while the final score takes the last one, and neither uses the return. The floor of 0 for `ant_posonly_delayed20` means a policy that does nothing scores about 0.25 (one zero-action episode returned 991 out of a ceiling of 4,000), which is right at the threshold used in D14.

### D12. Suite statistics
- What it does: For each algorithm, pools the final scores of all runs on all tasks of a set and reports four numbers.
- How: `iqm` is the interquartile mean (D5) of the pooled scores. `mean` and `median` are over the same pool. `optimality_gap` is the mean of `max(1 - score, 0)`.
- Where: paper_benchmark.py lines 306 to 334.
- Setting: fixed in code.
- Why: Follows the reporting practice of the `rliable` library named in the docstring. Stated.
- Notes: Scores are pooled over runs, not averaged per task first, so a task with more finished seeds weighs more. Any result file found in the directory is counted, whatever its budget or configuration, and files that fail to parse are skipped silently. A summary made while runs are still missing compares algorithms on different sets of runs.

### D13. Confidence interval
- What it does: Gives a 95 percent interval for the pooled interquartile mean.
- How: 5,000 resamples. In each, the seeds of every task are resampled with replacement within that task, all are pooled, and the interquartile mean is taken. The interval is the 2.5 and 97.5 percentiles. One generator with seed 20261230 is shared by all algorithms in the order given.
- Where: paper_benchmark.py lines 301 and 336 to 340, 360.
- Setting: `n_boot=5000`, fixed in code.
- Why: Stratified bootstrap as in the `rliable` library. Stated in the docstring.
- Notes: Only the interquartile mean gets an interval. With 3 seeds per task the intervals are coarse.

### D14. Probability that the reference algorithm is better, and the find and keep measures
- What it does: Compares each algorithm with `v10_unified`, and measures how often a run learned the task and how much of its peak it kept.
- How: for each task that both have, the fraction of pairs (one reference run, one other run) where the reference score is higher, counting ties as half, then the mean over tasks (`prob_ref_improves_over_this`). A run "found" the task if its peak score is at least 0.25 (`find_rate` is the fraction of such runs). For those runs the keep ratio is `min(1.2, final score / peak score)`. `keep_retention_mean` is its mean and `keep_loss_lt50_rate` is the fraction of ratios below 0.5.
- Where: paper_benchmark.py lines 315 to 322 and 342 to 367.
- Setting: reference `v10_unified`, threshold 0.25, both fixed in code.
- Why: The project separates finding a skill from keeping it. Stated in the version 10 document, section 3.1, and in the diagnosis document, section 3.
- Notes: The peak is the best of up to 21 noisy evaluations and the final is one evaluation, so a keep ratio below 1 is expected even for a perfectly stable policy. No interval is computed for these numbers.

### D15. Summary file
- What it does: Writes the suite statistics for set A, set B and all 35 tasks together.
- How: `summarize_paper_benchmark` calls D12 to D14 three times and writes `paper_rliable_summary.json` in the results directory.
- Where: paper_benchmark.py lines 372 to 386. The daemon calls it after every tenth finished job and at the end.
- Setting: fixed in code.
- Why: Not stated.
- Notes: The 4 million step runs are in a subdirectory and are not part of this summary.

### D16. How the baselines are attached to the same protocol
- What it does: Runs five baselines through the same environments, budgets, evaluation function and result format.
- How: the names are `ppo_gae`, `ppo_hist16`, `simbav2_sac_m`, `simbav2_sac_m_hist16_ar1`, `mrq`. Each trains on `StandardizedGPUBatchEnv` (the first two through the adapter `PPOCompatibleGPUVecEnv`) with `base_seed = seed * 10_000 + 1` for the last three, and each trainer calls `evaluate_policy` with 16 episodes and saves with `save_run_result`. The number of environments is 64 for `ms3_`, 32 for `adroit_`, 16 otherwise, reduced to a divisor of the budget if needed. The two `simbav2` baselines use the library's medium-size configuration with batch 512, 0.5 updates per environment step, a replay capacity between 1 and 2 million, and for the history variant a 16-step history with correlated noise. `mrq` uses batch 512 and 0.5 updates per environment step. The two `ppo` baselines pick rollout length, minibatch size and epochs from the environment count (64 steps, 512, 8 epochs at 64 environments or more. 64, 256, 10 at 32. Up to 128, up to 256, 10 below that), with history 16 for `ppo_hist16`.
- Where: paper_benchmark.py lines 48 to 54, 105 to 110, 164 to 265.
- Setting: fixed in code.
- Why: "one fixed hyperparameter configuration across all 35 tasks" and matching the critic's update rate of 0.5. Stated in the version 10 document, section 2.
- Notes: The baselines run with a quarter to a half as many environments as `v10_unified` (64, 32, 16 against 256, 64, 32). `v10_unified` uses batch 1,024 against 512. For the `ppo` baselines the environment maker is replaced by assigning to `ppo.make_vec_env` at run time. Like `v10_unified`, the baseline settings depend on the task family only through the environment count.

### D17. Caching and locking of baseline runs
- What it does: Skips a finished baseline run and prevents duplicates.
- How: skip if the result file exists and its last checkpoint step is at or beyond the budget. Then the same lock file scheme as B11 under `results_dir/.locks/`.
- Where: paper_benchmark.py lines 143 to 162 and 266 to 271. The daemon's own check `is_job_cached` (daemon lines 83 to 92) uses the same step-only rule for all algorithms.
- Setting: fixed in code.
- Why: Same as B10 and B11. Stated in the docstring.
- Notes: The baseline check does not compare configurations, and the daemon's check does not either. A `v10_unified` result with a different configuration but enough steps would be treated as finished by the daemon and never rerun, even though `run_worker` itself would have rerun it.

---

## Part 5, section E. The `v10_*` ablation presets

There are 21 ablation presets. Each is `_V10_FROZEN_UNIFIED` with the overrides shown. The overrides were confirmed by resolving every preset and comparing with `v10_unified`. No other key differs.

| Preset | Overrides (value in `v10_unified` then value here) | What it tests |
|---|---|---|
| `v10_v9_uncentered_ns_sf` | `use_centered_live_ns_gate` True to False | Exactly `v9_unified` with the larger window cache |
| `v10_td1_matched` | `retrace_expl_lam` 0.92 to 0.0, `use_adaptive_lam` True to False, `use_asym_probe_trace` True to False, `probe_lam_neg` 0.5 to 0.0, `use_hop_cv_gae` True to False | One-step value targets with the same sampling |
| `v10_unclipped_retrace` | `credit_mode` `"td_lambda"` to `"td_retrace"`, `use_hop_cv_gae` to False, `use_asym_probe_trace` to False, `probe_lam_neg` to 0.0 | The older multi-step target that can overshoot |
| `v10_plain_nstep_no_cut` | `retrace_kappa` 0.6 to 0.0, `use_adaptive_lam` to False, `use_hop_cv_gae` to False, `use_asym_probe_trace` to False, `probe_lam_neg` to 0.0, `ablate_no_probe_cut` False to True | Plain multi-step returns that follow exploratory actions and probes |
| `v10_plain_probe_cut` | `use_asym_probe_trace` to False, `probe_lam_neg` to 0.0 | Cut the trace completely at every probe step |
| `v10_onesided_probe` | `probe_lam_neg` 0.5 to 0.0 | Version 8 rule: only good news travels back inside a probe |
| `v10_no_subspace_probes` | `use_openloop_subspace_probes` to False, `use_equil_subspace_probes` to False, `use_rnd_frontier` to False, `use_asym_probe_trace` to False, `probe_lam_neg` to 0.0 | No held-joint probes at all |
| `v10_no_bregman_pull` | `agpi_coef` 0.3 to 0.0, `gae_qprop_coef` 0.18 to 0.0 | No pull of the policy mean toward stored better actions |
| `v10_fixed_sf` | `use_ns_sf` True to False, `use_centered_live_ns_gate` to False | Fixed averaging floor of 0.004 |
| `v10_laprop_polyak` | `opt_mode` `"laprop_sf"` to `"laprop"`, `use_ns_sf` to False, `use_centered_live_ns_gate` to False, `prox_dual_scale` True to False, `sf_collect_y` True to False | Ordinary averaged actor with the LaProp optimiser |
| `v10_adamw_polyak` | `opt_mode` to `"adamw"`, and the same four switches as the row above | The optimiser used before version 8 |
| `v10_no_slow_bounded_perc` | `use_ema_target_rms` True to False, `use_enc_proj` True to False, `z0_tether_coef` 0.25 to 0.0, `perc_tau` 0.003 to 0.005, `ablate_no_perc_cocool` False to True | Fast, unbounded perception and an instant normaliser |
| `v10_no_mve` | `use_mve_rollout` True to False | No 3-step imagination |
| `v10_no_mirror_actor` | `use_pure_latent_mve` True to False | Imagination through reconstructed observations |
| `v10_no_prox_anchor` | `actor_prox_coef` 0.03 to 0.0 | No anchor to the averaged policy |
| `v10_hist8` | `history_len` 16 to 8, `use_dilated_hist` True to False | Shorter history |
| `v10_critic_utd1` | `critic_updates_per_actor` 4 to 1 | Critic at 0.125 updates per environment step |
| `v10_const_lam_no_cv` | `use_adaptive_lam` to False, `use_hop_cv_gae` to False | Fixed trace weight 0.92 and no correction term |
| `v10_no_history` | `ablate_no_history` False to True | History features set to zero in training and evaluation |
| `v10_no_direct_u` | `ablate_no_direct_u` False to True | No direct path from the current observation to the controller |
| `v10_single_critic` | `ablate_single_critic` False to True | One value head |

Several of these change more than one mechanism at once (`v10_no_subspace_probes` changes five keys, `v10_no_slow_bounded_perc` five, `v10_laprop_polyak` five), so they are not single-factor comparisons in the strict sense. The daemon runs each ablation on only 3 to 6 tasks with seeds 0 to 2.

---

## Part 5. Present in the code but off in version 10

- `collection_mode="block_mixed"` with `block_len=64` and the `pol_follow` and `td_retrace` credit modes (wave 1). `v10_unified` uses `"ar1"` and `"td_lambda"`.
- `retrace_c_mode` values `"pol_only"` and `"exact_is"`. `v10_unified` uses `"hybrid"`.
- `expl_optimism_beta` (picking the most optimistic of four candidate actions on exploratory workers). Value 0.0.
- `use_held_subset_motions` (additive held offsets on a subset of joints, version 2). False.
- `proj_mode="unit"`. `v10_unified` uses `"bounded"`.
- `val_smooth_eps` (label smoothing of the value target, version 3). Value 0.0.
- `mve_on_centerline` (imagination on the mean action). False since version 6.
- `opt_mode` values `"adamw"` and `"laprop"`. Reached only through ablations.
- The five `ablate_*` switches. All False.
- The environment path for presets before version 4 (`batch_env=None`, a list of single environments stepped in a loop, 8 environments). Not reached.
- Environment counts 128, 32, 16, 8 and the 16-step minimum update round for presets before versions 4 and 5.
- The legacy budgets inside `build_config`, replaced by the publication budgets whenever the run starts through paper_benchmark.py.
- `horizon_mode` values `"legacy"` and `"scaling_4m"`. The default is `"paper"`.
- `make_vec_env` in suite.py and all of suite_ext16.py. Not used by version 10.
- `async_envs=False` branch (`SyncVectorEnv`) in the vector environment makers. Version 10 always uses the asynchronous one inside `StandardizedGPUBatchEnv`.
- The sparse reward branch in the Adroit hammer and relocate wrapper. The environments are built in dense mode.
- `aggregate_task_results`, `summarize_all_results` and `bootstrap_ci` in protocol.py. Not called by the publication summary.
- Tasks defined but outside the 35: `dmc_dog_stand`, `dmc_dog_walk`, `hb_h1hand_run`, `hb_h1hand_sit_hard`.
- `--no-mps` and the hot queue. Available, off by default or empty.

## Part 5. Things that look wrong or risky

1. The claim of zero per-task switches holds for the preset, but `build_config` sets the number of parallel environments from the task name (256, 64 or 32). That changes the recent replay window from 36,000 to 98,304 total steps, the random warm-up from 125 to 16 steps per environment, the number of clean and probe workers from 8 to 64, and the size of each update burst from 16 to 32. A regression seen only in one task family could come from these.
2. ManiSkill3 is trained on graphics card simulation and evaluated on processor simulation. The project's own document reports 99.7 percent collector success against 50 percent evaluation success on `ms3_pull_cube_tool` caused by the two backends solving hand pose commands differently. Evaluation scores on the seven tasks that use `pd_ee_delta_pose` may understate the learned policy, for all algorithms alike.
3. On the ManiSkill3 training path actions are not mapped onto the library's bounds, on the evaluation path they are. This is harmless only if those bounds are minus one to one, which I could not confirm by running because the simulator would not start without a graphics card.
4. The Meta-World evaluation uses 16 fixed episodes that cover only 12 of the 50 goals, with one goal counted three times and two counted twice. A policy can score well or badly on these 12 without that reflecting the other 38.
5. Every score comes from the same 16 evaluation seeds, and the "final" score is a single evaluation. On success tasks one episode is 6.25 points. `late3_iqm_return` (mean of the last three evaluations) exists in the files but is not used by the summary.
6. The keep ratio divides one final evaluation by the best of up to 21 evaluations, so it is biased below 1 by evaluation noise alone. Tasks with 21 evaluations are penalised more than tasks with 9.
7. `ant_posonly_delayed20` is normalised from 0 to 4,000, and doing nothing earns about 991, a score of about 0.25, which sits on the threshold for "found the task".
8. The publication summary pools whatever result files exist. It does not check budget, configuration or that all algorithms have the same seeds, and it weights tasks by their number of finished seeds.
9. The cache check accepts an old result as long as the saved configuration equals today's after filling missing keys with defaults. A behaviour change in code without a configuration key, such as a bug fix, leaves stale results in place. The daemon's check ignores the configuration altogether.
10. The frozen preset lives in a file that each worker imports at its own start, and the launcher can re-execute that file to pick up new presets. Nothing but the saved configuration in each result file shows whether `v10_unified` was the same for the first and the last job of a campaign.
11. Success is latched: reaching the goal at any step counts, even if the object is dropped afterwards. With `ignore_terminations=True` the ManiSkill3 episodes continue after success, so this differs from "success at the end of the episode".
12. Non-finite rewards and observations are silently replaced by 0 in the external wrappers. A simulator blow-up would look like a normal step.
13. The lock makes a duplicate worker exit with status 0, which launchers print as "ok".
14. `hb_` tasks run in a different python environment from all other tasks, so results across the two groups come from different library versions.
15. Result files are written in two non-atomic steps at the end of the run. A summary that reads during the write skips the file without a message.
16. Three document and code mismatches: the version 4 document's ensemble size, batch size and target sample count, the missing `ablate_no_perc_cocool` in the version 10 ablation table, and "20 arms" against 21 presets.
