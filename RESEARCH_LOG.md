# Autonomous RL Paradigm Discovery Log

**Workspace:** `/data/jiefeng/agent-exploration/rl`
**Hardware:** 8× NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM each), 256 CPU cores, 1.0 TiB RAM.
**Mandate:** Challenge *every* orthodox assumption of Deep RL—**Markov point-state input**, **policy network structure**, **whether an Actor-Critic split should exist at all**, **1-step Bellman TD bootstrapping**, and **score-function Policy Gradient (PPO)**—through iterative multi-agent scientific rounds (`Propose -> Run -> Eval -> Reflect -> Evolve`).

> ### Focused Unifying Thesis (*Distributional Causal Steering — "Stop Regressing States, Values, and Policies"*)
> Physical interaction is **non-Markovian, multimodal at contacts/bifurcations, and high-dimensional in control**, yet orthodox RL (and L2-JEPA!) forces **unimodal L2 point-regression** (blurring multimodal states/values and exploding gradients at cliffs), **1-step myopic recursion**, and **1D scalar policy gradients**.
> Every trial along our focused path tests and refines **three coupled laws**:
> 1. **Non-Regression Simplicial & Contrastive Causal Representation (`SCAR`):** Replace raw observation reconstruction *and* pointwise L2-JEPA/VICReg regression with **Simplicial Categorical Cross-Entropy + Action-Contrastive InfoNCE**, filtering uncontrollable clutter while preserving sharp multimodal decision boundaries.
> 2. **Multi-Horizon Categorical & Episodic-Memory Outcome Spectra:** Replace 1-step scalar MSE Bellman backups with **scale-adaptive multi-horizon categorical distributions + fresh Episodic Frontier Memory residuals** (`0` cliff explosions, `0`-gradient test-time adaptation).
> 3. **First-Order Interventional Action Steering:** Orthogonalize passive physical drift from interventional action effects so actions **provably steer** predicted future distributions via coordinate-wise vector derivatives ($\vec{g}_a \in \mathbb{R}^{d_a}$).

---

## Round 0: Infrastructure & 8-Task Diagnostic Suite (`T1–T8`)
- Verified standardized Gymnasium wrappers (`[-1, 1]` canonical actions, `float32` observations) and tamper-proof deterministic evaluation (`16` held-out seeded episodes per checkpoint every `25k` steps):
  - **R1 (High-DoF Coupled Locomotion):** `humanoid` (`348D obs, 17D act`, `500k`), `dmc_humanoid_walk` (`67D obs, 21D act`, `500k`)
  - **R2 (Precision Contact Manipulation):** `mw_drawer_open` (`39D obs, 4D act`, `300k`), `mw_peg_insert` (`39D obs, 4D act`, `300k`)
  - **R3 (Sparse / Delayed Credit):** `dmc_cartpole_sparse` (`5D obs, 1D act`, `300k`), `hopper_delayed50` (`11D obs, 3D act`, `300k`, 50-step withheld bundled reward)
  - **R4 (Strictly Non-Markovian & Adaptive Physics):** `walker2d_posonly` (`8D qpos-only + noise, 6D act`, `300k`), `halfcheetah_latentphys` (`17D obs, 6D act`, `300k`, hidden mass/friction/gain shifts + mid-episode shift + 2-step action delay)

## Round 0.5: Verified Orthodox Baselines Across All 8 Tasks

### A. Completed `PPO + GAE` Findings (`ppo_gae`, `ppo_hist8`, `ppo_gae_2m` — 52 runs, 24.8M env steps)
- **Asymptotic validity confirmed (`ppo_gae_2m`, 2M steps):** Reaches **`5,389.2` IQM on `humanoid`** and **`93.75%` success (`4,391.9` IQM) on `mw_peg_insert`**, proving the baseline is SOTA.
- **Severe interaction-efficiency & structural failures at `300k–500k` budgets (`ppo_gae`, 3-seed IQM):**
  - `humanoid` (500k): **`1,044.8`** (only 19% of 2M performance due to on-policy rollout disposal + 17D scalar PG variance).
  - `dmc_humanoid_walk` (500k): **`1.50`** (**Critic Explained Variance `EV = -5.00`!** Non-terminating fallen floor-twitching destroys scalar MSE value regression).
  - `mw_drawer_open` (300k): **`2,628.7`** (**`0.0%` success**—1-step Gaussian white noise traps policy in reach-handle shaping optimum).
  - `mw_peg_insert` (300k): **`715.6`** (**`6.25%` success**; note `simba_sac` gets only **`114.4`** due to stiff contact 1-step TD pathology!).
  - `dmc_cartpole_sparse` (300k): **`4.60`** (2/3 seeds score `0.0`—white-noise exploration cancels energy pumping).
  - `hopper_delayed50` (300k): **`438.2`** (and plateaus at `1,249.1` even @ 2M steps because $(\gamma\lambda)^{50} = 0.0465$ wipes out 95.3% of direct reward signal!).
  - `walker2d_posonly` (300k): **`821.7`** (hits hard Markovian ceiling `840.8` even @ 2M steps!).
  - `halfcheetah_latentphys` (300k): **`1,066.8`**.
- **Crucial Input-Structure Discovery (`ppo_hist8` Collinearity Paradox):**
  - Naively concatenating 8 raw states `(o_{t-7:t}, a_{t-7:t-1})` *degraded* PPO across tasks (`humanoid: 1044.8 -> 643.1`, `mw_peg_insert: 715.6 -> 52.8`, `walker2d_posonly: 821.7 -> 484.4` despite *higher* critic `EV = 0.957`).
  - **Mechanistic Cause:** Consecutive states $o_{t-1}, o_t$ are `~0.98` collinear while inflating first-layer weights `8–9×` (`348D -> 2903D`), drowning out small velocity differences $\Delta o_t = o_t - o_{t-1}$ under high-variance scalar PG.
  - **Design Rule for New Paradigms:** Never feed raw stacked observations into control heads! Decompose input into `(o_t, Δo_t = o_t - o_{t-1}, compact 32D self-supervised predictive system-ID latent z_sys_t)`.

### B. Completed `SimBa-SAC` Findings (`simba_sac` — 24 runs across all 8 tasks, canonical `UTD=1.0`)
- **3-Seed IQM Across All 8 Tasks:**
  - `humanoid` (500k): **`5,406.7 ± 3,168.5`** (all 3 seeds peak at **`8,460–9,355`**, *but* suffer violent late-training fall-cliff collapses e.g. `9,355 -> 1,040` due to **`critic_grad_norm = 1,061–1,625` quadratic MSE shocks** fitting bimodal `{50, 740}` crash/sprint targets!).
  - `dmc_humanoid_walk` (500k): **`359.6 ± 48.2`** (smooth climb when rewards are `[0, 1]` and falls don't terminate).
  - `mw_drawer_open` (300k): **`4,745.6 ± 28.2` (`100.0%` success)** (proves off-policy coordinate-wise $\nabla_a Q$ crushes scalar PG when dynamics are Markov & rewards are smooth).
  - `mw_peg_insert` (300k): **`248.3 ± 185.1` (`0.0%` success!)** (stiff contact discontinuity spikes `critic_grad_norm = 1,459` + 1-step Gaussian jitter fails completely).
  - `dmc_cartpole_sparse` (300k): **`274.3 ± 387.9`** (**`0.0` across all 300k steps on 2/3 seeds!** Step-wise white-noise cancels pendulum energy pumping and auto-$\alpha \to 0$ permanently kills exploration).
  - `hopper_delayed50` (300k): **`932.1 ± 356.0`** (**`critic_grad_norm = 2,299–5,092` explosions!** Markov $o_t$ aliases `t mod 50` zero-reward vs `+150` lump-sum steps, and 1-step TD struggles across 50-step credit gaps).
  - `walker2d_posonly` (300k): **`385.1 ± 123.9`** (worse than `ppo_gae` `821.7`—memoryless $Q(o_t, a_t)$ is blind to angular velocity/momentum).
  - `halfcheetah_latentphys` (300k): **`716.9 ± 529.8`** (Seed 1 collapses to `-25.0` due to 2-step action FIFO delay + mid-episode mass/friction/gain shifts).

---

## Round 1 (All 8 GPUs Active): 4 Radical Non-Orthodox Paradigms Running in Parallel
- **Explorer 1 (GPUs 0–1, `icac_flow` — COMPLETED ROUND 1 across 4 internal sub-rounds `v1 -> icac_flow`):**
  - **100% Critic-Free, 0-Bellman, 0-PG Empirical Result:** Evolved non-parametric realized-return episodic memory + zeroth-order counterfactual chunk reranking (`N=24`), lifting 6-DoF non-Markovian `walker2d_posonly` **`9.2×` (`40.2 -> 370.7` 3-seed IQM, Seed 1 final `763.1` IQM, `1,057.0` max realized episode)**—beating Markov `simba_sac` (`385.1`) with zero Bellman backups and zero PG—while plateauing on 17-DoF `humanoid` (`331.7` final / `504.6` peak), `hopper_delayed50` (`94.7`), and 50-goal `mw_peg_insert` (`12.6` despite `570.6` max train ep).
  - **Key Causal Laws Isolated:**
    1. *Zeroth-Order Curse of Action Dimension*: Best of $N=24$ random/flow chunk candidates has expected cosine alignment $\approx 1.4/\sqrt{C d_a}$ with true ascent (`0.40` in 12D Walker2d vs **`0.24` in 34D Humanoid** — 94.2% orthogonal tripping jitter!). Proves **first-order coordinate-wise directional gradients ($\nabla_a \in \mathbb{R}^{d_a}$) are strictly necessary** in high-DoF control.
    2. *Concave Symlog Jensen Collapse* (independently confirming Explorer 2!), *`hopper_delayed50` 2-step termination-flush suicide trap* (`terminated=True` flushes accumulated reward `+35` vs `0` for surviving 2 steps!), and *static 3D goal invariance under pure $\Delta o$ / inverse dynamics* (`Δo[36:39] ≡ 0` on Meta-World).
  - **Round 2 Controlled Falsification on GPUs 0–1 (`icac_jacobian`):** Keep **100% Zero-Bellman Realized-Return Memory**, replace zeroth-order candidate search with **first-order analytical predictor-memory Jacobian** $\nabla_A \mathcal{S}_{\text{safe}}(z_t, A)$ + dynamic-scale linear categorical 50-step return + full-state goal anchor to test whether **0-Bellman RL** scales once given first-order directional derivatives!
- **Explorer 2 (GPUs 2–3, `sppc_world` — COMPLETED ROUND 1, 19 runs):**
  - **3-Seed Core Results:** Beats `ppo_gae` decisively on **4/4 `CORE_TASKS`**: `humanoid = 4,689.8 ± 836.4` (vs `ppo_gae` `1,044.8`, beating 500k PPO at just `100k` steps; 3.8× lower seed std than `simba_sac`), `mw_peg_insert = 3,745.9 ± 154.6` (**`81.2%` success** vs `ppo_gae` `6.2%` & `simba_sac` **`0.0%`**), `walker2d_posonly = 3,561.7 ± 591.1` (vs `ppo_gae` `821.7`, `ppo_gae_2m` `883.8`, `simba_sac` `385.1` — **9.25× over SAC**), `hopper_delayed50 = 1,520.5 ± 603.2` (`v1` without fixed slew hit **`3,193.3`**), plus `dmc_cartpole_sparse = 601.8` and `halfcheetah_latentphys` AULC `783.7` (2.1× over SAC).
  - **Two Major Mathematical Discoveries from Round 1:**
    1. *Symlog Jensen Collapse (`ExactSymExpCategorical`)*: Decoding expectations in symlog space (`symexp(E[symlog(Y)])`) underestimated 50-step sparse/delayed rewards by **28×** (`0.105` vs `3.00`); linear decoding over `v_i = symexp(b_i)` cured it completely.
    2. *Global Symlog Resolution Bottleneck (Independently Confirmed by `pchd` on GPUs 4–5!)*: Both `sppc_world` and `pchd` stalled on `mw_drawer_open` (`~2,667, 0% succ`) and `dmc_humanoid_walk` (`~2.5`) because global `SymExp` atoms at offset $U \approx 540$ are **`109.1` units apart** ($4.5\times$ wider than the `+24` drawer-pull signal!), while at floor-collapsed $U \approx 0.04 < \text{atom}_1 = 0.221$ + `S_min = 1.0`, actor gradients attenuate $50\times$. Meanwhile `pchd_v1` proved adding `[a_{t-1}, a_{t-2}]` jumps `halfcheetah_latentphys` from `1,023 -> 2,739`!
  - **Round 2 Launch on GPUs 2–3 (`sppc_dueling`):** Replacing global symlog Q-atoms with **Dueling State-Baseline $\hat{V}(z_t)$ + Dynamic-Scale Standardized Advantage Distribution $S_A \sum_i p_i(z_t, a_t) b_i$** ($b_i \in [-4, +4], S_A \ge 10^{-3}$), `[a_{t-1}, a_{t-2}]` causal action-queue state, and uncertainty-gated action-slew damping ($\beta_{\text{slew}} \propto \text{Unc}_k$).
- **Explorer 3 (GPUs 4–5, `pchd` — COMPLETED FULL 8-TASK × 3-SEED ROUND 1, 36 runs):**
  - **First Single-Config Algorithm to Beat `PPO+GAE` Consistently on 8 / 8 Tasks (and `SimBa-SAC` on 7/8 while matching `humanoid` with 2.35× lower std & 812× lower max critic grad norm!):**
    - `humanoid`: **`5,329.4 ± 1,348.5`** (peaks `[6739, 5293, 6520]`, max critic grad norm `2.00` vs SAC's `1,624.5`!)
    - `dmc_humanoid_walk`: **`390.7 ± 62.5`** (vs PPO `1.5`, SAC `359.6`)
    - `mw_drawer_open`: **`4,092.2 ± 1,007.1`** (`2/3` seeds `4795 & 4814 [100%]`, 1 seed `2668` due to 101-bin high-offset gap + `-0.70` 4D entropy)
    - `mw_peg_insert`: **`3,156.2 ± 421.1` (`77.1%` 3-seed success)** (vs PPO `6.2%`, SAC **`0.0%`**)
    - `dmc_cartpole_sparse`: **`444.8 ± 280.0`** (**3/3 seeds solve sparse swing-up** vs 1/3 in SAC & PPO)
    - `hopper_delayed50`: **`1,727.2 ± 1,050.4`** (Seed 0 **`3,209.5`**, unlocked by blending 40% 3-step smooth physics Jacobian $\partial V/\partial \hat{h} \cdot \partial T/\partial a$ with 60% direct distributional utility!)
    - `walker2d_posonly`: **`4,157.7 ± 832.5`** (**`10.8×` SAC, `5.1×` PPO**, Seed 1 IQM `6,416.7`!)
    - `halfcheetah_latentphys`: **`1,990.0 ± 861.5`** (**`2.78×` SAC, `1.87×` PPO**, zero `-25.0` delay collapse via causal graph disambiguation `[a_{t-1}, a_{t-2}]`).
  - **Two Key Round-1b Mechanistic Proofs:** (1) *Exploratory-Deviation Retrace Truncation* ($c_{\text{ret}} = \exp(-1.5 \sum \delta^{\text{expl}})$) prevented off-policy AR(1) exploration falls from dragging 50-step `humanoid` targets down (`1,977 -> 6,665`!); (2) *Physics-Factored Delayed Credit* ($40\%$ 3-step smooth physics rollout Jacobian) jumped `hopper_delayed50` Seed 0 from `598.5 -> 3,209.5`!

---

## Round 2.5 & Round 3 (Active Across GPUs 0–7): Consistency Upgrade, Controlled Single-Factor Necessity Ablations, and Small Interaction Foundation Model (`SIFM`)
- **GPUs 0–1 (`icac_jacobian`):** Controlled 0-Bellman First-Order vs. 0-Bellman Zeroth-Order falsification.
- **Explorer 2 (GPUs 2–3, `sppc_dueling` — COMPLETED ALL 24/24 RUNS across All 8 Tasks × 3 Seeds):**
  - **8 / 8 Clean Sweep Over `PPO+GAE` and Resolved Both Round-1 Resolution Deadzones:**
    - `dmc_humanoid_walk`: **`569.2` IQM** (`[396.0, 880.4]`, **Seed 0 hit `911.52` IQM near 1,000 physical max**, `+58.3%` over `SimBa-SAC` `359.6`, **`380×` `PPO` `1.5`**!).
    - `mw_drawer_open`: **`4,606.1 ± 9.6` (`100.0%` success across all 48/48 eval episodes on 3/3 seeds, `AULC = 4,264.0` beating `SimBa-SAC` `4,081.4`!)**.
    - `humanoid`: **`3,633.1` final / `6,483.5 ± 1,150.2` @ 450k (`7,790.2` Peak IQM, Seed 1 `8,302.9` final!)**.
    - `halfcheetah_latentphys`: **`2,546.7`** (Seed 1 `4,915.9`, `+255%` over `SimBa-SAC`), `walker2d_posonly`: **`2,331.2`** (Seed 1 `4,033.7`), `mw_peg_insert`: **`1,981.4` (`39.6%` final / `47.9%` peak succ)**, `hopper_delayed50`: **`1,091.4` (`2,463.8` Peak IQM)**, `dmc_cartpole_sparse`: **`245.3`**.
  - **Two Universal Laws Proven:** (1) *Floor-Clamped Actor Scale* $S_{\text{actor}} = \max(S_A, 1.0)$ unifies micro-reward floors ($S_A \approx 0.05$) with high-return sprints ($S_A \approx 100$); (2) *1-Step Clean Vernier Advantage + Multi-Horizon `{1, 3, 50}` Coarse Trunk* (`scale_grad(0.35)`).
- **GPU 4 (`pchd_unified` — COMPLETED ALL 24/24 RUNS across All 8 Tasks × 3 Seeds):**
  - **`8 / 8` Clean Sweep Over `PPO+GAE` with Massive Gains Across High-DoF, Delayed, Sparse, & Non-Markov Control:**
    - `humanoid`: **`7,403.0 ± 1,032.0`** (Eval-IQM **`8,209.7 ± 713.3`**, **`8.0×` `PPO+GAE`**, `+39%` over `SimBa-SAC` with `5.4×` lower variance and `2,083×` lower critic grad norm `0.78` vs `1,625`!).
    - `hopper_delayed50`: **`2,824.2 ± 293.7`** (`[2507, 3283, 2862]`, **`6.5×` `PPO+GAE`**, **`3.0×` `SimBa-SAC`**, `2.3×` `PPO-2M`!).
    - `walker2d_posonly`: **`3,618.6 ± 1,576.4`** (Eval-IQM **`3,986.7`**, Seed 0 `5,983.9`, **`9.4×` `SimBa-SAC`, `4.4×` `PPO`**!).
    - `halfcheetah_latentphys`: **`3,407.4 ± 587.2`** (Eval-IQM **`3,447.0`**, **`4.7×` `SimBa-SAC`, `3.2×` `PPO`**!).
    - `dmc_cartpole_sparse`: **`660.0 ± 181.4`** (**`3/3` seeds > 400**, `143×` `PPO`), `mw_drawer_open`: **`3,999.9` (`62.5%` succ)**, `mw_peg_insert`: **`1,958.1` (`39.6%` succ)**, `dmc_humanoid_walk`: **`197.7`** (`132×` `PPO`).
- **GPU 5 (`sifm_joint8` & `sifm_single` — Small Interaction Foundation Model Paradigm):** `bf16` FlashAttention Causal Sequence + In-Context Self-Retrieved Elite-Trajectory Transformer (`~12M–18M` params, RoPE + SwiGLU), testing **ONE single multi-embodiment model trained simultaneously online across ALL 8 tasks (zero external demos)** + in-context self-trajectory prompting ablation!
- **Explorer 4 (GPUs 6–7, `wmpc_delib` & `wmpc_prior` — COMPLETED ALL 48 RUNS across 8 Tasks × 3 Seeds):**
  - **Deliberative World-Planning vs. Reflexive Prior across 336 Paired Checkpoints:** `wmpc_delib >= wmpc_prior` on `57.1%` of checkpoints overall and **rescues high-speed bipedal sprinting at fall cliffs** (`humanoid` s0 @ 500k: **`5,431.5` Delib vs `1,400.3` Prior**; s1 @ 400k: **`5,111.8` vs `943.0`**; 3-seed Final IQM `3,059.8` vs `2,154.9`, peaks `[5943, 6467, 3036]`, `6,809.7` @ UTD=2.0) and **discovers sparse swingup `25k–50k` steps before distillation transfers it into the reflexive prior** (`dmc_cartpole_sparse`: **3/3 seeds solve swingup**, `281.6` vs PPO `4.6`; `halfcheetah_latentphys`: **`2,640.6 / 2,692.3`**, `3.76×` SAC; `walker2d_posonly`: **`2,790.2 / 2,850.6`**, `7.4×` SAC; `hopper_delayed50`: **`1,490.7`**, beats 2M-step PPO).
  - **3-Way Independent Replication:** Independently replicated the exact `symexp(0.20) = 0.221 >> 0.03` micro-reward quantization dead-zone on `dmc_humanoid_walk` (`3.3`)!
- **Explorer 1 (GPUs 0–1, `icac_jacobian` — COMPLETED ALL 24/24 RUNS across All 8 Tasks × 3 Seeds, 0% Neural Bellman Bootstrapping):**
  - **8 / 8 Clean Sweep Over `PPO+GAE` and 5 / 8 Wins Over `SimBa-SAC` With Zero Bellman TD (`r + γQ` & `r + γV_θ` 100% absent):**
    - `humanoid`: **`4,446.7 ± 2,200.2`** (`4.26×` PPO, Seed 0 `7,273.3`)
    - `dmc_humanoid_walk`: **`2.7 ± 0.1`** (`1.8×` PPO; isolated to `s_eff = clamp(ret_scale_ema, min=1.0)` floor)
    - `mw_drawer_open`: **`4,086.9 ± 1,004.2` (`66.7%` succ)** (`99.87%` parity with Bellman `pchd` `4,092.2`)
    - `mw_peg_insert`: **`1,756.8 ± 172.9` (`50.0%` succ)** (`8×` PPO succ, vs SAC `0%`)
    - `dmc_cartpole_sparse`: **`286.1 ± 273.0`** (Peak IQM **`549.8`**, **3/3 seeds solve sparse swingup** with zero Bellman value propagation!)
    - `hopper_delayed50`: **`954.0 ± 248.2`** (`2.18×` PPO, beats SAC `932.1`)
    - `walker2d_posonly`: **`1,974.9 ± 605.9`** (`2.40×` PPO, `5.13×` SAC)
    - `halfcheetah_latentphys`: **`2,235.7 ± 87.4`** (**beats Bellman `pchd` `1,990.0 ± 861.5` with `10×` lower variance!**).
- **Unified 8-Task `bf16` Foundation Transformer (`SIFM`, GPU 5 — ALL 96/96 RUNS COMPLETED across `sifm_joint8`, `sifm_no_selfctx`, `sifm_single`, `sifm_joint8_v1`):**
  - **Parameter Compression & Joint Scaling:** `sifm_joint8` (`16.64M` total = `2.08M/task`, `8.81M` [`52.9%`] shared 4-layer Split-RoPE + SwiGLU `bf16` Transformer + Universal Physics Core across all 8 embodiments simultaneously, `4.71×` smaller than 8 isolated `sifm_single` models `78.32M`) achieved an **`8 / 8` clean sweep over `PPO+GAE`**, `6 / 8` over `SimBa-SAC`, and all-time lab records on `dmc_cartpole_sparse` (`720.5 ± 12.7`, `3/3 > 702`) and `hopper_delayed50` (`2,120.9`, `2,470.4` in `sifm_no_selfctx`), plus `8.8×` tighter cross-seed variance on `halfcheetah_latentphys` (`±109.0` vs `±955.1` in `sifm_single`, V1 `3,098.7`).
  - **Causal Self-Context Boundary (`sifm_joint8` vs `sifm_no_selfctx`):** Smooth multi-temperature self-context prompting boosts stationary tasks (`dmc_cartpole_sparse` `+112.6%`, `humanoid` `+46.9%` to `4,464.5` [`4,839.2` Eval-IQM], `mw_peg_insert` `2×` success rate to `33.3%` [`1,930.2`]), while live 13-step RoPE causal sequence attention alone (`sifm_no_selfctx`) is slightly cleaner when physics randomizes across episodes (`halfcheetah_latentphys` `2,543.5` vs `2,275.4`, `walker2d_posonly` `2,724.6` vs `1,562.8`).
- **Standalone `PACE` (`pace_pfn`, GPUs 6–7 — ALL 3 MANDATORY EXPERIMENTS COMPLETED: 24/24 Benchmark + 20/20 Representation Knockouts + 20-Ep Zero-Grad Test-Time Adaptation):**
  - **Experiment 1 (`8 / 8` Clean Sweep Over `PPO+GAE`, `0%` Neural Bellman TD Recursion):** `humanoid = 5,345.3` (`s2 = 8,315.8`), `mw_drawer_open = 3,933.3 (66.7%)`, `mw_peg_insert = 3,435.7 ± 65.4 (70.8%)`, `dmc_cartpole_sparse = 494.5`, `hopper_delayed50 = 921.5`, `walker2d_posonly = 2,084.0`, `halfcheetah_latentphys = 4,173.7 ± 522.1` (**all-time lab record, `5.8×` SAC, `3.9×` PPO**), `dmc_humanoid_walk = 1.94` (isolated exact boundary: 42D non-terminating floor stand-up has exponentially sparse cross-episode kNN cosine `0.57` where parametric Bellman Q extrapolates across unvisited postures).
  - **Experiment 2 (Double Dissociation of Representation Geometry, Seeds 0–1):**
    - `mw_peg_insert`: **`33.4 (0%)` (`raw_obs`) $\to$ `1,406.2 (28.1%)` (`kin_only`) $\to$ `4,050.0 (68.8%)` (`pace_pfn` — `121×` raw obs, `2.9×` kin-only!)**
    - `halfcheetah_latentphys`: **`291.4` (`raw_obs`) $\to$ `4,207.6` (`kin_only`) $\to$ `4,327.1` (`pace_pfn` — `14.8×` raw obs!)**
    - `walker2d_posonly`: **`306.6` (`raw_obs`) $\to$ `1,379.6` (`kin_only`) $\to$ `1,399.5` (`pace_pfn` — `4.6×` raw obs!)**
    - `humanoid`: **`AULC 1,483` (`raw_obs`) $\to$ `AULC 2,347` (`kin_only`) $\to$ `AULC 2,942` (`pace_pfn` — `2.0×` raw obs!)**
  - **Experiment 3 (Frozen-Weight Zero-Gradient Test-Time Learning, `trainable_params == 0`, Bitwise Checksum `delta == 0.0` across 5 Unseen Extreme OOD Physics Shifts × 20 Sequential Episodes):**
    - `walker2d_posonly` (never exposed to mass/friction/gain shifts during training): **Appending live episodes into $\mathcal{M}_{\text{test}}$ with `0` gradient updates nearly doubled mean return (`105.0 -> 207.2`, `+97.2%`), jumped Last-5 IQM `2.59×` (`80.7 -> 208.8`) over frozen-memory `eta=0`, and jumped `11.2×` (`Ep 1 = 24.0 -> Last 5 = 269.8`) on `1.85×` mass + crippled rear motors**, while frozen `PPO` (`+3.9`) and frozen `SAC` (`-7.7`) had zero adaptation!
    - `halfcheetah_latentphys`: Outperformed frozen `PPO` by **`5.1×`** (`873.3` vs `170.9`) and frozen `SAC` by **`20.0×`** (`873.3` vs `43.8`), with live memory adding `+103.1` extra return on `0.28×` black-ice + `50%` brownout!
- **GPU 0 (`pchd_ablations.py` — COMPLETED ALL 72/72 SINGLE-FACTOR CONTROLLED NECESSITY KNOCKOUTS, `seeds = 0, 1, 2`):**
  - `ablate_markov_only` ($o_t$ only): collapses `walker2d_posonly` **`-70.0%`** (`4,158 -> 1,248`) and `humanoid` `-24.0%`, while observably-Markov `hopper_delayed50` stays unharmed (`2,053`), proving surgical non-Markovian specificity.
  - `ablate_1step_mse` (orthodox 1-step Bellman MSE): explodes pre-clip critic grad norms to **`1,808–2,878`** and collapses `dmc_humanoid_walk` **`-99.4%`** (`391 -> 2.5`), `walker2d_posonly` **`-88.6%`**, `mw_peg_insert` **`-88.0%` (`0%` succ)**, `hopper_delayed50` **`-60.9%`**, `humanoid` **`-54.0%`**.
  - `ablate_1step_dist` (1-step Bellman *with* categorical distribution, no multi-horizon/physics): tames grad norms (`<= 3.48`), **yet STILL collapses `mw_peg_insert` `-88.1%` (`0%` succ), `walker2d_posonly` `-84.4%`, `hopper_delayed50` `-65.9%`, `humanoid` `-64.3%`**—proving categorical loss *and* multi-horizon/physics credit are jointly necessary.
  - `ablate_score_pg` (Score-Function PG under identical causal state & accurate multi-horizon distributional critic): collapses `mw_peg_insert` **`-98.0%` (`0%` succ)**, `humanoid` **`-88.1%`** (`5,329 -> 635`), `walker2d_posonly` **`-77.2%`**, `hopper_delayed50` **`-57.8%`**.
  - `ablate_iid_noise` (step-wise white noise): extinguishes `2/3` seeds to **`0.0`** on `dmc_cartpole_sparse` (**`-74.7%` AULC**).
- **Final Synthesis Completed (`511` total run JSONs + 5 publication figures compiled into `REPORT.md`)!**

---

## Round 4 (All 8 GPUs Active): Action-Steerable Control-JEPA (`STEER-JEPA`) & 16-Task Foundation Scaling

### Two Root Bottlenecks Diagnosed in Round 3 Representations:
1. **Generative Raw-Observation Reconstruction (`kin_decoder(z) -> [o, Δo]`):** Wastes latent capacity memorizing uncontrollable sensor noise (`270+` contact-force floats in 348D `Humanoid`; chaotic exogenous clutter; 42D fallen limb jitter on `dmc_humanoid_walk`) and locks representations to per-robot observation dimensions.
2. **The Passive-Inertia Shortcut (Weak Action Steerability):** Because $z_t$ already encodes position & velocity, Newtonian inertia lets $z_t$ predict ~98% of $z_{t+1}$ even if the predictor barely listens to $a_t$, weakening multi-step action steering!

### The `STEER-JEPA` Architecture (Action-Steerable Innovation-JEPA):
1. **Decoder-Free Multi-Step Latent JEPA + VICReg/SIGReg Isotropy:** Zero raw observation decoder; full-rank isotropic covariance regularization prevents collapse while discarding uncontrollable noise.
2. **Passive-Drift vs. Action-Innovation Orthogonalization + Counterfactual Cycle-Consistency:**
   $$\hat{z}_{t+1} = \Pi_{\mathbb{S}}\!\Big(z_t + f_{\text{passive}}(z_t) + \mathcal{G}_{\text{steer}}\big(z_t,\, a_t - \text{sg}(\bar{a}(z_t))\big)\Big), \qquad I_\psi\big(z_t,\, \hat{z}_{t+1}(z_t, a^{\text{cf}})\big) \to a^{\text{cf}}$$
   Guarantees high conditional mutual information $I(A; \hat{Z}_{t+1} \mid Z_t)$ so actions genuinely steer multi-step future predictions!
3. **4 Parallel Round-4 Streams Live Across GPUs 0–7:**
   - **GPUs 0–1 (`cjepa_distractor_probe.py`):** 256D chaotic exogenous distractor acid test (`Generative Decoder` vs `Control-JEPA` vs `PPO` vs `SAC`) + exact MuJoCo state-cloning (`qpos, qvel`) 16-branch counterfactual future-steering $R^2$ verification!
   - **GPUs 2–3 (`sifm_jepa16.py` & `suite_ext16.py`):** Scaling 2× to **16 heterogeneous tasks (`T1–T16`, up to `223D obs / 38D act` `dmc/dog-walk`)** inside **ONE shared `bf16` Steerable-JEPA Foundation Transformer** + learned regime-adaptive self-context gate!
   - **GPUs 4–5 (`jepa_transfer_study.py`):** Pretrain shared JEPA vs. Generative Transformer across 8 source tasks $\to$ test rapid `150k`-step online transfer onto **4 strictly held-out unseen target embodiments/tasks** (`humanoid`, `mw_peg_insert`, `hopper_delayed50`, `walker2d_posonly`)!
   - **GPUs 6–7 (`steer_jepa.py`):** Unified **`STEER-JEPA`** combining Action-Steerable Innovation-JEPA + live multi-step ($H=3\text{–}4$) analytical trajectory steering at both train & test time + Dual Scale-Adaptive Multi-Horizon Potential & Episodic Frontier Memory Residual to win **8/8 tasks consistently over `PPO`, `SAC`, `PCHD`, and `PACE-v1`**!
- **Launching Standalone `PACE` (`pace_pfn`) + Representation Geometry Knockouts + Frozen-Weight Zero-Gradient Test-Time Adaptation on GPUs 6–7!**

---

## Round 3B (Queued for GPUs 6–7 & Enriching GPUs 0–1): DeepMind Principal-Scientist Synthesis — `PACE` (*Predictive Action-Tangent & Context-Extrapolation*)
- **Core Separation Hypothesis:** Parametric neural weights should ONLY learn **stationary, dense self-supervised world & controllability geometry**; non-stationary value & policy improvement should operate **in-context over a live Episodic Frontier Memory**:
  1. **Locally-Linear Action-Tangent Representation ($z_t = \Phi_\psi(h_t) \in \sqrt{d}\mathbb{S}^{d-1}$):** $\hat{z}_{t+1} = \Pi_{\mathbb{S}}(z_t + f_\psi(z_t) + B_\psi(z_t)a_t)$, yielding dense stationary control matrix $B_\psi(z_t) = \partial z_{t+1}/\partial a_t \in \mathbb{R}^{d \times d_a}$ from every transition even when $r_t = 0$.
  2. **2-Hop Non-Parametric Realized Memory Stitching + In-Context Local State-Slope ($\vec{g}_z(z_t)$):** Stores real 50-step physical segments $(z_i \xrightarrow{R_{i,0:50}^{\text{real}}} z_{i+50})$ in Frontier Memory $\mathcal{M}$, stitching $\le 3$ coarse realized hops (zero 500-step Bellman error explosion) and fitting local ridge/cross-attention $\{(z_i - z_t) \mapsto \tilde{G}_i\}$ in-context to output state-ascent slope $\vec{g}_z(z_t) = \nabla_z V_{\text{ctx}}(z_t)$.
  3. **Closed-Form Tangent Action Law + Zero-Gradient Test-Time Learning Proof:** $a_t^+ = \tanh\big(u_\theta(z_t) + \eta(\nabla_a r_\psi + \gamma B_\psi(z_t)^\top \vec{g}_z(z_t))\big)$, tested both online from scratch AND with **100% frozen weights (`requires_grad=False`) adapting purely via memory context across episodes under unseen physics shifts**.
- **Explorer 4 (GPUs 6–7, `wmpc_delib` / `wmpc_prior`):** Challenging reflexive MLP policy structure itself via **active online deliberative latent trajectory planning** (GPU-batched hybrid gradient + MPPI lookahead in hyperspherical world space) + supervised policy distillation.

---

## Strategic Elevation (Rounds 2 → 3): From Necessary Principles to a Small Interaction Foundation Model Paradigm
- **Phase A (Rounds 1–2 — Mechanism Isolation):** Use fast controlled per-task experiments across `T1–T8` to falsify weak ideas and prove via single-factor ablations *which* principles (input structure, non-Bellman multi-horizon distributional/realized credit, vector pathwise vs. deliberative planning vs. flow transport, critic-free vs. joint world-value) are strictly necessary.
- **Phase B (Round 3 — Small Interaction Foundation Model on 8× 96GB Blackwell GPUs):** Elevate the validated principles beyond small per-task Deep RL MLPs into a **`bf16` Causal Interaction Transformer Foundation Architecture (`~15M–30M` params, FlashAttention + RoPE + SwiGLU)**:
  1. **In-Context Causal & Cross-Trajectory Sequence Backbone:** Replaces hand-crafted finite differences with native sequence attention over live interaction tokens `(o, a, r)_{t-L:t}` *plus* **self-discovered top-trajectory in-context memory tokens** (zero external demos—online self-context adaptation for non-Markovian & shifting-physics control!).
  2. **Unified Multi-Embodiment Online Foundation Training vs. Per-Task Specialists:** Test whether ONE shared foundation backbone trained jointly online across all 8 heterogeneous embodiments (`5D`–`348D` obs, `1D`–`21D` act, zero demonstrations) matches or surpasses single-task Deep RL specialists and unlocks rapid few-episode adaptation to unseen physics shifts.


---

## Round 4B & Round 5: Zero-JEPA `D-PSR`, Three-System `ECC-MIND` Audit, 48-Checkpoint Representation X-Ray & Unified Single-System `UNIFY-MIND`

> **Full structured design ledger & master ablation tables:** See [DESIGN_EVOLUTION_AND_ABLATIONS.md](file:///data/jiefeng/agent-exploration/rl/DESIGN_EVOLUTION_AND_ABLATIONS.md).

### 1. Completed Round-4 Representation & Decision-Intelligence Milestones
- **`24 / 24` Exact `SimBaV2-SAC` (ICML 2025) Baseline (`src/baselines/simbav2_sac.py`):**
  - Final 3-seed IQMs: `humanoid = 4,148.5 ± 1,206.4` (late fall-cliff crashes from `6,832 -> 2,533`), `dmc_humanoid_walk = 435.5 ± 39.7`, `mw_drawer_open = 4,773.2 ± 44.7 (100%)`, `mw_peg_insert = 970.3 ± 710.4 (18.8%)`, `dmc_cartpole_sparse = 0.0 ± 0.0 (0/3)`, `hopper_delayed50 = 1,335.5 ± 1,162.8`, `walker2d_posonly = 438.2 ± 47.2`, `halfcheetah_latentphys = 476.5 ± 116.6`.
- **`63 / 63` `256D` Chaotic Clutter + 16-Branch MuJoCo Counterfactual Steerability Tournament (`src/paradigms/cjepa_distractor_probe.py`, `results/cjepa_clutter_study/representation_probes.json`):**
  - Exposed **JEPA's Anti-Collapse Dilemma**: `L2-JEPA + VICReg` flattened sparse contact channels (`gn=40`), while `Simplicial-InfoNCE` suffered periodic-gait false-negative repulsion (`1,065 -> 312` in `jepa_transfer_study.py`) and cross-episode static-goal repulsion (`mcos = -0.049`).
  - **Zero-JEPA `D-PSR` (`pace_dpsr` & `ecc_dpsr`)**: Grounding continuous sphere embeddings strictly on stationary multi-step real action-inverse CE + `{1, 5, 20, 50}` categorical outcome spectra took **`#1` on `halfcheetah_latentphys_clutter256` (`1,739.2` Final IQM, `1,133.6` AULC vs `-187` PPO / `-290` SAC)**, **`#1` causal state $R^2$ across `3/3` tasks** (`0.885` Walker `qvel`, `0.989` Peg 3D goal, `0.800` Cheetah), **`#1` 16-branch MuJoCo counterfactual physical-steering $R^2$ (`0.892`)**, and was the **only method (`1/7`) to break `0%` on `mw_peg_insert_clutter256` (`295.1` IQM, Seed 1 `645.3`)**.
- **`24 / 24` `ECC-MIND v1` (`src/paradigms/ecc_decision.py`) & `240`-Run Runtime Deliberation / Zero-Grad Fault Proofs (`src/paradigms/ecc_intelligence_proofs.py`):**
  - Set **3 All-Time Lab Records**: `halfcheetah_latentphys = 4,312.5 ± 246.8` (`9.05x` `SimBaV2-SAC`), `dmc_cartpole_sparse = 765.8 ± 21.1` (`3/3`), `hopper_delayed50 = 3,388.9 ± 63.4` Peak / `2,265.5` AULC (`3.0x` `SimBaV2-SAC`), plus `walker2d_posonly = 2,956.4` (`6.75x` `SimBaV2`), `mw_peg_insert = 2,041.6 ± 21.3 (56.2%)`, and `3/3` walking on `dmc_humanoid_walk` (`268.6`, `141x` `PACE-v1`).
  - **Runtime 1st-Order Steering vs. 0th-Order MPPI (`Study A`):** Beat `64`-trajectory MPPI by `+1,001..+1,263` IQM on `17D Humanoid` (`+327.1` on identical weights at test time) and cut cross-seed variance `3.8x` via regime-adaptive epistemic cliff caution.
  - **Zero-Gradient (`requires_grad=False`, `Δθ == 0.0`) 5-Fault Adaptation (`Study B`):** Recovered `HalfCheetah` `+233.5%` (`221 -> 738`, IQM `858` vs `34` memoryless `S1+S2`; inverted joint `-221 -> +956`), `Walker2d` inverted joint `+715.8%` (`76 -> 616`), and `Peg-Insert` jam `+471.6%` (`161 -> 920`).

### 2. 48-Checkpoint Microscopic Representation X-Ray (`src/eval/representation_anatomy.py`, `results/ecc_vs_simbav2_representation_anatomy.json`) & Stage-5 Radical Unification (`UNIFY-MIND`)
- Direct internal audit of `ECC-MIND v1` vs. `SimBaV2-SAC` exposed **three structural flaws** inside `ecc_decision.py` (`3,583` lines, `22` classes):
  1. **Disconnected policy/critic trunks (`CKA(z_t, Sys1) = 0.35–0.66`):** `D-PSR` ($z_t$) learned `mw_peg_insert` geometry (`R^2 = +0.604`), while `System-1` ran on raw inputs and threw away `73%` of it (`R^2 = +0.162`).
  2. **Unjustified `Conv1d(k=4)` & `RoPE` critique:** `Conv1d` failed hidden `[mass, friction, 6D gain]` identification (`R^2 = -0.299`), and `RoPE` rotates identical physical states across lags out of alignment on $\mathbb{S}^{d-1}$.
  3. **Inconsistent Euclidean normalization & `8.3 / 17` `Humanoid` Action-Jacobian rank collapse.**
- **Active Round 5 Across All 8 GPUs:**
  - **GPUs `0–3` (`src/paradigms/unify_mind.py`):** `<700`-line single-system **`UNIFY-MIND`** (`24/24` runs + anatomy + OOD generalization) combining all 3 systems into ONE `nGPT/SimBaV2` Hyperspherical In-Context Causal Backbone (`CKA = 1.0`) + Full-Rank Dual-Sphere `D-PSR` + Trust-Region EMA Policy Head.
  - **GPUs `4–7` (`src/paradigms/unify_ablations.py`):** `90`-run 6-arm controlled study (`unified_attn_1pass` vs `unified_plus_sys2_sys3` vs `ablate_seq_gated_ssm` vs `ablate_seq_conv1d` vs `ablate_disconnected_trunks` vs `ablate_unreg_euclidean`).


---

## Round 5 Outcome & Round 6 Final Synthesis: Asymmetric Dual-Pathway Causal Control (`ADPC`)

### 1. What the `90`-Run Single-Trunk Unification Tournament (`src/paradigms/unify_ablations.py`) Falsified & Proved
- **Falsified Naive 1-Trunk Sharing (`7,108.8 ± 147.3` vs. `903.6` on `Humanoid @ 300k`):** Forcing Actor, Critic, and `D-PSR` through one shared `L=16` sequence trunk collapsed `Humanoid` by `7.9x` (`903.6` in `unified_attn_1pass`, `813.4` in `unify_mind` @ `500k`) and `dmc_humanoid_walk` (`1.5`), whereas decoupling the fast proprioceptive `SimBaV2` Dual-Sphere trunk + Trust-Region EMA hit **`7,108.8 ± 147.3` at `300k`** (`1.7x` `SimBaV2-SAC`'s `500k` score with `8x` tighter seed variance!).
- **Confirmed Necessity of Runtime `System 2` + `System 3` (`320.8 -> 1,737.2`, `5.4x` on `mw_peg_insert`):** A short sequence window cannot replace runtime 1st-order counterfactual steering and cross-episode surprise memory on 50-goal discontinuous contact tasks.
- **Confirmed Physical Inductive Bias Over Quadratic Attention at `300k` Tabula-Rasa Scale:** Local translation-invariant kinematics (`Conv1d`: `2,941.8` `HalfCheetah`, `1,513.6` `Peg-Insert`) and Zero-Position ODE exponential integration (`Gated-SSM`: `1,911.8` `Walker2d-PosOnly`) strongly outperformed quadratic Self-Attention (`1,603.8` / `320.8` / `1,206.8`).
- **Confirmed `SimBaV2` Hyperspherical + Trust-Region EMA Stabilization:** Reduced `Humanoid` cross-seed std **`17x`** (`43.8–147.3` vs. `746.6` in `ablate_unreg_euclidean`).

### 2. Round 6 Outcome & Round 7 Final Synthesis: Multi-Horizon Sampling Verification & `AMHC` (*Adaptive Multi-Horizon Causal Control*)

#### A. What Partial `ADPC v1` (`10/24`) Exposed & Why We Audited Multi-Horizon Credit
- Auditing `adpc_control.py` on the canonical leaderboard revealed `87.5%` on `mw_drawer_open` (`4,068.9`) and `50%` peak on `mw_peg_insert` (`2,421.4`), **but** exposed a `20×` actor gradient-scaling regression on high-DoF locomotion (`humanoid = 525.9`), brittle dimension/Nyquist threshold switches, and an unproven assumption: **did multi-step heads all using $\gamma = 0.99$ actually predict multiple horizons, or did they collapse to predicting ONE single horizon ($1/(1-\gamma) = 100$)?**

#### B. `24 / 24` Controlled Multi-Horizon Sampling & Held-Out 5-Horizon Monte-Carlo $R^2(H)$ Verification (`src/paradigms/verify_multi_horizon_sampling.py`, `results/multi_horizon_sampling_verification.json`)
- Comparing `single_h100_heuristic` vs. `fixed4_same_gamma` ($n \in \{1, 5, 20, 50\}$, all $\gamma = 0.99$) vs. `sampled_horizon_rate` ($H \sim \text{LogUniform}\{1..100\}$, $\gamma_H = 1 - 1/H$, $n(H) = \min(H, 50)$) across `mw_drawer_open`, `hopper_delayed50`, `dmc_cartpole_sparse`, and `humanoid` (`300k` steps, `2` seeds, held-out probe across $H \in \{1, 5, 20, 50, 100\}$):
  1. **Confirmed Single-Horizon Collapse in Fixed-$\gamma$ Multi-Step Heads:** `fixed4_same_gamma` collapsed to `corr(pred_{H=1}, pred_{H=100}) = 0.9616–0.9991` and `|pred_{H=100}| / |pred_{H=1}| = 0.998–1.008` (`raw R^2(H=1..50) < -7`).
  2. **Confirmed Continuous Horizon Sampling Unlocks True Multi-Scale Prediction:** `sampled_horizon_rate` achieved uncalibrated **`raw R^2(H) = 1.000, 0.997, 0.999, 0.969, 0.853`** across $H \in \{1, 5, 20, 50, 100\}$ on `hopper_delayed50` (`6.8×` higher $R^2(H=100)$ than `single_h100_heuristic`'s `0.125`) and **`0.847, 0.958, 0.941, 0.791, 0.539`** on `humanoid` (`corr(H1, H100) = -0.1131`, `scale_ratio = 63.2×`).
  3. **Discovered the Multi-Horizon Representation vs. Control Separation Theorem:** Driving the *actor* directly from truncated myopic discounts $\gamma_H < 0.99$ without a survival continuation tail $\gamma^n V_\infty(x_{t+n})$ induces time-inconsistent reward-flushing (`30.6` on `hopper_delayed50`, `1,873.5` on `humanoid`).

#### C. Clean Heuristic-Free Dual-Branch `AMHC` (`24 / 24` Complete — `src/paradigms/amhc_general.py`, `results/amhc_intelligence_audit.json`)
- Unifies **Branch 1** (FiLM-conditioned continuous horizon-sampled reward-rate trunk supervision $H \sim \text{LogUniform}\{1..100\}$, $\gamma_H = 1 - 1/H$) with **Branch 2** (survival-completed `{1, 5, 20, 50}` control spectrum weighted by a learned **Bellman-Asymmetric Empirical-Bayes Horizon Gate** penalizing total AR(1) exploratory perturbation `raw_dev_n` on negative suboptimality drops $Y^{(n)} < Y^{(1)}$ while penalizing only policy-shift excess `ex_dev_n` on positive discoveries, with zero free-death crash refunds and zero task/dimension switches).
- **Exact `24 / 24` (`8 Tasks × Seeds 0, 1, 2`) Final Results (`0` NaNs, `0.62–1.87 ms/step` fast inference):**
  - `humanoid` (`500k`): **`7,286.2 ± 262.2`** (`Peak = 7,628.3`, `AULC = 5,230.8`; `raw R^2(H=1..50) = 0.814, 0.909, 0.801, 0.450`, `scale_ratio = 95.9×`).
  - `mw_drawer_open` (`300k`): **`4,812.4 ± 3.7` (`100.0%` Success across all `48/48` episodes — #1 All-Time Lab Record; `raw R^2(H=1..50) = 1.000, 1.000, 0.998, 0.571`, `scale_ratio = 104.4×`)**.
  - `mw_peg_insert` (`300k`): **`4,576.2 ± 16.5` (`87.5%` Success across all `3/3` seeds — #1 All-Time Lab Record by `+830`; `raw R^2(H=1..100) = 0.935, 0.961, 0.908, 0.832, 0.608`, `scale_ratio = 111.5×`)**.
  - `dmc_cartpole_sparse` (`300k`): **`723.7 ± 25.7`** (`3/3` solved; `raw R^2(H=1..100) = 0.998, 1.000, 1.000, 0.996, 0.933`, `scale_ratio = 111.6×`).
  - `hopper_delayed50` (`300k`): **`1,947.4 ± 884.0`** (`Peak = 2,267.7`, `0%` hand-coded `y_50 >= y_1` threshold; `scale_ratio = 69.3×`).
  - `walker2d_posonly` (`300k`): **`3,803.6 ± 1,738.4`** (`Peak = 4,638.2` — #1 All-Time Lab Peak Record; `raw R^2(H=1..100) = 0.922, 0.904, 0.838, 0.721, 0.563`, `scale_ratio = 89.1×`).
  - `halfcheetah_latentphys` (`300k`): **`4,034.5 ± 45.4`** (`13×` tighter std than `PCHD-Unified`; `raw R^2(H=1..100) = 0.991, 0.981, 0.862, 0.623, 0.364`; `+39.5` bitwise `max |Δθ| == 0.0` 8-episode mid-life joint-inversion recovery).
  - `dmc_humanoid_walk` (`500k`): `2.46 ± 0.29` (beats `PPO` `1.5` & `PACE` `1.9` with `raw R^2(H=1..100) = 0.934..0.809`, confirming that non-terminating 21-DoF floor escape specifically requires unblocking multi-horizon policy alignment or higher UTD).

---

## Round 8 Final Synthesis: 3-Module `PMCC` (*Precision-Weighted Multi-Horizon Causal Control*, `src/paradigms/pmcc_control.py`, `PMCC_DESIGN_DOC.md`)

### 1. Forensic Falsification of Exploration Failure on `dmc_humanoid_walk` & `8 → 3` Module Reduction
- Comparing `results/pchd/dmc_humanoid_walk_seed0.json` (`390.7`) against `results/amhc/dmc_humanoid_walk_seed0.json` (`2.46`) proved `dmc_humanoid_walk` is **not** an exploration failure (`t = 0..20` resets standing upright every episode). Instead, `AMHC`'s `sigmoid(4 * snr)` evaluated to `0.50` at zero drop + 4 collapsed $\gamma = 0.99$ `q_heads` (`b1_sq = 0.0000`), hard-locking **`w ≈ [0.70, 0.14, 0.05, 0.10]` on all 8 tasks** (`actor_grad_norm` attenuated `68×`: `0.0408 → 0.0006` on upright steps) while siloing multi-horizon value geometry away from the policy across 8 separate trunks and 2 fixed action blends (`0.60/0.40`, `0.75/0.25`).
- **`PMCC` (`src/paradigms/pmcc_control.py`)** reduces the system to **3 clean modules** (`UnifiedMultiHorizonEncoder`, `PrecisionMultiHorizonCritic`, `LocallyLinearSimBaActor` + analytical-queue 3-step MVE with inverse-variance precision $\lambda_{\text{phys}} = \text{clip}(\sigma_Q^2 / (\sigma_Q^2 + \sigma_{\text{phys}}^2), 0.15, 0.65)$).

### 2. Stage-1 Controlled 3-Arm Ablation (`24 / 24` Runs — `results/pmcc_ablation_summary.json`)
- **`pmcc_gate_only` (+ One-Sided Performance-Difference Gate):** Restored $w_{20} + w_{50} = 0.29–0.40$ (`+34.7%` AULC on `hopper_delayed50`), yet `dmc_humanoid_walk` remained at `2.63` (`0/2`) while Policy still saw unaligned `32D z_sys`.
- **`pmcc_aligned_z` (+ Shared Multi-Horizon Value-Aligned State $s_t = [u_t, c_{\text{align}}\,\text{sg}(z_t^{\text{EMA}})]$):** Unlocked **`2 / 2` walking seeds on `dmc_humanoid_walk` (`2.63 → 213.08`, `81×` jump: `79.4, 346.8`)** and lifted `mw_peg_insert` to **`4,612.1 ± 4.7`**.
- **`pmcc` (+ Analytical-Queue MVE & Inverse-Variance Precision $\lambda_{\text{phys}}$, `0` Fixed Blends):** Eliminated late `humanoid` fall-cliff crashes (`6,491.3 ± 226.7`, `6.2×` tighter std, `Final/Peak = 0.9988`), jumped `hopper_delayed50` to `1,876.0` (`+40.9%` AULC, `s0: 3,115.4`), walked `370.9` on `dmc_humanoid_walk s0`, and boosted `mw_peg_insert` AULC `+32.3%` (`2,487.8`, `87.5%` succ).

### 3. Stage-2 Full `24 / 24` Canonical `PMCC` Benchmark + 5-Horizon $R^2(H)$ Audit (`results/pmcc_intelligence_audit.json`)
- `walker2d_posonly` (`300k`): **`4,900.1 ± 617.7` (`Peak = 5,406.6`, `[5,725.0, 4,238.8, 4,736.7]` — #1 All-Time Lab Record across `950+` runs; `11.2×` `SimBaV2-SAC`; `raw R^2(H=1..50) = 0.97, 0.96, 0.91, 0.79`)**.
- `mw_peg_insert` (`300k`): **`4,558.4 ± 71.1` (`87.5%` Success on `3/3` seeds, `#1` All-Time AULC `2,388.7`; `raw R^2(H=1..50) = 0.99, 0.99, 0.97, 0.87`, `scale_ratio = 111.0×`)**.
- `humanoid` (`500k`): **`6,753.2 ± 414.1` (`[6,717.9, 6,264.6, 7,277.1]`, `0.9993` Final/Peak stability; `raw R^2(H=1..100) = 0.88, 0.93, 0.84, 0.60, 0.23`)**.
- `hopper_delayed50` (`300k`): **`2,294.2 ± 1,172.1` (`[3,115.4, 636.6, 3,130.5]`, `+346.8` over `AMHC`, `w = [0.38, 0.21, 0.22, 0.19]`)**.
- `mw_drawer_open` (`300k`): **`4,100.0 ± 1,019.2` (`66.7%` succ, `2/3 @ 100%: 4,818.9, 4,822.5`; `raw R^2(H=1..20) = 1.000, 1.000, 0.999`)**.
- `halfcheetah_latentphys` (`300k`): **`2,205.7 ± 1,279.8` (`s2: 4,013.4`, `4.6×` `SimBaV2-SAC`, `w = [0.31, 0.28, 0.23, 0.18]`)**.
- `dmc_cartpole_sparse` (`300k`): **`523.3 ± 293.5` (`3/3` discovered `[717.0, 744.4, 108.5]` vs `0.0` `SimBaV2-SAC`; `raw R^2(H=1..100) = 0.91..0.65`)**.
- `dmc_humanoid_walk` (`500k`): **`125.6 ± 173.5` (`s0: 370.9`, `51×` `AMHC`; `raw R^2(H=1..100) = 0.94..0.49`)**.

### 4. Round 8B (`PMCC v2`) — Variance Forensics, Product-Sphere Audit & Three Active Challenges
- **Completed Step-3 Implementation Audit (`results/pmcc_v2_implementation_audit.json`):** Verified `0.0` static-pose shortcut leak into `c_sys`, `0.0` zero-action steering residual, `61.6%` `c_sys` `eRank`, `0.046–0.059` (`<= 0.20`) relative value-to-physics gradient ratio, and `8.0×` higher counterfactual action-steerability ratio (`2.298` vs `0.287`).
- **Three Core Challenges Logged for Step-5 Refinement (`PMCC_DESIGN_DOC.md` §6.4):**
  1. *Horizon-Bias vs. Exploratory-Drag Trade-Off:* Distinguishing genuine multi-step credit lag ($Y^{(50)} > Y^{(1)}$ on `hopper_delayed50` / `cartpole`) from cumulative AR(1) exploratory gait drag ($Y^{(50)} < Y^{(1)}$ on dense non-terminating `halfcheetah_latentphys`, where quadratic `neg_drop^2` under-truncates moderate drag).
  2. *`SimBaV2` Unit-Sphere Stiffness vs. Low-UTD (`0.125`) Plasticity:* Comparing full internal `SimBaV2` unit-weight projection against Product-Sphere outer geometry + `LayerNorm` residual blocks + relative gradient-norm projection across 48 `150k`-step runs.
  3. *Zero-Reward Equilibrium Escape (`21-DoF dmc_humanoid_walk`) vs. High-Speed Cliff & Contact Precision (`humanoid`, `mw_peg_insert`)* under one fixed hyperparameter law at `UTD = 0.125`.

### 5. Round 8C (`PMCC-Stationary` / `pmcc_s` & `pmcc_s2`) — Policy-Invariance Partition, One-Way Multi-Horizon Forecast DAG & `44`-Run Diagnostic Factorials
- **Microscopic Audit (`results/pmcc_s_implementation_audit.json`):** Verified `max_policy_value_grad_into_module1 == 0.0` in both `pure_stationary` and `mh_dag_actor`, `0.0` 3D Euclidean velocity warp, `0.0` pose-shortcut leak into `c_sys`, and `0` NaNs under CUDAGraph.
- **Controlled `36 / 36` Two-Arm `150k` Proof (`results/pmcc_s_compare_150k_summary.json`):** Enforcing `0.0` policy/value gradient into Module 1 ($z_t^{\text{phys}}$) while feeding Module 2's detached multi-horizon return forecast ($m_t^{\text{EMA}} \in \mathbb{S}^{31}, H \sim \text{LogUniform}\{1..100\}$) into both $Q_\phi$ and $\pi_\theta$ (`pmcc_s_mhdag` vs. `pmcc_s_pure`) won **`5 / 5` active `300k` tasks at `150k`** (`HalfCheetah`: `1,439.2 ± 640.7 → 3,309.5 ± 172.6`; `Drawer`: `4,812.6 ± 2.8 [100%]`; `Walker2d`: `3,522.0 → 4,252.9`; `Hopper-Delayed50`: `989.1 → 1,382.3`; `CartPole-Sparse`: `488.9 [3/3]`), lifting `HalfCheetah` held-out $R^2(H=100)$ from `0.042` to **`0.559`**.
- **Five Supplementary `150k` Diagnostic Factorials (`44` Runs Total):**
  - `results/pmcc_s_pess_verify_150k.json` (`12` runs): Falsified `beta_unc = +0.15` + `log_std_max = 0.65` alone (`150.0` vs. `198.7` on `mw_peg_insert`).
  - `results/pmcc_s_latv_verify_150k.json` (`6` runs): Confirmed latent MVE value `V_lat` cannot be trained on unfiltered replay `rate_dist` (`HalfCheetah`: `3,307.2 → 2,041.9`); must target crash-filtered `101`-bin `p_ctrl_mix`.
  - `results/pmcc_s_peg_factorial_150k.json` (`12` runs) & `results/pmcc_s_final_verify_150k.json` (`8` runs): Proved `smooth_eps = 0.04` on `255`-bin `[-13, 13]` `rew_dist` corrupted `0.016` micro-rewards via `±13,272` tail smoothing (`1,355.9 → 248.9`), and `results/pmcc_s_cal255_verify_150k.json` (`6` runs) calibrated `atom_scale = 0.03, rew_smooth = 0.0, stem_max_grad_norm = 2.5` (`HalfCheetah @ 150k = 3,058.9 ± 205.3`).
- **Completed `24 / 24` Canonical Benchmarks (`pmcc_s` [`101`-bin] & `pmcc_s2` [`255`-bin `0.03` + `stem_max_grad_norm = 2.5`]):**
  - `halfcheetah_latentphys`: **`4,213.6 ± 206.0` (`pmcc_s2`: `[4,147.2, 4,001.1, 4,492.4]`; `pmcc_s`: `4,105.8 ± 154.5`; `c_sys eRank = 76.1%`; `raw R^2 = 0.99..0.39`)**.
  - `mw_drawer_open`: **`4,818.4 ± 2.2` (`100.0%` `3/3` in `pmcc_s` — #1 All-Time Lab Record, `455×` lower std than `PMCC v1`; `3,381.1` in `255`-bin `pmcc_s2`)**.
  - `dmc_cartpole_sparse`: **`790.4 ± 56.0` (`pmcc_s`, #1 All-Time Lab Record) / `753.5 ± 52.9` (`pmcc_s2`, `3/3 > 698`, `raw R^2(H=1..100) = 1.00, 1.00, 1.00, 0.99, 0.90`)**.
  - `dmc_humanoid_walk`: **`271.5 ± 244.0` (`pmcc_s2`: `2/3` walking `[592.9, 2.2, 219.4]`, where `s0 = 592.9` surpasses `SimBaV2-SAC`'s `435.5` for the first time at `UTD = 0.125`! `raw R^2 = 0.98..0.66`)**.
  - `humanoid`: **`6,943.5 ± 311.3` (`pmcc_s2`: `[7,364.7, 6,843.6, 6,622.2]`, `Final/Peak = 0.9881`; `pmcc_s` `5,798.6 ± 2,385` vs. `AMHC` `7,286.2`)**.
  - Regressed tasks vs. `AMHC` / `PMCC v1`: `mw_peg_insert` (`895.9` / `1,965.6` vs. `4,576.2` / `4,558.4`), `walker2d_posonly` (`4,212.3` / `3,474.6` vs. `4,900.1`), and `hopper_delayed50` (`1,868.0` / `1,648.5` vs. `2,294.2`).

### 6. Round 8D — Forensic Postmortem (`amhc_general.py` & `pmcc_control.py` vs. `pmcc_stationary.py`) & Logged Forward Paths
- **Honest Assessment & Self-Correction:** Across the full 8-task suite, `PMCC-S` and `PMCC-S2` performed **worse overall than `AMHC` and `PMCC v1`**. Direct line-by-line inspection of `src/paradigms/amhc_general.py` (`lines 89–92, 159–160, 751–756, 919–921, 949–973`) **falsified** our earlier `"monolithic-Q vs. V(s) + s_A A(s, a) Vernier conflict"` guess: `amhc_general.py` used the **exact same monolithic `101`-bin `[-10, 10]` control critic and `j_combined / s_eff` actor objective as `PMCC v1`**, and **both** achieved `87.5%` (`4,576.2` / `4,558.4`) on `mw_peg_insert`!
- **Exact 3 Implementation Regressions Isolated in `src/paradigms/pmcc_stationary.py`:**
  1. **Missing Deterministic Centerline Evaluation `J(tanh(μ))`:** `amhc_general.py` optimized `0.75 · J(π_stoch) + 0.25 · J(tanh(μ))`, anchoring the deterministic test policy; `pmcc_stationary.py` used pure off-center `tanh(μ ± σ·ε)` pairs (`σ ≈ 0.45–0.55`), where both `±σ·ε` perturbations miss `2 mm` peg corridors and narrow bipedal balance ridges.
  2. **`192`-Dim Latent Flooding of `s_0_ctrl` (`32D c_t + 128D h_t + 32D m_t`):** `amhc_general.py` kept `256D h_0` internal to the 3-step physics rollout and only concatenated `32D z_sys` to `u_0` (`pd_dim + 32`). Dumping `128D h_t` directly into `s_0_ctrl` outnumbered `28D` proprioception `7 : 1` on `Walker2d` / `Hopper` and diluted `6` peg/hole dims to `2.1%` of `278D`.
  3. **`kin_decoder(h_k) -> critic` OOD Covariate Shift + Extra `raw_dev / dev_step_ema` Penalty:** Feeding blurry reconstructed kinematics into `critic` (trained only on exact simulator `u_0`) instead of latent `v_lat(h_k)` trained on `101`-bin `p_ctrl_mix` caused OOD value collapse after initial peg-hole discovery (`mw_peg_insert s2: 313.9 @ 100k -> 9.5 @ 125k`), while `0.08 * raw_dev / dev_step_ema` halved `w_20 + w_50` relative to `PMCC v1`.
- **Two Logged Next-Step Architectural Paths (`PMCC_DESIGN_DOC.md` §7.6 & §8):**
  1. **`PMCC-Unified` Surgical Fix:** `101`-bin `[-10, 10]` backbone + compact `s_t = [u_t, α_c sg(c_t^EMA), α_m sg(m_t^EMA)]` (`pd_dim + 64`, `0` drift in Module 1, `h_t` kept internal to latent `v_lat(h_k)` 3-step rollout) + `PMCC v1`'s `compute_pd_horizon_weights` + 3-point Simpson centerline+antithetic actor `0.25 J(a⁺) + 0.50 J(tanh(μ)) + 0.25 J(a⁻)`.
  2. **`ICL-C3` (*Policy-Implicit In-Context Chunked Causal Control*):** Chunked $(o, a, r)$ sequence context ($M \approx 10$ tokens $\times$ $C = 4\text{–}5$ steps = $40\text{–}50$ physical steps) making the behavior policy observable inside history so multi-horizon return forecasting is natively stationary across replay.

### 7. Round 8E — `PMCC-Unified` (`pmcc_u`, `src/paradigms/pmcc_unified.py`) Controlled `150k` Synthesis & Full `24 / 24` Canonical Benchmark Victory (Concluding the Pre-`ICL-C3` Phase)
- **Microscopic Audit (`results/pmcc_best_implementation_audit.json`):** Verified `pose_shortcut_leak_into_c_sys == 0.0`, `max_value_grad_into_c_sys_stem == 0.0`, `ctrl_dim == pd_dim + 96` (`[32D c_sys, 64D z_mh]`), and `0` NaNs across all `57` controlled `150k` verification runs and all `24 / 24` canonical benchmark runs.
- **Two Key Discoveries From the `57`-Run `150k` Verification Gates (`pmcc_u_150k` $\to$ `pmcc_u2_150k` $\to$ `pmcc_u3_150k` $\to$ `pmcc_u_duel_150k` $\to$ `pmcc_best2_150k` $\to$ `pmcc_best3_150k`):**
  1. **Kinematics-Anchored Stationary Split (`z_t = [32D c_sys, 64D z_mh]`) + Detached `v_ctrl(z_t.detach())` MVE + Centerline `0.25 J(tanh(μ))`:** Pure unanchored value-forecast latents $m_t$ (`SphereNorm`/`BallNorm` without `[o_t, Δo_t]` kinematics anchor) collapsed 50-goal `mw_peg_insert @ 150k` (`34.7–58.5`) by aliasing constant pre-grasp plateaus across 50 3D goals. Partitioning Module 1 into `100%` policy/pose-invariant `32D c_sys` (`c_sys eRank = 74.2%` on `HalfCheetah`) + kinematics-anchored `64D z_mh` (`1.8 * kin_loss` + `0.08×` continuous horizon-sampled $\bar{V}_\psi(z, H)$) + detached `101`-bin `v_ctrl` trained on `p_ctrl_mix` + unit-matched `disagree / 96.0` in $\lambda_{\text{phys}}$ + `0.75 J(π_stoch) + 0.25 J(tanh(μ))` jumped `mw_peg_insert @ 150k` **`52×` (`58.5 → 3,049.1`, `s0 = 4,596.9 / 87.5%`)**.
  2. **Aleatoric `dist_var -> w_1 = 0.23` Positive-Feedback Trap Eliminated (`pmcc_best2` $\to$ `pmcc_best3`):** Wide categorical spread `dist_var` on non-terminating locomotion (`HalfCheetah s2`) inflated `sig_boot_sq <= 25.0`, penalizing `n=1` (`0.98 * sig_boot_sq`) `2.65×` harder than `n=50` (`0.37 * sig_boot_sq + 0.55`) and locking `w_1 = 0.23` (`1,254.0 @ 150k`). Bounding `sig_boot_sq <= 1.20` to **epistemic** twin-critic disagreement + `2.50` unclamped `raw_dev` non-terminating `alive_subopt` restored `w_1 = 0.51` and lifted `HalfCheetah s2` from `1,254.0` to **`3,216.2 @ 150k`** and **`4,906.0 @ 300k`**.
- **Full `24 / 24` Canonical `PMCC-Unified` (`pmcc_u`) Results (`results/pmcc_u_intelligence_audit.json`, `results/master_leaderboard_summary.json`):**
  - `humanoid` (`500k`): **`8,537.0 ± 684.4` (`[9,376.6, 7,700.2, 8,534.1]`, `#1` ALL-TIME LAB RECORD by `+1,250.8` over `AMHC` `7,286.2` & `+1,783.8` over `PMCC v1` `6,753.2`; `Final/Peak = 0.9947`; 16-ep unfiltered mean `7,663.1 ± 97.7`)**.
  - `mw_peg_insert` (`300k`): **`4,607.1 ± 23.7` (`93.8%` Success [`45/48` eps], `[4,633.9, 4,576.3, 4,610.9]`, `#1` ALL-TIME CANONICAL RECORD over `AMHC` `4,576.2 [87.5%]` & `PMCC v1` `4,558.4 [87.5%]`; `raw R^2(H=1..50) = 0.99, 0.99, 0.95, 0.80`)**.
  - `walker2d_posonly` (`300k`): **`5,253.7 ± 305.5` (`[5,524.7, 5,409.6, 4,826.9]`, `#1` ALL-TIME LAB RECORD, `+353.6` & `2.0×` lower std than `PMCC v1`, `+1,450.1` over `AMHC`, `12.0×` `SimBaV2-SAC`; `raw R^2(H=1..100) = 0.94, 0.93, 0.88, 0.77, 0.55`)**.
  - `mw_drawer_open` (`300k`): **`4,816.7 ± 2.45` (`100.0%` Success [`48/48` eps], `[4,819.7, 4,813.7, 4,816.8]`, `#1` ALL-TIME AULC `4,299.0`, `416×` lower std than `PMCC v1`)**.
  - `dmc_cartpole_sparse` (`300k`): **`756.3 ± 33.2` (`3/3` solved `[729.0, 737.0, 803.0]` vs `AMHC` `723.7`, `PMCC v1` `523.3 ± 293.5`, `SimBaV2-SAC` `0.0`; `raw R^2(H=1..100) = 1.00, 1.00, 1.00, 1.00, 0.88`)**.
  - `halfcheetah_latentphys` (`300k`): **`4,138.3 ± 543.8` (`[3,793.5, 3,715.2, 4,906.0]`, `+103.8` over `AMHC`, `+1,932.6` over `PMCC v1`, `c_sys eRank = 74.2%`, `s2 = 4,906.0` all-time single-seed record)**.
  - `dmc_humanoid_walk` (`500k`): **`124.7 ± 172.7` (`[3.0, 2.2, 368.8]`, `50×` `AMHC`'s `2.5`, matches `PMCC v1` `125.6`, `raw R^2(H=1..50) = 0.96, 0.96, 0.89, 0.77`)**.
  - `hopper_delayed50` (`300k`): **`1,616.6 ± 393.8` (`[1,178.7, 2,133.4, 1,537.6]`, `3/3 > 1,178` vs `636.6/791.6` min seed in `PMCC v1`/`AMHC`, `Peak = 2,628.6 > AMHC` `2,267.7`, `#1` AULC `1,392.1`, 16-ep unfiltered mean `1,898.9 ± 285.0`, `2.2×–3.0×` lower std)**.
- **Clean Conclusion of Pre-`ICL-C3` Phase:** `PMCC-Unified` establishes a single verified best 3-module model dominating `AMHC` (`7/8` final IQM + `#1` AULC & Peak on `hopper_delayed50`), `PMCC v1` (`6/8` final IQM + `1` tie + `#1` AULC & min-seed on `hopper_delayed50`), `SimBaV2-SAC` (`7/8`), and `PPO+GAE` (`8/8`), while isolating the two irreducible physical boundaries of an `8`-step reward-blind `1`-step-action architecture (`W = 8 < 50` reward clock on `hopper_delayed50` and `1`-step excitation of `21-DoF dmc_humanoid_walk` at `UTD = 0.125`) that directly motivate next-phase **`ICL-C3`**.

### 8. Round 8F — Deep Representation Geometry Anatomy (`fig8`–`fig9`) & `2,000,000`-Step Zero-Tuning External Modern Robotics Generalization (`ManiSkill3` NVIDIA PhysX 5 + `28-DoF` `Adroit`, `fig10`)
- **Held-Out Representation Anatomy & Forensics (`results/representation_geometry_audit.json`, `results/deep_representation_forensics.json`, `figures/fig8_*.png`, `figures/fig9_*.png`):**
  - **Spectral Collapse vs. Full-Rank Basis:** Pure 1-step TD `SimBaV2-SAC` (`256D`) collapses `96%–97%` of its dimensions (`eRank = 3.09%` `HalfCheetah`, `4.32%` `Peg-Insert`), whereas `PMCC-Unified`'s `32D c_sys` maintains **`69.9%` `eRank`** (`22.6×` higher rank utilization) with low redundancy against `64D z_mh` (`Linear CKA = 0.37–0.45`).
  - **Pre-Grasp Plateau Aliasing Visually Confirmed:** `PMCC-S` unanchored value `32D m_t` aliased all 50 3D goals during pre-grasp approach (`Pre-Grasp Goal R² = 0.314`, `Spearman ρ = 0.187` $\implies$ `6.2%` succ), whereas kinematics-plus-multi-horizon-anchored `64D z_mh` stratified the 50 goals into parallel distance-preserving spatial lanes (`Pre-Grasp Goal R² = 0.975`, `Δp R² = 0.953`, `Spearman ρ = 0.616`, `H=20 Return R² = 0.859` $\implies$ `93.8%` succ).
  - **Unobserved Mechanics & Jacobian Conditioning:** `c_sys` (`0.058` static-goal $R^2$) decodes masked `9D` `Walker2d` velocities (`0.845`; `0.947` in `z_t` vs. `0.425` raw) and 2-step delayed torques (`0.937`; `0.991` in `z_t`), recovers **`90.5%` (`MLP R² = 0.905`, `Linear R² = 0.749` vs. `0.073` raw)** of unobserved `HalfCheetah` body mass (snapping at the `t = 500` hidden mass jump within `6–7` steps with `0` weight updates), and maintains **`62.6%–82.4%` full actuator rank** in $\frac{\partial \hat{z}_{t+1}}{\partial a_t}$.
- **Zero-Tuning Out-of-Distribution Generalization to `ManiSkill3` (SAPIEN 3 / NVIDIA PhysX 5.3.1 GPU) & `28-DoF` `Adroit` (`36 × 150k` Runs + `24 × 2,000,000` Runs = `53.4M` External Steps, `results/external_robotics_generalization_summary.json`, `results/external_robotics_2m_summary.json`, `figures/fig10_external_robotics_2m_generalization.png`):**
  - At `150k` steps (`18,750` grad updates at `UTD = 0.125`), `PMCC-Unified` already broke through PhysX 5 6-DoF grasping (`PickCube: 20.32 ± 0.69` [`5.0×` `SimBaV2-SAC`'s `4.04`]; `StackCube: 18.75` [`3.4×` `SimBaV2-SAC`'s `5.48`]) right as the `150k` budget cut off takeoff.
  - Scaling to standard **`2,000,000` GPU-parallel steps** (`0` model/loss tuning; `PMCC-Unified` `250k` grad steps vs. `SimBaV2-SAC` `500k` grad steps):
    - **`ms3_pick_cube` (`PickCube-v1`, PhysX 5 `42D/7D` SE(3)):** **`PMCC-Unified` `37.68 ± 0.96`, `87.5%` final success (`[81.25%, 93.75%]`, `96.9%` peak [`93.75%, 100.0%`], `AULC = 32.71`)** vs. `SimBaV2-SAC` `27.01 ± 1.76` (**`34.4%` success**) and `PPO+GAE` `15.17` (**`0.0%` success**).
    - **`ms3_stack_cube` (`StackCube-v1`, PhysX 5 Multi-Stage Stack+Release `48D/7D`):** **`PMCC-Unified` `38.60 ± 3.24`, `53.1%` final success (`s0 = 93.75%` [`15/16`], `s1 = 12.5%`, `AULC = 26.92`)** vs. **`0.0%` success (`26.98`) for `SimBaV2-SAC`** and **`0.0%` (`16.26`) for `PPO+GAE`**.
    - **`ms3_peg_insert_side` (`PegInsertionSide-v1`, PhysX 5 `±3 mm` 6-DoF Mesh Slot `43D/7D`):** **`PMCC-Unified` `34.90 ± 9.74` (`[44.64, 25.16]`, `AULC = 27.20`, `3.2×` `SimBaV2-SAC`'s `8.54` & `3.6×` `PPO`'s `7.57`)**, mastering 6-DoF peg grasp, SE(3) rotation, and slot alignment while stopping right at the `±3 mm` deep-insertion threshold (`0.0%` succ).
    - **`adroit_hand_door` — CORRECTION (Round 8G):** The original `0.0%` / `-28` plateau for all three methods was caused by an upstream reward-sign bug in `gymnasium-robotics==1.4.2` (`+0.1·||palm−handle||` rewards moving *away* from the handle; Farama PR #220). After restoring the original `door-v0` term (`-0.1·||palm−handle||`, verified numerically) and rerunning (`9 × 150k` + `6 × 2M`): at `150k` all methods are `0%` (`PMCC-U -52.6` vs `-55.8/-56.0`); at `2M` **`PPO+GAE` `2,666.6 ± 19.8` (`96.9%`, most reliable)**, `SimBaV2-SAC` `1,476.0 ± 1,536.4` (`46.9%` final, `96.9%` peak, `#1` AULC `1,782`; first success `250k`, `s0` collapsed `87.5% → 0%` after `1.5M`), **`PMCC-Unified` `1,556.3 ± 1,612.8` (`50.0%`; `s1` first success at `750k` → `100%` from `1.75M`, `s0` never solved, AULC `725`)**. Honest verdict: Adroit Door is *not* a structural action-chunking boundary; it is the one external task where `PMCC-Unified` is clearly worse at discovery. Untested hypotheses: half the gradient updates of `SimBaV2` (`UTD 0.125` vs `0.25`) and narrower exploration (`log_std_max 0.65` vs `1.5`) across `28` joints.

---

## Round 9 Final Distillation & Scale-Free Evolution: `PMCC-Clean` (`c11_scalefree_quartet`, `src/paradigms/pmcc_clean.py`, `260+` Full-Budget Runs)

### 1. Round 9A — Subtractive Bloat Removal & `3`-Step vs. `1`-Step MVE Isolation (`c1_stripped`–`c4_clean_1step`)
- **Hypothesis & Setup (`results/pmcc_clean_canonical_8task_c1_stripped_summary.json`, `results/pmcc_clean_ablation_summary.json`, `results/pmcc_clean_bigbatch_summary.json`):** Stripped all 5 auxiliary modules (`255`-bin `v_rate + FiLM`, `65`-bin `inv_net`, `sens_net`, `Sys2` deliberation, plus initially `sys_accel_head`) from `1,597`-line `PMCC-Unified` and tested `0` `150k` shortcuts (strictly full `300k/500k` canonical and `2,000,000`-step external budgets).
- **Results:**
  - **`c1_stripped` (`24 / 24` canonical):** `humanoid` jumped to **`8,696.0 ± 231.1`**, `mw_drawer_open` **`4,821.7 ± 4.3` (`100%`)**, `dmc_cartpole_sparse` **`783.8 ± 40.8`**, `hopper_delayed50` **`2,040.1 ± 641.2`**, while `halfcheetah_latentphys` dipped (`2,715.7`) without `sys_accel_head`.
  - **`500k dmc_humanoid_walk` 4-Arm Sweep:** **`c3_clean_3step` hit `470.1 ± 23.4` (`2/2` walking `[493.5, 446.6]`, beating `SimBaV2-SAC` `435.5` and `PMCC-Unified` `124.7`)** vs. **`c4_clean_1step` `376.0 ± 57.4` (`+94.0` pts from `3`-step MVE over `1`-step physics)** and `c2_no_pess` `2.58` (without `alpha`-matched breakthrough likelihood).
  - **`2,000,000`-Step `AdroitHandDoor` 4-Arm Sweep (`8 / 8` runs):** **Every single stripped arm (`8 / 8` runs) hit `100.0%` final success with zero late Q-collapse (`c3: 3,364.3 ± 62.9`, `c1: 3,362.5 ± 43.8`)**, resolving `PMCC-Unified`'s `50.0%` `Adroit` failure completely.

### 2. Round 9B — Timer Removal (`c5`–`c6`) & End-to-End ICL Causal History (`c7_icl_history`, `64 / 64` Runs in Wave E2)
- **`c6_general` (`results/pmcc_evolve_c5_c6_summary.json`):** Eliminating the `30,000`-step wall-clock timer set `#1` records on `dmc_cartpole_sparse` (**`802.0 ± 27.4`**) and `mw_peg_insert` (**`4,623.9`**), while exposing `h_hist.detach()` gradient blocking on 2-step delayed `HalfCheetah s2` (`1,289.9`) and `23.6%` noisy late replay jumps without a distributional surprise margin.
- **`c7_icl_history` (`results/pmcc_evolve_c7_c8_summary.json`):** Verified bitwise **`0.00e+00` pose leak** when training 7-step `(\Delta o, a)` `CausalConv1d` end-to-end (no `h_hist.detach()`), paired with delayed-queue `sys_accel_head([c_sys, u_0.detach(), a_0])` and $2\sigma_Z$ (`q_max + 2\sqrt{\text{Var}_Z}`) breakthrough threshold (`jump_frac -> 0.000` once running). Lifted `HalfCheetah` to **`3,708.9` (`s2 = 4,204.4`, `+2,914` gain)**, `Walker2d-PosOnly` `+1,249` to **`4,129.3`**, **`ms3_pick_cube 2M` to `40.61 ± 0.91` (`100.0%` success on both seeds!)**, **`ms3_peg_insert_side 2M` to `46.49 ± 2.63`**, and **`adroit_hand_door 2M` to `3,289.1 ± 1.6` (`100.0%` success on both seeds)**.

### 3. Round 9C–9E — Eliminating Manual `{1, 5, 20, 50}` Horizon Constants: `c8` → `c9` → `c10` → Final `c11_scalefree_quartet` (`PMCC-Clean`)
- **`c8_scalefree_horizon` (`32 / 32` 12-Benchmark DONE, `results/pmcc_evolve_c7_c8_summary.json`):** Replaced `{1, 5, 20, 50}` with 3 unbounded scale-free anchors `{1, LogUnif(2, L_rem), L_rem}` + analytical geometric variance $1 - \gamma^{2(n-1)}$. Set **all-time `#1` records on `humanoid` (`9,223.1 ± 517.8`, `[9384.1, 8520.6, 9764.6]`) and `ms3_peg_insert_side 2M` (`47.55 ± 5.11`, `[52.66, 42.44]`)**, plus **`39.81 / 93.8%` on `ms3_pick_cube 2M`** and **`3,083.8 / 96.9%` on `adroit_hand_door 2M`**, while revealing that `L_rem <= 1000` blurred across `HalfCheetah`'s `t = 500` shift (`2,751.9`) and `Walker2d` (`2,167.3`).
- **`c9_scalefree_unified` (`24 / 24` Canonical DONE — Negative Result Logged):** Adding `0.03 * raw_dev` to `boot_err` over-damped `w_end` (`0.20 → 0.05`) on sparse tasks (`Drawer: 3,423`, `Walk: 13.6`); dropped immediately.
- **`c10_scalefree_gamma` (`31+ / 32` Runs, `results/pmcc_clean_canonical_8task_c10_scalefree_gamma_summary.json`):** Unsuppressed 3-anchor `{1, LogUnif(2, L_γ), L_γ}` bounded purely by the analytical discount horizon $L_\gamma = \min(L_{\text{rem}}, \text{round}(\frac{1}{1-\gamma}))$ + linear parameter-travel arc `3.0·Δθ`. Set **all-time `#1` records on `dmc_humanoid_walk` (`443.2 ± 84.0`, `3/3` seeds walking `[413.6, 358.5, 557.6]`) and `ms3_pick_cube 2M` IQM (`40.85 ± 1.34`, `93.8%` succ)**, plus `45.47 ± 1.30` on `ms3_peg_insert_side 2M`, `30.93` (`18.8%` succ) on `ms3_stack_cube 2M`, and `8,516.2` (`s2 = 10,266.9`) on `humanoid`, while isolating two exact flaws: **(a)** 3 anchors inflated $w_0$ to `0.56–0.68` (`82%` of interior draws `< 50` steps, leaving `HalfCheetah s2` at `1,255.8`), and **(b)** linear `3.0·Δθ` grew unboundedly over `2M` steps (`AdroitHandDoor s0 = -49.0 / 0%`).
- **`c11_scalefree_quartet` (`PMCC-Clean` Final Winner — `32 / 32` All-12-Benchmark Suite `100%` DONE, `0` NaNs, `results/pmcc_clean_full_12benchmark_c11_scalefree_quartet_summary.json`, `figures/fig11_pmcc_clean_distillation_and_scalefree_evolution.png`):**
  - Partitioning $[\ln 2, \ln L_\gamma]$ into two equal log-strata around $\sqrt{2 L_\gamma}$ paired with exact boundaries $\{1, L_\gamma\}$ (`0` manual horizon integers) + unit-free logarithmic policy arc $\ln(1 + \Delta\theta)$ (`0` `30k` timer) restored `w ≈ [0.35, 0.30, 0.20, 0.15]` (`~65%` multi-step credit share) across all 12 tasks:
    - **Canonical (`24 / 24`):** `humanoid` **`8,746.4 ± 545.6`** (`+209` vs `PMCC-U`), `dmc_humanoid_walk` **`332.8 ± 257.6` (`s0 = 631.2` all-time single-seed record, `2.7×` `PMCC-U`)**, `mw_drawer_open` **`4,821.4 ± 1.1` (`100.0%`)**, `mw_peg_insert` **`4,397.1 ± 219.1` (`93.8%` succ — ties `#1` succ%)**, `dmc_cartpole_sparse` **`751.6 ± 21.1` (`#1` AULC `565.3`)**, `hopper_delayed50` **`1,569.5 ± 272.0`**, `halfcheetah_latentphys` **`3,581.5 ± 253.7` (`3/3 > 3,325`, `2.1×` tighter std)**, `walker2d_posonly` **`3,532.6` (`s2 = 6,223.6`)**.
    - **External `2,000,000`-Step Modern Robotics (`8 / 8`):** `adroit_hand_door` **`3,279.8 ± 7.0` (`100.0%` success on both seeds, `#1` all-time AULC `2,788.8` [`3.85×` `PMCC-U`])**, `ms3_pick_cube` **`37.36 ± 1.79` (`90.6%` final / `93.8%` peak succ)**, `ms3_peg_insert_side` **`42.72 ± 0.21` (`+7.82` & `46×` tighter std than `PMCC-U`, `AULC 32.09`)**, `ms3_stack_cube` **`29.20 ± 0.82` (`+2.22` vs `SimBaV2-SAC`)**.
    - **Overall 12-Benchmark Verdict:** Lifts **12-benchmark aggregate normalized score from `85.29%` (`PMCC-Unified`) to `88.61%`** (`+10.93%` on `2M` external robotics) and raises the **12-benchmark worst-task floor from `28.6%` (`PMCC-Unified`) to `67.2%` (`#1` across all tested algorithms)** with zero manual horizon integers, zero `30k` timers, and zero auxiliary bloat heads.
