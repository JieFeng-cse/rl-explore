# Our Next Algorithm (`v4`) and Plan — In Plain Language

Date: 29 December 2026 · Code: `src/clean_rl/` (`v4_unified`, `v4_core_lambda`, `v4_td1_matched`)

## 1. Where we stand right now (after reading all new docs + testing the saved robots)

The clean rewrite (`v2_td1_fast_proj`) finally solved the project's biggest historical conflict: **one single recipe now opens the Door (3/3 runs, 96/96 on fresh trials) AND stacks the Cube (2/2 finished runs, 62/64 on fresh trials)**, while also solving sparse CartPole (`754`) and delayed Hopper (`1,600` final, `2,502` late average) once given enough critic updates.

Before changing any code, I ran direct experiments on the saved checkpoints from those 123 runs to find out **why** the remaining four weaknesses happen:

1. **Why Hopper learns to hop (`3,201`) and suddenly forgets in the last 25k steps (`379`):**
   - On 400 clean hopping states from the `275k` policy, the `300k` decision network (`actor`) jumped by a huge amount (`0.445` RMS action change).
   - Two bugs caused this jump:
     - Inside the 3-step physics imagination rollout, the model reconstructs fake sensor observations (`kin_decoder`) and feeds them into the policy, which was only ever trained on real sensor observations. Off the beaten path, it hallucinated slightly higher scores (`+0.4%`) for bad actions on 73% of states.
     - Turning on unit row-normalization (`proj_mode="unit"`) accidentally multiplied the residual layer (`fc2`) by **10×** at startup while turning off weight decay on biases and output heads, letting weights drift rapidly (`L2 drift = 17` in just 25k steps).
2. **Why Walker collapses late (`3,260 -> 230`), even though its final decision network scored `4,428` when paired with earlier sensor statistics:**
   - The evaluation robot uses a **slowly averaged** encoder and policy (`tau = 0.004–0.005`), **but an instantaneous, un-averaged sensor normalizer (`obs_rms`)**!
   - When Walker learns to run fast late in training and takes one violent high-speed fall, a single spike inflates the sensor standard deviation by `+44%` to `+62%` instantaneously, rescaling what the slow policy sees and making it trip immediately.
3. **Why Walker is still lower (`1,345` in `v2` vs `2,797` in `v3_lambda_unit` and `4,312` historically), and why Humanoid Walking waits 150,000+ steps before moving:**
   - On Walker, a single zero-noise action in the value target rewards "knife-edge" gaits that work with zero noise but fall as soon as collection noise is present, and 1-step updates pass credit back slowly. Short 3-to-5 step reward blending (`TD(lambda)`) plus scoring noisy neighbor actions values **stable gaits that survive bumps**—and unlike `Retrace` (which overshot Door's theoretical maximum of `2,000` up to `3,171`), convex `TD(lambda)` mathematically **cannot** overshoot the maximum possible return.
   - On Humanoid Walking (and early Humanoid Running), early scores are tiny (`~0.01`), so dividing the policy signal by a floor of `0.15` shrank the learning signal **15×**, while the world model and policy still only got **1 update every 8 steps** (only the critic got 4× updates).
4. **Why the humanoid grasps the Apple (`96%` of steps), moves it `25 cm`, and then stops `16 cm` short of the bowl (`3 cm` lift):**
   - I inspected the exact 3D coordinates and tested **six** exploration methods on the saved `1M`-step Apple robot (including standard smooth noise, held offsets added to the policy on a subset of joints, and noise injected inside the actor's hidden layer).
   - **All six additive methods moved the apple by less than `0.3 cm` (`0%` lifted above `8 cm`).**
   - Why? Because the robot has slid the apple along the table until it **hits the outside wall of the bowl** (`z = 0.75 m`). At that spot, the trained policy acts like a **stiff closed-loop spring**: whenever you *add* an offset to its output (`tanh(policy(state) + offset)`), as soon as the arm moves `3 mm`, `policy(new_state)` pushes back in the opposite direction and cancels your offset!
   - When I instead **temporarily turned off the policy's spring feedback on 1–6 randomly chosen joints** (holding a direct open-loop velocity command on those few joints for 16–24 steps, while the other 19–24 joints kept running the closed-loop policy to keep the fingers tightly gripping the apple), **apple lifts above `8 cm` jumped from `0.0%` to `14.8%` (up to `46 cm` high), distance to the bowl center dropped to `0.9 cm`, and the robot achieved `0.8%` full placement successes immediately with zero extra training!**

---

## 2. The `v4` Unified Algorithm Design — In Plain Words

One single algorithm, with **identical rules and hyperparameters on every task** and zero task-specific tricks:

### Part 1: Understanding the situation (16-step memory + pure-latent 3-step physics model)
- **Longer memory (`16` steps instead of `8`):** Three fast causal convolution layers read the last 15 sensor changes and actions (plus direct current sensor readings) so hidden speeds, body weight changes, and actuator delays are clear.
- **Pure-latent 3-step imagination (no fake reconstructed sensors):** An ensemble of **4** small physics models imagines 3 steps ahead entirely in the compact internal state, using a small detached policy mirror (`pi_lat`) and state-value mirror (`v_ctrl`) trained to match the current policy. Sensor reconstruction is kept **only** during model training to keep 3D object geometry sharp—never fed back into the policy during imagination.

### Part 2: Judging actions honestly (Tube-stable value target + intervention-cut short lookahead)
- **Score a small "tube" of 4 balanced policy actions instead of 1 knife-edge point:** When estimating what the next state is worth, average the value of **4 paired (plus/minus) actions** sampled around the policy (`+e1, -e1, +e2, -e2`). Plus and minus cancel out random noise on precise tasks (Door, StackCube), while risky cliff-edge gaits (Walker, Hopper) get penalized automatically.
- **Safe short multi-step credit (`TD(lambda)` that includes the very latest steps and cuts before big exploratory probes):**
  - Unlike the Wave 3 sequence sampler (which accidentally skipped the newest 48 steps per simulator), `v4` samples right up to the **newest step just collected**.
  - It blends a few real future rewards when the robot was acting close to its own policy, and **cuts immediately to 1-step (`c = 0`)** right before any open-loop exploratory probe—so a random exploratory swing that drops a cube or apple **never blames** the good grasp or placement that came before it.

### Part 3: Keeping skills once learned (Synchronized sensor stats + gentle policy anchor)
- **Slow sensor normalizer matched to the slow policy:** Sensor statistics clip extreme `>8σ` crash spikes after warmup and update a smooth moving-average copy at the **exact same rate (`tau = 0.005`)** as the target encoder and policy. The policy never gets blindsided by a sudden rescaling.
- **Fixed residual weight bounds + gentle anchor (`0.03`):** Fixes the `fc2` bound bug (`0.20` cap instead of `1.0`), lowers the small-reward scale floor to `0.02` so Humanoid Walking takes off early, and adds a tiny `0.03` penalty against huge single-update jumps away from the moving-average policy so Hopper cannot throw away a `3,200` gait for a `0.4%` value ripple.

### Part 4: Exploring new stages without polluting the deployed robot (Collection-only split)
The deployed policy is trained **100% on real task reward** (zero curiosity terms inside the actor loss). Exploration happens strictly by giving parallel collector workers three jobs:
- **25% Clean workers:** Follow the policy with tiny noise (`0.2×`) so the value network always sees true multi-step policy consequences.
- **50% Smooth exploration workers:** Use the proven smooth correlated noise (`1` to `16` step persistence).
- **25% "Go-Then-Explore" Open-Loop Subspace workers:** First follow the learned policy partway into the episode (to reach the handle or grasp the apple), then pick **1 to a few random joints** and hold a direct open-loop motion for `12–24` steps—Guided by a small state-novelty detector (`Stationary RND`) that prefers unvisited object states while the critic vetoes actions expected to drop the object—while all other joints stay in closed-loop control to hold the grip.

---

## 3. How we use Cards 1–4 (`GPUs 0, 1, 2, 3`) at `>40 GB` VRAM Each (Productively, Zero Dummy Memory)

Cards 5–6 (`GPUs 4, 5`) are left 100% untouched (occupied by another user). Every gigabyte on **Cards 1–4 (`GPUs 0–3`, 98 GB Blackwell each)** does real work:
1. **Pre-built Lifetime Window Cache in GPU HBM:** The entire trajectory replay buffer's 16-step causal windows are pre-materialized directly in fast GPU memory (`O(1)` contiguous reads, zero index re-slicing across `300k–2M` steps).
2. **Massive Parallel Sequence & Antithetic TensorCore Batches inside CUDAGraphs:** Each update evaluates `512` sequence chunks × `48` steps × `4` antithetic policy actions (**~100,000 state-action evaluations in one fused Blackwell TensorCore pass**) with wider 3-block networks (`768` control width, `512` world-model width, `4`-model ensemble, `201` value bins, `2,048` batch size) and faster updates for **all** modules (`world model`, `actor`, and `critic`).
3. **High-Concurrency Multi-Slot Packing across Cards 1–4:** Running multiple parallel CUDAGraph workers + GPU PhysX robotics simulators per card keeps **each of Cards 1–4 solidly above `45–70 GB` VRAM** and near `100%` compute utilization while running **controlled ablations and full `2M` robotics tasks in parallel**:
   - **Arm 1 (`v4_td1_matched`):** Exact same `v4` model, sampling, and retention fixes, with `lambda = 0` (1-step credit)—cleanly isolating what multi-step credit adds with zero sampling confound.
   - **Arm 2 (`v4_core_lambda`):** `v4` with short-trace `TD(lambda)`, tube-stable 4-sample target, and retention fixes (no open-loop frontier probes)—isolating credit + retention across Walker, Hopper, Humanoid, Door, and StackCube.
   - **Arm 3 (`v4_unified`):** The full unified algorithm adding the 25% Go-Then-Explore open-loop subspace frontier workers across **all** tasks (including `PlaceApple`, `Door`, `StackCube`, `Walker`, `Hopper`, `CartPole-Sparse`, `Humanoid-Walk`, `Humanoid`, `HalfCheetah`).
