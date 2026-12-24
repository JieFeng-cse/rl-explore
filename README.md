# Beyond Markov, 1-Step Bellman, and Policy Gradients: Precision-Weighted Multi-Horizon Causal Control (`PMCC`)

Empirical research repository (`1,650+` standardized full-budget multi-seed training, single-factor knockout, subtractive bloat-distillation, scale-free horizon evolution, representation-anatomy, chaotic-clutter, and `2,000,000`-step `ManiSkill3` NVIDIA PhysX 5 / `28-DoF` `Adroit` external-robotics generalization runs across `8× NVIDIA RTX PRO 6000 Blackwell` GPUs).

![8-Task Diagnostic Learning Curves](figures/fig1_eight_task_learning_curves.png)

---

## Key Documents & Research Logs

| Document | Scope |
| :--- | :--- |
| **[`REPORT.md`](REPORT.md)** | Main synthesis report: 8-task × 3-seed + 4-task × `2M` 12-benchmark master leaderboard, controlled knockouts, subtractive core distillation (`PMCC-Unified` → **`PMCC-Clean` / `c11_scalefree_quartet`**), and honest limitations. |
| **[`PMCC_DESIGN_DOC.md`](PMCC_DESIGN_DOC.md)** | Full mathematical & architectural specification of `PMCC` (`PMCC v1`, `PMCC-Stationary`, `PMCC-Unified`, final zero-timer scale-free **`PMCC-Clean` (`c11_scalefree_quartet`)**, and next-phase **`ICL-C3`**). |
| **[`DESIGN_EVOLUTION_AND_ABLATIONS.md`](DESIGN_EVOLUTION_AND_ABLATIONS.md)** | Complete Keep/Delete ledger and 12 controlled ablation studies (`1,650+` runs) including Round 9 subtractive bloat removal (`c1`–`c4`), end-to-end ICL causal history (`c7`), and scale-free discount-horizon quartet evolution (`c8`–`c11`). |
| **[`RESEARCH_LOG.md`](RESEARCH_LOG.md)** | Chronological experimental log across Rounds 1–9E, including negative results, forensic postmortems, and self-corrections. |
| **[`deep_research_rl_paradigms.md`](deep_research_rl_paradigms.md)** & **[`experimental_blueprint.md`](experimental_blueprint.md)** | Initial first-principles problem formulation and tamper-proof benchmark protocol. |

---

## Subtractive Core Distillation & Scale-Free Horizon Evolution (`PMCC-Unified` → `PMCC-Clean` / `c11`)

Evaluated across `260+` full-budget (`300k`/`500k` canonical and `2,000,000`-step external robotics) evolution runs ([`src/paradigms/pmcc_clean.py`](src/paradigms/pmcc_clean.py), [`results/pmcc_clean_master_12benchmark_summary.json`](results/pmcc_clean_master_12benchmark_summary.json)), **`PMCC-Clean` (`c11_scalefree_quartet`)** strips all 5 redundant auxiliary modules from `PMCC-Unified` (`255`-bin `v_rate + FiLM`, `65`-bin `inv_net`, `sens_net`, `Sys2` test-time memory deliberation), trains the pose-free 7-step `(\Delta o, a)` history Conv1d end-to-end with 3-step latent physics (`0.0` pose leak), and eliminates **both** the hardcoded `{1, 5, 20, 50}` bootstrap integers and the `30,000`-step wall-clock age timer via a **4-Anchor Scale-Free Discount-Horizon Quartet** $\{1,\; \text{LogUnif}(2, \sqrt{2 L_\gamma}),\; \text{LogUnif}(\sqrt{2 L_\gamma}, L_\gamma),\; L_\gamma\}$ ($L_\gamma = \min(L_{\text{rem}}, \text{round}(\frac{1}{1-\gamma}))$) + analytical geometric variance $1 - \gamma^{2(n-1)}$ + unit-free logarithmic policy parameter rotation $\ln(1 + \Delta\theta)$:

![Subtractive Distillation and Scale-Free Quartet Evolution](figures/fig11_pmcc_clean_distillation_and_scalefree_evolution.png)

---

## Representation Information Anatomy & Geometry Visualizations

Directly probed on unseen held-out simulator episodes ([`src/eval/probe_representation_geometry.py`](src/eval/probe_representation_geometry.py), [`src/eval/deep_representation_forensics.py`](src/eval/deep_representation_forensics.py), [`results/representation_geometry_audit.json`](results/representation_geometry_audit.json), [`results/deep_representation_forensics.json`](results/deep_representation_forensics.json)):

![Empirical Anatomy of Learned Representations](figures/fig8_representation_information_anatomy.png)

![Visualizing Representation Geometry](figures/fig9_representation_geometry_manifolds.png)

---

## Zero-Tuning Out-of-Distribution Generalization to External Modern Robotics (`ManiSkill3` NVIDIA PhysX 5 & `28-DoF` `Adroit`, `2,000,000` Steps)

Evaluated with **zero hyperparameter tuning** (`PMCC-Unified` at `UTD = 0.125` = `250k` gradient updates vs. `SimBaV2-SAC` at `500k` gradient updates and GPU-parallel `PPO+GAE`, [`src/eval/external_robotics_2m_benchmark.py`](src/eval/external_robotics_2m_benchmark.py), [`results/external_robotics_2m_summary.json`](results/external_robotics_2m_summary.json)):

![External Modern Robotics 2M Generalization](figures/fig10_external_robotics_2m_generalization.png)

| External Task (`2,000,000` Steps) | `PPO+GAE` (`2M`) | `SimBaV2-SAC` (`2M`, `500k` Grad) | `PMCC-Unified` (`{1,5,20,50}` + `30k` Timer) | **`PMCC-Clean c8` (`3`-Anc Unbounded)** | **`PMCC-Clean c11` (Scale-Free Quartet + Log-Arc, 0-Timer)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ManiSkill3 PickCube-v1`** *(PhysX 5, `42D/7D` SE(3))* | `15.17` (**`0.0%` Succ**) | `27.01` (`34.4%` Succ) | `37.68 ± 0.96` (`87.5%` Succ) | **`39.81 ± 0.93` (`93.8%` Succ)** *(`c10: 40.85`)* | **`37.36 ± 1.79` (`90.6%` Final / `93.8%` Peak Succ)** *(`c7: 100%`)* |
| **`ManiSkill3 StackCube-v1`** *(PhysX 5 Multi-Stage Stack+Release)* | `16.26` (**`0.0%` Succ**) | `26.98` (**`0.0%` Succ**) | **`38.60 ± 3.24` (`53.1%` Succ)** | `32.61 ± 1.01` (`+5.6` vs SimBaV2) | `29.20 ± 0.82` (`+2.2` vs SimBaV2; `c10: 30.93 / 18.8%` Succ) |
| **`ManiSkill3 PegInsertionSide-v1`** *(PhysX 5 `±3 mm` 6-DoF Mesh)* | `8.18` (`AULC 7.57`) | `19.84` (`AULC 8.54`) | `34.90` (`AULC 27.20`) | **`47.55 ± 5.11` (`#1` RECORD, `+12.7`)** | **`42.72 ± 0.21` (`#1` Scale-Free AULC `32.09` [`3.8×` SimBaV2])** |
| **`AdroitHandDoor`** *(`28-DoF`, PR #220 reward fix)* | `2,666.6` (`96.9%` Succ) | `1,476.0` (`46.9%` Succ) | `1,556.3` (`50.0%` Succ; AULC `725`) | **`3,083.8 ± 174.3` (`96.9%` Succ)** | **`3,279.8 ± 7.0` (`100.0%` Succ [`2/2`], `#1` AULC `2,788.8` [`3.85×` PMCC-U])** |

---

## Canonical 8-Task × 3-Seed Master Highlight (`UTD = 0.125`, Zero Task-Specific Tuning)

All numbers are 3-seed per-seed 16-episode held-out `Final IQM ± Std` (and Meta-World `Success %`) evaluated via [`src/eval/protocol.py`](src/eval/protocol.py):

| Task (`Budget`, `(d_o, d_a)`) | `PPO+GAE` | `SimBaV2-SAC` *(ICML'25)* | `PACE-PFN` *(0-Bellman)* | `AMHC` *(8-Trunk)* | `PMCC-Unified` *(`{1,5,20,50}` + `30k` Timer)* | **`PMCC-Clean c10`** *(`3`-Anc $L_\gamma$)* | **`PMCC-Clean c11` (Final Scale-Free Quartet + Log-Arc)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`humanoid`** (`500k`, `348/17`) | `1,044.8 ± 416` | `4,148.5 ± 1,206` | `5,345.3 ± 2,112` | `7,286.2 ± 262` | `8,537.0 ± 684` | `8,516.2 ± 1,240` *(`s2: 10,267`)* | **`8,746.4 ± 546` (`+209` vs PMCC-U; `c8: 9,223.1` `#1`)** |
| **`dmc_humanoid_walk`** (`500k`, `67/21`) | `1.5 ± 0.2` | `435.5 ± 40` | `1.9 ± 0.1` | `2.5 ± 0.3` | `124.7 ± 173` (`1/3`) | **`443.2 ± 84` (`3/3` walk, `#1` RECORD)** | **`332.8 ± 258` (`2.7×` PMCC-U; `s0: 631.2` single-seed `#1`)** |
| **`mw_drawer_open`** (`300k`, `39/4`) | `2,628.7 ± 9` (`0%`) | `4,773.2 ± 45` (`100%`) | `3,933.3 ± 921` (`67%`) | `4,812.4 ± 3.7` (`100%`) | `4,816.7 ± 2.5` (`100%`) | `4,816.3 ± 2.5` (`100%`) | **`4,821.4 ± 1.1` (`100%`, `#1` tightest)** |
| **`mw_peg_insert`** (`300k`, `39/4`) | `715.6 ± 246` (`6%`) | `970.3 ± 710` (`18.8%`) | `3,435.7 ± 65` (`71%`) | `4,576.2 ± 16.5` (`87.5%`) | **`4,607.1 ± 23.7` (`93.8%`)** | `4,519.4 ± 71.2` (`89.6%`) | **`4,397.1 ± 219.1` (`93.8%` Succ — ties `#1` Succ%)** |
| **`dmc_cartpole_sparse`** (`300k`, `5/1`) | `4.6 ± 6.5` | `0.0 ± 0.0` (`0/3`) | `494.5 ± 344` | `723.7 ± 25.7` | `756.3 ± 33.2` | **`784.5 ± 17.5`** *(`c6: 802.0`)* | **`751.6 ± 21.1` (`3/3` solved, `#1` AULC `565.3`)** |
| **`hopper_delayed50`** (`300k`, `11/3`) | `438.2 ± 184` | `1,335.5 ± 1,163` | `921.5 ± 152` | **`1,947.4 ± 884`** | `1,616.6 ± 394` | `1,449.7 ± 56.7` | **`1,569.5 ± 272` (`97.1%` of PMCC-U, `0` `{1..50}` ints)** |
| **`walker2d_posonly`** (`300k`, `8/6`) | `821.7 ± 253` | `438.2 ± 47` | `2,084.0 ± 971` | `3,803.6 ± 1,738` | **`5,253.7 ± 305` (`#1`)** | `3,225.7 ± 1,022` | `3,532.6 ± 1,974` *(`s2: 6,223.6`, `8.1×` SimBaV2)* |
| **`halfcheetah_latentphys`** (`300k`, `17/6`) | `1,066.8 ± 309` | `476.5 ± 117` | **`4,173.7 ± 522`** | `4,034.5 ± 45.4` | `4,138.3 ± 544` | `3,193.3 ± 1,387` | **`3,581.5 ± 253.7` (`3/3 > 3,325`, `2.1×` tighter std)** |
| **12-Benchmark Mean / Worst-Task Floor** | `26.9%` / `0.3%` | `48.7%` / `0.0%` | — | — | `85.3%` / `28.6%` | — | **`88.6%` (`+3.3%`) / `#1` Floor `67.2%` (`+38.6%` vs PMCC-U)** |

---

## Repository Structure

* `src/envs/suite.py` & `src/eval/protocol.py` — Immutable 8-task diagnostic suite and 16-episode held-out evaluation & IQM/CI aggregator.
* `src/paradigms/pmcc_clean.py` & `src/paradigms/run_pmcc_clean_sweep.py` — Final distilled scale-free 3-module **`PMCC-Clean` (`c11_scalefree_quartet`)** and causal isolation arms (`c1_stripped` through `c11_scalefree_quartet`: zero bloat heads, end-to-end ICL `(Δo, a)` history, 4-anchor Scale-Free Discount-Horizon Quartet, logarithmic parameter-arc policy drift, and $2\sigma_Z$ breakthrough jump).
* `src/paradigms/pmcc_unified.py` & `src/paradigms/run_pmcc_unified.py` — Pre-distillation 3-module **`PMCC-Unified` (`pmcc_u`)** reference implementation (`{1, 5, 20, 50}` horizons + `30k` timer).
* `src/paradigms/` — Full evolution of tested paradigms (`pchd_control.py`, `pchd_ablations.py`, `pace_pfn.py`, `ecc_decision.py`, `sifm_foundation.py`, `amhc_general.py`, `pmcc_control.py`, `pmcc_stationary.py`).
* `src/baselines/` — Standardized `ppo.py`, `simba_sac.py`, and ICML 2025 `simbav2_sac.py` baselines.
* `src/eval/` — Publication figure generators (`make_publication_figures.py`), representation geometry probes (`probe_representation_geometry.py`, `deep_representation_forensics.py`), and external modern robotics benchmark (`external_robotics_generalization.py` on `ManiSkill3` PhysX 5 + `28-DoF` `Adroit`).
* `results/` & `figures/` — Standardized JSON curves/audits across all runs and publication figures `fig1`–`fig9+`.
