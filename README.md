# Beyond Markov, 1-Step Bellman, and Policy Gradients: Precision-Weighted Multi-Horizon Causal Control (`PMCC`)

Empirical research repository (`1,390+` standardized multi-seed training, single-factor knockout, representation-anatomy, chaotic-clutter, and `2,000,000`-step `ManiSkill3` NVIDIA PhysX 5 / `28-DoF` `Adroit` external-robotics generalization runs across `8× NVIDIA RTX PRO 6000 Blackwell` GPUs).

![8-Task Diagnostic Learning Curves](figures/fig1_eight_task_learning_curves.png)

---

## Key Documents & Research Logs

| Document | Scope |
| :--- | :--- |
| **[`REPORT.md`](REPORT.md)** | Main synthesis report: 8-task × 3-seed master leaderboard, controlled single-factor knockouts, paradox analyses, representation proofs, and honest limitations. |
| **[`PMCC_DESIGN_DOC.md`](PMCC_DESIGN_DOC.md)** | Full mathematical & architectural specification of `PMCC` (`PMCC v1`, `PMCC-Stationary`, verified final 3-module **`PMCC-Unified` / `pmcc_u`**, and logged next-phase **`ICL-C3`**). |
| **[`DESIGN_EVOLUTION_AND_ABLATIONS.md`](DESIGN_EVOLUTION_AND_ABLATIONS.md)** | Complete Keep/Delete ledger and 11 controlled ablation studies (`1,330+` runs) from `PCHD` and `PACE-PFN` to `PMCC-Unified`. |
| **[`RESEARCH_LOG.md`](RESEARCH_LOG.md)** | Chronological experimental log across Rounds 1–8E, including negative results, forensic postmortems, and self-corrections. |
| **[`deep_research_rl_paradigms.md`](deep_research_rl_paradigms.md)** & **[`experimental_blueprint.md`](experimental_blueprint.md)** | Initial first-principles problem formulation and tamper-proof benchmark protocol. |

---

## Representation Information Anatomy & Geometry Visualizations

Directly probed on unseen held-out simulator episodes ([`src/eval/probe_representation_geometry.py`](src/eval/probe_representation_geometry.py), [`src/eval/deep_representation_forensics.py`](src/eval/deep_representation_forensics.py), [`results/representation_geometry_audit.json`](results/representation_geometry_audit.json), [`results/deep_representation_forensics.json`](results/deep_representation_forensics.json)):

![Empirical Anatomy of Learned Representations](figures/fig8_representation_information_anatomy.png)

![Visualizing Representation Geometry](figures/fig9_representation_geometry_manifolds.png)

---

## Zero-Tuning Out-of-Distribution Generalization to External Modern Robotics (`ManiSkill3` NVIDIA PhysX 5 & `28-DoF` `Adroit`, `2,000,000` Steps)

Evaluated with **zero hyperparameter tuning** (`PMCC-Unified` at `UTD = 0.125` = `250k` gradient updates vs. `SimBaV2-SAC` at `500k` gradient updates and GPU-parallel `PPO+GAE`, [`src/eval/external_robotics_2m_benchmark.py`](src/eval/external_robotics_2m_benchmark.py), [`results/external_robotics_2m_summary.json`](results/external_robotics_2m_summary.json)):

![External Modern Robotics 2M Generalization](figures/fig10_external_robotics_2m_generalization.png)

| External Task (`2,000,000` Steps) | `PPO+GAE` (`2M`) | `SimBaV2-SAC` (`2M`, `500k` Grad Steps) | **`PMCC-Unified` (`2M`, `250k` Grad Steps, 0-Tuning)** |
| :--- | :---: | :---: | :---: |
| **`ManiSkill3 PickCube-v1`** *(PhysX 5, `42D/7D` SE(3))* | `15.17` (**`0.0%` Succ**) | `27.01` (`34.4%` Succ) | **`37.68 ± 0.96` (`87.5%` Final / `96.9%` Peak Succ; `s1: 100%`)** |
| **`ManiSkill3 StackCube-v1`** *(PhysX 5 Multi-Stage Stack+Release)* | `16.26` (**`0.0%` Succ**) | `26.98` (**`0.0%` Succ**) | **`38.60 ± 3.24` (`53.1%` Succ; `s0: 93.8%` [`15/16`])** |
| **`ManiSkill3 PegInsertionSide-v1`** *(PhysX 5 `±3 mm` 6-DoF Mesh)* | `8.18` (`AULC 7.57`) | `19.84` (`AULC 8.54`) | **`34.90` (`s0: 44.64`, `#1` AULC `27.20` [`3.2×` SimBaV2])** |
| **`AdroitHandDoor`** *(`28-DoF`, PR #220 reward fix)* | **`2,666.6` (`96.9%` Succ)** | `1,476.0` (`46.9%`; `Pk 96.9%`, `#1` AULC) | `1,556.3` (`50.0%`; `s1 100%`, `s0 0%` — slowest discovery) |

---

## Canonical 8-Task × 3-Seed Master Highlight (`UTD = 0.125`, Zero Task-Specific Tuning)

All numbers are 3-seed per-seed 16-episode held-out `Final IQM ± Std` (and Meta-World `Success %`) evaluated via [`src/eval/protocol.py`](src/eval/protocol.py):

| Task (`Budget`, `(d_o, d_a)`) | `PPO+GAE` | `SimBaV2-SAC` *(ICML'25)* | `PACE-PFN` *(0-Bellman)* | `AMHC` *(8-Trunk)* | `PMCC v1` *(3-Module)* | **`PMCC-Unified` (`pmcc_u`, Final 3-Module)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`humanoid`** (`500k`, `348/17`) | `1,044.8 ± 416` | `4,148.5 ± 1,206` | `5,345.3 ± 2,112` | `7,286.2 ± 262` | `6,753.2 ± 414` | **`8,537.0 ± 684` (`#1` RECORD)** |
| **`dmc_humanoid_walk`** (`500k`, `67/21`) | `1.5 ± 0.2` | **`435.5 ± 40`** | `1.9 ± 0.1` | `2.5 ± 0.3` | `125.6 ± 173` | **`124.7 ± 173` (`50×` AMHC, `s2: 369`)** |
| **`mw_drawer_open`** (`300k`, `39/4`) | `2,628.7 ± 9` (`0%`) | `4,773.2 ± 45` (`100%`) | `3,933.3 ± 921` (`67%`) | `4,812.4 ± 3.7` (`100%`) | `4,100.0 ± 1,019` (`67%`) | **`4,816.7 ± 2.5` (`100%`, `#1` AULC)** |
| **`mw_peg_insert`** (`300k`, `39/4`) | `715.6 ± 246` (`6%`) | `970.3 ± 710` (`18.8%`) | `3,435.7 ± 65` (`71%`) | `4,576.2 ± 16.5` (`87.5%`) | `4,558.4 ± 71.1` (`87.5%`) | **`4,607.1 ± 23.7` (`93.8%`, `#1` RECORD)** |
| **`dmc_cartpole_sparse`** (`300k`, `5/1`) | `4.6 ± 6.5` | `0.0 ± 0.0` (`0/3`) | `494.5 ± 344` | `723.7 ± 25.7` | `523.3 ± 293.5` | **`756.3 ± 33.2` (`3/3 > 729`)** |
| **`hopper_delayed50`** (`300k`, `11/3`) | `438.2 ± 184` | `1,335.5 ± 1,163` | `921.5 ± 152` | `1,947.4 ± 884` | **`2,294.2 ± 1,172`** | **`1,616.6 ± 394` (`#1` AULC `1,392`, Pk `2,629`)** |
| **`walker2d_posonly`** (`300k`, `8/6`) | `821.7 ± 253` | `438.2 ± 47` | `2,084.0 ± 971` | `3,803.6 ± 1,738` | `4,900.1 ± 618` | **`5,253.7 ± 305` (`#1` RECORD, `12.0×` SimBaV2)** |
| **`halfcheetah_latentphys`** (`300k`, `17/6`) | `1,066.8 ± 309` | `476.5 ± 117` | `4,173.7 ± 522` | `4,034.5 ± 45.4` | `2,205.7 ± 1,280` | **`4,138.3 ± 544` (`+104` vs AMHC, `s2: 4,906`)** |

---

## Repository Structure

* `src/envs/suite.py` & `src/eval/protocol.py` — Immutable 8-task diagnostic suite and 16-episode held-out evaluation & IQM/CI aggregator.
* `src/paradigms/pmcc_unified.py` & `src/paradigms/run_pmcc_unified.py` — Final 3-module **`PMCC-Unified` (`pmcc_u`)** implementation (`UnifiedStationarySplitEncoder` `[32D c_sys, 64D z_mh]`, `PrecisionMultiHorizonCritic`, `LocallyLinearSimBaActor`) and audit runner.
* `src/paradigms/` — Full evolution of tested paradigms (`pchd_control.py`, `pchd_ablations.py`, `pace_pfn.py`, `ecc_decision.py`, `sifm_foundation.py`, `amhc_general.py`, `pmcc_control.py`, `pmcc_stationary.py`).
* `src/baselines/` — Standardized `ppo.py`, `simba_sac.py`, and ICML 2025 `simbav2_sac.py` baselines.
* `src/eval/` — Publication figure generators (`make_publication_figures.py`), representation geometry probes (`probe_representation_geometry.py`, `deep_representation_forensics.py`), and external modern robotics benchmark (`external_robotics_generalization.py` on `ManiSkill3` PhysX 5 + `28-DoF` `Adroit`).
* `results/` & `figures/` — Standardized JSON curves/audits across all runs and publication figures `fig1`–`fig9+`.
