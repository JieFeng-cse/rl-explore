# Documentation archive

Historical design notes, audits, and reports from earlier phases of the repository, preserved intact and superseded by the active documents in [`doc/`](../) and the root [`README.md`](../../README.md).

## CleanRL versions 1 to 9 (`clean_rl_v1_to_v9/`)

Design reviews, checkpoint audits, and iteration plans leading up to frozen version 10 (`v10_unified`) and the technical review ([`doc/2026-12-29_robot_learning_technical_review.pdf`](../2026-12-29_robot_learning_technical_review.pdf)).

| Path | Content |
|---|---|
| [`clean_rl_v1_to_v9/2026-12-29_FRAMEWORK_DEADLOCK_AUDIT_AND_BLUEPRINT.md`](clean_rl_v1_to_v9/2026-12-29_FRAMEWORK_DEADLOCK_AUDIT_AND_BLUEPRINT.md) | Root-cause audit of pre-CleanRL trade-offs and architectural blueprint |
| [`clean_rl_v1_to_v9/2026-12-29_one_step_learner_design.md`](clean_rl_v1_to_v9/2026-12-29_one_step_learner_design.md) | Initial design note for one unified continuous-control learner |
| [`clean_rl_v1_to_v9/2026-12-29_FIRST_PRINCIPLES_ARCHITECTURE_RETHINK.md`](clean_rl_v1_to_v9/2026-12-29_FIRST_PRINCIPLES_ARCHITECTURE_RETHINK.md) | First-principles architecture rethink and full-project audit |
| [`clean_rl_v1_to_v9/2026-12-29_GENERAL_INTERACTION_LEARNER.md`](clean_rl_v1_to_v9/2026-12-29_GENERAL_INTERACTION_LEARNER.md) | Synthesis of the initial 29 December reviews and CleanRL research plan |
| [`clean_rl_v1_to_v9/2026-12-29_review_of_all_results_and_proposed_design.md`](clean_rl_v1_to_v9/2026-12-29_review_of_all_results_and_proposed_design.md) | Review of 2,962 prior runs, diagnostic tests, and proposed CleanRL design |
| [`clean_rl_v1_to_v9/2026-12-29_review_tests/`](clean_rl_v1_to_v9/2026-12-29_review_tests/) | Diagnostic scripts and aggregated run table supporting the 29 December review |
| [`clean_rl_v1_to_v9/2026-12-29_review_of_clean_rl_results_and_next_steps.md`](clean_rl_v1_to_v9/2026-12-29_review_of_clean_rl_results_and_next_steps.md) | Review of `src/clean_rl` waves 1 to 3 (123 finished runs) and next changes |
| [`clean_rl_v1_to_v9/2026-12-29_clean_rl_audit/`](clean_rl_v1_to_v9/2026-12-29_clean_rl_audit/) | Independent checkpoint evaluation scripts, data tables, and [`README.md`](clean_rl_v1_to_v9/2026-12-29_clean_rl_audit/README.md) |
| [`clean_rl_v1_to_v9/2026-12-29_clean_rl_diagnosis_and_design.md`](clean_rl_v1_to_v9/2026-12-29_clean_rl_diagnosis_and_design.md) | Diagnosis of early CleanRL runs and development roadmap |
| [`clean_rl_v1_to_v9/2026-12-29_clean_rl_progress_in_plain_language.md`](clean_rl_v1_to_v9/2026-12-29_clean_rl_progress_in_plain_language.md) | Plain-language summary of early CleanRL progress and remaining retention faults |
| [`clean_rl_v1_to_v9/2026-12-29_v4_plain_language_design_and_plan.md`](clean_rl_v1_to_v9/2026-12-29_v4_plain_language_design_and_plan.md) | Plain-language design and experiment plan for version 4 (`v4_unified`) |
| [`clean_rl_v1_to_v9/2026-12-29_v7_gae_literature_panel_and_design.md`](clean_rl_v1_to_v9/2026-12-29_v7_gae_literature_panel_and_design.md) | Value-estimation literature audit and unified GAE design for version 7 (`v7_gae_unified`) |
| [`clean_rl_v1_to_v9/2026-12-29_v8_optimizer_panel_and_schedule_free_design.md`](clean_rl_v1_to_v9/2026-12-29_v8_optimizer_panel_and_schedule_free_design.md) | Checkpoint autopsy and non-stationary schedule-free `LaPropW` design for version 8 |
| [`clean_rl_v1_to_v9/2026-12-30_v8_full_menu_report_plain_language_optimizer_and_v9_blueprint.md`](clean_rl_v1_to_v9/2026-12-30_v8_full_menu_report_plain_language_optimizer_and_v9_blueprint.md) | Version 8 19-task scorecard, plain-language optimizer guide, and version 9 blueprint |
| [`clean_rl_v1_to_v9/2026-12-30_v9_literature_panel_and_audited_design.md`](clean_rl_v1_to_v9/2026-12-30_v9_literature_panel_and_audited_design.md) | Fresh-eyes checkpoint audit, literature synthesis, and version 9 design |

## Earlier work before CleanRL (`pre_clean_rl/`)

Documents from the pre-29 December 2026 phase exploring precision-weighted multi-horizon causal control (`PMCC`) in `src/paradigms/`.

| Path | Content |
|---|---|
| [`pre_clean_rl/deep_research_rl_paradigms.md`](pre_clean_rl/deep_research_rl_paradigms.md) | Initial paradigm survey on learning from interaction beyond Markov, 1-step Bellman, and policy gradients |
| [`pre_clean_rl/experimental_blueprint.md`](pre_clean_rl/experimental_blueprint.md) | Initial mathematical formulation and 8-GPU experimental blueprint |
| [`pre_clean_rl/PMCC_DESIGN_DOC.md`](pre_clean_rl/PMCC_DESIGN_DOC.md) | Architecture and design specification for `PMCC` (`src/paradigms/`) |
| [`pre_clean_rl/DESIGN_EVOLUTION_AND_ABLATIONS.md`](pre_clean_rl/DESIGN_EVOLUTION_AND_ABLATIONS.md) | Design evolution ledger and controlled ablation tables for `PMCC` |
| [`pre_clean_rl/RESEARCH_LOG.md`](pre_clean_rl/RESEARCH_LOG.md) | Chronological experiment and discovery log for the `PMCC` track |
| [`pre_clean_rl/REPORT.md`](pre_clean_rl/REPORT.md) | Empirical study report across the `PMCC` benchmark and ablation sweeps |
| [`pre_clean_rl/EXPLORATION_EXPLOITATION_AND_HORIZON_AVERAGING.md`](pre_clean_rl/EXPLORATION_EXPLOITATION_AND_HORIZON_AVERAGING.md) | Analysis of exploration, multi-horizon averaging, and off-policy trade-offs |
| [`pre_clean_rl/SYSTEMATIC_SUMMARY_AND_DESIGN_REVIEW.md`](pre_clean_rl/SYSTEMATIC_SUMMARY_AND_DESIGN_REVIEW.md) | Summary 14-benchmark ledger and systematic review of all work before CleanRL |
