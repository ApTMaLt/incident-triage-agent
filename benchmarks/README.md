# Benchmarks & Frozen Evaluation Results

All benchmark artifacts, frozen held-out episode suites, and evaluation JSON reports live under `benchmarks/results/` (kept cleanly separated from runtime code in `src/` and catalog/model state in `data/`).

| Group | Files | Report |
|---|---|---|
| **Frozen chaos episodes** | `unseen_v2_episodes.jsonl`, `unseen_v3_episodes.jsonl`, `unseen_v4_episodes.jsonl` | [../docs/INCIDENT_FACTORY_REPORT.md](../docs/INCIDENT_FACTORY_REPORT.md) |
| **RCAEval external benchmarks (`RE1–RE3`)** | `rcaeval_*.json`, `rcaeval_wave5_holdout_summary.json` | [../docs/RCAEVAL_BENCHMARK.md](../docs/RCAEVAL_BENCHMARK.md) |
| **Live L4 sandbox (3-track)** | `l4_sandbox_results.json`, `l4_sandbox_glm53_results.json`, `l4_sandbox_wave6b_results.json` | [../docs/INCIDENT_FACTORY_REPORT.md](../docs/INCIDENT_FACTORY_REPORT.md) |
| **Cost-Cascade & live distillation** | `cost_cascade_*.json`, `live_distillation_*.json` | [../docs/COST_CASCADE_REPORT.md](../docs/COST_CASCADE_REPORT.md), [../docs/LIVE_DISTILLATION_REPORT.md](../docs/LIVE_DISTILLATION_REPORT.md) |
| **Auto-calibration (`A+B`, `n=986`)** | `unified_calibration_report.json` | [../docs/PROJECT_SUMMARY.md](../docs/PROJECT_SUMMARY.md) |
| **Hard paraphrase & 4-mode (Wave 7)** | `hard_paraphrase_{dev,holdout}.jsonl`, `step3_teacher_hard*.json`, `two_stage_*.json` | [../docs/PROJECT_SUMMARY.md](../docs/PROJECT_SUMMARY.md) |

> Raw downloaded datasets (`data/external/`) and local runtime state (`data/state.db`, `data/jev_models/exemplar_memory.db`) remain gitignored.
