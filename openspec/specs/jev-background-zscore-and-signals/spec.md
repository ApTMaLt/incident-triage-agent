# jev-background-zscore-and-signals Specification

## Purpose

Eliminates global threshold hubness bias with per-runbook background z-scores (`z_col`, `z_row`), exposes deterministic signature/code/Q&A features, enforces hard safety stops on unmatched config drift and upstream cascades, and provides a CPU ablation harness.

## Requirements

### Requirement: Per-runbook background z-scores with safe fallback
The system SHALL compute `z_row` (top-1 dense similarity relative to rank 2..K candidates) and `z_col` (top-1 dense similarity relative to optional per-runbook negative background `(mu_neg, sigma_neg)` stored in `JevModelArtifact.runbook_bg_stats`), falling back cleanly to `0.0` when statistics are missing or degenerate.

#### Scenario: Hub runbook receives lower z_col than clean runbook at equal cosine similarity
- **WHEN** `nginx_502.md` has background `(mu=0.58, sigma=0.08)` and `redis_wrongtype.md` has `(mu=0.30, sigma=0.06)` for a query with `cos=0.70`
- **THEN** `z_col` for `redis_wrongtype.md` is strictly higher than `z_col` for `nginx_502.md`

#### Scenario: Missing stats or tiny sigma fall back safely
- **WHEN** `runbook_bg_stats` is `None`, omits the top-1 source file, or has `sigma < 1e-3`
- **THEN** `compute_z_col()` returns `0.0` without raising an error

### Requirement: Deterministic auxiliary routing signals
The system SHALL extract `AuxRoutingSignals` containing `signature_match`, `exact_error_code_match`, `qa_question_score`, `has_unmatched_config_drift`, `cascade_upstream_detected`, and `l1_source_type` (`0=none/text`, `1=metrics_red`, `2=traces`, `3=multimodal`) without breaking legacy `8/11/12/15/16/3084d` model artifacts.

#### Scenario: StackOverflow-style question scores higher on qa_question_score than raw crash log
- **WHEN** `extract_guard_and_aux_signals()` evaluates `"How do I configure nginx proxy_read_timeout? Best practice?"` versus `"2026-12-01T10:00:00Z ERROR nginx 504 Gateway Time-out"`
- **THEN** the Q&A query receives a higher `qa_question_score` than the real incident log

#### Scenario: Legacy model artifacts keep exact feature dimensions
- **WHEN** `SREJevArbiter` loads an existing `8/11/12/15/16/3084d` JSON artifact lacking `runbook_bg_stats`
- **THEN** inference runs identically with zero dimension mismatch

### Requirement: Hard safety stops for unmatched config drift and upstream cascades
`SREJevArbiter` SHALL block `FAST_PATH` routing whenever `has_unmatched_config_drift >= 0.5` or `cascade_upstream_detected >= 0.5`, even when exemplar similarity or calibrated probability exceeds `tau_hi`.

#### Scenario: Unmatched config drift blocks FAST_PATH
- **WHEN** `has_unmatched_config_drift == 1.0` and exemplar similarity is `1.0`
- **THEN** `SREJevArbiter.route()` SHALL NOT return `FAST_PATH` and returns `SAFE_ABSTAIN` with `reason="config_drift_unmatched_blocked"`

#### Scenario: Upstream cascade blocks downstream FAST_PATH
- **WHEN** `cascade_upstream_detected == 1.0` and calibrated probability is `0.98`
- **THEN** `SREJevArbiter.route()` SHALL NOT return `FAST_PATH` and returns `SAFE_ABSTAIN` with `reason="cascade_upstream_blocked"`

### Requirement: Reproducible CPU ablation evaluation script
The repository SHALL include `scripts/eval_jev_cpu_upgrades.py` comparing baseline routing against `+z_col_z_row`, `+aux_signals`, and `+entity_norm` with exact Clopper-Pearson 95% upper FPR bounds on calibration/evaluation splits.

#### Scenario: Ablation script reports per-variant metrics and upper FPR bounds
- **WHEN** `scripts/eval_jev_cpu_upgrades.py` runs on precomputed or fixture datasets
- **THEN** it outputs recall, precision, wrong-runbook count, OOD FPR, and `fpr_upper_95` per ablation variant in JSON format
