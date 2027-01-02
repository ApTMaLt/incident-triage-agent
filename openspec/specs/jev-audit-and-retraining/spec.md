# jev-audit-and-retraining Specification

## Purpose

Adds blind-spot monitoring for live `FAST_PATH` routing, provides a reproducible `3084d` (`full_q_no_rr`) dual-gate retraining workflow on `main`, and removes oracle `root_service` leakage from default `in_stack_v1` evaluation.

## Requirements

### Requirement: Probabilistic live FAST_PATH audit sampling
When `jev_shadow_mode` is disabled and a request routes to `FAST_PATH`, the system SHALL log a sanitized decision record with `audit_sample: true` to `jev_shadow_log_path` at probability `JEV_AUDIT_SAMPLE_RATE` (default `0.05`).

#### Scenario: Sampled FAST_PATH writes sanitized audit record
- **WHEN** `jev_shadow_mode=False`, `JEV_AUDIT_SAMPLE_RATE=1.0`, and routing returns `FAST_PATH`
- **THEN** a sanitized JSONL entry containing `audit_sample: true` and `would_route: "FAST_PATH"` is appended to `jev_shadow_log_path` without altering the returned `FAST_JEV` report

#### Scenario: Zero sample rate disables live audit logging
- **WHEN** `jev_shadow_mode=False` and `JEV_AUDIT_SAMPLE_RATE=0.0`
- **THEN** no live `FAST_PATH` audit entries are written to `jev_shadow_log_path`

#### Scenario: Audit logging failure never breaks triage
- **WHEN** writing to `jev_shadow_log_path` raises an I/O error
- **THEN** the triage request still returns the valid `FAST_JEV` response without failing

### Requirement: Reproducible 3084d dual-gate retraining script
The repository SHALL include `scripts/retrain_jev_3084.py` to train `full_q_no_rr` (`3084d`) JSON router artifacts with optional `--with-feedback` replay and dual-gate validation on both a local calibration split and a frozen global anchor set.

#### Scenario: Dual gate rejects candidate failing global anchor checks
- **WHEN** a retrained `3084d` candidate passes the local calibration FPR bound but produces a wrong-runbook (`wrb > 0`), `service_mismatch_fast > 0`, or exceeds `max_anchor_fpr` on the global anchor split
- **THEN** the script exits non-zero (or reports `swapped: false`), leaves the target model file unchanged, and reports which gate failed

#### Scenario: Dual gate accepts safe candidate and preserves encoder locks
- **WHEN** a retrained `3084d` candidate passes both local calibration and frozen global anchor gates
- **THEN** the script writes the JSON artifact atomically with `pair_mode="full_q_no_rr"`, `embedding_model`, `embedding_dim`, `tau_hi`, `tau_lo`, `cal_fpr_upper_95`, and `requires_onnx` metadata

### Requirement: Non-oracle default service localization in in_stack_v1 evaluation
`scripts/eval_instack_benchmark.py` SHALL default to non-oracle service hints (`--service-source auto`) derived strictly from runtime localization rather than ground-truth `ep["root_service"]`, while preserving `--service-source oracle` solely as an explicit upper-bound diagnostic.

#### Scenario: Default evaluation does not read ground-truth root_service as input hint
- **WHEN** `scripts/eval_instack_benchmark.py` runs with default flags (or `--service-source auto`)
- **THEN** candidate promotion, retrieval feature extraction, and strict signature matching receive only runtime-localized service hints and the JSON report records `"service_source": "auto"`

#### Scenario: None and oracle modes remain selectable explicitly
- **WHEN** the script is invoked with `--service-source none` or `--service-source oracle`
- **THEN** it uses empty hints or ground-truth `ep["root_service"]` respectively and records the exact mode in the output report
