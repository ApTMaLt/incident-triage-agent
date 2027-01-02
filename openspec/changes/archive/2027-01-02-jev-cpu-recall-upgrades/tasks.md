# Tasks

## 1. Entity-Safe Exemplar Normalization

- [x] 1.1 Create `src/jev/exemplar_normalizer.py` implementing `normalize_for_exemplar()` (mask timestamps, UUIDs, IPv4:port, hex, trace/req IDs, K8s pod hash suffixes, HTTP endpoint paths, and quoted dynamic identifiers while preserving HTTP/exit/SQLSTATE/error codes, exception classes, `snake_case` config params, and filesystem paths) without modifying `LogTemplateMiner.normalize_line()`; verify with unit tests in `tests/test_exemplar_normalizer.py` covering both invariance on shifted entities and preservation of sibling codes (`502` vs `504`, `137`, `55P03`, `40P01`, `E11000`, `2006`, `lock_timeout` vs `statement_timeout`).
- [x] 1.2 Add `jev_exemplar_normalize_entities: bool = True` to `src/core/config.py` and `.env.example`, and apply `normalize_for_exemplar()` identically inside `src/api/routes/feedback.py` and `src/agent/fast_path.py` when enabled; verify with a unit test confirming write and lookup pass identical normalized text to the embedder.

## 2. Per-Runbook Background z-Scores & Auxiliary Signals

- [x] 2.1 Add optional `runbook_bg_stats: dict[str, list[float]] | None = None` and `tau_assist: float | None = None` fields to `JevModelArtifact` in `src/jev/arbiter.py` (omitted when `None`); verify backward-compatible JSON round-trip in `tests/test_jev_cpu_upgrades.py`.
- [x] 2.2 Implement `AuxRoutingSignals`, `compute_z_row()`, `compute_z_col()`, and `extract_guard_and_aux_signals()` in `src/jev/features.py` (reusing `match_distinctive_signature()`, exact error code overlap, Q&A-question heuristics, `has_unmatched_config_drift`, `cascade_upstream_detected`, and `l1_source_type`); verify with unit tests covering hubness ordering (`redis_wrongtype` vs `nginx_502`), missing/degenerate `sigma` fallback, and Q&A vs crash log scoring.
- [x] 2.3 Enforce hard safety stops in `SREJevArbiter._score_sync()` for `has_unmatched_config_drift >= 0.5` (`reason="config_drift_unmatched_blocked"`) and `cascade_upstream_detected >= 0.5` (`reason="cascade_upstream_blocked"`) before `ExemplarMemory` and parametric `FAST_PATH`, wiring the flags from `src/agent/fast_path.py`; verify with unit tests confirming `FAST_PATH` is blocked even at `sim=1.0` or `p=0.98`.

## 3. Risk-Tiered `FAST_ASSIST` Routing & Escalation UX

- [x] 3.1 Add `ExecutionRoute.FAST_ASSIST = "FAST_ASSIST"` and optional `force_slow_path: bool = False` on `AnalyzeRequest` in `src/schemas/incident.py`, plus `jev_assist_enabled: bool = False` and `jev_assist_threshold: float = 0.55` in `src/core/config.py` and `.env.example`; verify schema defaults via unit tests.
- [x] 3.2 Add `FAST_ASSIST` decision logic and `SREJevArbiter.build_fast_assist_report()` (filtering `fix_commands` and `evaluated_commands` strictly to `RiskLevel.SAFE_READONLY`, clearing `dangerous_commands`) in `src/jev/arbiter.py`, handle `FAST_ASSIST` in `src/agent/fast_path.py`, and honor `force_slow_path` in `src/agent/orchestrator.py` and `src/api/routes/incident.py`; verify with unit/API tests covering enabled/disabled flags, readonly-only filtering, and `force_slow_path=true` bypassing `run_fast_path()`.
- [x] 3.3 Update `src/api/static/ui.html` to render `FAST_ASSIST` with an advisory badge and a **"Run Deep LLM Triage"** button (`force_slow_path: true`), and update `src/bot/formatters.py` to label `FAST_ASSIST` as preliminary read-only guidance; verify with assertions in `tests/test_reranker_and_ui.py` and `tests/test_bot.py`.

## 4. CPU Ablation Harness

- [x] 4.1 Create `scripts/eval_jev_cpu_upgrades.py` comparing baseline routing against `+z_col_z_row`, `+aux_signals`, and `+entity_norm` with exact Clopper-Pearson 95% upper FPR bounds and JSON output; verify with a synthetic fixture unit test in `tests/test_jev_cpu_upgrades.py`.

## 5. Verification

- [x] 5.1 Run `pytest` on all touched and new tests, `ruff check` on all modified/created Python files, and `openspec validate jev-cpu-recall-upgrades --strict`, confirming zero failures or warnings.

## Workflow follow-up

- Run `/openspec-apply-change` for `jev-cpu-recall-upgrades` in `incident_triage_agent_v4` when ready to implement.
- Archive `jev-cpu-recall-upgrades` after verification and proceed to `jev-stage15-and-lora-v3` if desired.
