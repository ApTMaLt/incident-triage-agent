# Tasks

## 1. Safe Config Defaults & Source Normalization

- [x] 1.1 Add `normalize_runbook_source()` in `src/jev/exemplar_memory.py` (strip bracketed section/annotation suffixes like `[Раздел: ...]` / `[+ ...]` and return clean basename) and apply it in `ExemplarMemory.add()`, `SREJevArbiter._check_exemplar_memory()`, and `src/api/routes/feedback.py`; verify with unit tests in `tests/test_exemplar_memory.py` covering formatted Russian/English suffixes and clean basenames.
- [x] 1.2 Raise default `jev_exemplar_sim_threshold` from `0.80` to `0.90` in `src/core/config.py` and `.env.example`, and add `jev_exemplar_ttl_days: int = 0` and `jev_audit_sample_rate: float = 0.05` (with `[0.0, 1.0]` / `>= 0` validation); verify via config unit tests in `tests/test_exemplar_memory.py`.

## 2. End-to-End 1-Shot Feedback Wiring (UI, Bot, API)

- [x] 2.1 Update `src/api/static/ui.html` to save `runbook_source` inside `lastAnalyzeContext` and send it in `sendFeedback()`; verify with a UI HTML assertion test in `tests/test_reranker_and_ui.py` (or `tests/test_api.py`).
- [x] 2.2 Update `IncidentApiClient.submit_feedback()` in `src/bot/api_client.py` and `IncidentBotService` / `handle_positive_feedback()` in `src/bot/handlers/incident.py` to cache and forward `runbook_source`; verify with bot unit tests in `tests/test_bot.py` confirming `runbook_source` is sent on positive feedback.
- [x] 2.3 Add an end-to-end test in `tests/test_closed_loop_ci.py` (or `tests/test_exemplar_memory.py`) running `/api/v1/analyze` -> positive `/api/v1/feedback` with formatted `runbook_source` -> repeat `/api/v1/analyze` and asserting the second call routes to `FAST_JEV` with `exemplar_memory_match`.

## 3. Exemplar Lifecycle, CRUD API & Ops Dashboard Panels

- [x] 3.1 Implement optional `ttl_days` expiration filtering (non-destructive on read), `list_records(limit, offset, include_expired=False)`, and atomic `delete(exemplar_id) -> bool` (SQLite WAL `BEGIN IMMEDIATE` + `version` bump, plus JSON atomic replace) in `src/jev/exemplar_memory.py`; verify with unit tests in `tests/test_exemplar_memory.py` covering SQLite + JSON modes, TTL expiry, and cross-connection reload.
- [x] 3.2 Add `exemplar_count` (default `0`) to `JevStatusResponse` in `src/schemas/feedback.py`, populate it in `GET /api/v1/jev/status`, and add authenticated `GET /api/v1/jev/exemplars` (no raw embeddings) and `DELETE /api/v1/jev/exemplars/{exemplar_id}` (`404` if missing, `401` if unauthenticated when `API_KEY` set) in `src/api/routes/feedback.py`; verify with API tests in `tests/test_api.py`.
- [x] 3.3 Add minimal Exemplar Memory table (with Delete button) and Draft Runbooks table (with Promote button calling existing `GET /api/v1/runbooks/drafts` and `POST /api/v1/runbooks/drafts/{filename}/promote`) in `src/api/static/ui.html`; verify via HTML/endpoint checks in `tests/test_reranker_and_ui.py` and existing draft promote tests.

## 4. Live FAST_PATH Audit Sampling

- [x] 4.1 Extend `_record_shadow_decision()` in `src/agent/fast_path.py` with `audit_sample: bool = False`, and call it probabilistically when `jev_shadow_mode=False`, `decision.route == "FAST_PATH"`, and `random.random() < settings_obj.jev_audit_sample_rate` (best-effort, never breaks triage); verify with unit tests covering `rate=1.0`, `rate=0.0`, and I/O error resilience.

## 5. Reproducible 3084d Dual-Gate Retrain Script

- [x] 5.1 Create `scripts/retrain_jev_3084.py` supporting `full_q_no_rr` (`3084d`) training with `--with-feedback` replay, conformal threshold selection (`select_conformal_thresholds`), `embedding_model`/`embedding_dim`/`requires_onnx` metadata locks, and dual-gate Shadow Swap (local chronological cal + frozen global anchor checks for `fpr`, `wrb == 0`, `service_mismatch_fast == 0`); verify with unit tests using synthetic temp fixtures covering both gate-pass atomic save and gate-fail rejection leaving the target model untouched.

## 6. Non-Oracle `in_stack_v1` Evaluation

- [x] 6.1 Update `scripts/eval_instack_benchmark.py` to add `--service-source {auto,none,oracle}` defaulting to `auto` (using runtime telemetry/log localization instead of `ep["root_service"]`, recording `"service_source"` in output JSON); verify with a unit test confirming `auto` never reads `ep["root_service"]` as a hint while `none` and `oracle` behave as specified.

## 7. Integration Verification

- [x] 7.1 Run `pytest` on all touched test suites and `ruff check` on all modified/created Python files, verifying zero new failures or lint warnings, and run `openspec validate jev-closed-loop-fixes --strict`.

## Workflow follow-up

- Run `/openspec-apply-change` in `incident_triage_agent_v4` to implement the tasks when ready.
- Archive the change with `/openspec-archive-change` after review and verification.
