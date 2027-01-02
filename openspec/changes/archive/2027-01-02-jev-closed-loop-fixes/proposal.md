# Proposal

## Why

In `v4.3.0` (`d4e2767`), the advertised "1-shot continual learning after the first operator approval" loop is silently broken in production wiring: positive feedback from both Web UI and Telegram drops `runbook_source`, formatted runbook suffixes (`[Раздел: ...]`) prevent `ExemplarMemory` matches from ever equaling `top_source`, the default `JEV_EXEMPLAR_SIM_THRESHOLD=0.80` exceeds safe FPR bounds on Qwen3-0.6B-Q, operators cannot inspect/delete bad exemplars or promote drafts from `/ui`, there is no reproducible `3084d` (`full_q_no_rr`) retrain script on `main`, live `FAST_PATH` decisions have zero audit sampling, and `in_stack_v1` evaluation leaks oracle `root_service` hints. Fixing these P0 correctness, safety, and reproducibility gaps establishes a trustworthy closed loop before running any further ML recall experiments.

## What Changes

- **Fix 1-shot feedback wiring end-to-end**:
  - Add a shared `normalize_runbook_source()` helper that strips section/annotation suffixes (such as `[Раздел: ...]` / `[+ ...]`) and extracts the clean `.md` basename.
  - Apply `normalize_runbook_source()` in `POST /api/v1/feedback`, `ExemplarMemory.add()`, and `SREJevArbiter._check_exemplar_memory()` so stored and compared filenames always match.
  - Store `runbook_source` in `ui.html` (`lastAnalyzeContext`) and pass it from `sendFeedback()` on operator feedback.
  - Cache `runbook_source` alongside `(raw_log, service_name)` in `IncidentBotService` and pass it through `IncidentApiClient.submit_feedback()` in Telegram handler `handle_positive_feedback()`.
  - Add an end-to-end regression test verifying `/api/v1/analyze -> positive /api/v1/feedback -> repeat /api/v1/analyze` routes to `FAST_JEV` via `exemplar_memory_match`.
- **Tighten safe default threshold**:
  - Raise default `JEV_EXEMPLAR_SIM_THRESHOLD` from `0.80` to `0.90` in `src/core/config.py` and `.env.example`.
- **Add Exemplar Memory lifecycle management and UI controls**:
  - Add optional `ttl_days` expiration filtering (default disabled or configurable via `JEV_EXEMPLAR_TTL_DAYS`) and `origin` / `confirmations` metadata with backward-compatible SQLite WAL schema migration and JSON persistence.
  - Add API endpoints protected by `verify_api_key`: `GET /api/v1/jev/exemplars` (paginated listing without raw embedding blobs) and `DELETE /api/v1/jev/exemplars/{exemplar_id}` (atomic removal + SQLite version bump).
  - Add minimal operator panels in `src/api/static/ui.html` to (a) inspect/delete `ExemplarMemory` entries and (b) review/promote draft runbooks via the existing `GET /api/v1/runbooks/drafts` and `POST /api/v1/runbooks/drafts/{filename}/promote` endpoints.
  - Add `exemplar_count` (backward-compatible default `0`) to `JevStatusResponse`.
- **Add live `FAST_PATH` random audit sampling**:
  - Add `JEV_AUDIT_SAMPLE_RATE` (default `0.05`, range `[0.0, 1.0]`) to `Settings` and `.env.example`.
  - When `jev_shadow_mode=False` and `decision.route == "FAST_PATH"`, probabilistically log the decision to `jev_shadow_log_path` via `_record_shadow_decision()` with `audit_sample: true` (best-effort, never breaks triage).
- **Restore reproducible `3084d` (`full_q_no_rr`) retrain script on `main`**:
  - Add `scripts/retrain_jev_3084.py` supporting `--with-feedback` and dual-gate Shadow Swap validation: local chronological calibration split (`FPR <= max_cal_fpr`) AND frozen global anchor set (`FPR <= max_anchor_fpr`, `wrb == 0`, `service_mismatch_fast == 0`), refusing to overwrite `router_model.json` if either gate fails.
  - Preserve `embedding_model` and `requires_onnx` safety locks on saved artifacts.
- **Remove oracle L1 leakage from `in_stack_v1` evaluation**:
  - Update `scripts/eval_instack_benchmark.py` with a non-oracle default (`--service-source auto`, deriving `svc_hint` from actual telemetry/log localization instead of `ep["root_service"]`) while keeping `--service-source oracle` only as an explicit upper-bound diagnostic.

**Out of scope for this change** (planned as follow-up changes `jev-cpu-recall-upgrades` and `jev-stage15-and-lora-v3`):
- `normalize_for_exemplar()` volatile-token normalization preserving HTTP/error/exit codes.
- Per-runbook `z_col` / `z_row` background normalization and additional SRE-Jev signals (`signature_matcher`, `has_unmatched_config_drift`, `cascade_upstream_detected`, SO-vs-log heuristics).
- 3-tier `FAST_PATH` / `FAST_ASSIST` / `SLOW_PATH` routing.
- Stage-1.5 INT8 cross-encoder, Teacher-LLM exemplar expansion, and LoRA v3 GPU training.

## Capabilities

### New Capabilities
- `jev-exemplar-lifecycle`: Clean runbook-source normalization, end-to-end UI/bot feedback wiring into `ExemplarMemory`, safe `0.90` similarity threshold default, TTL expiration, authenticated `GET/DELETE /api/v1/jev/exemplars` API, and minimal `/ui` panels for exemplar management and draft-runbook promotion.
- `jev-audit-and-retraining`: Random live `FAST_PATH` audit sampling in `shadow_decisions.jsonl`, reproducible `3084d` (`full_q_no_rr`) router retraining with `--with-feedback` and dual-gate Shadow Swap, and non-oracle L1 mode in `eval_instack_benchmark.py`.

### Modified Capabilities
<!-- Empty: this freshly cloned v4.3.0 repository does not yet contain openspec/specs/. -->

## Impact

- **Backend API & Schemas**: `src/api/routes/feedback.py`, `src/schemas/feedback.py`, `src/core/config.py`, `.env.example`
- **SRE-Jev Core**: `src/jev/exemplar_memory.py`, `src/jev/arbiter.py`, `src/agent/fast_path.py`
- **Clients / UI**: `src/api/static/ui.html`, `src/bot/api_client.py`, `src/bot/handlers/incident.py`
- **Scripts**: `scripts/retrain_jev_3084.py` (new), `scripts/eval_instack_benchmark.py`
- **Tests**: New and updated unit/integration tests covering feedback wiring, suffix stripping, exemplar CRUD/TTL, audit sampling, dual-gate retraining, and non-oracle eval flag handling.
- **No breaking API changes**: New fields (`exemplar_count`, `runbook_source`, `audit_sample`, `JEV_EXEMPLAR_TTL_DAYS`, `JEV_AUDIT_SAMPLE_RATE`) are optional or safely defaulted. Existing SQLite `exemplar_memory.db` and legacy JSON files migrate cleanly.
