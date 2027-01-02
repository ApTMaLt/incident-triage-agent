# Design

## Context

See `proposal.md` for motivation and scope. On `v4.3.0` (`d4e2767`):
- `src/jev/exemplar_memory.py` already supports multi-worker SQLite WAL (`.db`/`.sqlite`) and legacy JSON with `embedding_model`/`embedding_dim` metadata locks, `version`-based sync across workers, and FIFO cap `max_exemplars=5000`.
- `src/api/routes/runbooks.py` already implements `GET /api/v1/runbooks/drafts` and `POST /api/v1/runbooks/drafts/{filename}/promote` with path-traversal protection and `verify_api_key`.
- `src/agent/fast_path.py` already has `_record_shadow_decision()` guarded by `_SHADOW_LOG_LOCK`, currently invoked only when `jev_shadow_mode=True`.
- `src/jev/arbiter.py` enforces `embedding_model` and `requires_onnx` locks for `3084d` (`full_q_no_rr`) artifacts, and supports JSON-only atomic swap via `SREJevTrainer.save_artifact_atomic()`.
- `scripts/eval_instack_benchmark.py` currently hardcodes `svc_hint = str(ep.get("root_service") or "")`.

## Goals / Non-Goals

**Goals:**
- Make the existing 1-shot feedback -> `ExemplarMemory` -> `FAST_JEV` loop work end-to-end across Web UI, Telegram bot, and REST API with zero silent drops or suffix mismatches.
- Give operators safe defaults (`0.90`), visibility, deletion, optional TTL expiration, and draft promotion in `/ui`.
- Eliminate blind confirmation bias on live `FAST_PATH` via low-overhead probabilistic audit logging.
- Restore a single reproducible `3084d` (`full_q_no_rr`) retraining script with dual-gate Shadow Swap validation on `main`.
- Expose honest non-oracle `in_stack_v1` metrics alongside the oracle upper bound.

**Non-Goals:**
- Changing embedding models, feature dimensions (`3084d` remains unchanged), or training LoRA/cross-encoder weights.
- Introducing new external dependencies (reuse `sqlite3`, `numpy`, `scikit-learn`, `fastapi`, standard library).
- Changing `normalize_line()` in `LogTemplateMiner` (deferred to `jev-cpu-recall-upgrades`).

## Decisions

### 1. Shared `normalize_runbook_source()` helper
- **Decision**: Define `normalize_runbook_source(raw: str | None) -> str` in `src/jev/exemplar_memory.py` that strips trailing bracketed annotations (`\s*\[[^\]]*\].*$`) and returns `Path(cleaned).name` only when it looks like a filename (e.g., non-empty basename without path separators). Call it in `feedback.py`, `ExemplarMemory.add()`, and `SREJevArbiter._check_exemplar_memory()`.
- **Rationale**: Single source of truth prevents future drift between API ingestion, storage, and lookup; handles both Russian `[Раздел: ...]` and English `[Section: ...]` or `[+ Remediation]` suffixes.
- **Alternative considered**: Strip only in `ui.html` — rejected because API callers, Telegram bot, and tests would still hit the bug.

### 2. Backward-compatible `ExemplarMemory` schema & TTL
- **Decision**: Keep existing SQLite columns untouched and add `list_records(limit, offset, include_expired=False)` and `delete(exemplar_id) -> bool`. Filter expired rows by parsing ISO-8601 `timestamp` against `datetime.now(timezone.utc) - timedelta(days=ttl_days)` when `ttl_days > 0` during sync/lookup/list (no destructive auto-delete during read, keeping `max_exemplars` FIFO as-is). Add an optional `origin` field via idempotent `ALTER TABLE` (default `'human_feedback'`) only when absent, or reuse the existing `source` column so schema migration stays minimal. **Decision**: Reuse existing `source` column (`human_feedback`, etc.) and skip schema changes in this wave — zero migration risk on existing `exemplar_memory.db` files. Reserve `origin`/`confirmations` schema evolution for the Teacher-expansion change.
- **Rationale**: Minimizes blast radius and guarantees 100% compatibility with existing `exemplar_memory.db` and legacy JSON files.

### 3. Live `FAST_PATH` audit sampling via `_record_shadow_decision()`
- **Decision**: Extend `_record_shadow_decision()` with `audit_sample: bool = False` (included in JSONL output) and call it in `run_fast_path()` when `jev_shadow_mode` is `False`, `decision.route == "FAST_PATH"`, and `random.random() < settings_obj.jev_audit_sample_rate`.
- **Rationale**: Reuses the existing lock, secret sanitizer, and SHA-256 query digest; zero extra latency on non-sampled requests; default `0.05` (5%) keeps log volume small while surfacing silent regressions.
- **Alternative considered**: Always log all `FAST_PATH` requests — rejected as unnecessarily noisy at alert-storm volume when `shadow_decisions.jsonl` is meant for reviewable audits.

### 4. Dual-gate `scripts/retrain_jev_3084.py`
- **Decision**: Add a standalone CLI script under `scripts/retrain_jev_3084.py` that:
  - Loads precomputed or embedder-generated `full_q_no_rr` (`3084d`) datasets for `--train`, `--cal`, `--anchor`, and optional `--feedback-jsonl` (only entries with valid clean `runbook_source` or `helpful=False` negative label).
  - Trains `StandardScaler + LogisticRegression(alpha=1/C, class_weight="balanced")` with OOF Platt scaling (reusing `select_conformal_thresholds()` / `clopper_pearson_upper_95()` from `src/jev/trainer.py`).
  - Evaluates BOTH gates before writing `--out`:
    1. Local calibration split: `cal_fpr <= max_cal_fpr` and `cal_mismatch_fast == 0`.
    2. Frozen global anchor split: `anchor_fpr <= max_anchor_fpr`, `anchor_wrb == 0`, and `anchor_mismatch_fast == 0`.
  - Sets `pair_mode="full_q_no_rr"`, `embedding_model`, `embedding_dim`, and `requires_onnx` (when ONNX flags/paths are used) and persists atomically via `SREJevTrainer.save_artifact_atomic()`.
- **Rationale**: Prevents the `in_stack_v1` retrain collapse (`tau=0.35`, `6 wrb`) while keeping the weekly retrain loop described in `README.md` reproducible on `main`.

### 5. Non-oracle `eval_instack_benchmark.py`
- **Decision**: Add `--service-source {auto,none,oracle}` defaulting to `auto`. In `auto` mode, derive `svc_hint` strictly from episode telemetry/log outputs (e.g., `telemetry_delta.root_service` / `localize_from_telemetry` or `ServiceDetector` on `raw_log` — never `ep["root_service"]`). In `none` mode, pass `""`. In `oracle` mode, preserve the prior `ep["root_service"]` behavior for upper-bound comparison only.
- **Rationale**: Preserves exact reproducibility of historical oracle numbers when explicitly requested, while making the default run honest end-to-end.

## Risks / Trade-offs

- [Raising `JEV_EXEMPLAR_SIM_THRESHOLD` from `0.80` to `0.90` lowers 1-shot recall on shifted paraphrases] -> Mitigation: Intentional safety trade-off (FPR <= 1%); follow-up change `jev-cpu-recall-upgrades` will lift recall via `normalize_for_exemplar()` without weakening the threshold.
- [Missing external training/anchor datasets in gitignored `data/external/`] -> Mitigation: `retrain_jev_3084.py` fails clearly with explicit missing-file errors and supports synthetic/tiny fixture JSONLs for CI tests.
- [SQLite concurrent delete while worker reads] -> Mitigation: Wrap `DELETE` in `BEGIN IMMEDIATE` + increment `exemplar_meta.version` so sibling workers reload cleanly on next `_init_sqlite_and_sync()`.
- [Telegram bot restart clears in-memory LRU cache] -> Mitigation: Keep existing graceful alert message unchanged; caching `runbook_source` adds one short string per message ID.

## Migration Plan

1. Deploy code; existing `exemplar_memory.db` and `router_model.json` require zero manual migration.
2. Operators currently relying on `JEV_EXEMPLAR_SIM_THRESHOLD=0.80` can set it explicitly in `.env`; default moves to `0.90`.
3. Optionally set `JEV_EXEMPLAR_TTL_DAYS` (default `0` = disabled) and `JEV_AUDIT_SAMPLE_RATE` (default `0.05`).
4. Rollback is a clean code revert because no destructive DB schema changes are introduced.
