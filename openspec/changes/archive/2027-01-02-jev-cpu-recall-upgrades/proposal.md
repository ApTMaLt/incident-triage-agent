# Proposal

## Why

With the closed-loop plumbing fixes from `jev-closed-loop-fixes` archived, the next largest recall gains achievable purely on CPU (no GPU retraining, no new heavy neural models) are blocked by four structural bottlenecks:
1. Shifted entity tokens (`ghost_role_tr0` vs `ghost_role_te3`, `/billing` vs `/checkout`, pod hashes, trace IDs) push repeat-incident cosine similarities below the safe `0.90` `ExemplarMemory` threshold, while the existing `LogTemplateMiner._NUM_RE` would erase critical HTTP/exit/error codes (`413`, `502`, `504`, `137`).
2. A single global `tau_hi` forces noisy hub runbooks (`nginx_502`, `postgresql_*`, `docker_*`) to throttle clean runbooks (`redis_wrongtype`, `vault_sealed`, `nginx_413`).
3. `SRE-Jev` currently does not see deterministic signals the system already computes (`signature_matcher`, exact HTTP/error code overlap, SO-question vs incident heuristics, `has_unmatched_config_drift`, `cascade_upstream_detected`, and `l1_source_type`).
4. Binary `FAST_PATH` vs `SLOW_PATH` applies the same strict FPR ceiling to harmless read-only diagnostics as to mutating remediation commands, leaving gray-zone incidents (`0.55 <= p < tau_hi`) waiting on slow LLM inference.

## What Changes

- **Entity-safe exemplar normalization (`normalize_for_exemplar()`)**:
  - Introduce a dedicated `normalize_for_exemplar()` helper applied identically during `POST /api/v1/feedback` ingestion and `run_fast_path()` lookup (gated by `JEV_EXEMPLAR_NORMALIZE_ENTITIES`, default `true`), without modifying `LogTemplateMiner.normalize_line()`.
  - Mask volatile timestamps, UUIDs, IPv4:port, hex values, trace/request IDs, K8s pod hash suffixes, quoted dynamic identifiers/roles, and HTTP endpoint paths while strictly preserving HTTP status codes, exit codes, SQLSTATE/error codes, exception classes, and `snake_case` config parameters.
- **Per-runbook background z-scores (`z_col`, `z_row`) & richer CPU signals**:
  - Add optional `runbook_bg_stats` (`{source_file: [mu_neg, sigma_neg]}`) metadata to `JevModelArtifact` to compute `z_col` (column/hubness correction) and `z_row` (query candidate distinctiveness over top-2..10).
  - Add deterministic signal extractors reusing `match_distinctive_signature()`, exact error/HTTP code overlap, Q&A-question heuristics (`?`, `how to`, `best practice`, `difference between` lacking incident cues), and three explicit telemetry/guardrail flags: `has_unmatched_config_drift` (hard stop on `FAST_PATH`), `cascade_upstream_detected` (hard stop on downstream `FAST_PATH`), and `l1_source_type` (`0=none/text`, `1=metrics_red`, `2=traces`, `3=multimodal`).
  - Keep full backward compatibility for existing `8/11/12/15/16/3084d` JSON artifacts and add an ablation harness `scripts/eval_jev_cpu_upgrades.py`.
- **Risk-tiered `FAST_ASSIST` routing**:
  - Add `ExecutionRoute.FAST_ASSIST = "FAST_ASSIST"` and optional `force_slow_path: bool = False` on `AnalyzeRequest`.
  - Gate behind `JEV_ASSIST_ENABLED` (default `false` for safe rollout) and `JEV_ASSIST_THRESHOLD` (default `0.55`, or artifact `tau_assist`).
  - In the gray zone (`tau_assist <= p < tau_hi`) with zero hard-guard blocks, return an instant (<0.1 s, 0 LLM tokens) `IncidentReport` containing the probable runbook and **strictly `SAFE_READONLY`** diagnostic commands (dropping `NEEDS_APPROVAL` and `DESTRUCTIVE_BLOCKED` from `fix_commands`).
  - Render `FAST_ASSIST` with a distinct advisory badge and a one-click **"Run Deep LLM Triage"** action (`force_slow_path: true`) in `/ui` and clear preliminary guidance in Telegram.

**Out of scope for this change** (reserved for `jev-stage15-and-lora-v3`):
- Stage-1.5 INT8 cross-encoder verifier for the gray zone.
- Teacher-LLM exemplar cluster/negative-moat expansion.
- GPU LoRA v3 training (OOD-tail hinge loss, symptom-only/MaxSim indexing).

## Capabilities

### New Capabilities
- `exemplar-entity-normalization`: Dedicated `normalize_for_exemplar()` masking volatile entities/paths/pod hashes while preserving HTTP/exit/SQLSTATE/error codes and config parameters, applied identically on exemplar write and lookup.
- `jev-background-zscore-and-signals`: Per-runbook `z_col`/`z_row` hubness normalization, deterministic signature/error-code/Q&A features, hard safety stops for unmatched `config_drift` and upstream cascades, `l1_source_type`, and CPU ablation harness.
- `jev-risk-tiered-fast-assist`: Gray-zone `FAST_ASSIST` route emitting probable runbook + strictly `SAFE_READONLY` commands with `force_slow_path` escalation in API, `/ui`, and Telegram.

### Modified Capabilities
<!-- None: all additions extend behavior cleanly via new opt-in capabilities without breaking existing jev-exemplar-lifecycle or jev-audit-and-retraining requirements. -->

## Impact

- **Core / Schemas**: `src/core/config.py`, `.env.example`, `src/schemas/incident.py`, `src/jev/exemplar_memory.py`, `src/jev/features.py`, `src/jev/arbiter.py`, `src/agent/fast_path.py`, `src/agent/orchestrator.py`
- **API / Clients**: `src/api/routes/feedback.py`, `src/api/routes/incident.py`, `src/api/static/ui.html`, `src/bot/formatters.py`
- **Evaluation**: `scripts/eval_jev_cpu_upgrades.py` (new)
- **Tests**: New unit/integration/ablation tests covering code-preserving entity normalization, `z_col`/`z_row`, hard drift/cascade guards, `FAST_ASSIST` readonly-only filtering, and `force_slow_path`.
- **Backward compatibility**: All existing JSON/SQLite artifacts remain loadable; `JEV_ASSIST_ENABLED` defaults to `false`; `LogTemplateMiner.normalize_line()` behavior is untouched.
