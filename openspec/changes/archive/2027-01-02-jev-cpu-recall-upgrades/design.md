# Design

## Context

See `proposal.md` for motivation and scope. On `v4.3.0` (after `jev-closed-loop-fixes`):
- `src/mining/log_template_miner.py` uses `_NUM_RE = r"\b\d{2,}\b"` which erases HTTP codes (`413`, `502`, `504`), exit codes (`137`), and numeric error codes (`2006`, `1698`), and leaves dynamic identifiers/paths/pod hashes untouched.
- `src/agent/fast_path.py` already receives `env_context`, `probe_facts`, `telemetry_grounded`, and `matches` (top-5 for v4/pair models).
- `src/agent/signature_matcher.py` already implements `match_distinctive_signature()` and `_ERROR_CODE_RE` / `_CONFIG_PARAM_RE`.
- `src/agent/command_guardrail.py` classifies every extracted command into `SAFE_READONLY`, `NEEDS_APPROVAL`, or `DESTRUCTIVE_BLOCKED`.
- `src/jev/arbiter.py` loads JSON-only `JevModelArtifact` with `feature_dim` dispatch for `8/11/12/15/16` and `pair_mode` (`pair_no_rr`, `full_q_no_rr`, `full_q_rr`).

## Goals / Non-Goals

**Goals:**
- Raise 1-shot `ExemplarMemory` recall on entity/format-shifted repeats at the safe `0.90` threshold without collapsing sibling errors.
- Prevent false `FAST_PATH` routing on unmatched `config_drift` and downstream cascade symptoms via explicit hard guards.
- Enable measurable CPU ablation of `z_col`/`z_row` + extra deterministic signals before retraining production weights.
- Deliver instant, safe gray-zone triage (`FAST_ASSIST`) with zero mutating commands and one-click LLM escalation.

**Non-Goals:**
- Changing `LogTemplateMiner.normalize_line()` (used for offline Kaggle log clustering).
- Mutating active `router_model_v9_lora.json` weights automatically without passing the dual-gate retrain script.
- Adding cross-encoder models, Teacher LLM expansion calls, or GPU training dependencies.

## Decisions

### 1. Dedicated `normalize_for_exemplar()` with strict error-code preservation
- **Decision**: Add `src/jev/exemplar_normalizer.py` exporting `normalize_for_exemplar(text: str) -> str`. Order of operations:
  1. Replace ISO/syslog timestamps -> `<TS>`, UUIDs -> `<UUID>`, IPv4(:port) -> `<IP>`, hex `0x...` -> `<HEX>`.
  2. Replace key-value volatile IDs (`trace_id=...`, `request_id=...`, `req_id=...`, `span_id=...`, `correlation_id=...`, `pid=...`) -> `<ID>`.
  3. Replace K8s pod hash suffixes (e.g. `payments-api-7d9f8c6b4-x9k2m` -> `payments-api-<POD>`).
  4. Replace HTTP endpoint paths only in URL/HTTP contexts (`GET /billing/v2`, `path=/checkout`, `endpoint="/orders"`) -> `<PATH>`, leaving filesystem paths (`/etc/nginx`, `/var/lib/postgresql`) intact.
  5. Replace quoted dynamic identifiers and suffixed synthetic role/table tokens (e.g. `role "ghost_role_tr0"`, `user 'tenant_42'`) -> `<ID>` **unless** the token matches a known `snake_case` config parameter or error token.
  6. Never run bare `\b\d{2,}\b` replacement; only mask numbers prefixed by latency/size/duration units (`1234ms`, `45s`, `8192 bytes`) or explicit counters, preserving HTTP (`400–599`), exit (`137`, `139`, `143`), SQLSTATE (`40P01`, `55P03`, `25P02`), and error codes (`E11000`, `2006`, `1698`, `Code: 241`).
- **Rationale**: Keeps `LogTemplateMiner` untouched while raising repeat-alert cosine similarity across entity shifts without conflating `502` vs `504` or `lock_timeout` vs `statement_timeout`.
- **Alternative considered**: Modifying `LogTemplateMiner.normalize_line()` directly — rejected because it would change offline template clustering outputs and risk breaking `test_log_to_runbook_miner.py`.

### 2. Optional `runbook_bg_stats` and backward-compatible extended signals
- **Decision**:
  - Add optional `runbook_bg_stats: dict[str, list[float]] | None = None` (`{source_file: [mu_neg, sigma_neg]}`) and `tau_assist: float | None = None` fields to `JevModelArtifact` (omitted from `to_dict()` when `None`).
  - Add `compute_z_row(top1_sim, other_sims)` (with `sigma` floor `1e-3` and safe `0.0` fallback when fewer than 2 candidates exist) and `compute_z_col(top1_sim, source_file, bg_stats)` in `src/jev/features.py`.
  - Add `extract_guard_and_aux_signals(...)` returning a typed dataclass `AuxRoutingSignals`:
    - `z_row`, `z_col`
    - `signature_match` (`0.0`/`1.0` from `match_distinctive_signature`)
    - `exact_error_code_match` (`0.0`/`1.0` shared code between query and top-1 runbook)
    - `qa_question_score` (`[0.0, 1.0]` combining `?`, `how to`, `best practice`, `difference between` minus incident cues like timestamp/level/error code)
    - `has_unmatched_config_drift` (`0.0`/`1.0`)
    - `cascade_upstream_detected` (`0.0`/`1.0`)
    - `l1_source_type` (`0` none/text, `1` metrics_red, `2` traces, `3` multimodal)
  - Keep existing `8/11/12/15/16/3084d` artifact vectors **unchanged**. Hard guards (`has_unmatched_config_drift >= 0.5` or `cascade_upstream_detected >= 0.5`) run directly inside `SREJevArbiter._score_sync()` before `ExemplarMemory` and before parametric `FAST_PATH`.
  - New `scripts/eval_jev_cpu_upgrades.py` evaluates ablations (`base`, `+z_col_z_row`, `+aux_signals`, `+entity_norm`) with Clopper-Pearson 95% upper FPR bounds.
- **Rationale**: Zero breaking changes to `router_model_v9_lora.json`; hard safety stops protect production immediately even before a new vector layout is trained.

### 3. `FAST_ASSIST` safety filtering & escalation UX
- **Decision**:
  - Add `ExecutionRoute.FAST_ASSIST = "FAST_ASSIST"`.
  - Add `jev_assist_enabled: bool = False` and `jev_assist_threshold: float = Field(default=0.55, ge=0.0, le=1.0)` in `Settings`.
  - When `jev_assist_enabled=True`, no hard guard fired, and `tau_assist <= confidence < tau_hi`, `SREJevArbiter` returns `RouteDecision(route="FAST_ASSIST", ...)`.
  - `SREJevArbiter.build_fast_assist_report()` calls `build_fast_path_report()` and then strictly filters `fix_commands` and `evaluated_commands` down to `item.risk_level == RiskLevel.SAFE_READONLY`, clears `dangerous_commands`, prefixes `root_cause` with preliminary-match wording, sets `execution_route=ExecutionRoute.FAST_ASSIST`, and appends an agent step noting deep LLM analysis is available.
  - Add `force_slow_path: bool = False` to `AnalyzeRequest`; when `True`, `AgentOrchestrator.analyze_incident()` skips `run_fast_path()` entirely so the `/ui` **"Run Deep LLM Triage"** button always runs the full LLM path.
- **Rationale**: Captures gray-zone value at <0.1 s latency with zero risk of auto-suggesting mutating commands on uncertain matches.

## Risks / Trade-offs

- [Over-aggressive entity normalization could mask a real distinguishing token] -> Mitigation: Unit tests assert exact preservation of `413/502/504`, `137`, `40P01/55P03/25P02`, `E11000`, `2006/1698`, `Code: 241`, `lock_timeout`, `statement_timeout`, and `idle_in_transaction_session_timeout`.
- [Existing unnormalized exemplars in `exemplar_memory.db` won't match normalized embeddings identically] -> Mitigation: Feature is opt-in/configurable via `JEV_EXEMPLAR_NORMALIZE_ENTITIES`; operators switching on can re-verify or prune stale rows via the new `/ui` Exemplar Memory panel.
- [A runbook with zero `SAFE_READONLY` commands in `FAST_ASSIST` returns empty `fix_commands`] -> Mitigation: Expected and safer than emitting `NEEDS_APPROVAL` commands; report still includes probable `runbook_source`, `remediation_steps` summary, and deep LLM escalation CTA.
- [`z_col` noise when a runbook has very few calibration negatives] -> Mitigation: Fallback to `z_col = 0.0` when `sigma < 1e-3` or stats are missing for a runbook.

## Migration Plan

1. Deploy with `JEV_ASSIST_ENABLED=false` (default), `JEV_EXEMPLAR_NORMALIZE_ENTITIES=true` (or benchmarked first in `eval_jev_cpu_upgrades.py`).
2. Run `scripts/eval_jev_cpu_upgrades.py` to verify Clopper-Pearson 95% upper FPR bounds on `SO_608_clean` and `in_stack_v1` (non-oracle `auto`).
3. Enable `JEV_ASSIST_ENABLED=true` once verified on shadow/staging logs.
4. Rollback requires only setting env flags to `false` or reverting commits; no DB schema changes are made.
