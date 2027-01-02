# Architecture Overview

**Hybrid Cost-Cascade SRE Triage** — локальный (on-premise) **telemetry-first** сервис анализа инцидентов, в центре которого стоит каскадный роутер **`SRE-Jev`**: детерминированное телеметрическое ядро (метрики + опциональные трейсы и логи + config drift) даёт факты, **`ExemplarMemory` (1-shot kNN, SQLite WAL)** закрывает подтверждённые повторы, а параметрический **`SRE-Jev` (`3,084d` pair-interaction `[q, q*d, |q-d|, x12]`, Platt + conformal gate, cold `(0,0,0)` вход)** выступает калиброванным «фейсконтролем» перед опциональной удалённой **Teacher LLM** (`deepseek-v4.1-flash` или локальный Ollama/vLLM/llama.cpp) с обязательным HITL-контролем.

Краткая сводка с цифрами всех волн: [docs/PROJECT_SUMMARY.md](PROJECT_SUMMARY.md).

## High-Level Flow

```mermaid
flowchart TD
    User["Operator / Alertmanager / MCP Client"] --> TG["Telegram Bot (aiogram 3)"]
    User --> API["FastAPI REST API (/api/v1/*) + GET /ui"]
    User --> MCP["MCP Server (stdio JSON-RPC 2.0)"]
    TG -->|"API_BASE_URL (Compose)"| API

    subgraph "Core Pipeline (Single Owner in API)"
        API --> San["LogSanitizer (Bearer, URI, token=, JWT, PEM, keys)"]
        San --> Dedup["SQLiteStateStore (WAL: dedup, alert_queue, history, approvals)"]
        Dedup --> LiveTel["collect_live_multimodal_telemetry()<br/>Prometheus query/query_range + opt-in Loki query_window"]
        LiveTel --> Loc["localize_from_telemetry()<br/>RED + cascade + sum(log1p(z)) + trace self-time + opt-in log poisson_wald"]
        Loc --> Ret["RunbookRetriever (Dense + BM25 + RRF k=60 + Remediation)"]
        Ret --> Sig{"service_mismatch? -> ExemplarMemory (1-shot kNN) -> SRE-Jev (cold 3084d pair-LR, v7.1 / opt-in v10+LoRA v1)"}
        Sig -- "FAST_PATH candidate" --> Gate["Structural fingerprint + verification-probe gate<br/>JEV_FINGERPRINT_POLICY / JEV_PROBE_POLICY / JEV_PROBE_MISSING_POLICY"]
        Gate -- "FAST_PATH ($0.00, <0.1s)" --> Rep
        Gate -- "SAFE_ABSTAIN / SLOW_PATH" --> Orch["AgentOrchestrator (single_turn | react + GPU Semaphore)"]
        Sig -- "SAFE_ABSTAIN / SLOW_PATH" --> Orch
        Orch <--> LLM["OpenAICompatibleLLMClient (usage + reasoning_tokens + cost)<br/>Ollama / llama.cpp / vLLM / remote Teacher"]
        Orch --> Tools["LogParser | KnowledgeSearch | NetworkDiagnostics | ReadonlyProbes (config drift) | ProcessMiner*"]
        Tools --> Orch
        Orch --> Rep["ReportBuilder + ExecutionTemplates + ConfigDriftRollback + 3-Tier CommandRiskGuardrail"]
    end

    Rep --> Out["IncidentReport (JSON / GET /ui / Telegram HTML + HITL)"]
    Out --> FB["POST /api/v1/feedback -> RunbookSynthesizer (draft-first) -> promote + ExemplarMemory"]
```

*\* `ProcessMiner` — experimental/prototype (`113` строк: `29` демо + `84` Loghub, кэш по `st_mtime_ns`).*

## Module Responsibilities

| Package | Responsibility |
|---|---|
| `src/connectors/` | `BaseHttpConnector` + read-only `httpx` clients: `PrometheusClient` (`query`, bounded `query_range`), `LokiClient` (`query_range` <=50 lines, bounded `query_window` <=2000 lines with `sanitize_log()`), `TraceClient` (Jaeger / Grafana Tempo `/api/traces` → `summarize_jaeger_traces`), `K8sReadOnlyClient` (`k8s_inspect_pod`). All return `not_configured` when unset. |
| `src/core/` | `Settings`, `OpenAICompatibleLLMClient`, `MetricsRegistry` (`/metrics`), `SQLiteStateStore` (default WAL) + opt-in `PostgresStateStore` (`FOR UPDATE SKIP LOCKED`, `POSTGRES_DSN`), `LogSanitizer`, `ServiceRegistry`. |
| `src/agent/` | `telemetry_localizer.py`, `trace_localizer.py`, `log_localizer.py`, `readonly_probes.py`, `incident_fingerprint.py` (canonical `(service, dependency, error_class, http_code, config_key, log_template)` extraction, compatibility, `strict`/`lenient`/`off` policy), `verification_probe.py` (runbook metadata parser, read-only adapters, structured condition evaluator, `VerificationProbeGate`), `execution_templates.py`, `signature_matcher.py`, `command_guardrail.py`, `fast_path.py` (extracted System-1 + FAST_PATH gate), `react_loop.py` (extracted ReAct loop), `orchestrator.py` (thin coordinator), `report_builder.py`. |
| `src/jev/` | **`SRE-Jev` (ядро проекта):** `ExemplarMemory` (SQLite WAL `<f4` BLOB or legacy JSON, `version` sync, `embedding_model`/`dim` lock, TTL, `origin`, `fingerprint_json`, `wal_checkpoint(PASSIVE)`), `SREJevArbiter` (`v7.1_prod` default `107.2 KB` / opt-in `v10.2 + LoRA v1` `254.3 KB` в `router_model_v9_lora.json` с двойным замком `embedding_model` + `requires_onnx`, `runbook_bg_stats`, `zcol_gate`, cold `(0,0,0)` decoupled scoring, зоны `FAST_PATH`/`FAST_ASSIST`/`SLOW_PATH`/`SAFE_ABSTAIN`), `features.py` (`build_pair_feature_vector` `[q, q*d, |q-d|, x12]`, `GENERIC_APP_SERVICES`), `stage15_verifier.py` (opt-in cross-encoder), `exemplar_expander.py` (opt-in Teacher cluster expansion), `SREJevTrainer` (Atomic Shadow Swap). |
| `src/rag/` | `RunbookChunker`, `VectorStoreManager` (единый ChromaDB client; default FastEmbed `Qwen/Qwen3-Embedding-0.6B-Q` **или** opt-in `_OnnxTextEmbedder` для `model_fp16.onnx` + `_last_token_pool`, `batch_size=2`, опциональный `embeddings=` для `--symptom-dense`), `BM25Scorer`, `RunbookRetriever` (RRF + remediation + non-ASCII dense fallback), optional `RunbookReranker`, `RunbookService` (`save_and_index()` в паритете с `--whole --symptom-dense`). |
| `src/mining/` | `ProcessMiner` (*experimental/prototype*, `networkx.DiGraph`) and `RunbookSynthesizer` (draft-first writes to `data/runbooks_drafts/` with `verified: false`, `sanitize_log()`, `DESTRUCTIVE_BLOCKED` commenting). |
| `src/api/` | FastAPI app (`lifespan` `alert_queue_worker`), `verify_api_key` (fail-closed `503`), `webhook_worker.py` (opt-in live Prometheus/Loki/Jaeger telemetry collection), `telegram_notifier.py`, `/runbooks/drafts`, `/live`, `/ready`, `/health`, `/metrics`, zero-build `GET /ui`. |
| `src/bot/` | `aiogram` Telegram bot (`API_BASE_URL` HTTP mode, HTML-safe formatter, 3-tier risk badges, HITL approve/reject & `👍 Помогло`). |
| `src/mcp_server.py` | Dependency-free MCP stdio JSON-RPC 2.0 server (`search_knowledge_base`, `check_service_health`, `parse_log_stacktrace`, `discover_process_trace`, `query_prometheus`, `query_loki_logs`, `query_traces`, `k8s_inspect_pod`). |
| `monitoring/` | Optional Compose `monitoring` profile: Prometheus (`alerts.yml`), Alertmanager, Grafana dashboard provisioning. |
| `scripts/` | Eval & factory suite: `eval_rcaeval.py` (`RE1–RE3`, `--with-traces`, `--with-logs`, `--log-scoring`, `--fusion-mode`), `eval_l4_sandbox.py` (3-track honest L4: A/B/C, `--no-llm`, `--output-json`, `--model`), `eval_cost_cascade.py`, `eval_live_distillation_e2e.py`, `build_auto_calibration_dataset.py`, `build_chaos_auto_dataset.py`, `calibrate_real_incidents.py`, `index_runbooks.py`, `run_jev_ablation.py`. |

## Reliability, Security & Verified Status

- **Deployment Model:** по умолчанию **`single-replica on-prem appliance`** (`SQLite` + `ChromaDB PersistentClient`, `--workers 1`). При задании `POSTGRES_DSN` (требуется `psycopg[binary]`) **`PostgresStateStore` реально подключается** через `get_state_store()` (полный паритет с `SQLiteStateStore`, `FOR UPDATE SKIP LOCKED`); **`PgVectorStore` остаётся experimental / WIP** (не подключён к `get_shared_vector_store()` / `RunbookRetriever`, см. [docker-compose.ha.yml](../docker-compose.ha.yml)). Для любого нелокального запуска обязательно выставлять `ALLOW_UNAUTHENTICATED=false` и `API_KEY`.
- **Single-Owner Topology:** Only the `api` container mounts `api_data:/app/data`; `bot` talks via HTTP (`API_BASE_URL=http://api:8000`).
- **Deterministic Safety Net:** `LogSanitizer` masks credentials before storage, LLM calls, and log summarization; `CommandRiskGuardrail` enforces `SAFE_READONLY` / `NEEDS_APPROVAL` / `DESTRUCTIVE_BLOCKED` on both runbook templates and generic config-drift rollbacks.
- **FAST_PATH Verification Gate:** before a `FAST_PATH` report is built, `fast_path.run_fast_path` compares the incident's structural fingerprint with the candidate runbook fingerprint and evaluates the optional `verification-probe` block. `mismatch` always blocks; `incomplete` follows `JEV_FINGERPRINT_POLICY` (`strict` default, fail-closed; `lenient` explicit opt-in; `off` disables). Probe `contradicted`/`invalid` return `SAFE_ABSTAIN`; `timeout`/`error` always block `FAST_PATH` and degrade to `SLOW_PATH`; `unavailable` blocks under `JEV_PROBE_POLICY=abstain` (default) and passes without confirmation only under explicit `allow_unavailable` (`allow_unverified` is a deprecated alias); `not_declared` follows `JEV_PROBE_MISSING_POLICY` (`allow` default). Report fields `incident_fingerprint`, `fingerprint_status`, `probe_status`, `probe_reason` and metrics `fingerprint_gate_total` / `verification_probe_gate_total` expose the outcome. Rollback: set `JEV_FINGERPRINT_POLICY=off` and `JEV_PROBE_MISSING_POLICY=allow` (or `JEV_PROBE_POLICY=allow_unavailable`) to restore pre-gate behavior without code changes.
- **Verification & CI:** `ruff check .` clean, **`428` passed, `4` skipped across `56` files** (`432` collected), `promtool check rules`, and Docker smoke test.
- **Detailed Reports:** [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) · [INCIDENT_FACTORY_REPORT.md](research/INCIDENT_FACTORY_REPORT.md) · [RCAEVAL_BENCHMARK.md](research/RCAEVAL_BENCHMARK.md) · [COST_CASCADE_REPORT.md](research/COST_CASCADE_REPORT.md) · [LIVE_DISTILLATION_REPORT.md](research/LIVE_DISTILLATION_REPORT.md) · [SRE_JEV_EXPERIMENT.md](SRE_JEV_EXPERIMENT.md).
