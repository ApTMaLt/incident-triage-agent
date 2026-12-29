# Architecture Overview

**Hybrid Cost-Cascade SRE Triage** — локальный (on-premise) **telemetry-first** сервис анализа инцидентов: детерминированное телеметрическое ядро (метрики + опциональные трейсы и логи + config drift) закрывает известные классы сбоев за `<0.1 s` и `$0.00`, `ExemplarMemory` (SQLite WAL) и `SRE-Jev` (CPU LR + conformal gate) отсекают повторы, а опциональная удалённая **Teacher LLM** (`deepseek-v4.1-flash` или локальный Ollama/vLLM/llama.cpp) вызывается только на новых/непокрытых случаях с обязательным HITL-контролем.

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
        Ret --> Sig{"signature_matcher / ExemplarMemory (SQLite WAL) / SRE-Jev (v3-scaled-11)"}
        Sig -- "FAST_PATH ($0.00, <0.1s)" --> Rep
        Sig -- "SAFE_ABSTAIN / SLOW_PATH" --> Orch["AgentOrchestrator (single_turn | react + GPU Semaphore)"]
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
| `src/connectors/` | `BaseHttpConnector` + read-only `httpx` clients: `PrometheusClient` (`query`, bounded `query_range`), `LokiClient` (`query_range` <=50 lines for prompts, bounded `query_window` <=2000 lines with `sanitize_log()` for stats), `K8sReadOnlyClient` (`k8s_inspect_pod`). All return `not_configured` when unset. |
| `src/core/` | `Settings` (`.env`, `DEMO_MODE=false`, `ALLOW_UNAUTHENTICATED`, `MULTIMODAL_LIVE_LOGS_ENABLED=false`, `JEV_EXEMPLAR_PATH`, `LLM_*_COST_PER_1M_USD`), `OpenAICompatibleLLMClient` (pooled `httpx.Client`, `usage` + `reasoning_tokens`/`text_tokens`, strict `tool_call_id`), `MetricsRegistry` (`/metrics`), `SQLiteStateStore` (WAL, `alert_queue`, history, approvals), `LogSanitizer`, `ServiceRegistry`. |
| `src/agent/` | `telemetry_localizer.py` (RED/USE, `cascade_earliest_onset` with baseline ratio, `sum(log1p(z))` `3σ`, `collect_live_multimodal_telemetry`), `trace_localizer.py` (stdlib self-time + cycle-safe `caller_discount=0.5`), `log_localizer.py` (stdlib `normalize_log_template`, `summarize_log_entries`, `poisson_wald` / `unit_floor` / `legacy`, `confidence_gated`), `readonly_probes.py` (PG `pg_settings` / Redis `CONFIG GET *` baseline diff + secret redaction), `execution_templates.py` (typed-slot runbook templates + generic secret-safe `render_config_drift_remediations`), `signature_matcher.py`, `command_extractor.py`, `command_guardrail.py` (3-tier), `orchestrator.py`, `report_builder.py`. |
| `src/jev/` | `ExemplarMemory` (SQLite WAL `<f4` BLOB or legacy JSON, `version` sync, `embedding_model`/`dim` lock, `migrate_json_to_sqlite`), `SREJevArbiter` (`v3-scaled-11-conformal`, 3-zone `FAST_PATH`/`SLOW_PATH`/`SAFE_ABSTAIN`), `features.py`, `SREJevTrainer` (Atomic Shadow Swap). |
| `src/rag/` | `RunbookChunker`, `VectorStoreManager` (single persistent ChromaDB client, FastEmbed ONNX CPU cache), `BM25Scorer`, `RunbookRetriever` (RRF + remediation attachment, `bm25_rank == 1 or dense_rank == 1` parity), optional `RunbookReranker`, `RunbookService`. |
| `src/mining/` | `ProcessMiner` (*experimental/prototype*, `networkx.DiGraph`) and `RunbookSynthesizer` (draft-first writes to `data/runbooks_drafts/` with `verified: false`, `sanitize_log()`, `DESTRUCTIVE_BLOCKED` commenting). |
| `src/api/` | FastAPI app (`lifespan` SQLite `alert_queue_worker`), `verify_api_key` (fail-closed `503`), `webhook_worker.py` (opt-in live multimodal telemetry collection), `telegram_notifier.py`, `/runbooks/drafts`, `/live`, `/ready`, `/health`, `/metrics`, zero-build `GET /ui`. |
| `src/bot/` | `aiogram` Telegram bot (`API_BASE_URL` HTTP mode, HTML-safe formatter, 3-tier risk badges, HITL approve/reject & `👍 Помогло`). |
| `src/mcp_server.py` | Dependency-free MCP stdio JSON-RPC 2.0 server (`search_knowledge_base`, `check_service_health`, `parse_log_stacktrace`, `discover_process_trace`, `query_prometheus`, `query_loki_logs`, `k8s_inspect_pod`). |
| `monitoring/` | Optional Compose `monitoring` profile: Prometheus (`alerts.yml`), Alertmanager, Grafana dashboard provisioning. |
| `scripts/` | Eval & factory suite: `eval_rcaeval.py` (`RE1–RE3`, `--with-traces`, `--with-logs`, `--log-scoring`, `--fusion-mode`), `eval_l4_sandbox.py` (3-track honest L4: A/B/C, `--no-llm`, `--output-json`, `--model`), `eval_cost_cascade.py`, `eval_live_distillation_e2e.py`, `build_auto_calibration_dataset.py`, `build_chaos_auto_dataset.py`, `calibrate_real_incidents.py`, `index_runbooks.py`, `run_jev_ablation.py`. |

## Reliability, Security & Verified Status

- **Single-Owner Topology:** Only the `api` container mounts `api_data:/app/data`; `bot` talks via HTTP (`API_BASE_URL=http://api:8000`).
- **Deterministic Safety Net:** `LogSanitizer` masks credentials before storage, LLM calls, and log summarization; `CommandRiskGuardrail` enforces `SAFE_READONLY` / `NEEDS_APPROVAL` / `DESTRUCTIVE_BLOCKED` on both runbook templates and generic config-drift rollbacks.
- **Verification & CI:** `ruff check .` clean, **`300` pytest checks across `40` files**, **`42/42` strict OpenSpec specs**, `promtool check rules`, and Docker smoke test.
- **Detailed Reports:** [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) · [INCIDENT_FACTORY_REPORT.md](INCIDENT_FACTORY_REPORT.md) · [RCAEVAL_BENCHMARK.md](RCAEVAL_BENCHMARK.md) · [COST_CASCADE_REPORT.md](COST_CASCADE_REPORT.md) · [LIVE_DISTILLATION_REPORT.md](LIVE_DISTILLATION_REPORT.md) · [SRE_JEV_EXPERIMENT.md](SRE_JEV_EXPERIMENT.md).
