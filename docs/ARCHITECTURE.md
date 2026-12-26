# Architecture Overview

AIOps Incident Triage Agent is a local-first SRE incident analysis service that ingests raw error logs or stacktraces, investigates them via an autonomous ReAct loop backed by hybrid bilingual (EN+RU) RAG and live TCP socket diagnostics, and returns a validated `IncidentReport` with actionable remediation steps.

## High-Level Flow

```mermaid
flowchart TD
    User["Operator / Client"] --> TG["Telegram Bot (aiogram 3)"]
    User --> API["FastAPI REST API (/api/v1/*)"]
    TG -->|"API_BASE_URL (Compose)"| API

    subgraph "Core Pipeline (Single Owner in API)"
        API --> San["LogSanitizer (secret redaction)"]
        San --> Orch["AgentOrchestrator (ReAct + GPU Semaphore + 429)"]
        Orch <--> LLM["OpenAICompatibleLLMClient (/v1/chat/completions)<br/>Ollama / llama.cpp / vLLM / SGLang"]
        Orch --> Tools["Tools: LogParser | KnowledgeSearchTool | NetworkDiagnostics"]
        Tools --> Ret["RunbookRetriever (Dense + BM25 + RRF)"]
        Ret --> VS["VectorStoreManager (ChromaDB + FastEmbed CPU)"]
        VS --> Chunks["RunbookChunker (## / ### + Remediation)"]
        Orch --> Ctx["ContextBuilder (head+tail raw_log + runbook budget)"]
        Orch --> Rep["ReportBuilder (LLM runbook_relevant + CommandRiskGuardrail)"]
    end

    Rep --> Out["IncidentReport (Pydantic v2 JSON)"]
```

## Module Responsibilities

| Package | Responsibility |
|---|---|
| `src/core/` | `Settings` (`.env`), Pydantic JSON config schemas (`depends_on`), `OpenAICompatibleLLMClient`, `MetricsRegistry` (`/metrics`), `SQLiteStateStore` (dedup, history, approvals), `ServiceRegistry`, `LogSanitizer`, `SystemHealthService`, `observability`, enums, and domain exceptions. |
| `src/jev/` | `SREJevArbiter` (calibrated CPU System-1 router with safe JSON weights, dual-gate RRF/BM25 agreement, SLA timeout, fail-safe `SLOW_PATH`), 392-dim feature builder (`features.py`), and `SREJevTrainer` (`scikit-learn` + Platt scaling + Atomic Shadow Swap). |
| `src/mining/` | `ProcessMiner` (`networkx.DiGraph` for `depends_on` topology & DFG recovery paths) and `RunbookSynthesizer` (atomic `.md` creation from verified `SLOW_PATH` incidents). |
| `src/rag/` | `RunbookChunker` (Markdown section splitting with overlap), `VectorStoreManager` (single persistent ChromaDB client, version counter, persistent FastEmbed cache), `BM25Scorer` (pure-Python Okapi BM25), `RunbookRetriever` (RRF hybrid ranking + remediation attachment), `RunbookReranker` (optional CPU ONNX `TextCrossEncoder` over top-K RRF), `RunbookService` (atomic persistence). |
| `src/agent/` | `AgentOrchestrator` (ReAct loop, tool-call deduplication, bounded GPU semaphore), `ContextBuilder` (prompt budgets + post-loop safety net), `ToolCallParser`, `ReportBuilder`, `CommandRiskGuardrail`, `ServiceDetector`, `PromptLoader`, and `tools/` (`LogParser`, `KnowledgeSearchTool`, `NetworkDiagnostics`). |
| `src/api/` | FastAPI app, `request_id` middleware, `X-API-Key` guard for mutating routes, sanitized `503`/`429` exception handlers, `/live`, `/ready`, `/health`, `/metrics`, `/api/v1/webhooks/alertmanager`, `/api/v1/incidents`, `/api/v1/approvals`, `/api/v1/feedback`, `/api/v1/jev/status`, and other `/api/v1/*` routes. |
| `src/bot/` | `aiogram` Telegram bot using `IncidentApiClient` when `API_BASE_URL` is configured (avoiding split-brain ChromaDB/GPU in Compose) or standalone local services otherwise; HTML-safe `ReportFormatter`, LRU `copy_cmds` cache, 3-tier risk badges (`SAFE_READONLY` / `NEEDS_APPROVAL` / `DESTRUCTIVE_BLOCKED`), HITL approve/reject & feedback (`👍 Помогло`) buttons, allowlist middleware, and upload size limit. |
| `src/mcp_server.py` | Dependency-free MCP stdio JSON-RPC 2.0 server (`initialize`, `ping`, `tools/list`, `tools/call`) exposing `search_knowledge_base`, `check_service_health`, `parse_log_stacktrace`, and `discover_process_trace`. |
| `monitoring/` | Optional Compose `monitoring` profile configs for Prometheus (`prometheus.yml`), Alertmanager (`alertmanager.yml`), and Grafana datasource/dashboard provisioning. |
| `src/schemas/` | Pydantic v2 DTOs for incidents, runbooks, services, health, and errors. |
| `scripts/` | `index_runbooks.py`, `reset_knowledge_base.py`, `warmup_model.py`, `eval_rag.py` (`Recall@1`, `Recall@3`, `MRR`), and `eval_e2e.py` (end-to-end LLM evaluation). |

## Reliability & Security Design

- **Single-Owner Topology:** In `docker-compose.yml`, only the `api` container mounts `./data/chroma_db` and `./data/runbooks`. The `bot` container communicates exclusively via HTTP (`API_BASE_URL=http://api:8000`) and waits for `api`'s `/live` healthcheck (`condition: service_healthy`).
- **Backpressure:** GPU inference is bounded by `MAX_CONCURRENT_INFERENCES` and `INFERENCE_QUEUE_TIMEOUT_SECONDS`. Saturated bursts return HTTP `429 Too Many Requests` with `Retry-After` instead of hanging indefinitely.
- **Secret Redaction & Guardrails:** `LogSanitizer` masks Bearer/Basic tokens, credentialed URIs, key/value secrets, and cloud access keys before logging or LLM inference. `CommandRiskGuardrail` flags destructive commands in `dangerous_commands`.
- **No Vendor Lock-In:** `OpenAICompatibleLLMClient` speaks standard `/v1/chat/completions` and `/v1/models` over `httpx`, supporting Ollama, `llama.cpp` (`llama-server`), `vLLM`, `SGLang`, and OpenAI-compatible cloud APIs.
- **Evaluation:** `scripts/eval_rag.py` measures retrieval quality across 32 labeled EN+RU cases (covering all 22 runbooks, paraphrases, typos, and near-miss negatives). `scripts/eval_e2e.py` measures end-to-end `runbook_hit_rate`, `abstention_rate`, and mean latency.
