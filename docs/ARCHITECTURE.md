# Architecture Overview (`v1.3.0`)

AIOps Incident Triage Agent is a local-first SRE incident analysis service that ingests raw error logs or stacktraces, routes clear runbook matches through a calibrated CPU decision arbiter (`SRE-Jev`), escalates uncertain/novel cases to an autonomous ReAct loop backed by hybrid bilingual (EN+RU) RAG and live dual-stack TCP socket diagnostics, and returns a validated `IncidentReport` with deterministic Safety Net classification.

## High-Level Flow

```mermaid
flowchart TD
    User["Operator / Alertmanager / MCP Client"] --> TG["Telegram Bot (aiogram 3)"]
    User --> API["FastAPI REST API (/api/v1/*) + GET /ui"]
    User --> MCP["MCP Server (stdio JSON-RPC 2.0)"]
    TG -->|"API_BASE_URL (Compose)"| API

    subgraph "Core Pipeline (Single Owner in API)"
        API --> San["LogSanitizer (Bearer, URI, token=, JWT, PEM, TG, GH, OAI, Slack)"]
        San --> Dedup["SQLiteStateStore (WAL: dedup, history, approvals)"]
        Dedup --> Ret["RunbookRetriever (Dense + BM25 + RRF k=60 + Remediation)"]
        Ret --> Jev{"SRE-Jev (CPU, 8 scalars, OOF Platt)<br/>conf >= 0.90 & RRF/BM25 agree?"}
        Jev -- "Yes (FAST_JEV, ~0.56s, 0 MB VRAM)" --> Rep
        Jev -- "No (SLOW_REACT_PM)" --> Orch["AgentOrchestrator (ReAct + Pre-fetched Candidate + GPU Semaphore)"]
        Orch <--> LLM["OpenAICompatibleLLMClient (pooled httpx.Client)<br/>Ollama / llama.cpp / vLLM / SGLang"]
        Orch --> Tools["LogParser | KnowledgeSearchTool | NetworkDiagnostics (IPv4/IPv6) | ProcessMiner*"]
        Tools --> Orch
        Orch --> Rep["ReportBuilder (runbook_relevant + 3-Tier CommandRiskGuardrail)"]
    end

    Rep --> Out["IncidentReport (JSON / GET /ui / Telegram HTML + HITL)"]
    Out --> FB["POST /api/v1/feedback -> RunbookSynthesizer (sanitized + blocked) -> --with-feedback"]
```

*\* `ProcessMiner` is labeled experimental/prototype (`113` rows: `29` demo + `84` Loghub, cached by `st_mtime_ns`).*

## Module Responsibilities

| Package | Responsibility |
|---|---|
| `src/core/` | `Settings` (`.env`), Pydantic JSON config schemas (`depends_on`), pooled `OpenAICompatibleLLMClient` (with lifespan `close()`), `MetricsRegistry` (`/metrics`, `route.path` cardinality guard, `inference_duration_by_route_seconds` histogram), `SQLiteStateStore` (WAL), `ServiceRegistry`, expanded `LogSanitizer`, `SystemHealthService`, `observability`, enums, and domain exceptions. |
| `src/jev/` | `SREJevArbiter` (calibrated CPU System-1 router supporting `feature_dim=8` and `392` JSON artifacts, zero pickle, dual-gate RRF/BM25 agreement, SLA timeout, fail-safe `SLOW_PATH`), `features.py`, and `SREJevTrainer` (out-of-fold `StratifiedKFold(5)` Platt scaling + Atomic Shadow Swap). |
| `src/mining/` | `ProcessMiner` (*experimental/prototype*, `networkx.DiGraph`, `st_mtime_ns` cache) and `RunbookSynthesizer` (atomic `.md` indexing via `runbook_service.save_and_index(store=...)`, `sanitize_log()`, `DESTRUCTIVE_BLOCKED` commenting). |
| `src/rag/` | `RunbookChunker` (Markdown section splitting with overlap), `VectorStoreManager` (single persistent ChromaDB client, version counter, persistent FastEmbed cache), `BM25Scorer` (Okapi BM25), `RunbookRetriever` (RRF hybrid ranking + remediation attachment), `RunbookReranker` (optional CPU ONNX `TextCrossEncoder`, default `false`), `RunbookService` (atomic persistence). |
| `src/agent/` | `AgentOrchestrator` (pre-fetched candidate reuse inside `messages[1]["content"]`, strict `[system, user]` order, service-match overwrite guard, bounded GPU semaphore, `FAST_JEV` skips redundant embeddings), `ContextBuilder`, `ToolCallParser`, `ReportBuilder`, 3-tier `CommandRiskGuardrail`, `ServiceDetector`, `PromptLoader`, and `tools/` (`LogParser`, `KnowledgeSearchTool`, dual-stack `NetworkDiagnostics`). |
| `src/api/` | FastAPI app, `request_id` middleware, `verify_api_key` across operational routes (`/analyze`, `/incidents`, `/approvals`, `/topology`, `/runbooks`, `/feedback`, `/webhooks/alertmanager`), sanitized `503`/`429` handlers, `/live`, `/ready`, `/health`, `/metrics`, async `202` Alertmanager webhook (`?sync=true`, best-effort Telegram push), and zero-build `GET /ui` dashboard (`src/api/static/ui.html`). |
| `src/bot/` | `aiogram` Telegram bot using `IncidentApiClient` when `API_BASE_URL` is configured; HTML-safe `ReportFormatter`, LRU `copy_cmds` cache, 3-tier risk badges, HITL approve/reject & `👍 Помогло` buttons, allowlist middleware, and upload size limit. |
| `src/mcp_server.py` | Dependency-free MCP stdio JSON-RPC 2.0 server exposing `search_knowledge_base`, `check_service_health`, `parse_log_stacktrace`, and `discover_process_trace`. |
| `monitoring/` | Optional Compose `monitoring` profile for Prometheus (`prometheus.yml`, `alerts.yml` checked via `promtool`), Alertmanager (`alertmanager.yml`), and Grafana dashboard provisioning. |
| `src/schemas/` | Pydantic v2 DTOs for incidents, runbooks, services, health, history, approvals, feedback, webhooks, and errors. |
| `scripts/` | `index_runbooks.py`, `reset_knowledge_base.py`, `warmup_model.py`, `eval_rag.py`, `eval_reranker.py` (`--model`), `eval_e2e.py` (`--ids`, `--subset core20`), `prepare_jev_dataset.py`, `run_jev_ablation.py` (`--with-feedback`), `extract_loghub_traces.py`, and `mine_kaggle_to_runbooks.py`. |

## Reliability, Security & Evaluation (`v1.3.0`)

- **Single-Owner Topology:** Only the `api` container mounts `./data:/app/data` (no overlapping sub-mounts). `Dockerfile` bundles `data/runbooks/`, `data/jev_models/`, and `data/event_logs/`. `bot` communicates over HTTP (`API_BASE_URL=http://api:8000`).
- **Backpressure & Pooling:** Bounded GPU semaphore returns HTTP `429` + `Retry-After`. `OpenAICompatibleLLMClient` reuses one pooled `httpx.Client` closed on FastAPI shutdown.
- **Safety Net (Deterministic, Independent of `SRE-Jev`):** `LogSanitizer` masks Bearer/Basic, URIs, `password=`, `token=`, bare JWTs, PEM keys, Telegram/GitHub/OpenAI/Slack tokens. `CommandRiskGuardrail` classifies commands into `SAFE_READONLY` / `NEEDS_APPROVAL` / `DESTRUCTIVE_BLOCKED` after both `FAST_JEV` and `SLOW_REACT_PM` (and during runbook synthesis).
- **Verified Benchmarks & CI:**
  - RAG (`100` runbooks / `478` chunks, `110`-case benchmark): **`Recall@1 = 0.971`**, **`Recall@3 = 0.990`**, **`MRR = 0.981`** (`19.8 ms` CPU).
  - `SRE-Jev` (`v-exp-8-scalar-oof`, `StratifiedKFold(5)` OOF Platt, `threshold=0.90`): **`accuracy = 0.936`**, **`brier = 0.0728`**, **`fast_path_rate = 0.618`**, **`fast_path_error_rate = 0.000`**.
  - Live `core20` E2E (`16/20` completed on local Ollama): **`FAST_JEV` `9/9` HIT (`0.56 s`)**, **`SLOW_REACT_PM` `5/6` HIT + `1/1` OOD abstain (`86.5 s`)** — see [docs/SRE_JEV_EXPERIMENT.md](SRE_JEV_EXPERIMENT.md).
  - GitHub Actions CI: `ruff check .`, `index_runbooks.py --clean`, **`95` pytest checks**, `promtool check rules`, and Docker smoke test — all green.
