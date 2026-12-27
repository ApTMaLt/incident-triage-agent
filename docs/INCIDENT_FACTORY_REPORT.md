# Real Docker Chaos Incident Factory — Honest No-Leak Benchmark

> **TL;DR:** On **16/16 manifested unique Docker chaos scenarios** (`14` real faults + `2` healthy baselines, zero ground-truth service prefixes in logs), **text-only L1 localization stalled at `1/14 = 7.1%`**, while adding standard **Prometheus RED/USE dependency telemetry (`shop_dependency_errors_total`, `shop_dependency_duration_seconds`, `shop_dependency_in_flight`, `up`)** pushed deterministic **L1 to `14/14 = 100.0%` (`[0.785, 1.000]`)**, boosted **Hybrid RAG L1 ×3.5 (`2/14 → 7/14`)**, **L3 Exact Runbook Top-1 (`3/7 → 4/7`)**, and live **Agent v2 L1 ×11 (`1/14 → 11/14 = 78.6%`)** with **`0/16` timeouts**. It also uncovered a real **runbook anchoring bias** in `qwen2.5:3b` when a same-service but wrong runbook is pre-fetched.

## 1. Setup (`incident_factory/`)

6 real containers in Docker Desktop:
- `postgres:16-alpine` (`max_connections=20`)
- `redis:7-alpine` (`maxmemory=4mb`, `noeviction`)
- `ghcr.io/shopify/toxiproxy:2.9.0` (programmable network latency, TCP reset, dependency cut)
- `factory-app` (FastAPI instrumented with standard RED/USE metrics: `shop_requests_total`, `shop_request_duration_seconds`, `shop_dependency_errors_total{dependency}`, `shop_dependency_duration_seconds{dependency}`, `shop_dependency_in_flight{dependency}`; logs only `exc.__class__.__name__: exc`, **no artificial service prefix**)
- `nginx:1.27-alpine` (`proxy_read_timeout 2s`, `client_max_body_size 64k`)
- `prom/prometheus:v2.54.1` (`scrape_interval: 2s`)

Running `python scripts/run_incident_factory.py --repeats 1` produced **16/16 manifested unique scenarios** (`14` real faults returning non-`200` + `2` healthy baselines returning `200`, including a real `WARNING cache miss` log in `healthy_benign_warning`).
- `redis_oom_r1` is now **fixed & manifested** (`HTTP 500`, `OutOfMemoryError`! Earlier `redis-py` freed its 64 KB client buffer on exit; filling via sizes `(32768, 8192, 2048, 512)` with per-size reconnect keeps `4194264 / 4194304` bytes used).
- `factory_rollback_ok = 16/16` verifies only that the **factory's own rollback** restored health — **not** an agent-proposed command (true L4 sandbox execution is still pending).

## 2. Ollama GPU/CPU Placement (`/api/ps`)

```text
qwen2.5-devops:7b: size=5.12 GB, size_vram=4.33 GB (84% GPU / ~16% CPU spill), context_length=4096
qwen2.5:3b       : fits 100% in 6 GB VRAM (0/16 timeouts)
short probe (7b) : prompt_eval_count=30, eval_count=10 -> 0.59s (~17 tok/s)
```

## 3. Text-only vs RED Telemetry+Topology L1 (`scripts/eval_incident_factory.py`, `n=16` unique manifested scenarios)

| Configuration | L1 Localizer | L1 `BM25-only` | L1 `Hybrid RAG` | L3 Exact Runbook Top-1 | Router `FALSE_FAST` |
|---|---:|---:|---:|---:|---:|
| **1. Raw telemetry (no leak)** | `1/14 = 0.071` `[0.013, 0.315]` | `2/14 = 0.143` `[0.040, 0.399]` | `2/14 = 0.143` `[0.040, 0.399]` | `3/7 = 0.429` `[0.158, 0.750]` | `0/9 = 0.000` `[0.000, 0.299]` |
| **2. + `ErrorLineExtractor`** | `1/14 = 0.071` `[0.013, 0.315]` | `3/14 = 0.214` `[0.076, 0.476]` | `2/14 = 0.143` `[0.040, 0.399]` | `3/7 = 0.429` `[0.158, 0.750]` | `0/9 = 0.000` `[0.000, 0.299]` |
| **3. + `ErrorLineExtractor` + Text Service Rerank** | `1/14 = 0.071` `[0.013, 0.315]` | `3/14 = 0.214` `[0.076, 0.476]` | `2/14 = 0.143` `[0.040, 0.399]` | `3/7 = 0.429` `[0.158, 0.750]` | `0/9 = 0.000` `[0.000, 0.299]` |
| **4. + `ErrorLineExtractor` + RED Telemetry L1 + Service Rerank** | **`14/14 = 1.000`** `[0.785, 1.000]` | `3/14 = 0.214` `[0.076, 0.476]` | **`7/14 = 0.500`** `[0.268, 0.732]` | **`4/7 = 0.571`** `[0.250, 0.842]` | **`0/9 = 0.000`** `[0.000, 0.299]` |

*All intervals are 95% Wilson score CIs over unique manifested scenarios (`n=14` faults, `n=7` with matching runbook, `n=9` without matching runbook). `src/agent/telemetry_localizer.py` uses zero scenario-specific rules — strictly RED/USE priority: `dep_errors_delta` → `dep_avg_latency_ms >= 1000ms` → `dep_inflight > 0` → `up == 0` → `probe_status >= 400` (`nginx`).*

## 4. Live Agent v2 (`single_turn`, `qwen2.5:3b`) — Before vs After RED Telemetry

Timeouts/errors are **strictly excluded** from abstention scoring. `data/incident_factory/live_agent_results.json` stores the latest `qwen2.5:3b` + RED telemetry run verbatim (including `error_signature`, `root_cause`, `telemetry_svc`, `telemetry_reason`, and no-LLM log-echo baseline flags).

| Metric | No-LLM Baseline | `qwen2.5:3b` Text-only (`n=15`) | **`qwen2.5:3b` + RED Telemetry (`n=16`)** | 95% Wilson CI (`n=16`) |
|---|---:|---:|---:|---|
| **LLM Timeouts / Errors (`120.0s`)** | — | `0/15 = 0.0%` | **`0/16 = 0.0%`** | — |
| **L1 Text-only `ServiceDetector`** | `1/14 = 0.071` | `1/13 = 0.077` | `1/14 = 0.071` | `[0.013, 0.315]` |
| **L1 RED Telemetry Localizer** | **`14/14 = 1.000`** | — | **`14/14 = 1.000`** | **`[0.785, 1.000]`** |
| **L1 Agent v2 (live LLM output)** | — | `1/13 = 0.077` | **`11/14 = 0.786`** *(×10 jump)* | **`[0.524, 0.924]`** |
| **L2 Broad (`sig + rc` vs log-echo)** *(soft)* | `14/14 = 1.000` | `13/13 = 1.000` | `14/14 = 1.000` | `[0.785, 1.000]` |
| **L2 Broad (`root_cause` only)** | — | `9/13 = 0.692` | `7/14 = 0.500` | `[0.268, 0.732]` |
| **L2 Strict Fault Class (`root_cause` vs log-echo)** | `13/14 = 0.929` | `3/13 = 0.231` | `5/14 = 0.357` | `[0.163, 0.612]` |
| **L3 Exact Runbook (overall)** | `4/7 = 0.571` | `2/6 = 0.333` | **`3/7 = 0.429`** | `[0.158, 0.750]` |
| **Abstention (completed no-runbook/healthy)** | — | `6/9 = 0.667` | `6/9 = 0.667` | `[0.354, 0.879]` |
| **Mean Latency** | — | `16.8 s` (`max = 51.0 s`) | `25.1 s` (`max = 60.0 s`) | — |

### Notable Failure Mode Discovered (Verbatim Audit)

Enabling RED telemetry solved L1 (`14/14`), but exposed a **same-service runbook anchoring bias** in `qwen2.5:3b`:
- On `pg_pool_exhaustion`, `redis_oom_maxmemory`, `nginx_413_payload_too_large`, and `nginx_502_upstream_down`, the model produced exact, grounded diagnoses (`redis_oom_maxmemory.md`, `client_max_body_size`, `172.18.0.5:8080` down).
- On `pg_lock_contention`, `pg_dependency_down`, and `pg_connection_reset`, service-aware RAG pre-fetched `postgresql_pool_exhaustion.md` (same service, wrong fault) and `qwen2.5:3b` anchored on it (`"connection pool exhaustion"`). Similarly, on `pg_schema_drift` (`UndefinedColumn`), it anchored on `postgresql_role_does_not_exist.md` (`"role 'items' does not exist"`).
- On `pg_latency_spike`, `nginx_504_gateway_timeout`, and `dual_fault_pg_redis`, `telemetry_localizer` gave `postgresql`, but `qwen2.5:3b` still wrote `service_name="factory-app"` (explaining why Agent v2 L1 is `11/14` instead of `14/14`).

## 5. What This Actually Proves

1. **Telemetry beats text logs for L1 localization** when services sit behind a reverse proxy: **`1/14 (7.1%)` → `14/14 (100.0%)`** using standard RED/USE golden signals — zero label leakage in logs.
2. **Pre-fetching by `service_match` alone causes anchoring bias on 3B models**: when `preferred_service` pulls in a wrong same-service runbook (`pool_exhaustion` for `UndefinedColumn`), `qwen2.5:3b` hallucinates the runbook's fault instead of abstaining.
3. **An LLM does NOT beat raw log echoing on keyword L2** (`13/14` strict baseline from `extract_high_signal_query`). Its real value is **RU/EN summarization, abstention, and combining telemetry evidence with runbooks** — while deterministic code should own L1 localization (`telemetry_localizer.py`).
4. **Reliability is solved on 6 GB VRAM**: `qwen2.5:3b` + tool-free `prompts/system_prompt_single_turn.txt` achieved **`0/16` timeouts** (`25.1s` mean, `max 60.0s`).

## 6. Reproducing & Remaining Roadmap

```bash
docker compose -f incident_factory/docker-compose.yml up --build -d
python scripts/run_incident_factory.py --repeats 1
python -m scripts.eval_incident_factory
python -m scripts.eval_live_agent_factory --baseline-only
$env:LLM_MODEL='qwen2.5:3b'; python -m scripts.eval_live_agent_factory
```

Still to do:
- **Fix same-service anchoring bias**: require error-signature / BM25 overlap (not bare `service_match`) before pre-fetching a runbook into `SLOW_PATH`, and keep deterministic `telemetry_loc.root_service` authoritative in `finalize_report`.
- **Step 3 (`docs/BACKLOG.md #1`)**: add service-dropout (25–35%) to `prepare_jev_dataset.py` + `pos_no_service_hint` adversarial slice.
- Log `prompt_eval_count` / `eval_count` from Ollama responses.
- Add 8 frozen unseen fault scenarios (disk full, expired cert, DNS fail, bad config, OOM-kill, slow SQL without Toxiproxy, crashloop deploy, CPU throttle) strictly as a held-out test set.
- True **L4** sandbox verification: execute allowlisted agent `fix_commands` instead of `fix_fn`.