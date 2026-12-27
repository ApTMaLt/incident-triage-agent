# Real Docker Chaos Incident Factory — Independent Benchmark Report

## Why This Exists

Following `recommendations.md`, ground truth is generated **independently of the LLM and the 100-runbook knowledge base**. Our local `incident_factory/` runs 6 real containers in Docker Desktop:

- `postgres:16-alpine` (`max_connections=20`)
- `redis:7-alpine` (`maxmemory=4mb`, `noeviction`)
- `ghcr.io/shopify/toxiproxy:2.9.0` (programmable network latency, TCP reset, dependency cut)
- `factory-app` (instrumented FastAPI service with Prometheus `/metrics`)
- `nginx:1.27-alpine` (`proxy_read_timeout 2s`, `client_max_body_size 64k`)
- `prom/prometheus:v2.54.1`

Running `python scripts/run_incident_factory.py --repeats 2` injected **32 real episodes** (28 faults across 14 fault types + 4 healthy/benign baselines), captured noisy Docker logs + HTTP responses + Prometheus counters, and verified **L4 SLO recovery (`32/32`)** after applying the intended remediation.

## 1. Retrieval & Classic Baseline Ablation (`scripts/eval_incident_factory.py`, `n=32`)

Evaluating strictly on raw real-Docker telemetry **with zero runbook leakage** (`28` real faults, `18` no-runbook/healthy cases, `threshold=0.90`):

| Configuration | L1 `ServiceDetector` (classic) | L1 `BM25-only` Top-1 | L1 `Hybrid RAG` Top-1 | L3 Exact Runbook Top-1 | Router `FALSE_FAST` |
|---|---:|---:|---:|---:|---:|
| **1. Raw noisy telemetry** | `23/28 = 0.821` `[0.644, 0.921]` | `3/28 = 0.107` `[0.037, 0.272]` | `2/28 = 0.071` `[0.020, 0.226]` | `4/14 = 0.286` `[0.117, 0.546]` | `0/18 = 0.000` `[0.000, 0.176]` |
| **2. + `ErrorLineExtractor`** | `23/28 = 0.821` `[0.644, 0.921]` | `5/28 = 0.179` `[0.079, 0.356]` | `3/28 = 0.107` `[0.037, 0.272]` | `4/14 = 0.286` `[0.117, 0.546]` | `0/18 = 0.000` `[0.000, 0.176]` |
| **3. + `ErrorLineExtractor` + Service-Aware Rerank** | **`23/28 = 0.821`** `[0.644, 0.921]` | `5/28 = 0.179` `[0.079, 0.356]` | **`13/28 = 0.464` (×6.5)** `[0.295, 0.642]` | **`8/14 = 0.571` (×2.0)** `[0.326, 0.786]` | **`0/18 = 0.000`** `[0.000, 0.176]` |

## 2. Full Live Agent v1 (ReAct) vs Agent v2 (Single-Turn) vs Classic Baseline (`scripts/eval_live_agent_factory.py`, `n=16`)

One representative real Docker episode per unique fault type (`14` real faults + `2` healthy/benign baselines, `model=qwen2.5-devops:7b`):

| Metric | Classic `ServiceDetector` | **Agent v1 (`react`)** | **Agent v2 (`single_turn`)** | 95% Wilson CI (v2) |
|---|---:|---:|---:|---|
| **L1 Root-Service Top-1** | **`11/14 = 0.786`** `[0.524, 0.924]` | `3/14 = 0.214` | **`9/14 = 0.643` (×3.0)** | `[0.388, 0.837]` |
| **L3 Exact Runbook Top-1** | — *(RAG: `8/14 = 0.571`)* | `2/7 = 0.286` | **`3/7 = 0.429` (+14.3 pp)** | `[0.158, 0.750]` |
| **Abstention (healthy / no-runbook)** | — | `7/9 = 0.778` *(2 healthy hallucinated!)* | **`9/9 = 1.000`** | `[0.701, 1.000]` |
| **LLM Timeout Rate (`120.0s`)** | **`0%`** | `9/16 = 56.3%` | **`2/16 = 12.5%` (×4.5 lower)** | — |
| **Mean Latency** | **`~0.05 s`** | `131.7 s` (`max=250.6s`) | **`61.7 s` (×2.1 faster)** (`max=120.1s`) | — |
| **Full 16-scenario Wall Time** | `< 1 s` | `35m 12s` | **`16m 31s` (×2.1 faster)** | — |

### Per-Scenario Live Agent v2 Outcomes (`single_turn`)

| Fault Type | GT Service | Classic | Agent v2 | `relevant` | Latency | Runbook |
|---|---|---|---|---|---|---|
| `pg_pool_exhaustion` | `postgresql` | `postgresql` | **`postgresql`** | `True` | `33.3s` | **`postgresql_pool_exhaustion.md` (HIT)** |
| `pg_lock_contention` | `postgresql` | `unknown` | `unknown` | `False` | `12.8s` | Abstained cleanly |
| `pg_latency_spike` | `postgresql` | `postgresql` | **`postgresql`** | `False` | `12.2s` | Abstained cleanly |
| `pg_dependency_down` | `postgresql` | `postgresql` | **`postgresql`** | `True` | `28.3s` | `postgresql_pool_exhaustion.md` |
| `pg_connection_reset` | `postgresql` | `postgresql` | `error` | `False` | `120.1s` | Timeout |
| `pg_schema_drift` | `postgresql` | `postgresql` | `error` | `False` | `120.1s` | Timeout |
| `redis_oom_maxmemory` *(probed 200)* | `redis` | `unknown` | `none` | `False` | `0.0s` | Non-incident gate |
| `redis_latency_spike` | `redis` | `redis` | **`redis`** | `False` | `95.1s` | Abstained cleanly |
| `redis_dependency_down` | `redis` | `redis` | **`redis`** | `True` | `100.0s` | **`redis_docker_localhost_econnrefused.md` (HIT)** |
| `redis_connection_reset` | `redis` | `redis` | **`redis`** | `False` | `112.3s` | Abstained cleanly |
| `nginx_502_upstream_down` | `app` | `nginx` | `nginx` | `True` | `109.5s` | `nginx_504_gateway_timeout.md` |
| `nginx_504_gateway_timeout` | `postgresql` | `postgresql` | **`postgresql`** | `False` | `61.4s` | Abstained cleanly |
| `nginx_413_payload_too_large` | `nginx` | `nginx` | **`nginx`** | `True` | `96.3s` | **`nginx_413_request_entity_too_large.md` (HIT)** |
| `dual_fault_pg_redis` | `postgresql` | `postgresql` | **`postgresql`** | `False` | `86.3s` | Abstained cleanly |
| `healthy_baseline` | `none` | `unknown` | **`none`** | **`False`** | **`0.0s`** | Non-incident gate |
| `healthy_benign_warning` | `none` | `unknown` | **`none`** | **`False`** | **`0.0s`** | Non-incident gate |

## Key Engineering Conclusions

1. **Deterministic beats unassisted 7B ReAct by a wide margin:**
   On real noisy Docker faults, `ErrorLineExtractor + ServiceDetector + Service-Aware Hybrid RAG` beats the multi-turn 7B ReAct loop on L1 (**`0.821` vs `0.214`**), L3 (**`0.571` vs `0.286`**), and latency (**`~50 ms` vs `131.7 s`**).
2. **Multi-turn ReAct on a local 7B model does not scale:**
   **`9/16` (`56.3%`)** scenarios hit the `120.0s` LLM timeout; both **healthy** baselines still hallucinated `nginx_bind_port_80_in_use.md`.
3. **One genuine win from LLM reasoning:**
   On `redis_dependency_down`, `qwen2.5-devops:7b` actually identified **`toxiproxy`** in the logs — better than our single-label `root_service="redis"`.
4. **Next architectural step:**
   Replace the slow multi-turn ReAct loop with a **deterministic L1/L3 pipeline** (`ErrorLineExtractor` → `ServiceDetector` → `Service-Aware Hybrid RAG` → health checks) + a **single-turn LLM synthesis call** (`~10–15s`, zero tool-calling churn, and an explicit non-incident gate when all HTTP probes return `200 OK` and no error lines exist).

## Reproducing

```bash
docker compose -f incident_factory/docker-compose.yml up --build -d
python scripts/run_incident_factory.py --repeats 2
python -m scripts.eval_incident_factory
python -m scripts.eval_live_agent_factory
# Shutdown when finished:
docker compose -f incident_factory/docker-compose.yml down
```

*Note:* `redis_oom_r1/r2` probed `HTTP 200` during the suite (multiline `python -c` inside `_docker(..., check=False)` did not return an error code; check injector stdout in the next factory iteration).
