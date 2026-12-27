# Real Docker Chaos Incident Factory — Honest No-Leak Benchmark

> **TL;DR:** Across **16 manifested dev scenarios** + **8 frozen unseen chaos scenarios** (zero ground-truth service prefixes in logs), standard **Prometheus RED/USE telemetry** lifted L1 localization from **`1/14 (7.1%)` → `14/14 (100.0%)` (dev)** and **`0/8 (0.0%)` → `6/8 (75.0%)` (frozen unseen)**. Fixing same-service runbook anchoring (`bm25_rank == 1` pre-fetch gate + authoritative `telemetry_loc.root_service`) pushed live **`qwen2.5:3b` Agent v2** to **`14/14` L1** and **`9/9` abstention (dev)** and **`8/8` abstention (unseen)** with **`0/24` timeouts**. Honest **L4 sandbox execution** (allowlisted agent `fix_commands` only, never factory `fix_fn`) scored **`0/5`**, transparently showing our safety prompt blocks inventing recovery commands without a matched runbook.

## 1. Setup (`incident_factory/`)

6 real containers in Docker Desktop:
- `postgres:16-alpine` (`max_connections=20`)
- `redis:7-alpine` (`maxmemory=4mb`, `noeviction`)
- `ghcr.io/shopify/toxiproxy:2.9.0` (programmable network latency, TCP reset, dependency cut)
- `factory-app` (FastAPI instrumented with RED/USE metrics: `shop_requests_total`, `shop_request_duration_seconds`, `shop_dependency_errors_total{dependency}`, `shop_dependency_duration_seconds{dependency}`, `shop_dependency_in_flight{dependency}`; logs only `exc.__class__.__name__: exc`, **no artificial service prefix**)
- `nginx:1.27-alpine` (`proxy_read_timeout 2s`, `client_max_body_size 64k`)
- `prom/prometheus:v2.54.1` (`scrape_interval: 2s`)

Running `python scripts/run_incident_factory.py --repeats 1` produced **16/16 manifested unique dev scenarios** (`14` real faults + `2` healthy baselines, including fixed `redis_oom_r1` returning `HTTP 500` `OutOfMemoryError`).

## 2. Retrieval & Classic Baselines (`scripts/eval_incident_factory.py`, `n=16`)

| Configuration | L1 Localizer | L1 `BM25-only` | L1 `Hybrid RAG` | L3 Exact Runbook Top-1 | Router `FALSE_FAST` |
|---|---:|---:|---:|---:|---:|
| **1. Raw telemetry (no leak)** | `1/14 = 0.071` `[0.013, 0.315]` | `2/14 = 0.143` `[0.040, 0.399]` | `2/14 = 0.143` `[0.040, 0.399]` | `3/7 = 0.429` `[0.158, 0.750]` | `0/9 = 0.000` `[0.000, 0.299]` |
| **2. + `ErrorLineExtractor`** | `1/14 = 0.071` `[0.013, 0.315]` | `3/14 = 0.214` `[0.076, 0.476]` | `2/14 = 0.143` `[0.040, 0.399]` | `3/7 = 0.429` `[0.158, 0.750]` | `0/9 = 0.000` `[0.000, 0.299]` |
| **3. + `ErrorLineExtractor` + Text Service Rerank** | `1/14 = 0.071` `[0.013, 0.315]` | `3/14 = 0.214` `[0.076, 0.476]` | `2/14 = 0.143` `[0.040, 0.399]` | `3/7 = 0.429` `[0.158, 0.750]` | `0/9 = 0.000` `[0.000, 0.299]` |
| **4. + `ErrorLineExtractor` + RED Telemetry L1 + Rerank** | **`14/14 = 1.000`** `[0.785, 1.000]` | `3/14 = 0.214` `[0.076, 0.476]` | **`7/14 = 0.500`** `[0.268, 0.732]` | **`4/7 = 0.571`** `[0.250, 0.842]` | **`0/9 = 0.000`** `[0.000, 0.299]` |

*Intervals are 95% Wilson score CIs over unique manifested scenarios. `src/agent/telemetry_localizer.py` uses zero scenario-specific rules — strictly RED/USE priority: `dep_errors_delta` → `dep_avg_latency_ms >= 1000ms` → `dep_inflight > 0` → `up == 0` → `probe_status >= 400` (`nginx`).*

## 3. Live Agent v2 (`single_turn`, `qwen2.5:3b`) — Fixing Same-Service Anchoring Bias (`n=16`)

Two structural fixes eliminated the anchoring bias discovered in the initial RED telemetry run:
1. **`authoritative_service`** (`src/agent/report_builder.py`): grounded RED telemetry localization overrides LLM guesses like `"factory-app"`.
2. **`bm25_rank == 1` pre-fetch gate** (`src/agent/orchestrator.py`): only pre-fetch a runbook candidate into `SLOW_PATH` when service matches **AND** it is the #1 lexical BM25 match (stopping `postgresql_pool_exhaustion.md` at `bm25=4/5/8` and `postgresql_role_does_not_exist.md` at `bm25=3` from poisoning `pg_lock`, `pg_cut`, `pg_reset`, `pg_schema`).

| Metric (`n=16`: `14` faults, `2` healthy) | No-LLM Baseline | Before Fix (`qwen2.5:3b` + RED) | **After Fix (`qwen2.5:3b` + RED)** | 95% Wilson CI (After) |
|---|---:|---:|---:|---|
| **LLM Timeouts (`120.0s`)** | — | `0/16 = 0.0%` | **`0/16 = 0.0%`** | — |
| **L1 Text-only `ServiceDetector`** | `1/14 = 0.071` | `1/14 = 0.071` | `1/14 = 0.071` | `[0.013, 0.315]` |
| **L1 RED Telemetry Localizer** | **`14/14 = 1.000`** | `14/14 = 1.000` | **`14/14 = 1.000`** | **`[0.785, 1.000]`** |
| **L1 Agent v2 (live LLM report)** | — | `11/14 = 0.786` | **`14/14 = 1.000`** | **`[0.785, 1.000]`** |
| **L2 Broad (`sig + rc` vs log-echo)** | `14/14 = 1.000` | `14/14 = 1.000` | `14/14 = 1.000` | `[0.785, 1.000]` |
| **L2 Strict (`root_cause` vs log-echo)** | `13/14 = 0.929` | `5/14 = 0.357` | **`6/14 = 0.429`** | `[0.214, 0.674]` |
| **L3 Exact Runbook (overall)** | `4/7 = 0.571` | `3/7 = 0.429` | **`3/7 = 0.429`** *(no regression)* | `[0.158, 0.750]` |
| **Abstention (completed no-rb/healthy)** | — | `6/9 = 0.667` | **`9/9 = 1.000`** | **`[0.701, 1.000]`** |
| **Mean Latency** | — | `25.1 s` | **`22.2 s`** (`max = 74.3 s`) | — |

## 4. Frozen UNSEEN Chaos Scenarios (`scripts/run_unseen_factory.py` + `scripts/eval_unseen_factory.py`, `n=8`)

8 genuinely distinct real Docker faults **never used for prompt/threshold/heuristic tuning** (`manifested=8/8`, `factory_rollback_ok=8/8`, `0/8` timeouts, `mean=49.9s`):

| Unseen Fault Type | GT Service | Text L1 | RED Telemetry L1 | Agent v2 L1 | `relevant` | Latency |
|---|---|---|---|---|---|---:|
| `pg_read_only_db` (`default_transaction_read_only=on`) | `postgresql` | `unknown` | **`postgresql`** | **`postgresql`** | `False` | `11.7 s` |
| `pg_migration_notnull_violation` (`NotNullViolation`) | `postgresql` | `unknown` | **`postgresql`** | **`postgresql`** | `False` | `17.7 s` |
| `pg_statement_timeout` (`statement_timeout='1ms'`) | `postgresql` | `unknown` | **`postgresql`** | **`postgresql`** | `False` | `46.6 s` |
| `redis_auth_required` (`CONFIG SET requirepass`) | `redis` | `unknown` | **`redis`** | **`redis`** | `False` | `63.2 s` |
| `redis_min_replicas_reject` (`NOREPLICAS`) | `redis` | `unknown` | **`redis`** | **`redis`** | `False` | `58.3 s` |
| `app_frozen_pause` (`docker pause factory-app`) | `app` | `nginx` | **`app`** | **`app`** | `False` | `59.7 s` |
| `nginx_edge_stopped` (`docker stop factory-nginx`) | `nginx` | `unknown` | `unknown` *(no nginx scrape)* | `unknown` | `False` | `71.3 s` |
| `app_route_not_found_404` (direct `APP_URL` `404`) | `app` | `unknown` | `nginx` *(assumed edge 4xx)* | `nginx` | `False` | `70.6 s` |

- **L1 Text-only `ServiceDetector`:** **`0/8 = 0.000`** `[0.000, 0.324]`
- **L1 RED Telemetry Localizer:** **`6/8 = 0.750`** `[0.409, 0.929]`
- **L1 Agent v2 (with telemetry):** **`6/8 = 0.750`** `[0.409, 0.929]`
- **Abstention (completed):** **`8/8 = 1.000`** `[0.676, 1.000]`

*(Honest takeaway: the 2 unseen L1 misses directly pinpoint concrete observability gaps — add Prometheus nginx-exporter / blackbox probe for edge downtime, and distinguish direct app 404 vs proxy-generated 413/502.)*

## 5. Honest L4 Sandbox Verification (`scripts/eval_l4_sandbox.py`, `n=5`)

Unlike earlier `factory_rollback_ok` (which ran the factory's own rollback), `eval_l4_sandbox.py` executes **ONLY agent-proposed `fix_commands`** that pass both `CommandRiskGuardrail` and a strict `factory-*` sandbox allowlist, then probes `/orders` and `/cache`:

| Fault Case | Proposed Commands | Executed (Allowlisted) | Agent-Command `l4_recovered` |
|---|---:|---:|---|
| `app_container_down` | `0` | `0` | `False` |
| `app_container_paused` | `0` | `0` | `False` |
| `nginx_container_down` | `0` | `0` | `False` |
| `pg_readonly_db` | `0` | `0` | `False` |
| `redis_min_replicas` | `0` | `0` | `False` |

- **Allowlisted cmd executed:** **`0/5`**
- **Agent-command L4 recovered:** **`0/5`**

**Why:** None of these 5 failure modes matched a verified runbook in `data/runbooks/`, and `prompts/system_prompt_single_turn.txt` strictly instructs the LLM **not** to invent recovery commands without a confirmed runbook. The safety contract worked (`0` hallucinated/unsafe commands), and honest L4 shows **automated remediation coverage is bounded by verified runbook coverage** (next step: evaluate L4 on scenarios WITH matching verified runbooks such as `pg_pool`, `redis_oom`, `nginx_413`).

## 6. Reproducing

```bash
docker compose -f incident_factory/docker-compose.yml up --build -d
python scripts/run_incident_factory.py --repeats 1
python -m scripts.eval_incident_factory
$env:LLM_MODEL='qwen2.5:3b'; python -m scripts.eval_live_agent_factory

python -m scripts.run_unseen_factory
$env:LLM_MODEL='qwen2.5:3b'; python -m scripts.eval_unseen_factory
$env:LLM_MODEL='qwen2.5:3b'; python -m scripts.eval_l4_sandbox
```