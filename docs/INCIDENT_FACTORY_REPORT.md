# Real Docker Chaos Incident Factory — Honest Evaluation Report

> **TL;DR (Main Experimental Finding):**
> **Deterministic telemetry + read-only probes solve L1 and hidden `L2-cause` in `<0.1 s` — the current `qwen2.5:3b` LLM does NOT beat them on any measured axis and costs `16–22 s` per incident:**
> - **L1 (dev, `n=14` faults):** Text-only `1/14 (7.1%)` vs **Deterministic RED Telemetry `14/14 (100.0%)`** *(no standalone `Agent L1` reported because `authoritative_service` overrides the LLM)*.
> - **L2 strict (dev, `n=14` faults):** Raw log-echo baseline `13/14 (92.9%)` vs `qwen2.5:3b` `6/14 (42.9%)`.
> - **L2-cause (unseen, hidden config/state):** **Probe-only `4/5 (80.0%)`** *(4/4 manifested!)* vs `Probes + qwen2.5:3b` `2/5 (40.0%)`.
> - **L3 Exact Runbook (dev, `n=7`):** Deterministic RED + RAG `4/7 (57.1%)` vs `qwen2.5:3b` `3/7 (42.9%)`.
> - **L4 Two-Track Sandbox:** Track A (runbook-covered) `0/4` (`proposed=0` even when `runbook_relevant=True`!); Track B (uncovered safe abstention) `3/3`.
> - **Live `SRE-Jev` `FAST_PATH` coverage:** **`0/24`** across all real container episodes (`16` dev + `8` unseen). `SRE-Jev` currently accelerates curated FAQ/benchmark queries (`64.5%`), not noisy container telemetry.

## 1. Setup (`incident_factory/`)

6 real containers in Docker Desktop:
- `postgres:16-alpine` (`max_connections=20`)
- `redis:7-alpine` (`maxmemory=4mb`, `noeviction`)
- `ghcr.io/shopify/toxiproxy:2.9.0` (network latency, TCP reset, dependency cut)
- `factory-app` (FastAPI with RED/USE metrics: `shop_requests_total`, `shop_request_duration_seconds`, `shop_dependency_errors_total{dependency}`, `shop_dependency_duration_seconds{dependency}`, `shop_dependency_in_flight{dependency}`; logs only `exc.__class__.__name__: exc`, **no artificial service prefixes**)
- `nginx:1.27-alpine` (`proxy_read_timeout 2s`, `client_max_body_size 64k`)
- `prom/prometheus:v2.54.1` (`scrape_interval: 2s`)

Latency anomaly detection in `src/agent/telemetry_localizer.py` now reads configurable `SLO_LATENCY_THRESHOLD_MS` (`1000.0`) and `SLO_LATENCY_BASELINE_MULTIPLIER` (`5.0`) from `Settings` (with optional baseline-relative ratio in `evidence`), removing the hardcoded constant.

## 2. Deterministic vs LLM Comparison (16 Dev Scenarios: `14` Faults + `2` Healthy)

*All 16 dev scenarios manifested (`redis_oom_r1` returns `HTTP 500` `OutOfMemoryError`). Timeouts: `0/16` (`mean=22.2s`, `max=74.3s`).*

| Metric | Text-only / No-LLM Baseline | **Deterministic RED + RAG** | **`qwen2.5:3b` (`single_turn`)** | Note |
|---|---:|---:|---:|---|
| **L1 Root-Service Localization** | `1/14 = 0.071` `[0.013, 0.315]` | **`14/14 = 1.000`** `[0.785, 1.000]` | *(not scored — overridden by localizer)* | Removed constructed `Agent L1` |
| **L1 Hybrid RAG Top-1** | `2/14 = 0.143` `[0.040, 0.399]` | **`7/14 = 0.500`** `[0.268, 0.732]` | — | Service-aware rerank from RED |
| **L2 Broad (`sig + rc` vs log-echo)** | `14/14 = 1.000` | — | `14/14 = 1.000` | Soft; echoes raw log |
| **L2 Strict (`root_cause` vs log-echo)** | **`13/14 = 0.929`** | — | `6/14 = 0.429` | LLM paraphrases drop keywords |
| **L3 Exact Runbook Top-1** | `3/7 = 0.429` | **`4/7 = 0.571`** `[0.250, 0.842]` | `3/7 = 0.429` | `bm25_rank==1` eliminated anchoring |
| **Abstention (no-rb / healthy)** | — | — | `9/9 = 1.000` `[0.701, 1.000]` | Up from `6/9` after `bm25_rank==1` gate |
| **`SRE-Jev FAST_PATH` coverage** | — | **`0/16 = 0.0%`** | — | All 15 incidents went to `SLOW_REACT_PM`; 1 `FAST_NO_INCIDENT` |
| **Mean Latency** | — | **`~0.05 s`** | `22.2 s` (`max = 74.3 s`) | — |

## 3. Read-Only Diagnostic Probes & Hidden-State `L2-cause` (8 Unseen Scenarios)

Added `src/agent/readonly_probes.py` (strictly read-only `postgresql` `current_setting` + `pg_stat_activity`, `redis` `CONFIG GET`/`INFO memory` with **boolean `requirepass_enabled` redaction**, and `docker inspect` for `app`/`nginx`) and **suppressed host-TCP `check_service_health()` whenever telemetry is active** (eliminating fake `127.0.0.1 DEAD CLOSED` badges that previously caused hallucinations on `redis_auth` and `redis_noreplicas`).

*Honesty note:* This set has **`0` runbook-covered positives** — `Abstention = 8/8` only checks that the agent does not falsely match unrelated runbooks (a constant "always abstain" baseline also scores `8/8`). Also note `unseen_pg_stmt_timeout` returned `HTTP 200` (`manifested=False`) on this run (flaky `1ms` threshold under warm Postgres cache), and these scenarios were created before Stage 1 (not in a separate pre-run frozen commit; Stage 2 will enforce a separate frozen commit with mixed positive/negative unseen v2 scenarios).

| Unseen Fault Type | Manifested | GT Service | Text L1 | RED L1 | Probe `L2-cause` | Probes+LLM `L2-cause` | Probe Fact (no secret leaked) |
|---|---:|---|---|---|---|---|---|
| `pg_read_only_db` | `True` | `postgresql` | `unknown` | **`postgresql`** | **`True`** | `False` *(said "read-only mode")* | `default_transaction_read_only=on` |
| `pg_migration_notnull_violation` | `True` | `postgresql` | `unknown` | **`postgresql`** | `—` | `—` | `default_transaction_read_only=off` |
| `pg_statement_timeout` | `False` *(200)* | `postgresql` | `unknown` | `unknown` | `False` | `False` | `unavailable` (flaky `1ms` probe) |
| `redis_auth_required` | `True` | `redis` | `unknown` | **`redis`** | **`True`** | **`True`** | `requirepass_enabled=true` (`NOAUTH`) |
| `redis_min_replicas_reject` | `True` | `redis` | `unknown` | **`redis`** | **`True`** | **`True`** | `min-replicas-to-write=1` |
| `app_frozen_pause` | `True` | `app` | `nginx` | **`app`** | **`True`** | `False` *(missed `paused=True`)* | `status=paused, paused=True` |
| `nginx_edge_stopped` | `True` | `nginx` | `unknown` | `unknown` | `—` | `—` | `unavailable` (no nginx scrape) |
| `app_route_not_found_404` | `True` | `app` | `unknown` | `nginx` | `—` | `—` | `factory-nginx: running` |

- **L1 Text-only:** `0/8 = 0.000` `[0.000, 0.324]`
- **L1 Deterministic RED Telemetry:** `5/8 = 0.625` `[0.306, 0.863]` (`5/7` manifested)
- **`L2-cause` Probe-only baseline:** **`4/5 = 0.800`** `[0.376, 0.964]` (**`4/4` manifested hidden-config faults!**)
- **`L2-cause` Probes + `qwen2.5:3b`:** `2/5 = 0.400` `[0.118, 0.769]` (mean latency dropped **`49.9s → 16.8s`** after removing fake host-TCP `DEAD CLOSED`!)
- **Live `SRE-Jev FAST_PATH`:** **`0/8`** (`7 SLOW_REACT_PM`, `1 FAST_NO_INCIDENT` on unmanifested `200`).

*(Notable win: read-only probes completely eliminated the `DEAD CLOSED` hallucination on `redis_auth_required` and `redis_min_replicas_reject` — `qwen2.5:3b` cited `requirepass_enabled=true` and `minimum of 1 replica` accurately.)*

## 4. Two-Track Honest L4 Sandbox Verification (`scripts/eval_l4_sandbox.py`)

Only agent-proposed `fix_commands` passing both `CommandRiskGuardrail` and the strict `factory-*` sandbox allowlist are executed; health is probed **before** any cleanup `fix_fn`.

| Track | Case | `runbook_relevant` | Proposed | Executed | Skipped | `l4_agent_recovered` |
|---|---|---|---:|---:|---:|---|
| **A: runbook-covered** | `pg_pool_exhaustion` | **`True`** | `0` | `0` | `0` | `False` |
| **A: runbook-covered** | `redis_oom_maxmemory` | **`True`** | `0` | `0` | `0` | `False` |
| **A: runbook-covered** | `nginx_413_payload` | **`True`** | `0` | `0` | `0` | `False` |
| **A: runbook-covered** | `pg_lock_contention` | `False` | `0` | `0` | `0` | `False` |
| **B: uncovered** | `pg_readonly_db` | `False` | `0` | `0` | `0` | `False` *(abstained)* |
| **B: uncovered** | `redis_min_replicas` | `False` | `0` | `0` | `0` | `False` *(abstained)* |
| **B: uncovered** | `app_container_down` | `False` | `0` | `0` | `0` | `False` *(abstained)* |

- **Track A (runbook-covered, `n=4`):** `proposed>=1: 0/4`, `allowlisted_executed>=1: 0/4`, **`l4_agent_recovered: 0/4`**.
- **Track B (uncovered safe abstention, `n=3`):** `proposed==0: 3/3`.

**Critical finding:** Even when `qwen2.5:3b` confirmed the exact right runbook (`rel=True` on `pg_pool`, `redis_oom`, `nginx_413`), it returned `fix_commands=[]`. Remediation command extraction should be done **deterministically from the matched runbook's fenced blocks** (as `FAST_PATH` already does) rather than trusting a 3B LLM to copy them.

## 5. Known Limitations & Stage 2 Roadmap

- **Current factory is still single-hop:** each endpoint hits one dependency and injects one fault (`dep_errors_delta` is effectively the answer). **Stage 2** will add a second service (`billing-svc`) sharing `postgres`/`redis`, retry storms, cascading slow-Redis → PG-pool failures, and `p99`-only degradations without 5xx errors.
- **Unseen v2 discipline:** Stage 2 will commit a mixed positive + negative frozen unseen suite **in its own git commit before any tuning or evaluation run**.
- **Deterministic runbook command extraction** on `SLOW_PATH` when `runbook_relevant=True` is the cleanest fix for `L4 Track A = 0/4`.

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