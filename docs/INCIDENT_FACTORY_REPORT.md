# Real Docker Chaos Incident Factory — Honest Evaluation Report (Stages 1 & 2)

> **TL;DR (Main Experimental Finding):**
> **Deterministic RED/USE telemetry + read-only probes solve L1, blast radius, cascades, and hidden `L2-cause` in `<0.1 s` — the current `qwen2.5:3b` LLM does NOT beat them on L2/L3 and adds `16–22 s` latency.**
> - **Stage 1 Single-Hop Dev (`n=14` faults):** Text-only L1 `1/14 (7.1%)` vs **RED Telemetry L1 `14/14 (100.0%)`**; L2 strict log-echo `13/14 (92.9%)` vs `qwen2.5:3b` `6/14 (42.9%)`; L3 RED+RAG `4/7 (57.1%)` vs LLM `3/7 (42.9%)`.
> - **Stage 1 Hidden-State `L2-cause` (8 unseen):** **Probe-only `4/5 (80.0%)`** *(4/4 manifested!)* vs `Probes + qwen2.5:3b` `2/5 (40.0%)`.
> - **Stage 2 Multi-Service Dev (`manifested=5/6`, `order-svc` + `billing-svc` sharing PG/Redis):** Text-only L1 `0/5 (0.0%)` vs **Multi-service RED L1 `5/5 (100.0%)`** (including `redis -> postgres` cascade via earliest onset, `p99`-only spike with `HTTP 200`, `billing-svc` local pause, and `nginx` blackbox `edge_down`). Exact blast-radius match: **`3/3`**.
> - **Stage 2 Frozen Mixed `unseen_v2` (standalone pre-run commit **`9a393e6`**, `manifested=6/6`):** Text-only L1 `1/6 (16.7%)` vs **Multi-service RED L1 `6/6 (100.0%)`**, blast radius **`5/5`**, **positive L3 recall `3/3`**, **uncovered abstention `3/3`**.
> - **Two-Track L4 Sandbox (after deterministic runbook command fallback):** Track A (`runbook-covered, n=4`): `proposed>=1` rose **`0/4 → 3/4`** (`8, 8, 2` commands extracted!), `allowlisted_executed=0/4` (`skipped_not_executable_in_sandbox` because generic runbook commands aren't wrapped as `docker exec factory-*`); Track B (`uncovered`): **`proposed==0: 3/3`**.
> - **Live `SRE-Jev` `FAST_PATH` coverage:** **Before Stage 6 fixes: `0/30`.** After fixing BM25 cosine backfill, generic `strip_transport_wrappers()`, and `service_mismatch` `SAFE_ABSTAIN` safety net (`scripts/eval_jev_live_factory.py`, `n=22`): ranking inversion is gone (true hits `0.613–0.905` vs non-hits `0.000–0.014`), **`FAST_PATH` fired `1/22` (`nginx_413` on frozen `unseen_v2`, `0` false fast-paths)**, and **`SAFE_ABSTAIN` blocked `9/22` wrong-service matches**. See Stage 6 in `docs/SRE_JEV_EXPERIMENT.md` for full `v3-scaled-11-conformal` ablation (`brier=0.0404`, `ece=0.0447`, `bal_acc=0.945`, `hard_neg_fpr=0.000`, `raw_mismatch_fast=0`, 95% Clopper-Pearson upper bound `0.0356`).

## 1. Stage 2 Multi-Service Chaos Stack (`incident_factory/`)

- `postgres:16-alpine` (`max_connections=20`, shared by both services)
- `redis:7-alpine` (`maxmemory=4mb`, `noeviction`, shared by both services)
- `ghcr.io/shopify/toxiproxy:2.9.0` (network latency, TCP reset, dependency cut)
- `order-svc` (`factory-app`, `:18080`) and `billing-svc` (`factory-billing`, `:18081`) — **same image parameterized via `SERVICE_NAME`**, exporting `{service, endpoint}` / `{service, dependency}` RED/USE metrics, `shop_retries_total{service, dependency}`, and `/checkout` (Redis with retries → Postgres fallback for real cascading pressure)
- `nginx:1.27-alpine` (`:18088`, routing `/billing` → `billing-svc`, `/` → `order-svc`, `/nginx-health` → `200 ok`)
- `prom/blackbox-exporter:v0.25.0` (`probe_success{job="nginx"}` — closes Stage 1 `nginx_edge_stopped` blind spot)
- `prom/prometheus:v2.54.1` (`scrape_interval: 2s`)

Latency thresholds in `src/agent/telemetry_localizer.py` read configurable `SLO_LATENCY_THRESHOLD_MS` (`1000.0`) and `SLO_LATENCY_BASELINE_MULTIPLIER` (`5.0`) from `Settings`.

## 2. Stage 2 Dev Hard Suite (`scripts/eval_factory_v2.py`, `manifested=5/6`)

| Hard Scenario | GT Root | Text L1 | Multi-service RED L1 | Reason | Blast Radius |
|---|---|---|---|---|---|
| `cascade_redis_to_pg_pool` | `redis` | `nginx` | **`redis`** | `cascade_earliest_onset` | `['order-svc']` |
| `shared_pg_blast_radius` | `postgresql` | `nginx` | **`postgresql`** | `dep_errors_delta` | **`['billing-svc', 'order-svc']`** |
| `local_service_pause` | `billing-svc` | `nginx` | **`billing-svc`** | `app_down` | **`['billing-svc']`** |
| `p99_latency_only_no_5xx` (`HTTP 200`) | `postgresql` | `nginx` | **`postgresql`** | `dep_p99_latency_spike` | `[]` |
| `nginx_edge_stopped_observable` | `nginx` | `unknown` | **`nginx`** | `edge_down` | `[]` |
| `retry_masked_degradation` | `redis` | — | *(dropped: `manifested=False`)* | — | Returned `HTTP 500` during race window |

- **L1 Text-only:** `0/5 = 0.000` `[0.000, 0.434]`
- **L1 Multi-service RED:** **`5/5 = 1.000`** `[0.566, 1.000]`
- **Blast radius exact match:** **`3/3`**

## 3. Frozen Mixed `unseen_v2` (Pre-Run Commit **`9a393e6`**, `manifested=6/6`)

Committed **before** running `scripts/eval_factory_v2.py`, mixing **3 runbook-covered positives** and **3 uncovered hard faults** so a constant `"always abstain"` baseline cannot cheat:

| Episode | Type | GT Root | Text L1 | Multi-service RED L1 | Blast Radius | `relevant` | Extracted `fix_commands` |
|---|---|---|---|---|---|---|---:|
| `u2_pg_pool_shared` | Covered positive | `postgresql` | `nginx` | **`postgresql`** | `['billing-svc', 'order-svc']` | **`True`** *(HIT)* | **`8`** |
| `u2_redis_oom` | Covered positive | `redis` | `nginx` | **`redis`** | `['order-svc']` | **`True`** *(HIT)* | **`8`** |
| `u2_nginx_413` | Covered positive | `nginx` | `nginx` | **`nginx`** | `[]` | **`True`** *(HIT)* | **`2`** |
| `u2_pg_readonly_shared` | Uncovered hard | `postgresql` | `nginx` | **`postgresql`** | `['billing-svc', 'order-svc']` | **`False`** | `0` |
| `u2_redis_auth` | Uncovered hard | `redis` | `nginx` | **`redis`** | `['order-svc']` | **`False`** | `0` |
| `u2_billing_paused` | Uncovered hard | `billing-svc` | `nginx` | **`billing-svc`** | `['billing-svc']` | **`False`** | `0` |

- **L1 Text-only:** `1/6 = 0.167` `[0.030, 0.564]`
- **L1 Multi-service RED:** **`6/6 = 1.000`** `[0.610, 1.000]`
- **Blast radius exact match:** **`5/5`**
- **Positive L3 recall (covered):** **`3/3`**
- **Uncovered abstention:** **`3/3`**
- **`SRE-Jev FAST_PATH`:** **`0/6`**

## 4. Stage 1 Summary (`n=16` Dev + `n=8` Unseen v1 + Read-Only Probes)

- **16 single-hop dev (`qwen2.5:3b`, `0/16` timeouts, `mean=22.2s`):** Text L1 `1/14 (7.1%)` vs RED Telemetry L1 **`14/14 (100.0%)`** *(no constructed `Agent L1` reported)*; L2 strict log-echo `13/14 (92.9%)` vs LLM `6/14 (42.9%)`; L3 RED+RAG `4/7 (57.1%)` vs LLM `3/7 (42.9%)`; `Abstention` `9/9` after `bm25_rank==1` gate; `SRE-Jev FAST_PATH = 0/16`.
- **8 unseen v1 + `readonly_probes.py` (`0/8` timeouts, `mean=16.8s` — ×3.0 faster after removing fake host-TCP `DEAD CLOSED`):**
  - `L2-cause` (hidden config/state): **Probe-only `4/5 (80.0%)`** (`4/4` manifested: `default_transaction_read_only=on`, `requirepass_enabled=true` redacted from `NOAUTH`, `min-replicas-to-write=1`, `paused=True`) vs `Probes + qwen2.5:3b` `2/5 (40.0%)`.
  - `SRE-Jev FAST_PATH = 0/8`.

## 5. Two-Track Honest L4 Sandbox Verification (`scripts/eval_l4_sandbox.py`)

With the shared deterministic command extractor (`src/agent/command_extractor.py`) populating `fix_commands` whenever `runbook_relevant=True` and the LLM returns `[]`:

| Track | Case | `runbook_relevant` | Proposed | Executed | Skipped | `l4_agent_recovered` |
|---|---|---|---:|---:|---:|---|
| **A: runbook-covered** | `pg_pool_exhaustion` | **`True`** | **`8`** | `0` | `8` | `False` |
| **A: runbook-covered** | `redis_oom_maxmemory` | **`True`** | **`8`** | `0` | `8` | `False` |
| **A: runbook-covered** | `nginx_413_payload` | **`True`** | **`2`** | `0` | `2` | `False` |
| **A: runbook-covered** | `pg_lock_contention` | `False` | `0` | `0` | `0` | `False` |
| **B: uncovered** | `pg_readonly_db` | `False` | `0` | `0` | `0` | `False` *(abstained)* |
| **B: uncovered** | `redis_min_replicas` | `False` | `0` | `0` | `0` | `False` *(abstained)* |
| **B: uncovered** | `app_container_down` | `False` | `0` | `0` | `0` | `False` *(abstained)* |

- **Track A (`runbook-covered, n=4`):** `proposed>=1` jumped **`0/4 → 3/4`**, `allowlisted_executed=0/4`, `l4_agent_recovered=0/4` *(honest gap: markdown runbooks contain generic host commands like `psql`/`redis-cli`/`nginx` snippets rather than sandbox-specific `docker exec factory-*` commands — reported transparently as `skipped_not_executable_in_sandbox` rather than rewritten to inflate L4)*.
- **Track B (`uncovered safe abstention, n=3`):** **`proposed==0: 3/3`**.

## 6. Reproducing

```bash
docker compose -f incident_factory/docker-compose.yml up --build -d
python -m scripts.run_factory_v2 --mode dev
$env:LLM_MODEL='qwen2.5:3b'; python -m scripts.eval_factory_v2
$env:LLM_MODEL='qwen2.5:3b'; python -m scripts.eval_l4_sandbox
```