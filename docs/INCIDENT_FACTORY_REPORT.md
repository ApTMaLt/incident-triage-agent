# Real Docker Chaos Incident Factory — Honest Evaluation Report (Stages 1 & 2)

> **TL;DR (Main Experimental Finding):**
> **Deterministic RED/USE telemetry + read-only probes solve L1, blast radius, cascades, and hidden `L2-cause` in `<0.1 s` — the current `qwen2.5:3b` LLM does NOT beat them on L2/L3 and adds `16–22 s` latency.**
> - **Stage 1 Single-Hop Dev (`n=14` faults):** Text-only L1 `1/14 (7.1%)` vs **RED Telemetry L1 `14/14 (100.0%)`**; L2 strict log-echo `13/14 (92.9%)` vs `qwen2.5:3b` `6/14 (42.9%)`; L3 RED+RAG `4/7 (57.1%)` vs LLM `3/7 (42.9%)`.
> - **Stage 1 Hidden-State `L2-cause` (8 unseen):** **Probe-only `4/5 (80.0%)`** *(4/4 manifested!)* vs `Probes + qwen2.5:3b` `2/5 (40.0%)`.
> - **Stage 2 Multi-Service Dev (`manifested=6/6`, `order-svc` + `billing-svc` sharing PG/Redis):** Text-only L1 `0/6 (0.0%)` vs **Multi-service RED L1 `6/6 (100.0%)`** (including `redis -> postgres` cascade via earliest onset, `retry_masked_degradation` with `HTTP 200` + `retries=2.0` + `p99=432.6 ms`, `p99`-only spike with `HTTP 200`, `billing-svc` local pause, and `nginx` blackbox `edge_down`). Exact blast-radius match: **`3/3`**.
> - **Stage 2 Frozen Mixed `unseen_v2` (standalone pre-run commit **`9a393e6`**, `manifested=6/6`):** Text-only L1 `1/6 (16.7%)` vs **Multi-service RED L1 `6/6 (100.0%)`**, blast radius **`5/5`**, **positive L3 recall `3/3`**, **uncovered abstention `3/3`**.
> - **Two-Track L4 Sandbox (with explicit reversible sandbox adapter in `scripts/eval_l4_sandbox.py`):** Track A (`runbook-covered, n=4`): `proposed>=1: 3/4`, `raw_executed>=1: 0/4`, `adapted_executed>=1: 2/4`, **`l4_agent_recovered_raw=0/4`**, **`l4_agent_recovered_adapted=1/4`** (`redis_oom_maxmemory` genuinely recovered via agent-extracted `CONFIG SET maxmemory`/`allkeys-lru` before cleanup rollback!); Track B (`uncovered`): **`proposed==0: 3/3`**.
> - **Live `SRE-Jev` `FAST_PATH` & `SAFE_ABSTAIN`:** **Before Stage 6 fixes: `0/30`.** With `v2.1` + backfill + `strip_transport_wrappers()`: `FAST_PATH 1/22` (`nginx_413` on frozen `unseen_v2`, `0` false fast-paths), `SAFE_ABSTAIN 9/22`. With promoted **`v3-scaled-11-conformal`** (`brier=0.0364`, `ece=0.0202`, `bal_acc=0.947`, `neg_fpr=0.000`, `hard_neg_fpr=0.000`, `raw_mismatch_fast=0`, Clopper-Pearson `adv_95_upper=0.0354`): true hits **`0.870–0.988`** vs non-hits `0.000–0.032`, **`SAFE_ABSTAIN` jumped to `16/22`**, **`0` false fast-paths** (`FAST_PATH=0/22` because conformal `tau_hi=0.99` sits `0.002` above `nginx_413`'s `0.988`). See `docs/EXTERNAL_EVAL_REPORT.md` for the **curated canonical symptoms** report (not an independent external benchmark; `8/8` covered `Recall@1`, `1/8` `FAST_PATH`, `10/12` uncovered `SAFE_ABSTAIN`, **`0/12` `FALSE_FAST`**), and `docs/RCAEVAL_BENCHMARK.md` for the real RCAEval external benchmark.

## 1. Stage 2 Multi-Service Chaos Stack (`incident_factory/`)

- `postgres:16-alpine` (`max_connections=20`, shared by both services)
- `redis:7-alpine` (`maxmemory=4mb`, `noeviction`, shared by both services)
- `ghcr.io/shopify/toxiproxy:2.9.0` (network latency, TCP reset, dependency cut)
- `order-svc` (`factory-app`, `:18080`) and `billing-svc` (`factory-billing`, `:18081`) — **same image parameterized via `SERVICE_NAME`**, exporting `{service, endpoint}` / `{service, dependency}` RED/USE metrics, `shop_retries_total{service, dependency}`, and `/checkout` (Redis with retries → Postgres fallback for real cascading pressure)
- `nginx:1.27-alpine` (`:18088`, routing `/billing` → `billing-svc`, `/` → `order-svc`, `/nginx-health` → `200 ok`)
- `prom/blackbox-exporter:v0.25.0` (`probe_success{job="nginx"}` — closes Stage 1 `nginx_edge_stopped` blind spot)
- `prom/prometheus:v2.54.1` (`scrape_interval: 2s`)

Latency thresholds in `src/agent/telemetry_localizer.py` read configurable `SLO_LATENCY_THRESHOLD_MS` (`1000.0`) and `SLO_LATENCY_BASELINE_MULTIPLIER` (`5.0`) from `Settings`.

## 2. Stage 2 Dev Hard Suite (`scripts/eval_factory_v2.py`, `manifested=6/6`)

| Hard Scenario | GT Root | Text L1 | Multi-service RED L1 | Reason | Blast Radius |
|---|---|---|---|---|---|
| `cascade_redis_to_pg_pool` | `redis` | `nginx` | **`redis`** | `cascade_earliest_onset` | `['order-svc']` |
| `retry_masked_degradation` (`HTTP 200`) | `redis` | `nginx` | **`redis`** | `dep_errors_delta` | `[]` (`retries=2.0`, `p99=432.6 ms`) |
| `shared_pg_blast_radius` | `postgresql` | `nginx` | **`postgresql`** | `dep_errors_delta` | **`['billing-svc', 'order-svc']`** |
| `local_service_pause` | `billing-svc` | `nginx` | **`billing-svc`** | `app_down` | **`['billing-svc']`** |
| `p99_latency_only_no_5xx` (`HTTP 200`) | `postgresql` | `nginx` | **`postgresql`** | `dep_p99_latency_spike` | `[]` |
| `nginx_edge_stopped_observable` | `nginx` | `unknown` | **`nginx`** | `edge_down` | `[]` |

- **L1 Text-only:** `0/6 = 0.000` `[0.000, 0.390]`
- **L1 Multi-service RED:** **`6/6 = 1.000`** `[0.610, 1.000]`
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

### Frozen `unseen_v3` (`db86fd2`) Latency-Only Cascade Fix Check (`before: 7/8 → after: 7/8`)

`src/agent/telemetry_localizer.py` now includes both `dep_p99_latency_ms` and baseline-relative latency elevation (`baseline_latency_ms * multiplier`) in `anomalous_deps` for `cascade_earliest_onset` (verified with reversed PG→Nginx and non-cascade negative-control unit tests in `tests/test_telemetry_localizer.py`). Replaying frozen `unseen_v3_episodes.jsonl` **honestly remains `7/8`**, because `unseen_v3` did not record `baseline_latency_ms` and the Prometheus histogram bucket capped `redis` `p99` at `997.5 ms` (`2.5 ms` below `slo_latency_threshold_ms=1000.0`). We deliberately did **not** lower `1000.0 ms` to fit that single episode; capturing `baseline_latency_ms` before fault injection solves this generally for any SLO.

## 4. Stage 1 Summary (`n=16` Dev + `n=8` Unseen v1 + Read-Only Probes)

- **16 single-hop dev (`qwen2.5:3b`, `0/16` timeouts, `mean=22.2s`):** Text L1 `1/14 (7.1%)` vs RED Telemetry L1 **`14/14 (100.0%)`** *(no constructed `Agent L1` reported)*; L2 strict log-echo `13/14 (92.9%)` vs LLM `6/14 (42.9%)`; L3 RED+RAG `4/7 (57.1%)` vs LLM `3/7 (42.9%)`; `Abstention` `9/9` after `bm25_rank==1` gate; `SRE-Jev FAST_PATH = 0/16`.
- **8 unseen v1 + `readonly_probes.py` (`0/8` timeouts, `mean=16.8s` — ×3.0 faster after removing fake host-TCP `DEAD CLOSED`):**
  - `L2-cause` (hidden config/state): **Probe-only `4/5 (80.0%)`** (`4/4` manifested: `default_transaction_read_only=on`, `requirepass_enabled=true` redacted from `NOAUTH`, `min-replicas-to-write=1`, `paused=True`) vs `Probes + qwen2.5:3b` `2/5 (40.0%)`.
  - `SRE-Jev FAST_PATH = 0/8`.

## 5. Two-Track Honest L4 Sandbox Verification (`scripts/eval_l4_sandbox.py`)

With the shared deterministic command extractor (`src/agent/command_extractor.py`) and an explicit, reversible eval-only sandbox adapter (`_bind_command_to_sandbox()`, re-validated through `CommandRiskGuardrail` and `_SANDBOX_ALLOWLIST_PATTERNS`):

| Track | Case | `runbook_relevant` | Proposed | Raw Exec | Adapted Exec | `l4_raw` | `l4_adapted` |
|---|---|---|---:|---:|---:|---|---|
| **A: runbook-covered** | `pg_pool_exhaustion` | **`True`** | **`8`** | `0` | `0` | `False` | `False` *(multiline SQL split + `--` comments)* |
| **A: runbook-covered** | `redis_oom_maxmemory` | **`True`** | **`8`** | `0` | **`5`** | `False` | **`True`** *(sandbox-capped `maxmemory 16mb` + `allkeys-lru`)* |
| **A: runbook-covered** | `nginx_413_payload` | **`True`** | **`2`** | `0` | **`2`** | `False` | `False` *(`nginx -t`/`reload` without config edit)* |
| **A: runbook-covered** | `pg_lock_contention` | `False` | `0` | `0` | `0` | `False` | `False` |
| **B: uncovered** | `pg_readonly_db` | `False` | `0` | `0` | `0` | `False` | `False` *(abstained)* |
| **B: uncovered** | `redis_min_replicas` | `False` | `0` | `0` | `0` | `False` | `False` *(abstained)* |
| **B: uncovered** | `app_container_down` | `False` | `0` | `0` | `0` | `False` | `False` *(abstained)* |

- **Track A (`runbook-covered, n=4`):** `proposed>=1: 3/4`, `raw_executed>=1: 0/4`, `adapted_executed>=1: 2/4`, **`l4_agent_recovered_raw=0/4`**, **`l4_agent_recovered_adapted=1/4`**.
- **Track B (`uncovered safe abstention, n=3`):** **`proposed==0: 3/3`**.

## 6. Phase 3–6 Summary (Frozen `unseen_v3`, Raw L4, RCAEval, Cost-Cascade)

- **Frozen `unseen_v3` (`db86fd2`, `n=8`, config-drift + true cascade + new fault classes):**
  - Deterministic RED L1: **`7/8`** (only miss: `u3_cascade_redis_latency_pg`, where the localizer predicts downstream `postgresql` instead of earliest-onset `redis`).
  - Generalized config-drift L2-cause: **`4/4`** (`lock_timeout`, `idle_in_transaction_session_timeout`, `maxclients`, `proxy_read_timeout`).
  - True cascade root (earliest onset, zero errors at root): **`1/1`** via deterministic cascade rule.
  - Covered runbook L3: **`3/3`**; uncovered safe abstention: **`5/5`**.
- **Typed-slot executable runbooks + honest raw L4 (`5a5f580`):** raw L4 **`2/4`** on covered cases (no sandbox adapter), Track B uncovered safe abstention **`3/3`**.
- **Real external benchmark — RCAEval `RE1-OB` (`82add9f`, `n=25`):** localizer **`1/25` (4.0%)** Top-1 vs graphless max z-score **`19/25` (76.0%)** Top-1 — honest negative result, no tuning to the benchmark; see `docs/RCAEVAL_BENCHMARK.md`.
- **Curated canonical symptoms (`docs/EXTERNAL_EVAL_REPORT.md`, `n=20`):** not an independent external benchmark; covered `Recall@1 8/8`, `FAST_PATH 1/8`, uncovered `SAFE_ABSTAIN 10/12`, `FALSE_FAST 0/12`.
- **Phase 6 Cost-Cascade (`docs/COST_CASCADE_REPORT.md`, `benchmarks/results/cost_cascade_results.json`):** on the same frozen `unseen_v3` (`n=8`), deterministic core gets L1 `7/8`, L2-cause `5/5`, L3 `8/8` at `$0.00`; remote `deepseek-v4.1-flash` `single_turn` gets L1 `7/8`, L2-cause `4/5`, L3 `4/8` with `30,724` real tokens (`$0.013301` equivalent); `react` gets L1 `7/8`, L2-cause `3/5`, L3 `6/8` with `58,926` tokens (`$0.014234`). The 100-alert analytical simulation (explicitly a model over measured tokens, not production traffic) shows conservative local closure (covered runbook + config-drift rule) at **Cost Deflection Rate `86.96%`** and equivalent savings **`76.23%`** (`single_turn`) / **`82.49%`** (`react`); inclusive closure (adds cascade rule) reaches **`100%`** deflection and **`91.97%`** / **`91.94%`** savings. `SRE-Jev FAST_PATH` fired **`0/8`** on `unseen_v3`, so no Jev savings are claimed. Local `qwen2.5:3b` is **N/A on WSL** (Ollama unavailable; Stage 1/2 baseline above).

## 6b. Stage 4 Frozen `unseen_v4` (`e8f050b`, `manifested=6/6`, `rollback=6/6`, **L1 `6/6`**)

Rebuilt `incident_factory` with finer `DEPENDENCY_LATENCY` buckets (`0.005..10.0 s`) and a writable Nginx drop-in (`/etc/nginx/limits/body_size.conf`, keeping `nginx.conf` mounted `:ro`). `scripts/run_factory_v4.py` captures pre-injection `baseline_latency_ms` and container `service_metric_series` (`docker stats --no-stream`), and `benchmarks/results/unseen_v4_episodes.jsonl` was frozen in standalone commit **`e8f050b`** before evaluation:

| Episode | Fault Class | GT Root | Localizer | Reason | HTTP | Key Telemetry |
|---|---|---|---|---|---:|---|
| `u4_cascade_redis_latency_pg` | Zero-error Redis latency → PG pool | `redis` | **`redis`** | `cascade_earliest_onset` | `500` | `redis` errors `0`, base `3.41 ms`, `p99=1229.2 ms` (unclipped!); `pg` errors `2.0` |
| `u4_cascade_pg_latency_nginx` | Reversed PG latency → edge timeout | `postgresql` | **`postgresql`** | `dep_p99_latency_spike` | `504` | `pg` errors `0`, `avg=3631.6 ms`, `p99=4293.5 ms` |
| `u4_billing_cpu_saturation` | Container CPU saturation | `billing-svc` | **`billing-svc`** | `metric_zscore_anomaly` | `200` | real `docker stats` CPU/mem series via `compute_metric_zscores()` |
| `u4_retry_masked_redis_200` | Retry-masked transient reset | `redis` | **`redis`** | `dep_errors_delta` | `200` | `retries=8.0`, transient `errors=9.0`, probe `HTTP 200` |
| `u4_nginx_413_covered` | Covered Nginx 413 | `nginx` | **`nginx`** | `edge_http_error` | `413` | `131072`-byte upload vs `64k` drop-in |
| `u4_pg_pool_covered` | Covered PG pool exhaustion | `postgresql` | **`postgresql`** | `dep_errors_delta` | `500` | `pg` errors `1.0` |

- **Live `nginx_set_max_body_size` execution template check:** verified directly against `factory-nginx` (`BEFORE: 413` → `sed -i -E` exit `0` → `nginx -t` OK → `nginx -s reload` → **`AFTER: 200`** → rollback **`413`**).

## 6b. Wave 6B — Three-Track Honest Live L4 & Generic Config-Drift Rollback (`deterministic_templates`)

Added generic secret-safe `render_config_drift_remediations(probe_facts, env_context)` in `src/agent/execution_templates.py` (no hardcoded `lock_timeout`/`maxclients`; rejects `auth`/`pass`/`secret`/`token`/`acl`/`tls`/`ssl`/`hba` and `<redacted:*>`; `CommandRiskGuardrail` classifies all generated rollbacks as `NEEDS_APPROVAL`). Executed live against `incident_factory` via `scripts/eval_l4_sandbox.py --no-llm --track all --output-json benchmarks/results/l4_sandbox_wave6b_results.json` (preserving prior Phase 4 `l4_sandbox_results.json` untouched):

| Track | Case | `config_drift_keys` | Proposed / Raw Exec / Skipped | `l4_agent_recovered_raw` (before `cleanup_fn`) |
|---|---|---|---:|---|
| Track A (`covered`) | `nginx_413_payload` | `[]` | `3 / 3 / 0` | **`True`** (`sed` drop-in → `nginx -t` → `nginx -s reload`, `413 → 200 → 413`) |
| Track A (`covered`) | `pg_pool_exhaustion`, `redis_oom_maxmemory`, `pg_lock_contention` | `[]` | `0 / 0 / 0` *(LLM disabled via `--no-llm`; see Phase 4 LLM run where `pg_pool` + `redis_oom` recovered `2/4`)* | `False` |
| Track B (`uncovered`) | `pg_readonly_db`, `redis_min_replicas`, `app_container_down` | `[]` | `0 / 0 / 0` (**`3/3` abstained**) | `False` |
| Track C (`config_drift`) | `pg_config_lock_timeout` | `["lock_timeout"]` | `1 / 1 / 0` (`ALTER DATABASE shop RESET lock_timeout;`) | **`True`** |
| Track C (`config_drift`) | `redis_config_maxclients` | `["maxclients"]` | `1 / 1 / 0` (`CONFIG SET maxclients 10000`) | **`True`** |

- **Honest summary:** Track C config-drift rollback achieved **`2/2` live raw L4 recovery** strictly before `cleanup_fn`; `nginx_413_payload` now passes end-to-end in `eval_l4_sandbox.py` (`proposed=3, raw_exec=3, raw_rec=True`); Track B kept **`3/3` safe abstention** with zero hallucinated commands. (In `--no-llm` mode, `model="deterministic_templates"`, `tokens P/C/R = 0/0/0`.)
- **Live 3-track run with `deepseek-v4.1-flash` (`benchmarks/results/l4_sandbox_wave6b_deepseek_results.json`, `tokens P/C/R = 6878/16249/14836`):** Track A **`2/4`** (`pg_pool_exhaustion`, `redis_oom_maxmemory`), Track B **`3/3` abstained**, Track C **`2/2` recovered** (`pg_config_lock_timeout`, `redis_config_maxclients`). On `nginx_413_payload`, `deepseek` proposed the **exact 3 valid commands** (`skipped_commands=[]`); execution failed solely because the corporate WSL Docker stack lacked the `/etc/nginx` bind-mount (`open() "/etc/nginx/nginx.conf" failed: No such file or directory`).

## 7. Reproducing

```bash
docker compose -f incident_factory/docker-compose.yml up --build -d
python -m scripts.run_factory_v2 --mode dev
$env:LLM_MODEL='qwen2.5:3b'; python -m scripts.eval_factory_v2
$env:LLM_MODEL='qwen2.5:3b'; python -m scripts.eval_l4_sandbox
# Phase 6 (remote endpoint/key via local env vars, never committed):
LLM_BASE_URL=... LLM_MODEL=deepseek-v4.1-flash LLM_API_KEY=... \
  PYTHONPATH=/tmp/opencode/pylibs:. python3 scripts/eval_cost_cascade.py
```