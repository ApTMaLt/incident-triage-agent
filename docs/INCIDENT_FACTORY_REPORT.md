# Real Docker Chaos Incident Factory — Honest No-Leak Benchmark

> **TL;DR:** Once ground-truth service names (`"postgresql error"`, `"redis error"`) were removed from `factory-app` logs, **every text-only L1 localizer dropped to `7.7%–15.4%`** on `13` unique manifested Docker faults. Earlier `0.821` / `×5` / `×3` numbers were inflated by label leakage, repeat inflation, and counting timeouts as abstentions — this report replaces them with verified, scenario-level measurements.

## 1. Setup (`incident_factory/`)

6 real containers in Docker Desktop:
- `postgres:16-alpine` (`max_connections=20`)
- `redis:7-alpine` (`maxmemory=4mb`, `noeviction`)
- `ghcr.io/shopify/toxiproxy:2.9.0` (programmable network latency, TCP reset, dependency cut)
- `factory-app` (FastAPI + Prometheus `/metrics`; logs only `exc.__class__.__name__: exc`, **no artificial service prefix**)
- `nginx:1.27-alpine` (`proxy_read_timeout 2s`, `client_max_body_size 64k`)
- `prom/prometheus:v2.54.1`

Running `python scripts/run_incident_factory.py --repeats 1` produced **16 unique scenarios**:
- **15 manifested** (`13` real faults returning non-`200` + `2` healthy baselines returning `200`, including a real `WARNING cache miss` log in `healthy_benign_warning`).
- **1 dropped unmanifested** (`redis_oom_r1` probed `HTTP 200` because Redis fill script did not keep `used_memory >= maxmemory` — excluded from scoring!).
- `factory_rollback_ok = 16/16` verifies only that the **factory's own rollback** restored health — **not** an agent-proposed command (true L4 sandbox execution of agent commands is still pending).

## 2. Ollama GPU/CPU Placement (`/api/ps`)

```text
qwen2.5-devops:7b: size=5.12 GB, size_vram=4.33 GB (84% GPU / ~16% CPU spill), context_length=4096
short probe (prompt_eval_count=30, eval_count=10): 0.59s (~17 tok/s)
```

Partial CPU offloading explains the high latency and `120.0s` timeouts on full prompts. Testing `qwen2.5:3b` (fits 100% in VRAM) is the obvious next speed experiment.

## 3. Retrieval & Classic Baselines (`scripts/eval_incident_factory.py`, `n=15` unique manifested scenarios)

| Configuration | L1 `ServiceDetector` (no-leak) | L1 `BM25-only` | L1 `Hybrid RAG` | L3 Exact Runbook Top-1 | Router `FALSE_FAST` |
|---|---:|---:|---:|---:|---:|
| **1. Raw telemetry (no leak)** | `1/13 = 0.077` `[0.014, 0.333]` | `1/13 = 0.077` `[0.014, 0.333]` | `1/13 = 0.077` `[0.014, 0.333]` | `2/6 = 0.333` `[0.097, 0.700]` | `0/9 = 0.000` `[0.000, 0.299]` |
| **2. + `ErrorLineExtractor`** | `1/13 = 0.077` `[0.014, 0.333]` | `2/13 = 0.154` `[0.043, 0.422]` | `1/13 = 0.077` `[0.014, 0.333]` | `2/6 = 0.333` `[0.097, 0.700]` | `0/9 = 0.000` `[0.000, 0.299]` |
| **3. + `ErrorLineExtractor` + Service-Aware Rerank** *(uses `ServiceDetector`)* | `1/13 = 0.077` `[0.014, 0.333]` | `2/13 = 0.154` `[0.043, 0.422]` | `1/13 = 0.077` `[0.014, 0.333]` | `2/6 = 0.333` `[0.097, 0.700]` | `0/9 = 0.000` `[0.000, 0.299]` |

*Note: All intervals are 95% Wilson score CIs over unique scenarios (`n=13` faults, `n=6` with matching runbook, `n=9` without matching runbook).*

## 4. Live Agent v2 (`single_turn`) — `qwen2.5-devops:7b` vs `qwen2.5:3b` (100% VRAM)

Timeouts/errors are **strictly excluded** from abstention scoring. `L2` checks whether the LLM's `error_signature`/`root_cause` identifies the injected fault type (what LLM can actually add beyond `ServiceDetector`).

| Metric (`n=15` unique manifested scenarios: `13` faults, `2` healthy) | `qwen2.5-devops:7b` (`84%` GPU) | **`qwen2.5:3b` (`100%` VRAM)** | 95% Wilson CI (`3b`) |
|---|---:|---:|---|
| **LLM Timeouts / Errors (`120.0s`)** | `6/15 = 40.0%` | **`0/15 = 0.0%`** | — |
| **L1 Classic `ServiceDetector` (no-leak)** | `1/13 = 0.077` `[0.014, 0.333]` | `1/13 = 0.077` | `[0.014, 0.333]` |
| **L1 Agent v2 (overall)** | `1/13 = 0.077` `[0.014, 0.333]` | `1/13 = 0.077` | `[0.014, 0.333]` |
| **L2 Fault-type (completed fault calls only)** | `7/7 = 1.000` `[0.646, 1.000]` | **`13/13 = 1.000`** | **`[0.772, 1.000]`** |
| **L3 Exact Runbook (overall)** | `2/6 = 0.333` `[0.097, 0.700]` | `2/6 = 0.333` | `[0.097, 0.700]` |
| **Abstention (completed no-runbook/healthy only)** | `3/4 = 0.750` `[0.301, 0.954]` | **`7/9 = 0.778`** | `[0.453, 0.937]` |
| **Mean Latency** | `86.0 s` (`max = 121.7 s`) | **`36.1 s` (×2.4 faster)** (`max = 73.0 s`) | — |
| **Full 15-scenario Wall Time** | `21m 36s` | **`9m 05s` (×2.4 faster)** | — |

### Per-Scenario Outcomes (`qwen2.5-devops:7b` baseline run)

| Fault Type | GT Service | Classic | Agent v2 | L2 | `relevant` | Status / Latency | Output |
|---|---|---|---|---|---|---|---|
| `pg_pool_exhaustion` | `postgresql` | `unknown` | `unknown` | `True` | `False` | `ok` `82.9s` | Abstained |
| `pg_lock_contention` | `postgresql` | `unknown` | `unknown` | `True` | `False` | `ok` `86.6s` | Abstained |
| `pg_latency_spike` | `postgresql` | `nginx` | `error` | `—` | `False` | `error` `121.6s` | Timeout |
| `pg_dependency_down` | `postgresql` | `unknown` | `error` | `—` | `False` | `error` `120.2s` | Timeout |
| `pg_connection_reset` | `postgresql` | `unknown` | `error` | `—` | `False` | `error` `120.1s` | Timeout |
| `redis_latency_spike` | `redis` | `nginx` | `nginx` | `True` | `True` | `ok` `100.3s` | `nginx_504_gateway_timeout.md` (FP) |
| `redis_dependency_down` | `redis` | `unknown` | `unknown` | `True` | `False` | `ok` `106.6s` | Abstained |
| `nginx_502_upstream_down` | `app` | `nginx` | `nginx` | `True` | `True` | `ok` `107.0s` | `nginx_504_gateway_timeout.md` |
| `nginx_504_gateway_timeout` | `postgresql` | `nginx` | `nginx` | `True` | `True` | `ok` `1.6s` | `nginx_504_gateway_timeout.md` (`FAST_JEV`) |
| `nginx_413_payload_too_large` | `nginx` | `nginx` | `nginx` | `True` | `True` | `ok` `81.9s` | `nginx_413_request_entity_too_large.md` (HIT) |
| `healthy_baseline` | `none` | `unknown` | `none` | `—` | `False` | `ok` `0.0s` | Non-incident gate |
| `pg_schema_drift` | `postgresql` | `unknown` | `error` | `—` | `False` | `error` `120.1s` | Timeout |
| `redis_connection_reset` | `redis` | `unknown` | `error` | `—` | `False` | `error` `120.1s` | Timeout |
| `dual_fault_pg_redis` | `postgresql` | `nginx` | `error` | `—` | `False` | `error` `121.7s` | Timeout |
| `healthy_benign_warning` | `none` | `unknown` | `none` | `—` | `False` | `ok` `0.0s` | Non-incident gate |

## 5. What This Actually Proves

1. **Text logs alone cannot solve L1 localization** when downstream dependencies sit behind a proxy (`7.7%–15.4%` across all text methods). Real L1 requires distributed traces / metrics / dependency graph.
2. **Where the 7B LLM actually adds value is L2 fault classification (`7/7` on completed calls, `n=7`)** — identifying pool exhaustion, lock contention, gateway timeout, 413 body limit, and connection refusal even when `ServiceDetector` says `unknown`.
3. **Reliability/speed blocker is VRAM spill (`4.33 / 5.12 GB`)**: `6/15` calls timed out at `120.0s` and mean latency was `86.0s`.

## 6. Reproducing & Remaining Roadmap

```bash
docker compose -f incident_factory/docker-compose.yml up --build -d
python scripts/run_incident_factory.py --repeats 1
python -m scripts.eval_incident_factory
python -m scripts.eval_live_agent_factory
```

Still to do:
- Benchmark `qwen2.5:3b` (100% VRAM fit) + log `prompt_eval_count`.
- Add 8 frozen unseen fault scenarios (disk full, expired cert, DNS fail, bad config, OOM-kill, slow SQL without Toxiproxy, crashloop deploy, CPU throttle) strictly as a held-out test set.
- True **L4** sandbox verification: execute allowlisted agent `fix_commands` instead of `fix_fn`.
