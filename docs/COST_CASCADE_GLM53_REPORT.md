# Cost-Cascade Report — Phase 6 (`unseen_v3`, n=8)

**Scope:** frozen `data/incident_factory/unseen_v3_episodes.jsonl` (commit `db86fd2`), same 8 episodes for all modes. No frozen data, localizer, or runbooks were modified.

**Teacher model:** `glm-5.3-flash` via an OpenAI-compatible remote endpoint configured through local environment variables (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`); the endpoint URL and key are not committed. Equivalent cost uses public DeepSeek off-peak reference rates `$0.15` / `$0.60` per 1M input/output tokens for comparability across models. Actual corporate-endpoint spend is `$0.00`; the dollar figures below are equivalent public-API cost for the measured real tokens.

**Jev note:** `SRE-Jev` was disabled during Mode B/C Teacher measurements so every episode reaches the Teacher LLM. Its actual route on `unseen_v3` was measured separately: `FAST_PATH = 0/8` (`SAFE_ABSTAIN = 4/8`). No Jev savings are claimed where `FAST_PATH` does not fire.

## 1. Mode Comparison

| Mode | L1 | L2-cause (hard 5) | L3 covered | L3 abstain | L3 overall | Mean latency | Prompt tokens | Completion tokens | Total tokens | Mean cost | Total cost | LLM calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: deterministic core (no LLM) | 7/8 (0.875) | 5/5 (1.000) | 3/3 (1.000) | 5/5 (1.000) | 8/8 (1.000) | 0.131 s | 0 | 0 | 0 | $0.000000 | $0.000000 | 0 |
| B: remote `glm-5.3-flash` `single_turn` | 6/7 (0.857) | 3/4 (0.750) | 1/3 (0.333) | 2/4 (0.500) | 3/7 (0.429) | 35.344 s | 9446 | 41096 | 50542 | $0.003725 | $0.026075 | 7 |
| C: remote `glm-5.3-flash` `react` | 7/8 (0.875) | 4/5 (0.800) | 2/3 (0.667) | 3/5 (0.600) | 5/8 (0.625) | 31.977 s | 56573 | 39080 | 95653 | $0.003992 | $0.031934 | 20 |
| Local `qwen2.5:3b` baseline | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

> Local `qwen2.5:3b`: N/A on WSL (see Stage 1/2 baseline in docs/INCIDENT_FACTORY_REPORT.md) (local Ollama unavailable: ConnectError).

### L2-cause breakdown

| Mode | Config drift (4) | Cascade (1) |
|---|---:|---:|
| A: deterministic core | 4/4 (1.000) | 1/1 (1.000) |
| B: `single_turn` | 3/3 (1.000) | 0/1 (0.000) |
| C: `react` | 4/4 (1.000) | 0/1 (0.000) |

## 2. Per-Episode Results

### Mode A — deterministic core

| Episode | GT root | L1 | L2-cause | L3 | Latency | Tokens (P/C/T) | Cost | Root cause / runbook |
|---|---|---|---|---|---:|---:|---:|---|
| `u3_pg_lock_timeout` | `postgresql` | HIT | HIT | ABSTAIN | 0.000 s | 0/0/0 | $0.000000 | Config drift detected: lock_timeout None -> 50 |
| `u3_pg_idle_in_tx` | `postgresql` | HIT | HIT | ABSTAIN | 0.000 s | 0/0/0 | $0.000000 | Config drift detected: idle_in_transaction_session_timeout None -> 200 |
| `u3_redis_maxclients` | `redis` | HIT | HIT | ABSTAIN | 0.000 s | 0/0/0 | $0.000000 | Config drift detected: maxclients 10000 -> 5 |
| `u3_nginx_proxy_timeout` | `nginx` | HIT | HIT | ABSTAIN | 0.000 s | 0/0/0 | $0.000000 | Config drift detected: proxy_read_timeout 2s -> 100ms |
| `u3_cascade_redis_latency_pg` | `redis` | MISS | HIT | ABSTAIN | 0.000 s | 0/0/0 | $0.000000 | Cascade root redis (earliest onset) -> downstream postgresql errors |
| `u3_redis_wrongtype` | `redis` | HIT | N/A | HIT | 0.334 s | 0/0/0 | $0.000000 | Runbook matched: redis_wrongtype_operation.md (Redis WRONGTYPE Operation Against a Key) |
| `u3_pg_connection_refused` | `postgresql` | HIT | N/A | HIT | 0.299 s | 0/0/0 | $0.000000 | Runbook matched: postgresql_connection_refused_stale_pid.md (PostgreSQL Connection Refused or Stale PID File) |
| `u3_nginx_504` | `nginx` | HIT | N/A | HIT | 0.411 s | 0/0/0 | $0.000000 | Runbook matched: nginx_504_gateway_timeout.md (Nginx 504 Gateway Time-Out) |

### Mode B — remote `single_turn`

| Episode | GT root | L1 | L2-cause | L3 | Latency | Tokens (P/C/T) | Cost | Root cause / runbook |
|---|---|---|---|---|---:|---:|---:|---|
| `u3_pg_lock_timeout` | `postgresql` | HIT | HIT | ABSTAIN | 44.849 s | 1159/9620/10779 | $0.005946 | Конфигурационный дрейф PostgreSQL: параметр lock_timeout изменён с неограниченного (None/0) на 50 мс (diagnostic probe: config_drift=lock_timeout: None -> 50). На фоне конкуренции  |
| `u3_pg_idle_in_tx` | `postgresql` | HIT | HIT | ABSTAIN | 31.200 s | 1151/3852/5003 | $0.002484 | Дрейф конфигурации PostgreSQL: параметр idle_in_transaction_session_timeout изменён с None (не ограничен) на 200 мс. Приложение order-svc на эндпоинте /orders/idle_tx открывает тра |
| `u3_redis_maxclients` | `redis` | MISS | N/A | MISS | 120.621 s | 0/0/0 | $0.000000 |  |
| `u3_nginx_proxy_timeout` | `nginx` | HIT | HIT | MISS | 48.594 s | 1263/7360/8623 | $0.004605 | Преждевременный таймаут чтения на стороне nginx: для HTTP-апстрима http://172.21.0.5:8080 фактически установлен заниженный proxy_read_timeout (~0.1–0.13 s). Эндпоинт /slow?delay_ms |
| `u3_cascade_redis_latency_pg` | `redis` | MISS | MISS | MISS | 25.305 s | 2365/4240/6605 | $0.002899 | Исчерпание лимита соединений PostgreSQL (connection pool exhaustion): экземпляр PostgreSQL на 172.21.0.4:15432 достиг лимита max_connections и отклоняет новые подключения с ошибкой |
| `u3_redis_wrongtype` | `redis` | HIT | N/A | MISS | 41.239 s | 1006/6686/7692 | $0.004163 | Клиентская ошибка несоответствия типа данных Redis: эндпоинт /cache сервиса order-svc выполняет операцию над ключом, который существует с другим типом значения, чем ожидает приложе |
| `u3_pg_connection_refused` | `postgresql` | HIT | N/A | MISS | 24.034 s | 1169/4265/5434 | $0.002734 | Недоступность зависимости PostgreSQL для order-svc: при подключении к 172.21.0.4:15432 возвращается TCP 'Connection refused', т.е. в момент инцидента на этом адресе/порту никто не  |
| `u3_nginx_504` | `nginx` | HIT | N/A | HIT | 32.188 s | 1333/5073/6406 | $0.003244 | Прокси nginx (контейнер factory-nginx здоров: running, restart_count=0, oom_killed=False, exit_code=0) прервал запрос GET /slow?delay_ms=3000 к HTTP-апстриму http://172.21.0.5:8080 |

### Mode C — remote `react`

| Episode | GT root | L1 | L2-cause | L3 | Latency | Tokens (P/C/T) | Cost | Root cause / runbook |
|---|---|---|---|---|---:|---:|---:|---|
| `u3_pg_lock_timeout` | `postgresql` | HIT | HIT | ABSTAIN | 53.669 s | 8163/6455/14618 | $0.005097 | Config drift на postgresql: параметр lock_timeout изменён с None (не задан/0) на 50ms. Транзакции order-svc, ожидающие row lock на кортеж (0,1) в relation "items", отменяются через |
| `u3_pg_idle_in_tx` | `postgresql` | HIT | HIT | ABSTAIN | 36.079 s | 5978/6999/12977 | $0.005096 | Дрейф конфигурации PostgreSQL: параметр idle_in_transaction_session_timeout изменён с незаданного (None) на 200 мс. Любая транзакция order-svc, простаивающая внутри открытой транза |
| `u3_redis_maxclients` | `redis` | HIT | HIT | ABSTAIN | 44.285 s | 6856/6456/13312 | $0.004902 | Config drift на Redis: параметр maxclients изменён со штатного 10000 на 5 (подтверждено read-only probe: config_drift=maxclients: 10000 -> 5). Лимит клиентских подключений мгновенн |
| `u3_nginx_proxy_timeout` | `nginx` | HIT | HIT | MISS | 19.130 s | 8704/3109/11813 | $0.003171 | Nginx (edge, factory-nginx) вернул клиенту HTTP 504: upstream http://172.21.0.5:8080 не отдал заголовок ответа в пределах proxy_read_timeout на запрос GET /slow?delay_ms=500. Сам n |
| `u3_cascade_redis_latency_pg` | `redis` | MISS | MISS | MISS | 26.909 s | 7251/5168/12419 | $0.004188 | Исчерпание лимита соединений PostgreSQL (max_connections): БД на 172.21.0.4:15432 отклоняет новые подключения ('too many clients already'), из-за чего order-svc получает HTTP 500 н |
| `u3_redis_wrongtype` | `redis` | HIT | N/A | HIT | 22.562 s | 4353/3359/7712 | $0.002668 | order-svc выполняет Redis-команду, не соответствующую фактическому типу данных в ключе кэша (например, GET по ключу, содержащему hash/list). Типичные причины: коллизия неймспейсов  |
| `u3_pg_connection_refused` | `postgresql` | HIT | N/A | MISS | 24.887 s | 7365/3468/10833 | $0.003186 | PostgreSQL недоступен для order-svc: TCP-соединение к 172.21.0.4:15432 отклонено — на целевом хосте/порту нет слушающего сокета (процесс СУБД не запущен, упал или слушает другой ад |
| `u3_nginx_504` | `nginx` | HIT | N/A | HIT | 28.296 s | 7903/4066/11969 | $0.003625 | Несоответствие таймаутов: nginx обрывает запрос к HTTP-апстриму 172.21.0.5:8080 по истечении ~2s (rt=2.002, proxy_read_timeout ≈ 2s), тогда как апстрим обрабатывает запрос /slow?de |

## 3. Analytical 100-Alert Cost-Cascade Simulation

**Explicitly analytical model over measured real tokens on `unseen_v3` — not production traffic.** Distribution: round-robin over sorted episode_id (first 4 classes get 13 alerts, rest 12). First incident of each of 8 classes goes to Teacher; repeats are handled locally at `$0.00` only where the deterministic core actually closes them.

- Total alerts: **100**; total repeats: **92**.
- Conservative local closure (covered runbook + config-drift rule): **80/92 repeats** (`Cost Deflection Rate = 86.96%`). Cascade repeats are conservatively still sent to Teacher because there is no runbook/config-drift closure.
- Inclusive local closure (adds cascade earliest-onset rule): **92/92 repeats** (`Cost Deflection Rate = 100.00%`).

| Teacher mode | Always Teacher | Teacher → local (conservative) | Savings (conservative) | Teacher → local (inclusive) | Savings (inclusive) | Cost Deflection Rate (conservative / inclusive) |
|---|---:|---:|---:|---:|---:|---:|
| B: `single_turn` | N/A | N/A | N/A | N/A | N/A | N/A |
| C: `react` | $0.397377 | $0.082195 | $0.315182 (79.32%) | $0.031934 | $0.365443 (91.96%) | 86.96% / 100.00% |

### Contribution separation (no Jev credit where `FAST_PATH` does not fire)

| Mode | Runbook repeats | Config-drift rule repeats | Cascade rule repeats | Jev `FAST_PATH` repeats | Runbook savings | Config-drift savings | Cascade savings | Jev savings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B: `single_turn` | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| C: `react` | 35 | 45 | 12 | 0 | $0.111079 | $0.204103 | $0.050261 | $0.000000 |

## 4. Honest Conclusions & Limitations

- **Deterministic core is the strongest and cheapest layer on `unseen_v3`:** it gets L1 `7/8`, config-drift L2-cause `4/4`, cascade root `1/1`, covered runbook `3/3`, uncovered abstention `5/5`, at `$0.00` and sub-second latency.
- **Remote Teacher LLM is useful for synthesis but not strictly better on hidden facts:** it reads config-drift facts well, but on the true cascade it follows the downstream PostgreSQL error instead of the earliest Redis onset, and it can mark a config-drift episode as runbook-relevant (`nginx_proxy_timeout` -> `nginx_504_gateway_timeout`).
- **Cost-Cascade value is real but bounded by local closure coverage:** the simulation shows large equivalent-cost savings on repeats, but it is an analytical 100-alert model over 8 measured classes, not a production billing trace. The conservative number excludes cascade repeats; the inclusive number counts the deterministic cascade rule.
- **No Jev savings are claimed:** `SRE-Jev` `FAST_PATH` fired `0/8` on `unseen_v3` (conformal `tau_hi=0.99`); all local savings come from runbook matching and deterministic config-drift/cascade rules, not from `SRE-Jev`.
- **`qwen2.5:3b` is N/A on WSL:** local Ollama was unavailable; no numbers were invented. See Stage 1/2 baseline in `docs/INCIDENT_FACTORY_REPORT.md`.

## 5. Reproducing

```bash
# Remote endpoint/key are supplied via local environment variables and never committed.
LLM_BASE_URL=... LLM_MODEL=glm-5.3-flash LLM_API_KEY=... \
  PYTHONPATH=/tmp/opencode/pylibs:. python3 scripts/eval_cost_cascade.py
```
