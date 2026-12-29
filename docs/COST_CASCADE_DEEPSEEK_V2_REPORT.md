# Cost-Cascade Report — Phase 6 (`unseen_v3`, n=8)

**Scope:** frozen `data/incident_factory/unseen_v3_episodes.jsonl` (commit `db86fd2`), same 8 episodes for all modes. No frozen data, localizer, or runbooks were modified.

**Teacher model:** `deepseek-v4.1-flash` via an OpenAI-compatible remote endpoint configured through local environment variables (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`); the endpoint URL and key are not committed. Equivalent cost uses public DeepSeek off-peak reference rates `$0.15` / `$0.60` per 1M input/output tokens for comparability across models. Actual corporate-endpoint spend is `$0.00`; the dollar figures below are equivalent public-API cost for the measured real tokens.

**Jev note:** `SRE-Jev` was disabled during Mode B/C Teacher measurements so every episode reaches the Teacher LLM. Its actual route on `unseen_v3` was measured separately: `FAST_PATH = 0/8` (`SAFE_ABSTAIN = 4/8`). No Jev savings are claimed where `FAST_PATH` does not fire.

## 1. Mode Comparison

| Mode | L1 | L2-cause (hard 5) | L3 covered | L3 abstain | L3 overall | Mean latency | Prompt tokens | Completion tokens | Total tokens | Mean cost | Total cost | LLM calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: deterministic core (no LLM) | 7/8 (0.875) | 5/5 (1.000) | 3/3 (1.000) | 5/5 (1.000) | 8/8 (1.000) | 0.114 s | 0 | 0 | 0 | $0.000000 | $0.000000 | 0 |
| B: remote `deepseek-v4.1-flash` `single_turn` | 7/8 (0.875) | 4/5 (0.800) | 3/3 (1.000) | 3/5 (0.600) | 6/8 (0.750) | 22.028 s | 11460 | 18906 | 30366 | $0.001633 | $0.013063 | 8 |
| C: remote `deepseek-v4.1-flash` `react` | 7/8 (0.875) | 4/5 (0.800) | 3/3 (1.000) | 3/5 (0.600) | 6/8 (0.750) | 12.333 s | 49510 | 12627 | 62137 | $0.001875 | $0.015003 | 18 |
| Local `qwen2.5:3b` baseline | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

> Local `qwen2.5:3b`: N/A on WSL (see Stage 1/2 baseline in docs/INCIDENT_FACTORY_REPORT.md) (local Ollama unavailable: ConnectError).

### L2-cause breakdown

| Mode | Config drift (4) | Cascade (1) |
|---|---:|---:|
| A: deterministic core | 4/4 (1.000) | 1/1 (1.000) |
| B: `single_turn` | 4/4 (1.000) | 0/1 (0.000) |
| C: `react` | 4/4 (1.000) | 0/1 (0.000) |

## 2. Per-Episode Results

### Mode A — deterministic core

| Episode | GT root | L1 | L2-cause | L3 | Latency | Tokens (P/C/T) | Cost | Root cause / runbook |
|---|---|---|---|---|---:|---:|---:|---|
| `u3_pg_lock_timeout` | `postgresql` | HIT | HIT | ABSTAIN | 0.001 s | 0/0/0 | $0.000000 | Config drift detected: lock_timeout None -> 50 |
| `u3_pg_idle_in_tx` | `postgresql` | HIT | HIT | ABSTAIN | 0.000 s | 0/0/0 | $0.000000 | Config drift detected: idle_in_transaction_session_timeout None -> 200 |
| `u3_redis_maxclients` | `redis` | HIT | HIT | ABSTAIN | 0.000 s | 0/0/0 | $0.000000 | Config drift detected: maxclients 10000 -> 5 |
| `u3_nginx_proxy_timeout` | `nginx` | HIT | HIT | ABSTAIN | 0.000 s | 0/0/0 | $0.000000 | Config drift detected: proxy_read_timeout 2s -> 100ms |
| `u3_cascade_redis_latency_pg` | `redis` | MISS | HIT | ABSTAIN | 0.000 s | 0/0/0 | $0.000000 | Cascade root redis (earliest onset) -> downstream postgresql errors |
| `u3_redis_wrongtype` | `redis` | HIT | N/A | HIT | 0.262 s | 0/0/0 | $0.000000 | Runbook matched: redis_wrongtype_operation.md (Redis WRONGTYPE Operation Against a Key) |
| `u3_pg_connection_refused` | `postgresql` | HIT | N/A | HIT | 0.254 s | 0/0/0 | $0.000000 | Runbook matched: postgresql_connection_refused_stale_pid.md (PostgreSQL Connection Refused or Stale PID File) |
| `u3_nginx_504` | `nginx` | HIT | N/A | HIT | 0.393 s | 0/0/0 | $0.000000 | Runbook matched: nginx_504_gateway_timeout.md (Nginx 504 Gateway Time-Out) |

### Mode B — remote `single_turn`

| Episode | GT root | L1 | L2-cause | L3 | Latency | Tokens (P/C/T) | Cost | Root cause / runbook |
|---|---|---|---|---|---:|---:|---:|---|
| `u3_pg_lock_timeout` | `postgresql` | HIT | HIT | ABSTAIN | 19.271 s | 1115/2199/3314 | $0.001487 | GET /orders в order-svc пытается заблокировать строку (tuple (0,1)) в таблице items, но PostgreSQL отменяет запрос по lock_timeout. В диагностике виден дрейф конфигурации lock_time |
| `u3_pg_idle_in_tx` | `postgresql` | HIT | HIT | ABSTAIN | 9.886 s | 1437/1500/2937 | $0.001116 | order-svc получает HTTP 500 на /orders/idle_tx?idle_ms=500, потому что PostgreSQL принудительно завершает соединение: транзакция остаётся в состоянии idle in transaction дольше нас |
| `u3_redis_maxclients` | `redis` | HIT | HIT | ABSTAIN | 32.086 s | 1206/2675/3881 | $0.001786 | Redis maxclients был изменён/дрейфовал с 10000 до 5, что исчерпало лимит клиентских подключений Redis. В результате order-svc при обращении к /cache/hold получал ConnectionError: m |
| `u3_nginx_proxy_timeout` | `nginx` | HIT | HIT | MISS | 17.717 s | 1296/2272/3568 | $0.001558 | Nginx получил 504 при проксировании GET /slow?delay_ms=500 на upstream http://172.21.0.5:8080: upstream не вернул заголовки ответа до истечения proxy_read_timeout. Признаков падени |
| `u3_cascade_redis_latency_pg` | `redis` | MISS | MISS | MISS | 34.120 s | 2535/2727/5262 | $0.002016 | Исчерпаны слоты подключений PostgreSQL на 172.21.0.4:15432: сервер отклоняет новые подключения с ошибкой 'FATAL: sorry, too many clients already'. В результате order-svc не может п |
| `u3_redis_wrongtype` | `redis` | HIT | N/A | HIT | 9.389 s | 1154/1053/2207 | $0.000805 | order-svc выполняет операцию Redis над ключом /cache, тип значения которого не соответствует используемой команде (например, GET по ключу, содержащему hash/list/set/zset). Это подт |
| `u3_pg_connection_refused` | `postgresql` | HIT | N/A | HIT | 31.255 s | 1357/3847/5204 | $0.002512 | PostgreSQL at 172.21.0.4:15432 is not accepting TCP connections (Connection refused), causing order-svc /orders to fail with HTTP 500. The matching runbook indicates a stale postma |
| `u3_nginx_504` | `nginx` | HIT | N/A | HIT | 22.504 s | 1360/2633/3993 | $0.001784 | Nginx вернул 504 для GET /slow?delay_ms=3000, потому что upstream http://172.21.0.5:8080 не отдал заголовки ответа за ~2.002 с: в error.log зафиксирован 'upstream timed out (110: O |

### Mode C — remote `react`

| Episode | GT root | L1 | L2-cause | L3 | Latency | Tokens (P/C/T) | Cost | Root cause / runbook |
|---|---|---|---|---|---:|---:|---:|---|
| `u3_pg_lock_timeout` | `postgresql` | HIT | HIT | ABSTAIN | 21.129 s | 5075/872/5947 | $0.001284 | Запрос order-svc к /orders не смог получить блокировку строки в таблице items в течение lock_timeout и был отменён PostgreSQL (SQLSTATE 55P03). Признаки: в activity присутствует 1  |
| `u3_pg_idle_in_tx` | `postgresql` | HIT | HIT | ABSTAIN | 26.663 s | 6151/3096/9247 | $0.002780 | PostgreSQL завершает соединение из-за idle-in-transaction таймаута: в конфигурации обнаружен дрейф idle_in_transaction_session_timeout=None -> 200. Запрос order-svc /orders/idle_tx |
| `u3_redis_maxclients` | `redis` | HIT | HIT | ABSTAIN | 9.494 s | 7683/1327/9010 | $0.001949 | Исчерпан лимит клиентских подключений Redis. Диагностический зонд зафиксировал config_drift по параметру maxclients: 10000 -> 5. При таком лимите order-svc (обращения к /cache/hold |
| `u3_nginx_proxy_timeout` | `nginx` | HIT | HIT | MISS | 6.580 s | 6991/1124/8115 | $0.001723 | Nginx returned HTTP 504 Gateway Time-out because the upstream at http://172.21.0.5:8080 did not send response headers within the configured proxy_read_timeout while handling GET /s |
| `u3_cascade_redis_latency_pg` | `redis` | MISS | MISS | MISS | 7.989 s | 7705/1376/9081 | $0.001981 | Исчерпание слотов подключений PostgreSQL (max_connections). Приложение order-svc при обращении к БД на 172.21.0.4:15432 получает FATAL: sorry, too many clients already, что приводи |
| `u3_redis_wrongtype` | `redis` | HIT | N/A | HIT | 4.059 s | 4158/887/5045 | $0.001156 | Ключ в Redis, используемый сервисом order-svc для эндпоинта /cache, хранит значение не того типа, который ожидает команда чтения (например, GET вызывается для hash/list/set/zset).  |
| `u3_pg_connection_refused` | `postgresql` | HIT | N/A | HIT | 12.650 s | 4613/2752/7365 | $0.002343 | PostgreSQL endpoint 172.21.0.4:15432 refused TCP connections. order-svc cannot establish a database connection, causing GET /orders to return HTTP 500. Health probe reports postgre |
| `u3_nginx_504` | `nginx` | HIT | N/A | HIT | 10.102 s | 7134/1193/8327 | $0.001786 | Nginx (edge reverse proxy) returned HTTP 504 Gateway Time-out for GET /slow?delay_ms=3000 because the upstream http://172.21.0.5:8080/slow?delay_ms=3000 did not send response heade |

## 3. Analytical 100-Alert Cost-Cascade Simulation

**Explicitly analytical model over measured real tokens on `unseen_v3` — not production traffic.** Distribution: round-robin over sorted episode_id (first 4 classes get 13 alerts, rest 12). First incident of each of 8 classes goes to Teacher; repeats are handled locally at `$0.00` only where the deterministic core actually closes them.

- Total alerts: **100**; total repeats: **92**.
- Conservative local closure (covered runbook + config-drift rule): **80/92 repeats** (`Cost Deflection Rate = 86.96%`). Cascade repeats are conservatively still sent to Teacher because there is no runbook/config-drift closure.
- Inclusive local closure (adds cascade earliest-onset rule): **92/92 repeats** (`Cost Deflection Rate = 100.00%`).

| Teacher mode | Always Teacher | Teacher → local (conservative) | Savings (conservative) | Teacher → local (inclusive) | Savings (inclusive) | Cost Deflection Rate (conservative / inclusive) |
|---|---:|---:|---:|---:|---:|---:|
| B: `single_turn` | $0.164621 | $0.037260 | $0.127361 (77.37%) | $0.013063 | $0.151558 (92.07%) | 86.96% / 100.00% |
| C: `react` | $0.187866 | $0.038779 | $0.149087 (79.36%) | $0.015003 | $0.172863 (92.01%) | 86.96% / 100.00% |

### Contribution separation (no Jev credit where `FAST_PATH` does not fire)

| Mode | Runbook repeats | Config-drift rule repeats | Cascade rule repeats | Jev `FAST_PATH` repeats | Runbook savings | Config-drift savings | Cascade savings | Jev savings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B: `single_turn` | 35 | 45 | 12 | 0 | $0.060401 | $0.066960 | $0.024197 | $0.000000 |
| C: `react` | 35 | 45 | 12 | 0 | $0.062263 | $0.086823 | $0.023776 | $0.000000 |

## 4. Honest Conclusions & Limitations

- **Deterministic core is the strongest and cheapest layer on `unseen_v3`:** it gets L1 `7/8`, config-drift L2-cause `4/4`, cascade root `1/1`, covered runbook `3/3`, uncovered abstention `5/5`, at `$0.00` and sub-second latency.
- **Remote Teacher LLM is useful for synthesis but not strictly better on hidden facts:** it reads config-drift facts well, but on the true cascade it follows the downstream PostgreSQL error instead of the earliest Redis onset, and it can mark a config-drift episode as runbook-relevant (`nginx_proxy_timeout` -> `nginx_504_gateway_timeout`).
- **Cost-Cascade value is real but bounded by local closure coverage:** the simulation shows large equivalent-cost savings on repeats, but it is an analytical 100-alert model over 8 measured classes, not a production billing trace. The conservative number excludes cascade repeats; the inclusive number counts the deterministic cascade rule.
- **No Jev savings are claimed:** `SRE-Jev` `FAST_PATH` fired `0/8` on `unseen_v3` (conformal `tau_hi=0.99`); all local savings come from runbook matching and deterministic config-drift/cascade rules, not from `SRE-Jev`.
- **`qwen2.5:3b` is N/A on WSL:** local Ollama was unavailable; no numbers were invented. See Stage 1/2 baseline in `docs/INCIDENT_FACTORY_REPORT.md`.

## 5. Reproducing

```bash
# Remote endpoint/key are supplied via local environment variables and never committed.
LLM_BASE_URL=... LLM_MODEL=deepseek-v4.1-flash LLM_API_KEY=... \
  PYTHONPATH=/tmp/opencode/pylibs:. python3 scripts/eval_cost_cascade.py
```
