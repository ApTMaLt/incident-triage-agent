# Cost-Cascade Report — Phase 6 (`unseen_v3`, n=8)

**Scope:** frozen `data/incident_factory/unseen_v3_episodes.jsonl` (commit `db86fd2`), same 8 episodes for all modes. No frozen data, localizer, or runbooks were modified.

**Teacher model:** `deepseek-v4.1-flash` via an OpenAI-compatible remote endpoint configured through local environment variables (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`); the endpoint URL and key are not committed. Equivalent cost uses public DeepSeek off-peak reference rates `$0.15` / `$0.60` per 1M input/output tokens. Actual corporate-endpoint spend is `$0.00`; the dollar figures below are equivalent public-API cost for the measured real tokens.

**Jev note:** `SRE-Jev` was disabled during Mode B/C Teacher measurements so every episode reaches the Teacher LLM. Its actual route on `unseen_v3` was measured separately: `FAST_PATH = 0/8` (`SAFE_ABSTAIN = 4/8`). No Jev savings are claimed where `FAST_PATH` does not fire.

## 1. Mode Comparison

| Mode | L1 | L2-cause (hard 5) | L3 covered | L3 abstain | L3 overall | Mean latency | Prompt tokens | Completion tokens | Total tokens | Mean cost | Total cost | LLM calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: deterministic core (no LLM) | 7/8 (0.875) | 5/5 (1.000) | 3/3 (1.000) | 5/5 (1.000) | 8/8 (1.000) | 0.140 s | 0 | 0 | 0 | $0.000000 | $0.000000 | 0 |
| B: remote `deepseek-v4.1-flash` `single_turn` | 7/8 (0.875) | 4/5 (0.800) | 1/3 (0.333) | 3/5 (0.600) | 4/8 (0.500) | 12.102 s | 11407 | 19317 | 30724 | $0.001663 | $0.013301 | 8 |
| C: remote `deepseek-v4.1-flash` `react` | 7/8 (0.875) | 3/5 (0.600) | 3/3 (1.000) | 3/5 (0.600) | 6/8 (0.750) | 7.048 s | 46937 | 11989 | 58926 | $0.001779 | $0.014234 | 18 |
| Local `qwen2.5:3b` baseline | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

> Local `qwen2.5:3b`: N/A on WSL (see Stage 1/2 baseline in docs/INCIDENT_FACTORY_REPORT.md) (local Ollama unavailable: ConnectError).

### L2-cause breakdown

| Mode | Config drift (4) | Cascade (1) |
|---|---:|---:|
| A: deterministic core | 4/4 (1.000) | 1/1 (1.000) |
| B: `single_turn` | 4/4 (1.000) | 0/1 (0.000) |
| C: `react` | 3/4 (0.750) | 0/1 (0.000) |

## 2. Per-Episode Results

### Mode A — deterministic core

| Episode | GT root | L1 | L2-cause | L3 | Latency | Tokens (P/C/T) | Cost | Root cause / runbook |
|---|---|---|---|---|---:|---:|---:|---|
| `u3_pg_lock_timeout` | `postgresql` | HIT | HIT | ABSTAIN | 0.000 s | 0/0/0 | $0.000000 | Config drift detected: lock_timeout None -> 50 |
| `u3_pg_idle_in_tx` | `postgresql` | HIT | HIT | ABSTAIN | 0.000 s | 0/0/0 | $0.000000 | Config drift detected: idle_in_transaction_session_timeout None -> 200 |
| `u3_redis_maxclients` | `redis` | HIT | HIT | ABSTAIN | 0.000 s | 0/0/0 | $0.000000 | Config drift detected: maxclients 10000 -> 5 |
| `u3_nginx_proxy_timeout` | `nginx` | HIT | HIT | ABSTAIN | 0.000 s | 0/0/0 | $0.000000 | Config drift detected: proxy_read_timeout 2s -> 100ms |
| `u3_cascade_redis_latency_pg` | `redis` | MISS | HIT | ABSTAIN | 0.000 s | 0/0/0 | $0.000000 | Cascade root redis (earliest onset) -> downstream postgresql errors |
| `u3_redis_wrongtype` | `redis` | HIT | N/A | HIT | 0.275 s | 0/0/0 | $0.000000 | Runbook matched: redis_wrongtype_operation.md (Redis WRONGTYPE Operation Against a Key) |
| `u3_pg_connection_refused` | `postgresql` | HIT | N/A | HIT | 0.380 s | 0/0/0 | $0.000000 | Runbook matched: postgresql_connection_refused_stale_pid.md (PostgreSQL Connection Refused or Stale PID File) |
| `u3_nginx_504` | `nginx` | HIT | N/A | HIT | 0.464 s | 0/0/0 | $0.000000 | Runbook matched: nginx_504_gateway_timeout.md (Nginx 504 Gateway Time-Out) |

### Mode B — remote `single_turn`

| Episode | GT root | L1 | L2-cause | L3 | Latency | Tokens (P/C/T) | Cost | Root cause / runbook |
|---|---|---|---|---|---:|---:|---:|---|
| `u3_pg_lock_timeout` | `postgresql` | HIT | HIT | ABSTAIN | 11.116 s | 1238/2889/4127 | $0.001919 | Запрос GET /orders в order-svc не смог получить блокировку строки (tuple (0,1)) в таблице items за отведённое время. Параллельная транзакция удерживала блокировку дольше, чем lock_ |
| `u3_pg_idle_in_tx` | `postgresql` | HIT | HIT | ABSTAIN | 14.092 s | 1232/3306/4538 | $0.002168 | PostgreSQL GUC idle_in_transaction_session_timeout was drifted from unset/default to 200 ms. The order-svc endpoint /orders/idle_tx holds a transaction idle for 500 ms, exceeding t |
| `u3_redis_maxclients` | `redis` | HIT | HIT | ABSTAIN | 11.877 s | 1341/2530/3871 | $0.001719 | Снижение Redis maxclients с 10000 до 5 (config_drift) исчерпало лимит клиентских подключений Redis; order-svc при обращении к /cache/hold получает ConnectionError: max number of cl |
| `u3_nginx_proxy_timeout` | `nginx` | HIT | HIT | MISS | 9.125 s | 1332/2048/3380 | $0.001429 | Nginx вернул 504 Gateway Time-out, потому что upstream http://172.21.0.5:8080 не отдал заголовки ответа в пределах proxy_read_timeout при обработке /slow?delay_ms=500. Сам nginx жи |
| `u3_cascade_redis_latency_pg` | `redis` | MISS | MISS | MISS | 10.209 s | 2551/2982/5533 | $0.002172 | Исчерпаны доступные слоты подключений PostgreSQL: сервер отклонил новое соединение от order-svc с ошибкой FATAL: sorry, too many clients already. Это вызвало OperationalError при о |
| `u3_redis_wrongtype` | `redis` | HIT | N/A | MISS | 11.275 s | 1072/2232/3304 | $0.001500 | order-svc при обработке GET /cache выполняет операцию Redis, несовместимую с текущим типом ключа. Ключ существует, но хранит значение не того типа, который ожидает приложение (напр |
| `u3_pg_connection_refused` | `postgresql` | HIT | N/A | MISS | 9.863 s | 1244/1859/3103 | $0.001302 | PostgreSQL на 172.21.0.4:15432 не принимает TCP-соединения: порт закрыт/сервер не слушает (процесс/контейнер PostgreSQL остановлен, не запущен, либо неверный port mapping/сетевой e |
| `u3_nginx_504` | `nginx` | HIT | N/A | HIT | 19.257 s | 1397/1471/2868 | $0.001092 | Nginx возвращает 504 Gateway Time-out, потому что upstream-сервис на 172.21.0.5:8080 не успевает отдать заголовки ответа за отведённый proxy_read_timeout. В логе запрос GET /slow?d |

### Mode C — remote `react`

| Episode | GT root | L1 | L2-cause | L3 | Latency | Tokens (P/C/T) | Cost | Root cause / runbook |
|---|---|---|---|---|---:|---:|---:|---|
| `u3_pg_lock_timeout` | `postgresql` | HIT | HIT | ABSTAIN | 15.383 s | 5555/3747/9302 | $0.003081 | Запрос order-svc к /orders завершился HTTP 500, потому что PostgreSQL отменил операцию по lock timeout при попытке заблокировать tuple (0,1) в relation "items". Наблюдается конкуре |
| `u3_pg_idle_in_tx` | `postgresql` | HIT | HIT | ABSTAIN | 10.793 s | 5536/2637/8173 | $0.002413 | PostgreSQL idle_in_transaction_session_timeout установлен в 200 мс (config_drift: None -> 200). Запрос /orders/idle_tx?idle_ms=500 удерживает транзакцию в idle 500 мс, что превышае |
| `u3_redis_maxclients` | `redis` | HIT | HIT | ABSTAIN | 4.462 s | 6323/847/7170 | $0.001457 | Redis maxclients был изменён (config_drift: 10000 -> 5), что привело к исчерпанию лимита клиентских соединений и ошибкам ConnectionError у order-svc на /cache/hold. Дополнительно с |
| `u3_nginx_proxy_timeout` | `nginx` | HIT | MISS | MISS | 3.713 s | 7012/1040/8052 | $0.001676 | Nginx (edge reverse proxy) не дождался заголовков ответа от upstream http://172.21.0.5:8080 при обработке запроса GET /slow?delay_ms=500 и вернул клиенту HTTP 504 Gateway Time-out. |
| `u3_cascade_redis_latency_pg` | `redis` | MISS | MISS | MISS | 3.123 s | 6693/643/7336 | $0.001390 | Исчерпание слотов подключений PostgreSQL (max_connections): сервер отвергает новые соединения с ошибкой 'sorry, too many clients already'. Приложение order-svc получает HTTP 500 пр |
| `u3_redis_wrongtype` | `redis` | HIT | N/A | HIT | 6.451 s | 6608/974/7582 | $0.001576 | Ключ в Redis, используемый order-svc на эндпоинте /cache, хранит значение не того типа, чем ожидает команда чтения (например, GET по ключу типа hash/list/set). Это приводит к Respo |
| `u3_pg_connection_refused` | `postgresql` | HIT | N/A | HIT | 6.115 s | 4615/1025/5640 | $0.001307 | PostgreSQL недоступен: TCP-соединение на порт 15432 отклонено (Connection refused). Сокет сервиса закрыт (порт 5433 недоступен на 127.0.0.1), что указывает на остановленный процесс |
| `u3_nginx_504` | `nginx` | HIT | N/A | HIT | 6.343 s | 4595/1076/5671 | $0.001335 | Upstream HTTP backend (http://172.21.0.5:8080) did not return response headers within the configured Nginx proxy read timeout. Request GET /slow?delay_ms=3000 took ~2.0s (rt=2.002, |

## 3. Analytical 100-Alert Cost-Cascade Simulation

**Explicitly analytical model over measured real tokens on `unseen_v3` — not production traffic.** Distribution: round-robin over sorted episode_id (first 4 classes get 13 alerts, rest 12). First incident of each of 8 classes goes to Teacher; repeats are handled locally at `$0.00` only where the deterministic core actually closes them.

- Total alerts: **100**; total repeats: **92**.
- Conservative local closure (covered runbook + config-drift rule): **80/92 repeats** (`Cost Deflection Rate = 86.96%`). Cascade repeats are conservatively still sent to Teacher because there is no runbook/config-drift closure.
- Inclusive local closure (adds cascade earliest-onset rule): **92/92 repeats** (`Cost Deflection Rate = 100.00%`).

| Teacher mode | Always Teacher | Teacher → local (conservative) | Savings (conservative) | Teacher → local (inclusive) | Savings (inclusive) | Cost Deflection Rate (conservative / inclusive) |
|---|---:|---:|---:|---:|---:|---:|
| B: `single_turn` | $0.165610 | $0.039363 | $0.126246 (76.23%) | $0.013301 | $0.152308 (91.97%) | 86.96% / 100.00% |
| C: `react` | $0.176515 | $0.030911 | $0.145604 (82.49%) | $0.014234 | $0.162281 (91.94%) | 86.96% / 100.00% |

### Contribution separation (no Jev credit where `FAST_PATH` does not fire)

| Mode | Runbook repeats | Config-drift rule repeats | Cascade rule repeats | Jev `FAST_PATH` repeats | Runbook savings | Config-drift savings | Cascade savings | Jev savings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B: `single_turn` | 35 | 45 | 12 | 0 | $0.045230 | $0.081016 | $0.026062 | $0.000000 |
| C: `react` | 35 | 45 | 12 | 0 | $0.049037 | $0.096567 | $0.016677 | $0.000000 |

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
