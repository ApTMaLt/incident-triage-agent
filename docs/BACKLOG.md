# Backlog: SRE-Jev & SLOW_PATH Improvements

> **Актуальный статус `SRE-Jev` (v4.0.0):** ниже — исторический бэклог Stage 5–6; актуальная архитектура и результаты `v3 → v4.2 → v5.1 → v7.1_prod (default) → v9 + LoRA (opt-in v4.0.0)` зафиксированы в [docs/SRE_JEV_EXPERIMENT.md](SRE_JEV_EXPERIMENT.md).

## 1. [DONE — Stage 5 & Stage 6] `service-dropout`, `service_mismatch` split & 3-zone `SAFE_ABSTAIN`

**Статус:** Закрыто (`v2.1-scaled-8-dropout` в `data/jev_models/router_model.json`, архитектура `v3` в `src/jev/{features,arbiter,trainer}.py` и `docs/SRE_JEV_EXPERIMENT.md`).
- Консервативный `service-dropout` (`34` строки) прошёл строгий тройной гейт (`0.000` FPR) и поднял `mean_prob` на `pos_no_service_hint` в **2.6×** (`0.216 → 0.561`).
- В Stage 6 исправлены BM25-only cosine backfill (`src/rag/retriever.py`), добавлен универсальный `strip_transport_wrappers()` (`src/agent/tools/log_parser.py`), разделены `service_unknown` (`0/0`) и `service_mismatch` (`0/1`) на 11 признаков и внедрён 3-зонный safety net (`FAST_PATH`, `SLOW_PATH`, `SAFE_ABSTAIN`).
- На живой фабрике (`n=22`) инверсия ранжирования устранена (`0.613–0.905` vs `0.000–0.014`), первый живой **`FAST_PATH`** (`nginx_413` на замороженном `unseen_v2`, `0` ложных), **`SAFE_ABSTAIN`** заблокировал `9/22` несовпадающих по сервису матчей.
- Открытый шаг: дожать продвижение `v3-scaled-11-conformal` через структурные same-service sibling-негативы (без ослабления гейта `0.000`) и проверить цикл replay дообучения.

---

## 2. [PARTIALLY DONE] Anchor bias от pre-fetched RAG-кандидата на `SLOW_PATH`

**Проблема:** На ранних E2E-прогонах 7B-модель цеплялась за pre-fetched кандидата при несовпадении сервиса.

**Что уже закрыто:**
- В `src/agent/orchestrator.py` при вердикте `SAFE_ABSTAIN` (`service_mismatch >= 0.5` или `confidence <= tau_lo`) pre-fetch на `SLOW_PATH` полностью пропускается.
- В `src/agent/report_builder.py` / `telemetry_localizer.py` авторитетная локализация определяется по RED-телеметрии и read-only пробам.

**Что осталось проверить:**
- Отдельный прогон `core20` + 5 EN/RU OOD-кейсов после внедрения `SAFE_ABSTAIN`, чтобы измерить экономию лишних `check_service_health` и сохранение `HIT` на кейсе `Kafka`.

---

## 3. Закрытые и оставшиеся пункты по оценке и песочнице

- **[DONE — Wave 6B] Честный L4 (Track A + Track C):** `nginx_413_payload` восстановлен через writable drop-in (`413 → 200 → 413`, `raw_rec=True`); добавлен обобщённый секрет-безопасный `render_config_drift_remediations()` (Track C **`2/2`**: `pg_config_lock_timeout`, `redis_config_maxclients`); Track B **`3/3` отказ**. См. [INCIDENT_FACTORY_REPORT.md](INCIDENT_FACTORY_REPORT.md).
- **[DONE — Wave 1] Stage 2/4 `retry_masked_degradation`:** детерминированная манифестация `HTTP 200` + `shop_retries_total` закрыта и подтверждена на `unseen_v4` (`L1 6/6`).
- **Curated canonical symptoms (не независимый внешний бенчмарк):** `docs/EXTERNAL_EVAL_REPORT.md` / `data/external_eval_cases.json` — канонические строки ошибок и однострочные пересказы постмортемов; настоящий внешний бенчмарк на сырой телеметрии — `docs/RCAEVAL_BENCHMARK.md` (`scripts/eval_rcaeval.py`).

---

## 4. [FUTURE] Добивание детерминированного ядра (Telemetry-First + Честные бенчмарки)

Задачи, чтобы детерминированный путь (без LLM и без ML-роутера) был полностью обобщённым, честным и проверенным на реальных сложных данных:

1. **Обобщённая проба Config Drift вместо списка хардкодных параметров (`src/agent/readonly_probes.py`):**
   - Заменить точечные проверки (`default_transaction_read_only`, `statement_timeout`, `min-replicas-to-write`, `requirepass`) на сравнение живой конфигурации с эталоном:
     - PostgreSQL: `SELECT name, setting, source FROM pg_settings WHERE source <> 'default'` (или diff со снимком до инцидента).
     - Redis: `CONFIG GET *` против эталонного baseline.
   - Проверить на **новом `unseen v3`**, содержащем ранее не встречавшиеся параметры (`max_connections`, `lock_timeout`, `idle_in_transaction_session_timeout`, Redis `maxclients`, правка `nginx.conf`).
2. **Настоящий каскадный сценарий (0 ошибок у корня):**
   - Спроектировать сценарий в `incident_factory`, где **корень показывает только рост задержки / насыщения (`0` ошибок)**, а ошибки (`too many clients`, `5xx`) сыплются **ниже по цепочке**, чтобы реально тестировать `cascade_earliest_onset`.
   - В `unseen v3` добавить новые *классы* сбоев, а не только новую топологию.
3. **Исполняемые параметризованные ранбуки (честный `raw L4` без стендового адаптера):**
   - Перевести 3–4 ключевых ранбука (`pg_pool`, `redis_oom`, `nginx_413`, `pg_lock`) в формат команд с типизированными слотами, заполняемыми из фактов проб.
   - Починить экстрактор многострочного SQL (не резать построчно и выкидывать `--`-комментарии).
   - Перемерить **чистый `raw L4`** без `_bind_command_to_sandbox()`.
4. **Настоящая внешняя проверка (RCAEval / OpenRCA):**
   - Честно переименовать текущий [EXTERNAL_EVAL_REPORT.md](EXTERNAL_EVAL_REPORT.md) / `data/external_eval_cases.json` как `curated canonical symptoms` (это не сырые прод-алерты). — **DONE (`82add9f`)**
   - Скачать и прогнать **20–30 реальных кейсов из `RCAEval` (или `OpenRCA`)** с метриками и разметкой как есть, без добавления новых ранбуков. — **DONE (`82add9f`)**: `RE1-OB` `n=25`, localizer `1/25 (4.0%)` Top-1 vs graphless max z-score `19/25 (76.0%)` Top-1; см. [RCAEVAL_BENCHMARK.md](RCAEVAL_BENCHMARK.md).
5. **[DONE — `0ae104d` & `eb48052`] Обобщённый `log1p`-sum z-score скорер сервисных метрик:**
   - Реализован `compute_metric_zscores()` (`sum(log1p(z))` для `z >= 3.0`, без хардкода и новых порогов). Проверен на 6 наборах `RCAEval` (`n=165`, включая полностью невидимый `RE2 n=90`): **`127/165 (77.0%) T1 / 154/165 (93.3%) T3`** (на `RE2`: **`64/90 (71.1%) T1 / 81/90 (90.0%) T3`** vs `max z-score` `53/90 / 70/90`). См. [RCAEVAL_BENCHMARK.md](RCAEVAL_BENCHMARK.md).
6. **[DONE — `wave1-unseen-v4-l4-and-reasoning-usage`] Wave 1: `unseen_v4`, `nginx_413` шаблон и `reasoning_tokens`:**
   - Добавлен учёт `completion_tokens_details.reasoning_tokens` / `text_tokens` в `OpenAICompatibleLLMClient` и `IncidentReport.reasoning_tokens`, а также флаги `--output-json` / `--model` и метаданные токенов в `scripts/eval_l4_sandbox.py`.
   - `incident_factory/nginx.conf` оставлен `:ro`, `client_max_body_size` вынесен в writable drop-in `/etc/nginx/limits/body_size.conf`, добавлен обратимый шаблон `nginx_set_max_body_size` (`413 → 200 → 413` проверено вживую).
   - Добавлены более мелкие buckets `DEPENDENCY_LATENCY` (`0.005..10.0 s`) и замороженный `unseen_v4` (`e8f050b`, `manifested=6/6`, `rollback=6/6`, **L1 `6/6`**).
7. **[DONE — `a2d5614`, `9420a20`, `80fb626`] Сравнение Teacher-моделей и фикс `single_turn`:**
   - `glm-5.3-flash` vs `deepseek-v4.1-flash` на `unseen_v3`: штатным Teacher остаётся `deepseek-v4.1-flash` (`glm` — тяжёлый reasoning, `70%` токенов в размышлениях, `1` таймаут). Починен строгий `tool_call_id` в ReAct (`a2d5614`).
   - Исправлен паритет `single_turn` RAG (`strip_transport_wrappers` + префикс `resolved_service` + `bm25_rank == 1 or dense_rank == 1`): `deepseek-v4.1-flash` **`single_turn L3 covered 1/3 → 3/3` (`overall 4/8 → 6/8`)**, наравне с `react` при `0.5×` токенов.
8. **[DONE — `c5c25b0`] Wave 2: мультимодальный self-time и call-graph causal-слой:**
   - `src/agent/trace_localizer.py` (stdlib) поднял `RE2-OB+TT` (`n=120`) с `86/120 (71.7%)` до **`99/120 (82.5%) T1 / 110/120 (91.7%) T3`** (на строго невидимом `rep=2`: `RE2-TT` `22/30 = 73.3%`, `RE2-OB` `28/30 = 93.3%`, fallback без трейсов `RE2-SS` `29/30 = 96.7%`).
9. **[DONE — `wave3-shared-exemplar-store-and-real-calibration`] Wave 3: multi-worker SQLite WAL + реальный калибратор:**
   - `ExemplarMemory` поддерживает SQLite WAL (`.db`/`.sqlite`, `<f4` `float32` BLOB, `BEGIN IMMEDIATE`, `version` sync между воркерами, замок `embedding_model` + `embedding_dim`) и идемпотентный `migrate_json_to_sqlite()`.
   - Добавлен model-agnostic `scripts/calibrate_real_incidents.py` (санитизация, строгий `time`/`group` split, Clopper-Pearson 95% upper FPR). Позже выполнен Option A (`917` чистых SO-постов, `0` FP, `fpr_upper_95 <= 0.0084`) и Option B (Docker L4 oracle `3/3`, объединённый `n=986`).
10. **[DONE — `ceac698`, `50971e3`] Waves 4 & 5: мультимодальные логи (`RE3`) и калибровка `poisson_wald`:**
   - Добавлен pure-stdlib `src/agent/log_localizer.py` (`error_rate_series` + `novel_template_series`). На `RE3 rep=2+3` Wave 4 дал `39/54 (72.2%)` vs `25/54`, но `RE2-OB rep=1` просел `28/30 → 18/30`.
   - Wave 5 исправил 2 общих бага (`_HEX_RE`/числа `USD247.82` в `normalize_log_template()` + взрыв `1e-6` → two-sample `poisson_wald`), добившись **0 регрессий на всех 5 наборах**: **`80/114 (70.2%) T1 / 102/114 (89.5%) T3`** (`RE2-OB`: `28/30`, `RE2-TT`: `23/30`, `RE3`: `29/54`; `--with-logs` оставлен opt-in; для кодовых багов `legacy+novel` даёт `42/54 T1 / 54/54 T3`).
11. **[DONE — `4e02fa2`, `931e2e6`] Waves 6 & 6B: live range/log коннекторы и Track C L4 config-drift rollback:**
   - Pure-stdlib `summarize_log_entries()`, `PrometheusClient.query_range()`, `LokiClient.query_window()` (`sanitize_log()`), `MULTIMODAL_LIVE_LOGS_ENABLED=false` и `collect_live_multimodal_telemetry()` подключены в `webhook_worker.py`.
   - Добавлен секрет-безопасный `render_config_drift_remediations()`; живой Docker L4 (`eval_l4_sandbox.py --no-llm`): Track A `nginx_413` **`True`**, Track C **`2/2`**, Track B **`3/3` отказ**.

### Открытые идеи (если продолжать дальше)
- Живой **Jaeger / Tempo** read-only коннектор для наполнения `service_trace_anomalies` и `trace_graph` в продакшне (сейчас трейсы подключаются через `eval_rcaeval.py` или переданный `telemetry` dict).
- Полный LLM-прогон 3-трекового `eval_l4_sandbox.py` (Track A+B+C вместе) на корпоративной `deepseek-v4.1-flash`.
- Проверка `core20` + 5 EN/RU OOD-кейсов после внедрения `SAFE_ABSTAIN` (экономия лишних tool calls).

---

## 5. [CORE IDENTITY] Экономический каскад: Strong Remote Teacher LLM → Runbook + `SRE-Jev` → `$0` локально

Почему проект **не теряет** свою идентичность при подключении сильной удалённой модели (`OpenAICompatibleLLMClient` уже vendor-neutral и переключается через `.env`):

- **Проблема ноутбука:** на локальной `qwen2.5:3b` слабый *учитель* не обгоняет детерминированный пайплайн, поэтому экономия от обхода LLM неочевидна.
- **Реальная бизнес-ценность каскада с Frontier LLM (Claude / GPT / Gemini / Qwen-72B):**
  1. На **новом** сложном инциденте (нет совпадения / `SAFE_ABSTAIN`) вызывается сильная платная удалённая модель, усиленная фактами телеметрии и config drift.
  2. После проверки человеком (`draft-first` + `replay`) решение превращается в **верифицированный ранбук** и **обучающий пример**.
  3. На всех **повторных** инцидентах этого класса локальный детерминированный слой + `SRE-Jev` отдают решение за `<0.1 с` за **`$0.00` токенов**, не оплачивая дорогую LLM снова.
- **Как честно доказать эту гипотезу (план эксперимента):**
  - Добавить счётчик `estimated_llm_cost_usd` (по `prompt_tokens` / `completion_tokens` из ответа OpenAI-совместимого API) и метрику **Cost Deflection Rate** (% повторных инцидентов, решённых локально без платного вызова). — **DONE (`3776d91`)**
  - Сравнить **на одном и том же `unseen v3` / `RCAEval`**:
    1. Только детерминированное ядро (`$0.00`).
    2. Локальная `qwen2.5:3b` (`$0.00`).
    3. Сильная удалённая модель (Teacher) **без** кэширования/Jev (`100%` стоимости).
    4. **Каскад (Teacher на 1-й раз → Runbook + `SRE-Jev` replay на повторы)** — показать реальную точность *и* реальную экономию `$` на потоке повторяющихся алертов.
  - **Статус Phase 6 — DONE:** `scripts/eval_cost_cascade.py`, `benchmarks/results/cost_cascade_results.json`, [COST_CASCADE_REPORT.md](COST_CASCADE_REPORT.md). На frozen `unseen_v3` (`n=8`): deterministic L1 `7/8`, L2-cause `5/5`, L3 `8/8`, `$0.00`; remote `deepseek-v4.1-flash` `single_turn` L1 `7/8`, L2 `4/5`, L3 `4/8`, `30,724` tokens, `$0.013301`; `react` L1 `7/8`, L2 `3/5`, L3 `6/8`, `58,926` tokens, `$0.014234`. 100-alert analytical simulation: conservative Cost Deflection Rate `86.96%` (savings `76.23%` / `82.49%`), inclusive `100%` (`91.97%` / `91.94%`). `SRE-Jev FAST_PATH` `0/8` — Jev savings not claimed. Local `qwen2.5:3b` N/A on WSL (Ollama unavailable).

