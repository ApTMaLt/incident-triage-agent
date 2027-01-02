# Как сделать инструмент реально применимым в продакшене

Этот документ фиксирует итоговую, проверенную экспериментами архитектуру разделения ролей в `incident-triage-agent` — без завышенных обещаний и без попыток заставить один механизм решать чужие задачи.

> **Примечание по версиям:** разделы 1–2 ниже сохраняют исторический контекст эволюции `v3`/`v4` (`384-dim`). Актуальный стек в `v4.3.0` использует `Qwen/Qwen3-Embedding-0.6B-Q` (`1024-dim`, дефолт `v7.1_prod`) и opt-in `v10.2` (`LoRA v1`, `Symptom-Only dense + Full-text BM25 + z_col`, см. [SRE_JEV_EXPERIMENT.md](SRE_JEV_EXPERIMENT.md) Stage 23). Раздел `3a` актуален.

## 1. Почему «одна модель на всё» или «одни правила на всё» не работают

Наши собственные замеры (Phase 1–6b) показали пределы каждого подхода:

| Подход | Где силён | Где честно проваливается |
|---|---|---|
| **Детерминированный код (`telemetry_localizer` + `config_drift`)** | Точно и за `<0.1 s` (`$0`) видит *факты*: кто упал, какие параметры уехали (`lock_timeout`, `maxclients`, `proxy_read_timeout`), есть ли точное совпадение в базе | Не умеет **придумывать решение для нового сбоя**, которого ещё нет в ранбуках; на `RCAEval RE1-OB` без `z-score` просел до `1/25 (4%)` из-за привязки к dependency-метрикам нашей фабрики |
| **`strict_rule` (exact / ≥2 токена из `error_signature + service`)** | Идеален на **повторяющихся машинных алертах** с одинаковой строкой ошибки (`0.001 s`, `$0`, `6/6` в Phase 6b) | Хрупок при смене языка (EN↔RU), формата стектрейса, версии клиента или **человеческих заявках**. При накоплении 15–20 похожих ранбуков одного сервиса общие токены (`postgresql`, `timeout`, `error`) начинают вызывать **ложные срабатывания** |
| **Глобальный `SRE-Jev v3` (`LogisticRegression` на 11 признаках)** | Отличная калибровка (`brier=0.0364`, `ece=0.0202`), жёсткий предохранитель `service_mismatch` (`SAFE_ABSTAIN` остановил `16/22` на фабрике и `10/12` на курированных постмортемах) | **Не умеет учиться с 1–2 подтверждённых кейсов**: 2 строки фидбека (`w=2.0`) растворяются в `2 163` базовых строках (`~0.18%`), двигая вероятность на `+0.0015…+0.015` — порог `tau_hi=0.99` не пробивается |
| **Frontier LLM (`deepseek-v4.1-flash`)** | На **новом** сбое читает факты телеметрии/`config_drift`, синтезирует понятный разбор и пишет **черновик нового ранбука** (`$0.0017` за 2 черновика в Phase 6b, `10/10` команд прошли guardrail) | Медленнее кода в `50–86×` (`7–12 s` vs `0.14 s`), стоит денег на каждый вызов, не обыграла детерминированный слой на `unseen_v3` (`L2-cause 4/5` и `3/5` vs `5/5`, каскад `0/1`) |

## 2. Реально применимая 4-слойная архитектура

Вместо конкуренции «кто лучше» каждый слой закрывает **свой** канал входа:

```text
[Вход] Alertmanager / метрики / сырой лог / заявка человека (EN/RU)
   │
   ▼
[Слой 1] Детерминированное наблюдение (<0.1 s, $0)
   • Санитизация + strip_transport_wrappers
   • RED/USE телеметрия (+ будущий z-score для ресурсных сбоев cpu/mem/disk)
   • Обобщённый config_drift diff (pg_settings, Redis CONFIG GET * с redaction)
   → Даёт точные факты: ЧТО сломалось и ЧТО изменилось.
   │
   ▼
[Слой 2] Защитный контур и быстрая память (<1 ms, $0)
   • Жёсткий запрет service_mismatch == 1 → SAFE_ABSTAIN (нельзя обойти!)
   • strict_rule / точный код ошибки / config_drift → закрывает машинные повторы
   • SRE-Jev v4 Exemplar Memory (kNN по 384-dim мультиязычному эмбеддингу
     подтверждённых кейсов 👍/👎) → 1-shot перехват человеческих заявок,
     RU↔EN пересказов и сменивших формат трейсов БЕЗ переобучения и забывания!
   • Глобальный SRE-Jev v3 LR → общий калиброванный арбитр и SAFE_ABSTAIN
   │ (нет уверенного совпадения / новый сбой)
   ▼
[Слой 3] Teacher LLM (deepseek-v4.1-flash / другой OpenAI-совместимый API)
   • Вызывается ТОЛЬКО на действительно новых или спорных инцидентах
   • Получает точные факты Слоя 1 (не голый лог)
   • Пишет диагноз и ЧЕРНОВИК ранбука (draft-first, не попадает в прод сразу!)
   │
   ▼
[Слой 4] Человек + Дистилляция + Безопасное исполнение
   • Guardrail (NEEDS_APPROVAL / DESTRUCTIVE_BLOCKED) + HITL подтверждение
   • Типизированные шаблоны ранбуков (execution-template) вместо сырого markdown
   • Approve (1 клик) → promote ранбука + запись позитивного/негативного
     эталона в Exemplar Memory (мгновенно активно, 0.001 s!) + запись в
     feedback_dataset.jsonl для периодического переобучения глобальной LR.
```

## 3. Где проходит честная граница каждого быстрого механизма

- **`strict_rule` не выбрасываем:** для автоматических машинных алертов с уникальными кодами/параметрами (`lock_timeout=50`, `maxclients=5`) оно быстрее и строже всего.
- **`SRE-Jev v4 (Exemplar Memory)` не заменяет `config_drift`:**
  - Хорошо работает на **человеческих описаниях** (*«постгрес сбросил транзакцию, пока ждали блокировку строки»*), **смене языка (EN↔RU)** и **смене формата лога**.
  - **Честный предел:** если два *разных* сбоя звучат почти одинаково (отличается одно слово вроде `lock_timeout` vs `statement_timeout`), 384-мерные эмбеддинги могут сближаться. Поэтому поверх kNN обязательны **3 замка**:
    1. `service_mismatch == 0` (противоречие сервиса всегда блокирует `FAST_PATH`).
    2. `best_pos_source == top_source` (память не может вернуть удалённый или несовпадающий ранбук).
    3. **Негативные эталоны (`label=0`) и `margin`** (`max_pos_sim - max_neg_sim >= neg_margin`), откалиброванные на отложенных sibling-парах — не на тестовых кейсах.
- **Когда всё равно идём в Teacher LLM:** при любой коллизии соседей, отсутствии ранбука или новом параметре `config_drift`. В продакшене честный `SAFE_ABSTAIN` + передача фактов инженеру/LLM ценнее ложного `FAST_PATH`.

## 3a. Структурный отпечаток и verification probe перед `FAST_PATH`

Чтобы идея «Teacher → локальное замыкание» работала без доступа к реальному продакшену, перед выдачей ранбука без LLM добавлен двухступенчатый гейт:

1. **Структурный отпечаток** `(service, dependency, error_class, http_code, config_key, log_template)` сравнивает инцидент с кандидатом-ранбуком. Он отделён от эмбеддингов и ловит sibling-ошибки одного сервиса (`lock_timeout` vs `statement_timeout`). `mismatch` блокирует `FAST_PATH` всегда; `incomplete` при `JEV_FINGERPRINT_POLICY=strict` (дефолт, fail-closed) блокирует, при `lenient` пропускает только случай, когда неполны обе стороны, `off` выключает гейт.
2. **Verification probe** — необязательный fenced-блок `verification-probe` в ранбуке с read-only пробой (`docker_exec`, `postgresql`, `redis`, `kubernetes_exec`, `prometheus`) и структурированными условиями `confirm`/`contradict` без `eval`. `contradicted` и `invalid` дают жёсткий `SAFE_ABSTAIN`; `timeout` и `error` всегда блокируют `FAST_PATH` и деградируют в `SLOW_PATH`; `unavailable` при `JEV_PROBE_POLICY=abstain` (дефолт) блокирует `FAST_PATH` (деградация в `SLOW_PATH`), при явном `allow_unavailable` пропускает без подтверждения; ранбуки без блока управляются `JEV_PROBE_MISSING_POLICY=allow` (дефолт, обратная совместимость) или `abstain`. `allow_unverified` оставлен как устаревший алиас `allow_unavailable`.

**Аудит безопасности и качества:** все 100 probe-команд в `data/runbooks_annotated/` классифицируются `CommandRiskGuardrail` как `SAFE_READONLY` (включая обёртки `docker exec` / `kubectl exec`); вывод проб маскируется в `facts`, `summary` и `raw_redacted`, включая `redis-cli CONFIG GET *` и `pg_settings`; sibling-пары (`jvm_gc_overhead_limit_exceeded` / `jvm_oom_heap_space`, `nginx_502_bad_gateway` / `nginx_502_unix_socket_failed`, `nginx_upstream_too_big_header`) различаются пробами; порог `SIBLING_LOG_TEMPLATE_THRESHOLD=0.1` проверен на отложенных сплитах и задокументирован в [VERIFIED_FAST_PATH_EVAL.md](VERIFIED_FAST_PATH_EVAL.md).

**Откат без изменения кода:** `JEV_FINGERPRINT_POLICY=off` и `JEV_PROBE_MISSING_POLICY=allow` (или `JEV_PROBE_POLICY=allow_unavailable`) возвращают прежнее поведение. Все исходы видны в `IncidentReport` (`incident_fingerprint`, `fingerprint_status`, `probe_status`, `probe_reason`) и метриках `fingerprint_gate_total` / `verification_probe_gate_total`.

**Память примеров и обратная связь:** `ExemplarRecord` хранит опциональный `fingerprint` (JSON и SQLite-колонка `fingerprint_json` с идемпотентной миграцией). `ExemplarMemory.match`/`lookup` отфильтровывает несовместимые sibling-примеры, если у обоих есть отпечаток; старые примеры без отпечатка остаются совместимыми. `POST /api/v1/feedback` считает отпечаток из лога и сохраняет его в примере и `feedback_dataset.jsonl`, а синтезируемый черновик получает блок `incident-fingerprint`.

**Офлайн-оценка:** `scripts/eval_verified_fast_path.py` сравнивает режимы `baseline`, `fingerprint_only`, `fingerprint+probe` на замороженных JSONL-наборах без живых адаптеров. Запуск и интерпретация: [VERIFIED_FAST_PATH_EVAL.md](VERIFIED_FAST_PATH_EVAL.md).

## 4. Что ещё нужно для настоящего продакшена (roadmap)

1. ~~**Обобщённый `z-score` скорер сервисных метрик**~~ — **DONE (`0ae104d`, `eb48052`)**: `sum(log1p(z))` (3σ, без хардкода) дал **`127/165 (77.0%) T1 / 154/165 (93.3%) T3`** на `RE1 + unseen RE2` (`6/6` наборов выше бейзлайна).
2. ~~**Общее правило latency-only каскада**~~ — **DONE (`0ae104d`, `e8f050b`)**: подтверждено вживую на замороженном `unseen_v4` (`u4_cascade_redis_latency_pg`: `redis` `cascade_earliest_onset`, `p99=1229.2 ms`, `0` ошибок у корня; `L1 6/6`).
3. ~~**Заменить общий критерий `>= 2 токенов` в `strict_rule`**~~ — **DONE (`0ae104d`)**: `src/agent/signature_matcher.py` (`6/6` warm, `0/3` ложных попаданий в Phase 6b).
4. **Мультимодальный слой для плотных графов (`RCAEval RE2`):** — **DONE (`c5c25b0`)**: `src/agent/trace_localizer.py` (self-time + causal graph) поднял `RE2-OB+TT` с `86/120 (71.7%)` до **`99/120 (82.5%) T1 / 110/120 (91.7%) T3`** (на невидимом `rep=2`: `RE2-TT` `22/30 = 73.3%`, fallback `RE2-SS` `29/30 = 96.7%`).
5. **Настоящая многопользовательская эксплуатация:** — **SQLite WAL READY (`wave3`)**: `ExemplarMemory` поддерживает общий multi-worker store по пути `.db`/`.sqlite` (`JEV_EXEMPLAR_PATH=data/jev_models/exemplar_memory.db`, `<f4` `float32` BLOB, версионное обновление между инстансами, замок `embedding_model` + `embedding_dim`). Однократная миграция без удаления исходного JSON:
   ```bash
   python -c "from src.jev.exemplar_memory import migrate_json_to_sqlite; print(migrate_json_to_sqlite('data/jev_models/exemplar_memory.json', 'data/jev_models/exemplar_memory.db'))"
   ```
   Для multi-host кластера (`>1` машины) следующим шагом является вынос `exemplars` и `alert_queue` в Postgres/`pgvector` (или Redis).
6. **Накопление и честная калибровка реальных инцидентов:** — **HARNESS READY (`wave3`)**: используйте `python -m scripts.calibrate_real_incidents --input <real_incidents.jsonl> --split-mode time` (санитизация через `LogSanitizer`, строгий `dev`/`held_out_test` split, точные верхние границы Clopper-Pearson 95% на FPR). Никаких ограничений на `reasoning_tokens` или привязки к конкретным моделям не вводится.
