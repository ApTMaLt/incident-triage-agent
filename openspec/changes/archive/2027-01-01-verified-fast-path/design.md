# Design

## Context

См. `proposal.md` — Why. Текущее состояние, которое определяет подход:

- `Orchestrator._try_fast_path` выбирает кандидата через `search_knowledge_base`, считает эмбеддинг и вызывает `SREJevArbiter.route`. `ExemplarMemory` — cosine kNN с замками `service_mismatch`, `best_pos_source == top_source` и `margin`.
- `readonly_probes.py` уже умеет обобщённый config drift (`pg_settings`, Redis `CONFIG GET`, container state) с redaction, но вызывается только из benchmark-скриптов (`scripts/run_factory_v*.py`, `scripts/eval_l4_sandbox.py`) и захардкожен на `factory-*` контейнеры.
- `signature_matcher.py` извлекает distinctive tokens и config-параметры; `log_localizer.normalize_log_template` нормализует шаблон лога.
- Ранбуки — markdown без front matter; метаданные можно добавить опциональными fenced-блоками.
- `IncidentReport` не содержит полей о проверке гипотезы.
- Ограничения: нет доступа к реальным системам; существующие ранбуки и примеры не должны сломаться; пробы только read-only и без утечки секретов.

## Goals / Non-Goals

**Goals:**
- Структурный отпечаток инцидента и его использование как ключа/гейта.
- Контракт verification probe в ранбуке и pluggable адаптеры.
- Гейт перед `FAST_PATH` с явной политикой для недоступной пробы и неполного отпечатка.
- Наблюдаемость и офлайн-оценка на существующих данных.
- Обратная совместимость для ранбуков и примеров без метаданных.

**Non-Goals:**
- Реальный shadow-пилот и доступ к прод-системам.
- Новые публичные бенчмарки, k8s-демо и pilot kit.
- Структурированный вывод учителя и настоящая дистилляция.
- Авто-ретрен, версионирование модели и drift-мониторинг.
- Изменение защищённых файлов (`data/runbooks/`, `data/jev_models/router_model.json`, frozen holdouts).

## Decisions

### 1. Формат структурного отпечатка

Отпечаток — канонический JSON-объект с полями:

```json
{
  "service": "postgresql",
  "dependency": "order-svc",
  "error_class": "lock_timeout",
  "http_code": null,
  "config_key": "lock_timeout",
  "log_template": "fatal: canceling statement due to lock timeout on relation <str>"
}
```

- `service` — канонизированный сервис (как в `_canonical_service` / `detect_target_service` / telemetry root).
- `dependency` — сервис-зависимость из телеметрии или упоминания в логе; `null`, если не определена.
- `error_class` — самый специфичный класс ошибки: SQLSTATE, имя исключения, `config_key` или нормализованный класс (`timeout`, `connection_refused`, `oom`, `5xx`).
- `http_code` — код из лога/телеметрии, если есть.
- `config_key` — ключ из `config_drift` или snake_case-параметр из лога; приоритет у `config_drift`.
- `log_template` — `normalize_log_template` от самой информативной строки ошибки.

Эмбеддинг остаётся отдельным сигналом и не входит в структурный ключ. Отпечаток считается детерминированно из входа, без обращения к целевой системе.

**Совместимость кандидата и инцидента:**
- `service` MUST совпадать после канонизации.
- Если у обоих есть `config_key`, они MUST совпадать.
- Если у обоих есть `error_class`, они MUST совпадать.
- Если у обоих есть `http_code`, они MUST совпадать.
- Если структурных полей недостаточно, статус — `incomplete`; политика `JEV_FINGERPRINT_POLICY` решает, блокировать или пропускать с пометкой.

Альтернатива — сравнивать только `log_template` или только эмбеддинг — отклонена: она не решает sibling-коллизии (`lock_timeout` vs `statement_timeout`).

### 2. Контракт verification probe в ранбуке

В markdown-ранбуке добавляются два необязательных fenced-блока с JSON:

````markdown
```incident-fingerprint
{"service": "postgresql", "error_class": "lock_timeout", "config_key": "lock_timeout"}
```

```verification-probe
{
  "adapter": "postgresql",
  "target": "shop",
  "query": "SELECT name, setting FROM pg_settings WHERE name = 'lock_timeout'",
  "confirm": {"path": "pg_settings.lock_timeout", "op": "!=", "value": "5000"},
  "contradict": {"path": "pg_settings.lock_timeout", "op": "==", "value": "5000"}
}
```
````

- Блоки парсятся из `runbook_content` при загрузке кандидата; отсутствие блока — валидное состояние (`not_declared`).
- `confirm` и `contradict` — структурированные условия без `eval`: `path` (dot-notation в `facts`), `op` (`==`, `!=`, `>`, `<`, `>=`, `<=`, `contains`, `exists`, `not_exists`, `in`, `not_in`), `value`.
- Если задан только `confirm`, его ложный результат трактуется как `contradicted`.
- Некорректный JSON или неизвестный `op` — ошибка валидации ранбука; в runtime такой ранбук не допускается к `FAST_PATH` и логируется причина.
- JSON выбран вместо YAML, чтобы не добавлять зависимость и не рисковать неоднозначным парсингом.

### 3. Pluggable адаптеры проб

Вводится протокол адаптера: `name`, `available()`, `run(spec) -> ProbeObservation` (`status`: `ok`/`unavailable`/`error`, `facts`, `summary`, `raw_redacted`).

Адаптеры:
- `docker_exec` — `container`, `argv` (без shell-интерполяции).
- `postgresql` — DSN/цель, `query` (только `SELECT`/`SHOW`/`EXPLAIN`).
- `redis` — URL/цель, read-only команда (`CONFIG GET`, `INFO`, `GET`, `SCAN`, `TTL`, `TYPE`, `LLEN`, `HGETALL`).
- `kubernetes_exec` — namespace, pod/selector, container, `argv`.
- `prometheus` — URL, `query` (HTTP GET).

Существующий `readonly_probes.py` сохраняет обратную совместимость и переиспользует общие функции redaction/парсинга. Цели адаптеров задаются конфигурацией/переменными окружения, а не именами `factory-*` контейнеров.

**Безопасность:** команды проб проверяются тем же классом правил, что и `CommandRiskGuardrail`; всё, что не классифицировано как `SAFE_READONLY`, отклоняется до выполнения. SQL и Redis-команды дополнительно проверяются по allowlist. Секреты редактируются до попадания в `facts`, `summary`, отчёт и логи.

### 4. Гейт и политики

Гейт выполняется в `Orchestrator._try_fast_path` после того, как `arbiter.route` вернул `FAST_PATH`, но до сборки отчёта:

1. Извлечь отпечаток инцидента.
2. Проверить совместимость с отпечатком ранбука-кандидата.
3. Если ранбук объявляет `verification-probe`, выполнить пробу (или использовать уже переданный `probe_facts`, если он покрывает условие).
4. Применить политику.

Статусы и поведение:

| Ситуация | Статус | Поведение по умолчанию |
|---|---|---|
| Отпечаток совместим | `match` | продолжить |
| Отпечаток несовместим | `mismatch` | `SAFE_ABSTAIN` |
| Отпечаток неполный | `incomplete` | `JEV_FINGERPRINT_POLICY=lenient` → продолжить с пометкой; `strict` → `SAFE_ABSTAIN` |
| Проба подтверждает | `confirmed` | `FAST_PATH` |
| Проба противоречит | `contradicted` | `SAFE_ABSTAIN` |
| Проба недоступна | `unavailable` | `JEV_PROBE_POLICY=abstain` → `SAFE_ABSTAIN`; `allow_unverified` → `FAST_PATH` с пометкой |
| Ранбук не объявляет пробу | `not_declared` | `JEV_PROBE_MISSING_POLICY=allow` → `FAST_PATH`; `abstain` → `SAFE_ABSTAIN` |

Дефолты (`lenient`, `abstain`, `allow`) сохраняют текущее поведение для существующих ранбуков и примеров. Строгие режимы включаются после обогащения ранбуков и офлайн-оценки.

### 5. Интеграция с памятью и обратной связью

- `ExemplarRecord` получает опциональное поле `fingerprint` (JSON). В SQLite добавляется nullable-колонка `fingerprint_json` с идемпотентной миграцией `ALTER TABLE`; JSON-режим остаётся совместимым.
- `ExemplarMemory.match` при наличии отпечатка у запроса и примера фильтрует несовместимые примеры до cosine-ранжирования; при отсутствии отпечатка работает как раньше.
- `POST /api/v1/feedback` при регистрации примера считает и сохраняет отпечаток.
- `RunbookService.save_and_index` и `runbook_synthesizer` принимают опциональные `fingerprint` и `verification_probe` и записывают блоки в markdown. Ручное редактирование ранбука также поддерживается.

### 6. Наблюдаемость

В `IncidentReport` добавляются опциональные поля:
- `incident_fingerprint: dict[str, Any] | None`
- `fingerprint_status: str | None`
- `probe_status: str | None`
- `probe_reason: str | None`

В `agent_steps` добавляются короткие шаги о совпадении отпечатка и результате пробы. Метрики: счётчики по `fingerprint_status` и `probe_status`, чтобы видеть долю `not_declared`/`unavailable` и эффект гейта.

### 7. Офлайн-оценка

Новый скрипт `scripts/eval_verified_fast_path.py`:
- вход: JSONL с `raw_log`, `service`, ожидаемым ранбуком/вердиктом и сплитом; каталог ранбуков;
- режимы: `baseline` (текущий `FAST_PATH`), `fingerprint_only`, `fingerprint+probe`;
- метрики: число `FAST_PATH`, ложные `FAST_PATH` (чужой ранбук), sibling-ошибки, потерянные верные ответы, доля `not_declared`/`unavailable`, recall/precision;
- данные: `project_archive/results/incident_factory/unseen_v3_episodes.jsonl`, `data/external/real_v5`, `real_v6`, `real_v8_al`, `so_clean` (пути передаются аргументами, не хардкодятся);
- замороженные сплиты не перетюниваются; отчёт показывает baseline и gated рядом.

## Risks / Trade-offs

- [Латентность пробы] → таймаут (по умолчанию 2–5 с), выполнение только для ранбуков с объявленной пробой, опциональный кэш результата на короткий TTL.
- [Проба часто недоступна] → политика `allow_unverified` сохраняет recall, но ослабляет гарантию; `abstain` безопаснее, но увеличивает долю учителя. Оба режима наблюдаемы в метриках.
- [Ложные блокировки из-за неполного отпечатка] → дефолт `lenient`, статус `incomplete` в отчёте, офлайн-оценка потерь recall до включения `strict`.
- [Ошибки в метаданных ранбука] → валидация блоков при индексации; некорректный блок не допускает ранбук к `FAST_PATH` и логируется.
- [Безопасность проб] → allowlist, запрет shell-интерполяции, read-only guardrail, redaction, таймауты.
- [Обратная совместимость] → nullable-колонка, дефолтные политики, ранбуки без блоков валидны.
- [Утечка в оценке] → использовать только замороженные сплиты и явно разделять baseline/gated; не подбирать пороги на test.

## Migration Plan

1. Добавить извлечение отпечатка, парсинг блоков, адаптеры и гейт с дефолтными политиками (`lenient`, `abstain`, `allow`), чтобы поведение существующих ранбуков не изменилось.
2. Добавить nullable-колонку и сохранение отпечатка в `ExemplarMemory`; миграция идемпотентна.
3. Обогатить пилотный набор ранбуков (например, 15 in-stack) блоками `incident-fingerprint` и `verification-probe`.
4. Прогнать `scripts/eval_verified_fast_path.py` на замороженных данных; зафиксировать baseline и gated метрики.
5. Включить `strict`/`abstain` для обогащённых ранбуков; остальные оставить на `lenient`/`allow`.
6. Откат: вернуть дефолтные политики (`JEV_FINGERPRINT_POLICY=lenient`, `JEV_PROBE_POLICY=abstain`, `JEV_PROBE_MISSING_POLICY=allow`) или `off`; данные и ранбуки остаются совместимыми.

## Open Questions

- Нужно ли вырезать metadata-блоки из текста, который уходит в эмбеддинги и LLM, или оставлять их как полезный контекст? Решение не меняет спецификации и может быть принято на этапе реализации.
