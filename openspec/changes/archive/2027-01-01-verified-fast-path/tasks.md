# Tasks

## 1. Структурный отпечаток инцидента

- [x] 1.1 Добавить модуль извлечения отпечатка (`service`, `dependency`, `error_class`, `http_code`, `config_key`, `log_template`) с переиспользованием `normalize_log_template` и distinctive tokens; проверить unit-тестами полный, частичный и человекочитаемый вход.
- [x] 1.2 Реализовать проверку совместимости отпечатков со статусами `match`/`mismatch`/`incomplete` и политикой `lenient`/`strict`/`off`; проверить тестами sibling-пары (`lock_timeout` vs `statement_timeout`), несовпадение сервиса и неполные поля.
- [x] 1.3 Добавить настройку `JEV_FINGERPRINT_POLICY` (дефолт `lenient`) и задокументировать её в `.env.example` и README; проверить загрузку настроек и дефолтное поведение.
- [x] 1.4 Добавить поля отпечатка и статуса в `IncidentReport` и `agent_steps`; проверить тестами сериализацию и причины отказа при `mismatch`/`incomplete`.

## 2. Контракт метаданных ранбука

- [x] 2.1 Добавить парсер необязательных fenced-блоков `incident-fingerprint` и `verification-probe` (JSON) в загрузку ранбука; проверить тестами валидный блок, отсутствие блока и некорректный JSON.
- [x] 2.2 Добавить валидацию спецификации пробы (адаптер, цель, запрос/argv, операции `confirm`/`contradict`) и fail-closed поведение для некорректного блока; проверить тестами неизвестный `op`, пустой запрос и опасную команду.
- [x] 2.3 Расширить `RunbookService.save_and_index` и `runbook_synthesizer` опциональными `fingerprint` и `verification_probe` с записью блоков в markdown; проверить round-trip тестом.
- [x] 2.4 Добавить примеры размеченных ранбуков в `tests/fixtures/` и раздел для авторов ранбуков в `docs/`; проверить, что `data/runbooks/` не изменён.

## 3. Pluggable адаптеры и read-only безопасность

- [x] 3.1 Ввести протокол адаптера и `ProbeObservation`; реализовать адаптеры `docker_exec`, `postgresql`, `redis`, `kubernetes_exec`, `prometheus` с таймаутами и redaction; проверить unit-тестами с fake runner.
- [x] 3.2 Реализовать read-only allowlist для проб (SQL `SELECT`/`SHOW`/`EXPLAIN`, read-only Redis-команды, argv без shell) и отклонение изменяющих команд; проверить тестами destructive-команды.
- [x] 3.3 Добавить настройки целей адаптеров и таймаутов (`JEV_PROBE_*`) и задокументировать их в `.env.example` и README; проверить, что секреты не попадают в логи и отчёт.
- [x] 3.4 Добавить тесты redaction для `facts`, `summary` и `raw_redacted`; проверить отсутствие секретов в сериализованном результате.

## 4. Гейт перед FAST_PATH

- [x] 4.1 Реализовать безопасный вычислитель условий (`path`, `op`, `value`) без `eval`; проверить тестами все операции и отсутствующий путь.
- [x] 4.2 Реализовать `VerificationProbeGate`, который использует переданный `probe_facts` или запускает адаптер и возвращает `confirmed`/`contradicted`/`unavailable`/`not_declared` с причиной; проверить тестами с fake-адаптерами.
- [x] 4.3 Встроить fingerprint gate и probe gate в `Orchestrator._try_fast_path` до сборки отчёта с политиками `JEV_PROBE_POLICY` (дефолт `abstain`) и `JEV_PROBE_MISSING_POLICY` (дефолт `allow`); проверить тестами все ветки: confirmed, contradicted, unavailable/abstain, unavailable/allow_unverified, not_declared/allow.
- [x] 4.4 Добавить поля `probe_status`/`probe_reason` и метрики по статусам; проверить тестами отчёт и счётчики.
- [x] 4.5 Обновить `docs/ARCHITECTURE.md`, `docs/PRODUCTION_APPLICABILITY.md` и README описанием гейта, дефолтов и отката; проверить, что документация соответствует фактическим настройкам.

## 5. Память примеров и обратная связь

- [x] 5.1 Добавить опциональный `fingerprint` в `ExemplarRecord` и nullable-колонку `fingerprint_json` в SQLite с идемпотентной миграцией; проверить round-trip JSON/SQLite и миграцию существующей БД.
- [x] 5.2 Фильтровать несовместимые примеры в `ExemplarMemory.match` при наличии отпечатка; проверить тестом, что sibling-примеры не смешиваются.
- [x] 5.3 Считать и сохранять отпечаток в `POST /api/v1/feedback`; проверить API-тестом запись примера с отпечатком.
- [x] 5.4 Обновить документацию по памяти примеров и обратной связи; проверить, что описаны дефолты и совместимость со старыми примерами.

## 6. Офлайн-оценка

- [x] 6.1 Добавить `scripts/eval_verified_fast_path.py` с режимами `baseline`, `fingerprint_only`, `fingerprint+probe` и метриками (FAST_PATH, ложные FAST_PATH, sibling-ошибки, потерянные верные ответы, доли `not_declared`/`unavailable`); проверить запуск на маленьком fixture и JSON-отчёт.
- [x] 6.2 Прогнать оценку на замороженных данных (`unseen_v3`, `real_v5`, `real_v6`, `real_v8_al`, `so_clean`) и сохранить baseline/gated метрики в новый файл результатов; проверить, что отчёт содержит все метрики и не перезаписывает существующие файлы.
- [x] 6.3 Добавить тесты метрик оценки на синтетических кейсах; проверить расчёт precision/recall и долей статусов.
- [x] 6.4 Задокументировать запуск и интерпретацию оценки в `docs/`; проверить, что команда из документации выполняется как написано.

## 7. Интеграционные проверки

- [x] 7.1 Запустить `ruff check .` и `pytest`; проверить, что новые тесты проходят, а существующие падения не связаны с изменением.
- [x] 7.2 Прогнать smoke-сценарий полного пайплайна с fixture-ранбуком, содержащим probe, и fake-адаптером; проверить поля отчёта и выбранный маршрут.
- [x] 7.3 Проверить, что защищённые файлы не изменены (`git diff -- data/runbooks data/jev_models/router_model.json` пуст) и в новых артефактах нет секретов.
