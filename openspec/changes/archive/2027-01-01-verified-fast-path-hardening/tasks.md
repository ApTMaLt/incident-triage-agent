# Tasks

## 1. Политика неполных отпечатков

- [x] 1.1 Уточнить `apply_fingerprint_policy` и `compare_fingerprints`: `strict` блокирует любой неполный отпечаток, `lenient` блокирует неполный отпечаток одной стороны при полном другой, `off` отключает гейт; проверить тестами в `tests/test_incident_fingerprint.py`.
- [x] 1.2 Добавить тесты на все комбинации `strict`/`lenient`/`off` и полный/неполный инцидент/кандидат; `pytest tests/test_incident_fingerprint.py` проходит.
- [x] 1.3 Прогнать `scripts/eval_verified_fast_path.py` на `unseen_v3`, `real_v5`, `real_v6`, `real_v8_al`, `so_clean` с `data/runbooks_annotated` для `strict` и `lenient`; сохранить отчёт и сравнить precision, recall и `lost_correct_answers`.
- [x] 1.4 Выбрать и задокументировать дефолтную политику в `docs/VERIFIED_FAST_PATH_EVAL.md` и `.env.example`; проверить, что дефолт совпадает со значением в `src/core/config.py`.

## 2. Определение сервиса

- [x] 2.1 Разобрать 7 потерь на `so_clean` (redis/linux, kubernetes/ssl, nginx/dns, kubernetes/kafka, docker/mongodb, docker/linux, postgresql/docker) и зафиксировать причины в тестах или комментариях.
- [x] 2.2 Уточнить извлечение `service`: приоритет явной телеметрии, канонизация алиасов, отсутствие угадывания при неоднозначности; проверить тестами в `tests/test_incident_fingerprint.py`.
- [x] 2.3 Добавить регрессионные тесты на 7 кейсов `so_clean` и на конфликт телеметрии/лога; `pytest tests/test_incident_fingerprint.py` проходит.
- [x] 2.4 Повторить офлайн-оценку и убедиться, что `lost_correct_answers` на `so_clean` снизился без роста `false_fast_path_count`; обновить отчёт.

## 3. Sibling-коллизии

- [x] 3.1 Добавить дискриминатор sibling: при совпадении `service` и `error_class`/`http_code` требовать `dependency`, `config_key` или сходство `log_template` выше порога; иначе возвращать `SAFE_ABSTAIN`.
- [x] 3.2 Добавить тесты на `jvm_gc_overhead_limit_exceeded`/`jvm_oom_heap_space` и `nginx_502_unix_socket_failed`/`nginx_502_bad_gateway`; `pytest tests/test_incident_fingerprint.py tests/test_verified_fast_path_gate.py` проходит.
- [x] 3.3 Прогнать офлайн-оценку и проверить, что sibling-коллизии не растут, а `false_fast_path_count` снижается; обновить отчёт.

## 4. Разметка ранбуков

- [x] 4.1 Аннотировать оставшиеся 80 ранбуков в `data/runbooks_annotated/` блоками `incident-fingerprint` и `verification-probe`; проверить `parse_runbook_metadata` без ошибок для всех 100.
- [x] 4.2 Добавить тест или скрипт проверки покрытия 100/100 и сохранности `data/runbooks/` (diff только по metadata-блокам); `pytest tests/test_verified_fast_path_learning.py` проходит.
- [x] 4.3 Обновить `docs/RUNBOOK_AUTHORING.md` и `docs/VERIFIED_FAST_PATH_EVAL.md` с покрытием 100/100 и результатами оценки.

## 5. Probe-фикстуры и политики

- [x] 5.1 Расширить `tests/fixtures/verified_fast_path/annotated_probe_episodes.jsonl` сценариями `unavailable`, `timeout`, `error` в дополнение к `confirmed` и `contradicted`.
- [x] 5.2 Добавить тесты на все исходы и на применение `abstain`/`allow_unverified`; `pytest tests/test_verification_probe.py tests/test_verified_fast_path_learning.py` проходит.
- [x] 5.3 Прогнать офлайн-оценку probe-фикстуры для обеих политик и сохранить отчёты; проверить, что `blocked_by_probe_count` и `probe_status_counts` соответствуют ожиданиям.
- [x] 5.4 Обновить `docs/VERIFIED_FAST_PATH_EVAL.md` таблицей сравнения политик и ограничением синтетических фикстур.

## 6. Интеграция и завершение

- [x] 6.1 Прогнать полный `pytest` и `ruff check .`; убедиться, что все тесты проходят и линтер чист.
- [x] 6.2 Проверить, что `data/runbooks/`, `data/jev_models/router_model.json` и замороженные holdout-файлы не изменены; `git diff -- data/runbooks data/jev_models/router_model.json` пуст.
- [x] 6.3 После ревью архивировать `verified-fast-path` и `verified-fast-path-hardening` (`openspec archive ...`), проверить `openspec validate --specs --strict`; push выполнять только по отдельному разрешению.
