# Офлайн-оценка verified fast path

Скрипт `scripts/eval_verified_fast_path.py` детерминированно сравнивает три режима
гейта перед `FAST_PATH` на замороженных JSONL-наборах:

- `baseline` — решение роутера без отпечатка и пробы;
- `fingerprint_only` — добавлен структурный отпечаток;
- `fingerprint+probe` — добавлены отпечаток и verification probe.

Скрипт не вызывает живые адаптеры и не обращается к продакшену: факты пробы берутся
из полей `probe_facts` / `readonly_probe` строки датасета, а содержимое ранбуков — из
`--runbooks-dir`. Это делает оценку воспроизводимой и безопасной.

## Запуск

```bash
python scripts/eval_verified_fast_path.py \
  --dataset unseen_v3=project_archive/results/incident_factory/unseen_v3_episodes.jsonl \
  --dataset real_v5=data/external/real_v5/real_incidents_v2_judged.jsonl \
  --dataset real_v6=data/external/real_v6/real_inscope_v6_prepared.jsonl \
  --dataset real_v8_al=data/external/real_v8_al/al_v8_prepared.jsonl \
  --dataset so_clean=data/external/so_clean/so_rejudge_judged.jsonl \
  --runbooks-dir data/runbooks \
  --output benchmarks/results/verified_fast_path_eval.json
```

Скрипт откажется перезаписывать существующий отчёт; для осознанной перезаписи
добавьте `--force`. Политики можно переопределить флагами
`--fingerprint-policy`, `--probe-policy`, `--probe-missing-policy`.

## Метрики

Для каждого набора и режима отчёт содержит:

- `fast_path_count` — сколько эпизодов прошло в `FAST_PATH`;
- `correct_fast_path_count` — из них с ожидаемым ранбуком;
- `false_fast_path_count` — ложные `FAST_PATH` (включая OOD-эпизоды без ожидаемого ранбука);
- `sibling_errors` — ложные `FAST_PATH` на ранбук того же сервиса, но другой ошибки;
- `lost_correct_answers` — верные `FAST_PATH` baseline, которые гейт заблокировал;
- `precision` / `recall` — по размеченным эпизодам;
- `blocked_by_fingerprint_count` / `blocked_by_probe_count`;
- `fingerprint_status_counts` (`match` / `mismatch` / `incomplete` / `invalid` / `off`);
- `probe_status_counts` (`confirmed` / `contradicted` / `unavailable` / `unverified` / `not_declared` / `invalid`);
- `probe_not_declared_share` / `probe_unavailable_share`;
- `fingerprint_mismatch_fields` — по каким полям чаще всего расходились отпечатки.

## Интерпретация

- Рост `precision` при снижении `false_fast_path_count` и `sibling_errors` означает,
  что отпечаток отсекает чужие/соседние ранбуки.
- `lost_correct_answers` — цена гейта: сколько верных ответов ушло в `SLOW_PATH`.
  Для `lenient`-политики она ниже, для `strict` — выше.
- `probe_not_declared_share` показывает, какая доля эпизодов пришлась на ранбуки без
  блока `verification-probe`. Пока ранбуки не размечены, probe-гейт при дефолтном
  `JEV_PROBE_MISSING_POLICY=allow` не меняет маршрут, но метрика показывает
  потенциал разметки.
- `probe_unavailable_share` — доля эпизодов, где проба объявлена, но фактов/адаптера
  нет; при `JEV_PROBE_POLICY=abstain` они блокируются.

## Зафиксированный прогон

### Исходные ранбуки (`data/runbooks/`)

Отчёт сохранён в `benchmarks/results/verified_fast_path_eval.json` (дефолтные
политики: `lenient` / `abstain` / `allow`). Кратко:

| Набор | Режим | FAST_PATH | Верных | Ложных | Sibling | Потеряно верных | Precision |
|---|---|---:|---:|---:|---:|---:|---:|
| `real_v5` | baseline | 128 | 11 | 117 | 18 | 0 | 0.0859 |
| `real_v5` | fingerprint_only | 32 | 5 | 27 | 5 | 6 | 0.1562 |
| `real_v6` | baseline | 270 | 229 | 41 | 31 | 0 | 0.8481 |
| `real_v6` | fingerprint_only | 226 | 205 | 21 | 21 | 24 | 0.9071 |
| `real_v8_al` | baseline | 32 | 32 | 0 | 0 | 0 | 1.0000 |
| `real_v8_al` | fingerprint_only | 23 | 23 | 0 | 0 | 9 | 1.0000 |
| `so_clean` | baseline | 52 | 47 | 5 | 0 | 0 | 0.9038 |
| `so_clean` | fingerprint_only | 30 | 29 | 1 | 0 | 18 | 0.9667 |

`unseen_v3` в baseline не имеет `FAST_PATH`-эпизодов, поэтому все режимы дают 0.
Режим `fingerprint+probe` на этом прогоне совпадает с `fingerprint_only`, потому что
в `data/runbooks/` пока нет блоков `verification-probe` (файлы защищены от изменения);
отчёт фиксирует `probe_not_declared_share` для каждого набора.

### Размеченная копия (`data/runbooks_annotated/`)

Оригинальный `data/runbooks/` не изменялся. На первом этапе в копии были размечены
20 наиболее частых кандидатов `FAST_PATH` (включая sibling-пары
`nginx_502_bad_gateway` / `nginx_502_unix_socket_failed`,
`nginx_502_bad_gateway` / `nginx_504_gateway_timeout`,
`jvm_gc_overhead_limit_exceeded` / `jvm_oom_heap_space`). Отчёт того этапа:
`benchmarks/results/verified_fast_path_eval_annotated.json`. Актуальные результаты
полной разметки 100/100 — в разделе «Полная разметка 100/100 и выбор политик».

| Набор | Режим | FAST_PATH | Верных | Ложных | Sibling | Потеряно верных | Precision |
|---|---|---:|---:|---:|---:|---:|---:|
| `real_v5` | baseline | 128 | 11 | 117 | 18 | 0 | 0.0859 |
| `real_v5` | fingerprint_only | 36 | 8 | 28 | 5 | 3 | 0.2222 |
| `real_v6` | baseline | 270 | 229 | 41 | 31 | 0 | 0.8481 |
| `real_v6` | fingerprint_only | 230 | 212 | 18 | 18 | 17 | 0.9217 |
| `real_v8_al` | baseline | 32 | 32 | 0 | 0 | 0 | 1.0000 |
| `real_v8_al` | fingerprint_only | 27 | 27 | 0 | 0 | 5 | 1.0000 |
| `so_clean` | baseline | 52 | 47 | 5 | 0 | 0 | 0.9038 |
| `so_clean` | fingerprint_only | 38 | 37 | 1 | 0 | 10 | 0.9737 |

Разметка улучшила `fingerprint_only` относительно исходных ранбуков: на `real_v5`
precision выросла с `0.1562` до `0.2222`, а потерянных верных ответов стало меньше
(`6 → 3`); на `real_v6` precision выросла с `0.9071` до `0.9217`, ложных стало `18`
вместо `21`, а потерянных верных — `17` вместо `24`; на `real_v8_al` потерянных
верных стало `5` вместо `9`; на `so_clean` precision выросла с `0.9667` до `0.9737`,
а потерянных верных — `10` вместо `18`.

### Очистка извлечения отпечатка

Из `_extract_config_key` убран fallback на произвольные snake_case-токены из текста
лога (`fetch_head`, `node_modules`, `style_1`, `docker_ckan` и т. п.): теперь
`config_key` берётся только из известных ключей конфигурации или явного
`config_drift`. `error_class` нормализуется к общему словарю (`ECONNREFUSED` →
`connection_refused`, `OutOfMemoryError` → `oom`, `40P01` → `deadlock`,
`WRONGTYPE` → `wrongtype`, `SSLError` → `ssl_error`), а ключевые слова ошибок
проверяются раньше имён исключений и fallback на `config_key`. HTTP-код с фразой
причины (`502 Bad Gateway`) имеет приоритет над общим `HTTP 503` в тексте.

Отчёты после очистки:

- `benchmarks/results/verified_fast_path_eval_cleaned.json` — исходные ранбуки;
- `benchmarks/results/verified_fast_path_eval_annotated_cleaned.json` — размеченная
  копия;
- `benchmarks/results/verified_fast_path_eval_annotated_probe_fixture_cleaned.json` —
  синтетический probe-фикстур (результат не изменился: 20 `confirmed` / 20
  `contradicted`).

Исходные ранбуки (`data/runbooks/`):

| Набор | Режим | FAST_PATH | Верных | Ложных | Sibling | Потеряно верных | Precision |
|---|---|---:|---:|---:|---:|---:|---:|
| `real_v5` | baseline | 128 | 11 | 117 | 18 | 0 | 0.0859 |
| `real_v5` | fingerprint_only | 45 | 9 | 36 | 7 | 2 | 0.2000 |
| `real_v6` | baseline | 270 | 229 | 41 | 31 | 0 | 0.8481 |
| `real_v6` | fingerprint_only | 253 | 227 | 26 | 26 | 2 | 0.8972 |
| `real_v8_al` | baseline | 32 | 32 | 0 | 0 | 0 | 1.0000 |
| `real_v8_al` | fingerprint_only | 32 | 32 | 0 | 0 | 0 | 1.0000 |
| `so_clean` | baseline | 52 | 47 | 5 | 0 | 0 | 0.9038 |
| `so_clean` | fingerprint_only | 39 | 38 | 1 | 0 | 9 | 0.9744 |

Размеченная копия (`data/runbooks_annotated/`):

| Набор | Режим | FAST_PATH | Верных | Ложных | Sibling | Потеряно верных | Precision |
|---|---|---:|---:|---:|---:|---:|---:|
| `real_v5` | baseline | 128 | 11 | 117 | 18 | 0 | 0.0859 |
| `real_v5` | fingerprint_only | 47 | 11 | 36 | 7 | 0 | 0.2340 |
| `real_v6` | baseline | 270 | 229 | 41 | 31 | 0 | 0.8481 |
| `real_v6` | fingerprint_only | 254 | 229 | 25 | 25 | 0 | 0.9016 |
| `real_v8_al` | baseline | 32 | 32 | 0 | 0 | 0 | 1.0000 |
| `real_v8_al` | fingerprint_only | 32 | 32 | 0 | 0 | 0 | 1.0000 |
| `so_clean` | baseline | 52 | 47 | 5 | 0 | 0 | 0.9038 |
| `so_clean` | fingerprint_only | 41 | 40 | 1 | 0 | 7 | 0.9756 |

Эффект очистки: на размеченной копии `lost_correct_answers` упал до нуля на
`real_v5`, `real_v6` и `real_v8_al` (было `3`, `17`, `5`), на `so_clean` — с `10`
до `7` (оставшиеся потери — расхождения `service`, а не шумные токены). На исходных
ранбуках потери упали с `6 → 2`, `24 → 2`, `9 → 0`, `18 → 9`. Цена — рост
`false_fast_path_count` на `real_v5` (`28 → 36`) и `real_v6` (`18 → 25`): часть
ложных срабатываний раньше блокировалась именно шумным `error_class` из
snake_case-токена, а теперь отпечаток стал `incomplete` и при `lenient` пропускается.
Precision на `real_v6` при этом снизилась незначительно (`0.9217 → 0.9016`), на
`real_v5` и `so_clean` выросла. Оставшиеся sibling-коллизии (`jvm_gc_overhead_limit_exceeded`
/ `jvm_oom_heap_space`, `nginx_502_unix_socket_failed` / `nginx_502_bad_gateway`)
требуют более специфичных дискриминаторов, чем общий `error_class=oom` или
`http_code=502`.

### Почему `fingerprint+probe` с `abstain` режет `FAST_PATH`

В замороженных JSONL-наборах нет поля `probe_facts`, поэтому для размеченных
ранбуков проба объявлена, но фактов для неё нет: гейт возвращает `unavailable`.
При дефолтном `JEV_PROBE_POLICY=abstain` такие эпизоды блокируются
(`blocked_by_probe_count`: `65` на `real_v5`, `129` на `real_v6`, `17` на
`real_v8_al`, `27` на `so_clean`). Это ожидаемое поведение fail-closed: объявленная
проба без фактов не должна пропускать `FAST_PATH`.

Если запустить с `--probe-policy allow_unverified`, недоступные пробы проходят с
пометкой `unverified`, и `fingerprint+probe` совпадает с `fingerprint_only`
(`benchmarks/results/verified_fast_path_eval_annotated_allow_unverified.json`).
Чтобы увидеть `confirmed` / `contradicted` на реальных данных, нужны либо
`probe_facts` в датасете, либо live-адаптеры; синтетический пример с фактами —
`tests/fixtures/verified_fast_path/episodes.jsonl`.

### Полная разметка 100/100 и выбор политик

В `data/runbooks_annotated/` размечены все 100 ранбуков: каждый содержит валидные
блоки `incident-fingerprint` и `verification-probe`. Покрытие и сохранность
исходного `data/runbooks/` проверяет тест
`test_runbook_annotation_coverage_and_original_corpus_preserved` (сравнение после
удаления metadata-блоков). Отчёты полной разметки:

- `benchmarks/results/verified_fast_path_eval_annotated_lenient.json`;
- `benchmarks/results/verified_fast_path_eval_annotated_strict.json`.

Сравнение `fingerprint_only` (дефолтные `probe_policy=abstain`,
`probe_missing_policy=allow`):

| Набор | Политика | FAST_PATH | Верных | Ложных | Sibling | Потеряно верных | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `real_v5` | `lenient` | 8 | 4 | 4 | 1 | 7 | 0.5000 | 0.0348 |
| `real_v5` | `strict` | 3 | 3 | 0 | 0 | 8 | 1.0000 | 0.0261 |
| `real_v6` | `lenient` | 116 | 114 | 2 | 2 | 115 | 0.9828 | 0.1450 |
| `real_v6` | `strict` | 88 | 87 | 1 | 1 | 142 | 0.9886 | 0.1107 |
| `real_v8_al` | `lenient` | 21 | 21 | 0 | 0 | 11 | 1.0000 | 0.0700 |
| `real_v8_al` | `strict` | 14 | 14 | 0 | 0 | 18 | 1.0000 | 0.0467 |
| `so_clean` | `lenient` | 27 | 27 | 0 | 0 | 20 | 1.0000 | 0.5192 |
| `so_clean` | `strict` | 25 | 25 | 0 | 0 | 22 | 1.0000 | 0.4808 |

**Дефолтная политика отпечатка — `lenient`.** Она сохраняет больше верных ответов
(`recall` выше на `real_v6`, `real_v8_al` и `so_clean`), при этом precision остаётся
высокой (`0.9828` на `real_v6`, `1.0000` на `real_v8_al` и `so_clean`). `strict`
даёт максимальную precision, но сильнее режет recall на данных с неполными логами;
его можно включить явно через `JEV_FINGERPRINT_POLICY=strict`. Значение по умолчанию
совпадает в `src/core/config.py` и `.env.example`.

Изменения определения сервиса и sibling-дискриминатора:

- `service` берётся из явной телеметрии/инцидента, затем из канонизированного
  алиаса лога; при неоднозначности остаётся пустым. Это устранило 7 потерь
  `so_clean` из-за неверного сервиса (`redis`/`linux`, `kubernetes`/`ssl`,
  `nginx`/`dns`, `kubernetes`/`kafka`, `docker`/`mongodb`, `docker`/`linux`,
  `postgresql`/`docker`); регрессии закреплены в
  `test_service_detection_regressions_for_so_clean_cases`.
- Sibling-коллизии при совпадении `service` и `error_class`/`http_code` требуют
  `dependency`, `config_key` или сходство `log_template` выше порога; иначе
  возвращается `ambiguous` (`SAFE_ABSTAIN`). Выбор строки ошибки для
  `log_template` теперь ищет характерные фразы (`OutOfMemoryError`, `Java heap
  space`, `GC overhead limit`, `Service Unavailable`, `permission denied` и т. п.)
  и для длинных однострочных логов берёт окно вокруг фразы, а не первые 200
  символов; кавычки вокруг фразы ошибки не маскируются в `<str>`. Это вернуло
  часть верных ответов на `real_v6` (`fast_path_count` `102 → 116`,
  `lost_correct_answers` `129 → 115`, `ambiguous` `16 → 8`) и `so_clean`
  (`25 → 27`, потери `22 → 20`) без роста `false_fast_path_count` и
  `sibling_errors` (`2` и `2` на `real_v6`). Оставшиеся `ambiguous`-потери на
  `real_v6` (5 верных ответов) — это логи без различающей фразы sibling
  (`OutOfMemoryError` без `heap space`/`GC overhead`, конфигурационный вопрос про
  `timeout` в HAProxy); по спецификации в этом случае возвращается `SAFE_ABSTAIN`,
  а не выбор sibling.

### Синтетические `probe_facts` и сценарии адаптеров

Для 20 размеченных ранбуков добавлен фикстурный набор
`tests/fixtures/verified_fast_path/annotated_probe_episodes.jsonl` (100 эпизодов):
по пять сценариев на ранбук — `confirmed`, `contradicted`, `unavailable`,
`timeout`, `error`. Для `confirmed`/`contradicted` заданы `probe_facts`; для
`unavailable`/`timeout`/`error` — `probe_observation` со статусом адаптера, который
гейт трактует как `unavailable`. Запуск:

```bash
python scripts/eval_verified_fast_path.py \
  --dataset annotated_probe=tests/fixtures/verified_fast_path/annotated_probe_episodes.jsonl \
  --runbooks-dir data/runbooks_annotated \
  --probe-policy abstain \
  --output benchmarks/results/verified_fast_path_eval_annotated_probe_fixture.json

python scripts/eval_verified_fast_path.py \
  --dataset annotated_probe=tests/fixtures/verified_fast_path/annotated_probe_episodes.jsonl \
  --runbooks-dir data/runbooks_annotated \
  --probe-policy allow_unverified \
  --output benchmarks/results/verified_fast_path_eval_annotated_probe_fixture_allow_unverified.json
```

Сравнение политик probe-гейта:

| Политика | Режим | FAST_PATH | Верных | Заблокировано пробой | `confirmed` | `contradicted` | `unavailable` | `unverified` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `abstain` | `baseline` | 100 | 100 | 0 | — | — | — | — |
| `abstain` | `fingerprint_only` | 100 | 100 | 0 | — | — | — | — |
| `abstain` | `fingerprint+probe` | 20 | 20 | 80 | 20 | 20 | 60 | 0 |
| `allow_unverified` | `fingerprint+probe` | 80 | 80 | 20 | 20 | 20 | 0 | 60 |

`probe_scenario_counts` в обоих отчётах: `confirmed=20`, `contradicted=20`,
`unavailable=20`, `timeout=20`, `error=20`. При `abstain` проходят только
подтверждённые пробы; `contradicted` и все недоступные/ошибочные сценарии
блокируются. При `allow_unverified` недоступные/таймаут/ошибка проходят с пометкой
`unverified`, а `contradicted` по-прежнему блокируется.

**Дефолтная политика probe-гейта — `abstain`** (fail-closed): объявленная, но
недоступная проба не должна пропускать `FAST_PATH`. `allow_unverified` — явный
opt-in для окружений без probe-инфраструктуры; на замороженных наборах без
`probe_facts` он совпадает с `fingerprint_only`. Значение по умолчанию совпадает в
`src/core/config.py` и `.env.example`.

Ограничение: фикстуры синтетические и не заменяют shadow-mode проверку на реальных
системах. Они проверяют контракт гейта и политики, но не измеряют частоту ложных
`unverified`-проходов в продакшене; поэтому `abstain` остаётся безопасным дефолтом.
Тесты на все исходы и политики:
`test_eval_script_annotated_probe_fixture_confirms_and_contradicts` и
`test_eval_script_annotated_probe_fixture_policy_comparison`.
