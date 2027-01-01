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

Оригинальный `data/runbooks/` не изменялся. В копии размечены 20 наиболее частых
кандидатов `FAST_PATH` (включая sibling-пары `nginx_502_bad_gateway` /
`nginx_502_unix_socket_failed`, `nginx_502_bad_gateway` / `nginx_504_gateway_timeout`,
`jvm_gc_overhead_limit_exceeded` / `jvm_oom_heap_space`). Отчёт:
`benchmarks/results/verified_fast_path_eval_annotated.json`.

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

### Синтетические `probe_facts` для размеченных ранбуков

Для 20 размеченных ранбуков добавлен фикстурный набор
`tests/fixtures/verified_fast_path/annotated_probe_episodes.jsonl`: по два эпизода
на ранбук — с фактами, подтверждающими `confirm`, и с фактами, срабатывающими на
`contradict`. Запуск:

```bash
python scripts/eval_verified_fast_path.py \
  --dataset annotated_probe=tests/fixtures/verified_fast_path/annotated_probe_episodes.jsonl \
  --runbooks-dir data/runbooks_annotated \
  --output benchmarks/results/verified_fast_path_eval_annotated_probe_fixture.json
```

Результат (`benchmarks/results/verified_fast_path_eval_annotated_probe_fixture.json`):

| Режим | FAST_PATH | Верных | Заблокировано отпечатком | Заблокировано пробой | `confirmed` | `contradicted` |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 40 | 40 | 0 | 0 | — | — |
| `fingerprint_only` | 40 | 40 | 0 | 0 | — | — |
| `fingerprint+probe` | 20 | 20 | 0 | 20 | 20 | 20 |

То есть отпечаток пропускает все 40 эпизодов (он не различает подтверждающие и
противоречащие факты), а probe-гейт оставляет ровно 20 подтверждённых и блокирует
20 противоречащих. Это проверяется тестом
`test_eval_script_annotated_probe_fixture_confirms_and_contradicts`.
