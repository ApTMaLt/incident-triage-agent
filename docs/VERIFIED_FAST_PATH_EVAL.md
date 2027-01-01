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
  --runbooks-dir data/runbooks_annotated \
  --output benchmarks/results/verified_fast_path_eval_annotated_strict.json
```

Дефолтные политики: `--fingerprint-policy strict`, `--probe-policy abstain`,
`--probe-missing-policy allow`. Их можно переопределить флагами. Флаг `--split`
фильтрует строки по полю `split` (например, `test` или `cal`) для оценки на
отложенной части датасета. Скрипт откажется перезаписывать существующий отчёт; для
осознанной перезаписи добавьте `--force`.

## Метрики

Для каждого набора и режима отчёт содержит:

- `total` / `labeled` — всего строк / строк с ожидаемым ранбуком;
- `baseline_fast_path_count` / `baseline_correct_count` — сколько строк baseline
  отправил в `FAST_PATH` / сколько из них были верными;
- `fast_path_count` — сколько эпизодов прошло в `FAST_PATH` после гейта;
- `correct_fast_path_count` — из них с ожидаемым ранбуком;
- `false_fast_path_count` — ложные `FAST_PATH` (включая OOD-эпизоды без ожидаемого
  ранбука);
- `sibling_errors` — ложные `FAST_PATH` на ранбук того же сервиса, но другой ошибки;
- `lost_correct_answers` — верные `FAST_PATH` baseline, которые гейт заблокировал;
- `precision` — `correct_fast_path_count / fast_path_count`;
- `recall_labeled` — `correct_fast_path_count / labeled`;
- `recall_baseline_correct` — `correct_fast_path_count / baseline_correct_count`;
- `recall` — устаревший алиас `recall_labeled` (оставлен для совместимости);
- `blocked_by_fingerprint_count` / `blocked_by_probe_count`;
- `fingerprint_status_counts` (`match` / `mismatch` / `incomplete` / `invalid` /
  `off` / `not_evaluated`);
- `probe_status_counts` (`confirmed` / `contradicted` / `unavailable` / `timeout` /
  `error` / `not_declared` / `invalid` / `not_evaluated`) — заполняется только в
  режиме `fingerprint+probe`;
- `probe_scenario_counts` — распределение синтетических сценариев фикстуры;
- `probe_not_declared_share` / `probe_unavailable_share` / `probe_timeout_share` /
  `probe_error_share` — доли от `total`;
- `probe_confirmed_fast_path_count` / `unconfirmed_fast_path_count` — в режиме
  `fingerprint+probe`: сколько прошедших `FAST_PATH` имели подтверждённую пробу, а
  сколько прошли без подтверждения (например, `not_declared` или
  `allow_unavailable`);
- `fingerprint_mismatch_fields` — по каким полям чаще всего расходились отпечатки.

Важно: `correct_fast_path_count` означает совпадение с ожидаемым ранбуком, а не
подтверждение пробой. Проходы без подтверждения не называются «correct» в смысле
подтверждённой пробы: они видны в `unconfirmed_fast_path_count` и должны
интерпретироваться отдельно.

## Интерпретация

- Рост `precision` при снижении `false_fast_path_count` и `sibling_errors` означает,
  что отпечаток отсекает чужие/соседние ранбуки.
- `lost_correct_answers` — цена гейта: сколько верных ответов ушло в `SLOW_PATH`.
- **Дефолтная политика отпечатка — `strict`** (fail-closed): неполный отпечаток
  блокирует `FAST_PATH`. `lenient` — явный opt-in, который пропускает случай, когда
  неполны обе стороны; `off` выключает гейт.
- `probe_not_declared_share` показывает, какая доля эпизодов пришлась на ранбуки без
  блока `verification-probe`. При `JEV_PROBE_MISSING_POLICY=allow` (дефолт) такие
  ранбуки не блокируются, но их проходы учитываются как `unconfirmed_fast_path_count`.
- `probe_unavailable_share` — доля эпизодов, где проба объявлена, но фактов/адаптера
  нет; при `JEV_PROBE_POLICY=abstain` они блокируются.
- `contradicted` и `invalid` проба всегда дают жёсткий `SAFE_ABSTAIN`.
- `timeout` и `error` всегда блокируют `FAST_PATH` и деградируют в `SLOW_PATH`, даже
  при `allow_unavailable`.
- `unavailable` при `abstain` блокирует `FAST_PATH` (деградация в `SLOW_PATH`), при
  явном `allow_unavailable` пропускает без подтверждения. `allow_unverified` —
  устаревший алиас `allow_unavailable`.
- `not_declared` следует `JEV_PROBE_MISSING_POLICY`: `allow` пропускает, `abstain`
  блокирует.

## Актуальные результаты (strict по умолчанию)

### Размеченная копия 100/100 (`data/runbooks_annotated/`)

Все 100 ранбуков содержат валидные блоки `incident-fingerprint` и
`verification-probe`. Покрытие и сохранность исходного `data/runbooks/` проверяет
тест `test_runbook_annotation_coverage_and_original_corpus_preserved`.

Режим `fingerprint_only`, политики `strict` / `abstain` / `allow`
(`benchmarks/results/verified_fast_path_eval_annotated_strict.json`):

| Набор | FAST_PATH | Верных | Ложных | Sibling | Потеряно верных | Precision | Recall labeled | Recall baseline correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `real_v5` | 7 | 5 | 2 | 0 | 6 | 0.7143 | 0.0435 | 0.4545 |
| `real_v6` | 110 | 108 | 2 | 2 | 121 | 0.9818 | 0.1374 | 0.4716 |
| `real_v8_al` | 21 | 21 | 0 | 0 | 11 | 1.0000 | 0.0700 | 0.6562 |
| `so_clean` | 28 | 28 | 0 | 0 | 19 | 1.0000 | 0.5385 | 0.5957 |

`unseen_v3` в baseline не имеет `FAST_PATH`-эпизодов, поэтому все режимы дают 0.
На размеченной копии `lenient` даёт те же цифры, что и `strict`: все 100 отпечатков
полные, поэтому различие политик проявляется только на неполных отпечатках.
Отчёт `lenient`: `benchmarks/results/verified_fast_path_eval_annotated_lenient.json`.

### Исходные ранбуки (`data/runbooks/`)

Оригинальный каталог не изменялся. Отчёт
`benchmarks/results/verified_fast_path_eval.json` (strict / abstain / allow):

| Набор | FAST_PATH | Верных | Ложных | Sibling | Потеряно верных | Precision | Recall labeled | Recall baseline correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `real_v5` | 7 | 5 | 2 | 0 | 6 | 0.7143 | 0.0435 | 0.4545 |
| `real_v6` | 115 | 113 | 2 | 2 | 116 | 0.9826 | 0.1438 | 0.4934 |
| `real_v8_al` | 21 | 21 | 0 | 0 | 11 | 1.0000 | 0.0700 | 0.6562 |
| `so_clean` | 28 | 28 | 0 | 0 | 19 | 1.0000 | 0.5385 | 0.5957 |

### Почему `fingerprint+probe` с `abstain` режет `FAST_PATH`

В замороженных JSONL-наборах нет поля `probe_facts`, поэтому для размеченных
ранбуков проба объявлена, но фактов для неё нет: гейт возвращает `unavailable`.
При дефолтном `JEV_PROBE_POLICY=abstain` такие эпизоды блокируются
(`blocked_by_probe_count`: `128` на `real_v5`, `270` на `real_v6`, `32` на
`real_v8_al`, `52` на `so_clean`). Это ожидаемое поведение fail-closed: объявленная
проба без фактов не должна пропускать `FAST_PATH`.

Если запустить с `--probe-policy allow_unavailable`, недоступные пробы проходят без
подтверждения, и `fingerprint+probe` совпадает с `fingerprint_only` по числу
`FAST_PATH`, но все такие проходы попадают в `unconfirmed_fast_path_count`
(`benchmarks/results/verified_fast_path_eval_annotated_allow_unavailable.json`).
Чтобы увидеть `confirmed` / `contradicted` на реальных данных, нужны либо
`probe_facts` в датасете, либо live-адаптеры; синтетический пример с фактами —
`tests/fixtures/verified_fast_path/annotated_probe_episodes.jsonl`.

### Анализ ложных срабатываний `real_v5`

При `strict` на `real_v5` остаются 2 ложных `FAST_PATH`, оба — OOD-строки без
`expected_runbook` (оценка считает такие строки ложными по определению):

- `se_stackoverflow_28476643` — вопрос про дефолтный `client_max_body_size` в nginx;
  отпечаток совпал с `nginx_413_request_entity_too_large.md` по
  `service=nginx`, `error_class=request_entity_too_large`, `http_code=413`;
- `se_stackoverflow_45352880` — вопрос про `Invalid parameter: redirect_uri` в
  Keycloak; отпечаток совпал с `keycloak_invalid_redirect_uri_logout.md` по
  `service=keycloak`, `error_class=invalid_redirect_uri`.

Размеченное расхождение `nginx_413_request_entity_too_large` против
`nginx_upstream_too_big_header` при `strict` блокируется: у кандидата
`error_class=bad_gateway`, у инцидента — `request_entity_too_large`, срабатывает
`mismatch`. Ранее при `lenient` оно проходило, потому что оба отпечатка были
неполными; после заполнения `error_class` у размеченных ранбуков и добавления
ключевых слов извлечения это расхождение закрыто.

### Аудит порога `SIBLING_LOG_TEMPLATE_THRESHOLD`

Порог `0.1` в `src/agent/incident_fingerprint.py` выбран как заведомо низкий
априорный порог (любое нетривиальное пересечение токенов). Чтобы не опираться
только на `real_v6`, выполнена проверка на отложенных сплитах через `--split`:

| Набор / сплит | Порог 0.1: FAST / верных / ложных | Порог 0.2: FAST / верных / ложных |
|---|---|---|
| `real_v6` train | 72 / 72 / 0 | 64 / 64 / 0 |
| `real_v6` test | 19 / 19 / 0 | 18 / 18 / 0 |
| `real_v6` cal | 19 / 17 / 2 | 17 / 16 / 1 |
| `real_v5` test | 1 / 1 / 0 | 1 / 1 / 0 |
| `real_v5` cal | 1 / 1 / 0 | 1 / 1 / 0 |
| `so_clean` test | 17 / 17 / 0 | 15 / 15 / 0 |
| `so_clean` cal | 11 / 11 / 0 | 11 / 11 / 0 |

Повышение порога до `0.2` убирает одно sibling-ложное срабатывание на `real_v6 cal`,
но теряет верные ответы на `real_v6 test` и `train` и на `so_clean test`. Порог
`0.1` оставлен как компромисс; ограничение зафиксировано в комментарии к константе
и в этом разделе.

### Синтетические `probe_facts` и сценарии адаптеров

Для 20 размеченных ранбуков добавлен фикстурный набор
`tests/fixtures/verified_fast_path/annotated_probe_episodes.jsonl` (100 эпизодов):
по пять сценариев на ранбук — `confirmed`, `contradicted`, `unavailable`,
`timeout`, `error`. Для `confirmed`/`contradicted` заданы `probe_facts`; для
`unavailable`/`timeout`/`error` — `probe_observation` со статусом адаптера. Запуск:

```bash
python scripts/eval_verified_fast_path.py \
  --dataset annotated_probe=tests/fixtures/verified_fast_path/annotated_probe_episodes.jsonl \
  --runbooks-dir data/runbooks_annotated \
  --probe-policy abstain \
  --output benchmarks/results/verified_fast_path_eval_annotated_probe_fixture.json

python scripts/eval_verified_fast_path.py \
  --dataset annotated_probe=tests/fixtures/verified_fast_path/annotated_probe_episodes.jsonl \
  --runbooks-dir data/runbooks_annotated \
  --probe-policy allow_unavailable \
  --output benchmarks/results/verified_fast_path_eval_annotated_probe_fixture_allow_unavailable.json
```

Сравнение политик probe-гейта:

| Политика | Режим | FAST_PATH | Верных по ранбуку | Заблокировано пробой | `confirmed` | `contradicted` | `unavailable` | `timeout` | `error` | Подтверждено пробой | Без подтверждения |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `abstain` | `baseline` | 100 | 100 | 0 | — | — | — | — | — | — | — |
| `abstain` | `fingerprint_only` | 100 | 100 | 0 | — | — | — | — | — | — | — |
| `abstain` | `fingerprint+probe` | 20 | 20 | 80 | 20 | 20 | 20 | 20 | 20 | 20 | 0 |
| `allow_unavailable` | `fingerprint+probe` | 40 | 40 | 60 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |

`probe_scenario_counts` в обоих отчётах: `confirmed=20`, `contradicted=20`,
`unavailable=20`, `timeout=20`, `error=20`. При `abstain` проходят только
подтверждённые пробы; `contradicted`, `timeout`, `error` и `unavailable`
блокируются. При `allow_unavailable` проходит только дополнительный сценарий
`unavailable` (20 проходов без подтверждения); `contradicted`, `timeout` и `error`
по-прежнему блокируются. В таблице «Верных по ранбуку» — совпадение с ожидаемым
ранбуком; 20 проходов без подтверждения при `allow_unavailable` не являются
подтверждёнными пробой и учтены в колонке «Без подтверждения».

**Дефолтная политика probe-гейта — `abstain`** (fail-closed): объявленная, но
недоступная проба не должна пропускать `FAST_PATH`. `allow_unavailable` — явный
opt-in для окружений без probe-инфраструктуры; на замороженных наборах без
`probe_facts` он совпадает с `fingerprint_only` по числу проходов, но все они
остаются неподтверждёнными. Значение по умолчанию совпадает в `src/core/config.py`
и `.env.example`.

## Ограничения

- Фикстуры синтетические и не заменяют shadow-mode проверку на реальных системах.
  Они проверяют контракт гейта и политики, но не измеряют частоту ложных
  неподтверждённых проходов в продакшене; поэтому `abstain` остаётся безопасным
  дефолтом.
- В замороженных наборах нет `probe_facts`, поэтому `fingerprint+probe` на них
  проверяет только ветку `unavailable` / `not_declared`, а не реальное
  подтверждение гипотез.
- Сквозная оценка (`fingerprint + probe + Jev + ExemplarMemory + teacher`) и
  внешние бенчмарки (OpenRCA/ITBench/AIOpsLab, постмортемы, offline replay, pilot
  kit) вынесены в отдельное изменение.
- Исторические отчёты ранних этапов (`verified_fast_path_eval_cleaned.json`,
  `verified_fast_path_eval_annotated_cleaned.json`,
  `verified_fast_path_eval_annotated_probe_fixture_cleaned.json`,
  `verified_fast_path_eval_annotated.json`,
  `verified_fast_path_eval_annotated_allow_unverified.json`) сохранены как
  артефакты прошлых прогонов и не отражают текущие дефолты и семантику probe.

Тесты на все исходы и политики:
`test_eval_script_annotated_probe_fixture_confirms_and_contradicts`,
`test_eval_script_annotated_probe_fixture_policy_comparison`,
`test_all_annotated_probe_commands_are_safe_readonly` и
`test_sibling_pair_probes_distinguish_hypotheses`.
