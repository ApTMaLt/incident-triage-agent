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
- `lost_from_fast_path_count` — верные `FAST_PATH` baseline, которые гейт
  заблокировал; это потеря из `FAST_PATH` (эпизод уходит в `SLOW_PATH`), а не
  потеря из системы;
- `lost_correct_answers` — устаревший алиас `lost_from_fast_path_count`;
- `precision` — `correct_fast_path_count / fast_path_count`;
- `fast_path_correct_share` — `correct_fast_path_count / labeled` (знаменатель —
  все размеченные строки, включая OOD-строки без `expected_runbook`);
- `recall_labeled` / `recall` — устаревшие алиасы `fast_path_correct_share`
  (оставлены для совместимости);
- `recall_baseline_correct` — `correct_fast_path_count / baseline_correct_count`;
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
интерпретироваться отдельно. В JSON-отчёте есть блок `metric_definitions` с
определениями знаменателей и семантикой `lost_from_fast_path_count`.

## Интерпретация

- Рост `precision` при снижении `false_fast_path_count` и `sibling_errors` означает,
  что отпечаток отсекает чужие/соседние ранбуки.
- `lost_from_fast_path_count` — цена гейта: сколько верных ответов ушло из
  `FAST_PATH` в `SLOW_PATH`. Это не потеря из системы: кандидат остаётся доступен
  медленному пути (`Jev` / teacher), поэтому метрика измеряет цену precision, а не
  регрессию recall.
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

> **Важно про таблицы ниже.** Таблицы `fingerprint_only` — это верхняя граница
> слоя отпечатков, а **не** поведение дефолтного `fingerprint+probe`. В
> замороженных наборах нет `probe_facts`, поэтому при дефолтном
> `JEV_PROBE_POLICY=abstain` все объявленные пробы получают `unavailable` и
> `FAST_PATH` равен **0** (на `real_v6` — 270 блокировок). Дефолтный
> `fingerprint+probe` на этих данных — ожидаемый fail-closed, а не баг.

### Размеченная копия 100/100 (`data/runbooks_annotated/`)

Все 100 ранбуков содержат валидные блоки `incident-fingerprint` и
`verification-probe`. Покрытие и сохранность исходного `data/runbooks/` проверяет
тест `test_runbook_annotation_coverage_and_original_corpus_preserved`.

Режим `fingerprint_only`, политики `strict` / `abstain` / `allow`
(`benchmarks/results/verified_fast_path_eval_annotated_strict.json`):

| Набор | FAST_PATH | Верных | Ложных | Sibling | Потеряно из FAST_PATH → SLOW_PATH | Precision | `fast_path_correct_share` (верных / размеченных) | Recall baseline correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `real_v5` | 6 | 5 | 1 | 0 | 6 | 0.8333 | 0.0435 (5/115) | 0.4545 |
| `real_v6` | 105 | 103 | 2 | 2 | 126 | 0.9810 | 0.1310 (103/786) | 0.4498 |
| `real_v8_al` | 21 | 21 | 0 | 0 | 11 | 1.0000 | 0.0700 (21/300) | 0.6562 |
| `so_clean` | 28 | 28 | 0 | 0 | 19 | 1.0000 | 0.5385 (28/52) | 0.5957 |

`unseen_v3` в baseline не имеет `FAST_PATH`-эпизодов, поэтому все режимы дают 0.
На размеченной копии `lenient` даёт те же цифры, что и `strict`: все 100 отпечатков
полные, поэтому различие политик проявляется только на неполных отпечатках.
Отчёт `lenient`: `benchmarks/results/verified_fast_path_eval_annotated_lenient.json`.

### Исходные ранбуки (`data/runbooks/`)

Оригинальный каталог не изменялся. Отчёт
`benchmarks/results/verified_fast_path_eval.json` (strict / abstain / allow):

| Набор | FAST_PATH | Верных | Ложных | Sibling | Потеряно из FAST_PATH → SLOW_PATH | Precision | `fast_path_correct_share` (верных / размеченных) | Recall baseline correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `real_v5` | 6 | 5 | 1 | 0 | 6 | 0.8333 | 0.0435 (5/115) | 0.4545 |
| `real_v6` | 110 | 108 | 2 | 2 | 121 | 0.9818 | 0.1374 (108/786) | 0.4716 |
| `real_v8_al` | 21 | 21 | 0 | 0 | 11 | 1.0000 | 0.0700 (21/300) | 0.6562 |
| `so_clean` | 28 | 28 | 0 | 0 | 19 | 1.0000 | 0.5385 (28/52) | 0.5957 |

### Дефолтный `fingerprint+probe` на замороженных данных

В замороженных JSONL-наборах нет поля `probe_facts`, поэтому для размеченных
ранбуков проба объявлена, но фактов для неё нет: гейт возвращает `unavailable`.
При дефолтном `JEV_PROBE_POLICY=abstain` такие эпизоды блокируются
(`blocked_by_probe_count`: `128` на `real_v5`, `270` на `real_v6`, `32` на
`real_v8_al`, `52` на `so_clean`), и `FAST_PATH` равен 0 на всех четырёх наборах.
Это ожидаемое поведение fail-closed: объявленная проба без фактов не должна
пропускать `FAST_PATH`. Таблицы `fingerprint_only` выше показывают, что дал бы
слой отпечатков, если бы проба была подтверждена или не объявлена.

Если запустить с `--probe-policy allow_unavailable`, недоступные пробы проходят без
подтверждения, и `fingerprint+probe` совпадает с `fingerprint_only` по числу
`FAST_PATH`, но все такие проходы попадают в `unconfirmed_fast_path_count`
(`benchmarks/results/verified_fast_path_eval_annotated_allow_unavailable.json`).
Чтобы увидеть `confirmed` / `contradicted` на реальных данных, нужны либо
`probe_facts` в датасете, либо live-адаптеры; синтетический пример с фактами —
`tests/fixtures/verified_fast_path/annotated_probe_episodes.jsonl`.

### Чувствительность к доступности проб (40% / 60% / 80%)

Скрипт `scripts/eval_verified_fast_path.py` поддерживает `--probe-availability`
(0..1) и `--availability-seed`. Для детерминированной доли строк с проходящим
отпечатком подставляются синтетические подтверждающие факты
(`synthetic_confirming_facts`), остальные строки остаются без фактов
(`unavailable`). Это проверяет механику доступности, а не точность проб:
синтетические факты всегда `confirmed`, поэтому `contradicted = 0` во всех
прогонах. Отчёты:
`benchmarks/results/verified_fast_path_eval_annotated_availability_0.4.json`,
`..._0.6.json`, `..._0.8.json`.

Режим `fingerprint+probe`, политика `abstain`, размеченные ранбуки:

| Доступность | Набор | FAST_PATH | Верных | Ложных | Precision | Потеряно из FAST_PATH → SLOW_PATH |
|---:|---|---:|---:|---:|---:|---:|
| 40% | `real_v5` | 2 | 1 | 1 | 0.5000 | 10 |
| 40% | `real_v6` | 51 | 50 | 1 | 0.9804 | 179 |
| 40% | `real_v8_al` | 9 | 9 | 0 | 1.0000 | 23 |
| 40% | `so_clean` | 10 | 10 | 0 | 1.0000 | 37 |
| 60% | `real_v5` | 3 | 2 | 1 | 0.6667 | 9 |
| 60% | `real_v6` | 65 | 64 | 1 | 0.9846 | 165 |
| 60% | `real_v8_al` | 14 | 14 | 0 | 1.0000 | 18 |
| 60% | `so_clean` | 16 | 16 | 0 | 1.0000 | 31 |
| 80% | `real_v5` | 3 | 2 | 1 | 0.6667 | 9 |
| 80% | `real_v6` | 88 | 86 | 2 | 0.9773 | 143 |
| 80% | `real_v8_al` | 18 | 18 | 0 | 1.0000 | 14 |
| 80% | `so_clean` | 24 | 24 | 0 | 1.0000 | 23 |

Рост доступности проб увеличивает число `FAST_PATH` и снижает
`lost_from_fast_path_count`. **Важная оговорка:** в офлайн-таблице `real_v6`
подготовленные строки не содержат `verdict`, поэтому `resolve_expected_runbook`
падает на `search_runbook`; OOD-строки, у которых `top1_source == search_runbook`,
считаются «верными». Поэтому колонка «Верных» на `real_v6` завышена, а «Ложных» —
занижено (синтетические подтверждающие факты подставляются и на OOD-строки).
Таблица показывает только механику доступности, а не безопасность или
экономию; для safety/economy выводов её использовать нельзя. В E2E
probe-sensitivity (ниже) OOD/PARTIAL/UNCOVERED строки исключены по
judged-вердикту.

### Сквозная оценка (E2E): гейт → teacher

Скрипт `scripts/eval_verified_fast_path_e2e.py` запускает реальный
`AgentOrchestrator.analyze_incident` (fingerprint gate + verification probe +
SRE-Jev + ExemplarMemory + teacher LLM) на случаях, которые офлайн-оценка
блокирует из `FAST_PATH` в `SLOW_PATH`.

Важные оговорки:

- `--route-mode recorded` (по умолчанию): офлайн blocked set определён
  записанным baseline-решением (`resolve_baseline_fast_path`). Продакшн-модель
  Jev консервативнее и на этих кейсах часто возвращает `SLOW_PATH`/`SAFE_ABSTAIN`
  ещё до гейта. Чтобы гейт действительно сработал на офлайн blocked set, harness
  вызывает реальный Jev, записывает его решение (`real_jev_route`) и форсирует
  `FAST_PATH` для записанного baseline. `--route-mode jev` оставляет маршрут Jev
  как есть. В диагностической выборке 20 blocked-кейсов `real_v6` реальный Jev
  вернул 0 `FAST_PATH` (10 `SLOW_PATH`, 10 `SAFE_ABSTAIN`), поэтому без
  `--route-mode recorded` гейт на этих кейсах не достигается.
- `ExemplarMemory` в продакшене пуст; для оценки он засевается из
  `data/external/jev_training_pool.jsonl` (200 записей: по одному позитиву на
  ранбук + негативы; точных пересечений логов с замороженными наборами нет).
  Это seed для оценки, а не продакшн-память.
- `--agent-mode react` для blocked-кейсов: в дефолтном `single_turn` гейт
  возвращает `SAFE_ABSTAIN`, который пропускает pre-fetch кандидата, и teacher
  часто возвращает abstain. В `react` teacher может вызвать `search_knowledge_base`.
- В замороженных наборах нет `probe_facts`; для probe-sensitivity E2E
  синтетические подтверждающие факты подставляются для доли строк. Это проверяет
  механику доступности, а не точность проб.
- Это не shadow-mode на реальных системах.

#### Blocked-кейсы: `react`, `route-mode recorded`

Отчёт `benchmarks/results/verified_fast_path_e2e_blocked_react.json` (163 кейса:
объединение blocked-множеств размеченных и исходных ранбуков; `strict`,
`abstain`, `ExemplarMemory` 200 записей, `react`, `max_turns=5`):

| Набор | Заблокировано | Выполнено | EXACT | Pickup | Pickup rate | Ложный abstain | Не тот ранбук | OOD | OOD abstain | PARTIAL | UNCOVERED | Стоимость, $ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `real_v5` | 6 | 6 | 6 | 3 | 0.5000 | 0 | 3 | 0 | 0 | 0 | 0 | 0.0098 |
| `real_v6` | 127 | 127 | 65 | 62 | 0.9538 | 1 | 2 | 31 | 19 | 24 | 7 | 0.2053 |
| `real_v8_al` | 11 | 11 | 9 | 9 | 1.0000 | 0 | 0 | 1 | 0 | 1 | 0 | 0.0127 |
| `so_clean` | 19 | 19 | 19 | 19 | 1.0000 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0220 |
| **Итого** | 163 | 163 | 99 | 93 | 0.9394 | 1 | 5 | 32 | 19 | 25 | 7 | 0.2498 |

Все 163 кейса выполнены без ошибок; `fast_path_bypass_count = 0` — гейт не
пропустил ни одного заблокированного кейса в `FAST_PATH`. В 148 из 163 кейсов
реальный Jev вернул `SLOW_PATH`/`SAFE_ABSTAIN`, поэтому baseline-маршрут был
форсирован для изоляции гейта; в 15 кейсах реальный Jev уже вернул `FAST_PATH`.
`fingerprint_status_counts`: `mismatch` 55, `incomplete` 86, `ambiguous` 5,
`match` 17 (последние заблокированы пробой `unavailable`).

Учитель подхватил 93 из 99 `EXACT_MATCH`-кейсов (93.94%), но:

- на `real_v5` pickup только 3/6: в трёх кейсах teacher выбрал sibling-ранбук
  (`nginx_502_unix_socket_failed`, `kubernetes_debug_previous_logs`,
  `consul_raft_leader_election_failed`) вместо ожидаемого;
- на `real_v6` 62/65 pickup, 1 ложный abstain и 2 неверных ранбука;
- OOD-abstention 19/32 (59.38%): в 13 OOD-кейсах teacher всё же назвал ранбук;
- `PARTIAL` 25 и `UNCOVERED` 7 не входят в pickup rate и требуют отдельного
  разбора.

Средняя задержка на кейс: `real_v5` 154.5 с (медиана 151.7 с), `real_v6` 70.2 с
(66.4 с), `real_v8_al` 59.0 с (57.9 с), `so_clean` 60.4 с (59.6 с). Суммарная
стоимость teacher-вызовов — $0.2498. Это подтверждает, что заблокированные
гейтом кейсы не теряются, но не гарантирует правильный ранбук на slow path:
качество teacher и выбор sibling-ранбука остаются ограничением.

#### Чувствительность к доступности проб: E2E (40% / 60% / 80%)

> **Исправлено после ревью.** Первый прогон включал OOD/PARTIAL/UNCOVERED
> строки `real_v6` (подготовленные строки без `verdict` падали на
> `search_runbook`), и синтетические подтверждающие факты подставлялись на них
> тоже. Из-за этого OOD-кейсы проходили в `FAST_PATH`, а OOD-abstention падал с
> ростом доступности. В исправленном harness `compute_probe_decided_cases`
> исключает строки с judged-вердиктом, отличным от `EXACT_MATCH`; таблица ниже
> пересчитана на исправленном наборе (110 кейсов вместо 157). Прежние цифры
> (157 кейсов, OOD-abstention 14/31 → 8/31) недействительны для
> safety/economy выводов.

Отчёты `benchmarks/results/verified_fast_path_e2e_probe_availability_0.4.json`,
`..._0.6.json`, `..._0.8.json` (`single_turn`, `route-mode recorded`,
`case-mode probe_sensitivity`, 110 кейсов: fingerprint проходит, проба решает;
для доступной доли подставлены синтетические подтверждающие факты). В этом
режиме `fast_path_count` — число кейсов, прошедших гейт (проба `confirmed`), а
не bypass; `fast_path_bypass_count` в отчёте равен ему как алиас.

| Доступность | Набор | Кейсов | Доступно | FAST_PATH (доступно) | SLOW_PATH (доступно) | FAST_PATH (недоступно) | SLOW_PATH (недоступно) | EXACT | Pickup | Ложный abstain | Стоимость, $ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 40% | `real_v5` | 5 | 1 | 1 | 0 | 0 | 4 | 5 | 4 | 1 | 0.0082 |
| 40% | `real_v6` | 58 | 30 | 29 | 1 | 0 | 28 | 58 | 36 | 22 | 0.0475 |
| 40% | `real_v8_al` | 19 | 8 | 8 | 0 | 0 | 11 | 19 | 14 | 5 | 0.0130 |
| 40% | `so_clean` | 28 | 10 | 5 | 5 | 0 | 18 | 28 | 16 | 12 | 0.0363 |
| 40% | **Итого** | 110 | 49 | 43 | 6 | 0 | 61 | 110 | 70 | 40 | 0.1050 |
| 60% | `real_v5` | 5 | 2 | 2 | 0 | 0 | 3 | 5 | 4 | 1 | 0.0059 |
| 60% | `real_v6` | 58 | 39 | 36 | 3 | 0 | 19 | 58 | 42 | 16 | 0.0369 |
| 60% | `real_v8_al` | 19 | 12 | 12 | 0 | 0 | 7 | 19 | 16 | 3 | 0.0057 |
| 60% | `so_clean` | 28 | 16 | 10 | 6 | 0 | 12 | 28 | 16 | 12 | 0.0308 |
| 60% | **Итого** | 110 | 69 | 60 | 9 | 0 | 41 | 110 | 78 | 32 | 0.0794 |
| 80% | `real_v5` | 5 | 2 | 2 | 0 | 0 | 3 | 5 | 4 | 1 | 0.0048 |
| 80% | `real_v6` | 58 | 49 | 45 | 4 | 0 | 9 | 58 | 49 | 9 | 0.0196 |
| 80% | `real_v8_al` | 19 | 16 | 16 | 0 | 0 | 3 | 19 | 17 | 2 | 0.0029 |
| 80% | `so_clean` | 28 | 24 | 16 | 8 | 0 | 4 | 28 | 19 | 9 | 0.0224 |
| 80% | **Итого** | 110 | 91 | 79 | 12 | 0 | 19 | 110 | 89 | 21 | 0.0497 |

Механика доступности работает как задумано: при росте доступности с 40% до 80%
число `FAST_PATH` растёт с 43 до 79, `SLOW_PATH` падает с 67 до 31, а
`unavailable_fast_path_count` остаётся 0 — недоступная проба никогда не
пропускает в `FAST_PATH`. Pickup rate (доля верных ответов среди всех 110
EXACT-кейсов, включая `FAST_PATH`) растёт с 0.6364 до 0.8091, стоимость падает
с $0.1050 до $0.0497, потому что больше кейсов обслуживается без teacher.
Ложных `FAST_PATH` нет: все 110 кейсов — `EXACT_MATCH`, а синтетические
подтверждающие факты подставляются только на них. OOD-abstention в этом режиме
не измеряется (`ood_cases = 0`): OOD-безопасность проверяется отдельно в
`Blocked-E2E` (19/32 abstain) и офлайн-тестами гейта.

Важное расхождение runtime и офлайн-оценки: часть доступных кейсов всё равно
ушла в `SLOW_PATH` (6 из 49 при 40%, 9 из 69 при 60%, 12 из 91 при 80%, ~13%).
Во всех этих кейсах офлайн-отпечаток был `match`, но runtime-гейт получил
`mismatch`/`ambiguous` и заблокировал `FAST_PATH` (fail-closed). Причина:
`analyze_incident` передаёт в `extract_incident_fingerprint` сервис из
`detect_target_service`, который может отличаться от log-based
`_detect_service_from_log` (например, `postgresql` вместо `nginx` для лога с
упоминанием PostgreSQL), тогда как офлайн-оценка для замороженных строк
передаёт `service=None`. Это безопасное поведение (лишняя блокировка, не
ложный `FAST_PATH`), но оно снижает пропускную способность относительно
офлайн-таблиц `fingerprint_only`.

### Анализ ложных срабатываний `real_v5`

При `strict` на `real_v5` остаётся 1 ложный `FAST_PATH` в `fingerprint_only` —
OOD-строка без `expected_runbook` (оценка считает такие строки ложными по
определению):

- `se_stackoverflow_28476643` — вопрос про дефолтный `client_max_body_size` в nginx;
  отпечаток совпал с `nginx_413_request_entity_too_large.md` по
  `service=nginx`, `error_class=request_entity_too_large`, `http_code=413`.
  Проба этого ранбука теперь проверяет error-log на
  `client intended to send too large body` (а не только наличие
  `client_max_body_size` в `nginx -T`), поэтому при доступных фактах вопрос без
  активной ошибки даёт `contradicted`. В офлайн-таблице `fingerprint_only` (и в
  `allow_unavailable` без фактов) кейс остаётся ложным, потому что `probe_facts` в
  датасете нет; при доступных фактах проба его отсекает. Регрессия:
  `test_ood_questions_are_blocked_by_probe_or_fingerprint`.

Второй кейс, `se_stackoverflow_45352880` (вопрос про `Invalid parameter:
redirect_uri` при логине в Keycloak), закрыт разметкой: ранбук
`keycloak_invalid_redirect_uri_logout.md` теперь имеет
`error_class=invalid_redirect_uri_logout`, а извлечение различает logout-контекст
(`invalid_redirect_uri_logout`) и обычный login/redirect_uri
(`invalid_redirect_uri`). Поэтому login-вопрос даёт `mismatch` по `error_class`.
Побочный эффект: на `real_v6` 5 строк, размеченных через `search_runbook` как
`keycloak_invalid_redirect_uri_logout.md`, но являющихся login/redirect_uri
вопросами, теперь блокируются (`real_v6`: 108 → 103 верных в
`fingerprint_only`). Это не регрессия порога, а следствие того, что ранбук
logout-специфичен, а разметка `real_v6` для этих строк опирается на top-1
retrieval, а не на человеческий вердикт.

Размеченное расхождение `nginx_413_request_entity_too_large` против
`nginx_upstream_too_big_header` при `strict` блокируется: у кандидата
`error_class=bad_gateway`, у инцидента — `request_entity_too_large`, срабатывает
`mismatch`. Ранее при `lenient` оно проходило, потому что оба отпечатка были
неполными; после заполнения `error_class` у размеченных ранбуков и добавления
ключевых слов извлечения это расхождение закрыто.

### Аудит порога `SIBLING_LOG_TEMPLATE_THRESHOLD`

Порог `0.1` в `src/agent/incident_fingerprint.py` выбран как заведомо низкий
априорный порог (любое нетривиальное пересечение токенов), а не подгонялся под
обучающий сплит. Мотивирующим набором был `real_v6`, поэтому `real_v6 cal` —
диагностический, а не полностью независимый; проверка выполнена на отложенных
сплитах через `--split` (`real_v6` test/cal, `real_v5` test/cal, `so_clean`
test/cal):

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
и в этом разделе. Замена порога на дискриминативную проверку характерной фразы
(есть у кандидата, нет у sibling) — кандидат на следующий шаг, а не часть этого
изменения.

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
- Сквозная оценка (`fingerprint + probe + Jev + ExemplarMemory + teacher`)
  выполнена на замороженных наборах и описана в разделе «Сквозная оценка (E2E)»;
  она не заменяет shadow-mode на реальных системах. Внешние бенчмарки
  (OpenRCA/ITBench/AIOpsLab, постмортемы, offline replay, pilot kit) остаются
  отдельным изменением.
- Исторические отчёты ранних этапов (`verified_fast_path_eval_cleaned.json`,
  `verified_fast_path_eval_annotated_cleaned.json`,
  `verified_fast_path_eval_annotated_probe_fixture_cleaned.json`,
  `verified_fast_path_eval_annotated.json`,
  `verified_fast_path_eval_annotated_allow_unverified.json`) сохранены как
  артефакты прошлых прогонов и не отражают текущие дефолты и семантику probe.

Тесты на все исходы и политики:
`test_eval_script_annotated_probe_fixture_confirms_and_contradicts`,
`test_eval_script_annotated_probe_fixture_policy_comparison`,
`test_all_annotated_probe_commands_are_safe_readonly`,
`test_sibling_pair_probes_distinguish_hypotheses`,
`test_ood_questions_are_blocked_by_probe_or_fingerprint` и
`test_probe_output_redacts_redis_config_and_pg_settings_secrets`.
