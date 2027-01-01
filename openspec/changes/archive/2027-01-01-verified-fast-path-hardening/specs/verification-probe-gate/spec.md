# Spec Delta

## ADDED Requirements

### Requirement: Сценарии probe-фикстур
The system SHALL предоставлять синтетические probe-фикстуры, покрывающие как минимум исходы `confirmed`, `contradicted`, `unavailable`, `timeout` и `error`. Офлайн-оценка SHALL выводить количество случаев по каждому исходу.

#### Scenario: Подтверждённая проба
- **WHEN** фикстура содержит исход `confirmed`
- **THEN** `FAST_PATH` разрешается при прохождении остальных проверок

#### Scenario: Противоречащая проба
- **WHEN** фикстура содержит исход `contradicted`
- **THEN** `FAST_PATH` блокируется

#### Scenario: Недоступная или ошибочная проба
- **WHEN** фикстура содержит исход `unavailable`, `timeout` или `error`
- **THEN** применяется настроенная политика недоступной пробы

#### Scenario: Отчёт по исходам
- **WHEN** офлайн-оценка запускается на probe-фикстуре
- **THEN** отчёт содержит количество случаев для каждого исхода пробы

### Requirement: Сравнение политик недоступной пробы
The system SHALL оценивать политики `abstain` и `allow_unverified` на одном и том же наборе probe-фикстур и выводить для каждой количество `FAST_PATH`, precision, recall и `blocked_by_probe_count`.

#### Scenario: Политика abstain
- **WHEN** политика `abstain` и проба имеет исход `unavailable`, `timeout` или `error`
- **THEN** `FAST_PATH` не выдаётся

#### Scenario: Политика allow_unverified
- **WHEN** политика `allow_unverified` и проба имеет исход `unavailable`, `timeout` или `error`
- **THEN** `FAST_PATH` разрешается с явной пометкой, что проверка не выполнена

#### Scenario: Сравнительный отчёт
- **WHEN** оценка запускается для обеих политик
- **THEN** отчёт содержит сопоставимые метрики `abstain` и `allow_unverified` на одном наборе данных
