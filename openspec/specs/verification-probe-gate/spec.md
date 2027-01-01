# verification-probe-gate Specification

## Purpose
Контракт read-only проверки, объявленной ранбуком, и гейт перед локальным быстрым ответом, который подтверждает гипотезу до выдачи решения.

## Requirements

### Requirement: Контракт verification probe в ранбуке
The system SHALL поддерживать в ранбуке необязательное описание read-only проверки (verification probe), включающее цель проверки, ожидаемое условие подтверждения и условие противоречия.

#### Scenario: Ранбук с проверкой
- **WHEN** ранбук содержит verification probe
- **THEN** система может выполнить проверку перед `FAST_PATH`

#### Scenario: Ранбук без проверки
- **WHEN** ранбук не содержит verification probe
- **THEN** ранбук остаётся валидным и применяется политика fallback

### Requirement: Pluggable адаптеры проб
The system SHALL выполнять пробы через сменные адаптеры, как минимум для выполнения в контейнере, подключения к PostgreSQL, подключения к Redis, выполнения в Kubernetes и запроса к Prometheus, без привязки к конкретным именам контейнеров демо-стенда.

#### Scenario: Настроенный адаптер
- **WHEN** настроен адаптер для целевой системы
- **THEN** проба выполняется через него

#### Scenario: Адаптер не настроен или цель недоступна
- **WHEN** адаптер не настроен или целевая система недоступна
- **THEN** проба возвращает статус «недоступна» и не приводит к аварийному завершению

#### Scenario: Секреты в выводе пробы
- **WHEN** в выводе пробы присутствуют секреты, в том числе в `facts`, `summary`, `raw_redacted`, в выводе `redis-cli CONFIG GET *` (чередующиеся строки ключ/значение) или `pg_settings`
- **THEN** они редактируются до попадания в отчёт или лог

### Requirement: Гейт перед FAST_PATH
The system SHALL выполнять verification probe перед выдачей `FAST_PATH`, если ранбук-кандидат объявляет такую проверку.

#### Scenario: Проба подтверждает гипотезу
- **WHEN** проба подтверждает условие
- **THEN** `FAST_PATH` разрешается при прохождении остальных проверок

#### Scenario: Проба противоречит гипотезе
- **WHEN** проба противоречит условию или невалидна
- **THEN** `FAST_PATH` запрещается, а система возвращает `SAFE_ABSTAIN`

#### Scenario: Проба недоступна
- **WHEN** проба недоступна
- **THEN** система применяет явную политику риска: при `abstain` деградирует в `SLOW_PATH`, при `allow_unavailable` разрешает `FAST_PATH` без подтверждения пробой

#### Scenario: Проба завершилась таймаутом или ошибкой
- **WHEN** проба вернула `timeout` или `error`
- **THEN** `FAST_PATH` запрещается и инцидент передаётся на `SLOW_PATH`, даже при `allow_unavailable`

### Requirement: Политика при недоступной пробе
The system SHALL иметь настраиваемую политику для случая недоступной пробы: `abstain` (дефолт) или `allow_unavailable` (устаревший алиас `allow_unverified`), чтобы поведение было предсказуемым и проверяемым.

#### Scenario: Политика abstain
- **WHEN** политика `abstain` и проба недоступна
- **THEN** `FAST_PATH` не выдаётся, инцидент деградирует в `SLOW_PATH`

#### Scenario: Политика allow_unavailable
- **WHEN** политика `allow_unavailable` и проба недоступна
- **THEN** `FAST_PATH` может быть выдан без подтверждения пробой, с явной пометкой в отчёте

#### Scenario: Устаревший алиас allow_unverified
- **WHEN** задана политика `allow_unverified`
- **THEN** она трактуется как `allow_unavailable`

### Requirement: Безопасность и read-only
The system SHALL гарантировать, что verification probe выполняет только read-only операции и не изменяет состояние целевой системы.

#### Scenario: Изменяющая команда в пробе
- **WHEN** проба содержит изменяющую команду
- **THEN** она отклоняется до выполнения

#### Scenario: Выполнение пробы
- **WHEN** проба выполняется
- **THEN** она не меняет конфигурацию и не перезапускает сервисы

#### Scenario: Классификация команд guardrail
- **WHEN** проба объявлена в ранбуке
- **THEN** её команда классифицируется `CommandRiskGuardrail` как `SAFE_READONLY` до выполнения, включая обёртки `docker exec` и `kubectl exec`

#### Scenario: Аудит размеченных проб
- **WHEN** проверяется корпус размеченных ранбуков
- **THEN** все probe-команды классифицируются как `SAFE_READONLY`

### Requirement: Наблюдаемость результата пробы
The system SHALL фиксировать результат verification probe (подтверждено, противоречит, недоступна, таймаут, ошибка, не объявлена, невалидна) в отчёте и метриках решения.

#### Scenario: Проба выполнена
- **WHEN** проба выполнена
- **THEN** в отчёте есть её статус и краткая причина

#### Scenario: Проба недоступна
- **WHEN** проба недоступна
- **THEN** в отчёте есть причина недоступности без раскрытия секретов

### Requirement: Офлайн-оценка гейта
The system SHALL предоставлять офлайн-оценку на существующих наборах данных, показывающую влияние гейта на sibling-ошибки, ложные `FAST_PATH` и recall.

#### Scenario: Оценка на размеченных sibling-парах
- **WHEN** оценка запускается на наборе с размеченными sibling-парами
- **THEN** отчёт показывает, сколько ложных `FAST_PATH` устранено и сколько верных ответов потеряно

#### Scenario: Ранбуки без проверок
- **WHEN** ранбуки не содержат verification probe
- **THEN** оценка явно показывает долю случаев, где гейт не применялся

### Requirement: Сценарии probe-фикстур
The system SHALL предоставлять синтетические probe-фикстуры, покрывающие как минимум исходы `confirmed`, `contradicted`, `unavailable`, `timeout` и `error`. Офлайн-оценка SHALL выводить количество случаев по каждому исходу.

#### Scenario: Подтверждённая проба
- **WHEN** фикстура содержит исход `confirmed`
- **THEN** `FAST_PATH` разрешается при прохождении остальных проверок

#### Scenario: Противоречащая проба
- **WHEN** фикстура содержит исход `contradicted`
- **THEN** `FAST_PATH` блокируется

#### Scenario: Недоступная проба
- **WHEN** фикстура содержит исход `unavailable`
- **THEN** применяется настроенная политика недоступной пробы

#### Scenario: Таймаут или ошибка пробы
- **WHEN** фикстура содержит исход `timeout` или `error`
- **THEN** `FAST_PATH` блокируется независимо от политики недоступной пробы

#### Scenario: Отчёт по исходам
- **WHEN** офлайн-оценка запускается на probe-фикстуре
- **THEN** отчёт содержит количество случаев для каждого исхода пробы

### Requirement: Сравнение политик недоступной пробы
The system SHALL оценивать политики `abstain` и `allow_unavailable` на одном и том же наборе probe-фикстур и выводить для каждой количество `FAST_PATH`, precision, recall, `blocked_by_probe_count`, `probe_confirmed_fast_path_count` и `unconfirmed_fast_path_count`.

#### Scenario: Политика abstain
- **WHEN** политика `abstain` и проба имеет исход `unavailable`, `timeout` или `error`
- **THEN** `FAST_PATH` не выдаётся

#### Scenario: Политика allow_unavailable
- **WHEN** политика `allow_unavailable` и проба имеет исход `unavailable`
- **THEN** `FAST_PATH` разрешается без подтверждения пробой и учитывается в `unconfirmed_fast_path_count`

#### Scenario: Таймаут или ошибка при allow_unavailable
- **WHEN** политика `allow_unavailable` и проба имеет исход `timeout` или `error`
- **THEN** `FAST_PATH` не выдаётся

#### Scenario: Сравнительный отчёт
- **WHEN** оценка запускается для обеих политик
- **THEN** отчёт содержит сопоставимые метрики `abstain` и `allow_unavailable` на одном наборе данных

### Requirement: Метрики офлайн-оценки
The system SHALL явно определять знаменатели recall и разделять проходы, подтверждённые пробой, и проходы без подтверждения.

#### Scenario: Знаменатели recall
- **WHEN** отчёт содержит метрики recall
- **THEN** `fast_path_correct_share` определён как `correct_fast_path_count / labeled` (включая OOD-строки без `expected_runbook`), `recall_labeled` и `recall` — устаревшие алиасы `fast_path_correct_share`, а `recall_baseline_correct` — как `correct_fast_path_count / baseline_correct_count`

#### Scenario: Потеря из FAST_PATH
- **WHEN** гейт блокирует верный `FAST_PATH` baseline
- **THEN** это учитывается в `lost_from_fast_path_count` как переход `FAST_PATH → SLOW_PATH`, а не как потеря из системы; `lost_correct_answers` — устаревший алиас

#### Scenario: Неподтверждённые проходы
- **WHEN** `FAST_PATH` выдан без подтверждения пробой
- **THEN** такой проход учитывается в `unconfirmed_fast_path_count` и не считается подтверждённым пробой
