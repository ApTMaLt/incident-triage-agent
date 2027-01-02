# runbook-annotation-coverage Specification

## Purpose
Полнота и валидность разметки ранбуков структурным отпечатком и verification probe, а также сохранность исходного корпуса при разметке копии.

## Requirements

### Requirement: Полнота разметки корпуса
The annotated runbook corpus `data/runbooks_annotated/` SHALL содержать валидные блоки `incident-fingerprint` и `verification-probe` для всех 100 ранбуков корпуса. Валидация корпуса SHALL сообщать количество размеченных ранбуков и ошибки разбора.

#### Scenario: Все ранбуки размечены
- **WHEN** проверяется корпус `data/runbooks_annotated/`
- **THEN** все 100 ранбуков содержат оба блока метаданных

#### Scenario: Валидация без ошибок
- **WHEN** блоки метаданных разбираются валидатором
- **THEN** ошибок разбора нет

#### Scenario: Отчёт о покрытии
- **WHEN** запускается проверка покрытия
- **THEN** отчёт показывает `100/100` размеченных ранбуков

### Requirement: Валидация метаданных ранбука
The system SHALL валидировать блоки метаданных при загрузке ранбука. Некорректный JSON или неверный тип блока MUST блокировать `FAST_PATH` для этого ранбука (fail-closed). Отсутствие блоков MUST оставлять ранбук валидным с применением политики fallback.

#### Scenario: Корректные блоки
- **WHEN** ранбук содержит корректные блоки `incident-fingerprint` и `verification-probe`
- **THEN** метаданные успешно разбираются

#### Scenario: Некорректный JSON
- **WHEN** блок `incident-fingerprint` содержит некорректный JSON
- **THEN** валидатор сообщает ошибку, а `FAST_PATH` для этого ранбука блокируется

#### Scenario: Блоки отсутствуют
- **WHEN** ранбук не содержит блоков метаданных
- **THEN** ранбук остаётся валидным и применяется политика fallback

### Requirement: Сохранность исходного корпуса
The annotated corpus SHALL быть копией `data/runbooks/`, отличающейся только добавленными блоками метаданных. Исходный каталог `data/runbooks/` MUST NOT изменяться при разметке.

#### Scenario: Diff только по метаданным
- **WHEN** сравниваются `data/runbooks/` и `data/runbooks_annotated/`
- **THEN** отличия состоят только из добавленных блоков `incident-fingerprint` и `verification-probe`

#### Scenario: Исходные ранбуки не изменены
- **WHEN** проверяется `git diff -- data/runbooks`
- **THEN** изменений нет
