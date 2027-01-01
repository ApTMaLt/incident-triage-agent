# Proposal

## Why

После внедрения `verified-fast-path` офлайн-оценка показала, что структурный отпечаток и probe-гейт работают, но остаются три класса ошибок: ложные `FAST_PATH` на неполных отпечатках (`36` на `real_v5`, `25` на `real_v6`), потери верных ответов из-за неверного определения `service` (`7` на `so_clean`) и sibling-коллизии (`jvm_gc_overhead_limit_exceeded` / `jvm_oom_heap_space`, `nginx_502_unix_socket_failed` / `nginx_502_bad_gateway`). Кроме того, размечено только `20` из `100` ранбуков, а probe-фикстуры покрывают лишь сценарии `confirmed` и `contradicted`.

Нужно довести гейт до предсказуемого качества и покрытия, не обращаясь к реальным продакшен-системам: только офлайн-данные, синтетические фикстуры и размеченная копия ранбуков.

## What Changes

- Ужесточить политику неполных отпечатков: неполный отпечаток кандидата или инцидента не должен молча пропускать `FAST_PATH`; выбрать дефолт по результатам офлайн-оценки.
- Улучшить определение `service`: приоритет явной телеметрии, канонизация алиасов, отказ от угадывания при неоднозначности; убрать потери верных ответов на `so_clean`.
- Разводить sibling-коллизии дополнительным дискриминатором (`dependency`, `config_key`, сходство `log_template`) и абстенцией, если дискриминатора нет.
- Дозаполнить разметку оставшихся `80` ранбуков в `data/runbooks_annotated/` до `100/100` с валидацией блоков.
- Расширить синтетические probe-фикстуры сценариями `unavailable`, `timeout`, `error` и сравнить политики `abstain` / `allow_unverified`.
- Обновить офлайн-оценку и документацию; после ревью архивировать `verified-fast-path` и `verified-fast-path-hardening`.

## Capabilities

### New Capabilities
- `runbook-annotation-coverage`: полнота и валидность разметки ранбуков (fingerprint + verification probe) и покрытие корпуса.

### Modified Capabilities
- `incident-fingerprint`: политика неполных отпечатков, определение сервиса, разрешение sibling-коллизий.
- `verification-probe-gate`: расширенные сценарии probe-фикстур и оценка политик `abstain` / `allow_unverified`.

## Impact

- `src/agent/incident_fingerprint.py` — политика неполных отпечатков, определение сервиса, дискриминаторы sibling.
- `src/agent/verification_probe.py` — сценарии probe-фикстур и статусы.
- `scripts/eval_verified_fast_path.py` — новые режимы и метрики оценки.
- `data/runbooks_annotated/` — разметка оставшихся ранбуков.
- `tests/fixtures/verified_fast_path/` — расширенные probe-фикстуры.
- `docs/VERIFIED_FAST_PATH_EVAL.md`, `docs/RUNBOOK_AUTHORING.md` — документация.
- `openspec/changes/verified-fast-path/` — архивация после ревью.
