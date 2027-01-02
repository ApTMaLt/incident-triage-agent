# Proposal

## Why

Сейчас локальное закрытие повторов (`FAST_PATH`) опирается на семантическое сходство: `ExemplarMemory` (cosine kNN) и `SRE-Jev` выбирают ранбук по эмбеддингу и признакам ретривера. На агрессивном пороге это даёт 6 чужих ранбуков из 102 покрытых кейсов, а на sibling-ошибках (например, `lock_timeout` vs `statement_timeout`) косинус сближает разные классы сбоев. Из-за этого «похоже на ранбук» не равно «гипотеза подтверждена», и механизм «заплатил один раз за тип сбоя → потом закрываешь повторы локально» сложно считать применимым.

Нужно превратить локальный ответ в проверяемую гипотезу: считать структурный отпечаток инцидента и требовать подтверждения read-only пробой перед `FAST_PATH`. Это можно проверить офлайн на текущих данных, без доступа к реальным системам.

## What Changes

- Добавить структурный отпечаток инцидента: `(service, dependency, error_class, http_code, config_key, log_template)` + эмбеддинг. Использовать его как жёсткий ключ/гейт для `ExemplarMemory` и сопоставления ранбука, а не только косинус.
- Добавить контракт verification probe в ранбук: ранбук объявляет read-only проверку (например, `pg_settings.lock_timeout != baseline`, `redis maxclients`, `nginx client_max_body_size`).
- Сделать `readonly_probes.py` pluggable: адаптеры для docker exec, psql DSN, redis URL, k8s exec, Prometheus query; убрать захардкоженность на `factory-*` контейнеры.
- Встроить probe gate в runtime перед `FAST_PATH`: проба подтверждает — пропускаем; противоречит — `SAFE_ABSTAIN`; проба недоступна — честный fallback с пониженной уверенностью/абстенцией по политике.
- Добавить офлайн-оценку на существующих данных (`unseen_v3`, `real_v5/v6/v8_al`, `so_clean`): сколько sibling-ошибок и ложных `FAST_PATH` уходит после гейта, без регрессии recall.
- Обновить документацию и тесты; существующие ранбуки без probe продолжают работать через fallback.

## Capabilities

### New Capabilities
- `incident-fingerprint`: структурный отпечаток инцидента и его использование как ключа/гейта для локального сопоставления.
- `verification-probe-gate`: контракт read-only verification probe в ранбуке, pluggable адаптеры и гейт перед `FAST_PATH`.

### Modified Capabilities
<!-- none -->

## Impact

- `src/agent/readonly_probes.py` — pluggable adapters, probe contract evaluation.
- `src/agent/orchestrator.py` — probe gate before `_try_fast_path` / `FAST_PATH`.
- `src/jev/exemplar_memory.py`, `src/jev/arbiter.py`, `src/jev/features.py` — fingerprint key/gate, matching.
- `src/agent/signature_matcher.py` — reuse distinctive tokens for fingerprint fields.
- `src/rag/runbook_service.py`, `src/mining/runbook_synthesizer.py` — parse/store verification probe metadata.
- `src/schemas/incident.py`, `src/api/routes/feedback.py` — report/feedback fields if needed.
- `tests/`, `scripts/`, `docs/` — tests, offline evaluation, documentation.
- Existing runbooks without probes remain valid (fallback), so no breaking change.
