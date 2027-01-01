# Авторские ранбуки: отпечаток и verification probe

Ранбук остаётся обычным Markdown. Два необязательных fenced-блока с JSON
добавляют структурный отпечаток инцидента и read-only проверку гипотезы перед
`FAST_PATH`. Ранбуки без этих блоков валидны и работают как раньше.

## `incident-fingerprint`

```markdown
```incident-fingerprint
{
  "service": "postgresql",
  "dependency": null,
  "error_class": "lock_timeout",
  "http_code": null,
  "config_key": "lock_timeout",
  "log_template": "locknotavailable: canceling statement due to lock timeout"
}
```
```

Поля:

- `service` — канонизированный сервис (`postgresql`, `redis`, `nginx`, ...).
- `dependency` — зависимость из телеметрии или лога, если известна.
- `error_class` — канонический класс ошибки. SQLSTATE, коды и имена исключений
  нормализуются к общему словарю: `ECONNREFUSED` → `connection_refused`,
  `OutOfMemoryError` → `oom`, `40P01` → `deadlock`, `WRONGTYPE` → `wrongtype`,
  `SSLError` → `ssl_error` и т. п.
- `http_code` — HTTP-код 4xx/5xx, если есть.
- `config_key` — ключ конфигурации, например `lock_timeout`. Извлекается только
  из известных ключей (`lock_timeout`, `maxmemory`, `client_max_body_size`, ...)
  или явного `config_drift`; произвольные snake_case-токены из текста лога
  (`fetch_head`, `node_modules`, `style_1`) ключом конфигурации не считаются.
- `log_template` — нормализованный шаблон самой информативной строки ошибки.

Если блок отсутствует, отпечаток кандидата выводится из заголовка, симптомов и
сигнатуры ранбука. Некорректный JSON или неверный тип блока блокирует
`FAST_PATH` для этого ранбука (fail-closed).

## `verification-probe`

```markdown
```verification-probe
{
  "adapter": "postgresql",
  "target": "shop",
  "query": "SELECT name, setting FROM pg_settings WHERE name = 'lock_timeout'",
  "confirm": {"path": "pg_settings.lock_timeout", "op": "!=", "value": "5000"},
  "contradict": {"path": "pg_settings.lock_timeout", "op": "==", "value": "5000"}
}
```
```

Поддерживаемые адаптеры: `docker_exec`, `postgresql`, `redis`,
`kubernetes_exec`, `prometheus`.

Условия `confirm` и `contradict` — структурированные объекты без `eval`:

- `path` — путь в `facts` через точку (`pg_settings.lock_timeout`).
- `op` — `==`, `!=`, `>`, `<`, `>=`, `<=`, `contains`, `exists`, `not_exists`,
  `in`, `not_in`.
- `value` — ожидаемое значение (кроме `exists`/`not_exists`).

Если задан только `confirm`, его ложный результат трактуется как
`contradicted`. Если задан только `contradict`, его истинный результат —
`contradicted`, иначе `confirmed`.

## Безопасность

- Пробы только read-only: SQL начинается с `SELECT`/`SHOW`/`EXPLAIN`/`WITH` и
  не содержит изменяющих ключевых слов; Redis — только allowlist команд;
  argv не содержит shell-метасимволов и интерпретаторов.
- Команды дополнительно классифицируются `CommandRiskGuardrail`; всё, что не
  `SAFE_READONLY`, отклоняется до выполнения. Для `docker_exec` и
  `kubernetes_exec` guardrail рекурсивно классифицирует внутреннюю команду, поэтому
  read-only пробы в контейнере распознаются, а изменяющие команды внутри
  `docker exec` / `kubectl exec` по-прежнему блокируются. Все 100 проб в
  `data/runbooks_annotated/` проверяются тестом
  `test_all_annotated_probe_commands_are_safe_readonly`.
- Секреты в `facts`, `summary` и `raw_redacted` редактируются до попадания в
  отчёт и логи. Маскирование учитывает не только `password=...`, но и
  `key=value` / `key: value` / `key|value`, а также чередующиеся строки
  ключ/значение (`redis-cli CONFIG GET *`, `requirepass`, `masterauth`) и
  `pg_settings` (`ssl_passphrase_command`, `primary_conninfo` с паролем).
- Таймаут адаптеров задаётся `JEV_PROBE_TIMEOUT_SECONDS`.

## Политики гейта

| Настройка | Дефолт | Значения |
|---|---|---|
| `JEV_FINGERPRINT_POLICY` | `strict` | `strict`, `lenient`, `off` |
| `JEV_PROBE_POLICY` | `abstain` | `abstain`, `allow_unavailable` (`allow_unverified` — устаревший алиас) |
| `JEV_PROBE_MISSING_POLICY` | `allow` | `allow`, `abstain` |

- `mismatch` отпечатка всегда блокирует `FAST_PATH`.
- `incomplete` при `strict` (дефолт) блокирует, при `lenient` пропускает только
  случай, когда неполны обе стороны; `off` выключает гейт.
- `contradicted` и `invalid` проба всегда дают жёсткий `SAFE_ABSTAIN`.
- `timeout` и `error` всегда блокируют `FAST_PATH` и деградируют в `SLOW_PATH`,
  даже при `allow_unavailable`.
- `unavailable` при `abstain` блокирует `FAST_PATH` (деградация в `SLOW_PATH`), при
  явном `allow_unavailable` пропускает без подтверждения.
- `not_declared` при `allow` пропускает, при `abstain` блокирует.

## Примеры

Готовые размеченные примеры лежат в `tests/fixtures/runbooks/`:

- `postgresql_lock_timeout_annotated.md`
- `redis_maxclients_annotated.md`

Рабочая копия со всеми 100 размеченными ранбуками из `data/runbooks/` лежит в
`data/runbooks_annotated/` (оригинальный каталог не изменяется). Каждый файл
содержит валидные блоки `incident-fingerprint` и `verification-probe`; покрытие
100/100 и сохранность исходного корпуса проверяет тест
`test_runbook_annotation_coverage_and_original_corpus_preserved`. Копию можно
использовать для офлайн-оценки:

```bash
python scripts/eval_verified_fast_path.py \
  --dataset real_v6=data/external/real_v6/real_inscope_v6_prepared.jsonl \
  --runbooks-dir data/runbooks_annotated \
  --output benchmarks/results/verified_fast_path_eval_annotated_strict.json
```

Запись через API/синтезатор поддерживает опциональные `fingerprint` и
`verification_probe`: `RunbookService.save_and_index` и
`RunbookSynthesizer.build_markdown`/`synthesize_draft`/`synthesize_and_index`
добавляют блоки в конец Markdown.
