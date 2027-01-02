# Адаптация под свой стек за 10 минут

Короткий практический маршрут, как подключить свои ранбуки и безопасно выкатить **`SRE-Jev`** в режиме теневого пилота.

## 1. Подготовка окружения

```bash
cp .env.example .env
# Задайте:
#   API_KEY=<сильный секрет>
#   ALLOW_UNAUTHENTICATED=false
#   JEV_PROFILE=shadow
#   PROMETHEUS_URL=http://<prom>:9090   # опционально
#   LOKI_URL=http://<loki>:3100         # опционально, обогащает сухие алерты
#   LOKI_SERVICE_LABEL=service
```

*(По умолчанию `cp .env.example .env` + `JEV_PROFILE=shadow` работают без конфликтов, потому что профильные поля в `.env.example` закомментированы.)*

## 2. Свои ранбуки

1. Положите Markdown-ранбуки в `data/runbooks/` (структура: `# Title`, `## Symptoms`, `## Root Cause`, `## Remediation`).
2. Разметку `incident-fingerprint` и `verification-probe` добавляйте **только** туда, где есть смысл в живой проверке состояния (например, `postgresql_pool_exhaustion`, `redis_oom_maxmemory`, `redis_misconf_rdb_snapshot`). Остальные 90%+ ранбуков работают без ручной разметки благодаря дефолту **`JEV_FINGERPRINT_POLICY=incomplete_to_assist`**.
3. См. [RUNBOOK_AUTHORING.md](RUNBOOK_AUTHORING.md).

## 3. Запуск одной командой

```bash
docker compose up --build -d
```

Init-контейнер **`runbook-indexer`** сам проиндексирует `data/runbooks/` при пустой ChromaDB, после чего стартует `api` (`http://localhost:8000/ui`).

## 4. 7-дневный теневой пилот (`JEV_PROFILE=shadow`)

В режиме `shadow` все алерты идут через LLM (`0%` риска), а решения роутера пишутся в `data/jev_models/shadow_decisions.jsonl`. Через неделю снимите отчёт:

```bash
python scripts/shadow_pilot_report.py --since-days 7 --out pilot_report.md
# Проверка расхождений 5% audit-сэмпла с Teacher (exit 2 при disagreement > 2%):
python scripts/shadow_pilot_report.py --teacher-audit audit.jsonl --max-disagreement-pct 2.0
```

## 5. Включение боевого каскада

1. Если отчёт чистый — переключите `JEV_PROFILE=default` (или `JEV_PROFILE=lora` при скачанных весах `LoRA v1` + `--whole --symptom-dense`).
2. Анти-отравление включено из коробки: **1-й `👍` → `FAST_ASSIST`** (`SAFE_READONLY`), **2-й `👍` от другого оператора** (или чекбокс `SRE-lead verify` в `/ui`) → **`FAST_PATH`**, `TTL = 90` дней, авто-понижение при `force_slow_path`.
3. Каждые `+50–100` реальных оценок переобучайте локальный роутер на CPU:
   ```bash
   python scripts/retrain_jev_3084.py --with-feedback
   ```
4. Быстрая проверка всего цикла вживую:
   ```bash
   python scripts/demo_closed_loop.py --run-demote
   ```
