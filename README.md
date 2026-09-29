# AIOps SRE Incident Triage Agent

Интеллектуальный агент для автоматической локализации сбоев, анализа логов и выдачи верифицированных команд восстановления (Remediation) на основе локальных LLM и базы регламентов (Runbooks).

Стек полностью ориентирован на локальный запуск **без платных API**:
- **LLM Инференс (GPU):** Ollama (`qwen2.5-devops:7b` на базе NVIDIA GTX 1060 6GB)
- **Эмбеддинги (CPU):** FastEmbed (модель семейства BGE на ONNX Runtime c `CPUExecutionProvider`)
- **Векторная БД:** ChromaDB (`PersistentClient` в `./data/chroma_db`)
- **Бэкенд:** FastAPI + Uvicorn
- **UI / Интерфейс оператора:** Telegram-бот на `aiogram 3.x`
- **Контракты данных:** Pydantic v2 (`IncidentReport`)

---

## Архитектура системы

```
  [ Пользователь / Инженер ]
             │
     ┌───────┴────────┐
     ▼                ▼
[ Telegram Bot ]  [ FastAPI REST API ]
     │                │
     └───────┬────────┘
             ▼
   [ Agent Orchestrator ] ──(ReAct Loop)──┐
             │                            │
             ├──► Tool: parse_log_stacktrace
             ├──► Tool: check_service_health
             └──► Tool: search_knowledge_base
                          │
                          ▼
            [ ChromaDB + FastEmbed CPU ]
                          │
                          ▼
              (10 Incident Runbooks)
                          │
             ┌────────────┴─────────────┐
             ▼                          ▼
     [ Векторный индекс ]     [ Ollama GPU Server ]
                                (qwen2.5-devops:7b)
                                        │
                                        ▼
                             [ IncidentReport JSON ]
```

---

## Быстрый старт

### 1. Активация окружения

```bash
# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Сборка профиля модели в Ollama

```bash
ollama create qwen2.5-devops:7b -f Modelfile
```

### 3. Индексация базы регламентов (Runbooks)

```bash
python scripts/index_runbooks.py
```

### 4. Запуск REST API

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Swagger UI доступен по адресу: [http://localhost:8000/docs](http://localhost:8000/docs).

### 5. Запуск Telegram-бота

1. Скопируйте файл конфигурации:
   ```bash
   cp .env.example .env
   ```
2. Укажите токен бота от `@BotFather` в переменной `TELEGRAM_BOT_TOKEN`.
3. Запустите бота:
   ```bash
   python src/bot/bot.py
   ```

---

## Эндпоинты REST API

| Метод | Эндпоинт | Описание |
|---|---|---|
| `GET` | `/health` | Проверка доступности GPU/Ollama, модели и количества регламентов в ChromaDB |
| `POST` | `/api/v1/analyze` | Анализ сырого лога сбоя, запуск агентного цикла ReAct и возврат `IncidentReport` |
| `POST` | `/api/v1/runbooks` | Динамическое добавление нового регламента в векторную базу знаний |

### Пример запроса к `/api/v1/analyze`

```json
POST /api/v1/analyze
Content-Type: application/json

{
  "raw_log": "FATAL: remaining connection slots are reserved for non-replication superuser connections",
  "service": "postgresql"
}
```

### Пример ответа (`IncidentReport`)

```json
{
  "service_name": "postgresql",
  "error_signature": "FATAL: remaining connection slots are reserved...",
  "root_cause": "The number of active backend client connections has reached max_connections limit.",
  "severity": "CRITICAL",
  "remediation_steps": [
    "Шаг 1: Проверить активные сессии в pg_stat_activity",
    "Шаг 2: Завершить зависшие idle-транзакции старше 5 минут",
    "Шаг 3: Временно увеличить max_connections и перезапустить службу"
  ],
  "fix_commands": [
    "SELECT pid, usename, state FROM pg_stat_activity WHERE state != 'idle';",
    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state = 'idle in transaction';",
    "sudo systemctl restart postgresql"
  ],
  "runbook_source": "postgresql_pool_exhaustion.md"
}
```

---

## Запуск тестов и бенчмарков

### Модульные и интеграционные тесты

```bash
pytest -v
```

### Сквозной бенчмарк 5 контрольных сценариев

```bash
python scripts/run_benchmarks.py
```

Результаты тестирования сохраняются в [`data/benchmark_report.md`](data/benchmark_report.md).
