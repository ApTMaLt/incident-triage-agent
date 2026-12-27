# AIOps SRE Incident Triage Agent (`v1.3.0`)

Локальный (on-premise) **R&D / PoC** ИИ-агент для локализации сбоев, анализа логов, честных TCP-проверок (`DEMO_MODE=false` по умолчанию), опциональных read-only коннекторов Prometheus/Loki/Kubernetes и выдачи проверенных команд восстановления на базе локальной LLM и гибридного двуязычного (EN+RU) RAG.

![AIOps Incident Triage Agent Demo](docs/aiops_triage_demo.gif)

## Стек технологий

- **LLM Инференс (GPU):** Ollama (`qwen2.5-coder:7b` или кастомный профиль `qwen2.5-devops:7b` из `Modelfile`)
- **Эмбеддинги (CPU):** FastEmbed (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` через ONNX Runtime с постоянным кэшем в `./data/fastembed_cache`)
- **Векторная БД:** ChromaDB (`PersistentClient` в `./data/chroma_db`, единый переиспользуемый клиент)
- **Бэкенд:** FastAPI + Uvicorn (REST API, Swagger `/docs`, `X-Request-ID`, опциональный `X-API-Key`)
- **Интерфейс оператора:** Telegram-бот на `aiogram 3.x` (неблокирующее выполнение I/O через executor, allowlist чатов, лимит размера файлов)
- **Контракты и конфиг:** Pydantic v2 + `pydantic-settings` (валидация `config/*.json` при старте)

---

## Быстрый старт (локально)

### 1. Виртуальное окружение и зависимости
Требуется **Python 3.10+** (в CI используется Python 3.12).

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

### 2. Настройка LLM-сервера (Ollama или `llama.cpp`)

**Вариант A — Ollama (по умолчанию):**
```bash
ollama pull qwen2.5-coder:7b
ollama create qwen2.5-devops:7b -f Modelfile
python scripts/warmup_model.py
```

**Вариант B — `llama.cpp` (`llama-server`), `vLLM`, `SGLang` или любой OpenAI-совместимый `/v1` API:**
```bash
# Пример запуска llama-server локально:
llama-server -m qwen2.5-coder-7b-instruct-q4_k_m.gguf -c 4096 --port 8080 -ngl 99
```
Затем в `.env`:
```env
LLM_BASE_URL=http://127.0.0.1:8080/v1
LLM_MODEL=qwen2.5-coder-7b-instruct-q4_k_m
# LLM_API_KEY=  # опционально, если сервер требует Bearer-токен
```

### 3. Индексация базы регламентов (обязательно `--clean` после смены модели эмбеддингов!)
```bash
python scripts/index_runbooks.py --clean
```
*После перехода с `BAAI/bge-small-en-v1.5` на мультиязычную `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` старые векторы несовместимы — флаг `--clean` полностью пересоздаёт коллекцию `incident_runbooks` для всех **100** проверенных регламентов.*

### 4. Запуск интерфейсов
```bash
# REST API + Swagger UI (http://localhost:8000/docs)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# Telegram-бот (в отдельном терминале)
python -m src.bot.bot
```

---

## Запуск через Docker Compose

```bash
cp .env.example .env
docker compose up --build -d
```

После первого запуска подтяните модель в контейнер Ollama и проиндексируйте базу:
```bash
docker exec -it incident-triage-ollama ollama pull qwen2.5-coder:7b
docker exec -it incident-triage-api python scripts/index_runbooks.py --clean
```

---

## Основные переменные окружения (`.env`)

| Переменная | Назначение | По умолчанию |
|---|---|---|
| `OLLAMA_HOST` | Адрес Ollama API | `http://127.0.0.1:11434` |
| `OLLAMA_MODEL` | Модель LLM | `qwen2.5-coder:7b` |
| `OLLAMA_TIMEOUT_SECONDS` | Таймаут запроса к Ollama (сек.) | `120` |
| `MAX_CONCURRENT_INFERENCES` | Лимит параллельных запросов к GPU | `1` |
| `EMBEDDING_MODEL` | Модель эмбеддингов FastEmbed | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| `FASTEMBED_CACHE_DIR` | Постоянный каталог кэша модели | `./data/fastembed_cache` |
| `COSINE_THRESHOLD` | Опциональный жёсткий порог отсечки дистанции (по умолчанию выключен — ранжирование через RRF + `SRE-Jev`) | *(пусто / `None`)* |
| `RRF_K` | Параметр слияния рангов Reciprocal Rank Fusion | `60` |
| `RERANKER_ENABLED` | Включить опциональный CPU cross-encoder реранкер поверх top-K RRF | `false` |
| `RERANKER_MODEL` | Модель `fastembed` `TextCrossEncoder` | `Xenova/ms-marco-MiniLM-L-6-v2` |
| `RERANK_TOP_K` | Количество RRF-кандидатов, подаваемых в реранкер | `10` |
| `CHUNK_MAX_CHARS` | Макс. размер чанка при индексации ранбука (символов) | `1200` |
| `CHUNK_OVERLAP_CHARS` | Перекрытие между соседними чанками (символов) | `150` |
| `MAX_CONTEXT_RUNBOOK_CHARS` | Жёсткий бюджет текста ранбука в промпте LLM (приоритет `Remediation`) | `5000` |
| `API_KEY` | Опциональный ключ `X-API-Key` для защищённых роутов (`/analyze`, `/incidents`, `/approvals`, `/topology`, `/runbooks`, `/drafts`, `/feedback`, `/webhooks/alertmanager`, `/alerts/queue`) | *(пусто)* |
| `ALLOW_UNAUTHENTICATED` | Fail-closed переключатель: при `false` и пустом `API_KEY` защищённые роуты возвращают `503` | `true` |
| `DEMO_MODE` | При `false` недоступный TCP-порт честно возвращает `UNKNOWN` без фейковых метрик | `false` |
| `PROMETHEUS_URL` / `LOKI_URL` / `K8S_API_URL` | Опциональные read-only коннекторы (при пустом URL возвращают `not_configured`) | *(пусто)* |
| `ALERT_DEDUP_TTL_SECONDS` | TTL-окно дедупликации повторяющихся алертов Alertmanager (сек.) | `300` |
| `STATE_DB_PATH` | Путь к SQLite БД для дедупликации, истории инцидентов и аудита HITL | `./data/state.db` |
| `EVENT_LOGS_PATH` | Путь к CSV-журналу событий для Process Mining (DFG) | `./data/event_logs/historical_traces.csv` |
| `JEV_ENABLED` | Включить CPU-роутер `SRE-Jev` (`FAST_PATH` / `SLOW_PATH`) | `true` |
| `JEV_CONFIDENCE_THRESHOLD` | Порог калиброванной вероятности для `FAST_PATH` | `0.90` |
| `TELEGRAM_BOT_TOKEN` | Токен Telegram-бота (маскируется в логах) | *(пусто)* |
| `ALLOWED_TELEGRAM_CHAT_IDS` | Опциональный allowlist chat ID через запятую | *(пусто)* |
| `MAX_UPLOAD_BYTES` | Максимальный размер файла в боте (байт) | `1048576` (1 МБ) |

---

## Телеметрия, Alertmanager Webhook и MCP-сервер

### Prometheus `/metrics`
Эндпоинт `GET /metrics` отдаёт операционные метрики в стандартном формате `text/plain; version=0.0.4` (без дополнительных зависимостей):
- `http_requests_total{method,path,status}` — счётчик HTTP-запросов по шаблону `route.path` (`unmatched` для 404, защита от cardinality explosion)
- `inference_errors_total{kind="busy_429"|"unavailable_503"}` — перегрузка очереди GPU и таймауты LLM
- `inference_duration_by_route_seconds_{bucket,sum,count}{route="FAST_JEV"|"SLOW_REACT_PM"}` — гистограмма задержек по маршруту (плюс общие `inference_duration_seconds_sum` / `_count`)
- `runbook_abstentions_total` — отказы LLM от нерелевантных кандидатов RAG (`runbook_relevant=False`)
- `dangerous_commands_flagged_total` — срабатывания `CommandRiskGuardrail`
- `alertmanager_alerts_total{outcome="analyzed"|"deduplicated"|"ignored"|"error"}` — статистика входящих алертов

### Alertmanager Webhook и персистентное состояние (`SQLiteStateStore`)
`POST /api/v1/webhooks/alertmanager` принимает стандартный JSON-payload Prometheus Alertmanager v4:
- по умолчанию отвечает **`202 Accepted`**, ставит задачу в персистентную SQLite-очередь **`alert_queue`** (воркер в `lifespan`, восстановление зависших задач при рестарте, `PRAGMA busy_timeout=5000`, ретраи на `busy`, просмотр счётчиков через `GET /api/v1/alerts/queue`); флаг `?sync=true` включает синхронный режим `200 OK`;
- после фонового триажа при заданных `TELEGRAM_BOT_TOKEN` и `ALLOWED_TELEGRAM_CHAT_IDS` отправляет best-effort HTML-уведомление в Telegram;
- алерты со статусом `resolved` игнорируются (`status: "ignored"`);
- повторяющиеся `firing`-алерты с тем же `fingerprint` в пределах `ALERT_DEDUP_TTL_SECONDS` пропускаются (`status: "deduplicated"`);
- дедупликация, история инцидентов (`GET /api/v1/incidents`) и аудит подтверждений (`POST /api/v1/approvals`, `GET /api/v1/approvals`) сохраняются в SQLite (`STATE_DB_PATH`, WAL-режим, stdlib `sqlite3`);
- защищается тем же `X-API-Key` (`API_KEY`), что и остальные маршруты.

### Готовый стек мониторинга (Docker Compose profile `monitoring`)
```bash
docker compose --profile monitoring up --build -d
```
Дополнительно поднимает **Prometheus** (`:9090`), **Alertmanager** (`:9093`) и **Grafana** (`:3000`) с готовыми конфигами из `monitoring/` и авто-провижинингом дашборда `AIOps Incident Triage Overview`.

### Human-in-the-loop (HITL) и 3-уровневый Safety Net
`CommandRiskGuardrail` классифицирует каждую команду на 3 уровня (`SAFE_READONLY` / `NEEDS_APPROVAL` / `DESTRUCTIVE_BLOCKED`; неизвестные команды по fail-safe попадают в `NEEDS_APPROVAL`). Для `NEEDS_APPROVAL` и `DESTRUCTIVE_BLOCKED` Telegram-бот показывает инлайн-кнопки **«✅ Подтвердить» / «❌ Отклонить»** и кнопку **`👍 Помогло`**. Решение оператора записывается в аудит-лог (`approval_audit` / `POST /api/v1/approvals`) — команды **никогда не выполняются автоматически**.

### Каскадный роутер `SRE-Jev` (calibrated logistic router), Process Mining и самообучение
- **`SRE-Jev` (`src/jev/`):** по сути компактный **calibrated logistic router** (`StandardScaler` + `LogisticRegression` + out-of-fold Platt scaling `GroupKFold(5)`, безопасные JSON-веса в `data/jev_models/router_model.json`, 0 MB VRAM). Обучен на пуле **`2 631`** уникальных строк (фильтр по 100 ранбукам, 1 068 Loghub OOD, 459 StackOverflow, 71 тяжёлый негатив с `sample_weight=3.0`). На сбалансированном held-out `data/jev_adversarial_eval.json` (**132** кейса; `49` pos / `83` neg после ретривера): `acc=0.977`, `bal_acc=0.969`, `pr_auc=0.997`, `brier=0.0231`, `ece=0.0496`, `fast_path_rate=0.265`, `fp_prec=1.000`, `neg_fpr=0.000` *(95% верхняя граница по Правилу Трёх на 83 негативах ≈ **3.6%**)*. На живом `core20` прогоне: `FAST_JEV` **`9/9` HIT (`0.56 s`)** против `SLOW_REACT_PM` (`86.5 s`, 16/20 завершились до 120s-таймаута). Подробности и ограничения: [docs/SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md).
- **Process Mining — *experimental / prototype* (`src/mining/process_miner.py`):** обход `depends_on` из `config/services.json` + DFG-выжимка из `data/event_logs/historical_traces.csv` (`113` строк: `29` демо + `84` реальных Loghub-сессий, кэш по `st_mtime_ns`) на `networkx.DiGraph` (инструмент агента и MCP: `discover_process_trace`).
- **Draft-first Feedback и Shadow Swap (`POST /api/v1/feedback`, `GET /api/v1/runbooks/drafts`, `POST /api/v1/runbooks/drafts/{name}/promote`, `GET /api/v1/jev/status`):** `RunbookSynthesizer` санитизирует текст (`sanitize_log()`), комментирует `DESTRUCTIVE_BLOCKED` команды и сохраняет черновики в `data/runbooks_drafts/` (`verified: false`) — в боевую ChromaDB они попадают только после явного `promote`. Переобучение с фидбеком доступно через `python -m scripts.run_jev_ablation --with-feedback --save` (`sample_weight=2.0`) и `SREJevTrainer` (**Atomic Shadow Swap**).

### MCP-сервер (Model Context Protocol)
Файл `src/mcp_server.py` реализует stdio JSON-RPC 2.0 сервер (`initialize`, `tools/list`, `tools/call`) поверх тех же инструментов (`search_knowledge_base`, `check_service_health`, `parse_log_stacktrace`) без внешних зависимостей.

Пример подключения в Cursor / Claude Desktop (`mcp.json`):
```json
{
  "mcpServers": {
    "incident-triage-agent": {
      "command": "python",
      "args": ["-m", "src.mcp_server"]
    }
  }
}
```

### Встроенный Web Ops Dashboard (`GET /ui`)
После запуска API откройте `http://localhost:8000/ui` — лёгкая панель без Node/npm-сборки со статусом `SRE-Jev`, формой живого триажа (`POST /api/v1/analyze`, с опциональным заголовком `X-API-Key`, пробрасываемым на все защищённые запросы), кнопками **`👍 Helpful / 👎 Not Helpful`** (`POST /api/v1/feedback`), кнопкой **Refresh**, историей инцидентов (`GET /api/v1/incidents`), таблицей аудита HITL-подтверждений (`GET /api/v1/approvals`), панелью топологии и DFG (`GET /api/v1/topology`) и поиском по каталогу из **100** проверенных ранбуков.

### Замкнутый контур алертинга (Closed-Loop Demo)
Файл [`monitoring/alerts.yml`](monitoring/alerts.yml) подключён к Prometheus и Docker Compose (`--profile monitoring`) и определяет 3 правила:
- `HighInferenceBackpressure` — всплеск ошибок очереди GPU (`busy_429` / `unavailable_503`);
- `HighRunbookAbstentionRate` — доля отказов от нерелевантных ранбуков;
- `DangerousCommandsDetected` — срабатывания `CommandRiskGuardrail`.

Проверка сквозного сценария:
```bash
docker compose --profile monitoring up --build -d
# Отправка тестового Alertmanager-вебхука (с X-API-Key, если задан API_KEY):
curl -X POST http://localhost:8000/api/v1/webhooks/alertmanager \
  -H "Content-Type: application/json" \
  -d '{"alerts":[{"status":"firing","fingerprint":"demo-1","labels":{"alertname":"HighInferenceBackpressure","service":"postgresql","severity":"critical"},"annotations":{"summary":"FATAL: remaining connection slots are reserved for non-replication superuser connections"}}]}'
# Просмотр истории инцидентов и HITL-аудита:
curl http://localhost:8000/api/v1/incidents?limit=5
curl http://localhost:8000/api/v1/approvals?limit=5
```
Те же данные отображаются в реальном времени в Web Ops Dashboard (`http://localhost:8000/ui`).

---

## Проверки и CI

```bash
ruff check .
pytest -v
```

GitHub Actions (`.github/workflows/ci.yml`) автоматически запускает `ruff check .`, индексацию ранбуков (`index_runbooks.py --clean`), `pytest -v` (**155** параметризованных проверок в **26** файлах), `promtool check rules /monitoring/alerts.yml` и `docker-smoke` (`/live` и `/metrics`).

---

## Лицензия

- **Исходный код (`src/`, `scripts/`, `tests/`):** [MIT License](LICENSE).
- **Ранбуки в `data/runbooks/`, адаптированные из StackOverflow:** распространяются с указанием ссылок на источники под лицензией **CC BY-SA** (в соответствии с условиями StackExchange).
