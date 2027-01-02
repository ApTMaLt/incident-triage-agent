# Как устроен AIOps Incident Triage Agent: смысловая карта работы

> **Примечание о версии (`v4.3.0`):** это обзорная историческая карта ранних версий (`MiniLM` / `8 признаков`). Актуальный стек в `v4.3.0`: `Qwen/Qwen3-Embedding-0.6B-Q` (`1024-dim`, opt-in `LoRA v1` + `--symptom-dense`), **`SRE-Jev` (`3,084` признака, `v7.1_prod` / opt-in `v10.2` с `zcol_gate` и `FAST_ASSIST`)**, **`ExemplarMemory` (SQLite WAL)**, **`IncidentFingerprint` + `VerificationProbeGate`** и **`428 passed, 4 skipped (56 files)`**. Актуальные детали: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) и [docs/SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md).

Этот документ объясняет на верхнем уровне, как система принимает сырой лог аварии, безопасно и автономно расследует инцидент и выдаёт структурированный отчёт с проверенными командами восстановления — от входного запроса до финального JSON и оценки качества. Без построчного пересказа отдельных классов.

---

## 1. Что на входе и какую задачу решаем

На входе всегда две сущности:
1. **Инцидент** — неструктурированный, «грязный» лог ошибки, стектрейс или русскоязычное описание проблемы от дежурного инженера (опционально с подсказкой имени сервиса).
2. **База знаний и инфраструктура** — набор Markdown-регламентов (`data/runbooks/*.md`, сейчас **100** проверенных файлов / **478** чанков) и декларативная топология сервисов (`config/services.json`, 13 сервисов с `depends_on`).

**Главная задача:** быстро локализовать причину сбоя, проверить реальную доступность сервиса по сети, подобрать *действительно релевантный* регламент (на английском или русском запросе) и вернуть строго валидированный план восстановления (`IncidentReport`), при этом:
- **не отправлять секреты** из логов в LLM и логи приложения;
- **не подсовывать чужой регламент**, если ошибка незнакома или не относится к базе знаний;
- **не выходить за рамки 6 ГБ VRAM** (`num_ctx = 4096`) даже на огромных логах и пользовательских ранбуках;
- **не зависеть от одного провайдера LLM** (работать с Ollama, `llama.cpp`, `vLLM`, `SGLang` или облачным `/v1` API без смены кода).

---

## 2. Общая карта пайплайна

```mermaid
flowchart TD
    User["Инженер / Alertmanager / MCP-клиент"] --> TG["Telegram-бот (aiogram 3)"]
    User --> API["FastAPI REST API (/api/v1/*) + GET /ui"]
    User --> MCP["MCP-сервер (stdio JSON-RPC 2.0)"]
    TG -->|"API_BASE_URL (Docker Compose)"| API

    API --> MW["Request Context (X-Request-ID)\n+ API Key / Allowlist / Лимит файла / /metrics"]
    MW --> SAN["1. Маскирование секретов (LogSanitizer)"]
    SAN --> DEDUP_ALERT["Alertmanager Dedup + История\n(SQLiteStateStore, WAL)"]
    DEDUP_ALERT --> RAG["2. Гибридный RAG (Dense + BM25 + RRF k=60)\n+ авто-присоединение Remediation"]
    RAG --> JEV{"3. ExemplarMemory + SRE-Jev (CPU, 3084d)\n+ IncidentFingerprint + VerificationProbeGate"}
    JEV -- "Да (FAST_PATH, ~1-4s, 0 MB VRAM)" --> REP
    JEV -- "Нет (SLOW_PATH)" --> SEM["4. Очередь GPU (Semaphore + timeout -> HTTP 429)"]
    SEM --> ORCH["5. Автономный ReAct-цикл (AgentOrchestrator)"]
    ORCH <--> LLM["OpenAICompatibleLLMClient (/v1/chat/completions)\nOllama / llama.cpp / vLLM / SGLang"]
    ORCH --> TOOLS["Инструменты агента:\nLogParser | KnowledgeSearchTool | NetworkDiagnostics | ProcessMiner (DFG)"]
    TOOLS --> ORCH

    ORCH --> GEN["6. Финальный Structured JSON\n(response_format: json_schema)"]
    GEN --> REP["7. Верификация и 3-уровневый Safety Net:\nSAFE_READONLY / NEEDS_APPROVAL / DESTRUCTIVE_BLOCKED"]
    REP --> OUT["IncidentReport + agent_steps\n(GET /ui, Telegram HITL, GET /api/v1/incidents & /approvals)"]
    OUT --> FB["Operator Feedback (POST /api/v1/feedback)\n-> RunbookSynthesizer + Atomic Shadow Swap"]
```

---

## 3. Шаг 1. Входные каналы и защита от split-brain (`Single-Owner Topology`)

У системы два равноправных входа:
- **REST API / Swagger (`/docs`)** на FastAPI.
- **Telegram-бот** на `aiogram 3`.

**Ключевой архитектурный риск и как он закрыт:**
Если в `docker-compose.yml` оба контейнера (`api` и `bot`) одновременно монтируют один SQLite-файл ChromaDB (`PersistentClient`), блокировки `threading.Lock` и семафор GPU работают **только внутри одного процесса** — возникают `database is locked`, рассинхрон индекса и два одновременных запроса в 6 ГБ VRAM.

Поэтому реализована **single-owner топология**:
- В `docker-compose.yml` **только контейнер `api`** владеет `./data/chroma_db`, `./data/runbooks` и семафором GPU.
- Контейнер `bot` не монтирует БД вообще — он ходит в `api` по HTTP через `IncidentApiClient` (`API_BASE_URL=http://api:8000`), пробрасывает `X-API-Key` на изменяющие запросы и ждёт готовности `api` через `healthcheck` на `GET /live` (`condition: service_healthy`).
- В локальной разработке при пустом `API_BASE_URL` бот может работать полностью автономно в одном процессе (вынося весь блокирующий I/O — эмбеддинги, TCP-пробы, health-проверки — в `run_in_executor`, чтобы не замораживать `asyncio` event loop).

**Дополнительные барьеры на входе:**
- **Опциональный `X-API-Key`** (`hmac.compare_digest`) на `POST /api/v1/runbooks` и `/upload`.
- **Allowlist чатов Telegram (`ALLOWED_TELEGRAM_CHAT_IDS`)** через outer middleware.
- **Лимит размера загружаемого файла (`MAX_UPLOAD_BYTES = 1 МБ`)**.
- **Сквозной `X-Request-ID`** (`contextvars`) и тайминги каждой стадии в логах.
- **Разделение `/live` и `/ready`:** `/live` мгновенно отвечает `200 OK` без походов в БД/LLM; `/ready` проверяет реальную готовность зависимостей (`200`/`503`).

---

## 4. Шаг 2. Санитизация логов и ограничение очереди GPU (`LogSanitizer` + `429 Backpressure`)

Прежде чем сырой лог попадёт в логи сервера или в LLM, он проходит через **`LogSanitizer`**:
- маскирует `Authorization: Bearer ...` и `Basic ...`;
- скрывает пароли в URI баз данных (`postgresql://user:[REDACTED]@host:5432/db`);
- заменяет значения `password=`, `secret=`, `api_key=`, `token=`, `access_token=` на `[REDACTED]`;
- вырезает ключи формата `AKIA[0-9A-Z]{16}`.

Сама сигнатура ошибки (`PSQLException: remaining connection slots are reserved`) остаётся нетронутой.

**Защита от перегрузки GPU:**
На видеокарте с 6 ГБ VRAM параллельные запросы к 7B-модели приводят к троттлингу или OOM. Вместо бесконечной очереди используется ограниченный семафор:
- число одновременных инференсов задаётся `MAX_CONCURRENT_INFERENCES` (по умолчанию `1`);
- ожидание слота ограничено `INFERENCE_QUEUE_TIMEOUT_SECONDS` (по умолчанию `5 сек.`);
- если слот не освободился — выбрасывается `ModelBusyError`, который API превращает в честный **HTTP `429 Too Many Requests` с заголовком `Retry-After`**, а бот — в понятное сообщение повторить позже.

---

## 5. Шаг 3. Подготовка базы знаний: чанкинг, мультиязычность и атомарная запись

### Почему нельзя индексировать ранбук целиком
Встроенные **100** ранбуков имеют размер `~1–3 КБ`, но API принимает ранбуки до `50 000` символов, а бот — файлы до `1 МБ`. Индексация файла целиком даёт двойной сбой:
1. Модель эмбеддингов обрезает хвост текста (где обычно лежит секция `## Remediation` и команды).
2. При вставке в `num_ctx = 4096` гигантский ранбук вытесняет `system_prompt` и сам лог ошибки.

### Как работает `RunbookChunker`
1. Режет Markdown по секционным заголовкам (`##` / `###`), сохраняя заголовок документа (`# Title`) в каждом чанке для контекста.
2. Если одна секция превышает `CHUNK_MAX_CHARS` (`1200`), дополнительно дробит её по абзацам или строкам с перекрытием `CHUNK_OVERLAP_CHARS` (`150`).
3. Каждый чанк получает метаданные: `source_file`, `title`, `error_type`, `section_title`, `chunk_index` и флаг **`is_remediation`** (определяется декларативно по ключевым словам из `config/runbook_rules.json`).
4. Сейчас **100** ранбуков превращаются в **478 смысловых чанков**, а каталог `/api/v1/runbooks` и `/health` дедуплицирует их по `source_file` и честно показывает **100 уникальных ранбуков**.

### Почему мультиязычная модель эмбеддингов
Все **100** встроенных ранбуков написаны на **английском** (`0` кириллицы), но инженер может спросить по-русски (*«закончились коннекты в постгресе»*).
- Англоязычная `BAAI/bge-small-en-v1.5` на таком запросе полностью ломалась (возвращала `ssl_certificate_expired.md` для PostgreSQL и `mysql_lock_wait_timeout.md` для Docker).
- Поэтому в ранних версиях (v1–v3) использовалась **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`** (384 dim), а начиная с `v4.x` стек переведён на **`Qwen/Qwen3-Embedding-0.6B-Q`** (`1024-dim`, FastEmbed ONNX на CPU, опционально `LoRA v1` FP16 ONNX) — без конкуренции с LLM за 6 ГБ VRAM.
- Кэш модели хранится в постоянном каталоге `FASTEMBED_CACHE_DIR` (`./data/fastembed_cache`), а не во временной папке ОС.
- Для E5-совместимых моделей автоматически добавляются префиксы `query: ` / `passage: `.

### Атомарность и единый клиент ChromaDB
- `VectorStoreManager` держит **один** переиспользуемый `chromadb.PersistentClient` (с `threading.Lock` и счётчиком версии `version`, инкрементируемым на каждой мутации).
- При обновлении ранбука (`RunbookService.save_and_index()`):
  1. новый `.md` пишется во временный файл;
  2. **сначала** считаются эмбеддинги новых чанков (если шаг упадёт — старые чанки не пострадают!);
  3. под локом удаляются старые чанки по `source_file` и вставляются новые;
  4. временный файл атомарно заменяет целевой через `os.replace`.

---

## 6. Шаг 4. Гибридный поиск: Dense + BM25 + RRF (без ручных коэффициентов)

В ранних версиях поиск опирался на один глобальный порог косинусного расстояния (`0.33` → `0.62` → `0.55`) и магическую поправку `0.06`. Это оказалось хрупким: любая смена модели, размера чанка или языка запроса сдвигает шкалу расстояний, а near-miss запрос вроде *«PostgreSQL slow SELECT query missing index»* имеет дистанцию `0.4295` — ближе, чем реальный русский запрос про SSL (`0.5226`).

Поэтому **ранжирование** и **решение об отказе (abstention)** разделили на две разные задачи:

### Ранжирование через Reciprocal Rank Fusion (RRF)
1. **Векторный поиск (Dense):** ChromaDB возвращает ближайшие по смыслу чанки (отлично понимает русские парафразы и синонимы).
2. **Лексический поиск (BM25):** собственный чистый Python-индекс `BM25Scorer` (стандартные `k1 = 1.5`, `b = 0.75`, Unicode-токенизация EN+RU) ищет точные совпадения сигнатур (`PSQLException`, `overlay2`, `502`, `OOMKilled`). Индекс кэшируется в памяти по `store.version` и перестраивается **только после изменения базы**.
3. **Слияние по рангам (RRF, стандартный `rrf_k = 60`):**
   $$\text{rrf\_score}(d) = \frac{1}{k + \text{rank}_{\text{dense}}(d)} + \frac{1}{k + \text{rank}_{\text{bm25}}(d)}$$
   Работает только с **позициями** в двух списках, поэтому не зависит от абсолютной шкалы дистанций модели.
4. **Дедупликация и сборка `Remediation`:** кандидаты схлопываются по `source_file` (берётся лучший чанк каждого ранбука). Если лучшим оказался чанк `## Symptoms` или `## Overview`, ретривер автоматически добирает секцию `## Remediation` из того же файла (`store.get_by_source(..., only_remediation=True)`) и формирует точную ссылку вида `postgresql_pool_exhaustion.md [Раздел: Symptoms] [+ Remediation]`.

---

## 7. Шаг 5. Автономный ReAct-цикл и бюджет контекста

### Как распределяется контекстное окно (`num_ctx = 4096`)

```text
+-------------------------------------------------------------------+
| System Prompt + JSON-схемы инструментов (~600-800 tok)            |
+-------------------------------------------------------------------+
| Санитизированный raw_log (до 6000 chars: 60% голова + 40% хвост)  |
+-------------------------------------------------------------------+
| История ReAct + найденный ранбук (до 5000 chars, приоритет        |
| у секции Remediation; при обрезке добавляется маркер)             |
+-------------------------------------------------------------------+
| Финальный промпт + IncidentReport JSON Schema (~500-700 tok)      |
+-------------------------------------------------------------------+
```

### Что происходит внутри `AgentOrchestrator`
1. **Чистый старт:** модель получает только системный промпт (`prompts/system_prompt.txt`) и ограниченный `raw_log` — без предзагрузки RAG и сокета. Это ускоряет первый ход и заставляет агента самому выбирать инструменты:
   - `parse_log_stacktrace` (`LogParser` — декларативный парсер на `config/log_parser_rules.json`, без зашитых регулярок);
   - `search_knowledge_base` (`KnowledgeSearchTool` → `RunbookRetriever`);
   - `check_service_health` (`NetworkDiagnostics` → реальное TCP-рукопожатие `socket.connect_ex` по `config/services.json`).
2. **Устойчивый парсинг вызовов (`ToolCallParser`):** принимает как нативные `tool_calls` из `/v1/chat/completions`, так и несколько подряд идущих JSON-объектов в `content` через `json.JSONDecoder.raw_decode`.
3. **Дедупликация вызовов:** повторный вызов `(tool_name, sorted_args)` внутри одного запуска возвращает кэшированный результат вместо лишней работы.
4. **Досрочный выход:** как только и ранбук найден, и сокет проверен (`matched_runbook and service_health`), цикл сразу завершается.
5. **Пост-цикловая страховка (`ensure_missing_context`):** если 7B-модель пропустила RAG или проверку сокета, страховка детерминированно добирает недостающий контекст (соблюдая бюджет `max_context_runbook_chars`) и честно помечает это в `agent_steps`.

---

## 8. Шаг 6. Универсальный LLM-клиент без vendor lock-in (`OpenAICompatibleLLMClient`)

Ядро не привязано к SDK `ollama`. Все вызовы идут через тонкий `httpx`-клиент **`OpenAICompatibleLLMClient`** по стандартному протоколу:
- **`POST {base_url}/chat/completions`** — с `temperature`, `tools` и `response_format: {"type": "json_schema", ...}` (Constrained Decoding);
- **`GET {base_url}/models`** — универсальный health-check доступности сервера и наличия модели.

Переключение движка инференса делается **только через `.env`**:
- **Ollama** (по умолчанию): если `LLM_BASE_URL` пуст, используется `OLLAMA_HOST/v1`.
- **`llama.cpp` (`llama-server`)**: `LLM_BASE_URL=http://127.0.0.1:8080/v1` — ниже overhead на GTX 1060 6 ГБ.
- **`vLLM` / `SGLang`**: на Linux-серверах с большой GPU.
- **Облачные `/v1` API** (с опциональным `LLM_API_KEY`, замаскированным в `repr`).

Таймаут (`OLLAMA_TIMEOUT_SECONDS`) и сбои сети транслируются в `ModelInferenceError` → **HTTP `503 Service Unavailable`** с санитизированным сообщением (полные детали пишутся только в серверный лог).

---

## 9. Шаг 7. Финальная верификация и Guardrails (`ReportBuilder` + `CommandRiskGuardrail`)

На финальном шаге LLM обязана вернуть JSON строго по схеме `IncidentReport`. Затем включаются детерминированные проверки в коде:

1. **LLM-верификация релевантности (`runbook_relevant`):**
   - В `prompts/report_prompt.txt` модель прямо спрашивают, относится ли найденный регламент к этой ошибке.
   - Если `runbook_relevant == false`, `ReportBuilder.finalize()` **сбрасывает** `runbook_source` в `"Не найден в базе знаний (эвристический анализ)"` и пишет в `agent_steps`: `"Верификация (LLM): кандидат отклонён как нерелевантный"`.
   - Это решает задачу **abstention** без лишних вызовов LLM и без хрупкого порога `0.55` (что критично для near-miss запросов вроде *«slow SELECT in Postgres»* vs *«pool exhaustion»*).
2. **Очистка артефактов:** из `remediation_steps` и `fix_commands` вырезаются случайные ```` ```bash ```` и пустые строки, нормализуется `SeverityLevel`.
3. **Guardrail опасных команд (`CommandRiskGuardrail`):**
   - Каждая команда из `fix_commands` проверяется на деструктивные паттерны (`rm -rf`, `DROP DATABASE`, `DROP TABLE`, `TRUNCATE TABLE`, `mkfs`, `dd if=`, `curl ... | sh`, `chmod -R 777`).
   - Совпадения попадают в `dangerous_commands`, фиксируются в `agent_steps` и выводятся **явным предупреждением** перед блоком команд в Telegram.
4. **Безопасный вывод в Telegram:** `ReportFormatter` использует **`ParseMode.HTML` + `html.escape()`** (не ломается на `snake_case` и `<tag>` в логах), а кнопка «Скопировать команды» берёт данные из ограниченного LRU-кэша `OrderedDict` по `message_id`, а не из хрупкого парсинга текста сообщения.

---

## 10. Как проверяется качество системы

Проверки разделены на **три контура**:

### 1. Детерминированный и герметичный контур (CI, 0 LLM)
Запускается на каждом push/PR в `.github/workflows/ci.yml`:
- `ruff check .` — статический анализ (0 ошибок).
- `python scripts/index_runbooks.py --clean` + `pytest -v` — **95** автотестов (API, бот, чанкинг, BM25/RRF, `LogSanitizer`, `CommandRiskGuardrail`, `429`/`503`, `X-API-Key`, `OpenAICompatibleLLMClient`, `/metrics`, async Alertmanager webhook + Telegram push, MCP-сервер, SQLite state store, HITL, `SLOW_PATH` guardrails, Wave 1–3 регрессии).
- `docker-smoke` — проверяет `monitoring/alerts.yml` через `promtool check rules`, собирает Docker-образ и проверяет `/live` и `/metrics` (`text/plain`).

### Интеграционный слой: `/metrics`, Alertmanager, SQLite, HITL и MCP
- **Prometheus `/metrics` (`src/core/metrics.py`):** потокобезопасный `MetricsRegistry` без новых зависимостей (`http_requests_total` по шаблону `route.path` / `unmatched`, `inference_errors_total`, гистограмма `inference_duration_by_route_seconds` по `FAST_JEV` / `SLOW_REACT_PM`, `runbook_abstentions_total`, `dangerous_commands_flagged_total`, `alertmanager_alerts_total`).
- **Alertmanager Webhook (`src/api/routes/webhooks.py`):** `POST /api/v1/webhooks/alertmanager` по умолчанию отвечает `202 Accepted` (`BackgroundTasks`, есть `?sync=true`), пропускает `resolved`, дедуплицирует `firing` через `SQLiteStateStore` (TTL `ALERT_DEDUP_TTL_SECONDS`) и при заданных `TELEGRAM_BOT_TOKEN` + `ALLOWED_TELEGRAM_CHAT_IDS` отправляет best-effort HTML-уведомление в Telegram.
- **История и HITL-аудит (`src/core/storage.py`):** `GET /api/v1/incidents` отдаёт последние инциденты, `POST /api/v1/approvals` и `GET /api/v1/approvals` вместе с инлайн-кнопками **«Подтвердить / Отклонить»** в Telegram-боте фиксируют решения оператора (без автовыполнения команд).
- **MCP-сервер (`src/mcp_server.py`):** stdio JSON-RPC 2.0 интерфейс (`initialize`, `tools/list`, `tools/call`) для подключения `search_knowledge_base`, `check_service_health`, `parse_log_stacktrace` и `discover_process_trace` в Cursor / Claude Desktop.
- **3-уровневый Safety Net (`src/agent/command_guardrail.py`):** разделяет команды на `SAFE_READONLY`, `NEEDS_APPROVAL` и `DESTRUCTIVE_BLOCKED` (неизвестные → fail-safe `NEEDS_APPROVAL`).
- **Process Mining и топология — *experimental / prototype* (`src/mining/process_miner.py`):** строит граф зависимостей `depends_on` из `config/services.json` и DFG-выжимку из `data/event_logs/historical_traces.csv` (`113` строк: `29` демо + `84` реальных Loghub-сессий, кэш по `st_mtime_ns`) на `networkx.DiGraph` (ранний выход в ReAct при наличии `process_trace` + `service_health`).
- **Каскадный роутер `SRE-Jev` и самообучение (`src/jev/`, `src/mining/runbook_synthesizer.py`):** CPU-классификатор (`scikit-learn` `LogisticRegression` + out-of-fold Platt scaling, безопасные JSON-веса в `data/jev_models/router_model.json`, без `pickle`). Артефакт `v-exp-8-scalar-oof` (`feature_dim=8` при сохранении поддержки `392`): **`accuracy=0.936`**, **`brier=0.0728`**, **`fast_path_rate=0.618 (68/110)`**, **`fast_path_error_rate=0.000`** (`threshold=0.90`). `RunbookSynthesizer` санитизирует текст (`sanitize_log()`), комментирует `DESTRUCTIVE_BLOCKED` команды и атомарно индексирует новые `.md`-ранбуки; переобучение с фидбеком запускается через `python -m scripts.run_jev_ablation --with-feedback` (`sample_weight=2.0`). Результаты экспериментов: [docs/SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md).
- **Профиль мониторинга (`monitoring/`):** `docker compose --profile monitoring up` поднимает Prometheus, Alertmanager и Grafana с готовым дашбордом и правилами [`monitoring/alerts.yml`](monitoring/alerts.yml) (проверяются `promtool check rules` в CI).
- **Веб-дашборд (`GET /ui`):** zero-build HTML/JS панель (`src/api/static/ui.html`) со статусом `SRE-Jev`, формой триажа (опциональный `X-API-Key`), кнопками **`👍 Helpful / 👎 Not Helpful`** (`POST /api/v1/feedback`), историей инцидентов (`GET /api/v1/incidents`), таблицей `HITL Approval Audit` (`GET /api/v1/approvals`), панелью топологии и DFG (`GET /api/v1/topology`) и поиском по каталогу из **100** проверенных ранбуков.
- **Опциональный Cross-Encoder Reranker (`src/rag/reranker.py`):** при `RERANKER_ENABLED=true` переранжирует top-K кандидатов RRF через CPU ONNX `TextCrossEncoder`. Замер `scripts/eval_reranker.py` показал, что англоцентричный `Xenova/ms-marco-MiniLM-L-6-v2` добавляет ~132× задержки (`19.8 ms → 2618.1 ms`) и снижает `Recall@3` (`0.990 → 0.971`) и `MRR` (`0.981 → 0.971`), поэтому по умолчанию `RERANKER_ENABLED=false`.

### 2. Evaluation ретривера (`scripts/eval_rag.py`)
Фактический результат на полном бенчмарке `data/benchmark_cases.json` (**110 кейсов**: 100/100 ранбуков + 5 OOD/near-miss, **478** чанков):
- **`Recall@1`: `0.971` (`102/105`)**
- **`Recall@3`: `0.990` (`104/105`)**
- **`MRR`: `0.981`** (средняя задержка CPU: `19.8 ms`)

### 3. End-to-End evaluation с живой LLM (`scripts/eval_e2e.py`)
Поддерживает `--limit N`, `--ids 2,18` и стратифицированный пресет `--subset core20`:
- **`runbook_hit_rate`** — доля позитивных кейсов, где выбран правильный ранбук;
- **`abstention_rate`** — доля негативных / near-miss кейсов, где честно выставлено `runbook_relevant = false`;
- **`latency`** в разрезе `FAST_JEV` vs `SLOW_REACT_PM`.

Фактический живой прогон `--subset core20` на локальной Ollama (`16/20` завершено до `120.0s` таймаута на `#17`): **`FAST_JEV` — `9/9` HIT (`0.56 s`)**, **`SLOW_REACT_PM` — `5/6` HIT + `1/1` OOD abstain (`86.5 s`)**. Полная таблица: [docs/SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md).

---

## 11. Сквозной пример: путь одного инцидента

**Вход:**
```text
ERROR Authorization: Bearer eyJhbGci.secret connecting to postgresql://admin:s3cr3t@db:5432/app
FATAL: remaining connection slots are reserved for non-replication superuser connections
```

1. **API / Bot:** запрос получает `X-Request-ID` (например, `a1b2c3d4e5f6`).
2. **`LogSanitizer`:** заменяет токен и пароль на `[REDACTED]`, сохраняя `FATAL: remaining connection slots are reserved...`.
3. **Очередь GPU:** запрашивается семафор (`timeout = 5s`). Слот свободен → работа начинается (если занят — сразу `HTTP 429` + `Retry-After`).
4. **ReAct-цикл:** LLM вызывает `search_knowledge_base` и `check_service_health("postgresql")`.
   - **`RunbookRetriever`:** Dense (ChromaDB) + BM25 (из кэша) сливаются через RRF → на 1-м месте `postgresql_pool_exhaustion.md [Раздел: Symptoms] [+ Remediation]` (чанк симптомов автоматически дополнен секцией команд восстановления).
   - **`NetworkDiagnostics`:** делает реальный TCP-handshake на порт PostgreSQL из `config/services.json`.
   - Увидев оба факта, цикл завершается досрочно.
5. **Финальный JSON:** модель генерирует `IncidentReport` по схеме, ставит `runbook_relevant = true`, `severity = CRITICAL`, заполняет `root_cause`, `remediation_steps`, `fix_commands`.
6. **`ReportBuilder` + `CommandRiskGuardrail`:** чистит markdown-мусор, проверяет команды на деструктивность и прикладывает `agent_steps`.
7. **Выход:** в API возвращается валидный JSON `IncidentReport`, в Telegram — экранированный HTML-отчёт с кнопкой копирования команд из LRU-кэша.

---

## 12. Глоссарий терминов

| Термин | Простое объяснение |
|---|---|
| **ReAct (Reasoning + Acting)** | Паттерн, при котором LLM не просто отвечает текстом, а итеративно выбирает и вызывает инструменты (парсер лога, поиск в базе знаний, проверка сокета), опираясь на их реальные ответы. |
| **RAG (Retrieval-Augmented Generation)** | Подход, при котором перед генерацией ответа система находит релевантные фрагменты во внешней базе знаний (ChromaDB), снижая вероятность выдуманных команд. |
| **Chunking + Overlap** | Нарезка длинного Markdown-документа на смысловые секции (`##`/`###`) с небольшим перекрытием текста между соседними частями, чтобы не терять смысл на границах. |
| **Dense + BM25** | Два дополняющих вида поиска: **Dense** (эмбеддинги) понимает смысл и работает между русским и английским, **BM25** точно ловит редкие технические токены (`PSQLException`, `overlay2`, `502`). |
| **RRF (Reciprocal Rank Fusion)** | Формула слияния двух списков выдачи **только по рангам** (`1 / (k + rank)`), не зависящая от абсолютной шкалы дистанций модели. |
| **Abstention (`runbook_relevant`)** | Способность системы честно сказать «в базе знаний нет подходящего регламента» на незнакомую или близкую по словам, но другую ошибку (near-miss). |
| **Single-Owner Topology** | Архитектура развёртывания, при которой только один сервис (`api`) напрямую работает с файлом SQLite/ChromaDB и GPU-семафором, а остальные (`bot`) обращаются к нему по HTTP. |
| **Backpressure (`429`)** | Контролируемый отказ (`HTTP 429 Too Many Requests` + `Retry-After`) при переполнении очереди к GPU вместо бесконечного ожидания и падения по памяти. |
| **Constrained Decoding (`json_schema`)** | Режим инференса, при котором сервер LLM на уровне токенов гарантирует валидный JSON строго по переданной схеме Pydantic. |
| **Log Sanitization / Redaction** | Автоматическая замена секретов (токенов, паролей, ключей) на `[REDACTED]` до записи в логи и отправки в нейросеть. |
| **Command Risk Guardrail** | Детерминированная проверка сгенерированных команд на деструктивные шаблоны (`rm -rf`, `DROP DATABASE`, `curl \| sh`) с явным предупреждением оператору. |
| **Liveness (`/live`) vs Readiness (`/ready`)** | `/live` проверяет, что сам процесс жив (без I/O); `/ready` проверяет, что готовы зависимости (LLM и ChromaDB). |
| **Recall@K / MRR** | Метрики качества поиска: `Recall@K` — доля запросов, где правильный ранбук попал в топ-K; `MRR` (Mean Reciprocal Rank) — среднее `1 / позиция` правильного ответа (1.0 = всегда первый). |
