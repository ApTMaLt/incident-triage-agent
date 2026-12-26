# AIOps SRE Incident Triage Agent

Локальный (on-premise) ИИ-агент для автоматической локализации сбоев, анализа логов, проверки доступности сервисов по TCP и выдачи проверенных команд восстановления на базе локальной LLM и гибридного двуязычного (EN+RU) RAG.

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
*После перехода с `BAAI/bge-small-en-v1.5` на мультиязычную `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` старые векторы несовместимы — флаг `--clean` полностью пересоздаёт коллекцию `incident_runbooks` для всех 22 регламентов.*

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
| `COSINE_THRESHOLD` | Порог отсечки гибридного поиска | `0.55` |
| `CHUNK_MAX_CHARS` | Макс. размер чанка при индексации ранбука (символов) | `1200` |
| `CHUNK_OVERLAP_CHARS` | Перекрытие между соседними чанками (символов) | `150` |
| `MAX_CONTEXT_RUNBOOK_CHARS` | Жёсткий бюджет текста ранбука в промпте LLM (приоритет `Remediation`) | `5000` |
| `API_KEY` | Опциональный ключ `X-API-Key` для `POST /api/v1/runbooks` и `/upload` | *(пусто)* |
| `TELEGRAM_BOT_TOKEN` | Токен Telegram-бота (маскируется в логах) | *(пусто)* |
| `ALLOWED_TELEGRAM_CHAT_IDS` | Опциональный allowlist chat ID через запятую | *(пусто)* |
| `MAX_UPLOAD_BYTES` | Максимальный размер файла в боте (байт) | `1048576` (1 МБ) |

---

## Проверки и CI

```bash
ruff check .
pytest -v
```

GitHub Actions (`.github/workflows/ci.yml`) автоматически запускает `ruff check .` и `pytest -v` на каждый push и pull request.
