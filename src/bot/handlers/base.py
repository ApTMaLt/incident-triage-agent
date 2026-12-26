"""Base commands router (/start, /help, /health, /status, /runbooks, /list)."""

import asyncio

from aiogram import Router, types
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart

from src.agent.tools import get_vector_store
from src.bot.api_client import get_api_client
from src.core.config import settings
from src.core.enums import SystemStatus
from src.core.health_service import health_service

router = Router(name="base_commands")


@router.message(CommandStart())
@router.message(Command("help"))
async def handle_help(message: types.Message):
    """Handle /start and /help commands (equivalent to API documentation /docs)."""
    welcome_text = (
        "👋 *Приветствую! Я AI SRE Incident Triage Agent.*\n\n"
        "Я обладаю полной функциональностью нашего REST API (100% паритет):\n\n"
        "🛠️ *Команды бота (Аналоги REST API):*\n"
        "• `/ask <лог>` — Анализ инцидента и регламент решения (`POST /api/v1/analyze`)\n"
        "• `/health`, `/status` — Состояние GPU Ollama и ChromaDB (`GET /health`)\n"
        "• `/services` — Список сервисов инфраструктуры (`GET /api/v1/services`)\n"
        "• `/probe <сервис>` — Проверка TCP-сокета сервиса (`GET /api/v1/services/{svc}/health`)\n"
        "• `/runbooks`, `/list` — Каталог базы знаний (`GET /api/v1/runbooks`)\n"
        "• `/upload <json>` — Добавить регламент на лету (`POST /api/v1/runbooks`)\n\n"
        "💡 *Интерактивные возможности:*\n"
        "1. *Анализ ошибки:* Отправьте текст лога или прикрепите `.log` / `.txt` файл.\n"
        '2. *JSON из API:* Вы можете отправить JSON вида `{"raw_log": "...", "service": "..."}`.\n'
        "3. *Добавление регламента:* Отправьте файл `.md` или `.json` — бот мгновенно обучится!\n"
        "4. *Копирование команд:* По кнопке под отчетом можно скопировать bash-команды в 1 клик."
    )
    await message.answer(welcome_text, parse_mode=ParseMode.MARKDOWN)


@router.message(Command("health"))
@router.message(Command("status"))
async def handle_health(message: types.Message):
    """Handle /health and /status commands (equivalent to GET /api/v1/health)."""
    api_client = get_api_client()
    if api_client is not None:
        data = await api_client.get_health()
        ollama_status = SystemStatus.HEALTHY if data["ollama"]["status"] == SystemStatus.HEALTHY.value else SystemStatus.UNREACHABLE
        model_found = bool(data["ollama"]["model_present"])
        ollama_err = None if ollama_status == SystemStatus.HEALTHY else "unreachable"
        vs_status = SystemStatus.HEALTHY if data["chromadb"]["status"] == SystemStatus.HEALTHY.value else SystemStatus.OFFLINE
        total_runbooks = int(data["chromadb"]["indexed_runbooks_count"])
        vs_err = None if vs_status == SystemStatus.HEALTHY else "offline"
    else:
        loop = asyncio.get_running_loop()
        ollama_status, model_found, ollama_err = await loop.run_in_executor(None, health_service.check_ollama)
        vs_status, total_runbooks, vs_err = await loop.run_in_executor(None, health_service.check_chromadb)

    if ollama_status != SystemStatus.HEALTHY:
        ollama_label = f"ERROR ({(ollama_err or 'unreachable')[:40]})"
    else:
        ollama_label = "ONLINE ✅" if model_found else "MODEL MISSING ⚠️"

    vs_label = (
        f"ONLINE ✅ ({total_runbooks} регламентов)"
        if vs_status == SystemStatus.HEALTHY
        else f"ERROR ({(vs_err or 'offline')[:40]})"
    )
    overall_healthy = (ollama_status == SystemStatus.HEALTHY) and (vs_status == SystemStatus.HEALTHY) and model_found
    overall_label = "🟢 `HEALTHY`" if overall_healthy else "🟠 `DEGRADED`"

    status_msg = (
        "📊 *Статус системы AIOps SRE Triage (REST API & Bot):*\n"
        "━━━━━━━━━━━━━━━━━━━━━━\n"
        f"• *Ollama GPU:* `{ollama_label}`\n"
        f"• *Модель:* `{settings.ollama_model}`\n"
        f"• *ChromaDB Vector Store:* `{vs_label}`\n"
        f"• *Всего регламентов в базе знаний:* `{total_runbooks}`\n"
        "• *Инференс:* Полностью локальный (без внешних API)\n"
        "━━━━━━━━━━━━━━━━━━━━━━\n"
        f"*Общее состояние:* {overall_label}"
    )
    await message.answer(status_msg, parse_mode=ParseMode.MARKDOWN)


@router.message(Command("runbooks"))
@router.message(Command("list"))
async def handle_list_runbooks(message: types.Message):
    """Handle /runbooks and /list commands (equivalent to GET /api/v1/runbooks)."""
    api_client = get_api_client()
    if api_client is not None:
        data = await api_client.list_runbooks(limit=30)
        total_count = int(data["total"])
        items = list(data["runbooks"])
    else:
        loop = asyncio.get_running_loop()
        store = await loop.run_in_executor(None, get_vector_store)
        total_count = await loop.run_in_executor(None, store.count_unique_runbooks)
        items = await loop.run_in_executor(None, lambda: store.list_documents(limit=30))

    lines = [
        f"• `{item.get('source_file') or item['id']}` — {item.get('title')}"
        for item in items
    ]
    catalog_block = "\n".join(lines) if lines else "_База знаний пуста._"

    text = (
        f"📚 *База знаний инцидентов (ChromaDB):*\n"
        f"Всего проиндексировано регламентов: `{total_count}`\n"
        f"━━━━━━━━━━━━━━━━━━━━━━\n"
        f"{catalog_block}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━\n"
        f"💡 *Как добавить новый регламент:*\n"
        f"Используйте команду `/upload` или отправьте в чат `.md` / `.json` файл!"
    )
    await message.answer(text, parse_mode=ParseMode.MARKDOWN)
