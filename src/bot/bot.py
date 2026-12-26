"""Telegram Bot for AIOps Incident Triage using aiogram 3.x."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from aiogram import BaseMiddleware, Bot, Dispatcher, types
from aiogram.exceptions import TelegramAPIError
from aiogram.types import BotCommand, BotCommandScopeDefault, TelegramObject

from src.bot.handlers import base_router, incident_router, runbook_router, services_router
from src.bot.state import is_chat_allowed
from src.core.config import settings
from src.core.observability import configure_logging

configure_logging(settings.log_level)
logger = logging.getLogger("incident_bot")

BOT_COMMANDS = [
    BotCommand(command="start", description="👋 Главное меню и знакомство с агентом"),
    BotCommand(command="help", description="📖 Справка по командам и возможностям"),
    BotCommand(command="ask", description="🚨 Анализ лога ошибки и подбор регламента"),
    BotCommand(command="health", description="📊 Статус GPU Ollama и ChromaDB"),
    BotCommand(command="services", description="🌐 Список сервисов инфраструктуры"),
    BotCommand(command="probe", description="🔌 Проверка TCP-сокета сервиса (/probe psql)"),
    BotCommand(command="runbooks", description="📚 Каталог регламентов базы знаний"),
    BotCommand(command="upload", description="📥 Добавить регламент в базу знаний"),
]


class ChatAllowlistMiddleware(BaseMiddleware):
    """Restrict bot access to configured ALLOWED_TELEGRAM_CHAT_IDS when non-empty."""

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        chat_id: int | None = None
        if isinstance(event, types.Message):
            chat_id = event.chat.id
        elif isinstance(event, types.CallbackQuery) and isinstance(event.message, types.Message):
            chat_id = event.message.chat.id

        if not is_chat_allowed(chat_id):
            logger.warning("Blocked unauthorized Telegram chat_id=%s", chat_id)
            if isinstance(event, types.Message):
                await event.answer("⛔ Доступ к боту ограничен.")
            elif isinstance(event, types.CallbackQuery):
                await event.answer("⛔ Доступ ограничен.", show_alert=True)
            return None
        return await handler(event, data)


class IncidentBotApp:
    """Encapsulates Telegram bot initialization, command registration, and polling."""

    @staticmethod
    async def setup_commands(bot: Bot) -> None:
        """Register bot commands and descriptions in Telegram Bot API for client UI hints."""
        try:
            await bot.set_my_commands(BOT_COMMANDS, scope=BotCommandScopeDefault())
            await bot.set_my_description(
                description=(
                    "AI SRE Incident Triage Agent — автоматизированный анализ инцидентов, "
                    "диагностика TCP-сокетов и подбор регламентов на базе локальной LLM и RAG."
                )
            )
            await bot.set_my_short_description(
                short_description="AI SRE Incident Triage Agent: локальный анализ инцидентов и RAG-регламенты."
            )
            logger.info("Successfully synchronized Telegram bot commands and menu UI hints.")
        except (RuntimeError, ValueError, OSError, KeyError, TelegramAPIError) as exc:
            logger.warning("Could not synchronize bot commands: %s", exc)

    @staticmethod
    def build_dispatcher() -> Dispatcher:
        """Build and configure aiogram Dispatcher with modular routers and allowlist middleware."""
        if isinstance(base_router.parent_router, Dispatcher):
            return base_router.parent_router
        dispatcher = Dispatcher()
        middleware = ChatAllowlistMiddleware()
        dispatcher.message.outer_middleware(middleware)
        dispatcher.callback_query.outer_middleware(middleware)
        dispatcher.include_router(base_router)
        dispatcher.include_router(services_router)
        dispatcher.include_router(runbook_router)
        dispatcher.include_router(incident_router)
        return dispatcher

    async def run(self) -> None:
        """Start Telegram bot polling with clean update purging."""
        token = settings.telegram_bot_token
        if not token or token.strip() == "your_telegram_bot_token_here":
            logger.error("TELEGRAM_BOT_TOKEN is not configured in .env file.")
            return

        bot = Bot(token=token)
        await self.setup_commands(bot)
        logger.info("Starting Telegram SRE bot polling with modular architecture...")
        await dp.start_polling(bot, drop_pending_updates=True)


bot_app = IncidentBotApp()
build_dispatcher = bot_app.build_dispatcher
dp = bot_app.build_dispatcher()

if __name__ == "__main__":
    asyncio.run(bot_app.run())
