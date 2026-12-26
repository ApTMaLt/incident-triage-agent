"""Incident processing router (/ask, /analyze, raw logs, JSON payloads, copy commands)."""

import asyncio
import html
import logging
from collections import OrderedDict

from aiogram import F, Router, types
from aiogram.enums import ChatAction, ParseMode
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command

from src.bot.api_client import get_api_client
from src.bot.document_handlers import route_json_payload
from src.bot.formatters import format_incident_report
from src.bot.keyboards import build_copy_keyboard
from src.bot.state import get_bot_orchestrator
from src.core.exceptions import IncidentTriageError
from src.core.observability import generate_request_id, request_id_var
from src.schemas.incident import IncidentReport

logger = logging.getLogger(__name__)

router = Router(name="incident_processing")


class IncidentBotService:
    """Executes incident analysis asynchronously and renders Telegram responses."""

    _MAX_CACHED_COMMANDS = 200

    def __init__(self) -> None:
        self._commands_cache: OrderedDict[int, list[str]] = OrderedDict()

    def cache_commands(self, message_id: int, commands: list[str]) -> None:
        """Store fix commands in a bounded LRU cache keyed by Telegram message_id."""
        if not commands:
            return
        self._commands_cache[message_id] = list(commands)
        self._commands_cache.move_to_end(message_id)
        while len(self._commands_cache) > self._MAX_CACHED_COMMANDS:
            self._commands_cache.popitem(last=False)

    def get_cached_commands(self, message_id: int) -> list[str] | None:
        """Retrieve cached fix commands for a previously sent report message."""
        return self._commands_cache.get(message_id)

    @staticmethod
    def extract_command_args(message: types.Message) -> str:
        """Extract argument text following any bot command (e.g. /ask, /probe, /upload)."""
        parts = (message.text or "").strip().split(maxsplit=1)
        return parts[1].strip() if len(parts) > 1 else ""

    @staticmethod
    async def send_safe_report(
        message: types.Message,
        formatted_text: str,
        keyboard: types.InlineKeyboardMarkup | None,
    ) -> types.Message:
        """Send formatted HTML report with plain text fallback if parse error occurs."""
        try:
            return await message.answer(formatted_text, parse_mode=ParseMode.HTML, reply_markup=keyboard)
        except (TelegramBadRequest, TelegramAPIError) as exc:
            logger.debug("HTML parse error, falling back to plain text: %s", exc)
            return await message.answer(formatted_text, parse_mode=None, reply_markup=keyboard)

    @staticmethod
    async def execute_analysis(raw_log: str, service: str | None) -> IncidentReport:
        """Use REST API client when API_BASE_URL is configured; otherwise run local orchestrator."""
        api_client = get_api_client()
        if api_client is not None:
            return await api_client.analyze_incident(raw_log=raw_log, service=service)
        orchestrator = get_bot_orchestrator()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, lambda: orchestrator.analyze_incident(raw_log=raw_log, service=service)
        )

    async def process_log(self, message: types.Message, raw_log: str, service: str | None = None) -> None:
        """Run full triage ReAct pipeline and send formatted report."""
        if len(raw_log.strip()) < 5:
            await message.answer("⚠️ Пожалуйста, отправьте более содержательный лог ошибки.")
            return

        token = request_id_var.set(generate_request_id())
        if message.bot:
            await message.bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
        status_msg = await message.answer(
            "🔄 _Анализирую лог сбоя и ищу регламент в базе знаний..._",
            parse_mode=ParseMode.MARKDOWN,
        )

        try:
            report = await self.execute_analysis(raw_log, service)
            formatted_msg = format_incident_report(report)
            keyboard = build_copy_keyboard(message.message_id, report.fix_commands)

            try:
                await status_msg.delete()
            except (TelegramBadRequest, TelegramAPIError) as exc:
                logger.debug("Loading message cleanup skipped: %s", exc)

            sent_msg = await self.send_safe_report(message, formatted_msg, keyboard)
            self.cache_commands(sent_msg.message_id, report.fix_commands)
        except (IncidentTriageError, RuntimeError, ValueError, KeyError, OSError, TelegramAPIError):
            logger.exception("Error processing user log")
            await message.answer("❌ Не удалось обработать инцидент. Попробуйте позже или проверьте /health.")
        finally:
            request_id_var.reset(token)


incident_bot_service = IncidentBotService()
process_incident_log = incident_bot_service.process_log


@router.message(Command("ask"))
@router.message(Command("analyze"))
async def handle_ask_command(message: types.Message):
    """Handle /ask and /analyze commands (equivalent to POST /api/v1/analyze)."""
    args = incident_bot_service.extract_command_args(message)
    if not args:
        await message.answer(
            "⚠️ Укажите лог ошибки после команды. Например:\n`/ask FATAL: sorry, too many clients already`",
            parse_mode=ParseMode.MARKDOWN,
        )
        return
    await process_incident_log(message, args)


@router.message(F.text & ~F.text.startswith("/"))
async def handle_log_message(message: types.Message):
    """Receive raw log, JSON payload, or plain text; process accordingly."""
    if not message.text:
        return
    text = message.text.strip()
    if (text.startswith("{") and text.endswith("}")) or (text.startswith("```json") and text.endswith("```")):
        clean_json = text.replace("```json", "").replace("```", "").strip()
        if await route_json_payload(message, "custom_runbook.json", clean_json, process_incident_log):
            return

    await process_incident_log(message, text)


@router.callback_query(F.data.startswith("copy_cmds_"))
async def handle_copy_commands(callback: types.CallbackQuery):
    """Send pure command block for one-click mobile terminal copying from cache."""
    await callback.answer()
    if not isinstance(callback.message, types.Message):
        return
    cached = incident_bot_service.get_cached_commands(callback.message.message_id)
    if cached:
        cmds = html.escape("\n".join(cached))
        await callback.message.reply(f"<pre><code>{cmds}</code></pre>", parse_mode=ParseMode.HTML)
    else:
        await callback.message.reply("ℹ️ Кэш команд истёк (бот перезапускался). Скопируйте команды из отчёта выше.")
