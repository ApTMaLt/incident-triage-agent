"""Incident processing router (/ask, /analyze, raw logs, JSON payloads, copy commands)."""

import asyncio
import contextlib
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
from src.core.storage import state_store
from src.schemas.incident import IncidentReport, RiskLevel

logger = logging.getLogger(__name__)

router = Router(name="incident_processing")


class IncidentBotService:
    """Executes incident analysis asynchronously and renders Telegram responses."""

    _MAX_CACHED_COMMANDS = 200

    def __init__(self) -> None:
        self._commands_cache: OrderedDict[int, list[str]] = OrderedDict()
        self._dangerous_cache: OrderedDict[int, list[str]] = OrderedDict()
        self._feedback_context_cache: OrderedDict[int, tuple[str, str, str]] = OrderedDict()

    def cache_commands(self, message_id: int, commands: list[str]) -> None:
        """Store fix commands in a bounded LRU cache keyed by Telegram message_id."""
        if not commands:
            return
        self._commands_cache[message_id] = list(commands)
        self._commands_cache.move_to_end(message_id)
        while len(self._commands_cache) > self._MAX_CACHED_COMMANDS:
            self._commands_cache.popitem(last=False)

    def cache_dangerous_commands(self, message_id: int, commands: list[str]) -> None:
        """Store flagged dangerous commands for HITL approval callback auditing."""
        if not commands:
            return
        self._dangerous_cache[message_id] = list(commands)
        self._dangerous_cache.move_to_end(message_id)
        while len(self._dangerous_cache) > self._MAX_CACHED_COMMANDS:
            self._dangerous_cache.popitem(last=False)

    def cache_feedback_context(
        self,
        message_id: int,
        raw_log: str,
        service_name: str,
        runbook_source: str = "",
    ) -> None:
        """Store original raw_log, service name, and matched runbook_source for truthful positive feedback."""
        self._feedback_context_cache[message_id] = (
            raw_log[:2000],
            service_name or "unknown",
            runbook_source or "",
        )
        self._feedback_context_cache.move_to_end(message_id)
        while len(self._feedback_context_cache) > self._MAX_CACHED_COMMANDS:
            self._feedback_context_cache.popitem(last=False)

    def get_feedback_context(self, message_id: int) -> tuple[str, str, str] | None:
        """Retrieve cached (raw_log, service_name, runbook_source) for a previously sent report message."""
        return self._feedback_context_cache.get(message_id)

    def get_cached_commands(self, message_id: int) -> list[str] | None:
        """Retrieve cached fix commands for a previously sent report message."""
        return self._commands_cache.get(message_id)

    def get_cached_dangerous_commands(self, message_id: int) -> list[str] | None:
        """Retrieve cached dangerous commands for a previously sent report message."""
        return self._dangerous_cache.get(message_id)

    @staticmethod
    async def record_approval_decision(
        operator_id: str,
        decision: str,
        incident_ref: str,
        commands: list[str],
    ) -> None:
        """Record operator HITL decision via API client when configured, else local SQLite store."""
        api_client = get_api_client()
        if api_client is not None:
            await api_client.record_approval(
                operator_id=operator_id,
                decision=decision,
                incident_ref=incident_ref,
                commands=commands,
            )
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None,
            lambda: state_store.record_approval(
                operator_id=operator_id,
                decision=decision,
                incident_ref=incident_ref,
                commands=commands,
            ),
        )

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
            review_commands = [
                item.command
                for item in report.evaluated_commands
                if item.risk_level in (RiskLevel.NEEDS_APPROVAL, RiskLevel.DESTRUCTIVE_BLOCKED)
            ] or list(report.dangerous_commands)
            keyboard = build_copy_keyboard(
                message.message_id,
                report.fix_commands,
                dangerous_commands=review_commands,
            )

            try:
                await status_msg.delete()
            except (TelegramBadRequest, TelegramAPIError) as exc:
                logger.debug("Loading message cleanup skipped: %s", exc)

            sent_msg = await self.send_safe_report(message, formatted_msg, keyboard)
            self.cache_commands(sent_msg.message_id, report.fix_commands)
            self.cache_dangerous_commands(sent_msg.message_id, review_commands)
            self.cache_feedback_context(
                sent_msg.message_id,
                raw_log,
                report.service_name,
                runbook_source=report.runbook_source,
            )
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


@router.callback_query(F.data.startswith("approve_cmd_") | F.data.startswith("reject_cmd_"))
async def handle_command_approval(callback: types.CallbackQuery):
    """Record operator HITL approval/rejection audit decision without executing shell commands."""
    data = callback.data or ""
    decision = "approved" if data.startswith("approve_cmd_") else "rejected"
    operator_id = str(callback.from_user.id) if callback.from_user else "unknown"
    await callback.answer(f"Решение записано: {decision}")
    if not isinstance(callback.message, types.Message):
        return

    message_id = callback.message.message_id
    cached_dangerous = incident_bot_service.get_cached_dangerous_commands(message_id)
    flagged_commands = cached_dangerous or []
    cache_missing = cached_dangerous is None
    try:
        await incident_bot_service.record_approval_decision(
            operator_id=operator_id,
            decision=decision,
            incident_ref=str(message_id),
            commands=flagged_commands,
        )
    except (IncidentTriageError, OSError, RuntimeError) as exc:
        logger.warning("Failed to record HITL decision: %s", exc)
        await callback.message.reply("⚠️ Не удалось записать решение в аудит-лог.")
        return

    badge = "✅ ПОДТВЕРЖДЕНО оператором" if decision == "approved" else "❌ ОТКЛОНЕНО оператором"
    cache_note = " (⚠️ кэш команд истёк после рестарта — записан пустой список)." if cache_missing else ""
    remaining_kb = build_copy_keyboard(
        message_id,
        incident_bot_service.get_cached_commands(message_id) or [],
        dangerous_commands=[],
    )
    with contextlib.suppress(TelegramBadRequest, TelegramAPIError):
        await callback.message.edit_reply_markup(reply_markup=remaining_kb)
    await callback.message.reply(
        f"{badge} (<code>{html.escape(operator_id)}</code>).{cache_note} Команды автоматически не выполняются.",
        parse_mode=ParseMode.HTML,
    )


@router.callback_query(F.data.startswith("fb_ok_"))
async def handle_positive_feedback(callback: types.CallbackQuery):
    """Record positive operator feedback using the original raw_log and service name."""
    if not isinstance(callback.message, types.Message):
        await callback.answer("Не удалось определить сообщение.")
        return
    api_client = get_api_client()
    if api_client is None:
        await callback.answer("Фидбек недоступен в standalone-режиме (не задан API_BASE_URL).", show_alert=True)
        return
    context = incident_bot_service.get_feedback_context(callback.message.message_id)
    if context is None:
        await callback.answer("Кэш исходного лога истёк (бот перезапускался).", show_alert=True)
        return
    raw_log, service_name, runbook_source = context
    commands = incident_bot_service.get_cached_commands(callback.message.message_id) or []
    try:
        await api_client.submit_feedback(
            cleaned_log=raw_log,
            service_name=service_name,
            helpful=True,
            fix_commands=commands,
            runbook_source=runbook_source or None,
            synthesize_runbook=False,
            operator_id=str(from_user.id) if (from_user := getattr(callback, "from_user", None)) else None,
        )
        await callback.answer("Спасибо! Кейс сохранён для дообучения.")
    except (IncidentTriageError, OSError, RuntimeError) as exc:
        logger.warning("Failed to submit positive feedback: %s", exc)
        await callback.answer("Не удалось сохранить фидбек.", show_alert=True)


@router.callback_query(F.data.startswith("fb_draft_"))
async def handle_positive_feedback_with_draft(callback: types.CallbackQuery):
    """Record positive feedback and create a draft runbook awaiting human /promote."""
    if not isinstance(callback.message, types.Message):
        await callback.answer("Не удалось определить сообщение.")
        return
    api_client = get_api_client()
    if api_client is None:
        await callback.answer("Фидбек недоступен в standalone-режиме (не задан API_BASE_URL).", show_alert=True)
        return
    context = incident_bot_service.get_feedback_context(callback.message.message_id)
    if context is None:
        await callback.answer("Кэш исходного лога истёк (бот перезапускался).", show_alert=True)
        return
    raw_log, service_name, runbook_source = context
    commands = incident_bot_service.get_cached_commands(callback.message.message_id) or []
    try:
        await api_client.submit_feedback(
            cleaned_log=raw_log,
            service_name=service_name,
            helpful=True,
            fix_commands=commands,
            runbook_source=runbook_source or None,
            synthesize_runbook=True,
            operator_id=str(from_user.id) if (from_user := getattr(callback, "from_user", None)) else None,
        )
        await callback.answer("Черновик ранбука создан! Подтвердите Promote в /ui.")
    except (IncidentTriageError, OSError, RuntimeError) as exc:
        logger.warning("Failed to submit draft feedback: %s", exc)
        await callback.answer("Не удалось создать черновик.", show_alert=True)
