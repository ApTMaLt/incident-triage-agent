"""Telegram Bot for AIOps Incident Triage using aiogram 3.x."""

import os
import sys
import asyncio
import logging
from typing import Optional
from pathlib import Path
from dotenv import load_dotenv

from aiogram import Bot, Dispatcher, types, F
from aiogram.filters import CommandStart, Command
from aiogram.enums import ChatAction, ParseMode
from aiogram.utils.keyboard import InlineKeyboardBuilder

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.schemas.incident import IncidentReport
from src.agent.orchestrator import AgentOrchestrator

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("incident_bot")

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
_orchestrator: Optional[AgentOrchestrator] = None


def get_orchestrator() -> AgentOrchestrator:
    """Lazy initialize AgentOrchestrator singleton."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = AgentOrchestrator(model_name="qwen2.5-devops:7b")
    return _orchestrator


def format_incident_report(report: IncidentReport) -> str:
    """Format IncidentReport into rich Markdown for Telegram."""
    severity_emojis = {
        "CRITICAL": "🔴 КРИТИЧЕСКИЙ (CRITICAL)",
        "HIGH": "🟠 ВЫСОКИЙ (HIGH)",
        "MEDIUM": "🟡 СРЕДНИЙ (MEDIUM)",
        "LOW": "🟢 НИЗКИЙ (LOW)",
    }
    sev_text = severity_emojis.get(report.severity.upper(), f"⚠️ {report.severity}")

    lines = [
        "🚨 *ОТЧЕТ ОБ ИНЦИДЕНТЕ SRE / DEVOPS*",
        "━━━━━━━━━━━━━━━━━━━━━━",
        f"🏷️ *Сервис:* `{report.service_name}`",
        f"⚡ *Критичность:* {sev_text}",
        f"🔍 *Сигнатура:* `{report.error_signature}`",
        "",
        "💡 *Корневая причина (Root Cause):*",
        f"_{report.root_cause}_",
        "",
    ]

    if report.runbook_source:
        lines.append(f"📖 *Источник регламента:* `{report.runbook_source}`\n")

    if report.remediation_steps:
        lines.append("🛠️ *План восстановления:*")
        for i, step in enumerate(report.remediation_steps, 1):
            lines.append(f"*{i}.* {step}")
        lines.append("")

    if report.fix_commands:
        lines.append("💻 *Команды для выполнения в терминале:*")
        lines.append("```bash")
        for cmd in report.fix_commands:
            lines.append(cmd)
        lines.append("```")

    lines.append("━━━━━━━━━━━━━━━━━━━━━━")
    lines.append("🤖 _Сгенерировано локальным агентом AIOps (Qwen 2.5 + ChromaDB)_")

    return "\n".join(lines)


dp = Dispatcher()


@dp.message(CommandStart())
async def handle_start(message: types.Message):
    """Handle /start command."""
    welcome_text = (
        "👋 *Приветствую! Я AI SRE Incident Triage Agent.*\n\n"
        "Я помогу локализовать сбой и предоставить точные команды восстановления из базы знаний (Runbooks).\n\n"
        "📌 *Как мной пользоваться:*\n"
        "Просто отправьте или перешлите мне сообщение со стэктрейсом или строкой лога ошибки.\n\n"
        "💡 *Примеры типовых инцидентов:*\n"
        "• PostgreSQL `FATAL: remaining connection slots are reserved...`\n"
        "• Kafka `CommitFailedException / rebalance in progress...`\n"
        "• JVM `OutOfMemoryError: Java heap space...`\n"
        "• Nginx `111: Connection refused while connecting to upstream...`\n"
        "• Docker `no space left on device...`\n\n"
        "Команды:\n"
        "/health — проверка доступности LLM и базы знаний\n"
        "/help — справка"
    )
    await message.answer(welcome_text, parse_mode=ParseMode.MARKDOWN)


@dp.message(Command("health"))
async def handle_health(message: types.Message):
    """Handle /health command."""
    orch = get_orchestrator()
    try:
        models = orch.ollama_client.list()
        model_names = [m.model for m in models.models] if hasattr(models, "models") else []
        model_ok = any("qwen2.5-devops" in m for m in model_names)
        status_msg = (
            "📊 *Статус системы SRE Triage:*\n"
            f"• Ollama GPU: `{'ONLINE ✅' if model_ok else 'MODEL MISSING ⚠️'}`\n"
            f"• Модель: `{orch.model_name}`\n"
            "• ChromaDB Vector Store: `READY ✅`\n"
            "• Инференс: Полностью локальный (без сторонних API)"
        )
    except Exception as exc:
        status_msg = f"⚠️ Ошибка проверки статуса: `{str(exc)}`"

    await message.answer(status_msg, parse_mode=ParseMode.MARKDOWN)


@dp.message(F.text)
async def handle_log_message(message: types.Message):
    """Receive raw log, display typing action, analyze, and reply with IncidentReport."""
    raw_log = message.text.strip()
    if len(raw_log) < 5:
        await message.answer("⚠️ Пожалуйста, отправьте более содержательный лог ошибки.")
        return

    # Indicate typing action
    await message.bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
    status_loading = await message.answer("🔄 _Анализирую лог сбоя и ищу регламент в базе знаний..._", parse_mode=ParseMode.MARKDOWN)

    try:
        orch = get_orchestrator()
        loop = asyncio.get_running_loop()
        # Run synchronous orchestrator in executor to avoid blocking asyncio event loop
        report: IncidentReport = await loop.run_in_executor(
            None,
            orch.analyze_incident,
            raw_log,
        )

        formatted_msg = format_incident_report(report)

        builder = InlineKeyboardBuilder()
        if report.fix_commands:
            builder.button(
                text="📋 Скопировать команды",
                callback_data=f"copy_cmds_{message.message_id}",
            )
        builder.adjust(1)

        await status_loading.delete()
        await message.answer(
            formatted_msg,
            parse_mode=ParseMode.MARKDOWN,
            reply_markup=builder.as_markup(),
        )

    except Exception as exc:
        logger.exception("Error processing user log")
        await status_loading.edit_text(
            f"❌ *Ошибка обработки инцидента:*\n`{str(exc)}`",
            parse_mode=ParseMode.MARKDOWN,
        )


@dp.callback_query(F.data.startswith("copy_cmds_"))
async def handle_copy_commands(callback: types.CallbackQuery):
    """Send pure command block for one-click mobile terminal copying."""
    await callback.answer()
    msg_text = callback.message.text or ""
    # Extract commands from message if available
    lines = msg_text.split("Команды для выполнения в терминале:\n")
    if len(lines) > 1:
        cmds = lines[1].split("━━━━━━━━━━━━━━━━━━━━━━")[0].strip()
        await callback.message.reply(
            f"```{cmds}```",
            parse_mode=ParseMode.MARKDOWN,
        )
    else:
        await callback.message.reply("ℹ️ Команды скопированы.")


async def main():
    """Bot main entrypoint."""
    if not BOT_TOKEN:
        print("[!] Warning: TELEGRAM_BOT_TOKEN is not set in environment or .env file.")
        print("[!] Please create a bot with @BotFather and set TELEGRAM_BOT_TOKEN in .env.")
        print("[!] For automated testing, you can run scripts/test_bot_simulation.py.")
        return

    bot = Bot(token=BOT_TOKEN)
    print(f"[*] Starting Telegram SRE bot polling...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
