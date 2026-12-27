"""Runbook upload and document handling router (/upload, /add_runbook, file attachments)."""

import json
import logging

from aiogram import F, Router, types
from aiogram.enums import ChatAction, ParseMode
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command

from src.bot.document_handlers import (
    download_document_text,
    index_runbook_payload_async,
    process_markdown_runbook,
    route_json_payload,
)
from src.bot.handlers.incident import incident_bot_service, process_incident_log
from src.core.config import settings

logger = logging.getLogger(__name__)

router = Router(name="runbook_management")

UPLOAD_HELP = (
    "📖 *Инструкция по загрузке регламента (Аналог POST /api/v1/runbooks):*\n\n"
    "1. *Через JSON в сообщении:*\n"
    "Отправьте команду `/upload` с JSON-телом:\n"
    "```json\n"
    "{\n"
    '  "title": "Keycloak OIDC JWT Signature Verification",\n'
    '  "error_type": "keycloak_jwks_stale",\n'
    '  "content": "# Title: ...\\n\\n## Symptoms...\\n\\n## Remediation..."\n'
    "}\n"
    "```\n\n"
    "2. *Через прикрепление файла:*\n"
    "Просто отправьте в чат файл `.md` (Markdown) или `.json` с регламентом!"
)


@router.message(Command("upload"))
@router.message(Command("add_runbook"))
async def handle_upload_command(message: types.Message):
    """Handle /upload and /add_runbook commands."""
    args = incident_bot_service.extract_command_args(message)

    if not args:
        await message.answer(UPLOAD_HELP, parse_mode=ParseMode.MARKDOWN)
        return

    try:
        clean_args = args.replace("```json", "").replace("```", "").strip()
        data = json.loads(clean_args)
        res = await index_runbook_payload_async(
            data.get("title", "Новый регламент"),
            data.get("error_type", "custom_runbook"),
            data["content"],
        )
        resp = (
            "✅ *Новый регламент успешно добавлен в базу знаний (ChromaDB)!*\n"
            "━━━━━━━━━━━━━━━━━━━━━━\n"
            f"🏷️ *ID:* `{res['id']}`\n"
            f"📖 *Заголовок:* `{res['title']}`\n"
            f"📊 *Всего регламентов в базе:* `{res['total_runbooks']}`"
        )
        await message.answer(resp, parse_mode=ParseMode.MARKDOWN)
    except (ValueError, KeyError, json.JSONDecodeError, TelegramAPIError):
        logger.exception("Failed to process /upload command")
        await message.answer("❌ Ошибка загрузки регламента. Проверьте формат JSON и обязательное поле content.")


@router.message(F.document)
async def handle_document(message: types.Message):
    """Handle uploaded files: .md / .json (as runbooks) or .log / .txt (as incidents)."""
    doc = message.document
    if doc is None:
        return

    raw_filename = doc.file_name or "document"
    filename = raw_filename.lower()

    if doc.file_size is not None and doc.file_size > settings.max_upload_bytes:
        limit_mb = settings.max_upload_bytes / (1024 * 1024)
        await message.answer(f"⚠️ Файл слишком большой (лимит {limit_mb:.1f} МБ).")
        return

    if message.bot:
        await message.bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
    status_msg = await message.answer(
        f"📥 _Загружаю и обрабатываю файл `{raw_filename}`..._",
        parse_mode=ParseMode.MARKDOWN,
    )

    try:
        content = await download_document_text(message, doc)
        try:
            await status_msg.delete()
        except (TelegramBadRequest, TelegramAPIError) as exc:
            logger.debug("Status message cleanup skipped: %s", exc)

        if filename.endswith(".md"):
            await process_markdown_runbook(message, raw_filename, content)
            return

        if filename.endswith(".json") and await route_json_payload(message, raw_filename, content, process_incident_log):
            return

        await process_incident_log(message, content)
    except ValueError as exc:
        await message.answer(f"⚠️ {exc!s}")
    except (KeyError, OSError, TelegramAPIError, json.JSONDecodeError):
        logger.exception("Error processing uploaded document")
        await message.answer("❌ Не удалось обработать прикреплённый файл. Проверьте кодировку UTF-8 и формат.")
