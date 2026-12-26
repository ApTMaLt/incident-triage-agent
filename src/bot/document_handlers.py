"""Document and payload handlers for indexing runbooks into knowledge base."""

import asyncio
import io
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from aiogram import types
from aiogram.enums import ParseMode

from src.agent.tools import get_vector_store
from src.bot.api_client import get_api_client
from src.core.config import settings
from src.rag.runbook_service import runbook_service


class DocumentProcessor:
    """Downloads and indexes Markdown/JSON runbook documents from Telegram."""

    @staticmethod
    def index_payload(title: str, error_type: str, content: str) -> dict[str, Any]:
        """Persist runbook file to disk and index into ChromaDB."""
        return runbook_service.save_and_index(
            store=get_vector_store(),
            title=title,
            error_type=error_type,
            content=content,
        )

    async def index_payload_async(self, title: str, error_type: str, content: str) -> dict[str, Any]:
        """Route runbook upload through REST API when API_BASE_URL is set, else run locally in executor."""
        api_client = get_api_client()
        if api_client is not None:
            return await api_client.create_runbook(title=title, error_type=error_type, content=content)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, lambda: self.index_payload(title, error_type, content))

    @staticmethod
    async def download_text(message: types.Message, doc: types.Document) -> str:
        """Download attached document (within size limit) and return decoded string contents."""
        if doc.file_size and doc.file_size > settings.max_upload_bytes:
            raise ValueError(f"Размер файла превышает лимит ({settings.max_upload_bytes // 1024} КБ).")
        bot = message.bot
        if bot is None:
            raise RuntimeError("Bot instance is not attached to incoming message.")
        file_io = io.BytesIO()
        await bot.download(doc, destination=file_io)
        return file_io.getvalue().decode("utf-8", errors="replace").strip()

    async def process_markdown(self, message: types.Message, filename: str, content: str) -> None:
        """Index an uploaded Markdown runbook into ChromaDB."""
        error_type = Path(filename).stem
        title = runbook_service.extract_title(content, fallback_slug=error_type)

        res = await self.index_payload_async(title, error_type, content)
        resp_text = (
            "✅ *Файл регламента успешно проиндексирован в базе знаний (ChromaDB)!*\n"
            "━━━━━━━━━━━━━━━━━━━━━━\n"
            f"📁 *Файл:* `{filename}`\n"
            f"🏷️ *ID:* `{res['id']}`\n"
            f"📖 *Заголовок:* `{res['title']}`\n"
            f"📊 *Всего регламентов в базе:* `{res['total_runbooks']}`"
        )
        await message.answer(resp_text, parse_mode=ParseMode.MARKDOWN)

    async def process_json(self, message: types.Message, filename: str, payload: dict[str, Any]) -> bool:
        """Process JSON runbook dictionary and persist to ChromaDB."""
        if "content" in payload and ("title" in payload or "error_type" in payload):
            title = str(payload.get("title", Path(filename).stem))
            error_type = str(payload.get("error_type", Path(filename).stem))
            res = await self.index_payload_async(title, error_type, str(payload["content"]))
            resp_text = (
                "✅ *JSON регламент успешно добавлен в базу знаний!*\n"
                "━━━━━━━━━━━━━━━━━━━━━━\n"
                f"🏷️ *ID:* `{res['id']}`\n"
                f"📖 *Заголовок:* `{res['title']}`\n"
                f"📊 *Всего регламентов в базе:* `{res['total_runbooks']}`"
            )
            await message.answer(resp_text, parse_mode=ParseMode.MARKDOWN)
            return True
        return False

    async def route_json_payload(
        self,
        message: types.Message,
        filename: str,
        raw_text: str,
        on_incident: Callable[[types.Message, str, str | None], Awaitable[None]],
    ) -> bool:
        """Parse JSON payload and dispatch it either as a runbook or as an incident log."""
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError:
            return False

        if not isinstance(payload, dict):
            return False
        if await self.process_json(message, filename, payload):
            return True
        if "raw_log" in payload:
            await on_incident(message, str(payload["raw_log"]), payload.get("service"))
            return True
        return False


document_processor = DocumentProcessor()
index_runbook_payload = document_processor.index_payload
index_runbook_payload_async = document_processor.index_payload_async
download_document_text = document_processor.download_text
process_markdown_runbook = document_processor.process_markdown
route_json_payload = document_processor.route_json_payload
