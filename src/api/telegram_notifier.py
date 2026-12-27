"""Best-effort Telegram push notifier for completed Alertmanager triage."""

import html
import logging

import httpx

from src.core.config import settings

logger = logging.getLogger(__name__)


def notify_telegram_alert(alertname: str, report) -> None:
    """Send escaped HTML triage summary to every configured chat ID using a single HTTP client."""
    token = settings.telegram_bot_token.strip()
    chat_ids = settings.parsed_allowed_chat_ids
    if not token or not chat_ids:
        return

    text = (
        f"<b>Alertmanager Triage:</b> {html.escape(alertname)}\n"
        f"<b>Service:</b> <code>{html.escape(report.service_name)}</code> | "
        f"<b>Route:</b> <code>{html.escape(report.execution_route.value)}</code>\n"
        f"<b>Severity:</b> {html.escape(report.severity.value)}\n"
        f"<b>Runbook:</b> <code>{html.escape(report.runbook_source)}</code>\n"
        f"<b>Root Cause:</b> {html.escape(report.root_cause[:300])}"
    )
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    with httpx.Client(timeout=5.0) as client:
        for chat_id in sorted(chat_ids):
            try:
                resp = client.post(
                    url,
                    json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
                )
                if resp.status_code >= 400:
                    logger.warning("Telegram alert push failed for chat_id=%s: HTTP %s", chat_id, resp.status_code)
            except httpx.HTTPError as exc:
                logger.warning("Telegram alert push error for chat_id=%s: %s", chat_id, exc.__class__.__name__)
