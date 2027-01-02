"""Unit tests for Telegram Bot report formatting."""

from src.bot.formatters import format_incident_report
from src.schemas.incident import IncidentReport


def test_incident_report_formatter():
    """Ensure report formatter renders escaped Telegram HTML with dangerous command warnings."""
    report = IncidentReport(
        service_name="postgresql",
        service_health="🟢 LIVE OPEN",
        error_signature="FATAL: max_connections <reached>",
        root_cause="Exhausted pool_size",
        severity="CRITICAL",
        remediation_steps=["1. Restart PgBouncer"],
        fix_commands=["systemctl restart pgbouncer"],
        dangerous_commands=["rm -rf /tmp/old_data"],
        runbook_source="pg_pool.md",
        agent_steps=["Шаг 1 (ReAct): search_knowledge_base(query='pg') -> найдено: pg_pool.md"],
    )
    formatted = format_incident_report(report)
    assert "<b>ОТЧЕТ ОБ ИНЦИДЕНТЕ SRE / DEVOPS</b>" in formatted
    assert "&lt;reached&gt;" in formatted
    assert "pool_size" in formatted
    assert "systemctl restart pgbouncer" in formatted
    assert "потенциально опасные команды" in formatted
    assert "rm -rf /tmp/old_data" in formatted
    assert "Шаги и инструменты агента (ReAct)" in formatted


def test_bot_feedback_forwards_runbook_source():
    """IncidentBotService caches runbook_source and handle_positive_feedback forwards it via api_client."""
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch

    from aiogram import types

    from src.bot.handlers.incident import handle_positive_feedback, incident_bot_service

    incident_bot_service.cache_feedback_context(
        42,
        "FATAL: too many clients already",
        "postgresql",
        runbook_source="postgresql_pool_exhaustion.md [Раздел: Symptoms]",
    )
    incident_bot_service.cache_commands(42, ["systemctl status postgresql"])

    fake_client = SimpleNamespace(submit_feedback=AsyncMock(return_value={"status": "recorded"}))
    fake_msg = SimpleNamespace(message_id=42)
    fake_callback = SimpleNamespace(message=fake_msg, answer=AsyncMock())

    with (
        patch("src.bot.handlers.incident.get_api_client", return_value=fake_client),
        patch("src.bot.handlers.incident.isinstance", return_value=True, create=True),
    ):
        _ = types.Message
        asyncio.run(handle_positive_feedback(fake_callback))

    fake_client.submit_feedback.assert_awaited_once_with(
        cleaned_log="FATAL: too many clients already",
        service_name="postgresql",
        helpful=True,
        fix_commands=["systemctl status postgresql"],
        runbook_source="postgresql_pool_exhaustion.md [Раздел: Symptoms]",
        synthesize_runbook=False,
        operator_id=None,
    )


def test_incident_report_formatter_fast_assist():
    """FAST_ASSIST renders clearly as preliminary SAFE_READONLY guidance."""
    from src.schemas.incident import ExecutionRoute

    report = IncidentReport(
        service_name="nginx",
        error_signature="504 Gateway Time-out",
        root_cause="[Preliminary FAST_ASSIST] Probable match: nginx_504.md",
        severity="HIGH",
        execution_route=ExecutionRoute.FAST_ASSIST,
        jev_confidence=0.62,
        processing_time_sec=0.05,
    )
    formatted = format_incident_report(report)
    assert "FAST_ASSIST" in formatted
    assert "SAFE_READONLY" in formatted
    assert "LLM" in formatted
