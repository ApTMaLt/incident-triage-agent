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
