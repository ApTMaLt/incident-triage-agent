"""Unit tests for Telegram Bot dispatcher, routers, and command declarations."""

from src.bot.bot import BOT_COMMANDS, dp
from src.bot.formatters import format_incident_report
from src.bot.keyboards import build_copy_keyboard
from src.schemas.incident import IncidentReport


def test_dispatcher_router_registration():
    """Verify that Dispatcher properly includes all modular routers."""
    router_names = [sub_router.name for sub_router in dp.sub_routers]
    assert "base_commands" in router_names
    assert "service_commands" in router_names
    assert "runbook_management" in router_names
    assert "incident_processing" in router_names


def test_bot_commands_declaration():
    """Verify all REST API equivalent commands are declared in bot menu."""
    registered_cmds = {cmd.command for cmd in BOT_COMMANDS}
    expected = {"start", "help", "ask", "health", "services", "probe", "runbooks", "upload"}
    assert expected.issubset(registered_cmds)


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


def test_build_copy_keyboard():
    """Ensure copy keyboard only renders when executable commands exist."""
    kb_empty = build_copy_keyboard(123, [])
    assert kb_empty is None

    kb_with_cmds = build_copy_keyboard(123, ["systemctl restart redis"])
    assert kb_with_cmds is not None
    assert len(kb_with_cmds.inline_keyboard) == 1
