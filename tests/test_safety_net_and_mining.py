"""Unit tests for three-tier Safety Net, ProcessMiner (DFG + depends_on), and enhanced Goal Tracking."""

from src.agent.command_guardrail import command_guardrail
from src.agent.orchestrator import AgentOrchestrator
from src.agent.report_builder import finalize_report
from src.agent.tools import discover_process_trace
from src.bot.formatters import format_incident_report
from src.mining.process_miner import ProcessMiner
from src.schemas.incident import RiskLevel


def test_three_tier_safety_net_classification():
    """Classify diagnostic, state-mutating, destructive, and unknown commands with fail-safe default."""
    results = command_guardrail.classify_commands(
        [
            "df -h",
            "systemctl restart nginx",
            "rm -rf /var/lib/docker",
            "custom_unknown_script --apply",
        ]
    )
    levels = [item.risk_level for item in results]
    assert levels == [
        RiskLevel.SAFE_READONLY,
        RiskLevel.NEEDS_APPROVAL,
        RiskLevel.DESTRUCTIVE_BLOCKED,
        RiskLevel.NEEDS_APPROVAL,
    ]
    assert command_guardrail.find_dangerous([item.command for item in results]) == ["rm -rf /var/lib/docker"]


def test_report_builder_and_formatter_include_evaluated_commands():
    """ReportBuilder populates evaluated_commands and ReportFormatter renders risk badges."""
    report = finalize_report(
        {
            "service_name": "nginx",
            "error_signature": "502 Bad Gateway",
            "root_cause": "Upstream auth service unavailable",
            "severity": "HIGH",
            "remediation_steps": ["Check status", "Restart service"],
            "fix_commands": ["df -h", "systemctl restart nginx", "DROP TABLE users;"],
            "runbook_relevant": True,
        },
        matched_runbook_source="nginx_502.md",
        service_health_str="HEALTHY",
        process_mining_insight="Upstream dependencies (nginx): keycloak -> postgresql",
    )
    assert len(report.evaluated_commands) == 3
    assert report.dangerous_commands == ["DROP TABLE users;"]
    assert report.process_mining_insight == "Upstream dependencies (nginx): keycloak -> postgresql"

    html_output = format_incident_report(report)
    assert "🟢 SAFE" in html_output
    assert "🟡 APPROVAL" in html_output
    assert "🔴 BLOCKED" in html_output
    assert "Process Mining" in html_output


def test_process_miner_upstream_dependencies_and_dfg_summary():
    """ProcessMiner traverses depends_on BFS order and extracts cascading DFG insights."""
    miner = ProcessMiner()
    upstream = miner.get_upstream_dependencies("nginx")
    assert upstream == ["keycloak", "redis", "postgresql"]

    result = discover_process_trace(service_name="nginx", error_symptom="502")
    assert result["cases_analyzed"] >= 1
    assert "keycloak" in result["upstream_dependencies"]
    assert "postgresql" in result["upstream_dependencies"]
    assert len(result["happy_path_commands"]) >= 1
    assert "Upstream dependencies (nginx):" in result["summary"]


def test_orchestrator_early_exit_with_process_trace_and_health(monkeypatch):
    """ReAct loop exits early once both discover_process_trace and check_service_health succeed."""
    orch = AgentOrchestrator(model_name="stub-model", ollama_host="http://127.0.0.1:11434/v1")
    llm_calls = 0

    def _fake_chat(**kwargs):
        nonlocal llm_calls
        llm_calls += 1
        return {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "discover_process_trace", "arguments": {"service_name": "nginx"}}},
                    {"function": {"name": "check_service_health", "arguments": {"service_name": "nginx"}}},
                ],
            }
        }

    monkeypatch.setattr(orch.ollama_client, "chat", _fake_chat)
    steps: list[str] = []
    matched, health, trace = orch._run_tool_calling_loop(
        messages=[{"role": "user", "content": "nginx 502"}],
        max_turns=5,
        agent_steps=steps,
    )
    assert llm_calls == 1
    assert matched is None
    assert health is not None
    assert trace is not None and "Upstream dependencies (nginx)" in trace
