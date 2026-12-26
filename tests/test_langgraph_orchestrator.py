"""Unit tests verifying behavioral parity between AgentOrchestrator and LangGraphOrchestrator."""

import json

import pytest

from src.agent.langgraph_orchestrator import LangGraphOrchestrator
from src.agent.orchestrator import AgentOrchestrator
from src.core.config import settings
from src.core.exceptions import ModelBusyError, ModelInferenceError


class _ScriptedLLM:
    def __init__(self, responses: list[dict]):
        self._iter = iter(responses)

    def chat(self, *args, **kwargs):
        return next(self._iter)


def _make_responses(runbook_relevant: bool = True, fix_commands: list[str] | None = None) -> list[dict]:
    report_payload = {
        "service_name": "postgresql",
        "error_signature": "PSQLException",
        "root_cause": "Connection pool exhausted",
        "severity": "CRITICAL",
        "remediation_steps": ["Restart PgBouncer"],
        "fix_commands": fix_commands or ["systemctl restart pgbouncer"],
        "runbook_relevant": runbook_relevant,
    }
    return [
        {
            "message": {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "search_knowledge_base", "arguments": {"query": "PSQLException"}}},
                    {"function": {"name": "check_service_health", "arguments": {"service_name": "postgresql"}}},
                ],
            }
        },
        {"message": {"role": "assistant", "content": json.dumps(report_payload)}},
    ]


def test_langgraph_and_python_orchestrators_match():
    """Both orchestrators produce identical core IncidentReport fields for the same LLM trace."""
    py_orch = AgentOrchestrator()
    lg_orch = LangGraphOrchestrator(use_checkpointer=True)

    py_orch.ollama_client = _ScriptedLLM(_make_responses(fix_commands=["rm -rf /tmp/bad", "systemctl restart pgbouncer"]))  # type: ignore[assignment]
    lg_orch.ollama_client = _ScriptedLLM(_make_responses(fix_commands=["rm -rf /tmp/bad", "systemctl restart pgbouncer"]))  # type: ignore[assignment]

    py_report = py_orch.analyze_incident("FATAL: remaining connection slots are reserved", service="postgresql")
    lg_report = lg_orch.analyze_incident("FATAL: remaining connection slots are reserved", service="postgresql")

    assert lg_report.service_name == py_report.service_name
    assert lg_report.runbook_source == py_report.runbook_source
    assert lg_report.runbook_relevant == py_report.runbook_relevant
    assert lg_report.dangerous_commands == py_report.dangerous_commands == ["rm -rf /tmp/bad"]
    assert len(lg_report.agent_steps) == len(py_report.agent_steps)


def test_langgraph_clears_irrelevant_runbook_on_abstention():
    """LangGraphOrchestrator respects runbook_relevant=False abstention from LLM."""
    lg_orch = LangGraphOrchestrator()
    lg_orch.ollama_client = _ScriptedLLM(_make_responses(runbook_relevant=False))  # type: ignore[assignment]
    report = lg_orch.analyze_incident("Office printer paper jam")
    assert report.runbook_relevant is False
    assert report.runbook_source == "Не найден в базе знаний (эвристический анализ)"


def test_langgraph_raises_model_inference_and_busy_errors(monkeypatch):
    """LangGraphOrchestrator preserves ModelInferenceError and ModelBusyError semantics."""
    from src.agent import langgraph_orchestrator as lg_module

    lg_orch = LangGraphOrchestrator()

    class _BoomLLM:
        def chat(self, *args, **kwargs):
            raise OSError("connection refused")

    lg_orch.ollama_client = _BoomLLM()  # type: ignore[assignment]
    with pytest.raises(ModelInferenceError):
        lg_orch.analyze_incident("ERROR: timeout")

    monkeypatch.setattr(settings, "inference_queue_timeout_seconds", 0.05)
    assert lg_module._lg_inference_semaphore.acquire(timeout=1.0)
    try:
        with pytest.raises(ModelBusyError):
            lg_orch.analyze_incident("ERROR: timeout")
    finally:
        lg_module._lg_inference_semaphore.release()


def test_langgraph_deduplicates_repeated_tool_calls():
    """Repeated identical tool calls within a single LangGraph run reuse cached output."""
    lg_orch = LangGraphOrchestrator()
    calls = 0

    def _fake_exec(tool_name, args):
        nonlocal calls
        calls += 1
        return {"detected_exception": "PSQLException"}

    lg_orch._execute_tool = _fake_exec  # type: ignore[method-assign]
    responses = [
        {
            "message": {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "parse_log_stacktrace", "arguments": {"raw_log": "err"}}},
                ],
            }
        },
        {
            "message": {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "parse_log_stacktrace", "arguments": {"raw_log": "err"}}},
                ],
            }
        },
        {"message": {"role": "assistant", "content": "done"}},
    ]
    lg_orch.ollama_client = _ScriptedLLM(responses)  # type: ignore[assignment]
    initial = {
        "raw_log": "err",
        "sanitized_log": "err",
        "service": None,
        "max_turns": 3,
        "turn": 0,
        "messages": [{"role": "user", "content": "err"}],
        "pending_tool_calls": [],
        "tool_cache": {},
        "agent_steps": [],
    }
    state = lg_orch._node_agent_turn(initial)
    state = {**initial, **state}
    state.update(lg_orch._node_execute_tools(state))
    turn2 = lg_orch._node_agent_turn(state)
    state.update(turn2)
    state.update(lg_orch._node_execute_tools(state))
    assert calls == 1
