"""Unit tests for LLM token usage capture and equivalent cost accounting."""

import json
from unittest.mock import MagicMock, patch

import httpx

from src.agent.orchestrator import AgentOrchestrator
from src.core.config import Settings, settings
from src.core.llm_client import OpenAICompatibleLLMClient
from src.jev.arbiter import SREJevArbiter


def _report_payload() -> str:
    return json.dumps(
        {
            "service_name": "postgresql",
            "error_signature": "FATAL: too many clients",
            "root_cause": "Connection pool exhausted.",
            "severity": "HIGH",
            "remediation_steps": ["Increase max_connections"],
            "fix_commands": ["SHOW max_connections;"],
            "runbook_relevant": True,
        }
    )


def test_chat_parses_usage_from_openai_response():
    """chat() exposes normalized prompt/completion/total token counts."""

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
            },
        )

    client = OpenAICompatibleLLMClient(
        base_url="http://127.0.0.1:8080/v1",
        transport=httpx.MockTransport(_handler),
    )
    result = client.chat(model="deepseek-v4.1-flash", messages=[{"role": "user", "content": "hi"}])
    assert result["usage"] == {
        "prompt_tokens": 120,
        "completion_tokens": 30,
        "total_tokens": 150,
        "reasoning_tokens": 0,
        "text_tokens": 0,
    }


def test_chat_missing_or_malformed_usage_falls_back_to_zero():
    """Servers that omit usage must not crash and yield zero counts."""

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    client = OpenAICompatibleLLMClient(
        base_url="http://127.0.0.1:8080/v1",
        transport=httpx.MockTransport(_handler),
    )
    result = client.chat(model="qwen2.5:3b", messages=[{"role": "user", "content": "hi"}])
    assert result["usage"] == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
        "text_tokens": 0,
    }
    assert client._normalize_usage(None) == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
        "text_tokens": 0,
    }
    assert client._normalize_usage({"prompt_tokens": "bad", "completion_tokens": None}) == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
        "text_tokens": 0,
    }


def test_chat_and_orchestrator_capture_reasoning_and_text_tokens(monkeypatch):
    """completion_tokens_details.reasoning_tokens/text_tokens are normalized and summed per incident."""

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {
                    "prompt_tokens": 56,
                    "completion_tokens": 465,
                    "total_tokens": 521,
                    "completion_tokens_details": {"reasoning_tokens": 326, "text_tokens": 139},
                },
            },
        )

    client = OpenAICompatibleLLMClient(
        base_url="http://127.0.0.1:8080/v1",
        transport=httpx.MockTransport(_handler),
    )
    res = client.chat(model="glm-5.3-flash", messages=[{"role": "user", "content": "hi"}])
    assert res["usage"] == {
        "prompt_tokens": 56,
        "completion_tokens": 465,
        "total_tokens": 521,
        "reasoning_tokens": 326,
        "text_tokens": 139,
    }
    # Malformed details safely default to 0.
    bad = client._normalize_usage(
        {"prompt_tokens": 10, "completion_tokens": 20, "completion_tokens_details": {"reasoning_tokens": "oops"}}
    )
    assert bad["reasoning_tokens"] == 0
    assert bad["text_tokens"] == 0

    monkeypatch.setattr(settings, "jev_enabled", False)
    monkeypatch.setattr(settings, "agent_mode", "react")
    fake_llm = MagicMock()
    fake_llm.chat.side_effect = [
        {
            "message": {"role": "assistant", "content": "done"},
            "usage": {"prompt_tokens": 50, "completion_tokens": 150, "reasoning_tokens": 110},
        },
        {
            "message": {"role": "assistant", "content": _report_payload()},
            "usage": {"prompt_tokens": 70, "completion_tokens": 90, "reasoning_tokens": 40},
        },
    ]
    orch = AgentOrchestrator(model_name="glm-5.3-flash")
    orch.ollama_client = fake_llm
    with (
        patch("src.agent.orchestrator.search_knowledge_base", return_value={"matches": []}),
        patch("src.agent.orchestrator.ensure_missing_context", return_value=(None, "ok")),
    ):
        report = orch.analyze_incident("FATAL: too many clients", service="postgresql")

    assert report.reasoning_tokens == 150
    assert report.completion_tokens == 240
    assert report.prompt_tokens == 120


def test_cost_estimate_uses_configurable_env_rates():
    """Equivalent cost uses configured per-1M rates and defaults to DeepSeek off-peak reference."""
    default_cfg = Settings()
    assert default_cfg.llm_input_cost_per_1m_usd == 0.15
    assert default_cfg.llm_output_cost_per_1m_usd == 0.60
    assert default_cfg.estimate_llm_cost_usd(1_000_000, 1_000_000) == 0.75
    assert default_cfg.estimate_llm_cost_usd(0, 0) == 0.0

    custom_cfg = Settings(llm_input_cost_per_1m_usd=1.0, llm_output_cost_per_1m_usd=2.0)
    assert custom_cfg.estimate_llm_cost_usd(500_000, 250_000) == 1.0


def test_single_turn_records_usage_and_cost(monkeypatch):
    """Single-turn SLOW_PATH records tokens, model, and equivalent cost on the report."""
    monkeypatch.setattr(settings, "jev_enabled", False)
    monkeypatch.setattr(settings, "agent_mode", "single_turn")
    monkeypatch.setattr(settings, "llm_input_cost_per_1m_usd", 0.15)
    monkeypatch.setattr(settings, "llm_output_cost_per_1m_usd", 0.60)

    fake_llm = MagicMock()
    fake_llm.chat.return_value = {
        "message": {"role": "assistant", "content": _report_payload()},
        "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
    }
    orch = AgentOrchestrator(model_name="deepseek-v4.1-flash")
    orch.ollama_client = fake_llm
    with (
        patch("src.agent.orchestrator.search_knowledge_base", return_value={"matches": []}),
        patch("src.agent.orchestrator.check_service_health", return_value={"status": "HEALTHY"}),
        patch("src.agent.orchestrator.discover_process_trace", return_value={"summary": ""}),
    ):
        report = orch.analyze_incident("FATAL: too many clients", service="postgresql")

    assert report.prompt_tokens == 1000
    assert report.completion_tokens == 500
    assert report.llm_model_used == "deepseek-v4.1-flash"
    assert report.estimated_llm_cost_usd == 0.00045


def test_react_mode_accumulates_usage_across_all_turns(monkeypatch):
    """ReAct mode sums tokens from every tool-calling turn plus the final structured report."""
    monkeypatch.setattr(settings, "jev_enabled", False)
    monkeypatch.setattr(settings, "agent_mode", "react")

    fake_llm = MagicMock()
    fake_llm.chat.side_effect = [
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "check_service_health", "arguments": {"service_name": "postgresql"}}}
                ],
            },
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        },
        {
            "message": {"role": "assistant", "content": "done"},
            "usage": {"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220},
        },
        {
            "message": {"role": "assistant", "content": _report_payload()},
            "usage": {"prompt_tokens": 300, "completion_tokens": 40, "total_tokens": 340},
        },
    ]
    orch = AgentOrchestrator(model_name="deepseek-v4.1-flash")
    orch.ollama_client = fake_llm
    with (
        patch("src.agent.orchestrator.search_knowledge_base", return_value={"matches": []}),
        patch("src.agent.orchestrator.ensure_missing_context", return_value=(None, "ok")),
        patch.object(orch, "_execute_tool", return_value={"status": "HEALTHY"}),
    ):
        report = orch.analyze_incident("FATAL: too many clients", service="postgresql")

    assert fake_llm.chat.call_count == 3
    assert report.prompt_tokens == 600
    assert report.completion_tokens == 70
    assert report.estimated_llm_cost_usd == settings.estimate_llm_cost_usd(600, 70)
    assert report.llm_model_used == "deepseek-v4.1-flash"


def test_react_mode_tolerates_missing_usage(monkeypatch):
    """Missing usage keys in some turns must not crash accumulation."""
    monkeypatch.setattr(settings, "jev_enabled", False)
    monkeypatch.setattr(settings, "agent_mode", "react")

    fake_llm = MagicMock()
    fake_llm.chat.side_effect = [
        {"message": {"role": "assistant", "content": "done"}},
        {
            "message": {"role": "assistant", "content": _report_payload()},
            "usage": {"prompt_tokens": 50, "completion_tokens": 5},
        },
    ]
    orch = AgentOrchestrator(model_name="qwen2.5:3b")
    orch.ollama_client = fake_llm
    with (
        patch("src.agent.orchestrator.search_knowledge_base", return_value={"matches": []}),
        patch("src.agent.orchestrator.ensure_missing_context", return_value=(None, "ok")),
    ):
        report = orch.analyze_incident("FATAL: too many clients", service="postgresql")

    assert report.prompt_tokens == 50
    assert report.completion_tokens == 5


def test_fast_path_and_non_incident_gate_report_zero_cost(monkeypatch):
    """Deterministic FAST_PATH and healthy-telemetry gate never call the LLM and cost $0.00."""
    monkeypatch.setattr(settings, "jev_enabled", False)
    monkeypatch.setattr(settings, "agent_mode", "single_turn")

    fake_llm = MagicMock()
    orch = AgentOrchestrator(model_name="deepseek-v4.1-flash")
    orch.ollama_client = fake_llm

    healthy = orch.analyze_incident(
        '2026-12-27T21:41:47+00:00 status=200 method=GET uri=/nginx-health rt=0.000 upstream=-',
        service="nginx",
    )
    assert healthy.execution_route.value == "FAST_NO_INCIDENT"
    assert healthy.prompt_tokens == 0
    assert healthy.completion_tokens == 0
    assert healthy.reasoning_tokens == 0
    assert healthy.estimated_llm_cost_usd == 0.0
    assert healthy.llm_model_used is None

    arbiter = SREJevArbiter()
    fast_report = arbiter.build_fast_path_report(
        service_name="postgresql",
        error_signature="FATAL: too many clients",
        top_match={
            "source_file": "postgresql_pool_exhaustion.md",
            "title": "PostgreSQL Pool Exhaustion",
            "runbook_content": "## Remediation\nSHOW max_connections;",
            "remediation_content": "## Remediation\nSHOW max_connections;",
        },
        confidence=0.99,
        processing_time_sec=0.01,
    )
    with patch.object(orch, "_try_fast_path", return_value=(fast_report, 0.99, [], "FAST_PATH")):
        fast = orch.analyze_incident("FATAL: too many clients", service="postgresql")

    assert fast.execution_route.value == "FAST_JEV"
    assert fast.prompt_tokens == 0
    assert fast.completion_tokens == 0
    assert fast.estimated_llm_cost_usd == 0.0
    assert fast.llm_model_used is None
    fake_llm.chat.assert_not_called()
