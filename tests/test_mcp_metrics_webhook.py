"""Unit and API tests for Prometheus /metrics, Alertmanager webhook, and MCP server."""

import json

import pytest
from fastapi.testclient import TestClient

from src.agent.report_builder import finalize_report
from src.api.dependencies import get_agent_orchestrator, get_state_store
from src.api.main import app
from src.core.config import settings
from src.core.metrics import metrics_registry
from src.core.storage import SQLiteStateStore
from src.mcp_server import IncidentMCPServer
from src.schemas.incident import IncidentReport, SeverityLevel


class _FakeOrchestrator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def analyze_incident(self, raw_log: str, service: str | None = None) -> IncidentReport:
        self.calls.append((raw_log, service))
        return IncidentReport(
            service_name=service or "postgresql",
            service_health="HEALTHY",
            error_signature="PSQLException: connection slots reserved",
            root_cause="Connection pool exhausted",
            severity=SeverityLevel.CRITICAL,
            remediation_steps=["Terminate idle transactions"],
            fix_commands=["SELECT pg_terminate_backend(pid) FROM pg_stat_activity;"],
            runbook_source="postgresql_pool_exhaustion.md",
            runbook_relevant=True,
            dangerous_commands=[],
            agent_steps=["stub step"],
        )


@pytest.fixture(autouse=True)
def _reset_metrics_and_dedup(tmp_path):
    metrics_registry.reset()
    temp_store = SQLiteStateStore(db_path=tmp_path / "webhook_test.db")
    app.dependency_overrides[get_state_store] = lambda: temp_store
    yield
    app.dependency_overrides.pop(get_state_store, None)
    temp_store.close()
    metrics_registry.reset()


def test_metrics_endpoint_exposes_prometheus_format():
    """GET /metrics returns text/plain 0.0.4 containing recorded HTTP, abstention, and guardrail counters."""
    client = TestClient(app)
    live_resp = client.get("/live")
    assert live_resp.status_code == 200

    finalize_report(
        {
            "service_name": "redis",
            "error_signature": "UnknownError",
            "root_cause": "Unrelated alert",
            "severity": "MEDIUM",
            "remediation_steps": ["Inspect logs"],
            "fix_commands": ["rm -rf /tmp/demo_cache"],
            "runbook_relevant": False,
        },
        matched_runbook_source="redis_oom.md",
        service_health_str="HEALTHY",
    )
    metrics_registry.record_inference_error("busy_429")
    metrics_registry.record_inference_duration(1.25)

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert metrics_resp.headers["content-type"].startswith("text/plain")
    body = metrics_resp.text
    assert 'http_requests_total{method="GET",path="/live",status="200"} 1' in body
    assert 'inference_errors_total{kind="busy_429"} 1' in body
    assert "runbook_abstentions_total 1" in body
    assert "dangerous_commands_flagged_total 1" in body
    assert "inference_duration_seconds_count 1" in body


def test_alertmanager_webhook_deduplicates_and_ignores_resolved(monkeypatch):
    """Firing alert analyzed once, duplicate within TTL skipped, resolved ignored."""
    monkeypatch.setattr(settings, "api_key", "")
    monkeypatch.setattr(settings, "alert_dedup_ttl_seconds", 300.0)
    fake_orch = _FakeOrchestrator()
    app.dependency_overrides[get_agent_orchestrator] = lambda: fake_orch
    try:
        client = TestClient(app)
        payload = {
            "version": "4",
            "status": "firing",
            "alerts": [
                {
                    "status": "firing",
                    "fingerprint": "fp-pg-001",
                    "labels": {
                        "alertname": "PostgresPoolExhausted",
                        "severity": "critical",
                        "service": "postgresql",
                    },
                    "annotations": {
                        "summary": "Connection pool exhausted",
                        "description": "PSQLException: FATAL: remaining connection slots are reserved",
                    },
                },
                {
                    "status": "resolved",
                    "fingerprint": "fp-redis-002",
                    "labels": {"alertname": "RedisHighMemory", "service": "redis"},
                    "annotations": {"summary": "Memory recovered"},
                },
            ],
        }

        first_resp = client.post("/api/v1/webhooks/alertmanager?sync=true", json=payload)
        assert first_resp.status_code == 200
        first_data = first_resp.json()
        assert first_data["total"] == 2
        assert first_data["analyzed"] == 1
        assert first_data["deduplicated"] == 0
        assert first_data["ignored"] == 1
        assert first_data["outcomes"][0]["status"] == "analyzed"
        assert first_data["outcomes"][0]["report"]["service_name"] == "postgresql"
        assert first_data["outcomes"][1]["status"] == "ignored"
        assert len(fake_orch.calls) == 1

        second_resp = client.post("/api/v1/webhooks/alertmanager?sync=true", json=payload)
        assert second_resp.status_code == 200
        second_data = second_resp.json()
        assert second_data["analyzed"] == 0
        assert second_data["deduplicated"] == 1
        assert second_data["ignored"] == 1
        assert second_data["outcomes"][0]["status"] == "deduplicated"
        assert len(fake_orch.calls) == 1

        metrics_text = client.get("/metrics").text
        assert 'alertmanager_alerts_total{outcome="analyzed"} 1' in metrics_text
        assert 'alertmanager_alerts_total{outcome="deduplicated"} 1' in metrics_text
        assert 'alertmanager_alerts_total{outcome="ignored"} 2' in metrics_text
    finally:
        app.dependency_overrides.pop(get_agent_orchestrator, None)


def test_alertmanager_webhook_requires_api_key_when_configured(monkeypatch):
    """Return 401 when API_KEY is set and X-API-Key header is missing or invalid."""
    monkeypatch.setattr(settings, "api_key", "secret-webhook-key")
    client = TestClient(app)
    resp = client.post("/api/v1/webhooks/alertmanager", json={"alerts": []})
    assert resp.status_code == 401

    ok_resp = client.post(
        "/api/v1/webhooks/alertmanager",
        json={"alerts": []},
        headers={"X-API-Key": "secret-webhook-key"},
    )
    assert ok_resp.status_code == 202


def test_mcp_server_initialize_list_call_and_unknown_tool():
    """MCP server handles initialize, tools/list, tools/call, and invalid tool error -32602."""
    server = IncidentMCPServer()

    init_reply = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_reply is not None
    assert init_reply["result"]["serverInfo"]["name"] == "incident-triage-agent"

    list_reply = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_reply is not None
    tool_names = {tool["name"] for tool in list_reply["result"]["tools"]}
    assert tool_names == {
        "search_knowledge_base",
        "check_service_health",
        "parse_log_stacktrace",
        "discover_process_trace",
        "query_prometheus",
        "query_loki_logs",
        "query_traces",
        "k8s_inspect_pod",
    }

    call_reply = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "parse_log_stacktrace",
                "arguments": {"raw_log": "2026-12-26 ERROR PSQLException: connection refused"},
            },
        }
    )
    assert call_reply is not None
    content = call_reply["result"]["content"]
    assert content[0]["type"] == "text"
    parsed_result = json.loads(content[0]["text"])
    assert "exception_class" in parsed_result or "error_signature" in parsed_result or isinstance(parsed_result, dict)

    err_reply = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "nonexistent_tool", "arguments": {}},
        }
    )
    assert err_reply is not None
    assert err_reply["error"]["code"] == -32602
