"""Behavior tests for Prometheus, Loki, and Kubernetes read-only connectors and MCP exposure."""

import httpx
import pytest

from src.connectors import K8sReadOnlyClient, LokiClient, PrometheusClient
from src.core.config import settings
from src.mcp_server import IncidentMCPServer


@pytest.mark.parametrize(
    ("setting_name", "factory", "call_args", "expected_connector"),
    [
        ("prometheus_url", PrometheusClient, ("up",), "prometheus"),
        ("loki_url", LokiClient, ('{app="api"}',), "loki"),
        ("k8s_api_url", K8sReadOnlyClient, ("default", "api-0"), "kubernetes"),
    ],
)
def test_calling_unconfigured_connector_returns_not_configured(
    monkeypatch,
    setting_name: str,
    factory,
    call_args: tuple[str, ...],
    expected_connector: str,
) -> None:
    """When connector URL is empty, it honestly reports status='not_configured'."""
    monkeypatch.setattr(settings, setting_name, "")
    client = factory()
    if expected_connector == "prometheus":
        result = client.query(*call_args)
    elif expected_connector == "loki":
        result = client.query_range(*call_args)
    else:
        result = client.inspect_pod(*call_args)
    assert result == {"status": "not_configured", "connector": expected_connector}


def test_querying_prometheus_parses_instant_vector_series() -> None:
    """PrometheusClient returns parsed metric series on successful response."""
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            json={"status": "success", "data": {"result": [{"metric": {"job": "api"}, "value": [1, "1"]}]}},
        )
    )
    res = PrometheusClient(base_url="http://prom:9090", transport=transport).query("up")
    assert res["status"] == "ok" and res["result_count"] == 1
    assert res["series"][0]["metric"]["job"] == "api"


def test_querying_loki_redacts_secrets_in_returned_logs() -> None:
    """LokiClient masks bearer tokens before returning log lines."""
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            json={"data": {"result": [{"stream": {"app": "nginx"}, "values": [["1700000000", "ERROR Authorization: Bearer secret123"]]}]}},
        )
    )
    res = LokiClient(base_url="http://loki:3100", transport=transport).query_range('{app="nginx"}')
    assert res["status"] == "ok" and res["count"] == 1
    assert "secret123" not in res["logs"][0]["line"] and "[REDACTED]" in res["logs"][0]["line"]


def test_inspecting_k8s_pod_returns_status_events_and_redacted_logs() -> None:
    """K8sReadOnlyClient extracts pod phase, waiting reason, events, and sanitized tail logs."""

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/log"):
            return httpx.Response(200, text="ERROR token=k8sSecret999 CrashLoopBackOff")
        if request.url.path.endswith("/events"):
            return httpx.Response(200, json={"items": [{"type": "Warning", "reason": "BackOff", "message": "Back-off"}]})
        return httpx.Response(
            200,
            json={"status": {"phase": "Running", "containerStatuses": [{"name": "app", "ready": False, "restartCount": 5, "state": {"waiting": {"reason": "CrashLoopBackOff"}}}]}},
        )

    res = K8sReadOnlyClient(api_url="https://k8s.local:6443", bearer_token="dummy", transport=httpx.MockTransport(_handler)).inspect_pod("prod", "api-0")
    assert res["status"] == "ok" and res["phase"] == "Running"
    assert res["containers"][0]["waiting_reason"] == "CrashLoopBackOff"
    assert res["events"][0]["reason"] == "BackOff"
    assert "k8sSecret999" not in res["logs_tail"] and "[REDACTED]" in res["logs_tail"]


def test_calling_mcp_connector_tool_exposes_tool_and_reports_not_configured(monkeypatch) -> None:
    """MCP lists all three read-only connector tools and executes query_prometheus."""
    monkeypatch.setattr(settings, "prometheus_url", "")
    server = IncidentMCPServer()
    names = {tool["name"] for tool in server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]}
    assert {"query_prometheus", "query_loki_logs", "k8s_inspect_pod"}.issubset(names)

    called = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "query_prometheus", "arguments": {"promql": "up"}}})
    assert "not_configured" in called["result"]["content"][0]["text"]


def test_inspecting_k8s_pod_surfaces_403_errors_on_events_and_logs() -> None:
    """When events or logs return HTTP 403, connector reports events_error/logs_error honestly."""

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/events") or request.url.path.endswith("/log"):
            return httpx.Response(403, text="Forbidden")
        return httpx.Response(200, json={"status": {"phase": "Running", "containerStatuses": []}})

    res = K8sReadOnlyClient(
        api_url="https://k8s.local:6443",
        bearer_token="dummy",
        transport=httpx.MockTransport(_handler),
    ).inspect_pod("prod", "api-0")
    assert res["status"] == "ok"
    assert res["events_error"] == "HTTP_403"
    assert res["logs_error"] == "HTTP_403"
