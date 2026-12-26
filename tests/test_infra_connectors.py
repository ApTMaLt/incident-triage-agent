"""Hermetic unit tests for Prometheus, Loki, Kubernetes read-only connectors and MCP wiring."""

import httpx

from src.connectors import K8sReadOnlyClient, LokiClient, PrometheusClient
from src.core.config import settings
from src.mcp_server import IncidentMCPServer


def test_connectors_return_not_configured_when_unset(monkeypatch) -> None:
    """All connectors must return honest status='not_configured' when URLs are empty."""
    monkeypatch.setattr(settings, "prometheus_url", "")
    monkeypatch.setattr(settings, "loki_url", "")
    monkeypatch.setattr(settings, "k8s_api_url", "")

    assert PrometheusClient().query("up") == {"status": "not_configured", "connector": "prometheus"}
    assert LokiClient().query_range('{app="api"}') == {"status": "not_configured", "connector": "loki"}
    assert K8sReadOnlyClient().inspect_pod("default", "api-0") == {
        "status": "not_configured",
        "connector": "kubernetes",
    }


def test_prometheus_connector_parses_result() -> None:
    """PrometheusClient.query parses instant vector series over MockTransport."""

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"status": "success", "data": {"result": [{"metric": {"job": "api"}, "value": [1, "1"]}]}},
        )

    client = PrometheusClient(base_url="http://prom:9090", transport=httpx.MockTransport(_handler))
    res = client.query("up")
    assert res["status"] == "ok"
    assert res["result_count"] == 1
    assert res["series"][0]["metric"]["job"] == "api"


def test_loki_connector_redacts_secrets() -> None:
    """LokiClient.query_range must redact secrets from returned log lines."""

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": {
                    "result": [
                        {
                            "stream": {"app": "nginx"},
                            "values": [["1700000000", "ERROR Authorization: Bearer secret123 upstream 502"]],
                        }
                    ]
                }
            },
        )

    client = LokiClient(base_url="http://loki:3100", transport=httpx.MockTransport(_handler))
    res = client.query_range('{app="nginx"}')
    assert res["status"] == "ok"
    assert res["count"] == 1
    assert "secret123" not in res["logs"][0]["line"]
    assert "[REDACTED]" in res["logs"][0]["line"]


def test_k8s_connector_inspects_pod_and_redacts_logs() -> None:
    """K8sReadOnlyClient parses pod status, events, and sanitizes tail logs."""

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/log"):
            return httpx.Response(200, text="ERROR token=k8sSecret999 CrashLoopBackOff")
        if path.endswith("/events"):
            return httpx.Response(200, json={"items": [{"type": "Warning", "reason": "BackOff", "message": "Back-off"}]})
        return httpx.Response(
            200,
            json={
                "status": {
                    "phase": "Running",
                    "containerStatuses": [
                        {"name": "app", "ready": False, "restartCount": 5, "state": {"waiting": {"reason": "CrashLoopBackOff"}}}
                    ],
                }
            },
        )

    client = K8sReadOnlyClient(
        api_url="https://k8s.local:6443",
        bearer_token="dummy",
        transport=httpx.MockTransport(_handler),
    )
    res = client.inspect_pod("prod", "api-0")
    assert res["status"] == "ok"
    assert res["phase"] == "Running"
    assert res["containers"][0]["waiting_reason"] == "CrashLoopBackOff"
    assert res["events"][0]["reason"] == "BackOff"
    assert "k8sSecret999" not in res["logs_tail"]
    assert "[REDACTED]" in res["logs_tail"]


def test_mcp_exposes_connector_tools(monkeypatch) -> None:
    """MCP server tools/list and tools/call must expose the three read-only connectors."""
    monkeypatch.setattr(settings, "prometheus_url", "")
    server = IncidentMCPServer()
    listed = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    names = {tool["name"] for tool in listed["result"]["tools"]}
    assert {"query_prometheus", "query_loki_logs", "k8s_inspect_pod"}.issubset(names)

    called = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "query_prometheus", "arguments": {"promql": "up"}},
        }
    )
    assert "not_configured" in called["result"]["content"][0]["text"]
