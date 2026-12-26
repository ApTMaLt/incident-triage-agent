"""Regression tests for deep audit Wave 2 P1 fixes (#4, #5, #6, #7)."""

from pathlib import Path
from unittest.mock import MagicMock

import httpx
from fastapi.testclient import TestClient

from src.api.dependencies import get_agent_orchestrator, get_state_store
from src.api.main import app
from src.core.config import settings
from src.core.llm_client import OpenAICompatibleLLMClient
from src.core.metrics import metrics_registry
from src.core.sanitizer import sanitize_log
from src.core.storage import SQLiteStateStore
from src.schemas.incident import IncidentReport, SeverityLevel


def test_p1_4_prometheus_route_cardinality_and_histograms() -> None:
    """Unmatched 404 paths must collapse to path='unmatched' and durations expose per-route histograms."""
    metrics_registry.reset()
    client = TestClient(app)
    assert client.get("/random-scan-path-1").status_code == 404
    assert client.get("/random-scan-path-2").status_code == 404

    metrics_registry.record_inference_duration(0.8, route="FAST_JEV")
    metrics_registry.record_inference_duration(36.2, route="SLOW_REACT_PM")

    rendered = client.get("/metrics").text
    assert 'path="/random-scan-path-1"' not in rendered
    assert 'path="unmatched",status="404"' in rendered
    assert 'inference_duration_by_route_seconds_bucket{route="FAST_JEV",le="2.0"} 1' in rendered
    assert 'inference_duration_by_route_seconds_count{route="SLOW_REACT_PM"} 1' in rendered


def test_p1_5_alertmanager_webhook_async_202_default(tmp_path: Path, monkeypatch) -> None:
    """Default Alertmanager webhook returns 202 Accepted and executes triage in background task."""
    monkeypatch.setattr(settings, "api_key", "")
    store = SQLiteStateStore(db_path=tmp_path / "async_hook.db")
    fake_orch = MagicMock()
    fake_orch.analyze_incident.return_value = IncidentReport(
        service_name="redis",
        severity=SeverityLevel.HIGH,
        error_signature="OOM command not allowed",
        root_cause="Redis maxmemory reached.",
        remediation_steps=["Check memory"],
        fix_commands=["redis-cli info memory"],
        runbook_source="redis_oom.md",
        runbook_relevant=True,
    )
    app.dependency_overrides[get_state_store] = lambda: store
    app.dependency_overrides[get_agent_orchestrator] = lambda: fake_orch
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/v1/webhooks/alertmanager",
            json={
                "alerts": [
                    {
                        "status": "firing",
                        "fingerprint": "async-fp-1",
                        "labels": {"alertname": "RedisOOM", "service": "redis"},
                        "annotations": {"summary": "OOM command not allowed"},
                    }
                ]
            },
        )
        assert resp.status_code == 202
        assert resp.json()["outcomes"][0]["status"] == "queued"
        fake_orch.analyze_incident.assert_called_once()
        assert store.list_incidents(limit=5)[0]["service_name"] == "redis"
    finally:
        app.dependency_overrides.pop(get_state_store, None)
        app.dependency_overrides.pop(get_agent_orchestrator, None)
        store.close()


def test_p1_6_expanded_sanitizer_rules() -> None:
    """LogSanitizer must redact JWT, token=, PEM keys, Telegram, GitHub, OpenAI, and Slack tokens."""
    raw = (
        "token=plainSecret123 "
        "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signaturePartHere "
        "tg=123456789:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw "
        "gh=ghp_1234567890abcdefghij1234567890 "
        "pat=github_pat_1234567890abcdefghij123456 "
        "oai=sk-1234567890abcdefghijklmnop "
        "slack=xoxb-1234567890-abcdefghij "
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----"
    )
    cleaned = sanitize_log(raw)
    for secret in (
        "plainSecret123",
        "eyJhbGciOiJIUzI1NiJ9",
        "AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw",
        "ghp_1234567890abcdefghij1234567890",
        "github_pat_1234567890abcdefghij123456",
        "sk-1234567890abcdefghijklmnop",
        "xoxb-1234567890-abcdefghij",
        "MIIEowIBAAKCAQEA",
    ):
        assert secret not in cleaned


def test_p1_7_llm_client_reuses_pooled_httpx_client() -> None:
    """OpenAICompatibleLLMClient must reuse a single httpx.Client instance until close() is called."""

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    client = OpenAICompatibleLLMClient(
        base_url="http://127.0.0.1:9999/v1",
        transport=httpx.MockTransport(_handler),
    )
    client.chat(model="test", messages=[{"role": "user", "content": "hi"}])
    first_http = client._client
    client.chat(model="test", messages=[{"role": "user", "content": "hi again"}])
    second_http = client._client
    assert first_http is not None
    assert first_http is second_http
    client.close()
    assert client._client is None


def test_webhook_telegram_notification_best_effort(monkeypatch) -> None:
    """_notify_telegram_alert must post HTML message when token and chat IDs are configured."""
    from unittest.mock import patch

    from src.api.routes.webhooks import _notify_telegram_alert

    monkeypatch.setattr(settings, "telegram_bot_token", "123456:TESTTOKEN")
    monkeypatch.setattr(settings, "allowed_telegram_chat_ids", "42,99")
    report = IncidentReport(
        service_name="nginx",
        severity=SeverityLevel.HIGH,
        error_signature="502 Bad Gateway",
        root_cause="Upstream down <timeout>.",
        remediation_steps=["Restart upstream"],
        fix_commands=["systemctl status nginx"],
        runbook_source="nginx_502_bad_gateway.md",
        runbook_relevant=True,
    )
    fake_resp = MagicMock(status_code=200)
    with patch("src.api.routes.webhooks.httpx.post", return_value=fake_resp) as mock_post:
        _notify_telegram_alert("Nginx502", report)
    assert mock_post.call_count == 2
    sent_payload = mock_post.call_args_list[0].kwargs["json"]
    assert sent_payload["chat_id"] == 42
    assert "&lt;timeout&gt;" in sent_payload["text"]
    assert sent_payload["parse_mode"] == "HTML"
