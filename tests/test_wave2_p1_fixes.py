"""Wave 2 P1 behavior tests: route-scoped metrics, pooled HTTP client, and Telegram webhook push."""

from unittest.mock import MagicMock, patch

import httpx

from src.core.config import settings
from src.core.llm_client import OpenAICompatibleLLMClient
from src.core.metrics import metrics_registry
from src.schemas.incident import IncidentReport, SeverityLevel


def test_requesting_unknown_paths_collapses_label_and_records_route_histograms(api_client) -> None:
    """Unmatched 404 paths collapse to path='unmatched' and durations expose per-route buckets."""
    metrics_registry.reset()
    assert api_client.get("/random-scan-path-1").status_code == 404
    assert api_client.get("/random-scan-path-2").status_code == 404

    metrics_registry.record_inference_duration(0.8, route="FAST_JEV")
    metrics_registry.record_inference_duration(36.2, route="SLOW_REACT_PM")

    rendered = api_client.get("/metrics").text
    assert 'path="/random-scan-path-1"' not in rendered
    assert 'path="unmatched",status="404"' in rendered
    assert 'inference_duration_by_route_seconds_bucket{route="FAST_JEV",le="2.0"} 1' in rendered
    assert 'inference_duration_by_route_seconds_count{route="SLOW_REACT_PM"} 1' in rendered


def test_calling_llm_client_twice_reuses_http_pool_until_closed() -> None:
    """OpenAICompatibleLLMClient reuses one httpx.Client until close() is called."""
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})
    )
    client = OpenAICompatibleLLMClient(base_url="http://127.0.0.1:9999/v1", transport=transport)
    client.chat(model="test", messages=[{"role": "user", "content": "hi"}])
    first_http = client._client
    client.chat(model="test", messages=[{"role": "user", "content": "hi again"}])
    assert first_http is not None and client._client is first_http
    client.close()
    assert client._client is None


def test_notifying_telegram_on_webhook_sends_escaped_html_to_all_allowed_chats(monkeypatch) -> None:
    """notify_telegram_alert reuses one HTTP client to post escaped HTML to every configured chat ID."""
    from src.api.telegram_notifier import notify_telegram_alert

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
    fake_client = MagicMock()
    fake_client.__enter__.return_value = fake_client
    fake_client.__exit__.return_value = False
    fake_client.post.return_value = MagicMock(status_code=200)
    with patch("src.api.telegram_notifier.httpx.Client", return_value=fake_client):
        notify_telegram_alert("Nginx502", report)
    assert fake_client.post.call_count == 2
    sent_payload = fake_client.post.call_args_list[0].kwargs["json"]
    assert sent_payload["chat_id"] == 42 and sent_payload["parse_mode"] == "HTML"
    assert "&lt;timeout&gt;" in sent_payload["text"]
