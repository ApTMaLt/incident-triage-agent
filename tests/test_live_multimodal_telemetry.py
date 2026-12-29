"""Unit and end-to-end mocked tests for Wave 6 live multimodal telemetry wiring."""

from __future__ import annotations

from typing import Any

import pytest

from src.agent.log_localizer import summarize_log_entries
from src.agent.telemetry_localizer import (
    collect_live_multimodal_telemetry,
    localize_from_telemetry,
)
from src.connectors.loki import LokiClient
from src.connectors.prometheus import PrometheusClient
from src.core.config import settings


def test_prometheus_query_range_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "prometheus_url", "")
    client = PrometheusClient()
    assert client.query_range("up", start=100, end=200, step="15s") == {
        "status": "not_configured",
        "connector": "prometheus",
    }


def test_prometheus_query_range_parses_bounded_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    client = PrometheusClient()
    fake_payload = {
        "data": {
            "result": [
                {
                    "metric": {"service": "orders"},
                    "values": [[100, "1.5"], [115, "NaN"], [130, "2.5"]],
                }
            ]
        }
    }
    monkeypatch.setattr(client, "_get_json", lambda path, params=None: (fake_payload, None))
    res = client.query_range("rate(http_requests_total[1m])", start=100, end=130, step="15s")
    assert res["status"] == "ok"
    assert res["series"] == [{"metric": {"service": "orders"}, "values": [(100.0, 1.5), (130.0, 2.5)]}]


def test_loki_query_window_redacts_secrets_and_respects_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    client = LokiClient()
    fake_payload = {
        "data": {
            "result": [
                {
                    "stream": {"service": "billing"},
                    "values": [
                        ["100000000000", "Authorization: Bearer super_secret_token_123"],
                        ["101000000000", "password=my_db_pass failed"],
                        ["102000000000", "third line dropped by limit"],
                    ],
                }
            ]
        }
    }
    monkeypatch.setattr(client, "_get_json", lambda path, params=None: (fake_payload, None))
    res = client.query_window('{service="billing"}', start_ns=99_000_000_000, end_ns=105_000_000_000, limit=2)
    assert res["status"] == "ok"
    assert res["count"] == 2
    joined = "\n".join(entry["line"] for entry in res["logs"])
    assert "super_secret_token_123" not in joined
    assert "my_db_pass" not in joined


def test_loki_query_window_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "loki_url", "")
    client = LokiClient()
    assert client.query_window('{service="api"}', start_ns=1, end_ns=2) == {
        "status": "not_configured",
        "connector": "loki",
    }


def test_summarize_log_entries_parity_with_eval_rcaeval() -> None:
    pd = pytest.importorskip("pandas")
    from scripts.eval_rcaeval import NON_SERVICE_ENTITIES, logs_to_summary

    raw = [
        (100, "cart", "handled order 12345 from 10.0.0.1"),
        (101, "cart", "handled order 99999 from 10.0.0.2"),
        (102, "frontend", "served homepage 100"),
        (103, "frontend-external", "error ignored pseudo entity"),
        (105, "cart", "handled order 77777 from 10.0.0.3"),
        (106, "cart", "unexpected state for key 42"),
        (106, "frontend", "upstream timeout calling cart"),
    ]
    df = pd.DataFrame(raw, columns=["timestamp", "container_name", "message"])
    assert summarize_log_entries(raw, 105, exclude_entities=NON_SERVICE_ENTITIES) == logs_to_summary(df, 105)


class _FakeProm:
    def query(self, promql: str) -> dict[str, Any]:
        if promql == "up":
            return {"status": "ok", "series": [{"metric": {"job": "app"}, "value": [1000, "1"]}]}
        return {"status": "ok", "series": []}

    def query_range(self, promql: str, start: float, end: float, step: str | int = "15s") -> dict[str, Any]:
        if "shop_dependency_errors_total" in promql:
            return {
                "status": "ok",
                "series": [
                    {
                        "metric": {"service": "gateway"},
                        "values": [
                            (start + 0, 0.09),
                            (start + 15, 0.11),
                            (start + 30, 0.09),
                            (start + 45, 0.11),
                            (end - 60, 0.11),
                            (end - 30, 0.10),
                        ],
                    }
                ],
            }
        return {"status": "ok", "series": []}


class _FakeLoki:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int, int]] = []

    def query_window(self, logql: str, start_ns: int, end_ns: int, limit: int = 500) -> dict[str, Any]:
        self.calls.append((start_ns, end_ns, limit))
        split_sec = 1000 - 120
        start_sec = int(start_ns // 1_000_000_000)
        if start_sec < split_sec:
            return {
                "status": "ok",
                "logs": [
                    {"timestamp_ns": str((split_sec - 10 - i) * 1_000_000_000), "labels": {"service": "billing"}, "line": f"charged user {i}"}
                    for i in range(10)
                ],
            }
        return {
            "status": "ok",
            "logs": [
                {
                    "timestamp_ns": str((split_sec + i * 2) * 1_000_000_000),
                    "labels": {"service": "billing"},
                    "line": f"Authorization: Bearer topsecret_{i} unexpected null currency code {i}",
                }
                for i in range(25)
            ],
        }


def test_live_multimodal_resolves_silent_novel_template_bug(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "multimodal_live_logs_enabled", True)
    prom = _FakeProm()
    loki = _FakeLoki()
    telemetry = collect_live_multimodal_telemetry(
        prom,
        loki,
        before_minutes=2,
        during_minutes=2,
        now_ts=1000.0,
    )
    assert telemetry is not None
    assert len(loki.calls) == 2
    assert "service_metric_series" in telemetry
    assert "billing" in telemetry["service_log_anomalies"]
    loc = localize_from_telemetry(telemetry)
    assert loc.root_service == "billing"
    assert "log" in loc.reason
    assert "topsecret_" not in str(telemetry)


def test_live_multimodal_flag_off_skips_loki_completely(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "multimodal_live_logs_enabled", False)
    prom = _FakeProm()
    loki = _FakeLoki()
    telemetry = collect_live_multimodal_telemetry(
        prom,
        loki,
        before_minutes=2,
        during_minutes=2,
        now_ts=1000.0,
    )
    assert telemetry is not None
    assert loki.calls == []
    assert "service_log_anomalies" not in telemetry
