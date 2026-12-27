"""Behavioral tests for RED/USE telemetry L1 root-service localization."""

from unittest.mock import MagicMock

import pytest

from src.agent.telemetry_localizer import (
    collect_live_prometheus_telemetry,
    localize_from_telemetry,
)


@pytest.mark.parametrize(
    ("telemetry", "expected_svc", "expected_reason"),
    [
        (
            {"app_up": 1.0, "probe_status": 500, "dep_errors_delta": {"postgresql": 1.0}, "dep_avg_latency_ms": {"postgresql": 35.0}},
            "postgresql",
            "dep_errors_delta",
        ),
        (
            {"app_up": 1.0, "probe_status": 504, "dep_errors_delta": {}, "dep_avg_latency_ms": {"redis": 2005.0, "postgresql": 25.0}},
            "redis",
            "dep_latency_spike",
        ),
        (
            {"app_up": 1.0, "probe_status": None, "dep_errors_delta": {}, "dep_avg_latency_ms": {}, "dep_inflight": {"postgresql": 1.0}},
            "postgresql",
            "dep_inflight",
        ),
        (
            {"app_up": 0.0, "probe_status": 504, "dep_errors_delta": {}, "dep_avg_latency_ms": {}},
            "app",
            "app_down",
        ),
        (
            {"app_up": 1.0, "probe_status": 413, "dep_errors_delta": {}, "dep_avg_latency_ms": {"postgresql": 20.0}},
            "nginx",
            "edge_http_error",
        ),
        (
            {"app_up": 1.0, "probe_status": 200, "dep_errors_delta": {}, "dep_avg_latency_ms": {"postgresql": 20.0}},
            None,
            "healthy_telemetry",
        ),
    ],
)
def test_localize_from_telemetry_selects_root_service_by_golden_signals(
    telemetry: dict,
    expected_svc: str | None,
    expected_reason: str,
) -> None:
    """RED/USE priority must pinpoint dependency errors, latency spikes, hung in-flight calls, down app, or edge 4xx."""
    loc = localize_from_telemetry(telemetry)
    assert loc.root_service == expected_svc
    assert loc.reason == expected_reason


def test_collect_live_prometheus_telemetry_parses_connector_series() -> None:
    """collect_live_prometheus_telemetry maps PrometheusClient.query() series format cleanly."""
    fake_prom = MagicMock()

    def fake_query(expr: str) -> dict:
        if expr == "up":
            return {"status": "ok", "series": [{"metric": {"job": "factory-app"}, "value": [1, "1"]}]}
        if "errors_total" in expr:
            return {"status": "ok", "series": [{"metric": {"dependency": "redis"}, "value": [1, "2"]}]}
        if "duration_seconds_sum" in expr:
            return {"status": "ok", "series": [{"metric": {"dependency": "redis"}, "value": [1, "4.2"]}]}
        if "duration_seconds_count" in expr:
            return {"status": "ok", "series": [{"metric": {"dependency": "redis"}, "value": [1, "2"]}]}
        return {"status": "ok", "series": []}

    fake_prom.query.side_effect = fake_query
    snap = collect_live_prometheus_telemetry(fake_prom, probe_status=500)
    assert snap is not None
    assert snap["dep_errors_delta"] == {"redis": 2.0}
    assert snap["dep_avg_latency_ms"] == {"redis": 2100.0}
    assert localize_from_telemetry(snap).root_service == "redis"


def test_localize_uses_custom_slo_threshold_and_baseline_ratio() -> None:
    """Custom slo_latency_threshold_ms triggers localization and formats baseline ratio evidence."""
    loc = localize_from_telemetry(
        {"app_up": 1.0, "probe_status": 504, "dep_errors_delta": {}, "dep_avg_latency_ms": {"redis": 650.0}},
        slo_latency_threshold_ms=500.0,
        baseline_latency_ms={"redis": 20.0},
    )
    assert loc.root_service == "redis"
    assert loc.reason == "dep_latency_spike"
    assert "baseline=20.0ms" in loc.evidence
    assert "32.5x" in loc.evidence


@pytest.mark.parametrize(
    ("telemetry", "expected_svc", "expected_reason"),
    [
        (
            {
                "app_up": 1.0,
                "nginx_up": 0.0,
                "probe_status": None,
                "dep_errors_delta": {},
            },
            "nginx",
            "edge_down",
        ),
        (
            {
                "app_up": 1.0,
                "probe_status": 500,
                "dep_errors_delta": {"redis": 1.0, "postgresql": 5.0},
                "dep_onset_ts": {"redis": 100.0, "postgresql": 103.5},
                "affected_services": ["order-svc", "billing-svc"],
            },
            "redis",
            "cascade_earliest_onset",
        ),
        (
            {
                "app_up": 1.0,
                "probe_status": 200,
                "dep_errors_delta": {},
                "dep_retries_delta": {"redis": 4.0},
                "affected_services": ["order-svc"],
            },
            "redis",
            "dep_retries_spike",
        ),
        (
            {
                "app_up": 1.0,
                "probe_status": 200,
                "dep_errors_delta": {},
                "dep_p99_latency_ms": {"postgresql": 1500.0},
                "affected_services": ["order-svc", "billing-svc"],
            },
            "postgresql",
            "dep_p99_latency_spike",
        ),
    ],
)
def test_localize_handles_stage2_multi_service_signals(
    telemetry: dict,
    expected_svc: str,
    expected_reason: str,
) -> None:
    """Localizer must handle edge_down, earliest-onset cascades, retry-masked 200s, and p99-only spikes."""
    loc = localize_from_telemetry(telemetry)
    assert loc.root_service == expected_svc
    assert loc.reason == expected_reason
