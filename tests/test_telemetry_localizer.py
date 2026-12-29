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


def test_localize_detects_zero_error_latency_only_root_cascade_in_any_direction() -> None:
    """Baseline-relative/p99 latency spikes with 0 errors at root win cascade_earliest_onset over downstream errors."""
    # Reversed direction: PostgreSQL shows only p99/baseline latency spike (0 errors), Nginx emits downstream errors.
    loc = localize_from_telemetry(
        {
            "app_up": 1.0,
            "probe_status": 504,
            "dep_errors_delta": {"nginx": 4.0},
            "dep_avg_latency_ms": {"postgresql": 450.0},
            "dep_p99_latency_ms": {"postgresql": 920.0},
            "baseline_latency_ms": {"postgresql": 20.0},
            "dep_onset_ts": {"postgresql": 200.0, "nginx": 202.5},
        }
    )
    assert loc.root_service == "postgresql"
    assert loc.reason == "cascade_earliest_onset"
    assert loc.top_candidates[:2] == ("postgresql", "nginx")

    # Non-cascade control: equal/no earlier onset does NOT falsely flip.
    non_cascade = localize_from_telemetry(
        {
            "app_up": 1.0,
            "probe_status": 500,
            "dep_errors_delta": {"postgresql": 3.0},
            "dep_avg_latency_ms": {"postgresql": 40.0},
            "dep_onset_ts": {"postgresql": 200.0},
        }
    )
    assert non_cascade.root_service == "postgresql"
    assert non_cascade.reason == "dep_errors_delta"


def test_localize_multi_metric_zscore_handles_resource_faults_and_returns_top3() -> None:
    """Generic 3-sigma z-score localizer catches CPU/mem/disk spikes even when proxy latency/errors appear."""
    loc = localize_from_telemetry(
        {
            "app_up": 1.0,
            "dep_errors_delta": {"frontend": 1.0},
            "service_metric_series": {
                "frontend": {"latency": {"before": [10.0, 11.0, 9.0, 10.5], "during": [11.2, 10.8, 11.0]}},
                "cartservice": {"cpu": {"before": [12.0, 12.2, 11.9, 12.1], "during": [88.0, 91.0, 89.5]}},
                "adservice": {"mem": {"before": [40.0, 41.0, 39.5, 40.5], "during": [52.0, 51.5, 52.5]}},
                "paymentservice": {"disk": {"before": [20.0, 20.0, 20.0], "during": [20.0, 20.0, 20.0]}},
            },
        }
    )
    assert loc.root_service == "cartservice"
    assert loc.reason == "metric_zscore_anomaly"
    assert loc.top_candidates[0] == "cartservice"
    assert "adservice" in loc.top_candidates
    assert "paymentservice" not in loc.top_candidates


def test_compute_metric_zscores_logsum_resists_single_zero_variance_blip() -> None:
    """A single std=0 counter blip must not outvote a root service with multiple genuine multi-sigma spikes."""
    loc = localize_from_telemetry(
        {
            "app_up": 1.0,
            "service_metric_series": {
                # Downstream victim: single tiny 0 -> 0.002 counter blip with zero baseline variance (z = 2000).
                "edge-proxy": {
                    "error": {"before": [0.0, 0.0, 0.0, 0.0], "during": [0.002, 0.002, 0.002]},
                },
                # True root: CPU, memory, and latency all spike sharply (> 30 sigma each).
                "worker-svc": {
                    "cpu": {"before": [10.0, 10.5, 9.5, 10.0], "during": [60.0, 62.0, 58.0]},
                    "mem": {"before": [100.0, 101.0, 99.0, 100.0], "during": [220.0, 225.0, 218.0]},
                    "latency": {"before": [20.0, 21.0, 19.0, 20.0], "during": [180.0, 190.0, 175.0]},
                },
            },
        }
    )
    assert loc.root_service == "worker-svc"
    assert loc.reason == "metric_zscore_anomaly"
    assert loc.top_candidates[:2] == ("worker-svc", "edge-proxy")
