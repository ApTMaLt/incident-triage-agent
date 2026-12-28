"""Unit tests for the read-only RCAEval adapter (no localizer changes)."""

from __future__ import annotations

import pytest

from scripts.eval_rcaeval import (
    _parse_metric_column,
    _service_metric_map,
    case_to_telemetry_delta,
    wilson_ci_95,
)


def test_wilson_ci_95_bounds() -> None:
    low, high = wilson_ci_95(1, 25)
    assert 0.0 <= low < 1 / 25 < high <= 1.0
    assert wilson_ci_95(0, 0) == (0.0, 0.0)


def test_parse_metric_column_prefers_longest_suffix() -> None:
    assert _parse_metric_column("adservice_latency-90") == ("adservice", "latency-90")
    assert _parse_metric_column("adservice_latency-50") == ("adservice", "latency-50")
    assert _parse_metric_column("adservice_latency") == ("adservice", "latency")
    assert _parse_metric_column("frontend-external_error") == ("frontend-external", "error")
    assert _parse_metric_column("time") == (None, None)


def test_service_metric_map_excludes_pseudo_entities() -> None:
    class _FakeFrame:
        columns = ["time", "adservice_latency", "frontend-external_error", "main_cpu", "PassthroughCluster_load"]

    mapping = _service_metric_map(_FakeFrame())
    assert mapping == {"adservice": {"latency": "adservice_latency"}}


def test_case_to_telemetry_delta_maps_before_during_and_errors() -> None:
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(
        {
            "time": list(range(20)),
            "adservice_latency": [0.01] * 10 + [0.20] * 10,
            "adservice_error": [0.0] * 10 + [0.5] * 10,
            "frontend_latency": [0.10] * 10 + [0.30] * 10,
            "frontend-external_error": [0.0] * 10 + [9.0] * 10,
            "main_cpu": [1.0] * 10 + [99.0] * 10,
        }
    )
    telemetry = case_to_telemetry_delta(df, inject_time=10)
    assert telemetry["dep_avg_latency_ms"]["adservice"] == pytest.approx(200.0)
    assert telemetry["baseline_latency_ms"]["adservice"] == pytest.approx(10.0)
    assert telemetry["dep_errors_delta"]["adservice"] == pytest.approx(0.5)
    assert "frontend-external" not in telemetry["dep_errors_delta"]
    assert "main" not in telemetry["dep_avg_latency_ms"]
    assert telemetry["app_up"] == 1.0
