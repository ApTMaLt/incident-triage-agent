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


def test_traces_to_summary_extracts_self_time_and_call_graph() -> None:
    pd = pytest.importorskip("pandas")
    from scripts.eval_rcaeval import traces_to_summary

    df = pd.DataFrame(
        [
            {"spanID": "s1", "parentSpanID": "", "serviceName": "gateway", "startTimeMillis": 5000, "duration": 500, "statusCode": 0},
            {"spanID": "s2", "parentSpanID": "s1", "serviceName": "backend", "startTimeMillis": 5010, "duration": 420, "statusCode": 0},
            {"spanID": "s3", "parentSpanID": "", "serviceName": "gateway", "startTimeMillis": 15000, "duration": 1500, "statusCode": 0},
            {"spanID": "s4", "parentSpanID": "s3", "serviceName": "backend", "startTimeMillis": 15010, "duration": 1400, "statusCode": 2},
        ]
    )
    anomalies, graph = traces_to_summary(df, inject_time=10)
    assert graph == {"gateway": ["backend"]}
    assert anomalies["gateway"]["self_time_series"]["before"] == [80.0]
    assert anomalies["gateway"]["self_time_series"]["during"] == [100.0]
    assert anomalies["backend"]["self_time_series"]["during"] == [1400.0]
    assert anomalies["backend"]["error_series"]["during"] == [1.0]


def test_logs_to_summary_extracts_error_and_novel_template_series() -> None:
    pd = pytest.importorskip("pandas")
    from scripts.eval_rcaeval import logs_to_summary

    df = pd.DataFrame(
        [
            {"timestamp": 100, "container_name": "cart", "message": "handled order 12345 from 10.0.0.1"},
            {"timestamp": 101, "container_name": "cart", "message": "handled order 99999 from 10.0.0.2"},
            {"timestamp": 102, "container_name": "frontend", "message": "served homepage 100"},
            {"timestamp": 103, "container_name": "frontend-external", "message": "error ignored pseudo entity"},
            {"timestamp": 105, "container_name": "cart", "message": "handled order 77777 from 10.0.0.3"},
            {"timestamp": 106, "container_name": "cart", "message": "unexpected state for key 42"},
            {"timestamp": 106, "container_name": "frontend", "message": "upstream timeout calling cart"},
            {"timestamp": 107, "container_name": "cart", "message": "unexpected state for key 99"},
            {"timestamp": 107, "container_name": "frontend", "message": "error: gateway failed"},
        ]
    )
    summary = logs_to_summary(df, inject_time=105)
    assert "frontend-external" not in summary
    assert summary["cart"]["novel_template_series"]["before"] == [0, 0, 0, 0, 0]
    assert summary["cart"]["novel_template_series"]["during"] == [0, 1, 1]
    assert summary["frontend"]["error_rate_series"]["before"] == [0, 0, 0, 0, 0]
    assert summary["frontend"]["error_rate_series"]["during"] == [0, 1, 1]
    assert "error_rate_series" not in summary["cart"]


def test_eval_rcaeval_cli_defaults_preserve_wave4_behavior(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    import sys
    from pathlib import Path

    from scripts import eval_rcaeval

    captured: dict[str, object] = {}

    def _fake_evaluate(*args: object, **kwargs: object) -> tuple[list[dict[str, object]], list[str]]:
        captured.update(kwargs)
        return (
            [
                {
                    "case": "c1",
                    "fault": "cpu",
                    "root_cause_service": "s1",
                    "localizer_top1_hit": True,
                    "localizer_top3_hit": True,
                    "constant_top1_hit": True,
                    "zscore_top1_hit": True,
                    "zscore_top3_hit": True,
                    "relative_spike_top1_hit": True,
                    "relative_spike_top3_hit": True,
                }
            ],
            ["s1"],
        )

    assert isinstance(tmp_path, Path)
    fake_results = tmp_path / "rcaeval_results.json"
    monkeypatch.setattr(eval_rcaeval, "RESULTS_PATH", fake_results)
    monkeypatch.setattr(eval_rcaeval, "_evaluate", _fake_evaluate)
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval_rcaeval.py", "--dataset", "RE3-OB", "--with-logs", "--no-write-report"],
    )
    eval_rcaeval.main()
    assert captured["log_scoring"] == "poisson_wald"
    assert captured["fusion_mode"] == "additive"
    assert (tmp_path / "rcaeval_re3-ob_logs_results.json").exists()


