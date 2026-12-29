"""Hermetic unit tests for pure-stdlib distributed trace self-time and call-graph causal scoring."""

from src.agent.telemetry_localizer import localize_from_telemetry
from src.agent.trace_localizer import (
    combine_metric_and_trace_scores,
    compute_span_self_times,
    compute_trace_zscores,
    merge_intervals,
)


def test_merge_intervals_handles_parallel_overlapping_children() -> None:
    """Overlapping parallel child spans merge so caller self-time is not double-subtracted."""
    assert merge_intervals([(10, 50), (30, 80), (100, 120)]) == [(10.0, 80.0), (100.0, 120.0)]
    assert merge_intervals([]) == []


def test_compute_span_self_times_isolates_slow_callee_and_builds_graph() -> None:
    """Caller inclusive duration is inflated by callee B; self-time isolates B as culprit."""
    spans = [
        {
            "spanID": "s_a",
            "parentSpanID": "",
            "serviceName": "frontend",
            "startTime": 1000.0,
            "duration": 500.0,
        },
        {
            "spanID": "s_b",
            "parentSpanID": "s_a",
            "serviceName": "payment",
            "startTime": 1050.0,
            "duration": 420.0,
        },
        # Parallel overlapping child in same parent must not yield negative self-time.
        {
            "spanID": "s_c",
            "parentSpanID": "s_a",
            "serviceName": "cache",
            "startTime": 1060.0,
            "duration": 100.0,
        },
    ]
    enriched, graph = compute_span_self_times(spans)
    by_svc = {s["serviceName"]: s["self_time"] for s in enriched}
    assert by_svc["frontend"] == 80.0
    assert by_svc["payment"] == 420.0
    assert by_svc["cache"] == 100.0
    assert graph["frontend"] == {"payment", "cache"}


def test_compute_span_self_times_handles_cycles_and_orphans_safely() -> None:
    """Cyclic parent links and missing parents never crash or loop indefinitely."""
    spans = [
        {"spanID": "a", "parentSpanID": "b", "serviceName": "svc-a", "startTime": 0.0, "duration": 100.0},
        {"spanID": "b", "parentSpanID": "a", "serviceName": "svc-b", "startTime": 10.0, "duration": 90.0},
        {"spanID": "orphan", "parentSpanID": "missing", "serviceName": "svc-c", "startTime": 0.0, "duration": 50.0},
        {"spanID": "bad_dur", "parentSpanID": "", "serviceName": "svc-d", "startTime": 0.0, "duration": "oops"},
    ]
    enriched, graph = compute_span_self_times(spans)
    assert len(enriched) == 4
    assert graph == {"svc-a": {"svc-b"}, "svc-b": {"svc-a"}}
    combined = combine_metric_and_trace_scores(
        [("svc-a", 5.0, "latency"), ("svc-b", 4.0, "latency")],
        [("svc-b", 4.5, "self_time_series")],
        graph,
    )
    assert combined[0][0] == "svc-b"


def test_localize_prefers_slow_callee_and_falls_back_cleanly_without_traces() -> None:
    """Trace self-time picks callee B over inflated caller A; empty traces preserve metric-only result."""
    metric_series = {
        "service-a": {"latency": {"before": [10.0, 10.5, 9.5], "during": [45.0, 46.0, 44.0]}},
        "service-b": {"latency": {"before": [10.0, 10.5, 9.5], "during": [40.0, 41.0, 39.0]}},
    }
    # Metrics-only picks service-a (slightly larger raw latency jump).
    metrics_only = localize_from_telemetry({"app_up": 1.0, "service_metric_series": metric_series})
    assert metrics_only.root_service == "service-a"
    assert metrics_only.reason == "metric_zscore_anomaly"

    # Empty/malformed trace inputs fall back identically to metrics-only.
    fallback = localize_from_telemetry(
        {"app_up": 1.0, "service_metric_series": metric_series, "service_trace_anomalies": {}}
    )
    assert fallback.root_service == "service-a"
    assert fallback.reason == "metric_zscore_anomaly"

    # With trace self-time pinning service-b, causal discounting elevates service-b to Top-1.
    with_traces = localize_from_telemetry(
        {
            "app_up": 1.0,
            "service_metric_series": metric_series,
            "service_trace_anomalies": {
                "service-a": {"self_time_series": {"before": [5.0, 5.1, 4.9], "during": [5.2, 5.0, 5.1]}},
                "service-b": {"self_time_series": {"before": [5.0, 5.2, 4.8], "during": [38.0, 40.0, 39.0]}},
            },
            "trace_graph": {"service-a": ["service-b"]},
        }
    )
    assert with_traces.root_service == "service-b"
    assert with_traces.reason == "multimodal_trace_metric_anomaly"
    assert with_traces.top_candidates[:2] == ("service-b", "service-a")
    assert compute_trace_zscores(None) == []  # type: ignore[arg-type]
