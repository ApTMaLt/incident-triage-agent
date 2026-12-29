"""Hermetic tests for pure-stdlib log error-rate and novel-template anomaly scoring."""

from src.agent.log_localizer import (
    combine_multimodal_scores,
    compute_log_zscores,
    is_error_log_line,
    normalize_log_template,
)
from src.agent.telemetry_localizer import localize_from_telemetry


def test_normalize_log_template_masks_dynamic_tokens() -> None:
    """Dynamic UUIDs, IPs, hex IDs, quoted values, and numbers collapse to one template."""
    m1 = 'Req 550e8400-e29b-41d4-a716-446655440000 from 10.0.0.4:8080 id=0xdeadbeef user="alice" took 42.5 ms'
    m2 = 'Req 11111111-2222-3333-4444-555555555555 from 192.168.1.9:9000 id=0xcafebabe user="bob" took 199 ms'
    assert normalize_log_template(m1) == normalize_log_template(m2)
    assert is_error_log_line("Unhandled exception in handler") is True
    assert is_error_log_line("serving product page") is False


def test_novel_template_burst_detected_without_error_keywords() -> None:
    """A silent code bug emitting unseen templates spikes novel_template_series."""
    ranked = compute_log_zscores(
        {
            "worker": {
                "error_rate_series": {"before": [0.0, 0.0, 0.0, 0.0], "during": [0.0, 0.0, 0.0, 0.0]},
                "novel_template_series": {"before": [0.0, 0.0, 0.0, 0.0], "during": [5.0, 4.0, 6.0, 5.0]},
            },
            "healthy": {
                "novel_template_series": {"before": [0.0, 0.0, 0.0, 0.0], "during": [0.0, 0.0, 0.0, 0.0]},
            },
        }
    )
    assert ranked[0][0] == "worker"
    assert ranked[0][2] == "novel_template_series"
    assert all(svc != "healthy" for svc, _, _ in ranked)


def test_caller_error_flood_discounted_when_trace_graph_identifies_callee() -> None:
    """Entry proxy logging downstream failures is discounted when trace_graph points to anomalous callee."""
    combined = combine_multimodal_scores(
        metric_ranked=[("frontend", 6.0, "latency"), ("adservice", 4.0, "cpu")],
        trace_ranked=[("adservice", 5.0, "self_time_series")],
        log_ranked=[("frontend", 8.0, "error_rate_series"), ("adservice", 3.0, "novel_template_series")],
        trace_graph={"frontend": ["adservice"]},
        caller_discount=0.5,
    )
    # adservice: 4 + 5 + 3 = 12.0; frontend discounted: 0.5*6 + 0 + 0.5*8 = 7.0
    assert combined[0][0] == "adservice"
    assert combined[1][0] == "frontend"


def test_localize_from_telemetry_handles_empty_or_malformed_logs_cleanly() -> None:
    """Missing/malformed service_log_anomalies leaves metrics-only output unchanged."""
    base = {
        "app_up": 1.0,
        "service_metric_series": {
            "svc-a": {"cpu": {"before": [10.0, 10.5, 9.5], "during": [80.0, 82.0, 79.0]}},
        },
    }
    plain = localize_from_telemetry(base)
    with_empty = localize_from_telemetry({**base, "service_log_anomalies": {}})
    assert with_empty == plain
    assert compute_log_zscores(None) == []  # type: ignore[arg-type]


def test_normalize_log_template_masks_attached_numbers_and_long_decimals() -> None:
    """Currency/unit-attached numbers and 8+ digit pure decimals collapse identically."""
    m1 = "Amount: USD247.820000000 ref=1234567890 trace=a1b2c3d4e5f6"
    m2 = "Amount: USD991.1234 ref=99 trace=00ff11ee22dd"
    assert normalize_log_template(m1) == normalize_log_template(m2)
    assert "<hex>" not in normalize_log_template("val=820000000")


def test_calibrated_log_scoring_rejects_isolated_zero_baseline_noise() -> None:
    """One or two stray lines on a zero baseline are ignored by poisson_wald and unit_floor."""
    sparse = {
        "mongo": {
            "novel_template_series": {"before": [0] * 100, "during": [0] * 99 + [1]},
        },
        "noisy": {
            "novel_template_series": {"before": [0] * 100, "during": [0] * 98 + [1, 1]},
        },
    }
    assert compute_log_zscores(sparse, log_scoring="poisson_wald") == []
    assert compute_log_zscores(sparse, log_scoring="unit_floor") == []
    # Legacy 1e-6 floor falsely inflated 1 line into a strong anomaly.
    assert len(compute_log_zscores(sparse, log_scoring="legacy")) == 2


def test_poisson_wald_orders_sustained_bursts_above_minor_noise() -> None:
    """Sustained novel-template floods rank strictly higher than small bursts."""
    bursts = {
        "mild": {"novel_template_series": {"before": [0] * 100, "during": [0] * 80 + [1] * 20}},
        "severe": {"novel_template_series": {"before": [0] * 100, "during": [2] * 100}},
    }
    ranked = compute_log_zscores(bursts, log_scoring="poisson_wald")
    assert [svc for svc, _, _ in ranked] == ["severe", "mild"]
    assert ranked[0][1] > ranked[1][1]


def test_confidence_gated_fusion_preserves_clear_primary_winner() -> None:
    """Wide metric+trace margin resists sparse/noisy leaf-service log anomalies."""
    combined = combine_multimodal_scores(
        metric_ranked=[("compute-svc", 11.6, "latency-50"), ("edge", 3.0, "latency-50")],
        trace_ranked=[],
        log_ranked=[("leaf-logger", 12.6, "novel_template_series")],
        fusion_mode="confidence_gated",
    )
    assert combined[0][0] == "compute-svc"
    assert all(svc != "leaf-logger" for svc, _, _ in combined)
    # Weak primary margin engages logs cleanly.
    ambiguous = combine_multimodal_scores(
        metric_ranked=[("caller", 6.0, "error"), ("callee", 4.5, "latency")],
        trace_ranked=[],
        log_ranked=[("callee", 5.0, "novel_template_series")],
        fusion_mode="confidence_gated",
    )
    assert ambiguous[0][0] == "callee"

