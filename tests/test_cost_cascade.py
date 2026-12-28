"""Unit tests for Phase 6 Cost-Cascade evaluation helpers."""

from __future__ import annotations

import pytest

from scripts.eval_cost_cascade import (
    _detect_cascade,
    _extract_config_drift,
    _norm_svc,
    _score_l2_cause,
    _score_l3,
    _simulate_cost_cascade,
    _summarize_rows,
)


def _episode(
    episode_id: str,
    *,
    root_service: str = "postgresql",
    config_drift: dict | None = None,
    probe_drift: dict | None = None,
    onset: dict | None = None,
    errors: dict | None = None,
    runbook_hint: str | None = None,
) -> dict:
    return {
        "episode_id": episode_id,
        "fault_type": episode_id,
        "root_service": root_service,
        "config_drift": config_drift or {},
        "readonly_probe": {"facts": {"config_drift": probe_drift or {}}},
        "telemetry_delta": {
            "dep_onset_ts": onset or {},
            "dep_errors_delta": errors or {},
        },
        "runbook_hint": runbook_hint,
    }


def test_norm_svc_aliases() -> None:
    assert _norm_svc("postgres") == "postgresql"
    assert _norm_svc("PG") == "postgresql"
    assert _norm_svc(" Redis ") == "redis"
    assert _norm_svc(None) == "unknown"


def test_extract_config_drift_merges_top_level_and_probe_facts() -> None:
    ep = _episode(
        "e1",
        config_drift={"lock_timeout": {"baseline": None, "current": "50"}},
        probe_drift={"maxclients": {"baseline": "10000", "current": "5"}},
    )
    drift = _extract_config_drift(ep)
    assert set(drift) == {"lock_timeout", "maxclients"}
    assert drift["lock_timeout"]["current"] == "50"
    assert drift["maxclients"]["baseline"] == "10000"


def test_detect_cascade_uses_earliest_onset_vs_downstream_errors() -> None:
    ep = _episode(
        "cascade",
        root_service="redis",
        onset={"redis": 100.0, "postgresql": 105.0},
        errors={"postgresql": 2.0},
    )
    cascade = _detect_cascade(ep)
    assert cascade is not None
    assert cascade["root"] == "redis"
    assert cascade["downstream"] == ["postgresql"]

    no_onset = _episode("single", onset={}, errors={"postgresql": 1.0})
    assert _detect_cascade(no_onset) is None

    root_errors = _episode(
        "root_errors",
        onset={"redis": 100.0, "postgresql": 105.0},
        errors={"redis": 1.0},
    )
    assert _detect_cascade(root_errors) is None


def test_score_l2_cause_config_drift_and_cascade() -> None:
    drift_ep = _episode(
        "drift",
        config_drift={"lock_timeout": {"baseline": None, "current": "50"}},
    )
    assert _score_l2_cause(drift_ep, "Config drift detected: lock_timeout None -> 50")["hit"] is True
    assert _score_l2_cause(drift_ep, "PostgreSQL lock timeout")["hit"] is False

    cascade_ep = _episode(
        "cascade",
        root_service="redis",
        onset={"redis": 100.0, "postgresql": 105.0},
        errors={"postgresql": 2.0},
    )
    hit = _score_l2_cause(cascade_ep, "Cascade root redis (earliest onset) -> downstream postgresql errors")
    assert hit["kind"] == "cascade"
    assert hit["hit"] is True
    miss = _score_l2_cause(cascade_ep, "PostgreSQL connection pool exhausted")
    assert miss["hit"] is False

    plain = _episode("plain")
    assert _score_l2_cause(plain, "anything")["applicable"] is False


def test_score_l3_covered_hit_and_uncovered_abstain() -> None:
    covered = _episode("covered", runbook_hint="redis_wrongtype_operation")
    assert _score_l3(covered, True, "redis_wrongtype_operation.md")["correct"] is True
    assert _score_l3(covered, True, "other.md")["correct"] is False
    assert _score_l3(covered, False, "")["correct"] is False

    uncovered = _episode("uncovered", runbook_hint=None)
    assert _score_l3(uncovered, False, "abstain")["correct"] is True
    assert _score_l3(uncovered, True, "nginx_504_gateway_timeout.md")["correct"] is False


def test_summarize_rows_counts_and_costs() -> None:
    rows = [
        {
            "status": "ok",
            "l1_hit": True,
            "l1_raw_hit": True,
            "l2_applicable": True,
            "l2_kind": "config_drift",
            "l2_hit": True,
            "l3_covered": True,
            "l3_hit": True,
            "l3_abstain": False,
            "l3_correct": True,
            "latency_s": 1.0,
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "estimated_cost_usd": 0.0001,
            "llm_calls": 1,
        },
        {
            "status": "ok",
            "l1_hit": False,
            "l1_raw_hit": False,
            "l2_applicable": True,
            "l2_kind": "cascade",
            "l2_hit": False,
            "l3_covered": False,
            "l3_hit": False,
            "l3_abstain": True,
            "l3_correct": True,
            "latency_s": 3.0,
            "prompt_tokens": 200,
            "completion_tokens": 100,
            "total_tokens": 300,
            "estimated_cost_usd": 0.0002,
            "llm_calls": 2,
        },
        {"status": "error"},
    ]
    summary = _summarize_rows(rows)
    assert summary["completed"] == 2
    assert summary["errors"] == 1
    assert summary["l1_hits"] == 1
    assert summary["l2_hits"] == 1
    assert summary["l2_config_drift_hits"] == 1
    assert summary["l2_cascade_hits"] == 0
    assert summary["l3_covered_hits"] == 1
    assert summary["l3_uncovered_abstains"] == 1
    assert summary["l3_overall_correct"] == 2
    assert summary["mean_latency_s"] == 2.0
    assert summary["total_tokens"] == 450
    assert summary["total_cost_usd"] == 0.0003
    assert summary["llm_calls"] == 3


def test_simulate_cost_cascade_separates_runbook_rule_and_jev() -> None:
    episodes = [
        _episode("e_runbook", runbook_hint="redis_wrongtype_operation"),
        _episode("e_drift", config_drift={"maxclients": {"baseline": "10000", "current": "5"}}),
        _episode(
            "e_cascade",
            root_service="redis",
            onset={"redis": 100.0, "postgresql": 105.0},
            errors={"postgresql": 2.0},
        ),
        _episode("e_abstain"),
    ]
    mode_results = {
        "deterministic": {"status": "ok", "rows": [], "model": None},
        "single_turn": {
            "status": "ok",
            "model": "deepseek-v4.1-flash",
            "rows": [
                {"episode_id": "e_runbook", "status": "ok", "estimated_cost_usd": 0.001},
                {"episode_id": "e_drift", "status": "ok", "estimated_cost_usd": 0.002},
                {"episode_id": "e_cascade", "status": "ok", "estimated_cost_usd": 0.003},
                {"episode_id": "e_abstain", "status": "ok", "estimated_cost_usd": 0.004},
            ],
        },
    }
    jev_routes = {
        "e_runbook": {"route": "FAST_PATH"},
        "e_drift": {"route": "SAFE_ABSTAIN"},
        "e_cascade": {"route": "SLOW_PATH"},
        "e_abstain": {"route": "SLOW_PATH"},
    }
    sim = _simulate_cost_cascade(episodes, mode_results, jev_routes)
    assert sim["total_alerts"] == 100
    assert sim["total_repeats"] == 96
    assert sim["class_counts"] == {
        "e_abstain": 25,
        "e_cascade": 25,
        "e_drift": 25,
        "e_runbook": 25,
    }
    assert sim["conservative_local_repeats"] == 48  # runbook 24 + config_drift 24
    assert sim["inclusive_local_repeats"] == 72  # + cascade 24
    assert sim["modes"]["deterministic"]["status"] == "N/A"

    mode_sim = sim["modes"]["single_turn"]
    assert mode_sim["status"] == "ok"
    # Always Teacher: 25 * (0.001 + 0.002 + 0.003 + 0.004) = 0.25
    assert mode_sim["always_teacher_cost_usd"] == pytest.approx(0.25)
    # Conservative: first incident of each class + cascade repeats + abstain repeats
    assert mode_sim["cascade_conservative_cost_usd"] == pytest.approx(0.01 + 24 * 0.003 + 24 * 0.004)
    # Inclusive: first incident of each class + abstain repeats (abstain is not a local closure)
    assert mode_sim["cascade_inclusive_cost_usd"] == pytest.approx(0.01 + 24 * 0.004)
    assert mode_sim["cost_deflection_rate_conservative_pct"] == 50.0
    assert mode_sim["cost_deflection_rate_inclusive_pct"] == 75.0
    contributions = mode_sim["contributions"]
    assert contributions["runbook_repeats"] == 24
    assert contributions["config_drift_rule_repeats"] == 24
    assert contributions["cascade_rule_repeats"] == 24
    assert contributions["jev_fast_path_repeats"] == 24
    assert contributions["runbook_savings_usd"] == pytest.approx(24 * 0.001)
    assert contributions["config_drift_rule_savings_usd"] == pytest.approx(24 * 0.002)
    assert contributions["cascade_rule_savings_usd"] == pytest.approx(24 * 0.003)
    assert contributions["jev_fast_path_savings_usd"] == pytest.approx(24 * 0.001)
