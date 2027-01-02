"""Tests for optional single-pair Stage-1.5 gray-zone cross-encoder verifier."""

import json
import time
from types import SimpleNamespace

from src.agent.fast_path import run_fast_path
from src.core.config import Settings
from src.jev.arbiter import RouteDecision
from src.jev.stage15_verifier import Stage15Verifier


def test_stage15_defaults_disabled():
    fresh = Settings(_env_file=None)
    assert fresh.jev_stage15_enabled is False
    assert fresh.jev_stage15_model == "jinaai/jina-reranker-v2-base-multilingual"
    assert fresh.jev_stage15_min_p == 0.30
    assert fresh.jev_stage15_fast_threshold == 0.85
    assert fresh.jev_stage15_abstain_threshold == 0.15
    assert fresh.jev_stage15_timeout_seconds == 0.8


def test_stage15_verifier_single_pair_promote_reject_and_timeout():
    seen_batch_sizes: list[int] = []

    def _high_scorer(_q, docs):
        seen_batch_sizes.append(len(docs))
        # Raw logit 2.5 -> sigmoid(2.5) ~= 0.9241 >= 0.85 -> FAST_PATH
        return [2.5]

    verifier = Stage15Verifier()
    try:
        v_hi = verifier.verify_pair(
            "lock timeout",
            {"title": "PG Lock", "matched_content": "55P03 lock_timeout"},
            reranker=SimpleNamespace(_get_scores=_high_scorer),
            fast_threshold=0.85,
            abstain_threshold=0.15,
            timeout_seconds=0.5,
        )
        assert v_hi is not None and v_hi.verdict == "FAST_PATH"
        assert 0.90 < v_hi.score < 0.95
        assert seen_batch_sizes == [1]

        # Raw logit 0.5 -> sigmoid(0.5) ~= 0.6225 -> PASS_THROUGH (NOT falsely promoted!)
        v_mid = verifier.verify_pair(
            "borderline",
            {"title": "PG Lock", "matched_content": "55P03 lock_timeout"},
            reranker=SimpleNamespace(_get_scores=lambda _q, _d: [0.5]),
            fast_threshold=0.85,
            abstain_threshold=0.15,
            timeout_seconds=0.5,
        )
        assert v_mid is not None and v_mid.verdict == "PASS_THROUGH"
        assert 0.60 < v_mid.score < 0.65

        # Raw logit -2.5 -> sigmoid(-2.5) ~= 0.0759 <= 0.15 -> SAFE_ABSTAIN
        v_lo = verifier.verify_pair(
            "unrelated question",
            {"title": "PG Lock", "matched_content": "55P03 lock_timeout"},
            reranker=SimpleNamespace(_get_scores=lambda _q, _d: [-2.5]),
            fast_threshold=0.85,
            abstain_threshold=0.15,
            timeout_seconds=0.5,
        )
        assert v_lo is not None and v_lo.verdict == "SAFE_ABSTAIN"

        def _slow(_q, _d):
            time.sleep(0.4)
            return [0.95]

        v_to = verifier.verify_pair(
            "slow",
            {"title": "PG Lock", "matched_content": "55P03"},
            reranker=SimpleNamespace(_get_scores=_slow),
            timeout_seconds=0.05,
        )
        assert v_to is None

        def _boom(_q, _d):
            raise RuntimeError("boom")

        assert (
            verifier.verify_pair(
                "err",
                {"title": "PG Lock", "matched_content": "55P03"},
                reranker=SimpleNamespace(_get_scores=_boom),
                timeout_seconds=0.5,
            )
            is None
        )
    finally:
        verifier.close()


def _run_fp_with_s15(tmp_path, *, confidence: float, s15_enabled: bool, scorer_score: float, drift: dict | None = None, shadow_mode: bool = False):
    called = {"count": 0}
    log_path = tmp_path / "shadow_s15.jsonl"

    class _Arb:
        active_model = SimpleNamespace(version="v10-t", feature_dim=11, pair_mode=None, requires_reranker=False, tau_hi=0.73)
        exemplar_memory = None

        @staticmethod
        def route(*_args, **_kwargs):
            return RouteDecision(route="SLOW_PATH", confidence=confidence, reason="low_confidence", agreement_passed=True)

        @staticmethod
        def build_fast_path_report(**kwargs):
            return SimpleNamespace(execution_route="FAST_JEV", service_name=kwargs["service_name"])

    def _scorer(_q, docs):
        called["count"] += 1
        assert len(docs) == 1
        return [scorer_score]

    settings_obj = SimpleNamespace(
        jev_enabled=True,
        jev_exemplar_enabled=False,
        jev_shadow_mode=shadow_mode,
        jev_shadow_log_path=str(log_path),
        jev_audit_sample_rate=1.0,
        jev_stage15_enabled=s15_enabled,
        jev_stage15_min_p=0.30,
        jev_stage15_fast_threshold=0.85,
        jev_stage15_abstain_threshold=0.15,
        jev_stage15_timeout_seconds=0.5,
        jev_fingerprint_policy="off",
        jev_probe_policy="allow_unavailable",
        jev_probe_missing_policy="allow",
    )
    verifier = Stage15Verifier(reranker=SimpleNamespace(_get_scores=_scorer))
    try:
        report, _c, _m, route = run_fast_path(
            _Arb(),
            "ERROR 55P03 lock_timeout",
            "postgresql",
            0.0,
            search_fn=lambda **_kw: {
                "matches": [
                    {
                        "source_file": "postgresql_lock.md",
                        "title": "PG Lock",
                        "runbook_content": "55P03",
                        "rrf_score": 0.03,
                        "bm25_rank": 1,
                        "relevance_distance": 0.2,
                    }
                ]
            },
            health_fn=lambda _s: {"status": "HEALTHY", "host": "127.0.0.1", "port": 5432},
            reranker=None,
            settings_obj=settings_obj,
            telemetry_grounded=True,
            probe_facts={"config_drift": drift} if drift else None,
            s15_verifier=verifier,
        )
        return report, route, called["count"], log_path
    finally:
        verifier.close()


def test_fast_path_stage15_gating_and_audit_fields(tmp_path):
    # Gray zone promote (raw logit 2.4 -> sigmoid ~= 0.9168 >= 0.85) + audit fields logged.
    rep, route, calls, log_path = _run_fp_with_s15(tmp_path, confidence=0.58, s15_enabled=True, scorer_score=2.4)
    assert route == "FAST_PATH" and rep is not None and calls == 1
    row = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert 0.91 < row["stage15_score"] < 0.93
    assert "stage15_latency_ms" in row

    # Gray zone reject (raw logit -3.0 -> sigmoid ~= 0.0474 <= 0.15) -> SAFE_ABSTAIN.
    rep2, route2, calls2, _ = _run_fp_with_s15(tmp_path, confidence=0.58, s15_enabled=True, scorer_score=-3.0)
    assert rep2 is None and route2 == "SAFE_ABSTAIN" and calls2 == 1

    # Outside gray zone (< 0.30) -> skipped.
    _, route3, calls3, _ = _run_fp_with_s15(tmp_path, confidence=0.10, s15_enabled=True, scorer_score=5.0)
    assert route3 == "SLOW_PATH" and calls3 == 0

    # Hard guard (unmatched config drift) -> skipped.
    _, _, calls4, _ = _run_fp_with_s15(tmp_path, confidence=0.58, s15_enabled=True, scorer_score=5.0, drift={"unmatched_param": "1"})
    assert calls4 == 0

    # Disabled -> skipped.
    _, _, calls5, _ = _run_fp_with_s15(tmp_path, confidence=0.58, s15_enabled=False, scorer_score=5.0)
    assert calls5 == 0
