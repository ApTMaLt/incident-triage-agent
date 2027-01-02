"""Unit and API tests for SRE-Jev cascade router, feedback API, runbook synthesis, and shadow swap."""

import time

import numpy as np
from fastapi.testclient import TestClient

from src.api.main import app
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import FEATURE_DIM, RetrievalSignals, build_feature_vector
from src.jev.trainer import SREJevTrainer
from src.mining.runbook_synthesizer import RunbookSynthesizer
from src.schemas.incident import ExecutionRoute, IncidentReport, SeverityLevel


def _make_confident_artifact() -> JevModelArtifact:
    coef = [0.0] * FEATURE_DIM
    coef[-6] = 100.0  # rrf_margin
    coef[-4] = 5.0  # bm25_hit
    return JevModelArtifact(
        version="v-test-1",
        coef=coef,
        intercept=0.0,
        platt_a=1.0,
        platt_b=0.0,
        feature_dim=FEATURE_DIM,
        metrics={"accuracy": 0.95},
    )


def test_arbiter_dual_gate_fast_and_slow_paths(tmp_path, monkeypatch):
    """High confidence + RRF/BM25 agreement selects FAST_PATH; disagreement or low confidence selects SLOW_PATH."""
    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_confidence_threshold", 0.85)
    monkeypatch.setattr(settings, "jev_min_rrf_margin", 0.004)
    arbiter = SREJevArbiter(model_path=tmp_path / "router.json")
    arbiter.swap_model(_make_confident_artifact())

    emb = np.zeros(384, dtype=np.float32)
    strong_signals = RetrievalSignals(top1_rrf=0.032, top2_rrf=0.015, rrf_margin=0.017, bm25_hit=1.0)
    fast_decision = arbiter.route(emb, strong_signals)
    assert fast_decision.route == "FAST_PATH"
    assert fast_decision.confidence >= 0.85

    disagree_signals = RetrievalSignals(top1_rrf=0.032, top2_rrf=0.030, rrf_margin=0.002, bm25_hit=0.0)
    slow_decision = arbiter.route(emb, disagree_signals)
    assert slow_decision.route == "SLOW_PATH"


def test_arbiter_timeout_and_disabled_fail_safe(tmp_path, monkeypatch):
    """Disabled router or SLA timeout safely falls back to SLOW_PATH."""
    arbiter = SREJevArbiter(model_path=tmp_path / "router.json")
    arbiter.swap_model(_make_confident_artifact())
    emb = np.zeros(384, dtype=np.float32)
    signals = RetrievalSignals(rrf_margin=0.05, bm25_hit=1.0)

    monkeypatch.setattr(settings, "jev_enabled", False)
    assert arbiter.route(emb, signals).reason == "jev_disabled"

    monkeypatch.setattr(settings, "jev_enabled", True)

    def _slow_score(_emb, _sig):
        time.sleep(0.25)
        raise RuntimeError("should timeout before returning")

    monkeypatch.setattr(arbiter, "_score_sync", _slow_score)
    decision = arbiter.route(emb, signals, timeout_seconds=0.03)
    assert decision.route == "SLOW_PATH"
    assert decision.reason == "timeout_failsafe"


def test_fast_path_report_builder_and_defaults():
    """IncidentReport defaults remain backward compatible; FAST_PATH report carries telemetry & safety checks."""
    default_report = IncidentReport(
        service_name="redis",
        error_signature="OOM",
        root_cause="maxmemory reached",
        severity=SeverityLevel.HIGH,
    )
    assert default_report.execution_route == ExecutionRoute.SLOW_REACT_PM
    assert default_report.jev_confidence == 0.0
    assert default_report.processing_time_sec == 0.0

    fast_report = SREJevArbiter.build_fast_path_report(
        service_name="postgresql",
        error_signature="PSQLException: pool exhausted",
        top_match={
            "title": "PostgreSQL Pool Exhaustion",
            "source_file": "postgresql_pool_exhaustion.md",
            "remediation_content": "1. Check activity\n```bash\ndf -h\nsystemctl restart pgbouncer\n```",
        },
        confidence=0.93,
        processing_time_sec=0.12,
    )
    assert fast_report.execution_route == ExecutionRoute.FAST_JEV
    assert fast_report.jev_confidence == 0.93
    assert len(fast_report.evaluated_commands) == 2


def test_v3_features_separate_mismatch_from_unknown_and_safety_net_blocks_mismatch(tmp_path, monkeypatch):
    """service_mismatch=1 blocks FAST_PATH even at high confidence, while service_unknown leaves mismatch=0."""
    from src.jev.features import V3_SCALAR_FEATURE_COUNT, extract_retrieval_signals
    from src.jev.trainer import clopper_pearson_upper_95, select_conformal_thresholds

    mismatch_sig = extract_retrieval_signals(
        "ConnectionError: refused",
        [{"source_file": "nginx_502_bad_gateway.md", "title": "Nginx 502", "rrf_score": 0.032, "bm25_rank": 1, "relevance_distance": 0.2}],
        detected_service="redis",
        telemetry_grounded=True,
    )
    assert mismatch_sig.service_match == 0.0
    assert mismatch_sig.service_mismatch == 1.0
    assert mismatch_sig.bm25_is_top1 == 1.0
    assert mismatch_sig.telemetry_grounded == 1.0
    assert len(mismatch_sig.as_list_v3()) == V3_SCALAR_FEATURE_COUNT

    unknown_sig = extract_retrieval_signals(
        "OOM command not allowed",
        [{"source_file": "redis_oom_maxmemory.md", "title": "Redis OOM", "rrf_score": 0.032, "bm25_rank": 1, "relevance_distance": 0.2}],
        detected_service=None,
    )
    assert unknown_sig.service_match == 0.0
    assert unknown_sig.service_mismatch == 0.0

    # Even a maximally confident v3 artifact MUST return SAFE_ABSTAIN on service_mismatch=1.
    monkeypatch.setattr(settings, "jev_enabled", True)
    arbiter = SREJevArbiter(model_path=tmp_path / "router_v3.json")
    arbiter.swap_model(
        JevModelArtifact(
            version="v3-test",
            coef=[0.0] * V3_SCALAR_FEATURE_COUNT,
            intercept=10.0,
            feature_dim=V3_SCALAR_FEATURE_COUNT,
            tau_hi=0.80,
            tau_lo=0.20,
            cal_fpr_upper_95=clopper_pearson_upper_95(0, 100),
        )
    )
    blocked = arbiter.route(np.zeros(0, dtype=np.float32), mismatch_sig)
    assert blocked.route == "SAFE_ABSTAIN"
    assert blocked.reason == "service_mismatch_blocked"

    allowed = arbiter.route(np.zeros(0, dtype=np.float32), unknown_sig)
    assert allowed.route == "FAST_PATH"

    tau_hi, tau_lo, upper = select_conformal_thresholds(
        cal_probs=np.array([0.1, 0.2, 0.7, 0.95, 0.99]),
        cal_labels=np.array([0, 0, 0, 1, 1]),
    )
    assert tau_hi >= 0.71 and tau_lo < tau_hi and 0.0 < upper < 1.0


def test_strip_transport_wrappers_cleans_generic_http_json_and_html():
    """Wrapper stripper removes HTTP timing, JSON envelope, HTML title, and timestamps without losing error text."""
    from src.agent.tools.log_parser import strip_transport_wrappers

    noisy = (
        'HTTP 500 (39.7 ms): {"ok":false,"error":"OutOfMemoryError: command not allowed"}\n'
        "HTTP 413 (23.3 ms): <html><head><title>413 Request Entity Too Large</title></head></html>\n"
        "2026-12-27 14:54:21,476 [worker-1] FATAL: sorry, too many clients already"
    )
    cleaned = strip_transport_wrappers(noisy)
    assert "OutOfMemoryError: command not allowed" in cleaned
    assert "413 Request Entity Too Large" in cleaned
    assert "FATAL: sorry, too many clients already" in cleaned
    assert "HTTP 500" not in cleaned
    assert "<html>" not in cleaned


def test_isolated_replay_retraining_improves_target_without_mutating_repo_weights(tmp_path):
    """Replay retraining on a temp copy lifts corrected positive scores and blocks service_mismatch regressions."""
    from src.jev.features import V3_SCALAR_FEATURE_COUNT
    from src.jev.trainer import SREJevTrainer, append_feedback_jsonl

    rng = np.random.default_rng(7)
    # 11-dim synthetic separation where feature 3 is dense_sim and feature 8 is service_mismatch.
    n_pos, n_neg = 25, 25
    x_pos = rng.normal(loc=0.7, scale=0.15, size=(n_pos, V3_SCALAR_FEATURE_COUNT)).astype(np.float32)
    x_pos[:, 8] = 0.0
    x_neg = rng.normal(loc=0.2, scale=0.15, size=(n_neg, V3_SCALAR_FEATURE_COUNT)).astype(np.float32)
    x_neg[:, 8] = 0.0
    # Add service_mismatch hard negatives with high dense_sim.
    x_mm = rng.normal(loc=0.8, scale=0.08, size=(10, V3_SCALAR_FEATURE_COUNT)).astype(np.float32)
    x_mm[:, 8] = 1.0

    x_train = np.vstack([x_pos, x_neg, x_mm])
    y_train = np.array([1] * n_pos + [0] * (n_neg + len(x_mm)), dtype=int)
    w_train = np.ones(len(y_train), dtype=np.float32)

    # Borderline missed positive added via sanitized feedback JSONL (temp path only).
    fb_file = tmp_path / "feedback_dataset.jsonl"
    append_feedback_jsonl(fb_file, {"cleaned_log": "pg pool exhausted", "service_name": "postgresql", "helpful": True, "sample_weight": 2.0})
    assert fb_file.exists()

    target = np.full((1, V3_SCALAR_FEATURE_COUNT), 0.45, dtype=np.float32)
    target[:, 8] = 0.0
    trainer = SREJevTrainer()
    tmp_model = tmp_path / "router_model.json"
    arbiter = SREJevArbiter(model_path=tmp_model)

    base = trainer.train_artifact(x_train, y_train, sample_weights=w_train, version="base")
    before_p = base.predict_proba(target[0])
    arbiter.swap_model(base)

    res = trainer.retrain_and_shadow_swap(
        arbiter=arbiter,
        train_features=np.vstack([x_train, target]),
        train_labels=np.concatenate([y_train, np.array([1])]),
        val_features=np.vstack([x_pos[:5], x_neg[:5], x_mm[:5]]),
        val_labels=np.array([1] * 5 + [0] * 10, dtype=int),
        sample_weights=np.concatenate([w_train, np.array([6.0], dtype=np.float32)]),
        threshold=0.90,
        service_mismatch_col=np.array([0] * 10 + [1] * 5, dtype=np.float32),
    )
    assert res.swapped is True
    assert arbiter.active_model is not None
    assert arbiter.active_model.predict_proba(target[0]) > before_p
    assert tmp_model.exists()


def test_shadow_swap_rejects_regression_and_accepts_good_candidate(tmp_path):
    """Atomic Shadow Swap rejects high fast_path_error_rate or accuracy drop, and swaps valid candidates."""
    rng = np.random.default_rng(42)
    pos = np.vstack([build_feature_vector(rng.normal(1.0, 0.2, 384), RetrievalSignals(rrf_margin=0.02, bm25_hit=1.0)) for _ in range(12)])
    neg = np.vstack([build_feature_vector(rng.normal(-1.0, 0.2, 384), RetrievalSignals(rrf_margin=0.0, bm25_hit=0.0)) for _ in range(12)])
    features = np.vstack([pos, neg])
    labels = np.array([1] * 12 + [0] * 12)

    arbiter = SREJevArbiter(model_path=tmp_path / "router.json")
    trainer = SREJevTrainer()

    # Inverted validation labels must fail fast_path_error_rate gate
    bad_val = trainer.retrain_and_shadow_swap(
        arbiter=arbiter,
        train_features=features,
        train_labels=labels,
        val_features=features,
        val_labels=1 - labels,
    )
    assert bad_val.swapped is False
    assert bad_val.reason == "fast_path_error_rate_exceeded"

    good = trainer.retrain_and_shadow_swap(
        arbiter=arbiter,
        train_features=features,
        train_labels=labels,
        val_features=features,
        val_labels=labels,
    )
    assert good.swapped is True
    assert arbiter.active_model is not None
    assert (tmp_path / "router.json").exists()


def test_feedback_endpoint_synthesis_and_status(tmp_path, monkeypatch):
    """POST /api/v1/feedback enforces API key, writes JSONL, and invokes RunbookSynthesizer."""
    feedback_file = tmp_path / "feedback.jsonl"
    monkeypatch.setattr(settings, "jev_feedback_path", str(feedback_file))
    monkeypatch.setattr(settings, "api_key", "jev-secret")

    synth_calls: list[str] = []

    def _fake_synth(self, service_name, error_signature, root_cause, remediation_steps, fix_commands, store=None):
        synth_calls.append(service_name)
        return "auto_kafka_deadbeef.md"

    monkeypatch.setattr(RunbookSynthesizer, "synthesize_and_index", _fake_synth)

    client = TestClient(app)
    assert client.post("/api/v1/feedback", json={"cleaned_log": "error log", "service_name": "kafka"}).status_code == 401

    resp = client.post(
        "/api/v1/feedback",
        headers={"X-API-Key": "jev-secret"},
        json={
            "cleaned_log": "Kafka rebalance timeout on consumer group",
            "service_name": "kafka",
            "error_signature": "PreparingRebalance timeout",
            "helpful": True,
            "fix_commands": ["sudo systemctl restart zookeeper"],
            "synthesize_runbook": True,
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["sample_weight"] == 2.0
    assert data["runbook_file"] == "auto_kafka_deadbeef.md"
    assert synth_calls == ["kafka"]
    assert feedback_file.exists()

    assert client.get("/api/v1/jev/status").status_code == 401
    status_resp = client.get("/api/v1/jev/status", headers={"X-API-Key": "jev-secret"})
    assert status_resp.status_code == 200
    assert status_resp.json()["feedback_count"] == 1


def test_jev_artifact_applies_zscore_scaler_and_ignores_yaml_fenced_blocks():
    """Scaled JevModelArtifact standardizes features and command extractor ignores YAML blocks."""
    artifact = JevModelArtifact(
        version="v-scaled-test",
        coef=[2.0, 0.0],
        intercept=0.0,
        scaler_mean=[10.0, 0.0],
        scaler_scale=[2.0, 1.0],
        feature_dim=2,
    )
    assert round(artifact.predict_proba(np.array([10.0, 0.0], dtype=np.float32)), 4) == 0.5
    assert artifact.predict_proba(np.array([12.0, 0.0], dtype=np.float32)) > 0.85

    remediation = "```yaml\nreplicas: 3\n```\n```bash\nkubectl get pods\n```"
    assert SREJevArbiter._extract_commands(remediation) == ["kubectl get pods"]
