"""Tests for Stage 2: Loki alert enrichment, draft-to-promote exemplar lifecycle, and 2-tier anti-poisoning."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from src.api.dependencies import get_shared_vector_store
from src.api.main import app
from src.api.webhook_worker import enrich_alert_log_with_loki, is_dry_alert_log
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter, jev_arbiter
from src.jev.exemplar_memory import ExemplarMemory
from src.jev.features import EMBEDDING_DIM, RetrievalSignals


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=EMBEDDING_DIM).astype(np.float32)
    return vec / np.linalg.norm(vec)


def _low_lr_artifact() -> JevModelArtifact:
    return JevModelArtifact(
        version="test-low-lr",
        feature_dim=11,
        scaler_mean=[0.0] * 11,
        scaler_scale=[1.0] * 11,
        coef=[0.0] * 11,
        intercept=-5.0,
        platt_a=1.0,
        platt_b=0.0,
        tau_hi=0.95,
        tau_lo=0.01,
    )


def test_loki_enrichment_dry_vs_rich_and_logql_injection_guard(monkeypatch) -> None:
    monkeypatch.setattr(settings, "loki_url", "http://loki:3100")
    monkeypatch.setattr(settings, "loki_service_label", "service")
    monkeypatch.setattr(settings, "loki_alert_enrichment_enabled", True)

    calls: list[dict[str, object]] = []

    class _FakeLoki:
        def query_range(self, logql, limit=20, lookback_minutes=15):
            calls.append({"logql": logql, "limit": limit, "lookback_minutes": lookback_minutes})
            return {"status": "ok", "logs": [{"line": "ERROR: connection refused to postgres:5432"}]}

    # Dry alert gets enriched.
    assert is_dry_alert_log("HighErrorRate on billing-svc") is True
    enriched = enrich_alert_log_with_loki("HighErrorRate on billing-svc", "billing-svc", _FakeLoki())
    assert "[Loki error logs (±5m, billing-svc)]:" in enriched
    assert "ERROR: connection refused" in enriched
    assert calls and '{service="billing-svc"}' in str(calls[0]["logql"])
    assert calls[0]["lookback_minutes"] == 5 and calls[0]["limit"] == 15

    # Malicious LogQL injection in service name MUST be skipped.
    calls.clear()
    bad_svc = 'billing"} |= "secret'
    assert enrich_alert_log_with_loki("HighErrorRate", bad_svc, _FakeLoki()) == "HighErrorRate"
    assert calls == []

    # Rich alert with stacktrace skips Loki so error noise does not dilute dense_sim.
    rich = "ERROR: FATAL connection pool exhausted\n" + ("stack line detail\n" * 20)
    assert is_dry_alert_log(rich) is False
    assert enrich_alert_log_with_loki(rich, "billing-svc", _FakeLoki()) == rich
    assert calls == []


def test_two_tier_exemplar_trust_distinct_operators_demotion_and_defaults(tmp_path: Path, monkeypatch) -> None:
    assert settings.jev_exemplar_ttl_days == 90
    assert settings.jev_exemplar_min_approvals == 2

    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_sim_threshold", 0.90)
    monkeypatch.setattr(settings, "jev_exemplar_margin", 0.05)
    monkeypatch.setattr(settings, "jev_exemplar_min_approvals", 2)

    mem = ExemplarMemory(path=tmp_path / "mem.db")
    vec = _unit_vec(42)
    arbiter = SREJevArbiter(model_path=tmp_path / "model.json", exemplar_memory=mem)
    arbiter.swap_model(_low_lr_artifact())

    # 1st 👍 -> FAST_ASSIST (safe read-only only)
    mem.add(vec, runbook_source="pg_pool.md", label=1, service="postgresql", signature="pool", operator_id="alice")
    dec1 = arbiter.route(vec, RetrievalSignals(service_match=1.0), top_source="pg_pool.md", detected_service="postgresql")
    assert dec1.route == "FAST_ASSIST"
    assert dec1.reason == "exemplar_pending_second_approval"

    # Same operator clicking 👍 twice does NOT self-promote.
    mem.add(vec, runbook_source="pg_pool.md", label=1, service="postgresql", signature="pool", operator_id="alice")
    dec_same = arbiter.route(vec, RetrievalSignals(service_match=1.0), top_source="pg_pool.md", detected_service="postgresql")
    assert dec_same.route == "FAST_ASSIST"

    # 2nd 👍 from a DIFFERENT operator promotes to FAST_PATH.
    mem.add(vec, runbook_source="pg_pool.md", label=1, service="postgresql", signature="pool", operator_id="bob")
    dec2 = arbiter.route(vec, RetrievalSignals(service_match=1.0), top_source="pg_pool.md", detected_service="postgresql")
    assert dec2.route == "FAST_PATH"
    assert dec2.reason == "exemplar_memory_match"

    # Implicit 👎 (force_slow_path) demotes back to FAST_ASSIST.
    assert mem.demote_matching(vec, service="postgresql", sim_threshold=0.90) == 1
    dec_demoted = arbiter.route(vec, RetrievalSignals(service_match=1.0), top_source="pg_pool.md", detected_service="postgresql")
    assert dec_demoted.route == "FAST_ASSIST"

    # Explicit SRE-lead override promotes straight to FAST_PATH.
    mem.add(
        vec,
        runbook_source="pg_pool.md",
        label=1,
        service="postgresql",
        signature="pool",
        operator_id="lead",
        verified_for_fast_path=True,
    )
    dec_lead = arbiter.route(vec, RetrievalSignals(service_match=1.0), top_source="pg_pool.md", detected_service="postgresql")
    assert dec_lead.route == "FAST_PATH"


def test_cluster_quorum_promotes_shifted_repeats_across_operators(tmp_path: Path, monkeypatch) -> None:
    """Two distinct operators approving shifted repeats (sim=0.94, < 0.98) promote the cluster to FAST_PATH."""
    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_sim_threshold", 0.90)
    monkeypatch.setattr(settings, "jev_exemplar_margin", 0.05)
    monkeypatch.setattr(settings, "jev_exemplar_min_approvals", 2)

    mem = ExemplarMemory(path=tmp_path / "cluster.db")
    v1 = _unit_vec(101)
    orth = _unit_vec(102)
    orth = orth - float(np.dot(orth, v1)) * v1
    orth = orth / float(np.linalg.norm(orth))
    # Shifted repeat: cos(v1, v2) = 0.94 (>= 0.90, < 0.98 so it creates a separate row).
    v2 = 0.94 * v1 + float(np.sqrt(1.0 - 0.94**2)) * orth

    arbiter = SREJevArbiter(model_path=tmp_path / "model.json", exemplar_memory=mem)
    arbiter.swap_model(_low_lr_artifact())

    mem.add(v1, runbook_source="nginx_504.md", label=1, service="nginx", signature="checkout 504", operator_id="alice")
    dec1 = arbiter.route(v2, RetrievalSignals(service_match=1.0), top_source="nginx_504.md", detected_service="nginx")
    assert dec1.route == "FAST_ASSIST"

    mem.add(v2, runbook_source="nginx_504.md", label=1, service="nginx", signature="billing 504", operator_id="bob")
    assert len(mem) == 2
    dec2 = arbiter.route(v2, RetrievalSignals(service_match=1.0), top_source="nginx_504.md", detected_service="nginx")
    assert dec2.route == "FAST_PATH"
    assert dec2.reason == "exemplar_memory_match"

    # Generic container name "app" must still demote a matching "nginx" exemplar on force_slow_path.
    assert mem.demote_matching(v2, service="app", sim_threshold=0.90) >= 1
    dec_dem = arbiter.route(v2, RetrievalSignals(service_match=1.0), top_source="nginx_504.md", detected_service="nginx")
    assert dec_dem.route == "FAST_ASSIST"


def test_draft_feedback_defers_exemplar_until_promote(tmp_path: Path, monkeypatch) -> None:
    drafts_dir = tmp_path / "drafts"
    runbooks_dir = tmp_path / "runbooks"
    drafts_dir.mkdir()
    runbooks_dir.mkdir()

    monkeypatch.setattr(settings, "allow_unauthenticated", True)
    monkeypatch.setattr(settings, "api_key", "")
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(settings, "runbooks_drafts_dir", str(drafts_dir))
    monkeypatch.setattr(settings, "runbooks_dir", runbooks_dir)
    monkeypatch.setattr(settings, "jev_feedback_path", str(tmp_path / "fb.jsonl"))

    from src.rag.runbook_service import runbook_service

    monkeypatch.setattr(runbook_service, "runbooks_dir", runbooks_dir)

    vec = _unit_vec(99).tolist()

    class _FakeStore:
        def generate_embeddings(self, texts, is_query=False, batch_size=None):
            return [vec for _ in texts]

        def replace_source_documents(self, **_kw):
            return None

        def count_unique_runbooks(self):
            return 1

    mem = ExemplarMemory(path=tmp_path / "mem.db")
    monkeypatch.setattr(jev_arbiter, "_exemplar_memory", mem)
    app.dependency_overrides[get_shared_vector_store] = lambda: _FakeStore()
    try:
        from src.api.routes import feedback as fb_mod

        def _fake_synth(**_kw):
            p = drafts_dir / "auto_redis_new.md"
            p.write_text("# Title: Redis New\n\n## Symptoms\nTimeout.\n", encoding="utf-8")
            return p.name

        monkeypatch.setattr(
            fb_mod.runbook_synthesizer,
            "synthesize_and_index",
            _fake_synth,
        )
        with TestClient(app) as client:
            r1 = client.post(
                "/api/v1/feedback",
                json={
                    "cleaned_log": "ERROR: redis custom timeout on cache cluster",
                    "service_name": "redis",
                    "helpful": True,
                    "synthesize_runbook": True,
                },
            )
            assert r1.status_code == 201
            assert r1.json()["pending_promote"] is True
            # No ghost exemplar before promote!
            assert len(mem) == 0
            sidecar = drafts_dir / "auto_redis_new.md.pending_exemplar.json"
            assert sidecar.exists()
            assert "query_text" in json.loads(sidecar.read_text(encoding="utf-8"))

            # Promote indexes runbook AND registers exemplar atomically.
            r2 = client.post("/api/v1/runbooks/drafts/auto_redis_new.md/promote")
            assert r2.status_code == 201
            assert len(mem) == 1
            assert not sidecar.exists()
            assert not (drafts_dir / "auto_redis_new.md").exists()
    finally:
        app.dependency_overrides.clear()
        _ = SimpleNamespace  # keep clean
