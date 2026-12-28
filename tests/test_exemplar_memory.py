"""Behavioral tests for SRE-Jev v4 non-parametric Exemplar Memory and feedback integration."""

import numpy as np
from fastapi.testclient import TestClient

from src.api.dependencies import get_shared_vector_store
from src.api.main import app
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.exemplar_memory import ExemplarMemory
from src.jev.features import EMBEDDING_DIM, V3_SCALAR_FEATURE_COUNT, RetrievalSignals


def _unit_vec(seed: int, noise: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(size=EMBEDDING_DIM).astype(np.float32)
    base /= float(np.linalg.norm(base))
    if noise > 0:
        jitter = rng.normal(size=EMBEDDING_DIM).astype(np.float32) * noise
        base = base + jitter
        base /= float(np.linalg.norm(base))
    return base


def _low_lr_artifact() -> JevModelArtifact:
    # Conservative global LR that alone always returns SLOW_PATH (confidence ~0.50).
    return JevModelArtifact(
        version="v3-low-test",
        coef=[0.0] * V3_SCALAR_FEATURE_COUNT,
        intercept=0.0,
        feature_dim=V3_SCALAR_FEATURE_COUNT,
        tau_hi=0.99,
        tau_lo=0.10,
    )


def test_exemplar_memory_one_shot_fast_path_and_atomic_reload(tmp_path, monkeypatch):
    """Adding a single positive exemplar immediately enables FAST_PATH and survives atomic JSON reload."""
    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_sim_threshold", 0.80)
    monkeypatch.setattr(settings, "jev_exemplar_margin", 0.05)

    mem_path = tmp_path / "exemplar_memory.json"
    mem = ExemplarMemory(path=mem_path)
    pos_vec = _unit_vec(1)
    assert mem.add(pos_vec, runbook_source="pg_lock_timeout.md", label=1, service="postgresql", signature="token=secret123") is not None
    assert mem_path.exists()

    reloaded = ExemplarMemory(path=mem_path)
    assert len(reloaded) == 1
    # Secrets must be redacted on save.
    raw_text = mem_path.read_text(encoding="utf-8")
    assert "secret123" not in raw_text

    arbiter = SREJevArbiter(model_path=tmp_path / "model.json", exemplar_memory=reloaded)
    arbiter.swap_model(_low_lr_artifact())

    signals = RetrievalSignals(service_match=1.0, service_mismatch=0.0, bm25_hit=1.0)
    decision = arbiter.route(pos_vec, signals, top_source="pg_lock_timeout.md", detected_service="postgresql")
    assert decision.route == "FAST_PATH"
    assert decision.reason == "exemplar_memory_match"

    # Mismatched runbook source must NOT trigger FAST_PATH from exemplar memory.
    wrong_rb = arbiter.route(pos_vec, signals, top_source="pg_pool_exhaustion.md", detected_service="postgresql")
    assert wrong_rb.route == "SLOW_PATH"


def test_exemplar_memory_respects_service_mismatch_and_negative_exemplars(tmp_path, monkeypatch):
    """service_mismatch always overrides memory, and competing negative exemplars block FAST_PATH."""
    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_sim_threshold", 0.80)
    monkeypatch.setattr(settings, "jev_exemplar_margin", 0.05)

    mem = ExemplarMemory(path=tmp_path / "mem.json")
    vec = _unit_vec(2)
    mem.add(vec, runbook_source="pg_lock_timeout.md", label=1, service="postgresql", signature="lock timeout")
    arbiter = SREJevArbiter(model_path=tmp_path / "model.json", exemplar_memory=mem)
    arbiter.swap_model(_low_lr_artifact())

    # Even with identical embedding (sim=1.0), service_mismatch=1 MUST return SAFE_ABSTAIN.
    mismatch_dec = arbiter.route(
        vec,
        RetrievalSignals(service_mismatch=1.0),
        top_source="pg_lock_timeout.md",
        detected_service="redis",
    )
    assert mismatch_dec.route == "SAFE_ABSTAIN"
    assert mismatch_dec.reason == "service_mismatch_blocked"

    # Register a competing negative exemplar with the same embedding => blocked!
    mem.add(vec, runbook_source="pg_idle_in_tx.md", label=0, service="postgresql", signature="idle in tx")
    blocked = arbiter.route(
        vec,
        RetrievalSignals(service_match=1.0, service_mismatch=0.0),
        top_source="pg_lock_timeout.md",
        detected_service="postgresql",
    )
    assert blocked.route == "SAFE_ABSTAIN"
    assert blocked.reason == "negative_exemplar_blocked"


def test_exemplar_memory_skips_legacy_callers_and_handles_malformed_json(tmp_path, monkeypatch):
    """Malformed JSON degrades cleanly to empty store, and empty embedding falls back to global LR."""
    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)

    bad_path = tmp_path / "bad_mem.json"
    bad_path.write_text("{not valid json", encoding="utf-8")
    mem = ExemplarMemory(path=bad_path)
    assert len(mem) == 0

    arbiter = SREJevArbiter(model_path=tmp_path / "model.json", exemplar_memory=mem)
    arbiter.swap_model(_low_lr_artifact())
    dec = arbiter.route(np.zeros(0, dtype=np.float32), RetrievalSignals(service_match=1.0))
    assert dec.route == "SLOW_PATH"
    assert dec.reason == "low_confidence"


def test_feedback_endpoint_registers_exemplar_without_retraining(tmp_path, monkeypatch):
    """POST /api/v1/feedback registers sanitized verified exemplar directly into ExemplarMemory."""
    monkeypatch.setattr(settings, "allow_unauthenticated", True)
    monkeypatch.setattr(settings, "api_key", "")
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(settings, "jev_feedback_path", str(tmp_path / "feedback.jsonl"))

    temp_mem = ExemplarMemory(path=tmp_path / "exemplars.json")

    class _FakeStore:
        def generate_embeddings(self, texts):
            return [_unit_vec(9).tolist() for _ in texts]

    from src.api.routes import feedback as fb_route

    monkeypatch.setattr(fb_route.jev_arbiter, "_exemplar_memory", temp_mem)
    app.dependency_overrides[get_shared_vector_store] = lambda: _FakeStore()
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/v1/feedback",
            json={
                "cleaned_log": "ERROR: lock timeout exceeded on items",
                "service_name": "postgresql",
                "error_signature": "LockNotAvailable",
                "root_cause": "lock_timeout drifted to 50ms",
                "remediation_steps": ["Reset lock_timeout"],
                "fix_commands": [],
                "helpful": False,
                "synthesize_runbook": False,
            },
        )
        assert resp.status_code == 201
        assert len(temp_mem) == 1
        assert (tmp_path / "exemplars.json").exists()
    finally:
        app.dependency_overrides.clear()
