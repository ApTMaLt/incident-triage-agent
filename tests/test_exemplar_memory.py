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
    monkeypatch.setattr(settings, "jev_exemplar_min_approvals", 1)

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
        def generate_embeddings(self, texts, is_query: bool = False):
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


def test_feedback_positive_existing_runbook_uses_same_query_preprocessing(tmp_path, monkeypatch):
    """Positive feedback on an existing runbook registers an exemplar encoded with stripped query text."""
    monkeypatch.setattr(settings, "allow_unauthenticated", True)
    monkeypatch.setattr(settings, "api_key", "")
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(settings, "jev_feedback_path", str(tmp_path / "feedback.jsonl"))

    temp_mem = ExemplarMemory(path=tmp_path / "exemplars.json")
    seen_texts: list[str] = []

    class _RecordingStore:
        def generate_embeddings(self, texts, is_query: bool = False):
            seen_texts.extend(texts)
            return [_unit_vec(12).tolist() for _ in texts]

    from src.api.routes import feedback as fb_route

    monkeypatch.setattr(fb_route.jev_arbiter, "_exemplar_memory", temp_mem)
    app.dependency_overrides[get_shared_vector_store] = lambda: _RecordingStore()
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/v1/feedback",
            json={
                "cleaned_log": 'HTTP 500 (39.1 ms): {"ok":false,"error":"FATAL: sorry, too many clients already"}',
                "service_name": "postgresql",
                "helpful": True,
                "synthesize_runbook": False,
                "runbook_source": "postgresql_pool_exhaustion.md",
            },
        )
        assert resp.status_code == 201
        assert len(temp_mem) == 1
        assert seen_texts and "HTTP 500" not in seen_texts[0]
        assert "too many clients already" in seen_texts[0]
        # Verify compact JSON (no pretty indent whitespace bloat).
        saved = (tmp_path / "exemplars.json").read_text(encoding="utf-8")
        assert "\n" not in saved
    finally:
        app.dependency_overrides.clear()


def test_orchestrator_uses_exemplar_memory_even_without_loaded_lr_model(tmp_path, monkeypatch):
    """_try_fast_path activates ExemplarMemory FAST_PATH even when active_model (LR) is None."""
    from unittest.mock import patch

    from src.agent.orchestrator import AgentOrchestrator

    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_sim_threshold", 0.80)
    monkeypatch.setattr(settings, "jev_exemplar_margin", 0.05)
    monkeypatch.setattr(settings, "jev_exemplar_min_approvals", 1)
    monkeypatch.setattr(settings, "jev_probe_policy", "allow_unavailable")

    vec = _unit_vec(21)
    mem = ExemplarMemory(path=tmp_path / "mem.json")
    mem.add(vec, runbook_source="postgresql_pool_exhaustion.md", label=1, service="postgresql", signature="too many clients")
    arbiter = SREJevArbiter(model_path=tmp_path / "nonexistent_lr.json", exemplar_memory=mem)
    assert arbiter.active_model is None
    orchestrator = AgentOrchestrator(arbiter=arbiter)

    fake_match = {
        "matches": [
            {
                "source_file": "postgresql_pool_exhaustion.md",
                "title": "PostgreSQL Pool Exhaustion",
                "formatted_source": "postgresql_pool_exhaustion.md",
                "runbook_content": (
                    "## Remediation\n```bash\nsystemctl status postgresql\n```\n\n"
                    "```incident-fingerprint\n"
                    '{"service": "postgresql", "error_class": "maxclients", '
                    '"log_template": "postgresql connection pool exhaustion"}\n'
                    "```"
                ),
                "remediation_content": "## Remediation\n```bash\nsystemctl status postgresql\n```",
                "rrf_score": 0.03,
                "bm25_rank": 1,
                "relevance_distance": 0.1,
            }
        ]
    }

    class _FakeVecStore:
        def generate_embeddings(self, texts, is_query: bool = False):
            return [vec.tolist() for _ in texts]

    with (
        patch("src.agent.orchestrator.search_knowledge_base", return_value=fake_match),
        patch("src.agent.orchestrator.check_service_health", return_value={"status": "HEALTHY", "host": "127.0.0.1", "port": 5432}),
        patch("src.agent.tools.get_vector_store", return_value=_FakeVecStore()),
    ):
        report = orchestrator.analyze_incident("FATAL: sorry, too many clients already", service="postgresql")

    assert report.execution_route.value == "FAST_JEV"


def test_embedding_model_lock_blocks_silent_skew_and_allows_legacy_artifacts(tmp_path, monkeypatch):
    """Mismatched embedding_model safely disables ExemplarMemory and vector-backed LR; legacy JSON still loads."""
    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

    # 1. ExemplarMemory saved under a different encoder must be safely skipped on load.
    mem_path = tmp_path / "mismatched_mem.json"
    other_mem = ExemplarMemory(path=mem_path, embedding_model="Qwen/Qwen3-Embedding-0.6B-Q", embedding_dim=1024)
    big_vec = np.ones(1024, dtype=np.float32)
    assert other_mem.add(big_vec, runbook_source="pg_pool.md", label=1, service="postgresql", signature="pool") is not None

    loaded_mem = ExemplarMemory(path=mem_path)
    assert loaded_mem.model_mismatch is True
    assert len(loaded_mem) == 0

    # 2. Vector-backed 392-dim LR artifact saved under a different encoder must fail safe to SLOW_PATH.
    arbiter = SREJevArbiter(model_path=tmp_path / "vec_model.json", exemplar_memory=ExemplarMemory())
    arbiter.swap_model(
        JevModelArtifact(
            version="vec-qwen",
            coef=[0.0] * (EMBEDDING_DIM + 8),
            intercept=10.0,
            feature_dim=EMBEDDING_DIM + 8,
            embedding_model="Qwen/Qwen3-Embedding-0.6B-Q",
        )
    )
    dec = arbiter.route(_unit_vec(3), RetrievalSignals(service_match=1.0, bm25_hit=1.0))
    assert dec.route == "SLOW_PATH"
    assert dec.reason == "embedding_model_mismatch"

    # 3. Legacy artifact without embedding_model continues loading cleanly.
    legacy = JevModelArtifact.from_dict({"version": "legacy", "coef": [0.0] * V3_SCALAR_FEATURE_COUNT, "intercept": 0.0})
    assert legacy.embedding_model is None
    assert legacy.feature_dim == V3_SCALAR_FEATURE_COUNT


def test_sqlite_wal_exemplar_memory_multi_instance_sync_and_migration(tmp_path, monkeypatch):
    """Two instances sharing a SQLite WAL store observe updates via version counter, enforce mismatch lock, and migrate idempotently."""
    from src.jev.exemplar_memory import migrate_json_to_sqlite

    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

    db_path = tmp_path / "exemplar_memory.db"
    worker_a = ExemplarMemory(path=db_path, max_exemplars=3)
    worker_b = ExemplarMemory(path=db_path, max_exemplars=3)
    try:
        assert worker_a.is_sqlite is True
        v1 = _unit_vec(101)
        assert worker_a.add(v1, runbook_source="pg_pool.md", label=1, service="postgresql", signature="password=topsecret") is not None
        # Worker B immediately sees Worker A's insert without restart.
        assert len(worker_b) == 1
        match = worker_b.lookup(v1, detected_service="postgresql")
        assert match is not None
        assert match.best_pos_source == "pg_pool.md"
        assert match.best_pos_sim > 0.99
        assert "topsecret" not in (match.best_pos_signature or "")

        # Bounded retention: adding 3 more trims total to max_exemplars=3.
        for seed in (102, 103, 104):
            worker_a.add(_unit_vec(seed), runbook_source=f"rb_{seed}.md", label=1, service="postgresql", signature=f"sig {seed}")
        assert len(worker_b) == 3

        # Mismatched encoder fails safe on SQLite store.
        mismatch_worker = ExemplarMemory(path=db_path, embedding_model="Other/Encoder-1024", embedding_dim=1024)
        try:
            assert mismatch_worker.model_mismatch is True
            assert len(mismatch_worker) == 0
            assert mismatch_worker.lookup(np.ones(1024, dtype=np.float32)) is None
        finally:
            mismatch_worker.close()
    finally:
        worker_a.close()
        worker_b.close()

    # Idempotent JSON -> SQLite migration preserves metadata and source JSON.
    json_src = tmp_path / "legacy.json"
    json_mem = ExemplarMemory(path=json_src)
    json_mem.add(_unit_vec(201), runbook_source="redis_oom.md", label=1, service="redis", signature="OOM")
    json_mem.add(_unit_vec(202), runbook_source="redis_auth.md", label=0, service="redis", signature="NOAUTH")

    migrated_db = tmp_path / "migrated.sqlite"
    first = migrate_json_to_sqlite(json_src, migrated_db)
    second = migrate_json_to_sqlite(json_src, migrated_db)
    assert first["imported"] == 2
    assert first["total"] == 2
    assert second["imported"] == 0
    assert second["total"] == 2
    assert json_src.exists()


def test_normalize_runbook_source_and_safe_config_defaults():
    """Suffix annotations are stripped cleanly and safe defaults (0.90, ttl=0, audit=0.05) apply."""
    from src.core.config import Settings
    from src.jev.exemplar_memory import normalize_runbook_source

    assert normalize_runbook_source("postgresql_pool_exhaustion.md [Раздел: Symptoms] [+ Remediation]") == (
        "postgresql_pool_exhaustion.md"
    )
    assert normalize_runbook_source("/app/data/runbooks/nginx_504.md [Section: Fix]") == "nginx_504.md"
    assert normalize_runbook_source("redis_oom.md") == "redis_oom.md"
    assert normalize_runbook_source("") == ""
    assert normalize_runbook_source("Не найден в базе знаний (эвристический анализ)") == ""
    assert normalize_runbook_source("some invalid name.md") == ""
    assert normalize_runbook_source("not_a_markdown.txt") == ""

    fresh = Settings(_env_file=None)
    assert fresh.jev_exemplar_sim_threshold == 0.90
    assert fresh.jev_exemplar_ttl_days == 90
    assert fresh.jev_exemplar_min_approvals == 2
    assert fresh.jev_audit_sample_rate == 0.05


def test_exemplar_ttl_list_and_delete_sqlite_and_json(tmp_path, monkeypatch):
    """TTL hides expired records without dropping them, list omits raw vectors, and delete syncs across workers."""
    import sqlite3
    from datetime import datetime, timedelta, timezone

    monkeypatch.setattr(settings, "jev_exemplar_ttl_days", 30)
    old_ts = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()

    # JSON mode
    jmem = ExemplarMemory(path=tmp_path / "ex.json")
    rec_new = jmem.add(_unit_vec(51), runbook_source="nginx_504.md [Раздел: Symptoms]", label=1, service="nginx", signature="504")
    rec_old = jmem.add(_unit_vec(52), runbook_source="nginx_502.md", label=1, service="nginx", signature="502")
    assert rec_new is not None and rec_old is not None
    assert rec_new.runbook_source == "nginx_504.md"

    # Age rec_old directly to verify non-destructive TTL expiry filtering.
    jmem._records[1] = jmem._records[1].__class__(**{**jmem._records[1].__dict__, "timestamp": old_ts})
    assert len(jmem) == 1
    assert jmem.lookup(_unit_vec(52), detected_service="nginx") is None
    total_active, rows_active = jmem.list_records(limit=10, offset=0, include_expired=False)
    total_all, rows_all = jmem.list_records(limit=10, offset=0, include_expired=True)
    assert total_active == 1 and len(rows_active) == 1
    assert total_all == 2 and len(rows_all) == 2
    assert "embedding" not in rows_active[0]
    assert jmem.delete(rec_new.id) is True
    assert jmem.delete("does-not-exist") is False
    assert len(jmem) == 0

    # SQLite WAL mode + cross-connection delete sync
    db_path = tmp_path / "ex.db"
    wa = ExemplarMemory(path=db_path)
    wb = ExemplarMemory(path=db_path)
    try:
        r1 = wa.add(_unit_vec(61), runbook_source="pg_lock.md", label=1, service="postgresql", signature="lock")
        r2 = wa.add(_unit_vec(62), runbook_source="pg_old.md", label=1, service="postgresql", signature="old")
        assert r1 is not None and r2 is not None
        conn = sqlite3.connect(str(db_path))
        conn.execute("UPDATE exemplars SET timestamp = ? WHERE id = ?", (old_ts, r2.id))
        conn.commit()
        conn.close()
        wa._init_sqlite_and_sync(force=True)
        wb._init_sqlite_and_sync(force=True)
        assert len(wb) == 1
        assert wa.delete(r1.id) is True
        assert len(wb) == 0
        assert wb.delete(r1.id) is False
    finally:
        wa.close()
        wb.close()


def test_exemplar_crud_api_and_auth(tmp_path, monkeypatch):
    """GET/DELETE /api/v1/jev/exemplars enforce API key auth, omit embeddings, and update /jev/status."""
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(settings, "jev_feedback_path", str(tmp_path / "fb.jsonl"))
    monkeypatch.setattr(settings, "allow_unauthenticated", False)
    monkeypatch.setattr(settings, "api_key", "secret-key")

    mem = ExemplarMemory(path=tmp_path / "ex.db")
    rec = mem.add(_unit_vec(71), runbook_source="redis_oom.md", label=1, service="redis", signature="OOM")
    assert rec is not None

    from src.api.routes import feedback as fb_route

    monkeypatch.setattr(fb_route.jev_arbiter, "_exemplar_memory", mem)
    try:
        client = TestClient(app)
        assert client.get("/api/v1/jev/exemplars").status_code == 401
        assert client.delete(f"/api/v1/jev/exemplars/{rec.id}").status_code == 401

        headers = {"X-API-Key": "secret-key"}
        st = client.get("/api/v1/jev/status", headers=headers)
        assert st.status_code == 200
        assert st.json()["exemplar_count"] == 1

        lst = client.get("/api/v1/jev/exemplars?limit=20&offset=0", headers=headers)
        assert lst.status_code == 200
        payload = lst.json()
        assert payload["total"] == 1
        assert payload["exemplars"][0]["id"] == rec.id
        assert "embedding" not in payload["exemplars"][0]

        assert client.delete("/api/v1/jev/exemplars/nonexistent", headers=headers).status_code == 404
        assert client.delete(f"/api/v1/jev/exemplars/{rec.id}", headers=headers).status_code == 200
        assert client.get("/api/v1/jev/status", headers=headers).json()["exemplar_count"] == 0
    finally:
        mem.close()


def test_e2e_analyze_feedback_with_formatted_source_enables_fast_jev(tmp_path, monkeypatch):
    """/api/v1/analyze -> positive /api/v1/feedback (suffixed runbook_source) -> repeat /api/v1/analyze hits FAST_JEV."""
    from unittest.mock import patch

    from src.agent.orchestrator import AgentOrchestrator
    from src.api.dependencies import get_agent_orchestrator
    from src.api.routes import feedback as fb_route

    monkeypatch.setattr(settings, "allow_unauthenticated", True)
    monkeypatch.setattr(settings, "api_key", "")
    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_sim_threshold", 0.90)
    monkeypatch.setattr(settings, "jev_exemplar_margin", 0.05)
    monkeypatch.setattr(settings, "jev_shadow_mode", False)
    monkeypatch.setattr(settings, "jev_audit_sample_rate", 0.0)
    monkeypatch.setattr(settings, "jev_feedback_path", str(tmp_path / "fb.jsonl"))

    vec = _unit_vec(88)
    mem = ExemplarMemory(path=tmp_path / "e2e_ex.db")
    arbiter = SREJevArbiter(model_path=tmp_path / "none.json", exemplar_memory=mem)
    orchestrator = AgentOrchestrator(arbiter=arbiter)

    class _FakeVecStore:
        def generate_embeddings(self, texts, is_query: bool = False):
            return [vec.tolist() for _ in texts]

    fake_match = {
        "matches": [
            {
                "source_file": "postgresql_pool_exhaustion.md",
                "title": "PostgreSQL Pool Exhaustion",
                "formatted_source": "postgresql_pool_exhaustion.md [Раздел: Symptoms] [+ Remediation]",
                "runbook_content": "## Remediation\n```bash\nsystemctl status postgresql\n```",
                "remediation_content": "## Remediation\n```bash\nsystemctl status postgresql\n```",
                "rrf_score": 0.03,
                "bm25_rank": 1,
                "relevance_distance": 0.08,
            }
        ]
    }
    slow_report_payload = {
        "service_name": "postgresql",
        "error_signature": "FATAL: sorry, too many clients already",
        "root_cause": "Connection pool exhausted",
        "severity": "CRITICAL",
        "remediation_steps": ["Increase max_connections"],
        "fix_commands": ["systemctl status postgresql"],
        "runbook_relevant": True,
    }

    monkeypatch.setattr(fb_route, "jev_arbiter", arbiter)
    app.dependency_overrides[get_shared_vector_store] = lambda: _FakeVecStore()
    app.dependency_overrides[get_agent_orchestrator] = lambda: orchestrator
    try:
        client = TestClient(app)
        with (
            patch("src.agent.orchestrator.search_knowledge_base", return_value=fake_match),
            patch("src.agent.orchestrator.check_service_health", return_value={"status": "HEALTHY", "host": "127.0.0.1", "port": 5432}),
            patch("src.agent.tools.get_vector_store", return_value=_FakeVecStore()),
            patch.object(orchestrator, "_request_structured_report", return_value=slow_report_payload),
        ):
            first = client.post(
                "/api/v1/analyze",
                json={"raw_log": "FATAL: sorry, too many clients already", "service": "postgresql"},
            )
            assert first.status_code == 200
            first_data = first.json()
            assert first_data["execution_route"] != "FAST_JEV"
            assert "[Раздел:" in first_data["runbook_source"]

            fb = client.post(
                "/api/v1/feedback",
                json={
                    "cleaned_log": "FATAL: sorry, too many clients already",
                    "service_name": "postgresql",
                    "runbook_source": first_data["runbook_source"],
                    "helpful": True,
                    "synthesize_runbook": False,
                },
            )
            assert fb.status_code == 201

            second = client.post(
                "/api/v1/analyze",
                json={"raw_log": "FATAL: sorry, too many clients already", "service": "postgresql"},
            )
            assert second.status_code == 200
            # Two-tier anti-poisoning: 1st 👍 opens safe read-only FAST_ASSIST.
            assert second.json()["execution_route"] == "FAST_ASSIST"

            # 2nd 👍 from a distinct operator promotes to full FAST_JEV.
            monkeypatch.setattr(settings, "jev_probe_policy", "allow_unavailable")
            fb2 = client.post(
                "/api/v1/feedback",
                json={
                    "cleaned_log": "FATAL: sorry, too many clients already",
                    "service_name": "postgresql",
                    "runbook_source": first_data["runbook_source"],
                    "helpful": True,
                    "synthesize_runbook": False,
                    "operator_id": "second-operator",
                },
            )
            assert fb2.status_code == 201
            third = client.post(
                "/api/v1/analyze",
                json={"raw_log": "FATAL: sorry, too many clients already", "service": "postgresql"},
            )
            assert third.status_code == 200
            assert third.json()["execution_route"] == "FAST_JEV"
    finally:
        app.dependency_overrides.clear()
        mem.close()
