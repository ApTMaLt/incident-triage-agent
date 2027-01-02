"""Unit tests for entity-safe normalize_for_exemplar() and write/lookup parity."""

from fastapi.testclient import TestClient

from src.api.dependencies import get_shared_vector_store
from src.api.main import app
from src.core.config import Settings, settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.exemplar_memory import ExemplarMemory
from src.jev.exemplar_normalizer import normalize_for_exemplar
from src.mining.log_template_miner import LogTemplateMiner


def test_normalize_for_exemplar_unifies_shifted_entities():
    """Shifted timestamps, IPs, trace IDs, pod hashes, HTTP paths, and roles normalize identically."""
    a = (
        '2026-11-01T10:00:00Z ERROR pod payments-api-7d9f8c6b4-x9k2m 10.0.1.5:5432 '
        'trace_id=aaa-111 GET /billing/orders role "ghost_role_tr0" timed out after 1234ms'
    )
    b = (
        '2026-12-09T23:59:59Z ERROR pod payments-api-9a1b2c3d4-z8y7x 192.168.9.4:5432 '
        'trace_id=bbb-222 GET /checkout/items role "ghost_role_te3" timed out after 85ms'
    )
    na = normalize_for_exemplar(a)
    nb = normalize_for_exemplar(b)
    assert na == nb
    assert "<TS>" in na
    assert "<IP>" in na
    assert "<POD>" in na
    assert "<PATH>" in na
    assert "<ID>" in na
    assert "<NUM>" in na


def test_normalize_for_exemplar_preserves_codes_params_and_fs_paths():
    """Critical HTTP/exit/SQLSTATE/error codes, config params, and filesystem paths are NEVER erased."""
    for token in ("502", "504", "413", "137", "55P03", "40P01", "E11000", "2006", "lock_timeout", "statement_timeout"):
        norm = normalize_for_exemplar(f"ERROR {token} failure in /etc/nginx/nginx.conf")
        assert token in norm
        assert "/etc/nginx/nginx.conf" in norm

    assert normalize_for_exemplar("nginx 502 Bad Gateway") != normalize_for_exemplar("nginx 504 Gateway Time-out")
    assert normalize_for_exemplar('config "lock_timeout" exceeded') != normalize_for_exemplar(
        'config "statement_timeout" exceeded'
    )
    # LogTemplateMiner.normalize_line() remains untouched.
    assert "<NUM>" in LogTemplateMiner.normalize_line("nginx 502 Bad Gateway")


def test_exemplar_normalizer_write_and_lookup_parity(tmp_path, monkeypatch):
    """Feedback ingestion and fast_path lookup send identical normalized text to the embedder."""
    from unittest.mock import patch

    from src.agent.fast_path import run_fast_path
    from src.api.routes import feedback as fb_route

    fresh = Settings(_env_file=None)
    assert fresh.jev_exemplar_normalize_entities is False

    monkeypatch.setattr(settings, "allow_unauthenticated", True)
    monkeypatch.setattr(settings, "api_key", "")
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_normalize_entities", True)
    monkeypatch.setattr(settings, "jev_feedback_path", str(tmp_path / "fb.jsonl"))

    seen_write: list[str] = []
    seen_lookup: list[str] = []

    class _WriteStore:
        def generate_embeddings(self, texts, is_query: bool = False):
            seen_write.extend(texts)
            return [[0.1] * 8 for _ in texts]

    class _LookupStore:
        def generate_embeddings(self, texts, is_query: bool = False):
            seen_lookup.extend(texts)
            return [[0.1] * 8 for _ in texts]

    mem = ExemplarMemory(path=tmp_path / "mem.db", embedding_dim=8)
    arbiter = SREJevArbiter(model_path=tmp_path / "none.json", exemplar_memory=mem)
    arbiter.swap_model(JevModelArtifact(version="stub", coef=[0.0] * 11, intercept=0.0, feature_dim=11, tau_hi=0.99))

    monkeypatch.setattr(fb_route, "jev_arbiter", arbiter)
    app.dependency_overrides[get_shared_vector_store] = lambda: _WriteStore()
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/v1/feedback",
            json={
                "cleaned_log": 'ERROR trace_id=abc123 GET /billing role "ghost_role_tr0" 502 Bad Gateway',
                "service_name": "nginx",
                "runbook_source": "nginx_502_unix_socket_failed.md",
                "helpful": True,
            },
        )
        assert resp.status_code == 201

        with patch("src.agent.tools.get_vector_store", return_value=_LookupStore()):
            run_fast_path(
                arbiter,
                'ERROR trace_id=xyz999 GET /checkout role "ghost_role_te3" 502 Bad Gateway',
                "nginx",
                0.0,
                search_fn=lambda **_kw: {
                    "matches": [
                        {
                            "source_file": "nginx_502_unix_socket_failed.md",
                            "title": "Nginx 502",
                            "rrf_score": 0.03,
                            "bm25_rank": 1,
                            "relevance_distance": 0.05,
                        }
                    ]
                },
                health_fn=lambda _s: {"status": "HEALTHY", "host": "127.0.0.1", "port": 80},
                reranker=None,
                settings_obj=settings,
                telemetry_grounded=True,
            )

        assert seen_write and seen_lookup
        # Bug 1 fix: raw retrieval_query is embedded FIRST for the parametric 3084d router (zero skew),
        # while the entity-normalized query is embedded separately for ExemplarMemory (matching feedback write).
        assert len(seen_lookup) == 2
        assert "<PATH>" not in seen_lookup[0]
        assert "/checkout" in seen_lookup[0]
        assert seen_write[0] == seen_lookup[1]
        assert "502" in seen_write[0]
        assert "<PATH>" in seen_write[0]
        assert "<ID>" in seen_write[0]
    finally:
        app.dependency_overrides.clear()
        mem.close()
