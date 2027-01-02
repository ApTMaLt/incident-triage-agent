"""Unit and API tests for optional RunbookReranker and built-in GET /ui Ops dashboard."""

from fastapi.testclient import TestClient

from src.api.main import app
from src.rag.reranker import RunbookReranker


def test_reranker_disabled_preserves_order():
    """When disabled, RunbookReranker returns candidates in original RRF order without calling scorer."""
    called = False

    def _scorer(_query, docs):
        nonlocal called
        called = True
        return [float(idx) for idx in range(len(docs))]

    candidates = [
        {"source_file": "first.md", "title": "First", "matched_content": "alpha"},
        {"source_file": "second.md", "title": "Second", "matched_content": "beta"},
    ]
    reranker = RunbookReranker(scorer_fn=_scorer)
    result = reranker.rerank("query", candidates, enabled=False)
    assert called is False
    assert [item["source_file"] for item in result] == ["first.md", "second.md"]


def test_reranker_reorders_and_falls_back_on_error():
    """When enabled, reranker sorts by cross-encoder score and falls back cleanly on error."""
    candidates = [
        {"source_file": "sibling_a.md", "title": "PG Pool", "matched_content": "connection slots"},
        {"source_file": "sibling_b.md", "title": "PG Deadlock", "matched_content": "deadlock detected"},
    ]
    reranker = RunbookReranker(scorer_fn=lambda _q, _docs: [0.12, 0.94])
    ranked = reranker.rerank("deadlock detected", candidates, enabled=True)
    assert [item["source_file"] for item in ranked] == ["sibling_b.md", "sibling_a.md"]
    assert ranked[0]["rerank_score"] == 0.94

    def _failing_scorer(_query, _docs):
        raise RuntimeError("model unavailable")

    fallback_reranker = RunbookReranker(scorer_fn=_failing_scorer)
    fallback_ranked = fallback_reranker.rerank("deadlock", candidates, enabled=True)
    assert [item["source_file"] for item in fallback_ranked] == ["sibling_a.md", "sibling_b.md"]


def test_ops_dashboard_ui_route_serves_html():
    """GET /ui returns 200 text/html with triage, history, SRE-Jev status, and runbook controls."""
    client = TestClient(app)
    resp = client.get("/ui")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    body = resp.text
    assert "/api/v1/analyze" in body
    assert "/api/v1/incidents" in body
    assert "/api/v1/jev/status" in body
    assert "/api/v1/runbooks" in body
    assert "runbook_source" in body
    assert "runbookSource" in body
    assert "/api/v1/jev/exemplars" in body
    assert "/api/v1/runbooks/drafts" in body
    assert "deleteExemplar" in body
    assert "promoteDraft" in body
    assert "exemplar_count" in body
    assert "force_slow_path" in body
    assert "Run Deep LLM Triage" in body
    assert "FAST_ASSIST" in body
