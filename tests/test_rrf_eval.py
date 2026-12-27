"""Unit tests for BM25Scorer, RRF fusion, explicit threshold override, and LLM relevance verification."""

from unittest.mock import MagicMock

from src.agent.report_builder import ReportBuilder
from src.rag.bm25 import BM25Scorer
from src.rag.retriever import RunbookRetriever
from src.rag.vector_store import VectorStoreManager


def test_bm25_scorer_matches_en_ru_and_handles_empty_query():
    """BM25Scorer ranks exact EN tokens and RU words highest and returns [] on empty queries."""
    chunks = [
        {
            "id": "doc_1",
            "document": "PSQLException remaining connection slots reserved for superuser.",
            "metadata": {"source_file": "postgresql_pool_exhaustion.md", "title": "PostgreSQL", "error_type": "pg"},
        },
        {
            "id": "doc_2",
            "document": "Закончилось место на диске в контейнерах docker overlay2.",
            "metadata": {"source_file": "docker_disk_space_out.md", "title": "Docker", "error_type": "docker"},
        },
    ]
    scorer = BM25Scorer()
    assert scorer.score_documents("", chunks) == []

    en_hits = scorer.score_documents("PSQLException slots", chunks)
    assert en_hits[0]["id"] == "doc_1"

    ru_hits = scorer.score_documents("место на диске", chunks)
    assert ru_hits[0]["id"] == "doc_2"


def test_rrf_retriever_fuses_dense_and_bm25_rankings():
    """RRF combines dense and BM25 ranks so exact-token runbook beats slightly higher dense-only match."""
    fake_store = MagicMock(spec=VectorStoreManager)
    fake_store.search.return_value = [
        {
            "id": "doc_generic",
            "document": "General latency troubleshooting guide.",
            "metadata": {"source_file": "generic.md", "title": "Generic", "error_type": "generic"},
            "distance": 0.22,
        },
        {
            "id": "doc_exact",
            "document": "PSQLException remaining connection slots reserved.",
            "metadata": {
                "source_file": "postgresql_pool_exhaustion.md",
                "title": "PostgreSQL Pool",
                "error_type": "postgresql_pool_exhaustion",
            },
            "distance": 0.24,
        },
    ]
    fake_store.get_all_chunks.return_value = [
        {
            "id": "doc_generic",
            "document": "General latency troubleshooting guide.",
            "metadata": {"source_file": "generic.md", "title": "Generic", "error_type": "generic"},
        },
        {
            "id": "doc_exact",
            "document": "PSQLException remaining connection slots reserved.",
            "metadata": {
                "source_file": "postgresql_pool_exhaustion.md",
                "title": "PostgreSQL Pool",
                "error_type": "postgresql_pool_exhaustion",
            },
        },
    ]
    fake_store.get_by_source.return_value = []

    retriever = RunbookRetriever(store=fake_store, cosine_threshold=None, rrf_k=60)
    result = retriever.retrieve("PSQLException remaining connection slots")
    assert result["status"] == "found"
    top = result["matches"][0]
    assert top["source_file"] == "postgresql_pool_exhaustion.md"
    assert top["dense_rank"] == 2
    assert top["bm25_rank"] == 1
    assert top["rrf_score"] > 0


def test_report_builder_clears_irrelevant_runbook_when_llm_rejects():
    """When LLM sets runbook_relevant=False, ReportBuilder clears citation and records trace step."""
    builder = ReportBuilder()
    report_data = {
        "service_name": "unknown",
        "error_signature": "Paper jam",
        "root_cause": "Physical printer issue",
        "severity": "LOW",
        "remediation_steps": ["Check printer tray"],
        "fix_commands": [],
        "runbook_relevant": False,
    }
    report = builder.finalize(
        report_data=report_data,
        matched_runbook_source="docker_disk_space_out.md [Раздел: Remediation]",
        service_health_str=None,
        agent_steps=["Шаг 1 (ReAct): search_knowledge_base()"],
    )
    assert report.runbook_relevant is False
    assert report.runbook_source == "Не найден в базе знаний (эвристический анализ)"
    assert any("отклонён как нерелевантный" in step for step in report.agent_steps)


def test_report_builder_keeps_relevant_runbook_when_llm_confirms():
    """When LLM sets runbook_relevant=True, ReportBuilder preserves the matched runbook citation."""
    builder = ReportBuilder()
    report_data = {
        "service_name": "postgresql",
        "error_signature": "PSQLException",
        "root_cause": "Connection pool exhausted",
        "severity": "CRITICAL",
        "remediation_steps": ["Restart PgBouncer"],
        "fix_commands": ["sudo systemctl restart pgbouncer"],
        "runbook_relevant": True,
    }
    report = builder.finalize(
        report_data=report_data,
        matched_runbook_source="postgresql_pool_exhaustion.md [Раздел: Remediation]",
        service_health_str=None,
    )
    assert report.runbook_relevant is True
    assert report.runbook_source == "postgresql_pool_exhaustion.md [Раздел: Remediation]"


def test_error_line_extractor_and_service_aware_rerank():
    """ErrorLineExtractor strips 200/metrics noise and preferred_service promotes matching runbooks."""
    from src.agent.tools.log_parser import extract_high_signal_query

    noisy = (
        'INFO 172.18.0.6 - "GET /orders HTTP/1.0" 200 OK\n'
        'INFO 172.18.0.7 - "GET /metrics HTTP/1.1" 200 OK\n'
        "HTTP 500 (28.2 ms): FATAL: sorry, too many clients already\n"
    )
    extracted = extract_high_signal_query(noisy)
    assert "too many clients" in extracted
    assert "/metrics" not in extracted
    assert "200 OK" not in extracted

    fake_store = MagicMock()
    fake_store.version = 1
    fake_store.search.return_value = [
        {"id": "n1", "document": "nginx 502 error", "metadata": {"source_file": "nginx_502_bad_gateway.md", "title": "Nginx 502"}, "distance": 0.2},
        {"id": "p1", "document": "postgresql too many clients", "metadata": {"source_file": "postgresql_pool_exhaustion.md", "title": "PG Pool"}, "distance": 0.3},
    ]
    fake_store.get_all_chunks.return_value = []
    fake_store.get_by_source.return_value = []

    retriever = RunbookRetriever(store=fake_store, cosine_threshold=None, rrf_k=60)
    res = retriever.retrieve("FATAL too many clients", n_results=2, preferred_service="postgresql")
    assert res["matches"][0]["source_file"] == "postgresql_pool_exhaustion.md"


def test_non_incident_gate_keeps_ru_errors_and_metrics_scrape_failures():
    """Mixed 200 OK + Russian failure or ERROR on GET /metrics must NOT be classified as healthy."""
    from src.agent.tools.log_parser import extract_high_signal_query, is_healthy_telemetry_only

    ru_incident = "GET /health 200 OK\nБаза данных зависла, закончились подключения"
    assert is_healthy_telemetry_only(ru_incident) is False
    assert "База данных зависла" in extract_high_signal_query(ru_incident)

    scrape_err = "GET /health 200 OK\nERROR: scrape GET /metrics failed: context deadline exceeded"
    assert is_healthy_telemetry_only(scrape_err) is False
    assert "scrape GET /metrics failed" in extract_high_signal_query(scrape_err)

    healthy_only = (
        'HTTP 200 (18.2 ms): {"ok":true}\n'
        'INFO: 172.18.0.6 - "GET /orders HTTP/1.0" 200 OK\n'
        "2026-12-27 WARNING factory-app cache miss for key=miss:r1 (fallback to origin)\n"
    )
    assert is_healthy_telemetry_only(healthy_only) is True
