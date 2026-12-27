"""Unit and API integration tests for SRE Incident Triage Agent."""

from fastapi.testclient import TestClient

from src.agent.tools import (
    check_service_health,
    parse_log_stacktrace,
    search_knowledge_base,
)
from src.api.main import app
from src.core.service_registry import service_registry


def test_tool_parse_log():
    raw_log = (
        "2026-09-29 12:00:00.000 [pool-1-thread-2] ERROR "
        "org.postgresql.util.PSQLException: FATAL: sorry, too many clients already"
    )
    parsed = parse_log_stacktrace(raw_log)
    assert parsed["detected_exception"] in ["PSQLException", "PostgresPoolExhaustion"]
    assert "too many clients" in parsed["root_cause_summary"].lower()


def test_tool_check_service_health():
    health = check_service_health("postgresql")
    assert health["service_name"] == "postgresql"
    assert health["status"] in ["HEALTHY", "DEGRADED", "UNKNOWN"]


def test_tool_search_knowledge_base():
    res = search_knowledge_base("OutOfMemoryError Java heap space", n_results=1)
    assert res["status"] == "found"
    assert len(res["matches"]) > 0
    assert "jvm_oom_heap_space.md" in res["matches"][0]["source_file"]


def test_runbook_retriever_threshold_filtering():
    """Ensure RunbookRetriever rejects unrelated noise above cosine threshold."""
    from src.agent.tools import get_vector_store
    from src.rag import RunbookRetriever

    retriever = RunbookRetriever(store=get_vector_store(), cosine_threshold=0.05)
    res = retriever.retrieve("completely unrelated random weather forecast text", n_results=1)
    assert res["status"] == "not_found"
    assert res["matches"] == []


def test_api_health_endpoint():
    from src.core.config import settings

    with TestClient(app) as client:
        for health_path in ["/health", "/api/v1/health"]:
            response = client.get(health_path)
            assert response.status_code == 200
            data = response.json()
            assert data["status"] in ["healthy", "degraded"]
            assert data["chromadb"]["indexed_runbooks_count"] >= 20
            assert data["ollama"]["target_model"] == settings.ollama_model


def test_api_runbooks_endpoints(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from src.api.dependencies import get_shared_vector_store
    from src.rag.runbook_service import runbook_service
    from src.rag.vector_store import VectorStoreManager

    fake_store = MagicMock(spec=VectorStoreManager)
    fake_store.list_documents.return_value = [
        {"id": "runbook_pg", "title": "PostgreSQL Pool", "error_type": "pg", "source_file": "pg.md"}
    ]
    fake_store.count_unique_runbooks.return_value = 1

    monkeypatch.setattr(runbook_service, "runbooks_dir", tmp_path)
    app.dependency_overrides[get_shared_vector_store] = lambda: fake_store
    try:
        with TestClient(app) as client:
            list_res = client.get("/api/v1/runbooks")
            assert list_res.status_code == 200
            list_data = list_res.json()
            assert list_data["total"] == 1
            assert len(list_data["runbooks"]) == 1

            new_runbook = {
                "title": "Celery Task Worker Deadlock",
                "error_type": "celery_worker_deadlock",
                "content": "# Title: Celery Task Worker Deadlock\n\n## Symptoms\nWorker timeout.",
            }
            create_res = client.post("/api/v1/runbooks", json=new_runbook)
            assert create_res.status_code == 201
            assert create_res.json()["status"] == "created"
            assert (tmp_path / "celery_worker_deadlock.md").exists()
            fake_store.replace_source_documents.assert_called_once()
    finally:
        app.dependency_overrides.clear()


def test_api_services_and_diagnostics():
    with TestClient(app) as client:
        # Test listing services
        svc_res = client.get("/api/v1/services")
        assert svc_res.status_code == 200
        data = svc_res.json()
        assert "postgresql" in data["services"]

        # Test probing recognized service
        probe_res = client.get("/api/v1/services/postgresql/health")
        assert probe_res.status_code == 200
        assert probe_res.json()["service_name"] == "postgresql"

        # Test probing unknown service
        unknown_res = client.get("/api/v1/services/unknown_db_foo/health")
        assert unknown_res.status_code == 404


def test_api_openapi_spec_generation():
    """Verify OpenAPI schema generates cleanly and includes all DTO definitions."""
    with TestClient(app) as client:
        res = client.get("/api/v1/openapi.json")
        assert res.status_code == 200
        schemas = res.json()["components"]["schemas"]
        for expected_schema in [
            "IncidentReport",
            "AnalyzeRequest",
            "SystemHealthResponse",
            "RunbookCreateRequest",
            "RunbookCreateResponse",
            "RunbookListResponse",
            "ServiceHealthResponse",
            "ErrorResponse",
        ]:
            assert expected_schema in schemas


def test_api_analyze_validation_rejection():
    """Ensure invalid or empty payloads are rejected with HTTP 422 by Pydantic."""
    with TestClient(app) as client:
        response = client.post("/api/v1/analyze", json={"raw_log": " "})
        assert response.status_code == 422


def test_service_registry_resolution():
    """Ensure service aliases correctly resolve to canonical service names."""
    assert service_registry.resolve_canonical_name("postgres") == "postgresql"
    assert service_registry.resolve_canonical_name("psql") == "postgresql"
    assert service_registry.resolve_canonical_name("mongo") == "mongodb"


def test_orchestrator_raises_on_llm_failure(monkeypatch):
    """Ensure AgentOrchestrator raises ModelInferenceError instead of silent fallback when LLM fails."""
    import pytest

    from src.agent.orchestrator import AgentOrchestrator
    from src.core.config import settings
    from src.core.exceptions import ModelInferenceError

    monkeypatch.setattr(settings, "jev_enabled", False)
    orch = AgentOrchestrator()

    class _FailingOllamaClient:
        def chat(self, *args, **kwargs):
            raise OSError("Ollama daemon unreachable")

    monkeypatch.setattr(orch, "ollama_client", _FailingOllamaClient())
    with pytest.raises(ModelInferenceError):
        orch.analyze_incident("FATAL: remaining connection slots are reserved", service="postgresql")


def test_tool_parser_multi_json_content():
    """Verify ToolCallParser extracts multiple sequential JSON tool calls emitted by Qwen."""
    from src.agent.tool_parser import extract_tool_calls

    msg = {
        "content": (
            '{"name": "parse_log_stacktrace", "arguments": {"raw_log": "err"}}\n\n'
            '{"name": "search_knowledge_base", "arguments": {"query": "postgres"}}\n\n'
            '{"name": "check_service_health", "arguments": {"service_name": "postgresql"}}'
        )
    }
    calls = extract_tool_calls(msg)
    assert [call["function"]["name"] for call in calls] == [
        "parse_log_stacktrace",
        "search_knowledge_base",
        "check_service_health",
    ]


def test_orchestrator_execute_tool_invokes_handler():
    """Verify _execute_tool actually invokes the mapped tool with arguments."""
    from src.agent.orchestrator import AgentOrchestrator

    orch = AgentOrchestrator()
    result = orch._execute_tool("parse_log_stacktrace", {"raw_log": "ERROR: connection refused"})
    assert isinstance(result, dict)
    assert "error" not in result
