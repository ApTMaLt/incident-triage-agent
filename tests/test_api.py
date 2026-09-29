"""Unit and API integration tests for SRE Incident Triage Agent."""

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.agent.tools import parse_log_stacktrace, check_service_health, search_knowledge_base


def test_tool_parse_log():
    raw_log = "2026-09-29 12:00:00.000 [pool-1-thread-2] ERROR org.postgresql.util.PSQLException: FATAL: sorry, too many clients already"
    parsed = parse_log_stacktrace(raw_log)
    assert parsed["detected_exception"] in ["PSQLException", "PostgresPoolExhaustion"]
    assert "too many clients" in parsed["root_cause_summary"].lower()


def test_tool_check_service_health():
    health = check_service_health("postgresql")
    assert health["service_name"] == "postgresql"
    assert health["status"] in ["HEALTHY", "DEGRADED"]


def test_tool_search_knowledge_base():
    res = search_knowledge_base("OutOfMemoryError Java heap space", n_results=1)
    assert res["status"] == "found"
    assert len(res["matches"]) > 0
    assert "jvm_oom_heap_space.md" in res["matches"][0]["source_file"]


def test_api_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ["healthy", "degraded"]
        assert data["chromadb"]["indexed_runbooks_count"] >= 10
        assert data["ollama"]["target_model"] == "qwen2.5-devops:7b"


def test_api_runbooks_create_endpoint():
    with TestClient(app) as client:
        new_runbook = {
            "title": "Celery Task Worker Deadlock",
            "error_type": "celery_worker_deadlock",
            "content": "# Title: Celery Task Worker Deadlock\n\n## Symptoms\nWorker timeout and revoked tasks.\n\n## Remediation\nRestart celery worker: `systemctl restart celery`",
        }
        response = client.post("/api/v1/runbooks", json=new_runbook)
        assert response.status_code == 201
        data = response.json()
        assert data["status"] == "created"
        assert data["title"] == "Celery Task Worker Deadlock"
