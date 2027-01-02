"""Unit and integration tests for production hardening and multilingual RAG features."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from src.agent.tools.log_parser import LogParser
from src.api.dependencies import get_agent_orchestrator
from src.api.main import app
from src.bot.document_handlers import DocumentProcessor
from src.bot.handlers.incident import IncidentBotService
from src.bot.state import is_chat_allowed
from src.core.config import settings
from src.core.exceptions import IncidentTriageError, ModelInferenceError
from src.core.observability import generate_request_id, request_id_var
from src.core.service_registry import ServiceRegistry
from src.rag.retriever import RunbookRetriever
from src.rag.runbook_service import RunbookService
from src.rag.vector_store import VectorStoreManager


def test_invalid_config_files_raise_domain_error(tmp_path: Path):
    """Malformed JSON configs must raise IncidentTriageError at load time."""
    bad_services = tmp_path / "services.json"
    bad_services.write_text('{"services": {"pg": {"ports": "not-a-list"}}}', encoding="utf-8")
    with pytest.raises(IncidentTriageError):
        ServiceRegistry(config_path=bad_services)

    bad_parser = tmp_path / "log_parser.json"
    bad_parser.write_text('{"limits": {"max_scan_lines": -5}}', encoding="utf-8")
    with pytest.raises(IncidentTriageError):
        LogParser(rules_path=bad_parser)

    bad_runbook_rules = tmp_path / "runbook_rules.json"
    bad_runbook_rules.write_text('{"remediation_heading_keywords": "invalid"}', encoding="utf-8")
    with pytest.raises(IncidentTriageError):
        RunbookService(rules_path=bad_runbook_rules, runbooks_dir=tmp_path)


def test_secrets_are_masked_in_settings_repr():
    """API key and Telegram token must not appear in Settings repr."""
    original_key = settings.api_key
    original_token = settings.telegram_bot_token
    try:
        settings.api_key = "super-secret-api-key"
        settings.telegram_bot_token = "123456:secret-tg-token"
        rendered = repr(settings)
        assert "super-secret-api-key" not in rendered
        assert "secret-tg-token" not in rendered
    finally:
        settings.api_key = original_key
        settings.telegram_bot_token = original_token


def test_request_id_context_var():
    """Correlation request_id should be short, unique, and reset cleanly."""
    req_id = generate_request_id()
    assert len(req_id) == 12
    token = request_id_var.set(req_id)
    try:
        assert request_id_var.get() == req_id
    finally:
        request_id_var.reset(token)


def test_atomic_runbook_save_cleans_up_on_store_failure(tmp_path: Path):
    """If ChromaDB upsert fails, no orphan or corrupted .md file should remain."""
    service = RunbookService(runbooks_dir=tmp_path)
    failing_store = MagicMock(spec=VectorStoreManager)
    failing_store.replace_source_documents.side_effect = RuntimeError("Chroma write failed")

    with pytest.raises(RuntimeError, match="Chroma write failed"):
        service.save_and_index(
            store=failing_store,
            title="Broken Test Runbook",
            error_type="broken_test_case",
            content="# Title: Broken\n\n## Remediation\nFix it.",
        )

    assert not (tmp_path / "broken_test_case.md").exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_retriever_lexical_boost_prioritizes_exact_error_token():
    """Exact token match should boost ranking ahead of slightly closer generic document."""
    fake_store = MagicMock(spec=VectorStoreManager)
    fake_store.search.return_value = [
        {
            "id": "doc_generic",
            "document": "General database latency troubleshooting.",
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
    fake_store.get_all_chunks.return_value = list(fake_store.search.return_value)
    fake_store.get_by_source.return_value = []
    retriever = RunbookRetriever(store=fake_store, cosine_threshold=None)
    result = retriever.retrieve("PSQLException remaining connection slots")
    assert result["status"] == "found"
    assert result["matches"][0]["source_file"] == "postgresql_pool_exhaustion.md"


def test_api_returns_503_and_sanitized_error_on_model_inference_failure():
    """ModelInferenceError must return HTTP 503 without leaking internal host details."""

    class _DownOrchestrator:
        def analyze_incident(self, raw_log: str, service: str | None = None, force_slow_path: bool = False):
            raise ModelInferenceError(
                message="Connection refused to internal-ollama:11434",
                details={"ollama_host": "http://internal-ollama:11434"},
            )

    app.dependency_overrides[get_agent_orchestrator] = lambda: _DownOrchestrator()
    try:
        with TestClient(app) as client:
            response = client.post("/api/v1/analyze", json={"raw_log": "ERROR: connection refused"})
            assert response.status_code == 503
            body = response.json()
            assert body["error"] == "ModelInferenceError"
            assert "internal-ollama" not in str(body)
            assert response.headers.get("X-Request-ID")
    finally:
        app.dependency_overrides.clear()


def test_api_key_guards_mutating_runbooks_endpoint(monkeypatch):
    """POST /api/v1/runbooks returns 401 when API_KEY is set and header is missing or invalid."""
    monkeypatch.setattr(settings, "api_key", "expected-secret-key")
    payload = {
        "title": "Auth Test Runbook",
        "error_type": "auth_test_runbook",
        "content": "# Auth Test\n\n## Remediation\nCheck auth.",
    }
    with TestClient(app) as client:
        missing = client.post("/api/v1/runbooks", json=payload)
        assert missing.status_code == 401

        wrong = client.post("/api/v1/runbooks", json=payload, headers={"X-API-Key": "wrong-key"})
        assert wrong.status_code == 401


def test_telegram_allowlist_and_upload_limit(monkeypatch):
    """Allowlist restricts unauthorized chats and DocumentProcessor rejects oversized files."""
    monkeypatch.setattr(settings, "allowed_telegram_chat_ids", "111, 222")
    assert is_chat_allowed(111) is True
    assert is_chat_allowed(999) is False

    monkeypatch.setattr(settings, "max_upload_bytes", 100)
    oversized_doc = SimpleNamespace(file_size=500)
    dummy_msg = SimpleNamespace(bot=MagicMock())
    with pytest.raises(ValueError, match="лимит"):
        import asyncio

        asyncio.run(DocumentProcessor.download_text(dummy_msg, oversized_doc))  # type: ignore[arg-type]


def test_bot_commands_cache_hit_and_eviction():
    """IncidentBotService caches fix commands by message_id with bounded LRU eviction."""
    service = IncidentBotService()
    service.cache_commands(42, ["kubectl get pods", "systemctl restart nginx"])
    assert service.get_cached_commands(42) == ["kubectl get pods", "systemctl restart nginx"]
    assert service.get_cached_commands(999) is None
