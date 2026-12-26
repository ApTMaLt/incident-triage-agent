"""Tests for Phase 3: persistent SQLite alert_queue and fail-closed ALLOW_UNAUTHENTICATED auth."""

from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from src.api.dependencies import get_agent_orchestrator, get_state_store
from src.api.main import app
from src.core.config import settings
from src.core.storage import SQLiteStateStore
from src.schemas.incident import IncidentReport, SeverityLevel


def test_sqlite_alert_queue_lifecycle_and_orphan_recovery(tmp_path: Path) -> None:
    """alert_queue must persist pending rows, claim them, recover orphans, and report counts."""
    store = SQLiteStateStore(db_path=tmp_path / "queue.db")
    try:
        job_id = store.enqueue_alert("fp-1", "HighCPU", "CPU 99%", "api")
        assert job_id > 0
        assert store.get_alert_queue_counts()["pending"] == 1

        claimed = store.claim_next_pending_alert()
        assert claimed is not None and claimed["id"] == job_id
        assert store.get_alert_queue_counts()["processing"] == 1

        # Simulate restart recovery
        recovered = store.reset_orphaned_alerts()
        assert recovered == 1
        assert store.get_alert_queue_counts()["pending"] == 1

        reclaimed = store.claim_next_pending_alert()
        assert reclaimed is not None
        store.mark_alert_done(reclaimed["id"])
        assert store.get_alert_queue_counts()["done"] == 1
    finally:
        store.close()


def test_async_webhook_persists_queue_and_status_endpoint(tmp_path: Path, monkeypatch) -> None:
    """Async Alertmanager webhook persists job in alert_queue and GET /api/v1/alerts/queue reports done."""
    monkeypatch.setattr(settings, "api_key", "")
    monkeypatch.setattr(settings, "allow_unauthenticated", True)
    store = SQLiteStateStore(db_path=tmp_path / "hook_queue.db")
    fake_orch = MagicMock()
    fake_orch.analyze_incident.return_value = IncidentReport(
        service_name="nginx",
        severity=SeverityLevel.HIGH,
        error_signature="502 Bad Gateway",
        root_cause="Upstream down",
        remediation_steps=["Check upstream"],
        fix_commands=["systemctl status nginx"],
        runbook_source="nginx_502_bad_gateway.md",
        runbook_relevant=True,
    )
    app.dependency_overrides[get_state_store] = lambda: store
    app.dependency_overrides[get_agent_orchestrator] = lambda: fake_orch
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/v1/webhooks/alertmanager",
            json={
                "alerts": [
                    {
                        "status": "firing",
                        "fingerprint": "q-fp-1",
                        "labels": {"alertname": "Nginx502", "service": "nginx"},
                        "annotations": {"summary": "502 Bad Gateway"},
                    }
                ]
            },
        )
        assert resp.status_code == 202
        counts = client.get("/api/v1/alerts/queue")
        assert counts.status_code == 200
        assert counts.json()["done"] == 1
    finally:
        app.dependency_overrides.pop(get_state_store, None)
        app.dependency_overrides.pop(get_agent_orchestrator, None)
        store.close()


def test_allow_unauthenticated_false_fails_closed_503(monkeypatch) -> None:
    """When API_KEY is empty and ALLOW_UNAUTHENTICATED=false, protected routes must return HTTP 503."""
    monkeypatch.setattr(settings, "api_key", "")
    monkeypatch.setattr(settings, "allow_unauthenticated", False)
    client = TestClient(app)
    resp = client.get("/api/v1/incidents")
    assert resp.status_code == 503
    resp_q = client.get("/api/v1/alerts/queue")
    assert resp_q.status_code == 503
