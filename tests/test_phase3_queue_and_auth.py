"""Phase 3 behavior tests: persistent SQLite alert_queue and fail-closed auth."""

from unittest.mock import MagicMock

import pytest

from src.api.dependencies import get_agent_orchestrator
from src.api.main import app
from src.core.config import settings
from src.schemas.incident import IncidentReport, SeverityLevel


def test_enqueueing_and_recovering_alert_transitions_through_queue_states(state_store) -> None:
    """alert_queue transitions pending -> processing -> pending (orphan recovery) -> done."""
    job_id = state_store.enqueue_alert("fp-1", "HighCPU", "CPU 99%", "api")
    assert job_id > 0 and state_store.get_alert_queue_counts()["pending"] == 1

    claimed = state_store.claim_next_pending_alert()
    assert claimed is not None and claimed["id"] == job_id
    assert state_store.get_alert_queue_counts()["processing"] == 1

    assert state_store.reset_orphaned_alerts() == 1
    assert state_store.get_alert_queue_counts()["pending"] == 1

    reclaimed = state_store.claim_next_pending_alert()
    assert reclaimed is not None
    state_store.mark_alert_done(reclaimed["id"])
    assert state_store.get_alert_queue_counts()["done"] == 1

    # Retention keeps pending rows and trims older finished jobs.
    done_second = state_store.enqueue_alert("fp-2", "HighMem", "RAM 99%", "api")
    claimed_second = state_store.claim_next_pending_alert()
    assert claimed_second is not None and claimed_second["id"] == done_second
    state_store.mark_alert_done(done_second)
    state_store.enqueue_alert("fp-pending", "DiskWarn", "Disk 85%", "api")
    deleted = state_store.prune_old_records(max_rows=1)
    assert deleted["alert_queue"] == 1
    counts = state_store.get_alert_queue_counts()
    assert counts["done"] == 1 and counts["pending"] == 1


def test_posting_alertmanager_webhook_returns_202_and_persists_done_job(api_client, state_store, monkeypatch) -> None:
    """Async Alertmanager webhook returns 202 and records completed job in alert_queue."""
    monkeypatch.setattr(settings, "api_key", "")
    monkeypatch.setattr(settings, "allow_unauthenticated", True)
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
    app.dependency_overrides[get_agent_orchestrator] = lambda: fake_orch
    try:
        resp = api_client.post(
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
        assert resp.json()["outcomes"][0]["status"] == "queued"
        assert api_client.get("/api/v1/alerts/queue").json()["done"] == 1
        assert state_store.list_incidents(limit=5)[0]["service_name"] == "nginx"
    finally:
        app.dependency_overrides.pop(get_agent_orchestrator, None)


@pytest.mark.parametrize(
    "path",
    ["/api/v1/incidents", "/api/v1/alerts/queue", "/api/v1/runbooks", "/api/v1/jev/status"],
)
def test_calling_protected_route_without_key_when_fail_closed_returns_503(api_client, monkeypatch, path: str) -> None:
    """When API_KEY is empty and ALLOW_UNAUTHENTICATED=false, protected routes return HTTP 503."""
    monkeypatch.setattr(settings, "api_key", "")
    monkeypatch.setattr(settings, "allow_unauthenticated", False)
    assert api_client.get(path).status_code == 503


def test_default_exemplar_memory_path_uses_sqlite_wal() -> None:
    """Default JEV_EXEMPLAR_PATH matches README/.env.example (SQLite WAL .db backend, not legacy .json)."""
    from src.core.config import Settings

    assert Settings().jev_exemplar_path.endswith("exemplar_memory.db")
