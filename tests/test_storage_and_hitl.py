"""Tests for persistent SQLiteStateStore, history/approval API, and Telegram HITL flow."""

from fastapi.testclient import TestClient

from src.api.dependencies import get_state_store
from src.api.main import app
from src.api.routes.webhooks import AlertDeduplicator
from src.bot.keyboards import build_approval_keyboard, build_copy_keyboard
from src.core.config import settings
from src.core.storage import SQLiteStateStore
from src.schemas.incident import IncidentReport, SeverityLevel


def test_sqlite_deduplicator_persists_across_instances(tmp_path):
    """Fingerprint recorded by one AlertDeduplicator instance stays deduplicated in a new instance."""
    db_file = tmp_path / "state.db"
    store_one = SQLiteStateStore(db_path=db_file)
    dedup_one = AlertDeduplicator(store=store_one)
    assert dedup_one.seen_recently("fp-restart-1", ttl_seconds=300.0) is False
    store_one.close()

    store_two = SQLiteStateStore(db_path=db_file)
    dedup_two = AlertDeduplicator(store=store_two)
    assert dedup_two.seen_recently("fp-restart-1", ttl_seconds=300.0) is True
    store_two.close()


def test_incident_history_and_approval_endpoints(tmp_path, monkeypatch):
    """GET /api/v1/incidents returns newest-first records; POST /api/v1/approvals enforces API key and persists."""
    temp_store = SQLiteStateStore(db_path=tmp_path / "api_state.db")
    sample_report = IncidentReport(
        service_name="postgresql",
        service_health="HEALTHY",
        error_signature="PSQLException: pool exhausted",
        root_cause="Connections reached max_connections",
        severity=SeverityLevel.CRITICAL,
        remediation_steps=["Terminate idle transactions"],
        fix_commands=["rm -rf /tmp/stale_lock"],
        runbook_source="postgresql_pool_exhaustion.md",
        runbook_relevant=True,
        dangerous_commands=["rm -rf /tmp/stale_lock"],
        agent_steps=["step 1"],
    )
    temp_store.record_incident(sample_report, source="api")

    app.dependency_overrides[get_state_store] = lambda: temp_store
    try:
        client = TestClient(app)
        history_resp = client.get("/api/v1/incidents?limit=10")
        assert history_resp.status_code == 200
        history_data = history_resp.json()
        assert history_data["total"] == 1
        item = history_data["items"][0]
        assert item["service_name"] == "postgresql"
        assert item["severity"] == "CRITICAL"
        assert item["runbook_source"] == "postgresql_pool_exhaustion.md"
        assert item["runbook_relevant"] is True
        assert item["dangerous_count"] == 1

        monkeypatch.setattr(settings, "api_key", "hitl-secret")
        denied_resp = client.post(
            "/api/v1/approvals",
            json={
                "operator_id": "12345",
                "decision": "rejected",
                "incident_ref": "msg-42",
                "commands": ["rm -rf /tmp/stale_lock"],
            },
        )
        assert denied_resp.status_code == 401

        ok_resp = client.post(
            "/api/v1/approvals",
            headers={"X-API-Key": "hitl-secret"},
            json={
                "operator_id": "12345",
                "decision": "approved",
                "incident_ref": "msg-42",
                "commands": ["rm -rf /tmp/stale_lock"],
            },
        )
        assert ok_resp.status_code == 201
        ok_data = ok_resp.json()
        assert ok_data["decision"] == "approved"
        assert ok_data["incident_ref"] == "msg-42"

        audits = temp_store.list_approvals(limit=5)
        assert len(audits) == 1
        assert audits[0]["operator_id"] == "12345"
        assert audits[0]["commands"] == ["rm -rf /tmp/stale_lock"]
    finally:
        app.dependency_overrides.pop(get_state_store, None)
        temp_store.close()


def test_hitl_approval_keyboards():
    """Dangerous commands add approve/reject inline buttons alongside copy button."""
    plain_kb = build_copy_keyboard(10, ["ls -la"], dangerous_commands=[])
    assert plain_kb is not None
    plain_callbacks = [btn.callback_data for row in plain_kb.inline_keyboard for btn in row]
    assert plain_callbacks == ["copy_cmds_10"]

    risky_kb = build_copy_keyboard(11, ["rm -rf /tmp/x"], dangerous_commands=["rm -rf /tmp/x"])
    assert risky_kb is not None
    risky_callbacks = [btn.callback_data for row in risky_kb.inline_keyboard for btn in row]
    assert "copy_cmds_11" in risky_callbacks
    assert "approve_cmd_11" in risky_callbacks
    assert "reject_cmd_11" in risky_callbacks

    approval_only = build_approval_keyboard(12)
    approval_callbacks = [btn.callback_data for row in approval_only.inline_keyboard for btn in row]
    assert approval_callbacks == ["approve_cmd_12", "reject_cmd_12"]
