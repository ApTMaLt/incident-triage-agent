"""Tests for GET /api/v1/approvals persistence and ordering."""

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.dependencies import get_state_store
from src.api.main import app
from src.core.storage import SQLiteStateStore


def test_list_approvals_returns_newest_first(tmp_path: Path) -> None:
    """GET /api/v1/approvals should return persisted approval records newest first."""
    store = SQLiteStateStore(db_path=tmp_path / "approvals.db")
    app.dependency_overrides[get_state_store] = lambda: store
    try:
        client = TestClient(app)
        empty_resp = client.get("/api/v1/approvals?limit=10")
        assert empty_resp.status_code == 200
        assert empty_resp.json() == {"total": 0, "items": []}

        store.record_approval(
            operator_id="op-1",
            decision="rejected",
            incident_ref="inc-100",
            commands=["rm -rf /var/log/app"],
        )
        store.record_approval(
            operator_id="op-2",
            decision="approved",
            incident_ref="inc-101",
            commands=["systemctl reload nginx"],
        )

        resp = client.get("/api/v1/approvals?limit=5")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["total"] == 2
        assert payload["items"][0]["incident_ref"] == "inc-101"
        assert payload["items"][0]["decision"] == "approved"
        assert payload["items"][1]["incident_ref"] == "inc-100"
        assert payload["items"][1]["decision"] == "rejected"
    finally:
        app.dependency_overrides.pop(get_state_store, None)
        store.close()
