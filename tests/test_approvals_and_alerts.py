"""Tests for GET /api/v1/approvals, GET /ui polish controls, and monitoring/alerts.yml."""

from pathlib import Path

import yaml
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


def test_ui_includes_api_key_refresh_and_approval_audit() -> None:
    """GET /ui should expose X-API-Key input, Refresh button, and Approval Audit table."""
    client = TestClient(app)
    resp = client.get("/ui")
    assert resp.status_code == 200
    body = resp.text
    assert "api-key-input" in body
    assert "X-API-Key" in body
    assert "refresh-btn" in body
    assert "/api/v1/approvals" in body
    assert "approvals-body" in body


def test_monitoring_alerts_yml_valid_and_wired() -> None:
    """monitoring/alerts.yml must define the three expected Prometheus alert rules."""
    root = Path(__file__).resolve().parent.parent
    alerts_path = root / "monitoring" / "alerts.yml"
    prom_path = root / "monitoring" / "prometheus.yml"

    alerts_doc = yaml.safe_load(alerts_path.read_text(encoding="utf-8"))
    assert "groups" in alerts_doc
    rule_names = {
        rule["alert"]
        for group in alerts_doc["groups"]
        for rule in group.get("rules", [])
        if "alert" in rule
    }
    assert {
        "HighInferenceBackpressure",
        "HighRunbookAbstentionRate",
        "DangerousCommandsDetected",
    }.issubset(rule_names)

    prom_doc = yaml.safe_load(prom_path.read_text(encoding="utf-8"))
    assert "/etc/prometheus/alerts.yml" in prom_doc.get("rule_files", [])
