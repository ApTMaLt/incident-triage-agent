"""Tests for v1.2.0: 8-dim vs 392-dim SRE-Jev, closed-loop Alertmanager->HITL, topology API, and UI feedback."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient

from src.api.dependencies import get_agent_orchestrator, get_state_store
from src.api.main import app
from src.core.config import settings
from src.core.storage import SQLiteStateStore
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import EMBEDDING_DIM, SCALAR_FEATURE_COUNT, RetrievalSignals
from src.schemas.incident import IncidentReport, SeverityLevel


def test_jev_arbiter_supports_8_dim_and_392_dim_artifacts(tmp_path: Path, monkeypatch) -> None:
    """SREJevArbiter should dispatch feature vector length using artifact.feature_dim."""
    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_confidence_threshold", 0.5)
    signals = RetrievalSignals(
        top1_rrf=0.03,
        top2_rrf=0.01,
        rrf_margin=0.02,
        top1_dense_sim=0.9,
        bm25_hit=1.0,
        service_match=1.0,
        has_fatal_keyword=1.0,
        has_exception_token=1.0,
    )
    embedding = np.zeros(EMBEDDING_DIM, dtype=np.float32)

    arbiter = SREJevArbiter(model_path=tmp_path / "missing.json")
    model_8 = JevModelArtifact(
        version="test-8",
        coef=[1.0] * SCALAR_FEATURE_COUNT,
        intercept=0.0,
        platt_a=1.0,
        platt_b=0.0,
        feature_dim=SCALAR_FEATURE_COUNT,
    )
    arbiter.swap_model(model_8)
    dec_8 = arbiter.route(embedding=embedding, signals=signals)
    assert dec_8.route == "FAST_PATH"
    assert dec_8.confidence > 0.5

    model_392 = JevModelArtifact(
        version="test-392",
        coef=[0.0] * EMBEDDING_DIM + [1.0] * SCALAR_FEATURE_COUNT,
        intercept=0.0,
        platt_a=1.0,
        platt_b=0.0,
        feature_dim=EMBEDDING_DIM + SCALAR_FEATURE_COUNT,
    )
    arbiter.swap_model(model_392)
    dec_392 = arbiter.route(embedding=embedding, signals=signals)
    assert dec_392.route == "FAST_PATH"
    assert dec_392.confidence > 0.5


def test_closed_loop_alertmanager_to_incidents_and_approvals(tmp_path: Path, monkeypatch) -> None:
    """End-to-end Alertmanager webhook -> SQLite -> incidents -> approval POST/GET."""
    monkeypatch.setattr(settings, "api_key", "")
    store = SQLiteStateStore(db_path=tmp_path / "closed_loop.db")
    fake_orch = MagicMock()
    fake_orch.analyze_incident.return_value = IncidentReport(
        service_name="postgresql",
        severity=SeverityLevel.CRITICAL,
        error_signature="remaining connection slots",
        root_cause="PostgreSQL connection pool exhausted.",
        remediation_steps=["Terminate idle connections"],
        fix_commands=["systemctl restart postgresql"],
        runbook_source="postgresql_too_many_connections.md",
        runbook_relevant=True,
    )

    app.dependency_overrides[get_state_store] = lambda: store
    app.dependency_overrides[get_agent_orchestrator] = lambda: fake_orch
    try:
        client = TestClient(app)
        hook_resp = client.post(
            "/api/v1/webhooks/alertmanager?sync=true",
            json={
                "alerts": [
                    {
                        "status": "firing",
                        "fingerprint": "ci-fp-001",
                        "labels": {"alertname": "PGPoolFull", "service": "postgresql", "severity": "critical"},
                        "annotations": {"summary": "FATAL: remaining connection slots are reserved"},
                    }
                ]
            },
        )
        assert hook_resp.status_code == 200
        assert hook_resp.json()["analyzed"] == 1

        incidents = client.get("/api/v1/incidents?limit=5")
        assert incidents.status_code == 200
        assert incidents.json()["total"] == 1
        assert incidents.json()["items"][0]["service_name"] == "postgresql"

        approval_post = client.post(
            "/api/v1/approvals",
            json={
                "operator_id": "ci-operator",
                "decision": "approved",
                "incident_ref": "ci-fp-001",
                "commands": ["systemctl restart postgresql"],
            },
        )
        assert approval_post.status_code == 201

        approval_get = client.get("/api/v1/approvals?limit=5")
        assert approval_get.status_code == 200
        assert approval_get.json()["total"] == 1
        assert approval_get.json()["items"][0]["operator_id"] == "ci-operator"
        assert approval_get.json()["items"][0]["decision"] == "approved"
    finally:
        app.dependency_overrides.pop(get_state_store, None)
        app.dependency_overrides.pop(get_agent_orchestrator, None)
        store.close()


def test_topology_endpoint_and_ui_feedback_controls() -> None:
    """GET /api/v1/topology should return dependency graph and GET /ui should wire feedback & topology."""
    client = TestClient(app)
    topo_resp = client.get("/api/v1/topology?service=postgresql")
    assert topo_resp.status_code == 200
    payload = topo_resp.json()
    assert "nodes" in payload and "edges" in payload
    assert "dfg" in payload
    assert payload["dfg"]["service"] == "postgresql"

    ui_resp = client.get("/ui")
    assert ui_resp.status_code == 200
    assert "/api/v1/feedback" in ui_resp.text
    assert "/api/v1/topology" in ui_resp.text
    assert "Helpful" in ui_resp.text
