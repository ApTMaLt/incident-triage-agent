"""Regression tests for post-v1.2.0 production hardening review items."""

from pathlib import Path
from unittest.mock import patch

import yaml
from fastapi.testclient import TestClient

from src.agent.orchestrator import AgentOrchestrator
from src.api.main import app
from src.core.config import settings
from src.core.metrics import metrics_registry
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import SCALAR_FEATURE_COUNT


def test_dockerfile_and_compose_hardening() -> None:
    """Dockerfile must copy jev_models and event_logs; compose must avoid overlapping data mounts."""
    root = Path(__file__).resolve().parent.parent
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY data/jev_models/ data/jev_models/" in dockerfile
    assert "COPY data/event_logs/ data/event_logs/" in dockerfile

    compose = yaml.safe_load((root / "docker-compose.yml").read_text(encoding="utf-8"))
    api_volumes = compose["services"]["api"]["volumes"]
    assert "./data:/app/data" in api_volumes
    assert "./data/chroma_db:/app/data/chroma_db" not in api_volumes
    assert "./data/runbooks:/app/data/runbooks" not in api_volumes


def test_api_key_enforced_on_analyze_incidents_approvals_and_topology(monkeypatch) -> None:
    """When API_KEY is set, expensive and sensitive endpoints must reject unauthenticated requests."""
    monkeypatch.setattr(settings, "api_key", "prod-secret-key")
    client = TestClient(app)

    assert client.post("/api/v1/analyze", json={"raw_log": "ERROR test failure"}).status_code == 401
    assert client.get("/api/v1/incidents").status_code == 401
    assert client.get("/api/v1/approvals").status_code == 401
    assert client.get("/api/v1/topology").status_code == 401

    assert client.get("/api/v1/topology", headers={"X-API-Key": "prod-secret-key"}).status_code == 200


def _get_duration_count() -> int:
    for line in metrics_registry.render_prometheus().splitlines():
        if line.startswith("inference_duration_seconds_count "):
            return int(line.split()[1])
    return 0


def test_fast_path_skips_embedding_and_records_duration_metric(tmp_path: Path, monkeypatch) -> None:
    """8-feature FAST_PATH must not call generate_embeddings and must record inference duration."""
    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_confidence_threshold", 0.5)

    arbiter = SREJevArbiter(model_path=tmp_path / "missing.json")
    arbiter.swap_model(
        JevModelArtifact(
            version="test-8",
            coef=[2.0] * SCALAR_FEATURE_COUNT,
            intercept=1.0,
            platt_a=1.0,
            platt_b=0.0,
            feature_dim=SCALAR_FEATURE_COUNT,
        )
    )
    orchestrator = AgentOrchestrator(arbiter=arbiter)
    before = _get_duration_count()

    fake_match = {
        "matches": [
            {
                "source_file": "postgresql_pool_exhaustion.md",
                "title": "PostgreSQL Pool Exhaustion",
                "formatted_source": "postgresql_pool_exhaustion.md",
                "runbook_content": "## Remediation\n```bash\nsystemctl status postgresql\n```",
                "remediation_content": "## Remediation\n```bash\nsystemctl status postgresql\n```",
                "rrf_score": 0.03,
                "bm25_rank": 1,
                "relevance_distance": 0.1,
            }
        ]
    }
    with (
        patch("src.agent.orchestrator.search_knowledge_base", return_value=fake_match),
        patch("src.agent.orchestrator.check_service_health", return_value={"status": "HEALTHY", "host": "127.0.0.1", "port": 5432}),
        patch("src.agent.tools.get_vector_store") as mock_store,
    ):
        report = orchestrator.analyze_incident("FATAL: remaining connection slots", service="postgresql")

    assert report.execution_route.value == "FAST_JEV"
    mock_store.assert_not_called()
    after = _get_duration_count()
    assert after == before + 1
