"""Regression tests for API key enforcement and FAST_PATH metric accounting."""

from pathlib import Path
from unittest.mock import patch

import pytest

from src.agent.orchestrator import AgentOrchestrator
from src.core.config import settings
from src.core.metrics import metrics_registry
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import SCALAR_FEATURE_COUNT


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        ("POST", "/api/v1/analyze", {"raw_log": "ERROR test failure"}),
        ("GET", "/api/v1/incidents", None),
        ("GET", "/api/v1/approvals", None),
        ("GET", "/api/v1/topology", None),
    ],
)
def test_calling_protected_endpoint_without_api_key_returns_401(
    api_client,
    monkeypatch,
    method: str,
    path: str,
    payload: dict | None,
) -> None:
    """When API_KEY is configured, unauthenticated calls return 401 while valid key passes."""
    monkeypatch.setattr(settings, "api_key", "prod-secret-key")
    resp = api_client.request(method, path, json=payload)
    assert resp.status_code == 401
    if method == "GET" and path == "/api/v1/topology":
        assert api_client.get(path, headers={"X-API-Key": "prod-secret-key"}).status_code == 200
        assert api_client.get(path, headers={"Authorization": "Bearer prod-secret-key"}).status_code == 200


def _get_duration_count() -> int:
    for line in metrics_registry.render_prometheus().splitlines():
        if line.startswith("inference_duration_seconds_count "):
            return int(line.split()[1])
    return 0


def test_analyzing_incident_on_fast_path_skips_embedding_and_records_metric(tmp_path: Path, monkeypatch) -> None:
    """8-feature FAST_JEV path does not call generate_embeddings and increments duration count."""
    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_confidence_threshold", 0.5)
    monkeypatch.setattr(settings, "jev_probe_policy", "allow_unavailable")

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
                "runbook_content": (
                    "## Remediation\n```bash\nsystemctl status postgresql\n```\n\n"
                    "```incident-fingerprint\n"
                    '{"service": "postgresql", "error_class": "maxclients", '
                    '"log_template": "postgresql connection pool exhaustion"}\n'
                    "```"
                ),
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
    assert _get_duration_count() == before + 1
