"""Unit tests for GPU 429 backpressure, E2E evaluation metrics, and 30+ case benchmark coverage."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scripts.eval_e2e import compute_e2e_metrics
from src.agent.orchestrator import AgentOrchestrator
from src.api.dependencies import get_agent_orchestrator
from src.api.main import app
from src.core.config import settings
from src.core.exceptions import ModelBusyError


def test_orchestrator_raises_model_busy_when_semaphore_times_out(monkeypatch):
    """When inference semaphore cannot be acquired in time, raise ModelBusyError."""
    from src.agent import orchestrator as orch_module

    monkeypatch.setattr(settings, "inference_queue_timeout_seconds", 0.05)
    assert orch_module._inference_semaphore.acquire(timeout=1.0)
    try:
        orch = AgentOrchestrator()
        with pytest.raises(ModelBusyError):
            orch.analyze_incident("ERROR: database connection failed")
    finally:
        orch_module._inference_semaphore.release()


def test_api_returns_429_with_retry_after_when_model_busy():
    """REST API maps ModelBusyError to HTTP 429 Too Many Requests with Retry-After header."""

    class _BusyOrchestrator:
        def analyze_incident(self, raw_log: str, service: str | None = None, force_slow_path: bool = False):
            raise ModelBusyError(message="Queue full")

    app.dependency_overrides[get_agent_orchestrator] = lambda: _BusyOrchestrator()
    try:
        with TestClient(app) as client:
            response = client.post("/api/v1/analyze", json={"raw_log": "ERROR: timeout"})
            assert response.status_code == 429
            assert response.headers.get("Retry-After")
            assert response.json()["error"] == "ModelBusyError"
    finally:
        app.dependency_overrides.clear()


def test_compute_e2e_metrics():
    """E2E metric helper accurately computes hit rate, abstention rate, and mean latency."""
    sample = [
        {
            "expected_source": "pg.md",
            "runbook_source": "pg.md [Раздел: Remediation]",
            "runbook_relevant": True,
            "latency_seconds": 10.0,
        },
        {
            "expected_source": "docker.md",
            "runbook_source": "Не найден в базе знаний",
            "runbook_relevant": False,
            "latency_seconds": 8.0,
        },
        {
            "expected_source": None,
            "runbook_source": "Не найден в базе знаний",
            "runbook_relevant": False,
            "latency_seconds": 6.0,
        },
        {
            "expected_source": None,
            "runbook_source": "docker.md",
            "runbook_relevant": True,
            "latency_seconds": 12.0,
        },
    ]
    metrics = compute_e2e_metrics(sample)
    assert metrics["runbook_hit_rate"] == pytest.approx(0.5)
    assert metrics["abstention_rate"] == pytest.approx(0.5)
    assert metrics["mean_latency_seconds"] == pytest.approx(9.0)


def test_benchmark_dataset_covers_all_runbooks_and_has_30_plus_cases():
    """Benchmark JSON contains >= 30 cases covering every built-in runbook plus negatives."""
    cases = json.loads((Path("data/benchmark_cases.json")).read_text(encoding="utf-8"))
    assert len(cases) >= 30

    expected_files = {path.name for path in Path("data/runbooks").glob("*.md")}
    covered = {case["expected_source"] for case in cases if case.get("expected_source")}
    assert expected_files.issubset(covered)
    assert sum(1 for case in cases if case.get("expected_source") is None) >= 5
