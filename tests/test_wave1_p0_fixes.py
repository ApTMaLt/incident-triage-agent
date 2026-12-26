"""Regression tests for deep audit Wave 1 P0 fixes (#1, #2, #3)."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.agent.orchestrator import AgentOrchestrator
from src.api.dependencies import get_shared_vector_store
from src.api.main import app
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import SCALAR_FEATURE_COUNT
from src.mining.runbook_synthesizer import runbook_synthesizer
from src.rag.runbook_service import runbook_service


def test_p0_1_and_3_live_feedback_synthesis_sanitizes_and_blocks_destructive(tmp_path: Path, monkeypatch) -> None:
    """Real POST /api/v1/feedback synthesis must work without mocking save_and_index, redact secrets, and block destructive commands."""
    feedback_file = tmp_path / "feedback.jsonl"
    runbooks_dir = tmp_path / "runbooks"
    runbooks_dir.mkdir()
    monkeypatch.setattr(settings, "jev_feedback_path", str(feedback_file))
    monkeypatch.setattr(settings, "api_key", "")
    monkeypatch.setattr(runbook_service, "runbooks_dir", runbooks_dir)

    fake_store = MagicMock()
    fake_store.count_unique_runbooks.return_value = 1
    app.dependency_overrides[get_shared_vector_store] = lambda: fake_store
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/v1/feedback",
            json={
                "cleaned_log": "ERROR Authorization: Bearer supersecret999 nginx crash",
                "service_name": "nginx",
                "error_signature": "upstream failed access_token=mysecrettoken",
                "root_cause": "Bad config with password=hunter2",
                "remediation_steps": ["Check config without secret=topsecret"],
                "fix_commands": ["rm -rf /", "systemctl status nginx"],
                "helpful": True,
                "synthesize_runbook": True,
            },
        )
    finally:
        app.dependency_overrides.pop(get_shared_vector_store, None)

    assert resp.status_code == 201
    runbook_file = resp.json()["runbook_file"]
    assert runbook_file.endswith(".md")
    fake_store.replace_source_documents.assert_called_once()

    jsonl_text = feedback_file.read_text(encoding="utf-8")
    assert "supersecret999" not in jsonl_text
    assert "hunter2" not in jsonl_text
    assert "[REDACTED]" in jsonl_text

    md_text = (runbooks_dir / runbook_file).read_text(encoding="utf-8")
    assert "mysecrettoken" not in md_text
    assert "hunter2" not in md_text
    assert "topsecret" not in md_text
    assert "# BLOCKED BY GUARDRAIL (DESTRUCTIVE_BLOCKED): rm -rf /" in md_text
    assert "systemctl status nginx" in md_text


def test_p0_2_slow_path_never_appends_system_after_user(tmp_path: Path, monkeypatch) -> None:
    """SLOW_PATH must embed pre-fetched candidate inside user message and keep strict role ordering."""
    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_confidence_threshold", 0.99)

    arbiter = SREJevArbiter(model_path=tmp_path / "missing.json")
    arbiter.swap_model(
        JevModelArtifact(
            version="test-role-order",
            coef=[0.0] * SCALAR_FEATURE_COUNT,
            intercept=0.0,
            platt_a=1.0,
            platt_b=0.0,
            feature_dim=SCALAR_FEATURE_COUNT,
        )
    )

    seen_roles: list[list[str]] = []
    seen_user_contents: list[str] = []

    def _fake_chat(model, messages, tools=None, format=None):
        seen_roles.append([msg["role"] for msg in messages])
        seen_user_contents.append(messages[1]["content"])
        if tools:
            return {"message": {"role": "assistant", "content": "", "tool_calls": []}}
        return {
            "message": {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "service_name": "kafka",
                        "error_signature": "rebalance timeout",
                        "root_cause": "poll timeout",
                        "severity": "HIGH",
                        "remediation_steps": ["Check logs"],
                        "fix_commands": ["kafka-consumer-groups.sh --describe"],
                        "runbook_relevant": True,
                    }
                ),
            }
        }

    orchestrator = AgentOrchestrator(arbiter=arbiter)
    fake_llm = MagicMock()
    fake_llm.chat.side_effect = _fake_chat
    orchestrator.ollama_client = fake_llm

    fake_match = {
        "matches": [
            {
                "source_file": "kafka_rebalance_timeout.md",
                "title": "Kafka Rebalance Timeout",
                "formatted_source": "kafka_rebalance_timeout.md",
                "runbook_content": "## Remediation\nIncrease max.poll.interval.ms",
                "remediation_content": "## Remediation\nIncrease max.poll.interval.ms",
                "rrf_score": 0.03,
                "bm25_rank": 1,
                "relevance_distance": 0.1,
            }
        ]
    }
    with (
        patch("src.agent.orchestrator.search_knowledge_base", return_value=fake_match),
        patch("src.agent.orchestrator.check_service_health", return_value={"status": "HEALTHY", "host": "127.0.0.1", "port": 9092}),
    ):
        orchestrator.analyze_incident("Kafka rebalance timeout", service="kafka")

    assert seen_roles
    for roles in seen_roles:
        assert roles[0] == "system"
        assert "system" not in roles[1:]
    assert "Pre-fetched runbook candidate from raw log" in seen_user_contents[0]


def test_p0_3_build_markdown_blocks_destructive_commands() -> None:
    """Direct RunbookSynthesizer.build_markdown calls must sanitize secrets and block destructive commands."""
    _, md = runbook_synthesizer.build_markdown(
        service_name="postgres",
        error_signature="error password=secretpass",
        root_cause="bad query",
        remediation_steps=["step 1"],
        fix_commands=["DROP DATABASE prod;", "pg_isready"],
    )
    assert "secretpass" not in md
    assert "# BLOCKED BY GUARDRAIL (DESTRUCTIVE_BLOCKED): DROP DATABASE prod;" in md
    assert "pg_isready" in md
