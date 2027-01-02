"""Tests for z_col/z_row, auxiliary signals, hard drift/cascade guards, FAST_ASSIST, and CPU ablation."""

import json
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from scripts.eval_jev_cpu_upgrades import run_ablation
from src.agent.orchestrator import AgentOrchestrator
from src.api.dependencies import get_agent_orchestrator
from src.api.main import app
from src.core.config import Settings, settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.exemplar_memory import ExemplarMemory
from src.jev.features import (
    AuxRoutingSignals,
    RetrievalSignals,
    compute_qa_question_score,
    compute_z_col,
    compute_z_row,
    extract_guard_and_aux_signals,
)
from src.schemas.incident import AnalyzeRequest, ExecutionRoute, RiskLevel


def test_artifact_bg_stats_and_tau_assist_roundtrip():
    """runbook_bg_stats and tau_assist round-trip cleanly and are omitted when None."""
    legacy = JevModelArtifact(version="legacy", coef=[0.0] * 11, intercept=0.0, feature_dim=11)
    d_legacy = legacy.to_dict()
    assert "runbook_bg_stats" not in d_legacy
    assert "tau_assist" not in d_legacy

    rich = JevModelArtifact(
        version="rich",
        coef=[0.0] * 11,
        intercept=0.0,
        feature_dim=11,
        runbook_bg_stats={"nginx_502.md": [0.58, 0.08]},
        tau_assist=0.55,
    )
    loaded = JevModelArtifact.from_dict(rich.to_dict())
    assert loaded.runbook_bg_stats == {"nginx_502.md": [0.58, 0.08]}
    assert loaded.tau_assist == 0.55


def test_z_col_z_row_and_qa_signals():
    """Hub runbook gets lower z_col; degenerate sigma falls back to 0.0; Q&A outscores crash logs."""
    stats = {
        "nginx_502.md": [0.58, 0.08],
        "redis_wrongtype.md": [0.30, 0.06],
        "degenerate.md": [0.40, 0.0001],
    }
    assert compute_z_col(0.70, "redis_wrongtype.md", stats) > compute_z_col(0.70, "nginx_502.md", stats)
    assert compute_z_col(0.70, "missing.md", stats) == 0.0
    assert compute_z_col(0.70, "degenerate.md", stats) == 0.0
    assert compute_z_col(0.70, "nginx_502.md", None) == 0.0
    assert compute_z_row(0.85, [0.4, 0.45, 0.5]) > 1.0
    assert compute_z_row(0.85, [0.4]) == 0.0

    q_score = compute_qa_question_score("How do I configure nginx proxy_read_timeout? Best practice?")
    log_score = compute_qa_question_score("2026-12-01T10:00:00Z ERROR nginx 504 Gateway Time-out")
    assert q_score > log_score

    aux = extract_guard_and_aux_signals(
        "ERROR: proxy_read_timeout hit 504",
        [
            {
                "source_file": "nginx_504.md",
                "relevance_distance": 0.2,
                "runbook_content": "# Title: Nginx 504\n- Error signature: `504 Gateway Time-out`\n",
            }
        ],
        detected_service="nginx",
        bg_stats={"nginx_504.md": [0.4, 0.1]},
        config_drift_keys=["proxy_read_timeout"],
        cascade_upstream_detected=False,
        l1_source_type=1,
    )
    assert aux.exact_error_code_match == 1.0
    assert aux.has_unmatched_config_drift == 1.0
    assert aux.l1_source_type == 1


def test_hard_safety_guards_block_drift_and_cascade(tmp_path, monkeypatch):
    """Unmatched config drift and upstream cascade always block FAST_PATH even at sim=1.0 or p=0.98."""
    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_sim_threshold", 0.90)

    vec = np.ones(8, dtype=np.float32)
    mem = ExemplarMemory(path=tmp_path / "ex.json", embedding_dim=8)
    mem.add(vec, runbook_source="nginx_504.md", label=1, service="nginx", signature="504")
    arbiter = SREJevArbiter(model_path=tmp_path / "none.json", exemplar_memory=mem)
    arbiter.swap_model(JevModelArtifact(version="high", coef=[0.0] * 11, intercept=4.0, feature_dim=11, tau_hi=0.70))

    d_drift = arbiter.route(
        vec,
        RetrievalSignals(service_match=1.0, bm25_hit=1.0),
        top_source="nginx_504.md",
        detected_service="nginx",
        aux_signals=AuxRoutingSignals(has_unmatched_config_drift=1.0),
    )
    assert d_drift.route == "SAFE_ABSTAIN"
    assert d_drift.reason == "config_drift_unmatched_blocked"

    d_cascade = arbiter.route(
        vec,
        RetrievalSignals(service_match=1.0, bm25_hit=1.0),
        top_source="nginx_504.md",
        detected_service="nginx",
        aux_signals=AuxRoutingSignals(cascade_upstream_detected=1.0),
    )
    assert d_cascade.route == "SAFE_ABSTAIN"
    assert d_cascade.reason == "cascade_upstream_blocked"


def test_fast_assist_routing_readonly_filter_and_force_slow_path(tmp_path, monkeypatch):
    """FAST_ASSIST activates only when enabled, strips mutating/destructive commands, and yields to force_slow_path."""
    fresh = Settings(_env_file=None)
    assert fresh.jev_assist_enabled is False
    assert fresh.jev_assist_threshold == 0.55
    assert AnalyzeRequest(raw_log="ERROR something failed").force_slow_path is False

    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_enabled", False)
    monkeypatch.setattr(settings, "jev_assist_threshold", 0.55)
    monkeypatch.setattr(settings, "jev_shadow_mode", False)

    arbiter = SREJevArbiter(model_path=tmp_path / "none.json", exemplar_memory=None)
    # intercept=0.5 => sigmoid(0.5) ~= 0.6225 (inside [0.55, 0.75))
    arbiter.swap_model(JevModelArtifact(version="gray", coef=[0.0] * 11, intercept=0.5, feature_dim=11, tau_hi=0.75))

    monkeypatch.setattr(settings, "jev_assist_enabled", False)
    assert arbiter.route(np.zeros(0, dtype=np.float32), RetrievalSignals(bm25_hit=1.0)).route == "SLOW_PATH"

    monkeypatch.setattr(settings, "jev_assist_enabled", True)
    dec = arbiter.route(np.zeros(0, dtype=np.float32), RetrievalSignals(bm25_hit=1.0))
    assert dec.route == "FAST_ASSIST"
    # Without retrieval agreement (bm25_hit=0, rrf_margin=0), FAST_ASSIST must NOT fire.
    dec_no_agree = arbiter.route(np.zeros(0, dtype=np.float32), RetrievalSignals(bm25_hit=0.0, rrf_margin=0.0))
    assert dec_no_agree.route == "SLOW_PATH"

    match = {
        "source_file": "nginx_504.md",
        "title": "Nginx 504",
        "formatted_source": "nginx_504.md",
        "bm25_rank": 1,
        "rrf_score": 0.03,
        "runbook_content": (
            "## Remediation\n```bash\n"
            "journalctl -u nginx -n 50\n"
            "systemctl restart nginx\n"
            "rm -rf /var/log/*\n"
            "```"
        ),
        "remediation_content": (
            "## Remediation\n```bash\n"
            "journalctl -u nginx -n 50\n"
            "systemctl restart nginx\n"
            "rm -rf /var/log/*\n"
            "```"
        ),
    }
    assist_report = arbiter.build_fast_assist_report(
        service_name="nginx",
        error_signature="504 Gateway Time-out",
        top_match=match,
        confidence=0.62,
        processing_time_sec=0.05,
        raw_log="504 Gateway Time-out",
    )
    assert assist_report.execution_route == ExecutionRoute.FAST_ASSIST
    assert assist_report.fix_commands == ["journalctl -u nginx -n 50"]
    assert all(c.risk_level == RiskLevel.SAFE_READONLY for c in assist_report.evaluated_commands)
    assert assist_report.dangerous_commands == []

    # Verify API force_slow_path=true bypasses run_fast_path completely.
    orchestrator = AgentOrchestrator(arbiter=arbiter)
    monkeypatch.setattr(settings, "allow_unauthenticated", True)
    monkeypatch.setattr(settings, "api_key", "")
    app.dependency_overrides[get_agent_orchestrator] = lambda: orchestrator
    try:
        client = TestClient(app)
        slow_payload = {
            "service_name": "nginx",
            "error_signature": "504 Gateway Time-out",
            "root_cause": "Deep LLM analysis",
            "severity": "HIGH",
            "remediation_steps": ["Check upstream"],
            "fix_commands": ["systemctl status nginx"],
            "runbook_relevant": True,
        }
        with (
            patch("src.agent.orchestrator.search_knowledge_base", return_value={"matches": [match]}),
            patch("src.agent.orchestrator.check_service_health", return_value={"status": "HEALTHY", "host": "127.0.0.1", "port": 80}),
            patch.object(orchestrator, "_request_structured_report", return_value=slow_payload),
        ):
            r_fast = client.post("/api/v1/analyze", json={"raw_log": "ERROR 504 Gateway Time-out", "service": "nginx"})
            assert r_fast.status_code == 200
            assert r_fast.json()["execution_route"] == "FAST_ASSIST"

            r_forced = client.post(
                "/api/v1/analyze",
                json={"raw_log": "ERROR 504 Gateway Time-out", "service": "nginx", "force_slow_path": True},
            )
            assert r_forced.status_code == 200
            assert r_forced.json()["execution_route"] == "SLOW_REACT_PM"
    finally:
        app.dependency_overrides.clear()


def test_cpu_ablation_harness_outputs_metrics(tmp_path):
    """eval_jev_cpu_upgrades.run_ablation computes recall, wrb_fp, and fpr_upper_95 across all variants."""
    rows = [
        {"gold_runbook": "redis_wrongtype.md", "top_source": "redis_wrongtype.md", "p_base": 0.65, "z_col": 5.0, "z_row": 2.0, "signature_match": True},
        {"gold_runbook": "nginx_504.md", "top_source": "nginx_504.md", "p_base": 0.62, "exemplar_sim_norm": 0.94, "exemplar_source_match": True},
        {"gold_runbook": None, "top_source": "nginx_504.md", "p_base": 0.80, "has_unmatched_config_drift": True},
        {"gold_runbook": None, "top_source": "docker_137.md", "p_base": 0.30},
    ]
    res = run_ablation(rows)
    assert res["n_rows"] == 4
    assert set(res["variants"]) == {"baseline", "z_col_z_row", "aux_signals", "entity_norm"}
    assert res["variants"]["aux_signals"]["ood_fp"] == 0
    assert res["variants"]["entity_norm"]["recall"] == 0.5
    assert res["variants"]["entity_norm"]["assist_tp"] == 1
    assert 0.0 < res["variants"]["entity_norm"]["fpr_upper_95"] <= 1.0
    assert json.dumps(res)
