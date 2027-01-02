"""Integration tests for the structural fingerprint and verification-probe FAST_PATH gate."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import src.agent.orchestrator as orch_mod
from src.agent.orchestrator import AgentOrchestrator
from src.core.config import settings
from src.core.metrics import metrics_registry
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import V4_NO_EXEMPLAR_FEATURE_COUNT

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "verified_fast_path" / "runbooks"


def _artifact() -> JevModelArtifact:
    return JevModelArtifact(
        version="gate-test",
        model_type="linear",
        coef=[0.0] * V4_NO_EXEMPLAR_FEATURE_COUNT,
        intercept=0.0,
        feature_dim=V4_NO_EXEMPLAR_FEATURE_COUNT,
        tau_hi=0.95,
        tau_lo=0.10,
    )


class _FakeArbiter:
    def __init__(self) -> None:
        self.exemplar_memory = None
        self.active_model = _artifact()

    def route(self, embedding, signals, **kwargs):
        return SimpleNamespace(route="FAST_PATH", confidence=0.99)

    build_fast_path_report = staticmethod(SREJevArbiter.build_fast_path_report)


def _run_fast_path(
    monkeypatch,
    *,
    runbook_content: str,
    source_file: str,
    log: str,
    service: str,
    probe_facts=None,
    fingerprint_policy: str = "strict",
    probe_policy: str = "abstain",
    probe_missing_policy: str = "allow",
):
    monkeypatch.setattr(orch_mod.settings, "jev_enabled", True)
    monkeypatch.setattr(orch_mod.settings, "jev_exemplar_enabled", False)
    monkeypatch.setattr(orch_mod.settings, "jev_fingerprint_policy", fingerprint_policy)
    monkeypatch.setattr(orch_mod.settings, "jev_probe_policy", probe_policy)
    monkeypatch.setattr(orch_mod.settings, "jev_probe_missing_policy", probe_missing_policy)

    matches = [
        {
            "source_file": source_file,
            "title": "Fixture runbook",
            "formatted_source": source_file,
            "runbook_content": runbook_content,
            "remediation_content": runbook_content,
            "matched_content": runbook_content,
            "rrf_score": 0.03,
            "bm25_rank": 1,
            "relevance_distance": 0.1,
        }
    ]
    monkeypatch.setattr(orch_mod, "search_knowledge_base", lambda **kwargs: {"matches": matches})
    monkeypatch.setattr(
        orch_mod,
        "check_service_health",
        lambda target: {"status": "HEALTHY", "host": "127.0.0.1", "port": 5432},
    )

    orch = object.__new__(AgentOrchestrator)
    orch.arbiter = _FakeArbiter()
    gate_info: dict[str, object] = {}
    report, confidence, _, route = orch._try_fast_path(
        log,
        service,
        0.0,
        telemetry_grounded=True,
        probe_facts=probe_facts,
        gate_info=gate_info,
    )
    return report, confidence, route, gate_info


def _lock_runbook() -> str:
    return (FIXTURE_DIR / "postgresql_lock_timeout.md").read_text(encoding="utf-8")


def _statement_runbook() -> str:
    return (FIXTURE_DIR / "postgresql_statement_timeout.md").read_text(encoding="utf-8")


def _nginx_runbook() -> str:
    return (FIXTURE_DIR / "nginx_504_gateway_timeout.md").read_text(encoding="utf-8")


LOCK_LOG = "FATAL: LockNotAvailable: canceling statement due to lock timeout on relation items"


def test_gate_confirmed_allows_fast_path_and_populates_report(monkeypatch) -> None:
    metrics_registry.reset()
    report, _, route, gate_info = _run_fast_path(
        monkeypatch,
        runbook_content=_lock_runbook(),
        source_file="postgresql_lock_timeout.md",
        log=LOCK_LOG,
        service="postgresql",
        probe_facts={"pg_settings": {"lock_timeout": "50"}},
    )
    assert route == "FAST_PATH"
    assert report is not None
    assert report.execution_route.value == "FAST_JEV"
    assert report.fingerprint_status == "match"
    assert report.probe_status == "confirmed"
    assert report.probe_reason
    assert report.incident_fingerprint is not None
    assert report.incident_fingerprint["service"] == "postgresql"
    assert any("Fingerprint gate: match" in step for step in report.agent_steps)
    assert any("Verification probe: confirmed" in step for step in report.agent_steps)
    assert gate_info["fingerprint_status"] == "match"
    assert gate_info["probe_status"] == "confirmed"
    prom = metrics_registry.render_prometheus()
    assert 'fingerprint_gate_total{status="match"} 1' in prom
    assert 'verification_probe_gate_total{status="confirmed"} 1' in prom


def test_gate_contradicted_blocks_fast_path(monkeypatch) -> None:
    metrics_registry.reset()
    report, _, route, gate_info = _run_fast_path(
        monkeypatch,
        runbook_content=_lock_runbook(),
        source_file="postgresql_lock_timeout.md",
        log=LOCK_LOG,
        service="postgresql",
        probe_facts={"pg_settings": {"lock_timeout": "5000"}},
    )
    assert report is None
    assert route == "SAFE_ABSTAIN"
    assert gate_info["probe_status"] == "contradicted"
    assert "contradicted" in str(gate_info["blocked_reason"])
    assert 'verification_probe_gate_total{status="contradicted"} 1' in metrics_registry.render_prometheus()


def test_gate_unavailable_abstain_degrades_and_allow_unavailable_passes(monkeypatch) -> None:
    metrics_registry.reset()
    report, _, route, gate_info = _run_fast_path(
        monkeypatch,
        runbook_content=_lock_runbook(),
        source_file="postgresql_lock_timeout.md",
        log=LOCK_LOG,
        service="postgresql",
        probe_facts=None,
        probe_policy="abstain",
    )
    assert report is None
    assert route == "SLOW_PATH"
    assert gate_info["probe_status"] == "unavailable"

    report2, _, route2, gate_info2 = _run_fast_path(
        monkeypatch,
        runbook_content=_lock_runbook(),
        source_file="postgresql_lock_timeout.md",
        log=LOCK_LOG,
        service="postgresql",
        probe_facts=None,
        probe_policy="allow_unavailable",
    )
    assert route2 == "FAST_PATH"
    assert report2 is not None
    assert report2.probe_status == "unavailable"
    assert gate_info2["probe_status"] == "unavailable"
    prom = metrics_registry.render_prometheus()
    assert 'verification_probe_gate_total{status="unavailable"} 2' in prom
    assert 'verification_probe_gate_total{status="unverified"}' not in prom


def test_gate_timeout_and_error_always_block_even_with_allow_unavailable(monkeypatch) -> None:
    import src.agent.verification_probe as probe_mod
    from src.agent.verification_probe import ProbeObservation

    for failure in ("timeout", "error"):
        class _FailingAdapter:
            name = "postgresql"

            def __init__(self, status: str) -> None:
                self.status = status

            def available(self) -> bool:
                return True

            def run(self, spec):
                return ProbeObservation(self.status, {}, f"fake {self.status}")

        monkeypatch.setattr(
            probe_mod,
            "default_adapters",
            lambda _failure=failure, **kwargs: {"postgresql": _FailingAdapter(_failure)},
        )
        metrics_registry.reset()
        report, _, route, gate_info = _run_fast_path(
            monkeypatch,
            runbook_content=_lock_runbook(),
            source_file="postgresql_lock_timeout.md",
            log=LOCK_LOG,
            service="postgresql",
            probe_facts=None,
            probe_policy="allow_unavailable",
        )
        assert report is None
        assert route == "SLOW_PATH"
        assert gate_info["probe_status"] == failure
        assert f'verification_probe_gate_total{{status="{failure}"}} 1' in metrics_registry.render_prometheus()


def test_gate_not_declared_allow_and_abstain(monkeypatch) -> None:
    metrics_registry.reset()
    report, _, route, gate_info = _run_fast_path(
        monkeypatch,
        runbook_content=_nginx_runbook(),
        source_file="nginx_504_gateway_timeout.md",
        log="HTTP 504 Gateway Time-out from nginx upstream",
        service="nginx",
        probe_missing_policy="allow",
    )
    assert route == "FAST_PATH"
    assert report is not None
    assert report.probe_status == "not_declared"
    assert gate_info["probe_status"] == "not_declared"

    report2, _, route2, gate_info2 = _run_fast_path(
        monkeypatch,
        runbook_content=_nginx_runbook(),
        source_file="nginx_504_gateway_timeout.md",
        log="HTTP 504 Gateway Time-out from nginx upstream",
        service="nginx",
        probe_missing_policy="abstain",
    )
    assert report2 is None
    assert route2 == "SLOW_PATH"
    assert gate_info2["probe_status"] == "not_declared"


def test_fingerprint_mismatch_blocks_sibling_runbook(monkeypatch) -> None:
    metrics_registry.reset()
    report, _, route, gate_info = _run_fast_path(
        monkeypatch,
        runbook_content=_statement_runbook(),
        source_file="postgresql_statement_timeout.md",
        log=LOCK_LOG,
        service="postgresql",
        probe_facts={"pg_settings": {"statement_timeout": "100"}},
    )
    assert report is None
    assert route == "SAFE_ABSTAIN"
    assert gate_info["fingerprint_status"] == "mismatch"
    assert "config_key mismatch" in str(gate_info["fingerprint_reason"])
    assert 'fingerprint_gate_total{status="mismatch"} 1' in metrics_registry.render_prometheus()


def test_fingerprint_incomplete_lenient_vs_strict(monkeypatch) -> None:
    metrics_registry.reset()
    minimal = "## Remediation\n1. Restart the service\n"
    # Complete incident + incomplete candidate: tightened lenient blocks it.
    report, _, route, gate_info = _run_fast_path(
        monkeypatch,
        runbook_content=minimal,
        source_file="postgresql_unknown.md",
        log=LOCK_LOG,
        service="postgresql",
        fingerprint_policy="lenient",
    )
    assert report is None
    assert route == "SAFE_ABSTAIN"
    assert gate_info["fingerprint_status"] == "incomplete"

    report2, _, route2, gate_info2 = _run_fast_path(
        monkeypatch,
        runbook_content=minimal,
        source_file="postgresql_unknown.md",
        log=LOCK_LOG,
        service="postgresql",
        fingerprint_policy="strict",
    )
    assert report2 is None
    assert route2 == "SAFE_ABSTAIN"
    assert gate_info2["fingerprint_status"] == "incomplete"

    # Both sides incomplete: lenient allows, strict still blocks.
    vague_log = "Service is slow and users complain"
    report3, _, route3, gate_info3 = _run_fast_path(
        monkeypatch,
        runbook_content=minimal,
        source_file="postgresql_unknown.md",
        log=vague_log,
        service="postgresql",
        fingerprint_policy="lenient",
    )
    assert route3 == "FAST_PATH"
    assert report3 is not None
    assert report3.fingerprint_status == "incomplete"
    assert gate_info3["fingerprint_status"] == "incomplete"

    report4, _, route4, gate_info4 = _run_fast_path(
        monkeypatch,
        runbook_content=minimal,
        source_file="postgresql_unknown.md",
        log=vague_log,
        service="postgresql",
        fingerprint_policy="strict",
    )
    assert report4 is None
    assert route4 == "SAFE_ABSTAIN"
    assert gate_info4["fingerprint_status"] == "incomplete"


def test_invalid_fingerprint_block_fails_closed(monkeypatch) -> None:
    metrics_registry.reset()
    invalid = (
        "# Title: Broken\n\n## Remediation\n1. Do it\n\n"
        "```incident-fingerprint\n{not json}\n```\n"
    )
    report, _, route, gate_info = _run_fast_path(
        monkeypatch,
        runbook_content=invalid,
        source_file="postgresql_broken.md",
        log=LOCK_LOG,
        service="postgresql",
    )
    assert report is None
    assert route == "SAFE_ABSTAIN"
    assert gate_info["fingerprint_status"] == "invalid"


def test_full_pipeline_smoke_with_fixture_runbook_and_fake_adapter(monkeypatch) -> None:
    """analyze_incident returns FAST_JEV using a fixture runbook and a fake probe adapter."""
    import src.agent.verification_probe as probe_mod
    from src.agent.verification_probe import ProbeObservation

    class _FakePostgresAdapter:
        name = "postgresql"

        def available(self) -> bool:
            return True

        def run(self, spec):
            return ProbeObservation(
                status="ok",
                facts={"pg_settings": {"lock_timeout": "50"}},
                summary="fake adapter ok",
            )

    monkeypatch.setattr(
        probe_mod,
        "default_adapters",
        lambda **kwargs: {"postgresql": _FakePostgresAdapter()},
    )
    monkeypatch.setattr(orch_mod.settings, "jev_enabled", True)
    monkeypatch.setattr(orch_mod.settings, "jev_exemplar_enabled", False)
    monkeypatch.setattr(orch_mod.settings, "jev_fingerprint_policy", "strict")
    monkeypatch.setattr(orch_mod.settings, "jev_probe_policy", "abstain")
    monkeypatch.setattr(orch_mod.settings, "jev_probe_missing_policy", "allow")

    runbook = _lock_runbook()
    matches = [
        {
            "source_file": "postgresql_lock_timeout.md",
            "title": "PostgreSQL lock_timeout too low",
            "formatted_source": "postgresql_lock_timeout.md",
            "runbook_content": runbook,
            "remediation_content": runbook,
            "matched_content": runbook,
            "rrf_score": 0.03,
            "bm25_rank": 1,
            "relevance_distance": 0.1,
        }
    ]
    monkeypatch.setattr(orch_mod, "search_knowledge_base", lambda **kwargs: {"matches": matches})
    monkeypatch.setattr(
        orch_mod,
        "check_service_health",
        lambda target: {"status": "HEALTHY", "host": "127.0.0.1", "port": 5432},
    )

    orchestrator = AgentOrchestrator(arbiter=_FakeArbiter())
    report = orchestrator.analyze_incident(LOCK_LOG, service="postgresql")
    assert report.execution_route.value == "FAST_JEV"
    assert report.fingerprint_status == "match"
    assert report.probe_status == "confirmed"
    assert report.incident_fingerprint is not None
    assert report.incident_fingerprint["config_key"] == "lock_timeout"
    assert report.probe_reason


def test_gate_reads_metadata_from_runbook_file_when_retrieved_content_lacks_it(monkeypatch, tmp_path) -> None:
    """Metadata blocks live in the Source chunk; the gate must load them from the runbook file."""
    from src.rag.runbook_service import runbook_service

    runbook = _lock_runbook()
    # Simulate retriever output: matched Symptoms + Remediation only, no metadata blocks.
    retrieved_without_metadata = runbook.split("```incident-fingerprint")[0]
    assert "incident-fingerprint" not in retrieved_without_metadata
    assert "verification-probe" not in retrieved_without_metadata

    (tmp_path / "postgresql_lock_timeout.md").write_text(runbook, encoding="utf-8")
    monkeypatch.setattr(runbook_service, "runbooks_dir", tmp_path)

    report, _, route, gate_info = _run_fast_path(
        monkeypatch,
        runbook_content=retrieved_without_metadata,
        source_file="postgresql_lock_timeout.md",
        log=LOCK_LOG,
        service="postgresql",
        probe_facts={"pg_settings": {"lock_timeout": "50"}},
    )
    assert route == "FAST_PATH"
    assert report is not None
    assert gate_info["fingerprint_status"] == "match"
    assert gate_info["probe_status"] == "confirmed"


def test_probe_policy_defaults_are_documented_values() -> None:
    assert settings.jev_fingerprint_policy == "incomplete_to_assist"
    assert settings.jev_probe_policy == "abstain"
    assert settings.jev_probe_missing_policy == "allow"
    assert settings.jev_probe_enabled is True
    assert settings.jev_probe_timeout_seconds == 3.0
