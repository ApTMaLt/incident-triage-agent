"""Tests for runbook metadata round-trip, exemplar fingerprint memory, feedback, and offline eval."""

from __future__ import annotations

import importlib.util
import json
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.agent.command_guardrail import command_guardrail
from src.agent.incident_fingerprint import (
    compare_fingerprints,
    extract_incident_fingerprint,
    fingerprint_from_runbook_metadata,
)
from src.agent.verification_probe import (
    VerificationProbeGate,
    parse_runbook_metadata,
    render_probe_command,
    validate_probe_spec,
)
from src.api.dependencies import get_shared_vector_store
from src.api.main import app
from src.core.config import settings
from src.jev.exemplar_memory import ExemplarMemory
from src.jev.features import EMBEDDING_DIM
from src.mining.runbook_synthesizer import RunbookSynthesizer
from src.rag.runbook_service import RunbookService
from src.rag.vector_store import VectorStoreManager
from src.schemas.incident import RiskLevel

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "verified_fast_path"


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=EMBEDDING_DIM).astype(np.float32)
    vec /= float(np.linalg.norm(vec))
    return vec


def _load_eval_module():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "eval_verified_fast_path.py"
    spec = importlib.util.spec_from_file_location("eval_verified_fast_path", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runbook_service_save_and_index_roundtrips_metadata(tmp_path: Path) -> None:
    service = RunbookService(runbooks_dir=tmp_path)
    fake_store = MagicMock(spec=VectorStoreManager)
    fake_store.count_unique_runbooks.return_value = 1
    content = (
        "# Title: PostgreSQL lock_timeout too low\n\n## Symptoms\n"
        "- Service: `postgresql`\n- Error signature: `LockNotAvailable: lock timeout`\n\n"
        "## Remediation\n1. Restore lock_timeout.\n"
    )
    fingerprint = {
        "service": "postgresql",
        "error_class": "lock_timeout",
        "config_key": "lock_timeout",
    }
    probe = {
        "adapter": "postgresql",
        "target": "shop",
        "query": "SELECT name, setting FROM pg_settings WHERE name = 'lock_timeout'",
        "confirm": {"path": "pg_settings.lock_timeout", "op": "!=", "value": "5000"},
    }
    result = service.save_and_index(
        fake_store,
        "PostgreSQL lock_timeout too low",
        "postgresql_lock_timeout",
        content,
        fingerprint=fingerprint,
        verification_probe=probe,
    )
    assert result["source_file"] == "postgresql_lock_timeout.md"
    saved = (tmp_path / "postgresql_lock_timeout.md").read_text(encoding="utf-8")
    assert "```incident-fingerprint" in saved
    assert "```verification-probe" in saved
    parsed = RunbookService.parse_markdown_file(tmp_path / "postgresql_lock_timeout.md")
    assert parsed["fingerprint"]["config_key"] == "lock_timeout"
    assert parsed["verification_probe"]["adapter"] == "postgresql"
    assert parsed["probe_declared"] is True
    assert parsed["metadata_errors"] == []


def test_runbook_synthesizer_build_markdown_roundtrips_metadata(tmp_path: Path) -> None:
    synth = RunbookSynthesizer()
    fingerprint = {"service": "redis", "error_class": "maxclients", "config_key": "maxclients"}
    probe = {
        "adapter": "redis",
        "target": "cache",
        "command": ["CONFIG", "GET", "maxclients"],
        "confirm": {"path": "maxclients", "op": "exists"},
    }
    title, markdown = synth.build_markdown(
        service_name="redis",
        error_signature="ERR max number of clients reached",
        root_cause="maxclients reached",
        remediation_steps=["Raise maxclients"],
        fix_commands=["redis-cli INFO clients"],
        fingerprint=fingerprint,
        verification_probe=probe,
    )
    assert title.startswith("Auto: redis")
    assert "```incident-fingerprint" in markdown
    assert "```verification-probe" in markdown

    filename = synth.synthesize_draft(
        service_name="redis",
        error_signature="ERR max number of clients reached",
        root_cause="maxclients reached",
        remediation_steps=["Raise maxclients"],
        fix_commands=["redis-cli INFO clients"],
        drafts_dir=tmp_path,
        fingerprint=fingerprint,
        verification_probe=probe,
    )
    parsed = RunbookService.parse_markdown_file(tmp_path / filename)
    assert parsed["fingerprint"]["config_key"] == "maxclients"
    assert parsed["verification_probe"]["adapter"] == "redis"
    assert parsed["metadata_errors"] == []


def test_exemplar_memory_json_and_sqlite_roundtrip_fingerprint(tmp_path: Path) -> None:
    fingerprint = {"service": "postgresql", "error_class": "lock_timeout", "config_key": "lock_timeout"}
    vec = _unit_vec(31)

    json_path = tmp_path / "mem.json"
    json_mem = ExemplarMemory(path=json_path)
    rec = json_mem.add(
        vec,
        runbook_source="postgresql_lock_timeout.md",
        label=1,
        service="postgresql",
        signature="lock timeout",
        fingerprint=fingerprint,
    )
    assert rec is not None and rec.fingerprint is not None
    assert rec.fingerprint["service"] == "postgresql"
    assert rec.fingerprint["config_key"] == "lock_timeout"
    reloaded = ExemplarMemory(path=json_path)
    assert len(reloaded) == 1
    assert reloaded._records[0].fingerprint is not None
    assert reloaded._records[0].fingerprint["config_key"] == "lock_timeout"

    db_path = tmp_path / "mem.db"
    sqlite_mem = ExemplarMemory(path=db_path)
    try:
        sqlite_mem.add(
            vec,
            runbook_source="postgresql_lock_timeout.md",
            label=1,
            service="postgresql",
            signature="lock timeout",
            fingerprint=fingerprint,
        )
        sqlite_reloaded = ExemplarMemory(path=db_path)
        try:
            assert len(sqlite_reloaded) == 1
            assert sqlite_reloaded._records[0].fingerprint is not None
            assert sqlite_reloaded._records[0].fingerprint["config_key"] == "lock_timeout"
        finally:
            sqlite_reloaded.close()
    finally:
        sqlite_mem.close()


def test_exemplar_memory_sqlite_migrates_legacy_schema(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    vec = _unit_vec(32)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE exemplars (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT UNIQUE NOT NULL,
            service TEXT,
            runbook_source TEXT NOT NULL,
            label INTEGER NOT NULL,
            sanitized_signature TEXT NOT NULL,
            embedding_blob BLOB NOT NULL,
            dim INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            source TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        INSERT INTO exemplars
            (id, service, runbook_source, label, sanitized_signature,
             embedding_blob, dim, timestamp, source)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "legacy1",
            "postgresql",
            "postgresql_lock_timeout.md",
            1,
            "lock timeout",
            vec.astype("<f4").tobytes(),
            int(vec.size),
            datetime.now(UTC).isoformat(),
            "human_feedback",
        ),
    )
    conn.commit()
    conn.close()

    mem = ExemplarMemory(path=db_path)
    try:
        assert len(mem) == 1
        assert mem._records[0].fingerprint is None
        conn = sqlite3.connect(db_path)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(exemplars)").fetchall()}
        conn.close()
        assert "fingerprint_json" in columns
    finally:
        mem.close()


def test_exemplar_memory_filters_incompatible_sibling_fingerprints(tmp_path: Path) -> None:
    vec = _unit_vec(33)
    mem = ExemplarMemory(path=tmp_path / "mem.json")
    lock_fp = {"service": "postgresql", "error_class": "lock_timeout", "config_key": "lock_timeout"}
    statement_fp = {"service": "postgresql", "error_class": "statement_timeout", "config_key": "statement_timeout"}
    mem.add(vec, runbook_source="postgresql_lock_timeout.md", label=1, service="postgresql", fingerprint=lock_fp)
    mem.add(vec, runbook_source="postgresql_statement_timeout.md", label=1, service="postgresql", fingerprint=statement_fp)

    lock_match = mem.match(vec, detected_service="postgresql", fingerprint=lock_fp)
    assert lock_match is not None
    assert lock_match.best_pos_source == "postgresql_lock_timeout.md"

    statement_match = mem.match(vec, detected_service="postgresql", fingerprint=statement_fp)
    assert statement_match is not None
    assert statement_match.best_pos_source == "postgresql_statement_timeout.md"

    # Legacy exemplars without a fingerprint remain compatible.
    legacy = ExemplarMemory(path=tmp_path / "legacy.json")
    legacy.add(vec, runbook_source="postgresql_legacy.md", label=1, service="postgresql")
    legacy_match = legacy.match(vec, detected_service="postgresql", fingerprint=lock_fp)
    assert legacy_match is not None
    assert legacy_match.best_pos_source == "postgresql_legacy.md"


def test_feedback_endpoint_persists_incident_fingerprint(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "allow_unauthenticated", True)
    monkeypatch.setattr(settings, "api_key", "")
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(settings, "jev_feedback_path", str(tmp_path / "feedback.jsonl"))

    temp_mem = ExemplarMemory(path=tmp_path / "exemplars.json")

    class _FakeStore:
        def generate_embeddings(self, texts, is_query: bool = False):
            return [_unit_vec(34).tolist() for _ in texts]

    from src.api.routes import feedback as fb_route

    monkeypatch.setattr(fb_route.jev_arbiter, "_exemplar_memory", temp_mem)
    app.dependency_overrides[get_shared_vector_store] = lambda: _FakeStore()
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/v1/feedback",
            json={
                "cleaned_log": "FATAL: LockNotAvailable: canceling statement due to lock timeout on relation items",
                "service_name": "postgresql",
                "error_signature": "LockNotAvailable",
                "root_cause": "lock_timeout drifted",
                "remediation_steps": ["Reset lock_timeout"],
                "fix_commands": [],
                "helpful": False,
                "synthesize_runbook": False,
            },
        )
        assert resp.status_code == 201
        assert len(temp_mem) == 1
        saved = json.loads((tmp_path / "exemplars.json").read_text(encoding="utf-8"))
        fp = saved["exemplars"][0]["fingerprint"]
        assert fp["service"] == "postgresql"
        assert fp["config_key"] == "lock_timeout"
    finally:
        app.dependency_overrides.clear()


def test_eval_script_fixture_modes_and_metrics(tmp_path: Path) -> None:
    module = _load_eval_module()
    rows = module.load_jsonl(FIXTURE_DIR / "episodes.jsonl")
    runbooks_dir = FIXTURE_DIR / "runbooks"

    baseline = module.evaluate_rows(rows, runbooks_dir, mode="baseline")
    assert baseline["total"] == 5
    assert baseline["fast_path_count"] == 5
    assert baseline["correct_fast_path_count"] == 3
    assert baseline["false_fast_path_count"] == 2
    assert baseline["sibling_errors"] == 1
    assert baseline["precision"] == 0.6
    assert baseline["recall"] == 0.75
    assert baseline["recall_labeled"] == 0.75
    assert baseline["fast_path_correct_share"] == 0.75
    assert baseline["recall_baseline_correct"] == 1.0
    assert baseline["baseline_correct_count"] == 3
    assert baseline["lost_from_fast_path_count"] == 0

    fp_only = module.evaluate_rows(rows, runbooks_dir, mode="fingerprint_only")
    assert fp_only["fast_path_count"] < baseline["fast_path_count"]
    assert fp_only["false_fast_path_count"] <= baseline["false_fast_path_count"]
    assert fp_only["lost_correct_answers"] >= 0
    assert "fingerprint_status_counts" in fp_only

    gated = module.evaluate_rows(rows, runbooks_dir, mode="fingerprint+probe")
    assert gated["fast_path_count"] <= fp_only["fast_path_count"]
    assert gated["probe_status_counts"]
    assert "not_declared" in gated["probe_status_counts"]
    assert "confirmed" in gated["probe_status_counts"]
    assert gated["probe_not_declared_share"] >= 0.0
    assert gated["probe_unavailable_share"] >= 0.0

    report = module.evaluate_datasets({"fixture": rows}, runbooks_dir)
    assert set(report["datasets"]["fixture"]["modes"]) == {"baseline", "fingerprint_only", "fingerprint+probe"}
    assert report["policies"]["fingerprint_policy"] == "strict"
    assert "fast_path_correct_share" in report["metric_definitions"]
    assert "SLOW_PATH" in report["metric_definitions"]["lost_from_fast_path_count"]


def test_eval_script_annotated_probe_fixture_confirms_and_contradicts() -> None:
    module = _load_eval_module()
    runbooks_dir = Path(__file__).resolve().parent.parent / "data" / "runbooks_annotated"
    if not runbooks_dir.exists():
        pytest.skip("data/runbooks_annotated is not present")
    rows = module.load_jsonl(FIXTURE_DIR / "annotated_probe_episodes.jsonl")
    assert len(rows) == 100

    baseline = module.evaluate_rows(rows, runbooks_dir, mode="baseline")
    assert baseline["fast_path_count"] == 100
    assert baseline["correct_fast_path_count"] == 100

    fp_only = module.evaluate_rows(rows, runbooks_dir, mode="fingerprint_only")
    assert fp_only["fast_path_count"] == 100
    assert fp_only["blocked_by_fingerprint_count"] == 0

    gated = module.evaluate_rows(rows, runbooks_dir, mode="fingerprint+probe")
    assert gated["fast_path_count"] == 20
    assert gated["correct_fast_path_count"] == 20
    assert gated["fast_path_correct_share"] == 0.2
    assert gated["lost_from_fast_path_count"] == 80
    assert gated["probe_confirmed_fast_path_count"] == 20
    assert gated["unconfirmed_fast_path_count"] == 0
    assert gated["blocked_by_probe_count"] == 80
    assert gated["probe_status_counts"]["confirmed"] == 20
    assert gated["probe_status_counts"]["contradicted"] == 20
    assert gated["probe_status_counts"]["unavailable"] == 20
    assert gated["probe_status_counts"]["timeout"] == 20
    assert gated["probe_status_counts"]["error"] == 20
    assert gated["probe_status_counts"].get("not_evaluated", 0) == 0
    assert gated["probe_scenario_counts"] == {
        "confirmed": 20,
        "contradicted": 20,
        "error": 20,
        "timeout": 20,
        "unavailable": 20,
    }


def test_eval_script_annotated_probe_fixture_policy_comparison() -> None:
    module = _load_eval_module()
    runbooks_dir = Path(__file__).resolve().parent.parent / "data" / "runbooks_annotated"
    if not runbooks_dir.exists():
        pytest.skip("data/runbooks_annotated is not present")
    rows = module.load_jsonl(FIXTURE_DIR / "annotated_probe_episodes.jsonl")

    abstain = module.evaluate_rows(
        rows,
        runbooks_dir,
        mode="fingerprint+probe",
        probe_policy="abstain",
    )
    assert abstain["fast_path_count"] == 20
    assert abstain["blocked_by_probe_count"] == 80
    assert abstain["probe_status_counts"]["unavailable"] == 20
    assert abstain["probe_status_counts"]["timeout"] == 20
    assert abstain["probe_status_counts"]["error"] == 20

    allow = module.evaluate_rows(
        rows,
        runbooks_dir,
        mode="fingerprint+probe",
        probe_policy="allow_unavailable",
    )
    assert allow["fast_path_count"] == 40
    assert allow["correct_fast_path_count"] == 40
    assert allow["fast_path_correct_share"] == 0.4
    assert allow["lost_from_fast_path_count"] == 60
    assert allow["probe_confirmed_fast_path_count"] == 20
    assert allow["unconfirmed_fast_path_count"] == 20
    assert allow["blocked_by_probe_count"] == 60
    assert allow["probe_status_counts"]["confirmed"] == 20
    assert allow["probe_status_counts"]["contradicted"] == 20
    assert allow["probe_status_counts"]["unavailable"] == 20
    assert allow["probe_status_counts"]["timeout"] == 20
    assert allow["probe_status_counts"]["error"] == 20

    alias = module.evaluate_rows(
        rows,
        runbooks_dir,
        mode="fingerprint+probe",
        probe_policy="allow_unverified",
    )
    assert alias["fast_path_count"] == allow["fast_path_count"]
    assert alias["unconfirmed_fast_path_count"] == allow["unconfirmed_fast_path_count"]


def test_runbook_annotation_coverage_and_original_corpus_preserved() -> None:
    project_root = Path(__file__).resolve().parent.parent
    original_dir = project_root / "data" / "runbooks"
    annotated_dir = project_root / "data" / "runbooks_annotated"
    if not annotated_dir.exists():
        pytest.skip("data/runbooks_annotated is not present")

    original_files = sorted(path.name for path in original_dir.glob("*.md"))
    annotated_files = sorted(path.name for path in annotated_dir.glob("*.md"))
    assert len(original_files) == 100
    assert annotated_files == original_files

    metadata_re = re.compile(
        r"```(?:incident-fingerprint|verification-probe)\s*\n.*?```",
        re.IGNORECASE | re.DOTALL,
    )
    for name in annotated_files:
        annotated_content = (annotated_dir / name).read_text(encoding="utf-8")
        metadata = parse_runbook_metadata(annotated_content)
        assert metadata.errors == (), (name, metadata.errors)
        assert metadata.fingerprint is not None, name
        assert metadata.probe_declared is True, name
        assert metadata.verification_probe is not None, name

        stripped = metadata_re.sub("", annotated_content).rstrip()
        original_content = metadata_re.sub("", (original_dir / name).read_text(encoding="utf-8")).rstrip()
        assert stripped == original_content, f"{name} differs outside metadata blocks"


def test_all_annotated_probe_commands_are_safe_readonly() -> None:
    project_root = Path(__file__).resolve().parent.parent
    annotated_dir = project_root / "data" / "runbooks_annotated"
    if not annotated_dir.exists():
        pytest.skip("data/runbooks_annotated is not present")

    checked = 0
    for path in sorted(annotated_dir.glob("*.md")):
        metadata = parse_runbook_metadata(path.read_text(encoding="utf-8"))
        assert metadata.errors == (), (path.name, metadata.errors)
        assert metadata.verification_probe is not None, path.name
        normalized = validate_probe_spec(metadata.verification_probe)
        rendered = render_probe_command(normalized)
        if rendered is not None:
            item = command_guardrail.classify_command(rendered)
            assert item.risk_level == RiskLevel.SAFE_READONLY, (path.name, rendered, item)
        else:
            # Prometheus probes use HTTP, not a shell command; the query must still be non-empty.
            assert normalized["adapter"] == "prometheus"
            assert normalized.get("query")
        checked += 1
    assert checked == 100


def test_sibling_pair_probes_distinguish_hypotheses() -> None:
    project_root = Path(__file__).resolve().parent.parent
    annotated_dir = project_root / "data" / "runbooks_annotated"
    if not annotated_dir.exists():
        pytest.skip("data/runbooks_annotated is not present")

    def _probe(name: str) -> dict:
        metadata = parse_runbook_metadata((annotated_dir / name).read_text(encoding="utf-8"))
        assert metadata.verification_probe is not None
        return metadata.verification_probe

    gate = VerificationProbeGate(adapters={})
    gc_facts = {"stdout": "java.lang.OutOfMemoryError: GC overhead limit exceeded"}
    heap_facts = {"stdout": "java.lang.OutOfMemoryError: Java heap space"}
    bad_gateway_facts = {"stdout": "connect() failed (111: Connection refused) while connecting to upstream"}
    unix_socket_facts = {"stdout": "connect() to unix:/var/run/php-fpm.sock failed (2: No such file or directory)"}
    too_big_header_facts = {"stdout": "upstream sent too big header while reading response header from upstream"}

    cases = [
        ("jvm_gc_overhead_limit_exceeded.md", gc_facts, "confirmed"),
        ("jvm_gc_overhead_limit_exceeded.md", heap_facts, "contradicted"),
        ("jvm_oom_heap_space.md", heap_facts, "confirmed"),
        ("jvm_oom_heap_space.md", gc_facts, "contradicted"),
        ("nginx_502_bad_gateway.md", bad_gateway_facts, "confirmed"),
        ("nginx_502_bad_gateway.md", unix_socket_facts, "contradicted"),
        ("nginx_502_unix_socket_failed.md", unix_socket_facts, "confirmed"),
        ("nginx_502_unix_socket_failed.md", bad_gateway_facts, "contradicted"),
        ("nginx_upstream_too_big_header.md", too_big_header_facts, "confirmed"),
        ("nginx_upstream_too_big_header.md", unix_socket_facts, "contradicted"),
    ]
    for name, facts, expected in cases:
        result = gate.evaluate(_probe(name), facts=facts, probe_declared=True)
        assert result.status == expected, (name, facts, result)


def test_ood_questions_are_blocked_by_probe_or_fingerprint() -> None:
    project_root = Path(__file__).resolve().parent.parent
    annotated_dir = project_root / "data" / "runbooks_annotated"
    if not annotated_dir.exists():
        pytest.skip("data/runbooks_annotated is not present")

    # nginx 413 how-to question: the structural fingerprint collides, but the
    # error-log probe contradicts when no active 413 error is present.
    nginx_log = (
        "Default nginx client_max_body_size\n"
        "I have been getting the nginx error: 413 Request Entity Too Large "
        "I have been able to update my client_max_body_size in the server section "
        "of my nginx.conf file to 20M and this has fixed the issue. "
        "However, what is the default nginx client_max_body_size ?"
    )
    nginx_content = (annotated_dir / "nginx_413_request_entity_too_large.md").read_text(encoding="utf-8")
    nginx_meta = parse_runbook_metadata(nginx_content)
    nginx_fp = fingerprint_from_runbook_metadata(
        nginx_meta.fingerprint,
        nginx_content,
        source_file="nginx_413_request_entity_too_large.md",
    )
    nginx_incident = extract_incident_fingerprint(nginx_log, service="nginx")
    assert compare_fingerprints(nginx_incident, nginx_fp).status == "match"
    gate = VerificationProbeGate(adapters={})
    assert (
        gate.evaluate(
            nginx_meta.verification_probe,
            facts={"stdout": "2026/01/01 [error] client intended to send too large body"},
            probe_declared=True,
        ).status
        == "confirmed"
    )
    assert (
        gate.evaluate(
            nginx_meta.verification_probe,
            facts={"stdout": "2026/01/01 [notice] signal process started"},
            probe_declared=True,
        ).status
        == "contradicted"
    )

    # keycloak login question: the runbook is logout-specific, so the
    # error_class discriminator blocks the login incident.
    keycloak_log = (
        "keycloak Invalid parameter: redirect_uri\n"
        "I am trying to hit an endpoint from my API to authenticate a user from Keycloak, "
        "but it's giving me error Invalid parameter: redirect_uri on the Keycloak page. "
        "I have created my own realm apart from master. Keycloak is running on HTTP."
    )
    keycloak_content = (annotated_dir / "keycloak_invalid_redirect_uri_logout.md").read_text(encoding="utf-8")
    keycloak_meta = parse_runbook_metadata(keycloak_content)
    keycloak_fp = fingerprint_from_runbook_metadata(
        keycloak_meta.fingerprint,
        keycloak_content,
        source_file="keycloak_invalid_redirect_uri_logout.md",
    )
    keycloak_incident = extract_incident_fingerprint(keycloak_log, service="keycloak")
    comparison = compare_fingerprints(keycloak_incident, keycloak_fp)
    assert comparison.status == "mismatch"
    assert comparison.mismatched_field == "error_class"

    logout_log = "Invalid parameter: redirect_uri when calling /realms/shop/protocol/openid-connect/logout"
    logout_incident = extract_incident_fingerprint(logout_log, service="keycloak")
    assert compare_fingerprints(logout_incident, keycloak_fp).status == "match"


def _load_e2e_module():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "eval_verified_fast_path_e2e.py"
    spec = importlib.util.spec_from_file_location("eval_verified_fast_path_e2e", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_e2e_probe_sensitivity_selection_and_aggregation() -> None:
    module = _load_e2e_module()
    rows = module.load_jsonl(FIXTURE_DIR / "episodes.jsonl")
    runbooks_dir = FIXTURE_DIR / "runbooks"

    available = module.compute_probe_decided_cases(
        rows, runbooks_dir, probe_availability=1.0, availability_seed=0
    )
    unavailable = module.compute_probe_decided_cases(
        rows, runbooks_dir, probe_availability=0.0, availability_seed=0
    )
    assert {case["id"] for case in available} == {"lock-1", "statement-1"}
    assert {case["id"] for case in unavailable} == {"lock-1", "statement-1"}
    assert all(case["probe_available"] is True for case in available)
    assert all(case["probe_facts"] for case in available)
    assert all(case["probe_available"] is False for case in unavailable)
    assert all(case["probe_facts"] is None for case in unavailable)

    results = [
        {
            "id": "a",
            "verdict": "EXACT_MATCH",
            "expected_runbook": "postgresql_lock_timeout.md",
            "judged_runbook": "postgresql_lock_timeout.md",
            "execution_route": "FAST_JEV",
            "runbook_source": "postgresql_lock_timeout.md",
            "runbook_relevant": True,
            "probe_available": True,
            "latency_seconds": 0.1,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "estimated_llm_cost_usd": 0.0,
            "error": None,
        },
        {
            "id": "b",
            "verdict": "EXACT_MATCH",
            "expected_runbook": "postgresql_statement_timeout.md",
            "judged_runbook": "postgresql_statement_timeout.md",
            "execution_route": "SLOW_REACT_PM",
            "runbook_source": "postgresql_statement_timeout.md [Раздел: Remediation]",
            "runbook_relevant": True,
            "probe_available": False,
            "latency_seconds": 2.0,
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "estimated_llm_cost_usd": 0.001,
            "error": None,
        },
        {
            "id": "c",
            "verdict": "OOD",
            "expected_runbook": None,
            "judged_runbook": None,
            "execution_route": "SLOW_REACT_PM",
            "runbook_source": "Не найден в базе знаний (эвристический анализ)",
            "runbook_relevant": False,
            "probe_available": False,
            "latency_seconds": 1.0,
            "prompt_tokens": 50,
            "completion_tokens": 20,
            "estimated_llm_cost_usd": 0.0005,
            "error": None,
        },
    ]
    metrics = module.aggregate_results(results)
    assert metrics["executed"] == 3
    assert metrics["route_counts"] == {"FAST_JEV": 1, "SLOW_REACT_PM": 2}
    assert metrics["probe_available_count"] == 1
    assert metrics["probe_unavailable_count"] == 2
    assert metrics["available_fast_path_count"] == 1
    assert metrics["unavailable_slow_path_count"] == 2
    assert metrics["exact_match_cases"] == 2
    assert metrics["pickup_count"] == 2
    assert metrics["pickup_rate"] == 1.0
    assert metrics["ood_cases"] == 1
    assert metrics["ood_abstention_count"] == 1
    assert metrics["ood_abstention_rate"] == 1.0
    assert metrics["total_cost_usd"] == 0.0015


def test_e2e_probe_sensitivity_excludes_ood_rows_with_judged_verdict() -> None:
    module = _load_e2e_module()
    rows = module.load_jsonl(FIXTURE_DIR / "episodes.jsonl")
    runbooks_dir = FIXTURE_DIR / "runbooks"
    base = next(row for row in rows if row.get("id") == "lock-1")
    ood_row = {
        **base,
        "id": "ood-with-fallback",
        "_verdict": "OOD",
        "_judged_runbook": None,
    }
    selected = module.compute_probe_decided_cases(
        rows + [ood_row], runbooks_dir, probe_availability=1.0, availability_seed=0
    )
    assert "ood-with-fallback" not in {case["id"] for case in selected}
    assert {case["id"] for case in selected} == {"lock-1", "statement-1"}


def test_e2e_baseline_arbiter_forces_recorded_fast_path() -> None:
    module = _load_e2e_module()
    from types import SimpleNamespace

    class _RealArbiter:
        active_model = object()
        exemplar_memory = None

        def route(self, embedding, signals, **kwargs):
            return SimpleNamespace(
                route="SLOW_PATH",
                confidence=0.4,
                reason="low_confidence",
                agreement_passed=True,
            )

        def build_fast_path_report(self, *args, **kwargs):
            return "report"

    real = _RealArbiter()
    forced = module._BaselineArbiter(real, force_fast_path=True)
    decision = forced.route([0.0], None)
    assert decision.route == "FAST_PATH"
    assert decision.reason == "baseline_recorded_fast_path"
    assert forced.real_decision.route == "SLOW_PATH"
    assert forced.build_fast_path_report() == "report"

    passthrough = module._BaselineArbiter(real, force_fast_path=False)
    assert passthrough.route([0.0], None).route == "SLOW_PATH"


def test_eval_script_cli_writes_report_and_refuses_overwrite(tmp_path: Path) -> None:
    module = _load_eval_module()
    output = tmp_path / "report.json"
    argv = [
        "--dataset",
        f"fixture={FIXTURE_DIR / 'episodes.jsonl'}",
        "--runbooks-dir",
        str(FIXTURE_DIR / "runbooks"),
        "--output",
        str(output),
    ]
    assert module.main(argv) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert "fixture" in payload["datasets"]
    assert "baseline" in payload["datasets"]["fixture"]["modes"]

    try:
        module.main(argv)
    except SystemExit as exc:
        assert exc.code == 2
    else:  # pragma: no cover
        raise AssertionError("expected overwrite refusal")
