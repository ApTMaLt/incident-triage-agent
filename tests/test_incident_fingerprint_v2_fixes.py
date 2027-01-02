"""Regression tests for PR #7: safe MISCONF/OOM fingerprinting, config_key compatibility, and promote parity."""

from __future__ import annotations

from pathlib import Path

from src.agent.incident_fingerprint import (
    IncidentFingerprint,
    compare_fingerprints,
    derive_runbook_fingerprint,
    extract_incident_fingerprint,
)
from src.rag.runbook_service import RunbookService


def test_redis_oom_does_not_regress_to_misconf() -> None:
    oom_md = Path("data/runbooks/redis_oom_maxmemory.md").read_text(encoding="utf-8")
    fp = derive_runbook_fingerprint(oom_md, source_file="redis_oom_maxmemory.md")
    assert fp.service == "redis"
    assert fp.error_class == "oom"
    assert fp.is_complete()


def test_redis_misconf_detected_for_runbook_and_live_log() -> None:
    misconf_md = Path("data/runbooks/redis_misconf_rdb_snapshot.md").read_text(encoding="utf-8")
    cand = derive_runbook_fingerprint(misconf_md, source_file="redis_misconf_rdb_snapshot.md")
    assert cand.service == "redis"
    assert cand.error_class == "misconf"
    assert cand.is_complete()

    live = extract_incident_fingerprint(
        "redis.exceptions.ResponseError: MISCONF Redis is configured to save RDB snapshots, "
        "but it is currently not able to persist on disk.",
        service="redis",
    )
    assert live.error_class == "misconf"
    cmp = compare_fingerprints(live, cand)
    assert cmp.status == "match"


def test_compatible_maxmemory_keys_and_strict_sibling_mismatches() -> None:
    inc_oom = IncidentFingerprint(service="redis", error_class="oom", config_key="maxmemory-policy")
    cand_oom = IncidentFingerprint(service="redis", error_class="oom", config_key="maxmemory")
    oom_cmp = compare_fingerprints(inc_oom, cand_oom)
    assert oom_cmp.status == "match"
    assert "config_key" in oom_cmp.matched_fields

    # Strict mismatches remain blocked!
    assert (
        compare_fingerprints(
            IncidentFingerprint(service="postgresql", error_class="lock_timeout", config_key="lock_timeout"),
            IncidentFingerprint(service="postgresql", error_class="lock_timeout", config_key="statement_timeout"),
        ).status
        == "mismatch"
    )
    assert (
        compare_fingerprints(
            IncidentFingerprint(service="redis", error_class="oom", config_key="maxmemory"),
            IncidentFingerprint(service="redis", error_class="oom", config_key="maxclients"),
        ).status
        == "mismatch"
    )
    assert (
        compare_fingerprints(
            IncidentFingerprint(service="nginx", http_code=504, config_key="proxy_read_timeout"),
            IncidentFingerprint(service="nginx", http_code=504, config_key="proxy_connect_timeout"),
        ).status
        == "mismatch"
    )


def test_generic_app_service_does_not_mask_log_service_or_cause_mismatch() -> None:
    fp_with_log_svc = extract_incident_fingerprint(
        'nginx [error] HTTP 413 POST /billing client intended to send too large body: 3145728 bytes',
        service="app",
    )
    assert fp_with_log_svc.service == "nginx"
    assert fp_with_log_svc.http_code == 413

    fp_no_svc = extract_incident_fingerprint(
        "OperationalError: connection refused",
        service="app",
    )
    assert fp_no_svc.service is None
    assert (
        compare_fingerprints(
            IncidentFingerprint(service="app", http_code=413, error_class="request_entity_too_large"),
            IncidentFingerprint(service="nginx", http_code=413, error_class="request_entity_too_large"),
        ).status
        == "mismatch"
    )  # direct dataclass without normalization stays strict; extract_incident_fingerprint strips generic "app"


def test_bind_port_80_and_pg_sequence_out_of_sync_match_cleanly() -> None:
    bind_md = Path("data/runbooks_annotated/nginx_bind_port_80_in_use.md").read_text(encoding="utf-8")
    bind_cand = derive_runbook_fingerprint(bind_md, source_file="nginx_bind_port_80_in_use.md")
    bind_inc = extract_incident_fingerprint(
        "HTTP 500 (15.0 ms): 2026/12/31 17:59:00 [emerg] 435#435: bind() to 0.0.0.0:80 failed (98: Address in use)",
        service="nginx",
    )
    assert bind_inc.error_class == "address_in_use"
    assert compare_fingerprints(bind_inc, bind_cand).status == "match"

    bind_perm = extract_incident_fingerprint(
        "[emerg] 435#435: bind() to 0.0.0.0:80 failed (13: Permission denied)",
        service="nginx",
    )
    assert bind_perm.error_class == "permission_denied"

    bind_addr = extract_incident_fingerprint(
        "[emerg] 435#435: bind() to 0.0.0.0:80 failed (99: Cannot assign requested address)",
        service="nginx",
    )
    assert bind_addr.error_class != "address_in_use"

    seq_md = Path("data/runbooks_annotated/postgresql_sequence_out_of_sync.md").read_text(encoding="utf-8")
    seq_cand = derive_runbook_fingerprint(seq_md, source_file="postgresql_sequence_out_of_sync.md")
    seq_inc = extract_incident_fingerprint(
        'ERROR: duplicate key value violates unique constraint "seq_te0_pkey"\nDETAIL: Key (id)=(1) already exists.',
        service="postgresql",
    )
    assert seq_cand.error_class == "duplicate_key"
    assert seq_inc.error_class == "duplicate_key"
    assert compare_fingerprints(seq_inc, seq_cand).status == "match"

    seq_sqlstate = extract_incident_fingerprint(
        "ERROR: SQLSTATE 23505 duplicate key value violates unique constraint",
        service="postgresql",
    )
    assert seq_sqlstate.error_class == "duplicate_key"
    assert compare_fingerprints(seq_sqlstate, seq_cand).status == "match"


def test_missing_probe_cli_binary_maps_to_unavailable() -> None:
    from src.agent.verification_probe import _runner_failure_observation

    obs = _runner_failure_observation("docker_exec", "error: [Errno 2] No such file or directory: 'docker'", "redacted")
    assert obs.status == "unavailable"
    obs_other = _runner_failure_observation("docker_exec", "error: permission denied on socket", "redacted")
    assert obs_other.status == "error"


def test_fingerprint_veto_policy_blocks_conflicts_and_allows_incomplete() -> None:
    from src.agent.incident_fingerprint import FingerprintComparison, apply_fingerprint_policy

    inc_complete_no_match = FingerprintComparison(
        status="incomplete",
        reason="missing error_class",
        incident_complete=False,
        candidate_complete=True,
    )
    assert apply_fingerprint_policy(inc_complete_no_match, "strict")[0] is False
    assert apply_fingerprint_policy(inc_complete_no_match, "lenient")[0] is False
    assert apply_fingerprint_policy(inc_complete_no_match, "veto") == (True, "incomplete", "missing error_class")

    for hard_status in ("mismatch", "ambiguous", "invalid"):
        comp = FingerprintComparison(status=hard_status, reason=f"blocked_{hard_status}")
        allowed, status, _ = apply_fingerprint_policy(comp, "veto")
        assert allowed is False
        assert status == hard_status

    match = FingerprintComparison(status="match", reason="ok")
    assert apply_fingerprint_policy(match, "veto") == (True, "match", "ok")

    # Both sides incomplete under incomplete_to_assist MUST return False (never fall through to lenient).
    both_inc = FingerprintComparison(
        status="incomplete",
        reason="both incomplete",
        incident_complete=False,
        candidate_complete=False,
    )
    assert apply_fingerprint_policy(both_inc, "incomplete_to_assist") == (False, "incomplete", "both incomplete")
    assert apply_fingerprint_policy(both_inc, "lenient")[0] is True


def test_redis_resource_probes_distinguish_fault_from_healthy_redis() -> None:
    from src.agent.verification_probe import VerificationProbeGate, _parse_redis_output, parse_runbook_metadata

    gate = VerificationProbeGate()

    oom_md = Path("data/runbooks/redis_oom_maxmemory.md").read_text(encoding="utf-8")
    oom_meta = parse_runbook_metadata(oom_md)
    assert oom_meta.verification_probe is not None
    oom_bad = _parse_redis_output("# Memory\nused_memory:950\nmaxmemory:1000\n")
    oom_ok = _parse_redis_output("# Memory\nused_memory:100\nmaxmemory:1000\n")
    assert oom_bad["used_memory_pct"] == 95.0
    assert oom_ok["used_memory_pct"] == 10.0
    assert gate.evaluate(oom_meta.verification_probe, facts=oom_bad, probe_declared=True).status == "confirmed"
    assert gate.evaluate(oom_meta.verification_probe, facts=oom_ok, probe_declared=True).status == "contradicted"

    misconf_md = Path("data/runbooks/redis_misconf_rdb_snapshot.md").read_text(encoding="utf-8")
    misconf_meta = parse_runbook_metadata(misconf_md)
    assert misconf_meta.verification_probe is not None
    mc_bad = _parse_redis_output("# Persistence\nrdb_last_bgsave_status:err\n")
    mc_ok = _parse_redis_output("# Persistence\nrdb_last_bgsave_status:ok\n")
    assert gate.evaluate(misconf_meta.verification_probe, facts=mc_bad, probe_declared=True).status == "confirmed"
    assert gate.evaluate(misconf_meta.verification_probe, facts=mc_ok, probe_declared=True).status == "contradicted"


def test_fast_path_incomplete_to_assist_downgrades_without_running_probe(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from src.agent.fast_path import run_fast_path
    from src.jev.arbiter import RouteDecision

    called = {"assist": False, "fast": False}

    class _FakeArbiter:
        active_model = SimpleNamespace(version="v10.2-test", feature_dim=11, pair_mode=None, requires_reranker=False)
        exemplar_memory = None

        @staticmethod
        def route(*_args, **_kwargs):
            return RouteDecision(
                route="FAST_PATH",
                confidence=0.84,
                reason="calibrated_confidence_and_rrf_agreement",
                agreement_passed=True,
            )

        @staticmethod
        def build_fast_assist_report(**kwargs):
            called["assist"] = True
            called["assist_kwargs"] = kwargs
            return SimpleNamespace(execution_route="FAST_ASSIST", service_name=kwargs["service_name"])

        @staticmethod
        def build_fast_path_report(**kwargs):
            called["fast"] = True
            return SimpleNamespace(execution_route="FAST_JEV", service_name=kwargs["service_name"])

    settings_obj = SimpleNamespace(
        jev_enabled=True,
        jev_exemplar_enabled=False,
        jev_shadow_mode=False,
        jev_shadow_log_path=str(tmp_path / "shadow.jsonl"),
        jev_audit_sample_rate=0.0,
        jev_fingerprint_policy="incomplete_to_assist",
        jev_probe_policy="abstain",
        jev_probe_missing_policy="allow",
    )
    matches = {
        "matches": [
            {
                "source_file": "nginx_504_gateway_timeout.md",
                "title": "Nginx 504",
                "content": "# Nginx 504\n\n## Symptoms\nGateway timeout.\n",
                "rrf_score": 0.032,
                "bm25_rank": 1,
                "relevance_distance": 0.1,
            }
        ]
    }
    gate_info: dict[str, object] = {}
    # Free-text log with no service/error discriminator -> incomplete -> SAFE_READONLY FAST_ASSIST
    report, _conf, _m, route = run_fast_path(
        _FakeArbiter(),
        "clients see intermittent slowness on checkout endpoint",
        "app",
        0.0,
        search_fn=lambda **_kw: matches,
        health_fn=lambda _svc: {"status": "HEALTHY", "host": "127.0.0.1", "port": 80},
        reranker=None,
        settings_obj=settings_obj,
        telemetry_grounded=True,
        gate_info=gate_info,
    )
    assert route == "FAST_ASSIST"
    assert report is not None and report.execution_route == "FAST_ASSIST"
    assert called["assist"] is True and called["fast"] is False
    assert called["assist_kwargs"]["fingerprint_status"] == "incomplete"
    assert called["assist_kwargs"]["incident_fingerprint"] is not None
    assert called["assist_kwargs"]["extra_steps"]
    assert gate_info["downgraded_from"] == "FAST_PATH"
    assert gate_info["fingerprint_status"] == "incomplete"


def test_save_and_index_uses_whole_symptom_dense_when_enabled(tmp_path: Path, monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _FakeStore:
        def generate_embeddings(self, texts, is_query=False, batch_size=None):
            captured["embed_texts"] = list(texts)
            captured["batch_size"] = batch_size
            return [[0.5, 0.5]]

        def replace_source_documents(self, source_file, ids, documents, metadatas, embeddings=None):
            captured["source_file"] = source_file
            captured["ids"] = ids
            captured["documents"] = documents
            captured["embeddings"] = embeddings

        def count_unique_runbooks(self):
            return 101

    monkeypatch.setattr("src.core.config.settings.embedding_whole_runbook", True)
    svc = RunbookService(runbooks_dir=tmp_path)
    res = svc.save_and_index(
        store=_FakeStore(),
        title="Redis TCP Test",
        error_type="redis_tcp_test",
        content="# Redis TCP Test\n\n## Symptoms\nConnection refused.\n\n## Remediation\n```bash\nsudo rm -rf /tmp/never\n```\n",
    )
    assert res["chunks_indexed"] == 1
    assert captured["ids"] == ["runbook_redis_tcp_test_whole"]
    assert captured["batch_size"] == 1
    assert captured["embeddings"] == [[0.5, 0.5]]
    assert "## Remediation" not in str(captured["embed_texts"][0])
    assert "## Remediation" in str(captured["documents"][0])
