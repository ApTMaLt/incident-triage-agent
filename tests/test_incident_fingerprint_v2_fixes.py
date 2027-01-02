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
