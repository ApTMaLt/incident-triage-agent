"""Hermetic unit tests for generic secret-safe config-drift rollback rendering."""

from __future__ import annotations

from src.agent.command_guardrail import command_guardrail
from src.agent.execution_templates import render_config_drift_remediations
from src.agent.readonly_probes import ProbeResult
from src.schemas.incident import RiskLevel


def _env() -> dict[str, dict[str, str]]:
    return {
        "postgresql": {"container": "factory-postgres", "user": "app", "database": "shop"},
        "redis": {"container": "factory-redis"},
    }


def test_pg_config_drift_renders_safe_needs_approval_reset() -> None:
    probe = ProbeResult(
        service="postgresql",
        status="ok",
        facts={
            "drift_available": True,
            "config_drift": {
                "lock_timeout": {"baseline": None, "current": "50"},
                "idle_in_transaction_session_timeout": {"baseline": None, "current": "200"},
            },
        },
        summary="drift",
    )
    cmds = render_config_drift_remediations(probe, _env())
    assert cmds == [
        'docker exec factory-postgres psql -U app -d shop -c "ALTER DATABASE shop RESET idle_in_transaction_session_timeout;"',
        'docker exec factory-postgres psql -U app -d shop -c "ALTER DATABASE shop RESET lock_timeout;"',
    ]
    for cmd in cmds:
        assert command_guardrail.classify_command(cmd).risk_level == RiskLevel.NEEDS_APPROVAL


def test_redis_config_drift_restores_baseline_scalar() -> None:
    probe = ProbeResult(
        service="redis",
        status="ok",
        facts={
            "drift_available": True,
            "config_drift": {
                "maxclients": {"baseline": "10000", "current": "5"},
                "timeout": {"baseline": "0", "current": "5"},
            },
        },
        summary="drift",
    )
    cmds = render_config_drift_remediations(probe, _env())
    assert cmds == [
        "docker exec factory-redis redis-cli CONFIG SET maxclients 10000",
        "docker exec factory-redis redis-cli CONFIG SET timeout 0",
    ]
    for cmd in cmds:
        assert command_guardrail.classify_command(cmd).risk_level == RiskLevel.NEEDS_APPROVAL


def test_sensitive_redacted_and_injection_drift_entries_are_rejected() -> None:
    pg_probe = ProbeResult(
        service="postgresql",
        status="ok",
        facts={
            "drift_available": True,
            "config_drift": {
                "password_encryption": {"baseline": "scram-sha-256", "current": "md5"},
                "ssl_key_file": {"baseline": "<redacted:set>", "current": "<redacted:set>"},
                "hba_file": {"baseline": "/etc/pg_hba.conf", "current": "/tmp/evil"},
                "bad; DROP TABLE x": {"baseline": None, "current": "1"},
            },
        },
        summary="bad",
    )
    redis_probe = ProbeResult(
        service="redis",
        status="ok",
        facts={
            "drift_available": True,
            "config_drift": {
                "requirepass": {"baseline": "<redacted:empty>", "current": "<redacted:set>"},
                "masterauth": {"baseline": "abc", "current": "def"},
                "aclfile": {"baseline": "/etc/acl", "current": "/tmp/acl"},
                "maxclients": {"baseline": "100; rm -rf /", "current": "5"},
            },
        },
        summary="bad",
    )
    assert render_config_drift_remediations(pg_probe, _env()) == []
    assert render_config_drift_remediations(redis_probe, _env()) == []


def test_absent_or_unavailable_drift_returns_empty_list() -> None:
    no_baseline = ProbeResult(
        service="postgresql",
        status="ok",
        facts={"drift_available": False, "config_drift": {"lock_timeout": {"baseline": None, "current": "50"}}},
        summary="no baseline",
    )
    empty_drift = ProbeResult(
        service="redis",
        status="ok",
        facts={"drift_available": True, "config_drift": {}},
        summary="clean",
    )
    assert render_config_drift_remediations(no_baseline, _env()) == []
    assert render_config_drift_remediations(empty_drift, _env()) == []
    assert render_config_drift_remediations(None, _env()) == []
