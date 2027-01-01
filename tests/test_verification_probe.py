"""Tests for runbook metadata parsing, read-only probe adapters, and the probe gate."""

import json

import pytest

from src.agent.verification_probe import (
    DockerExecAdapter,
    KubernetesExecAdapter,
    PostgresqlAdapter,
    ProbeObservation,
    ProbeSpecError,
    PrometheusAdapter,
    RedisAdapter,
    VerificationProbeGate,
    apply_probe_policy,
    evaluate_condition,
    evaluate_probe_conditions,
    parse_runbook_metadata,
    redact_facts,
    render_metadata_blocks,
    validate_probe_spec,
    validate_readonly_argv,
    validate_readonly_redis,
    validate_readonly_sql,
)


def _probe_block(spec: dict) -> str:
    return "```verification-probe\n" + json.dumps(spec) + "\n```"


def test_parse_runbook_metadata_valid_missing_and_invalid_json() -> None:
    valid = (
        "# Title: test\n\n"
        "```incident-fingerprint\n"
        '{"service": "postgresql", "config_key": "lock_timeout"}\n'
        "```\n\n"
        + _probe_block(
            {
                "adapter": "postgresql",
                "target": "shop",
                "query": "SELECT name, setting FROM pg_settings WHERE name = 'lock_timeout'",
                "confirm": {"path": "pg_settings.lock_timeout", "op": "!=", "value": "5000"},
            }
        )
    )
    metadata = parse_runbook_metadata(valid)
    assert metadata.fingerprint == {"service": "postgresql", "config_key": "lock_timeout"}
    assert metadata.probe_declared is True
    assert metadata.verification_probe is not None
    assert metadata.errors == ()

    missing = parse_runbook_metadata("# Title: plain runbook\n\n## Remediation\n1. Do it")
    assert missing.fingerprint is None
    assert missing.verification_probe is None
    assert missing.probe_declared is False
    assert missing.errors == ()

    invalid = parse_runbook_metadata("```verification-probe\n{not json}\n```")
    assert invalid.probe_declared is True
    assert invalid.verification_probe is None
    assert invalid.errors


def test_validate_probe_spec_rejects_unknown_op_empty_query_and_dangerous_command() -> None:
    with pytest.raises(ProbeSpecError):
        validate_probe_spec(
            {
                "adapter": "postgresql",
                "target": "shop",
                "query": "SELECT 1",
                "confirm": {"path": "x", "op": "eval", "value": "1"},
            }
        )
    with pytest.raises(ProbeSpecError):
        validate_probe_spec(
            {
                "adapter": "postgresql",
                "target": "shop",
                "query": "   ",
                "confirm": {"path": "x", "op": "exists"},
            }
        )
    with pytest.raises(ProbeSpecError):
        validate_probe_spec(
            {
                "adapter": "docker_exec",
                "container": "pg",
                "argv": ["bash", "-c", "rm -rf /"],
                "confirm": {"path": "x", "op": "exists"},
            }
        )
    with pytest.raises(ProbeSpecError):
        validate_probe_spec(
            {
                "adapter": "redis",
                "target": "cache",
                "command": ["FLUSHALL"],
                "confirm": {"path": "x", "op": "exists"},
            }
        )


def test_readonly_sql_redis_and_argv_allowlist() -> None:
    assert validate_readonly_sql("SELECT 1") == "SELECT 1"
    assert validate_readonly_sql("SHOW lock_timeout;") == "SHOW lock_timeout"
    assert validate_readonly_sql("EXPLAIN SELECT 1") == "EXPLAIN SELECT 1"
    for bad in ("DELETE FROM users", "SELECT 1; DROP TABLE users", "SELECT pg_terminate_backend(1)"):
        with pytest.raises(ProbeSpecError):
            validate_readonly_sql(bad)

    assert validate_readonly_redis(["CONFIG", "GET", "maxclients"]) == ["CONFIG", "GET", "maxclients"]
    assert validate_readonly_redis("INFO clients") == ["INFO", "clients"]
    for bad in (["FLUSHALL"], ["CONFIG", "SET", "maxclients", "10"], ["GET", "a;b"]):
        with pytest.raises(ProbeSpecError):
            validate_readonly_redis(bad)

    assert validate_readonly_argv(["psql", "-c", "SELECT 1"]) == ["psql", "-c", "SELECT 1"]
    assert validate_readonly_argv(["redis-cli", "INFO"]) == ["redis-cli", "INFO"]
    assert validate_readonly_argv(["nginx", "-T"]) == ["nginx", "-T"]
    for bad in (["bash", "-c", "ls"], ["rm", "-rf", "/"], ["psql", "-c", "DELETE FROM users"]):
        with pytest.raises(ProbeSpecError):
            validate_readonly_argv(bad)


def test_guardrail_classifies_wrapped_readonly_exec_and_blocks_mutating() -> None:
    from src.agent.command_guardrail import command_guardrail
    from src.schemas.incident import RiskLevel

    assert command_guardrail.classify_command("docker exec app ps -ef").risk_level == RiskLevel.SAFE_READONLY
    assert (
        command_guardrail.classify_command("docker exec app redis-cli INFO memory").risk_level
        == RiskLevel.SAFE_READONLY
    )
    assert (
        command_guardrail.classify_command("kubectl exec -n default app -- cat /etc/resolv.conf").risk_level
        == RiskLevel.SAFE_READONLY
    )
    assert (
        command_guardrail.classify_command("docker exec app redis-cli CONFIG SET maxclients 10").risk_level
        == RiskLevel.NEEDS_APPROVAL
    )
    assert (
        command_guardrail.classify_command("kubectl exec -n default app -- sh -c id").risk_level
        == RiskLevel.DESTRUCTIVE_BLOCKED
    )


def test_adapters_with_fake_runner_and_http() -> None:
    calls: list[list[str]] = []

    def runner(argv: list[str]) -> tuple[bool, str]:
        calls.append(argv)
        return True, "lock_timeout|50\nstatement_timeout|30000"

    docker = DockerExecAdapter(runner=runner)
    obs = docker.run(
        {
            "adapter": "docker_exec",
            "container": "pg-main",
            "argv": ["psql", "-c", "SELECT 1"],
        }
    )
    assert obs.status == "ok"
    assert obs.facts["lock_timeout"] == "50"
    assert calls[-1][:3] == ["docker", "exec", "pg-main"]

    pg = PostgresqlAdapter(runner=runner)
    obs_pg = pg.run(
        {
            "adapter": "postgresql",
            "dsn": "postgresql://app:secret@db/shop",
            "query": "SELECT name, setting FROM pg_settings",
        }
    )
    assert obs_pg.status == "ok"
    assert "secret" not in obs_pg.raw_redacted

    redis = RedisAdapter(runner=lambda argv: (True, "maxclients\n100"))
    obs_redis = redis.run({"adapter": "redis", "url": "redis://cache:6379", "command": ["CONFIG", "GET", "maxclients"]})
    assert obs_redis.status == "ok"

    k8s = KubernetesExecAdapter(runner=lambda argv: (True, "ready=true"))
    obs_k8s = k8s.run(
        {
            "adapter": "kubernetes_exec",
            "namespace": "prod",
            "pod": "pg-0",
            "argv": ["psql", "-c", "SELECT 1"],
        }
    )
    assert obs_k8s.status == "ok"

    prom = PrometheusAdapter(
        http_get=lambda url, params: (200, {"status": "success", "data": {"result": [{"value": [1, "42"]}]}})
    )
    obs_prom = prom.run({"adapter": "prometheus", "url": "http://prom:9090", "query": "up"})
    assert obs_prom.status == "ok"
    assert obs_prom.facts["value"] == "42"


def test_adapter_unavailable_does_not_crash() -> None:
    obs = DockerExecAdapter(runner=lambda argv: (False, "container not found")).run(
        {"adapter": "docker_exec", "container": "missing", "argv": ["psql", "-c", "SELECT 1"]}
    )
    assert obs.status == "unavailable"
    assert "container not found" in obs.summary


def test_redaction_for_facts_summary_and_raw_redacted() -> None:
    facts = redact_facts(
        {
            "password": "supersecret",
            "nested": {"api_key": "abc123", "safe": "value"},
            "dsn": "postgresql://user:pass@host/db",
        }
    )
    assert facts["password"] == "<redacted:set>"
    assert facts["nested"]["api_key"] == "<redacted:set>"
    assert facts["nested"]["safe"] == "value"
    assert "pass" not in facts["dsn"]

    obs = ProbeObservation(
        status="ok",
        facts={"token": "tok-123"},
        summary="token=tok-123",
        raw_redacted="password=supersecret",
    )
    serialized = json.dumps(obs.to_dict())
    assert "tok-123" not in serialized
    assert "supersecret" not in serialized


def test_probe_output_redacts_redis_config_and_pg_settings_secrets() -> None:
    redis_output = (
        "requirepass\nredis-secret-value\n"
        "masterauth\nmaster-secret-value\n"
        "maxmemory\n100mb"
    )
    redis = RedisAdapter(runner=lambda argv: (True, redis_output))
    obs = redis.run(
        {
            "adapter": "redis",
            "url": "redis://cache:6379",
            "command": ["CONFIG", "GET", "*"],
        }
    )
    assert obs.status == "ok"
    assert obs.facts["requirepass"] == "<redacted:set>"
    assert obs.facts["masterauth"] == "<redacted:set>"
    assert obs.facts["maxmemory"] == "100mb"
    serialized = json.dumps(obs.to_dict())
    assert "redis-secret-value" not in serialized
    assert "master-secret-value" not in serialized

    pg_output = (
        "ssl_passphrase_command|cat /run/secrets/pg-pass\n"
        "primary_conninfo|host=db password=pg-secret-value\n"
        "lock_timeout|50"
    )
    pg = PostgresqlAdapter(runner=lambda argv: (True, pg_output))
    obs_pg = pg.run(
        {
            "adapter": "postgresql",
            "dsn": "postgresql://app:secret@db/shop",
            "query": "SELECT name, setting FROM pg_settings",
        }
    )
    assert obs_pg.status == "ok"
    assert obs_pg.facts["ssl_passphrase_command"] == "<redacted:set>"
    assert obs_pg.facts["lock_timeout"] == "50"
    serialized_pg = json.dumps(obs_pg.to_dict())
    assert "pg-secret-value" not in serialized_pg
    assert "pg-pass" not in serialized_pg


def test_evaluate_condition_all_ops_and_missing_path() -> None:
    facts = {"a": {"b": 5}, "text": "hello world", "items": ["x", "y"], "flag": True}
    assert evaluate_condition({"path": "a.b", "op": "==", "value": 5}, facts)
    assert evaluate_condition({"path": "a.b", "op": "!=", "value": 6}, facts)
    assert evaluate_condition({"path": "a.b", "op": ">", "value": 4}, facts)
    assert evaluate_condition({"path": "a.b", "op": "<", "value": 6}, facts)
    assert evaluate_condition({"path": "a.b", "op": ">=", "value": 5}, facts)
    assert evaluate_condition({"path": "a.b", "op": "<=", "value": 5}, facts)
    assert evaluate_condition({"path": "text", "op": "contains", "value": "world"}, facts)
    assert evaluate_condition({"path": "a.b", "op": "exists"}, facts)
    assert evaluate_condition({"path": "missing.path", "op": "not_exists"}, facts)
    assert evaluate_condition({"path": "a.b", "op": "in", "value": [4, 5]}, facts)
    assert evaluate_condition({"path": "a.b", "op": "not_in", "value": [1, 2]}, facts)
    assert not evaluate_condition({"path": "missing.path", "op": "==", "value": 1}, facts)
    assert not evaluate_condition({"path": "missing.path", "op": "exists"}, facts)


def test_evaluate_probe_conditions_confirm_only_and_contradict_only() -> None:
    confirm_only = {"confirm": {"path": "x", "op": "==", "value": 1}}
    assert evaluate_probe_conditions(confirm_only, {"x": 1})[0] == "confirmed"
    assert evaluate_probe_conditions(confirm_only, {"x": 2})[0] == "contradicted"

    contradict_only = {"contradict": {"path": "x", "op": "==", "value": 1}}
    assert evaluate_probe_conditions(contradict_only, {"x": 1})[0] == "contradicted"
    assert evaluate_probe_conditions(contradict_only, {"x": 2})[0] == "confirmed"


def test_gate_uses_supplied_facts_or_fake_adapter() -> None:
    spec = {
        "adapter": "postgresql",
        "target": "shop",
        "query": "SELECT name, setting FROM pg_settings WHERE name = 'lock_timeout'",
        "confirm": {"path": "pg_settings.lock_timeout", "op": "!=", "value": "5000"},
        "contradict": {"path": "pg_settings.lock_timeout", "op": "==", "value": "5000"},
    }
    gate = VerificationProbeGate(adapters={})
    confirmed = gate.evaluate(spec, facts={"pg_settings": {"lock_timeout": "50"}})
    assert confirmed.status == "confirmed"
    contradicted = gate.evaluate(spec, facts={"pg_settings": {"lock_timeout": "5000"}})
    assert contradicted.status == "contradicted"
    unavailable = gate.evaluate(spec, facts=None)
    assert unavailable.status == "unavailable"

    class _FakeAdapter:
        name = "postgresql"

        def available(self) -> bool:
            return True

        def run(self, spec: dict) -> ProbeObservation:
            return ProbeObservation("ok", {"pg_settings": {"lock_timeout": "50"}}, "ok")

    live_gate = VerificationProbeGate(adapters={"postgresql": _FakeAdapter()})
    live = live_gate.evaluate(spec, facts=None)
    assert live.status == "confirmed"

    not_declared = gate.evaluate(None, probe_declared=False)
    assert not_declared.status == "not_declared"

    invalid = gate.evaluate(spec, metadata_errors=("invalid verification-probe: bad op",), probe_declared=True)
    assert invalid.status == "invalid"


def test_apply_probe_policy_matrix() -> None:
    from src.agent.verification_probe import ProbeGateResult

    assert apply_probe_policy(ProbeGateResult("confirmed", "ok"), policy="abstain", missing_policy="allow")[0] is True
    assert apply_probe_policy(ProbeGateResult("contradicted", "no"), policy="abstain", missing_policy="allow")[0] is False
    assert apply_probe_policy(ProbeGateResult("invalid", "bad"), policy="allow_unavailable", missing_policy="allow")[0] is False
    assert apply_probe_policy(ProbeGateResult("unavailable", "down"), policy="abstain", missing_policy="allow")[0] is False
    allowed, status, _ = apply_probe_policy(
        ProbeGateResult("unavailable", "down"),
        policy="allow_unavailable",
        missing_policy="allow",
    )
    assert allowed is True and status == "unavailable"
    # timeout/error are never allowed, even under allow_unavailable.
    for failure in ("timeout", "error"):
        assert apply_probe_policy(
            ProbeGateResult(failure, failure),
            policy="allow_unavailable",
            missing_policy="allow",
        )[0] is False
    # Deprecated alias maps to allow_unavailable.
    alias_allowed, alias_status, _ = apply_probe_policy(
        ProbeGateResult("unavailable", "down"),
        policy="allow_unverified",
        missing_policy="allow",
    )
    assert alias_allowed is True and alias_status == "unavailable"
    assert apply_probe_policy(ProbeGateResult("not_declared", "none"), policy="abstain", missing_policy="allow")[0] is True
    assert apply_probe_policy(ProbeGateResult("not_declared", "none"), policy="abstain", missing_policy="abstain")[0] is False


def test_render_metadata_blocks_roundtrip() -> None:
    blocks = render_metadata_blocks(
        fingerprint={"service": "postgresql", "config_key": "lock_timeout"},
        verification_probe={
            "adapter": "postgresql",
            "target": "shop",
            "query": "SELECT 1",
            "confirm": {"path": "x", "op": "exists"},
        },
    )
    metadata = parse_runbook_metadata("# Title\n" + blocks)
    assert metadata.fingerprint == {"service": "postgresql", "config_key": "lock_timeout"}
    assert metadata.verification_probe is not None
    assert metadata.errors == ()
