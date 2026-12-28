"""Unit tests for service-scoped read-only diagnostic probes and secret redaction."""

from src.agent.readonly_probes import format_probe_context, run_readonly_probes


def test_postgres_probe_parses_config_and_activity() -> None:
    """PostgreSQL probe extracts read-only settings and wait states without mutating SQL."""
    captured_cmds: list[list[str]] = []

    def fake_runner(argv: list[str]) -> tuple[bool, str]:
        captured_cmds.append(argv)
        return (
            True,
            "default_transaction_read_only=on\n"
            "statement_timeout=1ms\n"
            "pg_stat_activity:active:Lock=2\n",
        )

    res = run_readonly_probes("postgresql", runner=fake_runner)
    assert res.status == "ok"
    assert res.facts["default_transaction_read_only"] == "on"
    assert res.facts["statement_timeout"] == "1ms"
    assert "active:Lock=2" in res.facts["pg_stat_activity"]
    assert "default_transaction_read_only=on" in format_probe_context(res)
    assert "SELECT" in captured_cmds[0][-1] and "ALTER" not in captured_cmds[0][-1]


def test_redis_probe_redacts_requirepass_and_handles_noauth() -> None:
    """Redis probe MUST convert requirepass to boolean and never expose the raw secret."""
    def fake_with_secret(argv: list[str]) -> tuple[bool, str]:
        if "requirepass" in argv:
            return True, "requirepass\nsuper_secret_pw_123\n"
        if "INFO" in argv:
            return True, "used_memory_human:3.98M\nmaxmemory_human:4.00M\n"
        return True, "maxmemory\n4194304\nmaxmemory-policy\nnoeviction\nmin-replicas-to-write\n1\n"

    res = run_readonly_probes("redis", runner=fake_with_secret)
    assert res.status == "ok"
    assert res.facts["requirepass_enabled"] is True
    assert res.facts["min-replicas-to-write"] == "1"
    assert "super_secret_pw_123" not in str(res.to_dict())
    assert "super_secret_pw_123" not in format_probe_context(res)

    def fake_noauth_zero_exit(argv: list[str]) -> tuple[bool, str]:
        return True, "NOAUTH Authentication required."

    noauth_res = run_readonly_probes("redis", runner=fake_noauth_zero_exit)
    assert noauth_res.status == "ok"
    assert noauth_res.facts["requirepass_enabled"] is True


def test_container_probe_and_unavailable_fallback() -> None:
    """Container probe parses paused/oom_killed flags and falls back cleanly on errors."""
    res = run_readonly_probes("app", runner=lambda _argv: (True, "running|true|false|0\n"))
    assert res.status == "ok"
    assert res.facts["paused"] is True
    assert res.facts["oom_killed"] is False
    assert "paused=True" in format_probe_context(res)

    unavail = run_readonly_probes("nginx", runner=lambda _argv: (False, "No such container"))
    assert unavail.status == "unavailable"
    assert format_probe_context(unavail) == ""


def test_postgres_probe_detects_new_unseen_parameters_and_baseline_drift() -> None:
    """Generalized pg_settings probe catches parameters never hardcoded before."""
    output = (
        "pg_setting|lock_timeout|5s|session|\n"
        "pg_setting|max_connections|50|configuration file|/etc/postgresql/postgresql.conf\n"
        "pg_setting|idle_in_transaction_session_timeout|30s|session|\n"
        "pg_setting|statement_timeout|2s|session|\n"
        "pg_stat_activity:active:Lock=1\n"
    )
    res = run_readonly_probes("postgresql", runner=lambda _argv: (True, output))
    assert res.status == "ok"
    assert res.facts["pg_settings"]["lock_timeout"] == "5s"
    assert res.facts["pg_settings"]["max_connections"] == "50"
    assert res.facts["pg_settings"]["idle_in_transaction_session_timeout"] == "30s"
    assert res.facts["drift_available"] is False
    assert "lock_timeout=5s" in res.summary

    baseline = {
        "lock_timeout": "0",
        "max_connections": "100",
        "idle_in_transaction_session_timeout": "0",
        "statement_timeout": "2s",
    }
    drifted = run_readonly_probes("postgresql", runner=lambda _argv: (True, output), pg_baseline=baseline)
    assert drifted.facts["drift_available"] is True
    drift = drifted.facts["config_drift"]
    assert drift["lock_timeout"] == {"baseline": "0", "current": "5s", "source": "session"}
    assert drift["max_connections"] == {"baseline": "100", "current": "50", "source": "configuration file"}
    assert drift["idle_in_transaction_session_timeout"] == {"baseline": "0", "current": "30s", "source": "session"}
    assert "statement_timeout" not in drift
    assert "lock_timeout: 0 -> 5s" in drifted.summary


def test_postgres_probe_redacts_secret_settings_and_limits_output() -> None:
    """Secret-like pg_settings are masked and large configs are capped."""
    lines = [
        "pg_setting|ssl_passphrase|topsecret|configuration file|/etc/pg.conf",
        "pg_setting|password_encryption|scram-sha-256|configuration file|/etc/pg.conf",
        "pg_setting|api_token|tok_123|session|",
        "pg_setting|shared_secret|shh|session|",
    ]
    lines += [f"pg_setting|param_{i}|value_{i}|session|" for i in range(80)]
    res = run_readonly_probes("postgresql", runner=lambda _argv: (True, "\n".join(lines)))
    dumped = str(res.to_dict())
    assert "topsecret" not in dumped
    assert "tok_123" not in dumped
    assert "shh" not in dumped
    assert res.facts["pg_settings"]["ssl_passphrase"] == "<redacted:set>"
    assert res.facts["pg_settings"]["password_encryption"] == "<redacted:set>"
    assert res.facts["pg_settings_total"] == 84
    assert len(res.facts["pg_settings"]) == 40
    assert len(res.summary) <= 1200


def test_redis_probe_generalized_config_and_baseline_drift() -> None:
    """CONFIG GET * surfaces new parameters and diffs against a baseline."""
    cfg_output = (
        "maxmemory\n4194304\n"
        "maxmemory-policy\nallkeys-lru\n"
        "maxclients\n10000\n"
        "appendonly\nyes\n"
        "min-replicas-to-write\n0\n"
        "requirepass\n\n"
    )

    def fake_runner(argv: list[str]) -> tuple[bool, str]:
        if "INFO" in argv:
            return True, "used_memory_human:3.98M\nmaxmemory_human:4.00M\n"
        return True, cfg_output

    res = run_readonly_probes("redis", runner=fake_runner)
    assert res.status == "ok"
    assert res.facts["maxclients"] == "10000"
    assert res.facts["maxmemory-policy"] == "allkeys-lru"
    assert res.facts["appendonly"] == "yes"
    assert res.facts["requirepass_enabled"] is False
    assert res.facts["drift_available"] is False
    assert res.facts["redis_config"]["maxclients"] == "10000"
    assert "maxclients" not in res.facts or res.facts["maxclients"] == "10000"

    baseline = {"maxclients": "10000", "maxmemory-policy": "noeviction", "appendonly": "no"}
    drifted = run_readonly_probes("redis", runner=fake_runner, redis_baseline=baseline)
    drift = drifted.facts["config_drift"]
    assert drift["maxmemory-policy"] == {"baseline": "noeviction", "current": "allkeys-lru"}
    assert drift["appendonly"] == {"baseline": "no", "current": "yes"}
    assert "maxclients" not in drift
    assert "maxmemory-policy: noeviction -> allkeys-lru" in drifted.summary


def test_redis_probe_redacts_all_secret_keys_and_limits_output() -> None:
    """Redis secrets (requirepass/masterauth/tls-key-file/acl) are never exposed."""
    cfg_output = (
        "requirepass\nsuper_secret_pw_123\n"
        "masterauth\nmaster_pw_456\n"
        "tls-key-file\n/etc/redis/private.key\n"
        "aclfile\n/etc/redis/users.acl\n"
        "auth_token\ntok_789\n"
        "maxclients\n5000\n"
    )
    lines = cfg_output.splitlines()
    for i in range(120):
        lines.extend([f"param_{i}", f"value_{i}"])
    res = run_readonly_probes("redis", runner=lambda argv: (True, "used_memory_human:1M\n") if "INFO" in argv else (True, "\n".join(lines)))
    dumped = str(res.to_dict())
    for secret in ("super_secret_pw_123", "master_pw_456", "/etc/redis/private.key", "/etc/redis/users.acl", "tok_789"):
        assert secret not in dumped
    assert res.facts["requirepass_enabled"] is True
    assert res.facts["redis_config"]["maxclients"] == "5000"
    assert res.facts["redis_config_total"] == 126
    assert len(res.facts["redis_config"]) <= 40
    assert len(res.summary) <= 1200

    baseline = {"requirepass": "old_pw", "maxclients": "5000"}
    drifted = run_readonly_probes(
        "redis",
        runner=lambda argv: (True, "used_memory_human:1M\n") if "INFO" in argv else (True, cfg_output),
        redis_baseline=baseline,
    )
    # Both old and new secrets redact to the same marker, so no secret value is ever diffed.
    assert "requirepass" not in drifted.facts["config_drift"]
    assert "super_secret_pw_123" not in str(drifted.to_dict())
    assert "old_pw" not in str(drifted.to_dict())


def test_redis_probe_noauth_sets_auth_required_without_leaking() -> None:
    """NOAUTH is reported as auth_required=True and never leaks credentials."""
    res = run_readonly_probes("redis", runner=lambda _argv: (True, "NOAUTH Authentication required."))
    assert res.status == "ok"
    assert res.facts["auth_required"] is True
    assert res.facts["requirepass_enabled"] is True
    assert res.facts["drift_available"] is False
    assert "NOAUTH" in res.summary


def test_container_probe_reports_restart_count() -> None:
    """Docker inspect probe includes RestartCount alongside standard state fields."""
    res = run_readonly_probes("app", runner=lambda _argv: (True, "running|false|false|0|3\n"))
    assert res.status == "ok"
    assert res.facts["restart_count"] == 3
    assert "restart_count=3" in res.summary


def test_redis_parser_preserves_empty_values_in_config_get_star() -> None:
    """Empty Redis values (requirepass/masterauth) must not shift subsequent key/value pairs."""
    output = (
        "requirepass\n\n"
        "masterauth\n\n"
        "maxmemory-policy\nallkeys-lru\n"
        "maxclients\n5000\n"
        "appendonly\nyes\n"
    )

    def fake_runner(argv: list[str]) -> tuple[bool, str]:
        if "INFO" in argv:
            return True, "used_memory_human:1M\n"
        return True, output

    res = run_readonly_probes("redis", runner=fake_runner)
    assert res.facts["maxmemory-policy"] == "allkeys-lru"
    assert res.facts["maxclients"] == "5000"
    assert res.facts["appendonly"] == "yes"
    assert res.facts["requirepass_enabled"] is False


def test_capture_baselines_redact_secrets_and_include_all_keys() -> None:
    """Baseline capture helpers return redacted full snapshots for generic drift diffing."""
    from src.agent.readonly_probes import capture_pg_baseline, capture_redis_baseline

    pg_out = (
        "pg_setting|lock_timeout|0|default|\n"
        "pg_setting|ssl_passphrase|topsecret|configuration file|/etc/pg.conf\n"
        "pg_setting|max_connections|20|command line|\n"
    )
    pg_baseline = capture_pg_baseline(runner=lambda _argv: (True, pg_out))
    assert pg_baseline["lock_timeout"] == "0"
    assert pg_baseline["max_connections"] == "20"
    assert pg_baseline["ssl_passphrase"] == "<redacted:set>"
    assert "topsecret" not in str(pg_baseline)

    redis_out = "requirepass\nsecret_pw\nmaxclients\n10000\nappendonly\nno\n"
    redis_baseline = capture_redis_baseline(runner=lambda _argv: (True, redis_out))
    assert redis_baseline["maxclients"] == "10000"
    assert redis_baseline["appendonly"] == "no"
    assert redis_baseline["requirepass"] == "<redacted:set>"
    assert "secret_pw" not in str(redis_baseline)


def test_postgres_drift_includes_source_field() -> None:
    """PG config_drift entries carry the pg_settings source for each changed parameter."""
    output = "pg_setting|lock_timeout|50|database|\n"
    res = run_readonly_probes(
        "postgresql",
        runner=lambda _argv: (True, output),
        pg_baseline={"lock_timeout": "0"},
    )
    assert res.facts["config_drift"]["lock_timeout"] == {
        "baseline": "0",
        "current": "50",
        "source": "database",
    }
