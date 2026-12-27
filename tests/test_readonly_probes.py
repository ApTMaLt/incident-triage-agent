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
