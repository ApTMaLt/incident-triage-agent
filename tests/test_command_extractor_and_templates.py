"""Unit tests for multiline SQL extraction and typed-slot execution templates."""

import json
from pathlib import Path

from src.agent.command_extractor import extract_fenced_commands
from src.agent.execution_templates import (
    parse_execution_templates,
    render_commands,
    render_runbook_templates,
    render_template,
)
from src.agent.report_builder import finalize_report


def _template_markdown(template: dict) -> str:
    return f"## Remediation\n```execution-template\n{json.dumps(template)}\n```\n"


def test_extract_multiline_sql_joins_statements_and_drops_comments() -> None:
    """SQL fences must join multiline statements by ';' and drop -- comments."""
    md = """## Remediation
```sql
-- inspect active sessions
SELECT pid,
       state
FROM pg_stat_activity
WHERE state = 'idle in transaction';

/* terminate blockers */
SELECT pg_terminate_backend(pid)
FROM pg_stat_activity
WHERE pid <> pg_backend_pid();
```
"""
    commands = extract_fenced_commands(md)
    assert commands == [
        "SELECT pid, state FROM pg_stat_activity WHERE state = 'idle in transaction';",
        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE pid <> pg_backend_pid();",
    ]


def test_extract_sql_preserves_comment_markers_inside_string_literals() -> None:
    """Comment stripping must not corrupt SQL string literals."""
    md = "```sql\nSELECT '--not a comment' AS marker;\n```"
    assert extract_fenced_commands(md) == ["SELECT '--not a comment' AS marker;"]


def test_extract_shell_drops_hash_comments_and_preserves_commands() -> None:
    """Shell fences must drop # comments and preserve normal bash commands."""
    md = """```bash
# check memory
redis-cli INFO memory
docker exec factory-redis redis-cli CONFIG SET maxmemory 16mb
```
"""
    assert extract_fenced_commands(md) == [
        "redis-cli INFO memory",
        "docker exec factory-redis redis-cli CONFIG SET maxmemory 16mb",
    ]


def test_extract_shell_joins_backslash_continuations() -> None:
    """Backslash-continued shell commands must be joined into one command."""
    md = """```bash
docker exec factory-postgres psql \\
  -U app -d shop -c "SHOW max_connections;"
```
"""
    assert extract_fenced_commands(md) == [
        'docker exec factory-postgres psql -U app -d shop -c "SHOW max_connections;"'
    ]


def test_typed_slot_template_renders_from_runtime_env() -> None:
    """Valid typed slots render a ready-to-run command from runtime env context."""
    md = _template_markdown(
        {
            "id": "redis_raise_maxmemory",
            "service": "redis",
            "command": "docker exec {container} redis-cli CONFIG SET maxmemory {maxmemory}",
            "slots": {
                "container": {"type": "container_name", "source": "env.redis.container"},
                "maxmemory": {"type": "memory_size", "source": "env.redis.maxmemory"},
            },
        }
    )
    env = {"redis": {"container": "factory-redis", "maxmemory": "16mb"}}
    assert render_commands(md, env_context=env) == [
        "docker exec factory-redis redis-cli CONFIG SET maxmemory 16mb"
    ]


def test_typed_slot_template_refuses_missing_slot() -> None:
    """Missing slot source must refuse rendering instead of emitting a broken command."""
    md = _template_markdown(
        {
            "id": "redis_raise_maxmemory",
            "service": "redis",
            "command": "docker exec {container} redis-cli CONFIG SET maxmemory {maxmemory}",
            "slots": {
                "container": {"type": "container_name", "source": "env.redis.container"},
                "maxmemory": {"type": "memory_size", "source": "env.redis.maxmemory"},
            },
        }
    )
    results = render_runbook_templates(md, env_context={"redis": {"container": "factory-redis"}})
    assert len(results) == 1
    assert results[0].ok is False
    assert "missing slot source" in (results[0].error or "")
    assert render_commands(md, env_context={"redis": {"container": "factory-redis"}}) == []


def test_typed_slot_template_blocks_shell_injection() -> None:
    """Slot values containing shell metacharacters must be rejected."""
    md = _template_markdown(
        {
            "id": "redis_raise_maxmemory",
            "service": "redis",
            "command": "docker exec {container} redis-cli CONFIG SET maxmemory {maxmemory}",
            "slots": {
                "container": {"type": "container_name", "source": "env.redis.container"},
                "maxmemory": {"type": "memory_size", "source": "env.redis.maxmemory"},
            },
        }
    )
    env = {"redis": {"container": "factory-redis; rm -rf /", "maxmemory": "16mb"}}
    results = render_runbook_templates(md, env_context=env)
    assert results[0].ok is False
    assert "forbidden shell metacharacters" in (results[0].error or "")


def test_typed_slot_template_refuses_destructive_blocked_command() -> None:
    """Rendered commands classified DESTRUCTIVE_BLOCKED must be refused."""
    md = _template_markdown(
        {
            "id": "dangerous_cleanup",
            "service": "redis",
            "command": "rm -rf /tmp/{target}",
            "slots": {
                "target": {"type": "identifier", "source": "env.redis.target"},
            },
        }
    )
    template = parse_execution_templates(md)[0]
    result = render_template(template, env_context={"redis": {"target": "cache"}})
    assert result.ok is False
    assert "blocked by guardrail" in (result.error or "")


def test_target_runbooks_have_no_hardcoded_factory_targets_and_render_templates() -> None:
    """Runbook templates must stay environment-agnostic and render from runtime env context."""
    env = {
        "postgresql": {
            "container": "factory-postgres",
            "user": "app",
            "database": "shop",
            "long_query_seconds": 1,
        },
        "redis": {"container": "factory-redis", "maxmemory": "16mb"},
        "nginx": {"container": "factory-nginx", "max_body_size": "10m"},
    }
    for name in (
        "postgresql_pool_exhaustion.md",
        "redis_oom_maxmemory.md",
        "nginx_413_request_entity_too_large.md",
        "postgresql_deadlock_detected.md",
    ):
        markdown = (Path("data/runbooks") / name).read_text(encoding="utf-8")
        assert "factory-" not in markdown
        templates = parse_execution_templates(markdown)
        assert templates, f"{name} must define at least one execution template"
        results = render_runbook_templates(markdown, env_context=env)
        assert all(result.ok for result in results), [result.error for result in results]


def test_runbook_relevant_false_still_yields_no_commands_with_templates() -> None:
    """Rejected runbook must not render execution templates or fallback commands."""
    md = _template_markdown(
        {
            "id": "redis_raise_maxmemory",
            "service": "redis",
            "command": "docker exec {container} redis-cli CONFIG SET maxmemory {maxmemory}",
            "slots": {
                "container": {"type": "container_name", "source": "env.redis.container"},
                "maxmemory": {"type": "memory_size", "source": "env.redis.maxmemory"},
            },
        }
    )
    report = finalize_report(
        {
            "service_name": "redis",
            "error_signature": "Unrelated",
            "root_cause": "Not a runbook incident.",
            "severity": "LOW",
            "remediation_steps": ["No action"],
            "fix_commands": [],
            "runbook_relevant": False,
        },
        matched_runbook_source="redis_oom_maxmemory.md",
        service_health_str=None,
        matched_runbook_content=md,
        env_context={"redis": {"container": "factory-redis", "maxmemory": "16mb"}},
    )
    assert report.runbook_relevant is False
    assert report.fix_commands == []
    assert not any("Execution templates rendered" in step for step in report.agent_steps)


def test_nginx_set_max_body_size_template_guardrail_and_injection_rejection() -> None:
    """nginx_set_max_body_size renders cleanly as NEEDS_APPROVAL and rejects injected memory_size."""
    from src.agent.command_guardrail import command_guardrail
    from src.schemas.incident import RiskLevel

    markdown = (Path("data/runbooks") / "nginx_413_request_entity_too_large.md").read_text(encoding="utf-8")
    templates = [t for t in parse_execution_templates(markdown) if t.id == "nginx_set_max_body_size"]
    assert len(templates) == 1

    ok_res = render_template(templates[0], env_context={"nginx": {"container": "factory-nginx", "max_body_size": "10m"}})
    assert ok_res.ok is True
    assert ok_res.command is not None
    assert "client_max_body_size 10m;" in ok_res.command
    assert "sh -c" not in ok_res.command
    assert command_guardrail.classify_command(ok_res.command).risk_level == RiskLevel.NEEDS_APPROVAL

    bad_res = render_template(
        templates[0],
        env_context={"nginx": {"container": "factory-nginx", "max_body_size": "10m; rm -rf /"}},
    )
    assert bad_res.ok is False
