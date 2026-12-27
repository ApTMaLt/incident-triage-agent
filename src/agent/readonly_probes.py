"""Service-scoped, strictly read-only diagnostic probes with secret redaction."""

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

ProbeRunner = Callable[[list[str]], tuple[bool, str]]

_DEFAULT_CONTAINERS: dict[str, str] = {
    "postgresql": "factory-postgres",
    "redis": "factory-redis",
    "app": "factory-app",
    "nginx": "factory-nginx",
}


@dataclass(frozen=True)
class ProbeResult:
    """Structured outcome of a read-only diagnostic inspection probe."""

    service: str
    status: str  # "ok" | "unavailable" | "error"
    facts: dict[str, Any]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "service": self.service,
            "status": self.status,
            "facts": dict(self.facts),
            "summary": self.summary,
        }


def _default_runner(argv: list[str]) -> tuple[bool, str]:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=5)
        combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return proc.returncode == 0, combined
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)


def _probe_postgres(container: str, runner: ProbeRunner) -> ProbeResult:
    sql = (
        "SELECT 'default_transaction_read_only=' || current_setting('default_transaction_read_only') "
        "UNION ALL SELECT 'statement_timeout=' || current_setting('statement_timeout') "
        "UNION ALL SELECT 'pg_stat_activity:' || COALESCE(state,'none') || ':' "
        "|| COALESCE(wait_event_type,'none') || '=' || count(*)::text "
        "FROM pg_stat_activity GROUP BY state, wait_event_type;"
    )
    ok, output = runner(
        [
            "docker", "exec",
            "-e", "PGOPTIONS=-c statement_timeout=2000",
            container, "psql", "-U", "app", "-d", "shop", "-At", "-c", sql,
        ]
    )
    if not ok or not output.strip():
        return ProbeResult("postgresql", "unavailable", {}, f"PostgreSQL probe unavailable: {output[:120]}")

    facts: dict[str, Any] = {"pg_stat_activity": []}
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line.startswith("default_transaction_read_only="):
            facts["default_transaction_read_only"] = line.split("=", 1)[1].strip()
        elif line.startswith("statement_timeout="):
            facts["statement_timeout"] = line.split("=", 1)[1].strip()
        elif line.startswith("pg_stat_activity:"):
            facts["pg_stat_activity"].append(line.removeprefix("pg_stat_activity:"))

    summary = (
        f"PostgreSQL config: default_transaction_read_only={facts.get('default_transaction_read_only', 'unknown')}, "
        f"statement_timeout={facts.get('statement_timeout', 'unknown')}; "
        f"activity={', '.join(facts['pg_stat_activity'][:6]) or 'none'}"
    )
    return ProbeResult("postgresql", "ok", facts, summary)


def _parse_redis_config_pairs(text: str) -> dict[str, str]:
    tokens = [line.strip() for line in text.splitlines() if line.strip()]
    pairs: dict[str, str] = {}
    for idx in range(0, len(tokens) - 1, 2):
        pairs[tokens[idx].lower()] = tokens[idx + 1]
    return pairs


def _probe_redis(container: str, runner: ProbeRunner) -> ProbeResult:
    ok_cfg, out_cfg = runner(
        ["docker", "exec", container, "redis-cli", "CONFIG", "GET", "maxmemory", "maxmemory-policy", "min-replicas-to-write"]
    )
    # redis-cli can exit with code 0 even when stdout reports NOAUTH Authentication required.
    if "NOAUTH" in out_cfg.upper():
        return ProbeResult(
            "redis",
            "ok",
            {"requirepass_enabled": True, "auth_error": "NOAUTH"},
            "Redis probe: requirepass_enabled=true (server rejected unauthenticated CONFIG GET with NOAUTH)",
        )
    if not ok_cfg:
        return ProbeResult("redis", "unavailable", {}, f"Redis probe unavailable: {out_cfg[:120]}")

    cfg = _parse_redis_config_pairs(out_cfg)
    facts: dict[str, Any] = {
        "maxmemory": cfg.get("maxmemory", "unknown"),
        "maxmemory-policy": cfg.get("maxmemory-policy", "unknown"),
        "min-replicas-to-write": cfg.get("min-replicas-to-write", "unknown"),
    }

    # Check requirepass presence as boolean ONLY — never store or return the password string.
    ok_pw, out_pw = runner(["docker", "exec", container, "redis-cli", "CONFIG", "GET", "requirepass"])
    if "NOAUTH" in out_pw.upper():
        facts["requirepass_enabled"] = True
    elif ok_pw:
        pw_pairs = _parse_redis_config_pairs(out_pw)
        facts["requirepass_enabled"] = bool(pw_pairs.get("requirepass", "").strip())

    ok_mem, out_mem = runner(["docker", "exec", container, "redis-cli", "INFO", "memory"])
    if ok_mem:
        for line in out_mem.splitlines():
            if line.startswith(("used_memory:", "used_memory_human:", "maxmemory_human:")):
                key, val = line.split(":", 1)
                facts[key.strip()] = val.strip()

    summary = (
        f"Redis config: used_memory={facts.get('used_memory_human', facts.get('used_memory', 'unknown'))}, "
        f"maxmemory={facts.get('maxmemory_human', facts.get('maxmemory', 'unknown'))}, "
        f"policy={facts.get('maxmemory-policy')}, min-replicas-to-write={facts.get('min-replicas-to-write')}, "
        f"requirepass_enabled={facts.get('requirepass_enabled', 'unknown')}"
    )
    return ProbeResult("redis", "ok", facts, summary)


def _probe_container(service: str, container: str, runner: ProbeRunner) -> ProbeResult:
    ok, output = runner(
        [
            "docker", "inspect",
            "--format", "{{.State.Status}}|{{.State.Paused}}|{{.State.OOMKilled}}|{{.State.ExitCode}}",
            container,
        ]
    )
    if not ok or "|" not in output:
        return ProbeResult(service, "unavailable", {}, f"Container probe unavailable: {output[:120]}")
    parts = [part.strip() for part in output.splitlines()[0].split("|")]
    if len(parts) < 4:
        return ProbeResult(service, "error", {}, f"Unexpected inspect output: {output[:120]}")
    status_val, paused_raw, oom_raw, exit_raw = parts[:4]
    facts = {
        "container": container,
        "status": status_val,
        "paused": paused_raw.lower() == "true",
        "oom_killed": oom_raw.lower() == "true",
        "exit_code": int(exit_raw) if exit_raw.isdigit() else exit_raw,
    }
    summary = (
        f"Container {container}: status={facts['status']}, paused={facts['paused']}, "
        f"oom_killed={facts['oom_killed']}, exit_code={facts['exit_code']}"
    )
    return ProbeResult(service, "ok", facts, summary)


def run_readonly_probes(
    service: str | None,
    *,
    container_map: dict[str, str] | None = None,
    runner: ProbeRunner | None = None,
) -> ProbeResult:
    """Run strictly read-only inspection probes scoped to the localized service."""
    if not service:
        return ProbeResult("unknown", "unavailable", {}, "No localized service for read-only probe")
    svc = service.strip().lower()
    if svc in {"postgres", "pg", "psycopg"}:
        svc = "postgresql"
    containers = container_map or _DEFAULT_CONTAINERS
    container = containers.get(svc)
    if not container:
        return ProbeResult(svc, "unavailable", {}, f"No probe adapter configured for service={svc}")
    active_runner = runner or _default_runner
    if svc == "postgresql":
        return _probe_postgres(container, active_runner)
    if svc == "redis":
        return _probe_redis(container, active_runner)
    return _probe_container(svc, container, active_runner)


def format_probe_context(probe: ProbeResult | dict[str, Any] | None) -> str:
    """Render compact read-only probe summary for LLM synthesis (empty if unavailable)."""
    if probe is None:
        return ""
    if isinstance(probe, ProbeResult):
        return f"Read-only diagnostic probe ({probe.service}): {probe.summary}" if probe.status == "ok" else ""
    if probe.get("status") != "ok" or not probe.get("summary"):
        return ""
    return f"Read-only diagnostic probe ({probe.get('service', 'unknown')}): {probe['summary']}"
