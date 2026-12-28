"""Service-scoped, strictly read-only diagnostic probes with secret redaction."""

import re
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

# Compact output limits so probe facts never bloat the LLM prompt.
_MAX_PG_SETTINGS = 40
_MAX_REDIS_CONFIG_KEYS = 40
_MAX_DRIFT_ITEMS = 20
_MAX_SUMMARY_CHARS = 1200

_PG_SECRET_NAME_RE = re.compile(
    r"(pass|secret|token|ssl_.*_key|ssl_key|private_key|credential)",
    re.IGNORECASE,
)
_REDIS_SECRET_KEY_RE = re.compile(
    r"(pass|auth|secret|token|acl|tls-key|key-file)",
    re.IGNORECASE,
)

# Key Redis constraints/flags surfaced when no baseline is supplied.
_REDIS_KEY_CONSTRAINTS = (
    "maxmemory",
    "maxmemory-policy",
    "maxclients",
    "appendonly",
    "min-replicas-to-write",
    "timeout",
    "save",
)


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


def _redact_value(value: str) -> str:
    """Hide a secret value while preserving whether it is set or empty."""
    return "<redacted:set>" if str(value).strip() else "<redacted:empty>"


def _redact_pg_setting(name: str, value: str) -> str:
    if _PG_SECRET_NAME_RE.search(name):
        return _redact_value(value)
    return value


def _redact_redis_value(key: str, value: str) -> str:
    if _REDIS_SECRET_KEY_RE.search(key):
        return _redact_value(value)
    return value


def _compute_drift(
    baseline: dict[str, str],
    current: dict[str, str],
    *,
    redact: Callable[[str, str], str],
) -> dict[str, dict[str, Any]]:
    """Return changed/added/removed keys relative to baseline, with redacted values."""
    drift: dict[str, dict[str, Any]] = {}
    for name in sorted(set(baseline) | set(current)):
        old_raw = baseline.get(name)
        new_raw = current.get(name)
        old = redact(name, old_raw) if old_raw is not None else None
        new = redact(name, new_raw) if new_raw is not None else None
        if old != new:
            drift[name] = {"baseline": old, "current": new}
    return drift


def _format_drift_summary(drift: dict[str, dict[str, Any]], limit: int = 6) -> str:
    if not drift:
        return "none"
    parts: list[str] = []
    for name in list(drift)[:limit]:
        entry = drift[name]
        parts.append(f"{name}: {entry.get('baseline')} -> {entry.get('current')}")
    if len(drift) > limit:
        parts.append(f"... (+{len(drift) - limit} more)")
    return ", ".join(parts)


def _fetch_pg_settings(
    container: str,
    runner: ProbeRunner,
) -> tuple[bool, str, dict[str, str], dict[str, str], list[str]]:
    """Read all non-default PostgreSQL settings plus activity, with secret redaction."""
    sql = (
        "SELECT 'pg_setting|' || name || '|' || setting || '|' || source || '|' "
        "|| COALESCE(sourcefile,'') FROM pg_settings WHERE source NOT IN ('default','override') "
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
        return False, output, {}, {}, []

    settings: dict[str, str] = {}
    sources: dict[str, str] = {}
    activity: list[str] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line.startswith("pg_setting|"):
            parts = line.split("|", 4)
            if len(parts) < 4:
                continue
            name = parts[1].strip()
            value = _redact_pg_setting(name, parts[2].strip())
            source = parts[3].strip()
            settings[name] = value
            sources[name] = source
        elif line.startswith("pg_stat_activity:"):
            activity.append(line.removeprefix("pg_stat_activity:"))
        elif "=" in line:
            # Backward-compatible parsing of legacy key=value probe output.
            key, value = line.split("=", 1)
            key = key.strip()
            if key in {"default_transaction_read_only", "statement_timeout"}:
                settings[key] = _redact_pg_setting(key, value.strip())
                sources.setdefault(key, "session")
    return True, output, settings, sources, activity


def capture_pg_baseline(
    container: str = "factory-postgres",
    runner: ProbeRunner | None = None,
) -> dict[str, str]:
    """Capture a redacted snapshot of all non-default PostgreSQL settings before fault injection."""
    ok, _output, settings, _sources, _activity = _fetch_pg_settings(container, runner or _default_runner)
    return settings if ok else {}


def _probe_postgres(
    container: str,
    runner: ProbeRunner,
    pg_baseline: dict[str, str] | None = None,
) -> ProbeResult:
    ok, output, settings, sources, activity = _fetch_pg_settings(container, runner)
    if not ok:
        return ProbeResult("postgresql", "unavailable", {}, f"PostgreSQL probe unavailable: {output[:120]}")

    facts: dict[str, Any] = {"pg_stat_activity": activity}

    # Preserve legacy top-level facts for existing callers/tests.
    for legacy_key in ("default_transaction_read_only", "statement_timeout"):
        if legacy_key in settings:
            facts[legacy_key] = settings[legacy_key]

    facts["pg_settings"] = dict(list(settings.items())[:_MAX_PG_SETTINGS])
    facts["pg_settings_total"] = len(settings)
    facts["pg_config_sources"] = dict(list(sources.items())[:_MAX_PG_SETTINGS])

    if pg_baseline is not None:
        drift = _compute_drift(pg_baseline, settings, redact=_redact_pg_setting)
        for name, entry in drift.items():
            entry["source"] = sources.get(name, "missing")
        facts["drift_available"] = True
        facts["config_drift"] = dict(list(drift.items())[:_MAX_DRIFT_ITEMS])
        facts["config_drift_total"] = len(drift)
        drift_summary = _format_drift_summary(drift)
    else:
        facts["drift_available"] = False
        facts["config_drift"] = {}
        drift_summary = "baseline not provided"

    legacy_summary = ""
    if "default_transaction_read_only" in facts or "statement_timeout" in facts:
        legacy_summary = (
            f"default_transaction_read_only={facts.get('default_transaction_read_only', 'unknown')}, "
            f"statement_timeout={facts.get('statement_timeout', 'unknown')}; "
        )
    preview_items = [
        f"{k}={v}"
        for k, v in settings.items()
        if k not in {"default_transaction_read_only", "statement_timeout"}
    ]
    preview = ", ".join(preview_items[:6]) or "none"
    settings_summary = f"{len(settings)} non-default settings ({preview}); "

    summary = (
        f"PostgreSQL config: {legacy_summary}{settings_summary}"
        f"activity={', '.join(facts['pg_stat_activity'][:6]) or 'none'}; "
        f"config_drift={drift_summary}"
    )
    return ProbeResult("postgresql", "ok", facts, summary[:_MAX_SUMMARY_CHARS])


def _parse_redis_config_pairs(text: str) -> dict[str, str]:
    # Keep empty value lines: CONFIG GET * legitimately returns empty strings for unset
    # options (requirepass, masterauth, aclfile, ...), and dropping them would shift pairs.
    tokens = [line.strip() for line in text.splitlines()]
    if len(tokens) % 2 == 1 and tokens and tokens[-1] == "":
        tokens.pop()
    pairs: dict[str, str] = {}
    for idx in range(0, len(tokens) - 1, 2):
        pairs[tokens[idx].lower()] = tokens[idx + 1]
    return pairs


def _fetch_redis_config(
    container: str,
    runner: ProbeRunner,
) -> tuple[bool, str, dict[str, str], dict[str, str]]:
    """Read Redis CONFIG GET * and return (ok, output, raw_pairs, redacted_pairs)."""
    ok_cfg, out_cfg = runner(["docker", "exec", container, "redis-cli", "CONFIG", "GET", "*"])
    if "NOAUTH" in out_cfg.upper() or not ok_cfg:
        return False, out_cfg, {}, {}
    raw_cfg = _parse_redis_config_pairs(out_cfg)
    cfg = {key: _redact_redis_value(key, value) for key, value in raw_cfg.items()}
    return True, out_cfg, raw_cfg, cfg


def capture_redis_baseline(
    container: str = "factory-redis",
    runner: ProbeRunner | None = None,
) -> dict[str, str]:
    """Capture a redacted snapshot of all Redis CONFIG GET * keys before fault injection."""
    ok, _output, _raw, cfg = _fetch_redis_config(container, runner or _default_runner)
    return cfg if ok else {}


def _probe_redis(
    container: str,
    runner: ProbeRunner,
    redis_baseline: dict[str, str] | None = None,
) -> ProbeResult:
    ok_cfg, out_cfg, raw_cfg, cfg = _fetch_redis_config(container, runner)
    # redis-cli can exit with code 0 even when stdout reports NOAUTH Authentication required.
    if "NOAUTH" in out_cfg.upper():
        return ProbeResult(
            "redis",
            "ok",
            {
                "requirepass_enabled": True,
                "auth_required": True,
                "auth_error": "NOAUTH",
                "drift_available": False,
                "config_drift": {},
            },
            "Redis probe: requirepass_enabled=true (server rejected unauthenticated CONFIG GET with NOAUTH)",
        )
    if not ok_cfg:
        return ProbeResult("redis", "unavailable", {}, f"Redis probe unavailable: {out_cfg[:120]}")

    facts: dict[str, Any] = {
        "maxmemory": cfg.get("maxmemory", "unknown"),
        "maxmemory-policy": cfg.get("maxmemory-policy", "unknown"),
        "min-replicas-to-write": cfg.get("min-replicas-to-write", "unknown"),
        "auth_required": False,
    }
    for key in ("maxclients", "appendonly"):
        if key in cfg:
            facts[key] = cfg[key]

    # Check requirepass presence as boolean ONLY — never store or return the password string.
    if "requirepass" in raw_cfg:
        facts["requirepass_enabled"] = bool(raw_cfg["requirepass"].strip())
    else:
        ok_pw, out_pw = runner(["docker", "exec", container, "redis-cli", "CONFIG", "GET", "requirepass"])
        if "NOAUTH" in out_pw.upper():
            facts["requirepass_enabled"] = True
            facts["auth_required"] = True
        elif ok_pw:
            pw_pairs = _parse_redis_config_pairs(out_pw)
            facts["requirepass_enabled"] = bool(pw_pairs.get("requirepass", "").strip())

    facts["redis_config"] = {
        key: cfg[key] for key in _REDIS_KEY_CONSTRAINTS if key in cfg
    }
    facts["redis_config_total"] = len(cfg)

    if redis_baseline is not None:
        drift = _compute_drift(redis_baseline, cfg, redact=_redact_redis_value)
        facts["drift_available"] = True
        facts["config_drift"] = dict(list(drift.items())[:_MAX_DRIFT_ITEMS])
        facts["config_drift_total"] = len(drift)
        drift_summary = _format_drift_summary(drift)
    else:
        facts["drift_available"] = False
        facts["config_drift"] = {}
        drift_summary = "baseline not provided"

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
        f"requirepass_enabled={facts.get('requirepass_enabled', 'unknown')}; "
        f"config_drift={drift_summary}"
    )
    return ProbeResult("redis", "ok", facts, summary[:_MAX_SUMMARY_CHARS])


def _probe_container(service: str, container: str, runner: ProbeRunner) -> ProbeResult:
    ok, output = runner(
        [
            "docker", "inspect",
            "--format",
            "{{.State.Status}}|{{.State.Paused}}|{{.State.OOMKilled}}|{{.State.ExitCode}}|{{.RestartCount}}",
            container,
        ]
    )
    if not ok or "|" not in output:
        return ProbeResult(service, "unavailable", {}, f"Container probe unavailable: {output[:120]}")
    parts = [part.strip() for part in output.splitlines()[0].split("|")]
    if len(parts) < 4:
        return ProbeResult(service, "error", {}, f"Unexpected inspect output: {output[:120]}")
    status_val, paused_raw, oom_raw, exit_raw = parts[:4]
    restart_raw = parts[4] if len(parts) > 4 else "0"
    facts = {
        "container": container,
        "status": status_val,
        "paused": paused_raw.lower() == "true",
        "oom_killed": oom_raw.lower() == "true",
        "exit_code": int(exit_raw) if exit_raw.isdigit() else exit_raw,
        "restart_count": int(restart_raw) if restart_raw.isdigit() else restart_raw,
    }
    summary = (
        f"Container {container}: status={facts['status']}, paused={facts['paused']}, "
        f"oom_killed={facts['oom_killed']}, exit_code={facts['exit_code']}, "
        f"restart_count={facts['restart_count']}"
    )
    return ProbeResult(service, "ok", facts, summary)


def run_readonly_probes(
    service: str | None,
    *,
    container_map: dict[str, str] | None = None,
    runner: ProbeRunner | None = None,
    pg_baseline: dict[str, str] | None = None,
    redis_baseline: dict[str, str] | None = None,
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
        return _probe_postgres(container, active_runner, pg_baseline=pg_baseline)
    if svc == "redis":
        return _probe_redis(container, active_runner, redis_baseline=redis_baseline)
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
