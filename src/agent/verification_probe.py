"""Runbook verification-probe contract, pluggable read-only adapters, and FAST_PATH gate."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from src.agent.command_guardrail import command_guardrail
from src.core.config import settings
from src.core.sanitizer import sanitize_log
from src.schemas.incident import RiskLevel

ProbeRunner = Callable[[list[str]], tuple[bool, str]]
HttpGet = Callable[[str, dict[str, str]], tuple[int, dict[str, Any]]]

_ALLOWED_ADAPTERS = frozenset({"docker_exec", "postgresql", "redis", "kubernetes_exec", "prometheus"})
_ALLOWED_OPS = frozenset({"==", "!=", ">", "<", ">=", "<=", "contains", "exists", "not_exists", "in", "not_in"})
_METADATA_BLOCK_RE = re.compile(
    r"```(incident-fingerprint|verification-probe)\s*\n(.*?)```",
    re.IGNORECASE | re.DOTALL,
)
_SECRET_KEY_RE = re.compile(r"(pass|secret|token|auth|credential|private_key|api_key|dsn|url)", re.IGNORECASE)
_SHELL_META_RE = re.compile(r"(?:;|&&|\|\||\||`|\$\(|\n|\r)")
_SQL_COMMENT_RE = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)
_SQL_MUTATING_RE = re.compile(
    r"\b(?:insert|update|delete|drop|alter|create|truncate|grant|revoke|copy|call|do|set|reset|"
    r"vacuum|analyze|reindex|cluster|lock|notify|listen|unlisten|discard|load|checkpoint|refresh|"
    r"import|security|into|pg_terminate_backend|pg_cancel_backend|pg_reload_conf|pg_rotate_logfile|"
    r"pg_read_file|pg_read_binary_file|set_config|lo_import|lo_export|pg_write_file|"
    r"pg_execute_server_program|pg_ls_dir|pg_stat_file|pg_sleep)\b",
    re.IGNORECASE,
)
_SQL_FOR_UPDATE_RE = re.compile(r"\bfor\s+(?:update|share|no\s+key\s+update|key\s+share)\b", re.IGNORECASE)
_SQL_ALLOWED_START_RE = re.compile(r"^\s*(?:select|show|explain|with)\b", re.IGNORECASE)

_REDIS_ALLOWED_COMMANDS = frozenset(
    {
        "CONFIG",
        "INFO",
        "GET",
        "MGET",
        "SCAN",
        "TTL",
        "PTTL",
        "TYPE",
        "LLEN",
        "LRANGE",
        "HGET",
        "HGETALL",
        "HMGET",
        "HKEYS",
        "HVALS",
        "HLEN",
        "SMEMBERS",
        "SCARD",
        "SISMEMBER",
        "ZCARD",
        "ZRANGE",
        "ZSCORE",
        "DBSIZE",
        "PING",
        "EXISTS",
        "STRLEN",
        "MEMORY",
        "CLIENT",
        "SLOWLOG",
    }
)
_REDIS_SUBCOMMAND_ALLOWLIST: dict[str, frozenset[str]] = {
    "CONFIG": frozenset({"GET"}),
    "MEMORY": frozenset({"USAGE"}),
    "CLIENT": frozenset({"LIST"}),
    "SLOWLOG": frozenset({"GET"}),
}
_REDIS_OPTIONS_WITH_VALUE = frozenset({"-h", "-p", "-s", "-a", "-n", "-u", "--user", "--pass"})

_ARGV_ALLOWED_COMMANDS = frozenset(
    {
        "psql",
        "redis-cli",
        "cat",
        "head",
        "tail",
        "grep",
        "ls",
        "df",
        "du",
        "free",
        "ps",
        "ss",
        "netstat",
        "uptime",
        "journalctl",
        "nginx",
        "pg_isready",
        "kubectl",
        "docker",
    }
)
_ARGV_FORBIDDEN_COMMANDS = frozenset({"sh", "bash", "zsh", "python", "python3", "perl", "ruby", "node", "awk", "sed"})
_NGINX_READONLY_FLAGS = frozenset({"-T", "-t", "-v", "-V"})
_KUBECTL_READONLY_SUBCOMMANDS = frozenset({"get", "describe", "logs", "top"})
_DOCKER_READONLY_SUBCOMMANDS = frozenset({"ps", "logs", "inspect", "stats", "info"})

_MISSING = object()


class ProbeSpecError(ValueError):
    """Raised when a runbook verification-probe block is malformed or unsafe."""


@dataclass(frozen=True)
class RunbookMetadata:
    """Optional structured metadata parsed from a markdown runbook."""

    fingerprint: dict[str, Any] | None = None
    verification_probe: dict[str, Any] | None = None
    probe_declared: bool = False
    errors: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ProbeObservation:
    """Structured result returned by a probe adapter."""

    status: str  # "ok" | "unavailable" | "timeout" | "error"
    facts: dict[str, Any] = field(default_factory=dict)
    summary: str = ""
    raw_redacted: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "facts": redact_facts(dict(self.facts)),
            "summary": _redact_probe_text(self.summary),
            "raw_redacted": _redact_probe_text(self.raw_redacted),
        }


@dataclass(frozen=True)
class ProbeGateResult:
    """Outcome of evaluating a runbook verification probe."""

    status: str  # "confirmed" | "contradicted" | "unavailable" | "timeout" | "error" | "not_declared" | "invalid"
    reason: str
    observation: ProbeObservation | None = None


class ProbeAdapter(Protocol):
    """Protocol implemented by pluggable read-only probe adapters."""

    name: str

    def available(self) -> bool: ...

    def run(self, spec: dict[str, Any]) -> ProbeObservation: ...


def _redact_text(text: str) -> str:
    return sanitize_log(str(text or ""))


_SECRET_INLINE_RE = re.compile(
    r"(?i)(\b[A-Za-z0-9_.-]*(?:pass|secret|token|auth|credential|private_key|api_key|dsn|url)"
    r"[A-Za-z0-9_.-]*\s*[=:|]\s*)([^\s,;]+)"
)


def _redact_probe_text(text: str) -> str:
    """Redact secrets in probe output, including bare key/value lines.

    ``sanitize_log`` covers common ``password=...`` patterns, but probe output
    can also contain bare secret-like keys (for example Redis ``CONFIG GET``
    returns ``requirepass`` and its value on separate lines). This helper masks
    values for keys matching ``_SECRET_KEY_RE`` in ``key=value``, ``key: value``
    and ``key|value`` forms, and pairs alternating key/value lines.
    """
    sanitized = _redact_text(text)
    line_redacted: list[str] = []
    for line in sanitized.splitlines():
        match = re.match(r"^(\s*)([A-Za-z0-9_.-]+)(\s*[=:|]\s*)(.*)$", line)
        if match and _SECRET_KEY_RE.search(match.group(2)):
            value = match.group(4).strip()
            placeholder = "<redacted:set>" if value else "<redacted:empty>"
            line_redacted.append(f"{match.group(1)}{match.group(2)}{match.group(3)}{placeholder}")
        else:
            line_redacted.append(line)
    sanitized = _SECRET_INLINE_RE.sub(r"\1<redacted:set>", "\n".join(line_redacted))
    lines = [line.strip() for line in sanitized.splitlines() if line.strip()]
    if (
        len(lines) >= 2
        and len(lines) % 2 == 0
        and all(re.fullmatch(r"[A-Za-z0-9_.-]+", lines[idx]) for idx in range(0, len(lines), 2))
    ):
        redacted_lines: list[str] = []
        for idx in range(0, len(lines), 2):
            key, value = lines[idx], lines[idx + 1]
            redacted_lines.append(key)
            if _SECRET_KEY_RE.search(key):
                redacted_lines.append("<redacted:set>" if value else "<redacted:empty>")
            else:
                redacted_lines.append(value)
        return "\n".join(redacted_lines)
    return sanitized


def _parse_redis_output(output: str) -> dict[str, Any]:
    """Parse Redis output, pairing alternating key/value lines or INFO colon-delimited fields."""
    lines = [line.strip() for line in str(output or "").splitlines() if line.strip()]
    if (
        lines
        and len(lines) % 2 == 0
        and all("=" not in line and "|" not in line and ":" not in line for line in lines)
    ):
        return {lines[idx]: lines[idx + 1] for idx in range(0, len(lines), 2)}
    facts = _parse_key_value_output(output)
    # Extract Redis INFO `key:value` fields while preserving stdout for substring conditions.
    for line in lines:
        if line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        k_clean = key.strip()
        if k_clean and k_clean not in facts:
            facts[k_clean] = value.strip()
    if "used_memory" in facts and "maxmemory" in facts:
        try:
            used = float(facts["used_memory"])
            max_mem = float(facts["maxmemory"])
            if max_mem > 0:
                facts["used_memory_pct"] = round(used * 100.0 / max_mem, 1)
        except (TypeError, ValueError):
            pass
    return facts


def _redact_value(key: str, value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _redact_value(str(k), v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_value(key, item) for item in value]
    if _SECRET_KEY_RE.search(key):
        return "<redacted:set>" if str(value).strip() else "<redacted:empty>"
    if isinstance(value, str):
        return _redact_probe_text(value)
    return value


def redact_facts(facts: dict[str, Any]) -> dict[str, Any]:
    """Recursively redact secret-like keys and sanitize string values."""
    return {str(key): _redact_value(str(key), value) for key, value in facts.items()}


def _default_runner(argv: list[str], timeout: float | None = None) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout if timeout is not None else settings.jev_probe_timeout_seconds,
        )
        combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return proc.returncode == 0, combined
    except subprocess.TimeoutExpired as exc:
        return False, f"timeout: {exc}"
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"error: {exc}"


def _runner_failure_observation(prefix: str, output: str, redacted: str) -> ProbeObservation:
    """Map a runner failure to a distinct timeout/error/unavailable observation."""
    lowered = str(output or "").strip().lower()
    if lowered.startswith("timeout:"):
        return ProbeObservation("timeout", {}, f"{prefix} probe timed out: {redacted[:160]}", redacted)
    if "no such file or directory" in lowered and any(
        cli in lowered for cli in ("'docker'", "'kubectl'", "'psql'", "'redis-cli'")
    ):
        return ProbeObservation("unavailable", {}, f"{prefix} probe cli unavailable: {redacted[:160]}", redacted)
    if lowered.startswith("error:"):
        return ProbeObservation("error", {}, f"{prefix} probe error: {redacted[:160]}", redacted)
    return ProbeObservation("unavailable", {}, f"{prefix} probe unavailable: {redacted[:160]}", redacted)


def _default_http_get(url: str, params: dict[str, str]) -> tuple[int, dict[str, Any]]:
    import httpx

    response = httpx.get(url, params=params, timeout=settings.jev_probe_timeout_seconds)
    try:
        payload = response.json()
    except ValueError:
        payload = {"raw": response.text[:500]}
    return response.status_code, payload if isinstance(payload, dict) else {"data": payload}


def _parse_container_map(raw: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in str(raw or "").split(","):
        part = item.strip()
        if not part:
            continue
        if "=" in part:
            service, container = part.split("=", 1)
            if service.strip() and container.strip():
                mapping[service.strip().lower()] = container.strip()
        else:
            mapping[part.lower()] = part
    return mapping


def _resolve_container(
    spec: dict[str, Any],
    service_hint: str | None = None,
    *,
    allow_target_as_container: bool = True,
) -> str | None:
    explicit = str(spec.get("container") or "").strip()
    if explicit:
        return explicit
    target = str(spec.get("target") or "").strip()
    mapping = _parse_container_map(settings.jev_probe_docker_containers)
    if target and target.lower() in mapping:
        return mapping[target.lower()]
    if service_hint and service_hint.lower() in mapping:
        return mapping[service_hint.lower()]
    if target and allow_target_as_container:
        return target
    return None


def validate_readonly_sql(query: str) -> str:
    """Validate that a SQL probe is a single read-only statement."""
    raw = str(query or "").strip()
    if not raw:
        raise ProbeSpecError("SQL probe query is empty")
    if raw.startswith("\\") or "\\!" in raw:
        raise ProbeSpecError("psql meta-commands are not allowed in probes")
    cleaned = _SQL_COMMENT_RE.sub(" ", raw).strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        raise ProbeSpecError("multiple SQL statements are not allowed in probes")
    if not _SQL_ALLOWED_START_RE.match(cleaned):
        raise ProbeSpecError("SQL probe must start with SELECT, SHOW, EXPLAIN, or WITH")
    if _SQL_MUTATING_RE.search(cleaned):
        raise ProbeSpecError("SQL probe contains a mutating or privileged keyword")
    if _SQL_FOR_UPDATE_RE.search(cleaned):
        raise ProbeSpecError("SQL probe must not acquire row locks")
    return cleaned


def validate_readonly_redis(command: list[str] | str) -> list[str]:
    """Validate that a Redis probe uses only read-only commands."""
    if isinstance(command, str):
        try:
            tokens = shlex.split(command)
        except ValueError as exc:
            raise ProbeSpecError(f"invalid Redis command: {exc}") from exc
    else:
        tokens = [str(token) for token in command]
    if not tokens:
        raise ProbeSpecError("Redis probe command is empty")
    for token in tokens:
        if _SHELL_META_RE.search(token):
            raise ProbeSpecError("Redis probe command contains shell metacharacters")
    upper = [token.upper() for token in tokens]
    first = upper[0]
    if first not in _REDIS_ALLOWED_COMMANDS:
        raise ProbeSpecError(f"Redis command '{first}' is not read-only")
    allowed_sub = _REDIS_SUBCOMMAND_ALLOWLIST.get(first)
    if allowed_sub is not None:
        if len(upper) < 2 or upper[1] not in allowed_sub:
            raise ProbeSpecError(f"Redis command '{first}' requires one of {sorted(allowed_sub)}")
    return tokens


def validate_readonly_argv(argv: list[str]) -> list[str]:
    """Validate an argv list for read-only execution without shell interpolation."""
    if not isinstance(argv, list) or not argv:
        raise ProbeSpecError("probe argv must be a non-empty list")
    tokens = [str(token) for token in argv]
    for token in tokens:
        if _SHELL_META_RE.search(token):
            raise ProbeSpecError("probe argv contains shell metacharacters")
    first = tokens[0].strip().lower()
    if first in _ARGV_FORBIDDEN_COMMANDS:
        raise ProbeSpecError(f"interpreter '{first}' is not allowed in probes")
    if first not in _ARGV_ALLOWED_COMMANDS:
        raise ProbeSpecError(f"command '{first}' is not in the read-only probe allowlist")

    if first == "psql":
        _validate_psql_argv(tokens)
    elif first == "redis-cli":
        _validate_redis_cli_argv(tokens)
    elif first == "nginx":
        if any(token not in _NGINX_READONLY_FLAGS for token in tokens[1:]):
            raise ProbeSpecError("nginx probe only allows read-only flags -T/-t/-v/-V")
    elif first == "kubectl":
        if len(tokens) < 2 or tokens[1].lower() not in _KUBECTL_READONLY_SUBCOMMANDS:
            raise ProbeSpecError("kubectl probe only allows get/describe/logs/top")
    elif first == "docker":
        if len(tokens) < 2 or tokens[1].lower() not in _DOCKER_READONLY_SUBCOMMANDS:
            raise ProbeSpecError("docker probe only allows ps/logs/inspect/stats/info")

    rendered = " ".join(shlex.quote(token) for token in tokens)
    risk = command_guardrail.classify_command(rendered).risk_level
    if risk != RiskLevel.SAFE_READONLY:
        raise ProbeSpecError(f"probe command is not classified SAFE_READONLY ({risk.value})")
    return tokens


def _validate_psql_argv(tokens: list[str]) -> None:
    query: str | None = None
    idx = 1
    while idx < len(tokens):
        token = tokens[idx]
        if token in {"-f", "--file"}:
            raise ProbeSpecError("psql file execution is not allowed in probes")
        if token in {"-c", "--command"}:
            if idx + 1 >= len(tokens):
                raise ProbeSpecError("psql -c requires a query")
            query = tokens[idx + 1]
            idx += 2
            continue
        if token.startswith("--command="):
            query = token.split("=", 1)[1]
        idx += 1
    if query is None:
        raise ProbeSpecError("psql probe requires an explicit -c query")
    validate_readonly_sql(query)


def _validate_redis_cli_argv(tokens: list[str]) -> None:
    idx = 1
    command_tokens: list[str] = []
    while idx < len(tokens):
        token = tokens[idx]
        if token in _REDIS_OPTIONS_WITH_VALUE:
            idx += 2
            continue
        if token.startswith("-"):
            idx += 1
            continue
        command_tokens = tokens[idx:]
        break
    if not command_tokens:
        raise ProbeSpecError("redis-cli probe requires a command")
    validate_readonly_redis(command_tokens)


def _validate_condition(condition: Any, label: str) -> dict[str, Any]:
    if not isinstance(condition, dict):
        raise ProbeSpecError(f"{label} condition must be an object")
    path = str(condition.get("path") or "").strip()
    op = str(condition.get("op") or "").strip()
    if not path:
        raise ProbeSpecError(f"{label} condition requires a non-empty path")
    if op not in _ALLOWED_OPS:
        raise ProbeSpecError(f"{label} condition uses unsupported op '{op}'")
    normalized = {"path": path, "op": op}
    if "value" in condition:
        normalized["value"] = condition["value"]
    if op not in {"exists", "not_exists"} and "value" not in normalized:
        raise ProbeSpecError(f"{label} condition with op '{op}' requires a value")
    return normalized


def render_probe_command(spec: dict[str, Any]) -> str | None:
    """Render the shell command a probe adapter would execute, for safety auditing.

    Prometheus probes use HTTP and return ``None``. The rendered command is only
    used for guardrail classification and never logged with secrets.
    """
    adapter = str(spec.get("adapter") or "").strip().lower()
    if adapter == "docker_exec":
        container = str(spec.get("container") or spec.get("target") or "container").strip()
        argv = [str(token) for token in (spec.get("argv") or [])]
        return shlex.join(["docker", "exec", container, *argv]) if argv else None
    if adapter == "kubernetes_exec":
        pod = str(spec.get("pod") or spec.get("target") or "pod").strip()
        namespace = str(spec.get("namespace") or "default").strip()
        argv = [str(token) for token in (spec.get("argv") or [])]
        if not argv:
            return None
        cmd = ["kubectl", "exec", "-n", namespace, pod]
        container = str(spec.get("container") or "").strip()
        if container:
            cmd.extend(["-c", container])
        cmd.extend(["--", *argv])
        return shlex.join(cmd)
    if adapter == "postgresql":
        query = str(spec.get("query") or "").strip()
        if not query:
            return None
        target = str(spec.get("dsn") or spec.get("target") or "postgresql").strip()
        return shlex.join(["psql", target, "-At", "-c", query])
    if adapter == "redis":
        raw_command = spec.get("command", spec.get("query"))
        if raw_command is None:
            return None
        command = validate_readonly_redis(raw_command)
        target = str(spec.get("url") or spec.get("target") or "redis").strip()
        return shlex.join(["redis-cli", "-u", target, *command])
    return None


def validate_probe_spec(spec: Any) -> dict[str, Any]:
    """Validate and normalize a verification-probe specification."""
    if not isinstance(spec, dict):
        raise ProbeSpecError("verification-probe block must be a JSON object")
    adapter = str(spec.get("adapter") or "").strip().lower()
    if adapter not in _ALLOWED_ADAPTERS:
        raise ProbeSpecError(f"unsupported probe adapter '{adapter}'")
    normalized: dict[str, Any] = {"adapter": adapter}
    for key in ("target", "container", "dsn", "url", "namespace", "pod", "user", "database"):
        if spec.get(key) is not None and str(spec.get(key)).strip():
            normalized[key] = str(spec[key]).strip()

    if adapter in {"docker_exec", "kubernetes_exec"}:
        argv = spec.get("argv")
        if not isinstance(argv, list):
            raise ProbeSpecError(f"{adapter} probe requires an argv list")
        normalized["argv"] = validate_readonly_argv(argv)
        if adapter == "docker_exec" and not (normalized.get("container") or normalized.get("target")):
            raise ProbeSpecError("docker_exec probe requires container or target")
        if adapter == "kubernetes_exec" and not (normalized.get("pod") or normalized.get("target")):
            raise ProbeSpecError("kubernetes_exec probe requires pod or target")
    elif adapter == "postgresql":
        query = spec.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ProbeSpecError("postgresql probe requires a query")
        normalized["query"] = validate_readonly_sql(query)
        if not any(normalized.get(key) for key in ("dsn", "container", "target")):
            raise ProbeSpecError("postgresql probe requires dsn, container, or target")
    elif adapter == "redis":
        raw_command = spec.get("command", spec.get("query"))
        if raw_command is None:
            raise ProbeSpecError("redis probe requires command or query")
        normalized["command"] = validate_readonly_redis(raw_command)
        if not any(normalized.get(key) for key in ("url", "container", "target")):
            raise ProbeSpecError("redis probe requires url, container, or target")
    elif adapter == "prometheus":
        query = spec.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ProbeSpecError("prometheus probe requires a query")
        if _SHELL_META_RE.search(query):
            raise ProbeSpecError("prometheus query contains forbidden characters")
        normalized["query"] = query.strip()

    rendered = render_probe_command(normalized)
    if rendered is not None:
        risk = command_guardrail.classify_command(rendered).risk_level
        if risk != RiskLevel.SAFE_READONLY:
            raise ProbeSpecError(f"probe command is not classified SAFE_READONLY ({risk.value})")

    confirm = spec.get("confirm")
    contradict = spec.get("contradict")
    if confirm is None and contradict is None:
        raise ProbeSpecError("verification-probe requires confirm and/or contradict condition")
    if confirm is not None:
        normalized["confirm"] = _validate_condition(confirm, "confirm")
    if contradict is not None:
        normalized["contradict"] = _validate_condition(contradict, "contradict")
    return normalized


def parse_runbook_metadata(content: str) -> RunbookMetadata:
    """Parse optional ``incident-fingerprint`` and ``verification-probe`` fenced JSON blocks."""
    fingerprint: dict[str, Any] | None = None
    verification_probe: dict[str, Any] | None = None
    probe_declared = False
    errors: list[str] = []
    for match in _METADATA_BLOCK_RE.finditer(str(content or "")):
        block_type = match.group(1).strip().lower()
        raw_json = match.group(2).strip()
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            errors.append(f"invalid {block_type} JSON: {exc.msg}")
            if block_type == "verification-probe":
                probe_declared = True
            continue
        if not isinstance(parsed, dict):
            errors.append(f"{block_type} block must be a JSON object")
            if block_type == "verification-probe":
                probe_declared = True
            continue
        if block_type == "incident-fingerprint":
            fingerprint = parsed
        else:
            probe_declared = True
            try:
                verification_probe = validate_probe_spec(parsed)
            except ProbeSpecError as exc:
                errors.append(f"invalid verification-probe: {exc}")
                verification_probe = None
    return RunbookMetadata(
        fingerprint=fingerprint,
        verification_probe=verification_probe,
        probe_declared=probe_declared,
        errors=tuple(errors),
    )


def render_metadata_blocks(
    *,
    fingerprint: dict[str, Any] | None = None,
    verification_probe: dict[str, Any] | None = None,
) -> str:
    """Render optional metadata blocks for appending to a markdown runbook."""
    blocks: list[str] = []
    if fingerprint:
        blocks.append(
            "```incident-fingerprint\n"
            + json.dumps(fingerprint, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n```"
        )
    if verification_probe:
        blocks.append(
            "```verification-probe\n"
            + json.dumps(verification_probe, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n```"
        )
    if not blocks:
        return ""
    return "\n\n" + "\n\n".join(blocks) + "\n"


def _resolve_path(facts: dict[str, Any], path: str) -> Any:
    current: Any = facts
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return _MISSING
    return current


def _coerce_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _values_equal(left: Any, right: Any) -> bool:
    left_num = _coerce_number(left)
    right_num = _coerce_number(right)
    if left_num is not None and right_num is not None:
        return left_num == right_num
    return str(left).strip().lower() == str(right).strip().lower()


def evaluate_condition(condition: dict[str, Any], facts: dict[str, Any]) -> bool:
    """Evaluate a structured condition against probe facts without ``eval``."""
    path = str(condition.get("path") or "")
    op = str(condition.get("op") or "")
    actual = _resolve_path(facts, path)
    if op == "exists":
        return actual is not _MISSING and actual is not None
    if op == "not_exists":
        return actual is _MISSING or actual is None
    if actual is _MISSING:
        return False
    expected = condition.get("value")
    if op == "==":
        return _values_equal(actual, expected)
    if op == "!=":
        return not _values_equal(actual, expected)
    if op in {">", "<", ">=", "<="}:
        left_num = _coerce_number(actual)
        right_num = _coerce_number(expected)
        if left_num is None or right_num is None:
            return False
        if op == ">":
            return left_num > right_num
        if op == "<":
            return left_num < right_num
        if op == ">=":
            return left_num >= right_num
        return left_num <= right_num
    if op == "contains":
        if isinstance(actual, str):
            return str(expected) in actual
        if isinstance(actual, (list, tuple, set, dict)):
            return expected in actual
        return False
    if op == "in":
        if isinstance(expected, (list, tuple, set)):
            return any(_values_equal(actual, item) for item in expected)
        return False
    if op == "not_in":
        if isinstance(expected, (list, tuple, set)):
            return not any(_values_equal(actual, item) for item in expected)
        return False
    return False


def _condition_paths_present(condition: dict[str, Any] | None, facts: dict[str, Any]) -> bool:
    if not condition:
        return True
    path = str(condition.get("path") or "")
    op = str(condition.get("op") or "")
    actual = _resolve_path(facts, path)
    if op in {"exists", "not_exists"}:
        return True
    return actual is not _MISSING


def evaluate_probe_conditions(spec: dict[str, Any], facts: dict[str, Any]) -> tuple[str, str]:
    """Return ``(status, reason)`` for a validated probe spec against facts."""
    confirm = spec.get("confirm")
    contradict = spec.get("contradict")
    if contradict and evaluate_condition(contradict, facts):
        return "contradicted", f"contradict condition matched: {contradict.get('path')} {contradict.get('op')}"
    if confirm and evaluate_condition(confirm, facts):
        return "confirmed", f"confirm condition matched: {confirm.get('path')} {confirm.get('op')}"
    if confirm:
        return "contradicted", f"confirm condition failed: {confirm.get('path')} {confirm.get('op')}"
    if contradict:
        return "confirmed", f"contradict condition not matched: {contradict.get('path')} {contradict.get('op')}"
    return "unavailable", "probe conditions could not be evaluated"


def _normalize_facts(facts: Any) -> dict[str, Any]:
    if facts is None:
        return {}
    if hasattr(facts, "facts"):
        data = dict(facts.facts or {})
        for key in ("service", "status", "summary"):
            value = getattr(facts, key, None)
            if value is not None:
                data.setdefault(key, value)
        return data
    if isinstance(facts, dict):
        nested = facts.get("facts")
        if isinstance(nested, dict):
            data = dict(nested)
            for key in ("service", "status", "summary"):
                if key in facts:
                    data.setdefault(key, facts[key])
            return data
        return dict(facts)
    return {}


def _parse_key_value_output(output: str) -> dict[str, Any]:
    facts: dict[str, Any] = {}
    rows: list[str] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "|" in line:
            parts = [part.strip() for part in line.split("|")]
            if len(parts) >= 2 and parts[0]:
                facts[parts[0]] = parts[1]
                continue
        if "=" in line:
            key, value = line.split("=", 1)
            if key.strip():
                facts[key.strip()] = value.strip()
                continue
        rows.append(line)
    if rows:
        facts.setdefault("rows", rows)
        facts.setdefault("stdout", "\n".join(rows))
    return facts


class DockerExecAdapter:
    """Run a read-only argv inside a Docker container without shell interpolation."""

    name = "docker_exec"

    def __init__(self, runner: ProbeRunner | None = None) -> None:
        self._runner = runner or _default_runner

    def available(self) -> bool:
        return bool(settings.jev_probe_enabled)

    def run(self, spec: dict[str, Any]) -> ProbeObservation:
        container = _resolve_container(spec)
        if not container:
            return ProbeObservation("unavailable", {}, "docker_exec probe has no container target")
        argv = validate_readonly_argv(list(spec.get("argv") or []))
        ok, output = self._runner(["docker", "exec", container, *argv])
        redacted = _redact_probe_text(output)[:1200]
        if not ok:
            return _runner_failure_observation("docker_exec", output, redacted)
        facts = redact_facts(_parse_key_value_output(output))
        return ProbeObservation("ok", facts, f"docker_exec probe ok ({len(facts)} facts)", redacted)


class PostgresqlAdapter:
    """Run a read-only SQL probe through psql (DSN or docker exec)."""

    name = "postgresql"

    def __init__(self, runner: ProbeRunner | None = None) -> None:
        self._runner = runner or _default_runner

    def available(self) -> bool:
        return bool(settings.jev_probe_enabled)

    def run(self, spec: dict[str, Any]) -> ProbeObservation:
        query = validate_readonly_sql(str(spec.get("query") or ""))
        dsn = str(spec.get("dsn") or settings.jev_probe_pg_dsn or "").strip()
        argv: list[str]
        if dsn:
            argv = ["psql", dsn, "-At", "-c", query]
            validate_readonly_argv(argv)
        else:
            container = _resolve_container(
                spec,
                service_hint="postgresql",
                allow_target_as_container=False,
            )
            if not container:
                return ProbeObservation("unavailable", {}, "postgresql probe has no DSN or container target")
            user = str(spec.get("user") or settings.jev_probe_pg_user)
            database = str(spec.get("database") or settings.jev_probe_pg_database or spec.get("target"))
            inner_argv = ["psql", "-U", user, "-d", database, "-At", "-c", query]
            validate_readonly_argv(inner_argv)
            argv = [
                "docker",
                "exec",
                "-e",
                "PGOPTIONS=-c statement_timeout=2000",
                container,
                *inner_argv,
            ]
        ok, output = self._runner(argv)
        redacted = _redact_probe_text(output)[:1200]
        if not ok:
            return _runner_failure_observation("postgresql", output, redacted)
        facts = redact_facts(_parse_key_value_output(output))
        return ProbeObservation("ok", facts, f"postgresql probe ok ({len(facts)} facts)", redacted)


class RedisAdapter:
    """Run a read-only Redis probe through redis-cli (URL or docker exec)."""

    name = "redis"

    def __init__(self, runner: ProbeRunner | None = None) -> None:
        self._runner = runner or _default_runner

    def available(self) -> bool:
        return bool(settings.jev_probe_enabled)

    def run(self, spec: dict[str, Any]) -> ProbeObservation:
        command = validate_readonly_redis(spec.get("command") or spec.get("query") or [])
        url = str(spec.get("url") or settings.jev_probe_redis_url or "").strip()
        if url:
            argv = ["redis-cli", "-u", url, *command]
            validate_readonly_argv(argv)
        else:
            container = _resolve_container(
                spec,
                service_hint="redis",
                allow_target_as_container=False,
            )
            if not container:
                return ProbeObservation("unavailable", {}, "redis probe has no URL or container target")
            inner_argv = ["redis-cli", *command]
            validate_readonly_argv(inner_argv)
            argv = ["docker", "exec", container, *inner_argv]
        ok, output = self._runner(argv)
        redacted = _redact_probe_text(output)[:1200]
        if not ok:
            return _runner_failure_observation("redis", output, redacted)
        facts = redact_facts(_parse_redis_output(output))
        return ProbeObservation("ok", facts, f"redis probe ok ({len(facts)} facts)", redacted)


class KubernetesExecAdapter:
    """Run a read-only argv inside a Kubernetes pod via kubectl exec."""

    name = "kubernetes_exec"

    def __init__(self, runner: ProbeRunner | None = None) -> None:
        self._runner = runner or _default_runner

    def available(self) -> bool:
        return bool(settings.jev_probe_enabled)

    def run(self, spec: dict[str, Any]) -> ProbeObservation:
        pod = str(spec.get("pod") or spec.get("target") or "").strip()
        if not pod:
            return ProbeObservation("unavailable", {}, "kubernetes_exec probe has no pod target")
        namespace = str(spec.get("namespace") or settings.jev_probe_k8s_namespace or "default").strip()
        argv = validate_readonly_argv(list(spec.get("argv") or []))
        cmd = ["kubectl", "exec", "-n", namespace, pod]
        container = str(spec.get("container") or "").strip()
        if container:
            cmd.extend(["-c", container])
        cmd.extend(["--", *argv])
        ok, output = self._runner(cmd)
        redacted = _redact_probe_text(output)[:1200]
        if not ok:
            return _runner_failure_observation("kubernetes_exec", output, redacted)
        facts = redact_facts(_parse_key_value_output(output))
        return ProbeObservation("ok", facts, f"kubernetes_exec probe ok ({len(facts)} facts)", redacted)


class PrometheusAdapter:
    """Run a read-only PromQL instant query against Prometheus."""

    name = "prometheus"

    def __init__(self, http_get: HttpGet | None = None) -> None:
        self._http_get = http_get or _default_http_get

    def available(self) -> bool:
        return bool(settings.jev_probe_enabled and (settings.jev_probe_prometheus_url or settings.prometheus_url))

    def run(self, spec: dict[str, Any]) -> ProbeObservation:
        base_url = str(
            spec.get("url") or settings.jev_probe_prometheus_url or settings.prometheus_url or ""
        ).strip()
        if not base_url:
            return ProbeObservation("unavailable", {}, "prometheus probe has no URL configured")
        query = str(spec.get("query") or "").strip()
        if not query:
            return ProbeObservation("unavailable", {}, "prometheus probe has no query")
        url = base_url.rstrip("/") + "/api/v1/query"
        try:
            status_code, payload = self._http_get(url, {"query": query})
        except Exception as exc:  # pragma: no cover - network failure path
            status_name = "timeout" if "timeout" in type(exc).__name__.lower() else "error"
            return ProbeObservation(
                status_name,
                {},
                f"prometheus probe {status_name}: {_redact_probe_text(str(exc))[:160]}",
            )
        if status_code != 200 or str(payload.get("status") or "").lower() != "success":
            return ProbeObservation(
                "error",
                {},
                f"prometheus probe error: HTTP {status_code}",
                _redact_probe_text(json.dumps(payload, ensure_ascii=False))[:1200],
            )
        data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
        results = data.get("result") if isinstance(data.get("result"), list) else []
        facts: dict[str, Any] = {"result_count": len(results)}
        if results:
            first = results[0] if isinstance(results[0], dict) else {}
            value = first.get("value")
            if isinstance(value, list) and len(value) >= 2:
                facts["value"] = value[1]
            facts["result"] = results[:5]
        redacted = _redact_probe_text(json.dumps(payload, ensure_ascii=False))[:1200]
        return ProbeObservation("ok", redact_facts(facts), f"prometheus probe ok ({len(results)} series)", redacted)


def default_adapters(
    *,
    runner: ProbeRunner | None = None,
    http_get: HttpGet | None = None,
) -> dict[str, ProbeAdapter]:
    """Build the default adapter registry, optionally with injected test transports."""
    return {
        "docker_exec": DockerExecAdapter(runner=runner),
        "postgresql": PostgresqlAdapter(runner=runner),
        "redis": RedisAdapter(runner=runner),
        "kubernetes_exec": KubernetesExecAdapter(runner=runner),
        "prometheus": PrometheusAdapter(http_get=http_get),
    }


class VerificationProbeGate:
    """Evaluate a runbook verification probe against supplied facts or a live adapter."""

    def __init__(self, adapters: dict[str, ProbeAdapter] | None = None) -> None:
        self._adapters = adapters

    def _get_adapter(self, name: str) -> ProbeAdapter | None:
        registry = self._adapters if self._adapters is not None else default_adapters()
        return registry.get(name)

    def evaluate(
        self,
        spec: dict[str, Any] | None,
        *,
        facts: Any = None,
        probe_declared: bool = True,
        metadata_errors: tuple[str, ...] | list[str] = (),
    ) -> ProbeGateResult:
        if metadata_errors and probe_declared:
            return ProbeGateResult("invalid", _redact_probe_text("; ".join(str(err) for err in metadata_errors)))
        if not probe_declared or spec is None:
            return ProbeGateResult("not_declared", "runbook does not declare a verification probe")
        try:
            normalized = validate_probe_spec(spec)
        except ProbeSpecError as exc:
            return ProbeGateResult("invalid", _redact_probe_text(str(exc)))

        supplied = _normalize_facts(facts)
        if supplied:
            confirm = normalized.get("confirm")
            contradict = normalized.get("contradict")
            if _condition_paths_present(confirm, supplied) and _condition_paths_present(contradict, supplied):
                status, reason = evaluate_probe_conditions(normalized, supplied)
                if status in {"confirmed", "contradicted"}:
                    return ProbeGateResult(status, reason)

        adapter = self._get_adapter(normalized["adapter"])
        if adapter is None:
            return ProbeGateResult("unavailable", f"probe adapter '{normalized['adapter']}' is not registered")
        if not adapter.available():
            return ProbeGateResult("unavailable", f"probe adapter '{normalized['adapter']}' is not available")
        try:
            observation = adapter.run(normalized)
        except ProbeSpecError as exc:
            return ProbeGateResult("invalid", _redact_probe_text(str(exc)))
        except Exception as exc:  # pragma: no cover - defensive adapter failure path
            return ProbeGateResult("error", f"probe adapter failed: {_redact_probe_text(str(exc))[:160]}")
        if observation.status != "ok":
            status = observation.status if observation.status in {"unavailable", "timeout", "error"} else "unavailable"
            return ProbeGateResult(
                status,
                observation.summary or f"probe adapter '{normalized['adapter']}' returned {observation.status}",
                observation,
            )
        confirm = normalized.get("confirm")
        contradict = normalized.get("contradict")
        if not (_condition_paths_present(confirm, observation.facts) and _condition_paths_present(contradict, observation.facts)):
            return ProbeGateResult("error", "probe output is missing a required condition path", observation)
        status, reason = evaluate_probe_conditions(normalized, observation.facts)
        return ProbeGateResult(status, _redact_probe_text(reason), observation)


def apply_probe_policy(
    result: ProbeGateResult,
    *,
    policy: str | None,
    missing_policy: str | None,
) -> tuple[bool, str, str]:
    """Return ``(allowed, status, reason)`` for the configured probe policies.

    ``contradicted``, ``invalid``, ``timeout`` and ``error`` always block FAST_PATH.
    ``unavailable`` blocks under ``abstain`` (default) and may pass only under the
    explicit ``allow_unavailable`` opt-in. ``not_declared`` follows
    ``missing_policy``. ``allow_unverified`` is accepted as a deprecated alias for
    ``allow_unavailable``.
    """
    normalized_policy = (policy or "abstain").strip().lower()
    if normalized_policy == "allow_unverified":
        normalized_policy = "allow_unavailable"
    if normalized_policy not in {"abstain", "allow_unavailable"}:
        normalized_policy = "abstain"
    normalized_missing = (missing_policy or "allow").strip().lower()
    if normalized_missing not in {"allow", "abstain"}:
        normalized_missing = "allow"

    if result.status == "confirmed":
        return True, "confirmed", result.reason
    if result.status == "contradicted":
        return False, "contradicted", result.reason
    if result.status == "invalid":
        return False, "invalid", result.reason
    if result.status in {"timeout", "error"}:
        return False, result.status, result.reason
    if result.status == "not_declared":
        if normalized_missing == "abstain":
            return False, "not_declared", result.reason
        return True, "not_declared", result.reason
    if result.status == "unavailable":
        if normalized_policy == "allow_unavailable":
            return True, "unavailable", result.reason
        return False, "unavailable", result.reason
    return False, result.status or "unavailable", result.reason
