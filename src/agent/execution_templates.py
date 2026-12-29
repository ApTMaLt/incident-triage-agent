"""Typed-slot execution templates embedded in runbooks and rendered from runtime facts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from src.agent.command_guardrail import command_guardrail
from src.schemas.incident import RiskLevel

_TEMPLATE_BLOCK_RE = re.compile(r"```execution-template\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_SLOT_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")

_CONTAINER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
_INTEGER_RE = re.compile(r"^\d+$")
_MEMORY_SIZE_RE = re.compile(r"^\d+(?:kb|mb|gb|k|m|g|b)?$", re.IGNORECASE)
_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?$")

# Reject shell metacharacters and control characters in every slot value.
_FORBIDDEN_SLOT_SUBSTRINGS = (
    ";",
    "&&",
    "||",
    "|",
    "`",
    "$(",
    "$",
    "&",
    "(",
    ")",
    "<",
    ">",
    "'",
    '"',
    "\\",
    "\n",
    "\r",
    "\x00",
)


class TemplateError(ValueError):
    """Raised when a template cannot be parsed, resolved, or safely rendered."""


@dataclass(frozen=True)
class SlotSpec:
    """Typed slot definition resolved from runtime env or probe facts."""

    name: str
    type: str
    source: str
    allowed: tuple[str, ...] = ()
    min: int | None = None
    max: int | None = None


@dataclass(frozen=True)
class ExecutionTemplate:
    """One runbook execution template with typed slots."""

    id: str
    service: str
    command: str
    slots: dict[str, SlotSpec]
    description: str = ""


@dataclass(frozen=True)
class TemplateRenderResult:
    """Outcome of rendering one execution template."""

    template_id: str
    command: str | None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.command is not None


def _parse_slot(name: str, raw: Any) -> SlotSpec:
    if not isinstance(raw, dict):
        raise TemplateError(f"slot '{name}' must be an object")
    slot_type = str(raw.get("type") or "").strip()
    source = str(raw.get("source") or "").strip()
    if not slot_type or not source:
        raise TemplateError(f"slot '{name}' requires type and source")
    allowed_raw = raw.get("allowed") or []
    allowed = tuple(str(item) for item in allowed_raw) if isinstance(allowed_raw, list) else ()
    min_raw = raw.get("min")
    max_raw = raw.get("max")
    return SlotSpec(
        name=name,
        type=slot_type,
        source=source,
        allowed=allowed,
        min=int(min_raw) if min_raw is not None else None,
        max=int(max_raw) if max_raw is not None else None,
    )


def parse_execution_templates(markdown: str) -> list[ExecutionTemplate]:
    """Parse optional execution-template fenced JSON blocks from runbook markdown."""
    templates: list[ExecutionTemplate] = []
    for block in _TEMPLATE_BLOCK_RE.findall(markdown or ""):
        try:
            payload = json.loads(block)
        except json.JSONDecodeError:
            continue
        items = payload if isinstance(payload, list) else [payload]
        for item in items:
            if not isinstance(item, dict):
                continue
            template_id = str(item.get("id") or "").strip()
            service = str(item.get("service") or "").strip()
            command = str(item.get("command") or "").strip()
            if not template_id or not service or not command:
                continue
            slots_raw = item.get("slots") or {}
            if not isinstance(slots_raw, dict):
                continue
            try:
                slots = {str(name): _parse_slot(str(name), spec) for name, spec in slots_raw.items()}
            except (TemplateError, TypeError, ValueError):
                continue
            templates.append(
                ExecutionTemplate(
                    id=template_id,
                    service=service,
                    command=command,
                    slots=slots,
                    description=str(item.get("description") or "").strip(),
                )
            )
    return templates


def _normalize_probe_facts(probe_facts: Any) -> dict[str, Any]:
    if probe_facts is None:
        return {}
    if hasattr(probe_facts, "facts"):
        data = dict(probe_facts.facts or {})
        for key in ("service", "status", "summary"):
            value = getattr(probe_facts, key, None)
            if value is not None:
                data.setdefault(key, value)
        return data
    if isinstance(probe_facts, dict):
        nested = probe_facts.get("facts")
        if isinstance(nested, dict):
            data = dict(nested)
            for key in ("service", "status", "summary"):
                if key in probe_facts:
                    data.setdefault(key, probe_facts[key])
            return data
        return dict(probe_facts)
    return {}


def _resolve_source(source: str, env_context: dict[str, Any] | None, probe_facts: Any) -> Any:
    if source.startswith("env."):
        current: Any = env_context or {}
        parts = source[4:].split(".")
    elif source.startswith("probe."):
        current = _normalize_probe_facts(probe_facts)
        parts = source[6:].split(".")
        service = current.get("service")
        if parts and service and parts[0] == service:
            parts = parts[1:]
    else:
        raise TemplateError(f"unsupported slot source '{source}'")

    for part in parts:
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            raise TemplateError(f"missing slot source '{source}'")
    if current is None or (isinstance(current, str) and not current.strip()):
        raise TemplateError(f"empty slot source '{source}'")
    return current


def _validate_slot_value(spec: SlotSpec, raw: Any) -> str:
    if isinstance(raw, bool):
        raise TemplateError(f"slot '{spec.name}' must not be boolean")
    value = str(raw).strip()
    if not value:
        raise TemplateError(f"slot '{spec.name}' is empty")
    if any(token in value for token in _FORBIDDEN_SLOT_SUBSTRINGS):
        raise TemplateError(f"slot '{spec.name}' contains forbidden shell metacharacters")

    if spec.type == "container_name":
        if not _CONTAINER_NAME_RE.fullmatch(value):
            raise TemplateError(f"slot '{spec.name}' is not a valid container name")
    elif spec.type == "identifier":
        if not _IDENTIFIER_RE.fullmatch(value):
            raise TemplateError(f"slot '{spec.name}' is not a valid identifier")
    elif spec.type == "integer":
        if not _INTEGER_RE.fullmatch(value):
            raise TemplateError(f"slot '{spec.name}' is not an integer")
        number = int(value)
        if spec.min is not None and number < spec.min:
            raise TemplateError(f"slot '{spec.name}' is below minimum {spec.min}")
        if spec.max is not None and number > spec.max:
            raise TemplateError(f"slot '{spec.name}' is above maximum {spec.max}")
    elif spec.type == "memory_size":
        if not _MEMORY_SIZE_RE.fullmatch(value):
            raise TemplateError(f"slot '{spec.name}' is not a valid memory size")
    elif spec.type == "enum":
        if not spec.allowed or value not in spec.allowed:
            raise TemplateError(f"slot '{spec.name}' is not an allowed value")
    elif spec.type == "hostname":
        if not _HOSTNAME_RE.fullmatch(value):
            raise TemplateError(f"slot '{spec.name}' is not a valid hostname")
    else:
        raise TemplateError(f"unsupported slot type '{spec.type}'")
    return value


def render_template(
    template: ExecutionTemplate,
    *,
    env_context: dict[str, Any] | None = None,
    probe_facts: Any = None,
) -> TemplateRenderResult:
    """Resolve typed slots, validate values, and guardrail-check the rendered command."""
    try:
        placeholders = set(_SLOT_RE.findall(template.command))
        missing_specs = placeholders - set(template.slots)
        if missing_specs:
            raise TemplateError(f"missing slot spec(s): {', '.join(sorted(missing_specs))}")

        values: dict[str, str] = {}
        for name in placeholders:
            spec = template.slots[name]
            raw = _resolve_source(spec.source, env_context, probe_facts)
            values[name] = _validate_slot_value(spec, raw)

        rendered = _SLOT_RE.sub(lambda match: values[match.group(1)], template.command)
        if _SLOT_RE.search(rendered):
            raise TemplateError("unresolved slot placeholder")
        risk = command_guardrail.classify_command(rendered)
        if risk.risk_level == RiskLevel.DESTRUCTIVE_BLOCKED:
            raise TemplateError(f"blocked by guardrail: {risk.safety_note}")
        return TemplateRenderResult(template_id=template.id, command=rendered)
    except TemplateError as exc:
        return TemplateRenderResult(template_id=template.id, command=None, error=str(exc))


def render_runbook_templates(
    markdown: str,
    *,
    env_context: dict[str, Any] | None = None,
    probe_facts: Any = None,
) -> list[TemplateRenderResult]:
    """Render every execution template found in runbook markdown."""
    return [
        render_template(template, env_context=env_context, probe_facts=probe_facts)
        for template in parse_execution_templates(markdown)
    ]


def render_commands(
    markdown: str,
    *,
    env_context: dict[str, Any] | None = None,
    probe_facts: Any = None,
) -> list[str]:
    """Return only successfully rendered commands, preserving order and removing duplicates."""
    commands: list[str] = []
    seen: set[str] = set()
    for result in render_runbook_templates(markdown, env_context=env_context, probe_facts=probe_facts):
        if result.ok and result.command and result.command not in seen:
            seen.add(result.command)
            commands.append(result.command)
    return commands


_PG_PARAM_RE = re.compile(r"^[a-z][a-z0-9_]{1,62}$")
_REDIS_PARAM_RE = re.compile(r"^[a-z][a-z0-9_-]{1,62}$")
_SAFE_SCALAR_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_PG_SENSITIVE_PARAM_RE = re.compile(
    r"(pass|secret|token|ssl|tls|hba|auth|listen_addresses|shared_preload|data_directory|log_directory|archive_command)",
    re.IGNORECASE,
)
_REDIS_SENSITIVE_PARAM_RE = re.compile(
    r"(pass|auth|secret|token|acl|tls|key-file|dir|dbfilename|replicaof|slaveof)",
    re.IGNORECASE,
)


def render_config_drift_remediations(
    probe_facts: Any,
    env_context: dict[str, Any] | None = None,
) -> list[str]:
    """Render strictly validated, secret-safe rollback commands from detected ``config_drift``.

    Expects ``probe_facts.facts`` (or dict) with ``drift_available=True`` and
    ``config_drift={param: {"baseline": old, "current": new}}``. Never hardcodes
    specific fault parameters and always drops ``DESTRUCTIVE_BLOCKED`` commands.
    """
    if probe_facts is None:
        return []
    service = str(getattr(probe_facts, "service", "") or "").strip().lower()
    if not service and isinstance(probe_facts, dict):
        service = str(probe_facts.get("service") or "").strip().lower()
    if service in {"postgres", "pg", "psycopg"}:
        service = "postgresql"

    facts = _normalize_probe_facts(probe_facts)
    if not facts or not bool(facts.get("drift_available")):
        return []
    drift = facts.get("config_drift")
    if not isinstance(drift, dict) or not drift:
        return []

    ctx = (env_context or {}).get(service) if isinstance(env_context, dict) else None
    if not isinstance(ctx, dict):
        return []

    container = str(ctx.get("container") or "").strip()
    if not _CONTAINER_NAME_RE.fullmatch(container) or any(tok in container for tok in _FORBIDDEN_SLOT_SUBSTRINGS):
        return []

    commands: list[str] = []
    if service == "postgresql":
        pg_user = str(ctx.get("user") or "").strip()
        pg_db = str(ctx.get("database") or "").strip()
        if not (_IDENTIFIER_RE.fullmatch(pg_user) and _IDENTIFIER_RE.fullmatch(pg_db)):
            return []
        for raw_param, entry in sorted(drift.items()):
            param = str(raw_param).strip()
            if not _PG_PARAM_RE.fullmatch(param) or _PG_SENSITIVE_PARAM_RE.search(param):
                continue
            if not isinstance(entry, dict):
                continue
            if entry.get("current") is None:
                continue
            cur_val = str(entry.get("current"))
            base_val = "" if entry.get("baseline") is None else str(entry.get("baseline"))
            if cur_val.startswith("<redacted") or base_val.startswith("<redacted"):
                continue
            if any(tok in param for tok in _FORBIDDEN_SLOT_SUBSTRINGS):
                continue
            cmd = f'docker exec {container} psql -U {pg_user} -d {pg_db} -c "ALTER DATABASE {pg_db} RESET {param};"'
            risk = command_guardrail.classify_command(cmd)
            if risk.risk_level != RiskLevel.DESTRUCTIVE_BLOCKED and cmd not in commands:
                commands.append(cmd)
    elif service == "redis":
        for raw_param, entry in sorted(drift.items()):
            param = str(raw_param).strip()
            if not _REDIS_PARAM_RE.fullmatch(param) or _REDIS_SENSITIVE_PARAM_RE.search(param):
                continue
            if not isinstance(entry, dict):
                continue
            baseline_raw = entry.get("baseline")
            if baseline_raw is None:
                continue
            baseline_val = str(baseline_raw).strip()
            if baseline_val.startswith("<redacted") or not _SAFE_SCALAR_RE.fullmatch(baseline_val):
                continue
            if any(tok in baseline_val for tok in _FORBIDDEN_SLOT_SUBSTRINGS):
                continue
            cmd = f"docker exec {container} redis-cli CONFIG SET {param} {baseline_val}"
            risk = command_guardrail.classify_command(cmd)
            if risk.risk_level != RiskLevel.DESTRUCTIVE_BLOCKED and cmd not in commands:
                commands.append(cmd)
    return commands
