"""Structural incident fingerprint extraction and compatibility gate.

The fingerprint is a deterministic, cheap representation of an incident:
``(service, dependency, error_class, http_code, config_key, log_template)``.
It is intentionally independent from embeddings so sibling failures on the same
service (for example ``lock_timeout`` vs ``statement_timeout``) cannot collide.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.agent.log_localizer import normalize_log_template
from src.agent.signature_matcher import (
    _distinctive_tokens,
    extract_error_signature,
)
from src.core.sanitizer import sanitize_log
from src.jev.features import _SERVICE_ALIASES, _canonical_service

_HTTP_CODE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b([45]\d{2})\s+(?:Bad Gateway|Gateway Time-?out|Request Entity Too Large|"
        r"Internal Server Error|Service Unavailable|Not Found|Forbidden)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bHTTP\s+([45]\d{2})\b", re.IGNORECASE),
    re.compile(r"\bstatus(?:_code)?\s*[=:]\s*([45]\d{2})\b", re.IGNORECASE),
    re.compile(r'"status"\s*:\s*([45]\d{2})\b', re.IGNORECASE),
)

_SQLSTATE_RE = re.compile(
    r"\b(?:40P01|55P03|25P02|57014|53300|53200|53100|42P01|42703|23505|23503|23502|"
    r"22012|08006|08001|08003|08004|57P01|57P02|57P03)\b"
)
_ERROR_CODE_RE = re.compile(
    r"\b(?:ECONNREFUSED|ECONNRESET|ETIMEDOUT|ENOTFOUND|EAI_AGAIN|EACCES|ENOSPC|"
    r"EADDRINUSE|E11000|NOAUTH|WRONGTYPE|OOMKilled|NOREPLICAS|CLUSTERDOWN|READONLY|"
    r"LOADING|NOSCRIPT|MAXCLIENTS)\b"
)
_EXCEPTION_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9_]*(?:Exception|Error|Timeout|Fault)|"
    r"LockNotAvailable|UndefinedColumn|UndefinedTable|UniqueViolation|ForeignKeyViolation|"
    r"NotNullViolation|DeadlockDetected|QueryCanceled|AdminShutdown|CrashShutdown|"
    r"CannotConnectNow|TooManyConnections|DiskFull|OutOfMemory|SerializationFailure|"
    r"IdleInTransactionSessionTimeout|StatementTimeout|LockTimeout)\b"
)

_KNOWN_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "maxclients",
        "maxmemory",
        "maxmemory-policy",
        "requirepass",
        "appendonly",
        "min-replicas-to-write",
        "max_connections",
        "statement_timeout",
        "lock_timeout",
        "idle_in_transaction_session_timeout",
        "default_transaction_read_only",
        "client_max_body_size",
        "proxy_read_timeout",
        "proxy_connect_timeout",
        "proxy_send_timeout",
        "worker_connections",
        "keepalive_timeout",
        "shared_buffers",
        "work_mem",
        "effective_cache_size",
        "max_wal_size",
        "maxmemory_samples",
    }
)

_SQLSTATE_CANONICAL: dict[str, str] = {
    "40P01": "deadlock",
    "55P03": "lock_timeout",
    "57014": "statement_timeout",
    "53300": "maxclients",
    "53100": "disk_full",
    "53200": "oom",
}

_ERROR_CODE_CANONICAL: dict[str, str] = {
    "ECONNREFUSED": "connection_refused",
    "ECONNRESET": "connection_reset",
    "ETIMEDOUT": "timeout",
    "ENOTFOUND": "dns_error",
    "EAI_AGAIN": "dns_error",
    "EACCES": "permission_denied",
    "ENOSPC": "disk_full",
    "EADDRINUSE": "address_in_use",
    "E11000": "E11000",
    "NOAUTH": "auth",
    "WRONGTYPE": "wrongtype",
    "OOMKilled": "oom",
    "NOREPLICAS": "no_replicas",
    "CLUSTERDOWN": "cluster_down",
    "READONLY": "readonly",
    "LOADING": "loading",
    "NOSCRIPT": "noscript",
    "MAXCLIENTS": "maxclients",
}

_ERROR_CLASS_ALIASES: dict[str, str] = {
    "econnrefused": "connection_refused",
    "connectionrefused": "connection_refused",
    "err_connection_refused": "connection_refused",
    "connection_refused": "connection_refused",
    "econnreset": "connection_reset",
    "connectionreset": "connection_reset",
    "connection_reset": "connection_reset",
    "etimedout": "timeout",
    "timedout": "timeout",
    "timeout": "timeout",
    "outofmemoryerror": "oom",
    "outofmemory": "oom",
    "oomkilled": "oom",
    "oom": "oom",
    "wrongtype": "wrongtype",
    "maxclients": "maxclients",
    "noauth": "auth",
    "auth": "auth",
    "enospc": "disk_full",
    "diskfull": "disk_full",
    "disk_full": "disk_full",
    "40p01": "deadlock",
    "deadlockdetected": "deadlock",
    "deadlock": "deadlock",
    "55p03": "lock_timeout",
    "locknotavailable": "lock_timeout",
    "locktimeout": "lock_timeout",
    "lock_timeout": "lock_timeout",
    "57014": "statement_timeout",
    "querycanceled": "statement_timeout",
    "statementtimeout": "statement_timeout",
    "statement_timeout": "statement_timeout",
    "53300": "maxclients",
    "toomanyconnections": "maxclients",
    "sslerror": "ssl_error",
    "sslcertverificationerror": "ssl_error",
    "ssl_error": "ssl_error",
    "eaddrinuse": "address_in_use",
    "address_in_use": "address_in_use",
    "eacces": "permission_denied",
    "permission_denied": "permission_denied",
    "e11000": "E11000",
}

_ERROR_CLASS_KEYWORDS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\block[_\s-]?timeout\b|could not obtain row lock|locknotavailable", re.IGNORECASE), "lock_timeout"),
    (
        re.compile(r"\bstatement[_\s-]?timeout\b|canceling statement due to statement timeout", re.IGNORECASE),
        "statement_timeout",
    ),
    (
        re.compile(
            r"\bidle[_\s-]?in[_\s-]?transaction[_\s-]?session[_\s-]?timeout\b|idle in transaction",
            re.IGNORECASE,
        ),
        "idle_in_transaction_timeout",
    ),
    (
        re.compile(r"\bmaxclients\b|max number of clients|too many clients|remaining connection slots", re.IGNORECASE),
        "maxclients",
    ),
    (re.compile(r"\bmaxmemory\b|oom command not allowed|outofmemory|out of memory", re.IGNORECASE), "oom"),
    (
        re.compile(
            r"connection[_\s-]?refus|econnrefused|err_connection_refused|connection\b.{0,60}\brefused\b",
            re.IGNORECASE,
        ),
        "connection_refused",
    ),
    (re.compile(r"\bdeadlock\b|deadlockdetected", re.IGNORECASE), "deadlock"),
    (re.compile(r"connection reset|econnreset", re.IGNORECASE), "connection_reset"),
    (re.compile(r"no space left|enospc|disk full", re.IGNORECASE), "disk_full"),
    (re.compile(r"authentication failed|noauth|password authentication", re.IGNORECASE), "auth"),
    (re.compile(r"\bwrongtype\b", re.IGNORECASE), "wrongtype"),
    (re.compile(r"address already in use|eaddrinuse", re.IGNORECASE), "address_in_use"),
    (re.compile(r"certificate verify failed|sslerror|ssl: certificate_verify_failed", re.IGNORECASE), "ssl_error"),
    (re.compile(r"\btimeout\b|\btimed out\b|gateway time-?out", re.IGNORECASE), "timeout"),
)

_ERROR_LINE_RE = re.compile(
    r"\b(?:FATAL|CRITICAL|ERROR|PANIC|EXCEPTION|OOM|TIMEOUT|TIMED OUT|REFUSED|RESET|"
    r"DENIED|FAILED|FAILURE|DEADLOCK|TRACEBACK|CAUSED BY|WRONGTYPE|NOAUTH)\b|"
    r"(?:ошибк|сбой|авари|упал|завис|недоступн|отказ|переполн|исчерпан|таймаут|превышен|блокировк)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class IncidentFingerprint:
    """Canonical structural fingerprint of an incident or runbook."""

    service: str | None = None
    dependency: str | None = None
    error_class: str | None = None
    http_code: int | None = None
    config_key: str | None = None
    log_template: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "service": self.service,
            "dependency": self.dependency,
            "error_class": self.error_class,
            "http_code": self.http_code,
            "config_key": self.config_key,
            "log_template": self.log_template,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> IncidentFingerprint | None:
        if not isinstance(payload, dict):
            return None
        raw_code = payload.get("http_code")
        http_code: int | None = None
        if raw_code is not None:
            try:
                http_code = int(raw_code)
            except (TypeError, ValueError):
                http_code = None
        return cls(
            service=_canonical_service(payload.get("service")),
            dependency=_canonical_service(payload.get("dependency")),
            error_class=_canonical_error_class(_clean_optional(payload.get("error_class"))),
            http_code=http_code,
            config_key=_clean_optional(payload.get("config_key")),
            log_template=_clean_optional(payload.get("log_template")),
        )

    def canonical_key(self) -> str:
        """Stable JSON key for logs, reports, and memory indexing."""
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))

    def is_complete(self) -> bool:
        """A fingerprint is complete when service and at least one failure discriminator are known."""
        return bool(self.service and (self.error_class or self.config_key))


@dataclass(frozen=True)
class FingerprintComparison:
    """Result of comparing an incident fingerprint with a candidate runbook fingerprint."""

    status: str  # "match" | "mismatch" | "incomplete"
    reason: str
    mismatched_field: str | None = None
    matched_fields: tuple[str, ...] = field(default_factory=tuple)


def _clean_optional(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _canonical_error_class(value: str | None) -> str | None:
    """Normalize known error codes and exception aliases to a shared vocabulary."""
    cleaned = _clean_optional(value)
    if cleaned is None:
        return None
    return _ERROR_CLASS_ALIASES.get(cleaned.lower(), cleaned)


def _extract_http_code(text: str, telemetry: dict[str, Any] | None = None) -> int | None:
    for pattern in _HTTP_CODE_PATTERNS:
        match = pattern.search(text)
        if match:
            try:
                return int(match.group(1))
            except (TypeError, ValueError):
                continue
    if isinstance(telemetry, dict):
        for key in ("probe_status", "status_code", "http_code"):
            raw = telemetry.get(key)
            if raw is None:
                continue
            try:
                code = int(raw)
            except (TypeError, ValueError):
                continue
            if 400 <= code <= 599:
                return code
    return None


def _extract_known_config_key(text: str) -> str | None:
    lowered = text.lower()
    known: list[str] = []
    for key in _KNOWN_CONFIG_KEYS:
        variants = {key, key.replace("_", " "), key.replace("_", "-")}
        if any(
            re.search(rf"(?<![a-z0-9]){re.escape(variant)}(?![a-z0-9])", lowered)
            for variant in variants
        ):
            known.append(key)
    if known:
        return sorted(known, key=lambda key: (-len(key), key))[0]
    return None


def _extract_config_key(text: str, config_drift_keys: list[str] | None = None) -> str | None:
    drift_keys = [str(key).strip().lower() for key in (config_drift_keys or []) if str(key).strip()]
    if drift_keys:
        # Prefer a drift key explicitly mentioned in the log; otherwise use the first sorted key.
        lowered = text.lower()
        mentioned = [key for key in drift_keys if key in lowered]
        return sorted(mentioned or drift_keys)[0]

    # Only known configuration keys are trusted; arbitrary snake_case tokens in prose
    # (for example ``fetch_head`` or ``node_modules``) are not configuration keys.
    return _extract_known_config_key(text)


def _extract_error_class(text: str, config_key: str | None = None) -> str | None:
    sqlstate = _SQLSTATE_RE.search(text)
    if sqlstate:
        raw = sqlstate.group(0).upper()
        return _SQLSTATE_CANONICAL.get(raw, raw)
    code = _ERROR_CODE_RE.search(text)
    if code:
        raw = code.group(0)
        return _ERROR_CODE_CANONICAL.get(raw, raw.upper())
    for pattern, label in _ERROR_CLASS_KEYWORDS:
        if pattern.search(text):
            return label
    exception = _EXCEPTION_RE.search(text)
    if exception:
        return _canonical_error_class(exception.group(0))
    if config_key:
        return _canonical_error_class(config_key)
    return None


def _extract_dependency(
    text: str,
    service: str | None,
    telemetry: dict[str, Any] | None = None,
) -> str | None:
    own = _canonical_service(service)
    if isinstance(telemetry, dict):
        for key in ("dep_errors_delta", "dep_onset_ts"):
            mapping = telemetry.get(key)
            if not isinstance(mapping, dict):
                continue
            candidates: list[str] = []
            for raw_name, raw_value in mapping.items():
                try:
                    numeric = float(raw_value)
                except (TypeError, ValueError):
                    continue
                if numeric > 0:
                    canonical = _canonical_service(str(raw_name))
                    if canonical and canonical != own:
                        candidates.append(canonical)
            if candidates:
                return sorted(candidates)[0]
    lowered = text.lower()
    for canon, aliases in _SERVICE_ALIASES.items():
        if canon == own:
            continue
        if any(re.search(rf"\b{re.escape(alias)}\b", lowered) for alias in aliases):
            return canon
    return None


_KV_DYNAMIC_RE = re.compile(r"(=\s*)([^\s,;]+)")


def _normalize_fingerprint_template(line: str) -> str:
    """Normalize a log line into a stable template, masking dynamic key=value identifiers."""
    template = normalize_log_template(line)
    if not template:
        return ""

    def _mask(match: re.Match[str]) -> str:
        value = match.group(2)
        if any(ch.isdigit() for ch in value) or "<" in value:
            return f"{match.group(1)}<val>"
        return match.group(0)

    return _KV_DYNAMIC_RE.sub(_mask, template)


def _select_error_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    for line in lines:
        if _ERROR_LINE_RE.search(line):
            return line
    return lines[0]


def _clean_log_text(raw_log: str) -> str:
    """Strip transport wrappers when available, falling back to the raw sanitized text."""
    try:
        from src.agent.tools.log_parser import strip_transport_wrappers

        cleaned = strip_transport_wrappers(raw_log)
        return cleaned or raw_log
    except Exception:  # pragma: no cover - defensive fallback for minimal environments
        return raw_log


def _probe_facts_dict(probe_facts: Any) -> dict[str, Any]:
    if probe_facts is None:
        return {}
    if hasattr(probe_facts, "facts"):
        facts = dict(probe_facts.facts or {})
        for key in ("service", "status", "summary"):
            value = getattr(probe_facts, key, None)
            if value is not None:
                facts.setdefault(key, value)
        return facts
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


def _config_drift_keys_from_probe(probe_facts: Any) -> list[str]:
    facts = _probe_facts_dict(probe_facts)
    drift = facts.get("config_drift")
    if isinstance(drift, dict):
        return [str(key) for key in drift]
    return []


def extract_incident_fingerprint(
    raw_log: str,
    *,
    service: str | None = None,
    telemetry: dict[str, Any] | None = None,
    probe_facts: Any = None,
    config_drift_keys: list[str] | None = None,
) -> IncidentFingerprint:
    """Extract a deterministic structural fingerprint from an incident log and optional facts."""
    safe_log = sanitize_log(str(raw_log or ""))
    cleaned = _clean_log_text(safe_log)
    resolved_service = _canonical_service(service)
    if resolved_service is None:
        try:
            from src.agent.service_detector import detect_target_service

            resolved_service = _canonical_service(detect_target_service(safe_log, service))
        except Exception:  # pragma: no cover - defensive fallback
            resolved_service = None

    drift_keys = list(config_drift_keys or [])
    drift_keys.extend(_config_drift_keys_from_probe(probe_facts))
    config_key = _extract_config_key(cleaned, drift_keys)
    error_class = _extract_error_class(cleaned, config_key)
    http_code = _extract_http_code(safe_log, telemetry)
    dependency = _extract_dependency(cleaned, resolved_service, telemetry)
    error_line = _select_error_line(cleaned)
    log_template = _normalize_fingerprint_template(error_line) or None
    return IncidentFingerprint(
        service=resolved_service,
        dependency=dependency,
        error_class=error_class,
        http_code=http_code,
        config_key=config_key,
        log_template=log_template,
    )


def derive_runbook_fingerprint(
    runbook_content: str,
    *,
    source_file: str | None = None,
    title: str | None = None,
) -> IncidentFingerprint:
    """Derive a candidate fingerprint from runbook markdown when no explicit block is present."""
    content = str(runbook_content or "")
    signature = extract_error_signature(content)
    if not title:
        title_match = re.search(r"^#\s*(?:Title:\s*)?(.+)$", content, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else None
    symptoms_match = re.search(r"##\s*Symptoms\s*\n(.*?)(?:\n##|\Z)", content, re.IGNORECASE | re.DOTALL)
    symptoms = symptoms_match.group(1) if symptoms_match else ""
    focus = "\n".join(part for part in (title or "", signature, symptoms) if part).strip()
    if not focus:
        focus = content[:1200]

    service: str | None = None
    if source_file:
        stem = str(source_file).strip().lower()
        if "_" in stem:
            service = _canonical_service(stem.split("_", 1)[0])
    if service is None and title:
        lowered = title.lower()
        for canon, aliases in _SERVICE_ALIASES.items():
            if any(re.search(rf"\b{re.escape(alias)}\b", lowered) for alias in aliases):
                service = canon
                break

    config_key = _extract_known_config_key(focus)
    if source_file:
        stem_key = _extract_known_config_key(Path(str(source_file)).stem)
        if stem_key and (config_key is None or len(stem_key) > len(config_key)):
            config_key = stem_key
    error_class = _extract_error_class(focus, config_key)
    http_code = _extract_http_code(focus)
    log_template = _normalize_fingerprint_template(signature or _select_error_line(focus)) or None
    return IncidentFingerprint(
        service=service,
        dependency=None,
        error_class=error_class,
        http_code=http_code,
        config_key=config_key,
        log_template=log_template,
    )


def compare_fingerprints(
    incident: IncidentFingerprint,
    candidate: IncidentFingerprint | None,
) -> FingerprintComparison:
    """Compare incident and candidate fingerprints using hard structural fields."""
    if candidate is None:
        return FingerprintComparison(status="incomplete", reason="candidate_fingerprint_missing")

    if incident.service and candidate.service and incident.service != candidate.service:
        return FingerprintComparison(
            status="mismatch",
            reason=f"service mismatch: incident={incident.service} candidate={candidate.service}",
            mismatched_field="service",
        )

    if incident.config_key and candidate.config_key and incident.config_key != candidate.config_key:
        return FingerprintComparison(
            status="mismatch",
            reason=f"config_key mismatch: incident={incident.config_key} candidate={candidate.config_key}",
            mismatched_field="config_key",
        )

    if incident.http_code is not None and candidate.http_code is not None and incident.http_code != candidate.http_code:
        return FingerprintComparison(
            status="mismatch",
            reason=f"http_code mismatch: incident={incident.http_code} candidate={candidate.http_code}",
            mismatched_field="http_code",
        )

    config_key_equal = bool(incident.config_key and candidate.config_key and incident.config_key == candidate.config_key)
    if (
        not config_key_equal
        and incident.error_class
        and candidate.error_class
        and incident.error_class.lower() != candidate.error_class.lower()
    ):
        return FingerprintComparison(
            status="mismatch",
            reason=f"error_class mismatch: incident={incident.error_class} candidate={candidate.error_class}",
            mismatched_field="error_class",
        )

    matched: list[str] = []
    if incident.service and candidate.service and incident.service == candidate.service:
        matched.append("service")
    if config_key_equal:
        matched.append("config_key")
    if incident.error_class and candidate.error_class and incident.error_class.lower() == candidate.error_class.lower():
        matched.append("error_class")
    if incident.http_code is not None and candidate.http_code is not None and incident.http_code == candidate.http_code:
        matched.append("http_code")
    if incident.log_template and candidate.log_template and incident.log_template == candidate.log_template:
        matched.append("log_template")

    if not incident.is_complete():
        return FingerprintComparison(
            status="incomplete",
            reason="incident fingerprint lacks service or failure discriminator",
            matched_fields=tuple(matched),
        )
    if not candidate.is_complete():
        return FingerprintComparison(
            status="incomplete",
            reason="candidate fingerprint lacks service or failure discriminator",
            matched_fields=tuple(matched),
        )
    if "service" in matched and any(field in matched for field in ("config_key", "error_class", "log_template")):
        return FingerprintComparison(
            status="match",
            reason="structural fingerprint matched",
            matched_fields=tuple(matched),
        )
    return FingerprintComparison(
        status="incomplete",
        reason="no shared structural failure discriminator",
        matched_fields=tuple(matched),
    )


def apply_fingerprint_policy(
    comparison: FingerprintComparison,
    policy: str | None,
) -> tuple[bool, str, str]:
    """Return ``(allowed, status, reason)`` for the configured fingerprint policy."""
    normalized = (policy or "lenient").strip().lower()
    if normalized == "off":
        return True, "off", "fingerprint gate disabled"
    if comparison.status == "mismatch":
        return False, "mismatch", comparison.reason
    if comparison.status == "match":
        return True, "match", comparison.reason
    if normalized == "strict":
        return False, "incomplete", comparison.reason
    return True, "incomplete", comparison.reason


def fingerprint_from_runbook_metadata(
    metadata_fingerprint: dict[str, Any] | None,
    runbook_content: str,
    *,
    source_file: str | None = None,
    title: str | None = None,
) -> IncidentFingerprint:
    """Prefer an explicit runbook fingerprint block, otherwise derive one from content."""
    explicit = IncidentFingerprint.from_dict(metadata_fingerprint)
    if explicit is not None and (explicit.service or explicit.error_class or explicit.config_key):
        return explicit
    return derive_runbook_fingerprint(runbook_content, source_file=source_file, title=title)


def distinctive_tokens_for_fingerprint(text: str, service: str | None = None) -> tuple[set[str], set[str]]:
    """Expose distinctive token extraction for callers that need fingerprint diagnostics."""
    return _distinctive_tokens(text, service=service)


def coerce_fingerprint_dict(value: Any) -> dict[str, Any] | None:
    """Normalize an IncidentFingerprint or mapping into a canonical metadata dictionary."""
    if value is None:
        return None
    if isinstance(value, IncidentFingerprint):
        parsed = value
    elif isinstance(value, dict):
        parsed = IncidentFingerprint.from_dict(value)
    else:
        return None
    if parsed is None:
        return None
    payload = parsed.to_dict()
    for key in ("service", "dependency", "error_class", "config_key", "log_template"):
        if isinstance(payload.get(key), str):
            payload[key] = sanitize_log(payload[key])
    return payload
