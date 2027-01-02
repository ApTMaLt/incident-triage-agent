"""Structural incident fingerprint extraction and compatibility gate.

The fingerprint is a deterministic, cheap representation of an incident:
``(service, dependency, error_class, http_code, config_key, log_template)``.
It is intentionally independent from embeddings so sibling failures on the same
service (for example ``lock_timeout`` vs ``statement_timeout``) cannot collide.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.agent.log_localizer import normalize_log_template
from src.agent.signature_matcher import (
    _distinctive_tokens,
    extract_error_signature,
)
from src.core.sanitizer import sanitize_log
from src.jev.features import _SERVICE_ALIASES

# Fingerprint service detection extends the router's service vocabulary with
# infrastructure components that appear as runbook subjects (Linux limits, TLS,
# DNS, runtimes, tooling). Keeping this map local avoids changing router features.
_FINGERPRINT_SERVICE_ALIASES: dict[str, tuple[str, ...]] = {
    **_SERVICE_ALIASES,
    "docker": ("docker", "docker daemon", "docker-compose", "docker compose", "dockerd"),
    "linux": (
        "linux",
        "ubuntu",
        "debian",
        "systemd",
        "ulimit",
        "emfile",
        "enfile",
        "nofile",
        "max file descriptors",
        "maximum open files",
        "too many open files",
        "os error",
    ),
    "ssl": (
        "ssl",
        "tls",
        "x509",
        "openssl",
        "certificate has expired",
        "expired certificate",
        "certificate verify failed",
        "certificate_verify_failed",
        "certificate signed by unknown authority",
    ),
    "dns": (
        "dns",
        "name resolution",
        "temporary failure resolving",
        "servfail",
        "nxdomain",
        "eai_again",
        "enotfound",
        "coredns",
    ),
    "jvm": ("jvm", "java", "outofmemoryerror", "gc overhead limit exceeded"),
    "nodejs": ("nodejs", "node.js", "javascript heap"),
    "python": ("python", "python3", "requests.exceptions"),
    "ssh": ("ssh", "sshd", "kex_exchange_identification", "publickey"),
    "git": ("git",),
    "terraform": ("terraform", "terraform state lock"),
    "ansible": ("ansible",),
    "haproxy": ("haproxy", "layer7 timeout"),
    "prometheus": ("prometheus", "promql", "tsdb"),
}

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
    "23505": "duplicate_key",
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
    "misconf": "misconf",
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
    "23505": "duplicate_key",
    "uniqueviolation": "duplicate_key",
    "duplicate_key": "duplicate_key",
    "eacces": "permission_denied",
    "permission_denied": "permission_denied",
    "e11000": "E11000",
    "too_many_open_files": "too_many_open_files",
    "emfile": "too_many_open_files",
    "enfile": "too_many_open_files",
    "dns_error": "dns_error",
    "broker_unavailable": "broker_unavailable",
    "docker_unavailable": "docker_unavailable",
}

_COMPATIBLE_CONFIG_KEY_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"maxmemory", "maxmemory-policy", "maxmemory_samples"}),
)


def _config_keys_compatible(left: str, right: str) -> bool:
    if left == right:
        return True
    l_low, r_low = left.lower(), right.lower()
    return any(l_low in grp and r_low in grp for grp in _COMPATIBLE_CONFIG_KEY_GROUPS)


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
        re.compile(
            r"\btoo many open files\b|\bemfile\b|\benfile\b|\bnofile\b|max file descriptors|"
            r"maximum open files|\bulimit\b",
            re.IGNORECASE,
        ),
        "too_many_open_files",
    ),
    (
        re.compile(r"\bmaxclients\b|max number of clients|too many clients|remaining connection slots", re.IGNORECASE),
        "maxclients",
    ),
    (re.compile(r"\bmaxmemory\b|oom command not allowed|outofmemory|out of memory", re.IGNORECASE), "oom"),
    # Placed strictly AFTER "oom" so redis_oom_maxmemory.md (which mentions MISCONF in Symptoms) stays "oom",
    # while still firing before _EXCEPTION_RE so ResponseError: MISCONF maps cleanly to "misconf".
    (re.compile(r"\bmisconf\b|stop-writes-on-bgsave-error|unable to persist.*rdb", re.IGNORECASE), "misconf"),
    (
        re.compile(
            r"connection[_\s-]?refus|econnrefused|err_connection_refused|connection\b.{0,60}\brefused\b",
            re.IGNORECASE,
        ),
        "connection_refused",
    ),
    (re.compile(r"\bdeadlock\b|deadlockdetected", re.IGNORECASE), "deadlock"),
    (re.compile(r"duplicate key value violates unique constraint|\b23505\b|\buniqueviolation\b|duplicate key on insert", re.IGNORECASE), "duplicate_key"),
    (re.compile(r"\baddress (?:already )?in use\b|\beaddrinuse\b|\bbind\(\).{0,40}failed\s*\(98:", re.IGNORECASE), "address_in_use"),
    (re.compile(r"connection reset|econnreset", re.IGNORECASE), "connection_reset"),
    (re.compile(r"no space left|enospc|disk full", re.IGNORECASE), "disk_full"),
    (
        re.compile(
            r"temporary failure resolving|name resolution|servfail|nxdomain|eai_again|enotfound|coredns",
            re.IGNORECASE,
        ),
        "dns_error",
    ),
    (
        re.compile(
            r"broker may not be available|connection to node|node\s+\d+\s+disconnected|"
            r"error connecting to kafka broker",
            re.IGNORECASE,
        ),
        "broker_unavailable",
    ),
    (
        re.compile(
            r"read-only directory|unwritable data directory|missing or unwritable|permission denied",
            re.IGNORECASE,
        ),
        "permission_denied",
    ),
    (
        re.compile(
            r"could not find a valid docker environment|cannot connect to the docker daemon|docker daemon",
            re.IGNORECASE,
        ),
        "docker_unavailable",
    ),
    (re.compile(r"authentication failed|noauth|password authentication", re.IGNORECASE), "auth"),
    (re.compile(r"\bwrongtype\b", re.IGNORECASE), "wrongtype"),
    (
        re.compile(r"refusing to merge unrelated histories|unrelated histories", re.IGNORECASE),
        "unrelated_histories",
    ),
    (
        re.compile(r"directory index of .* is forbidden|directory index.*forbidden", re.IGNORECASE),
        "directory_index_forbidden",
    ),
    (
        re.compile(r"unbound (?:immediate )?persistentvolumeclaims?", re.IGNORECASE),
        "unbound_pvc",
    ),
    (
        re.compile(
            r"invalid parameter:\s*redirect_uri.{0,200}(?:logout|post_logout_redirect_uri)|"
            r"(?:logout|post_logout_redirect_uri).{0,200}invalid parameter:\s*redirect_uri",
            re.IGNORECASE | re.DOTALL,
        ),
        "invalid_redirect_uri_logout",
    ),
    (
        re.compile(r"invalid parameter:\s*redirect_uri", re.IGNORECASE),
        "invalid_redirect_uri",
    ),
    (
        re.compile(r"request entity too large|client intended to send too large body", re.IGNORECASE),
        "request_entity_too_large",
    ),
    (
        re.compile(r"connect\(\) to unix:|unix socket.*failed|unix:/.*\.sock.*failed", re.IGNORECASE),
        "unix_socket_failed",
    ),
    (
        re.compile(
            r"certificate verify failed|sslerror|ssl: certificate_verify_failed|"
            r"certificate has expired|expired certificate|x509: certificate|"
            r"certificate signed by unknown authority",
            re.IGNORECASE,
        ),
        "ssl_error",
    ),
    (re.compile(r"\btimeout\b|\btimed out\b|gateway time-?out", re.IGNORECASE), "timeout"),
)

# Minimum token Jaccard similarity between normalized log templates for a
# sibling candidate to be considered distinguishable by its log template.
# 0.1 is a deliberately low a priori threshold (any non-trivial token overlap).
# Held-out split evaluation (real_v6 test/cal, real_v5 test/cal, so_clean
# test/cal) is documented in docs/VERIFIED_FAST_PATH_EVAL.md: raising it to 0.2
# removes one sibling false positive on real_v6 cal but loses correct answers on
# test/train, so 0.1 is kept as the conservative default.
SIBLING_LOG_TEMPLATE_THRESHOLD = 0.1

_TOKEN_RE = re.compile(r"[a-z0-9_]+")

_ERROR_LINE_RE = re.compile(
    r"\b(?:FATAL|CRITICAL|ERROR|PANIC|EXCEPTION|OOM|TIMEOUT|TIMED OUT|REFUSED|RESET|"
    r"DENIED|FAILED|FAILURE|DEADLOCK|DUPLICATE KEY|ADDRESS (?:ALREADY )?IN USE|TRACEBACK|CAUSED BY|WRONGTYPE|NOAUTH|MISCONF|"
    r"OUTOFMEMORYERROR|OUTOFMEMORY|SERVICE UNAVAILABLE|UNAVAILABLE|GATEWAY TIME-?OUT|"
    r"PERMISSION DENIED|ACCESS DENIED|NO SPACE LEFT|TOO MANY OPEN FILES|"
    r"CONNECTION REFUSED|CONNECTION RESET|ADDRESS ALREADY IN USE|"
    r"GC OVERHEAD LIMIT|HEAP SPACE)\b|"
    r"(?:ошибк|сбой|авари|упал|завис|недоступн|отказ|переполн|исчерпан|таймаут|превышен|блокировк)",
    re.IGNORECASE,
)

_ERROR_SNIPPET_RADIUS_BEFORE = 80
_ERROR_SNIPPET_RADIUS_AFTER = 120
_QUOTED_ERROR_RE = re.compile(r'["\']([^"\'\n]{1,160})["\']')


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
            service=_canonical_fingerprint_service(payload.get("service")),
            dependency=_canonical_fingerprint_service(payload.get("dependency")),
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
    incident_complete: bool = True
    candidate_complete: bool = True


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


def _canonical_fingerprint_service(name: str | None) -> str | None:
    """Canonicalize a service name using the fingerprint service vocabulary."""
    from src.jev.features import GENERIC_APP_SERVICES

    if not name or not name.strip():
        return None
    low = name.strip().lower()
    if low in GENERIC_APP_SERVICES:
        return None
    for canon, aliases in _FINGERPRINT_SERVICE_ALIASES.items():
        if low == canon or low in aliases:
            return canon
    return low


def _alias_in_text(text_lower: str, alias: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(alias.lower())}(?![a-z0-9])"
    return re.search(pattern, text_lower) is not None


def _service_from_telemetry(
    telemetry: dict[str, Any] | None,
    probe_facts: Any = None,
) -> str | None:
    """Return an explicit service from telemetry or probe facts, if present."""
    if isinstance(telemetry, dict):
        for key in ("service", "service_name", "root_service"):
            value = telemetry.get(key)
            if isinstance(value, str) and value.strip():
                return _canonical_fingerprint_service(value)
        affected = telemetry.get("affected_services")
        if isinstance(affected, list):
            names = {
                _canonical_fingerprint_service(str(item))
                for item in affected
                if str(item).strip()
            }
            names.discard(None)
            if len(names) == 1:
                return next(iter(names))
    facts = _probe_facts_dict(probe_facts)
    for key in ("service", "service_name"):
        value = facts.get(key)
        if isinstance(value, str) and value.strip():
            return _canonical_fingerprint_service(value)
    return None


def _detect_service_from_log(text: str, *, focus_text: str | None = None) -> str | None:
    """Detect a service from log aliases only when the signal is unambiguous.

    The error line is preferred over the full log. Within a source, the service
    with the longest matched alias wins; a tie between services is treated as
    ambiguous and returns ``None`` instead of guessing.
    """

    def _best(source: str) -> str | None:
        lowered = source.lower()
        if not lowered.strip():
            return None
        scores: dict[str, tuple[int, int]] = {}
        for canon, aliases in _FINGERPRINT_SERVICE_ALIASES.items():
            best_len = 0
            best_pos: int | None = None
            for alias in aliases:
                match = re.search(
                    rf"(?<![a-z0-9]){re.escape(alias.lower())}(?![a-z0-9])",
                    lowered,
                )
                if not match:
                    continue
                length = len(alias)
                if length > best_len or (
                    length == best_len and (best_pos is None or match.start() < best_pos)
                ):
                    best_len = length
                    best_pos = match.start()
            if best_len:
                scores[canon] = (best_len, best_pos if best_pos is not None else 0)
        try:
            from src.core.service_registry import service_registry

            for prefix, target in service_registry.registered_fqcn_mappings.items():
                if prefix.lower() in lowered:
                    canonical = _canonical_fingerprint_service(target)
                    if canonical:
                        length = len(prefix)
                        pos = lowered.find(prefix.lower())
                        current = scores.get(canonical)
                        if current is None or length > current[0]:
                            scores[canonical] = (length, pos)
        except Exception:  # pragma: no cover - defensive fallback for minimal environments
            pass
        if not scores:
            return None
        ranked = sorted(scores.items(), key=lambda item: (-item[1][0], item[1][1], item[0]))
        if len(ranked) > 1 and ranked[1][1][0] == ranked[0][1][0]:
            return None
        return ranked[0][0]

    for source in (focus_text, text):
        if source:
            found = _best(source)
            if found:
                return found
    return None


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
    *,
    focus_text: str | None = None,
) -> str | None:
    own = _canonical_fingerprint_service(service)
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
                    canonical = _canonical_fingerprint_service(str(raw_name))
                    if canonical and canonical != own:
                        candidates.append(canonical)
            if candidates:
                return sorted(candidates)[0]

    def _find(source: str) -> str | None:
        lowered = source.lower()
        candidates: list[tuple[int, int, str]] = []
        for canon, aliases in _FINGERPRINT_SERVICE_ALIASES.items():
            if canon == own:
                continue
            best_len = 0
            best_pos: int | None = None
            for alias in aliases:
                match = re.search(
                    rf"(?<![a-z0-9]){re.escape(alias.lower())}(?![a-z0-9])",
                    lowered,
                )
                if not match:
                    continue
                length = len(alias)
                if length > best_len or (
                    length == best_len and (best_pos is None or match.start() < best_pos)
                ):
                    best_len = length
                    best_pos = match.start()
            if best_len:
                candidates.append((-best_len, best_pos if best_pos is not None else 0, canon))
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][2]

    for source in (focus_text, text):
        if source:
            found = _find(source)
            if found:
                return found
    return None


_KV_DYNAMIC_RE = re.compile(r"(=\s*)([^\s,;]+)")


def _unquote_error_phrases(line: str) -> str:
    """Keep quoted error phrases visible instead of masking them as ``<str>``."""

    def _replace(match: re.Match[str]) -> str:
        inner = match.group(1)
        if _ERROR_LINE_RE.search(inner):
            return inner
        return match.group(0)

    return _QUOTED_ERROR_RE.sub(_replace, line)


def _normalize_fingerprint_template(line: str) -> str:
    """Normalize a log line into a stable template, masking dynamic key=value identifiers."""
    template = normalize_log_template(_unquote_error_phrases(line))
    if not template:
        return ""

    def _mask(match: re.Match[str]) -> str:
        value = match.group(2)
        if any(ch.isdigit() for ch in value) or "<" in value:
            return f"{match.group(1)}<val>"
        return match.group(0)

    return _KV_DYNAMIC_RE.sub(_mask, template)


def _focus_error_snippet(line: str, match: re.Match[str]) -> str:
    """Return a bounded window around the error phrase for long single-line logs."""
    if len(line) <= 200:
        return line
    start = max(0, match.start() - _ERROR_SNIPPET_RADIUS_BEFORE)
    end = min(len(line), match.end() + _ERROR_SNIPPET_RADIUS_AFTER)
    if start > 0:
        space = line.find(" ", start)
        if 0 <= space < match.start():
            start = space + 1
    if end < len(line):
        space = line.rfind(" ", match.end(), end)
        if space > match.end():
            end = space
    return line[start:end].strip()


def _select_error_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    for line in lines:
        match = _ERROR_LINE_RE.search(line)
        if match:
            return _focus_error_snippet(line, match)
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
    error_line = _select_error_line(cleaned)
    resolved_service = _service_from_telemetry(telemetry, probe_facts)
    if resolved_service is None:
        resolved_service = _canonical_fingerprint_service(service)
    if resolved_service is None:
        resolved_service = _detect_service_from_log(safe_log, focus_text=error_line)

    drift_keys = list(config_drift_keys or [])
    drift_keys.extend(_config_drift_keys_from_probe(probe_facts))
    config_key = _extract_config_key(cleaned, drift_keys)
    error_class = _extract_error_class(cleaned, config_key)
    http_code = _extract_http_code(safe_log, telemetry)
    dependency = _extract_dependency(
        cleaned,
        resolved_service,
        telemetry,
        focus_text=error_line,
    )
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
            service = _canonical_fingerprint_service(stem.split("_", 1)[0])
    if service is None and title:
        lowered = title.lower()
        for canon, aliases in _FINGERPRINT_SERVICE_ALIASES.items():
            if any(_alias_in_text(lowered, alias) for alias in aliases):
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


def log_template_similarity(first: str | None, second: str | None) -> float:
    """Return token Jaccard similarity between two normalized log templates."""
    first_tokens = set(_TOKEN_RE.findall((first or "").lower()))
    second_tokens = set(_TOKEN_RE.findall((second or "").lower()))
    if not first_tokens or not second_tokens:
        return 0.0
    return len(first_tokens & second_tokens) / len(first_tokens | second_tokens)


def find_sibling_fingerprints(
    candidate: IncidentFingerprint,
    others: Iterable[IncidentFingerprint],
) -> list[IncidentFingerprint]:
    """Return fingerprints that share the candidate's service and failure class.

    Callers pass only *other* runbooks (excluding the candidate itself). A sibling
    shares the service and either the canonical ``error_class`` or the ``http_code``.
    """
    siblings: list[IncidentFingerprint] = []
    for other in others:
        if candidate.service and other.service and candidate.service != other.service:
            continue
        same_error = bool(
            candidate.error_class
            and other.error_class
            and candidate.error_class.lower() == other.error_class.lower()
        )
        same_http = (
            candidate.http_code is not None
            and other.http_code is not None
            and candidate.http_code == other.http_code
        )
        if same_error or same_http:
            siblings.append(other)
    return siblings


def compare_fingerprints(
    incident: IncidentFingerprint,
    candidate: IncidentFingerprint | None,
    *,
    sibling_fingerprints: Iterable[IncidentFingerprint] | None = None,
) -> FingerprintComparison:
    """Compare incident and candidate fingerprints using hard structural fields.

    When ``sibling_fingerprints`` is provided and another sibling also matches the
    incident on ``service`` plus ``error_class``/``http_code``, the candidate must
    carry an additional discriminator (``dependency``, ``config_key``, or a log
    template similarity above ``SIBLING_LOG_TEMPLATE_THRESHOLD`` that is at least
    as good as every matching sibling). Otherwise the comparison is ``ambiguous``
    and the gate abstains instead of picking a sibling.
    """
    incident_complete = incident.is_complete()
    if candidate is None:
        return FingerprintComparison(
            status="incomplete",
            reason="candidate_fingerprint_missing",
            incident_complete=incident_complete,
            candidate_complete=False,
        )
    candidate_complete = candidate.is_complete()

    service_equal = bool(incident.service and candidate.service and incident.service == candidate.service)
    dependency_match = bool(
        (incident.dependency and candidate.dependency and incident.dependency == candidate.dependency)
        or (incident.dependency and candidate.service and incident.dependency == candidate.service)
        or (candidate.dependency and incident.service and candidate.dependency == incident.service)
    )
    if incident.service and candidate.service and incident.service != candidate.service:
        return FingerprintComparison(
            status="mismatch",
            reason=f"service mismatch: incident={incident.service} candidate={candidate.service}",
            mismatched_field="service",
            incident_complete=incident_complete,
            candidate_complete=candidate_complete,
        )

    if incident.config_key and candidate.config_key and not _config_keys_compatible(incident.config_key, candidate.config_key):
        return FingerprintComparison(
            status="mismatch",
            reason=f"config_key mismatch: incident={incident.config_key} candidate={candidate.config_key}",
            mismatched_field="config_key",
            incident_complete=incident_complete,
            candidate_complete=candidate_complete,
        )

    if incident.http_code is not None and candidate.http_code is not None and incident.http_code != candidate.http_code:
        return FingerprintComparison(
            status="mismatch",
            reason=f"http_code mismatch: incident={incident.http_code} candidate={candidate.http_code}",
            mismatched_field="http_code",
            incident_complete=incident_complete,
            candidate_complete=candidate_complete,
        )

    config_key_equal = bool(
        incident.config_key and candidate.config_key and _config_keys_compatible(incident.config_key, candidate.config_key)
    )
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
            incident_complete=incident_complete,
            candidate_complete=candidate_complete,
        )

    matched: list[str] = []
    if service_equal:
        matched.append("service")
    if dependency_match:
        matched.append("dependency")
    if config_key_equal:
        matched.append("config_key")
    if incident.error_class and candidate.error_class and incident.error_class.lower() == candidate.error_class.lower():
        matched.append("error_class")
    if incident.http_code is not None and candidate.http_code is not None and incident.http_code == candidate.http_code:
        matched.append("http_code")
    if incident.log_template and candidate.log_template and incident.log_template == candidate.log_template:
        matched.append("log_template")

    if not incident_complete:
        return FingerprintComparison(
            status="incomplete",
            reason="incident fingerprint lacks service or failure discriminator",
            matched_fields=tuple(matched),
            incident_complete=False,
            candidate_complete=candidate_complete,
        )
    if not candidate_complete:
        return FingerprintComparison(
            status="incomplete",
            reason="candidate fingerprint lacks service or failure discriminator",
            matched_fields=tuple(matched),
            incident_complete=True,
            candidate_complete=False,
        )
    if any(field in matched for field in ("service", "dependency")) and any(
        field in matched for field in ("config_key", "error_class", "log_template")
    ):
        has_failure_class = "error_class" in matched or "http_code" in matched
        has_discriminator = "config_key" in matched or "dependency" in matched
        if sibling_fingerprints and has_failure_class and not has_discriminator:
            matching_siblings = [
                sibling
                for sibling in sibling_fingerprints
                if compare_fingerprints(incident, sibling).status == "match"
            ]
            if matching_siblings:
                candidate_similarity = log_template_similarity(
                    incident.log_template,
                    candidate.log_template,
                )
                best_sibling_similarity = max(
                    log_template_similarity(incident.log_template, sibling.log_template)
                    for sibling in matching_siblings
                )
                if not (
                    candidate_similarity > SIBLING_LOG_TEMPLATE_THRESHOLD
                    and candidate_similarity >= best_sibling_similarity
                ):
                    return FingerprintComparison(
                        status="ambiguous",
                        reason=(
                            "sibling collision without discriminator: "
                            f"candidate_similarity={candidate_similarity:.3f} "
                            f"best_sibling_similarity={best_sibling_similarity:.3f}"
                        ),
                        matched_fields=tuple(matched),
                        incident_complete=True,
                        candidate_complete=True,
                    )
        return FingerprintComparison(
            status="match",
            reason="structural fingerprint matched",
            matched_fields=tuple(matched),
            incident_complete=True,
            candidate_complete=True,
        )
    return FingerprintComparison(
        status="incomplete",
        reason="no shared structural failure discriminator",
        matched_fields=tuple(matched),
        incident_complete=True,
        candidate_complete=True,
    )


def apply_fingerprint_policy(
    comparison: FingerprintComparison,
    policy: str | None,
) -> tuple[bool, str, str]:
    """Return ``(allowed, status, reason)`` for the configured fingerprint policy.

    ``incomplete_to_assist`` (default) keeps ``FAST_PATH`` gated on ``match``
    (returning ``False, "incomplete", ...`` so ``fast_path.py`` can safely
    downgrade to read-only ``FAST_ASSIST``). ``strict`` blocks any incomplete
    fingerprint. ``lenient`` blocks an incomplete fingerprint when the other
    side is complete, but allows both sides to be incomplete. ``veto`` blocks
    only explicit contradictions (``mismatch``, ``ambiguous``, ``invalid``) and
    allows ``incomplete`` when paired with a calibrated router/exemplar match.
    ``off`` disables the gate entirely.
    """
    normalized = (policy or "strict").strip().lower()
    if normalized == "off":
        return True, "off", "fingerprint gate disabled"
    if comparison.status == "mismatch":
        return False, "mismatch", comparison.reason
    if comparison.status == "ambiguous":
        return False, "ambiguous", comparison.reason
    if comparison.status == "invalid":
        return False, "invalid", comparison.reason
    if comparison.status == "match":
        return True, "match", comparison.reason
    if normalized == "veto":
        return True, "incomplete", comparison.reason
    if normalized in {"strict", "incomplete_to_assist"}:
        return False, "incomplete", comparison.reason
    if not comparison.incident_complete and not comparison.candidate_complete:
        return True, "incomplete", comparison.reason
    return False, "incomplete", comparison.reason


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
