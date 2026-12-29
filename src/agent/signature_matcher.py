"""Distinctive-signature matcher resistant to same-service sibling collisions."""

from __future__ import annotations

import re

from src.jev.features import _SERVICE_ALIASES, _canonical_service

_SIG_LINE_RE = re.compile(r"-\s*Error signature:\s*`([^`]+)`", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[A-Za-z0-9_.-]{4,}")
_WS_RE = re.compile(r"\s+")
_CONFIG_PARAM_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_ERROR_CODE_RE = re.compile(r"\b(?:[A-Z]{2,}[0-9]{2,}|[0-9]{3,5}|40P01|55P03|25P02|OOM|NOAUTH|ENOSPC)\b")

_OPS_STOPWORDS = frozenset(
    {
        "error",
        "errors",
        "fatal",
        "critical",
        "warn",
        "warning",
        "info",
        "debug",
        "exception",
        "fault",
        "failed",
        "failure",
        "timeout",
        "timed",
        "canceling",
        "canceled",
        "aborted",
        "statement",
        "transaction",
        "query",
        "queries",
        "connection",
        "connections",
        "connect",
        "client",
        "clients",
        "server",
        "service",
        "request",
        "requests",
        "response",
        "limit",
        "limits",
        "reached",
        "exceeded",
        "during",
        "while",
        "running",
        "unable",
        "cannot",
        "invalid",
        "unknown",
        "relation",
        "tuple",
        "table",
        "number",
        "value",
        "configured",
        "detected",
        "operation",
        "against",
        "when",
        "from",
        "with",
        "that",
        "this",
        "http",
        "status",
    }
)

_ALL_SERVICE_WORDS = frozenset(
    alias for aliases in _SERVICE_ALIASES.values() for alias in aliases
)


def _normalize(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def extract_error_signature(runbook_content: str) -> str:
    """Extract the explicit error signature line or first title from runbook markdown."""
    match = _SIG_LINE_RE.search(runbook_content)
    if match:
        return match.group(1).strip()
    for line in runbook_content.splitlines():
        if line.startswith("# "):
            return line.removeprefix("# ").replace("Title:", "").strip()
    return ""


def _distinctive_tokens(text: str, service: str | None = None) -> tuple[set[str], set[str]]:
    """Return (distinctive_tokens, config_param_tokens) with service names and stopwords stripped."""
    canon_svc = _canonical_service(service) if service else None
    excluded = _OPS_STOPWORDS | _ALL_SERVICE_WORDS
    if canon_svc:
        excluded = excluded | {canon_svc}

    distinctive: set[str] = set()
    params: set[str] = set()
    for raw in _TOKEN_RE.findall(text):
        low = raw.lower().strip("._-")
        if len(low) < 4 or low in excluded:
            continue
        is_param = bool(_CONFIG_PARAM_RE.fullmatch(low))
        is_code = bool(_ERROR_CODE_RE.fullmatch(raw))
        is_class = (
            raw[:1].isupper()
            and any(ch.isupper() for ch in raw[1:])
            and (
                raw.endswith(("Error", "Exception", "Fault"))
                or (len(raw) >= 6 and raw.isalpha() and any(ch.islower() for ch in raw))
            )
        )
        if is_param:
            params.add(low)
            distinctive.add(low)
        elif is_code or is_class or "_" in low or any(ch.isdigit() for ch in low):
            distinctive.add(low)
    return distinctive, params


def _drift_key_matches_text(key: str, params: set[str], norm_text: str) -> bool:
    """Return True if a config_drift key matches snake_case params or spaced prose in text."""
    if key in params:
        return True
    if len(key) < 6:
        return False
    phrase = key.replace("_", " ")
    return bool(
        re.search(rf"\b{re.escape(key)}\b", norm_text)
        or re.search(rf"\b{re.escape(phrase)}\b", norm_text)
    )


def match_distinctive_signature(
    raw_log: str,
    runbook_content: str,
    *,
    service: str | None = None,
    config_drift_keys: list[str] | set[str] | None = None,
    exact_reference_log: str | None = None,
) -> bool:
    """Return True only on exact match, matching config_drift parameter, or distinctive identifier overlap.

    Prevents same-service sibling collisions (e.g. ``statement_timeout`` vs ``lock_timeout``)
    that defeat naive ``>= 2 generic tokens`` checks.
    """
    norm_raw = _normalize(raw_log)
    if not norm_raw:
        return False
    if exact_reference_log and norm_raw == _normalize(exact_reference_log):
        return True

    signature = extract_error_signature(runbook_content)
    norm_sig = _normalize(signature)
    if norm_sig and len(norm_sig) >= 12 and norm_sig in norm_raw:
        return True

    sig_tokens, sig_params = _distinctive_tokens(signature, service=service)
    raw_tokens, raw_params = _distinctive_tokens(raw_log, service=service)
    drift_norm = {k.strip().lower() for k in (config_drift_keys or ()) if k and k.strip()}

    if drift_norm:
        matched_drift = {k for k in drift_norm if _drift_key_matches_text(k, sig_params, norm_sig)}
        if matched_drift:
            return True
        # Explicit config_drift contradiction always rejects the wrong sibling runbook.
        if sig_params:
            return False

    # Parameter token present in raw log MUST match signature's parameter set if both define one.
    if sig_params and raw_params and not (sig_params & raw_params):
        return False

    # Require at least one distinctive identifier/parameter/code token present in both.
    overlap = sig_tokens & raw_tokens
    if overlap:
        return True
    # Substring fallback strictly for distinctive snake_case parameter names in prose (e.g. "maxclients").
    return any(tok in norm_raw for tok in sig_params if len(tok) >= 6)
