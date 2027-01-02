"""Entity-safe log normalizer for ExemplarMemory embeddings.

Masks volatile runtime entities (timestamps, UUIDs, IPs, hex addresses, trace/request IDs,
Kubernetes pod hash suffixes, HTTP endpoint paths, and quoted dynamic identifiers) while
strictly preserving HTTP status codes, exit codes, SQLSTATE/error codes, exception classes,
snake_case config parameters, and filesystem paths.

Intentionally separate from ``LogTemplateMiner.normalize_line()`` so offline template
clustering keeps its existing behavior unchanged.
"""

from __future__ import annotations

import re

_ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b")
_SYSLOG_TS_RE = re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\b")
_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b")
_HEX_RE = re.compile(r"\b0x[0-9a-f]+\b", re.IGNORECASE)

# Explicit key=value / key:value volatile IDs.
_KV_ID_RE = re.compile(
    r"\b(trace_id|request_id|req_id|span_id|correlation_id|session_id|pid|txid|xid)(\s*[=:]\s*)([\"']?)[^\s\"',;}]+(\3)",
    re.IGNORECASE,
)

# Kubernetes ReplicaSet/Deployment pod hash suffixes (e.g. payments-api-7d9f8c6b4-x9k2m).
_K8S_POD_RE = re.compile(r"\b([a-z][a-z0-9]*(?:-[a-z0-9]+)*)-[0-9a-f]{8,10}-[a-z0-9]{5}\b")

# HTTP endpoint paths ONLY in explicit HTTP/URL/endpoint contexts (leaves /etc/nginx, /var/lib/... intact).
_HTTP_VERB_PATH_RE = re.compile(r"\b(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s+/(?:[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+)?")
_KV_PATH_RE = re.compile(
    r"\b(path|endpoint|url|route|uri)(\s*[=:]\s*)([\"']?)/(?:[A-Za-z0-9._~-]+(?:/[A-Za-z0-9._~-]+)*)(\3)",
    re.IGNORECASE,
)

# Quoted dynamic role/user/table/database/schema/index/key identifiers.
_ENTITY_QUOTED_RE = re.compile(
    r"\b(role|user|database|db|table|relation|schema|index|column|key|bucket|topic|queue|consumer|group|service|pod|container|host|node)"
    r"(\s+(?:is\s+)?|\s*=\s*)([\"'])([^\"']{1,128})(\3)",
    re.IGNORECASE,
)

# Preserve explicit snake_case config parameters and structured error/SQLSTATE codes.
_CONFIG_PARAM_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$")
_ERROR_CODE_TOKEN_RE = re.compile(r"^(?:[A-Z]{2,}[0-9]{2,}|[45][0-9]{2}|40P01|55P03|25P02|OOM|NOAUTH|ENOSPC)$")
_KNOWN_SAFE_PARAMS = frozenset(
    {
        "lock_timeout",
        "statement_timeout",
        "idle_in_transaction_session_timeout",
        "max_connections",
        "shared_buffers",
        "work_mem",
        "proxy_read_timeout",
        "proxy_connect_timeout",
        "proxy_send_timeout",
        "client_max_body_size",
        "worker_connections",
        "maxclients",
        "maxmemory",
        "max_allowed_packet",
    }
)

# Bare volatile duration/byte measurements (never touches bare HTTP/exit/error codes!).
_LATENCY_SIZE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:ms|us|ns|µs|bytes?|KB|MB|GB|KiB|MiB|GiB)\b", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def _replace_quoted_entity(match: re.Match[str]) -> str:
    keyword, sep, quote, value, _end_quote = match.groups()
    cleaned = value.strip()
    low = cleaned.lower()
    if low in _KNOWN_SAFE_PARAMS or _ERROR_CODE_TOKEN_RE.fullmatch(cleaned):
        return match.group(0)
    # Keep genuine config parameter names unless they look like synthetic tenant/role suffixes (e.g. ghost_role_tr0).
    if _CONFIG_PARAM_RE.fullmatch(low) and not re.search(r"_(?:tr|te|tmp|dev|prod|stg|v)\d+$", low):
        if low.endswith(("_timeout", "_limit", "_size", "_count", "_connections", "_memory", "_buffer", "_buffers", "_packet", "_error")):
            return match.group(0)
    return f"{keyword}{sep}{quote}<ID>{quote}"


def normalize_for_exemplar(raw_text: str) -> str:
    """Normalize volatile runtime tokens while preserving HTTP/exit/SQLSTATE/error codes and config params."""
    if not raw_text:
        return ""
    text = raw_text.strip()
    text = _ISO_TS_RE.sub("<TS>", text)
    text = _SYSLOG_TS_RE.sub("<TS>", text)
    text = _UUID_RE.sub("<UUID>", text)
    text = _IPV4_RE.sub("<IP>", text)
    text = _HEX_RE.sub("<HEX>", text)
    text = _KV_ID_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}<ID>{m.group(4)}", text)
    text = _K8S_POD_RE.sub(lambda m: f"{m.group(1)}-<POD>", text)
    text = _HTTP_VERB_PATH_RE.sub(lambda m: f"{m.group(1)} <PATH>", text)
    text = _KV_PATH_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}<PATH>{m.group(4)}", text)
    text = _ENTITY_QUOTED_RE.sub(_replace_quoted_entity, text)
    text = _LATENCY_SIZE_RE.sub("<NUM>", text)
    return _WS_RE.sub(" ", text).strip()
