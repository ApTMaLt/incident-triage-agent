"""Pure-stdlib structured log anomaly localization (error rate + novel message templates)."""

from __future__ import annotations

import math
import re
from typing import Any

DEFAULT_LOG_ZSCORE_THRESHOLD = 3.0
ERROR_KEYWORD_RE = re.compile(
    r"\b(?:error|exception|fail|failed|failure|panic|timeout|timed out|refused|fatal|traceback)\b",
    re.IGNORECASE,
)

_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
_IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")
_HEX_RE = re.compile(r"\b0x[0-9a-f]+\b|\b[0-9a-f]{8,}\b", re.IGNORECASE)
_QUOTED_RE = re.compile(r'"[^"\n]{1,120}"|\'[^\'\n]{1,120}\'')
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_WS_RE = re.compile(r"\s+")


def normalize_log_template(message: str) -> str:
    """Mask dynamic tokens (UUID, IP, hex ID, quoted string, numbers) into a stable template."""
    text = str(message or "").strip().lower()
    if not text:
        return ""
    text = _UUID_RE.sub("<uuid>", text)
    text = _IP_RE.sub("<ip>", text)
    text = _HEX_RE.sub("<hex>", text)
    text = _QUOTED_RE.sub("<str>", text)
    text = _NUM_RE.sub("<num>", text)
    return _WS_RE.sub(" ", text).strip()[:200]


def is_error_log_line(message: str) -> bool:
    """Return True if a log line matches standard failure/exception keywords."""
    return bool(ERROR_KEYWORD_RE.search(str(message or "")))


def _window_positive_z(windows: Any) -> float:
    if not isinstance(windows, dict):
        return 0.0
    before_vals: list[float] = []
    during_vals: list[float] = []
    for raw in windows.get("before") or ():
        try:
            v = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            before_vals.append(v)
    for raw in windows.get("during") or ():
        try:
            v = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            during_vals.append(v)
    if not before_vals or not during_vals:
        return 0.0
    mean_b = sum(before_vals) / len(before_vals)
    mean_d = sum(during_vals) / len(during_vals)
    delta = mean_d - mean_b
    if delta <= 0.0:
        return 0.0
    var_b = sum((v - mean_b) ** 2 for v in before_vals) / len(before_vals)
    std_b = math.sqrt(var_b)
    scale = max(std_b, abs(mean_b) * 1e-3, 1e-6)
    return delta / scale


def compute_log_zscores(
    service_log_anomalies: dict[str, dict[str, Any]],
    *,
    min_zscore: float = DEFAULT_LOG_ZSCORE_THRESHOLD,
) -> list[tuple[str, float, str]]:
    """Score per-service error-rate and novel-template anomalies via ``sum(log1p(z))`` for ``z >= min_zscore``."""
    if not isinstance(service_log_anomalies, dict):
        return []
    scored: list[tuple[str, float, str]] = []
    for raw_svc, series_map in service_log_anomalies.items():
        svc = str(raw_svc).strip().lower()
        if not svc or not isinstance(series_map, dict):
            continue
        logsum = 0.0
        best_z = -1.0
        best_metric = ""
        for key in ("error_rate_series", "novel_template_series"):
            if key not in series_map:
                continue
            z = _window_positive_z(series_map.get(key))
            if z >= min_zscore:
                logsum += math.log1p(z)
                if z > best_z:
                    best_z = z
                    best_metric = key
        if logsum > 0.0:
            scored.append((svc, round(logsum, 3), best_metric))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored


def combine_multimodal_scores(
    metric_ranked: list[tuple[str, float, str]],
    trace_ranked: list[tuple[str, float, str]],
    log_ranked: list[tuple[str, float, str]],
    trace_graph: dict[str, list[str] | set[str]] | None = None,
    *,
    caller_discount: float = 0.5,
) -> list[tuple[str, float, str]]:
    """Combine metric, trace self-time, and log anomaly scores with cycle-safe caller discounting.

    When a caller ``u`` calls a downstream callee ``v`` that has an active trace or log anomaly,
    ``u``'s metric and log scores are multiplied by ``caller_discount`` so proxy/caller error floods
    do not overshadow the root callee.
    """
    metric_scores = {svc: score for svc, score, _ in metric_ranked}
    metric_labels = {svc: label for svc, _, label in metric_ranked}
    trace_scores = {svc: score for svc, score, _ in trace_ranked}
    trace_labels = {svc: label for svc, _, label in trace_ranked}
    log_scores = {svc: score for svc, score, _ in log_ranked}
    log_labels = {svc: label for svc, _, label in log_ranked}

    anomalous_callees = {
        svc for svc in (set(trace_scores) | set(log_scores))
        if trace_scores.get(svc, 0.0) > 0.0 or log_scores.get(svc, 0.0) > 0.0
    }

    graph: dict[str, set[str]] = {}
    if isinstance(trace_graph, dict):
        for raw_u, callees in trace_graph.items():
            u = str(raw_u).strip().lower()
            if not u or not isinstance(callees, (list, set, tuple)):
                continue
            graph[u] = {str(v).strip().lower() for v in callees if str(v).strip() and str(v).strip().lower() != u}

    def _has_anomalous_downstream(start: str) -> bool:
        visited: set[str] = {start}
        stack = list(graph.get(start) or ())
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            if node in anomalous_callees:
                return True
            stack.extend(graph.get(node) or ())
        return False

    all_services = sorted(set(metric_scores) | set(trace_scores) | set(log_scores))
    combined: list[tuple[str, float, str]] = []
    for svc in all_services:
        m_score = metric_scores.get(svc, 0.0)
        t_score = trace_scores.get(svc, 0.0)
        l_score = log_scores.get(svc, 0.0)
        if _has_anomalous_downstream(svc):
            m_score *= caller_discount
            l_score *= caller_discount
        total = round(m_score + t_score + l_score, 3)
        if total <= 0.0:
            continue
        parts = [
            metric_labels[svc] if metric_scores.get(svc, 0.0) > 0.0 else "",
            trace_labels[svc] if trace_scores.get(svc, 0.0) > 0.0 else "",
            log_labels[svc] if log_scores.get(svc, 0.0) > 0.0 else "",
        ]
        label = "+".join(p for p in parts if p)
        combined.append((svc, total, label))

    combined.sort(key=lambda item: (-item[1], item[0]))
    return combined
