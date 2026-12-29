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
_HEX_RE = re.compile(r"\b0x[0-9a-f]+\b|\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{8,}\b", re.IGNORECASE)
_QUOTED_RE = re.compile(r'"[^"\n]{1,120}"|\'[^\'\n]{1,120}\'')
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_WS_RE = re.compile(r"\s+")


def normalize_log_template(message: str) -> str:
    """Mask dynamic tokens (UUID, IP, mixed hex ID, quoted string, embedded/bare numbers) into a stable template."""
    text = str(message or "").strip().lower()
    if not text:
        return ""
    text = _UUID_RE.sub("<uuid>", text)
    text = _IP_RE.sub("<ip>", text)
    text = _QUOTED_RE.sub("<str>", text)
    text = _HEX_RE.sub("<hex>", text)
    text = _NUM_RE.sub("<num>", text)
    return _WS_RE.sub(" ", text).strip()[:200]


def is_error_log_line(message: str) -> bool:
    """Return True if a log line matches standard failure/exception keywords."""
    return bool(ERROR_KEYWORD_RE.search(str(message or "")))


def summarize_log_entries(
    entries: Any,
    split_ts: int,
    *,
    exclude_entities: set[str] | frozenset[str] | None = None,
) -> dict[str, dict[str, dict[str, list[int]]]]:
    """Pure-stdlib aggregation of ``(timestamp_sec, service, message)`` records into 1-second windows.

    Computes ``error_rate_series`` and ``novel_template_series`` split at ``split_ts``
    (``before``: ``ts < split_ts``, ``during``: ``ts >= split_ts``) with zero ``pandas`` dependency.
    """
    excluded = {str(name).strip().lower() for name in (exclude_entities or ())} | {"", "nan", "none", "<na>"}
    before_rows: list[tuple[int, str, str]] = []
    during_rows: list[tuple[int, str, str]] = []
    for item in entries or ():
        if not isinstance(item, (tuple, list)) or len(item) < 3:
            continue
        raw_ts, raw_svc, raw_msg = item[0], item[1], item[2]
        if raw_ts is None or raw_svc is None or raw_msg is None:
            continue
        try:
            ts_f = float(raw_ts)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(ts_f):
            continue
        svc_s = str(raw_svc).strip().lower()
        if svc_s in excluded:
            continue
        msg_s = str(raw_msg)
        sec = int(ts_f)
        if sec < split_ts:
            before_rows.append((sec, svc_s, msg_s))
        else:
            during_rows.append((sec, svc_s, msg_s))

    if not before_rows or not during_rows:
        return {}

    min_before = min(sec for sec, _, _ in before_rows)
    max_during = max(sec for sec, _, _ in during_rows)
    if (split_ts - min_before) <= 86_400 and (max_during - split_ts + 1) <= 86_400:
        n_before = split_ts - min_before
        n_during = max_during - split_ts + 1
        dense = True
        before_idx: dict[int, int] = {}
        during_idx: dict[int, int] = {}
    else:
        before_secs = sorted({sec for sec, _, _ in before_rows})
        during_secs = sorted({sec for sec, _, _ in during_rows})
        before_idx = {s: i for i, s in enumerate(before_secs)}
        during_idx = {s: i for i, s in enumerate(during_secs)}
        n_before = len(before_secs)
        n_during = len(during_secs)
        dense = False

    before_templates: dict[str, set[str]] = {}
    err_before: dict[str, list[int]] = {}
    err_during: dict[str, list[int]] = {}
    novel_during: dict[str, list[int]] = {}

    for sec, svc_s, msg_s in before_rows:
        tpl = normalize_log_template(msg_s)
        if tpl:
            before_templates.setdefault(svc_s, set()).add(tpl)
        if is_error_log_line(msg_s):
            bucket = err_before.setdefault(svc_s, [0] * n_before)
            bucket[(sec - min_before) if dense else before_idx[sec]] += 1

    for sec, svc_s, msg_s in during_rows:
        idx = (sec - split_ts) if dense else during_idx[sec]
        if is_error_log_line(msg_s):
            bucket = err_during.setdefault(svc_s, [0] * n_during)
            bucket[idx] += 1
        tpl = normalize_log_template(msg_s)
        seen = before_templates.get(svc_s)
        if tpl and seen and tpl not in seen:
            nbucket = novel_during.setdefault(svc_s, [0] * n_during)
            nbucket[idx] += 1

    zero_before = [0] * n_before
    zero_during = [0] * n_during
    anomalies: dict[str, dict[str, dict[str, list[int]]]] = {}
    for svc_s in sorted(set(err_before) | set(err_during) | set(novel_during)):
        entry: dict[str, dict[str, list[int]]] = {}
        if svc_s in err_before or svc_s in err_during:
            entry["error_rate_series"] = {
                "before": err_before.get(svc_s, zero_before),
                "during": err_during.get(svc_s, zero_during),
            }
        if svc_s in novel_during:
            entry["novel_template_series"] = {
                "before": zero_before,
                "during": novel_during[svc_s],
            }
        if entry:
            anomalies[svc_s] = entry
    return anomalies


def _extract_windows(windows: Any) -> tuple[list[float], list[float]]:
    if not isinstance(windows, dict):
        return [], []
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
    return before_vals, during_vals


def _window_positive_z(windows: Any, *, mode: str = "legacy") -> float:
    before_vals, during_vals = _extract_windows(windows)
    if not before_vals or not during_vals:
        return 0.0
    if mode == "poisson_wald":
        b_sum = max(0.0, sum(before_vals))
        d_sum = max(0.0, sum(during_vals))
        expected = b_sum * (len(during_vals) / len(before_vals))
        diff = d_sum - expected
        if diff <= 0.0:
            return 0.0
        return diff / math.sqrt(d_sum + expected + 1.0)
    mean_b = sum(before_vals) / len(before_vals)
    mean_d = sum(during_vals) / len(during_vals)
    delta = mean_d - mean_b
    if delta <= 0.0:
        return 0.0
    var_b = sum((v - mean_b) ** 2 for v in before_vals) / len(before_vals)
    std_b = math.sqrt(var_b)
    if mode == "unit_floor":
        scale = max(std_b, 1.0)
    else:
        scale = max(std_b, abs(mean_b) * 1e-3, 1e-6)
    return delta / scale


def compute_log_zscores(
    service_log_anomalies: dict[str, dict[str, Any]],
    *,
    min_zscore: float = DEFAULT_LOG_ZSCORE_THRESHOLD,
    log_scoring: str = "poisson_wald",
) -> list[tuple[str, float, str]]:
    """Score per-service error-rate and novel-template anomalies via ``sum(log1p(z))`` for ``z >= min_zscore``.

    ``log_scoring`` options:
    - ``"poisson_wald"`` (default): Two-sample Poisson-Wald excess count statistic
      ``(d_sum - expected) / sqrt(d_sum + expected + 1.0)`` (zero ``1e-6`` blowup).
    - ``"unit_floor"``: Discrete count floor (``max(std_b, 1.0)``).
    - ``"legacy"``: Wave 4 variance floor (``1e-6``).
    """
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
            z = _window_positive_z(series_map.get(key), mode=log_scoring)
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
    fusion_mode: str = "additive",
    confidence_margin: float = 0.5,
) -> list[tuple[str, float, str]]:
    """Combine metric, trace self-time, and log anomaly scores with cycle-safe caller discounting.

    When a caller ``u`` calls a downstream callee ``v`` that has an active trace or log anomaly,
    ``u``'s metric and log scores are multiplied by ``caller_discount`` so proxy/caller error floods
    do not overshadow the root callee.

    ``fusion_mode`` options:
    - ``"additive"``: Combine metric + trace + log scores directly.
    - ``"confidence_gated"``: Engage log scores only when metrics+traces is empty or its
      relative Top-1 margin ``(top1 - top2) / top1`` is below ``confidence_margin``.
    """
    metric_scores = {svc: score for svc, score, _ in metric_ranked}
    metric_labels = {svc: label for svc, _, label in metric_ranked}
    trace_scores = {svc: score for svc, score, _ in trace_ranked}
    trace_labels = {svc: label for svc, _, label in trace_ranked}
    log_scores = {svc: score for svc, score, _ in log_ranked}
    log_labels = {svc: label for svc, _, label in log_ranked}

    use_logs = bool(log_scores)
    if use_logs and fusion_mode == "confidence_gated":
        primary_scores: dict[str, float] = {}
        for svc in set(metric_scores) | set(trace_scores):
            primary_scores[svc] = metric_scores.get(svc, 0.0) + trace_scores.get(svc, 0.0)
        ordered_primary = sorted(primary_scores.values(), reverse=True)
        if ordered_primary and ordered_primary[0] > 0.0:
            second = ordered_primary[1] if len(ordered_primary) > 1 else 0.0
            rel_margin = (ordered_primary[0] - second) / ordered_primary[0]
            if rel_margin >= confidence_margin:
                use_logs = False

    active_log_scores = log_scores if use_logs else {}
    anomalous_callees = {
        svc for svc in (set(trace_scores) | set(active_log_scores))
        if trace_scores.get(svc, 0.0) > 0.0 or active_log_scores.get(svc, 0.0) > 0.0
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

    all_services = sorted(set(metric_scores) | set(trace_scores) | set(active_log_scores))
    combined: list[tuple[str, float, str]] = []
    for svc in all_services:
        m_score = metric_scores.get(svc, 0.0)
        t_score = trace_scores.get(svc, 0.0)
        l_score = active_log_scores.get(svc, 0.0)
        if _has_anomalous_downstream(svc):
            m_score *= caller_discount
            l_score *= caller_discount
        total = round(m_score + t_score + l_score, 3)
        if total <= 0.0:
            continue
        parts = [
            metric_labels[svc] if metric_scores.get(svc, 0.0) > 0.0 else "",
            trace_labels[svc] if trace_scores.get(svc, 0.0) > 0.0 else "",
            log_labels[svc] if active_log_scores.get(svc, 0.0) > 0.0 else "",
        ]
        label = "+".join(p for p in parts if p)
        combined.append((svc, total, label))

    combined.sort(key=lambda item: (-item[1], item[0]))
    return combined
