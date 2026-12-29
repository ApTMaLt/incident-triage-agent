"""Pure-stdlib distributed trace self-time and call-graph causal anomaly scoring."""

from __future__ import annotations

import math
from typing import Any

DEFAULT_TRACE_ZSCORE_THRESHOLD = 3.0


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping ``(start, end)`` time intervals so parallel child spans do not double-count."""
    cleaned = [(float(s), float(e)) for s, e in intervals if math.isfinite(float(s)) and math.isfinite(float(e)) and e > s]
    if not cleaned:
        return []
    cleaned.sort(key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[float, float]] = [cleaned[0]]
    for start, end in cleaned[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def _total_interval_duration(intervals: list[tuple[float, float]]) -> float:
    return sum(end - start for start, end in merge_intervals(intervals))


def compute_span_self_times(
    spans: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, set[str]]]:
    """Compute per-span exclusive self-time and a directed ``caller -> callee`` service graph.

    Handles missing/orphan ``parentSpanID`` links, parallel async children (interval merging),
    negative/non-finite durations (clamped to ``>= 0.0``), and cyclic parent links deterministically.
    """
    by_id: dict[str, dict[str, Any]] = {}
    for raw in spans:
        if not isinstance(raw, dict):
            continue
        span_id = str(raw.get("spanID") or "").strip()
        service = str(raw.get("serviceName") or "").strip().lower()
        if not span_id or not service:
            continue
        try:
            dur = float(raw.get("duration") or 0.0)
        except (TypeError, ValueError):
            dur = 0.0
        if not math.isfinite(dur) or dur < 0.0:
            dur = 0.0
        start_raw = raw.get("startTime")
        try:
            start = float(start_raw) if start_raw is not None else None
        except (TypeError, ValueError):
            start = None
        if start is not None and not math.isfinite(start):
            start = None
        parent_raw = raw.get("parentSpanID")
        parent_id = str(parent_raw).strip() if parent_raw is not None else ""
        if parent_id == span_id or parent_id.lower() in {"", "none", "nan", "<na>", "0"}:
            parent_id = ""
        by_id[span_id] = {
            "spanID": span_id,
            "parentSpanID": parent_id,
            "serviceName": service,
            "startTime": start,
            "duration": dur,
            "statusCode": raw.get("statusCode"),
        }

    children_by_parent: dict[str, list[dict[str, Any]]] = {}
    call_graph: dict[str, set[str]] = {}
    for span in by_id.values():
        parent_id = span["parentSpanID"]
        if not parent_id or parent_id not in by_id:
            continue
        parent = by_id[parent_id]
        children_by_parent.setdefault(parent_id, []).append(span)
        caller = parent["serviceName"]
        callee = span["serviceName"]
        if caller != callee:
            call_graph.setdefault(caller, set()).add(callee)

    results: list[dict[str, Any]] = []
    for span_id, span in by_id.items():
        dur = span["duration"]
        kids = children_by_parent.get(span_id) or []
        if not kids:
            self_time = dur
        elif span["startTime"] is not None and all(k["startTime"] is not None for k in kids):
            p_start = span["startTime"]
            p_end = p_start + dur
            clipped = [
                (max(p_start, k["startTime"]), min(p_end, k["startTime"] + k["duration"]))
                for k in kids
            ]
            child_busy = _total_interval_duration(clipped)
            self_time = max(0.0, dur - child_busy)
        else:
            child_sum = sum(k["duration"] for k in kids)
            self_time = max(0.0, dur - child_sum)
        results.append({**span, "self_time": self_time})

    return results, call_graph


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


def compute_trace_zscores(
    service_trace_anomalies: dict[str, dict[str, Any]],
    *,
    min_zscore: float = DEFAULT_TRACE_ZSCORE_THRESHOLD,
) -> list[tuple[str, float, str]]:
    """Score per-service trace self-time and error anomalies via ``sum(log1p(z))`` for ``z >= min_zscore``."""
    if not isinstance(service_trace_anomalies, dict):
        return []
    scored: list[tuple[str, float, str]] = []
    for raw_svc, series_map in service_trace_anomalies.items():
        svc = str(raw_svc).strip().lower()
        if not svc or not isinstance(series_map, dict):
            continue
        logsum = 0.0
        best_z = -1.0
        best_metric = ""
        for key in ("self_time_series", "error_series"):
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


def combine_metric_and_trace_scores(
    metric_ranked: list[tuple[str, float, str]],
    trace_ranked: list[tuple[str, float, str]],
    trace_graph: dict[str, list[str] | set[str]] | None = None,
    *,
    caller_discount: float = 0.5,
) -> list[tuple[str, float, str]]:
    """Combine metric ``log1p(z)`` scores with trace self-time/error causal evidence.

    When a caller ``u`` invokes an anomalous downstream callee ``v`` (``v`` has positive
    trace self-time/error anomaly), ``u``'s metric score is discounted by ``caller_discount``
    so propagated upstream latency does not overshadow the true culprit.
    Cycle-safe and dataset-agnostic; returns ``metric_ranked`` unchanged when ``trace_ranked`` is empty.
    """
    if not trace_ranked:
        return list(metric_ranked)

    metric_scores = {svc: score for svc, score, _ in metric_ranked}
    metric_labels = {svc: label for svc, _, label in metric_ranked}
    trace_scores = {svc: score for svc, score, _ in trace_ranked}
    trace_labels = {svc: label for svc, _, label in trace_ranked}
    anomalous_callees = {svc for svc, score in trace_scores.items() if score > 0.0}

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

    all_services = sorted(set(metric_scores) | set(trace_scores))
    combined: list[tuple[str, float, str]] = []
    for svc in all_services:
        m_score = metric_scores.get(svc, 0.0)
        t_score = trace_scores.get(svc, 0.0)
        if m_score > 0.0 and _has_anomalous_downstream(svc):
            m_score *= caller_discount
        total = round(m_score + t_score, 3)
        if total <= 0.0:
            continue
        if t_score > 0.0 and metric_scores.get(svc, 0.0) > 0.0:
            label = f"{metric_labels[svc]}+{trace_labels[svc]}"
        elif t_score > 0.0:
            label = trace_labels[svc]
        else:
            label = metric_labels[svc]
        combined.append((svc, total, label))

    combined.sort(key=lambda item: (-item[1], item[0]))
    return combined
