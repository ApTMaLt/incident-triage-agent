"""Read-only Jaeger / Grafana Tempo HTTP trace connector (Jaeger query API compatible)."""

from __future__ import annotations

import time
from typing import Any

from src.agent.trace_localizer import compute_span_self_times
from src.connectors.base import BaseHttpConnector

_MAX_TRACES = 50
_MAX_LOOKBACK_MINUTES = 1440


def _is_error_span(raw_span: dict[str, Any]) -> bool:
    for tag in raw_span.get("tags") or ():
        if not isinstance(tag, dict):
            continue
        key = str(tag.get("key") or "").lower()
        val = tag.get("value")
        if key == "error" and str(val).lower() in {"true", "1"}:
            return True
        if key in {"http.status_code", "rpc.grpc.status_code"}:
            try:
                code = int(val)
            except (TypeError, ValueError):
                continue
            if key == "http.status_code" and code >= 500:
                return True
            if key == "rpc.grpc.status_code" and code != 0:
                return True
    return False


def _normalize_jaeger_trace(trace_obj: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten one Jaeger/Tempo JSON trace object into compute_span_self_times() span dicts."""
    processes = trace_obj.get("processes") or {}
    out: list[dict[str, Any]] = []
    for raw in trace_obj.get("spans") or ():
        if not isinstance(raw, dict):
            continue
        proc = processes.get(str(raw.get("processID") or "")) or {}
        service = str(proc.get("serviceName") or raw.get("serviceName") or "").strip().lower()
        span_id = str(raw.get("spanID") or "").strip()
        if not span_id or not service:
            continue
        parent_id = ""
        for ref in raw.get("references") or ():
            if isinstance(ref, dict) and str(ref.get("refType") or "").upper() == "CHILD_OF":
                parent_id = str(ref.get("spanID") or "").strip()
                break
        if not parent_id and raw.get("parentSpanID"):
            parent_id = str(raw.get("parentSpanID") or "").strip()
        try:
            start_us = float(raw.get("startTime") or 0.0)
            dur_us = float(raw.get("duration") or 0.0)
        except (TypeError, ValueError):
            continue
        out.append(
            {
                "spanID": span_id,
                "parentSpanID": parent_id,
                "serviceName": service,
                # Jaeger/Tempo timestamps and durations are microseconds -> convert to milliseconds.
                "startTime": start_us / 1000.0,
                "duration": max(0.0, dur_us / 1000.0),
                "statusCode": 500 if _is_error_span(raw) else 200,
            }
        )
    return out


def summarize_jaeger_traces(
    traces: list[dict[str, Any]],
    split_ts_sec: float,
) -> tuple[dict[str, dict[str, dict[str, list[float]]]], dict[str, list[str]]]:
    """Convert raw Jaeger/Tempo traces into ``(service_trace_anomalies, trace_graph)``."""
    anomalies: dict[str, dict[str, dict[str, list[float]]]] = {}
    graph: dict[str, set[str]] = {}
    split_ms = float(split_ts_sec) * 1000.0

    for trace_obj in traces:
        if not isinstance(trace_obj, dict):
            continue
        flat_spans = _normalize_jaeger_trace(trace_obj)
        if not flat_spans:
            continue
        scored_spans, trace_graph = compute_span_self_times(flat_spans)
        for caller, callees in trace_graph.items():
            graph.setdefault(caller, set()).update(callees)
        for span in scored_spans:
            svc = span["serviceName"]
            start_ms = span["startTime"]
            bucket = "during" if (start_ms is not None and start_ms >= split_ms) else "before"
            svc_entry = anomalies.setdefault(
                svc,
                {
                    "self_time_series": {"before": [], "during": []},
                    "error_series": {"before": [], "during": []},
                },
            )
            svc_entry["self_time_series"][bucket].append(round(float(span["self_time"]), 3))
            svc_entry["error_series"][bucket].append(1.0 if (span.get("statusCode") or 200) >= 500 else 0.0)

    clean_anomalies = {
        svc: {
            metric: vals
            for metric, vals in series.items()
            if vals["before"] and vals["during"]
        }
        for svc, series in anomalies.items()
    }
    clean_anomalies = {svc: series for svc, series in clean_anomalies.items() if series}
    clean_graph = {caller: sorted(callees) for caller, callees in sorted(graph.items()) if callees}
    return clean_anomalies, clean_graph


class TraceClient(BaseHttpConnector):
    """Thin httpx read-only client for Jaeger / Tempo ``GET /api/traces``."""

    connector_name = "traces"
    url_setting = "jaeger_url"
    token_setting = "jaeger_token"

    def query_traces(
        self,
        service: str,
        lookback_minutes: int = 15,
        limit: int = 20,
        start_sec: float | None = None,
        end_sec: float | None = None,
    ) -> dict[str, Any]:
        """Fetch bounded Jaeger/Tempo traces for a service; returns not_configured when unset."""
        bounded_limit = max(1, min(int(limit), _MAX_TRACES))
        bounded_minutes = max(1, min(int(lookback_minutes), _MAX_LOOKBACK_MINUTES))
        end_ts = float(end_sec if end_sec is not None else time.time())
        start_ts = float(start_sec if start_sec is not None else end_ts - bounded_minutes * 60.0)

        payload, error = self._get_json(
            "/api/traces",
            params={
                "service": service,
                "start": str(int(start_ts * 1_000_000)),
                "end": str(int(end_ts * 1_000_000)),
                "limit": str(bounded_limit),
            },
        )
        if error is not None or payload is None:
            return error or {"status": "error", "connector": self.connector_name}

        traces = [item for item in (payload.get("data") or ()) if isinstance(item, dict)][:bounded_limit]
        return {
            "status": "ok",
            "connector": self.connector_name,
            "service": service,
            "count": len(traces),
            "traces": traces,
        }


trace_client = TraceClient()
query_traces = trace_client.query_traces
