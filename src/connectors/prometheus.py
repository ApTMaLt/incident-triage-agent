"""Read-only Prometheus PromQL HTTP connector."""

import math
from typing import Any

from src.connectors.base import BaseHttpConnector

_MAX_SERIES = 20
_MAX_RANGE_POINTS = 240


class PrometheusClient(BaseHttpConnector):
    """Thin httpx read-only client for GET /api/v1/query and /api/v1/query_range."""

    connector_name = "prometheus"
    url_setting = "prometheus_url"
    token_setting = "prometheus_token"

    def query(self, promql: str) -> dict[str, Any]:
        """Run a read-only instant PromQL query; return not_configured when URL is unset."""
        payload, error = self._get_json("/api/v1/query", params={"query": promql})
        if error is not None or payload is None:
            return error or {"status": "error", "connector": self.connector_name}

        results = (payload.get("data") or {}).get("result") or []
        series = [
            {
                "metric": item.get("metric") or {},
                "value": item.get("value") or item.get("values") or [],
            }
            for item in results[:_MAX_SERIES]
            if isinstance(item, dict)
        ]
        return {
            "status": "ok",
            "connector": self.connector_name,
            "query": promql,
            "result_count": len(results),
            "series": series,
        }

    def query_range(
        self,
        promql: str,
        start: float,
        end: float,
        step: str | int = "15s",
    ) -> dict[str, Any]:
        """Run a read-only range PromQL query returning bounded numeric ``(ts, value)`` matrices."""
        payload, error = self._get_json(
            "/api/v1/query_range",
            params={
                "query": promql,
                "start": str(float(start)),
                "end": str(float(end)),
                "step": str(step),
            },
        )
        if error is not None or payload is None:
            return error or {"status": "error", "connector": self.connector_name}

        results = (payload.get("data") or {}).get("result") or []
        series: list[dict[str, Any]] = []
        for item in results[:_MAX_SERIES]:
            if not isinstance(item, dict):
                continue
            points: list[tuple[float, float]] = []
            for pair in (item.get("values") or [])[-_MAX_RANGE_POINTS:]:
                if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                    continue
                try:
                    ts = float(pair[0])
                    val = float(pair[1])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(ts) and math.isfinite(val):
                    points.append((ts, val))
            series.append(
                {
                    "metric": item.get("metric") or {},
                    "values": points,
                }
            )
        return {
            "status": "ok",
            "connector": self.connector_name,
            "query": promql,
            "result_count": len(results),
            "series": series,
        }


prometheus_client = PrometheusClient()
query_prometheus = prometheus_client.query
