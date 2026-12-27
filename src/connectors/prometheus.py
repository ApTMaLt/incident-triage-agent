"""Read-only Prometheus PromQL HTTP connector."""

from typing import Any

from src.connectors.base import BaseHttpConnector

_MAX_SERIES = 20


class PrometheusClient(BaseHttpConnector):
    """Thin httpx read-only client for GET /api/v1/query."""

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


prometheus_client = PrometheusClient()
query_prometheus = prometheus_client.query
