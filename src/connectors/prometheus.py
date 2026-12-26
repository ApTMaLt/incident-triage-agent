"""Read-only Prometheus PromQL HTTP connector."""

from typing import Any

import httpx

from src.core.config import settings

_MAX_SERIES = 20


class PrometheusClient:
    """Thin httpx read-only client for GET /api/v1/query."""

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        timeout: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base_url = base_url
        self._token = token
        self._timeout = timeout
        self._transport = transport

    def _effective_url(self) -> str:
        raw = self._base_url if self._base_url is not None else settings.prometheus_url
        return raw.strip().rstrip("/")

    def _effective_headers(self) -> dict[str, str]:
        token = (self._token if self._token is not None else settings.prometheus_token).strip()
        return {"Authorization": f"Bearer {token}"} if token else {}

    def query(self, promql: str) -> dict[str, Any]:
        """Run a read-only instant PromQL query; return not_configured when URL is unset."""
        base_url = self._effective_url()
        if not base_url:
            return {"status": "not_configured", "connector": "prometheus"}
        timeout = self._timeout if self._timeout is not None else settings.connector_timeout_seconds
        try:
            with httpx.Client(timeout=timeout, transport=self._transport) as client:
                resp = client.get(
                    f"{base_url}/api/v1/query",
                    params={"query": promql},
                    headers=self._effective_headers(),
                )
                resp.raise_for_status()
                payload = resp.json()
        except (httpx.HTTPError, ValueError, OSError) as exc:
            return {
                "status": "error",
                "connector": "prometheus",
                "error": exc.__class__.__name__,
            }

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
            "connector": "prometheus",
            "query": promql,
            "result_count": len(results),
            "series": series,
        }


prometheus_client = PrometheusClient()
query_prometheus = prometheus_client.query
