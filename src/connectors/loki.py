"""Read-only Loki LogQL HTTP connector with automatic secret redaction."""

import time
from typing import Any

import httpx

from src.core.config import settings
from src.core.sanitizer import sanitize_log

_MAX_LINES = 50
_MAX_LINE_CHARS = 300


class LokiClient:
    """Thin httpx read-only client for GET /loki/api/v1/query_range."""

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
        raw = self._base_url if self._base_url is not None else settings.loki_url
        return raw.strip().rstrip("/")

    def _effective_headers(self) -> dict[str, str]:
        token = (self._token if self._token is not None else settings.loki_token).strip()
        return {"Authorization": f"Bearer {token}"} if token else {}

    def query_range(
        self,
        logql: str,
        limit: int = 20,
        lookback_minutes: int = 15,
    ) -> dict[str, Any]:
        """Query recent Loki log lines with secret redaction; return not_configured when URL is unset."""
        base_url = self._effective_url()
        if not base_url:
            return {"status": "not_configured", "connector": "loki"}

        bounded_limit = max(1, min(int(limit), _MAX_LINES))
        bounded_minutes = max(1, min(int(lookback_minutes), 1440))
        end_ns = int(time.time() * 1_000_000_000)
        start_ns = end_ns - bounded_minutes * 60 * 1_000_000_000
        timeout = self._timeout if self._timeout is not None else settings.connector_timeout_seconds

        try:
            with httpx.Client(timeout=timeout, transport=self._transport) as client:
                resp = client.get(
                    f"{base_url}/loki/api/v1/query_range",
                    params={
                        "query": logql,
                        "start": str(start_ns),
                        "end": str(end_ns),
                        "limit": str(bounded_limit),
                        "direction": "backward",
                    },
                    headers=self._effective_headers(),
                )
                resp.raise_for_status()
                payload = resp.json()
        except (httpx.HTTPError, ValueError, OSError) as exc:
            return {
                "status": "error",
                "connector": "loki",
                "error": exc.__class__.__name__,
            }

        streams = (payload.get("data") or {}).get("result") or []
        entries: list[dict[str, Any]] = []
        for stream in streams:
            if not isinstance(stream, dict):
                continue
            labels = stream.get("stream") or {}
            for pair in stream.get("values") or []:
                if not isinstance(pair, list) or len(pair) < 2:
                    continue
                entries.append(
                    {
                        "timestamp_ns": str(pair[0]),
                        "labels": labels,
                        "line": sanitize_log(str(pair[1]))[:_MAX_LINE_CHARS],
                    }
                )
                if len(entries) >= bounded_limit:
                    break
            if len(entries) >= bounded_limit:
                break

        return {
            "status": "ok",
            "connector": "loki",
            "query": logql,
            "count": len(entries),
            "logs": entries,
        }


loki_client = LokiClient()
query_loki_logs = loki_client.query_range
