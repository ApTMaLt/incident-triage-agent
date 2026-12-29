"""Read-only Loki LogQL HTTP connector with automatic secret redaction."""

import time
from typing import Any

from src.connectors.base import BaseHttpConnector
from src.core.sanitizer import sanitize_log

_MAX_LINES = 50
_MAX_WINDOW_LINES = 2000
_MAX_LINE_CHARS = 300


class LokiClient(BaseHttpConnector):
    """Thin httpx read-only client for GET /loki/api/v1/query_range."""

    connector_name = "loki"
    url_setting = "loki_url"
    token_setting = "loki_token"

    def query_range(
        self,
        logql: str,
        limit: int = 20,
        lookback_minutes: int = 15,
    ) -> dict[str, Any]:
        """Query recent Loki log lines with secret redaction; return not_configured when URL is unset."""
        bounded_limit = max(1, min(int(limit), _MAX_LINES))
        bounded_minutes = max(1, min(int(lookback_minutes), 1440))
        end_ns = int(time.time() * 1_000_000_000)
        start_ns = end_ns - bounded_minutes * 60 * 1_000_000_000

        payload, error = self._get_json(
            "/loki/api/v1/query_range",
            params={
                "query": logql,
                "start": str(start_ns),
                "end": str(end_ns),
                "limit": str(bounded_limit),
                "direction": "backward",
            },
        )
        if error is not None or payload is None:
            return error or {"status": "error", "connector": self.connector_name}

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
            "connector": self.connector_name,
            "query": logql,
            "count": len(entries),
            "logs": entries,
        }

    def query_window(
        self,
        logql: str,
        start_ns: int,
        end_ns: int,
        limit: int = 500,
    ) -> dict[str, Any]:
        """Fetch bounded secret-redacted log entries for statistical anomaly summarization."""
        bounded_limit = max(1, min(int(limit), _MAX_WINDOW_LINES))
        payload, error = self._get_json(
            "/loki/api/v1/query_range",
            params={
                "query": logql,
                "start": str(int(start_ns)),
                "end": str(int(end_ns)),
                "limit": str(bounded_limit),
                "direction": "forward",
            },
        )
        if error is not None or payload is None:
            return error or {"status": "error", "connector": self.connector_name}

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
            "connector": self.connector_name,
            "query": logql,
            "count": len(entries),
            "logs": entries,
        }


loki_client = LokiClient()
query_loki_logs = loki_client.query_range
