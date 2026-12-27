"""Shared read-only HTTP connector base for telemetry backends."""

from typing import Any

import httpx

from src.core.config import settings


class BaseHttpConnector:
    """Thin reusable httpx GET client with lazy settings resolution and uniform error envelopes."""

    connector_name: str = ""
    url_setting: str = ""
    token_setting: str = ""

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
        raw = self._base_url if self._base_url is not None else getattr(settings, self.url_setting)
        return raw.strip().rstrip("/")

    def _effective_headers(self) -> dict[str, str]:
        raw_token = self._token if self._token is not None else getattr(settings, self.token_setting)
        token = raw_token.strip()
        return {"Authorization": f"Bearer {token}"} if token else {}

    def _get_json(self, path: str, params: dict[str, str]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Execute a read-only GET returning (payload, None) or (None, status_envelope)."""
        base_url = self._effective_url()
        if not base_url:
            return None, {"status": "not_configured", "connector": self.connector_name}

        timeout = self._timeout if self._timeout is not None else settings.connector_timeout_seconds
        try:
            with httpx.Client(timeout=timeout, transport=self._transport) as client:
                resp = client.get(f"{base_url}{path}", params=params, headers=self._effective_headers())
                resp.raise_for_status()
                return resp.json(), None
        except (httpx.HTTPError, ValueError, OSError) as exc:
            return None, {
                "status": "error",
                "connector": self.connector_name,
                "error": exc.__class__.__name__,
            }
