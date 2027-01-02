"""Async HTTP client allowing Telegram bot to delegate operations to the REST API."""

from typing import Any

import httpx

from src.core.config import settings
from src.core.exceptions import IncidentTriageError, ModelBusyError, ModelInferenceError
from src.schemas.incident import IncidentReport


class IncidentApiClient:
    """Single-owner API client used when settings.api_base_url is configured."""

    def __init__(self, base_url: str | None = None, api_key: str | None = None, timeout: float | None = None):
        self.base_url = (base_url if base_url is not None else settings.api_base_url).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.api_key
        self.timeout = timeout if timeout is not None else settings.ollama_timeout_seconds + 15.0

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key.strip():
            headers["X-API-Key"] = self.api_key.strip()
        return headers

    async def _request(self, method: str, path: str, json_payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.request(method, url, json=json_payload, headers=self._headers())
        except httpx.HTTPError as exc:
            raise ModelInferenceError(message=f"API request failed: {exc.__class__.__name__}") from exc

        if response.status_code == 429:
            raise ModelBusyError(message="LLM inference queue is busy. Please retry shortly.")
        if response.status_code == 503:
            raise ModelInferenceError(message="LLM inference service is temporarily unavailable.")
        if response.status_code >= 400:
            raise IncidentTriageError(message=f"API returned HTTP {response.status_code}")
        return response.json()

    async def analyze_incident(self, raw_log: str, service: str | None = None) -> IncidentReport:
        """Delegate incident triage analysis to POST /api/v1/analyze."""
        data = await self._request("POST", "/api/v1/analyze", {"raw_log": raw_log, "service": service})
        return IncidentReport.model_validate(data)

    async def get_health(self) -> dict[str, Any]:
        """Fetch system health summary from GET /health."""
        return await self._request("GET", "/health")

    async def list_services(self) -> dict[str, Any]:
        """Fetch registered service list from GET /api/v1/services."""
        return await self._request("GET", "/api/v1/services")

    async def probe_service(self, service_name: str) -> dict[str, Any]:
        """Probe service socket health via GET /api/v1/services/{service_name}/health."""
        return await self._request("GET", f"/api/v1/services/{service_name}/health")

    async def list_runbooks(self, limit: int = 30) -> dict[str, Any]:
        """Fetch unique runbook catalog from GET /api/v1/runbooks."""
        return await self._request("GET", f"/api/v1/runbooks?limit={limit}")

    async def create_runbook(self, title: str, error_type: str, content: str) -> dict[str, Any]:
        """Persist and index a runbook via POST /api/v1/runbooks."""
        return await self._request(
            "POST",
            "/api/v1/runbooks",
            {"title": title, "error_type": error_type, "content": content},
        )

    async def record_approval(
        self,
        operator_id: str,
        decision: str,
        incident_ref: str,
        commands: list[str],
    ) -> dict[str, Any]:
        """Persist a HITL command approval/rejection decision via POST /api/v1/approvals."""
        return await self._request(
            "POST",
            "/api/v1/approvals",
            {
                "operator_id": operator_id,
                "decision": decision,
                "incident_ref": incident_ref,
                "commands": commands,
            },
        )

    async def submit_feedback(
        self,
        cleaned_log: str,
        service_name: str,
        helpful: bool = True,
        fix_commands: list[str] | None = None,
        runbook_source: str | None = None,
        synthesize_runbook: bool = False,
        operator_id: str | None = None,
    ) -> dict[str, Any]:
        """Submit human-verified resolution feedback via POST /api/v1/feedback."""
        payload: dict[str, Any] = {
            "cleaned_log": cleaned_log,
            "service_name": service_name,
            "helpful": helpful,
            "fix_commands": fix_commands or [],
            "synthesize_runbook": synthesize_runbook,
        }
        if runbook_source:
            payload["runbook_source"] = runbook_source
        if operator_id:
            payload["operator_id"] = operator_id
        return await self._request("POST", "/api/v1/feedback", payload)


def get_api_client() -> IncidentApiClient | None:
    """Return configured IncidentApiClient when API_BASE_URL is set, else None."""
    if not settings.api_base_url.strip():
        return None
    return IncidentApiClient()
