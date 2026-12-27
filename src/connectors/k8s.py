"""Read-only Kubernetes REST API connector for pod status, warning events, and tail logs."""

import re
from pathlib import Path
from typing import Any

import httpx

from src.connectors.base import BaseHttpConnector
from src.core.config import settings
from src.core.sanitizer import sanitize_log

_IN_CLUSTER_TOKEN_PATH = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
_IN_CLUSTER_CA_PATH = Path("/var/run/secrets/kubernetes.io/serviceaccount/ca.crt")
_MAX_LOG_LINES = 50
_MAX_EVENTS = 10
_NAMESPACE_RE = re.compile(r"^[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?$")
_POD_NAME_RE = re.compile(r"^[a-z0-9]([-a-z0-9.]{0,251}[a-z0-9])?$")


class K8sReadOnlyClient(BaseHttpConnector):
    """Thin httpx read-only client calling GET endpoints on the Kubernetes API."""

    connector_name = "kubernetes"
    url_setting = "k8s_api_url"
    token_setting = "k8s_bearer_token"

    def __init__(
        self,
        api_url: str | None = None,
        bearer_token: str | None = None,
        ca_cert: str | None = None,
        timeout: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(base_url=api_url, token=bearer_token, timeout=timeout, transport=transport)
        self._ca_cert = ca_cert

    def _effective_config(self) -> tuple[str, dict[str, str], bool | str]:
        api_url = self._effective_url()
        headers = self._effective_headers()
        if not headers and _IN_CLUSTER_TOKEN_PATH.exists():
            in_cluster_token = _IN_CLUSTER_TOKEN_PATH.read_text(encoding="utf-8").strip()
            if in_cluster_token:
                headers = {"Authorization": f"Bearer {in_cluster_token}"}
        ca_cert = (self._ca_cert if self._ca_cert is not None else settings.k8s_ca_cert).strip()
        verify: bool | str = ca_cert if ca_cert else (str(_IN_CLUSTER_CA_PATH) if _IN_CLUSTER_CA_PATH.exists() else True)
        return api_url, headers, verify

    def inspect_pod(
        self,
        namespace: str,
        pod_name: str,
        tail_lines: int = 30,
        container: str | None = None,
    ) -> dict[str, Any]:
        """Inspect pod phase, waiting reasons, warning events, and sanitized tail logs."""
        if (
            not _NAMESPACE_RE.match(namespace)
            or not _POD_NAME_RE.match(pod_name)
            or ".." in pod_name
            or (container is not None and not _NAMESPACE_RE.match(container))
        ):
            return {
                "status": "error",
                "connector": self.connector_name,
                "error": "InvalidIdentifier",
            }

        api_url, headers, verify = self._effective_config()
        if not api_url:
            return {"status": "not_configured", "connector": self.connector_name}

        timeout = self._timeout if self._timeout is not None else settings.connector_timeout_seconds
        bounded_tail = max(1, min(int(tail_lines), _MAX_LOG_LINES))

        try:
            with httpx.Client(timeout=timeout, verify=verify, transport=self._transport) as client:
                pod_resp = client.get(
                    f"{api_url}/api/v1/namespaces/{namespace}/pods/{pod_name}",
                    headers=headers,
                )
                pod_resp.raise_for_status()
                pod_data = pod_resp.json()

                events_resp = client.get(
                    f"{api_url}/api/v1/namespaces/{namespace}/events",
                    params={"fieldSelector": f"involvedObject.name={pod_name}"},
                    headers=headers,
                )
                events_error: str | None = None
                if events_resp.status_code == 200:
                    events_data = events_resp.json()
                else:
                    events_data = {}
                    events_error = f"HTTP_{events_resp.status_code}"

                selected_container = container
                container_statuses = (pod_data.get("status") or {}).get("containerStatuses") or []
                if selected_container is None and len(container_statuses) > 1:
                    unready = [
                        str(item.get("name"))
                        for item in container_statuses
                        if isinstance(item, dict) and not item.get("ready") and item.get("name")
                    ]
                    if unready:
                        selected_container = unready[0]
                    elif isinstance(container_statuses[0], dict) and container_statuses[0].get("name"):
                        selected_container = str(container_statuses[0]["name"])

                log_params: dict[str, str] = {"tailLines": str(bounded_tail)}
                if selected_container:
                    log_params["container"] = selected_container

                logs_resp = client.get(
                    f"{api_url}/api/v1/namespaces/{namespace}/pods/{pod_name}/log",
                    params=log_params,
                    headers=headers,
                )
                logs_error: str | None = None
                if logs_resp.status_code == 200:
                    raw_logs = logs_resp.text
                else:
                    raw_logs = ""
                    logs_error = f"HTTP_{logs_resp.status_code}"
        except (httpx.HTTPError, ValueError, OSError) as exc:
            return {
                "status": "error",
                "connector": "kubernetes",
                "error": exc.__class__.__name__,
            }

        pod_status = pod_data.get("status") or {}
        containers: list[dict[str, Any]] = []
        for c_stat in pod_status.get("containerStatuses") or []:
            if not isinstance(c_stat, dict):
                continue
            waiting = ((c_stat.get("state") or {}).get("waiting") or {})
            containers.append(
                {
                    "name": c_stat.get("name"),
                    "ready": bool(c_stat.get("ready")),
                    "restart_count": int(c_stat.get("restartCount") or 0),
                    "waiting_reason": waiting.get("reason"),
                }
            )

        events: list[dict[str, Any]] = []
        for event in (events_data.get("items") or [])[:_MAX_EVENTS]:
            if not isinstance(event, dict):
                continue
            events.append(
                {
                    "type": event.get("type"),
                    "reason": event.get("reason"),
                    "message": sanitize_log(str(event.get("message") or ""))[:240],
                }
            )

        result: dict[str, Any] = {
            "status": "ok",
            "connector": self.connector_name,
            "namespace": namespace,
            "pod_name": pod_name,
            "phase": pod_status.get("phase"),
            "containers": containers,
            "events": events,
            "logs_tail": sanitize_log(raw_logs)[-4000:],
        }
        if events_error:
            result["events_error"] = events_error
        if logs_error:
            result["logs_error"] = logs_error
        return result


k8s_client = K8sReadOnlyClient()
k8s_inspect_pod = k8s_client.inspect_pod
