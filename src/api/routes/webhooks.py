"""Prometheus Alertmanager webhook ingestion route with TTL fingerprint deduplication."""

import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from typing import Annotated

from fastapi import APIRouter, Depends, status

from src.agent.orchestrator import AgentOrchestrator
from src.api.dependencies import get_agent_orchestrator, verify_api_key
from src.core.config import settings
from src.core.exceptions import ModelBusyError, ModelInferenceError
from src.core.metrics import metrics_registry
from src.schemas.webhook import (
    AlertmanagerAlert,
    AlertmanagerPayload,
    AlertmanagerResponse,
    AlertTriageOutcome,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Incident Analysis"])

_MAX_DEDUP_CACHE_SIZE = 500


class AlertDeduplicator:
    """Bounded thread-safe TTL cache preventing duplicate triage of repeated alerts."""

    def __init__(self, max_entries: int = _MAX_DEDUP_CACHE_SIZE) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, float] = OrderedDict()
        self._max_entries = max_entries

    def _evict_expired(self, now: float) -> None:
        expired_keys = [fp for fp, expires_at in self._entries.items() if expires_at <= now]
        for key in expired_keys:
            self._entries.pop(key, None)

    def seen_recently(self, fingerprint: str, ttl_seconds: float | None = None) -> bool:
        """Return True if fingerprint was recorded within TTL; otherwise record it and return False."""
        ttl = settings.alert_dedup_ttl_seconds if ttl_seconds is None else ttl_seconds
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            expires_at = self._entries.get(fingerprint)
            if expires_at is not None and expires_at > now:
                self._entries.move_to_end(fingerprint)
                return True
            self._entries[fingerprint] = now + max(0.0, ttl)
            self._entries.move_to_end(fingerprint)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
            return False

    def clear(self) -> None:
        """Clear all tracked fingerprints (used in unit tests)."""
        with self._lock:
            self._entries.clear()


alert_deduplicator = AlertDeduplicator()


def _resolve_fingerprint(alert: AlertmanagerAlert) -> str:
    """Use Alertmanager fingerprint when present, else SHA-256 of sorted labels."""
    explicit = alert.fingerprint.strip()
    if explicit:
        return explicit
    canonical = json.dumps(sorted(alert.labels.items()), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _format_alert_as_log(alert: AlertmanagerAlert) -> tuple[str, str | None]:
    """Convert an Alertmanager alert into a concise triage log and optional service hint."""
    alertname = alert.labels.get("alertname", "UnnamedAlert")
    severity = alert.labels.get("severity", "high").upper()
    service = alert.labels.get("service") or alert.labels.get("job")
    instance = alert.labels.get("instance", "")
    summary = alert.annotations.get("summary", "")
    description = alert.annotations.get("description", "")

    lines = [f"[{severity}] Alert: {alertname}"]
    if service:
        lines.append(f"Service: {service}")
    if instance:
        lines.append(f"Instance: {instance}")
    if summary:
        lines.append(f"Summary: {summary}")
    if description:
        lines.append(f"Description: {description}")
    return "\n".join(lines), service


@router.post(
    "/api/v1/webhooks/alertmanager",
    response_model=AlertmanagerResponse,
    summary="Ingest Prometheus Alertmanager webhook with TTL deduplication",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_api_key)],
)
def ingest_alertmanager_webhook(
    payload: AlertmanagerPayload,
    orchestrator: Annotated[AgentOrchestrator, Depends(get_agent_orchestrator)],
) -> AlertmanagerResponse:
    """Accept Alertmanager alerts, skip resolved/duplicate ones, and triage new firing alerts."""
    outcomes: list[AlertTriageOutcome] = []
    analyzed_count = 0
    deduplicated_count = 0
    ignored_count = 0

    for alert in payload.alerts:
        fingerprint = _resolve_fingerprint(alert)
        alertname = alert.labels.get("alertname", "unknown")

        if alert.status.lower() != "firing":
            ignored_count += 1
            metrics_registry.record_alertmanager_alert("ignored")
            outcomes.append(
                AlertTriageOutcome(
                    fingerprint=fingerprint,
                    alertname=alertname,
                    status="ignored",
                    message=f"Alert status '{alert.status}' ignored.",
                )
            )
            continue

        if alert_deduplicator.seen_recently(fingerprint):
            deduplicated_count += 1
            metrics_registry.record_alertmanager_alert("deduplicated")
            outcomes.append(
                AlertTriageOutcome(
                    fingerprint=fingerprint,
                    alertname=alertname,
                    status="deduplicated",
                    message="Skipped duplicate firing alert within TTL window.",
                )
            )
            continue

        raw_log, service_hint = _format_alert_as_log(alert)
        try:
            report = orchestrator.analyze_incident(raw_log=raw_log, service=service_hint)
            analyzed_count += 1
            metrics_registry.record_alertmanager_alert("analyzed")
            outcomes.append(
                AlertTriageOutcome(
                    fingerprint=fingerprint,
                    alertname=alertname,
                    status="analyzed",
                    report=report,
                )
            )
        except ModelBusyError:
            metrics_registry.record_inference_error("busy_429")
            metrics_registry.record_alertmanager_alert("error")
            outcomes.append(
                AlertTriageOutcome(
                    fingerprint=fingerprint,
                    alertname=alertname,
                    status="busy",
                    message="LLM inference queue is busy; retry later.",
                )
            )
        except (ModelInferenceError, RuntimeError, ValueError, KeyError) as exc:
            logger.error("Alertmanager triage failed for %s (%s): %s", alertname, fingerprint, exc)
            metrics_registry.record_alertmanager_alert("error")
            outcomes.append(
                AlertTriageOutcome(
                    fingerprint=fingerprint,
                    alertname=alertname,
                    status="error",
                    message="Failed to triage alert.",
                )
            )

    return AlertmanagerResponse(
        total=len(payload.alerts),
        analyzed=analyzed_count,
        deduplicated=deduplicated_count,
        ignored=ignored_count,
        outcomes=outcomes,
    )
