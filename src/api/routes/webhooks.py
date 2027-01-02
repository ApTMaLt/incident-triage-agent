"""Prometheus Alertmanager webhook ingestion route with TTL fingerprint deduplication."""

import hashlib
import json
import sqlite3
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Query, Response, status

from src.agent.orchestrator import AgentOrchestrator
from src.api.dependencies import get_agent_orchestrator, get_state_store, verify_api_key
from src.api.telegram_notifier import notify_telegram_alert as _notify_telegram_alert
from src.api.webhook_worker import (
    is_alert_queue_worker_active,
    process_one_queued_alert,
    set_alert_queue_worker_active,
    triage_alert_sync,
    wait_for_alert_queue_wakeup,
    wake_alert_queue_worker,
)
from src.core.config import settings
from src.core.metrics import metrics_registry
from src.core.postgres_store import PostgresStateStore
from src.core.storage import SQLiteStateStore
from src.schemas.webhook import (
    AlertmanagerAlert,
    AlertmanagerPayload,
    AlertmanagerResponse,
    AlertTriageOutcome,
)

__all__ = [
    "_notify_telegram_alert",
    "alert_deduplicator",
    "process_one_queued_alert",
    "router",
    "set_alert_queue_worker_active",
    "wait_for_alert_queue_wakeup",
]

router = APIRouter(tags=["Incident Analysis"])


class AlertDeduplicator:
    """Restart-safe TTL deduplicator backed by SQLiteStateStore or PostgresStateStore."""

    def __init__(self, store: SQLiteStateStore | PostgresStateStore | None = None) -> None:
        self._store = store

    def _effective_store(self) -> SQLiteStateStore | PostgresStateStore:
        return self._store if self._store is not None else get_state_store()

    def seen_recently(
        self,
        fingerprint: str,
        ttl_seconds: float | None = None,
        store: SQLiteStateStore | PostgresStateStore | None = None,
    ) -> bool:
        """Return True if fingerprint was recorded within TTL; otherwise record it and return False."""
        ttl = settings.alert_dedup_ttl_seconds if ttl_seconds is None else ttl_seconds
        target_store = store if store is not None else self._effective_store()
        return target_store.check_and_record_fingerprint(fingerprint, ttl)

    def clear(self, store: SQLiteStateStore | PostgresStateStore | None = None) -> None:
        """Clear all tracked fingerprints (used in unit tests)."""
        target_store = store if store is not None else self._effective_store()
        target_store.clear_fingerprints()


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


@router.get(
    "/api/v1/alerts/queue",
    summary="Inspect persistent SQLite alert_queue status counts",
    dependencies=[Depends(verify_api_key)],
)
def get_alert_queue_status(
    store: Annotated[SQLiteStateStore, Depends(get_state_store)],
) -> dict[str, int]:
    """Return pending, processing, done, and failed alert_queue counts."""
    return store.get_alert_queue_counts()


@router.post(
    "/api/v1/webhooks/alertmanager",
    response_model=AlertmanagerResponse,
    summary="Ingest Prometheus Alertmanager webhook with TTL deduplication",
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_api_key)],
)
def ingest_alertmanager_webhook(
    payload: AlertmanagerPayload,
    response: Response,
    background_tasks: BackgroundTasks,
    orchestrator: Annotated[AgentOrchestrator, Depends(get_agent_orchestrator)],
    store: Annotated[SQLiteStateStore, Depends(get_state_store)],
    sync: bool = Query(default=False, description="Run triage inline and return HTTP 200 instead of async 202"),
) -> AlertmanagerResponse:
    """Accept Alertmanager alerts, deduplicate, and triage firing alerts asynchronously (or inline if sync=true)."""
    response.status_code = status.HTTP_200_OK if sync else status.HTTP_202_ACCEPTED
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

        if alert_deduplicator.seen_recently(fingerprint, store=store):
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
        if sync:
            outcome = triage_alert_sync(fingerprint, alertname, raw_log, service_hint, orchestrator, store)
            if outcome.status == "analyzed":
                analyzed_count += 1
            else:
                store.delete_fingerprint(fingerprint)
            outcomes.append(outcome)
        else:
            try:
                job_id = store.enqueue_alert(
                    fingerprint=fingerprint,
                    alertname=alertname,
                    raw_log=raw_log,
                    service_hint=service_hint,
                )
            except (sqlite3.Error, OSError):
                store.delete_fingerprint(fingerprint)
                raise
            if is_alert_queue_worker_active():
                wake_alert_queue_worker()
            else:
                background_tasks.add_task(process_one_queued_alert, orchestrator, store)
            outcomes.append(
                AlertTriageOutcome(
                    fingerprint=fingerprint,
                    alertname=alertname,
                    status="queued",
                    message=f"Queued for background triage (job_id={job_id}).",
                )
            )

    return AlertmanagerResponse(
        total=len(payload.alerts),
        analyzed=analyzed_count,
        deduplicated=deduplicated_count,
        ignored=ignored_count,
        outcomes=outcomes,
    )
