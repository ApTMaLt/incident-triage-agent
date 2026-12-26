"""Prometheus Alertmanager webhook ingestion route with TTL fingerprint deduplication."""

import hashlib
import html
import json
import logging
import threading
from typing import Annotated

import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, Query, Response, status

from src.agent.orchestrator import AgentOrchestrator
from src.api.dependencies import get_agent_orchestrator, get_state_store, verify_api_key
from src.core.config import settings
from src.core.exceptions import ModelBusyError, ModelInferenceError
from src.core.metrics import metrics_registry
from src.core.storage import SQLiteStateStore, state_store
from src.schemas.webhook import (
    AlertmanagerAlert,
    AlertmanagerPayload,
    AlertmanagerResponse,
    AlertTriageOutcome,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Incident Analysis"])

class AlertDeduplicator:
    """Restart-safe TTL deduplicator backed by SQLiteStateStore."""

    def __init__(self, store: SQLiteStateStore | None = None) -> None:
        self._store = store

    def _effective_store(self) -> SQLiteStateStore:
        return self._store if self._store is not None else state_store

    def seen_recently(
        self,
        fingerprint: str,
        ttl_seconds: float | None = None,
        store: SQLiteStateStore | None = None,
    ) -> bool:
        """Return True if fingerprint was recorded within TTL; otherwise record it and return False."""
        ttl = settings.alert_dedup_ttl_seconds if ttl_seconds is None else ttl_seconds
        target_store = store if store is not None else self._effective_store()
        return target_store.check_and_record_fingerprint(fingerprint, ttl)

    def clear(self, store: SQLiteStateStore | None = None) -> None:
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


def _notify_telegram_alert(alertname: str, report) -> None:
    """Best-effort Telegram push for completed async Alertmanager triage (no-op unless configured)."""
    token = settings.telegram_bot_token.strip()
    chat_ids = settings.parsed_allowed_chat_ids
    if not token or not chat_ids:
        return
    text = (
        f"<b>Alertmanager Triage:</b> {html.escape(alertname)}\n"
        f"<b>Service:</b> <code>{html.escape(report.service_name)}</code> | "
        f"<b>Route:</b> <code>{html.escape(report.execution_route.value)}</code>\n"
        f"<b>Severity:</b> {html.escape(report.severity.value)}\n"
        f"<b>Runbook:</b> <code>{html.escape(report.runbook_source)}</code>\n"
        f"<b>Root Cause:</b> {html.escape(report.root_cause[:300])}"
    )
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for chat_id in sorted(chat_ids):
        try:
            resp = httpx.post(
                url,
                json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
                timeout=5.0,
            )
            if resp.status_code >= 400:
                logger.warning("Telegram alert push failed for chat_id=%s: HTTP %s", chat_id, resp.status_code)
        except httpx.HTTPError as exc:
            logger.warning("Telegram alert push error for chat_id=%s: %s", chat_id, exc.__class__.__name__)


def _triage_alert_sync(
    fingerprint: str,
    alertname: str,
    raw_log: str,
    service_hint: str | None,
    orchestrator: AgentOrchestrator,
    store: SQLiteStateStore,
) -> AlertTriageOutcome:
    """Execute triage for a single firing alert, persist incident history, notify Telegram, and record metrics."""
    try:
        report = orchestrator.analyze_incident(raw_log=raw_log, service=service_hint)
        try:
            store.record_incident(report, source="webhook")
        except OSError as storage_exc:
            logger.warning("Failed to persist webhook incident history: %s", storage_exc)
        _notify_telegram_alert(alertname, report)
        metrics_registry.record_alertmanager_alert("analyzed")
        return AlertTriageOutcome(
            fingerprint=fingerprint,
            alertname=alertname,
            status="analyzed",
            report=report,
        )
    except ModelBusyError:
        metrics_registry.record_inference_error("busy_429")
        metrics_registry.record_alertmanager_alert("error")
        return AlertTriageOutcome(
            fingerprint=fingerprint,
            alertname=alertname,
            status="busy",
            message="LLM inference queue is busy; retry later.",
        )
    except (ModelInferenceError, RuntimeError, ValueError, KeyError) as exc:
        logger.error("Alertmanager triage failed for %s (%s): %s", alertname, fingerprint, exc)
        metrics_registry.record_alertmanager_alert("error")
        return AlertTriageOutcome(
            fingerprint=fingerprint,
            alertname=alertname,
            status="error",
            message="Failed to triage alert.",
        )


def process_one_queued_alert(orchestrator: AgentOrchestrator, store: SQLiteStateStore) -> str:
    """Claim and process one pending alert_queue item; return 'empty', 'done', 'busy', or 'failed'."""
    job = store.claim_next_pending_alert()
    if job is None:
        return "empty"
    outcome = _triage_alert_sync(
        job["fingerprint"],
        job["alertname"],
        job["raw_log"],
        job["service_hint"],
        orchestrator,
        store,
    )
    if outcome.status == "analyzed":
        store.mark_alert_done(job["id"])
        return "done"
    if outcome.status == "busy":
        store.requeue_alert_for_retry(job["id"], outcome.message or "busy")
        return "busy"
    store.mark_alert_failed(job["id"], outcome.message or outcome.status)
    return "failed"


_queue_wakeup_event = threading.Event()
_worker_active_flag = threading.Event()


def set_alert_queue_worker_active(active: bool) -> None:
    """Track whether the single lifespan alert_queue_worker thread is running."""
    if active:
        _worker_active_flag.set()
    else:
        _worker_active_flag.clear()
        _queue_wakeup_event.set()


def wait_for_alert_queue_wakeup(timeout: float) -> None:
    """Wait until a new alert is enqueued or timeout elapses, then clear the event."""
    _queue_wakeup_event.wait(timeout)
    _queue_wakeup_event.clear()


def _drain_queued_alert(
    job_id: int,
    fingerprint: str,
    alertname: str,
    raw_log: str,
    service_hint: str | None,
    orchestrator: AgentOrchestrator,
    store: SQLiteStateStore,
) -> None:
    """Backward-compatible helper delegating to the SQLite queue processor."""
    del job_id, fingerprint, alertname, raw_log, service_hint
    process_one_queued_alert(orchestrator, store)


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
            outcome = _triage_alert_sync(fingerprint, alertname, raw_log, service_hint, orchestrator, store)
            if outcome.status == "analyzed":
                analyzed_count += 1
            outcomes.append(outcome)
        else:
            job_id = store.enqueue_alert(
                fingerprint=fingerprint,
                alertname=alertname,
                raw_log=raw_log,
                service_hint=service_hint,
            )
            if _worker_active_flag.is_set():
                _queue_wakeup_event.set()
            else:
                background_tasks.add_task(
                    _drain_queued_alert,
                    job_id,
                    fingerprint,
                    alertname,
                    raw_log,
                    service_hint,
                    orchestrator,
                    store,
                )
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
