"""Background worker helpers for the persistent SQLite alert_queue."""

import logging
import threading

from src.agent.orchestrator import AgentOrchestrator
from src.agent.telemetry_localizer import collect_live_multimodal_telemetry
from src.api.telegram_notifier import notify_telegram_alert
from src.connectors.loki import loki_client
from src.connectors.prometheus import prometheus_client
from src.connectors.traces import trace_client
from src.core.config import settings
from src.core.exceptions import ModelBusyError, ModelInferenceError
from src.core.metrics import metrics_registry
from src.core.postgres_store import PostgresStateStore
from src.core.storage import SQLiteStateStore
from src.schemas.webhook import AlertTriageOutcome

logger = logging.getLogger(__name__)

_queue_wakeup_event = threading.Event()
_worker_active_flag = threading.Event()


def triage_alert_sync(
    fingerprint: str,
    alertname: str,
    raw_log: str,
    service_hint: str | None,
    orchestrator: AgentOrchestrator,
    store: SQLiteStateStore | PostgresStateStore,
) -> AlertTriageOutcome:
    """Execute triage for one firing alert, persist incident history, notify Telegram, and record metrics."""
    try:
        telemetry = None
        has_prom = bool(settings.prometheus_url.strip())
        has_logs = bool(settings.multimodal_live_logs_enabled and settings.loki_url.strip())
        has_traces = bool(settings.jaeger_url.strip())
        if has_prom or has_logs or has_traces:
            telemetry = collect_live_multimodal_telemetry(
                prometheus_client,
                loki_client,
                trace_client=trace_client if has_traces else None,
                trace_services=[service_hint] if (has_traces and service_hint) else None,
            )
        if telemetry is not None:
            report = orchestrator.analyze_incident(raw_log=raw_log, service=service_hint, telemetry=telemetry)
        else:
            report = orchestrator.analyze_incident(raw_log=raw_log, service=service_hint)
        try:
            store.record_incident(report, source="webhook")
        except OSError as storage_exc:
            logger.warning("Failed to persist webhook incident history: %s", storage_exc)
        notify_telegram_alert(alertname, report)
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


def process_one_queued_alert(orchestrator: AgentOrchestrator, store: SQLiteStateStore | PostgresStateStore) -> str:
    """Claim and process one pending alert_queue item; return 'empty', 'done', 'busy', or 'failed'."""
    job = store.claim_next_pending_alert()
    if job is None:
        return "empty"
    outcome = triage_alert_sync(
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


def set_alert_queue_worker_active(active: bool) -> None:
    """Track whether the single lifespan alert_queue_worker thread is running."""
    if active:
        _worker_active_flag.set()
    else:
        _worker_active_flag.clear()
        _queue_wakeup_event.set()


def is_alert_queue_worker_active() -> bool:
    """Return True when the lifespan alert_queue_worker thread is active."""
    return _worker_active_flag.is_set()


def wake_alert_queue_worker() -> None:
    """Signal the lifespan alert_queue_worker thread to drain newly enqueued work."""
    _queue_wakeup_event.set()


def wait_for_alert_queue_wakeup(timeout: float) -> None:
    """Wait until a new alert is enqueued or timeout elapses."""
    _queue_wakeup_event.wait(timeout)


def clear_alert_queue_wakeup() -> None:
    """Clear wakeup flag before draining so enqueues during processing are never lost."""
    _queue_wakeup_event.clear()
