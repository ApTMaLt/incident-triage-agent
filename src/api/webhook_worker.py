"""Background worker helpers for the persistent SQLite alert_queue."""

import logging
import re
import threading

from src.agent.orchestrator import AgentOrchestrator
from src.agent.telemetry_localizer import collect_live_multimodal_telemetry
from src.api.telegram_notifier import notify_telegram_alert
from src.connectors.loki import LokiClient, loki_client
from src.connectors.prometheus import prometheus_client
from src.connectors.traces import trace_client
from src.core.config import settings
from src.core.exceptions import ModelBusyError, ModelInferenceError
from src.core.metrics import metrics_registry
from src.core.postgres_store import PostgresStateStore
from src.core.storage import SQLiteStateStore
from src.schemas.webhook import AlertTriageOutcome

logger = logging.getLogger(__name__)

_SAFE_SERVICE_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_LABEL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FAILURE_SIGNAL_RE = re.compile(
    r"(?i)(error|fatal|exception|panic|traceback|timeout|timed out|refused|oom|out of memory|"
    r"denied|misconf|deadlock|sqlstate|wrongtype|maxclients|50[0-9]|413|econn)"
)
_MAX_ENRICHED_LINES = 15
_DRY_ALERT_CHAR_LIMIT = 250


def is_dry_alert_log(raw_log: str) -> bool:
    """Return True when an alert payload lacks rich stacktrace/error lines and benefits from Loki context."""
    text = (raw_log or "").strip()
    if len(text) < _DRY_ALERT_CHAR_LIMIT:
        return True
    return _FAILURE_SIGNAL_RE.search(text) is None


def enrich_alert_log_with_loki(
    raw_log: str,
    service_hint: str | None,
    client: LokiClient | None = None,
) -> str:
    """Append sanitized recent Loki error lines for dry Alertmanager alerts (strict LogQL escaping)."""
    if not getattr(settings, "loki_alert_enrichment_enabled", True):
        return raw_log
    if not str(getattr(settings, "loki_url", "") or "").strip():
        return raw_log
    svc = str(service_hint or "").strip()
    if not svc or not _SAFE_SERVICE_RE.match(svc):
        return raw_log
    label = str(getattr(settings, "loki_service_label", "service") or "service").strip()
    if not _SAFE_LABEL_RE.match(label):
        return raw_log
    if not is_dry_alert_log(raw_log):
        return raw_log
    active_client = client or loki_client
    logql = f'{{{label}="{svc}"}} |~ "(?i)(error|fatal|exception|panic|timeout|refused|oom|denied|misconf|deadlock)"'
    try:
        res = active_client.query_range(logql=logql, limit=_MAX_ENRICHED_LINES, lookback_minutes=5)
    except (RuntimeError, ValueError, OSError) as exc:
        logger.debug("Loki alert enrichment skipped for %s: %s", svc, exc)
        return raw_log
    if not isinstance(res, dict) or res.get("status") != "ok":
        return raw_log
    entries = res.get("logs") or res.get("entries") or []
    lines = [str(item.get("line") or "").strip() for item in entries if isinstance(item, dict)]
    lines = [line for line in lines if line][:_MAX_ENRICHED_LINES]
    if not lines:
        return raw_log
    return f"{raw_log.rstrip()}\n\n[Loki error logs (±5m, {svc})]:\n" + "\n".join(lines)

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
        enriched_log = enrich_alert_log_with_loki(raw_log, service_hint, loki_client)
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
            report = orchestrator.analyze_incident(raw_log=enriched_log, service=service_hint, telemetry=telemetry)
        else:
            report = orchestrator.analyze_incident(raw_log=enriched_log, service=service_hint)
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
