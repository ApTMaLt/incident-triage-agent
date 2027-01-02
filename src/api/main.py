"""FastAPI REST API application entry point for AI SRE Incident Triage Agent."""

import logging
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import Any, cast

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from src.api.dependencies import get_agent_orchestrator, get_shared_vector_store, get_state_store
from src.api.routes import (
    feedback_router,
    health_router,
    incident_router,
    runbooks_router,
    ui_router,
    webhooks_router,
)
from src.api.webhook_worker import (
    clear_alert_queue_wakeup,
    process_one_queued_alert,
    set_alert_queue_worker_active,
    wait_for_alert_queue_wakeup,
)
from src.core.config import settings
from src.core.exceptions import IncidentTriageError, ModelBusyError, ModelInferenceError
from src.core.metrics import metrics_registry
from src.core.observability import configure_logging, generate_request_id, request_id_var

configure_logging(settings.log_level)
logger = logging.getLogger("incident_api")

TAGS_METADATA = [
    {
        "name": "Incident Analysis",
        "description": "Agentic ReAct triage loop: error signature extraction, RAG lookup, and remediation.",
    },
    {
        "name": "Runbooks",
        "description": "Knowledge base management: dynamic indexing and listing of runbooks in ChromaDB.",
    },
    {
        "name": "Health & Diagnostics",
        "description": "Liveness diagnostics for GPU Ollama inference, ChromaDB vectors, and TCP socket probes.",
    },
]


@asynccontextmanager
async def lifespan(_application: FastAPI):
    """Warm up singletons, recover orphaned alert_queue rows, start worker, and clean up on shutdown."""
    logger.info("Initializing SRE Agent Orchestrator and Vector Store...")
    vec_store = get_shared_vector_store()
    if settings.embedding_onnx_path.strip():
        try:
            vec_store.generate_embeddings(["warmup"], is_query=True)
            logger.info("ONNX embedding session warmed up.")
        except (RuntimeError, ValueError, OSError) as exc:
            logger.warning("Skipping ONNX embedding warmup: %s", exc)
    orchestrator = get_agent_orchestrator()
    store = get_state_store()
    recovered = store.reset_orphaned_alerts()
    if recovered:
        logger.info("Recovered %d orphaned alert_queue rows back to pending.", recovered)
    pruned = store.prune_old_records(max_rows=5000)
    if any(pruned.values()):
        logger.info("Pruned old SQLite state rows on startup: %s", pruned)

    stop_event = threading.Event()

    def _alert_queue_worker() -> None:
        set_alert_queue_worker_active(True)
        try:
            while not stop_event.is_set():
                clear_alert_queue_wakeup()
                try:
                    status_label = process_one_queued_alert(orchestrator, store)
                except (RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
                    logger.warning("Alert queue worker error: %s", exc)
                    status_label = "empty"
                if status_label == "busy":
                    stop_event.wait(5.0)
                elif status_label == "empty":
                    wait_for_alert_queue_wakeup(0.5)
        finally:
            set_alert_queue_worker_active(False)

    worker = threading.Thread(target=_alert_queue_worker, name="alert_queue_worker", daemon=True)
    worker.start()
    from src.jev.stage15_verifier import stage15_verifier

    if settings.jev_stage15_enabled:
        stage15_verifier.warmup()
    logger.info("AIOps Triage API is ready to accept requests.")
    yield
    stop_event.set()
    worker.join(timeout=2.0)
    close_fn = getattr(orchestrator.ollama_client, "close", None)
    if callable(close_fn):
        close_fn()
    from src.jev.arbiter import jev_arbiter

    jev_arbiter.close()
    stage15_verifier.close()
    logger.info("Shutting down AIOps Triage API.")


app = FastAPI(
    title=settings.app_name,
    description=(
        "Production-grade SRE Incident Triage Agent API powered by local LLM "
        "(Qwen 2.5 7B on GPU), ChromaDB Vector Store (FastEmbed multilingual ONNX on CPU), "
        "and deterministic socket connectivity diagnostics."
    ),
    version=settings.app_version,
    openapi_tags=TAGS_METADATA,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/api/v1/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    cast(Any, CORSMiddleware),
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "Authorization"],
)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    """Attach correlation request_id and log request duration."""
    req_id = request.headers.get("X-Request-ID") or generate_request_id()
    token = request_id_var.set(req_id)
    started = time.perf_counter()
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if request.url.path != "/metrics":
            route_obj = request.scope.get("route")
            path_label = getattr(route_obj, "path", None) or "unmatched"
            metrics_registry.record_http_request(request.method, path_label, response.status_code)
        logger.info("%s %s -> %s (%.1f ms)", request.method, request.url.path, response.status_code, elapsed_ms)
        return response
    finally:
        request_id_var.reset(token)


@app.exception_handler(ModelBusyError)
async def model_busy_exception_handler(request: Request, exc: ModelBusyError):
    """Map saturated GPU inference queue timeouts to HTTP 429 Too Many Requests."""
    metrics_registry.record_inference_error("busy_429")
    logger.warning("LLM inference queue busy on %s: %s", request.url.path, exc.message)
    retry_after = str(max(1, int(settings.inference_queue_timeout_seconds)))
    return JSONResponse(
        status_code=HTTPStatus.TOO_MANY_REQUESTS,
        headers={"Retry-After": retry_after},
        content={
            "error": exc.__class__.__name__,
            "message": "LLM inference queue is busy. Please retry shortly.",
            "details": {},
        },
    )


@app.exception_handler(ModelInferenceError)
async def model_inference_exception_handler(request: Request, exc: ModelInferenceError):
    """Map upstream LLM inference failures to HTTP 503 with sanitized message."""
    metrics_registry.record_inference_error("unavailable_503")
    logger.error("Model inference error on %s: %s (details=%s)", request.url.path, exc.message, exc.details)
    return JSONResponse(
        status_code=HTTPStatus.SERVICE_UNAVAILABLE,
        content={
            "error": exc.__class__.__name__,
            "message": "LLM inference service is temporarily unavailable.",
            "details": {},
        },
    )


@app.exception_handler(IncidentTriageError)
async def incident_triage_exception_handler(request: Request, exc: IncidentTriageError):
    """Global handler for domain-specific incident triage errors with sanitized output."""
    logger.error("Domain exception encountered on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
        content={
            "error": exc.__class__.__name__,
            "message": "Internal incident triage error.",
            "details": {},
        },
    )


app.include_router(health_router)
app.include_router(incident_router)
app.include_router(runbooks_router)
app.include_router(webhooks_router)
app.include_router(feedback_router)
app.include_router(ui_router)


@app.get("/", include_in_schema=False)
def root_redirect():
    """Redirect root path to interactive Swagger documentation."""
    return RedirectResponse(url="/docs")
