"""Incident triage and analysis endpoints."""

import logging
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.agent.orchestrator import AgentOrchestrator
from src.api.dependencies import get_agent_orchestrator, get_state_store, verify_api_key
from src.core.exceptions import ModelBusyError, ModelInferenceError
from src.core.storage import SQLiteStateStore
from src.mining.process_miner import process_miner
from src.schemas.errors import ErrorResponse
from src.schemas.history import (
    ApprovalAuditItem,
    ApprovalAuditResponse,
    ApprovalRequest,
    ApprovalResponse,
    IncidentHistoryItem,
    IncidentHistoryResponse,
)
from src.schemas.incident import AnalyzeRequest, IncidentReport

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Incident Analysis"])


@router.post(
    "/api/v1/analyze",
    response_model=IncidentReport,
    summary="Analyze incident log using agentic ReAct loop",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_api_key)],
    responses=cast(
        dict[int | str, dict[str, Any]],
        {
            status.HTTP_400_BAD_REQUEST: {
                "model": ErrorResponse,
                "description": "The submitted raw_log payload is empty or whitespace-only",
            },
            status.HTTP_429_TOO_MANY_REQUESTS: {
                "model": ErrorResponse,
                "description": "Local GPU inference queue is busy; retry after Retry-After seconds",
            },
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "model": ErrorResponse,
                "description": "Local LLM inference service (Ollama) is unavailable or timed out",
            },
            status.HTTP_500_INTERNAL_SERVER_ERROR: {
                "model": ErrorResponse,
                "description": "Internal error during triage pipeline",
            },
        },
    ),
)
@router.post(
    "/ask",
    response_model=IncidentReport,
    summary="Analyze incident alias",
    include_in_schema=False,
    dependencies=[Depends(verify_api_key)],
)
def analyze_incident_log(
    payload: AnalyzeRequest,
    orchestrator: Annotated[AgentOrchestrator, Depends(get_agent_orchestrator)],
    store: Annotated[SQLiteStateStore, Depends(get_state_store)],
) -> IncidentReport:
    """Analyze raw error log or stacktrace, query RAG runbooks, and generate structured IncidentReport."""
    if not payload.raw_log.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The 'raw_log' field cannot be empty.",
        )

    try:
        if payload.force_slow_path:
            # Implicit negative signal: if operator bypassed FAST_PATH/FAST_ASSIST for deep LLM triage,
            # auto-demote matching active positive exemplars back to FAST_ASSIST (best-effort).
            try:
                from src.agent.tools.log_parser import extract_high_signal_query, strip_transport_wrappers
                from src.api.dependencies import get_shared_vector_store
                from src.core.config import settings
                from src.core.sanitizer import sanitize_log
                from src.jev.arbiter import jev_arbiter
                from src.jev.exemplar_normalizer import normalize_for_exemplar

                ex_store = jev_arbiter.exemplar_memory
                if settings.jev_exemplar_enabled and ex_store is not None and len(ex_store) > 0:
                    safe_log = sanitize_log(payload.raw_log)
                    q_text = strip_transport_wrappers(extract_high_signal_query(safe_log)) or safe_log
                    if settings.jev_exemplar_normalize_entities:
                        q_text = normalize_for_exemplar(q_text) or q_text
                    vec = get_shared_vector_store().generate_embeddings([q_text], is_query=True)[0]
                    ex_store.demote_matching(vec, service=payload.service, sim_threshold=settings.jev_exemplar_sim_threshold)
            except Exception as demote_exc:
                logger.debug("Implicit exemplar demotion skipped: %s", demote_exc)
        report = orchestrator.analyze_incident(
            raw_log=payload.raw_log,
            service=payload.service,
            force_slow_path=payload.force_slow_path,
        )
        try:
            store.record_incident(report, source="api")
        except OSError as storage_exc:
            logger.warning("Failed to persist incident history: %s", storage_exc)
        return report
    except (ModelBusyError, ModelInferenceError):
        raise
    except (RuntimeError, ValueError, KeyError) as exc:
        logger.exception("Incident analysis failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error during incident analysis.",
        ) from exc


@router.get(
    "/api/v1/incidents",
    response_model=IncidentHistoryResponse,
    summary="List recent triaged incidents from persistent SQLite history",
    dependencies=[Depends(verify_api_key)],
)
def list_incident_history(
    store: Annotated[SQLiteStateStore, Depends(get_state_store)],
    limit: int = Query(default=20, ge=1, le=200, description="Maximum number of records to return"),
) -> IncidentHistoryResponse:
    """Return recent incident triage summaries ordered newest first."""
    items = [IncidentHistoryItem(**row) for row in store.list_incidents(limit=limit)]
    return IncidentHistoryResponse(total=len(items), items=items)


@router.post(
    "/api/v1/approvals",
    response_model=ApprovalResponse,
    summary="Record a human-in-the-loop approval/rejection decision for dangerous commands",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_api_key)],
)
def record_command_approval(
    payload: ApprovalRequest,
    store: Annotated[SQLiteStateStore, Depends(get_state_store)],
) -> ApprovalResponse:
    """Persist an operator approval or rejection audit record in SQLite."""
    record_id = store.record_approval(
        operator_id=payload.operator_id,
        decision=payload.decision,
        incident_ref=payload.incident_ref,
        commands=payload.commands,
    )
    return ApprovalResponse(
        id=record_id,
        decision=payload.decision,
        incident_ref=payload.incident_ref,
    )


@router.get(
    "/api/v1/approvals",
    response_model=ApprovalAuditResponse,
    summary="List recent HITL command approval audit decisions from SQLite",
    dependencies=[Depends(verify_api_key)],
)
def list_command_approvals(
    store: Annotated[SQLiteStateStore, Depends(get_state_store)],
    limit: int = Query(default=20, ge=1, le=200, description="Maximum number of audit records to return"),
) -> ApprovalAuditResponse:
    """Return recent operator approval/rejection audit records ordered newest first."""
    items = [ApprovalAuditItem(**row) for row in store.list_approvals(limit=limit)]
    return ApprovalAuditResponse(total=len(items), items=items)


@router.get(
    "/api/v1/topology",
    summary="Inspect service dependency graph and optional ProcessMiner DFG summary",
    dependencies=[Depends(verify_api_key)],
)
def get_service_topology(
    service: str | None = Query(default=None, description="Optional service name for DFG discovery"),
) -> dict[str, Any]:
    """Return service dependency edges from config/services.json and optional DFG summary."""
    graph = process_miner.build_topology_graph()
    nodes = sorted(graph.nodes())
    edges = [{"source": src, "target": dst} for src, dst in sorted(graph.edges())]
    payload: dict[str, Any] = {
        "nodes": nodes,
        "edges": edges,
        "service_count": len(nodes),
        "edge_count": len(edges),
    }
    if service and service.strip():
        payload["dfg"] = process_miner.discover(service_name=service.strip())
    return payload
