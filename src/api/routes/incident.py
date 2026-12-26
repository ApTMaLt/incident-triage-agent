"""Incident triage and analysis endpoints."""

import logging
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, HTTPException, status

from src.agent.orchestrator import AgentOrchestrator
from src.api.dependencies import get_agent_orchestrator
from src.core.exceptions import ModelBusyError, ModelInferenceError
from src.schemas.errors import ErrorResponse
from src.schemas.incident import AnalyzeRequest, IncidentReport

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Incident Analysis"])


@router.post(
    "/api/v1/analyze",
    response_model=IncidentReport,
    summary="Analyze incident log using agentic ReAct loop",
    status_code=status.HTTP_200_OK,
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
)
def analyze_incident_log(
    payload: AnalyzeRequest,
    orchestrator: Annotated[AgentOrchestrator, Depends(get_agent_orchestrator)],
) -> IncidentReport:
    """Analyze raw error log or stacktrace, query RAG runbooks, and generate structured IncidentReport."""
    if not payload.raw_log.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The 'raw_log' field cannot be empty.",
        )

    try:
        return orchestrator.analyze_incident(
            raw_log=payload.raw_log,
            service=payload.service,
        )
    except (ModelBusyError, ModelInferenceError):
        raise
    except (RuntimeError, ValueError, KeyError) as exc:
        logger.exception("Incident analysis failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error during incident analysis.",
        ) from exc
