"""Health check and service connectivity diagnostics endpoints."""

from typing import Any, cast

from fastapi import APIRouter, HTTPException, Path, Response, status
from fastapi.responses import PlainTextResponse

from src.agent.tools import check_service_health
from src.core.enums import SystemStatus
from src.core.health_service import health_service
from src.core.metrics import metrics_registry
from src.core.service_registry import service_registry
from src.schemas.errors import ErrorResponse
from src.schemas.health import SystemHealthResponse
from src.schemas.service import ServiceHealthResponse, ServiceListResponse

router = APIRouter(tags=["Health & Diagnostics"])


@router.get(
    "/live",
    summary="Lightweight process liveness probe (no external I/O)",
)
def liveness_probe() -> dict[str, str]:
    """Return immediate 200 OK confirming the API process is running."""
    return {"status": "alive"}


@router.get(
    "/metrics",
    summary="Expose operational metrics in Prometheus 0.0.4 text format",
    response_class=PlainTextResponse,
)
def prometheus_metrics() -> PlainTextResponse:
    """Return thread-safe API, backpressure, RAG, guardrail, and webhook metrics."""
    return PlainTextResponse(
        content=metrics_registry.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@router.get(
    "/ready",
    response_model=SystemHealthResponse,
    summary="Readiness probe checking Ollama and ChromaDB",
)
def readiness_probe(response: Response) -> SystemHealthResponse:
    """Return 200 when all dependencies are healthy, otherwise 503."""
    health = health_service.get_system_health()
    if health.status != SystemStatus.HEALTHY.value:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return health


@router.get(
    "/health",
    response_model=SystemHealthResponse,
    summary="Check GPU Ollama and ChromaDB liveness",
)
@router.get(
    "/api/v1/health",
    response_model=SystemHealthResponse,
    summary="System health alias",
    include_in_schema=False,
)
def check_system_health() -> SystemHealthResponse:
    """Diagnose GPU Ollama connectivity, model availability, and ChromaDB vector count."""
    return health_service.get_system_health()


@router.get(
    "/api/v1/services",
    response_model=ServiceListResponse,
    summary="List registered infrastructure services",
)
def list_registered_services() -> ServiceListResponse:
    """Retrieve canonical service names declared in the infrastructure topology registry."""
    services: list[str] = sorted(str(svc) for svc in service_registry.registered_services)
    return ServiceListResponse(total=len(services), services=services)


@router.get(
    "/api/v1/services/{service_name}/health",
    response_model=ServiceHealthResponse,
    summary="Probe service TCP socket connectivity",
    responses=cast(
        dict[int | str, dict[str, Any]],
        {
            status.HTTP_404_NOT_FOUND: {
                "model": ErrorResponse,
                "description": "Target service is unknown and not in topology registry",
            }
        },
    ),
)
def probe_service_socket(
    service_name: str = Path(..., description="Target service name (e.g., postgresql, kafka, redis)"),
) -> ServiceHealthResponse:
    """Perform deterministic TCP socket handshake to verify service availability and port status."""
    canonical = service_registry.resolve_canonical_name(service_name)
    if not canonical:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Service '{service_name}' is not recognized in topology registry.",
        )
    result = check_service_health(canonical)
    return ServiceHealthResponse(**result)
