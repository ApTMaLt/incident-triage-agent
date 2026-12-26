"""Centralized liveness and readiness diagnostics service for Ollama and ChromaDB."""

import logging

from src.agent.tools import get_vector_store
from src.core.config import settings
from src.core.enums import SystemStatus
from src.core.ollama_client import ollama_provider
from src.schemas.health import ChromaDBHealthDTO, OllamaHealthDTO, SystemHealthResponse

logger = logging.getLogger(__name__)


class SystemHealthService:
    """Aggregates operational health checks for GPU Ollama and ChromaDB vector store."""

    @staticmethod
    def check_ollama() -> tuple[SystemStatus, bool, str | None]:
        """Verify Ollama server connection and target model presence."""
        reachable, model_found, err = ollama_provider.check_health()
        status = SystemStatus.HEALTHY if reachable else SystemStatus.UNREACHABLE
        return status, model_found, err

    @staticmethod
    def check_chromadb() -> tuple[SystemStatus, int, str | None]:
        """Verify ChromaDB connectivity and return indexed runbook count."""
        try:
            store = get_vector_store()
            return SystemStatus.HEALTHY, store.count_unique_runbooks(), None
        except (RuntimeError, ValueError, OSError, KeyError) as exc:
            logger.error("ChromaDB health check error: %s", exc)
            return SystemStatus.OFFLINE, 0, str(exc)

    def get_system_health(self) -> SystemHealthResponse:
        """Build aggregated SystemHealthResponse DTO."""
        ollama_status, model_found, _ = self.check_ollama()
        vs_status, vs_count, _ = self.check_chromadb()
        is_healthy = (ollama_status == SystemStatus.HEALTHY) and (vs_status == SystemStatus.HEALTHY)

        return SystemHealthResponse(
            status=SystemStatus.HEALTHY.value if is_healthy else SystemStatus.DEGRADED.value,
            ollama=OllamaHealthDTO(
                status=ollama_status.value,
                target_model=settings.ollama_model,
                model_present=model_found,
            ),
            chromadb=ChromaDBHealthDTO(
                status=vs_status.value,
                indexed_runbooks_count=vs_count,
            ),
        )


health_service = SystemHealthService()
