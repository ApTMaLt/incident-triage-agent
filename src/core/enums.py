"""Domain enumerations for system health, service probes, and RAG retrieval statuses."""

from enum import Enum


class SystemStatus(str, Enum):
    """Operational status for system components (Ollama, ChromaDB, API)."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNREACHABLE = "unreachable"
    OFFLINE = "offline"


class ServiceStatus(str, Enum):
    """TCP socket probe verdict for infrastructure services."""

    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    UNKNOWN = "UNKNOWN"


class RetrievalStatus(str, Enum):
    """Outcome status for semantic knowledge base retrieval."""

    FOUND = "found"
    NOT_FOUND = "not_found"
    ERROR = "error"


class RunbookStatus(str, Enum):
    """Ingestion status for runbook persistence."""

    CREATED = "created"
