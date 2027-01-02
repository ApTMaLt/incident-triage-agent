"""Dependency injection helpers for FastAPI routes."""

import hmac

from fastapi import Header, HTTPException, status

from src.agent.orchestrator import AgentOrchestrator
from src.agent.tools import get_vector_store
from src.core.config import settings
from src.core.postgres_store import PostgresStateStore
from src.core.storage import SQLiteStateStore, state_store
from src.rag.vector_store import VectorStoreManager

_orchestrator_instance: AgentOrchestrator | None = None
_postgres_store_instance: PostgresStateStore | None = None
_postgres_store_dsn: str = ""


def get_agent_orchestrator() -> AgentOrchestrator:
    """Return singleton instance of AgentOrchestrator."""
    global _orchestrator_instance
    if _orchestrator_instance is None:
        _orchestrator_instance = AgentOrchestrator()
    return _orchestrator_instance


def get_shared_vector_store() -> VectorStoreManager:
    """Return singleton instance of VectorStoreManager (ChromaDB; PgVectorStore is not yet wired)."""
    return get_vector_store()


def get_state_store() -> SQLiteStateStore | PostgresStateStore:
    """Return PostgresStateStore when POSTGRES_DSN is set, else singleton SQLiteStateStore."""
    global _postgres_store_instance, _postgres_store_dsn
    dsn = settings.postgres_dsn.strip()
    if dsn:
        if _postgres_store_instance is None or _postgres_store_dsn != dsn:
            _postgres_store_instance = PostgresStateStore(dsn=dsn)
            _postgres_store_dsn = dsn
        return _postgres_store_instance
    return state_store


def reset_state_store_cache() -> None:
    """Clear cached PostgresStateStore singleton (used in tests)."""
    global _postgres_store_instance, _postgres_store_dsn
    _postgres_store_instance = None
    _postgres_store_dsn = ""


def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    """Verify X-API-Key or Authorization Bearer header on protected endpoints."""
    expected = settings.api_key.strip()
    if not expected:
        if not settings.allow_unauthenticated:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="API authentication is required (API_KEY is empty and ALLOW_UNAUTHENTICATED=false).",
            )
        return
    provided = x_api_key
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )
