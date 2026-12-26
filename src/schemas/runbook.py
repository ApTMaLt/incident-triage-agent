"""Runbook management and vector indexing DTO schemas."""

from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field


class RunbookCreateRequest(BaseModel):
    """Payload for adding a new markdown runbook to the vector knowledge base."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra=cast(
            dict[str, Any],
            {
                "example": {
                    "title": "Celery Worker Task Deadlock",
                    "error_type": "celery_worker_deadlock",
                    "content": "# Title: Celery Deadlock\n\n## Remediation\nRestart celery service.",
                }
            },
        ),
    )

    title: str = Field(..., min_length=3, max_length=150, description="Title of runbook")
    error_type: str = Field(..., min_length=2, max_length=100, description="Classification slug")
    content: str = Field(..., min_length=10, max_length=50_000, description="Markdown body")


class RunbookCreateResponse(BaseModel):
    """Response returned upon successfully embedding and persisting a runbook."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra=cast(
            dict[str, Any],
            {
                "example": {
                    "status": "created",
                    "id": "runbook_celery_worker_deadlock",
                    "title": "Celery Worker Task Deadlock",
                    "total_runbooks": 21,
                }
            },
        ),
    )

    status: str = Field(default="created", description="Ingestion status")
    id: str = Field(..., description="Unique document identifier in ChromaDB")
    title: str = Field(..., description="Human-readable title of registered runbook")
    total_runbooks: int = Field(..., ge=1, description="Updated total number of indexed runbooks")


class RunbookItemDTO(BaseModel):
    """Metadata summary of a single indexed runbook document."""

    model_config = ConfigDict(str_strip_whitespace=True)

    id: str = Field(..., description="Unique document ID in ChromaDB")
    title: str = Field(..., description="Human-readable title of the runbook")
    error_type: str = Field(..., description="Target error classification slug")
    source_file: str | None = Field(default=None, description="Original markdown filename")


class RunbookListResponse(BaseModel):
    """Response containing list of all indexed runbooks in the vector knowledge base."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra=cast(
            dict[str, Any],
            {
                "example": {
                    "total": 20,
                    "runbooks": [
                        {
                            "id": "runbook_postgresql_pool_exhaustion",
                            "title": "PostgreSQL Connection Pool Exhaustion",
                            "error_type": "postgresql_pool_exhaustion",
                            "source_file": "postgresql_pool_exhaustion.md",
                        }
                    ],
                }
            },
        ),
    )

    total: int = Field(..., ge=0, description="Total number of indexed runbooks available")
    runbooks: list[RunbookItemDTO] = Field(..., description="List of indexed runbook metadata items")
