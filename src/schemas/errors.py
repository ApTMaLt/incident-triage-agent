"""Standardized error response DTO schemas for API error reporting."""

from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field


class ErrorResponse(BaseModel):
    """Unified error response model returned on HTTP 4xx and 5xx errors."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra=cast(
            dict[str, Any],
            {
                "example": {
                    "error": "IncidentTriageError",
                    "message": "Model inference failed: connection refused to Ollama daemon",
                    "details": {
                        "component": "ollama_client",
                        "host": "http://127.0.0.1:11434",
                        "timestamp": "2026-11-21T17:30:00Z",
                    },
                }
            },
        ),
    )

    error: str = Field(
        ...,
        description="Error class or classification slug (e.g. IncidentTriageError, ValidationError)",
        examples=["IncidentTriageError", "ValidationError"],
    )
    message: str = Field(
        ...,
        description="Human-readable description of what caused the failure",
        examples=["Model inference failed: connection refused to Ollama daemon"],
    )
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional debugging or contextual details regarding the error",
    )
