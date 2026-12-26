"""Domain exceptions for AIOps Incident Triage Agent."""

from typing import Any


class IncidentTriageError(Exception):
    """Base exception for all incident triage domain errors."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ModelInferenceError(IncidentTriageError):
    """Raised when Ollama LLM interaction or JSON parsing encounters an unrecoverable failure."""


class ModelBusyError(IncidentTriageError):
    """Raised when the local GPU inference queue is saturated and wait times out."""
