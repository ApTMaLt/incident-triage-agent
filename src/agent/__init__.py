"""Agent package exports."""

from typing import Any

__all__ = [
    "AgentOrchestrator",
    "check_service_health",
    "parse_log_stacktrace",
    "search_knowledge_base",
]


def __getattr__(name: str) -> Any:
    if name == "AgentOrchestrator":
        from .orchestrator import AgentOrchestrator

        return AgentOrchestrator
    if name in {"check_service_health", "parse_log_stacktrace", "search_knowledge_base"}:
        from . import tools

        return getattr(tools, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
