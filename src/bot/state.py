"""Shared state, access checks, and singletons for Telegram Bot."""

from src.agent.orchestrator import AgentOrchestrator
from src.core.config import settings

_bot_orchestrator: AgentOrchestrator | None = None


def get_bot_orchestrator() -> AgentOrchestrator:
    """Return or initialize global AgentOrchestrator for the bot."""
    global _bot_orchestrator
    if _bot_orchestrator is None:
        _bot_orchestrator = AgentOrchestrator(
            model_name=settings.effective_llm_model,
            ollama_host=settings.effective_llm_base_url,
        )
    return _bot_orchestrator


def is_chat_allowed(chat_id: int | None) -> bool:
    """Check whether a Telegram chat ID is authorized when allowlist is configured."""
    allowed = settings.parsed_allowed_chat_ids
    if not allowed:
        return True
    return chat_id is not None and chat_id in allowed
