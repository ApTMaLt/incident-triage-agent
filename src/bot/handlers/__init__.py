"""Bot handlers package exposing base, incident, runbook, and service routers."""

from src.bot.handlers.base import router as base_router
from src.bot.handlers.incident import router as incident_router
from src.bot.handlers.runbook import router as runbook_router
from src.bot.handlers.services import router as services_router

__all__ = ["base_router", "incident_router", "runbook_router", "services_router"]
