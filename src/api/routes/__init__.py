"""API routes package exposing health, incident, runbook, webhook, feedback, and UI routers."""

from src.api.routes.feedback import router as feedback_router
from src.api.routes.health import router as health_router
from src.api.routes.incident import router as incident_router
from src.api.routes.runbooks import router as runbooks_router
from src.api.routes.ui import router as ui_router
from src.api.routes.webhooks import router as webhooks_router

__all__ = ["feedback_router", "health_router", "incident_router", "runbooks_router", "ui_router", "webhooks_router"]
