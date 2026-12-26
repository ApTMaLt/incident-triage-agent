"""Lightweight zero-build web Ops dashboard route (GET /ui)."""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["Health & Diagnostics"])

_UI_HTML_PATH = Path(__file__).resolve().parent.parent / "static" / "ui.html"


@router.get(
    "/ui",
    response_class=HTMLResponse,
    summary="Serve built-in SRE Ops Dashboard web UI",
)
def serve_ops_dashboard() -> HTMLResponse:
    """Serve zero-build HTML/JS Ops dashboard connected to REST API endpoints."""
    return HTMLResponse(content=_UI_HTML_PATH.read_text(encoding="utf-8"))
