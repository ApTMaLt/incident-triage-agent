"""Shared pytest fixtures for API client and isolated SQLite state store."""

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.dependencies import get_state_store
from src.api.main import app
from src.core.storage import SQLiteStateStore


@pytest.fixture()
def api_client() -> TestClient:
    """Return a TestClient bound to the FastAPI app without starting lifespan."""
    return TestClient(app)


@pytest.fixture()
def state_store(tmp_path: Path) -> Generator[SQLiteStateStore, None, None]:
    """Provide an isolated SQLiteStateStore wired into FastAPI dependencies."""
    store = SQLiteStateStore(db_path=tmp_path / "state.db")
    app.dependency_overrides[get_state_store] = lambda: store
    try:
        yield store
    finally:
        app.dependency_overrides.pop(get_state_store, None)
        store.close()
