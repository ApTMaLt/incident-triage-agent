"""Runbook management and indexing endpoints."""

import logging
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.dependencies import get_shared_vector_store, verify_api_key
from src.rag.runbook_service import runbook_service
from src.rag.vector_store import VectorStoreManager
from src.schemas.errors import ErrorResponse
from src.schemas.runbook import (
    RunbookCreateRequest,
    RunbookCreateResponse,
    RunbookItemDTO,
    RunbookListResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Runbooks"])


@router.get(
    "/api/v1/runbooks",
    response_model=RunbookListResponse,
    summary="List indexed runbooks in knowledge base",
    status_code=status.HTTP_200_OK,
)
def list_runbooks(
    store: Annotated[VectorStoreManager, Depends(get_shared_vector_store)],
    limit: int = Query(default=50, ge=1, le=200, description="Max runbooks to retrieve"),
) -> RunbookListResponse:
    """Retrieve metadata for all incident runbooks indexed in the ChromaDB vector collection."""
    try:
        raw_items = store.list_documents(limit=limit)
        items = [RunbookItemDTO(**item) for item in raw_items]
        return RunbookListResponse(total=store.count_unique_runbooks(), runbooks=items)
    except (RuntimeError, ValueError, KeyError) as exc:
        logger.exception("Failed to fetch runbooks: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve runbooks.",
        ) from exc


@router.post(
    "/api/v1/runbooks",
    response_model=RunbookCreateResponse,
    summary="Add new runbook to knowledge base on the fly",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_api_key)],
    responses=cast(
        dict[int | str, dict[str, Any]],
        {
            status.HTTP_401_UNAUTHORIZED: {
                "model": ErrorResponse,
                "description": "Missing or invalid X-API-Key header when API_KEY is configured",
            },
            status.HTTP_500_INTERNAL_SERVER_ERROR: {
                "model": ErrorResponse,
                "description": "Failed to persist document into ChromaDB",
            },
        },
    ),
)
@router.post(
    "/upload",
    response_model=RunbookCreateResponse,
    summary="Upload and index runbook alias",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_api_key)],
    include_in_schema=False,
)
def create_new_runbook(
    payload: RunbookCreateRequest,
    store: Annotated[VectorStoreManager, Depends(get_shared_vector_store)],
) -> RunbookCreateResponse:
    """Persist a new incident runbook to data/runbooks/ and embed it in ChromaDB."""
    try:
        res = runbook_service.save_and_index(
            store=store,
            title=payload.title,
            error_type=payload.error_type,
            content=payload.content,
        )
        return RunbookCreateResponse(
            status=res["status"],
            id=res["id"],
            title=res["title"],
            total_runbooks=res["total_runbooks"],
        )
    except (RuntimeError, ValueError, KeyError, OSError) as exc:
        logger.exception("Failed to insert runbook: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save and index runbook.",
        ) from exc
