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
    dependencies=[Depends(verify_api_key)],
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


@router.get(
    "/api/v1/runbooks/drafts",
    summary="List unverified draft runbooks awaiting human review",
    dependencies=[Depends(verify_api_key)],
)
def list_draft_runbooks() -> dict[str, Any]:
    """Return draft runbooks from data/runbooks_drafts/ with preview text for review before promote."""
    from pathlib import Path

    from src.core.config import settings

    drafts_dir = Path(settings.runbooks_drafts_dir)
    if not drafts_dir.exists():
        return {"total": 0, "drafts": []}
    drafts: list[dict[str, str]] = []
    for path in sorted(drafts_dir.glob("*.md")):
        content = path.read_text(encoding="utf-8", errors="ignore")
        drafts.append(
            {
                "filename": path.name,
                "preview": content[:800],
            }
        )
    return {"total": len(drafts), "drafts": drafts}


@router.post(
    "/api/v1/runbooks/drafts/{filename}/promote",
    response_model=RunbookCreateResponse,
    summary="Promote a reviewed draft runbook into data/runbooks/ and ChromaDB",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_api_key)],
)
def promote_draft_runbook(
    filename: str,
    store: Annotated[VectorStoreManager, Depends(get_shared_vector_store)],
) -> RunbookCreateResponse:
    """Validate draft filename (no traversal), index into live KB, and remove draft file."""
    from pathlib import Path

    from src.core.config import settings

    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".md"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid draft filename.")

    drafts_dir = Path(settings.runbooks_drafts_dir).resolve()
    draft_path = (drafts_dir / filename).resolve()
    if draft_path.parent != drafts_dir or not draft_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Draft runbook not found.")

    raw_content = draft_path.read_text(encoding="utf-8")
    cleaned_content = raw_content.replace("<!-- status: draft, verified: false -->\n", "", 1)
    title = filename.removesuffix(".md")
    for line in cleaned_content.splitlines():
        if line.startswith("# "):
            title = line.removeprefix("# ").replace("Title:", "").strip()
            break

    res = runbook_service.save_and_index(
        store=store,
        title=title,
        error_type=filename.removesuffix(".md"),
        content=cleaned_content,
    )
    sidecar_path = draft_path.with_suffix(".md.pending_exemplar.json")
    if sidecar_path.exists():
        import json

        from src.jev.arbiter import jev_arbiter

        try:
            pending = json.loads(sidecar_path.read_text(encoding="utf-8"))
            exemplar_store = jev_arbiter.exemplar_memory
            query_text = str(pending.get("query_text") or "").strip()
            if settings.jev_exemplar_enabled and exemplar_store is not None and query_text:
                emb = store.generate_embeddings([query_text], is_query=True)[0]
                exemplar_store.add(
                    emb,
                    runbook_source=filename,
                    label=1,
                    service=pending.get("service"),
                    signature=str(pending.get("signature") or ""),
                    source="draft_promote",
                    fingerprint=pending.get("fingerprint"),
                    operator_id=pending.get("operator_id"),
                    verified_for_fast_path=bool(pending.get("verified_for_fast_path", False)),
                )
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            logger.warning("Skipping pending exemplar registration on promote of %s: %s", filename, exc)
        finally:
            sidecar_path.unlink(missing_ok=True)
    draft_path.unlink(missing_ok=True)
    return RunbookCreateResponse(
        status=res["status"],
        id=res["id"],
        title=res["title"],
        total_runbooks=res["total_runbooks"],
    )
