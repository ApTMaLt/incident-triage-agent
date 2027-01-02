"""Operator feedback and SRE-Jev router status endpoints."""

import inspect
import logging
from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.agent.incident_fingerprint import extract_incident_fingerprint
from src.agent.tools.log_parser import extract_high_signal_query, strip_transport_wrappers
from src.api.dependencies import get_shared_vector_store, verify_api_key
from src.core.config import settings
from src.core.sanitizer import sanitize_log
from src.jev.arbiter import jev_arbiter
from src.jev.exemplar_memory import normalize_runbook_source
from src.jev.exemplar_normalizer import normalize_for_exemplar
from src.jev.trainer import append_feedback_jsonl, count_feedback_jsonl
from src.mining.runbook_synthesizer import runbook_synthesizer
from src.rag.vector_store import VectorStoreManager
from src.schemas.feedback import (
    ExemplarDeleteResponse,
    ExemplarItemDTO,
    ExemplarListResponse,
    FeedbackRequest,
    FeedbackResponse,
    JevStatusResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Incident Analysis"])

_HUMAN_SAMPLE_WEIGHT = 2.0


@router.get(
    "/api/v1/jev/status",
    response_model=JevStatusResponse,
    summary="Inspect SRE-Jev cascade router status and feedback count",
    dependencies=[Depends(verify_api_key)],
)
def get_jev_status() -> JevStatusResponse:
    """Return active SRE-Jev model readiness and metadata."""
    model = jev_arbiter.active_model
    exemplar_store = jev_arbiter.exemplar_memory
    exemplar_count = len(exemplar_store) if exemplar_store is not None else 0
    return JevStatusResponse(
        enabled=settings.jev_enabled,
        loaded=model is not None,
        model_version=model.version if model is not None else "none",
        feedback_count=count_feedback_jsonl(settings.jev_feedback_path),
        confidence_threshold=settings.jev_confidence_threshold,
        exemplar_count=exemplar_count,
    )


@router.get(
    "/api/v1/jev/exemplars",
    response_model=ExemplarListResponse,
    summary="List stored ExemplarMemory entries without raw embedding vectors",
    dependencies=[Depends(verify_api_key)],
)
def list_exemplars(
    limit: int = Query(default=50, ge=1, le=200, description="Max exemplars to return"),
    offset: int = Query(default=0, ge=0, description="Pagination offset"),
    include_expired: bool = Query(default=False, description="Include TTL-expired exemplars"),
) -> ExemplarListResponse:
    """Return paginated sanitized metadata rows from ExemplarMemory."""
    exemplar_store = jev_arbiter.exemplar_memory
    if exemplar_store is None:
        return ExemplarListResponse(total=0, exemplars=[])
    total, rows = exemplar_store.list_records(limit=limit, offset=offset, include_expired=include_expired)
    return ExemplarListResponse(total=total, exemplars=[ExemplarItemDTO(**row) for row in rows])


@router.delete(
    "/api/v1/jev/exemplars/{exemplar_id}",
    response_model=ExemplarDeleteResponse,
    summary="Delete a single exemplar from ExemplarMemory",
    dependencies=[Depends(verify_api_key)],
)
def delete_exemplar(exemplar_id: str) -> ExemplarDeleteResponse:
    """Atomically remove an exemplar record by id so future lookups ignore it."""
    exemplar_store = jev_arbiter.exemplar_memory
    if exemplar_store is None or not exemplar_store.delete(exemplar_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Exemplar not found.")
    return ExemplarDeleteResponse(status="deleted", id=exemplar_id)


@router.post(
    "/api/v1/feedback",
    response_model=FeedbackResponse,
    summary="Record human-verified feedback and optionally synthesize a new runbook",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_api_key)],
)
def submit_incident_feedback(
    payload: FeedbackRequest,
    store: Annotated[VectorStoreManager, Depends(get_shared_vector_store)],
) -> FeedbackResponse:
    """Persist sanitized labeled feedback (sample_weight=2.0) and optionally synthesize a runbook."""
    safe_log = sanitize_log(payload.cleaned_log)
    safe_service = sanitize_log(payload.service_name)
    safe_signature = sanitize_log(payload.error_signature or payload.cleaned_log[:100])
    safe_root_cause = sanitize_log(payload.root_cause)
    safe_steps = [sanitize_log(step) for step in payload.remediation_steps]
    safe_commands = [sanitize_log(cmd) for cmd in payload.fix_commands]
    incident_fp = extract_incident_fingerprint(safe_log, service=safe_service)
    fingerprint_payload = incident_fp.to_dict()

    runbook_file: str | None = None
    if payload.helpful and payload.synthesize_runbook:
        synth_kwargs: dict[str, object] = {
            "service_name": safe_service,
            "error_signature": safe_signature,
            "root_cause": safe_root_cause,
            "remediation_steps": safe_steps,
            "fix_commands": safe_commands,
            "store": store,
        }
        try:
            synth_params = inspect.signature(runbook_synthesizer.synthesize_and_index).parameters
        except (TypeError, ValueError):
            synth_params = {}
        if "fingerprint" in synth_params:
            synth_kwargs["fingerprint"] = fingerprint_payload
        runbook_file = runbook_synthesizer.synthesize_and_index(**synth_kwargs)

    # Resolve and sanitize effective runbook before persisting so retrain_jev_3084.py sees confirmed runbooks.
    effective_runbook = normalize_runbook_source(
        runbook_file or (sanitize_log(payload.runbook_source) if payload.runbook_source else "")
    )
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cleaned_log": safe_log,
        "service_name": safe_service,
        "target_route": "FAST_PATH" if payload.helpful else "SLOW_PATH",
        "helpful": payload.helpful,
        "fix_commands": safe_commands,
        "runbook_file": runbook_file,
        "runbook_source": effective_runbook or None,
        "sample_weight": _HUMAN_SAMPLE_WEIGHT,
        "source": "human_feedback",
        "incident_fingerprint": fingerprint_payload,
    }
    append_feedback_jsonl(settings.jev_feedback_path, record)

    # Register instant 1-shot exemplar in memory (zero retraining wait, zero dilution).
    # Support both newly synthesized runbooks AND operator confirmations of existing runbooks.
    exemplar_store = jev_arbiter.exemplar_memory
    if settings.jev_exemplar_enabled and exemplar_store is not None and (effective_runbook or not payload.helpful):
        try:
            # Use the exact same preprocessing pipeline as orchestrator._try_fast_path to avoid train/serve skew.
            query_text = strip_transport_wrappers(extract_high_signal_query(safe_log)) or safe_log
            if settings.jev_exemplar_normalize_entities:
                query_text = normalize_for_exemplar(query_text) or query_text
            emb = store.generate_embeddings([query_text], is_query=True)[0]
            exemplar_store.add(
                emb,
                runbook_source=effective_runbook,
                label=1 if payload.helpful else 0,
                service=safe_service,
                signature=safe_signature,
                source="human_feedback",
                fingerprint=fingerprint_payload,
            )
        except (RuntimeError, ValueError, TypeError, OSError) as exc:
            logger.warning("Skipping exemplar memory registration: %s", exc)

    logger.info("Stored human feedback for service=%s helpful=%s", safe_service, payload.helpful)
    return FeedbackResponse(
        status="recorded",
        sample_weight=_HUMAN_SAMPLE_WEIGHT,
        runbook_file=runbook_file,
    )
