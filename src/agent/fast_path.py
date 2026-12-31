"""System-1 fast-path helper extracted from AgentOrchestrator (cold MLP + decoupled ExemplarMemory)."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.agent.context_builder import format_socket_badge
from src.agent.tools.log_parser import extract_high_signal_query, strip_transport_wrappers
from src.core.sanitizer import sanitize_log
from src.jev.arbiter import SREJevArbiter
from src.jev.features import (
    SCALAR_FEATURE_COUNT,
    V3_SCALAR_FEATURE_COUNT,
    V4_NO_EXEMPLAR_FEATURE_COUNT,
    V4_RERANK_FEATURE_COUNT,
    V4_SCALAR_FEATURE_COUNT,
    extract_retrieval_signals,
)
from src.schemas.incident import IncidentReport

logger = logging.getLogger(__name__)

_SCALAR_DIMS = frozenset(
    {
        SCALAR_FEATURE_COUNT,
        V3_SCALAR_FEATURE_COUNT,
        V4_NO_EXEMPLAR_FEATURE_COUNT,
        V4_SCALAR_FEATURE_COUNT,
        V4_RERANK_FEATURE_COUNT,
    }
)
_SHADOW_LOG_LOCK = threading.Lock()


def _record_shadow_decision(
    settings_obj: Any,
    *,
    sanitized_log: str,
    service: str | None,
    top_source: str,
    decision: Any,
    model_version: str | None,
) -> None:
    """Append a secret-sanitized SRE-Jev shadow decision record (best-effort, never breaks triage)."""
    try:
        log_path = Path(str(getattr(settings_obj, "jev_shadow_log_path", "")).strip())
        if not str(log_path):
            return
        safe_excerpt = sanitize_log(sanitized_log)[:400]
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "service": service or "",
            "top_source": top_source,
            "would_route": str(decision.route),
            "confidence": float(decision.confidence),
            "agreement_passed": bool(decision.agreement_passed),
            "reason": str(decision.reason),
            "model_version": model_version or "",
            "exemplar_hit": str(decision.reason) in {"exemplar_memory_match", "negative_exemplar_blocked"},
            "query_sha256": hashlib.sha256(safe_excerpt.encode("utf-8", errors="ignore")).hexdigest()[:16],
            "query_excerpt": safe_excerpt,
        }
        with _SHADOW_LOG_LOCK:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except (OSError, ValueError, TypeError) as exc:
        logger.debug("Shadow decision logging skipped: %s", exc)


def run_fast_path(
    arbiter: SREJevArbiter,
    sanitized_log: str,
    service: str | None,
    started_at: float,
    *,
    search_fn: Callable[..., dict[str, Any]],
    health_fn: Callable[[str], dict[str, Any]],
    reranker: Any,
    settings_obj: Any,
    telemetry_grounded: bool = False,
    env_context: dict[str, Any] | None = None,
    probe_facts: Any = None,
) -> tuple[IncidentReport | None, float, list[dict[str, Any]], str]:
    """Attempt System-1 SRE-Jev FAST_PATH routing before acquiring the GPU semaphore."""
    has_exemplars = (
        settings_obj.jev_exemplar_enabled
        and arbiter.exemplar_memory is not None
        and len(arbiter.exemplar_memory) > 0
    )
    active_model = arbiter.active_model
    if not settings_obj.jev_enabled or (active_model is None and not has_exemplars):
        return None, 0.0, [], "SLOW_PATH"
    try:
        retrieval_query = strip_transport_wrappers(extract_high_signal_query(sanitized_log))
        is_v4_model = active_model is not None and active_model.feature_dim >= V4_NO_EXEMPLAR_FEATURE_COUNT
        search_res = search_fn(
            query=retrieval_query,
            n_results=5 if is_v4_model else 2,
            preferred_service=service,
        )
        matches = list(search_res.get("matches") or [])
        if not matches:
            return None, 0.0, [], "SLOW_PATH"
        # Strictly decouple 1-shot ExemplarMemory kNN from the parametric model:
        # always feed cold (0, 0, 0) exemplar features to prevent train/serve skew.
        need_pair_emb = active_model is not None and bool(active_model.pair_mode)
        need_embedding = has_exemplars or need_pair_emb or (
            active_model is not None and active_model.feature_dim not in _SCALAR_DIMS
        )
        store = None
        if need_embedding:
            from src.agent.tools import get_vector_store

            store = get_vector_store()
            embedding = store.generate_embeddings([retrieval_query], is_query=True)[0]
        else:
            embedding = np.zeros(0, dtype=np.float32)
        top_source = str(matches[0].get("source_file") or "")
        doc_embedding: np.ndarray | None = None
        if need_pair_emb and store is not None and top_source and len(embedding) > 0:
            try:
                doc_embedding = store.get_best_embedding_for_source(top_source, embedding)
            except (RuntimeError, ValueError, OSError, KeyError, AttributeError) as doc_exc:
                logger.debug("Skipping live top-1 doc embedding lookup: %s", doc_exc)
        rerank_score = 0.0
        if active_model is not None and active_model.requires_reranker:
            top_doc = (
                f"{matches[0].get('title') or ''} "
                f"{matches[0].get('matched_content') or matches[0].get('runbook_content') or ''}"
            ).strip()[:400]
            if top_doc:
                try:
                    scores = reranker._get_scores(retrieval_query, [top_doc])
                    if scores:
                        rerank_score = float(scores[0])
                except (ImportError, OSError, RuntimeError, ValueError) as rr_exc:
                    logger.debug("Skipping live rerank_score feature: %s", rr_exc)
        signals = extract_retrieval_signals(
            retrieval_query,
            matches,
            detected_service=service,
            telemetry_grounded=telemetry_grounded,
            exemplar_pos_sim=0.0,
            exemplar_neg_sim=0.0,
            rerank_score=rerank_score,
        )
        route_kwargs: dict[str, Any] = {
            "top_source": top_source,
            "detected_service": service,
        }
        if doc_embedding is not None:
            route_kwargs["doc_embedding"] = doc_embedding
        decision = arbiter.route(embedding, signals, **route_kwargs)
        if bool(getattr(settings_obj, "jev_shadow_mode", False)):
            _record_shadow_decision(
                settings_obj,
                sanitized_log=sanitized_log,
                service=service,
                top_source=top_source,
                decision=decision,
                model_version=active_model.version if active_model is not None else None,
            )
            return None, decision.confidence, matches, "SLOW_PATH"
        if decision.route != "FAST_PATH":
            return None, decision.confidence, matches, decision.route
        target_service = service or str(matches[0].get("source_file", "unknown")).split("_")[0]
        health_badge = None
        if not telemetry_grounded:
            try:
                health_badge = format_socket_badge(health_fn(target_service))
            except (RuntimeError, ValueError, OSError):
                health_badge = None
        elapsed = time.perf_counter() - started_at
        report = arbiter.build_fast_path_report(
            service_name=target_service,
            error_signature=sanitized_log.splitlines()[0],
            top_match=matches[0],
            confidence=decision.confidence,
            processing_time_sec=elapsed,
            service_health=health_badge,
            raw_log=sanitized_log[:2000],
            env_context=env_context,
            probe_facts=probe_facts,
        )
        return report, decision.confidence, matches, "FAST_PATH"
    except (RuntimeError, ValueError, KeyError, OSError) as exc:
        logger.debug("SRE-Jev fast path skipped: %s", exc)
        return None, 0.0, [], "SLOW_PATH"
