"""System-1 fast-path helper extracted from AgentOrchestrator (cold MLP + decoupled ExemplarMemory)."""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import random
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.agent.context_builder import format_socket_badge
from src.agent.incident_fingerprint import (
    IncidentFingerprint,
    apply_fingerprint_policy,
    compare_fingerprints,
    extract_incident_fingerprint,
    find_sibling_fingerprints,
    fingerprint_from_runbook_metadata,
)
from src.agent.tools.log_parser import extract_high_signal_query, strip_transport_wrappers
from src.agent.verification_probe import (
    VerificationProbeGate,
    apply_probe_policy,
    parse_runbook_metadata,
)
from src.core.metrics import metrics_registry
from src.core.sanitizer import sanitize_log
from src.jev.arbiter import RouteDecision, SREJevArbiter
from src.jev.exemplar_normalizer import normalize_for_exemplar
from src.jev.features import (
    SCALAR_FEATURE_COUNT,
    V3_SCALAR_FEATURE_COUNT,
    V4_NO_EXEMPLAR_FEATURE_COUNT,
    V4_RERANK_FEATURE_COUNT,
    V4_SCALAR_FEATURE_COUNT,
    extract_guard_and_aux_signals,
    extract_retrieval_signals,
)
from src.jev.stage15_verifier import stage15_verifier as default_stage15_verifier
from src.rag.runbook_service import runbook_service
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


def _load_runbook_metadata_content(source_file: str, fallback_content: str) -> str:
    """Load full runbook text for metadata parsing, falling back to retrieved content.

    Metadata blocks (``incident-fingerprint`` / ``verification-probe``) are appended
    to the end of a runbook and may live in a chunk that is not part of the
    retrieved ``runbook_content`` (matched section + remediation). Reading the
    runbook file by ``source_file`` keeps the gate independent of chunk layout.
    """
    if source_file:
        try:
            path = runbook_service.runbooks_dir / source_file
            if path.is_file():
                return path.read_text(encoding="utf-8")
        except OSError:
            pass
    return fallback_content


def _record_shadow_decision(
    settings_obj: Any,
    *,
    sanitized_log: str,
    service: str | None,
    top_source: str,
    decision: Any,
    model_version: str | None,
    audit_sample: bool = False,
    stage15_score: float | None = None,
    stage15_latency_ms: float | None = None,
) -> None:
    """Append a secret-sanitized SRE-Jev shadow/audit decision record (best-effort, never breaks triage)."""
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
            "agreement_passed": bool(getattr(decision, "agreement_passed", False)),
            "reason": str(getattr(decision, "reason", "")),
            "model_version": model_version or "",
            "exemplar_hit": str(getattr(decision, "reason", "")) in {"exemplar_memory_match", "negative_exemplar_blocked"},
            "audit_sample": bool(audit_sample),
            "query_sha256": hashlib.sha256(safe_excerpt.encode("utf-8", errors="ignore")).hexdigest()[:16],
            "query_excerpt": safe_excerpt,
        }
        if stage15_score is not None:
            record["stage15_score"] = float(stage15_score)
        if stage15_latency_ms is not None:
            record["stage15_latency_ms"] = float(stage15_latency_ms)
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
    cascade_upstream_detected: bool = False,
    l1_source_type: int = 0,
    s15_verifier: Any | None = None,
    telemetry: dict[str, Any] | None = None,
    incident_fingerprint: IncidentFingerprint | None = None,
    gate_info: dict[str, Any] | None = None,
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
        incident_fp = incident_fingerprint or extract_incident_fingerprint(
            sanitized_log,
            service=service,
            telemetry=telemetry,
            probe_facts=probe_facts,
        )
        if gate_info is not None:
            gate_info["incident_fingerprint"] = incident_fp.to_dict()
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
        # - Always embed raw `retrieval_query` for doc_embedding and the 3084d SRE-Jev router
        #   (prevents train/serve skew since parametric weights were trained without <PATH>/<ID>/<IP>).
        # - Compute entity-normalized `exemplar_embedding` strictly for ExemplarMemory lookup.
        need_pair_emb = active_model is not None and bool(active_model.pair_mode)
        need_embedding = has_exemplars or need_pair_emb or (
            active_model is not None and active_model.feature_dim not in _SCALAR_DIMS
        )
        store = None
        exemplar_embedding: np.ndarray | None = None
        if need_embedding:
            from src.agent.tools import get_vector_store

            store = get_vector_store()
            embedding = store.generate_embeddings([retrieval_query], is_query=True)[0]
            if has_exemplars and bool(getattr(settings_obj, "jev_exemplar_normalize_entities", False)):
                norm_query = normalize_for_exemplar(retrieval_query) or retrieval_query
                if norm_query != retrieval_query:
                    exemplar_embedding = store.generate_embeddings([norm_query], is_query=True)[0]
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
        drift_keys: list[str] = []
        if isinstance(probe_facts, dict):
            raw_drift = probe_facts.get("config_drift")
            if isinstance(raw_drift, dict):
                drift_keys = [str(k) for k in raw_drift]
        elif hasattr(probe_facts, "config_drift") and isinstance(probe_facts.config_drift, dict):
            drift_keys = [str(k) for k in probe_facts.config_drift]
        aux_signals = extract_guard_and_aux_signals(
            retrieval_query,
            matches,
            detected_service=service,
            bg_stats=getattr(active_model, "runbook_bg_stats", None) if active_model is not None else None,
            config_drift_keys=drift_keys or None,
            cascade_upstream_detected=cascade_upstream_detected,
            l1_source_type=l1_source_type,
        )
        route_kwargs: dict[str, Any] = {
            "top_source": top_source,
            "detected_service": service,
        }
        need_zcol_assist = (
            active_model is not None
            and getattr(active_model, "zcol_gate", None) is not None
            and bool(getattr(settings_obj, "jev_assist_enabled", False))
        )
        if (
            aux_signals.has_unmatched_config_drift >= 0.5
            or aux_signals.cascade_upstream_detected >= 0.5
            or need_zcol_assist
        ):
            route_kwargs["aux_signals"] = aux_signals
        if doc_embedding is not None:
            route_kwargs["doc_embedding"] = doc_embedding
        if exemplar_embedding is not None:
            route_kwargs["exemplar_embedding"] = exemplar_embedding
        try:
            route_params = inspect.signature(arbiter.route).parameters
        except (TypeError, ValueError):
            route_params = {}
        if "fingerprint" in route_params:
            route_kwargs["fingerprint"] = incident_fp.to_dict()
        decision = arbiter.route(embedding, signals, **route_kwargs)
        stage15_score: float | None = None
        stage15_latency_ms: float | None = None
        hard_blocked = (
            signals.service_mismatch >= 0.5
            or aux_signals.has_unmatched_config_drift >= 0.5
            or aux_signals.cascade_upstream_detected >= 0.5
        )
        active_tau_hi = (
            float(active_model.tau_hi)
            if active_model is not None and getattr(active_model, "tau_hi", None) is not None
            else float(getattr(settings_obj, "jev_confidence_threshold", 0.90))
        )
        s15_min_p = float(getattr(settings_obj, "jev_stage15_min_p", 0.30))
        if (
            bool(getattr(settings_obj, "jev_stage15_enabled", False))
            and not hard_blocked
            and decision.route in {"SLOW_PATH", "FAST_ASSIST"}
            and s15_min_p <= float(decision.confidence) < active_tau_hi
        ):
            verifier = s15_verifier if s15_verifier is not None else default_stage15_verifier
            # Never pass the English-only MS-MARCO reranker implicitly when no explicit verifier reranker is supplied.
            s15_res = verifier.verify_pair(
                retrieval_query,
                matches[0],
                fast_threshold=float(getattr(settings_obj, "jev_stage15_fast_threshold", 0.85)),
                abstain_threshold=float(getattr(settings_obj, "jev_stage15_abstain_threshold", 0.15)),
                timeout_seconds=float(getattr(settings_obj, "jev_stage15_timeout_seconds", 0.8)),
            )
            if s15_res is not None:
                stage15_score = s15_res.score
                stage15_latency_ms = s15_res.latency_ms
                if s15_res.verdict == "FAST_PATH":
                    decision = RouteDecision(
                        route="FAST_PATH",
                        confidence=decision.confidence,
                        reason=s15_res.reason,
                        agreement_passed=True,
                    )
                elif s15_res.verdict == "SAFE_ABSTAIN":
                    decision = RouteDecision(
                        route="SAFE_ABSTAIN",
                        confidence=decision.confidence,
                        reason=s15_res.reason,
                        agreement_passed=False,
                    )
        if bool(getattr(settings_obj, "jev_shadow_mode", False)):
            _record_shadow_decision(
                settings_obj,
                sanitized_log=sanitized_log,
                service=service,
                top_source=top_source,
                decision=decision,
                model_version=active_model.version if active_model is not None else None,
                stage15_score=stage15_score,
                stage15_latency_ms=stage15_latency_ms,
            )
            return None, decision.confidence, matches, "SLOW_PATH"
        if decision.route not in {"FAST_PATH", "FAST_ASSIST"}:
            return None, decision.confidence, matches, decision.route
        top_match = matches[0]
        target_service = service or str(top_match.get("source_file", "unknown")).split("_")[0]
        extra_steps: list[str] = []
        fp_status: str | None = None
        probe_status: str | None = None
        probe_reason: str | None = None
        if decision.route == "FAST_PATH":
            candidate_content = str(
                top_match.get("runbook_content")
                or top_match.get("matched_content")
                or ""
            )
            metadata_content = _load_runbook_metadata_content(top_source, candidate_content)
            metadata = parse_runbook_metadata(metadata_content)
            candidate_fp = fingerprint_from_runbook_metadata(
                metadata.fingerprint,
                metadata_content,
                source_file=top_source,
                title=str(top_match.get("title") or ""),
            )
            other_fingerprints: list[IncidentFingerprint] = []
            seen_sources = {top_source}
            for other_match in matches[1:]:
                other_source = str(other_match.get("source_file") or "")
                if not other_source or other_source in seen_sources:
                    continue
                seen_sources.add(other_source)
                other_content = str(
                    other_match.get("runbook_content")
                    or other_match.get("matched_content")
                    or ""
                )
                if not other_content:
                    continue
                other_metadata_content = _load_runbook_metadata_content(other_source, other_content)
                other_metadata = parse_runbook_metadata(other_metadata_content)
                other_fingerprints.append(
                    fingerprint_from_runbook_metadata(
                        other_metadata.fingerprint,
                        other_metadata_content,
                        source_file=other_source,
                        title=str(other_match.get("title") or ""),
                    )
                )
            sibling_fps = find_sibling_fingerprints(candidate_fp, other_fingerprints)
            comparison = compare_fingerprints(
                incident_fp,
                candidate_fp,
                sibling_fingerprints=sibling_fps,
            )
            fp_allowed, fp_status, fp_reason = apply_fingerprint_policy(
                comparison,
                settings_obj.jev_fingerprint_policy,
            )
            if metadata.errors and any("incident-fingerprint" in err for err in metadata.errors):
                fp_allowed = False
                fp_status = "invalid"
                fp_reason = "; ".join(err for err in metadata.errors if "incident-fingerprint" in err)
            metrics_registry.record_fingerprint_status(fp_status)
            if gate_info is not None:
                gate_info["fingerprint_status"] = fp_status
                gate_info["fingerprint_reason"] = fp_reason
            if not fp_allowed:
                norm_fp_policy = (settings_obj.jev_fingerprint_policy or "incomplete_to_assist").strip().lower()
                if norm_fp_policy == "incomplete_to_assist" and fp_status == "incomplete":
                    decision = RouteDecision(
                        route="FAST_ASSIST",
                        confidence=decision.confidence,
                        reason=f"fingerprint_incomplete_assist:{fp_reason}",
                        agreement_passed=decision.agreement_passed,
                    )
                    if gate_info is not None:
                        gate_info["downgraded_from"] = "FAST_PATH"
                        gate_info["downgraded_reason"] = fp_reason
                    logger.info(
                        "SRE-Jev FAST_PATH downgraded to FAST_ASSIST (incomplete fingerprint): %s",
                        fp_reason,
                    )
                else:
                    blocked = f"fingerprint gate blocked FAST_PATH ({fp_status}): {fp_reason}"
                    if gate_info is not None:
                        gate_info["blocked_reason"] = blocked
                    logger.info("SRE-Jev fast path blocked: %s", blocked)
                    return None, decision.confidence, matches, "SAFE_ABSTAIN"

            extra_steps = [f"Fingerprint gate: {fp_status} ({fp_reason})"]
            if decision.route == "FAST_PATH":
                probe_gate = VerificationProbeGate()
                probe_result = probe_gate.evaluate(
                    metadata.verification_probe,
                    facts=probe_facts,
                    probe_declared=metadata.probe_declared,
                    metadata_errors=metadata.errors,
                )
                probe_allowed, probe_status, probe_reason = apply_probe_policy(
                    probe_result,
                    policy=settings_obj.jev_probe_policy,
                    missing_policy=settings_obj.jev_probe_missing_policy,
                )
                metrics_registry.record_probe_status(probe_status)
                if gate_info is not None:
                    gate_info["probe_status"] = probe_status
                    gate_info["probe_reason"] = probe_reason
                if not probe_allowed:
                    blocked = f"verification probe blocked FAST_PATH ({probe_status}): {probe_reason}"
                    if gate_info is not None:
                        gate_info["blocked_reason"] = blocked
                    logger.info("SRE-Jev fast path blocked: %s", blocked)
                    # A contradicted/invalid probe rejects the hypothesis (hard abstain).
                    # Unavailable/timeout/error/not_declared probes leave the candidate
                    # unconfirmed: degrade to the normal slow path instead of discarding it.
                    if probe_status in {"contradicted", "invalid"}:
                        return None, decision.confidence, matches, "SAFE_ABSTAIN"
                    return None, decision.confidence, matches, "SLOW_PATH"

                extra_steps.append(f"Verification probe: {probe_status} ({probe_reason})")
                audit_rate = float(getattr(settings_obj, "jev_audit_sample_rate", 0.0) or 0.0)
                if audit_rate > 0.0 and random.random() < audit_rate:
                    _record_shadow_decision(
                        settings_obj,
                        sanitized_log=sanitized_log,
                        service=service,
                        top_source=top_source,
                        decision=decision,
                        model_version=active_model.version if active_model is not None else None,
                        audit_sample=True,
                        stage15_score=stage15_score,
                        stage15_latency_ms=stage15_latency_ms,
                    )
        health_badge = None
        if not telemetry_grounded:
            try:
                health_badge = format_socket_badge(health_fn(target_service))
            except (RuntimeError, ValueError, OSError):
                health_badge = None
        elapsed = time.perf_counter() - started_at
        if decision.route == "FAST_ASSIST":
            report = arbiter.build_fast_assist_report(
                service_name=target_service,
                error_signature=sanitized_log.splitlines()[0],
                top_match=top_match,
                confidence=decision.confidence,
                processing_time_sec=elapsed,
                service_health=health_badge,
                raw_log=sanitized_log[:2000],
                env_context=env_context,
                probe_facts=probe_facts,
                incident_fingerprint=incident_fp.to_dict() if incident_fp is not None else None,
                fingerprint_status=fp_status,
                extra_steps=extra_steps or None,
            )
            return report, decision.confidence, matches, "FAST_ASSIST"
        report = arbiter.build_fast_path_report(
            service_name=target_service,
            error_signature=sanitized_log.splitlines()[0],
            top_match=top_match,
            confidence=decision.confidence,
            processing_time_sec=elapsed,
            service_health=health_badge,
            raw_log=sanitized_log[:2000],
            env_context=env_context,
            probe_facts=probe_facts,
            incident_fingerprint=incident_fp.to_dict(),
            fingerprint_status=fp_status,
            probe_status=probe_status,
            probe_reason=probe_reason,
            extra_steps=extra_steps,
        )
        return report, decision.confidence, matches, "FAST_PATH"
    except (RuntimeError, ValueError, KeyError, OSError) as exc:
        logger.debug("SRE-Jev fast path skipped: %s", exc)
        return None, 0.0, [], "SLOW_PATH"
