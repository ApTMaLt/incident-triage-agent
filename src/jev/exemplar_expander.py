"""Opt-in, bounded, sanitized Teacher-LLM exemplar cluster expansion (positives + sibling negative moat)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from src.core.config import settings
from src.core.sanitizer import sanitize_log
from src.jev.exemplar_memory import ExemplarMemory, normalize_runbook_source
from src.jev.exemplar_normalizer import normalize_for_exemplar

logger = logging.getLogger(__name__)

MAX_EXPANDED_POSITIVES = 4
MAX_EXPANDED_NEGATIVES = 3

GenerateFn = Callable[[str, str, str], str]
EmbedFn = Callable[[list[str]], list[list[float]]]


@dataclass(frozen=True)
class ExpansionResult:
    """Summary returned after expanding a verified incident exemplar."""

    enabled: bool
    added_positives: int
    added_negatives: int
    skipped_reason: str = ""


def _parse_expansion_json(raw_output: str) -> tuple[list[str], list[str]]:
    if not raw_output or not raw_output.strip():
        return [], []
    cleaned = raw_output.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(ln for ln in lines if not ln.strip().startswith("```")).strip()
    try:
        payload = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        return [], []
    if not isinstance(payload, dict):
        return [], []
    raw_pos = payload.get("positives")
    raw_neg = payload.get("sibling_negatives")
    positives = [str(x).strip() for x in raw_pos if isinstance(x, str) and str(x).strip()] if isinstance(raw_pos, list) else []
    negatives = [str(x).strip() for x in raw_neg if isinstance(x, str) and str(x).strip()] if isinstance(raw_neg, list) else []
    return positives[:MAX_EXPANDED_POSITIVES], negatives[:MAX_EXPANDED_NEGATIVES]


def expand_exemplar_cluster(
    exemplar_store: ExemplarMemory,
    *,
    cleaned_log: str,
    service: str,
    runbook_source: str,
    generate_fn: GenerateFn,
    embed_fn: EmbedFn,
    enabled: bool | None = None,
    normalize_entities: bool | None = None,
) -> ExpansionResult:
    """Expand one verified human approval into bounded, sanitized teacher_expanded positive/negative exemplars."""
    is_enabled = bool(getattr(settings, "jev_teacher_expansion_enabled", False)) if enabled is None else bool(enabled)
    if not is_enabled:
        return ExpansionResult(enabled=False, added_positives=0, added_negatives=0, skipped_reason="disabled")

    clean_rb = normalize_runbook_source(runbook_source)
    if not clean_rb:
        return ExpansionResult(enabled=True, added_positives=0, added_negatives=0, skipped_reason="missing_runbook_source")

    safe_log = sanitize_log(cleaned_log)
    safe_service = sanitize_log(service)
    try:
        raw_out = generate_fn(safe_log, safe_service, clean_rb)
    except (RuntimeError, ValueError, OSError, TypeError) as exc:
        logger.debug("Teacher exemplar expansion generation failed: %s", exc)
        return ExpansionResult(enabled=True, added_positives=0, added_negatives=0, skipped_reason="generation_error")

    raw_pos, raw_neg = _parse_expansion_json(raw_out)
    if not raw_pos and not raw_neg:
        return ExpansionResult(enabled=True, added_positives=0, added_negatives=0, skipped_reason="empty_or_malformed")

    use_norm = (
        bool(getattr(settings, "jev_exemplar_normalize_entities", True))
        if normalize_entities is None
        else bool(normalize_entities)
    )

    def _prep(items: list[str], cap: int) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for item in items:
            sanitized = sanitize_log(item)[:300].strip()
            if not sanitized:
                continue
            normalized = normalize_for_exemplar(sanitized) if use_norm else sanitized
            key = normalized.lower()
            if not normalized or key in seen:
                continue
            seen.add(key)
            out.append(normalized)
            if len(out) >= cap:
                break
        return out

    pos_texts = _prep(raw_pos, MAX_EXPANDED_POSITIVES)
    neg_texts = _prep(raw_neg, MAX_EXPANDED_NEGATIVES)
    all_texts = [*pos_texts, *neg_texts]
    if not all_texts:
        return ExpansionResult(enabled=True, added_positives=0, added_negatives=0, skipped_reason="all_filtered")

    try:
        embeddings: list[Any] = list(embed_fn(all_texts))
    except (RuntimeError, ValueError, OSError, TypeError) as exc:
        logger.debug("Teacher exemplar expansion embedding failed: %s", exc)
        return ExpansionResult(enabled=True, added_positives=0, added_negatives=0, skipped_reason="embedding_error")

    if len(embeddings) != len(all_texts):
        return ExpansionResult(enabled=True, added_positives=0, added_negatives=0, skipped_reason="embedding_count_mismatch")

    added_pos = 0
    added_neg = 0
    for idx, text in enumerate(pos_texts):
        rec = exemplar_store.add(
            embeddings[idx],
            runbook_source=clean_rb,
            label=1,
            service=safe_service,
            signature=text,
            source="teacher_expansion",
            origin="teacher_expanded",
        )
        if rec is not None:
            added_pos += 1

    offset = len(pos_texts)
    for idx, text in enumerate(neg_texts):
        rec = exemplar_store.add(
            embeddings[offset + idx],
            runbook_source=clean_rb,
            label=0,
            service=safe_service,
            signature=text,
            source="teacher_expansion",
            origin="teacher_expanded",
        )
        if rec is not None:
            added_neg += 1

    return ExpansionResult(enabled=True, added_positives=added_pos, added_negatives=added_neg)
