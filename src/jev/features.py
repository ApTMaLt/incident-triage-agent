"""Feature extraction for SRE-Jev combining FastEmbed vectors with hybrid RRF/BM25 signals."""

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

EMBEDDING_DIM = 384
SCALAR_FEATURE_COUNT = 8
FEATURE_DIM = EMBEDDING_DIM + SCALAR_FEATURE_COUNT

_FATAL_RE = re.compile(r"\b(?:FATAL|CRITICAL|OOMKilled|PANIC|ENOSPC|deadlock|refused|exhausted)\b", re.IGNORECASE)
_EXC_RE = re.compile(r"\b[A-Za-z0-9_]+(?:Exception|Error|Timeout|Fault)\b")


@dataclass(frozen=True)
class RetrievalSignals:
    """Compact retrieval agreement metrics passed to the SRE-Jev dual-gate arbiter."""

    top1_rrf: float = 0.0
    top2_rrf: float = 0.0
    rrf_margin: float = 0.0
    top1_dense_sim: float = 0.0
    bm25_hit: float = 0.0
    service_match: float = 0.0
    has_fatal_keyword: float = 0.0
    has_exception_token: float = 0.0

    def as_list(self) -> list[float]:
        """Return scalar features in canonical order."""
        return [
            self.top1_rrf,
            self.top2_rrf,
            self.rrf_margin,
            self.top1_dense_sim,
            self.bm25_hit,
            self.service_match,
            self.has_fatal_keyword,
            self.has_exception_token,
        ]


def extract_retrieval_signals(
    raw_log: str,
    matches: list[dict[str, Any]],
    detected_service: str | None = None,
) -> RetrievalSignals:
    """Derive retrieval agreement and keyword features from hybrid RAG matches."""
    has_fatal = 1.0 if _FATAL_RE.search(raw_log) else 0.0
    has_exc = 1.0 if _EXC_RE.search(raw_log) else 0.0
    if not matches:
        return RetrievalSignals(has_fatal_keyword=has_fatal, has_exception_token=has_exc)

    top1 = matches[0]
    top2 = matches[1] if len(matches) > 1 else {}
    top1_rrf = float(top1.get("rrf_score") or 0.0)
    top2_rrf = float(top2.get("rrf_score") or 0.0)
    rrf_margin = max(0.0, top1_rrf - top2_rrf)

    raw_dist = top1.get("relevance_distance")
    top1_dense_sim = max(0.0, min(1.0, 1.0 - float(raw_dist))) if raw_dist is not None else 0.0
    bm25_hit = 1.0 if top1.get("bm25_rank") is not None else 0.0

    source_text = f"{top1.get('source_file', '')} {top1.get('title', '')}".lower()
    service_match = 1.0 if detected_service and detected_service.lower() in source_text else 0.0

    return RetrievalSignals(
        top1_rrf=top1_rrf,
        top2_rrf=top2_rrf,
        rrf_margin=rrf_margin,
        top1_dense_sim=top1_dense_sim,
        bm25_hit=bm25_hit,
        service_match=service_match,
        has_fatal_keyword=has_fatal,
        has_exception_token=has_exc,
    )


def build_feature_vector(
    embedding: list[float] | np.ndarray,
    signals: RetrievalSignals,
) -> np.ndarray:
    """Build fixed-size 392-dim float32 feature vector (embedding + scalar signals)."""
    vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if vec.size < EMBEDDING_DIM:
        padded = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        padded[: vec.size] = vec
        vec = padded
    elif vec.size > EMBEDDING_DIM:
        vec = vec[:EMBEDDING_DIM]
    scalars = np.asarray(signals.as_list(), dtype=np.float32)
    return np.concatenate([vec, scalars])
