"""Feature extraction for SRE-Jev combining FastEmbed vectors with hybrid RRF/BM25/service signals."""

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

EMBEDDING_DIM = 384
SCALAR_FEATURE_COUNT = 8
V3_SCALAR_FEATURE_COUNT = 11
FEATURE_DIM = EMBEDDING_DIM + SCALAR_FEATURE_COUNT

_FATAL_RE = re.compile(r"\b(?:FATAL|CRITICAL|OOMKilled|PANIC|ENOSPC|deadlock|refused|exhausted)\b", re.IGNORECASE)
_EXC_RE = re.compile(r"\b[A-Za-z0-9_]+(?:Exception|Error|Timeout|Fault)\b")

_SERVICE_ALIASES: dict[str, tuple[str, ...]] = {
    "postgresql": ("postgresql", "postgres", "psql"),
    "redis": ("redis",),
    "nginx": ("nginx",),
    "kafka": ("kafka",),
    "kubernetes": ("kubernetes", "kubectl", "k8s"),
    "docker": ("docker",),
    "elasticsearch": ("elasticsearch", "elastic"),
    "clickhouse": ("clickhouse",),
    "mongodb": ("mongodb", "mongo"),
    "rabbitmq": ("rabbitmq",),
    "mysql": ("mysql",),
    "keycloak": ("keycloak",),
    "vault": ("vault",),
    "etcd": ("etcd",),
    "consul": ("consul",),
    "zookeeper": ("zookeeper",),
}


def _canonical_service(name: str | None) -> str | None:
    if not name or not name.strip():
        return None
    low = name.strip().lower()
    for canon, aliases in _SERVICE_ALIASES.items():
        if low in aliases:
            return canon
    return low


def _runbook_service_prefix(source_file: str) -> str | None:
    stem = source_file.strip().lower()
    if not stem or "_" not in stem:
        return None
    prefix = stem.split("_", 1)[0]
    return _canonical_service(prefix)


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
    # V3 orthogonal signals (appended for full backward compatibility with 8-dim models).
    service_mismatch: float = 0.0
    bm25_is_top1: float = 0.0
    telemetry_grounded: float = 0.0

    def as_list(self) -> list[float]:
        """Return legacy 8 scalar features in canonical order."""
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

    def as_list_v3(self) -> list[float]:
        """Return all 11 orthogonal scalar features (legacy 8 + mismatch/bm25_top1/telemetry)."""
        return [
            *self.as_list(),
            self.service_mismatch,
            self.bm25_is_top1,
            self.telemetry_grounded,
        ]


def extract_retrieval_signals(
    raw_log: str,
    matches: list[dict[str, Any]],
    detected_service: str | None = None,
    *,
    telemetry_grounded: bool = False,
) -> RetrievalSignals:
    """Derive retrieval agreement, mismatch, and keyword features from hybrid RAG matches."""
    has_fatal = 1.0 if _FATAL_RE.search(raw_log) else 0.0
    has_exc = 1.0 if _EXC_RE.search(raw_log) else 0.0
    tel_flag = 1.0 if telemetry_grounded else 0.0
    if not matches:
        return RetrievalSignals(
            has_fatal_keyword=has_fatal,
            has_exception_token=has_exc,
            telemetry_grounded=tel_flag,
        )

    top1 = matches[0]
    top2 = matches[1] if len(matches) > 1 else {}
    top1_rrf = float(top1.get("rrf_score") or 0.0)
    top2_rrf = float(top2.get("rrf_score") or 0.0)
    rrf_margin = max(0.0, top1_rrf - top2_rrf)

    raw_dist = top1.get("relevance_distance")
    top1_dense_sim = max(0.0, min(1.0, 1.0 - float(raw_dist))) if raw_dist is not None else 0.0
    bm25_rank = top1.get("bm25_rank")
    bm25_hit = 1.0 if bm25_rank is not None else 0.0
    bm25_is_top1 = 1.0 if bm25_rank == 1 else 0.0

    source_file = str(top1.get("source_file", ""))
    source_text = f"{source_file} {top1.get('title', '')}".lower()
    canon_det = _canonical_service(detected_service)
    rb_svc = _runbook_service_prefix(source_file)

    if canon_det and (canon_det in source_text or (rb_svc is not None and canon_det == rb_svc)):
        service_match = 1.0
        service_mismatch = 0.0
    elif canon_det and rb_svc is not None and canon_det != rb_svc:
        service_match = 0.0
        service_mismatch = 1.0
    else:
        service_match = 0.0
        service_mismatch = 0.0

    return RetrievalSignals(
        top1_rrf=top1_rrf,
        top2_rrf=top2_rrf,
        rrf_margin=rrf_margin,
        top1_dense_sim=top1_dense_sim,
        bm25_hit=bm25_hit,
        service_match=service_match,
        has_fatal_keyword=has_fatal,
        has_exception_token=has_exc,
        service_mismatch=service_mismatch,
        bm25_is_top1=bm25_is_top1,
        telemetry_grounded=tel_flag,
    )


def build_feature_vector(
    embedding: list[float] | np.ndarray,
    signals: RetrievalSignals,
) -> np.ndarray:
    """Build fixed-size 392-dim float32 feature vector (embedding + legacy 8 scalar signals)."""
    vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if vec.size < EMBEDDING_DIM:
        padded = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        padded[: vec.size] = vec
        vec = padded
    elif vec.size > EMBEDDING_DIM:
        vec = vec[:EMBEDDING_DIM]
    scalars = np.asarray(signals.as_list(), dtype=np.float32)
    return np.concatenate([vec, scalars])
