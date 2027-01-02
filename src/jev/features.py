"""Feature extraction for SRE-Jev combining FastEmbed vectors with hybrid RRF/BM25/service signals."""

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

EMBEDDING_DIM = 384
SCALAR_FEATURE_COUNT = 8
V3_SCALAR_FEATURE_COUNT = 11
V4_NO_EXEMPLAR_FEATURE_COUNT = 12
V4_SCALAR_FEATURE_COUNT = 15
V4_RERANK_FEATURE_COUNT = 16
FEATURE_DIM = EMBEDDING_DIM + SCALAR_FEATURE_COUNT

_FATAL_RE = re.compile(r"\b(?:FATAL|CRITICAL|OOMKilled|PANIC|ENOSPC|deadlock|refused|exhausted)\b", re.IGNORECASE)
_EXC_RE = re.compile(r"\b[A-Za-z0-9_]+(?:Exception|Error|Timeout|Fault)\b")
_EXACT_CODE_RE = re.compile(r"\b(?:[A-Z]{2,}[0-9]{2,}|[45][0-9]{2}|40P01|55P03|25P02|137|139|143|OOM|NOAUTH|ENOSPC)\b")
_QA_PHRASE_RE = re.compile(
    r"\b(?:how\s+(?:do|can|to|should)|what\s+is\s+the\s+difference|difference\s+between|best\s+practice|why\s+does|is\s+it\s+possible)\b",
    re.IGNORECASE,
)
_INCIDENT_CUE_RE = re.compile(
    r"(?:\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}|\b(?:FATAL|CRITICAL|ERROR|WARN|PANIC|TRACEBACK|EXIT\s+CODE)\b)",
    re.IGNORECASE,
)
_MIN_BG_SIGMA = 1e-3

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


GENERIC_APP_SERVICES = frozenset({"app", "api", "backend", "web", "frontend", "service", "server", "unknown", "none"})
_GENERIC_APP_SERVICES = GENERIC_APP_SERVICES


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
    # V4 semantic signals (appended for full backward compatibility with 8-dim and 11-dim models).
    top1_top2_dense_margin: float = 0.0
    exemplar_pos_sim: float = 0.0
    exemplar_neg_sim: float = 0.0
    exemplar_margin: float = 0.0
    rerank_score: float = 0.0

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

    def as_list_v4_no_exemplar(self) -> list[float]:
        """Return 12 features: V3 11 + distinct-source top1_top2_dense_margin (no exemplar features)."""
        return [*self.as_list_v3(), self.top1_top2_dense_margin]

    def as_list_v4(self) -> list[float]:
        """Return 15 semantic features: V3 11 + dense margin + out-of-fold exemplar similarities/margin."""
        return [
            *self.as_list_v3(),
            self.top1_top2_dense_margin,
            self.exemplar_pos_sim,
            self.exemplar_neg_sim,
            self.exemplar_margin,
        ]

    def as_list_v4_rerank(self) -> list[float]:
        """Return 16 semantic features: V4 15 + optional cross-encoder rerank_score."""
        return [*self.as_list_v4(), self.rerank_score]


def _dense_sim_from_match(match: dict[str, Any]) -> float:
    raw_dist = match.get("relevance_distance")
    if raw_dist is None:
        return 0.0
    return max(0.0, min(1.0, 1.0 - float(raw_dist)))


def extract_retrieval_signals(
    raw_log: str,
    matches: list[dict[str, Any]],
    detected_service: str | None = None,
    *,
    telemetry_grounded: bool = False,
    exemplar_pos_sim: float = 0.0,
    exemplar_neg_sim: float = 0.0,
    rerank_score: float = 0.0,
) -> RetrievalSignals:
    """Derive retrieval agreement, mismatch, dense-margin, exemplar, and keyword features."""
    has_fatal = 1.0 if _FATAL_RE.search(raw_log) else 0.0
    has_exc = 1.0 if _EXC_RE.search(raw_log) else 0.0
    tel_flag = 1.0 if telemetry_grounded else 0.0
    ex_pos = max(0.0, min(1.0, float(exemplar_pos_sim)))
    ex_neg = max(0.0, min(1.0, float(exemplar_neg_sim)))
    ex_margin = ex_pos - ex_neg
    if not matches:
        return RetrievalSignals(
            has_fatal_keyword=has_fatal,
            has_exception_token=has_exc,
            telemetry_grounded=tel_flag,
            exemplar_pos_sim=ex_pos,
            exemplar_neg_sim=ex_neg,
            exemplar_margin=ex_margin,
            rerank_score=float(rerank_score),
        )

    top1 = matches[0]
    top1_source = str(top1.get("source_file", ""))
    # Deduplicate by source_file so top2 margin always compares distinct runbooks, never sibling chunks.
    top2: dict[str, Any] = {}
    for cand in matches[1:]:
        if str(cand.get("source_file", "")) != top1_source:
            top2 = cand
            break

    top1_rrf = float(top1.get("rrf_score") or 0.0)
    top2_rrf = float(top2.get("rrf_score") or 0.0)
    rrf_margin = max(0.0, top1_rrf - top2_rrf)

    top1_dense_sim = _dense_sim_from_match(top1)
    top2_dense_sim = _dense_sim_from_match(top2) if top2 else 0.0
    dense_margin = max(0.0, top1_dense_sim - top2_dense_sim) if top2 else top1_dense_sim
    bm25_rank = top1.get("bm25_rank")
    bm25_hit = 1.0 if bm25_rank is not None else 0.0
    bm25_is_top1 = 1.0 if bm25_rank == 1 else 0.0

    source_text = f"{top1_source} {top1.get('title', '')}".lower()
    canon_det = _canonical_service(detected_service)
    rb_svc = _runbook_service_prefix(top1_source)

    if canon_det and (canon_det in source_text or (rb_svc is not None and canon_det == rb_svc)):
        service_match = 1.0
        service_mismatch = 0.0
    elif canon_det and canon_det not in _GENERIC_APP_SERVICES and rb_svc is not None and canon_det != rb_svc:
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
        top1_top2_dense_margin=dense_margin,
        exemplar_pos_sim=ex_pos,
        exemplar_neg_sim=ex_neg,
        exemplar_margin=ex_margin,
        rerank_score=float(rerank_score),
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


def build_pair_feature_vector(
    query_embedding: list[float] | np.ndarray,
    doc_embedding: list[float] | np.ndarray,
    signals: RetrievalSignals,
    pair_mode: str,
) -> np.ndarray:
    """Build v7 semantic pair-interaction vector from unit-normalized (q_emb, d_emb) + cold scalars."""
    q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
    d = np.asarray(doc_embedding, dtype=np.float32).reshape(-1)
    if q.size == 0 or q.size != d.size:
        raise ValueError(f"Pair embedding dim mismatch: query={q.size}, doc={d.size}")
    qn = q / max(float(np.linalg.norm(q)), 1e-8)
    dn = d / max(float(np.linalg.norm(d)), 1e-8)
    prod = qn * dn
    diff = np.abs(qn - dn)
    if pair_mode == "pair_no_rr":
        tail = np.asarray(signals.as_list_v4_no_exemplar(), dtype=np.float32)
        return np.concatenate([prod, diff, tail]).astype(np.float32)
    if pair_mode == "full_q_no_rr":
        tail = np.asarray(signals.as_list_v4_no_exemplar(), dtype=np.float32)
        return np.concatenate([qn, prod, diff, tail]).astype(np.float32)
    if pair_mode == "full_q_rr":
        tail = np.asarray([*signals.as_list_v4_no_exemplar(), float(signals.rerank_score)], dtype=np.float32)
        return np.concatenate([qn, prod, diff, tail]).astype(np.float32)
    raise ValueError(f"Unsupported pair_mode: {pair_mode}")


@dataclass(frozen=True)
class AuxRoutingSignals:
    """Additional deterministic CPU signals and hard safety guards (orthogonal to legacy feature vectors)."""

    z_row: float = 0.0
    z_col: float = 0.0
    signature_match: float = 0.0
    exact_error_code_match: float = 0.0
    qa_question_score: float = 0.0
    has_unmatched_config_drift: float = 0.0
    cascade_upstream_detected: float = 0.0
    l1_source_type: int = 0  # 0=none/text, 1=metrics_red, 2=traces, 3=multimodal


def compute_z_row(top1_sim: float, other_sims: list[float]) -> float:
    """Return z-score of top-1 dense similarity relative to rank-2..K candidates (0.0 on fallback)."""
    valid = [float(s) for s in other_sims if np.isfinite(float(s))]
    if len(valid) < 2:
        return 0.0
    arr = np.asarray(valid, dtype=np.float32)
    sigma = float(np.std(arr))
    if sigma < _MIN_BG_SIGMA:
        return 0.0
    return float((float(top1_sim) - float(np.mean(arr))) / sigma)


def compute_z_col(
    top1_sim: float,
    source_file: str,
    bg_stats: dict[str, list[float]] | None,
) -> float:
    """Return z-score of top-1 similarity relative to per-runbook negative background (mu, sigma)."""
    if not bg_stats or not source_file:
        return 0.0
    key = source_file.strip().split("/")[-1].split("\\")[-1]
    stats = bg_stats.get(key) or bg_stats.get(source_file) or bg_stats.get("__global__")
    if not stats or len(stats) < 2:
        return 0.0
    mu = float(stats[0])
    sigma = float(stats[1])
    if not np.isfinite(mu) or not np.isfinite(sigma) or sigma < _MIN_BG_SIGMA:
        return 0.0
    return float((float(top1_sim) - mu) / sigma)


def compute_qa_question_score(raw_log: str) -> float:
    """Heuristic score in [0.0, 1.0] distinguishing Q&A questions from real incident logs."""
    text = (raw_log or "").strip()
    if not text:
        return 0.0
    score = 0.0
    if "?" in text:
        score += 0.45
    if _QA_PHRASE_RE.search(text):
        score += 0.45
    if _INCIDENT_CUE_RE.search(text):
        score -= 0.50
    if _EXACT_CODE_RE.search(text):
        score -= 0.15
    return round(max(0.0, min(1.0, score)), 4)


def extract_guard_and_aux_signals(
    raw_log: str,
    matches: list[dict[str, Any]],
    *,
    detected_service: str | None = None,
    bg_stats: dict[str, list[float]] | None = None,
    config_drift_keys: list[str] | set[str] | None = None,
    cascade_upstream_detected: bool = False,
    l1_source_type: int = 0,
) -> AuxRoutingSignals:
    """Extract z_row/z_col, signature/error-code/Q&A features, and hard drift/cascade guard flags."""
    qa_score = compute_qa_question_score(raw_log)
    cascade_flag = 1.0 if cascade_upstream_detected else 0.0
    if not matches:
        return AuxRoutingSignals(
            qa_question_score=qa_score,
            cascade_upstream_detected=cascade_flag,
            l1_source_type=int(l1_source_type),
        )

    top1 = matches[0]
    top1_source = str(top1.get("source_file") or "")
    top1_sim = _dense_sim_from_match(top1)
    other_sims = [_dense_sim_from_match(m) for m in matches[1:] if str(m.get("source_file") or "") != top1_source]
    z_row = compute_z_row(top1_sim, other_sims)
    z_col = compute_z_col(top1_sim, top1_source, bg_stats)

    runbook_text = str(top1.get("runbook_content") or top1.get("matched_content") or "")
    q_codes = set(_EXACT_CODE_RE.findall(raw_log or ""))
    rb_codes = set(_EXACT_CODE_RE.findall(f"{top1_source} {runbook_text}"))
    exact_code = 1.0 if (q_codes and rb_codes and (q_codes & rb_codes)) else 0.0

    sig_match = 0.0
    drift_list = [str(k).strip().lower() for k in (config_drift_keys or ()) if k and str(k).strip()]
    unmatched_drift = 0.0
    if runbook_text:
        from src.agent.signature_matcher import match_distinctive_signature

        hit = match_distinctive_signature(
            raw_log,
            runbook_text,
            service=detected_service,
            config_drift_keys=drift_list or None,
        )
        sig_match = 1.0 if hit else 0.0
        if drift_list:
            rb_low = runbook_text.lower()
            matched_any_drift = any(
                k in rb_low or (len(k) >= 6 and k.replace("_", " ") in rb_low)
                for k in drift_list
            )
            if not matched_any_drift:
                unmatched_drift = 1.0
    elif drift_list:
        unmatched_drift = 1.0

    return AuxRoutingSignals(
        z_row=round(z_row, 4),
        z_col=round(z_col, 4),
        signature_match=sig_match,
        exact_error_code_match=exact_code,
        qa_question_score=qa_score,
        has_unmatched_config_drift=unmatched_drift,
        cascade_upstream_detected=cascade_flag,
        l1_source_type=int(l1_source_type),
    )
