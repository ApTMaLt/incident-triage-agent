"""Optional Stage-1.5 single-pair CPU cross-encoder verifier for SRE-Jev gray-zone routing."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

_MAX_QUERY_CHARS = 600
_MAX_DOC_CHARS = 900


@dataclass(frozen=True)
class Stage15Verdict:
    """Result from a single-pair Stage-1.5 gray-zone cross-encoder verification."""

    verdict: str  # "FAST_PATH" | "SAFE_ABSTAIN" | "PASS_THROUGH"
    score: float
    latency_ms: float
    reason: str


class Stage15Verifier:
    """Single-pair (batch=1) bounded-timeout cross-encoder verifier wrapping RunbookReranker."""

    def __init__(self, reranker: Any | None = None) -> None:
        self._reranker = reranker
        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None

    def _get_executor(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sre_jev_s15")
            return self._executor

    def close(self) -> None:
        with self._lock:
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _build_doc_excerpt(top_match: dict[str, Any]) -> str:
        title = str(top_match.get("title") or "").strip()
        body = str(top_match.get("symptom_content") or top_match.get("matched_content") or top_match.get("runbook_content") or "").strip()
        merged = f"{title}\n{body}".strip() if title else body
        return merged[:_MAX_DOC_CHARS]

    def verify_pair(
        self,
        query: str,
        top_match: dict[str, Any],
        *,
        reranker: Any | None = None,
        fast_threshold: float = 0.85,
        abstain_threshold: float = 0.15,
        timeout_seconds: float = 0.8,
    ) -> Stage15Verdict | None:
        """Score a single (query, top-1 runbook) pair under hard SLA timeout; return None on error/timeout."""
        active_reranker = reranker if reranker is not None else self._reranker
        if active_reranker is None or not query or not top_match:
            return None
        doc = self._build_doc_excerpt(top_match)
        if not doc:
            return None
        q = query.strip()[:_MAX_QUERY_CHARS]
        started = time.perf_counter()

        def _run_score() -> float:
            scores = active_reranker._get_scores(q, [doc])
            if not scores:
                raise ValueError("Cross-encoder returned empty score list")
            return float(scores[0])

        try:
            future = self._get_executor().submit(_run_score)
            score = future.result(timeout=max(0.05, float(timeout_seconds)))
        except (FuturesTimeoutError, TimeoutError):
            logger.debug("Stage-1.5 verifier timed out after %.2fs; falling back", timeout_seconds)
            return None
        except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.debug("Stage-1.5 verifier failed (%s); falling back", exc)
            return None

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        if score >= float(fast_threshold):
            return Stage15Verdict(
                verdict="FAST_PATH",
                score=round(score, 4),
                latency_ms=latency_ms,
                reason="stage15_verified_match",
            )
        if score <= float(abstain_threshold):
            return Stage15Verdict(
                verdict="SAFE_ABSTAIN",
                score=round(score, 4),
                latency_ms=latency_ms,
                reason="stage15_rejected",
            )
        return Stage15Verdict(
            verdict="PASS_THROUGH",
            score=round(score, 4),
            latency_ms=latency_ms,
            reason="stage15_uncertain",
        )


stage15_verifier = Stage15Verifier()
