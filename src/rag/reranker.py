"""Optional CPU ONNX cross-encoder reranker over top-K RRF candidates."""

import logging
from collections.abc import Callable
from typing import Any

from src.core.config import settings

logger = logging.getLogger(__name__)

ScorerFn = Callable[[str, list[str]], list[float]]


class RunbookReranker:
    """Reranks RRF candidates using fastembed TextCrossEncoder with safe RRF fallback."""

    def __init__(
        self,
        model_name: str | None = None,
        cache_dir: str | None = None,
        scorer_fn: ScorerFn | None = None,
    ) -> None:
        self._model_name = model_name or settings.reranker_model
        self._cache_dir = cache_dir if cache_dir is not None else str(settings.fastembed_cache_dir)
        self._scorer_fn = scorer_fn
        self._cross_encoder: Any = None
        self._load_failed = False

    def _get_scores(self, query: str, documents: list[str]) -> list[float]:
        if self._scorer_fn is not None:
            return list(self._scorer_fn(query, documents))
        if self._load_failed:
            raise RuntimeError("Cross-encoder previously failed to load")
        if self._cross_encoder is None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._cross_encoder = TextCrossEncoder(
                    model_name=self._model_name,
                    cache_dir=self._cache_dir,
                )
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                self._load_failed = True
                logger.warning("Failed to load cross-encoder '%s': %s", self._model_name, exc)
                raise
        return [float(score) for score in self._cross_encoder.rerank(query, documents)]

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        enabled: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Reorder candidate dicts by cross-encoder score when enabled; fall back to RRF order on error."""
        is_enabled = settings.reranker_enabled if enabled is None else enabled
        if not is_enabled or len(candidates) <= 1:
            return candidates

        documents = [
            f"{item.get('title') or ''} {item.get('matched_content') or item.get('runbook_content') or ''}".strip()[:1200]
            for item in candidates
        ]
        try:
            scores = self._get_scores(query, documents)
            if len(scores) != len(candidates):
                return candidates
            annotated: list[dict[str, Any]] = []
            for item, score in zip(candidates, scores, strict=True):
                updated = dict(item)
                updated["rerank_score"] = round(float(score), 6)
                annotated.append(updated)
            return sorted(annotated, key=lambda entry: entry["rerank_score"], reverse=True)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            logger.warning("Reranker fallback to RRF order: %s", exc)
            return candidates


runbook_reranker = RunbookReranker()
