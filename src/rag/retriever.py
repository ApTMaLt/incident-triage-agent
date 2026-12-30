"""Hybrid Dense + BM25 retriever using Reciprocal Rank Fusion (RRF) and remediation assembly."""

import logging
import re
from typing import Any

from src.core.config import settings
from src.core.enums import RetrievalStatus
from src.core.observability import log_stage_duration
from src.rag.bm25 import BM25Scorer
from src.rag.reranker import RunbookReranker, runbook_reranker
from src.rag.runbook_service import runbook_service
from src.rag.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)

# Technical Latin error codes/exceptions/HTTP statuses where BM25 adds real precision even inside RU tickets.
_TECH_CODE_RE = re.compile(
    r"\b(?:[A-Z]{2,}[A-Z0-9_]{2,}|[A-Za-z0-9_]+(?:Error|Exception|Timeout|Killed|Fault)|0x[0-9a-fA-F]+|[45]\d{2}|err(?:or)?\s+\d+)\b"
)


def _prefers_dense_ranking(query: str) -> bool:
    """Use dense cosine order for natural-language non-ASCII tickets lacking technical error tokens."""
    if not any(ord(ch) > 127 for ch in query):
        return False
    return _TECH_CODE_RE.search(query) is None


class RunbookRetriever:
    """Retrieves runbooks via Reciprocal Rank Fusion of dense cosine and BM25 lexical rankings."""

    def __init__(
        self,
        store: VectorStoreManager | None = None,
        cosine_threshold: float | None = None,
        rrf_k: int | None = None,
        bm25_scorer: BM25Scorer | None = None,
        reranker: RunbookReranker | None = None,
    ):
        self._store = store
        self.cosine_threshold = cosine_threshold
        self.rrf_k = rrf_k if rrf_k is not None else settings.rrf_k
        self.bm25 = bm25_scorer or BM25Scorer()
        self.reranker = reranker or runbook_reranker
        self._cached_store_version: int | None = None

    def _get_bm25_results(self, query: str, limit: int) -> list[dict[str, Any]]:
        """Return BM25 rankings using a version-invalidated in-memory corpus index."""
        current_version = getattr(self.store, "version", 0)
        if self._cached_store_version != current_version:
            all_chunks = self.store.get_all_chunks()
            self.bm25.fit(all_chunks)
            self._cached_store_version = current_version
        return self.bm25.score(query)[:limit]

    @property
    def store(self) -> VectorStoreManager:
        """Lazily initialize or return the configured VectorStoreManager."""
        if self._store is None:
            self._store = VectorStoreManager(
                db_path=settings.chroma_db_path,
                collection_name=settings.chroma_collection_name,
                model_name=settings.embedding_model,
                cache_dir=settings.fastembed_cache_dir,
            )
        return self._store

    def _attach_remediation(
        self,
        source_file: str,
        matched_content: str,
        section_title: str,
        is_remediation: bool,
    ) -> tuple[str, str, str]:
        """Attach companion remediation chunk(s) from the same runbook when match is non-remediation."""
        formatted_source = runbook_service.format_source(source_file, matched_content, section_title=section_title)
        if not source_file:
            return matched_content, formatted_source, matched_content if is_remediation else ""

        remediation_chunks = self.store.get_by_source(source_file, only_remediation=True)
        remediation_text = "\n\n".join(
            str(chunk["document"]) for chunk in (remediation_chunks or []) if chunk.get("document")
        )
        if is_remediation:
            # Always expose the complete remediation section (including execution templates)
            # even when the matched chunk itself is only one slice of a long remediation section.
            return matched_content, formatted_source, remediation_text or matched_content
        if not remediation_text or remediation_text in matched_content:
            return matched_content, formatted_source, ""

        combined = f"{matched_content}\n\n{remediation_text}"
        rem_section = str((remediation_chunks[0].get("metadata") or {}).get("section_title") or "Remediation")
        citation = f"{formatted_source} [+ {rem_section}]"
        return combined, citation, remediation_text

    def _fuse_rankings(
        self,
        dense_results: list[dict[str, Any]],
        bm25_results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Combine dense vector and BM25 rankings using Reciprocal Rank Fusion."""
        fused_by_id: dict[str, dict[str, Any]] = {}

        for rank_idx, item in enumerate(dense_results, start=1):
            dist = round(float(item["distance"]), 4)
            if self.cosine_threshold is not None and dist > self.cosine_threshold:
                continue
            chunk_id = str(item.get("id") or f"dense_{rank_idx}")
            fused_by_id[chunk_id] = {
                "id": chunk_id,
                "document": str(item.get("document") or ""),
                "metadata": item.get("metadata") or {},
                "relevance_distance": dist,
                "dense_rank": rank_idx,
                "bm25_rank": None,
                "rrf_score": 1.0 / (self.rrf_k + rank_idx),
            }

        for rank_idx, item in enumerate(bm25_results, start=1):
            chunk_id = str(item.get("id") or f"bm25_{rank_idx}")
            if self.cosine_threshold is not None and chunk_id not in fused_by_id:
                continue
            existing = fused_by_id.get(chunk_id)
            rrf_delta = 1.0 / (self.rrf_k + rank_idx)
            if existing is not None:
                existing["bm25_rank"] = rank_idx
                existing["rrf_score"] += rrf_delta
            else:
                fused_by_id[chunk_id] = {
                    "id": chunk_id,
                    "document": str(item.get("document") or ""),
                    "metadata": item.get("metadata") or {},
                    "relevance_distance": None,
                    "dense_rank": None,
                    "bm25_rank": rank_idx,
                    "rrf_score": rrf_delta,
                }

        return list(fused_by_id.values())

    def retrieve(
        self,
        query: str,
        n_results: int | None = None,
        preferred_service: str | None = None,
    ) -> dict[str, Any]:
        """Search vector store + BM25, fuse via RRF, deduplicate by source_file, and attach remediation."""
        top_k = n_results or settings.default_top_k
        fetch_k = max(top_k * 4, 10)
        try:
            with log_stage_duration(logger, "rag_retrieval"):
                dense_results = self.store.search(query=query, n_results=fetch_k)
                bm25_results = self._get_bm25_results(query, fetch_k) if self.cosine_threshold is None else []

            if not dense_results and not bm25_results:
                return {
                    "status": RetrievalStatus.NOT_FOUND.value,
                    "message": f"No matching runbooks found in knowledge base for query: '{query}'",
                    "matches": [],
                }

            fused = self._fuse_rankings(dense_results, bm25_results)
            best_by_source: dict[str, dict[str, Any]] = {}
            for entry in fused:
                metadata = entry["metadata"]
                source_file = str(metadata.get("source_file") or "")
                dedup_key = source_file or entry["id"]
                existing = best_by_source.get(dedup_key)
                if existing is None or entry["rrf_score"] > existing["rrf_score"]:
                    best_by_source[dedup_key] = {
                        "source_file": source_file,
                        "section_title": str(metadata.get("section_title") or ""),
                        "is_remediation": bool(metadata.get("is_remediation", False)),
                        "title": metadata.get("title"),
                        "error_type": str(metadata.get("error_type") or ""),
                        "relevance_distance": entry["relevance_distance"],
                        "dense_rank": entry["dense_rank"],
                        "bm25_rank": entry["bm25_rank"],
                        "rrf_score": round(entry["rrf_score"], 6),
                        "matched_content": entry["document"],
                    }

            rerank_pool = sorted(best_by_source.values(), key=lambda entry: entry["rrf_score"], reverse=True)[
                : max(top_k, settings.rerank_top_k)
            ]
            # Fill real cosine distance for BM25-only hits so SRE-Jev never sees a bogus dense_sim=0.0.
            missing_dist = [entry for entry in rerank_pool if entry.get("relevance_distance") is None and entry.get("matched_content")]
            if missing_dist and hasattr(self.store, "generate_embeddings"):
                try:
                    import numpy as np

                    q_embs = self.store.generate_embeddings([query], is_query=True)
                    doc_embs = self.store.generate_embeddings([str(entry["matched_content"])[:1000] for entry in missing_dist], is_query=False)
                    if q_embs and doc_embs and len(doc_embs) == len(missing_dist):
                        q_vec = np.asarray(q_embs[0], dtype=np.float32)
                        q_norm = float(np.linalg.norm(q_vec))
                        for entry, doc_emb in zip(missing_dist, doc_embs, strict=True):
                            d_vec = np.asarray(doc_emb, dtype=np.float32)
                            d_norm = float(np.linalg.norm(d_vec))
                            if q_norm > 1e-8 and d_norm > 1e-8:
                                cos_sim = float(np.dot(q_vec, d_vec) / (q_norm * d_norm))
                                entry["relevance_distance"] = round(max(0.0, min(2.0, 1.0 - cos_sim)), 4)
                except (RuntimeError, ValueError, TypeError, OSError) as exc:
                    logger.debug("Skipping BM25 cosine backfill: %s", exc)
            if _prefers_dense_ranking(query):
                svc_key = preferred_service.lower().strip() if (preferred_service and preferred_service.strip()) else ""
                rerank_pool = sorted(
                    rerank_pool,
                    key=lambda entry: (
                        (0 if svc_key in entry["source_file"].lower() else 1) if svc_key else 0,
                        float(entry["relevance_distance"] if entry.get("relevance_distance") is not None else 2.0),
                        -entry["rrf_score"],
                    ),
                )
            elif preferred_service and preferred_service.strip():
                svc_key = preferred_service.lower().strip()
                # Structural service-aware promotion (no magic numbers): prefer matching service within top-K RRF pool.
                rerank_pool = sorted(
                    rerank_pool,
                    key=lambda entry: (0 if svc_key in entry["source_file"].lower() else 1, -entry["rrf_score"]),
                )
            ranked = self.reranker.rerank(query, rerank_pool)[:top_k]
            matches: list[dict[str, Any]] = []
            for entry in ranked:
                combined_content, formatted_source, remediation_content = self._attach_remediation(
                    source_file=entry["source_file"],
                    matched_content=entry["matched_content"],
                    section_title=entry["section_title"],
                    is_remediation=entry["is_remediation"],
                )
                matches.append(
                    {
                        "source_file": entry["source_file"],
                        "section_title": entry["section_title"],
                        "formatted_source": formatted_source,
                        "title": entry["title"],
                        "error_type": entry["error_type"],
                        "relevance_distance": entry["relevance_distance"],
                        "dense_rank": entry["dense_rank"],
                        "bm25_rank": entry["bm25_rank"],
                        "rrf_score": entry["rrf_score"],
                        "rerank_score": entry.get("rerank_score"),
                        "runbook_content": combined_content,
                        "remediation_content": remediation_content,
                    }
                )

            if not matches:
                return {
                    "status": RetrievalStatus.NOT_FOUND.value,
                    "message": (
                        f"В базе знаний регламент для данного инцидента не найден "
                        f"(порог={self.cosine_threshold}). Запрос: '{query}'"
                    ),
                    "matches": [],
                }

            return {
                "status": RetrievalStatus.FOUND.value,
                "total_matches": len(matches),
                "matches": matches,
            }
        except (RuntimeError, ValueError, KeyError, OSError) as exc:
            logger.error("Retriever failed to query knowledge base: %s", exc)
            return {
                "status": RetrievalStatus.ERROR.value,
                "message": "Failed to query knowledge base.",
                "matches": [],
            }
