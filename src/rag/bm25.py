"""Dependency-free Okapi BM25 lexical scorer supporting English and Russian tokens."""

import math
import re
from collections import Counter
from typing import Any


class BM25Scorer:
    """Computes Okapi BM25 lexical relevance scores with optional pre-fitted corpus index."""

    _TOKEN_RE = re.compile(r"\w{2,}", re.UNICODE)

    def __init__(self, bm25_k1: float = 1.5, bm25_b: float = 0.75):
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self._chunks: list[dict[str, Any]] = []
        self._term_counts: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._idf: dict[str, float] = {}
        self._avg_doc_len: float = 1.0

    @classmethod
    def tokenize(cls, text: str) -> list[str]:
        """Extract lowercase Unicode tokens of length >= 2."""
        return [token.lower() for token in cls._TOKEN_RE.findall(text)]

    def fit(self, chunks: list[dict[str, Any]]) -> None:
        """Pre-tokenize chunks and build inverse document frequency index."""
        self._chunks = list(chunks)
        self._term_counts = []
        self._doc_lengths = []
        doc_freqs: Counter[str] = Counter()

        for chunk in self._chunks:
            metadata = chunk.get("metadata") or {}
            combined = f"{metadata.get('error_type', '')} {metadata.get('title', '')} {chunk.get('document', '')}"
            tokens = self.tokenize(combined)
            counts = Counter(tokens)
            self._term_counts.append(counts)
            self._doc_lengths.append(len(tokens))
            for unique_tok in counts:
                doc_freqs[unique_tok] += 1

        total_docs = len(self._chunks)
        self._avg_doc_len = max((sum(self._doc_lengths) / total_docs) if total_docs else 1.0, 1.0)
        self._idf = {
            token: math.log(1.0 + (total_docs - freq + 0.5) / (freq + 0.5))
            for token, freq in doc_freqs.items()
        }

    def score(self, query: str) -> list[dict[str, Any]]:
        """Score pre-fitted chunks for query, returning entries with positive BM25 score."""
        query_tokens = self.tokenize(query)
        if not query_tokens or not self._chunks:
            return []

        scored: list[dict[str, Any]] = []
        for chunk, term_counts, doc_len in zip(
            self._chunks, self._term_counts, self._doc_lengths, strict=True
        ):
            total_score = 0.0
            for q_tok in query_tokens:
                freq = term_counts.get(q_tok, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(q_tok, 0.0)
                denom = freq + self.bm25_k1 * (1.0 - self.bm25_b + self.bm25_b * doc_len / self._avg_doc_len)
                total_score += idf * (freq * (self.bm25_k1 + 1.0)) / denom

            if total_score > 0.0:
                scored.append(
                    {
                        "id": chunk.get("id", ""),
                        "document": chunk.get("document", ""),
                        "metadata": chunk.get("metadata") or {},
                        "bm25_score": round(total_score, 4),
                    }
                )

        scored.sort(key=lambda entry: entry["bm25_score"], reverse=True)
        return scored

    def score_documents(self, query: str, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Fit on chunks and score query in a single call."""
        self.fit(chunks)
        return self.score(query)
