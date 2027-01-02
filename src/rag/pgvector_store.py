"""Opt-in multi-replica pgvector store (HNSW cosine index) — **experimental / WIP**.

Uses lazy ``import psycopg`` so local single-replica ChromaDB deployments require
ZERO PostgreSQL dependencies. Not yet wired into ``get_shared_vector_store()`` or
``RunbookRetriever`` (which still require ``VectorStoreManager`` / BM25 / embedder parity).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from src.core.config import settings

_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,62}$")


def build_pgvector_schema_sql(table_name: str, dim: int = 1024) -> str:
    """Return idempotent pgvector DDL with HNSW cosine index for validated identifier/dim."""
    if not _IDENT_RE.match(table_name):
        raise ValueError(f"Invalid SQL table identifier: {table_name!r}")
    vec_dim = int(dim)
    if vec_dim <= 0 or vec_dim > 4096:
        raise ValueError(f"Invalid embedding dim: {dim!r}")
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS {table_name} (
    id TEXT PRIMARY KEY,
    source_file TEXT NOT NULL,
    document TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    embedding vector({vec_dim}) NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_{table_name}_source ON {table_name} (source_file);
CREATE INDEX IF NOT EXISTS idx_{table_name}_hnsw ON {table_name}
    USING hnsw (embedding vector_cosine_ops);
"""


def _format_vector_literal(vec: np.ndarray | list[float]) -> str:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    return "[" + ",".join(f"{float(x):.6f}" for x in arr) + "]"


class PgVectorStore:
    """PostgreSQL + pgvector backend for shared multi-replica runbook search (opt-in)."""

    def __init__(
        self,
        dsn: str | None = None,
        table_name: str | None = None,
        embedding_dim: int = 1024,
        *,
        conn_factory: Any = None,
    ) -> None:
        self._dsn = (dsn if dsn is not None else settings.postgres_dsn).strip()
        self._table = (table_name or settings.pgvector_table).strip()
        self._dim = int(embedding_dim)
        self._ddl = build_pgvector_schema_sql(self._table, self._dim)
        if not self._dsn and conn_factory is None:
            raise ValueError("POSTGRES_DSN must be set to use PgVectorStore")
        self._conn_factory = conn_factory
        self._schema_ready = False

    def _connect(self) -> Any:
        if self._conn_factory is not None:
            return self._conn_factory()
        try:
            import psycopg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "pgvector backend requires 'psycopg[binary]'. Install with: pip install 'psycopg[binary]>=3.2'"
            ) from exc
        return psycopg.connect(self._dsn)

    def ensure_schema(self) -> None:
        """Create vector extension, table, and HNSW index idempotently."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(self._ddl)
            conn.commit()
        self._schema_ready = True

    def upsert_embeddings(
        self,
        ids: list[str],
        embeddings: list[list[float]] | np.ndarray,
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Insert or update runbook embeddings idempotently."""
        import json

        if not self._schema_ready:
            self.ensure_schema()
        with self._connect() as conn:
            with conn.cursor() as cur:
                for doc_id, emb, doc, meta in zip(ids, embeddings, documents, metadatas, strict=True):
                    source_file = str((meta or {}).get("source_file") or doc_id)
                    cur.execute(
                        f"""
                        INSERT INTO {self._table} (id, source_file, document, metadata, embedding)
                        VALUES (%s, %s, %s, %s::jsonb, %s::vector)
                        ON CONFLICT (id) DO UPDATE SET
                            source_file = EXCLUDED.source_file,
                            document = EXCLUDED.document,
                            metadata = EXCLUDED.metadata,
                            embedding = EXCLUDED.embedding
                        """,
                        (doc_id, source_file, doc, json.dumps(meta or {}, ensure_ascii=False), _format_vector_literal(emb)),
                    )
            conn.commit()

    def search_by_embedding(self, query_embedding: np.ndarray | list[float], n_results: int = 5) -> list[dict[str, Any]]:
        """Run cosine-distance HNSW nearest-neighbor search returning Chroma-compatible dicts."""
        if not self._schema_ready:
            self.ensure_schema()
        vec_lit = _format_vector_literal(query_embedding)
        limit = max(1, int(n_results))
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT id, document, metadata, (embedding <=> %s::vector) AS distance
                    FROM {self._table}
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (vec_lit, vec_lit, limit),
                )
                rows = cur.fetchall()
        return [
            {"id": str(r[0]), "document": str(r[1]), "metadata": r[2] or {}, "distance": float(r[3])}
            for r in rows
        ]
