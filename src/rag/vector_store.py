"""Vector store module using ChromaDB and FastEmbed (or opt-in local ONNX encoder) on CPU."""

import logging
import threading
from pathlib import Path
from typing import Any, cast

import chromadb
import numpy as np
from fastembed import TextEmbedding

from src.core.config import settings

logger = logging.getLogger(__name__)


def _last_token_pool(last_hidden_states: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """Exact Qwen3-Embedding last-token pooling for left- or right-padded batches."""
    if attention_mask[:, -1].sum() == attention_mask.shape[0]:
        return last_hidden_states[:, -1]
    seq_lens = attention_mask.sum(axis=1) - 1
    return last_hidden_states[np.arange(last_hidden_states.shape[0]), seq_lens]


class _OnnxTextEmbedder:
    """Minimal CPU ONNX Runtime embedder matching export_lora_onnx_colab.py (no torch/transformers)."""

    def __init__(self, onnx_path: Path, max_len: int = 512) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if not onnx_path.is_file():
            raise FileNotFoundError(f"ONNX embedding model not found: {onnx_path}")
        tokenizer_path = onnx_path.parent / "tokenizer.json"
        if not tokenizer_path.is_file():
            raise FileNotFoundError(
                f"tokenizer.json not found next to {onnx_path}; copy tokenizer.json from the ONNX export folder"
            )
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=max_len)
        pad_id = self.tokenizer.token_to_id("<|endoftext|>")
        if pad_id is None:
            pad_id = self.tokenizer.token_to_id("[PAD]") or 0
        self.tokenizer.enable_padding(direction="left", pad_id=int(pad_id))
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def embed(self, texts: list[str], batch_size: int = 2) -> list[np.ndarray]:
        """Encode texts into L2-normalized float32 embeddings."""
        results: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encodings = self.tokenizer.encode_batch(batch)
            input_ids = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
            attention_mask = np.asarray([enc.attention_mask for enc in encodings], dtype=np.int64)
            feed: dict[str, np.ndarray] = {}
            if "input_ids" in self.input_names:
                feed["input_ids"] = input_ids
            if "attention_mask" in self.input_names:
                feed["attention_mask"] = attention_mask
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
            if "position_ids" in self.input_names:
                feed["position_ids"] = np.maximum(np.cumsum(attention_mask, axis=1) - 1, 0)
            hidden = self.session.run(None, feed)[0]
            pooled = _last_token_pool(np.asarray(hidden, dtype=np.float32), attention_mask)
            norms = np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-8)
            normed = pooled / norms
            results.extend(normed[idx].astype(np.float32) for idx in range(normed.shape[0]))
        return results


class VectorStoreManager:
    """Manages embeddings and a single persistent ChromaDB client for incident runbooks."""

    def __init__(
        self,
        db_path: str | None = None,
        collection_name: str | None = None,
        model_name: str | None = None,
        cache_dir: Path | str | None = None,
        onnx_path: str | Path | None = None,
    ):
        self.db_path = db_path or settings.chroma_db_path
        self.collection_name = collection_name or settings.chroma_collection_name
        self.model_name = model_name or settings.embedding_model
        raw_onnx = onnx_path if onnx_path is not None else settings.embedding_onnx_path.strip()
        self.onnx_path: Path | None = Path(raw_onnx) if str(raw_onnx).strip() else None
        self.cache_dir = Path(cache_dir or settings.fastembed_cache_dir)
        self._uses_e5_prefix = "e5" in self.model_name.lower()
        self._uses_qwen3_prefix = "qwen3-embedding" in self.model_name.lower() or (
            self.onnx_path is not None and "qwen3" in str(self.onnx_path).lower()
        )
        self._lock = threading.Lock()
        self._version: int = 0

        Path(self.db_path).mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.db_path)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )
        self.embedder: Any
        if self.onnx_path is not None:
            self.embedder = _OnnxTextEmbedder(self.onnx_path, max_len=settings.embedding_onnx_max_len)
        else:
            self.embedder = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self.cache_dir),
                providers=["CPUExecutionProvider"],
            )

    @property
    def version(self) -> int:
        """Monotonically increasing counter bumped on every collection mutation."""
        return self._version

    def _prepare_texts(self, texts: list[str], is_query: bool) -> list[str]:
        """Apply model-specific instruction prefixes (E5 or Qwen3-Embedding) while leaving docs raw for Qwen3."""
        if self._uses_e5_prefix:
            prefix = "query: " if is_query else "passage: "
            return [text if text.startswith(prefix) else f"{prefix}{text}" for text in texts]
        if self._uses_qwen3_prefix and is_query:
            prefix = (
                "Instruct: Given an incident error log or operator ticket, "
                "retrieve the matching SRE runbook.\nQuery: "
            )
            return [text if text.startswith("Instruct:") else f"{prefix}{text}" for text in texts]
        return texts

    def reset_collection(self) -> None:
        """Delete and recreate the ChromaDB collection to purge all documents."""
        with self._lock:
            try:
                self.client.delete_collection(self.collection_name)
            except (ValueError, KeyError, OSError, RuntimeError) as exc:
                logger.debug("Collection deletion skipped or non-existent: %s", exc)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name, metadata={"hnsw:space": "cosine"}
            )
            self._version += 1

    def generate_embeddings(
        self,
        texts: list[str],
        is_query: bool = False,
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Generate vector embeddings for a list of text strings."""
        prepared = self._prepare_texts(texts, is_query=is_query)
        if batch_size is not None and isinstance(self.embedder, _OnnxTextEmbedder):
            return [embedding.tolist() for embedding in self.embedder.embed(prepared, batch_size=batch_size)]
        return [embedding.tolist() for embedding in self.embedder.embed(prepared)]

    def add_documents(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        embeddings: list[list[float]] | None = None,
    ) -> None:
        """Embed (unless precomputed) and insert documents into the ChromaDB vector collection."""
        resolved_embeddings = (
            embeddings if embeddings is not None else self.generate_embeddings(documents, is_query=False)
        )
        with self._lock:
            self.collection.upsert(
                ids=ids,
                embeddings=cast(Any, resolved_embeddings),
                documents=documents,
                metadatas=metadatas,
            )
            self._version += 1

    def delete_by_source(self, source_file: str) -> None:
        """Remove all previously indexed chunks belonging to source_file."""
        with self._lock:
            self.collection.delete(where={"source_file": source_file})
            self._version += 1

    def replace_source_documents(
        self,
        source_file: str,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]] | None = None,
    ) -> None:
        """Compute embeddings (unless precomputed), then cleanly replace all chunks for source_file."""
        resolved_embeddings = (
            embeddings if embeddings is not None else self.generate_embeddings(documents, is_query=False)
        )
        with self._lock:
            self.collection.delete(where={"source_file": source_file})
            self.collection.upsert(
                ids=ids,
                embeddings=cast(Any, resolved_embeddings),
                documents=documents,
                metadatas=metadatas,
            )
            self._version += 1

    def get_by_source(self, source_file: str, only_remediation: bool = False) -> list[dict[str, Any]]:
        """Fetch stored chunks for a given source_file ordered by chunk_index."""
        where_filter: dict[str, Any] = {"source_file": source_file}
        if only_remediation:
            where_filter = {"$and": [{"source_file": source_file}, {"is_remediation": True}]}
        with self._lock:
            results = self.collection.get(where=where_filter, include=["documents", "metadatas"])
        ids = results.get("ids") or []
        docs = results.get("documents") or []
        metas = results.get("metadatas") or []
        items = [
            {"id": doc_id, "document": doc, "metadata": meta or {}}
            for doc_id, doc, meta in zip(ids, docs, metas, strict=False)
        ]
        items.sort(key=lambda entry: int(entry["metadata"].get("chunk_index", 0)))
        return items

    def get_best_embedding_for_source(
        self,
        source_file: str,
        query_embedding: np.ndarray | list[float],
    ) -> np.ndarray | None:
        """Return the normalized stored chunk embedding for source_file closest to query_embedding."""
        with self._lock:
            results = self.collection.get(where={"source_file": source_file}, include=["embeddings"])
        raw_embs = results.get("embeddings")
        if raw_embs is None or len(raw_embs) == 0:
            return None
        chunk_mat = np.asarray(raw_embs, dtype=np.float32)
        chunk_mat = chunk_mat / np.maximum(np.linalg.norm(chunk_mat, axis=1, keepdims=True), 1e-8)
        q_arr = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        q_norm = q_arr / max(float(np.linalg.norm(q_arr)), 1e-8)
        return chunk_mat[int(np.argmax(chunk_mat @ q_norm))]

    def get_all_chunks(self) -> list[dict[str, Any]]:
        """Return all stored chunks with metadata for lexical BM25 ranking."""
        with self._lock:
            results = self.collection.get(include=["documents", "metadatas"])
        ids = results.get("ids") or []
        docs = results.get("documents") or []
        metas = results.get("metadatas") or []
        return [
            {"id": doc_id, "document": doc, "metadata": meta or {}}
            for doc_id, doc, meta in zip(ids, docs, metas, strict=False)
        ]

    def search(self, query: str, n_results: int = 3) -> list[dict[str, Any]]:
        """Search ChromaDB collection for nearest neighbors to the query string."""
        query_embeddings = self.generate_embeddings([query], is_query=True)
        with self._lock:
            results = self.collection.query(
                query_embeddings=query_embeddings,
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
        docs_list = results.get("documents") if results else None
        if not docs_list:
            return []
        docs = docs_list[0]

        metas_list = results.get("metadatas")
        metas = metas_list[0] if metas_list else [{}] * len(docs)

        dists_list = results.get("distances")
        dists = dists_list[0] if dists_list else [0.0] * len(docs)

        ids_list = results.get("ids")
        doc_ids = ids_list[0] if ids_list else [""] * len(docs)

        return [
            {"id": doc_ids[idx], "document": docs[idx], "metadata": metas[idx], "distance": dists[idx]}
            for idx in range(len(docs))
        ]

    def count(self) -> int:
        """Return total count of chunks stored in the ChromaDB collection."""
        with self._lock:
            return self.collection.count()

    def count_unique_runbooks(self) -> int:
        """Return number of unique runbooks grouped by source_file metadata."""
        with self._lock:
            results = self.collection.get(include=["metadatas"])
        metas = results.get("metadatas") or []
        ids = results.get("ids") or []
        unique_keys = {
            str((meta or {}).get("source_file") or doc_id)
            for doc_id, meta in zip(ids, metas, strict=False)
        }
        return len(unique_keys)

    def list_documents(self, limit: int = 100) -> list[dict[str, Any]]:
        """Retrieve unique indexed runbook metadata deduplicated by source_file."""
        with self._lock:
            results = self.collection.get(include=["metadatas"])
        ids = results.get("ids") or []
        metas = results.get("metadatas") or []
        seen: set[str] = set()
        items: list[dict[str, Any]] = []
        for doc_id, meta in zip(ids, metas, strict=False):
            meta_dict = meta or {}
            source_file = str(meta_dict.get("source_file") or "")
            dedup_key = source_file or doc_id
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            error_type = str(meta_dict.get("error_type", ""))
            items.append(
                {
                    "id": f"runbook_{error_type}" if error_type else doc_id,
                    "title": str(meta_dict.get("title", doc_id)),
                    "error_type": error_type,
                    "source_file": source_file or None,
                }
            )
            if len(items) >= limit:
                break
        return items
