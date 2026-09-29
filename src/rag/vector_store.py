"""Vector store module using ChromaDB and FastEmbed (BGE model running on CPU)."""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import chromadb
from fastembed import TextEmbedding


class VectorStoreManager:
    """Manages embeddings and ChromaDB vector collection for incident runbooks."""

    # FastEmbed uses BAAI/bge-small-en-v1.5 or BAAI/bge-base-en-v1.5
    DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"

    def __init__(
        self,
        db_path: str = "./data/chroma_db",
        collection_name: str = "incident_runbooks",
        model_name: str = "BAAI/bge-m3",
    ):
        self.db_path = db_path
        self.collection_name = collection_name
        self.requested_model = model_name

        # If BAAI/bge-m3 is requested, resolve to FastEmbed's supported BGE ONNX model
        if model_name in ["BAAI/bge-m3", "bge-m3"]:
            self.model_name = self.DEFAULT_FASTEMBED_MODEL
        else:
            self.model_name = model_name

        # Ensure directory exists
        Path(self.db_path).mkdir(parents=True, exist_ok=True)

        # Initialize ChromaDB persistent client
        self.client = chromadb.PersistentClient(path=self.db_path)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # FastEmbed runs strictly on CPU using ONNX Runtime
        self.embedder = TextEmbedding(
            model_name=self.model_name,
            providers=["CPUExecutionProvider"],
        )

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate vector embeddings for a list of text strings."""
        embeddings_generator = self.embedder.embed(texts)
        return [embedding.tolist() for embedding in embeddings_generator]

    def add_documents(
        self,
        ids: List[str],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
    ) -> None:
        """Embed and upsert documents into the ChromaDB collection."""
        embeddings = self.generate_embeddings(documents)
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def search(
        self,
        query: str,
        n_results: int = 3,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Query vector database for most semantically similar runbooks."""
        query_embedding = self.generate_embeddings([query])[0]

        query_params = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if filter_metadata:
            query_params["where"] = filter_metadata

        results = self.collection.query(**query_params)

        formatted_results = []
        if results and results.get("ids") and results["ids"][0]:
            count = len(results["ids"][0])
            for i in range(count):
                formatted_results.append({
                    "id": results["ids"][0][i],
                    "document": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else 0.0,
                })

        return formatted_results

    def count(self) -> int:
        """Return total number of documents in collection."""
        return self.collection.count()
