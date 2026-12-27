"""Knowledge base search tool backed by RunbookRetriever."""

from typing import Any

from src.rag.retriever import RunbookRetriever
from src.rag.vector_store import VectorStoreManager


class KnowledgeSearchTool:
    """Lazy-initialized agent tool wrapping RunbookRetriever and VectorStoreManager."""

    def __init__(self, retriever: RunbookRetriever | None = None):
        self._retriever = retriever

    def get_retriever(self) -> RunbookRetriever:
        """Return or initialize shared RunbookRetriever instance."""
        if self._retriever is None:
            self._retriever = RunbookRetriever()
        return self._retriever

    def get_vector_store(self) -> VectorStoreManager:
        """Return shared VectorStoreManager managed by RunbookRetriever."""
        return self.get_retriever().store

    def search(
        self,
        query: str,
        n_results: int = 2,
        preferred_service: str | None = None,
    ) -> dict[str, Any]:
        """Search ChromaDB runbooks for troubleshooting instructions and remediation commands.

        Args:
            query: Search keywords, error string, or incident symptom.
            n_results: Maximum number of relevant runbooks to return.
            preferred_service: Optional detected service promoted within the top-K RRF pool.

        Returns:
            Dictionary containing matched runbooks, source filenames, and remediation procedures.
        """
        return self.get_retriever().retrieve(
            query=query,
            n_results=n_results,
            preferred_service=preferred_service,
        )


knowledge_tool = KnowledgeSearchTool()
get_retriever = knowledge_tool.get_retriever
get_vector_store = knowledge_tool.get_vector_store
search_knowledge_base = knowledge_tool.search
