"""Unit tests for structural Markdown chunking, stale-chunk replacement, and context budget."""

import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.agent.context_builder import ContextBuilder
from src.rag.chunker import RunbookChunker
from src.rag.retriever import RunbookRetriever
from src.rag.runbook_service import RunbookService
from src.rag.vector_store import VectorStoreManager


def test_chunker_splits_multi_section_runbook_and_marks_remediation():
    """RunbookChunker splits by ## headings and flags remediation sections."""
    content = (
        "# Title: PostgreSQL Pool Exhaustion\n\n"
        "## Symptoms\nFATAL: remaining connection slots are reserved.\n\n"
        "## Root Cause\nConnection leak in application pool.\n\n"
        "## Remediation\nTerminate idle transactions and restart PgBouncer.\n"
    )
    chunker = RunbookChunker(
        max_chars=1200,
        overlap_chars=150,
        remediation_pattern=re.compile(r"(remediat|fix|восстановлен)", re.IGNORECASE),
    )
    chunks = chunker.chunk_runbook(
        slug="postgresql_pool_exhaustion",
        source_file="postgresql_pool_exhaustion.md",
        title="PostgreSQL Pool Exhaustion",
        content=content,
    )
    assert len(chunks) >= 3
    sections = [chunk.metadata["section_title"] for chunk in chunks]
    assert "Symptoms" in sections
    assert "Root Cause" in sections
    assert "Remediation" in sections
    remediation_flags = [chunk.metadata["is_remediation"] for chunk in chunks if chunk.metadata["section_title"] == "Remediation"]
    assert remediation_flags == [True]
    assert all(chunk.id.startswith("runbook_postgresql_pool_exhaustion_chunk_") for chunk in chunks)


def test_chunker_splits_oversized_section_within_budget():
    """An oversized single section is split into multiple overlapping chunks within max_chars."""
    long_paragraphs = "\n\n".join(f"Paragraph {idx}: " + ("diagnostic log detail " * 12) for idx in range(10))
    content = f"# Large Runbook\n\n## Diagnostics\n{long_paragraphs}"
    chunker = RunbookChunker(max_chars=600, overlap_chars=100)
    chunks = chunker.chunk_runbook(
        slug="large_runbook",
        source_file="large_runbook.md",
        title="Large Runbook",
        content=content,
    )
    assert len(chunks) > 1
    assert all(len(chunk.content) <= 600 for chunk in chunks)


def test_runbook_service_uses_replace_source_documents_and_rolls_back_on_failure(tmp_path: Path):
    """Updating a runbook replaces old chunks and cleans temp file if embedding fails."""
    service = RunbookService(runbooks_dir=tmp_path)
    fake_store = MagicMock(spec=VectorStoreManager)
    fake_store.count_unique_runbooks.return_value = 1

    content = "# Title: Test Service\n\n## Symptoms\nError.\n\n## Remediation\nRestart service."
    result = service.save_and_index(fake_store, "Test Service", "test_service", content)
    assert result["chunks_indexed"] >= 2
    assert result["total_runbooks"] == 1
    fake_store.replace_source_documents.assert_called_once()
    assert (tmp_path / "test_service.md").exists()

    failing_store = MagicMock(spec=VectorStoreManager)
    failing_store.replace_source_documents.side_effect = RuntimeError("Embedding failed")
    with pytest.raises(RuntimeError, match="Embedding failed"):
        service.save_and_index(failing_store, "Broken", "broken_case", content)
    assert not (tmp_path / "broken_case.md").exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_retriever_attaches_companion_remediation_chunk_when_symptoms_match():
    """When best semantic match is Symptoms, retriever attaches Remediation from the same runbook."""
    fake_store = MagicMock(spec=VectorStoreManager)
    fake_store.search.return_value = [
        {
            "id": "runbook_postgresql_pool_exhaustion_chunk_0",
            "document": "# PostgreSQL\n\n## Symptoms\nFATAL: remaining connection slots are reserved.",
            "metadata": {
                "source_file": "postgresql_pool_exhaustion.md",
                "title": "PostgreSQL",
                "error_type": "postgresql_pool_exhaustion",
                "section_title": "Symptoms",
                "is_remediation": False,
            },
            "distance": 0.20,
        }
    ]
    fake_store.get_by_source.return_value = [
        {
            "id": "runbook_postgresql_pool_exhaustion_chunk_2",
            "document": "# PostgreSQL\n\n## Remediation\nSELECT pg_terminate_backend(pid);",
            "metadata": {"section_title": "Remediation", "is_remediation": True, "chunk_index": 2},
        }
    ]

    retriever = RunbookRetriever(store=fake_store, cosine_threshold=0.62)
    result = retriever.retrieve("remaining connection slots")
    assert result["status"] == "found"
    top = result["matches"][0]
    assert "pg_terminate_backend" in top["runbook_content"]
    assert "Remediation" in top["formatted_source"]
    fake_store.get_by_source.assert_called_once_with("postgresql_pool_exhaustion.md", only_remediation=True)


def test_context_builder_truncates_oversized_runbook_preserving_remediation():
    """Oversized runbook content is capped to max_chars while keeping remediation intact."""
    remediation = "## Remediation\nRun systemctl restart postgresql immediately."
    long_diag = "## Diagnostics\n" + ("verbose output line\n" * 400)
    full_content = f"{long_diag}\n\n{remediation}"

    truncated = ContextBuilder.truncate_runbook_context(
        full_content,
        max_chars=400,
        remediation_content=remediation,
    )
    assert len(truncated) <= 400
    assert "systemctl restart postgresql" in truncated
    assert "[...truncated to fit context budget]" in truncated

    short_content = "Short runbook text."
    assert ContextBuilder.truncate_runbook_context(short_content, max_chars=400) == short_content
