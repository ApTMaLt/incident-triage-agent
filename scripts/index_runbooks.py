"""Script to parse, embed, and index markdown runbooks into ChromaDB."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.runbook_service import runbook_service
from src.rag.vector_store import VectorStoreManager


def index_all_runbooks(
    runbooks_dir: str = "data/runbooks",
    db_path: str = "data/chroma_db",
    clean: bool = False,
) -> None:
    """Read all runbooks, embed via FastEmbed, and save into ChromaDB."""
    runbooks_path = PROJECT_ROOT / runbooks_dir
    db_full_path = str(PROJECT_ROOT / db_path)

    if not runbooks_path.exists():
        print(f"Error: Runbooks directory not found: {runbooks_path}")
        sys.exit(1)

    md_files = list(runbooks_path.glob("*.md"))
    if not md_files:
        print(f"Warning: No markdown files found in {runbooks_path}")
        return

    print(f"[*] Found {len(md_files)} runbooks in {runbooks_dir}. Initializing VectorStore...")
    store = VectorStoreManager(db_path=db_full_path)

    if clean or "--clean" in sys.argv or "--reset" in sys.argv:
        print(f"[*] Option '--clean' detected. Purging ChromaDB collection '{store.collection_name}'...")
        store.reset_collection()
        print(f"[+] Collection '{store.collection_name}' successfully reset to 0 documents.")

    ids: list[str] = []
    documents: list[str] = []
    metadata_records: list[dict[str, str]] = []

    for file_path in md_files:
        parsed = runbook_service.parse_markdown_file(file_path)
        chunks = runbook_service.chunk_runbook(
            slug=parsed["error_type"],
            source_file=parsed["filename"],
            title=parsed["title"],
            content=parsed["content"],
        )
        for chunk in chunks:
            ids.append(chunk.id)
            documents.append(chunk.content)
            metadata_records.append(chunk.metadata)
        print(f"  + Prepared: {parsed['filename']} -> '{parsed['title']}' ({len(chunks)} chunks)")

    print("[*] Generating embeddings on CPU and indexing in ChromaDB...")
    store.add_documents(ids=ids, documents=documents, metadatas=metadata_records)

    total_chunks = store.count()
    total_runbooks = store.count_unique_runbooks()
    print(f"[+] Indexing completed successfully! Runbooks: {total_runbooks}, chunks: {total_chunks}\n")

    print("=" * 70)
    print("VERIFICATION: Testing semantic vector search")
    print("=" * 70)

    test_queries = [
        "FATAL: remaining connection slots are reserved for non-replication superuser connections",
        "java.lang.OutOfMemoryError: Java heap space GC overhead limit exceeded",
        "111: Connection refused while connecting to upstream",
    ]

    for query in test_queries:
        print(f"\nQuery: '{query[:65]}...'")
        results = store.search(query=query, n_results=1)
        if results:
            top_match = results[0]
            print(f"  -> Matched Source: {top_match['metadata'].get('source_file')}")
            print(f"  -> Matched Title:  {top_match['metadata'].get('title')}")
            print(f"  -> Cosine Distance: {top_match['distance']:.4f}")
        else:
            print("  -> No match found.")


if __name__ == "__main__":
    index_all_runbooks()
