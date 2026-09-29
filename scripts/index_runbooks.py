"""Script to parse, embed, and index markdown runbooks into ChromaDB."""

import os
import re
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.vector_store import VectorStoreManager


def parse_runbook(file_path: Path) -> dict:
    """Parse a markdown runbook into structured sections."""
    content = file_path.read_text(encoding="utf-8")
    filename = file_path.name
    error_type = file_path.stem

    # Extract title from '# Title: ...' or first heading
    title_match = re.search(r"^#\s+(?:Title:\s*)?(.+)$", content, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else error_type.replace("_", " ").title()

    return {
        "id": f"runbook_{error_type}",
        "filename": filename,
        "title": title,
        "error_type": error_type,
        "content": content,
    }


def index_all_runbooks(
    runbooks_dir: str = "data/runbooks",
    db_path: str = "data/chroma_db",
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

    ids = []
    documents = []
    metadatas = []

    for file_path in md_files:
        parsed = parse_runbook(file_path)
        ids.append(parsed["id"])
        documents.append(parsed["content"])
        metadatas.append({
            "source_file": parsed["filename"],
            "title": parsed["title"],
            "error_type": parsed["error_type"],
        })
        print(f"  + Prepared: {parsed['filename']} -> '{parsed['title']}'")

    print("[*] Generating embeddings on CPU and indexing in ChromaDB...")
    store.add_documents(ids=ids, documents=documents, metadatas=metadatas)

    total_indexed = store.count()
    print(f"[+] Indexing completed successfully! Total documents in collection: {total_indexed}\n")

    # Run verification queries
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
