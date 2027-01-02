"""Script to parse, embed, and index markdown runbooks into ChromaDB."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import settings
from src.rag.runbook_service import runbook_service
from src.rag.symptom_text import extract_symptom_only_text
from src.rag.vector_store import VectorStoreManager


def index_all_runbooks(
    runbooks_dir: str | Path | None = None,
    db_path: str = "data/chroma_db",
    clean: bool = False,
    whole_runbook: bool | None = None,
    whole_max_chars: int | None = None,
    symptom_dense: bool = False,
) -> None:
    """Read all runbooks, embed via FastEmbed (or opt-in local ONNX), and save into ChromaDB."""
    raw_dir = Path(runbooks_dir) if runbooks_dir is not None else settings.runbooks_dir
    runbooks_path = raw_dir if raw_dir.is_absolute() else PROJECT_ROOT / raw_dir
    db_full_path = str(PROJECT_ROOT / db_path)
    use_whole = settings.embedding_whole_runbook if whole_runbook is None else whole_runbook
    max_chars = settings.embedding_whole_max_chars if whole_max_chars is None else whole_max_chars

    if not runbooks_path.exists():
        print(f"Error: Runbooks directory not found: {runbooks_path}")
        sys.exit(1)

    md_files = list(runbooks_path.glob("*.md"))
    if not md_files:
        print(f"Warning: No markdown files found in {runbooks_path}")
        return

    mode_label = f"whole-runbook (max {max_chars} chars)" if use_whole else "chunked"
    if symptom_dense:
        mode_label += " + symptom-only dense embeddings (full BM25 docs)"
    print(f"[*] Found {len(md_files)} runbooks in {runbooks_path} ({mode_label}). Initializing VectorStore...")
    store = VectorStoreManager(db_path=db_full_path)

    if clean:
        print(f"[*] Option '--clean' detected. Purging ChromaDB collection '{store.collection_name}'...")
        store.reset_collection()
        print(f"[+] Collection '{store.collection_name}' successfully reset to 0 documents.")

    ids: list[str] = []
    documents: list[str] = []
    dense_texts: list[str] = []
    metadata_records: list[dict[str, object]] = []

    for file_path in md_files:
        parsed = runbook_service.parse_markdown_file(file_path)
        if use_whole:
            raw_content = str(parsed["content"])
            ids.append(f"runbook_{parsed['error_type']}_whole")
            documents.append(raw_content[:max_chars])
            if symptom_dense:
                sym_text, _used_fb = extract_symptom_only_text(raw_content, max_chars=max_chars)
                dense_texts.append(sym_text)
            metadata_records.append(
                {
                    "source_file": parsed["filename"],
                    "title": parsed["title"],
                    "error_type": parsed["error_type"],
                    "chunk_index": 0,
                    "is_remediation": True,
                }
            )
            print(f"  + Prepared: {parsed['filename']} -> '{parsed['title']}' (1 whole doc)")
            continue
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
    embeddings = (
        store.generate_embeddings(dense_texts, is_query=False, batch_size=2)
        if (symptom_dense and use_whole)
        else None
    )
    store.add_documents(ids=ids, documents=documents, metadatas=metadata_records, embeddings=embeddings)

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
    parser = argparse.ArgumentParser(description="Index markdown runbooks into ChromaDB.")
    parser.add_argument("--clean", "--reset", action="store_true", dest="clean", help="Reset collection first")
    parser.add_argument("--whole", action="store_true", help="Index 1 whole document per runbook (LoRA v9 mode)")
    parser.add_argument("--max-chars", type=int, default=None, help="Max chars per runbook in --whole mode")
    parser.add_argument(
        "--runbooks-dir",
        type=str,
        default=None,
        help="Runbooks directory to index (defaults to RUNBOOKS_DIR / settings.runbooks_dir).",
    )
    parser.add_argument(
        "--symptom-dense",
        action="store_true",
        help="Compute dense embeddings from symptom-only text while keeping full Markdown in documents for BM25 (matches v10.2).",
    )
    args = parser.parse_args()
    index_all_runbooks(
        runbooks_dir=args.runbooks_dir,
        clean=args.clean,
        whole_runbook=args.whole or None,
        whole_max_chars=args.max_chars,
        symptom_dense=args.symptom_dense,
    )
