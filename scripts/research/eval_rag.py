"""Reproducible read-only RAG evaluation script reporting Recall@1, Recall@3, MRR, and negative stats."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.retriever import RunbookRetriever


def evaluate_retrieval(cases_path: Path | None = None, top_k: int = 3) -> None:
    """Evaluate RunbookRetriever RRF rankings against labeled EN+RU positives and negatives."""
    target_path = cases_path or (PROJECT_ROOT / "data" / "benchmark_cases.json")
    cases = json.loads(target_path.read_text(encoding="utf-8"))
    retriever = RunbookRetriever()

    positives = [case for case in cases if case.get("expected_source")]
    negatives = [case for case in cases if not case.get("expected_source")]

    hits_at_1 = 0
    hits_at_k = 0
    reciprocal_ranks: list[float] = []

    print(
        f"Evaluating RRF retriever (rrf_k={retriever.rrf_k}, "
        f"runbooks={retriever.store.count_unique_runbooks()}, chunks={retriever.store.count()})\n"
    )

    for case in positives:
        expected = case["expected_source"]
        result = retriever.retrieve(case["log"], n_results=top_k)
        sources = [match["source_file"] for match in result.get("matches", [])]
        rank = sources.index(expected) + 1 if expected in sources else None
        if rank == 1:
            hits_at_1 += 1
        if rank is not None:
            hits_at_k += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)
        top_match = result["matches"][0] if result.get("matches") else {}
        status = f"RANK={rank}" if rank else "MISS"
        print(
            f"[{status:6s}] {case['name']:46s} | top={top_match.get('source_file')} "
            f"| rrf={top_match.get('rrf_score')} dist={top_match.get('relevance_distance')}"
        )

    total_pos = len(positives) or 1
    recall_1 = hits_at_1 / total_pos
    recall_k = hits_at_k / total_pos
    mrr = sum(reciprocal_ranks) / total_pos

    print(f"\nPositive Metrics (n={len(positives)}):")
    print(f"  Recall@1: {recall_1:.3f} ({hits_at_1}/{len(positives)})")
    print(f"  Recall@{top_k}: {recall_k:.3f} ({hits_at_k}/{len(positives)})")
    print(f"  MRR:      {mrr:.3f}")

    if negatives:
        print(f"\nNegative / Out-of-Domain Candidates (delegated to LLM verification, n={len(negatives)}):")
        for case in negatives:
            result = retriever.retrieve(case["log"], n_results=1)
            top_match = result["matches"][0] if result.get("matches") else {}
            print(
                f"  [OOD] {case['name']:40s} | top={top_match.get('source_file')} "
                f"| rrf={top_match.get('rrf_score')} dist={top_match.get('relevance_distance')}"
            )


if __name__ == "__main__":
    evaluate_retrieval()
