"""Compares baseline RRF vs RRF + CPU ONNX Cross-Encoder Reranker on data/benchmark_cases.json."""

import argparse
import json
import time
from pathlib import Path

from src.agent.tools import get_vector_store
from src.core.config import settings
from src.rag.retriever import RunbookRetriever


def _evaluate(label: str, retriever: RunbookRetriever, cases: list[dict], reranker_enabled: bool) -> dict[str, float]:
    settings.reranker_enabled = reranker_enabled
    positives = [case for case in cases if case.get("expected_source")]
    hit_at_1 = 0
    hit_at_3 = 0
    reciprocal_sum = 0.0
    elapsed_ms_list: list[float] = []

    for case in positives:
        query = str(case["log"])
        expected = str(case["expected_source"])
        started = time.perf_counter()
        result = retriever.retrieve(query=query, n_results=3)
        elapsed_ms_list.append((time.perf_counter() - started) * 1000.0)
        sources = [str(match.get("source_file", "")) for match in (result.get("matches") or [])]
        rank = sources.index(expected) + 1 if expected in sources else 0
        if rank == 1:
            hit_at_1 += 1
        if 1 <= rank <= 3:
            hit_at_3 += 1
        if rank > 0:
            reciprocal_sum += 1.0 / rank

    total = len(positives)
    metrics = {
        "recall_at_1": hit_at_1 / total if total else 0.0,
        "recall_at_3": hit_at_3 / total if total else 0.0,
        "mrr": reciprocal_sum / total if total else 0.0,
        "mean_ms": sum(elapsed_ms_list) / len(elapsed_ms_list) if elapsed_ms_list else 0.0,
    }
    print(
        f"[{label}] n={total} | Recall@1={metrics['recall_at_1']:.3f} ({hit_at_1}/{total}) | "
        f"Recall@3={metrics['recall_at_3']:.3f} ({hit_at_3}/{total}) | "
        f"MRR={metrics['mrr']:.3f} | mean_latency={metrics['mean_ms']:.1f} ms"
    )
    return metrics


def main() -> None:
    """Run apples-to-apples RRF vs RRF+Reranker evaluation."""
    parser = argparse.ArgumentParser(description="Compare RRF baseline vs CrossEncoder reranker.")
    parser.add_argument(
        "--model",
        default=None,
        help="Optional fastembed TextCrossEncoder model name (defaults to settings.reranker_model).",
    )
    args = parser.parse_args()

    bench_path = Path(settings.project_root) / "data" / "benchmark_cases.json"
    cases = json.loads(bench_path.read_text(encoding="utf-8"))
    store = get_vector_store()
    retriever = RunbookRetriever(store=store)

    original_flag = settings.reranker_enabled
    original_model = settings.reranker_model
    try:
        if args.model:
            settings.reranker_model = args.model
        _evaluate("RRF baseline", retriever, cases, reranker_enabled=False)
        _evaluate(f"RRF + CrossEncoder ({settings.reranker_model})", retriever, cases, reranker_enabled=True)
    finally:
        settings.reranker_enabled = original_flag
        settings.reranker_model = original_model


if __name__ == "__main__":
    main()
