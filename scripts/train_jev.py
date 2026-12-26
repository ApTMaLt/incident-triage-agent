"""Bootstrap training and held-out evaluation script for SRE-Jev router."""

import json
from pathlib import Path

import numpy as np

from src.agent.tools import get_vector_store
from src.core.config import settings
from src.jev.arbiter import SREJevArbiter
from src.jev.features import build_feature_vector, extract_retrieval_signals
from src.jev.trainer import SREJevTrainer
from src.rag.retriever import RunbookRetriever


def _build_samples(cases: list[dict], store, retriever: RunbookRetriever) -> tuple[np.ndarray, np.ndarray]:
    vectors: list[np.ndarray] = []
    labels: list[int] = []
    for case in cases:
        query = str(case.get("query") or case.get("raw_log") or "").strip()
        if not query:
            continue
        expected_runbook = case.get("expected_runbook")
        result = retriever.retrieve(query=query, n_results=2)
        matches = list(result.get("matches") or [])
        embedding = store.generate_embeddings([query])[0]
        signals = extract_retrieval_signals(query, matches, detected_service=case.get("service"))
        vectors.append(build_feature_vector(embedding, signals))
        top_source = str(matches[0].get("source_file", "")) if matches else ""
        is_positive = bool(expected_runbook) and (expected_runbook in top_source)
        labels.append(1 if is_positive else 0)
    return np.vstack(vectors), np.asarray(labels, dtype=int)


def main() -> None:
    """Train SRE-Jev on benchmark split and evaluate held-out fast_path_error_rate."""
    bench_path = Path(settings.project_root) / "data" / "benchmark_cases.json"
    cases = json.loads(bench_path.read_text(encoding="utf-8"))
    store = get_vector_store()
    retriever = RunbookRetriever(store=store)

    features, labels = _build_samples(cases, store, retriever)
    split_idx = max(4, int(len(labels) * 0.75))
    train_features, val_features = features[:split_idx], features[split_idx:]
    train_labels, val_labels = labels[:split_idx], labels[split_idx:]

    arbiter = SREJevArbiter(model_path=settings.jev_model_path)
    trainer = SREJevTrainer()
    result = trainer.retrain_and_shadow_swap(
        arbiter=arbiter,
        train_features=train_features,
        train_labels=train_labels,
        val_features=val_features,
        val_labels=val_labels,
        threshold=settings.jev_confidence_threshold,
    )
    print(f"SRE-Jev training result: {result}")


if __name__ == "__main__":
    main()
