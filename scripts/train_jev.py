"""Bootstrap training and held-out evaluation script for SRE-Jev router."""

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from src.agent.tools import get_vector_store
from src.core.config import settings
from src.jev.arbiter import SREJevArbiter
from src.jev.features import build_feature_vector, extract_retrieval_signals
from src.jev.trainer import SREJevTrainer
from src.rag.retriever import RunbookRetriever


def _build_samples(
    cases: list[dict],
    store,
    retriever: RunbookRetriever,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    vectors: list[np.ndarray] = []
    labels: list[int] = []
    names: list[str] = []
    for case in cases:
        query = str(case.get("log") or case.get("query") or case.get("raw_log") or "").strip()
        if not query:
            continue
        expected_runbook = case.get("expected_source") or case.get("expected_runbook")
        result = retriever.retrieve(query=query, n_results=2)
        matches = list(result.get("matches") or [])
        embedding = store.generate_embeddings([query])[0]
        signals = extract_retrieval_signals(query, matches, detected_service=case.get("service"))
        vectors.append(build_feature_vector(embedding, signals))
        top_source = str(matches[0].get("source_file", "")) if matches else ""
        is_positive = bool(expected_runbook) and (expected_runbook in top_source)
        labels.append(1 if is_positive else 0)
        names.append(str(case.get("name") or query[:50]))
    return np.vstack(vectors), np.asarray(labels, dtype=int), names


def main() -> None:
    """Train SRE-Jev with stratified split and print honest held-out metrics."""
    bench_path = Path(settings.project_root) / "data" / "benchmark_cases.json"
    cases = json.loads(bench_path.read_text(encoding="utf-8"))
    store = get_vector_store()
    retriever = RunbookRetriever(store=store)

    features, labels, names = _build_samples(cases, store, retriever)
    indices = np.arange(len(labels))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )
    train_features, val_features = features[train_idx], features[val_idx]
    train_labels, val_labels = labels[train_idx], labels[val_idx]

    print(
        f"Dataset: total={len(labels)} (pos={int(labels.sum())}, neg={int((labels == 0).sum())}) | "
        f"train={len(train_labels)} (pos={int(train_labels.sum())}, neg={int((train_labels == 0).sum())}) | "
        f"val={len(val_labels)} (pos={int(val_labels.sum())}, neg={int((val_labels == 0).sum())})"
    )

    arbiter = SREJevArbiter(model_path=settings.jev_model_path)
    trainer = SREJevTrainer()
    candidate = trainer.train_artifact(train_features, train_labels)
    probs = np.array([candidate.predict_proba(row) for row in val_features], dtype=np.float32)
    fast_mask = probs >= settings.jev_confidence_threshold
    fast_path_rate = float(np.mean(fast_mask))
    print(f"Val fast_path_rate={fast_path_rate:.3f} ({int(fast_mask.sum())}/{len(val_labels)})")
    for idx_pos, sample_idx in enumerate(val_idx):
        print(
            f"  [val] label={int(labels[sample_idx])} prob={probs[idx_pos]:.3f} "
            f"fast={bool(fast_mask[idx_pos])} | {names[sample_idx]}"
        )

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
