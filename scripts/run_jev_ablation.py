"""Apples-to-apples feature & model ablation for SRE-Jev evaluated strictly on held-out benchmark_cases.json."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.agent.tools import get_vector_store
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import SCALAR_FEATURE_COUNT, build_feature_vector, extract_retrieval_signals
from src.jev.trainer import SREJevTrainer
from src.rag.retriever import RunbookRetriever


def _vectorize_records(
    records: list[dict],
    store,
    retriever: RunbookRetriever,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    vectors: list[np.ndarray] = []
    labels: list[int] = []
    names: list[str] = []
    kinds: list[str] = []
    for idx, rec in enumerate(records, 1):
        query = str(rec.get("log") or "").strip()
        if not query:
            continue
        result = retriever.retrieve(query=query, n_results=2)
        matches = list(result.get("matches") or [])
        embedding = store.generate_embeddings([query])[0]
        signals = extract_retrieval_signals(query, matches, detected_service=rec.get("service"))
        vectors.append(build_feature_vector(embedding, signals))

        expected = rec.get("expected_source")
        if rec.get("label") == 1 and expected:
            top_src = str(matches[0].get("source_file", "")) if matches else ""
            labels.append(1 if expected in top_src else 0)
        else:
            labels.append(int(rec.get("label", 0)))
        names.append(str(rec.get("name") or query[:55]))
        kinds.append(str(rec.get("kind") or ("pos" if labels[-1] == 1 else "neg")))
        if idx % 200 == 0:
            print(f"  vectorized {idx}/{len(records)}...")
    return np.vstack(vectors), np.asarray(labels, dtype=int), names, kinds


def _eval_probs(
    title: str,
    probs: np.ndarray,
    val_labels: np.ndarray,
    val_names: list[str],
    threshold: float,
) -> tuple[float, float, float, float]:
    preds = (probs >= 0.5).astype(int)
    accuracy = float(np.mean(preds == val_labels))
    brier = float(brier_score_loss(val_labels, np.clip(probs, 0.0, 1.0)))
    fast_mask = probs >= threshold
    fast_rate = float(np.mean(fast_mask))
    if np.any(fast_mask):
        fast_err = float(np.sum(val_labels[fast_mask] == 0) / np.sum(fast_mask))
    else:
        fast_err = 0.0
    print(f"\n=== {title} (threshold={threshold}) ===")
    print(
        f"accuracy={accuracy:.3f} | fast_path_rate={fast_rate:.3f} ({int(fast_mask.sum())}/{len(val_labels)}) | "
        f"fast_path_error_rate={fast_err:.3f} | brier={brier:.4f}"
    )
    for idx, label in enumerate(val_labels):
        if label == 0 or not fast_mask[idx]:
            flag = "FALSE_FAST" if (label == 0 and fast_mask[idx]) else ("OK_SLOW" if label == 0 else "MISS_SLOW")
            print(f"  [{flag:10s}] label={label} prob={probs[idx]:.3f} | {val_names[idx]}")
    return accuracy, fast_rate, fast_err, brier


def load_feedback_records(feedback_path: Path) -> list[dict]:
    """Load operator feedback JSONL records with sample_weight=2.0, skipping malformed lines."""
    if not feedback_path.exists():
        return []
    records: list[dict] = []
    for raw_line in feedback_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        query = str(item.get("cleaned_log") or "").strip()
        if not query or "helpful" not in item:
            continue
        records.append(
            {
                "log": query,
                "service": item.get("service_name"),
                "label": 1 if bool(item.get("helpful")) else 0,
                "sample_weight": float(item.get("sample_weight") or 2.0),
                "kind": "human_feedback",
                "name": f"feedback:{str(item.get('service_name') or 'unknown')}",
            }
        )
    return records


def _fit_calibrated_lr(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    sample_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, LogisticRegression, float, float]:
    base_clf = LogisticRegression(class_weight="balanced", max_iter=1000)
    base_clf.fit(x_train, y_train, sample_weight=sample_weights)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fit_params = {"sample_weight": sample_weights} if sample_weights is not None else None
    oof_logits = cross_val_predict(
        LogisticRegression(class_weight="balanced", max_iter=1000),
        x_train,
        y_train,
        cv=cv,
        method="decision_function",
        params=fit_params,
    )
    cal = LogisticRegression(max_iter=500)
    cal.fit(oof_logits.reshape(-1, 1), y_train, sample_weight=sample_weights)
    platt_a = float(cal.coef_[0][0])
    platt_b = float(cal.intercept_[0])
    val_logits = base_clf.decision_function(x_val)
    val_probs = np.array([1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, platt_a * val + platt_b)))) for val in val_logits])
    return val_probs, base_clf, platt_a, platt_b


def main() -> None:
    """Run ablation comparing 8 scalar signals vs 392 features vs HGB on untouched benchmark_cases.json."""
    parser = argparse.ArgumentParser(description="SRE-Jev feature & model ablation")
    parser.add_argument(
        "--with-feedback",
        action="store_true",
        help="Merge operator feedback JSONL records (sample_weight=2.0) into the training pool.",
    )
    args = parser.parse_args()

    pool_path = Path(settings.project_root) / "data" / "external" / "jev_training_pool.jsonl"
    bench_path = Path(settings.project_root) / "data" / "benchmark_cases.json"
    train_records = [json.loads(line) for line in pool_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.with_feedback:
        feedback_records = load_feedback_records(Path(settings.jev_feedback_path))
        print(f"Loaded {len(feedback_records)} human feedback records (sample_weight=2.0)")
        train_records.extend(feedback_records)
    sample_weights = np.asarray([float(rec.get("sample_weight") or 1.0) for rec in train_records], dtype=np.float32)

    val_records = json.loads(bench_path.read_text(encoding="utf-8"))
    for row in val_records:
        row["label"] = 1 if row.get("expected_source") else 0

    store = get_vector_store()
    retriever = RunbookRetriever(store=store)

    print(f"Vectorizing {len(train_records)} training samples (Loghub + StackOverflow + Runbooks)...")
    x_train_full, y_train, _, _ = _vectorize_records(train_records, store, retriever)
    print(
        f"Training matrix: shape={x_train_full.shape} | pos={int(y_train.sum())}, neg={int((y_train == 0).sum())}"
    )

    print(f"Vectorizing {len(val_records)} held-out benchmark_cases.json samples...")
    x_val_full, y_val, val_names, _ = _vectorize_records(val_records, store, retriever)

    x_train_scalars = x_train_full[:, -SCALAR_FEATURE_COUNT:]
    x_val_scalars = x_val_full[:, -SCALAR_FEATURE_COUNT:]

    threshold = settings.jev_confidence_threshold

    probs_a, clf_a, platt_a_s, platt_b_s = _fit_calibrated_lr(
        x_train_scalars, y_train, x_val_scalars, sample_weights=sample_weights
    )
    _eval_probs("Model A: 8 scalar RRF/BM25/dense/service (balanced LR + Platt)", probs_a, y_val, val_names, threshold)

    probs_b, clf_b, platt_a_f, platt_b_f = _fit_calibrated_lr(
        x_train_full, y_train, x_val_full, sample_weights=sample_weights
    )
    _eval_probs("Model B: 392 full features (embedding + 8 scalars, balanced LR + Platt)", probs_b, y_val, val_names, threshold)

    hgb = HistGradientBoostingClassifier(max_depth=4, max_iter=150, random_state=42)
    hgb.fit(x_train_scalars, y_train)
    probs_c = hgb.predict_proba(x_val_scalars)[:, 1]
    _eval_probs("Model C: 8 scalar features (HistGradientBoosting)", probs_c, y_val, val_names, threshold)

    # Save compact 8-feature linear JSON artifact ONLY if it passes fast_path_error_rate <= 0.05
    best_acc_a, best_rate_a, best_err_a, brier_a = _eval_probs(
        "Check Model A (8 scalars, OOF Platt) at 0.90", probs_a, y_val, val_names, 0.90
    )
    trainer = SREJevTrainer()
    if best_err_a <= 0.05:
        artifact = JevModelArtifact(
            version="v-exp-8-scalar-oof",
            coef=[float(val) for val in clf_a.coef_[0]],
            intercept=float(clf_a.intercept_[0]),
            platt_a=platt_a_s,
            platt_b=platt_b_s,
            feature_dim=SCALAR_FEATURE_COUNT,
            metrics={
                "accuracy": round(best_acc_a, 4),
                "fast_path_rate": round(best_rate_a, 4),
                "fast_path_error_rate": round(best_err_a, 4),
                "brier": round(brier_a, 4),
            },
        )
        target = Path(settings.jev_model_path)
        trainer.save_artifact_atomic(artifact, target)
        SREJevArbiter(model_path=target).swap_model(artifact)
        print(f"\nSaved passing artifact {artifact.version} to {target}")
    else:
        print("\nDid NOT save router_model.json yet (see metrics above).")


if __name__ == "__main__":
    main()
