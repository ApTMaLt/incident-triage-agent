"""Rigorous SRE-Jev ablation: scaling, GroupKFold, adversarial eval, and threshold sweep."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.agent.tools import get_vector_store
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import SCALAR_FEATURE_COUNT, build_feature_vector, extract_retrieval_signals
from src.jev.trainer import SREJevTrainer, evaluate_router_detailed
from src.rag.retriever import RunbookRetriever


def _vectorize_records(
    records: list[dict],
    store,
    retriever: RunbookRetriever,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str], list[str]]:
    """Vectorize records while keeping labels, sample_weights, groups, and kinds perfectly aligned."""
    vectors: list[np.ndarray] = []
    labels: list[int] = []
    weights: list[float] = []
    names: list[str] = []
    kinds: list[str] = []
    groups: list[str] = []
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
            label = 1 if expected in top_src else 0
        else:
            label = int(rec.get("label", 0))
        labels.append(label)
        weights.append(float(rec.get("sample_weight") or 1.0))
        names.append(str(rec.get("name") or query[:55]))
        kinds.append(str(rec.get("kind") or ("pos" if label == 1 else "neg")))
        raw_source = str(rec.get("source") or f"group:{idx}")
        # Group runbook EN/RU/typo variants together by base runbook filename to avoid leakage
        groups.append(raw_source.split(":", 1)[1] if raw_source.startswith("runbook") and ":" in raw_source else raw_source)
        if idx % 300 == 0:
            print(f"  vectorized {idx}/{len(records)}...")
    return (
        np.vstack(vectors),
        np.asarray(labels, dtype=int),
        np.asarray(weights, dtype=np.float32),
        names,
        kinds,
        groups,
    )


def _apply_platt(logits: np.ndarray, platt_a: float, platt_b: float) -> np.ndarray:
    return np.array([1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, platt_a * val + platt_b)))) for val in logits])


def _fit_platt(oof_logits: np.ndarray, y_train: np.ndarray, sample_weights: np.ndarray) -> tuple[float, float]:
    cal = LogisticRegression(max_iter=500)
    cal.fit(oof_logits.reshape(-1, 1), y_train, sample_weight=sample_weights)
    return float(cal.coef_[0][0]), float(cal.intercept_[0])


def _fit_unscaled_lr(
    x_train: np.ndarray,
    y_train: np.ndarray,
    sample_weights: np.ndarray,
) -> tuple[LogisticRegression, float, float]:
    clf = LogisticRegression(class_weight="balanced", max_iter=1000)
    clf.fit(x_train, y_train, sample_weight=sample_weights)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(
        LogisticRegression(class_weight="balanced", max_iter=1000),
        x_train,
        y_train,
        cv=cv,
        method="decision_function",
        params={"sample_weight": sample_weights},
    )
    platt_a, platt_b = _fit_platt(oof, y_train, sample_weights)
    return clf, platt_a, platt_b


def _fit_scaled_lr(
    x_train: np.ndarray,
    y_train: np.ndarray,
    sample_weights: np.ndarray,
    groups: list[str] | None = None,
    regularization_c: float = 0.1,
) -> tuple[object, float, float]:
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=regularization_c, class_weight="balanced", max_iter=1000),
    )
    pipe.fit(x_train, y_train, logisticregression__sample_weight=sample_weights)
    if groups is not None:
        cv = GroupKFold(n_splits=5)
        oof = cross_val_predict(
            make_pipeline(
                StandardScaler(),
                LogisticRegression(C=regularization_c, class_weight="balanced", max_iter=1000),
            ),
            x_train,
            y_train,
            groups=groups,
            cv=cv,
            method="decision_function",
            params={"logisticregression__sample_weight": sample_weights},
        )
    else:
        cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof = cross_val_predict(
            make_pipeline(
                StandardScaler(),
                LogisticRegression(C=regularization_c, class_weight="balanced", max_iter=1000),
            ),
            x_train,
            y_train,
            cv=cv_strat,
            method="decision_function",
            params={"logisticregression__sample_weight": sample_weights},
        )
    platt_a, platt_b = _fit_platt(oof, y_train, sample_weights)
    return pipe, platt_a, platt_b


def _fit_calibrated_hgb(
    x_train: np.ndarray,
    y_train: np.ndarray,
    sample_weights: np.ndarray,
    groups: list[str] | None = None,
) -> tuple[HistGradientBoostingClassifier, float, float]:
    hgb = HistGradientBoostingClassifier(max_depth=4, max_iter=200, learning_rate=0.05, random_state=42)
    hgb.fit(x_train, y_train, sample_weight=sample_weights)
    if groups is not None:
        cv = GroupKFold(n_splits=5)
        oof_probs = cross_val_predict(
            HistGradientBoostingClassifier(max_depth=4, max_iter=200, learning_rate=0.05, random_state=42),
            x_train,
            y_train,
            groups=groups,
            cv=cv,
            method="predict_proba",
            params={"sample_weight": sample_weights},
        )[:, 1]
    else:
        cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_probs = cross_val_predict(
            HistGradientBoostingClassifier(max_depth=4, max_iter=200, learning_rate=0.05, random_state=42),
            x_train,
            y_train,
            cv=cv_strat,
            method="predict_proba",
            params={"sample_weight": sample_weights},
        )[:, 1]
    eps = 1e-6
    clipped = np.clip(oof_probs, eps, 1.0 - eps)
    oof_logits = np.log(clipped / (1.0 - clipped))
    platt_a, platt_b = _fit_platt(oof_logits, y_train, sample_weights)
    return hgb, platt_a, platt_b


def _print_report(
    title: str,
    probs: np.ndarray,
    labels: np.ndarray,
    names: list[str],
    kinds: list[str],
    threshold: float,
    show_errors: bool = False,
) -> dict[str, float]:
    hard_mask = np.array(["hard_neg" in kind or "near_miss" in kind for kind in kinds], dtype=bool)
    metrics = evaluate_router_detailed(probs, labels, threshold=threshold, hard_neg_mask=hard_mask)
    fast_count = int(np.sum(probs >= threshold))
    print(f"\n=== {title} (threshold={threshold:.2f}) ===")
    print(
        f"acc={metrics['accuracy']:.3f} | bal_acc={metrics['balanced_accuracy']:.3f} | "
        f"pr_auc={metrics['pr_auc']:.3f} | brier={metrics['brier']:.4f} | ece={metrics['ece']:.4f} | "
        f"fast={metrics['fast_path_rate']:.3f} ({fast_count}/{len(labels)}) | "
        f"fp_prec={metrics['fast_path_precision']:.3f} | neg_fpr={metrics['neg_fpr']:.3f} | "
        f"hard_neg_fpr={metrics['hard_neg_fpr']:.3f}"
    )
    if show_errors:
        for idx, label in enumerate(labels):
            is_fast = probs[idx] >= threshold
            if label == 0 and is_fast:
                print(f"  [FALSE_FAST] prob={probs[idx]:.3f} | {names[idx]}")
    return metrics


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
                "source": f"feedback:{str(item.get('service_name') or 'unknown')}",
                "name": f"feedback:{str(item.get('service_name') or 'unknown')}",
            }
        )
    return records


def _run_group_cv_check(
    x_scalars: np.ndarray,
    y_train: np.ndarray,
    sample_weights: np.ndarray,
    groups: list[str],
    kinds: list[str],
    regularization_c: float,
) -> dict[str, float]:
    """Evaluate scaled LR across 5-fold GroupKFold (no runbook paraphrase leakage)."""
    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros(len(y_train), dtype=np.float32)
    for train_idx, val_idx in gkf.split(x_scalars, y_train, groups=groups):
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=regularization_c, class_weight="balanced", max_iter=1000),
        )
        pipe.fit(x_scalars[train_idx], y_train[train_idx], logisticregression__sample_weight=sample_weights[train_idx])
        logits = pipe.decision_function(x_scalars[val_idx])
        oof_probs[val_idx] = _apply_platt(logits, 1.0, 0.0)
    hard_mask = np.array(["hard_neg" in kind or "near_miss" in kind for kind in kinds], dtype=bool)
    return evaluate_router_detailed(oof_probs, y_train, threshold=0.90, hard_neg_mask=hard_mask)


def main() -> None:
    """Run honest SRE-Jev ablation across GroupKFold, adversarial eval, and legacy benchmark."""
    parser = argparse.ArgumentParser(description="SRE-Jev rigorous feature & model ablation")
    parser.add_argument("--with-feedback", action="store_true", help="Merge operator feedback JSONL.")
    parser.add_argument("--save", action="store_true", help="Save winning standardized 8-scalar model if gates pass.")
    args = parser.parse_args()

    project_root = Path(settings.project_root)
    pool_path = project_root / "data" / "external" / "jev_training_pool.jsonl"
    adv_path = project_root / "data" / "jev_adversarial_eval.json"
    bench_path = project_root / "data" / "benchmark_cases.json"

    train_records = [json.loads(line) for line in pool_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.with_feedback:
        feedback_records = load_feedback_records(Path(settings.jev_feedback_path))
        print(f"Loaded {len(feedback_records)} human feedback records (sample_weight=2.0)")
        train_records.extend(feedback_records)

    adv_records = json.loads(adv_path.read_text(encoding="utf-8"))
    bench_records = json.loads(bench_path.read_text(encoding="utf-8"))
    for row in bench_records:
        row["label"] = 1 if row.get("expected_source") else 0
        row["kind"] = "pos" if row["label"] == 1 else ("near_miss" if "Near-miss" in row.get("name", "") else "ood")

    store = get_vector_store()
    retriever = RunbookRetriever(store=store)

    print(f"Vectorizing {len(train_records)} training samples...")
    x_train_full, y_train, w_train, _, train_kinds, train_groups = _vectorize_records(train_records, store, retriever)
    print(f"Train matrix: shape={x_train_full.shape} | pos={int(y_train.sum())}, neg={int((y_train == 0).sum())}")

    print(f"Vectorizing {len(adv_records)} held-out adversarial eval samples...")
    x_adv_full, y_adv, _, adv_names, adv_kinds, _ = _vectorize_records(adv_records, store, retriever)
    print(f"Adversarial eval: shape={x_adv_full.shape} | pos={int(y_adv.sum())}, neg={int((y_adv == 0).sum())}")

    print(f"Vectorizing {len(bench_records)} legacy benchmark_cases.json samples...")
    x_bench_full, y_bench, _, bench_names, bench_kinds, _ = _vectorize_records(bench_records, store, retriever)

    x_train_s = x_train_full[:, -SCALAR_FEATURE_COUNT:]
    x_adv_s = x_adv_full[:, -SCALAR_FEATURE_COUNT:]
    x_bench_s = x_bench_full[:, -SCALAR_FEATURE_COUNT:]

    # 1. GroupKFold regularization sweep for Scaled 8-scalar LR
    print("\n--- 5-fold GroupKFold sweep (Scaled 8-scalar LR) ---")
    best_c = 1.0
    best_score = -1.0
    for reg_c in (0.1, 0.5, 1.0, 2.0):
        cv_m = _run_group_cv_check(x_train_s, y_train, w_train, train_groups, train_kinds, reg_c)
        print(
            f"  C={reg_c:<4} bal_acc={cv_m['balanced_accuracy']:.3f} pr_auc={cv_m['pr_auc']:.3f} "
            f"brier={cv_m['brier']:.4f} hard_neg_fpr={cv_m['hard_neg_fpr']:.3f} fast={cv_m['fast_path_rate']:.3f}"
        )
        score = cv_m["pr_auc"] - 0.5 * cv_m["hard_neg_fpr"]
        if score > best_score:
            best_score = score
            best_c = reg_c
    print(f"Selected regularization C={best_c}")

    # 2. Fit models on full clean training pool
    dummy_adv = np.ones(len(y_adv), dtype=np.float32)
    dummy_bench = np.ones(len(y_bench), dtype=np.float32)
    _print_report("Dummy always-1 [adversarial]", dummy_adv, y_adv, adv_names, adv_kinds, 0.90)
    _print_report("Dummy always-1 [legacy benchmark]", dummy_bench, y_bench, bench_names, bench_kinds, 0.90)

    unscaled_clf, u_a, u_b = _fit_unscaled_lr(x_train_s, y_train, w_train)
    unscaled_adv = _apply_platt(unscaled_clf.decision_function(x_adv_s), u_a, u_b)
    _print_report("Baseline: Unscaled 8-scalar LR [adversarial]", unscaled_adv, y_adv, adv_names, adv_kinds, 0.90)

    scaled_pipe, s_a, s_b = _fit_scaled_lr(x_train_s, y_train, w_train, groups=train_groups, regularization_c=best_c)
    scaled_adv = _apply_platt(scaled_pipe.decision_function(x_adv_s), s_a, s_b)
    scaled_bench = _apply_platt(scaled_pipe.decision_function(x_bench_s), s_a, s_b)
    _print_report("Model A: Scaled 8-scalar LR + GroupKFold Platt [adversarial]", scaled_adv, y_adv, adv_names, adv_kinds, 0.90, show_errors=True)
    _print_report("Model A: Scaled 8-scalar LR + GroupKFold Platt [legacy bench]", scaled_bench, y_bench, bench_names, bench_kinds, 0.90, show_errors=True)

    full_pipe, f_a, f_b = _fit_scaled_lr(x_train_full, y_train, w_train, groups=train_groups, regularization_c=0.1)
    full_adv = _apply_platt(full_pipe.decision_function(x_adv_full), f_a, f_b)
    _print_report("Model B: Scaled 392-dim LR + GroupKFold Platt [adversarial]", full_adv, y_adv, adv_names, adv_kinds, 0.90)

    hgb, h_a, h_b = _fit_calibrated_hgb(x_train_s, y_train, w_train, groups=train_groups)
    raw_hgb_adv = np.clip(hgb.predict_proba(x_adv_s)[:, 1], 1e-6, 1.0 - 1e-6)
    hgb_adv = _apply_platt(np.log(raw_hgb_adv / (1.0 - raw_hgb_adv)), h_a, h_b)
    _print_report("Model C: 8-scalar HGB + sample_weight + GroupKFold Platt [adversarial]", hgb_adv, y_adv, adv_names, adv_kinds, 0.90)

    # 3. Threshold sweep for winning compact Model A on adversarial eval
    print("\n--- Threshold sweep: Model A (Scaled 8-scalar LR) on adversarial eval ---")
    hard_mask = np.array(["hard_neg" in kind or "near_miss" in kind for kind in adv_kinds], dtype=bool)
    for thr in (0.50, 0.65, 0.75, 0.80, 0.85, 0.90, 0.95):
        tm = evaluate_router_detailed(scaled_adv, y_adv, threshold=thr, hard_neg_mask=hard_mask)
        print(
            f"  thr={thr:.2f} | fast_rate={tm['fast_path_rate']:.3f} | fp_prec={tm['fast_path_precision']:.3f} | "
            f"neg_fpr={tm['neg_fpr']:.3f} | hard_neg_fpr={tm['hard_neg_fpr']:.3f}"
        )

    # Print standardized feature weights for full transparency
    scaler: StandardScaler = scaled_pipe.named_steps["standardscaler"]
    lr: LogisticRegression = scaled_pipe.named_steps["logisticregression"]
    feat_names = ["top1_rrf", "top2_rrf", "rrf_margin", "top1_dense_sim", "bm25_hit", "service_match", "has_fatal", "has_exc"]
    print("\n--- Model A standardized coefficients ---")
    for name, coef_val, mean_val, scale_val in zip(feat_names, lr.coef_[0], scaler.mean_, scaler.scale_, strict=True):
        print(f"  {name:<16} coef={coef_val:+.4f}  (mean={mean_val:.4f}, scale={scale_val:.4f})")

    # Report pos_no_service_hint slice explicitly for service-dropout verification
    no_svc_mask = np.array([kind == "pos_no_service_hint" for kind in adv_kinds], dtype=bool)
    if np.any(no_svc_mask):
        cur_arbiter = SREJevArbiter(model_path=Path(settings.jev_model_path))
        if cur_arbiter.active_model is not None and cur_arbiter.active_model.feature_dim == SCALAR_FEATURE_COUNT:
            cur_probs = np.array(
                [cur_arbiter.active_model.predict_proba(x_adv_s[i]) for i in np.where(no_svc_mask)[0]]
            )
            cur_fast = int(np.sum(cur_probs >= 0.90))
            print(
                f"\n[Slice pos_no_service_hint @ thr=0.90] BEFORE ({cur_arbiter.active_model.version}): "
                f"fast={cur_fast}/{int(no_svc_mask.sum())} ({cur_fast / int(no_svc_mask.sum()):.3f}), "
                f"mean_prob={float(np.mean(cur_probs)):.3f}"
            )
        new_probs = scaled_adv[no_svc_mask]
        new_labels = y_adv[no_svc_mask]
        new_fast = int(np.sum(new_probs >= 0.90))
        new_fp = int(np.sum((new_probs >= 0.90) & (new_labels == 0)))
        print(
            f"[Slice pos_no_service_hint @ thr=0.90] AFTER  (scaled+service_dropout): "
            f"fast={new_fast}/{int(no_svc_mask.sum())} ({new_fast / int(no_svc_mask.sum()):.3f}), "
            f"false_fast={new_fp}, mean_prob={float(np.mean(new_probs)):.3f}, "
            f"aligned_pos={int(np.sum(new_labels == 1))}/{int(no_svc_mask.sum())}"
        )

    adv_metrics_90 = evaluate_router_detailed(scaled_adv, y_adv, threshold=0.90, hard_neg_mask=hard_mask)
    bench_metrics_90 = evaluate_router_detailed(scaled_bench, y_bench, threshold=0.90)
    if (
        args.save
        and adv_metrics_90["neg_fpr"] == 0.0
        and adv_metrics_90["hard_neg_fpr"] == 0.0
        and bench_metrics_90["neg_fpr"] == 0.0
    ):
        artifact = JevModelArtifact(
            version="v2.1-scaled-8-dropout",
            coef=[float(val) for val in lr.coef_[0]],
            intercept=float(lr.intercept_[0]),
            platt_a=s_a,
            platt_b=s_b,
            feature_dim=SCALAR_FEATURE_COUNT,
            scaler_mean=[float(val) for val in scaler.mean_],
            scaler_scale=[float(val) for val in scaler.scale_],
            metrics=adv_metrics_90,
        )
        target = Path(settings.jev_model_path)
        SREJevTrainer.save_artifact_atomic(artifact, target)
        SREJevArbiter(model_path=target).swap_model(artifact)
        print(f"\nSaved {artifact.version} to {target}")
    elif args.save:
        print(
            f"\nDid NOT save router_model.json: adv_neg_fpr={adv_metrics_90['neg_fpr']:.3f}, "
            f"adv_hard_neg_fpr={adv_metrics_90['hard_neg_fpr']:.3f}, "
            f"bench_neg_fpr={bench_metrics_90['neg_fpr']:.3f} (strict 0.000 gate)"
        )


if __name__ == "__main__":
    main()
