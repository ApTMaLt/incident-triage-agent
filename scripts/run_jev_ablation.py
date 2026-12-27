"""SRE-Jev v3 ablation: 11 orthogonal features, BM25 cosine backfill, split-conformal safety net."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.agent.tools import get_vector_store
from src.agent.tools.log_parser import strip_transport_wrappers
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import V3_SCALAR_FEATURE_COUNT, extract_retrieval_signals
from src.jev.trainer import (
    SREJevTrainer,
    clopper_pearson_upper_95,
    evaluate_router_detailed,
    select_conformal_thresholds,
)
from src.rag.retriever import RunbookRetriever

_V3_FEAT_NAMES = [
    "top1_rrf",
    "top2_rrf",
    "rrf_margin",
    "top1_dense_sim",
    "bm25_hit",
    "service_match",
    "has_fatal",
    "has_exc",
    "service_mismatch",
    "bm25_is_top1",
    "telemetry_grounded",
]


def _vectorize_v3(
    records: list[dict],
    retriever: RunbookRetriever,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str], list[str]]:
    vectors: list[np.ndarray] = []
    labels: list[int] = []
    weights: list[float] = []
    names: list[str] = []
    kinds: list[str] = []
    groups: list[str] = []

    for idx, rec in enumerate(records, 1):
        raw_log = str(rec.get("log") or "").strip()
        if not raw_log:
            continue
        query = strip_transport_wrappers(raw_log)
        svc = rec.get("service")
        result = retriever.retrieve(
            query=query,
            n_results=5 if rec.get("forced_source") else 2,
            preferred_service=svc if not rec.get("wrong_service_pair") else None,
        )
        matches = list(result.get("matches") or [])
        forced_src = rec.get("forced_source")
        if forced_src:
            # Place the designated wrong sibling candidate at rank 1 to capture authentic sibling-collision features.
            hit = [m for m in matches if str(m.get("source_file", "")) == forced_src]
            rest = [m for m in matches if str(m.get("source_file", "")) != forced_src]
            if not hit:
                continue
            matches = (hit + rest)[:2]
        sig = extract_retrieval_signals(
            query,
            matches,
            detected_service=svc,
            telemetry_grounded=bool(rec.get("telemetry_grounded", False)),
        )
        vectors.append(np.asarray(sig.as_list_v3(), dtype=np.float32))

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
        raw_src = str(rec.get("source") or f"grp:{idx}")
        groups.append(raw_src.split(":", 1)[1] if raw_src.startswith("runbook") and ":" in raw_src else raw_src)
        if idx % 400 == 0:
            print(f"  vectorized {idx}/{len(records)}...")
    return (
        np.vstack(vectors),
        np.asarray(labels, dtype=int),
        np.asarray(weights, dtype=np.float32),
        names,
        kinds,
        groups,
    )


def _apply_platt(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    return np.array([1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, a * float(v) + b)))) for v in logits], dtype=np.float32)


def load_feedback_records(feedback_path: Path) -> list[dict]:
    """Load sanitized operator feedback JSONL records with replay sample_weight=2.0."""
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


def main() -> None:
    """Train SRE-Jev v3 (11 features) with runbook-grouped calibration split and strict safety gates."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-feedback", action="store_true", help="Include replay feedback JSONL with sample_weight=2.0.")
    parser.add_argument("--save", action="store_true", help="Atomically save router_model.json if all strict gates pass.")
    args = parser.parse_args()

    project_root = Path(settings.project_root)
    pool_path = project_root / "data" / "external" / "jev_training_pool.jsonl"
    adv_path = project_root / "data" / "jev_adversarial_eval.json"

    pool_records = [json.loads(line) for line in pool_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.with_feedback:
        feedback_rows = load_feedback_records(Path(settings.jev_feedback_path))
        print(f"Loaded {len(feedback_rows)} replay feedback records")
        pool_records.extend(feedback_rows)
    adv_records = json.loads(adv_path.read_text(encoding="utf-8"))

    store = get_vector_store()
    retriever = RunbookRetriever(store=store)

    print(f"Vectorizing {len(pool_records)} v3 training/calibration rows...")
    x_all, y_all, w_all, _, kinds_all, groups_all = _vectorize_v3(pool_records, retriever)
    print(f"Pool matrix: {x_all.shape} | pos={int(y_all.sum())}, neg={int((y_all == 0).sum())}")

    # Dedicated runbook-grouped train/calibration split (80/20) for leak-free conformal thresholds.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, cal_idx = next(gss.split(x_all, y_all, groups=groups_all))
    x_tr, y_tr, w_tr = x_all[train_idx], y_all[train_idx], w_all[train_idx]
    x_cal, y_cal = x_all[cal_idx], y_all[cal_idx]

    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=1000),
    )
    pipe.fit(x_tr, y_tr, logisticregression__sample_weight=w_tr)
    cal_logits = pipe.decision_function(x_cal)
    platt = LogisticRegression(max_iter=500)
    platt.fit(cal_logits.reshape(-1, 1), y_cal)
    platt_a, platt_b = float(platt.coef_[0][0]), float(platt.intercept_[0])
    cal_probs = _apply_platt(cal_logits, platt_a, platt_b)

    tau_hi, tau_lo, cal_upper_95 = select_conformal_thresholds(
        cal_probs,
        y_cal,
        service_mismatch=x_cal[:, 8],
        max_cal_fpr=0.0,
    )
    cal_n_neg = int(np.sum((y_cal == 0) & (x_cal[:, 8] < 0.5)))
    # Notice: only save if strict gates pass; also report top calibration neg scores for transparency.
    cal_neg_idx = np.where((y_cal == 0) & (x_cal[:, 8] < 0.5))[0]
    if len(cal_neg_idx):
        top_cal_neg = sorted(cal_probs[cal_neg_idx], reverse=True)[:5]
        print(f"Top-5 calibration eligible neg probs: {[round(float(v), 3) for v in top_cal_neg]}")
    print(
        f"\nCalibration split (n={len(y_cal)}, eligible_neg={cal_n_neg}): "
        f"tau_hi={tau_hi:.2f}, tau_lo={tau_lo:.2f}, 95% Clopper-Pearson FPR upper={cal_upper_95:.4f}"
    )

    # Fit final production coefficients on full pool while keeping calibration-derived thresholds!
    final_pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=1000),
    )
    final_pipe.fit(x_all, y_all, logisticregression__sample_weight=w_all)
    scaler: StandardScaler = final_pipe.named_steps["standardscaler"]
    lr: LogisticRegression = final_pipe.named_steps["logisticregression"]

    print(f"\nVectorizing {len(adv_records)} held-out adversarial eval rows...")
    x_adv, y_adv, _, adv_names, adv_kinds, _ = _vectorize_v3(adv_records, retriever)
    adv_probs = _apply_platt(final_pipe.decision_function(x_adv), platt_a, platt_b)
    adv_mismatch = x_adv[:, 8] >= 0.5
    hard_mask = np.array(["hard_neg" in k or "near_miss" in k for k in adv_kinds], dtype=bool)
    # Effective FAST_PATH mask obeys hard safety net (service_mismatch == 0).
    effective_probs = np.where(adv_mismatch, 0.0, adv_probs)
    adv_m = evaluate_router_detailed(effective_probs, y_adv, threshold=tau_hi, hard_neg_mask=hard_mask)
    mismatch_fast = int(np.sum((adv_probs >= tau_hi) & adv_mismatch))
    adv_upper_95 = clopper_pearson_upper_95(int(np.sum((effective_probs >= tau_hi) & (y_adv == 0))), int(np.sum(y_adv == 0)))

    print(f"\n=== SRE-Jev v3-scaled-11-conformal [adversarial, tau_hi={tau_hi:.2f}, tau_lo={tau_lo:.2f}] ===")
    print(
        f"acc={adv_m['accuracy']:.3f} | bal_acc={adv_m['balanced_accuracy']:.3f} | pr_auc={adv_m['pr_auc']:.3f} | "
        f"brier={adv_m['brier']:.4f} | ece={adv_m['ece']:.4f} | fast={adv_m['fast_path_rate']:.3f} | "
        f"fp_prec={adv_m['fast_path_precision']:.3f} | neg_fpr={adv_m['neg_fpr']:.3f} | "
        f"hard_neg_fpr={adv_m['hard_neg_fpr']:.3f} | adv_95_upper={adv_upper_95:.4f} | raw_mismatch_fast={mismatch_fast}"
    )
    for idx in np.where((effective_probs >= tau_hi) & (y_adv == 0))[0]:
        print(f"  [FALSE_FAST] prob={effective_probs[idx]:.3f} | kind={adv_kinds[idx]} | {adv_names[idx]}")

    print("\n--- v3 standardized coefficients ---")
    for fname, c_val, m_val, s_val in zip(_V3_FEAT_NAMES, lr.coef_[0], scaler.mean_, scaler.scale_, strict=True):
        print(f"  {fname:<20} coef={c_val:+.4f}  (mean={m_val:.4f}, scale={s_val:.4f})")

    if args.save and adv_m["neg_fpr"] == 0.0 and adv_m["hard_neg_fpr"] == 0.0:
        artifact = JevModelArtifact(
            version="v3-scaled-11-conformal",
            coef=[float(v) for v in lr.coef_[0]],
            intercept=float(lr.intercept_[0]),
            platt_a=platt_a,
            platt_b=platt_b,
            feature_dim=V3_SCALAR_FEATURE_COUNT,
            scaler_mean=[float(v) for v in scaler.mean_],
            scaler_scale=[float(v) for v in scaler.scale_],
            metrics={**adv_m, "adv_fpr_upper_95": adv_upper_95},
            tau_hi=tau_hi,
            tau_lo=tau_lo,
            cal_fpr_upper_95=cal_upper_95,
        )
        target = Path(settings.jev_model_path)
        SREJevTrainer.save_artifact_atomic(artifact, target)
        SREJevArbiter(model_path=target).swap_model(artifact)
        print(f"\nSaved {artifact.version} to {target}")
    elif args.save:
        print(
            f"\nDid NOT save router_model.json: adv_neg_fpr={adv_m['neg_fpr']:.3f}, "
            f"adv_hard_neg_fpr={adv_m['hard_neg_fpr']:.3f}"
        )


if __name__ == "__main__":
    main()
