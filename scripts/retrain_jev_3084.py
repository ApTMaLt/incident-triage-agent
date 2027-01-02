"""Reproducible 3084d (full_q_no_rr) SRE-Jev trainer with --with-feedback and dual-gate Shadow Swap.

Both gates MUST pass before the target model JSON is atomically replaced:
  1. Local chronological calibration split: cal_fpr <= --max-cal-fpr and cal_mismatch_fast == 0
  2. Frozen global anchor split: anchor_fpr <= --max-anchor-fpr, anchor_wrb == 0, anchor_mismatch_fast == 0
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.config import settings  # noqa: E402
from src.jev.arbiter import JevModelArtifact  # noqa: E402
from src.jev.exemplar_memory import normalize_runbook_source  # noqa: E402
from src.jev.trainer import (  # noqa: E402
    SREJevTrainer,
    clopper_pearson_upper_95,
    evaluate_router_detailed,
    select_conformal_thresholds,
)

DEFAULT_OUT = REPO_ROOT / "data" / "jev_models" / "router_model_v9_lora.json"


@dataclass(frozen=True)
class GateSplit:
    """Feature matrix and evaluation metadata for a calibration or global anchor split."""

    features: np.ndarray
    labels: np.ndarray
    service_mismatch: np.ndarray | None = None
    top_sources: list[str] | None = None
    gold_sources: list[str] | None = None


@dataclass(frozen=True)
class DualGateResult:
    """Outcome of training + dual-gate validation for a 3084d candidate artifact."""

    swapped: bool
    reason: str
    failed_gates: tuple[str, ...]
    artifact: JevModelArtifact
    metrics: dict[str, Any]


def _load_split_npz(path: Path) -> GateSplit:
    if not path.is_file():
        raise FileNotFoundError(f"Split archive not found: {path}")
    data = np.load(path, allow_pickle=False)
    features = np.asarray(data["X"], dtype=np.float32)
    labels = np.asarray(data["y"], dtype=int)
    mismatch = np.asarray(data["service_mismatch"], dtype=np.float32) if "service_mismatch" in data else None
    top_sources = [str(v) for v in data["top_sources"].tolist()] if "top_sources" in data else None
    gold_sources = [str(v) for v in data["gold_sources"].tolist()] if "gold_sources" in data else None
    return GateSplit(
        features=features,
        labels=labels,
        service_mismatch=mismatch,
        top_sources=top_sources,
        gold_sources=gold_sources,
    )


def _count_wrb(split: GateSplit, preds: np.ndarray) -> int:
    if split.top_sources is None or split.gold_sources is None:
        return 0
    wrb = 0
    for idx, fire in enumerate(preds):
        if not fire:
            continue
        gold = normalize_runbook_source(split.gold_sources[idx])
        top = normalize_runbook_source(split.top_sources[idx])
        if gold and top != gold:
            wrb += 1
    return wrb


def _count_mismatch_fast(split: GateSplit, preds: np.ndarray) -> int:
    if split.service_mismatch is None:
        return 0
    mismatch_mask = np.asarray(split.service_mismatch, dtype=np.float32) >= 0.5
    return int(np.sum(mismatch_mask & preds))


def _load_feedback_summary(feedback_path: Path) -> tuple[int, int]:
    """Count usable positive/negative records in sanitized feedback_dataset.jsonl."""
    if not feedback_path.is_file():
        return 0, 0
    pos = neg = 0
    for line in feedback_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        helpful = bool(row.get("helpful", False))
        rb = normalize_runbook_source(row.get("runbook_source") or row.get("runbook_file"))
        if helpful and rb:
            pos += 1
        elif not helpful:
            neg += 1
    return pos, neg


def train_and_gate_3084(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    cal_split: GateSplit,
    anchor_split: GateSplit,
    *,
    out_path: Path,
    sample_weights: np.ndarray | None = None,
    feedback_features: np.ndarray | None = None,
    feedback_labels: np.ndarray | None = None,
    feedback_weights: np.ndarray | None = None,
    regularization_c: float = 0.2,
    max_cal_fpr: float = 0.01,
    max_anchor_fpr: float = 0.01,
    embedding_model: str | None = None,
    embedding_dim: int = 1024,
    min_dense_margin: float = 0.05,
    requires_onnx: bool = True,
    version: str | None = None,
) -> DualGateResult:
    """Fit full_q_no_rr linear router with OOF Platt scaling and enforce both cal and global anchor gates."""
    X_tr = np.asarray(train_features, dtype=np.float32)
    y_tr = np.asarray(train_labels, dtype=int)
    w_tr = (
        np.ones(len(y_tr), dtype=np.float32)
        if sample_weights is None
        else np.asarray(sample_weights, dtype=np.float32)
    )

    if feedback_features is not None and feedback_labels is not None and len(feedback_labels) > 0:
        X_fb = np.asarray(feedback_features, dtype=np.float32)
        y_fb = np.asarray(feedback_labels, dtype=int)
        w_fb = (
            np.full(len(y_fb), 2.0, dtype=np.float32)
            if feedback_weights is None
            else np.asarray(feedback_weights, dtype=np.float32)
        )
        X_tr = np.vstack([X_tr, X_fb])
        y_tr = np.concatenate([y_tr, y_fb])
        w_tr = np.concatenate([w_tr, w_fb])

    alpha = 1.0 / max(1e-6, float(regularization_c))
    pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=1000),
    )
    pipeline.fit(X_tr, y_tr, logisticregression__sample_weight=w_tr)
    scaler: StandardScaler = pipeline.named_steps["standardscaler"]
    clf: LogisticRegression = pipeline.named_steps["logisticregression"]

    _, counts = np.unique(y_tr, return_counts=True)
    min_count = int(counts.min()) if len(counts) >= 2 else 0
    if min_count >= 2:
        n_splits = min(5, min_count)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        oof_logits = cross_val_predict(
            make_pipeline(
                StandardScaler(),
                LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=1000),
            ),
            X_tr,
            y_tr,
            cv=cv,
            method="decision_function",
            params={"logisticregression__sample_weight": w_tr},
        )
        platt_a, platt_b = SREJevTrainer._fit_platt_scaling(oof_logits, y_tr, w_tr)
    else:
        platt_a, platt_b = 1.0, 0.0

    resolved_version = version or datetime.now(timezone.utc).strftime("v10_retrain_%Y%m%d%H%M%S")
    draft_artifact = JevModelArtifact(
        version=resolved_version,
        coef=[float(v) for v in clf.coef_[0]],
        intercept=float(clf.intercept_[0]),
        platt_a=platt_a,
        platt_b=platt_b,
        feature_dim=int(X_tr.shape[1]),
        scaler_mean=[float(v) for v in scaler.mean_],
        scaler_scale=[float(v) for v in scaler.scale_],
        embedding_model=embedding_model or settings.embedding_model,
        embedding_dim=int(embedding_dim),
        model_type="linear",
        min_dense_margin=float(min_dense_margin),
        pair_mode="full_q_no_rr",
        requires_onnx=bool(requires_onnx),
    )

    cal_probs = np.asarray([draft_artifact.predict_proba(row) for row in cal_split.features], dtype=np.float32)
    tau_hi, tau_lo, cal_upper_95 = select_conformal_thresholds(
        cal_probs,
        cal_split.labels,
        service_mismatch=cal_split.service_mismatch,
        max_cal_fpr=max_cal_fpr,
    )
    cal_preds = cal_probs >= tau_hi
    cal_metrics = evaluate_router_detailed(cal_probs, cal_split.labels, threshold=tau_hi)
    cal_mismatch_fast = _count_mismatch_fast(cal_split, cal_preds)

    anchor_probs = np.asarray([draft_artifact.predict_proba(row) for row in anchor_split.features], dtype=np.float32)
    anchor_preds = anchor_probs >= tau_hi
    anchor_metrics = evaluate_router_detailed(anchor_probs, anchor_split.labels, threshold=tau_hi)
    anchor_neg_mask = anchor_split.labels == 0
    anchor_neg_errors = int(np.sum(anchor_preds & anchor_neg_mask))
    anchor_neg_total = int(np.sum(anchor_neg_mask))
    anchor_upper_95 = clopper_pearson_upper_95(anchor_neg_errors, anchor_neg_total)
    anchor_wrb = _count_wrb(anchor_split, anchor_preds)
    anchor_mismatch_fast = _count_mismatch_fast(anchor_split, anchor_preds)

    failed_gates: list[str] = []
    if cal_metrics["neg_fpr"] > max_cal_fpr:
        failed_gates.append(f"cal_fpr_exceeded:{cal_metrics['neg_fpr']:.4f}>{max_cal_fpr:.4f}")
    if cal_mismatch_fast > 0:
        failed_gates.append(f"cal_service_mismatch_fast:{cal_mismatch_fast}")
    if anchor_metrics["neg_fpr"] > max_anchor_fpr:
        failed_gates.append(f"anchor_fpr_exceeded:{anchor_metrics['neg_fpr']:.4f}>{max_anchor_fpr:.4f}")
    if anchor_wrb > 0:
        failed_gates.append(f"anchor_wrb_nonzero:{anchor_wrb}")
    if anchor_mismatch_fast > 0:
        failed_gates.append(f"anchor_service_mismatch_fast:{anchor_mismatch_fast}")

    summary_metrics: dict[str, Any] = {
        "tau_hi": tau_hi,
        "tau_lo": tau_lo,
        "cal_fpr_upper_95": cal_upper_95,
        "cal_neg_fpr": cal_metrics["neg_fpr"],
        "cal_fast_path_rate": cal_metrics["fast_path_rate"],
        "cal_mismatch_fast": cal_mismatch_fast,
        "anchor_neg_fpr": anchor_metrics["neg_fpr"],
        "anchor_fpr_upper_95": anchor_upper_95,
        "anchor_wrb": anchor_wrb,
        "anchor_mismatch_fast": anchor_mismatch_fast,
        "balanced_accuracy": cal_metrics["balanced_accuracy"],
        "pr_auc": cal_metrics["pr_auc"],
    }
    artifact_metrics = {k: float(v) for k, v in summary_metrics.items() if isinstance(v, (int, float))}
    finalized = JevModelArtifact(
        version=draft_artifact.version,
        coef=draft_artifact.coef,
        intercept=draft_artifact.intercept,
        platt_a=draft_artifact.platt_a,
        platt_b=draft_artifact.platt_b,
        feature_dim=draft_artifact.feature_dim,
        scaler_mean=draft_artifact.scaler_mean,
        scaler_scale=draft_artifact.scaler_scale,
        metrics=artifact_metrics,
        tau_hi=tau_hi,
        tau_lo=tau_lo,
        cal_fpr_upper_95=cal_upper_95,
        embedding_model=draft_artifact.embedding_model,
        embedding_dim=draft_artifact.embedding_dim,
        model_type="linear",
        min_dense_margin=draft_artifact.min_dense_margin,
        pair_mode="full_q_no_rr",
        requires_onnx=draft_artifact.requires_onnx,
    )

    if failed_gates:
        return DualGateResult(
            swapped=False,
            reason=";".join(failed_gates),
            failed_gates=tuple(failed_gates),
            artifact=finalized,
            metrics=summary_metrics,
        )

    SREJevTrainer.save_artifact_atomic(finalized, out_path)
    return DualGateResult(
        swapped=True,
        reason="dual_gate_accepted",
        failed_gates=(),
        artifact=finalized,
        metrics=summary_metrics,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrain 3084d full_q_no_rr SRE-Jev with dual-gate Shadow Swap.")
    parser.add_argument("--train-npz", type=Path, required=True, help="NPZ with X (N, 3084), y (N,), optional sample_weights")
    parser.add_argument("--cal-npz", type=Path, required=True, help="Chronological local calibration split NPZ")
    parser.add_argument("--anchor-npz", type=Path, required=True, help="Frozen global anchor split NPZ")
    parser.add_argument("--with-feedback", action="store_true", help="Replay feedback features alongside base training pool")
    parser.add_argument("--feedback-npz", type=Path, default=None, help="Precomputed feedback feature NPZ (X, y, optional sample_weights)")
    parser.add_argument("--feedback-jsonl", type=Path, default=Path(settings.jev_feedback_path))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--c", type=float, default=0.2, help="Inverse L2 regularization strength C")
    parser.add_argument("--max-cal-fpr", type=float, default=0.01)
    parser.add_argument("--max-anchor-fpr", type=float, default=0.01)
    parser.add_argument("--embedding-model", type=str, default=settings.embedding_model)
    parser.add_argument("--embedding-dim", type=int, default=1024)
    parser.add_argument("--min-dense-margin", type=float, default=0.05)
    parser.add_argument("--no-requires-onnx", action="store_true")
    parser.add_argument("--version", type=str, default=None)
    args = parser.parse_args()

    train_data = np.load(args.train_npz, allow_pickle=False)
    train_features = np.asarray(train_data["X"], dtype=np.float32)
    train_labels = np.asarray(train_data["y"], dtype=int)
    sample_weights = (
        np.asarray(train_data["sample_weights"], dtype=np.float32) if "sample_weights" in train_data else None
    )

    cal_split = _load_split_npz(args.cal_npz)
    anchor_split = _load_split_npz(args.anchor_npz)

    fb_x: np.ndarray | None = None
    fb_y: np.ndarray | None = None
    fb_w: np.ndarray | None = None
    if args.with_feedback:
        pos_n, neg_n = _load_feedback_summary(args.feedback_jsonl)
        print(f"Feedback JSONL summary ({args.feedback_jsonl}): usable pos={pos_n}, neg={neg_n}")
        if args.feedback_npz is not None:
            if not args.feedback_npz.is_file():
                raise FileNotFoundError(f"Feedback NPZ not found: {args.feedback_npz}")
            fb_data = np.load(args.feedback_npz, allow_pickle=False)
            fb_x = np.asarray(fb_data["X"], dtype=np.float32)
            fb_y = np.asarray(fb_data["y"], dtype=int)
            fb_w = np.asarray(fb_data["sample_weights"], dtype=np.float32) if "sample_weights" in fb_data else None
        elif pos_n + neg_n > 0:
            raise ValueError(
                "--with-feedback found usable JSONL feedback rows; pass --feedback-npz with precomputed "
                "3084d vectors matching --embedding-model to prevent silent encoder skew."
            )

    result = train_and_gate_3084(
        train_features,
        train_labels,
        cal_split,
        anchor_split,
        out_path=args.out,
        sample_weights=sample_weights,
        feedback_features=fb_x,
        feedback_labels=fb_y,
        feedback_weights=fb_w,
        regularization_c=args.c,
        max_cal_fpr=args.max_cal_fpr,
        max_anchor_fpr=args.max_anchor_fpr,
        embedding_model=args.embedding_model,
        embedding_dim=args.embedding_dim,
        min_dense_margin=args.min_dense_margin,
        requires_onnx=not args.no_requires_onnx,
        version=args.version,
    )
    print(json.dumps({"swapped": result.swapped, "reason": result.reason, "metrics": result.metrics}, indent=2))
    return 0 if result.swapped else 2


if __name__ == "__main__":
    raise SystemExit(main())
