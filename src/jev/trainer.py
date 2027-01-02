"""SRE-Jev trainer with StandardScaler pipeline, leak-free OOF Platt calibration, and Atomic Shadow Swap."""

import inspect
import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import FEATURE_DIM

_feedback_lock = threading.Lock()
_LOGREG_USES_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def make_logistic_regression(
    *,
    alpha: float = 1.0,
    class_weight: str | None = "balanced",
    max_iter: int = 1000,
) -> LogisticRegression:
    """Create LogisticRegression compatible with both scikit-learn <1.9 (C=) and >=1.9/1.10+ (alpha=)."""
    if _LOGREG_USES_ALPHA:
        return LogisticRegression(alpha=alpha, class_weight=class_weight, max_iter=max_iter)
    c_val = 1.0 / max(1e-6, float(alpha))
    return LogisticRegression(C=c_val, class_weight=class_weight, max_iter=max_iter)


@dataclass(frozen=True)
class TrainingResult:
    """Summary returned after retraining and running the Atomic Shadow Swap validation gate."""

    swapped: bool
    version: str
    accuracy: float
    fast_path_error_rate: float
    reason: str


def clopper_pearson_upper_95(errors: int, total: int) -> float:
    """Return exact one-sided 95% upper confidence bound on FPR (exact for errors == 0)."""
    if total <= 0:
        return 1.0
    if errors <= 0:
        return round(1.0 - (0.05 ** (1.0 / total)), 4)
    if errors >= total:
        return 1.0
    # Conservative Wilson upper bound for k > 0 (avoids requiring scipy).
    z = 1.64485
    p_hat = errors / total
    denom = 1.0 + (z**2) / total
    center = p_hat + (z**2) / (2.0 * total)
    margin = z * float(np.sqrt((p_hat * (1.0 - p_hat) + (z**2) / (4.0 * total)) / total))
    return round(min(1.0, (center + margin) / denom), 4)


def select_conformal_thresholds(
    cal_probs: np.ndarray,
    cal_labels: np.ndarray,
    *,
    service_mismatch: np.ndarray | None = None,
    max_cal_fpr: float = 0.0,
) -> tuple[float, float, float]:
    """Select risk-controlled (tau_hi, tau_lo, fpr_upper_95) strictly on a held-out calibration split."""
    probs = np.asarray(cal_probs, dtype=np.float64)
    labels = np.asarray(cal_labels, dtype=int)
    mismatch = (
        np.zeros(len(labels), dtype=bool)
        if service_mismatch is None
        else (np.asarray(service_mismatch, dtype=np.float32) >= 0.5)
    )
    eligible = ~mismatch
    neg_scores = probs[(labels == 0) & eligible]
    pos_scores = probs[(labels == 1) & eligible]

    # Pick lowest tau_hi on a fine grid achieving empirical FPR <= max_cal_fpr on non-mismatched negatives.
    tau_hi = 0.99
    if len(neg_scores) > 0:
        for cand in np.linspace(0.50, 0.99, 50):
            fpr = float(np.mean(neg_scores >= cand))
            if fpr <= max_cal_fpr:
                tau_hi = round(float(cand), 2)
                break
        errors = int(np.sum(neg_scores >= tau_hi))
        upper_95 = clopper_pearson_upper_95(errors, len(neg_scores))
    else:
        upper_95 = 1.0

    # Lower uncertainty boundary for SAFE_ABSTAIN vs SLOW_PATH (below tau_hi).
    if len(pos_scores) > 0:
        tau_lo = round(min(tau_hi - 0.05, float(np.percentile(pos_scores, 5))), 2)
        tau_lo = max(0.05, tau_lo)
    else:
        tau_lo = 0.15
    return tau_hi, tau_lo, upper_95


def compute_ece(labels: np.ndarray, probs: np.ndarray, bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    if len(labels) == 0:
        return 0.0
    clipped = np.clip(probs, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = float(len(labels))
    ece = 0.0
    for idx in range(bins):
        low, high = edges[idx], edges[idx + 1]
        mask = (clipped >= low) & (clipped <= high if idx == bins - 1 else clipped < high)
        if np.any(mask):
            ece += (float(np.sum(mask)) / total) * abs(float(np.mean(labels[mask])) - float(np.mean(clipped[mask])))
    return ece


def evaluate_router_detailed(
    probs: np.ndarray,
    labels: np.ndarray,
    threshold: float | None = None,
    hard_neg_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Return balanced, safety-oriented router metrics including FPR on negatives and PR-AUC."""
    active_threshold = settings.jev_confidence_threshold if threshold is None else threshold
    labels_arr = np.asarray(labels, dtype=int)
    probs_arr = np.asarray(probs, dtype=np.float32)
    if len(labels_arr) == 0:
        return {
            "accuracy": 1.0,
            "balanced_accuracy": 1.0,
            "pr_auc": 1.0,
            "brier": 0.0,
            "ece": 0.0,
            "fast_path_rate": 0.0,
            "fast_path_precision": 1.0,
            "fast_path_error_rate": 0.0,
            "neg_fpr": 0.0,
            "hard_neg_fpr": 0.0,
        }

    preds_half = (probs_arr >= 0.5).astype(int)
    accuracy = float(np.mean(preds_half == labels_arr))
    has_both = len(np.unique(labels_arr)) >= 2
    balanced_acc = float(balanced_accuracy_score(labels_arr, preds_half)) if has_both else accuracy
    pr_auc = float(average_precision_score(labels_arr, probs_arr)) if has_both else 0.0
    brier = float(brier_score_loss(labels_arr, np.clip(probs_arr, 0.0, 1.0)))
    ece = compute_ece(labels_arr, probs_arr)

    fast_mask = probs_arr >= active_threshold
    fast_rate = float(np.mean(fast_mask))
    if np.any(fast_mask):
        fast_errors = float(np.sum(labels_arr[fast_mask] == 0))
        fast_count = float(np.sum(fast_mask))
        fast_error_rate = fast_errors / fast_count
        fast_precision = 1.0 - fast_error_rate
    else:
        fast_error_rate = 0.0
        fast_precision = 1.0

    neg_mask = labels_arr == 0
    neg_fpr = float(np.mean(fast_mask[neg_mask])) if np.any(neg_mask) else 0.0
    if hard_neg_mask is not None and np.any(hard_neg_mask & neg_mask):
        hard_neg_fpr = float(np.mean(fast_mask[hard_neg_mask & neg_mask]))
    else:
        hard_neg_fpr = neg_fpr

    return {
        "accuracy": round(accuracy, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier": round(brier, 4),
        "ece": round(ece, 4),
        "fast_path_rate": round(fast_rate, 4),
        "fast_path_precision": round(fast_precision, 4),
        "fast_path_error_rate": round(fast_error_rate, 4),
        "neg_fpr": round(neg_fpr, 4),
        "hard_neg_fpr": round(hard_neg_fpr, 4),
    }


class SREJevTrainer:
    """Trains calibrated SRE-Jev weights with StandardScaler + out-of-fold Platt scaling."""

    @staticmethod
    def _fit_platt_scaling(logits: np.ndarray, labels: np.ndarray, sample_weights: np.ndarray) -> tuple[float, float]:
        """Fit Platt sigmoid parameters (platt_a, platt_b) on out-of-fold logits."""
        calibrator = LogisticRegression(max_iter=500)
        calibrator.fit(logits.reshape(-1, 1), labels, sample_weight=sample_weights)
        return float(calibrator.coef_[0][0]), float(calibrator.intercept_[0])

    def train_artifact(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        sample_weights: np.ndarray | None = None,
        version: str | None = None,
        regularization_c: float = 0.1,
    ) -> JevModelArtifact:
        """Fit StandardScaler + balanced LogisticRegression + leak-free OOF Platt calibration."""
        weights = (
            np.ones(len(labels), dtype=np.float32)
            if sample_weights is None
            else np.asarray(sample_weights, dtype=np.float32)
        )
        labels_arr = np.asarray(labels, dtype=int)
        alpha = 1.0 / regularization_c
        pipeline = make_pipeline(
            StandardScaler(),
            make_logistic_regression(alpha=alpha, class_weight="balanced", max_iter=1000),
        )
        pipeline.fit(features, labels_arr, logisticregression__sample_weight=weights)
        scaler: StandardScaler = pipeline.named_steps["standardscaler"]
        base_clf: LogisticRegression = pipeline.named_steps["logisticregression"]

        _, class_counts = np.unique(labels_arr, return_counts=True)
        min_count = int(class_counts.min()) if len(class_counts) >= 2 else 0
        if min_count >= 2:
            n_splits = min(5, min_count)
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            oof_logits = cross_val_predict(
                make_pipeline(
                    StandardScaler(),
                    make_logistic_regression(alpha=alpha, class_weight="balanced", max_iter=1000),
                ),
                features,
                labels_arr,
                cv=cv,
                method="decision_function",
                params={"logisticregression__sample_weight": weights},
            )
            platt_a, platt_b = self._fit_platt_scaling(oof_logits, labels_arr, weights)
        else:
            platt_a, platt_b = 1.0, 0.0

        resolved_version = version or datetime.now(timezone.utc).strftime("v%Y%m%d%H%M%S")
        return JevModelArtifact(
            version=resolved_version,
            coef=[float(val) for val in base_clf.coef_[0]],
            intercept=float(base_clf.intercept_[0]),
            platt_a=platt_a,
            platt_b=platt_b,
            feature_dim=int(features.shape[1]) if features.ndim == 2 else FEATURE_DIM,
            scaler_mean=[float(val) for val in scaler.mean_],
            scaler_scale=[float(val) for val in scaler.scale_],
            embedding_model=settings.embedding_model,
        )

    @staticmethod
    def evaluate_router(
        artifact: JevModelArtifact,
        val_features: np.ndarray,
        val_labels: np.ndarray,
        threshold: float | None = None,
    ) -> tuple[float, float]:
        """Return (accuracy, fast_path_error_rate) on held-out validation samples."""
        if len(val_labels) == 0:
            return 1.0, 0.0
        active_threshold = settings.jev_confidence_threshold if threshold is None else threshold
        probs = np.array([artifact.predict_proba(row) for row in val_features], dtype=np.float32)
        metrics = evaluate_router_detailed(probs, val_labels, threshold=active_threshold)
        return metrics["accuracy"], metrics["fast_path_error_rate"]

    @staticmethod
    def save_artifact_atomic(artifact: JevModelArtifact, target_path: Path) -> None:
        """Atomically persist JSON model artifact using temp file + os.replace."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(artifact.to_dict(), indent=2), encoding="utf-8")
        os.replace(tmp_path, target_path)

    def retrain_and_shadow_swap(
        self,
        arbiter: SREJevArbiter,
        train_features: np.ndarray,
        train_labels: np.ndarray,
        val_features: np.ndarray,
        val_labels: np.ndarray,
        sample_weights: np.ndarray | None = None,
        threshold: float | None = None,
        max_fast_path_error_rate: float = 0.05,
        service_mismatch_col: np.ndarray | None = None,
    ) -> TrainingResult:
        """Train candidate model, gate on router validation metrics, and swap under RLock."""
        active_threshold = settings.jev_confidence_threshold if threshold is None else threshold
        candidate = self.train_artifact(train_features, train_labels, sample_weights=sample_weights)
        probs = np.array([candidate.predict_proba(row) for row in val_features], dtype=np.float32)
        metrics = evaluate_router_detailed(probs, val_labels, threshold=active_threshold)
        bal_accuracy = metrics["balanced_accuracy"]
        neg_fpr = metrics["neg_fpr"]
        fp_error_rate = metrics["fast_path_error_rate"]
        mismatch_fast = 0
        if service_mismatch_col is not None:
            mismatch_fast = int(
                np.sum((np.asarray(service_mismatch_col, dtype=np.float32) >= 0.5) & (probs >= active_threshold))
            )

        baseline_bal_accuracy = 0.0
        if arbiter.active_model is not None and arbiter.active_model.metrics:
            baseline_bal_accuracy = float(
                arbiter.active_model.metrics.get(
                    "balanced_accuracy",
                    arbiter.active_model.metrics.get("accuracy", 0.0),
                )
            )

        if mismatch_fast > 0:
            return TrainingResult(
                swapped=False,
                version=candidate.version,
                accuracy=round(bal_accuracy, 4),
                fast_path_error_rate=round(fp_error_rate, 4),
                reason="service_mismatch_fast_blocked",
            )
        if neg_fpr > max_fast_path_error_rate or fp_error_rate > max_fast_path_error_rate:
            return TrainingResult(
                swapped=False,
                version=candidate.version,
                accuracy=round(bal_accuracy, 4),
                fast_path_error_rate=round(fp_error_rate, 4),
                reason="fast_path_error_rate_exceeded",
            )
        if bal_accuracy < baseline_bal_accuracy:
            return TrainingResult(
                swapped=False,
                version=candidate.version,
                accuracy=round(bal_accuracy, 4),
                fast_path_error_rate=round(fp_error_rate, 4),
                reason="accuracy_regression",
            )

        finalized = JevModelArtifact(
            version=candidate.version,
            coef=candidate.coef,
            intercept=candidate.intercept,
            platt_a=candidate.platt_a,
            platt_b=candidate.platt_b,
            feature_dim=candidate.feature_dim,
            scaler_mean=candidate.scaler_mean,
            scaler_scale=candidate.scaler_scale,
            metrics=metrics,
            embedding_model=candidate.embedding_model,
        )
        self.save_artifact_atomic(finalized, arbiter.model_path)
        arbiter.swap_model(finalized)
        return TrainingResult(
            swapped=True,
            version=finalized.version,
            accuracy=round(bal_accuracy, 4),
            fast_path_error_rate=round(fp_error_rate, 4),
            reason="shadow_swap_accepted",
        )


def append_feedback_jsonl(feedback_path: str | Path, record: dict[str, Any]) -> None:
    """Append a single feedback record to JSONL dataset under a thread lock."""
    path = Path(feedback_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _feedback_lock, path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def count_feedback_jsonl(feedback_path: str | Path) -> int:
    """Count recorded feedback samples in JSONL dataset."""
    path = Path(feedback_path)
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


jev_trainer = SREJevTrainer()
