"""SRE-Jev trainer using scikit-learn LogisticRegression + Platt scaling and Atomic Shadow Swap."""

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import FEATURE_DIM


@dataclass(frozen=True)
class TrainingResult:
    """Summary returned after retraining and running the Atomic Shadow Swap validation gate."""

    swapped: bool
    version: str
    accuracy: float
    fast_path_error_rate: float
    reason: str


class SREJevTrainer:
    """Trains calibrated SRE-Jev weights with out-of-fold Platt scaling and Atomic Shadow Swap."""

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
    ) -> JevModelArtifact:
        """Fit LogisticRegression + leak-free out-of-fold Platt calibration and export safe JSON artifact."""
        weights = (
            np.ones(len(labels), dtype=np.float32)
            if sample_weights is None
            else np.asarray(sample_weights, dtype=np.float32)
        )
        labels_arr = np.asarray(labels, dtype=int)
        base_clf = LogisticRegression(max_iter=1000)
        base_clf.fit(features, labels_arr, sample_weight=weights)

        _, class_counts = np.unique(labels_arr, return_counts=True)
        min_count = int(class_counts.min()) if len(class_counts) >= 2 else 0
        if min_count >= 2:
            n_splits = min(5, min_count)
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            oof_logits = cross_val_predict(
                LogisticRegression(max_iter=1000),
                features,
                labels_arr,
                cv=cv,
                method="decision_function",
                params={"sample_weight": weights},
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
        )

    @staticmethod
    def evaluate_router(
        artifact: JevModelArtifact,
        val_features: np.ndarray,
        val_labels: np.ndarray,
        threshold: float = 0.85,
    ) -> tuple[float, float]:
        """Return (accuracy, fast_path_error_rate) on held-out validation samples."""
        if len(val_labels) == 0:
            return 1.0, 0.0
        probs = np.array([artifact.predict_proba(row) for row in val_features], dtype=np.float32)
        preds = (probs >= 0.5).astype(int)
        accuracy = float(np.mean(preds == val_labels))

        fast_mask = probs >= threshold
        if np.any(fast_mask):
            fast_errors = np.sum(val_labels[fast_mask] == 0)
            fast_path_error_rate = float(fast_errors / np.sum(fast_mask))
        else:
            fast_path_error_rate = 0.0
        return accuracy, fast_path_error_rate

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
        threshold: float = 0.85,
        max_fast_path_error_rate: float = 0.05,
    ) -> TrainingResult:
        """Train candidate model, gate on router validation metrics, and swap under RLock."""
        candidate = self.train_artifact(train_features, train_labels, sample_weights=sample_weights)
        accuracy, fp_error_rate = self.evaluate_router(candidate, val_features, val_labels, threshold=threshold)

        baseline_accuracy = 0.0
        if arbiter.active_model is not None and arbiter.active_model.metrics:
            baseline_accuracy = float(arbiter.active_model.metrics.get("accuracy", 0.0))

        if fp_error_rate > max_fast_path_error_rate:
            return TrainingResult(
                swapped=False,
                version=candidate.version,
                accuracy=round(accuracy, 4),
                fast_path_error_rate=round(fp_error_rate, 4),
                reason="fast_path_error_rate_exceeded",
            )
        if accuracy < baseline_accuracy:
            return TrainingResult(
                swapped=False,
                version=candidate.version,
                accuracy=round(accuracy, 4),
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
            metrics={
                "accuracy": round(accuracy, 4),
                "fast_path_error_rate": round(fp_error_rate, 4),
            },
        )
        self.save_artifact_atomic(finalized, arbiter.model_path)
        arbiter.swap_model(finalized)
        return TrainingResult(
            swapped=True,
            version=finalized.version,
            accuracy=round(accuracy, 4),
            fast_path_error_rate=round(fp_error_rate, 4),
            reason="shadow_swap_accepted",
        )


def append_feedback_jsonl(feedback_path: str | Path, record: dict[str, Any]) -> None:
    """Append a single feedback record to JSONL dataset."""
    path = Path(feedback_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def count_feedback_jsonl(feedback_path: str | Path) -> int:
    """Count recorded feedback samples in JSONL dataset."""
    path = Path(feedback_path)
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


jev_trainer = SREJevTrainer()
