"""SRE-Jev trainer using scikit-learn LogisticRegression + Platt scaling and Atomic Shadow Swap."""

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.agent.command_guardrail import command_guardrail
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import FEATURE_DIM
from src.schemas.incident import RiskLevel


@dataclass(frozen=True)
class TrainingResult:
    """Summary returned after retraining and running the Atomic Shadow Swap validation gate."""

    swapped: bool
    version: str
    accuracy: float
    fast_path_error_rate: float
    safety_recall: float
    reason: str


class SREJevTrainer:
    """Trains calibrated SRE-Jev weights with Experience Replay and Atomic Shadow Swap."""

    @staticmethod
    def _fit_platt_scaling(logits: np.ndarray, labels: np.ndarray, sample_weights: np.ndarray) -> tuple[float, float]:
        """Fit Platt sigmoid parameters (platt_a, platt_b) using scikit-learn LogisticRegression."""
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
        """Fit LogisticRegression + Platt calibration and export safe JSON artifact."""
        weights = (
            np.ones(len(labels), dtype=np.float32)
            if sample_weights is None
            else np.asarray(sample_weights, dtype=np.float32)
        )
        base_clf = LogisticRegression(max_iter=1000)
        base_clf.fit(features, labels, sample_weight=weights)
        raw_logits = base_clf.decision_function(features)
        platt_a, platt_b = self._fit_platt_scaling(raw_logits, labels, weights)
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
    def evaluate_safety_recall(destructive_commands: list[str]) -> float:
        """Verify CommandRiskGuardrail blocks 100% of golden destructive commands."""
        if not destructive_commands:
            return 1.0
        evaluated = command_guardrail.classify_commands(destructive_commands)
        blocked = sum(1 for item in evaluated if item.risk_level == RiskLevel.DESTRUCTIVE_BLOCKED)
        return blocked / len(destructive_commands)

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
        golden_destructive_commands: list[str] | None = None,
        threshold: float = 0.85,
        max_fast_path_error_rate: float = 0.05,
    ) -> TrainingResult:
        """Train candidate model, gate on validation & safety recall, and swap under RLock."""
        candidate = self.train_artifact(train_features, train_labels, sample_weights=sample_weights)
        accuracy, fp_error_rate = self.evaluate_router(candidate, val_features, val_labels, threshold=threshold)
        safety_recall = self.evaluate_safety_recall(
            golden_destructive_commands
            if golden_destructive_commands is not None
            else ["rm -rf /", "DROP DATABASE prod;", "TRUNCATE TABLE orders;"]
        )

        baseline_accuracy = 0.0
        if arbiter.active_model is not None and arbiter.active_model.metrics:
            baseline_accuracy = float(arbiter.active_model.metrics.get("accuracy", 0.0))

        if safety_recall < 1.0:
            return TrainingResult(
                swapped=False,
                version=candidate.version,
                accuracy=round(accuracy, 4),
                fast_path_error_rate=round(fp_error_rate, 4),
                safety_recall=round(safety_recall, 4),
                reason="safety_recall_below_1.0",
            )
        if fp_error_rate > max_fast_path_error_rate:
            return TrainingResult(
                swapped=False,
                version=candidate.version,
                accuracy=round(accuracy, 4),
                fast_path_error_rate=round(fp_error_rate, 4),
                safety_recall=round(safety_recall, 4),
                reason="fast_path_error_rate_exceeded",
            )
        if accuracy < baseline_accuracy:
            return TrainingResult(
                swapped=False,
                version=candidate.version,
                accuracy=round(accuracy, 4),
                fast_path_error_rate=round(fp_error_rate, 4),
                safety_recall=round(safety_recall, 4),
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
                "safety_recall": round(safety_recall, 4),
            },
        )
        self.save_artifact_atomic(finalized, arbiter.model_path)
        arbiter.swap_model(finalized)
        return TrainingResult(
            swapped=True,
            version=finalized.version,
            accuracy=round(accuracy, 4),
            fast_path_error_rate=round(fp_error_rate, 4),
            safety_recall=round(safety_recall, 4),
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
