"""SRE-Jev calibrated CPU decision arbiter with safe JSON weights, scaling, and fail-safe SLA timeout."""

import json
import logging
import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.agent.command_extractor import extract_fenced_commands
from src.agent.report_builder import finalize_report
from src.core.config import settings
from src.jev.exemplar_memory import ExemplarMemory, normalize_runbook_source
from src.jev.features import (
    EMBEDDING_DIM,
    SCALAR_FEATURE_COUNT,
    V3_SCALAR_FEATURE_COUNT,
    V4_NO_EXEMPLAR_FEATURE_COUNT,
    V4_RERANK_FEATURE_COUNT,
    V4_SCALAR_FEATURE_COUNT,
    AuxRoutingSignals,
    RetrievalSignals,
    build_feature_vector,
    build_pair_feature_vector,
)
from src.schemas.incident import ExecutionRoute, IncidentReport, RiskLevel

logger = logging.getLogger(__name__)

_STEP_RE = re.compile(r"^\s*(?:\d+[\.\)]|-)\s+(.+)$", re.MULTILINE)


def _is_strictly_newer(ts_a: str, ts_b: str) -> bool:
    """Return True when ISO-8601 timestamp ts_a is strictly later than ts_b."""
    if not ts_a or not ts_b:
        return False
    try:
        a = datetime.fromisoformat(ts_a.strip().replace("Z", "+00:00"))
        b = datetime.fromisoformat(ts_b.strip().replace("Z", "+00:00"))
        if a.tzinfo is None:
            a = a.replace(tzinfo=timezone.utc)
        if b.tzinfo is None:
            b = b.replace(tzinfo=timezone.utc)
        return a > b
    except ValueError:
        return False
_SCALAR_DIMS = frozenset(
    {
        SCALAR_FEATURE_COUNT,
        V3_SCALAR_FEATURE_COUNT,
        V4_NO_EXEMPLAR_FEATURE_COUNT,
        V4_SCALAR_FEATURE_COUNT,
        V4_RERANK_FEATURE_COUNT,
    }
)


def _extract_model_features(
    model: "JevModelArtifact",
    embedding: list[float] | np.ndarray,
    signals: RetrievalSignals,
    doc_embedding: list[float] | np.ndarray | None,
) -> np.ndarray | None:
    """Build feature vector for active pair_mode (prod) or legacy scalar/vector artifacts (unit tests)."""
    if model.pair_mode:
        if doc_embedding is None:
            return None
        return build_pair_feature_vector(embedding, doc_embedding, signals, model.pair_mode)
    scalar_dispatch = {
        V4_RERANK_FEATURE_COUNT: signals.as_list_v4_rerank,
        V4_SCALAR_FEATURE_COUNT: signals.as_list_v4,
        V4_NO_EXEMPLAR_FEATURE_COUNT: signals.as_list_v4_no_exemplar,
        V3_SCALAR_FEATURE_COUNT: signals.as_list_v3,
        SCALAR_FEATURE_COUNT: signals.as_list,
    }
    builder = scalar_dispatch.get(model.feature_dim)
    if builder is not None:
        return np.asarray(builder(), dtype=np.float32)
    return build_feature_vector(embedding, signals)


@dataclass(frozen=True)
class JevModelArtifact:
    """JSON-serializable standardized linear + Platt scaling model parameters (no pickle!)."""

    version: str
    coef: list[float]
    intercept: float
    platt_a: float = 1.0
    platt_b: float = 0.0
    feature_dim: int = SCALAR_FEATURE_COUNT
    scaler_mean: list[float] | None = None
    scaler_scale: list[float] | None = None
    metrics: dict[str, float] | None = None
    tau_hi: float | None = None
    tau_lo: float | None = None
    cal_fpr_upper_95: float | None = None
    embedding_model: str | None = None
    embedding_dim: int | None = None
    model_type: str = "linear"
    mlp_w1: list[list[float]] | None = None
    mlp_b1: list[float] | None = None
    mlp_w2: list[float] | None = None
    mlp_b2: float | None = None
    min_dense_margin: float = 0.03
    uses_reranker: bool = False
    pair_mode: str | None = None
    requires_onnx: bool = False
    runbook_bg_stats: dict[str, list[float]] | None = None
    tau_assist: float | None = None
    zcol_gate: dict[str, float] | None = None

    @property
    def requires_reranker(self) -> bool:
        """Return True when the artifact expects a live cross-encoder rerank_score feature."""
        if self.pair_mode in {"pair_no_rr", "full_q_no_rr"}:
            return False
        return bool(
            self.uses_reranker
            or self.feature_dim == V4_RERANK_FEATURE_COUNT
            or float((self.metrics or {}).get("uses_reranker", 0.0)) >= 0.5
        )

    def _standardize(self, features: np.ndarray) -> np.ndarray:
        """Apply stored z-score standardization when scaler parameters are present."""
        if self.scaler_mean is None or self.scaler_scale is None:
            return features
        mean = np.asarray(self.scaler_mean, dtype=np.float32)
        scale = np.asarray(self.scaler_scale, dtype=np.float32)
        if mean.size != features.size or scale.size != features.size:
            raise ValueError(f"Scaler dim mismatch: expected {features.size}, got mean={mean.size} scale={scale.size}")
        safe_scale = np.where(np.abs(scale) < 1e-8, 1.0, scale)
        return (features - mean) / safe_scale

    def raw_logit(self, features: np.ndarray) -> float:
        """Compute uncalibrated model logit for either linear or shallow ReLU MLP artifact."""
        scaled = self._standardize(np.asarray(features, dtype=np.float32))
        if (
            self.model_type == "mlp"
            and self.mlp_w1 is not None
            and self.mlp_b1 is not None
            and self.mlp_w2 is not None
            and self.mlp_b2 is not None
        ):
            w1 = np.asarray(self.mlp_w1, dtype=np.float32)
            b1 = np.asarray(self.mlp_b1, dtype=np.float32)
            w2 = np.asarray(self.mlp_w2, dtype=np.float32)
            if w1.shape[0] != scaled.size:
                raise ValueError(f"MLP input dim mismatch: expected {w1.shape[0]}, got {scaled.size}")
            hidden = np.maximum(0.0, scaled @ w1 + b1)
            return float(np.dot(hidden, w2) + self.mlp_b2)
        weights = np.asarray(self.coef, dtype=np.float32)
        if weights.size != scaled.size:
            raise ValueError(f"Feature dim mismatch: expected {weights.size}, got {scaled.size}")
        return float(np.dot(weights, scaled) + self.intercept)

    def predict_calibrated_logit(self, features: np.ndarray) -> float:
        """Compute Platt-calibrated logit before sigmoid."""
        return float(self.platt_a * self.raw_logit(features) + self.platt_b)

    def predict_zcol_assist_proba(self, calibrated_logit: float, z_col: float) -> float | None:
        """Compute optional 2-feature gray-zone gate probability from [v10_logit, z_col] (0ms CPU)."""
        gate = self.zcol_gate
        if not gate:
            return None
        std_v10 = max(1e-6, float(gate.get("std_v10", 1.0)))
        std_z = max(1e-6, float(gate.get("std_zcol", 1.0)))
        sv = (float(calibrated_logit) - float(gate.get("mean_v10", 0.0))) / std_v10
        sz = (float(z_col) - float(gate.get("mean_zcol", 0.0))) / std_z
        raw = float(gate.get("w_v10", 0.0)) * sv + float(gate.get("w_zcol", 0.0)) * sz + float(gate.get("b", 0.0))
        clamped = max(-30.0, min(30.0, raw))
        return 1.0 / (1.0 + math.exp(-clamped))

    def predict_proba(self, features: np.ndarray) -> float:
        """Compute calibrated positive probability in [0.0, 1.0] via raw logit + Platt sigmoid."""
        calibrated_logit = self.predict_calibrated_logit(features)
        clamped = max(-30.0, min(30.0, calibrated_logit))
        return 1.0 / (1.0 + math.exp(-clamped))

    def to_dict(self) -> dict[str, Any]:
        """Serialize artifact to plain JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "version": self.version,
            "model_type": self.model_type,
            "coef": self.coef,
            "intercept": self.intercept,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
            "feature_dim": self.feature_dim,
            "metrics": self.metrics or {},
        }
        if self.scaler_mean is not None and self.scaler_scale is not None:
            payload["scaler_mean"] = self.scaler_mean
            payload["scaler_scale"] = self.scaler_scale
        if self.tau_hi is not None:
            payload["tau_hi"] = self.tau_hi
        if self.tau_lo is not None:
            payload["tau_lo"] = self.tau_lo
        if self.cal_fpr_upper_95 is not None:
            payload["cal_fpr_upper_95"] = self.cal_fpr_upper_95
        if self.embedding_model is not None:
            payload["embedding_model"] = self.embedding_model
        if self.embedding_dim is not None:
            payload["embedding_dim"] = self.embedding_dim
        if self.model_type == "mlp" and self.mlp_w1 is not None:
            payload["mlp_w1"] = self.mlp_w1
            payload["mlp_b1"] = self.mlp_b1
            payload["mlp_w2"] = self.mlp_w2
            payload["mlp_b2"] = self.mlp_b2
        if self.feature_dim >= V4_NO_EXEMPLAR_FEATURE_COUNT:
            payload["min_dense_margin"] = self.min_dense_margin
        if self.requires_reranker:
            payload["uses_reranker"] = True
        if self.pair_mode:
            payload["pair_mode"] = self.pair_mode
        if self.requires_onnx:
            payload["requires_onnx"] = True
        if self.runbook_bg_stats is not None:
            payload["runbook_bg_stats"] = self.runbook_bg_stats
        if self.tau_assist is not None:
            payload["tau_assist"] = self.tau_assist
        if self.zcol_gate is not None:
            payload["zcol_gate"] = self.zcol_gate
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "JevModelArtifact":
        """Validate and load artifact from JSON dictionary."""
        coef = [float(value) for value in (payload.get("coef") or [])]
        raw_mean = payload.get("scaler_mean")
        raw_scale = payload.get("scaler_scale")
        model_type = str(payload.get("model_type") or "linear")
        raw_w1 = payload.get("mlp_w1")
        raw_b1 = payload.get("mlp_b1")
        raw_w2 = payload.get("mlp_w2")
        return cls(
            version=str(payload.get("version", "v1")),
            coef=coef,
            intercept=float(payload.get("intercept", 0.0)),
            platt_a=float(payload.get("platt_a", 1.0)),
            platt_b=float(payload.get("platt_b", 0.0)),
            feature_dim=int(payload.get("feature_dim", len(coef))),
            scaler_mean=[float(val) for val in raw_mean] if raw_mean is not None else None,
            scaler_scale=[float(val) for val in raw_scale] if raw_scale is not None else None,
            metrics={str(key): float(val) for key, val in (payload.get("metrics") or {}).items()},
            tau_hi=float(payload["tau_hi"]) if payload.get("tau_hi") is not None else None,
            tau_lo=float(payload["tau_lo"]) if payload.get("tau_lo") is not None else None,
            cal_fpr_upper_95=(
                float(payload["cal_fpr_upper_95"]) if payload.get("cal_fpr_upper_95") is not None else None
            ),
            embedding_model=str(payload["embedding_model"]).strip() if payload.get("embedding_model") else None,
            embedding_dim=int(payload["embedding_dim"]) if payload.get("embedding_dim") is not None else None,
            model_type=model_type,
            mlp_w1=[[float(x) for x in row] for row in raw_w1] if raw_w1 is not None else None,
            mlp_b1=[float(x) for x in raw_b1] if raw_b1 is not None else None,
            mlp_w2=[float(x) for x in raw_w2] if raw_w2 is not None else None,
            mlp_b2=float(payload["mlp_b2"]) if payload.get("mlp_b2") is not None else None,
            min_dense_margin=float(payload.get("min_dense_margin", 0.03)),
            uses_reranker=bool(payload.get("uses_reranker", False)),
            pair_mode=str(payload["pair_mode"]).strip() if payload.get("pair_mode") else None,
            requires_onnx=bool(payload.get("requires_onnx", False)),
            runbook_bg_stats=(
                {str(k): [float(v[0]), float(v[1])] for k, v in payload["runbook_bg_stats"].items() if isinstance(v, list) and len(v) >= 2}
                if isinstance(payload.get("runbook_bg_stats"), dict)
                else None
            ),
            tau_assist=float(payload["tau_assist"]) if payload.get("tau_assist") is not None else None,
            zcol_gate=(
                {str(k): float(v) for k, v in payload["zcol_gate"].items()}
                if isinstance(payload.get("zcol_gate"), dict)
                else None
            ),
        )


@dataclass(frozen=True)
class RouteDecision:
    """Routing verdict returned by SREJevArbiter."""

    route: str
    confidence: float
    reason: str
    agreement_passed: bool


class SREJevArbiter:
    """System-1 CPU router gating FAST_PATH vs SLOW_PATH with strict SLA timeout and fail-safe."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        exemplar_memory: ExemplarMemory | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._model_path = Path(model_path if model_path is not None else settings.jev_model_path)
        if exemplar_memory is not None:
            self._exemplar_memory: ExemplarMemory | None = exemplar_memory
        elif settings.jev_exemplar_enabled:
            default_ex_path = (
                self._model_path.parent / "exemplar_memory.json"
                if model_path is not None
                else Path(settings.jev_exemplar_path)
            )
            self._exemplar_memory = ExemplarMemory(default_ex_path)
        else:
            self._exemplar_memory = None
        self._model: JevModelArtifact | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._load_if_exists()

    @property
    def exemplar_memory(self) -> ExemplarMemory | None:
        """Return attached non-parametric ExemplarMemory store (or None)."""
        return self._exemplar_memory

    def _get_executor(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sre_jev")
            return self._executor

    def close(self) -> None:
        """Shut down background scoring executor if created."""
        with self._lock:
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def _load_if_exists(self) -> None:
        if not self._model_path.exists():
            return
        try:
            payload = json.loads(self._model_path.read_text(encoding="utf-8"))
            artifact = JevModelArtifact.from_dict(payload)
            with self._lock:
                self._model = artifact
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load SRE-Jev JSON model from %s: %s", self._model_path, exc)

    def swap_model(self, artifact: JevModelArtifact) -> None:
        """Atomically replace active model artifact under RLock."""
        with self._lock:
            self._model = artifact

    @property
    def active_model(self) -> JevModelArtifact | None:
        """Return active loaded model artifact (or None)."""
        with self._lock:
            return self._model

    @property
    def model_path(self) -> Path:
        """Return configured JSON model path."""
        return self._model_path

    def _check_exemplar_memory(
        self,
        embedding: list[float] | np.ndarray,
        signals: RetrievalSignals,
        *,
        top_source: str | None = None,
        detected_service: str | None = None,
        fingerprint: dict[str, Any] | None = None,
    ) -> RouteDecision | None:
        """Evaluate non-parametric kNN exemplar layer after service_mismatch check and before LR."""
        if not settings.jev_exemplar_enabled or self._exemplar_memory is None or len(self._exemplar_memory) == 0:
            return None
        if not top_source or signals.service_mismatch >= 0.5:
            return None
        arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
        expected_dim = self._exemplar_memory.embedding_dim or EMBEDDING_DIM
        if arr.size != expected_dim or self._exemplar_memory.model_mismatch:
            return None

        match = self._exemplar_memory.lookup(
            arr,
            detected_service=detected_service,
            fingerprint=fingerprint,
            top_source=top_source,
        )
        if match is None:
            return None
        sim_thr = settings.jev_exemplar_sim_threshold
        margin_thr = settings.jev_exemplar_margin
        top_name = normalize_runbook_source(top_source)
        pos_name = normalize_runbook_source(match.best_pos_source)
        neg_name = normalize_runbook_source(match.best_neg_source)

        # Any human negative targeting THIS runbook (top_name) always blocks fail-closed,
        # so an older 👎 on another runbook can never mask a newer 👎 on top_name.
        if match.same_source_neg_sim >= sim_thr and (match.best_pos_sim - match.same_source_neg_sim) < margin_thr:
            return RouteDecision(
                route="SAFE_ABSTAIN",
                confidence=round(match.same_source_neg_sim, 4),
                reason="negative_exemplar_blocked",
                agreement_passed=False,
            )

        # Allow a newer human confirmation of a DIFFERENT runbook (top_name) to supersede an older
        # human 👎 recorded against the wrong runbook (e.g. 👎 runbook_A -> 👍 runbook_B), even on
        # slightly imperfect paraphrases (e.g. pos=0.94 vs old neg=0.96).
        # Same-runbook negatives, newer/equal sibling negatives, and closer teacher_expanded moats
        # always remain fail-closed.
        neg_superseded_by_human_correction = (
            bool(neg_name)
            and neg_name != top_name
            and pos_name == top_name
            and match.best_pos_origin != "teacher_expanded"
            and match.best_neg_origin != "teacher_expanded"
            and match.best_pos_sim >= sim_thr
            and _is_strictly_newer(match.best_pos_timestamp, match.best_neg_timestamp)
        )

        # Competing/stronger negative exemplar blocks FAST_PATH unless superseded above.
        if (
            not neg_superseded_by_human_correction
            and match.best_neg_sim >= sim_thr
            and (match.best_pos_sim - match.best_neg_sim) < margin_thr
        ):
            return RouteDecision(
                route="SAFE_ABSTAIN",
                confidence=round(match.best_neg_sim, 4),
                reason="negative_exemplar_blocked",
                agreement_passed=False,
            )
        margin_ok = (match.best_pos_sim - match.best_neg_sim) >= margin_thr or neg_superseded_by_human_correction
        if match.best_pos_sim >= sim_thr and margin_ok and pos_name == top_name:
            min_approvals = max(1, int(getattr(settings, "jev_exemplar_min_approvals", 2) or 2))
            trusted_for_fast_path = (
                match.best_pos_verified or match.best_pos_approvals >= min_approvals
            ) and match.best_pos_demotions == 0
            if trusted_for_fast_path:
                return RouteDecision(
                    route="FAST_PATH",
                    confidence=round(match.best_pos_sim, 4),
                    reason="exemplar_memory_match",
                    agreement_passed=True,
                )
            return RouteDecision(
                route="FAST_ASSIST",
                confidence=round(match.best_pos_sim, 4),
                reason="exemplar_pending_second_approval",
                agreement_passed=True,
            )
        return None

    def _score_sync(
        self,
        embedding: list[float] | np.ndarray,
        signals: RetrievalSignals,
        *,
        top_source: str | None = None,
        detected_service: str | None = None,
        doc_embedding: list[float] | np.ndarray | None = None,
        aux_signals: AuxRoutingSignals | None = None,
        exemplar_embedding: list[float] | np.ndarray | None = None,
        fingerprint: dict[str, Any] | None = None,
    ) -> RouteDecision:
        # Hard safety nets: never auto-route on service mismatch, unmatched config drift, or upstream cascade.
        if aux_signals is not None and aux_signals.has_unmatched_config_drift >= 0.5:
            return RouteDecision(
                route="SAFE_ABSTAIN",
                confidence=0.0,
                reason="config_drift_unmatched_blocked",
                agreement_passed=False,
            )
        if aux_signals is not None and aux_signals.cascade_upstream_detected >= 0.5:
            return RouteDecision(
                route="SAFE_ABSTAIN",
                confidence=0.0,
                reason="cascade_upstream_blocked",
                agreement_passed=False,
            )
        if signals.service_mismatch >= 0.5:
            confidence = 0.0
            with self._lock:
                model = self._model
            if model is not None:
                feats = _extract_model_features(model, embedding, signals, doc_embedding)
                if feats is not None:
                    confidence = model.predict_proba(feats)
            return RouteDecision(
                route="SAFE_ABSTAIN",
                confidence=round(confidence, 4),
                reason="service_mismatch_blocked",
                agreement_passed=False,
            )

        # Layer 2: Instant 1-shot non-parametric Exemplar Memory (zero retraining, zero dilution).
        ex_vec = exemplar_embedding if exemplar_embedding is not None else embedding
        exemplar_decision = self._check_exemplar_memory(
            ex_vec,
            signals,
            top_source=top_source,
            detected_service=detected_service,
            fingerprint=fingerprint,
        )
        if exemplar_decision is not None:
            return exemplar_decision

        with self._lock:
            model = self._model
        if model is None:
            return RouteDecision(route="SLOW_PATH", confidence=0.0, reason="model_not_loaded", agreement_passed=False)

        # Fail safe if a vector-backed artifact was trained on a different embedding model or requires local ONNX.
        if model.feature_dim not in _SCALAR_DIMS and model.embedding_model:
            if model.embedding_model != settings.embedding_model:
                logger.warning(
                    "SRE-Jev embedding_model mismatch (%s != %s); failing safe to SLOW_PATH",
                    model.embedding_model,
                    settings.embedding_model,
                )
                return RouteDecision(
                    route="SLOW_PATH",
                    confidence=0.0,
                    reason="embedding_model_mismatch",
                    agreement_passed=False,
                )
        if model.requires_onnx and not settings.embedding_onnx_path.strip():
            logger.warning(
                "SRE-Jev artifact %s requires EMBEDDING_ONNX_PATH; failing safe to SLOW_PATH",
                model.version,
            )
            return RouteDecision(
                route="SLOW_PATH",
                confidence=0.0,
                reason="embedding_model_mismatch",
                agreement_passed=False,
            )

        features = _extract_model_features(model, embedding, signals, doc_embedding)
        if features is None:
            return RouteDecision(
                route="SLOW_PATH",
                confidence=0.0,
                reason="missing_doc_embedding",
                agreement_passed=False,
            )
        cal_logit = model.predict_calibrated_logit(features)
        confidence = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, cal_logit))))

        active_tau_hi = model.tau_hi if model.tau_hi is not None else settings.jev_confidence_threshold
        agreement_passed = (signals.bm25_hit >= 0.5) or (signals.rrf_margin >= settings.effective_min_rrf_margin)
        if model.pair_mode or model.feature_dim >= V4_NO_EXEMPLAR_FEATURE_COUNT:
            agreement_passed = agreement_passed or (signals.top1_top2_dense_margin >= model.min_dense_margin)
        if confidence >= active_tau_hi and agreement_passed:
            return RouteDecision(
                route="FAST_PATH",
                confidence=round(confidence, 4),
                reason="calibrated_confidence_and_rrf_agreement",
                agreement_passed=True,
            )
        active_tau_assist = (
            model.tau_assist if model.tau_assist is not None else float(getattr(settings, "jev_assist_threshold", 0.55))
        )
        if bool(getattr(settings, "jev_assist_enabled", False)) and agreement_passed and confidence < active_tau_hi:
            if model.zcol_gate is not None and aux_signals is not None and confidence >= 0.30:
                g2_prob = model.predict_zcol_assist_proba(cal_logit, aux_signals.z_col)
                g2_thr = float(model.zcol_gate.get("tau_assist", 0.65))
                if g2_prob is not None and g2_prob >= g2_thr:
                    return RouteDecision(
                        route="FAST_ASSIST",
                        confidence=round(g2_prob, 4),
                        reason="zcol_gate_fast_assist",
                        agreement_passed=True,
                    )
            elif active_tau_assist <= confidence < active_tau_hi:
                return RouteDecision(
                    route="FAST_ASSIST",
                    confidence=round(confidence, 4),
                    reason="gray_zone_fast_assist",
                    agreement_passed=agreement_passed,
                )
        if model.tau_lo is not None and confidence <= model.tau_lo:
            return RouteDecision(
                route="SAFE_ABSTAIN",
                confidence=round(confidence, 4),
                reason="below_conformal_tau_lo",
                agreement_passed=agreement_passed,
            )
        reason = "low_confidence" if confidence < active_tau_hi else "retrieval_disagreement"
        return RouteDecision(
            route="SLOW_PATH",
            confidence=round(confidence, 4),
            reason=reason,
            agreement_passed=agreement_passed,
        )

    def route(
        self,
        embedding: list[float] | np.ndarray,
        signals: RetrievalSignals,
        timeout_seconds: float | None = None,
        *,
        top_source: str | None = None,
        detected_service: str | None = None,
        doc_embedding: list[float] | np.ndarray | None = None,
        aux_signals: AuxRoutingSignals | None = None,
        exemplar_embedding: list[float] | np.ndarray | None = None,
        fingerprint: dict[str, Any] | None = None,
    ) -> RouteDecision:
        """Evaluate routing decision under hard SLA timeout; fail safe to SLOW_PATH on error/timeout."""
        if not settings.jev_enabled:
            return RouteDecision(route="SLOW_PATH", confidence=0.0, reason="jev_disabled", agreement_passed=False)

        model = self.active_model
        call_kwargs: dict[str, Any] = {}
        if (
            top_source is not None
            or detected_service is not None
            or doc_embedding is not None
            or aux_signals is not None
            or exemplar_embedding is not None
            or fingerprint is not None
        ):
            call_kwargs = {
                "top_source": top_source,
                "detected_service": detected_service,
                "doc_embedding": doc_embedding,
                "aux_signals": aux_signals,
                "exemplar_embedding": exemplar_embedding,
                "fingerprint": fingerprint,
            }
        # Fast inline path for compact scalar (8/11d) and linear pair_mode (3084d dot product, <0.2ms)
        # avoids ThreadPoolExecutor overhead and prevents hung-thread pool exhaustion.
        if (
            model is not None
            and (
                model.feature_dim in {SCALAR_FEATURE_COUNT, V3_SCALAR_FEATURE_COUNT}
                or (model.pair_mode is not None and model.model_type == "linear")
            )
            and timeout_seconds is None
        ):
            try:
                return self._score_sync(embedding, signals, **call_kwargs)
            except (ValueError, RuntimeError, TypeError) as exc:
                logger.warning("SRE-Jev error (%s); failing safe to SLOW_PATH", exc)
                return RouteDecision(route="SLOW_PATH", confidence=0.0, reason="error_failsafe", agreement_passed=False)

        timeout = settings.jev_timeout_seconds if timeout_seconds is None else timeout_seconds
        future = self._get_executor().submit(self._score_sync, embedding, signals, **call_kwargs)
        try:
            return future.result(timeout=max(0.01, timeout))
        except (FuturesTimeoutError, TimeoutError):
            logger.warning("SRE-Jev exceeded SLA timeout (%.2fs); failing safe to SLOW_PATH", timeout)
            return RouteDecision(route="SLOW_PATH", confidence=0.0, reason="timeout_failsafe", agreement_passed=False)
        except (ValueError, RuntimeError, TypeError) as exc:
            logger.warning("SRE-Jev error (%s); failing safe to SLOW_PATH", exc)
            return RouteDecision(route="SLOW_PATH", confidence=0.0, reason="error_failsafe", agreement_passed=False)

    @staticmethod
    def _infer_severity(error_text: str) -> str:
        """Infer normalized severity level from incident log/signature text."""
        upper = error_text.upper()
        if any(tok in upper for tok in ("FATAL", "CRITICAL", "PANIC", "OOMKILLED", "ENOSPC", "OUT OF MEMORY")):
            return "CRITICAL"
        if any(tok in upper for tok in ("WARN", "WARNING", "DEGRADED")):
            return "MEDIUM"
        if any(tok in upper for tok in ("INFO", "DEBUG")) and "ERROR" not in upper and "FAIL" not in upper:
            return "LOW"
        return "HIGH"

    @staticmethod
    def _extract_commands(remediation_text: str) -> list[str]:
        """Extract shell/SQL commands from fenced blocks via shared helper."""
        return extract_fenced_commands(remediation_text, limit=32)

    @staticmethod
    def build_fast_path_report(
        service_name: str,
        error_signature: str,
        top_match: dict[str, Any],
        confidence: float,
        processing_time_sec: float,
        service_health: str | None = None,
        raw_log: str = "",
        env_context: dict[str, Any] | None = None,
        probe_facts: Any = None,
        incident_fingerprint: dict[str, Any] | None = None,
        fingerprint_status: str | None = None,
        probe_status: str | None = None,
        probe_reason: str | None = None,
        extra_steps: list[str] | None = None,
    ) -> IncidentReport:
        """Build a validated IncidentReport directly from a matched runbook without GPU LLM inference."""
        content = str(top_match.get("runbook_content") or "")
        remediation_text = str(top_match.get("remediation_content") or content)
        commands = SREJevArbiter._extract_commands(remediation_text)
        steps = [match.strip() for match in _STEP_RE.findall(remediation_text)[:6]]
        source = str(top_match.get("formatted_source") or top_match.get("source_file") or "runbook.md")
        title = str(top_match.get("title") or source)
        severity = SREJevArbiter._infer_severity(raw_log or error_signature)

        report_data: dict[str, Any] = {
            "service_name": service_name or "unknown",
            "error_signature": error_signature[:200] or title,
            "root_cause": f"Matched verified runbook via SRE-Jev FAST_PATH ({title}).",
            "severity": severity,
            "remediation_steps": steps or [f"Follow verified runbook: {source}"],
            "fix_commands": commands[:8],
            "runbook_relevant": True,
        }
        agent_steps = [f"SRE-Jev (System 1): FAST_PATH confidence={confidence:.3f} -> {source}"]
        agent_steps.extend(extra_steps or [])
        report = finalize_report(
            report_data,
            matched_runbook_source=source,
            service_health_str=service_health,
            agent_steps=agent_steps,
            matched_runbook_content=remediation_text,
            env_context=env_context,
            probe_facts=probe_facts,
        )
        return report.model_copy(
            update={
                "execution_route": ExecutionRoute.FAST_JEV,
                "jev_confidence": round(confidence, 4),
                "processing_time_sec": round(processing_time_sec, 4),
                "incident_fingerprint": incident_fingerprint,
                "fingerprint_status": fingerprint_status,
                "probe_status": probe_status,
                "probe_reason": probe_reason,
            }
        )

    @staticmethod
    def build_fast_assist_report(
        service_name: str,
        error_signature: str,
        top_match: dict[str, Any],
        confidence: float,
        processing_time_sec: float,
        service_health: str | None = None,
        raw_log: str = "",
        env_context: dict[str, Any] | None = None,
        probe_facts: Any = None,
        incident_fingerprint: dict[str, Any] | None = None,
        fingerprint_status: str | None = None,
        extra_steps: list[str] | None = None,
    ) -> IncidentReport:
        """Build a gray-zone FAST_ASSIST report exposing strictly SAFE_READONLY diagnostic commands."""
        base = SREJevArbiter.build_fast_path_report(
            service_name=service_name,
            error_signature=error_signature,
            top_match=top_match,
            confidence=confidence,
            processing_time_sec=processing_time_sec,
            service_health=service_health,
            raw_log=raw_log,
            env_context=env_context,
            probe_facts=probe_facts,
            incident_fingerprint=incident_fingerprint,
            fingerprint_status=fingerprint_status,
            extra_steps=extra_steps,
        )
        readonly_items = [item for item in base.evaluated_commands if item.risk_level == RiskLevel.SAFE_READONLY]
        readonly_cmds = [item.command for item in readonly_items]
        source = base.runbook_source or "runbook.md"
        steps = [
            f"SRE-Jev (System 1): FAST_ASSIST confidence={confidence:.3f} -> {source} "
            f"(SAFE_READONLY only; {len(readonly_cmds)} commands kept; run deep LLM triage if unresolved)",
            *(extra_steps or []),
        ]
        return base.model_copy(
            update={
                "execution_route": ExecutionRoute.FAST_ASSIST,
                "root_cause": (
                    f"[Preliminary FAST_ASSIST — verify with deep LLM if needed] "
                    f"Probable match: {source} (conf={confidence:.2f})."
                ),
                "fix_commands": readonly_cmds,
                "evaluated_commands": readonly_items,
                "dangerous_commands": [],
                "agent_steps": steps,
            }
        )


jev_arbiter = SREJevArbiter()
