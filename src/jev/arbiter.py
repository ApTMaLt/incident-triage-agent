"""SRE-Jev calibrated CPU decision arbiter with safe JSON weights and fail-safe SLA timeout."""

import json
import logging
import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.agent.report_builder import finalize_report
from src.core.config import settings
from src.jev.features import SCALAR_FEATURE_COUNT, RetrievalSignals, build_feature_vector
from src.schemas.incident import ExecutionRoute, IncidentReport

logger = logging.getLogger(__name__)

_CMD_LINE_RE = re.compile(r"```(?:bash|sh|sql|yaml|kubectl)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_STEP_RE = re.compile(r"^\s*(?:\d+[\.\)]|-)\s+(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class JevModelArtifact:
    """JSON-serializable linear + Platt scaling model parameters (no pickle!)."""

    version: str
    coef: list[float]
    intercept: float
    platt_a: float = 1.0
    platt_b: float = 0.0
    feature_dim: int = SCALAR_FEATURE_COUNT
    metrics: dict[str, float] | None = None

    def predict_proba(self, features: np.ndarray) -> float:
        """Compute calibrated positive probability in [0.0, 1.0] via dot product + Platt sigmoid."""
        weights = np.asarray(self.coef, dtype=np.float32)
        if weights.size != features.size:
            raise ValueError(f"Feature dim mismatch: expected {weights.size}, got {features.size}")
        raw_logit = float(np.dot(weights, features) + self.intercept)
        calibrated_logit = self.platt_a * raw_logit + self.platt_b
        clamped = max(-30.0, min(30.0, calibrated_logit))
        return 1.0 / (1.0 + math.exp(-clamped))

    def to_dict(self) -> dict[str, Any]:
        """Serialize artifact to plain JSON-compatible dictionary."""
        return {
            "version": self.version,
            "coef": self.coef,
            "intercept": self.intercept,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
            "feature_dim": self.feature_dim,
            "metrics": self.metrics or {},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "JevModelArtifact":
        """Validate and load artifact from JSON dictionary."""
        coef = [float(value) for value in payload["coef"]]
        return cls(
            version=str(payload.get("version", "v1")),
            coef=coef,
            intercept=float(payload.get("intercept", 0.0)),
            platt_a=float(payload.get("platt_a", 1.0)),
            platt_b=float(payload.get("platt_b", 0.0)),
            feature_dim=int(payload.get("feature_dim", len(coef))),
            metrics={str(key): float(val) for key, val in (payload.get("metrics") or {}).items()},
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

    def __init__(self, model_path: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self._model_path = Path(model_path if model_path is not None else settings.jev_model_path)
        self._model: JevModelArtifact | None = None
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sre_jev")
        self._load_if_exists()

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

    def _score_sync(self, embedding: list[float] | np.ndarray, signals: RetrievalSignals) -> RouteDecision:
        with self._lock:
            model = self._model
        if model is None:
            return RouteDecision(route="SLOW_PATH", confidence=0.0, reason="model_not_loaded", agreement_passed=False)

        if model.feature_dim == SCALAR_FEATURE_COUNT:
            features = np.asarray(signals.as_list(), dtype=np.float32)
        else:
            features = build_feature_vector(embedding, signals)
        confidence = model.predict_proba(features)
        agreement_passed = (signals.bm25_hit >= 0.5) or (signals.rrf_margin >= settings.jev_min_rrf_margin)
        if confidence >= settings.jev_confidence_threshold and agreement_passed:
            return RouteDecision(
                route="FAST_PATH",
                confidence=round(confidence, 4),
                reason="calibrated_confidence_and_rrf_agreement",
                agreement_passed=True,
            )
        reason = "low_confidence" if confidence < settings.jev_confidence_threshold else "retrieval_disagreement"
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
    ) -> RouteDecision:
        """Evaluate routing decision under hard SLA timeout; fail safe to SLOW_PATH on error/timeout."""
        if not settings.jev_enabled:
            return RouteDecision(route="SLOW_PATH", confidence=0.0, reason="jev_disabled", agreement_passed=False)

        timeout = settings.jev_timeout_seconds if timeout_seconds is None else timeout_seconds
        future = self._executor.submit(self._score_sync, embedding, signals)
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
        """Extract shell commands from fenced blocks, joining trailing backslash continuations."""
        commands: list[str] = []
        for block in _CMD_LINE_RE.findall(remediation_text):
            current = ""
            for raw_line in block.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    if current:
                        commands.append(current.strip())
                        current = ""
                    continue
                if line.endswith("\\"):
                    current = f"{current} {line[:-1].rstrip()}".strip()
                else:
                    merged = f"{current} {line}".strip()
                    commands.append(merged)
                    current = ""
            if current:
                commands.append(current.strip())
        return commands

    @staticmethod
    def build_fast_path_report(
        service_name: str,
        error_signature: str,
        top_match: dict[str, Any],
        confidence: float,
        processing_time_sec: float,
        service_health: str | None = None,
        raw_log: str = "",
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
        report = finalize_report(
            report_data,
            matched_runbook_source=source,
            service_health_str=service_health,
            agent_steps=[f"SRE-Jev (System 1): FAST_PATH confidence={confidence:.3f} -> {source}"],
        )
        return report.model_copy(
            update={
                "execution_route": ExecutionRoute.FAST_JEV,
                "jev_confidence": round(confidence, 4),
                "processing_time_sec": round(processing_time_sec, 4),
            }
        )


jev_arbiter = SREJevArbiter()
