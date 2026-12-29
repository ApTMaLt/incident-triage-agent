"""Non-parametric JSON Exemplar Memory (cosine kNN) for instant 1-shot SRE-Jev recall."""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.core.config import settings
from src.core.sanitizer import sanitize_log
from src.jev.features import EMBEDDING_DIM, _canonical_service

logger = logging.getLogger(__name__)


def _normalize_vector(embedding: list[float] | np.ndarray, expected_dim: int | None = None) -> np.ndarray | None:
    arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    if expected_dim is not None and arr.size != expected_dim:
        return None
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8:
        return None
    return arr / norm


@dataclass(frozen=True)
class ExemplarRecord:
    """Single sanitized verified incident exemplar stored in pure JSON (no pickle)."""

    id: str
    service: str | None
    runbook_source: str
    label: int
    sanitized_signature: str
    embedding: list[float]
    timestamp: str
    source: str = "human_feedback"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "service": self.service,
            "runbook_source": self.runbook_source,
            "label": int(self.label),
            "sanitized_signature": self.sanitized_signature,
            "embedding": [round(float(v), 6) for v in self.embedding],
            "timestamp": self.timestamp,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any], expected_dim: int | None = None) -> ExemplarRecord | None:
        raw_emb = payload.get("embedding")
        if not isinstance(raw_emb, list):
            return None
        vec = _normalize_vector(raw_emb, expected_dim=expected_dim)
        if vec is None:
            return None
        label = int(payload.get("label", 0))
        if label not in (0, 1):
            return None
        runbook_source = str(payload.get("runbook_source") or "").strip()
        if not runbook_source and label == 1:
            return None
        return cls(
            id=str(payload.get("id") or uuid.uuid4().hex[:12]),
            service=_canonical_service(payload.get("service")),
            runbook_source=runbook_source,
            label=label,
            sanitized_signature=str(payload.get("sanitized_signature") or "")[:300],
            embedding=[float(v) for v in vec],
            timestamp=str(payload.get("timestamp") or ""),
            source=str(payload.get("source") or "human_feedback"),
        )


@dataclass(frozen=True)
class ExemplarMatch:
    """Nearest positive and negative exemplar similarities for a candidate query."""

    best_pos_sim: float
    best_pos_source: str | None
    best_neg_sim: float
    best_neg_source: str | None
    best_pos_signature: str | None = None

    @property
    def margin(self) -> float:
        return self.best_pos_sim - self.best_neg_sim


class ExemplarMemory:
    """Thread-safe JSON-backed cosine kNN memory for instant 1-shot positive/negative exemplars."""

    def __init__(
        self,
        path: str | Path | None = None,
        max_exemplars: int = 5000,
        *,
        embedding_model: str | None = None,
        embedding_dim: int | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._path = Path(path) if path is not None else None
        self._max_exemplars = max(1, int(max_exemplars))
        self._embedding_model = embedding_model or settings.embedding_model
        self._embedding_dim: int | None = embedding_dim
        self._model_mismatch: bool = False
        self._records: list[ExemplarRecord] = []
        self._matrix: np.ndarray | None = None
        if self._path is not None:
            self._load_if_exists()

    @property
    def embedding_model(self) -> str:
        return self._embedding_model

    @property
    def embedding_dim(self) -> int | None:
        return self._embedding_dim

    @property
    def model_mismatch(self) -> bool:
        return self._model_mismatch

    @property
    def path(self) -> Path | None:
        return self._path

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    def _rebuild_matrix(self) -> None:
        if not self._records:
            self._matrix = None
            return
        self._matrix = np.vstack([np.asarray(r.embedding, dtype=np.float32) for r in self._records])

    def _load_if_exists(self) -> None:
        if self._path is None or not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                saved_model = raw.get("embedding_model")
                saved_dim = raw.get("embedding_dim")
                if saved_model and str(saved_model).strip() != self._embedding_model:
                    logger.warning(
                        "ExemplarMemory embedding_model mismatch (%s != %s); skipping %s to prevent silent skew",
                        saved_model,
                        self._embedding_model,
                        self._path,
                    )
                    with self._lock:
                        self._model_mismatch = True
                        self._records = []
                        self._matrix = None
                    return
                if saved_dim is not None:
                    self._embedding_dim = int(saved_dim)
                items = raw.get("exemplars")
            else:
                items = raw
            if not isinstance(items, list):
                logger.warning("Ignoring malformed ExemplarMemory file %s", self._path)
                return
            expected_dim = self._embedding_dim or EMBEDDING_DIM
            loaded: list[ExemplarRecord] = []
            for item in items:
                if isinstance(item, dict):
                    rec = ExemplarRecord.from_dict(item, expected_dim=expected_dim)
                    if rec is not None:
                        loaded.append(rec)
                        if self._embedding_dim is None:
                            self._embedding_dim = len(rec.embedding)
            with self._lock:
                self._records = loaded[-self._max_exemplars :]
                self._rebuild_matrix()
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load ExemplarMemory from %s: %s", self._path, exc)

    def _save_atomic(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_suffix(".json.tmp")
        payload = {
            "version": "exemplar-v1",
            "embedding_model": self._embedding_model,
            "embedding_dim": self._embedding_dim or EMBEDDING_DIM,
            "exemplars": [r.to_dict() for r in self._records],
        }
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(tmp_path, self._path)

    def add(
        self,
        embedding: list[float] | np.ndarray,
        *,
        runbook_source: str,
        label: int,
        service: str | None = None,
        signature: str = "",
        source: str = "human_feedback",
        persist: bool = True,
    ) -> ExemplarRecord | None:
        """Sanitize, normalize, and register a verified positive (1) or negative (0) exemplar."""
        vec = _normalize_vector(embedding, expected_dim=self._embedding_dim)
        if vec is None or label not in (0, 1):
            return None
        if self._embedding_dim is None:
            self._embedding_dim = int(vec.size)
        clean_source = Path(str(runbook_source or "").strip()).name
        if label == 1 and not clean_source:
            return None
        rec = ExemplarRecord(
            id=uuid.uuid4().hex[:12],
            service=_canonical_service(service),
            runbook_source=clean_source,
            label=int(label),
            sanitized_signature=sanitize_log(signature)[:300],
            embedding=[float(v) for v in vec],
            timestamp=datetime.now(timezone.utc).isoformat(),
            source=sanitize_log(source)[:64] or "human_feedback",
        )
        with self._lock:
            self._records.append(rec)
            if len(self._records) > self._max_exemplars:
                self._records = self._records[-self._max_exemplars :]
            self._rebuild_matrix()
            if persist:
                self._save_atomic()
        return rec

    def lookup(
        self,
        embedding: list[float] | np.ndarray,
        *,
        detected_service: str | None = None,
    ) -> ExemplarMatch | None:
        """Return nearest positive/negative exemplar cosine similarities compatible with detected_service."""
        if self._model_mismatch:
            return None
        vec = _normalize_vector(embedding, expected_dim=self._embedding_dim)
        if vec is None:
            return None
        canon_svc = _canonical_service(detected_service)
        with self._lock:
            if self._matrix is None or not self._records:
                return None
            sims = self._matrix @ vec
            records = self._records

        best_pos_sim = -1.0
        best_pos_source: str | None = None
        best_pos_sig: str | None = None
        best_neg_sim = -1.0
        best_neg_source: str | None = None

        for idx, rec in enumerate(records):
            # Service compatibility: when detected_service is known, never match an exemplar from another service.
            if canon_svc is not None and rec.service is not None and rec.service != canon_svc:
                continue
            sim = float(sims[idx])
            if rec.label == 1 and sim > best_pos_sim:
                best_pos_sim = sim
                best_pos_source = rec.runbook_source
                best_pos_sig = rec.sanitized_signature
            elif rec.label == 0 and sim > best_neg_sim:
                best_neg_sim = sim
                best_neg_source = rec.runbook_source

        if best_pos_sim < 0.0 and best_neg_sim < 0.0:
            return None
        return ExemplarMatch(
            best_pos_sim=max(0.0, best_pos_sim),
            best_pos_source=best_pos_source,
            best_neg_sim=max(0.0, best_neg_sim),
            best_neg_source=best_neg_source,
            best_pos_signature=best_pos_sig,
        )
