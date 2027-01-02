"""Non-parametric JSON Exemplar Memory (cosine kNN) for instant 1-shot SRE-Jev recall."""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.agent.incident_fingerprint import (
    IncidentFingerprint,
    coerce_fingerprint_dict,
    compare_fingerprints,
)
from src.core.config import settings
from src.core.sanitizer import sanitize_log
from src.jev.features import EMBEDDING_DIM, GENERIC_APP_SERVICES, _canonical_service

logger = logging.getLogger(__name__)

_SOURCE_ANNOTATION_RE = re.compile(r"\s*\[[^\]]*\].*$")
_VALID_RUNBOOK_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.md$", re.IGNORECASE)


def normalize_runbook_source(raw: str | None) -> str:
    """Strip bracketed section/annotation suffixes and return a valid .md basename (or '' if invalid)."""
    if not raw:
        return ""
    cleaned = _SOURCE_ANNOTATION_RE.sub("", str(raw).strip()).strip()
    if not cleaned:
        return ""
    basename = Path(cleaned.replace("\\", "/")).name
    if not _VALID_RUNBOOK_NAME_RE.fullmatch(basename):
        return ""
    return basename


def _is_exemplar_expired(timestamp: str, ttl_days: int) -> bool:
    """Return True when ttl_days > 0 and an ISO-8601 timestamp predates the cutoff."""
    if ttl_days <= 0 or not timestamp:
        return False
    try:
        raw_ts = timestamp.strip()
        if raw_ts.endswith("Z"):
            raw_ts = raw_ts[:-1] + "+00:00"
        parsed = datetime.fromisoformat(raw_ts)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        cutoff = datetime.now(timezone.utc) - timedelta(days=ttl_days)
        return parsed < cutoff
    except ValueError:
        return False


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
    origin: str = "human_verified"
    fingerprint: dict[str, Any] | None = None
    approvals: int = 1
    demotions: int = 0
    approved_by: tuple[str, ...] = ()
    verified_for_fast_path: bool = False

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
            "origin": self.origin,
            "fingerprint": self.fingerprint,
            "approvals": int(self.approvals),
            "demotions": int(self.demotions),
            "approved_by": list(self.approved_by),
            "verified_for_fast_path": bool(self.verified_for_fast_path),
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
        raw_origin = str(payload.get("origin") or "human_verified").strip()
        origin = raw_origin if raw_origin in {"human_verified", "teacher_expanded"} else "human_verified"
        raw_fp = payload.get("fingerprint")
        fingerprint = coerce_fingerprint_dict(raw_fp) if isinstance(raw_fp, dict) else None
        raw_ops = payload.get("approved_by")
        ops = tuple(str(o).strip() for o in raw_ops if str(o).strip()) if isinstance(raw_ops, list | tuple) else ()
        return cls(
            id=str(payload.get("id") or uuid.uuid4().hex[:12]),
            service=_canonical_service(payload.get("service")),
            runbook_source=runbook_source,
            label=label,
            sanitized_signature=str(payload.get("sanitized_signature") or "")[:300],
            embedding=[float(v) for v in vec],
            timestamp=str(payload.get("timestamp") or ""),
            source=str(payload.get("source") or "human_feedback"),
            origin=origin,
            fingerprint=fingerprint,
            approvals=max(1, int(payload.get("approvals", 1) or 1)),
            demotions=max(0, int(payload.get("demotions", 0) or 0)),
            approved_by=ops,
            verified_for_fast_path=bool(payload.get("verified_for_fast_path", False)),
        )


@dataclass(frozen=True)
class ExemplarMatch:
    """Nearest positive and negative exemplar similarities for a candidate query."""

    best_pos_sim: float
    best_pos_source: str | None
    best_neg_sim: float
    best_neg_source: str | None
    best_pos_signature: str | None = None
    best_pos_timestamp: str = ""
    best_neg_timestamp: str = ""
    best_pos_origin: str = "human_verified"
    best_neg_origin: str = "human_verified"
    same_source_neg_sim: float = 0.0
    same_source_neg_timestamp: str = ""
    best_pos_approvals: int = 1
    best_pos_demotions: int = 0
    best_pos_verified: bool = False

    @property
    def margin(self) -> float:
        return self.best_pos_sim - self.best_neg_sim


_SQLITE_SUFFIXES = frozenset({".db", ".sqlite", ".sqlite3"})


class ExemplarMemory:
    """Thread-safe JSON or multi-worker SQLite WAL cosine kNN memory for instant 1-shot exemplars."""

    def __init__(
        self,
        path: str | Path | None = None,
        max_exemplars: int = 5000,
        *,
        embedding_model: str | None = None,
        embedding_dim: int | None = None,
        ttl_days: int | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._path = Path(path) if path is not None else None
        self._use_sqlite = bool(self._path is not None and self._path.suffix.lower() in _SQLITE_SUFFIXES)
        self._conn: sqlite3.Connection | None = None
        self._loaded_version: int = -1
        self._max_exemplars = max(1, int(max_exemplars))
        self._ttl_days = ttl_days
        self._embedding_model = embedding_model or settings.embedding_model
        self._embedding_dim: int | None = embedding_dim
        self._model_mismatch: bool = False
        self._records: list[ExemplarRecord] = []
        self._matrix: np.ndarray | None = None
        if self._path is not None:
            if self._use_sqlite:
                self._init_sqlite_and_sync(force=True)
            else:
                self._load_if_exists()

    def _effective_record_ttl(self, origin: str) -> int:
        if origin == "teacher_expanded":
            return max(0, int(getattr(settings, "jev_teacher_expansion_ttl_days", 30)))
        return self._effective_ttl_days()

    def _is_record_expired(self, rec: ExemplarRecord) -> bool:
        return _is_exemplar_expired(rec.timestamp, self._effective_record_ttl(rec.origin))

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

    @property
    def is_sqlite(self) -> bool:
        return self._use_sqlite

    def close(self) -> None:
        """Close the SQLite connection if open (no-op for JSON mode)."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _get_sqlite_conn(self) -> sqlite3.Connection:
        assert self._path is not None
        if self._conn is None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self._path), check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS exemplar_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS exemplars (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT UNIQUE NOT NULL,
                    service TEXT,
                    runbook_source TEXT NOT NULL,
                    label INTEGER NOT NULL,
                    sanitized_signature TEXT NOT NULL,
                    embedding_blob BLOB NOT NULL,
                    dim INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    source TEXT NOT NULL,
                    origin TEXT NOT NULL DEFAULT 'human_verified',
                    fingerprint_json TEXT,
                    approvals INTEGER NOT NULL DEFAULT 1,
                    demotions INTEGER NOT NULL DEFAULT 0,
                    approved_by_json TEXT NOT NULL DEFAULT '[]',
                    verified_for_fast_path INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            columns = {str(row["name"]) for row in conn.execute("PRAGMA table_info(exemplars)").fetchall()}
            if "origin" not in columns:
                conn.execute("ALTER TABLE exemplars ADD COLUMN origin TEXT NOT NULL DEFAULT 'human_verified'")
            if "fingerprint_json" not in columns:
                conn.execute("ALTER TABLE exemplars ADD COLUMN fingerprint_json TEXT")
            if "approvals" not in columns:
                conn.execute("ALTER TABLE exemplars ADD COLUMN approvals INTEGER NOT NULL DEFAULT 1")
            if "demotions" not in columns:
                conn.execute("ALTER TABLE exemplars ADD COLUMN demotions INTEGER NOT NULL DEFAULT 0")
            if "approved_by_json" not in columns:
                conn.execute("ALTER TABLE exemplars ADD COLUMN approved_by_json TEXT NOT NULL DEFAULT '[]'")
            if "verified_for_fast_path" not in columns:
                conn.execute("ALTER TABLE exemplars ADD COLUMN verified_for_fast_path INTEGER NOT NULL DEFAULT 0")
            self._conn = conn
        return self._conn

    def _read_sqlite_meta(self, conn: sqlite3.Connection) -> dict[str, str]:
        rows = conn.execute("SELECT key, value FROM exemplar_meta").fetchall()
        return {str(r["key"]): str(r["value"]) for r in rows}

    def _init_sqlite_and_sync(self, *, force: bool = False) -> None:
        with self._lock:
            conn = self._get_sqlite_conn()
            meta = self._read_sqlite_meta(conn)
            saved_model = meta.get("embedding_model")
            saved_dim = meta.get("embedding_dim")
            if saved_model and saved_model.strip() != self._embedding_model:
                logger.warning(
                    "ExemplarMemory SQLite embedding_model mismatch (%s != %s); skipping %s to prevent silent skew",
                    saved_model,
                    self._embedding_model,
                    self._path,
                )
                self._model_mismatch = True
                self._records = []
                self._matrix = None
                return
            if saved_dim is not None:
                parsed_dim = int(saved_dim)
                if self._embedding_dim is not None and self._embedding_dim != parsed_dim:
                    logger.warning(
                        "ExemplarMemory SQLite embedding_dim mismatch (%d != %d); skipping %s to prevent silent skew",
                        parsed_dim,
                        self._embedding_dim,
                        self._path,
                    )
                    self._model_mismatch = True
                    self._records = []
                    self._matrix = None
                    return
                self._embedding_dim = parsed_dim
            self._model_mismatch = False
            remote_version = int(meta.get("version", "0"))
            if not force and remote_version == self._loaded_version:
                return
            rows = conn.execute(
                """
                SELECT id, service, runbook_source, label, sanitized_signature,
                       embedding_blob, dim, timestamp, source, origin, fingerprint_json,
                       approvals, demotions, approved_by_json, verified_for_fast_path
                FROM exemplars
                ORDER BY seq ASC
                """
            ).fetchall()
            expected_dim = self._embedding_dim
            loaded: list[ExemplarRecord] = []
            for row in rows:
                dim = int(row["dim"])
                if expected_dim is not None and dim != expected_dim:
                    continue
                arr = np.frombuffer(row["embedding_blob"], dtype="<f4")
                if arr.size != dim or not np.all(np.isfinite(arr)):
                    continue
                norm = float(np.linalg.norm(arr))
                if norm < 1e-8:
                    continue
                vec = arr / norm
                if expected_dim is None:
                    expected_dim = dim
                    self._embedding_dim = dim
                fingerprint: dict[str, Any] | None = None
                raw_fp = row["fingerprint_json"]
                if raw_fp:
                    try:
                        parsed_fp = json.loads(str(raw_fp))
                        if isinstance(parsed_fp, dict):
                            fingerprint = coerce_fingerprint_dict(parsed_fp)
                    except (TypeError, ValueError, json.JSONDecodeError):
                        fingerprint = None
                ops: tuple[str, ...] = ()
                raw_ops = row["approved_by_json"]
                if raw_ops:
                    try:
                        parsed_ops = json.loads(str(raw_ops))
                        if isinstance(parsed_ops, list):
                            ops = tuple(str(o).strip() for o in parsed_ops if str(o).strip())
                    except (TypeError, ValueError, json.JSONDecodeError):
                        ops = ()
                loaded.append(
                    ExemplarRecord(
                        id=str(row["id"]),
                        service=_canonical_service(row["service"]),
                        runbook_source=str(row["runbook_source"]),
                        label=int(row["label"]),
                        sanitized_signature=str(row["sanitized_signature"]),
                        embedding=[float(v) for v in vec],
                        timestamp=str(row["timestamp"]),
                        source=str(row["source"]),
                        origin=str(row["origin"] or "human_verified"),
                        fingerprint=fingerprint,
                        approvals=max(1, int(row["approvals"] or 1)),
                        demotions=max(0, int(row["demotions"] or 0)),
                        approved_by=ops,
                        verified_for_fast_path=bool(row["verified_for_fast_path"]),
                    )
                )
            self._records = loaded[-self._max_exemplars :]
            self._loaded_version = remote_version
            self._rebuild_matrix()

    def _insert_sqlite_record(self, rec: ExemplarRecord, vec: np.ndarray) -> None:
        conn = self._get_sqlite_conn()
        blob = np.asarray(vec, dtype="<f4").tobytes()
        conn.execute("BEGIN IMMEDIATE")
        try:
            meta = self._read_sqlite_meta(conn)
            saved_model = meta.get("embedding_model")
            if saved_model and saved_model.strip() != self._embedding_model:
                conn.execute("ROLLBACK")
                self._model_mismatch = True
                logger.warning(
                    "Refusing to write exemplar to SQLite store %s due to model mismatch (%s != %s)",
                    self._path,
                    saved_model,
                    self._embedding_model,
                )
                return
            saved_dim = meta.get("embedding_dim")
            if saved_dim is not None and int(saved_dim) != int(vec.size):
                conn.execute("ROLLBACK")
                self._model_mismatch = True
                logger.warning(
                    "Refusing to write exemplar to SQLite store %s due to dim mismatch (%s != %d)",
                    self._path,
                    saved_dim,
                    int(vec.size),
                )
                return
            conn.execute(
                """
                INSERT OR IGNORE INTO exemplars
                    (id, service, runbook_source, label, sanitized_signature,
                     embedding_blob, dim, timestamp, source, origin, fingerprint_json,
                     approvals, demotions, approved_by_json, verified_for_fast_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.id,
                    rec.service,
                    rec.runbook_source,
                    int(rec.label),
                    rec.sanitized_signature,
                    blob,
                    int(vec.size),
                    rec.timestamp,
                    rec.source,
                    rec.origin,
                    json.dumps(rec.fingerprint, ensure_ascii=False, sort_keys=True) if rec.fingerprint else None,
                    int(rec.approvals),
                    int(rec.demotions),
                    json.dumps(list(rec.approved_by), ensure_ascii=False),
                    1 if rec.verified_for_fast_path else 0,
                ),
            )
            conn.execute(
                """
                DELETE FROM exemplars
                WHERE seq NOT IN (
                    SELECT seq FROM exemplars ORDER BY seq DESC LIMIT ?
                )
                """,
                (self._max_exemplars,),
            )
            next_version = int(meta.get("version", "0")) + 1
            conn.execute(
                "INSERT OR REPLACE INTO exemplar_meta (key, value) VALUES ('embedding_model', ?)",
                (self._embedding_model,),
            )
            conn.execute(
                "INSERT OR REPLACE INTO exemplar_meta (key, value) VALUES ('embedding_dim', ?)",
                (str(int(vec.size)),),
            )
            conn.execute(
                "INSERT OR REPLACE INTO exemplar_meta (key, value) VALUES ('version', ?)",
                (str(next_version),),
            )
            conn.execute("COMMIT")
            self._loaded_version = next_version
            # Flush committed writes into the main DB file so bind-mounted readers (e.g. Docker Desktop) stay consistent.
            try:
                conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
            except sqlite3.Error:
                pass
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def _effective_ttl_days(self) -> int:
        if self._ttl_days is not None:
            return max(0, int(self._ttl_days))
        return max(0, int(getattr(settings, "jev_exemplar_ttl_days", 0)))

    def __len__(self) -> int:
        with self._lock:
            if self._use_sqlite:
                self._init_sqlite_and_sync()
            return sum(1 for r in self._records if not self._is_record_expired(r))

    def list_records(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        include_expired: bool = False,
    ) -> tuple[int, list[dict[str, Any]]]:
        """Return (total, page_items) metadata rows without raw embedding vectors (newest first)."""
        with self._lock:
            if self._use_sqlite:
                self._init_sqlite_and_sync()
            rows: list[dict[str, Any]] = []
            for rec in reversed(self._records):
                expired = self._is_record_expired(rec)
                if expired and not include_expired:
                    continue
                rows.append(
                    {
                        "id": rec.id,
                        "service": rec.service,
                        "runbook_source": rec.runbook_source,
                        "label": int(rec.label),
                        "sanitized_signature": rec.sanitized_signature,
                        "timestamp": rec.timestamp,
                        "source": rec.source,
                        "origin": rec.origin,
                        "expired": expired,
                        "approvals": int(rec.approvals),
                        "demotions": int(rec.demotions),
                        "verified_for_fast_path": bool(rec.verified_for_fast_path),
                    }
                )
        total = len(rows)
        safe_offset = max(0, int(offset))
        safe_limit = max(1, int(limit))
        return total, rows[safe_offset : safe_offset + safe_limit]

    def delete(self, exemplar_id: str) -> bool:
        """Atomically remove an exemplar by id from SQLite WAL or JSON storage."""
        target_id = str(exemplar_id or "").strip()
        if not target_id:
            return False
        with self._lock:
            if self._use_sqlite:
                conn = self._get_sqlite_conn()
                conn.execute("BEGIN IMMEDIATE")
                try:
                    cur = conn.execute("DELETE FROM exemplars WHERE id = ?", (target_id,))
                    deleted = int(cur.rowcount or 0) > 0
                    if deleted:
                        meta = self._read_sqlite_meta(conn)
                        next_version = int(meta.get("version", "0")) + 1
                        conn.execute(
                            "INSERT OR REPLACE INTO exemplar_meta (key, value) VALUES ('version', ?)",
                            (str(next_version),),
                        )
                    conn.execute("COMMIT")
                    try:
                        conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
                    except sqlite3.Error:
                        pass
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
                if deleted:
                    self._init_sqlite_and_sync(force=True)
                return deleted

            before = len(self._records)
            self._records = [r for r in self._records if r.id != target_id]
            deleted = len(self._records) < before
            if deleted:
                self._rebuild_matrix()
                if self._path is not None:
                    self._save_atomic()
            return deleted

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

    def _update_sqlite_trust(self, rec: ExemplarRecord) -> None:
        conn = self._get_sqlite_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """
                UPDATE exemplars
                SET timestamp = ?, approvals = ?, demotions = ?, approved_by_json = ?, verified_for_fast_path = ?
                WHERE id = ?
                """,
                (
                    rec.timestamp,
                    int(rec.approvals),
                    int(rec.demotions),
                    json.dumps(list(rec.approved_by), ensure_ascii=False),
                    1 if rec.verified_for_fast_path else 0,
                    rec.id,
                ),
            )
            meta = self._read_sqlite_meta(conn)
            next_version = int(meta.get("version", "0")) + 1
            conn.execute(
                "INSERT OR REPLACE INTO exemplar_meta (key, value) VALUES ('version', ?)",
                (str(next_version),),
            )
            conn.execute("COMMIT")
            try:
                conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
            except sqlite3.Error:
                pass
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def demote_matching(
        self,
        embedding: list[float] | np.ndarray,
        *,
        service: str | None = None,
        sim_threshold: float = 0.90,
    ) -> int:
        """Implicit negative feedback: demote matching positive exemplars back to FAST_ASSIST."""
        if self._use_sqlite:
            self._init_sqlite_and_sync()
        vec = _normalize_vector(embedding, expected_dim=self._embedding_dim)
        if vec is None:
            return 0
        canon_svc = _canonical_service(service)
        if canon_svc is not None and canon_svc in GENERIC_APP_SERVICES:
            canon_svc = None
        updated_count = 0
        with self._lock:
            if self._matrix is None or not self._records:
                return 0
            sims = self._matrix @ vec
            new_records: list[ExemplarRecord] = []
            to_persist: list[ExemplarRecord] = []
            for idx, rec in enumerate(self._records):
                if (
                    rec.label == 1
                    and rec.origin != "teacher_expanded"
                    and not self._is_record_expired(rec)
                    and (canon_svc is None or rec.service is None or rec.service == canon_svc)
                    and float(sims[idx]) >= sim_threshold
                ):
                    demoted = ExemplarRecord(
                        id=rec.id,
                        service=rec.service,
                        runbook_source=rec.runbook_source,
                        label=rec.label,
                        sanitized_signature=rec.sanitized_signature,
                        embedding=rec.embedding,
                        timestamp=rec.timestamp,
                        source=rec.source,
                        origin=rec.origin,
                        fingerprint=rec.fingerprint,
                        approvals=rec.approvals,
                        demotions=rec.demotions + 1,
                        approved_by=rec.approved_by,
                        verified_for_fast_path=False,
                    )
                    new_records.append(demoted)
                    to_persist.append(demoted)
                    updated_count += 1
                else:
                    new_records.append(rec)
            if updated_count > 0:
                if self._use_sqlite:
                    for item in to_persist:
                        self._update_sqlite_trust(item)
                    self._init_sqlite_and_sync(force=True)
                else:
                    self._records = new_records
                    self._save_atomic()
        return updated_count

    def add(
        self,
        embedding: list[float] | np.ndarray,
        *,
        runbook_source: str,
        label: int,
        service: str | None = None,
        signature: str = "",
        source: str = "human_feedback",
        origin: str = "human_verified",
        persist: bool = True,
        fingerprint: dict[str, Any] | IncidentFingerprint | None = None,
        operator_id: str | None = None,
        verified_for_fast_path: bool = False,
    ) -> ExemplarRecord | None:
        """Sanitize, normalize, and register (or promote on repeat approval) a verified exemplar."""
        vec = _normalize_vector(embedding, expected_dim=self._embedding_dim)
        if vec is None or label not in (0, 1):
            return None
        if self._embedding_dim is None:
            self._embedding_dim = int(vec.size)
        clean_source = normalize_runbook_source(runbook_source)
        if label == 1 and not clean_source:
            return None
        clean_origin = origin if origin in {"human_verified", "teacher_expanded"} else "human_verified"
        clean_svc = _canonical_service(service)
        clean_op = sanitize_log(operator_id or "")[:64].strip()
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            if self._use_sqlite and persist:
                self._init_sqlite_and_sync()
            # Two-tier anti-poisoning: a repeat human 👍 on a near-identical exemplar refreshes TTL
            # and increments approval count (distinct operator_id when provided).
            if label == 1 and clean_origin == "human_verified" and self._matrix is not None and self._records:
                sims = self._matrix @ vec
                best_idx = -1
                best_sim = 0.98
                for idx, existing in enumerate(self._records):
                    if (
                        existing.label == 1
                        and existing.origin == "human_verified"
                        and normalize_runbook_source(existing.runbook_source) == clean_source
                        and existing.service == clean_svc
                        and float(sims[idx]) >= best_sim
                    ):
                        best_sim = float(sims[idx])
                        best_idx = idx
                if best_idx >= 0:
                    cur = self._records[best_idx]
                    ops = list(cur.approved_by)
                    if clean_op:
                        new_distinct = clean_op not in ops
                        if new_distinct:
                            ops.append(clean_op)
                        next_approvals = cur.approvals + (1 if new_distinct else 0)
                    else:
                        next_approvals = cur.approvals + 1
                    updated = ExemplarRecord(
                        id=cur.id,
                        service=cur.service,
                        runbook_source=cur.runbook_source,
                        label=cur.label,
                        sanitized_signature=cur.sanitized_signature,
                        embedding=cur.embedding,
                        timestamp=now_iso,
                        source=cur.source,
                        origin=cur.origin,
                        fingerprint=cur.fingerprint or coerce_fingerprint_dict(fingerprint),
                        approvals=next_approvals,
                        demotions=0 if (verified_for_fast_path or next_approvals > cur.approvals) else cur.demotions,
                        approved_by=tuple(ops),
                        verified_for_fast_path=bool(cur.verified_for_fast_path or verified_for_fast_path),
                    )
                    if self._use_sqlite and persist:
                        self._update_sqlite_trust(updated)
                        self._init_sqlite_and_sync(force=True)
                    else:
                        self._records[best_idx] = updated
                        if persist:
                            self._save_atomic()
                    return updated

            rec = ExemplarRecord(
                id=uuid.uuid4().hex[:12],
                service=clean_svc,
                runbook_source=clean_source,
                label=int(label),
                sanitized_signature=sanitize_log(signature)[:300],
                embedding=[float(v) for v in vec],
                timestamp=now_iso,
                source=sanitize_log(source)[:64] or "human_feedback",
                origin=clean_origin,
                fingerprint=coerce_fingerprint_dict(fingerprint),
                approvals=1,
                demotions=0,
                approved_by=(clean_op,) if clean_op else (),
                verified_for_fast_path=bool(verified_for_fast_path),
            )
            if self._use_sqlite and persist:
                self._insert_sqlite_record(rec, vec)
                if self._model_mismatch:
                    return None
                self._init_sqlite_and_sync(force=True)
                return rec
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
        fingerprint: dict[str, Any] | IncidentFingerprint | None = None,
        top_source: str | None = None,
    ) -> ExemplarMatch | None:
        """Return nearest positive/negative exemplar cosine similarities compatible with detected_service."""
        if self._use_sqlite:
            self._init_sqlite_and_sync()
        if self._model_mismatch:
            return None
        vec = _normalize_vector(embedding, expected_dim=self._embedding_dim)
        if vec is None:
            return None
        canon_svc = _canonical_service(detected_service)
        query_fp = IncidentFingerprint.from_dict(coerce_fingerprint_dict(fingerprint))
        top_name = normalize_runbook_source(top_source) if top_source else ""
        with self._lock:
            if self._matrix is None or not self._records:
                return None
            sims = self._matrix @ vec
            records = self._records

        def _is_better(sim: float, ts: str, cur_sim: float, cur_ts: str) -> bool:
            if sim > cur_sim + 1e-6:
                return True
            if abs(sim - cur_sim) <= 1e-6 and cur_sim >= 0.0:
                # On tied cosine similarity, prefer the newer record so a later 👎/👍 wins.
                return ts >= cur_ts
            return False

        h_pos_sim = -1.0
        h_pos_source: str | None = None
        h_pos_sig: str | None = None
        h_pos_ts = ""
        h_pos_origin = "human_verified"
        h_pos_approvals = 1
        h_pos_demotions = 0
        h_pos_verified = False
        h_neg_sim = -1.0
        h_neg_source: str | None = None
        h_neg_ts = ""
        h_neg_origin = "human_verified"
        t_pos_sim = -1.0
        t_pos_source: str | None = None
        t_pos_sig: str | None = None
        t_pos_ts = ""
        t_pos_origin = "teacher_expanded"
        t_pos_approvals = 1
        t_pos_demotions = 0
        t_pos_verified = False
        t_neg_sim = -1.0
        t_neg_source: str | None = None
        t_neg_ts = ""
        t_neg_origin = "teacher_expanded"
        same_neg_sim = -1.0
        same_neg_ts = ""

        for idx, rec in enumerate(records):
            if self._is_record_expired(rec):
                continue
            # Service compatibility: when detected_service is known, never match an exemplar from another service.
            if canon_svc is not None and rec.service is not None and rec.service != canon_svc:
                continue
            if query_fp is not None and rec.fingerprint is not None:
                rec_fp = IncidentFingerprint.from_dict(rec.fingerprint)
                if rec_fp is not None and compare_fingerprints(query_fp, rec_fp).status == "mismatch":
                    continue
            sim = float(sims[idx])
            is_human = rec.origin != "teacher_expanded"
            if rec.label == 1:
                if is_human and _is_better(sim, rec.timestamp, h_pos_sim, h_pos_ts):
                    h_pos_sim, h_pos_source, h_pos_sig = sim, rec.runbook_source, rec.sanitized_signature
                    h_pos_ts, h_pos_origin = rec.timestamp, rec.origin
                    h_pos_approvals, h_pos_demotions, h_pos_verified = rec.approvals, rec.demotions, rec.verified_for_fast_path
                elif not is_human and _is_better(sim, rec.timestamp, t_pos_sim, t_pos_ts):
                    t_pos_sim, t_pos_source, t_pos_sig = sim, rec.runbook_source, rec.sanitized_signature
                    t_pos_ts, t_pos_origin = rec.timestamp, rec.origin
                    t_pos_approvals, t_pos_demotions, t_pos_verified = rec.approvals, rec.demotions, rec.verified_for_fast_path
            elif rec.label == 0:
                if top_name and normalize_runbook_source(rec.runbook_source) == top_name:
                    if is_human and _is_better(sim, rec.timestamp, same_neg_sim, same_neg_ts):
                        same_neg_sim, same_neg_ts = sim, rec.timestamp
                if is_human and _is_better(sim, rec.timestamp, h_neg_sim, h_neg_ts):
                    h_neg_sim, h_neg_source = sim, rec.runbook_source
                    h_neg_ts, h_neg_origin = rec.timestamp, rec.origin
                elif not is_human and _is_better(sim, rec.timestamp, t_neg_sim, t_neg_ts):
                    t_neg_sim, t_neg_source = sim, rec.runbook_source
                    t_neg_ts, t_neg_origin = rec.timestamp, rec.origin

        # Precedence:
        # - A human_verified positive always beats a tied/weaker teacher_expanded negative.
        # - A strictly closer teacher_expanded negative moat (t_neg_sim > h_pos_sim) CAN still
        #   block a weaker human_verified positive (e.g. sibling statement_timeout=0.96 vs lock_timeout=0.91).
        # - A human_verified negative always beats a teacher_expanded positive.
        sim_thr = float(getattr(settings, "jev_exemplar_sim_threshold", 0.90))
        if h_pos_sim >= sim_thr or h_neg_sim >= sim_thr:
            best_pos_sim, best_pos_source, best_pos_sig = h_pos_sim, h_pos_source, h_pos_sig
            best_pos_ts, best_pos_origin = h_pos_ts, h_pos_origin
            best_pos_approvals, best_pos_demotions, best_pos_verified = h_pos_approvals, h_pos_demotions, h_pos_verified
            if t_neg_sim > h_pos_sim and t_neg_sim > h_neg_sim:
                best_neg_sim, best_neg_source = t_neg_sim, t_neg_source
                best_neg_ts, best_neg_origin = t_neg_ts, t_neg_origin
            else:
                best_neg_sim, best_neg_source = h_neg_sim, h_neg_source
                best_neg_ts, best_neg_origin = h_neg_ts, h_neg_origin
        else:
            if h_pos_sim >= t_pos_sim:
                best_pos_sim, best_pos_source, best_pos_sig = h_pos_sim, h_pos_source, h_pos_sig
                best_pos_ts, best_pos_origin = h_pos_ts, h_pos_origin
                best_pos_approvals, best_pos_demotions, best_pos_verified = h_pos_approvals, h_pos_demotions, h_pos_verified
            else:
                best_pos_sim, best_pos_source, best_pos_sig = t_pos_sim, t_pos_source, t_pos_sig
                best_pos_ts, best_pos_origin = t_pos_ts, t_pos_origin
                best_pos_approvals, best_pos_demotions, best_pos_verified = t_pos_approvals, t_pos_demotions, t_pos_verified
            if h_neg_sim >= t_neg_sim:
                best_neg_sim, best_neg_source = h_neg_sim, h_neg_source
                best_neg_ts, best_neg_origin = h_neg_ts, h_neg_origin
            else:
                best_neg_sim, best_neg_source = t_neg_sim, t_neg_source
                best_neg_ts, best_neg_origin = t_neg_ts, t_neg_origin

        if best_pos_sim < 0.0 and best_neg_sim < 0.0:
            return None

        # Aggregate two-tier quorum across ALL matching human_verified positives in the cluster
        # (sim >= sim_thr, same runbook) so shifted repeats (e.g. 0.92-0.96 from /billing vs /checkout)
        # approved by a second operator still promote the cluster from FAST_ASSIST to FAST_PATH.
        target_pos_src = normalize_runbook_source(best_pos_source) if best_pos_source else ""
        if best_pos_origin != "teacher_expanded" and target_pos_src and best_pos_sim >= sim_thr:
            distinct_ops: set[str] = set()
            anon_approvals = 0
            cluster_verified = bool(best_pos_verified)
            cluster_demotions = best_pos_demotions
            for idx, rec in enumerate(records):
                if rec.label != 1 or rec.origin == "teacher_expanded" or self._is_record_expired(rec):
                    continue
                if canon_svc is not None and rec.service is not None and rec.service != canon_svc:
                    continue
                if query_fp is not None and rec.fingerprint is not None:
                    rec_fp = IncidentFingerprint.from_dict(rec.fingerprint)
                    if rec_fp is not None and compare_fingerprints(query_fp, rec_fp).status == "mismatch":
                        continue
                if float(sims[idx]) < sim_thr:
                    continue
                if normalize_runbook_source(rec.runbook_source) != target_pos_src:
                    continue
                if rec.approved_by:
                    distinct_ops.update(rec.approved_by)
                else:
                    anon_approvals += max(1, int(rec.approvals))
                if rec.verified_for_fast_path:
                    cluster_verified = True
                if rec.demotions > cluster_demotions:
                    cluster_demotions = rec.demotions
            best_pos_approvals = max(best_pos_approvals, len(distinct_ops) + anon_approvals)
            best_pos_verified = cluster_verified
            best_pos_demotions = cluster_demotions

        return ExemplarMatch(
            best_pos_sim=max(0.0, best_pos_sim),
            best_pos_source=best_pos_source,
            best_neg_sim=max(0.0, best_neg_sim),
            best_neg_source=best_neg_source,
            best_pos_signature=best_pos_sig,
            best_pos_timestamp=best_pos_ts,
            best_neg_timestamp=best_neg_ts,
            best_pos_origin=best_pos_origin,
            best_neg_origin=best_neg_origin,
            same_source_neg_sim=max(0.0, same_neg_sim),
            same_source_neg_timestamp=same_neg_ts,
            best_pos_approvals=best_pos_approvals,
            best_pos_demotions=best_pos_demotions,
            best_pos_verified=best_pos_verified,
        )

    def match(
        self,
        embedding: list[float] | np.ndarray,
        *,
        detected_service: str | None = None,
        fingerprint: dict[str, Any] | IncidentFingerprint | None = None,
    ) -> ExemplarMatch | None:
        """Alias for :meth:`lookup` used by fingerprint-aware callers."""
        return self.lookup(embedding, detected_service=detected_service, fingerprint=fingerprint)


def migrate_json_to_sqlite(
    json_path: str | Path,
    db_path: str | Path,
    *,
    max_exemplars: int = 5000,
) -> dict[str, Any]:
    """Idempotently migrate a legacy JSON ExemplarMemory file into a SQLite WAL store.

    Preserves ``embedding_model`` and ``embedding_dim`` metadata and leaves ``json_path`` intact.
    """
    src = Path(json_path)
    dst = Path(db_path)
    if not src.exists():
        raise FileNotFoundError(f"Source JSON exemplar store not found: {src}")
    raw = json.loads(src.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        saved_model = str(raw["embedding_model"]).strip() if raw.get("embedding_model") else settings.embedding_model
        saved_dim = int(raw["embedding_dim"]) if raw.get("embedding_dim") is not None else None
        items = raw.get("exemplars")
    else:
        saved_model = settings.embedding_model
        saved_dim = None
        items = raw
    if not isinstance(items, list):
        raise ValueError(f"Invalid JSON exemplar format in {src}")

    target = ExemplarMemory(
        path=dst,
        max_exemplars=max_exemplars,
        embedding_model=saved_model,
        embedding_dim=saved_dim,
    )
    imported = 0
    try:
        conn = target._get_sqlite_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            meta = target._read_sqlite_meta(conn)
            for item in items:
                if not isinstance(item, dict):
                    continue
                rec = ExemplarRecord.from_dict(item, expected_dim=saved_dim or EMBEDDING_DIM)
                if rec is None:
                    continue
                vec = np.asarray(rec.embedding, dtype="<f4")
                if saved_dim is None:
                    saved_dim = int(vec.size)
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO exemplars
                        (id, service, runbook_source, label, sanitized_signature,
                         embedding_blob, dim, timestamp, source, origin, fingerprint_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.id,
                        rec.service,
                        rec.runbook_source,
                        int(rec.label),
                        rec.sanitized_signature,
                        vec.tobytes(),
                        int(vec.size),
                        rec.timestamp,
                        rec.source,
                        rec.origin,
                        json.dumps(rec.fingerprint, ensure_ascii=False, sort_keys=True) if rec.fingerprint else None,
                    ),
                )
                imported += int(cur.rowcount or 0)
            next_version = int(meta.get("version", "0")) + (1 if imported else 0)
            conn.execute(
                "INSERT OR REPLACE INTO exemplar_meta (key, value) VALUES ('embedding_model', ?)",
                (saved_model,),
            )
            if saved_dim is not None:
                conn.execute(
                    "INSERT OR REPLACE INTO exemplar_meta (key, value) VALUES ('embedding_dim', ?)",
                    (str(int(saved_dim)),),
                )
            conn.execute(
                "INSERT OR REPLACE INTO exemplar_meta (key, value) VALUES ('version', ?)",
                (str(next_version),),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        total = int(conn.execute("SELECT COUNT(*) FROM exemplars").fetchone()[0])
    finally:
        target.close()
    return {"source": str(src), "target": str(dst), "imported": imported, "total": total, "embedding_model": saved_model}
