"""Zero-dependency, thread-safe SQLite store for dedup cache, incident history, and approval audit."""

import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core.config import settings
from src.schemas.incident import IncidentReport


class SQLiteStateStore:
    """Thread-safe SQLite state store backed by stdlib sqlite3 in WAL mode."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._db_path = Path(db_path if db_path is not None else settings.state_db_path)
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._initialized_path: Path | None = None

    @property
    def db_path(self) -> Path:
        """Return resolved path to the SQLite database file."""
        return self._db_path

    def _get_connection(self) -> sqlite3.Connection:
        if self._conn is None or self._initialized_path != self._db_path:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS alert_dedup (
                    fingerprint TEXT PRIMARY KEY,
                    expires_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS incident_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    service_name TEXT,
                    severity TEXT NOT NULL,
                    error_signature TEXT NOT NULL,
                    runbook_source TEXT NOT NULL,
                    runbook_relevant INTEGER NOT NULL,
                    dangerous_count INTEGER NOT NULL,
                    summary TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS approval_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    operator_id TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    incident_ref TEXT NOT NULL,
                    commands_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS alert_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    alertname TEXT NOT NULL,
                    raw_log TEXT NOT NULL,
                    service_hint TEXT,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT NOT NULL DEFAULT ''
                );
                """
            )
            existing_cols = {
                str(col["name"]) for col in conn.execute("PRAGMA table_info(alert_queue)").fetchall()
            }
            if "attempts" not in existing_cols:
                conn.execute("ALTER TABLE alert_queue ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0")
            conn.commit()
            self._conn = conn
            self._initialized_path = self._db_path
        return self._conn

    def check_and_record_fingerprint(self, fingerprint: str, ttl_seconds: float) -> bool:
        """Return True if fingerprint is active within TTL; otherwise record it and return False."""
        now = time.time()
        expires_at = now + max(0.0, ttl_seconds)
        with self._lock:
            conn = self._get_connection()
            conn.execute("DELETE FROM alert_dedup WHERE expires_at <= ?", (now,))
            row = conn.execute(
                "SELECT expires_at FROM alert_dedup WHERE fingerprint = ?",
                (fingerprint,),
            ).fetchone()
            if row is not None and float(row["expires_at"]) > now:
                conn.commit()
                return True
            conn.execute(
                "INSERT OR REPLACE INTO alert_dedup (fingerprint, expires_at) VALUES (?, ?)",
                (fingerprint, expires_at),
            )
            conn.commit()
            return False

    def delete_fingerprint(self, fingerprint: str) -> None:
        """Release a single deduplication fingerprint (e.g., when triage or enqueue failed)."""
        with self._lock:
            conn = self._get_connection()
            conn.execute("DELETE FROM alert_dedup WHERE fingerprint = ?", (fingerprint,))
            conn.commit()

    def prune_old_records(self, max_rows: int = 5000) -> dict[str, int]:
        """Trim incident_history, approval_audit, and finished alert_queue rows to bounded retention."""
        limit = max(1, int(max_rows))
        deleted: dict[str, int] = {}
        with self._lock:
            conn = self._get_connection()
            for table, where_clause in (
                ("incident_history", ""),
                ("approval_audit", ""),
                ("alert_queue", "WHERE status IN ('done', 'failed')"),
            ):
                cur = conn.execute(
                    f"DELETE FROM {table} WHERE id NOT IN ("
                    f"SELECT id FROM {table} {where_clause} ORDER BY id DESC LIMIT ?"
                    f") {('AND ' + where_clause[6:]) if where_clause else ''}",
                    (limit,),
                )
                deleted[table] = int(cur.rowcount or 0)
            conn.commit()
        return deleted

    def clear_fingerprints(self) -> None:
        """Remove all alert deduplication records (used in tests)."""
        with self._lock:
            conn = self._get_connection()
            conn.execute("DELETE FROM alert_dedup")
            conn.commit()

    def record_incident(self, report: IncidentReport, source: str = "api") -> int:
        """Persist a completed IncidentReport summary and return its row ID."""
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._get_connection()
            cursor = conn.execute(
                """
                INSERT INTO incident_history (
                    created_at, source, service_name, severity,
                    error_signature, runbook_source, runbook_relevant,
                    dangerous_count, summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    source,
                    report.service_name,
                    report.severity.value,
                    report.error_signature[:240],
                    report.runbook_source[:240],
                    1 if report.runbook_relevant else 0,
                    len(report.dangerous_commands),
                    report.root_cause[:400],
                ),
            )
            conn.commit()
            return int(cursor.lastrowid or 0)

    def list_incidents(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent triaged incidents ordered newest first."""
        bounded_limit = max(1, min(limit, 200))
        with self._lock:
            conn = self._get_connection()
            rows = conn.execute(
                """
                SELECT id, created_at, source, service_name, severity,
                       error_signature, runbook_source, runbook_relevant,
                       dangerous_count, summary
                FROM incident_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (bounded_limit,),
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "created_at": str(row["created_at"]),
                "source": str(row["source"]),
                "service_name": row["service_name"],
                "severity": str(row["severity"]),
                "error_signature": str(row["error_signature"]),
                "runbook_source": str(row["runbook_source"]),
                "runbook_relevant": bool(row["runbook_relevant"]),
                "dangerous_count": int(row["dangerous_count"]),
                "summary": str(row["summary"]),
            }
            for row in rows
        ]

    def record_approval(
        self,
        operator_id: str,
        decision: str,
        incident_ref: str,
        commands: list[str],
    ) -> int:
        """Persist an operator approval/rejection audit decision and return its row ID."""
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._get_connection()
            cursor = conn.execute(
                """
                INSERT INTO approval_audit (
                    created_at, operator_id, decision, incident_ref, commands_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    operator_id,
                    decision,
                    incident_ref,
                    json.dumps(commands, ensure_ascii=False),
                ),
            )
            conn.commit()
            return int(cursor.lastrowid or 0)

    def list_approvals(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent approval audit records ordered newest first."""
        bounded_limit = max(1, min(limit, 200))
        with self._lock:
            conn = self._get_connection()
            rows = conn.execute(
                """
                SELECT id, created_at, operator_id, decision, incident_ref, commands_json
                FROM approval_audit
                ORDER BY id DESC
                LIMIT ?
                """,
                (bounded_limit,),
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "created_at": str(row["created_at"]),
                "operator_id": str(row["operator_id"]),
                "decision": str(row["decision"]),
                "incident_ref": str(row["incident_ref"]),
                "commands": json.loads(str(row["commands_json"])),
            }
            for row in rows
        ]

    def enqueue_alert(
        self,
        fingerprint: str,
        alertname: str,
        raw_log: str,
        service_hint: str | None = None,
    ) -> int:
        """Persist a firing Alertmanager alert as pending in alert_queue and return its row ID."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._get_connection()
            cursor = conn.execute(
                """
                INSERT INTO alert_queue (
                    created_at, updated_at, fingerprint, alertname,
                    raw_log, service_hint, status, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending', '')
                """,
                (now_iso, now_iso, fingerprint, alertname, raw_log, service_hint),
            )
            conn.commit()
            return int(cursor.lastrowid or 0)

    def claim_next_pending_alert(self) -> dict[str, Any] | None:
        """Atomically claim the oldest pending alert_queue row and mark it processing."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._get_connection()
            row = conn.execute(
                """
                SELECT id, fingerprint, alertname, raw_log, service_hint, attempts
                FROM alert_queue
                WHERE status = 'pending'
                ORDER BY id ASC
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                return None
            new_attempts = int(row["attempts"] or 0) + 1
            conn.execute(
                "UPDATE alert_queue SET status = 'processing', attempts = ?, updated_at = ? WHERE id = ?",
                (new_attempts, now_iso, int(row["id"])),
            )
            conn.commit()
            return {
                "id": int(row["id"]),
                "fingerprint": str(row["fingerprint"]),
                "alertname": str(row["alertname"]),
                "raw_log": str(row["raw_log"]),
                "service_hint": row["service_hint"],
                "attempts": new_attempts,
            }

    def requeue_alert_for_retry(self, job_id: int, error_message: str, max_attempts: int = 3) -> str:
        """Return a busy/transient job to pending if attempts < max_attempts, else mark failed."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._get_connection()
            row = conn.execute("SELECT attempts FROM alert_queue WHERE id = ?", (job_id,)).fetchone()
            attempts = int(row["attempts"] or 0) if row is not None else max_attempts
            new_status = "pending" if attempts < max_attempts else "failed"
            conn.execute(
                "UPDATE alert_queue SET status = ?, updated_at = ?, error_message = ? WHERE id = ?",
                (new_status, now_iso, error_message[:300], job_id),
            )
            conn.commit()
            return new_status

    def mark_alert_done(self, job_id: int) -> None:
        """Mark an alert_queue row as completed."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._get_connection()
            conn.execute(
                "UPDATE alert_queue SET status = 'done', updated_at = ?, error_message = '' WHERE id = ?",
                (now_iso, job_id),
            )
            conn.commit()

    def mark_alert_failed(self, job_id: int, error_message: str) -> None:
        """Mark an alert_queue row as failed with a concise error description."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._get_connection()
            conn.execute(
                "UPDATE alert_queue SET status = 'failed', updated_at = ?, error_message = ? WHERE id = ?",
                (now_iso, error_message[:300], job_id),
            )
            conn.commit()

    def reset_orphaned_alerts(self) -> int:
        """Reset any interrupted 'processing' rows back to 'pending' on restart."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._get_connection()
            cursor = conn.execute(
                "UPDATE alert_queue SET status = 'pending', updated_at = ? WHERE status = 'processing'",
                (now_iso,),
            )
            conn.commit()
            return int(cursor.rowcount or 0)

    def get_alert_queue_counts(self) -> dict[str, int]:
        """Return alert_queue counts grouped by status."""
        counts = {"pending": 0, "processing": 0, "done": 0, "failed": 0}
        with self._lock:
            conn = self._get_connection()
            rows = conn.execute("SELECT status, COUNT(*) AS cnt FROM alert_queue GROUP BY status").fetchall()
        for row in rows:
            key = str(row["status"])
            if key in counts:
                counts[key] = int(row["cnt"])
        return counts

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
                self._initialized_path = None


state_store = SQLiteStateStore()
