"""Opt-in multi-replica PostgreSQL state store (mirroring SQLiteStateStore API).

Uses lazy ``import psycopg`` so local single-replica SQLite deployments require
ZERO PostgreSQL packages. Claiming queue jobs uses ``FOR UPDATE SKIP LOCKED``
for safe concurrent consumption across multiple API workers/replicas.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

from src.core.config import settings

POSTGRES_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS alert_dedup (
    fingerprint TEXT PRIMARY KEY,
    expires_at DOUBLE PRECISION NOT NULL
);
CREATE TABLE IF NOT EXISTS incident_history (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    source TEXT NOT NULL,
    service_name TEXT,
    severity TEXT NOT NULL,
    error_signature TEXT NOT NULL,
    runbook_source TEXT NOT NULL,
    runbook_relevant BOOLEAN NOT NULL,
    dangerous_count INTEGER NOT NULL,
    summary TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS approval_audit (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    operator_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    incident_ref TEXT NOT NULL,
    commands_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS alert_queue (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    fingerprint TEXT NOT NULL,
    alertname TEXT NOT NULL,
    raw_log TEXT NOT NULL,
    service_hint TEXT,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    error_message TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_alert_queue_status_id ON alert_queue (status, id);
"""


def _import_psycopg() -> Any:
    try:
        import psycopg  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "PostgreSQL backend requires 'psycopg[binary]'. Install it with: pip install 'psycopg[binary]>=3.2'"
        ) from exc
    return psycopg


class PostgresStateStore:
    """Multi-replica state store backed by PostgreSQL (opt-in via POSTGRES_DSN)."""

    def __init__(self, dsn: str | None = None, *, conn_factory: Any = None) -> None:
        self._dsn = (dsn if dsn is not None else settings.postgres_dsn).strip()
        if not self._dsn and conn_factory is None:
            raise ValueError("POSTGRES_DSN must be set to use PostgresStateStore")
        self._conn_factory = conn_factory
        self._schema_ready = False

    def _connect(self) -> Any:
        if self._conn_factory is not None:
            return self._conn_factory()
        psycopg = _import_psycopg()
        return psycopg.connect(self._dsn)

    def ensure_schema(self) -> None:
        """Create tables and indexes idempotently."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(POSTGRES_SCHEMA_SQL)
            conn.commit()
        self._schema_ready = True

    def _ensure_once(self) -> None:
        if not self._schema_ready:
            self.ensure_schema()

    def check_and_record_fingerprint(self, fingerprint: str, ttl_seconds: float) -> bool:
        """Return True if fingerprint is still active; otherwise record it and return False."""
        self._ensure_once()
        now = time.time()
        expires_at = now + max(0.0, ttl_seconds)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM alert_dedup WHERE expires_at <= %s", (now,))
                cur.execute("SELECT expires_at FROM alert_dedup WHERE fingerprint = %s", (fingerprint,))
                row = cur.fetchone()
                if row is not None and float(row[0]) > now:
                    conn.commit()
                    return True
                cur.execute(
                    "INSERT INTO alert_dedup (fingerprint, expires_at) VALUES (%s, %s) "
                    "ON CONFLICT (fingerprint) DO UPDATE SET expires_at = EXCLUDED.expires_at",
                    (fingerprint, expires_at),
                )
            conn.commit()
        return False

    def delete_fingerprint(self, fingerprint: str) -> None:
        """Release a deduplication fingerprint."""
        self._ensure_once()
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM alert_dedup WHERE fingerprint = %s", (fingerprint,))
            conn.commit()

    def enqueue_alert(
        self,
        *,
        fingerprint: str,
        alertname: str,
        raw_log: str,
        service_hint: str | None = None,
    ) -> int:
        """Insert a pending alert job into alert_queue and return its row id."""
        self._ensure_once()
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO alert_queue (created_at, updated_at, fingerprint, alertname, raw_log, service_hint, status) "
                    "VALUES (%s, %s, %s, %s, %s, %s, 'pending') RETURNING id",
                    (now_iso, now_iso, fingerprint, alertname, raw_log, service_hint),
                )
                row_id = int(cur.fetchone()[0])
            conn.commit()
        return row_id

    def claim_next_alert(self) -> dict[str, Any] | None:
        """Atomically claim the oldest pending alert across multiple replicas using SKIP LOCKED."""
        self._ensure_once()
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    WITH next_job AS (
                        SELECT id FROM alert_queue
                        WHERE status = 'pending'
                        ORDER BY id ASC
                        FOR UPDATE SKIP LOCKED
                        LIMIT 1
                    )
                    UPDATE alert_queue q
                    SET status = 'processing', attempts = q.attempts + 1, updated_at = NOW()
                    FROM next_job
                    WHERE q.id = next_job.id
                    RETURNING q.id, q.fingerprint, q.alertname, q.raw_log, q.service_hint, q.attempts
                    """
                )
                row = cur.fetchone()
            conn.commit()
        if row is None:
            return None
        return {
            "id": int(row[0]),
            "fingerprint": str(row[1]),
            "alertname": str(row[2]),
            "raw_log": str(row[3]),
            "service_hint": row[4],
            "attempts": int(row[5]),
        }

    def record_approval(
        self,
        *,
        operator_id: str,
        decision: str,
        incident_ref: str,
        commands: list[str],
    ) -> int:
        """Append a HITL approval audit record."""
        self._ensure_once()
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO approval_audit (operator_id, decision, incident_ref, commands_json) "
                    "VALUES (%s, %s, %s, %s) RETURNING id",
                    (operator_id, decision, incident_ref, json.dumps(commands, ensure_ascii=False)),
                )
                row_id = int(cur.fetchone()[0])
            conn.commit()
        return row_id
