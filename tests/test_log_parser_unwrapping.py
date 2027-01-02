"""Tests for standard JSON/logfmt wrapper unwrapping in log_parser and WAL checkpointing in ExemplarMemory."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from src.agent.tools.log_parser import strip_transport_wrappers
from src.jev.exemplar_memory import ExemplarMemory


def test_unwrap_json_and_nested_json_msg() -> None:
    nested = (
        '{"ts": "2026-12-31T18:01:12+00:00", "level": "ERROR", "svc": "billing-svc", '
        '"msg": "HTTP 500 (33.5 ms): {\\"ok\\":false,\\"error\\":\\"OutOfMemoryError: command not allowed when used memory > \'maxmemory\'.\\"}"}'
    )
    cleaned = strip_transport_wrappers(nested)
    assert cleaned == "OutOfMemoryError: command not allowed when used memory > 'maxmemory'."

    # Double-escaped JSON payload (live in_stack_v1 pg_pool_exhaustion / redis_misconf pattern) must never collapse to '{\'.
    double_esc = (
        '{"ts": "2026-12-31T17:55:46Z", "level": "ERROR", "svc": "billing-svc", '
        '"msg": "HTTP 500 (37.9 ms): {\\"ok\\":false,\\"error\\":\\"OperationalError: FATAL: sorry, too many clients already\\"}"}'
    )
    cleaned_de = strip_transport_wrappers(double_esc)
    assert "OperationalError" in cleaned_de and "too many clients" in cleaned_de


def test_unwrap_logfmt_and_json_variants() -> None:
    logfmt = (
        'level=error ts=2026-12-31T17:57:35+00:00 service=billing-svc region=eu-west '
        'msg="HTTP 500 (1500.0 ms): ERROR: deadlock detected"'
    )
    assert strip_transport_wrappers(logfmt) == "ERROR: deadlock detected"

    j_message = '{"level":"error","message":"Connection refused on port 5432"}'
    assert strip_transport_wrappers(j_message) == "Connection refused on port 5432"

    j_detail = '{"status":500,"detail":"FATAL: remaining connection slots are reserved"}'
    assert strip_transport_wrappers(j_detail) == "FATAL: remaining connection slots are reserved"

    j_trunc = '{"ts":"2026-12-31","msg":"ERROR: deadlock detected while updating orders'
    assert strip_transport_wrappers(j_trunc) == "ERROR: deadlock detected while updating orders"

    # Plain raw incident line stays intact (except timestamp prefix stripping)
    raw = "FATAL: sorry, too many clients already"
    assert strip_transport_wrappers(raw) == raw


def test_exemplar_memory_wal_checkpoint_persists_immediately(tmp_path: Path) -> None:
    db_path = tmp_path / "exemplars.db"
    mem = ExemplarMemory(db_path)
    vec = np.ones(4, dtype=np.float32)
    mem.add(vec, runbook_source="redis_oom_maxmemory.md", label=1, service="redis", signature="oom")

    # Separate reader sees the committed row immediately on the main DB file after PASSIVE checkpoint.
    conn = sqlite3.connect(str(db_path))
    try:
        cnt = conn.execute("SELECT COUNT(*) FROM exemplars").fetchone()[0]
    finally:
        conn.close()
    assert cnt == 1
