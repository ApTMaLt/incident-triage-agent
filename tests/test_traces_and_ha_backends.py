"""Hermetic unit tests for Jaeger/Tempo TraceClient, live trace fusion, PostgresStateStore, and PgVectorStore."""

from __future__ import annotations

import json
from typing import Any

import httpx
import numpy as np
import pytest

from src.agent.telemetry_localizer import collect_live_multimodal_telemetry, localize_from_telemetry
from src.connectors.traces import TraceClient, summarize_jaeger_traces
from src.core.postgres_store import POSTGRES_SCHEMA_SQL, PostgresStateStore
from src.mcp_server import IncidentMCPServer
from src.rag.pgvector_store import PgVectorStore, build_pgvector_schema_sql


def _sample_jaeger_payload(split_sec: int) -> dict[str, Any]:
    before_us = (split_sec - 30) * 1_000_000
    during_us = (split_sec + 10) * 1_000_000
    return {
        "data": [
            {
                "traceID": "t-before",
                "processes": {"p1": {"serviceName": "api"}, "p2": {"serviceName": "db"}},
                "spans": [
                    {"spanID": "s1", "processID": "p1", "startTime": before_us, "duration": 20_000, "tags": []},
                    {
                        "spanID": "s2",
                        "processID": "p2",
                        "startTime": before_us + 2_000,
                        "duration": 10_000,
                        "references": [{"refType": "CHILD_OF", "spanID": "s1"}],
                        "tags": [],
                    },
                ],
            },
            {
                "traceID": "t-during",
                "processes": {"p1": {"serviceName": "api"}, "p2": {"serviceName": "db"}},
                "spans": [
                    {"spanID": "s3", "processID": "p1", "startTime": during_us, "duration": 520_000, "tags": []},
                    {
                        "spanID": "s4",
                        "processID": "p2",
                        "startTime": during_us + 5_000,
                        "duration": 500_000,
                        "references": [{"refType": "CHILD_OF", "spanID": "s3"}],
                        "tags": [{"key": "error", "value": True}],
                    },
                ],
            },
        ]
    }


def test_trace_client_not_configured_and_jaeger_parsing() -> None:
    """TraceClient returns not_configured when unset and parses Jaeger/Tempo spans into anomalies + graph."""
    unconfigured = TraceClient(base_url="")
    assert unconfigured.query_traces("api")["status"] == "not_configured"

    split_sec = 1_700_000_600
    payload = _sample_jaeger_payload(split_sec)
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=payload))
    client = TraceClient(base_url="http://jaeger.local:16686", transport=transport)
    res = client.query_traces("api", start_sec=split_sec - 60, end_sec=split_sec + 60, limit=10)
    assert res["status"] == "ok"
    assert res["count"] == 2

    anomalies, graph = summarize_jaeger_traces(res["traces"], split_ts_sec=split_sec)
    assert graph == {"api": ["db"]}
    assert anomalies["db"]["self_time_series"]["before"] == [10.0]
    assert anomalies["db"]["self_time_series"]["during"] == [500.0]
    assert anomalies["db"]["error_series"]["during"] == [1.0]

    # Live multimodal fusion routes directly into trace_localizer / localize_from_telemetry.
    telemetry = collect_live_multimodal_telemetry(
        trace_client=client,
        trace_services=["api"],
        now_ts=float(split_sec + 60),
        during_minutes=1,
        before_minutes=5,
        include_logs=False,
    )
    assert telemetry is not None
    assert "service_trace_anomalies" in telemetry
    assert telemetry["trace_graph"] == {"api": ["db"]}
    loc = localize_from_telemetry(telemetry)
    assert loc.root_service == "db"


def test_mcp_server_exposes_query_traces_tool(monkeypatch) -> None:
    """MCP server lists query_traces and routes calls cleanly."""
    import src.mcp_server as mcp_mod

    monkeypatch.setitem(mcp_mod.IncidentMCPServer.__init__.__globals__, "query_traces", lambda service, **kw: {"status": "ok", "service": service})
    server = IncidentMCPServer()
    listed = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert listed is not None
    names = {t["name"] for t in listed["result"]["tools"]}
    assert "query_traces" in names
    called = server.handle_request(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "query_traces", "arguments": {"service": "api"}}}
    )
    assert called is not None
    body = json.loads(called["result"]["content"][0]["text"])
    assert body == {"status": "ok", "service": "api"}


class _FakeCursor:
    def __init__(self, log: list[tuple[str, Any]], fetch_queue: list[Any]) -> None:
        self._log = log
        self._fetch_queue = fetch_queue
        self.rowcount = 1

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def execute(self, sql: str, params: Any = None) -> None:
        self._log.append((" ".join(sql.split()), params))

    def fetchone(self) -> Any:
        return self._fetch_queue.pop(0) if self._fetch_queue else None

    def fetchall(self) -> list[Any]:
        return self._fetch_queue.pop(0) if self._fetch_queue else []


class _FakeConn:
    def __init__(self, log: list[tuple[str, Any]], fetch_queue: list[Any]) -> None:
        self._log = log
        self._fetch_queue = fetch_queue
        self.committed = False

    def __enter__(self) -> _FakeConn:
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._log, self._fetch_queue)

    def commit(self) -> None:
        self.committed = True


def test_postgres_state_store_ddl_and_skip_locked_queue() -> None:
    """PostgresStateStore validates DSN, runs idempotent DDL, and uses FOR UPDATE SKIP LOCKED."""
    with pytest.raises(ValueError, match="POSTGRES_DSN"):
        PostgresStateStore(dsn="")

    log: list[tuple[str, Any]] = []
    fetch_q: list[Any] = [None, (7,), (7, "fp-1", "HighErr", "boom", "api", 1), (42,)]
    store = PostgresStateStore(conn_factory=lambda: _FakeConn(log, fetch_q))

    assert store.check_and_record_fingerprint("fp-1", 300.0) is False
    row_id = store.enqueue_alert("fp-1", "HighErr", "boom", service_hint="api")
    assert row_id == 7
    job = store.claim_next_pending_alert()
    assert job is not None and job["id"] == 7 and job["attempts"] == 1
    assert store.record_approval(operator_id="op1", decision="approved", incident_ref="inc-7", commands=["echo ok"]) == 42
    assert any("FOR UPDATE SKIP LOCKED" in sql for sql, _ in log)
    assert "CREATE TABLE IF NOT EXISTS alert_queue" in POSTGRES_SCHEMA_SQL


def test_postgres_state_store_api_parity_and_dependency_wiring(monkeypatch) -> None:
    """PostgresStateStore matches SQLiteStateStore public methods and is selected by get_state_store()."""
    from datetime import datetime, timezone

    import src.api.dependencies as deps
    import src.core.config as cfg_mod
    from src.core.storage import SQLiteStateStore
    from src.schemas.incident import IncidentReport, SeverityLevel

    sqlite_methods = {name for name in dir(SQLiteStateStore) if not name.startswith("_") and name != "db_path"}
    pg_methods = {name for name in dir(PostgresStateStore) if not name.startswith("_")}
    missing = sqlite_methods - pg_methods
    assert not missing, f"PostgresStateStore missing SQLiteStateStore methods: {sorted(missing)}"

    now = datetime.now(timezone.utc)
    log: list[tuple[str, Any]] = []
    fetch_q: list[Any] = [
        (9,),  # record_incident
        [(9, now, "webhook", "api", "HIGH", "Boom", "api_err.md", True, 0, "Root cause")],  # list_incidents
        [(3, now, "op1", "approved", "inc-9", '["echo ok"]')],  # list_approvals
        (1,),  # requeue_alert_for_retry -> attempts=1 < 3 => pending
        [("pending", 2), ("done", 5)],  # get_alert_queue_counts
    ]
    pg = PostgresStateStore(conn_factory=lambda: _FakeConn(log, fetch_q))
    report = IncidentReport(
        service_name="api",
        severity=SeverityLevel.HIGH,
        error_signature="Boom",
        root_cause="Root cause",
        runbook_source="api_err.md",
        runbook_relevant=True,
    )
    assert pg.record_incident(report, source="webhook") == 9
    incidents = pg.list_incidents(limit=10)
    assert len(incidents) == 1 and incidents[0]["service_name"] == "api" and incidents[0]["runbook_relevant"] is True
    approvals = pg.list_approvals(limit=10)
    assert len(approvals) == 1 and approvals[0]["commands"] == ["echo ok"]
    assert pg.requeue_alert_for_retry(7, "busy") == "pending"
    pg.mark_alert_done(7)
    pg.mark_alert_failed(8, "err")
    assert pg.reset_orphaned_alerts() == 1
    assert pg.get_alert_queue_counts() == {"pending": 2, "processing": 0, "done": 5, "failed": 0}
    assert pg.prune_old_records(max_rows=100)["incident_history"] == 1
    pg.clear_fingerprints()
    pg.close()

    # Dependency factory switches cleanly based on settings.postgres_dsn.
    deps.reset_state_store_cache()
    try:
        monkeypatch.setattr(cfg_mod.settings, "postgres_dsn", "")
        assert isinstance(deps.get_state_store(), SQLiteStateStore)
        monkeypatch.setattr(cfg_mod.settings, "postgres_dsn", "postgresql://u:p@localhost:5432/db")
        selected = deps.get_state_store()
        assert isinstance(selected, PostgresStateStore)
        assert deps.get_state_store() is selected
    finally:
        deps.reset_state_store_cache()


def test_webhook_worker_wires_trace_client_when_jaeger_configured(monkeypatch) -> None:
    """triage_alert_sync forwards trace_client and service_hint when settings.jaeger_url is set."""
    from types import SimpleNamespace

    import src.api.webhook_worker as worker
    from src.schemas.incident import IncidentReport, SeverityLevel

    captured: dict[str, Any] = {}

    def _fake_collect(prom, loki, **kwargs):
        captured["prom"] = prom
        captured["loki"] = loki
        captured.update(kwargs)
        return {"trace_graph": {"api": ["db"]}}

    fake_report = IncidentReport(
        service_name="api",
        severity=SeverityLevel.MEDIUM,
        error_signature="Timeout",
        root_cause="db slow",
        runbook_source="none",
        runbook_relevant=False,
    )
    fake_orch = SimpleNamespace(
        analyze_incident=lambda **kw: (captured.setdefault("telemetry", kw.get("telemetry")), fake_report)[1]
    )
    fake_store = SimpleNamespace(record_incident=lambda report, source="webhook": 1)

    monkeypatch.setattr(worker.settings, "prometheus_url", "")
    monkeypatch.setattr(worker.settings, "loki_url", "")
    monkeypatch.setattr(worker.settings, "multimodal_live_logs_enabled", False)
    monkeypatch.setattr(worker.settings, "jaeger_url", "http://jaeger.local:16686")
    monkeypatch.setattr(worker, "collect_live_multimodal_telemetry", _fake_collect)
    monkeypatch.setattr(worker, "notify_telegram_alert", lambda *a, **kw: None)

    outcome = worker.triage_alert_sync("fp-trace", "SlowApi", "timeout", "api", fake_orch, fake_store)
    assert outcome.status == "analyzed"
    assert captured["trace_client"] is worker.trace_client
    assert captured["trace_services"] == ["api"]
    assert captured["telemetry"] == {"trace_graph": {"api": ["db"]}}


def test_pgvector_store_ddl_validation_and_search() -> None:
    """PgVectorStore blocks invalid SQL identifiers/dims and returns Chroma-compatible cosine matches."""
    with pytest.raises(ValueError, match="Invalid SQL table identifier"):
        build_pgvector_schema_sql("bad; DROP TABLE x;", 1024)
    with pytest.raises(ValueError, match="Invalid embedding dim"):
        build_pgvector_schema_sql("runbook_embeddings", 0)

    ddl = build_pgvector_schema_sql("runbook_embeddings", 1024)
    assert "vector(1024)" in ddl and "hnsw" in ddl

    log: list[tuple[str, Any]] = []
    fetch_q: list[Any] = [[("rb_1", "# Nginx 504", {"source_file": "nginx_504.md"}, 0.12)]]
    vs = PgVectorStore(table_name="runbook_embeddings", embedding_dim=4, conn_factory=lambda: _FakeConn(log, fetch_q))
    vec = np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    vs.upsert_embeddings(["rb_1"], [vec], ["# Nginx 504"], [{"source_file": "nginx_504.md"}])
    hits = vs.search_by_embedding(vec, n_results=3)
    assert hits == [{"id": "rb_1", "document": "# Nginx 504", "metadata": {"source_file": "nginx_504.md"}, "distance": 0.12}]
    assert any("embedding <=> %s::vector" in sql for sql, _ in log)
