"""Regression tests for deep audit Wave 3 P2 fixes (#8, #9, #10)."""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts.eval_e2e import select_cases
from scripts.run_jev_ablation import load_feedback_records
from src.agent.tools.network import NetworkDiagnostics
from src.mining.process_miner import ProcessMiner


def test_p2_10_network_diagnostics_uses_create_connection() -> None:
    """NetworkDiagnostics must use socket.create_connection for dual-stack IPv4/IPv6 support."""
    diag = NetworkDiagnostics(timeout=1.5)
    fake_sock = MagicMock()
    fake_sock.__enter__.return_value = fake_sock
    fake_sock.__exit__.return_value = False
    with patch("src.agent.tools.network.socket.create_connection", return_value=fake_sock) as mock_conn:
        res = diag.check_health("postgresql")
    assert res["status"] == "HEALTHY"
    mock_conn.assert_called()
    assert mock_conn.call_args.kwargs.get("timeout") == 1.5


def test_p2_9_process_miner_caches_by_mtime_ns(tmp_path: Path) -> None:
    """ProcessMiner caches topology graph and CSV cases until file mtime_ns changes."""
    svc_file = tmp_path / "services.json"
    svc_file.write_text(
        json.dumps({"services": {"api": {"host": "127.0.0.1", "ports": [8000], "depends_on": ["db"]}}}),
        encoding="utf-8",
    )
    csv_file = tmp_path / "traces.csv"
    csv_file.write_text(
        "case_id,timestamp,service,activity,actor\n"
        "c1,2026-01-01T00:00:00Z,db,down,sys\n"
        "c1,2026-01-01T00:00:01Z,api,error,sys\n",
        encoding="utf-8",
    )

    miner = ProcessMiner(event_logs_path=csv_file, services_config_path=svc_file)
    first_graph = miner.build_topology_graph()
    second_graph = miner.build_topology_graph()
    assert first_graph is second_graph

    first_cases = miner._load_cases()
    second_cases = miner._load_cases()
    assert first_cases is second_cases

    # Bump mtime_ns to trigger cache invalidation
    new_mtime = csv_file.stat().st_mtime_ns + 10_000_000
    os.utime(csv_file, ns=(new_mtime, new_mtime))
    third_cases = miner._load_cases()
    assert third_cases is not first_cases


def test_p2_9_load_feedback_records_sets_sample_weight(tmp_path: Path) -> None:
    """load_feedback_records should parse valid JSONL lines with sample_weight=2.0 and skip bad lines."""
    fb_file = tmp_path / "feedback.jsonl"
    fb_file.write_text(
        "\n".join(
            [
                json.dumps({"cleaned_log": "ERROR redis OOM", "service_name": "redis", "helpful": True}),
                "not-valid-json",
                json.dumps({"cleaned_log": "noise query", "service_name": "other", "helpful": False, "sample_weight": 3.0}),
            ]
        ),
        encoding="utf-8",
    )
    records = load_feedback_records(fb_file)
    assert len(records) == 2
    assert records[0]["label"] == 1
    assert records[0]["sample_weight"] == 2.0
    assert records[1]["label"] == 0
    assert records[1]["sample_weight"] == 3.0


def test_p2_8_eval_e2e_core20_subset() -> None:
    """select_cases(..., subset='core20') must return 20 balanced cases containing positives and negatives."""
    bench_path = Path(__file__).resolve().parent.parent / "data" / "benchmark_cases.json"
    cases = json.loads(bench_path.read_text(encoding="utf-8"))
    core = select_cases(cases, subset="core20")
    assert len(core) == 20
    assert any(case.get("expected_source") for case in core)
    assert any(not case.get("expected_source") for case in core)
