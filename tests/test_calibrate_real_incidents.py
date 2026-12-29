"""Hermetic unit tests for scripts/calibrate_real_incidents.py (fixtures only, not production metrics)."""

from __future__ import annotations

import json
import subprocess
import sys

from scripts.calibrate_real_incidents import (
    calibrate,
    load_and_sanitize_records,
    split_records,
)


def test_missing_dataset_reports_honest_awaiting_status(tmp_path) -> None:
    """Missing real dataset exits cleanly without generating synthetic stand-in metrics."""
    missing = tmp_path / "does_not_exist.jsonl"
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.calibrate_real_incidents", "--input", str(missing)],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["status"] == "awaiting_real_incidents"
    assert "synthetic" in payload["message"].lower()


def test_sanitization_and_malformed_row_handling(tmp_path) -> None:
    """Raw secrets are scrubbed by LogSanitizer and malformed rows are counted as skipped."""
    src = tmp_path / "fixture.jsonl"
    rows = [
        json.dumps(
            {
                "timestamp": "2026-12-01T00:00:00Z",
                "group": "g1",
                "service": "postgresql",
                "raw_log": "ERROR password=supersecretvalue123 token=tok_abc999",
                "runbook_source": "pg_pool.md",
                "label": 1,
                "pos_sim": 0.92,
                "neg_sim": 0.30,
            }
        ),
        "{broken json",
        json.dumps({"label": 9, "pos_sim": 0.5}),
    ]
    src.write_text("\n".join(rows), encoding="utf-8")
    loaded, skipped = load_and_sanitize_records(src)
    assert len(loaded) == 1
    assert skipped == 2
    assert "supersecretvalue123" not in loaded[0]["sanitized_log"]
    assert "tok_abc999" not in loaded[0]["sanitized_log"]


def test_calibrate_splits_without_leakage_and_reports_clopper_pearson() -> None:
    """Group and chronological splits never leak held_out_test rows into dev selection."""
    # Unit-test fixture: dev has clean separation at 0.85; held_out_test has 1 borderline negative.
    fixture = [
        {"timestamp": "t1", "group": "g1", "service": "pg", "runbook_source": "a.md", "label": 1, "pos_sim": 0.90, "neg_sim": 0.20, "service_mismatch": False},
        {"timestamp": "t2", "group": "g1", "service": "pg", "runbook_source": "a.md", "label": 0, "pos_sim": 0.72, "neg_sim": 0.20, "service_mismatch": False},
        {"timestamp": "t3", "group": "g2", "service": "pg", "runbook_source": "b.md", "label": 1, "pos_sim": 0.88, "neg_sim": 0.20, "service_mismatch": False},
        {"timestamp": "t4", "group": "g2", "service": "pg", "runbook_source": "b.md", "label": 0, "pos_sim": 0.78, "neg_sim": 0.20, "service_mismatch": False},
        # Held-out test rows (strictly later timestamp and distinct group g3).
        {"timestamp": "t5", "group": "g3", "service": "redis", "runbook_source": "c.md", "label": 1, "pos_sim": 0.91, "neg_sim": 0.10, "service_mismatch": False},
        {"timestamp": "t6", "group": "g3", "service": "redis", "runbook_source": "c.md", "label": 0, "pos_sim": 0.86, "neg_sim": 0.10, "service_mismatch": False},
    ]
    dev_g, test_g = split_records(fixture, split_mode="group", dev_ratio=0.66)
    assert {r["group"] for r in dev_g}.isdisjoint({r["group"] for r in test_g})

    res = calibrate(fixture, split_mode="time", dev_ratio=0.66)
    assert res["status"] == "ok"
    assert res["dev"]["fp"] == 0
    assert res["held_out_test"]["n_total"] == 2
    assert 0.0 < res["held_out_test"]["fpr_upper_95"] <= 1.0
    assert res["warnings"]
