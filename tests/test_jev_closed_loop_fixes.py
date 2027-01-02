"""Tests for live FAST_PATH audit sampling, dual-gate 3084d retraining, and non-oracle in_stack_v1 eval."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.eval_instack_benchmark import resolve_service_hint
from scripts.retrain_jev_3084 import GateSplit, train_and_gate_3084
from src.agent.fast_path import run_fast_path
from src.jev.arbiter import RouteDecision


class _FakeArbiter:
    active_model = SimpleNamespace(version="v10-test", feature_dim=11, pair_mode=None, requires_reranker=False)
    exemplar_memory = None

    @staticmethod
    def route(*_args, **_kwargs):
        return RouteDecision(route="FAST_PATH", confidence=0.96, reason="calibrated_confidence_and_rrf_agreement", agreement_passed=True)

    @staticmethod
    def build_fast_path_report(**kwargs):
        return SimpleNamespace(execution_route="FAST_JEV", service_name=kwargs["service_name"])


def _run_fp(tmp_path, *, audit_rate: float, shadow_path=None):
    target_path = shadow_path if shadow_path is not None else tmp_path / "shadow.jsonl"
    settings_obj = SimpleNamespace(
        jev_enabled=True,
        jev_exemplar_enabled=False,
        jev_shadow_mode=False,
        jev_shadow_log_path=str(target_path),
        jev_audit_sample_rate=audit_rate,
        jev_fingerprint_policy="off",
        jev_probe_policy="allow_unavailable",
        jev_probe_missing_policy="allow",
    )
    match = {
        "matches": [
            {
                "source_file": "postgresql_pool_exhaustion.md",
                "title": "PG Pool",
                "rrf_score": 0.03,
                "bm25_rank": 1,
                "relevance_distance": 0.05,
            }
        ]
    }
    return run_fast_path(
        _FakeArbiter(),
        "FATAL: token=abc123 too many clients",
        "postgresql",
        0.0,
        search_fn=lambda **_kw: match,
        health_fn=lambda _svc: {"status": "HEALTHY", "host": "127.0.0.1", "port": 5432},
        reranker=SimpleNamespace(_get_scores=lambda *_a: [0.9]),
        settings_obj=settings_obj,
        telemetry_grounded=True,
    )


def test_live_fast_path_audit_sampling(tmp_path):
    """audit_rate=1.0 writes sanitized audit_sample=true; rate=0.0 writes nothing; I/O error never breaks triage."""
    log_file = tmp_path / "shadow.jsonl"
    report, conf, _matches, route = _run_fp(tmp_path, audit_rate=1.0, shadow_path=log_file)
    assert route == "FAST_PATH" and report is not None and conf == 0.96
    rows = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 1
    assert rows[0]["audit_sample"] is True
    assert rows[0]["would_route"] == "FAST_PATH"
    assert "abc123" not in rows[0]["query_excerpt"]

    # Rate 0.0 must not append.
    _run_fp(tmp_path, audit_rate=0.0, shadow_path=log_file)
    rows_after = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows_after) == 1

    # Write failure (path is a directory) must never break triage.
    bad_path = tmp_path / "dir_not_file"
    bad_path.mkdir()
    report2, _c2, _m2, route2 = _run_fp(tmp_path, audit_rate=1.0, shadow_path=bad_path)
    assert route2 == "FAST_PATH" and report2 is not None


def _make_synthetic_3084(seed: int, n_per_class: int = 12):
    rng = np.random.default_rng(seed)
    pos = rng.normal(loc=0.5, scale=0.3, size=(n_per_class, 3084)).astype(np.float32)
    neg = rng.normal(loc=-0.5, scale=0.3, size=(n_per_class, 3084)).astype(np.float32)
    X = np.vstack([pos, neg])
    y = np.concatenate([np.ones(n_per_class, dtype=int), np.zeros(n_per_class, dtype=int)])
    return X, y


def test_retrain_jev_3084_dual_gate_pass_and_reject(tmp_path):
    """Passing both cal and anchor gates saves atomically; failing anchor wrb leaves target file untouched."""
    X_tr, y_tr = _make_synthetic_3084(1, n_per_class=16)
    X_cal, y_cal = _make_synthetic_3084(2, n_per_class=12)
    X_anc, y_anc = _make_synthetic_3084(3, n_per_class=12)

    out_path = tmp_path / "router_model_v9_lora.json"
    cal_split = GateSplit(features=X_cal, labels=y_cal, service_mismatch=np.zeros(len(y_cal), dtype=np.float32))
    anc_ok = GateSplit(
        features=X_anc,
        labels=y_anc,
        service_mismatch=np.zeros(len(y_anc), dtype=np.float32),
        top_sources=["pg_pool.md"] * len(y_anc),
        gold_sources=["pg_pool.md"] * 12 + [""] * 12,
    )

    ok_res = train_and_gate_3084(
        X_tr,
        y_tr,
        cal_split,
        anc_ok,
        out_path=out_path,
        embedding_model="Qwen/Qwen3-Embedding-0.6B-LoRA-v1",
        embedding_dim=1024,
        requires_onnx=True,
    )
    assert ok_res.swapped is True
    assert out_path.is_file()
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["pair_mode"] == "full_q_no_rr"
    assert saved["feature_dim"] == 3084
    assert saved["requires_onnx"] is True
    assert saved["embedding_model"] == "Qwen/Qwen3-Embedding-0.6B-LoRA-v1"
    assert "tau_hi" in saved and "tau_lo" in saved and "cal_fpr_upper_95" in saved
    before_bytes = out_path.read_bytes()

    # Now force a wrong-runbook error on the global anchor split -> must reject and preserve out_path.
    anc_bad_wrb = GateSplit(
        features=X_anc,
        labels=y_anc,
        service_mismatch=np.zeros(len(y_anc), dtype=np.float32),
        top_sources=["nginx_504.md"] * len(y_anc),
        gold_sources=["pg_pool.md"] * 12 + [""] * 12,
    )
    bad_res = train_and_gate_3084(
        X_tr,
        y_tr,
        cal_split,
        anc_bad_wrb,
        out_path=out_path,
        embedding_model="Qwen/Qwen3-Embedding-0.6B-LoRA-v1",
        embedding_dim=1024,
        requires_onnx=True,
    )
    assert bad_res.swapped is False
    assert any("anchor_wrb_nonzero" in g for g in bad_res.failed_gates)
    assert out_path.read_bytes() == before_bytes


def test_eval_instack_resolve_service_hint_modes():
    """auto never leaks ep['root_service']; none returns empty; oracle returns ground truth."""
    ep = {
        "root_service": "postgresql",
        "raw_log": "ERROR: connection refused on backend upstream",
    }
    with patch("scripts.eval_instack_benchmark.detect_target_service", return_value=None):
        assert resolve_service_hint(ep, "auto") == ""
    assert resolve_service_hint(ep, "none") == ""
    assert resolve_service_hint(ep, "oracle") == "postgresql"

    ep_with_tel = {
        "root_service": "postgresql",
        "raw_log": "timeout",
        "telemetry_localization": {"root_service": "redis"},
    }
    assert resolve_service_hint(ep_with_tel, "auto") == "redis"
