"""Unit tests for z_col gray-zone FAST_ASSIST gate, GroupKFold retrain, and honest L1 fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.retrain_jev_3084 import (
    GateSplit,
    compute_runbook_bg_stats,
    fit_zcol_gate,
    train_and_gate_3084,
    vectorize_feedback_jsonl,
)
from src.agent.fast_path import run_fast_path
from src.agent.service_detector import ServiceDetector
from src.agent.telemetry_localizer import localize_from_telemetry
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import AuxRoutingSignals, RetrievalSignals, compute_z_col


def _make_scalar_artifact(*, zcol_gate: dict[str, float] | None = None, tau_hi: float = 0.73) -> JevModelArtifact:
    return JevModelArtifact(
        version="test_zcol_v1",
        coef=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        intercept=0.0,  # p = 0.50 (inside gray zone [0.30, 0.73))
        platt_a=1.0,
        platt_b=0.0,
        feature_dim=12,
        tau_hi=tau_hi,
        tau_lo=0.30,
        min_dense_margin=0.05,
        runbook_bg_stats={"postgresql_lock_timeout.md": [0.40, 0.05]},
        zcol_gate=zcol_gate,
    )


def test_zcol_gate_json_roundtrip_and_omission() -> None:
    plain = _make_scalar_artifact(zcol_gate=None)
    plain_dict = plain.to_dict()
    assert "zcol_gate" not in plain_dict
    assert JevModelArtifact.from_dict(plain_dict).zcol_gate is None

    gate = {
        "w_v10": 0.4015,
        "w_zcol": 1.0885,
        "b": 0.0718,
        "mean_v10": 0.024,
        "std_v10": 0.5281,
        "mean_zcol": 1.8859,
        "std_zcol": 1.1147,
        "tau_assist": 0.65,
    }
    art = _make_scalar_artifact(zcol_gate=gate)
    reloaded = JevModelArtifact.from_dict(json.loads(json.dumps(art.to_dict())))
    assert reloaded.zcol_gate == gate
    assert reloaded.runbook_bg_stats == {"postgresql_lock_timeout.md": [0.40, 0.05]}

    prob_high = reloaded.predict_zcol_assist_proba(0.2, 4.0)
    prob_low = reloaded.predict_zcol_assist_proba(-0.5, 0.5)
    assert prob_high is not None and prob_low is not None
    assert prob_high > 0.80
    assert prob_low < 0.30


def test_arbiter_zcol_gate_fast_assist_routing_and_guards(monkeypatch) -> None:
    gate = {
        "w_v10": 0.4,
        "w_zcol": 1.2,
        "b": 0.1,
        "mean_v10": 0.0,
        "std_v10": 0.5,
        "mean_zcol": 1.8,
        "std_zcol": 1.0,
        "tau_assist": 0.65,
    }
    art = _make_scalar_artifact(zcol_gate=gate)
    arb = SREJevArbiter(model_path=None, exemplar_memory=None)
    arb._model = art  # noqa: SLF001

    signals = RetrievalSignals(
        top1_rrf=0.032,
        top2_rrf=0.005,
        rrf_margin=0.027,
        top1_dense_sim=0.65,
        bm25_hit=1.0,
        service_match=1.0,
        top1_top2_dense_margin=0.12,
    )

    monkeypatch.setattr("src.jev.arbiter.settings.jev_assist_enabled", True)
    monkeypatch.setattr("src.jev.arbiter.settings.jev_exemplar_enabled", False)

    # Strong z_col in gray zone -> FAST_ASSIST
    dec_hi = arb._score_sync(
        np.zeros(0, dtype=np.float32),
        signals,
        top_source="postgresql_lock_timeout.md",
        detected_service="postgresql",
        aux_signals=AuxRoutingSignals(z_col=4.2),
    )
    assert dec_hi.route == "FAST_ASSIST"
    assert dec_hi.reason == "zcol_gate_fast_assist"
    assert dec_hi.agreement_passed is True

    # Weak z_col in gray zone -> SLOW_PATH (no fallback to naive tau_assist)
    dec_lo = arb._score_sync(
        np.zeros(0, dtype=np.float32),
        signals,
        top_source="postgresql_lock_timeout.md",
        detected_service="postgresql",
        aux_signals=AuxRoutingSignals(z_col=0.2),
    )
    assert dec_lo.route == "SLOW_PATH"

    # Missing agreement -> blocked from FAST_ASSIST
    weak_signals = RetrievalSignals(
        top1_rrf=0.016,
        top2_rrf=0.016,
        rrf_margin=0.0,
        top1_dense_sim=0.65,
        bm25_hit=0.0,
        service_match=1.0,
        top1_top2_dense_margin=0.01,
    )
    dec_no_agree = arb._score_sync(
        np.zeros(0, dtype=np.float32),
        weak_signals,
        top_source="postgresql_lock_timeout.md",
        detected_service="postgresql",
        aux_signals=AuxRoutingSignals(z_col=4.2),
    )
    assert dec_no_agree.route == "SLOW_PATH"

    # Hard guard blocks even strong z_col
    dec_drift = arb._score_sync(
        np.zeros(0, dtype=np.float32),
        signals,
        top_source="postgresql_lock_timeout.md",
        detected_service="postgresql",
        aux_signals=AuxRoutingSignals(z_col=4.2, has_unmatched_config_drift=1.0),
    )
    assert dec_drift.route == "SAFE_ABSTAIN"
    assert dec_drift.reason == "config_drift_unmatched_blocked"

    # Disabled flag -> SLOW_PATH
    monkeypatch.setattr("src.jev.arbiter.settings.jev_assist_enabled", False)
    dec_off = arb._score_sync(
        np.zeros(0, dtype=np.float32),
        signals,
        top_source="postgresql_lock_timeout.md",
        detected_service="postgresql",
        aux_signals=AuxRoutingSignals(z_col=4.2),
    )
    assert dec_off.route == "SLOW_PATH"


def test_fast_path_passes_aux_signals_when_zcol_gate_enabled() -> None:
    captured: dict[str, object] = {}

    class _SpyArbiter:
        exemplar_memory = None
        active_model = _make_scalar_artifact(
            zcol_gate={
                "w_v10": 0.4,
                "w_zcol": 1.2,
                "b": 0.0,
                "mean_v10": 0.0,
                "std_v10": 1.0,
                "mean_zcol": 1.0,
                "std_zcol": 1.0,
                "tau_assist": 0.65,
            }
        )

        def route(self, *args, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(route="SLOW_PATH", confidence=0.5, reason="spy", agreement_passed=True)

    settings_obj = SimpleNamespace(
        jev_enabled=True,
        jev_exemplar_enabled=False,
        jev_shadow_mode=False,
        jev_assist_enabled=True,
        jev_stage15_enabled=False,
        jev_fingerprint_policy="off",
        jev_probe_policy="allow_unavailable",
        jev_probe_missing_policy="allow",
        jev_shadow_log_path="",
        jev_fast_path_audit_rate=0.0,
    )
    matches = [
        {
            "source_file": "postgresql_lock_timeout.md",
            "title": "PostgreSQL lock timeout",
            "matched_content": "canceling statement due to lock timeout",
            "runbook_content": "canceling statement due to lock timeout",
            "relevance_distance": 0.35,  # sim = 0.65 -> z_col = (0.65 - 0.40) / 0.05 = 5.0
            "rrf_score": 0.032,
            "bm25_rank": 1,
        }
    ]
    run_fast_path(
        _SpyArbiter(),  # type: ignore[arg-type]
        "ERROR: canceling statement due to lock timeout",
        "postgresql",
        0.0,
        search_fn=lambda **_kw: {"matches": matches},
        health_fn=lambda _svc: {},
        reranker=None,
        settings_obj=settings_obj,
    )
    assert "aux_signals" in captured
    aux = captured["aux_signals"]
    assert isinstance(aux, AuxRoutingSignals)
    assert math.isclose(aux.z_col, 5.0, rel_tol=1e-3)


def test_telemetry_localizer_prefers_concrete_fallback_over_app() -> None:
    loc_concrete = localize_from_telemetry({"app_up": 0.0}, fallback_service="postgresql")
    assert loc_concrete.root_service == "postgresql"
    assert loc_concrete.reason == "app_down"

    loc_generic = localize_from_telemetry({"app_up": 0.0}, fallback_service="api")
    assert loc_generic.root_service == "app"


def test_service_detector_matches_python_drivers_without_toxiproxy_ports() -> None:
    cfg = json.loads(Path("config/services.json").read_text(encoding="utf-8"))
    all_ports = {p for svc in cfg["services"].values() for p in svc.get("ports", [])}
    assert 15432 not in all_ports
    assert 16379 not in all_ports

    det = ServiceDetector()
    assert det.detect("psycopg.OperationalError: connection refused") == "postgresql"
    assert det.detect("asyncpg.exceptions.TooManyConnectionsError") == "postgresql"
    assert det.detect("redis.exceptions.ConnectionError: Error 111") == "redis"


def test_retrain_bg_stats_zcol_gate_and_group_kfold(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_pos = 30
    n_neg = 30
    feat_dim = 16
    emb_dim = 1  # synthetic compact dim: 3*1 + 12 = 15 <= 16
    X_pos = rng.normal(loc=1.2, scale=0.4, size=(n_pos, feat_dim)).astype(np.float32)
    X_neg = rng.normal(loc=-1.2, scale=0.4, size=(n_neg, feat_dim)).astype(np.float32)
    X_tr = np.vstack([X_pos, X_neg])
    y_tr = np.array([1] * n_pos + [0] * n_neg, dtype=int)
    groups = [f"svc_{i % 6}.md" for i in range(len(y_tr))]

    # Calibration split: 16 pos + 16 neg with clear z_col separation in gray zone
    cal_logits = np.concatenate([rng.normal(0.2, 0.25, 16), rng.normal(-0.2, 0.25, 16)]).astype(np.float32)
    cal_z = np.concatenate([rng.normal(4.0, 0.5, 16), rng.normal(0.5, 0.5, 16)]).astype(np.float32)
    cal_y = np.array([1] * 16 + [0] * 16, dtype=int)
    gate = fit_zcol_gate(cal_logits, cal_y, cal_z, tau_hi=0.73, tau_assist=0.65)
    assert gate is not None
    assert gate["w_zcol"] > 0.0
    assert gate["tau_assist"] == 0.65

    cal_sims = np.concatenate([np.full(16, 0.72), np.full(16, 0.35)]).astype(np.float32)
    cal_srcs = ["postgresql_lock_timeout.md" if i % 2 == 0 else "redis_timeout.md" for i in range(32)]
    cal_split = GateSplit(
        features=np.vstack([X_pos[:16], X_neg[:16]]),
        labels=cal_y,
        top_sources=cal_srcs,
        dense_sims=cal_sims,
    )
    bg = compute_runbook_bg_stats(cal_split, embedding_dim=emb_dim, min_count=3)
    assert "postgresql_lock_timeout.md" in bg
    assert "redis_timeout.md" in bg
    assert math.isclose(bg["postgresql_lock_timeout.md"][0], 0.35, rel_tol=1e-3)

    out_path = tmp_path / "router_zcol.json"
    anchor_split = GateSplit(
        features=np.vstack([X_pos[:8], X_neg[:8]]),
        labels=np.array([1] * 8 + [0] * 8, dtype=int),
        top_sources=["postgresql_lock_timeout.md"] * 16,
        gold_sources=["postgresql_lock_timeout.md"] * 8 + [""] * 8,
    )
    res = train_and_gate_3084(
        X_tr,
        y_tr,
        cal_split,
        anchor_split,
        out_path=out_path,
        train_groups=groups,
        embedding_dim=emb_dim,
        requires_onnx=False,
        max_cal_fpr=0.1,
        max_anchor_fpr=0.1,
    )
    assert res.metrics["platt_cv_mode"].startswith("group_kfold_")
    assert res.artifact.runbook_bg_stats is not None
    assert "postgresql_lock_timeout.md" in res.artifact.runbook_bg_stats
    assert "__global__" in res.artifact.runbook_bg_stats
    if res.swapped:
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        assert "runbook_bg_stats" in saved
        assert "__global__" in saved["runbook_bg_stats"]


def test_compute_z_col_falls_back_to_global_bg_stats() -> None:
    bg = {"postgresql_lock_timeout.md": [0.40, 0.05], "__global__": [0.35, 0.08]}
    # Unknown clean runbook uses __global__ instead of returning 0.0.
    z_clean = compute_z_col(0.67, "vault_sealed.md", bg)
    assert math.isclose(z_clean, (0.67 - 0.35) / 0.08, rel_tol=1e-4)
    # Known runbook uses its own background.
    z_known = compute_z_col(0.60, "postgresql_lock_timeout.md", bg)
    assert math.isclose(z_known, (0.60 - 0.40) / 0.05, rel_tol=1e-4)
    # Empty bg stats still returns 0.0.
    assert compute_z_col(0.67, "vault_sealed.md", None) == 0.0


def test_vectorize_feedback_jsonl_reads_api_schema_and_hybrid_rrf(tmp_path: Path) -> None:
    rb_dir = tmp_path / "runbooks"
    rb_dir.mkdir()
    (rb_dir / "postgresql_lock_timeout.md").write_text(
        "# PostgreSQL lock timeout\ncanceling statement due to lock timeout relation orders\n",
        encoding="utf-8",
    )
    (rb_dir / "redis_timeout.md").write_text(
        "# Redis timeout\nredis connection timed out pool exhausted\n",
        encoding="utf-8",
    )
    fb_path = tmp_path / "feedback_dataset.jsonl"
    fb_path.write_text(
        json.dumps(
            {
                "cleaned_log": "ERROR: canceling statement due to lock timeout on relation orders",
                "service_name": "postgresql",
                "helpful": True,
                "runbook_file": None,
                "runbook_source": "postgresql_lock_timeout.md",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    class _StubEmbedder:
        def embed(self, texts: list[str], batch_size: int = 8) -> list[np.ndarray]:
            out: list[np.ndarray] = []
            for text in texts:
                low = text.lower()
                if "lock timeout" in low:
                    out.append(np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32))
                else:
                    out.append(np.array([0.1, 0.9, 0.0, 0.0], dtype=np.float32))
            return out

    vec = vectorize_feedback_jsonl(
        fb_path,
        onnx_path=tmp_path / "unused.onnx",
        runbooks_dir=rb_dir,
        embedding_dim=4,
        embedder=_StubEmbedder(),
    )
    assert vec is not None
    X_fb, y_fb, w_fb, fb_groups = vec
    assert X_fb.shape == (1, 3 * 4 + 12)
    assert y_fb.tolist() == [1]
    assert w_fb.tolist() == [2.0]
    assert fb_groups == ["postgresql_lock_timeout.md"]
    # Tail layout: [top1_rrf, top2_rrf, rrf_margin, top1_dense_sim, bm25_hit, service_match, ...]
    tail = X_fb[0, 3 * 4 :]
    assert tail[0] > 0.03  # real sum_rrf (~1/61 + 1/61 = 0.0328), NOT 0.0 stub
    assert tail[2] > 0.0  # non-zero rrf_margin vs second runbook
    assert tail[4] == 1.0  # bm25_hit
    assert tail[5] == 1.0  # service_match from service_name="postgresql"
    assert tail[11] < tail[3]  # top1_top2_dense_margin < top1_dense_sim (real top2 subtracted)

    # Retriever miss: helpful=True for redis_timeout.md when top-1 is postgresql_lock_timeout.md -> eff_label=0.
    miss_fb = tmp_path / "feedback_miss.jsonl"
    miss_fb.write_text(
        json.dumps(
            {
                "cleaned_log": "ERROR: canceling statement due to lock timeout on relation orders",
                "service_name": "postgresql",
                "helpful": True,
                "runbook_source": "redis_timeout.md",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    miss_vec = vectorize_feedback_jsonl(
        miss_fb,
        onnx_path=tmp_path / "unused.onnx",
        runbooks_dir=rb_dir,
        embedding_dim=4,
        embedder=_StubEmbedder(),
    )
    assert miss_vec is not None
    _xm, ym, _wm, gm = miss_vec
    assert ym.tolist() == [0]
    assert gm == ["postgresql_lock_timeout.md"]
