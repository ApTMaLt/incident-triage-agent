"""Regression tests for PR #12 review fixes: arbiter correction order, sklearn compat, src.rag symptom helper."""

from __future__ import annotations

import time

import numpy as np

from src.core.config import settings
from src.jev import trainer as trainer_mod
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.exemplar_memory import ExemplarMemory
from src.jev.features import EMBEDDING_DIM, RetrievalSignals
from src.rag.symptom_text import extract_symptom_only_text


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=EMBEDDING_DIM).astype(np.float32)
    return vec / np.linalg.norm(vec)


def _low_lr_artifact() -> JevModelArtifact:
    return JevModelArtifact(
        version="test-low-lr",
        feature_dim=11,
        scaler_mean=[0.0] * 11,
        scaler_scale=[1.0] * 11,
        coef=[0.0] * 11,
        intercept=-5.0,
        platt_a=1.0,
        platt_b=0.0,
        tau_hi=0.95,
        tau_lo=0.01,
    )


def test_older_negative_on_wrong_runbook_does_not_block_newer_human_approval(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_sim_threshold", 0.90)
    monkeypatch.setattr(settings, "jev_exemplar_margin", 0.05)

    mem = ExemplarMemory(path=tmp_path / "mem.db")
    vec = _unit_vec(7)
    # 1. Operator rejects wrong runbook_A.md
    mem.add(vec, runbook_source="runbook_a.md", label=0, service="postgresql", signature="err")
    time.sleep(0.02)
    # 2. Later, operator confirms correct runbook_B.md
    mem.add(vec, runbook_source="runbook_b.md", label=1, service="postgresql", signature="err")

    arbiter = SREJevArbiter(model_path=tmp_path / "model.json", exemplar_memory=mem)
    arbiter.swap_model(_low_lr_artifact())

    dec_b = arbiter.route(
        vec,
        RetrievalSignals(service_match=1.0, service_mismatch=0.0),
        top_source="runbook_b.md",
        detected_service="postgresql",
    )
    assert dec_b.route == "FAST_PATH"
    assert dec_b.reason == "exemplar_memory_match"

    # Negative against the SAME runbook_A.md still blocks.
    dec_a = arbiter.route(
        vec,
        RetrievalSignals(service_match=1.0, service_mismatch=0.0),
        top_source="runbook_a.md",
        detected_service="postgresql",
    )
    assert dec_a.route == "SAFE_ABSTAIN"
    assert dec_a.reason == "negative_exemplar_blocked"


def test_same_runbook_negative_still_blocks_newer_positive(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(settings, "jev_exemplar_sim_threshold", 0.90)
    monkeypatch.setattr(settings, "jev_exemplar_margin", 0.05)

    mem = ExemplarMemory(path=tmp_path / "mem.db")
    vec = _unit_vec(11)
    mem.add(vec, runbook_source="runbook_b.md", label=0, service="postgresql", signature="err")
    time.sleep(0.02)
    mem.add(vec, runbook_source="runbook_b.md", label=1, service="postgresql", signature="err")

    arbiter = SREJevArbiter(model_path=tmp_path / "model.json", exemplar_memory=mem)
    arbiter.swap_model(_low_lr_artifact())
    dec = arbiter.route(
        vec,
        RetrievalSignals(service_match=1.0, service_mismatch=0.0),
        top_source="runbook_b.md",
        detected_service="postgresql",
    )
    assert dec.route == "SAFE_ABSTAIN"
    assert dec.reason == "negative_exemplar_blocked"


def test_make_logistic_regression_supports_alpha_and_legacy_c(monkeypatch) -> None:
    clf = trainer_mod.make_logistic_regression(alpha=2.0, class_weight="balanced", max_iter=200)
    assert clf.max_iter == 200

    captured: dict[str, object] = {}

    def _fake_lr(**kwargs):
        captured.update(kwargs)
        return kwargs

    monkeypatch.setattr(trainer_mod, "_LOGREG_USES_ALPHA", False)
    monkeypatch.setattr(trainer_mod, "LogisticRegression", _fake_lr)
    trainer_mod.make_logistic_regression(alpha=4.0, class_weight="balanced", max_iter=300)
    assert captured["C"] == 0.25
    assert "alpha" not in captured


def test_symptom_text_lives_under_src_rag() -> None:
    md = "# Title: Test\n\n## Symptoms\nConnection refused.\n\n## Remediation\n```bash\necho hi\n```\n"
    text, used_fb = extract_symptom_only_text(md)
    assert not used_fb
    assert "Connection refused." in text
    assert "Remediation" not in text
