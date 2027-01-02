"""Tests for symptom-only index builder and CPU-safe LoRA v3 OOD-tail hinge loss helpers."""

import json

from scripts.build_symptom_index_docs import build_symptom_index_docs
from scripts.train_lora_v3_ood_hinge import compute_ood_hinge_loss_np, evaluate_lora_v3_gates


def test_build_symptom_index_docs_excludes_remediation_and_preserves_source(tmp_path):
    rb_dir = tmp_path / "runbooks"
    rb_dir.mkdir()
    md = (
        "# Title: PostgreSQL Lock Timeout\n"
        "- Error signature: `55P03 canceling statement due to lock timeout`\n\n"
        "## Symptoms\n"
        "Queries fail with SQLSTATE 55P03.\n\n"
        "## Root Cause\n"
        "Long transaction holds ACCESS EXCLUSIVE lock.\n\n"
        "## Remediation\n"
        "```bash\n"
        "systemctl restart postgresql\n"
        "```\n"
    )
    src_file = rb_dir / "postgresql_lock_timeout.md"
    src_file.write_text(md, encoding="utf-8")

    out_jsonl = tmp_path / "symptom_docs.jsonl"
    docs = build_symptom_index_docs(rb_dir, out_jsonl)
    assert len(docs) == 1
    row = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
    assert row["used_fallback"] is False
    assert "55P03" in row["index_text"]
    assert "ACCESS EXCLUSIVE" in row["index_text"]
    assert "systemctl restart postgresql" not in row["index_text"]
    # Source file must remain untouched.
    assert src_file.read_text(encoding="utf-8") == md


def test_ood_hinge_loss_np_and_dual_gates_without_torch():
    m = compute_ood_hinge_loss_np(
        pos_cos=[0.60, 0.85],
        neg_cos=[0.65, 0.20],
        m_pos=0.78,
        m_neg=0.35,
        hard_tail_fraction=0.50,
        hard_tail_weight=3.0,
    )
    # Only 0.60 < 0.78 contributes to pos_loss: ((0.78-0.60)^2 + 0) / 2 = 0.0162
    assert abs(m.pos_loss - 0.0162) < 1e-4
    # Only 0.65 > 0.35 contributes to ood_loss: (3 * (0.65-0.35)^2 + 1 * 0) / 4 = 0.0675
    assert abs(m.ood_loss - 0.0675) < 1e-4
    assert m.hard_tail_count == 1
    assert m.neg_p95_cos > 0.60

    ok = evaluate_lora_v3_gates(
        neg_p95_cos=0.51,
        baseline_neg_p95_cos=0.6437,
        ru_recall=0.70,
        baseline_ru_recall=0.68,
        so_608_fpr=0.008,
        so_608_wrb=0,
    )
    assert ok["accepted"] is True

    bad = evaluate_lora_v3_gates(
        neg_p95_cos=0.65,
        baseline_neg_p95_cos=0.6437,
        ru_recall=0.60,
        baseline_ru_recall=0.68,
        so_608_fpr=0.02,
        so_608_wrb=1,
    )
    assert bad["accepted"] is False
    assert len(bad["failed_gates"]) == 4
