"""Integrity checks for the leak-free hard paraphrase DEV/HOLDOUT suites."""

from __future__ import annotations

import json
from pathlib import Path

DEV_PATH = Path("benchmarks/results/hard_paraphrase_dev.jsonl")
HOLDOUT_PATH = Path("benchmarks/results/hard_paraphrase_holdout.jsonl")


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_hard_paraphrase_dev_and_holdout_are_disjoint_and_strict_miss() -> None:
    dev = _load(DEV_PATH)
    holdout = _load(HOLDOUT_PATH)
    dev_ids = {r["id"] for r in dev}
    ho_ids = {r["id"] for r in holdout}
    assert dev_ids.isdisjoint(ho_ids)

    # Every positive in both splits must actually defeat strict_rule.
    dev_pos = [r for r in dev if r["label"] == 1]
    ho_pos = [r for r in holdout if r["label"] == 1]
    assert dev_pos and ho_pos
    assert all(not r["strict_rule_hit"] for r in dev_pos)
    assert all(not r["strict_rule_hit"] for r in ho_pos)

    # DEV must never duplicate an exact positive query text as a negative exemplar.
    dev_pos_texts = {r["raw_log"].strip().lower() for r in dev_pos}
    dev_neg_texts = {r["raw_log"].strip().lower() for r in dev if r["label"] == 0}
    assert dev_pos_texts.isdisjoint(dev_neg_texts)
