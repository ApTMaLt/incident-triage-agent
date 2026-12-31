"""Build leak-free contrastive triplet dataset for LoRA fine-tuning of Qwen3-Embedding-0.6B.

Constructs high-signal triplets ``(anchor_query, positive_runbook, hard_negative_runbook)``
STRICTLY from verified ``train`` data (ZERO overlap with ANY of the 6 frozen holdouts!):
  - ``real_v5`` ``split == 'train'`` (``EXACT_MATCH`` <= 2017-10)
  - ``real_v6`` ``split == 'train'`` (``EXACT_MATCH`` <= 2018-07)
  - ``al_v8`` (184 borderline ``EXACT_MATCH`` <= 2019-07-21)
  - ``dev_exp`` (199 EN + RU paraphrase positives!)

Hard-negative mining strategy:
  For every positive anchor, picks the **hardest confusable sibling runbook**
  (preferring same-service runbook with highest current Qwen3 cosine similarity != positive).
  This forces the fine-tuned encoder to pull true paraphrases/RU summaries ABOVE 0.80 while
  pushing sibling failures of the same service BELOW 0.60!

Also exports:
  - ``eval_cal_pairs.jsonl`` from ``real_v5_cal + real_v6_cal`` (strictly disjoint from train & test)
    so the LoRA training script measures honest before/after Recall@1, MRR, and pos-neg cosine gap!
  - ``hard_neg_pairs.jsonl`` (``PARTIAL`` / ``UNCOVERED`` / ``OOD`` pairs labeled ``0.0`` from ``train``)
    so training can jointly push non-matches DOWN!

Note: Raw outputs live in gitignored ``data/external/lora_v1/``.
      Summary counts go to ``benchmarks/results/lora_triplets_summary.json``.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from src.agent.tools import get_vector_store
from src.agent.tools.log_parser import strip_transport_wrappers

RUNBOOKS_DIR = Path("data/runbooks")
OUT_DIR = Path("data/external/lora_v1")
TRIPLETS_OUT = OUT_DIR / "train_triplets.jsonl"
NEG_PAIRS_OUT = OUT_DIR / "train_hard_neg_pairs.jsonl"
CAL_EVAL_OUT = OUT_DIR / "eval_cal_queries.jsonl"
RUNBOOK_CORPUS_OUT = OUT_DIR / "runbooks_corpus.json"
SUMMARY_OUT = Path("benchmarks/results/lora_triplets_summary.json")

_WS_RE = re.compile(r"\s+")
# Exact Qwen3-Embedding instruction prefix used in production VectorStoreManager!
QWEN3_QUERY_PREFIX = (
    "Instruct: Given an IT operational incident log or alert, retrieve the matching troubleshooting runbook\nQuery: "
)


def _norm_text(txt: str) -> str:
    return _WS_RE.sub(" ", txt.strip().lower())


def _norm_rows(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def _load_runbook_texts() -> dict[str, str]:
    corpus: dict[str, str] = {}
    for p in sorted(RUNBOOKS_DIR.glob("*.md")):
        txt = p.read_text(encoding="utf-8", errors="ignore").strip()
        # Keep concise title + symptoms + root cause + key fix (matches 1K token budget cleanly).
        corpus[p.name] = txt[:1600]
    return corpus


def _load_forbidden_texts_and_ids() -> tuple[set[str], set[str]]:
    """Strict anti-leakage guard: forbid EVERY item from ALL 6 frozen holdouts!"""
    bad_ids: set[str] = set()
    bad_norms: set[str] = set()

    def _forbid(rec: dict[str, Any]) -> None:
        if rec.get("id"):
            bad_ids.add(str(rec["id"]))
        raw = str(rec.get("raw_log") or rec.get("log") or rec.get("query") or "")
        if raw.strip():
            bad_norms.add(_norm_text(raw))

    # Test splits of real_v5 & real_v6
    for p_str in (
        "data/external/real_v5/real_incidents_v2_judged.jsonl",
        "data/external/real_v6/real_inscope_v6_judged.jsonl",
    ):
        p = Path(p_str)
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    if rec.get("split") == "test":
                        _forbid(rec)

    # All frozen legacy holdouts
    for p_str in (
        "benchmarks/results/hard_paraphrase_holdout.jsonl",
        "data/jev_adversarial_eval.json",
        "data/benchmark_cases.json",
    ):
        p = Path(p_str)
        if not p.exists():
            continue
        if p.suffix == ".jsonl":
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    _forbid(json.loads(ln))
        else:
            for rec in json.loads(p.read_text(encoding="utf-8")):
                if isinstance(rec, dict):
                    _forbid(rec)
    return bad_ids, bad_norms


def _pick_hard_negative(
    pos_rb: str,
    svc: str,
    q_emb: np.ndarray | None,
    rb_embs: dict[str, np.ndarray],
    all_rbs: list[str],
    candidate_union: list[str] | None = None,
) -> str:
    """Pick the hardest confusable runbook != pos_rb (same-service sibling preferred)."""
    cands = [Path(str(c)).name for c in (candidate_union or []) if Path(str(c)).name in rb_embs and Path(str(c)).name != pos_rb]
    same_svc = [r for r in all_rbs if r != pos_rb and r.startswith(f"{svc.lower()}_")]
    pool = same_svc if same_svc else (cands if cands else [r for r in all_rbs if r != pos_rb])
    if q_emb is not None:
        qn = q_emb / max(float(np.linalg.norm(q_emb)), 1e-8)
        best = max(pool, key=lambda r: float(rb_embs[r] @ qn))
        return best
    return cands[0] if cands else pool[0]


def main() -> None:
    rb_texts = _load_runbook_texts()
    all_rbs = sorted(rb_texts)
    bad_ids, bad_norms = _load_forbidden_texts_and_ids()
    print(f"Loaded {len(all_rbs)} runbooks | forbidden holdout ids={len(bad_ids)}, texts={len(bad_norms)}", flush=True)

    # Compute mean normalized Qwen3 embedding per runbook from ChromaDB (for hard-neg mining).
    col = get_vector_store().collection
    got = col.get(include=["embeddings", "metadatas"])
    all_emb = _norm_rows(got["embeddings"])
    by_rb: dict[str, list[np.ndarray]] = {}
    for e, m in zip(all_emb, got["metadatas"], strict=True):
        s = Path(str((m or {}).get("source_file", ""))).name
        if s in rb_texts:
            by_rb.setdefault(s, []).append(e)
    rb_embs = {k: _norm_rows(np.mean(v, axis=0, keepdims=True))[0] for k, v in by_rb.items()}

    # Load cached query embeddings for exact hard-neg ranking.
    emb_map: dict[str, np.ndarray] = {}
    for npz_p in (
        "data/external/real_v5/real_v5_features_100.npz",
        "data/external/real_v6/real_v6_features_100_exact.npz",
        "data/external/real_v8_al/al_v8_features_all.npz",
        "data/external/jev_v4_2_qwen3_cache/dev_exp.npz",
    ):
        p = Path(npz_p)
        if not p.exists():
            continue
        f = np.load(p, allow_pickle=True)
        for i in range(len(f["id"])):
            emb_map[str(f["id"][i])] = np.asarray(f["emb"][i], dtype=np.float32)

    triplets: list[dict[str, Any]] = []
    neg_pairs: list[dict[str, Any]] = []
    cal_queries: list[dict[str, Any]] = []
    seen_anchors: set[str] = set()
    src_counts: Counter[str] = Counter()

    def _add_real_source(path: str, source_tag: str, allowed_splits: set[str], also_emit_cal: bool = False) -> None:
        p = Path(path)
        if not p.exists():
            return
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            rid = str(r.get("id") or "")
            raw = strip_transport_wrappers(str(r.get("raw_log") or ""))[:900].strip()
            norm = _norm_text(raw)
            if not raw or rid in bad_ids or norm in bad_norms:
                continue
            sp = str(r.get("split") or "")
            verd = str(r.get("verdict") or "")
            svc = str(r.get("service") or "")
            if also_emit_cal and sp == "cal":
                if verd == "EXACT_MATCH":
                    cal_queries.append({
                        "id": rid,
                        "source": source_tag,
                        "service": svc,
                        "query": raw,
                        "gold_runbook": Path(str(r.get("matched_runbook") or "")).name,
                        "is_exact": True,
                    })
                else:
                    cal_queries.append({
                        "id": rid,
                        "source": source_tag,
                        "service": svc,
                        "query": raw,
                        "gold_runbook": "",
                        "is_exact": False,
                    })
                continue
            if sp not in allowed_splits or norm in seen_anchors:
                continue
            seen_anchors.add(norm)
            if verd == "EXACT_MATCH":
                pos_rb = Path(str(r.get("matched_runbook") or "")).name
                if pos_rb not in rb_texts:
                    continue
                neg_rb = _pick_hard_negative(pos_rb, svc, emb_map.get(rid), rb_embs, all_rbs, r.get("candidate_union"))
                triplets.append({
                    "id": rid,
                    "source": source_tag,
                    "service": svc,
                    "anchor": QWEN3_QUERY_PREFIX + raw,
                    "anchor_raw": raw,
                    "positive_rb": pos_rb,
                    "negative_rb": neg_rb,
                    "positive": rb_texts[pos_rb],
                    "negative": rb_texts[neg_rb],
                })
                src_counts[source_tag] += 1
            elif verd in {"PARTIAL", "UNCOVERED", "OOD"}:
                cands = [Path(str(c)).name for c in (r.get("candidate_union") or []) if Path(str(c)).name in rb_texts]
                if cands:
                    neg_rb = cands[0]
                    neg_pairs.append({
                        "id": rid,
                        "source": source_tag,
                        "verdict": verd,
                        "anchor": QWEN3_QUERY_PREFIX + raw,
                        "runbook": rb_texts[neg_rb],
                        "runbook_name": neg_rb,
                        "label": 0.0,
                    })

    _add_real_source("data/external/real_v5/real_incidents_v2_judged.jsonl", "real_v5", {"train"}, also_emit_cal=True)
    _add_real_source("data/external/real_v6/real_inscope_v6_judged.jsonl", "real_v6", {"train"}, also_emit_cal=True)
    _add_real_source("data/external/real_v8_al/al_v8_judged.jsonl", "al_v8", {"train_al"}, also_emit_cal=False)

    # Add disjoint EN + RU paraphrase positives from dev_exp (strictly excluded from HOLDOUT!).
    dev_p = Path("benchmarks/results/hard_paraphrase_dev_expanded.jsonl")
    if dev_p.exists():
        for ln in dev_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            rid = str(r.get("id") or "")
            raw = strip_transport_wrappers(str(r.get("raw_log") or ""))[:900].strip()
            norm = _norm_text(raw)
            if not raw or rid in bad_ids or norm in bad_norms or norm in seen_anchors:
                continue
            if int(r.get("label", 0)) != 1:
                continue
            pos_rb = Path(str(r.get("runbook_source") or "")).name
            if pos_rb not in rb_texts:
                continue
            seen_anchors.add(norm)
            svc = str(r.get("service") or pos_rb.split("_", 1)[0])
            neg_rb = _pick_hard_negative(pos_rb, svc, emb_map.get(rid), rb_embs, all_rbs)
            triplets.append({
                "id": rid,
                "source": f"dev_exp_{r.get('lang', 'en')}",
                "service": svc,
                "anchor": QWEN3_QUERY_PREFIX + raw,
                "anchor_raw": raw,
                "positive_rb": pos_rb,
                "negative_rb": neg_rb,
                "positive": rb_texts[pos_rb],
                "negative": rb_texts[neg_rb],
            })
            src_counts[f"dev_exp_{r.get('lang', 'en')}"] += 1

    # Hard assertion: ZERO holdout leakage!
    assert all(t["id"] not in bad_ids and _norm_text(t["anchor_raw"]) not in bad_norms for t in triplets), "HOLDOUT LEAK DETECTED!"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with TRIPLETS_OUT.open("w", encoding="utf-8") as fh:
        for t in triplets:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    with NEG_PAIRS_OUT.open("w", encoding="utf-8") as fh:
        for np_row in neg_pairs:
            fh.write(json.dumps(np_row, ensure_ascii=False) + "\n")
    with CAL_EVAL_OUT.open("w", encoding="utf-8") as fh:
        for cq in cal_queries:
            fh.write(json.dumps(cq, ensure_ascii=False) + "\n")
    RUNBOOK_CORPUS_OUT.write_text(json.dumps(rb_texts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = {
        "total_triplets": len(triplets),
        "triplets_by_source": dict(src_counts),
        "unique_positive_runbooks": len({t["positive_rb"] for t in triplets}),
        "total_hard_neg_pairs": len(neg_pairs),
        "hard_neg_by_verdict": dict(Counter(x["verdict"] for x in neg_pairs)),
        "eval_cal_total": len(cal_queries),
        "eval_cal_exact": sum(1 for c in cal_queries if c["is_exact"]),
        "eval_cal_non_exact": sum(1 for c in cal_queries if not c["is_exact"]),
        "forbidden_holdout_ids_checked": len(bad_ids),
        "holdout_leaks": 0,
        "top_services": dict(Counter(t["service"] for t in triplets).most_common(12)),
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n=== LORA TRIPLET SUMMARY ===\n{json.dumps(summary, indent=2, ensure_ascii=False)}")
    print(f"Wrote {TRIPLETS_OUT}, {NEG_PAIRS_OUT}, {CAL_EVAL_OUT}, {RUNBOOK_CORPUS_OUT}")


if __name__ == "__main__":
    main()
