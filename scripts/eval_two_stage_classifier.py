"""Evaluate 4 routing modes side-by-side on the frozen hard paraphrase holdout.

Modes compared (zero holdout leakage — ExemplarMemory is seeded strictly from DEV):
1. ``strict_rule``       — ``match_distinctive_signature()`` alone.
2. ``exemplar_knn``      — non-parametric ``ExemplarMemory`` kNN alone.
3. ``sre_jev_lr``        — global parametric ``SRE-Jev`` LogisticRegression alone.
4. ``two_stage_cascade`` — ``ExemplarMemory`` kNN -> ``SRE-Jev LR`` + ``SAFE_ABSTAIN``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.agent.signature_matcher import match_distinctive_signature
from src.core.config import settings
from src.jev.arbiter import SREJevArbiter
from src.jev.exemplar_memory import ExemplarMemory
from src.jev.features import RetrievalSignals
from src.rag.vector_store import VectorStoreManager

DEV_PATH = Path("benchmarks/results/hard_paraphrase_dev.jsonl")
HOLDOUT_PATH = Path("benchmarks/results/hard_paraphrase_holdout.jsonl")
OUT_PATH = Path("benchmarks/results/two_stage_hard_eval.json")
RUNBOOKS_DIR = Path("data/runbooks")


def _clopper_pearson_upper_95(fp: int, n_neg: int) -> float:
    if n_neg <= 0:
        return 0.0
    if fp >= n_neg:
        return 1.0
    alpha = 0.05
    if fp == 0:
        return 1.0 - (alpha ** (1.0 / n_neg))
    lo, hi = fp / n_neg, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        # Exact binomial lower-tail P(X <= fp | n, mid)
        cdf = 0.0
        for k in range(fp + 1):
            cdf += math.comb(n_neg, k) * (mid**k) * ((1.0 - mid) ** (n_neg - k))
        if cdf > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def _build_signals(service: str, rb_source: str, raw_log: str, rb_cache: dict[str, str], sim_to_rb: float) -> RetrievalSignals:
    md = rb_cache.get(rb_source, "")
    sig_hit = match_distinctive_signature(raw_log, md, service=service) if md else False
    return RetrievalSignals(
        top1_rrf=0.032 if sig_hit else 0.016,
        top2_rrf=0.022 if sig_hit else 0.014,
        rrf_margin=0.010 if sig_hit else 0.002,
        top1_dense_sim=max(0.0, min(1.0, sim_to_rb)),
        bm25_hit=1.0 if sig_hit else 0.0,
        service_match=1.0,
        service_mismatch=0.0,
    )


def _metrics(preds_fast: list[bool], labels: list[int], latencies_ms: list[float]) -> dict[str, Any]:
    tp = sum(1 for p, y in zip(preds_fast, labels, strict=True) if p and y == 1)
    fp = sum(1 for p, y in zip(preds_fast, labels, strict=True) if p and y == 0)
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    recall = tp / n_pos if n_pos else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    fpr = fp / n_neg if n_neg else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "fast_path_recall": round(recall, 4),
        "fast_path_precision": round(precision, 4),
        "false_fast_rate": round(fpr, 4),
        "fpr_upper_95": round(_clopper_pearson_upper_95(fp, n_neg), 4),
        "mean_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, default=DEV_PATH)
    parser.add_argument("--holdout", type=Path, default=HOLDOUT_PATH)
    parser.add_argument("--output-json", type=Path, default=OUT_PATH)
    parser.add_argument("--sim-threshold", type=float, default=settings.jev_exemplar_sim_threshold)
    parser.add_argument("--margin", type=float, default=settings.jev_exemplar_margin)
    args = parser.parse_args()

    dev_rows = [json.loads(line) for line in args.dev.read_text(encoding="utf-8").splitlines() if line.strip()]
    ho_rows = [json.loads(line) for line in args.holdout.read_text(encoding="utf-8").splitlines() if line.strip()]
    rb_cache = {p.name: p.read_text(encoding="utf-8") for p in RUNBOOKS_DIR.glob("*.md")}

    store = VectorStoreManager()
    dev_vecs = store.generate_embeddings([r["raw_log"] for r in dev_rows])
    ho_vecs = store.generate_embeddings([r["raw_log"] for r in ho_rows])
    rb_names = sorted({r["runbook_source"] for r in ho_rows if r["runbook_source"] in rb_cache})
    rb_vecs = dict(
        zip(rb_names, store.generate_embeddings([rb_cache[n][:1200] for n in rb_names]), strict=True)
    )

    # Build isolated in-memory ExemplarMemory seeded STRICTLY from DEV (zero holdout leakage!).
    tmp_mem = Path("benchmarks/results/_tmp_exemplar_eval.json")
    tmp_mem.unlink(missing_ok=True)
    mem = ExemplarMemory(path=tmp_mem)
    mem.sim_threshold = args.sim_threshold
    mem.margin = args.margin
    for row, vec in zip(dev_rows, dev_vecs, strict=True):
        mem.add(
            vec,
            runbook_source=str(row["runbook_source"]),
            label=int(row["label"]),
            service=str(row["service"]),
            signature=str(row["id"]),
        )
    # Persist thresholds onto global settings temporarily for SREJevArbiter calls.
    old_thr = settings.jev_exemplar_sim_threshold
    old_margin = settings.jev_exemplar_margin
    settings.jev_exemplar_sim_threshold = args.sim_threshold
    settings.jev_exemplar_margin = args.margin

    try:
        arb_two_stage = SREJevArbiter(model_path=Path(settings.jev_model_path), exemplar_memory=mem)
        arb_lr_only = SREJevArbiter(model_path=Path(settings.jev_model_path), exemplar_memory=None)
        labels = [int(r["label"]) for r in ho_rows]

        preds: dict[str, list[bool]] = {k: [] for k in ("strict_rule", "exemplar_knn", "sre_jev_lr", "two_stage_cascade")}
        lats: dict[str, list[float]] = {k: [] for k in preds}

        for row, vec in zip(ho_rows, ho_vecs, strict=True):
            svc = str(row["service"])
            rb = str(row["runbook_source"])
            raw = str(row["raw_log"])
            rb_v = rb_vecs.get(rb)
            sim_rb = float(np.dot(vec, rb_v) / (np.linalg.norm(vec) * np.linalg.norm(rb_v))) if rb_v is not None else 0.0
            signals = _build_signals(svc, rb, raw, rb_cache, sim_rb)

            # 1. strict_rule alone
            t0 = time.perf_counter()
            s_hit = match_distinctive_signature(raw, rb_cache.get(rb, ""), service=svc)
            lats["strict_rule"].append((time.perf_counter() - t0) * 1000.0)
            preds["strict_rule"].append(bool(s_hit))

            # 2. exemplar_knn alone
            t0 = time.perf_counter()
            m_res = mem.lookup(vec, detected_service=svc)
            knn_fast = bool(
                m_res is not None
                and m_res.best_pos_source == rb
                and m_res.best_pos_sim >= args.sim_threshold
                and m_res.margin >= args.margin
            )
            lats["exemplar_knn"].append((time.perf_counter() - t0) * 1000.0)
            preds["exemplar_knn"].append(knn_fast)

            # 3. sre_jev_lr alone
            t0 = time.perf_counter()
            lr_dec = arb_lr_only.route(vec, signals, top_source=rb, detected_service=svc)
            lats["sre_jev_lr"].append((time.perf_counter() - t0) * 1000.0)
            preds["sre_jev_lr"].append(lr_dec.route == "FAST_PATH")

            # 4. two_stage_cascade (ExemplarMemory + SRE-Jev LR + SAFE_ABSTAIN)
            t0 = time.perf_counter()
            ts_dec = arb_two_stage.route(vec, signals, top_source=rb, detected_service=svc)
            lats["two_stage_cascade"].append((time.perf_counter() - t0) * 1000.0)
            preds["two_stage_cascade"].append(ts_dec.route == "FAST_PATH")

        summary = {
            "dev_size": len(dev_rows),
            "holdout_size": len(ho_rows),
            "sim_threshold": args.sim_threshold,
            "margin": args.margin,
            "embedding_model": settings.embedding_model,
            "modes": {name: _metrics(preds[name], labels, lats[name]) for name in preds},
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print(f"=== 4-MODE HARD HOLDOUT EVAL (dev={len(dev_rows)}, holdout={len(ho_rows)}, sim={args.sim_threshold}, margin={args.margin}) ===")
        print(f"{'Mode':20s} | {'TP/Pos':8s} | {'Recall':7s} | {'FP/Neg':8s} | {'FPR95':7s} | {'Mean ms':7s}")
        print("-" * 74)
        for name in preds:
            m = summary["modes"][name]
            print(
                f"{name:20s} | {m['tp']:2d}/{m['n_pos']:<5d} | {m['fast_path_recall']:7.3f} | "
                f"{m['fp']:2d}/{m['n_neg']:<5d} | {m['fpr_upper_95']:7.4f} | {m['mean_latency_ms']:7.3f}"
            )
        print(f"Wrote {args.output_json}")
    finally:
        settings.jev_exemplar_sim_threshold = old_thr
        settings.jev_exemplar_margin = old_margin
        tmp_mem.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
