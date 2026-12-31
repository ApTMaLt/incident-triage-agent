"""Embed, retrieve via EXACT RunbookRetriever._fuse_rankings, and select ~300 AL candidates.

Scores all 637 targeted hotspot posts with production ``SRE-Jev v7.1`` and selects the
most informative borderline examples inside ``0.25 <= p <= 0.96`` (balanced by service,
prioritizing points closest to the decision boundary ``p = 0.70``) so the corporate LLM
judge spends only ~8 min (at 38 RPM) on maximum-ROI examples instead of easy noise.

Outputs (gitignored raw data under ``data/external/real_v8_al/``):
- ``data/external/real_v8_al/al_v8_features_all.npz`` (all 637 embeddings + exact x12 + p_v71)
- ``data/external/real_v8_al/al_v8_prepared.jsonl`` (~300 selected AL candidates for corp judge)
- ``benchmarks/results/real_v8_al_selection_summary.json`` (counts only)
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from src.agent.tools import get_vector_store
from src.agent.tools.log_parser import strip_transport_wrappers
from src.core.config import settings
from src.jev.arbiter import SREJevArbiter
from src.jev.features import extract_retrieval_signals
from src.rag.retriever import RunbookRetriever, _prefers_dense_ranking

RAW_IN = Path("data/external/real_v8_al/raw_hotspot_candidates.jsonl")
NPZ_OUT = Path("data/external/real_v8_al/al_v8_features_all.npz")
PREPARED_OUT = Path("data/external/real_v8_al/al_v8_prepared.jsonl")
SUMMARY_OUT = Path("benchmarks/results/real_v8_al_selection_summary.json")
RUNBOOKS_DIR = Path("data/runbooks")

TARGET_AL_COUNT = 300
MAX_PER_SERVICE = 45
BAND_LO = 0.25
BAND_HI = 0.96


def _norm_rows(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def main() -> None:
    t0 = time.perf_counter()
    rows = [json.loads(ln) for ln in RAW_IN.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"Loaded {len(rows)} raw AL hotspot posts", flush=True)

    rb_titles: dict[str, str] = {}
    rb_snips: dict[str, str] = {}
    for p in sorted(RUNBOOKS_DIR.glob("*.md")):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        rb_titles[p.name] = txt.splitlines()[0].lstrip("# ").strip()
        rb_snips[p.name] = " ".join(txt.splitlines()[1:]).replace("\n", " ")[:240].strip()

    store = get_vector_store()
    retriever = RunbookRetriever(store=store)
    _ = retriever._get_bm25_results("warmup", 1)
    raw_col = store.collection.get(include=["embeddings", "documents", "metadatas"])
    chunk_ids = [str(x) for x in raw_col["ids"]]
    chunk_docs = [str(x or "") for x in raw_col["documents"]]
    chunk_metas = [dict(x or {}) for x in raw_col["metadatas"]]
    chunk_emb = _norm_rows(raw_col["embeddings"])
    id2ci = {cid: i for i, cid in enumerate(chunk_ids)}

    queries = [strip_transport_wrappers(str(r["raw_log"]))[:780] for r in rows]
    embs_list: list[np.ndarray] = []
    batch_size = 32
    for start in range(0, len(queries), batch_size):
        chunk = queries[start : start + batch_size]
        embs_list.append(np.asarray(store.generate_embeddings(chunk, is_query=True), dtype=np.float32))
        done = min(start + batch_size, len(queries))
        if done % 128 == 0 or done == len(queries):
            print(f"  embedded {done}/{len(queries)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    q_embs = _norm_rows(np.vstack(embs_list))

    arb = SREJevArbiter(model_path=Path(settings.jev_model_path), exemplar_memory=None)
    sim_mat = q_embs @ chunk_emb.T
    fetch_k = 20
    pool_k = max(5, settings.rerank_top_k)

    x12_all: list[list[float]] = []
    top1_all: list[str] = []
    p_all: list[float] = []
    doc_emb_all: list[np.ndarray] = []
    prepared_all: list[dict[str, Any]] = []

    for i, (rec, query) in enumerate(zip(rows, queries, strict=True)):
        row_sims = sim_mat[i]
        dense_order = np.argpartition(-row_sims, min(fetch_k, len(row_sims) - 1))[:fetch_k]
        dense_order = dense_order[np.argsort(-row_sims[dense_order])]
        dense_results = [
            {
                "id": chunk_ids[int(ci)],
                "document": chunk_docs[int(ci)],
                "metadata": chunk_metas[int(ci)],
                "distance": max(0.0, min(2.0, 1.0 - float(row_sims[int(ci)]))),
            }
            for ci in dense_order
        ]
        bm25_results = retriever._get_bm25_results(query, fetch_k)
        fused = retriever._fuse_rankings(dense_results, bm25_results)

        best_by_src: dict[str, dict[str, Any]] = {}
        for e in fused:
            src = str(e["metadata"].get("source_file") or "")
            key = src or e["id"]
            if key not in best_by_src or e["rrf_score"] > best_by_src[key]["rrf_score"]:
                ci = id2ci.get(e["id"], 0)
                rel_d = e["relevance_distance"]
                if rel_d is None:
                    rel_d = round(max(0.0, min(2.0, 1.0 - float(row_sims[ci]))), 4)
                best_by_src[key] = {
                    "source_file": src,
                    "title": e["metadata"].get("title"),
                    "relevance_distance": rel_d,
                    "dense_rank": e["dense_rank"],
                    "bm25_rank": e["bm25_rank"],
                    "rrf_score": round(e["rrf_score"], 6),
                    "matched_content": e["document"],
                    "_ci": ci,
                }
        pool = sorted(best_by_src.values(), key=lambda e: e["rrf_score"], reverse=True)[:pool_k]
        svc = str(rec.get("service") or "")
        if _prefers_dense_ranking(query):
            sk = svc.lower().strip()
            pool = sorted(pool, key=lambda e: ((0 if sk in e["source_file"].lower() else 1) if sk else 0, float(e["relevance_distance"]), -e["rrf_score"]))
        top5 = pool[:5]
        sig = extract_retrieval_signals(query, top5, detected_service=svc)
        t1_name = Path(top5[0]["source_file"]).name if top5 else ""
        d_emb = chunk_emb[top5[0]["_ci"]] if top5 else np.zeros(chunk_emb.shape[1], dtype=np.float32)
        dec = arb.route(q_embs[i], sig, top_source=t1_name, detected_service=svc, doc_embedding=d_emb)

        # Unbiased union(top-5 dense + top-3 BM25) for LLM judge.
        d_top5 = [Path(str(m["metadata"].get("source_file", ""))).name for m in dense_results[:12]]
        d_uniq: list[str] = []
        for s in d_top5:
            if s in rb_snips and s not in d_uniq:
                d_uniq.append(s)
            if len(d_uniq) >= 5:
                break
        b_uniq: list[str] = []
        for m in bm25_results:
            s = Path(str((m.get("metadata") or {}).get("source_file") or "")).name
            if s in rb_snips and s not in b_uniq:
                b_uniq.append(s)
            if len(b_uniq) >= 3:
                break
        union_srcs: list[str] = []
        for s in d_uniq + b_uniq:
            if s not in union_srcs:
                union_srcs.append(s)
            if len(union_srcs) >= 8:
                break
        union_details = [{"source_file": s, "title": rb_titles.get(s, ""), "snippet": rb_snips.get(s, "")} for s in union_srcs]

        x12_all.append(sig.as_list_v4_no_exemplar())
        top1_all.append(t1_name)
        p_all.append(float(dec.confidence))
        doc_emb_all.append(d_emb)
        prepared_all.append({
            **rec,
            "v71_p": round(float(dec.confidence), 4),
            "v71_route": dec.route,
            "top1_source": t1_name,
            "candidate_union": union_srcs,
            "candidate_details": union_details,
        })

    p_arr = np.asarray(p_all, dtype=np.float32)
    np.savez_compressed(
        NPZ_OUT,
        emb=q_embs,
        doc_emb=np.asarray(doc_emb_all, dtype=np.float32),
        x12=np.asarray(x12_all, dtype=np.float32),
        p_v71=p_arr,
        top1_source=np.asarray(top1_all, dtype=object),
        id=np.asarray([str(r["id"]) for r in rows], dtype=object),
        service=np.asarray([str(r["service"]) for r in rows], dtype=object),
    )

    # Select up to TARGET_AL_COUNT most informative borderline candidates (balanced by service).
    in_band = [idx for idx, pv in enumerate(p_all) if BAND_LO <= pv <= BAND_HI]
    # Priority: closest to p = 0.70 (decision-boundary / high-value false-negative & false-positive zone).
    in_band_sorted = sorted(in_band, key=lambda idx: abs(p_all[idx] - 0.70))
    svc_counts: Counter[str] = Counter()
    selected_idx: list[int] = []
    for idx in in_band_sorted:
        svc = str(rows[idx]["service"])
        if svc_counts[svc] >= MAX_PER_SERVICE:
            continue
        selected_idx.append(idx)
        svc_counts[svc] += 1
        if len(selected_idx) >= TARGET_AL_COUNT:
            break
    # If band had fewer than TARGET_AL_COUNT, fill remainder with hardest closest-to-0.70 overall (no duplicates).
    if len(selected_idx) < TARGET_AL_COUNT:
        chosen = set(selected_idx)
        rest = sorted((i for i in range(len(rows)) if i not in chosen), key=lambda idx: abs(p_all[idx] - 0.70))
        for idx in rest:
            svc = str(rows[idx]["service"])
            if svc_counts[svc] >= MAX_PER_SERVICE:
                continue
            selected_idx.append(idx)
            svc_counts[svc] += 1
            if len(selected_idx) >= TARGET_AL_COUNT:
                break

    with PREPARED_OUT.open("w", encoding="utf-8") as fh:
        for idx in selected_idx:
            fh.write(json.dumps(prepared_all[idx], ensure_ascii=False) + "\n")

    hist_bins = {
        "<0.25": int(np.sum(p_arr < 0.25)),
        "0.25-0.50": int(np.sum((p_arr >= 0.25) & (p_arr < 0.50))),
        "0.50-0.75": int(np.sum((p_arr >= 0.50) & (p_arr < 0.75))),
        "0.75-0.93": int(np.sum((p_arr >= 0.75) & (p_arr < 0.93))),
        "0.93-0.96": int(np.sum((p_arr >= 0.93) & (p_arr <= 0.96))),
        ">0.96": int(np.sum(p_arr > 0.96)),
    }
    summary = {
        "total_raw_scored": len(rows),
        "in_uncertainty_band_025_096": len(in_band),
        "selected_for_judge": len(selected_idx),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "p_v71_histogram_all": hist_bins,
        "selected_by_service": dict(svc_counts.most_common()),
        "selected_p_min": round(min(p_all[i] for i in selected_idx), 4) if selected_idx else 0.0,
        "selected_p_max": round(max(p_all[i] for i in selected_idx), 4) if selected_idx else 0.0,
        "selected_p_median": round(float(np.median([p_all[i] for i in selected_idx])), 4) if selected_idx else 0.0,
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n=== AL SELECTION SUMMARY ===\n{json.dumps(summary, indent=2, ensure_ascii=False)}")
    print(f"Wrote {PREPARED_OUT} & {NPZ_OUT} & {SUMMARY_OUT}")


if __name__ == "__main__":
    main()
