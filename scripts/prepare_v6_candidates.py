"""Precompute Qwen3 embeddings, retrieval features, and union(top-5 Qwen3 + top-3 BM25) for real_inscope_v6.

Running this ONCE before sending the dataset to the corporate laptop eliminates ALL
embedding & ChromaDB work on the laptop (so judging 786 incidents takes ~3-5 min instead of ~35 min).

Outputs (gitignored under ``data/external/real_v6/``):
- ``data/external/real_v6/real_inscope_v6_prepared.jsonl`` (ready for ``judge_real_inscope_v6_corp.py``)
- ``data/external/real_v6/real_v6_features_100.npz`` (cached ``emb``, ``x12``, ``top1_source``, etc.)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.agent.tools import get_vector_store
from src.agent.tools.log_parser import strip_transport_wrappers
from src.jev.features import extract_retrieval_signals
from src.rag.retriever import RunbookRetriever

RAW_IN = Path("data/external/real_v6/real_inscope_v6_candidates.jsonl")
PREPARED_OUT = Path("data/external/real_v6/real_inscope_v6_prepared.jsonl")
NPZ_OUT = Path("data/external/real_v6/real_v6_features_100.npz")
RUNBOOKS_DIR = Path("data/runbooks")


def _union_candidates_fast(
    query: str,
    q_emb: np.ndarray,
    service: str,
    doc_embs: np.ndarray,
    doc_srcs: list[str],
    retriever: RunbookRetriever,
    rb_titles: dict[str, str],
    rb_snips: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build unbiased union(top-5 Qwen3 dense + top-3 BM25) and top-5 RRF-like match dicts for x12."""
    q_norm = q_emb / max(float(np.linalg.norm(q_emb)), 1e-8)
    sims = doc_embs @ q_norm
    best_by_rb: dict[str, float] = {}
    for idx, src in enumerate(doc_srcs):
        s = float(sims[idx])
        if src not in best_by_rb or s > best_by_rb[src]:
            best_by_rb[src] = s

    dense_ranked = sorted(best_by_rb.items(), key=lambda kv: kv[1], reverse=True)
    dense_rank_map = {src: r for r, (src, _) in enumerate(dense_ranked, start=1)}

    # BM25 ranking using production RunbookRetriever.BM25Scorer verbatim.
    bm25_hits = retriever._get_bm25_results(query, limit=15)
    bm25_rank_map: dict[str, int] = {}
    for h in bm25_hits:
        src = Path(str((h.get("metadata") or {}).get("source_file") or h.get("source_file") or "")).name
        if src and src not in bm25_rank_map:
            bm25_rank_map[src] = len(bm25_rank_map) + 1

    # Unbiased union(top-5 Qwen3 dense + top-3 BM25), prioritizing same-service ties only within dense distance.
    dense_top5 = [
        src for src, _ in sorted(
            best_by_rb.items(),
            key=lambda kv: (0 if service.lower() in kv[0].lower() else 1, -kv[1]),
        )[:5]
    ]
    bm25_top3 = [src for src, r in sorted(bm25_rank_map.items(), key=lambda kv: kv[1])[:3]]

    seen: set[str] = set()
    union_srcs: list[str] = []
    for src in dense_top5 + bm25_top3:
        if src in rb_snips and src not in seen:
            seen.add(src)
            union_srcs.append(src)
        if len(union_srcs) >= 8:
            break

    union_dicts = [
        {"source_file": s, "title": rb_titles.get(s, ""), "snippet": rb_snips.get(s, "")}
        for s in union_srcs
    ]

    # Build top-5 RRF matches matching production RunbookRetriever conventions (k=60).
    k_rrf = 60.0
    all_srcs = set(dense_rank_map) | set(bm25_rank_map)
    rrf_scored: list[tuple[str, float]] = []
    for src in all_srcs:
        score = 0.0
        if src in dense_rank_map:
            score += 1.0 / (k_rrf + dense_rank_map[src])
        if src in bm25_rank_map:
            score += 1.0 / (k_rrf + bm25_rank_map[src])
        rrf_scored.append((src, score))
    rrf_scored.sort(key=lambda kv: kv[1], reverse=True)

    matches: list[dict[str, Any]] = []
    for src, rrf_sc in rrf_scored[:5]:
        sim = best_by_rb.get(src, 0.0)
        matches.append({
            "source_file": src,
            "title": rb_titles.get(src, ""),
            "rrf_score": round(rrf_sc, 6),
            "relevance_distance": round(max(0.0, 1.0 - sim), 6),
            "bm25_rank": bm25_rank_map.get(src),
        })
    return union_dicts, matches


def main() -> None:
    t0 = time.perf_counter()
    rows = [json.loads(ln) for ln in RAW_IN.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"Loaded {len(rows)} candidates from {RAW_IN}", flush=True)

    rb_titles: dict[str, str] = {}
    rb_snips: dict[str, str] = {}
    for p in sorted(RUNBOOKS_DIR.glob("*.md")):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        rb_titles[p.name] = txt.splitlines()[0].lstrip("# ").strip()
        rb_snips[p.name] = " ".join(txt.splitlines()[1:]).replace("\n", " ")[:240].strip()

    store = get_vector_store()
    retriever = RunbookRetriever(store=store)

    got = store.collection.get(include=["embeddings", "metadatas"])
    doc_embs = np.asarray(got["embeddings"], dtype=np.float32)
    doc_embs /= np.maximum(np.linalg.norm(doc_embs, axis=1, keepdims=True), 1e-8)
    doc_srcs = [Path(str((m or {}).get("source_file", ""))).name for m in got["metadatas"]]
    print(f"ChromaDB loaded: {doc_embs.shape[0]} chunks x {doc_embs.shape[1]}d", flush=True)

    queries = [strip_transport_wrappers(str(r["raw_log"]))[:1200] for r in rows]
    batch_size = 32
    embs_list: list[np.ndarray] = []
    for start in range(0, len(queries), batch_size):
        chunk = queries[start : start + batch_size]
        vecs = store.generate_embeddings(chunk, is_query=True)
        embs_list.append(np.asarray(vecs, dtype=np.float32))
        done = min(start + batch_size, len(queries))
        if done % 128 == 0 or done == len(queries):
            print(f"  embedded {done}/{len(queries)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    emb_mat = np.vstack(embs_list)

    x12_rows: list[list[float]] = []
    top1_sources: list[str] = []
    non_ascii: list[bool] = []
    prepared_rows: list[dict[str, Any]] = []
    for idx, (rec, q, q_emb) in enumerate(zip(rows, queries, emb_mat, strict=True)):
        union_dicts, matches = _union_candidates_fast(
            q, q_emb, str(rec["service"]), doc_embs, doc_srcs, retriever, rb_titles, rb_snips,
        )
        sig = extract_retrieval_signals(q, matches, detected_service=str(rec["service"]))
        x12_rows.append(sig.as_list_v4_no_exemplar())
        top1_sources.append(Path(str(matches[0]["source_file"])).name if matches else "")
        non_ascii.append(any(ord(ch) > 127 for ch in q))
        prepared_rows.append({
            **rec,
            "candidate_union": [d["source_file"] for d in union_dicts],
            "candidate_details": union_dicts,
            "top1_source": top1_sources[-1],
        })
        if (idx + 1) % 200 == 0:
            print(f"  prepared {idx + 1}/{len(rows)}", flush=True)

    with PREPARED_OUT.open("w", encoding="utf-8") as fh:
        for pr in prepared_rows:
            fh.write(json.dumps(pr, ensure_ascii=False) + "\n")

    np.savez_compressed(
        NPZ_OUT,
        emb=emb_mat,
        x12=np.asarray(x12_rows, dtype=np.float32),
        top1_source=np.asarray(top1_sources, dtype=object),
        id=np.asarray([str(r["id"]) for r in rows], dtype=object),
        split=np.asarray([str(r["split"]) for r in rows], dtype=object),
        service=np.asarray([str(r["service"]) for r in rows], dtype=object),
        strict_hit=np.asarray([bool(r.get("strict_rule_hit")) for r in rows], dtype=bool),
        strict_rb=np.asarray([str(r.get("strict_rule_runbook") or "") for r in rows], dtype=object),
        search_rb=np.asarray([str(r.get("search_runbook") or "") for r in rows], dtype=object),
        non_ascii=np.asarray(non_ascii, dtype=bool),
    )
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {PREPARED_OUT} & {NPZ_OUT}", flush=True)


if __name__ == "__main__":
    main()
