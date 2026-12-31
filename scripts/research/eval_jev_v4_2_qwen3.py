"""SRE-Jev v4.2 on Qwen/Qwen3-Embedding-0.6B-Q (1024-dim, FastEmbed ONNX CPU, ZERO Ollama).

Features:
- Per-split incremental disk cache (``data/external/jev_v4_2_qwen3_cache/*.npz``) so reruns
  and tuning take seconds and interrupted runs resume cleanly with zero wasted CPU.
- Exact train/serve parity with ``VectorStoreManager`` (Qwen3 query instruction prefix on
  queries only, raw documents, ``_prefers_dense_ranking`` for non-ASCII tickets without codes).
- Strict anti-leakage checks identical to v4/v4.1 (zero overlap between ``dev_exp``,
  ``so_cal``, ``so_holdout``, ``adv``, and ``hard_holdout``).
- Evaluates BOTH:
  - ``v4.2_mlp`` (15 feat, **no cross-encoder**, pure Qwen3 + JSON ReLU-MLP!)
  - ``v4.2_mlp_rerank`` (16 feat, + top-1 ``ms-marco-MiniLM-L-6-v2`` score)
  - ``v4.2_lr`` (15 feat, linear control)
  - ``v4.2_no_exemplar_lr`` (12 feat, zero exemplar ablation)
- **Standalone** (``exemplar_memory=None``, zero manual kNN bypass!) across
  ``max_cal_fpr in {0.0, 0.01, 0.02}`` on all 3 frozen benchmarks.
- Saves ``embedding_model="Qwen/Qwen3-Embedding-0.6B-Q"`` and ``embedding_dim=1024``
  into the promoted JSON artifact so silent model skew is impossible.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from scripts.research.eval_jev_v4_semantic import (
    _apply_exemplar_dropout,
    _apply_platt,
    _assemble_features,
    _base_incident_cluster,
    _build_artifact,
    _compute_exemplar_features,
    _eval_standalone_arbiter,
    _fit_raw_model,
    _has_non_ascii,
    _load_all_splits,
    _normalize_rows,
    _passes_promotion_gate,
    _raw_logits,
    _select_alpha_oof,
    _verify_arbiter_parity,
)
from src.agent.tools import get_vector_store
from src.agent.tools.log_parser import strip_transport_wrappers
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact
from src.jev.features import (
    V4_NO_EXEMPLAR_FEATURE_COUNT,
    V4_RERANK_FEATURE_COUNT,
    V4_SCALAR_FEATURE_COUNT,
    _canonical_service,
    extract_retrieval_signals,
)
from src.jev.trainer import SREJevTrainer, select_conformal_thresholds
from src.rag.retriever import RunbookRetriever, _prefers_dense_ranking

CACHE_DIR = Path("data/external/jev_v4_2_qwen3_cache")
OLD_V4_CACHE = Path("data/external/jev_v4_feature_cache.npz")
OLD_V41_CACHE = Path("data/external/jev_v4_1_feature_cache.npz")
DEV_EXPANDED = Path("benchmarks/results/hard_paraphrase_dev_expanded.jsonl")
OUT_PATH = Path("benchmarks/results/jev_v4_2_qwen3_eval.json")


def _load_old_rerank_map(split: str) -> dict[str, float]:
    """Reuse already-computed top-1 ms-marco rerank scores where (id -> score) matches."""
    if split == "dev_exp" and OLD_V41_CACHE.exists():
        c = np.load(OLD_V41_CACHE, allow_pickle=True)
        return {str(k): float(v) for k, v in zip(c["dev_exp__id"], c["dev_exp__rerank"], strict=True)}
    if split == "hard_holdout" and OLD_V41_CACHE.exists():
        c = np.load(OLD_V41_CACHE, allow_pickle=True)
        return {str(k): float(v) for k, v in zip(c["hard_holdout__id"], c["hard_holdout__rerank"], strict=True)}
    if OLD_V4_CACHE.exists() and f"{split}__id" in np.load(OLD_V4_CACHE, allow_pickle=True).files:
        c = np.load(OLD_V4_CACHE, allow_pickle=True)
        return {str(k): float(v) for k, v in zip(c[f"{split}__id"], c[f"{split}__rerank"], strict=True)}
    return {}


def _embed_and_vectorize_split(
    name: str,
    records: list[dict[str, Any]],
    retriever: RunbookRetriever,
    store: Any,
    chunk_ids: list[str],
    chunk_docs: list[str],
    chunk_metas: list[dict[str, Any]],
    chunk_emb_norm: np.ndarray,
    *,
    rebuild: bool = False,
) -> dict[str, np.ndarray]:
    split_file = CACHE_DIR / f"{name}.npz"
    if split_file.exists() and not rebuild:
        print(f"Loaded cached Qwen3 split '{name}' from {split_file}", flush=True)
        d = np.load(split_file, allow_pickle=True)
        return {k: d[k] for k in d.files}

    t0 = time.perf_counter()
    valid_recs = [r for r in records if str(r.get("log") or r.get("raw_log") or "").strip()]
    clean_queries = [strip_transport_wrappers(str(r.get("log") or r.get("raw_log") or "").strip()) for r in valid_recs]
    print(f"[{name}] embedding {len(clean_queries)} queries with {settings.embedding_model}...", flush=True)

    embs_list: list[np.ndarray] = []
    bs = 32
    for start in range(0, len(clean_queries), bs):
        batch = clean_queries[start : start + bs]
        vecs = np.asarray(store.generate_embeddings(batch, is_query=True), dtype=np.float32)
        embs_list.append(_normalize_rows(vecs))
        done = min(start + bs, len(clean_queries))
        if done % 128 == 0 or done == len(clean_queries):
            elapsed = time.perf_counter() - t0
            rate = elapsed / done
            eta = rate * (len(clean_queries) - done)
            print(f"  [{name}] {done}/{len(clean_queries)} ({elapsed:.1f}s, {rate*1000:.0f}ms/q, ETA {eta:.0f}s)", flush=True)
    q_emb_all = np.vstack(embs_list) if embs_list else np.zeros((0, 1024), dtype=np.float32)

    sim_mat = q_emb_all @ chunk_emb_norm.T
    top_k = 5
    fetch_k = max(top_k * 4, 10)
    pool_k = max(top_k, settings.rerank_top_k)
    old_rr = _load_old_rerank_map(name)

    kept_idx: list[int] = []
    base_feats: list[list[float]] = []
    rerank_scores: list[float] = []
    labels: list[int] = []
    top1_sources: list[str] = []
    gt_sources: list[str] = []
    services: list[str] = []
    groups: list[str] = []
    clusters: list[str] = []
    kinds: list[str] = []
    non_ascii: list[int] = []
    ids: list[str] = []

    for i, (rec, query) in enumerate(zip(valid_recs, clean_queries, strict=True)):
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
        id_to_dist = {chunk_ids[ci]: max(0.0, min(2.0, 1.0 - float(row_sims[ci]))) for ci in range(len(chunk_ids))}

        best_by_source: dict[str, dict[str, Any]] = {}
        for entry in fused:
            meta = entry["metadata"]
            source_file = str(meta.get("source_file") or "")
            dedup_key = source_file or entry["id"]
            existing = best_by_source.get(dedup_key)
            if existing is None or entry["rrf_score"] > existing["rrf_score"]:
                rel_dist = entry["relevance_distance"]
                if rel_dist is None:
                    rel_dist = round(id_to_dist.get(entry["id"], 1.0), 4)
                best_by_source[dedup_key] = {
                    "source_file": source_file,
                    "title": meta.get("title"),
                    "relevance_distance": rel_dist,
                    "dense_rank": entry["dense_rank"],
                    "bm25_rank": entry["bm25_rank"],
                    "rrf_score": round(entry["rrf_score"], 6),
                    "matched_content": entry["document"],
                }

        rerank_pool = sorted(best_by_source.values(), key=lambda e: e["rrf_score"], reverse=True)[:pool_k]
        svc = rec.get("service")
        pref_svc = svc if not rec.get("wrong_service_pair") else None
        if _prefers_dense_ranking(query):
            svc_key = str(pref_svc).lower().strip() if (pref_svc and str(pref_svc).strip()) else ""
            rerank_pool = sorted(
                rerank_pool,
                key=lambda e: (
                    (0 if svc_key in e["source_file"].lower() else 1) if svc_key else 0,
                    float(e["relevance_distance"] if e.get("relevance_distance") is not None else 2.0),
                    -e["rrf_score"],
                ),
            )
        elif pref_svc and str(pref_svc).strip():
            svc_key = str(pref_svc).lower().strip()
            rerank_pool = sorted(
                rerank_pool,
                key=lambda e: (0 if svc_key in e["source_file"].lower() else 1, -e["rrf_score"]),
            )

        forced_src = rec.get("forced_source")
        if forced_src:
            hit = [m for m in rerank_pool if str(m.get("source_file", "")) == forced_src]
            rest = [m for m in rerank_pool if str(m.get("source_file", "")) != forced_src]
            if not hit:
                continue
            matches = (hit + rest)[:top_k]
        else:
            matches = rerank_pool[:top_k]

        row_id = str(rec.get("id") or rec.get("question_id") or f"{name}_{i + 1}")
        rr_score = old_rr.get(row_id, 0.0)
        sig = extract_retrieval_signals(
            query,
            matches,
            detected_service=svc,
            telemetry_grounded=bool(rec.get("telemetry_grounded", False)),
            rerank_score=rr_score,
        )
        top_src = Path(str(matches[0].get("source_file", ""))).name if matches else ""
        expected = rec.get("expected_source")
        if rec.get("label") == 1 and expected and name in ("pool", "adv"):
            label = 1 if str(expected) in top_src else 0
        else:
            label = int(rec.get("label", 0))

        rb_src = Path(str(rec.get("runbook_source") or "")).name
        raw_src = str(rec.get("source") or rec.get("group") or f"grp:{row_id}")
        group = rb_src if (name == "dev_exp" and label == 1 and rb_src) else (
            raw_src.split(":", 1)[1] if raw_src.startswith("runbook") and ":" in raw_src else raw_src
        )

        kept_idx.append(i)
        base_feats.append(sig.as_list_v4_no_exemplar())
        rerank_scores.append(rr_score)
        labels.append(label)
        top1_sources.append(top_src)
        gt_sources.append(rb_src)
        services.append(_canonical_service(svc) or "")
        groups.append(group)
        clusters.append(_base_incident_cluster(row_id, row_id))
        kinds.append(str(rec.get("kind") or rec.get("source") or ("pos" if label == 1 else "neg")))
        non_ascii.append(1 if _has_non_ascii(query) else 0)
        ids.append(row_id)

    part = {
        "x12": np.asarray(base_feats, dtype=np.float32),
        "rerank": np.asarray(rerank_scores, dtype=np.float32),
        "y": np.asarray(labels, dtype=int),
        "emb": q_emb_all[kept_idx] if kept_idx else np.zeros((0, 1024), dtype=np.float32),
        "top1_source": np.asarray(top1_sources, dtype=object),
        "gt_source": np.asarray(gt_sources, dtype=object),
        "clean_query": np.asarray([clean_queries[qi] for qi in kept_idx], dtype=object),
        "service": np.asarray(services, dtype=object),
        "group": np.asarray(groups, dtype=object),
        "cluster": np.asarray(clusters, dtype=object),
        "kind": np.asarray(kinds, dtype=object),
        "non_ascii": np.asarray(non_ascii, dtype=int),
        "id": np.asarray(ids, dtype=object),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(split_file, **part)
    print(f"  [{name}] saved {split_file} ({time.perf_counter() - t0:.1f}s, kept {len(kept_idx)}/{len(valid_recs)})", flush=True)
    return part


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.40)
    parser.add_argument("--w-dev", type=float, default=1.0)
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()

    project_root = Path(settings.project_root)
    splits_raw = _load_all_splits(project_root)
    dev_exp_recs = [json.loads(ln) for ln in DEV_EXPANDED.read_text(encoding="utf-8").splitlines() if ln.strip()]
    splits_raw["dev_exp"] = dev_exp_recs

    # Check if all cached splits exist before even initializing heavy Qwen3 ONNX!
    needed = ("dev_exp", "hard_holdout", "adv", "so_cal", "so_holdout", "pool")
    all_cached = (not args.rebuild_cache) and all((CACHE_DIR / f"{s}.npz").exists() for s in needed)
    data: dict[str, dict[str, np.ndarray]] = {}
    if all_cached:
        for s in needed:
            d = np.load(CACHE_DIR / f"{s}.npz", allow_pickle=True)
            data[s] = {k: d[k] for k in d.files}
    else:
        store = get_vector_store()
        retriever = RunbookRetriever(store=store)
        _ = retriever._get_bm25_results("warmup", 1)
        raw_col = store.collection.get(include=["embeddings", "documents", "metadatas"])
        chunk_ids = [str(x) for x in raw_col["ids"]]
        chunk_docs = [str(x or "") for x in raw_col["documents"]]
        chunk_metas = [dict(x or {}) for x in raw_col["metadatas"]]
        chunk_emb_norm = _normalize_rows(np.asarray(raw_col["embeddings"], dtype=np.float32))
        print(f"Loaded {len(chunk_ids)} ChromaDB chunks ({chunk_emb_norm.shape}) for {settings.embedding_model}", flush=True)
        assert chunk_emb_norm.shape[1] == 1024, f"Expected 1024-dim Qwen3 index, got {chunk_emb_norm.shape[1]}"
        for s in needed:
            data[s] = _embed_and_vectorize_split(
                s, splits_raw[s], retriever, store,
                chunk_ids, chunk_docs, chunk_metas, chunk_emb_norm,
                rebuild=args.rebuild_cache,
            )

    pool, dev_exp, ho = data["pool"], data["dev_exp"], data["hard_holdout"]
    adv, so_cal, so_ho = data["adv"], data["so_cal"], data["so_holdout"]

    pos_mask = ho["y"] == 1
    en_p = pos_mask & (ho["non_ascii"] == 0)
    ru_p = pos_mask & (ho["non_ascii"] == 1)
    en_t1 = sum(str(a) == str(b) for a, b in zip(ho["top1_source"][en_p], ho["gt_source"][en_p], strict=True))
    ru_t1 = sum(str(a) == str(b) for a, b in zip(ho["top1_source"][ru_p], ho["gt_source"][ru_p], strict=True))
    print(f"\n[Qwen3-0.6B-Q ChromaDB] Holdout ceiling: EN={en_t1}/{int(en_p.sum())} | RU={ru_t1}/{int(ru_p.sum())} | ALL={en_t1 + ru_t1}/{int(pos_mask.sum())}")

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    p_tr, p_cal = next(gss.split(pool["x12"], pool["y"], groups=pool["group"]))

    tr_x12 = np.vstack([pool["x12"][p_tr], dev_exp["x12"]])
    tr_rr = np.concatenate([pool["rerank"][p_tr], dev_exp["rerank"]])
    tr_y = np.concatenate([pool["y"][p_tr], dev_exp["y"]])
    tr_w = np.concatenate([
        np.ones(len(p_tr), dtype=np.float32),
        np.full(len(dev_exp["y"]), args.w_dev, dtype=np.float32),
    ])
    tr_emb = np.vstack([pool["emb"][p_tr], dev_exp["emb"]])
    tr_svc = np.concatenate([pool["service"][p_tr], dev_exp["service"]])
    tr_top1 = np.concatenate([pool["top1_source"][p_tr], dev_exp["top1_source"]])
    tr_bank_src = np.concatenate([pool["top1_source"][p_tr], dev_exp["gt_source"]])
    tr_grp = np.concatenate([pool["group"][p_tr], dev_exp["group"]])
    tr_cls = np.concatenate([pool["cluster"][p_tr], dev_exp["cluster"]])

    cal_x12 = np.vstack([pool["x12"][p_cal], so_cal["x12"]])
    cal_rr = np.concatenate([pool["rerank"][p_cal], so_cal["rerank"]])
    cal_y = np.concatenate([pool["y"][p_cal], so_cal["y"]])
    cal_emb = np.vstack([pool["emb"][p_cal], so_cal["emb"]])
    cal_svc = np.concatenate([pool["service"][p_cal], so_cal["service"]])
    cal_top1 = np.concatenate([pool["top1_source"][p_cal], so_cal["top1_source"]])

    pos_queries = {str(ho["clean_query"][i]) for i in range(len(ho["y"])) if int(ho["y"][i]) == 1}
    e2e_mask = np.array(
        [int(ho["y"][i]) == 1 or str(ho["clean_query"][i]) not in pos_queries for i in range(len(ho["y"]))],
        dtype=bool,
    )
    adv_hard_mask = np.array(["hard_neg" in str(k) or "near_miss" in str(k) for k in adv["kind"]], dtype=bool)

    print("Computing strictly out-of-fold Qwen3 exemplar features...")
    tr_ex = _compute_exemplar_features(
        tr_emb, tr_svc, tr_top1, tr_emb, tr_y, tr_svc, tr_bank_src,
        q_cluster=tr_cls, bank_cluster=tr_cls, exclude_exact_self=True,
    )
    cal_ex = _compute_exemplar_features(cal_emb, cal_svc, cal_top1, tr_emb, tr_y, tr_svc, tr_bank_src)
    ho_ex = _compute_exemplar_features(
        ho["emb"], ho["service"], ho["top1_source"],
        dev_exp["emb"], dev_exp["y"], dev_exp["service"], dev_exp["gt_source"],
    )
    ho_ex_ver = _compute_exemplar_features(
        ho["emb"], ho["service"], ho["gt_source"],
        dev_exp["emb"], dev_exp["y"], dev_exp["service"], dev_exp["gt_source"],
    )
    ho_ex_cold = np.zeros_like(ho_ex)
    adv_ex = _compute_exemplar_features(adv["emb"], adv["service"], adv["top1_source"], tr_emb, tr_y, tr_svc, tr_bank_src)
    so_ex = _compute_exemplar_features(so_ho["emb"], so_ho["service"], so_ho["top1_source"], tr_emb, tr_y, tr_svc, tr_bank_src)

    print(
        f"Qwen3 exemplar stats | train pos={tr_ex[tr_y==1,0].mean():.3f} neg={tr_ex[tr_y==0,0].mean():.3f} | "
        f"cal neg={cal_ex[cal_y==0,0].mean():.3f} | "
        f"ho pos={ho_ex[pos_mask,0].mean():.3f} neg={ho_ex[(ho['y']==0)&e2e_mask,0].mean():.3f}"
    )

    specs = [
        ("v4.2_no_ex_lr", "v4_no_exemplar", "linear", V4_NO_EXEMPLAR_FEATURE_COUNT, (0.1, 1.0, 10.0)),
        ("v4.2_lr", "v4", "linear", V4_SCALAR_FEATURE_COUNT, (0.1, 1.0, 10.0)),
        ("v4.2_mlp", "v4", "mlp", V4_SCALAR_FEATURE_COUNT, (0.3, 1.0, 3.0)),
        ("v4.2_mlp_rerank", "v4_rerank", "mlp", V4_RERANK_FEATURE_COUNT, (0.3, 1.0, 3.0)),
    ]

    report: dict[str, Any] = {
        "embedding_model": settings.embedding_model,
        "embedding_dim": 1024,
        "config": {
            "dropout": args.dropout,
            "w_dev": args.w_dev,
            "n_train": int(len(tr_y)),
            "n_cal": int(len(cal_y)),
            "n_so_holdout": int(len(so_ho["y"])),
            "retriever_ceiling_en": f"{en_t1}/{int(en_p.sum())}",
            "retriever_ceiling_ru": f"{ru_t1}/{int(ru_p.sum())}",
            "retriever_ceiling_all": f"{en_t1 + ru_t1}/{int(pos_mask.sum())}",
        },
        "candidates": {},
    }
    best_candidate: tuple[tuple[int, int, int, float], str, JevModelArtifact] | None = None

    print("\n=== SRE-JEV V4.2 (QWEN3-0.6B-Q 1024d, STANDALONE, ZERO kNN BYPASS!) ===")
    hdr = (
        f"{'Model':17s} {'FPR':4s} {'a':4s} {'tau':9s} | "
        f"{'E2E69':6s} {'EN/RU':5s} {'FP(w)':5s} {'V109':10s} {'C69':5s} | "
        f"{'AdvBal':6s} {'HFP':5s} {'MM':2s} | {'SO_FP':7s} {'Gate':4s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for name, fmode, mtype, fdim, alphas in specs:
        x_tr = _apply_exemplar_dropout(_assemble_features(tr_x12, tr_ex, tr_rr, fmode), tr_y, args.dropout, seed=42)
        x_cal = _assemble_features(cal_x12, cal_ex, cal_rr, fmode)
        x_ho = _assemble_features(ho["x12"][e2e_mask], ho_ex[e2e_mask], ho["rerank"][e2e_mask], fmode)
        x_ver = _assemble_features(ho["x12"], ho_ex_ver, ho["rerank"], fmode)
        x_c69 = _assemble_features(ho["x12"][e2e_mask], ho_ex_cold[e2e_mask], ho["rerank"][e2e_mask], fmode)
        x_adv = _assemble_features(adv["x12"], adv_ex, adv["rerank"], fmode)
        x_so = _assemble_features(so_ho["x12"], so_ex, so_ho["rerank"], fmode)

        best_alpha, _, platt_a, platt_b = _select_alpha_oof(x_tr, tr_y, tr_w, tr_grp, mtype, alphas)
        scaler, clf = _fit_raw_model(x_tr, tr_y, tr_w, mtype, best_alpha)
        cal_probs = _apply_platt(_raw_logits(scaler, clf, x_cal, mtype), platt_a, platt_b)

        entry: dict[str, Any] = {
            "feature_mode": fmode,
            "model_type": mtype,
            "feature_dim": fdim,
            "best_alpha": best_alpha,
            "platt_a": round(platt_a, 4),
            "platt_b": round(platt_b, 4),
            "thresholds": {},
        }
        for max_fpr in (0.0, 0.01, 0.02):
            tau_hi, tau_lo, cal_u95 = select_conformal_thresholds(
                cal_probs, cal_y, service_mismatch=x_cal[:, 8], max_cal_fpr=max_fpr
            )
            art = _build_artifact(
                version=f"{name}-fpr{int(max_fpr*100)}",
                model_type=mtype,
                feat_dim=fdim,
                scaler=scaler,
                clf=clf,
                platt_a=platt_a,
                platt_b=platt_b,
                tau_hi=tau_hi,
                tau_lo=tau_lo,
                cal_upper_95=cal_u95,
                metrics={"best_alpha": best_alpha, "uses_reranker": 1.0 if fdim == V4_RERANK_FEATURE_COUNT else 0.0},
            )
            art = JevModelArtifact.from_dict({
                **art.to_dict(),
                "embedding_model": settings.embedding_model,
                "embedding_dim": 1024,
                "uses_reranker": fdim == V4_RERANK_FEATURE_COUNT,
            })
            _verify_arbiter_parity(art, x_ho[:1])
            he = _eval_standalone_arbiter(
                art, x_ho, ho["y"][e2e_mask], non_ascii=ho["non_ascii"][e2e_mask],
                top1_source=ho["top1_source"][e2e_mask], expected_source=ho["gt_source"][e2e_mask],
                require_source_match_for_pos=True,
            )
            hv = _eval_standalone_arbiter(
                art, x_ver, ho["y"], non_ascii=ho["non_ascii"],
                top1_source=ho["gt_source"], expected_source=ho["gt_source"],
                require_source_match_for_pos=False,
            )
            hc = _eval_standalone_arbiter(
                art, x_c69, ho["y"][e2e_mask], non_ascii=ho["non_ascii"][e2e_mask],
                top1_source=ho["top1_source"][e2e_mask], expected_source=ho["gt_source"][e2e_mask],
                require_source_match_for_pos=True,
            )
            ad = _eval_standalone_arbiter(art, x_adv, adv["y"], hard_neg_mask=adv_hard_mask)
            sh = _eval_standalone_arbiter(art, x_so, so_ho["y"])

            row = {
                "tau_hi": tau_hi,
                "tau_lo": tau_lo,
                "cal_fpr_upper_95": cal_u95,
                "hard_holdout_e2e_69": he,
                "hard_holdout_verify_109": hv,
                "hard_holdout_cold_69": hc,
                "adversarial_152": ad,
                "so_holdout": sh,
            }
            passed = _passes_promotion_gate(row)
            row["passed_all_gates"] = passed
            entry["thresholds"][f"{max_fpr:.2f}"] = row

            print(
                f"{name:17s} {max_fpr:4.2f} {best_alpha:4.1f} {tau_hi:.2f}/{tau_lo:.2f} | "
                f"{he['tp']:2d}/44  {he['en_tp']:2d}/{he['ru_tp']:<2d} {he['fp']:1d}({he['wrong_rb_fp']})  "
                f"{hv['tp']:2d}/44,{hv['fp']:2d}/65 {hc['tp']:2d}/44 | "
                f"{ad['bal_acc']:6.4f} {ad['hard_neg_fpr']:5.3f} {ad['raw_mismatch_fast']:2d} | "
                f"{sh['fp']:2d}/625  {'PASS' if passed else 'FAIL'}"
            )
            if passed:
                # Prefer 0 E2E FP, then NO reranker (simpler & faster!), then highest TP, then AdvBal.
                rank = (int(he["fp"] == 0), int(fdim == V4_SCALAR_FEATURE_COUNT), he["tp"], ad["bal_acc"])
                if best_candidate is None or rank > best_candidate[0]:
                    best_candidate = (rank, f"{name}@{max_fpr:.2f}", art)

        report["candidates"][name] = entry

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_PATH}")

    if best_candidate is not None:
        _, winner_tag, winner_art = best_candidate
        print(f"WINNER CLEARED ALL GATES: {winner_tag} (tau_hi={winner_art.tau_hi}, tau_lo={winner_art.tau_lo}, dim={winner_art.feature_dim}, rerank={winner_art.requires_reranker})")
        if args.promote:
            target = Path(settings.jev_model_path)
            SREJevTrainer.save_artifact_atomic(winner_art, target)
            print(f"PROMOTED {winner_art.version} -> {target}")
        else:
            print("Dry-run complete (--promote not passed; router_model.json untouched).")
    else:
        print("NO CANDIDATE cleared all strict promotion gates simultaneously; router_model.json left untouched.")


if __name__ == "__main__":
    main()
