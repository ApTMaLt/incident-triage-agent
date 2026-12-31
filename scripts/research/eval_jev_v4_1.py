"""SRE-Jev v4.1: expanded disjoint DEV paraphrases + non-ASCII dense fallback + honest promotion gate.

Reuses pre-computed ``pool``, ``adv``, ``so_cal``, ``so_holdout`` embeddings and rerank scores
from ``data/external/jev_v4_feature_cache.npz``, vectorizes the expanded disjoint
``hard_paraphrase_dev_expanded.jsonl`` (224 rows, 68 runbooks, 0 overlap with any holdout)
plus refreshes ``hard_paraphrase_holdout.jsonl`` using the updated language-aware
``RunbookRetriever`` (``_prefers_dense_ranking``).

Evaluates every candidate **standalone** (``exemplar_memory=None``, ZERO manual kNN bypass!)
on all 3 frozen benchmarks under the EXACT unchanged promotion gate:
- ``E2E69``: ``TP >= 15/44`` and ``FP <= 1`` (wrong retrieved runbook on a positive counts as FP!)
- ``Adv152``: ``bal_acc >= 0.945``, ``hard_neg_fpr == 0.000``, ``raw_mismatch_fast == 0``
- ``SO_holdout`` (``n=625`` untouched labels): ``FPR <= 0.01``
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
    V4_RERANK_FEATURE_COUNT,
    V4_SCALAR_FEATURE_COUNT,
    _canonical_service,
    extract_retrieval_signals,
)
from src.jev.trainer import SREJevTrainer, select_conformal_thresholds
from src.rag.reranker import RunbookReranker
from src.rag.retriever import RunbookRetriever, _prefers_dense_ranking

BASE_CACHE = Path("data/external/jev_v4_feature_cache.npz")
DEV_EXPANDED = Path("benchmarks/results/hard_paraphrase_dev_expanded.jsonl")
HOLDOUT_PATH = Path("benchmarks/results/hard_paraphrase_holdout.jsonl")
V41_CACHE = Path("data/external/jev_v4_1_feature_cache.npz")
OUT_PATH = Path("benchmarks/results/jev_v4_1_eval.json")


def _vectorize_with_lang_aware_rrf(
    name: str,
    records: list[dict[str, Any]],
    retriever: RunbookRetriever,
    store: Any,
    chunk_ids: list[str],
    chunk_docs: list[str],
    chunk_metas: list[dict[str, Any]],
    chunk_emb_norm: np.ndarray,
    reranker: RunbookReranker,
) -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    clean_queries = [strip_transport_wrappers(str(r.get("raw_log") or r.get("log") or "").strip()) for r in records]
    q_emb = _normalize_rows(np.asarray(store.generate_embeddings(clean_queries), dtype=np.float32))
    sim_mat = q_emb @ chunk_emb_norm.T
    top_k = 5
    fetch_k = max(top_k * 4, 10)
    pool_k = max(top_k, settings.rerank_top_k)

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

    for i, (rec, query) in enumerate(zip(records, clean_queries, strict=True)):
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
        if _prefers_dense_ranking(query):
            svc_key = str(svc).lower().strip() if (svc and str(svc).strip()) else ""
            rerank_pool = sorted(
                rerank_pool,
                key=lambda e: (
                    (0 if svc_key in e["source_file"].lower() else 1) if svc_key else 0,
                    float(e["relevance_distance"] if e.get("relevance_distance") is not None else 2.0),
                    -e["rrf_score"],
                ),
            )
        elif svc and str(svc).strip():
            svc_key = str(svc).lower().strip()
            rerank_pool = sorted(
                rerank_pool,
                key=lambda e: (0 if svc_key in e["source_file"].lower() else 1, -e["rrf_score"]),
            )

        matches = rerank_pool[:top_k]
        top_doc = f"{matches[0].get('title') or ''} {matches[0].get('matched_content') or ''}".strip()[:400] if matches else ""
        rr_score = 0.0
        if top_doc:
            try:
                sc = reranker._get_scores(query, [top_doc])
                if sc:
                    rr_score = float(sc[0])
            except (ImportError, OSError, RuntimeError, ValueError):
                rr_score = 0.0

        sig = extract_retrieval_signals(query, matches, detected_service=svc, rerank_score=rr_score)
        row_id = str(rec.get("id") or f"{name}_{i + 1}")
        raw_src = str(rec.get("source") or f"grp:{row_id}")
        rb_src = Path(str(rec.get("runbook_source") or "")).name
        # Group expanded DEV rows by runbook file (strict GroupKFold separation by runbook!).
        group = rb_src if (int(rec.get("label", 0)) == 1 and rb_src) else raw_src

        base_feats.append(sig.as_list_v4_no_exemplar())
        rerank_scores.append(rr_score)
        labels.append(int(rec.get("label", 0)))
        top1_sources.append(Path(str(matches[0].get("source_file", ""))).name if matches else "")
        gt_sources.append(rb_src)
        services.append(_canonical_service(svc) or "")
        groups.append(group)
        clusters.append(_base_incident_cluster(row_id, row_id))
        kinds.append(str(rec.get("source") or ("pos" if int(rec.get("label", 0)) == 1 else "neg")))
        non_ascii.append(1 if _has_non_ascii(query) else 0)
        ids.append(row_id)

    print(f"Vectorized '{name}' ({len(records)} rows) in {time.perf_counter() - t0:.1f}s", flush=True)
    return {
        "x12": np.asarray(base_feats, dtype=np.float32),
        "rerank": np.asarray(rerank_scores, dtype=np.float32),
        "y": np.asarray(labels, dtype=int),
        "emb": q_emb,
        "top1_source": np.asarray(top1_sources, dtype=object),
        "gt_source": np.asarray(gt_sources, dtype=object),
        "clean_query": np.asarray(clean_queries, dtype=object),
        "service": np.asarray(services, dtype=object),
        "group": np.asarray(groups, dtype=object),
        "cluster": np.asarray(clusters, dtype=object),
        "kind": np.asarray(kinds, dtype=object),
        "non_ascii": np.asarray(non_ascii, dtype=int),
        "id": np.asarray(ids, dtype=object),
    }


def _load_or_build_v41_data(*, rebuild: bool = False) -> dict[str, dict[str, np.ndarray]]:
    assert BASE_CACHE.exists(), f"Missing base cache {BASE_CACHE}; run eval_jev_v4_semantic.py first."
    base = np.load(BASE_CACHE, allow_pickle=True)
    data = {
        s: {k.split("__", 1)[1]: base[k] for k in base.files if k.startswith(f"{s}__")}
        for s in ("pool", "dev", "adv", "so_cal", "so_holdout")
    }
    if V41_CACHE.exists() and not rebuild:
        print(f"Loading cached v4.1 splits from {V41_CACHE}...", flush=True)
        c41 = np.load(V41_CACHE, allow_pickle=True)
        for s in ("dev_exp", "hard_holdout"):
            data[s] = {k.split("__", 1)[1]: c41[k] for k in c41.files if k.startswith(f"{s}__")}
        return data

    dev_exp_recs = [json.loads(ln) for ln in DEV_EXPANDED.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ho_recs = [json.loads(ln) for ln in HOLDOUT_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Final anti-leakage assertion between dev_expanded and frozen holdout.
    dev_q = {str(r["raw_log"]).strip().lower() for r in dev_exp_recs}
    ho_q = {str(r["raw_log"]).strip().lower() for r in ho_recs}
    assert not (dev_q & ho_q), f"LEAK: {len(dev_q & ho_q)} shared texts between dev_expanded and holdout!"

    store = get_vector_store()
    retriever = RunbookRetriever(store=store)
    _ = retriever._get_bm25_results("warmup", 1)
    raw_col = store.collection.get(include=["embeddings", "documents", "metadatas"])
    chunk_ids = [str(x) for x in raw_col["ids"]]
    chunk_docs = [str(x or "") for x in raw_col["documents"]]
    chunk_metas = [dict(x or {}) for x in raw_col["metadatas"]]
    chunk_emb_norm = _normalize_rows(np.asarray(raw_col["embeddings"], dtype=np.float32))
    reranker = RunbookReranker()

    data["dev_exp"] = _vectorize_with_lang_aware_rrf(
        "dev_exp", dev_exp_recs, retriever, store, chunk_ids, chunk_docs, chunk_metas, chunk_emb_norm, reranker
    )
    data["hard_holdout"] = _vectorize_with_lang_aware_rrf(
        "hard_holdout", ho_recs, retriever, store, chunk_ids, chunk_docs, chunk_metas, chunk_emb_norm, reranker
    )
    packed = {f"{s}__{k}": v for s in ("dev_exp", "hard_holdout") for k, v in data[s].items()}
    V41_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(V41_CACHE, **packed)
    print(f"Saved v4.1 delta cache to {V41_CACHE}", flush=True)
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.40)
    parser.add_argument("--w-dev", type=float, default=3.0)
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()

    data = _load_or_build_v41_data(rebuild=args.rebuild_cache)
    pool, dev_orig, dev_exp = data["pool"], data["dev"], data["dev_exp"]
    ho, adv, so_cal, so_ho = data["hard_holdout"], data["adv"], data["so_cal"], data["so_holdout"]

    # Check exact retriever ceiling after language-aware dense fallback!
    pos_mask = ho["y"] == 1
    en_p = pos_mask & (ho["non_ascii"] == 0)
    ru_p = pos_mask & (ho["non_ascii"] == 1)
    en_t1 = sum(str(a) == str(b) for a, b in zip(ho["top1_source"][en_p], ho["gt_source"][en_p], strict=True))
    ru_t1 = sum(str(a) == str(b) for a, b in zip(ho["top1_source"][ru_p], ho["gt_source"][ru_p], strict=True))
    print(f"\nRetriever ceiling on frozen holdout: EN={en_t1}/{int(en_p.sum())} | RU={ru_t1}/{int(ru_p.sum())} | ALL={en_t1 + ru_t1}/{int(pos_mask.sum())}")

    # Runbook-grouped split on pool (80% train / 20% cal).
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    p_tr, p_cal = next(gss.split(pool["x12"], pool["y"], groups=pool["group"]))

    # Combined train = pool_train + dev_exp (zero overlap with so_cal, so_ho, adv, hard_ho!).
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

    # Calibration = pool_cal + disjoint so_cal (n=214 real SO rows).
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

    print("Computing strictly out-of-fold exemplar features (dev_exp + apples-to-apples dev_orig)...")
    tr_ex = _compute_exemplar_features(
        tr_emb, tr_svc, tr_top1, tr_emb, tr_y, tr_svc, tr_bank_src,
        q_cluster=tr_cls, bank_cluster=tr_cls, exclude_exact_self=True,
    )
    cal_ex = _compute_exemplar_features(cal_emb, cal_svc, cal_top1, tr_emb, tr_y, tr_svc, tr_bank_src)
    # Warm holdout lookup against BOTH dev_exp (full 68-runbook memory) and dev_orig (apples-to-apples v4).
    ho_ex_exp = _compute_exemplar_features(
        ho["emb"], ho["service"], ho["top1_source"],
        dev_exp["emb"], dev_exp["y"], dev_exp["service"], dev_exp["gt_source"],
    )
    ho_ex_orig = _compute_exemplar_features(
        ho["emb"], ho["service"], ho["top1_source"],
        dev_orig["emb"], dev_orig["y"], dev_orig["service"], dev_orig["gt_source"],
    )
    ho_ex_ver_exp = _compute_exemplar_features(
        ho["emb"], ho["service"], ho["gt_source"],
        dev_exp["emb"], dev_exp["y"], dev_exp["service"], dev_exp["gt_source"],
    )
    ho_ex_cold = np.zeros_like(ho_ex_exp)
    adv_ex = _compute_exemplar_features(adv["emb"], adv["service"], adv["top1_source"], tr_emb, tr_y, tr_svc, tr_bank_src)
    so_ho_ex = _compute_exemplar_features(so_ho["emb"], so_ho["service"], so_ho["top1_source"], tr_emb, tr_y, tr_svc, tr_bank_src)

    print(
        f"Exemplar stats | train pos={tr_ex[tr_y==1,0].mean():.3f} | cal neg={cal_ex[cal_y==0,0].mean():.3f} | "
        f"ho(dev_orig) pos={ho_ex_orig[pos_mask,0].mean():.3f} | ho(dev_exp) pos={ho_ex_exp[pos_mask,0].mean():.3f} "
        f"neg={ho_ex_exp[(ho['y']==0)&e2e_mask,0].mean():.3f}"
    )

    specs = [
        ("v4.1_lr", "v4", "linear", V4_SCALAR_FEATURE_COUNT, (0.1, 1.0, 10.0)),
        ("v4.1_mlp", "v4", "mlp", V4_SCALAR_FEATURE_COUNT, (0.3, 1.0, 3.0)),
        ("v4.1_lr_rerank", "v4_rerank", "linear", V4_RERANK_FEATURE_COUNT, (0.1, 1.0, 10.0)),
        ("v4.1_mlp_rerank", "v4_rerank", "mlp", V4_RERANK_FEATURE_COUNT, (0.3, 1.0, 3.0)),
    ]

    report: dict[str, Any] = {
        "config": {
            "dropout": args.dropout,
            "dropout_mode": "symmetric_pos_and_neg",
            "w_dev": args.w_dev,
            "n_train": int(len(tr_y)),
            "n_dev_expanded": int(len(dev_exp["y"])),
            "n_cal": int(len(cal_y)),
            "n_so_holdout": int(len(so_ho["y"])),
            "retriever_ceiling_en": f"{en_t1}/{int(en_p.sum())}",
            "retriever_ceiling_ru": f"{ru_t1}/{int(ru_p.sum())}",
            "retriever_ceiling_all": f"{en_t1 + ru_t1}/{int(pos_mask.sum())}",
        },
        "candidates": {},
    }

    baseline_art = JevModelArtifact.from_dict(json.loads(Path(settings.jev_model_path).read_text(encoding="utf-8")))
    best_candidate: tuple[tuple[int, int, float], str, JevModelArtifact] | None = None

    print("\n=== SRE-JEV V4.1 STANDALONE PARETO TABLE (EXPANDED DEV + LANG-AWARE RU RETRIEVAL, ZERO kNN BYPASS!) ===")
    hdr = (
        f"{'Model':17s} {'FPR':4s} {'a':4s} {'tau':9s} | "
        f"{'E2E_exp':7s} {'EN/RU':5s} {'FP(w)':5s} {'E2E_o':6s} {'V109':10s} {'C69':5s} | "
        f"{'AdvBal':6s} {'HFP':5s} {'MM':2s} | {'SO_FP':7s} {'Gate':4s}"
    )
    print(hdr)
    print("-" * len(hdr))
    bh = _eval_standalone_arbiter(
        baseline_art, ho["x12"][e2e_mask, :11], ho["y"][e2e_mask],
        non_ascii=ho["non_ascii"][e2e_mask],
        top1_source=ho["top1_source"][e2e_mask], expected_source=ho["gt_source"][e2e_mask],
        require_source_match_for_pos=True,
    )
    ba = _eval_standalone_arbiter(baseline_art, adv["x12"][:, :11], adv["y"], hard_neg_mask=adv_hard_mask)
    bs = _eval_standalone_arbiter(baseline_art, so_ho["x12"][:, :11], so_ho["y"])
    print(
        f"{'baseline_v3':17s} {'base':4s} {'-':4s} {baseline_art.tau_hi:.2f}/{baseline_art.tau_lo:.2f} | "
        f"{bh['tp']:2d}/44   {bh['en_tp']:2d}/{bh['ru_tp']:<2d} {bh['fp']:1d}({bh['wrong_rb_fp']})  {'-':6s} {'-':10s} {'-':5s} | "
        f"{ba['bal_acc']:6.4f} {ba['hard_neg_fpr']:5.3f} {ba['raw_mismatch_fast']:2d} | "
        f"{bs['fp']:2d}/625  {'CTRL':4s}"
    )

    for name, fmode, mtype, fdim, alphas in specs:
        x_tr = _apply_exemplar_dropout(_assemble_features(tr_x12, tr_ex, tr_rr, fmode), tr_y, args.dropout, seed=42)
        x_cal = _assemble_features(cal_x12, cal_ex, cal_rr, fmode)
        x_ho_exp = _assemble_features(ho["x12"][e2e_mask], ho_ex_exp[e2e_mask], ho["rerank"][e2e_mask], fmode)
        x_ho_orig = _assemble_features(ho["x12"][e2e_mask], ho_ex_orig[e2e_mask], ho["rerank"][e2e_mask], fmode)
        x_ho_ver = _assemble_features(ho["x12"], ho_ex_ver_exp, ho["rerank"], fmode)
        x_ho_c69 = _assemble_features(ho["x12"][e2e_mask], ho_ex_cold[e2e_mask], ho["rerank"][e2e_mask], fmode)
        x_adv = _assemble_features(adv["x12"], adv_ex, adv["rerank"], fmode)
        x_so = _assemble_features(so_ho["x12"], so_ho_ex, so_ho["rerank"], fmode)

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
            _verify_arbiter_parity(art, x_ho_exp[:1])
            he_exp = _eval_standalone_arbiter(
                art, x_ho_exp, ho["y"][e2e_mask], non_ascii=ho["non_ascii"][e2e_mask],
                top1_source=ho["top1_source"][e2e_mask], expected_source=ho["gt_source"][e2e_mask],
                require_source_match_for_pos=True,
            )
            he_orig = _eval_standalone_arbiter(
                art, x_ho_orig, ho["y"][e2e_mask], non_ascii=ho["non_ascii"][e2e_mask],
                top1_source=ho["top1_source"][e2e_mask], expected_source=ho["gt_source"][e2e_mask],
                require_source_match_for_pos=True,
            )
            hv = _eval_standalone_arbiter(
                art, x_ho_ver, ho["y"], non_ascii=ho["non_ascii"],
                top1_source=ho["gt_source"], expected_source=ho["gt_source"],
                require_source_match_for_pos=False,
            )
            hc = _eval_standalone_arbiter(
                art, x_ho_c69, ho["y"][e2e_mask], non_ascii=ho["non_ascii"][e2e_mask],
                top1_source=ho["top1_source"][e2e_mask], expected_source=ho["gt_source"][e2e_mask],
                require_source_match_for_pos=True,
            )
            ad = _eval_standalone_arbiter(art, x_adv, adv["y"], hard_neg_mask=adv_hard_mask)
            sh = _eval_standalone_arbiter(art, x_so, so_ho["y"])

            row = {
                "tau_hi": tau_hi,
                "tau_lo": tau_lo,
                "cal_fpr_upper_95": cal_u95,
                "hard_holdout_e2e_69": he_exp,
                "hard_holdout_e2e_69_dev_orig": he_orig,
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
                f"{he_exp['tp']:2d}/44   {he_exp['en_tp']:2d}/{he_exp['ru_tp']:<2d} {he_exp['fp']:1d}({he_exp['wrong_rb_fp']})  "
                f"{he_orig['tp']:2d}/44  {hv['tp']:2d}/44,{hv['fp']:2d}/65 {hc['tp']:2d}/44 | "
                f"{ad['bal_acc']:6.4f} {ad['hard_neg_fpr']:5.3f} {ad['raw_mismatch_fast']:2d} | "
                f"{sh['fp']:2d}/625  {'PASS' if passed else 'FAIL'}"
            )
            if passed:
                rank = (int(he_exp["fp"] == 0), int(fdim == V4_SCALAR_FEATURE_COUNT), he_exp["tp"], ad["bal_acc"])
                if best_candidate is None or rank > best_candidate[0]:
                    best_candidate = (rank, f"{name}@{max_fpr:.2f}", art)

        report["candidates"][name] = entry

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_PATH}")

    if best_candidate is not None:
        _, winner_tag, winner_art = best_candidate
        print(f"WINNER CLEARED ALL GATES: {winner_tag} (tau_hi={winner_art.tau_hi}, tau_lo={winner_art.tau_lo}, dim={winner_art.feature_dim})")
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
