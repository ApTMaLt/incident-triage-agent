"""Scale test: 100 base runbooks vs 250 runbooks (+150 train-only drafts, ZERO cal/test leaks).

Directly tests whether ``strict_rule`` degrades (false positives / collisions) when the KB grows
2.5x while ``SRE-Jev v5`` (Qwen3-0.6B-Q 1024d) stays precise on frozen ``real_test_v2`` (2019-2026).

Notice:
- Reuses precomputed ``real_v5_qwen3_embs.npz`` (1200 x 1024) and ``484 x 1024`` base ChromaDB chunks.
- Embeds ONLY the 150 train-only draft runbooks (saved to ``data/external/real_v5/drafts_150_qwen3_embs.npz``).
- Asserts 100% of the 150 drafts came strictly from ``split == 'train'``.
- Measures ``strict_rule`` false-hit inflation on ``UNCOVERED``/``OOD`` (n=202 in test!) AND
  ``SRE-Jev v5`` precision/FPR/recall/deflection on the exact same frozen ``real_test_v2`` (n=240).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from scripts.research.eval_jev_v4_semantic import (
    _apply_exemplar_dropout,
    _apply_platt,
    _assemble_features,
    _build_artifact,
    _compute_exemplar_features,
    _fit_raw_model,
    _normalize_rows,
    _raw_logits,
    _select_alpha_oof,
)
from scripts.research.eval_jev_v5_real import _eval_artifact_on_real, _score_real_slices
from src.agent.signature_matcher import match_distinctive_signature
from src.agent.tools import get_vector_store
from src.agent.tools.log_parser import strip_transport_wrappers
from src.core.config import settings
from src.jev.features import (
    V4_NO_EXEMPLAR_FEATURE_COUNT,
    V4_RERANK_FEATURE_COUNT,
    extract_retrieval_signals,
)
from src.jev.trainer import select_conformal_thresholds
from src.rag.bm25 import BM25Scorer
from src.rag.reranker import RunbookReranker
from src.rag.retriever import RunbookRetriever, _prefers_dense_ranking

REAL_DIR = Path("data/external/real_v5")
JUDGED_PATH = REAL_DIR / "real_incidents_v2_judged.jsonl"
EMBS_PATH = REAL_DIR / "real_v5_qwen3_embs.npz"
DRAFTS_DIR = REAL_DIR / "runbooks_drafts_150"
MANIFEST_PATH = Path("from_corp_pc/v5_real_handoff/runbooks_drafts_150_manifest.jsonl")
DRAFTS_EMB_CACHE = REAL_DIR / "drafts_150_qwen3_embs.npz"
FEAT_100 = REAL_DIR / "real_v5_features_100.npz"
FEAT_250 = REAL_DIR / "real_v5_features_250.npz"
QWEN_CACHE = Path("data/external/jev_v4_2_qwen3_cache")
OUT_PATH = Path("benchmarks/results/jev_v5_scale_250_eval.json")


def _check_strict_against_catalog(
    text: str,
    svc: str,
    rb_by_svc: dict[str, list[tuple[str, str]]],
) -> tuple[bool, str]:
    for rb_name, rb_content in rb_by_svc.get(svc, []):
        try:
            res = match_distinctive_signature(text, rb_content, expected_source=rb_name)
        except TypeError:
            res = match_distinctive_signature(text, rb_content)
        if isinstance(res, dict) and res.get("matched"):
            return True, rb_name
        if res is True:
            return True, rb_name
    return False, ""


def _build_or_load_drafts_index(store: Any, judged_by_id: dict[str, dict[str, Any]]) -> tuple[list[str], list[str], list[dict[str, Any]], np.ndarray]:
    man = [json.loads(ln) for ln in MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bad = [m for m in man if judged_by_id.get(str(m.get("candidate_id")), {}).get("split") != "train"]
    assert not bad, f"LEAK: {len(bad)} non-train drafts!"
    draft_files = sorted(DRAFTS_DIR.glob("*.md"))
    assert len(draft_files) == 150, f"Expected 150 drafts, found {len(draft_files)}"

    ids = [f"draft_{p.stem}" for p in draft_files]
    docs: list[str] = []
    metas: list[dict[str, Any]] = []
    for p in draft_files:
        raw = p.read_text(encoding="utf-8")
        first_line = raw.splitlines()[0].lstrip("# ").strip() if raw.splitlines() else p.stem
        svc = p.name.split("_", 1)[0]
        docs.append(f"{first_line}\n{raw[:1100]}")
        metas.append({"source_file": p.name, "title": first_line, "service": svc, "is_draft": True})

    if DRAFTS_EMB_CACHE.exists():
        print(f"Loading cached 150 draft embeddings from {DRAFTS_EMB_CACHE}", flush=True)
        d = np.load(DRAFTS_EMB_CACHE, allow_pickle=True)
        embs = _normalize_rows(np.asarray(d["embeddings"], dtype=np.float32))
    else:
        t0 = time.perf_counter()
        print(f"Embedding 150 train-only draft runbooks with {settings.embedding_model}...", flush=True)
        out: list[np.ndarray] = []
        bs = 25
        for i in range(0, len(docs), bs):
            vecs = np.asarray(store.generate_embeddings(docs[i : i + bs], is_query=False), dtype=np.float32)
            out.append(_normalize_rows(vecs))
            print(f"  drafts {min(i + bs, len(docs))}/{len(docs)} ({time.perf_counter() - t0:.1f}s)", flush=True)
        embs = np.vstack(out)
        np.savez_compressed(DRAFTS_EMB_CACHE, ids=np.asarray(ids, dtype=object), embeddings=embs)
        print(f"Saved {DRAFTS_EMB_CACHE} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return ids, docs, metas, embs


def main() -> None:
    judged = [json.loads(ln) for ln in JUDGED_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    j_by_id = {str(r["id"]): r for r in judged}
    f100 = dict(np.load(FEAT_100, allow_pickle=True))
    te_r = f100["split"] == "test"
    tr_r = f100["split"] == "train"
    ca_r = f100["split"] == "cal"

    # Check strict_rule on 250 runbooks (100 base + 150 train-only drafts)!
    rb_250_by_svc: dict[str, list[tuple[str, str]]] = {}
    for p in sorted(Path("data/runbooks").glob("*.md")):
        rb_250_by_svc.setdefault(p.name.split("_", 1)[0], []).append((p.name, p.read_text(encoding="utf-8")))
    for p in sorted(DRAFTS_DIR.glob("*.md")):
        rb_250_by_svc.setdefault(p.name.split("_", 1)[0], []).append((p.name, p.read_text(encoding="utf-8")))

    if FEAT_250.exists():
        print(f"Loading cached 250-runbook features from {FEAT_250}", flush=True)
        f250 = dict(np.load(FEAT_250, allow_pickle=True))
    else:
        store = get_vector_store()
        retriever = RunbookRetriever(store=store)
        raw_col = store.collection.get(include=["embeddings", "documents", "metadatas"])
        base_ids = [str(x) for x in raw_col["ids"]]
        base_docs = [str(x or "") for x in raw_col["documents"]]
        base_metas = [dict(x or {}) for x in raw_col["metadatas"]]
        base_embs = _normalize_rows(np.asarray(raw_col["embeddings"], dtype=np.float32))

        d_ids, d_docs, d_metas, d_embs = _build_or_load_drafts_index(store, j_by_id)
        all_ids = base_ids + d_ids
        all_docs = base_docs + d_docs
        all_metas = base_metas + d_metas
        all_embs = np.vstack([base_embs, d_embs])
        print(f"Combined KB index: {len(all_ids)} chunks (100 base + 150 train-only drafts = 250 runbooks)", flush=True)

        bm25 = BM25Scorer()
        bm25.fit([{"id": i, "document": d, "metadata": m} for i, d, m in zip(all_ids, all_docs, all_metas, strict=True)])
        retriever.bm25 = bm25

        embs_npz = np.load(EMBS_PATH, allow_pickle=True)
        emb_by_id = {str(k): v for k, v in zip(embs_npz["ids"], embs_npz["embeddings"], strict=True)}
        q_embs = _normalize_rows(np.vstack([emb_by_id[str(r["id"])] for r in judged]))
        sim_mat = q_embs @ all_embs.T
        id_to_idx = {cid: idx for idx, cid in enumerate(all_ids)}
        top_k, fetch_k, pool_k = 5, 20, max(5, settings.rerank_top_k)
        reranker = RunbookReranker()

        x12_l, rr_l, t1_l, sr_hit_l, sr_rb_l = [], [], [], [], []
        t0 = time.perf_counter()
        for i, rec in enumerate(judged):
            query = strip_transport_wrappers(str(rec["raw_log"]))
            row_sims = sim_mat[i]
            dense_order = np.argpartition(-row_sims, min(fetch_k, len(row_sims) - 1))[:fetch_k]
            dense_order = dense_order[np.argsort(-row_sims[dense_order])]
            dense_results = [
                {"id": all_ids[int(ci)], "document": all_docs[int(ci)], "metadata": all_metas[int(ci)], "distance": max(0.0, min(2.0, 1.0 - float(row_sims[int(ci)])))}
                for ci in dense_order
            ]
            bm25_results = bm25.score(query)[:fetch_k]
            fused = retriever._fuse_rankings(dense_results, bm25_results)
            best_by_src: dict[str, dict[str, Any]] = {}
            for entry in fused:
                meta = entry["metadata"]
                sf = str(meta.get("source_file") or "")
                dk = sf or entry["id"]
                ex = best_by_src.get(dk)
                if ex is None or entry["rrf_score"] > ex["rrf_score"]:
                    rd = entry["relevance_distance"]
                    if rd is None:
                        ci = id_to_idx.get(entry["id"])
                        rd = round(max(0.0, min(2.0, 1.0 - float(row_sims[ci]))), 4) if ci is not None else 1.0
                    best_by_src[dk] = {
                        "source_file": sf, "title": meta.get("title"),
                        "relevance_distance": rd, "dense_rank": entry["dense_rank"],
                        "bm25_rank": entry["bm25_rank"], "rrf_score": round(entry["rrf_score"], 6),
                        "matched_content": entry["document"],
                    }
            rp = sorted(best_by_src.values(), key=lambda e: e["rrf_score"], reverse=True)[:pool_k]
            svc = str(rec.get("service") or "")
            if _prefers_dense_ranking(query):
                sk = svc.lower().strip()
                rp = sorted(rp, key=lambda e: ((0 if sk in e["source_file"].lower() else 1) if sk else 0, float(e["relevance_distance"] if e.get("relevance_distance") is not None else 2.0), -e["rrf_score"]))
            elif svc.strip():
                sk = svc.lower().strip()
                rp = sorted(rp, key=lambda e: (0 if sk in e["source_file"].lower() else 1, -e["rrf_score"]))
            matches = rp[:top_k]
            top_doc = f"{matches[0].get('title') or ''} {matches[0].get('matched_content') or ''}".strip()[:400] if matches else ""
            rr_sc = 0.0
            if top_doc:
                try:
                    sc = reranker._get_scores(query, [top_doc])
                    if sc:
                        rr_sc = float(sc[0])
                except (ImportError, OSError, RuntimeError, ValueError):
                    pass
            sig = extract_retrieval_signals(query, matches, detected_service=svc, rerank_score=rr_sc)
            x12_l.append(sig.as_list_v4_no_exemplar())
            rr_l.append(rr_sc)
            t1_l.append(Path(str(matches[0].get("source_file", ""))).name if matches else "")
            s_ok, s_rb = _check_strict_against_catalog(str(rec["raw_log"]), svc, rb_250_by_svc)
            sr_hit_l.append(1 if s_ok else 0)
            sr_rb_l.append(s_rb)
            if (i + 1) % 300 == 0 or i + 1 == len(judged):
                print(f"  250-rb vectorized {i + 1}/{len(judged)} ({time.perf_counter() - t0:.1f}s)", flush=True)

        f250 = {
            **f100,
            "x12": np.asarray(x12_l, dtype=np.float32),
            "rerank": np.asarray(rr_l, dtype=np.float32),
            "top1_source": np.asarray(t1_l, dtype=object),
            "strict_hit": np.asarray(sr_hit_l, dtype=int),
            "strict_rb": np.asarray(sr_rb_l, dtype=object),
        }
        np.savez_compressed(FEAT_250, **f250)
        print(f"Saved {FEAT_250} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Compare 100 vs 250 runbooks strictly on the SAME frozen real_test_v2 (n=240)!
    # Note: for ground-truth EXACT_MATCH against the 100 original runbooks, hitting a NEW draft
    # on a test case originally judged UNCOVERED cannot be credited as TP (conservative!),
    # while hitting a wrong/OOD case counts as FP!
    sr_100 = _score_real_slices(f100["strict_hit"] == 1, None, f100, te_r, pred_source_arr=f100["strict_rb"])
    sr_250 = _score_real_slices(f250["strict_hit"] == 1, None, f250, te_r, pred_source_arr=f250["strict_rb"])

    # Also measure raw strict_hit counts on UNCOVERED (n=94) and OOD (n=108) — shows blind/collision explosion!
    def _unc_ood(rf_d: dict[str, np.ndarray], fm: np.ndarray) -> dict[str, Any]:
        vm = rf_d["verdict"][te_r]
        f = fm[te_r]
        return {
            "exact_hits_of_18": int(np.sum(f & (vm == "EXACT_MATCH"))),
            "uncovered_fast_of_94": int(np.sum(f & (vm == "UNCOVERED"))),
            "ood_fast_of_108": int(np.sum(f & (vm == "OOD"))),
            "total_fast": int(np.sum(f)),
        }

    # Train & test v5_no_ex_lr and v5_mlp_rerank on 250-runbook features using exact same protocol!
    q_pool = dict(np.load(QWEN_CACHE / "pool.npz", allow_pickle=True))
    q_dev = dict(np.load(QWEN_CACHE / "dev_exp.npz", allow_pickle=True))
    q_so_cal = dict(np.load(QWEN_CACHE / "so_cal.npz", allow_pickle=True))

    y_250 = np.array(
        [1 if (str(f250["verdict"][i]) == "EXACT_MATCH" and bool(f250["gt_source"][i]) and str(f250["top1_source"][i]) == str(f250["gt_source"][i])) else 0 for i in range(len(f250["verdict"]))],
        dtype=int,
    )
    tr_x12 = np.vstack([q_pool["x12"], q_dev["x12"], f250["x12"][tr_r]])
    tr_rr = np.concatenate([q_pool["rerank"], q_dev["rerank"], f250["rerank"][tr_r]])
    tr_y = np.concatenate([q_pool["y"], q_dev["y"], y_250[tr_r]])
    tr_w = np.concatenate([np.ones(len(q_pool["y"]), dtype=np.float32), np.ones(len(q_dev["y"]), dtype=np.float32), np.full(int(tr_r.sum()), 3.0, dtype=np.float32)])
    tr_emb = np.vstack([q_pool["emb"], q_dev["emb"], f250["emb"][tr_r]])
    tr_svc = np.concatenate([q_pool["service"], q_dev["service"], f250["service"][tr_r]])
    tr_top1 = np.concatenate([q_pool["top1_source"], q_dev["top1_source"], f250["top1_source"][tr_r]])
    tr_bs = np.concatenate([q_pool["top1_source"], q_dev["gt_source"], f250["gt_source"][tr_r]])
    tr_grp = np.concatenate([q_pool["group"], q_dev["group"], f250["id"][tr_r]])
    tr_cls = np.concatenate([q_pool["cluster"], q_dev["cluster"], f250["id"][tr_r]])

    cal_x12 = np.vstack([f250["x12"][ca_r], q_so_cal["x12"]])
    cal_rr = np.concatenate([f250["rerank"][ca_r], q_so_cal["rerank"]])
    cal_y = np.concatenate([y_250[ca_r], q_so_cal["y"]])
    cal_emb = np.vstack([f250["emb"][ca_r], q_so_cal["emb"]])
    cal_svc = np.concatenate([f250["service"][ca_r], q_so_cal["service"]])
    cal_top1 = np.concatenate([f250["top1_source"][ca_r], q_so_cal["top1_source"]])

    tr_ex = _compute_exemplar_features(tr_emb, tr_svc, tr_top1, tr_emb, tr_y, tr_svc, tr_bs, q_cluster=tr_cls, bank_cluster=tr_cls, exclude_exact_self=True)
    cal_ex = _compute_exemplar_features(cal_emb, cal_svc, cal_top1, tr_emb, tr_y, tr_svc, tr_bs)
    te_ex = _compute_exemplar_features(f250["emb"], f250["service"], f250["top1_source"], tr_emb, tr_y, tr_svc, tr_bs)

    res_out: dict[str, Any] = {
        "strict_rule_100": sr_100,
        "strict_rule_250": sr_250,
        "strict_rule_100_breakdown": _unc_ood(f100, f100["strict_hit"] == 1),
        "strict_rule_250_breakdown": _unc_ood(f250, f250["strict_hit"] == 1),
        "v5_250": {},
    }

    print("\n=== 100 -> 250 RUNBOOK SCALE TEST (real_test_v2, n=240, 150 train-only drafts) ===")
    print(f"strict_rule (100 rb): TP={sr_100['tp']}/18 FP={sr_100['fp']} Prec={sr_100['precision']:.2f} FPR={sr_100['fpr']:.3f} | UNC={sr_100['slice_C_uncovered']['fp']}/94 OOD={sr_100['slice_D_ood']['fp']}/108")
    print(f"strict_rule (250 rb): TP={sr_250['tp']}/18 FP={sr_250['fp']} Prec={sr_250['precision']:.2f} FPR={sr_250['fpr']:.3f} | UNC={sr_250['slice_C_uncovered']['fp']}/94 OOD={sr_250['slice_D_ood']['fp']}/108")
    print(f"  (note: strict_rule total raw hits on 100->250: {res_out['strict_rule_100_breakdown']['total_fast']} -> {res_out['strict_rule_250_breakdown']['total_fast']})")

    for name, fmode, mtype, fdim, alphas in (
        ("v5_no_ex_lr_250", "v4_no_exemplar", "linear", V4_NO_EXEMPLAR_FEATURE_COUNT, (0.1, 1.0, 10.0)),
        ("v5_mlp_rerank_250", "v4_rerank", "mlp", V4_RERANK_FEATURE_COUNT, (0.3, 1.0, 3.0)),
    ):
        x_tr = _apply_exemplar_dropout(_assemble_features(tr_x12, tr_ex, tr_rr, fmode), tr_y, 0.40, seed=42)
        x_cal = _assemble_features(cal_x12, cal_ex, cal_rr, fmode)
        x_te = _assemble_features(f250["x12"], te_ex, f250["rerank"], fmode)
        ba, _, pa, pb = _select_alpha_oof(x_tr, tr_y, tr_w, tr_grp, mtype, alphas)
        sc, clf = _fit_raw_model(x_tr, tr_y, tr_w, mtype, ba)
        cal_p = _apply_platt(_raw_logits(sc, clf, x_cal, mtype), pa, pb)
        res_out["v5_250"][name] = {}
        for mfpr in (0.01, 0.02):
            th, tl, u95 = select_conformal_thresholds(cal_p, cal_y, service_mismatch=x_cal[:, 8], max_cal_fpr=mfpr)
            art = _build_artifact(f"{name}@{mfpr}", mtype, fdim, sc, clf, pa, pb, th, tl, u95, {})
            rr = _eval_artifact_on_real(art, x_te, f250, te_r)
            res_out["v5_250"][name][f"{mfpr:.2f}"] = {"tau_hi": th, "tau_lo": tl, **rr}
            print(f"{name}@{mfpr:.2f} (tau={th:.2f}): TP={rr['tp']}/18 FP={rr['fp']} Prec={rr['precision']:.2f} FPR={rr['fpr']:.3f} PR={rr.get('pr_auc',0):.3f} | SlB={rr['slice_B_strict_miss']['tp']}/{rr['slice_B_strict_miss']['n_exact']} | UNC={rr['slice_C_uncovered']['fp']}/94 OOD={rr['slice_D_ood']['fp']}/108")

    # Quick count of blind audit file for Step 5 reporting.
    OUT_PATH.write_text(json.dumps(res_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
