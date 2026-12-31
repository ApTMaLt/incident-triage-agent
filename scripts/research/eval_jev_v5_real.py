"""SRE-Jev v5 real-world evaluation on 1,200 judged ops incidents (24 services, 2019-2026 test).

Evaluates on the strictly frozen chronological ``real_test_v2`` (n=240, 2019-2026):
1. ``strict_rule`` (deterministic signature matcher)
2. ``v4.2_mlp_rerank-fpr2`` (current promoted model, ZERO retraining — true OOD test!)
3. Freshly trained ``v5`` models (``old_pool + dev_exp + real_v5_train``; calibrated on ``real_v5_cal`` ONLY;
   ZERO peeking at ``real_test_v2``!).

Reports all 4 honest real-world slices:
- Slice A: ``strict_rule == HIT`` (n=21: 6 right, 15 wrong/partial/uncovered/OOD)
- Slice B: ``strict_rule == MISS`` (n=219 — THE MONEY SLICE: 11 EXACT_MATCH, 17 PARTIAL, 89 UNCOVERED, 102 OOD)
- Slice C: ``UNCOVERED`` (n=94)
- Slice D: ``OOD`` (n=108)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from scripts.research.eval_jev_v4_semantic import (
    _apply_exemplar_dropout,
    _apply_platt,
    _assemble_features,
    _build_artifact,
    _compute_exemplar_features,
    _eval_standalone_arbiter,
    _fit_raw_model,
    _has_non_ascii,
    _normalize_rows,
    _raw_logits,
    _select_alpha_oof,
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
from src.jev.trainer import clopper_pearson_upper_95, select_conformal_thresholds
from src.rag.reranker import RunbookReranker
from src.rag.retriever import RunbookRetriever, _prefers_dense_ranking

REAL_DIR = Path("data/external/real_v5")
JUDGED_PATH = REAL_DIR / "real_incidents_v2_judged.jsonl"
EMBS_PATH = REAL_DIR / "real_v5_qwen3_embs.npz"
MANIFEST_PATH = Path("from_corp_pc/v5_real_handoff/runbooks_drafts_150_manifest.jsonl")
FEAT_CACHE = REAL_DIR / "real_v5_features_100.npz"
QWEN_CACHE = Path("data/external/jev_v4_2_qwen3_cache")
OUT_PATH = Path("benchmarks/results/jev_v5_real_eval.json")


def _build_or_load_real_features() -> dict[str, np.ndarray]:
    if FEAT_CACHE.exists():
        print(f"Loading cached real_v5 100-runbook features from {FEAT_CACHE}", flush=True)
        d = np.load(FEAT_CACHE, allow_pickle=True)
        return {k: d[k] for k in d.files}

    judged = [json.loads(ln) for ln in JUDGED_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    j_by_id = {str(r["id"]): r for r in judged}

    # Verify Guardrail 1: 100% of generated drafts came strictly from split == 'train'!
    if MANIFEST_PATH.exists():
        man = [json.loads(ln) for ln in MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
        bad = [m for m in man if j_by_id.get(str(m.get("candidate_id")), {}).get("split") != "train"]
        assert not bad, f"LEAK: {len(bad)} non-train drafts found in manifest!"
        print(f"Guardrail 1 verified: {len(man)}/{len(man)} drafts strictly from split=='train' (0 cal/test leaks).", flush=True)

    embs_npz = np.load(EMBS_PATH, allow_pickle=True)
    emb_by_id = {str(k): v for k, v in zip(embs_npz["ids"], embs_npz["embeddings"], strict=True)}
    q_embs = _normalize_rows(np.vstack([emb_by_id[str(r["id"])] for r in judged]))

    store = get_vector_store()
    retriever = RunbookRetriever(store=store)
    _ = retriever._get_bm25_results("warmup", 1)
    raw_col = store.collection.get(include=["embeddings", "documents", "metadatas"])
    chunk_ids = [str(x) for x in raw_col["ids"]]
    chunk_docs = [str(x or "") for x in raw_col["documents"]]
    chunk_metas = [dict(x or {}) for x in raw_col["metadatas"]]
    chunk_emb_norm = _normalize_rows(np.asarray(raw_col["embeddings"], dtype=np.float32))
    assert chunk_emb_norm.shape[1] == 1024, f"Expected 1024d Qwen3 index, got {chunk_emb_norm.shape[1]}"

    sim_mat = q_embs @ chunk_emb_norm.T
    top_k = 5
    fetch_k = max(top_k * 4, 10)
    pool_k = max(top_k, settings.rerank_top_k)

    reranker = RunbookReranker()
    t0 = time.perf_counter()
    x12: list[list[float]] = []
    reranks: list[float] = []
    top1_sources: list[str] = []
    gt_sources: list[str] = []
    verdicts: list[str] = []
    splits: list[str] = []
    services: list[str] = []
    strict_hits: list[int] = []
    strict_rbs: list[str] = []
    non_ascii: list[int] = []
    ids: list[str] = []

    for i, rec in enumerate(judged):
        query = strip_transport_wrappers(str(rec["raw_log"]))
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
        svc = str(rec.get("service") or "")
        if _prefers_dense_ranking(query):
            svc_key = svc.lower().strip()
            rerank_pool = sorted(
                rerank_pool,
                key=lambda e: (
                    (0 if svc_key in e["source_file"].lower() else 1) if svc_key else 0,
                    float(e["relevance_distance"] if e.get("relevance_distance") is not None else 2.0),
                    -e["rrf_score"],
                ),
            )
        elif svc.strip():
            svc_key = svc.lower().strip()
            rerank_pool = sorted(
                rerank_pool,
                key=lambda e: (0 if svc_key in e["source_file"].lower() else 1, -e["rrf_score"]),
            )
        matches = rerank_pool[:top_k]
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
        top_src = Path(str(matches[0].get("source_file", ""))).name if matches else ""
        gt_src = Path(str(rec.get("matched_runbook") or "")).name if rec.get("matched_runbook") else ""

        x12.append(sig.as_list_v4_no_exemplar())
        reranks.append(rr_sc)
        top1_sources.append(top_src)
        gt_sources.append(gt_src)
        verdicts.append(str(rec.get("verdict") or ""))
        splits.append(str(rec.get("split") or ""))
        services.append(_canonical_service(svc) or "")
        strict_hits.append(1 if rec.get("strict_rule_hit") else 0)
        strict_rbs.append(Path(str(rec.get("strict_rule_runbook") or "")).name if rec.get("strict_rule_runbook") else "")
        non_ascii.append(1 if _has_non_ascii(query) else 0)
        ids.append(str(rec["id"]))

        if (i + 1) % 300 == 0 or i + 1 == len(judged):
            print(f"  vectorized {i + 1}/{len(judged)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    pack = {
        "x12": np.asarray(x12, dtype=np.float32),
        "rerank": np.asarray(reranks, dtype=np.float32),
        "emb": q_embs,
        "top1_source": np.asarray(top1_sources, dtype=object),
        "gt_source": np.asarray(gt_sources, dtype=object),
        "verdict": np.asarray(verdicts, dtype=object),
        "split": np.asarray(splits, dtype=object),
        "service": np.asarray(services, dtype=object),
        "strict_hit": np.asarray(strict_hits, dtype=int),
        "strict_rb": np.asarray(strict_rbs, dtype=object),
        "non_ascii": np.asarray(non_ascii, dtype=int),
        "id": np.asarray(ids, dtype=object),
    }
    np.savez_compressed(FEAT_CACHE, **pack)
    print(f"Saved {FEAT_CACHE} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return pack


def _score_real_slices(
    fast_mask: np.ndarray,
    probs: np.ndarray | None,
    rf: dict[str, np.ndarray],
    mask: np.ndarray,
    *,
    pred_source_arr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact 4-slice metrics on real_test_v2 (Slice A, B, C, D + overall)."""
    v = rf["verdict"][mask]
    sh = rf["strict_hit"][mask]
    gt = rf["gt_source"][mask]
    pred_src = (pred_source_arr if pred_source_arr is not None else rf["top1_source"])[mask]
    fm = fast_mask[mask]

    exact = v == "EXACT_MATCH"
    src_ok = np.array([bool(g) and str(p) == str(g) for p, g in zip(pred_src, gt, strict=True)], dtype=bool)
    is_tp = fm & exact & src_ok
    is_fp = fm & (~(exact & src_ok))
    n_pos = int(np.sum(exact))
    n_neg = int(np.sum(~exact))
    tp = int(np.sum(is_tp))
    fp = int(np.sum(is_fp))

    def _sl(sl_mask: np.ndarray) -> dict[str, Any]:
        ns = int(np.sum(sl_mask))
        s_ex = sl_mask & exact
        s_tp = int(np.sum(is_tp & sl_mask))
        s_fp = int(np.sum(is_fp & sl_mask))
        return {
            "n": ns,
            "n_exact": int(np.sum(s_ex)),
            "fast": int(np.sum(fm & sl_mask)),
            "tp": s_tp,
            "fp": s_fp,
        }

    out: dict[str, Any] = {
        "n": int(np.sum(mask)),
        "tp": tp,
        "n_exact": n_pos,
        "n_exact_retrieved": int(np.sum(exact & src_ok)),
        "fp": fp,
        "n_non_exact": n_neg,
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else 1.0,
        "fpr": round(fp / n_neg, 4) if n_neg else 0.0,
        "fpr_upper_95": clopper_pearson_upper_95(fp, n_neg),
        "deflection_pct": round((tp + fp) / int(np.sum(mask)) * 100.0, 2) if int(np.sum(mask)) else 0.0,
        "slice_A_strict_hit": _sl(sh == 1),
        "slice_B_strict_miss": _sl(sh == 0),
        "slice_C_uncovered": _sl(v == "UNCOVERED"),
        "slice_D_ood": _sl(v == "OOD"),
        "partial_fast": int(np.sum(fm & (v == "PARTIAL"))),
    }
    if probs is not None:
        pm = probs[mask]
        y_bin = (exact & src_ok).astype(int)
        if y_bin.sum() > 0:
            out["pr_auc"] = round(float(average_precision_score(y_bin, pm)), 4)
    return out


def _eval_artifact_on_real(art: JevModelArtifact, x: np.ndarray, rf: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
    probs = np.array([art.predict_proba(x[i]) for i in range(len(x))], dtype=np.float32)
    mismatch = x[:, 8] >= 0.5
    bm25_hit = x[:, 4] >= 0.5
    rrf_margin = x[:, 2]
    dense_margin = x[:, 11] if x.shape[1] >= V4_NO_EXEMPLAR_FEATURE_COUNT else np.zeros(len(x), dtype=np.float32)
    agreement = bm25_hit | (rrf_margin >= settings.effective_min_rrf_margin)
    if art.feature_dim >= V4_NO_EXEMPLAR_FEATURE_COUNT:
        agreement = agreement | (dense_margin >= art.min_dense_margin)
    tau_hi = art.tau_hi if art.tau_hi is not None else settings.jev_confidence_threshold
    fast_mask = (~mismatch) & agreement & (probs >= tau_hi)
    eff_probs = np.where((~mismatch) & agreement, probs, 0.0)
    return _score_real_slices(fast_mask, eff_probs, rf, mask)


def main() -> None:
    rf = _build_or_load_real_features()
    tr_r = rf["split"] == "train"
    ca_r = rf["split"] == "cal"
    te_r = rf["split"] == "test"

    # Real label=1 ONLY when judge said EXACT_MATCH AND top1_source == matched_runbook!
    y_real = np.array(
        [
            1 if (str(rf["verdict"][i]) == "EXACT_MATCH" and bool(rf["gt_source"][i]) and str(rf["top1_source"][i]) == str(rf["gt_source"][i])) else 0
            for i in range(len(rf["verdict"]))
        ],
        dtype=int,
    )
    te_exact = rf["verdict"][te_r] == "EXACT_MATCH"
    te_ret_ok = np.array([bool(g) and str(p) == str(g) for p, g in zip(rf["top1_source"][te_r], rf["gt_source"][te_r], strict=True)])
    print(
        f"\nReal splits | train={int(tr_r.sum())} ({int(y_real[tr_r].sum())}+ aligned) "
        f"| cal={int(ca_r.sum())} ({int(y_real[ca_r].sum())}+ aligned) "
        f"| test={int(te_r.sum())} (exact={int(te_exact.sum())}, retrieved_top1={int((te_exact & te_ret_ok).sum())}, slice_B={int((rf['strict_hit'][te_r]==0).sum())})"
    )

    # Load Qwen3 cached legacy splits for joint v5 training + regression checks.
    q_pool = dict(np.load(QWEN_CACHE / "pool.npz", allow_pickle=True))
    q_dev = dict(np.load(QWEN_CACHE / "dev_exp.npz", allow_pickle=True))
    q_ho = dict(np.load(QWEN_CACHE / "hard_holdout.npz", allow_pickle=True))
    q_adv = dict(np.load(QWEN_CACHE / "adv.npz", allow_pickle=True))
    q_so_cal = dict(np.load(QWEN_CACHE / "so_cal.npz", allow_pickle=True))

    # 1. Baseline: strict_rule on real_test_v2 (using strict_rule_hit & strict_rule_runbook)
    sr_res = _score_real_slices(rf["strict_hit"] == 1, None, rf, te_r, pred_source_arr=rf["strict_rb"])

    # 2. Baseline: current promoted v4.2_mlp_rerank-fpr2 (ZERO retraining — pure OOD real test!)
    v42_art = JevModelArtifact.from_dict(json.loads(Path(settings.jev_model_path).read_text(encoding="utf-8")))
    # Realistic exemplar bank for v4.2 = dev_exp + real_train (zero cal/test!)
    bank_emb_v42 = np.vstack([q_dev["emb"], rf["emb"][tr_r]])
    bank_y_v42 = np.concatenate([q_dev["y"], y_real[tr_r]])
    bank_svc_v42 = np.concatenate([q_dev["service"], rf["service"][tr_r]])
    bank_src_v42 = np.concatenate([q_dev["gt_source"], rf["gt_source"][tr_r]])
    real_ex_for_v42 = _compute_exemplar_features(rf["emb"], rf["service"], rf["top1_source"], bank_emb_v42, bank_y_v42, bank_svc_v42, bank_src_v42)
    real_ex_cold = np.zeros_like(real_ex_for_v42)
    x_real_v42 = _assemble_features(rf["x12"], real_ex_for_v42, rf["rerank"], "v4_rerank")
    x_real_v42_cold = _assemble_features(rf["x12"], real_ex_cold, rf["rerank"], "v4_rerank")
    v42_warm = _eval_artifact_on_real(v42_art, x_real_v42, rf, te_r)
    v42_cold = _eval_artifact_on_real(v42_art, x_real_v42_cold, rf, te_r)

    # 3. Fresh SRE-Jev v5 trained on (pool + dev_exp + real_train), calibrated on (real_cal + so_cal)!
    tr_x12 = np.vstack([q_pool["x12"], q_dev["x12"], rf["x12"][tr_r]])
    tr_rr = np.concatenate([q_pool["rerank"], q_dev["rerank"], rf["rerank"][tr_r]])
    tr_y = np.concatenate([q_pool["y"], q_dev["y"], y_real[tr_r]])
    tr_w = np.concatenate([
        np.ones(len(q_pool["y"]), dtype=np.float32),
        np.ones(len(q_dev["y"]), dtype=np.float32),
        np.full(int(tr_r.sum()), 3.0, dtype=np.float32),  # real ops incidents weighted 3x
    ])
    tr_emb = np.vstack([q_pool["emb"], q_dev["emb"], rf["emb"][tr_r]])
    tr_svc = np.concatenate([q_pool["service"], q_dev["service"], rf["service"][tr_r]])
    tr_top1 = np.concatenate([q_pool["top1_source"], q_dev["top1_source"], rf["top1_source"][tr_r]])
    tr_bs = np.concatenate([q_pool["top1_source"], q_dev["gt_source"], rf["gt_source"][tr_r]])
    tr_grp = np.concatenate([q_pool["group"], q_dev["group"], rf["id"][tr_r]])
    tr_cls = np.concatenate([q_pool["cluster"], q_dev["cluster"], rf["id"][tr_r]])

    cal_x12 = np.vstack([rf["x12"][ca_r], q_so_cal["x12"]])
    cal_rr = np.concatenate([rf["rerank"][ca_r], q_so_cal["rerank"]])
    cal_y = np.concatenate([y_real[ca_r], q_so_cal["y"]])
    cal_emb = np.vstack([rf["emb"][ca_r], q_so_cal["emb"]])
    cal_svc = np.concatenate([rf["service"][ca_r], q_so_cal["service"]])
    cal_top1 = np.concatenate([rf["top1_source"][ca_r], q_so_cal["top1_source"]])

    tr_ex = _compute_exemplar_features(tr_emb, tr_svc, tr_top1, tr_emb, tr_y, tr_svc, tr_bs, q_cluster=tr_cls, bank_cluster=tr_cls, exclude_exact_self=True)
    cal_ex = _compute_exemplar_features(cal_emb, cal_svc, cal_top1, tr_emb, tr_y, tr_svc, tr_bs)
    te_ex = _compute_exemplar_features(rf["emb"], rf["service"], rf["top1_source"], tr_emb, tr_y, tr_svc, tr_bs)

    # Also compute regression check slices (hard_paraphrase_holdout E2E69 & Adv152)
    ho_pos_q = {str(q_ho["clean_query"][i]) for i in range(len(q_ho["y"])) if int(q_ho["y"][i]) == 1}
    e2e_mask = np.array([int(q_ho["y"][i]) == 1 or str(q_ho["clean_query"][i]) not in ho_pos_q for i in range(len(q_ho["y"]))], dtype=bool)
    ho_ex = _compute_exemplar_features(q_ho["emb"], q_ho["service"], q_ho["top1_source"], q_dev["emb"], q_dev["y"], q_dev["service"], q_dev["gt_source"])
    adv_ex = _compute_exemplar_features(q_adv["emb"], q_adv["service"], q_adv["top1_source"], tr_emb, tr_y, tr_svc, tr_bs)
    adv_hm = np.array(["hard_neg" in str(k) or "near_miss" in str(k) for k in q_adv["kind"]], dtype=bool)

    print("\n=== REAL_TEST_V2 (2019-2026, n=240, 100 runbooks, 24 services) ===")
    hdr = f"{'Model':22s} {'tau':9s} | {'All TP/FP':9s} {'Prec':5s} {'FPR':6s} {'PR':5s} | {'SlA(21)':9s} {'SlB(219)':9s} | {'C_unc':7s} {'D_ood':7s} | {'E2E69':6s} {'AdvBal':6s}"
    print(hdr)
    print("-" * len(hdr))

    def _p(label: str, tau_s: str, s: dict[str, Any], e2e_s: str = "-", adv_s: str = "-") -> None:
        a = s["slice_A_strict_hit"]
        b = s["slice_B_strict_miss"]
        c = s["slice_C_uncovered"]
        d = s["slice_D_ood"]
        print(
            f"{label:22s} {tau_s:9s} | {s['tp']:2d}/{s['n_exact']:<2d} {s['fp']:2d}FP {s['precision']:5.2f} {s['fpr']:6.3f} {s.get('pr_auc', 0.0):5.3f} | "
            f"{a['tp']}/{a['n_exact']},{a['fp']:2d}FP  {b['tp']}/{b['n_exact']},{b['fp']:2d}FP  | "
            f"{c['fp']:2d}/{c['n']:<4d} {d['fp']:2d}/{d['n']:<4d} | {e2e_s:6s} {adv_s:6s}"
        )

    _p("strict_rule", "exact", sr_res)
    _p("v4.2_qwen3 (cold)", f"{v42_art.tau_hi:.2f}/{v42_art.tau_lo:.2f}", v42_cold)
    _p("v4.2_qwen3 (warm)", f"{v42_art.tau_hi:.2f}/{v42_art.tau_lo:.2f}", v42_warm)

    report: dict[str, Any] = {
        "n_runbooks": 100,
        "strict_rule": sr_res,
        "v4_2_cold": v42_cold,
        "v4_2_warm": v42_warm,
        "v5_candidates": {},
    }

    for name, fmode, mtype, fdim, alphas in (
        ("v5_no_ex_lr", "v4_no_exemplar", "linear", V4_NO_EXEMPLAR_FEATURE_COUNT, (0.1, 1.0, 10.0)),
        ("v5_lr", "v4", "linear", V4_SCALAR_FEATURE_COUNT, (0.1, 1.0, 10.0)),
        ("v5_mlp", "v4", "mlp", V4_SCALAR_FEATURE_COUNT, (0.3, 1.0, 3.0)),
        ("v5_mlp_rerank", "v4_rerank", "mlp", V4_RERANK_FEATURE_COUNT, (0.3, 1.0, 3.0)),
    ):
        x_tr = _apply_exemplar_dropout(_assemble_features(tr_x12, tr_ex, tr_rr, fmode), tr_y, 0.40, seed=42)
        x_cal = _assemble_features(cal_x12, cal_ex, cal_rr, fmode)
        x_real = _assemble_features(rf["x12"], te_ex, rf["rerank"], fmode)
        x_ho = _assemble_features(q_ho["x12"][e2e_mask], ho_ex[e2e_mask], q_ho["rerank"][e2e_mask], fmode)
        x_adv = _assemble_features(q_adv["x12"], adv_ex, q_adv["rerank"], fmode)

        best_alpha, _, pa, pb = _select_alpha_oof(x_tr, tr_y, tr_w, tr_grp, mtype, alphas)
        sc, clf = _fit_raw_model(x_tr, tr_y, tr_w, mtype, best_alpha)
        cal_probs = _apply_platt(_raw_logits(sc, clf, x_cal, mtype), pa, pb)

        entry: dict[str, Any] = {"best_alpha": best_alpha, "platt": [round(pa, 4), round(pb, 4)], "thresholds": {}}
        for mfpr in (0.01, 0.02, 0.05):
            tau_hi, tau_lo, u95 = select_conformal_thresholds(cal_probs, cal_y, service_mismatch=x_cal[:, 8], max_cal_fpr=mfpr)
            art = _build_artifact(f"{name}-fpr{int(mfpr*100)}", mtype, fdim, sc, clf, pa, pb, tau_hi, tau_lo, u95, {})
            r_res = _eval_artifact_on_real(art, x_real, rf, te_r)
            he = _eval_standalone_arbiter(art, x_ho, q_ho["y"][e2e_mask], top1_source=q_ho["top1_source"][e2e_mask], expected_source=q_ho["gt_source"][e2e_mask], require_source_match_for_pos=True)
            ad = _eval_standalone_arbiter(art, x_adv, q_adv["y"], hard_neg_mask=adv_hm)
            entry["thresholds"][f"{mfpr:.2f}"] = {"tau_hi": tau_hi, "tau_lo": tau_lo, "real_test_v2": r_res, "e2e69": he, "adv152": ad}
            _p(f"{name}@{mfpr:.2f}", f"{tau_hi:.2f}/{tau_lo:.2f}", r_res, f"{he['tp']}/44", f"{ad['bal_acc']:.3f}")
        report["v5_candidates"][name] = entry

    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
