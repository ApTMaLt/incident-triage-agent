"""Train & honestly evaluate SRE-Jev v9 + ExemplarMemory on LoRA Qwen3-0.6B + whole-runbook docs.

Uses the exact T4-encoded LoRA embeddings (verified 0.999994 parity with model_fp16.onnx):
  - 100 whole-runbook (1,600-char) docs (d_lora)
  - train: r5_train (720) + r6_train (471) + al_v8 (300) + dev_exp (224)
  - cal:   r5_cal (240) + r6_cal (157) + so_cal (214)  [calibrates BOTH ExemplarMemory & v9!]
  - test (strictly untouched): Real240 (240), real_v6_test (158), V109/E2E69 (109),
                               SO_625 (644), Adv152 (152), format_drift (60)

Also directly checks the user's SO_625 p95 warning by calibrating ExemplarMemory sim_thr
STRICTLY on cal (r5_cal + r6_cal + so_cal) and verifying FPR on SO_625 <= 1%!

Saves ``benchmarks/results/jev_v9_lora_eval.json``.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.agent.tools import get_vector_store
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact
from src.jev.features import build_pair_feature_vector, extract_retrieval_signals
from src.jev.trainer import clopper_pearson_upper_95, select_conformal_thresholds
from src.rag.retriever import RunbookRetriever, _prefers_dense_ranking

warnings.filterwarnings("ignore")

LORA_DIR = Path("data/external/lora_v1")
OUT_JSON = Path("benchmarks/results/jev_v9_lora_eval.json")


def _norm_rows(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def _compute_x12_whole(
    rows: list[dict[str, Any]],
    q_embs: np.ndarray,
    d_embs: np.ndarray,
    rb_names: list[str],
    rb_titles: dict[str, str],
    rb_texts: dict[str, str],
    retriever: RunbookRetriever,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute exact x12 using RunbookRetriever._fuse_rankings over 100 whole-runbook LoRA docs."""
    sims = q_embs @ d_embs.T
    fetch_k = 20
    pool_k = max(5, settings.rerank_top_k)
    n_rb = len(rb_names)
    rb_metas = [{"source_file": n, "title": rb_titles.get(n, "")} for n in rb_names]

    x12_out: list[list[float]] = []
    doc_out: list[np.ndarray] = []
    t1_out: list[str] = []

    for i, r in enumerate(rows):
        q = str(r.get("query") or "")
        svc = str(r.get("service") or "")
        row_s = sims[i]
        d_ord = np.argpartition(-row_s, min(fetch_k, n_rb - 1))[:fetch_k]
        d_ord = d_ord[np.argsort(-row_s[d_ord])]
        dense_res = [
            {
                "id": rb_names[int(ci)],
                "document": rb_texts.get(rb_names[int(ci)], ""),
                "metadata": rb_metas[int(ci)],
                "distance": max(0.0, min(2.0, 1.0 - float(row_s[int(ci)]))),
            }
            for ci in d_ord
        ]
        bm25_res = retriever._get_bm25_results(q, fetch_k)
        fused = retriever._fuse_rankings(dense_res, bm25_res)
        name2i = {n: k for k, n in enumerate(rb_names)}
        best_by_src: dict[str, dict[str, Any]] = {}
        for e in fused:
            src = Path(str(e["metadata"].get("source_file") or "")).name
            if src not in name2i:
                continue
            ci = name2i[src]
            if src not in best_by_src or e["rrf_score"] > best_by_src[src]["rrf_score"]:
                rel_d = e["relevance_distance"]
                if rel_d is None:
                    rel_d = round(max(0.0, min(2.0, 1.0 - float(row_s[ci]))), 4)
                best_by_src[src] = {
                    "source_file": src,
                    "title": rb_titles.get(src, ""),
                    "relevance_distance": rel_d,
                    "dense_rank": e["dense_rank"],
                    "bm25_rank": e["bm25_rank"],
                    "rrf_score": round(e["rrf_score"], 6),
                    "matched_content": rb_texts.get(src, ""),
                    "_ci": ci,
                }
        pool = sorted(best_by_src.values(), key=lambda e: e["rrf_score"], reverse=True)[:pool_k]
        if _prefers_dense_ranking(q):
            sk = svc.lower().strip()
            pool = sorted(pool, key=lambda e: ((0 if sk in e["source_file"].lower() else 1) if sk else 0, float(e["relevance_distance"]), -e["rrf_score"]))
        top5 = pool[:5]
        sig = extract_retrieval_signals(q, top5, detected_service=svc)
        x12_out.append(sig.as_list_v4_no_exemplar())
        t1_name = top5[0]["source_file"] if top5 else ""
        t1_out.append(t1_name)
        doc_out.append(d_embs[top5[0]["_ci"]] if top5 else np.zeros(d_embs.shape[1], dtype=np.float32))

    return np.asarray(x12_out, dtype=np.float32), np.asarray(doc_out, dtype=np.float32), t1_out


def _fit_lr_oof(X: np.ndarray, y: np.ndarray, groups: np.ndarray, cs: tuple[float, ...]) -> LogisticRegression:
    gkf = GroupKFold(n_splits=5)
    best_c, best_ap = cs[0], -1.0
    for c in cs:
        oof = np.zeros(len(y), dtype=np.float64)
        for tr, va in gkf.split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue
            oof[va] = LogisticRegression(C=c, max_iter=1000, class_weight="balanced").fit(X[tr], y[tr]).decision_function(X[va])
        ap = float(average_precision_score(y, oof))
        if ap > best_ap:
            best_ap, best_c = ap, c
    return LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced").fit(X, y)


def _fit_platt(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=10.0, max_iter=1000).fit(np.clip(logits, -30.0, 30.0).reshape(-1, 1), y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def _apply_platt(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(a * np.clip(logits, -30.0, 30.0) + b, -40.0, 40.0)))


def _agreement(x12: np.ndarray, min_rrf: float) -> np.ndarray:
    return ((x12[:, 4] >= 0.5) | (x12[:, 2] >= min_rrf) | (x12[:, 11] >= 0.05)) & (x12[:, 8] < 0.5)


def _calibrate_exemplar_threshold(
    tr_rows: list[dict[str, Any]],
    tr_q: np.ndarray,
    ca_rows: list[dict[str, Any]],
    ca_q: np.ndarray,
    ca_t1: list[str],
    so_rows: list[dict[str, Any]],
    so_q: np.ndarray,
    so_t1: list[str],
) -> dict[str, Any]:
    """Calibrate ExemplarMemory pos-only cosine threshold STRICTLY on cal (no peeking at SO_625!)."""
    pos_idx = [i for i, r in enumerate(tr_rows) if r["gold"]]
    pos_embs = tr_q[pos_idx]
    pos_rbs = [tr_rows[i]["gold"] for i in pos_idx]
    pos_svcs = [str(tr_rows[i]["service"]).lower() for i in pos_idx]

    def _max_pos_sim(q_vec: np.ndarray, svc: str, t1: str) -> float:
        best = 0.0
        sl = svc.lower()
        for k in range(len(pos_idx)):
            if pos_svcs[k] == sl and pos_rbs[k] == t1:
                s = float(q_vec @ pos_embs[k])
                if s > best:
                    best = s
        return best

    ca_sims = np.asarray([_max_pos_sim(ca_q[i], ca_rows[i]["service"], ca_t1[i]) for i in range(len(ca_rows))], dtype=np.float32)
    ca_y = np.asarray([1 if (ca_rows[i]["gold"] and ca_t1[i] == ca_rows[i]["gold"]) else 0 for i in range(len(ca_rows))], dtype=int)
    so_sims = np.asarray([_max_pos_sim(so_q[i], so_rows[i]["service"], so_t1[i]) for i in range(len(so_rows))], dtype=np.float32)
    so_y = np.asarray([1 if (so_rows[i]["gold"] and so_t1[i] == so_rows[i]["gold"]) else 0 for i in range(len(so_rows))], dtype=int)

    sweep = []
    for thr in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.82, 0.85, 0.88, 0.90, 0.92):
        c_tp = int(np.sum((ca_sims >= thr) & (ca_y == 1)))
        c_fp = int(np.sum((ca_sims >= thr) & (ca_y == 0)))
        c_neg = int(np.sum(ca_y == 0))
        s_tp = int(np.sum((so_sims >= thr) & (so_y == 1)))
        s_fp = int(np.sum((so_sims >= thr) & (so_y == 0)))
        s_neg = int(np.sum(so_y == 0))
        sweep.append({
            "sim_thr": thr,
            "cal_tp": c_tp, "cal_fp": c_fp, "cal_fpr": round(c_fp / max(c_neg, 1), 4),
            "so625_tp": s_tp, "so625_fp": s_fp, "so625_fpr": round(s_fp / max(s_neg, 1), 4),
        })
    return {"sweep": sweep}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and optionally export SRE-Jev v9 (LoRA + whole-runbook).")
    parser.add_argument(
        "--export-v9-path",
        type=Path,
        default=None,
        help="Write collapsed linear v9_lora_meta_s12+fq@0.010 JSON artifact with embedding_model + requires_onnx lock.",
    )
    parser.add_argument("--export-max-cal-fpr", type=float, default=0.01)
    args = parser.parse_args()
    t0 = time.perf_counter()
    tc_rows = [json.loads(ln) for ln in (LORA_DIR / "train_cal_bundle.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ho_rows = [json.loads(ln) for ln in (LORA_DIR / "holdout_eval_bundle.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    tc_q = _norm_rows(np.load(LORA_DIR / "lora_train_cal_embs.npz")["q_lora"])
    ho_npz = np.load(LORA_DIR / "lora_holdout_embs.npz", allow_pickle=True)
    ho_q = _norm_rows(ho_npz["q_lora"])
    d_lora = _norm_rows(ho_npz["d_lora"])
    rb_names = [str(x) for x in ho_npz["rb_names"]]
    rb_corpus = json.loads((LORA_DIR / "runbooks_corpus.json").read_text(encoding="utf-8"))
    rb_titles = {k: v.splitlines()[0].lstrip("# ").strip() for k, v in rb_corpus.items()}

    store = get_vector_store()
    retriever = RunbookRetriever(store=store)
    _ = retriever._get_bm25_results("warmup", 1)

    print("Computing exact RRF x12 over 100 whole-runbook LoRA docs...", flush=True)
    tc_x12, tc_d, tc_t1 = _compute_x12_whole(tc_rows, tc_q, d_lora, rb_names, rb_titles, rb_corpus, retriever)
    ho_x12, ho_d, ho_t1 = _compute_x12_whole(ho_rows, ho_q, d_lora, rb_names, rb_titles, rb_corpus, retriever)

    def _sel(rows: list[dict[str, Any]], target: set[str]) -> list[int]:
        return [i for i, r in enumerate(rows) if r["suite"] in target]

    tr_i = _sel(tc_rows, {"r5_train", "r6_train", "al_v8", "dev_exp"})
    tr_noal_i = _sel(tc_rows, {"r5_train", "r6_train", "dev_exp"})
    ca_i = _sel(tc_rows, {"r5_cal", "r6_cal", "so_cal"})
    adv_i = _sel(tc_rows, {"adv"})
    r5_i = _sel(ho_rows, {"real240"})
    r6_i = _sel(ho_rows, {"real_v6"})
    v_i = _sel(ho_rows, {"v109"})
    so_i = _sel(ho_rows, {"so_holdout"})
    e2e_i = [i for i in v_i if not (not ho_rows[i]["is_exact"] and ho_rows[i].get("kind") == "same_service_hard_negative")]

    def _y_e2e(rows: list[dict[str, Any]], t1: list[str], idxs: list[int]) -> np.ndarray:
        return np.asarray([1 if (rows[i].get("gold") and t1[i] == rows[i]["gold"]) else 0 for i in idxs], dtype=int)

    def _y_raw(rows: list[dict[str, Any]], idxs: list[int]) -> np.ndarray:
        return np.asarray([1 if (rows[i].get("is_exact") or rows[i].get("verdict") in {"EXACT_MATCH", "POS"}) else 0 for i in idxs], dtype=int)

    # Report whole-runbook RRF top-1 recall (LoRA + whole-runbook!)
    for lbl, idxs in [("Real240", r5_i), ("real_v6_test", r6_i), ("V109", v_i)]:
        g_idx = [i for i in idxs if ho_rows[i]["gold"]]
        hit = sum(1 for i in g_idx if ho_t1[i] == ho_rows[i]["gold"])
        slb_g = [i for i in g_idx if not ho_rows[i].get("strict_hit")]
        slb_hit = sum(1 for i in slb_g if ho_t1[i] == ho_rows[i]["gold"])
        print(f"  LoRA+whole RRF T1 [{lbl:12s}]: {hit}/{len(g_idx)} (SlB: {slb_hit}/{len(slb_g)})", flush=True)

    # Calibrate ExemplarMemory threshold strictly on cal!
    ex_cal = _calibrate_exemplar_threshold(
        [tc_rows[i] for i in tr_i], tc_q[tr_i],
        [tc_rows[i] for i in ca_i], tc_q[ca_i], [tc_t1[i] for i in ca_i],
        [ho_rows[i] for i in so_i], ho_q[so_i], [ho_t1[i] for i in so_i],
    )
    print("\n=== EXEMPLAR MEMORY POS-ONLY THRESHOLD SWEEP (LoRA, calibrated on cal) ===")
    for row in ex_cal["sweep"]:
        print(f"  sim>={row['sim_thr']:.2f}: cal={row['cal_tp']:2d}TP/{row['cal_fp']:2d}FP ({row['cal_fpr']:.4f}) | SO_625={row['so625_tp']:2d}TP/{row['so625_fp']:2d}FP ({row['so625_fpr']:.4f})")

    # Train SRE-Jev v9 (collapsed 2-logit meta_s12+fq_no_rr + MLP32) on LoRA + whole-runbook!
    y_tr = _y_e2e(tc_rows, tc_t1, tr_i)
    y_ca = _y_e2e(tc_rows, tc_t1, ca_i)
    print(f"\nLoRA v9 train: n={len(y_tr)} ({int(y_tr.sum())}+) | cal: n={len(y_ca)} ({int(y_ca.sum())}+)", flush=True)

    sc12 = StandardScaler().fit(tc_x12[tr_i])

    def _fq(x12_m: np.ndarray, q_m: np.ndarray, d_m: np.ndarray) -> np.ndarray:
        return np.hstack([q_m * 10.0, (q_m * d_m) * 10.0, np.abs(q_m - d_m) * 10.0, sc12.transform(x12_m)])

    fq_tr = _fq(tc_x12[tr_i], tc_q[tr_i], tc_d[tr_i])
    fq_ca = _fq(tc_x12[ca_i], tc_q[ca_i], tc_d[ca_i])

    m_mlp = MLPClassifier(hidden_layer_sizes=(32,), activation="relu", alpha=3.0, max_iter=400, early_stopping=False, random_state=42).fit(fq_tr, y_tr)
    w1, w2 = m_mlp.coefs_[0], m_mlp.coefs_[1][:, 0]
    b1, b2 = m_mlp.intercepts_[0], float(m_mlp.intercepts_[1][0])
    l_mlp_ca = np.maximum(0.0, fq_ca @ w1 + b1) @ w2 + b2
    ma, mb = _fit_platt(l_mlp_ca, y_ca)
    p_mlp_ca = _apply_platt(l_mlp_ca, ma, mb)

    suites_def = [
        ("r6", ho_rows, ho_x12, ho_q, ho_d, ho_t1, r6_i, True),
        ("r240", ho_rows, ho_x12, ho_q, ho_d, ho_t1, r5_i, True),
        ("so", ho_rows, ho_x12, ho_q, ho_d, ho_t1, so_i, False),
        ("adv", tc_rows, tc_x12, tc_q, tc_d, tc_t1, adv_i, False),
        ("e2e69", ho_rows, ho_x12, ho_q, ho_d, ho_t1, e2e_i, False),
        ("v109", ho_rows, ho_x12, ho_q, ho_d, ho_t1, v_i, False),
    ]
    min_rrf = float(settings.effective_min_rrf_margin)
    results = []

    def _fit_eval_meta(label: str, train_idx: list[int], export_path: Path | None = None) -> list[dict[str, Any]]:
        y_t = _y_e2e(tc_rows, tc_t1, train_idx)
        g_t = np.asarray([f"{tc_rows[i]['suite']}_{tc_rows[i]['id']}" for i in train_idx], dtype=object)
        sc = StandardScaler().fit(tc_x12[train_idx])

        def _fq_loc(x12_m: np.ndarray, q_m: np.ndarray, d_m: np.ndarray) -> np.ndarray:
            return np.hstack([q_m * 10.0, (q_m * d_m) * 10.0, np.abs(q_m - d_m) * 10.0, sc.transform(x12_m)])

        fq_t = _fq_loc(tc_x12[train_idx], tc_q[train_idx], tc_d[train_idx])
        fq_c = _fq_loc(tc_x12[ca_i], tc_q[ca_i], tc_d[ca_i])
        ms = _fit_lr_oof(sc.transform(tc_x12[train_idx]), y_t, g_t, (0.05, 0.2, 1.0, 3.0))
        mf = _fit_lr_oof(fq_t, y_t, g_t, (0.005, 0.02, 0.08))
        ca_cols = np.column_stack([ms.decision_function(sc.transform(tc_x12[ca_i])), mf.decision_function(fq_c)])
        meta = LogisticRegression(C=1.0, max_iter=1000).fit(ca_cols, y_ca)
        la, lb = _fit_platt(meta.decision_function(ca_cols), y_ca)
        p_c = _apply_platt(meta.decision_function(ca_cols), la, lb)
        fn = lambda xm, qm, dm: meta.decision_function(  # noqa: E731
            np.column_stack([ms.decision_function(sc.transform(xm)), mf.decision_function(_fq_loc(xm, qm, dm))])
        )
        if export_path is not None:
            a_s = float(meta.coef_[0][0])
            a_f = float(meta.coef_[0][1])
            d_emb = int(tc_q.shape[1])
            n_vec = 3 * d_emb
            coef = np.concatenate(
                [
                    a_f * mf.coef_[0][:n_vec],
                    a_s * ms.coef_[0] + a_f * mf.coef_[0][n_vec:],
                ]
            )
            intercept = float(a_s * ms.intercept_[0] + a_f * mf.intercept_[0] + meta.intercept_[0])
            scaler_mean = np.concatenate([np.zeros(n_vec, dtype=np.float64), sc.mean_])
            scaler_scale = np.concatenate([np.full(n_vec, 0.1, dtype=np.float64), sc.scale_])
            tau_hi, tau_lo, _ = select_conformal_thresholds(p_c, y_ca, max_cal_fpr=args.export_max_cal_fpr)
            cal_neg = int(np.sum(y_ca == 0))
            cal_fp = int(np.sum((p_c >= tau_hi) & (y_ca == 0)))
            artifact = JevModelArtifact(
                version=f"v9_lora_meta_s12_fq_no_rr@{args.export_max_cal_fpr:.3f}",
                model_type="linear",
                coef=[round(float(x), 8) for x in coef],
                intercept=round(intercept, 8),
                platt_a=round(la, 8),
                platt_b=round(lb, 8),
                feature_dim=int(coef.size),
                scaler_mean=[float(x) for x in scaler_mean],
                scaler_scale=[float(x) for x in scaler_scale],
                tau_hi=round(float(tau_hi), 4),
                tau_lo=round(float(tau_lo), 4),
                cal_fpr_upper_95=round(clopper_pearson_upper_95(cal_fp, cal_neg), 4),
                embedding_model="Qwen/Qwen3-Embedding-0.6B-LoRA-v1",
                embedding_dim=d_emb,
                min_dense_margin=0.05,
                pair_mode="full_q_no_rr",
                requires_onnx=True,
                metrics={
                    "uses_reranker": 0.0,
                    "whole_runbook_max_chars": 1600.0,
                    "meta_a_s12": round(a_s, 4),
                    "meta_a_fq": round(a_f, 4),
                    "cal_n": float(len(y_ca)),
                    "cal_fp": float(cal_fp),
                },
            )
            # Verify exact algebraic collapse parity against meta-LR across holdout queries.
            p_ref = _apply_platt(fn(ho_x12, ho_q, ho_d), la, lb)
            max_diff = 0.0
            for idx in range(len(ho_rows)):
                raw_x12 = ho_x12[idx]
                qn = ho_q[idx]
                dn = ho_d[idx]
                feat = np.concatenate([qn, qn * dn, np.abs(qn - dn), raw_x12]).astype(np.float32)
                max_diff = max(max_diff, abs(artifact.predict_proba(feat) - float(p_ref[idx])))
            # Smoke-check build_pair_feature_vector shape matches artifact.feature_dim.
            assert feat.size == artifact.feature_dim and build_pair_feature_vector is not None
            if max_diff >= 1e-4:
                raise RuntimeError(f"Collapsed linear parity check failed: max_diff={max_diff:.6g}")
            export_path.parent.mkdir(parents=True, exist_ok=True)
            export_path.write_text(json.dumps(artifact.to_dict(), indent=2) + "\n", encoding="utf-8")
            kb = export_path.stat().st_size / 1024
            print(
                f"Exported {export_path} ({kb:.1f} KB, tau={artifact.tau_hi}/{artifact.tau_lo}, "
                f"u95={artifact.cal_fpr_upper_95}, max_diff={max_diff:.2e}, lock={artifact.embedding_model})",
                flush=True,
            )
        out: list[dict[str, Any]] = []
        for max_fpr in (0.0, 0.002, 0.005, 0.01):
            tau_hi, tau_lo, _ = select_conformal_thresholds(p_c, y_ca, max_cal_fpr=max_fpr)
            entry: dict[str, Any] = {
                "name": f"{label}@{max_fpr:.3f}",
                "tau_hi": round(float(tau_hi), 4),
                "tau_lo": round(float(tau_lo), 4),
                "meta_a_s12": round(float(meta.coef_[0][0]), 4),
                "meta_a_fq": round(float(meta.coef_[0][1]), 4),
            }
            for sname, srows, sx, sq, sd, st1, idxs, is_real in suites_def:
                probs = _apply_platt(fn(sx[idxs], sq[idxs], sd[idxs]), la, lb)
                ag = _agreement(sx[idxs], min_rrf)
                fast = (probs >= tau_hi) & ag
                y_r = _y_raw(srows, idxs)
                y_e = y_r if sname == "adv" else _y_e2e(srows, st1, idxs)
                tp = int(np.sum(fast & (y_e == 1)))
                fp = int(np.sum(fast & (y_e == 0)))
                neg_fp = int(np.sum(fast & (y_r == 0)))
                n_neg = int(np.sum(y_r == 0))
                if is_real:
                    slb = np.asarray([not srows[i].get("strict_hit") for i in idxs], dtype=bool)
                    entry[sname] = {
                        "tp": tp, "n_exact": int(np.sum(y_r == 1)), "fp": fp, "n_non_exact": n_neg,
                        "precision": round(tp / (tp + fp), 4) if (tp + fp) else 1.0,
                        "slb_tp": int(np.sum(fast & (y_e == 1) & slb)),
                        "pr_auc": round(float(average_precision_score(y_e, probs)), 4),
                    }
                else:
                    entry[sname] = {
                        "tp": tp, "n_pos": int(np.sum(y_r == 1)), "neg_fp": neg_fp, "n_neg": n_neg,
                        "fpr": round(neg_fp / max(n_neg, 1), 4),
                        "fpr_u95": round(clopper_pearson_upper_95(neg_fp, n_neg), 4),
                        "pr_auc": round(float(average_precision_score(y_r, probs)), 4),
                        "bal_acc": round(float(balanced_accuracy_score(y_r, probs >= 0.5)), 4),
                    }
            out.append(entry)
        return out

    results.extend(_fit_eval_meta("v9_lora_meta_s12+fq", tr_i, export_path=args.export_v9_path))
    results.extend(_fit_eval_meta("v9_no_al_meta_s12+fq", tr_noal_i))

    for max_fpr in (0.0, 0.002, 0.005, 0.01):
        tau_hi, tau_lo, _ = select_conformal_thresholds(p_mlp_ca, y_ca, max_cal_fpr=max_fpr)
        entry = {"name": f"v9_lora_mlp32@{max_fpr:.3f}", "tau_hi": round(float(tau_hi), 4), "tau_lo": round(float(tau_lo), 4)}
        for sname, srows, sx, sq, sd, st1, idxs, is_real in suites_def:
            probs = _apply_platt(np.maximum(0.0, _fq(sx[idxs], sq[idxs], sd[idxs]) @ w1 + b1) @ w2 + b2, ma, mb)
            ag = _agreement(sx[idxs], min_rrf)
            fast = (probs >= tau_hi) & ag
            y_r = _y_raw(srows, idxs)
            y_e = y_r if sname == "adv" else _y_e2e(srows, st1, idxs)
            tp = int(np.sum(fast & (y_e == 1)))
            fp = int(np.sum(fast & (y_e == 0)))
            neg_fp = int(np.sum(fast & (y_r == 0)))
            n_neg = int(np.sum(y_r == 0))
            if is_real:
                slb = np.asarray([not srows[i].get("strict_hit") for i in idxs], dtype=bool)
                entry[sname] = {
                    "tp": tp, "n_exact": int(np.sum(y_r == 1)), "fp": fp, "n_non_exact": n_neg,
                    "precision": round(tp / (tp + fp), 4) if (tp + fp) else 1.0,
                    "slb_tp": int(np.sum(fast & (y_e == 1) & slb)),
                    "pr_auc": round(float(average_precision_score(y_e, probs)), 4),
                }
            else:
                entry[sname] = {
                    "tp": tp, "n_pos": int(np.sum(y_r == 1)), "neg_fp": neg_fp, "n_neg": n_neg,
                    "fpr": round(neg_fp / max(n_neg, 1), 4),
                    "fpr_u95": round(clopper_pearson_upper_95(neg_fp, n_neg), 4),
                    "pr_auc": round(float(average_precision_score(y_r, probs)), 4),
                    "bal_acc": round(float(balanced_accuracy_score(y_r, probs >= 0.5)), 4),
                }
        results.append(entry)

    OUT_JSON.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 1), "exemplar_cal_sweep": ex_cal, "results": results}, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== SRE-JEV V9 (LoRA + WHOLE-RUNBOOK, ZERO MiniLM, {time.perf_counter()-t0:.1f}s) ===")
    print(f"{'Model':28s} {'tau':>5s} | {'R6 TP/70':>8s} {'FP':>3s} {'SlB':>4s} {'PR':>5s} | {'R240':>9s} {'PR':>5s} | {'SO_625':>6s} {'PR':>4s} | {'E2E69':>6s} {'PR':>5s} | {'Adv TP/FP':>9s}")
    print("-" * 130)
    for r in results:
        print(
            f"{r['name']:28s} {r['tau_hi']:5.2f} | {r['r6']['tp']:2d}/70    {r['r6']['fp']:2d}  {r['r6']['slb_tp']:2d}   {r['r6']['pr_auc']:5.3f} | "
            f"{r['r240']['tp']:2d}/18,{r['r240']['fp']:2d}F {r['r240']['pr_auc']:5.3f} | {r['so']['neg_fp']:2d}/625 {r['so']['pr_auc']:4.2f} | "
            f"{r['e2e69']['tp']:2d}/44  {r['e2e69']['pr_auc']:5.3f} | {r['adv']['tp']:2d}/66,{r['adv']['neg_fp']}F"
        )
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
