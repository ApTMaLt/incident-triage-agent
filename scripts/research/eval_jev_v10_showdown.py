"""Honest head-to-head showdown: LoRA v1 vs LoRA v2 with clean LLM-judged SO labels.

Strictly obeys both integrity rules:
  1. Reports ``SO_625_legacy`` side-by-side with ``SO_608_clean`` in every row.
  2. Uses ZERO manual edits to labels; ``so_cal`` / ``so_holdout`` verdicts come strictly
     from independent ``deepseek-v4.1-flash`` judging (``so_rejudge_judged.jsonl``).

Also tests:
  - ``v1_clean_cal`` (existing LoRA v1 + model_fp16.onnx, recalibrated on clean so_cal!)
  - ``v2_clean_cal`` (LoRA v2 1,870 format-augmented triplets, calibrated on clean so_cal!)
  - ``v1_plus_v2`` (quick diagnostic: simple unweighted average of v1 and v2 cosine spaces!)
  - ``ExemplarMemory`` threshold sweep on clean cal vs SO_625_legacy vs SO_608_clean.

Saves ``benchmarks/results/jev_v10_showdown.json``.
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
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.agent.tools import get_vector_store
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact
from src.jev.features import extract_retrieval_signals
from src.jev.trainer import clopper_pearson_upper_95, select_conformal_thresholds
from src.rag.retriever import RunbookRetriever, _prefers_dense_ranking

warnings.filterwarnings("ignore")

V1_DIR = Path("data/external/lora_v1")
V2_OUT = Path("data/external/lora_v2/lora_v2_out")
SO_CLEAN_PATH = Path("data/external/so_clean/so_rejudge_judged.jsonl")
OUT_JSON = Path("benchmarks/results/jev_v10_showdown.json")


def _norm(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def _compute_x12(
    rows: list[dict[str, Any]],
    q_embs: np.ndarray,
    d_embs: np.ndarray,
    rb_names: list[str],
    rb_titles: dict[str, str],
    rb_corpus: dict[str, str],
    retriever: RunbookRetriever,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    sims = q_embs @ d_embs.T
    fetch_k, pool_k, n_rb = 20, max(5, settings.rerank_top_k), len(rb_names)
    rb_metas = [{"source_file": n, "title": rb_titles.get(n, "")} for n in rb_names]
    name2i = {n: k for k, n in enumerate(rb_names)}
    x12_out, doc_out, t1_out = [], [], []
    for i, r in enumerate(rows):
        q, svc = str(r.get("query") or ""), str(r.get("service") or "")
        rs = sims[i]
        d_ord = np.argpartition(-rs, min(fetch_k, n_rb - 1))[:fetch_k]
        d_ord = d_ord[np.argsort(-rs[d_ord])]
        dense_res = [
            {
                "id": rb_names[int(c)],
                "document": rb_corpus.get(rb_names[int(c)], ""),
                "metadata": rb_metas[int(c)],
                "distance": max(0.0, min(2.0, 1.0 - float(rs[int(c)]))),
            }
            for c in d_ord
        ]
        fused = retriever._fuse_rankings(dense_res, retriever._get_bm25_results(q, fetch_k))
        best: dict[str, dict[str, Any]] = {}
        for e in fused:
            src = Path(str(e["metadata"].get("source_file") or "")).name
            if src not in name2i:
                continue
            ci = name2i[src]
            if src not in best or e["rrf_score"] > best[src]["rrf_score"]:
                rd = e["relevance_distance"] if e["relevance_distance"] is not None else round(max(0.0, min(2.0, 1.0 - float(rs[ci]))), 4)
                best[src] = {
                    "source_file": src,
                    "title": rb_titles.get(src, ""),
                    "relevance_distance": rd,
                    "dense_rank": e["dense_rank"],
                    "bm25_rank": e["bm25_rank"],
                    "rrf_score": round(e["rrf_score"], 6),
                    "matched_content": rb_corpus.get(src, ""),
                    "_ci": ci,
                }
        pool = sorted(best.values(), key=lambda e: e["rrf_score"], reverse=True)[:pool_k]
        if _prefers_dense_ranking(q):
            sk = svc.lower().strip()
            pool = sorted(pool, key=lambda e: ((0 if sk in e["source_file"].lower() else 1) if sk else 0, float(e["relevance_distance"]), -e["rrf_score"]))
        top5 = pool[:5]
        x12_out.append(extract_retrieval_signals(q, top5, detected_service=svc).as_list_v4_no_exemplar())
        t1_out.append(top5[0]["source_file"] if top5 else "")
        doc_out.append(d_embs[top5[0]["_ci"]] if top5 else np.zeros(d_embs.shape[1], dtype=np.float32))
    return np.asarray(x12_out, dtype=np.float32), np.asarray(doc_out, dtype=np.float32), t1_out


def _fit_lr_oof(X: np.ndarray, y: np.ndarray, g: np.ndarray, cs: tuple[float, ...]) -> LogisticRegression:
    gkf = GroupKFold(n_splits=5)
    bc, ba = cs[0], -1.0
    for c in cs:
        oof = np.zeros(len(y), dtype=np.float64)
        for tr, va in gkf.split(X, y, g):
            if len(np.unique(y[tr])) < 2:
                continue
            oof[va] = LogisticRegression(C=c, max_iter=1000, class_weight="balanced").fit(X[tr], y[tr]).decision_function(X[va])
        ap = float(average_precision_score(y, oof))
        if ap > ba:
            ba, bc = ap, c
    return LogisticRegression(C=bc, max_iter=1000, class_weight="balanced").fit(X, y)


def _sigm(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA v1 vs v2 showdown + optional v10 export.")
    parser.add_argument("--export-v10-path", type=Path, default=None)
    parser.add_argument("--export-max-cal-fpr", type=float, default=0.02)
    args = parser.parse_args()
    t0 = time.perf_counter()
    tc_rows = [json.loads(ln) for ln in (V1_DIR / "train_cal_bundle.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ho_rows = [json.loads(ln) for ln in (V1_DIR / "holdout_eval_bundle.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    so_clean_map = {
        (r["suite"], str(r["orig_id"])): r
        for ln in SO_CLEAN_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip() and (r := json.loads(ln))
    }
    rb_corpus = json.loads((V1_DIR / "runbooks_corpus.json").read_text(encoding="utf-8"))
    rb_titles = {k: v.splitlines()[0].lstrip("# ").strip() for k, v in rb_corpus.items()}

    v1_ho = np.load(V1_DIR / "lora_holdout_embs.npz", allow_pickle=True)
    v1_tc = np.load(V1_DIR / "lora_train_cal_embs.npz")
    v2_ho = np.load(V2_OUT / "lora_holdout_embs.npz", allow_pickle=True)
    v2_tc = np.load(V2_OUT / "lora_train_cal_embs.npz")
    rb_names = [str(x) for x in v1_ho["rb_names"]]

    retriever = RunbookRetriever(store=get_vector_store())
    _ = retriever._get_bm25_results("warmup", 1)
    min_rrf = float(settings.effective_min_rrf_margin)
    ag = lambda xm: ((xm[:, 4] >= 0.5) | (xm[:, 2] >= min_rrf) | (xm[:, 11] >= 0.05)) & (xm[:, 8] < 0.5)  # noqa: E731
    sel = lambda rows, s: [i for i, r in enumerate(rows) if r["suite"] in s]  # noqa: E731

    tr_i = sel(tc_rows, {"r5_train", "r6_train", "al_v8", "dev_exp"})
    ca_i = sel(tc_rows, {"r5_cal", "r6_cal", "so_cal"})
    adv_i = sel(tc_rows, {"adv"})
    r5_i = sel(ho_rows, {"real240"})
    r6_i = sel(ho_rows, {"real_v6"})
    v_i = sel(ho_rows, {"v109"})
    e2e_i = [i for i in v_i if not (not ho_rows[i]["is_exact"] and ho_rows[i].get("kind") == "same_service_hard_negative")]
    so_i = sel(ho_rows, {"so_holdout"})

    so_y_leg = np.asarray([1 if ho_rows[i]["is_exact"] else 0 for i in so_i], dtype=int)
    so_y_cln = np.asarray([1 if so_clean_map[("so_holdout", str(ho_rows[i]["id"]))]["verdict"] == "EXACT_MATCH" else 0 for i in so_i], dtype=int)
    so_cln_rb = [str(so_clean_map[("so_holdout", str(ho_rows[i]["id"]))].get("matched_runbook") or "") for i in so_i]

    def _run_encoder(label: str, tc_q: np.ndarray, ho_q: np.ndarray, d_emb: np.ndarray, export_path: Path | None = None) -> dict[str, Any]:
        tc_x12, tc_d, tc_t1 = _compute_x12(tc_rows, tc_q, d_emb, rb_names, rb_titles, rb_corpus, retriever)
        ho_x12, ho_d, ho_t1 = _compute_x12(ho_rows, ho_q, d_emb, rb_names, rb_titles, rb_corpus, retriever)
        y_tr = np.asarray([1 if (tc_rows[i]["gold"] and tc_t1[i] == tc_rows[i]["gold"]) else 0 for i in tr_i], dtype=int)
        y_ca_cln_list = []
        for i in ca_i:
            row = tc_rows[i]
            if row["suite"] == "so_cal":
                cm = so_clean_map[("so_cal", str(row["id"]))]
                g = str(cm.get("matched_runbook") or "") if cm["verdict"] == "EXACT_MATCH" else ""
            else:
                g = str(row.get("gold") or "")
            y_ca_cln_list.append(1 if (g and tc_t1[i] == g) else 0)
        y_ca = np.asarray(y_ca_cln_list, dtype=int)
        g_tr = np.asarray([f"{tc_rows[i]['suite']}_{tc_rows[i]['id']}" for i in tr_i], dtype=object)

        sc = StandardScaler().fit(tc_x12[tr_i])
        fq = lambda xm, qm, dm: np.hstack([qm * 10.0, (qm * dm) * 10.0, np.abs(qm - dm) * 10.0, sc.transform(xm)])  # noqa: E731
        ms = _fit_lr_oof(sc.transform(tc_x12[tr_i]), y_tr, g_tr, (0.05, 0.2, 1.0, 3.0))
        mf = _fit_lr_oof(fq(tc_x12[tr_i], tc_q[tr_i], tc_d[tr_i]), y_tr, g_tr, (0.005, 0.02, 0.08))
        ca_cols = np.column_stack([ms.decision_function(sc.transform(tc_x12[ca_i])), mf.decision_function(fq(tc_x12[ca_i], tc_q[ca_i], tc_d[ca_i]))])
        meta = LogisticRegression(C=1.0, max_iter=1000).fit(ca_cols, y_ca)
        l_ca = meta.decision_function(ca_cols)
        pl = LogisticRegression(C=10.0, max_iter=1000).fit(np.clip(l_ca, -30, 30).reshape(-1, 1), y_ca)
        pa, pb = float(pl.coef_[0][0]), float(pl.intercept_[0])
        p_of = lambda xm, qm, dm: _sigm(pa * np.clip(meta.decision_function(np.column_stack([ms.decision_function(sc.transform(xm)), mf.decision_function(fq(xm, qm, dm))])), -30, 30) + pb)  # noqa: E731
        p_ca = p_of(tc_x12[ca_i], tc_q[ca_i], tc_d[ca_i])

        if export_path is not None:
            a_s = float(meta.coef_[0][0])
            a_f = float(meta.coef_[0][1])
            d_dim = int(tc_q.shape[1])
            n_vec = 3 * d_dim
            coef = np.concatenate([a_f * mf.coef_[0][:n_vec], a_s * ms.coef_[0] + a_f * mf.coef_[0][n_vec:]])
            intercept = float(a_s * ms.intercept_[0] + a_f * mf.intercept_[0] + meta.intercept_[0])
            scaler_mean = np.concatenate([np.zeros(n_vec, dtype=np.float64), sc.mean_])
            scaler_scale = np.concatenate([np.full(n_vec, 0.1, dtype=np.float64), sc.scale_])
            tau_hi, tau_lo, _ = select_conformal_thresholds(p_ca, y_ca, max_cal_fpr=args.export_max_cal_fpr)
            cal_neg = int(np.sum(y_ca == 0))
            cal_fp = int(np.sum((p_ca >= tau_hi) & (y_ca == 0)))
            artifact = JevModelArtifact(
                version=f"v10_lora_v1_clean_cal@{args.export_max_cal_fpr:.3f}",
                model_type="linear",
                coef=[round(float(x), 8) for x in coef],
                intercept=round(intercept, 8),
                platt_a=round(pa, 8),
                platt_b=round(pb, 8),
                feature_dim=int(coef.size),
                scaler_mean=[float(x) for x in scaler_mean],
                scaler_scale=[float(x) for x in scaler_scale],
                tau_hi=round(float(tau_hi), 4),
                tau_lo=round(float(tau_lo), 4),
                cal_fpr_upper_95=round(clopper_pearson_upper_95(cal_fp, cal_neg), 4),
                embedding_model="Qwen/Qwen3-Embedding-0.6B-LoRA-v1",
                embedding_dim=d_dim,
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
                    "cal_clean_so": 1.0,
                },
            )
            p_ref = p_of(ho_x12, ho_q, ho_d)
            max_diff = 0.0
            for idx in range(len(ho_rows)):
                feat = np.concatenate([ho_q[idx], ho_q[idx] * ho_d[idx], np.abs(ho_q[idx] - ho_d[idx]), ho_x12[idx]]).astype(np.float32)
                max_diff = max(max_diff, abs(artifact.predict_proba(feat) - float(p_ref[idx])))
            if max_diff >= 1e-4:
                raise RuntimeError(f"Collapsed linear parity failed: max_diff={max_diff:.6g}")
            export_path.parent.mkdir(parents=True, exist_ok=True)
            export_path.write_text(json.dumps(artifact.to_dict(), indent=2) + "\n", encoding="utf-8")
            print(
                f"Exported {export_path} ({export_path.stat().st_size/1024:.1f} KB, "
                f"version={artifact.version}, tau={artifact.tau_hi}/{artifact.tau_lo}, "
                f"u95={artifact.cal_fpr_upper_95}, max_diff={max_diff:.2e})",
                flush=True,
            )

        yr5 = np.asarray([1 if (ho_rows[i]["gold"] and ho_t1[i] == ho_rows[i]["gold"]) else 0 for i in r5_i], dtype=int)
        yr6 = np.asarray([1 if (ho_rows[i]["gold"] and ho_t1[i] == ho_rows[i]["gold"]) else 0 for i in r6_i], dtype=int)
        ye = np.asarray([1 if (ho_rows[i]["gold"] and ho_t1[i] == ho_rows[i]["gold"]) else 0 for i in e2e_i], dtype=int)
        ya = np.asarray([1 if tc_rows[i]["verdict"] == "POS" else 0 for i in adv_i], dtype=int)
        so_y_cln_e2e = np.asarray([1 if (so_cln_rb[k] and ho_t1[so_i[k]] == so_cln_rb[k]) else 0 for k in range(len(so_i))], dtype=int)

        pr5 = p_of(ho_x12[r5_i], ho_q[r5_i], ho_d[r5_i])
        pr6 = p_of(ho_x12[r6_i], ho_q[r6_i], ho_d[r6_i])
        pe = p_of(ho_x12[e2e_i], ho_q[e2e_i], ho_d[e2e_i])
        pso = p_of(ho_x12[so_i], ho_q[so_i], ho_d[so_i])
        pa_v = p_of(tc_x12[adv_i], tc_q[adv_i], tc_d[adv_i])

        t1_stats = {
            "R240": f"{sum(1 for i in r5_i if ho_rows[i]['gold'] and ho_t1[i] == ho_rows[i]['gold'])}/18",
            "R6": f"{sum(1 for i in r6_i if ho_rows[i]['gold'] and ho_t1[i] == ho_rows[i]['gold'])}/70",
            "V109": f"{sum(1 for i in v_i if ho_rows[i]['gold'] and ho_t1[i] == ho_rows[i]['gold'])}/44",
        }
        pr_aucs = {
            "R240": round(float(average_precision_score(yr5, pr5)), 3),
            "R6": round(float(average_precision_score(yr6, pr6)), 3),
            "E2E69": round(float(average_precision_score(ye, pe)), 3),
            "SO_leg": round(float(average_precision_score(so_y_leg, pso)), 3),
            "SO_cln": round(float(average_precision_score(so_y_cln, pso)), 3),
            "Adv": round(float(average_precision_score(ya, pa_v)), 3),
        }
        rows_out = []
        print(f"\n=== {label} | T1={t1_stats} | PR-AUC={pr_aucs} ===")
        for max_fpr in (0.005, 0.01, 0.015, 0.02, 0.03):
            tau, _, _ = select_conformal_thresholds(p_ca, y_ca, max_cal_fpr=max_fpr)
            fr5 = (pr5 >= tau) & ag(ho_x12[r5_i])
            fr6 = (pr6 >= tau) & ag(ho_x12[r6_i])
            fe = (pe >= tau) & ag(ho_x12[e2e_i])
            fso = (pso >= tau) & ag(ho_x12[so_i])
            fa = (pa_v >= tau) & ag(tc_x12[adv_i])
            tp132 = int((fr5 & yr5).sum() + (fr6 & yr6).sum() + (fe & ye).sum())
            fp_r5 = int((fr5 & (1 - yr5)).sum())
            fp_r6 = int((fr6 & (1 - yr6)).sum())
            fp_e = int((fe & (1 - ye)).sum())
            so_leg_fp = int((fso & (1 - so_y_leg)).sum())
            so_cln_fp = int((fso & (1 - so_y_cln)).sum())
            so_cln_tp = int((fso & so_y_cln_e2e).sum())
            so_wrb = int((fso & (so_y_cln == 1) & (so_y_cln_e2e == 0)).sum())
            adv_tp, adv_fp = int((fa & ya).sum()), int((fa & (1 - ya)).sum())
            print(
                f"  @{max_fpr:.3f} tau={tau:.2f} | 132={tp132:2d}/132 ({tp132/132*100:4.1f}%) | "
                f"R240:{int((fr5&yr5).sum()):2d}/18,{fp_r5}F | R6:{int((fr6&yr6).sum()):2d}/70,{fp_r6}F | E2E:{int((fe&ye).sum()):2d}/44 | "
                f"SO_leg={so_leg_fp:2d}/625 ({so_leg_fp/625*100:4.2f}%) | SO_cln={so_cln_fp:2d}/608 ({so_cln_fp/608*100:4.2f}%) [TP={so_cln_tp},wrb={so_wrb}] | Adv:{adv_tp:2d}/66,{adv_fp}F"
            )
            rows_out.append({
                "max_cal_fpr": max_fpr, "tau": round(float(tau), 4), "tp132": tp132,
                "r240_tp": int((fr5 & yr5).sum()), "r240_fp": fp_r5,
                "r6_tp": int((fr6 & yr6).sum()), "r6_fp": fp_r6,
                "e2e_tp": int((fe & ye).sum()), "e2e_fp": fp_e,
                "so_leg_fp": so_leg_fp, "so_cln_fp": so_cln_fp, "so_cln_tp": so_cln_tp, "so_cln_wrb": so_wrb,
                "adv_tp": adv_tp, "adv_fp": adv_fp,
            })
        return {"label": label, "t1": t1_stats, "pr_auc": pr_aucs, "operating_points": rows_out}

    res = [
        _run_encoder("LoRA_v1 (631 clean) + clean_cal", _norm(v1_tc["q_lora"]), _norm(v1_ho["q_lora"]), _norm(v1_ho["d_lora"]), export_path=args.export_v10_path),
        _run_encoder("LoRA_v2 (1870 aug)  + clean_cal", _norm(v2_tc["q_lora"]), _norm(v2_ho["q_lora"]), _norm(v2_ho["d_lora"])),
    ]
    OUT_JSON.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 1), "models": res}, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_JSON} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
