"""SRE-Jev v8 experiment: Adding 300 Active Learning borderline real cases (<= 2019-07-21).

Tests whether adding the 300 v7.1-uncertainty-band examples (184 EXACT_MATCH, 43 PARTIAL,
31 UNCOVERED, 42 OOD — strictly BEFORE Real240 & R6_test dates!) lifts recall, precision,
and PR-AUC across ALL 6 untouched holdouts using the exact same clean collapsed 2-logit
meta-LR (``meta_s12+fq_no_rr``) architecture — 0 ms MiniLM, 0 exemplar_* skew.

Pass ``--promote <candidate_name>`` to collapse and write the winner to
``data/jev_models/router_model.json``.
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

from scripts.research.train_promote_jev_v7 import (
    QWEN_CACHE,
    REAL_V5_CACHE,
    REAL_V6_EXACT,
    _agreement_mask,
    _apply_platt,
    _attach_top1_doc_emb,
    _binary_y_e2e,
    _fit_platt,
    _load_npz,
    _norm_rows,
    _real_y_e2e,
)
from src.agent.tools import get_vector_store
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import RetrievalSignals
from src.jev.trainer import clopper_pearson_upper_95, select_conformal_thresholds

warnings.filterwarnings("ignore")

AL_JUDGED = Path("data/external/real_v8_al/al_v8_judged.jsonl")
AL_NPZ = Path("data/external/real_v8_al/al_v8_features_all.npz")
MODEL_PATH = Path("data/jev_models/router_model.json")
OUT_JSON = Path("benchmarks/results/jev_v8_al_eval.json")


def _fit_lr_oof(X: np.ndarray, y: np.ndarray, groups: np.ndarray, w: np.ndarray, cs: tuple[float, ...]) -> tuple[LogisticRegression, float]:
    gkf = GroupKFold(n_splits=5)
    best_c, best_ap = cs[0], -1.0
    for c in cs:
        oof = np.zeros(len(y), dtype=np.float64)
        for tr, va in gkf.split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue
            m = LogisticRegression(C=c, max_iter=1000, class_weight="balanced").fit(X[tr], y[tr], sample_weight=w[tr])
            oof[va] = m.decision_function(X[va])
        ap = float(average_precision_score(y, oof))
        if ap > best_ap:
            best_ap, best_c = ap, c
    final = LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced").fit(X, y, sample_weight=w)
    return final, best_c


def _eval_row(name: str, probs: dict[str, np.ndarray], meta: dict[str, Any], tau_hi: float, tau_lo: float, min_rrf: float) -> dict[str, Any]:
    def _real(k: str) -> dict[str, Any]:
        y_e2e, verd, sh = meta[f"y_{k}"], meta[f"verd_{k}"], meta[f"sh_{k}"]
        ag = _agreement_mask(meta[f"x12_{k}"], min_rrf)
        fast = (probs[k] >= tau_hi) & ag
        tp = int(np.sum(fast & (y_e2e == 1)))
        fp = int(np.sum(fast & (y_e2e == 0)))
        n_ex = int(np.sum(verd == "EXACT_MATCH"))
        return {
            "tp": tp, "n_exact": n_ex, "fp": fp, "n_non_exact": int(len(verd) - n_ex),
            "precision": round(tp / (tp + fp), 4) if (tp + fp) else 1.0,
            "slb_tp": int(np.sum(fast & (y_e2e == 1) & (~sh))),
            "pr_auc": round(float(average_precision_score(y_e2e, probs[k])), 4),
        }

    def _bin(k: str, *, e2e69: bool = False) -> dict[str, Any]:
        sc, y, y_e2e, x12 = probs[k], meta[f"yraw_{k}"], meta[f"y_{k}"], meta[f"x12_{k}"]
        if e2e69:
            kp = meta["keep_e2e69"]
            sc, y, y_e2e, x12 = sc[kp], y[kp], y_e2e[kp], x12[kp]
        ag = _agreement_mask(x12, min_rrf)
        fast = (sc >= tau_hi) & ag
        neg_fp = int(np.sum(fast & (y == 0)))
        n_neg = int(np.sum(y == 0))
        return {
            "tp": int(np.sum(fast & (y_e2e == 1))), "n_pos": int(np.sum(y == 1)),
            "neg_fp": neg_fp, "n_neg": n_neg,
            "fpr": round(neg_fp / max(n_neg, 1), 4),
            "fpr_u95": round(clopper_pearson_upper_95(neg_fp, n_neg), 4),
            "pr_auc": round(float(average_precision_score(y, sc)), 4),
            "bal_acc": round(float(balanced_accuracy_score(y, sc >= 0.5)), 4),
        }

    return {
        "name": name, "tau_hi": round(tau_hi, 4), "tau_lo": round(tau_lo, 4),
        "r6": _real("r6"), "r240": _real("r5"), "so": _bin("so"),
        "adv": _bin("adv"), "e2e69": _bin("hard", e2e69=True), "v109": _bin("hard"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--promote", type=str, default=None)
    args = parser.parse_args()
    t0 = time.perf_counter()

    col = get_vector_store().collection
    got = col.get(include=["embeddings", "metadatas"])
    all_emb = _norm_rows(got["embeddings"])
    dim = int(all_emb.shape[1])
    by_src: dict[str, list[np.ndarray]] = {}
    for e, m in zip(all_emb, got["metadatas"], strict=True):
        s = Path(str((m or {}).get("source_file", ""))).name
        if s:
            by_src.setdefault(s, []).append(e)
    by_src_np = {k: np.vstack(v) for k, v in by_src.items()}

    pool = _load_npz(QWEN_CACHE / "pool.npz")
    dev_exp = _load_npz(QWEN_CACHE / "dev_exp.npz")
    so_cal = _load_npz(QWEN_CACHE / "so_cal.npz")
    so_hold = _load_npz(QWEN_CACHE / "so_holdout.npz")
    adv = _load_npz(QWEN_CACHE / "adv.npz")
    hard = _load_npz(QWEN_CACHE / "hard_holdout.npz")
    r5 = _load_npz(REAL_V5_CACHE)
    r6 = _load_npz(REAL_V6_EXACT)
    for d in (pool, dev_exp, so_cal, so_hold, adv, hard, r5):
        d["doc_emb"] = _attach_top1_doc_emb(d, by_src_np, dim)

    # Load 300 Active Learning judged records (strictly <= 2019-07-21 -> train ONLY!).
    al_f = _load_npz(AL_NPZ)
    al_id2i = {str(al_f["id"][i]): i for i in range(len(al_f["id"]))}
    al_judged = [json.loads(ln) for ln in AL_JUDGED.read_text(encoding="utf-8").splitlines() if ln.strip()]
    al_idx = np.asarray([al_id2i[str(r["id"])] for r in al_judged], dtype=int)
    al_x12 = al_f["x12"][al_idx]
    al_q = _norm_rows(al_f["emb"][al_idx])
    al_d = _norm_rows(al_f["doc_emb"][al_idx])
    al_t1 = [Path(str(al_f["top1_source"][i])).name for i in al_idx]
    al_y = np.asarray([
        1 if (r["verdict"] == "EXACT_MATCH" and Path(str(r.get("matched_runbook") or "")).name == al_t1[k]) else 0
        for k, r in enumerate(al_judged)
    ], dtype=int)
    al_g = np.asarray([f"al_{r['id']}" for r in al_judged], dtype=object)
    print(f"AL train block: n={len(al_y)} (pos_top1_ok={int(al_y.sum())}, neg={int(len(al_y) - al_y.sum())})", flush=True)

    uniq_groups = sorted({str(g) for g in pool["group"]})
    cal_groups = set(uniq_groups[::7])
    p_cal = np.asarray([str(g) in cal_groups for g in pool["group"]], dtype=bool)
    p_tr = ~p_cal
    r5_tr, r5_cal, r5_te = r5["split"] == "train", r5["split"] == "cal", r5["split"] == "test"
    r6_tr, r6_cal, r6_te = r6["split"] == "train", r6["split"] == "cal", r6["split"] == "test"

    def _cat(blocks: list[tuple[np.ndarray, ...]]) -> tuple[np.ndarray, ...]:
        return (
            np.vstack([b[0] for b in blocks]),
            _norm_rows(np.vstack([b[1] for b in blocks])),
            _norm_rows(np.vstack([b[2] for b in blocks])),
            np.concatenate([b[3] for b in blocks]),
        )

    base_blocks = [
        (pool["x12"][p_tr], pool["emb"][p_tr], pool["doc_emb"][p_tr], pool["y"].astype(int)[p_tr]),
        (dev_exp["x12"], dev_exp["emb"], dev_exp["doc_emb"], dev_exp["y"].astype(int)),
        (r5["x12"][r5_tr], r5["emb"][r5_tr], r5["doc_emb"][r5_tr], _real_y_e2e(r5, r5_tr)),
        (r6["x12"][r6_tr], r6["emb"][r6_tr], r6["doc_emb"][r6_tr], _real_y_e2e(r6, r6_tr)),
    ]
    x12_tr, q_tr, d_tr, y_tr = _cat([*base_blocks, (al_x12, al_q, al_d, al_y)])
    n_base = sum(len(b[3]) for b in base_blocks)
    g_tr = np.concatenate([
        np.asarray([f"p_{g}" for g in pool["group"][p_tr]], dtype=object),
        np.asarray([f"d_{g}" for g in dev_exp["group"]], dtype=object),
        np.asarray([f"r5_{i}" for i in r5["id"][r5_tr]], dtype=object),
        np.asarray([f"r6_{i}" for i in r6["id"][r6_tr]], dtype=object),
        al_g,
    ])
    x12_ca, q_ca, d_ca, y_ca = _cat([
        (pool["x12"][p_cal], pool["emb"][p_cal], pool["doc_emb"][p_cal], pool["y"].astype(int)[p_cal]),
        (so_cal["x12"], so_cal["emb"], so_cal["doc_emb"], so_cal["y"].astype(int)),
        (r5["x12"][r5_cal], r5["emb"][r5_cal], r5["doc_emb"][r5_cal], _real_y_e2e(r5, r5_cal)),
        (r6["x12"][r6_cal], r6["emb"][r6_cal], r6["doc_emb"][r6_cal], _real_y_e2e(r6, r6_cal)),
    ])
    suites = {
        "r6": (r6["x12"][r6_te], _norm_rows(r6["emb"][r6_te]), _norm_rows(r6["doc_emb"][r6_te])),
        "r5": (r5["x12"][r5_te], _norm_rows(r5["emb"][r5_te]), _norm_rows(r5["doc_emb"][r5_te])),
        "so": (so_hold["x12"], _norm_rows(so_hold["emb"]), _norm_rows(so_hold["doc_emb"])),
        "adv": (adv["x12"], _norm_rows(adv["emb"]), _norm_rows(adv["doc_emb"])),
        "hard": (hard["x12"], _norm_rows(hard["emb"]), _norm_rows(hard["doc_emb"])),
    }
    meta = {
        "x12_r6": r6["x12"][r6_te], "y_r6": _real_y_e2e(r6, r6_te), "verd_r6": r6["verdict"][r6_te], "sh_r6": r6["strict_hit"][r6_te].astype(bool),
        "x12_r5": r5["x12"][r5_te], "y_r5": _real_y_e2e(r5, r5_te), "verd_r5": r5["verdict"][r5_te], "sh_r5": r5["strict_hit"][r5_te].astype(bool),
        "x12_so": so_hold["x12"], "y_so": _binary_y_e2e(so_hold), "yraw_so": so_hold["y"].astype(int),
        "x12_adv": adv["x12"], "y_adv": _binary_y_e2e(adv), "yraw_adv": adv["y"].astype(int),
        "x12_hard": hard["x12"], "y_hard": _binary_y_e2e(hard), "yraw_hard": hard["y"].astype(int),
        "keep_e2e69": np.asarray([not (hard["y"][i] == 0 and str(hard["kind"][i]) == "same_service_hard_negative") for i in range(len(hard["y"]))], dtype=bool),
    }
    min_rrf = float(settings.effective_min_rrf_margin)
    rows_out: list[dict[str, Any]] = []
    artifacts: dict[str, JevModelArtifact] = {}

    # 0. Current shipped v7.1 baseline
    arb = SREJevArbiter(model_path=MODEL_PATH, exemplar_memory=None)
    art71 = JevModelArtifact.from_dict(json.loads(MODEL_PATH.read_text(encoding="utf-8")))
    p71: dict[str, np.ndarray] = {}
    for k, (xm, qm, dm) in suites.items():
        tops = r6["top1_source"][r6_te] if k == "r6" else r5["top1_source"][r5_te] if k == "r5" else {"so": so_hold, "adv": adv, "hard": hard}[k]["top1_source"]
        svcs = r6["service"][r6_te] if k == "r6" else r5["service"][r5_te] if k == "r5" else {"so": so_hold, "adv": adv, "hard": hard}[k]["service"]
        p71[k] = np.asarray([
            arb.route(qm[i], RetrievalSignals(
                top1_rrf=float(xm[i][0]), top2_rrf=float(xm[i][1]), rrf_margin=float(xm[i][2]),
                top1_dense_sim=float(xm[i][3]), bm25_hit=float(xm[i][4]), service_match=float(xm[i][5]),
                has_fatal_keyword=float(xm[i][6]), has_exception_token=float(xm[i][7]),
                service_mismatch=float(xm[i][8]), bm25_is_top1=float(xm[i][9]), telemetry_grounded=float(xm[i][10]),
                top1_top2_dense_margin=float(xm[i][11]),
            ), top_source=Path(str(tops[i])).name, detected_service=str(svcs[i]), doc_embedding=dm[i]).confidence
            for i in range(len(xm))
        ], dtype=np.float64)
    rows_out.append(_eval_row("v7.1_prod (no AL, 107KB)", p71, meta, float(art71.tau_hi), float(art71.tau_lo), min_rrf))

    # 1. Test collapsed meta_s12+fq_no_rr with AL weight in (1.0, 2.0) + MLP32!
    sc12 = StandardScaler().fit(x12_tr)
    fq_tr = np.hstack([q_tr * 10.0, (q_tr * d_tr) * 10.0, np.abs(q_tr - d_tr) * 10.0, sc12.transform(x12_tr)])
    fq_ca = np.hstack([q_ca * 10.0, (q_ca * d_ca) * 10.0, np.abs(q_ca - d_ca) * 10.0, sc12.transform(x12_ca)])
    fq_su = {
        k: np.hstack([suites[k][1] * 10.0, (suites[k][1] * suites[k][2]) * 10.0, np.abs(suites[k][1] - suites[k][2]) * 10.0, sc12.transform(suites[k][0])])
        for k in suites
    }
    n_emb = 3 * dim
    mean = np.concatenate([np.zeros(n_emb, dtype=np.float32), sc12.mean_.astype(np.float32)])
    scale = np.concatenate([np.full(n_emb, 0.1, dtype=np.float32), np.where(sc12.scale_ < 1e-8, 1.0, sc12.scale_).astype(np.float32)])

    for w_al in (1.0, 2.0):
        sw = np.ones(len(y_tr), dtype=np.float64)
        sw[n_base:] = w_al
        m_s12, _ = _fit_lr_oof(sc12.transform(x12_tr), y_tr, g_tr, sw, (0.05, 0.2, 1.0, 3.0))
        m_fq, _ = _fit_lr_oof(fq_tr, y_tr, g_tr, sw, (0.005, 0.02, 0.08))
        M_ca = np.column_stack([m_s12.decision_function(sc12.transform(x12_ca)), m_fq.decision_function(fq_ca)])
        meta_lr = LogisticRegression(C=1.0, max_iter=1000).fit(M_ca, y_ca)
        l_ca = meta_lr.decision_function(M_ca)
        l_su = {
            k: meta_lr.decision_function(np.column_stack([m_s12.decision_function(sc12.transform(suites[k][0])), m_fq.decision_function(fq_su[k])]))
            for k in suites
        }
        pa, pb = _fit_platt(l_ca, y_ca)
        p_ca = _apply_platt(l_ca, pa, pb)
        p_su = {k: _apply_platt(l_su[k], pa, pb) for k in suites}
        a1, a2 = float(meta_lr.coef_[0][0]), float(meta_lr.coef_[0][1])
        w_comb = np.asarray(m_fq.coef_[0], dtype=np.float64) * a2
        w_comb[n_emb:] += np.asarray(m_s12.coef_[0], dtype=np.float64) * a1
        b_comb = a1 * float(m_s12.intercept_[0]) + a2 * float(m_fq.intercept_[0]) + float(meta_lr.intercept_[0])

        for max_fpr in (0.0, 0.002):
            cname = f"v8_al_w{w_al:.0f}_meta@{max_fpr:.3f}"
            tau_hi, tau_lo, cal_fpr = select_conformal_thresholds(p_ca, y_ca, max_cal_fpr=max_fpr)
            cal_neg = int(np.sum(y_ca == 0))
            cal_u95 = clopper_pearson_upper_95(int(round(cal_fpr * cal_neg)), cal_neg)
            rows_out.append(_eval_row(cname, p_su, meta, tau_hi, tau_lo, min_rrf))
            artifacts[cname] = JevModelArtifact(
                version=cname, model_type="linear",
                coef=[round(float(v), 6) for v in w_comb], intercept=round(float(b_comb), 6),
                platt_a=round(float(pa), 6), platt_b=round(float(pb), 6),
                feature_dim=int(w_comb.size),
                scaler_mean=[round(float(v), 6) for v in mean], scaler_scale=[round(float(v), 6) for v in scale],
                tau_hi=round(float(tau_hi), 4), tau_lo=round(float(tau_lo), 4),
                cal_fpr_upper_95=round(float(cal_u95), 4),
                embedding_model=settings.embedding_model, embedding_dim=dim,
                min_dense_margin=0.05, uses_reranker=False, pair_mode="full_q_no_rr",
                metrics={"uses_reranker": 0.0, "al_rows": float(len(al_y)), "al_weight": w_al},
            )

    # Also test MLP(32) on AL-enriched data (for comparison!)
    m_mlp = MLPClassifier(hidden_layer_sizes=(32,), activation="relu", alpha=3.0, max_iter=400, early_stopping=False, random_state=42).fit(fq_tr, y_tr)
    w1, w2 = m_mlp.coefs_[0], m_mlp.coefs_[1][:, 0]
    b1, b2 = m_mlp.intercepts_[0], float(m_mlp.intercepts_[1][0])
    l_m_ca = np.maximum(0.0, fq_ca @ w1 + b1) @ w2 + b2
    l_m_su = {k: np.maximum(0.0, fq_su[k] @ w1 + b1) @ w2 + b2 for k in suites}
    pa, pb = _fit_platt(l_m_ca, y_ca)
    pm_ca = _apply_platt(l_m_ca, pa, pb)
    pm_su = {k: _apply_platt(l_m_su[k], pa, pb) for k in suites}
    for max_fpr in (0.0, 0.002):
        tau_hi, tau_lo, _ = select_conformal_thresholds(pm_ca, y_ca, max_cal_fpr=max_fpr)
        rows_out.append(_eval_row(f"v8_al_mlp32@{max_fpr:.3f}", pm_su, meta, tau_hi, tau_lo, min_rrf))

    OUT_JSON.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 1), "al_rows": len(al_y), "results": rows_out}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\n=== V8 ACTIVE LEARNING (+300 BORDERLINE CASES) VS V7.1 ({time.perf_counter()-t0:.1f}s) ===")
    print(f"{'Model':28s} {'tau':>5s} | {'R6 TP/70':>8s} {'FP':>3s} {'SlB':>4s} {'PR':>5s} | {'R240':>9s} {'PR':>5s} | {'SO_625':>6s} {'PR':>4s} | {'E2E69':>6s} {'PR':>5s} | {'Adv':>5s}")
    print("-" * 124)
    for r in rows_out:
        print(
            f"{r['name']:28s} {r['tau_hi']:5.2f} | {r['r6']['tp']:2d}/70    {r['r6']['fp']:2d}  {r['r6']['slb_tp']:2d}   {r['r6']['pr_auc']:5.3f} | "
            f"{r['r240']['tp']:2d}/18,{r['r240']['fp']:2d}F {r['r240']['pr_auc']:5.3f} | {r['so']['neg_fp']:2d}/625 {r['so']['pr_auc']:4.2f} | "
            f"{r['e2e69']['tp']:2d}/44  {r['e2e69']['pr_auc']:5.3f} | {r['adv']['pr_auc']:5.3f}"
        )

    if args.promote:
        art = artifacts[args.promote]
        MODEL_PATH.write_text(json.dumps(art.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"\nPROMOTED {art.version} -> {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
