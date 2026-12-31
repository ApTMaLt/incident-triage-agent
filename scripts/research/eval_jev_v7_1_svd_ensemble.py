"""SRE-Jev v7.1 experiment: SVD/PCA pair compression + 2-logit meta-LR ensemble (Idea #1 + #2).

Strictly leak-free splits (NO peeking at holdouts):
  - train: pool_tr + dev_exp + real_v5_train + real_v6_train  (n=4,004)
  - cal:   pool_cal + so_cal + real_v5_cal + real_v6_cal      (n=1,099; fits meta-LR, Platt, tau_hi/lo)
  - test (strictly untouched): real_inscope_v6_test (n=158, 70+), Real240 (n=240),
                               SO_625 (625-), Adv152 (n=152), E2E69 (n=69), V109 (n=109)

Saves ``benchmarks/results/jev_v7_1_svd_ensemble_eval.json``. Does NOT touch prod model yet.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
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

MODEL_PATH = Path("data/jev_models/router_model.json")
OUT_JSON = Path("benchmarks/results/jev_v7_1_svd_ensemble_eval.json")


def _fit_lr_oof(X: np.ndarray, y: np.ndarray, groups: np.ndarray, cs: tuple[float, ...]) -> tuple[LogisticRegression, np.ndarray, float]:
    gkf = GroupKFold(n_splits=5)
    best_c, best_ap, best_oof = cs[0], -1.0, np.zeros(len(y), dtype=np.float64)
    for c in cs:
        oof = np.zeros(len(y), dtype=np.float64)
        for tr, va in gkf.split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue
            m = LogisticRegression(C=c, max_iter=1000, class_weight="balanced").fit(X[tr], y[tr])
            oof[va] = m.decision_function(X[va])
        ap = float(average_precision_score(y, oof))
        if ap > best_ap:
            best_ap, best_c, best_oof = ap, c, oof
    final = LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced").fit(X, y)
    return final, best_oof, best_c


def _eval_row(
    name: str,
    probs: dict[str, np.ndarray],
    meta: dict[str, Any],
    tau_hi: float,
    tau_lo: float,
    min_rrf: float,
) -> dict[str, Any]:
    def _real(k: str) -> dict[str, Any]:
        y_e2e, verd, sh = meta[f"y_{k}"], meta[f"verd_{k}"], meta[f"sh_{k}"]
        ag = _agreement_mask(meta[f"x12_{k}"], min_rrf)
        fast = (probs[k] >= tau_hi) & ag
        tp = int(np.sum(fast & (y_e2e == 1)))
        fp = int(np.sum(fast & (y_e2e == 0)))
        n_ex = int(np.sum(verd == "EXACT_MATCH"))
        slb = ~sh
        return {
            "tp": tp, "n_exact": n_ex, "fp": fp, "n_non_exact": int(len(verd) - n_ex),
            "precision": round(tp / (tp + fp), 4) if (tp + fp) else 1.0,
            "slb_tp": int(np.sum(fast & (y_e2e == 1) & slb)),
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


def _report_model(
    base_name: str,
    l_ca: np.ndarray,
    l_su: dict[str, np.ndarray],
    y_ca: np.ndarray,
    meta: dict[str, Any],
    min_rrf: float,
    out: list[dict[str, Any]],
) -> None:
    a, b = _fit_platt(l_ca, y_ca)
    p_ca = _apply_platt(l_ca, a, b)
    p_su = {k: _apply_platt(v, a, b) for k, v in l_su.items()}
    for max_fpr in (0.0, 0.002):
        tau_hi, tau_lo, _ = select_conformal_thresholds(p_ca, y_ca, max_cal_fpr=max_fpr)
        out.append(_eval_row(f"{base_name}@{max_fpr:.3f}", p_su, meta, tau_hi, tau_lo, min_rrf))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--promote-meta", action="store_true", help="Collapse & promote meta_s12+fq_no_rr@0.000 to router_model.json")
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

    uniq_groups = sorted({str(g) for g in pool["group"]})
    cal_groups = set(uniq_groups[::7])
    p_cal = np.asarray([str(g) in cal_groups for g in pool["group"]], dtype=bool)
    p_tr = ~p_cal
    r5_tr, r5_cal, r5_te = r5["split"] == "train", r5["split"] == "cal", r5["split"] == "test"
    r6_tr, r6_cal, r6_te = r6["split"] == "train", r6["split"] == "cal", r6["split"] == "test"

    def _cat(blocks: list[tuple[np.ndarray, ...]]) -> tuple[np.ndarray, ...]:
        return (
            np.vstack([b[0] for b in blocks]),
            np.concatenate([b[1] for b in blocks]),
            _norm_rows(np.vstack([b[2] for b in blocks])),
            _norm_rows(np.vstack([b[3] for b in blocks])),
            np.concatenate([b[4] for b in blocks]),
        )

    x12_tr, rr_tr, q_tr, d_tr, y_tr = _cat([
        (pool["x12"][p_tr], pool["rerank"][p_tr], pool["emb"][p_tr], pool["doc_emb"][p_tr], pool["y"].astype(int)[p_tr]),
        (dev_exp["x12"], dev_exp["rerank"], dev_exp["emb"], dev_exp["doc_emb"], dev_exp["y"].astype(int)),
        (r5["x12"][r5_tr], r5["rerank"][r5_tr], r5["emb"][r5_tr], r5["doc_emb"][r5_tr], _real_y_e2e(r5, r5_tr)),
        (r6["x12"][r6_tr], r6["rerank"][r6_tr], r6["emb"][r6_tr], r6["doc_emb"][r6_tr], _real_y_e2e(r6, r6_tr)),
    ])
    g_tr = np.concatenate([
        np.asarray([f"p_{g}" for g in pool["group"][p_tr]], dtype=object),
        np.asarray([f"d_{g}" for g in dev_exp["group"]], dtype=object),
        np.asarray([f"r5_{i}" for i in r5["id"][r5_tr]], dtype=object),
        np.asarray([f"r6_{i}" for i in r6["id"][r6_tr]], dtype=object),
    ])
    x12_ca, rr_ca, q_ca, d_ca, y_ca = _cat([
        (pool["x12"][p_cal], pool["rerank"][p_cal], pool["emb"][p_cal], pool["doc_emb"][p_cal], pool["y"].astype(int)[p_cal]),
        (so_cal["x12"], so_cal["rerank"], so_cal["emb"], so_cal["doc_emb"], so_cal["y"].astype(int)),
        (r5["x12"][r5_cal], r5["rerank"][r5_cal], r5["emb"][r5_cal], r5["doc_emb"][r5_cal], _real_y_e2e(r5, r5_cal)),
        (r6["x12"][r6_cal], r6["rerank"][r6_cal], r6["emb"][r6_cal], r6["doc_emb"][r6_cal], _real_y_e2e(r6, r6_cal)),
    ])
    suites = {
        "r6": (r6["x12"][r6_te], r6["rerank"][r6_te], _norm_rows(r6["emb"][r6_te]), _norm_rows(r6["doc_emb"][r6_te])),
        "r5": (r5["x12"][r5_te], r5["rerank"][r5_te], _norm_rows(r5["emb"][r5_te]), _norm_rows(r5["doc_emb"][r5_te])),
        "so": (so_hold["x12"], so_hold["rerank"], _norm_rows(so_hold["emb"]), _norm_rows(so_hold["doc_emb"])),
        "adv": (adv["x12"], adv["rerank"], _norm_rows(adv["emb"]), _norm_rows(adv["doc_emb"])),
        "hard": (hard["x12"], hard["rerank"], _norm_rows(hard["emb"]), _norm_rows(hard["doc_emb"])),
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
    rows: list[dict[str, Any]] = []

    # 0. Current shipped v7 baseline
    arb = SREJevArbiter(model_path=MODEL_PATH, exemplar_memory=None)
    art = JevModelArtifact.from_dict(json.loads(MODEL_PATH.read_text(encoding="utf-8")))
    p7: dict[str, np.ndarray] = {}
    for k, (xm, _, qm, dm) in suites.items():
        tops = r6["top1_source"][r6_te] if k == "r6" else r5["top1_source"][r5_te] if k == "r5" else {"so": so_hold, "adv": adv, "hard": hard}[k]["top1_source"]
        svcs = r6["service"][r6_te] if k == "r6" else r5["service"][r5_te] if k == "r5" else {"so": so_hold, "adv": adv, "hard": hard}[k]["service"]
        p7[k] = np.asarray([
            arb.route(qm[i], RetrievalSignals(
                top1_rrf=float(xm[i][0]), top2_rrf=float(xm[i][1]), rrf_margin=float(xm[i][2]),
                top1_dense_sim=float(xm[i][3]), bm25_hit=float(xm[i][4]), service_match=float(xm[i][5]),
                has_fatal_keyword=float(xm[i][6]), has_exception_token=float(xm[i][7]),
                service_mismatch=float(xm[i][8]), bm25_is_top1=float(xm[i][9]), telemetry_grounded=float(xm[i][10]),
                top1_top2_dense_margin=float(xm[i][11]),
            ), top_source=Path(str(tops[i])).name, detected_service=str(svcs[i]), doc_embedding=dm[i]).confidence
            for i in range(len(xm))
        ], dtype=np.float64)
    rows.append(_eval_row("v7_prod (full_q_no_rr_mlp32)", p7, meta, float(art.tau_hi), float(art.tau_lo), min_rrf))

    # Build generic scalar heads (s12 & s13)
    sc12 = StandardScaler().fit(x12_tr)
    m_s12, _, _ = _fit_lr_oof(sc12.transform(x12_tr), y_tr, g_tr, (0.05, 0.2, 1.0, 3.0))
    l_s12_ca = m_s12.decision_function(sc12.transform(x12_ca))
    l_s12_su = {k: m_s12.decision_function(sc12.transform(suites[k][0])) for k in suites}

    x13_tr = np.column_stack([x12_tr, rr_tr])
    x13_ca = np.column_stack([x12_ca, rr_ca])
    sc13 = StandardScaler().fit(x13_tr)
    m_s13, _, _ = _fit_lr_oof(sc13.transform(x13_tr), y_tr, g_tr, (0.05, 0.2, 1.0, 3.0))
    l_s13_ca = m_s13.decision_function(sc13.transform(x13_ca))
    l_s13_su = {k: m_s13.decision_function(sc13.transform(np.column_stack([suites[k][0], suites[k][1]]))) for k in suites}

    # Build uncompressed full_q_no_rr_lr head (for 2-logit meta-LR)
    fq_tr = np.hstack([q_tr * 10.0, (q_tr * d_tr) * 10.0, np.abs(q_tr - d_tr) * 10.0, sc12.transform(x12_tr)])
    fq_ca = np.hstack([q_ca * 10.0, (q_ca * d_ca) * 10.0, np.abs(q_ca - d_ca) * 10.0, sc12.transform(x12_ca)])
    m_fq, _, _ = _fit_lr_oof(fq_tr, y_tr, g_tr, (0.005, 0.02, 0.08))
    l_fq_ca = m_fq.decision_function(fq_ca)
    l_fq_su = {
        k: m_fq.decision_function(np.hstack([suites[k][2] * 10.0, (suites[k][2] * suites[k][3]) * 10.0, np.abs(suites[k][2] - suites[k][3]) * 10.0, sc12.transform(suites[k][0])]))
        for k in suites
    }

    # Idea #1: SVD/PCA compressed pair block (fit STRICTLY on train!)
    svd_logits: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    pair_tr = np.hstack([q_tr, q_tr * d_tr, np.abs(q_tr - d_tr)])
    pair_ca = np.hstack([q_ca, q_ca * d_ca, np.abs(q_ca - d_ca)])
    for k_dim in (64, 128):
        svd = TruncatedSVD(n_components=k_dim, random_state=42).fit(pair_tr)
        Z_tr = svd.transform(pair_tr)
        Z_ca = svd.transform(pair_ca)
        sc_z = StandardScaler().fit(Z_tr)
        Xc_tr = np.hstack([sc_z.transform(Z_tr), sc12.transform(x12_tr)])
        Xc_ca = np.hstack([sc_z.transform(Z_ca), sc12.transform(x12_ca)])
        Xc_su = {
            k: np.hstack([
                sc_z.transform(svd.transform(np.hstack([suites[k][2], suites[k][2] * suites[k][3], np.abs(suites[k][2] - suites[k][3])]))),
                sc12.transform(suites[k][0]),
            ])
            for k in suites
        }
        m_lr, _, _ = _fit_lr_oof(Xc_tr, y_tr, g_tr, (0.01, 0.05, 0.2, 1.0))
        l_lr_ca = m_lr.decision_function(Xc_ca)
        l_lr_su = {k: m_lr.decision_function(Xc_su[k]) for k in suites}
        _report_model(f"svd{k_dim}_no_rr_lr", l_lr_ca, l_lr_su, y_ca, meta, min_rrf, rows)
        svd_logits[f"svd{k_dim}"] = (l_lr_ca, l_lr_su)

        m_mlp = MLPClassifier(hidden_layer_sizes=(32,), activation="relu", alpha=10.0, max_iter=500, early_stopping=False, random_state=42).fit(Xc_tr, y_tr)
        p_c = np.clip(m_mlp.predict_proba(Xc_ca)[:, 1], 1e-6, 1.0 - 1e-6)
        l_m_ca = np.log(p_c / (1.0 - p_c))
        l_m_su = {k: np.log(np.clip(m_mlp.predict_proba(Xc_su[k])[:, 1], 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(m_mlp.predict_proba(Xc_su[k])[:, 1], 1e-6, 1.0 - 1e-6))) for k in suites}
        _report_model(f"svd{k_dim}_no_rr_mlp32", l_m_ca, l_m_su, y_ca, meta, min_rrf, rows)

    # Idea #2: 2-logit meta-LR ensemble calibrated strictly on cal!
    meta_pairs = [
        ("meta_s12+fq_no_rr", l_s12_ca, l_s12_su, l_fq_ca, l_fq_su),
        ("meta_s12+svd64_no_rr", l_s12_ca, l_s12_su, svd_logits["svd64"][0], svd_logits["svd64"][1]),
        ("meta_s12+svd128_no_rr", l_s12_ca, l_s12_su, svd_logits["svd128"][0], svd_logits["svd128"][1]),
        ("meta_s13+fq_rr", l_s13_ca, l_s13_su, l_fq_ca, l_fq_su),
        ("meta_s13+svd64_rr", l_s13_ca, l_s13_su, svd_logits["svd64"][0], svd_logits["svd64"][1]),
        ("meta_s13+v7prod_rr", l_s13_ca, l_s13_su, np.log(np.clip(p7["r6"], 1e-6, 1-1e-6)), {}),  # skipped placeholder
    ]
    meta_artifacts: dict[str, tuple[LogisticRegression, np.ndarray, np.ndarray, float, float]] = {}
    for mname, a_ca, a_su, b_ca, b_su in meta_pairs[:-1]:
        M_ca = np.column_stack([a_ca, b_ca])
        # Fit 2-logit meta-LR strictly on cal split.
        meta_lr = LogisticRegression(C=1.0, max_iter=1000).fit(M_ca, y_ca)
        l_meta_ca = meta_lr.decision_function(M_ca)
        l_meta_su = {k: meta_lr.decision_function(np.column_stack([a_su[k], b_su[k]])) for k in suites}
        pa, pb = _fit_platt(l_meta_ca, y_ca)
        _report_model(mname, l_meta_ca, l_meta_su, y_ca, meta, min_rrf, rows)
        if mname == "meta_s12+fq_no_rr":
            meta_artifacts[mname] = (meta_lr, l_meta_ca, l_meta_su["r6"], pa, pb)

    if args.promote_meta:
        meta_lr, l_meta_ca, l_meta_r6, pa, pb = meta_artifacts["meta_s12+fq_no_rr"]
        a1, a2 = float(meta_lr.coef_[0][0]), float(meta_lr.coef_[0][1])
        b_meta = float(meta_lr.intercept_[0])
        # Collapse a1*(w12 @ sc12(x) + b12) + a2*(wfq @ sc_fq(x) + bfq) + b_meta into ONE linear artifact!
        n_emb = 3 * dim
        w_s12 = np.asarray(m_s12.coef_[0], dtype=np.float64)
        b_s12 = float(m_s12.intercept_[0])
        w_fq = np.asarray(m_fq.coef_[0], dtype=np.float64)
        b_fq = float(m_fq.intercept_[0])
        w_combined = w_fq * a2
        w_combined[n_emb:] += w_s12 * a1
        b_combined = a1 * b_s12 + a2 * b_fq + b_meta

        mean = np.concatenate([np.zeros(n_emb, dtype=np.float32), sc12.mean_.astype(np.float32)])
        scale = np.concatenate([np.full(n_emb, 0.1, dtype=np.float32), np.where(sc12.scale_ < 1e-8, 1.0, sc12.scale_).astype(np.float32)])
        p_ca = _apply_platt(l_meta_ca, pa, pb)
        tau_hi, tau_lo, cal_fpr = select_conformal_thresholds(p_ca, y_ca, max_cal_fpr=0.0)
        cal_neg = int(np.sum(y_ca == 0))
        cal_u95 = clopper_pearson_upper_95(int(round(cal_fpr * cal_neg)), cal_neg)

        art_v71 = JevModelArtifact(
            version="v7.1_meta_s12_fq_no_rr@0.000",
            model_type="linear",
            coef=[round(float(v), 6) for v in w_combined],
            intercept=round(float(b_combined), 6),
            platt_a=round(float(pa), 6),
            platt_b=round(float(pb), 6),
            feature_dim=int(w_combined.size),
            scaler_mean=[round(float(v), 6) for v in mean],
            scaler_scale=[round(float(v), 6) for v in scale],
            tau_hi=round(float(tau_hi), 4),
            tau_lo=round(float(tau_lo), 4),
            cal_fpr_upper_95=round(float(cal_u95), 4),
            embedding_model=settings.embedding_model,
            embedding_dim=dim,
            min_dense_margin=0.05,
            uses_reranker=False,
            pair_mode="full_q_no_rr",
            metrics={"uses_reranker": 0.0, "meta_a_s12": round(a1, 4), "meta_a_fq": round(a2, 4)},
        )
        # Verify EXACT mathematical equivalence on raw unscaled cal & r6_test before overwriting router_model.json!
        fq_ca_raw = np.hstack([q_ca, q_ca * d_ca, np.abs(q_ca - d_ca), x12_ca]).astype(np.float32)
        max_diff_cal = max(abs(art_v71.predict_proba(fq_ca_raw[i]) - float(p_ca[i])) for i in range(len(fq_ca_raw)))
        p_r6_exp = _apply_platt(l_meta_r6, pa, pb)
        fq_r6_raw = np.hstack([suites["r6"][2], suites["r6"][2] * suites["r6"][3], np.abs(suites["r6"][2] - suites["r6"][3]), suites["r6"][0]]).astype(np.float32)
        max_diff_r6 = max(abs(art_v71.predict_proba(fq_r6_raw[i]) - float(p_r6_exp[i])) for i in range(len(fq_r6_raw)))
        assert max(max_diff_cal, max_diff_r6) < 1e-3, f"Collapse mismatch: cal={max_diff_cal}, r6={max_diff_r6}"
        MODEL_PATH.write_text(json.dumps(art_v71.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"\nPROMOTED {art_v71.version} -> {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1024:.1f} KB, max_diff={max(max_diff_cal, max_diff_r6):.2e})")

    OUT_JSON.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 1), "results": rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\n=== V7.1 SVD COMPRESSION + 2-LOGIT META-LR ({time.perf_counter()-t0:.1f}s, ZERO HOLDOUT PEEK) ===")
    print(f"{'Model':30s} {'tau':>5s} | {'R6 TP/70':>8s} {'FP':>3s} {'SlB':>4s} {'PR':>5s} | {'R240':>9s} {'PR':>5s} | {'SO_625':>6s} {'PR':>4s} | {'E2E69':>6s} {'PR':>5s} | {'Adv':>5s}")
    print("-" * 124)
    for r in rows:
        print(
            f"{r['name']:30s} {r['tau_hi']:5.2f} | {r['r6']['tp']:2d}/70    {r['r6']['fp']:2d}  {r['r6']['slb_tp']:2d}   {r['r6']['pr_auc']:5.3f} | "
            f"{r['r240']['tp']:2d}/18,{r['r240']['fp']:2d}F {r['r240']['pr_auc']:5.3f} | {r['so']['neg_fp']:2d}/625 {r['so']['pr_auc']:4.2f} | "
            f"{r['e2e69']['tp']:2d}/44  {r['e2e69']['pr_auc']:5.3f} | {r['adv']['pr_auc']:5.3f}"
        )
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
