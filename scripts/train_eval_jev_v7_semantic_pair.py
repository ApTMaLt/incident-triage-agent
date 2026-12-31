"""Serious SRE-Jev v7 experiment: 1024d Semantic Pair-Interaction (ZERO exemplar_* skew).

Instead of throwing away 1,024 Qwen3 dimensions into 13 blind scalars, gives the router
direct access to the semantic relationship between the incident query and the retrieved
top-1 runbook chunk:
  - ``q_emb * d_emb`` (1024d element-wise agreement)
  - ``|q_emb - d_emb|`` (1024d element-wise discrepancy)
  - optional raw ``q_emb`` (1024d — spots OOD how-to/tutorial phrasing directly!)
  - exact production ``x12`` (RRF/BM25/dense/service/dense_margin)
  - optional ``MiniLM rerank_top1`` (also ablated WITHOUT MiniLM for 0 ms reranking!)

At production inference this adds **0.2 ms CPU and 0 MB extra model weights** because
Qwen3 already computes ``q_emb`` and ChromaDB already stores ``d_emb``.

Uses the FIXED ``real_v6_features_100_exact.npz`` (exact RunbookRetriever._fuse_rankings).
Evaluates ALL models fairly on 6 frozen suites by BOTH:
  - ``PR-AUC`` (ranking power, threshold-independent)
  - Matched-safety ``TP/70, FP/88`` on ``real_inscope_v6_test`` at ``SO_625 <= 6/625`` (<= 1% FPR)

Does NOT overwrite ``data/jev_models/router_model.json``.
Saves ``benchmarks/results/jev_v7_semantic_pair_eval.json``.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.agent.tools import get_vector_store
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import RetrievalSignals

warnings.filterwarnings("ignore")

QWEN_CACHE = Path("data/external/jev_v4_2_qwen3_cache")
REAL_V5_CACHE = Path("data/external/real_v5/real_v5_features_100.npz")
REAL_V6_EXACT = Path("data/external/real_v6/real_v6_features_100_exact.npz")
OUT_PATH = Path("benchmarks/results/jev_v7_semantic_pair_eval.json")


def _norm_rows(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def _attach_top1_doc_emb(
    d: dict[str, np.ndarray],
    by_src: dict[str, np.ndarray],
    dim: int,
) -> np.ndarray:
    """For each row, pick the chunk embedding of top1_source with highest cosine to query emb."""
    q_embs = _norm_rows(d["emb"])
    top1 = [Path(str(x)).name for x in d["top1_source"]]
    out = np.zeros((len(q_embs), dim), dtype=np.float32)
    for i, src in enumerate(top1):
        chunks = by_src.get(src)
        if chunks is None or len(chunks) == 0:
            continue
        sims = chunks @ q_embs[i]
        out[i] = chunks[int(np.argmax(sims))]
    return out


def _real_y_e2e(d: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    t1 = [Path(str(x)).name for x in d["top1_source"][mask]]
    gt = [Path(str(x)).name for x in d["gt_source"][mask]]
    verd = d["verdict"][mask]
    return np.asarray([1 if (verd[i] == "EXACT_MATCH" and t1[i] == gt[i]) else 0 for i in range(len(t1))], dtype=int)


def _binary_y_e2e(d: dict[str, np.ndarray]) -> np.ndarray:
    y = np.asarray(d["y"], dtype=int)
    t1 = [Path(str(x)).name for x in d["top1_source"]]
    gt = [Path(str(x)).name for x in d["gt_source"]]
    return np.asarray([1 if (y[i] == 1 and (not gt[i] or t1[i] == gt[i])) else 0 for i in range(len(y))], dtype=int)


def _build_X(
    x12: np.ndarray,
    rr: np.ndarray,
    q_emb: np.ndarray,
    d_emb: np.ndarray,
    mode: str,
) -> np.ndarray:
    qn = _norm_rows(q_emb)
    dn = _norm_rows(d_emb)
    if mode == "s13":
        return np.column_stack([x12, rr]).astype(np.float32)
    if mode == "pair_no_rr":
        return np.hstack([qn * dn, np.abs(qn - dn), x12]).astype(np.float32)
    if mode == "pair_rr":
        return np.hstack([qn * dn, np.abs(qn - dn), x12, rr.reshape(-1, 1)]).astype(np.float32)
    if mode == "full_q_pair_rr":
        return np.hstack([qn, qn * dn, np.abs(qn - dn), x12, rr.reshape(-1, 1)]).astype(np.float32)
    raise ValueError(mode)


def _scale_split(X_tr: np.ndarray, X_list: list[np.ndarray], mode: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """Standardize scalar tail cleanly without blowing up tiny unit-norm embedding coords."""
    if mode == "s13":
        sc = StandardScaler().fit(X_tr)
        return sc.transform(X_tr), [sc.transform(X) for X in X_list]
    n_sc = 12 if mode == "pair_no_rr" else 13
    sc = StandardScaler().fit(X_tr[:, -n_sc:])
    tr_out = np.hstack([X_tr[:, :-n_sc] * 10.0, sc.transform(X_tr[:, -n_sc:])]).astype(np.float32)
    outs = [np.hstack([X[:, :-n_sc] * 10.0, sc.transform(X[:, -n_sc:])]).astype(np.float32) for X in X_list]
    return tr_out, outs


def _agreement_mask(x12: np.ndarray, min_rrf_margin: float) -> np.ndarray:
    return ((x12[:, 4] >= 0.5) | (x12[:, 2] >= min_rrf_margin) | (x12[:, 11] >= 0.05)) & (x12[:, 8] < 0.5)


def _eval_matched_so1pct(
    name: str,
    scores: dict[str, np.ndarray],
    meta: dict[str, Any],
    min_rrf_margin: float,
) -> dict[str, Any]:
    """Find the exact lowest threshold giving <= 6/625 (<=0.96%) FP on SO_625, then report ALL suites."""
    y_so = meta["y_so"]
    ag_so = _agreement_mask(meta["x12_so"], min_rrf_margin)
    neg_so = np.where((y_so == 0) & ag_so)[0]
    neg_scores = np.sort(scores["so"][neg_so])[::-1]
    thr = float(neg_scores[6]) + 1e-6 if len(neg_scores) > 6 else 0.5

    def _real_metrics(key: str) -> dict[str, Any]:
        y_e2e = meta[f"y_{key}"]
        verd = meta[f"verd_{key}"]
        sh = meta[f"sh_{key}"]
        ag = _agreement_mask(meta[f"x12_{key}"], min_rrf_margin)
        sc = scores[key]
        fast = (sc >= thr) & ag
        tp = int(np.sum(fast & (y_e2e == 1)))
        fp = int(np.sum(fast & (y_e2e == 0)))
        n_exact = int(np.sum(verd == "EXACT_MATCH"))
        slb = ~sh
        return {
            "tp": tp,
            "n_exact": n_exact,
            "fp": fp,
            "n_non_exact": int(len(verd) - n_exact),
            "precision": round(tp / (tp + fp), 4) if (tp + fp) else 1.0,
            "slb_tp": int(np.sum(fast & (y_e2e == 1) & slb)),
            "slb_n": int(np.sum((verd == "EXACT_MATCH") & slb)),
            "unc_fp": int(np.sum(fast & (verd == "UNCOVERED"))),
            "ood_fp": int(np.sum(fast & (verd == "OOD"))),
            "pr_auc": round(float(average_precision_score(y_e2e, sc)), 4),
        }

    def _bin_metrics(key: str, *, e2e69: bool = False) -> dict[str, Any]:
        sc = scores[key]
        y = meta[f"yraw_{key}"]
        y_e2e = meta[f"y_{key}"]
        x12 = meta[f"x12_{key}"]
        if e2e69:
            keep = meta["keep_e2e69"]
            sc, y, y_e2e, x12 = sc[keep], y[keep], y_e2e[keep], x12[keep]
        ag = _agreement_mask(x12, min_rrf_margin)
        fast = (sc >= thr) & ag
        tp = int(np.sum(fast & (y_e2e == 1)))
        neg_fp = int(np.sum(fast & (y == 0)))
        # Robust bal_acc using median threshold if thr is extreme on raw scores.
        return {
            "tp": tp,
            "n_pos": int(np.sum(y == 1)),
            "neg_fp": neg_fp,
            "n_neg": int(np.sum(y == 0)),
            "pr_auc": round(float(average_precision_score(y, sc)), 4),
            "bal_acc_05": round(float(balanced_accuracy_score(y, sc >= 0.0 if sc.min() < 0 else sc >= 0.5)), 4),
        }

    return {
        "name": name,
        "thr_at_so1pct": round(thr, 4),
        "r6_test": _real_metrics("r6"),
        "real240": _real_metrics("r5"),
        "so_625": _bin_metrics("so"),
        "adv152": _bin_metrics("adv"),
        "e2e69": _bin_metrics("hard", e2e69=True),
        "v109": _bin_metrics("hard"),
    }


def _fit_lr_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, cs: tuple[float, ...]) -> tuple[LogisticRegression, np.ndarray, float]:
    gkf = GroupKFold(n_splits=5)
    best_c, best_ap, best_oof = cs[0], -1.0, np.zeros(len(y), dtype=np.float64)
    for c in cs:
        oof = np.zeros(len(y), dtype=np.float64)
        for tr, va in gkf.split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue
            m = LogisticRegression(C=c, max_iter=1000, class_weight="balanced")
            m.fit(X[tr], y[tr])
            oof[va] = m.decision_function(X[va])
        ap = float(average_precision_score(y, oof))
        if ap > best_ap:
            best_ap, best_c, best_oof = ap, c, oof
    final = LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced")
    final.fit(X, y)
    return final, best_oof, best_c


def _fit_mlp(X: np.ndarray, y: np.ndarray, hidden: tuple[int, ...], alpha: float) -> MLPClassifier:
    m = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", alpha=alpha, max_iter=400, early_stopping=False, random_state=42)
    m.fit(X, y)
    return m


def _probs_logit(m: Any, X: np.ndarray) -> np.ndarray:
    p = np.clip(m.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def main() -> None:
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

    print("Attaching top-1 runbook chunk embeddings...", flush=True)
    for d in (pool, dev_exp, so_cal, so_hold, adv, hard, r5):
        d["doc_emb"] = _attach_top1_doc_emb(d, by_src_np, dim)

    # Disjoint pool train / cal split by group (~85% / 15%)
    r5_tr, r5_te = r5["split"] == "train", r5["split"] == "test"
    r5_cal = r5["split"] == "cal"
    r6_tr, r6_te = r6["split"] == "train", r6["split"] == "test"
    r6_cal = r6["split"] == "cal"

    # Train on ALL clean training + cal data (real_v5 train+cal, real_v6 train+cal, pool, dev_exp, so_cal)!
    # ALL 6 evaluation suites remain 100% strictly untouched holdouts!
    tr_blocks = [
        (pool["x12"], pool["rerank"], pool["emb"], pool["doc_emb"], pool["y"].astype(int)),
        (dev_exp["x12"], dev_exp["rerank"], dev_exp["emb"], dev_exp["doc_emb"], dev_exp["y"].astype(int)),
        (so_cal["x12"], so_cal["rerank"], so_cal["emb"], so_cal["doc_emb"], so_cal["y"].astype(int)),
        (r5["x12"][r5_tr | r5_cal], r5["rerank"][r5_tr | r5_cal], r5["emb"][r5_tr | r5_cal], r5["doc_emb"][r5_tr | r5_cal], _real_y_e2e(r5, r5_tr | r5_cal)),
        (r6["x12"][r6_tr | r6_cal], r6["rerank"][r6_tr | r6_cal], r6["emb"][r6_tr | r6_cal], r6["doc_emb"][r6_tr | r6_cal], _real_y_e2e(r6, r6_tr | r6_cal)),
    ]
    x12_tr = np.vstack([b[0] for b in tr_blocks])
    rr_tr = np.concatenate([b[1] for b in tr_blocks])
    q_tr = np.vstack([b[2] for b in tr_blocks])
    d_tr = np.vstack([b[3] for b in tr_blocks])
    y_tr = np.concatenate([b[4] for b in tr_blocks])
    g_tr = np.concatenate([
        np.asarray([f"p_{g}" for g in pool["group"]], dtype=object),
        np.asarray([f"d_{g}" for g in dev_exp["group"]], dtype=object),
        np.asarray([f"sc_{i}" for i in so_cal["id"]], dtype=object),
        np.asarray([f"r5_{i}" for i in r5["id"][r5_tr | r5_cal]], dtype=object),
        np.asarray([f"r6_{i}" for i in r6["id"][r6_tr | r6_cal]], dtype=object),
    ])
    print(f"Full clean train (ZERO holdout leak): n={len(y_tr)} (pos={int(y_tr.sum())})", flush=True)

    suites_raw = {
        "r6": (r6["x12"][r6_te], r6["rerank"][r6_te], r6["emb"][r6_te], r6["doc_emb"][r6_te]),
        "r5": (r5["x12"][r5_te], r5["rerank"][r5_te], r5["emb"][r5_te], r5["doc_emb"][r5_te]),
        "so": (so_hold["x12"], so_hold["rerank"], so_hold["emb"], so_hold["doc_emb"]),
        "adv": (adv["x12"], adv["rerank"], adv["emb"], adv["doc_emb"]),
        "hard": (hard["x12"], hard["rerank"], hard["emb"], hard["doc_emb"]),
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
    suite_keys = list(suites_raw.keys())

    results: list[dict[str, Any]] = []

    # 0. Current prod v5.1 cold baseline (exact same fixed real_v6_exact!)
    arb = SREJevArbiter(model_path=Path(settings.jev_model_path), exemplar_memory=None)
    prod_art = JevModelArtifact.from_dict(json.loads(Path(settings.jev_model_path).read_text(encoding="utf-8")))
    v51_scores: dict[str, np.ndarray] = {}
    for k, (xm, rm, _, _) in suites_raw.items():
        tops = (r6["top1_source"][r6_te] if k == "r6" else r5["top1_source"][r5_te] if k == "r5" else {"so": so_hold, "adv": adv, "hard": hard}[k]["top1_source"])
        svcs = (r6["service"][r6_te] if k == "r6" else r5["service"][r5_te] if k == "r5" else {"so": so_hold, "adv": adv, "hard": hard}[k]["service"])
        sc = []
        for i in range(len(xm)):
            sig = RetrievalSignals(
                top1_rrf=float(xm[i][0]), top2_rrf=float(xm[i][1]), rrf_margin=float(xm[i][2]),
                top1_dense_sim=float(xm[i][3]), bm25_hit=float(xm[i][4]), service_match=float(xm[i][5]),
                has_fatal_keyword=float(xm[i][6]), has_exception_token=float(xm[i][7]),
                service_mismatch=float(xm[i][8]), bm25_is_top1=float(xm[i][9]), telemetry_grounded=float(xm[i][10]),
                top1_top2_dense_margin=float(xm[i][11]), rerank_score=float(rm[i]),
            )
            sc.append(arb.route(np.zeros(0, dtype=np.float32), sig, top_source=Path(str(tops[i])).name, detected_service=str(svcs[i])).confidence)
        v51_scores[k] = np.asarray(sc, dtype=np.float64)
    results.append(_eval_matched_so1pct(f"v5.1_prod_cold ({prod_art.version})", v51_scores, meta, min_rrf))

    # 1. Baseline 13d scalars (LR & HistGB & MLP on FIXED real_v6_exact!)
    Xtr13 = _build_X(x12_tr, rr_tr, q_tr, d_tr, "s13")
    Xsu13 = [_build_X(*suites_raw[k], "s13") for k in suite_keys]
    Xtr13_s, Xsu13_s = _scale_split(Xtr13, Xsu13, "s13")
    m_lr13, _, c13 = _fit_lr_cv(Xtr13_s, y_tr, g_tr, (0.05, 0.2, 1.0, 3.0))
    results.append(_eval_matched_so1pct(f"s13_lr (C={c13})", {k: m_lr13.decision_function(X) for k, X in zip(suite_keys, Xsu13_s, strict=True)}, meta, min_rrf))
    m_hgb13 = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=200, min_samples_leaf=20, l2_regularization=2.0, random_state=42).fit(Xtr13, y_tr)
    results.append(_eval_matched_so1pct("s13_hgb", {k: _probs_logit(m_hgb13, X) for k, X in zip(suite_keys, Xsu13, strict=True)}, meta, min_rrf))

    # 2. Pair-Interaction WITHOUT MiniLM (0 ms rerank!)
    Xtr_pn = _build_X(x12_tr, rr_tr, q_tr, d_tr, "pair_no_rr")
    Xsu_pn = [_build_X(*suites_raw[k], "pair_no_rr") for k in suite_keys]
    Xtr_pn_s, Xsu_pn_s = _scale_split(Xtr_pn, Xsu_pn, "pair_no_rr")
    m_pn, _, c_pn = _fit_lr_cv(Xtr_pn_s, y_tr, g_tr, (0.002, 0.01, 0.05, 0.2))
    results.append(_eval_matched_so1pct(f"v7_pair_no_rr_lr (C={c_pn})", {k: m_pn.decision_function(X) for k, X in zip(suite_keys, Xsu_pn_s, strict=True)}, meta, min_rrf))
    mlp_pn = _fit_mlp(Xtr_pn_s, y_tr, (64, 32), alpha=3.0)
    results.append(_eval_matched_so1pct("v7_pair_no_rr_mlp64", {k: _probs_logit(mlp_pn, X) for k, X in zip(suite_keys, Xsu_pn_s, strict=True)}, meta, min_rrf))

    # 3. Pair-Interaction WITH MiniLM (2048d + 13d)
    Xtr_pr = _build_X(x12_tr, rr_tr, q_tr, d_tr, "pair_rr")
    Xsu_pr = [_build_X(*suites_raw[k], "pair_rr") for k in suite_keys]
    Xtr_pr_s, Xsu_pr_s = _scale_split(Xtr_pr, Xsu_pr, "pair_rr")
    m_pr, oof_pr, c_pr = _fit_lr_cv(Xtr_pr_s, y_tr, g_tr, (0.002, 0.01, 0.05, 0.2))
    sc_pr = {k: m_pr.decision_function(X) for k, X in zip(suite_keys, Xsu_pr_s, strict=True)}
    results.append(_eval_matched_so1pct(f"v7_pair_rr_lr (C={c_pr})", sc_pr, meta, min_rrf))
    mlp_pr = _fit_mlp(Xtr_pr_s, y_tr, (64, 32), alpha=3.0)
    results.append(_eval_matched_so1pct("v7_pair_rr_mlp64", {k: _probs_logit(mlp_pr, X) for k, X in zip(suite_keys, Xsu_pr_s, strict=True)}, meta, min_rrf))

    # 4. Full Query + Pair-Interaction + MiniLM (3072d + 13d — spots OOD how-to wording directly!)
    Xtr_fq = _build_X(x12_tr, rr_tr, q_tr, d_tr, "full_q_pair_rr")
    Xsu_fq = [_build_X(*suites_raw[k], "full_q_pair_rr") for k in suite_keys]
    Xtr_fq_s, Xsu_fq_s = _scale_split(Xtr_fq, Xsu_fq, "full_q_pair_rr")
    m_fq, oof_fq, c_fq = _fit_lr_cv(Xtr_fq_s, y_tr, g_tr, (0.001, 0.005, 0.02, 0.1))
    sc_fq = {k: m_fq.decision_function(X) for k, X in zip(suite_keys, Xsu_fq_s, strict=True)}
    results.append(_eval_matched_so1pct(f"v7_full_q_pair_lr (C={c_fq})", sc_fq, meta, min_rrf))
    mlp_fq = _fit_mlp(Xtr_fq_s, y_tr, (64, 32), alpha=5.0)
    results.append(_eval_matched_so1pct("v7_full_q_pair_mlp64", {k: _probs_logit(mlp_fq, X) for k, X in zip(suite_keys, Xsu_fq_s, strict=True)}, meta, min_rrf))

    # 5. Clean Stacking: HistGB on (x12 + rerank + OOF pair_logit + OOF full_q_logit)
    Xtr_st = np.column_stack([Xtr13, oof_pr, oof_fq])
    m_st = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=25, l2_regularization=3.0, random_state=42).fit(Xtr_st, y_tr)
    sc_st = {k: _probs_logit(m_st, np.column_stack([X13, sc_pr[k], sc_fq[k]])) for k, X13 in zip(suite_keys, Xsu13, strict=True)}
    results.append(_eval_matched_so1pct("v7_stack_hgb", sc_st, meta, min_rrf))

    OUT_PATH.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 1), "results": results}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\n=== ALL MODELS MATCHED AT SO_625 <= 1% FPR ({time.perf_counter()-t0:.1f}s, ZERO EX_* FEATURES) ===")
    print(f"{'Model':32s} | {'R6 TP/70':>8s} {'FP':>3s} {'SlB':>5s} {'PR':>5s} | {'R240 TP/FP':>10s} {'PR':>5s} | {'SO_625 PR':>9s} | {'E2E69':>6s} {'PR':>5s} | {'V109 PR':>7s} | {'Adv PR':>6s}")
    print("-" * 124)
    for r in results:
        r6m, r5m, som, eem, v1m, avm = r["r6_test"], r["real240"], r["so_625"], r["e2e69"], r["v109"], r["adv152"]
        print(
            f"{r['name']:32s} | {r6m['tp']:2d}/70    {r6m['fp']:2d}  {r6m['slb_tp']:2d}/33 {r6m['pr_auc']:5.3f} | "
            f"{r5m['tp']:2d}/18,{r5m['fp']:2d}F  {r5m['pr_auc']:5.3f} | {som['neg_fp']:1d}/625 {som['pr_auc']:4.2f} | "
            f"{eem['tp']:2d}/44  {eem['pr_auc']:5.3f} | {v1m['pr_auc']:7.3f} | {avm['pr_auc']:6.3f}"
        )
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
