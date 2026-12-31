"""Strict leak-free cal-split shootout & promotion script for SRE-Jev v7 (1024d pair-interaction).

Splits:
  - train: pool_tr + dev_exp + real_v5_train + real_v6_train  (ZERO cal, ZERO holdouts!)
  - cal:   pool_cal + so_cal + real_v5_cal + real_v6_cal      (Platt + conformal tau_hi/tau_lo)
  - test (strictly untouched): real_inscope_v6_test (n=158, 70 EXACT), Real240 (n=240),
                               SO_625 (625 neg), Adv152 (n=152), E2E69 (n=69), V109 (n=109)

Pass ``--promote <candidate_name>`` to serialize the winning pure-JSON artifact into
``data/jev_models/router_model.json`` (no pickle!).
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
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import RetrievalSignals
from src.jev.trainer import clopper_pearson_upper_95, select_conformal_thresholds

warnings.filterwarnings("ignore")

QWEN_CACHE = Path("data/external/jev_v4_2_qwen3_cache")
REAL_V5_CACHE = Path("data/external/real_v5/real_v5_features_100.npz")
REAL_V6_EXACT = Path("data/external/real_v6/real_v6_features_100_exact.npz")
OUT_JSON = Path("benchmarks/results/jev_v7_cal_shootout.json")
MODEL_OUT = Path("data/jev_models/router_model.json")


def _norm_rows(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def _attach_top1_doc_emb(d: dict[str, np.ndarray], by_src: dict[str, np.ndarray], dim: int) -> np.ndarray:
    q_embs = _norm_rows(d["emb"])
    top1 = [Path(str(x)).name for x in d["top1_source"]]
    out = np.zeros((len(q_embs), dim), dtype=np.float32)
    for i, src in enumerate(top1):
        chunks = by_src.get(src)
        if chunks is not None and len(chunks) > 0:
            out[i] = chunks[int(np.argmax(chunks @ q_embs[i]))]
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


def _build_X(x12: np.ndarray, rr: np.ndarray, q: np.ndarray, d: np.ndarray, mode: str) -> np.ndarray:
    qn, dn = _norm_rows(q), _norm_rows(d)
    if mode == "pair_no_rr":
        return np.hstack([qn * dn, np.abs(qn - dn), x12]).astype(np.float32)
    if mode == "full_q_no_rr":
        return np.hstack([qn, qn * dn, np.abs(qn - dn), x12]).astype(np.float32)
    if mode == "full_q_rr":
        return np.hstack([qn, qn * dn, np.abs(qn - dn), x12, rr.reshape(-1, 1)]).astype(np.float32)
    if mode == "s12":
        return x12.astype(np.float32)
    raise ValueError(mode)


def _scaler_params(X_tr: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    if mode == "s12":
        sc = StandardScaler().fit(X_tr)
        return sc.mean_.astype(np.float32), np.where(sc.scale_ < 1e-8, 1.0, sc.scale_).astype(np.float32)
    n_sc = 13 if mode == "full_q_rr" else 12
    n_emb = X_tr.shape[1] - n_sc
    sc = StandardScaler().fit(X_tr[:, -n_sc:])
    mean = np.concatenate([np.zeros(n_emb, dtype=np.float32), sc.mean_.astype(np.float32)])
    scale = np.concatenate([np.full(n_emb, 0.1, dtype=np.float32), np.where(sc.scale_ < 1e-8, 1.0, sc.scale_).astype(np.float32)])
    return mean, scale


def _apply_scaler(X: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((X - mean) / scale).astype(np.float32)


def _fit_platt(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=10.0, max_iter=1000)
    lr.fit(np.clip(logits, -30.0, 30.0).reshape(-1, 1), y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def _apply_platt(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    z = np.clip(a * np.clip(logits, -30.0, 30.0) + b, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _agreement_mask(x12: np.ndarray, min_rrf: float) -> np.ndarray:
    return ((x12[:, 4] >= 0.5) | (x12[:, 2] >= min_rrf) | (x12[:, 11] >= 0.05)) & (x12[:, 8] < 0.5)


def _eval_all(
    name: str,
    probs: dict[str, np.ndarray],
    meta: dict[str, Any],
    tau_hi: float,
    tau_lo: float,
    min_rrf: float,
    cal_fpr_u95: float,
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
            "slb_tp": int(np.sum(fast & (y_e2e == 1) & slb)), "slb_n": int(np.sum((verd == "EXACT_MATCH") & slb)),
            "unc_fp": int(np.sum(fast & (verd == "UNCOVERED"))), "ood_fp": int(np.sum(fast & (verd == "OOD"))),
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
            "fpr": round(neg_fp / max(n_neg, 1), 4), "fpr_u95": round(clopper_pearson_upper_95(neg_fp, n_neg), 4),
            "pr_auc": round(float(average_precision_score(y, sc)), 4),
            "bal_acc": round(float(balanced_accuracy_score(y, sc >= 0.5)), 4),
        }

    return {
        "name": name, "tau_hi": round(tau_hi, 4), "tau_lo": round(tau_lo, 4), "cal_fpr_u95": round(cal_fpr_u95, 4),
        "r6": _real("r6"), "r240": _real("r5"), "so": _bin("so"), "adv": _bin("adv"),
        "e2e69": _bin("hard", e2e69=True), "v109": _bin("hard"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--promote", type=str, default=None, help="Candidate name to write to data/jev_models/router_model.json")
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

    # Strict disjoint train vs cal vs untouched holdouts!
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
            np.vstack([b[2] for b in blocks]),
            np.vstack([b[3] for b in blocks]),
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
    print(f"Strict split -> train: n={len(y_tr)} ({int(y_tr.sum())}+) | cal: n={len(y_ca)} ({int(y_ca.sum())}+)", flush=True)

    suites = {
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
    rows_out: list[dict[str, Any]] = []
    artifacts: dict[str, JevModelArtifact] = {}

    # 0. Current prod v5.1 cold baseline
    arb = SREJevArbiter(model_path=MODEL_OUT, exemplar_memory=None)
    prod_art = JevModelArtifact.from_dict(json.loads(MODEL_OUT.read_text(encoding="utf-8")))
    p51: dict[str, np.ndarray] = {}
    for k, (xm, rm, _, _) in suites.items():
        tops = r6["top1_source"][r6_te] if k == "r6" else r5["top1_source"][r5_te] if k == "r5" else {"so": so_hold, "adv": adv, "hard": hard}[k]["top1_source"]
        svcs = r6["service"][r6_te] if k == "r6" else r5["service"][r5_te] if k == "r5" else {"so": so_hold, "adv": adv, "hard": hard}[k]["service"]
        p51[k] = np.asarray([
            arb.route(np.zeros(0, dtype=np.float32), RetrievalSignals(
                top1_rrf=float(xm[i][0]), top2_rrf=float(xm[i][1]), rrf_margin=float(xm[i][2]),
                top1_dense_sim=float(xm[i][3]), bm25_hit=float(xm[i][4]), service_match=float(xm[i][5]),
                has_fatal_keyword=float(xm[i][6]), has_exception_token=float(xm[i][7]),
                service_mismatch=float(xm[i][8]), bm25_is_top1=float(xm[i][9]), telemetry_grounded=float(xm[i][10]),
                top1_top2_dense_margin=float(xm[i][11]), rerank_score=float(rm[i]),
            ), top_source=Path(str(tops[i])).name, detected_service=str(svcs[i])).confidence
            for i in range(len(xm))
        ], dtype=np.float64)
    rows_out.append(_eval_all("v5.1_prod_cold", p51, meta, float(prod_art.tau_hi), float(prod_art.tau_lo), min_rrf, float(prod_art.cal_fpr_upper_95 or 0.0)))

    # 1. Train linear & 1-layer MLP candidates (ALL compatible with pure-JSON JevModelArtifact!)
    specs = [
        ("v7_pair_no_rr_lr", "pair_no_rr", "lr", False),
        ("v7_full_q_no_rr_lr", "full_q_no_rr", "lr", False),
        ("v7_pair_no_rr_mlp32", "pair_no_rr", "mlp", False),
        ("v7_full_q_no_rr_mlp32", "full_q_no_rr", "mlp", False),
        ("v7_full_q_rr_mlp32", "full_q_rr", "mlp", True),
    ]
    for base_name, mode, fam, uses_rr in specs:
        Xtr_raw = _build_X(x12_tr, rr_tr, q_tr, d_tr, mode)
        Xca_raw = _build_X(x12_ca, rr_ca, q_ca, d_ca, mode)
        mean, scale = _scaler_params(Xtr_raw, mode)
        Xtr = _apply_scaler(Xtr_raw, mean, scale)
        Xca = _apply_scaler(Xca_raw, mean, scale)
        Xsu = {k: _apply_scaler(_build_X(*suites[k], mode), mean, scale) for k in suites}

        if fam == "lr":
            gkf = GroupKFold(n_splits=5)
            best_c, best_ap = 0.02, -1.0
            for c in (0.005, 0.02, 0.08, 0.2):
                oof = np.zeros(len(y_tr), dtype=np.float64)
                for tr, va in gkf.split(Xtr, y_tr, g_tr):
                    if len(np.unique(y_tr[tr])) < 2:
                        continue
                    m = LogisticRegression(C=c, max_iter=1000, class_weight="balanced").fit(Xtr[tr], y_tr[tr])
                    oof[va] = m.decision_function(Xtr[va])
                ap = float(average_precision_score(y_tr, oof))
                if ap > best_ap:
                    best_ap, best_c = ap, c
            model = LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced").fit(Xtr, y_tr)
            l_ca = model.decision_function(Xca)
            l_su = {k: model.decision_function(Xsu[k]) for k in suites}
            coef = [round(float(v), 6) for v in model.coef_[0]]
            intercept = round(float(model.intercept_[0]), 6)
            mlp_kw: dict[str, Any] = {}
        else:
            model = MLPClassifier(hidden_layer_sizes=(32,), activation="relu", alpha=3.0, max_iter=400, early_stopping=False, random_state=42).fit(Xtr, y_tr)
            w1, w2 = model.coefs_[0], model.coefs_[1][:, 0]
            b1, b2 = model.intercepts_[0], float(model.intercepts_[1][0])
            l_ca = np.maximum(0.0, Xca @ w1 + b1) @ w2 + b2
            l_su = {k: np.maximum(0.0, Xsu[k] @ w1 + b1) @ w2 + b2 for k in suites}
            coef, intercept = [], 0.0
            mlp_kw = {
                "mlp_w1": [[round(float(v), 6) for v in row] for row in w1],
                "mlp_b1": [round(float(v), 6) for v in b1],
                "mlp_w2": [round(float(v), 6) for v in w2],
                "mlp_b2": round(b2, 6),
            }

        platt_a, platt_b = _fit_platt(l_ca, y_ca)
        p_ca = _apply_platt(l_ca, platt_a, platt_b)
        p_su = {k: _apply_platt(l_su[k], platt_a, platt_b) for k in suites}

        for max_fpr in (0.0, 0.002, 0.005):
            cname = f"{base_name}@{max_fpr:.3f}"
            tau_hi, tau_lo, cal_fpr = select_conformal_thresholds(p_ca, y_ca, max_cal_fpr=max_fpr)
            cal_neg = int(np.sum(y_ca == 0))
            cal_fp = int(round(cal_fpr * cal_neg))
            cal_u95 = clopper_pearson_upper_95(cal_fp, cal_neg)
            res = _eval_all(cname, p_su, meta, tau_hi, tau_lo, min_rrf, cal_u95)
            rows_out.append(res)
            artifacts[cname] = JevModelArtifact(
                version=cname,
                model_type="mlp" if fam == "mlp" else "linear",
                coef=coef,
                intercept=intercept,
                platt_a=round(platt_a, 6),
                platt_b=round(platt_b, 6),
                feature_dim=int(Xtr.shape[1]),
                scaler_mean=[round(float(v), 6) for v in mean],
                scaler_scale=[round(float(v), 6) for v in scale],
                tau_hi=round(float(tau_hi), 4),
                tau_lo=round(float(tau_lo), 4),
                cal_fpr_upper_95=round(cal_u95, 4),
                embedding_model=settings.embedding_model,
                embedding_dim=dim,
                min_dense_margin=0.05,
                uses_reranker=uses_rr,
                pair_mode=mode,
                metrics={
                    "uses_reranker": 1.0 if uses_rr else 0.0,
                    "r6_pr_auc": res["r6"]["pr_auc"],
                    "e2e69_tp": float(res["e2e69"]["tp"]),
                    "so_fpr": res["so"]["fpr"],
                },
                **mlp_kw,
            )

    OUT_JSON.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 1), "results": rows_out}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\n=== STRICT CAL-SPLIT SHOOTOUT ({time.perf_counter()-t0:.1f}s, ZERO PEEKING AT HOLDOUTS) ===")
    print(f"{'Model':28s} {'tau':>5s} | {'R6 TP/70':>8s} {'FP':>3s} {'SlB':>5s} {'PR':>5s} | {'R240':>9s} {'PR':>5s} | {'SO_625':>7s} {'PR':>4s} | {'E2E69':>6s} {'PR':>5s} | {'Adv PR':>6s}")
    print("-" * 124)
    for r in rows_out:
        print(
            f"{r['name']:28s} {r['tau_hi']:5.2f} | {r['r6']['tp']:2d}/70    {r['r6']['fp']:2d}  {r['r6']['slb_tp']:2d}/33 {r['r6']['pr_auc']:5.3f} | "
            f"{r['r240']['tp']:2d}/18,{r['r240']['fp']:2d}F {r['r240']['pr_auc']:5.3f} | {r['so']['neg_fp']:2d}/625  {r['so']['pr_auc']:4.2f} | "
            f"{r['e2e69']['tp']:2d}/44  {r['e2e69']['pr_auc']:5.3f} | {r['adv']['pr_auc']:6.3f}"
        )

    if args.promote:
        if args.promote not in artifacts:
            raise SystemExit(f"Unknown candidate {args.promote}; choices: {sorted(artifacts)}")
        art = artifacts[args.promote]
        MODEL_OUT.write_text(json.dumps(art.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"\nPROMOTED {args.promote} -> {MODEL_OUT} ({MODEL_OUT.stat().st_size / 1024:.1f} KB)")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
