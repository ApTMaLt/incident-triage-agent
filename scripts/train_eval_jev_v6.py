"""Train & honestly evaluate pure native cold SRE-Jev v6 (ZERO exemplar_* features).

Eliminates the v5.1 train/serve skew permanently:
  - Parametric models use ONLY cold retrieval + optional MiniLM rerank_top1 features
    (12-dim: x12, or 13-dim: x12 + rerank_top1). ZERO exemplar_* features inside the model!
  - Non-parametric ExemplarMemory kNN (sim >= 0.80) is evaluated ONLY as a separate Layer-1
    repeat cache alongside the cold router.

3-Axis Honest Evaluation:
  - Axis 1 (In-Scope Real): frozen ``real_inscope_v6_test`` (n=158, 70 EXACT_MATCH, 33 Slice B)
  - Axis 2 (Safety / OOD):  untouched ``Real240`` (n=240, 222 neg), ``SO_625`` (625 neg),
                            ``Adv152`` (n=152), ``V109`` (n=109), ``E2E69`` (n=69, EN/RU)
  - Axis 3 (Economics):     Cost-Cascade $ & latency savings at 20% / 50% / 70% in-scope mix

Also compares:
  - ``strict_rule`` deterministic baseline
  - ``v5.1_prod_cold`` (current production router_model.json fed cold (0,0,0))
  - ``LR``, ``ReLU-MLP``, and ``HistGradientBoostingClassifier`` on 12d and 13d
  - ``13d vs 14d`` (``+ rerank_margin``) ablation on ``real_v6``

Does NOT overwrite ``data/jev_models/router_model.json``.
Saves ``benchmarks/results/jev_v6_cold_eval.json``.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.exemplar_memory import ExemplarMemory, ExemplarRecord
from src.jev.features import RetrievalSignals, _canonical_service
from src.jev.trainer import clopper_pearson_upper_95, select_conformal_thresholds

QWEN_CACHE = Path("data/external/jev_v4_2_qwen3_cache")
REAL_V5_CACHE = Path("data/external/real_v5/real_v5_features_100.npz")
REAL_V6_CACHE = Path("data/external/real_v6/real_v6_features_100_rr.npz")
OUT_PATH = Path("benchmarks/results/jev_v6_cold_eval.json")


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def _real_y_e2e(d: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    t1 = [Path(str(x)).name for x in d["top1_source"][mask]]
    gt = [Path(str(x)).name for x in d["gt_source"][mask]]
    verd = d["verdict"][mask]
    return np.asarray([1 if (verd[i] == "EXACT_MATCH" and t1[i] == gt[i]) else 0 for i in range(len(t1))], dtype=int)


def _sig_from_row(x12_row: np.ndarray, rr: float) -> RetrievalSignals:
    return RetrievalSignals(
        top1_rrf=float(x12_row[0]),
        top2_rrf=float(x12_row[1]),
        rrf_margin=float(x12_row[2]),
        top1_dense_sim=float(x12_row[3]),
        bm25_hit=float(x12_row[4]),
        service_match=float(x12_row[5]),
        has_fatal_keyword=float(x12_row[6]),
        has_exception_token=float(x12_row[7]),
        service_mismatch=float(x12_row[8]),
        bm25_is_top1=float(x12_row[9]),
        telemetry_grounded=float(x12_row[10]),
        top1_top2_dense_margin=float(x12_row[11]),
        exemplar_pos_sim=0.0,
        exemplar_neg_sim=0.0,
        exemplar_margin=0.0,
        rerank_score=float(rr),
    )


def _agreement_mask(x12: np.ndarray, min_rrf_margin: float, min_dense_margin: float = 0.05) -> np.ndarray:
    rrf_margin = x12[:, 2]
    bm25_hit = x12[:, 4]
    svc_mismatch = x12[:, 8]
    dense_margin = x12[:, 11]
    agree = (bm25_hit >= 0.5) | (rrf_margin >= min_rrf_margin) | (dense_margin >= min_dense_margin)
    return agree & (svc_mismatch < 0.5)


def _fit_platt(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    clipped = np.clip(logits, -30.0, 30.0).reshape(-1, 1)
    lr = LogisticRegression(C=10.0, max_iter=1000)
    lr.fit(clipped, y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def _apply_platt(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    z = np.clip(a * np.clip(logits, -30.0, 30.0) + b, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _raw_logits(model: Any, scaler: StandardScaler | None, X: np.ndarray, family: str) -> np.ndarray:
    Xs = scaler.transform(X) if scaler is not None else X
    if family == "lr":
        return np.asarray(model.decision_function(Xs), dtype=np.float64)
    if family == "mlp":
        probs = np.clip(model.predict_proba(Xs)[:, 1], 1e-6, 1.0 - 1e-6)
        return np.log(probs / (1.0 - probs))
    probs = np.clip(model.predict_proba(Xs)[:, 1], 1e-6, 1.0 - 1e-6)
    return np.log(probs / (1.0 - probs))


def _fit_family(family: str, X_tr: np.ndarray, y_tr: np.ndarray, groups: np.ndarray, w_tr: np.ndarray | None = None) -> tuple[Any, StandardScaler | None, str]:
    if family == "lr":
        scaler = StandardScaler().fit(X_tr)
        Xs = scaler.transform(X_tr)
        gkf = GroupKFold(n_splits=5)
        best_c, best_ap = 1.0, -1.0
        for c in (0.1, 0.3, 1.0, 3.0):
            oof = np.zeros(len(y_tr), dtype=np.float64)
            for tr, va in gkf.split(Xs, y_tr, groups):
                m = LogisticRegression(C=c, max_iter=1500, class_weight="balanced")
                sw = w_tr[tr] if w_tr is not None else None
                m.fit(Xs[tr], y_tr[tr], sample_weight=sw)
                oof[va] = m.decision_function(Xs[va])
            ap = float(average_precision_score(y_tr, oof))
            if ap > best_ap:
                best_ap, best_c = ap, c
        final = LogisticRegression(C=best_c, max_iter=1500, class_weight="balanced")
        final.fit(Xs, y_tr, sample_weight=w_tr)
        return final, scaler, f"C={best_c}"
    if family == "mlp":
        scaler = StandardScaler().fit(X_tr)
        Xs = scaler.transform(X_tr)
        gkf = GroupKFold(n_splits=5)
        best_alpha, best_ap = 1.0, -1.0
        for alpha in (0.3, 1.0, 3.0):
            oof = np.zeros(len(y_tr), dtype=np.float64)
            for tr, va in gkf.split(Xs, y_tr, groups):
                m = MLPClassifier(hidden_layer_sizes=(16,), activation="relu", alpha=alpha, max_iter=1500, random_state=42)
                m.fit(Xs[tr], y_tr[tr])
                p = np.clip(m.predict_proba(Xs[va])[:, 1], 1e-6, 1.0 - 1e-6)
                oof[va] = np.log(p / (1.0 - p))
            ap = float(average_precision_score(y_tr, oof))
            if ap > best_ap:
                best_ap, best_alpha = ap, alpha
        final = MLPClassifier(hidden_layer_sizes=(16,), activation="relu", alpha=best_alpha, max_iter=1500, random_state=42)
        final.fit(Xs, y_tr)
        return final, scaler, f"alpha={best_alpha}"
    # HistGradientBoostingClassifier (native non-linear tabular trees, no scaling needed).
    gkf = GroupKFold(n_splits=5)
    best_cfg, best_ap = (3, 0.05), -1.0
    for depth, lr_rate in ((3, 0.05), (4, 0.05), (3, 0.1)):
        oof = np.zeros(len(y_tr), dtype=np.float64)
        for tr, va in gkf.split(X_tr, y_tr, groups):
            m = HistGradientBoostingClassifier(
                max_depth=depth,
                learning_rate=lr_rate,
                max_iter=150,
                min_samples_leaf=20,
                l2_regularization=2.0,
                random_state=42,
            )
            sw = w_tr[tr] if w_tr is not None else None
            m.fit(X_tr[tr], y_tr[tr], sample_weight=sw)
            p = np.clip(m.predict_proba(X_tr[va])[:, 1], 1e-6, 1.0 - 1e-6)
            oof[va] = np.log(p / (1.0 - p))
        ap = float(average_precision_score(y_tr, oof))
        if ap > best_ap:
            best_ap, best_cfg = ap, (depth, lr_rate)
    final = HistGradientBoostingClassifier(
        max_depth=best_cfg[0],
        learning_rate=best_cfg[1],
        max_iter=150,
        min_samples_leaf=20,
        l2_regularization=2.0,
        random_state=42,
    )
    final.fit(X_tr, y_tr, sample_weight=w_tr)
    return final, None, f"depth={best_cfg[0]},lr={best_cfg[1]}"


def _eval_real_suite(
    probs: np.ndarray,
    x12: np.ndarray,
    d: dict[str, np.ndarray],
    mask: np.ndarray,
    tau_hi: float,
    min_rrf_margin: float,
) -> dict[str, Any]:
    y_e2e = _real_y_e2e(d, mask)
    verd = d["verdict"][mask]
    sh = d["strict_hit"][mask].astype(bool)
    agree = _agreement_mask(x12, min_rrf_margin)
    fast = (probs >= tau_hi) & agree

    tp = int(np.sum(fast & (y_e2e == 1)))
    fp = int(np.sum(fast & (y_e2e == 0)))
    n_exact = int(np.sum(verd == "EXACT_MATCH"))
    n_non_exact = int(len(verd) - n_exact)
    slb_mask = ~sh
    slb_n_exact = int(np.sum((verd == "EXACT_MATCH") & slb_mask))
    slb_tp = int(np.sum(fast & (y_e2e == 1) & slb_mask))
    slb_fp = int(np.sum(fast & (y_e2e == 0) & slb_mask))
    unc_fp = int(np.sum(fast & (verd == "UNCOVERED")))
    ood_fp = int(np.sum(fast & (verd == "OOD")))
    part_fp = int(np.sum(fast & (verd == "PARTIAL")))
    return {
        "n": int(len(verd)),
        "tp": tp,
        "n_exact": n_exact,
        "fp": fp,
        "n_non_exact": n_non_exact,
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else 1.0,
        "recall_exact": round(tp / max(n_exact, 1), 4),
        "fpr_non_exact": round(fp / max(n_non_exact, 1), 4),
        "fpr_u95": round(clopper_pearson_upper_95(fp, n_non_exact), 4),
        "pr_auc": round(float(average_precision_score(y_e2e, probs)), 4),
        "brier": round(float(brier_score_loss(y_e2e, probs)), 4),
        "slice_a_tp": int(np.sum(fast & (y_e2e == 1) & sh)),
        "slice_a_fp": int(np.sum(fast & (y_e2e == 0) & sh)),
        "slice_b_tp": slb_tp,
        "slice_b_n_exact": slb_n_exact,
        "slice_b_fp": slb_fp,
        "partial_fp": part_fp,
        "uncovered_fp": unc_fp,
        "ood_fp": ood_fp,
    }


def _eval_binary_suite(
    probs: np.ndarray,
    x12: np.ndarray,
    d: dict[str, np.ndarray],
    tau_hi: float,
    min_rrf_margin: float,
    *,
    is_e2e69: bool = False,
) -> dict[str, Any]:
    y = np.asarray(d["y"], dtype=int)
    t1 = [Path(str(x)).name for x in d["top1_source"]]
    gt = [Path(str(x)).name for x in d["gt_source"]]
    kinds = [str(x) for x in d["kind"]]
    non_ascii = np.asarray(d["non_ascii"], dtype=bool)
    if is_e2e69:
        keep = np.asarray([not (y[i] == 0 and kinds[i] == "same_service_hard_negative") for i in range(len(y))], dtype=bool)
    else:
        keep = np.ones(len(y), dtype=bool)
    probs, x12, y, non_ascii = probs[keep], x12[keep], y[keep], non_ascii[keep]
    t1 = [t1[i] for i in range(len(keep)) if keep[i]]
    gt = [gt[i] for i in range(len(keep)) if keep[i]]
    y_e2e = np.asarray([1 if (y[i] == 1 and t1[i] == gt[i]) else 0 for i in range(len(y))], dtype=int)
    agree = _agreement_mask(x12, min_rrf_margin)
    fast = (probs >= tau_hi) & agree
    tp = int(np.sum(fast & (y_e2e == 1)))
    fp = int(np.sum(fast & (y_e2e == 0)))
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    neg_fp = int(np.sum(fast & (y == 0)))
    return {
        "n": int(len(y)),
        "tp": tp,
        "n_pos": n_pos,
        "fp": fp,
        "neg_fp": neg_fp,
        "n_neg": n_neg,
        "fpr": round(neg_fp / max(n_neg, 1), 4),
        "fpr_u95": round(clopper_pearson_upper_95(neg_fp, n_neg), 4),
        "pr_auc": round(float(average_precision_score(y_e2e, probs)), 4),
        "bal_acc": round(float(balanced_accuracy_score(y, probs >= 0.5)), 4),
        "en_tp": int(np.sum(fast & (y_e2e == 1) & (~non_ascii))),
        "ru_tp": int(np.sum(fast & (y_e2e == 1) & non_ascii)),
    }


def _strict_rule_real(d: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
    sh = d["strict_hit"][mask].astype(bool)
    srb = [Path(str(x)).name for x in d["strict_rb"][mask]]
    gt = [Path(str(x)).name for x in d["gt_source"][mask]]
    verd = d["verdict"][mask]
    tp = int(sum(sh[i] and verd[i] == "EXACT_MATCH" and srb[i] == gt[i] for i in range(len(verd))))
    fired = int(np.sum(sh))
    fp = fired - tp
    n_exact = int(np.sum(verd == "EXACT_MATCH"))
    n_non_exact = int(len(verd) - n_exact)
    return {
        "n": int(len(verd)),
        "tp": tp,
        "n_exact": n_exact,
        "fp": fp,
        "n_non_exact": n_non_exact,
        "precision": round(tp / fired, 4) if fired else 1.0,
        "recall_exact": round(tp / max(n_exact, 1), 4),
        "fpr_non_exact": round(fp / max(n_non_exact, 1), 4),
        "fpr_u95": round(clopper_pearson_upper_95(fp, n_non_exact), 4),
        "uncovered_fp": int(sum(sh[i] and verd[i] == "UNCOVERED" for i in range(len(verd)))),
        "ood_fp": int(sum(sh[i] and verd[i] == "OOD" for i in range(len(verd)))),
    }


def _eval_with_exemplar_memory(
    probs_cold: np.ndarray,
    d: dict[str, np.ndarray],
    tau_hi: float,
    min_rrf_margin: float,
    *,
    seed_neg: bool = False,
) -> dict[str, Any]:
    """Evaluate strictly decoupled Layer-1 ExemplarMemory kNN (sim>=0.80) + cold router on split=='test'."""
    split = d["split"]
    verd = d["verdict"]
    emb = d["emb"]
    svc = d["service"]
    gt = d["gt_source"]
    t1 = d["top1_source"]
    sh = d["strict_hit"].astype(bool)
    test_mask = split == "test"
    test_idx = [i for i in range(len(split)) if test_mask[i]]
    with tempfile.TemporaryDirectory() as td:
        mem = ExemplarMemory(
            path=Path(td) / "mem.json",
            embedding_model=settings.embedding_model,
            embedding_dim=int(emb.shape[1]),
            max_exemplars=2000,
        )
        recs: list[ExemplarRecord] = []
        for i in range(len(split)):
            if split[i] not in ("train", "cal"):
                continue
            vec = np.asarray(emb[i], dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            if norm < 1e-8:
                continue
            unit = (vec / norm).tolist()
            if verd[i] == "EXACT_MATCH":
                recs.append(ExemplarRecord(id=f"h{i}", service=_canonical_service(str(svc[i])), runbook_source=Path(str(gt[i])).name, label=1, sanitized_signature="", embedding=unit, timestamp="", source="hist"))
            elif seed_neg:
                recs.append(ExemplarRecord(id=f"h{i}", service=_canonical_service(str(svc[i])), runbook_source=Path(str(t1[i])).name, label=0, sanitized_signature="", embedding=unit, timestamp="", source="hist"))
        mem._records = recs
        mem._rebuild_matrix()

        agree = _agreement_mask(d["x12"][test_mask], min_rrf_margin)
        tp = fp = slb_tp = slb_fp = knn_hits = mlp_hits = 0
        sim_thr = settings.jev_exemplar_sim_threshold
        margin_thr = settings.jev_exemplar_margin
        for local_k, i in enumerate(test_idx):
            top_name = Path(str(t1[i])).name
            is_exact = verd[i] == "EXACT_MATCH"
            gold = Path(str(gt[i])).name if is_exact else ""
            route_fast = False
            if d["x12"][i][8] < 0.5 and len(mem) > 0:
                em = mem.lookup(emb[i], detected_service=str(svc[i]))
                if em is not None:
                    if em.best_neg_sim >= sim_thr and (em.best_pos_sim - em.best_neg_sim) < margin_thr:
                        route_fast = False
                    elif em.best_pos_sim >= sim_thr and (em.best_pos_sim - em.best_neg_sim) >= margin_thr and em.best_pos_source == top_name:
                        route_fast = True
                        knn_hits += 1
                    else:
                        if probs_cold[local_k] >= tau_hi and agree[local_k]:
                            route_fast = True
                            mlp_hits += 1
                elif probs_cold[local_k] >= tau_hi and agree[local_k]:
                    route_fast = True
                    mlp_hits += 1
            elif probs_cold[local_k] >= tau_hi and agree[local_k]:
                route_fast = True
                mlp_hits += 1
            if route_fast:
                if is_exact and top_name == gold:
                    tp += 1
                    if not sh[i]:
                        slb_tp += 1
                else:
                    fp += 1
                    if not sh[i]:
                        slb_fp += 1
        n_exact = int(np.sum(verd[test_mask] == "EXACT_MATCH"))
        n_non = int(np.sum(test_mask) - n_exact)
        return {
            "tp": tp, "n_exact": n_exact, "fp": fp, "n_non_exact": n_non,
            "precision": round(tp / (tp + fp), 4) if (tp + fp) else 1.0,
            "fpr": round(fp / max(n_non, 1), 4),
            "slb_tp": slb_tp, "slb_fp": slb_fp,
            "knn_hits": knn_hits, "mlp_hits": mlp_hits,
        }


def _cost_cascade_table(inscope_recall: float, ood_fpr: float) -> list[dict[str, Any]]:
    """Estimated cost/latency deflection using measured deepseek-v4.1-flash single-turn stats ($0.00127/inc, 14.0s)."""
    llm_cost = 0.00127
    llm_lat = 14.0
    fast_lat = 0.95  # Qwen3 CPU + MiniLM top-1 (no LLM call)
    rows = []
    for share in (0.20, 0.50, 0.70):
        deflected = share * inscope_recall + (1.0 - share) * ood_fpr
        saved_cost_pct = deflected * 100.0
        mean_cost = llm_cost * (1.0 - deflected)
        mean_lat = deflected * fast_lat + (1.0 - deflected) * llm_lat
        rows.append({
            "inscope_traffic_share": share,
            "deflected_pct": round(saved_cost_pct, 1),
            "mean_cost_usd": round(mean_cost, 6),
            "mean_latency_s": round(mean_lat, 2),
            "false_fast_per_100_incidents": round((1.0 - share) * ood_fpr * 100.0, 2),
        })
    return rows


def main() -> None:
    pool = _load_npz(QWEN_CACHE / "pool.npz")
    dev_exp = _load_npz(QWEN_CACHE / "dev_exp.npz")
    so_cal = _load_npz(QWEN_CACHE / "so_cal.npz")
    so_hold = _load_npz(QWEN_CACHE / "so_holdout.npz")
    adv = _load_npz(QWEN_CACHE / "adv.npz")
    hard = _load_npz(QWEN_CACHE / "hard_holdout.npz")
    r5 = _load_npz(REAL_V5_CACHE)
    r6 = _load_npz(REAL_V6_CACHE)

    # Disjoint pool train / cal split by group (~85% / 15%, matching v5.1 protocol).
    uniq_groups = sorted({str(g) for g in pool["group"]})
    cal_groups = set(uniq_groups[::7])  # deterministic ~14.3% (~440 rows)
    pool_cal_mask = np.asarray([str(g) in cal_groups for g in pool["group"]], dtype=bool)
    pool_tr_mask = ~pool_cal_mask

    r5_tr = r5["split"] == "train"
    r5_cal = r5["split"] == "cal"
    r5_te = r5["split"] == "test"
    r6_tr = r6["split"] == "train"
    r6_cal = r6["split"] == "cal"
    r6_te = r6["split"] == "test"

    # Assemble unified pure-cold train & cal matrices (unit weights w=1.0).
    X12_tr = np.vstack([pool["x12"][pool_tr_mask], dev_exp["x12"], r5["x12"][r5_tr], r6["x12"][r6_tr]])
    rr_tr = np.concatenate([pool["rerank"][pool_tr_mask], dev_exp["rerank"], r5["rerank"][r5_tr], r6["rerank"][r6_tr]])
    y_tr = np.concatenate([pool["y"][pool_tr_mask], dev_exp["y"], _real_y_e2e(r5, r5_tr), _real_y_e2e(r6, r6_tr)]).astype(int)
    g_tr = np.concatenate([
        np.asarray([f"p_{g}" for g in pool["group"][pool_tr_mask]], dtype=object),
        np.asarray([f"d_{g}" for g in dev_exp["group"]], dtype=object),
        np.asarray([f"r5_{i}" for i in r5["id"][r5_tr]], dtype=object),
        np.asarray([f"r6_{i}" for i in r6["id"][r6_tr]], dtype=object),
    ])

    X12_cal = np.vstack([pool["x12"][pool_cal_mask], so_cal["x12"], r5["x12"][r5_cal], r6["x12"][r6_cal]])
    rr_cal = np.concatenate([pool["rerank"][pool_cal_mask], so_cal["rerank"], r5["rerank"][r5_cal], r6["rerank"][r6_cal]])
    y_cal = np.concatenate([pool["y"][pool_cal_mask], so_cal["y"], _real_y_e2e(r5, r5_cal), _real_y_e2e(r6, r6_cal)]).astype(int)
    print(f"Unified cold train: n={len(y_tr)} (pos={int(y_tr.sum())}) | cal: n={len(y_cal)} (pos={int(y_cal.sum())})", flush=True)

    min_rrf_margin = float(settings.effective_min_rrf_margin)
    # 1. Baselines
    strict_r6 = _strict_rule_real(r6, r6_te)
    strict_r5 = _strict_rule_real(r5, r5_te)

    # Current prod v5.1 evaluated strictly COLD (0,0,0) via real SREJevArbiter.
    prod_art = JevModelArtifact.from_dict(json.loads(Path(settings.jev_model_path).read_text(encoding="utf-8")))
    arb_v51 = SREJevArbiter(model_path=Path(settings.jev_model_path), exemplar_memory=None)
    def _v51_probs(x12_m: np.ndarray, rr_m: np.ndarray, top_m: np.ndarray, svc_m: np.ndarray) -> np.ndarray:
        out = []
        for i in range(len(x12_m)):
            dec = arb_v51.route(np.zeros(0, dtype=np.float32), _sig_from_row(x12_m[i], float(rr_m[i])), top_source=Path(str(top_m[i])).name, detected_service=str(svc_m[i]))
            out.append(dec.confidence)
        return np.asarray(out, dtype=np.float64)

    p51_r6 = _v51_probs(r6["x12"][r6_te], r6["rerank"][r6_te], r6["top1_source"][r6_te], r6["service"][r6_te])
    p51_r5 = _v51_probs(r5["x12"][r5_te], r5["rerank"][r5_te], r5["top1_source"][r5_te], r5["service"][r5_te])
    p51_so = _v51_probs(so_hold["x12"], so_hold["rerank"], so_hold["top1_source"], so_hold["service"])
    p51_adv = _v51_probs(adv["x12"], adv["rerank"], adv["top1_source"], adv["service"])
    p51_hard = _v51_probs(hard["x12"], hard["rerank"], hard["top1_source"], hard["service"])
    v51_res = {
        "name": f"v5.1_prod_cold ({prod_art.version})",
        "dim": 16,
        "tau_hi": prod_art.tau_hi,
        "real_v6_test": _eval_real_suite(p51_r6, r6["x12"][r6_te], r6, r6_te, prod_art.tau_hi, min_rrf_margin),
        "real240": _eval_real_suite(p51_r5, r5["x12"][r5_te], r5, r5_te, prod_art.tau_hi, min_rrf_margin),
        "so_625": _eval_binary_suite(p51_so, so_hold["x12"], so_hold, prod_art.tau_hi, min_rrf_margin),
        "adv152": _eval_binary_suite(p51_adv, adv["x12"], adv, prod_art.tau_hi, min_rrf_margin),
        "v109": _eval_binary_suite(p51_hard, hard["x12"], hard, prod_art.tau_hi, min_rrf_margin),
        "e2e69": _eval_binary_suite(p51_hard, hard["x12"], hard, prod_art.tau_hi, min_rrf_margin, is_e2e69=True),
    }

    # 2. Train & evaluate all 6 pure-cold v6 candidates across max_cal_fpr in (0.005, 0.01, 0.02)
    candidates: list[dict[str, Any]] = []
    for dim, use_rr in ((12, False), (13, True)):
        X_tr = np.column_stack([X12_tr, rr_tr]) if use_rr else X12_tr
        X_ca = np.column_stack([X12_cal, rr_cal]) if use_rr else X12_cal

        def _pack(d: dict[str, np.ndarray], mask: np.ndarray | None = None, rr_flag: bool = use_rr) -> np.ndarray:
            xm = d["x12"][mask] if mask is not None else d["x12"]
            rm = d["rerank"][mask] if mask is not None else d["rerank"]
            return np.column_stack([xm, rm]) if rr_flag else xm

        for family in ("lr", "mlp", "hgb"):
            model, scaler, cfg_str = _fit_family(family, X_tr, y_tr, g_tr)
            # Calibrate Platt on unified cal split (strictly disjoint from all test suites).
            cal_logits = _raw_logits(model, scaler, X_ca, family)
            platt_a, platt_b = _fit_platt(cal_logits, y_cal)
            p_cal = _apply_platt(cal_logits, platt_a, platt_b)

            p_r6 = _apply_platt(_raw_logits(model, scaler, _pack(r6, r6_te), family), platt_a, platt_b)
            p_r5 = _apply_platt(_raw_logits(model, scaler, _pack(r5, r5_te), family), platt_a, platt_b)
            p_so = _apply_platt(_raw_logits(model, scaler, _pack(so_hold), family), platt_a, platt_b)
            p_adv = _apply_platt(_raw_logits(model, scaler, _pack(adv), family), platt_a, platt_b)
            p_hard = _apply_platt(_raw_logits(model, scaler, _pack(hard), family), platt_a, platt_b)

            for max_fpr in (0.005, 0.01, 0.02):
                tau_hi, tau_lo, _cal_fpr = select_conformal_thresholds(p_cal, y_cal, max_cal_fpr=max_fpr)
                r6_ev = _eval_real_suite(p_r6, r6["x12"][r6_te], r6, r6_te, tau_hi, min_rrf_margin)
                r5_ev = _eval_real_suite(p_r5, r5["x12"][r5_te], r5, r5_te, tau_hi, min_rrf_margin)
                so_ev = _eval_binary_suite(p_so, so_hold["x12"], so_hold, tau_hi, min_rrf_margin)
                adv_ev = _eval_binary_suite(p_adv, adv["x12"], adv, tau_hi, min_rrf_margin)
                v109_ev = _eval_binary_suite(p_hard, hard["x12"], hard, tau_hi, min_rrf_margin)
                e2e_ev = _eval_binary_suite(p_hard, hard["x12"], hard, tau_hi, min_rrf_margin, is_e2e69=True)
                candidates.append({
                    "name": f"v6_{family}_{dim}d@{max_fpr:.3f}",
                    "family": family,
                    "dim": dim,
                    "cfg": cfg_str,
                    "max_cal_fpr": max_fpr,
                    "tau_hi": round(float(tau_hi), 4),
                    "tau_lo": round(float(tau_lo), 4),
                    "real_v6_test": r6_ev,
                    "real240": r5_ev,
                    "so_625": so_ev,
                    "adv152": adv_ev,
                    "v109": v109_ev,
                    "e2e69": e2e_ev,
                    "real_v6_plus_knn_pos_only": _eval_with_exemplar_memory(p_r6, r6, tau_hi, min_rrf_margin, seed_neg=False),
                    "real_v6_plus_knn_pos_neg": _eval_with_exemplar_memory(p_r6, r6, tau_hi, min_rrf_margin, seed_neg=True),
                    "cost_cascade": _cost_cascade_table(r6_ev["recall_exact"], max(r5_ev["fpr_non_exact"], so_ev["fpr"])),
                })

    # 3. Standalone 13d vs 14d (+ rerank_margin) ablation trained purely on real_v6 train -> test!
    X13_r6_tr = np.column_stack([r6["x12"][r6_tr], r6["rerank"][r6_tr]])
    X14_r6_tr = np.column_stack([r6["x12"][r6_tr], r6["rerank"][r6_tr], r6["rerank_margin"][r6_tr]])
    X13_r6_te = np.column_stack([r6["x12"][r6_te], r6["rerank"][r6_te]])
    X14_r6_te = np.column_stack([r6["x12"][r6_te], r6["rerank"][r6_te], r6["rerank_margin"][r6_te]])
    y_r6_tr = _real_y_e2e(r6, r6_tr)
    y_r6_te = _real_y_e2e(r6, r6_te)
    g_r6_tr = np.asarray([str(i) for i in r6["id"][r6_tr]], dtype=object)
    margin_ablation: dict[str, Any] = {}
    for fam in ("lr", "hgb"):
        m13, s13, _ = _fit_family(fam, X13_r6_tr, y_r6_tr, g_r6_tr)
        m14, s14, _ = _fit_family(fam, X14_r6_tr, y_r6_tr, g_r6_tr)
        ap13 = round(float(average_precision_score(y_r6_te, _raw_logits(m13, s13, X13_r6_te, fam))), 4)
        ap14 = round(float(average_precision_score(y_r6_te, _raw_logits(m14, s14, X14_r6_te, fam))), 4)
        margin_ablation[fam] = {"pr_auc_13d_no_margin": ap13, "pr_auc_14d_with_margin": ap14, "delta": round(ap14 - ap13, 4)}

    payload = {
        "strict_rule_real_v6_test": strict_r6,
        "strict_rule_real240": strict_r5,
        "v5_1_prod_cold": v51_res,
        "candidates": candidates,
        "rerank_margin_ablation_real_v6": margin_ablation,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== AXIS 1 (IN-SCOPE real_inscope_v6_test: n=158, 70 EXACT, 33 SlB) & AXIS 2 (SAFETY) ===")
    print(f"{'Model':24s} {'tau':>5s} | {'R6 TP/70':>8s} {'FP/88':>5s} {'Prec':>5s} {'SlB':>6s} {'PR':>5s} | {'R240':>9s} | {'SO_625':>7s} | {'Adv':>5s} | {'E2E69':>6s}")
    print("-" * 112)
    print(
        f"{'strict_rule':24s} {'exact':>5s} | {strict_r6['tp']:2d}/70    {strict_r6['fp']:2d}/88 {strict_r6['precision']:5.2f} {'0/33':>6s} {'—':>5s} | "
        f"{strict_r5['tp']:2d}/18,{strict_r5['fp']:2d}F | {'—':>7s} | {'—':>5s} | {'0/44':>6s}"
    )
    vr6, vr5, vso, va, ve = v51_res["real_v6_test"], v51_res["real240"], v51_res["so_625"], v51_res["adv152"], v51_res["e2e69"]
    print(
        f"{'v5.1_prod_cold':24s} {v51_res['tau_hi']:5.2f} | {vr6['tp']:2d}/70    {vr6['fp']:2d}/88 {vr6['precision']:5.2f} {vr6['slice_b_tp']:2d}/33  {vr6['pr_auc']:5.3f} | "
        f"{vr5['tp']:2d}/18,{vr5['fp']:2d}F | {vso['neg_fp']:2d}/625  | {va['bal_acc']:5.3f} | {ve['tp']:2d}/44"
    )
    for c in candidates:
        r6e, r5e, soe, ae, ee = c["real_v6_test"], c["real240"], c["so_625"], c["adv152"], c["e2e69"]
        print(
            f"{c['name']:24s} {c['tau_hi']:5.2f} | {r6e['tp']:2d}/70    {r6e['fp']:2d}/88 {r6e['precision']:5.2f} {r6e['slice_b_tp']:2d}/33  {r6e['pr_auc']:5.3f} | "
            f"{r5e['tp']:2d}/18,{r5e['fp']:2d}F | {soe['neg_fp']:2d}/625  | {ae['bal_acc']:5.3f} | {ee['tp']:2d}/44"
        )
    print("\n=== RERANK_MARGIN ABLATION (13d vs 14d, real_v6 train -> test) ===")
    print(json.dumps(margin_ablation, indent=2))
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
