"""Rebuild opt-in ``data/jev_models/router_model_v9_lora.json`` as SRE-Jev v10.2 (LoRA v1).

Combines:
- Hybrid retrieval: Symptom-Only dense (no ``## Remediation`` bash blocks) + Full-text BM25
- Stacked ``meta_s12_fq`` head (GroupKFold OOF Platt) folded EXACTLY into a single 3084d linear JSON
  vector (verified max probability diff < 1e-5)
- Strictly cal-only ``runbook_bg_stats`` (including ``__global__`` fallback) and ``zcol_gate``
  for 0 ms CPU ``FAST_ASSIST``

Strict splits (zero leakage):
- train: r5_train + r6_train + al_v8 (1,491, <= 2018)
- cal: r5_cal + r6_cal + so_cal (611)
- holdout: frozen 1,211 (verified read-only)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_symptom_index_docs import extract_symptom_only_text  # noqa: E402
from scripts.colab_t4_prepare_bundle import (  # noqa: E402
    CAL_SUITES,
    LORA_DIR,
    RUNBOOKS_DIR,
    SO_REJUDGE,
    TRAIN_SUITES,
    _build_bm25,
    _load_jsonl,
    _load_so_clean_mislabeled_ids,
    _score_hybrid,
    _sigmoid,
)
from scripts.retrain_jev_3084 import (  # noqa: E402
    GateSplit,
    compute_runbook_bg_stats,
    fit_zcol_gate,
)
from src.jev.arbiter import JevModelArtifact  # noqa: E402
from src.jev.features import compute_z_col  # noqa: E402
from src.jev.trainer import SREJevTrainer, clopper_pearson_upper_95, select_conformal_thresholds  # noqa: E402

OUT_PATH = REPO_ROOT / "data" / "jev_models" / "router_model_v9_lora.json"


def main() -> int:
    corpus = json.loads((LORA_DIR / "runbooks_corpus.json").read_text(encoding="utf-8"))
    h = np.load(LORA_DIR / "lora_holdout_embs.npz", allow_pickle=True)
    tc = np.load(LORA_DIR / "lora_train_cal_embs.npz", allow_pickle=True)
    d_sym = np.asarray(np.load(LORA_DIR / "symptom_only_d_embs.npz")["d_sym"], dtype=np.float32)
    d_sym_norm = d_sym / np.maximum(np.linalg.norm(d_sym, axis=1, keepdims=True), 1e-8)

    rb_names = [str(x) for x in h["rb_names"].tolist()]
    q_ho = np.asarray(h["q_lora"], dtype=np.float32)
    q_tc = np.asarray(tc["q_lora"], dtype=np.float32)
    full_texts = {n: str(corpus[n]) for n in rb_names}
    sym_texts = {
        n: extract_symptom_only_text((RUNBOOKS_DIR / n).read_text(encoding="utf-8", errors="replace"), max_chars=1600)[0]
        for n in rb_names
    }

    ho_rows = _load_jsonl(LORA_DIR / "holdout_eval_bundle.jsonl")
    tc_rows = _load_jsonl(LORA_DIR / "train_cal_bundle.jsonl")
    so_pos_ids = _load_so_clean_mislabeled_ids(SO_REJUDGE)

    tr_idx = [i for i, r in enumerate(tc_rows) if r.get("suite") in TRAIN_SUITES]
    ca_idx = [i for i, r in enumerate(tc_rows) if r.get("suite") in CAL_SUITES]

    bm25_full = _build_bm25(rb_names, full_texts)
    tr_items = _score_hybrid([tc_rows[i] for i in tr_idx], q_tc[tr_idx], d_sym_norm, rb_names, sym_texts, bm25_full)
    ca_items = _score_hybrid([tc_rows[i] for i in ca_idx], q_tc[ca_idx], d_sym_norm, rb_names, sym_texts, bm25_full)
    ho_items = _score_hybrid(ho_rows, q_ho, d_sym_norm, rb_names, sym_texts, bm25_full)

    y_tr = np.asarray([r["y"] for r in tr_items], dtype=int)
    groups = np.asarray([r["top1"] for r in tr_items], dtype=object)
    gkf = GroupKFold(n_splits=5)

    def _fit_branch(X_tr: np.ndarray, c_val: float) -> tuple[StandardScaler, LogisticRegression, np.ndarray]:
        alpha = 1.0 / c_val
        pipe = make_pipeline(StandardScaler(), LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=1000))
        pipe.fit(X_tr, y_tr)
        oof = cross_val_predict(
            make_pipeline(StandardScaler(), LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=1000)),
            X_tr,
            y_tr,
            groups=groups,
            cv=gkf,
            method="decision_function",
        )
        return pipe.named_steps["standardscaler"], pipe.named_steps["logisticregression"], oof

    X_fq_tr = np.vstack([r["pv"] for r in tr_items]).astype(np.float32)
    X_fq_ca = np.vstack([r["pv"] for r in ca_items]).astype(np.float32)
    X_fq_ho = np.vstack([r["pv"] for r in ho_items]).astype(np.float32)
    X_s12_tr = np.vstack([r["s12"] for r in tr_items]).astype(np.float32)
    X_s12_ho = np.vstack([r["s12"] for r in ho_items]).astype(np.float32)

    sc_fq, clf_fq, oof_fq = _fit_branch(X_fq_tr, 0.2)
    sc_s12, clf_s12, oof_s12 = _fit_branch(X_s12_tr, 1.0)

    Z_oof = np.column_stack([oof_s12, oof_fq]).astype(np.float32)
    meta = LogisticRegression(alpha=1.0, class_weight="balanced", max_iter=1000)
    meta.fit(Z_oof, y_tr)
    a_s12 = float(meta.coef_[0][0])
    a_fq = float(meta.coef_[0][1])
    b_meta = float(meta.intercept_[0])

    oof_comb = Z_oof @ np.array([a_s12, a_fq], dtype=np.float32) + b_meta
    platt_a, platt_b = SREJevTrainer._fit_platt_scaling(oof_comb, y_tr, np.ones(len(y_tr), dtype=np.float32))

    # Exact algebraic folding of meta_s12_fq into a single 3084d linear head under (mu_fq, sd_fq) scaling.
    mu_fq = np.asarray(sc_fq.mean_, dtype=np.float64)
    sd_fq = np.where(np.abs(np.asarray(sc_fq.scale_, dtype=np.float64)) < 1e-8, 1.0, np.asarray(sc_fq.scale_, dtype=np.float64))
    w_fq = np.asarray(clf_fq.coef_[0], dtype=np.float64)
    b_fq = float(clf_fq.intercept_[0])

    mu_s12 = np.asarray(sc_s12.mean_, dtype=np.float64)
    sd_s12 = np.where(np.abs(np.asarray(sc_s12.scale_, dtype=np.float64)) < 1e-8, 1.0, np.asarray(sc_s12.scale_, dtype=np.float64))
    w_s12 = np.asarray(clf_s12.coef_[0], dtype=np.float64)
    b_s12 = float(clf_s12.intercept_[0])

    tail_start = 3 * 1024
    coef_folded = np.zeros_like(w_fq, dtype=np.float64)
    coef_folded[:tail_start] = a_fq * w_fq[:tail_start]
    coef_folded[tail_start:] = a_fq * w_fq[tail_start:] + a_s12 * w_s12 * (sd_fq[tail_start:] / sd_s12)
    intercept_folded = a_fq * b_fq + b_meta + a_s12 * (b_s12 + float(np.sum(w_s12 * (mu_fq[tail_start:] - mu_s12) / sd_s12)))

    # Verify exact numerical parity against stacked two-branch predictions!
    raw_ref = a_s12 * clf_s12.decision_function(sc_s12.transform(X_s12_ho)) + a_fq * clf_fq.decision_function(sc_fq.transform(X_fq_ho)) + b_meta
    p_ref = np.asarray([_sigmoid(platt_a * x + platt_b) for x in raw_ref], dtype=np.float64)

    draft = JevModelArtifact(
        version="v10_2_lora_v1_sym_dense_full_bm25_zcol@0.020",
        coef=[float(v) for v in coef_folded],
        intercept=float(intercept_folded),
        platt_a=float(platt_a),
        platt_b=float(platt_b),
        feature_dim=int(X_fq_tr.shape[1]),
        scaler_mean=[float(v) for v in mu_fq],
        scaler_scale=[float(v) for v in sd_fq],
        embedding_model="Qwen/Qwen3-Embedding-0.6B-LoRA-v1",
        embedding_dim=1024,
        model_type="linear",
        min_dense_margin=0.05,
        pair_mode="full_q_no_rr",
        requires_onnx=True,
    )
    p_folded = np.asarray([draft.predict_proba(row) for row in X_fq_ho], dtype=np.float64)
    max_diff = float(np.max(np.abs(p_ref - p_folded)))
    assert max_diff < 1e-5, f"Folded parity check failed: max_diff={max_diff}"
    print(f"Exact algebraic fold parity PASSED: max_diff={max_diff:.2e}")

    # Calibrate tau_hi, runbook_bg_stats (incl. __global__), and zcol_gate strictly on cal_split
    cal_y = np.asarray([r["y"] for r in ca_items], dtype=int)
    cal_m = np.asarray([1.0 if r["mismatch"] else 0.0 for r in ca_items], dtype=np.float32)
    cal_logits = np.asarray([draft.predict_calibrated_logit(row) for row in X_fq_ca], dtype=np.float32)
    cal_probs = 1.0 / (1.0 + np.exp(-np.clip(cal_logits, -30.0, 30.0)))
    tau_hi, tau_lo, _ = select_conformal_thresholds(cal_probs, cal_y, service_mismatch=cal_m, max_cal_fpr=0.02)
    cal_fp = int(np.sum((cal_probs >= tau_hi) & (cal_m < 0.5) & (cal_y == 0)))
    cal_neg = int(np.sum(cal_y == 0))
    cal_upper_95 = clopper_pearson_upper_95(cal_fp, cal_neg)

    cal_split = GateSplit(
        features=X_fq_ca,
        labels=cal_y,
        service_mismatch=cal_m,
        top_sources=[r["top1"] for r in ca_items],
        dense_sims=np.asarray([r["top1_sim"] for r in ca_items], dtype=np.float32),
    )
    bg = compute_runbook_bg_stats(cal_split, embedding_dim=1024, min_count=3)
    cal_z = np.asarray([compute_z_col(r["top1_sim"], r["top1"], bg) for r in ca_items], dtype=np.float32)
    zcol_gate = fit_zcol_gate(cal_logits, cal_y, cal_z, tau_hi=tau_hi, tau_assist=0.65)
    assert zcol_gate is not None, "Expected valid zcol_gate on cal_split gray zone"

    finalized = JevModelArtifact(
        version=draft.version,
        coef=draft.coef,
        intercept=draft.intercept,
        platt_a=draft.platt_a,
        platt_b=draft.platt_b,
        feature_dim=draft.feature_dim,
        scaler_mean=draft.scaler_mean,
        scaler_scale=draft.scaler_scale,
        metrics={
            "uses_reranker": 0.0,
            "hybrid_sum_rrf": 1.0,
            "symptom_only_dense": 1.0,
            "full_text_bm25": 1.0,
            "meta_a_s12": round(a_s12, 4),
            "meta_a_fq": round(a_fq, 4),
            "cal_n": float(len(ca_items)),
            "cal_fp": float(cal_fp),
            "bg_stats_runbooks": float(len(bg)),
            "fold_max_diff": max_diff,
        },
        tau_hi=float(tau_hi),
        tau_lo=float(tau_lo),
        cal_fpr_upper_95=float(cal_upper_95),
        embedding_model=draft.embedding_model,
        embedding_dim=draft.embedding_dim,
        model_type="linear",
        min_dense_margin=draft.min_dense_margin,
        pair_mode=draft.pair_mode,
        requires_onnx=True,
        runbook_bg_stats=bg,
        zcol_gate=zcol_gate,
    )

    # Holdout read-only verification
    def _eval(suite_pred, use_fa: bool) -> tuple[int, int, int, int, int]:
        idxs = [i for i, r in enumerate(ho_items) if suite_pred(r)]
        pos = [i for i in idxs if ho_items[i]["gold"]]
        neg = [i for i in idxs if not ho_items[i]["gold"]]
        tp = wrb = fp = 0
        for i in idxs:
            r = ho_items[i]
            logit = finalized.predict_calibrated_logit(X_fq_ho[i])
            p = _sigmoid(logit)
            fire = r["agree"] and p >= float(finalized.tau_hi)
            if use_fa and not fire and r["agree"] and 0.30 <= p < float(finalized.tau_hi):
                z = compute_z_col(r["top1_sim"], r["top1"], bg)
                g2 = finalized.predict_zcol_assist_proba(logit, z)
                fire = g2 is not None and g2 >= float(zcol_gate["tau_assist"])
            if not fire:
                continue
            if r["gold"]:
                if r["top1"] == r["gold"]:
                    tp += 1
                else:
                    wrb += 1
            else:
                fp += 1
        return tp, len(pos), fp, len(neg), wrb

    r240_fp = _eval(lambda r: r["suite"] == "real240", False)
    rv6_fp = _eval(lambda r: r["suite"] == "real_v6", False)
    so_fp = _eval(lambda r: r["suite"] == "so_holdout" and r["id"] not in so_pos_ids, False)
    r240_fa = _eval(lambda r: r["suite"] == "real240", True)
    rv6_fa = _eval(lambda r: r["suite"] == "real_v6", True)
    so_fa = _eval(lambda r: r["suite"] == "so_holdout" and r["id"] not in so_pos_ids, True)

    print(f"tau_hi={finalized.tau_hi:.4f}, tau_lo={finalized.tau_lo:.4f}, bg_runbooks={len(bg)} (incl. __global__={ '__global__' in bg })")
    print(f"FAST_PATH:   r240 {r240_fp[0]}/{r240_fp[1]} FP={r240_fp[2]}/{r240_fp[3]} W={r240_fp[4]} | rv6 {rv6_fp[0]}/{rv6_fp[1]} FP={rv6_fp[2]}/{rv6_fp[3]} W={rv6_fp[4]} | SO {so_fp[2]}/{so_fp[3]} ({100*so_fp[2]/so_fp[3]:.2f}%)")
    print(f"FAST_ASSIST: r240 {r240_fa[0]}/{r240_fa[1]} FP={r240_fa[2]}/{r240_fa[3]} W={r240_fa[4]} | rv6 {rv6_fa[0]}/{rv6_fa[1]} FP={rv6_fa[2]}/{rv6_fa[3]} W={rv6_fa[4]} | SO {so_fa[2]}/{so_fa[3]} ({100*so_fa[2]/so_fa[3]:.2f}%)")

    SREJevTrainer.save_artifact_atomic(finalized, OUT_PATH)
    print(f"Saved -> {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
