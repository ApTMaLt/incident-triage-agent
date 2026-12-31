"""Isolated Step 4 experiment: retrain SRE-Jev LR with Step 3 Teacher DEV signals vs baseline.

NEVER modifies ``data/jev_models/router_model.json`` or ``data/runbooks/``.
Reuses the exact ``v3-scaled-11-conformal`` pipeline from ``scripts/run_jev_ablation.py``
and evaluates every model on:
1. Runbook-grouped calibration split (tau_hi, tau_lo, Clopper-Pearson 95% upper FPR).
2. Held-out ``data/jev_adversarial_eval.json`` (bal_acc, pr_auc, fast_path_rate, neg_fpr, hard_neg_fpr).
3. Frozen ``benchmarks/results/hard_paraphrase_holdout.jsonl`` (4-mode comparison with real RAG signals).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.run_jev_ablation import _vectorize_v3
from src.agent.tools import get_vector_store
from src.agent.tools.log_parser import strip_transport_wrappers
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.exemplar_memory import ExemplarMemory
from src.jev.features import V3_SCALAR_FEATURE_COUNT, extract_retrieval_signals
from src.jev.trainer import (
    clopper_pearson_upper_95,
    evaluate_router_detailed,
    select_conformal_thresholds,
)
from src.rag.retriever import RunbookRetriever

OUT_PATH = Path("benchmarks/results/step4_jev_retrain_comparison.json")


def _apply_platt(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    z = np.clip(a * logits + b, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _load_step3_feedback(weight: float) -> list[dict[str, Any]]:
    dev_rows = [
        json.loads(line)
        for line in Path("benchmarks/results/hard_paraphrase_dev.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dev_by_id = {r["id"]: r for r in dev_rows}
    step3 = json.loads(Path("benchmarks/results/step3_teacher_hard_results.json").read_text(encoding="utf-8"))

    records: list[dict[str, Any]] = []
    # 1. Teacher-confirmed exact runbook hits from Step 3 (label=1, positive replay).
    for item in step3.get("cases") or []:
        if item.get("status") != "ok":
            continue
        expected = str(item.get("expected_runbook") or "")
        predicted = str(item.get("predicted_runbook") or "")
        if item.get("runbook_relevant") and expected and expected in predicted:
            src_row = dev_by_id.get(item["id"])
            if not src_row:
                continue
            records.append(
                {
                    "log": src_row["raw_log"],
                    "service": src_row["service"],
                    "label": 1,
                    "expected_source": expected,
                    "sample_weight": weight,
                    "kind": "teacher_verified_hard_pos",
                    "source": f"step3:{expected}",
                    "name": f"step3_pos:{item['id']}",
                }
            )
    # 2. Disjoint real StackOverflow hard negatives from DEV (label=0).
    for row in dev_rows:
        if int(row.get("label", 0)) == 0:
            records.append(
                {
                    "log": row["raw_log"],
                    "service": row["service"],
                    "label": 0,
                    "sample_weight": weight,
                    "kind": "hard_neg_so_dev",
                    "source": f"step3_neg:{row['id']}",
                    "name": f"step3_neg:{row['id']}",
                }
            )
    return records


def _train_isolated_artifact(
    x_all: np.ndarray,
    y_all: np.ndarray,
    w_all: np.ndarray,
    groups_all: list[str],
    version: str,
) -> tuple[JevModelArtifact, dict[str, Any]]:
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, cal_idx = next(gss.split(x_all, y_all, groups=groups_all))
    x_tr, y_tr, w_tr = x_all[train_idx], y_all[train_idx], w_all[train_idx]
    x_cal, y_cal = x_all[cal_idx], y_all[cal_idx]

    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=1000),
    )
    pipe.fit(x_tr, y_tr, logisticregression__sample_weight=w_tr)
    cal_logits = pipe.decision_function(x_cal)
    platt = LogisticRegression(max_iter=500)
    platt.fit(cal_logits.reshape(-1, 1), y_cal)
    platt_a, platt_b = float(platt.coef_[0][0]), float(platt.intercept_[0])
    cal_probs = _apply_platt(cal_logits, platt_a, platt_b)

    tau_hi, tau_lo, cal_upper_95 = select_conformal_thresholds(
        cal_probs,
        y_cal,
        service_mismatch=x_cal[:, 8],
        max_cal_fpr=0.0,
    )

    final_pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=1000),
    )
    final_pipe.fit(x_all, y_all, logisticregression__sample_weight=w_all)
    scaler: StandardScaler = final_pipe.named_steps["standardscaler"]
    lr: LogisticRegression = final_pipe.named_steps["logisticregression"]

    artifact = JevModelArtifact(
        version=version,
        coef=[float(v) for v in lr.coef_[0]],
        intercept=float(lr.intercept_[0]),
        platt_a=platt_a,
        platt_b=platt_b,
        feature_dim=V3_SCALAR_FEATURE_COUNT,
        scaler_mean=[float(v) for v in scaler.mean_],
        scaler_scale=[float(v) for v in scaler.scale_],
        tau_hi=tau_hi,
        tau_lo=tau_lo,
    )
    cal_meta = {
        "n_cal": int(len(y_cal)),
        "tau_hi": tau_hi,
        "tau_lo": tau_lo,
        "cal_fpr_upper_95": cal_upper_95,
    }
    return artifact, cal_meta


def _score_artifact_on_matrix(
    artifact: JevModelArtifact,
    x: np.ndarray,
) -> np.ndarray:
    mean = np.asarray(artifact.scaler_mean, dtype=np.float64)
    scale = np.asarray(artifact.scaler_scale, dtype=np.float64)
    scale = np.where(scale == 0.0, 1.0, scale)
    scaled = (x.astype(np.float64) - mean) / scale
    logits = scaled @ np.asarray(artifact.coef, dtype=np.float64) + float(artifact.intercept)
    return _apply_platt(logits, float(artifact.platt_a), float(artifact.platt_b))


def _eval_holdout_real_rag(
    artifact: JevModelArtifact,
    ho_rows: list[dict[str, Any]],
    ho_vecs: np.ndarray,
    ho_signals: list[Any],
    mem: ExemplarMemory,
) -> dict[str, Any]:
    tmp_model = Path("benchmarks/results/_tmp_s4_model.json")
    tmp_model.write_text(json.dumps(artifact.to_dict()), encoding="utf-8")
    try:
        arb_lr = SREJevArbiter(model_path=tmp_model, exemplar_memory=None)
        arb_2s = SREJevArbiter(model_path=tmp_model, exemplar_memory=mem)
        lr_tp = lr_fp = ts_tp = ts_fp = 0
        pos_probs: list[float] = []
        neg_probs: list[float] = []
        n_pos = sum(1 for r in ho_rows if int(r["label"]) == 1)
        n_neg = sum(1 for r in ho_rows if int(r["label"]) == 0)

        for row, vec, sig in zip(ho_rows, ho_vecs, ho_signals, strict=True):
            y = int(row["label"])
            svc = str(row["service"])
            rb = str(row["runbook_source"])
            d_lr = arb_lr.route(vec, sig, top_source=rb, detected_service=svc)
            d_2s = arb_2s.route(vec, sig, top_source=rb, detected_service=svc)
            if y == 1:
                pos_probs.append(d_lr.confidence)
                if d_lr.route == "FAST_PATH":
                    lr_tp += 1
                if d_2s.route == "FAST_PATH":
                    ts_tp += 1
            else:
                neg_probs.append(d_lr.confidence)
                if d_lr.route == "FAST_PATH":
                    lr_fp += 1
                if d_2s.route == "FAST_PATH":
                    ts_fp += 1
        return {
            "lr_only": {
                "tp": lr_tp,
                "fp": lr_fp,
                "n_pos": n_pos,
                "n_neg": n_neg,
                "recall": round(lr_tp / n_pos, 4) if n_pos else 0.0,
                "fpr_upper_95": clopper_pearson_upper_95(lr_fp, n_neg),
                "mean_pos_prob": round(float(np.mean(pos_probs)), 4) if pos_probs else 0.0,
                "max_pos_prob": round(float(np.max(pos_probs)), 4) if pos_probs else 0.0,
                "max_neg_prob": round(float(np.max(neg_probs)), 4) if neg_probs else 0.0,
            },
            "two_stage_cascade": {
                "tp": ts_tp,
                "fp": ts_fp,
                "n_pos": n_pos,
                "n_neg": n_neg,
                "recall": round(ts_tp / n_pos, 4) if n_pos else 0.0,
                "fpr_upper_95": clopper_pearson_upper_95(ts_fp, n_neg),
            },
        }
    finally:
        tmp_model.unlink(missing_ok=True)


def main() -> None:
    project_root = Path(settings.project_root)
    pool_records = [
        json.loads(line)
        for line in (project_root / "data" / "external" / "jev_training_pool.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    adv_records = json.loads((project_root / "data" / "jev_adversarial_eval.json").read_text(encoding="utf-8"))
    dev_rows = [
        json.loads(line)
        for line in Path("benchmarks/results/hard_paraphrase_dev.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ho_rows = [
        json.loads(line)
        for line in Path("benchmarks/results/hard_paraphrase_holdout.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    store = get_vector_store()
    retriever = RunbookRetriever(store=store)

    print(f"Vectorizing base pool ({len(pool_records)} rows)...")
    x_base, y_base, w_base, _, _, g_base = _vectorize_v3(pool_records, retriever)
    print(f"Base vectorized: {x_base.shape} | pos={int(y_base.sum())}, neg={int((y_base == 0).sum())}")

    fb_unit = _load_step3_feedback(weight=1.0)
    print(f"Vectorizing Step 3 DEV feedback ({len(fb_unit)} rows: {sum(r['label'] for r in fb_unit)} pos / {sum(1 - r['label'] for r in fb_unit)} neg)...")
    x_fb, y_fb, _, _, _, g_fb = _vectorize_v3(fb_unit, retriever)
    print(f"Feedback vectorized: {x_fb.shape} | actual_pos={int(y_fb.sum())}, actual_neg={int((y_fb == 0).sum())}")

    print(f"Vectorizing held-out adversarial eval ({len(adv_records)} rows)...")
    x_adv, y_adv, _, _, adv_kinds, _ = _vectorize_v3(adv_records, retriever)
    hard_mask = np.array(["hard_neg" in k or "near_miss" in k for k in adv_kinds], dtype=bool)
    adv_mismatch = x_adv[:, 8] >= 0.5

    print(f"Embedding DEV ({len(dev_rows)}) & HOLDOUT ({len(ho_rows)}) + real RAG signals for HOLDOUT...")
    dev_vecs = store.generate_embeddings([r["raw_log"] for r in dev_rows])
    ho_vecs = store.generate_embeddings([r["raw_log"] for r in ho_rows])
    ho_signals = []
    for row in ho_rows:
        q = strip_transport_wrappers(str(row["raw_log"]))
        svc = str(row["service"])
        res = retriever.retrieve(query=q, n_results=2, preferred_service=svc)
        matches = list(res.get("matches") or [])
        ho_signals.append(extract_retrieval_signals(q, matches, detected_service=svc, telemetry_grounded=False))

    tmp_mem = Path("benchmarks/results/_tmp_s4_mem.json")
    tmp_mem.unlink(missing_ok=True)
    mem = ExemplarMemory(path=tmp_mem)
    for row, vec in zip(dev_rows, dev_vecs, strict=True):
        mem.add(vec, runbook_source=str(row["runbook_source"]), label=int(row["label"]), service=str(row["service"]), signature=str(row["id"]))

    baseline_art = JevModelArtifact.from_dict(json.loads(Path(settings.jev_model_path).read_text(encoding="utf-8")))
    candidates: list[tuple[str, JevModelArtifact, dict[str, Any]]] = [
        ("baseline_v3", baseline_art, {"tau_hi": baseline_art.tau_hi, "tau_lo": baseline_art.tau_lo, "cal_fpr_upper_95": None})
    ]
    for weight in (2.0, 5.0, 10.0):
        x_mix = np.vstack([x_base, x_fb])
        y_mix = np.concatenate([y_base, y_fb])
        w_mix = np.concatenate([w_base, np.full(len(y_fb), weight, dtype=np.float32)])
        g_mix = g_base + g_fb
        art, cal_meta = _train_isolated_artifact(x_mix, y_mix, w_mix, g_mix, version=f"v3-step4-w{int(weight)}")
        candidates.append((f"retrain_w{int(weight)}", art, cal_meta))

    results: dict[str, Any] = {
        "base_pool_rows": int(len(y_base)),
        "feedback_rows_raw": int(len(fb_unit)),
        "feedback_vectorized_pos": int(y_fb.sum()),
        "feedback_vectorized_neg": int((y_fb == 0).sum()),
        "models": {},
    }

    print("\n=== STEP 4 ISOLATED SRE-JEV LR RETRAINING COMPARISON ===")
    print(f"{'Model':13s} | {'tau_hi/lo':9s} | {'Adv bal':7s} {'Adv FP':6s} | {'HO LR':8s} {'LR FP':6s} {'pos_p':6s} | {'2-Stage':8s} {'2S FP':6s}")
    print("-" * 92)
    try:
        for name, art, cal_meta in candidates:
            adv_probs = _score_artifact_on_matrix(art, x_adv)
            eff_adv = np.where(adv_mismatch, 0.0, adv_probs)
            adv_m = evaluate_router_detailed(eff_adv, y_adv, threshold=art.tau_hi, hard_neg_mask=hard_mask)
            adv_fp = int(np.sum((eff_adv >= art.tau_hi) & (y_adv == 0)))
            ho_m = _eval_holdout_real_rag(art, ho_rows, ho_vecs, ho_signals, mem)
            lr_m = ho_m["lr_only"]
            ts_m = ho_m["two_stage_cascade"]
            results["models"][name] = {
                "version": art.version,
                "calibration": cal_meta,
                "adversarial_152": {
                    "bal_acc": round(adv_m["balanced_accuracy"], 4),
                    "pr_auc": round(adv_m["pr_auc"], 4),
                    "fast_path_rate": round(adv_m["fast_path_rate"], 4),
                    "fp": adv_fp,
                    "neg_fpr": round(adv_m["neg_fpr"], 4),
                    "hard_neg_fpr": round(adv_m["hard_neg_fpr"], 4),
                },
                "hard_holdout_109": ho_m,
            }
            print(
                f"{name:13s} | {art.tau_hi:.2f}/{art.tau_lo:.2f} | "
                f"{adv_m['balanced_accuracy']:7.4f} {adv_fp:6d} | "
                f"{lr_m['tp']:2d}/{lr_m['n_pos']:<5d} {lr_m['fp']:2d}/{lr_m['n_neg']:<3d} {lr_m['mean_pos_prob']:6.3f} | "
                f"{ts_m['tp']:2d}/{ts_m['n_pos']:<5d} {ts_m['fp']:2d}/{ts_m['n_neg']:<3d}"
            )
    finally:
        tmp_mem.unlink(missing_ok=True)

    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_PATH}")
    assert math.isfinite(float(results["base_pool_rows"]))


if __name__ == "__main__":
    main()
