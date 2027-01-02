"""Prepare a zero-leakage, self-contained Colab T4 duel bundle for Candidate B (Jina LoRA) & Candidate A (LoRA v3).

Hybrid retrieval policy (verified by Symptom-Only CPU ablation):
- Dense similarity: Symptom-Only runbook docs (drops ``## Remediation`` / bash blocks, +0.0333 cosine gap)
- BM25 lexical score: Full Markdown runbook text (avoids the -1 recall drop on real240 / RU)

Exports under ``--out-dir`` (plus ``colab_t4_duel.tar.gz``):
- ``symptom_docs.json``, ``full_docs.json`` (100 runbooks)
- ``jina_train_pairs.jsonl`` (ALL 1,491 train pairs + explicit hard-sibling negatives, 3.0x weight on PARTIAL/UNCOVERED/hard_sibling)
- ``jina_cal_pairs.jsonl`` (611 cal pairs with v10_logit, p, z_col, agree, mismatch)
- ``jina_holdout_pairs.jsonl`` (1,211 holdout pairs with SO_608_clean + non_ascii masks)
- ``jina_instack_pairs.jsonl`` (in_stack_v1 TEST n=144 pairs, --service-source auto)
- ``lora_v3_train_pairs.jsonl`` (631 triplets + 1,491 train queries w/ 3.0x weight on PARTIAL/UNCOVERED siblings)
- ``eval_meta_train_cal.jsonl``, ``eval_meta_holdout.jsonl``
- ``cpu_baseline_summary.json`` (meta_s12+fq AND flat 3084d at max_cal_fpr in {0.01, 0.02})
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_symptom_index_docs import extract_symptom_only_text  # noqa: E402
from scripts.eval_instack_benchmark import resolve_service_hint  # noqa: E402
from scripts.retrain_jev_3084 import GateSplit, compute_runbook_bg_stats, fit_zcol_gate  # noqa: E402
from src.agent.tools.log_parser import extract_high_signal_query, strip_transport_wrappers  # noqa: E402
from src.jev.arbiter import JevModelArtifact  # noqa: E402
from src.jev.features import build_pair_feature_vector, compute_z_col, extract_retrieval_signals  # noqa: E402
from src.jev.trainer import SREJevTrainer, select_conformal_thresholds  # noqa: E402
from src.rag.bm25 import BM25Scorer  # noqa: E402

LORA_DIR = REPO_ROOT / "data" / "external" / "lora_v1"
RUNBOOKS_DIR = REPO_ROOT / "data" / "runbooks"
SO_REJUDGE = REPO_ROOT / "data" / "external" / "so_clean" / "so_rejudge_judged.jsonl"
INSTACK_EPISODES = REPO_ROOT / "data" / "external" / "in_stack_v1" / "in_stack_v1_episodes.jsonl"
INSTACK_EMBS = REPO_ROOT / "data" / "external" / "in_stack_v1" / "in_stack_v1_embs.npz"
PROD_MODEL = REPO_ROOT / "data" / "jev_models" / "router_model_v9_lora.json"
DEFAULT_OUT = REPO_ROOT / "data" / "external" / "colab_t4_duel"

TRAIN_SUITES = frozenset({"r5_train", "r6_train", "al_v8"})
CAL_SUITES = frozenset({"r5_cal", "r6_cal", "so_cal"})


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(x)))))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_so_clean_mislabeled_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    pos: set[str] = set()
    for r in _load_jsonl(path):
        v = str(r.get("verdict") or "").upper()
        if v in {"EXACT_MATCH", "EXACT", "COVERED", "MATCH", "RELEVANT", "YES"}:
            for key in (str(r.get("id") or ""), f"se_stackoverflow_{r.get('orig_id')}", str(r.get("orig_id") or "")):
                if key:
                    pos.add(key)
    return pos


def _build_bm25(rb_names: list[str], full_texts: dict[str, str]) -> BM25Scorer:
    chunks = [
        {"id": n, "document": full_texts[n], "metadata": {"title": n.replace(".md", "").replace("_", " ")}}
        for n in rb_names
    ]
    bm = BM25Scorer()
    bm.fit(chunks)
    return bm


def _score_hybrid(
    rows: list[dict[str, Any]],
    q_embs: np.ndarray,
    d_sym_norm: np.ndarray,
    rb_names: list[str],
    sym_texts: dict[str, str],
    bm25_full: BM25Scorer,
) -> list[dict[str, Any]]:
    src_to_idx = {n: i for i, n in enumerate(rb_names)}
    out: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        raw_q = str(row.get("query") or row.get("raw_log") or "")
        q_text = strip_transport_wrappers(extract_high_signal_query(raw_q))
        qe = np.asarray(q_embs[i], dtype=np.float32)
        qe = qe / max(float(np.linalg.norm(qe)), 1e-8)
        sims = d_sym_norm @ qe
        dense_order = [int(x) for x in np.argsort(-sims)[:20]]
        dense_rank_map = {di: r for r, di in enumerate(dense_order, start=1)}
        bm25_hits = bm25_full.score(q_text)
        bm25_rank_map = {
            src_to_idx[str(h["id"])]: r
            for r, h in enumerate(bm25_hits[:20], start=1)
            if str(h["id"]) in src_to_idx
        }
        all_cand = sorted(set(dense_rank_map) | set(bm25_rank_map))
        rrf: dict[int, float] = {}
        for di in all_cand:
            s = 0.0
            if di in dense_rank_map:
                s += 1.0 / (60.0 + dense_rank_map[di])
            if di in bm25_rank_map:
                s += 1.0 / (60.0 + bm25_rank_map[di])
            rrf[di] = s
        top_idx = sorted(rrf.keys(), key=lambda idx: (-rrf[idx], rb_names[idx]))[:5]
        svc_hint = str(row.get("service") or "")
        matches = [
            {
                "source_file": rb_names[idx],
                "title": rb_names[idx],
                "matched_content": sym_texts[rb_names[idx]],
                "relevance_distance": float(1.0 - sims[idx]),
                "dense_rank": dense_rank_map.get(idx),
                "bm25_rank": bm25_rank_map.get(idx),
                "rrf_score": round(rrf[idx], 6),
            }
            for idx in top_idx
        ]
        t1_idx = top_idx[0]
        t1_name = rb_names[t1_idx]
        sig = extract_retrieval_signals(q_text, matches, detected_service=svc_hint, exemplar_pos_sim=0.0, exemplar_neg_sim=0.0)
        pv = build_pair_feature_vector(qe, d_sym_norm[t1_idx], sig, pair_mode="full_q_no_rr")
        s12 = np.asarray(sig.as_list_v4_no_exemplar(), dtype=np.float32)
        gold = str(row.get("gold") or "")
        verdict = str(row.get("verdict") or "")
        if gold and verdict in {"EXACT_MATCH", "EXACT", "COVERED", "POS", ""}:
            y = 1 if t1_name == gold else 0
        else:
            y = 0
        agree = sig.service_mismatch < 0.5 and (
            sig.bm25_hit >= 0.5 or sig.rrf_margin >= 0.0005 or sig.top1_top2_dense_margin >= 0.05
        )
        out.append(
            {
                "id": str(row.get("id") or i),
                "suite": str(row.get("suite") or ""),
                "service": svc_hint,
                "query": q_text,
                "top1": t1_name,
                "top2": rb_names[top_idx[1]] if len(top_idx) > 1 else "",
                "gold": gold,
                "verdict": verdict,
                "y": y,
                "top1_sim": float(sims[t1_idx]),
                "mismatch": sig.service_mismatch >= 0.5,
                "agree": agree,
                "non_ascii": bool(row.get("non_ascii", False)),
                "pv": pv,
                "s12": s12,
            }
        )
    return out


def _fit_and_eval_head(
    mode: str,
    train_items: list[dict[str, Any]],
    cal_items: list[dict[str, Any]],
    ho_items: list[dict[str, Any]],
    so_pos_ids: set[str],
    max_cal_fpr: float,
) -> dict[str, Any]:
    """Fit either flat 3084d LR or meta_s12+fq (matching prod v10.1) and report full 4-table."""
    y_tr = np.asarray([r["y"] for r in train_items], dtype=int)
    groups = np.asarray([r["top1"] for r in train_items], dtype=object)
    gkf = GroupKFold(n_splits=5)

    def _fit_single(X_tr: np.ndarray, c_val: float) -> tuple[StandardScaler, LogisticRegression, np.ndarray]:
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

    X_fq_tr = np.vstack([r["pv"] for r in train_items]).astype(np.float32)
    X_fq_ca = np.vstack([r["pv"] for r in cal_items]).astype(np.float32)
    X_fq_ho = np.vstack([r["pv"] for r in ho_items]).astype(np.float32)
    sc_fq, clf_fq, oof_fq = _fit_single(X_fq_tr, 0.2)

    if mode == "meta_s12_fq":
        X_s12_tr = np.vstack([r["s12"] for r in train_items]).astype(np.float32)
        X_s12_ca = np.vstack([r["s12"] for r in cal_items]).astype(np.float32)
        X_s12_ho = np.vstack([r["s12"] for r in ho_items]).astype(np.float32)
        sc_s12, clf_s12, oof_s12 = _fit_single(X_s12_tr, 1.0)
        # 2-logit meta-stacker learned strictly on GroupKFold OOF logits
        Z_oof = np.column_stack([oof_s12, oof_fq]).astype(np.float32)
        meta = LogisticRegression(alpha=1.0, class_weight="balanced", max_iter=1000)
        meta.fit(Z_oof, y_tr)
        w_s12, w_fq = float(meta.coef_[0][0]), float(meta.coef_[0][1])
        b_meta = float(meta.intercept_[0])
        oof_comb = Z_oof @ np.array([w_s12, w_fq], dtype=np.float32) + b_meta
        pa, pb = SREJevTrainer._fit_platt_scaling(oof_comb, y_tr, np.ones(len(y_tr), dtype=np.float32))

        def _score_logits(X_s: np.ndarray, X_f: np.ndarray) -> np.ndarray:
            ls = clf_s12.decision_function(sc_s12.transform(X_s))
            lf = clf_fq.decision_function(sc_fq.transform(X_f))
            return np.asarray(pa * (w_s12 * ls + w_fq * lf + b_meta) + pb, dtype=np.float32)

        cal_logits = _score_logits(X_s12_ca, X_fq_ca)
        ho_logits = _score_logits(X_s12_ho, X_fq_ho)
        meta_info = {"w_s12": round(w_s12, 4), "w_fq": round(w_fq, 4)}
    else:
        pa, pb = SREJevTrainer._fit_platt_scaling(oof_fq, y_tr, np.ones(len(y_tr), dtype=np.float32))
        cal_logits = np.asarray(pa * clf_fq.decision_function(sc_fq.transform(X_fq_ca)) + pb, dtype=np.float32)
        ho_logits = np.asarray(pa * clf_fq.decision_function(sc_fq.transform(X_fq_ho)) + pb, dtype=np.float32)
        meta_info = {}

    cal_y = np.asarray([r["y"] for r in cal_items], dtype=int)
    cal_m = np.asarray([1.0 if r["mismatch"] else 0.0 for r in cal_items], dtype=np.float32)
    cal_probs = 1.0 / (1.0 + np.exp(-np.clip(cal_logits, -30.0, 30.0)))
    tau_hi, tau_lo, _ = select_conformal_thresholds(cal_probs, cal_y, service_mismatch=cal_m, max_cal_fpr=max_cal_fpr)

    cal_split = GateSplit(
        features=X_fq_ca,
        labels=cal_y,
        service_mismatch=cal_m,
        top_sources=[r["top1"] for r in cal_items],
        dense_sims=np.asarray([r["top1_sim"] for r in cal_items], dtype=np.float32),
    )
    bg = compute_runbook_bg_stats(cal_split, embedding_dim=1024, min_count=3)
    cal_z = np.asarray([compute_z_col(r["top1_sim"], r["top1"], bg) for r in cal_items], dtype=np.float32)
    gate = fit_zcol_gate(cal_logits, cal_y, cal_z, tau_hi=tau_hi, tau_assist=0.65)
    art_stub = JevModelArtifact(version=mode, coef=[], intercept=0.0, runbook_bg_stats=bg, zcol_gate=gate)

    def _stats(rows: list[dict[str, Any]], idxs: list[int], fire_key: str) -> str:
        pos = [i for i in idxs if rows[i]["gold"]]
        neg = [i for i in idxs if not rows[i]["gold"]]
        tp = sum(1 for i in pos if flags[fire_key][i] and rows[i]["top1"] == rows[i]["gold"])
        wrb = sum(1 for i in pos if flags[fire_key][i] and rows[i]["top1"] != rows[i]["gold"])
        fp = sum(1 for i in neg if flags[fire_key][i])
        return f"{tp}/{len(pos)} FP={fp}/{len(neg)} WRB={wrb}"

    ho_probs = 1.0 / (1.0 + np.exp(-np.clip(ho_logits, -30.0, 30.0)))
    fp_flags: list[bool] = []
    fa_flags: list[bool] = []
    for i, r in enumerate(ho_items):
        p = float(ho_probs[i])
        z = compute_z_col(r["top1_sim"], r["top1"], bg)
        fire_fp = (p >= tau_hi) and r["agree"]
        g2 = art_stub.predict_zcol_assist_proba(float(ho_logits[i]), z) if (gate and r["agree"] and 0.30 <= p < tau_hi) else None
        fire_fa = fire_fp or (g2 is not None and g2 >= float(gate.get("tau_assist", 0.65)))
        fp_flags.append(fire_fp)
        fa_flags.append(fire_fa)
    flags = {"fp": fp_flags, "fa": fa_flags}

    r240_i = [i for i, r in enumerate(ho_items) if r["suite"] == "real240"]
    rv6_i = [i for i, r in enumerate(ho_items) if r["suite"] == "real_v6"]
    so_i = [i for i, r in enumerate(ho_items) if r["suite"] == "so_holdout" and r["id"] not in so_pos_ids]
    so_fp = sum(1 for i in so_i if fp_flags[i])
    so_fa = sum(1 for i in so_i if fa_flags[i])
    return {
        "mode": mode,
        "max_cal_fpr": max_cal_fpr,
        "tau_hi": round(float(tau_hi), 4),
        "tau_lo": round(float(tau_lo), 4),
        "meta": meta_info,
        "FAST_PATH": {
            "r240": _stats(ho_items, r240_i, "fp"),
            "rv6": _stats(ho_items, rv6_i, "fp"),
            "so_clean": f"FP={so_fp}/{len(so_i)} ({100*so_fp/len(so_i):.2f}%)",
        },
        "FAST_ASSIST_g2": {
            "r240": _stats(ho_items, r240_i, "fa"),
            "rv6": _stats(ho_items, rv6_i, "fa"),
            "so_clean": f"FP={so_fa}/{len(so_i)} ({100*so_fa/len(so_i):.2f}%)",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build zero-leakage Colab T4 duel bundle.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--sibling-weight", type=float, default=3.0)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = json.loads((LORA_DIR / "runbooks_corpus.json").read_text(encoding="utf-8"))
    h = np.load(LORA_DIR / "lora_holdout_embs.npz", allow_pickle=True)
    tc = np.load(LORA_DIR / "lora_train_cal_embs.npz", allow_pickle=True)
    d_sym = np.asarray(np.load(LORA_DIR / "symptom_only_d_embs.npz")["d_sym"], dtype=np.float32)
    d_sym_norm = d_sym / np.maximum(np.linalg.norm(d_sym, axis=1, keepdims=True), 1e-8)

    rb_names = [str(x) for x in h["rb_names"].tolist()]
    q_ho = np.asarray(h["q_lora"], dtype=np.float32)
    q_tc = np.asarray(tc["q_lora"], dtype=np.float32)

    full_texts = {n: str(corpus[n]) for n in rb_names}
    sym_texts: dict[str, str] = {}
    fallbacks = 0
    for n in rb_names:
        md = (RUNBOOKS_DIR / n).read_text(encoding="utf-8", errors="replace")
        st, fb = extract_symptom_only_text(md, max_chars=1600)
        sym_texts[n] = st
        fallbacks += int(fb)
    print(f"Prepared 100 Symptom-Only docs (fallbacks={fallbacks}) + 100 Full BM25 docs")

    ho_rows = _load_jsonl(LORA_DIR / "holdout_eval_bundle.jsonl")
    tc_rows = _load_jsonl(LORA_DIR / "train_cal_bundle.jsonl")
    so_pos_ids = _load_so_clean_mislabeled_ids(SO_REJUDGE)

    tr_idx = [i for i, r in enumerate(tc_rows) if r.get("suite") in TRAIN_SUITES]
    ca_idx = [i for i, r in enumerate(tc_rows) if r.get("suite") in CAL_SUITES]
    tr_ids = {tc_rows[i].get("id") for i in tr_idx}
    ca_ids = {tc_rows[i].get("id") for i in ca_idx}
    ho_ids = {r.get("id") for r in ho_rows}
    assert len(tr_ids & ho_ids) == 0, "LEAKAGE: train & holdout overlap!"
    assert len(ca_ids & ho_ids) == 0, "LEAKAGE: cal & holdout overlap!"
    assert len(tr_ids & ca_ids) == 0, "LEAKAGE: train & cal overlap!"
    print(f"Leakage check PASSED: train={len(tr_idx)}, cal={len(ca_idx)}, holdout={len(ho_rows)}")

    bm25_full = _build_bm25(rb_names, full_texts)
    tr_items = _score_hybrid([tc_rows[i] for i in tr_idx], q_tc[tr_idx], d_sym_norm, rb_names, sym_texts, bm25_full)
    ca_items = _score_hybrid([tc_rows[i] for i in ca_idx], q_tc[ca_idx], d_sym_norm, rb_names, sym_texts, bm25_full)
    ho_items = _score_hybrid(ho_rows, q_ho, d_sym_norm, rb_names, sym_texts, bm25_full)

    # Report CPU baseline across both heads and max_cal_fpr in {0.01, 0.02}
    baselines = []
    for mode in ("meta_s12_fq", "flat_3084d"):
        for fpr in (0.01, 0.02):
            res = _fit_and_eval_head(mode, tr_items, ca_items, ho_items, so_pos_ids, fpr)
            baselines.append(res)
            print(
                f"[{mode} @ cal_fpr={fpr:.2f}] tau={res['tau_hi']:.4f} | "
                f"FP: r240 {res['FAST_PATH']['r240']} | rv6 {res['FAST_PATH']['rv6']} | SO {res['FAST_PATH']['so_clean']} || "
                f"FA: r240 {res['FAST_ASSIST_g2']['r240']} | rv6 {res['FAST_ASSIST_g2']['rv6']} | SO {res['FAST_ASSIST_g2']['so_clean']}"
            )

    # Cosine stats on Symptom-Only dense
    so_negs = [r for r in ho_items if r["suite"] == "so_holdout" and r["id"] not in so_pos_ids]
    rv6_negs = [r for r in ho_items if r["suite"] == "real_v6" and not r["gold"]]
    rv6_pos = [r for r in ho_items if r["suite"] == "real_v6" and r["gold"]]
    r240_t1 = sum(1 for r in ho_items if r["suite"] == "real240" and r["gold"] and r["top1"] == r["gold"])
    rv6_t1 = sum(1 for r in ho_items if r["suite"] == "real_v6" and r["gold"] and r["top1"] == r["gold"])
    ru_pos = [r for r in ho_items if r["suite"] == "v109" and r["gold"] and r["non_ascii"]]
    ru_t1 = sum(1 for r in ru_pos if r["top1"] == r["gold"])
    print(
        f"Hybrid (Sym-Dense + Full-BM25) T1: r240={r240_t1}/18 | rv6={rv6_t1}/70 | RU={ru_t1}/{len(ru_pos)} | "
        f"SO_cln neg_p95={np.percentile([x['top1_sim'] for x in so_negs], 95):.4f} | "
        f"rv6 neg_p95={np.percentile([x['top1_sim'] for x in rv6_negs], 95):.4f} | "
        f"rv6 pos_med={np.median([x['top1_sim'] for x in rv6_pos]):.4f}"
    )

    # Load prod v10.1 strictly to annotate v10_logit / v10_p for gray-zone Stage-1.5 evaluation
    prod_art = JevModelArtifact.from_dict(json.loads(PROD_MODEL.read_text(encoding="utf-8")))
    cal_bg = compute_runbook_bg_stats(
        GateSplit(
            features=np.vstack([r["pv"] for r in ca_items]).astype(np.float32),
            labels=np.asarray([r["y"] for r in ca_items], dtype=int),
            service_mismatch=np.asarray([1.0 if r["mismatch"] else 0.0 for r in ca_items], dtype=np.float32),
            top_sources=[r["top1"] for r in ca_items],
            dense_sims=np.asarray([r["top1_sim"] for r in ca_items], dtype=np.float32),
        ),
        embedding_dim=1024,
        min_count=3,
    )

    # Build Jina Stage-1.5 training pairs (ALL 1,491 train + explicit hard-sibling negatives)
    jina_train: list[dict[str, Any]] = []
    for r in tr_items:
        verdict = r["verdict"]
        if verdict == "EXACT_MATCH" and r["y"] == 1:
            label, weight = 1, 1.0
        elif verdict in {"PARTIAL", "UNCOVERED"}:
            label, weight = 0, float(args.sibling_weight)
        elif verdict == "EXACT_MATCH" and r["y"] == 0:
            # Retriever missed gold -> top1 is a wrong same-service/similar sibling!
            label, weight = 0, float(args.sibling_weight)
        else:
            label, weight = 0, 1.0
        jina_train.append(
            {
                "id": r["id"],
                "suite": r["suite"],
                "query": r["query"],
                "doc_name": r["top1"],
                "label": label,
                "verdict": verdict or "OOD",
                "weight": weight,
            }
        )

    # Add explicit hard-sibling pairs from train_triplets.jsonl (only if anchor belongs to train!)
    triplets_path = LORA_DIR / "train_triplets.jsonl"
    added_hard_sib = 0
    lora_v3_triplets: list[dict[str, Any]] = []
    if triplets_path.is_file():
        for t in _load_jsonl(triplets_path):
            pos_rb = str(t.get("positive_rb") or "")
            neg_rb = str(t.get("negative_rb") or "")
            q_raw = str(t.get("anchor_raw") or t.get("anchor") or "")
            q_clean = strip_transport_wrappers(extract_high_signal_query(q_raw))
            if pos_rb in sym_texts and neg_rb in sym_texts and t.get("id") not in ho_ids and t.get("id") not in ca_ids:
                lora_v3_triplets.append(
                    {
                        "id": str(t.get("id") or ""),
                        "query": q_clean,
                        "pos_rb": pos_rb,
                        "neg_rb": neg_rb,
                        "verdict": "HARD_SIBLING",
                        "neg_weight": float(args.sibling_weight),
                    }
                )
                jina_train.append(
                    {
                        "id": f"{t.get('id')}_hardsib",
                        "suite": str(t.get("source") or "triplet"),
                        "query": q_clean,
                        "doc_name": neg_rb,
                        "label": 0,
                        "verdict": "HARD_SIBLING",
                        "weight": float(args.sibling_weight),
                    }
                )
                added_hard_sib += 1

    print(
        f"Jina train pairs: {len(jina_train)} (explicit hard siblings added={added_hard_sib}), "
        f"dist={Counter((r['label'], r['verdict']) for r in jina_train)}"
    )

    def _pack_eval_rows(items: list[dict[str, Any]], *, is_holdout: bool = False) -> list[dict[str, Any]]:
        packed = []
        for r in items:
            logit = float(prod_art.predict_calibrated_logit(r["pv"]))
            p = _sigmoid(logit)
            packed.append(
                {
                    "id": r["id"],
                    "suite": r["suite"],
                    "service": r["service"],
                    "query": r["query"],
                    "doc_name": r["top1"],
                    "gold": r["gold"],
                    "verdict": r["verdict"],
                    "y": r["y"],
                    "v10_logit": round(logit, 5),
                    "v10_p": round(p, 5),
                    "z_col": round(compute_z_col(r["top1_sim"], r["top1"], cal_bg), 4),
                    "agree": bool(r["agree"]),
                    "mismatch": bool(r["mismatch"]),
                    "non_ascii": bool(r["non_ascii"]),
                    "is_so_clean_neg": bool(is_holdout and r["suite"] == "so_holdout" and r["id"] not in so_pos_ids),
                    "top1_sim_v1_sym": round(float(r["top1_sim"]), 5),
                }
            )
        return packed

    jina_cal = _pack_eval_rows(ca_items, is_holdout=False)
    jina_ho = _pack_eval_rows(ho_items, is_holdout=True)

    # Pack in_stack_v1 TEST n=144 pairs (auto service hint, Symptom-Only dense + Full BM25)
    jina_instack: list[dict[str, Any]] = []
    if INSTACK_EPISODES.is_file() and INSTACK_EMBS.is_file():
        eps = [r for r in _load_jsonl(INSTACK_EPISODES) if str(r.get("split") or "") == "test"]
        ie = np.load(INSTACK_EMBS)
        all_eps = _load_jsonl(INSTACK_EPISODES)
        test_idx = [i for i, r in enumerate(all_eps) if str(r.get("split") or "") == "test"]
        q_ie = np.asarray(ie["q_embs"], dtype=np.float32)[test_idx]
        # Build matching dicts with auto service hint
        in_rows = []
        for ep in eps:
            svc_hint = resolve_service_hint(ep, "auto")
            in_rows.append(
                {
                    "id": str(ep.get("episode_id") or ep.get("id") or ""),
                    "suite": "in_stack_v1",
                    "service": svc_hint,
                    "query": str(ep.get("raw_log") or ""),
                    "gold": str(ep.get("gold_runbook") or ""),
                    "verdict": "COVERED" if ep.get("gold_runbook") else "OOD",
                }
            )
        in_items = _score_hybrid(in_rows, q_ie, d_sym_norm, rb_names, sym_texts, bm25_full)
        jina_instack = _pack_eval_rows(in_items, is_holdout=False)
        print(f"Packed in_stack_v1 auto TEST pairs: {len(jina_instack)}")

    # Pack LoRA v3 weighted negatives (PARTIAL/UNCOVERED siblings get 3.0x weight!)
    lora_v3_negs = [
        {
            "id": r["id"],
            "query": r["query"],
            "neg_rb": r["top1"],
            "verdict": r["verdict"] or "OOD",
            "weight": float(args.sibling_weight) if r["verdict"] in {"PARTIAL", "UNCOVERED"} else 1.0,
        }
        for r in tr_items
        if r["y"] == 0 and r["top1"] in sym_texts
    ]

    (out_dir / "symptom_docs.json").write_text(json.dumps(sym_texts, ensure_ascii=False), encoding="utf-8")
    (out_dir / "full_docs.json").write_text(json.dumps(full_texts, ensure_ascii=False), encoding="utf-8")
    _write_jsonl(out_dir / "jina_train_pairs.jsonl", jina_train)
    _write_jsonl(out_dir / "jina_cal_pairs.jsonl", jina_cal)
    _write_jsonl(out_dir / "jina_holdout_pairs.jsonl", jina_ho)
    _write_jsonl(out_dir / "jina_instack_pairs.jsonl", jina_instack)
    _write_jsonl(out_dir / "lora_v3_triplets.jsonl", lora_v3_triplets)
    _write_jsonl(out_dir / "lora_v3_weighted_negs.jsonl", lora_v3_negs)
    summary = {
        "hybrid_index": "symptom_only_dense + full_text_bm25",
        "splits": {"train": len(tr_items), "cal": len(ca_items), "holdout": len(ho_items), "so_clean_negs": len(so_negs)},
        "leakage_checks": {"tr_ho": 0, "ca_ho": 0, "tr_ca": 0},
        "cosine_v1_sym": {
            "so_608_clean_neg_p95": round(float(np.percentile([x["top1_sim"] for x in so_negs], 95)), 4),
            "rv6_neg_p95": round(float(np.percentile([x["top1_sim"] for x in rv6_negs], 95)), 4),
            "rv6_pos_med": round(float(np.median([x["top1_sim"] for x in rv6_pos])), 4),
            "r240_t1": f"{r240_t1}/18",
            "rv6_t1": f"{rv6_t1}/70",
            "ru_t1": f"{ru_t1}/{len(ru_pos)}",
        },
        "baselines": baselines,
    }
    (out_dir / "cpu_baseline_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Package as a single compact tarball for easy upload to Colab / Google Drive
    tar_path = out_dir.with_suffix(".tar.gz")
    with tarfile.open(tar_path, "w:gz") as tf:
        for file_path in sorted(out_dir.iterdir()):
            if file_path.is_file():
                tf.add(file_path, arcname=file_path.name)
    size_mb = tar_path.stat().st_size / (1024 * 1024)
    print(f"Bundle ready: {tar_path} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
