"""Reproducible 3084d (full_q_no_rr) SRE-Jev trainer with --with-feedback and dual-gate Shadow Swap.

Both gates MUST pass before the target model JSON is atomically replaced:
  1. Local chronological calibration split: cal_fpr <= --max-cal-fpr and cal_mismatch_fast == 0
  2. Frozen global anchor split: anchor_fpr <= --max-anchor-fpr, anchor_wrb == 0, anchor_mismatch_fast == 0
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.tools.log_parser import extract_high_signal_query, strip_transport_wrappers  # noqa: E402
from src.core.config import settings  # noqa: E402
from src.jev.arbiter import JevModelArtifact  # noqa: E402
from src.jev.exemplar_memory import normalize_runbook_source  # noqa: E402
from src.jev.features import (  # noqa: E402
    RetrievalSignals,
    build_pair_feature_vector,
    compute_z_col,
    extract_retrieval_signals,
)
from src.jev.trainer import (  # noqa: E402
    SREJevTrainer,
    clopper_pearson_upper_95,
    evaluate_router_detailed,
    select_conformal_thresholds,
)

DEFAULT_OUT = REPO_ROOT / "data" / "jev_models" / "router_model_v9_lora.json"
DEFAULT_RUNBOOKS_DIR = REPO_ROOT / "data" / "runbooks"
_QUERY_PREFIX = (
    "Instruct: Given an incident error log or operator ticket, "
    "retrieve the matching SRE runbook.\nQuery: "
)
_DEFAULT_BG_SIGMA_FLOOR = 0.04


@dataclass(frozen=True)
class GateSplit:
    """Feature matrix and evaluation metadata for a calibration or global anchor split."""

    features: np.ndarray
    labels: np.ndarray
    service_mismatch: np.ndarray | None = None
    top_sources: list[str] | None = None
    gold_sources: list[str] | None = None
    dense_sims: np.ndarray | None = None


@dataclass(frozen=True)
class DualGateResult:
    """Outcome of training + dual-gate validation for a 3084d candidate artifact."""

    swapped: bool
    reason: str
    failed_gates: tuple[str, ...]
    artifact: JevModelArtifact
    metrics: dict[str, Any]


def _load_split_npz(path: Path) -> GateSplit:
    if not path.is_file():
        raise FileNotFoundError(f"Split archive not found: {path}")
    data = np.load(path, allow_pickle=False)
    features = np.asarray(data["X"], dtype=np.float32)
    labels = np.asarray(data["y"], dtype=int)
    mismatch = np.asarray(data["service_mismatch"], dtype=np.float32) if "service_mismatch" in data else None
    top_sources = [str(v) for v in data["top_sources"].tolist()] if "top_sources" in data else None
    gold_sources = [str(v) for v in data["gold_sources"].tolist()] if "gold_sources" in data else None
    dense_sims = np.asarray(data["dense_sims"], dtype=np.float32) if "dense_sims" in data else None
    return GateSplit(
        features=features,
        labels=labels,
        service_mismatch=mismatch,
        top_sources=top_sources,
        gold_sources=gold_sources,
        dense_sims=dense_sims,
    )


def _extract_top1_dense_sims(split: GateSplit, *, embedding_dim: int = 1024) -> np.ndarray | None:
    """Return top-1 dense similarity per row from explicit array or full_q_no_rr tail."""
    if split.dense_sims is not None and len(split.dense_sims) == len(split.labels):
        return np.asarray(split.dense_sims, dtype=np.float32)
    dense_col = 3 * int(embedding_dim) + 3
    if split.features.ndim == 2 and split.features.shape[1] >= 3 * int(embedding_dim) + 12:
        return np.asarray(split.features[:, dense_col], dtype=np.float32)
    return None


def compute_runbook_bg_stats(
    cal_split: GateSplit,
    *,
    embedding_dim: int = 1024,
    min_count: int = 3,
    sigma_floor: float = _DEFAULT_BG_SIGMA_FLOOR,
) -> dict[str, list[float]]:
    """Compute per-runbook negative background (mu, sigma) strictly from cal_split negatives."""
    if not cal_split.top_sources or len(cal_split.top_sources) != len(cal_split.labels):
        return {}
    dense_sims = _extract_top1_dense_sims(cal_split, embedding_dim=embedding_dim)
    if dense_sims is None:
        return {}

    buckets: dict[str, list[float]] = {}
    all_neg_sims: list[float] = []
    for idx, label in enumerate(cal_split.labels):
        if int(label) != 0:
            continue
        raw_src = cal_split.top_sources[idx]
        key = normalize_runbook_source(raw_src) or Path(str(raw_src).strip()).name
        sim = float(dense_sims[idx])
        if not np.isfinite(sim):
            continue
        all_neg_sims.append(sim)
        if key:
            buckets.setdefault(key, []).append(sim)

    stats: dict[str, list[float]] = {}
    if len(all_neg_sims) >= min_count:
        all_arr = np.asarray(all_neg_sims, dtype=np.float32)
        stats["__global__"] = [
            round(float(np.mean(all_arr)), 6),
            round(float(max(sigma_floor, float(np.std(all_arr)))), 6),
        ]
    for key, vals in sorted(buckets.items()):
        if len(vals) < min_count:
            continue
        arr = np.asarray(vals, dtype=np.float32)
        mu = float(np.mean(arr))
        sigma = float(max(sigma_floor, float(np.std(arr))))
        stats[key] = [round(mu, 6), round(sigma, 6)]
    return stats


def fit_zcol_gate(
    cal_logits: np.ndarray,
    cal_labels: np.ndarray,
    cal_z_cols: np.ndarray,
    *,
    tau_hi: float,
    tau_lo: float = 0.30,
    tau_assist: float = 0.65,
    min_samples: int = 12,
    min_per_class: int = 3,
) -> dict[str, float] | None:
    """Fit 2-feature gray-zone logistic gate on [calibrated_logit, z_col] strictly on cal_split."""
    logits = np.asarray(cal_logits, dtype=np.float32)
    labels = np.asarray(cal_labels, dtype=int)
    z_cols = np.asarray(cal_z_cols, dtype=np.float32)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    mask = (probs >= float(tau_lo)) & (probs < float(tau_hi)) & np.isfinite(logits) & np.isfinite(z_cols)
    if int(np.sum(mask)) < min_samples:
        return None
    y_g = labels[mask]
    n_pos = int(np.sum(y_g == 1))
    n_neg = int(np.sum(y_g == 0))
    if n_pos < min_per_class or n_neg < min_per_class:
        return None

    X_g = np.column_stack([logits[mask], z_cols[mask]]).astype(np.float32)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_g)
    clf = LogisticRegression(alpha=1.0, class_weight="balanced", max_iter=1000)
    clf.fit(X_s, y_g)
    return {
        "w_v10": round(float(clf.coef_[0][0]), 6),
        "w_zcol": round(float(clf.coef_[0][1]), 6),
        "b": round(float(clf.intercept_[0]), 6),
        "mean_v10": round(float(scaler.mean_[0]), 6),
        "std_v10": round(float(max(1e-6, scaler.scale_[0])), 6),
        "mean_zcol": round(float(scaler.mean_[1]), 6),
        "std_zcol": round(float(max(1e-6, scaler.scale_[1])), 6),
        "tau_assist": round(float(tau_assist), 4),
    }


def vectorize_feedback_jsonl(
    feedback_path: Path,
    *,
    onnx_path: Path,
    runbooks_dir: Path,
    embedding_dim: int = 1024,
    max_len: int = 384,
    sample_weight: float = 2.0,
    embedder: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]] | None:
    """Embed usable feedback_dataset.jsonl rows into full_q_no_rr vectors with real hybrid RRF+BM25."""
    if not feedback_path.is_file():
        return None
    if embedder is None and not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found for feedback vectorization: {onnx_path}")
    if not runbooks_dir.is_dir():
        raise FileNotFoundError(f"Runbooks directory not found: {runbooks_dir}")

    rows: list[tuple[str, str, int, str | None]] = []
    for line in feedback_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        raw_log = str(row.get("cleaned_log") or row.get("raw_log") or row.get("query") or "").strip()
        rb_name = normalize_runbook_source(row.get("runbook_source") or row.get("runbook_file"))
        if not raw_log or not rb_name:
            continue
        rb_path = runbooks_dir / rb_name
        if not rb_path.is_file():
            continue
        label = 1 if bool(row.get("helpful", False)) else 0
        det_svc = str(row.get("service_name") or row.get("service") or row.get("detected_service") or "").strip() or None
        rows.append((raw_log, rb_name, label, det_svc))

    if not rows:
        return None

    from src.rag.bm25 import BM25Scorer

    if embedder is None:
        from src.rag.vector_store import _OnnxTextEmbedder

        embedder = _OnnxTextEmbedder(onnx_path, max_len=max_len)

    # Index all runbooks once so feedback features match live hybrid RRF + BM25 retrieval (zero skew).
    rb_paths = sorted(runbooks_dir.glob("*.md"))
    doc_names: list[str] = []
    doc_titles: list[str] = []
    doc_texts: list[str] = []
    bm25_chunks: list[dict[str, Any]] = []
    for path in rb_paths:
        text = path.read_text(encoding="utf-8")[:1600]
        name = path.name
        title = name.replace(".md", "").replace("_", " ")
        doc_names.append(name)
        doc_titles.append(title)
        doc_texts.append(text)
        bm25_chunks.append({"id": name, "document": text, "metadata": {"title": title}})

    src_to_idx = {name: i for i, name in enumerate(doc_names)}
    bm25 = BM25Scorer()
    bm25.fit(bm25_chunks)

    raw_doc_embs = np.vstack(embedder.embed(doc_texts, batch_size=8)).astype(np.float32)
    doc_norms = np.maximum(np.linalg.norm(raw_doc_embs, axis=1, keepdims=True), 1e-8)
    doc_embs = raw_doc_embs / doc_norms

    clean_queries = [strip_transport_wrappers(extract_high_signal_query(raw_log)) for raw_log, _rb, _y, _s in rows]
    prefixed_queries = [q if q.startswith("Instruct:") else f"{_QUERY_PREFIX}{q}" for q in clean_queries]
    raw_q_embs = np.vstack(embedder.embed(prefixed_queries, batch_size=8)).astype(np.float32)

    feats: list[np.ndarray] = []
    labels: list[int] = []
    fb_groups: list[str] = []
    for idx, (_raw_log, rb_name, label, det_svc) in enumerate(rows):
        qe = np.asarray(raw_q_embs[idx], dtype=np.float32)
        if qe.size != embedding_dim or doc_embs.shape[1] != embedding_dim:
            raise ValueError(
                f"Feedback embedding dim mismatch: expected {embedding_dim}, "
                f"got query={qe.size}, doc={doc_embs.shape[1]}"
            )
        qn = qe / max(float(np.linalg.norm(qe)), 1e-8)
        sims = doc_embs @ qn
        dense_order = [int(x) for x in np.argsort(-sims)[:20]]
        dense_rank_map = {di: rank for rank, di in enumerate(dense_order, start=1)}

        q_clean = clean_queries[idx]
        bm25_hits = bm25.score(q_clean)
        bm25_rank_map = {
            src_to_idx[str(h["id"])]: rank
            for rank, h in enumerate(bm25_hits[:20], start=1)
            if str(h["id"]) in src_to_idx
        }

        all_cand = sorted(set(dense_rank_map) | set(bm25_rank_map))
        rrf_scores: dict[int, float] = {}
        for di in all_cand:
            score = 0.0
            if di in dense_rank_map:
                score += 1.0 / (60.0 + dense_rank_map[di])
            if di in bm25_rank_map:
                score += 1.0 / (60.0 + bm25_rank_map[di])
            rrf_scores[di] = score
        top5_indices = sorted(rrf_scores.keys(), key=lambda di: (-rrf_scores[di], -float(sims[di]), di))[:5]
        matches = [
            {
                "source_file": doc_names[di],
                "title": doc_titles[di],
                "relevance_distance": max(0.0, 1.0 - max(0.0, min(1.0, float(sims[di])))),
                "rrf_score": rrf_scores[di],
                "bm25_rank": bm25_rank_map.get(di),
            }
            for di in top5_indices
        ]
        if not top5_indices:
            continue
        top1_idx = top5_indices[0]
        de = doc_embs[top1_idx]
        eff_label = 1 if (label == 1 and doc_names[top1_idx] == rb_name) else 0
        sig: RetrievalSignals = extract_retrieval_signals(
            q_clean,
            matches,
            detected_service=det_svc,
            telemetry_grounded=False,
        )
        feats.append(build_pair_feature_vector(qe, de, sig, "full_q_no_rr"))
        labels.append(eff_label)
        fb_groups.append(doc_names[top1_idx])

    X_fb = np.vstack(feats).astype(np.float32)
    y_fb = np.asarray(labels, dtype=int)
    w_fb = np.full(len(y_fb), float(sample_weight), dtype=np.float32)
    return X_fb, y_fb, w_fb, fb_groups


def _count_wrb(split: GateSplit, preds: np.ndarray) -> int:
    if split.top_sources is None or split.gold_sources is None:
        return 0
    wrb = 0
    for idx, fire in enumerate(preds):
        if not fire:
            continue
        gold = normalize_runbook_source(split.gold_sources[idx])
        top = normalize_runbook_source(split.top_sources[idx])
        if gold and top != gold:
            wrb += 1
    return wrb


def _count_mismatch_fast(split: GateSplit, preds: np.ndarray) -> int:
    if split.service_mismatch is None:
        return 0
    mismatch_mask = np.asarray(split.service_mismatch, dtype=np.float32) >= 0.5
    return int(np.sum(mismatch_mask & preds))


def _load_feedback_summary(feedback_path: Path) -> tuple[int, int]:
    """Count usable positive/negative records in sanitized feedback_dataset.jsonl."""
    if not feedback_path.is_file():
        return 0, 0
    pos = neg = 0
    for line in feedback_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        helpful = bool(row.get("helpful", False))
        rb = normalize_runbook_source(row.get("runbook_source") or row.get("runbook_file"))
        if helpful and rb:
            pos += 1
        elif not helpful:
            neg += 1
    return pos, neg


def train_and_gate_3084(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    cal_split: GateSplit,
    anchor_split: GateSplit,
    *,
    out_path: Path,
    sample_weights: np.ndarray | None = None,
    train_groups: list[str] | np.ndarray | None = None,
    feedback_features: np.ndarray | None = None,
    feedback_labels: np.ndarray | None = None,
    feedback_weights: np.ndarray | None = None,
    feedback_groups: list[str] | np.ndarray | None = None,
    regularization_c: float = 0.2,
    max_cal_fpr: float = 0.01,
    max_anchor_fpr: float = 0.01,
    embedding_model: str | None = None,
    embedding_dim: int = 1024,
    min_dense_margin: float = 0.05,
    requires_onnx: bool = True,
    tau_assist: float = 0.65,
    version: str | None = None,
) -> DualGateResult:
    """Fit full_q_no_rr linear router with GroupKFold OOF Platt, cal z_col gate, and dual-gate swap."""
    X_tr = np.asarray(train_features, dtype=np.float32)
    y_tr = np.asarray(train_labels, dtype=int)
    w_tr = (
        np.ones(len(y_tr), dtype=np.float32)
        if sample_weights is None
        else np.asarray(sample_weights, dtype=np.float32)
    )
    g_tr: np.ndarray | None = None
    if train_groups is not None and len(train_groups) == len(y_tr):
        g_tr = np.asarray([normalize_runbook_source(str(g)) or str(g) for g in train_groups], dtype=object)

    if feedback_features is not None and feedback_labels is not None and len(feedback_labels) > 0:
        X_fb = np.asarray(feedback_features, dtype=np.float32)
        y_fb = np.asarray(feedback_labels, dtype=int)
        w_fb = (
            np.full(len(y_fb), 2.0, dtype=np.float32)
            if feedback_weights is None
            else np.asarray(feedback_weights, dtype=np.float32)
        )
        X_tr = np.vstack([X_tr, X_fb])
        y_tr = np.concatenate([y_tr, y_fb])
        w_tr = np.concatenate([w_tr, w_fb])
        if g_tr is not None:
            if feedback_groups is not None and len(feedback_groups) == len(y_fb):
                g_fb = np.asarray([normalize_runbook_source(str(g)) or str(g) for g in feedback_groups], dtype=object)
            else:
                g_fb = np.asarray([f"__feedback_{i}" for i in range(len(y_fb))], dtype=object)
            g_tr = np.concatenate([g_tr, g_fb])

    alpha = 1.0 / max(1e-6, float(regularization_c))
    pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=1000),
    )
    pipeline.fit(X_tr, y_tr, logisticregression__sample_weight=w_tr)
    scaler: StandardScaler = pipeline.named_steps["standardscaler"]
    clf: LogisticRegression = pipeline.named_steps["logisticregression"]

    _, counts = np.unique(y_tr, return_counts=True)
    min_count = int(counts.min()) if len(counts) >= 2 else 0
    cv_mode = "identity"
    platt_a, platt_b = 1.0, 0.0
    if min_count >= 2:
        n_splits = min(5, min_count)
        oof_logits: np.ndarray | None = None
        if g_tr is not None:
            unique_groups = sorted({str(g) for g in g_tr if str(g).strip()})
            if len(unique_groups) >= 2:
                gkf_splits = min(5, len(unique_groups))
                try:
                    gkf = GroupKFold(n_splits=gkf_splits)
                    # Ensure every training fold contains both classes before calling cross_val_predict.
                    all_folds_valid = all(
                        len(np.unique(y_tr[tr_idx])) >= 2 for tr_idx, _va_idx in gkf.split(X_tr, y_tr, g_tr)
                    )
                    if all_folds_valid:
                        oof_logits = cross_val_predict(
                            make_pipeline(
                                StandardScaler(),
                                LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=1000),
                            ),
                            X_tr,
                            y_tr,
                            groups=g_tr,
                            cv=gkf,
                            method="decision_function",
                            params={"logisticregression__sample_weight": w_tr},
                        )
                        cv_mode = f"group_kfold_{gkf_splits}"
                except ValueError:
                    oof_logits = None
        if oof_logits is None:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            oof_logits = cross_val_predict(
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=1000),
                ),
                X_tr,
                y_tr,
                cv=cv,
                method="decision_function",
                params={"logisticregression__sample_weight": w_tr},
            )
            cv_mode = f"stratified_kfold_{n_splits}"
        platt_a, platt_b = SREJevTrainer._fit_platt_scaling(oof_logits, y_tr, w_tr)

    resolved_version = version or datetime.now(timezone.utc).strftime("v10_retrain_%Y%m%d%H%M%S")
    draft_artifact = JevModelArtifact(
        version=resolved_version,
        coef=[float(v) for v in clf.coef_[0]],
        intercept=float(clf.intercept_[0]),
        platt_a=platt_a,
        platt_b=platt_b,
        feature_dim=int(X_tr.shape[1]),
        scaler_mean=[float(v) for v in scaler.mean_],
        scaler_scale=[float(v) for v in scaler.scale_],
        embedding_model=embedding_model or settings.embedding_model,
        embedding_dim=int(embedding_dim),
        model_type="linear",
        min_dense_margin=float(min_dense_margin),
        pair_mode="full_q_no_rr",
        requires_onnx=bool(requires_onnx),
    )

    cal_logits = np.asarray([draft_artifact.predict_calibrated_logit(row) for row in cal_split.features], dtype=np.float32)
    cal_probs = 1.0 / (1.0 + np.exp(-np.clip(cal_logits, -30.0, 30.0)))
    tau_hi, tau_lo, cal_upper_95 = select_conformal_thresholds(
        cal_probs,
        cal_split.labels,
        service_mismatch=cal_split.service_mismatch,
        max_cal_fpr=max_cal_fpr,
    )
    cal_preds = cal_probs >= tau_hi
    cal_metrics = evaluate_router_detailed(cal_probs, cal_split.labels, threshold=tau_hi)
    cal_mismatch_fast = _count_mismatch_fast(cal_split, cal_preds)

    # Strictly cal-only negative background statistics + 2-feature gray-zone FAST_ASSIST gate.
    runbook_bg_stats = compute_runbook_bg_stats(cal_split, embedding_dim=embedding_dim)
    zcol_gate: dict[str, float] | None = None
    cal_dense_sims = _extract_top1_dense_sims(cal_split, embedding_dim=embedding_dim)
    if runbook_bg_stats and cal_dense_sims is not None and cal_split.top_sources:
        cal_z_cols = np.asarray(
            [
                compute_z_col(
                    float(cal_dense_sims[i]),
                    normalize_runbook_source(cal_split.top_sources[i]) or cal_split.top_sources[i],
                    runbook_bg_stats,
                )
                for i in range(len(cal_split.labels))
            ],
            dtype=np.float32,
        )
        zcol_gate = fit_zcol_gate(
            cal_logits,
            cal_split.labels,
            cal_z_cols,
            tau_hi=tau_hi,
            tau_assist=tau_assist,
        )

    anchor_probs = np.asarray([draft_artifact.predict_proba(row) for row in anchor_split.features], dtype=np.float32)
    anchor_preds = anchor_probs >= tau_hi
    anchor_metrics = evaluate_router_detailed(anchor_probs, anchor_split.labels, threshold=tau_hi)
    anchor_neg_mask = anchor_split.labels == 0
    anchor_neg_errors = int(np.sum(anchor_preds & anchor_neg_mask))
    anchor_neg_total = int(np.sum(anchor_neg_mask))
    anchor_upper_95 = clopper_pearson_upper_95(anchor_neg_errors, anchor_neg_total)
    anchor_wrb = _count_wrb(anchor_split, anchor_preds)
    anchor_mismatch_fast = _count_mismatch_fast(anchor_split, anchor_preds)

    failed_gates: list[str] = []
    if cal_metrics["neg_fpr"] > max_cal_fpr:
        failed_gates.append(f"cal_fpr_exceeded:{cal_metrics['neg_fpr']:.4f}>{max_cal_fpr:.4f}")
    if cal_mismatch_fast > 0:
        failed_gates.append(f"cal_service_mismatch_fast:{cal_mismatch_fast}")
    if anchor_metrics["neg_fpr"] > max_anchor_fpr:
        failed_gates.append(f"anchor_fpr_exceeded:{anchor_metrics['neg_fpr']:.4f}>{max_anchor_fpr:.4f}")
    if anchor_wrb > 0:
        failed_gates.append(f"anchor_wrb_nonzero:{anchor_wrb}")
    if anchor_mismatch_fast > 0:
        failed_gates.append(f"anchor_service_mismatch_fast:{anchor_mismatch_fast}")

    summary_metrics: dict[str, Any] = {
        "tau_hi": tau_hi,
        "tau_lo": tau_lo,
        "cal_fpr_upper_95": cal_upper_95,
        "cal_neg_fpr": cal_metrics["neg_fpr"],
        "cal_fast_path_rate": cal_metrics["fast_path_rate"],
        "cal_mismatch_fast": cal_mismatch_fast,
        "anchor_neg_fpr": anchor_metrics["neg_fpr"],
        "anchor_fpr_upper_95": anchor_upper_95,
        "anchor_wrb": anchor_wrb,
        "anchor_mismatch_fast": anchor_mismatch_fast,
        "balanced_accuracy": cal_metrics["balanced_accuracy"],
        "pr_auc": cal_metrics["pr_auc"],
        "platt_cv_mode": cv_mode,
        "bg_stats_runbooks": len(runbook_bg_stats),
        "zcol_gate_enabled": zcol_gate is not None,
    }
    artifact_metrics = {
        k: float(v) for k, v in summary_metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    finalized = JevModelArtifact(
        version=draft_artifact.version,
        coef=draft_artifact.coef,
        intercept=draft_artifact.intercept,
        platt_a=draft_artifact.platt_a,
        platt_b=draft_artifact.platt_b,
        feature_dim=draft_artifact.feature_dim,
        scaler_mean=draft_artifact.scaler_mean,
        scaler_scale=draft_artifact.scaler_scale,
        metrics=artifact_metrics,
        tau_hi=tau_hi,
        tau_lo=tau_lo,
        cal_fpr_upper_95=cal_upper_95,
        embedding_model=draft_artifact.embedding_model,
        embedding_dim=draft_artifact.embedding_dim,
        model_type="linear",
        min_dense_margin=draft_artifact.min_dense_margin,
        pair_mode="full_q_no_rr",
        requires_onnx=draft_artifact.requires_onnx,
        runbook_bg_stats=runbook_bg_stats or None,
        zcol_gate=zcol_gate,
    )

    if failed_gates:
        return DualGateResult(
            swapped=False,
            reason=";".join(failed_gates),
            failed_gates=tuple(failed_gates),
            artifact=finalized,
            metrics=summary_metrics,
        )

    SREJevTrainer.save_artifact_atomic(finalized, out_path)
    return DualGateResult(
        swapped=True,
        reason="dual_gate_accepted",
        failed_gates=(),
        artifact=finalized,
        metrics=summary_metrics,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrain 3084d full_q_no_rr SRE-Jev with dual-gate Shadow Swap.")
    parser.add_argument("--train-npz", type=Path, required=True, help="NPZ with X (N, 3084), y (N,), optional sample_weights")
    parser.add_argument("--cal-npz", type=Path, required=True, help="Chronological local calibration split NPZ")
    parser.add_argument("--anchor-npz", type=Path, required=True, help="Frozen global anchor split NPZ")
    parser.add_argument("--with-feedback", action="store_true", help="Replay feedback features alongside base training pool")
    parser.add_argument("--feedback-npz", type=Path, default=None, help="Precomputed feedback feature NPZ (X, y, optional sample_weights)")
    parser.add_argument("--feedback-jsonl", type=Path, default=Path(settings.jev_feedback_path))
    parser.add_argument("--onnx", type=Path, default=None, help="ONNX encoder path to inline-vectorize feedback JSONL")
    parser.add_argument("--runbooks-dir", type=Path, default=DEFAULT_RUNBOOKS_DIR, help="Runbooks directory for feedback vectorization")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--c", type=float, default=0.2, help="Inverse L2 regularization strength C")
    parser.add_argument("--max-cal-fpr", type=float, default=0.01)
    parser.add_argument("--max-anchor-fpr", type=float, default=0.01)
    parser.add_argument("--tau-assist", type=float, default=0.65, help="Gray-zone zcol_gate threshold for FAST_ASSIST")
    parser.add_argument("--embedding-model", type=str, default=settings.embedding_model)
    parser.add_argument("--embedding-dim", type=int, default=1024)
    parser.add_argument("--min-dense-margin", type=float, default=0.05)
    parser.add_argument("--no-requires-onnx", action="store_true")
    parser.add_argument("--version", type=str, default=None)
    args = parser.parse_args()

    train_data = np.load(args.train_npz, allow_pickle=False)
    train_features = np.asarray(train_data["X"], dtype=np.float32)
    train_labels = np.asarray(train_data["y"], dtype=int)
    sample_weights = (
        np.asarray(train_data["sample_weights"], dtype=np.float32) if "sample_weights" in train_data else None
    )
    train_groups: list[str] | None = None
    if "groups" in train_data:
        train_groups = [str(v) for v in train_data["groups"].tolist()]
    elif "top_sources" in train_data:
        train_groups = [str(v) for v in train_data["top_sources"].tolist()]

    cal_split = _load_split_npz(args.cal_npz)
    anchor_split = _load_split_npz(args.anchor_npz)

    fb_x: np.ndarray | None = None
    fb_y: np.ndarray | None = None
    fb_w: np.ndarray | None = None
    fb_groups: list[str] | None = None
    if args.with_feedback:
        pos_n, neg_n = _load_feedback_summary(args.feedback_jsonl)
        print(f"Feedback JSONL summary ({args.feedback_jsonl}): usable pos={pos_n}, neg={neg_n}")
        if args.feedback_npz is not None:
            if not args.feedback_npz.is_file():
                raise FileNotFoundError(f"Feedback NPZ not found: {args.feedback_npz}")
            fb_data = np.load(args.feedback_npz, allow_pickle=False)
            fb_x = np.asarray(fb_data["X"], dtype=np.float32)
            fb_y = np.asarray(fb_data["y"], dtype=int)
            fb_w = np.asarray(fb_data["sample_weights"], dtype=np.float32) if "sample_weights" in fb_data else None
            if "groups" in fb_data:
                fb_groups = [str(v) for v in fb_data["groups"].tolist()]
            elif "top_sources" in fb_data:
                fb_groups = [str(v) for v in fb_data["top_sources"].tolist()]
        elif pos_n + neg_n > 0:
            if args.onnx is not None:
                vec = vectorize_feedback_jsonl(
                    args.feedback_jsonl,
                    onnx_path=args.onnx,
                    runbooks_dir=args.runbooks_dir,
                    embedding_dim=args.embedding_dim,
                )
                if vec is not None:
                    fb_x, fb_y, fb_w, fb_groups = vec
                    print(f"Inline-vectorized {len(fb_y)} feedback rows from {args.feedback_jsonl}")
            else:
                raise ValueError(
                    "--with-feedback found usable JSONL feedback rows; pass --feedback-npz or "
                    "--onnx (+ --runbooks-dir) matching --embedding-model to prevent silent encoder skew."
                )

    result = train_and_gate_3084(
        train_features,
        train_labels,
        cal_split,
        anchor_split,
        out_path=args.out,
        sample_weights=sample_weights,
        train_groups=train_groups,
        feedback_features=fb_x,
        feedback_labels=fb_y,
        feedback_weights=fb_w,
        feedback_groups=fb_groups,
        regularization_c=args.c,
        max_cal_fpr=args.max_cal_fpr,
        max_anchor_fpr=args.max_anchor_fpr,
        embedding_model=args.embedding_model,
        embedding_dim=args.embedding_dim,
        min_dense_margin=args.min_dense_margin,
        requires_onnx=not args.no_requires_onnx,
        tau_assist=args.tau_assist,
        version=args.version,
    )
    print(json.dumps({"swapped": result.swapped, "reason": result.reason, "metrics": result.metrics}, indent=2))
    return 0 if result.swapped else 2


if __name__ == "__main__":
    raise SystemExit(main())
