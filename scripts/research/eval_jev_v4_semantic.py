"""SRE-Jev v4-semantic: fresh from-scratch training, ablation, and standalone frozen-holdout evaluation.

Key guarantees (strictly leak-free, zero shortcuts):
1. Vectorizes all datasets once (``n_results=5``, distinct-``source_file`` dense margin,
   384-dim normalized embeddings, optional ``Xenova/ms-marco-MiniLM-L-6-v2`` reranker score)
   and caches to gitignored ``data/external/jev_v4_feature_cache.npz``.
2. Excludes all ``hard_paraphrase_dev`` and ``hard_paraphrase_holdout`` texts from
   ``real_incidents_se.jsonl`` before splitting clean real SO data chronologically:
   older 25% -> ``so_cal_slice`` (disjoint inside ``cal``), newer 75% -> ``so_holdout`` (frozen gate).
3. Computes ``exemplar_pos_sim``, ``exemplar_neg_sim``, ``exemplar_margin`` strictly
   out-of-fold (leave-one-cluster-out inside ``train``; ``cal`` looks up only in ``train``;
   ``hard_paraphrase_holdout`` looks up only in ``DEV`` bank — zero peeking!).
4. Applies 40% exemplar-dropout on ``train`` positives so learned models cannot lazily rely
   on ``exemplar_pos_sim`` alone and must generalize to cold-start paraphrases.
5. Trains fresh from scratch:
   - ``baseline_v3`` (unmodified production ``router_model.json`` control)
   - ``v4_no_exemplar_lr`` (12 features, ZERO exemplar features)
   - ``v4_lr`` (15 features, ``alpha`` & ``w_dev`` tuned via ``GroupKFold(5)``)
   - ``v4_mlp`` (15 features, 16-unit ReLU, NO ``early_stopping=True``, ``alpha`` via
     ``GroupKFold(5)``, OOF Platt scaling over raw MLP logits, pure JSON weights)
   - ``v4_lr_rerank`` & ``v4_mlp_rerank`` (16 features, ablated EN vs RU)
6. Evaluates every candidate **standalone** (``exemplar_memory=None``, zero manual kNN bypass!)
   across ``max_cal_fpr in {0.0, 0.01, 0.02}`` on all 3 frozen benchmarks, AND reports
   ``cold_start`` (exemplar features zeroed) alongside ``warm`` on ``hard_paraphrase_holdout``.
7. Overwrites ``data/jev_models/router_model.json`` ONLY when ``--promote`` is explicitly passed
   AND a standalone learned ``v4`` model clears every single gate simultaneously.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.agent.tools import get_vector_store
from src.agent.tools.log_parser import strip_transport_wrappers
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import (
    V4_NO_EXEMPLAR_FEATURE_COUNT,
    V4_RERANK_FEATURE_COUNT,
    V4_SCALAR_FEATURE_COUNT,
    _canonical_service,
    extract_retrieval_signals,
)
from src.jev.trainer import (
    SREJevTrainer,
    clopper_pearson_upper_95,
    evaluate_router_detailed,
    select_conformal_thresholds,
)
from src.rag.reranker import RunbookReranker
from src.rag.retriever import RunbookRetriever

CACHE_PATH = Path("data/external/jev_v4_feature_cache.npz")
OUT_PATH = Path("benchmarks/results/jev_v4_semantic_eval.json")
_BASE_ID_RE = re.compile(r"^(cl_\d+)_")

_V4_FEAT_NAMES = [
    "top1_rrf",
    "top2_rrf",
    "rrf_margin",
    "top1_dense_sim",
    "bm25_hit",
    "service_match",
    "has_fatal",
    "has_exc",
    "service_mismatch",
    "bm25_is_top1",
    "telemetry_grounded",
    "top1_top2_dense_margin",
    "exemplar_pos_sim",
    "exemplar_neg_sim",
    "exemplar_margin",
    "rerank_score",
]


def _has_non_ascii(text: str) -> bool:
    return any(ord(ch) > 127 for ch in text)


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.where(norms < 1e-8, 0.0, arr / np.maximum(norms, 1e-8))


def _apply_platt(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    z = np.clip(a * logits.astype(np.float64) + b, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def _base_incident_cluster(row_id: str, fallback: str) -> str:
    m = _BASE_ID_RE.match(row_id)
    return m.group(1) if m else fallback


def _load_all_splits(project_root: Path) -> dict[str, list[dict[str, Any]]]:
    pool = [
        json.loads(line)
        for line in (project_root / "data" / "external" / "jev_training_pool.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dev = [
        json.loads(line)
        for line in Path("benchmarks/results/hard_paraphrase_dev.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ho = [
        json.loads(line)
        for line in Path("benchmarks/results/hard_paraphrase_holdout.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    adv = json.loads((project_root / "data" / "jev_adversarial_eval.json").read_text(encoding="utf-8"))
    se_all = [
        json.loads(line)
        for line in (project_root / "data" / "real_incidents_se.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Strictly exclude every DEV and HOLDOUT text from real_incidents_se before splitting!
    excluded_texts = {str(r["raw_log"]).strip() for r in dev + ho}
    ho_texts = {str(r["raw_log"]).strip() for r in ho}
    pool_texts = {str(r.get("log") or "").strip() for r in pool}
    assert not (ho_texts & pool_texts), f"Leak detected: {len(ho_texts & pool_texts)} HOLDOUT texts in pool!"
    assert not (ho_texts & {str(r['raw_log']).strip() for r in dev}), "Leak detected: HOLDOUT overlaps DEV!"

    se_clean = [r for r in se_all if str(r.get("raw_log") or "").strip() not in excluded_texts]
    se_clean.sort(key=lambda r: (str(r.get("timestamp") or ""), str(r.get("question_id") or "")))
    split_at = int(len(se_clean) * 0.25)
    so_cal = se_clean[:split_at]
    so_holdout = se_clean[split_at:]

    # Sanity check: zero overlap across all evaluation sets and cal.
    cal_texts = {str(r["raw_log"]).strip() for r in so_cal}
    so_ho_texts = {str(r["raw_log"]).strip() for r in so_holdout}
    assert not (cal_texts & so_ho_texts), "Leak: so_cal overlaps so_holdout"
    assert not (cal_texts & ho_texts), "Leak: so_cal overlaps hard_holdout"
    assert not (so_ho_texts & ho_texts), "Leak: so_holdout overlaps hard_holdout"

    return {
        "pool": pool,
        "dev": dev,
        "hard_holdout": ho,
        "adv": adv,
        "so_cal": so_cal,
        "so_holdout": so_holdout,
    }


def _vectorize_split(
    name: str,
    records: list[dict[str, Any]],
    retriever: RunbookRetriever,
    store: Any,
    chunk_ids: list[str],
    chunk_docs: list[str],
    chunk_metas: list[dict[str, Any]],
    chunk_emb_norm: np.ndarray,
    *,
    reranker: RunbookReranker | None = None,
) -> dict[str, np.ndarray]:
    import time

    t0 = time.perf_counter()
    valid_recs: list[dict[str, Any]] = []
    clean_queries: list[str] = []
    for rec in records:
        raw_log = str(rec.get("log") or rec.get("raw_log") or "").strip()
        if not raw_log:
            continue
        valid_recs.append(rec)
        clean_queries.append(strip_transport_wrappers(raw_log))

    print(f"Vectorizing split '{name}' ({len(clean_queries)} rows) via batched exact RRF...", flush=True)
    # Batch-embed sanitized queries once (matches production ExemplarMemory + ChromaDB dense search).
    q_embs_list: list[np.ndarray] = []
    bs = 128
    for start in range(0, len(clean_queries), bs):
        batch = clean_queries[start : start + bs]
        q_embs_list.append(_normalize_rows(np.asarray(store.generate_embeddings(batch), dtype=np.float32)))
        if (start + bs) % 512 == 0 or start + bs >= len(clean_queries):
            print(f"  [{name}] embedded {min(start + bs, len(clean_queries))}/{len(clean_queries)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    q_emb_all = np.vstack(q_embs_list) if q_embs_list else np.zeros((0, 384), dtype=np.float32)

    # Exact cosine similarity against all KB chunks in one BLAS matmul.
    sim_mat = q_emb_all @ chunk_emb_norm.T  # (n_queries, n_chunks)
    top_k = 5
    fetch_k = max(top_k * 4, 10)
    pool_k = max(top_k, settings.rerank_top_k)

    kept_idx: list[int] = []
    base_feats: list[list[float]] = []
    top1_docs: list[str] = []
    labels: list[int] = []
    top1_sources: list[str] = []
    gt_sources: list[str] = []
    services: list[str] = []
    groups: list[str] = []
    clusters: list[str] = []
    kinds: list[str] = []
    non_ascii: list[int] = []
    langs: list[str] = []
    ids: list[str] = []

    for i, (rec, query) in enumerate(zip(valid_recs, clean_queries, strict=True)):
        row_sims = sim_mat[i]
        # Exact top fetch_k dense candidates matching ChromaDB cosine distance (1 - cos_sim).
        dense_order = np.argpartition(-row_sims, min(fetch_k, len(row_sims) - 1))[:fetch_k]
        dense_order = dense_order[np.argsort(-row_sims[dense_order])]
        dense_results = [
            {
                "id": chunk_ids[int(ci)],
                "document": chunk_docs[int(ci)],
                "metadata": chunk_metas[int(ci)],
                "distance": max(0.0, min(2.0, 1.0 - float(row_sims[int(ci)]))),
            }
            for ci in dense_order
        ]
        bm25_results = retriever._get_bm25_results(query, fetch_k)
        fused = retriever._fuse_rankings(dense_results, bm25_results)

        # Build chunk_id -> exact cosine distance map so BM25-only hits also get real cosine distance.
        id_to_dist = {chunk_ids[ci]: max(0.0, min(2.0, 1.0 - float(row_sims[ci]))) for ci in range(len(chunk_ids))}
        best_by_source: dict[str, dict[str, Any]] = {}
        for entry in fused:
            meta = entry["metadata"]
            source_file = str(meta.get("source_file") or "")
            dedup_key = source_file or entry["id"]
            existing = best_by_source.get(dedup_key)
            if existing is None or entry["rrf_score"] > existing["rrf_score"]:
                rel_dist = entry["relevance_distance"]
                if rel_dist is None:
                    rel_dist = round(id_to_dist.get(entry["id"], 1.0), 4)
                best_by_source[dedup_key] = {
                    "source_file": source_file,
                    "title": meta.get("title"),
                    "relevance_distance": rel_dist,
                    "dense_rank": entry["dense_rank"],
                    "bm25_rank": entry["bm25_rank"],
                    "rrf_score": round(entry["rrf_score"], 6),
                    "matched_content": entry["document"],
                }

        rerank_pool = sorted(best_by_source.values(), key=lambda e: e["rrf_score"], reverse=True)[:pool_k]
        svc = rec.get("service")
        pref_svc = svc if not rec.get("wrong_service_pair") else None
        if pref_svc and str(pref_svc).strip():
            svc_key = str(pref_svc).lower().strip()
            rerank_pool = sorted(
                rerank_pool,
                key=lambda e: (0 if svc_key in e["source_file"].lower() else 1, -e["rrf_score"]),
            )

        forced_src = rec.get("forced_source")
        if forced_src:
            hit = [m for m in rerank_pool if str(m.get("source_file", "")) == forced_src]
            rest = [m for m in rerank_pool if str(m.get("source_file", "")) != forced_src]
            if not hit:
                continue
            matches = (hit + rest)[:top_k]
        else:
            matches = rerank_pool[:top_k]

        sig = extract_retrieval_signals(
            query,
            matches,
            detected_service=svc,
            telemetry_grounded=bool(rec.get("telemetry_grounded", False)),
            rerank_score=0.0,
        )
        top_src = Path(str(matches[0].get("source_file", ""))).name if matches else ""
        top_doc = (
            f"{matches[0].get('title') or ''} {matches[0].get('matched_content') or ''}".strip()[:600]
            if matches
            else ""
        )
        expected = rec.get("expected_source")
        if rec.get("label") == 1 and expected and name in ("pool", "adv"):
            label = 1 if str(expected) in top_src else 0
        else:
            label = int(rec.get("label", 0))

        row_id = str(rec.get("id") or rec.get("question_id") or f"{name}_{i + 1}")
        raw_src = str(rec.get("source") or rec.get("group") or f"grp:{row_id}")
        group = raw_src.split(":", 1)[1] if raw_src.startswith("runbook") and ":" in raw_src else raw_src
        cluster = _base_incident_cluster(row_id, row_id)
        lang = str(rec.get("lang") or ("ru" if _has_non_ascii(query) else "en"))

        kept_idx.append(i)
        base_feats.append(sig.as_list_v4_no_exemplar())
        top1_docs.append(top_doc)
        labels.append(label)
        top1_sources.append(top_src)
        gt_sources.append(Path(str(rec.get("runbook_source") or "")).name)
        services.append(_canonical_service(svc) or "")
        groups.append(group)
        clusters.append(cluster)
        kinds.append(str(rec.get("kind") or ("pos" if label == 1 else "neg")))
        non_ascii.append(1 if _has_non_ascii(query) else 0)
        langs.append(lang)
        ids.append(row_id)

    rerank_scores = np.zeros(len(kept_idx), dtype=np.float32)
    if reranker is not None:
        print(f"  [{name}] scoring top-1 cross-encoder rerank_score ({len(kept_idx)} pairs)...", flush=True)
        for pos, qi in enumerate(kept_idx):
            if top1_docs[pos]:
                try:
                    sc = reranker._get_scores(clean_queries[qi], [top1_docs[pos]])
                    if sc:
                        rerank_scores[pos] = float(sc[0])
                except (ImportError, OSError, RuntimeError, ValueError):
                    pass
            if (pos + 1) % 400 == 0 or pos + 1 == len(kept_idx):
                print(f"    [{name}] reranked {pos + 1}/{len(kept_idx)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    print(f"  [{name}] done in {time.perf_counter() - t0:.1f}s (kept {len(kept_idx)}/{len(clean_queries)})", flush=True)
    return {
        "x12": np.asarray(base_feats, dtype=np.float32),
        "rerank": rerank_scores,
        "y": np.asarray(labels, dtype=int),
        "emb": q_emb_all[kept_idx] if kept_idx else np.zeros((0, 384), dtype=np.float32),
        "top1_source": np.asarray(top1_sources, dtype=object),
        "gt_source": np.asarray(gt_sources, dtype=object),
        "top1_doc": np.asarray(top1_docs, dtype=object),
        "clean_query": np.asarray([clean_queries[qi] for qi in kept_idx], dtype=object),
        "service": np.asarray(services, dtype=object),
        "group": np.asarray(groups, dtype=object),
        "cluster": np.asarray(clusters, dtype=object),
        "kind": np.asarray(kinds, dtype=object),
        "non_ascii": np.asarray(non_ascii, dtype=int),
        "lang": np.asarray(langs, dtype=object),
        "id": np.asarray(ids, dtype=object),
    }


def _load_or_build_cache(
    project_root: Path,
    *,
    rebuild: bool = False,
    with_rerank: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    split_names = ("pool", "dev", "hard_holdout", "adv", "so_cal", "so_holdout")
    out: dict[str, dict[str, np.ndarray]] = {}
    if CACHE_PATH.exists() and not rebuild:
        print(f"Loading cached v4 feature matrices from {CACHE_PATH}...", flush=True)
        data = np.load(CACHE_PATH, allow_pickle=True)
        for s in split_names:
            out[s] = {k.split("__", 1)[1]: data[k] for k in data.files if k.startswith(f"{s}__")}
        # Backfill rerank scores incrementally if requested and currently all zeros.
        if with_rerank and all(float(np.abs(out[s]["rerank"]).max()) == 0.0 for s in split_names if len(out[s]["rerank"])):
            import time

            reranker = RunbookReranker()
            t0 = time.perf_counter()
            for s in split_names:
                docs = out[s]["top1_doc"]
                qs = out[s]["clean_query"]
                scores = np.zeros(len(qs), dtype=np.float32)
                print(f"Scoring top-1 rerank_score for '{s}' ({len(qs)} pairs)...", flush=True)
                for i in range(len(qs)):
                    d = str(docs[i])[:400]
                    if d:
                        try:
                            sc = reranker._get_scores(str(qs[i]), [d])
                            if sc:
                                scores[i] = float(sc[0])
                        except (ImportError, OSError, RuntimeError, ValueError):
                            pass
                    if (i + 1) % 400 == 0 or i + 1 == len(qs):
                        print(f"  [{s}] {i + 1}/{len(qs)} ({time.perf_counter() - t0:.1f}s)", flush=True)
                out[s]["rerank"] = scores
            packed = {f"{s}__{k}": v for s in split_names for k, v in out[s].items()}
            np.savez_compressed(CACHE_PATH, **packed)
            print(f"Updated cache with rerank_score: {CACHE_PATH}", flush=True)
        return out

    splits = _load_all_splits(project_root)
    store = get_vector_store()
    retriever = RunbookRetriever(store=store)
    # Trigger BM25 fit once and fetch all KB chunk embeddings directly from ChromaDB!
    _ = retriever._get_bm25_results("warmup", 1)
    raw_col = store.collection.get(include=["embeddings", "documents", "metadatas"])
    chunk_ids = [str(x) for x in raw_col["ids"]]
    chunk_docs = [str(x or "") for x in raw_col["documents"]]
    chunk_metas = [dict(x or {}) for x in raw_col["metadatas"]]
    chunk_emb_norm = _normalize_rows(np.asarray(raw_col["embeddings"], dtype=np.float32))
    print(f"Loaded {len(chunk_ids)} KB chunk embeddings directly from ChromaDB ({chunk_emb_norm.shape})", flush=True)

    reranker = RunbookReranker() if with_rerank else None
    packed: dict[str, np.ndarray] = {}
    for s in split_names:
        part = _vectorize_split(
            s, splits[s], retriever, store,
            chunk_ids, chunk_docs, chunk_metas, chunk_emb_norm,
            reranker=reranker,
        )
        out[s] = part
        for k, v in part.items():
            packed[f"{s}__{k}"] = v

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_PATH, **packed)
    print(f"Saved cache to {CACHE_PATH} ({CACHE_PATH.stat().st_size / 1024 / 1024:.1f} MB)", flush=True)
    return out


def _compute_exemplar_features(
    q_emb: np.ndarray,
    q_service: np.ndarray,
    q_top1_source: np.ndarray,
    bank_emb: np.ndarray,
    bank_y: np.ndarray,
    bank_service: np.ndarray,
    bank_source: np.ndarray,
    *,
    q_cluster: np.ndarray | None = None,
    bank_cluster: np.ndarray | None = None,
    exclude_exact_self: bool = False,
) -> np.ndarray:
    """Compute (exemplar_pos_sim, exemplar_neg_sim, exemplar_margin) strictly leak-free."""
    n = q_emb.shape[0]
    out = np.zeros((n, 3), dtype=np.float32)
    if bank_emb.shape[0] == 0:
        return out

    sims = q_emb @ bank_emb.T  # already unit-normalized -> cosine similarity
    # Group bank indices by service for fast exact lookup.
    bank_svc_str = [str(s) for s in bank_service]
    bank_src_str = [str(s) for s in bank_source]
    bank_cls_str = [str(c) for c in bank_cluster] if bank_cluster is not None else None
    unique_svcs = set(bank_svc_str)
    pos_by_svc_src: dict[tuple[str, str], np.ndarray] = {}
    neg_by_svc: dict[str, np.ndarray] = {}
    for svc in unique_svcs:
        svc_idx = [j for j, s in enumerate(bank_svc_str) if s == svc]
        neg_idx = [j for j in svc_idx if int(bank_y[j]) == 0]
        if neg_idx:
            neg_by_svc[svc] = np.asarray(neg_idx, dtype=int)
        srcs = {bank_src_str[j] for j in svc_idx if int(bank_y[j]) == 1 and bank_src_str[j]}
        for src in srcs:
            p_idx = [j for j in svc_idx if int(bank_y[j]) == 1 and bank_src_str[j] == src]
            if p_idx:
                pos_by_svc_src[(svc, src)] = np.asarray(p_idx, dtype=int)

    for i in range(n):
        svc = str(q_service[i])
        src = str(q_top1_source[i])
        q_cls = str(q_cluster[i]) if q_cluster is not None else None
        best_pos = 0.0
        best_neg = 0.0

        p_idx = pos_by_svc_src.get((svc, src))
        if p_idx is not None:
            row_sims = sims[i, p_idx].copy()
            if exclude_exact_self:
                mask = row_sims >= 0.995
                if bank_cls_str is not None and q_cls is not None:
                    mask |= np.array([bank_cls_str[j] == q_cls for j in p_idx], dtype=bool)
                row_sims[mask] = -1.0
            m = float(np.max(row_sims))
            if m > 0.0:
                best_pos = min(1.0, m)

        n_idx = neg_by_svc.get(svc)
        if n_idx is not None:
            row_sims = sims[i, n_idx].copy()
            if exclude_exact_self:
                mask = row_sims >= 0.995
                if bank_cls_str is not None and q_cls is not None:
                    mask |= np.array([bank_cls_str[j] == q_cls for j in n_idx], dtype=bool)
                row_sims[mask] = -1.0
            m = float(np.max(row_sims))
            if m > 0.0:
                best_neg = min(1.0, m)

        out[i, 0] = best_pos
        out[i, 1] = best_neg
        out[i, 2] = best_pos - best_neg
    return out


def _assemble_features(
    x12: np.ndarray,
    ex3: np.ndarray,
    rerank: np.ndarray,
    mode: str,
) -> np.ndarray:
    if mode == "v4_no_exemplar":
        return x12.astype(np.float32)
    if mode == "v4":
        return np.hstack([x12, ex3]).astype(np.float32)
    if mode == "v4_rerank":
        return np.hstack([x12, ex3, rerank.reshape(-1, 1)]).astype(np.float32)
    raise ValueError(f"Unknown feature mode: {mode}")


def _apply_exemplar_dropout(x: np.ndarray, y: np.ndarray, drop_prob: float, seed: int = 42) -> np.ndarray:
    """Zero out (exemplar_pos_sim, exemplar_neg_sim, exemplar_margin) symmetrically on BOTH pos & neg rows.

    Symmetric dropout prevents the fatal leakage shortcut where (0, 0, 0) implies label=1.
    """
    if drop_prob <= 0.0 or x.shape[1] < V4_SCALAR_FEATURE_COUNT:
        return x
    rng = np.random.default_rng(seed)
    out = x.copy()
    drop_mask = rng.random(len(y)) < drop_prob
    out[drop_mask, 12:15] = 0.0
    return out


def _fit_raw_model(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    model_type: str,
    alpha: float,
) -> tuple[StandardScaler, Any]:
    scaler = StandardScaler()
    xs = scaler.fit_transform(x_tr)
    if model_type == "linear":
        clf: Any = LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=1000)
        clf.fit(xs, y_tr, sample_weight=w_tr)
    elif model_type == "mlp":
        # Explicitly NO early_stopping=True (sklearn random 10% split breaks group separation!).
        # Re-weight positives via balanced oversampling proxy is not needed if using sample_weight=w_tr;
        # sklearn MLPClassifier supports sample_weight in newer versions, fallback gracefully if absent.
        clf = MLPClassifier(
            hidden_layer_sizes=(16,),
            activation="relu",
            alpha=alpha,
            max_iter=300,
            random_state=42,
            solver="adam",
            learning_rate_init=0.005,
        )
        try:
            clf.fit(xs, y_tr, sample_weight=w_tr)
        except TypeError:
            clf.fit(xs, y_tr)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    return scaler, clf


def _raw_logits(scaler: StandardScaler, clf: Any, x: np.ndarray, model_type: str) -> np.ndarray:
    xs = scaler.transform(x)
    if model_type == "linear":
        return clf.decision_function(xs).astype(np.float64)
    h = np.maximum(0.0, xs @ clf.coefs_[0] + clf.intercepts_[0])
    return (h @ clf.coefs_[1].reshape(-1) + float(clf.intercepts_[1][0])).astype(np.float64)


def _select_alpha_oof(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    groups_tr: np.ndarray,
    model_type: str,
    alphas: tuple[float, ...],
) -> tuple[float, np.ndarray, float, float]:
    """Select alpha strictly via GroupKFold(5) and return (best_alpha, oof_logits, platt_a, platt_b)."""
    gkf = GroupKFold(n_splits=5)
    best_score = -1.0
    best_alpha = alphas[0]
    best_oof = np.zeros(len(y_tr), dtype=np.float64)

    for alpha in alphas:
        oof = np.zeros(len(y_tr), dtype=np.float64)
        for tr_i, va_i in gkf.split(x_tr, y_tr, groups=groups_tr):
            sc, clf = _fit_raw_model(x_tr[tr_i], y_tr[tr_i], w_tr[tr_i], model_type, alpha)
            oof[va_i] = _raw_logits(sc, clf, x_tr[va_i], model_type)
        # Composite score: PR-AUC primary, Brier penalty secondary (strictly on train OOF!).
        pr_auc = float(average_precision_score(y_tr, oof))
        probs_raw = 1.0 / (1.0 + np.exp(-np.clip(oof, -30.0, 30.0)))
        brier = float(brier_score_loss(y_tr, probs_raw))
        score = pr_auc - 0.1 * brier
        if score > best_score:
            best_score = score
            best_alpha = alpha
            best_oof = oof

    # Fit Platt scaling strictly out-of-fold over raw logits (crucial for uncalibrated MLP logits!).
    platt = LogisticRegression(max_iter=500)
    platt.fit(best_oof.reshape(-1, 1), y_tr)
    platt_a = float(platt.coef_[0][0])
    platt_b = float(platt.intercept_[0])
    return best_alpha, best_oof, platt_a, platt_b


def _build_artifact(
    version: str,
    model_type: str,
    feat_dim: int,
    scaler: StandardScaler,
    clf: Any,
    platt_a: float,
    platt_b: float,
    tau_hi: float,
    tau_lo: float,
    cal_upper_95: float,
    metrics: dict[str, float],
    min_dense_margin: float = 0.03,
) -> JevModelArtifact:
    if model_type == "linear":
        return JevModelArtifact(
            version=version,
            model_type="linear",
            coef=[float(v) for v in clf.coef_[0]],
            intercept=float(clf.intercept_[0]),
            platt_a=platt_a,
            platt_b=platt_b,
            feature_dim=feat_dim,
            scaler_mean=[float(v) for v in scaler.mean_],
            scaler_scale=[float(v) for v in scaler.scale_],
            metrics=metrics,
            tau_hi=tau_hi,
            tau_lo=tau_lo,
            cal_fpr_upper_95=cal_upper_95,
            min_dense_margin=min_dense_margin,
        )
    w1 = [[float(x) for x in row] for row in clf.coefs_[0]]
    b1 = [float(x) for x in clf.intercepts_[0]]
    w2 = [float(x) for x in clf.coefs_[1].reshape(-1)]
    b2 = float(clf.intercepts_[1][0])
    return JevModelArtifact(
        version=version,
        model_type="mlp",
        coef=[],
        intercept=0.0,
        platt_a=platt_a,
        platt_b=platt_b,
        feature_dim=feat_dim,
        scaler_mean=[float(v) for v in scaler.mean_],
        scaler_scale=[float(v) for v in scaler.scale_],
        metrics=metrics,
        tau_hi=tau_hi,
        tau_lo=tau_lo,
        cal_fpr_upper_95=cal_upper_95,
        mlp_w1=w1,
        mlp_b1=b1,
        mlp_w2=w2,
        mlp_b2=b2,
        min_dense_margin=min_dense_margin,
    )


def _eval_standalone_arbiter(
    artifact: JevModelArtifact,
    x: np.ndarray,
    y: np.ndarray,
    non_ascii: np.ndarray | None = None,
    hard_neg_mask: np.ndarray | None = None,
    *,
    top1_source: np.ndarray | None = None,
    expected_source: np.ndarray | None = None,
    require_source_match_for_pos: bool = False,
) -> dict[str, Any]:
    """Evaluate artifact standalone via SREJevArbiter logic (ZERO ExemplarMemory bypass!).

    When ``require_source_match_for_pos=True``, a FAST_PATH on a label=1 row whose retrieved
    ``top1_source != expected_source`` is honestly counted as a **wrong-runbook FP**, NOT a TP!
    """
    mismatch = x[:, 8] >= 0.5
    bm25_hit = x[:, 4] >= 0.5
    rrf_margin = x[:, 2]
    dense_margin = x[:, 11] if x.shape[1] >= V4_NO_EXEMPLAR_FEATURE_COUNT else np.zeros(len(y), dtype=np.float32)

    probs = np.array([artifact.predict_proba(x[i]) for i in range(len(y))], dtype=np.float32)
    agreement = bm25_hit | (rrf_margin >= settings.effective_min_rrf_margin)
    if artifact.feature_dim >= V4_NO_EXEMPLAR_FEATURE_COUNT:
        agreement = agreement | (dense_margin >= artifact.min_dense_margin)

    tau_hi = artifact.tau_hi if artifact.tau_hi is not None else settings.jev_confidence_threshold
    raw_mismatch_fast = int(np.sum((probs >= tau_hi) & mismatch))
    fast_mask = (~mismatch) & agreement & (probs >= tau_hi)
    eff_probs = np.where((~mismatch) & agreement, probs, 0.0)

    wrong_rb_fp = 0
    if require_source_match_for_pos and top1_source is not None and expected_source is not None:
        src_match = np.array([str(a) == str(b) for a, b in zip(top1_source, expected_source, strict=True)], dtype=bool)
        tp_mask = fast_mask & (y == 1) & src_match
        wrong_rb_mask = fast_mask & (y == 1) & (~src_match)
        wrong_rb_fp = int(np.sum(wrong_rb_mask))
        fp_mask = (fast_mask & (y == 0)) | wrong_rb_mask
    else:
        tp_mask = fast_mask & (y == 1)
        fp_mask = fast_mask & (y == 0)

    det = evaluate_router_detailed(eff_probs, y, threshold=tau_hi, hard_neg_mask=hard_neg_mask)
    tp = int(np.sum(tp_mask))
    fp = int(np.sum(fp_mask))
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))

    res: dict[str, Any] = {
        "tp": tp,
        "fp": fp,
        "wrong_rb_fp": wrong_rb_fp,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "recall": round(tp / n_pos, 4) if n_pos else 0.0,
        "fpr": round(fp / n_neg, 4) if n_neg else 0.0,
        "fpr_upper_95": clopper_pearson_upper_95(fp, n_neg),
        "bal_acc": round(det["balanced_accuracy"], 4),
        "pr_auc": round(det["pr_auc"], 4),
        "brier": round(det["brier"], 4),
        "ece": round(det["ece"], 4),
        "fast_path_rate": round(det["fast_path_rate"], 4),
        "neg_fpr": round(det["neg_fpr"], 4),
        "hard_neg_fpr": round(det["hard_neg_fpr"], 4),
        "raw_mismatch_fast": raw_mismatch_fast,
        "mean_pos_prob": round(float(np.mean(probs[y == 1])), 4) if n_pos else 0.0,
        "mean_neg_prob": round(float(np.mean(probs[y == 0])), 4) if n_neg else 0.0,
    }
    if non_ascii is not None:
        for lbl, mask_val in (("en", 0), ("ru", 1)):
            m = non_ascii == mask_val
            pm = int(np.sum(m & (y == 1)))
            nm = int(np.sum(m & (y == 0)))
            res[f"{lbl}_tp"] = int(np.sum(tp_mask & m))
            res[f"{lbl}_n_pos"] = pm
            res[f"{lbl}_fp"] = int(np.sum(fp_mask & m))
            res[f"{lbl}_n_neg"] = nm
            if pm > 0 and nm > 0:
                res[f"{lbl}_pr_auc"] = round(float(average_precision_score(y[m], eff_probs[m])), 4)
    return res


def _verify_arbiter_parity(artifact: JevModelArtifact, x_sample: np.ndarray) -> None:
    """Smoke-check actual SREJevArbiter (with exemplar_memory=None) loads JSON artifact cleanly."""
    tmp = Path("benchmarks/results/_tmp_v4_verify.json")
    tmp.write_text(json.dumps(artifact.to_dict()), encoding="utf-8")
    try:
        arb = SREJevArbiter(model_path=tmp, exemplar_memory=None)
        from src.jev.features import RetrievalSignals

        row = x_sample[0]
        sig = RetrievalSignals(
            top1_rrf=float(row[0]),
            top2_rrf=float(row[1]),
            rrf_margin=float(row[2]),
            top1_dense_sim=float(row[3]),
            bm25_hit=float(row[4]),
            service_match=float(row[5]),
            has_fatal_keyword=float(row[6]),
            has_exception_token=float(row[7]),
            service_mismatch=float(row[8]),
            bm25_is_top1=float(row[9]),
            telemetry_grounded=float(row[10]),
            top1_top2_dense_margin=float(row[11]) if len(row) > 11 else 0.0,
            exemplar_pos_sim=float(row[12]) if len(row) > 12 else 0.0,
            exemplar_neg_sim=float(row[13]) if len(row) > 13 else 0.0,
            exemplar_margin=float(row[14]) if len(row) > 14 else 0.0,
            rerank_score=float(row[15]) if len(row) > 15 else 0.0,
        )
        _ = arb.route(np.zeros(384, dtype=np.float32), sig)
    finally:
        tmp.unlink(missing_ok=True)


def _passes_promotion_gate(row: dict[str, Any]) -> bool:
    ho = row["hard_holdout_e2e_69"]
    adv = row["adversarial_152"]
    so = row["so_holdout"]
    return (
        ho["tp"] >= 15
        and ho["fp"] <= 1
        and adv["bal_acc"] >= 0.945
        and adv["hard_neg_fpr"] == 0.0
        and adv["raw_mismatch_fast"] == 0
        and so["fpr"] <= 0.01
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild-cache", action="store_true", help="Force recomputing feature cache.")
    parser.add_argument("--with-rerank", action="store_true", help="Compute/ablate top-1 cross-encoder rerank_score (16-dim).")
    parser.add_argument("--dropout", type=float, default=0.40, help="Exemplar-dropout rate on train positives.")
    parser.add_argument("--w-dev", type=float, default=3.0, help="Sample weight for DEV paraphrase rows in train.")
    parser.add_argument("--promote", action="store_true", help="Overwrite router_model.json if a v4 model clears all gates.")
    args = parser.parse_args()

    project_root = Path(settings.project_root)
    data = _load_or_build_cache(project_root, rebuild=args.rebuild_cache, with_rerank=args.with_rerank)

    pool = data["pool"]
    dev = data["dev"]
    ho = data["hard_holdout"]
    adv = data["adv"]
    so_cal = data["so_cal"]
    so_ho = data["so_holdout"]

    print(
        f"\nLoaded splits | pool={len(pool['y'])} ({int(pool['y'].sum())}+/{int((pool['y']==0).sum())}-) "
        f"| dev={len(dev['y'])} ({int(dev['y'].sum())}+/{int((dev['y']==0).sum())}-) "
        f"| so_cal={len(so_cal['y'])} ({int(so_cal['y'].sum())}+/{int((so_cal['y']==0).sum())}-) "
        f"| so_ho={len(so_ho['y'])} ({int(so_ho['y'].sum())}+/{int((so_ho['y']==0).sum())}-) "
        f"| hard_ho={len(ho['y'])} ({int(ho['y'].sum())}+/{int((ho['y']==0).sum())}-) "
        f"| adv={len(adv['y'])} ({int(adv['y'].sum())}+/{int((adv['y']==0).sum())}-)"
    )

    # Split pool by runbook group (80% train / 20% cal), then append disjoint so_cal into cal ONLY!
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    pool_tr_idx, pool_cal_idx = next(gss.split(pool["x12"], pool["y"], groups=pool["group"]))

    # Combined train = pool_train + DEV (zero overlap with so_cal, so_ho, hard_ho!)
    tr_x12 = np.vstack([pool["x12"][pool_tr_idx], dev["x12"]])
    tr_rr = np.concatenate([pool["rerank"][pool_tr_idx], dev["rerank"]])
    tr_y = np.concatenate([pool["y"][pool_tr_idx], dev["y"]])
    tr_w = np.concatenate([np.ones(len(pool_tr_idx), dtype=np.float32), np.full(len(dev["y"]), args.w_dev, dtype=np.float32)])
    tr_emb = np.vstack([pool["emb"][pool_tr_idx], dev["emb"]])
    tr_svc = np.concatenate([pool["service"][pool_tr_idx], dev["service"]])
    tr_top1 = np.concatenate([pool["top1_source"][pool_tr_idx], dev["top1_source"]])
    # In exemplar bank, store ground-truth runbook_source for DEV positives and top1_source for pool positives.
    tr_bank_src = np.concatenate([pool["top1_source"][pool_tr_idx], dev["gt_source"]])
    tr_grp = np.concatenate([pool["group"][pool_tr_idx], dev["group"]])
    tr_cls = np.concatenate([pool["cluster"][pool_tr_idx], dev["cluster"]])

    # Calibration split = pool_cal + disjoint so_cal (sees real SO hard-negative tail!).
    cal_x12 = np.vstack([pool["x12"][pool_cal_idx], so_cal["x12"]])
    cal_rr = np.concatenate([pool["rerank"][pool_cal_idx], so_cal["rerank"]])
    cal_y = np.concatenate([pool["y"][pool_cal_idx], so_cal["y"]])
    cal_emb = np.vstack([pool["emb"][pool_cal_idx], so_cal["emb"]])
    cal_svc = np.concatenate([pool["service"][pool_cal_idx], so_cal["service"]])
    cal_top1 = np.concatenate([pool["top1_source"][pool_cal_idx], so_cal["top1_source"]])

    print("Computing strictly out-of-fold exemplar features...")
    tr_ex = _compute_exemplar_features(
        tr_emb, tr_svc, tr_top1,
        tr_emb, tr_y, tr_svc, tr_bank_src,
        q_cluster=tr_cls, bank_cluster=tr_cls, exclude_exact_self=True,
    )
    cal_ex = _compute_exemplar_features(
        cal_emb, cal_svc, cal_top1,
        tr_emb, tr_y, tr_svc, tr_bank_src,
    )
    # hard_paraphrase_holdout has 44 pos + 40 same-text wrong-rb twins + 25 disjoint real SO negs!
    # E2E mask excludes the 40 contradictory identical-text wrong-candidate rows so retriever+model is evaluated cleanly.
    pos_queries = {str(ho["clean_query"][i]) for i in range(len(ho["y"])) if int(ho["y"][i]) == 1}
    e2e_mask = np.array(
        [int(ho["y"][i]) == 1 or str(ho["clean_query"][i]) not in pos_queries for i in range(len(ho["y"]))],
        dtype=bool,
    )
    # Warm exemplar lookup strictly inside DEV bank (1:1 with Step 3/4).
    # For verify_109 (candidate verification), pass row's candidate gt_source!
    ho_ex_warm_e2e = _compute_exemplar_features(
        ho["emb"], ho["service"], ho["top1_source"],
        dev["emb"], dev["y"], dev["service"], dev["gt_source"],
    )
    ho_ex_warm_verify = _compute_exemplar_features(
        ho["emb"], ho["service"], ho["gt_source"],
        dev["emb"], dev["y"], dev["service"], dev["gt_source"],
    )
    ho_ex_cold = np.zeros_like(ho_ex_warm_e2e)
    # adv & so_holdout lookup strictly inside train bank (zero peeking!).
    adv_ex_warm = _compute_exemplar_features(
        adv["emb"], adv["service"], adv["top1_source"],
        tr_emb, tr_y, tr_svc, tr_bank_src,
    )
    adv_ex_cold = np.zeros_like(adv_ex_warm)
    so_ho_ex_warm = _compute_exemplar_features(
        so_ho["emb"], so_ho["service"], so_ho["top1_source"],
        tr_emb, tr_y, tr_svc, tr_bank_src,
    )
    adv_hard_mask = np.array(["hard_neg" in str(k) or "near_miss" in str(k) for k in adv["kind"]], dtype=bool)

    print(
        f"Exemplar stats | train pos={tr_ex[tr_y==1,0].mean():.3f} neg={tr_ex[tr_y==0,0].mean():.3f} | "
        f"cal neg={cal_ex[cal_y==0,0].mean():.3f} | "
        f"ho_e2e({int(e2e_mask.sum())}) pos={ho_ex_warm_e2e[ho['y']==1,0].mean():.3f} "
        f"neg={ho_ex_warm_e2e[(ho['y']==0)&e2e_mask,0].mean():.3f} | "
        f"ho_verify(109) pos={ho_ex_warm_verify[ho['y']==1,0].mean():.3f} neg={ho_ex_warm_verify[ho['y']==0,0].mean():.3f}"
    )

    baseline_art = JevModelArtifact.from_dict(json.loads(Path(settings.jev_model_path).read_text(encoding="utf-8")))
    specs = [
        ("v4_no_exemplar_lr", "v4_no_exemplar", "linear", V4_NO_EXEMPLAR_FEATURE_COUNT, (0.1, 1.0, 10.0)),
        ("v4_lr", "v4", "linear", V4_SCALAR_FEATURE_COUNT, (0.1, 1.0, 10.0)),
        ("v4_mlp", "v4", "mlp", V4_SCALAR_FEATURE_COUNT, (0.3, 1.0, 3.0)),
    ]
    if args.with_rerank:
        specs.extend([
            ("v4_lr_rerank", "v4_rerank", "linear", V4_RERANK_FEATURE_COUNT, (0.1, 1.0, 10.0)),
            ("v4_mlp_rerank", "v4_rerank", "mlp", V4_RERANK_FEATURE_COUNT, (0.3, 1.0, 3.0)),
        ])

    report: dict[str, Any] = {
        "config": {
            "dropout": args.dropout,
            "dropout_mode": "symmetric_pos_and_neg",
            "w_dev": args.w_dev,
            "min_dense_margin": 0.03,
            "n_train": int(len(tr_y)),
            "n_cal": int(len(cal_y)),
            "n_cal_real_so": int(len(so_cal["y"])),
            "n_so_holdout": int(len(so_ho["y"])),
            "n_hard_holdout_e2e": int(e2e_mask.sum()),
            "n_hard_holdout_verify": int(len(ho["y"])),
            "n_adversarial": int(len(adv["y"])),
        },
        "baseline_v3": {
            "version": baseline_art.version,
            "tau_hi": baseline_art.tau_hi,
            "tau_lo": baseline_art.tau_lo,
            "hard_holdout_e2e_69": _eval_standalone_arbiter(
                baseline_art, ho["x12"][e2e_mask, :11], ho["y"][e2e_mask],
                non_ascii=ho["non_ascii"][e2e_mask],
                top1_source=ho["top1_source"][e2e_mask], expected_source=ho["gt_source"][e2e_mask],
                require_source_match_for_pos=True,
            ),
            "adversarial_152": _eval_standalone_arbiter(baseline_art, adv["x12"][:, :11], adv["y"], hard_neg_mask=adv_hard_mask),
            "so_holdout": _eval_standalone_arbiter(baseline_art, so_ho["x12"][:, :11], so_ho["y"]),
        },
        "candidates": {},
    }

    best_candidate: tuple[tuple[int, int, float], str, JevModelArtifact] | None = None

    print("\n=== SRE-JEV V4-SEMANTIC STANDALONE PARETO TABLE (SYMMETRIC DROPOUT, ZERO kNN BYPASS!) ===")
    hdr = (
        f"{'Model':18s} {'FPR':4s} {'a':4s} {'tau':9s} | "
        f"{'E2E69':6s} {'EN/RU':5s} {'FP(w)':7s} {'V109':11s} {'C69':6s} | "
        f"{'AdvBal':6s} {'HFP':5s} {'MM':2s} | {'SO_FP':7s} {'Gate':4s}"
    )
    print(hdr)
    print("-" * len(hdr))
    b = report["baseline_v3"]
    bh, ba, bs = b["hard_holdout_e2e_69"], b["adversarial_152"], b["so_holdout"]
    print(
        f"{'baseline_v3':18s} {'base':4s} {'-':4s} {b['tau_hi']:.2f}/{b['tau_lo']:.2f} | "
        f"{bh['tp']:2d}/{bh['n_pos']:<3d} {bh['en_tp']:2d}/{bh['ru_tp']:<2d} {bh['fp']:2d}({bh['wrong_rb_fp']})  {'-':11s} {'-':6s} | "
        f"{ba['bal_acc']:6.4f} {ba['hard_neg_fpr']:5.3f} {ba['raw_mismatch_fast']:2d} | "
        f"{bs['fp']:2d}/{bs['n_neg']:<4d} {'CTRL':4s}"
    )

    for name, fmode, mtype, fdim, alphas in specs:
        x_tr_raw = _assemble_features(tr_x12, tr_ex, tr_rr, fmode)
        x_tr = _apply_exemplar_dropout(x_tr_raw, tr_y, args.dropout, seed=42)
        x_cal = _assemble_features(cal_x12, cal_ex, cal_rr, fmode)
        x_ho_e2e = _assemble_features(ho["x12"][e2e_mask], ho_ex_warm_e2e[e2e_mask], ho["rerank"][e2e_mask], fmode)
        x_ho_ver = _assemble_features(ho["x12"], ho_ex_warm_verify, ho["rerank"], fmode)
        x_ho_c69 = _assemble_features(ho["x12"][e2e_mask], ho_ex_cold[e2e_mask], ho["rerank"][e2e_mask], fmode)
        x_adv_w = _assemble_features(adv["x12"], adv_ex_warm, adv["rerank"], fmode)
        x_adv_c = _assemble_features(adv["x12"], adv_ex_cold, adv["rerank"], fmode)
        x_so_w = _assemble_features(so_ho["x12"], so_ho_ex_warm, so_ho["rerank"], fmode)

        best_alpha, _, platt_a, platt_b = _select_alpha_oof(x_tr, tr_y, tr_w, tr_grp, mtype, alphas)
        scaler, clf = _fit_raw_model(x_tr, tr_y, tr_w, mtype, best_alpha)
        cal_logits = _raw_logits(scaler, clf, x_cal, mtype)
        cal_probs = _apply_platt(cal_logits, platt_a, platt_b)

        entry: dict[str, Any] = {
            "feature_mode": fmode,
            "model_type": mtype,
            "feature_dim": fdim,
            "best_alpha": best_alpha,
            "platt_a": round(platt_a, 4),
            "platt_b": round(platt_b, 4),
            "thresholds": {},
        }
        if mtype == "linear":
            entry["coef"] = {
                _V4_FEAT_NAMES[i]: round(float(clf.coef_[0][i]), 4)
                for i in range(fdim)
            }
            print(
                f"  [{name} coefs] dense={entry['coef']['top1_dense_sim']:+.2f} "
                f"dm={entry['coef']['top1_top2_dense_margin']:+.2f} "
                f"ex_p={entry['coef'].get('exemplar_pos_sim', 0.0):+.2f} "
                f"ex_n={entry['coef'].get('exemplar_neg_sim', 0.0):+.2f} "
                f"ex_m={entry['coef'].get('exemplar_margin', 0.0):+.2f} "
                f"rr={entry['coef'].get('rerank_score', 0.0):+.2f}"
            )

        for max_fpr in (0.0, 0.01, 0.02):
            tau_hi, tau_lo, cal_u95 = select_conformal_thresholds(
                cal_probs,
                cal_y,
                service_mismatch=x_cal[:, 8],
                max_cal_fpr=max_fpr,
            )
            art = _build_artifact(
                version=f"{name}-fpr{int(max_fpr*100)}",
                model_type=mtype,
                feat_dim=fdim,
                scaler=scaler,
                clf=clf,
                platt_a=platt_a,
                platt_b=platt_b,
                tau_hi=tau_hi,
                tau_lo=tau_lo,
                cal_upper_95=cal_u95,
                metrics={"best_alpha": best_alpha},
            )
            _verify_arbiter_parity(art, x_ho_e2e[:1])
            ho_e2e_res = _eval_standalone_arbiter(
                art, x_ho_e2e, ho["y"][e2e_mask],
                non_ascii=ho["non_ascii"][e2e_mask],
                top1_source=ho["top1_source"][e2e_mask], expected_source=ho["gt_source"][e2e_mask],
                require_source_match_for_pos=True,
            )
            ho_ver_res = _eval_standalone_arbiter(
                art, x_ho_ver, ho["y"], non_ascii=ho["non_ascii"],
                top1_source=ho["gt_source"], expected_source=ho["gt_source"],
                require_source_match_for_pos=False,
            )
            ho_c69_res = _eval_standalone_arbiter(
                art, x_ho_c69, ho["y"][e2e_mask],
                non_ascii=ho["non_ascii"][e2e_mask],
                top1_source=ho["top1_source"][e2e_mask], expected_source=ho["gt_source"][e2e_mask],
                require_source_match_for_pos=True,
            )
            adv_w_res = _eval_standalone_arbiter(art, x_adv_w, adv["y"], hard_neg_mask=adv_hard_mask)
            adv_c_res = _eval_standalone_arbiter(art, x_adv_c, adv["y"], hard_neg_mask=adv_hard_mask)
            so_res = _eval_standalone_arbiter(art, x_so_w, so_ho["y"])

            row = {
                "tau_hi": tau_hi,
                "tau_lo": tau_lo,
                "cal_fpr_upper_95": cal_u95,
                "hard_holdout_e2e_69": ho_e2e_res,
                "hard_holdout_verify_109": ho_ver_res,
                "hard_holdout_cold_69": ho_c69_res,
                "adversarial_152": adv_w_res,
                "adversarial_152_cold": adv_c_res,
                "so_holdout": so_res,
            }
            passed = _passes_promotion_gate(row)
            row["passed_all_gates"] = passed
            entry["thresholds"][f"{max_fpr:.2f}"] = row

            print(
                f"{name:18s} {max_fpr:4.2f} {best_alpha:4.1f} {tau_hi:.2f}/{tau_lo:.2f} | "
                f"{ho_e2e_res['tp']:2d}/{ho_e2e_res['n_pos']:<3d} {ho_e2e_res['en_tp']:2d}/{ho_e2e_res['ru_tp']:<2d} "
                f"{ho_e2e_res['fp']:2d}({ho_e2e_res['wrong_rb_fp']})  "
                f"{ho_ver_res['tp']:2d}/44,{ho_ver_res['fp']:2d}/65  "
                f"{ho_c69_res['tp']:2d}/{ho_c69_res['n_pos']:<3d} | "
                f"{adv_w_res['bal_acc']:6.4f} {adv_w_res['hard_neg_fpr']:5.3f} {adv_w_res['raw_mismatch_fast']:2d} | "
                f"{so_res['fp']:2d}/{so_res['n_neg']:<4d} {'PASS' if passed else 'FAIL'}"
            )
            if passed:
                rank = (int(ho_e2e_res["fp"] == 0), ho_e2e_res["tp"], adv_w_res["bal_acc"])
                if best_candidate is None or rank > best_candidate[0]:
                    best_candidate = (rank, f"{name}@{max_fpr:.2f}", art)

        report["candidates"][name] = entry

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_PATH}")

    if best_candidate is not None:
        _, winner_tag, winner_art = best_candidate
        print(f"WINNER CLEARED ALL GATES: {winner_tag} (tau_hi={winner_art.tau_hi}, tau_lo={winner_art.tau_lo})")
        if args.promote:
            target = Path(settings.jev_model_path)
            SREJevTrainer.save_artifact_atomic(winner_art, target)
            print(f"PROMOTED {winner_art.version} -> {target}")
        else:
            print("Dry-run complete (--promote not passed; router_model.json untouched).")
    else:
        print("NO CANDIDATE cleared all strict promotion gates simultaneously; router_model.json left untouched.")

    assert math.isfinite(float(len(tr_y)))


if __name__ == "__main__":
    main()
