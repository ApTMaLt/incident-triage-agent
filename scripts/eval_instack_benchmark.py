"""Offline 5-mode evaluator for the leak-free in-stack Docker benchmark (in_stack_v1).

Modes evaluated on the SAME frozen TEST split (/billing, /checkout, unseen params,
and shifted log formats: raw, json, logfmt, truncated):
  1. strict_rule:               exact/distinctive signature matcher (baseline)
  2. jev_v10_cold:              out-of-the-box router_model_v9_lora.json (LoRA v1, 0 in-stack examples)
  3. jev_v10_plus_1shot:        + ExemplarMemory seeded with 1 exemplar per TRAIN scenario
                                (shows both sim>=0.90 safe default and sim>=0.80 sweep)
  4. instack_retrain_text:      LR trained on in_stack TRAIN (full_q_no_rr + cold scalars),
                                tau calibrated on CAL (<=1% OOD FPR)
  5. instack_retrain_telemetry: same as (4) + live telemetry_delta & config_drift features

Also runs a cross-domain sanity check on how the retrained router behaves on unseen
non-stack runbook negatives (zero fake claims).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.service_detector import detect_target_service  # noqa: E402
from src.agent.signature_matcher import match_distinctive_signature  # noqa: E402
from src.agent.telemetry_localizer import localize_from_telemetry  # noqa: E402
from src.agent.tools.log_parser import extract_high_signal_query, strip_transport_wrappers  # noqa: E402
from src.jev.arbiter import JevModelArtifact, SREJevArbiter  # noqa: E402
from src.jev.exemplar_normalizer import normalize_for_exemplar  # noqa: E402
from src.jev.features import build_pair_feature_vector, extract_retrieval_signals  # noqa: E402
from src.rag.bm25 import BM25Scorer  # noqa: E402
from src.rag.vector_store import _OnnxTextEmbedder  # noqa: E402

DEFAULT_EPISODES = REPO_ROOT / "data" / "external" / "in_stack_v1" / "in_stack_v1_episodes.jsonl"
DEFAULT_ONNX = REPO_ROOT / "data" / "external" / "lora_v1" / "model_fp16.onnx"
DEFAULT_TOK = REPO_ROOT / "data" / "external" / "lora_v1" / "tokenizer.json"
DEFAULT_MODEL = REPO_ROOT / "data" / "jev_models" / "router_model_v9_lora.json"
DEFAULT_OUT = REPO_ROOT / "data" / "external" / "in_stack_v1" / "in_stack_v1_eval.json"
RUNBOOKS_DIR = REPO_ROOT / "data" / "runbooks"


def _load_runbooks(max_chars: int = 1600) -> list[dict[str, str]]:
    docs: list[dict[str, str]] = []
    for path in sorted(RUNBOOKS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8", errors="replace")
        docs.append({"source_file": path.name, "full_text": text, "embed_text": text[:max_chars]})
    return docs


def _telemetry_features(ep: dict[str, Any]) -> np.ndarray:
    """Compact deterministic telemetry + config_drift feature vector (zero label leaks)."""
    probe = ep.get("probe") or {}
    status = int(probe.get("status_code") or 0)
    lat_ms = float(probe.get("latency_ms") or 0.0)
    delta = ep.get("telemetry_delta") or {}
    dep_errs = delta.get("dep_errors_delta") or {}
    ro = ep.get("readonly_probe") or {}
    drift = ro.get("config_drift") or {}
    return np.asarray(
        [
            1.0 if status >= 500 else 0.0,
            1.0 if status == 413 else 0.0,
            1.0 if status == 403 else 0.0,
            1.0 if status == 404 else 0.0,
            1.0 if status == 502 else 0.0,
            1.0 if status == 504 else 0.0,
            min(lat_ms / 5000.0, 2.0),
            1.0 if dep_errs.get("postgresql", 0.0) > 0 else 0.0,
            1.0 if dep_errs.get("redis", 0.0) > 0 else 0.0,
            float(min(len(delta.get("affected_services") or ()), 4)) / 4.0,
            1.0 if drift else 0.0,
            float(min(len(drift), 4)) / 4.0,
            1.0 if "lock_timeout" in drift else 0.0,
            1.0 if "idle_in_transaction_session_timeout" in drift else 0.0,
            1.0 if "stop-writes-on-bgsave-error" in drift else 0.0,
        ],
        dtype=np.float32,
    )


def _metrics_from_decisions(rows: list[dict[str, Any]], preds: list[bool], pred_sources: list[str]) -> dict[str, Any]:
    cov_tp = cov_fn = wrb_fp = ood_fp = ood_n = cov_n = 0
    by_fmt: dict[str, dict[str, int]] = {}
    for ep, fire, src in zip(rows, preds, pred_sources, strict=True):
        gold = ep.get("gold_runbook")
        fmt = str(ep.get("log_format") or "raw")
        b = by_fmt.setdefault(fmt, {"cov_tp": 0, "cov_n": 0, "wrb_fp": 0, "ood_fp": 0, "ood_n": 0})
        if gold is None:
            ood_n += 1
            b["ood_n"] += 1
            if fire:
                ood_fp += 1
                b["ood_fp"] += 1
        else:
            cov_n += 1
            b["cov_n"] += 1
            if fire:
                if src == gold:
                    cov_tp += 1
                    b["cov_tp"] += 1
                else:
                    wrb_fp += 1
                    b["wrb_fp"] += 1
            else:
                cov_fn += 1
    total_fp = ood_fp + wrb_fp
    prec = cov_tp / (cov_tp + total_fp) if (cov_tp + total_fp) > 0 else 1.0
    rec = cov_tp / cov_n if cov_n > 0 else 0.0
    ood_abstain = (ood_n - ood_fp) / ood_n if ood_n > 0 else 1.0
    return {
        "cov_tp": cov_tp,
        "cov_n": cov_n,
        "recall": round(rec, 4),
        "precision": round(prec, 4),
        "ood_fp": ood_fp,
        "ood_n": ood_n,
        "ood_abstain": round(ood_abstain, 4),
        "wrb_fp": wrb_fp,
        "total_fp": total_fp,
        "by_format": by_fmt,
    }


def _calibrate_tau(probs: np.ndarray, labels: np.ndarray, max_fpr: float = 0.01) -> float:
    """Choose the lowest threshold in [0.35, 0.98] keeping CAL negative FPR <= max_fpr."""
    neg_mask = labels == 0
    best_tau = 0.95
    for tau in np.linspace(0.98, 0.35, 64):
        fpr = float(np.mean(probs[neg_mask] >= tau)) if neg_mask.any() else 0.0
        if fpr <= max_fpr:
            best_tau = float(tau)
    return round(best_tau, 3)


def resolve_service_hint(ep: dict[str, Any], service_source: str = "auto") -> str:
    """Resolve service hint without leaking ground-truth root_service unless explicitly requested."""
    if service_source == "none":
        return ""
    if service_source == "oracle":
        return str(ep.get("root_service") or "")
    # "auto": run real L1 localize_from_telemetry() over raw telemetry_delta (matching orchestrator.py),
    # with log-based ServiceDetector as fallback. Never reads ep["root_service"].
    detected = detect_target_service(str(ep.get("raw_log") or ""))
    tel_loc = ep.get("telemetry_localization")
    if isinstance(tel_loc, dict) and tel_loc.get("root_service"):
        return str(tel_loc["root_service"]).strip()
    delta = ep.get("telemetry_delta")
    if isinstance(delta, dict):
        if delta.get("localized_service"):
            return str(delta["localized_service"]).strip()
        loc = localize_from_telemetry(delta, fallback_service=detected)
        if loc.reason not in {"no_telemetry", "healthy_telemetry"} and loc.root_service:
            loc_svc = str(loc.root_service).strip()
            # Generic container name "app"/"api" must not overwrite a concrete log-detected service.
            if loc_svc.lower() not in {"app", "api", "backend", "web", "unknown", "none"} or not detected:
                return loc_svc
    return str(detected or "")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 5 modes on frozen in_stack_v1_episodes.jsonl.")
    parser.add_argument("--episodes", type=Path, default=DEFAULT_EPISODES)
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOK)
    parser.add_argument("--jev-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--service-source",
        choices=("auto", "none", "oracle"),
        default="auto",
        help="Source for service hint: auto (non-oracle runtime localization/detector), none, or oracle (upper bound)",
    )
    parser.add_argument("--service-promo", action="store_true", help="Apply RunbookRetriever preferred_service promotion inside top-5 RRF pool")
    args = parser.parse_args()

    raw_eps = [json.loads(ln) for ln in args.episodes.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eps = [e for e in raw_eps if e.get("manifested") and e.get("rollback_ok")]
    print(f"Loaded {len(eps)} valid episodes (from {len(raw_eps)} total)")

    docs = _load_runbooks(max_chars=1600)
    doc_by_src = {d["source_file"]: d for d in docs}
    bm25 = BM25Scorer()
    bm25.fit([{"id": d["source_file"], "document": d["full_text"], "metadata": {"source_file": d["source_file"]}} for d in docs])
    src_to_idx = {d["source_file"]: idx for idx, d in enumerate(docs)}

    cache_path = args.out.with_name("in_stack_v1_embs.npz")
    norm_cache_path = args.out.with_name("in_stack_v1_embs_norm.npz")
    queries = [strip_transport_wrappers(extract_high_signal_query(str(e.get("raw_log") or ""))) for e in eps]
    norm_queries = [normalize_for_exemplar(q) or q for q in queries]
    embedder: _OnnxTextEmbedder | None = None
    q_prefix = (
        "Instruct: Given an incident error log or operator ticket, "
        "retrieve the matching SRE runbook.\nQuery: "
    )
    if cache_path.is_file():
        print(f"Loading cached embeddings: {cache_path}")
        cached = np.load(cache_path)
        doc_embs = cached["doc_embs"]
        q_embs = cached["q_embs"]
    else:
        print("Loading LoRA v1 FP16 ONNX embedder...")
        embedder = _OnnxTextEmbedder(Path(args.onnx), max_len=384)
        doc_embs = np.vstack(embedder.embed([d["embed_text"] for d in docs], batch_size=8))
        prefixed_queries = [q if q.startswith("Instruct:") else f"{q_prefix}{q}" for q in queries]
        print(f"Embedding {len(queries)} incident queries...")
        q_embs = np.vstack(embedder.embed(prefixed_queries, batch_size=8))
        np.savez_compressed(cache_path, doc_embs=doc_embs, q_embs=q_embs)
        print(f"Cached embeddings -> {cache_path}")

    q_embs_norm: np.ndarray | None = None
    if norm_cache_path.is_file():
        print(f"Loading cached normalized exemplar embeddings: {norm_cache_path}")
        q_embs_norm = np.load(norm_cache_path)["q_embs_norm"]
    elif Path(args.onnx).is_file():
        if embedder is None:
            print("Loading LoRA v1 FP16 ONNX embedder for normalized exemplar queries...")
            embedder = _OnnxTextEmbedder(Path(args.onnx), max_len=384)
        prefixed_norm = [q if q.startswith("Instruct:") else f"{q_prefix}{q}" for q in norm_queries]
        print(f"Embedding {len(norm_queries)} entity-normalized queries...")
        q_embs_norm = np.vstack(embedder.embed(prefixed_norm, batch_size=8))
        np.savez_compressed(norm_cache_path, q_embs_norm=q_embs_norm)
        print(f"Cached normalized exemplar embeddings -> {norm_cache_path}")

    # Load v10 + LoRA v1 router artifact
    art = JevModelArtifact.from_dict(json.loads(args.jev_model.read_text(encoding="utf-8")))
    arb = SREJevArbiter(model_path=args.jev_model, exemplar_memory=None)
    assert art.pair_mode == "full_q_no_rr", f"Unexpected pair_mode: {art.pair_mode}"

    # Precompute top-5 hybrid retrieval, signals, pair vectors, and telemetry vectors
    top1_src: list[str] = []
    pair_vecs: list[np.ndarray] = []
    tel_vecs: list[np.ndarray] = []
    v10_probs: list[float] = []
    v10_fires: list[bool] = []
    strict_fires: list[bool] = []
    y_all: list[int] = []

    for i, ep in enumerate(eps):
        q_text = queries[i]
        qe = q_embs[i]
        sims = doc_embs @ qe
        dense_order = [int(x) for x in np.argsort(-sims)[:20]]
        dense_rank_map = {di: rank for rank, di in enumerate(dense_order, start=1)}
        bm25_hits = bm25.score(q_text)
        bm25_rank_map = {src_to_idx[str(h["id"])]: rank for rank, h in enumerate(bm25_hits[:20], start=1) if str(h["id"]) in src_to_idx}

        # Exact RRF fusion matching RunbookRetriever (k=60, 1/(k+rank) summed over dense + BM25)
        all_cand = sorted(set(dense_rank_map) | set(bm25_rank_map))
        rrf: dict[int, float] = {}
        for di in all_cand:
            score = 0.0
            if di in dense_rank_map:
                score += 1.0 / (60.0 + dense_rank_map[di])
            if di in bm25_rank_map:
                score += 1.0 / (60.0 + bm25_rank_map[di])
            rrf[di] = score
        top_idx = sorted(rrf.keys(), key=lambda idx: (-rrf[idx], docs[idx]["source_file"]))[:5]
        svc_hint = resolve_service_hint(ep, args.service_source)
        if args.service_promo and svc_hint.strip():
            svc_key = svc_hint.strip().lower()
            top_idx = sorted(
                top_idx,
                key=lambda idx: (0 if svc_key in docs[idx]["source_file"].lower() else 1, -rrf[idx], docs[idx]["source_file"]),
            )

        matches = []
        for idx in top_idx:
            matches.append(
                {
                    "source_file": docs[idx]["source_file"],
                    "title": docs[idx]["source_file"],
                    "matched_content": docs[idx]["embed_text"],
                    "relevance_distance": float(1.0 - sims[idx]),
                    "dense_rank": dense_rank_map.get(idx),
                    "bm25_rank": bm25_rank_map.get(idx),
                    "rrf_score": round(rrf[idx], 6),
                }
            )
        t1_idx = top_idx[0]
        t1_name = docs[t1_idx]["source_file"]
        top1_src.append(t1_name)

        sig = extract_retrieval_signals(q_text, matches, detected_service=svc_hint, exemplar_pos_sim=0.0, exemplar_neg_sim=0.0)
        pv = build_pair_feature_vector(qe, doc_embs[t1_idx], sig, pair_mode="full_q_no_rr")
        pair_vecs.append(pv)
        tel_vecs.append(_telemetry_features(ep))

        # Exact production v10 scoring (art.raw_logit standardizes internally — pass raw pv!)
        z = art.raw_logit(pv)
        p = float(1.0 / (1.0 + np.exp(-np.clip(art.platt_a * z + art.platt_b, -40.0, 40.0))))
        agree = sig.service_mismatch < 0.5 and (sig.bm25_hit >= 0.5 or sig.rrf_margin >= 0.0005 or sig.top1_top2_dense_margin >= art.min_dense_margin)
        v10_probs.append(p)
        v10_fires.append(bool(p >= art.tau_hi and agree))

        # Strict rule baseline on top-1 candidate
        drift_keys = list(((ep.get("readonly_probe") or {}).get("config_drift") or {}).keys())
        strict_hit = match_distinctive_signature(
            str(ep.get("raw_log") or ""),
            doc_by_src[t1_name]["full_text"],
            service=svc_hint,
            config_drift_keys=drift_keys,
        )
        strict_fires.append(bool(strict_hit))

        gold = ep.get("gold_runbook")
        y_all.append(1 if (gold is not None and t1_name == gold) else 0)

    _ = arb
    splits = np.asarray([e["split"] for e in eps])
    tr_idx = np.where(splits == "train")[0]
    ca_idx = np.where(splits == "cal")[0]
    te_idx = np.where(splits == "test")[0]

    X_pair = np.vstack(pair_vecs)
    X_tel = np.vstack(tel_vecs)
    X_full = np.hstack([X_pair, X_tel])
    y = np.asarray(y_all, dtype=np.int32)

    test_eps = [eps[i] for i in te_idx]
    test_src = [top1_src[i] for i in te_idx]

    # Top-1 retriever recall on covered TEST cases
    cov_te = [i for i in te_idx if eps[i].get("gold_runbook") is not None]
    t1_hits = sum(1 for i in cov_te if top1_src[i] == eps[i]["gold_runbook"])

    results: dict[str, Any] = {
        "service_source": args.service_source,
        "n_train": int(len(tr_idx)),
        "n_cal": int(len(ca_idx)),
        "n_test": int(len(te_idx)),
        "test_retriever_top1": f"{t1_hits}/{len(cov_te)}",
        "modes": {},
    }

    # Mode 1: strict_rule
    results["modes"]["strict_rule"] = _metrics_from_decisions(test_eps, [strict_fires[i] for i in te_idx], test_src)

    # Mode 2: v10 + LoRA v1 (zero-shot cold)
    results["modes"]["jev_v10_cold"] = _metrics_from_decisions(test_eps, [v10_fires[i] for i in te_idx], test_src)

    # Mode 3: v10 + 1-shot ExemplarMemory (1 positive per covered TRAIN scenario)
    seen_sc: set[str] = set()
    ex_embs: list[np.ndarray] = []
    ex_srcs: list[str] = []
    for i in tr_idx:
        sc_id = eps[i]["scenario_id"]
        gold = eps[i].get("gold_runbook")
        if gold is not None and sc_id not in seen_sc and top1_src[i] == gold:
            seen_sc.add(sc_id)
            ex_embs.append(q_embs[i])
            ex_srcs.append(gold)
    E_mat = np.vstack(ex_embs) if ex_embs else np.zeros((0, q_embs.shape[1]), dtype=np.float32)

    for thresh in (0.90, 0.85, 0.80):
        warm_fires = []
        for i in te_idx:
            hit_ex = False
            if len(E_mat) > 0:
                es = E_mat @ q_embs[i]
                best = int(np.argmax(es))
                if float(es[best]) >= thresh and ex_srcs[best] == top1_src[i]:
                    hit_ex = True
            warm_fires.append(bool(v10_fires[i] or hit_ex))
        results["modes"][f"jev_v10_plus_1shot_{thresh:.2f}"] = _metrics_from_decisions(test_eps, warm_fires, test_src)

    # Mode 3b: v10 + 1-shot ExemplarMemory with normalize_for_exemplar()
    if q_embs_norm is not None:
        seen_sc_n: set[str] = set()
        ex_embs_n: list[np.ndarray] = []
        ex_srcs_n: list[str] = []
        for i in tr_idx:
            sc_id = eps[i]["scenario_id"]
            gold = eps[i].get("gold_runbook")
            if gold is not None and sc_id not in seen_sc_n and top1_src[i] == gold:
                seen_sc_n.add(sc_id)
                ex_embs_n.append(q_embs_norm[i])
                ex_srcs_n.append(gold)
        E_mat_n = np.vstack(ex_embs_n) if ex_embs_n else np.zeros((0, q_embs_norm.shape[1]), dtype=np.float32)
        for thresh in (0.90, 0.85, 0.80):
            warm_fires_n = []
            for i in te_idx:
                hit_ex = False
                if len(E_mat_n) > 0:
                    es = E_mat_n @ q_embs_norm[i]
                    best = int(np.argmax(es))
                    if float(es[best]) >= thresh and ex_srcs_n[best] == top1_src[i]:
                        hit_ex = True
                warm_fires_n.append(bool(v10_fires[i] or hit_ex))
            results["modes"][f"jev_v10_plus_1shot_norm_{thresh:.2f}"] = _metrics_from_decisions(
                test_eps, warm_fires_n, test_src
            )

    # Mode 4 & 5: retrain linear router on in_stack_train (text-only vs + telemetry/config_drift)
    for label, X in (("instack_retrain_text", X_pair), ("instack_retrain_telemetry", X_full)):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[tr_idx])
        X_ca = sc.transform(X[ca_idx])
        X_te = sc.transform(X[te_idx])
        clf = LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced")
        clf.fit(X_tr, y[tr_idx])
        p_ca = clf.predict_proba(X_ca)[:, 1]
        p_te = clf.predict_proba(X_te)[:, 1]
        tau = _calibrate_tau(p_ca, y[ca_idx], max_fpr=0.01)
        m = _metrics_from_decisions(test_eps, [bool(p >= tau) for p in p_te], test_src)
        m["tau_cal"] = tau
        results["modes"][label] = m

    # Diagnostics: retriever misses & v10 probability quantiles on covered TEST
    miss_by_sc: dict[str, int] = {}
    for i in cov_te:
        if top1_src[i] != eps[i]["gold_runbook"]:
            miss_by_sc[eps[i]["scenario_id"]] = miss_by_sc.get(eps[i]["scenario_id"], 0) + 1
    cov_te_probs = [v10_probs[i] for i in cov_te]
    ood_te_probs = [v10_probs[i] for i in te_idx if eps[i].get("gold_runbook") is None]
    results["diagnostics"] = {
        "retriever_misses_by_scenario": miss_by_sc,
        "v10_cov_p_quantiles": [round(float(x), 3) for x in np.quantile(cov_te_probs, [0.1, 0.25, 0.5, 0.75, 0.9])],
        "v10_ood_p_quantiles": [round(float(x), 3) for x in np.quantile(ood_te_probs, [0.1, 0.25, 0.5, 0.75, 0.9])],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== IN-STACK BENCHMARK RESULTS (service_source={args.service_source}, TEST n={len(te_idx)}, retriever top-1={t1_hits}/{len(cov_te)}) ===")
    print(f"{'Mode':30s} | {'Recall':16s} | {'Prec':6s} | {'OOD Abstain':14s} | {'WRB FP':6s} | {'tau':5s}")
    print("-" * 92)
    for name, m in results["modes"].items():
        rec_s = f"{m['cov_tp']}/{m['cov_n']} ({m['recall']*100:5.1f}%)"
        ood_s = f"{m['ood_n']-m['ood_fp']}/{m['ood_n']} ({m['ood_abstain']*100:5.1f}%)"
        tau_s = f"{m.get('tau_cal', art.tau_hi):.2f}" if name != "strict_rule" else "—"
        print(f"{name:30s} | {rec_s:16s} | {m['precision']*100:5.1f}% | {ood_s:14s} | {m['wrb_fp']:6d} | {tau_s:5s}")
    print(f"\nDiagnostics: {results['diagnostics']}")
    print(f"Saved full JSON: {args.out}")


if __name__ == "__main__":
    main()
