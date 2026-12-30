"""Apples-to-apples A/B shootout: MiniLM-L-6-v2 vs jina-reranker-v2-base-multilingual.

Measures retrieval top-1 lift, rerank_top1 PR-AUC, rerank_margin (top1 - top2) PR-AUC,
and CPU latency on the exact same cached candidate sets — zero retraining, zero prod edits:
  1. Frozen Real240 (real_test_v2, n=240: 18 EXACT_MATCH vs 222 non-exact)
  2. Frozen V109 (hard_paraphrase_holdout: 23 EN + 21 RU positives + 40 same-service + 25 SO negatives)

Saves ``benchmarks/results/reranker_shootout_v6.json``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from src.agent.tools.log_parser import extract_high_signal_query, strip_transport_wrappers
from src.core.config import settings
from src.rag.reranker import RunbookReranker

RUNBOOKS_DIR = Path("data/runbooks")
REAL_JUDGED_PATH = Path("data/external/real_v5/real_incidents_v2_judged.jsonl")
REAL_FEAT_PATH = Path("data/external/real_v5/real_v5_features_100.npz")
HARD_CACHE_PATH = Path("data/external/jev_v4_2_qwen3_cache/hard_holdout.npz")
OUT_PATH = Path("benchmarks/results/reranker_shootout_v6.json")

MODELS = (
    "Xenova/ms-marco-MiniLM-L-6-v2",
    "jinaai/jina-reranker-v2-base-multilingual",
)


def _load_runbook_docs() -> dict[str, str]:
    docs: dict[str, str] = {}
    for p in sorted(RUNBOOKS_DIR.glob("*.md")):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        # Concise title + symptoms/overview excerpt matching production rerank window.
        docs[p.name] = txt[:1000].strip()
    return docs


def _load_v109_with_top5(rb_docs: dict[str, str]) -> list[dict[str, Any]]:
    """Build top-5 runbook candidates per V109 query from ChromaDB vectors + cached Qwen3 query emb."""
    from src.agent.tools import get_vector_store

    f = np.load(HARD_CACHE_PATH, allow_pickle=True)
    embs = np.asarray(f["emb"], dtype=np.float32)
    ys = np.asarray(f["y"], dtype=int)
    gts = [Path(str(g)).name for g in f["gt_source"]]
    t1s = [Path(str(t)).name for t in f["top1_source"]]
    qs = [str(q) for q in f["clean_query"]]
    non_ascii = np.asarray(f["non_ascii"], dtype=bool)

    col = get_vector_store().collection
    got = col.get(include=["embeddings", "metadatas"])
    doc_embs = np.asarray(got["embeddings"], dtype=np.float32)
    doc_embs /= np.maximum(np.linalg.norm(doc_embs, axis=1, keepdims=True), 1e-8)
    doc_srcs = [Path(str((m or {}).get("source_file", ""))).name for m in got["metadatas"]]

    items: list[dict[str, Any]] = []
    for i in range(len(ys)):
        q_emb = embs[i] / max(float(np.linalg.norm(embs[i])), 1e-8)
        sims = doc_embs @ q_emb
        order = np.argsort(-sims)
        top5: list[str] = []
        seen: set[str] = set()
        for idx in order:
            src = doc_srcs[int(idx)]
            if src in seen or src not in rb_docs:
                continue
            seen.add(src)
            top5.append(src)
            if len(top5) >= 5:
                break
        items.append({
            "query": qs[i][:1000],
            "y": int(ys[i]),
            "gold": gts[i],
            "base_top1": t1s[i],
            "non_ascii": bool(non_ascii[i]),
            "candidates": top5,
        })
    return items


def _load_real240(rb_docs: dict[str, str]) -> list[dict[str, Any]]:
    f = np.load(REAL_FEAT_PATH, allow_pickle=True)
    id2base = {
        str(f["id"][i]): Path(str(f["top1_source"][i])).name
        for i in range(len(f["id"]))
        if str(f["split"][i]) == "test"
    }
    items: list[dict[str, Any]] = []
    for line in REAL_JUDGED_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["split"] != "test":
            continue
        cands = [Path(str(c)).name for c in (r.get("candidate_union") or []) if Path(str(c)).name in rb_docs]
        q_raw = str(r.get("raw_log") or "")
        q = (strip_transport_wrappers(extract_high_signal_query(q_raw)) or q_raw)[:1000]
        is_exact = r["verdict"] == "EXACT_MATCH"
        items.append({
            "query": q,
            "y": 1 if is_exact else 0,
            "gold": Path(str(r.get("matched_runbook") or "")).name if is_exact else "",
            "base_top1": id2base.get(str(r["id"]), ""),
            "strict_hit": bool(r.get("strict_rule_hit")),
            "verdict": str(r["verdict"]),
            "candidates": cands,
        })
    return items


def _recall_at_fpr(y: np.ndarray, scores: np.ndarray, max_fp: int) -> tuple[int, int, float]:
    order = np.argsort(-scores)
    best_tp = 0
    best_fp = 0
    best_thr = float("inf")
    tp = fp = 0
    for idx in order:
        if y[idx] == 1:
            tp += 1
        else:
            fp += 1
        if fp > max_fp:
            break
        if tp >= best_tp:
            best_tp, best_fp, best_thr = tp, fp, float(scores[idx])
    return best_tp, best_fp, round(best_thr, 4)


def _eval_model(
    model_name: str,
    real_items: list[dict[str, Any]],
    e2e_items: list[dict[str, Any]],
    rb_docs: dict[str, str],
) -> dict[str, Any]:
    print(f"\n=== Loading {model_name} (cache={settings.fastembed_cache_dir}) ===", flush=True)
    rr = RunbookReranker(model_name=model_name)
    # Warmup call (includes one-time ONNX download/init).
    t_load0 = time.perf_counter()
    _ = rr._get_scores("nginx 504 timeout", [next(iter(rb_docs.values()))[:300]])
    load_s = round(time.perf_counter() - t_load0, 2)
    print(f"Ready in {load_s}s", flush=True)

    def _run_suite(label: str, items: list[dict[str, Any]], is_real: bool) -> dict[str, Any]:
        t0 = time.perf_counter()
        top1_scores: list[float] = []
        margins: list[float] = []
        y_e2e: list[int] = []
        y_raw: list[int] = []
        base_t1_hit = rr_t1_hit = base_slb_hit = rr_slb_hit = 0
        n_pos = n_slb = 0
        en_base = en_rr = en_n = ru_base = ru_rr = ru_n = 0
        en_top1: list[float] = []
        en_margin: list[float] = []
        en_y: list[int] = []
        ru_top1: list[float] = []
        ru_margin: list[float] = []
        ru_y: list[int] = []

        for idx, it in enumerate(items, start=1):
            if idx % 60 == 0:
                print(f"  [{label}] {idx}/{len(items)}", flush=True)
            cands = it["candidates"]
            if not cands:
                s1, margin, rr_top = -99.0, 0.0, ""
            else:
                docs = [rb_docs[c] for c in cands]
                sc = rr._get_scores(it["query"], docs)
                order = sorted(range(len(sc)), key=lambda k: sc[k], reverse=True)
                s1 = float(sc[order[0]])
                s2 = float(sc[order[1]]) if len(order) > 1 else s1 - 10.0
                margin = s1 - s2
                rr_top = cands[order[0]]

            is_pos = it["y"] == 1
            y_raw.append(it["y"])
            y_e2e.append(1 if (is_pos and rr_top == it["gold"]) else 0)
            top1_scores.append(s1)
            margins.append(margin)

            if is_pos:
                n_pos += 1
                if it["base_top1"] == it["gold"]:
                    base_t1_hit += 1
                if rr_top == it["gold"]:
                    rr_t1_hit += 1
                if is_real and not it["strict_hit"]:
                    n_slb += 1
                    if it["base_top1"] == it["gold"]:
                        base_slb_hit += 1
                    if rr_top == it["gold"]:
                        rr_slb_hit += 1

            if not is_real:
                if it["non_ascii"]:
                    if is_pos:
                        ru_n += 1
                        if it["base_top1"] == it["gold"]:
                            ru_base += 1
                        if rr_top == it["gold"]:
                            ru_rr += 1
                    ru_top1.append(s1)
                    ru_margin.append(margin)
                    ru_y.append(1 if (is_pos and rr_top == it["gold"]) else 0)
                else:
                    if is_pos:
                        en_n += 1
                        if it["base_top1"] == it["gold"]:
                            en_base += 1
                        if rr_top == it["gold"]:
                            en_rr += 1
                    en_top1.append(s1)
                    en_margin.append(margin)
                    en_y.append(1 if (is_pos and rr_top == it["gold"]) else 0)

        elapsed = time.perf_counter() - t0
        y_e2e_arr = np.asarray(y_e2e, dtype=int)
        y_raw_arr = np.asarray(y_raw, dtype=int)
        s1_arr = np.asarray(top1_scores, dtype=np.float64)
        mg_arr = np.asarray(margins, dtype=np.float64)
        max_fp = 2 if is_real else 1
        rec_s1 = _recall_at_fpr(y_e2e_arr, s1_arr, max_fp)
        rec_mg = _recall_at_fpr(y_e2e_arr, mg_arr, max_fp)
        out: dict[str, Any] = {
            "n": len(items),
            "n_pos": n_pos,
            "ms_per_query": round((elapsed / max(len(items), 1)) * 1000.0, 1),
            "base_top1": base_t1_hit,
            "rerank_top1": rr_t1_hit,
            "raw_pr_auc_top1": round(float(average_precision_score(y_raw_arr, s1_arr)), 4),
            "raw_pr_auc_margin": round(float(average_precision_score(y_raw_arr, mg_arr)), 4),
            "e2e_pr_auc_top1": round(float(average_precision_score(y_e2e_arr, s1_arr)), 4),
            "e2e_pr_auc_margin": round(float(average_precision_score(y_e2e_arr, mg_arr)), 4),
            f"e2e_tp_at_{max_fp}fp_top1": list(rec_s1),
            f"e2e_tp_at_{max_fp}fp_margin": list(rec_mg),
        }
        if is_real:
            out["slice_b_n"] = n_slb
            out["slice_b_base_top1"] = base_slb_hit
            out["slice_b_rerank_top1"] = rr_slb_hit
        else:
            out["en_n"] = en_n
            out["en_base_top1"] = en_base
            out["en_rerank_top1"] = en_rr
            out["en_e2e_pr_auc_top1"] = round(float(average_precision_score(en_y, en_top1)), 4)
            out["en_e2e_pr_auc_margin"] = round(float(average_precision_score(en_y, en_margin)), 4)
            out["ru_n"] = ru_n
            out["ru_base_top1"] = ru_base
            out["ru_rerank_top1"] = ru_rr
        return out

    return {
        "model": model_name,
        "load_s": load_s,
        "real240": _run_suite("Real240", real_items, is_real=True),
        "v109": _run_suite("V109", e2e_items, is_real=False),
    }


def main() -> None:
    rb_docs = _load_runbook_docs()
    real_items = _load_real240(rb_docs)
    e2e_items = _load_v109_with_top5(rb_docs)
    print(f"Loaded {len(rb_docs)} runbooks, Real240={len(real_items)}, V109={len(e2e_items)}", flush=True)
    results = [_eval_model(m, real_items, e2e_items, rb_docs) for m in MODELS]
    OUT_PATH.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== RERANKER A/B SHOOTOUT ===")
    for r in results:
        rl = r["real240"]
        eh = r["v109"]
        print(f"\n[{r['model']}] (init={r['load_s']}s)")
        print(
            f"  Real240 (n=240, {rl['ms_per_query']} ms/q): "
            f"T1 {rl['base_top1']}->{rl['rerank_top1']}/18 (SlB {rl['slice_b_base_top1']}->{rl['slice_b_rerank_top1']}/11) | "
            f"E2E PR-AUC top1={rl['e2e_pr_auc_top1']} margin={rl['e2e_pr_auc_margin']} | "
            f"@<=2FP top1={rl['e2e_tp_at_2fp_top1'][0]}/18 margin={rl['e2e_tp_at_2fp_margin'][0]}/18"
        )
        print(
            f"  V109    (n={eh['n']}, {eh['ms_per_query']} ms/q): "
            f"T1 {eh['base_top1']}->{eh['rerank_top1']}/44 "
            f"(EN {eh['en_base_top1']}->{eh['en_rerank_top1']}/{eh['en_n']}, RU {eh['ru_base_top1']}->{eh['ru_rerank_top1']}/{eh['ru_n']}) | "
            f"E2E PR-AUC top1={eh['e2e_pr_auc_top1']} margin={eh['e2e_pr_auc_margin']} | "
            f"@<=1FP top1={eh['e2e_tp_at_1fp_top1'][0]}/44 margin={eh['e2e_tp_at_1fp_margin'][0]}/44"
        )
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
