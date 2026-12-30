"""Apples-to-apples multilingual embedding shootout on frozen hard_paraphrase_holdout + 100 runbooks.

Compares ALREADY-CACHED encoders on the exact same metrics (zero leakage, zero threshold tuning):
1. MiniLM-L12-v2 (384-dim, FastEmbed ONNX CPU) — current baseline
2. paraphrase-multilingual-mpnet-base-v2 (768-dim, FastEmbed ONNX CPU)
3. bge-m3:latest (1024-dim, Ollama local API)
4. Qwen/Qwen3-Embedding-0.6B-Q (1024-dim, FastEmbed ONNX CPU)

Reports:
- 100-runbook retrieval Top-1 / Top-5 / MRR (overall + EN + RU)
- DEV_expanded -> HOLDOUT exemplar geometry: pos_sim, neg_sim, margin ROC-AUC & PR-AUC
- Latency (ms/query), embedding dim, backend, CI portability note
- Optional `--models` flag to test additional encoders (e.g., e5-large, jina-v3, qwen3-embedding:4b)
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.agent.tools.log_parser import strip_transport_wrappers
from src.jev.features import _canonical_service

RUNBOOKS_DIR = Path("data/runbooks")
DEV_EXPANDED = Path("benchmarks/results/hard_paraphrase_dev_expanded.jsonl")
HOLDOUT_PATH = Path("benchmarks/results/hard_paraphrase_holdout.jsonl")
CACHE_DIR = Path("data/fastembed_cache")
OUT_PATH = Path("benchmarks/results/embedding_shootout_v4_1.json")
EMB_CACHE = Path("data/external/embedding_shootout_cache.npz")


def _norm_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.where(norms < 1e-8, 0.0, arr / np.maximum(norms, 1e-8))


def _embed_fastembed(model_name: str, texts: list[str], batch_size: int = 32) -> np.ndarray:
    from fastembed import TextEmbedding

    emb = TextEmbedding(model_name=model_name, cache_dir=str(CACHE_DIR))
    out: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        vecs = list(emb.embed(batch))
        out.append(np.asarray(vecs, dtype=np.float32))
    return _norm_rows(np.vstack(out))


def _embed_ollama(model_name: str, texts: list[str], batch_size: int = 32) -> np.ndarray:
    out: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        payload = json.dumps({"model": model_name, "input": batch}).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        out.append(np.asarray(data["embeddings"], dtype=np.float32))
    return _norm_rows(np.vstack(out))


def _load_runbooks() -> tuple[list[str], list[str], list[str]]:
    names: list[str] = []
    svcs: list[str] = []
    texts: list[str] = []
    for p in sorted(RUNBOOKS_DIR.glob("*.md")):
        raw = p.read_text(encoding="utf-8")
        names.append(p.name)
        stem_svc = p.name.split("_", 1)[0]
        svcs.append(_canonical_service(stem_svc) or stem_svc)
        # Concise representation capturing title + symptoms + root cause (consistent across encoders).
        texts.append(f"{p.stem.replace('_', ' ')}\n{raw[:1400]}")
    return names, svcs, texts


def _evaluate_encoder(
    label: str,
    backend: str,
    model_id: str,
    rb_names: list[str],
    rb_svcs: list[str],
    rb_texts: list[str],
    dev_rows: list[dict[str, Any]],
    dev_texts: list[str],
    ho_rows: list[dict[str, Any]],
    ho_texts: list[str],
    *,
    is_e5: bool = False,
    is_qwen: bool = False,
) -> dict[str, Any]:
    print(f"\n--- Evaluating {label} ({backend}: {model_id}) ---", flush=True)
    # Use task instruction prefix for Qwen3 / E5 models as recommended by authors.
    q_prefix = "Instruct: Given an incident error log or operator ticket, retrieve the matching SRE runbook.\nQuery: " if is_qwen else ("query: " if is_e5 else "")
    d_prefix = "" if is_qwen else ("passage: " if is_e5 else "")

    rb_in = [d_prefix + t for t in rb_texts]
    dev_in = [q_prefix + t for t in dev_texts]
    ho_in = [q_prefix + t for t in ho_texts]

    fn = _embed_ollama if backend == "ollama" else _embed_fastembed
    t_load0 = time.perf_counter()
    rb_emb = fn(model_id, rb_in)
    rb_sec = time.perf_counter() - t_load0

    t_ho0 = time.perf_counter()
    ho_emb = fn(model_id, ho_in)
    ho_sec = time.perf_counter() - t_ho0
    ms_per_q = ho_sec / len(ho_in) * 1000.0

    dev_emb = fn(model_id, dev_in)
    dim = int(rb_emb.shape[1])
    print(f"  dim={dim} | rb_time={rb_sec:.1f}s | ho_ms/q={ms_per_q:.1f}ms", flush=True)

    # 1. Service-scoped 100-runbook retrieval on frozen holdout positives (44: 23 EN + 21 RU)
    rb_sim = ho_emb @ rb_emb.T  # (109, 100)
    ho_pos_idx = [i for i, r in enumerate(ho_rows) if int(r["label"]) == 1]
    t1 = {"en": 0, "ru": 0}
    t5 = {"en": 0, "ru": 0}
    mrr_sum = {"en": 0.0, "ru": 0.0}
    tot = {"en": 0, "ru": 0}
    for i in ho_pos_idx:
        r = ho_rows[i]
        lang = "ru" if any(ord(c) > 127 for c in r["raw_log"]) else "en"
        tot[lang] += 1
        svc = _canonical_service(r["service"]) or ""
        gt = Path(r["runbook_source"]).name
        # Service-preferred dense ranking (same structural contract as RunbookRetriever!).
        order = sorted(
            range(len(rb_names)),
            key=lambda j: (0 if (svc and svc == rb_svcs[j]) else 1, -float(rb_sim[i, j])),
        )
        ranked_names = [rb_names[j] for j in order]
        if ranked_names[0] == gt:
            t1[lang] += 1
        if gt in ranked_names[:5]:
            t5[lang] += 1
        rank = ranked_names.index(gt) + 1
        mrr_sum[lang] += 1.0 / rank

    # Also measure UNSCOPED (no service hint!) retrieval Top-1 / Top-5!
    unscoped_t1 = {"en": 0, "ru": 0}
    for i in ho_pos_idx:
        r = ho_rows[i]
        lang = "ru" if any(ord(c) > 127 for c in r["raw_log"]) else "en"
        gt = Path(r["runbook_source"]).name
        best_j = int(np.argmax(rb_sim[i]))
        if rb_names[best_j] == gt:
            unscoped_t1[lang] += 1

    # 2. Pure DEV_expanded -> HOLDOUT exemplar margin geometry (E2E69 & V109)
    dev_sims = ho_emb @ dev_emb.T  # (109, 224)
    dev_svc = [_canonical_service(r["service"]) or "" for r in dev_rows]
    dev_rb = [Path(str(r["runbook_source"])).name for r in dev_rows]
    dev_y = [int(r["label"]) for r in dev_rows]

    pos_queries = {ho_texts[i] for i in ho_pos_idx}
    e2e_idx = [i for i, r in enumerate(ho_rows) if int(r["label"]) == 1 or ho_texts[i] not in pos_queries]

    # For E2E69: use encoder's own service-scoped top1 runbook as candidate!
    e2e_y: list[int] = []
    e2e_pos_sim: list[float] = []
    e2e_neg_sim: list[float] = []
    e2e_margin: list[float] = []
    e2e_rb_sim: list[float] = []
    for i in e2e_idx:
        r = ho_rows[i]
        svc = _canonical_service(r["service"]) or ""
        gt = Path(r["runbook_source"]).name
        order = sorted(
            range(len(rb_names)),
            key=lambda j: (0 if (svc and svc == rb_svcs[j]) else 1, -float(rb_sim[i, j])),
        )
        top_rb = rb_names[order[0]]
        is_tp_target = 1 if (int(r["label"]) == 1 and top_rb == gt) else 0
        p_js = [j for j in range(len(dev_rows)) if dev_y[j] == 1 and dev_svc[j] == svc and dev_rb[j] == top_rb]
        n_js = [j for j in range(len(dev_rows)) if dev_y[j] == 0 and dev_svc[j] == svc]
        bp = max((float(dev_sims[i, j]) for j in p_js), default=0.0)
        bn = max((float(dev_sims[i, j]) for j in n_js), default=0.0)
        e2e_y.append(is_tp_target)
        e2e_pos_sim.append(bp)
        e2e_neg_sim.append(bn)
        e2e_margin.append(bp - bn)
        e2e_rb_sim.append(float(rb_sim[i, order[0]]))

    # For V109: evaluate row's candidate runbook_source (44 pos + 40 wrong-rb + 25 SO negs)
    v_y: list[int] = []
    v_margin: list[float] = []
    for i, r in enumerate(ho_rows):
        svc = _canonical_service(r["service"]) or ""
        cand_rb = Path(r["runbook_source"]).name
        p_js = [j for j in range(len(dev_rows)) if dev_y[j] == 1 and dev_svc[j] == svc and dev_rb[j] == cand_rb]
        n_js = [j for j in range(len(dev_rows)) if dev_y[j] == 0 and dev_svc[j] == svc]
        bp = max((float(dev_sims[i, j]) for j in p_js), default=0.0)
        bn = max((float(dev_sims[i, j]) for j in n_js), default=0.0)
        v_y.append(int(r["label"]))
        v_margin.append(bp - bn)

    ey_arr = np.asarray(e2e_y, dtype=int)
    em_arr = np.asarray(e2e_margin, dtype=np.float32)
    vy_arr = np.asarray(v_y, dtype=int)
    vm_arr = np.asarray(v_margin, dtype=np.float32)

    # Pure geometry: max E2E69 TP at 0 FP on E2E69 negatives & max V109 TP at 0 FP on V109 negatives
    neg_e2e_max = float(np.max(em_arr[ey_arr == 0])) if np.any(ey_arr == 0) else 0.0
    tp_e2e_0fp = int(np.sum((ey_arr == 1) & (em_arr > neg_e2e_max)))
    neg_v_max = float(np.max(vm_arr[vy_arr == 0])) if np.any(vy_arr == 0) else 0.0
    tp_v_0fp = int(np.sum((vy_arr == 1) & (vm_arr > neg_v_max)))

    res: dict[str, Any] = {
        "label": label,
        "backend": backend,
        "model_id": model_id,
        "dim": dim,
        "ms_per_query": round(ms_per_q, 1),
        "rb_embed_sec": round(rb_sec, 1),
        "retrieval_t1_en": f"{t1['en']}/{tot['en']}",
        "retrieval_t1_ru": f"{t1['ru']}/{tot['ru']}",
        "retrieval_t1_all": f"{t1['en'] + t1['ru']}/{tot['en'] + tot['ru']}",
        "retrieval_t5_all": f"{t5['en'] + t5['ru']}/{tot['en'] + tot['ru']}",
        "retrieval_unscoped_t1_all": f"{unscoped_t1['en'] + unscoped_t1['ru']}/{tot['en'] + tot['ru']}",
        "retrieval_unscoped_t1_ru": f"{unscoped_t1['ru']}/{tot['ru']}",
        "mrr_en": round(mrr_sum["en"] / tot["en"], 4),
        "mrr_ru": round(mrr_sum["ru"] / tot["ru"], 4),
        "mrr_all": round((mrr_sum["en"] + mrr_sum["ru"]) / (tot["en"] + tot["ru"]), 4),
        "e2e_margin_roc_auc": round(float(roc_auc_score(ey_arr, em_arr)), 4),
        "e2e_margin_pr_auc": round(float(average_precision_score(ey_arr, em_arr)), 4),
        "v109_margin_roc_auc": round(float(roc_auc_score(vy_arr, vm_arr)), 4),
        "v109_margin_pr_auc": round(float(average_precision_score(vy_arr, vm_arr)), 4),
        "e2e_tp_at_0fp_margin": f"{tp_e2e_0fp}/44",
        "v109_tp_at_0fp_margin": f"{tp_v_0fp}/44",
        "e2e_pos_rb_sim_mean": round(float(np.mean(np.asarray(e2e_rb_sim)[ey_arr == 1])), 3),
        "e2e_neg_rb_sim_mean": round(float(np.mean(np.asarray(e2e_rb_sim)[ey_arr == 0])), 3),
    }
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra-ollama", nargs="*", default=[], help="Optional extra Ollama embedding model names.")
    args = parser.parse_args()

    rb_names, rb_svcs, rb_texts = _load_runbooks()
    dev_rows = [json.loads(ln) for ln in DEV_EXPANDED.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ho_rows = [json.loads(ln) for ln in HOLDOUT_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev_texts = [strip_transport_wrappers(str(r["raw_log"])) for r in dev_rows]
    ho_texts = [strip_transport_wrappers(str(r["raw_log"])) for r in ho_rows]

    specs: list[tuple[str, str, str, bool, bool]] = [
        ("MiniLM-L12-v2", "fastembed", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", False, False),
        ("mpnet-base-v2", "fastembed", "sentence-transformers/paraphrase-multilingual-mpnet-base-v2", False, False),
        ("bge-m3", "ollama", "bge-m3:latest", False, False),
        ("Qwen3-Emb-0.6B-Q", "fastembed", "Qwen/Qwen3-Embedding-0.6B-Q", False, True),
    ]
    for m in args.extra_ollama:
        specs.append((m, "ollama", m, False, "qwen3" in m.lower()))

    results: list[dict[str, Any]] = []
    for label, backend, model_id, is_e5, is_qwen in specs:
        try:
            r = _evaluate_encoder(
                label, backend, model_id,
                rb_names, rb_svcs, rb_texts,
                dev_rows, dev_texts, ho_rows, ho_texts,
                is_e5=is_e5, is_qwen=is_qwen,
            )
            results.append(r)
        except Exception as exc:
            print(f"  FAILED {label}: {exc}", flush=True)

    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== APPLES-TO-APPLES EMBEDDING SHOOTOUT (100 runbooks, frozen hard_paraphrase_holdout) ===")
    hdr = (
        f"{'Encoder':17s} {'Dim':4s} {'ms/q':6s} | "
        f"{'T1 All':7s} {'EN':6s} {'RU':6s} {'UnscT1':7s} {'MRR':6s} | "
        f"{'E2E_PR':6s} {'E2E@0':6s} {'V109_PR':7s} {'V109@0':6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(
            f"{r['label']:17s} {r['dim']:4d} {r['ms_per_query']:6.1f} | "
            f"{r['retrieval_t1_all']:7s} {r['retrieval_t1_en']:6s} {r['retrieval_t1_ru']:6s} "
            f"{r['retrieval_unscoped_t1_all']:7s} {r['mrr_all']:6.3f} | "
            f"{r['e2e_margin_pr_auc']:6.3f} {r['e2e_tp_at_0fp_margin']:6s} "
            f"{r['v109_margin_pr_auc']:7.3f} {r['v109_tp_at_0fp_margin']:6s}"
        )
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
