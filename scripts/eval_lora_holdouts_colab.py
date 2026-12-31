"""Fast 60s BEFORE-vs-AFTER LoRA evaluation across ALL frozen holdouts on Colab T4 GPU.

Loads base ``Qwen/Qwen3-Embedding-0.6B`` + the saved 18MB LoRA adapter directory
(``/content/qwen3_sre_lora_merged``) and evaluates apples-to-apples on:
  - Real240 (n=240, 18 EXACT, 11 Slice B)
  - real_inscope_v6_test (n=158, 70 EXACT, 33 Slice B)
  - V109 / E2E69 (EN + RU paraphrase retrieval & PR-AUC)
  - SO_625 (625 real negatives -> mean/p95 top-1 cosine)
  - format-drift (1-shot cosine >= 0.80 recall on clean/json/logfmt/broken/ru & sibling FP!)

Also exports ``lora_holdout_embs.npz`` (~5MB) so we can immediately retrain SRE-Jev locally.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from sklearn.metrics import average_precision_score

QWEN3_QUERY_PREFIX = (
    "Instruct: Given an IT operational incident log or alert, retrieve the matching troubleshooting runbook\nQuery: "
)


def _eval_embeddings(q_emb: np.ndarray, d_emb: np.ndarray, rows: list[dict], rb_names: list[str]) -> dict:
    sims = q_emb @ d_emb.T
    name2i = {n: i for i, n in enumerate(rb_names)}
    out: dict = {}

    for suite in ("real240", "real_v6"):
        idx = [i for i, r in enumerate(rows) if r["suite"] == suite]
        r1 = slb_r1 = slb_n = n_ex = 0
        pos_s, neg_s, y_all, sc_all = [], [], [], []
        for i in idx:
            r = rows[i]
            row = sims[i]
            top_i = int(np.argmax(row))
            top_s = float(row[top_i])
            sc_all.append(top_s)
            if r["is_exact"] and r["gold"] in name2i:
                n_ex += 1
                g_i = name2i[r["gold"]]
                hit = top_i == g_i
                y_all.append(1 if hit else 0)
                if hit:
                    r1 += 1
                if not r.get("strict_hit"):
                    slb_n += 1
                    if hit:
                        slb_r1 += 1
                pos_s.append(float(row[g_i]))
            else:
                y_all.append(0)
                neg_s.append(top_s)
        pm = float(np.mean(pos_s))
        nm = float(np.mean(neg_s))
        out[suite] = {
            "T1": f"{r1}/{n_ex}", "SlB_T1": f"{slb_r1}/{slb_n}",
            "pos_cos": round(pm, 4), "neg_cos": round(nm, 4), "gap": round(pm - nm, 4),
            "top1_pr_auc": round(float(average_precision_score(y_all, sc_all)), 4),
        }

    # V109 / E2E69
    v_idx = [i for i, r in enumerate(rows) if r["suite"] == "v109"]
    en_hit = en_n = ru_hit = ru_n = 0
    pos_s, neg_s, y_e, sc_e = [], [], [], []
    for i in v_idx:
        r = rows[i]
        row = sims[i]
        top_i = int(np.argmax(row))
        if r["is_exact"] and r["gold"] in name2i:
            g_i = name2i[r["gold"]]
            hit = top_i == g_i
            if r.get("non_ascii"):
                ru_n += 1
                ru_hit += int(hit)
            else:
                en_n += 1
                en_hit += int(hit)
            pos_s.append(float(row[g_i]))
            y_e.append(1 if hit else 0)
            sc_e.append(float(row[top_i]))
        else:
            neg_s.append(float(row[top_i]))
            if r.get("kind") != "same_service_hard_negative":
                y_e.append(0)
                sc_e.append(float(row[top_i]))
    pm, nm = float(np.mean(pos_s)), float(np.mean(neg_s))
    out["v109"] = {
        "T1": f"{en_hit + ru_hit}/{en_n + ru_n}", "EN": f"{en_hit}/{en_n}", "RU": f"{ru_hit}/{ru_n}",
        "pos_cos": round(pm, 4), "neg_cos": round(nm, 4), "gap": round(pm - nm, 4),
        "e2e69_top1_pr_auc": round(float(average_precision_score(y_e, sc_e)), 4),
    }

    # SO_625 negative cosine stats
    so_neg = [float(np.max(sims[i])) for i, r in enumerate(rows) if r["suite"] == "so_holdout" and not r["is_exact"]]
    out["so_625"] = {"neg_mean_cos": round(float(np.mean(so_neg)), 4), "neg_p95_cos": round(float(np.percentile(so_neg, 95)), 4)}

    # Format-drift 1-shot cosine stats (clean query -> mutated query!)
    fd_idx = [i for i, r in enumerate(rows) if r["suite"] == "format_drift"]
    clean_vec = {rows[i]["seed_rb"]: q_emb[i] for i in fd_idx if rows[i]["slice"] == "clean"}
    fd_out: dict = {}
    for sl in ("json", "logfmt", "broken", "ru", "sibling"):
        vals = [float(q_emb[i] @ clean_vec[rows[i]["seed_rb"]]) for i in fd_idx if rows[i]["slice"] == sl]
        fd_out[sl] = {"mean_sim": round(float(np.mean(vals)), 4), "ge_080": f"{sum(v >= 0.80 for v in vals)}/{len(vals)}"}
    out["format_drift_1shot"] = fd_out
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("/content/lora_v1"))
    parser.add_argument("--adapter-dir", type=Path, default=Path("/content/qwen3_sre_lora_merged"))
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/lora_holdout_report"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    rows = [json.loads(ln) for ln in (args.data_dir / "holdout_eval_bundle.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rb_corpus = json.loads((args.data_dir / "runbooks_corpus.json").read_text(encoding="utf-8"))
    rb_names = sorted(rb_corpus)
    rb_texts = [rb_corpus[k] for k in rb_names]
    q_texts = [QWEN3_QUERY_PREFIX + str(r["query"]) for r in rows]
    print(f"Loaded {len(rows)} holdout queries | {len(rb_names)} runbooks", flush=True)

    # 1. Base model
    base = SentenceTransformer(args.base_model, model_kwargs={"torch_dtype": torch.float16})
    base.max_seq_length = 512
    d_base = base.encode(rb_texts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
    q_base = base.encode(q_texts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
    res_base = _eval_embeddings(q_base, d_base, rows, rb_names)

    # 2. Load & merge 18MB LoRA adapter cleanly!
    base[0].auto_model = PeftModel.from_pretrained(base[0].auto_model, str(args.adapter_dir)).merge_and_unload()
    d_lora = base.encode(rb_texts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
    q_lora = base.encode(q_texts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
    res_lora = _eval_embeddings(q_lora, d_lora, rows, rb_names)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {"elapsed_s": round(time.perf_counter() - t0, 1), "before_base": res_base, "after_lora": res_lora}
    (args.out_dir / "lora_holdout_comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(
        args.out_dir / "lora_holdout_embs.npz",
        q_base=q_base.astype(np.float16), d_base=d_base.astype(np.float16),
        q_lora=q_lora.astype(np.float16), d_lora=d_lora.astype(np.float16),
        rb_names=np.asarray(rb_names, dtype=object),
    )
    print(f"\n=== BEFORE (BASE) vs AFTER (LoRA) — ALL FROZEN HOLDOUTS ({report['elapsed_s']}s) ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
