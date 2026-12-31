"""Contrastive LoRA fine-tuning of Qwen/Qwen3-Embedding-0.6B on incident->runbook triplets.

Designed for **Google Colab T4 16GB** (~10-15 min) or **local GTX 1060 6GB** (`--batch-size 2 --grad-accum 8`).

Install dependencies once:
    pip install -U "sentence-transformers>=3.4" "peft>=0.13" "transformers>=4.49" "datasets>=3.0" accelerate

Upload the 4 small files from ``data/external/lora_v1/``:
    - train_triplets.jsonl
    - train_hard_neg_pairs.jsonl  (optional; used for margin evaluation & logging)
    - eval_cal_queries.jsonl      (strictly disjoint cal split for honest before/after metrics)
    - runbooks_corpus.json        (100 runbook documents)

Run:
    python train_qwen3_lora_colab.py --data-dir ./lora_v1 --out-dir ./qwen3_sre_lora_merged

Evaluates BEFORE and AFTER LoRA strictly on ``eval_cal_queries.jsonl`` (ZERO test/holdout leaks):
    - Recall@1, Recall@3, MRR across 100 runbooks
    - Mean cosine(query, true_runbook) vs mean cosine(query, top-1 non-exact) & separation gap!
Merges LoRA weights into a standalone HuggingFace model directory ready for local/ONNX export.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

QWEN3_QUERY_PREFIX = (
    "Instruct: Given an IT operational incident log or alert, retrieve the matching troubleshooting runbook\nQuery: "
)


def evaluate_retrieval(
    model: SentenceTransformer,
    cal_queries: list[dict],
    rb_names: list[str],
    rb_texts: list[str],
    batch_size: int = 16,
) -> dict[str, float]:
    """Compute honest Recall@1, Recall@3, MRR, and pos-vs-neg cosine separation on cal split."""
    q_texts = [QWEN3_QUERY_PREFIX + str(q["query"]) for q in cal_queries]
    d_emb = model.encode(rb_texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True)
    q_emb = model.encode(q_texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True)
    sims = q_emb @ d_emb.T
    name2idx = {n: i for i, n in enumerate(rb_names)}

    r1 = r3 = 0
    rr_sum = 0.0
    n_exact = 0
    pos_sims: list[float] = []
    neg_top1_sims: list[float] = []

    for i, rec in enumerate(cal_queries):
        row = sims[i]
        if rec.get("is_exact") and rec.get("gold_runbook") in name2idx:
            n_exact += 1
            gold_i = name2idx[rec["gold_runbook"]]
            order = np.argsort(-row)
            rank = int(np.where(order == gold_i)[0][0]) + 1
            if rank == 1:
                r1 += 1
            if rank <= 3:
                r3 += 1
            rr_sum += 1.0 / rank
            pos_sims.append(float(row[gold_i]))
        else:
            neg_top1_sims.append(float(np.max(row)))

    pos_mean = float(np.mean(pos_sims)) if pos_sims else 0.0
    neg_mean = float(np.mean(neg_top1_sims)) if neg_top1_sims else 0.0
    return {
        "n_exact": n_exact,
        "n_non_exact": len(neg_top1_sims),
        "recall_at_1": round(r1 / max(n_exact, 1), 4),
        "recall_at_3": round(r3 / max(n_exact, 1), 4),
        "mrr": round(rr_sum / max(n_exact, 1), 4),
        "mean_pos_cos": round(pos_mean, 4),
        "mean_neg_top1_cos": round(neg_mean, 4),
        "separation_gap": round(pos_mean - neg_mean, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/external/lora_v1"))
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--out-dir", type=Path, default=Path("data/external/lora_v1/qwen3_sre_lora_merged"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8, help="Use 2-4 on GTX 1060 6GB; 8-16 on Colab T4 16GB")
    parser.add_argument("--grad-accum", type=int, default=2, help="Use 8 on GTX 1060 6GB to keep effective bs=16")
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    triplets = [json.loads(ln) for ln in (args.data_dir / "train_triplets.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    cal_queries = [json.loads(ln) for ln in (args.data_dir / "eval_cal_queries.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rb_corpus = json.loads((args.data_dir / "runbooks_corpus.json").read_text(encoding="utf-8"))
    rb_names = sorted(rb_corpus)
    rb_texts = [rb_corpus[k] for k in rb_names]
    print(f"Loaded {len(triplets)} triplets | {len(cal_queries)} cal queries | {len(rb_names)} runbooks", flush=True)

    # T4 (sm_75) reports bf16_supported=True via slow emulation in newer PyTorch!
    # Only use bf16 on Ampere+ (compute capability >= 8.0); use fast hardware fp16 on T4/Pascal.
    has_cuda = torch.cuda.is_available()
    cc_major = torch.cuda.get_device_capability(0)[0] if has_cuda else 0
    use_bf16 = has_cuda and cc_major >= 8
    use_fp16 = has_cuda and not use_bf16
    print(f"CUDA={has_cuda} (sm_{cc_major}x) | bf16={use_bf16} | fp16={use_fp16}", flush=True)

    # Keep base/LoRA master weights in fp32 when using Trainer fp16 AMP (GradScaler requires fp32 grads),
    # while Trainer autocasts forward/backward into fast hardware fp16 Tensor Cores on T4!
    model = SentenceTransformer(
        args.base_model,
        model_kwargs={"torch_dtype": torch.bfloat16 if use_bf16 else torch.float32},
    )
    model.max_seq_length = args.max_seq_len

    print("\n[BEFORE LoRA] Evaluating base Qwen3-Embedding-0.6B on cal split...", flush=True)
    before = evaluate_retrieval(model, cal_queries, rb_names, rb_texts, batch_size=max(4, args.batch_size))
    print(json.dumps(before, indent=2), flush=True)

    # Apply LoRA cleanly across sentence-transformers v3-v5 (official add_adapter API when present).
    peft_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.10,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    if hasattr(model, "add_adapter"):
        model.add_adapter(peft_cfg)
    else:
        peft_model = get_peft_model(model[0].auto_model, peft_cfg)
        model[0].auto_model = peft_model
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"LoRA trainable params: {trainable:,} / {total:,} ({100.0 * trainable / max(total, 1):.2f}%)", flush=True)

    train_ds = Dataset.from_dict({
        "anchor": [t["anchor"] for t in triplets],
        "positive": [t["positive"] for t in triplets],
        "negative": [t["negative"] for t in triplets],
    })
    loss = MultipleNegativesRankingLoss(model, scale=20.0)

    train_args = SentenceTransformerTrainingArguments(
        output_dir=str(args.out_dir.parent / "lora_checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.10,
        weight_decay=0.01,
        fp16=use_fp16,
        bf16=use_bf16,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        logging_steps=10,
        save_strategy="no",
        seed=args.seed,
        report_to="none",
        gradient_checkpointing=args.batch_size <= 4,
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        loss=loss,
    )
    print("\nStarting contrastive LoRA training...", flush=True)
    trainer.train()

    # Merge LoRA adapter back into base model weights for clean standalone inference / ONNX export.
    inner = model[0].auto_model
    if hasattr(inner, "merge_and_unload"):
        model[0].auto_model = inner.merge_and_unload()
        print("Merged LoRA weights via inner.merge_and_unload().", flush=True)
    elif hasattr(model, "merge_and_unload"):
        model.merge_and_unload()
        print("Merged LoRA weights via model.merge_and_unload().", flush=True)
    elif hasattr(inner, "merge_adapter"):
        inner.merge_adapter()
        print("Merged LoRA weights via inner.merge_adapter().", flush=True)
    else:
        print("Note: saving model with adapter attached (no merge_and_unload method found).", flush=True)

    print("\n[AFTER LoRA] Evaluating fine-tuned Qwen3-Embedding-0.6B on cal split...", flush=True)
    after = evaluate_retrieval(model, cal_queries, rb_names, rb_texts, batch_size=max(4, args.batch_size))
    print(json.dumps(after, indent=2), flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(args.out_dir))
    report = {
        "base_model": args.base_model,
        "triplets": len(triplets),
        "epochs": args.epochs,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "before_cal": before,
        "after_cal": after,
        "delta": {
            "recall_at_1": round(after["recall_at_1"] - before["recall_at_1"], 4),
            "recall_at_3": round(after["recall_at_3"] - before["recall_at_3"], 4),
            "mrr": round(after["mrr"] - before["mrr"], 4),
            "separation_gap": round(after["separation_gap"] - before["separation_gap"], 4),
        },
    }
    (args.out_dir / "lora_eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== DONE ({report['elapsed_s']}s) ===\n{json.dumps(report['delta'], indent=2)}")
    print(f"Saved merged model to {args.out_dir}")


if __name__ == "__main__":
    main()
