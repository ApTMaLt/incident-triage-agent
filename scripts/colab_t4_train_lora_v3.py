"""Candidate A (Colab T4): LoRA v3 on Qwen3-Embedding-0.6B with Symptom-Only index + weighted OOD-tail hinge.

Directly targets the real wall discovered by CPU ablation:
- ``rv6 neg_p95 = 0.7290 > rv6 pos_med = 0.7252`` (PARTIAL/UNCOVERED sibling negatives!)
- Uses Symptom-Only docs for dense embeddings (+0.0333 cosine gap) + full-text BM25 for RRF.
- Composite objective:
    L_total = lambda_mnrl * L_mnrl(triplets)
            + lambda_ood  * weighted_hinge(cos(q_neg, d_top1) - m_neg)   [3.0x on PARTIAL/UNCOVERED & top-10% tail]
            + lambda_pos  * hinge(m_pos - cos(q_pos, d^+))
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


_QUERY_PREFIX = (
    "Instruct: Given an incident error log or operator ticket, "
    "retrieve the matching SRE runbook.\nQuery: "
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab T4 Candidate A: LoRA v3 OOD-tail hinge (sibling-weighted).")
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("./out_lora_v3"))
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=384)
    parser.add_argument("--m-pos", type=float, default=0.78)
    parser.add_argument("--m-neg", type=float, default=0.40)
    parser.add_argument("--lambda-ood", type=float, default=1.0)
    parser.add_argument("--lambda-pos", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    sym_docs = json.loads((args.bundle_dir / "symptom_docs.json").read_text(encoding="utf-8"))
    triplets = _load_jsonl(args.bundle_dir / "lora_v3_triplets.jsonl")
    w_negs = _load_jsonl(args.bundle_dir / "lora_v3_weighted_negs.jsonl")
    ho_rows = _load_jsonl(args.bundle_dir / "jina_holdout_pairs.jsonl")
    ca_rows = _load_jsonl(args.bundle_dir / "jina_cal_pairs.jsonl")

    if args.dry_run:
        sib_n = sum(1 for r in w_negs if r["verdict"] in {"PARTIAL", "UNCOVERED"})
        print(
            json.dumps(
                {
                    "status": "dry_run_ok",
                    "docs": len(sym_docs),
                    "triplets": len(triplets),
                    "weighted_negs": len(w_negs),
                    "sibling_negs_3x": sib_n,
                    "cal": len(ca_rows),
                    "holdout": len(ho_rows),
                },
                indent=2,
            )
        )
        return 0

    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
    from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup  # type: ignore[import-not-found]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("CUDA GPU required for LoRA v3 training.")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Tesla T4 (sm_75) lacks native bf16 Tensor Cores; fp16 is ~5-6x faster with fp32 master weights in LoRA.
    base = AutoModel.from_pretrained(
        args.base_model,
        dtype=torch.float16,
    ).to(device)
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()

    def _last_token_pool(hidden: Any, mask: Any) -> Any:
        left_pad = mask[:, -1].sum() == mask.shape[0]
        if left_pad:
            emb = hidden[:, -1]
        else:
            seq_len = mask.sum(dim=1) - 1
            emb = hidden[torch.arange(hidden.shape[0], device=hidden.device), seq_len]
        return F.normalize(emb.float(), p=2, dim=-1)

    def _encode_batch(texts: list[str]) -> Any:
        enc = tokenizer(texts, padding=True, truncation=True, max_length=args.max_len, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(**enc)
        return _last_token_pool(out.last_hidden_state, enc["attention_mask"])

    def _encode_eval(texts: list[str], bs: int = 32) -> np.ndarray:
        model.eval()
        chunks = []
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                chunks.append(_encode_batch(texts[i : i + bs]).cpu().numpy())
        return np.vstack(chunks).astype(np.float32)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_ep = max(1, (len(triplets) // args.batch_size) // args.grad_accum)
    total_steps = args.epochs * steps_per_ep
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    rng = np.random.default_rng(42)

    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        perm = rng.permutation(len(triplets))
        neg_perm = rng.permutation(len(w_negs))
        neg_cursor = 0
        running_loss = 0.0
        n_steps = 0
        optimizer.zero_grad()

        for b_idx, start in enumerate(range(0, len(perm), args.batch_size)):
            idxs = perm[start : start + args.batch_size]
            if len(idxs) < 2:
                continue
            b_trip = [triplets[int(i)] for i in idxs]
            q_emb = _encode_batch([f"{_QUERY_PREFIX}{t['query']}" for t in b_trip])
            p_emb = _encode_batch([sym_docs[t["pos_rb"]] for t in b_trip])
            n_emb = _encode_batch([sym_docs[t["neg_rb"]] for t in b_trip])

            # 1) MNRL with explicit hard sibling negatives
            logits = (q_emb @ torch.cat([p_emb, n_emb], dim=0).T) / 0.05
            targets = torch.arange(len(b_trip), device=device)
            l_mnrl = F.cross_entropy(logits, targets)

            # 2) Positive hinge pulling exact matches >= m_pos
            pos_cos = (q_emb * p_emb).sum(dim=-1)
            l_pos = torch.mean(torch.relu(args.m_pos - pos_cos) ** 2)

            # 3) Hard sibling + OOD tail hinge (3.0x on PARTIAL/UNCOVERED & top-10% hardest)
            neg_batch = [w_negs[int(neg_perm[(neg_cursor + k) % len(neg_perm)])] for k in range(args.batch_size)]
            neg_cursor += args.batch_size
            oq_emb = _encode_batch([f"{_QUERY_PREFIX}{r['query']}" for r in neg_batch])
            od_emb = _encode_batch([sym_docs[r["neg_rb"]] for r in neg_batch])
            ood_cos = (oq_emb * od_emb).sum(dim=-1)
            sib_cos = (q_emb * n_emb).sum(dim=-1)
            all_neg_cos = torch.cat([ood_cos, sib_cos], dim=0)
            all_w = torch.cat(
                [
                    torch.tensor([float(r["weight"]) for r in neg_batch], device=device),
                    torch.full((len(b_trip),), 3.0, device=device),
                ],
                dim=0,
            )
            k_tail = max(1, int(np.ceil(all_neg_cos.numel() * 0.10)))
            _, tail_idx = torch.topk(all_neg_cos, k_tail)
            all_w[tail_idx] = all_w[tail_idx] * 3.0
            pen = torch.relu(all_neg_cos - args.m_neg) ** 2
            l_ood = (pen * all_w).sum() / all_w.sum().clamp_min(1.0)

            loss = (l_mnrl + args.lambda_ood * l_ood + args.lambda_pos * l_pos) / args.grad_accum
            loss.backward()
            running_loss += float(loss.item() * args.grad_accum)
            n_steps += 1
            if (b_idx + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        print(f"Epoch {ep}/{args.epochs}: total_loss={running_loss/max(1,n_steps):.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Save merged HF model + compute exact cosine metrics on holdout
    merged = model.merge_and_unload()
    merged.save_pretrained(args.out_dir / "merged_hf")
    tokenizer.save_pretrained(args.out_dir / "merged_hf")

    rb_names = sorted(sym_docs.keys())
    d_sym_v3 = _encode_eval([sym_docs[n] for n in rb_names], bs=16)
    q_ho_v3 = _encode_eval([f"{_QUERY_PREFIX}{r['query']}" for r in ho_rows], bs=32)
    q_ca_v3 = _encode_eval([f"{_QUERY_PREFIX}{r['query']}" for r in ca_rows], bs=32)
    np.savez_compressed(
        args.out_dir / "lora_v3_embs.npz",
        rb_names=np.asarray(rb_names, dtype=object),
        d_sym_v3=d_sym_v3.astype(np.float16),
        q_ho_v3=q_ho_v3.astype(np.float16),
        q_ca_v3=q_ca_v3.astype(np.float16),
    )

    sims = q_ho_v3 @ d_sym_v3.T
    top1_cos = np.max(sims, axis=1)
    top1_names = [rb_names[int(i)] for i in np.argmax(sims, axis=1)]
    so_cos = [float(top1_cos[i]) for i, r in enumerate(ho_rows) if r.get("is_so_clean_neg")]
    rv6_neg_cos = [float(top1_cos[i]) for i, r in enumerate(ho_rows) if r.get("suite") == "real_v6" and not r.get("gold")]
    rv6_pos_cos = [float(top1_cos[i]) for i, r in enumerate(ho_rows) if r.get("suite") == "real_v6" and r.get("gold")]
    ru_pos = [(i, r) for i, r in enumerate(ho_rows) if r.get("suite") == "v109" and r.get("gold") and r.get("non_ascii")]
    ru_t1 = sum(1 for i, r in ru_pos if top1_names[i] == r["gold"])
    rv6_pos_rows = [(i, r) for i, r in enumerate(ho_rows) if r.get("suite") == "real_v6" and r.get("gold")]
    rv6_t1 = sum(1 for i, r in rv6_pos_rows if top1_names[i] == r["gold"])
    r240_pos_rows = [(i, r) for i, r in enumerate(ho_rows) if r.get("suite") == "real240" and r.get("gold")]
    r240_t1 = sum(1 for i, r in r240_pos_rows if top1_names[i] == r["gold"])

    report = {
        "baseline_v1_sym": {"so_608_clean_neg_p95": 0.5667, "rv6_neg_p95": 0.7290, "rv6_pos_med": 0.7252},
        "lora_v3_sym": {
            "so_608_clean_neg_p95": round(float(np.percentile(so_cos, 95)), 4),
            "rv6_neg_p95": round(float(np.percentile(rv6_neg_cos, 95)), 4),
            "rv6_pos_med": round(float(np.median(rv6_pos_cos)), 4),
            "r240_dense_t1": f"{r240_t1}/{len(r240_pos_rows)}",
            "rv6_dense_t1": f"{rv6_t1}/{len(rv6_pos_rows)}",
            "ru_dense_t1": f"{ru_t1}/{len(ru_pos)}",
        },
    }
    (args.out_dir / "lora_v3_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Next step: copy merged_hf/ and lora_v3_embs.npz back to evaluate meta_s12+fq AND flat 3084d at cal_fpr in {0.01, 0.02}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
