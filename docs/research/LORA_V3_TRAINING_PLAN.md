# LoRA v3 Training Plan (Symptom-Only Index + OOD-Tail Hinge Loss)

> **Outcome (Stage 23, [SRE_JEV_EXPERIMENT.md](../SRE_JEV_EXPERIMENT.md)):** Executed on Colab `Tesla T4` (16 min) and **rejected** — `SO_608_clean neg_p95` and `rv6 neg_p95` decreased, but `rv6 pos_med` also shrank and hybrid `RU T1` regressed (`15/21 → 13/21`). Retained here as historical record.

## Goal

Lower the 95th-percentile OOD negative cosine similarity (`neg_p95_cos`) below LoRA v1's **`0.6437`** on `SO_608_clean` without regressing Russian recall or introducing wrong-runbook errors.

Why LoRA v1 stalled on the tail: `MultipleNegativesRankingLoss` (MNRL) optimizes only relative rank (`cos+ > cos-`), so it does not push high-cosine OOD negatives below a fixed margin.

## 1. Build Symptom-Only Retrieval Documents

Generate clean indexing text (Title + Error signature + Symptoms + Root Cause, excluding `## Remediation` bash blocks) without modifying `data/runbooks/*.md`:

```bash
python scripts/build_symptom_index_docs.py \
  --runbooks-dir data/runbooks \
  --out data/jev_models/symptom_index_docs.jsonl
```

Keep full Markdown runbooks exclusively for answer/remediation generation.

## 2. Composite Training Objective

```text
L_total = lambda_mnrl * L_mnrl
        + lambda_ood  * weighted_mean(max(0, cos(q_neg, d_top1) - 0.35)^2)
        + lambda_pos  * mean(max(0, 0.78 - cos(q_pos, d^+))^2)
```

- **Hard-tail mining**: weight the top 10% highest-cosine negatives in each batch by `3.0x`.
- Reference pure-NumPy implementation: `compute_ood_hinge_loss_np()` in `scripts/train_lora_v3_ood_hinge.py`.

## 3. Colab T4 Hyperparameters

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen3-Embedding-0.6B` |
| LoRA rank / alpha / dropout | `r=16`, `alpha=32`, `dropout=0.05` |
| Target modules | `q_proj, k_proj, v_proj, o_proj` |
| Max sequence length | `384` |
| Optimizer / LR | AdamW, `1.5e-4`, cosine decay, 10% warmup |
| Epochs / Batch | `3` epochs, effective batch `32` (grad accum `4`) |
| Loss weights | `lambda_mnrl=1.0`, `lambda_ood=1.0`, `lambda_pos=0.5`, `m_neg=0.35`, `m_pos=0.78` |
| Chronological split | `train <= 2018`, `cal 2019–2021`, frozen holdouts untouched |

## 4. Dual-Gate Promotion Criteria

Export merged weights to FP16 ONNX (`model_fp16.onnx` + sibling `tokenizer.json`), retrain the `3084d` linear head via `scripts/retrain_jev_3084.py`, and promote **only if all gates pass**:

1. `neg_p95_cos < 0.6437` on `SO_608_clean` (strict improvement over LoRA v1).
2. Russian recall non-regression vs LoRA v1 (`ru_recall >= baseline_ru_recall`).
3. `SO_608_clean` FPR `<= 0.01` with `wrb == 0` and `service_mismatch_fast == 0`.
4. Non-oracle `in_stack_v1` (`--service-source auto`) shows zero new false `FAST_PATH` decisions.

## 5. Runtime Integration Safety Locks

Update `embedding_model` (e.g. `Qwen/Qwen3-Embedding-0.6B-LoRA-v3`) and keep `requires_onnx: true` in the saved JSON router artifact so deployments without the matching `EMBEDDING_ONNX_PATH` fail safe to `SLOW_PATH`.
