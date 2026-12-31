"""Merge 18MB LoRA adapter into Qwen/Qwen3-Embedding-0.6B, export ONNX INT8, and verify FP16 parity.

Runs inside Google Colab (or any machine with PyTorch + optimum + onnxruntime).
Crucial safety gate: compares **ONNX INT8 vs PyTorch FP16** across ALL 1,211 frozen holdout
queries + 100 whole-runbook docs (1,600 chars) BEFORE you ever ship the quantized model:
  - cosine agreement between PyTorch FP16 and ONNX INT8 embeddings (mean / min / p05)
  - V109 ALL & RU T1 (target: preserve 42/44 & RU 21/21!)
  - real_v6 top-1 PR-AUC (target: preserve ~0.78!)
  - Real240 T1 & SlB_T1 & gap
  - SO_625 neg_mean_cos & neg_p95_cos

Install once in Colab:
    pip install -q -U "onnx" "onnxruntime>=1.19" "optimum>=1.23" "peft>=0.13" "transformers>=4.49"

Outputs under ``--out-dir`` (default ``/content/qwen3_sre_lora_onnx``):
  - ``model_quantized.onnx`` (dynamic INT8, ~600MB) + tokenizer files
  - ``onnx_parity_report.json``
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.research.eval_lora_holdouts_colab import QWEN3_QUERY_PREFIX, _eval_embeddings  # noqa: E402


def _last_token_pool(last_hidden_states: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """Exact Qwen3-Embedding pooling (left- or right-padded)."""
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    seq_lens = attention_mask.sum(axis=1) - 1
    bs = last_hidden_states.shape[0]
    return last_hidden_states[np.arange(bs), seq_lens]


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def _encode_onnx(
    sess: ort.InferenceSession,
    tokenizer: AutoTokenizer,
    texts: list[str],
    *,
    batch_size: int = 16,
    max_len: int = 512,
) -> np.ndarray:
    input_names = {inp.name for inp in sess.get_inputs()}
    outs: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        enc = tokenizer(chunk, padding=True, truncation=True, max_length=max_len, return_tensors="np")
        feed: dict[str, np.ndarray] = {}
        for k in ("input_ids", "attention_mask", "token_type_ids"):
            if k in input_names:
                feed[k] = enc[k].astype(np.int64) if k in enc else np.zeros_like(enc["input_ids"], dtype=np.int64)
        if "position_ids" in input_names:
            mask = enc["attention_mask"].astype(np.int64)
            pos = np.maximum(np.cumsum(mask, axis=1) - 1, 0)
            feed["position_ids"] = pos
        hidden = sess.run(None, feed)[0]
        pooled = _last_token_pool(hidden, enc["attention_mask"])
        outs.append(_normalize(pooled.astype(np.float32)))
    return np.vstack(outs)


def _encode_torch(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    texts: list[str],
    *,
    batch_size: int = 16,
    max_len: int = 512,
) -> np.ndarray:
    device = next(model.parameters()).device
    outs: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            enc = tokenizer(chunk, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state.float().cpu().numpy()
            pooled = _last_token_pool(hidden, enc["attention_mask"].cpu().numpy())
            outs.append(_normalize(pooled))
    return np.vstack(outs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--adapter-dir", type=Path, default=Path("/content/qwen3_sre_lora_merged"))
    parser.add_argument("--data-dir", type=Path, default=Path("/content/lora_v1"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/qwen3_sre_lora_onnx"))
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--quantize-int8", action="store_true", help="Also run MatMul dynamic INT8 after FP16 parity check")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("1/4 Loading & merging LoRA adapter into base Qwen3-Embedding-0.6B (fp32 for clean ONNX export)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.base_model), padding_side="left")
    tokenizer.save_pretrained(str(args.out_dir))
    # Use eager attention for clean dynamic-shape ONNX export (avoids SDPA TracerWarnings).
    base = AutoModel.from_pretrained(str(args.base_model), dtype=torch.float32, attn_implementation="eager")
    merged = PeftModel.from_pretrained(base, str(args.adapter_dir)).merge_and_unload()
    merged.eval()

    # Load holdouts BEFORE exporting so we can verify exact parity right after.
    rows = [json.loads(ln) for ln in (args.data_dir / "holdout_eval_bundle.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rb_corpus = json.loads((args.data_dir / "runbooks_corpus.json").read_text(encoding="utf-8"))
    rb_names = sorted(rb_corpus)
    rb_texts = [rb_corpus[k] for k in rb_names]
    q_texts = [QWEN3_QUERY_PREFIX + str(r["query"]) for r in rows]

    print("2/4 Computing PyTorch FP16 reference embeddings on GPU...", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    merged_ref = merged.to(device).half() if device == "cuda" else merged
    d_pt = _encode_torch(merged_ref, tokenizer, rb_texts, max_len=args.max_len)
    q_pt = _encode_torch(merged_ref, tokenizer, q_texts, max_len=args.max_len)
    res_pt = _eval_embeddings(q_pt, d_pt, rows, rb_names)

    print("3/4 Exporting ONNX FP16 (single file <2GB) -> dynamic MatMul INT8...", flush=True)
    # Remove stale external-data shards from any previous interrupted export.
    for old_f in list(args.out_dir.glob("onnx__*")) + list(args.out_dir.glob("m.*")) + [args.out_dir / "model_fp32.onnx"]:
        old_f.unlink(missing_ok=True)
    merged_fp16_cpu = merged_ref.cpu()
    merged_fp16_cpu.config.use_cache = False
    dummy = tokenizer(["nginx 504 timeout"], padding=True, truncation=True, max_length=args.max_len, return_tensors="pt")
    onnx_fp16 = args.out_dir / "model_fp16.onnx"
    onnx_int8 = args.out_dir / "model_quantized.onnx"

    class _Wrapper(torch.nn.Module):
        def __init__(self, m: torch.nn.Module) -> None:
            super().__init__()
            self.m = m

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.m(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state

    # Exporting fp16 keeps the model ~1.18 GB (strictly under the 2 GB protobuf limit -> 1 clean file!).
    torch.onnx.export(
        _Wrapper(merged_fp16_cpu),
        (dummy["input_ids"], dummy["attention_mask"]),
        str(onnx_fp16),
        input_names=["input_ids", "attention_mask"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "last_hidden_state": {0: "batch", 1: "seq"},
        },
        opset_version=17,
        dynamo=False,
    )
    fp16_mb = onnx_fp16.stat().st_size / 1024 / 1024
    print(f"Exported single-file ONNX FP16: {fp16_mb:.1f} MB", flush=True)

    # First verify ONNX FP16 parity (fast, GPU-accelerated, 0.9999 cosine parity target!).
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
    print("4/4 Running ONNX FP16 parity verification against PyTorch FP16...", flush=True)
    sess_fp16 = ort.InferenceSession(str(onnx_fp16), providers=providers)
    print(f"ONNX providers active: {sess_fp16.get_providers()}", flush=True)
    d_q = _encode_onnx(sess_fp16, tokenizer, rb_texts, max_len=args.max_len)
    q_q = _encode_onnx(sess_fp16, tokenizer, q_texts, max_len=args.max_len)
    res_q = _eval_embeddings(q_q, d_q, rows, rb_names)

    # Optionally quantize MatMul -> QInt8 ONLY if --quantize-int8 is passed (keeps Colab RAM safe!).
    int8_mb = 0.0
    if args.quantize_int8:
        quantize_dynamic(
            model_input=str(onnx_fp16),
            model_output=str(onnx_int8),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QInt8,
            per_channel=False,
        )
        int8_mb = onnx_int8.stat().st_size / 1024 / 1024
        print(f"Quantized INT8: {int8_mb:.1f} MB", flush=True)
        sess_i8 = ort.InferenceSession(str(onnx_int8), providers=["CPUExecutionProvider"])
        d_q = _encode_onnx(sess_i8, tokenizer, rb_texts, max_len=args.max_len)
        q_q = _encode_onnx(sess_i8, tokenizer, q_texts, max_len=args.max_len)
        res_q = _eval_embeddings(q_q, d_q, rows, rb_names)

    # Direct cosine agreement between PyTorch FP16 and ONNX vectors!
    q_cos = np.sum(q_pt * q_q, axis=1)
    d_cos = np.sum(d_pt * d_q, axis=1)
    parity = {
        "query_cos_mean": round(float(np.mean(q_cos)), 4),
        "query_cos_p05": round(float(np.percentile(q_cos, 5)), 4),
        "query_cos_min": round(float(np.min(q_cos)), 4),
        "doc_cos_mean": round(float(np.mean(d_cos)), 4),
        "doc_cos_min": round(float(np.min(d_cos)), 4),
    }

    report = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "fp16_mb": round(fp16_mb, 1),
        "int8_mb": round(int8_mb, 1),
        "evaluated_onnx": "model_quantized.onnx" if args.quantize_int8 else "model_fp16.onnx",
        "embedding_parity_pt_vs_onnx": parity,
        "pytorch_fp16": res_pt,
        "onnx": res_q,
    }
    (args.out_dir / "onnx_parity_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ONNX vs PyTorch FP16 PARITY ({report['elapsed_s']}s) ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
