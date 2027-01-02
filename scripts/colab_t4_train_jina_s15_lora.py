"""Candidate B (Colab T4): Mini-LoRA fine-tuning of jinaai/jina-reranker-v2-base-multilingual.

Trains on ALL train pairs (Symptom-Only runbook docs, no ## Remediation bash blocks):
- EXACT_MATCH -> label=1, weight=1.0
- PARTIAL / UNCOVERED / HARD_SIBLING / retriever-miss -> label=0, weight=3.0
- SO_OOD -> label=0, weight=1.0

After training:
1. Calibrates thresholds strictly on cal_split at max_cal_fpr in {0.01, 0.02}
2. Prints full 4-table (r240 TP/18 FP/222, rv6 TP/70 FP/88 WRB, SO_608_clean FP/608, RU T1, in_stack_v1 auto)
   both overall and inside gray zone [0.30, 0.73)
3. Exports merged FP16 + dynamic INT8 ONNX and verifies PyTorch vs ONNX logit Pearson correlation (> 0.999)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(x)))))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def pick_cal_threshold(probs: np.ndarray, labels: np.ndarray, max_cal_fpr: float) -> float:
    """Select lowest probability threshold on cal_split keeping negative FPR <= max_cal_fpr."""
    negs = probs[labels == 0]
    if len(negs) == 0:
        return 0.5
    for thr in np.linspace(0.10, 0.99, 179):
        fpr = float(np.mean(negs >= thr))
        if fpr <= max_cal_fpr:
            return round(float(thr), 4)
    return 0.99


def evaluate_full_table(
    label: str,
    cal_rows: list[dict[str, Any]],
    cal_logits: np.ndarray,
    ho_rows: list[dict[str, Any]],
    ho_logits: np.ndarray,
    in_rows: list[dict[str, Any]],
    in_logits: np.ndarray,
    *,
    gray_lo: float = 0.30,
    gray_hi: float = 0.73,
) -> dict[str, Any]:
    """Evaluate Stage-1.5 strictly inside [gray_lo, gray_hi) with v10.1 FAST_PATH above gray_hi."""
    cal_p = np.asarray([_sigmoid(x) for x in cal_logits], dtype=np.float32)
    cal_y = np.asarray([int(r.get("y", 0)) for r in cal_rows], dtype=int)
    cal_gz = np.asarray([gray_lo <= float(r.get("v10_p", 0.0)) < gray_hi for r in cal_rows], dtype=bool)
    ho_p = np.asarray([_sigmoid(x) for x in ho_logits], dtype=np.float32)
    in_p = np.asarray([_sigmoid(x) for x in in_logits], dtype=np.float32) if len(in_rows) else np.zeros(0)

    out: dict[str, Any] = {"label": label, "thresholds": {}}
    for max_fpr in (0.01, 0.02):
        # Fit threshold strictly on cal gray zone (fallback all cal if gray zone tiny)
        if int(np.sum(cal_gz)) >= 20 and int(np.sum(cal_y[cal_gz] == 0)) >= 10:
            tau = pick_cal_threshold(cal_p[cal_gz], cal_y[cal_gz], max_fpr)
        else:
            tau = pick_cal_threshold(cal_p, cal_y, max_fpr)

        def _score_subset(rows: list[dict[str, Any]], probs: np.ndarray, predicate, thr: float = tau) -> str:
            sub = [i for i, r in enumerate(rows) if predicate(r)]
            pos = [i for i in sub if rows[i].get("gold")]
            neg = [i for i in sub if not rows[i].get("gold")]
            tp = wrb = fp = 0
            for i in sub:
                r = rows[i]
                vp = float(r.get("v10_p", 0.0))
                fire = bool(r.get("agree", True)) and (vp >= gray_hi or (gray_lo <= vp < gray_hi and probs[i] >= thr))
                if not fire:
                    continue
                if r.get("gold"):
                    if r.get("doc_name") == r.get("gold"):
                        tp += 1
                    else:
                        wrb += 1
                else:
                    fp += 1
            return f"{tp}/{len(pos)} FP={fp}/{len(neg)} WRB={wrb}"

        r240_s = _score_subset(ho_rows, ho_p, lambda r: r.get("suite") == "real240")
        rv6_s = _score_subset(ho_rows, ho_p, lambda r: r.get("suite") == "real_v6")
        so_negs = [i for i, r in enumerate(ho_rows) if r.get("is_so_clean_neg")]
        so_fp = sum(
            1
            for i in so_negs
            if bool(ho_rows[i].get("agree", True))
            and (
                float(ho_rows[i].get("v10_p", 0.0)) >= gray_hi
                or (gray_lo <= float(ho_rows[i].get("v10_p", 0.0)) < gray_hi and ho_p[i] >= tau)
            )
        )
        in_s = _score_subset(in_rows, in_p, lambda _r: True) if len(in_rows) else "n/a"
        row_res = {
            "tau": tau,
            "r240": r240_s,
            "rv6": rv6_s,
            "so_clean": f"FP={so_fp}/{len(so_negs)} ({100*so_fp/max(1,len(so_negs)):.2f}%)",
            "in_stack_auto": in_s,
        }
        out["thresholds"][f"{max_fpr:.2f}"] = row_res
        print(
            f"[{label} @ cal_fpr={max_fpr:.2f}] tau={tau:.4f} | "
            f"r240 {r240_s} | rv6 {rv6_s} | SO_cln {row_res['so_clean']} | in_stack {in_s}"
        )
    return out


def _detect_lora_targets(model: Any) -> list[str]:
    """Auto-detect exact encoder attention + MLP module names on Jina/XLM-RoBERTa (excl. classifier)."""
    import torch.nn as nn  # type: ignore[import-not-found]

    candidates = ("Wqkv", "out_proj", "fc1", "fc2", "query", "key", "value", "q_proj", "k_proj", "v_proj", "o_proj")
    found: list[str] = []
    for name, module in model.named_modules():
        if "classifier" in name:
            continue
        # Require exact nn.Linear (LinearResidual Wqkv returns a tuple (qkv, x), incompatible with PEFT LoRA Linear).
        if type(module) is nn.Linear:
            leaf = name.split(".")[-1]
            if leaf in candidates:
                found.append(name)
    if not found:
        raise RuntimeError("Could not auto-detect encoder Linear target modules for LoRA.")
    return found


def _score_pairs_pt(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    sym_docs: dict[str, str],
    device: str,
    *,
    max_length: int = 512,
    batch_size: int = 16,
) -> np.ndarray:
    import torch  # type: ignore[import-not-found]

    model.eval()
    logits_out: list[float] = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            pairs = [(str(r["query"]), sym_docs[str(r["doc_name"])]) for r in batch]
            enc = tokenizer(
                [p[0] for p in pairs],
                [p[1] for p in pairs],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            out = model(**enc)
            vals = out.logits.squeeze(-1).float().cpu().numpy()
            logits_out.extend([float(v) for v in np.atleast_1d(vals)])
    return np.asarray(logits_out, dtype=np.float32)


def _export_and_verify_onnx(
    merged_model: Any,
    tokenizer: Any,
    out_dir: Path,
    sample_rows: list[dict[str, Any]],
    sym_docs: dict[str, str],
    pt_sample_logits: np.ndarray,
    *,
    max_length: int = 512,
) -> dict[str, Any]:
    import onnxruntime as ort  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]

    merged_cpu = merged_model.float().cpu().eval()
    dummy = tokenizer(
        ["ERROR: lock timeout"],
        ["# PostgreSQL lock timeout\ncanceling statement due to lock timeout"],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_names = ["input_ids", "attention_mask"]
    dummy_args = (dummy["input_ids"], dummy["attention_mask"])
    dyn_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    }
    fp32_path = out_dir / "jina_s15_lora_fp32.onnx"
    int8_path = out_dir / "jina_s15_lora_int8.onnx"
    torch.onnx.export(
        merged_cpu,
        dummy_args,
        str(fp32_path),
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dyn_axes,
        opset_version=17,
        dynamo=False,
    )
    report: dict[str, Any] = {"fp32_mb": round(fp32_path.stat().st_size / (1024 * 1024), 1)}

    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-not-found]

        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
        report["int8_mb"] = round(int8_path.stat().st_size / (1024 * 1024), 1)
        check_path = int8_path
    except Exception as exc:
        report["int8_error"] = str(exc)
        check_path = fp32_path

    # Parity check + batch=1 CPU latency
    sess = ort.InferenceSession(str(check_path), providers=["CPUExecutionProvider"])
    onnx_logits = []
    latencies_ms = []
    for r in sample_rows[: min(64, len(sample_rows))]:
        enc = tokenizer(
            [str(r["query"])],
            [sym_docs[str(r["doc_name"])]],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
        feed = {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask")}
        t0 = time.perf_counter()
        out = sess.run(["logits"], feed)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        onnx_logits.append(float(np.atleast_1d(out.reshape(-1))[0]))

    n = len(onnx_logits)
    corr = float(np.corrcoef(pt_sample_logits[:n], np.asarray(onnx_logits, dtype=np.float32))[0, 1]) if n >= 3 else 0.0
    report["parity_corr"] = round(corr, 5)
    report["cpu_p50_ms"] = round(float(np.median(latencies_ms)), 1)
    report["cpu_p95_ms"] = round(float(np.percentile(latencies_ms, 95)), 1)
    print(f"ONNX verify ({check_path.name}): corr={corr:.5f}, p50={report['cpu_p50_ms']} ms, p95={report['cpu_p95_ms']} ms")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab T4 Candidate B: Mini-LoRA on jina-reranker-v2.")
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("./out_jina_s15_lora"))
    parser.add_argument("--model-name", type=str, default="jinaai/jina-reranker-v2-base-multilingual")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--dry-run", action="store_true", help="Validate bundle files on CPU without torch/CUDA.")
    parser.add_argument("--skip-onnx", action="store_true")
    args = parser.parse_args()

    sym_docs = json.loads((args.bundle_dir / "symptom_docs.json").read_text(encoding="utf-8"))
    tr_rows = _load_jsonl(args.bundle_dir / "jina_train_pairs.jsonl")
    ca_rows = _load_jsonl(args.bundle_dir / "jina_cal_pairs.jsonl")
    ho_rows = _load_jsonl(args.bundle_dir / "jina_holdout_pairs.jsonl")
    in_rows = _load_jsonl(args.bundle_dir / "jina_instack_pairs.jsonl")

    if args.dry_run:
        missing = [r["doc_name"] for r in (*tr_rows, *ca_rows, *ho_rows, *in_rows) if r["doc_name"] not in sym_docs]
        assert not missing, f"Missing symptom docs: {missing[:5]}"
        pos_n = sum(1 for r in tr_rows if r["label"] == 1)
        w3_n = sum(1 for r in tr_rows if float(r["weight"]) >= 2.5)
        print(
            json.dumps(
                {
                    "status": "dry_run_ok",
                    "docs": len(sym_docs),
                    "train": len(tr_rows),
                    "train_pos": pos_n,
                    "train_sibling_3x": w3_n,
                    "cal": len(ca_rows),
                    "holdout": len(ho_rows),
                    "instack": len(in_rows),
                },
                indent=2,
            )
        )
        return 0

    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
    from torch.utils.data import DataLoader, Dataset  # type: ignore[import-not-found]
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup  # type: ignore[import-not-found]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("CUDA GPU required for training jina-reranker-v2 LoRA.")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    # Load in default dtype (fp32) to avoid jina configuration_xlm_roberta.py string torch_dtype bug
    # and keep master weights numerically stable under fp16 AMP training on T4.
    base_model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        trust_remote_code=True,
    ).to(device)

    print("=== Zero-shot Jina baseline (Symptom-Only docs) ===")
    zs_cal = _score_pairs_pt(base_model, tokenizer, ca_rows, sym_docs, device, max_length=args.max_length)
    zs_ho = _score_pairs_pt(base_model, tokenizer, ho_rows, sym_docs, device, max_length=args.max_length)
    zs_in = _score_pairs_pt(base_model, tokenizer, in_rows, sym_docs, device, max_length=args.max_length) if in_rows else np.zeros(0)
    zs_report = evaluate_full_table("zero_shot_jina_sym", ca_rows, zs_cal, ho_rows, zs_ho, in_rows, zs_in)

    targets = _detect_lora_targets(base_model)
    print(f"Detected LoRA target modules: {targets}")
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=targets,
        modules_to_save=["classifier"],
        bias="none",
        task_type="SEQ_CLS",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    class _PairDS(Dataset):
        def __len__(self) -> int:
            return len(tr_rows)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            r = tr_rows[idx]
            return {
                "q": str(r["query"]),
                "d": sym_docs[str(r["doc_name"])],
                "y": float(r["label"]),
                "w": float(r["weight"]),
            }

    def _collate(batch: list[dict[str, Any]]) -> tuple[dict[str, Any], Any, Any]:
        enc = tokenizer(
            [b["q"] for b in batch],
            [b["d"] for b in batch],
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        y = torch.tensor([b["y"] for b in batch], dtype=torch.float32)
        w = torch.tensor([b["w"] for b in batch], dtype=torch.float32)
        return enc, y, w

    loader = DataLoader(_PairDS(), batch_size=args.batch_size, shuffle=True, collate_fn=_collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * len(loader)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    model.train()
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        ep_loss = 0.0
        for enc, y, w in loader:
            enc = {k: v.to(device) for k, v in enc.items()}
            y = y.to(device)
            w = w.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(**enc).logits.squeeze(-1)
                per_item = F.binary_cross_entropy_with_logits(logits.float(), y, reduction="none")
                loss = (per_item * w).sum() / w.sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())
        print(f"Epoch {ep}/{args.epochs}: weighted_bce={ep_loss/len(loader):.4f} ({time.perf_counter()-t0:.1f}s)")

    print("=== LoRA-tuned Jina Stage-1.5 (Symptom-Only docs) ===")
    ft_cal = _score_pairs_pt(model, tokenizer, ca_rows, sym_docs, device, max_length=args.max_length)
    ft_ho = _score_pairs_pt(model, tokenizer, ho_rows, sym_docs, device, max_length=args.max_length)
    ft_in = _score_pairs_pt(model, tokenizer, in_rows, sym_docs, device, max_length=args.max_length) if in_rows else np.zeros(0)
    ft_report = evaluate_full_table("lora_jina_s15_sym", ca_rows, ft_cal, ho_rows, ft_ho, in_rows, ft_in)

    merged = model.merge_and_unload()
    merged.save_pretrained(args.out_dir / "merged_hf")
    tokenizer.save_pretrained(args.out_dir / "merged_hf")
    np.savez_compressed(args.out_dir / "s15_logits.npz", ft_cal=ft_cal, ft_ho=ft_ho, ft_in=ft_in, zs_ho=zs_ho)

    onnx_report = {}
    if not args.skip_onnx:
        onnx_report = _export_and_verify_onnx(merged, tokenizer, args.out_dir, ho_rows, sym_docs, ft_ho, max_length=args.max_length)

    full_report = {"zero_shot": zs_report, "lora": ft_report, "onnx": onnx_report, "lora_targets": targets}
    (args.out_dir / "s15_lora_eval_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"Saved report -> {args.out_dir / 's15_lora_eval_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
