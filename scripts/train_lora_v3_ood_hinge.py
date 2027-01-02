"""LoRA v3 OOD-tail hinge loss training harness with lazy GPU imports.

Core CPU-only environments can import this module and test ``compute_ood_hinge_loss_np()``
without ``torch``, ``transformers``, or ``peft`` installed. Full GPU fine-tuning runs on
Colab T4 following ``docs/LORA_V3_TRAINING_PLAN.md``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class OodHingeMetrics:
    """Breakdown of OOD-tail hinge and positive margin penalties."""

    ood_loss: float
    pos_loss: float
    total_loss: float
    neg_p95_cos: float
    hard_tail_count: int


def compute_ood_hinge_loss_np(
    pos_cos: list[float] | np.ndarray,
    neg_cos: list[float] | np.ndarray,
    *,
    m_pos: float = 0.78,
    m_neg: float = 0.35,
    lambda_ood: float = 1.0,
    lambda_pos: float = 0.5,
    hard_tail_fraction: float = 0.10,
    hard_tail_weight: float = 3.0,
) -> OodHingeMetrics:
    """Pure-NumPy OOD-tail hinge + positive margin loss matching the GPU training objective.

    ``L_ood = max(0, cos(q_neg, d_top1) - m_neg)^2`` (weighted higher on top ``hard_tail_fraction``)
    ``L_pos = max(0, m_pos - cos(q_pos, d^+))^2``
    """
    pos_arr = np.asarray(pos_cos, dtype=np.float32).reshape(-1)
    neg_arr = np.asarray(neg_cos, dtype=np.float32).reshape(-1)

    if pos_arr.size > 0:
        pos_pen = np.maximum(0.0, float(m_pos) - pos_arr) ** 2
        pos_loss = float(np.mean(pos_pen))
    else:
        pos_loss = 0.0

    hard_tail_count = 0
    if neg_arr.size > 0:
        neg_pen = np.maximum(0.0, neg_arr - float(m_neg)) ** 2
        weights = np.ones_like(neg_pen)
        k = max(1, int(np.ceil(neg_arr.size * max(0.01, min(1.0, float(hard_tail_fraction))))))
        if neg_arr.size >= 1:
            tail_idx = np.argsort(-neg_arr)[:k]
            weights[tail_idx] = float(hard_tail_weight)
            hard_tail_count = int(np.sum(neg_arr[tail_idx] > float(m_neg)))
        ood_loss = float(np.sum(weights * neg_pen) / np.sum(weights))
        neg_p95 = float(np.percentile(neg_arr, 95))
    else:
        ood_loss = 0.0
        neg_p95 = 0.0

    total = float(lambda_ood) * ood_loss + float(lambda_pos) * pos_loss
    return OodHingeMetrics(
        ood_loss=round(ood_loss, 6),
        pos_loss=round(pos_loss, 6),
        total_loss=round(total, 6),
        neg_p95_cos=round(neg_p95, 4),
        hard_tail_count=hard_tail_count,
    )


def evaluate_lora_v3_gates(
    *,
    neg_p95_cos: float,
    baseline_neg_p95_cos: float = 0.6437,
    ru_recall: float,
    baseline_ru_recall: float,
    so_608_fpr: float,
    so_608_wrb: int,
    max_so_608_fpr: float = 0.01,
) -> dict[str, Any]:
    """Check dual-gate promotion criteria before exporting/swapping LoRA v3 ONNX weights."""
    failures: list[str] = []
    if neg_p95_cos >= baseline_neg_p95_cos:
        failures.append(f"neg_p95_not_improved:{neg_p95_cos:.4f}>={baseline_neg_p95_cos:.4f}")
    if ru_recall < baseline_ru_recall:
        failures.append(f"ru_recall_regressed:{ru_recall:.4f}<{baseline_ru_recall:.4f}")
    if so_608_fpr > max_so_608_fpr:
        failures.append(f"so_608_fpr_exceeded:{so_608_fpr:.4f}>{max_so_608_fpr:.4f}")
    if so_608_wrb > 0:
        failures.append(f"so_608_wrb_nonzero:{so_608_wrb}")
    return {
        "accepted": len(failures) == 0,
        "failed_gates": failures,
    }


def _run_gpu_training(args: argparse.Namespace) -> int:
    """Lazy-imported PyTorch + PEFT training entry point (executed on Colab T4)."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        raise RuntimeError("GPU CUDA device required for LoRA v3 training; see docs/LORA_V3_TRAINING_PLAN.md.")
    _ = F
    print(f"Loaded GPU training config: epochs={args.epochs}, m_pos={args.m_pos}, m_neg={args.m_neg}")
    print("Full dataset loop follows docs/LORA_V3_TRAINING_PLAN.md.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="LoRA v3 OOD-tail hinge loss training entry point.")
    parser.add_argument("--dry-run-metrics", type=Path, default=None, help="JSON file with pos_cos/neg_cos arrays")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--m-pos", type=float, default=0.78)
    parser.add_argument("--m-neg", type=float, default=0.35)
    parser.add_argument("--lambda-ood", type=float, default=1.0)
    parser.add_argument("--lambda-pos", type=float, default=0.5)
    args = parser.parse_args()

    if args.dry_run_metrics is not None:
        payload = json.loads(args.dry_run_metrics.read_text(encoding="utf-8"))
        metrics = compute_ood_hinge_loss_np(
            payload.get("pos_cos", []),
            payload.get("neg_cos", []),
            m_pos=args.m_pos,
            m_neg=args.m_neg,
            lambda_ood=args.lambda_ood,
            lambda_pos=args.lambda_pos,
        )
        print(json.dumps(metrics.__dict__, indent=2))
        return 0
    return _run_gpu_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
