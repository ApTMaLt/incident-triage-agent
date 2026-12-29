"""Leak-free, model-agnostic calibration harness for operator-labeled real production incidents.

Reads an external JSONL file (never committed to git) of sanitized real incidents with fields:
``timestamp``, ``group`` (optional fault/incident group), ``raw_log``, ``service``,
``runbook_source``, ``label`` (0 or 1), and precomputed or similarity fields
(``pos_sim``, ``neg_sim``, ``service_mismatch``).

Splits strictly by timestamp or group into ``dev`` and ``held_out_test``, selects
``sim_threshold`` and ``neg_margin`` solely on ``dev``, and reports exact Clopper-Pearson
95% upper FPR bounds once on untouched ``held_out_test``. Never fabricates synthetic metrics.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from src.core.sanitizer import sanitize_log

DEFAULT_SIM_GRID = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
DEFAULT_MARGIN_GRID = (0.00, 0.03, 0.05, 0.10, 0.15)


def clopper_pearson_upper_95(errors: int, total: int) -> float:
    """One-sided 95% upper bound on FPR (matches ``src.jev.trainer.clopper_pearson_upper_95`` without heavy imports)."""
    if total <= 0:
        return 1.0
    if errors <= 0:
        return round(1.0 - (0.05 ** (1.0 / total)), 4)
    if errors >= total:
        return 1.0
    z = 1.64485
    p_hat = errors / total
    denom = 1.0 + (z**2) / total
    center = p_hat + (z**2) / (2.0 * total)
    margin = z * math.sqrt((p_hat * (1.0 - p_hat) + (z**2) / (4.0 * total)) / total)
    return round(min(1.0, (center + margin) / denom), 4)


def load_and_sanitize_records(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Load JSONL rows, sanitize all text fields, and drop malformed rows explicitly."""
    records: list[dict[str, Any]] = []
    skipped = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if not isinstance(raw, dict):
            skipped += 1
            continue
        try:
            label = int(raw["label"])
            pos_sim = float(raw["pos_sim"])
            neg_sim = float(raw.get("neg_sim", 0.0))
        except (KeyError, TypeError, ValueError):
            skipped += 1
            continue
        if label not in (0, 1):
            skipped += 1
            continue
        records.append(
            {
                "timestamp": sanitize_log(str(raw.get("timestamp") or "")),
                "group": sanitize_log(str(raw.get("group") or raw.get("service") or "default")),
                "service": sanitize_log(str(raw.get("service") or "unknown")),
                "runbook_source": sanitize_log(str(raw.get("runbook_source") or "")),
                "sanitized_log": sanitize_log(str(raw.get("raw_log") or ""))[:400],
                "label": label,
                "pos_sim": pos_sim,
                "neg_sim": neg_sim,
                "service_mismatch": float(raw.get("service_mismatch", 0.0)) >= 0.5,
            }
        )
    return records, skipped


def split_records(
    records: list[dict[str, Any]],
    *,
    split_mode: str = "time",
    dev_ratio: float = 0.6,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split records strictly by timestamp or group without leaking held_out_test into dev."""
    if not records:
        return [], []
    ratio = min(0.9, max(0.1, float(dev_ratio)))
    if split_mode == "group":
        groups = sorted({str(r["group"]) for r in records})
        cut = max(1, min(len(groups) - 1, round(len(groups) * ratio))) if len(groups) >= 2 else len(groups)
        dev_groups = set(groups[:cut])
        dev = [r for r in records if r["group"] in dev_groups]
        test = [r for r in records if r["group"] not in dev_groups]
        return dev, test

    ordered = sorted(records, key=lambda r: (str(r["timestamp"]), str(r["group"])))
    cut = max(1, min(len(ordered) - 1, round(len(ordered) * ratio))) if len(ordered) >= 2 else len(ordered)
    return ordered[:cut], ordered[cut:]


def evaluate_thresholds(
    rows: list[dict[str, Any]],
    *,
    sim_threshold: float,
    neg_margin: float,
) -> dict[str, Any]:
    """Evaluate exemplar FAST_PATH rule (mismatch always blocks) on a split."""
    n_pos = sum(1 for r in rows if r["label"] == 1)
    n_neg = sum(1 for r in rows if r["label"] == 0)
    tp = 0
    fp = 0
    for r in rows:
        if r["service_mismatch"]:
            continue
        is_fast = r["pos_sim"] >= sim_threshold and (r["pos_sim"] - r["neg_sim"]) >= neg_margin
        if is_fast:
            if r["label"] == 1:
                tp += 1
            else:
                fp += 1
    recall = (tp / n_pos) if n_pos > 0 else 0.0
    fpr = (fp / n_neg) if n_neg > 0 else 0.0
    return {
        "n_total": len(rows),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "tp": tp,
        "fp": fp,
        "recall": round(recall, 4),
        "fpr": round(fpr, 4),
        "fpr_upper_95": clopper_pearson_upper_95(fp, n_neg),
    }


def calibrate(
    records: list[dict[str, Any]],
    *,
    split_mode: str = "time",
    dev_ratio: float = 0.6,
    sim_grid: tuple[float, ...] = DEFAULT_SIM_GRID,
    margin_grid: tuple[float, ...] = DEFAULT_MARGIN_GRID,
) -> dict[str, Any]:
    """Select (sim_threshold, neg_margin) solely on dev, then report once on held_out_test."""
    dev, test = split_records(records, split_mode=split_mode, dev_ratio=dev_ratio)
    best_key: tuple[int, int, float, float] | None = None
    best_params = (sim_grid[0], margin_grid[0])
    best_dev: dict[str, Any] = {}

    for sim_thr in sim_grid:
        for margin in margin_grid:
            stats = evaluate_thresholds(dev, sim_threshold=sim_thr, neg_margin=margin)
            # Minimize false positives strictly first, then maximize TP, preferring stricter thresholds on ties.
            key = (-stats["fp"], stats["tp"], sim_thr, margin)
            if best_key is None or key > best_key:
                best_key = key
                best_params = (sim_thr, margin)
                best_dev = stats

    test_stats = evaluate_thresholds(test, sim_threshold=best_params[0], neg_margin=best_params[1])
    warnings: list[str] = []
    if test_stats["n_neg"] < 30:
        warnings.append(
            f"Low negative count in held_out_test (n_neg={test_stats['n_neg']}); "
            f"Clopper-Pearson 95% upper FPR bound is wide ({test_stats['fpr_upper_95']:.4f})."
        )
    return {
        "status": "ok",
        "split_mode": split_mode,
        "selected": {"sim_threshold": best_params[0], "neg_margin": best_params[1]},
        "dev": best_dev,
        "held_out_test": test_stats,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Leak-free calibration harness for real labeled incidents")
    parser.add_argument("--input", type=Path, required=False, default=None)
    parser.add_argument("--split-mode", choices=("time", "group"), default="time")
    parser.add_argument("--dev-ratio", type=float, default=0.6)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    if args.input is None or not args.input.exists():
        result = {
            "status": "awaiting_real_incidents",
            "message": "No real labeled incident JSONL file supplied; skipping calibration (zero synthetic stand-ins).",
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    records, skipped = load_and_sanitize_records(args.input)
    if len(records) < 2:
        result = {
            "status": "insufficient_data",
            "loaded": len(records),
            "skipped": skipped,
            "message": "Need at least 2 valid labeled records across dev and held_out_test splits.",
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    result = calibrate(records, split_mode=args.split_mode, dev_ratio=args.dev_ratio)
    result["skipped_malformed"] = skipped
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
