"""CPU ablation harness comparing baseline SRE-Jev routing against z_col/z_row, aux_signals, and entity_norm.

Reports recall, precision, wrong-runbook count, OOD FPR, and exact Clopper-Pearson 95% upper FPR bounds
per variant without requiring GPU inference or external model downloads.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.jev.trainer import clopper_pearson_upper_95  # noqa: E402


def _score_variant(rows: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    """Compute exact safety and recall metrics for a single ablation variant."""
    cov_tp = cov_n = wrb_fp = ood_fp = ood_n = assist_hits = 0
    for row in rows:
        gold = row.get("gold_runbook")
        top1 = str(row.get("top_source") or "")
        p_base = float(row.get("p_base", 0.0))
        tau_hi = float(row.get("tau_hi", 0.73))
        tau_assist = float(row.get("tau_assist", 0.55))

        if variant == "baseline":
            fire = p_base >= tau_hi
            assist = False
        elif variant == "z_col_z_row":
            z_col = float(row.get("z_col", 0.0))
            z_row = float(row.get("z_row", 0.0))
            # Hubness-adjusted score boost for clean runbooks with strong column/row separation.
            fire = p_base >= tau_hi or (p_base >= (tau_hi - 0.12) and z_col >= 4.0 and z_row >= 1.5)
            assist = False
        elif variant == "aux_signals":
            blocked = bool(row.get("has_unmatched_config_drift", False)) or bool(
                row.get("cascade_upstream_detected", False)
            )
            qa_high = float(row.get("qa_question_score", 0.0)) >= 0.75
            sig_ok = bool(row.get("signature_match", False)) or bool(row.get("exact_error_code_match", False))
            fire = (not blocked) and (not qa_high) and (p_base >= tau_hi or (p_base >= (tau_hi - 0.10) and sig_ok))
            assist = False
        elif variant == "entity_norm":
            ex_sim_norm = float(row.get("exemplar_sim_norm", 0.0))
            ex_thr = float(row.get("exemplar_threshold", 0.90))
            blocked = bool(row.get("has_unmatched_config_drift", False)) or bool(
                row.get("cascade_upstream_detected", False)
            )
            fire = (not blocked) and (p_base >= tau_hi or (ex_sim_norm >= ex_thr and bool(row.get("exemplar_source_match", False))))
            assist = (not blocked) and (not fire) and (tau_assist <= p_base < tau_hi)
        else:
            raise ValueError(f"Unknown variant: {variant}")

        if gold is None or str(gold) == "":
            ood_n += 1
            if fire:
                ood_fp += 1
        else:
            cov_n += 1
            if fire:
                if top1 == str(gold):
                    cov_tp += 1
                else:
                    wrb_fp += 1
            elif assist and top1 == str(gold):
                assist_hits += 1

    total_fp = ood_fp + wrb_fp
    precision = cov_tp / (cov_tp + total_fp) if (cov_tp + total_fp) > 0 else 1.0
    recall = cov_tp / cov_n if cov_n > 0 else 0.0
    ood_fpr = ood_fp / ood_n if ood_n > 0 else 0.0
    return {
        "cov_tp": cov_tp,
        "cov_n": cov_n,
        "recall": round(recall, 4),
        "assist_tp": assist_hits,
        "precision": round(precision, 4),
        "wrb_fp": wrb_fp,
        "ood_fp": ood_fp,
        "ood_n": ood_n,
        "ood_fpr": round(ood_fpr, 4),
        "fpr_upper_95": clopper_pearson_upper_95(ood_fp, ood_n),
    }


def run_ablation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate all CPU upgrade ablation variants and return structured JSON summary."""
    variants = ("baseline", "z_col_z_row", "aux_signals", "entity_norm")
    results = {name: _score_variant(rows, name) for name in variants}
    return {
        "n_rows": len(rows),
        "variants": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CPU recall upgrade ablation evaluation.")
    parser.add_argument("--input", type=Path, required=True, help="JSONL evaluation fixture with routing scores & signals")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON report path")
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Ablation input file not found: {args.input}")
    rows = [json.loads(ln) for ln in args.input.read_text(encoding="utf-8").splitlines() if ln.strip()]
    summary = run_ablation(rows)
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    _ = np  # explicit import sanity
    raise SystemExit(main())
