"""Apples-to-apples ablation of IncidentFingerprint policies strictly on top of SRE-Jev v10.2.

Compares ``off``, ``strict``, ``lenient``, ``veto``, and ``incomplete_to_assist`` across:
  - Frozen holdouts (real240, real_v6, SO_608_clean)
  - Live Docker in_stack_v1 TEST (n=144, auto service hint)
on BOTH ``data/runbooks/`` (0 annotations) and ``data/runbooks_annotated/`` (100 annotations).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.incident_fingerprint import (  # noqa: E402
    IncidentFingerprint,
    apply_fingerprint_policy,
    compare_fingerprints,
    extract_incident_fingerprint,
    find_sibling_fingerprints,
    fingerprint_from_runbook_metadata,
)
from src.agent.verification_probe import parse_runbook_metadata  # noqa: E402


def _load_candidates(runbooks_dir: Path) -> tuple[dict[str, IncidentFingerprint], dict[str, str]]:
    fps: dict[str, IncidentFingerprint] = {}
    errors: dict[str, str] = {}
    for path in sorted(runbooks_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8", errors="replace")
        meta = parse_runbook_metadata(raw)
        if meta.errors and any("incident-fingerprint" in err for err in meta.errors):
            errors[path.name] = "; ".join(meta.errors)
        fps[path.name] = fingerprint_from_runbook_metadata(
            meta.fingerprint,
            raw,
            source_file=path.name,
            title=path.stem,
        )
    return fps, errors


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _v10_2_fast_path(row: dict[str, Any], tau_hi: float = 0.73) -> bool:
    return (
        float(row["v10_p"]) >= tau_hi
        and bool(row.get("agree", True))
        and not bool(row.get("mismatch", False))
    )


def _eval_subset(
    rows: list[dict[str, Any]],
    cands: dict[str, IncidentFingerprint],
    cand_errors: dict[str, str],
    policy: str,
    *,
    tau_hi: float = 0.73,
    is_so_clean: bool = False,
) -> dict[str, Any]:
    tp = fp = wrb = blocked_tp = blocked_fp = assist_tp = assist_fp = 0
    for row in rows:
        if not _v10_2_fast_path(row, tau_hi=tau_hi):
            continue
        doc = str(row.get("doc_name") or "")
        gold = str(row.get("gold") or "")
        y = int(row.get("y", 0))
        is_exact = (not is_so_clean) and (y == 1)
        is_wrb = (not is_so_clean) and bool(gold) and (doc != gold)

        if doc in cand_errors:
            allowed, status = False, "invalid"
        else:
            inc_fp = extract_incident_fingerprint(str(row.get("query") or ""), service=row.get("service") or None)
            cand_fp = cands.get(doc)
            siblings = (
                find_sibling_fingerprints(cand_fp, [fp for name, fp in cands.items() if name != doc])
                if cand_fp
                else []
            )
            cmp = compare_fingerprints(inc_fp, cand_fp, sibling_fingerprints=siblings)
            if policy == "incomplete_to_assist":
                allowed, status, _ = apply_fingerprint_policy(cmp, "strict")
            else:
                allowed, status, _ = apply_fingerprint_policy(cmp, policy)

        if allowed:
            if is_exact:
                tp += 1
            else:
                fp += 1
                if is_wrb:
                    wrb += 1
        elif policy == "incomplete_to_assist" and status == "incomplete":
            if is_exact:
                assist_tp += 1
            else:
                assist_fp += 1
        else:
            if is_exact:
                blocked_tp += 1
            else:
                blocked_fp += 1

    return {
        "tp": tp,
        "fp": fp,
        "wrb": wrb,
        "blocked_tp": blocked_tp,
        "blocked_fp": blocked_fp,
        "assist_tp": assist_tp,
        "assist_fp": assist_fp,
    }


def main() -> int:
    holdout_path = REPO_ROOT / "data/external/colab_t4_duel/jina_holdout_pairs.jsonl"
    instack_path = REPO_ROOT / "data/external/colab_t4_duel/jina_instack_pairs.jsonl"
    if not holdout_path.exists() or not instack_path.exists():
        print("Missing data/external/colab_t4_duel/*_pairs.jsonl")
        return 1

    holdout = _load_jsonl(holdout_path)
    instack = _load_jsonl(instack_path)
    suites = {
        "real240": [r for r in holdout if r["suite"] == "real240"],
        "real_v6": [r for r in holdout if r["suite"] == "real_v6"],
        "so_608_clean": [r for r in holdout if r.get("is_so_clean_neg")],
        "in_stack_auto": instack,
    }
    policies = ("off", "strict", "lenient", "veto", "incomplete_to_assist")

    for dir_label, rdir in (
        ("data/runbooks", REPO_ROOT / "data/runbooks"),
        ("data/runbooks_annotated", REPO_ROOT / "data/runbooks_annotated"),
    ):
        cands, cand_errors = _load_candidates(rdir)
        print(f"\n=== {dir_label} (errors={len(cand_errors)}) ===")
        header = (
            f"{'policy':21s} | {'r240 TP/FP':10s} | {'rv6 TP/FP(W)':12s} | "
            f"{'SO_608 FP':9s} | {'in_stk TP/FP(W)':15s}"
        )
        print(header)
        print("-" * len(header))
        for pol in policies:
            r240 = _eval_subset(suites["real240"], cands, cand_errors, pol)
            rv6 = _eval_subset(suites["real_v6"], cands, cand_errors, pol)
            so = _eval_subset(suites["so_608_clean"], cands, cand_errors, pol, is_so_clean=True)
            istk = _eval_subset(suites["in_stack_auto"], cands, cand_errors, pol)
            extra = ""
            if pol == "incomplete_to_assist":
                extra = (
                    f"  [+assist: r240 {r240['assist_tp']}/{r240['assist_fp']}, "
                    f"rv6 {rv6['assist_tp']}/{rv6['assist_fp']}, "
                    f"SO {so['assist_fp']}, istk {istk['assist_tp']}/{istk['assist_fp']}]"
                )
            print(
                f"{pol:21s} | {r240['tp']:2d}/18 FP={r240['fp']:<2d} | "
                f"{rv6['tp']:2d}/70 FP={rv6['fp']}({rv6['wrb']}) | "
                f"{so['fp']:3d}/608   | "
                f"{istk['tp']:2d}/74 FP={istk['fp']}({istk['wrb']}){extra}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
