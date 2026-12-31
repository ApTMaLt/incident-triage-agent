"""Corporate-laptop LLM-judge for SRE-Jev v5 real_incidents_v2 (Step 2).

Enforces ALL 4 critical guardrails:
1. New runbook draft candidates are flagged/extracted STRICTLY from ``split == 'train'``
   (asserts ZERO ``cal`` or ``test`` records ever enter ``new_runbook_candidates.jsonl``).
2. Presents the Teacher LLM (``deepseek-v4.1-flash`` via ``LLM_BASE_URL``/``LLM_API_KEY``)
   with ``union(top-5 Qwen3 dense + top-3 BM25)`` (up to 8 unique runbooks!) to eliminate
   the dense-only blind spot when the true runbook sits at rank #6-#8.
3. Supports clean incremental JSONL checkpointing (resume safely after any timeout/interrupt).
4. Emits a blind ``n=50`` manual-audit sheet from ``split == 'test'`` (hiding judge verdicts)
   so Cohen's kappa and judge precision can be verified honestly for the thesis/report.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from src.agent.tools import get_vector_store
from src.agent.tools.log_parser import strip_transport_wrappers
from src.core.config import settings
from src.core.ollama_client import get_llm_client
from src.rag.retriever import RunbookRetriever

RAW_IN = Path("data/external/real_v5/real_incidents_v2_candidates.jsonl")
JUDGED_OUT = Path("data/external/real_v5/real_incidents_v2_judged.jsonl")
NEW_RB_OUT = Path("data/external/real_v5/train_only_new_runbook_candidates.jsonl")
BLIND_AUDIT_OUT = Path("data/external/real_v5/blind_audit_50_test.jsonl")
SUMMARY_OUT = Path("benchmarks/results/real_v5_judge_summary.json")

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

_SYSTEM_PROMPT = """You are a strict SRE incident triage judge.
Given a real operational incident post (title + body) and a shortlist of candidate runbooks (union of dense top-5 and BM25 top-3), classify the incident into EXACTLY ONE verdict:
- "EXACT_MATCH": one candidate runbook DIRECTLY addresses the exact same root cause & remediation. Set "matched_runbook" to its exact filename.
- "PARTIAL": vaguely related service/topic, NOT the exact root cause. Set "matched_runbook": null.
- "UNCOVERED": genuine operational incident on a known service, but NO candidate runbook covers this root cause. Set "matched_runbook": null.
- "OOD": general programming/how-to question, feature request, config tutorial, or unrelated noise (not an operational failure). Set "matched_runbook": null.

Return ONLY strict JSON (no markdown fences):
{"verdict": "EXACT_MATCH|PARTIAL|UNCOVERED|OOD", "matched_runbook": "filename.md or null", "reason": "short <=20 word explanation"}"""


def _union_candidates(
    query: str,
    service: str,
    retriever: RunbookRetriever,
) -> list[dict[str, Any]]:
    """Build union(top-5 Qwen3 dense + top-3 BM25) deduplicated by source_file (6-8 unique)."""
    # Use a wider RRF fetch then explicitly take top-5 by dense distance + top-3 by BM25 rank!
    res = retriever.retrieve(query=query, n_results=12, preferred_service=service)
    matches = list(res.get("matches") or [])
    by_dense = sorted(
        matches,
        key=lambda m: (
            0 if service.lower() in str(m.get("source_file", "")).lower() else 1,
            float(m.get("relevance_distance") if m.get("relevance_distance") is not None else 2.0),
        ),
    )[:5]
    by_bm25 = sorted(
        [m for m in matches if m.get("bm25_rank") is not None],
        key=lambda m: int(m["bm25_rank"]),
    )[:3]

    seen: set[str] = set()
    union: list[dict[str, Any]] = []
    for m in by_dense + by_bm25:
        src = Path(str(m.get("source_file", ""))).name
        if src and src not in seen:
            seen.add(src)
            union.append(m)
    return union[:8]


def _format_candidates(cands: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for idx, m in enumerate(cands, 1):
        src = Path(str(m.get("source_file", ""))).name
        title = str(m.get("title") or "")
        snippet = str(m.get("runbook_content") or "").replace("\n", " ")[:220]
        lines.append(f"{idx}. {src} | {title} | {snippet}")
    return "\n".join(lines)


def _parse_verdict(text: str, valid_files: set[str]) -> dict[str, Any]:
    match = _JSON_BLOCK_RE.search(text or "")
    if not match:
        return {"verdict": "PARSE_ERROR", "matched_runbook": None, "reason": "no json"}
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"verdict": "PARSE_ERROR", "matched_runbook": None, "reason": "invalid json"}
    verdict = str(obj.get("verdict") or "").strip().upper()
    if verdict not in {"EXACT_MATCH", "PARTIAL", "UNCOVERED", "OOD"}:
        verdict = "PARSE_ERROR"
    matched = obj.get("matched_runbook")
    matched_name = Path(str(matched)).name if matched else None
    if verdict == "EXACT_MATCH" and matched_name not in valid_files:
        # Never hallucinate a runbook outside the candidate union!
        verdict = "PARTIAL"
        matched_name = None
    return {
        "verdict": verdict,
        "matched_runbook": matched_name if verdict == "EXACT_MATCH" else None,
        "reason": str(obj.get("reason") or "")[:140],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=RAW_IN)
    parser.add_argument("--limit", type=int, default=0, help="0 = judge all remaining rows.")
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args()

    rows = [json.loads(ln) for ln in args.input.read_text(encoding="utf-8").splitlines() if ln.strip()]
    done_ids: set[str] = set()
    judged_rows: list[dict[str, Any]] = []
    if JUDGED_OUT.exists():
        for ln in JUDGED_OUT.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                done_ids.add(str(rec["id"]))
                judged_rows.append(rec)

    pending = [r for r in rows if str(r["id"]) not in done_ids]
    if args.limit > 0:
        pending = pending[: args.limit]
    print(f"Total={len(rows)} | already_judged={len(done_ids)} | pending={len(pending)}", flush=True)

    store = get_vector_store()
    retriever = RunbookRetriever(store=store)
    client = get_llm_client()
    model_name = args.model or settings.llm_model or settings.ollama_model
    t0 = time.perf_counter()

    with JUDGED_OUT.open("a", encoding="utf-8") as fout:
        for i, rec in enumerate(pending, 1):
            q = strip_transport_wrappers(str(rec["raw_log"]))
            cands = _union_candidates(q, str(rec["service"]), retriever)
            valid_files = {Path(str(m.get("source_file", ""))).name for m in cands}
            user_msg = (
                f"Service tag: {rec['service']}\n"
                f"Incident post:\n{q[:1000]}\n\n"
                f"Candidate runbooks (union of Qwen3 top-5 + BM25 top-3):\n{_format_candidates(cands)}"
            )
            try:
                resp = client.chat(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                )
                content = str((resp.get("message") or {}).get("content") or "")
                parsed = _parse_verdict(content, valid_files)
            except Exception as exc:
                parsed = {"verdict": "ERROR", "matched_runbook": None, "reason": str(exc)[:120]}

            out_rec = {
                **rec,
                "candidate_union": sorted(valid_files),
                "judge_model": model_name,
                **parsed,
            }
            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            fout.flush()
            judged_rows.append(out_rec)
            if i % 25 == 0 or i == len(pending):
                elapsed = time.perf_counter() - t0
                print(f"  judged {i}/{len(pending)} ({elapsed:.1f}s, last={parsed['verdict']})", flush=True)

    # GUARDRAIL 1: Extract new-runbook candidates STRICTLY from split == 'train'!
    new_rb = [
        r for r in judged_rows
        if r.get("split") == "train" and r.get("eligible_for_new_runbook") and r.get("verdict") == "UNCOVERED"
    ]
    assert all(r.get("split") == "train" for r in new_rb), "LEAK: non-train record in new runbook candidates!"
    NEW_RB_OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in new_rb) + "\n", encoding="utf-8")

    # GUARDRAIL 2: Emit blind n=50 manual audit sheet from split == 'test' (no judge verdicts shown!).
    test_rows = [r for r in judged_rows if r.get("split") == "test"]
    rng = random.Random(42)
    audit_sample = rng.sample(test_rows, min(50, len(test_rows)))
    blind = [
        {
            "id": r["id"],
            "service": r["service"],
            "url": r.get("url", ""),
            "raw_log": r["raw_log"],
            "candidate_union": r.get("candidate_union", []),
            "human_verdict": "",
            "human_matched_runbook": "",
        }
        for r in audit_sample
    ]
    BLIND_AUDIT_OUT.write_text("\n".join(json.dumps(b, ensure_ascii=False) for b in blind) + "\n", encoding="utf-8")

    verdicts = Counter(r.get("verdict") for r in judged_rows)
    by_split = {
        sp: dict(Counter(r.get("verdict") for r in judged_rows if r.get("split") == sp))
        for sp in ("train", "cal", "test")
    }
    slice_b_test = dict(
        Counter(
            r.get("verdict")
            for r in judged_rows
            if r.get("split") == "test" and not r.get("strict_rule_hit")
        )
    )
    summary = {
        "total_judged": len(judged_rows),
        "judge_model": model_name,
        "verdicts_all": dict(verdicts),
        "verdicts_by_split": by_split,
        "test_slice_b_strict_miss_verdicts": slice_b_test,
        "train_only_new_runbook_candidates": len(new_rb),
        "blind_audit_50_path": str(BLIND_AUDIT_OUT),
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {JUDGED_OUT}, {NEW_RB_OUT} ({len(new_rb)} train-only), {BLIND_AUDIT_OUT}, {SUMMARY_OUT}")


if __name__ == "__main__":
    main()
