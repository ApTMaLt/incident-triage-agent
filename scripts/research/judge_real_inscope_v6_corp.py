"""Fast LLM-judge for precomputed real_inscope_v6_prepared.jsonl (corporate laptop, ~3-5 min).

Requires ZERO ChromaDB / fastembed / Qwen3 on the corporate laptop because ``candidate_details``
(unbiased union of Qwen3 top-5 + BM25 top-3) are already precomputed in the input JSONL!

Features:
- Smooth client-side rate limiting (default ``--max-rpm 38`` for a 40 RPM provider cap).
- Incremental JSONL checkpointing (safe resume on Ctrl+C / timeout).
- Strict verdict parsing (never hallucinates a runbook outside ``candidate_union``).
- Generates ``blind_audit_50_test.jsonl`` (verdicts hidden) for human Cohen's kappa check.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from src.core.config import settings
from src.core.ollama_client import get_llm_client

PREPARED_IN = Path("data/external/real_v6/real_inscope_v6_prepared.jsonl")
JUDGED_OUT = Path("data/external/real_v6/real_inscope_v6_judged.jsonl")
BLIND_AUDIT_OUT = Path("data/external/real_v6/blind_audit_50_test.jsonl")
SUMMARY_OUT = Path("benchmarks/results/real_inscope_v6_judge_summary.json")

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

_SYSTEM_PROMPT = """You are a strict SRE incident triage judge.
Given a real operational incident post (title + body) and a shortlist of candidate runbooks (union of dense top-5 and BM25 top-3), classify the incident into EXACTLY ONE verdict:
- "EXACT_MATCH": one candidate runbook DIRECTLY addresses the exact same root cause & remediation. Set "matched_runbook" to its exact filename.
- "PARTIAL": vaguely related service/topic, NOT the exact root cause. Set "matched_runbook": null.
- "UNCOVERED": genuine operational incident on a known service, but NO candidate runbook covers this root cause. Set "matched_runbook": null.
- "OOD": general programming/how-to question, feature request, config tutorial, or unrelated noise (not an operational failure). Set "matched_runbook": null.

Return ONLY strict JSON (no markdown fences):
{"verdict": "EXACT_MATCH|PARTIAL|UNCOVERED|OOD", "matched_runbook": "filename.md or null", "reason": "short <=20 word explanation"}"""


class _RateLimiter:
    def __init__(self, max_rpm: int) -> None:
        self._gap = 60.0 / max(1, max_rpm)
        self._lock = threading.Lock()
        self._next_ts = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_ts:
                sleep_s = self._next_ts - now
                self._next_ts += self._gap
            else:
                sleep_s = 0.0
                self._next_ts = now + self._gap
        if sleep_s > 0:
            time.sleep(sleep_s)


def _format_candidates(details: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"{i}. {d['source_file']} | {d.get('title', '')} | {d.get('snippet', '')}"
        for i, d in enumerate(details, 1)
    )


def _parse_verdict(text: str, valid_files: set[str]) -> dict[str, Any]:
    m = _JSON_BLOCK_RE.search(text or "")
    if not m:
        return {"verdict": "PARSE_ERROR", "matched_runbook": None, "reason": "no json"}
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"verdict": "PARSE_ERROR", "matched_runbook": None, "reason": "invalid json"}
    verdict = str(obj.get("verdict") or "").strip().upper()
    if verdict not in {"EXACT_MATCH", "PARTIAL", "UNCOVERED", "OOD"}:
        verdict = "PARSE_ERROR"
    matched = obj.get("matched_runbook")
    matched_name = Path(str(matched)).name if matched else None
    if verdict == "EXACT_MATCH" and matched_name not in valid_files:
        verdict = "PARTIAL"
        matched_name = None
    return {
        "verdict": verdict,
        "matched_runbook": matched_name if verdict == "EXACT_MATCH" else None,
        "reason": str(obj.get("reason") or "")[:140],
    }


def _judge_one(rec: dict[str, Any], client: Any, model_name: str, limiter: _RateLimiter) -> tuple[dict[str, Any], dict[str, int]]:
    details = list(rec.get("candidate_details") or [])
    valid_files = {str(d["source_file"]) for d in details}
    user_msg = (
        f"Service tag: {rec['service']}\n"
        f"Incident post:\n{str(rec['raw_log'])[:1000]}\n\n"
        f"Candidate runbooks (union of Qwen3 top-5 + BM25 top-3):\n{_format_candidates(details)}"
    )
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    last_err = ""
    for attempt in range(3):
        limiter.wait()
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
            raw_usage = resp.get("usage") or {}
            usage["prompt_tokens"] += int(raw_usage.get("prompt_tokens") or resp.get("prompt_eval_count") or 0)
            usage["completion_tokens"] += int(raw_usage.get("completion_tokens") or resp.get("eval_count") or 0)
            usage["total_tokens"] += int(raw_usage.get("total_tokens") or (usage["prompt_tokens"] + usage["completion_tokens"]))
            out = {k: v for k, v in rec.items() if k != "candidate_details"}
            out.update({"judge_model": model_name, **parsed})
            return out, usage
        except Exception as exc:
            last_err = str(exc)[:140]
            if "429" in last_err or "timeout" in last_err.lower():
                time.sleep(3.0 * (attempt + 1))
            else:
                time.sleep(1.5)
    out = {k: v for k, v in rec.items() if k != "candidate_details"}
    out.update({"judge_model": model_name, "verdict": "ERROR", "matched_runbook": None, "reason": last_err})
    return out, usage


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=PREPARED_IN)
    parser.add_argument("--output", type=Path, default=JUDGED_OUT)
    parser.add_argument("--summary-out", type=Path, default=SUMMARY_OUT)
    parser.add_argument("--blind-out", type=Path, default=BLIND_AUDIT_OUT)
    parser.add_argument("--limit", type=int, default=0, help="0 = judge all remaining rows")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-rpm", type=int, default=38)
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args()

    out_path: Path = args.output
    summary_path: Path = args.summary_out
    blind_path: Path = args.blind_out

    rows = [json.loads(ln) for ln in args.input.read_text(encoding="utf-8").splitlines() if ln.strip()]
    done_ids: set[str] = set()
    judged_rows: list[dict[str, Any]] = []
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_ids.add(str(r["id"]))
                judged_rows.append(r)

    pending = [r for r in rows if str(r["id"]) not in done_ids]
    if args.limit > 0:
        pending = pending[: args.limit]
    model_name = args.model or settings.llm_model or settings.ollama_model
    print(f"Total={len(rows)} | already={len(done_ids)} | pending={len(pending)} | model={model_name} | rpm<={args.max_rpm}", flush=True)

    client = get_llm_client()
    limiter = _RateLimiter(args.max_rpm)
    write_lock = threading.Lock()
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    t0 = time.perf_counter()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(_judge_one, rec, client, model_name, limiter) for rec in pending]
        for done_n, fut in enumerate(as_completed(futs), 1):
            out_rec, u = fut.result()
            with write_lock:
                fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                fout.flush()
                judged_rows.append(out_rec)
                for k in totals:
                    totals[k] += u[k]
            if done_n % 25 == 0 or done_n == len(pending):
                print(f"  judged {done_n}/{len(pending)} ({time.perf_counter() - t0:.1f}s, last={out_rec['verdict']})", flush=True)

    # Emit blind n=50 manual audit file from split == 'test' (judge verdicts hidden!).
    test_rows = [r for r in judged_rows if r.get("split") == "test"]
    sample = random.Random(42).sample(test_rows, min(50, len(test_rows)))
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
        for r in sample
    ]
    blind_path.parent.mkdir(parents=True, exist_ok=True)
    blind_path.write_text("\n".join(json.dumps(b, ensure_ascii=False) for b in blind) + ("\n" if blind else ""), encoding="utf-8")

    summary = {
        "total_judged": len(judged_rows),
        "judge_model": model_name,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "tokens": totals,
        "verdicts_all": dict(Counter(r.get("verdict") for r in judged_rows)),
        "verdicts_by_split": {
            sp: dict(Counter(r.get("verdict") for r in judged_rows if r.get("split") == sp))
            for sp in sorted({str(r.get("split") or "") for r in judged_rows})
        },
        "test_slice_b_strict_miss_verdicts": dict(
            Counter(r.get("verdict") for r in judged_rows if r.get("split") == "test" and not r.get("strict_rule_hit"))
        ),
        "blind_audit_50_path": str(blind_path),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote {out_path}, {blind_path}, {summary_path}")


if __name__ == "__main__":
    main()
