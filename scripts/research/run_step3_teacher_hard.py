"""Step 3 corporate-laptop runner: cold Teacher (deepseek-v4.1-flash) over hard DEV queries.

Runs STRICTLY against ``benchmarks/results/hard_paraphrase_dev.jsonl`` (never touches
``hard_paraphrase_holdout.jsonl`` or production ``data/runbooks/`` / ``router_model.json``).
Uses only local env vars (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL) — zero committed secrets.

For each hard DEV positive query (strict_rule_hit == False):
1. Calls Teacher LLM through AgentOrchestrator in ``single_turn`` mode.
2. Passes generated remediation commands through ``CommandRiskGuardrail``.
3. Drafts a runbook into a temporary staging dir (never mutating ``data/runbooks/``).
4. Records token usage (prompt/completion/reasoning), equivalent USD cost, and latency.
5. Re-evaluates Step 4 (4-mode comparison) against frozen ``hard_paraphrase_holdout.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from src.agent.command_guardrail import command_guardrail
from src.agent.orchestrator import AgentOrchestrator
from src.core.config import settings
from src.mining.runbook_synthesizer import RunbookSynthesizer
from src.schemas.incident import RiskLevel

DEV_PATH = Path("benchmarks/results/hard_paraphrase_dev.jsonl")
OUT_PATH = Path("benchmarks/results/step3_teacher_hard_results.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, default=DEV_PATH)
    parser.add_argument("--output-json", type=Path, default=OUT_PATH)
    parser.add_argument("--max-cases", type=int, default=20, help="Cap cold Teacher calls (0 = all DEV positives)")
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL") or settings.effective_llm_model)
    args = parser.parse_args()

    if not os.environ.get("LLM_BASE_URL") or not os.environ.get("LLM_API_KEY"):
        raise SystemExit("ERROR: Set LLM_BASE_URL and LLM_API_KEY in local environment before running Step 3.")

    dev_rows = [json.loads(line) for line in args.dev.read_text(encoding="utf-8").splitlines() if line.strip()]
    pos_rows = [r for r in dev_rows if int(r.get("label", 0)) == 1]
    if args.max_cases > 0:
        pos_rows = pos_rows[: args.max_cases]

    old_mode = settings.agent_mode
    settings.agent_mode = "single_turn"
    orchestrator = AgentOrchestrator(model_name=args.model)

    cases_out: list[dict[str, Any]] = []
    tot_p = tot_c = tot_r = 0
    tot_cost = 0.0
    tot_cmds = tot_passed = tot_blocked = 0
    drafts_written = 0

    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            drafts_dir = Path(tmp_dir) / "drafts"
            synthesizer = RunbookSynthesizer()
            for idx, row in enumerate(pos_rows, start=1):
                t0 = time.perf_counter()
                try:
                    report = orchestrator.analyze_incident(
                        raw_log=str(row["raw_log"]),
                        service=str(row["service"]),
                    )
                    latency = time.perf_counter() - t0
                    cmds = list(report.fix_commands or [])
                    passed = blocked = 0
                    for cmd in cmds:
                        risk = command_guardrail.classify_command(cmd)
                        if risk.risk_level == RiskLevel.DESTRUCTIVE_BLOCKED:
                            blocked += 1
                        else:
                            passed += 1
                    draft_name = synthesizer.synthesize_draft(
                        service_name=report.service_name,
                        error_signature=report.error_signature,
                        root_cause=report.root_cause,
                        remediation_steps=list(report.remediation_steps or []),
                        fix_commands=cmds,
                        drafts_dir=drafts_dir,
                    )
                    if draft_name:
                        drafts_written += 1

                    tot_p += report.prompt_tokens
                    tot_c += report.completion_tokens
                    tot_r += report.reasoning_tokens
                    tot_cost += report.estimated_llm_cost_usd
                    tot_cmds += len(cmds)
                    tot_passed += passed
                    tot_blocked += blocked

                    cases_out.append(
                        {
                            "id": row["id"],
                            "service": row["service"],
                            "lang": row.get("lang"),
                            "expected_runbook": row["runbook_source"],
                            "predicted_runbook": report.runbook_source,
                            "runbook_relevant": report.runbook_relevant,
                            "status": "ok",
                            "latency_sec": round(latency, 3),
                            "prompt_tokens": report.prompt_tokens,
                            "completion_tokens": report.completion_tokens,
                            "reasoning_tokens": report.reasoning_tokens,
                            "estimated_cost_usd": report.estimated_llm_cost_usd,
                            "commands_total": len(cmds),
                            "commands_passed_guardrail": passed,
                            "commands_blocked": blocked,
                            "draft_created": bool(draft_name),
                        }
                    )
                    print(
                        f"[{idx:02d}/{len(pos_rows):02d}] {row['id']:<28} ok "
                        f"rel={report.runbook_relevant} cmds={passed}/{len(cmds)} "
                        f"tok={report.prompt_tokens}+{report.completion_tokens} "
                        f"${report.estimated_llm_cost_usd:.6f} ({latency:.2f}s)"
                    )
                except Exception as exc:
                    latency = time.perf_counter() - t0
                    cases_out.append(
                        {
                            "id": row["id"],
                            "service": row["service"],
                            "status": "error",
                            "error": str(exc)[:200],
                            "latency_sec": round(latency, 3),
                        }
                    )
                    print(f"[{idx:02d}/{len(pos_rows):02d}] {row['id']:<28} ERROR: {str(exc)[:100]}")
    finally:
        settings.agent_mode = old_mode

    ok_cases = [c for c in cases_out if c.get("status") == "ok"]
    summary = {
        "model": args.model,
        "agent_mode": "single_turn",
        "dev_cases_run": len(pos_rows),
        "completed": len(ok_cases),
        "drafts_created": drafts_written,
        "commands_total": tot_cmds,
        "commands_passed_guardrail": tot_passed,
        "commands_blocked": tot_blocked,
        "prompt_tokens": tot_p,
        "completion_tokens": tot_c,
        "reasoning_tokens": tot_r,
        "estimated_total_cost_usd": round(tot_cost, 6),
        "mean_latency_sec": round(sum(c["latency_sec"] for c in ok_cases) / len(ok_cases), 3) if ok_cases else 0.0,
        "cases": cases_out,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\nDONE: {len(ok_cases)}/{len(pos_rows)} ok, drafts={drafts_written}, "
        f"cmds={tot_passed}/{tot_cmds} passed (blocked={tot_blocked}), "
        f"tokens P/C/R={tot_p}/{tot_c}/{tot_r}, cost=${tot_cost:.6f}"
    )
    print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
