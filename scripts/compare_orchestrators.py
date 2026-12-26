"""Head-to-head comparison: pure-Python AgentOrchestrator vs LangGraphOrchestrator."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_e2e import compute_e2e_metrics
from src.agent.langgraph_orchestrator import LangGraphOrchestrator
from src.agent.orchestrator import AgentOrchestrator


class _ReplayLLM:
    """Deterministic scripted LLM client to isolate orchestration overhead from GPU speed."""

    def __init__(self, case: dict[str, Any]):
        self._step = 0
        self._case = case

    def chat(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self._step += 1
        if self._step == 1:
            return {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {"function": {"name": "search_knowledge_base", "arguments": {"query": self._case["log"][:80]}}},
                    ],
                }
            }
        is_positive = bool(self._case.get("expected_source"))
        return {
            "message": {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "service_name": self._case.get("service") or "unknown",
                        "error_signature": self._case["name"],
                        "root_cause": "Simulated root cause for orchestration benchmark",
                        "severity": "HIGH" if is_positive else "LOW",
                        "remediation_steps": ["Check service logs"],
                        "fix_commands": ["systemctl status app"],
                        "runbook_relevant": is_positive,
                    }
                ),
            }
        }


def _count_lines(rel_path: str) -> int:
    return len((PROJECT_ROOT / rel_path).read_text(encoding="utf-8").splitlines())


def _select_cases(all_cases: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    positives = [case for case in all_cases if case.get("expected_source")]
    negatives = [case for case in all_cases if not case.get("expected_source")]
    neg_count = min(2, len(negatives), max(1, limit // 3))
    pos_count = max(1, limit - neg_count)
    return positives[:pos_count] + negatives[:neg_count]


def _run_suite(
    label: str,
    orchestrator: Any,
    cases: list[dict[str, Any]],
    replay_llm: bool,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    total_steps = 0
    for case in cases:
        if replay_llm:
            orchestrator.ollama_client = _ReplayLLM(case)
        started = time.perf_counter()
        report = orchestrator.analyze_incident(raw_log=case["log"], service=case.get("service"))
        elapsed = time.perf_counter() - started
        total_steps += len(report.agent_steps)
        results.append(
            {
                "id": case["id"],
                "name": case["name"],
                "expected_source": case.get("expected_source"),
                "runbook_source": report.runbook_source,
                "runbook_relevant": report.runbook_relevant,
                "latency_seconds": round(elapsed, 4),
            }
        )
        print(
            f"  [{label:9s}] #{case['id']:2d} {case['name'][:36]:36s} | "
            f"rel={str(report.runbook_relevant):5s} | steps={len(report.agent_steps)} | {elapsed * 1000:.1f}ms"
        )

    metrics = compute_e2e_metrics(results)
    metrics["mean_steps"] = total_steps / len(cases) if cases else 0.0
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare AgentOrchestrator vs LangGraphOrchestrator")
    parser.add_argument("--limit", type=int, default=6, help="Number of benchmark cases (mixed pos + neg)")
    parser.add_argument("--replay", action="store_true", help="Use deterministic replay LLM to measure framework overhead")
    args = parser.parse_args()

    all_cases = json.loads((PROJECT_ROOT / "data" / "benchmark_cases.json").read_text(encoding="utf-8"))
    selected = _select_cases(all_cases, args.limit)
    mode = "replay (framework overhead)" if args.replay else "live LLM"
    print(f"Selected {len(selected)} cases [{mode}]:\n")

    py_metrics = _run_suite("Python", AgentOrchestrator(), selected, replay_llm=args.replay)
    lg_metrics = _run_suite("LangGraph", LangGraphOrchestrator(use_checkpointer=True), selected, replay_llm=args.replay)

    py_loc = _count_lines("src/agent/orchestrator.py")
    lg_loc = _count_lines("src/agent/langgraph_orchestrator.py")

    print("\n=== SIDE-BY-SIDE SUMMARY ===")
    print(f"{'Metric':26s} | {'Pure Python':>14s} | {'LangGraph':>14s}")
    print("-" * 60)
    print(f"{'Orchestrator LOC':26s} | {py_loc:14d} | {lg_loc:14d}")
    print(f"{'Runbook Hit Rate':26s} | {py_metrics['runbook_hit_rate']:14.3f} | {lg_metrics['runbook_hit_rate']:14.3f}")
    print(f"{'Abstention Rate':26s} | {py_metrics['abstention_rate']:14.3f} | {lg_metrics['abstention_rate']:14.3f}")
    print(f"{'Mean Latency (ms)':26s} | {py_metrics['mean_latency_seconds'] * 1000:14.1f} | {lg_metrics['mean_latency_seconds'] * 1000:14.1f}")
    print(f"{'Mean Trace Steps':26s} | {py_metrics['mean_steps']:14.2f} | {lg_metrics['mean_steps']:14.2f}")


if __name__ == "__main__":
    main()
