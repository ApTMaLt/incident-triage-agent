"""End-to-end LLM evaluation script measuring runbook hit rate, abstention rate, and latency."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def compute_e2e_metrics(results: list[dict[str, Any]]) -> dict[str, float]:
    """Compute aggregate E2E evaluation metrics from per-case results."""
    positives = [item for item in results if item.get("expected_source")]
    negatives = [item for item in results if not item.get("expected_source")]

    pos_hits = sum(
        1
        for item in positives
        if item.get("runbook_relevant") is True
        and str(item.get("expected_source")) in str(item.get("runbook_source") or "")
    )
    neg_abstentions = sum(1 for item in negatives if item.get("runbook_relevant") is False)
    latencies = [float(item.get("latency_seconds", 0.0)) for item in results]

    return {
        "total_cases": float(len(results)),
        "positive_cases": float(len(positives)),
        "negative_cases": float(len(negatives)),
        "runbook_hit_rate": (pos_hits / len(positives)) if positives else 0.0,
        "abstention_rate": (neg_abstentions / len(negatives)) if negatives else 0.0,
        "mean_latency_seconds": (sum(latencies) / len(latencies)) if latencies else 0.0,
    }


def run_e2e_eval(cases_path: Path, limit: int | None = None, ids: set[int] | None = None) -> None:
    """Execute AgentOrchestrator.analyze_incident across benchmark cases and print summary."""
    from src.agent.orchestrator import AgentOrchestrator

    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if ids:
        cases = [case for case in cases if int(case.get("id", -1)) in ids]
    if limit is not None and limit > 0:
        cases = cases[:limit]

    orchestrator = AgentOrchestrator()
    results: list[dict[str, Any]] = []

    for case in cases:
        started = time.perf_counter()
        report = orchestrator.analyze_incident(raw_log=case["log"], service=case.get("service"))
        elapsed = time.perf_counter() - started
        record = {
            "id": case["id"],
            "name": case["name"],
            "execution_route": report.execution_route.value,
            "expected_source": case.get("expected_source"),
            "runbook_source": report.runbook_source,
            "runbook_relevant": report.runbook_relevant,
            "dangerous_commands_count": len(report.dangerous_commands),
            "latency_seconds": round(elapsed, 2),
        }
        results.append(record)
        print(
            f"[{case['id']:2d}] {case['name']:44s} | route={report.execution_route.value} "
            f"| rel={report.runbook_relevant} | src={report.runbook_source} | {elapsed:.1f}s"
        )

    metrics = compute_e2e_metrics(results)
    print("\nE2E Summary:")
    print(f"  Runbook Hit Rate: {metrics['runbook_hit_rate']:.3f} ({int(metrics['positive_cases'])} positives)")
    print(f"  Abstention Rate:  {metrics['abstention_rate']:.3f} ({int(metrics['negative_cases'])} negatives)")
    print(f"  Mean Latency:     {metrics['mean_latency_seconds']:.2f}s")


def parse_ids_arg(raw_ids: str | None) -> set[int] | None:
    """Parse comma-separated benchmark case IDs into a set of integers."""
    if not raw_ids or not raw_ids.strip():
        return None
    return {int(token.strip()) for token in raw_ids.split(",") if token.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end LLM evaluation for Incident Triage Agent")
    parser.add_argument("--cases", type=Path, default=PROJECT_ROOT / "data" / "benchmark_cases.json")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of benchmark cases to execute")
    parser.add_argument("--ids", type=str, default=None, help="Comma-separated benchmark case IDs to execute")
    args = parser.parse_args()
    run_e2e_eval(cases_path=args.cases, limit=args.limit, ids=parse_ids_arg(args.ids))


if __name__ == "__main__":
    main()
