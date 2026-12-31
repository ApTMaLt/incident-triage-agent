"""End-to-end benchmark script executing canonical incident scenarios."""

import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

if sys.platform == "win32":
    for stream in (sys.stdout, sys.stderr):
        reconfig = getattr(stream, "reconfigure", None)
        if callable(reconfig):
            try:
                reconfig(encoding="utf-8")
            except (AttributeError, OSError):
                pass

from src.agent.orchestrator import AgentOrchestrator


def load_test_cases() -> list[dict[str, Any]]:
    """Load benchmark incident cases from JSON file."""
    path = PROJECT_ROOT / "data" / "benchmark_cases.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return []


def run_single_case(orchestrator: AgentOrchestrator, tc: dict[str, Any]) -> dict[str, Any]:
    """Execute analysis for a single test case and return measurement."""
    start = time.perf_counter()
    try:
        report = orchestrator.analyze_incident(raw_log=tc["log"], service=tc.get("service"))
        elapsed = time.perf_counter() - start
        matched = tc["expected_source"] in (report.runbook_source or "")
        return {
            "id": tc["id"],
            "name": tc["name"],
            "service": tc.get("service"),
            "severity": report.severity,
            "error_signature": report.error_signature,
            "root_cause": report.root_cause[:80] + "...",
            "runbook_source": report.runbook_source,
            "latency_sec": round(elapsed, 2),
            "status": "PASS" if matched else "WARN",
            "sample_command": report.fix_commands[0] if report.fix_commands else "N/A",
        }
    except (RuntimeError, ValueError, KeyError, OSError) as exc:
        elapsed = time.perf_counter() - start
        return {
            "id": tc["id"],
            "name": tc["name"],
            "status": "FAIL",
            "latency_sec": round(elapsed, 2),
            "error": str(exc),
        }


def run_all_benchmarks():
    """Run all incident benchmark scenarios and print summary."""
    cases = load_test_cases()
    orchestrator = AgentOrchestrator()
    results = [run_single_case(orchestrator, tc) for tc in cases]

    print("\n" + "=" * 80)
    print("📊 BENCHMARK SUMMARY TABLE")
    print("=" * 80)
    for result in results:
        status_icon = "✅ PASS" if result.get("status") == "PASS" else "⚠️ WARN"
        print(f"[{result['id']}] {result['name'][:30]:<30} | {result.get('latency_sec')}s | {status_icon}")

    avg_lat = sum(result["latency_sec"] for result in results) / len(results) if results else 0
    passed = sum(1 for result in results if result.get("status") == "PASS")
    print("=" * 80)
    print(f"Total: {len(results)} | Passed: {passed}/{len(results)} | Avg Latency: {avg_lat:.2f}s")


if __name__ == "__main__":
    run_all_benchmarks()
