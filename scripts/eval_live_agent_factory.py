"""Runs the FULL live AgentOrchestrator (qwen2.5-devops:7b) on 1 real Docker episode per fault type."""

import json
import math
import time
from pathlib import Path

from src.agent.orchestrator import AgentOrchestrator
from src.agent.service_detector import detect_target_service
from src.core.config import settings

EPISODES_PATH = Path("data/incident_factory/episodes.jsonl")
OUT_PATH = Path("data/incident_factory/live_agent_results.json")

# Runbook hints ONLY for faults that actually have a matching runbook in data/runbooks/.
FAULT_TO_RUNBOOK_HINT: dict[str, str | None] = {
    "pg_pool_exhaustion": "postgresql_pool_exhaustion",
    "pg_lock_contention": None,
    "pg_latency_spike": None,
    "pg_dependency_down": "postgresql_connection_refused",
    "pg_connection_reset": None,
    "pg_schema_drift": None,
    "redis_oom_maxmemory": "redis_oom_maxmemory",
    "redis_latency_spike": None,
    "redis_dependency_down": "redis_docker_localhost_econnrefused",
    "redis_connection_reset": None,
    "nginx_502_upstream_down": "nginx_502_bad_gateway",
    "nginx_504_gateway_timeout": "nginx_504_gateway_timeout",
    "nginx_413_payload_too_large": "nginx_413_request_entity_too_large",
    "dual_fault_pg_redis": None,
    "healthy_baseline": None,
    "healthy_benign_warning": None,
}


def wilson_ci(successes: int, total: int, z_score: float = 1.96) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (low, high)."""
    if total == 0:
        return 0.0, 0.0
    phat = successes / total
    denom = 1.0 + (z_score**2) / total
    center = (phat + (z_score**2) / (2.0 * total)) / denom
    half = (z_score * math.sqrt((phat * (1.0 - phat) + (z_score**2) / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _norm_svc(name: str) -> str:
    low = name.strip().lower()
    if low in {"postgres", "pg", "psycopg"}:
        return "postgresql"
    return low


def main() -> None:
    """Evaluate 1 representative episode per unique fault type using live Ollama LLM."""
    all_eps = [json.loads(line) for line in EPISODES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen_faults: set[str] = set()
    sample: list[dict] = []
    for ep in all_eps:
        if ep["fault_type"] not in seen_faults:
            seen_faults.add(ep["fault_type"])
            sample.append(ep)

    orchestrator = AgentOrchestrator()
    rows: list[dict] = []
    fault_total = 0
    classic_l1 = 0
    agent_l1 = 0
    abstain_ok = 0
    abstain_total = 0
    l3_ok = 0
    l3_total = 0
    latencies: list[float] = []

    print(f"Running live {settings.effective_llm_model} on {len(sample)} unique real Docker fault scenarios...")
    for ep in sample:
        raw_log = str(ep["raw_log"])
        gt_svc = str(ep["root_service"])
        hint = FAULT_TO_RUNBOOK_HINT.get(ep["fault_type"])
        classic_svc = detect_target_service(raw_log) or "unknown"

        started = time.perf_counter()
        try:
            report = orchestrator.analyze_incident(raw_log=raw_log)
            elapsed = round(time.perf_counter() - started, 1)
            pred_svc = _norm_svc(report.service_name)
            route = report.execution_route.value
            relevant = report.runbook_relevant
            rb_src = report.runbook_source
            status = "ok"
        except Exception as exc:
            elapsed = round(time.perf_counter() - started, 1)
            pred_svc, route, relevant, rb_src, status = "error", "ERROR", False, str(exc)[:60], "error"

        latencies.append(elapsed)
        if ep["is_incident"]:
            fault_total += 1
            if classic_svc == gt_svc:
                classic_l1 += 1
            if pred_svc == gt_svc:
                agent_l1 += 1
            if hint is not None:
                l3_total += 1
                if relevant and hint in rb_src:
                    l3_ok += 1
        if hint is None:
            abstain_total += 1
            if not relevant:
                abstain_ok += 1

        rows.append(
            {
                "episode_id": ep["episode_id"],
                "fault_type": ep["fault_type"],
                "gt_svc": gt_svc,
                "classic_svc": classic_svc,
                "agent_svc": pred_svc,
                "route": route,
                "relevant": relevant,
                "runbook_source": rb_src,
                "latency_s": elapsed,
                "status": status,
            }
        )
        print(
            f"  [{ep['fault_type']:<27}] gt={gt_svc:<10} classic={classic_svc:<10} "
            f"agent={pred_svc:<10} rel={str(relevant):<5} {route:<13} {elapsed:>5.1f}s | {rb_src[:32]}"
        )

    OUT_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    c_lo, c_hi = wilson_ci(classic_l1, fault_total)
    a_lo, a_hi = wilson_ci(agent_l1, fault_total)
    ab_lo, ab_hi = wilson_ci(abstain_ok, abstain_total)
    l3_lo, l3_hi = wilson_ci(l3_ok, l3_total)
    mean_lat = sum(latencies) / max(1, len(latencies))

    print("\n=== FULL LIVE AGENT vs CLASSIC BASELINE (REAL DOCKER FAULTS, ZERO LEAKAGE) ===")
    print(f"Scenarios: {len(sample)} ({fault_total} real faults, {len(sample) - fault_total} non-incidents) | model={settings.effective_llm_model}")
    print(f"L1 Classic ServiceDetector : {classic_l1}/{fault_total} = {classic_l1 / max(1, fault_total):.3f}  95% CI [{c_lo:.3f}, {c_hi:.3f}]")
    print(f"L1 Live Agent (ReAct+Tools): {agent_l1}/{fault_total} = {agent_l1 / max(1, fault_total):.3f}  95% CI [{a_lo:.3f}, {a_hi:.3f}]")
    print(f"L3 Exact Runbook (where ex): {l3_ok}/{l3_total} = {l3_ok / max(1, l3_total):.3f}  95% CI [{l3_lo:.3f}, {l3_hi:.3f}]")
    print(f"Abstention (no-rb/healthy) : {abstain_ok}/{abstain_total} = {abstain_ok / max(1, abstain_total):.3f}  95% CI [{ab_lo:.3f}, {ab_hi:.3f}]")
    print(f"Mean latency               : {mean_lat:.1f}s (max={max(latencies):.1f}s)")


if __name__ == "__main__":
    main()
