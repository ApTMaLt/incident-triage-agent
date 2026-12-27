"""Honest live Agent v2 evaluation: separates timeouts from abstentions, measures L2 fault-type accuracy, no fake n."""

import json
import math
import time
from pathlib import Path

from src.agent.orchestrator import AgentOrchestrator
from src.agent.service_detector import detect_target_service
from src.core.config import settings

EPISODES_PATH = Path("data/incident_factory/episodes.jsonl")
OUT_PATH = Path("data/incident_factory/live_agent_results.json")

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

# L2: fault-type keywords expected in LLM root_cause / error_signature (tests what LLM adds beyond ServiceDetector).
FAULT_L2_KEYWORDS: dict[str, tuple[str, ...]] = {
    "pg_pool_exhaustion": ("connection", "client", "pool", "slot"),
    "pg_lock_contention": ("lock", "timeout", "wait", "block", "transact"),
    "pg_latency_spike": ("timeout", "latency", "slow", "delay", "504"),
    "pg_dependency_down": ("refused", "unreachable", "down", "unavailable", "connect"),
    "pg_connection_reset": ("reset", "closed", "dropped", "disconnect", "eof", "lost"),
    "pg_schema_drift": ("column", "schema", "undefined", "note", "exist"),
    "redis_oom_maxmemory": ("oom", "memory", "maxmemory", "out of memory"),
    "redis_latency_spike": ("timeout", "latency", "slow", "delay", "504"),
    "redis_dependency_down": ("refused", "unreachable", "down", "unavailable", "connect"),
    "redis_connection_reset": ("reset", "closed", "dropped", "disconnect", "eof"),
    "nginx_502_upstream_down": ("upstream", "502", "504", "timeout", "unreachable", "down", "backend"),
    "nginx_504_gateway_timeout": ("504", "timeout", "slow", "upstream", "latency"),
    "nginx_413_payload_too_large": ("413", "large", "size", "payload", "body", "limit"),
    "dual_fault_pg_redis": ("504", "timeout", "latency", "slow", "upstream"),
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
    """Run live Agent v2 strictly on manifested unique scenarios; separate timeouts from abstentions."""
    raw = [json.loads(line) for line in EPISODES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen: set[str] = set()
    sample: list[dict] = []
    for ep in raw:
        if ep["fault_type"] in seen or not ep.get("fault_manifested", True):
            continue
        seen.add(ep["fault_type"])
        sample.append(ep)

    orchestrator = AgentOrchestrator()
    rows: list[dict] = []
    fault_total = 0
    classic_l1 = 0
    agent_l1 = 0
    l2_ok = 0
    l2_completed = 0
    l3_ok = 0
    l3_total = 0
    abstain_ok = 0
    abstain_completed = 0
    timeouts = 0
    latencies: list[float] = []

    print(f"Running live {settings.effective_llm_model} (mode={settings.agent_mode}) on {len(sample)} unique manifested scenarios...")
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
            rca_text = f"{report.error_signature} {report.root_cause}".lower()
            status = "ok"
        except Exception as exc:
            elapsed = round(time.perf_counter() - started, 1)
            pred_svc, route, relevant, rb_src, rca_text, status = "error", "ERROR", False, str(exc)[:60], "", "error"
            timeouts += 1

        latencies.append(elapsed)
        l2_hit: bool | None = None
        if ep["is_incident"]:
            fault_total += 1
            if classic_svc == gt_svc:
                classic_l1 += 1
            if status == "ok" and pred_svc == gt_svc:
                agent_l1 += 1
            if status == "ok":
                l2_completed += 1
                kws = FAULT_L2_KEYWORDS.get(ep["fault_type"], ())
                l2_hit = any(kw in rca_text for kw in kws)
                if l2_hit:
                    l2_ok += 1
            if hint is not None:
                l3_total += 1
                if status == "ok" and relevant and hint in rb_src:
                    l3_ok += 1
        # NEVER count timeouts/errors as correct abstentions!
        if hint is None and status == "ok":
            abstain_completed += 1
            if not relevant:
                abstain_ok += 1

        rows.append(
            {
                "episode_id": ep["episode_id"],
                "fault_type": ep["fault_type"],
                "gt_svc": gt_svc,
                "classic_svc": classic_svc,
                "agent_svc": pred_svc,
                "l2_hit": l2_hit,
                "route": route,
                "relevant": relevant,
                "runbook_source": rb_src,
                "latency_s": elapsed,
                "status": status,
            }
        )
        print(
            f"  [{ep['fault_type']:<27}] gt={gt_svc:<10} classic={classic_svc:<10} "
            f"agent={pred_svc:<10} l2={str(l2_hit):<5} rel={str(relevant):<5} {status:<5} {elapsed:>5.1f}s | {rb_src[:30]}"
        )

    OUT_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== HONEST SCENARIO-LEVEL RESULTS (NO LABEL LEAK, TIMEOUTS EXCLUDED FROM ABSTENTION) ===")
    print(f"Unique manifested scenarios: {len(sample)} ({fault_total} faults, {len(sample) - fault_total} non-incidents) | timeouts/errors: {timeouts}/{len(sample)}")
    for label, ok, tot in (
        ("L1 Classic ServiceDetector", classic_l1, fault_total),
        ("L1 Agent v2 (overall)", agent_l1, fault_total),
        ("L2 Fault-type (completed)", l2_ok, l2_completed),
        ("L3 Exact Runbook (overall)", l3_ok, l3_total),
        ("Abstention (COMPLETED only)", abstain_ok, abstain_completed),
    ):
        lo, hi = wilson_ci(ok, tot)
        print(f"  {label:<30}: {ok:>2}/{tot:<2} = {ok / max(1, tot):.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    print(f"  Mean latency                  : {sum(latencies) / max(1, len(latencies)):.1f}s (max={max(latencies):.1f}s)")


if __name__ == "__main__":
    main()
