"""Honest live Agent v2 evaluation: separates timeouts from abstentions, adds no-LLM L2 log-echo baseline."""

import argparse
import json
import math
import time
from pathlib import Path

from src.agent.orchestrator import AgentOrchestrator
from src.agent.service_detector import detect_target_service
from src.agent.telemetry_localizer import localize_from_telemetry
from src.agent.tools.log_parser import extract_high_signal_query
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

# Broad L2 keywords (kept only for transparency vs earlier report; vulnerable to raw-log echoing).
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

# Strict fault-class keywords (no generic "timeout"/"504"/"connection" for specific DB/proxy root causes).
FAULT_L2_STRICT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "pg_pool_exhaustion": ("too many clients", "pool", "max_connections", "connection slot", "пул", "лимит подключ", "слишком много клиент"),
    "pg_lock_contention": ("lock", "deadlock", "for update", "blocking", "блокировк", "транзакц"),
    "pg_latency_spike": ("upstream timed out", "latency", "slow", "delay", "задержк", "медленн", "превышен таймаут"),
    "pg_dependency_down": ("connection refused", "refused", "unreachable", "отклонено", "недоступн", "не запущен"),
    "pg_connection_reset": ("reset by peer", "closed the connection", "dropped", "сброс", "оборвал", "разорва", "неожиданно закрыл"),
    "pg_schema_drift": ("undefinedcolumn", "column", "does not exist", "schema", "колонк", "столбец", "схем"),
    "redis_oom_maxmemory": ("oom", "maxmemory", "out of memory", "не хватает памяти", "переполнен"),
    "redis_latency_spike": ("upstream timed out", "latency", "slow", "delay", "задержк", "медленн", "превышен таймаут"),
    "redis_dependency_down": ("connection refused", "refused", "unreachable", "отклонено", "недоступн", "не запущен"),
    "redis_connection_reset": ("reset by peer", "connection reset", "dropped", "сброс", "оборвал", "разорва"),
    "nginx_502_upstream_down": ("while connecting to upstream", "shutting down", "backend", "апстрим", "недоступен", "остановлен"),
    "nginx_504_gateway_timeout": ("upstream timed out", "reading response header", "gateway time-out", "gateway timeout", "шлюз"),
    "nginx_413_payload_too_large": ("too large", "client_max_body_size", "entity too large", "размер", "тело запроса", "превышает лимит"),
    "dual_fault_pg_redis": ("upstream timed out", "reading response header", "latency", "задержк", "медленн"),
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


def _match_keywords(text: str, fault_type: str, table: dict[str, tuple[str, ...]]) -> bool:
    low = text.lower()
    return any(kw in low for kw in table.get(fault_type, ()))


def _load_manifested_scenarios() -> list[dict]:
    raw = [json.loads(line) for line in EPISODES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen: set[str] = set()
    sample: list[dict] = []
    for ep in raw:
        if ep["fault_type"] in seen or not ep.get("fault_manifested", True):
            continue
        seen.add(ep["fault_type"])
        sample.append(ep)
    return sample


def main() -> None:
    """Run live Agent v2 (or --baseline-only) strictly on manifested unique scenarios."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-only", action="store_true", help="Score no-LLM log-echo baseline only")
    args = parser.parse_args()

    sample = _load_manifested_scenarios()
    if args.baseline_only:
        faults = [ep for ep in sample if ep["is_incident"]]
        b_broad = sum(_match_keywords(extract_high_signal_query(ep["raw_log"]), ep["fault_type"], FAULT_L2_KEYWORDS) for ep in faults)
        b_strict = sum(_match_keywords(extract_high_signal_query(ep["raw_log"]), ep["fault_type"], FAULT_L2_STRICT_KEYWORDS) for ep in faults)
        print(f"No-LLM log-echo baseline on {len(faults)} manifested unique faults:")
        print(f"  L2 Broad (extract_high_signal_query) : {b_broad}/{len(faults)} = {b_broad / max(1, len(faults)):.3f}")
        print(f"  L2 Strict (extract_high_signal_query): {b_strict}/{len(faults)} = {b_strict / max(1, len(faults)):.3f}")
        return

    orchestrator = AgentOrchestrator()
    rows: list[dict] = []
    fault_total = 0
    classic_l1 = 0
    telemetry_l1 = 0
    agent_l1 = 0
    base_broad_ok = 0
    base_strict_ok = 0
    l2_broad_ok = 0
    l2_rc_broad_ok = 0
    l2_strict_ok = 0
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
        telemetry = ep.get("telemetry_delta")
        tel_loc = localize_from_telemetry(telemetry, fallback_service=classic_svc if classic_svc != "unknown" else None)
        tel_svc = _norm_svc(tel_loc.root_service or "unknown")
        echo_text = extract_high_signal_query(raw_log)

        started = time.perf_counter()
        try:
            report = orchestrator.analyze_incident(raw_log=raw_log, telemetry=telemetry)
            elapsed = round(time.perf_counter() - started, 1)
            pred_svc = _norm_svc(report.service_name)
            route = report.execution_route.value
            relevant = report.runbook_relevant
            rb_src = report.runbook_source
            err_sig = report.error_signature
            root_cause = report.root_cause
            status = "ok"
        except Exception as exc:
            elapsed = round(time.perf_counter() - started, 1)
            pred_svc, route, relevant, rb_src, err_sig, root_cause, status = (
                "error",
                "ERROR",
                False,
                str(exc)[:60],
                "",
                "",
                "error",
            )
            timeouts += 1

        latencies.append(elapsed)
        b_broad: bool | None = None
        b_strict: bool | None = None
        l2_broad: bool | None = None
        l2_rc_broad: bool | None = None
        l2_strict: bool | None = None
        if ep["is_incident"]:
            fault_total += 1
            b_broad = _match_keywords(echo_text, ep["fault_type"], FAULT_L2_KEYWORDS)
            b_strict = _match_keywords(echo_text, ep["fault_type"], FAULT_L2_STRICT_KEYWORDS)
            base_broad_ok += int(b_broad)
            base_strict_ok += int(b_strict)
            if classic_svc == gt_svc:
                classic_l1 += 1
            if tel_svc == gt_svc:
                telemetry_l1 += 1
            if status == "ok" and pred_svc == gt_svc:
                agent_l1 += 1
            if status == "ok":
                l2_completed += 1
                l2_broad = _match_keywords(f"{err_sig} {root_cause}", ep["fault_type"], FAULT_L2_KEYWORDS)
                l2_rc_broad = _match_keywords(root_cause, ep["fault_type"], FAULT_L2_KEYWORDS)
                l2_strict = _match_keywords(root_cause, ep["fault_type"], FAULT_L2_STRICT_KEYWORDS)
                l2_broad_ok += int(l2_broad)
                l2_rc_broad_ok += int(l2_rc_broad)
                l2_strict_ok += int(l2_strict)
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
                "telemetry_svc": tel_svc,
                "telemetry_reason": tel_loc.reason,
                "agent_svc": pred_svc,
                "baseline_l2_broad": b_broad,
                "baseline_l2_strict": b_strict,
                "l2_hit": l2_broad,
                "l2_root_cause_hit": l2_rc_broad,
                "l2_strict_hit": l2_strict,
                "route": route,
                "relevant": relevant,
                "runbook_source": rb_src,
                "error_signature": err_sig,
                "root_cause": root_cause,
                "latency_s": elapsed,
                "status": status,
            }
        )
        print(
            f"  [{ep['fault_type']:<27}] gt={gt_svc:<10} agent={pred_svc:<10} "
            f"base_s={str(b_strict):<5} rc_s={str(l2_strict):<5} rel={str(relevant):<5} {status:<5} {elapsed:>5.1f}s | {route}"
        )

    OUT_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== HONEST SCENARIO-LEVEL RESULTS (NO LABEL LEAK, LOG-ECHO BASELINE, TIMEOUTS EXCLUDED) ===")
    print(f"Unique manifested scenarios: {len(sample)} ({fault_total} faults, {len(sample) - fault_total} non-incidents) | timeouts/errors: {timeouts}/{len(sample)}")
    for label, ok, tot in (
        ("L1 Text-only ServiceDetector", classic_l1, fault_total),
        ("L1 RED Telemetry Localizer", telemetry_l1, fault_total),
        ("L1 Agent v2 (with telemetry)", agent_l1, fault_total),
        ("L2 Log-echo Baseline (broad)", base_broad_ok, fault_total),
        ("L2 Agent broad (sig+rc)", l2_broad_ok, l2_completed),
        ("L2 Agent broad (rc only)", l2_rc_broad_ok, l2_completed),
        ("L2 Log-echo Baseline (strict)", base_strict_ok, fault_total),
        ("L2 Agent strict (rc only)", l2_strict_ok, l2_completed),
        ("L3 Exact Runbook (overall)", l3_ok, l3_total),
        ("Abstention (COMPLETED only)", abstain_ok, abstain_completed),
    ):
        lo, hi = wilson_ci(ok, tot)
        print(f"  {label:<30}: {ok:>2}/{tot:<2} = {ok / max(1, tot):.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    print(f"  Mean latency                  : {sum(latencies) / max(1, len(latencies)):.1f}s (max={max(latencies):.1f}s)")


if __name__ == "__main__":
    main()
