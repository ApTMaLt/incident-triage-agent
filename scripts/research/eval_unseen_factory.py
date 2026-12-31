"""Held-out evaluation on 8 frozen unseen chaos scenarios with hidden-state L2-cause scoring."""

import json
import time
from pathlib import Path

from scripts.research.eval_live_agent_factory import _norm_svc, wilson_ci
from src.agent.orchestrator import AgentOrchestrator
from src.agent.service_detector import detect_target_service
from src.agent.telemetry_localizer import localize_from_telemetry
from src.core.config import settings

UNSEEN_PATH = Path("benchmarks/results/unseen_episodes.jsonl")
OUT_PATH = Path("benchmarks/results/unseen_agent_results.json")

# Hidden configuration/state markers absent from the raw exception text.
HIDDEN_CAUSE_MARKERS: dict[str, tuple[str, ...]] = {
    "pg_read_only_db": ("default_transaction_read_only=on", "default_transaction_read_only"),
    "pg_statement_timeout": ("statement_timeout=1ms", "statement_timeout = 1ms", "statement_timeout"),
    "redis_auth_required": ("requirepass_enabled=true", "requirepass enabled", "requirepass is set", "требуется пароль", "requirepass"),
    "redis_min_replicas_reject": ("min-replicas-to-write=1", "min-replicas-to-write", "minimum of 1 replica"),
    "app_frozen_pause": ("paused=true", "container is paused", "пауз", "приостановлен"),
}


def _has_marker(text: str, fault_type: str) -> bool:
    low = text.lower()
    if fault_type == "redis_auth_required" and "requirepass_enabled=false" in low:
        return False
    if fault_type == "app_frozen_pause" and "paused=false" in low:
        return False
    return any(marker.lower() in low for marker in HIDDEN_CAUSE_MARKERS.get(fault_type, ()))


def main() -> None:
    """Compare text-only L1, RED telemetry L1, probe-only L2-cause, and probe+LLM L2-cause."""
    episodes = [json.loads(line) for line in UNSEEN_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    orchestrator = AgentOrchestrator()
    rows: list[dict] = []
    text_l1 = 0
    tel_l1 = 0
    probe_cause_ok = 0
    llm_cause_ok = 0
    cause_total = 0
    abstain_ok = 0
    completed = 0
    timeouts = 0
    fast_jev_count = 0
    latencies: list[float] = []

    print(f"Evaluating {len(episodes)} frozen UNSEEN scenarios with {settings.effective_llm_model} (probes enabled)...")
    for ep in episodes:
        raw_log = str(ep["raw_log"])
        gt_svc = str(ep["root_service"])
        fault_type = str(ep["fault_type"])
        telemetry = ep.get("telemetry_delta")
        ro_probe = ep.get("readonly_probe") or {}
        probe_summary = str(ro_probe.get("summary") or "") if ro_probe.get("status") == "ok" else ""

        text_svc = _norm_svc(detect_target_service(raw_log) or "unknown")
        tel_loc = localize_from_telemetry(telemetry, fallback_service=text_svc if text_svc != "unknown" else None)
        tel_svc = _norm_svc(tel_loc.root_service or "unknown")

        started = time.perf_counter()
        try:
            report = orchestrator.analyze_incident(
                raw_log=raw_log,
                telemetry=telemetry,
                probe_facts=ro_probe,
            )
            elapsed = round(time.perf_counter() - started, 1)
            route = report.execution_route.value
            relevant = report.runbook_relevant
            rb_src = report.runbook_source
            err_sig = report.error_signature
            root_cause = report.root_cause
            status = "ok"
        except Exception as exc:
            elapsed = round(time.perf_counter() - started, 1)
            route, relevant, rb_src, err_sig, root_cause, status = (
                "ERROR", False, str(exc)[:60], "", "", "error"
            )
            timeouts += 1

        latencies.append(elapsed)
        if route == "FAST_JEV":
            fast_jev_count += 1
        if text_svc == gt_svc:
            text_l1 += 1
        if tel_svc == gt_svc:
            tel_l1 += 1

        probe_hit: bool | None = None
        llm_hit: bool | None = None
        if fault_type in HIDDEN_CAUSE_MARKERS:
            cause_total += 1
            probe_hit = _has_marker(probe_summary, fault_type)
            probe_cause_ok += int(probe_hit)
            if status == "ok":
                llm_hit = _has_marker(root_cause, fault_type)
                llm_cause_ok += int(llm_hit)

        if status == "ok":
            completed += 1
            if not relevant:
                abstain_ok += 1

        rows.append(
            {
                "episode_id": ep["episode_id"],
                "fault_type": fault_type,
                "gt_svc": gt_svc,
                "text_svc": text_svc,
                "telemetry_svc": tel_svc,
                "telemetry_reason": tel_loc.reason,
                "probe_status": ro_probe.get("status", "missing"),
                "probe_summary": probe_summary,
                "probe_l2_cause_hit": probe_hit,
                "llm_l2_cause_hit": llm_hit,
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
            f"  [{fault_type:<30}] gt={gt_svc:<10} tel={tel_svc:<10} "
            f"probe_c={str(probe_hit):<5} llm_c={str(llm_hit):<5} rel={str(relevant):<5} {elapsed:>5.1f}s | {route}"
        )

    OUT_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    total = len(episodes)
    print(f"\n=== FROZEN UNSEEN + READ-ONLY PROBES (n={total}, timeouts={timeouts}/{total}, FAST_JEV={fast_jev_count}/{total}) ===")
    for label, ok, tot in (
        ("L1 Text-only ServiceDetector", text_l1, total),
        ("L1 Deterministic RED Telemetry", tel_l1, total),
        ("L2-cause Probe-only baseline", probe_cause_ok, cause_total),
        ("L2-cause Probes + LLM synth", llm_cause_ok, cause_total),
        ("Abstention (all uncovered)", abstain_ok, completed),
    ):
        lo, hi = wilson_ci(ok, tot)
        print(f"  {label:<32}: {ok:>2}/{tot:<2} = {ok / max(1, tot):.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    print(f"  Mean latency                    : {sum(latencies) / max(1, len(latencies)):.1f}s (max={max(latencies):.1f}s)")


if __name__ == "__main__":
    main()
