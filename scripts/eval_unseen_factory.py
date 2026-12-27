"""One-shot held-out evaluation on the 8 frozen UNSEEN real Docker chaos scenarios (never tuned on)."""

import json
import time
from pathlib import Path

from scripts.eval_live_agent_factory import _norm_svc, wilson_ci
from src.agent.orchestrator import AgentOrchestrator
from src.agent.service_detector import detect_target_service
from src.agent.telemetry_localizer import localize_from_telemetry
from src.core.config import settings

UNSEEN_PATH = Path("data/incident_factory/unseen_episodes.jsonl")
OUT_PATH = Path("data/incident_factory/unseen_agent_results.json")


def main() -> None:
    """Evaluate Agent v2 + RED telemetry on 8 frozen unseen chaos episodes."""
    episodes = [json.loads(line) for line in UNSEEN_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    orchestrator = AgentOrchestrator()
    rows: list[dict] = []
    text_l1 = 0
    tel_l1 = 0
    agent_l1 = 0
    abstain_ok = 0
    completed = 0
    timeouts = 0
    latencies: list[float] = []

    print(f"Evaluating 8 frozen UNSEEN scenarios with {settings.effective_llm_model} (mode={settings.agent_mode})...")
    for ep in episodes:
        raw_log = str(ep["raw_log"])
        gt_svc = str(ep["root_service"])
        telemetry = ep.get("telemetry_delta")
        text_svc = _norm_svc(detect_target_service(raw_log) or "unknown")
        tel_loc = localize_from_telemetry(telemetry, fallback_service=text_svc if text_svc != "unknown" else None)
        tel_svc = _norm_svc(tel_loc.root_service or "unknown")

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
                "error", "ERROR", False, str(exc)[:60], "", "", "error"
            )
            timeouts += 1

        latencies.append(elapsed)
        if text_svc == gt_svc:
            text_l1 += 1
        if tel_svc == gt_svc:
            tel_l1 += 1
        if status == "ok":
            completed += 1
            if pred_svc == gt_svc:
                agent_l1 += 1
            if not relevant:
                abstain_ok += 1

        rows.append(
            {
                "episode_id": ep["episode_id"],
                "fault_type": ep["fault_type"],
                "gt_svc": gt_svc,
                "text_svc": text_svc,
                "telemetry_svc": tel_svc,
                "telemetry_reason": tel_loc.reason,
                "agent_svc": pred_svc,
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
            f"  [{ep['fault_type']:<30}] gt={gt_svc:<10} text={text_svc:<10} tel={tel_svc:<10} "
            f"agent={pred_svc:<10} rel={str(relevant):<5} {elapsed:>5.1f}s | {rb_src[:32]}"
        )

    OUT_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    total = len(episodes)
    print(f"\n=== FROZEN UNSEEN RESULTS (n={total}, timeouts={timeouts}/{total}) ===")
    for label, ok, tot in (
        ("L1 Text-only ServiceDetector", text_l1, total),
        ("L1 RED Telemetry Localizer", tel_l1, total),
        ("L1 Agent v2 (with telemetry)", agent_l1, completed),
        ("Abstention (completed only)", abstain_ok, completed),
    ):
        lo, hi = wilson_ci(ok, tot)
        print(f"  {label:<30}: {ok:>2}/{tot:<2} = {ok / max(1, tot):.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    print(f"  Mean latency                  : {sum(latencies) / max(1, len(latencies)):.1f}s (max={max(latencies):.1f}s)")


if __name__ == "__main__":
    main()
