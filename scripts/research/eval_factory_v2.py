"""Evaluate Stage 2 multi-service chaos dev suite and mixed frozen unseen_v2 suite."""

import json
import time
from pathlib import Path

from scripts.research.eval_live_agent_factory import _norm_svc, wilson_ci
from src.agent.orchestrator import AgentOrchestrator
from src.agent.service_detector import detect_target_service
from src.agent.telemetry_localizer import localize_from_telemetry
from src.core.config import settings

DEV_PATH = Path("benchmarks/results/factory_v2_episodes.jsonl")
UNSEEN_PATH = Path("benchmarks/results/unseen_v2_episodes.jsonl")
OUT_PATH = Path("benchmarks/results/factory_v2_eval_results.json")


def _eval_split(name: str, path: Path, orchestrator: AgentOrchestrator, run_llm: bool) -> dict:
    episodes = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    manifested = [ep for ep in episodes if ep.get("fault_manifested", True)]
    text_l1 = 0
    red_l1 = 0
    blast_ok = 0
    blast_total = 0
    pos_hit = 0
    pos_total = 0
    abstain_ok = 0
    abstain_total = 0
    fast_jev = 0
    rows: list[dict] = []

    print(f"\n=== {name} (manifested={len(manifested)}/{len(episodes)}, run_llm={run_llm}) ===")
    for ep in manifested:
        raw_log = str(ep["raw_log"])
        gt_svc = _norm_svc(str(ep["root_service"]))
        hint = ep.get("runbook_hint")
        expected_blast = list(ep.get("expected_blast_radius") or [])
        telemetry = ep.get("telemetry_delta") or {}

        t_svc = _norm_svc(detect_target_service(raw_log) or "unknown")
        loc = localize_from_telemetry(telemetry, fallback_service=t_svc if t_svc != "unknown" else None)
        red_svc = _norm_svc(loc.root_service or "unknown")

        if t_svc == gt_svc:
            text_l1 += 1
        if red_svc == gt_svc:
            red_l1 += 1
        if expected_blast:
            blast_total += 1
            if set(telemetry.get("affected_services") or []) == set(expected_blast):
                blast_ok += 1

        route = "DETERMINISTIC"
        rel: bool | None = None
        rb_src = ""
        elapsed = 0.0
        fix_cmds = 0
        if run_llm:
            started = time.perf_counter()
            report = orchestrator.analyze_incident(
                raw_log=raw_log,
                telemetry=telemetry,
                probe_facts=ep.get("readonly_probe"),
            )
            elapsed = round(time.perf_counter() - started, 1)
            route = report.execution_route.value
            rel = report.runbook_relevant
            rb_src = report.runbook_source
            fix_cmds = len(report.fix_commands)
            if route == "FAST_JEV":
                fast_jev += 1
            if hint:
                pos_total += 1
                if rel and hint in rb_src:
                    pos_hit += 1
            else:
                abstain_total += 1
                if not rel:
                    abstain_ok += 1

        rows.append(
            {
                "episode_id": ep["episode_id"],
                "fault_type": ep["fault_type"],
                "gt_svc": gt_svc,
                "text_svc": t_svc,
                "red_svc": red_svc,
                "red_reason": loc.reason,
                "expected_blast": expected_blast,
                "actual_blast": telemetry.get("affected_services") or [],
                "runbook_hint": hint,
                "relevant": rel,
                "runbook_source": rb_src,
                "fix_commands_count": fix_cmds,
                "route": route,
                "latency_s": elapsed,
            }
        )
        print(
            f"  [{ep['fault_type']:<30}] gt={gt_svc:<11} text={t_svc:<8} red={red_svc:<11} "
            f"({loc.reason:<22}) rel={str(rel):<5} cmds={fix_cmds}"
        )

    n = len(manifested)
    lo_t, hi_t = wilson_ci(text_l1, n)
    lo_r, hi_r = wilson_ci(red_l1, n)
    print(f"  L1 Text-only              : {text_l1}/{n} = {text_l1 / max(1, n):.3f} [{lo_t:.3f}, {hi_t:.3f}]")
    print(f"  L1 Multi-service RED      : {red_l1}/{n} = {red_l1 / max(1, n):.3f} [{lo_r:.3f}, {hi_r:.3f}]")
    if blast_total:
        print(f"  Blast radius exact match  : {blast_ok}/{blast_total}")
    if run_llm:
        print(f"  Positive L3 recall        : {pos_hit}/{pos_total}")
        print(f"  Uncovered abstention      : {abstain_ok}/{abstain_total}")
        print(f"  SRE-Jev FAST_PATH         : {fast_jev}/{n}")
    return {"split": name, "n": n, "rows": rows}


def main() -> None:
    """Run deterministic + LLM evaluation on Stage 2 dev and frozen mixed unseen_v2 splits."""
    orchestrator = AgentOrchestrator()
    print(f"Evaluating Stage 2 with model={settings.effective_llm_model} (mode={settings.agent_mode})")
    dev_res = _eval_split("Stage 2 Dev Hard Suite", DEV_PATH, orchestrator, run_llm=False)
    unseen_res = _eval_split("Frozen Mixed Unseen v2", UNSEEN_PATH, orchestrator, run_llm=True)
    OUT_PATH.write_text(json.dumps({"dev": dev_res, "unseen_v2": unseen_res}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
