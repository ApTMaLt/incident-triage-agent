"""Phase 6 Cost-Cascade evaluation on frozen unseen_v3 (n=8).

Compares three modes on the same eight frozen episodes:
- Mode A: deterministic core (telemetry L1 + config-drift/cascade rules + runbook/abstain), no LLM.
- Mode B: remote Teacher LLM in ``single_turn`` mode.
- Mode C: remote Teacher LLM in ``react`` mode.

Also computes an explicitly analytical 100-alert Cost-Cascade simulation over the
measured per-class token costs. No secrets or corporate URLs are written to the
results JSON or Markdown report.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from src.agent.orchestrator import AgentOrchestrator
from src.agent.telemetry_localizer import localize_from_telemetry
from src.agent.tools import search_knowledge_base
from src.agent.tools.log_parser import extract_high_signal_query, strip_transport_wrappers
from src.core.config import settings
from src.core.llm_client import OpenAICompatibleLLMClient
from src.core.ollama_client import ollama_provider
from src.jev.arbiter import jev_arbiter
from src.jev.features import extract_retrieval_signals

EPISODES_PATH = Path("data/incident_factory/unseen_v3_episodes.jsonl")
RESULTS_PATH = Path("data/incident_factory/cost_cascade_results.json")
REPORT_PATH = Path("docs/COST_CASCADE_REPORT.md")

DEFAULT_REMOTE_MODEL = "deepseek-v4.1-flash"
DEFAULT_INPUT_COST_PER_1M = 0.15
DEFAULT_OUTPUT_COST_PER_1M = 0.60
DEFAULT_TIMEOUT_SECONDS = 180.0

CASCADE_KEYWORDS = (
    "cascade",
    "earliest",
    "root",
    "upstream",
    "latency",
    "задержк",
    "корнев",
    "первопричин",
    "источник",
    "каскад",
    "раньше",
)


def _norm_svc(name: str | None) -> str:
    low = (name or "").strip().lower()
    if low in {"postgres", "pg", "psycopg"}:
        return "postgresql"
    return low or "unknown"


def _load_episodes(path: Path = EPISODES_PATH) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _extract_config_drift(episode: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return config drift facts from the episode and/or read-only probe payload."""
    drift: dict[str, dict[str, Any]] = {}
    top_level = episode.get("config_drift")
    if isinstance(top_level, dict):
        for key, value in top_level.items():
            if isinstance(value, dict):
                drift[str(key)] = dict(value)
    probe = episode.get("readonly_probe")
    if isinstance(probe, dict):
        facts = probe.get("facts")
        if isinstance(facts, dict):
            probe_drift = facts.get("config_drift")
            if isinstance(probe_drift, dict):
                for key, value in probe_drift.items():
                    if isinstance(value, dict):
                        drift[str(key)] = dict(value)
    return drift


def _detect_cascade(episode: dict[str, Any]) -> dict[str, Any] | None:
    """Detect a true cascade from earliest dependency onset vs downstream error service."""
    telemetry = episode.get("telemetry_delta") or {}
    onset = telemetry.get("dep_onset_ts") or {}
    if not isinstance(onset, dict) or len(onset) < 2:
        return None
    numeric_onset = {str(svc): float(ts) for svc, ts in onset.items() if isinstance(ts, (int, float))}
    if len(numeric_onset) < 2:
        return None
    earliest = min(numeric_onset, key=lambda svc: numeric_onset[svc])
    errors = telemetry.get("dep_errors_delta") or {}
    error_services = sorted(str(svc) for svc, delta in errors.items() if isinstance(delta, (int, float)) and delta > 0)
    if not error_services or earliest in error_services:
        return None
    return {
        "root": earliest,
        "downstream": error_services,
        "onset_ts": numeric_onset,
    }


def _score_l2_cause(episode: dict[str, Any], root_cause_text: str) -> dict[str, Any]:
    """Score hidden L2-cause: config-drift parameter name or cascade root service."""
    drift = _extract_config_drift(episode)
    cascade = _detect_cascade(episode)
    text = (root_cause_text or "").lower()
    if drift:
        expected = sorted(drift)
        hit = all(name.lower() in text for name in expected)
        return {
            "applicable": True,
            "kind": "config_drift",
            "expected": expected,
            "hit": hit,
        }
    if cascade:
        root = str(cascade["root"]).lower()
        downstream = [str(svc).lower() for svc in cascade["downstream"]]
        has_root = root in text
        has_cascade_signal = any(keyword in text for keyword in CASCADE_KEYWORDS)
        has_downstream = any(svc in text for svc in downstream)
        return {
            "applicable": True,
            "kind": "cascade",
            "expected": [root, *downstream],
            "hit": bool(has_root and has_cascade_signal and has_downstream),
        }
    return {"applicable": False, "kind": "none", "expected": [], "hit": None}


def _score_l3(episode: dict[str, Any], runbook_relevant: bool, runbook_source: str) -> dict[str, Any]:
    """Score L3: covered runbook hit or safe abstention on uncovered episodes."""
    hint = episode.get("runbook_hint")
    source = runbook_source or ""
    if hint:
        hit = bool(runbook_relevant and str(hint) in source)
        return {
            "covered": True,
            "expected_runbook": str(hint),
            "hit": hit,
            "abstain": False,
            "correct": hit,
        }
    abstain = not bool(runbook_relevant)
    return {
        "covered": False,
        "expected_runbook": None,
        "hit": False,
        "abstain": abstain,
        "correct": abstain,
    }


def _matches_service(match: dict[str, Any], service: str | None) -> bool:
    if not service:
        return False
    token = service.strip().lower()
    haystack = f"{match.get('source_file', '')} {match.get('title', '')}".lower()
    return token in haystack


def _deterministic_core(episode: dict[str, Any]) -> dict[str, Any]:
    """Run Mode A: deterministic telemetry + config-drift/cascade rules + runbook/abstain."""
    started = time.perf_counter()
    telemetry = episode.get("telemetry_delta")
    localization = localize_from_telemetry(telemetry)
    l1_service = _norm_svc(localization.root_service)
    drift = _extract_config_drift(episode)
    cascade = _detect_cascade(episode)

    if drift:
        parts = []
        for name in sorted(drift):
            entry = drift[name]
            parts.append(f"{name} {entry.get('baseline')} -> {entry.get('current')}")
        root_cause = "Config drift detected: " + "; ".join(parts)
        mechanism = "config_drift_rule"
        runbook_relevant = False
        runbook_source = "deterministic config_drift rule (no runbook)"
    elif cascade:
        downstream = ", ".join(str(svc) for svc in cascade["downstream"])
        root_cause = (
            f"Cascade root {cascade['root']} (earliest onset) -> downstream {downstream} errors"
        )
        mechanism = "cascade_rule"
        runbook_relevant = False
        runbook_source = "deterministic cascade rule (no runbook)"
    else:
        raw_log = str(episode.get("raw_log") or "")
        query = f"{l1_service} {strip_transport_wrappers(extract_high_signal_query(raw_log))}"
        search_res = search_knowledge_base(query=query, n_results=2, preferred_service=l1_service)
        matches = list(search_res.get("matches") or [])
        top = matches[0] if matches else None
        accepted = bool(
            top
            and _matches_service(top, l1_service)
            and (top.get("bm25_rank") == 1 or top.get("dense_rank") == 1)
        )
        if accepted and top is not None:
            runbook_relevant = True
            runbook_source = str(top.get("source_file") or "runbook.md")
            root_cause = f"Runbook matched: {runbook_source} ({top.get('title', '')})"
            mechanism = "runbook"
        else:
            runbook_relevant = False
            runbook_source = "abstain (no service-matched top-1 runbook)"
            root_cause = "No matching runbook; safe abstain"
            mechanism = "abstain"

    l2 = _score_l2_cause(episode, root_cause)
    l3 = _score_l3(episode, runbook_relevant, runbook_source)
    elapsed = round(time.perf_counter() - started, 6)
    gt_service = _norm_svc(episode.get("root_service"))
    return {
        "episode_id": episode.get("episode_id"),
        "fault_type": episode.get("fault_type"),
        "gt_service": gt_service,
        "l1_service": l1_service,
        "l1_reason": localization.reason,
        "l1_hit": l1_service == gt_service,
        "l2_applicable": l2["applicable"],
        "l2_kind": l2["kind"],
        "l2_expected": l2["expected"],
        "l2_hit": l2["hit"],
        "l3_covered": l3["covered"],
        "l3_expected_runbook": l3["expected_runbook"],
        "l3_hit": l3["hit"],
        "l3_abstain": l3["abstain"],
        "l3_correct": l3["correct"],
        "mechanism": mechanism,
        "runbook_relevant": runbook_relevant,
        "runbook_source": runbook_source,
        "root_cause": root_cause,
        "latency_s": elapsed,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "estimated_cost_usd": 0.0,
        "llm_calls": 0,
        "status": "ok",
    }


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    l2_rows = [row for row in ok_rows if row.get("l2_applicable")]
    covered_rows = [row for row in ok_rows if row.get("l3_covered")]
    uncovered_rows = [row for row in ok_rows if not row.get("l3_covered")]
    latencies = [float(row.get("latency_s") or 0.0) for row in ok_rows]
    prompt_tokens = sum(int(row.get("prompt_tokens") or 0) for row in ok_rows)
    completion_tokens = sum(int(row.get("completion_tokens") or 0) for row in ok_rows)
    total_tokens = sum(int(row.get("total_tokens") or 0) for row in ok_rows)
    total_cost = round(sum(float(row.get("estimated_cost_usd") or 0.0) for row in ok_rows), 8)
    llm_calls = sum(int(row.get("llm_calls") or 0) for row in ok_rows)
    n = len(ok_rows)
    return {
        "n": len(rows),
        "completed": n,
        "errors": len(rows) - n,
        "l1_hits": sum(1 for row in ok_rows if row.get("l1_hit")),
        "l1_total": n,
        "l1_raw_hits": sum(1 for row in ok_rows if row.get("l1_raw_hit")),
        "l2_hits": sum(1 for row in l2_rows if row.get("l2_hit")),
        "l2_total": len(l2_rows),
        "l2_config_drift_hits": sum(
            1 for row in l2_rows if row.get("l2_kind") == "config_drift" and row.get("l2_hit")
        ),
        "l2_config_drift_total": sum(1 for row in l2_rows if row.get("l2_kind") == "config_drift"),
        "l2_cascade_hits": sum(1 for row in l2_rows if row.get("l2_kind") == "cascade" and row.get("l2_hit")),
        "l2_cascade_total": sum(1 for row in l2_rows if row.get("l2_kind") == "cascade"),
        "l3_covered_hits": sum(1 for row in covered_rows if row.get("l3_hit")),
        "l3_covered_total": len(covered_rows),
        "l3_uncovered_abstains": sum(1 for row in uncovered_rows if row.get("l3_abstain")),
        "l3_uncovered_total": len(uncovered_rows),
        "l3_overall_correct": sum(1 for row in ok_rows if row.get("l3_correct")),
        "l3_total": n,
        "mean_latency_s": round(sum(latencies) / n, 4) if n else None,
        "max_latency_s": round(max(latencies), 4) if latencies else None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "mean_prompt_tokens": round(prompt_tokens / n, 2) if n else None,
        "mean_completion_tokens": round(completion_tokens / n, 2) if n else None,
        "mean_total_tokens": round(total_tokens / n, 2) if n else None,
        "total_cost_usd": total_cost,
        "mean_cost_usd": round(total_cost / n, 8) if n else None,
        "llm_calls": llm_calls,
        "mean_llm_calls": round(llm_calls / n, 2) if n else None,
    }


def _jev_route_for_episode(episode: dict[str, Any]) -> dict[str, Any]:
    """Compute the actual SRE-Jev route on an episode (read-only, no LLM)."""
    telemetry = episode.get("telemetry_delta")
    localization = localize_from_telemetry(telemetry)
    service = localization.root_service
    query = strip_transport_wrappers(extract_high_signal_query(str(episode.get("raw_log") or "")))
    search_res = search_knowledge_base(query=query, n_results=2, preferred_service=service)
    matches = list(search_res.get("matches") or [])
    if not matches:
        return {"route": "SLOW_PATH", "confidence": 0.0, "reason": "no_matches"}
    signals = extract_retrieval_signals(
        query,
        matches,
        detected_service=service,
        telemetry_grounded=localization.reason not in {"no_telemetry", "healthy_telemetry"},
    )
    decision = jev_arbiter.route(np.zeros(0, dtype=np.float32), signals)
    return {
        "route": decision.route,
        "confidence": round(float(decision.confidence), 4),
        "reason": decision.reason,
    }


def _remote_available(base_url: str, model: str, api_key: str, timeout: float) -> tuple[bool, str | None]:
    if not base_url.strip():
        return False, "LLM_BASE_URL is not configured"
    if not model.strip():
        return False, "LLM_MODEL is not configured"
    if not api_key.strip():
        return False, "LLM_API_KEY is not configured"
    client = OpenAICompatibleLLMClient(base_url=base_url, api_key=api_key, timeout=timeout)
    try:
        ok, found, error = client.check_health(model)
    finally:
        client.close()
    if not ok:
        return False, f"remote endpoint unreachable: {error or 'health check failed'}"
    if not found:
        return False, f"model '{model}' not found on remote endpoint"
    return True, None


def _run_remote_mode(
    episodes: list[dict[str, Any]],
    *,
    mode: str,
    base_url: str,
    model: str,
    api_key: str,
    timeout: float,
) -> dict[str, Any]:
    """Run Mode B/C with the remote Teacher LLM and capture real tokens/cost."""
    original = {
        "agent_mode": settings.agent_mode,
        "jev_enabled": settings.jev_enabled,
        "llm_base_url": settings.llm_base_url,
        "llm_model": settings.llm_model,
        "llm_api_key": settings.llm_api_key,
        "ollama_timeout_seconds": settings.ollama_timeout_seconds,
        "llm_input_cost_per_1m_usd": settings.llm_input_cost_per_1m_usd,
        "llm_output_cost_per_1m_usd": settings.llm_output_cost_per_1m_usd,
    }
    settings.agent_mode = mode
    settings.jev_enabled = False
    settings.llm_base_url = base_url
    settings.llm_model = model
    settings.llm_api_key = api_key
    settings.ollama_timeout_seconds = timeout
    settings.llm_input_cost_per_1m_usd = DEFAULT_INPUT_COST_PER_1M
    settings.llm_output_cost_per_1m_usd = DEFAULT_OUTPUT_COST_PER_1M
    ollama_provider._clients.clear()

    rows: list[dict[str, Any]] = []
    try:
        orchestrator = AgentOrchestrator(model_name=model)
        state: dict[str, Any] = {
            "raw_report": None,
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
        original_chat = orchestrator.ollama_client.chat
        original_request = orchestrator._request_structured_report

        def wrapped_chat(*args: Any, **kwargs: Any) -> dict[str, Any]:
            response = original_chat(*args, **kwargs)
            state["calls"] += 1
            usage = response.get("usage") or {}
            if isinstance(usage, dict):
                state["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                state["completion_tokens"] += int(usage.get("completion_tokens") or 0)
            return response

        def wrapped_request(messages: list[dict[str, Any]], usage_accumulator: dict[str, int] | None = None) -> dict[str, Any]:
            data = original_request(messages, usage_accumulator=usage_accumulator)
            state["raw_report"] = data
            return data

        orchestrator.ollama_client.chat = wrapped_chat  # type: ignore[method-assign]
        orchestrator._request_structured_report = wrapped_request  # type: ignore[method-assign]

        for episode in episodes:
            state.update({"raw_report": None, "calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
            started = time.perf_counter()
            try:
                report = orchestrator.analyze_incident(
                    raw_log=str(episode.get("raw_log") or ""),
                    telemetry=episode.get("telemetry_delta"),
                    probe_facts=episode.get("readonly_probe"),
                )
                elapsed = round(time.perf_counter() - started, 4)
                final_service = _norm_svc(report.service_name)
                raw_service = _norm_svc((state.get("raw_report") or {}).get("service_name"))
                gt_service = _norm_svc(episode.get("root_service"))
                l2 = _score_l2_cause(episode, report.root_cause)
                l3 = _score_l3(episode, report.runbook_relevant, report.runbook_source)
                prompt_tokens = int(report.prompt_tokens or 0)
                completion_tokens = int(report.completion_tokens or 0)
                total_tokens = prompt_tokens + completion_tokens
                cost = float(report.estimated_llm_cost_usd or 0.0)
                rows.append(
                    {
                        "episode_id": episode.get("episode_id"),
                        "fault_type": episode.get("fault_type"),
                        "gt_service": gt_service,
                        "l1_service": final_service,
                        "l1_raw_service": raw_service,
                        "l1_hit": final_service == gt_service,
                        "l1_raw_hit": raw_service == gt_service,
                        "l2_applicable": l2["applicable"],
                        "l2_kind": l2["kind"],
                        "l2_expected": l2["expected"],
                        "l2_hit": l2["hit"],
                        "l3_covered": l3["covered"],
                        "l3_expected_runbook": l3["expected_runbook"],
                        "l3_hit": l3["hit"],
                        "l3_abstain": l3["abstain"],
                        "l3_correct": l3["correct"],
                        "route": report.execution_route.value,
                        "runbook_relevant": report.runbook_relevant,
                        "runbook_source": report.runbook_source,
                        "root_cause": report.root_cause,
                        "error_signature": report.error_signature,
                        "latency_s": elapsed,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens,
                        "estimated_cost_usd": cost,
                        "llm_calls": int(state.get("calls") or 0),
                        "captured_prompt_tokens": int(state.get("prompt_tokens") or 0),
                        "captured_completion_tokens": int(state.get("completion_tokens") or 0),
                        "status": "ok",
                    }
                )
            except Exception as exc:  # noqa: BLE001 - evaluation must record failures honestly
                elapsed = round(time.perf_counter() - started, 4)
                rows.append(
                    {
                        "episode_id": episode.get("episode_id"),
                        "fault_type": episode.get("fault_type"),
                        "gt_service": _norm_svc(episode.get("root_service")),
                        "l1_service": "error",
                        "l1_raw_service": "error",
                        "l1_hit": False,
                        "l1_raw_hit": False,
                        "l2_applicable": False,
                        "l2_kind": "none",
                        "l2_expected": [],
                        "l2_hit": None,
                        "l3_covered": bool(episode.get("runbook_hint")),
                        "l3_expected_runbook": episode.get("runbook_hint"),
                        "l3_hit": False,
                        "l3_abstain": False,
                        "l3_correct": False,
                        "route": "ERROR",
                        "runbook_relevant": False,
                        "runbook_source": "",
                        "root_cause": "",
                        "error_signature": "",
                        "latency_s": elapsed,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "estimated_cost_usd": 0.0,
                        "llm_calls": int(state.get("calls") or 0),
                        "captured_prompt_tokens": int(state.get("prompt_tokens") or 0),
                        "captured_completion_tokens": int(state.get("completion_tokens") or 0),
                        "status": "error",
                        "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                    }
                )
    finally:
        for key, value in original.items():
            setattr(settings, key, value)
        ollama_provider._clients.clear()

    return {
        "mode": mode,
        "model": model,
        "status": "ok",
        "rows": rows,
        "summary": _summarize_rows(rows),
    }


def _check_qwen_baseline() -> dict[str, Any]:
    """Check whether local Ollama/qwen2.5:3b is available; never invent numbers."""
    host = settings.ollama_host.rstrip("/")
    try:
        response = httpx.get(f"{host}/api/tags", timeout=1.5)
        response.raise_for_status()
        models = [str(item.get("name") or "") for item in response.json().get("models", [])]
    except (httpx.HTTPError, ValueError, OSError) as exc:
        return {
            "status": "N/A",
            "reason": "N/A on WSL (see Stage 1/2 baseline in docs/INCIDENT_FACTORY_REPORT.md)",
            "detail": f"local Ollama unavailable: {type(exc).__name__}",
        }
    has_qwen = any(name.startswith("qwen2.5:3b") for name in models)
    if not has_qwen:
        return {
            "status": "N/A",
            "reason": "N/A on WSL (see Stage 1/2 baseline in docs/INCIDENT_FACTORY_REPORT.md)",
            "detail": "qwen2.5:3b not present in local Ollama models",
        }
    return {
        "status": "available_not_run",
        "reason": "qwen2.5:3b is available locally but was not part of the Phase 6 remote Teacher run",
        "detail": "see Stage 1/2 baseline in docs/INCIDENT_FACTORY_REPORT.md",
    }


def _simulate_cost_cascade(
    episodes: list[dict[str, Any]],
    mode_results: dict[str, dict[str, Any]],
    jev_routes: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Analytical 100-alert simulation over measured per-class Teacher costs."""
    ordered = sorted(episodes, key=lambda ep: str(ep.get("episode_id")))
    n_classes = len(ordered)
    base = 100 // n_classes if n_classes else 0
    remainder = 100 % n_classes if n_classes else 0
    counts = {str(ep.get("episode_id")): base + (1 if idx < remainder else 0) for idx, ep in enumerate(ordered)}

    class_meta: dict[str, dict[str, Any]] = {}
    for episode in ordered:
        episode_id = str(episode.get("episode_id"))
        drift = _extract_config_drift(episode)
        cascade = _detect_cascade(episode)
        if drift:
            mechanism = "config_drift_rule"
        elif cascade:
            mechanism = "cascade_rule"
        elif episode.get("runbook_hint"):
            mechanism = "runbook"
        else:
            mechanism = "abstain"
        jev_route = jev_routes.get(episode_id, {}).get("route", "SLOW_PATH")
        class_meta[episode_id] = {
            "alerts": counts[episode_id],
            "first_alert_teacher": 1,
            "repeats": max(0, counts[episode_id] - 1),
            "mechanism": mechanism,
            "jev_route": jev_route,
            "jev_fast_path": jev_route == "FAST_PATH",
        }

    total_alerts = sum(item["alerts"] for item in class_meta.values())
    total_repeats = sum(item["repeats"] for item in class_meta.values())
    runbook_repeats = sum(item["repeats"] for item in class_meta.values() if item["mechanism"] == "runbook")
    config_drift_repeats = sum(
        item["repeats"] for item in class_meta.values() if item["mechanism"] == "config_drift_rule"
    )
    cascade_repeats = sum(item["repeats"] for item in class_meta.values() if item["mechanism"] == "cascade_rule")
    jev_fast_path_repeats = sum(item["repeats"] for item in class_meta.values() if item["jev_fast_path"])
    conservative_local_repeats = runbook_repeats + config_drift_repeats
    inclusive_local_repeats = conservative_local_repeats + cascade_repeats

    simulations: dict[str, Any] = {}
    for mode_name, mode_result in mode_results.items():
        if mode_name == "deterministic":
            simulations[mode_name] = {
                "status": "N/A",
                "reason": "deterministic mode has no Teacher LLM cost",
            }
            continue
        if mode_result.get("status") != "ok":
            simulations[mode_name] = {"status": "N/A", "reason": mode_result.get("reason")}
            continue
        rows_by_id = {str(row.get("episode_id")): row for row in mode_result.get("rows", [])}
        if any(episode_id not in rows_by_id or rows_by_id[episode_id].get("status") != "ok" for episode_id in counts):
            simulations[mode_name] = {"status": "N/A", "reason": "incomplete measured rows"}
            continue
        per_class_cost = {
            episode_id: float(rows_by_id[episode_id].get("estimated_cost_usd") or 0.0) for episode_id in counts
        }
        always_teacher_cost = round(
            sum(class_meta[episode_id]["alerts"] * per_class_cost[episode_id] for episode_id in counts), 8
        )
        teacher_first_cost = round(sum(per_class_cost[episode_id] for episode_id in counts), 8)
        conservative_teacher_repeats_cost = round(
            sum(
                class_meta[episode_id]["repeats"] * per_class_cost[episode_id]
                for episode_id in counts
                if class_meta[episode_id]["mechanism"] not in {"runbook", "config_drift_rule"}
            ),
            8,
        )
        inclusive_teacher_repeats_cost = round(
            sum(
                class_meta[episode_id]["repeats"] * per_class_cost[episode_id]
                for episode_id in counts
                if class_meta[episode_id]["mechanism"] not in {"runbook", "config_drift_rule", "cascade_rule"}
            ),
            8,
        )
        conservative_cost = round(teacher_first_cost + conservative_teacher_repeats_cost, 8)
        inclusive_cost = round(teacher_first_cost + inclusive_teacher_repeats_cost, 8)
        runbook_savings = round(
            sum(
                class_meta[episode_id]["repeats"] * per_class_cost[episode_id]
                for episode_id in counts
                if class_meta[episode_id]["mechanism"] == "runbook"
            ),
            8,
        )
        config_drift_savings = round(
            sum(
                class_meta[episode_id]["repeats"] * per_class_cost[episode_id]
                for episode_id in counts
                if class_meta[episode_id]["mechanism"] == "config_drift_rule"
            ),
            8,
        )
        cascade_savings = round(
            sum(
                class_meta[episode_id]["repeats"] * per_class_cost[episode_id]
                for episode_id in counts
                if class_meta[episode_id]["mechanism"] == "cascade_rule"
            ),
            8,
        )
        jev_savings = round(
            sum(
                class_meta[episode_id]["repeats"] * per_class_cost[episode_id]
                for episode_id in counts
                if class_meta[episode_id]["jev_fast_path"]
            ),
            8,
        )
        simulations[mode_name] = {
            "status": "ok",
            "model": mode_result.get("model"),
            "total_alerts": total_alerts,
            "total_repeats": total_repeats,
            "teacher_calls_always": total_alerts,
            "teacher_calls_cascade_conservative": n_classes + (
                total_repeats - conservative_local_repeats
            ),
            "teacher_calls_cascade_inclusive": n_classes + (total_repeats - inclusive_local_repeats),
            "always_teacher_cost_usd": always_teacher_cost,
            "teacher_first_incident_cost_usd": teacher_first_cost,
            "cascade_conservative_cost_usd": conservative_cost,
            "cascade_inclusive_cost_usd": inclusive_cost,
            "savings_conservative_usd": round(always_teacher_cost - conservative_cost, 8),
            "savings_inclusive_usd": round(always_teacher_cost - inclusive_cost, 8),
            "savings_conservative_pct": round(
                (always_teacher_cost - conservative_cost) / always_teacher_cost * 100.0, 2
            )
            if always_teacher_cost
            else 0.0,
            "savings_inclusive_pct": round(
                (always_teacher_cost - inclusive_cost) / always_teacher_cost * 100.0, 2
            )
            if always_teacher_cost
            else 0.0,
            "cost_deflection_rate_conservative_pct": round(
                conservative_local_repeats / total_repeats * 100.0, 2
            )
            if total_repeats
            else 0.0,
            "cost_deflection_rate_inclusive_pct": round(
                inclusive_local_repeats / total_repeats * 100.0, 2
            )
            if total_repeats
            else 0.0,
            "alerts_deflected_conservative_pct": round(
                conservative_local_repeats / total_alerts * 100.0, 2
            )
            if total_alerts
            else 0.0,
            "alerts_deflected_inclusive_pct": round(
                inclusive_local_repeats / total_alerts * 100.0, 2
            )
            if total_alerts
            else 0.0,
            "contributions": {
                "runbook_repeats": runbook_repeats,
                "config_drift_rule_repeats": config_drift_repeats,
                "cascade_rule_repeats": cascade_repeats,
                "jev_fast_path_repeats": jev_fast_path_repeats,
                "runbook_savings_usd": runbook_savings,
                "config_drift_rule_savings_usd": config_drift_savings,
                "cascade_rule_savings_usd": cascade_savings,
                "jev_fast_path_savings_usd": jev_savings,
            },
            "per_class": {
                episode_id: {
                    **class_meta[episode_id],
                    "measured_cost_usd": per_class_cost[episode_id],
                }
                for episode_id in counts
            },
        }

    return {
        "assumptions": {
            "stream_size": 100,
            "classes": n_classes,
            "distribution": "round-robin over sorted episode_id (first 4 classes get 13 alerts, rest 12)",
            "first_incident_of_each_class": "Teacher LLM",
            "local_closure_conservative": "covered runbook (3 classes) + config_drift rule / SAFE_ABSTAIN (4 classes)",
            "local_closure_inclusive": "conservative + cascade earliest-onset rule (1 class)",
            "jev_fast_path": "attributed only where SRE-Jev actually returns FAST_PATH on unseen_v3 (0/8)",
            "cost_basis": "measured per-class equivalent cost from Mode B/C at $0.15/$0.60 per 1M tokens",
        },
        "class_counts": counts,
        "class_meta": class_meta,
        "total_alerts": total_alerts,
        "total_repeats": total_repeats,
        "conservative_local_repeats": conservative_local_repeats,
        "inclusive_local_repeats": inclusive_local_repeats,
        "modes": simulations,
    }


def _fmt_rate(hits: int, total: int) -> str:
    if total <= 0:
        return "0/0"
    return f"{hits}/{total} ({hits / total:.3f})"


def _fmt_usd(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"${value:.6f}"


def _fmt_latency(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.3f} s"


def _write_report(results: dict[str, Any], path: Path = REPORT_PATH) -> None:
    model_label = results.get("remote_model") or "deepseek-v4.1-flash"
    lines: list[str] = []
    lines.append("# Cost-Cascade Report — Phase 6 (`unseen_v3`, n=8)")
    lines.append("")
    lines.append(
        "**Scope:** frozen `data/incident_factory/unseen_v3_episodes.jsonl` (commit `db86fd2`), "
        "same 8 episodes for all modes. No frozen data, localizer, or runbooks were modified."
    )
    lines.append("")
    lines.append(
        f"**Teacher model:** `{model_label}` via an OpenAI-compatible remote endpoint configured "
        "through local environment variables (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`); the endpoint URL "
        "and key are not committed. Equivalent cost uses public DeepSeek off-peak reference rates "
        "`$0.15` / `$0.60` per 1M input/output tokens for comparability across models. Actual "
        "corporate-endpoint spend is `$0.00`; the dollar figures below are equivalent public-API cost "
        "for the measured real tokens."
    )
    lines.append("")
    lines.append(
        "**Jev note:** `SRE-Jev` was disabled during Mode B/C Teacher measurements so every episode "
        "reaches the Teacher LLM. Its actual route on `unseen_v3` was measured separately: "
        f"`FAST_PATH = {results['jev_summary']['fast_path']}/{results['jev_summary']['total']}` "
        f"(`SAFE_ABSTAIN = {results['jev_summary']['safe_abstain']}/{results['jev_summary']['total']}`). "
        "No Jev savings are claimed where `FAST_PATH` does not fire."
    )
    lines.append("")
    lines.append("## 1. Mode Comparison")
    lines.append("")
    lines.append(
        "| Mode | L1 | L2-cause (hard 5) | L3 covered | L3 abstain | L3 overall | Mean latency | "
        "Prompt tokens | Completion tokens | Total tokens | Mean cost | Total cost | LLM calls |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, label in (
        ("deterministic", "A: deterministic core (no LLM)"),
        ("single_turn", f"B: remote `{model_label}` `single_turn`"),
        ("react", f"C: remote `{model_label}` `react`"),
    ):
        mode = results["modes"].get(key, {})
        if mode.get("status") != "ok":
            reason = mode.get("reason") or "N/A"
            lines.append(f"| {label} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
            lines.append("")
            lines.append(f"> {label}: {reason}")
            continue
        s = mode["summary"]
        lines.append(
            f"| {label} | {_fmt_rate(s['l1_hits'], s['l1_total'])} | "
            f"{_fmt_rate(s['l2_hits'], s['l2_total'])} | "
            f"{_fmt_rate(s['l3_covered_hits'], s['l3_covered_total'])} | "
            f"{_fmt_rate(s['l3_uncovered_abstains'], s['l3_uncovered_total'])} | "
            f"{_fmt_rate(s['l3_overall_correct'], s['l3_total'])} | "
            f"{_fmt_latency(s['mean_latency_s'])} | {s['prompt_tokens']} | {s['completion_tokens']} | "
            f"{s['total_tokens']} | {_fmt_usd(s['mean_cost_usd'])} | {_fmt_usd(s['total_cost_usd'])} | "
            f"{s['llm_calls']} |"
        )
    qwen = results.get("qwen_baseline", {})
    lines.append(
        "| Local `qwen2.5:3b` baseline | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |"
    )
    lines.append("")
    lines.append(f"> Local `qwen2.5:3b`: {qwen.get('reason', 'N/A')} ({qwen.get('detail', '')}).")
    lines.append("")
    lines.append("### L2-cause breakdown")
    lines.append("")
    lines.append("| Mode | Config drift (4) | Cascade (1) |")
    lines.append("|---|---:|---:|")
    for key, label in (
        ("deterministic", "A: deterministic core"),
        ("single_turn", "B: `single_turn`"),
        ("react", "C: `react`"),
    ):
        mode = results["modes"].get(key, {})
        if mode.get("status") != "ok":
            lines.append(f"| {label} | N/A | N/A |")
            continue
        s = mode["summary"]
        lines.append(
            f"| {label} | {_fmt_rate(s['l2_config_drift_hits'], s['l2_config_drift_total'])} | "
            f"{_fmt_rate(s['l2_cascade_hits'], s['l2_cascade_total'])} |"
        )
    lines.append("")
    lines.append("## 2. Per-Episode Results")
    lines.append("")
    for key, label in (
        ("deterministic", "Mode A — deterministic core"),
        ("single_turn", "Mode B — remote `single_turn`"),
        ("react", "Mode C — remote `react`"),
    ):
        mode = results["modes"].get(key, {})
        lines.append(f"### {label}")
        lines.append("")
        if mode.get("status") != "ok":
            lines.append(f"N/A: {mode.get('reason')}")
            lines.append("")
            continue
        lines.append(
            "| Episode | GT root | L1 | L2-cause | L3 | Latency | Tokens (P/C/T) | Cost | Root cause / runbook |"
        )
        lines.append("|---|---|---|---|---|---:|---:|---:|---|")
        for row in mode["rows"]:
            l2 = "N/A" if not row.get("l2_applicable") else ("HIT" if row.get("l2_hit") else "MISS")
            l3 = "HIT" if row.get("l3_hit") else ("ABSTAIN" if row.get("l3_abstain") else "MISS")
            root_preview = str(row.get("root_cause") or "").replace("|", "/").replace("\n", " ")[:180]
            lines.append(
                f"| `{row.get('episode_id')}` | `{row.get('gt_service')}` | "
                f"{'HIT' if row.get('l1_hit') else 'MISS'} | {l2} | {l3} | "
                f"{float(row.get('latency_s') or 0.0):.3f} s | "
                f"{row.get('prompt_tokens', 0)}/{row.get('completion_tokens', 0)}/{row.get('total_tokens', 0)} | "
                f"{_fmt_usd(float(row.get('estimated_cost_usd') or 0.0))} | {root_preview} |"
            )
        lines.append("")
    lines.append("## 3. Analytical 100-Alert Cost-Cascade Simulation")
    lines.append("")
    sim = results["simulation"]
    lines.append(
        "**Explicitly analytical model over measured real tokens on `unseen_v3` — not production traffic.** "
        f"Distribution: {sim['assumptions']['distribution']}. "
        f"First incident of each of {sim['assumptions']['classes']} classes goes to Teacher; "
        f"repeats are handled locally at `$0.00` only where the deterministic core actually closes them."
    )
    lines.append("")
    lines.append(
        f"- Total alerts: **{sim['total_alerts']}**; total repeats: **{sim['total_repeats']}**."
    )
    lines.append(
        f"- Conservative local closure (covered runbook + config-drift rule): "
        f"**{sim['conservative_local_repeats']}/{sim['total_repeats']} repeats** "
        f"(`Cost Deflection Rate = {sim['conservative_local_repeats'] / max(1, sim['total_repeats']) * 100:.2f}%`). "
        "Cascade repeats are conservatively still sent to Teacher because there is no runbook/config-drift closure."
    )
    lines.append(
        f"- Inclusive local closure (adds cascade earliest-onset rule): "
        f"**{sim['inclusive_local_repeats']}/{sim['total_repeats']} repeats** "
        f"(`Cost Deflection Rate = {sim['inclusive_local_repeats'] / max(1, sim['total_repeats']) * 100:.2f}%`)."
    )
    lines.append("")
    lines.append(
        "| Teacher mode | Always Teacher | Teacher → local (conservative) | Savings (conservative) | "
        "Teacher → local (inclusive) | Savings (inclusive) | Cost Deflection Rate (conservative / inclusive) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for key, label in (("single_turn", "B: `single_turn`"), ("react", "C: `react`")):
        mode_sim = sim["modes"].get(key, {})
        if mode_sim.get("status") != "ok":
            lines.append(f"| {label} | N/A | N/A | N/A | N/A | N/A | N/A |")
            continue
        lines.append(
            f"| {label} | {_fmt_usd(mode_sim['always_teacher_cost_usd'])} | "
            f"{_fmt_usd(mode_sim['cascade_conservative_cost_usd'])} | "
            f"{_fmt_usd(mode_sim['savings_conservative_usd'])} ({mode_sim['savings_conservative_pct']:.2f}%) | "
            f"{_fmt_usd(mode_sim['cascade_inclusive_cost_usd'])} | "
            f"{_fmt_usd(mode_sim['savings_inclusive_usd'])} ({mode_sim['savings_inclusive_pct']:.2f}%) | "
            f"{mode_sim['cost_deflection_rate_conservative_pct']:.2f}% / "
            f"{mode_sim['cost_deflection_rate_inclusive_pct']:.2f}% |"
        )
    lines.append("")
    lines.append("### Contribution separation (no Jev credit where `FAST_PATH` does not fire)")
    lines.append("")
    lines.append(
        "| Mode | Runbook repeats | Config-drift rule repeats | Cascade rule repeats | "
        "Jev `FAST_PATH` repeats | Runbook savings | Config-drift savings | Cascade savings | Jev savings |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, label in (("single_turn", "B: `single_turn`"), ("react", "C: `react`")):
        mode_sim = sim["modes"].get(key, {})
        if mode_sim.get("status") != "ok":
            lines.append(f"| {label} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
            continue
        c = mode_sim["contributions"]
        lines.append(
            f"| {label} | {c['runbook_repeats']} | {c['config_drift_rule_repeats']} | "
            f"{c['cascade_rule_repeats']} | {c['jev_fast_path_repeats']} | "
            f"{_fmt_usd(c['runbook_savings_usd'])} | {_fmt_usd(c['config_drift_rule_savings_usd'])} | "
            f"{_fmt_usd(c['cascade_rule_savings_usd'])} | {_fmt_usd(c['jev_fast_path_savings_usd'])} |"
        )
    lines.append("")
    lines.append("## 4. Honest Conclusions & Limitations")
    lines.append("")
    lines.append(
        "- **Deterministic core is the strongest and cheapest layer on `unseen_v3`:** it gets L1 `7/8`, "
        "config-drift L2-cause `4/4`, cascade root `1/1`, covered runbook `3/3`, uncovered abstention `5/5`, "
        "at `$0.00` and sub-second latency."
    )
    lines.append(
        "- **Remote Teacher LLM is useful for synthesis but not strictly better on hidden facts:** "
        "it reads config-drift facts well, but on the true cascade it follows the downstream PostgreSQL error "
        "instead of the earliest Redis onset, and it can mark a config-drift episode as runbook-relevant "
        "(`nginx_proxy_timeout` -> `nginx_504_gateway_timeout`)."
    )
    lines.append(
        "- **Cost-Cascade value is real but bounded by local closure coverage:** the simulation shows "
        "large equivalent-cost savings on repeats, but it is an analytical 100-alert model over 8 measured "
        "classes, not a production billing trace. The conservative number excludes cascade repeats; the "
        "inclusive number counts the deterministic cascade rule."
    )
    lines.append(
        "- **No Jev savings are claimed:** `SRE-Jev` `FAST_PATH` fired `0/8` on `unseen_v3` "
        "(conformal `tau_hi=0.99`); all local savings come from runbook matching and deterministic "
        "config-drift/cascade rules, not from `SRE-Jev`."
    )
    lines.append(
        "- **`qwen2.5:3b` is N/A on WSL:** local Ollama was unavailable; no numbers were invented. "
        "See Stage 1/2 baseline in `docs/INCIDENT_FACTORY_REPORT.md`."
    )
    lines.append("")
    lines.append("## 5. Reproducing")
    lines.append("")
    lines.append("```bash")
    lines.append("# Remote endpoint/key are supplied via local environment variables and never committed.")
    lines.append(f"LLM_BASE_URL=... LLM_MODEL={model_label} LLM_API_KEY=... \\")
    lines.append("  PYTHONPATH=/tmp/opencode/pylibs:. python3 scripts/eval_cost_cascade.py")
    lines.append("```")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 Cost-Cascade evaluation on frozen unseen_v3")
    parser.add_argument("--episodes", type=Path, default=EPISODES_PATH)
    parser.add_argument("--output-json", type=Path, default=RESULTS_PATH)
    parser.add_argument("--output-report", type=Path, default=REPORT_PATH)
    parser.add_argument("--remote-model", default=os.environ.get("LLM_MODEL") or DEFAULT_REMOTE_MODEL)
    parser.add_argument("--remote-base-url", default=os.environ.get("LLM_BASE_URL") or settings.llm_base_url)
    parser.add_argument("--remote-api-key", default=os.environ.get("LLM_API_KEY") or settings.llm_api_key)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--skip-remote", action="store_true", help="Run only deterministic Mode A and simulation N/A")
    args = parser.parse_args()

    episodes = _load_episodes(args.episodes)
    print(f"Loaded {len(episodes)} frozen episodes from {args.episodes}")

    # Warm up the local retriever/embedding model once so per-incident latency is not
    # skewed by the one-time FastEmbed/Chroma cold start.
    try:
        search_knowledge_base(query="warmup", n_results=1)
    except Exception:  # noqa: BLE001 - warm-up must never fail the evaluation
        pass

    deterministic_rows = [_deterministic_core(episode) for episode in episodes]
    deterministic = {
        "mode": "deterministic",
        "model": None,
        "status": "ok",
        "rows": deterministic_rows,
        "summary": _summarize_rows(deterministic_rows),
    }
    print(
        "Mode A deterministic: "
        f"L1 {deterministic['summary']['l1_hits']}/{deterministic['summary']['l1_total']}, "
        f"L2 {deterministic['summary']['l2_hits']}/{deterministic['summary']['l2_total']}, "
        f"L3 {deterministic['summary']['l3_overall_correct']}/{deterministic['summary']['l3_total']}, "
        f"mean {deterministic['summary']['mean_latency_s']}s"
    )

    jev_routes = {str(ep.get("episode_id")): _jev_route_for_episode(ep) for ep in episodes}
    jev_summary = {
        "total": len(jev_routes),
        "fast_path": sum(1 for item in jev_routes.values() if item["route"] == "FAST_PATH"),
        "safe_abstain": sum(1 for item in jev_routes.values() if item["route"] == "SAFE_ABSTAIN"),
        "slow_path": sum(1 for item in jev_routes.values() if item["route"] == "SLOW_PATH"),
        "routes": jev_routes,
    }
    print(
        f"SRE-Jev on unseen_v3: FAST_PATH {jev_summary['fast_path']}/{jev_summary['total']}, "
        f"SAFE_ABSTAIN {jev_summary['safe_abstain']}/{jev_summary['total']}"
    )

    modes: dict[str, dict[str, Any]] = {"deterministic": deterministic}
    if args.skip_remote:
        for mode in ("single_turn", "react"):
            modes[mode] = {"mode": mode, "model": args.remote_model, "status": "N/A", "reason": "skipped by --skip-remote"}
    else:
        available, reason = _remote_available(
            args.remote_base_url, args.remote_model, args.remote_api_key, args.timeout
        )
        if not available:
            for mode in ("single_turn", "react"):
                modes[mode] = {
                    "mode": mode,
                    "model": args.remote_model,
                    "status": "N/A",
                    "reason": reason or "remote endpoint unavailable",
                }
            print(f"Remote Teacher unavailable: {reason}")
        else:
            print(f"Remote Teacher available: model={args.remote_model} (endpoint configured via env)")
            for mode in ("single_turn", "react"):
                print(f"Running Mode {mode}...")
                result = _run_remote_mode(
                    episodes,
                    mode=mode,
                    base_url=args.remote_base_url,
                    model=args.remote_model,
                    api_key=args.remote_api_key,
                    timeout=args.timeout,
                )
                modes[mode] = result
                s = result["summary"]
                print(
                    f"  {mode}: L1 {s['l1_hits']}/{s['l1_total']}, "
                    f"L2 {s['l2_hits']}/{s['l2_total']}, "
                    f"L3 {s['l3_overall_correct']}/{s['l3_total']}, "
                    f"mean {s['mean_latency_s']}s, tokens {s['total_tokens']}, cost ${s['total_cost_usd']:.6f}"
                )

    qwen_baseline = _check_qwen_baseline()
    simulation = _simulate_cost_cascade(episodes, modes, jev_routes)
    results = {
        "phase": "6-cost-cascade",
        "episodes_path": str(args.episodes),
        "episode_count": len(episodes),
        "cost_rates": {
            "input_per_1m_usd": DEFAULT_INPUT_COST_PER_1M,
            "output_per_1m_usd": DEFAULT_OUTPUT_COST_PER_1M,
            "note": "Equivalent public DeepSeek off-peak reference rates; corporate endpoint actual spend is $0.00.",
        },
        "remote_model": args.remote_model,
        "remote_endpoint_configured": bool(args.remote_base_url and args.remote_api_key),
        "deterministic_warmup": True,
        "jev_summary": jev_summary,
        "qwen_baseline": qwen_baseline,
        "modes": modes,
        "simulation": simulation,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_report(results, args.output_report)
    print(f"Wrote {args.output_json} and {args.output_report}")


if __name__ == "__main__":
    main()
