"""End-to-end evaluation of the verified FAST_PATH gate on frozen datasets.

Runs the real ``AgentOrchestrator.analyze_incident`` cascade (fingerprint gate +
verification probe + SRE-Jev + ExemplarMemory + teacher LLM) on the cases that the
gate blocks from ``FAST_PATH`` to ``SLOW_PATH``. The goal is to verify that the
teacher picks up the cases that the gate intentionally sends to the slow path,
instead of losing them.

The blocked set is computed with the same fingerprint-only gate logic as
``scripts/eval_verified_fast_path.py`` (strict policy, annotated runbooks). The
frozen dataset's ``service`` field is a source label (for example a StackOverflow
tag), not an alert service hint, so it is not passed to ``analyze_incident``; the
offline blocked set is computed without it as well.

The offline blocked set is defined by the dataset's recorded baseline router
decision (``resolve_baseline_fast_path``). The production Jev model can be more
conservative and route the same case to SLOW_PATH/SAFE_ABSTAIN before the gate is
reached. By default (``--route-mode recorded``) the harness calls the real Jev
arbiter, records its decision, and forces FAST_PATH for the recorded baseline so
the gate is actually exercised on the offline blocked set. Use ``--route-mode jev``
to evaluate the production Jev route as-is.

ExemplarMemory is empty in the production config. For this evaluation it is seeded
from ``data/external/jev_training_pool.jsonl`` (train-only synthetic positives and
loghub OOD negatives, disjoint from the frozen evaluation sets by exact log match).
The seed is intentionally small (one positive per runbook plus a bounded number of
negatives) to keep the run reproducible and cheap; it is not a production memory.

This script requires a configured LLM endpoint (``LLM_BASE_URL``, ``LLM_MODEL``,
``LLM_API_KEY``). Use ``--dry-run`` to compute the blocked set without calling the
teacher or seeding the memory.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_verified_fast_path import (  # noqa: E402
    _explicit_service_from_row,
    _load_runbook,
    _probe_facts_from_row,
    load_jsonl,
    resolve_baseline_fast_path,
    resolve_candidate_runbook,
    resolve_expected_runbook,
)
from src.agent.incident_fingerprint import (  # noqa: E402
    apply_fingerprint_policy,
    compare_fingerprints,
    extract_incident_fingerprint,
    find_sibling_fingerprints,
    fingerprint_from_runbook_metadata,
)
from src.agent.verification_probe import parse_runbook_metadata  # noqa: E402
from src.core.config import settings  # noqa: E402
from src.core.sanitizer import sanitize_log  # noqa: E402
from src.jev.exemplar_memory import ExemplarMemory  # noqa: E402

DEFAULT_DATASETS: dict[str, dict[str, str]] = {
    "real_v5": {
        "prepared": "data/external/real_v5/real_incidents_v2_judged.jsonl",
        "judged": "data/external/real_v5/real_incidents_v2_judged.jsonl",
    },
    "real_v6": {
        "prepared": "data/external/real_v6/real_inscope_v6_prepared.jsonl",
        "judged": "data/external/real_v6/real_inscope_v6_judged.jsonl",
    },
    "real_v8_al": {
        "prepared": "data/external/real_v8_al/al_v8_prepared.jsonl",
        "judged": "data/external/real_v8_al/al_v8_judged.jsonl",
    },
    "so_clean": {
        "prepared": "data/external/so_clean/so_rejudge_judged.jsonl",
        "judged": "data/external/so_clean/so_rejudge_judged.jsonl",
    },
}

TRAINING_POOL_PATH = "data/external/jev_training_pool.jsonl"


def _load_judged_map(path: str | Path) -> dict[str, dict[str, Any]]:
    return {str(row.get("id")): row for row in load_jsonl(path) if row.get("id") is not None}


def load_dataset_rows(name: str, spec: dict[str, str]) -> list[dict[str, Any]]:
    """Load prepared rows and attach judged verdict metadata by id."""
    prepared = load_jsonl(spec["prepared"])
    judged = _load_judged_map(spec["judged"])
    rows: list[dict[str, Any]] = []
    for row in prepared:
        row_id = str(row.get("id"))
        judged_row = judged.get(row_id, {})
        enriched = dict(row)
        enriched["_dataset"] = name
        enriched["_verdict"] = judged_row.get("verdict") or row.get("verdict")
        enriched["_judged_runbook"] = judged_row.get("matched_runbook") or row.get("matched_runbook")
        rows.append(enriched)
    return rows


def compute_blocked_cases(
    rows: list[dict[str, Any]],
    runbooks_dir: str | Path,
    *,
    fingerprint_policy: str = "strict",
) -> list[dict[str, Any]]:
    """Return baseline-correct FAST_PATH cases blocked by the fingerprint gate.

    Mirrors the ``fingerprint_only`` mode of ``scripts/eval_verified_fast_path.py``
    so the selected cases match ``lost_from_fast_path_count``.
    """
    runbooks_path = Path(runbooks_dir)
    cache: dict[str, str] = {}
    runbook_fingerprints: dict[str, Any] = {}
    for path in sorted(runbooks_path.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        metadata = parse_runbook_metadata(content)
        runbook_fingerprints[path.name] = fingerprint_from_runbook_metadata(
            metadata.fingerprint,
            content,
            source_file=path.name,
            title=None,
        )

    blocked: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        row_id = str(row.get("id") or row.get("episode_id") or idx)
        expected = resolve_expected_runbook(row)
        candidate = resolve_candidate_runbook(row)
        if not resolve_baseline_fast_path(row):
            continue
        if not expected or candidate != expected:
            continue
        content = _load_runbook(runbooks_path, candidate, cache)
        metadata = parse_runbook_metadata(content)
        incident_fp = extract_incident_fingerprint(
            str(row.get("raw_log") or ""),
            service=_explicit_service_from_row(row),
            telemetry=row.get("telemetry_delta") if isinstance(row.get("telemetry_delta"), dict) else None,
            probe_facts=_probe_facts_from_row(row),
        )
        candidate_fp = fingerprint_from_runbook_metadata(
            metadata.fingerprint,
            content,
            source_file=candidate,
            title=str(row.get("title") or ""),
        )
        other_fps = [fp for name, fp in runbook_fingerprints.items() if name != candidate]
        sibling_fps = find_sibling_fingerprints(candidate_fp, other_fps)
        comparison = compare_fingerprints(incident_fp, candidate_fp, sibling_fingerprints=sibling_fps)
        fp_allowed, fp_status, fp_reason = apply_fingerprint_policy(comparison, fingerprint_policy)
        if metadata.errors and any("incident-fingerprint" in err for err in metadata.errors):
            fp_allowed = False
            fp_status = "invalid"
            fp_reason = "; ".join(err for err in metadata.errors if "incident-fingerprint" in err)
        if fp_allowed:
            continue
        blocked.append(
            {
                "id": row_id,
                "dataset": str(row.get("_dataset") or ""),
                "row": row,
                "expected_runbook": expected,
                "candidate_runbook": candidate,
                "verdict": row.get("_verdict"),
                "judged_runbook": row.get("_judged_runbook"),
                "fingerprint_status": fp_status,
                "fingerprint_reason": fp_reason,
            }
        )
    return blocked


def compute_probe_decided_cases(
    rows: list[dict[str, Any]],
    runbooks_dir: str | Path,
    *,
    probe_availability: float,
    availability_seed: int = 0,
    fingerprint_policy: str = "strict",
) -> list[dict[str, Any]]:
    """Return baseline-correct cases where the fingerprint passes and the probe decides.

    These are the cases that flip between ``FAST_PATH`` (probe available and
    confirming) and ``SLOW_PATH`` (probe unavailable) as probe availability
    changes. Synthetic confirming facts are injected for the available fraction;
    this models availability mechanics, not probe accuracy.
    """
    from scripts.eval_verified_fast_path import _availability_bucket, synthetic_confirming_facts

    runbooks_path = Path(runbooks_dir)
    cache: dict[str, str] = {}
    runbook_fingerprints: dict[str, Any] = {}
    for path in sorted(runbooks_path.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        metadata = parse_runbook_metadata(content)
        runbook_fingerprints[path.name] = fingerprint_from_runbook_metadata(
            metadata.fingerprint,
            content,
            source_file=path.name,
            title=None,
        )

    selected: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        row_id = str(row.get("id") or row.get("episode_id") or idx)
        # Use the judged verdict when available. Prepared rows (for example
        # real_v6) lack ``verdict``, so ``resolve_expected_runbook`` would fall
        # back to ``search_runbook`` and treat OOD/PARTIAL rows as baseline-correct.
        # Injecting synthetic confirming facts on those rows would let OOD cases
        # pass FAST_PATH and make OOD abstention fall as availability rises.
        verdict = str(row.get("_verdict") or row.get("verdict") or "").upper()
        if verdict and verdict != "EXACT_MATCH":
            continue
        expected = row.get("_judged_runbook") or resolve_expected_runbook(row)
        candidate = resolve_candidate_runbook(row)
        if not resolve_baseline_fast_path(row):
            continue
        if not expected or candidate != expected:
            continue
        content = _load_runbook(runbooks_path, candidate, cache)
        metadata = parse_runbook_metadata(content)
        if not metadata.probe_declared or not metadata.verification_probe:
            continue
        incident_fp = extract_incident_fingerprint(
            str(row.get("raw_log") or ""),
            service=_explicit_service_from_row(row),
            telemetry=row.get("telemetry_delta") if isinstance(row.get("telemetry_delta"), dict) else None,
            probe_facts=_probe_facts_from_row(row),
        )
        candidate_fp = fingerprint_from_runbook_metadata(
            metadata.fingerprint,
            content,
            source_file=candidate,
            title=str(row.get("title") or ""),
        )
        other_fps = [fp for name, fp in runbook_fingerprints.items() if name != candidate]
        sibling_fps = find_sibling_fingerprints(candidate_fp, other_fps)
        comparison = compare_fingerprints(incident_fp, candidate_fp, sibling_fingerprints=sibling_fps)
        fp_allowed, fp_status, fp_reason = apply_fingerprint_policy(comparison, fingerprint_policy)
        if metadata.errors and any("incident-fingerprint" in err for err in metadata.errors):
            fp_allowed = False
            fp_status = "invalid"
            fp_reason = "; ".join(err for err in metadata.errors if "incident-fingerprint" in err)
        if not fp_allowed:
            continue
        available = _availability_bucket(availability_seed, row_id) < probe_availability
        probe_facts = synthetic_confirming_facts(metadata.verification_probe) if available else None
        selected.append(
            {
                "id": row_id,
                "dataset": str(row.get("_dataset") or ""),
                "row": row,
                "expected_runbook": expected,
                "candidate_runbook": candidate,
                "verdict": row.get("_verdict") or row.get("verdict"),
                "judged_runbook": row.get("_judged_runbook"),
                "fingerprint_status": fp_status,
                "fingerprint_reason": fp_reason,
                "probe_available": available,
                "probe_facts": probe_facts,
            }
        )
    return selected


def _select_exemplar_seed_rows(
    pool_rows: list[dict[str, Any]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    """Select a deterministic, bounded seed: one positive per runbook + negatives."""
    positives: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    for row in pool_rows:
        if int(row.get("label", 0)) != 1:
            continue
        source = str(row.get("expected_source") or "").strip()
        if not source or source in seen_sources:
            continue
        seen_sources.add(source)
        positives.append(row)
    negatives = [row for row in pool_rows if int(row.get("label", 0)) == 0]
    remaining = max(0, limit - len(positives))
    selected = positives + negatives[:remaining]
    return selected[:limit]


def seed_exemplar_memory(
    store: Any,
    *,
    pool_path: str | Path = TRAINING_POOL_PATH,
    limit: int = 200,
    batch_size: int = 32,
    cache_path: str | Path | None = None,
) -> tuple[ExemplarMemory, dict[str, Any]]:
    """Seed an in-memory ExemplarMemory from the train-only training pool.

    When ``cache_path`` is given, an existing cache is loaded instead of
    recomputing embeddings, and a freshly seeded memory is written there.
    """
    cache = Path(cache_path) if cache_path else None
    if cache is not None and cache.exists():
        memory = ExemplarMemory(
            path=cache,
            embedding_model=settings.embedding_model,
            embedding_dim=1024,
            max_exemplars=max(1, limit),
        )
        return memory, {
            "source": str(pool_path),
            "cache": str(cache),
            "loaded_from_cache": True,
            "records": len(memory),
            "embedding_model": settings.embedding_model,
        }
    pool_rows = load_jsonl(pool_path)
    selected = _select_exemplar_seed_rows(pool_rows, limit=limit)
    memory = ExemplarMemory(
        path=cache,
        embedding_model=settings.embedding_model,
        embedding_dim=1024,
        max_exemplars=max(1, limit),
    )
    texts = [sanitize_log(str(row.get("log") or ""))[:500] for row in selected]
    embeddings: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        embeddings.extend(store.generate_embeddings(batch, is_query=False))
    added = 0
    positives = 0
    negatives = 0
    for row, text, embedding in zip(selected, texts, embeddings, strict=True):
        label = int(row.get("label", 0))
        service = row.get("service")
        fingerprint = extract_incident_fingerprint(text, service=service).to_dict()
        record = memory.add(
            embedding,
            runbook_source=str(row.get("expected_source") or ""),
            label=label,
            service=service,
            signature=text,
            source="training_pool",
            persist=False,
            fingerprint=fingerprint,
        )
        if record is None:
            continue
        added += 1
        if label == 1:
            positives += 1
        else:
            negatives += 1
    if cache is not None:
        memory._save_atomic()
    return memory, {
        "source": str(pool_path),
        "cache": str(cache) if cache is not None else None,
        "loaded_from_cache": False,
        "selected": len(selected),
        "added": added,
        "positives": positives,
        "negatives": negatives,
        "embedding_model": settings.embedding_model,
    }


class _BaselineArbiter:
    """Wrap SREJevArbiter and optionally force the recorded baseline FAST_PATH route.

    The offline blocked set is defined by the dataset's recorded baseline router
    decision (``resolve_baseline_fast_path``). The production Jev model can be more
    conservative and route the same case to SLOW_PATH/SAFE_ABSTAIN before the gate
    is reached. To isolate the gate on the offline blocked set, ``force_fast_path``
    overrides a non-FAST_PATH decision with FAST_PATH while still calling the real
    arbiter and recording its decision.
    """

    def __init__(self, real: Any, *, force_fast_path: bool) -> None:
        self._real = real
        self._force_fast_path = force_fast_path
        self.real_decision: Any = None

    @property
    def active_model(self) -> Any:
        return self._real.active_model

    @property
    def exemplar_memory(self) -> Any:
        return self._real.exemplar_memory

    def route(self, embedding: Any, signals: Any, **kwargs: Any) -> Any:
        decision = self._real.route(embedding, signals, **kwargs)
        self.real_decision = decision
        if self._force_fast_path and decision.route != "FAST_PATH":
            from src.jev.arbiter import RouteDecision

            return RouteDecision(
                route="FAST_PATH",
                confidence=max(float(decision.confidence), 0.99),
                reason="baseline_recorded_fast_path",
                agreement_passed=True,
            )
        return decision

    def build_fast_path_report(self, *args: Any, **kwargs: Any) -> Any:
        return self._real.build_fast_path_report(*args, **kwargs)


def _run_one_case(
    case: dict[str, Any],
    *,
    arbiter: Any,
    probe_facts: dict[str, Any] | None = None,
    max_turns: int | None = None,
    route_mode: str = "recorded",
    retries: int = 0,
) -> dict[str, Any]:
    from src.agent.orchestrator import AgentOrchestrator

    row = case["row"]
    started = time.perf_counter()
    case_arbiter = arbiter
    if route_mode == "recorded":
        case_arbiter = _BaselineArbiter(
            arbiter,
            force_fast_path=resolve_baseline_fast_path(row),
        )
    try:
        orchestrator = AgentOrchestrator(arbiter=case_arbiter)
        # Do not pass the frozen dataset's ``service`` field: it is a source label
        # (for example a StackOverflow tag), not an alert service hint. The offline
        # blocked set is computed without it, and passing it would leak into the
        # incident fingerprint and change the gate decision.
        report = None
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            try:
                report = orchestrator.analyze_incident(
                    raw_log=str(row.get("raw_log") or ""),
                    telemetry=(
                        row.get("telemetry_delta")
                        if isinstance(row.get("telemetry_delta"), dict)
                        else None
                    ),
                    probe_facts=probe_facts if probe_facts is not None else case.get("probe_facts"),
                    max_turns=max_turns,
                )
                break
            except Exception as exc:  # noqa: BLE001 - retry transient LLM/network failures
                last_exc = exc
                if attempt < retries:
                    time.sleep(min(2 ** attempt, 10))
        if report is None:
            assert last_exc is not None
            raise last_exc
        elapsed = time.perf_counter() - started
        real_decision = getattr(case_arbiter, "real_decision", None)
        real_jev_route = getattr(real_decision, "route", None)
        real_jev_confidence = getattr(real_decision, "confidence", None)
        return {
            "id": case["id"],
            "dataset": case["dataset"],
            "verdict": case["verdict"],
            "expected_runbook": case["expected_runbook"],
            "judged_runbook": case["judged_runbook"],
            "candidate_runbook": case["candidate_runbook"],
            "blocked_by": case.get("blocked_by"),
            "route_mode": route_mode,
            "real_jev_route": real_jev_route,
            "real_jev_confidence": (
                round(float(real_jev_confidence), 4) if real_jev_confidence is not None else None
            ),
            "baseline_route_forced": bool(
                route_mode == "recorded" and real_jev_route is not None and real_jev_route != "FAST_PATH"
            ),
            "fingerprint_status": report.fingerprint_status,
            "offline_fingerprint_status": case["fingerprint_status"],
            "gate_reached": report.fingerprint_status is not None,
            "probe_status": report.probe_status,
            "probe_available": case.get("probe_available"),
            "execution_route": report.execution_route.value,
            "runbook_source": report.runbook_source,
            "runbook_relevant": report.runbook_relevant,
            "latency_seconds": round(elapsed, 2),
            "prompt_tokens": int(report.prompt_tokens or 0),
            "completion_tokens": int(report.completion_tokens or 0),
            "estimated_llm_cost_usd": float(report.estimated_llm_cost_usd or 0.0),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 - record per-case failure without aborting the run
        elapsed = time.perf_counter() - started
        real_decision = getattr(case_arbiter, "real_decision", None)
        real_jev_route = getattr(real_decision, "route", None)
        real_jev_confidence = getattr(real_decision, "confidence", None)
        return {
            "id": case["id"],
            "dataset": case["dataset"],
            "verdict": case["verdict"],
            "expected_runbook": case["expected_runbook"],
            "judged_runbook": case["judged_runbook"],
            "candidate_runbook": case["candidate_runbook"],
            "blocked_by": case.get("blocked_by"),
            "route_mode": route_mode,
            "real_jev_route": real_jev_route,
            "real_jev_confidence": (
                round(float(real_jev_confidence), 4) if real_jev_confidence is not None else None
            ),
            "baseline_route_forced": bool(
                route_mode == "recorded" and real_jev_route is not None and real_jev_route != "FAST_PATH"
            ),
            "fingerprint_status": None,
            "offline_fingerprint_status": case["fingerprint_status"],
            "gate_reached": False,
            "probe_status": None,
            "probe_available": case.get("probe_available"),
            "execution_route": None,
            "runbook_source": None,
            "runbook_relevant": None,
            "latency_seconds": round(elapsed, 2),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "estimated_llm_cost_usd": 0.0,
            "error": f"{exc.__class__.__name__}: {exc}",
        }


def _pickup(result: dict[str, Any]) -> bool:
    expected = result.get("judged_runbook") or result.get("expected_runbook")
    source = str(result.get("runbook_source") or "")
    return bool(expected and expected in source and result.get("runbook_relevant") is True)


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-case E2E results into pickup/abstention/latency/cost metrics."""
    executed = [r for r in results if not r.get("error")]
    errors = [r for r in results if r.get("error")]
    route_counts = Counter(str(r.get("execution_route")) for r in executed)
    real_route_counts = Counter(str(r.get("real_jev_route")) for r in executed)
    fp_counts = Counter(str(r.get("fingerprint_status")) for r in executed)
    probe_counts = Counter(str(r.get("probe_status")) for r in executed)
    baseline_route_forced = sum(1 for r in executed if r.get("baseline_route_forced"))

    exact = [r for r in executed if str(r.get("verdict") or "").upper() == "EXACT_MATCH"]
    ood = [r for r in executed if str(r.get("verdict") or "").upper() == "OOD"]
    partial = [r for r in executed if str(r.get("verdict") or "").upper() == "PARTIAL"]
    uncovered = [r for r in executed if str(r.get("verdict") or "").upper() == "UNCOVERED"]

    pickup_count = sum(1 for r in exact if _pickup(r))
    false_abstention = sum(1 for r in exact if r.get("runbook_relevant") is False)
    wrong_runbook = sum(
        1
        for r in exact
        if r.get("runbook_relevant") is True and not _pickup(r)
    )
    ood_abstention = sum(1 for r in ood if r.get("runbook_relevant") is False)
    fast_path_count = sum(1 for r in executed if r.get("execution_route") == "FAST_JEV")
    fast_path_bypass = fast_path_count
    probe_available = [r for r in executed if r.get("probe_available") is True]
    probe_unavailable = [r for r in executed if r.get("probe_available") is False]
    available_fast_path = sum(1 for r in probe_available if r.get("execution_route") == "FAST_JEV")
    available_slow_path = sum(1 for r in probe_available if r.get("execution_route") != "FAST_JEV")
    unavailable_fast_path = sum(
        1 for r in probe_unavailable if r.get("execution_route") == "FAST_JEV"
    )
    unavailable_slow_path = sum(
        1 for r in probe_unavailable if r.get("execution_route") != "FAST_JEV"
    )

    latencies = [float(r.get("latency_seconds") or 0.0) for r in executed]
    return {
        "blocked_cases": len(results),
        "executed": len(executed),
        "errors": len(errors),
        "route_counts": dict(sorted(route_counts.items())),
        "real_jev_route_counts": dict(sorted(real_route_counts.items())),
        "baseline_route_forced_count": baseline_route_forced,
        "fingerprint_status_counts": dict(sorted(fp_counts.items())),
        "probe_status_counts": dict(sorted(probe_counts.items())),
        "probe_available_count": len(probe_available),
        "probe_unavailable_count": len(probe_unavailable),
        "available_fast_path_count": available_fast_path,
        "available_slow_path_count": available_slow_path,
        "unavailable_fast_path_count": unavailable_fast_path,
        "unavailable_slow_path_count": unavailable_slow_path,
        "exact_match_cases": len(exact),
        "pickup_count": pickup_count,
        "pickup_rate": round(pickup_count / len(exact), 4) if exact else 0.0,
        "false_abstention_count": false_abstention,
        "wrong_runbook_count": wrong_runbook,
        "ood_cases": len(ood),
        "ood_abstention_count": ood_abstention,
        "ood_abstention_rate": round(ood_abstention / len(ood), 4) if ood else 0.0,
        "partial_cases": len(partial),
        "uncovered_cases": len(uncovered),
        "fast_path_count": fast_path_count,
        "fast_path_bypass_count": fast_path_bypass,
        "mean_latency_seconds": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "median_latency_seconds": round(statistics.median(latencies), 2) if latencies else 0.0,
        "total_prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in executed),
        "total_completion_tokens": sum(int(r.get("completion_tokens") or 0) for r in executed),
        "total_cost_usd": round(sum(float(r.get("estimated_llm_cost_usd") or 0.0) for r in executed), 6),
    }


def _aggregate_datasets(dataset_metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    totals: Counter[str] = Counter()
    for metrics in dataset_metrics.values():
        for key in (
            "blocked_cases",
            "executed",
            "errors",
            "exact_match_cases",
            "pickup_count",
            "false_abstention_count",
            "wrong_runbook_count",
            "ood_cases",
            "ood_abstention_count",
            "partial_cases",
            "uncovered_cases",
            "fast_path_count",
            "fast_path_bypass_count",
            "baseline_route_forced_count",
            "probe_available_count",
            "probe_unavailable_count",
            "available_fast_path_count",
            "available_slow_path_count",
            "unavailable_fast_path_count",
            "unavailable_slow_path_count",
            "total_prompt_tokens",
            "total_completion_tokens",
        ):
            totals[key] += int(metrics.get(key) or 0)
    exact = totals["exact_match_cases"]
    ood = totals["ood_cases"]
    return {
        **dict(totals),
        "pickup_rate": round(totals["pickup_count"] / exact, 4) if exact else 0.0,
        "ood_abstention_rate": round(totals["ood_abstention_count"] / ood, 4) if ood else 0.0,
        "total_cost_usd": round(
            sum(float(m.get("total_cost_usd") or 0.0) for m in dataset_metrics.values()),
            6,
        ),
    }


def _parse_dataset_specs(raw_specs: list[str] | None) -> dict[str, dict[str, str]]:
    if not raw_specs:
        return dict(DEFAULT_DATASETS)
    selected: dict[str, dict[str, str]] = {}
    for spec in raw_specs:
        name = spec.strip()
        if name not in DEFAULT_DATASETS:
            raise ValueError(f"unknown dataset: {name}")
        selected[name] = DEFAULT_DATASETS[name]
    return selected


def _run_signature(
    *,
    runbooks_dir: str | Path,
    fingerprint_policy: str,
    case_mode: str,
    probe_availability: float | None,
    availability_seed: int,
    blocked_union: bool,
    original_runbooks_dir: str | Path,
    max_turns: int | None,
    exemplar_limit: int,
    exemplar_cache: str | Path | None,
    route_mode: str = "recorded",
) -> dict[str, Any]:
    return {
        "runbooks_dir": str(runbooks_dir),
        "fingerprint_policy": fingerprint_policy,
        "probe_policy": settings.jev_probe_policy,
        "probe_missing_policy": settings.jev_probe_missing_policy,
        "case_mode": case_mode,
        "probe_availability": probe_availability,
        "availability_seed": availability_seed,
        "blocked_union": blocked_union,
        "original_runbooks_dir": str(original_runbooks_dir) if blocked_union else None,
        "max_turns": max_turns,
        "agent_mode": settings.agent_mode,
        "exemplar_limit": exemplar_limit,
        "exemplar_cache": str(exemplar_cache) if exemplar_cache else None,
        "route_mode": route_mode,
    }


def run_e2e(
    *,
    datasets: dict[str, dict[str, str]],
    runbooks_dir: str | Path,
    output_path: str | Path,
    limit: int | None = None,
    concurrency: int = 4,
    exemplar_limit: int = 200,
    exemplar_cache: str | Path | None = None,
    seed_exemplars: bool = True,
    dry_run: bool = False,
    fingerprint_policy: str = "strict",
    case_mode: str = "blocked",
    probe_availability: float | None = None,
    availability_seed: int = 0,
    blocked_union: bool = False,
    original_runbooks_dir: str | Path = "data/runbooks",
    max_turns: int | None = None,
    checkpoint_path: str | Path | None = None,
    resume: bool = True,
    route_mode: str = "recorded",
    retries: int = 0,
) -> dict[str, Any]:
    """Run the blocked-case E2E evaluation and write the JSON report."""
    import src.agent.orchestrator as orch_mod
    from src.agent.tools import get_vector_store
    from src.jev.arbiter import SREJevArbiter
    from src.rag.runbook_service import runbook_service

    runbooks_path = Path(runbooks_dir)
    # The gate reads full runbook metadata from runbook_service.runbooks_dir.
    # Point it at the annotated runbooks so the E2E uses the same metadata as
    # the offline blocked-set computation.
    runbook_service.runbooks_dir = runbooks_path
    all_cases: list[dict[str, Any]] = []
    dataset_case_counts: dict[str, int] = {}
    for name, spec in datasets.items():
        rows = load_dataset_rows(name, spec)
        if case_mode == "probe_sensitivity":
            if probe_availability is None:
                raise ValueError("probe_sensitivity mode requires probe_availability")
            cases = compute_probe_decided_cases(
                rows,
                runbooks_path,
                probe_availability=probe_availability,
                availability_seed=availability_seed,
                fingerprint_policy=fingerprint_policy,
            )
        else:
            cases = compute_blocked_cases(rows, runbooks_path, fingerprint_policy=fingerprint_policy)
            for case in cases:
                case["blocked_by"] = "annotated"
            if blocked_union:
                original_cases = compute_blocked_cases(
                    rows, Path(original_runbooks_dir), fingerprint_policy=fingerprint_policy
                )
                by_id = {case["id"]: case for case in cases}
                for original_case in original_cases:
                    existing = by_id.get(original_case["id"])
                    if existing is not None:
                        existing["blocked_by"] = "both"
                    else:
                        original_case["blocked_by"] = "original"
                        by_id[original_case["id"]] = original_case
                cases = list(by_id.values())
        if limit is not None and limit > 0:
            cases = cases[:limit]
        dataset_case_counts[name] = len(cases)
        all_cases.extend(cases)

    store = get_vector_store()
    exemplar_info: dict[str, Any] = {"seeded": False, "records": 0}
    arbiter = SREJevArbiter(model_path=Path(settings.jev_model_path), exemplar_memory=None)
    if seed_exemplars and not dry_run:
        memory, exemplar_info = seed_exemplar_memory(
            store, limit=exemplar_limit, cache_path=exemplar_cache
        )
        exemplar_info["seeded"] = True
        exemplar_info["records"] = len(memory)
        arbiter = SREJevArbiter(model_path=Path(settings.jev_model_path), exemplar_memory=memory)

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runbooks_dir": str(runbooks_path),
        "policies": {
            "fingerprint_policy": fingerprint_policy,
            "probe_policy": settings.jev_probe_policy,
            "probe_missing_policy": settings.jev_probe_missing_policy,
            "case_mode": case_mode,
            "probe_availability": probe_availability,
            "availability_seed": availability_seed,
            "blocked_union": blocked_union,
            "original_runbooks_dir": str(original_runbooks_dir) if blocked_union else None,
            "max_turns": max_turns,
            "route_mode": route_mode,
        },
        "exemplar_memory": exemplar_info,
        "datasets": {},
        "aggregate": {},
    }

    if dry_run:
        for name, count in dataset_case_counts.items():
            report["datasets"][name] = {
                "blocked_cases": count,
                "results": [],
                "metrics": aggregate_results([]),
            }
        report["aggregate"] = _aggregate_datasets(
            {name: entry["metrics"] for name, entry in report["datasets"].items()}
        )
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    signature = _run_signature(
        runbooks_dir=runbooks_path,
        fingerprint_policy=fingerprint_policy,
        case_mode=case_mode,
        probe_availability=probe_availability,
        availability_seed=availability_seed,
        blocked_union=blocked_union,
        original_runbooks_dir=original_runbooks_dir,
        max_turns=max_turns,
        exemplar_limit=exemplar_limit,
        exemplar_cache=exemplar_cache,
        route_mode=route_mode,
    )
    checkpoint = (
        Path(checkpoint_path)
        if checkpoint_path
        else Path(output_path).with_suffix(".checkpoint.jsonl")
    )
    completed: dict[tuple[str, str], dict[str, Any]] = {}
    if resume and checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("signature") != signature:
                continue
            result = entry.get("result")
            if isinstance(result, dict) and result.get("id") and not result.get("error"):
                completed[(str(result.get("dataset")), str(result["id"]))] = result
    current_keys = {(case["dataset"], case["id"]) for case in all_cases}
    completed = {key: value for key, value in completed.items() if key in current_keys}
    pending_cases = [case for case in all_cases if (case["dataset"], case["id"]) not in completed]
    if completed:
        print(
            f"Resuming: {len(completed)} completed cases loaded from {checkpoint}; "
            f"{len(pending_cases)} pending",
            flush=True,
        )

    # Serialize retrieval/embedding while keeping teacher LLM calls concurrent.
    retrieval_lock = threading.Lock()
    original_search = orch_mod.search_knowledge_base

    def locked_search(**kwargs: Any) -> dict[str, Any]:
        with retrieval_lock:
            return original_search(**kwargs)

    orch_mod.search_knowledge_base = locked_search
    embedding_lock = threading.Lock()
    original_generate = store.generate_embeddings

    def locked_generate(texts: list[str], is_query: bool = False) -> list[list[float]]:
        with embedding_lock:
            return original_generate(texts, is_query=is_query)

    store.generate_embeddings = locked_generate  # type: ignore[method-assign]
    orch_mod._inference_semaphore = threading.Semaphore(max(1, concurrency))

    results_by_dataset: dict[str, list[dict[str, Any]]] = {name: [] for name in datasets}
    for (dataset_name, _case_id), result in completed.items():
        if dataset_name in results_by_dataset:
            results_by_dataset[dataset_name].append(result)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_lock = threading.Lock()
    try:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as executor:
            futures = {
                executor.submit(
                    _run_one_case,
                    case,
                    arbiter=arbiter,
                    max_turns=max_turns,
                    route_mode=route_mode,
                    retries=retries,
                ): case
                for case in pending_cases
            }
            for future in as_completed(futures):
                case = futures[future]
                result = future.result()
                results_by_dataset[case["dataset"]].append(result)
                if not result.get("error"):
                    with checkpoint_lock:
                        with checkpoint.open("a", encoding="utf-8") as handle:
                            handle.write(
                                json.dumps(
                                    {"signature": signature, "result": result},
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            handle.flush()
                status = result.get("error") or result.get("execution_route")
                print(
                    f"[{case['dataset']}] {case['id']} -> {status} "
                    f"({result.get('latency_seconds')}s)",
                    flush=True,
                )
    finally:
        orch_mod.search_knowledge_base = original_search
        store.generate_embeddings = original_generate  # type: ignore[method-assign]

    for name in datasets:
        results = sorted(results_by_dataset[name], key=lambda item: item["id"])
        report["datasets"][name] = {
            "blocked_cases": dataset_case_counts[name],
            "results": results,
            "metrics": aggregate_results(results),
        }
    report["aggregate"] = _aggregate_datasets(
        {name: entry["metrics"] for name, entry in report["datasets"].items()}
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    checkpoint.unlink(missing_ok=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end verified FAST_PATH blocked-case evaluation")
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="Dataset name to include (repeatable): real_v5, real_v6, real_v8_al, so_clean.",
    )
    parser.add_argument("--runbooks-dir", default=str(PROJECT_ROOT / "data" / "runbooks_annotated"))
    parser.add_argument("--output", required=True, help="Path to write the JSON report.")
    parser.add_argument("--limit", type=int, default=None, help="Limit blocked cases per dataset.")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--exemplar-limit", type=int, default=200)
    parser.add_argument(
        "--exemplar-cache",
        default=None,
        help="Optional JSON path to cache the seeded ExemplarMemory across runs.",
    )
    parser.add_argument("--no-exemplars", action="store_true", help="Run with an empty ExemplarMemory.")
    parser.add_argument("--dry-run", action="store_true", help="Compute blocked cases without calling the teacher.")
    parser.add_argument("--fingerprint-policy", default="strict")
    parser.add_argument(
        "--case-mode",
        choices=("blocked", "probe_sensitivity"),
        default="blocked",
        help="blocked: fingerprint-blocked cases; probe_sensitivity: fingerprint-passing probe-decided cases.",
    )
    parser.add_argument(
        "--probe-availability",
        type=float,
        default=None,
        help="Probe availability fraction (0..1) for probe_sensitivity mode.",
    )
    parser.add_argument("--availability-seed", type=int, default=0)
    parser.add_argument(
        "--blocked-union",
        action="store_true",
        help="Union blocked cases from --runbooks-dir and --original-runbooks-dir.",
    )
    parser.add_argument("--original-runbooks-dir", default=str(PROJECT_ROOT / "data" / "runbooks"))
    parser.add_argument(
        "--agent-mode",
        choices=("single_turn", "react"),
        default=None,
        help="Override settings.agent_mode for the teacher.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Optional ReAct turn cap passed to analyze_incident (default: settings.max_react_turns).",
    )
    parser.add_argument(
        "--route-mode",
        choices=("recorded", "jev"),
        default="recorded",
        help=(
            "recorded: force the dataset's recorded baseline FAST_PATH route so the gate is "
            "exercised on the offline blocked set (real Jev decision is still recorded); "
            "jev: use the production Jev route as-is."
        ),
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=1,
        help="Retries per case for transient LLM/network failures (default: 1).",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional JSONL checkpoint path (default: <output>.checkpoint.jsonl).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore an existing checkpoint and start from scratch.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output file.")
    args = parser.parse_args(argv)

    output_path = Path(args.output)
    if output_path.exists() and not args.force:
        parser.error(f"refusing to overwrite existing report: {output_path} (use --force)")

    if args.agent_mode:
        settings.agent_mode = args.agent_mode

    datasets = _parse_dataset_specs(args.dataset)
    report = run_e2e(
        datasets=datasets,
        runbooks_dir=args.runbooks_dir,
        output_path=output_path,
        limit=args.limit,
        concurrency=args.concurrency,
        exemplar_limit=args.exemplar_limit,
        exemplar_cache=args.exemplar_cache,
        seed_exemplars=not args.no_exemplars,
        dry_run=args.dry_run,
        fingerprint_policy=args.fingerprint_policy,
        case_mode=args.case_mode,
        probe_availability=args.probe_availability,
        availability_seed=args.availability_seed,
        blocked_union=args.blocked_union,
        original_runbooks_dir=args.original_runbooks_dir,
        max_turns=args.max_turns,
        checkpoint_path=args.checkpoint,
        resume=not args.no_resume,
        route_mode=args.route_mode,
        retries=args.retries,
    )
    print(f"Wrote verified-fast-path E2E report to {output_path}")
    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
