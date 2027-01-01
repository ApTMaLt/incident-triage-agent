#!/usr/bin/env python3
"""Offline evaluation of the structural fingerprint and verification-probe FAST_PATH gate.

The script is intentionally transport-free: it reads frozen JSONL datasets and a
runbook directory, simulates the baseline FAST_PATH decision from dataset fields,
and applies the fingerprint/probe gates deterministically. It never calls live
probe adapters, so results are reproducible and safe to run offline.

Usage:
    python scripts/eval_verified_fast_path.py \
        --dataset unseen_v3=project_archive/results/incident_factory/unseen_v3_episodes.jsonl \
        --dataset real_v5=data/external/real_v5/real_incidents_v2_judged.jsonl \
        --runbooks-dir data/runbooks \
        --output benchmarks/results/verified_fast_path_eval.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.incident_fingerprint import (  # noqa: E402
    IncidentFingerprint,
    apply_fingerprint_policy,
    compare_fingerprints,
    extract_incident_fingerprint,
    find_sibling_fingerprints,
    fingerprint_from_runbook_metadata,
)
from src.agent.verification_probe import (  # noqa: E402
    ProbeGateResult,
    VerificationProbeGate,
    apply_probe_policy,
    parse_runbook_metadata,
)

MODES = ("baseline", "fingerprint_only", "fingerprint+probe")

_FAULT_TYPE_RUNBOOKS: dict[str, str] = {
    "redis_wrongtype_operation": "redis_wrongtype_operation.md",
    "pg_connection_refused": "postgresql_connection_refused_stale_pid.md",
    "nginx_504_gateway_timeout": "nginx_504_gateway_timeout.md",
}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSONL file into a list of dictionaries."""
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows


def resolve_expected_runbook(row: dict[str, Any]) -> str | None:
    """Resolve the ground-truth runbook filename from common dataset fields."""
    explicit = row.get("expected_runbook")
    if explicit:
        return str(explicit)
    verdict = row.get("verdict")
    if verdict is not None:
        if str(verdict).upper() == "EXACT_MATCH" and row.get("matched_runbook"):
            return str(row["matched_runbook"])
        return None
    for key in ("search_runbook", "top1_source", "runbook_hint"):
        value = row.get(key)
        if value:
            return str(value)
    fault_type = row.get("fault_type")
    if fault_type:
        return _FAULT_TYPE_RUNBOOKS.get(str(fault_type))
    return None


def resolve_candidate_runbook(row: dict[str, Any]) -> str | None:
    """Resolve the candidate runbook that baseline FAST_PATH would have returned."""
    for key in ("candidate", "candidate_runbook", "top1_source", "search_runbook"):
        value = row.get(key)
        if value:
            return str(value)
    union = row.get("candidate_union")
    if isinstance(union, list) and union:
        return str(union[0])
    return None


def resolve_baseline_fast_path(row: dict[str, Any]) -> bool:
    """Resolve whether the baseline router would have emitted FAST_PATH."""
    if "baseline_fast_path" in row:
        return bool(row["baseline_fast_path"])
    route = row.get("v71_route")
    if route is not None:
        return str(route).upper() == "FAST_PATH"
    strict_hit = row.get("strict_rule_hit")
    if strict_hit is not None:
        return bool(strict_hit)
    verdict = row.get("verdict")
    if verdict is not None:
        return str(verdict).upper() == "EXACT_MATCH"
    return False


def _service_from_filename(filename: str | None) -> str | None:
    if not filename:
        return None
    stem = Path(filename).stem.lower()
    return stem.split("_", 1)[0] if "_" in stem else stem


def _explicit_service_from_row(row: dict[str, Any]) -> str | None:
    """Return an explicit incident service, ignoring frozen dataset source labels.

    Synthetic fixtures carry an explicit incident service in ``service``. Frozen
    datasets store a source label there (for example the StackOverflow tag), which
    must not leak into the fingerprint; they may provide ``explicit_service`` or
    telemetry instead.
    """
    explicit = row.get("explicit_service")
    if explicit:
        return str(explicit)
    if "baseline_fast_path" in row:
        value = row.get("service")
        if value:
            return str(value)
    return None


def _probe_facts_from_row(row: dict[str, Any]) -> dict[str, Any] | None:
    facts = row.get("probe_facts")
    if isinstance(facts, dict):
        return facts
    readonly = row.get("readonly_probe")
    if isinstance(readonly, dict):
        nested = readonly.get("facts")
        if isinstance(nested, dict):
            return nested
        return readonly
    return None


def _probe_observation_from_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Return a synthetic adapter observation for unavailable/timeout/error scenarios."""
    observation = row.get("probe_observation")
    if isinstance(observation, dict):
        return observation
    return None


def _set_nested_fact(facts: dict[str, Any], path: str, value: Any) -> None:
    parts = [part for part in str(path or "").split(".") if part]
    if not parts:
        return
    cursor = facts
    for part in parts[:-1]:
        child = cursor.get(part)
        if not isinstance(child, dict):
            child = {}
            cursor[part] = child
        cursor = child
    cursor[parts[-1]] = value


def _numeric_confirm_value(value: Any, op: str) -> Any:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    if op == ">":
        return number + 1
    if op == ">=":
        return number
    if op == "<":
        return number - 1
    if op == "<=":
        return number
    return value


def _different_value(value: Any) -> Any:
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + 1
    if isinstance(value, str):
        return f"{value}_other"
    return "__other__"


def synthetic_confirming_facts(spec: dict[str, Any] | None) -> dict[str, Any]:
    """Build synthetic facts that satisfy a probe's ``confirm`` condition.

    This is used only for probe-availability sensitivity: it models an available
    probe that confirms the candidate hypothesis. It does not model probe
    accuracy or real system state.
    """
    if not isinstance(spec, dict):
        return {}
    confirm = spec.get("confirm")
    if not isinstance(confirm, dict):
        contradict = spec.get("contradict")
        if isinstance(contradict, dict):
            # Only a contradict condition: make it false.
            path = str(contradict.get("path") or "")
            op = str(contradict.get("op") or "")
            value = contradict.get("value")
            facts: dict[str, Any] = {}
            if op == "contains":
                _set_nested_fact(facts, path, "synthetic unrelated output")
            elif op == "exists":
                # Cannot make exists false while keeping the path present; omit it.
                pass
            elif op == "==":
                _set_nested_fact(facts, path, _different_value(value))
            elif op == "!=":
                _set_nested_fact(facts, path, value)
            elif op in {">", ">=", "<", "<="}:
                _set_nested_fact(facts, path, _numeric_confirm_value(value, "<" if op in {">", ">="} else ">"))
            elif op == "in":
                _set_nested_fact(facts, path, "__not_in__")
            elif op == "not_in":
                _set_nested_fact(facts, path, value[0] if isinstance(value, list) and value else value)
            return facts
        return {}
    path = str(confirm.get("path") or "")
    op = str(confirm.get("op") or "")
    value = confirm.get("value")
    facts = {}
    if op == "contains":
        _set_nested_fact(facts, path, f"synthetic {value}")
    elif op == "exists":
        _set_nested_fact(facts, path, "present")
    elif op == "not_exists":
        pass
    elif op == "==":
        _set_nested_fact(facts, path, value)
    elif op == "!=":
        _set_nested_fact(facts, path, _different_value(value))
    elif op in {">", ">=", "<", "<="}:
        _set_nested_fact(facts, path, _numeric_confirm_value(value, op))
    elif op == "in":
        _set_nested_fact(facts, path, value[0] if isinstance(value, list) and value else value)
    elif op == "not_in":
        _set_nested_fact(facts, path, _different_value(value))
    return facts


def _availability_bucket(seed: int, row_id: str) -> float:
    digest = hashlib.sha256(f"{seed}:{row_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _load_runbook(runbooks_dir: Path, filename: str | None, cache: dict[str, str]) -> str:
    if not filename:
        return ""
    if filename in cache:
        return cache[filename]
    path = runbooks_dir / filename
    content = path.read_text(encoding="utf-8") if path.exists() else ""
    cache[filename] = content
    return content


def _empty_metrics() -> dict[str, Any]:
    return {
        "total": 0,
        "labeled": 0,
        "baseline_fast_path_count": 0,
        "baseline_correct_count": 0,
        "fast_path_count": 0,
        "correct_fast_path_count": 0,
        "false_fast_path_count": 0,
        "sibling_errors": 0,
        "lost_correct_answers": 0,
        "lost_from_fast_path_count": 0,
        "precision": 0.0,
        "recall": 0.0,
        "recall_labeled": 0.0,
        "fast_path_correct_share": 0.0,
        "recall_baseline_correct": 0.0,
        "probe_confirmed_fast_path_count": 0,
        "unconfirmed_fast_path_count": 0,
        "blocked_by_fingerprint_count": 0,
        "blocked_by_probe_count": 0,
        "fingerprint_status_counts": {},
        "probe_status_counts": {},
        "probe_scenario_counts": {},
        "probe_not_declared_share": 0.0,
        "probe_unavailable_share": 0.0,
        "probe_timeout_share": 0.0,
        "probe_error_share": 0.0,
        "probe_availability_target": None,
        "probe_synthetic_available_count": 0,
        "probe_synthetic_unavailable_count": 0,
        "probe_synthetic_confirmed_count": 0,
        "probe_synthetic_contradicted_count": 0,
        "fingerprint_mismatch_fields": {},
    }


def _finalize_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    fast = metrics["fast_path_count"]
    labeled = metrics["labeled"]
    baseline_correct = metrics["baseline_correct_count"]
    correct = metrics["correct_fast_path_count"]
    metrics["precision"] = round(correct / fast, 4) if fast else 0.0
    metrics["fast_path_correct_share"] = round(correct / labeled, 4) if labeled else 0.0
    metrics["recall_baseline_correct"] = round(correct / baseline_correct, 4) if baseline_correct else 0.0
    # Backward-compatible aliases: recall over all labeled rows.
    metrics["recall_labeled"] = metrics["fast_path_correct_share"]
    metrics["recall"] = metrics["fast_path_correct_share"]
    metrics["lost_from_fast_path_count"] = metrics["lost_correct_answers"]
    total = metrics["total"]
    probe_counts = metrics["probe_status_counts"]
    metrics["probe_not_declared_share"] = round(probe_counts.get("not_declared", 0) / total, 4) if total else 0.0
    metrics["probe_unavailable_share"] = round(probe_counts.get("unavailable", 0) / total, 4) if total else 0.0
    metrics["probe_timeout_share"] = round(probe_counts.get("timeout", 0) / total, 4) if total else 0.0
    metrics["probe_error_share"] = round(probe_counts.get("error", 0) / total, 4) if total else 0.0
    return metrics


def evaluate_rows(
    rows: list[dict[str, Any]],
    runbooks_dir: str | Path,
    *,
    mode: str,
    fingerprint_policy: str = "strict",
    probe_policy: str = "abstain",
    probe_missing_policy: str = "allow",
    probe_availability: float | None = None,
    availability_seed: int = 0,
) -> dict[str, Any]:
    """Evaluate one dataset in one mode and return aggregate metrics."""
    if mode not in MODES:
        raise ValueError(f"Unsupported mode: {mode}")
    if probe_availability is not None and not 0.0 <= probe_availability <= 1.0:
        raise ValueError("probe_availability must be between 0.0 and 1.0")
    runbooks_path = Path(runbooks_dir)
    cache: dict[str, str] = {}
    gate = VerificationProbeGate(adapters={})
    runbook_fingerprints: dict[str, IncidentFingerprint] = {}
    if mode != "baseline":
        for path in sorted(runbooks_path.glob("*.md")):
            content = path.read_text(encoding="utf-8")
            metadata = parse_runbook_metadata(content)
            runbook_fingerprints[path.name] = fingerprint_from_runbook_metadata(
                metadata.fingerprint,
                content,
                source_file=path.name,
                title=None,
            )

    baseline_correct_ids: set[str] = set()
    baseline_fast_path_count = 0
    for idx, row in enumerate(rows):
        row_id = str(row.get("id") or row.get("episode_id") or idx)
        expected = resolve_expected_runbook(row)
        candidate = resolve_candidate_runbook(row)
        if resolve_baseline_fast_path(row):
            baseline_fast_path_count += 1
            if expected and candidate == expected:
                baseline_correct_ids.add(row_id)

    metrics = _empty_metrics()
    metrics["baseline_fast_path_count"] = baseline_fast_path_count
    metrics["baseline_correct_count"] = len(baseline_correct_ids)
    metrics["probe_availability_target"] = probe_availability
    fp_counts: Counter[str] = Counter()
    probe_counts: Counter[str] = Counter()
    probe_scenario_counts: Counter[str] = Counter()
    mismatch_fields: Counter[str] = Counter()
    correct_ids: set[str] = set()

    for idx, row in enumerate(rows):
        row_id = str(row.get("id") or row.get("episode_id") or idx)
        expected = resolve_expected_runbook(row)
        candidate = resolve_candidate_runbook(row)
        baseline_fast = resolve_baseline_fast_path(row)
        metrics["total"] += 1
        if expected:
            metrics["labeled"] += 1

        fast_path = baseline_fast
        row_probe_status: str | None = None
        if mode != "baseline":
            if not baseline_fast:
                fp_counts["not_evaluated"] += 1
                if mode == "fingerprint+probe":
                    probe_counts["not_evaluated"] += 1
            else:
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
                other_fps = [
                    fp
                    for name, fp in runbook_fingerprints.items()
                    if name != candidate
                ]
                sibling_fps = find_sibling_fingerprints(candidate_fp, other_fps)
                comparison = compare_fingerprints(
                    incident_fp,
                    candidate_fp,
                    sibling_fingerprints=sibling_fps,
                )
                fp_allowed, fp_status, _fp_reason = apply_fingerprint_policy(comparison, fingerprint_policy)
                if metadata.errors and any("incident-fingerprint" in err for err in metadata.errors):
                    fp_allowed = False
                    fp_status = "invalid"
                fp_counts[fp_status] += 1
                if comparison.status == "mismatch" and comparison.mismatched_field:
                    mismatch_fields[comparison.mismatched_field] += 1
                if not fp_allowed:
                    fast_path = False
                    metrics["blocked_by_fingerprint_count"] += 1

                if mode == "fingerprint+probe":
                    observation = _probe_observation_from_row(row)
                    scenario = str(row.get("probe_scenario") or "").strip().lower()
                    if scenario:
                        probe_scenario_counts[scenario] += 1
                    if observation is not None:
                        observation_status = str(observation.get("status") or "").strip().lower()
                        if observation_status == "ok":
                            probe_result = gate.evaluate(
                                metadata.verification_probe,
                                facts=observation.get("facts") or {},
                                probe_declared=metadata.probe_declared,
                                metadata_errors=metadata.errors,
                            )
                        else:
                            failure_status = (
                                observation_status
                                if observation_status in {"unavailable", "timeout", "error"}
                                else "unavailable"
                            )
                            probe_result = ProbeGateResult(
                                failure_status,
                                f"probe adapter returned {observation_status}: "
                                f"{observation.get('summary') or ''}".strip(),
                            )
                    else:
                        row_facts = _probe_facts_from_row(row)
                        synthetic_used = False
                        if (
                            probe_availability is not None
                            and row_facts is None
                            and metadata.probe_declared
                            and metadata.verification_probe
                        ):
                            if _availability_bucket(availability_seed, row_id) < probe_availability:
                                row_facts = synthetic_confirming_facts(metadata.verification_probe)
                                metrics["probe_synthetic_available_count"] += 1
                                synthetic_used = True
                            else:
                                metrics["probe_synthetic_unavailable_count"] += 1
                        probe_result = gate.evaluate(
                            metadata.verification_probe,
                            facts=row_facts,
                            probe_declared=metadata.probe_declared,
                            metadata_errors=metadata.errors,
                        )
                        if synthetic_used:
                            if probe_result.status == "confirmed":
                                metrics["probe_synthetic_confirmed_count"] += 1
                            elif probe_result.status == "contradicted":
                                metrics["probe_synthetic_contradicted_count"] += 1
                    probe_allowed, probe_status, _probe_reason = apply_probe_policy(
                        probe_result,
                        policy=probe_policy,
                        missing_policy=probe_missing_policy,
                    )
                    probe_counts[probe_status] += 1
                    row_probe_status = probe_status
                    if not probe_allowed:
                        fast_path = False
                        metrics["blocked_by_probe_count"] += 1

        if fast_path:
            metrics["fast_path_count"] += 1
            if mode == "fingerprint+probe":
                if row_probe_status == "confirmed":
                    metrics["probe_confirmed_fast_path_count"] += 1
                else:
                    metrics["unconfirmed_fast_path_count"] += 1
            if expected and candidate == expected:
                metrics["correct_fast_path_count"] += 1
                correct_ids.add(row_id)
            else:
                metrics["false_fast_path_count"] += 1
                if expected and candidate != expected:
                    if _service_from_filename(candidate) == _service_from_filename(expected):
                        metrics["sibling_errors"] += 1

    metrics["lost_correct_answers"] = len(baseline_correct_ids - correct_ids)
    metrics["fingerprint_status_counts"] = dict(sorted(fp_counts.items()))
    metrics["probe_status_counts"] = dict(sorted(probe_counts.items()))
    metrics["probe_scenario_counts"] = dict(sorted(probe_scenario_counts.items()))
    metrics["fingerprint_mismatch_fields"] = dict(sorted(mismatch_fields.items()))
    return _finalize_metrics(metrics)


def evaluate_datasets(
    datasets: dict[str, list[dict[str, Any]]],
    runbooks_dir: str | Path,
    *,
    modes: tuple[str, ...] = MODES,
    fingerprint_policy: str = "strict",
    probe_policy: str = "abstain",
    probe_missing_policy: str = "allow",
    probe_availability: float | None = None,
    availability_seed: int = 0,
) -> dict[str, Any]:
    """Evaluate all datasets in all requested modes."""
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runbooks_dir": str(runbooks_dir),
        "policies": {
            "fingerprint_policy": fingerprint_policy,
            "probe_policy": probe_policy,
            "probe_missing_policy": probe_missing_policy,
            "probe_availability": probe_availability,
            "availability_seed": availability_seed,
        },
        "metric_definitions": {
            "precision": "correct_fast_path_count / fast_path_count",
            "fast_path_correct_share": (
                "correct_fast_path_count / labeled (all labeled rows, including OOD rows "
                "without expected_runbook)"
            ),
            "recall_labeled": "deprecated alias of fast_path_correct_share",
            "recall": "deprecated alias of fast_path_correct_share",
            "recall_baseline_correct": "correct_fast_path_count / baseline_correct_count",
            "lost_from_fast_path_count": (
                "baseline-correct FAST_PATH episodes blocked by the gate; they degrade from "
                "FAST_PATH to SLOW_PATH, not lost from the system"
            ),
            "lost_correct_answers": "deprecated alias of lost_from_fast_path_count",
            "probe_confirmed_fast_path_count": "FAST_PATH episodes with probe status confirmed",
            "unconfirmed_fast_path_count": (
                "FAST_PATH episodes without probe confirmation (not_declared or allow_unavailable)"
            ),
            "probe_status_counts": "counts by probe status; populated only in fingerprint+probe mode",
            "probe_not_declared_share": "probe not_declared count / total",
            "probe_unavailable_share": "probe unavailable count / total",
            "probe_timeout_share": "probe timeout count / total",
            "probe_error_share": "probe error count / total",
            "probe_availability_target": (
                "configured synthetic probe availability fraction (0..1); None means disabled"
            ),
            "probe_synthetic_available_count": (
                "rows where synthetic confirming probe facts were injected for availability sensitivity"
            ),
            "probe_synthetic_unavailable_count": (
                "rows where the probe was left unavailable by the availability sensitivity"
            ),
            "probe_synthetic_confirmed_count": (
                "synthetic-facts rows whose probe evaluated to confirmed"
            ),
            "probe_synthetic_contradicted_count": (
                "synthetic-facts rows whose probe evaluated to contradicted (should be 0)"
            ),
        },
        "datasets": {},
    }
    for name, rows in datasets.items():
        report["datasets"][name] = {
            "rows": len(rows),
            "modes": {
                mode: evaluate_rows(
                    rows,
                    runbooks_dir,
                    mode=mode,
                    fingerprint_policy=fingerprint_policy,
                    probe_policy=probe_policy,
                    probe_missing_policy=probe_missing_policy,
                    probe_availability=probe_availability,
                    availability_seed=availability_seed,
                )
                for mode in modes
            },
        }
    return report


def _parse_dataset_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("dataset must be NAME=PATH")
    name, raw_path = value.split("=", 1)
    name = name.strip()
    path = Path(raw_path.strip())
    if not name or not path.exists():
        raise argparse.ArgumentTypeError(f"invalid dataset argument: {value}")
    return name, path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        action="append",
        type=_parse_dataset_arg,
        required=True,
        help="Dataset in NAME=PATH form (repeatable).",
    )
    parser.add_argument("--runbooks-dir", default=str(PROJECT_ROOT / "data" / "runbooks"))
    parser.add_argument("--output", required=True, help="Path to write the JSON report.")
    parser.add_argument("--modes", default=",".join(MODES), help="Comma-separated modes.")
    parser.add_argument("--fingerprint-policy", default="strict")
    parser.add_argument("--probe-policy", default="abstain")
    parser.add_argument("--probe-missing-policy", default="allow")
    parser.add_argument(
        "--probe-availability",
        type=float,
        default=None,
        help=(
            "Synthetic probe availability fraction (0..1) for sensitivity analysis. "
            "Injects confirming probe facts for a deterministic fraction of rows and "
            "leaves the rest unavailable. Tests availability mechanics, not probe accuracy."
        ),
    )
    parser.add_argument("--availability-seed", type=int, default=0)
    parser.add_argument("--split", default="", help="Optional dataset split filter (e.g. test or cal).")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output file.")
    args = parser.parse_args(argv)

    output_path = Path(args.output)
    if output_path.exists() and not args.force:
        parser.error(f"refusing to overwrite existing report: {output_path} (use --force)")

    modes = tuple(mode.strip() for mode in args.modes.split(",") if mode.strip())
    for mode in modes:
        if mode not in MODES:
            parser.error(f"unsupported mode: {mode}")

    datasets = {name: load_jsonl(path) for name, path in args.dataset}
    if args.split:
        datasets = {
            name: [row for row in rows if str(row.get("split") or "") == args.split]
            for name, rows in datasets.items()
        }
    report = evaluate_datasets(
        datasets,
        args.runbooks_dir,
        modes=modes,
        fingerprint_policy=args.fingerprint_policy,
        probe_policy=args.probe_policy,
        probe_missing_policy=args.probe_missing_policy,
        probe_availability=args.probe_availability,
        availability_seed=args.availability_seed,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote verified-fast-path evaluation report to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
