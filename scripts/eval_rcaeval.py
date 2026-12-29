"""Read-only RCAEval benchmark adapter (no localizer changes, no new runbooks).

Downloads a compact, reproducible slice of the public RCAEval dataset
(phamquiluan/RCAEval, MIT) into the gitignored ``data/external/rcaeval/``
directory, converts each case's before/during metric time series into the
``telemetry_delta`` shape consumed by ``localize_from_telemetry(...)``, and
compares the localizer with simple graphless baselines.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from src.agent.log_localizer import is_error_log_line, normalize_log_template
from src.agent.telemetry_localizer import localize_from_telemetry

HF_BASE = "https://huggingface.co/datasets/phamquiluan/RCAEval/resolve/main"
DATA_DIR = Path("data/external/rcaeval")
CASES_DIR = DATA_DIR / "cases"
INDEX_PATH = DATA_DIR / "cases.parquet"
REPORT_PATH = Path("docs/RCAEVAL_BENCHMARK.md")
RESULTS_PATH = Path("data/incident_factory/rcaeval_results.json")

DATASET = "RE1-OB"
REPETITION = 1
FAULT_ORDER = ("cpu", "mem", "delay", "loss", "disk")
NON_SERVICE_ENTITIES = {"PassthroughCluster", "frontend-external", "main"}
METRIC_SUFFIXES = (
    "_latency-90",
    "_latency-50",
    "_latency",
    "_error",
    "_cpu",
    "_mem",
    "_load",
    "_workload",
)


def _require_pandas() -> Any:
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(
            "RCAEval evaluation requires pandas and pyarrow. "
            "Install them with: pip install pandas pyarrow"
        ) from exc
    return pd


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    print(f"Downloading {url} -> {dest}")
    curl_bin = shutil.which("curl") or shutil.which("curl.exe")
    if curl_bin:
        proc = subprocess.run(
            [
                curl_bin,
                "-L",
                "--fail",
                "--retry",
                "3",
                "--retry-delay",
                "2",
                "--connect-timeout",
                "20",
                "--max-time",
                "180",
                "-sS",
                "-o",
                str(dest),
                url,
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
            return
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"curl download failed ({proc.returncode}) for {url}: {proc.stderr.strip()[:200]}")
    request = urllib.request.Request(url, headers={"User-Agent": "incident-triage-agent/rcaeval-eval"})
    with urllib.request.urlopen(request, timeout=180) as response, dest.open("wb") as handle:
        handle.write(response.read())


def _ensure_index() -> Path:
    _download(f"{HF_BASE}/cases.parquet", INDEX_PATH)
    return INDEX_PATH


def _ensure_case(
    case_id: str,
    *,
    with_traces: bool = False,
    has_traces: bool = False,
    with_logs: bool = False,
    has_logs: bool = False,
) -> Path:
    case_dir = CASES_DIR / case_id
    _download(f"{HF_BASE}/{case_id}/metrics.parquet", case_dir / "metrics.parquet")
    _download(f"{HF_BASE}/{case_id}/inject_time.txt", case_dir / "inject_time.txt")
    cache_path = DATA_DIR / "cache" / f"{case_id}_traces.json"
    if with_traces and has_traces and not cache_path.exists():
        _download(f"{HF_BASE}/{case_id}/traces.parquet", case_dir / "traces.parquet")
    log_cache_path = DATA_DIR / "cache" / f"{case_id}_logs.json"
    if with_logs and has_logs and not log_cache_path.exists():
        _download(f"{HF_BASE}/{case_id}/logs.parquet", case_dir / "logs.parquet")
    return case_dir


def logs_to_summary(
    logs_df: Any,
    inject_time: int,
) -> dict[str, dict[str, dict[str, list[int]]]]:
    """Extract per-service 1-second ``error_rate_series`` and ``novel_template_series``.

    Matches the verified RCAEval RE2/RE3 3-column schema: ``timestamp`` (epoch seconds),
    ``container_name``, ``message``. Never reads ``root_cause.txt``.
    """
    required = {"timestamp", "container_name", "message"}
    if logs_df is None or logs_df.empty or not required.issubset(set(logs_df.columns)):
        return {}

    non_svc = {name.lower() for name in NON_SERVICE_ENTITIES} | {"", "nan", "none", "<na>"}
    work = logs_df[["timestamp", "container_name", "message"]].copy()
    work["timestamp"] = work["timestamp"].astype("float64")
    work = work.dropna(subset=["timestamp", "container_name", "message"])
    if work.empty:
        return {}
    work["sec"] = work["timestamp"].astype("int64")
    work["svc"] = work["container_name"].astype(str).str.strip().str.lower()
    work = work[~work["svc"].isin(non_svc)]
    if work.empty:
        return {}

    before_df = work[work["sec"] < inject_time]
    during_df = work[work["sec"] >= inject_time]
    if before_df.empty or during_df.empty:
        return {}

    min_before = int(before_df["sec"].min())
    max_during = int(during_df["sec"].max())
    # Guard against malformed wide epoch ranges while keeping normal ~15-30 min cases dense.
    if (inject_time - min_before) <= 86_400 and (max_during - inject_time + 1) <= 86_400:
        n_before = inject_time - min_before
        n_during = max_during - inject_time + 1
        dense = True
    else:
        before_secs = sorted(before_df["sec"].unique().tolist())
        during_secs = sorted(during_df["sec"].unique().tolist())
        before_idx = {s: i for i, s in enumerate(before_secs)}
        during_idx = {s: i for i, s in enumerate(during_secs)}
        n_before = len(before_secs)
        n_during = len(during_secs)
        dense = False

    def _slot_before(sec: int) -> int:
        return (sec - min_before) if dense else before_idx[sec]

    def _slot_during(sec: int) -> int:
        return (sec - inject_time) if dense else during_idx[sec]

    before_templates: dict[str, set[str]] = {}
    err_before: dict[str, list[int]] = {}
    err_during: dict[str, list[int]] = {}
    novel_during: dict[str, list[int]] = {}

    for svc, sec, msg in before_df[["svc", "sec", "message"]].itertuples(index=False, name=None):
        svc_s = str(svc)
        msg_s = str(msg)
        tpl = normalize_log_template(msg_s)
        if tpl:
            before_templates.setdefault(svc_s, set()).add(tpl)
        if is_error_log_line(msg_s):
            bucket = err_before.setdefault(svc_s, [0] * n_before)
            bucket[_slot_before(int(sec))] += 1

    for svc, sec, msg in during_df[["svc", "sec", "message"]].itertuples(index=False, name=None):
        svc_s = str(svc)
        msg_s = str(msg)
        idx = _slot_during(int(sec))
        if is_error_log_line(msg_s):
            bucket = err_during.setdefault(svc_s, [0] * n_during)
            bucket[idx] += 1
        tpl = normalize_log_template(msg_s)
        seen = before_templates.get(svc_s)
        if tpl and seen and tpl not in seen:
            nbucket = novel_during.setdefault(svc_s, [0] * n_during)
            nbucket[idx] += 1

    zero_before = [0] * n_before
    zero_during = [0] * n_during
    anomalies: dict[str, dict[str, dict[str, list[int]]]] = {}
    all_svcs = sorted(set(err_before) | set(err_during) | set(novel_during))
    for svc_s in all_svcs:
        entry: dict[str, dict[str, list[int]]] = {}
        if svc_s in err_before or svc_s in err_during:
            entry["error_rate_series"] = {
                "before": err_before.get(svc_s, zero_before),
                "during": err_during.get(svc_s, zero_during),
            }
        if svc_s in novel_during:
            entry["novel_template_series"] = {
                "before": zero_before,
                "during": novel_during[svc_s],
            }
        if entry:
            anomalies[svc_s] = entry
    return anomalies


def traces_to_summary(
    traces_df: Any,
    inject_time: int,
) -> tuple[dict[str, dict[str, dict[str, list[float]]]], dict[str, list[str]]]:
    """Vectorized extraction of 1-second self-time/error series and caller->callee call graph.

    Matches the verified RCAEval RE2 11-column schema: ``spanID``, ``parentSpanID``,
    ``serviceName``, ``startTimeMillis``, ``duration`` (microseconds), ``statusCode``.
    """
    required = {"spanID", "parentSpanID", "serviceName", "startTimeMillis", "duration"}
    if traces_df is None or traces_df.empty or not required.issubset(set(traces_df.columns)):
        return {}, {}

    cols = ["spanID", "parentSpanID", "serviceName", "startTimeMillis", "duration"]
    has_status = "statusCode" in traces_df.columns
    if has_status:
        cols.append("statusCode")
    work = traces_df[cols].copy()
    work["serviceName"] = work["serviceName"].astype(str).str.strip().str.lower()
    work = work[~work["serviceName"].isin({"", "nan", "none", "<na>", "passthroughcluster", "frontend-external", "main"})]
    if work.empty:
        return {}, {}

    work["spanID"] = work["spanID"].astype(str)
    work["parentSpanID"] = work["parentSpanID"].fillna("").astype(str)
    work["duration"] = work["duration"].astype(float).clip(lower=0.0)
    work["sec"] = (work["startTimeMillis"].astype(float) // 1000.0).astype("int64")

    # Exclusive self-time via vectorized parent->child duration subtraction (clamped >= 0).
    child_dur = work[work["parentSpanID"] != ""].groupby("parentSpanID", sort=False)["duration"].sum()
    work["child_dur"] = work["spanID"].map(child_dur).fillna(0.0)
    work["self_time"] = (work["duration"] - work["child_dur"]).clip(lower=0.0)

    # Directed caller -> callee service graph (exclude self-loops and missing parents).
    span_svc = work[["spanID", "serviceName"]].drop_duplicates("spanID").set_index("spanID")["serviceName"]
    edges_df = work[work["parentSpanID"] != ""][["parentSpanID", "serviceName"]].copy()
    edges_df["caller"] = edges_df["parentSpanID"].map(span_svc)
    edges_df = edges_df.dropna(subset=["caller"])
    edges_df = edges_df[edges_df["caller"] != edges_df["serviceName"]]
    graph_sets: dict[str, set[str]] = {}
    for caller, callee in edges_df[["caller", "serviceName"]].drop_duplicates().itertuples(index=False):
        graph_sets.setdefault(str(caller), set()).add(str(callee))
    trace_graph = {k: sorted(v) for k, v in sorted(graph_sets.items())}

    # Bucket self-time into 1-second averages split at inject_time (matching metrics resolution).
    sec_agg = work.groupby(["serviceName", "sec"], sort=False)["self_time"].mean().reset_index()
    anomalies: dict[str, dict[str, dict[str, list[float]]]] = {}
    for svc, grp in sec_agg.groupby("serviceName", sort=False):
        before_vals = grp[grp["sec"] < inject_time]["self_time"].round(2).tolist()
        during_vals = grp[grp["sec"] >= inject_time]["self_time"].round(2).tolist()
        if before_vals and during_vals:
            anomalies[str(svc)] = {"self_time_series": {"before": before_vals, "during": during_vals}}

    if has_status:
        status_valid = work["statusCode"].dropna()
        if not status_valid.empty:
            err_work = work.loc[status_valid.index, ["serviceName", "sec", "statusCode"]].copy()
            err_work["is_err"] = (err_work["statusCode"].astype(float) > 0.0).astype(float)
            err_agg = err_work.groupby(["serviceName", "sec"], sort=False)["is_err"].mean().reset_index()
            for svc, grp in err_agg.groupby("serviceName", sort=False):
                before_vals = grp[grp["sec"] < inject_time]["is_err"].round(4).tolist()
                during_vals = grp[grp["sec"] >= inject_time]["is_err"].round(4).tolist()
                if before_vals and during_vals:
                    anomalies.setdefault(str(svc), {})["error_series"] = {
                        "before": before_vals,
                        "during": during_vals,
                    }

    return anomalies, trace_graph


def _parse_metric_column(column: str) -> tuple[str | None, str | None]:
    for suffix in METRIC_SUFFIXES:
        if column.endswith(suffix):
            return column[: -len(suffix)], suffix[1:]
    return None, None


def _service_metric_map(df: Any) -> dict[str, dict[str, str]]:
    mapping: dict[str, dict[str, str]] = {}
    for column in df.columns:
        if column == "time":
            continue
        service, metric = _parse_metric_column(str(column))
        if not service or metric is None or service in NON_SERVICE_ENTITIES:
            continue
        mapping.setdefault(service, {})[metric] = str(column)
    return mapping


def case_to_telemetry_delta(df: Any, inject_time: int) -> dict[str, Any]:
    """Convert one RCAEval case's raw metrics into our telemetry_delta shape.

    Mapping (documented in docs/RCAEVAL_BENCHMARK.md):
    - ``{service}_latency`` (cpu/mem cases) -> ``dep_avg_latency_ms`` (mean during, ms).
    - ``{service}_latency-90`` (delay/loss/disk cases) -> ``dep_p99_latency_ms`` (tail proxy).
    - ``{service}_latency-50`` (delay/loss/disk cases) -> ``dep_avg_latency_ms`` (median proxy).
    - ``{service}_error`` -> positive mean delta -> ``dep_errors_delta``.
    - before-incident mean latency -> ``baseline_latency_ms``.
    - pseudo-entities (``PassthroughCluster``, ``frontend-external``, ``main``) are excluded.
    """
    before = df[df["time"] < inject_time]
    during = df[df["time"] >= inject_time]
    if before.empty or during.empty:
        raise ValueError("RCAEval case has no before/during rows around inject_time")

    dep_avg: dict[str, float] = {}
    dep_p99: dict[str, float] = {}
    dep_errors: dict[str, float] = {}
    baseline: dict[str, float] = {}
    service_metric_series: dict[str, dict[str, dict[str, list[float]]]] = {}

    for service, metrics in _service_metric_map(df).items():
        svc_metrics: dict[str, dict[str, list[float]]] = {}
        for m_name, column in metrics.items():
            b_vals = [float(v) for v in before[column].astype(float).dropna().tolist()]
            d_vals = [float(v) for v in during[column].astype(float).dropna().tolist()]
            if b_vals and d_vals:
                svc_metrics[m_name] = {"before": b_vals, "during": d_vals}
        if svc_metrics:
            service_metric_series[service] = svc_metrics

        if "latency" in metrics:
            column = metrics["latency"]
            base_series = before[column].astype(float).dropna()
            during_series = during[column].astype(float).dropna()
            if not base_series.empty and not during_series.empty:
                dep_avg[service] = float(during_series.mean() * 1000.0)
                baseline[service] = float(base_series.mean() * 1000.0)
        elif "latency-90" in metrics:
            column = metrics["latency-90"]
            base_series = before[column].astype(float).dropna()
            during_series = during[column].astype(float).dropna()
            if not base_series.empty and not during_series.empty:
                dep_p99[service] = float(during_series.mean() * 1000.0)
                baseline[service] = float(base_series.mean() * 1000.0)
            if "latency-50" in metrics:
                column50 = metrics["latency-50"]
                base50 = before[column50].astype(float).dropna()
                during50 = during[column50].astype(float).dropna()
                if not base50.empty and not during50.empty:
                    dep_avg[service] = float(during50.mean() * 1000.0)

        if "error" in metrics:
            column = metrics["error"]
            base_series = before[column].astype(float).dropna()
            during_series = during[column].astype(float).dropna()
            if not base_series.empty and not during_series.empty:
                delta = float(during_series.mean() - base_series.mean())
                if delta > 0:
                    dep_errors[service] = delta

    return {
        "dep_avg_latency_ms": dep_avg,
        "dep_p99_latency_ms": dep_p99,
        "dep_errors_delta": dep_errors,
        "baseline_latency_ms": baseline,
        "service_metric_series": service_metric_series,
        "app_up": 1.0,
    }


def _rank_zscore(df: Any, inject_time: int) -> list[tuple[str, float]]:
    """Classic graphless baseline: max per-metric z-score during vs before."""
    before = df[df["time"] < inject_time]
    during = df[df["time"] >= inject_time]
    scores: dict[str, float] = {}
    for service, metrics in _service_metric_map(df).items():
        for column in metrics.values():
            base_series = before[column].astype(float).dropna()
            during_series = during[column].astype(float).dropna()
            if base_series.empty or during_series.empty:
                continue
            base_mean = float(base_series.mean())
            base_std = float(base_series.std(ddof=0))
            during_max = float(during_series.max())
            if base_std > 1e-12:
                score = (during_max - base_mean) / base_std
            else:
                score = (during_max - base_mean) / (abs(base_mean) + 1e-9)
            if math.isfinite(score):
                scores[service] = max(scores.get(service, -math.inf), score)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _rank_relative_spike(df: Any, inject_time: int) -> list[tuple[str, float]]:
    """Classic graphless baseline: max relative spike per metric during vs before."""
    before = df[df["time"] < inject_time]
    during = df[df["time"] >= inject_time]
    scores: dict[str, float] = {}
    for service, metrics in _service_metric_map(df).items():
        for column in metrics.values():
            base_series = before[column].astype(float).dropna()
            during_series = during[column].astype(float).dropna()
            if base_series.empty or during_series.empty:
                continue
            base_mean = float(base_series.mean())
            during_max = float(during_series.max())
            score = (during_max - base_mean) / (abs(base_mean) + 1e-9)
            if math.isfinite(score):
                scores[service] = max(scores.get(service, -math.inf), score)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def wilson_ci_95(hits: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = hits / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def _fmt_rate(hits: int, total: int) -> str:
    if total <= 0:
        return "0/0"
    return f"{hits}/{total} ({hits / total:.3f})"


def _fmt_ci(hits: int, total: int) -> str:
    low, high = wilson_ci_95(hits, total)
    return f"[{low:.3f}, {high:.3f}]"


def _load_slice(
    dataset: str = DATASET,
    *,
    repetition: int = REPETITION,
    with_traces: bool = False,
    with_logs: bool = False,
) -> list[dict[str, Any]]:
    pd = _require_pandas()
    index = pd.read_parquet(_ensure_index())
    selected = index[(index["dataset"] == dataset) & (index["repetition"] == repetition)]
    selected = selected.sort_values(["fault", "root_cause_service"])
    cases: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        case_id = str(row["case"])
        has_traces = bool(row.get("has_traces", False))
        has_logs = bool(row.get("has_logs", False))
        case_dir = _ensure_case(
            case_id,
            with_traces=with_traces,
            has_traces=has_traces,
            with_logs=with_logs,
            has_logs=has_logs,
        )
        cases.append(
            {
                "case": case_id,
                "fault": str(row["fault"]),
                "root_cause_service": str(row["root_cause_service"]),
                "metrics_path": case_dir / "metrics.parquet",
                "traces_path": case_dir / "traces.parquet",
                "logs_path": case_dir / "logs.parquet",
                "has_traces": has_traces,
                "has_logs": has_logs,
                "inject_time": int((case_dir / "inject_time.txt").read_text(encoding="utf-8").strip()),
            }
        )
    return cases


def _load_or_build_log_summary(
    case: dict[str, Any],
    *,
    pd: Any,
    drop_logs_after: bool = False,
    log_mode: str = "both",
) -> dict[str, dict[str, dict[str, list[int]]]]:
    if not case.get("has_logs"):
        return {}
    cache_path = DATA_DIR / "cache" / f"{case['case']}_logs.json"
    if cache_path.exists():
        anomalies = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        logs_path: Path = case["logs_path"]
        if not logs_path.exists():
            return {}
        ldf = pd.read_parquet(logs_path)
        anomalies = logs_to_summary(ldf, case["inject_time"])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(anomalies, separators=(",", ":")),
            encoding="utf-8",
        )
        if drop_logs_after:
            logs_path.unlink(missing_ok=True)
    if log_mode == "both":
        return anomalies
    keep_key = "error_rate_series" if log_mode == "error" else "novel_template_series"
    filtered: dict[str, dict[str, dict[str, list[int]]]] = {}
    for svc, series_map in anomalies.items():
        if isinstance(series_map, dict) and keep_key in series_map:
            filtered[svc] = {keep_key: series_map[keep_key]}
    return filtered


def _load_or_build_trace_summary(
    case: dict[str, Any],
    *,
    pd: Any,
    drop_traces_after: bool = False,
) -> tuple[dict[str, dict[str, dict[str, list[float]]]], dict[str, list[str]]]:
    if not case.get("has_traces"):
        return {}, {}
    cache_path = DATA_DIR / "cache" / f"{case['case']}_traces.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return cached.get("anomalies") or {}, cached.get("graph") or {}
    traces_path: Path = case["traces_path"]
    if not traces_path.exists():
        return {}, {}
    tdf = pd.read_parquet(traces_path)
    anomalies, graph = traces_to_summary(tdf, case["inject_time"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"anomalies": anomalies, "graph": graph}, separators=(",", ":")),
        encoding="utf-8",
    )
    if drop_traces_after:
        traces_path.unlink(missing_ok=True)
    return anomalies, graph


def _evaluate(
    dataset: str = DATASET,
    *,
    repetition: int = REPETITION,
    with_traces: bool = False,
    drop_traces_after: bool = False,
    with_logs: bool = False,
    drop_logs_after: bool = False,
    log_mode: str = "both",
    log_scoring: str = "poisson_wald",
    fusion_mode: str = "additive",
) -> tuple[list[dict[str, Any]], list[str]]:
    pd = _require_pandas()
    cases = _load_slice(dataset, repetition=repetition, with_traces=with_traces, with_logs=with_logs)
    if not cases:
        raise RuntimeError(f"No RCAEval cases found for {dataset} repetition={repetition}")

    counts = Counter(case["root_cause_service"] for case in cases)
    constant_rank = [service for service, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]
    constant_top1 = constant_rank[0]
    constant_top3 = constant_rank[:3]

    rows: list[dict[str, Any]] = []
    for case in cases:
        df = pd.read_parquet(case["metrics_path"])
        inject_time = case["inject_time"]
        telemetry = case_to_telemetry_delta(df, inject_time)
        if with_traces:
            trace_anomalies, trace_graph = _load_or_build_trace_summary(
                case,
                pd=pd,
                drop_traces_after=drop_traces_after,
            )
            if trace_anomalies:
                telemetry["service_trace_anomalies"] = trace_anomalies
                telemetry["trace_graph"] = trace_graph
        if with_logs:
            log_anomalies = _load_or_build_log_summary(
                case,
                pd=pd,
                drop_logs_after=drop_logs_after,
                log_mode=log_mode,
            )
            if log_anomalies:
                telemetry["service_log_anomalies"] = log_anomalies
        localization = localize_from_telemetry(
            telemetry,
            log_scoring=log_scoring,
            fusion_mode=fusion_mode,
        )
        z_rank = _rank_zscore(df, inject_time)
        rel_rank = _rank_relative_spike(df, inject_time)
        gt = case["root_cause_service"]
        z_top3 = [service for service, _ in z_rank[:3]]
        rel_top3 = [service for service, _ in rel_rank[:3]]
        loc_top3 = list(localization.top_candidates[:3]) or ([localization.root_service] if localization.root_service else [])
        rows.append(
            {
                "case": case["case"],
                "fault": case["fault"],
                "root_cause_service": gt,
                "localizer_prediction": localization.root_service,
                "localizer_top3": loc_top3,
                "localizer_reason": localization.reason,
                "localizer_top1_hit": localization.root_service == gt,
                "localizer_top3_hit": gt in loc_top3,
                "constant_top1_hit": constant_top1 == gt,
                "constant_top3_hit": gt in constant_top3,
                "zscore_top1_hit": z_top3[0] == gt,
                "zscore_top3_hit": gt in z_top3,
                "zscore_top3": z_top3,
                "relative_spike_top1_hit": rel_top3[0] == gt,
                "relative_spike_top3_hit": gt in rel_top3,
                "relative_spike_top3": rel_top3,
            }
        )
    return rows, constant_top3


def _aggregate(rows: list[dict[str, Any]], key: str) -> tuple[int, int]:
    return sum(1 for row in rows if row[key]), len(rows)


def _write_report(rows: list[dict[str, Any]], constant_top3: list[str]) -> None:
    methods = [
        ("Our localizer (`localize_from_telemetry`)", "localizer_top1_hit", None),
        ("Constant (most frequent service)", "constant_top1_hit", "constant_top3_hit"),
        ("Max z-score per metric (graphless)", "zscore_top1_hit", "zscore_top3_hit"),
        ("Max relative spike per metric (graphless)", "relative_spike_top1_hit", "relative_spike_top3_hit"),
    ]

    overall_lines = [
        "| Method | Top-1 | Top-1 Wilson 95% CI | Top-3 | Top-3 Wilson 95% CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, top1_key, top3_key in methods:
        top1_hits, total = _aggregate(rows, top1_key)
        if top3_key is None:
            top3_cell = "N/A (single prediction)"
            top3_ci = "N/A"
        else:
            top3_hits, _ = _aggregate(rows, top3_key)
            top3_cell = _fmt_rate(top3_hits, total)
            top3_ci = _fmt_ci(top3_hits, total)
        overall_lines.append(
            f"| {label} | {_fmt_rate(top1_hits, total)} | {_fmt_ci(top1_hits, total)} | {top3_cell} | {top3_ci} |"
        )

    faults = [fault for fault in FAULT_ORDER if any(row["fault"] == fault for row in rows)]
    faults += sorted({row["fault"] for row in rows} - set(faults))

    top1_lines = [
        "| Fault | n | Localizer | Constant | Max z-score | Max relative spike |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    top3_lines = [
        "| Fault | n | Constant | Max z-score | Max relative spike |",
        "|---|---:|---:|---:|---:|",
    ]
    for fault in faults:
        subset = [row for row in rows if row["fault"] == fault]
        n = len(subset)
        top1_cells = []
        for _, top1_key, _ in methods:
            hits, _ = _aggregate(subset, top1_key)
            top1_cells.append(_fmt_rate(hits, n))
        top1_lines.append(f"| `{fault}` | {n} | " + " | ".join(top1_cells) + " |")

        top3_cells = []
        for _, _, top3_key in methods[1:]:
            hits, _ = _aggregate(subset, top3_key)
            top3_cells.append(_fmt_rate(hits, n))
        top3_lines.append(f"| `{fault}` | {n} | " + " | ".join(top3_cells) + " |")

    case_lines = [
        "| Case | Fault | GT root cause | Localizer prediction | Localizer reason | Z-score Top-3 | Z-score Top-3 hit |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        case_lines.append(
            f"| `{row['case']}` | `{row['fault']}` | `{row['root_cause_service']}` | "
            f"`{row['localizer_prediction']}` | `{row['localizer_reason']}` | "
            f"`{', '.join(row['zscore_top3'])}` | `{row['zscore_top3_hit']}` |"
        )

    localizer_hits, total = _aggregate(rows, "localizer_top1_hit")
    zscore_hits, _ = _aggregate(rows, "zscore_top1_hit")
    zscore_top3_hits, _ = _aggregate(rows, "zscore_top3_hit")
    constant_hits, _ = _aggregate(rows, "constant_top1_hit")

    lines = [
        "# RCAEval Benchmark Report (RE1-OB, 25 real cases)",
        "",
        "**Source:** public `phamquiluan/RCAEval` benchmark "
        "(GitHub: https://github.com/phamquiluan/RCAEval, "
        "HuggingFace dataset: https://huggingface.co/datasets/phamquiluan/RCAEval).",
        "**License:** MIT (repository `LICENSE` and HuggingFace dataset card).",
        "**Slice:** `RE1-OB` (Online Boutique), `repetition == 1`, "
        f"`n={total}` real cases = 5 root-cause services × 5 fault types "
        "(`cpu`, `mem`, `delay`, `loss`, `disk`), one repetition per service/fault pair.",
        "**Raw data:** downloaded to `data/external/rcaeval/` (gitignored; not committed).",
        "**Localizer:** `src/agent/telemetry_localizer.py` unchanged; zero new runbooks; zero threshold tuning.",
        "",
        "## Reproducing",
        "",
        "```bash",
        "pip install pandas pyarrow  # optional evaluation dependencies",
        "PYTHONPATH=/tmp/opencode/pylibs:. python3 scripts/eval_rcaeval.py",
        "```",
        "",
        "The script downloads `cases.parquet` and the 25 selected `metrics.parquet` / `inject_time.txt` files "
        "from HuggingFace into `data/external/rcaeval/` if they are missing, then writes this report and "
        "`data/incident_factory/rcaeval_results.json`.",
        "",
        "## Adapter mapping (`telemetry_delta`)",
        "",
        "- Split each case at `inject_time`: `before` = `time < inject_time`, `during` = `time >= inject_time`.",
        "- `{service}_latency` (cpu/mem cases) -> `dep_avg_latency_ms` (mean during, converted seconds -> ms).",
        "- `{service}_latency-90` (delay/loss/disk cases) -> `dep_p99_latency_ms` (tail-latency proxy, mean during, ms).",
        "- `{service}_latency-50` (delay/loss/disk cases) -> `dep_avg_latency_ms` (median proxy, mean during, ms).",
        "- `{service}_error` -> positive mean delta (`during - before`) -> `dep_errors_delta`.",
        "- Before-incident mean latency -> `baseline_latency_ms`; `app_up = 1.0`.",
        "- Pseudo-entities `PassthroughCluster`, `frontend-external`, `main` are excluded from the candidate set.",
        "- The localizer returns a single service, so its Top-3 is honestly reported as `N/A`.",
        "",
        "## Overall Results",
        "",
        *overall_lines,
        "",
        "## Results by Fault Type (Top-1)",
        "",
        *top1_lines,
        "",
        "## Results by Fault Type (Top-3, baselines only)",
        "",
        *top3_lines,
        "",
        "## Per-Case Results",
        "",
        *case_lines,
        "",
        "## Honest Conclusions",
        "",
        f"- Our RED/USE localizer gets **{_fmt_rate(localizer_hits, total)} Top-1** "
        f"(Wilson 95% CI `{_fmt_ci(localizer_hits, total)}`) on this external slice. "
        f"The constant most-frequent baseline gets {_fmt_rate(constant_hits, total)} "
        f"(equal to the uniform-random expectation on this balanced 5-service slice), and the graphless "
        f"max z-score baseline gets **{_fmt_rate(zscore_hits, total)} Top-1** / "
        f"**{_fmt_rate(zscore_top3_hits, total)} Top-3**.",
        "- This is an honest negative result: the localizer was built for RED/USE dependency deltas "
        "(`dep_errors_delta`, `dep_avg_latency_ms`, `dep_p99_latency_ms`, `dep_inflight`, `app_up`, `probe_status`), "
        "not for general per-service metric anomaly detection. RCAEval RE1-OB includes CPU/memory/disk faults "
        "that have no dedicated field in `telemetry_delta`, and service-level latency is dominated by the entry "
        "service `frontend`; the localizer picks the largest absolute latency/error rather than the largest "
        "per-metric anomaly.",
        "- The z-score baseline uses all raw metric columns (CPU, memory, latency, errors, load) and therefore "
        "wins on this benchmark. No localizer logic, thresholds, or runbooks were changed to improve the score.",
        "- Limitations: `n=25`, one system (Online Boutique), one repetition per service/fault pair, metric-only "
        "RE1-OB slice, and a fixed adapter mapping. Wilson 95% intervals are wide, especially per fault type "
        "(`n=5`). Results are not directly comparable to the RCAEval paper's baselines, which use their own "
        "preprocessing and metric selection.",
        "",
        "## Constant Baseline Detail",
        "",
        f"Most frequent service in the slice: `{constant_top3[0]}` (tie-break alphabetical); "
        f"constant Top-3: `{', '.join(constant_top3)}`.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default=DATASET,
        choices=(
            "RE1-OB",
            "RE1-SS",
            "RE1-TT",
            "RE2-OB",
            "RE2-SS",
            "RE2-TT",
            "RE3-OB",
            "RE3-SS",
            "RE3-TT",
        ),
    )
    parser.add_argument("--repetition", type=int, default=REPETITION, choices=(1, 2, 3))
    parser.add_argument("--with-traces", action="store_true")
    parser.add_argument("--drop-traces-after", action="store_true")
    parser.add_argument("--with-logs", action="store_true")
    parser.add_argument("--drop-logs-after", action="store_true")
    parser.add_argument("--log-mode", default="both", choices=("both", "error", "novel"))
    parser.add_argument("--log-scoring", default="poisson_wald", choices=("poisson_wald", "unit_floor", "legacy"))
    parser.add_argument("--fusion-mode", default="additive", choices=("additive", "confidence_gated"))
    parser.add_argument("--output-tag", default="")
    parser.add_argument("--no-write-report", action="store_true")
    args = parser.parse_args()
    rows, constant_top3 = _evaluate(
        args.dataset,
        repetition=args.repetition,
        with_traces=args.with_traces,
        drop_traces_after=args.drop_traces_after,
        with_logs=args.with_logs,
        drop_logs_after=args.drop_logs_after,
        log_mode=args.log_mode,
        log_scoring=args.log_scoring,
        fusion_mode=args.fusion_mode,
    )
    suffix_parts = [args.dataset.lower()]
    if args.repetition != 1:
        suffix_parts.append(f"rep{args.repetition}")
    if args.with_traces:
        suffix_parts.append("traces")
    if args.with_logs:
        suffix_parts.append("logs" if args.log_mode == "both" else f"logs_{args.log_mode}")
    if args.log_scoring != "poisson_wald":
        suffix_parts.append(args.log_scoring)
    if args.fusion_mode != "additive":
        suffix_parts.append(args.fusion_mode)
    if args.output_tag:
        suffix_parts.append(args.output_tag)
    out_json = (
        RESULTS_PATH
        if (
            args.dataset == "RE1-OB"
            and args.repetition == 1
            and not args.with_traces
            and not args.with_logs
            and args.log_scoring == "poisson_wald"
            and args.fusion_mode == "additive"
            and not args.output_tag
        )
        else RESULTS_PATH.with_name(f"rcaeval_{'_'.join(suffix_parts)}_results.json")
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if (
        args.dataset == "RE1-OB"
        and args.repetition == 1
        and not args.with_traces
        and not args.with_logs
        and args.log_scoring == "poisson_wald"
        and args.fusion_mode == "additive"
        and not args.output_tag
        and not args.no_write_report
    ):
        _write_report(rows, constant_top3)

    total = len(rows)
    tag = (
        f"{args.dataset} rep={args.repetition} traces={args.with_traces}"
        f" logs={args.with_logs}({args.log_mode},{args.log_scoring},{args.fusion_mode})"
    )
    print(f"RCAEval {tag} slice: n={total}")
    for label, key in (
        ("localizer Top-1", "localizer_top1_hit"),
        ("localizer Top-3", "localizer_top3_hit"),
        ("constant Top-1", "constant_top1_hit"),
        ("max z-score Top-1", "zscore_top1_hit"),
        ("max z-score Top-3", "zscore_top3_hit"),
        ("max relative spike Top-1", "relative_spike_top1_hit"),
        ("max relative spike Top-3", "relative_spike_top3_hit"),
    ):
        hits, _ = _aggregate(rows, key)
        print(f"  {label:<28}: {_fmt_rate(hits, total)}  CI {_fmt_ci(hits, total)}")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
