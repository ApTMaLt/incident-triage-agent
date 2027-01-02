"""Deterministic L1 root-service localizer driven by RED/USE telemetry deltas and topology."""

import math
import time
from dataclasses import dataclass
from typing import Any

from src.agent.log_localizer import combine_multimodal_scores, compute_log_zscores, summarize_log_entries
from src.agent.trace_localizer import combine_metric_and_trace_scores, compute_trace_zscores
from src.core.config import settings
from src.core.sanitizer import sanitize_log
from src.mining.process_miner import process_miner

DEFAULT_ZSCORE_THRESHOLD = 3.0


@dataclass(frozen=True)
class TelemetryLocalization:
    """Structured L1 localization decision backed by concrete telemetry evidence."""

    root_service: str | None
    reason: str
    evidence: str
    top_candidates: tuple[str, ...] = ()


def compute_metric_zscores(
    service_metric_series: dict[str, dict[str, dict[str, list[float]]]],
    *,
    min_zscore: float = DEFAULT_ZSCORE_THRESHOLD,
) -> list[tuple[str, float, str]]:
    """Rank services by log-dampened multi-metric anomaly sum (``sum(log1p(z))`` for ``z >= min_zscore``).

    Expects ``{service: {metric_name: {"before": [...], "during": [...]}}}``.
    Using ``log1p(z)`` across all anomalous metrics prevents a single near-constant counter blip
    (``std_b == 0`` hitting the variance floor) from drowning out genuine multi-metric spikes on
    the root service, with zero dataset- or service-specific rules and no extra thresholds.
    """
    scored: list[tuple[str, float, str]] = []
    for raw_svc, metrics in service_metric_series.items():
        svc = _normalize_service_name(raw_svc)
        if not svc or not isinstance(metrics, dict):
            continue
        logsum = 0.0
        best_z = -1.0
        best_metric = ""
        for metric_name, windows in metrics.items():
            if not isinstance(windows, dict):
                continue
            before_vals = [float(v) for v in (windows.get("before") or []) if math.isfinite(float(v))]
            during_vals = [float(v) for v in (windows.get("during") or []) if math.isfinite(float(v))]
            if not before_vals or not during_vals:
                continue
            mean_b = sum(before_vals) / len(before_vals)
            mean_d = sum(during_vals) / len(during_vals)
            delta = mean_d - mean_b
            if delta <= 0.0:
                continue
            var_b = sum((v - mean_b) ** 2 for v in before_vals) / len(before_vals)
            std_b = math.sqrt(var_b)
            # Safe variance floor avoids division-by-zero on steady baseline counters.
            scale = max(std_b, abs(mean_b) * 1e-3, 1e-6)
            z = abs(delta) / scale
            if z >= min_zscore:
                logsum += math.log1p(z)
                if z > best_z:
                    best_z = z
                    best_metric = str(metric_name)
        if logsum > 0.0:
            scored.append((svc, round(logsum, 3), best_metric))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored


def _is_latency_anomalous(
    dep: str,
    ms: float,
    latency_thr: float,
    baselines: dict[str, float],
    multiplier: float,
) -> bool:
    base = baselines.get(dep)
    if base is not None and ms >= base * multiplier:
        return True
    return ms >= latency_thr


def _normalize_service_name(name: str) -> str:
    low = name.strip().lower()
    if low in {"postgres", "pg", "psycopg"}:
        return "postgresql"
    return low


def localize_from_telemetry(
    telemetry: dict[str, Any] | None,
    *,
    fallback_service: str | None = None,
    slo_latency_threshold_ms: float | None = None,
    baseline_latency_ms: dict[str, float] | None = None,
    log_scoring: str = "poisson_wald",
    fusion_mode: str = "additive",
) -> TelemetryLocalization:
    """Localize root service from per-dependency RED/USE metrics (zero scenario-specific rules).

    Priority order (mirrors standard SRE golden-signal triage):
    1. Outbound dependency error counter delta (`dep_errors_delta`).
    2. Outbound dependency latency spike (above configured SLO threshold or baseline multiplier).
    3. Stuck in-flight dependency call (`dep_inflight > 0`, e.g., DB row lock before timeout).
    4. Backend process down / unscrapeable (`app_up == 0`).
    5. Edge HTTP 4xx/5xx with healthy dependencies (`probe_status >= 400` -> `nginx`).
    """
    if not telemetry:
        return TelemetryLocalization(root_service=fallback_service, reason="no_telemetry", evidence="")

    latency_thr = (
        slo_latency_threshold_ms
        if slo_latency_threshold_ms is not None
        else settings.slo_latency_threshold_ms
    )
    multiplier = settings.slo_latency_baseline_multiplier
    baselines = {
        _normalize_service_name(k): float(v)
        for k, v in (baseline_latency_ms or telemetry.get("baseline_latency_ms") or {}).items()
        if float(v) > 0
    }

    dep_errors: dict[str, float] = {
        _normalize_service_name(k): float(v)
        for k, v in (telemetry.get("dep_errors_delta") or {}).items()
        if float(v) > 0
    }
    dep_latency: dict[str, float] = {
        _normalize_service_name(k): float(v)
        for k, v in (telemetry.get("dep_avg_latency_ms") or {}).items()
        if float(v) > 0
    }
    dep_inflight: dict[str, float] = {
        _normalize_service_name(k): float(v)
        for k, v in (telemetry.get("dep_inflight") or {}).items()
        if float(v) > 0
    }
    app_up = telemetry.get("app_up", 1.0)
    probe_status = telemetry.get("probe_status")

    # 0. Gateway / edge down observable via Prometheus blackbox/nginx probe.
    nginx_up = telemetry.get("nginx_up")
    if nginx_up is not None and float(nginx_up) == 0.0 and (app_up is None or float(app_up) > 0.0):
        return TelemetryLocalization(
            root_service="nginx",
            reason="edge_down",
            evidence="nginx_up=0.0, app_up=1.0",
        )

    dep_retries: dict[str, float] = {
        _normalize_service_name(k): float(v)
        for k, v in (telemetry.get("dep_retries_delta") or {}).items()
        if float(v) > 0
    }
    dep_p99: dict[str, float] = {
        _normalize_service_name(k): float(v)
        for k, v in (telemetry.get("dep_p99_latency_ms") or {}).items()
        if float(v) > 0
    }
    dep_onset: dict[str, float] = {
        _normalize_service_name(k): float(v)
        for k, v in (telemetry.get("dep_onset_ts") or {}).items()
        if v is not None
    }
    affected_services = sorted(str(s) for s in (telemetry.get("affected_services") or []) if s)
    blast_suffix = f", affected_services={affected_services}" if affected_services else ""

    # 1. Cascade earliest onset: include errors, retries, AND baseline-relative/p99 latency spikes.
    anomalous_deps = (
        set(dep_errors)
        | set(dep_retries)
        | {dep for dep, ms in dep_latency.items() if _is_latency_anomalous(dep, ms, latency_thr, baselines, multiplier)}
        | {dep for dep, ms in dep_p99.items() if _is_latency_anomalous(dep, ms, latency_thr, baselines, multiplier)}
    )
    onset_candidates = {dep: ts for dep, ts in dep_onset.items() if dep in anomalous_deps}
    if len(onset_candidates) >= 2:
        earliest_dep = min(onset_candidates, key=lambda dep: onset_candidates[dep])
        ordered = sorted(onset_candidates.items(), key=lambda pair: pair[1])
        if ordered[1][1] > ordered[0][1]:
            return TelemetryLocalization(
                root_service=earliest_dep,
                reason="cascade_earliest_onset",
                evidence=(
                    f"onset_order={[(d, round(t, 3)) for d, t in ordered]}, "
                    f"dep_errors_delta={dep_errors}{blast_suffix}"
                ),
                top_candidates=tuple(d for d, _ in ordered[:3]),
            )

    # 1b. Standardized multi-metric z-score anomaly detection (CPU, memory, disk, latency, error, load).
    metric_series = telemetry.get("service_metric_series")
    precomputed_z = telemetry.get("service_metric_anomalies")
    z_ranked: list[tuple[str, float, str]] = []
    if isinstance(precomputed_z, list) and precomputed_z:
        for item in precomputed_z:
            if isinstance(item, dict) and item.get("service"):
                z_val = float(item.get("zscore", 0.0))
                if z_val >= DEFAULT_ZSCORE_THRESHOLD:
                    z_ranked.append((_normalize_service_name(str(item["service"])), round(z_val, 3), str(item.get("metric") or "")))
        z_ranked.sort(key=lambda pair: (-pair[1], pair[0]))
    elif isinstance(metric_series, dict) and metric_series:
        z_ranked = compute_metric_zscores(metric_series)

    # Optional distributed-trace self-time & log anomaly layers (graceful fallback when omitted).
    trace_anomalies = telemetry.get("service_trace_anomalies")
    trace_graph = telemetry.get("trace_graph")
    log_anomalies = telemetry.get("service_log_anomalies")
    trace_ranked = compute_trace_zscores(trace_anomalies) if isinstance(trace_anomalies, dict) and trace_anomalies else []
    log_ranked = (
        compute_log_zscores(log_anomalies, log_scoring=log_scoring)
        if isinstance(log_anomalies, dict) and log_anomalies
        else []
    )
    if log_ranked:
        combined = combine_multimodal_scores(
            z_ranked,
            trace_ranked,
            log_ranked,
            trace_graph,
            fusion_mode=fusion_mode,
        )
        if combined:
            top_svc, _top_score, _top_label = combined[0]
            top3 = tuple(svc for svc, _, _ in combined[:3])
            summary = ", ".join(f"{s}:{m}={z:.2f}" for s, z, m in combined[:3])
            modalities = [m for m, flag in (("metric", bool(z_ranked)), ("trace", bool(trace_ranked)), ("log", True)) if flag]
            return TelemetryLocalization(
                root_service=top_svc,
                reason=f"multimodal_{'_'.join(modalities)}_anomaly",
                evidence=f"multimodal_top3=[{summary}]{blast_suffix}",
                top_candidates=top3,
            )
    if trace_ranked:
        combined = combine_metric_and_trace_scores(z_ranked, trace_ranked, trace_graph)
        if combined:
            top_svc, _top_score, _top_label = combined[0]
            top3 = tuple(svc for svc, _, _ in combined[:3])
            summary = ", ".join(f"{s}:{m}={z:.2f}" for s, z, m in combined[:3])
            return TelemetryLocalization(
                root_service=top_svc,
                reason="multimodal_trace_metric_anomaly" if z_ranked else "trace_self_time_anomaly",
                evidence=f"trace_metric_top3=[{summary}]{blast_suffix}",
                top_candidates=top3,
            )

    if z_ranked:
        top_svc, top_z, top_metric = z_ranked[0]
        top3 = tuple(svc for svc, _, _ in z_ranked[:3])
        summary = ", ".join(f"{s}:{m}={z:.2f}" for s, z, m in z_ranked[:3])
        return TelemetryLocalization(
            root_service=top_svc,
            reason="metric_zscore_anomaly",
            evidence=f"zscore_top3=[{summary}]{blast_suffix}",
            top_candidates=top3,
        )

    # 2. Dependency error counter delta (tie-break by avg latency, then deterministic name).
    if dep_errors:
        winner = max(
            dep_errors.keys(),
            key=lambda dep: (dep_errors[dep], dep_latency.get(dep, 0.0), dep == fallback_service),
        )
        return TelemetryLocalization(
            root_service=winner,
            reason="dep_errors_delta",
            evidence=f"dep_errors_delta={dep_errors}, dep_avg_latency_ms={dep_latency}{blast_suffix}",
        )

    # 3. Retry-masked anomaly (HTTP 200 and zero 5xx, but retries spiked).
    if dep_retries:
        winner = max(dep_retries, key=lambda dep: dep_retries[dep])
        return TelemetryLocalization(
            root_service=winner,
            reason="dep_retries_spike",
            evidence=f"dep_retries_delta={dep_retries}, probe_status={probe_status}{blast_suffix}",
        )

    # 4. Outbound dependency p99 tail-latency degradation (zero 5xx errors).
    p99_slow: dict[str, float] = {}
    p99_notes: list[str] = []
    for dep, ms in dep_p99.items():
        base = baselines.get(dep)
        effective_thr = max(latency_thr, base * multiplier) if base is not None else latency_thr
        if ms >= effective_thr:
            p99_slow[dep] = ms
            if base is not None:
                p99_notes.append(f"{dep}={ms:.1f}ms vs baseline={base:.1f}ms ({ms / base:.1f}x)")
    if p99_slow:
        winner = max(p99_slow, key=lambda dep: p99_slow[dep])
        ev = f"dep_p99_latency_ms={p99_slow}, slo_threshold_ms={latency_thr}{blast_suffix}"
        if p99_notes:
            ev += f", baseline_ratio=[{'; '.join(p99_notes)}]"
        return TelemetryLocalization(
            root_service=winner,
            reason="dep_p99_latency_spike",
            evidence=ev,
        )

    # 5. Outbound dependency average latency spike (configured SLO threshold or baseline * multiplier).
    slow_deps: dict[str, float] = {}
    baseline_notes: list[str] = []
    for dep, ms in dep_latency.items():
        base = baselines.get(dep)
        effective_thr = max(latency_thr, base * multiplier) if base is not None else latency_thr
        if ms >= effective_thr:
            slow_deps[dep] = ms
            if base is not None:
                baseline_notes.append(f"{dep}={ms:.1f}ms vs baseline={base:.1f}ms ({ms / base:.1f}x)")
    if slow_deps:
        winner = max(slow_deps, key=lambda dep: slow_deps[dep])
        ev = f"dep_avg_latency_ms={slow_deps}, slo_threshold_ms={latency_thr}{blast_suffix}"
        if baseline_notes:
            ev += f", baseline_ratio=[{'; '.join(baseline_notes)}]"
        return TelemetryLocalization(
            root_service=winner,
            reason="dep_latency_spike",
            evidence=ev,
        )

    # 6. Stuck in-flight dependency call (catches active DB row locks / hung calls before completion).
    if dep_inflight:
        winner = max(dep_inflight, key=lambda dep: dep_inflight[dep])
        return TelemetryLocalization(
            root_service=winner,
            reason="dep_inflight",
            evidence=f"dep_inflight={dep_inflight}{blast_suffix}",
        )

    # 7. Target application unreachable by Prometheus scraper (e.g., stopped/paused container).
    if app_up is not None and float(app_up) == 0.0:
        if len(affected_services) == 1:
            local_target = affected_services[0]
        elif fallback_service and fallback_service.lower() not in {"app", "api", "backend", "web", "unknown", "none"}:
            local_target = fallback_service
        else:
            local_target = "app"
        return TelemetryLocalization(
            root_service=local_target,
            reason="app_down",
            evidence=f"up=0.0{blast_suffix}",
        )

    # 5. Edge/proxy rejection (e.g., 413 Request Entity Too Large) with healthy backend & dependencies.
    if probe_status is not None and int(probe_status) >= 400:
        return TelemetryLocalization(
            root_service="nginx",
            reason="edge_http_error",
            evidence=f"probe_status={probe_status}, deps_healthy=true",
        )

    return TelemetryLocalization(
        root_service=fallback_service,
        reason="healthy_telemetry",
        evidence=f"app_up={app_up}, probe_status={probe_status}",
    )


def format_telemetry_context(
    telemetry: dict[str, Any] | None,
    localization: TelemetryLocalization,
) -> str:
    """Format compact structured telemetry summary for LLM prompt grounding."""
    if not telemetry:
        return ""
    upstream = (
        process_miner.get_upstream_dependencies(localization.root_service)
        if localization.root_service
        else []
    )
    parts = [
        f"Telemetry L1 localizer: service={localization.root_service or 'unknown'} (reason={localization.reason})",
    ]
    if localization.evidence:
        parts.append(f"Telemetry evidence: {localization.evidence}")
    if upstream:
        parts.append(f"Topology upstream dependencies: {', '.join(upstream)}")
    return "\n".join(parts)


def collect_live_prometheus_telemetry(
    prom_client: Any,
    lookback: str = "2m",
    probe_status: int | None = None,
) -> dict[str, Any] | None:
    """Query live PrometheusClient for per-dependency RED/USE signals (returns None if unset)."""
    if prom_client is None or not getattr(prom_client, "query", None):
        return None

    def _extract_by_label(query: str, label: str) -> dict[str, float] | None:
        res = prom_client.query(query)
        if res.get("status") != "ok":
            return None
        out: dict[str, float] = {}
        for item in res.get("series") or []:
            key = str((item.get("metric") or {}).get(label, "")).strip().lower()
            raw_val = item.get("value")
            scalar = raw_val[1] if isinstance(raw_val, list) and len(raw_val) >= 2 else raw_val
            if key and scalar is not None:
                try:
                    out[key] = float(scalar)
                except (TypeError, ValueError):
                    continue
        return out

    up_map = _extract_by_label("up", "job")
    if up_map is None:
        return None
    app_up = min(up_map.values()) if up_map else None
    dep_errors = _extract_by_label(f"sum by (dependency) (increase(shop_dependency_errors_total[{lookback}]))", "dependency") or {}
    lat_sum = _extract_by_label(f"sum by (dependency) (increase(shop_dependency_duration_seconds_sum[{lookback}]))", "dependency") or {}
    lat_cnt = _extract_by_label(f"sum by (dependency) (increase(shop_dependency_duration_seconds_count[{lookback}]))", "dependency") or {}
    dep_latency_ms = {
        dep: round((lat_sum[dep] / lat_cnt[dep]) * 1000.0, 1)
        for dep in lat_sum
        if lat_cnt.get(dep, 0.0) > 0
    }
    dep_inflight = _extract_by_label("sum by (dependency) (shop_dependency_in_flight)", "dependency") or {}
    return {
        "app_up": app_up,
        "probe_status": probe_status,
        "dep_errors_delta": {k: v for k, v in dep_errors.items() if v > 0},
        "dep_avg_latency_ms": dep_latency_ms,
        "dep_inflight": {k: v for k, v in dep_inflight.items() if v > 0},
    }


def collect_live_multimodal_telemetry(
    prom_client: Any = None,
    loki_client: Any = None,
    *,
    trace_client: Any = None,
    trace_services: list[str] | tuple[str, ...] | None = None,
    metric_queries: dict[str, str] | None = None,
    logql: str = '{service=~".+"}',
    service_label: str = "service",
    before_minutes: int = 10,
    during_minutes: int = 2,
    step: str | int = "15s",
    log_window_limit: int = 500,
    lookback: str = "2m",
    probe_status: int | None = None,
    now_ts: float | None = None,
    include_logs: bool | None = None,
) -> dict[str, Any] | None:
    """Collect live Prometheus RED/range metrics and opt-in Loki log anomaly summaries.

    Queries ``before`` and ``during`` Loki windows separately so an incident error burst
    never truncates the baseline window. Gracefully degrades when connectors are unset
    or return errors.
    """
    end_ts = float(now_ts if now_ts is not None else time.time())
    during_sec = max(60, int(during_minutes) * 60)
    before_sec = max(60, int(before_minutes) * 60)
    split_ts = int(end_ts - during_sec)
    start_ts = float(split_ts - before_sec)

    telemetry = collect_live_prometheus_telemetry(prom_client, lookback=lookback, probe_status=probe_status)
    if telemetry is None:
        telemetry = {}

    if prom_client is not None and getattr(prom_client, "query_range", None):
        queries = metric_queries or {
            "error_rate": f'sum by (service) (rate(shop_dependency_errors_total[{lookback}]))',
            "cpu": 'sum by (service) (rate(process_cpu_seconds_total[1m]))',
        }
        service_metric_series: dict[str, dict[str, dict[str, list[float]]]] = {}
        for metric_name, promql in queries.items():
            res = prom_client.query_range(promql, start=start_ts, end=end_ts, step=step)
            if not isinstance(res, dict) or res.get("status") != "ok":
                continue
            for item in res.get("series") or ():
                if not isinstance(item, dict):
                    continue
                labels = item.get("metric") or {}
                svc = _normalize_service_name(
                    str(labels.get(service_label) or labels.get("job") or labels.get("dependency") or "")
                )
                if not svc:
                    continue
                before_vals: list[float] = []
                during_vals: list[float] = []
                for pair in item.get("values") or ():
                    if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                        continue
                    try:
                        ts_v = float(pair[0])
                        val_v = float(pair[1])
                    except (TypeError, ValueError):
                        continue
                    if not (math.isfinite(ts_v) and math.isfinite(val_v)):
                        continue
                    if ts_v < split_ts:
                        before_vals.append(val_v)
                    else:
                        during_vals.append(val_v)
                if before_vals and during_vals:
                    service_metric_series.setdefault(svc, {})[metric_name] = {
                        "before": before_vals,
                        "during": during_vals,
                    }
        if service_metric_series:
            telemetry["service_metric_series"] = service_metric_series

    logs_enabled = settings.multimodal_live_logs_enabled if include_logs is None else bool(include_logs)
    if logs_enabled and loki_client is not None and getattr(loki_client, "query_window", None):
        start_ns = int(start_ts * 1_000_000_000)
        split_ns = int(split_ts * 1_000_000_000)
        end_ns = int(end_ts * 1_000_000_000)
        before_res = loki_client.query_window(logql, start_ns=start_ns, end_ns=split_ns, limit=log_window_limit)
        during_res = loki_client.query_window(logql, start_ns=split_ns, end_ns=end_ns, limit=log_window_limit)
        if (
            isinstance(before_res, dict)
            and before_res.get("status") == "ok"
            and isinstance(during_res, dict)
            and during_res.get("status") == "ok"
        ):
            entries: list[tuple[int, str, str]] = []
            for raw_entry in [*(before_res.get("logs") or ()), *(during_res.get("logs") or ())]:
                if not isinstance(raw_entry, dict):
                    continue
                labels = raw_entry.get("labels") or {}
                svc = str(
                    labels.get(service_label)
                    or labels.get("container_name")
                    or labels.get("container")
                    or labels.get("app")
                    or ""
                ).strip().lower()
                raw_ts_ns = raw_entry.get("timestamp_ns")
                line = raw_entry.get("line")
                if not svc or raw_ts_ns is None or line is None:
                    continue
                try:
                    ts_sec = int(int(str(raw_ts_ns)) // 1_000_000_000)
                except (TypeError, ValueError):
                    continue
                entries.append((ts_sec, svc, sanitize_log(str(line))))
            log_anomalies = summarize_log_entries(entries, split_ts)
            if log_anomalies:
                telemetry["service_log_anomalies"] = log_anomalies

    if trace_client is not None and getattr(trace_client, "query_traces", None):
        from src.connectors.traces import summarize_jaeger_traces

        target_svcs = [s for s in (trace_services or ()) if str(s).strip()]
        if not target_svcs and telemetry.get("service_metric_series"):
            target_svcs = list(telemetry["service_metric_series"].keys())[:5]
        collected_traces: list[dict[str, Any]] = []
        for svc_name in target_svcs:
            tr_res = trace_client.query_traces(
                str(svc_name),
                start_sec=start_ts,
                end_sec=end_ts,
                limit=20,
            )
            if isinstance(tr_res, dict) and tr_res.get("status") == "ok":
                collected_traces.extend(tr_res.get("traces") or ())
        if collected_traces:
            trace_anomalies, trace_graph = summarize_jaeger_traces(collected_traces, split_ts)
            if trace_anomalies:
                telemetry["service_trace_anomalies"] = trace_anomalies
            if trace_graph:
                telemetry["trace_graph"] = trace_graph

    return telemetry or None
