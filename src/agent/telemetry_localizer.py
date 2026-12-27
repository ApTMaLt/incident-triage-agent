"""Deterministic L1 root-service localizer driven by RED/USE telemetry deltas and topology."""

from dataclasses import dataclass
from typing import Any

from src.core.config import settings
from src.mining.process_miner import process_miner


@dataclass(frozen=True)
class TelemetryLocalization:
    """Structured L1 localization decision backed by concrete telemetry evidence."""

    root_service: str | None
    reason: str
    evidence: str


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

    # 1. Dependency error counter delta (tie-break by avg latency, then deterministic name).
    if dep_errors:
        winner = max(
            dep_errors.keys(),
            key=lambda dep: (dep_errors[dep], dep_latency.get(dep, 0.0), dep == fallback_service),
        )
        return TelemetryLocalization(
            root_service=winner,
            reason="dep_errors_delta",
            evidence=f"dep_errors_delta={dep_errors}, dep_avg_latency_ms={dep_latency}",
        )

    # 2. Outbound dependency latency spike (configured SLO threshold or baseline * multiplier).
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
        ev = f"dep_avg_latency_ms={slow_deps}, slo_threshold_ms={latency_thr}"
        if baseline_notes:
            ev += f", baseline_ratio=[{'; '.join(baseline_notes)}]"
        return TelemetryLocalization(
            root_service=winner,
            reason="dep_latency_spike",
            evidence=ev,
        )

    # 3. Stuck in-flight dependency call (catches active DB row locks / hung calls before completion).
    if dep_inflight:
        winner = max(dep_inflight, key=lambda dep: dep_inflight[dep])
        return TelemetryLocalization(
            root_service=winner,
            reason="dep_inflight",
            evidence=f"dep_inflight={dep_inflight}",
        )

    # 4. Target application unreachable by Prometheus scraper (e.g., stopped container).
    if app_up is not None and float(app_up) == 0.0:
        return TelemetryLocalization(
            root_service="app",
            reason="app_down",
            evidence="up=0.0",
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
