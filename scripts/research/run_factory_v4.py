"""Stage 4 Chaos Factory runner: pre-injection baselines, reversed zero-error cascade, CPU saturation, retry mask."""

import argparse
import concurrent.futures
import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from scripts.research.run_factory_v2 import (
    _compute_v2_delta,
    _http_get,
    _prom_v2_snapshot,
    _wait_v2_healthy,
)
from scripts.run_incident_factory import (
    NGINX_URL,
    TOXIPROXY_URL,
    _cleanup_pg_sleep,
    _clear_all_toxics,
    _docker,
    _ensure_proxies,
    _recent_logs,
)
from src.agent.readonly_probes import capture_pg_baseline, capture_redis_baseline, run_readonly_probes
from src.agent.telemetry_localizer import localize_from_telemetry

UNSEEN_V4_OUT = Path("benchmarks/results/unseen_v4_episodes.jsonl")
NGINX_LIMIT_PATH = Path("incident_factory/nginx-limits/body_size.conf")
_PCT_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)")
_CONTAINER_TO_SERVICE = {
    "factory-app": "order-svc",
    "factory-billing": "billing-svc",
    "factory-postgres": "postgresql",
    "factory-redis": "redis",
    "factory-nginx": "nginx",
}


def _sample_container_stats() -> dict[str, dict[str, float]]:
    """Sample CPU% and Mem% per factory container via docker stats --no-stream."""
    proc = _docker(
        "stats",
        "--no-stream",
        "--format",
        "{{.Name}}\t{{.CPUPerc}}\t{{.MemPerc}}",
        *list(_CONTAINER_TO_SERVICE.keys()),
    )
    out: dict[str, dict[str, float]] = {}
    for line in (proc.stdout or "").splitlines():
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        svc = _CONTAINER_TO_SERVICE.get(parts[0].strip())
        if not svc:
            continue
        cpu_m = _PCT_RE.search(parts[1])
        mem_m = _PCT_RE.search(parts[2])
        if cpu_m and mem_m:
            out[svc] = {"cpu": float(cpu_m.group(1)), "mem": float(mem_m.group(1))}
    return out


def _capture_baseline_latency_ms(snap: dict[str, Any]) -> dict[str, float]:
    """Extract per-dependency baseline latency (ms) from a healthy Prometheus snapshot."""
    avg_by_dep: dict[str, float] = {}
    dep_sum = snap.get("dep_latency_sum") or {}
    dep_count = snap.get("dep_latency_count") or {}
    dep_p99 = snap.get("dep_p99_ms") or {}
    for dep in set(dep_sum) | set(dep_p99):
        total_s = float(dep_sum.get(dep) or 0.0)
        count = float(dep_count.get(dep) or 0.0)
        if count > 0.0 and total_s > 0.0:
            avg_by_dep[dep] = round((total_s / count) * 1000.0, 2)
        elif float(dep_p99.get(dep) or 0.0) > 0.0:
            avg_by_dep[dep] = round(float(dep_p99[dep]), 2)
    return avg_by_dep


def _record_v4_episode(
    episode_id: str,
    fault_type: str,
    root_service: str,
    expected_blast_radius: list[str],
    runbook_hint: str | None,
    inject_fn,
    workload_fn,
    cleanup_fn,
    *,
    capture_stats: bool = False,
    manifest_fn=None,
) -> dict[str, Any]:
    _clear_all_toxics()
    _wait_v2_healthy(15.0)
    # Warm healthy traffic so Prometheus exposes realistic pre-injection baseline_latency_ms.
    for _ in range(3):
        _http_get(f"{NGINX_URL}/orders", timeout=3.0)
        _http_get(f"{NGINX_URL}/cache", timeout=3.0)
    time.sleep(2.5)

    pg_baseline = capture_pg_baseline()
    redis_baseline = capture_redis_baseline()
    before = _prom_v2_snapshot()
    baseline_latency_ms = _capture_baseline_latency_ms(before)

    stats_before: dict[str, dict[str, list[float]]] = {}
    if capture_stats:
        for _ in range(3):
            sample = _sample_container_stats()
            for svc, vals in sample.items():
                for metric, val in vals.items():
                    stats_before.setdefault(svc, {}).setdefault(metric, []).append(val)
            time.sleep(0.5)

    since_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    dep_onset_ts: dict[str, float] = {}
    inject_fn()
    time.sleep(0.4)
    probe_status, probe_ms, body_preview = workload_fn(dep_onset_ts)

    stats_during: dict[str, dict[str, list[float]]] = {}
    if capture_stats:
        for _ in range(3):
            sample = _sample_container_stats()
            for svc, vals in sample.items():
                for metric, val in vals.items():
                    stats_during.setdefault(svc, {}).setdefault(metric, []).append(val)
            time.sleep(0.5)

    time.sleep(2.4)
    during = _prom_v2_snapshot()
    telemetry_delta = _compute_v2_delta(before, during, probe_status, dep_onset_ts=dep_onset_ts)
    telemetry_delta["baseline_latency_ms"] = baseline_latency_ms

    service_metric_series: dict[str, dict[str, dict[str, list[float]]]] = {}
    if capture_stats:
        for svc in set(stats_before) & set(stats_during):
            for metric in set(stats_before[svc]) & set(stats_during[svc]):
                service_metric_series.setdefault(svc, {})[metric] = {
                    "before": stats_before[svc][metric],
                    "during": stats_during[svc][metric],
                }
        if service_metric_series:
            telemetry_delta["service_metric_series"] = service_metric_series

    localized = localize_from_telemetry(telemetry_delta)
    ro_probe = run_readonly_probes(
        localized.root_service,
        pg_baseline=pg_baseline,
        redis_baseline=redis_baseline,
    ).to_dict()

    order_logs = _recent_logs("factory-app", since_iso, tail=15)
    billing_logs = _recent_logs("factory-billing", since_iso, tail=15)
    nginx_logs = _recent_logs("factory-nginx", since_iso, tail=15)
    raw_log = "\n".join(
        part
        for part in (
            f"HTTP {probe_status} ({probe_ms} ms): {body_preview}",
            order_logs[-800:],
            billing_logs[-600:],
            nginx_logs[-400:],
        )
        if part.strip()
    )

    if manifest_fn is not None:
        manifested = bool(manifest_fn(probe_status, telemetry_delta, body_preview))
    else:
        manifested = probe_status != 200 or bool(telemetry_delta["dep_retries_delta"])

    cleanup_fn()
    time.sleep(0.5)
    rollback_ok = _wait_v2_healthy(20.0)

    ep = {
        "episode_id": episode_id,
        "fault_type": fault_type,
        "root_service": root_service,
        "expected_blast_radius": expected_blast_radius,
        "runbook_hint": runbook_hint,
        "fault_manifested": manifested,
        "factory_rollback_ok": rollback_ok,
        "probe": {"status_code": probe_status, "latency_ms": probe_ms, "body_preview": body_preview},
        "telemetry_delta": telemetry_delta,
        "readonly_probe": ro_probe,
        "baseline_latency_ms": baseline_latency_ms,
        "raw_log": raw_log,
    }
    print(
        f"[V4 {episode_id:<28}] root={root_service:<11} loc={str(localized.root_service):<11} "
        f"({localized.reason:<22}) http={str(probe_status):<4} "
        f"manifested={manifested} rollback={rollback_ok}"
    )
    return ep


def _run_unseen_v4_suite(output_path: Path = UNSEEN_V4_OUT) -> None:
    """Generate frozen Stage 4 unseen_v4 episodes (must be committed before evaluation)."""
    _ensure_proxies()
    assert _wait_v2_healthy(25.0), "Stage 4 stack failed initial health check!"
    episodes: list[dict[str, Any]] = []
    pg_procs: list[subprocess.Popen[str]] = []
    cpu_procs: list[subprocess.Popen[str]] = []

    try:
        # 1. Zero-error Redis latency-only cascade -> downstream PG pool exhaustion (with baseline_latency_ms).
        def _inject_redis_latency() -> None:
            httpx.post(
                f"{TOXIPROXY_URL}/proxies/redis/toxics",
                json={
                    "name": "v4_redis_latency",
                    "type": "latency",
                    "stream": "downstream",
                    "toxicity": 1.0,
                    "attributes": {"latency": 250},
                },
            ).raise_for_status()

        def _workload_redis_cascade(onset: dict[str, float]) -> tuple[int | None, float, str]:
            onset["redis"] = time.time()
            with concurrent.futures.ThreadPoolExecutor(max_workers=22) as pool:
                results = list(pool.map(lambda _i: _http_get(f"{NGINX_URL}/checkout_hold", timeout=5.0), range(22)))
            onset["postgresql"] = time.time()
            return next((r for r in results if r[0] != 200), results[0])

        episodes.append(
            _record_v4_episode(
                "u4_cascade_redis_latency_pg",
                "cascade_redis_latency_to_pg_errors",
                "redis",
                ["order-svc"],
                None,
                _inject_redis_latency,
                _workload_redis_cascade,
                _clear_all_toxics,
                manifest_fn=lambda _s, d, _b: (
                    d["dep_errors_delta"].get("redis", 0.0) == 0.0
                    and d["dep_errors_delta"].get("postgresql", 0.0) > 0.0
                    and bool(d.get("baseline_latency_ms", {}).get("redis"))
                ),
            )
        )

        # 2. Reversed zero-error cascade: PostgreSQL latency-only -> downstream Nginx/app timeout errors.
        def _inject_pg_latency() -> None:
            httpx.post(
                f"{TOXIPROXY_URL}/proxies/pg/toxics",
                json={
                    "name": "v4_pg_latency",
                    "type": "latency",
                    "stream": "downstream",
                    "toxicity": 1.0,
                    "attributes": {"latency": 400},
                },
            ).raise_for_status()

        def _workload_pg_reversed(onset: dict[str, float]) -> tuple[int | None, float, str]:
            onset["postgresql"] = time.time()
            res = _http_get(f"{NGINX_URL}/orders", timeout=4.0)
            onset["nginx"] = time.time()
            return res

        episodes.append(
            _record_v4_episode(
                "u4_cascade_pg_latency_nginx",
                "cascade_pg_latency_to_edge_timeout",
                "postgresql",
                ["order-svc"],
                None,
                _inject_pg_latency,
                _workload_pg_reversed,
                _clear_all_toxics,
                manifest_fn=lambda _s, d, _b: (
                    d["dep_errors_delta"].get("postgresql", 0.0) == 0.0
                    and d["dep_avg_latency_ms"].get("postgresql", 0.0) >= 200.0
                    and bool(d.get("baseline_latency_ms", {}).get("postgresql"))
                ),
            )
        )

        # 3. Container resource saturation (billing-svc CPU burn) -> exercises compute_metric_zscores().
        def _inject_billing_cpu() -> None:
            for _ in range(2):
                cpu_procs.append(
                    subprocess.Popen(
                        [
                            "docker",
                            "exec",
                            "factory-billing",
                            "python",
                            "-c",
                            "import time; t=time.time()+10;\nwhile time.time()<t: pass",
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                )

        def _cleanup_billing_cpu() -> None:
            for proc in cpu_procs:
                proc.terminate()
            cpu_procs.clear()

        episodes.append(
            _record_v4_episode(
                "u4_billing_cpu_saturation",
                "container_cpu_saturation",
                "billing-svc",
                ["billing-svc"],
                None,
                _inject_billing_cpu,
                lambda _o: _http_get(f"{NGINX_URL}/billing", timeout=4.0),
                _cleanup_billing_cpu,
                capture_stats=True,
                manifest_fn=lambda _s, d, _b: bool(
                    (d.get("service_metric_series") or {}).get("billing-svc", {}).get("cpu", {}).get("during")
                ),
            )
        )

        # 4. Deterministic retry-masked degradation (HTTP 200 + rising shop_retries_total).
        def _inject_redis_reset_transient() -> None:
            httpx.post(
                f"{TOXIPROXY_URL}/proxies/redis/toxics",
                json={
                    "name": "v4_redis_reset_retry",
                    "type": "reset_peer",
                    "stream": "downstream",
                    "toxicity": 0.5,
                    "attributes": {"timeout": 100},
                },
            ).raise_for_status()

        def _workload_retry_masked(_onset: dict[str, float]) -> tuple[int | None, float, str]:
            results = [_http_get(f"{NGINX_URL}/cache?retries=4", timeout=4.0) for _ in range(6)]
            return next((r for r in results if r[0] == 200), results[0])

        episodes.append(
            _record_v4_episode(
                "u4_retry_masked_redis_200",
                "retry_masked_degradation",
                "redis",
                ["order-svc"],
                None,
                _inject_redis_reset_transient,
                _workload_retry_masked,
                _clear_all_toxics,
                manifest_fn=lambda s, d, _b: s == 200 and d["dep_retries_delta"].get("redis", 0.0) > 0.0,
            )
        )

        # 5. Covered positive: Nginx 413 oversized payload (writable drop-in defaults to 64k).
        def _reset_nginx_limit() -> None:
            NGINX_LIMIT_PATH.write_text("client_max_body_size 64k;\n", encoding="utf-8")
            _docker("exec", "factory-nginx", "nginx", "-s", "reload")

        def _workload_413(_onset: dict[str, float]) -> tuple[int | None, float, str]:
            started = time.perf_counter()
            with httpx.Client(timeout=4.0) as client:
                resp = client.post(f"{NGINX_URL}/orders/upload", content=b"A" * 131072)
            return resp.status_code, round((time.perf_counter() - started) * 1000.0, 1), resp.text[:400]

        episodes.append(
            _record_v4_episode(
                "u4_nginx_413_covered",
                "nginx_413_payload_too_large",
                "nginx",
                [],
                "nginx_413_request_entity_too_large",
                _reset_nginx_limit,
                _workload_413,
                _reset_nginx_limit,
                manifest_fn=lambda s, _d, _b: s == 413,
            )
        )

        # 6. Covered positive: PostgreSQL connection pool exhaustion.
        def _inject_pg_pool() -> None:
            for idx in range(21):
                pg_procs.append(
                    subprocess.Popen(
                        [
                            "docker",
                            "exec",
                            "factory-postgres",
                            "psql",
                            "-U",
                            "app",
                            "-d",
                            "shop",
                            "-c",
                            f"SELECT pg_sleep(10); -- {idx}",
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                )
            time.sleep(0.8)

        def _cleanup_pg_pool() -> None:
            _cleanup_pg_sleep(pg_procs)
            pg_procs.clear()

        episodes.append(
            _record_v4_episode(
                "u4_pg_pool_covered",
                "postgresql_pool_exhaustion",
                "postgresql",
                ["billing-svc", "order-svc"],
                "postgresql_pool_exhaustion",
                _inject_pg_pool,
                lambda _o: _http_get(f"{NGINX_URL}/orders", timeout=4.0),
                _cleanup_pg_pool,
                manifest_fn=lambda s, _d, b: s == 500 and "too many clients" in b.lower(),
            )
        )
    finally:
        _clear_all_toxics()
        for proc in cpu_procs:
            proc.terminate()
        if pg_procs:
            _cleanup_pg_sleep(pg_procs)
        if NGINX_LIMIT_PATH.exists():
            NGINX_LIMIT_PATH.write_text("client_max_body_size 64k;\n", encoding="utf-8")
            _docker("exec", "factory-nginx", "nginx", "-s", "reload")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for ep in episodes:
            handle.write(json.dumps(ep, ensure_ascii=False) + "\n")
    ok = sum(1 for e in episodes if e["fault_manifested"])
    rb = sum(1 for e in episodes if e["factory_rollback_ok"])
    print(f"\nSaved {len(episodes)} frozen unseen_v4 episodes -> {output_path} | manifested={ok}/{len(episodes)} rollback={rb}/{len(episodes)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 4 Chaos Factory unseen_v4 runner")
    parser.add_argument("--output", type=Path, default=UNSEEN_V4_OUT)
    args = parser.parse_args()
    _run_unseen_v4_suite(args.output)
