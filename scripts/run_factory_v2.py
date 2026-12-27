"""Stage 2 Multi-Service Chaos Factory runner (order-svc + billing-svc, cascades, retries, p99, mixed unseen v2)."""

import argparse
import concurrent.futures
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from scripts.run_incident_factory import (
    NGINX_URL,
    TOXIPROXY_URL,
    _cleanup_pg_sleep,
    _clear_all_toxics,
    _docker,
    _ensure_proxies,
    _fill_pg_connections,
    _query_prom_vector,
    _recent_logs,
)
from src.agent.readonly_probes import run_readonly_probes
from src.agent.telemetry_localizer import localize_from_telemetry

DEV_OUT = Path("data/incident_factory/factory_v2_episodes.jsonl")
UNSEEN_V2_OUT = Path("data/incident_factory/unseen_v2_episodes.jsonl")


def _wait_v2_healthy(timeout_s: float = 25.0) -> bool:
    deadline = time.monotonic() + timeout_s
    with httpx.Client(timeout=3.0) as client:
        while time.monotonic() < deadline:
            try:
                r1 = client.get(f"{NGINX_URL}/orders")
                r2 = client.get(f"{NGINX_URL}/billing")
                r3 = client.get(f"{NGINX_URL}/cache")
                if r1.status_code == 200 and r2.status_code == 200 and r3.status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
    return False


def _prom_v2_snapshot() -> dict[str, Any]:
    """Capture multi-service RED/USE + retry + p99 + blackbox nginx probe snapshot."""
    snap: dict[str, Any] = {
        "order_up": 0.0,
        "billing_up": 0.0,
        "nginx_up": 1.0,
        "dep_errors": {},
        "dep_retries": {},
        "dep_latency_sum": {},
        "dep_latency_count": {},
        "dep_p99_ms": {},
        "dep_inflight": {},
        "service_errors": {},
    }
    with httpx.Client(timeout=3.0) as client:
        for key, job in (("order_up", "order-svc"), ("billing_up", "billing-svc")):
            vec = _query_prom_vector(client, f'up{{job="{job}"}}')
            if vec:
                snap[key] = float(vec[0]["value"][1])
        ngx = _query_prom_vector(client, 'probe_success{job="nginx"}')
        if ngx:
            snap["nginx_up"] = float(ngx[0]["value"][1])
        for item in _query_prom_vector(client, "sum by (dependency) (shop_dependency_errors_total)"):
            snap["dep_errors"][item["metric"].get("dependency", "unknown")] = float(item["value"][1])
        for item in _query_prom_vector(client, "sum by (dependency) (shop_retries_total)"):
            snap["dep_retries"][item["metric"].get("dependency", "unknown")] = float(item["value"][1])
        for item in _query_prom_vector(client, "sum by (dependency) (shop_dependency_duration_seconds_sum)"):
            snap["dep_latency_sum"][item["metric"].get("dependency", "unknown")] = float(item["value"][1])
        for item in _query_prom_vector(client, "sum by (dependency) (shop_dependency_duration_seconds_count)"):
            snap["dep_latency_count"][item["metric"].get("dependency", "unknown")] = float(item["value"][1])
        for item in _query_prom_vector(client, 'sum by (service) (shop_requests_total{status=~"4..|5.."})'):
            snap["service_errors"][item["metric"].get("service", "unknown")] = float(item["value"][1])
        for item in _query_prom_vector(client, "sum by (dependency) (shop_dependency_in_flight)"):
            snap["dep_inflight"][item["metric"].get("dependency", "unknown")] = float(item["value"][1])
        p99_q = "histogram_quantile(0.99, sum by (dependency, le) (rate(shop_dependency_duration_seconds_bucket[30s])))"
        for item in _query_prom_vector(client, p99_q):
            dep = item["metric"].get("dependency", "unknown")
            val = item["value"][1]
            if val not in {"NaN", "+Inf", "-Inf"}:
                snap["dep_p99_ms"][dep] = round(float(val) * 1000.0, 1)
    return snap


def _compute_v2_delta(
    before: dict[str, Any],
    during: dict[str, Any],
    probe_status: int | None,
    dep_onset_ts: dict[str, float] | None = None,
    extra_affected: list[str] | None = None,
) -> dict[str, Any]:
    deps = (
        set(before["dep_errors"])
        | set(during["dep_errors"])
        | set(before["dep_retries"])
        | set(during["dep_retries"])
        | set(during["dep_latency_count"])
        | set(during["dep_inflight"])
    )
    dep_errors_delta: dict[str, float] = {}
    dep_retries_delta: dict[str, float] = {}
    dep_avg_latency_ms: dict[str, float] = {}
    dep_inflight: dict[str, float] = {}
    for dep in sorted(deps):
        err_d = max(0.0, float(during["dep_errors"].get(dep, 0.0)) - float(before["dep_errors"].get(dep, 0.0)))
        if err_d > 0:
            dep_errors_delta[dep] = round(err_d, 2)
        ret_d = max(0.0, float(during["dep_retries"].get(dep, 0.0)) - float(before["dep_retries"].get(dep, 0.0)))
        if ret_d > 0:
            dep_retries_delta[dep] = round(ret_d, 2)
        cnt_d = max(0.0, float(during["dep_latency_count"].get(dep, 0.0)) - float(before["dep_latency_count"].get(dep, 0.0)))
        sum_d = max(0.0, float(during["dep_latency_sum"].get(dep, 0.0)) - float(before["dep_latency_sum"].get(dep, 0.0)))
        if cnt_d > 0:
            dep_avg_latency_ms[dep] = round((sum_d / cnt_d) * 1000.0, 1)
        infl = float(during["dep_inflight"].get(dep, 0.0))
        if infl > 0:
            dep_inflight[dep] = infl

    affected = set(extra_affected or [])
    for svc in set(before["service_errors"]) | set(during["service_errors"]):
        if float(during["service_errors"].get(svc, 0.0)) - float(before["service_errors"].get(svc, 0.0)) > 0:
            affected.add(svc)
    if float(during.get("order_up", 1.0)) == 0.0:
        affected.add("order-svc")
    if float(during.get("billing_up", 1.0)) == 0.0:
        affected.add("billing-svc")

    app_up = 1.0 if (float(during.get("order_up", 1.0)) > 0.0 and float(during.get("billing_up", 1.0)) > 0.0) else 0.0
    return {
        "app_up": app_up,
        "nginx_up": float(during.get("nginx_up", 1.0)),
        "probe_status": probe_status,
        "dep_errors_delta": dep_errors_delta,
        "dep_retries_delta": dep_retries_delta,
        "dep_avg_latency_ms": dep_avg_latency_ms,
        "dep_p99_latency_ms": dict(during.get("dep_p99_ms") or {}),
        "dep_inflight": dep_inflight,
        "dep_onset_ts": dict(dep_onset_ts or {}),
        "affected_services": sorted(affected),
    }


def _http_get(url: str, timeout: float = 4.0) -> tuple[int | None, float, str]:
    started = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.get(url)
        return resp.status_code, round((time.perf_counter() - started) * 1000.0, 1), resp.text[:250]
    except httpx.HTTPError as exc:
        return None, round((time.perf_counter() - started) * 1000.0, 1), f"{exc.__class__.__name__}: {exc}"


def _record_v2_episode(
    episode_id: str,
    fault_type: str,
    root_service: str,
    expected_blast_radius: list[str],
    runbook_hint: str | None,
    inject_fn,
    workload_fn,
    cleanup_fn,
    *,
    manifest_fn=None,
) -> dict[str, Any]:
    _clear_all_toxics()
    _wait_v2_healthy(12.0)
    time.sleep(2.2)
    before = _prom_v2_snapshot()
    since_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    dep_onset_ts: dict[str, float] = {}

    inject_fn()
    time.sleep(0.4)
    probe_status, probe_ms, body_preview = workload_fn(dep_onset_ts)
    time.sleep(2.4)
    during = _prom_v2_snapshot()

    telemetry_delta = _compute_v2_delta(before, during, probe_status, dep_onset_ts=dep_onset_ts)
    localized = localize_from_telemetry(telemetry_delta)
    ro_probe = run_readonly_probes(localized.root_service).to_dict()

    order_logs = _recent_logs("factory-app", since_iso, tail=15)
    billing_logs = _recent_logs("factory-billing", since_iso, tail=15)
    nginx_logs = _recent_logs("factory-nginx", since_iso, tail=15)
    raw_log = "\n".join(
        p for p in (
            f"HTTP {probe_status} ({probe_ms} ms): {body_preview}",
            order_logs[-800:],
            billing_logs[-600:],
            nginx_logs[-400:],
        ) if p.strip()
    )

    if manifest_fn is not None:
        manifested = bool(manifest_fn(probe_status, telemetry_delta))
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
        "raw_log": raw_log,
    }
    print(
        f"[V2 {episode_id:<24}] root={root_service:<10} loc={str(localized.root_service):<10} "
        f"({localized.reason:<22}) blast={telemetry_delta['affected_services']} "
        f"http={str(probe_status):<4} manifested={manifested} rollback={rollback_ok}"
    )
    return ep


def _run_dev_suite() -> None:
    _ensure_proxies()
    assert _wait_v2_healthy(25.0), "Stage 2 multi-service stack failed initial health check!"
    episodes: list[dict[str, Any]] = []

    # 1. Cascade: slow/cut Redis triggers /checkout retries & fallback -> 1.5s later PG pool exhaustion
    pg_procs: list[subprocess.Popen[str]] = []

    def _inject_cascade() -> None:
        httpx.post(f"{TOXIPROXY_URL}/proxies/redis", json={"enabled": False})

    def _workload_cascade(onset: dict[str, float]) -> tuple[int | None, float, str]:
        # Phase 1: Redis failure appears first on /checkout
        _http_get(f"{NGINX_URL}/checkout?retries=2", timeout=4.0)
        onset["redis"] = time.time()
        time.sleep(1.5)
        # Phase 2: Fallback storm exhausts shared Postgres pool
        pg_procs.extend(_fill_pg_connections())
        onset["postgresql"] = time.time()
        return _http_get(f"{NGINX_URL}/checkout?retries=2", timeout=4.0)

    episodes.append(
        _record_v2_episode(
            "v2_cascade_redis_pg", "cascade_redis_to_pg_pool", "redis",
            ["order-svc"], None,
            _inject_cascade, _workload_cascade,
            lambda: (_clear_all_toxics(), _cleanup_pg_sleep(pg_procs), pg_procs.clear()),
            manifest_fn=lambda _s, d: "redis" in d["dep_errors_delta"] and "postgresql" in d["dep_errors_delta"],
        )
    )

    # 2. Retry-masked failure: deterministic reset_peer toxic closes initial attempts at 250ms, then clears
    # mid-flight so retries absorb the transient blip cleanly and return HTTP 200 with retries > 0.
    def _workload_retry_masked(_onset: dict[str, float]) -> tuple[int | None, float, str]:
        httpx.post(
            f"{TOXIPROXY_URL}/proxies/redis/toxics",
            json={"name": "retry_blip", "type": "timeout", "stream": "downstream", "toxicity": 1.0, "attributes": {"timeout": 250}},
        )

        def _restore() -> None:
            time.sleep(0.35)
            httpx.delete(f"{TOXIPROXY_URL}/proxies/redis/toxics/retry_blip")

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut = pool.submit(_restore)
            res = _http_get(f"{NGINX_URL}/cache?retries=8", timeout=8.0)
            fut.result()
            return res

    episodes.append(
        _record_v2_episode(
            "v2_retry_masked_redis", "retry_masked_degradation", "redis",
            ["order-svc"], None,
            lambda: None, _workload_retry_masked, _clear_all_toxics,
            manifest_fn=lambda s, d: s == 200 and d["dep_retries_delta"].get("redis", 0.0) > 0,
        )
    )

    # 3. Shared dependency blast radius: PG cut hits BOTH order-svc and billing-svc
    def _workload_shared_pg(_onset: dict[str, float]) -> tuple[int | None, float, str]:
        r_order = _http_get(f"{NGINX_URL}/orders")
        _http_get(f"{NGINX_URL}/billing")
        return r_order

    episodes.append(
        _record_v2_episode(
            "v2_shared_pg_blast", "shared_pg_blast_radius", "postgresql",
            ["billing-svc", "order-svc"], "postgresql_connection_refused",
            lambda: httpx.post(f"{TOXIPROXY_URL}/proxies/pg", json={"enabled": False}),
            _workload_shared_pg, _clear_all_toxics,
            manifest_fn=lambda s, d: s == 500 and set(d["affected_services"]) >= {"order-svc", "billing-svc"},
        )
    )

    # 4. Local service bug: ONLY billing-svc paused (order-svc stays 200 OK!)
    def _workload_local_billing(_onset: dict[str, float]) -> tuple[int | None, float, str]:
        _http_get(f"{NGINX_URL}/orders")
        return _http_get(f"{NGINX_URL}/billing", timeout=3.5)

    episodes.append(
        _record_v2_episode(
            "v2_local_billing_pause", "local_service_pause", "billing-svc",
            ["billing-svc"], None,
            lambda: _docker("pause", "factory-billing"),
            _workload_local_billing,
            lambda: _docker("unpause", "factory-billing"),
            manifest_fn=lambda s, d: s in {502, 504, None} and "billing-svc" in d["affected_services"] and "order-svc" not in d["affected_services"],
        )
    )

    # 5. Pure p99 latency degradation with ZERO 5xx errors (HTTP 200, slow pg_sleep 1200ms)
    def _workload_p99_only(_onset: dict[str, float]) -> tuple[int | None, float, str]:
        return _http_get(f"{NGINX_URL}/orders?delay_ms=1200", timeout=4.0)

    episodes.append(
        _record_v2_episode(
            "v2_p99_only_pg", "p99_latency_only_no_5xx", "postgresql",
            [], None,
            lambda: None, _workload_p99_only, _clear_all_toxics,
            manifest_fn=lambda s, d: s == 200 and not d["dep_errors_delta"] and d["dep_p99_latency_ms"].get("postgresql", 0.0) >= 1000.0,
        )
    )

    # 6. Gateway outage now observable via Blackbox Exporter (probe_success{job="nginx"} == 0)
    episodes.append(
        _record_v2_episode(
            "v2_nginx_blackbox_down", "nginx_edge_stopped_observable", "nginx",
            [], None,
            lambda: _docker("stop", "factory-nginx"),
            lambda _onset: _http_get(f"{NGINX_URL}/orders", timeout=2.5),
            lambda: _docker("start", "factory-nginx"),
            manifest_fn=lambda s, d: s is None and d["nginx_up"] == 0.0,
        )
    )

    DEV_OUT.parent.mkdir(parents=True, exist_ok=True)
    with DEV_OUT.open("w", encoding="utf-8") as handle:
        for ep in episodes:
            handle.write(json.dumps(ep, ensure_ascii=False) + "\n")
    ok = sum(1 for e in episodes if e["fault_manifested"])
    print(f"\nSaved {len(episodes)} Stage 2 dev episodes -> {DEV_OUT} | manifested={ok}/{len(episodes)}")


def _run_unseen_v2_suite() -> None:
    """Mixed frozen held-out unseen v2 suite (covered positives + uncovered hard faults)."""
    _ensure_proxies()
    assert _wait_v2_healthy(25.0), "Stage 2 multi-service stack failed initial health check!"
    episodes: list[dict[str, Any]] = []

    # Covered Positive 1: PostgreSQL pool exhaustion (hits BOTH order-svc & billing-svc)
    pg_procs: list[subprocess.Popen[str]] = []
    episodes.append(
        _record_v2_episode(
            "u2_pg_pool_shared", "pg_pool_exhaustion_shared", "postgresql",
            ["billing-svc", "order-svc"], "postgresql_pool_exhaustion",
            lambda: pg_procs.extend(_fill_pg_connections()),
            lambda _o: (_http_get(f"{NGINX_URL}/billing"), _http_get(f"{NGINX_URL}/orders"))[1],
            lambda: (_cleanup_pg_sleep(pg_procs), pg_procs.clear()),
        )
    )

    # Covered Positive 2: Redis OOM maxmemory
    episodes.append(
        _record_v2_episode(
            "u2_redis_oom", "redis_oom_maxmemory", "redis",
            ["order-svc"], "redis_oom_maxmemory",
            lambda: _docker(
                "exec", "factory-app", "python", "-c",
                "import redis\n"
                "for sz in (32768, 8192, 2048, 512):\n"
                "    c = redis.Redis(host='redis', port=6379)\n"
                "    for i in range(200):\n"
                "        try: c.set(f'oom:{sz}:{i}', 'x'*sz)\n"
                "        except redis.exceptions.ResponseError as e:\n"
                "            if 'OOM' in str(e): break\n"
                "    c.close()\n",
            ),
            lambda _o: _http_get(f"{NGINX_URL}/cache?write=true"),
            lambda: _docker("exec", "factory-app", "python", "-c", "import redis; c=redis.Redis(host='redis',port=6379); ks=c.keys('oom:*')+c.keys('tmp:*'); ks and c.delete(*ks)"),
        )
    )

    # Covered Positive 3: Nginx 413 Request Entity Too Large
    def _upload_413(_o: dict[str, float]) -> tuple[int | None, float, str]:
        with httpx.Client(timeout=4.0) as client:
            resp = client.post(f"{NGINX_URL}/orders/upload", content=b"A" * 131072)
            return resp.status_code, 10.0, resp.text[:250]

    episodes.append(
        _record_v2_episode(
            "u2_nginx_413", "nginx_413_payload_too_large", "nginx",
            [], "nginx_413_request_entity_too_large",
            lambda: None, _upload_413, lambda: None,
        )
    )

    # Uncovered Hard Fault 1: Shared PG read-only transaction (hits BOTH services!)
    episodes.append(
        _record_v2_episode(
            "u2_pg_readonly_shared", "pg_read_only_db_shared", "postgresql",
            ["billing-svc", "order-svc"], None,
            lambda: _docker("exec", "factory-postgres", "psql", "-U", "app", "-d", "shop", "-c", "ALTER DATABASE shop SET default_transaction_read_only = on;"),
            lambda _o: (_http_get(f"{NGINX_URL}/billing"), _http_get(f"{NGINX_URL}/orders"))[1],
            lambda: _docker("exec", "-e", "PGOPTIONS=-c default_transaction_read_only=off", "factory-postgres", "psql", "-U", "app", "-d", "shop", "-c", "ALTER DATABASE shop SET default_transaction_read_only = off;"),
        )
    )

    # Uncovered Hard Fault 2: Redis requirepass auth mismatch
    episodes.append(
        _record_v2_episode(
            "u2_redis_auth", "redis_auth_required", "redis",
            ["order-svc"], None,
            lambda: _docker("exec", "factory-redis", "redis-cli", "CONFIG", "SET", "requirepass", "tmp_u2_pw"),
            lambda _o: _http_get(f"{NGINX_URL}/cache"),
            lambda: _docker("exec", "factory-redis", "redis-cli", "-a", "tmp_u2_pw", "CONFIG", "SET", "requirepass", ""),
        )
    )

    # Uncovered Hard Fault 3: Billing-only container pause (order-svc healthy!)
    episodes.append(
        _record_v2_episode(
            "u2_billing_paused", "billing_local_pause", "billing-svc",
            ["billing-svc"], None,
            lambda: _docker("pause", "factory-billing"),
            lambda _o: (_http_get(f"{NGINX_URL}/orders"), _http_get(f"{NGINX_URL}/billing", timeout=3.5))[1],
            lambda: _docker("unpause", "factory-billing"),
        )
    )

    UNSEEN_V2_OUT.parent.mkdir(parents=True, exist_ok=True)
    with UNSEEN_V2_OUT.open("w", encoding="utf-8") as handle:
        for ep in episodes:
            handle.write(json.dumps(ep, ensure_ascii=False) + "\n")
    ok = sum(1 for e in episodes if e["fault_manifested"])
    print(f"\nSaved {len(episodes)} mixed frozen unseen_v2 episodes -> {UNSEEN_V2_OUT} | manifested={ok}/{len(episodes)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dev", "unseen", "both"), default="both")
    args = parser.parse_args()
    if args.mode in {"dev", "both"}:
        _run_dev_suite()
    if args.mode in {"unseen", "both"}:
        _run_unseen_v2_suite()
