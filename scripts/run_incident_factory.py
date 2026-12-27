"""Local Docker Chaos Incident Factory: injects real faults, collects real telemetry, verifies L4 recovery."""

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

TOXIPROXY_URL = "http://127.0.0.1:18474"
NGINX_URL = "http://127.0.0.1:18088"
APP_URL = "http://127.0.0.1:18080"
PROM_URL = "http://127.0.0.1:19090"
OUTPUT_PATH = Path("data/incident_factory/episodes.jsonl")


def _docker(*args: str, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check)


def _ensure_proxies() -> None:
    """Create pg and redis Toxiproxy listeners pointing at real factory containers."""
    with httpx.Client(timeout=5.0) as client:
        for name, listen, upstream in (
            ("pg", "0.0.0.0:15432", "postgres:5432"),
            ("redis", "0.0.0.0:16379", "redis:6379"),
        ):
            resp = client.get(f"{TOXIPROXY_URL}/proxies/{name}")
            if resp.status_code == 404:
                client.post(
                    f"{TOXIPROXY_URL}/proxies",
                    json={"name": name, "listen": listen, "upstream": upstream, "enabled": True},
                ).raise_for_status()
            else:
                client.post(f"{TOXIPROXY_URL}/proxies/{name}", json={"enabled": True})


def _clear_all_toxics() -> None:
    with httpx.Client(timeout=5.0) as client:
        for name in ("pg", "redis"):
            client.post(f"{TOXIPROXY_URL}/proxies/{name}", json={"enabled": True})
            resp = client.get(f"{TOXIPROXY_URL}/proxies/{name}/toxics")
            if resp.status_code == 200:
                for toxic in resp.json():
                    client.delete(f"{TOXIPROXY_URL}/proxies/{name}/toxics/{toxic['name']}")


def _wait_healthy(timeout_s: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout_s
    with httpx.Client(timeout=3.0) as client:
        while time.monotonic() < deadline:
            try:
                r1 = client.get(f"{NGINX_URL}/orders")
                r2 = client.get(f"{NGINX_URL}/cache")
                if r1.status_code == 200 and r2.status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
    return False


def _recent_logs(container: str, since_iso: str, tail: int = 25) -> str:
    proc = _docker("logs", "--since", since_iso, "--tail", str(tail), container)
    return ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()


def _query_prom_vector(client: httpx.Client, promql: str) -> list[dict[str, Any]]:
    try:
        resp = client.get(f"{PROM_URL}/api/v1/query", params={"query": promql})
        return list((resp.json().get("data") or {}).get("result") or [])
    except (httpx.HTTPError, ValueError, KeyError, IndexError):
        return []


def _prom_snapshot() -> dict[str, Any]:
    """Capture per-endpoint and per-dependency RED/USE counters from Prometheus."""
    snap: dict[str, Any] = {
        "app_up": 0.0,
        "error_rate_total": 0.0,
        "ok_total": 0.0,
        "endpoint_errors": {},
        "endpoint_ok": {},
        "dep_errors": {},
        "dep_latency_sum": {},
        "dep_latency_count": {},
        "dep_inflight": {},
    }
    with httpx.Client(timeout=3.0) as client:
        up_vec = _query_prom_vector(client, 'up{job="factory-app"}')
        if up_vec:
            snap["app_up"] = float(up_vec[0]["value"][1])
        for item in _query_prom_vector(client, 'sum by (endpoint) (shop_requests_total{status=~"4..|5.."})'):
            ep = item["metric"].get("endpoint", "unknown")
            val = float(item["value"][1])
            snap["endpoint_errors"][ep] = val
            snap["error_rate_total"] += val
        for item in _query_prom_vector(client, 'sum by (endpoint) (shop_requests_total{status="200"})'):
            ep = item["metric"].get("endpoint", "unknown")
            val = float(item["value"][1])
            snap["endpoint_ok"][ep] = val
            snap["ok_total"] += val
        for item in _query_prom_vector(client, "sum by (dependency) (shop_dependency_errors_total)"):
            dep = item["metric"].get("dependency", "unknown")
            snap["dep_errors"][dep] = float(item["value"][1])
        for item in _query_prom_vector(client, "sum by (dependency) (shop_dependency_duration_seconds_sum)"):
            dep = item["metric"].get("dependency", "unknown")
            snap["dep_latency_sum"][dep] = float(item["value"][1])
        for item in _query_prom_vector(client, "sum by (dependency) (shop_dependency_duration_seconds_count)"):
            dep = item["metric"].get("dependency", "unknown")
            snap["dep_latency_count"][dep] = float(item["value"][1])
        for item in _query_prom_vector(client, "sum by (dependency) (shop_dependency_in_flight)"):
            dep = item["metric"].get("dependency", "unknown")
            snap["dep_inflight"][dep] = float(item["value"][1])
    return snap


def _compute_telemetry_delta(
    before: dict[str, Any],
    during: dict[str, Any],
    probe_status: int | None,
) -> dict[str, Any]:
    """Compute per-dependency and per-endpoint deltas (during - before) for L1 localization."""
    deps = set(before.get("dep_errors", {})) | set(during.get("dep_errors", {}))
    deps |= set(before.get("dep_latency_count", {})) | set(during.get("dep_latency_count", {}))
    deps |= set(during.get("dep_inflight", {}))
    dep_errors_delta: dict[str, float] = {}
    dep_avg_latency_ms: dict[str, float] = {}
    dep_inflight: dict[str, float] = {}
    for dep in sorted(deps):
        err_d = max(0.0, float(during["dep_errors"].get(dep, 0.0)) - float(before["dep_errors"].get(dep, 0.0)))
        if err_d > 0:
            dep_errors_delta[dep] = round(err_d, 2)
        cnt_d = max(0.0, float(during["dep_latency_count"].get(dep, 0.0)) - float(before["dep_latency_count"].get(dep, 0.0)))
        sum_d = max(0.0, float(during["dep_latency_sum"].get(dep, 0.0)) - float(before["dep_latency_sum"].get(dep, 0.0)))
        if cnt_d > 0:
            dep_avg_latency_ms[dep] = round((sum_d / cnt_d) * 1000.0, 1)
        infl = float(during["dep_inflight"].get(dep, 0.0))
        if infl > 0:
            dep_inflight[dep] = infl

    endpoints = set(before.get("endpoint_errors", {})) | set(during.get("endpoint_errors", {}))
    endpoint_errors_delta: dict[str, float] = {}
    for ep in sorted(endpoints):
        err_d = max(0.0, float(during["endpoint_errors"].get(ep, 0.0)) - float(before["endpoint_errors"].get(ep, 0.0)))
        if err_d > 0:
            endpoint_errors_delta[ep] = round(err_d, 2)

    return {
        "app_up": during.get("app_up", 1.0),
        "probe_status": probe_status,
        "dep_errors_delta": dep_errors_delta,
        "dep_avg_latency_ms": dep_avg_latency_ms,
        "dep_inflight": dep_inflight,
        "endpoint_errors_delta": endpoint_errors_delta,
    }


def _probe(method: str, url: str, **kwargs) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        with httpx.Client(timeout=4.0) as client:
            resp = client.request(method, url, **kwargs)
        return {
            "status_code": resp.status_code,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
            "body_preview": resp.text[:300],
        }
    except httpx.HTTPError as exc:
        return {
            "status_code": None,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
            "body_preview": f"{exc.__class__.__name__}: {exc}",
        }


def _record_episode(
    episode_id: str,
    fault_type: str,
    root_service: str,
    is_incident: bool,
    intended_fix: str,
    inject_fn,
    probe_fn,
    fix_fn,
) -> dict[str, Any]:
    _clear_all_toxics()
    _wait_healthy(10.0)
    prom_before = _prom_snapshot()
    since_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    started_at = time.time()

    inject_fn()
    time.sleep(0.4)
    probe_result = probe_fn()
    # Wait past Prometheus 2s scrape_interval so counter/histogram/in-flight deltas are captured.
    time.sleep(2.3)

    app_logs = _recent_logs("factory-app", since_iso)
    nginx_logs = _recent_logs("factory-nginx", since_iso)
    pg_logs = _recent_logs("factory-postgres", since_iso)
    redis_logs = _recent_logs("factory-redis", since_iso)
    prom_during = _prom_snapshot()
    telemetry_delta = _compute_telemetry_delta(prom_before, prom_during, probe_result["status_code"])

    # Combine raw telemetry just like an on-call alert bundle (ground truth stays separate!).
    raw_log = "\n".join(
        part for part in (
            f"HTTP {probe_result['status_code']} ({probe_result['latency_ms']} ms): {probe_result['body_preview']}",
            app_logs[-1000:] if app_logs else "",
            nginx_logs[-500:] if nginx_logs else "",
            pg_logs[-500:] if pg_logs else "",
            redis_logs[-400:] if redis_logs else "",
        ) if part.strip()
    )

    fault_manifested = (probe_result["status_code"] != 200) if is_incident else (probe_result["status_code"] == 200)

    fix_fn()
    time.sleep(0.4)
    rollback_ok = _wait_healthy(15.0)
    ended_at = time.time()

    episode = {
        "episode_id": episode_id,
        "fault_type": fault_type,
        "root_service": root_service,
        "is_incident": is_incident,
        "fault_manifested": fault_manifested,
        "intended_fix": intended_fix,
        "started_at": round(started_at, 3),
        "ended_at": round(ended_at, 3),
        "duration_s": round(ended_at - started_at, 2),
        # Honest name: verifies the factory's own rollback worked, NOT an agent-proposed command.
        "factory_rollback_ok": rollback_ok,
        "probe": probe_result,
        "prom_before": prom_before,
        "prom_during": prom_during,
        "telemetry_delta": telemetry_delta,
        "raw_log": raw_log,
    }
    print(
        f"[{episode_id}] fault={fault_type:<27} root={root_service:<10} "
        f"http={str(probe_result['status_code']):<4} rt={probe_result['latency_ms']:>6.1f}ms "
        f"manifested={str(fault_manifested):<5} rollback={rollback_ok}"
    )
    return episode


def _fill_pg_connections() -> list[subprocess.Popen[str]]:
    procs: list[subprocess.Popen[str]] = []
    for idx in range(21):
        procs.append(
            subprocess.Popen(
                [
                    "docker", "exec", "factory-postgres",
                    "psql", "-U", "app", "-d", "shop",
                    "-c", f"SELECT pg_sleep(12); -- {idx}",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        )
    time.sleep(1.0)
    return procs


def _cleanup_pg_sleep(procs: list[subprocess.Popen[str]]) -> None:
    for proc in procs:
        proc.terminate()
    _docker(
        "exec", "factory-postgres", "psql", "-U", "app", "-d", "shop",
        "-c", "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE query LIKE '%pg_sleep%' AND pid <> pg_backend_pid();",
    )


def run_suite(repeats: int = 1) -> None:
    """Execute all real Docker chaos scenarios, verify L4 recovery, and append JSONL episodes."""
    _ensure_proxies()
    assert _wait_healthy(20.0), "Incident Factory stack failed initial health check!"
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    episodes: list[dict[str, Any]] = []

    for rep in range(1, repeats + 1):
        suffix = f"r{rep}"

        # 1. PostgreSQL pool exhaustion
        pg_procs: list[subprocess.Popen[str]] = []
        episodes.append(
            _record_episode(
                f"pg_pool_{suffix}", "pg_pool_exhaustion", "postgresql", True,
                "Terminate idle/blocking sessions and increase max_connections or add PgBouncer",
                lambda procs=pg_procs: procs.extend(_fill_pg_connections()),
                lambda: _probe("GET", f"{NGINX_URL}/orders"),
                lambda procs=pg_procs: (_cleanup_pg_sleep(procs), procs.clear()),
            )
        )

        # 2. PostgreSQL row lock contention
        lock_proc: list[subprocess.Popen[str]] = []
        episodes.append(
            _record_episode(
                f"pg_lock_{suffix}", "pg_lock_contention", "postgresql", True,
                "Commit/rollback or terminate long-running FOR UPDATE transaction",
                lambda procs=lock_proc: (
                    procs.append(
                        subprocess.Popen(
                            ["docker", "exec", "factory-postgres", "psql", "-U", "app", "-d", "shop", "-c", "BEGIN; SELECT * FROM items WHERE id=1 FOR UPDATE; SELECT pg_sleep(10);"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True,
                        )
                    ),
                    time.sleep(0.8),
                ),
                lambda: _probe("GET", f"{APP_URL}/orders"),
                lambda procs=lock_proc: (
                    [proc.terminate() for proc in procs],
                    procs.clear(),
                    _docker("exec", "factory-postgres", "psql", "-U", "app", "-d", "shop", "-c", "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE query LIKE '%FOR UPDATE%' AND pid <> pg_backend_pid();"),
                ),
            )
        )

        # 3. PostgreSQL latency via Toxiproxy
        episodes.append(
            _record_episode(
                f"pg_latency_{suffix}", "pg_latency_spike", "postgresql", True,
                "Remove upstream network latency toxic / investigate DB network path",
                lambda: httpx.post(f"{TOXIPROXY_URL}/proxies/pg/toxics", json={"name": "lat", "type": "latency", "attributes": {"latency": 2600, "jitter": 100}}),
                lambda: _probe("GET", f"{NGINX_URL}/orders"),
                _clear_all_toxics,
            )
        )

        # 4. PostgreSQL dependency cut via Toxiproxy
        episodes.append(
            _record_episode(
                f"pg_cut_{suffix}", "pg_dependency_down", "postgresql", True,
                "Restore network path / restart PostgreSQL proxy or service",
                lambda: httpx.post(f"{TOXIPROXY_URL}/proxies/pg", json={"enabled": False}),
                lambda: _probe("GET", f"{NGINX_URL}/orders"),
                _clear_all_toxics,
            )
        )

        # 5. PostgreSQL abrupt TCP reset
        episodes.append(
            _record_episode(
                f"pg_reset_{suffix}", "pg_connection_reset", "postgresql", True,
                "Remove reset_peer fault and check DB pod/network stability",
                lambda: httpx.post(f"{TOXIPROXY_URL}/proxies/pg/toxics", json={"name": "rst", "type": "reset_peer", "attributes": {"timeout": 100}}),
                lambda: _probe("GET", f"{NGINX_URL}/orders"),
                _clear_all_toxics,
            )
        )

        # 6. Redis OOM maxmemory
        episodes.append(
            _record_episode(
                f"redis_oom_{suffix}", "redis_oom_maxmemory", "redis", True,
                "Delete oversized temporary keys or raise Redis maxmemory / eviction policy",
                lambda: _docker(
                    "exec", "factory-app", "python", "-c",
                    "import redis\n"
                    "for sz in (32768, 8192, 2048, 512):\n"
                    "    c = redis.Redis(host='redis', port=6379)\n"
                    "    for i in range(200):\n"
                    "        try:\n"
                    "            c.set(f'oom:{sz}:{i}', 'x'*sz)\n"
                    "        except redis.exceptions.ResponseError as e:\n"
                    "            if 'OOM' in str(e):\n"
                    "                break\n"
                    "    c.close()\n",
                ),
                lambda: _probe("GET", f"{NGINX_URL}/cache?write=true"),
                lambda: _docker("exec", "factory-app", "python", "-c", "import redis; c=redis.Redis(host='redis',port=6379); keys=c.keys('oom:*')+c.keys('tmp:*'); keys and c.delete(*keys)"),
            )
        )

        # 7. Redis latency spike
        episodes.append(
            _record_episode(
                f"redis_latency_{suffix}", "redis_latency_spike", "redis", True,
                "Remove latency toxic on Redis proxy / check Redis CPU or network",
                lambda: httpx.post(f"{TOXIPROXY_URL}/proxies/redis/toxics", json={"name": "rlat", "type": "latency", "attributes": {"latency": 2600}}),
                lambda: _probe("GET", f"{NGINX_URL}/cache"),
                _clear_all_toxics,
            )
        )

        # 8. Redis dependency cut
        episodes.append(
            _record_episode(
                f"redis_cut_{suffix}", "redis_dependency_down", "redis", True,
                "Restore Redis connectivity / start Redis service",
                lambda: httpx.post(f"{TOXIPROXY_URL}/proxies/redis", json={"enabled": False}),
                lambda: _probe("GET", f"{NGINX_URL}/cache"),
                _clear_all_toxics,
            )
        )

        # 9. Nginx 502 (real upstream container stopped)
        episodes.append(
            _record_episode(
                f"nginx_502_{suffix}", "nginx_502_upstream_down", "app", True,
                "Start or restart stopped backend container factory-app",
                lambda: _docker("stop", "factory-app"),
                lambda: _probe("GET", f"{NGINX_URL}/orders"),
                lambda: _docker("start", "factory-app"),
            )
        )

        # 10. Nginx 504 Gateway Timeout (backend > 2s proxy_read_timeout)
        episodes.append(
            _record_episode(
                f"nginx_504_{suffix}", "nginx_504_gateway_timeout", "postgresql", True,
                "Resolve slow downstream DB query / remove latency toxic",
                lambda: httpx.post(f"{TOXIPROXY_URL}/proxies/pg/toxics", json={"name": "gt", "type": "latency", "attributes": {"latency": 2300}}),
                lambda: _probe("GET", f"{NGINX_URL}/orders"),
                _clear_all_toxics,
            )
        )

        # 11. Nginx 413 Request Entity Too Large
        episodes.append(
            _record_episode(
                f"nginx_413_{suffix}", "nginx_413_payload_too_large", "nginx", True,
                "Raise client_max_body_size or reduce uploaded payload below 64k",
                lambda: None,
                lambda: _probe("POST", f"{NGINX_URL}/orders/upload", content=b"A" * 131072),
                lambda: None,
            )
        )

        # 12. Healthy baseline (negative / non-incident)
        episodes.append(
            _record_episode(
                f"healthy_{suffix}", "healthy_baseline", "none", False,
                "No action needed; system within SLO",
                lambda: None,
                lambda: _probe("GET", f"{NGINX_URL}/orders"),
                lambda: None,
            )
        )

        # 13. PostgreSQL schema drift (UndefinedColumn)
        episodes.append(
            _record_episode(
                f"pg_schema_{suffix}", "pg_schema_drift", "postgresql", True,
                "Restore renamed column items.note via ALTER TABLE migration",
                lambda: _docker("exec", "factory-postgres", "psql", "-U", "app", "-d", "shop", "-c", "ALTER TABLE items RENAME COLUMN note TO note_broken;"),
                lambda: _probe("GET", f"{NGINX_URL}/orders"),
                lambda: _docker("exec", "factory-postgres", "psql", "-U", "app", "-d", "shop", "-c", "ALTER TABLE items RENAME COLUMN note_broken TO note;"),
            )
        )

        # 14. Redis abrupt TCP reset via Toxiproxy
        episodes.append(
            _record_episode(
                f"redis_reset_{suffix}", "redis_connection_reset", "redis", True,
                "Remove reset_peer fault and verify Redis stability",
                lambda: httpx.post(f"{TOXIPROXY_URL}/proxies/redis/toxics", json={"name": "rrst", "type": "reset_peer", "attributes": {"timeout": 50}}),
                lambda: _probe("GET", f"{NGINX_URL}/cache"),
                _clear_all_toxics,
            )
        )

        # 15. Dual fault (PG latency + Redis down simultaneously)
        episodes.append(
            _record_episode(
                f"dual_pg_redis_{suffix}", "dual_fault_pg_redis", "postgresql", True,
                "Restore Redis connectivity and remove PG latency toxic",
                lambda: (
                    httpx.post(f"{TOXIPROXY_URL}/proxies/pg/toxics", json={"name": "dlat", "type": "latency", "attributes": {"latency": 2300}}),
                    httpx.post(f"{TOXIPROXY_URL}/proxies/redis", json={"enabled": False}),
                ),
                lambda: _probe("GET", f"{NGINX_URL}/orders"),
                _clear_all_toxics,
            )
        )

        # 16. Benign warning noise while SLO is healthy
        episodes.append(
            _record_episode(
                f"benign_warn_{suffix}", "healthy_benign_warning", "none", False,
                "No action needed; harmless cache miss / deprecation warning",
                lambda: None,
                lambda s=suffix: _probe("GET", f"{NGINX_URL}/cache?key=miss:{s}"),
                lambda: None,
            )
        )

    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        for ep in episodes:
            handle.write(json.dumps(ep, ensure_ascii=False) + "\n")

    rollback_ok = sum(1 for ep in episodes if ep["factory_rollback_ok"])
    manifested_ok = sum(1 for ep in episodes if ep["fault_manifested"])
    print(
        f"\nSaved {len(episodes)} episodes -> {OUTPUT_PATH} | "
        f"manifested={manifested_ok}/{len(episodes)} | factory_rollback_ok={rollback_ok}/{len(episodes)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    run_suite(repeats=args.repeats)
