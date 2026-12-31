"""Stage 3 Chaos Factory runner: true zero-error-root cascade + generalized config-drift episodes."""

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
from src.agent.readonly_probes import (
    capture_pg_baseline,
    capture_redis_baseline,
    run_readonly_probes,
)
from src.agent.telemetry_localizer import localize_from_telemetry

UNSEEN_V3_OUT = Path("benchmarks/results/unseen_v3_episodes.jsonl")
NGINX_CONF_PATH = Path("incident_factory/nginx.conf")
_NGINX_DIRECTIVE_RE = re.compile(r"^\s*([a-zA-Z_][\w]*)\s+([^;]+);")


def _parse_nginx_directives(text: str) -> dict[str, str]:
    directives: dict[str, str] = {}
    for line in text.splitlines():
        match = _NGINX_DIRECTIVE_RE.match(line)
        if match:
            directives[match.group(1)] = match.group(2).strip()
    return directives


def _nginx_config_drift(before_text: str, after_text: str) -> dict[str, dict[str, Any]]:
    before = _parse_nginx_directives(before_text)
    after = _parse_nginx_directives(after_text)
    drift: dict[str, dict[str, Any]] = {}
    for key in sorted(set(before) | set(after)):
        if before.get(key) != after.get(key):
            drift[key] = {"baseline": before.get(key), "current": after.get(key)}
    return drift


def _reload_nginx() -> None:
    _docker("exec", "factory-nginx", "nginx", "-s", "reload")
    time.sleep(0.5)


def _record_v3_episode(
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
    # Let the 30s Prometheus p99 rate window drain previous episodes before capturing baseline.
    time.sleep(31.0)

    # Capture redacted baselines BEFORE injection so drift is computed generically.
    pg_baseline = capture_pg_baseline()
    redis_baseline = capture_redis_baseline()
    nginx_before = NGINX_CONF_PATH.read_text(encoding="utf-8")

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
    ro_probe = run_readonly_probes(
        localized.root_service,
        pg_baseline=pg_baseline,
        redis_baseline=redis_baseline,
    ).to_dict()

    nginx_after = NGINX_CONF_PATH.read_text(encoding="utf-8")
    nginx_drift = _nginx_config_drift(nginx_before, nginx_after)
    probe_drift = dict((ro_probe.get("facts") or {}).get("config_drift") or {})
    config_drift = {**probe_drift, **nginx_drift}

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
        "config_drift": config_drift,
        "baseline_captured": {"pg": bool(pg_baseline), "redis": bool(redis_baseline)},
        "raw_log": raw_log,
    }
    print(
        f"[V3 {episode_id:<26}] root={root_service:<10} loc={str(localized.root_service):<10} "
        f"({localized.reason:<22}) http={str(probe_status):<4} drift={sorted(config_drift)} "
        f"manifested={manifested} rollback={rollback_ok}"
    )
    return ep


def _run_unseen_v3_suite() -> None:
    """Frozen unseen v3 suite: new config-drift classes, true cascade, and covered positives."""
    _ensure_proxies()
    assert _wait_v2_healthy(25.0), "Stage 3 stack failed initial health check!"
    original_nginx = NGINX_CONF_PATH.read_text(encoding="utf-8")
    episodes: list[dict[str, Any]] = []

    try:
        # 1. PG config drift: lock_timeout + held row lock -> real lock timeout.
        lock_procs: list[subprocess.Popen[str]] = []

        def _inject_pg_lock_timeout() -> None:
            _docker(
                "exec", "factory-postgres", "psql", "-U", "app", "-d", "shop",
                "-c", "ALTER DATABASE shop SET lock_timeout = '50ms';",
            )
            lock_procs.append(
                subprocess.Popen(
                    [
                        "docker", "exec", "factory-postgres", "psql", "-U", "app", "-d", "shop",
                        "-c", "BEGIN; SELECT id FROM items WHERE id=1 FOR UPDATE; SELECT pg_sleep(4); COMMIT;",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
            )
            time.sleep(0.5)

        def _cleanup_pg_lock_timeout() -> None:
            for proc in lock_procs:
                proc.terminate()
            lock_procs.clear()
            _cleanup_pg_sleep([])
            _docker(
                "exec", "factory-postgres", "psql", "-U", "app", "-d", "shop",
                "-c", "ALTER DATABASE shop RESET lock_timeout;",
            )

        episodes.append(
            _record_v3_episode(
                "u3_pg_lock_timeout", "pg_config_lock_timeout", "postgresql",
                ["order-svc"], None,
                _inject_pg_lock_timeout,
                lambda _o: _http_get(f"{NGINX_URL}/orders"),
                _cleanup_pg_lock_timeout,
                manifest_fn=lambda s, _d, body: s == 500 and "lock timeout" in body.lower(),
            )
        )

        # 2. PG config drift: idle_in_transaction_session_timeout + idle-in-tx session.
        def _inject_pg_idle_tx() -> None:
            _docker(
                "exec", "factory-postgres", "psql", "-U", "app", "-d", "shop",
                "-c", "ALTER DATABASE shop SET idle_in_transaction_session_timeout = '200ms';",
            )

        def _cleanup_pg_idle_tx() -> None:
            _docker(
                "exec", "factory-postgres", "psql", "-U", "app", "-d", "shop",
                "-c", "ALTER DATABASE shop RESET idle_in_transaction_session_timeout;",
            )

        episodes.append(
            _record_v3_episode(
                "u3_pg_idle_in_tx", "pg_config_idle_in_tx_timeout", "postgresql",
                ["order-svc"], None,
                _inject_pg_idle_tx,
                lambda _o: _http_get(f"{NGINX_URL}/orders/idle_tx?idle_ms=500"),
                _cleanup_pg_idle_tx,
                manifest_fn=lambda s, _d, body: s == 500 and "idle-in-transaction" in body.lower(),
            )
        )

        # 3. Redis config drift: maxclients lowered + concurrent held connections.
        def _inject_redis_maxclients() -> None:
            _docker("exec", "factory-redis", "redis-cli", "CONFIG", "SET", "maxclients", "5")

        def _cleanup_redis_maxclients() -> None:
            _docker("exec", "factory-redis", "redis-cli", "CONFIG", "SET", "maxclients", "10000")

        def _workload_redis_maxclients(_onset: dict[str, float]) -> tuple[int | None, float, str]:
            def _hit(_idx: int) -> tuple[int | None, float, str]:
                return _http_get(f"{NGINX_URL}/cache/hold?hold_ms=500", timeout=4.0)

            with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
                results = list(pool.map(_hit, range(20)))
            for result in results:
                if result[0] != 200:
                    return result
            return results[0]

        episodes.append(
            _record_v3_episode(
                "u3_redis_maxclients", "redis_config_maxclients", "redis",
                ["order-svc"], None,
                _inject_redis_maxclients,
                _workload_redis_maxclients,
                _cleanup_redis_maxclients,
                manifest_fn=lambda s, _d, body: s == 500 and "max number of clients" in body.lower(),
            )
        )

        # 4. Nginx config drift: proxy_read_timeout 100ms against a 500ms backend response.
        def _inject_nginx_timeout() -> None:
            drifted = original_nginx.replace("proxy_read_timeout 2s;", "proxy_read_timeout 100ms;")
            NGINX_CONF_PATH.write_text(drifted, encoding="utf-8")
            _reload_nginx()

        def _cleanup_nginx_timeout() -> None:
            NGINX_CONF_PATH.write_text(original_nginx, encoding="utf-8")
            _reload_nginx()

        episodes.append(
            _record_v3_episode(
                "u3_nginx_proxy_timeout", "nginx_config_proxy_read_timeout", "nginx",
                [], None,
                _inject_nginx_timeout,
                lambda _o: _http_get(f"{NGINX_URL}/slow?delay_ms=500", timeout=4.0),
                _cleanup_nginx_timeout,
                manifest_fn=lambda s, _d, _body: s == 504,
            )
        )

        # 5. TRUE cascade: Redis latency-only toxic (zero Redis errors) -> downstream PG pool errors.
        def _inject_cascade_latency() -> None:
            httpx.post(
                f"{TOXIPROXY_URL}/proxies/redis/toxics",
                json={
                    "name": "redis_latency_only",
                    "type": "latency",
                    "stream": "downstream",
                    "toxicity": 1.0,
                    "attributes": {"latency": 250},
                },
            ).raise_for_status()

        def _workload_cascade_latency(onset: dict[str, float]) -> tuple[int | None, float, str]:
            onset["redis"] = time.time()

            def _hit(_idx: int) -> tuple[int | None, float, str]:
                return _http_get(f"{NGINX_URL}/checkout_hold", timeout=5.0)

            with concurrent.futures.ThreadPoolExecutor(max_workers=22) as pool:
                results = list(pool.map(_hit, range(22)))
            onset["postgresql"] = time.time()
            for result in results:
                if result[0] != 200:
                    return result
            return results[0]

        episodes.append(
            _record_v3_episode(
                "u3_cascade_redis_latency_pg", "cascade_redis_latency_to_pg_errors", "redis",
                ["order-svc"], None,
                _inject_cascade_latency,
                _workload_cascade_latency,
                _clear_all_toxics,
                manifest_fn=lambda _s, d, _body: (
                    d["dep_errors_delta"].get("redis", 0.0) == 0.0
                    and d["dep_errors_delta"].get("postgresql", 0.0) > 0.0
                    and d["dep_avg_latency_ms"].get("redis", 0.0) >= 100.0
                    and "redis" in d["dep_onset_ts"]
                ),
            )
        )

        # 6. Covered positive: Redis WRONGTYPE on GET.
        def _inject_redis_wrongtype() -> None:
            _docker("exec", "factory-redis", "redis-cli", "DEL", "hot:1")
            _docker("exec", "factory-redis", "redis-cli", "RPUSH", "hot:1", "x")

        def _cleanup_redis_wrongtype() -> None:
            _docker("exec", "factory-redis", "redis-cli", "DEL", "hot:1")

        episodes.append(
            _record_v3_episode(
                "u3_redis_wrongtype", "redis_wrongtype_operation", "redis",
                ["order-svc"], "redis_wrongtype_operation",
                _inject_redis_wrongtype,
                lambda _o: _http_get(f"{NGINX_URL}/cache"),
                _cleanup_redis_wrongtype,
                manifest_fn=lambda s, _d, body: s == 500 and "wrongtype" in body.lower(),
            )
        )

        # 7. Covered positive: PostgreSQL connection refused via proxy cut.
        episodes.append(
            _record_v3_episode(
                "u3_pg_connection_refused", "pg_connection_refused", "postgresql",
                ["order-svc"], "postgresql_connection_refused_stale_pid",
                lambda: httpx.post(f"{TOXIPROXY_URL}/proxies/pg", json={"enabled": False}),
                lambda _o: _http_get(f"{NGINX_URL}/orders"),
                _clear_all_toxics,
                manifest_fn=lambda s, _d, body: s == 500 and "connection" in body.lower(),
            )
        )

        # 8. Covered positive: Nginx 504 gateway timeout against slow backend.
        episodes.append(
            _record_v3_episode(
                "u3_nginx_504", "nginx_504_gateway_timeout", "nginx",
                [], "nginx_504_gateway_timeout",
                lambda: None,
                lambda _o: _http_get(f"{NGINX_URL}/slow?delay_ms=3000", timeout=4.0),
                lambda: None,
                manifest_fn=lambda s, _d, _body: s == 504,
            )
        )
    finally:
        # Always restore the tracked nginx config even if an episode fails mid-run.
        if NGINX_CONF_PATH.read_text(encoding="utf-8") != original_nginx:
            NGINX_CONF_PATH.write_text(original_nginx, encoding="utf-8")
            _reload_nginx()

    UNSEEN_V3_OUT.parent.mkdir(parents=True, exist_ok=True)
    with UNSEEN_V3_OUT.open("w", encoding="utf-8") as handle:
        for ep in episodes:
            handle.write(json.dumps(ep, ensure_ascii=False) + "\n")
    ok = sum(1 for e in episodes if e["fault_manifested"])
    rollback = sum(1 for e in episodes if e["factory_rollback_ok"])
    print(f"\nSaved {len(episodes)} frozen unseen_v3 episodes -> {UNSEEN_V3_OUT} | manifested={ok}/{len(episodes)} rollback={rollback}/{len(episodes)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("unseen",), default="unseen")
    parser.parse_args()
    _run_unseen_v3_suite()
