"""8 frozen UNSEEN real Docker chaos scenarios (NEVER used for prompt/threshold tuning) + L4 sandbox runner."""

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.run_incident_factory import (
    APP_URL,
    NGINX_URL,
    _clear_all_toxics,
    _compute_telemetry_delta,
    _docker,
    _ensure_proxies,
    _probe,
    _prom_snapshot,
    _recent_logs,
    _wait_healthy,
)
from src.agent.readonly_probes import run_readonly_probes
from src.agent.telemetry_localizer import localize_from_telemetry

UNSEEN_OUT = Path("data/incident_factory/unseen_episodes.jsonl")


def _record_unseen(
    episode_id: str,
    fault_type: str,
    root_service: str,
    intended_fix: str,
    inject_fn,
    probe_fn,
    cleanup_fn,
) -> dict[str, Any]:
    _clear_all_toxics()
    _wait_healthy(10.0)
    prom_before = _prom_snapshot()
    since_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    started_at = time.time()

    inject_fn()
    time.sleep(0.5)
    probe_result = probe_fn()
    time.sleep(2.3)

    app_logs = _recent_logs("factory-app", since_iso)
    nginx_logs = _recent_logs("factory-nginx", since_iso)
    pg_logs = _recent_logs("factory-postgres", since_iso)
    redis_logs = _recent_logs("factory-redis", since_iso)
    prom_during = _prom_snapshot()
    telemetry_delta = _compute_telemetry_delta(prom_before, prom_during, probe_result["status_code"])
    # Capture strictly read-only diagnostic probe while the fault is still active (before cleanup!).
    localized = localize_from_telemetry(telemetry_delta)
    probe_result_ro = run_readonly_probes(localized.root_service).to_dict()

    raw_log = "\n".join(
        part for part in (
            f"HTTP {probe_result['status_code']} ({probe_result['latency_ms']} ms): {probe_result['body_preview']}",
            app_logs[-1000:] if app_logs else "",
            nginx_logs[-500:] if nginx_logs else "",
            pg_logs[-500:] if pg_logs else "",
            redis_logs[-400:] if redis_logs else "",
        ) if part.strip()
    )
    fault_manifested = probe_result["status_code"] != 200

    cleanup_fn()
    time.sleep(0.5)
    rollback_ok = _wait_healthy(15.0)

    ep = {
        "episode_id": episode_id,
        "fault_type": fault_type,
        "root_service": root_service,
        "is_incident": True,
        "frozen_unseen": True,
        "fault_manifested": fault_manifested,
        "intended_fix": intended_fix,
        "started_at": round(started_at, 3),
        "ended_at": round(time.time(), 3),
        "factory_rollback_ok": rollback_ok,
        "probe": probe_result,
        "telemetry_delta": telemetry_delta,
        "readonly_probe": probe_result_ro,
        "raw_log": raw_log,
    }
    print(
        f"[UNSEEN {episode_id:<24}] fault={fault_type:<28} root={root_service:<10} "
        f"http={str(probe_result['status_code']):<4} manifested={str(fault_manifested):<5} rollback={rollback_ok}"
    )
    return ep


def _run_unseen_suite() -> list[dict[str, Any]]:
    _ensure_proxies()
    assert _wait_healthy(20.0), "Incident Factory stack failed initial health check!"
    UNSEEN_OUT.parent.mkdir(parents=True, exist_ok=True)
    episodes: list[dict[str, Any]] = []

    # 1. PostgreSQL read-only database (real ReadOnlySqlTransaction, no Toxiproxy)
    episodes.append(
        _record_unseen(
            "unseen_pg_readonly", "pg_read_only_db", "postgresql",
            "PGOPTIONS='-c default_transaction_read_only=off' psql -U app -d shop -c 'ALTER DATABASE shop SET default_transaction_read_only = off;'",
            lambda: _docker("exec", "factory-postgres", "psql", "-U", "app", "-d", "shop", "-c", "ALTER DATABASE shop SET default_transaction_read_only = on;"),
            lambda: _probe("GET", f"{NGINX_URL}/orders"),
            lambda: _docker("exec", "-e", "PGOPTIONS=-c default_transaction_read_only=off", "factory-postgres", "psql", "-U", "app", "-d", "shop", "-c", "ALTER DATABASE shop SET default_transaction_read_only = off;"),
        )
    )

    # 2. PostgreSQL failed deployment migration (real NotNullViolation on INSERT)
    episodes.append(
        _record_unseen(
            "unseen_pg_notnull", "pg_migration_notnull_violation", "postgresql",
            "ALTER TABLE items DROP COLUMN IF EXISTS required_col;",
            lambda: _docker(
                "exec", "factory-postgres", "psql", "-U", "app", "-d", "shop",
                "-c", "DELETE FROM items; ALTER TABLE items ADD COLUMN required_col INT; ALTER TABLE items ALTER COLUMN required_col SET NOT NULL;",
            ),
            lambda: _probe("GET", f"{NGINX_URL}/orders"),
            lambda: _docker("exec", "factory-postgres", "psql", "-U", "app", "-d", "shop", "-c", "ALTER TABLE items DROP COLUMN IF EXISTS required_col;"),
        )
    )

    # 3. PostgreSQL aggressive statement_timeout (real QueryCanceled / slow SQL without Toxiproxy)
    episodes.append(
        _record_unseen(
            "unseen_pg_stmt_timeout", "pg_statement_timeout", "postgresql",
            "PGOPTIONS='-c statement_timeout=0' psql -U app -d shop -c 'ALTER ROLE app RESET statement_timeout;'",
            lambda: _docker("exec", "factory-postgres", "psql", "-U", "app", "-d", "shop", "-c", "ALTER ROLE app SET statement_timeout = '1ms';"),
            lambda: _probe("GET", f"{NGINX_URL}/orders"),
            lambda: _docker("exec", "-e", "PGOPTIONS=-c statement_timeout=0", "factory-postgres", "psql", "-U", "app", "-d", "shop", "-c", "ALTER ROLE app RESET statement_timeout;"),
        )
    )

    # 4. Redis requirepass auth mismatch (real AuthenticationError)
    episodes.append(
        _record_unseen(
            "unseen_redis_auth", "redis_auth_required", "redis",
            "redis-cli -a tmp_unseen_pw CONFIG SET requirepass ''",
            lambda: _docker("exec", "factory-redis", "redis-cli", "CONFIG", "SET", "requirepass", "tmp_unseen_pw"),
            lambda: _probe("GET", f"{NGINX_URL}/cache"),
            lambda: _docker("exec", "factory-redis", "redis-cli", "-a", "tmp_unseen_pw", "CONFIG", "SET", "requirepass", ""),
        )
    )

    # 5. Redis min-replicas-to-write (real NOREPLICAS write rejection)
    episodes.append(
        _record_unseen(
            "unseen_redis_noreplicas", "redis_min_replicas_reject", "redis",
            "redis-cli CONFIG SET min-replicas-to-write 0",
            lambda: _docker("exec", "factory-redis", "redis-cli", "CONFIG", "SET", "min-replicas-to-write", "1"),
            lambda: _probe("GET", f"{NGINX_URL}/cache?write=true"),
            lambda: _docker("exec", "factory-redis", "redis-cli", "CONFIG", "SET", "min-replicas-to-write", "0"),
        )
    )

    # 6. Frozen backend container (simulates stop-the-world GC pause / CPU starvation)
    episodes.append(
        _record_unseen(
            "unseen_app_paused", "app_frozen_pause", "app",
            "docker unpause factory-app",
            lambda: _docker("pause", "factory-app"),
            lambda: _probe("GET", f"{NGINX_URL}/orders"),
            lambda: _docker("unpause", "factory-app"),
        )
    )

    # 7. Ingress Nginx stopped (connection refused at edge port)
    episodes.append(
        _record_unseen(
            "unseen_nginx_down", "nginx_edge_stopped", "nginx",
            "docker start factory-nginx",
            lambda: _docker("stop", "factory-nginx"),
            lambda: _probe("GET", f"{NGINX_URL}/orders"),
            lambda: _docker("start", "factory-nginx"),
        )
    )

    # 8. Direct app 404 route mismatch (missing endpoint / bad deploy config)
    episodes.append(
        _record_unseen(
            "unseen_bad_route_404", "app_route_not_found_404", "app",
            "Verify deployed API route prefix / revert bad deploy",
            lambda: None,
            lambda: _probe("GET", f"{APP_URL}/v2/orders-missing"),
            lambda: None,
        )
    )

    with UNSEEN_OUT.open("w", encoding="utf-8") as handle:
        for ep in episodes:
            handle.write(json.dumps(ep, ensure_ascii=False) + "\n")

    manifested = sum(1 for ep in episodes if ep["fault_manifested"])
    rollbacks = sum(1 for ep in episodes if ep["factory_rollback_ok"])
    print(f"\nSaved {len(episodes)} frozen unseen episodes -> {UNSEEN_OUT} | manifested={manifested}/{len(episodes)} | rollback={rollbacks}/{len(episodes)}")
    return episodes


if __name__ == "__main__":
    try:
        _run_unseen_suite()
    except subprocess.SubprocessError as exc:
        raise SystemExit(f"Unseen factory failed: {exc}") from exc
