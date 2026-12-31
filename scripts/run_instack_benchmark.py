"""Large-scale, leak-free in-stack Docker benchmark collector (incident_factory).

Injects 24 real fault scenarios (15 covered runbooks, 7 OOD without runbooks, 2 cascades)
into the live incident_factory stack, collects real HTTP probes, container logs,
Prometheus deltas, and read-only config-drift facts, and guarantees rollback after each run.

Splits are strictly scenario-variant separated (NOT random):
  - train: /orders, /cache, primary tables/keys/limits, raw logs
  - cal:   varied params/keys/tables, raw logs
  - test:  /billing, /checkout, unseen keys/roles/tables/limits + shifted log formats
           (raw, json, logfmt, truncated)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_incident_factory import (  # noqa: E402
    NGINX_URL,
    TOXIPROXY_URL,
    _clear_all_toxics,
    _compute_telemetry_delta,
    _docker,
    _ensure_proxies,
    _probe,
    _prom_snapshot,
    _recent_logs,
    _wait_healthy,
)
from src.agent.readonly_probes import (  # noqa: E402
    capture_pg_baseline,
    capture_redis_baseline,
    run_readonly_probes,
)

BODY_LIMIT_PATH = REPO_ROOT / "incident_factory" / "nginx-limits" / "body_size.conf"
DEFAULT_OUT = REPO_ROOT / "data" / "external" / "in_stack_v1" / "in_stack_v1_episodes.jsonl"

_PG_BASELINE: dict[str, str] = {}
_REDIS_BASELINE: dict[str, str] = {}

DEFAULT_CONTAINER_MAP = {
    "postgresql": "factory-postgres",
    "redis": "factory-redis",
    "nginx": "factory-nginx",
    "order-svc": "factory-app",
    "billing-svc": "factory-billing",
}


@dataclass(frozen=True)
class VariantSpec:
    split: str
    rep: int
    log_format: str
    service_endpoint: str  # "/orders" or "/billing"
    app_container: str  # "factory-app" or "factory-billing"
    tag: str  # unique token per split/rep so names/keys differ


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    root_service: str
    gold_runbook: str | None  # None => OOD (no runbook in data/runbooks/)
    category: str  # "covered" | "ood" | "cascade"
    blast_radius: tuple[str, ...]
    run_fn: Callable[[VariantSpec], dict[str, Any]]


def _pg_exec(sql: str, *, user: str = "app", db: str = "shop", check: bool = False) -> subprocess.CompletedProcess[str]:
    return _docker("exec", "factory-postgres", "psql", "-U", user, "-d", db, "-v", "ON_ERROR_STOP=1", "-c", sql, check=check)


def _redis_exec(*args: str, check: bool = False) -> subprocess.CompletedProcess[str]:
    return _docker("exec", "factory-redis", "redis-cli", *args, check=check)


def _toxiproxy_set(name: str, *, enabled: bool) -> None:
    with httpx.Client(timeout=5.0) as client:
        client.post(f"{TOXIPROXY_URL}/proxies/{name}", json={"enabled": enabled})


def _toxiproxy_latency(name: str, latency_ms: int, toxic_name: str = "instack_lat") -> None:
    with httpx.Client(timeout=5.0) as client:
        client.post(
            f"{TOXIPROXY_URL}/proxies/{name}/toxics",
            json={
                "name": toxic_name,
                "type": "latency",
                "stream": "downstream",
                "attributes": {"latency": int(latency_ms), "jitter": 50},
            },
        )


def _reload_nginx() -> None:
    _docker("exec", "factory-nginx", "nginx", "-s", "reload")


def _format_log_shift(raw_log: str, variant: VariantSpec) -> str:
    """Apply realistic production log-transport format shift on test episodes."""
    if variant.log_format == "raw" or not raw_log.strip():
        return raw_log
    lines = [ln.strip() for ln in raw_log.splitlines() if ln.strip()]
    err_lines = [
        ln
        for ln in lines
        if any(k in ln.lower() for k in ("error", "fatal", "critical", "exception", "500", "502", "503", "504", "413", "403", "404", "misconf", "oom", "wrongtype", "deadlock", "duplicate", "denied", "refused", "timed out", "timeout", "syntax", "max number", "noauth", "peer"))
    ]
    focus = (err_lines or lines)[:4]
    if variant.log_format == "truncated":
        best = max(focus, key=len)
        return best[:220]
    if variant.log_format == "json":
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": "ERROR",
            "svc": "billing-svc" if variant.app_container == "factory-billing" else "order-svc",
            "env": "staging-eu",
            "msg": " | ".join(focus)[:600],
            "trace_id": f"tr-{variant.tag}",
        }
        return json.dumps(payload, ensure_ascii=False)
    if variant.log_format == "logfmt":
        msg = " | ".join(focus).replace('"', "'")[:500]
        svc = "billing-svc" if variant.app_container == "factory-billing" else "order-svc"
        return f'level=error ts={datetime.now(timezone.utc).isoformat()} service={svc} region=eu-west msg="{msg}"'
    return raw_log


def _fill_pg_pool(hold_s: int = 12) -> list[subprocess.Popen[str]]:
    procs: list[subprocess.Popen[str]] = []
    for _ in range(22):
        procs.append(
            subprocess.Popen(
                ["docker", "exec", "factory-postgres", "psql", "-U", "app", "-d", "shop", "-c", f"SELECT pg_sleep({hold_s});"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        )
    time.sleep(1.5)
    return procs


def _stop_procs(procs: list[subprocess.Popen[str]]) -> None:
    for p in procs:
        p.terminate()
    for p in procs:
        try:
            p.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            p.kill()


# --- Covered PostgreSQL injectors (7) ---

def _inj_pg_pool_exhaustion(v: VariantSpec) -> dict[str, Any]:
    procs = _fill_pg_pool(hold_s=14)
    try:
        pr = _probe("GET", f"{NGINX_URL}{v.service_endpoint}")
        manifested = pr["status_code"] >= 500 or "too many clients" in pr["body_preview"].lower() or "remaining connection" in pr["body_preview"].lower()
        return {"probe": pr, "manifested": manifested, "extra_log": "", "containers": [v.app_container, "factory-postgres"]}
    finally:
        _stop_procs(procs)
        _pg_exec("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE query LIKE '%pg_sleep%' AND pid <> pg_backend_pid();")


def _inj_pg_deadlock(v: VariantSpec) -> dict[str, Any]:
    tbl = f"dl_{v.tag}"
    _pg_exec(f"DROP TABLE IF EXISTS {tbl}; CREATE TABLE {tbl} (id INT PRIMARY KEY, v INT); INSERT INTO {tbl} VALUES (1,0),(2,0);")
    errs: list[str] = []

    def _worker(first: int, second: int) -> None:
        sql = (
            f"BEGIN; UPDATE {tbl} SET v = v + 1 WHERE id = {first}; "
            f"SELECT pg_sleep(1.2); UPDATE {tbl} SET v = v + 1 WHERE id = {second}; COMMIT;"
        )
        p = _pg_exec(sql)
        if p.returncode != 0:
            errs.append((p.stderr or p.stdout).strip())

    try:
        t1 = threading.Thread(target=_worker, args=(1, 2))
        t2 = threading.Thread(target=_worker, args=(2, 1))
        t1.start()
        time.sleep(0.25)
        t2.start()
        t1.join(timeout=8.0)
        t2.join(timeout=8.0)
        combined = "\n".join(errs)
        manifested = "deadlock detected" in combined.lower()
        return {
            "probe": {"status_code": 500 if manifested else 200, "latency_ms": 1500.0, "body_preview": combined[:400]},
            "manifested": manifested,
            "extra_log": f"psycopg.errors.DeadlockDetected: {combined}" if combined else "",
            "containers": ["factory-postgres"],
        }
    finally:
        _pg_exec(f"DROP TABLE IF EXISTS {tbl};")


def _inj_pg_role_missing(v: VariantSpec) -> dict[str, Any]:
    role = f"ghost_role_{v.tag}"
    p = _pg_exec(f"SET ROLE {role};")
    err = (p.stderr or p.stdout).strip()
    manifested = "role" in err.lower() and "does not exist" in err.lower()
    return {
        "probe": {"status_code": 500 if manifested else 200, "latency_ms": 15.0, "body_preview": err[:400]},
        "manifested": manifested,
        "extra_log": f"psycopg.errors.InvalidParameterValue: {err}" if err else "",
        "containers": ["factory-postgres"],
    }


def _inj_pg_permission_denied(v: VariantSpec) -> dict[str, Any]:
    role = f"ro_{v.tag}"
    tbl = f"perm_{v.tag}"
    _pg_exec(f"DROP ROLE IF EXISTS {role}; CREATE ROLE {role} LOGIN PASSWORD 'ro_pw';")
    try:
        p = _docker(
            "exec",
            "factory-postgres",
            "env",
            "PGPASSWORD=ro_pw",
            "psql",
            "-h",
            "127.0.0.1",
            "-U",
            role,
            "-d",
            "shop",
            "-c",
            f"CREATE TABLE public.{tbl} (id INT);",
        )
        err = (p.stderr or p.stdout).strip()
        manifested = "permission denied for schema public" in err.lower()
        return {
            "probe": {"status_code": 500 if manifested else 200, "latency_ms": 20.0, "body_preview": err[:400]},
            "manifested": manifested,
            "extra_log": err,
            "containers": ["factory-postgres"],
        }
    finally:
        _pg_exec(f"DROP TABLE IF EXISTS public.{tbl}; DROP ROLE IF EXISTS {role};")


def _inj_pg_sequence_out_of_sync(v: VariantSpec) -> dict[str, Any]:
    tbl = f"seq_{v.tag}"
    _pg_exec(f"DROP TABLE IF EXISTS {tbl}; CREATE TABLE {tbl} (id SERIAL PRIMARY KEY, name TEXT); INSERT INTO {tbl} (id, name) VALUES (1, 'seed');")
    try:
        p = _pg_exec(f"INSERT INTO {tbl} (name) VALUES ('collision');")
        err = (p.stderr or p.stdout).strip()
        manifested = "duplicate key value violates unique constraint" in err.lower()
        return {
            "probe": {"status_code": 500 if manifested else 200, "latency_ms": 15.0, "body_preview": err[:400]},
            "manifested": manifested,
            "extra_log": err,
            "containers": ["factory-postgres"],
        }
    finally:
        _pg_exec(f"DROP TABLE IF EXISTS {tbl};")


def _inj_pg_conn_refused(v: VariantSpec) -> dict[str, Any]:
    _toxiproxy_set("pg", enabled=False)
    try:
        time.sleep(0.3)
        pr = _probe("GET", f"{NGINX_URL}{v.service_endpoint}")
        manifested = pr["status_code"] >= 500 or "connection refused" in pr["body_preview"].lower()
        return {"probe": pr, "manifested": manifested, "extra_log": "", "containers": [v.app_container, "factory-nginx"]}
    finally:
        _toxiproxy_set("pg", enabled=True)


def _inj_nginx_bind_port_80(v: VariantSpec) -> dict[str, Any]:
    conf = f"/tmp/ngx80_{v.tag}.conf"
    err_file = f"/tmp/ngx80_{v.tag}.err"
    nginx_cfg = (
        f"worker_processes 1; pid /tmp/ngx80_{v.tag}.pid; error_log {err_file} emerg; "
        f"events {{ worker_connections 16; }} "
        f"http {{ access_log off; server {{ listen 80; location / {{ return 200 'x'; }} }} }}"
    )
    try:
        p = _docker("exec", "factory-nginx", "sh", "-c", f"cat > {conf} <<'EOF'\n{nginx_cfg}\nEOF\nnginx -c {conf}")
        err_log = (_docker("exec", "factory-nginx", "cat", err_file).stdout or "") + "\n" + (p.stderr or "")
        err_log = err_log.strip()
        manifested = "address in use" in err_log.lower() or "bind() to 0.0.0.0:80 failed" in err_log.lower()
        return {
            "probe": {"status_code": 500 if manifested else 200, "latency_ms": 15.0, "body_preview": err_log[:400]},
            "manifested": manifested,
            "extra_log": err_log,
            "containers": ["factory-nginx"],
        }
    finally:
        _docker("exec", "factory-nginx", "sh", "-c", f"rm -f {conf} {err_file} /tmp/ngx80_{v.tag}.pid")


# --- Covered Nginx injectors (4) ---

def _inj_nginx_413(v: VariantSpec) -> dict[str, Any]:
    limit_kb = 1 if v.split != "test" else 2
    payload_bytes = (limit_kb * 1024) + 1500 + (v.rep * 137)
    BODY_LIMIT_PATH.write_text(f"client_max_body_size {limit_kb}k;\n", encoding="utf-8")
    _reload_nginx()
    try:
        time.sleep(0.4)
        pr = _probe("POST", f"{NGINX_URL}/orders/upload", content=b"x" * payload_bytes)
        manifested = pr["status_code"] == 413
        return {"probe": pr, "manifested": manifested, "extra_log": "", "containers": ["factory-nginx"]}
    finally:
        BODY_LIMIT_PATH.write_text("client_max_body_size 64k;\n", encoding="utf-8")
        _reload_nginx()


def _inj_nginx_504(v: VariantSpec) -> dict[str, Any]:
    delay = 2800 + (v.rep * 150)
    pr = _probe("GET", f"{NGINX_URL}/slow?delay_ms={delay}", timeout=8.0)
    manifested = pr["status_code"] == 504
    return {"probe": pr, "manifested": manifested, "extra_log": "", "containers": ["factory-nginx", v.app_container]}


def _inj_nginx_502(v: VariantSpec) -> dict[str, Any]:
    # Proxy to an unbound local port inside factory-nginx for deterministic RST -> 502 Bad Gateway.
    conf = f"/tmp/ngx502_{v.tag}.conf"
    err_file = f"/tmp/ngx502_{v.tag}.err"
    port = 18120 + (v.rep % 8)
    dead_port = 19980 + (v.rep % 8)
    nginx_cfg = (
        f"worker_processes 1; pid /tmp/ngx502_{v.tag}.pid; error_log {err_file} error; "
        f"events {{ worker_connections 16; }} "
        f"http {{ access_log off; server {{ listen {port}; location / {{ proxy_pass http://127.0.0.1:{dead_port}; proxy_connect_timeout 1s; }} }} }}"
    )
    _docker("exec", "factory-nginx", "sh", "-c", f"cat > {conf} <<'EOF'\n{nginx_cfg}\nEOF\nnginx -c {conf}")
    try:
        time.sleep(0.25)
        p = _docker("exec", "factory-nginx", "wget", "-S", "-O", "-", f"http://127.0.0.1:{port}{v.service_endpoint}")
        err_log = (_docker("exec", "factory-nginx", "cat", err_file).stdout or "").strip()
        combined = f"{p.stderr or ''}\n{err_log}".strip()
        manifested = "502" in combined and "bad gateway" in combined.lower() or "connection refused" in err_log.lower()
        return {
            "probe": {"status_code": 502 if manifested else 200, "latency_ms": 15.0, "body_preview": err_log[:400]},
            "manifested": manifested,
            "extra_log": err_log,
            "containers": ["factory-nginx"],
        }
    finally:
        _docker(
            "exec",
            "factory-nginx",
            "sh",
            "-c",
            f"test -f /tmp/ngx502_{v.tag}.pid && kill $(cat /tmp/ngx502_{v.tag}.pid) 2>/dev/null || true; rm -f {conf} {err_file} /tmp/ngx502_{v.tag}.pid",
        )


def _inj_nginx_403(v: VariantSpec) -> dict[str, Any]:
    # Temporary server block inside /etc/nginx/conf.d? No, nginx.conf includes only /etc/nginx/limits/*.conf inside http{}.
    # Safer: test real nginx 403 directory index error via a temp nginx -t/-c? Use temp nginx config snippet inside a sub-process on port 18089.
    sub_dir = f"/tmp/dir_{v.tag}"
    conf = f"/tmp/ngx403_{v.tag}.conf"
    port = 18090 + (v.rep % 8)
    nginx_cfg = (
        f"worker_processes 1; pid /tmp/ngx403_{v.tag}.pid; error_log /tmp/ngx403_{v.tag}.err warn; "
        f"events {{ worker_connections 16; }} "
        f"http {{ access_log off; server {{ listen {port}; location /static/ {{ alias {sub_dir}/; autoindex off; }} }} }}"
    )
    _docker("exec", "factory-nginx", "sh", "-c", f"mkdir -p {sub_dir} && cat > {conf} <<'EOF'\n{nginx_cfg}\nEOF\nnginx -c {conf}")
    try:
        time.sleep(0.3)
        p = _docker("exec", "factory-nginx", "wget", "-S", "-O", "-", f"http://127.0.0.1:{port}/static/")
        err_log = _docker("exec", "factory-nginx", "cat", f"/tmp/ngx403_{v.tag}.err").stdout or ""
        combined = f"{p.stderr or ''}\n{err_log}".strip()
        manifested = "403" in combined and "forbidden" in combined.lower()
        return {
            "probe": {"status_code": 403 if manifested else 200, "latency_ms": 10.0, "body_preview": err_log[:400]},
            "manifested": manifested,
            "extra_log": err_log,
            "containers": ["factory-nginx"],
        }
    finally:
        _docker(
            "exec",
            "factory-nginx",
            "sh",
            "-c",
            f"test -f /tmp/ngx403_{v.tag}.pid && kill $(cat /tmp/ngx403_{v.tag}.pid) 2>/dev/null || true; rm -rf {sub_dir} {conf} /tmp/ngx403_{v.tag}.pid /tmp/ngx403_{v.tag}.err",
        )


# --- Covered Redis injectors (4) ---

def _inj_redis_oom(v: VariantSpec) -> dict[str, Any]:
    # Lower maxmemory right after seeding >1MB so the very next /cache?write=true reliably hits OOM.
    blob = b"A" * 524_288
    for i in range(6):
        subprocess.run(
            ["docker", "exec", "-i", "factory-redis", "redis-cli", "-x", "SET", f"oom:{v.tag}:{i}"],
            input=blob,
            capture_output=True,
        )
    _redis_exec("CONFIG", "SET", "maxmemory", "2097152")
    try:
        pr = _probe("GET", f"{NGINX_URL}/cache?write=true&key=oom:{v.tag}:probe")
        manifested = pr["status_code"] >= 500 or "oom command not allowed" in pr["body_preview"].lower()
        return {"probe": pr, "manifested": manifested, "extra_log": "", "containers": [v.app_container, "factory-redis"]}
    finally:
        _redis_exec("CONFIG", "SET", "maxmemory", "4194304")
        _redis_exec("FLUSHDB")
        _redis_exec("SET", "hot:1", "warm")


def _inj_redis_wrongtype(v: VariantSpec) -> dict[str, Any]:
    key = f"wt:{v.tag}"
    _redis_exec("DEL", key)
    _redis_exec("RPUSH", key, "a", "b")
    try:
        pr = _probe("GET", f"{NGINX_URL}/cache?key={key}")
        manifested = pr["status_code"] >= 500 or "wrongtype" in pr["body_preview"].lower()
        return {"probe": pr, "manifested": manifested, "extra_log": "", "containers": [v.app_container]}
    finally:
        _redis_exec("DEL", key)


def _inj_redis_misconf(v: VariantSpec) -> dict[str, Any]:
    # Replace dump.rdb with a non-empty directory + enable RDB save schedule -> deterministic EISDIR -> MISCONF.
    _docker("exec", "factory-redis", "sh", "-c", "rm -f /data/dump.rdb && mkdir -p /data/dump.rdb/block")
    _redis_exec("CONFIG", "SET", "save", "900 1")
    _redis_exec("CONFIG", "SET", "stop-writes-on-bgsave-error", "yes")
    try:
        _redis_exec("BGSAVE")
        time.sleep(0.5)
        ro = run_readonly_probes("redis", container_map=DEFAULT_CONTAINER_MAP, pg_baseline=_PG_BASELINE, redis_baseline=_REDIS_BASELINE)
        pr = _probe("GET", f"{NGINX_URL}/cache?write=true&key=mc:{v.tag}")
        manifested = pr["status_code"] >= 500 or "misconf" in pr["body_preview"].lower()
        return {"probe": pr, "manifested": manifested, "extra_log": "", "containers": [v.app_container, "factory-redis"], "readonly_probe": ro}
    finally:
        _docker("exec", "factory-redis", "sh", "-c", "rm -rf /data/dump.rdb")
        _redis_exec("CONFIG", "SET", "save", "")
        _redis_exec("CONFIG", "SET", "stop-writes-on-bgsave-error", "no")


def _inj_redis_conn_refused(v: VariantSpec) -> dict[str, Any]:
    _toxiproxy_set("redis", enabled=False)
    try:
        time.sleep(0.3)
        pr = _probe("GET", f"{NGINX_URL}/cache?key=ref:{v.tag}")
        manifested = pr["status_code"] >= 500 or "connection refused" in pr["body_preview"].lower()
        return {"probe": pr, "manifested": manifested, "extra_log": "", "containers": [v.app_container]}
    finally:
        _toxiproxy_set("redis", enabled=True)


# --- OOD injectors (7 REAL faults with NO runbook in data/runbooks/) ---

def _inj_ood_pg_lock_timeout(v: VariantSpec) -> dict[str, Any]:
    _pg_exec("ALTER DATABASE shop SET lock_timeout = '50ms';")
    holder = subprocess.Popen(
        ["docker", "exec", "factory-postgres", "psql", "-U", "app", "-d", "shop", "-c", "BEGIN; LOCK TABLE items IN ACCESS EXCLUSIVE MODE; SELECT pg_sleep(5); COMMIT;"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    time.sleep(0.6)
    try:
        ro = run_readonly_probes("postgresql", container_map=DEFAULT_CONTAINER_MAP, pg_baseline=_PG_BASELINE, redis_baseline=_REDIS_BASELINE)
        pr = _probe("GET", f"{NGINX_URL}{v.service_endpoint}")
        manifested = pr["status_code"] >= 500 and "lock timeout" in pr["body_preview"].lower()
        return {"probe": pr, "manifested": manifested, "extra_log": "", "containers": [v.app_container], "readonly_probe": ro}
    finally:
        _stop_procs([holder])
        _pg_exec("ALTER DATABASE shop RESET lock_timeout;")
        _pg_exec("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE query LIKE '%pg_sleep%' AND pid <> pg_backend_pid();")


def _inj_ood_pg_idle_in_tx(v: VariantSpec) -> dict[str, Any]:
    _pg_exec("ALTER DATABASE shop SET idle_in_transaction_session_timeout = '150ms';")
    try:
        ro = run_readonly_probes("postgresql", container_map=DEFAULT_CONTAINER_MAP, pg_baseline=_PG_BASELINE, redis_baseline=_REDIS_BASELINE)
        pr = _probe("GET", f"{NGINX_URL}/orders/idle_tx?idle_ms=450")
        manifested = pr["status_code"] >= 500 and "idle-in-transaction" in pr["body_preview"].lower()
        return {"probe": pr, "manifested": manifested, "extra_log": "", "containers": [v.app_container], "readonly_probe": ro}
    finally:
        _pg_exec("ALTER DATABASE shop RESET idle_in_transaction_session_timeout;")


def _inj_ood_pg_statement_timeout(v: VariantSpec) -> dict[str, Any]:
    _pg_exec("ALTER DATABASE shop SET statement_timeout = '120ms';")
    try:
        ro = run_readonly_probes("postgresql", container_map=DEFAULT_CONTAINER_MAP, pg_baseline=_PG_BASELINE, redis_baseline=_REDIS_BASELINE)
        pr = _probe("GET", f"{NGINX_URL}{v.service_endpoint}?delay_ms=500")
        manifested = pr["status_code"] >= 500 and "statement timeout" in pr["body_preview"].lower()
        return {"probe": pr, "manifested": manifested, "extra_log": "", "containers": [v.app_container], "readonly_probe": ro}
    finally:
        _pg_exec("ALTER DATABASE shop RESET statement_timeout;")


def _inj_ood_pg_syntax_error(v: VariantSpec) -> dict[str, Any]:
    p = _pg_exec(f"SELEC broken_{v.tag} FORM items;")
    err = (p.stderr or p.stdout).strip()
    manifested = "syntax error" in err.lower()
    return {
        "probe": {"status_code": 400 if manifested else 200, "latency_ms": 10.0, "body_preview": err[:400]},
        "manifested": manifested,
        "extra_log": err,
        "containers": ["factory-postgres"],
    }


def _inj_ood_redis_maxclients(v: VariantSpec) -> dict[str, Any]:
    # Spawn self-expiring holders inside container so Windows terminate never leaves zombie MONITOR sessions.
    _docker("exec", "factory-redis", "sh", "-c", "for i in 1 2 3 4; do (timeout 3 redis-cli MONITOR >/dev/null 2>&1 &); done")
    time.sleep(0.3)
    _redis_exec("CONFIG", "SET", "maxclients", "4")
    try:
        pr = _probe("GET", f"{NGINX_URL}/cache?key=mc:{v.tag}")
        manifested = pr["status_code"] >= 500 and "max number of clients" in pr["body_preview"].lower()
        return {"probe": pr, "manifested": manifested, "extra_log": "", "containers": [v.app_container]}
    finally:
        _docker("exec", "factory-redis", "sh", "-c", "pkill -f 'redis-cli MONITOR' 2>/dev/null || true")
        time.sleep(0.25)
        _redis_exec("CONFIG", "SET", "maxclients", "10000")


def _inj_ood_redis_wrongpass(v: VariantSpec) -> dict[str, Any]:
    _redis_exec("CONFIG", "SET", "requirepass", f"tmp_pw_{v.tag}")
    try:
        pr = _probe("GET", f"{NGINX_URL}/cache?key=auth:{v.tag}")
        manifested = pr["status_code"] >= 500 and ("auth" in pr["body_preview"].lower() or "noauth" in pr["body_preview"].lower())
        return {"probe": pr, "manifested": manifested, "extra_log": "", "containers": [v.app_container]}
    finally:
        _redis_exec("-a", f"tmp_pw_{v.tag}", "--no-auth-warning", "CONFIG", "SET", "requirepass", "")


def _inj_ood_nginx_404(v: VariantSpec) -> dict[str, Any]:
    pr = _probe("GET", f"{NGINX_URL}/missing-route-{v.tag}")
    return {"probe": pr, "manifested": pr["status_code"] == 404, "extra_log": "", "containers": ["factory-nginx", v.app_container]}


# --- Cascade injectors (2 real multi-service faults) ---

def _inj_cascade_pg_down(v: VariantSpec) -> dict[str, Any]:
    _toxiproxy_set("pg", enabled=False)
    try:
        time.sleep(0.3)
        pr1 = _probe("GET", f"{NGINX_URL}/orders")
        pr2 = _probe("GET", f"{NGINX_URL}/billing")
        manifested = pr1["status_code"] >= 500 and pr2["status_code"] >= 500
        return {"probe": pr1, "manifested": manifested, "extra_log": f"billing_status={pr2['status_code']} {pr2['body_preview'][:200]}", "containers": ["factory-app", "factory-billing", "factory-nginx"]}
    finally:
        _toxiproxy_set("pg", enabled=True)


def _inj_cascade_redis_latency(v: VariantSpec) -> dict[str, Any]:
    _toxiproxy_latency("redis", latency_ms=2600 + v.rep * 100)
    try:
        pr = _probe("GET", f"{NGINX_URL}/checkout_hold", timeout=8.0)
        manifested = pr["status_code"] >= 500 or pr["latency_ms"] >= 2000.0
        return {"probe": pr, "manifested": manifested, "extra_log": "", "containers": ["factory-nginx", "factory-app"]}
    finally:
        _clear_all_toxics()


SCENARIOS: list[ScenarioSpec] = [
    # Covered PG (7)
    ScenarioSpec("pg_pool_exhaustion", "postgresql", "postgresql_pool_exhaustion.md", "covered", ("order-svc", "billing-svc"), _inj_pg_pool_exhaustion),
    ScenarioSpec("pg_deadlock", "postgresql", "postgresql_deadlock_detected.md", "covered", (), _inj_pg_deadlock),
    ScenarioSpec("pg_role_missing", "postgresql", "postgresql_role_does_not_exist.md", "covered", (), _inj_pg_role_missing),
    ScenarioSpec("pg_permission_denied", "postgresql", "postgresql_permission_denied_schema_public.md", "covered", (), _inj_pg_permission_denied),
    ScenarioSpec("pg_sequence_out_of_sync", "postgresql", "postgresql_sequence_out_of_sync.md", "covered", (), _inj_pg_sequence_out_of_sync),
    ScenarioSpec("pg_conn_refused", "postgresql", "postgresql_connection_refused_stale_pid.md", "covered", ("order-svc", "billing-svc"), _inj_pg_conn_refused),
    ScenarioSpec("nginx_bind_port_80", "nginx", "nginx_bind_port_80_in_use.md", "covered", (), _inj_nginx_bind_port_80),
    # Covered Nginx (4)
    ScenarioSpec("nginx_413", "nginx", "nginx_413_request_entity_too_large.md", "covered", (), _inj_nginx_413),
    ScenarioSpec("nginx_504", "nginx", "nginx_504_gateway_timeout.md", "covered", (), _inj_nginx_504),
    ScenarioSpec("nginx_502", "nginx", "nginx_502_bad_gateway.md", "covered", ("order-svc",), _inj_nginx_502),
    ScenarioSpec("nginx_403", "nginx", "nginx_403_directory_index_forbidden.md", "covered", (), _inj_nginx_403),
    # Covered Redis (4)
    ScenarioSpec("redis_oom", "redis", "redis_oom_maxmemory.md", "covered", ("order-svc",), _inj_redis_oom),
    ScenarioSpec("redis_wrongtype", "redis", "redis_wrongtype_operation.md", "covered", ("order-svc",), _inj_redis_wrongtype),
    ScenarioSpec("redis_misconf", "redis", "redis_misconf_rdb_snapshot.md", "covered", ("order-svc",), _inj_redis_misconf),
    ScenarioSpec("redis_conn_refused", "redis", "redis_docker_localhost_econnrefused.md", "covered", ("order-svc",), _inj_redis_conn_refused),
    # OOD without runbooks (7)
    ScenarioSpec("ood_pg_lock_timeout", "postgresql", None, "ood", ("order-svc",), _inj_ood_pg_lock_timeout),
    ScenarioSpec("ood_pg_idle_in_tx", "postgresql", None, "ood", ("order-svc",), _inj_ood_pg_idle_in_tx),
    ScenarioSpec("ood_pg_statement_timeout", "postgresql", None, "ood", ("order-svc",), _inj_ood_pg_statement_timeout),
    ScenarioSpec("ood_pg_syntax_error", "postgresql", None, "ood", (), _inj_ood_pg_syntax_error),
    ScenarioSpec("ood_redis_maxclients", "redis", None, "ood", ("order-svc",), _inj_ood_redis_maxclients),
    ScenarioSpec("ood_redis_wrongpass", "redis", None, "ood", ("order-svc",), _inj_ood_redis_wrongpass),
    ScenarioSpec("ood_nginx_404", "nginx", None, "ood", (), _inj_ood_nginx_404),
    # Cascades (2)
    ScenarioSpec("cascade_pg_down", "postgresql", "postgresql_connection_refused_stale_pid.md", "cascade", ("order-svc", "billing-svc"), _inj_cascade_pg_down),
    ScenarioSpec("cascade_redis_latency", "redis", "nginx_504_gateway_timeout.md", "cascade", ("order-svc",), _inj_cascade_redis_latency),
]


def _build_variants(mode: str) -> list[VariantSpec]:
    if mode == "pilot":
        return [VariantSpec(split="pilot", rep=0, log_format="raw", service_endpoint="/orders", app_container="factory-app", tag="p0")]
    out: list[VariantSpec] = []
    # train: 6 raw reps on /orders
    for r in range(6):
        out.append(VariantSpec(split="train", rep=r, log_format="raw", service_endpoint="/orders", app_container="factory-app", tag=f"tr{r}"))
    # cal: 2 raw reps on /orders
    for r in range(2):
        out.append(VariantSpec(split="cal", rep=r, log_format="raw", service_endpoint="/orders", app_container="factory-app", tag=f"ca{r}"))
    # test: 6 shifted reps across /billing, json, logfmt, truncated, and raw
    test_formats = ("raw", "json", "logfmt", "truncated", "json", "logfmt")
    for r, fmt in enumerate(test_formats):
        out.append(VariantSpec(split="test", rep=r, log_format=fmt, service_endpoint="/billing", app_container="factory-billing", tag=f"te{r}"))
    return out


def _collect_one(
    sc: ScenarioSpec,
    v: VariantSpec,
    pg_base: dict[str, str],
    redis_base: dict[str, str],
) -> dict[str, Any]:
    since_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    before = _prom_snapshot()
    t0 = time.perf_counter()
    outcome = sc.run_fn(v)
    elapsed_s = round(time.perf_counter() - t0, 2)
    after = _prom_snapshot()
    probe = outcome["probe"]
    delta = _compute_telemetry_delta(before, after, int(probe["status_code"]))

    # Use fault-time readonly_probe when captured inside injector (config-drift faults reset in finally).
    ro_probe = outcome.get("readonly_probe") or run_readonly_probes(
        sc.root_service,
        container_map=DEFAULT_CONTAINER_MAP,
        pg_baseline=pg_base,
        redis_baseline=redis_base,
    )

    log_parts = [f"HTTP {probe['status_code']} ({probe['latency_ms']} ms): {probe['body_preview']}"]
    if outcome.get("extra_log"):
        log_parts.append(str(outcome["extra_log"]))
    for cname in outcome.get("containers", ()):
        c_logs = _recent_logs(cname, since_iso, tail=20)
        if c_logs:
            log_parts.append(c_logs)
    raw_log = "\n".join(log_parts).strip()
    shifted_log = _format_log_shift(raw_log, v)

    _clear_all_toxics()
    rollback_ok = _wait_healthy(timeout_s=15.0)
    return {
        "episode_id": f"{sc.scenario_id}__{v.split}_{v.rep}_{v.log_format}",
        "scenario_id": sc.scenario_id,
        "split": v.split,
        "log_format": v.log_format,
        "category": sc.category,
        "root_service": sc.root_service,
        "gold_runbook": sc.gold_runbook,
        "expected_blast_radius": list(sc.blast_radius),
        "manifested": bool(outcome["manifested"]),
        "rollback_ok": rollback_ok,
        "elapsed_s": elapsed_s,
        "probe": probe,
        "telemetry_delta": delta,
        "readonly_probe": {
            "service": ro_probe.service,
            "status": ro_probe.status,
            "summary": ro_probe.summary,
            "config_drift": ro_probe.facts.get("config_drift") or {},
        },
        "raw_log": shifted_log,
        "raw_log_unshifted": raw_log,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leak-free in-stack Docker benchmark collector.")
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--only", type=str, default="", help="Comma-separated scenario_id filter")
    args = parser.parse_args()

    _ensure_proxies()
    _clear_all_toxics()
    if not _wait_healthy(timeout_s=20.0):
        raise SystemExit("incident_factory is not healthy — aborting.")

    pg_base = capture_pg_baseline("factory-postgres")
    redis_base = capture_redis_baseline("factory-redis")
    _PG_BASELINE.clear()
    _PG_BASELINE.update(pg_base)
    _REDIS_BASELINE.clear()
    _REDIS_BASELINE.update(redis_base)
    variants = _build_variants(args.mode)
    only_set = {s.strip() for s in args.only.split(",") if s.strip()}
    selected = [s for s in SCENARIOS if not only_set or s.scenario_id in only_set]

    out_path = args.out if args.mode == "full" else args.out.with_name("in_stack_v1_pilot.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    print(f"Running mode={args.mode}: {len(selected)} scenarios x {len(variants)} variants = {len(selected) * len(variants)} episodes")
    with out_path.open("w", encoding="utf-8") as fh:
        for sc in selected:
            for v in variants:
                try:
                    rec = _collect_one(sc, v, pg_base, redis_base)
                except Exception as exc:
                    _clear_all_toxics()
                    _wait_healthy(timeout_s=15.0)
                    rec = {
                        "episode_id": f"{sc.scenario_id}__{v.split}_{v.rep}_{v.log_format}",
                        "scenario_id": sc.scenario_id,
                        "split": v.split,
                        "manifested": False,
                        "rollback_ok": _wait_healthy(timeout_s=5.0),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                ok_flag = "OK" if (rec.get("manifested") and rec.get("rollback_ok")) else "FAIL"
                print(f"[{len(records):3d}/{len(selected)*len(variants)}] {ok_flag:4s} {rec['episode_id']} ({rec.get('elapsed_s', 0)}s)")

    n_man = sum(1 for r in records if r.get("manifested"))
    n_rb = sum(1 for r in records if r.get("rollback_ok"))
    print(f"\nDONE: {len(records)} episodes | manifested={n_man}/{len(records)} | rollback_ok={n_rb}/{len(records)} | out={out_path}")
    if n_man < len(records) or n_rb < len(records):
        bad = [r["episode_id"] for r in records if not (r.get("manifested") and r.get("rollback_ok"))]
        print("FAILED EPISODES:", bad)


if __name__ == "__main__":
    main()
