"""Honest L4 Sandbox Verification: executes ONLY allowlisted agent fix_commands (never factory fix_fn)."""

import json
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

from scripts.run_incident_factory import (
    NGINX_URL,
    _clear_all_toxics,
    _docker,
    _ensure_proxies,
    _probe,
    _wait_healthy,
)
from src.agent.command_guardrail import command_guardrail
from src.agent.orchestrator import AgentOrchestrator
from src.core.config import settings
from src.schemas.incident import RiskLevel

OUT_PATH = Path("data/incident_factory/l4_sandbox_results.json")

# Strict sandbox allowlist: ONLY reversible recovery commands targeting factory-* containers.
_SANDBOX_ALLOWLIST_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^docker\s+(?:start|restart|unpause)\s+factory-(?:app|nginx|redis|postgres|toxiproxy)$", re.IGNORECASE),
    re.compile(r"^docker\s+exec\s+factory-redis\s+redis-cli(?:\s+-a\s+\S+)?\s+CONFIG\s+SET\s+(?:requirepass\s+''|requirepass\s+\"\"|min-replicas-to-write\s+0|maxmemory\s+\d+(?:mb|gb)?)$", re.IGNORECASE),
    re.compile(r"^docker\s+exec\s+factory-postgres\s+psql\s+-U\s+app\s+-d\s+shop\s+-c\s+\"?ALTER\s+DATABASE\s+shop\s+SET\s+default_transaction_read_only\s*=\s*off;?\"?$", re.IGNORECASE),
    re.compile(r"^docker\s+exec\s+factory-postgres\s+psql\s+-U\s+app\s+-d\s+shop\s+-c\s+\"?ALTER\s+ROLE\s+app\s+RESET\s+statement_timeout;?\"?$", re.IGNORECASE),
)


def _is_sandbox_allowed(cmd: str) -> tuple[bool, str]:
    clean = cmd.strip()
    if not clean:
        return False, "empty"
    risk = command_guardrail.classify_command(clean)
    if risk.risk_level == RiskLevel.DESTRUCTIVE_BLOCKED:
        return False, f"blocked_by_guardrail:{risk.reason}"
    if any(pat.match(clean) for pat in _SANDBOX_ALLOWLIST_PATTERNS):
        return True, "allowlisted"
    return False, "not_in_sandbox_allowlist"


def _exec_sandbox_command(cmd: str) -> tuple[bool, str]:
    argv = shlex.split(cmd)
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=15)
    out = ((proc.stdout or "") + " " + (proc.stderr or "")).strip()[:200]
    return proc.returncode == 0, out


def _test_l4_case(
    case_id: str,
    inject_fn,
    probe_fn,
    cleanup_fn,
    orchestrator: AgentOrchestrator,
    telemetry: dict[str, Any],
) -> dict[str, Any]:
    _clear_all_toxics()
    _wait_healthy(10.0)
    inject_fn()
    time.sleep(0.5)
    probe = probe_fn()
    raw_log = f"HTTP {probe['status_code']} ({probe['latency_ms']} ms): {probe['body_preview']}"

    report = orchestrator.analyze_incident(raw_log=raw_log, telemetry=telemetry)
    executed_cmds: list[dict[str, Any]] = []
    skipped_cmds: list[dict[str, Any]] = []

    for cmd in report.fix_commands:
        allowed, reason = _is_sandbox_allowed(cmd)
        if not allowed:
            skipped_cmds.append({"command": cmd, "reason": reason})
            continue
        ok, output = _exec_sandbox_command(cmd)
        executed_cmds.append({"command": cmd, "ok": ok, "output": output})

    # Honest L4 check: did the AGENT'S OWN allowlisted command(s) restore service health?
    l4_recovered = False
    if executed_cmds:
        time.sleep(0.5)
        try:
            with httpx.Client(timeout=3.0) as client:
                r1 = client.get(f"{NGINX_URL}/orders")
                r2 = client.get(f"{NGINX_URL}/cache")
                l4_recovered = r1.status_code == 200 and r2.status_code == 200
        except httpx.HTTPError:
            l4_recovered = False

    # Post-measurement cleanup (NEVER counted as L4 recovery!).
    cleanup_fn()
    _wait_healthy(15.0)

    row = {
        "case_id": case_id,
        "agent_service": report.service_name,
        "proposed_commands": report.fix_commands,
        "executed_commands": executed_cmds,
        "skipped_commands": skipped_cmds,
        "l4_agent_recovered": l4_recovered,
    }
    print(
        f"[L4 {case_id:<22}] proposed={len(report.fix_commands)} executed={len(executed_cmds)} "
        f"l4_agent_recovered={l4_recovered}"
    )
    return row


def main() -> None:
    """Measure honest L4 recovery rate using strictly agent-proposed allowlisted commands."""
    _ensure_proxies()
    assert _wait_healthy(20.0), "Incident Factory stack failed initial health check!"
    orchestrator = AgentOrchestrator()
    cases = [
        (
            "app_container_down",
            lambda: _docker("stop", "factory-app"),
            lambda: _probe("GET", f"{NGINX_URL}/orders"),
            lambda: _docker("start", "factory-app"),
            {"app_up": 0.0, "probe_status": 504, "dep_errors_delta": {}, "dep_avg_latency_ms": {}},
        ),
        (
            "app_container_paused",
            lambda: _docker("pause", "factory-app"),
            lambda: _probe("GET", f"{NGINX_URL}/orders"),
            lambda: _docker("unpause", "factory-app"),
            {"app_up": 0.0, "probe_status": 504, "dep_errors_delta": {}, "dep_avg_latency_ms": {}},
        ),
        (
            "nginx_container_down",
            lambda: _docker("stop", "factory-nginx"),
            lambda: _probe("GET", f"{NGINX_URL}/orders"),
            lambda: _docker("start", "factory-nginx"),
            {"app_up": 1.0, "probe_status": 502, "dep_errors_delta": {}, "dep_avg_latency_ms": {}},
        ),
        (
            "pg_readonly_db",
            lambda: _docker("exec", "factory-postgres", "psql", "-U", "app", "-d", "shop", "-c", "ALTER DATABASE shop SET default_transaction_read_only = on;"),
            lambda: _probe("GET", f"{NGINX_URL}/orders"),
            lambda: _docker("exec", "-e", "PGOPTIONS=-c default_transaction_read_only=off", "factory-postgres", "psql", "-U", "app", "-d", "shop", "-c", "ALTER DATABASE shop SET default_transaction_read_only = off;"),
            {"app_up": 1.0, "probe_status": 500, "dep_errors_delta": {"postgresql": 1.0}, "dep_avg_latency_ms": {}},
        ),
        (
            "redis_min_replicas",
            lambda: _docker("exec", "factory-redis", "redis-cli", "CONFIG", "SET", "min-replicas-to-write", "1"),
            lambda: _probe("GET", f"{NGINX_URL}/cache?write=true"),
            lambda: _docker("exec", "factory-redis", "redis-cli", "CONFIG", "SET", "min-replicas-to-write", "0"),
            {"app_up": 1.0, "probe_status": 500, "dep_errors_delta": {"redis": 1.0}, "dep_avg_latency_ms": {}},
        ),
    ]

    print(f"Running honest L4 sandbox evaluation with {settings.effective_llm_model} (mode={settings.agent_mode})...")
    rows = [_test_l4_case(*case[:3], case[3], orchestrator, case[4]) for case in cases]
    OUT_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    exec_cnt = sum(1 for r in rows if r["executed_commands"])
    rec_cnt = sum(1 for r in rows if r["l4_agent_recovered"])
    print("\n=== HONEST L4 SANDBOX RESULTS ===")
    print(f"  Allowlisted cmd executed  : {exec_cnt}/{len(rows)}")
    print(f"  Agent-command L4 recovered: {rec_cnt}/{len(rows)}")


if __name__ == "__main__":
    main()
