"""Reproducible end-to-end closed-loop demo against a live incident-triage-api instance.

Exercises:
  1. (Optional --loki-url) Push a real error log line to Loki and send a dry Alertmanager webhook
  2. Cold /api/v1/analyze on a covered incident (nginx_413)
  3. 1st 👍 (operator_id='alice') -> repeat /api/v1/analyze -> FAST_ASSIST (2-tier anti-poisoning)
  4. 2nd 👍 (operator_id='bob')   -> repeat /api/v1/analyze -> FAST_JEV (FAST_PATH)
  5. (Optional --run-demote) force_slow_path=true -> repeat /api/v1/analyze -> demoted back to FAST_ASSIST
  6. OOD incident (pg_lock_timeout) -> must NOT route to FAST_JEV
  7. Optional cleanup of created demo exemplars (--no-cleanup to keep them) + shadow pilot report summary
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

COVERED_SERVICE = "nginx"
COVERED_LOG = (
    '2026/12/31 12:00:01 [error] 42#42: *99 client intended to send too large body: '
    '3145728 bytes, request: "POST /demo-closed-loop HTTP/1.1"'
)
COVERED_RUNBOOK = "nginx_413_request_entity_too_large.md"

OOD_SERVICE = "postgresql"
OOD_LOG = "ERROR: canceling statement due to lock timeout\nSQLSTATE 55P03: LockNotAvailable on relation demo_orders"


def build_loki_push_payload(service: str, message: str, *, ts_ns: int | None = None) -> dict[str, Any]:
    stamp = str(ts_ns if ts_ns is not None else int(time.time() * 1_000_000_000))
    return {
        "streams": [
            {
                "stream": {"service": service},
                "values": [[stamp, message]],
            }
        ]
    }


def build_dry_alertmanager_payload(service: str = "billing-svc") -> dict[str, Any]:
    return {
        "status": "firing",
        "alerts": [
            {
                "status": "firing",
                "labels": {"alertname": "DemoHighErrorRate", "service": service, "severity": "critical"},
                "annotations": {"summary": f"HighErrorRate on {service}"},
                "fingerprint": f"demo-{service}-{int(time.time())}",
            }
        ],
    }


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    api_key: str = "",
    timeout: float = 60.0,
) -> tuple[int, dict[str, Any]]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="ignore").strip()
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"raw": body}


def _list_exemplar_ids(base_url: str, api_key: str) -> set[str]:
    code, body = _http_json("GET", f"{base_url}/api/v1/jev/exemplars?limit=200", api_key=api_key, timeout=10)
    if code != 200:
        return set()
    return {str(row.get("id")) for row in body.get("exemplars") or [] if row.get("id")}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run closed-loop SRE-Jev demo against a live API.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--loki-url", default="", help="Optional Loki base URL (e.g. http://127.0.0.1:13100)")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--run-demote", action="store_true", help="Also exercise implicit force_slow_path demotion")
    parser.add_argument("--no-cleanup", action="store_true", help="Keep demo exemplars in ExemplarMemory")
    parser.add_argument("--dry-run", action="store_true", help="Print planned payloads without making HTTP requests")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    if args.dry_run:
        plan = {
            "base_url": base,
            "loki_push": build_loki_push_payload("billing-svc", "ERROR: connection refused to postgres:5432"),
            "alertmanager_webhook": build_dry_alertmanager_payload("billing-svc"),
            "covered_step": {"service": COVERED_SERVICE, "runbook": COVERED_RUNBOOK},
            "ood_step": {"service": OOD_SERVICE, "expected_not": "FAST_JEV"},
        }
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    before_ids = _list_exemplar_ids(base, args.api_key)
    results: list[tuple[str, str, str]] = []

    if args.loki_url:
        loki_base = args.loki_url.rstrip("/")
        code, _ = _http_json(
            "POST",
            f"{loki_base}/loki/api/v1/push",
            build_loki_push_payload("billing-svc", "ERROR: OperationalError connection refused to postgres:5432"),
            timeout=10,
        )
        results.append(("loki_push", f"HTTP {code}", "pushed error line for billing-svc"))
        code, body = _http_json(
            "POST",
            f"{base}/api/v1/webhooks/alertmanager",
            build_dry_alertmanager_payload("billing-svc"),
            api_key=args.api_key,
            timeout=args.timeout,
        )
        results.append(("alertmanager_dry", f"HTTP {code}", str(body.get("status") or body)))

    code, r_cold = _http_json(
        "POST",
        f"{base}/api/v1/analyze",
        {"raw_log": COVERED_LOG, "service": COVERED_SERVICE},
        api_key=args.api_key,
        timeout=args.timeout,
    )
    results.append(("1_cold_covered", str(r_cold.get("execution_route") or f"HTTP {code}"), str(r_cold.get("runbook_source") or "")))

    _http_json(
        "POST",
        f"{base}/api/v1/feedback",
        {
            "cleaned_log": COVERED_LOG,
            "service_name": COVERED_SERVICE,
            "runbook_source": COVERED_RUNBOOK,
            "helpful": True,
            "operator_id": "demo-alice",
            "synthesize_runbook": False,
        },
        api_key=args.api_key,
        timeout=10,
    )
    code, r_one = _http_json(
        "POST",
        f"{base}/api/v1/analyze",
        {"raw_log": COVERED_LOG, "service": COVERED_SERVICE},
        api_key=args.api_key,
        timeout=args.timeout,
    )
    results.append(("2_after_1st_like", str(r_one.get("execution_route") or f"HTTP {code}"), str(r_one.get("runbook_source") or "")))

    _http_json(
        "POST",
        f"{base}/api/v1/feedback",
        {
            "cleaned_log": COVERED_LOG,
            "service_name": COVERED_SERVICE,
            "runbook_source": COVERED_RUNBOOK,
            "helpful": True,
            "operator_id": "demo-bob",
            "synthesize_runbook": False,
        },
        api_key=args.api_key,
        timeout=10,
    )
    code, r_two = _http_json(
        "POST",
        f"{base}/api/v1/analyze",
        {"raw_log": COVERED_LOG, "service": COVERED_SERVICE},
        api_key=args.api_key,
        timeout=args.timeout,
    )
    results.append(("3_after_2nd_like", str(r_two.get("execution_route") or f"HTTP {code}"), str(r_two.get("runbook_source") or "")))

    if args.run_demote:
        _http_json(
            "POST",
            f"{base}/api/v1/analyze",
            {"raw_log": COVERED_LOG, "service": COVERED_SERVICE, "force_slow_path": True},
            api_key=args.api_key,
            timeout=args.timeout,
        )
        code, r_dem = _http_json(
            "POST",
            f"{base}/api/v1/analyze",
            {"raw_log": COVERED_LOG, "service": COVERED_SERVICE},
            api_key=args.api_key,
            timeout=args.timeout,
        )
        results.append(("4_after_demote", str(r_dem.get("execution_route") or f"HTTP {code}"), str(r_dem.get("runbook_source") or "")))

    code, r_ood = _http_json(
        "POST",
        f"{base}/api/v1/analyze",
        {"raw_log": OOD_LOG, "service": OOD_SERVICE},
        api_key=args.api_key,
        timeout=args.timeout,
    )
    ood_route = str(r_ood.get("execution_route") or f"HTTP {code}")
    results.append(("5_ood_guard", ood_route, str(r_ood.get("runbook_source") or "")))

    if not args.no_cleanup:
        after_ids = _list_exemplar_ids(base, args.api_key)
        for ex_id in sorted(after_ids - before_ids):
            _http_json("DELETE", f"{base}/api/v1/jev/exemplars/{ex_id}", api_key=args.api_key, timeout=10)

    print("| Step | Route | Detail |")
    print("| --- | --- | --- |")
    for step, route, detail in results:
        print(f"| `{step}` | `{route}` | `{detail}` |")

    if Path("data/jev_models/shadow_decisions.jsonl").exists():
        print("\nRun `python scripts/shadow_pilot_report.py --since-days 7` for full pilot metrics.")

    if ood_route == "FAST_JEV":
        print("FAIL: OOD incident unexpectedly routed to FAST_JEV", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
