"""Option B: Live Docker L4 oracle auto-labeling + unified calibration dataset (A + B).

1. Mechanically verifies our 3 reversible runbook execution-templates directly against
   the running ``incident_factory`` containers (strictly before cleanup rollback) to record
   ground-truth L4 recovery labels (zero LLM calls, zero manual labeling).
2. Loads all manifested Docker chaos episodes across Stages 1-4 (50 episodes total) and
   constructs strict non-self ``incident-to-incident`` pairs with real ``MiniLM-L12`` embeddings:
   - Positive (label=1): same service & same canonical fault/runbook from a distinct episode.
   - Hard negative (label=0): same service, DIFFERENT fault_type (sibling collision stress test).
3. Merges Option A (``data/real_incidents_se.jsonl``, StackOverflow CC BY-SA) and Option B
   (``data/real_incidents_chaos.jsonl``) into ``data/real_incidents_unified.jsonl`` (gitignored)
   and runs leak-free calibration separately on A, B, and A+B.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from scripts.calibrate_real_incidents import calibrate
from scripts.eval_l4_sandbox import _fill_pg_connections_long, _is_sandbox_allowed, _reset_nginx_body_limit
from scripts.run_incident_factory import (
    NGINX_URL,
    _cleanup_pg_sleep,
    _clear_all_toxics,
    _docker,
    _ensure_proxies,
    _probe,
    _wait_healthy,
)
from src.agent.execution_templates import parse_execution_templates, render_template
from src.agent.tools.log_parser import extract_high_signal_query, strip_transport_wrappers
from src.core.config import settings
from src.core.sanitizer import sanitize_log
from src.jev.features import _canonical_service

EPISODE_FILES = (
    ("stage1_dev", Path("data/incident_factory/episodes.jsonl")),
    ("stage1_unseen", Path("data/incident_factory/unseen_episodes.jsonl")),
    ("stage2_dev", Path("data/incident_factory/factory_v2_episodes.jsonl")),
    ("stage2_unseen_v2", Path("data/incident_factory/unseen_v2_episodes.jsonl")),
    ("stage3_unseen_v3", Path("data/incident_factory/unseen_v3_episodes.jsonl")),
    ("stage4_unseen_v4", Path("data/incident_factory/unseen_v4_episodes.jsonl")),
)

SE_JSONL = Path("data/real_incidents_se.jsonl")
CHAOS_JSONL = Path("data/real_incidents_chaos.jsonl")
UNIFIED_JSONL = Path("data/real_incidents_unified.jsonl")
REPORT_JSON = Path("data/incident_factory/unified_calibration_report.json")


def _unit_matrix(vectors: list[list[float]]) -> np.ndarray:
    mat = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    return mat / norms


def _canonical_fault_key(ep: dict[str, Any]) -> str:
    """Normalize equivalent fault aliases across Stage 1-4 JSONL files without altering labels."""
    hint = str(ep.get("runbook_hint") or "").strip().lower().removesuffix(".md")
    if hint:
        return hint
    ft = str(ep.get("fault_type") or "").strip().lower()
    if "pool" in ft:
        return "postgresql_pool_exhaustion"
    if "oom" in ft:
        return "redis_oom_maxmemory"
    if "413" in ft:
        return "nginx_413_request_entity_too_large"
    if "504" in ft:
        return "nginx_504_gateway_timeout"
    if "wrongtype" in ft:
        return "redis_wrongtype_operation"
    if "refused" in ft and "pg" in ft:
        return "postgresql_connection_refused_stale_pid"
    return ft or "unknown"


def _run_template_exec(cmd: str) -> tuple[bool, str]:
    allowed, reason = _is_sandbox_allowed(cmd)
    if not allowed:
        return False, reason
    proc = subprocess.run(shlex.split(cmd), capture_output=True, text=True, timeout=15)
    out = ((proc.stdout or "") + " " + (proc.stderr or "")).strip()[:160]
    return proc.returncode == 0, out


def verify_live_l4_templates() -> list[dict[str, Any]]:
    """Run live mechanical L4 oracle checks on the 3 reversible runbook templates."""
    _ensure_proxies()
    if not _wait_healthy(20.0):
        raise RuntimeError("incident_factory stack is not healthy")

    env_ctx = {
        "postgresql": {"container": "factory-postgres", "user": "app", "database": "shop", "long_query_seconds": 1},
        "redis": {"container": "factory-redis", "maxmemory": "16mb"},
        "nginx": {"container": "factory-nginx", "max_body_size": "10m"},
    }
    results: list[dict[str, Any]] = []
    pg_procs: list[subprocess.Popen[str]] = []

    specs = [
        (
            "nginx_413_payload",
            "nginx",
            "nginx_413_request_entity_too_large.md",
            _reset_nginx_body_limit,
            lambda: _probe("POST", f"{NGINX_URL}/orders/upload", content=b"A" * 131072),
            lambda: httpx.post(f"{NGINX_URL}/orders/upload", content=b"A" * 131072, timeout=4.0).status_code == 200,
            _reset_nginx_body_limit,
        ),
        (
            "redis_oom_maxmemory",
            "redis",
            "redis_oom_maxmemory.md",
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
            lambda: _probe("GET", f"{NGINX_URL}/cache?write=true"),
            lambda: httpx.get(f"{NGINX_URL}/cache?write=true", timeout=4.0).status_code == 200,
            lambda: (
                _docker("exec", "factory-redis", "redis-cli", "CONFIG", "SET", "maxmemory", "4mb"),
                _docker("exec", "factory-redis", "redis-cli", "CONFIG", "SET", "maxmemory-policy", "noeviction"),
                _docker(
                    "exec", "factory-app", "python", "-c",
                    "import redis; c=redis.Redis(host='redis',port=6379); "
                    "ks=c.keys('oom:*')+c.keys('tmp:*'); ks and c.delete(*ks)",
                ),
            ),
        ),
        (
            "pg_pool_exhaustion",
            "postgresql",
            "postgresql_pool_exhaustion.md",
            lambda: pg_procs.extend(_fill_pg_connections_long(45)),
            lambda: _probe("GET", f"{NGINX_URL}/orders"),
            lambda: httpx.get(f"{NGINX_URL}/orders", timeout=4.0).status_code == 200,
            lambda: (_cleanup_pg_sleep(pg_procs), pg_procs.clear()),
        ),
    ]

    for case_id, svc, runbook_name, inject_fn, probe_fn, healthy_fn, cleanup_fn in specs:
        _clear_all_toxics()
        _wait_healthy(15.0)
        inject_fn()
        time.sleep(0.5)
        probe = probe_fn()
        md = (Path("data/runbooks") / runbook_name).read_text(encoding="utf-8")
        templates = parse_execution_templates(md)
        executed: list[dict[str, Any]] = []
        for tpl in templates:
            rendered = render_template(tpl, env_context=env_ctx)
            if not rendered.ok or not rendered.command:
                executed.append({"template": tpl.id, "ok": False, "output": rendered.error or "render_failed"})
                continue
            ok, out = _run_template_exec(rendered.command)
            executed.append({"template": tpl.id, "ok": ok, "output": out})

        recovered = False
        for _ in range(5):
            time.sleep(0.5)
            try:
                if healthy_fn():
                    recovered = True
                    break
            except httpx.HTTPError:
                continue

        cleanup_fn()
        _wait_healthy(15.0)
        raw_log = sanitize_log(f"HTTP {probe['status_code']} ({probe['latency_ms']} ms): {probe['body_preview']}")
        row = {
            "case_id": case_id,
            "service": svc,
            "runbook_source": runbook_name,
            "probe_status_before": probe["status_code"],
            "l4_recovered": recovered,
            "executed_count": sum(1 for e in executed if e["ok"]),
            "templates_total": len(templates),
            "raw_log": raw_log,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        results.append(row)
        print(
            f"[L4 oracle {case_id:<20}] before={probe['status_code']} "
            f"exec={row['executed_count']}/{row['templates_total']} recovered={recovered}"
        )
    return results


def load_chaos_episodes() -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    for stage_idx, (stage_name, path) in enumerate(EPISODE_FILES, start=1):
        if not path.exists():
            continue
        for row_idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            ep = json.loads(line)
            if ep.get("fault_manifested") is False:
                continue
            svc = _canonical_service(ep.get("root_service") or ep.get("service"))
            raw_log = sanitize_log(str(ep.get("raw_log") or ""))
            if not svc or not raw_log.strip():
                continue
            # Preserve chronological ordering across Stage 1 -> Stage 4.
            ts = f"2026-12-{10 + stage_idx:02d}T12:{row_idx:02d}:00Z"
            episodes.append(
                {
                    "stage": stage_name,
                    "episode_id": str(ep.get("episode_id") or f"{stage_name}_{row_idx}"),
                    "service": svc,
                    "fault_key": _canonical_fault_key(ep),
                    "runbook_hint": str(ep.get("runbook_hint") or "").strip(),
                    "raw_log": raw_log,
                    "query_text": strip_transport_wrappers(extract_high_signal_query(raw_log)) or raw_log[:300],
                    "timestamp": ts,
                }
            )
    return episodes


def build_chaos_and_unified(*, skip_live_l4: bool = False) -> dict[str, Any]:
    l4_oracle = [] if skip_live_l4 else verify_live_l4_templates()
    episodes = load_chaos_episodes()

    # Append live L4-verified recovery rows as fresh Stage 5 episodes (oracle label=1 iff recovered!).
    for idx, row in enumerate(l4_oracle):
        if row["l4_recovered"]:
            episodes.append(
                {
                    "stage": "stage5_live_l4_oracle",
                    "episode_id": f"l4_oracle_{row['case_id']}",
                    "service": _canonical_service(row["service"]),
                    "fault_key": Path(row["runbook_source"]).stem,
                    "runbook_hint": row["runbook_source"],
                    "raw_log": row["raw_log"],
                    "query_text": strip_transport_wrappers(extract_high_signal_query(row["raw_log"])) or row["raw_log"],
                    "timestamp": f"2026-12-30T00:{idx:02d}:00Z",
                }
            )

    from src.rag.vector_store import VectorStoreManager

    store = VectorStoreManager()
    print(f"Embedding {len(episodes)} manifested Docker chaos episodes with {settings.embedding_model}...")
    mat = _unit_matrix(store.generate_embeddings([e["query_text"] for e in episodes], is_query=True))

    chaos_rows: list[dict[str, Any]] = []
    for i, ep in enumerate(episodes):
        svc = ep["service"]
        fk = ep["fault_key"]
        same_svc_pos: list[float] = []
        same_svc_neg: list[float] = []
        for j, other in enumerate(episodes):
            if i == j or other["service"] != svc:
                continue
            sim = float(mat[i] @ mat[j])
            if other["fault_key"] == fk:
                same_svc_pos.append(sim)
            else:
                same_svc_neg.append(sim)

        # Positive row: only when another DISTINCT episode of the same fault exists (zero self-leakage!).
        if same_svc_pos:
            chaos_rows.append(
                {
                    "source": "docker_chaos_l4_oracle",
                    "episode_id": ep["episode_id"],
                    "stage": ep["stage"],
                    "timestamp": ep["timestamp"],
                    "group": f"{svc}:{fk}",
                    "service": svc,
                    "runbook_source": ep["runbook_hint"] or f"{fk}.md",
                    "raw_log": ep["raw_log"][:400],
                    "label": 1,
                    "pos_sim": round(max(same_svc_pos), 4),
                    "neg_sim": round(max(same_svc_neg), 4) if same_svc_neg else 0.0,
                    "service_mismatch": 0,
                }
            )
        # Hard same-service sibling negative row: query matches closest DIFFERENT fault on the same service.
        if same_svc_neg:
            chaos_rows.append(
                {
                    "source": "docker_chaos_l4_oracle",
                    "episode_id": ep["episode_id"],
                    "stage": ep["stage"],
                    "timestamp": ep["timestamp"],
                    "group": f"{svc}:{fk}",
                    "service": svc,
                    "runbook_source": "sibling_mismatch",
                    "raw_log": ep["raw_log"][:400],
                    "label": 0,
                    "pos_sim": round(max(same_svc_neg), 4),
                    "neg_sim": round(max(same_svc_pos), 4) if same_svc_pos else 0.0,
                    "service_mismatch": 0,
                }
            )

    CHAOS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with CHAOS_JSONL.open("w", encoding="utf-8") as handle:
        for row in chaos_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    se_rows: list[dict[str, Any]] = []
    if SE_JSONL.exists():
        se_rows = [json.loads(line) for line in SE_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]

    unified_rows = se_rows + chaos_rows
    with UNIFIED_JSONL.open("w", encoding="utf-8") as handle:
        for row in unified_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "embedding_model": settings.embedding_model,
        "live_l4_oracle": l4_oracle,
        "chaos_manifested_episodes": len(episodes),
        "option_a_se": {
            "n_total": len(se_rows),
            "n_pos": sum(1 for r in se_rows if r["label"] == 1),
            "n_neg": sum(1 for r in se_rows if r["label"] == 0),
            "time_split": calibrate(se_rows, split_mode="time", dev_ratio=0.6) if se_rows else {},
            "group_split": calibrate(se_rows, split_mode="group", dev_ratio=0.6) if se_rows else {},
        },
        "option_b_chaos_i2i": {
            "n_total": len(chaos_rows),
            "n_pos": sum(1 for r in chaos_rows if r["label"] == 1),
            "n_neg": sum(1 for r in chaos_rows if r["label"] == 0),
            "time_split": calibrate(chaos_rows, split_mode="time", dev_ratio=0.6) if chaos_rows else {},
            "group_split": calibrate(chaos_rows, split_mode="group", dev_ratio=0.6) if chaos_rows else {},
        },
        "unified_ab": {
            "n_total": len(unified_rows),
            "n_pos": sum(1 for r in unified_rows if r["label"] == 1),
            "n_neg": sum(1 for r in unified_rows if r["label"] == 0),
            "time_split": calibrate(unified_rows, split_mode="time", dev_ratio=0.6) if unified_rows else {},
            "group_split": calibrate(unified_rows, split_mode="group", dev_ratio=0.6) if unified_rows else {},
        },
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Option B Docker chaos L4 oracle + unified A+B dataset")
    parser.add_argument("--skip-live-l4", action="store_true")
    args = parser.parse_args()
    build_chaos_and_unified(skip_live_l4=args.skip_live_l4)
