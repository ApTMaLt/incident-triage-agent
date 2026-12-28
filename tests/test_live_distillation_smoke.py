"""Hermetic smoke test for Phase 6b live closed-loop distillation E2E.

Uses a fake Teacher LLM response and a tiny temporary runbook index; no network
access and no production files are modified.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from scripts.eval_live_distillation_e2e import (
    LEARN_EPISODE_IDS,
    WARM_VARIANTS,
    _approve_step,
    _build_temp_index,
    _cold_step,
    _load_episodes,
    _negative_step,
    _retrain_step,
    _summarize_cold,
    _summarize_negative,
    _summarize_warm,
    _warm_step,
)
from src.core.config import settings

_SMOKE_RUNBOOKS = (
    "mysql_lock_wait_timeout.md",
    "postgresql_pool_exhaustion.md",
    "nginx_504_gateway_timeout.md",
    "redis_oom_maxmemory.md",
)


class _FakeTeacherClient:
    """Deterministic offline stand-in for the remote Teacher LLM."""

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        format: dict[str, Any] | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        del model, tools, format, temperature
        prompt = str(messages[0].get("content") or "")
        if "postgresql" in prompt.lower():
            data = {
                "error_signature": (
                    'LockNotAvailable: canceling statement due to lock timeout while locking tuple in relation "items"'
                ),
                "root_cause": (
                    "Database-level lock_timeout drifted from unset to 50 ms, causing /orders transactions "
                    "to abort with LockNotAvailable when a tuple lock in items was not acquired within 50 ms."
                ),
                "remediation_steps": [
                    "Confirm the effective lock_timeout and database-level override.",
                    "Inspect current lock waits and blocking sessions on items.",
                    "Reset lock_timeout to the baseline or a reviewed value.",
                    "Reconnect application sessions and monitor /orders errors.",
                ],
                "fix_commands": [
                    'psql -c "SHOW lock_timeout;"',
                    'psql -c "SELECT d.datname, s.setconfig FROM pg_db_role_setting s JOIN pg_database d ON d.oid = s.setdatabase;"',
                    'psql -d <db_name> -c "ALTER DATABASE <db_name> RESET lock_timeout;"',
                ],
            }
        else:
            data = {
                "error_signature": "ConnectionError: max number of clients reached (Redis maxclients=5)",
                "root_cause": (
                    "Redis maxclients drifted from 10000 to 5, causing connection rejected errors on /cache/hold."
                ),
                "remediation_steps": [
                    "Check the effective maxclients setting.",
                    "Inspect connected clients.",
                    "Raise maxclients to the baseline value.",
                    "Monitor Redis connections and /cache/hold errors.",
                ],
                "fix_commands": [
                    "redis-cli -h <redis-host> -p 6379 CONFIG GET maxclients",
                    "redis-cli -h <redis-host> -p 6379 INFO clients",
                    "redis-cli -h <redis-host> -p 6379 CONFIG SET maxclients 10000",
                ],
            }
        return {
            "message": {"content": json.dumps(data)},
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }


def _copy_smoke_runbooks(dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name in _SMOKE_RUNBOOKS:
        src = settings.runbooks_dir / name
        if src.exists():
            shutil.copyfile(src, dst / name)


def _synthetic_pool(runbooks_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(runbooks_dir.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        title = content.splitlines()[0] if content else path.stem
        service = path.stem.split("_", 1)[0]
        records.append(
            {
                "log": f"{service} {title} {path.stem}",
                "service": service,
                "expected_source": path.name,
                "label": 1,
                "source": f"runbook:{path.name}",
                "kind": "runbook_positive",
            }
        )
        records.append(
            {
                "log": f"unrelated noise for {service} {path.stem}",
                "service": service,
                "expected_source": path.name,
                "label": 0,
                "source": f"neg:{path.name}",
                "kind": "hard_negative_known_service",
            }
        )
    records.append(
        {
            "log": "redis connection refused maxclients",
            "service": "redis",
            "expected_source": "postgresql_pool_exhaustion.md",
            "label": 0,
            "source": "neg:mismatch",
            "kind": "service_mismatch_neg",
        }
    )
    return records


def test_live_distillation_smoke(tmp_path: Path) -> None:
    episodes = {str(ep["episode_id"]): ep for ep in _load_episodes()}
    runbooks_src = tmp_path / "src_runbooks"
    _copy_smoke_runbooks(runbooks_src)
    store, service, retriever = _build_temp_index(
        tmp_dir=tmp_path,
        runbooks_src=runbooks_src,
        cache_dir=settings.fastembed_cache_dir,
    )
    drafts_dir = tmp_path / "drafts"
    drafts_dir.mkdir()
    feedback_path = tmp_path / "feedback_dataset.jsonl"
    feedback_path.write_text("", encoding="utf-8")

    client = _FakeTeacherClient()
    cold_rows = [
        _cold_step(episodes[episode_id], client, "fake-teacher", drafts_dir, retriever)
        for episode_id in LEARN_EPISODE_IDS
    ]
    assert all(row["status"] == "ok" for row in cold_rows)
    assert all(row["deterministic_route"] == "SAFE_ABSTAIN" for row in cold_rows)
    assert _summarize_cold(cold_rows)["drafts_created"] == 2

    approve_rows = [
        _approve_step(episodes[episode_id], cold_row, drafts_dir, service, store, feedback_path)
        for episode_id, cold_row in zip(LEARN_EPISODE_IDS, cold_rows, strict=True)
    ]
    assert all(row["status"] == "ok" for row in approve_rows)
    feedback_lines = [
        json.loads(line) for line in feedback_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(feedback_lines) == 2
    assert all(record["sample_weight"] == 2.0 for record in feedback_lines)
    assert all("telemetry_grounded" not in record for record in feedback_lines)

    retrain = _retrain_step(
        tmp_dir=tmp_path,
        retriever=retriever,
        feedback_path=feedback_path,
        base_pool_records=_synthetic_pool(runbooks_src),
        production_model_path=Path(settings.jev_model_path),
    )
    arbiter = retrain.pop("arbiter")
    try:
        learned = {str(row["episode_id"]): str(row["promoted_source_file"]) for row in approve_rows}
        warm_rows = _warm_step(episodes, WARM_VARIANTS, retriever, arbiter, learned)
        assert len(warm_rows) == 6
        assert all(row["hit_new_runbook"] for row in warm_rows)
        assert all(row["strict_rule_hit"] for row in warm_rows)
        assert all(row["system_route"] == "FAST_PATH" for row in warm_rows)
        assert all(row["system_llm_calls"] == 0 for row in warm_rows)
        assert all(row["system_estimated_llm_cost_usd"] == 0.0 for row in warm_rows)
        assert _summarize_warm(warm_rows)["strict_rule_hits"] == 6

        negative_rows = _negative_step(episodes, retriever, arbiter, learned)
        assert len(negative_rows) == 3
        assert all(not row["strict_rule_hit"] for row in negative_rows)
        negative_summary = _summarize_negative(negative_rows)
        assert negative_summary["strict_rule_false_hits"] == 0
        assert negative_summary["system_false_fast_path_count"] == negative_summary["raw_jev_false_fast_path_count"]
    finally:
        arbiter.close()
