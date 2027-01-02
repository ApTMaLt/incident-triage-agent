"""Tests for Stage 3: JEV_PROFILE presets and unified shadow_pilot_report CLI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from scripts.shadow_pilot_report import build_pilot_summary, load_shadow_records, render_markdown
from src.core.config import Settings


def test_jev_profile_presets_and_explicit_override() -> None:
    default_s = Settings(_env_file=None)
    assert default_s.jev_profile == "default"
    assert default_s.jev_fingerprint_policy == "incomplete_to_assist"

    lora_s = Settings(_env_file=None, jev_profile="lora")
    assert lora_s.embedding_model == "Qwen/Qwen3-Embedding-0.6B-LoRA-v1"
    assert lora_s.embedding_whole_runbook is True
    assert lora_s.jev_assist_enabled is True
    assert lora_s.jev_model_path.endswith("router_model_v9_lora.json")

    # Explicit override always beats profile preset.
    lora_override = Settings(_env_file=None, jev_profile="lora", jev_assist_enabled=False)
    assert lora_override.jev_assist_enabled is False
    assert lora_override.embedding_whole_runbook is True

    shadow_s = Settings(_env_file=None, jev_profile="shadow")
    assert shadow_s.jev_shadow_mode is True
    assert shadow_s.jev_audit_sample_rate == 1.0

    strict_s = Settings(_env_file=None, jev_profile="strict")
    assert strict_s.jev_fingerprint_policy == "strict"
    assert strict_s.jev_exemplar_sim_threshold == 0.92


def test_jev_profile_works_with_env_example_and_bot_wires_operator_id() -> None:
    import inspect

    from src.bot.api_client import IncidentApiClient
    from src.bot.keyboards import KeyboardFactory

    lora_env = Settings(_env_file=Path(".env.example"), jev_profile="lora")
    assert lora_env.embedding_model == "Qwen/Qwen3-Embedding-0.6B-LoRA-v1"
    assert lora_env.embedding_whole_runbook is True
    assert lora_env.jev_assist_enabled is True
    assert lora_env.jev_model_path.endswith("router_model_v9_lora.json")

    shadow_env = Settings(_env_file=Path(".env.example"), jev_profile="shadow")
    assert shadow_env.jev_shadow_mode is True
    assert shadow_env.jev_audit_sample_rate == 1.0

    sig = inspect.signature(IncidentApiClient.submit_feedback)
    assert "operator_id" in sig.parameters

    kb = KeyboardFactory.build_copy_keyboard(message_id=7, fix_commands=[], include_feedback=True)
    assert kb is not None
    cbs = [btn.callback_data for row in kb.inline_keyboard for btn in row]
    assert "fb_ok_7" in cbs
    assert "fb_draft_7" in cbs


def test_shadow_pilot_report_summary_and_teacher_audit(tmp_path: Path) -> None:
    now = datetime.now(timezone.utc).isoformat()
    log_path = tmp_path / "shadow.jsonl"
    rows = [
        {
            "ts": now,
            "service": "postgresql",
            "top_source": "postgresql_pool_exhaustion.md",
            "would_route": "FAST_PATH",
            "exemplar_hit": True,
            "audit_sample": True,
            "model_version": "v10.2",
            "query_sha256": "aaa111",
        },
        {
            "ts": now,
            "service": "nginx",
            "top_source": "nginx_504_gateway_timeout.md",
            "would_route": "FAST_ASSIST",
            "exemplar_hit": False,
            "audit_sample": True,
            "model_version": "v10.2",
            "query_sha256": "bbb222",
        },
        {
            "ts": now,
            "service": "redis",
            "top_source": "redis_oom.md",
            "would_route": "FAST_PATH",
            "exemplar_hit": False,
            "audit_sample": False,
            "model_version": "gate-test",  # filtered out
            "query_sha256": "ccc333",
        },
    ]
    log_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    loaded = load_shadow_records(log_path, since_days=7)
    assert len(loaded) == 2

    summary = build_pilot_summary(
        loaded,
        llm_seconds_per_alert=60.0,
        teacher_labels={
            "aaa111": "postgresql_pool_exhaustion.md",
            "bbb222": "haproxy_route_timeout.md",
        },
    )
    assert summary["total_alerts"] == 2
    assert summary["fast_path_count"] == 1
    assert summary["fast_assist_count"] == 1
    assert summary["deflection_pct"] == 100.0
    assert summary["estimated_gpu_minutes_saved"] == 2.0
    assert summary["teacher_audit"]["checked"] == 2
    assert summary["teacher_audit"]["agreed"] == 1
    assert summary["teacher_audit"]["disagreement_pct"] == 50.0
    md = render_markdown(summary)
    assert "Top Repeatable Classes" in md
    assert "Teacher Audit Agreement" in md
