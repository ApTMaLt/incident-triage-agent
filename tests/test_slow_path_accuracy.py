"""Hermetic tests for SLOW_PATH candidate reuse, overwrite guardrail, and eval_e2e --ids parsing."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts.eval_e2e import parse_ids_arg
from src.agent.orchestrator import AgentOrchestrator
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import SCALAR_FEATURE_COUNT


def test_parse_ids_arg() -> None:
    """parse_ids_arg should parse comma-separated IDs cleanly."""
    assert parse_ids_arg(None) is None
    assert parse_ids_arg("") is None
    assert parse_ids_arg("2, 18, 25") == {2, 18, 25}


def test_slow_path_reuses_initial_candidate_and_blocks_unrelated_overwrite(tmp_path: Path, monkeypatch) -> None:
    """SLOW_PATH must retain service-matched initial Kafka runbook against unrelated JVM follow-up query."""
    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_confidence_threshold", 0.99)
    monkeypatch.setattr(settings, "agent_mode", "react")

    arbiter = SREJevArbiter(model_path=tmp_path / "missing.json")
    arbiter.swap_model(
        JevModelArtifact(
            version="test-slow-8",
            coef=[0.0] * SCALAR_FEATURE_COUNT,
            intercept=0.0,
            platt_a=1.0,
            platt_b=0.0,
            feature_dim=SCALAR_FEATURE_COUNT,
        )
    )

    initial_kafka = {
        "matches": [
            {
                "source_file": "kafka_consumer_rebalance.md",
                "title": "Kafka Consumer Group Rebalance Timeout",
                "formatted_source": "kafka_consumer_rebalance.md",
                "runbook_content": "## Remediation\nIncrease max.poll.interval.ms",
                "remediation_content": "## Remediation\nIncrease max.poll.interval.ms",
                "rrf_score": 0.03,
                "bm25_rank": 1,
                "relevance_distance": 0.15,
            }
        ]
    }
    wrong_jvm = {
        "matches": [
            {
                "source_file": "jvm_gc_overhead_limit_exceeded.md",
                "title": "JVM GC Overhead Limit Exceeded",
                "formatted_source": "jvm_gc_overhead_limit_exceeded.md",
                "runbook_content": "## Remediation\nIncrease heap",
                "remediation_content": "## Remediation\nIncrease heap",
            }
        ]
    }

    fake_llm = MagicMock()
    fake_llm.chat.side_effect = [
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "search_knowledge_base", "arguments": {"query": "timeout exception"}}}
                ],
            }
        },
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "check_service_health", "arguments": {"service_name": "kafka"}}}
                ],
            }
        },
        {
            "message": {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "service_name": "kafka",
                        "error_signature": "CommitFailedException rebalance",
                        "root_cause": "Consumer exceeded max.poll.interval.ms.",
                        "severity": "HIGH",
                        "remediation_steps": ["Increase max.poll.interval.ms"],
                        "fix_commands": ["kafka-consumer-groups.sh --describe"],
                        "runbook_relevant": True,
                    }
                ),
            }
        },
    ]

    orchestrator = AgentOrchestrator(arbiter=arbiter)
    orchestrator.ollama_client = fake_llm
    with (
        patch("src.agent.orchestrator.search_knowledge_base", return_value=initial_kafka),
        patch.object(orchestrator, "_execute_tool", side_effect=lambda name, _args: wrong_jvm if name == "search_knowledge_base" else {"status": "HEALTHY", "host": "127.0.0.1", "port": 9092}),
    ):
        report = orchestrator.analyze_incident(
            "org.apache.kafka.clients.consumer.CommitFailedException: rebalance timeout",
            service="kafka",
        )

    assert report.execution_route.value == "SLOW_REACT_PM"
    assert report.runbook_source == "kafka_consumer_rebalance.md"
    assert any("Pre-fetched RAG candidate reused" in step for step in report.agent_steps)
    assert any("Guardrail: kept initial service-matched runbook" in step for step in report.agent_steps)


def test_slow_path_skips_unmatched_prefetch_and_normalizes_ood_service(tmp_path: Path, monkeypatch) -> None:
    """When candidate lacks service_match and BM25 hit, SLOW_PATH skips pre-fetch and clears hallucinated service."""
    from src.agent.report_builder import finalize_report

    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_confidence_threshold", 0.90)
    monkeypatch.setattr(settings, "agent_mode", "react")
    arbiter = SREJevArbiter(model_path=tmp_path / "missing.json")
    arbiter.swap_model(
        JevModelArtifact(
            version="test-low",
            coef=[0.0] * SCALAR_FEATURE_COUNT,
            intercept=-5.0,
            feature_dim=SCALAR_FEATURE_COUNT,
        )
    )
    weak_match = {
        "matches": [
            {
                "source_file": "docker_disk_space_out.md",
                "title": "Docker Disk Full",
                "formatted_source": "docker_disk_space_out.md",
                "runbook_content": "Docker overlay2 disk full",
                "remediation_content": "df -h",
                "bm25_rank": None,
            }
        ]
    }
    captured_messages: list[dict] = []

    class _FakeLLM:
        def chat(self, *, messages, **_kwargs):
            captured_messages.extend(messages)
            return {
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "service_name": "docker",
                            "error_signature": "chocolate cake recipe",
                            "root_cause": "Not an infrastructure incident.",
                            "severity": "LOW",
                            "remediation_steps": ["Ask a bakery"],
                            "fix_commands": [],
                            "runbook_relevant": False,
                        }
                    ),
                }
            }

    orchestrator = AgentOrchestrator(arbiter=arbiter)
    orchestrator.ollama_client = _FakeLLM()
    with patch("src.agent.orchestrator.search_knowledge_base", return_value=weak_match):
        report = orchestrator.analyze_incident("How do I bake a chocolate cake with strawberries?")

    assert report.runbook_relevant is False
    assert report.service_name == "unknown"
    assert any("Pre-fetched RAG candidate skipped" in step for step in report.agent_steps)
    assert all(
        "Pre-fetched runbook candidate" not in str(msg.get("content", ""))
        for msg in captured_messages
        if msg.get("role") == "user"
    )

    # Also verify ReportBuilder preserves service_name when a real service WAS detected
    kept = finalize_report(
        {
            "service_name": "postgresql",
            "error_signature": "custom error",
            "root_cause": "Unknown cause",
            "severity": "HIGH",
            "runbook_relevant": False,
        },
        matched_runbook_source="postgresql_pool_exhaustion.md",
        service_health_str=None,
        detected_service="postgresql",
    )
    assert kept.service_name == "postgresql"


def test_react_mode_passes_detected_resolved_service_to_drift_guardrail(tmp_path: Path, monkeypatch) -> None:
    """When caller passes service=None, ReAct loop must receive resolved_service so drift guardrail stays active."""
    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_confidence_threshold", 0.99)
    monkeypatch.setattr(settings, "agent_mode", "react")

    arbiter = SREJevArbiter(model_path=tmp_path / "missing.json")
    arbiter.swap_model(
        JevModelArtifact(
            version="test-resolved-8",
            coef=[0.0] * SCALAR_FEATURE_COUNT,
            intercept=0.0,
            platt_a=1.0,
            platt_b=0.0,
            feature_dim=SCALAR_FEATURE_COUNT,
        )
    )
    initial_pg = {
        "matches": [
            {
                "source_file": "postgresql_pool_exhaustion.md",
                "title": "PostgreSQL Pool Exhaustion",
                "formatted_source": "postgresql_pool_exhaustion.md",
                "runbook_content": "## Remediation\nRaise max_connections or add PgBouncer",
                "remediation_content": "## Remediation\nRaise max_connections or add PgBouncer",
                "bm25_rank": 1,
            }
        ]
    }
    wrong_redis = {
        "matches": [
            {
                "source_file": "redis_oom_maxmemory.md",
                "title": "Redis OOM",
                "formatted_source": "redis_oom_maxmemory.md",
                "runbook_content": "## Remediation\nIncrease maxmemory",
                "remediation_content": "## Remediation\nIncrease maxmemory",
            }
        ]
    }

    fake_llm = MagicMock()
    fake_llm.chat.side_effect = [
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "search_knowledge_base", "arguments": {"query": "timeout"}}}],
            }
        },
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [],
            }
        },
        {
            "message": {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "service_name": "postgresql",
                        "error_signature": "PSQLException",
                        "root_cause": "Pool exhausted.",
                        "severity": "HIGH",
                        "remediation_steps": ["Add PgBouncer"],
                        "fix_commands": [],
                        "runbook_relevant": True,
                    }
                ),
            }
        },
    ]

    orchestrator = AgentOrchestrator(arbiter=arbiter)
    orchestrator.ollama_client = fake_llm
    with (
        patch("src.agent.orchestrator.search_knowledge_base", return_value=initial_pg),
        patch.object(orchestrator, "_execute_tool", side_effect=lambda name, _args: wrong_redis if name == "search_knowledge_base" else {"status": "UNKNOWN"}),
    ):
        report = orchestrator.analyze_incident(
            "org.postgresql.util.PSQLException: remaining connection slots are reserved",
            service=None,
        )

    assert report.runbook_source == "postgresql_pool_exhaustion.md"
    assert any("Guardrail: kept initial service-matched runbook 'postgresql_pool_exhaustion.md'" in step for step in report.agent_steps)


def test_slow_path_skips_same_service_weak_bm25_and_keeps_authoritative_telemetry_service(tmp_path: Path, monkeypatch) -> None:
    """Same-service candidate with bm25_rank > 1 must be skipped, and telemetry root_service overrides LLM guesses."""
    monkeypatch.setattr(settings, "jev_enabled", True)
    monkeypatch.setattr(settings, "jev_confidence_threshold", 0.99)
    monkeypatch.setattr(settings, "agent_mode", "single_turn")

    arbiter = SREJevArbiter(model_path=tmp_path / "missing.json")
    arbiter.swap_model(
        JevModelArtifact(
            version="test-anchor-8",
            coef=[0.0] * SCALAR_FEATURE_COUNT,
            intercept=-5.0,
            feature_dim=SCALAR_FEATURE_COUNT,
        )
    )
    wrong_same_service = {
        "matches": [
            {
                "source_file": "postgresql_role_does_not_exist.md",
                "title": "PostgreSQL Role Does Not Exist",
                "formatted_source": "postgresql_role_does_not_exist.md",
                "runbook_content": "FATAL: role does not exist",
                "remediation_content": "CREATE ROLE",
                "bm25_rank": 3,
            }
        ]
    }
    captured_user: list[str] = []

    class _FakeLLM:
        def chat(self, *, messages, **_kwargs):
            captured_user.extend(str(m.get("content", "")) for m in messages if m.get("role") == "user")
            return {
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "service_name": "factory-app",
                            "error_signature": "UndefinedColumn: column note does not exist",
                            "root_cause": "Missing column note in table items.",
                            "severity": "HIGH",
                            "remediation_steps": ["Add missing column via migration"],
                            "fix_commands": [],
                            "runbook_relevant": True,
                        }
                    ),
                }
            }

    orchestrator = AgentOrchestrator(arbiter=arbiter)
    orchestrator.ollama_client = _FakeLLM()
    with (
        patch("src.agent.orchestrator.search_knowledge_base", return_value=wrong_same_service),
        patch("src.agent.orchestrator.check_service_health") as mock_health,
        patch("src.agent.orchestrator.discover_process_trace", return_value={}),
    ):
        report = orchestrator.analyze_incident(
            "ERROR: UndefinedColumn: column note of relation items does not exist",
            telemetry={"app_up": 1.0, "probe_status": 500, "dep_errors_delta": {"postgresql": 1.0}},
            probe_facts={
                "service": "postgresql",
                "status": "ok",
                "summary": "PostgreSQL config: default_transaction_read_only=off, statement_timeout=0",
            },
        )

    mock_health.assert_not_called()
    assert report.service_name == "postgresql"
    assert report.runbook_relevant is False
    assert all("Pre-fetched runbook candidate" not in txt for txt in captured_user)
    assert any("default_transaction_read_only=off" in txt for txt in captured_user)
    assert any("weak lexical match bm25_rank=3" in step for step in report.agent_steps)


def test_report_builder_extracts_fallback_commands_only_when_runbook_confirmed() -> None:
    """Empty LLM fix_commands must fall back to matched runbook fenced blocks only when runbook_relevant=True."""
    from src.agent.report_builder import finalize_report

    runbook_md = "## Remediation\n```bash\nredis-cli INFO memory\nrm -rf /\n```"
    confirmed = finalize_report(
        {
            "service_name": "redis",
            "error_signature": "OutOfMemoryError",
            "root_cause": "Redis hit maxmemory.",
            "severity": "HIGH",
            "fix_commands": [],
            "runbook_relevant": True,
        },
        matched_runbook_source="redis_oom_maxmemory.md",
        service_health_str=None,
        matched_runbook_content=runbook_md,
    )
    assert "redis-cli INFO memory" in confirmed.fix_commands
    assert "rm -rf /" in confirmed.dangerous_commands
    assert any("Deterministic runbook command fallback" in s for s in confirmed.agent_steps)

    rejected = finalize_report(
        {
            "service_name": "redis",
            "error_signature": "NOREPLICAS",
            "root_cause": "No matching runbook.",
            "severity": "HIGH",
            "fix_commands": [],
            "runbook_relevant": False,
        },
        matched_runbook_source="redis_oom_maxmemory.md",
        service_health_str=None,
        matched_runbook_content=runbook_md,
    )
    assert rejected.fix_commands == []


def test_react_loop_sets_tool_call_id_on_tool_messages_and_assistant_calls(tmp_path: Path, monkeypatch) -> None:
    """Strict OpenAI-compatible APIs require matching tool_call_id on every tool message and assistant tool_call."""
    monkeypatch.setattr(settings, "jev_enabled", False)
    monkeypatch.setattr(settings, "agent_mode", "react")

    captured_tool_turn_messages: list[dict] = []
    call_count = 0

    class _StrictLLM:
        def chat(self, *, messages, **_kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "check_service_health", "arguments": {"service_name": "redis"}}}
                        ],
                    }
                }
            if call_count == 2:
                captured_tool_turn_messages.extend(messages)
                return {"message": {"role": "assistant", "content": "", "tool_calls": []}}
            return {
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "service_name": "redis",
                            "error_signature": "OOM",
                            "root_cause": "Redis hit maxmemory.",
                            "severity": "HIGH",
                            "remediation_steps": ["Increase maxmemory"],
                            "fix_commands": [],
                            "runbook_relevant": False,
                        }
                    ),
                }
            }

    arbiter = SREJevArbiter(model_path=tmp_path / "missing.json")
    orchestrator = AgentOrchestrator(arbiter=arbiter)
    orchestrator.ollama_client = _StrictLLM()
    with (
        patch("src.agent.orchestrator.search_knowledge_base", return_value={"matches": []}),
        patch.object(orchestrator, "_execute_tool", return_value={"status": "HEALTHY"}),
    ):
        orchestrator.analyze_incident("OOM command not allowed when used memory > 'maxmemory'", service="redis")

    assistant_calls = [
        tc
        for msg in captured_tool_turn_messages
        if msg.get("role") == "assistant" and msg.get("tool_calls")
        for tc in msg["tool_calls"]
    ]
    tool_msgs = [msg for msg in captured_tool_turn_messages if msg.get("role") == "tool"]
    assert len(assistant_calls) == 1
    assert len(tool_msgs) == 1
    assert assistant_calls[0].get("id")
    assert tool_msgs[0].get("tool_call_id") == assistant_calls[0]["id"]


def test_single_turn_strips_wrappers_prefixes_service_and_accepts_dense_rank1(tmp_path: Path, monkeypatch) -> None:
    """single_turn must match fast-path/deterministic retrieval hygiene so covered faults reach the LLM."""
    monkeypatch.setattr(settings, "jev_enabled", False)
    monkeypatch.setattr(settings, "agent_mode", "single_turn")

    seen_queries: list[str] = []
    seen_user_prompts: list[str] = []

    def _fake_search(*, query: str, **_kwargs) -> dict:
        seen_queries.append(query)
        return {
            "matches": [
                {
                    "source_file": "postgresql_connection_refused_stale_pid.md",
                    "title": "PostgreSQL Connection Refused or Stale PID File",
                    "formatted_source": "postgresql_connection_refused_stale_pid.md",
                    "runbook_content": "could not connect to server: Connection refused",
                    "remediation_content": "sudo systemctl status postgresql",
                    "bm25_rank": 8,
                    "dense_rank": 1,
                }
            ]
        }

    class _FakeLLM:
        def chat(self, *, messages, **_kwargs):
            seen_user_prompts.extend(str(m.get("content", "")) for m in messages if m.get("role") == "user")
            return {
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "service_name": "postgresql",
                            "error_signature": "Connection refused",
                            "root_cause": "PostgreSQL is not accepting connections on port 15432.",
                            "severity": "HIGH",
                            "remediation_steps": ["Check PostgreSQL service status"],
                            "fix_commands": ["sudo systemctl status postgresql"],
                            "runbook_relevant": True,
                        }
                    ),
                }
            }

    arbiter = SREJevArbiter(model_path=tmp_path / "missing.json")
    orchestrator = AgentOrchestrator(arbiter=arbiter)
    orchestrator.ollama_client = _FakeLLM()
    with (
        patch("src.agent.orchestrator.search_knowledge_base", side_effect=_fake_search),
        patch("src.agent.orchestrator.check_service_health") as mock_health,
        patch("src.agent.orchestrator.discover_process_trace", return_value={}),
    ):
        report = orchestrator.analyze_incident(
            'HTTP 500 (19.1 ms): {"ok":false,"error":"OperationalError: connection to server at \\"172.21.0.4\\", port 15432 failed: Connection refused"}',
            telemetry={"app_up": 1.0, "probe_status": 500, "dep_errors_delta": {"postgresql": 1.0}},
        )

    mock_health.assert_not_called()
    assert seen_queries, "search_knowledge_base must be called in single_turn"
    assert seen_queries[0].startswith("postgresql ")
    assert "HTTP 500 (19.1 ms):" not in seen_queries[0]
    assert any("postgresql_connection_refused_stale_pid.md" in prompt for prompt in seen_user_prompts)
    assert report.runbook_relevant is True
    assert report.runbook_source == "postgresql_connection_refused_stale_pid.md"
