"""Iterative ReAct tool-calling loop extracted from AgentOrchestrator."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable
from typing import Any

from src.agent.context_builder import (
    format_socket_badge,
    format_tool_step,
    truncate_runbook_context,
)
from src.agent.prompts import get_tool_definitions
from src.agent.tool_parser import extract_tool_calls, normalize_tool_arguments
from src.rag.runbook_service import runbook_service

logger = logging.getLogger(__name__)


def run_tool_calling_loop(
    *,
    llm_client: Any,
    model_name: str,
    execute_tool: Callable[[str, dict[str, Any]], dict[str, Any]],
    matches_service: Callable[[dict[str, Any], str | None], bool],
    accumulate_usage: Callable[[dict[str, int], dict[str, Any]], None],
    messages: list[dict[str, Any]],
    max_turns: int,
    agent_steps: list[str],
    service: str | None = None,
    initial_matched_runbook: str | None = None,
    initial_service_match: bool = False,
    usage_accumulator: dict[str, int] | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Execute iterative ReAct tool-calling turns with cached tool dispatch and service guardrails."""
    matched_runbook: str | None = initial_matched_runbook
    service_health: str | None = None
    process_trace: str | None = None
    tool_cache: dict[tuple[str, str], dict[str, Any]] = {}

    for turn in range(1, max_turns + 1):
        response = llm_client.chat(
            model=model_name,
            messages=messages,
            tools=get_tool_definitions(),
        )
        if usage_accumulator is not None:
            accumulate_usage(usage_accumulator, response)
        assistant_msg = response["message"]
        messages.append(assistant_msg)

        tool_calls = extract_tool_calls(assistant_msg)
        if not tool_calls:
            break

        # Strict OpenAI-compatible endpoints require matching tool_call_id values.
        native_tool_calls = assistant_msg.get("tool_calls")
        if not native_tool_calls:
            native_tool_calls = []
            assistant_msg["tool_calls"] = native_tool_calls
        for tool_call in tool_calls:
            if not tool_call.get("id"):
                tool_call["id"] = f"call_{uuid.uuid4().hex[:24]}"
            if tool_call not in native_tool_calls:
                native_tool_calls.append(
                    {
                        "id": tool_call["id"],
                        "type": "function",
                        "function": tool_call.get("function", {}),
                    }
                )

        for tool_call in tool_calls:
            func_name = tool_call["function"]["name"]
            args = normalize_tool_arguments(tool_call["function"].get("arguments", {}))
            cache_key = (func_name, json.dumps(args, sort_keys=True, ensure_ascii=False))
            if cache_key in tool_cache:
                tool_result = tool_cache[cache_key]
                logger.info("ReAct turn %d: reusing cached result for '%s'", turn, func_name)
            else:
                logger.info("ReAct turn %d: invoking tool '%s' with args=%s", turn, func_name, args)
                tool_result = execute_tool(func_name, args)
                tool_cache[cache_key] = tool_result
            agent_steps.append(format_tool_step(turn, func_name, args, tool_result))

            if func_name == "search_knowledge_base" and tool_result.get("matches"):
                top = tool_result["matches"][0]
                match_source = str(top.get("source_file") or "runbook.md")
                candidate_source = str(
                    top.get("formatted_source")
                    or runbook_service.format_source(match_source, top.get("runbook_content", ""))
                )
                if initial_service_match and initial_matched_runbook and not matches_service(top, service):
                    agent_steps.append(
                        f"Guardrail: kept initial service-matched runbook '{initial_matched_runbook}' "
                        f"over unrelated query match '{match_source}'"
                    )
                else:
                    matched_runbook = candidate_source
                for match_item in tool_result["matches"]:
                    match_item["runbook_content"] = truncate_runbook_context(
                        str(match_item.get("runbook_content", "")),
                        remediation_content=str(match_item.get("remediation_content", "")),
                    )
            elif func_name == "check_service_health" and "status" in tool_result:
                service_health = format_socket_badge(tool_result)
            elif func_name == "discover_process_trace" and tool_result.get("summary"):
                process_trace = str(tool_result["summary"])

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "name": func_name,
                    "content": json.dumps(tool_result, ensure_ascii=False),
                }
            )

        if (matched_runbook or process_trace) and service_health:
            break

    return matched_runbook, service_health, process_trace
