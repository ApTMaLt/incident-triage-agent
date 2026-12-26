"""Agent Orchestrator implementing autonomous ReAct tool-calling loop with Ollama and ChromaDB RAG."""

import json
import logging
import threading
import time
from typing import Any

from src.agent.context_builder import (
    ensure_missing_context,
    format_socket_badge,
    format_tool_step,
    prepare_initial_messages,
    truncate_runbook_context,
)
from src.agent.prompts import (
    get_report_prompt,
    get_system_prompt,
    get_tool_definitions,
)
from src.agent.report_builder import finalize_report
from src.agent.tool_parser import extract_tool_calls, normalize_tool_arguments
from src.agent.tools import (
    check_service_health,
    discover_process_trace,
    parse_log_stacktrace,
    search_knowledge_base,
)
from src.core.config import settings
from src.core.exceptions import ModelBusyError, ModelInferenceError
from src.core.metrics import metrics_registry
from src.core.observability import log_stage_duration
from src.core.ollama_client import get_llm_client
from src.core.sanitizer import sanitize_log
from src.rag.runbook_service import runbook_service
from src.schemas.incident import IncidentReport

logger = logging.getLogger(__name__)
_inference_semaphore = threading.Semaphore(max(1, settings.max_concurrent_inferences))


class AgentOrchestrator:
    """Orchestrates incident triage reasoning and tool execution loop."""

    def __init__(
        self,
        model_name: str | None = None,
        ollama_host: str | None = None,
    ):
        self.model_name = model_name or settings.effective_llm_model
        self.ollama_host = ollama_host or settings.effective_llm_base_url
        self.llm_client = get_llm_client(host=self.ollama_host)
        self.ollama_client = self.llm_client
        self.tool_map = {
            "search_knowledge_base": search_knowledge_base,
            "parse_log_stacktrace": parse_log_stacktrace,
            "check_service_health": check_service_health,
            "discover_process_trace": discover_process_trace,
        }

    def _execute_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute a local python tool function safely."""
        handler = self.tool_map.get(tool_name)
        if not handler:
            return {"error": f"Tool '{tool_name}' is not recognized"}
        try:
            result = handler(**arguments)
            return result if isinstance(result, dict) else {"result": result}
        except (RuntimeError, ValueError, KeyError, OSError, TypeError) as exc:
            return {"error": f"Execution of '{tool_name}' failed: {exc!s}"}

    def _run_tool_calling_loop(
        self,
        messages: list[dict[str, Any]],
        max_turns: int,
        agent_steps: list[str],
    ) -> tuple[str | None, str | None, str | None]:
        """Execute iterative ReAct tool calling turns with Ollama."""
        matched_runbook: str | None = None
        service_health: str | None = None
        process_trace: str | None = None
        tool_cache: dict[tuple[str, str], dict[str, Any]] = {}

        for turn in range(1, max_turns + 1):
            response = self.ollama_client.chat(
                model=self.model_name,
                messages=messages,
                tools=get_tool_definitions(),
            )
            assistant_msg = response["message"]
            messages.append(assistant_msg)

            tool_calls = extract_tool_calls(assistant_msg)
            if not tool_calls:
                break

            for tool_call in tool_calls:
                func_name = tool_call["function"]["name"]
                args = normalize_tool_arguments(tool_call["function"].get("arguments", {}))
                cache_key = (func_name, json.dumps(args, sort_keys=True, ensure_ascii=False))
                if cache_key in tool_cache:
                    tool_result = tool_cache[cache_key]
                    logger.info("ReAct turn %d: reusing cached result for '%s'", turn, func_name)
                else:
                    logger.info("ReAct turn %d: invoking tool '%s' with args=%s", turn, func_name, args)
                    tool_result = self._execute_tool(func_name, args)
                    tool_cache[cache_key] = tool_result
                agent_steps.append(format_tool_step(turn, func_name, args, tool_result))

                if func_name == "search_knowledge_base" and tool_result.get("matches"):
                    top = tool_result["matches"][0]
                    match_source = str(top.get("source_file") or "runbook.md")
                    matched_runbook = str(
                        top.get("formatted_source")
                        or runbook_service.format_source(match_source, top.get("runbook_content", ""))
                    )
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
                        "name": func_name,
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                )

            if (matched_runbook or process_trace) and service_health:
                break

        return matched_runbook, service_health, process_trace

    def _request_structured_report(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Request constrained JSON report output using IncidentReport schema."""
        messages.append({"role": "user", "content": get_report_prompt()})
        final_response = self.ollama_client.chat(
            model=self.model_name,
            messages=messages,
            format=IncidentReport.model_json_schema(),
        )
        return json.loads(final_response["message"]["content"])

    def analyze_incident(
        self,
        raw_log: str,
        service: str | None = None,
        max_turns: int | None = None,
    ) -> IncidentReport:
        """Run full autonomous ReAct orchestration loop -> post-loop safety net -> structured IncidentReport."""
        turns_limit = max_turns or settings.max_react_turns
        sanitized_log = sanitize_log(raw_log)
        messages = prepare_initial_messages(sanitized_log, service, get_system_prompt())
        matched_runbook: str | None = None
        service_health: str | None = None
        process_trace: str | None = None
        agent_steps: list[str] = []

        acquired = _inference_semaphore.acquire(timeout=settings.inference_queue_timeout_seconds)
        if not acquired:
            raise ModelBusyError(
                message="LLM inference queue is busy. Please retry shortly.",
                details={"queue_timeout_seconds": settings.inference_queue_timeout_seconds},
            )
        started_at = time.perf_counter()
        try:
            with log_stage_duration(logger, "react_loop"):
                matched_runbook, service_health, process_trace = self._run_tool_calling_loop(
                    messages, turns_limit, agent_steps
                )
            with log_stage_duration(logger, "ensure_missing_context"):
                matched_runbook, service_health = ensure_missing_context(
                    messages, sanitized_log, service, matched_runbook, service_health, agent_steps
                )
            with log_stage_duration(logger, "structured_report"):
                report_data = self._request_structured_report(messages)
            return finalize_report(
                report_data,
                matched_runbook,
                service_health,
                agent_steps,
                process_mining_insight=process_trace,
            )
        except (RuntimeError, ValueError, KeyError, json.JSONDecodeError, OSError, TimeoutError) as exc:
            logger.error("LLM ReAct orchestration failed: %s", exc)
            raise ModelInferenceError(
                message="LLM inference service failed or timed out.",
                details={"model": self.model_name},
            ) from exc
        finally:
            metrics_registry.record_inference_duration(time.perf_counter() - started_at)
            _inference_semaphore.release()
