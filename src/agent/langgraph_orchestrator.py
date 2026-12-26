"""LangGraph StateGraph implementation of the incident triage orchestrator for comparison."""

import json
import logging
import threading
import uuid
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.agent.context_builder import (
    ensure_missing_context,
    format_socket_badge,
    format_tool_step,
    prepare_initial_messages,
    truncate_runbook_context,
)
from src.agent.prompts import get_report_prompt, get_system_prompt, get_tool_definitions
from src.agent.report_builder import finalize_report
from src.agent.tool_parser import extract_tool_calls, normalize_tool_arguments
from src.agent.tools import (
    check_service_health,
    parse_log_stacktrace,
    search_knowledge_base,
)
from src.core.config import settings
from src.core.exceptions import ModelBusyError, ModelInferenceError
from src.core.observability import log_stage_duration
from src.core.ollama_client import get_llm_client
from src.core.sanitizer import sanitize_log
from src.rag.runbook_service import runbook_service
from src.schemas.incident import IncidentReport

logger = logging.getLogger(__name__)
_lg_inference_semaphore = threading.Semaphore(max(1, settings.max_concurrent_inferences))


class TriageState(TypedDict, total=False):
    """Typed graph state passed between LangGraph nodes."""

    raw_log: str
    sanitized_log: str
    service: str | None
    max_turns: int
    turn: int
    messages: list[dict[str, Any]]
    pending_tool_calls: list[dict[str, Any]]
    tool_cache: dict[str, dict[str, Any]]
    matched_runbook: str | None
    service_health: str | None
    agent_steps: list[str]
    report_data: dict[str, Any]
    report: IncidentReport


class LangGraphOrchestrator:
    """Equivalent incident triage orchestrator built on LangGraph StateGraph."""

    def __init__(
        self,
        model_name: str | None = None,
        llm_base_url: str | None = None,
        use_checkpointer: bool = False,
    ):
        self.model_name = model_name or settings.effective_llm_model
        self.llm_base_url = llm_base_url or settings.effective_llm_base_url
        self.llm_client = get_llm_client(host=self.llm_base_url)
        self.ollama_client = self.llm_client
        self.use_checkpointer = use_checkpointer
        self.tool_map = {
            "search_knowledge_base": search_knowledge_base,
            "parse_log_stacktrace": parse_log_stacktrace,
            "check_service_health": check_service_health,
        }
        self._checkpointer = MemorySaver() if use_checkpointer else None
        self._graph = self._build_graph()

    def _execute_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        handler = self.tool_map.get(tool_name)
        if not handler:
            return {"error": f"Tool '{tool_name}' is not recognized"}
        try:
            result = handler(**arguments)
            return result if isinstance(result, dict) else {"result": result}
        except (RuntimeError, ValueError, KeyError, OSError, TypeError) as exc:
            return {"error": f"Execution of '{tool_name}' failed: {exc!s}"}

    def _node_sanitize(self, state: TriageState) -> dict[str, Any]:
        sanitized = sanitize_log(state["raw_log"])
        messages = prepare_initial_messages(sanitized, state.get("service"), get_system_prompt())
        return {
            "sanitized_log": sanitized,
            "messages": messages,
            "turn": 0,
            "pending_tool_calls": [],
            "tool_cache": {},
            "matched_runbook": None,
            "service_health": None,
            "agent_steps": [],
        }

    def _node_agent_turn(self, state: TriageState) -> dict[str, Any]:
        next_turn = state.get("turn", 0) + 1
        messages = list(state["messages"])
        response = self.ollama_client.chat(
            model=self.model_name,
            messages=messages,
            tools=get_tool_definitions(),
        )
        assistant_msg = response["message"]
        messages.append(assistant_msg)
        tool_calls = extract_tool_calls(assistant_msg)
        return {
            "turn": next_turn,
            "messages": messages,
            "pending_tool_calls": tool_calls,
        }

    @staticmethod
    def _route_after_agent(state: TriageState) -> str:
        has_tools = bool(state.get("pending_tool_calls"))
        within_budget = state.get("turn", 0) <= state.get("max_turns", settings.max_react_turns)
        if has_tools and within_budget:
            return "execute_tools"
        return "ensure_context"

    def _node_execute_tools(self, state: TriageState) -> dict[str, Any]:
        messages = list(state["messages"])
        agent_steps = list(state.get("agent_steps") or [])
        tool_cache = dict(state.get("tool_cache") or {})
        matched_runbook = state.get("matched_runbook")
        service_health = state.get("service_health")
        turn = state.get("turn", 1)

        for tool_call in state.get("pending_tool_calls") or []:
            func_name = tool_call["function"]["name"]
            args = normalize_tool_arguments(tool_call["function"].get("arguments", {}))
            cache_key = f"{func_name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
            if cache_key in tool_cache:
                tool_result = tool_cache[cache_key]
            else:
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

            messages.append(
                {
                    "role": "tool",
                    "name": func_name,
                    "content": json.dumps(tool_result, ensure_ascii=False),
                }
            )

        return {
            "messages": messages,
            "agent_steps": agent_steps,
            "tool_cache": tool_cache,
            "matched_runbook": matched_runbook,
            "service_health": service_health,
            "pending_tool_calls": [],
        }

    @staticmethod
    def _route_after_tools(state: TriageState) -> str:
        if state.get("matched_runbook") and state.get("service_health"):
            return "ensure_context"
        if state.get("turn", 0) >= state.get("max_turns", settings.max_react_turns):
            return "ensure_context"
        return "agent_turn"

    def _node_ensure_context(self, state: TriageState) -> dict[str, Any]:
        messages = list(state["messages"])
        agent_steps = list(state.get("agent_steps") or [])
        matched_runbook, service_health = ensure_missing_context(
            messages=messages,
            raw_log=state["sanitized_log"],
            service=state.get("service"),
            matched_runbook=state.get("matched_runbook"),
            service_health=state.get("service_health"),
            agent_steps=agent_steps,
        )
        return {
            "messages": messages,
            "matched_runbook": matched_runbook,
            "service_health": service_health,
            "agent_steps": agent_steps,
        }

    def _node_generate_report(self, state: TriageState) -> dict[str, Any]:
        messages = list(state["messages"])
        messages.append({"role": "user", "content": get_report_prompt()})
        final_response = self.ollama_client.chat(
            model=self.model_name,
            messages=messages,
            format=IncidentReport.model_json_schema(),
        )
        report_data = json.loads(final_response["message"]["content"])
        return {"messages": messages, "report_data": report_data}

    @staticmethod
    def _node_finalize(state: TriageState) -> dict[str, Any]:
        report = finalize_report(
            report_data=dict(state["report_data"]),
            matched_runbook_source=state.get("matched_runbook"),
            service_health_str=state.get("service_health"),
            agent_steps=state.get("agent_steps"),
        )
        return {"report": report}

    def _build_graph(self):
        builder = StateGraph(TriageState)
        builder.add_node("sanitize_input", self._node_sanitize)
        builder.add_node("agent_turn", self._node_agent_turn)
        builder.add_node("execute_tools", self._node_execute_tools)
        builder.add_node("ensure_context", self._node_ensure_context)
        builder.add_node("generate_report", self._node_generate_report)
        builder.add_node("finalize_report", self._node_finalize)

        builder.add_edge(START, "sanitize_input")
        builder.add_edge("sanitize_input", "agent_turn")
        builder.add_conditional_edges(
            "agent_turn",
            self._route_after_agent,
            {"execute_tools": "execute_tools", "ensure_context": "ensure_context"},
        )
        builder.add_conditional_edges(
            "execute_tools",
            self._route_after_tools,
            {"agent_turn": "agent_turn", "ensure_context": "ensure_context"},
        )
        builder.add_edge("ensure_context", "generate_report")
        builder.add_edge("generate_report", "finalize_report")
        builder.add_edge("finalize_report", END)
        return builder.compile(checkpointer=self._checkpointer)

    def analyze_incident(
        self,
        raw_log: str,
        service: str | None = None,
        max_turns: int | None = None,
    ) -> IncidentReport:
        """Execute the LangGraph triage workflow and return a validated IncidentReport."""
        acquired = _lg_inference_semaphore.acquire(timeout=settings.inference_queue_timeout_seconds)
        if not acquired:
            raise ModelBusyError(
                message="LLM inference queue is busy. Please retry shortly.",
                details={"queue_timeout_seconds": settings.inference_queue_timeout_seconds},
            )
        initial_state: TriageState = {
            "raw_log": raw_log,
            "service": service,
            "max_turns": max_turns or settings.max_react_turns,
        }
        config = {"configurable": {"thread_id": uuid.uuid4().hex}} if self._checkpointer else {}
        try:
            with log_stage_duration(logger, "langgraph_triage"):
                final_state = self._graph.invoke(initial_state, config=config)
            return final_state["report"]
        except (RuntimeError, ValueError, KeyError, json.JSONDecodeError, OSError, TimeoutError) as exc:
            logger.error("LangGraph orchestration failed: %s", exc)
            raise ModelInferenceError(
                message="LLM inference service failed or timed out.",
                details={"model": self.model_name},
            ) from exc
        finally:
            _lg_inference_semaphore.release()
