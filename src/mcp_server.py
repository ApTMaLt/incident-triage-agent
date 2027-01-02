"""Dependency-free Model Context Protocol (MCP) stdio JSON-RPC 2.0 server."""

import json
import sys
from collections.abc import Callable
from typing import Any

from src.agent.prompts import get_tool_definitions
from src.agent.tools import (
    check_service_health,
    discover_process_trace,
    parse_log_stacktrace,
    search_knowledge_base,
)
from src.connectors import k8s_inspect_pod, query_loki_logs, query_prometheus, query_traces
from src.core.config import settings

MCP_PROTOCOL_VERSION = "2024-11-05"
_INVALID_PARAMS = -32602
_METHOD_NOT_FOUND = -32601
_PARSE_ERROR = -32700
_INTERNAL_ERROR = -32603


class IncidentMCPServer:
    """Exposes SRE triage tools over MCP stdio JSON-RPC 2.0."""

    def __init__(self) -> None:
        self._tool_map: dict[str, Callable[..., Any]] = {
            "search_knowledge_base": search_knowledge_base,
            "check_service_health": check_service_health,
            "parse_log_stacktrace": parse_log_stacktrace,
            "discover_process_trace": discover_process_trace,
            "query_prometheus": query_prometheus,
            "query_loki_logs": query_loki_logs,
            "query_traces": query_traces,
            "k8s_inspect_pod": k8s_inspect_pod,
        }

    @staticmethod
    def _build_mcp_tools() -> list[dict[str, Any]]:
        """Convert OpenAI-style tool definitions from prompts/tool_definitions.json to MCP format."""
        mcp_tools: list[dict[str, Any]] = []
        for tool_def in get_tool_definitions():
            func_spec = tool_def.get("function", {})
            name = func_spec.get("name")
            if not name:
                continue
            mcp_tools.append(
                {
                    "name": name,
                    "description": func_spec.get("description", ""),
                    "inputSchema": func_spec.get("parameters", {"type": "object", "properties": {}}),
                }
            )
        existing_names = {tool["name"] for tool in mcp_tools}
        connector_tools = [
            {
                "name": "query_prometheus",
                "description": "Execute a read-only instant PromQL query against configured PROMETHEUS_URL.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"promql": {"type": "string", "description": "PromQL expression"}},
                    "required": ["promql"],
                },
            },
            {
                "name": "query_loki_logs",
                "description": "Query recent read-only LogQL logs from configured LOKI_URL (secret-redacted).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "logql": {"type": "string", "description": "LogQL selector/query"},
                        "limit": {"type": "integer", "default": 20},
                        "lookback_minutes": {"type": "integer", "default": 15},
                    },
                    "required": ["logql"],
                },
            },
            {
                "name": "query_traces",
                "description": "Fetch read-only distributed traces from configured JAEGER_URL / Tempo API.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string", "description": "Service name to fetch traces for"},
                        "lookback_minutes": {"type": "integer", "default": 15},
                        "limit": {"type": "integer", "default": 20},
                    },
                    "required": ["service"],
                },
            },
            {
                "name": "k8s_inspect_pod",
                "description": "Inspect Kubernetes pod status, warning events, and sanitized tail logs (read-only).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "namespace": {"type": "string"},
                        "pod_name": {"type": "string"},
                        "tail_lines": {"type": "integer", "default": 30},
                    },
                    "required": ["namespace", "pod_name"],
                },
            },
        ]
        for tool in connector_tools:
            if tool["name"] not in existing_names:
                mcp_tools.append(tool)
                existing_names.add(tool["name"])
        return mcp_tools

    @staticmethod
    def _error_response(request_id: Any, code: int, message: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }

    def _handle_tool_call(self, request_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        tool_name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(tool_name, str) or tool_name not in self._tool_map:
            return self._error_response(request_id, _INVALID_PARAMS, f"Unknown tool: {tool_name}")
        if not isinstance(arguments, dict):
            return self._error_response(request_id, _INVALID_PARAMS, "Tool arguments must be an object.")

        handler = self._tool_map[tool_name]
        try:
            result = handler(**arguments)
        except (TypeError, ValueError, KeyError, RuntimeError, OSError) as exc:
            return self._error_response(request_id, _INTERNAL_ERROR, f"Tool '{tool_name}' failed: {exc}")

        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(result, ensure_ascii=False),
                    }
                ]
            },
        }

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request and return a response dict (or None for notifications)."""
        method = request.get("method")
        request_id = request.get("id")
        params = request.get("params") or {}

        # Notifications have no id and do not expect a response
        if request_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": "incident-triage-agent",
                        "version": settings.app_version,
                    },
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": request_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {"tools": self._build_mcp_tools()},
            }

        if method == "tools/call":
            if not isinstance(params, dict):
                return self._error_response(request_id, _INVALID_PARAMS, "Params must be an object.")
            return self._handle_tool_call(request_id, params)

        return self._error_response(request_id, _METHOD_NOT_FOUND, f"Method not found: {method}")

    def run_stdio(self) -> None:
        """Run newline-delimited JSON-RPC 2.0 event loop over stdin/stdout."""
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                response = self._error_response(None, _PARSE_ERROR, "Invalid JSON payload.")
                sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue

            if not isinstance(payload, dict):
                response = self._error_response(None, _INVALID_PARAMS, "Request must be a JSON object.")
                sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue

            reply = self.handle_request(payload)
            if reply is not None:
                sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def main() -> None:
    """CLI entry point for launching the MCP stdio server."""
    IncidentMCPServer().run_stdio()


if __name__ == "__main__":
    main()
