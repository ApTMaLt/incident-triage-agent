"""External prompt templates and tool schemas loader for SRE Agent."""

import json
import logging
from typing import Any

from src.core.config import settings
from src.core.exceptions import IncidentTriageError

logger = logging.getLogger(__name__)


class PromptLoader:
    """Loads system instructions, report prompts, and tool schemas from disk."""

    @staticmethod
    def load_system_prompt() -> str:
        """Load system prompt from external text file."""
        path = settings.system_prompt_path
        if not path.exists():
            raise IncidentTriageError(
                message=f"System prompt file not found at {path}",
                details={"path": str(path)},
            )
        return path.read_text(encoding="utf-8").strip()

    @staticmethod
    def load_single_turn_system_prompt() -> str:
        """Load single-turn system prompt without tool-calling instructions (falls back to default)."""
        path = settings.system_prompt_path.with_name("system_prompt_single_turn.txt")
        if path.exists():
            return path.read_text(encoding="utf-8").strip()
        return PromptLoader.load_system_prompt()

    @staticmethod
    def load_tool_definitions() -> list[dict[str, Any]]:
        """Load tool calling schema from external JSON file plus configured read-only infra connectors."""
        path = settings.tool_definitions_path
        tools: list[dict[str, Any]] = []
        if not path.exists():
            logger.warning("Tool definitions file not found at %s", path)
        else:
            try:
                tools = list(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError) as exc:
                logger.error("Failed to parse tool definitions: %s", exc)

        if settings.prometheus_url.strip():
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "query_prometheus",
                        "description": "Execute a read-only instant PromQL query against live Prometheus metrics.",
                        "parameters": {
                            "type": "object",
                            "properties": {"promql": {"type": "string", "description": "PromQL expression"}},
                            "required": ["promql"],
                        },
                    },
                }
            )
        if settings.loki_url.strip():
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "query_loki_logs",
                        "description": "Query recent read-only LogQL logs from Loki (secrets redacted).",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "logql": {"type": "string", "description": "LogQL selector/query"},
                                "limit": {"type": "integer", "default": 20},
                                "lookback_minutes": {"type": "integer", "default": 15},
                            },
                            "required": ["logql"],
                        },
                    },
                }
            )
        if settings.k8s_api_url.strip():
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "k8s_inspect_pod",
                        "description": "Inspect Kubernetes pod status, warning events, and sanitized tail logs.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "namespace": {"type": "string"},
                                "pod_name": {"type": "string"},
                                "tail_lines": {"type": "integer", "default": 30},
                            },
                            "required": ["namespace", "pod_name"],
                        },
                    },
                }
            )
        return tools

    @staticmethod
    def load_report_prompt() -> str:
        """Load report generation instruction from external text file."""
        path = settings.report_prompt_path
        if not path.exists():
            raise IncidentTriageError(
                message=f"Report prompt file not found at {path}",
                details={"path": str(path)},
            )
        return path.read_text(encoding="utf-8").strip()


prompt_loader = PromptLoader()
get_system_prompt = prompt_loader.load_system_prompt
get_single_turn_system_prompt = prompt_loader.load_single_turn_system_prompt
get_tool_definitions = prompt_loader.load_tool_definitions
get_report_prompt = prompt_loader.load_report_prompt
