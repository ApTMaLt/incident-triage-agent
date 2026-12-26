"""Parser for extracting and normalizing LLM function/tool calls."""

import json
from typing import Any


class ToolCallParser:
    """Extracts native Ollama tool_calls or sequential JSON objects from message content."""

    def __init__(self) -> None:
        self._decoder = json.JSONDecoder()

    def extract(self, assistant_msg: dict[str, Any]) -> list[dict[str, Any]]:
        """Extract tool calls from native Ollama response or JSON objects in text content."""
        tool_calls = assistant_msg.get("tool_calls")
        if tool_calls:
            return list(tool_calls)

        raw_content = (assistant_msg.get("content") or "").strip()
        if not raw_content:
            return []

        found_calls: list[dict[str, Any]] = []
        idx = 0
        length = len(raw_content)

        while idx < length:
            brace_pos = raw_content.find("{", idx)
            if brace_pos == -1:
                break
            try:
                parsed, end_pos = self._decoder.raw_decode(raw_content, brace_pos)
                idx = end_pos
                if isinstance(parsed, dict) and "name" in parsed:
                    found_calls.append(
                        {
                            "function": {
                                "name": parsed["name"],
                                "arguments": parsed.get("arguments", {}),
                            }
                        }
                    )
            except json.JSONDecodeError:
                idx = brace_pos + 1

        return found_calls

    @staticmethod
    def normalize_arguments(raw_args: Any) -> dict[str, Any]:
        """Ensure tool arguments are delivered as a clean Python dictionary."""
        if isinstance(raw_args, dict):
            return raw_args
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return {"query": raw_args}
        return {}


tool_call_parser = ToolCallParser()
extract_tool_calls = tool_call_parser.extract
normalize_tool_arguments = tool_call_parser.normalize_arguments
