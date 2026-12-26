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
    def load_tool_definitions() -> list[dict[str, Any]]:
        """Load tool calling schema from external JSON file."""
        path = settings.tool_definitions_path
        if not path.exists():
            logger.warning("Tool definitions file not found at %s", path)
            return []
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.error("Failed to parse tool definitions: %s", exc)
            return []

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
get_tool_definitions = prompt_loader.load_tool_definitions
get_report_prompt = prompt_loader.load_report_prompt
