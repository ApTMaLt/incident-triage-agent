"""Log and stacktrace parsing tool driven by declarative rules config."""

import json
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.core.config import settings
from src.core.config_schemas import LogParserRulesConfig
from src.core.exceptions import IncidentTriageError


class LogParser:
    """Declarative parser for cleaning stacktraces and extracting error signatures."""

    def __init__(self, rules_path: Path | None = None):
        self.rules_path = rules_path or settings.log_parser_rules_path
        rules = self._load_rules()
        self._exception_patterns: list[re.Pattern[str]] = [
            re.compile(entry.pattern) for entry in rules.exception_patterns
        ]
        self._noise_patterns: list[re.Pattern[str]] = [
            re.compile(pattern) for pattern in rules.noise_strip_patterns
        ]
        severity_words = [re.escape(word) for word in rules.severity_keywords]
        self._severity_pattern = re.compile(rf"\b(?:{'|'.join(severity_words)})\b", re.IGNORECASE)
        self._fallback_exception: str = rules.fallback_exception_name
        self._max_scan_lines: int = rules.limits.max_scan_lines
        self._max_stacktrace_lines: int = rules.limits.max_stacktrace_lines
        self._max_summary_length: int = rules.limits.max_summary_length

    def _load_rules(self) -> LogParserRulesConfig:
        """Load and validate regex patterns and parsing limits from external JSON config."""
        if not self.rules_path.exists():
            raise IncidentTriageError(
                message=f"Log parser rules file not found at {self.rules_path}",
                details={"path": str(self.rules_path)},
            )
        try:
            raw_data = json.loads(self.rules_path.read_text(encoding="utf-8"))
            return LogParserRulesConfig.model_validate(raw_data)
        except (OSError, json.JSONDecodeError, ValidationError, re.error) as exc:
            raise IncidentTriageError(
                message=f"Failed to load log parser rules from {self.rules_path}",
                details={"path": str(self.rules_path)},
            ) from exc

    @staticmethod
    def _extract_by_pattern(cleaned_log: str, pattern: re.Pattern[str]) -> tuple[str, str] | None:
        match = pattern.search(cleaned_log)
        if match:
            return match.group(1).split(".")[-1], match.group(2).strip()
        return None

    def _extract_exception(self, cleaned_log: str) -> tuple[str, str]:
        """Match configured exception patterns in priority order or fall back to severity line."""
        for pattern in self._exception_patterns:
            extracted = self._extract_by_pattern(cleaned_log, pattern)
            if extracted:
                return extracted
        return self._extract_error_line(cleaned_log)

    def _extract_error_line(self, cleaned_log: str) -> tuple[str, str]:
        """Fallback when no typed exception class is present: pick the first severity line or first line."""
        lines = [line for line in cleaned_log.split("\n") if line.strip()]
        for line in lines[: self._max_scan_lines]:
            if self._severity_pattern.search(line):
                return self._fallback_exception, self._clean_single_line(line)[: self._max_summary_length]
        first_clean = self._clean_single_line(lines[0]) if lines else ""
        return self._fallback_exception, first_clean[: self._max_summary_length]

    def _clean_single_line(self, line: str) -> str:
        clean = line.strip()
        for pattern in self._noise_patterns:
            clean = pattern.sub("", clean)
        return clean.strip()

    def _sanitize_stacktrace(self, cleaned_log: str) -> str:
        stripped = [
            cleaned_line
            for line in cleaned_log.split("\n")[: self._max_scan_lines]
            if (cleaned_line := self._clean_single_line(line))
        ]
        return "\n".join(stripped[: self._max_stacktrace_lines])

    def parse(self, raw_log: str) -> dict[str, Any]:
        """Clean raw log, strip boilerplate timestamps/thread ids, and extract exception class and root cause."""
        cleaned_log = raw_log.strip()
        exception_class, root_cause = self._extract_exception(cleaned_log)
        return {
            "detected_exception": exception_class,
            "root_cause_summary": root_cause,
            "clean_stacktrace": self._sanitize_stacktrace(cleaned_log),
            "raw_length": len(raw_log),
        }


log_parser = LogParser()
parse_log_stacktrace = log_parser.parse
