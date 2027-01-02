"""Log and stacktrace parsing tool driven by declarative rules config."""

import json
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.core.config import settings
from src.core.config_schemas import LogParserRulesConfig
from src.core.exceptions import IncidentTriageError

_NOISE_ACCESS_RE = re.compile(r"(?:\b200 OK\b|\bstatus=200\b|GET /metrics\b|GET /health\b)", re.IGNORECASE)
_BENIGN_LOG_RE = re.compile(
    r"(?:\b200 OK\b|\bstatus=200\b|GET /metrics\b|GET /health\b|\bHTTP 200\b|"
    r"^\s*INFO:\s+(?:\d{1,3}\.){3}\d{1,3}:\d+\s+-\s+\"(?:GET|HEAD)\s+)",
    re.IGNORECASE,
)
_HIGH_SIGNAL_RE = re.compile(
    r"(?:\b(?:FATAL|CRITICAL|ERROR|PANIC|EXCEPTION|OOM|OUTOFMEMORY|TIMEOUT|TIMED OUT|"
    r"REFUSED|RESET|DENIED|FAILED|FAILURE|DEADLOCK|TRACEBACK|CAUSED BY|SCRAPE FAILED)\b|"
    r"(?:ошибк|сбой|авари|упал|завис|недоступн|отказ|переполн|исчерпан|таймаут|превышен|блокировк|не хватает|не удалось|нет места)|"
    r"\bHTTP\s+(?:[45]\d{2}|None)\b|\bReadTimeout\b|\bConnectTimeout\b|\bstatus=[45]\d{2}\b|"
    r"\b[45]\d{2}\s+(?:Bad Gateway|Gateway Time-?out|Request Entity Too Large|Internal Server Error)\b)",
    re.IGNORECASE,
)
_HTTP_PROBE_PREFIX_RE = re.compile(r"^HTTP\s+\S+\s*\([^)]*\):\s*", re.IGNORECASE)
_JSON_ERR_RE = re.compile(r'"(?:error|msg|message|err|detail)"\s*:\s*"((?:\\.|[^"\\])+?)"', re.IGNORECASE)
_JSON_TRUNC_ERR_RE = re.compile(r'"(?:error|msg|message|err|detail)"\s*:\s*"((?:\\.|[^"\\]){8,})', re.IGNORECASE)
_LOGFMT_MSG_RE = re.compile(r'(?:^|\s)(?:msg|message|err|error|detail)="((?:\\.|[^"\\])+?)"', re.IGNORECASE)
_STRUCTURED_KEYS = ("error", "msg", "message", "err", "detail")
_HTML_TITLE_RE = re.compile(r"<title>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_TS_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?Z?\s*(?:\[[^\]]+\]\s*)?")
_HTML_TAG_RE = re.compile(r"</?(?:html|head|body|hr|center|h1|h2|p|div)[^>]*>", re.IGNORECASE)
_ACCESS_LINE_RE = re.compile(
    r"^(?:INFO:\s+\d+\.\d+\.\d+\.\d+:\d+\s+-\s+\"[A-Z]+\s+|"
    r"(?:\+\d{2}:\d{2}|-\d{2}:\d{2}|Z|\d{4}-\d{2}-\d{2}[T\s][\d:.+-]+)?\s*status=\d{3}\s+method=[A-Z]+)",
    re.IGNORECASE,
)


def _clean_json_val(raw_val: str) -> str:
    return raw_val.replace("\\n", " ").replace("\\t", " ").replace('\\"', '"').replace("\\\\", "\\").strip()


def _unwrap_structured_once(line: str) -> str | None:
    """Extract payload from one JSON object or logfmt wrapper line, returning None if unchanged."""
    stripped = line.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                for key in _STRUCTURED_KEYS:
                    val = obj.get(key)
                    if isinstance(val, str) and len(val.strip()) >= 6:
                        return val.strip()
        except json.JSONDecodeError:
            pass
    # Only treat lines that look like structured key=val / JSON objects as wrappers (skip garbage < 6 chars).
    if stripped.startswith("{"):
        json_match = _JSON_ERR_RE.search(stripped)
        if json_match:
            cleaned = _clean_json_val(json_match.group(1))
            if len(cleaned) >= 6:
                return cleaned
        trunc_match = _JSON_TRUNC_ERR_RE.search(stripped)
        if trunc_match:
            cleaned = _clean_json_val(trunc_match.group(1))
            if len(cleaned) >= 6:
                return cleaned
    logfmt_match = _LOGFMT_MSG_RE.search(stripped)
    if logfmt_match:
        cleaned = _clean_json_val(logfmt_match.group(1))
        if len(cleaned) >= 6:
            return cleaned
    return None


def _strip_single_wrapper_line(raw_line: str) -> str:
    line = raw_line.strip()
    if not line:
        return ""
    for _ in range(3):
        line = _HTTP_PROBE_PREFIX_RE.sub("", line).strip()
        html_match = _HTML_TITLE_RE.search(line)
        if html_match:
            return html_match.group(1).strip()
        unwrapped = _unwrap_structured_once(line)
        if unwrapped is None or unwrapped == line:
            break
        line = unwrapped
    line = _HTML_TAG_RE.sub(" ", line).strip()
    line = _TS_PREFIX_RE.sub("", line).strip()
    return " ".join(line.split())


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

    def has_failure_signal(self, raw_log: str) -> bool:
        """Return True if any line contains a failure, exception, Cyrillic error, or 4xx/5xx signal."""
        return any(_HIGH_SIGNAL_RE.search(line) for line in raw_log.splitlines() if line.strip())

    def is_healthy_telemetry_only(self, raw_log: str) -> bool:
        """Return True ONLY when telemetry shows 200 OK lines and every line is demonstrably benign."""
        lines = [line.strip() for line in raw_log.splitlines() if line.strip()]
        if not lines:
            return False
        has_ok = any("200 OK" in line or "status=200" in line or "HTTP 200" in line for line in lines)
        if not has_ok or self.has_failure_signal(raw_log):
            return False
        return all(_BENIGN_LOG_RE.search(line) for line in lines)

    def strip_transport_wrappers(self, text: str) -> str:
        """Strip generic HTTP/JSON/HTML/access/timestamp wrappers while keeping core error text verbatim."""
        cleaned_lines: list[str] = []
        seen: set[str] = set()
        for raw_line in text.splitlines():
            stripped = _strip_single_wrapper_line(raw_line)
            if not stripped or _ACCESS_LINE_RE.search(stripped):
                continue
            key = stripped.lower()
            if key not in seen:
                seen.add(key)
                cleaned_lines.append(stripped)
        if not cleaned_lines:
            fallback = [_strip_single_wrapper_line(ln) for ln in text.splitlines()]
            cleaned_lines = [ln for ln in fallback if ln]
        return "\n".join(cleaned_lines) if cleaned_lines else text.strip()

    def extract_high_signal_query(self, raw_log: str, max_chars: int = 600) -> str:
        """Keep failure/error lines (even on /metrics or /health) and strip pure 200 OK noise."""
        lines = [line.strip() for line in raw_log.splitlines() if line.strip()]
        if len(lines) <= 1:
            return raw_log.strip()[:max_chars]
        # Never discard a line with a real error signal just because it mentions GET /metrics or /health.
        signal_lines = [line for line in lines if _HIGH_SIGNAL_RE.search(line)]
        if not signal_lines:
            non_noise = [line for line in lines if not _NOISE_ACCESS_RE.search(line)]
            signal_lines = non_noise or lines
        return "\n".join(signal_lines)[:max_chars]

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
extract_high_signal_query = log_parser.extract_high_signal_query
has_failure_signal = log_parser.has_failure_signal
is_healthy_telemetry_only = log_parser.is_healthy_telemetry_only
strip_transport_wrappers = log_parser.strip_transport_wrappers
