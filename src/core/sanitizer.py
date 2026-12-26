"""Secret and credential redaction for raw incident logs prior to logging or LLM inference."""

import re


class LogSanitizer:
    """Redacts bearer tokens, credentialed URIs, key/value secrets, and cloud access keys."""

    _RULES: tuple[tuple[re.Pattern[str], str], ...] = (
        (re.compile(r"(?i)(authorization\s*:\s*(?:bearer|basic)\s+)[^\s\"',;]+"), r"\1[REDACTED]"),
        (re.compile(r"(?i)([a-z][a-z0-9+.-]*://[^:/\s]+:)[^@/\s]+(@)"), r"\1[REDACTED]\2"),
        (
            re.compile(
                r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret)"
                r"(\s*[:=]\s*['\"]?)([^'\"\s,;]+)"
            ),
            r"\1\2[REDACTED]",
        ),
        (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED]"),
    )

    def sanitize(self, raw_log: str) -> str:
        """Replace detected secrets with [REDACTED] while keeping error signatures intact."""
        sanitized = raw_log
        for pattern, replacement in self._RULES:
            sanitized = pattern.sub(replacement, sanitized)
        return sanitized


log_sanitizer = LogSanitizer()
sanitize_log = log_sanitizer.sanitize
