"""Secret and credential redaction for raw incident logs prior to logging or LLM inference."""

import re


class LogSanitizer:
    """Redacts bearer tokens, credentialed URIs, key/value secrets, and cloud access keys."""

    _RULES: tuple[tuple[re.Pattern[str], str], ...] = (
        (
            re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
            "[REDACTED]",
        ),
        (re.compile(r"(?i)(authorization\s*:\s*(?:bearer|basic)\s+)[^\s\"',;]+"), r"\1[REDACTED]"),
        (re.compile(r"(?i)([a-z][a-z0-9+.-]*://[^:/\s]*:)[^@/\s]+(@)"), r"\1[REDACTED]\2"),
        (
            re.compile(
                r"(?i)\b(?:(?:[a-z0-9]+[_-])*(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|token)|(?:[a-z0-9]+[_-])+pass)"
                r"(\s*[:=]\s*['\"]?)([^'\"\s,;]+)"
            ),
            r"[REDACTED_KV]\1[REDACTED]",
        ),
        (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+\b"), "[REDACTED]"),
        (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED]"),
        (re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{34,40}\b"), "[REDACTED]"),
        (re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"), "[REDACTED]"),
        (re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"), "[REDACTED]"),
        (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), "[REDACTED]"),
    )

    def sanitize(self, raw_log: str) -> str:
        """Replace detected secrets with [REDACTED] while keeping error signatures intact."""
        sanitized = raw_log
        for pattern, replacement in self._RULES:
            sanitized = pattern.sub(replacement, sanitized)
        return sanitized


log_sanitizer = LogSanitizer()
sanitize_log = log_sanitizer.sanitize
