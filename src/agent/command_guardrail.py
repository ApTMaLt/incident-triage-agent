"""Risk classification guardrail for potentially destructive shell/SQL remediation commands."""

import re


class CommandRiskGuardrail:
    """Detects destructive patterns in generated fix commands to warn operators before execution."""

    _DANGEROUS_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f\b", re.IGNORECASE),
        re.compile(r"\brm\s+-[a-zA-Z]*f[a-zA-Z]*r\b", re.IGNORECASE),
        re.compile(r"\bdrop\s+(?:database|table|schema)\b", re.IGNORECASE),
        re.compile(r"\btruncate\s+table\b", re.IGNORECASE),
        re.compile(r"\bmkfs(?:\.[a-z0-9]+)?\b", re.IGNORECASE),
        re.compile(r"\bdd\s+if=", re.IGNORECASE),
        re.compile(r"\b(?:curl|wget)\b.*\|\s*(?:sh|bash|zsh)\b", re.IGNORECASE),
        re.compile(r"\bchmod\s+-R\s+777\b", re.IGNORECASE),
    )

    def find_dangerous(self, commands: list[str]) -> list[str]:
        """Return commands that match known destructive patterns."""
        flagged: list[str] = []
        for command in commands:
            if any(pattern.search(command) for pattern in self._DANGEROUS_PATTERNS):
                flagged.append(command)
        return flagged


command_guardrail = CommandRiskGuardrail()
