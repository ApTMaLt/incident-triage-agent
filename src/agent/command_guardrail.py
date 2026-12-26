"""Three-tier Safety Net risk classification for shell/SQL/kubectl remediation commands."""

import re

from src.schemas.incident import RiskLevel, SafeCommandItem


class CommandRiskGuardrail:
    """Classifies generated fix commands into SAFE_READONLY, NEEDS_APPROVAL, or DESTRUCTIVE_BLOCKED."""

    _DESTRUCTIVE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
        (re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f\b", re.IGNORECASE), "Recursive forced file deletion"),
        (re.compile(r"\brm\s+-[a-zA-Z]*f[a-zA-Z]*r\b", re.IGNORECASE), "Recursive forced file deletion"),
        (re.compile(r"\bdrop\s+(?:database|table|schema)\b", re.IGNORECASE), "Drops database object"),
        (re.compile(r"\btruncate\s+table\b", re.IGNORECASE), "Truncates table data"),
        (re.compile(r"\bmkfs(?:\.[a-z0-9]+)?\b", re.IGNORECASE), "Formats filesystem"),
        (re.compile(r"\bdd\s+if=", re.IGNORECASE), "Raw block device write"),
        (re.compile(r"\b(?:curl|wget)\b.*\|\s*(?:sh|bash|zsh)\b", re.IGNORECASE), "Pipes remote script to shell"),
        (re.compile(r"\bchmod\s+-R\s+777\b", re.IGNORECASE), "Opens recursive world-writable permissions"),
        (re.compile(r"\bflushall\b", re.IGNORECASE), "Flushes all Redis databases"),
        (re.compile(r"\bkubectl\s+delete\s+namespace\b", re.IGNORECASE), "Deletes Kubernetes namespace"),
    )

    _MUTATING_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
        (re.compile(r"\bsystemctl\s+(?:restart|stop|reload)\b", re.IGNORECASE), "Changes systemd service state"),
        (re.compile(r"\bservice\s+\S+\s+(?:restart|stop|reload)\b", re.IGNORECASE), "Changes service state"),
        (re.compile(r"\bpg_terminate_backend\b", re.IGNORECASE), "Terminates active PostgreSQL sessions"),
        (re.compile(r"\bdocker\s+(?:rm|restart|stop|system\s+prune)\b", re.IGNORECASE), "Modifies Docker resources"),
        (re.compile(r"\bkubectl\s+(?:scale|rollout|delete|apply|patch)\b", re.IGNORECASE), "Modifies cluster state"),
        (re.compile(r"\bflushdb\b", re.IGNORECASE), "Flushes Redis database"),
        (re.compile(r"\bkill\s+-9\b", re.IGNORECASE), "Force-kills process"),
    )

    _READONLY_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(r"^\s*(?:sudo\s+)?(?:df|du|free|top|htop|ps|ss|netstat|uptime|ls|cat|head|tail|grep)\b", re.IGNORECASE),
        re.compile(r"^\s*(?:sudo\s+)?journalctl\b", re.IGNORECASE),
        re.compile(r"^\s*(?:sudo\s+-u\s+\S+\s+)?psql\b.*\b(?:select|show)\b", re.IGNORECASE),
        re.compile(r"^\s*select\b.*\bfrom\s+pg_stat_", re.IGNORECASE),
        re.compile(r"^\s*show\s+\S+", re.IGNORECASE),
        re.compile(r"^\s*kubectl\s+(?:get|describe|logs|top)\b", re.IGNORECASE),
        re.compile(r"^\s*docker\s+(?:ps|logs|inspect|stats|info)\b", re.IGNORECASE),
        re.compile(r"^\s*redis-cli\b.*\binfo\b", re.IGNORECASE),
        re.compile(r"^\s*curl\s+-[a-zA-Z]*I\b", re.IGNORECASE),
    )

    def classify_command(self, command: str) -> SafeCommandItem:
        """Classify a single command using fail-safe precedence."""
        for pattern, reason in self._DESTRUCTIVE_PATTERNS:
            if pattern.search(command):
                return SafeCommandItem(
                    command=command,
                    risk_level=RiskLevel.DESTRUCTIVE_BLOCKED,
                    safety_note=reason,
                )

        for pattern, reason in self._MUTATING_PATTERNS:
            if pattern.search(command):
                return SafeCommandItem(
                    command=command,
                    risk_level=RiskLevel.NEEDS_APPROVAL,
                    safety_note=reason,
                )

        for pattern in self._READONLY_PATTERNS:
            if pattern.search(command):
                return SafeCommandItem(
                    command=command,
                    risk_level=RiskLevel.SAFE_READONLY,
                    safety_note="Read-only diagnostic command",
                )

        return SafeCommandItem(
            command=command,
            risk_level=RiskLevel.NEEDS_APPROVAL,
            safety_note="Unrecognized command requires operator review",
        )

    def classify_commands(self, commands: list[str]) -> list[SafeCommandItem]:
        """Classify a list of remediation commands into three risk tiers."""
        return [self.classify_command(command) for command in commands]

    def find_dangerous(self, commands: list[str]) -> list[str]:
        """Return commands classified as DESTRUCTIVE_BLOCKED (backward-compatible helper)."""
        return [
            item.command
            for item in self.classify_commands(commands)
            if item.risk_level == RiskLevel.DESTRUCTIVE_BLOCKED
        ]


command_guardrail = CommandRiskGuardrail()
