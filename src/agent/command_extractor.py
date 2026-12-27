"""Shared deterministic extraction of shell/SQL commands from Markdown runbook fenced blocks."""

import re

_CMD_LINE_RE = re.compile(
    r"```(?:bash|sh|shell|console|kubectl|sql)\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)


def extract_fenced_commands(remediation_text: str, *, limit: int = 8) -> list[str]:
    """Extract commands from fenced blocks, joining trailing backslash continuations."""
    if not remediation_text:
        return []
    commands: list[str] = []
    for block in _CMD_LINE_RE.findall(remediation_text):
        current = ""
        for raw_line in block.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                if current:
                    commands.append(current.strip())
                    current = ""
                continue
            if line.endswith("\\"):
                current = f"{current} {line[:-1].rstrip()}".strip()
            else:
                merged = f"{current} {line}".strip()
                commands.append(merged)
                current = ""
        if current:
            commands.append(current.strip())
    return commands[: max(0, limit)]
