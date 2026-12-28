"""Shared deterministic extraction of shell/SQL commands from Markdown runbook fenced blocks."""

import re

_CMD_BLOCK_RE = re.compile(
    r"```(bash|sh|shell|console|kubectl|sql)\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)


def _strip_sql_comments(text: str) -> str:
    """Remove -- line comments and /* ... */ block comments outside SQL string literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    quote: str | None = None
    while i < n:
        ch = text[i]
        if quote:
            out.append(ch)
            if ch == quote:
                if i + 1 < n and text[i + 1] == quote:
                    out.append(text[i + 1])
                    i += 2
                    continue
                quote = None
            elif ch == "\\" and quote == "'" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "-" and i + 1 < n and text[i + 1] == "-":
            while i < n and text[i] not in "\r\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] in "\r\n":
                    out.append(text[i])
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _normalize_sql(text: str) -> str:
    """Collapse whitespace outside SQL string literals while preserving literal contents."""
    out: list[str] = []
    quote: str | None = None
    pending_space = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if quote:
            out.append(ch)
            if ch == quote:
                if i + 1 < n and text[i + 1] == quote:
                    out.append(text[i + 1])
                    i += 2
                    continue
                quote = None
            elif ch == "\\" and quote == "'" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            i += 1
            continue
        if ch in ("'", '"'):
            if pending_space and out:
                out.append(" ")
            pending_space = False
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch.isspace():
            pending_space = True
            i += 1
            continue
        if pending_space and out:
            out.append(" ")
        pending_space = False
        out.append(ch)
        i += 1
    return "".join(out).strip()


def _split_sql_statements(text: str) -> list[str]:
    """Split SQL text on semicolons outside string literals, keeping trailing semicolons."""
    statements: list[str] = []
    current: list[str] = []
    quote: str | None = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if quote:
            current.append(ch)
            if ch == quote:
                if i + 1 < n and text[i + 1] == quote:
                    current.append(text[i + 1])
                    i += 2
                    continue
                quote = None
            elif ch == "\\" and quote == "'" and i + 1 < n:
                current.append(text[i + 1])
                i += 2
                continue
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            current.append(ch)
            i += 1
            continue
        if ch == ";":
            current.append(ch)
            statement = _normalize_sql("".join(current))
            if statement and statement != ";":
                statements.append(statement)
            current = []
            i += 1
            continue
        current.append(ch)
        i += 1
    tail = _normalize_sql("".join(current))
    if tail:
        statements.append(tail)
    return statements


def _strip_shell_comment(line: str) -> str:
    """Remove a # comment outside quotes when # starts a word."""
    out: list[str] = []
    quote: str | None = None
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            out.append(ch)
            escaped = False
            continue
        if ch == "\\" and quote != "'":
            out.append(ch)
            escaped = True
            continue
        if quote:
            out.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            out.append(ch)
            continue
        if ch == "#" and (idx == 0 or line[idx - 1].isspace()):
            break
        out.append(ch)
    return "".join(out).rstrip()


def _extract_shell_commands(block: str) -> list[str]:
    """Extract shell commands, dropping # comments and joining backslash continuations."""
    commands: list[str] = []
    current = ""
    for raw_line in block.splitlines():
        line = _strip_shell_comment(raw_line).strip()
        if not line:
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
    return commands


def _extract_sql_commands(block: str) -> list[str]:
    """Extract SQL statements, dropping -- comments and joining multiline statements."""
    return _split_sql_statements(_strip_sql_comments(block))


def extract_fenced_commands(remediation_text: str, *, limit: int = 8) -> list[str]:
    """Extract commands from fenced blocks, joining multiline SQL and stripping comments."""
    if not remediation_text or limit <= 0:
        return []
    commands: list[str] = []
    for lang, block in _CMD_BLOCK_RE.findall(remediation_text):
        block_commands = _extract_sql_commands(block) if lang.lower() == "sql" else _extract_shell_commands(block)
        for cmd in block_commands:
            if cmd:
                commands.append(cmd)
                if len(commands) >= limit:
                    return commands
    return commands[:limit]
