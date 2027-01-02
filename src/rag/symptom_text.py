"""Symptom-only Markdown text extraction for retrieval indexing without mutating source runbooks."""

from __future__ import annotations

import re

_SECTION_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
_KEEP_SECTION_KEYWORDS = ("symptom", "симптом", "error", "ошиб", "root cause", "причин", "signature", "сигнатур")
_DROP_SECTION_KEYWORDS = ("remediation", "восстановлен", "fix", "resolution", "mitigation", "rollback", "откат")
_FENCED_BLOCK_RE = re.compile(r"```(?:bash|sh|shell|console|kubectl|sql)?\s*\n.*?```", re.DOTALL | re.IGNORECASE)


def extract_symptom_only_text(markdown: str, *, max_chars: int = 1600) -> tuple[str, bool]:
    """Extract Title + Error signature + Symptoms + Root Cause text (dropping Remediation blocks).

    Returns ``(symptom_text, used_fallback)``.
    """
    lines = markdown.splitlines()
    title_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and not stripped.startswith("## "):
            title_lines.append(stripped)
        elif re.match(r"^-\s*Error signature:", stripped, re.IGNORECASE):
            title_lines.append(stripped)

    matches = list(_SECTION_RE.finditer(markdown))
    kept_blocks: list[str] = []
    for idx, match in enumerate(matches):
        heading = match.group(1).strip()
        heading_low = heading.lower()
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(markdown)
        section_text = markdown[start:end].strip()
        if any(tok in heading_low for tok in _DROP_SECTION_KEYWORDS):
            continue
        if any(tok in heading_low for tok in _KEEP_SECTION_KEYWORDS):
            kept_blocks.append(section_text)

    if not kept_blocks:
        stripped_md = _FENCED_BLOCK_RE.sub("", markdown).strip()
        return stripped_md[:max_chars], True

    merged = "\n\n".join([*title_lines, *kept_blocks]).strip()
    return merged[:max_chars], False
