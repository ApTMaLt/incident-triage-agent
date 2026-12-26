"""Structural Markdown chunker for incident runbooks."""

import re
from dataclasses import dataclass
from typing import Any

from src.core.config import settings


@dataclass(frozen=True)
class RunbookChunk:
    """Single indexed chunk derived from a Markdown runbook."""

    id: str
    content: str
    metadata: dict[str, Any]


class RunbookChunker:
    """Splits Markdown runbooks by section headings and size with overlap."""

    _SECTION_SPLIT_RE = re.compile(r"^(#{2,3}\s+.+)$", re.MULTILINE)

    def __init__(
        self,
        max_chars: int | None = None,
        overlap_chars: int | None = None,
        remediation_pattern: re.Pattern[str] | None = None,
    ):
        self.max_chars = max_chars if max_chars is not None else settings.chunk_max_chars
        self.overlap_chars = overlap_chars if overlap_chars is not None else settings.chunk_overlap_chars
        self._remediation_pattern = remediation_pattern

    def _split_oversized_text(self, text: str, header_prefix: str) -> list[str]:
        """Split a section body exceeding max_chars along paragraph/line boundaries with overlap."""
        available = max(200, self.max_chars - len(header_prefix) - 2)
        if len(text) <= available:
            return [f"{header_prefix}\n\n{text}".strip()] if header_prefix else [text.strip()]

        blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
        if len(blocks) == 1 and len(blocks[0]) > available:
            blocks = [line.strip() for line in text.splitlines() if line.strip()]

        pieces: list[str] = []
        current = ""
        for block in blocks:
            if len(block) > available:
                if current:
                    pieces.append(current)
                    current = ""
                step = max(100, available - self.overlap_chars)
                for start in range(0, len(block), step):
                    pieces.append(block[start : start + available])
                continue

            candidate = f"{current}\n\n{block}" if current else block
            if len(candidate) <= available:
                current = candidate
            else:
                if current:
                    pieces.append(current)
                tail = current[-self.overlap_chars :].strip() if self.overlap_chars > 0 and current else ""
                if tail and len(tail) + len(block) + 2 <= available:
                    current = f"{tail}\n\n{block}"
                else:
                    current = block

        if current:
            pieces.append(current)

        return [f"{header_prefix}\n\n{piece}".strip() if header_prefix else piece.strip() for piece in pieces]

    def _extract_sections(self, content: str) -> list[tuple[str, str]]:
        """Split Markdown content into (section_title, section_body) pairs."""
        matches = list(self._SECTION_SPLIT_RE.finditer(content))
        if not matches:
            return [("Overview", content.strip())]

        sections: list[tuple[str, str]] = []
        preamble = content[: matches[0].start()].strip()
        if preamble:
            sections.append(("Overview", preamble))

        for idx, match in enumerate(matches):
            heading_line = match.group(1).strip()
            section_title = re.sub(r"^#{2,3}\s+", "", heading_line).strip()
            body_start = match.end()
            body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(content)
            body = content[body_start:body_end].strip()
            full_section = f"{heading_line}\n{body}".strip() if body else heading_line
            sections.append((section_title, full_section))
        return sections

    def chunk_runbook(
        self,
        slug: str,
        source_file: str,
        title: str,
        content: str,
    ) -> list[RunbookChunk]:
        """Split a single runbook into metadata-enriched chunks."""
        header_prefix = f"# {title}"
        sections = self._extract_sections(content.strip())
        chunks: list[RunbookChunk] = []
        chunk_index = 0

        for section_title, section_text in sections:
            is_remediation = bool(
                self._remediation_pattern and self._remediation_pattern.search(section_title)
            )
            prefix = "" if section_text.startswith("# ") else header_prefix
            parts = self._split_oversized_text(section_text, header_prefix=prefix)
            for part in parts:
                chunks.append(
                    RunbookChunk(
                        id=f"runbook_{slug}_chunk_{chunk_index}",
                        content=part,
                        metadata={
                            "source_file": source_file,
                            "title": title,
                            "error_type": slug,
                            "section_title": section_title,
                            "chunk_index": chunk_index,
                            "is_remediation": is_remediation,
                        },
                    )
                )
                chunk_index += 1

        return chunks
