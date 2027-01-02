"""Service class for runbook chunking, persistence, citation formatting, and ChromaDB indexing."""

import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.agent.incident_fingerprint import coerce_fingerprint_dict
from src.agent.verification_probe import (
    ProbeSpecError,
    parse_runbook_metadata,
    render_metadata_blocks,
    validate_probe_spec,
)
from src.core.config import settings
from src.core.config_schemas import RunbookRulesConfig
from src.core.enums import RunbookStatus
from src.core.exceptions import IncidentTriageError
from src.rag.chunker import RunbookChunk, RunbookChunker
from src.rag.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


class RunbookService:
    """Manages runbook file persistence, heading citation extraction, chunking, and vector indexing."""

    _TITLE_RE = re.compile(r"^#\s+(?:Title:\s*)?(.+)$", re.MULTILINE)

    def __init__(
        self,
        rules_path: Path | None = None,
        runbooks_dir: Path | None = None,
    ):
        self.rules_path = rules_path or settings.runbook_rules_path
        self.runbooks_dir = runbooks_dir or settings.runbooks_dir
        self._heading_pattern = self._load_heading_pattern()
        self.chunker = RunbookChunker(remediation_pattern=self._heading_pattern)

    def _load_heading_pattern(self) -> re.Pattern[str] | None:
        """Load and validate remediation heading keywords from external config."""
        if not self.rules_path.exists():
            return None
        try:
            data = json.loads(self.rules_path.read_text(encoding="utf-8"))
            parsed = RunbookRulesConfig.model_validate(data)
            keywords = [re.escape(keyword.strip()) for keyword in parsed.remediation_heading_keywords if keyword.strip()]
            return re.compile(rf"({'|'.join(keywords)})", re.IGNORECASE) if keywords else None
        except (OSError, json.JSONDecodeError, ValidationError, re.error) as exc:
            logger.error("Failed to load runbook rules from %s: %s", self.rules_path, exc)
            raise IncidentTriageError(
                message=f"Invalid runbook rules configuration at {self.rules_path}",
                details={"path": str(self.rules_path)},
            ) from exc

    @classmethod
    def extract_title(cls, content: str, fallback_slug: str = "custom_runbook") -> str:
        """Extract Markdown H1 title from runbook content or derive from slug."""
        title_match = cls._TITLE_RE.search(content)
        return title_match.group(1).strip() if title_match else fallback_slug.replace("_", " ").title()

    @staticmethod
    def sanitize_error_type(error_type: str) -> str:
        """Sanitize error_type slug for safe filename and document ID generation."""
        slug = re.sub(r"[^a-zA-Z0-9_-]", "_", error_type.strip().lower()).strip("_")
        return slug or "custom_runbook"

    def is_remediation_heading(self, heading: str) -> bool:
        """Return True if a Markdown heading matches configured remediation keywords."""
        return bool(self._heading_pattern and self._heading_pattern.search(heading))

    def chunk_runbook(self, slug: str, source_file: str, title: str, content: str) -> list[RunbookChunk]:
        """Split a runbook into metadata-enriched chunks using the configured RunbookChunker."""
        return self.chunker.chunk_runbook(slug=slug, source_file=source_file, title=title, content=content)

    def format_source(self, source_file: str, content: str = "", section_title: str = "") -> str:
        """Format runbook citation with the actual remediation/matched Markdown heading if present."""
        if section_title:
            return f"{source_file} [Раздел: {section_title.strip()}]"
        if not content or self._heading_pattern is None:
            return source_file
        headings = re.findall(r"^#{1,3}\s+(.+)$", content, re.MULTILINE)
        for heading in headings:
            if self._heading_pattern.search(heading):
                return f"{source_file} [Раздел: {heading.strip()}]"
        return source_file

    def save_and_index(
        self,
        store: VectorStoreManager,
        title: str,
        error_type: str,
        content: str,
        *,
        fingerprint: Any = None,
        verification_probe: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically persist markdown runbook, replace its chunks in ChromaDB, and return summary."""
        safe_slug = self.sanitize_error_type(error_type)
        filename = f"{safe_slug}.md"
        doc_id = f"runbook_{safe_slug}"
        target_path = self.runbooks_dir / filename
        fingerprint_payload = coerce_fingerprint_dict(fingerprint)
        probe_payload: dict[str, Any] | None = None
        if verification_probe is not None:
            try:
                probe_payload = validate_probe_spec(verification_probe)
            except ProbeSpecError as exc:
                raise ValueError(f"Invalid verification_probe: {exc}") from exc
        metadata_blocks = render_metadata_blocks(
            fingerprint=fingerprint_payload,
            verification_probe=probe_payload,
        )
        if metadata_blocks:
            content = content.rstrip() + metadata_blocks

        from src.core.config import settings

        replace_kwargs: dict[str, Any] = {}
        if settings.embedding_whole_runbook:
            from scripts.build_symptom_index_docs import extract_symptom_only_text

            max_chars = settings.embedding_whole_max_chars
            sym_text, _used_fb = extract_symptom_only_text(content, max_chars=max_chars)
            doc_ids = [f"runbook_{safe_slug}_whole"]
            doc_texts = [content[:max_chars]]
            doc_metas = [
                {
                    "source_file": filename,
                    "title": title,
                    "error_type": safe_slug,
                    "chunk_index": 0,
                    "is_remediation": True,
                }
            ]
            replace_kwargs["embeddings"] = store.generate_embeddings([sym_text], is_query=False, batch_size=1)
        else:
            chunks = self.chunk_runbook(slug=safe_slug, source_file=filename, title=title, content=content)
            doc_ids = [chunk.id for chunk in chunks]
            doc_texts = [chunk.content for chunk in chunks]
            doc_metas = [chunk.metadata for chunk in chunks]

        self.runbooks_dir.mkdir(parents=True, exist_ok=True)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.runbooks_dir),
                prefix=f".{safe_slug}.",
                suffix=".tmp",
                delete=False,
            ) as temp_file:
                temp_file.write(content)
                temp_path = Path(temp_file.name)

            store.replace_source_documents(
                source_file=filename,
                ids=doc_ids,
                documents=doc_texts,
                metadatas=doc_metas,
                **replace_kwargs,
            )
            os.replace(temp_path, target_path)
            temp_path = None
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)

        return {
            "status": RunbookStatus.CREATED.value,
            "id": doc_id,
            "title": title,
            "source_file": filename,
            "chunks_indexed": len(doc_ids),
            "total_runbooks": store.count_unique_runbooks(),
        }

    @classmethod
    def parse_markdown_file(cls, file_path: Path) -> dict[str, Any]:
        """Parse a markdown runbook file into structured metadata and content."""
        content = file_path.read_text(encoding="utf-8")
        error_type = file_path.stem
        metadata = parse_runbook_metadata(content)
        return {
            "id": f"runbook_{error_type}",
            "filename": file_path.name,
            "title": cls.extract_title(content, error_type),
            "error_type": error_type,
            "content": content,
            "fingerprint": metadata.fingerprint,
            "verification_probe": metadata.verification_probe,
            "probe_declared": metadata.probe_declared,
            "metadata_errors": list(metadata.errors),
        }


runbook_service = RunbookService()
