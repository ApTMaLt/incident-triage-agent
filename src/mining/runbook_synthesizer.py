"""Synthesizes structured Markdown runbooks from confirmed SLOW_PATH resolutions."""

import hashlib
import re

from src.rag.runbook_service import runbook_service

_SLUG_RE = re.compile(r"[^a-z0-9]+")


class RunbookSynthesizer:
    """Generates and atomically indexes new Markdown runbooks from verified incidents."""

    @staticmethod
    def _slugify(value: str) -> str:
        cleaned = _SLUG_RE.sub("_", value.lower()).strip("_")
        return cleaned[:32] or "incident"

    def build_markdown(
        self,
        service_name: str,
        error_signature: str,
        root_cause: str,
        remediation_steps: list[str],
        fix_commands: list[str],
    ) -> tuple[str, str]:
        """Return (title, markdown_content) adhering to project runbook format."""
        title = f"Auto: {service_name} - {error_signature[:80] or 'resolved incident'}"
        step_lines = [f"{idx}. {step}" for idx, step in enumerate(remediation_steps, 1)] or [
            "1. Verify service health and logs",
            "2. Apply confirmed remediation commands below",
        ]
        commands_block = "\n".join(fix_commands) if fix_commands else "# No shell commands recorded"
        content = "\n".join(
            [
                f"# Title: {title}",
                "",
                "## Symptoms",
                f"- Service: `{service_name}`",
                f"- Error signature: `{error_signature or 'Unspecified'}`",
                "",
                "## Root Cause",
                root_cause or "Confirmed by on-call engineer from SLOW_PATH investigation.",
                "",
                "## Remediation",
                *step_lines,
                "",
                "```bash",
                commands_block,
                "```",
                "",
            ]
        )
        return title, content

    def synthesize_and_index(
        self,
        service_name: str,
        error_signature: str,
        root_cause: str,
        remediation_steps: list[str],
        fix_commands: list[str],
    ) -> str:
        """Persist synthesized runbook atomically into data/runbooks and ChromaDB."""
        digest = hashlib.sha256(f"{service_name}:{error_signature}".encode()).hexdigest()[:8]
        error_type = f"auto_{self._slugify(service_name)}_{digest}"
        title, content = self.build_markdown(
            service_name=service_name,
            error_signature=error_signature,
            root_cause=root_cause,
            remediation_steps=remediation_steps,
            fix_commands=fix_commands,
        )
        result = runbook_service.save_and_index(title=title, error_type=error_type, content=content)
        return str(result.get("filename") or f"{error_type}.md")


runbook_synthesizer = RunbookSynthesizer()
