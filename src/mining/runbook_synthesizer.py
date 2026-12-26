"""Synthesizes structured Markdown runbooks from confirmed SLOW_PATH resolutions."""

import hashlib
import re

from src.agent.command_guardrail import command_guardrail
from src.core.sanitizer import sanitize_log
from src.rag.runbook_service import runbook_service
from src.rag.vector_store import VectorStoreManager
from src.schemas.incident import RiskLevel

_SLUG_RE = re.compile(r"[^a-z0-9]+")


class RunbookSynthesizer:
    """Generates and atomically indexes new Markdown runbooks from verified incidents."""

    @staticmethod
    def _slugify(value: str) -> str:
        cleaned = _SLUG_RE.sub("_", value.lower()).strip("_")
        return cleaned[:32] or "incident"

    @staticmethod
    def _sanitize_commands(fix_commands: list[str]) -> list[str]:
        """Redact secrets and comment out DESTRUCTIVE_BLOCKED commands so FAST_PATH cannot emit them."""
        if not fix_commands:
            return []
        sanitized_cmds = [sanitize_log(cmd).strip() for cmd in fix_commands if cmd.strip()]
        evaluated = command_guardrail.classify_commands(sanitized_cmds)
        safe_lines: list[str] = []
        for item in evaluated:
            if item.risk_level == RiskLevel.DESTRUCTIVE_BLOCKED:
                safe_lines.append(f"# BLOCKED BY GUARDRAIL (DESTRUCTIVE_BLOCKED): {item.command}")
            else:
                safe_lines.append(item.command)
        return safe_lines

    def build_markdown(
        self,
        service_name: str,
        error_signature: str,
        root_cause: str,
        remediation_steps: list[str],
        fix_commands: list[str],
    ) -> tuple[str, str]:
        """Return (title, markdown_content) adhering to project runbook format."""
        safe_service = sanitize_log(service_name)
        safe_signature = sanitize_log(error_signature)
        safe_root_cause = sanitize_log(root_cause)
        safe_steps = [sanitize_log(step) for step in remediation_steps]
        safe_commands = self._sanitize_commands(fix_commands)

        title = f"Auto: {safe_service} - {safe_signature[:80] or 'resolved incident'}"
        step_lines = [f"{idx}. {step}" for idx, step in enumerate(safe_steps, 1)] or [
            "1. Verify service health and logs",
            "2. Apply confirmed remediation commands below",
        ]
        commands_block = "\n".join(safe_commands) if safe_commands else "# No shell commands recorded"
        content = "\n".join(
            [
                f"# Title: {title}",
                "",
                "## Symptoms",
                f"- Service: `{safe_service}`",
                f"- Error signature: `{safe_signature or 'Unspecified'}`",
                "",
                "## Root Cause",
                safe_root_cause or "Confirmed by on-call engineer from SLOW_PATH investigation.",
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
        store: VectorStoreManager | None = None,
    ) -> str:
        """Persist synthesized runbook atomically into data/runbooks and ChromaDB."""
        target_store = store
        if target_store is None:
            from src.agent.tools import get_vector_store

            target_store = get_vector_store()

        digest = hashlib.sha256(f"{service_name}:{error_signature}".encode()).hexdigest()[:8]
        error_type = f"auto_{self._slugify(service_name)}_{digest}"
        title, content = self.build_markdown(
            service_name=service_name,
            error_signature=error_signature,
            root_cause=root_cause,
            remediation_steps=remediation_steps,
            fix_commands=fix_commands,
        )
        result = runbook_service.save_and_index(
            store=target_store,
            title=title,
            error_type=error_type,
            content=content,
        )
        return str(result.get("source_file") or f"{error_type}.md")


runbook_synthesizer = RunbookSynthesizer()
