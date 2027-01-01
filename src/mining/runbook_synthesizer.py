"""Synthesizes structured Markdown runbooks from confirmed SLOW_PATH resolutions."""

import hashlib
import os
import re
from pathlib import Path

from src.agent.command_guardrail import command_guardrail
from src.agent.incident_fingerprint import coerce_fingerprint_dict
from src.agent.verification_probe import (
    ProbeSpecError,
    render_metadata_blocks,
    validate_probe_spec,
)
from src.core.config import settings
from src.core.sanitizer import sanitize_log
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
        *,
        fingerprint: object | None = None,
        verification_probe: dict[str, object] | None = None,
    ) -> tuple[str, str]:
        """Return (title, markdown_content) adhering to project runbook format."""
        safe_service = sanitize_log(service_name)
        safe_signature = sanitize_log(error_signature)
        safe_root_cause = sanitize_log(root_cause)
        safe_steps = [re.sub(r"```[\s\S]*?```", "[inline code omitted]", sanitize_log(step)).strip() for step in remediation_steps]
        safe_commands = self._sanitize_commands(fix_commands)
        fingerprint_payload = coerce_fingerprint_dict(fingerprint)
        probe_payload: dict[str, object] | None = None
        if verification_probe is not None:
            try:
                probe_payload = validate_probe_spec(verification_probe)
            except ProbeSpecError as exc:
                raise ValueError(f"Invalid verification_probe: {exc}") from exc

        title = f"Auto: {safe_service} - {safe_signature[:80] or 'resolved incident'}"
        step_lines = [f"{idx}. {step}" for idx, step in enumerate(safe_steps, 1)] or [
            "1. Verify service health and logs",
            "2. Apply confirmed remediation commands below",
        ]
        commands_block = "\n".join(safe_commands) if safe_commands else "# No shell commands recorded"
        content = "\n".join(
            [
                "<!-- status: draft, verified: false -->",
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
        metadata_blocks = render_metadata_blocks(
            fingerprint=fingerprint_payload,
            verification_probe=probe_payload,
        )
        if metadata_blocks:
            content = content.rstrip() + metadata_blocks
        return title, content

    def synthesize_draft(
        self,
        service_name: str,
        error_signature: str,
        root_cause: str,
        remediation_steps: list[str],
        fix_commands: list[str],
        drafts_dir: Path | None = None,
        *,
        fingerprint: object | None = None,
        verification_probe: dict[str, object] | None = None,
    ) -> str:
        """Persist synthesized runbook strictly as an unverified draft in data/runbooks_drafts/."""
        target_dir = Path(drafts_dir if drafts_dir is not None else settings.runbooks_drafts_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(f"{service_name}:{error_signature}".encode()).hexdigest()[:8]
        filename = f"auto_{self._slugify(service_name)}_{digest}.md"
        _, content = self.build_markdown(
            service_name=service_name,
            error_signature=error_signature,
            root_cause=root_cause,
            remediation_steps=remediation_steps,
            fix_commands=fix_commands,
            fingerprint=fingerprint,
            verification_probe=verification_probe,
        )
        target_path = target_dir / filename
        tmp_path = target_path.with_suffix(".md.tmp")
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, target_path)
        return filename

    def synthesize_and_index(
        self,
        service_name: str,
        error_signature: str,
        root_cause: str,
        remediation_steps: list[str],
        fix_commands: list[str],
        store: VectorStoreManager | None = None,
        *,
        fingerprint: object | None = None,
        verification_probe: dict[str, object] | None = None,
    ) -> str:
        """Draft-first safety alias: writes to data/runbooks_drafts/ without poisoning live ChromaDB."""
        del store
        return self.synthesize_draft(
            service_name=service_name,
            error_signature=error_signature,
            root_cause=root_cause,
            remediation_steps=remediation_steps,
            fix_commands=fix_commands,
            fingerprint=fingerprint,
            verification_probe=verification_probe,
        )


runbook_synthesizer = RunbookSynthesizer()
