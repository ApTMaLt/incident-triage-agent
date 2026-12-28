"""Constructs and validates structured IncidentReport models."""

import re
from typing import Any

from src.agent.command_extractor import extract_fenced_commands
from src.agent.command_guardrail import command_guardrail
from src.agent.execution_templates import render_runbook_templates
from src.core.metrics import metrics_registry
from src.schemas.incident import IncidentReport, RiskLevel, SeverityLevel


class ReportBuilder:
    """Validates, normalizes, and cleans structured IncidentReport payloads."""

    _FENCE_RE = re.compile(r"```(?:bash|sql|sh|yaml|json|properties)?\s*")

    @staticmethod
    def resolve_severity(raw_severity: Any) -> SeverityLevel:
        """Normalize severity value into a valid SeverityLevel enum."""
        sev = str(raw_severity).strip().upper()
        for level in SeverityLevel:
            if level.value in sev or level.value[:3] in sev:
                return level
        return SeverityLevel.HIGH

    @staticmethod
    def resolve_remediation_steps(report_data: dict[str, Any]) -> list[str]:
        """Ensure remediation steps list is populated."""
        if report_data.get("remediation_steps"):
            return list(report_data["remediation_steps"])

        if report_data.get("fix_commands"):
            return [
                f"Шаг {idx + 1}: Выполнить команду диагностики/исправления: {cmd}"
                for idx, cmd in enumerate(report_data["fix_commands"][:4])
            ]

        return [
            "1. Проверить журналы сервиса и ресурсы хоста",
            "2. Применить регламент из базы знаний",
        ]

    def _clean_code_artifacts(self, items: list[str]) -> list[str]:
        """Strip stray markdown code-fence tokens (e.g. '```bash', 'bash') from LLM lists."""
        cleaned: list[str] = []
        for item in items:
            text = self._FENCE_RE.sub("", item).replace("```", "").strip()
            if text and text.lower() not in {"bash", "sh", "sql", "shell", "yaml", "json"}:
                cleaned.append(text)
        return cleaned

    def finalize(
        self,
        report_data: dict[str, Any],
        matched_runbook_source: str | None,
        service_health_str: str | None,
        agent_steps: list[str] | None = None,
        process_mining_insight: str | None = None,
        detected_service: str | None = None,
        authoritative_service: str | None = None,
        matched_runbook_content: str | None = None,
        env_context: dict[str, Any] | None = None,
        probe_facts: Any = None,
    ) -> IncidentReport:
        """Validate and enrich report dictionary into IncidentReport object."""
        report_data["severity"] = self.resolve_severity(report_data.get("severity", "HIGH"))
        steps = list(agent_steps or [])
        llm_relevant = report_data.get("runbook_relevant", True)
        if not matched_runbook_source:
            report_data["runbook_source"] = "Не найден в базе знаний (эвристический анализ)"
            report_data["runbook_relevant"] = False
        elif llm_relevant is False:
            report_data["runbook_source"] = "Не найден в базе знаний (эвристический анализ)"
            report_data["runbook_relevant"] = False
            metrics_registry.record_runbook_abstention()
            steps.append("Верификация (LLM): кандидат отклонён как нерелевантный")
        else:
            report_data["runbook_source"] = matched_runbook_source
            report_data["runbook_relevant"] = True

        # Avoid leaking a hallucinated service name when the candidate was rejected and no service was detected.
        if authoritative_service:
            # RED/USE telemetry localization is grounded in live counters and overrides LLM guesses (e.g. 'factory-app').
            report_data["service_name"] = authoritative_service
        elif not report_data["runbook_relevant"] and detected_service is None:
            report_data["service_name"] = "unknown"

        if service_health_str:
            report_data["service_health"] = service_health_str
        if process_mining_insight:
            report_data["process_mining_insight"] = process_mining_insight

        cleaned_commands = self._clean_code_artifacts(list(report_data.get("fix_commands") or []))
        if report_data["runbook_relevant"] and matched_runbook_content:
            template_results = render_runbook_templates(
                matched_runbook_content,
                env_context=env_context,
                probe_facts=probe_facts,
            )
            rendered_commands = [result.command for result in template_results if result.ok and result.command]
            if rendered_commands:
                cleaned_commands = self._clean_code_artifacts(rendered_commands)
                steps.append(f"Execution templates rendered ({len(cleaned_commands)})")
            failed_templates = [result for result in template_results if not result.ok]
            if failed_templates:
                steps.append(f"Execution templates skipped ({len(failed_templates)})")
        if not cleaned_commands and report_data["runbook_relevant"] and matched_runbook_content:
            fallback_cmds = extract_fenced_commands(matched_runbook_content, limit=8)
            if fallback_cmds:
                cleaned_commands = self._clean_code_artifacts(fallback_cmds)
                steps.append(f"Deterministic runbook command fallback extracted ({len(cleaned_commands)})")
        evaluated = command_guardrail.classify_commands(cleaned_commands)
        dangerous = [item.command for item in evaluated if item.risk_level == RiskLevel.DESTRUCTIVE_BLOCKED]
        approval_count = sum(1 for item in evaluated if item.risk_level == RiskLevel.NEEDS_APPROVAL)
        report_data["fix_commands"] = cleaned_commands
        report_data["evaluated_commands"] = [item.model_dump() for item in evaluated]
        report_data["dangerous_commands"] = dangerous
        if dangerous:
            metrics_registry.record_dangerous_commands(len(dangerous))
            steps.append(f"Guardrail: заблокированы опасные команды ({len(dangerous)})")
        if approval_count:
            steps.append(f"Guardrail: команды требуют подтверждения ({approval_count})")
        report_data["remediation_steps"] = self._clean_code_artifacts(self.resolve_remediation_steps(report_data))
        report_data["agent_steps"] = steps
        return IncidentReport.model_validate(report_data)


report_builder = ReportBuilder()
resolve_severity = report_builder.resolve_severity
resolve_remediation_steps = report_builder.resolve_remediation_steps
finalize_report = report_builder.finalize
