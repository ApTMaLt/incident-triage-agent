"""HTML-safe formatter for rendering incident reports and alerts in Telegram."""

import html
import re

from src.schemas.incident import IncidentReport, RiskLevel


class ReportFormatter:
    """Renders structured IncidentReport objects into escaped Telegram HTML."""

    SEVERITY_EMOJIS: dict[str, str] = {
        "CRITICAL": "🔴 КРИТИЧЕСКИЙ (CRITICAL)",
        "HIGH": "🟠 ВЫСОКИЙ (HIGH)",
        "MEDIUM": "🟡 СРЕДНИЙ (MEDIUM)",
        "LOW": "🟢 НИЗКИЙ (LOW)",
    }

    RISK_BADGES: dict[RiskLevel, str] = {
        RiskLevel.SAFE_READONLY: "🟢 SAFE",
        RiskLevel.NEEDS_APPROVAL: "🟡 APPROVAL",
        RiskLevel.DESTRUCTIVE_BLOCKED: "🔴 BLOCKED",
    }

    def format(self, report: IncidentReport) -> str:
        """Format IncidentReport schema into safe Telegram HTML (immune to snake_case/markdown errors)."""
        sev_text = html.escape(self.SEVERITY_EMOJIS.get(report.severity.upper(), f"⚠️ {report.severity}"))
        service_name = html.escape(report.service_name)
        signature = html.escape(report.error_signature)
        root_cause = html.escape(report.root_cause)

        lines = [
            "🚨 <b>ОТЧЕТ ОБ ИНЦИДЕНТЕ SRE / DEVOPS</b>",
            "━━━━━━━━━━━━━━━━━━━━━━",
            f"🏷️ <b>Сервис:</b> <code>{service_name}</code>",
        ]

        if getattr(report, "service_health", None):
            lines.append(f"🔌 <b>Сетевой сокет:</b> <code>{html.escape(str(report.service_health))}</code>")

        if report.execution_route:
            if report.execution_route.value == "FAST_JEV":
                route_badge = f"⚡ FAST_JEV ({report.processing_time_sec:.2f}s, conf={report.jev_confidence:.2f})"
            elif report.execution_route.value == "FAST_ASSIST":
                route_badge = (
                    f"🟡 FAST_ASSIST — предварительная SAFE_READONLY диагностика "
                    f"({report.processing_time_sec:.2f}s, conf={report.jev_confidence:.2f}; "
                    f"при необходимости запустите глубокий разбор LLM)"
                )
            else:
                route_badge = f"🧠 {report.execution_route.value} ({report.processing_time_sec:.1f}s)"
            lines.append(f"🚦 <b>Маршрут:</b> <code>{html.escape(route_badge)}</code>")

        lines.extend(
            [
                f"⚡ <b>Критичность:</b> {sev_text}",
                f"🔍 <b>Сигнатура:</b> <code>{signature}</code>",
                "",
                "💡 <b>Корневая причина (Root Cause):</b>",
                root_cause,
                "",
            ]
        )

        if report.runbook_source:
            lines.append(f"📖 <b>Источник регламента:</b> <code>{html.escape(report.runbook_source)}</code>\n")

        if report.remediation_steps:
            lines.append("🛠️ <b>План восстановления:</b>")
            for step_index, step in enumerate(report.remediation_steps, 1):
                clean_step = re.sub(r"^\d+[\.\)]\s*", "", step.strip())
                lines.append(f"<b>{step_index}.</b> {html.escape(clean_step)}")
            lines.append("")

        if report.process_mining_insight:
            lines.append(f"🕸️ <b>Process Mining (DFG / зависимости):</b>\n<code>{html.escape(report.process_mining_insight)}</code>\n")

        if report.agent_steps:
            lines.append("🧠 <b>Шаги и инструменты агента (ReAct):</b>")
            lines.extend(f"• <code>{html.escape(step)}</code>" for step in report.agent_steps)
            lines.append("")

        if report.evaluated_commands:
            lines.append("🛡️ <b>Оценка безопасности команд (Safety Net):</b>")
            for item in report.evaluated_commands:
                badge = self.RISK_BADGES.get(item.risk_level, item.risk_level.value)
                lines.append(f"• {badge}: <code>{html.escape(item.command)}</code>")
            lines.append("")
        elif report.dangerous_commands:
            lines.append("⚠️ <b>ВНИМАНИЕ: Обнаружены потенциально опасные команды! Проверьте перед запуском:</b>")
            lines.extend(f"• <code>{html.escape(cmd)}</code>" for cmd in report.dangerous_commands)
            lines.append("")

        if report.fix_commands:
            escaped_cmds = "\n".join(html.escape(cmd) for cmd in report.fix_commands)
            lines.append("💻 <b>Команды для выполнения в терминале:</b>")
            lines.append(f"<pre><code>{escaped_cmds}</code></pre>")

        lines.append("━━━━━━━━━━━━━━━━━━━━━━")
        lines.append("🤖 <i>Сгенерировано локальным агентом AIOps (Qwen 2.5 + ChromaDB)</i>")

        return "\n".join(lines)


report_formatter = ReportFormatter()
format_incident_report = report_formatter.format
