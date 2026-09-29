"""Agent Orchestrator implementing ReAct tool-calling loop with Ollama and ChromaDB RAG."""

import json
import logging
import re
from typing import Dict, Any, List, Optional
import ollama

from src.schemas.incident import IncidentReport, SeverityLevel
from src.agent.tools import (
    search_knowledge_base,
    parse_log_stacktrace,
    check_service_health,
)

logger = logging.getLogger(__name__)


class AgentOrchestrator:
    """Orchestrates incident triage reasoning and tool execution loop."""

    SYSTEM_PROMPT = (
        "Ты — ведущий SRE/DevOps инженер. Проанализируй входной лог сбоя или стэктрейс. "
        "Если ошибка известна или требует сверки с документацией, ВСЕГДА используй инструмент search_knowledge_base. "
        "Не придумывай команды восстановления, если они есть в базе знаний. "
        "При необходимости используй parse_log_stacktrace для очистки лога и check_service_health для статуса сервиса. "
        "В итоговом ответе сформулируй отчет строго по заданной схеме с точными командами восстановления."
    )

    TOOL_DEFINITIONS = [
        {
            "type": "function",
            "function": {
                "name": "search_knowledge_base",
                "description": (
                    "Поиск в базе знаний проверенных регламентов (runbooks) для устранения инцидента, "
                    "содержащих симптомы, первопричину (Root Cause) и точные bash/SQL команды (Remediation)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Ключевые слова ошибки, стэктрейс или имя сервиса для семантического поиска регламента",
                        },
                        "n_results": {
                            "type": "integer",
                            "description": "Количество возвращаемых документов (по умолчанию 2)",
                        },
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "parse_log_stacktrace",
                "description": (
                    "Очищает сырой лог от временных меток и шума, извлекая имя класса исключения (Exception) "
                    "и корневую причину (Caused by / signature)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "raw_log": {
                            "type": "string",
                            "description": "Сырой текст лога или трейс ошибки",
                        },
                    },
                    "required": ["raw_log"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "check_service_health",
                "description": "Проверяет сетевую доступность, открытые порты и метрики сбоя целевого сервиса.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service_name": {
                            "type": "string",
                            "description": "Имя целевого сервиса (например: postgresql, kafka, nginx, redis, docker)",
                        },
                    },
                    "required": ["service_name"],
                },
            },
        },
    ]

    def __init__(
        self,
        model_name: str = "qwen2.5-devops:7b",
        ollama_host: str = "http://localhost:11434",
    ):
        self.model_name = model_name
        self.ollama_client = ollama.Client(host=ollama_host)
        self.tool_map = {
            "search_knowledge_base": search_knowledge_base,
            "parse_log_stacktrace": parse_log_stacktrace,
            "check_service_health": check_service_health,
        }

    def _execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a local python tool function safely."""
        handler = self.tool_map.get(tool_name)
        if not handler:
            return {"error": f"Tool '{tool_name}' is not recognized"}
        try:
            return handler(**arguments)
        except Exception as exc:
            return {"error": f"Execution of '{tool_name}' failed: {str(exc)}"}

    def analyze_incident(
        self,
        raw_log: str,
        service: Optional[str] = None,
        max_turns: int = 5,
    ) -> IncidentReport:
        """Run full ReAct orchestration loop: tool calls -> execution -> structured JSON IncidentReport."""
        user_message_content = f"Входной лог инцидента:\n```\n{raw_log}\n```"
        if service:
            user_message_content += f"\nЦелевой сервис: {service}"

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": user_message_content},
        ]

        matched_runbook_source: Optional[str] = None
        turn_count = 0

        # Step 1: Tool execution cycle
        while turn_count < max_turns:
            turn_count += 1
            response = self.ollama_client.chat(
                model=self.model_name,
                messages=messages,
                tools=self.TOOL_DEFINITIONS,
            )

            assistant_msg = response["message"]
            messages.append(assistant_msg)

            tool_calls = assistant_msg.get("tool_calls")
            if not tool_calls:
                # Model finished calling tools
                break

            for tool_call in tool_calls:
                func_name = tool_call["function"]["name"]
                raw_args = tool_call["function"].get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        args = {"query": raw_args}
                else:
                    args = raw_args

                tool_result = self._execute_tool(func_name, args)

                # Track if a runbook was found
                if func_name == "search_knowledge_base" and tool_result.get("matches"):
                    top_match = tool_result["matches"][0]
                    matched_runbook_source = top_match.get("source_file") or top_match.get("title")

                messages.append({
                    "role": "tool",
                    "name": func_name,
                    "content": json.dumps(tool_result, ensure_ascii=False),
                })

        # Step 2: Final report generation constrained by IncidentReport schema
        schema = IncidentReport.model_json_schema()
        messages.append({
            "role": "user",
            "content": (
                "Сформируй итоговый отчет IncidentReport на основе проведенного анализа и базы знаний. "
                "Ответ должен быть валидным JSON строго по указанной схеме. "
                "Обязательно включи точные команды восстановления (fix_commands) и шаги (remediation_steps)."
            ),
        })

        final_response = self.ollama_client.chat(
            model=self.model_name,
            messages=messages,
            format=schema,
        )

        content = final_response["message"]["content"]

        try:
            report_data = json.loads(content)
            # Ensure severity is valid enum
            if "severity" in report_data:
                sev = str(report_data["severity"]).upper()
                if "CRIT" in sev:
                    report_data["severity"] = SeverityLevel.CRITICAL.value
                elif "HIGH" in sev:
                    report_data["severity"] = SeverityLevel.HIGH.value
                elif "MED" in sev:
                    report_data["severity"] = SeverityLevel.MEDIUM.value
                elif "LOW" in sev:
                    report_data["severity"] = SeverityLevel.LOW.value
                else:
                    report_data["severity"] = SeverityLevel.HIGH.value

            # If model didn't set runbook_source but we found one during tool execution, set it
            if not report_data.get("runbook_source") and matched_runbook_source:
                report_data["runbook_source"] = matched_runbook_source

            # Ensure remediation_steps is populated if empty
            if not report_data.get("remediation_steps"):
                if report_data.get("fix_commands"):
                    report_data["remediation_steps"] = [
                        f"Шаг {idx+1}: Выполнить команду диагностики/исправления: {cmd}"
                        for idx, cmd in enumerate(report_data["fix_commands"][:4])
                    ]
                else:
                    report_data["remediation_steps"] = [
                        "1. Проверить журналы сервиса и ресурсы хоста",
                        "2. Применить регламент из базы знаний",
                    ]

            report = IncidentReport.model_validate(report_data)
            return report

        except Exception as exc:
            logger.warning(f"Error parsing structured response, applying fallback: {exc}")
            # Robust fallback extraction
            return self._fallback_report_builder(raw_log, service, matched_runbook_source)

    def _fallback_report_builder(
        self,
        raw_log: str,
        service: Optional[str],
        runbook_source: Optional[str],
    ) -> IncidentReport:
        """Fallback builder if model JSON parsing encounters syntax discrepancies."""
        parsed_log = parse_log_stacktrace(raw_log)
        kb_result = search_knowledge_base(raw_log, n_results=1)

        source = runbook_source
        remediation_steps = ["Inspect application and server error logs", "Verify service resource utilization"]
        fix_commands = ["systemctl status"]

        if kb_result.get("matches"):
            match = kb_result["matches"][0]
            source = source or match.get("source_file")
            content = match.get("runbook_content", "")
            # Extract code blocks from runbook
            code_blocks = re.findall(r"```(?:bash|sql|properties|json)?\n(.*?)```", content, re.DOTALL)
            if code_blocks:
                extracted_cmds = []
                for block in code_blocks:
                    for line in block.strip().split("\n"):
                        clean_l = line.strip()
                        if clean_l and not clean_l.startswith("#") and not clean_l.startswith("--"):
                            extracted_cmds.append(clean_l)
                if extracted_cmds:
                    fix_commands = extracted_cmds[:5]

        detected_service = service or "infrastructure-service"
        for candidate in ["postgresql", "kafka", "jvm", "nginx", "docker", "redis", "rabbitmq"]:
            if candidate in raw_log.lower():
                detected_service = candidate
                break

        return IncidentReport(
            service_name=detected_service,
            error_signature=parsed_log.get("detected_exception", "IncidentError"),
            root_cause=parsed_log.get("root_cause_summary", "Operational error encountered"),
            severity=SeverityLevel.HIGH.value,
            remediation_steps=remediation_steps,
            fix_commands=fix_commands,
            runbook_source=source,
        )
