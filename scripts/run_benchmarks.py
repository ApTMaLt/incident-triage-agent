"""End-to-end benchmark script executing 5 canonical incident scenarios."""

import os
import sys
import time
import json
from pathlib import Path
from typing import List, Dict, Any

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 console output on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.agent.orchestrator import AgentOrchestrator
from src.schemas.incident import IncidentReport

TEST_CASES = [
    {
        "id": 1,
        "name": "PostgreSQL Connection Pool Exhaustion",
        "service": "postgresql",
        "log": "FATAL: remaining connection slots are reserved for non-replication superuser connections",
        "expected_source": "postgresql_pool_exhaustion.md",
    },
    {
        "id": 2,
        "name": "Kafka Consumer Group Rebalance Timeout",
        "service": "kafka",
        "log": "org.apache.kafka.clients.consumer.CommitFailedException: Commit cannot be completed since the group has already rebalanced and assigned the partitions to another member. This means that the time between subsequent calls to poll() was longer than the configured max.poll.interval.ms",
        "expected_source": "kafka_rebalance_timeout.md",
    },
    {
        "id": 3,
        "name": "JVM OutOfMemoryError Java Heap Space",
        "service": "jvm",
        "log": "java.lang.OutOfMemoryError: Java heap space\n    at java.util.Arrays.copyOf(Arrays.java:3210)\n    at java.util.ArrayList.grow(ArrayList.java:265)\n    at java.util.ArrayList.ensureExplicitCapacity(ArrayList.java:239)",
        "expected_source": "jvm_oom_heap_space.md",
    },
    {
        "id": 4,
        "name": "Nginx Upstream Connection Refused",
        "service": "nginx",
        "log": "2026/09/29 14:22:01 [error] 1024#1024: *4096 connect() failed (111: Connection refused) while connecting to upstream, client: 192.168.1.5, server: api.domain.com, request: \"GET /api/v1/orders HTTP/1.1\", upstream: \"http://127.0.0.1:8000/api/v1/orders\"",
        "expected_source": "nginx_502_bad_gateway.md",
    },
    {
        "id": 5,
        "name": "Docker Storage No Space Left On Device",
        "service": "docker",
        "log": "ERROR: failed to solve: write /var/lib/docker/overlay2/abc123def456/diff/tmp/layer.tar: no space left on device",
        "expected_source": "docker_disk_space_out.md",
    },
]


def run_all_benchmarks():
    """Execute all 5 incident scenarios, benchmark latency and accuracy."""
    print("=" * 80)
    print("🚀 SPRINT 6: SRE INCIDENT TRIAGE BENCHMARK SUITE")
    print("=" * 80)
    print("Model: qwen2.5-devops:7b (Ollama GPU)")
    print("Embedder: FastEmbed BGE on CPU")
    print("Vector DB: ChromaDB (10 runbooks indexed)")
    print("=" * 80)

    orchestrator = AgentOrchestrator(model_name="qwen2.5-devops:7b")
    results: List[Dict[str, Any]] = []

    for tc in TEST_CASES:
        print(f"\n[{tc['id']}/5] Running Scenario: {tc['name']}...")
        print(f"     Input Log: {tc['log'][:75]}...")

        start_time = time.perf_counter()
        try:
            report: IncidentReport = orchestrator.analyze_incident(
                raw_log=tc["log"],
                service=tc["service"],
            )
            elapsed = time.perf_counter() - start_time

            # Validate runbook match
            source_matched = bool(
                report.runbook_source and (
                    tc["expected_source"] in report.runbook_source or
                    report.runbook_source in tc["expected_source"]
                )
            )

            result_entry = {
                "id": tc["id"],
                "name": tc["name"],
                "service": report.service_name,
                "severity": report.severity,
                "error_signature": report.error_signature,
                "root_cause": report.root_cause[:80] + "...",
                "commands_count": len(report.fix_commands),
                "runbook_source": report.runbook_source,
                "matched_expected": source_matched,
                "latency_sec": round(elapsed, 2),
                "status": "PASS" if source_matched else "WARN",
                "sample_command": report.fix_commands[0] if report.fix_commands else "N/A",
            }
            results.append(result_entry)

            print(f"     ✅ Completed in {elapsed:.2f}s | Severity: {report.severity} | Runbook: {report.runbook_source}")
            print(f"     Commands ({len(report.fix_commands)}): {report.fix_commands[:2]}")

        except Exception as exc:
            elapsed = time.perf_counter() - start_time
            print(f"     ❌ Failed with error: {exc}")
            results.append({
                "id": tc["id"],
                "name": tc["name"],
                "status": "FAIL",
                "latency_sec": round(elapsed, 2),
                "error": str(exc),
            })

    # Summary table
    print("\n" + "=" * 80)
    print("📊 BENCHMARK SUMMARY TABLE")
    print("=" * 80)
    print(f"{'ID':<3} | {'Scenario':<32} | {'Severity':<8} | {'Runbook Matched':<28} | {'Latency':<8} | {'Status'}")
    print("-" * 95)
    for r in results:
        status_icon = "✅ PASS" if r.get("status") == "PASS" else "⚠️ WARN"
        print(f"{r['id']:<3} | {r['name'][:32]:<32} | {r.get('severity','N/A'):<8} | {str(r.get('runbook_source','N/A'))[:28]:<28} | {r['latency_sec']}s    | {status_icon}")

    avg_latency = sum(r["latency_sec"] for r in results) / len(results) if results else 0
    pass_count = sum(1 for r in results if r.get("status") == "PASS")
    print("=" * 80)
    print(f"Total Scenarios: {len(results)} | Passed: {pass_count}/{len(results)} | Avg Latency: {avg_latency:.2f}s")
    print("=" * 80)

    # Save Markdown artifact report
    report_md_path = PROJECT_ROOT / "data" / "benchmark_report.md"
    generate_markdown_report(results, avg_latency, report_md_path)
    print(f"[+] Saved detailed report to: {report_md_path}")


def generate_markdown_report(results: List[Dict[str, Any]], avg_latency: float, out_path: Path):
    """Generate Markdown report table and statistics."""
    md_content = [
        "# Отчет по результатам бенчмарка и тестирования сценариев инцидентов",
        "",
        f"- **Дата тестирования:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "- **Модель LLM:** `qwen2.5-devops:7b` (Ollama GPU инференс)",
        "- **Векторная модель:** `BAAI/bge-small-en-v1.5` / `BGE-M3` (FastEmbed CPU)",
        "- **Хранилище регламентов:** `ChromaDB PersistentClient`",
        f"- **Средняя задержка отклика (E2E):** `{avg_latency:.2f} сек`",
        "",
        "## Таблица результатов сквозного тестирования",
        "",
        "| ID | Сценарий сбоя | Сервис | Критичность | Найденный регламент (RAG) | Время | Статус |",
        "|---|---|---|---|---|---|---|",
    ]

    for r in results:
        status_emoji = "✅ PASS" if r.get("status") == "PASS" else "⚠️ WARN"
        md_content.append(
            f"| {r['id']} | **{r['name']}** | `{r.get('service','N/A')}` | `{r.get('severity','N/A')}` | `{r.get('runbook_source','N/A')}` | `{r['latency_sec']}s` | {status_emoji} |"
        )

    md_content.extend([
        "",
        "## Детализация сценариев и команд восстановления",
        "",
    ])

    for r in results:
        md_content.extend([
            f"### Сценарий {r['id']}: {r['name']}",
            f"- **Сервис:** `{r.get('service')}`",
            f"- **Сигнатура ошибки:** `{r.get('error_signature')}`",
            f"- **Root Cause:** {r.get('root_cause')}",
            f"- **Регламент:** `{r.get('runbook_source')}`",
            f"- **Пример исполняемой команды:** `{r.get('sample_command')}`",
            "",
        ])

    out_path.write_text("\n".join(md_content), encoding="utf-8")


if __name__ == "__main__":
    run_all_benchmarks()
