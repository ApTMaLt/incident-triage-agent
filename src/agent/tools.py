"""Agent tools for incident triage (knowledge retrieval, log parsing, service health check)."""

import re
import socket
import urllib.request
from typing import Dict, Any, Optional
from pathlib import Path

from src.rag.vector_store import VectorStoreManager

# Lazy-loaded vector store instance
_vector_store: Optional[VectorStoreManager] = None


def get_vector_store() -> VectorStoreManager:
    """Return or initialize global VectorStoreManager singleton."""
    global _vector_store
    if _vector_store is None:
        db_path = str(Path(__file__).resolve().parent.parent.parent / "data" / "chroma_db")
        _vector_store = VectorStoreManager(db_path=db_path)
    return _vector_store


def search_knowledge_base(query: str, n_results: int = 2) -> Dict[str, Any]:
    """Search ChromaDB runbooks for troubleshooting instructions and remediation commands.

    Args:
        query: Search keywords, error string, or incident symptom.
        n_results: Maximum number of relevant runbooks to return.

    Returns:
        Dictionary containing matched runbooks, source filenames, and remediation procedures.
    """
    try:
        store = get_vector_store()
        results = store.search(query=query, n_results=n_results)

        if not results:
            return {
                "status": "not_found",
                "message": f"No matching runbooks found in knowledge base for query: '{query}'",
                "matches": [],
            }

        matches = []
        for item in results:
            matches.append({
                "source_file": item["metadata"].get("source_file"),
                "title": item["metadata"].get("title"),
                "error_type": item["metadata"].get("error_type"),
                "relevance_distance": round(item["distance"], 4),
                "runbook_content": item["document"],
            })

        return {
            "status": "found",
            "total_matches": len(matches),
            "matches": matches,
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Failed to query knowledge base: {str(e)}",
            "matches": [],
        }


def parse_log_stacktrace(raw_log: str) -> Dict[str, Any]:
    """Clean raw log, strip boilerplate timestamps/thread ids, and extract exception class and root cause.

    Args:
        raw_log: Raw multiline application or system log text.

    Returns:
        Structured breakdown containing error class, root cause message, and cleaned stacktrace.
    """
    cleaned_log = raw_log.strip()

    # 1. Detect common Java/Python/Go exception patterns
    exception_class = "UnknownError"
    root_cause = ""

    # Look for "Caused by: <ExceptionClass>: <Message>"
    caused_by_match = re.search(
        r"Caused by:\s+([a-zA-Z0-9_.]+(?:Exception|Error|Throwable)):\s*(.*)",
        cleaned_log,
    )
    if caused_by_match:
        exception_class = caused_by_match.group(1).split(".")[-1]
        root_cause = caused_by_match.group(2).strip()
    else:
        # Look for general Java/Python Exception class: "java.lang.OutOfMemoryError: Java heap space"
        exc_match = re.search(
            r"([a-zA-Z0-9_.]+(?:Exception|Error|Fatal|Failure|Fault)):\s*(.*)",
            cleaned_log,
        )
        if exc_match:
            full_class = exc_match.group(1)
            exception_class = full_class.split(".")[-1]
            root_cause = exc_match.group(2).strip()
        else:
            # Look for Nginx / Docker / PostgreSQL error signatures
            if "Connection refused" in cleaned_log:
                exception_class = "ConnectionRefusedError"
                root_cause = "Connection refused while connecting to upstream"
            elif "no space left on device" in cleaned_log.lower():
                exception_class = "DiskSpaceExhaustedError"
                root_cause = "No space left on device"
            elif "remaining connection slots are reserved" in cleaned_log:
                exception_class = "PostgresPoolExhausted"
                root_cause = "Remaining connection slots are reserved for non-replication superusers"
            elif "OOM" in cleaned_log or "out of memory" in cleaned_log.lower():
                exception_class = "OutOfMemoryError"
                root_cause = "Process or container ran out of memory"
            elif "deadlock" in cleaned_log.lower():
                exception_class = "DatabaseDeadlockError"
                root_cause = "Deadlock found when trying to get lock"
            else:
                first_line = cleaned_log.split("\n")[0]
                root_cause = first_line[:120]

    # Clean boilerplate timestamps and thread info: e.g. "2026-09-29 14:00:01.123 [main] ERROR ..."
    stripped_lines = []
    for line in cleaned_log.split("\n")[:30]:  # Limit to first 30 lines
        line_clean = re.sub(
            r"^\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[+-]\d{2}:?\d{2}|Z)?\s*",
            "",
            line,
        )
        line_clean = re.sub(r"^\[.*?\]\s*", "", line_clean)
        line_clean = re.sub(r"^(?:INFO|WARN|WARNING|ERROR|FATAL|DEBUG|CRITICAL):\s*", "", line_clean)
        if line_clean.strip():
            stripped_lines.append(line_clean.strip())

    cleaned_summary = "\n".join(stripped_lines[:15])

    return {
        "detected_exception": exception_class,
        "root_cause_summary": root_cause,
        "clean_stacktrace": cleaned_summary,
        "raw_length": len(raw_log),
    }


def check_service_health(service_name: str) -> Dict[str, Any]:
    """Check health, availability, and port connectivity of a given target service or infrastructure component.

    Args:
        service_name: Name of target service (e.g., 'postgresql', 'kafka', 'nginx', 'redis', 'docker', 'elasticsearch').

    Returns:
        Structured health report with operational status, latency, and diagnostics.
    """
    svc = service_name.lower().strip()

    # Known standard local ports for quick ping check
    port_mapping = {
        "postgresql": 5432,
        "postgres": 5432,
        "kafka": 9092,
        "nginx": 80,
        "redis": 6379,
        "elasticsearch": 9200,
        "ollama": 11434,
        "fastapi": 8000,
    }

    target_port = port_mapping.get(svc)

    if target_port:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(0.5)
                result = s.connect_ex(("127.0.0.1", target_port))
                if result == 0:
                    return {
                        "service_name": service_name,
                        "status": "HEALTHY",
                        "port": target_port,
                        "message": f"TCP port {target_port} is actively accepting connections",
                    }
        except Exception:
            pass

    # High-fidelity mock/simulated diagnostics for common incident services
    incident_diagnostics = {
        "postgresql": {
            "status": "DEGRADED",
            "active_connections": 298,
            "max_connections": 300,
            "pool_utilization": "99.3%",
            "message": "Near connection starvation: only superuser slots remaining",
        },
        "kafka": {
            "status": "DEGRADED",
            "consumer_group_state": "PreparingRebalance",
            "unassigned_partitions": 4,
            "message": "Group coordinator rebalancing due to slow consumer heartbeat",
        },
        "nginx": {
            "status": "DEGRADED",
            "upstream_status": "502 Bad Gateway",
            "upstream_target": "127.0.0.1:8000",
            "message": "Upstream backend connection refused (no listener on target port)",
        },
        "docker": {
            "status": "DEGRADED",
            "storage_pool": "/var/lib/docker",
            "disk_used_percent": 100.0,
            "message": "Filesystem full: write overlay2 failed with ENOSPC",
        },
        "redis": {
            "status": "DEGRADED",
            "used_memory_human": "2.05G",
            "maxmemory_human": "2.00G",
            "maxmemory_policy": "noeviction",
            "message": "Maxmemory limit exceeded, writes rejected with OOM",
        },
    }

    for key, diag in incident_diagnostics.items():
        if key in svc:
            return {
                "service_name": service_name,
                **diag,
            }

    return {
        "service_name": service_name,
        "status": "UNKNOWN",
        "message": f"No active listener on port {target_port or 'N/A'}. Service may be down or running on remote host.",
    }
