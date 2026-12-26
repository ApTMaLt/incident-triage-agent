"""Process Mining and dependency topology tool for the SRE agent."""

from typing import Any

from src.mining.process_miner import process_miner


def discover_process_trace(service_name: str, error_symptom: str = "") -> dict[str, Any]:
    """Return upstream dependencies and historical DFG recovery paths for a service."""
    return process_miner.discover(service_name=service_name, error_symptom=error_symptom)
