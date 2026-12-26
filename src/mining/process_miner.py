"""Lightweight Directly-Follows Graph (DFG) Process Miner and service topology analyzer."""

import csv
import json
import threading
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import networkx as nx

from src.core.config import settings
from src.core.config_schemas import ServicesConfig


class ProcessMiner:
    """Extracts upstream dependencies and historical recovery paths using networkx.DiGraph."""

    def __init__(
        self,
        event_logs_path: str | Path | None = None,
        services_config_path: str | Path | None = None,
        min_edge_count: int = 1,
    ) -> None:
        self._event_logs_path = Path(event_logs_path) if event_logs_path is not None else None
        self._services_config_path = Path(services_config_path) if services_config_path is not None else None
        self._min_edge_count = max(1, min_edge_count)
        self._cache_lock = threading.Lock()
        self._graph_cache_key: tuple[Path, int] | None = None
        self._graph_cache: nx.DiGraph | None = None
        self._cases_cache_key: tuple[Path, int] | None = None
        self._cases_cache: dict[str, list[dict[str, str]]] | None = None

    def _effective_logs_path(self) -> Path:
        return self._event_logs_path if self._event_logs_path is not None else Path(settings.event_logs_path)

    def _effective_services_path(self) -> Path:
        return (
            self._services_config_path
            if self._services_config_path is not None
            else Path(settings.services_config_path)
        )

    def build_topology_graph(self) -> nx.DiGraph:
        """Build directed service dependency graph (service -> dependency) cached by st_mtime_ns."""
        config_path = self._effective_services_path()
        if not config_path.exists():
            return nx.DiGraph()
        cache_key = (config_path, config_path.stat().st_mtime_ns)
        with self._cache_lock:
            if self._graph_cache is not None and self._graph_cache_key == cache_key:
                return self._graph_cache

        graph = nx.DiGraph()
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        validated = ServicesConfig.model_validate(raw)
        for service_key, entry in validated.services.items():
            graph.add_node(service_key)
            for dependency in entry.depends_on:
                graph.add_edge(service_key, dependency)
        with self._cache_lock:
            self._graph_cache_key = cache_key
            self._graph_cache = graph
        return graph

    def get_upstream_dependencies(self, service_name: str) -> list[str]:
        """Return upstream dependencies of service_name in deterministic BFS order."""
        target = service_name.strip().lower()
        graph = self.build_topology_graph()
        if target not in graph:
            return []
        visited: set[str] = {target}
        ordered: list[str] = []
        queue: deque[str] = deque([target])
        while queue:
            current = queue.popleft()
            for neighbor in sorted(graph.successors(current)):
                if neighbor not in visited:
                    visited.add(neighbor)
                    ordered.append(neighbor)
                    queue.append(neighbor)
        return ordered

    def _load_cases(self) -> dict[str, list[dict[str, str]]]:
        logs_path = self._effective_logs_path()
        if not logs_path.exists():
            return {}
        cache_key = (logs_path, logs_path.stat().st_mtime_ns)
        with self._cache_lock:
            if self._cases_cache is not None and self._cases_cache_key == cache_key:
                return self._cases_cache

        cases: dict[str, list[dict[str, str]]] = defaultdict(list)
        with logs_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                case_id = (row.get("case_id") or "").strip()
                if not case_id:
                    continue
                cases[case_id].append(
                    {
                        "timestamp": (row.get("timestamp") or "").strip(),
                        "service": (row.get("service") or "").strip().lower(),
                        "activity": (row.get("activity") or "").strip(),
                        "actor": (row.get("actor") or "").strip(),
                    }
                )
        for events in cases.values():
            events.sort(key=lambda item: item["timestamp"])
        loaded = dict(cases)
        with self._cache_lock:
            self._cases_cache_key = cache_key
            self._cases_cache = loaded
        return loaded

    def discover(self, service_name: str, error_symptom: str = "") -> dict[str, Any]:
        """Build filtered DFG summary for cascading failures and historical recovery steps."""
        target = service_name.strip().lower()
        symptom_tokens = {token for token in error_symptom.lower().split() if len(token) >= 3}
        upstream = self.get_upstream_dependencies(target)
        related_services = {target, *upstream}
        cases = self._load_cases()

        relevant_cases: list[list[dict[str, str]]] = []
        for events in cases.values():
            case_services = {event["service"] for event in events}
            if target in case_services or (case_services & related_services):
                if symptom_tokens and target not in case_services:
                    combined = " ".join(event["activity"].lower() for event in events)
                    if not any(token in combined for token in symptom_tokens):
                        continue
                relevant_cases.append(events)

        dfg = nx.DiGraph()
        edge_counts: Counter[tuple[str, str]] = Counter()
        predecessor_counts: Counter[str] = Counter()
        cmd_counts: Counter[str] = Counter()

        for events in relevant_cases:
            labels = [f"{event['service']}: {event['activity']}" for event in events]
            for idx in range(len(labels) - 1):
                edge_counts[(labels[idx], labels[idx + 1])] += 1

            for event in events:
                if event["activity"].startswith("[CMD]"):
                    cmd_counts[event["activity"].removeprefix("[CMD]").strip()] += 1
                elif event["service"] in upstream and event["service"] != target:
                    predecessor_counts[f"{event['service']}: {event['activity']}"] += 1

        for (src, dst), count in edge_counts.items():
            if count >= self._min_edge_count:
                dfg.add_edge(src, dst, weight=count)

        root_cause_paths = [label for label, _ in predecessor_counts.most_common(3)]
        happy_path_commands = [cmd for cmd, _ in cmd_counts.most_common(4)]

        summary_parts: list[str] = []
        if upstream:
            summary_parts.append(f"Upstream dependencies ({target}): {' -> '.join(upstream)}")
        if root_cause_paths:
            summary_parts.append(f"Frequent predecessor events: {'; '.join(root_cause_paths)}")
        if happy_path_commands:
            summary_parts.append(f"Historical recovery commands: {' | '.join(happy_path_commands)}")
        if not summary_parts:
            summary_parts.append(f"No historical process traces found for service '{target}'.")

        return {
            "service": target,
            "cases_analyzed": len(relevant_cases),
            "dfg_edges": dfg.number_of_edges(),
            "upstream_dependencies": upstream,
            "root_cause_paths": root_cause_paths,
            "happy_path_commands": happy_path_commands,
            "summary": "\n".join(summary_parts),
        }


process_miner = ProcessMiner()
