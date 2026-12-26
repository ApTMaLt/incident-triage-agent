"""Declarative Service Registry and Infrastructure Topology Loader."""

import json
import logging
import os
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.core.config import settings
from src.core.config_schemas import ServicesConfig
from src.core.exceptions import IncidentTriageError

logger = logging.getLogger(__name__)


class ServiceRegistry:
    """Manages infrastructure service topology, target hosts, ports, and diagnostics."""

    def __init__(self, config_path: Path | None = None):
        self.config_path = config_path or settings.services_config_path
        self._services: dict[str, dict[str, Any]] = {}
        self._alias_map: dict[str, str] = {}
        self._fqcn_map: dict[str, str] = {}
        self._load_registry()

    def _load_registry(self) -> None:
        """Load and validate service definitions from JSON file and register aliases."""
        if not self.config_path.exists():
            return
        try:
            raw_data = json.loads(self.config_path.read_text(encoding="utf-8"))
            parsed = ServicesConfig.model_validate(raw_data)
            for name, defn in parsed.services.items():
                self._services[name] = defn.model_dump(exclude_none=True)
                self._alias_map[name.lower()] = name
                for alias in defn.aliases:
                    self._alias_map[alias.lower()] = name
                for prefix in defn.fqcn_prefixes:
                    self._fqcn_map[prefix.lower()] = name
        except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValidationError) as exc:
            logger.error("Failed to load service registry from %s: %s", self.config_path, exc)
            raise IncidentTriageError(
                message=f"Invalid service registry configuration at {self.config_path}",
                details={"path": str(self.config_path)},
            ) from exc

    @property
    def registered_aliases(self) -> dict[str, str]:
        return dict(self._alias_map)

    @property
    def registered_fqcn_mappings(self) -> dict[str, str]:
        return dict(self._fqcn_map)

    @property
    def registered_services(self) -> list[str]:
        return list(self._services.keys())

    def resolve_canonical_name(self, service_name: str) -> str | None:
        return self._alias_map.get(service_name.lower().strip())

    def get_service_entry(self, service_name: str) -> dict[str, Any] | None:
        canonical = self.resolve_canonical_name(service_name)
        return self._services.get(canonical) if canonical else None

    def get_service_host(self, service_name: str) -> str:
        entry = self.get_service_entry(service_name) or {}
        env_var = entry.get("env_host_var")
        if env_var:
            host_val = os.getenv(env_var)
            if host_val:
                return host_val.strip()
        return entry.get("default_host", settings.default_service_host)

    def get_service_ports(self, service_name: str) -> list[int]:
        entry = self.get_service_entry(service_name) or {}
        ports = list(entry.get("ports", []))
        env_var = entry.get("env_port_var")
        if env_var:
            port_val = os.getenv(env_var)
            if port_val:
                try:
                    override = int(port_val)
                    if override in ports:
                        ports.remove(override)
                    ports.insert(0, override)
                except ValueError:
                    pass
        return ports

    def get_service_diagnostics(self, service_name: str) -> dict[str, Any]:
        entry = self.get_service_entry(service_name) or {}
        return dict(entry.get("diagnostics", {}))


service_registry = ServiceRegistry()
