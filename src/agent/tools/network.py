"""Network socket and service health diagnostics tool driven by declarative service registry."""

import socket
from typing import Any

from src.core.config import settings
from src.core.enums import ServiceStatus
from src.core.service_registry import ServiceRegistry, service_registry


class NetworkDiagnostics:
    """Performs deterministic TCP socket handshakes using ServiceRegistry topology."""

    def __init__(self, registry: ServiceRegistry | None = None, timeout: float | None = None):
        self.registry = registry or service_registry
        self.timeout = timeout if timeout is not None else settings.socket_timeout

    def check_health(self, service_name: str) -> dict[str, Any]:
        """Check health, availability, and port connectivity of a given target service."""
        svc = service_name.lower().strip()
        target_host = self.registry.get_service_host(svc)
        ports_to_check = self.registry.get_service_ports(svc)

        for target_port in ports_to_check:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.settimeout(self.timeout)
                    if sock.connect_ex((target_host, target_port)) == 0:
                        return {
                            "service_name": service_name,
                            "status": ServiceStatus.HEALTHY.value,
                            "host": target_host,
                            "port": target_port,
                            "socket_state": "OPEN (Connected)",
                            "message": (
                                f"TCP port {target_port} on {target_host} is actively accepting "
                                "connections (verified via live socket handshake)"
                            ),
                        }
            except OSError:
                continue

        target_port_display = ports_to_check[0] if ports_to_check else "N/A"
        socket_note = f"TCP port {target_port_display} on {target_host} connection refused (dead socket / no listener)."

        diag = self.registry.get_service_diagnostics(svc)
        if diag:
            diag_copy = dict(diag)
            diag_status = diag_copy.pop("status", ServiceStatus.DEGRADED.value)
            diag_msg = diag_copy.pop("message", "")
            return {
                "service_name": service_name,
                "status": diag_status,
                "socket_state": f"CLOSED (Port {target_port_display} unreachable)",
                "socket_error": "ConnectionRefused",
                **diag_copy,
                "message": f"{socket_note} {diag_msg}".strip(),
            }

        return {
            "service_name": service_name,
            "status": ServiceStatus.UNKNOWN.value,
            "socket_state": f"CLOSED (Port {target_port_display} unreachable)",
            "message": f"{socket_note} Service may be down or running on remote host.",
        }


network_diagnostics = NetworkDiagnostics()
check_service_health = network_diagnostics.check_health
