"""Service detection heuristics driven by declarative ServiceRegistry."""

from src.core.service_registry import ServiceRegistry, service_registry


class ServiceDetector:
    """Identifies the target infrastructure service from raw logs and hints."""

    def __init__(self, registry: ServiceRegistry | None = None):
        self.registry = registry or service_registry

    def detect(self, raw_log: str, explicit_service: str | None = None) -> str | None:
        """Detect the target infrastructure service from log context."""
        if explicit_service and explicit_service.strip():
            canonical = self.registry.resolve_canonical_name(explicit_service)
            return canonical or explicit_service.strip().lower()

        log_lower = raw_log.lower()

        for package_prefix, target_svc in self.registry.registered_fqcn_mappings.items():
            if package_prefix in log_lower:
                return target_svc

        for alias, canonical in self.registry.registered_aliases.items():
            if alias in log_lower:
                return canonical

        return None


service_detector = ServiceDetector()
detect_target_service = service_detector.detect
