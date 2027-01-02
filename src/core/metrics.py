"""Thread-safe, dependency-free Prometheus metrics registry (exposition format 0.0.4)."""

import threading
from collections import defaultdict

_DURATION_BUCKETS: tuple[float, ...] = (0.5, 2.0, 10.0, 30.0, 60.0, 120.0)


class MetricsRegistry:
    """In-memory thread-safe counters and duration histograms exported in Prometheus format."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._http_requests: dict[tuple[str, str, str], int] = defaultdict(int)
        self._inference_errors: dict[str, int] = defaultdict(int)
        self._inference_duration_sum: float = 0.0
        self._inference_duration_count: int = 0
        self._route_duration_sum: dict[str, float] = defaultdict(float)
        self._route_duration_count: dict[str, int] = defaultdict(int)
        self._route_duration_buckets: dict[tuple[str, float], int] = defaultdict(int)
        self._runbook_abstentions: int = 0
        self._dangerous_commands_flagged: int = 0
        self._alertmanager_alerts: dict[str, int] = defaultdict(int)
        self._fingerprint_statuses: dict[str, int] = defaultdict(int)
        self._probe_statuses: dict[str, int] = defaultdict(int)

    def record_http_request(self, method: str, path: str, status_code: int) -> None:
        """Increment HTTP request counter for method/path/status."""
        key = (method.upper(), path, str(status_code))
        with self._lock:
            self._http_requests[key] += 1

    def record_inference_error(self, kind: str) -> None:
        """Increment inference error counter (e.g. busy_429, unavailable_503)."""
        with self._lock:
            self._inference_errors[kind] += 1

    def record_inference_duration(self, duration_seconds: float, route: str = "UNKNOWN") -> None:
        """Accumulate triage duration totals and per-route histogram buckets."""
        safe_duration = max(0.0, duration_seconds)
        route_label = route.strip() or "UNKNOWN"
        with self._lock:
            self._inference_duration_sum += safe_duration
            self._inference_duration_count += 1
            self._route_duration_sum[route_label] += safe_duration
            self._route_duration_count[route_label] += 1
            for bound in _DURATION_BUCKETS:
                if safe_duration <= bound:
                    self._route_duration_buckets[(route_label, bound)] += 1

    def record_runbook_abstention(self) -> None:
        """Increment counter when LLM rejects candidate runbook as irrelevant."""
        with self._lock:
            self._runbook_abstentions += 1

    def record_dangerous_commands(self, count: int) -> None:
        """Add number of dangerous commands flagged by CommandRiskGuardrail."""
        if count <= 0:
            return
        with self._lock:
            self._dangerous_commands_flagged += count

    def record_alertmanager_alert(self, outcome: str) -> None:
        """Increment Alertmanager alert counter by outcome."""
        with self._lock:
            self._alertmanager_alerts[outcome] += 1

    def record_fingerprint_status(self, status: str) -> None:
        """Increment structural fingerprint gate counter by status."""
        label = str(status or "unknown").strip().lower() or "unknown"
        with self._lock:
            self._fingerprint_statuses[label] += 1

    def record_probe_status(self, status: str) -> None:
        """Increment verification probe gate counter by status."""
        label = str(status or "unknown").strip().lower() or "unknown"
        with self._lock:
            self._probe_statuses[label] += 1

    def reset(self) -> None:
        """Reset all counters (useful for deterministic unit tests)."""
        with self._lock:
            self._http_requests.clear()
            self._inference_errors.clear()
            self._inference_duration_sum = 0.0
            self._inference_duration_count = 0
            self._route_duration_sum.clear()
            self._route_duration_count.clear()
            self._route_duration_buckets.clear()
            self._runbook_abstentions = 0
            self._dangerous_commands_flagged = 0
            self._alertmanager_alerts.clear()
            self._fingerprint_statuses.clear()
            self._probe_statuses.clear()

    @staticmethod
    def _escape_label(value: str) -> str:
        """Escape label values according to Prometheus text exposition format."""
        return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")

    def render_prometheus(self) -> str:
        """Render all recorded metrics in Prometheus text exposition format 0.0.4."""
        with self._lock:
            http_snapshot = sorted(self._http_requests.items())
            error_snapshot = sorted(self._inference_errors.items())
            duration_sum = self._inference_duration_sum
            duration_count = self._inference_duration_count
            route_sums = dict(self._route_duration_sum)
            route_counts = dict(self._route_duration_count)
            route_buckets = dict(self._route_duration_buckets)
            abstentions = self._runbook_abstentions
            dangerous = self._dangerous_commands_flagged
            alerts_snapshot = sorted(self._alertmanager_alerts.items())
            fingerprint_snapshot = sorted(self._fingerprint_statuses.items())
            probe_snapshot = sorted(self._probe_statuses.items())

        lines: list[str] = [
            "# HELP http_requests_total Total number of HTTP requests handled by the API.",
            "# TYPE http_requests_total counter",
        ]
        for (method, path, status_code), count in http_snapshot:
            escaped_path = self._escape_label(path)
            lines.append(
                f'http_requests_total{{method="{method}",path="{escaped_path}",status="{status_code}"}} {count}'
            )

        lines.extend(
            [
                "# HELP inference_errors_total Total number of LLM inference errors by kind.",
                "# TYPE inference_errors_total counter",
            ]
        )
        for kind, count in error_snapshot:
            lines.append(f'inference_errors_total{{kind="{self._escape_label(kind)}"}} {count}')

        lines.extend(
            [
                "# HELP inference_duration_seconds Total duration and count of incident triage inferences.",
                "# TYPE inference_duration_seconds summary",
                f"inference_duration_seconds_sum {duration_sum:.6f}",
                f"inference_duration_seconds_count {duration_count}",
                "# HELP inference_duration_by_route_seconds Triage duration histogram by execution route.",
                "# TYPE inference_duration_by_route_seconds histogram",
            ]
        )
        for route_name in sorted(route_counts):
            escaped_route = self._escape_label(route_name)
            for bound in _DURATION_BUCKETS:
                bucket_count = route_buckets.get((route_name, bound), 0)
                lines.append(
                    f'inference_duration_by_route_seconds_bucket{{route="{escaped_route}",le="{bound}"}} {bucket_count}'
                )
            lines.append(
                f'inference_duration_by_route_seconds_bucket{{route="{escaped_route}",le="+Inf"}} '
                f"{route_counts[route_name]}"
            )
            lines.append(
                f'inference_duration_by_route_seconds_sum{{route="{escaped_route}"}} {route_sums[route_name]:.6f}'
            )
            lines.append(
                f'inference_duration_by_route_seconds_count{{route="{escaped_route}"}} {route_counts[route_name]}'
            )

        lines.extend(
            [
                "# HELP runbook_abstentions_total Total number of reports where LLM rejected the candidate runbook.",
                "# TYPE runbook_abstentions_total counter",
                f"runbook_abstentions_total {abstentions}",
                "# HELP dangerous_commands_flagged_total Total dangerous commands flagged by CommandRiskGuardrail.",
                "# TYPE dangerous_commands_flagged_total counter",
                f"dangerous_commands_flagged_total {dangerous}",
                "# HELP alertmanager_alerts_total Total Alertmanager alerts processed by outcome.",
                "# TYPE alertmanager_alerts_total counter",
            ]
        )
        for outcome, count in alerts_snapshot:
            lines.append(f'alertmanager_alerts_total{{outcome="{self._escape_label(outcome)}"}} {count}')

        lines.extend(
            [
                "# HELP fingerprint_gate_total Structural fingerprint gate outcomes by status.",
                "# TYPE fingerprint_gate_total counter",
            ]
        )
        for status, count in fingerprint_snapshot:
            lines.append(f'fingerprint_gate_total{{status="{self._escape_label(status)}"}} {count}')
        lines.extend(
            [
                "# HELP verification_probe_gate_total Verification probe gate outcomes by status.",
                "# TYPE verification_probe_gate_total counter",
            ]
        )
        for status, count in probe_snapshot:
            lines.append(f'verification_probe_gate_total{{status="{self._escape_label(status)}"}} {count}')

        return "\n".join(lines) + "\n"


metrics_registry = MetricsRegistry()
