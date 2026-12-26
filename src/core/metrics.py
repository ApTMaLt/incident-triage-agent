"""Thread-safe, dependency-free Prometheus metrics registry (exposition format 0.0.4)."""

import threading
from collections import defaultdict


class MetricsRegistry:
    """In-memory thread-safe counters and duration totals exported in Prometheus format."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._http_requests: dict[tuple[str, str, str], int] = defaultdict(int)
        self._inference_errors: dict[str, int] = defaultdict(int)
        self._inference_duration_sum: float = 0.0
        self._inference_duration_count: int = 0
        self._runbook_abstentions: int = 0
        self._dangerous_commands_flagged: int = 0
        self._alertmanager_alerts: dict[str, int] = defaultdict(int)

    def record_http_request(self, method: str, path: str, status_code: int) -> None:
        """Increment HTTP request counter for method/path/status."""
        key = (method.upper(), path, str(status_code))
        with self._lock:
            self._http_requests[key] += 1

    def record_inference_error(self, kind: str) -> None:
        """Increment inference error counter (e.g. busy_429, unavailable_503)."""
        with self._lock:
            self._inference_errors[kind] += 1

    def record_inference_duration(self, duration_seconds: float) -> None:
        """Accumulate LLM triage duration sum and count."""
        with self._lock:
            self._inference_duration_sum += max(0.0, duration_seconds)
            self._inference_duration_count += 1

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

    def reset(self) -> None:
        """Reset all counters (useful for deterministic unit tests)."""
        with self._lock:
            self._http_requests.clear()
            self._inference_errors.clear()
            self._inference_duration_sum = 0.0
            self._inference_duration_count = 0
            self._runbook_abstentions = 0
            self._dangerous_commands_flagged = 0
            self._alertmanager_alerts.clear()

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
            abstentions = self._runbook_abstentions
            dangerous = self._dangerous_commands_flagged
            alerts_snapshot = sorted(self._alertmanager_alerts.items())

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

        return "\n".join(lines) + "\n"


metrics_registry = MetricsRegistry()
