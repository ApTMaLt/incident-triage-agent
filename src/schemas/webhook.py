"""Pydantic schemas for Prometheus Alertmanager webhook ingestion."""

from typing import Literal

from pydantic import BaseModel, Field

from src.schemas.incident import IncidentReport


class AlertmanagerAlert(BaseModel):
    """Single alert item from a Prometheus Alertmanager v4 webhook payload."""

    status: str = Field(default="firing", description="Alert state: firing or resolved")
    labels: dict[str, str] = Field(default_factory=dict, description="Alert label key/value pairs")
    annotations: dict[str, str] = Field(default_factory=dict, description="Alert annotations (summary, description)")
    fingerprint: str = Field(default="", description="Stable Alertmanager alert fingerprint")


class AlertmanagerPayload(BaseModel):
    """Standard Prometheus Alertmanager webhook payload."""

    version: str = Field(default="4", description="Alertmanager webhook schema version")
    status: str = Field(default="firing", description="Group status: firing or resolved")
    alerts: list[AlertmanagerAlert] = Field(default_factory=list, description="List of alerts in the notification")


class AlertTriageOutcome(BaseModel):
    """Outcome of processing a single Alertmanager alert."""

    fingerprint: str = Field(..., description="Computed or provided alert fingerprint")
    alertname: str = Field(default="unknown", description="Name of the alert")
    status: Literal["analyzed", "queued", "deduplicated", "ignored", "busy", "error"] = Field(
        ...,
        description="Processing outcome for this alert",
    )
    report: IncidentReport | None = Field(default=None, description="Triage report when status is 'analyzed'")
    message: str = Field(default="", description="Additional context for skipped, busy, or failed alerts")


class AlertmanagerResponse(BaseModel):
    """Aggregated response returned by POST /api/v1/webhooks/alertmanager."""

    total: int = Field(..., description="Total number of alerts received in payload")
    analyzed: int = Field(..., description="Number of firing alerts triaged by the agent")
    deduplicated: int = Field(..., description="Number of duplicate firing alerts skipped via TTL cache")
    ignored: int = Field(..., description="Number of non-firing (e.g. resolved) alerts ignored")
    outcomes: list[AlertTriageOutcome] = Field(default_factory=list, description="Per-alert processing outcomes")
