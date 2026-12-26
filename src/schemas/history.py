"""Pydantic schemas for persisted incident history and HITL command approval audit."""

from typing import Literal

from pydantic import BaseModel, Field


class IncidentHistoryItem(BaseModel):
    """Single persisted incident triage summary record."""

    id: int = Field(..., description="Database row identifier")
    created_at: str = Field(..., description="UTC ISO-8601 timestamp")
    source: str = Field(..., description="Origin of the triage request (api, webhook, bot)")
    service_name: str | None = Field(default=None, description="Identified target service name")
    severity: str = Field(..., description="Normalized incident severity level")
    error_signature: str = Field(..., description="Extracted error signature")
    runbook_source: str = Field(..., description="Matched runbook citation or abstention notice")
    runbook_relevant: bool = Field(..., description="Whether LLM accepted the runbook candidate as relevant")
    dangerous_count: int = Field(..., description="Count of commands flagged by CommandRiskGuardrail")
    summary: str = Field(..., description="Concise root cause summary")


class IncidentHistoryResponse(BaseModel):
    """Response wrapper for GET /api/v1/incidents."""

    total: int = Field(..., description="Number of returned incident records")
    items: list[IncidentHistoryItem] = Field(default_factory=list, description="Recent incidents newest first")


class ApprovalRequest(BaseModel):
    """Operator decision payload for POST /api/v1/approvals."""

    operator_id: str = Field(..., min_length=1, description="Telegram user/chat ID or operator identifier")
    decision: Literal["approved", "rejected"] = Field(..., description="Human-in-the-loop approval decision")
    incident_ref: str = Field(..., min_length=1, description="Reference ID (e.g. message ID or incident ID)")
    commands: list[str] = Field(default_factory=list, description="Flagged commands reviewed by the operator")


class ApprovalResponse(BaseModel):
    """Confirmation returned after storing an approval audit record."""

    id: int = Field(..., description="Stored audit record identifier")
    decision: Literal["approved", "rejected"] = Field(..., description="Recorded decision")
    incident_ref: str = Field(..., description="Referenced incident identifier")


class ApprovalAuditItem(BaseModel):
    """Single persisted HITL command approval audit record."""

    id: int = Field(..., description="Database row identifier")
    created_at: str = Field(..., description="UTC ISO-8601 timestamp")
    operator_id: str = Field(..., description="Operator or Telegram user identifier")
    decision: Literal["approved", "rejected"] = Field(..., description="Recorded HITL decision")
    incident_ref: str = Field(..., description="Referenced incident identifier")
    commands: list[str] = Field(default_factory=list, description="Reviewed commands")


class ApprovalAuditResponse(BaseModel):
    """Response wrapper for GET /api/v1/approvals."""

    total: int = Field(..., description="Number of returned audit records")
    items: list[ApprovalAuditItem] = Field(default_factory=list, description="Recent approval decisions newest first")
