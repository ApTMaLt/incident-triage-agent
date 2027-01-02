"""Pydantic schemas for SRE-Jev operator feedback and router status endpoints."""

from pydantic import BaseModel, Field


class FeedbackRequest(BaseModel):
    """Human-verified incident resolution feedback used for continual learning."""

    cleaned_log: str = Field(..., min_length=5, description="Sanitized log or error signature")
    service_name: str = Field(..., min_length=1, description="Confirmed target service name")
    error_signature: str = Field(default="", description="Short error signature for synthesized runbook")
    root_cause: str = Field(default="", description="Confirmed root cause explanation")
    helpful: bool = Field(default=True, description="True if triage report solved the incident")
    fix_commands: list[str] = Field(default_factory=list, description="Verified remediation commands")
    remediation_steps: list[str] = Field(default_factory=list, description="Verified remediation steps")
    runbook_source: str | None = Field(
        default=None,
        description="Existing matched runbook filename when confirming a known runbook without synthesis",
    )
    synthesize_runbook: bool = Field(
        default=False,
        description="When True and helpful=True, synthesize and index a new Markdown runbook",
    )
    operator_id: str | None = Field(
        default=None,
        description="Optional operator identifier used for distinct multi-approval promotion in ExemplarMemory",
    )
    verified_for_fast_path: bool = Field(
        default=False,
        description="Explicit SRE-lead override promoting this exemplar directly to FAST_PATH",
    )


class FeedbackResponse(BaseModel):
    """Confirmation returned after storing feedback and optional runbook synthesis."""

    status: str = Field(..., description="Feedback storage status")
    sample_weight: float = Field(..., description="Assigned training sample weight")
    runbook_file: str | None = Field(default=None, description="Synthesized runbook filename when created")
    pending_promote: bool = Field(
        default=False,
        description="True when a draft runbook awaits human review before registering in ExemplarMemory",
    )


class JevStatusResponse(BaseModel):
    """Current readiness and metadata for the SRE-Jev cascade arbiter."""

    enabled: bool = Field(..., description="Whether SRE-Jev routing is enabled via configuration")
    loaded: bool = Field(..., description="Whether a validated JSON model artifact is currently loaded")
    model_version: str = Field(..., description="Loaded model artifact version string")
    feedback_count: int = Field(..., description="Number of recorded human feedback samples")
    confidence_threshold: float = Field(..., description="Active calibrated probability threshold for FAST_PATH")
    exemplar_count: int = Field(default=0, description="Number of active (non-expired) exemplars in ExemplarMemory")


class ExemplarItemDTO(BaseModel):
    """Metadata view of a stored exemplar (raw embedding vectors omitted)."""

    id: str
    service: str | None = None
    runbook_source: str = ""
    label: int
    sanitized_signature: str = ""
    timestamp: str = ""
    source: str = "human_feedback"
    expired: bool = False
    approvals: int = 1
    demotions: int = 0
    verified_for_fast_path: bool = False


class ExemplarListResponse(BaseModel):
    """Paginated list of ExemplarMemory records."""

    total: int
    exemplars: list[ExemplarItemDTO]


class ExemplarDeleteResponse(BaseModel):
    """Deletion confirmation for an ExemplarMemory record."""

    status: str = "deleted"
    id: str
