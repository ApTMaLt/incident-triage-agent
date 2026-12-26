"""Network socket probe and service topology DTO schemas."""

from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field


class ServiceHealthResponse(BaseModel):
    """Network socket health check and TCP probe response schema."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra=cast(
            dict[str, Any],
            {
                "example": {
                    "service_name": "postgresql",
                    "status": "HEALTHY",
                    "host": "127.0.0.1",
                    "port": 5433,
                    "socket_state": "OPEN (Connected)",
                    "message": "TCP port 5433 on 127.0.0.1 is actively accepting connections",
                    "details": {"protocol": "TCP", "retry_count": 0},
                }
            },
        ),
    )

    service_name: str = Field(
        ...,
        description="Canonical service identifier (e.g., postgresql, kafka, redis)",
        examples=["postgresql"],
    )
    status: str = Field(
        ...,
        description="Service connectivity verdict: 'HEALTHY', 'DEGRADED', or 'UNKNOWN'",
        examples=["HEALTHY"],
    )
    host: str | None = Field(
        default=None,
        description="Evaluated target hostname or IP address",
        examples=["127.0.0.1"],
    )
    port: int | None = Field(
        default=None,
        description="Evaluated TCP socket port number",
        examples=[5433],
    )
    socket_state: str | None = Field(
        default=None,
        description="Socket status indicator (e.g. 'OPEN (Connected)', 'CLOSED')",
        examples=["OPEN (Connected)"],
    )
    message: str | None = Field(
        default=None,
        description="Human-readable diagnostics or socket error details",
        examples=["TCP port 5433 on 127.0.0.1 is actively accepting connections"],
    )
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional diagnostic metadata or topology configuration",
    )


class ServiceListResponse(BaseModel):
    """Response containing list of registered topology services."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra=cast(
            dict[str, Any],
            {
                "example": {
                    "total": 6,
                    "services": [
                        "postgresql",
                        "kafka",
                        "redis",
                        "nginx",
                        "elasticsearch",
                        "docker",
                    ],
                }
            },
        ),
    )

    total: int = Field(
        ...,
        ge=0,
        description="Total number of registered topology services",
        examples=[6],
    )
    services: list[str] = Field(
        ...,
        description="List of canonical service names configured in topology registry",
        examples=[["postgresql", "kafka", "redis", "nginx", "elasticsearch", "docker"]],
    )
