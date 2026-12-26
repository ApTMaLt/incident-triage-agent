"""Pydantic validation schemas for declarative JSON configuration files."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ServiceEntryConfig(BaseModel):
    """Schema for a single infrastructure service entry in config/services.json."""

    model_config = ConfigDict(extra="allow")

    name: str | None = None
    aliases: list[str] = Field(default_factory=list)
    fqcn_prefixes: list[str] = Field(default_factory=list)
    default_host: str | None = None
    ports: list[int] = Field(default_factory=list)
    env_port_var: str | None = None
    env_host_var: str | None = None
    depends_on: list[str] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class ServicesConfig(BaseModel):
    """Top-level schema for config/services.json."""

    model_config = ConfigDict(extra="allow")

    version: str = "1.0"
    description: str = ""
    services: dict[str, ServiceEntryConfig] = Field(default_factory=dict)


class ExceptionPatternConfig(BaseModel):
    """Single exception extraction regex rule."""

    name: str = Field(..., min_length=1)
    pattern: str = Field(..., min_length=1)


class LogParserLimitsConfig(BaseModel):
    """Line and summary length limits for LogParser."""

    max_scan_lines: int = Field(default=30, ge=1)
    max_stacktrace_lines: int = Field(default=15, ge=1)
    max_summary_length: int = Field(default=160, ge=1)


class LogParserRulesConfig(BaseModel):
    """Top-level schema for config/log_parser_rules.json."""

    exception_patterns: list[ExceptionPatternConfig] = Field(default_factory=list)
    noise_strip_patterns: list[str] = Field(default_factory=list)
    severity_keywords: list[str] = Field(default_factory=lambda: ["FATAL", "CRITICAL", "ERROR"])
    fallback_exception_name: str = Field(default="UnstructuredError", min_length=1)
    limits: LogParserLimitsConfig = Field(default_factory=LogParserLimitsConfig)


class RunbookRulesConfig(BaseModel):
    """Top-level schema for config/runbook_rules.json."""

    remediation_heading_keywords: list[str] = Field(default_factory=list)
