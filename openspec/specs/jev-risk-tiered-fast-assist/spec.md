# jev-risk-tiered-fast-assist Specification

## Purpose

Separates decision thresholds by error cost so gray-zone incidents without hard-guard violations return instant read-only diagnostic guidance (`FAST_ASSIST`) with one-click deep LLM escalation instead of waiting for full LLM synthesis.

## Requirements

### Requirement: Opt-in gray-zone FAST_ASSIST routing
When `JEV_ASSIST_ENABLED=true`, no hard safety guard fires (`service_mismatch == 0`, `has_unmatched_config_drift == 0`, `cascade_upstream_detected == 0`), and `tau_assist <= confidence < tau_hi`, the arbiter SHALL return `route="FAST_ASSIST"`.

#### Scenario: Gray-zone match routes to FAST_ASSIST when enabled
- **WHEN** `JEV_ASSIST_ENABLED=true`, `JEV_ASSIST_THRESHOLD=0.55`, `tau_hi=0.75`, no hard guard triggers, and `confidence=0.62`
- **THEN** `SREJevArbiter.route()` returns `route="FAST_ASSIST"` and `AgentOrchestrator.analyze_incident()` returns `execution_route="FAST_ASSIST"` with zero LLM invocation

#### Scenario: Disabled FAST_ASSIST preserves SLOW_PATH behavior
- **WHEN** `JEV_ASSIST_ENABLED=false` (default) and `confidence=0.62`
- **THEN** `SREJevArbiter.route()` returns `SLOW_PATH`

### Requirement: FAST_ASSIST exposes strictly SAFE_READONLY commands
Reports produced on `FAST_ASSIST` SHALL include the probable `runbook_source` and preliminary summary while filtering `fix_commands` and `evaluated_commands` strictly to `SAFE_READONLY` commands and leaving `dangerous_commands` empty.

#### Scenario: Mutating and destructive commands are stripped on FAST_ASSIST
- **WHEN** a matched runbook contains `SAFE_READONLY` (`systemctl status nginx`), `NEEDS_APPROVAL` (`systemctl restart nginx`), and `DESTRUCTIVE_BLOCKED` (`rm -rf /var/log/*`) commands
- **THEN** the `FAST_ASSIST` report contains only `systemctl status nginx` in `fix_commands` and `evaluated_commands`, and `dangerous_commands` is empty

### Requirement: Explicit force_slow_path escalation in API, UI, and Telegram
`AnalyzeRequest` SHALL accept an optional `force_slow_path: bool = False` flag that bypasses `run_fast_path()` to invoke deep LLM triage; `/ui` SHALL render `FAST_ASSIST` with a distinct advisory badge and a button that retries with `force_slow_path: true`, and Telegram formatting SHALL label `FAST_ASSIST` clearly as preliminary read-only guidance.

#### Scenario: force_slow_path skips SRE-Jev fast path and runs slow triage
- **WHEN** a client sends `POST /api/v1/analyze` with `force_slow_path=true` for an incident that would otherwise hit `FAST_ASSIST` or `FAST_JEV`
- **THEN** the orchestrator skips `run_fast_path()` and executes the deep triage path

#### Scenario: Telegram formatter marks FAST_ASSIST as preliminary read-only guidance
- **WHEN** `format_incident_report()` formats a report with `execution_route="FAST_ASSIST"`
- **THEN** the rendered message clearly indicates preliminary read-only guidance and recommends deep LLM analysis if unresolved
