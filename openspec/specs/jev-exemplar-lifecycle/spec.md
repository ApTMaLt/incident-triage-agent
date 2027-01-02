# jev-exemplar-lifecycle Specification

## Purpose

Ensures verified operator feedback immediately registers clean, normalized 1-shot exemplars from Web UI and Telegram, applies a safe default similarity threshold, and lets operators inspect, expire, and remove exemplars or promote draft runbooks.

## Requirements

### Requirement: Normalized runbook source matching across feedback and lookup
The system SHALL normalize runbook source strings by removing bracketed section or annotation suffixes (such as `[Раздел: ...]` or `[+ ...]`) and extracting the base filename whenever exemplars are recorded or matched.

#### Scenario: Formatted runbook source matches clean top-1 filename
- **WHEN** positive feedback submits `runbook_source="postgresql_pool_exhaustion.md [Раздел: Symptoms] [+ Remediation]"` and a subsequent query ranks `top_source="postgresql_pool_exhaustion.md"`
- **THEN** the stored exemplar filename is `postgresql_pool_exhaustion.md` and `ExemplarMemory` matches the clean top-1 filename without mismatch

### Requirement: End-to-end positive feedback wiring from Web UI and Telegram
Web UI and Telegram clients SHALL retain the matched `runbook_source` from triage responses and forward it on positive operator feedback so recurring incidents become eligible for immediate 1-shot recognition.

#### Scenario: Analyze followed by Web UI positive feedback enables FAST_JEV on repeat
- **WHEN** an operator runs `/api/v1/analyze`, submits positive feedback including the returned `runbook_source`, and repeats the same incident log query
- **THEN** the repeat `/api/v1/analyze` call returns `execution_route="FAST_JEV"` via `exemplar_memory_match` when `service_mismatch == 0` and similarity meets threshold

#### Scenario: Telegram positive feedback forwards cached runbook source
- **WHEN** an operator taps the helpful button on a Telegram incident report analyzed through the REST API
- **THEN** the bot submits `runbook_source` from its message context cache alongside `cleaned_log`, `service_name`, and `fix_commands`

### Requirement: Safe default exemplar similarity threshold
Default configuration for exemplar matching SHALL enforce `JEV_EXEMPLAR_SIM_THRESHOLD=0.90` unless explicitly overridden by environment configuration.

#### Scenario: Default settings enforce 0.90 threshold
- **WHEN** the application starts without `JEV_EXEMPLAR_SIM_THRESHOLD` set in the environment
- **THEN** `settings.jev_exemplar_sim_threshold` equals `0.90`

### Requirement: Optional TTL expiration for stored exemplars
Exemplar storage SHALL support an optional time-to-live (`JEV_EXEMPLAR_TTL_DAYS`, default `0` meaning disabled) that excludes expired records from matching and reporting while preserving compatibility with existing SQLite and JSON stores.

#### Scenario: Expired exemplar does not trigger FAST_PATH
- **WHEN** `JEV_EXEMPLAR_TTL_DAYS=30` and an exemplar timestamp is older than 30 days
- **THEN** lookup ignores the expired exemplar and routing falls through to the parametric router

### Requirement: Authenticated exemplar inspection and deletion API
The API SHALL expose `GET /api/v1/jev/exemplars` (omitting raw embedding vectors) and `DELETE /api/v1/jev/exemplars/{exemplar_id}` protected by API key authentication, and report `exemplar_count` on `GET /api/v1/jev/status`.

#### Scenario: Listing exemplars omits raw embeddings and supports pagination
- **WHEN** an authenticated client requests `GET /api/v1/jev/exemplars?limit=20&offset=0`
- **THEN** the API returns HTTP `200` with total count and sanitized metadata rows without raw embedding arrays

#### Scenario: Deleting an exemplar removes it immediately from routing
- **WHEN** an authenticated client calls `DELETE /api/v1/jev/exemplars/{id}` for an existing exemplar
- **THEN** the API returns HTTP `200`, removes the record atomically from storage, and subsequent lookups no longer match it

#### Scenario: Deleting an unknown exemplar returns 404
- **WHEN** an authenticated client calls `DELETE /api/v1/jev/exemplars/nonexistent`
- **THEN** the API returns HTTP `404`

#### Scenario: Unauthenticated access is rejected when API_KEY is configured
- **WHEN** `API_KEY` is configured and a client omits a valid `X-API-Key` header on `GET` or `DELETE /api/v1/jev/exemplars`
- **THEN** the API returns HTTP `401 Unauthorized`

### Requirement: Dashboard controls for exemplars and draft runbooks
The `/ui` ops dashboard SHALL display stored exemplars with delete controls and display pending draft runbooks with a promote action backed by existing draft endpoints.

#### Scenario: Operator promotes a draft runbook from the dashboard
- **WHEN** a draft `.md` runbook exists in `data/runbooks_drafts/` and the operator clicks Promote in `/ui`
- **THEN** the dashboard calls `POST /api/v1/runbooks/drafts/{filename}/promote` and refreshes both the draft and catalog lists
