# exemplar-entity-normalization Specification

## Purpose

Normalizes volatile runtime entities in incident queries before `ExemplarMemory` embedding while strictly preserving error, HTTP, exit, and SQLSTATE codes so shifted repeat incidents hit the safe `0.90` threshold without collapsing sibling faults.

## Requirements

### Requirement: Volatile entity masking that preserves error signatures
The system SHALL provide `normalize_for_exemplar()` to replace timestamps, UUIDs, IPv4 addresses, hex values, trace/request IDs, Kubernetes pod hash suffixes, HTTP endpoint paths, and quoted dynamic identifiers with stable placeholders while preserving HTTP status codes, exit codes, SQLSTATE/error codes, exception classes, and `snake_case` config parameters.

#### Scenario: Shifted endpoints, pod hashes, and role names normalize identically
- **WHEN** two alerts differ only by timestamp, IP, trace ID, K8s pod hash suffix, HTTP path (`/billing` vs `/checkout`), or quoted role name (`"ghost_role_tr0"` vs `"ghost_role_te3"`)
- **THEN** `normalize_for_exemplar()` produces identical normalized strings for both alerts

#### Scenario: Sibling error codes and config parameters remain distinct
- **WHEN** logs contain `502` vs `504`, `413`, `exit code 137`, `55P03`, `40P01`, `E11000`, `2006`, `lock_timeout`, or `statement_timeout`
- **THEN** `normalize_for_exemplar()` preserves those exact tokens unmodified

#### Scenario: Filesystem paths and LogTemplateMiner behavior stay intact
- **WHEN** a log references `/etc/nginx/nginx.conf` or callers invoke `LogTemplateMiner.normalize_line()`
- **THEN** filesystem config paths are not rewritten to `<PATH>` and `LogTemplateMiner.normalize_line()` retains its existing behavior

### Requirement: Consistent exemplar normalization on feedback write and lookup
When `JEV_EXEMPLAR_NORMALIZE_ENTITIES` is enabled (default `true`), the system SHALL apply `normalize_for_exemplar()` identically during `POST /api/v1/feedback` exemplar embedding and during `run_fast_path()` query embedding to prevent train/serve skew.

#### Scenario: Write and lookup paths pass matching normalized text to embedder
- **WHEN** `JEV_EXEMPLAR_NORMALIZE_ENTITIES=true` and an incident is registered via `/api/v1/feedback` then queried via `run_fast_path()` with shifted volatile entities
- **THEN** both paths call the embedding model with the same normalized error text
