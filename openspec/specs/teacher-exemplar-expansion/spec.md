# teacher-exemplar-expansion Specification

## Purpose

Allows opt-in, bounded, sanitized Teacher-LLM expansion around verified human approvals (positive paraphrases plus sibling negative moats) while protecting `human_verified` memory from synthetic override or long-lived poisoning.

## Requirements

### Requirement: Origin tracking with human_verified precedence
`ExemplarMemory` SHALL persist an `origin` field (`"human_verified"` or `"teacher_expanded"`, defaulting to `"human_verified"` for existing rows) and ensure `teacher_expanded` records never override a matching `human_verified` exemplar during lookup.

#### Scenario: Existing SQLite store migrates cleanly with human_verified default
- **WHEN** `ExemplarMemory` opens a legacy SQLite database lacking the `origin` column
- **THEN** it adds `origin TEXT NOT NULL DEFAULT 'human_verified'` idempotently without losing existing rows

#### Scenario: Teacher-expanded negative cannot override verified human positive
- **WHEN** a `human_verified` positive exemplar and a `teacher_expanded` negative exemplar both match the same query above threshold
- **THEN** lookup preserves the `human_verified` positive result instead of letting the synthetic negative block it

### Requirement: Shorter TTL for teacher-expanded records
Records tagged with `origin="teacher_expanded"` SHALL expire after `JEV_TEACHER_EXPANSION_TTL_DAYS` (default `30` days) regardless of whether global `JEV_EXEMPLAR_TTL_DAYS` is disabled.

#### Scenario: Expired teacher-expanded exemplar is ignored while human_verified stays active
- **WHEN** `JEV_EXEMPLAR_TTL_DAYS=0`, `JEV_TEACHER_EXPANSION_TTL_DAYS=30`, a `teacher_expanded` record is 45 days old, and a `human_verified` record is 45 days old
- **THEN** lookup ignores the expired `teacher_expanded` record and keeps the `human_verified` record active

### Requirement: Opt-in bounded and sanitized exemplar expansion helper
The system SHALL keep `JEV_TEACHER_EXPANSION_ENABLED=false` by default and provide `expand_exemplar_cluster()` capping generated items to at most `4` positive paraphrases and `3` sibling negatives, sanitizing secrets and applying `normalize_for_exemplar()` when enabled.

#### Scenario: Expansion enforces caps and secret sanitization
- **WHEN** `expand_exemplar_cluster()` receives an LLM output containing 10 positives, 8 negatives, and an embedded API token
- **THEN** at most 4 positive and 3 negative `teacher_expanded` exemplars are stored and the raw token string is absent from stored signatures
