# stage15-gray-zone-verifier Specification

## Purpose

Adds an optional single-pair (`batch=1`) CPU cross-encoder verifier invoked strictly in the SRE-Jev gray zone to separate exact matches from sibling faults and OOD queries under a strict latency budget.

## Requirements

### Requirement: Gray-zone-only single-pair Stage-1.5 verification
When `JEV_STAGE15_ENABLED=true`, no hard safety guard fires, and parametric confidence falls in `[JEV_STAGE15_MIN_P, tau_hi)`, the system SHALL evaluate the top-1 `(query, runbook)` pair via the cross-encoder verifier and promote to `FAST_PATH` only when score `>= JEV_STAGE15_FAST_THRESHOLD` or abstain when score `<= JEV_STAGE15_ABSTAIN_THRESHOLD`.

#### Scenario: High cross-encoder score promotes gray-zone candidate to FAST_PATH
- **WHEN** `JEV_STAGE15_ENABLED=true`, `p=0.58` is inside `[0.30, 0.73)`, no hard guard fires, and the single-pair verifier returns a score above `JEV_STAGE15_FAST_THRESHOLD`
- **THEN** routing returns `FAST_PATH` with `reason="stage15_verified_match"` and calls the scorer with exactly one document (`len(documents) == 1`)

#### Scenario: Low cross-encoder score rejects gray-zone candidate
- **WHEN** `JEV_STAGE15_ENABLED=true`, `p=0.58`, and the verifier returns a score at or below `JEV_STAGE15_ABSTAIN_THRESHOLD`
- **THEN** routing returns `SAFE_ABSTAIN` with `reason="stage15_rejected"`

#### Scenario: Requests outside gray zone or blocked by guards skip Stage-1.5
- **WHEN** `p >= tau_hi`, `p < JEV_STAGE15_MIN_P`, or any hard safety guard triggers
- **THEN** the cross-encoder verifier is not invoked

### Requirement: Hard SLA timeout and fail-safe fallback
The Stage-1.5 verifier SHALL enforce `JEV_STAGE15_TIMEOUT_SECONDS` (default `0.8`) and fall back gracefully to the prior routing decision (`FAST_ASSIST` or `SLOW_PATH`) on timeout, missing model, or runtime error.

#### Scenario: Verifier error or timeout preserves non-blocking fallback
- **WHEN** the cross-encoder raises an exception or exceeds `JEV_STAGE15_TIMEOUT_SECONDS`
- **THEN** routing completes without error and falls back to `FAST_ASSIST` (when enabled) or `SLOW_PATH`

### Requirement: Disabled by default with zero overhead
When `JEV_STAGE15_ENABLED=false` (default), the system SHALL never instantiate or invoke the Stage-1.5 cross-encoder verifier.

#### Scenario: Default configuration skips Stage-1.5 completely
- **WHEN** `JEV_STAGE15_ENABLED` is unset
- **THEN** `settings.jev_stage15_enabled` is `False` and no cross-encoder calls occur
