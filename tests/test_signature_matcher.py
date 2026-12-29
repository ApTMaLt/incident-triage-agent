"""Behavioral tests for distinctive-signature matcher resisting same-service sibling collisions."""

import pytest

from src.agent.signature_matcher import match_distinctive_signature

PG_LOCK_RUNBOOK = """<!-- status: draft -->
# Title: Auto: postgresql - LockNotAvailable: canceling statement due to lock timeout

## Symptoms
- Service: `postgresql`
- Error signature: `LockNotAvailable: canceling statement due to lock timeout while locking tuple in relation "items"`
"""

REDIS_MAXCLIENTS_RUNBOOK = """<!-- status: draft -->
# Title: Auto: redis - Redis ConnectionError: max number of clients reached

## Symptoms
- Service: `redis`
- Error signature: `Redis ConnectionError: max number of clients reached during /cache/hold requests`
"""


@pytest.mark.parametrize(
    ("raw_log", "runbook", "service", "drift_keys", "expected"),
    [
        # Sibling collision: statement_timeout MUST NOT match lock_timeout runbook despite sharing 4 generic tokens!
        (
            "ERROR: canceling statement due to statement timeout while running analytics SELECT",
            PG_LOCK_RUNBOOK,
            "postgresql",
            None,
            False,
        ),
        # Explicit config_drift contradiction MUST reject wrong sibling runbook.
        (
            "ERROR: canceling statement due to timeout",
            PG_LOCK_RUNBOOK,
            "postgresql",
            ["idle_in_transaction_session_timeout"],
            False,
        ),
        # Matching config_drift parameter MUST hit reliably.
        (
            "ERROR: canceling statement due to lock timeout",
            PG_LOCK_RUNBOOK,
            "postgresql",
            ["lock_timeout"],
            True,
        ),
        # Matching distinctive error class MUST hit even when paraphrased.
        (
            "LockNotAvailable on items row write",
            PG_LOCK_RUNBOOK,
            "postgresql",
            None,
            True,
        ),
        # Redis OOM must NOT match Redis maxclients runbook!
        (
            "OOM command not allowed when used memory > 'maxmemory'",
            REDIS_MAXCLIENTS_RUNBOOK,
            "redis",
            ["maxmemory"],
            False,
        ),
        # Exact Redis maxclients drift matches cleanly.
        (
            "ConnectionError: max number of clients reached",
            REDIS_MAXCLIENTS_RUNBOOK,
            "redis",
            ["maxclients"],
            True,
        ),
        # Default service ports (e.g. 6379, 5432, 8080) must NEVER trigger false sibling collisions!
        (
            "Redis 6.2.14 crashing when loading module librejson.so on port 6379",
            "<!-- status: draft -->\n# Title: Redis Docker Localhost ECONNREFUSED on 6379\n\n## Symptoms\n- Error signature: `Error: connect ECONNREFUSED 127.0.0.1:6379`",
            "redis",
            None,
            False,
        ),
        # 3-digit HTTP error codes (413, 502, 504) MUST be extracted and matched!
        (
            "413 Request Entity Too Large when uploading file to nginx",
            "# Title: Nginx 413 Request Entity Too Large\n\n## Symptoms\n- HTTP `413 Request Entity Too Large`",
            "nginx",
            None,
            True,
        ),
        # Different HTTP code (414) must NOT falsely match 413 runbook!
        (
            "414 Request-URI Too Large in nginx",
            "# Title: Nginx 413 Request Entity Too Large\n\n## Symptoms\n- HTTP `413 Request Entity Too Large`",
            "nginx",
            None,
            False,
        ),
    ],
)
def test_match_distinctive_signature_prevents_sibling_collisions(
    raw_log: str,
    runbook: str,
    service: str,
    drift_keys: list[str] | None,
    expected: bool,
) -> None:
    """Generic ops words never trigger sibling false hits, while exact codes and config_drift match."""
    assert (
        match_distinctive_signature(
            raw_log,
            runbook,
            service=service,
            config_drift_keys=drift_keys,
        )
        is expected
    )
