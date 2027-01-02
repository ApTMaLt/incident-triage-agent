# Title: PostgreSQL Deadlock Detected

## Symptoms
- `ERROR: deadlock detected` (`SQLSTATE 40P01`)
- Concurrent transactions abort waiting on mutually held row/table locks.

## Root Cause
Two or more transactions acquire locks on the same rows or tables in inconsistent order, forming a lock-wait cycle.

## Remediation
1. Inspect active blocking queries and lock waits in PostgreSQL:
   ```sql
   SELECT pid, state, wait_event_type, wait_event, query
   FROM pg_stat_activity
   WHERE state != 'idle'
   ORDER BY query_start;
   ```
2. Check PostgreSQL logs for the full deadlock cycle details (involved relations and SQL statements).
3. Enforce consistent lock/update ordering across application transactions, keep transactions short, and add retry logic for `SQLSTATE 40P01`.

**Execution Templates** (rendered deterministically from runtime env/probe facts; placeholders are not shell commands):

```execution-template
{
  "id": "pg_terminate_blocking_for_update",
  "service": "postgresql",
  "description": "Terminate blocking FOR UPDATE sessions",
  "command": "docker exec {container} psql -U {db_user} -d {db_name} -c \"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE pid <> pg_backend_pid() AND query LIKE '%FOR UPDATE%';\"",
  "slots": {
    "container": {"type": "container_name", "source": "env.postgresql.container"},
    "db_user": {"type": "identifier", "source": "env.postgresql.user"},
    "db_name": {"type": "identifier", "source": "env.postgresql.database"}
  }
}
```

## Source
- Reviewed from StackOverflow #24385407 (score: 26/28): https://stackoverflow.com/questions/24385407

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "deadlock",
  "http_code": null,
  "log_template": "postgresql deadlock detected sqlstate 40p01",
  "service": "postgresql"
}
```

```verification-probe
{
  "adapter": "postgresql",
  "confirm": {
    "op": ">",
    "path": "deadlocks",
    "value": 0
  },
  "query": "SELECT concat('deadlocks=', sum(deadlocks)) FROM pg_stat_database",
  "target": "shop"
}
```
