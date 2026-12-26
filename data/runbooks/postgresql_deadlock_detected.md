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

## Source
- Reviewed from StackOverflow #24385407 (score: 26/28): https://stackoverflow.com/questions/24385407
