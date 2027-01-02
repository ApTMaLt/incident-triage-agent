<!-- status: draft, verified: false -->
# Title: Auto: postgresql - LockNotAvailable: canceling statement due to lock timeout while locking tuple in

## Symptoms
- Service: `postgresql`
- Error signature: `LockNotAvailable: canceling statement due to lock timeout while locking tuple in relation "items"`

## Root Cause
Database-level lock_timeout drifted from unset (baseline null) to 50 ms, causing /orders transactions to abort with LockNotAvailable when a tuple lock in items was not acquired within 50 ms.

## Remediation
1. Confirm the effective lock_timeout and verify the database-level override in pg_db_role_setting.
2. Inspect current lock waits and blocking sessions on the items relation to ensure no active long-running blocker remains.
3. Reset the database-level lock_timeout to the baseline (unset) or, if a timeout is required, set a reviewed value such as 5s.
4. Reconnect application sessions/pool so new connections pick up the corrected database setting.
5. Monitor /orders error rate and PostgreSQL lock waits after the change.

```bash
psql "$DATABASE_URL" -c "SHOW lock_timeout;"
psql "$DATABASE_URL" -c "SELECT d.datname, s.setconfig FROM pg_db_role_setting s JOIN pg_database d ON d.oid = s.setdatabase WHERE s.setdatabase <> 0;"
psql "$DATABASE_URL" -c "SELECT pid, usename, state, wait_event_type, wait_event, query FROM pg_stat_activity WHERE wait_event_type = 'Lock' OR state <> 'idle';"
DB=$(psql "$DATABASE_URL" -Atc "SELECT current_database()"); psql "$DATABASE_URL" -c "ALTER DATABASE \"$DB\" RESET lock_timeout;"
psql "$DATABASE_URL" -c "SHOW lock_timeout;"
```
