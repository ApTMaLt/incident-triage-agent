# Title: PostgreSQL Out of Shared Memory (max_locks_per_transaction)

## Symptoms
- `ERROR: out of shared memory`
- `HINT: You might need to increase max_locks_per_transaction.`

## Root Cause
A single transaction (often involving heavily partitioned tables or schema migrations) exhausted PostgreSQL's shared lock table (`max_locks_per_transaction * (max_connections + max_prepared_transactions)`).

## Remediation
1. Inspect the current lock settings and active lock count:
   ```sql
   SHOW max_locks_per_transaction;
   SELECT count(*) FROM pg_locks;
   ```
2. Increase `max_locks_per_transaction` in `postgresql.conf` (e.g. from `64` to `256` or `512`).
3. Restart PostgreSQL to allocate the larger shared lock table:
   ```bash
   sudo systemctl restart postgresql
   ```

## Source
- Reviewed from StackOverflow #40654766 (score: 50/59): https://stackoverflow.com/questions/40654766
