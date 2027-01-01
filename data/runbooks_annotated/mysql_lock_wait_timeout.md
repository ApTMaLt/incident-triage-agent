# Title: MySQL Deadlock and Lock Wait Timeout Exceeded

## Symptoms
- `ERROR 1205 (HY000): Lock wait timeout exceeded; try restarting transaction`
- `ERROR 1213 (40001): Deadlock found when trying to get lock; try restarting transaction`
- Application threads blocked on SQL `UPDATE` or `SELECT ... FOR UPDATE` statements.

## Root Cause
Multiple transactions attempted to acquire conflicting row or gap locks on InnoDB tables in differing order, or one transaction held row locks for longer than `innodb_lock_wait_timeout` (default 50 seconds). Causes:
1. Long-running batch updates executing alongside rapid transactional OLTP queries.
2. Inconsistent ordering of table / row access across different microservice endpoints.
3. Missing secondary indexes causing full table scans and broad next-key gap locking.

## Remediation
1. Inspect the InnoDB engine status to view recent deadlock details:
```bash
mysql -u root -p -e "SHOW ENGINE INNODB STATUS\G" | grep -A 35 "LATEST DETECTED DEADLOCK"
```

2. Identify currently blocking and waiting transactions:
```sql
SELECT
  r.trx_id waiting_trx_id,
  r.trx_mysql_thread_id waiting_thread,
  r.trx_query waiting_query,
  b.trx_id blocking_trx_id,
  b.trx_mysql_thread_id blocking_thread,
  b.trx_query blocking_query
FROM sys.innodb_lock_waits w
JOIN information_schema.innodb_trx b ON b.trx_id = w.blocking_trx_id
JOIN information_schema.innodb_trx r ON r.trx_id = w.requesting_trx_id;
```

3. Kill the blocking MySQL process:
```sql
KILL <blocking_thread_id>;
```

4. Check table indexing to avoid table-scan locking:
```sql
EXPLAIN <waiting_query>;
-- Add missing index if necessary
ALTER TABLE orders ADD INDEX idx_status_created (status, created_at);
```

```incident-fingerprint
{
  "config_key": "innodb_lock_wait_timeout",
  "dependency": null,
  "error_class": "lock_timeout",
  "http_code": null,
  "log_template": "mysql deadlock and lock wait timeout exceeded",
  "service": "mysql"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "cat",
    "/etc/mysql/my.cnf"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "mysql"
}
```
