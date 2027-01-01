# Title: ClickHouse Memory Limit Exceeded

## Symptoms
- `DB::Exception: Memory limit (for query) exceeded` during heavy `GROUP BY`, `ORDER BY`, or Materialized View population.

## Root Cause
ClickHouse executes aggregations and sorts in RAM by default and hits `max_memory_usage` before spilling to disk.

## Remediation
1. Check query memory settings and active heavy queries:
   ```sql
   SELECT query_id, memory_usage, query FROM system.processes ORDER BY memory_usage DESC;
   ```
2. Enable disk spilling for large `GROUP BY` and `ORDER BY` queries instead of disabling memory limits:
   ```sql
   SET max_bytes_before_external_group_by = 20000000000;
   SET max_bytes_before_external_sort = 20000000000;
   ```
3. Break backfills into smaller date partitions/batches.

## Source
- Reviewed from StackOverflow #57571242 (score: 4/2): https://stackoverflow.com/questions/57571242

```incident-fingerprint
{
  "config_key": "max_memory_usage",
  "dependency": null,
  "error_class": "oom",
  "http_code": null,
  "log_template": "clickhouse memory limit for query exceeded",
  "service": "clickhouse"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "cat",
    "/etc/clickhouse-server/users.xml"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "max_memory_usage"
  },
  "target": "clickhouse"
}
```
