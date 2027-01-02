# Title: ClickHouse Readonly Replica In ZooKeeper

## Symptoms
- `DB::Exception: Table is in readonly mode (ZooKeeper path /clickhouse/tables/... is lost)`
- `Code: 242. DB::Exception: Table is in readonly mode`
- HTTP 500 when executing INSERT queries into ReplicatedMergeTree tables.

## Root Cause
The ClickHouse server lost its session with ZooKeeper or ClickHouse Keeper due to network partitions, high GC pause on Keeper nodes, or metadata sync timeouts. The table is automatically switched to read-only mode to prevent split-brain data corruption.

## Remediation
1. Verify ClickHouse Keeper / ZooKeeper cluster status:
```bash
sudo systemctl status clickhouse-keeper
echo ruok | nc 127.0.0.1 9181
```

2. Check ClickHouse system tables for replica synchronization state:
```sql
SELECT database, table, is_readonly, zookeeper_exception, absolute_delay
FROM system.replicas
WHERE is_readonly = 1;
```

3. Restart ClickHouse Keeper and restore replica tables:
```bash
sudo systemctl restart clickhouse-keeper
sudo systemctl restart clickhouse-server
```

4. Force sync replica state in ClickHouse client:
```sql
SYSTEM RESTART REPLICA default.events_local;
SYSTEM SYNC REPLICA default.events_local;
```

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "readonly",
  "http_code": 500,
  "log_template": "clickhouse table is in readonly mode zookeeper path lost",
  "service": "clickhouse"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "cat",
    "/etc/clickhouse-server/config.xml"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "zookeeper"
  },
  "target": "clickhouse"
}
```
