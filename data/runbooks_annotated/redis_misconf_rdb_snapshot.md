# Title: Redis MISCONF Unable to Persist RDB Snapshots

## Symptoms
- `MISCONF Redis is configured to save RDB snapshots, but is currently not able to persist on disk.`
- Write commands (`SET`, `HSET`, etc.) are rejected while reads continue to work.

## Root Cause
Redis cannot write its RDB snapshot file because the target disk is full, directory permissions are incorrect, or memory overcommit prevents `fork()` for background saving.

## Remediation
1. Check disk space, RDB directory permissions, and Redis persistence status:
   ```bash
   df -h
   redis-cli INFO persistence
   ```
2. Inspect the current snapshot path and verify the Redis user can write to it:
   ```bash
   redis-cli CONFIG GET dir
   redis-cli CONFIG GET dbfilename
   ```
3. If the primary partition is full and data must be preserved immediately, temporarily redirect snapshots to a writable directory and trigger `BGSAVE`:
   ```bash
   redis-cli CONFIG SET dir /var/tmp
   redis-cli BGSAVE
   ```
4. Fix the underlying disk or ownership issue and restore the original `dir` setting.

## Source
- Reviewed from StackOverflow #19581059 (score: 696/256): https://stackoverflow.com/questions/19581059

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "misconf",
  "http_code": null,
  "log_template": "redis misconf unable to persist rdb snapshots",
  "service": "redis"
}
```

```verification-probe
{
  "adapter": "redis",
  "command": [
    "INFO",
    "persistence"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "rdb_last_bgsave_status"
  },
  "target": "redis"
}
```
