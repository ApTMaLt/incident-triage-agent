# Title: Redis WRONGTYPE Operation Against a Key

## Symptoms
- `WRONGTYPE Operation against a key holding the wrong kind of value`

## Root Cause
A client executed a command for one Redis data type (e.g. `GET` on a hash or `HGET` on a string) against a key storing a different type, often after a key-naming collision or schema change.

## Remediation
1. Inspect the actual data type of the failing key:
   ```bash
   redis-cli TYPE <key>
   ```
2. Use the matching command (`GET` for `string`, `HGET`/`HGETALL` for `hash`, `LRANGE` for `list`, `SMEMBERS` for `set`, `ZRANGE` for `zset`).
3. Isolate key namespaces per service/feature (e.g. `service:entity:id`) to prevent collisions.

## Source
- Reviewed from StackOverflow #37953019 (score: 364/991): https://stackoverflow.com/questions/37953019

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "wrongtype",
  "http_code": null,
  "log_template": "redis wrongtype operation against a key",
  "service": "redis"
}
```

```verification-probe
{
  "adapter": "redis",
  "command": [
    "INFO",
    "keyspace"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "db0"
  },
  "target": "redis"
}
```
