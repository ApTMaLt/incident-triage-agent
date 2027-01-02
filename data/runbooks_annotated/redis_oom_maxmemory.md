# Title: Redis Out Of Memory Maxmemory Limit

## Symptoms
- `OOM command not allowed when used memory > 'maxmemory'`
- `MISCONF Errors writing to the AOF file: No space left on device`
- Client libraries throwing `Redis::CannotConnectError` or command write rejections.

## Root Cause
Redis instance has reached the limit specified by the `maxmemory` directive and either:
1. `maxmemory-policy` is set to `noeviction` (default in vanilla Redis), causing writes to fail with OOM errors.
2. Volatile or allkeys eviction cannot keep up with high-throughput key insertion.
3. Memory fragmentation ratio (`mem_fragmentation_ratio`) is extremely high (> 1.5), meaning memory is allocated by the OS but unused by Redis.

## Remediation
1. Inspect current Redis memory stats and policy via CLI:
```bash
redis-cli INFO memory
redis-cli CONFIG GET maxmemory
redis-cli CONFIG GET maxmemory-policy
```

2. Temporarily increase maxmemory dynamically without restart:
```bash
# Set memory limit to 4 Gigabytes
redis-cli CONFIG SET maxmemory 4gb
```

3. Enable an eviction policy (e.g., Least Recently Used / Volatile TTL):
```bash
redis-cli CONFIG SET maxmemory-policy allkeys-lru
```

4. Identify top memory-consuming keys or prefixes:
```bash
# Scan for biggest keys
redis-cli --bigkeys

# Scan for memory distribution across key patterns
redis-cli --memkeys
```

5. Defragment memory online if fragmentation ratio is high:
```bash
redis-cli CONFIG SET activedefrag yes
```

**Execution Templates** (rendered deterministically from runtime env/probe facts; placeholders are not shell commands):

```execution-template
{
  "id": "redis_raise_maxmemory",
  "service": "redis",
  "description": "Raise Redis maxmemory to the runtime ceiling",
  "command": "docker exec {container} redis-cli CONFIG SET maxmemory {maxmemory}",
  "slots": {
    "container": {"type": "container_name", "source": "env.redis.container"},
    "maxmemory": {"type": "memory_size", "source": "env.redis.maxmemory"}
  }
}
```

```execution-template
{
  "id": "redis_enable_eviction",
  "service": "redis",
  "description": "Enable allkeys-lru eviction policy",
  "command": "docker exec {container} redis-cli CONFIG SET maxmemory-policy allkeys-lru",
  "slots": {
    "container": {"type": "container_name", "source": "env.redis.container"}
  }
}
```

```incident-fingerprint
{
  "config_key": "maxmemory",
  "dependency": null,
  "error_class": "oom",
  "http_code": null,
  "log_template": "redis out of memory maxmemory limit",
  "service": "redis"
}
```

```verification-probe
{
  "adapter": "redis",
  "command": [
    "CONFIG",
    "GET",
    "maxmemory-policy"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "noeviction"
  },
  "contradict": {
    "op": "contains",
    "path": "stdout",
    "value": "allkeys"
  },
  "target": "redis"
}
```
