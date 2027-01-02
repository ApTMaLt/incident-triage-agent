# Title: Redis ECONNREFUSED on 127.0.0.1:6379 in Docker Compose

## Symptoms
- `Error connecting to Redis on 127.0.0.1:6379 (Errno::ECONNREFUSED)` when running inside Docker Compose or Kubernetes.

## Root Cause
Inside a container, `127.0.0.1` refers to the application container itself, not the separate Redis container.

## Remediation
1. Check the Redis service name in `docker-compose.yml` or Kubernetes Service DNS:
   ```bash
   docker compose ps
   ```
2. Update `REDIS_URL` / host configuration to use the service name instead of `127.0.0.1`:
   ```text
   REDIS_URL=redis://redis:6379/0
   ```
3. Ensure Redis has a `healthcheck` and the app container uses `depends_on` with `condition: service_healthy`.

## Source
- Reviewed from StackOverflow #34729752 (score: 55/39): https://stackoverflow.com/questions/34729752

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "connection_refused",
  "http_code": null,
  "log_template": "redis econnrefused on 127.0.0.1 in docker compose",
  "service": "redis"
}
```

```verification-probe
{
  "adapter": "redis",
  "command": [
    "PING"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "PONG"
  },
  "target": "redis"
}
```
