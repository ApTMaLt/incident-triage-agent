# Title: Redis maxclients exhausted

## Symptoms
- Service: `redis`
- Error signature: `ERR max number of clients reached`

## Root Cause
Redis reached `maxclients`, so new client connections are rejected.

## Remediation
1. Inspect connected clients and the configured `maxclients`.
2. Raise `maxclients` or close idle clients.

```bash
redis-cli INFO clients
```

```incident-fingerprint
{
  "service": "redis",
  "dependency": null,
  "error_class": "maxclients",
  "http_code": null,
  "config_key": "maxclients",
  "log_template": "err max number of clients reached"
}
```

```verification-probe
{
  "adapter": "redis",
  "target": "cache",
  "command": ["CONFIG", "GET", "maxclients"],
  "confirm": {"path": "maxclients", "op": "exists"},
  "contradict": {"path": "maxclients", "op": "not_exists"}
}
```
