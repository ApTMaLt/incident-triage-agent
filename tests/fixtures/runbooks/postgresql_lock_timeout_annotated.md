# Title: PostgreSQL lock_timeout too low

## Symptoms
- Service: `postgresql`
- Error signature: `LockNotAvailable: canceling statement due to lock timeout`

## Root Cause
`lock_timeout` was lowered below the normal transaction duration, so row locks expire early.

## Remediation
1. Inspect the current `lock_timeout` setting.
2. Restore `lock_timeout` to the baseline value.

```sql
SHOW lock_timeout;
```

```incident-fingerprint
{
  "service": "postgresql",
  "dependency": null,
  "error_class": "lock_timeout",
  "http_code": null,
  "config_key": "lock_timeout",
  "log_template": "locknotavailable: canceling statement due to lock timeout"
}
```

```verification-probe
{
  "adapter": "postgresql",
  "target": "shop",
  "query": "SELECT name, setting FROM pg_settings WHERE name = 'lock_timeout'",
  "confirm": {"path": "pg_settings.lock_timeout", "op": "!=", "value": "5000"},
  "contradict": {"path": "pg_settings.lock_timeout", "op": "==", "value": "5000"}
}
```
