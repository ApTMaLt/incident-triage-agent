# Title: PostgreSQL lock_timeout too low

## Symptoms
- Service: `postgresql`
- Error signature: `LockNotAvailable: canceling statement due to lock timeout`

## Root Cause
`lock_timeout` is lower than the transaction duration.

## Remediation
1. Inspect `lock_timeout`.
2. Restore the baseline value.

```sql
SHOW lock_timeout;
```

```incident-fingerprint
{
  "service": "postgresql",
  "error_class": "lock_timeout",
  "config_key": "lock_timeout"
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
