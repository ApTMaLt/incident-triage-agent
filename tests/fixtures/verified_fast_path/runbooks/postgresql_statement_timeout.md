# Title: PostgreSQL statement_timeout too low

## Symptoms
- Service: `postgresql`
- Error signature: `QueryCanceled: canceling statement due to statement timeout`

## Root Cause
`statement_timeout` is lower than the query duration.

## Remediation
1. Inspect `statement_timeout`.
2. Restore the baseline value.

```sql
SHOW statement_timeout;
```

```incident-fingerprint
{
  "service": "postgresql",
  "error_class": "statement_timeout",
  "config_key": "statement_timeout"
}
```

```verification-probe
{
  "adapter": "postgresql",
  "target": "shop",
  "query": "SELECT name, setting FROM pg_settings WHERE name = 'statement_timeout'",
  "confirm": {"path": "pg_settings.statement_timeout", "op": "!=", "value": "30000"},
  "contradict": {"path": "pg_settings.statement_timeout", "op": "==", "value": "30000"}
}
```
