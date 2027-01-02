# Title: PostgreSQL Permission Denied for Schema Public

## Symptoms
- `ERROR: permission denied for schema public` (common on PostgreSQL 15+ after upgrading or creating a new application role).

## Root Cause
Since PostgreSQL 15, the default `CREATE` privilege on schema `public` was revoked from `PUBLIC` for security. Application roles need explicit `USAGE`/`CREATE` grants.

## Remediation
1. Inspect current schema privileges:
   ```sql
   \dn+ public
   ```
2. Grant minimal required privileges as the database owner/superuser:
   ```sql
   GRANT USAGE ON SCHEMA public TO <app_role>;
   GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO <app_role>;
   ```
3. Only grant `CREATE ON SCHEMA public` to dedicated migration roles, not routine read/write service accounts.

## Source
- Reviewed from StackOverflow #67276391 (score: 123/57): https://stackoverflow.com/questions/67276391

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "permission_denied",
  "http_code": null,
  "log_template": "postgresql permission denied for schema public",
  "service": "postgresql"
}
```

```verification-probe
{
  "adapter": "postgresql",
  "confirm": {
    "op": "exists",
    "path": "schema_public"
  },
  "query": "SELECT concat('schema_public=', has_schema_privilege('public','public','USAGE'))",
  "target": "shop"
}
```
