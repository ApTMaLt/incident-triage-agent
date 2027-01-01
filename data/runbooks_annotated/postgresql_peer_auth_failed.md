# Title: PostgreSQL Peer Authentication Failed

## Symptoms
- `FATAL: Peer authentication failed for user "postgres"`
- Application or `psql` cannot connect locally over Unix socket using password authentication.

## Root Cause
PostgreSQL's `pg_hba.conf` is configured with `peer` authentication for local Unix sockets, which requires the OS username to match the database role name instead of accepting password (`scram-sha-256` / `md5`) credentials.

## Remediation
1. Locate the active `pg_hba.conf` file inside PostgreSQL:
   ```sql
   SHOW hba_file;
   ```
2. Update the local rule from `peer` to `scram-sha-256` (or `md5` on legacy PostgreSQL versions):
   ```text
   local   all   postgres   scram-sha-256
   ```
3. Reload PostgreSQL configuration to apply the change without dropping active connections:
   ```bash
   sudo systemctl reload postgresql
   ```

## Source
- Reviewed from StackOverflow #18664074 (score: 1255/1601): https://stackoverflow.com/questions/18664074

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "auth",
  "http_code": null,
  "log_template": "postgresql peer authentication failed for user",
  "service": "postgresql"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ls",
    "-la",
    "/etc/postgresql"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "postgresql"
}
```
