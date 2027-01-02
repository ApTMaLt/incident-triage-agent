# Title: PostgreSQL Role Does Not Exist

## Symptoms
- `FATAL: role "<username>" does not exist`
- Running `psql`, `createdb`, or `createuser` directly from a regular Linux user or `root` fails.

## Root Cause
PostgreSQL authenticates local Unix-socket connections using a database role matching the OS user. After a fresh installation, only the `postgres` superuser role exists.

## Remediation
1. Switch to the `postgres` OS user to run administrative commands:
   ```bash
   sudo -u postgres -i
   ```
2. Check existing roles in PostgreSQL:
   ```bash
   sudo -u postgres psql -c "\du"
   ```
3. Create the missing application or operator role with explicit least-privilege permissions:
   ```bash
   sudo -u postgres createuser --interactive <username>
   ```

## Source
- Reviewed from StackOverflow #11919391 (score: 1115/1100): https://stackoverflow.com/questions/11919391

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "role_not_found",
  "http_code": null,
  "log_template": "postgresql role does not exist",
  "service": "postgresql"
}
```

```verification-probe
{
  "adapter": "postgresql",
  "confirm": {
    "op": ">",
    "path": "roles",
    "value": 0
  },
  "query": "SELECT concat('roles=', count(*)) FROM pg_roles",
  "target": "shop"
}
```
