# Title: PostgreSQL Connection Refused or Stale PID File

## Symptoms
- `could not connect to server: Connection refused`
- PostgreSQL service fails to start after an unclean shutdown due to a stale `postmaster.pid` file.

## Root Cause
Either the PostgreSQL daemon is stopped, listening on a different port/interface, or blocked from starting by a leftover `postmaster.pid` file after a crash or power loss.

## Remediation
1. Check PostgreSQL service status and listening sockets:
   ```bash
   sudo systemctl status postgresql
   sudo ss -tulpn | grep 5432
   ```
2. Check recent startup logs for stale PID or port-binding errors:
   ```bash
   sudo journalctl -u postgresql -n 50 --no-pager
   ```
3. Confirm no live `postgres` process owns the PID before removing a stale `postmaster.pid`, then restart the service:
   ```bash
   sudo systemctl restart postgresql
   ```

## Source
- Reviewed from StackOverflow #19828385 (score: 341/771): https://stackoverflow.com/questions/19828385

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "connection_refused",
  "http_code": null,
  "log_template": "postgresql connection refused or stale pid file",
  "service": "postgresql"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ss",
    "-tulpn"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "5432"
  },
  "target": "postgresql"
}
```
