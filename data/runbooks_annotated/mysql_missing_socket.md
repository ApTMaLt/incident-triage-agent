# Title: MySQL Can't Connect Through Missing Socket File

## Symptoms
- `ERROR 2002 (HY000): Can't connect to local MySQL server through socket '/var/run/mysqld/mysqld.sock' (2)`

## Root Cause
The MySQL daemon is stopped, or the server creates its Unix socket at a different path (e.g. `/var/lib/mysql/mysql.sock`) than the client expects.

## Remediation
1. Check whether MySQL/MariaDB is running:
   ```bash
   sudo systemctl status mysql
   ```
2. Locate active MySQL socket files on the host:
   ```bash
   sudo find /var -name "*mysql*.sock" -type s
   ```
3. Align the `socket=` path in `/etc/my.cnf` or `~/.my.cnf` with the server's actual socket path (never use `chmod 777` on the socket directory), then restart MySQL if needed:
   ```bash
   sudo systemctl restart mysql
   ```

## Source
- Reviewed from StackOverflow #11990708 (score: 485/248, insecure `chmod 777` removed): https://stackoverflow.com/questions/11990708

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "connection_refused",
  "http_code": null,
  "log_template": "mysql can't connect through missing socket file",
  "service": "mysql"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ls",
    "-la",
    "/var/run/mysqld"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "mysql"
}
```
