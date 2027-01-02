# Title: MySQL ERROR 1698 Access Denied for User 'root'@'localhost'

## Symptoms
- `ERROR 1698 (28000): Access denied for user 'root'@'localhost'`

## Root Cause
On Ubuntu/Debian installations, MySQL/MariaDB configures `root@localhost` with the `auth_socket` plugin by default, which requires matching OS `root` credentials (`sudo`) instead of password login.

## Remediation
1. Connect locally as OS root and inspect user authentication plugins:
   ```bash
   sudo mysql -u root -e "SELECT user, host, plugin FROM mysql.user;"
   ```
2. Create a dedicated password-authenticated admin/application user rather than changing `root`'s `auth_socket` plugin:
   ```sql
   CREATE USER '<app_user>'@'localhost' IDENTIFIED BY '<strong_password>';
   GRANT ALL PRIVILEGES ON <database>.* TO '<app_user>'@'localhost';
   FLUSH PRIVILEGES;
   ```

## Source
- Reviewed from StackOverflow #39281594 (score: 624/1710): https://stackoverflow.com/questions/39281594

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "auth",
  "http_code": null,
  "log_template": "mysql error 1698 access denied for user root localhost auth_socket",
  "service": "mysql"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "cat",
    "/etc/mysql/my.cnf"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "mysql"
}
```
