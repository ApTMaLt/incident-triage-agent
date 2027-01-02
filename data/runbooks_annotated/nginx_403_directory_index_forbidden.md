# Title: Nginx 403 Forbidden Directory Index

## Symptoms
- HTTP `403 Forbidden` with error log: `directory index of "<path>" is forbidden`.

## Root Cause
Nginx found no matching `index` file (e.g. `index.html`, `index.php`) inside the configured `root` directory, or the `nginx`/`www-data` worker lacks read/execute permissions along the path.

## Remediation
1. Check `root`, `index`, and directory permissions:
   ```bash
   ls -ld <root-dir>
   ls -la <root-dir>
   ```
2. Confirm the `index` directive matches the actual entry file inside `root` (and do not enable `autoindex on` unless directory listing is intended).
3. Validate and reload Nginx:
   ```bash
   sudo nginx -t
   sudo systemctl reload nginx
   ```

## Source
- Reviewed from StackOverflow #19285355 (score: 322/80): https://stackoverflow.com/questions/19285355

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "directory_index_forbidden",
  "http_code": 403,
  "log_template": "nginx 403 forbidden directory index",
  "service": "nginx"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "nginx",
    "-T"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "index"
  },
  "target": "nginx"
}
```
