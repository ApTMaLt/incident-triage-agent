# Title: Nginx Worker Connections Are Not Enough (Proxy Loop / Limits)

## Symptoms
- `worker_connections are not enough` or `too many open files` in Nginx error logs.

## Root Cause
Either a misconfigured `proxy_pass` loops back to Nginx's own listening port, or genuine concurrency exceeds `worker_connections` / `worker_rlimit_nofile`.

## Remediation
1. Check Nginx config for accidental self-proxying loops (`proxy_pass http://127.0.0.1:80` when Nginx listens on port 80).
2. Raise `worker_rlimit_nofile` and `events { worker_connections }` in `/etc/nginx/nginx.conf`:
   ```nginx
   worker_rlimit_nofile 65535;
   events { worker_connections 4096; }
   ```
3. Validate and reload Nginx:
   ```bash
   sudo nginx -t
   sudo systemctl reload nginx
   ```

## Source
- Reviewed from StackOverflow #28265717 (score: 71/54): https://stackoverflow.com/questions/28265717

```incident-fingerprint
{
  "config_key": "worker_connections",
  "dependency": null,
  "error_class": "worker_connections",
  "http_code": null,
  "log_template": "nginx worker_connections are not enough",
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
    "value": "worker_connections"
  },
  "target": "nginx"
}
```
