# Title: Nginx 504 Gateway Time-Out

## Symptoms
- HTTP `504 Gateway Time-out` returned to clients.
- Nginx error log shows `upstream timed out (110: Connection timed out) while reading response header from upstream`.

## Root Cause
The upstream backend or FastCGI worker took longer to respond than Nginx's configured read timeout (`proxy_read_timeout` or `fastcgi_read_timeout`, default 60s).

## Remediation
1. Check upstream latency and worker saturation:
   ```bash
   tail -n 50 /var/log/nginx/error.log
   ```
2. Increase the appropriate read timeout in the Nginx `server` or `location` block (`fastcgi_read_timeout` for PHP-FPM/FastCGI, `proxy_read_timeout` for HTTP upstreams):
   ```nginx
   proxy_read_timeout 120s;
   fastcgi_read_timeout 120s;
   ```
3. Validate configuration syntax and reload gracefully:
   ```bash
   sudo nginx -t
   sudo systemctl reload nginx
   ```

## Source
- Reviewed from StackOverflow #561946 (score: 217/258): https://stackoverflow.com/questions/561946

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "timeout",
  "http_code": 504,
  "log_template": "nginx 504 gateway time-out",
  "service": "nginx"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "tail",
    "-n",
    "50",
    "/var/log/nginx/error.log"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "upstream timed out"
  },
  "contradict": {
    "op": "contains",
    "path": "stdout",
    "value": "connect() failed"
  },
  "target": "nginx"
}
```
