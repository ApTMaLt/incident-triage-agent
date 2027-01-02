# Title: Nginx 502 Bad Gateway on PHP-FPM Unix Socket

## Symptoms
- `connect() to unix:/var/run/php*-fpm.sock failed` resulting in HTTP `502 Bad Gateway`.

## Root Cause
The PHP-FPM service is stopped, its socket path differs from `fastcgi_pass`, or `pm.max_children` is saturated causing socket backlog drops.

## Remediation
1. Verify PHP-FPM status and socket path:
   ```bash
   sudo systemctl status php-fpm
   ls -la /run/php/
   ```
2. Align Nginx `fastcgi_pass` with the actual `listen =` path in the PHP-FPM pool config.
3. Size `pm.max_children` to fit available RAM and reload both services cleanly.

## Source
- Reviewed from StackOverflow #25098029 (score: 20/27): https://stackoverflow.com/questions/25098029

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "unix_socket_failed",
  "http_code": 502,
  "log_template": "nginx 502 bad gateway on php-fpm unix socket",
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
    "value": "connect() to unix:"
  },
  "contradict": {
    "op": "contains",
    "path": "stdout",
    "value": "too big header"
  },
  "target": "nginx"
}
```
