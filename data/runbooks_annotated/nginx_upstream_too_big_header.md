# Title: Nginx Upstream Sent Too Big Header

## Symptoms
- HTTP `502 Bad Gateway` with error log: `upstream sent too big header while reading response header from upstream`.

## Root Cause
The upstream response headers (large `Set-Cookie`, OIDC JWT, or CSP headers) exceed Nginx's default header buffer size (`4k`/`8k`).

## Remediation
1. Confirm the error in Nginx logs:
   ```bash
   tail -n 50 /var/log/nginx/error.log
   ```
2. Increase header buffers inside the relevant `location` or `server` block (`proxy_buffer*` for HTTP upstreams, `fastcgi_buffer*` for PHP-FPM/FastCGI):
   ```nginx
   proxy_buffer_size 32k;
   proxy_buffers 8 32k;
   fastcgi_buffer_size 32k;
   fastcgi_buffers 16 16k;
   ```
3. Validate and reload Nginx:
   ```bash
   sudo nginx -t
   sudo systemctl reload nginx
   ```

## Source
- Reviewed from StackOverflow #23844761 (score: 366/609): https://stackoverflow.com/questions/23844761

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "bad_gateway",
  "http_code": 502,
  "log_template": "nginx upstream sent too big header while reading response header",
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
    "value": "too big header"
  },
  "target": "nginx"
}
```
