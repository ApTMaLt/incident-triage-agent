# Title: Nginx Bind Port 80 Failed Address Already in Use

## Symptoms
- `nginx: [emerg] bind() to [::]:80 failed (98: Address already in use)`
- Nginx fails to start or reload.

## Root Cause
Either another process is already bound to port 80, or IPv4 (`listen 80;`) and IPv6 (`listen [::]:80;`) conflict because `ipv6only=on` is missing on dual-stack hosts.

## Remediation
1. Identify processes holding port 80:
   ```bash
   sudo ss -tulpn | grep :80
   ```
2. If conflicting between IPv4 and IPv6 in Nginx config, specify `ipv6only=on` on the IPv6 listener:
   ```nginx
   listen 80;
   listen [::]:80 ipv6only=on default_server;
   ```
3. Validate configuration and restart Nginx:
   ```bash
   sudo nginx -t
   sudo systemctl restart nginx
   ```

## Source
- Reviewed from StackOverflow #14972792 (score: 416/253): https://stackoverflow.com/questions/14972792

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "address_in_use",
  "http_code": null,
  "log_template": "nginx bind port 80 failed address already in use",
  "service": "nginx"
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
    "value": ":80"
  },
  "target": "nginx"
}
```
