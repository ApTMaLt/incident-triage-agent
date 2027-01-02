# Title: Nginx Upstream SSL_do_handshake Failed (Missing SNI)

## Symptoms
- `SSL_do_handshake() failed (SSL: error:...:alert handshake failure) while SSL handshaking to upstream` when reverse-proxying HTTPS hosts.

## Root Cause
Nginx disables upstream TLS SNI (`proxy_ssl_server_name`) by default, causing SNI-dependent CDNs and PaaS hosts to reject the TLS handshake.

## Remediation
1. Enable SNI forwarding in the upstream `location` block:
   ```nginx
   proxy_ssl_server_name on;
   ```
2. Verify Nginx config syntax and reload:
   ```bash
   sudo nginx -t
   sudo systemctl reload nginx
   ```
3. If the error persists, verify cipher/protocol compatibility and upstream CA trust (`proxy_ssl_trusted_certificate`).

## Source
- Reviewed from StackOverflow #38375588 (score: 46/109): https://stackoverflow.com/questions/38375588

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "ssl_error",
  "http_code": null,
  "log_template": "nginx upstream ssl_do_handshake failed missing sni",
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
    "value": "proxy_ssl_server_name"
  },
  "target": "nginx"
}
```
