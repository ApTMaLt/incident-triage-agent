# Title: TLS SSL Certificate Expired or Invalid

## Symptoms
- `x509: certificate has expired or is not yet valid`
- `SSL routines:OPENSSL_internal:CERTIFICATE_VERIFY_FAILED`
- `curl: (60) SSL certificate problem: certificate has expired`

## Root Cause
The public or internal TLS certificate issued by Let's Encrypt, Cert-Manager, or Corporate CA passed its validity expiration date without automatic renewal hook triggering.

## Remediation
1. Inspect certificate expiration date and subject names:
```bash
openssl x509 -in /etc/ssl/certs/app.crt -noout -dates -subject
curl -Iv https://localhost:443 2>&1 | grep -i "expire date"
```

2. Force manual renewal via Certbot (for public Let's Encrypt certificates):
```bash
sudo certbot renew --force-renewal
```

3. If running under Kubernetes with Cert-Manager:
```bash
kubectl get certificate -A
kubectl renew certificate <cert-name> -n <namespace>
```

4. Reload Web Server to apply renewed certificates:
```bash
sudo systemctl reload nginx
sudo systemctl reload traefik
```

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "ssl_error",
  "http_code": null,
  "log_template": "tls ssl certificate expired or invalid",
  "service": "ssl"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ls",
    "-l",
    "/etc/ssl/certs/app.crt"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "app.crt"
  },
  "target": "app"
}
```
