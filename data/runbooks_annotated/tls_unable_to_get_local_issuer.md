# Title: TLS Certificate Verify Failed (Unable to Get Local Issuer Certificate)

## Symptoms
- `[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate`

## Root Cause
The client's CA bundle (`certifi`, system truststore, or Python/Node runtime) does not include the intermediate or corporate root CA that signed the server certificate.

## Remediation
1. Inspect the presented certificate chain with OpenSSL:
   ```bash
   openssl s_client -showcerts -connect <host>:443 </dev/null
   ```
2. Point the client explicitly to the valid CA bundle (e.g. `certifi.where()` or corporate root CA PEM) rather than disabling TLS verification (`verify=False`):
   ```bash
   export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
   export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
   ```
3. Update the system CA bundle (`sudo update-ca-certificates`) and restart the process.

## Source
- Reviewed from StackOverflow #68123923 (score: 26/57): https://stackoverflow.com/questions/68123923

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "ssl_error",
  "http_code": null,
  "log_template": "tls certificate verify failed unable to get local issuer certificate",
  "service": "ssl"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ls",
    "-la",
    "/etc/ssl/certs"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "app"
}
```
