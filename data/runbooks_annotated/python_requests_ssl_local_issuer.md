# Title: Python Requests SSLError Unable to Get Local Issuer Certificate

## Symptoms
- `requests.exceptions.SSLError: [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate`

## Root Cause
Python `requests` uses `certifi`'s bundled CA store, which does not contain internal or corporate TLS proxy root certificates.

## Remediation
1. Locate the active `certifi` CA bundle path:
   ```bash
   python -c "import certifi; print(certifi.where())"
   ```
2. Pass the trusted corporate CA PEM via `REQUESTS_CA_BUNDLE` (never disable verification with `verify=False` in production):
   ```bash
   export REQUESTS_CA_BUNDLE=/path/to/corporate-ca-bundle.pem
   ```
3. Ensure intermediate certificates are properly served by the target endpoint.

## Source
- Reviewed from StackOverflow #51925384 (score: 143/151): https://stackoverflow.com/questions/51925384

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "ssl_error",
  "http_code": null,
  "log_template": "python requests sslerror unable to get local issuer certificate",
  "service": "python"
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
