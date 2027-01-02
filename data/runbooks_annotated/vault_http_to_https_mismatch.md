# Title: HashiCorp Vault Server Gave HTTP Response to HTTPS Client

## Symptoms
- `http: server gave HTTP response to HTTPS client` when running `vault status` or `vault kv get`.

## Root Cause
The Vault CLI defaults to `https://127.0.0.1:8200`, while the target Vault listener is serving plain HTTP (TLS disabled or terminated upstream at a reverse proxy).

## Remediation
1. Verify the active `VAULT_ADDR` environment variable and listener TLS configuration:
   ```bash
   echo "$VAULT_ADDR"
   curl -i http://127.0.0.1:8200/v1/sys/health
   ```
2. For local or TLS-terminated internal endpoints, set the matching scheme in `VAULT_ADDR`:
   ```bash
   export VAULT_ADDR='http://127.0.0.1:8200'
   vault status
   ```
3. In production, enable TLS on the Vault listener (`tls_disable = 0`) and configure `VAULT_CACERT` rather than disabling HTTPS.

## Source
- Reviewed from StackOverflow #63878533 (score: 57/82): https://stackoverflow.com/questions/63878533

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "http_to_https_mismatch",
  "http_code": null,
  "log_template": "vault server gave http response to https client",
  "service": "vault"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "cat",
    "/etc/vault.d/vault.hcl"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "vault"
}
```
