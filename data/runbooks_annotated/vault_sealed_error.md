# Title: HashiCorp Vault Sealed Error and Secret Retrieval Failure

## Symptoms
- `Error checking seal status: Error making API request: Code: 503, Errors: Vault is sealed`
- Applications failing to start due to unretrieved database credentials.
- `{"errors": ["Vault is sealed"]}` in HTTP response.

## Root Cause
Vault server restarted, node rebooted, or the Vault process crashed. Upon starting, HashiCorp Vault is in a sealed state by design until the unseal key threshold is provided to reconstruct the master decryption key.

## Remediation
1. Check current seal status of the Vault cluster:
```bash
vault status
```

2. Supply unseal keys (requires threshold of shares, e.g. 3 of 5):
```bash
vault operator unseal <unseal-key-1>
vault operator unseal <unseal-key-2>
vault operator unseal <unseal-key-3>
```

3. If using Transit Auto-unseal or AWS KMS, check IAM role and cloud network connectivity:
```bash
sudo journalctl -u vault -n 100 --no-pager
```

4. Verify cluster is unsealed and active:
```bash
vault status | grep -E "Sealed|HA Mode"
```

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "sealed",
  "http_code": 503,
  "log_template": "vault is sealed error secret retrieval failure",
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
