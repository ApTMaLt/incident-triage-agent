# Title: Kubernetes kubectl x509 Certificate Signed by Unknown Authority

## Symptoms
- `Unable to connect to the server: x509: certificate signed by unknown authority` when running `kubectl`.

## Root Cause
`KUBECONFIG` points to the wrong cluster/CA bundle, a stale `kubectl proxy` or MITM proxy is intercepting traffic, or cluster certificates were rotated without updating `~/.kube/config`.

## Remediation
1. Verify active context, server URL, and environment variables:
   ```bash
   echo "$KUBECONFIG"
   kubectl config current-context
   kubectl config view --minify
   ```
2. Check if an unintended `kubectl proxy` or `HTTPS_PROXY` is intercepting API server calls.
3. Refresh `kubeconfig` with the cluster's current `certificate-authority-data` from your control plane or cloud CLI.

## Source
- Reviewed from StackOverflow #46234295 (score: 100/9): https://stackoverflow.com/questions/46234295

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "ssl_error",
  "http_code": null,
  "log_template": "kubectl x509 certificate signed by unknown authority",
  "service": "kubernetes"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ls",
    "-la",
    "/root/.kube"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "app"
}
```
