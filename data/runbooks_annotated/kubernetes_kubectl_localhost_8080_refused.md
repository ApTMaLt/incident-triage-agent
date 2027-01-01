# Title: kubectl Connection Refused localhost:8080 (Missing Kubeconfig)

## Symptoms
- `The connection to the server localhost:8080 was refused - did you specify the right host or port?`

## Root Cause
`kubectl` cannot find a valid kubeconfig (`~/.kube/config` or `KUBECONFIG` env var) and falls back to the unconfigured default `http://localhost:8080`.

## Remediation
1. Verify `KUBECONFIG` and available contexts:
   ```bash
   echo "$KUBECONFIG"
   ls -la ~/.kube/config
   kubectl config get-contexts
   ```
2. Export the valid kubeconfig path or regenerate credentials from your cluster/cloud provider (e.g. `gcloud container clusters get-credentials`, `aws eks update-kubeconfig`, or copying `/etc/kubernetes/admin.conf`).

## Source
- Reviewed from StackOverflow #36650642 (score: 137/119): https://stackoverflow.com/questions/36650642

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "connection_refused",
  "http_code": null,
  "log_template": "kubectl connection refused localhost:8080 missing kubeconfig",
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
