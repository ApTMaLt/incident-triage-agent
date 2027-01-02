# Title: Kubernetes Pod Evicted Ephemeral Storage

## Symptoms
- Pod status is `Evicted` with message `The node was low on resource: ephemeral-storage` or `DiskPressure`.

## Root Cause
Container logs, `emptyDir` volumes, or writable layers exhausted the node's root filesystem or exceeded the Pod's configured `ephemeral-storage` limit.

## Remediation
1. Inspect evicted pods and node conditions:
   ```bash
   kubectl get pods -n <namespace> --field-selector=status.phase=Failed
   kubectl describe node <node-name>
   ```
2. Check disk usage on the node and clean up unused images/logs safely:
   ```bash
   df -h
   ```
3. Configure log rotation and explicit `resources.requests/limits.ephemeral-storage` on workloads, or expand the node volume (`resize2fs` / `xfs_growfs`) if needed.

## Source
- Reviewed from StackOverflow #54203646 (score: 13/6): https://stackoverflow.com/questions/54203646

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "evicted",
  "http_code": null,
  "log_template": "kubernetes pod evicted ephemeral storage disk pressure",
  "service": "kubernetes"
}
```

```verification-probe
{
  "adapter": "kubernetes_exec",
  "argv": [
    "df",
    "-h"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "/"
  },
  "target": "app"
}
```
