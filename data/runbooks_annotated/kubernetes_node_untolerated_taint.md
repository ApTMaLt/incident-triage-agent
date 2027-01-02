# Title: Kubernetes Pod Pending — Node Had Taints Pod Did Not Tolerate

## Symptoms
- Pod stuck in `Pending` with event: `0/N nodes are available: N node(s) had untolerated taint`.

## Root Cause
Available nodes carry taints (e.g. `node-role.kubernetes.io/control-plane:NoSchedule` or maintenance taints) without a matching `toleration` on the Pod spec.

## Remediation
1. Inspect node taints across the cluster:
   ```bash
   kubectl describe nodes | grep -A 3 Taints
   ```
2. Either add matching `tolerations` to the Pod/Deployment spec, schedule onto dedicated worker nodes, or remove an unintended taint explicitly:
   ```bash
   kubectl taint nodes <node-name> <key>-
   ```

## Source
- Reviewed from StackOverflow #59484509 (score: 67/62): https://stackoverflow.com/questions/59484509

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "untolerated_taint",
  "http_code": null,
  "log_template": "kubernetes pod pending node had untolerated taint",
  "service": "kubernetes"
}
```

```verification-probe
{
  "adapter": "kubernetes_exec",
  "argv": [
    "cat",
    "/proc/1/status"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "app"
}
```
