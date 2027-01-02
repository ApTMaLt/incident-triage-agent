# Title: Kubernetes ImagePullBackOff Debugging

## Symptoms
- Pod stays in `ImagePullBackOff` or `ErrImagePull` status.

## Root Cause
Kubelet cannot pull the container image due to a misspelled image/tag, missing `imagePullSecrets` for a private registry, registry outage, or network/proxy restrictions.

## Remediation
1. Inspect Pod events to read the exact registry pull error:
   ```bash
   kubectl describe pod <pod-name> -n <namespace>
   ```
2. Verify image repository, tag, and configured `imagePullSecrets`:
   ```bash
   kubectl get pod <pod-name> -n <namespace> -o jsonpath='{.spec.containers[*].image}{"\n"}'
   kubectl get secrets -n <namespace>
   ```
3. Fix the image reference or secret and let the Deployment roll out the corrected Pod spec.

## Source
- Reviewed from StackOverflow #34848422 (score: 236/239): https://stackoverflow.com/questions/34848422

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "image_pull_backoff",
  "http_code": null,
  "log_template": "kubernetes imagepullbackoff errimagepull",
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
