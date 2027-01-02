# Title: Kubernetes Pod CrashLoopBackOff OOMKilled

## Symptoms
- `Status: CrashLoopBackOff`
- `Last State: Terminated, Reason: OOMKilled, Exit Code: 137`
- `Warning OOMKilled: System OOM encountered, victim process: python`
- Pod restarts frequently with increasing backoff delays (10s, 20s, 40s, 5m).

## Root Cause
The Linux kernel OOM (Out Of Memory) killer terminated the main container process because its memory cgroup usage exceeded the specified `resources.limits.memory` in the Pod manifest. Common triggers:
1. Container memory limit configured too tight for runtime startup or steady-state caching.
2. Memory leak in application code.
3. In multi-threaded environments, heap allocation burst during concurrent requests.

## Remediation
1. Inspect pod events and previous termination reason:
```bash
kubectl describe pod <pod-name> -n <namespace> | grep -E "Reason:|Exit Code:|Last State:"
```

2. Check previous container log output prior to the kill:
```bash
kubectl logs <pod-name> -n <namespace> --previous --tail=100
```

3. Check current cluster node and pod memory usage:
```bash
kubectl top pod <pod-name> -n <namespace>
```

4. Increase memory requests and limits in the Kubernetes Deployment manifest:
```yaml
resources:
  requests:
    memory: "1Gi"
    cpu: "500m"
  limits:
    memory: "2.5Gi"
    cpu: "2000m"
```
Apply the update:
```bash
kubectl apply -f deployment.yaml
```

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "oom",
  "http_code": null,
  "log_template": "kubernetes pod crashloopbackoff oomkilled exit code 137",
  "service": "kubernetes"
}
```

```verification-probe
{
  "adapter": "kubernetes_exec",
  "argv": [
    "cat",
    "/sys/fs/cgroup/memory.max"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "app"
}
```
