# Title: Kubernetes CrashLoopBackOff Immediate Exit (No Logs)

## Symptoms
- Pod cycles in `CrashLoopBackOff` with empty or very short logs.

## Root Cause
The container image lacks a long-running foreground `ENTRYPOINT`/`CMD`, or crashes before flushing stdout/stderr.

## Remediation
1. Check previous crashed container logs and Pod exit reason:
   ```bash
   kubectl logs <pod-name> -n <namespace> --previous
   kubectl describe pod <pod-name> -n <namespace>
   ```
2. Confirm the Deployment/Pod `command` and `args` keep the main process running in the foreground.
3. Verify the container exits cleanly only on intentional `Job`/`CronJob` completion, not `Deployment`.

## Source
- Reviewed from StackOverflow #41604499 (score: 225/158): https://stackoverflow.com/questions/41604499

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "crashloop_backoff",
  "http_code": null,
  "log_template": "kubernetes crashloopbackoff immediate exit no logs",
  "service": "kubernetes"
}
```

```verification-probe
{
  "adapter": "kubernetes_exec",
  "argv": [
    "cat",
    "/proc/1/cmdline"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "app"
}
```
