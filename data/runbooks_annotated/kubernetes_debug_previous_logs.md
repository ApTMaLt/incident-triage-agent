# Title: Kubernetes Debugging Previous CrashLoopBackOff Container Logs

## Symptoms
- `Back-off restarting failed container` in Pod events; current container log is blank because it just restarted.

## Root Cause
`kubectl logs` defaults to the latest (often just-started) container instance rather than the crashed run.

## Remediation
1. Fetch logs from the previous terminated container instance using `-p` / `--previous`:
   ```bash
   kubectl logs <pod-name> -n <namespace> -p
   ```
2. For multi-container pods, specify the crashing container explicitly with `-c <container-name>`.
3. Inspect `Last State` termination exit code and reason via `kubectl describe pod`.

## Source
- Reviewed from StackOverflow #44673957 (score: 83/129): https://stackoverflow.com/questions/44673957

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "crashloop_backoff",
  "http_code": null,
  "log_template": "kubernetes back-off restarting failed container previous logs",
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
