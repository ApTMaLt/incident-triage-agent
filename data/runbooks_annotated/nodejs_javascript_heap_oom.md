# Title: Node.js FATAL ERROR JavaScript Heap Out of Memory

## Symptoms
- `FATAL ERROR: Reached heap limit Allocation failed - JavaScript heap out of memory`

## Root Cause
Node.js V8 heap usage hit its default memory ceiling (typically ~1.5–4 GB depending on runtime/host RAM) during a large build, bundle, or unbounded in-memory leak.

## Remediation
1. For builds or legitimate large workloads, raise the V8 old-space heap limit:
   ```bash
   NODE_OPTIONS="--max-old-space-size=4096" node <entrypoint>.js
   ```
2. For long-running production services, capture a heap snapshot (`--heapsnapshot-signal=SIGUSR2`) to find leaking references rather than raising memory indefinitely.
3. Ensure container memory limits exceed `--max-old-space-size` to avoid kernel OOM kills (`exit 137`).

## Source
- Reviewed from StackOverflow #38558989 (score: 619/587): https://stackoverflow.com/questions/38558989

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "oom",
  "http_code": null,
  "log_template": "nodejs fatal error javascript heap out of memory",
  "service": "nodejs"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ps",
    "aux"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "node"
  },
  "target": "app"
}
```
