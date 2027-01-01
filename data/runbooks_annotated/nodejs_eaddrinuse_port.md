# Title: Node.js EADDRINUSE Address Already in Use

## Symptoms
- `Error: listen EADDRINUSE: address already in use :::<port>`

## Root Cause
An orphaned Node.js process or another service is already bound to the target TCP port.

## Remediation
1. Identify the process occupying the port:
   ```bash
   sudo ss -tulpn | grep :<port>
   ```
2. Gracefully terminate the stale process (`SIGTERM`), or configure the app to bind to a different `PORT`.
3. Add proper `SIGINT`/`SIGTERM` handlers calling `server.close()` to prevent orphaned sockets on restarts.

## Source
- Reviewed from StackOverflow #4075287 (score: 925/183): https://stackoverflow.com/questions/4075287

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "address_in_use",
  "http_code": null,
  "log_template": "nodejs eaddrinuse address already in use",
  "service": "nodejs"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ss",
    "-tulpn"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "LISTEN"
  },
  "target": "app"
}
```
