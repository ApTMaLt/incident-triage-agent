# Title: Docker Port Is Already Allocated

## Symptoms
- `Error response from daemon: driver failed programming external connectivity ... Bind for 0.0.0.0:<port> failed: port is already allocated`.

## Root Cause
Another running container or host process is already bound to the requested host port.

## Remediation
1. List running containers and published ports:
   ```bash
   docker ps --format "table {{.ID}}\t{{.Names}}\t{{.Ports}}"
   ```
2. Check for non-Docker host processes holding the port:
   ```bash
   sudo ss -tulpn | grep :<port>
   ```
3. Stop or remove the conflicting container, or remap the new container to a different host port:
   ```bash
   docker stop <container-name>
   ```

## Source
- Reviewed from StackOverflow #46176584 (score: 339/517): https://stackoverflow.com/questions/46176584

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "address_in_use",
  "http_code": null,
  "log_template": "docker port is already allocated",
  "service": "docker"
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
