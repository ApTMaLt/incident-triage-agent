# Title: Docker Push Access Denied to Registry

## Symptoms
- `denied: requested access to the resource is denied` when running `docker push`.
- Image builds locally but fails to upload to Docker Hub or a private container registry.

## Root Cause
Either the Docker CLI session is not authenticated to the target registry, or the local image tag is missing the registry host / account namespace prefix.

## Remediation
1. Authenticate to the target registry:
   ```bash
   docker login
   ```
2. Verify the local image name includes the exact `<registry>/<namespace>/<image>:<tag>` prefix:
   ```bash
   docker tag <local_image>:<tag> <namespace>/<image>:<tag>
   ```
3. Push the properly tagged image:
   ```bash
   docker push <namespace>/<image>:<tag>
   ```

## Source
- Reviewed from StackOverflow #41984399 (score: 844/1319): https://stackoverflow.com/questions/41984399

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "permission_denied",
  "http_code": null,
  "log_template": "docker push access denied to registry",
  "service": "docker"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ls",
    "-la",
    "/root/.docker"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "config.json"
  },
  "target": "app"
}
```
