# Title: Docker No Matching Manifest for linux/arm64/v8

## Symptoms
- `no matching manifest for linux/arm64/v8 in the manifest list entries` when pulling or running an image on ARM64 / Apple Silicon hosts.

## Root Cause
The requested container image tag only publishes `linux/amd64` layers and lacks a native `linux/arm64` manifest.

## Remediation
1. Inspect available architectures for the image tag:
   ```bash
   docker manifest inspect <image>:<tag>
   ```
2. Switch to an updated multi-arch tag or ARM-native drop-in alternative (preferred for performance).
3. If no ARM64 image exists, explicitly specify `platform: linux/amd64` in `docker-compose.yml` or pass `--platform linux/amd64` to `docker run`.

## Source
- Reviewed from StackOverflow #65456814 (score: 559/917): https://stackoverflow.com/questions/65456814

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "no_matching_manifest",
  "http_code": null,
  "log_template": "docker no matching manifest for linux/arm64/v8",
  "service": "docker"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "docker",
    "info"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "Architecture"
  },
  "target": "app"
}
```
