# Title: Docker Container Exited with Code 137 (SIGKILL / OOM)

## Symptoms
- Container stops abruptly with `exited with code 137` (`128 + 9`, `SIGKILL`).

## Root Cause
Either the kernel OOM killer terminated the container for exceeding its memory limit, or an external `docker stop` / `--abort-on-container-exit` / healthcheck killed it with `SIGKILL`.

## Remediation
1. Inspect the container's `OOMKilled` flag and exit details:
   ```bash
   docker inspect <container> --format '{{.State.ExitCode}} OOMKilled={{.State.OOMKilled}} Error={{.State.Error}}'
   ```
2. Check host kernel OOM logs if `OOMKilled=true`:
   ```bash
   sudo dmesg -T | grep -i -E "oom|killed process" | tail -n 20
   ```
3. Raise the container memory limit or fix the application memory leak; if `OOMKilled=false`, check Compose `--abort-on-container-exit` or shutdown grace period (`stop_grace_period`).

## Source
- Reviewed from StackOverflow #59296801 (score: 114/26): https://stackoverflow.com/questions/59296801

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "oom",
  "http_code": null,
  "log_template": "docker container exited with code 137 sigkill oom",
  "service": "docker"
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
    "op": "exists",
    "path": "stdout"
  },
  "target": "app"
}
```
