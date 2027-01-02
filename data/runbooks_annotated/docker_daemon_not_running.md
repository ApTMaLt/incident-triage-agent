# Title: Docker Cannot Connect to the Docker Daemon

## Symptoms
- `Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?`

## Root Cause
The Docker daemon (`dockerd` / Docker Desktop) is stopped, crashed, or `DOCKER_HOST` points to an unreachable socket.

## Remediation
1. Check Docker daemon status and `DOCKER_HOST`:
   ```bash
   echo "$DOCKER_HOST"
   sudo systemctl status docker
   ```
2. Start the Docker daemon (or launch Docker Desktop on macOS/Windows):
   ```bash
   sudo systemctl start docker
   ```
3. Verify connectivity:
   ```bash
   docker info
   ```

## Source
- Reviewed from StackOverflow #44084846 (score: 609/1069): https://stackoverflow.com/questions/44084846

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "docker_unavailable",
  "http_code": null,
  "log_template": "docker cannot connect to the docker daemon",
  "service": "docker"
}
```

```verification-probe
{
  "adapter": "prometheus",
  "confirm": {
    "op": "==",
    "path": "value",
    "value": 0
  },
  "contradict": {
    "op": "==",
    "path": "value",
    "value": 1
  },
  "query": "up{job=\"docker\"}"
}
```
