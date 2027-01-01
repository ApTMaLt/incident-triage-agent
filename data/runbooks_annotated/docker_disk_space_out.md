# Title: Docker No Space Left On Device

## Symptoms
- `ERROR: failed to solve: write /var/lib/docker/overlay2/...: no space left on device`
- `docker: Error response from daemon: mkdir /var/lib/docker/...: no space left on device`
- `dockerd[1234]: failed to start daemon: failed to mount overlay: no space left on device`
- Containers failing to spin up or log drivers failing to append lines.

## Root Cause
The storage partition hosting `/var/lib/docker` (or `/var/lib/containerd`) has reached 100% capacity due to:
1. Dangling, unused Docker images and multi-stage intermediate build layers.
2. Unrotated container stdout/stderr log files (`json-file` log driver accumulating gigabytes).
3. Abandoned anonymous Docker volumes and stopped dead containers.

## Remediation
1. Inspect disk usage on partitions and Docker resources:
```bash
# Check filesystem utilization
df -hT /var/lib/docker

# Check docker disk breakdown
docker system df -v
```

2. Immediate safe cleanup of stopped containers, unused networks, and dangling images:
```bash
# Prune all stopped containers, unused networks, and dangling build images
docker system prune -f

# Aggressive prune including all unused images
docker system prune -a --volumes -f
```

3. Identify and truncate overgrown container JSON logs:
```bash
# Find largest container log files (> 500MB)
find /var/lib/docker/containers/ -name "*-json.log" -size +500M -exec ls -lh {} \;

# Safely truncate large log files in-place without restarting containers
truncate -s 0 /var/lib/docker/containers/*/*-json.log
```

4. Configure permanent Docker log rotation in `/etc/docker/daemon.json`:
```json
{
  "log-driver": "json-file",
  "log-opts": {
    "max-size": "50m",
    "max-file": "3"
  }
}
```
Reload daemon:
```bash
sudo systemctl reload docker
```

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "disk_full",
  "http_code": null,
  "log_template": "docker no space left on device",
  "service": "docker"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "df",
    "-h",
    "/var/lib/docker"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "/var/lib/docker"
  },
  "target": "app"
}
```
