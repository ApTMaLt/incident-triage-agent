# Title: Linux Too Many Open Files (EMFILE / ulimit)

## Symptoms
- `Too many open files` (`EMFILE` / `ENFILE`) across sockets, log files, or database connections.

## Root Cause
A process hit its per-process open file descriptor limit (`ulimit -n` / `LimitNOFILE`) or the host reached `fs.file-max`.

## Remediation
1. Inspect current shell and kernel open file limits:
   ```bash
   ulimit -n
   cat /proc/sys/fs/file-max
   cat /proc/sys/fs/file-nr
   ```
2. Check which process holds the most file descriptors:
   ```bash
   sudo lsof | awk '{print $2}' | sort | uniq -c | sort -rn | head -n 10
   ```
3. Raise `LimitNOFILE=65536` in the systemd unit file (or `/etc/security/limits.conf`), run `sudo systemctl daemon-reload`, and restart the affected service.

## Source
- Reviewed from StackOverflow #34588 (score: 230/180): https://stackoverflow.com/questions/34588

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "too_many_open_files",
  "http_code": null,
  "log_template": "linux too many open files (emfile / ulimit)",
  "service": "linux"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "cat",
    "/proc/sys/fs/file-max"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "app"
}
```
