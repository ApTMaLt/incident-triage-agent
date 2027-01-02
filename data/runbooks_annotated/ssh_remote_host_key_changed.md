# Title: SSH Remote Host Identification Has Changed

## Symptoms
- `WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!` and SSH refuses to connect.

## Root Cause
The remote server's SSH host key fingerprint changed (due to server rebuild, legitimate key rotation, or a potential MITM attack).

## Remediation
1. Verify out-of-band that the host key change is legitimate (never ignore this warning blindly).
2. Remove the stale entry from `~/.ssh/known_hosts`:
   ```bash
   ssh-keygen -R <hostname>
   ```
3. Reconnect and verify the new host fingerprint against the official published fingerprint before accepting.

## Source
- Reviewed from StackOverflow #75830783 (score: 671/989): https://stackoverflow.com/questions/75830783

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "host_key_changed",
  "http_code": null,
  "log_template": "ssh remote host identification has changed",
  "service": "ssh"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ls",
    "-la",
    "/root/.ssh"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "known_hosts"
  },
  "target": "app"
}
```
