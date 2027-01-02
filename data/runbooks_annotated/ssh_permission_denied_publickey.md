# Title: SSH Permission Denied (publickey)

## Symptoms
- `Permission denied (publickey)` when connecting via SSH or running `git clone`/`git push` over SSH.

## Root Cause
The SSH client did not present an authorized private key (missing key, wrong key path, `ssh-agent` not loaded, or incorrect permissions on `~/.ssh` / `authorized_keys`).

## Remediation
1. Inspect the exact key negotiation trace:
   ```bash
   ssh -vvT git@github.com
   ```
2. Verify strict permissions on SSH directory and keys:
   ```bash
   chmod 700 ~/.ssh
   chmod 600 ~/.ssh/id_ed25519
   chmod 644 ~/.ssh/id_ed25519.pub
   ```
3. Load your key into `ssh-agent` and confirm the public key is registered on the target host:
   ```bash
   eval "$(ssh-agent -s)"
   ssh-add ~/.ssh/id_ed25519
   ```

## Source
- Reviewed from StackOverflow #2643502 (score: 1204/1400): https://stackoverflow.com/questions/2643502

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "permission_denied",
  "http_code": null,
  "log_template": "ssh permission denied publickey",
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
    "op": "exists",
    "path": "stdout"
  },
  "target": "app"
}
```
