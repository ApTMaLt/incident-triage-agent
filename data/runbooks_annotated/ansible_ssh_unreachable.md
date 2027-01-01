# Title: Ansible UNREACHABLE Failed to Connect via SSH

## Symptoms
- `UNREACHABLE! => {"msg": "Failed to connect to the host via ssh: ..."}`

## Root Cause
Incorrect `ansible_user`, missing SSH private key / `ssh-agent` entry, unreachable port 22, or host key mismatch in inventory.

## Remediation
1. Re-run the ping module with verbose SSH output (`-vvv`):
   ```bash
   ansible all -i <inventory> -m ping -vvv
   ```
2. Verify `ansible_host`, `ansible_user`, and `ansible_ssh_private_key_file` in inventory or `ansible.cfg`.
3. Confirm manual SSH connectivity from the control node to the target host using the exact same user and key.

## Source
- Reviewed from StackOverflow #37213551 (score: 42/75): https://stackoverflow.com/questions/37213551

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "ssh_unreachable",
  "http_code": null,
  "log_template": "ansible unreachable failed to connect via ssh",
  "service": "ansible"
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
