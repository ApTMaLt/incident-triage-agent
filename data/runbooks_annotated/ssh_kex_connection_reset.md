# Title: SSH kex_exchange_identification Connection Reset by Peer

## Symptoms
- `kex_exchange_identification: read: Connection reset by peer` immediately after opening an SSH connection.

## Root Cause
The server dropped the TCP connection before completing the SSH banner exchange — typically due to `MaxStartups` rate limiting, `fail2ban`/TCP wrappers, firewall rules, or an overloaded `sshd`.

## Remediation
1. Run SSH in verbose mode to confirm where the handshake stops:
   ```bash
   ssh -vvv <user>@<host>
   ```
2. On the target host, inspect `sshd` logs, `MaxStartups`, and `fail2ban` status:
   ```bash
   sudo journalctl -u ssh -n 50 --no-pager
   sudo fail2ban-client status sshd
   ```
3. Raise `MaxStartups` in `/etc/ssh/sshd_config` if legitimate concurrent bursts are hitting the limit, then reload `sshd`.

## Source
- Reviewed from StackOverflow #69394001 (score: 148/108): https://stackoverflow.com/questions/69394001

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "connection_reset",
  "http_code": null,
  "log_template": "ssh kex_exchange_identification connection reset by peer",
  "service": "ssh"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "cat",
    "/etc/ssh/sshd_config"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "app"
}
```
