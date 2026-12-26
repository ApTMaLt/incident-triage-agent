# Title: Linux Temporary Failure in Name Resolution (DNS)

## Symptoms
- `Temporary failure in name resolution` when resolving hostnames via `curl`, `apt`, `ping`, or application clients.

## Root Cause
`/etc/resolv.conf` is broken/stale, `systemd-resolved` is stopped or misconfigured, or upstream DNS servers are unreachable from the host/network.

## Remediation
1. Check `systemd-resolved` status and current resolver configuration:
   ```bash
   resolvectl status
   cat /etc/resolv.conf
   ```
2. Test querying a known upstream resolver directly:
   ```bash
   dig @1.1.1.1 example.com +short
   ```
3. Restore `systemd-resolved` (`sudo systemctl restart systemd-resolved`) or fix DHCP/firewall rules blocking UDP/TCP port `53`.

## Source
- Reviewed from StackOverflow #53687051 (score: 84/197): https://stackoverflow.com/questions/53687051
