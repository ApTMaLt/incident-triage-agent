# Title: systemd Start Request Repeated Too Quickly

## Symptoms
- `start request repeated too quickly` and the service enters `failed` state under systemd.

## Root Cause
The process crashes immediately on startup (usually a config/port/permission error), exhausting systemd's `StartLimitBurst` window.

## Remediation
1. Read the underlying startup error in the full journal (not just the truncated `systemctl status`):
   ```bash
   sudo journalctl -u <service> -n 100 --no-pager
   ```
2. Fix the root cause (config syntax, missing env var, permission, or occupied port).
3. Reset the failure counter and start the service:
   ```bash
   sudo systemctl reset-failed <service>
   sudo systemctl start <service>
   ```

## Source
- Reviewed from StackOverflow #39202644 (score: 11/28): https://stackoverflow.com/questions/39202644
