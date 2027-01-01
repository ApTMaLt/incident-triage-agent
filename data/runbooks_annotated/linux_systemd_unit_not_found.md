# Title: systemd Unit Not Found or Versioned Unit Name Mismatch

## Symptoms
- `Failed to start <service>.service: Unit <service>.service not found.`

## Root Cause
The service unit uses a versioned name (e.g. `postgresql-15.service`), is not installed, or systemd has not reloaded after a new unit file was added.

## Remediation
1. Search installed systemd unit files for the service:
   ```bash
   systemctl list-unit-files | grep -i <service>
   ```
2. Reload systemd if a unit file was recently created or edited:
   ```bash
   sudo systemctl daemon-reload
   ```
3. Start the exact matching unit name and inspect its status.

## Source
- Reviewed from StackOverflow #41867841 (score: 26/22): https://stackoverflow.com/questions/41867841
