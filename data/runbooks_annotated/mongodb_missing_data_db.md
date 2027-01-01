# Title: MongoDB Missing or Unwritable Data Directory

## Symptoms
- `mongod` exits on startup complaining that `/data/db` does not exist or permission is denied.

## Root Cause
The configured `dbPath` directory (default `/data/db` or `/var/lib/mongodb`) was not created, was created relative to the home directory instead of `/`, or is not owned by the `mongod` service user.

## Remediation
1. Inspect the directory existence and ownership:
   ```bash
   ls -ld /data/db/
   ```
2. Create the directory if missing and assign ownership to the MongoDB user:
   ```bash
   sudo mkdir -p /data/db
   sudo chown -R mongod:mongod /data/db
   sudo chmod 0755 /data/db
   ```
3. Restart `mongod` and verify startup logs:
   ```bash
   sudo systemctl restart mongod
   ```

## Source
- Reviewed from StackOverflow #7948789 (score: 550/688): https://stackoverflow.com/questions/7948789

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "permission_denied",
  "http_code": null,
  "log_template": "mongodb missing or unwritable data directory",
  "service": "mongodb"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ls",
    "-ld",
    "/data/db"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "/data/db"
  },
  "target": "mongodb"
}
```
