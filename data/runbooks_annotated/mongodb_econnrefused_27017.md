# Title: MongoDB Connection Refused on Port 27017

## Symptoms
- `MongoNetworkError: failed to connect to server [localhost:27017] on first connect [connect ECONNREFUSED 127.0.0.1:27017]`

## Root Cause
The `mongod` service is stopped, listening on a different interface/port (`net.bindIp`), or running in a separate container where `127.0.0.1` is unreachable.

## Remediation
1. Check `mongod` service status and listening sockets:
   ```bash
   sudo systemctl status mongod
   sudo ss -tulpn | grep 27017
   ```
2. Check `/etc/mongod.conf` for `net.bindIp` and `net.port`.
3. Start `mongod` (`sudo systemctl start mongod`) or update the client connection URI to the correct service hostname.

## Source
- Reviewed from StackOverflow #50173080 (score: 99/62): https://stackoverflow.com/questions/50173080

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "connection_refused",
  "http_code": null,
  "log_template": "mongodb connection refused on port 27017",
  "service": "mongodb"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ss",
    "-tulpn"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "27017"
  },
  "target": "mongodb"
}
```
