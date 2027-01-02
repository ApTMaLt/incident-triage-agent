# Title: MongoDB Connection Pool Exhaustion and Cursor Starvation

## Symptoms
- `MongoServerSelectionError: Server selection timed out after 30000 ms`
- `MongoTimeoutError: Timed out while checking out a connection from connection pool`
- `connection pool is full; connection checkout timeout`

## Root Cause
Client applications have opened connections exceeding MongoDB's configured `maxIncomingConnections` limit (default 65536) or connection pool checkout timeouts are occurring due to unclosed cursor leaks and slow table scans lacking proper indexes.

## Remediation
1. Inspect active connection metrics and client operations:
```bash
mongosh --eval "db.serverStatus().connections"
mongosh --eval "db.currentOp({'secs_running': {'$gt': 10}})"
```

2. Terminate long-running blocking operations:
```javascript
db.currentOp({"secs_running": {$gt: 30}}).inprog.forEach(function(op) {
    db.killOp(op.opid);
});
```

3. Increase connection limits in mongod configuration:
```bash
sudo sed -i 's/maxIncomingConnections:.*/maxIncomingConnections: 10000/' /etc/mongod.conf
sudo systemctl reload mongod
```

```incident-fingerprint
{
  "config_key": "maxIncomingConnections",
  "dependency": null,
  "error_class": "timeout",
  "http_code": null,
  "log_template": "mongodb connection pool exhaustion cursor starvation",
  "service": "mongodb"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "cat",
    "/etc/mongod.conf"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "mongodb"
}
```
