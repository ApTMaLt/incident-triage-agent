# Title: Apache ZooKeeper Client Session Expired and Connection Loss

## Symptoms
- `org.apache.zookeeper.KeeperException$SessionExpiredException: KeeperErrorCode = Session expired`
- `Client session timed out, have not heard from server in ...ms`
- Distributed services (Kafka, HBase, Solr) lose cluster membership.

## Root Cause
Client-side JVM garbage collection pause (Full GC) exceeded the ZooKeeper `tickTime` * `syncLimit` negotiation window, or high network latency caused heartbeat failure, leading ZooKeeper leader to delete ephemeral nodes.

## Remediation
1. Verify ZooKeeper cluster health via 4-letter words:
```bash
echo stat | nc 127.0.0.1 2181
echo mntr | nc 127.0.0.1 2181
```

2. Check ZooKeeper server logs for slow disk sync:
```bash
sudo journalctl -u zookeeper -n 100 --no-pager | grep -i "fsync"
```

3. Increase client session timeout in client configuration:
```properties
zookeeper.session.timeout.ms=30000
zookeeper.connection.timeout.ms=15000
```

4. Restart client service or ZooKeeper node if unresponsive:
```bash
sudo systemctl restart zookeeper
```

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "session_expired",
  "http_code": null,
  "log_template": "zookeeper client session expired connection loss",
  "service": "zookeeper"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ps",
    "aux"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "zookeeper"
  },
  "target": "zookeeper"
}
```
