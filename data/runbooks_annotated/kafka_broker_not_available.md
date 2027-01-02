# Title: Kafka Broker May Not Be Available (Connection to Node -1)

## Symptoms
- `WARN Connection to node -1 could not be established. Broker may not be available.`

## Root Cause
Clients cannot reach the bootstrap broker or ZooKeeper/KRaft quorum due to wrong `advertised.listeners`, DNS/hostname resolution issues, firewall rules, or a stopped broker.

## Remediation
1. Verify TCP connectivity to the Kafka bootstrap port:
   ```bash
   nc -zv <broker-host> 9092
   ```
2. Check broker status, `listeners`, and `advertised.listeners` configuration in `server.properties`:
   ```bash
   grep -E "listeners|advertised.listeners|zookeeper.connect" /etc/kafka/server.properties
   ```
3. Ensure `advertised.listeners` resolves to a reachable hostname/IP from the client network and verify ZooKeeper/KRaft quorum health.

## Source
- Reviewed from StackOverflow #47677549 (score: 63/8): https://stackoverflow.com/questions/47677549

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "broker_unavailable",
  "http_code": null,
  "log_template": "kafka broker may not be available (connection to node -<num>)",
  "service": "kafka"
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
    "value": "9092"
  },
  "target": "kafka"
}
```
