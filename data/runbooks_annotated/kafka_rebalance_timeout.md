# Title: Kafka Consumer Group Rebalance Timeout

## Symptoms
- `org.apache.kafka.clients.consumer.CommitFailedException: Commit cannot be completed since the group has already rebalanced and assigned the partitions to another member`
- `Consumer poll timeout has expired. This means the time between subsequent calls to poll() was longer than the configured max.poll.interval.ms`
- `Member customer-events-consumer-1 with ID ... has been kicked out of group`
- Sudden spike in consumer lag and cyclic consumer group rebalances.

## Root Cause
A consumer client took longer to process a batch of records than the configured `max.poll.interval.ms` (default 300,000ms / 5 minutes). When the interval expires, the coordinator marks the consumer dead, triggers a cluster-wide rebalance, and reassigns partitions. When the slow consumer finally tries to commit offsets, it fails with `CommitFailedException`, causing infinite rebalance loops.

## Remediation
1. Check Kafka consumer group state and lag:
```bash
kafka-consumer-groups.sh --bootstrap-server localhost:9092 --describe --group customer-events-group
```

2. Identify members causing frequent leaves / joins:
```bash
# Search Kafka broker logs for group coordinator rebalances
grep -E "PreparingRebalance|GroupCoordinator" /var/log/kafka/server.log | tail -n 50
```

3. Immediate stabilization actions:
- Restart the degraded consumer instances to reset group membership:
```bash
kubectl rollout restart deployment/order-events-consumer -n production
```
- In the consumer application configuration, tune batch size and poll timeout:
```properties
# Reduce batch size so processing finishes well within deadline
max.poll.records=100
# Increase maximum poll interval for heavy tasks
max.poll.interval.ms=600000
# Ensure heartbeat is frequent
heartbeat.interval.ms=3000
session.timeout.ms=45000
```
4. Check downstream bottlenecks (database, external REST API) that are blocking worker threads during message processing.

```incident-fingerprint
{
  "config_key": "max.poll.interval.ms",
  "dependency": null,
  "error_class": "rebalance_timeout",
  "http_code": null,
  "log_template": "kafka consumer group rebalance timeout commit failed",
  "service": "kafka"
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
    "value": "kafka"
  },
  "target": "kafka"
}
```
