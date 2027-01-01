# Title: Kafka UNKNOWN_TOPIC_OR_PARTITION After Topic Creation

## Symptoms
- Producer or consumer logs `UNKNOWN_TOPIC_OR_PARTITION: This server does not host this topic-partition` immediately after topic creation.

## Root Cause
Kafka metadata propagation across brokers and client caches is asynchronous — a client sending immediately after `AdminClient.createTopics()` may query stale metadata before leader election finishes.

## Remediation
1. Verify topic existence and partition leaders across brokers:
   ```bash
   kafka-topics.sh --bootstrap-server <broker>:9092 --describe --topic <topic>
   ```
2. Wait for the `createTopics` future and add a brief readiness check or retry with backoff on `UNKNOWN_TOPIC_OR_PARTITION`.
3. Confirm `auto.create.topics.enable` and broker health if topics remain leaderless.

## Source
- Reviewed from StackOverflow #53910783 (score: 7/3): https://stackoverflow.com/questions/53910783

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "unknown_topic_or_partition",
  "http_code": null,
  "log_template": "kafka unknown_topic_or_partition after topic creation",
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
