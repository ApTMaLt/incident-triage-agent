# Title: Kafka InvalidMessageSizeException / Oversized Message Purge

## Symptoms
- `kafka.common.InvalidMessageSizeException: invalid message size`
- Consumers stall on a topic after an oversized message was published.

## Root Cause
A producer wrote a record larger than the consumer's `max.partition.fetch.bytes` / `fetch.size` limit. Instead of blindly enlarging every consumer buffer, expire the offending segment safely using topic retention.

## Remediation
1. Inspect current topic configuration and retention:
   ```bash
   kafka-configs.sh --bootstrap-server <broker>:9092 --entity-type topics --entity-name <topic> --describe
   ```
2. Temporarily lower `retention.ms` to expire the oversized segment (verify with the topic owner first):
   ```bash
   kafka-configs.sh --bootstrap-server <broker>:9092 --entity-type topics --entity-name <topic> --alter --add-config retention.ms=1000
   ```
3. Wait for log cleanup to purge the segment, then restore the original `retention.ms` value (e.g. `604800000` for 7 days):
   ```bash
   kafka-configs.sh --bootstrap-server <broker>:9092 --entity-type topics --entity-name <topic> --alter --add-config retention.ms=604800000
   ```

## Source
- Reviewed from StackOverflow #16284399 (score: 270/460): https://stackoverflow.com/questions/16284399

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "invalid_message_size",
  "http_code": null,
  "log_template": "kafka invalid message size oversized message",
  "service": "kafka"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "cat",
    "/etc/kafka/server.properties"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "kafka"
}
```
