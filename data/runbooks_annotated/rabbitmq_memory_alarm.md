# Title: RabbitMQ Memory Alarm Blocking Connections

## Symptoms
- `operation basic.publish caused a connection exception connection_forced: "alarm handler: memory alarm raised"`
- `[warning] <0.321.0> memory resource limit alarm set on node rabbit@node1. All publishers are blocked.`
- Application publishers hang or time out during AMQP publish operations.

## Root Cause
RabbitMQ memory consumption reached `vm_memory_high_watermark` (default 0.40 or 40% of available RAM). To protect the broker from OS out-of-memory kernel termination, RabbitMQ blocks all incoming message publishers until memory drops below the threshold. Common triggers:
1. Massive message queues buffering unconsumed messages in memory without page-to-disk or lazy queue mode.
2. High number of unacknowledged messages held by slow consumers.
3. High memory usage from Erlang process tables or binary heaps.

## Remediation
1. Inspect RabbitMQ alarms and memory status:
```bash
rabbitmq-diagnostics alarms
rabbitmq-diagnostics memory_breakdown
```

2. Identify top queues consuming memory:
```bash
rabbitmqctl list_queues name messages_ready messages_unacknowledged memory --sort-by-memory
```

3. Enable lazy mode on heavy queues to force messages to disk rather than RAM:
```bash
rabbitmqctl set_policy LazyQueues "^heavy\." '{"queue-mode":"lazy"}' --apply-to queues
```

4. Dynamically raise the watermark threshold temporarily to allow urgent draining:
```bash
rabbitmqctl set_vm_memory_high_watermark 0.6
```

5. Restart slow or dead consumers that hold unacknowledged messages:
```bash
kubectl rollout restart deployment/amqp-worker-pool -n production
```

```incident-fingerprint
{
  "config_key": "vm_memory_high_watermark",
  "dependency": null,
  "error_class": "memory_alarm",
  "http_code": null,
  "log_template": "rabbitmq memory alarm blocking connections",
  "service": "rabbitmq"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "cat",
    "/etc/rabbitmq/rabbitmq.conf"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "rabbitmq"
}
```
