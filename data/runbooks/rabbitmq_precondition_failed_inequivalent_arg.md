# Title: RabbitMQ PRECONDITION_FAILED Inequivalent Queue Argument

## Symptoms
- `PRECONDITION_FAILED - inequivalent arg '<arg>' for queue '<name>'` (e.g. `x-max-priority`, `x-expires`, `durable`).

## Root Cause
A client attempted to re-declare an existing RabbitMQ queue with arguments that do not match the queue's original declaration.

## Remediation
1. Inspect the existing queue arguments in RabbitMQ:
   ```bash
   rabbitmqctl list_queues name durable arguments
   ```
2. Align every producer and consumer (e.g. Celery workers) to declare the exact same arguments (`x-max-priority`, `x-message-ttl`, `durable`).
3. If the queue arguments truly must change, drain messages first and recreate the queue via a planned migration or dead-letter switch.

## Source
- Reviewed from StackOverflow #63607314 (score: 14/5): https://stackoverflow.com/questions/63607314
