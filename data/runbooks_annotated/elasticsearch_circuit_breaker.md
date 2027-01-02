# Title: Elasticsearch Circuit Breaking Exception

## Symptoms
- `org.elasticsearch.common.breaker.CircuitBreakingException: [parent] Data too large, data for [<transport_request>] would be [1048576000/1gb], which is larger than the limit of [996147200/950mb]`
- HTTP 429 Too Many Requests or 503 Service Unavailable returned by Elasticsearch cluster.
- Node disconnects or elasticsearch client timeouts.

## Root Cause
An internal memory circuit breaker (e.g., parent, fielddata, request breaker) tripped to prevent an JVM OutOfMemoryError. Elasticsearch prevents memory allocations that would exceed configured memory thresholds (usually 70-95% of heap). Causes:
1. Expensive aggregations over unmapped or non-doc_values high-cardinality text fields.
2. Too many concurrent bulky search requests or index sorting operations.
3. Heap size configured too low for cluster shard count.

## Remediation
1. Check current circuit breaker metrics via REST API:
```bash
curl -X GET "http://localhost:9200/_nodes/stats/breaker?pretty"
```

2. Inspect node JVM heap usage:
```bash
curl -X GET "http://localhost:9200/_cat/nodes?v&h=name,heap.percent,heap.current,heap.max,ram.percent"
```

3. Clear cache to immediately release fielddata memory:
```bash
curl -X POST "http://localhost:9200/_cache/clear?fielddata=true"
```

4. Dynamically adjust parent circuit breaker limit if memory is transiently safe:
```bash
curl -X PUT "http://localhost:9200/_cluster/settings" -H 'Content-Type: application/json' -d'
{
  "persistent": {
    "indices.breaker.total.limit": "80%"
  }
}'
```

5. Optimize queries by avoiding aggregations on text fields and ensuring `doc_values` are enabled on keyword fields.

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "CircuitBreakingException",
  "http_code": 429,
  "log_template": "elasticsearch circuit breaking exception",
  "service": "elasticsearch"
}
```

```verification-probe
{
  "adapter": "prometheus",
  "confirm": {
    "op": ">",
    "path": "value",
    "value": 0
  },
  "query": "elasticsearch_breakers_tripped"
}
```
