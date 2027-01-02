# Title: Elasticsearch Yellow / Unassigned Shards

## Symptoms
- Cluster health stays `yellow` or `red` with unassigned primary/replica shards.

## Root Cause
Shards cannot be allocated due to disk watermarks, disabled allocation settings, single-node replica configuration (`number_of_replicas >= 1`), or node disconnect.

## Remediation
1. Explain the exact allocation block reason:
   ```bash
   curl -s http://localhost:9200/_cluster/allocation/explain?pretty
   curl -s http://localhost:9200/_cat/shards?v | grep UNASSIGNED
   ```
2. If allocation was disabled during maintenance, re-enable it:
   ```bash
   curl -XPUT -H "Content-Type: application/json" http://localhost:9200/_cluster/settings -d '{"transient":{"cluster.routing.allocation.enable":"all"}}'
   ```
3. On single-node dev clusters, set `index.number_of_replicas: 0`; on production clusters, restore missing data nodes or free disk space.

## Source
- Reviewed from StackOverflow #19967472 (score: 209/66): https://stackoverflow.com/questions/19967472

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "unassigned_shards",
  "http_code": null,
  "log_template": "elasticsearch yellow unassigned shards",
  "service": "elasticsearch"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "cat",
    "/etc/elasticsearch/elasticsearch.yml"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "elasticsearch"
}
```
