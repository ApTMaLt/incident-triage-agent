# Title: Elasticsearch Flood Stage Disk Watermark Read-Only Index

## Symptoms
- `cluster_block_exception [FORBIDDEN/12/index read-only / allow delete (api)]`
- Logs show: `flood stage disk watermark [95%] exceeded ... all indices on this node will marked read-only`.

## Root Cause
When disk usage crosses the flood-stage watermark (default 95%), Elasticsearch automatically locks indices into read-only mode to prevent node corruption. Even after freeing disk space, older ES versions require clearing the read-only block manually.

## Remediation
1. Check disk usage across cluster data nodes and free space first:
   ```bash
   df -h
   curl -s http://localhost:9200/_cat/allocation?v
   ```
2. Once disk usage is safely below the high watermark, clear the read-only block on affected indices:
   ```bash
   curl -XPUT -H "Content-Type: application/json" http://localhost:9200/_all/_settings -d '{"index.blocks.read_only_allow_delete": null}'
   ```
3. On large disks, consider configuring absolute byte watermarks (`low`, `high`, `flood_stage`) in cluster settings to avoid triggering read-only mode with tens of GB still free.

## Source
- Reviewed from StackOverflow #50609417 (score: 344/535): https://stackoverflow.com/questions/50609417

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "readonly",
  "http_code": null,
  "log_template": "elasticsearch flood stage disk watermark read-only index",
  "service": "elasticsearch"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "df",
    "-h"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "/"
  },
  "target": "elasticsearch"
}
```
