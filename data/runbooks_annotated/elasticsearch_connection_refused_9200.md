# Title: Elasticsearch Connection Refused on Port 9200

## Symptoms
- `Failed to connect to localhost port 9200: Connection refused`

## Root Cause
Elasticsearch is stopped, crashed during bootstrap checks (e.g. `vm.max_map_count` / heap size), or bound to a different interface via `network.host`.

## Remediation
1. Check Elasticsearch status and recent logs:
   ```bash
   sudo systemctl status elasticsearch
   sudo journalctl -u elasticsearch -n 50 --no-pager
   ```
2. Verify `network.host` and `http.port` in `/etc/elasticsearch/elasticsearch.yml`.
3. Confirm port `9200` is listening before retrying client queries:
   ```bash
   sudo ss -tulpn | grep 9200
   ```

## Source
- Reviewed from StackOverflow #31677563 (score: 156/93): https://stackoverflow.com/questions/31677563

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "connection_refused",
  "http_code": null,
  "log_template": "elasticsearch connection refused on port 9200",
  "service": "elasticsearch"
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
    "value": "9200"
  },
  "target": "elasticsearch"
}
```
