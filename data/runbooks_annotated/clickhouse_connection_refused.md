# Title: ClickHouse Connection Refused on Ports 8123 / 9000

## Symptoms
- `Connection refused` when connecting to ClickHouse HTTP (`8123`) or native TCP (`9000`) port.

## Root Cause
`clickhouse-server` is stopped or bound only to `localhost`/`::1` instead of the expected interface in `/etc/clickhouse-server/config.xml`.

## Remediation
1. Check service status and bound listening sockets:
   ```bash
   sudo systemctl status clickhouse-server
   sudo ss -tulpn | grep -E "8123|9000"
   ```
2. Verify `<listen_host>` entries in `/etc/clickhouse-server/config.xml` (or `config.d/listen.xml`).
3. Restart ClickHouse after updating bindings:
   ```bash
   sudo systemctl restart clickhouse-server
   ```

## Source
- Reviewed from StackOverflow #47203226 (score: 3/7): https://stackoverflow.com/questions/47203226

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "connection_refused",
  "http_code": null,
  "log_template": "clickhouse connection refused on ports 8123 / 9000",
  "service": "clickhouse"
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
    "value": "8123"
  },
  "target": "clickhouse"
}
```
