# Title: Prometheus Scrape Context Deadline Exceeded

## Symptoms
- Target shows `DOWN` in Prometheus UI with error `context deadline exceeded`.

## Root Cause
Prometheus could not complete the HTTP scrape before `scrape_timeout` due to slow target `/metrics` response, network/firewall block, or TLS certificate mismatch.

## Remediation
1. Test target reachability, latency, and TLS validity directly from the Prometheus host:
   ```bash
   curl -w "\ntime_total=%{time_total}s\n" -sS http://<target>:<port>/metrics | head -n 20
   ```
2. Check Prometheus target scrape duration and error details in `/targets`.
3. Optimize slow metric collectors, fix firewall/DNS routing, or configure the proper CA certificate (`tls_config.ca_file`) instead of disabling TLS verification.

## Source
- Reviewed from StackOverflow #49817558 (score: 55/13, TLS hardened): https://stackoverflow.com/questions/49817558

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "timeout",
  "http_code": null,
  "log_template": "prometheus scrape context deadline exceeded",
  "service": "prometheus"
}
```

```verification-probe
{
  "adapter": "prometheus",
  "confirm": {
    "op": "==",
    "path": "value",
    "value": 0
  },
  "query": "up == 0"
}
```
