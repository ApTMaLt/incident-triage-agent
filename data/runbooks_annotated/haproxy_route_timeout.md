# Title: HAProxy / Ingress Route Timeout

## Symptoms
- Long-running HTTP requests terminate with `504 Gateway Time-out` at the HAProxy or OpenShift Router layer.

## Root Cause
The backend takes longer to send a response than the router's default timeout (`timeout server` in HAProxy, typically 30s).

## Remediation
1. Inspect HAProxy backend timeout settings and response timings in logs.
2. On OpenShift HAProxy routes, increase the route timeout annotation explicitly:
   ```bash
   oc annotate route <route-name> --overwrite haproxy.router.openshift.io/timeout=120s
   ```
3. In standalone HAProxy, adjust `timeout server` / `timeout client` in `haproxy.cfg`, validate (`haproxy -c -f /etc/haproxy/haproxy.cfg`), and reload.

## Source
- Reviewed from StackOverflow #47812807 (score: 16/32): https://stackoverflow.com/questions/47812807
