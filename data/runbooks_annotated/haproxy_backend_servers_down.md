# Title: HAProxy 503 Service Unavailable All Backend Servers Down

## Symptoms
- `503 Service Unavailable: No server is available to handle this request`
- `[WARNING] Server backend_app/srv1 is DOWN, reason: Layer7 timeout`
- All upstream backend targets marked DOWN in HAProxy stats dashboard.

## Root Cause
Upstream application servers either crashed, failed health-check endpoints (HTTP 500 or timeout), or firewall rules blocked the HAProxy health check probes.

## Remediation
1. Inspect HAProxy statistics socket and logs:
```bash
echo "show stat" | sudo socat stdio /var/run/haproxy/admin.sock | cut -d "," -f 1,2,18
sudo tail -n 100 /var/log/haproxy.log | grep -i "down"
```

2. Test backend reachability directly using curl:
```bash
curl -Iv http://127.0.0.1:8080/health
```

3. Enable backend server manually in HAProxy maintenance socket:
```bash
echo "set server backend_app/srv1 state ready" | sudo socat stdio /var/run/haproxy/admin.sock
```

4. Reload HAProxy configuration safely without dropping active connections:
```bash
sudo haproxy -c -f /etc/haproxy/haproxy.cfg
sudo systemctl reload haproxy
```

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "timeout",
  "http_code": 503,
  "log_template": "haproxy 503 service unavailable all backend servers down",
  "service": "haproxy"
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
  "contradict": {
    "op": ">",
    "path": "value",
    "value": 0
  },
  "query": "sum(haproxy_backend_up)"
}
```
