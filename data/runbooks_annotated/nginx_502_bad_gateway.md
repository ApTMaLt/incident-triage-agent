# Title: Nginx 502 Bad Gateway

## Symptoms
- `[error] 1024#1024: *4096 connect() failed (111: Connection refused) while connecting to upstream, client: 192.168.1.5, server: api.domain.com, request: "GET /api/v1/orders HTTP/1.1", upstream: "http://127.0.0.1:8000/api/v1/orders"`
- `[error] recv() failed (104: Connection reset by peer) while reading response header from upstream`
- HTTP 502 Bad Gateway returned to end users.

## Root Cause
Nginx acting as a reverse proxy or ingress controller received an invalid response or was unable to connect to the backend upstream application server. Common causes:
1. Upstream application process (e.g., Uvicorn, Gunicorn, Node.js, Spring Boot) crashed or stopped.
2. Upstream listening port changed or service binding restricted to `127.0.0.1` vs `0.0.0.0` inside containers.
3. Upstream backpressure: socket backlog queue full, rejecting new incoming TCP handshakes.

## Remediation
1. Check Nginx error logs to identify the failed upstream address and port:
```bash
tail -n 50 /var/log/nginx/error.log | grep -E "connect\(\) failed|Connection reset"
```

2. Check if the upstream backend service is listening on the expected port:
```bash
# Check listening ports
ss -tulpn | grep 8000

# Inspect backend service status
sudo systemctl status backend-api
```

3. If upstream process is dead, inspect crash logs and restart:
```bash
journalctl -u backend-api -n 100 --no-pager
sudo systemctl restart backend-api
```

4. If upstream is overloaded, increase keepalive and connection pool settings in `nginx.conf`:
```nginx
upstream backend_cluster {
    server 127.0.0.1:8000;
    keepalive 32;
}

server {
    location / {
        proxy_pass http://backend_cluster;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_connect_timeout 5s;
        proxy_read_timeout 60s;
    }
}
```
5. Reload Nginx configuration without downtime:
```bash
nginx -t && sudo nginx -s reload
```

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "connection_refused",
  "http_code": 502,
  "log_template": "nginx 502 bad gateway",
  "service": "nginx"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "tail",
    "-n",
    "50",
    "/var/log/nginx/error.log"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "connect() failed"
  },
  "contradict": {
    "op": "contains",
    "path": "stdout",
    "value": "upstream timed out"
  },
  "target": "nginx"
}
```
