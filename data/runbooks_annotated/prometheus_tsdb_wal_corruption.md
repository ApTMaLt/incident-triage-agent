# Title: Prometheus TSDB WAL Corruption and CrashLoop

## Symptoms
- `msg="Opening storage failed" err="found corrupted block in write-ahead log"`
- `tsdb: corruption in segment ... of write-ahead log`
- Prometheus service restarts continuously in systemd or Kubernetes pod.

## Root Cause
Hard node reboot, ungraceful power loss, or sudden storage disconnect caused partial writes in the TSDB write-ahead log (WAL) segment files, preventing Prometheus storage engine from opening the time-series database.

## Remediation
1. Inspect Prometheus journal logs to identify corrupted segment:
```bash
sudo journalctl -u prometheus -n 100 --no-pager | grep -i "corrupt"
```

2. Stop the Prometheus service:
```bash
sudo systemctl stop prometheus
```

3. Repair WAL by archiving or removing corrupted WAL segments:
```bash
cd /var/lib/prometheus/data/wal
mkdir -p /tmp/prometheus_wal_backup
mv * /tmp/prometheus_wal_backup/
```

4. Start Prometheus service with clean WAL and verify status:
```bash
sudo systemctl start prometheus
sudo systemctl status prometheus
curl -s http://localhost:9090/-/ready
```

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "wal_corruption",
  "http_code": null,
  "log_template": "prometheus tsdb wal corruption crashloop",
  "service": "prometheus"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ls",
    "-la",
    "/prometheus/wal"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "prometheus"
}
```
