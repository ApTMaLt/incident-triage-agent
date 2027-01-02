# Title: Elasticsearch Bootstrap Check vm.max_map_count Too Low

## Symptoms
- `max virtual memory areas vm.max_map_count [65530] is too low, increase to at least [262144]`
- Elasticsearch container or service exits on startup.

## Root Cause
The Linux kernel default `vm.max_map_count` (`65530`) is below Elasticsearch's required minimum (`262144`) for mmapfs index segments.

## Remediation
1. Check current kernel setting:
   ```bash
   sysctl vm.max_map_count
   ```
2. Apply the required value persistently in `/etc/sysctl.conf`:
   ```bash
   echo "vm.max_map_count=262144" | sudo tee -a /etc/sysctl.conf
   sudo sysctl -p
   ```
3. Restart the Elasticsearch service or container.

## Source
- Reviewed from StackOverflow #42889241 (score: 100/160): https://stackoverflow.com/questions/42889241

```incident-fingerprint
{
  "config_key": "vm.max_map_count",
  "dependency": null,
  "error_class": "vm_max_map_count",
  "http_code": null,
  "log_template": "elasticsearch bootstrap check vm.max_map_count too low",
  "service": "elasticsearch"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "cat",
    "/proc/sys/vm/max_map_count"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "app"
}
```
