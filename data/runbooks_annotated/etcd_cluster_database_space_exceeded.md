# Title: etcd Database Space Exceeded and Quota Alarm

## Symptoms
- `etcdserver: mvcc: database space exceeded`
- `rpc error: code = ResourceExhausted desc = etcdserver: mvcc: database space exceeded`
- Kubernetes API server rejects all create/update resource requests.

## Root Cause
The etcd backend storage exceeded its default quota size (typically 2GB) due to high volume of events, lack of automated compaction, or excessive un-compacted revisions.

## Remediation
1. Inspect etcd cluster alarm and endpoint status:
```bash
etcdctl alarm list
etcdctl endpoint status -w table
```

2. Get current etcd revision and compact old revisions:
```bash
REV=$(etcdctl endpoint status --write-out="json" | grep -o '"revision":[0-9]*' | cut -d: -f2)
etcdctl compact $REV
```

3. Defragment all etcd member databases to reclaim disk space:
```bash
etcdctl defrag --cluster
```

4. Disarm the space quota alarm:
```bash
etcdctl alarm disarm
```

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "disk_full",
  "http_code": null,
  "log_template": "etcd database space exceeded quota alarm",
  "service": "etcd"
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
  "target": "etcd"
}
```
