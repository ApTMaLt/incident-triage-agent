# Title: Consul No Cluster Leader State

## Symptoms
- `No cluster leader` errors on Consul HTTP API (`8500`) or CLI commands.

## Root Cause
After an ungraceful shutdown or loss of majority quorum, the Consul Raft cluster cannot elect a leader because stale or dead peers remain listed in the Raft state.

## Remediation
1. Check current Consul members and peer status:
   ```bash
   consul members
   consul operator raft list-peers
   ```
2. Verify network connectivity on ports `8300`/`8301`/`8302` across all server nodes.
3. For documented outage recovery when majority quorum is permanently lost, create a `raft/peers.json` containing only healthy surviving servers and restart Consul to trigger leader election (follow official HashiCorp Raft outage recovery guide).

## Source
- Reviewed from StackOverflow #36772098 (score: 18/10): https://stackoverflow.com/questions/36772098

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "no_cluster_leader",
  "http_code": null,
  "log_template": "consul no cluster leader",
  "service": "consul"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ps",
    "aux"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "consul"
  },
  "target": "consul"
}
```
