# Title: Consul Raft Quorum Loss and Leader Election Failure

## Symptoms
- `[ERR] consul: error getting server health from "server-1": No cluster leader`
- `[WARN] raft: no known peers, not starting election`
- HTTP 500: `rpc error: No cluster leader` on service catalog registration.

## Root Cause
The Consul cluster lost its Raft quorum because a majority of server agents failed, network partition isolated servers, or persistent peer storage had mismatched IP addresses after node replacement.

## Remediation
1. Check raft status and cluster peers on surviving server:
```bash
consul operator raft list-peers
consul members
```

2. Perform emergency manual recovery by creating `peers.json` on all surviving servers:
```bash
sudo systemctl stop consul
cat <<EOF | sudo tee /var/lib/consul/peers.json
[
  {"id": "node-1", "address": "10.0.0.1:8300", "non_voter": false}
]
EOF
```

3. Restart Consul server and verify leader election:
```bash
sudo systemctl start consul
consul operator raft list-peers
```

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "no_cluster_leader",
  "http_code": 500,
  "log_template": "consul raft quorum loss leader election failure",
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
