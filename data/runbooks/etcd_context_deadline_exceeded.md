# Title: etcd Context Deadline Exceeded (Quorum / Latency)

## Symptoms
- `rpc error: code = DeadlineExceeded desc = context deadline exceeded` in `etcd` or Kubernetes API server logs.

## Root Cause
The etcd cluster lost quorum (fewer than `(n/2) + 1` healthy members), suffered high disk fsync latency, or hit network timeouts between peers.

## Remediation
1. Check etcd endpoint health and cluster member list:
   ```bash
   etcdctl endpoint health --cluster
   etcdctl endpoint status --cluster -w table
   ```
2. Verify disk I/O latency and network connectivity on port `2380` between peers.
3. Restore unreachable members or maintain an odd number of healthy voting members (3 or 5) to preserve quorum fault tolerance.

## Source
- Reviewed from StackOverflow #69115234 (score: 8/9): https://stackoverflow.com/questions/69115234
