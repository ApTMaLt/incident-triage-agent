# Title: ZooKeeper KeeperErrorCode ConnectionLoss

## Symptoms
- `org.apache.zookeeper.KeeperException$ConnectionLossException` (`KeeperErrorCode = ConnectionLoss`) when reading or creating znodes.

## Root Cause
ZooKeeper connects asynchronously — clients issuing requests before the `SyncConnected` watcher event completes (or during brief network partitions/leader elections) hit `ConnectionLoss`.

## Remediation
1. Verify ZooKeeper quorum health and TCP connectivity on port `2181`:
   ```bash
   echo ruok | nc <zk-host> 2181
   ```
2. In application clients, wait for `Watcher.Event.KeeperState.SyncConnected` before issuing operations (use Curator/retry policies for transient disconnects).
3. Check GC pauses and network latency between client and ZooKeeper ensemble nodes.

## Source
- Reviewed from StackOverflow #42207445 (score: 8/7): https://stackoverflow.com/questions/42207445
