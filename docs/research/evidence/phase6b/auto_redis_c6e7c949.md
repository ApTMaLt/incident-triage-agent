<!-- status: draft, verified: false -->
# Title: Auto: redis - Redis ConnectionError: max number of clients reached during /cache/hold requests

## Symptoms
- Service: `redis`
- Error signature: `Redis ConnectionError: max number of clients reached during /cache/hold requests`

## Root Cause
Redis maxclients was drifted from baseline 10000 down to 5, causing connection exhaustion under concurrent /cache/hold traffic and resulting in HTTP 500 ConnectionError: max number of clients reached.

## Remediation
1. Confirm the active Redis maxclients value and current client connection count.
2. Verify the Redis host OS file-descriptor limit can support the intended maxclients value of 10000.
3. Restore maxclients to the baseline value of 10000 at runtime using CONFIG SET.
4. Persist the corrected setting with CONFIG REWRITE or update the managed Redis configuration source.
5. Recheck client connections and /cache/hold error rates to confirm recovery.

```bash
redis-cli CONFIG GET maxclients
redis-cli INFO clients
redis-cli CLIENT LIST | head -n 50
redis-cli CONFIG SET maxclients 10000
redis-cli CONFIG REWRITE
```
